"""Six more networks on a Kaggle GPU, same recipe and tests as finetune_gpu.py: DenseNet121, EfficientNet-B0,
Inception-v3, MobileNetV2, ConvNeXt-Tiny (torchvision, ImageNet-1k) and DINOv3 ViT-S/16 (timm, LVD-1689M).

Set-ups: normal (also tested on swapped backgrounds), backgrounds and random; 5 folds x 3 seeds. All inputs are 224 px,
as for the first five networks. Training and evaluation are finetune_gpu.run unchanged; only the network differs.
One prediction file per run goes to /kaggle/working/pred, and unfinished work is skipped when time runs out.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

SMOKE = False
HOURS = 11
os.environ.setdefault("T0", str(time.time()))
REPO = Path("/kaggle/working/repo")
PRED = Path("/kaggle/working/pred")
NETS = ["densenet121", "efficientnet_b0", "inception_v3", "mobilenet_v2", "convnext_tiny", "dinov3_vits16"]
ARMS = ["normal", "backgrounds", "random"]
SEEDS = [0, 1, 2]

if __name__ == "__main__" and "WORKER" not in os.environ:
    import shutil
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm>=1.0.20"], check=True)
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/ihfaz297/bamboo-qpain", str(REPO)], check=True)
    subprocess.run(["git", "-C", str(REPO), "log", "--oneline", "-1"], check=True)
    import torch
    import timm
    PRED.mkdir(exist_ok=True)
    n = torch.cuda.device_count()
    assert n, "no GPU"
    print(n, "GPUs", torch.cuda.get_device_name(0), "torch", torch.__version__, "timm", timm.__version__, flush=True)
    script = REPO / "kaggle" / "finetune_more.py"
    env = lambda i: os.environ | {"WORKER": str(i), "WORKERS": str(n), "CUDA_VISIBLE_DEVICES": str(i), "SMOKE": str(int(SMOKE))}
    subprocess.run([sys.executable, str(script), "--weights"], check=True, env=env(0))   # download all weights once
    ps = [subprocess.Popen([sys.executable, "-u", str(script)], env=env(i)) for i in range(n)]
    codes = [p.wait() for p in ps]
    shutil.rmtree(REPO)
    print("exit codes", codes, "files", len(list(PRED.glob("*.npy"))), f"{(time.time() - float(os.environ['T0'])) / 3600:.2f} h")
    sys.exit(any(codes))

sys.path.insert(0, str(REPO / "kaggle"))
import numpy as np
import pandas as pd
import torch
from torchvision import models
import finetune_gpu as fg
from finetune_gpu import all_donors, N_FOLDS, OUT

HEADS = {"densenet121": ("classifier", None), "efficientnet_b0": ("classifier", 1), "inception_v3": ("fc", None),
         "mobilenet_v2": ("classifier", 1), "convnext_tiny": ("classifier", 2)}


def build(name):
    """Pretrained network with a new 9-class output layer; returns (net, output layer)."""
    if name == "dinov3_vits16":
        import timm
        net = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=True, num_classes=9, img_size=224)
        return net, net.head
    net = models.get_model(name, weights="IMAGENET1K_V1")
    if name == "inception_v3":
        net.aux_logits, net.AuxLogits = False, None
    attr, idx = HEADS[name]
    old = getattr(net, attr) if idx is None else getattr(net, attr)[idx]
    new = torch.nn.Linear(old.in_features, 9)
    if idx is None:
        setattr(net, attr, new)
    else:
        getattr(net, attr)[idx] = new
    return net, new


def model(name):
    net, head = build(name)
    return net.cuda().to(memory_format=torch.channels_last), head


def main():
    if "--weights" in sys.argv:
        for n in NETS:
            build(n)
        return
    fg.model = model                      # fg.run builds its network through fg.model
    w, nw = int(os.environ["WORKER"]), int(os.environ["WORKERS"])
    torch.backends.cudnn.benchmark = True
    df = pd.read_csv(OUT / "split.csv")
    d = all_donors(df)
    I = fg.images(df)
    jobs = [(n, a, f, s) for s in SEEDS for f in range(N_FOLDS) for n in NETS for a in ARMS]
    if fg.SMOKE:
        jobs = [(n, a, 0, 0) for n in NETS for a in ("normal", "random")]
    for job in jobs[w::nw]:
        if time.time() - float(os.environ["T0"]) > HOURS * 3600:
            print("out of time", flush=True)
            break
        t = time.time()
        P, acc = fg.run(*job, df, I, d)
        np.save(PRED / "{}_{}_{}_{}.npy".format(*job), P.astype(np.float16))
        print(*job, f"{time.time() - t:.0f} s", acc.round(3).tolist(), flush=True)


if __name__ == "__main__":
    main()
