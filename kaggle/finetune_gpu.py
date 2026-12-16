"""Fine-tune the five CNNs on a Kaggle GPU: 4 set-ups x 5 folds x 3 seeds each, same recipe as exploration/finetune.py.

Photos come from a private Kaggle dataset made by make_photos.py; code, splits and stem masks come from the GitHub repo.
One prediction file per run goes to /kaggle/working/pred, and unfinished work is skipped when time runs out.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

SMOKE = False
HOURS = 11
T0 = float(os.environ.setdefault("T0", str(time.time())))
REPO = Path("/kaggle/working/repo")
PRED = Path("/kaggle/working/pred")

if __name__ == "__main__" and "WORKER" not in os.environ:
    import shutil
    import torch
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/ihfaz297/bamboo-qpain", str(REPO)], check=True)
    subprocess.run(["git", "-C", str(REPO), "log", "--oneline", "-1"], check=True)
    PRED.mkdir(exist_ok=True)
    n = torch.cuda.device_count()
    assert n, "no GPU"
    print(n, "GPUs", torch.cuda.get_device_name(0), torch.__version__, flush=True)
    script = REPO / "kaggle" / "finetune_gpu.py"
    env = lambda i: os.environ | {"WORKER": str(i), "WORKERS": str(n), "CUDA_VISIBLE_DEVICES": str(i), "SMOKE": str(int(SMOKE))}
    # worker 0 downloads the pretrained weights first
    subprocess.run([sys.executable, str(script), "--weights"], check=True, env=env(0))
    ps = [subprocess.Popen([sys.executable, "-u", str(script)], env=env(i)) for i in range(n)]
    codes = [p.wait() for p in ps]
    shutil.rmtree(REPO)
    print("exit codes", codes, "files", len(list(PRED.glob("*.npy"))), f"{(time.time() - T0) / 3600:.2f} h")
    sys.exit(any(codes))

sys.path.insert(0, str(REPO / "exploration"))
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
import finetune as ft
from multi_features import NETS, all_donors, backbone
from common import N_FOLDS, OUT

SMOKE = os.environ["SMOKE"] == "1"
SEEDS = [0, 1, 2]


def model(name):
    net = backbone(name)
    if name in ("resnet18", "googlenet"):
        net.fc = torch.nn.Linear(512 if name == "resnet18" else 1024, 9)
        head = net.fc
    else:
        net.classifier[6] = torch.nn.Linear(4096, 9)
        head = net.classifier[6]
    return net.cuda().to(memory_format=torch.channels_last), head


def images(df):
    root = next(Path("/kaggle/input").rglob("0000.jpg")).parent
    where = {p: root / f"{i:04d}.jpg" for i, p in enumerate(df.path)}
    ft.load = lambda p: Image.open(where[p]).convert("RGB")
    M = np.load(OUT / "stem_masks.npz")["masks"]
    full = np.stack([np.asarray(ft.load(p).resize((224, 224), Image.BICUBIC)) for p in df.path])
    k = np.ones((9, 9), np.uint8)
    filled = np.stack([cv2.inpaint(x, cv2.dilate(m.astype(np.uint8), k), 3, cv2.INPAINT_TELEA) for x, m in zip(full, M)])
    I = {"full": full, "filled": filled, "roi": ft.make_roi(df, M), "mask": M}
    return {v: torch.from_numpy(a).cuda() for v, a in I.items()}


def tensor(a):
    return ((a.permute(0, 3, 1, 2).float() / 255 - ft.MEAN.cuda()) / ft.STD.cuda()).contiguous(memory_format=torch.channels_last)


def run(name, arm, fold, seed, df, I, d):
    s = 1000 * (seed + 1) + 100 * list(ft.ARMS).index(arm) + fold
    torch.manual_seed(s)
    rng = np.random.default_rng(s)
    y, tr = df.label.to_numpy(), np.where(df[ft.ARMS[arm]] != fold)[0]
    Y = torch.from_numpy(y).cuda()
    net, head = model(name)
    hp = {id(p) for p in head.parameters()}
    opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if id(p) not in hp], lr=ft.LR_BODY),
                             dict(params=head.parameters(), lr=ft.LR_HEAD)], weight_decay=ft.WD)
    epochs, per = (1 if SMOKE else ft.EPOCHS), len(tr) // ft.BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [ft.LR_BODY, ft.LR_HEAD], total_steps=epochs * per, pct_start=.1)
    w = torch.tensor(len(tr) / (9 * np.bincount(y[tr], minlength=9))).float().cuda()
    scaler = torch.amp.GradScaler()
    net.train()
    for _ in range(epochs):
        order = rng.permutation(tr)
        for b in range(per):
            k = torch.from_numpy(order[b * ft.BATCH:(b + 1) * ft.BATCH]).cuda()
            a = I["roi" if arm == "roi" else "full"][k]
            if arm == "backgrounds":
                use = torch.from_numpy(rng.random(len(k)) < .5).cuda()[:, None, None, None]
                bg = I["filled"][torch.from_numpy(rng.choice(tr, len(k))).cuda()]
                a = torch.where(use & ~I["mask"][k][..., None], bg, a)
            x = ft.augment(tensor(a), rng).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", torch.float16):
                loss = F.cross_entropy(net(x), Y[k], weight=w)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    net.eval()
    te, out = np.where(df[ft.ARMS[arm]] == fold)[0], []
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        for v in ft.views(arm):
            p = []
            for i in range(0, len(te), 64):
                k = te[i:i + 64]
                a = I[v][k] if v in I else torch.where(I["mask"][k][..., None], I["full"][k], I["filled"][d[v][k]])
                p.append(net(tensor(a)).float().softmax(1).cpu().numpy())
            out.append(np.concatenate(p))
    P = np.stack(out)
    assert np.isfinite(P).all(), (name, arm, fold, seed)
    return P, (P.argmax(2) == y[te]).mean(1)


def main():
    if "--weights" in sys.argv:
        for n in NETS:
            backbone(n)
        return
    w, nw = int(os.environ["WORKER"]), int(os.environ["WORKERS"])
    torch.backends.cudnn.benchmark = True
    df = pd.read_csv(OUT / "split.csv")
    d = all_donors(df)
    I = images(df)
    jobs = [(n, a, f, s) for s in SEEDS for f in range(N_FOLDS) for n in NETS for a in ft.ARMS]
    if SMOKE:
        jobs = [(n, a, 0, 0) for n in NETS for a in ("backgrounds", "roi")]
    for job in jobs[w::nw]:
        if time.time() - T0 > HOURS * 3600:
            print("out of time", flush=True)
            break
        t = time.time()
        P, acc = run(*job, df, I, d)
        np.save(PRED / "{}_{}_{}_{}.npy".format(*job), P.astype(np.float16))
        print(*job, f"{time.time() - t:.0f} s", acc.round(3).tolist(), flush=True)


if __name__ == "__main__":
    main()
