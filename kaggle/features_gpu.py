"""Fine-tuned ResNet18 features for the quantum comparison, on a Kaggle GPU.

For every fold and seed, ResNet18 is fine-tuned with the recipe of finetune_gpu.py ("normal" set-up) on the inner training
photos of s3_train.py only, so its validation photos (early stopping) and test photos are never seen. Its 512 features are
then saved for every photo: view 0 clean, views 1..N_AUG augmented, the layout of results/features.npy.
Output: /kaggle/working/feat/fold{f}_seed{s}.npy (photos x views x 512, float16) and accuracy.csv.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/kaggle/working/repo")
FEAT = Path("/kaggle/working/feat")

if __name__ == "__main__" and "WORKER" not in os.environ:
    import torch
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/ihfaz297/bamboo-qpain", str(REPO)], check=True)
    subprocess.run(["git", "-C", str(REPO), "log", "--oneline", "-1"], check=True)
    FEAT.mkdir(exist_ok=True)
    n = torch.cuda.device_count()
    assert n, "no GPU"
    print(n, "GPUs", torch.cuda.get_device_name(0), torch.__version__, flush=True)
    script = REPO / "kaggle" / "features_gpu.py"
    env = lambda i: os.environ | {"WORKER": str(i), "WORKERS": str(n), "CUDA_VISIBLE_DEVICES": str(i), "SMOKE": "0"}
    ps = [subprocess.Popen([sys.executable, "-u", str(script)], env=env(i)) for i in range(n)]
    codes = [p.wait() for p in ps]
    import pandas as pd
    acc = pd.concat([pd.read_csv(p) for p in sorted(FEAT.glob("acc_*.csv"))])
    acc.to_csv(FEAT / "accuracy.csv", index=False)
    for p in FEAT.glob("acc_*.csv"):
        p.unlink()
    print(acc.to_string(), "\nmean test accuracy", round(acc.test_acc.mean(), 4))
    print("exit codes", codes, "files", len(list(FEAT.glob("*.npy"))))
    sys.exit(any(codes))

sys.path.insert(0, str(REPO / "kaggle"))
sys.path.insert(0, str(REPO / "pipeline"))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
import finetune_gpu as fg
from finetune_gpu import ft
from common import N_AUG, N_FOLDS, OUT

SEEDS = [0, 1, 2]


def inner_split(df, fold):
    """The training / validation split that s3_train.run makes inside this fold."""
    y, g = df.label.to_numpy(), df.group.to_numpy()
    rest = np.where(df.fold != fold)[0]
    a, b = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(rest, y[rest], g[rest]))
    return rest[a], rest[b]


def finetune(fold, seed, df, I):
    s = 7000 + 100 * seed + fold
    torch.manual_seed(s)
    rng = np.random.default_rng(s)
    y = df.label.to_numpy()
    tr, va = inner_split(df, fold)
    Y = torch.from_numpy(y).cuda()
    net, head = fg.model("resnet18")
    hp = {id(p) for p in head.parameters()}
    opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if id(p) not in hp], lr=ft.LR_BODY),
                             dict(params=head.parameters(), lr=ft.LR_HEAD)], weight_decay=ft.WD)
    per = len(tr) // ft.BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [ft.LR_BODY, ft.LR_HEAD], total_steps=ft.EPOCHS * per, pct_start=.1)
    w = torch.tensor(len(tr) / (9 * np.bincount(y[tr], minlength=9))).float().cuda()
    scaler = torch.amp.GradScaler()
    net.train()
    for _ in range(ft.EPOCHS):
        order = rng.permutation(tr)
        for b in range(per):
            k = torch.from_numpy(order[b * ft.BATCH:(b + 1) * ft.BATCH]).cuda()
            x = ft.augment(fg.tensor(I["full"][k]), rng).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", torch.float16):
                loss = F.cross_entropy(net(x), Y[k], weight=w)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    return net, head, tr, va


def features(net, head, I, n, seed):
    """Clean view, then N_AUG augmented views with a fixed generator; also the network's own predictions."""
    net.eval()
    fc, net.fc = net.fc, torch.nn.Identity()
    rng = np.random.default_rng(seed)
    out, logits = np.zeros((n, N_AUG + 1, 512), np.float32), np.zeros((n, 9), np.float32)
    with torch.inference_mode():
        for i in range(0, n, 64):
            k = torch.arange(i, min(i + 64, n)).cuda()
            x = fg.tensor(I["full"][k])
            for v in range(N_AUG + 1):
                xv = x if v == 0 else ft.augment(x, rng)
                f = net(xv.contiguous(memory_format=torch.channels_last)).float()
                out[i:i + len(k), v] = f.cpu().numpy()
                if v == 0:
                    logits[i:i + len(k)] = fc(f).cpu().numpy()
    net.fc = fc
    return out, logits


def main():
    w, nw = int(os.environ["WORKER"]), int(os.environ["WORKERS"])
    torch.backends.cudnn.benchmark = True
    df = pd.read_csv(OUT / "split.csv")
    I = fg.images(df)
    y, rows = df.label.to_numpy(), []
    jobs = [(f, s) for s in SEEDS for f in range(N_FOLDS)]
    for fold, seed in jobs[w::nw]:
        t = time.time()
        net, head, tr, va = finetune(fold, seed, df, I)
        X, logits = features(net, head, I, len(df), 100 + seed)
        assert np.isfinite(X).all(), (fold, seed)
        np.save(FEAT / f"fold{fold}_seed{seed}.npy", X.astype(np.float16))
        te, p = np.where(df.fold == fold)[0], logits.argmax(1)
        rows.append(dict(fold=fold, seed=seed, n_train=len(tr), n_val=len(va), n_test=len(te),
                         train_acc=(p[tr] == y[tr]).mean(), val_acc=(p[va] == y[va]).mean(),
                         test_acc=(p[te] == y[te]).mean(), secs=round(time.time() - t)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(FEAT / f"acc_{w}.csv", index=False)


if __name__ == "__main__":
    main()
