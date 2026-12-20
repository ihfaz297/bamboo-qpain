"""Five-network vote on frozen features for every split (Table I), on a Kaggle CPU: no GPU needed.

Frozen ImageNet features of the five networks (full photo, 224 px, as in exploration/multi_features.py), logistic
regression per network as in exploration/voting_test.py, and the vote. Random folds and groups of 10, 20 and 40, each
with 10 random assignments of groups to folds (seed 0 is the assignment used in the paper). The Kaggle photos have one
extra JPEG pass, so the seed-0 numbers should reproduce the paper's to within a few tenths of a point.
Writes /kaggle/working/vote_splits.csv.
"""
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/kaggle/working/repo")
if not REPO.exists():
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/ihfaz297/bamboo-qpain", str(REPO)], check=True)
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "exploration"))

import numpy as np
import pandas as pd
import sklearn
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models
from common import N_FOLDS, OUT
from s1_split import folds_for

NETS = ["resnet18", "alexnet", "googlenet", "vgg16", "vgg19"]
SPLITS = {"random": None, "groups of 10": "group10", "groups of 20": "group20", "groups of 40": "group40"}
SEEDS = range(10)
NEW_LR = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 10)


def backbone(name):
    net = models.get_model(name, weights="IMAGENET1K_V1")
    if name in ("resnet18", "googlenet"):
        net.fc = torch.nn.Identity()
    else:
        net.classifier[6] = torch.nn.Identity()
    return net.eval()


def vote(P):
    votes = np.eye(P.shape[2])[P.argmax(2)].sum(0)
    return (votes + P.mean(0) * .5).argmax(1)


def lr():
    # alpha=100 in scikit-learn >= 1.10 is C=0.01 in older versions
    return LogisticRegression(alpha=100, max_iter=3000) if NEW_LR else LogisticRegression(C=0.01, max_iter=3000)


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    df = pd.read_csv(OUT / "split.csv")
    y = df.label.to_numpy()
    root = next(Path("/kaggle/input").rglob("0000.jpg")).parent
    img = np.stack([np.asarray(Image.open(root / f"{i:04d}.jpg").convert("RGB").resize((224, 224), Image.BICUBIC))
                    for i in range(len(df))])
    mean, std = torch.tensor([.485, .456, .406]).view(3, 1, 1), torch.tensor([.229, .224, .225]).view(3, 1, 1)
    F = {}
    for name in NETS:
        net, out = backbone(name), []
        with torch.inference_mode():
            for i in range(0, len(df), 32):
                x = torch.from_numpy(img[i:i + 32]).permute(0, 3, 1, 2).float() / 255
                out.append(net((x - mean) / std).numpy())
        F[name] = np.concatenate(out).astype(np.float32)
        print(name, F[name].shape, f"{time.time() - t0:.0f} s", flush=True)
    rows = []
    for split, gcol in SPLITS.items():
        groups = None if gcol is None else df[gcol].to_numpy()
        for seed in SEEDS:
            fold = folds_for(y, groups, seed)
            P = np.zeros((len(NETS), len(y), 9), np.float32)
            for k in range(N_FOLDS):
                te = fold == k
                for j, name in enumerate(NETS):
                    m = make_pipeline(StandardScaler(), lr()).fit(F[name][~te], y[~te])
                    P[j, te] = m.predict_proba(F[name][te])
            acc = {n: (P[j].argmax(1) == y).mean() for j, n in enumerate(NETS)} | {"vote of five": (vote(P) == y).mean()}
            rows += [dict(split=split, seed=seed, model=n, acc=a) for n, a in acc.items()]
            print(split, seed, {n: round(100 * a, 1) for n, a in acc.items()}, f"{time.time() - t0:.0f} s", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv("/kaggle/working/vote_splits.csv", index=False)
    s = r.groupby(["split", "model"], sort=False).acc
    print((100 * pd.DataFrame(dict(seed0=s.first(), mean=s.mean(), sd=s.std(), min=s.min(), max=s.max()))).round(1).to_string())


if __name__ == "__main__":
    main()
