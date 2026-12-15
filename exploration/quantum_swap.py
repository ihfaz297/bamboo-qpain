"""Does the quantum layer cope better with swapped backgrounds than its classical twin?

Same networks and training settings as pipeline/s3_train.py, on the ResNet18 features from multi_features.py.
"""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from multi_features import AUGS, CACHE, OTHERS, OUT, RANDS, SAMES, all_donors, save
from voting_test import ci
from common import N_FOLDS
from models import Net
from s3_train import BATCH, EPOCHS, KINDS, LR, SEEDS, WD

TESTS = ["full"] + SAMES + OTHERS
TRAIN = {"normal": ["full"] + AUGS, "random backgrounds": ["full"] + AUGS + RANDS}


def path(job):
    return CACHE / "qswap_{}_{}_{}_{}.npy".format(*job).replace(" ", "-")


def run(job):
    kind, train, fold, seed = job
    if path(job).exists():
        return
    torch.set_num_threads(1)
    df = pd.read_csv(OUT / "split.csv")
    y, g = df.label.to_numpy(), df.group.to_numpy()
    X = np.stack([np.load(CACHE / f"resnet18_{v}.npy") for v in TRAIN[train]], 1)
    te, rest = np.where(df.fold == fold)[0], np.where(df.fold != fold)[0]
    a, b = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(rest, y[rest], g[rest]))
    tr, va = rest[a], rest[b]
    mu, sd = X[tr].mean((0, 1)), X[tr].std((0, 1)) + 1e-6
    T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    xtr, ytr = T(X[tr]), torch.tensor(y[tr])
    # the validation photos get the same kinds of background as the training photos
    vv = [0] if train == "normal" else [0] + [X.shape[1] - 1 - j for j in range(len(RANDS))]
    xva, yva = T(X[va][:, vv]).flatten(0, 1), torch.tensor(y[va]).repeat_interleave(len(vv))
    loss_fn = torch.nn.CrossEntropyLoss(weight=len(tr) / (9 * torch.bincount(ytr, minlength=9).float()))
    torch.manual_seed(seed)
    net = Net(kind)
    opt = torch.optim.Adam(net.parameters(), LR, weight_decay=WD)
    rng = torch.Generator().manual_seed(seed)
    best, state = np.inf, None
    for _ in range(EPOCHS):
        order, view = torch.randperm(len(tr), generator=rng), torch.randint(0, X.shape[1], (len(tr),), generator=rng)
        for k in order.split(BATCH):
            loss = loss_fn(net(xtr[k, view[k]]), ytr[k])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            v = loss_fn(net(xva), yva).item()
        if v < best:
            best, state = v, {n: p.clone() for n, p in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        save(path(job), np.stack([net(T(np.load(CACHE / f"resnet18_{t}.npy")[te])).argmax(1).numpy() for t in TESTS]))


def main():
    jobs = [(k, t, f, s) for f in range(N_FOLDS) for s in SEEDS for t in TRAIN for k in KINDS]
    with ProcessPoolExecutor(4) as ex:
        for i, _ in enumerate(ex.map(run, jobs)):
            if (i + 1) % 10 == 0:
                print(i + 1, "/", len(jobs), flush=True)
    df = pd.read_csv(OUT / "split.csv")
    y, d, g = df.label.to_numpy(), all_donors(df), df.group.to_numpy()
    rows, hit = [], {}
    for k in KINDS:
        for t in TRAIN:
            for s in SEEDS:
                P = np.empty((len(TESTS), len(y)), int)
                for f in range(N_FOLDS):
                    P[:, df.fold == f] = np.load(path((k, t, f, s)))
                for j, v in enumerate(TESTS):
                    hit.setdefault((k, t, v.rstrip("012")), []).append(P[j] == y)
                    rows.append(dict(model=k, train=t, test=v, seed=s, acc=(P[j] == y).mean(),
                                     says_background_species=(P[j] == y[d[v]]).mean() if v in OTHERS else np.nan))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "quantum_swap.csv", index=False)
    r["test"] = r.test.str.rstrip("012")
    print(r.pivot_table(index=["train", "test"], columns="model", values="acc", sort=False).round(3).to_string())
    print(r[r.test == "other"].pivot_table(index="train", columns="model", values="says_background_species").round(3).to_string())
    h = {k: np.mean(v, 0) for k, v in hit.items()}
    out = []
    for t in TRAIN:
        for q in ("q_ry", "q_zz", "none"):
            D = {v: h[q, t, v] - h["c_twin", t, v] for v in ("full", "same", "other")}
            D["same-to-other drop"] = D["other"] - D["same"]      # positive: q loses less than the twin
            for v, x in D.items():
                lo, hi = 100 * ci(x, g)
                out.append(dict(train=t, comparison=f"{q} - c_twin", test=v, points=100 * x.mean(), low=lo, high=hi))
    out = pd.DataFrame(out)
    out.to_csv(OUT / "quantum_swap_differences.csv", index=False)
    print(out.round(1).to_string())


if __name__ == "__main__":
    main()
