"""Leakage check, main comparison, low-data runs and circuit-size sweep. Results go to results/."""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *
from models import Net

EPOCHS, BATCH, LR, WD = 150, 64, 1e-2, 1e-4     # same for every model, not tuned per model
KINDS = ["q_zz", "q_ry", "c_twin", "c_dense", "none"]
SEEDS = [0, 1, 2]
_data = None


def data():
    global _data
    if _data is None:
        torch.set_num_threads(1)
        _data = pd.read_csv(OUT / "split.csv"), np.load(OUT / "features.npy")
    return _data


def run(job):
    exp, kind, nq, layers, fold, seed, frac = job
    df, X = data()
    y, g = df.label.to_numpy(), df.group.to_numpy()
    te, rest = np.where(df.fold == fold)[0], np.where(df.fold != fold)[0]
    a, b = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(rest, y[rest], g[rest]))
    tr, va = rest[a], rest[b]
    if frac < 1:      # the same subset for every model
        tr, _ = train_test_split(tr, train_size=frac, stratify=y[tr], random_state=seed)
    mu, sd = X[tr].mean((0, 1)), X[tr].std((0, 1)) + 1e-6
    T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    xtr, ytr = T(X[tr]), torch.tensor(y[tr])
    xva, yva, xte = T(X[va, 0]), torch.tensor(y[va]), T(X[te, 0])
    w = len(tr) / (9 * torch.bincount(ytr, minlength=9).float())
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)

    torch.manual_seed(seed)
    net = Net(kind, nq, layers)
    opt = torch.optim.Adam(net.parameters(), LR, weight_decay=WD)
    rng = torch.Generator().manual_seed(seed)     # same batches and views for every model
    best, state, t0 = np.inf, None, time.time()
    epochs = EPOCHS if frac == 1 else int(EPOCHS / max(frac, .25))
    for ep in range(epochs):
        order = torch.randperm(len(tr), generator=rng)
        view = torch.randint(0, X.shape[1], (len(tr),), generator=rng)
        for i in range(0, len(tr), BATCH):
            k = order[i:i + BATCH]
            loss = loss_fn(net(xtr[k, view[k]]), ytr[k])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            v = loss_fn(net(xva), yva).item()
        if v < best:
            best, best_ep, state = v, ep, {n: p.clone() for n, p in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        pred = net(xte).argmax(1).numpy()
        if exp == "main" and kind.startswith("q_") and seed == 0:
            torch.save(dict(angles=net.angles(xte), state=state, test=te, kind=kind, nq=nq, layers=layers),
                       OUT / f"trained_{kind}_fold{fold}.pt")
    rec = dict(exp=exp, kind=kind, nq=nq, layers=layers, fold=fold, seed=seed, frac=frac, n_train=len(tr),
               mid_params=sum(p.numel() for p in net.mid.parameters()),
               acc=accuracy_score(y[te], pred), f1=f1_score(y[te], pred, average="macro"),
               best_epoch=best_ep, secs=time.time() - t0)
    return rec, te, pred


def probe():
    """Logistic regression on all 512 features: how much does the split protocol change the score?"""
    df, X = data()
    y, rows = df.label.to_numpy(), []
    for name, col in [("random", "fold_random"), ("blocks of 10", "fold10"), ("blocks of 20", "fold20"), ("blocks of 40", "fold40")]:
        for f in range(N_FOLDS):
            te = (df[col] == f).to_numpy()
            m = make_pipeline(StandardScaler(), LogisticRegression(alpha=100, max_iter=2000)).fit(X[~te, 0], y[~te])
            p = m.predict(X[te, 0])
            rows.append(dict(split=name, fold=f, acc=accuracy_score(y[te], p), f1=f1_score(y[te], p, average="macro")))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "split_check.csv", index=False)
    print(r.groupby("split", sort=False)[["acc", "f1"]].agg(["mean", "std"]).round(3), flush=True)


def main():
    probe()
    folds = range(N_FOLDS)
    jobs = [("main", k, 6, 2, f, s, 1.) for k in KINDS for f in folds for s in SEEDS]
    jobs += [("lowdata", k, 6, 2, f, s, fr) for fr in (.1, .25, .5) for k in KINDS for f in folds for s in SEEDS]
    jobs += [("sweep", k, n, l, f, 0, 1.) for k in ("q_zz", "q_ry") for n in (4, 6, 8) for l in (1, 2, 3) for f in folds]
    jobs += [("sweep", k, n, 2, f, 0, 1.) for k in ("c_twin", "none") for n in (4, 6, 8) for f in folds]
    if "--quick" in sys.argv:
        jobs = [("quick", k, 6, 2, 0, 0, 1.) for k in KINDS]
    recs, oof = [], []
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 4)) as ex:
        for i, (rec, te, pred) in enumerate(ex.map(run, jobs)):
            recs.append(rec)
            if rec["exp"] == "main":
                oof.append(pd.DataFrame(dict(idx=te, pred=pred, kind=rec["kind"], seed=rec["seed"])))
            if (i + 1) % 25 == 0:
                print(i + 1, "/", len(jobs), flush=True)
    r = pd.DataFrame(recs)
    if "--quick" in sys.argv:
        print(r.drop(columns="exp").round(3).to_string())
        return
    r.to_csv(OUT / "runs.csv", index=False)
    pd.concat(oof).to_csv(OUT / "oof_predictions.csv", index=False)
    print(r[r.exp == "main"].groupby("kind", sort=False)[["acc", "f1"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
