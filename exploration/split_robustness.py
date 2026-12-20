"""How sensitive are the split results to the grouping and to the fold assignment? Frozen ResNet18 features (view 0
of results/features.npy) only, so this runs on a CPU in a few minutes.

1. Near-copies: for every test photo, the cosine similarity of its nearest training photo of the same species, and
   1-nearest-neighbour accuracy, for random folds and groups of 10, 20 and 40. If grouping removes near-copies, the
   nearest-neighbour similarity should stop falling once the groups are large enough.
2. Fold assignment: the same logistic regression as s3_train, repeated over 10 random assignments of groups to folds.

Writes results/split_robustness_neighbours.csv and results/split_robustness_folds.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from common import N_FOLDS, OUT
from s1_split import folds_for

SPLITS = {"random": None, "groups of 10": "group10", "groups of 20": "group20", "groups of 40": "group40"}
SEEDS = range(10)


def neighbours(X, y, fold):
    Z = X / np.linalg.norm(X, axis=1, keepdims=True)
    S = Z @ Z.T
    sim, hit = np.zeros(len(y)), np.zeros(len(y), bool)
    for k in range(N_FOLDS):
        te, tr = np.where(fold == k)[0], np.where(fold != k)[0]
        s = S[np.ix_(te, tr)]
        same = y[te][:, None] == y[tr][None, :]
        sim[te] = np.where(same, s, -np.inf).max(1)
        hit[te] = y[tr][s.argmax(1)] == y[te]
    return sim, hit


def lr_accuracy(X, y, fold):
    pred = np.zeros(len(y), int)
    for k in range(N_FOLDS):
        te = fold == k
        m = make_pipeline(StandardScaler(), LogisticRegression(alpha=100, max_iter=2000)).fit(X[~te], y[~te])
        pred[te] = m.predict(X[te])
    return (pred == y).mean()


def main():
    df = pd.read_csv(OUT / "split.csv")
    y = df.label.to_numpy()
    X = np.load(OUT / "features.npy", mmap_mode="r")[:, 0].astype(np.float64)
    near, folds = [], []
    for name, gcol in SPLITS.items():
        groups = None if gcol is None else df[gcol].to_numpy()
        for seed in SEEDS:
            fold = folds_for(y, groups, seed)
            if gcol is not None:
                assert pd.Series(fold).groupby(groups).nunique().max() == 1
            sim, hit = neighbours(X, y, fold)
            near.append(dict(split=name, seed=seed, nn_similarity=sim.mean(), nn_similarity_median=np.median(sim),
                             share_above_0_9=(sim > 0.9).mean(), nn_accuracy=hit.mean()))
            folds.append(dict(split=name, seed=seed, lr_accuracy=lr_accuracy(X, y, fold),
                              n_groups=len(np.unique(groups)) if groups is not None else len(y)))
            print(name, seed, round(near[-1]["nn_similarity"], 3), round(near[-1]["nn_accuracy"], 3),
                  round(folds[-1]["lr_accuracy"], 3), flush=True)
    near, folds = pd.DataFrame(near), pd.DataFrame(folds)
    near.round(4).to_csv(OUT / "split_robustness_neighbours.csv", index=False)
    folds.round(4).to_csv(OUT / "split_robustness_folds.csv", index=False)
    print(near.groupby("split", sort=False).mean().round(3).to_string())
    f = folds.groupby("split", sort=False).lr_accuracy
    print(pd.DataFrame(dict(mean=f.mean(), sd=f.std(), min=f.min(), max=f.max(), seed0=f.first())).mul(100).round(1).to_string())
    g = folds.pivot(index="seed", columns="split", values="lr_accuracy")
    gap = 100 * (g["random"] - g["groups of 20"])
    print("random - groups of 20 over assignments: mean %.1f, min %.1f, max %.1f" % (gap.mean(), gap.min(), gap.max()))


if __name__ == "__main__":
    main()
