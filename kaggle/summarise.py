"""Summarise the Kaggle fine-tuning run: python kaggle/summarise.py <folder with pred/*.npy>

Each prediction file is views x test photos x 9 for one network, set-up, fold and seed. Accuracy is averaged over the
three seeds; the vote of five networks is taken per seed. Intervals resample whole photo groups, as in finetune.py.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exploration"))
from finetune import ARMS, views
from multi_features import NETS, OTHERS, OUT, all_donors
from voting_test import ci, vote
from common import N_FOLDS

SEEDS = [0, 1, 2]
PAIRS = [(("random", "full"), ("normal", "full")), (("normal", "same"), ("normal", "other")),
         (("backgrounds", "other"), ("normal", "other")), (("backgrounds", "full"), ("normal", "full")),
         (("roi", "roi"), ("normal", "full")), (("roi", "roi"), ("backgrounds", "full")),
         (("roi", "roi"), ("backgrounds", "other"))]


def load(pred, df):
    """P[net][arm]: seeds x views x photos x 9, every photo predicted by the fold that held it out."""
    P = {}
    for n in NETS:
        for arm, col in ARMS.items():
            a = np.zeros((len(SEEDS), len(views(arm)), len(df), 9), np.float32)
            for s in SEEDS:
                for f in range(N_FOLDS):
                    x = np.load(pred / f"{n}_{arm}_{f}_{s}.npy").astype(np.float32)
                    te = np.where(df[col] == f)[0]
                    assert x.shape == (len(views(arm)), len(te), 9), (n, arm, f, s, x.shape)
                    a[s, :, te] = x.transpose(1, 0, 2)
            P.setdefault(n, {})[arm] = a
    return P


def main():
    pred = Path(sys.argv[1]) / "pred"
    df = pd.read_csv(OUT / "split.csv")
    y, g, d = df.label.to_numpy(), df.group.to_numpy(), all_donors(df)
    P = load(pred, df)
    np.savez_compressed(OUT / "finetune_gpu_predictions.npz",
                        **{f"{n}_{arm}": P[n][arm].astype(np.float16) for n in NETS for arm in ARMS})
    labels = {n: {arm: P[n][arm].argmax(3) for arm in ARMS} for n in NETS}   # seeds x views x photos
    labels["vote of five"] = {arm: np.stack([np.stack([vote(np.stack([P[n][arm][s, v] for n in NETS]))
                                                       for v in range(len(views(arm)))]) for s in SEEDS])
                              for arm in ARMS}
    rows, diffs = [], []
    for model, L in labels.items():
        hit = {}
        for arm in ARMS:
            for j, v in enumerate(views(arm)):
                h = L[arm][:, j] == y                                       # seeds x photos
                hit.setdefault((arm, v.rstrip("012")), []).append(h.mean(0))
                bg = (L[arm][:, j] == y[d[v]]).mean() if v in OTHERS else np.nan
                rows.append(dict(model=model, arm=arm, test=v.rstrip("012"), acc=100 * h.mean(),
                                 seed_sd=100 * h.mean(1).std(), says_background_species=100 * bg))
        h = {k: np.mean(v, 0) for k, v in hit.items()}
        for a, b in PAIRS:
            x = h[a] - h[b]
            lo, hi = 100 * ci(x, g)
            diffs.append(dict(model=model, a=" / ".join(a), b=" / ".join(b), points=100 * x.mean(), low=lo, high=hi))
    r = pd.DataFrame(rows).groupby(["model", "arm", "test"], sort=False).mean().reset_index()
    r.round(2).to_csv(OUT / "finetune_gpu.csv", index=False)
    dd = pd.DataFrame(diffs)
    dd.round(2).to_csv(OUT / "finetune_gpu_differences.csv", index=False)
    r["where"] = r.arm + " / " + r.test
    print(r.pivot(index="where", columns="model", values="acc").loc[r["where"].unique(), list(labels)].round(1).to_string())
    print()
    print(r[r.test == "other"].pivot(index="arm", columns="model", values="says_background_species")[list(labels)]
          .round(1).to_string())
    print()
    print(dd.round(1).to_string())


if __name__ == "__main__":
    main()
