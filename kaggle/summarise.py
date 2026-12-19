"""Summarise a Kaggle fine-tuning run: python kaggle/summarise.py <folder with pred/*.npy> [five|more]

five: finetune_gpu.py (the five networks of Sawarkar et al.); more: finetune_more.py (six more networks, DINOv3
included), which also adds a vote of all eleven networks from the saved predictions of the first run.
Each prediction file is views x test photos x 9 for one network, set-up, fold and seed. Accuracy is averaged over the
three seeds; votes are taken per seed. Intervals resample whole photo groups, as in finetune.py.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exploration"))
from finetune import ARMS as ALL_ARMS, views
from multi_features import NETS as FIVE, OTHERS, OUT, all_donors
from voting_test import ci, vote
from common import N_FOLDS

SEEDS = [0, 1, 2]
RUNS = {"five": (FIVE, list(ALL_ARMS), "finetune_gpu", "vote of five"),
        "more": (["densenet121", "efficientnet_b0", "inception_v3", "mobilenet_v2", "convnext_tiny", "dinov3_vits16"],
                 ["normal", "backgrounds", "random"], "finetune_more", "vote of six")}
PAIRS = [(("random", "full"), ("normal", "full")), (("normal", "same"), ("normal", "other")),
         (("backgrounds", "other"), ("normal", "other")), (("backgrounds", "full"), ("normal", "full")),
         (("roi", "roi"), ("normal", "full")), (("roi", "roi"), ("backgrounds", "full")),
         (("roi", "roi"), ("backgrounds", "other"))]


def load(pred, df, nets, arms):
    """P[net][arm]: seeds x views x photos x 9, every photo predicted by the fold that held it out."""
    P = {}
    for n in nets:
        for arm in arms:
            col = ALL_ARMS[arm]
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
    nets, arms, name, vname = RUNS[sys.argv[2] if len(sys.argv) > 2 else "five"]
    df = pd.read_csv(OUT / "split.csv")
    y, g, d = df.label.to_numpy(), df.group.to_numpy(), all_donors(df)
    P = load(pred, df, nets, arms)
    np.savez_compressed(OUT / f"{name}_predictions.npz",
                        **{f"{n}_{arm}": P[n][arm].astype(np.float16) for n in nets for arm in arms})

    def voted(P, nets):
        return {arm: np.stack([np.stack([vote(np.stack([P[n][arm][s, v] for n in nets]))
                                         for v in range(len(views(arm)))]) for s in SEEDS]) for arm in arms}

    labels = {n: {arm: P[n][arm].argmax(3) for arm in arms} for n in nets}   # seeds x views x photos
    labels[vname] = voted(P, nets)
    if name != "finetune_gpu":
        old = np.load(OUT / "finetune_gpu_predictions.npz")
        for n in FIVE:
            P[n] = {arm: old[f"{n}_{arm}"].astype(np.float32) for arm in arms}
        labels["vote of eleven"] = voted(P, FIVE + nets)
    pairs = [(a, b) for a, b in PAIRS if a[0] in arms and b[0] in arms]
    rows, diffs = [], []
    for model, L in labels.items():
        hit = {}
        for arm in arms:
            for j, v in enumerate(views(arm)):
                h = L[arm][:, j] == y                                       # seeds x photos
                hit.setdefault((arm, v.rstrip("012")), []).append(h.mean(0))
                bg = (L[arm][:, j] == y[d[v]]).mean() if v in OTHERS else np.nan
                rows.append(dict(model=model, arm=arm, test=v.rstrip("012"), acc=100 * h.mean(),
                                 seed_sd=100 * h.mean(1).std(), says_background_species=100 * bg))
        h = {k: np.mean(v, 0) for k, v in hit.items()}
        for a, b in pairs:
            x = h[a] - h[b]
            lo, hi = 100 * ci(x, g)
            diffs.append(dict(model=model, a=" / ".join(a), b=" / ".join(b), points=100 * x.mean(), low=lo, high=hi))
    r = pd.DataFrame(rows).groupby(["model", "arm", "test"], sort=False).mean().reset_index()
    r.round(3).to_csv(OUT / f"{name}.csv", index=False)
    dd = pd.DataFrame(diffs)
    dd.round(3).to_csv(OUT / f"{name}_differences.csv", index=False)
    r["where"] = r.arm + " / " + r.test
    print(r.pivot(index="where", columns="model", values="acc").loc[r["where"].unique(), list(labels)].round(1).to_string())
    print()
    print(r[r.test == "other"].pivot(index="arm", columns="model", values="says_background_species")[list(labels)]
          .round(1).to_string())
    print()
    print(dd.round(1).to_string())


if __name__ == "__main__":
    main()
