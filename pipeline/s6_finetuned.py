"""Main comparison again, on fine-tuned ResNet18 features: python pipeline/s6_finetuned.py <folder with feat/>

The features come from kaggle/features_gpu.py: one ResNet18 per fold and seed, fine-tuned on s3_train's inner training
photos only. Each (fold, seed) job here uses the features of the network for that fold and seed, and otherwise
s3_train.run unchanged, so training, model selection and batches match the frozen-feature comparison.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import s3_train
from common import N_FOLDS, OUT

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exploration"))
FEAT = None


def job(j):
    kind, fold, seed = j
    X = np.load(FEAT / f"fold{fold}_seed{seed}.npy").astype(np.float32)
    s3_train._data = (pd.read_csv(OUT / "split.csv"), X)
    rec, te, pred = s3_train.run(("finetuned", kind, 6, 2, fold, seed, 1.))
    return rec, te, pred


def init(feat):
    global FEAT
    FEAT = feat
    import torch
    torch.set_num_threads(1)


def main():
    feat = Path(sys.argv[1]) / "feat"
    from voting_test import ci
    df = pd.read_csv(OUT / "split.csv")
    y, g = df.label.to_numpy(), df.group.to_numpy()
    jobs = [(k, f, s) for k in s3_train.KINDS for f in range(N_FOLDS) for s in s3_train.SEEDS]
    recs, hit = [], {}
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2), initializer=init, initargs=(feat,)) as ex:
        for i, (rec, te, pred) in enumerate(ex.map(job, jobs)):
            recs.append(rec)
            hit.setdefault((rec["kind"], rec["seed"]), np.zeros(len(y)))[te] = pred == y[te]
            if (i + 1) % 15 == 0:
                print(i + 1, "/", len(jobs), flush=True)
    r = pd.DataFrame(recs)
    r.to_csv(OUT / "finetuned_runs.csv", index=False)
    print(r.groupby("kind", sort=False)[["acc", "f1"]].agg(["mean", "std"]).round(3).to_string())
    h = {k: np.mean([hit[(k, s)] for s in s3_train.SEEDS], 0) for k in s3_train.KINDS}
    rows = []
    for q in ("q_zz", "q_ry"):
        for c in ("c_twin", "c_dense", "none"):
            x = h[q] - h[c]
            lo, hi = ci(x, g)
            rows.append(dict(a=q, b=c, difference=x.mean(), low=lo, high=hi))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "finetuned_differences.csv", index=False)
    print(d.round(3).to_string())


if __name__ == "__main__":
    main()
