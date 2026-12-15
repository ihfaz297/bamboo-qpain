"""Summary tables (results/summary.md) and figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import *

NAMES = {"q_zz": "Quantum (ZZ)", "q_ry": "Quantum (RY)", "c_twin": "Classical twin", "c_dense": "Classical dense", "none": "No middle layer"}
COL = {"q_zz": "#7b3294", "q_ry": "#0072b2", "c_twin": "#d55e00", "c_dense": "#009e73", "none": "#777777"}
MARK = dict(zip(NAMES, "osD^v"))


def table(df):
    d = df.reset_index()
    return "\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in d.to_numpy()])


def pm(g, c):
    return g[c].mean().map("{:.3f}".format) + " ± " + g[c].std().map("{:.3f}".format)


def main():
    sp, r = pd.read_csv(OUT / "split.csv"), pd.read_csv(OUT / "runs.csv")
    chk, noise = pd.read_csv(OUT / "split_check.csv"), pd.read_csv(OUT / "noise.csv")
    oof = pd.read_csv(OUT / "oof_predictions.csv")
    main_ = r[r.exp == "main"]
    byfold = main_.groupby(["kind", "fold"], sort=False)[["acc", "f1", "mid_params"]].mean().reset_index()
    g = byfold.groupby("kind", sort=False)
    t = pd.DataFrame({"middle params": g.mid_params.first().astype(int), "accuracy": pm(g, "acc"), "macro-F1": pm(g, "f1")})
    t.index = t.index.map(NAMES)

    # paired differences in pooled out-of-fold accuracy; resample whole photo groups
    oof["ok"] = (oof.pred.to_numpy() == sp.label.to_numpy()[oof.idx]).astype(float)
    ok = oof.groupby(["idx", "kind"]).ok.mean().unstack().sort_index()
    grp = sp.group.to_numpy()[ok.index]
    size = np.bincount(grp)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(size), (10000, len(size)))
    rows = []
    for a in ("q_zz", "q_ry"):
        for b in ("c_twin", "c_dense", "none"):
            d = (ok[a] - ok[b]).to_numpy()
            s = np.bincount(grp, d)
            bs = s[draws].sum(1) / size[draws].sum(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append({"comparison": f"{NAMES[a]} − {NAMES[b]}", "difference": f"{d.mean():+.3f}", "95% CI": f"[{lo:+.3f}, {hi:+.3f}]"})
    cmp_ = pd.DataFrame(rows).set_index("comparison")

    best = oof.merge(sp[["species", "ext"]], left_on="idx", right_index=True)
    per = best.groupby(["species", "kind"]).ok.mean().unstack()[list(NAMES)].rename(columns=NAMES).round(3)
    ext = best[best.species == "Bhudum"].groupby(["ext", "kind"]).ok.mean().unstack()[list(NAMES)].rename(columns=NAMES).round(3)
    low = pd.concat([r[r.exp == "lowdata"], main_]).groupby(["frac", "kind"]).acc.mean().unstack()[list(NAMES)]
    sw = r[r.exp == "sweep"].groupby(["kind", "layers", "nq"]).acc.mean().unstack().round(3)
    ch = chk.groupby("split", sort=False)
    nz = noise[noise["mode"] == "1024 shots"].groupby(["kind", "p2"]).acc.mean().unstack(0)
    cx = noise.groupby("kind").cx.first()

    (OUT / "summary.md").write_text("\n\n".join([
        "# Results", f"{len(sp)} unique images, {sp.group.nunique()} photo groups, {N_FOLDS}-fold grouped cross-validation.",
        "## Split check (logistic regression on 512 features)", table(pd.DataFrame({"accuracy": pm(ch, "acc"), "macro-F1": pm(ch, "f1")})),
        "## Main comparison (mean ± SD over folds, 3 seeds averaged)", table(t),
        "## Paired accuracy differences (bootstrap over photo groups)", table(cmp_),
        "## Accuracy by training fraction", table(low.rename(columns=NAMES).round(3)),
        "## Circuit size: accuracy by qubits (1 seed)", table(sw),
        f"## Gate noise, 1024 shots (CX gates: ZZ {cx['q_zz']}, RY {cx['q_ry']})", table(nz.rename(columns=NAMES).round(3)),
        "## Recall by species", table(per), "## Bhudum recall by file type", table(ext)]), encoding="utf-8")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for k in NAMES:
        ax[0].plot(low.index * 100, low[k], marker=MARK[k], color=COL[k], label=NAMES[k])
    ax[0].set(xlabel="Training images used (%)", ylabel="Accuracy", title="Less training data")
    for k in nz:
        ax[1].plot(nz.index * 100, nz[k], marker=MARK[k], color=COL[k], label=NAMES[k])
        base = low.loc[1., "c_twin"]
    ax[1].axhline(base, ls="--", color=COL["c_twin"], label="Classical twin (no noise)")
    ax[1].set(xlabel="Two-qubit gate error (%)", title="Simulated gate noise")
    q = r[(r.exp == "sweep") & (r.layers == 2)].groupby(["kind", "nq"]).acc.mean().unstack(0)
    for k in q:
        ax[2].plot(q.index, q[k], marker=MARK[k], color=COL[k], label=NAMES[k])
    ax[2].set(xlabel="Qubits / bottleneck width", title="Model width (2 layers)", xticks=[4, 6, 8])
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "figures.png", dpi=200)
    print((OUT / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
