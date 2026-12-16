"""Results figure for the paper: python paper/make_figure.py  ->  paper/fig_results.pdf

(a) fine-tuned CNNs under each test, single networks in gray and the five-network vote in blue;
(b) the five middle layers on frozen and on fine-tuned ResNet18 features.
Numbers come from results/finetune_gpu.csv, results/runs.csv and results/finetuned_runs.csv.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
BLUE, GRAY, TEXT, TEXT2, GRID = "#257de0", "#8c8c8c", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.size": 0, "pdf.fonttype": 42,
})


def panel_a(ax):
    ft = pd.read_csv(R / "finetune_gpu.csv")
    rows = [("random", "full", "Random split (leaky)"),
            ("normal", "full", "Grouped split"),
            ("roi", "roi", "Stem only"),
            ("normal", "same", "Stem on same-species background"),
            ("normal", "other", "Stem on other-species background"),
            ("backgrounds", "other", "Stem on other-species background,\ntrained with random backgrounds")]
    for i, (arm, test, _) in enumerate(rows):
        d = ft[(ft.arm == arm) & (ft.test == test)]
        nets = d[d.model != "vote of five"].acc
        vote = d[d.model == "vote of five"].acc.item()
        ax.scatter(nets, [i] * len(nets), s=14, color=GRAY, zorder=2, linewidths=0,
                   label="Single network" if i == 0 else None)
        ax.scatter([vote], [i], s=30, color=BLUE, zorder=3, edgecolors="white", linewidths=0.8,
                   label="Vote of five" if i == 0 else None)
        ax.annotate(f"{vote:.1f}", (vote, i), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=7, color=TEXT)
    ax.set_yticks(range(len(rows)), [r[2] for r in rows])
    ax.set_xlim(40, 103)
    ax.set_title("(a) Fine-tuned CNNs, accuracy (%)", loc="left", fontsize=8.5, color=TEXT)
    ax.legend(loc="upper left", frameon=False, fontsize=7, handletextpad=0.2, borderaxespad=0.1)


def panel_b(ax):
    fr = pd.read_csv(R / "runs.csv")
    fr = fr[fr.exp == "main"].groupby("kind").acc.mean() * 100
    tu = pd.read_csv(R / "finetuned_runs.csv").groupby("kind").acc.mean() * 100
    rows = [("q_zz", "ZZ circuit (18 parameters)"), ("q_ry", "$R_Y$ circuit (18)"),
            ("c_twin", "Classical twin (18)"), ("c_dense", "Classical dense (42)"), ("none", "No middle layer (0)")]
    for i, (k, _) in enumerate(rows):
        ax.plot([fr[k], tu[k]], [i, i], color=GRID, lw=2, zorder=1, solid_capstyle="round")
        ax.scatter([fr[k]], [i], s=22, color=GRAY, zorder=2, linewidths=0, label="Frozen features" if i == 0 else None)
        ax.scatter([tu[k]], [i], s=30, color=BLUE, zorder=3, edgecolors="white", linewidths=0.8,
                   label="Fine-tuned features" if i == 0 else None)
        ax.annotate(f"{tu[k]:.1f}", (tu[k], i), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=7, color=TEXT)
    ax.axhline(1.5, color=GRID, lw=0.8, zorder=0)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.set_xlim(20, 100)
    ax.set_title("(b) Middle layers on ResNet18 features, accuracy (%)", loc="left", fontsize=8.5, color=TEXT)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.17), frameon=False, fontsize=7, handletextpad=0.2, borderaxespad=0.1)


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.15), gridspec_kw=dict(wspace=0.95))
    panel_a(a)
    panel_b(b)
    for ax in (a, b):
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", pad=3)
    fig.savefig(Path(__file__).with_name("fig_results.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(Path(__file__).with_name("fig_results_preview.png"), bbox_inches="tight", pad_inches=0.02, dpi=200)


if __name__ == "__main__":
    main()
