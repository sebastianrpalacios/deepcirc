import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dgd.utils.utils5 import pt_to_in

EDGE_COL, EDGE_W = "#58595B", 0.5


def _style(ax):
    for spine in ax.spines.values():
        spine.set_color(EDGE_COL)
        spine.set_linewidth(EDGE_W)
    ax.tick_params(direction="out", length=4, width=EDGE_W, colors=EDGE_COL, pad=1)


def _save(fig, stem):
    for ext in ("pdf", "svg"):
        out = stem.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print("Saved:", out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True,
                    help="bandpass_nngpa.py output folder for the finished run.")
    ap.add_argument("--circuit_name", default="bandpass_pipeline_test_3gate",
                    help="--circuit_name used for that run (file-name prefix).")
    ap.add_argument("--label", default="B", help="Band label (default B).")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cn, lab = args.circuit_name, args.label

    plt.rcParams.update({
        "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
        "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })

    csv_path = run_dir / f"{cn}_band_{lab}_designs.csv"
    df = pd.read_csv(csv_path)
    ranks = df["rank"].to_numpy()
    scores = df["score"].to_numpy(dtype=float)
    growths = df["growth"].to_numpy(dtype=float)

    def _top_designs_fig(kind):
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(pt_to_in(230), pt_to_in(150)), dpi=250, sharex=True)

        if kind == "bar":
            ax1.bar(ranks, scores, color="gainsboro", alpha=0.7,
                    edgecolor=EDGE_COL, linewidth=EDGE_W)
            ax2.bar(ranks, growths, color="gainsboro", alpha=0.7,
                    edgecolor=EDGE_COL, linewidth=EDGE_W)
        else:
            ax1.scatter(ranks, scores, s=14, c=EDGE_COL, edgecolors="none")
            ax2.scatter(ranks, growths, s=14, c=EDGE_COL, edgecolors="none")
            ax1.margins(x=0.02)

        ax1.set_yscale("log")
        ax1.set_ylim(bottom=max(scores.min() * 0.97, 1e-6), top=scores.max() * 1.05)
        ax1.set_ylabel("Score (log)")
        ax1.set_title(f"Band {lab}: top {len(df)} designs by score ({kind}, log y)")
        _style(ax1)

        g_pad = (growths.max() - growths.min()) * 0.08 or 0.01
        ax2.set_ylim(growths.min() - g_pad, growths.max() + g_pad)
        ax2.set_xlabel("Rank"); ax2.set_ylabel("Growth")
        _style(ax2)

        fig.tight_layout(pad=0.3, h_pad=0.5)
        return fig

    if len(df) == 0:
        print(f"No designs passed the strict band {lab} criteria -- skipping "
              f"top-designs bar/scatter plots.")
    else:
        _save(_top_designs_fig("bar"),
              run_dir / f"{cn}_band_{lab}_top_scores_bar_logy")
        _save(_top_designs_fig("scatter"),
              run_dir / f"{cn}_band_{lab}_top_scores_scatter_logy")

    pkl_path = run_dir / f"{cn}_band_detector_all_results.pkl"
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)
    results = payload["results"]
    results_sorted = sorted(results, key=lambda r: r["perm"])
    idx = np.arange(len(results_sorted))
    score_all = np.array([r["bands"][lab]["score"] for r in results_sorted], dtype=float)
    pass_all = np.array([bool(r["bands"][lab]["passes"]) for r in results_sorted])

    pos = score_all > 0
    fig, ax = plt.subplots(figsize=(pt_to_in(270), pt_to_in(200)), dpi=250)
    ax.scatter(idx[pos & ~pass_all], score_all[pos & ~pass_all], s=4, c="red",
               alpha=0.6, edgecolors="none", label="fails criteria")
    ax.scatter(idx[pos & pass_all], score_all[pos & pass_all], s=4, c="blue",
               alpha=0.6, edgecolors="none", label="passes criteria")
    ax.set_yscale("log")
    ax.set_xlabel("Part assignment (lexicographic index)")
    ax.set_ylabel("Verified score (log scale)")
    n_zero = int((~pos).sum())
    ax.set_title(f"Band {lab}: verified score vs part assignment "
                 f"(n={len(results_sorted)}, {int(pass_all.sum())} pass"
                 + (f", {n_zero} zero-score omitted" if n_zero else "") + ")")
    ax.legend()
    _style(ax)
    plt.tight_layout()
    _save(fig, run_dir / f"{cn}_band_{lab}_candidates_score_vs_permutation_logy")


if __name__ == "__main__":
    main()
