import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch as th
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.ticker import FixedLocator, FormatStrFormatter
from mpl_toolkits.mplot3d import Axes3D  
from dgd.utils.utils5 import (
    propagate_signals_and_calculate_toxixity_bandpass,
    generate_and_filter_permutations_v2,
    save_valid_permutations,
    load_valid_permutations,
    pt_to_in,
    plot_circuit_with_parts_layered,
)
from dgd.utils.nnassignments import (
    RegressionNN,
    TrainJob,
    run_one_job,
    load_model,
    load_losses,
    save_accumulated_results,
)
from band_detector_criteria import (
    REFERENCE_ATC_BANDS,
    THRESHOLD_PRESETS,
    OUTPUT_SCALE_C,
    AMPLITUDE_SCALE,
    _assign_parts,
    _thirds_bands,
    _resolve_bands,
    _parse_bands,
    _part_names,
    evaluate_design,
)
import pickle
import pandas as pd
import json
from tqdm import tqdm
import time
import multiprocessing as mp
import concurrent.futures
import random
from sklearn.metrics import mean_squared_error, r2_score
import csv
import argparse
import socket


def _full_score_and_growth(G, inp, out, full_low, full_high, gate_toxicity_df,
                           n_sweep, composition, input_scale=1.0):

    x_vals = np.logspace(np.log10(max(full_low, 1e-6)), np.log10(max(full_high, 1e-5)), n_sweep)
    out_vals = []
    worst_growth = 1.0
    for x in x_vals:
        try:
            output_signals, _, _, multiplied = propagate_signals_and_calculate_toxixity_bandpass(
                G, {inp: x * input_scale}, gate_toxicity_df, composition=composition)
        except Exception:
            output_signals, multiplied = {}, 1.0
        out_vals.append(float(output_signals.get(out, 0.0)))
        if multiplied < worst_growth:
            worst_growth = multiplied

    peak = max(out_vals) / OUTPUT_SCALE_C
    edge_lo = out_vals[0] / OUTPUT_SCALE_C
    edge_hi = out_vals[-1] / OUTPUT_SCALE_C
    score = peak / max(edge_lo, edge_hi, 1e-12)

    return float(score), float(worst_growth)


def _eval_batch(batch_data):
    (batch_id, G_template, permutations, df, inp, out, full_low, full_high,
     n_sweep, composition, gate_toxicity_df, input_scale) = batch_data
    results = []
    for perm in permutations:
        G_test = _assign_parts(G_template, perm, df)
        score, growth = _full_score_and_growth(G_test, inp, out, full_low, full_high,
                                               gate_toxicity_df, n_sweep, composition,
                                               input_scale=input_scale)
        results.append({"score": score, "growth": growth, "permutation": perm})
    return batch_id, results


def _eval_strict_batch(batch_data):
    (batch_id, G_template, permutations, df, inp, out, full_low, full_high,
     gate_toxicity_df, bands, peak_min, growth_min, composition, n_sweep,
     input_scale, output_scale) = batch_data
    results = [
        evaluate_design(G_template, tuple(int(p) for p in perm), df, inp, out,
                         full_low, full_high, gate_toxicity_df, bands, peak_min, growth_min,
                         composition, n_sweep, input_scale=input_scale, output_scale=output_scale)
        for perm in permutations
    ]
    return batch_id, results


JR_COLOR_MAPPING = {
    "JR1":  "#1f77b4",
    "JR2":  "#ff7f0e",
    "JR4":  "#2ca02c",
    "JR6":  "#d62728",
    "JR7":  "#9467bd",
    "JR8":  "#8c564b",
    "JR9":  "#e377c2",
    "JR10": "#7f7f7f",
    "JR11": "#bcbd22",
    "JR12": "#17becf",
}


def _plot_band_designs(output_dir, circuit_name, label, blow, bhigh,
                        band_designs, all_results, top_n, peak_min, growth_min,
                        topology_networkx, df, inp, out, full_low, full_high,
                        gate_toxicity_df, composition, input_scale=1.0,
                        output_scale=AMPLITUDE_SCALE):
    plt.rcParams.update({
        "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
        "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "pdf.use14corefonts": False, "svg.fonttype": "none",
    })
    edge_col, edge_w = "#58595B", 0.5

    def _style(ax):
        for spine in ax.spines.values():
            spine.set_color(edge_col); spine.set_linewidth(edge_w)
        ax.tick_params(direction="out", length=4, width=edge_w, colors=edge_col, pad=1)

    top_for_plot = band_designs[:top_n]
    ranks       = list(range(1, len(top_for_plot) + 1))
    scores_top  = [r["bands"][label]["score"] for r in top_for_plot]
    growths_top = [r["growth"] for r in top_for_plot]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(pt_to_in(240), pt_to_in(240)), dpi=250)
    fig.tight_layout(pad=4.0)

    for ax, values, ylabel, title in (
        (ax1, scores_top, "Score", f"Band {label}: top {len(top_for_plot)} designs by score"),
        (ax2, growths_top, "Growth", "Corresponding growth (toxicity)"),
    ):
        bars = ax.bar(ranks, values, color="gainsboro", alpha=0.7,
                      edgecolor=edge_col, linewidth=edge_w)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=5, rotation=90)
        ax.set_xlabel("Rank"); ax.set_ylabel(ylabel); ax.set_title(title)
        _style(ax)

    plt.tight_layout()
    fig.savefig(output_dir / f"{circuit_name}_band_{label}_top_scores_bar.pdf",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    peak_all   = np.array([r["bands"][label]["peak"] for r in all_results])
    growth_all = np.array([r["growth"] for r in all_results])
    pass_all   = np.array([r["bands"][label]["passes"] for r in all_results])

    fig, ax = plt.subplots(figsize=(pt_to_in(190), pt_to_in(160)), dpi=250)
    ax.scatter(growth_all[~pass_all], peak_all[~pass_all], s=4, c="red", alpha=0.6,
               edgecolors="none", label="fails criteria")
    ax.scatter(growth_all[pass_all], peak_all[pass_all], s=4, c="blue", alpha=0.6,
               edgecolors="none", label="passes criteria")
    ax.axvline(growth_min, linestyle="--", linewidth=0.5, color=edge_col)
    ax.axhline(peak_min, linestyle="--", linewidth=0.5, color=edge_col)
    ax.set_xlabel("Growth (toxicity, higher = better)")
    ax.set_ylabel("Band-local peak (higher = better)")
    ax.set_title(f"Band {label}: strict-verified candidate pool "
                 f"(n={len(all_results)}, dashed = peak_min/growth_min)")
    ax.legend()
    _style(ax)
    plt.tight_layout()
    fig.savefig(output_dir / f"{circuit_name}_band_{label}_candidates_peak_vs_growth.pdf",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    plot_high = max(full_high, 50.0)
    x_vals = np.logspace(np.log10(max(full_low, 1e-6)), np.log10(max(plot_high, 1e-5)), 200)
    input_name = topology_networkx.nodes[inp].get("name", str(inp))
    input_names = {n: d["name"] for n, d in topology_networkx.nodes(data=True)
                   if d.get("type") == "input" and "name" in d}
    top_k = min(5, len(band_designs))

    for rank, r in enumerate(band_designs[:top_k], 1):
        G_r = _assign_parts(topology_networkx, r["perm"], df)

        topo_stem = f"{circuit_name}_band_{label}_design_rank{rank}_topology"
        topo_path = plot_circuit_with_parts_layered(
            G_r, outdir=str(output_dir), name=topo_stem, fmt="pdf",
            rankdir="LR", input_names=input_names, color_mapping=JR_COLOR_MAPPING,
        )
        print(f"  Saved: {topo_path}")

        parts_pkl_path = output_dir / f"{circuit_name}_band_{label}_design_rank{rank}_topology_with_parts_assigned.pkl"
        with open(parts_pkl_path, "wb") as f:
            pickle.dump(G_r, f)
        print(f"  Saved: {parts_pkl_path}")

        out_vals_r = []
        for x in x_vals:

            output_signals, _, _, _ = propagate_signals_and_calculate_toxixity_bandpass(
                G_r, {inp: x * input_scale}, gate_toxicity_df, composition=composition)
            out_vals_r.append(float(output_signals.get(out, 0.0)) / OUTPUT_SCALE_C * output_scale)

        for yscale, suffix in (("linear", ""), ("log", "_logy")):
            fig, ax = plt.subplots(figsize=(pt_to_in(200), pt_to_in(140)), dpi=250)
            ax.plot(x_vals, out_vals_r, color="#417FF1", linewidth=1.0)
            ax.axvspan(blow, bhigh, color="orange", alpha=0.15, label=f"Band {label}")
            ax.set_xscale("log")
            ax.set_yscale(yscale)
            ax.set_xlabel(f"Input concentration ({input_name})")
            ax.set_ylabel("Output (RPU)")
            ax.set_title(f"Band {label} — rank #{rank}: {_part_names(r['perm'], df)}\n"
                         f"score={r['bands'][label]['score']:.3f}  "
                         f"peak={r['bands'][label]['peak']:.3f}  growth={r['growth']:.3f}")
            ax.legend()
            _style(ax)
            plt.tight_layout()
            fig.savefig(output_dir / f"{circuit_name}_band_{label}_design_rank{rank}_sweep{suffix}.pdf",
                        dpi=300, bbox_inches="tight")
            plt.close(fig)


def _plot_candidates_3d_and_projections(output_dir, circuit_name, label, all_results,
                                         peak_min, growth_min):

    results_sorted = sorted(all_results, key=lambda r: r["perm"])
    idx = np.arange(len(results_sorted))
    growth = np.array([r["growth"] for r in results_sorted])
    peak = np.array([r["bands"][label]["peak"] for r in results_sorted])
    score = np.array([r["bands"][label]["score"] for r in results_sorted])
    passes = np.array([r["bands"][label]["passes"] for r in results_sorted])
    n_pass = int(passes.sum())

    AXIS_HEX = "#585858"
    LINEWIDTH = 0.5
    axis_rgba = mcolors.to_rgba(AXIS_HEX, 1)
    edge_rgba = mcolors.to_rgba(AXIS_HEX, 1.0)

    plt.rcParams.update({
        "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
        "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "pdf.use14corefonts": False, "svg.fonttype": "none",
    })

    coldest, cold, middle, warm, warmest = "#1D70F6", "#7399D6", "#97BBB1", "#75C697", "#35DD54"
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "coolwarm_mid",
        [(0.00, coldest), (0.20, cold), (0.50, middle), (0.75, warm), (1.00, warmest)],
        N=256)

    def limits_with_pad(data, frac):
        data = np.asarray(data)
        lo, hi = float(np.nanmin(data)), float(np.nanmax(data))
        span = hi - lo
        if span <= 0:
            base = max(abs(hi), 1.0)
            return lo - base * frac, hi + base * frac
        pad = span * frac
        return lo - pad, hi + pad

    norm = mcolors.Normalize(vmin=peak.min(), vmax=peak.max())

    fig = plt.figure(figsize=(pt_to_in(270), pt_to_in(270)), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    ax.grid(False)

    ax.zaxis.pane.set_zorder(10)
    ax.zaxis.pane.set_alpha(1.0)
    ax.zaxis.pane.set_edgecolor(edge_rgba)
    ax.zaxis.pane.set_linewidth(LINEWIDTH)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('w')
    ax.yaxis.pane.set_edgecolor('w')

    ax.scatter(idx, growth, peak, s=4, c=peak, cmap=cmap, norm=norm,
               alpha=1, edgecolors="none", rasterized=True, label="Predicted")

    ax.zaxis._axinfo["juggled"] = (1, 2, 0)
    ax.set_xlabel("Candidate index")
    ax.set_ylabel("Growth")
    ax.set_zlabel("Peak")

    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.line.set_color(axis_rgba)
        a.line.set_linewidth(LINEWIDTH)
    for axis in ('x', 'y', 'z'):
        ax.tick_params(axis=axis, which='both', width=LINEWIDTH, colors=axis_rgba)

    ax.zaxis._axinfo["tick"]["inward_factor"] = 0.02
    ax.zaxis._axinfo["tick"]["outward_factor"] = 0.2
    ax.xaxis._axinfo["tick"]["outward_factor"] = -0.2
    ax.xaxis.set_tick_params(direction="out")
    ax.yaxis._axinfo["tick"]["inward_factor"] = -0.0
    ax.yaxis._axinfo["tick"]["outward_factor"] = -0.25
    ax.yaxis.set_tick_params(direction="out")

    mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(mappable, ax=ax, fraction=0.03, pad=0.06, shrink=0.4, aspect=20)
    cbar.outline.set_edgecolor(axis_rgba)
    cbar.outline.set_linewidth(LINEWIDTH)
    cbar.ax.tick_params(which='both', width=LINEWIDTH, colors=axis_rgba)
    cbar.set_label("Band-local peak (calibrated RPU)", fontsize=6, color=axis_rgba)

    xlim = limits_with_pad(idx, 0.0)
    ylim = limits_with_pad(growth, 0.0)
    zlim = limits_with_pad(peak, 0.0)
    zlim = (0, zlim[1])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.set_xticks([])

    N_YTICKS, Y_BORDER_RATIO = 4, 0.35
    y0, y1 = ax.get_ylim()
    d_y = (y1 - y0) / (N_YTICKS - 1 + 2 * Y_BORDER_RATIO)
    g_y = Y_BORDER_RATIO * d_y
    ax.yaxis.set_major_locator(FixedLocator(y0 + g_y + d_y * np.arange(N_YTICKS)))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    ax.view_init(elev=20, azim=115)
    ax.set_proj_type("ortho")
    ax.set_title(
        f"Band {label}: strict-verified candidate pool (n={len(results_sorted)}, "
        f"{n_pass} pass)\npeak_min={peak_min}  growth_min={growth_min}",
        fontsize=6.5, color=axis_rgba)

    fig.savefig(output_dir / f"{circuit_name}_band_{label}_candidates_peak_vs_growth_3d.pdf",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    def _plot_2d_projection(y_data, y_label, cbar_label, out_suffix):
        norm2 = mcolors.Normalize(vmin=y_data.min(), vmax=y_data.max())
        fig2, ax2 = plt.subplots(figsize=(pt_to_in(270), pt_to_in(270)), dpi=150)
        sc = ax2.scatter(idx, y_data, s=3, c=y_data, cmap=cmap, norm=norm2,
                          alpha=1.0, edgecolors="none", rasterized=True, label="Predicted")

        for spine in ax2.spines.values():
            spine.set_linewidth(LINEWIDTH)
            spine.set_edgecolor(axis_rgba)
        ax2.tick_params(axis='both', which='both', width=LINEWIDTH, colors=axis_rgba)
        ax2.set_xlabel("Part assignment (lexicographic index)")
        ax2.set_ylabel(y_label)

        xlim2 = limits_with_pad(idx, 0.02)
        ylim2 = limits_with_pad(y_data, 0.0)
        ax2.set_xlim(*xlim2)
        ax2.set_ylim(*ylim2)

        N_XTICKS, X_BORDER_RATIO = 4, 0.35
        x0, x1 = ax2.get_xlim()
        d_x = (x1 - x0) / (N_XTICKS - 1 + 2 * X_BORDER_RATIO)
        g_x = X_BORDER_RATIO * d_x
        ax2.xaxis.set_major_locator(FixedLocator(x0 + g_x + d_x * np.arange(N_XTICKS)))
        ax2.xaxis.set_minor_locator(FixedLocator([]))
        ax2.xaxis.set_major_formatter(FormatStrFormatter('%.0f'))

        N_YTICKS, Y_BORDER_RATIO = 4, 0.35
        y0, y1 = ax2.get_ylim()
        d_y = (y1 - y0) / (N_YTICKS - 1 + 2 * Y_BORDER_RATIO)
        g_y = Y_BORDER_RATIO * d_y
        ax2.yaxis.set_major_locator(FixedLocator(y0 + g_y + d_y * np.arange(N_YTICKS)))
        ax2.yaxis.set_minor_locator(FixedLocator([]))
        ax2.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

        cbar2 = fig2.colorbar(sc, ax=ax2, fraction=0.03, pad=0.06, shrink=0.9, aspect=20)
        cbar2.outline.set_edgecolor(axis_rgba)
        cbar2.outline.set_linewidth(LINEWIDTH)
        cbar2.ax.tick_params(which='both', width=LINEWIDTH, colors=axis_rgba)
        cbar2.set_label(cbar_label, fontsize=6, color=axis_rgba)

        ax2.set_title(
            f"Band {label}: {y_label.lower()} vs part assignment "
            f"(n={len(results_sorted)}, {n_pass} pass)\n"
            f"peak_min={peak_min}  growth_min={growth_min}",
            fontsize=6.5, color=axis_rgba)

        plt.tight_layout()
        fig2.savefig(output_dir / f"{circuit_name}_band_{label}_candidates_{out_suffix}_vs_permutation.pdf",
                     dpi=300, bbox_inches="tight")
        plt.close(fig2)

    _plot_2d_projection(score, "Score", "Score", "score")
    _plot_2d_projection(growth, "Growth", "Growth", "growth")


def _plot_nn_circuit_score_filter(output_dir, circuit_name, score_pred, growth_pred,
                                   selected_mask, relaxed_score_min, relaxed_growth_min):

    edge_col, edge_w = "#58595B", 0.5

    def _style(ax):
        for spine in ax.spines.values():
            spine.set_color(edge_col)
            spine.set_linewidth(edge_w)
        ax.tick_params(direction="out", length=4, width=edge_w, colors=edge_col, pad=1)

    plt.rcParams.update({
        "font.size": 6, "axes.titlesize": 6, "axes.labelsize": 6,
        "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "pdf.use14corefonts": False, "svg.fonttype": "none",
    })

    fig, ax = plt.subplots(figsize=(pt_to_in(190), pt_to_in(160)), dpi=250)
    ax.scatter(growth_pred[~selected_mask], score_pred[~selected_mask], s=4, c="red", alpha=0.6,
               edgecolors="none", label="filtered out")
    ax.scatter(growth_pred[selected_mask], score_pred[selected_mask], s=4, c="blue", alpha=0.6,
               edgecolors="none", label="selected as candidate")
    ax.axvline(relaxed_growth_min, linestyle="--", linewidth=0.5, color=edge_col)
    ax.axhline(relaxed_score_min, linestyle="--", linewidth=0.5, color=edge_col)
    ax.set_xlabel("Predicted growth (toxicity, higher = better)")
    ax.set_ylabel("Predicted circuit score (full-range, band-agnostic)")
    ax.set_title(
        f"NN prescreen: all {len(score_pred)} valid permutations "
        f"({int(selected_mask.sum())} selected)\n"
        f"dashed = relaxed_score_min={relaxed_score_min} / relaxed_growth_min={relaxed_growth_min}")
    ax.legend()
    _style(ax)
    plt.tight_layout()
    fig.savefig(output_dir / f"{circuit_name}_nn_circuit_score_filter.pdf",
                dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():

    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser()

    parser.add_argument("--topology_pkl",       type=str, required=True,
                        help="Path to optimal_topology.pkl (list containing one DiGraph)")
    parser.add_argument("--circuit_name",        type=str, required=True,
                        help="Name/ID for this circuit (e.g., bandpass_4gate)")
    parser.add_argument("--output_dir",          type=str, required=True,
                        help="Directory where outputs will be written")
    parser.add_argument("--parts_path",          type=str, required=True,
                        help="Path to JR response data JSON")
    parser.add_argument("--percentage",          type=float, default=0.10,
                        help="Fraction of valid permutations used for NN training")
    parser.add_argument("--num_epochs_model",    type=int, default=25,
                        help="Epochs for each NN model (circuit score, toxicity score)")
    parser.add_argument("--n_sweep",             type=int, default=50,
                        help="Sweep points per band-local score / full-range growth sweep")
    parser.add_argument("--compute_valid_permutations", action="store_true",
                        help="Recompute valid permutations instead of loading cached ones")
    parser.add_argument("--plotting",            action="store_true",
                        help="Enable plotting")
    parser.add_argument("--top_n",               type=int, default=20,
                        help="Number of top designs to report PER BAND")
    parser.add_argument("--input_name",          type=str, default=None,
                        help="Override the topology's input node to use this named small "
                             "molecule (e.g. Ara, aTc, IPTG). Requires --inputs_path.")
    parser.add_argument("--inputs_path",         type=str, default=None,
                        help="JSON file with input name/low/high definitions "
                             "(e.g. dgd/data/input_data_3_inputs_DeepCirc.json). "
                             "Required when --input_name is given.")
    parser.add_argument("--composition",         type=str, default="sum_after_hill",
                        choices=["sum_before_hill", "sum_after_hill"],
                        help="Gate composition rule (see propagate_signals_through_graph). "
                             "Must match the composition the topology's originating RL run "
                             "used, for the score to be comparable.")

    parser.add_argument("--growth_path", type=str,
                        default="dgd/data/growth_data_3_inputs_DeepCirc_JRs.json",
                        help="Path to gate growth/toxicity JSON")
    parser.add_argument("--bands", type=str, nargs="+", default=None,
                        help="Named bands as label:low:high. Overrides --band_preset when given. "
                             "This search only ever targets ONE band per run (see "
                             "--target_band) -- multiple bands may be listed here only "
                             "because they come from the same preset resolution as "
                             "band_detector_criteria.py.")
    parser.add_argument("--band_preset", type=str, default="thirds",
                        choices=["thirds", "reference_aTc"],
                        help="Named band-location preset used when --bands is not given.")
    parser.add_argument("--target_band", type=str, default=None,
                        help="Label of the single band to search (e.g. 'B' for the "
                             "reference_aTc preset). Required when --bands/--band_preset "
                             "resolve to more than one band; if only one band resolves, "
                             "it is used automatically.")
    parser.add_argument("--peak_min", type=float, default=None,
                        help="Strict minimum band-local peak height to pass. Overrides "
                             "--threshold_preset when given.")
    parser.add_argument("--growth_min", type=float, default=None,
                        help="Strict minimum worst-case growth fraction to pass. Overrides "
                             "--threshold_preset when given.")
    parser.add_argument("--threshold_preset", type=str, default="reference",
                        choices=sorted(THRESHOLD_PRESETS),
                        help="Strict (peak_min, growth_min) preset applied to the final "
                             "full-simulation candidate check (default 'reference').")
    parser.add_argument("--include_failing", action="store_true",
                        help="Also rank/save candidates that fail the strict peak_min/"
                             "growth_min (marked separately), instead of only passing ones.")
    parser.add_argument("--input_scale", type=float, default=1.0,
                        help="Multiplies the swept input concentration everywhere in this "
                             "script (default 1.0, no change): the Steps 1-4 NN-prescreening "
                             "proxy (_full_score_and_growth) and the Step 5 strict re-check "
                             "(evaluate_design()), so the candidate pool is selected and then "
                             "re-verified on the same effective concentration axis. "
                             "Equivalent to rescaling every input-binding part's Ka by "
                             "1/input_scale. Use this to match a topology/band that was "
                             "calibrated under RL training or plotting with --input_scale "
                             "(e.g. 0.24).")
    parser.add_argument("--output_scale", type=float, default=AMPLITUDE_SCALE,
                        help=f"Passed straight into propagate_signals_through_graph's own "
                             f"output_scale for the Step 5 strict re-check (default "
                             f"{AMPLITUDE_SCALE}, rank #1's fitted experimental-RPU "
                             f"calibration), replacing its internal default of 0.4, so "
                             f"peak/edge_lo/edge_hi come out of the simulator already "
                             f"calibrated. Does NOT change score/ranking (a ratio, "
                             f"invariant to any positive output_scale) -- only shifts what "
                             f"peak_min means in absolute terms. Pass 0.4 to recover the "
                             f"historical (uncalibrated) peak units.")

    parser.add_argument("--relaxed_score_min", type=float, default=1.0,
                        help="Relaxed minimum NN-predicted FULL-RANGE score (band-agnostic "
                             "fold-change proxy, not the target band's own local score) used "
                             "to shrink the search to a candidate pool, before the strict "
                             "full-simulation check. Note score has no strict-criteria "
                             "counterpart (the strict criteria only gate on peak_min/"
                             "growth_min, score is ranking-only) -- this is a standalone "
                             "prefilter threshold, not a relaxation of an existing one.")
    parser.add_argument("--relaxed_growth_min", type=float,
                        default=THRESHOLD_PRESETS["loose"]["growth_min"],
                        help="Relaxed minimum NN-predicted growth used to shrink the search "
                             "to a candidate pool (default matches the 'loose' threshold "
                             "preset's growth_min).")
    parser.add_argument("--min_candidates", type=int, default=2000,
                        help="If fewer than this many permutations pass the relaxed "
                             "thresholds, expand the candidate pool to the top "
                             "--min_candidates by predicted score (restricted to predicted "
                             "growth >= relaxed_growth_min when any exist).")
    parser.add_argument("--list_presets", action="store_true",
                        help="Print available band/threshold presets (resolved against "
                             "--topology_pkl's input range) and exit.")

    args = parser.parse_args()

    if args.input_name is not None and args.inputs_path is None:
        parser.error("--input_name requires --inputs_path")

    hostname = socket.gethostname()
    print(f"Node: {hostname}")
    num_gpus = th.cuda.device_count()
    print(f"GPUs: {num_gpus}")
    for idx in range(num_gpus):
        props = th.cuda.get_device_properties(idx)
        print(f"  GPU {idx}: {props.name} ({props.total_memory // 1024**2} MB)")
    CPUs_alloc = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else int(
        os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    print(f"CPUs allocated: {CPUs_alloc}")

    global_seed = int.from_bytes(os.urandom(4), "little")
    print(f"Global seed: {global_seed}")
    random.seed(global_seed)
    np.random.seed(global_seed)
    th.manual_seed(global_seed)

    circuit_name = args.circuit_name
    output_dir   = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading topology: {args.topology_pkl}")
    with open(args.topology_pkl, "rb") as f:
        obj = pickle.load(f)
    topology_networkx = obj[0] if isinstance(obj, list) else obj

    input_nodes  = [n for n, d in topology_networkx.nodes(data=True) if d.get("type") == "input"]
    output_nodes = [n for n, d in topology_networkx.nodes(data=True) if d.get("type") == "output"]
    gate_nodes   = sorted([n for n in topology_networkx.nodes()
                           if topology_networkx.nodes[n].get("type") not in ("input", "output")])

    if len(input_nodes) != 1 or len(output_nodes) != 1:
        raise ValueError(f"Expected exactly 1 input and 1 output node, "
                          f"found {len(input_nodes)} input(s), {len(output_nodes)} output(s).")
    inp, out = input_nodes[0], output_nodes[0]

    print(f"  Input nodes : {input_nodes}")
    print(f"  Output nodes: {output_nodes}")
    print(f"  Gate nodes  : {gate_nodes}  ({len(gate_nodes)} gates)")
    gate_count = len(gate_nodes)

    if args.input_name is not None:
        with open(args.inputs_path) as f:
            inputs_cfg = json.load(f)
        name_to_range = {
            name: (float(inputs_cfg["inputs"][k]["low"]), float(inputs_cfg["inputs"][k]["high"]))
            for k, name in inputs_cfg["names"].items()
        }
        if args.input_name not in name_to_range:
            raise ValueError(
                f"--input_name {args.input_name!r} not found in {args.inputs_path} "
                f"(available: {sorted(name_to_range)})"
            )
        low, high = name_to_range[args.input_name]
        topology_networkx.nodes[inp]["name"] = args.input_name
        topology_networkx.nodes[inp]["low"]  = low
        topology_networkx.nodes[inp]["high"] = high
        print(f"  Overriding input node {inp} -> name={args.input_name} low={low} high={high}")

    for node, data in topology_networkx.nodes(data=True):
        print(f"  Node {node}: {data}")

    full_low  = float(topology_networkx.nodes[inp].get("low", 0.01))
    full_high = float(topology_networkx.nodes[inp].get("high", 10.0))
    print(f"Full sweep range: [{full_low}, {full_high}]")

    strict_defaults = THRESHOLD_PRESETS[args.threshold_preset]
    peak_min = args.peak_min if args.peak_min is not None else strict_defaults["peak_min"]
    growth_min = args.growth_min if args.growth_min is not None else strict_defaults["growth_min"]

    relaxed_score_min = args.relaxed_score_min
    relaxed_growth_min = args.relaxed_growth_min

    if relaxed_growth_min > growth_min:
        print(f"WARNING: relaxed_growth_min ({relaxed_growth_min}) is stricter than the "
              f"criteria's growth_min ({growth_min}) -- the NN candidate pool may exclude "
              f"designs the strict criteria would pass.")

    bands = _parse_bands(args.bands) if args.bands is not None else _resolve_bands(
        args.band_preset, full_low, full_high)

    if args.target_band is not None:
        matches = [b for b in bands if b[0] == args.target_band]
        if not matches:
            parser.error(f"--target_band {args.target_band!r} not found among resolved "
                         f"bands: {[b[0] for b in bands]}")
        bands = [matches[0]]
    elif len(bands) == 1:
        pass
    elif not args.list_presets:
        parser.error(f"Multiple bands resolved ({[b[0] for b in bands]}); "
                     f"this NN-accelerated search targets a single band -- specify "
                     f"--target_band to pick one (e.g. --target_band {bands[0][0]!r}).")

    if len(bands) == 1:
        print("Target band:", bands[0])

    if args.list_presets:
        print("\nThreshold presets:")
        for name, vals in THRESHOLD_PRESETS.items():
            print(f"  {name:10s} peak_min={vals['peak_min']}  growth_min={vals['growth_min']}")
        print("\nBand presets:")
        print(f"  reference_aTc  {REFERENCE_ATC_BANDS}")
        print(f"  thirds         {_thirds_bands(full_low, full_high)}  "
              f"(resolved for sweep range [{full_low}, {full_high}])")
        return

    print(f"\nLoading parts: {args.parts_path}")
    with open(args.parts_path) as f:
        repressor_data = json.load(f)

    df = pd.DataFrame(repressor_data).reset_index(drop=True)
    print(df.to_string())

    num_classes = len(df)

    protein_groups = []
    for repressor_name in df["Repressor"].unique():
        matching_rows = df[df["Repressor"] == repressor_name].index.tolist()
        if len(matching_rows) > 1:
            protein_groups.append(set(matching_rows))

    print("Protein groups (by row indices):")
    print(protein_groups)

    list_of_gates_indices = list(range(num_classes))

    print(f"\nLoading growth/toxicity data: {args.growth_path}")
    with open(args.growth_path) as f:
        growth_data = json.load(f)
    gate_toxicity_df = pd.DataFrame(growth_data)
    known_gate_names = set(gate_toxicity_df["gate_name"])
    for _, row in df.iterrows():
        name = f"{row['RBS']}_{row['Repressor']}"
        if name not in known_gate_names:
            print(f"WARNING: no growth data for {name}, "
                  f"log_interpolate_growth will default it to growth=1.0")

    DATA_DIR   = output_dir
    parts_stem = Path(args.parts_path).stem
    perm_path  = DATA_DIR / f"valid_permutations_{gate_count}_gates_{parts_stem}.h5"

    if args.compute_valid_permutations or not perm_path.is_file():
        print("\nComputing valid gate permutations …")
        valid_permutations = generate_and_filter_permutations_v2(
            list_of_gates_indices, gate_count, protein_groups, max_per_group=1
        )
        save_valid_permutations(valid_permutations, perm_path)
    else:
        print(f"\nLoading valid permutations from {perm_path}")
        valid_permutations = load_valid_permutations(perm_path)

    print(f"Total valid permutations: {len(valid_permutations)}")
    if valid_permutations:
        print(f"Example permutation: {valid_permutations[0]}")

    num_samples    = round(len(valid_permutations) * args.percentage)
    subsample_size = num_samples
    print(f"Training data subsample: {num_samples} ({args.percentage*100:.0f}% of {len(valid_permutations)})")

    _n_sweep = args.n_sweep

    def _parallel_evaluate(permutations_to_eval, label, out_subdir):
        out_subdir = Path(out_subdir)
        out_subdir.mkdir(parents=True, exist_ok=True)

        batch_size         = 1000
        solutions_per_file = max(batch_size, min(250000, len(permutations_to_eval)))

        existing = [f for f in os.listdir(out_subdir)
                    if f.startswith("results_large_batch_") and f.endswith(".pkl")]
        current_file_number = 0
        solutions_processed = 0
        if existing:
            max_num = max(int(f.split("_")[-1].split(".")[0]) for f in existing)
            current_file_number = max_num + 1
            solutions_processed = current_file_number * solutions_per_file

        remaining = permutations_to_eval[solutions_processed:]
        batches   = [
            (i, topology_networkx, remaining[s:s + batch_size],
             df, inp, out, full_low, full_high, _n_sweep, args.composition, gate_toxicity_df,
             args.input_scale)
            for i, s in enumerate(range(0, len(remaining), batch_size))
        ]
        print(f"  {label}: evaluating {len(permutations_to_eval)} permutations "
              f"in {len(batches)} batches on {CPUs_alloc} cores …")

        accumulated = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=CPUs_alloc) as ex:
            futures = [ex.submit(_eval_batch, b) for b in batches]
            with tqdm(total=len(batches), desc=label, ncols=80) as pbar:
                for fut in concurrent.futures.as_completed(futures):
                    try:
                        _, batch_results = fut.result()
                        accumulated.extend(batch_results)
                        if len(accumulated) >= solutions_per_file:
                            save_accumulated_results(accumulated, current_file_number, str(out_subdir))
                            accumulated = []
                            current_file_number += 1
                    except Exception as e:
                        print(f"Batch error: {e}")
                    pbar.update(1)
        if accumulated:
            save_accumulated_results(accumulated, current_file_number, str(out_subdir))

    def _load_score_growth_results(subdir):
        files = sorted(
            [f for f in os.listdir(subdir) if f.startswith("results_large_batch_") and f.endswith(".pkl")],
            key=lambda x: int(x.split("_")[-1].split(".")[0])
        )
        all_perms, all_scores, all_growths = [], [], []
        for fn in files:
            with open(Path(subdir) / fn, "rb") as f:
                batch = pickle.load(f)
            for r in batch:
                all_perms.append(r["permutation"])
                all_scores.append(r["score"])
                all_growths.append(r["growth"])
        return (np.array(all_perms), np.array(all_scores, dtype=np.float32),
                np.array(all_growths, dtype=np.float32))

    print(f"\n=== Step 1: Evaluating {num_samples} training permutations ===")
    train_data_dir = output_dir / f"{circuit_name}_training_data"

    random_indices        = random.sample(range(len(valid_permutations)), num_samples)
    selected_permutations = [valid_permutations[i] for i in random_indices]

    _parallel_evaluate(selected_permutations, "training eval", train_data_dir)

    permutations_arr, scores_arr, growths_arr = _load_score_growth_results(train_data_dir)
    print(f"Loaded {len(permutations_arr)} evaluated permutations")
    print(f"  score  : min={scores_arr.min():.4f}  max={scores_arr.max():.4f}  mean={scores_arr.mean():.4f}")
    print(f"  growth : min={growths_arr.min():.4f}  max={growths_arr.max():.4f}  mean={growths_arr.mean():.4f}")

    print("\n=== Step 2: Training NN surrogates ===")

    X_all = np.array(permutations_arr, dtype=np.float32)
    y_score_all  = np.log10(np.clip(scores_arr, 1.0, None))     
    y_growth_all = growths_arr.copy()                            

    if len(X_all) >= subsample_size:
        sub_idx = np.sort(np.random.choice(len(X_all), subsample_size, replace=False))
    else:
        sub_idx = np.arange(len(X_all))

    X_sub        = X_all[sub_idx]
    y_score_sub  = y_score_all[sub_idx]
    y_growth_sub = y_growth_all[sub_idx]

    X_sub_tensor = th.from_numpy(X_sub).long()
    X_sub_oh     = F.one_hot(X_sub_tensor, num_classes=num_classes).float()

    train_ratio, val_ratio = 0.80, 0.10
    n_total = X_sub_oh.shape[0]
    n_train = int(train_ratio * n_total)
    n_val   = int(val_ratio   * n_total)

    perm_idx  = np.random.permutation(n_total)
    train_idx = perm_idx[:n_train]
    val_idx   = perm_idx[n_train:n_train + n_val]
    test_idx  = perm_idx[n_train + n_val:]

    print(f"Split → train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")

    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    input_size  = gate_count * num_classes
    hidden_size = 100
    num_layers  = 9
    train_batch_size = round(4096 / 100) if gate_count < 5 else 4096

    n_available = th.cuda.device_count()
    gpu_ids     = list(range(n_available))

    def _train_target_model(target_name, y_sub):
        if y_sub.ndim == 1:
            y_sub = y_sub.reshape(-1, 1)
        output_size = y_sub.shape[1]
        y_sub_tensor = th.from_numpy(y_sub).float()

        X_train = X_sub_oh[train_idx].to(device)
        y_train = y_sub_tensor[train_idx].to(device)
        X_val   = X_sub_oh[val_idx].to(device)
        y_val   = y_sub_tensor[val_idx].to(device)
        X_test  = X_sub_oh[test_idx].to(device)
        y_test  = y_sub_tensor[test_idx].to(device)

        manager = mp.Manager()
        results = manager.dict()
        job = TrainJob(
            name=target_name,
            gpu_id=gpu_ids[0] if gpu_ids else None,
            seed=global_seed,
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=output_size,
            num_layers=num_layers,
            dropout=0.0,
            lr=1e-3,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            num_epochs=args.num_epochs_model,
            batch_size=train_batch_size,
            evaluate_validation_set=True,
            early_stop_patience=10,
            early_stop_min_delta=1e-3,
            out_path=output_dir / f"{circuit_name}_{target_name}_model.pt",
        )
        p = mp.Process(target=run_one_job, args=(job, results))
        p.start(); p.join()

        print(f"Training finished for {target_name} (output_size={output_size}):")
        for name, info in dict(results).items():
            print(f"  {name}: device={info['device']} "
                  f"final={info.get('final_metric', float('nan')):.6f} "
                  f"saved={info['model_path']}")

        model = RegressionNN(input_size, hidden_size, output_size,
                             num_layers=num_layers, dropout=0.0, activation=nn.ReLU)
        load_model(model, output_dir / f"{circuit_name}_{target_name}_model.pt")
        model = model.to(device).eval()

        losses_path = output_dir / f"{circuit_name}_{target_name}_model_losses.pt"
        train_losses, val_losses, _ = load_losses(losses_path)

        if args.plotting:
            fig, ax = plt.subplots(figsize=(5, 3), dpi=250)
            if train_losses is not None and len(train_losses):
                ax.plot(train_losses[:args.num_epochs_model], label="Training",
                        linewidth=0.8, color="#417FF1")
            if val_losses is not None and len(val_losses):
                ax.plot(val_losses[:args.num_epochs_model], label="Validation",
                        linewidth=0.8, color="#E06C4B")
            ax.set_xlabel("Epoch"); ax.set_ylabel("MSE")
            ax.set_title(f"{target_name} model loss"); ax.legend()
            ax.set_yscale("log")
            for sp in ax.spines.values():
                sp.set_color("#58595B"); sp.set_linewidth(0.5)
            plt.tight_layout()
            fig.savefig(output_dir / f"{circuit_name}_{target_name}_loss_curves.pdf",
                        dpi=250, bbox_inches="tight")

        with th.no_grad():
            test_pred = model(X_test).cpu().numpy()
        test_actual = y_test.cpu().numpy()


        with open(output_dir / f"{circuit_name}_{target_name}_test_predictions.pkl", "wb") as f:
            pickle.dump({
                "test_perm": X_sub[test_idx],
                "test_actual": test_actual,
                "test_pred": test_pred,
            }, f)

        test_mse  = mean_squared_error(test_actual, test_pred)
        corrs = [np.corrcoef(test_actual[:, j], test_pred[:, j])[0, 1] for j in range(output_size)]
        test_corr = float(np.mean(corrs))
        test_r2 = r2_score(test_actual, test_pred)
        print(f"\nTest-set {target_name}:")
        print(f"  MSE  = {test_mse:.4f}")
        print(f"  RMSE = {np.sqrt(test_mse):.4f}")
        print(f"  R²   = {test_r2:.4f}")
        print(f"  ρ    = {test_corr:.4f} (mean across {output_size} output(s))")

        pd.DataFrame([{
            "task": target_name, "n": len(test_actual),
            "MSE": test_mse, "RMSE": np.sqrt(test_mse),
            "R2": test_r2, "PearsonR": test_corr
        }]).to_csv(output_dir / f"{circuit_name}_{target_name}_model_performance.csv", index=False)

        if args.plotting:
            fig, ax = plt.subplots(figsize=(4, 4), dpi=250)
            ax.scatter(test_actual.flatten(), test_pred.flatten(), s=30, c="#417FF1",
                       alpha=0.5, edgecolors="none", rasterized=False)
            lo = min(test_actual.min(), test_pred.min())
            hi = max(test_actual.max(), test_pred.max())
            ax.plot([lo, hi], [lo, hi], "--", linewidth=0.5, color="#E06C4B")
            ax.set_xlabel(f"Actual {target_name}")
            ax.set_ylabel(f"Predicted {target_name}")
            ax.set_title(f"NN: predicted vs actual ({output_size} output(s), combined)")
            for sp in ax.spines.values():
                sp.set_color("#58595B"); sp.set_linewidth(0.5)
            plt.tight_layout()
            fig.savefig(output_dir / f"{circuit_name}_{target_name}_predictions_test_set.pdf",
                        dpi=300, bbox_inches="tight")

        return model

    model_score  = _train_target_model("circuit_score", y_score_sub)
    model_growth = _train_target_model("toxicity_score", y_growth_sub)

    print("\n=== Step 3: NN prediction over all valid permutations ===")
    X_valid = th.as_tensor(np.array(valid_permutations, dtype=np.int64), dtype=th.long)
    N_valid = X_valid.shape[0]
    B       = 1_000_000

    score_preds, growth_preds = [], []
    print("Batched NN predictions …")
    t0 = time.time()
    with th.inference_mode():
        for s in range(0, N_valid, B):
            idx_b = X_valid[s:s + B].to(device)
            x_oh  = F.one_hot(idx_b, num_classes=num_classes).float()
            score_preds.append(model_score(x_oh).detach().cpu())
            growth_preds.append(model_growth(x_oh).detach().cpu())
            del idx_b, x_oh
    log_score_pred = th.cat(score_preds).numpy().flatten()  
    growth_pred    = th.cat(growth_preds).numpy().flatten()  
    score_pred     = 10 ** log_score_pred                    
    print(f"Done in {time.time() - t0:.1f}s  — "
          f"best predicted score: {score_pred.max():.4f}, "
          f"best predicted growth: {growth_pred.max():.4f}")

    print("\n=== Step 4: Relaxed candidate selection ===")
    print(f"Relaxed thresholds: score >= {relaxed_score_min}, growth >= {relaxed_growth_min}")
    candidate_mask = (score_pred >= relaxed_score_min) & (growth_pred >= relaxed_growth_min)
    idx_candidates = np.flatnonzero(candidate_mask)
    print(f"Candidates passing relaxed thresholds: {len(idx_candidates)}")

    if len(idx_candidates) < args.min_candidates:
        print(f"Fewer than --min_candidates ({args.min_candidates}); expanding to top "
              f"{args.min_candidates} by predicted score (restricted to predicted "
              f"growth >= {relaxed_growth_min} when any such designs exist).")
        growth_ok = growth_pred >= relaxed_growth_min
        pool = np.flatnonzero(growth_ok) if growth_ok.any() else np.arange(len(growth_pred))
        order = pool[np.argsort(score_pred[pool])[::-1]]
        idx_candidates = order[:args.min_candidates]
        print(f"Expanded candidate pool: {len(idx_candidates)}")

    X_valid_np    = np.array(valid_permutations)
    candidate_perm = [tuple(int(x) for x in X_valid_np[i]) for i in idx_candidates]


    selected_mask = np.zeros(len(valid_permutations), dtype=bool)
    selected_mask[idx_candidates] = True
    with open(output_dir / f"{circuit_name}_nn_prescreen.pkl", "wb") as f:
        pickle.dump({
            "valid_permutations": valid_permutations,
            "score_pred": score_pred,
            "growth_pred": growth_pred,
            "selected_mask": selected_mask,
            "relaxed_score_min": relaxed_score_min,
            "relaxed_growth_min": relaxed_growth_min,
        }, f)

    if args.plotting:
        _plot_nn_circuit_score_filter(output_dir, circuit_name, score_pred, growth_pred,
                                       selected_mask, relaxed_score_min, relaxed_growth_min)

    print(f"\n=== Step 5: Full simulation + strict criteria on {len(candidate_perm)} candidates ===")
    print(f"Strict thresholds: peak >= {peak_min}, growth >= {growth_min}  "
          f"(input_scale={args.input_scale}, output_scale={args.output_scale})")

    batch_size = 200
    batches = [
        (i, topology_networkx, candidate_perm[s:s + batch_size], df, inp, out,
         full_low, full_high, gate_toxicity_df, bands, peak_min, growth_min,
         args.composition, args.n_sweep, args.input_scale, args.output_scale)
        for i, s in enumerate(range(0, len(candidate_perm), batch_size))
    ]
    all_results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=CPUs_alloc) as ex:
        futures = [ex.submit(_eval_strict_batch, b) for b in batches]
        with tqdm(total=len(batches), desc="strict criteria", ncols=80) as pbar:
            for fut in concurrent.futures.as_completed(futures):
                try:
                    _, batch_results = fut.result()
                    all_results.extend(batch_results)
                except Exception as e:
                    print(f"Batch error: {e}")
                pbar.update(1)

    print(f"\n=== Top {args.top_n} designs per band (ranked by score) ===")
    for label, blow, bhigh in bands:
        band_designs = list(all_results)
        if not args.include_failing:
            band_designs = [r for r in band_designs if r["bands"][label]["passes"]]
        band_designs.sort(key=lambda r: -r["bands"][label]["score"])

        csv_path = output_dir / f"{circuit_name}_band_{label}_designs.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["rank", "permutation", "parts", "score", "peak", "growth", "passes"])
            for rank, r in enumerate(band_designs[:args.top_n], 1):
                writer.writerow([rank, list(r["perm"]), _part_names(r["perm"], df),
                                 f"{r['bands'][label]['score']:.4f}",
                                 f"{r['bands'][label]['peak']:.4f}",
                                 f"{r['growth']:.4f}", r["bands"][label]["passes"]])
        n_pass = sum(1 for r in all_results if r["bands"][label]["passes"])
        print(f"\nBand {label} [{blow}, {bhigh}]: {n_pass}/{len(all_results)} candidates pass "
              f"(peak>={peak_min}, growth>={growth_min})")
        print(f"  Saved top {min(args.top_n, len(band_designs))} -> {csv_path}")
        for rank, r in enumerate(band_designs[:5], 1):
            print(f"    {rank}. {_part_names(r['perm'], df)}  "
                  f"score={r['bands'][label]['score']:.4f}  "
                  f"peak={r['bands'][label]['peak']:.4f}  growth={r['growth']:.4f}")

        if args.plotting and band_designs:
            _plot_band_designs(output_dir, circuit_name, label, blow, bhigh,
                                band_designs, all_results, args.top_n,
                                peak_min, growth_min, topology_networkx, df,
                                inp, out, full_low, full_high, gate_toxicity_df,
                                args.composition, input_scale=args.input_scale,
                                output_scale=args.output_scale)
            _plot_candidates_3d_and_projections(output_dir, circuit_name, label,
                                                 all_results, peak_min, growth_min)

    with open(output_dir / f"{circuit_name}_band_detector_all_results.pkl", "wb") as f:
        pickle.dump({"bands": bands, "results": all_results,
                     "peak_min": peak_min, "growth_min": growth_min,
                     "relaxed_score_min": relaxed_score_min,
                     "relaxed_growth_min": relaxed_growth_min,
                     "composition": args.composition,
                     "input_scale": args.input_scale,
                     "output_scale": args.output_scale}, f)
    print(f"\nFull results saved -> "
          f"{output_dir / f'{circuit_name}_band_detector_all_results.pkl'}")

    print("\nDone.")


if __name__ == "__main__":
    main()
