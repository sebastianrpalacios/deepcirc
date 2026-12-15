import sys
import argparse
import json
import pickle
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator
from mpl_toolkits.mplot3d import Axes3D  

from dgd.utils.utils5 import propagate_signals_through_graph, pt_to_in
from band_detector_criteria import _assign_parts, _part_names

EDGE_COL, EDGE_W = "#58595B", 0.5

_COLDEST, _COLD, _MID, _WARM, _WARMEST = "#1D70F6", "#7399D6", "#97BBB1", "#75C697", "#35DD54"
CMAP = mcolors.LinearSegmentedColormap.from_list(
    "coolwarm_mid",
    [(0.00, _COLDEST), (0.20, _COLD), (0.50, _MID), (0.75, _WARM), (1.00, _WARMEST)],
    N=256)


def _style(ax):
    for spine in ax.spines.values():
        spine.set_color(EDGE_COL)
        spine.set_linewidth(EDGE_W)
    ax.tick_params(direction="out", length=4, width=EDGE_W, colors=EDGE_COL, pad=1)


def _limits_with_pad(a, frac):
    a = np.asarray(a, dtype=float)
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    span = hi - lo
    if span <= 0:
        base = max(abs(hi), 1.0)
        return lo - base * frac, hi + base * frac
    return lo - span * frac, hi + span * frac


def _plot_3d(out_stem, idx, growth, fr, passes=None, title=None, log_z=True,
            z_label="Full-range score  (log₁₀)", cbar_label="Full-range circuit score",
            box_aspect_x=1.25, target_aspect=153.0 / 70.0, cbar_shrink=0.4,
            font_scale=1.8):

    AXIS = "#585858"
    LW = 0.5
    axis_rgba = mcolors.to_rgba(AXIS, 1)
    fs = 5 * font_scale
    if log_z:
        z = np.log10(np.clip(fr, 1e-12, None))
        norm = mcolors.LogNorm(vmin=max(np.nanmin(fr[fr > 0]), 1e-12), vmax=np.nanmax(fr))
    else:
        z = fr
        norm = mcolors.Normalize(vmin=np.nanmin(fr), vmax=np.nanmax(fr))

    _rc = plt.rc_context({
        "font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs,
        "xtick.labelsize": fs, "ytick.labelsize": fs, "legend.fontsize": fs,
    })
    _rc.__enter__()


    fig = plt.figure(figsize=(pt_to_in(540), pt_to_in(270)), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_box_aspect((box_aspect_x, 1, 0.75))
    ax.grid(False)

    ax.zaxis.pane.set_zorder(10)
    ax.zaxis.pane.set_alpha(1.0)
    ax.zaxis.pane.set_edgecolor(axis_rgba)
    ax.zaxis.pane.set_linewidth(LW)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("w")
    ax.yaxis.pane.set_edgecolor("w")

    ax.scatter(idx, growth, z, s=4, c=fr, cmap=CMAP, norm=norm, alpha=1,
               edgecolors="none", rasterized=True)

    ax.zaxis._axinfo["juggled"] = (1, 2, 0)

    ax.set_zlabel(z_label)

    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.line.set_color(axis_rgba)
        a.line.set_linewidth(LW)
    for axis in ("x", "y", "z"):
        ax.tick_params(axis=axis, which="both", width=LW, colors=axis_rgba)

    ax.zaxis._axinfo["tick"]["inward_factor"] = 0.02
    ax.zaxis._axinfo["tick"]["outward_factor"] = 0.2
    ax.xaxis._axinfo["tick"]["outward_factor"] = -0.2
    ax.xaxis.set_tick_params(direction="out")
    ax.yaxis._axinfo["tick"]["inward_factor"] = -0.0
    ax.yaxis._axinfo["tick"]["outward_factor"] = -0.25
    ax.yaxis.set_tick_params(direction="out")

    mappable = cm.ScalarMappable(norm=norm, cmap=CMAP)
    cbar = fig.colorbar(mappable, ax=ax, fraction=0.03, pad=0.06, shrink=cbar_shrink, aspect=20)
    cbar.outline.set_edgecolor(axis_rgba)
    cbar.outline.set_linewidth(LW)
    cbar.ax.tick_params(which="both", width=LW, colors=axis_rgba, labelsize=fs)
    cbar.set_label(cbar_label, fontsize=fs, color=axis_rgba)

    ax.set_xlim(*_limits_with_pad(idx, 0.0))
    ax.set_ylim(*_limits_with_pad(growth, 0.0))
    if log_z:
        ax.set_zlim(0, _limits_with_pad(z, 0.0)[1])  
    else:
        ax.set_zlim(*_limits_with_pad(z, 0.05))  

    ax.set_xticks([])

    N_YTICKS, Y_BORDER_RATIO = 4, 0.35
    y0, y1 = ax.get_ylim()
    d_y = (y1 - y0) / (N_YTICKS - 1 + 2 * Y_BORDER_RATIO)
    g_y = Y_BORDER_RATIO * d_y
    ax.yaxis.set_major_locator(FixedLocator(y0 + g_y + d_y * np.arange(N_YTICKS)))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    ax.view_init(elev=20, azim=115)
    ax.set_proj_type("ortho")
    if title:
        ax.set_title(title, fontsize=fs, color=axis_rgba)

    for ext in ("pdf", "svg"):
        out = out_stem.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print("Saved:", out)
    plt.close(fig)
    _rc.__exit__(None, None, None)


    _autocrop_pdf_and_svg(out_stem.with_suffix(".pdf"), out_stem.with_suffix(".svg"),
                         target_aspect=target_aspect)


def _autocrop_pdf_and_svg(pdf_path, svg_path, pad_pt=2.0, dpi=300, target_aspect=None):

    import re
    import subprocess
    import tempfile

    import numpy as np
    from PIL import Image
    from pypdf import PdfReader, PdfWriter, Transformation
    from pypdf.generic import RectangleObject

    try:
        with tempfile.TemporaryDirectory() as td:
            png_path = Path(td) / "render.png"
            subprocess.run(
                ["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m",
                 f"-r{dpi}", f"-o{png_path}", str(pdf_path)],
                check=True, capture_output=True,
            )
            img = Image.open(png_path).convert("RGB")
            arr = np.array(img)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"  [WARN] autocrop skipped (ghostscript unavailable): {e}")
        return

    mask = np.any(arr < 250, axis=-1)  
    ys, xs = np.where(mask)
    if len(xs) == 0:
        print("  [WARN] autocrop skipped (blank render)")
        return

    pt_per_px = 72.0 / dpi
    pad_px = pad_pt / pt_per_px
    x0 = max(0, xs.min() - pad_px)
    x1 = min(img.width, xs.max() + pad_px)
    y0 = max(0, ys.min() - pad_px)  
    y1 = min(img.height, ys.max() + pad_px)

    if target_aspect is not None:
        w, h = x1 - x0, y1 - y0
        cur_aspect = w / h
        if cur_aspect > target_aspect:  
            new_w = h * target_aspect
            x0 = x1 - new_w
        elif cur_aspect < target_aspect:  
            new_h = w / target_aspect
            cy = (y0 + y1) / 2
            y0, y1 = cy - new_h / 2, cy + new_h / 2
        x0, x1 = max(0, x0), min(img.width, x1)
        y0, y1 = max(0, y0), min(img.height, y1)

    left, right = x0 * pt_per_px, x1 * pt_per_px
    top, bottom = y0 * pt_per_px, y1 * pt_per_px  

    reader = PdfReader(str(pdf_path))
    page = reader.pages[0]
    page_h = float(page.mediabox.height)
    new_llx, new_lly = left, page_h - bottom
    new_w, new_h = right - left, bottom - top

    page.add_transformation(Transformation().translate(-new_llx, -new_lly))
    page.mediabox = RectangleObject([0, 0, new_w, new_h])
    page.cropbox = page.mediabox
    writer = PdfWriter()
    writer.add_page(page)
    with open(pdf_path, "wb") as f:
        writer.write(f)

    if svg_path.exists():
        text = svg_path.read_text()
        new_w, new_h = right - left, bottom - top
        text = re.sub(r'viewBox="[^"]+"', f'viewBox="{left} {top} {new_w} {new_h}"', text, count=1)
        text = re.sub(r'width="[\d.]+pt"', f'width="{new_w}pt"', text, count=1)
        text = re.sub(r'height="[\d.]+pt"', f'height="{new_h}pt"', text, count=1)
        svg_path.write_text(text)

    print(f"  Autocropped -> {right - left:.1f} x {bottom - top:.1f} pt")


def _fixed_rank_axes(dpi=250):

    CANVAS = 76.0
    LEFT, RIGHT, TOP = 20.0, 4.0, 4.0
    AXIS_BOTTOM = 20.0  
    CBAR_LABEL_H, CBAR_H, CBAR_GAP = 10.0, 2.5, 3.0  
    bottom_extra = CBAR_LABEL_H + CBAR_H + CBAR_GAP
    ax_w = CANVAS - LEFT - RIGHT
    canvas_h = TOP + ax_w + AXIS_BOTTOM + bottom_extra  
    fig = plt.figure(figsize=(pt_to_in(CANVAS), pt_to_in(canvas_h)), dpi=dpi)
    bottom = (AXIS_BOTTOM + bottom_extra) / canvas_h
    ax = fig.add_axes([LEFT / CANVAS, bottom, ax_w / CANVAS, ax_w / canvas_h])
    cax = fig.add_axes([LEFT / CANVAS, CBAR_LABEL_H / canvas_h, ax_w / CANVAS, CBAR_H / canvas_h])
    return fig, ax, cax


def _save_fixed(fig, out_path):
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=250)
    fig.savefig(out_path.with_suffix(".svg"))
    plt.close(fig)
    print("Saved:", out_path, "+ .svg")


def _colored_scatter(fig, ax, x, y, cval, passes, cbar_label, lognorm=True,
                     highlight_pass=True):
    vmin = max(np.nanmin(cval[cval > 0]), 1e-12) if lognorm else np.nanmin(cval)
    norm = (mcolors.LogNorm(vmin=vmin, vmax=np.nanmax(cval)) if lognorm
            else mcolors.Normalize(vmin=vmin, vmax=np.nanmax(cval)))
    if not highlight_pass:
        ax.scatter(x, y, s=5, c=cval, cmap=CMAP, norm=norm,
                   alpha=0.9, edgecolors="none", rasterized=True)
    else:
        ax.scatter(x[~passes], y[~passes], s=5, c=cval[~passes], cmap=CMAP, norm=norm,
                   alpha=0.9, edgecolors="none", rasterized=True)
        ax.scatter(x[passes], y[passes], s=9, c=cval[passes], cmap=CMAP, norm=norm,
                   alpha=1.0, edgecolors=EDGE_COL, linewidths=0.4,
                   label=f"passes criteria (n={int(passes.sum())})")
    mappable = cm.ScalarMappable(norm=norm, cmap=CMAP)
    cbar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_edgecolor(EDGE_COL)
    cbar.outline.set_linewidth(EDGE_W)
    cbar.ax.tick_params(which="both", width=EDGE_W, colors=EDGE_COL)
    cbar.set_label(cbar_label, color=EDGE_COL)
    ax.set_box_aspect(1)


def _save(fig, stem):
    for ext in ("pdf", "svg"):
        out = stem.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print("Saved:", out)
    plt.close(fig)


def _plot_projection_like_reference(out_stem, idx, yval, title, ylabel, cbar_label,
                                    logy=True):
    AXIS = "#585858"
    LW = 0.5
    axis_rgba = mcolors.to_rgba(AXIS, 1)

    if logy:
        norm = mcolors.LogNorm(vmin=max(np.nanmin(yval[yval > 0]), 1e-12),
                               vmax=np.nanmax(yval))
    else:
        norm = mcolors.Normalize(vmin=np.nanmin(yval), vmax=np.nanmax(yval))

    fig, ax = plt.subplots(figsize=(pt_to_in(270), pt_to_in(270)), dpi=150)
    sc = ax.scatter(idx, yval, s=3, c=yval, cmap=CMAP, norm=norm,
                    alpha=1.0, edgecolors="none", rasterized=True, label="Predicted")

    for spine in ax.spines.values():
        spine.set_linewidth(LW)
        spine.set_edgecolor(axis_rgba)
    ax.tick_params(axis="both", which="both", width=LW, colors=axis_rgba)
    ax.set_xlabel("Part assignment (lexicographic index)")
    ax.set_ylabel(ylabel)

    ax.set_xlim(*_limits_with_pad(idx, 0.02))
    if logy:
        ax.set_yscale("log")
    else:
        ax.set_ylim(*_limits_with_pad(yval, 0.0))

    N_XTICKS, X_BORDER_RATIO = 4, 0.35
    x0, x1 = ax.get_xlim()
    d_x = (x1 - x0) / (N_XTICKS - 1 + 2 * X_BORDER_RATIO)
    g_x = X_BORDER_RATIO * d_x
    ax.xaxis.set_major_locator(FixedLocator(x0 + g_x + d_x * np.arange(N_XTICKS)))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))

    if not logy:
        N_YTICKS, Y_BORDER_RATIO = 4, 0.35
        y0, y1 = ax.get_ylim()
        d_y = (y1 - y0) / (N_YTICKS - 1 + 2 * Y_BORDER_RATIO)
        g_y = Y_BORDER_RATIO * d_y
        ax.yaxis.set_major_locator(FixedLocator(y0 + g_y + d_y * np.arange(N_YTICKS)))
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    cbar = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.06, shrink=0.9, aspect=20)
    cbar.outline.set_edgecolor(axis_rgba)
    cbar.outline.set_linewidth(LW)
    cbar.ax.tick_params(which="both", width=LW, colors=axis_rgba)
    cbar.set_label(cbar_label, fontsize=5, color=axis_rgba)

    ax.set_title(title, fontsize=5, color=axis_rgba)
    plt.tight_layout()
    _save(fig, out_stem)


def _full_range_score(G_test, inp, out, full_low, full_high, n_sweep,
                      composition, input_scale):
    xs = np.logspace(np.log10(max(full_low, 1e-6)), np.log10(max(full_high, 1e-5)), n_sweep)
    ys = [float(propagate_signals_through_graph(
              G_test, {inp: x * input_scale}, composition=composition).get(out, 0.0))
          for x in xs]
    peak = max(ys)
    return peak / max(ys[0], ys[-1], 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True,
                    help="bandpass_nngpa.py output folder for the finished run.")
    ap.add_argument("--circuit_name", default="bandpass_pipeline_test_3gate")
    ap.add_argument("--label", default="B")
    ap.add_argument("--topology_pkl", default=None,
                    help="Fixed topology used for the run "
                         "(default: <run_dir>/../02_extract_3gate/optimal_topology.pkl).")
    ap.add_argument("--parts_path",
                    default="dgd/data/response_data_3_inputs_DeepCirc_JRs.json")
    ap.add_argument("--inputs_path",
                    default="dgd/data/input_data_atc_only_DeepCirc.json")
    ap.add_argument("--input_name", default="aTc")
    ap.add_argument("--input_scale", type=float, default=0.24)
    ap.add_argument("--composition", default="sum_before_hill")
    ap.add_argument("--n_sweep", type=int, default=50)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cn, lab = args.circuit_name, args.label

    topo_pkl = (Path(args.topology_pkl) if args.topology_pkl
                else run_dir.parent / "02_extract_3gate" / "optimal_topology.pkl")
    with open(topo_pkl, "rb") as f:
        obj = pickle.load(f)
    G = obj[0] if isinstance(obj, list) else obj

    inp = next(n for n, d in G.nodes(data=True) if d.get("type") == "input")
    out = next(n for n, d in G.nodes(data=True) if d.get("type") == "output")
    full_low = G.nodes[inp].get("low")
    full_high = G.nodes[inp].get("high")
    if full_low is None or full_high is None:
        cfg = json.load(open(args.inputs_path))
        k = next(k for k, v in cfg["names"].items() if v == args.input_name)
        full_low = float(cfg["inputs"][k]["low"])
        full_high = float(cfg["inputs"][k]["high"])
        G.nodes[inp]["name"] = args.input_name
    print(f"Full sweep range: [{full_low}, {full_high}]  input_scale={args.input_scale}")

    df = pd.DataFrame(json.load(open(args.parts_path))).reset_index(drop=True)

    with open(run_dir / f"{cn}_band_detector_all_results.pkl", "rb") as f:
        results = pickle.load(f)["results"]
    results = sorted(results, key=lambda r: r["perm"])

    rows = []
    for r in results:
        perm = r["perm"]
        G_test = _assign_parts(G, perm, df)
        fr = _full_range_score(G_test, inp, out, full_low, full_high,
                               args.n_sweep, args.composition, args.input_scale)
        rows.append({
            "perm": str(list(perm)),
            "parts": _part_names(perm, df),
            "fullrange_score": fr,
            "bandlocal_score": r["bands"][lab]["score"],
            "peak": r["bands"][lab]["peak"],
            "growth": r["growth"],
            "passes": bool(r["bands"][lab]["passes"]),
        })
    data = pd.DataFrame(rows)
    csv_path = run_dir / f"{cn}_band_{lab}_fullrange_score.csv"
    data.to_csv(csv_path, index=False)
    print("Saved:", csv_path)

    fr = data["fullrange_score"].to_numpy()
    bl = data["bandlocal_score"].to_numpy()
    passes = data["passes"].to_numpy()
    idx = np.arange(len(data))
    npass = int(passes.sum())

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 5, "axes.titlesize": 5, "axes.labelsize": 5,
        "legend.fontsize": 5, "xtick.labelsize": 5, "ytick.labelsize": 5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })

    SQ = pt_to_in(230)  

    _plot_projection_like_reference(
        run_dir / f"{cn}_band_{lab}_fullrange_score_vs_permutation",
        idx, fr,
        f"Band {lab}: full-range circuit score vs part assignment "
        f"(n={len(data)} designs)",
        "Full-range circuit score", "Full-range circuit score", logy=True)

    order = np.argsort(-fr)
    fr_s, pass_s = fr[order], passes[order]
    rank = np.arange(1, len(fr_s) + 1)
    fig, ax = plt.subplots(figsize=(SQ, SQ), dpi=250)
    _colored_scatter(fig, ax, rank, fr_s, fr_s, pass_s, "Full-range circuit score")
    ax.set_yscale("log")
    ax.set_xlabel("Rank (by full-range score, descending)")
    ax.set_ylabel("Full-range circuit score (log scale)")
    ax.set_title(f"Band {lab}: full-range fold-change, ranked "
                 f"(n={len(data)}, {npass} pass)")
    ax.legend()
    _style(ax)
    plt.tight_layout()
    _save(fig, run_dir / f"{cn}_band_{lab}_fullrange_score_vs_rank")

    bl_order = np.argsort(-bl)
    bl_s, bl_pass_s = bl[bl_order], passes[bl_order]
    bl_rank = np.arange(1, len(bl_s) + 1)

    def _rank_scatter(yvals, ylabel, out_path):
        fig, ax, cax = _fixed_rank_axes()
        norm = mcolors.Normalize(vmin=np.nanmin(yvals), vmax=np.nanmax(yvals))

        ax.scatter(bl_rank[~bl_pass_s], yvals[~bl_pass_s], s=0.3, c=yvals[~bl_pass_s],
                  cmap=CMAP, norm=norm, alpha=0.9, edgecolors="none", rasterized=True)

        ax.scatter(bl_rank[bl_pass_s], yvals[bl_pass_s], s=2.2, c="#D4A000",
                  alpha=1.0, edgecolors="none", rasterized=True)
        mappable = cm.ScalarMappable(norm=norm, cmap=CMAP)
        cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
        cbar.outline.set_edgecolor(EDGE_COL)
        cbar.outline.set_linewidth(EDGE_W)
        cbar.ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        cbar.ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        cbar.ax.tick_params(which="both", width=EDGE_W, colors=EDGE_COL, labelsize=5)
        ax.set_xlabel("Rank (by band-local score)", fontsize=5, color=EDGE_COL, labelpad=2)
        ax.set_ylabel(ylabel, fontsize=5, color=EDGE_COL, labelpad=2)
        _style(ax)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        _save_fixed(fig, out_path)

    _rank_scatter(bl_s, "Band-local circuit score",
                 run_dir / f"{cn}_band_{lab}_bandlocal_score_vs_rank.pdf")


    growth_arr = data["growth"].to_numpy()
    growth_s = growth_arr[bl_order]
    _rank_scatter(growth_s, "Growth score",
                 run_dir / f"{cn}_band_{lab}_bandlocal_growth_vs_rank.pdf")

    fig, ax = plt.subplots(figsize=(SQ, SQ), dpi=250)
    _colored_scatter(fig, ax, bl, fr, fr, passes, "Full-range circuit score")
    ax.set_yscale("log")  
    ax.set_xlabel("Band-local score")
    ax.set_ylabel("Full-range circuit score (log scale)")
    ax.set_title(f"Band {lab}: full-range vs band-local score "
                 f"(n={len(data)}, {npass} pass)")
    ax.legend()
    _style(ax)
    plt.tight_layout()
    _save(fig, run_dir / f"{cn}_band_{lab}_fullrange_vs_bandlocal_score")


    with open(run_dir / f"{cn}_nn_prescreen.pkl", "rb") as f:
        prescreen = pickle.load(f)
    idx_all = np.arange(len(prescreen["valid_permutations"]))
    _plot_3d(run_dir / f"{cn}_band_{lab}_fullrange_score_vs_growth_3d",
             idx_all, prescreen["growth_pred"], prescreen["score_pred"])


    _plot_3d(run_dir / f"{cn}_band_{lab}_bandlocal_score_vs_growth_3d",
             idx, data["growth"].to_numpy(), bl, log_z=False,
             z_label="Band-local score", cbar_label="Band-local circuit score",

             box_aspect_x=1.25, target_aspect=153.0 / 70.0)


if __name__ == "__main__":
    main()
