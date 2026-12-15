#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
genetic_circuit_validation.py
=============================
Validation of combinational genetic circuits against their Verilog truth table,
from flow cytometry raw data, in Relative Promoter Units (RPU).

Author        : Euijin Seo
Last modified : 2026-10-15
E-mail        : ufoooo1391@postech.ac.kr

Reads the .fcs files of a combinational genetic circuit, compares the measured
YFP output of every input condition with the truth table defined in a Verilog
file, converts fluorescence to Relative Promoter Units (RPU), and writes
publication-style figures, tables and a plain-text report.

A band detector is handled as well (--mode band).  It has no truth table: the
circuit is swept over the inducer concentration and judged inside a window the
user gives (--window).  It works when the highest output of the band reaches
0.25 RPU (--min-peak); its score, peak / (higher window edge), is reported but
does not decide the verdict.

This is a single self-contained script: it holds the FCS reader, the gating,
the Verilog parser and the figures.  Only numpy and matplotlib are required
(openpyxl in addition for the project batch mode).

Quick start
-----------
    python genetic_circuit_validation.py -d "DeepCirc 5 (0xE3_ML)" -v verilog/0xE3.v \
        -b "pAN1201.fcs" -s "pAN1717.fcs" -o results/DeepCirc_5

    python genetic_circuit_validation.py --mode band -d "4-node band detector Topology 1 FACS raw data" \
        -b 541.53 -s 29597.73 --window 0 8 -o results/band_topology1

    python genetic_circuit_validation.py --help      # full help, RPU definitions, examples

Inputs
------
  -d / --fcs-dir    folder holding the .fcs files of one circuit (all input
                    conditions, all replicates)
  -v / --verilog    Verilog file defining the expected output
  -b / --blank      promoterless control, defines YFP0   (optional, enables RPU)
  -s / --standard   RPU standard strain, defines YFP_RPU (optional, enables RPU)

Outputs (written into --out)
----------------------------
  <name>_stacked_histograms.svg/.png   YFP distribution of every condition
  <name>_medians.svg/.png              bar chart of the condition medians
  <name>_response.svg/.png             band only: median output against the
                                       inducer concentration, with the peak marked
  per_sample.csv                       one row per .fcs file
  per_condition.csv  (per_x.csv)       one row per input condition (per x value)
  report.txt                           human-readable summary and verdict

Everything is reported in RPU when --blank and --standard are given; without
them the same files hold raw median fluorescence (arbitrary units) instead.

Contents
--------
  1. FCS 3.x reader and P1 gating
  2. Truth tables from Verilog
  3. RPU reference values
  4. Finding the .fcs files of one circuit
  5. Measurement and verdict
  6. Figures
  7. Tables and report
  8. One circuit, end to end
  9. Dynamic circuits: the band detector
 10. Batch mode for this study
 11. Command line
"""

import argparse
import csv
import glob
import os
import re
import textwrap
import unicodedata
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("svg")                 # write files, never open a window
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))


# =============================================================================
# 1. FCS 3.x reader and P1 gating
# =============================================================================
# Reads Beckman Coulter CytExpert .fcs (FCS 3.0) files without any external
# flow cytometry library.
#
# P1 is a rectangle on FSC-A vs SSC-A.  Gate coordinates are not stored inside
# an FCS file, so the corners below were back-calculated from the original
# CytExpert screen (P1 = 95.33 % of events).  The lower SSC-A bound matters:
# ~8.6 % of SSC-A values are negative and pile up near -100 to -200, so where
# the bottom edge cuts that pile determines the gated percentage.

# ── P1 scatter gate (FSC-A / SSC-A rectangle) ────────────────────────────────
P1_FSC_LO = 0
P1_SSC_LO = -112
P1_FSC_HI = 44_000
P1_SSC_HI = 44_000

# ── Histogram binning (matches the CytExpert channel resolution) ─────────────
HIST_BINS = 256
AU_XMIN, AU_XMAX = 1e1, 1e6        # fluorescence display range, arbitrary units
RPU_XMIN, RPU_XMAX = 1e-3, 1e2     # display range after RPU conversion


def read_fcs(path):
    """Read an FCS 3.x file.

    Returns (events[N, P] float64, keyword dict, channel-name list).
    """
    with open(path, "rb") as fh:
        raw = fh.read()

    version = raw[0:6].decode("ascii")
    if not version.startswith("FCS"):
        raise ValueError(f"not an FCS file: {version!r}")

    def _off(start, end):
        return int(raw[start:end].decode("ascii").strip())

    text_start, text_end = _off(10, 18), _off(18, 26)
    data_start, data_end = _off(26, 34), _off(34, 42)

    # TEXT segment: delimiter-separated keyword/value pairs
    text = raw[text_start:text_end + 1]
    delim = text[0:1]
    tokens = text[1:].split(delim)
    kw = {}
    for i in range(0, len(tokens) - 1, 2):
        key = tokens[i].decode("latin-1").strip()
        if key:
            kw[key] = tokens[i + 1].decode("latin-1")

    # Some files leave the DATA offsets in the HEADER at 0
    if data_start == 0:
        data_start, data_end = int(kw["$BEGINDATA"]), int(kw["$ENDDATA"])

    n_par, n_tot = int(kw["$PAR"]), int(kw["$TOT"])
    datatype = kw["$DATATYPE"].upper()          # F = float32, D = float64, I = int
    byteord = kw["$BYTEORD"]                    # '1,2,3,4' little / '4,3,2,1' big
    endian = "<" if byteord.replace(",", "").startswith("1234") else ">"

    bits = int(kw["$P1B"])                      # all channels share the width here
    if datatype == "F":
        dt = np.dtype(endian + "f4")
    elif datatype == "D":
        dt = np.dtype(endian + "f8")
    elif datatype == "I":
        dt = np.dtype(endian + ("u2" if bits == 16 else "u4"))
    else:
        raise ValueError(f"unsupported $DATATYPE: {datatype}")

    block = raw[data_start:data_end + 1]
    events = np.frombuffer(block, dtype=dt, count=n_tot * n_par)
    events = events.reshape(n_tot, n_par).astype(np.float64)

    names = [kw.get(f"$P{p}S") or kw.get(f"$P{p}N") or f"P{p}"
             for p in range(1, n_par + 1)]
    return events, kw, names


def find_channel(names, *aliases):
    """Column index of a channel, matched case-insensitively (exact, then substring)."""
    low = [n.lower() for n in names]
    for alias in aliases:
        alias = alias.lower()
        for i, n in enumerate(low):
            if n == alias:
                return i
        for i, n in enumerate(low):
            if alias in n:
                return i
    raise KeyError(f"channel not found: {aliases} (available: {names})")


def gated_fitc(path):
    """FITC-A (YFP) values of the events inside the P1 scatter gate."""
    events, _, names = read_fcs(path)
    fsc = events[:, find_channel(names, "FSC-A")]
    ssc = events[:, find_channel(names, "SSC-A")]
    fitc = events[:, find_channel(names, "FITC-A", "FL1-A")]
    p1 = ((fsc >= P1_FSC_LO) & (fsc <= P1_FSC_HI) &
          (ssc >= P1_SSC_LO) & (ssc <= P1_SSC_HI))
    return fitc[p1]


def log_histogram(values, xmin, xmax):
    """Log-spaced histogram over [xmin, xmax].

    Events at or below xmin (negative and very dim cells) are dropped so that
    they do not pile up as a spike on the left edge of the axis.
    """
    v = np.clip(values[values > xmin], xmin, xmax)
    bins = np.logspace(np.log10(xmin), np.log10(xmax), HIST_BINS + 1)
    return np.histogram(v, bins=bins)


def condition_order(n_inputs):
    """Input-condition labels, ordered so that row k matches truth-table bit k.

    3-input : labels are already in truth-table order, MSB first
              ---, --+, -+-, -++, +--, +-+, ++-, +++        case({C,B,A})
    4-input : labels are written LSB first, so the bit string is reversed
              ----, +---, -+--, ++--, --+-, ...             case({D,C,B,A})
    """
    order = []
    for k in range(2 ** n_inputs):
        bits = format(k, "0%db" % n_inputs)       # MSB first
        if n_inputs >= 4:
            bits = bits[::-1]
        order.append(bits.replace("0", "-").replace("1", "+"))
    return order


# =============================================================================
# 2. Truth tables from Verilog
# =============================================================================
# The expected output of every circuit is defined by a Verilog (.v) file, so the
# analysis never hard-codes a truth table.  A supported file is a combinational
# module with a binary case statement:
#
#     module logic_2B (output X, input C, B, A);
#     always@(C,B,A) begin
#         case({C,B,A})
#             3'b000: {X} = 1'b0;
#             ...
#         endcase
#     end
#     endmodule
#
# The case value is the condition index: it maps directly onto the condition
# labels produced by condition_order() (see that docstring for the bit order of
# 3- and 4-input circuits).  Use --write-verilog to generate .v files from hex
# truth-table values.

# Input count for the hex truth tables used in this study (Extended Data Table 2)
KNOWN_LOGIC = {
    "0x00BF": 4, "0x00F7": 4, "0x0F07": 4, "0x00FB": 4,
    "0xE3": 3, "0x2B": 3, "0x2C": 3, "0x4D": 3, "0x7B": 3,
}


def parse_verilog(path):
    """Parse a Verilog case statement.

    Returns {module, n_inputs, expected (list of 0/1), hex}.
    """
    with open(path) as fh:
        text = fh.read()

    module = re.search(r"module\s+(\w+)", text)
    inputs = re.search(r"\binput\b\s+([\w\s,]+?)(?=[;)])", text, re.MULTILINE)
    if not inputs:
        raise ValueError(f"no 'input' declaration found in {path}")
    n_inputs = len([p for p in re.split(r"[\s,]+", inputs.group(1)) if p.strip()])
    n_conds = 1 << n_inputs

    entries = re.findall(r"\d+'b([01]+)\s*:\s*\{?\w+\}?\s*=\s*1'b([01])", text)
    if not entries:
        raise ValueError(f"no binary case entries found in {path}")

    expected = [None] * n_conds
    for bits, out in entries:
        idx = int(bits, 2)
        if 0 <= idx < n_conds:
            expected[idx] = int(out)
    missing = [i for i, v in enumerate(expected) if v is None]
    if missing:
        raise ValueError(f"incomplete truth table, missing indices {missing} in {path}")

    value = int("".join(str(v) for v in expected), 2)
    return {"module": module.group(1) if module else os.path.basename(path),
            "n_inputs": n_inputs, "expected": expected,
            "hex": f"0x{value:0{n_conds // 4}X}"}


def truth_bits(hex_str, n_inputs):
    """Truth-table bits of a hex value, index 0 = most significant bit."""
    return [int(b) for b in format(int(hex_str, 16), "0%db" % (1 << n_inputs))]


def verilog_text(hex_str, n_inputs):
    """Verilog source for a truth table."""
    bits = truth_bits(hex_str, n_inputs)
    ports = ["D", "C", "B", "A"][-n_inputs:]
    lines = [
        f"// Generated by verilog_logic.py - target logic {hex_str} ({n_inputs}-input)",
        "// case value = condition index; truth table MSB = index 0",
        f"module logic_{hex_str.replace('0x', '')} (output X, input {', '.join(ports)});",
        f"always@({','.join(ports)}) begin",
        f"    case({{{','.join(ports)}}})",
    ]
    lines += [f"        {n_inputs}'b{format(i, '0%db' % n_inputs)}: {{X}} = 1'b{b};"
              for i, b in enumerate(bits)]
    lines += ["    endcase", "end", "endmodule", ""]
    return "\n".join(lines)


def write_verilog(hex_str, out_dir, n_inputs=None):
    """Write verilog/<hex>.v for a truth table and return its path."""
    if n_inputs is None:
        n_inputs = KNOWN_LOGIC.get(hex_str)
    if n_inputs is None:
        # infer from the number of hex digits: 2 digits = 8 bits = 3 inputs
        digits = len(hex_str.replace("0x", "").replace("0X", ""))
        n_inputs = {2: 3, 4: 4}.get(digits)
        if n_inputs is None:
            raise ValueError(f"cannot infer the input count of {hex_str}; pass n_inputs")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{hex_str}.v")
    with open(path, "w") as fh:
        fh.write(verilog_text(hex_str, n_inputs))
    return path


# =============================================================================
# 3. RPU reference values
# =============================================================================

# ── Figure style (identical to the other figures of this study) ──────────────
COLOR_ON = "#00a0e8"       # condition expected to be ON
COLOR_OFF = "#d1d3d4"      # condition expected to be OFF
MEDIAN_ON = "#0077b0"      # median marker, darker than the histogram
MEDIAN_OFF = "#8a8c8e"
TOOL_COLORS = {"DeepCirc": "#13B5EA", "ABC": "#3D5DA8",
               "Yosys": "#A3D69B", "Cello": "#D3D3D3"}
HIST_MIN_FRAC = 0.012      # bins below this fraction of the peak are not filled
FS_LABEL = 17              # axis titles and condition labels
FS_TICK = 15
STACK_WIDTH = 9.0          # width of a stacked-histogram figure, inch
ROW_HEIGHT = 0.825         # height of one histogram row, inch
DPI = 200

plt.rcParams.update({"font.size": 9, "svg.fonttype": "none", "axes.linewidth": 0.8,
                     "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans",
                                         "DejaVu Sans"]})

# Left-hand axis title: inducer names, in the same order as the +/- symbols of a
# condition label.  Used when --inducers is not given; any other input count
# falls back to a plain "Inducers".
DEFAULT_INDUCERS = {3: ["Ara", "aTc", "IPTG"],
                    4: ["Cho", "IPTG", "aTc", "Ara"]}


def inducer_title(n_inputs, names=None):
    """Left axis title, e.g. 'Inducers (Ara / aTc / IPTG)'.

    names holds one inducer per circuit input, written in the order in which
    the +/- symbols appear in a condition label (left to right).
    """
    names = names or DEFAULT_INDUCERS.get(n_inputs)
    if not names:
        return "Inducers"
    if len(names) != n_inputs:
        raise SystemExit(f"--inducers needs {n_inputs} names for a "
                         f"{n_inputs}-input circuit, got {len(names)}: "
                         f"{' '.join(names)}")
    return "Inducers (" + " / ".join(names) + ")"


# ─────────────────────────────────────────────────────────────────────────────
# RPU reference values
# ─────────────────────────────────────────────────────────────────────────────
def reference_median(value, label):
    """Resolve an RPU reference given as a number, an .fcs file or a folder.

    A number is used as-is (a median measured elsewhere).  A path is read with
    the same P1 gate as the samples; for a folder, the medians of all .fcs
    files in it are averaged.
    """
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    paths = []
    if os.path.isdir(value):
        paths = sorted(glob.glob(os.path.join(value, "*.fcs")))
    elif os.path.isfile(value):
        paths = [value]
    if not paths:
        raise SystemExit(f"[{label}] neither a number nor an .fcs file/folder: {value}")
    medians = [float(np.median(gated_fitc(p))) for p in paths]
    print(f"  [{label}] {len(medians)} file(s) -> median {np.mean(medians):,.1f}")
    return float(np.mean(medians))


def rpu_constant(sample_median, yfp0, yfp_std):
    """Per-sample scale factor of Nielsen et al. (Cello) supplementary eq. S9.

        c = (M - YFP0) / (M * (YFP_RPU - YFP0))      M = sample median
        RPU_cell = FITC-A_cell * c

    Multiplying every cell by c puts the distribution on an RPU axis while its
    median equals the eq. S7 value (M - YFP0) / (YFP_RPU - YFP0).
    c is negative when the sample is dimmer than the autofluorescence control,
    i.e. the distribution cannot be placed on an RPU axis.
    """
    return (sample_median - yfp0) / (sample_median * (yfp_std - yfp0))


# =============================================================================
# 4. Finding the .fcs files of one circuit
# =============================================================================
FNAME = re.compile(r"^(?P<prefix>.*?)\s*\((?P<cond>[-+]+)\)\.fcs$")
WELL = re.compile(r"^(?P<plate>\d+)-Well-(?P<row>[A-Za-z])(?P<col>\d+)\.fcs$")


def _ascii_digits(s):
    """Normalise full-width digits so that prefixes group correctly."""
    return "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() else c
                   for c in s)


def discover(fcs_dir, n_inputs, timepoint=None, quiet=False):
    """Group the .fcs files of a folder by input condition and replicate.

    Supported file names
      1. '<prefix> (+-+).fcs'  - one prefix is one replicate.  A time point in
         the prefix ('5h1-', '7h-') groups replicates: the time point with the
         most complete replicates is used, so two time points are never mixed
         in one figure.  Choose another one with --timepoint.
      2. 'NN-Well-R1.fcs'      - one plate row holds the conditions in order and
         is added as a further replicate.

    Returns (list over conditions of [(replicate name, path), ...], names used).
    """
    order = condition_order(n_inputs)
    n = len(order)
    by_prefix, wells = defaultdict(dict), defaultdict(list)
    if not os.path.isdir(fcs_dir):
        raise SystemExit(f"folder not found: {fcs_dir}")

    for f in sorted(os.listdir(fcs_dir)):
        if not f.lower().endswith(".fcs"):
            continue
        m = FNAME.match(_ascii_digits(f))
        if m:
            by_prefix[m.group("prefix")][m.group("cond")] = os.path.join(fcs_dir, f)
            continue
        m = WELL.match(f)
        if m:
            wells[(m.group("plate"), m.group("row").upper())].append(
                (int(m.group("col")), os.path.join(fcs_dir, f)))

    by_time = defaultdict(list)
    for prefix, conds in by_prefix.items():
        tp = (re.search(r"(\d+)\s*h", prefix) or [None, None])[1]
        by_time["" if tp is None else f"{tp}h"].append((prefix, conds))

    chosen = None
    if timepoint is not None:
        if timepoint in by_time:
            chosen = timepoint
        elif by_time:
            print(f"  [!] time point '{timepoint}' not found "
                  f"(available: {sorted(k for k in by_time if k)})")
    if chosen is None and by_time:
        chosen = max(by_time, key=lambda t: (sum(len(c) == n for _, c in by_time[t]),
                                             len(by_time[t])))

    reps = sorted(by_time[chosen], key=lambda pc: pc[0]) if chosen is not None else []
    result = [[] for _ in range(n)]
    for prefix, conds in reps:
        for i, cond in enumerate(order):
            if cond in conds:
                result[i].append((prefix, conds[cond]))

    for key in sorted(wells):
        files = [p for _, p in sorted(wells[key])]
        if len(files) != n:            # row does not line up with the conditions
            continue
        for i, path in enumerate(files):
            result[i].append((f"Well {key[0]}-{key[1]}", path))

    used = [p for p, _ in reps] + [f"Well {k[0]}-{k[1]}" for k in sorted(wells)
                                   if len(wells[k]) == n]
    found = sum(bool(r) for r in result)
    if not quiet:
        n_rep = max((len(r) for r in result), default=0)
        tp = f", time point {chosen}" if chosen else ""
        print(f"  [files] {found}/{n} conditions, up to {n_rep} replicate(s){tp}  "
              f"[{', '.join(used) if used else 'none'}]")
    if found == 0:
        raise SystemExit(
            f"no .fcs file in {fcs_dir} matched a condition.\n"
            f"  expected names like '<prefix> ({condition_order(n_inputs)[0]}).fcs' "
            f"or 'NN-Well-R1.fcs'")
    return result, used


# =============================================================================
# 5. Measurement and verdict
# =============================================================================
def measure(files_per_condition, yfp0=None, yfp_std=None):
    """Gated median and histogram of every file, in AU and (optionally) in RPU."""
    rows, n_negative = [], 0
    for flist in files_per_condition:
        per_rep = []
        for rep_name, path in flist:
            fitc = gated_fitc(path)
            median = float(np.median(fitc))
            counts, edges = log_histogram(fitc, AU_XMIN, AU_XMAX)
            sample = dict(rep=rep_name, path=path, n_events=len(fitc), median=median,
                          counts=counts, edges=edges)
            if yfp0 is not None and yfp_std is not None:
                c = rpu_constant(median, yfp0, yfp_std)
                sample["c"] = c
                sample["median_rpu"] = (median - yfp0) / (yfp_std - yfp0)
                values = fitc * c if c > 0 else np.array([])
                if c <= 0:
                    n_negative += 1
                sample["counts_rpu"], sample["edges_rpu"] = log_histogram(
                    values, RPU_XMIN, RPU_XMAX)
            per_rep.append(sample)
        rows.append(per_rep)
    if n_negative:
        print(f"  [RPU] ! {n_negative} sample(s) are dimmer than the blank (YFP0); "
              f"their distribution cannot be shown on an RPU axis "
              f"(median_RPU is recorded as a negative number)")
    return rows


def verdict(rows, expected, key="median"):
    """min(ON) / max(OFF) over the condition means; the circuit works if > 1."""
    means = np.array([np.mean([r[key] for r in per]) if per else np.nan for per in rows])
    is_on = np.array(expected, dtype=bool)
    on, off = means[is_on], means[~is_on]
    if not len(on) or not len(off) or np.all(np.isnan(on)) or np.all(np.isnan(off)):
        return means, np.nan, np.nan, np.nan, False
    min_on, max_off = float(np.nanmin(on)), float(np.nanmax(off))
    score = min_on / max_off if max_off > 0 else np.nan
    return means, min_on, max_off, score, bool(min_on > max_off)


# =============================================================================
# 6. Figures
# =============================================================================
def verdict_title(name, score, works=None):
    """Figure title of a combinational circuit: name, verdict and score.

    Same wording as the band detector response figure, so every figure of the
    study says in its title whether the circuit met its criterion.
    """
    txt = f"score {score:.2f}" if np.isfinite(score) else "score n/a"
    if works is None:
        return f"{name}   ({txt})"
    return f"{name}   ({'WORKS' if works else 'FAILS'}, {txt})"


def save(fig, out_base):
    fig.savefig(out_base + ".svg", format="svg")
    fig.savefig(out_base + ".png", format="png", dpi=DPI)
    plt.close(fig)
    return out_base


def plot_stacked_histograms(name, rows, expected, means, n_inputs, score, out_base,
                            unit="AU", fig_w=STACK_WIDTH, label_pos="in",
                            inducers=None, works=None):
    """One histogram row per input condition, ON in blue and OFF in grey.

    label_pos 'in'   : condition label inside the row (top left)
    label_pos 'left' : condition label rotated, outside on the left
    """
    rpu = (unit == "RPU")
    k_med, k_cnt, k_edg = (("median_rpu", "counts_rpu", "edges_rpu") if rpu else
                           ("median", "counts", "edges"))
    xmin, xmax = (RPU_XMIN, RPU_XMAX) if rpu else (AU_XMIN, AU_XMAX)
    xlabel = f"YFP Fluorescence ({unit})"
    order = condition_order(n_inputs)

    use = [(c, per, e, m) for c, per, e, m in zip(order, rows, expected, means) if per]
    if not use:
        print(f"  [!] {name}: nothing to plot")
        return None
    n = len(use)

    left_label = (label_pos == "left")
    fig, axes = plt.subplots(n, 1, figsize=(fig_w, ROW_HEIGHT * n),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    label_margin = 0.52 if left_label else 0.0
    fig.subplots_adjust(left=(0.50 + label_margin) / fig_w, right=1 - 0.35 / fig_w,
                        bottom=0.105 * 8 / n, top=1 - 0.052 * 8 / n, hspace=0.0)
    label_fs = FS_LABEL
    if left_label:          # shrink so that neighbouring labels cannot touch
        longest = max(len("/".join(c)) for c, _, _, _ in use)
        label_fs = int(min(FS_LABEL, ROW_HEIGHT * 0.86 * 72 / (0.62 * longest)))

    counts = [np.mean([r[k_cnt] for r in per], axis=0) for _, per, _, _ in use]
    edges = use[0][1][0][k_edg]
    peak = max(max(c[1:].max() if len(c) > 1 else c.max() for c in counts), 1)
    span = np.log10(xmax) - np.log10(xmin)

    for ax, (cond, per, is_on, median), cnt in zip(axes, use, counts):
        color = COLOR_ON if is_on else COLOR_OFF
        fill = np.append(cnt > peak * HIST_MIN_FRAC, False)     # drop baseline noise
        ax.fill_between(edges, np.append(cnt, 0), where=fill, step="post",
                        color=color, linewidth=0)
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(0, peak * 1.15)
        ax.set_yticks([])
        for side in ("left", "right", "bottom"):
            ax.spines[side].set_visible(True)
        ax.spines["top"].set_visible(ax is axes[0])

        if left_label:
            ax.text(-0.035, 0.5, "/".join(cond), transform=ax.transAxes, rotation=90,
                    ha="center", va="center", fontsize=label_fs)
        else:
            ax.text(0.045, 0.82, "/".join(cond), transform=ax.transAxes,
                    ha="left", va="top", fontsize=FS_LABEL)

        if np.isfinite(median) and median > 0:
            mcolor = MEDIAN_ON if is_on else MEDIAN_OFF
            ax.axvline(median, color=mcolor, linestyle=(0, (3, 2.5)), linewidth=1.2,
                       zorder=4)
            frac = (np.log10(np.clip(median, xmin, xmax)) - np.log10(xmin)) / span
            right = frac > 0.66           # flip the label near the right edge
            text = (f"{median:,.2f}" if median >= 1 else f"{median:.3g}") if rpu \
                else f"{median:,.0f}"
            ax.text(frac + (-0.015 if right else 0.015), 0.86, text,
                    transform=ax.transAxes, ha="right" if right else "left",
                    va="top", fontsize=11, color=mcolor, zorder=5)

    axes[-1].tick_params(axis="x", which="major", labelsize=FS_TICK, length=6.5, width=1.1)
    axes[-1].tick_params(axis="x", which="minor", length=3.5, width=0.9)
    axes[-1].set_xlabel(xlabel, fontsize=FS_LABEL)
    fig.text(0.19 / fig_w, 0.53, inducer_title(n_inputs, inducers),
             rotation=90, ha="center", va="center", fontsize=FS_LABEL)
    fig.text(0.5, 1 - 0.012 * 8 / n, verdict_title(name, score, works),
             ha="center", va="top", fontsize=15, fontweight="bold")
    return save(fig, out_base)


def plot_medians(name, rows, expected, n_inputs, min_on, max_off, out_base,
                 unit="AU", works=None):
    """Bar chart of the condition medians: bar = mean, error bar = SD, dot = replicate."""
    rpu = (unit == "RPU")
    key = "median_rpu" if rpu else "median"
    ymin, ymax = (RPU_XMIN, RPU_XMAX) if rpu else (AU_XMIN, AU_XMAX)
    order = condition_order(n_inputs)
    n = len(order)

    fig_w = max(4.2, 0.42 * n + 1.6)
    fig, ax = plt.subplots(figsize=(fig_w, 3.4))
    fig.subplots_adjust(left=1.05 / fig_w, right=1 - 0.2 / fig_w, bottom=0.26, top=0.88)

    for i, (per, is_on) in enumerate(zip(rows, expected)):
        color = COLOR_ON if is_on else COLOR_OFF
        values = np.array([r[key] for r in per])
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        mean = values.mean()
        sd = values.std(ddof=1) if len(values) > 1 else 0.0
        ax.bar(i, max(mean - ymin, 0), bottom=ymin, width=0.68, color=color,
               edgecolor="#555555", linewidth=0.6, zorder=2)
        if sd > 0:
            ax.errorbar(i, mean, yerr=sd, fmt="none", ecolor="#333333",
                        elinewidth=0.9, capsize=3, capthick=0.9, zorder=4)
        jitter = np.linspace(-0.17, 0.17, len(values)) if len(values) > 1 else [0.0]
        ax.scatter(i + np.array(jitter), values, s=18, facecolor="white",
                   edgecolors="#333333", linewidth=0.7, zorder=5)

    if np.isfinite(min_on):
        ax.axhline(min_on, color=COLOR_ON, ls="--", lw=1.0)
    if np.isfinite(max_off):
        ax.axhline(max_off, color="#999999", ls="--", lw=1.0)
    ax.set_yscale("log")
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xticks(range(n))
    ax.set_xticklabels(["/".join(c) for c in order], rotation=90, fontsize=8)
    ax.set_ylabel(f"Median YFP ({unit})", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(verdict_title(name, min_on / max_off if max_off > 0 else np.nan,
                               works), fontsize=12, fontweight="bold")
    return save(fig, out_base)


def plot_scores(results, out_base, unit="AU", key="score"):
    """Compare min(ON)/max(OFF) across circuits; above 1 the logic is satisfied."""
    res = [r for r in results if np.isfinite(r.get(key, np.nan))]
    if not res:
        return None
    fig_w = max(5.0, 0.42 * len(res) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, 3.8))
    fig.subplots_adjust(left=1.0 / fig_w, right=1 - 0.2 / fig_w, bottom=0.42, top=0.86)

    positive = [r[key] for r in res if r[key] > 0]
    floor = (min(positive) * 0.35) if positive else 1e-3
    n_low = 0
    for i, r in enumerate(res):
        color = TOOL_COLORS.get(r.get("tool", ""), "#888888")
        if r[key] > 0:
            ax.scatter([i], [r[key]], s=55, color=color, edgecolors="none", zorder=3)
        else:
            # score <= 0: an ON condition sits below the autofluorescence level
            ax.scatter([i], [floor], s=55, color=color, marker="v",
                       edgecolors="none", zorder=3)
            n_low += 1
    ax.set_ylim(bottom=floor * 0.6)
    ax.axhline(1.0, color="#555555", ls="--", lw=1.0, zorder=2)
    cut = sum(r.get("tool") == "DeepCirc" for r in res)
    if 0 < cut < len(res):
        ax.axvline(cut - 0.5, color="#b0b0b0", ls=(0, (4, 3)), lw=0.8, zorder=1)

    ax.set_yscale("log")
    ax.set_xlim(-0.6, len(res) - 0.4)
    ax.set_xticks(range(len(res)))
    ax.set_xticklabels([r["name"] for r in res], rotation=90, fontsize=9)
    ax.set_ylabel(f"score = min(ON) / max(OFF)   [{unit}]", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=6,
                      color=TOOL_COLORS[t], label=t)
               for t in ["DeepCirc", "ABC", "Yosys", "Cello"]
               if any(r.get("tool") == t for r in res)]
    if handles:
        ax.legend(handles=handles, frameon=False, fontsize=9, ncol=len(handles),
                  loc="lower center", bbox_to_anchor=(0.5, 1.01), handletextpad=0.2,
                  columnspacing=1.4)
    if n_low:
        ax.text(0.012, 0.04, "▼  score ≤ 0 (ON median < autofluorescence)",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
                color="#666666")
    return save(fig, out_base)


# =============================================================================
# 7. Tables and report
# =============================================================================
def write_tables(result, out_dir, prefix=""):
    """per_sample.csv (one row per file) and per_condition.csv (one row per condition).

    Everything is reported in RPU; without the two references, where RPU cannot
    be computed, the same columns hold the raw median fluorescence instead.
    """
    order = condition_order(result["n_inputs"])
    rpu = result["yfp0"] is not None
    key = "median_rpu" if rpu else "median"
    med_col = "median_RPU" if rpu else "median_FITC_A"
    fmt = (lambda v: f"{v:.5f}") if rpu else (lambda v: f"{v:.1f}")

    p1 = os.path.join(out_dir, prefix + "per_sample.csv")
    with open(p1, "w", newline="") as fh:
        w = csv.writer(fh)
        head = ["circuit", "hex", "n_inputs", "condition_index", "condition",
                "expected", "replicate", "gated_events", med_col]
        w.writerow(head + (["RPU_c", "file"] if rpu else ["file"]))
        for i, (cond, per) in enumerate(zip(order, result["rows"])):
            for s in per:
                row = [result["name"], result["hex"], result["n_inputs"], i,
                       "/".join(cond), "ON" if result["expected"][i] else "OFF",
                       s["rep"], s["n_events"], fmt(s[key])]
                if rpu:
                    row.append(f"{s['c']:.6e}")
                w.writerow(row + [os.path.basename(s["path"])])

    p2 = os.path.join(out_dir, prefix + "per_condition.csv")
    with open(p2, "w", newline="") as fh:
        w = csv.writer(fh)
        unit = "RPU" if rpu else "FITC_A"
        w.writerow(["circuit", "hex", "condition_index", "condition", "expected",
                    "n_replicates", f"mean_{med_col}", f"sd_{unit}", f"se_{unit}"])
        for i, (cond, per) in enumerate(zip(order, result["rows"])):
            v = np.array([s[key] for s in per])
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            w.writerow([result["name"], result["hex"], i, "/".join(cond),
                        "ON" if result["expected"][i] else "OFF", len(v),
                        fmt(v.mean()) if len(v) else "",
                        fmt(sd) if len(v) else "",
                        fmt(sd / np.sqrt(len(v))) if len(v) else ""])
    return p1, p2


def write_report(result, out_dir, files):
    """Plain-text summary a reader can open without any software."""
    order = condition_order(result["n_inputs"])
    has_rpu = result["yfp0"] is not None
    path = os.path.join(out_dir, "report.txt")
    with open(path, "w") as fh:
        W = fh.write
        W(f"Circuit validation report - {result['name']}\n")
        W("=" * 72 + "\n\n")
        W(f"  data folder   : {result['fcs_dir']}\n")
        W(f"  Verilog       : {result['verilog']}\n")
        W(f"  target logic  : {result['hex']}  ({result['n_inputs']}-input, "
          f"{sum(result['expected'])} ON / {len(result['expected']) - sum(result['expected'])} OFF)\n")
        W(f"  replicates    : {', '.join(result['replicates']) or 'none'}\n")
        W(f"  inducers      : {inducer_title(result['n_inputs'], result['inducers'])}\n")
        if has_rpu:
            W(f"  YFP0          : {result['yfp0']:,.1f}   (blank / promoterless control)\n")
            W(f"  YFP_RPU       : {result['yfp_std']:,.1f}   (RPU standard)\n")
        else:
            W("  RPU           : not converted (--blank / --standard not given)\n")
        W("\n")

        unit = "RPU" if has_rpu else "AU"
        key = "median_rpu" if has_rpu else "median"
        fmt = (lambda v: f"{v:>14.4f}") if has_rpu else (lambda v: f"{v:>14,.1f}")
        W(f"  {'#':>2}  {'condition':<10}{'expect':<8}{'n':>3}"
          f"{f'median ({unit})':>14}\n")
        W("  " + "-" * 53 + "\n")
        for i, (cond, per) in enumerate(zip(order, result["rows"])):
            state = "ON" if result["expected"][i] else "OFF"
            if not per:
                W(f"  {i + 1:>2}  {'/'.join(cond):<10}{state:<8}{'0':>3}"
                  f"{'no file':>14}\n")
                continue
            W(f"  {i + 1:>2}  {'/'.join(cond):<10}{state:<8}{len(per):>3}"
              f"{fmt(np.mean([s[key] for s in per]))}\n")
        W("\n")
        W("  score = min(ON median) / max(OFF median), the logic holds when > 1\n")
        if has_rpu:
            W(f"    min(ON) = {result['min_on_rpu']:.4f} RPU, "
              f"max(OFF) = {result['max_off_rpu']:.4f} RPU, "
              f"score = {result['score_rpu']:.3f}"
              f"  -> {'WORKS' if result['works_rpu'] else 'FAILS'}\n")
            n_neg = sum(1 for per in result["rows"] for s in per if s["c"] <= 0)
            if n_neg:
                W(f"\n  note: {n_neg} sample(s) are dimmer than the blank, so their\n"
                  f"        RPU distribution cannot be drawn (the median is negative).\n")
        else:
            W(f"    min(ON) = {result['min_on']:,.1f}, "
              f"max(OFF) = {result['max_off']:,.1f}, score = {result['score']:.3f}"
              f"  -> {'WORKS' if result['works'] else 'FAILS'}\n")
        W("\n  files written\n")
        for f in files:
            base = os.path.basename(f)
            W(f"    {base}\n" if "." in base else f"    {base}.svg / .png\n")
    return path


# =============================================================================
# 8. One circuit, end to end
# =============================================================================
def analyse(name, fcs_dir, verilog, out_dir, yfp0=None, yfp_std=None, timepoint=None,
            tool="", stack_width=STACK_WIDTH, label_pos="in", figures="all",
            write_csv=True, report=True, inducers=None):
    """Analyse one circuit and write its figures, tables and report."""
    print(f"\n[{name}]")
    logic = parse_verilog(verilog)
    print(f"  [logic] {os.path.basename(verilog)} -> {logic['n_inputs']}-input, "
          f"{logic['hex']}, ON={sum(logic['expected'])}/{len(logic['expected'])}")

    files, used = discover(fcs_dir, logic["n_inputs"], timepoint)
    rows = measure(files, yfp0, yfp_std)
    means, min_on, max_off, score, works = verdict(rows, logic["expected"])
    if yfp0 is None or yfp_std is None:
        print(f"  [verdict] min(ON)={min_on:,.1f}  max(OFF)={max_off:,.1f}  "
              f"score={score:.2f}  -> {'WORKS' if works else 'FAILS'}  (arbitrary units)")

    result = {"name": name, "tool": tool, "fcs_dir": fcs_dir, "verilog": verilog,
              "hex": logic["hex"], "n_inputs": logic["n_inputs"],
              "expected": logic["expected"], "rows": rows, "replicates": used,
              "means": means, "min_on": min_on, "max_off": max_off,
              "score": score, "works": works,
              "yfp0": yfp0, "yfp_std": yfp_std, "inducers": inducers,
              "means_rpu": None, "min_on_rpu": np.nan, "max_off_rpu": np.nan,
              "score_rpu": np.nan, "works_rpu": None}

    # The figures show RPU whenever the two references are given, and arbitrary
    # units only as a fallback; either way the file names carry no unit suffix.
    unit, plot_means = "AU", means
    plot_min_on, plot_max_off, plot_score, plot_works = min_on, max_off, score, works
    if yfp0 is not None and yfp_std is not None:
        m_rpu, on_rpu, off_rpu, score_rpu, works_rpu = verdict(
            rows, logic["expected"], key="median_rpu")
        print(f"  [verdict] min(ON)={on_rpu:.4f}  max(OFF)={off_rpu:.4f} RPU  "
              f"score={score_rpu:.2f}  -> {'WORKS' if works_rpu else 'FAILS'}")
        result.update(means_rpu=m_rpu, min_on_rpu=on_rpu, max_off_rpu=off_rpu,
                      score_rpu=score_rpu, works_rpu=works_rpu)
        unit, plot_means = "RPU", m_rpu
        plot_min_on, plot_max_off, plot_score = on_rpu, off_rpu, score_rpu
        plot_works = works_rpu

    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, re.sub(r"[^\w]+", "_", name).strip("_"))
    written = [plot_stacked_histograms(
        name, rows, logic["expected"], plot_means, logic["n_inputs"], plot_score,
        base + "_stacked_histograms", unit, stack_width, label_pos, inducers,
        plot_works)]
    if figures == "all":
        written.append(plot_medians(name, rows, logic["expected"], logic["n_inputs"],
                                    plot_min_on, plot_max_off, base + "_medians",
                                    unit, plot_works))

    if write_csv:
        written += list(write_tables(result, out_dir))
    if report:
        write_report(result, out_dir, [w for w in written if w])
    for w in written:
        if w:
            print(f"  -> {w}")
    return result


# =============================================================================
# 9. Dynamic circuits: the band detector
# =============================================================================
# A band detector is not judged against a truth table.  What counts is whether
# the output rises and comes back down over the sweep of the inducer
# concentration (aTc, ng/mL), inside a window the user gives.
#
# The verdict is read off the mean curve of the condition medians:
#
#   peak      the largest median inside the window; the circuit works when it
#             reaches --min-peak (0.25 RPU)
#   y_edge    the higher of the two medians at the edges of the window
#   score     peak / y_edge,  reported but it does not decide the verdict

BAND_COLOR = "#1E7D32"     # dark green: band detector figures
BAND_DARK = "#11501F"      # same hue, darker: markers and annotations

# Defaults of the mode.  x_pattern reads the x value of a file name (group 1),
# rep_pattern the replicate (group 1, '1' when it does not match).
DYN_MODES = {
    "band": dict(x_pattern=r"aTc\s*([0-9.]+)", rep_pattern=r"^\s*(\d+)\s*-",
                 xlabel="aTc (ng/mL)", x_unit="ng/mL", window=(0.0, 8.0),
                 x_fmt=lambda v: f"{v:g}", x_scale="category", zero_at=None,
                 color=BAND_COLOR, dark=BAND_DARK,
                 # works when the highest output of the band reaches 0.25 RPU
                 min_peak=0.25, ref_label="$y_{edge}$"),
}


def _keep(fname, include, exclude):
    """File name filter: must contain every --include, none of the --exclude."""
    low = fname.lower()
    if include and not all(s.lower() in low for s in include):
        return False
    if exclude and any(s.lower() in low for s in exclude):
        return False
    return True


def discover_dynamic(fcs_dir, x_pattern, rep_pattern, include=None, exclude=None,
                     quiet=False):
    """Group the .fcs files of a sweep by x value and replicate.

    Returns [(x, [(replicate, path), ...]), ...] sorted by x.
    """
    if not os.path.isdir(fcs_dir):
        raise SystemExit(f"folder not found: {fcs_dir}")
    xre, rre = re.compile(x_pattern, re.I), re.compile(rep_pattern, re.I)
    by_x = defaultdict(list)
    for f in sorted(os.listdir(fcs_dir)):
        if not f.lower().endswith(".fcs") or not _keep(f, include, exclude):
            continue
        # the x value is read from the name without '.fcs', so that a trailing
        # dot ('aTc 0.1.fcs') is not taken for part of the number
        m = xre.search(_ascii_digits(os.path.splitext(f)[0]))
        if not m:
            continue
        rep = rre.search(f)
        by_x[float(m.group(1).rstrip("."))].append((rep.group(1) if rep else "1",
                                                    os.path.join(fcs_dir, f)))
    series = [(x, sorted(by_x[x])) for x in sorted(by_x)]
    if not series:
        raise SystemExit(
            f"no .fcs file in {fcs_dir} matched the x pattern '{x_pattern}'.\n"
            f"  give another one with --x-pattern, or check --include/--exclude")
    if not quiet:
        n_rep = max(len(v) for _, v in series)
        print(f"  [files] {len(series)} x value(s), up to {n_rep} replicate(s)  "
              f"[{series[0][0]:g} ... {series[-1][0]:g}]")
    return series


def reference_series(fcs_dir, tag, x_pattern, exclude=None, label=""):
    """Per-x reference median from the files whose name contains tag.

    The RPU references of a time course are measured at every time point
    ('0h-1201.fcs', '1h-1201.fcs', ...), so YFP0 and YFP_RPU are resolved per x
    rather than once.  --include is not applied here (it selects the circuit),
    --exclude is (it separates e.g. a control set from the main set).
    """
    xre = re.compile(x_pattern, re.I)
    out = {}
    for f in sorted(os.listdir(fcs_dir)):
        if not f.lower().endswith(".fcs") or tag.lower() not in f.lower():
            continue
        if not _keep(f, None, exclude):
            continue
        m = xre.search(_ascii_digits(os.path.splitext(f)[0]))
        if m:
            out.setdefault(float(m.group(1).rstrip(".")), []).append(
                os.path.join(fcs_dir, f))
    if not out:
        raise SystemExit(f"[{label}] no .fcs file contains '{tag}' in {fcs_dir}")
    med = {x: float(np.mean([np.median(gated_fitc(p)) for p in paths]))
           for x, paths in out.items()}
    lo, hi = min(med.values()), max(med.values())
    print(f"  [{label}] '{tag}': {len(med)} x value(s), median {lo:,.1f} ... {hi:,.1f}")
    return med


def reference_table(text, label=""):
    """Per-x reference written out as numbers: '0=716.9,1=668,2=453' -> dict.

    Used when the blank / standard of a time course was measured at every x but
    the .fcs files are not in --fcs-dir (the medians then come from the plate
    reader workbook of that experiment).  Same result as --blank-tag.
    """
    ref = {}
    for part in str(text).split(","):
        if not part.strip():
            continue
        x, sep, v = part.partition("=")
        try:
            if not sep:
                raise ValueError
            ref[float(x)] = float(v)
        except ValueError:
            raise SystemExit(f"[{label}] not an 'x=value' pair: '{part.strip()}'")
    lo, hi = min(ref.values()), max(ref.values())
    print(f"  [{label}] {len(ref)} x value(s) given, median {lo:,.1f} ... {hi:,.1f}")
    return ref


def _ref_at(ref, x):
    """A reference is either one number or one number per x value."""
    if ref is None or isinstance(ref, float):
        return ref
    if x in ref:
        return ref[x]
    nearest = min(ref, key=lambda k: abs(k - x))      # fall back to the closest x
    return ref[nearest]


def measure_dynamic(series, yfp0=None, yfp_std=None):
    """Gated median and histogram of every file of the sweep, in AU and in RPU."""
    rows, n_negative = [], 0
    for x, flist in series:
        per_rep = []
        for rep_name, path in flist:
            fitc = gated_fitc(path)
            median = float(np.median(fitc))
            counts, edges = log_histogram(fitc, AU_XMIN, AU_XMAX)
            sample = dict(rep=rep_name, path=path, n_events=len(fitc), median=median,
                          counts=counts, edges=edges)
            y0, ystd = _ref_at(yfp0, x), _ref_at(yfp_std, x)
            if y0 is not None and ystd is not None:
                c = rpu_constant(median, y0, ystd)
                sample["c"] = c
                sample["yfp0"], sample["yfp_std"] = y0, ystd
                sample["median_rpu"] = (median - y0) / (ystd - y0)
                values = fitc * c if c > 0 else np.array([])
                if c <= 0:
                    n_negative += 1
                sample["counts_rpu"], sample["edges_rpu"] = log_histogram(
                    values, RPU_XMIN, RPU_XMAX)
            per_rep.append(sample)
        rows.append(per_rep)
    if n_negative:
        print(f"  [RPU] ! {n_negative} sample(s) are dimmer than the blank (YFP0); "
              f"their distribution cannot be shown on an RPU axis")
    return rows


def peak_verdict(xs, means, window, mode="band", min_peak=0.25):
    """Does the circuit work, and how high is its peak?

    Only the points with window[0] <= x <= window[1] are judged.  A band
    detector works when the highest output inside the band window reaches
    min_peak (0.25 RPU).  Its score, peak divided by the larger of the two
    window edges, is reported but does not decide the verdict.
    """
    xs, means = np.asarray(xs, float), np.asarray(means, float)
    lo, hi = window
    inside = (xs >= lo) & (xs <= hi) & np.isfinite(means)
    out = dict(window=(lo, hi), n_points=int(inside.sum()), mode=mode,
               x_peak=np.nan, y_peak=np.nan, x_ref=np.nan, y_ref=np.nan,
               score=np.nan, interior=False, works=False, min_peak=min_peak)
    if inside.sum() < 3:
        return out
    xw, yw = xs[inside], means[inside]
    i = int(np.argmax(yw))
    out.update(x_peak=float(xw[i]), y_peak=float(yw[i]),
               interior=bool(0 < i < len(yw) - 1))

    # score: peak over the higher of the two edges of the band window
    edge = 0 if yw[0] >= yw[-1] else -1
    out["x_ref"], out["y_ref"] = float(xw[edge]), float(yw[edge])
    out["works"] = bool(out["y_peak"] >= min_peak)
    if out["y_ref"] > 0:
        out["score"] = out["y_peak"] / out["y_ref"]
    return out


def plot_response(name, xs, rows, info, out_base, xlabel, key="median_rpu",
                  unit="RPU", y_scale="linear", x_fmt=str, x_scale="category",
                  color=BAND_COLOR, dark=BAND_DARK, zero_at=None,
                  ref_label="$y_{edge}$", style="classic"):
    """One-page behaviour of the circuit: median output against concentration.

    Mean of the replicates as a filled marker, error bars = SD, and nothing
    drawn between the points.  The peak and the window edge y_edge are marked.

    style 'dot' is the lab's dot-plot layout: a 12 x 5 inch figure, black error
    bars with wide caps, every replicate as a white dot with a black edge next
    to the mean, and larger axis labels.  Ticks, colours and the marked lines
    stay the same as in 'classic'.

    x_scale 'category' (the default) spaces the measured values evenly and
    labels every one of them, so x = 0 is shown like any other concentration.
    'linear' is a true linear axis.  'log' is the natural axis of a
    concentration series, but x = 0 has no log
    position: with zero_at it is drawn at that x, which is also where the axis
    starts, so the point sits on the y axis and its tick is labelled '0';
    without zero_at the point is left out of that figure only.  Either way x = 0
    stays in the verdict, the tables and the report.
    """
    xs = np.asarray(xs, float)
    means, sds, rows_raw = [], [], []
    for per in rows:
        v = np.array([s[key] for s in per if np.isfinite(s.get(key, np.nan))])
        means.append(v.mean() if len(v) else np.nan)
        sds.append(v.std(ddof=1) if len(v) > 1 else 0.0)
        rows_raw.append(v)
    means, sds = np.array(means), np.array(sds)

    zero_shift = {}
    if x_scale == "log" and np.any(xs <= 0):
        if zero_at:                              # draw x = 0 at the left decade
            zero_shift = {v: zero_at for v in xs[xs <= 0]}   # rows_raw keeps its order
            xs = np.where(xs <= 0, zero_at, xs)
            print(f"  [plot] x = 0 is drawn at {zero_at:g} and its tick labelled '0'")
        else:                                    # x <= 0 has no log position
            drop = xs <= 0
            print(f"  [plot] {int(drop.sum())} point(s) with x <= 0 are not drawn "
                  f"on the log x axis ({', '.join(f'{v:g}' for v in xs[drop])})")
            xs, means, sds = xs[~drop], means[~drop], sds[~drop]
            rows_raw = [v for v, d in zip(rows_raw, drop) if not d]
    n = len(xs)
    pos = np.arange(n, dtype=float) if x_scale == "category" else xs

    def to_pos(value):                           # x value -> position on the axis
        value = zero_shift.get(value, value)
        return float(np.interp(value, xs, pos)) if x_scale == "category" else value

    dot = (style == "dot")
    fig_w = 12.0 if dot else max(4.8, 0.40 * n + 2.6)
    fig, ax = plt.subplots(figsize=(fig_w, 5.0 if dot else 3.6))
    # room on the right for the y_edge / threshold labels
    fig.subplots_adjust(left=(1.35 if dot else 1.05) / fig_w,
                        right=1 - (0.95 if dot else 0.75) / fig_w,
                        bottom=0.16 if dot else 0.2, top=0.90 if dot else 0.87)

    if x_scale == "log":
        # with zero_at the x = 0 point sits exactly on the y axis (left spine)
        left = zero_at if zero_shift else xs.min() * 0.7
        right = xs.max() * 1.4
    else:
        span = pos.max() - pos.min() or 1.0
        left, right = pos.min() - 0.03 * span, pos.max() + 0.07 * span
    # every measured point is drawn the same way; which ones the verdict used is
    # in report.txt and in the 'in_window' column of per_x.csv

    # points only: nothing is drawn between two measured x values
    if dot:
        ax.errorbar(pos, means, yerr=sds, fmt="none", ecolor="black", linewidth=1.5,
                    capsize=5, zorder=3)
        rng = np.random.default_rng(0)            # fixed, so the jitter is reproducible
        for x, v in zip(pos, rows_raw):           # every replicate as a white dot
            if not len(v):
                continue
            j = (x * 10 ** rng.uniform(-0.03, 0.03, len(v)) if x_scale == "log"
                 else x + rng.uniform(-0.08, 0.08, len(v)))
            ax.scatter(j, v, facecolors="white", edgecolors="black", s=35,
                       linewidth=1.0, zorder=4)
        ax.scatter(pos, means, facecolors=color, edgecolors="black", s=90,
                   linewidth=1.5, zorder=5, clip_on=False)
    else:
        ax.errorbar(pos, means, yerr=sds, fmt="none", ecolor=dark, elinewidth=0.9,
                    capsize=2.5, capthick=0.9, zorder=4)
        ax.scatter(pos, means, s=34, color=color, edgecolors=dark, linewidth=0.7,
                   zorder=5, clip_on=False)   # a point on the spine stays a full circle

    top = np.nanmax(means + sds)
    if y_scale == "log":                    # 1, 2, 5 ticks, written as plain numbers
        ax.set_yscale("log")
        if np.isfinite(top) and top > 0:
            ax.set_ylim(top=top * 1.7)      # headroom for the peak annotation
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0),
                                                      numticks=12))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: f"{v:g}" if 1e-3 <= v < 1e4
            else f"$10^{{{int(round(np.log10(v)))}}}$"))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    else:
        ax.set_ylim(0, top * 1.22 if np.isfinite(top) and top > 0 else None)
    if x_scale == "log":
        ax.set_xscale("log")
        if zero_shift:       # decade ticks only, the one holding x = 0 labelled '0'
            k0, k1 = int(round(np.log10(zero_at))), int(np.ceil(np.log10(right)))
            ticks = [10.0 ** k for k in range(k0, k1 + 1) if left <= 10.0 ** k <= right]
            ax.set_xticks(ticks)
            ax.set_xticklabels(["0" if np.isclose(t, zero_at) else
                                f"$10^{{{int(round(np.log10(t)))}}}$" for t in ticks])
            ax.set_xticks([], minor=True)
    elif x_scale == "category":
        ax.set_xticks(pos)
        ax.set_xticklabels([f"{v:g}" for v in xs], fontsize=14 if dot else 9,
                           rotation=0 if dot or n <= 10 else 90)
    ax.set_xlim(left, right)

    # drawn once the scales are set, so that the text can be placed in axes
    # coordinates and flipped below the peak when it would run into the title
    thr = info["min_peak"]
    # the two right-hand labels can sit on almost the same height: push them apart
    lo, hi = ax.get_ylim()
    near = (thr and np.isfinite(info["y_ref"])
            and abs(info["y_ref"] - thr) < 0.05 * (hi - lo))
    if thr:                                          # the work/fail threshold
        ax.axhline(thr, color="#bbbbbb", ls=(0, (1, 2)), lw=1.0, zorder=2)
        ax.text(right, thr, f" {thr:g}", ha="left", fontsize=9, color="#999999",
                va=("top" if thr < info["y_ref"] else "bottom") if near else "center",
                clip_on=False)
    if np.isfinite(info["y_ref"]):      # the higher edge of the band window
        ax.axhline(info["y_ref"], color="#999999", ls="--", lw=1.0, zorder=2)
        ax.text(right, info["y_ref"], f" {ref_label}", ha="left", fontsize=9,
                color="#777777", clip_on=False,
                va=("bottom" if thr and thr < info["y_ref"] else "top")
                if near else "center")
    if np.isfinite(info["y_peak"]) and info["x_peak"] >= xs.min():
        xp = to_pos(info["x_peak"])
        ax.axvline(xp, color=dark, ls=(0, (3, 2.5)), lw=1.0, zorder=2)
        right_half = xp > np.mean(pos)                       # keep the text inside
        high = ax.transAxes.inverted().transform(
            ax.transData.transform((xp, info["y_peak"])))[1] > 0.78
        ax.annotate(f"peak {info['y_peak']:.3g} {unit}\nat {x_fmt(info['x_peak'])}",
                    (xp, info["y_peak"]), textcoords="offset points",
                    xytext=(-7 if right_half else 7, -7 if high else 7), fontsize=9,
                    color=dark, ha="right" if right_half else "left",
                    va="top" if high else "bottom")

    fs = 15 if dot else 11
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.set_ylabel(f"Median YFP ({unit})", fontsize=fs)
    if dot:
        ax.tick_params(axis="both", labelsize=14)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    verdict_txt = "WORKS" if info["works"] else "FAILS"
    score = f"score {info['score']:.2f}" if np.isfinite(info["score"]) else "score n/a"
    ax.set_title(f"{name}   ({verdict_txt}, {score})", fontsize=16 if dot else 12,
                 fontweight="bold")
    return save(fig, out_base)


def plot_dynamic_stack(name, xs, rows, out_base, info, unit="RPU", xlabel=None,
                       fig_w=5.0, x_fmt=str, key="median_rpu", color=BAND_COLOR,
                       dark=BAND_DARK):
    """One histogram row per x value, in one colour, with the median marked.

    The dashed vertical line is the mean of the replicate medians, i.e. the
    value the response figure plots at that x.
    """
    rpu = (unit == "RPU")
    k_cnt, k_edg = ("counts_rpu", "edges_rpu") if rpu else ("counts", "edges")
    xmin, xmax = (RPU_XMIN, RPU_XMAX) if rpu else (AU_XMIN, AU_XMAX)
    use = [(x, per) for x, per in zip(xs, rows) if per]
    if not use:
        return None
    n = len(use)

    fig, axes = plt.subplots(n, 1, figsize=(fig_w, ROW_HEIGHT * n), sharex=True,
                             sharey=True)
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.21, right=0.95, bottom=0.105 * 8 / n,
                        top=1 - 0.052 * 8 / n, hspace=0.0)
    counts = [np.mean([r[k_cnt] for r in per], axis=0) for _, per in use]
    edges = use[0][1][0][k_edg]
    peak = max(max(c[1:].max() if len(c) > 1 else c.max() for c in counts), 1)

    for ax, (x, per), cnt in zip(axes, use, counts):
        fill = np.append(cnt > peak * HIST_MIN_FRAC, False)
        ax.fill_between(edges, np.append(cnt, 0), where=fill, step="post",
                        color=color, linewidth=0)
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(0, peak * 1.15)
        ax.set_yticks([])
        ax.spines["top"].set_visible(ax is axes[0])
        ax.text(0.045, 0.82, x_fmt(x), transform=ax.transAxes, ha="left", va="top",
                fontsize=FS_LABEL)
        med = np.mean([s[key] for s in per if np.isfinite(s.get(key, np.nan))] or [np.nan])
        if np.isfinite(med) and med > 0:
            ax.axvline(med, color=dark, linestyle=(0, (3, 2.5)), linewidth=1.2, zorder=4)
        if np.isfinite(med):
            ax.text(0.97, 0.82, f"{med:.3g} {unit}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=10, color=dark)
    axes[-1].tick_params(axis="x", which="major", labelsize=FS_TICK, length=6.5, width=1.1)
    axes[-1].tick_params(axis="x", which="minor", length=3.5, width=0.9)
    axes[-1].set_xlabel(f"YFP Fluorescence ({unit})", fontsize=FS_LABEL)
    fig.text(0.055, 0.53, xlabel or "x", rotation=90, ha="center", va="center",
             fontsize=FS_LABEL)
    score = f"score {info['score']:.2f}" if np.isfinite(info["score"]) else "score n/a"
    fig.text(0.5, 1 - 0.012 * 8 / n, f"{name}   ({score})", ha="center", va="top",
             fontsize=15, fontweight="bold")
    return save(fig, out_base)


def write_tables_dynamic(result, out_dir):
    """per_sample.csv (one row per file) and per_x.csv (one row per x value)."""
    rpu = result["yfp0"] is not None
    key, med_col = ("median_rpu", "median_RPU") if rpu else ("median", "median_FITC_A")
    fmt = (lambda v: f"{v:.5f}") if rpu else (lambda v: f"{v:.1f}")
    xcol = f"{result['mode']}_x_{result['x_unit']}".replace("/", "_per_")

    p1 = os.path.join(out_dir, "per_sample.csv")
    with open(p1, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["circuit", "mode", xcol, "replicate", "gated_events", med_col]
                   + (["YFP0", "YFP_RPU", "RPU_c"] if rpu else []) + ["file"])
        for x, per in zip(result["xs"], result["rows"]):
            for s in per:
                row = [result["name"], result["mode"], f"{x:g}", s["rep"],
                       s["n_events"], fmt(s[key])]
                if rpu:
                    row += [f"{s['yfp0']:.1f}", f"{s['yfp_std']:.1f}", f"{s['c']:.6e}"]
                w.writerow(row + [os.path.basename(s["path"])])

    p2 = os.path.join(out_dir, "per_x.csv")
    with open(p2, "w", newline="") as fh:
        w = csv.writer(fh)
        unit = "RPU" if rpu else "FITC_A"
        w.writerow(["circuit", "mode", xcol, "in_window", "n_replicates",
                    f"mean_{med_col}", f"sd_{unit}", f"se_{unit}"])
        lo, hi = result["info"]["window"]
        for x, per in zip(result["xs"], result["rows"]):
            v = np.array([s[key] for s in per if np.isfinite(s.get(key, np.nan))])
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            w.writerow([result["name"], result["mode"], f"{x:g}",
                        "yes" if lo <= x <= hi else "no", len(v),
                        fmt(v.mean()) if len(v) else "", fmt(sd) if len(v) else "",
                        fmt(sd / np.sqrt(len(v))) if len(v) else ""])
    return p1, p2


def write_report_dynamic(result, out_dir, files):
    """Plain-text summary of a band detector run."""
    info = result["info"]
    rpu = result["yfp0"] is not None
    unit = "RPU" if rpu else "AU"
    key = "median_rpu" if rpu else "median"
    fmt = (lambda v: f"{v:>14.4f}") if rpu else (lambda v: f"{v:>14,.1f}")
    lo, hi = info["window"]
    path = os.path.join(out_dir, "report.txt")
    with open(path, "w") as fh:
        W = fh.write
        W(f"Circuit validation report - {result['name']}\n")
        W("=" * 72 + "\n\n")
        W(f"  mode          : {result['mode']} (inducer sweep)\n")
        W(f"  data folder   : {result['fcs_dir']}\n")
        W(f"  x values      : {len(result['xs'])} "
          f"({result['xs'][0]:g} ... {result['xs'][-1]:g} {result['x_unit']})\n")
        W(f"  replicates    : up to {max(len(p) for p in result['rows'])}\n")
        W(f"  window        : {lo:g} ... {hi:g} {result['x_unit']}   "
          f"({info['n_points']} point(s) judged)\n")
        W(f"  criterion     : peak >= {info['min_peak']:g} {unit}\n")
        if rpu:
            y0, ys = result["yfp0"], result["yfp_std"]
            W(f"  YFP0          : {_ref_text(y0)}   (blank / promoterless control)\n")
            W(f"  YFP_RPU       : {_ref_text(ys)}   (RPU standard)\n")
        else:
            W("  RPU           : not converted (--blank / --standard not given)\n")
            W("  ! the threshold below is defined in RPU, so the verdict of\n"
              "    this run is not meaningful; the figures show raw fluorescence\n")
        W("\n")
        W(f"  {'#':>2}  {result['x_unit']:<10}{'window':<9}{'n':>3}{f'median ({unit})':>14}\n")
        W("  " + "-" * 53 + "\n")
        for i, (x, per) in enumerate(zip(result["xs"], result["rows"])):
            v = [s[key] for s in per if np.isfinite(s.get(key, np.nan))]
            inside = "in" if lo <= x <= hi else "out"
            W(f"  {i + 1:>2}  {x:<10g}{inside:<9}{len(v):>3}"
              f"{fmt(np.mean(v)) if v else 'no value':>14}\n")
        W("\n")
        xu = result["x_unit"]
        if not np.isfinite(info["y_peak"]):
            W("  not enough points inside the window to judge\n")
        else:
            W(f"  a band detector works when the highest output inside the band\n"
              f"  reaches {info['min_peak']:g} {unit}.  The score, peak over the higher\n"
              f"  of the two edges of the window, is reported but does not decide it.\n")
            W(f"    peak    = {info['y_peak']:.4f} {unit} at {info['x_peak']:g} {xu}"
              f"{'' if info['interior'] else '   (on the edge of the window)'}\n")
            W(f"    y_edge  = {info['y_ref']:.4f} {unit} at {info['x_ref']:g} {xu}"
              f"   (higher of the two window edges)\n")
            W(f"    score   = {info['score']:.3f}   (peak / y_edge)\n")
            W(f"    peak {'>=' if info['works'] else '<'} {info['min_peak']:g} {unit}"
              f"  -> {'WORKS' if info['works'] else 'FAILS'}\n")
        W("\n  files written\n")
        for f in files:
            base = os.path.basename(f)
            W(f"    {base}\n" if "." in base else f"    {base}.svg / .png\n")
    return path


def _ref_text(ref):
    if isinstance(ref, dict):
        return (f"per x value, {min(ref.values()):,.1f} ... {max(ref.values()):,.1f}")
    return f"{ref:,.1f}"


def analyse_dynamic(name, fcs_dir, out_dir, mode="band", yfp0=None, yfp_std=None,
                    window=None, min_peak=None,
                    x_pattern=None, rep_pattern=None,
                    include=None, exclude=None, xlabel=None, y_scale="linear",
                    stack_width=5.0, figures="all", write_csv=True, report=True,
                    x_scale=None, color=None, zero_at=None, style="classic"):
    """Analyse one band detector and write its figures and tables."""
    cfg = DYN_MODES[mode]
    x_pattern = x_pattern or cfg["x_pattern"]
    rep_pattern = rep_pattern or cfg["rep_pattern"]
    xlabel = xlabel or cfg["xlabel"]
    window = tuple(window) if window else cfg["window"]
    x_fmt, x_scale = cfg["x_fmt"], x_scale or cfg["x_scale"]
    color = color or cfg["color"]
    dark = cfg["dark"] if color == cfg["color"] else color
    min_peak = cfg["min_peak"] if min_peak is None else min_peak

    print(f"\n[{name}]  mode {mode}")
    series = discover_dynamic(fcs_dir, x_pattern, rep_pattern, include, exclude)
    xs = [x for x, _ in series]
    rows = measure_dynamic(series, yfp0, yfp_std)

    rpu = yfp0 is not None and yfp_std is not None
    key, unit = ("median_rpu", "RPU") if rpu else ("median", "AU")
    means = [np.mean([s[key] for s in per if np.isfinite(s.get(key, np.nan))] or [np.nan])
             for per in rows]
    info = peak_verdict(xs, means, window, mode, min_peak)
    info["unit"] = unit
    if np.isfinite(info["y_peak"]):
        print(f"  [verdict] peak {info['y_peak']:.4g} {unit} at {x_fmt(info['x_peak'])}, "
              f"threshold {min_peak:g} {unit}, score {info['score']:.2f}"
              f"  -> {'WORKS' if info['works'] else 'FAILS'}")
        if not rpu:
            print(f"  [!] the {min_peak:g} threshold is defined in RPU, but this run "
                  f"is in arbitrary units (--blank/--standard not given)")
    else:
        print("  [verdict] not enough points inside the window")

    result = {"name": name, "mode": mode, "fcs_dir": fcs_dir, "xs": xs, "rows": rows,
              "means": means, "info": info, "yfp0": yfp0, "yfp_std": yfp_std,
              "x_unit": cfg["x_unit"], "unit": unit,
              "score": info["score"], "works": info["works"], "tool": ""}

    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, re.sub(r"[^\w]+", "_", name).strip("_"))
    written = [plot_response(name, xs, rows, info, base + "_response", xlabel,
                             key, unit, y_scale, x_fmt, x_scale, color, dark,
                             cfg.get("zero_at") if zero_at is None else zero_at,
                             cfg["ref_label"], style)]
    if figures == "all":
        written.append(plot_dynamic_stack(name, xs, rows, base + "_stacked_histograms",
                                          info, unit, xlabel, stack_width, x_fmt, key,
                                          color, dark))
    if write_csv:
        written += list(write_tables_dynamic(result, out_dir))
    if report:
        write_report_dynamic(result, out_dir, [w for w in written if w])
    for w in written:
        if w:
            print(f"  -> {w}")
    return result


# =============================================================================
# 10. Batch mode for this study (DeepCirc 1-11 and the synthesis-tool comparison)
# =============================================================================
REV_DIR = os.path.join(HERE, "ABC, Yosys, Cello (Revision)")
RPU_XLSX_DIR = os.path.join(HERE, "ABC, Yosys, Cello")
VERILOG_DIR = os.path.join(HERE, "verilog")

# name, synthesis tool, .fcs folder, target logic, (RPU workbook, sheet)
XL_0623 = "260623 0x2B_Cello, 0xE3_ABC, 0x2C_ABC.xlsx"
XL_0627 = "260627 0xE3_ABC, 0x2B_Yosys, 0x2C_Yosys.xlsx"
XL_0701 = "260701 0x2B_ABC, 0x4D_ABC, 0xE3_ABC time-course.xlsx"
XL_0717 = "260717 00BF_ABC, 00F7_Cello, 0F07_Cello time-course 측정.xlsx"
XL_SRC = "Source data.xlsx"
BATCH = [
    ("DeepCirc 1",  "DeepCirc", "DeepCirc 1 (0x00BF)",  "0x00BF", (XL_SRC, "Fig 4. DeepCirc 1")),
    ("DeepCirc 2",  "DeepCirc", "DeepCirc 2 (0x00F7)",  "0x00F7", (XL_SRC, "Fig 4. DeepCirc 2")),
    ("DeepCirc 3",  "DeepCirc", "DeepCirc 3 (0x0F07)",  "0x0F07", (XL_SRC, "Fig 4. DeepCirc 3")),
    ("DeepCirc 4",  "DeepCirc", "DeepCirc 4 (0x00FB)",  "0x00FB", (XL_SRC, "Fig 4. DeepCirc 4")),
    ("DeepCirc 5",  "DeepCirc", "DeepCirc 5 (0xE3_ML)", "0xE3",   (XL_SRC, "Fig 5. DeepCirc 5")),
    ("DeepCirc 6",  "DeepCirc", "DeepCirc 6_(2Bm_DT1)", "0x2B",   (XL_SRC, "Fig 5. DeepCirc 6")),
    ("DeepCirc 7",  "DeepCirc", "DeepCirc 7_(2Bm_DT2)", "0x2B",   (XL_SRC, "Fig 5. DeepCirc 7")),
    ("DeepCirc 8",  "DeepCirc", "DeepCirc 8_(2Bm_DT3)", "0x2B",   (XL_SRC, "Fig 5. DeepCirc 8")),
    ("DeepCirc 9",  "DeepCirc", "DeepCirc 9 triplicate (0x2C, manuscript)", "0x2C",
     (XL_SRC, "Fig 5. DeepCirc 9")),
    ("DeepCirc 10", "DeepCirc", "DeepCirc 10 (0x4D_ML, manuscript)", "0x4D",
     (XL_SRC, "Fig 5. DeepCirc 10")),
    ("DeepCirc 11", "DeepCirc", "DeepCirc 11 (0x7B_ML)", "0x7B",  (XL_SRC, "Fig 5. DeepCirc 11")),
    ("0x00BF (ABC)",   "ABC",   os.path.join(REV_DIR, "0x00BF_ABC"),                   "0x00BF", (XL_0717, "5h")),
    ("0x00F7 (Cello)", "Cello", os.path.join(REV_DIR, "00F7 Cello short time-course"), "0x00F7", (XL_0717, "5h")),
    ("0x0F07 (Cello)", "Cello", os.path.join(REV_DIR, "0F07 Cello short time-course"), "0x0F07", (XL_0717, "5h")),
    ("0x2B (ABC)",     "ABC",   os.path.join(REV_DIR, "0x2B_ABC"),                     "0x2B",   (XL_0701, "5h")),
    ("0x2B (Cello)",   "Cello", os.path.join(REV_DIR, "0x2B_Cello"),                   "0x2B",   (XL_0623, "Sheet 1")),
    ("0x2B (Yosys)",   "Yosys", os.path.join(REV_DIR, "0x2B_Yosys"),                   "0x2B",   (XL_0627, "Sheet 1")),
    ("0x2C (ABC)",     "ABC",   os.path.join(REV_DIR, "0x2C_ABC"),                     "0x2C",   (XL_0623, "Sheet 1")),
    ("0x2C (Yosys)",   "Yosys", os.path.join(REV_DIR, "0x2C_Yosys"),                   "0x2C",   (XL_0627, "Sheet 1")),
    ("0x4D (ABC)",     "ABC",   os.path.join(REV_DIR, "0x4D_ABC short time-course"),   "0x4D",   (XL_0701, "5h")),
    ("0xE3 (ABC)",     "ABC",   os.path.join(REV_DIR, "0xE3_ABC"),                     "0xE3",   (XL_0701, "5h")),
]


def excel_reference(workbook, sheet, timepoint=None):
    """YFP0 / YFP_RPU from a plate-reader workbook of this study.

    The sheet holds a 'pAN1201' block (promoterless control) and a 'pAN1717'
    block (RPU standard); the value used is the mean of their per-condition
    median fluorescence.  With --timepoint, a sheet of that name is preferred.
    """
    import openpyxl
    path = os.path.join(RPU_XLSX_DIR, workbook)
    if not os.path.exists(path):
        print(f"  [RPU] workbook not found: {path}")
        return None, None
    wb = openpyxl.load_workbook(path, data_only=True)
    if timepoint and timepoint in wb.sheetnames:
        sheet = timepoint
    if sheet not in wb.sheetnames:
        print(f"  [RPU] sheet '{sheet}' not in {workbook}")
        return None, None
    ws = wb[sheet]

    def block_mean(label):
        for row in ws.iter_rows(min_row=1, max_row=120):
            for cell in row:
                if isinstance(cell.value, str) and cell.value.strip() == label:
                    for dr in (1, 2, 3):
                        tag = ws.cell(cell.row + dr, cell.column).value
                        if isinstance(tag, str) and tag.strip().lower().startswith("flu"):
                            vals = [ws.cell(cell.row + dr, c).value
                                    for c in range(cell.column + 1, cell.column + 18)]
                            vals = [float(v) for v in vals if isinstance(v, (int, float))]
                            if len(vals) >= 8:      # drop the trailing 'Avg.' cell
                                return float(np.mean(vals[:16 if len(vals) >= 16 else 8]))
        return None

    y0, ystd = block_mean("pAN1201"), block_mean("pAN1717")
    if y0 is None or ystd is None:
        print(f"  [RPU] pAN1201 / pAN1717 not found in {workbook} [{sheet}]")
        return None, None
    print(f"  [RPU] YFP0={y0:,.1f}  YFP_RPU={ystd:,.1f}   <- {workbook} [{sheet}]")
    return y0, ystd


def run_batch(args):
    todo = [c for c in BATCH if not args.only or c[0] in args.only]
    if not todo:
        raise SystemExit(f"no such circuit. registered: {[c[0] for c in BATCH]}")
    os.makedirs(args.out, exist_ok=True)
    results = []
    for name, tool, folder, hex_str, ref in todo:
        fcs_dir = folder if os.path.isabs(folder) else os.path.join(HERE, folder)
        verilog = os.path.join(VERILOG_DIR, f"{hex_str}.v")
        if not os.path.exists(verilog):
            verilog = write_verilog(hex_str, VERILOG_DIR)
        y0, ystd = excel_reference(*ref, timepoint=args.timepoint)
        out_dir = os.path.join(args.out, re.sub(r"[^\w]+", "_", name).strip("_"))
        results.append(analyse(name, fcs_dir, verilog, out_dir, y0, ystd,
                               args.timepoint, tool, args.stack_width,
                               args.stack_labels, args.figures,
                               write_csv=(args.figures == "all"),
                               report=(args.figures == "all"),
                               inducers=args.inducers))

    if args.figures != "all":
        print(f"\n  stacked histograms only -> {args.out}")
        return

    # one summary table and one score figure for the whole batch
    path = os.path.join(args.out, "circuit_scores.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["order", "circuit", "tool", "hex", "replicates",
                    "min_ON_RPU", "max_OFF_RPU", "score", "verdict",
                    "YFP0", "YFP_RPU"])
        for i, r in enumerate(results, 1):
            has = np.isfinite(r["score_rpu"])
            w.writerow([i, r["name"], r["tool"], r["hex"], ";".join(r["replicates"]),
                        f"{r['min_on_rpu']:.5f}" if has else f"{r['min_on']:.1f}",
                        f"{r['max_off_rpu']:.5f}" if has else f"{r['max_off']:.1f}",
                        f"{r['score_rpu']:.3f}" if has else f"{r['score']:.3f}",
                        ("WORKS" if r["works_rpu"] else "FAILS") if has
                        else ("WORKS" if r["works"] else "FAILS"),
                        f"{r['yfp0']:,.1f}" if r["yfp0"] else "",
                        f"{r['yfp_std']:,.1f}" if r["yfp_std"] else ""])
    use_rpu = all(np.isfinite(r["score_rpu"]) for r in results)
    plot_scores(results, os.path.join(args.out, "circuit_scores"),
                unit="RPU" if use_rpu else "AU",
                key="score_rpu" if use_rpu else "score")

    print("\n" + "=" * 68)
    print(f"{'circuit':<16}{'tool':<10}{'hex':<9}{'score':>10}  verdict")
    print("=" * 68)
    for r in results:
        has = np.isfinite(r["score_rpu"])
        print(f"{r['name']:<16}{r['tool']:<10}{r['hex']:<9}"
              f"{(r['score_rpu'] if has else r['score']):>10.2f}  "
              f"{'WORKS' if (r['works_rpu'] if has else r['works']) else 'FAILS'}")
    print("=" * 68)
    print(f"summary table : {path}")
    print(f"output folder : {args.out}")


# =============================================================================
# 11. Command line
# =============================================================================
EPILOG = textwrap.dedent("""
    RPU conversion
    --------------
    Fluorescence is converted to Relative Promoter Units following Nielsen et al.
    (Science 2016, "Genetic circuit design automation", supplementary eq. S7/S9).
    Two reference strains measured in the same experiment are needed:

      --blank     B  cells carrying the promoterless standard (pAN1201 here).
                     Their median fluorescence is YFP0, the autofluorescence
                     background of the host.
      --standard  S  cells carrying the RPU standard plasmid (pAN1717 here), in
                     which YFP is expressed from the reference promoter.
                     Their median fluorescence is YFP_RPU, which equals 1 RPU.

    Each is either a number (a median measured elsewhere) or a path to an .fcs
    file or a folder of .fcs files, which is then gated and measured here.

      median of a sample        RPU  = (M - YFP0) / (YFP_RPU - YFP0)        eq. S7
      every single cell         RPU_cell = FITC-A_cell * c,
                                c = (M - YFP0) / (M * (YFP_RPU - YFP0))     eq. S9

    Without --blank and --standard the figures, tables and verdict stay in
    arbitrary units.

    File names
    ----------
    Condition files are '<prefix> (+-+).fcs', one prefix per replicate; a time
    point in the prefix ('5h1-', '7h-') keeps time points apart (--timepoint).
    Plate exports 'NN-Well-R1.fcs' are read as one replicate per plate row.

    Examples
    --------
      # one circuit, RPU from the two reference .fcs files
      python genetic_circuit_validation.py -d "DeepCirc 5 (0xE3_ML)" -v verilog/0xE3.v \\
          -b refs/pAN1201.fcs -s refs/pAN1717.fcs -o results/DeepCirc_5

      # reference medians already known
      python genetic_circuit_validation.py -d data/circuit -v logic.v -b 553.2 -s 30155.6

      # name the inducers of a 3-input circuit (left to right in the labels)
      python genetic_circuit_validation.py -d data/circuit -v logic.v -i Ara aTc IPTG

      # arbitrary units only, labels outside on the left, narrower figure
      python genetic_circuit_validation.py -d data/circuit -v logic.v \\
          --stack-labels left --stack-width 5

      # regenerate the Verilog files of the truth tables
      python genetic_circuit_validation.py --write-verilog 0x2B 0x00BF

      # band detector: sweep of aTc, peak judged between 0 and 8 ng/mL
      python genetic_circuit_validation.py --mode band \\
          -d "4-node band detector Topology 1 FACS raw data" \\
          -b 541.53 -s 29597.73 --window 0 8 -o results/band_topology1

      # batch mode of this study (registered circuits, RPU from the workbooks)
      python genetic_circuit_validation.py --batch -o criteria_results
      python genetic_circuit_validation.py --batch --only "DeepCirc 5" "0x2B (Cello)"
""")


def run_dynamic(args, ap):
    """--mode band: one sweep, from the command line."""
    if not args.fcs_dir:
        ap.error("--fcs-dir is required")
    blank = args.blank or args.blank_tag
    standard = args.standard or args.standard_tag
    if bool(blank) != bool(standard):
        ap.error("a blank and a standard must be given together to convert to RPU "
                 "(--blank/--standard for one value, --blank-tag/--standard-tag "
                 "when they are measured at every x)")

    cfg = DYN_MODES[args.mode]
    x_pattern = args.x_pattern or cfg["x_pattern"]
    name = args.name or os.path.basename(os.path.normpath(args.fcs_dir))

    def reference(value, tag, label):
        if tag:
            return reference_series(args.fcs_dir, tag, x_pattern, args.exclude, label)
        if value is not None and "=" in str(value):
            return reference_table(value, label)
        return reference_median(value, label)

    yfp0 = reference(args.blank, args.blank_tag, "blank / YFP0")
    ystd = reference(args.standard, args.standard_tag, "standard / YFP_RPU")

    analyse_dynamic(name, args.fcs_dir, args.out, args.mode, yfp0, ystd,
                    args.window, args.min_peak,
                    args.x_pattern, args.rep_pattern,
                    args.include, args.exclude, args.x_label, args.y_scale,
                    args.stack_width if args.stack_width != STACK_WIDTH else 5.0,
                    args.figures, x_scale=args.x_scale, color=args.color,
                    zero_at=args.zero_at, style=args.style)
    print(f"\noutput folder : {args.out}")
    print(f"report        : {os.path.join(args.out, 'report.txt')}")


def main():
    ap = argparse.ArgumentParser(
        description="Validate a genetic circuit against its Verilog truth table "
                    "and convert flow cytometry data to RPU.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=EPILOG)
    ap.add_argument("-d", "--fcs-dir", metavar="DIR",
                    help="folder with the .fcs files of one circuit")
    ap.add_argument("-v", "--verilog", metavar="FILE",
                    help="Verilog file defining the expected truth table")
    ap.add_argument("-b", "--blank", metavar="VALUE",
                    help="promoterless control -> YFP0: a number, an .fcs file, a "
                         "folder, or (band) one value per x as "
                         "'0=716.9,1=668,...'")
    ap.add_argument("-s", "--standard", metavar="VALUE",
                    help="RPU standard strain -> YFP_RPU: same forms as --blank")
    ap.add_argument("-o", "--out", metavar="DIR", default=os.path.join(HERE, "results"),
                    help="output folder (default: ./results)")
    ap.add_argument("-n", "--name", metavar="NAME",
                    help="circuit name used in titles and tables "
                         "(default: the .fcs folder name)")
    ap.add_argument("-t", "--timepoint", metavar="5h",
                    help="use the replicates of this time point only")
    ap.add_argument("-i", "--inducers", nargs="+", metavar="NAME",
                    help="inducer names, one per circuit input, in the order the "
                         "+/- symbols appear in a condition label "
                         "(e.g. -i Ara aTc IPTG). Default: the inducers of this study")
    ap.add_argument("--stack-labels", choices=["in", "left"], default="in",
                    help="condition labels inside each histogram (default) or "
                         "rotated outside on the left")
    ap.add_argument("--stack-width", type=float, default=STACK_WIDTH, metavar="INCH",
                    help=f"width of the stacked-histogram figure (default {STACK_WIDTH})")
    ap.add_argument("--figures", choices=["all", "stack"], default="all",
                    help="'stack' draws only the stacked histograms")
    # ── dynamic circuits: the band detector ─────────────────────────────────
    ap.add_argument("--mode", choices=["logic", "band"], default="logic",
                    help="'logic' (default) checks a Verilog truth table; "
                         "'band' sweeps the inducer concentration and looks for "
                         "a peak instead")
    ap.add_argument("--window", nargs=2, type=float, metavar=("LO", "HI"),
                    help="band: judge only this range of the sweep "
                         "(default 0 8 ng/mL)")
    ap.add_argument("--min-peak", type=float, metavar="X",
                    help="band: the highest output inside the band must reach this "
                         "to count as working (default 0.25 RPU); the score, "
                         "peak / y_edge, does not decide the verdict")
    ap.add_argument("--blank-tag", metavar="TEXT",
                    help="band: the blank is measured at every x; use the "
                         ".fcs files of --fcs-dir whose name contains TEXT "
                         "(e.g. --blank-tag 1201)")
    ap.add_argument("--standard-tag", metavar="TEXT",
                    help="band: same for the RPU standard (e.g. 1717)")
    ap.add_argument("--include", nargs="+", metavar="TEXT",
                    help="band: use only .fcs files whose name contains all "
                         "of these (e.g. --include \"Topology 1\")")
    ap.add_argument("--exclude", nargs="+", metavar="TEXT",
                    help="band: skip .fcs files whose name contains any of "
                         "these (e.g. --exclude control)")
    ap.add_argument("--x-pattern", metavar="REGEX",
                    help="band: regex reading the x value of a file name in "
                         "group 1 (default: 'aTc <number>')")
    ap.add_argument("--rep-pattern", metavar="REGEX",
                    help="band: regex reading the replicate in group 1")
    ap.add_argument("--x-label", metavar="TEXT",
                    help="band: x axis title (default 'aTc (ng/mL)')")
    ap.add_argument("--y-scale", choices=["linear", "log"], default="linear",
                    help="band: y axis of the response figure (default linear)")
    ap.add_argument("--zero-at", type=float, metavar="X",
                    help="band, only with --x-scale log: x = 0 is drawn at this "
                         "position of the log x axis and its tick is labelled '0' "
                         "(default: leave the point out of the figure)")
    ap.add_argument("--style", choices=["classic", "dot"], default="classic",
                    help="band response figure: 'classic' (compact) or 'dot' "
                         "(12 x 5 in, black error bars, every replicate as a white dot)")
    ap.add_argument("--color", metavar="HEX",
                    help="band: figure colour (default: dark green)")
    ap.add_argument("--x-scale", choices=["category", "linear", "log"],
                    help="band: x axis of the response figure "
                         "(default: even spacing of the measured concentrations)")
    ap.add_argument("--batch", action="store_true",
                    help="run the circuits registered in this script (this study)")
    ap.add_argument("--only", nargs="*", metavar="NAME",
                    help="batch mode: restrict to these circuit names")
    ap.add_argument("--write-verilog", nargs="*", metavar="HEX",
                    help="write ./verilog/<hex>.v for these truth tables and exit "
                         "(no argument: every logic used in this study)")
    args = ap.parse_args()

    if args.write_verilog is not None:
        out_dir = os.path.join(HERE, "verilog")
        for hex_str in (args.write_verilog or sorted(KNOWN_LOGIC)):
            path = write_verilog(hex_str, out_dir)
            info = parse_verilog(path)
            print(f"  -> {path}  ({info['n_inputs']}-input, {info['hex']}, "
                  f"ON={sum(info['expected'])}/{len(info['expected'])})")
        return

    if args.batch:
        run_batch(args)
        return

    if args.mode != "logic":
        run_dynamic(args, ap)
        return

    if not args.fcs_dir or not args.verilog:
        ap.error("--fcs-dir and --verilog are required (or use --batch). "
                 "Run with -h to see the full help.")
    if bool(args.blank) != bool(args.standard):
        ap.error("--blank and --standard must be given together to convert to RPU")

    name = args.name or os.path.basename(os.path.normpath(args.fcs_dir))
    yfp0 = reference_median(args.blank, "blank / YFP0")
    ystd = reference_median(args.standard, "standard / YFP_RPU")
    if yfp0 is not None and ystd is not None and ystd <= yfp0:
        raise SystemExit(f"the standard ({ystd:,.1f}) must be brighter than "
                         f"the blank ({yfp0:,.1f})")

    analyse(name, args.fcs_dir, args.verilog, args.out, yfp0, ystd, args.timepoint,
            "", args.stack_width, args.stack_labels, args.figures,
            inducers=args.inducers)
    print(f"\noutput folder : {args.out}")
    print(f"report        : {os.path.join(args.out, 'report.txt')}")


if __name__ == "__main__":
    main()
