#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_all.py
==========
Runs genetic_circuit_validation.py over every .fcs data set of this project and
collects the result in one folder (./all_circuits by default).

    python run_all.py                  # everything
    python run_all.py --only band      # one group: logic | band
    python run_all.py --list           # print the runs without running them

Groups
  logic  26 combinational circuits - DeepCirc 1-11 and the ABC/Yosys/Cello
         comparison through --batch, then DeepCirc 12-15 and 0xE3 Cello from
         the manuscript folder (RPU references from Source data.xlsx).
  band   3 band detectors.  Topology 1 has its blank / standard in
         '260928 4-node band detector topology1, 2, 3.xlsx'; the two mid-range
         sweeps have none, so they are analysed in raw fluorescence (AU) and
         their verdict is not meaningful (report.txt says so).

Everything is written as <group>/<name>/, with the same files as a single run
(response figure, stacked histograms, per_sample.csv, per_x.csv /
per_condition.csv, report.txt).  summary.csv at the top collects every verdict.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "genetic_circuit_validation.py")
GROWTH = os.path.join(HERE, "..", "Cirucit growth")
MANU = os.path.join(GROWTH, "Manuscript Flow cytometry raw data")

# ── RPU references ──────────────────────────────────────────────────────────
# Extra combinational circuits: mean of the pAN1201 / pAN1717 blocks of the
# matching sheet of 'ABC, Yosys, Cello/Source data.xlsx' (same values the
# --batch run reads for DeepCirc 1-11).
LOGIC_EXTRA = [
    # name,            .fcs folder,                hex,     YFP0,    YFP_RPU
    ("DeepCirc 12",  "DeepCirc 12 (6Fm_DT1)",   "0x6F",  453.8625, 25204.4375),
    ("DeepCirc 13",  "DeepCirc 13 (6Fm_DT2)",   "0x6F",  535.0000, 25429.5375),
    ("DeepCirc 14",  "DeepCirc 14 (6Fm_DT3)",   "0x6F",  558.1625, 23666.1750),
    ("DeepCirc 15",  "DeepCirc 15 (2Bm_DT4)",   "0x2B",  511.2125, 28115.6875),
    ("0xE3 Cello",   "0xE3_Cello",              "0xE3",  525.7875, 26171.2500),
]

# Band detector Topology 1: '260928 4-node band detector topology1, 2, 3.xlsx'
BAND_T1_BLANK, BAND_T1_STD = 541.533333333333, 29597.7333333333


def safe(name):
    return re.sub(r"[^\w]+", "_", name).strip("_")


def build_runs(out_root):
    """[(group, name, argv), ...] - argv without the interpreter and script."""
    runs = []

    # ── logic ───────────────────────────────────────────────────────────────
    logic_dir = os.path.join(out_root, "logic")
    runs.append(("logic", "--batch (DeepCirc 1-11 + ABC/Yosys/Cello)",
                 ["--batch", "-o", logic_dir]))
    for name, folder, hexfn, y0, ystd in LOGIC_EXTRA:
        runs.append(("logic", name, [
            "-d", os.path.join(MANU, folder),
            "-v", os.path.join(HERE, "verilog", f"{hexfn}.v"),
            "-b", f"{y0}", "-s", f"{ystd}",
            "-n", name, "-o", os.path.join(logic_dir, safe(name))]))

    # ── band detectors ──────────────────────────────────────────────────────
    band_dir = os.path.join(out_root, "band")
    runs.append(("band", "Band detector Topology 1", [
        "--mode", "band",
        "-d", os.path.join(GROWTH, "4-node band detector Topology 1 FACS raw data"),
        "-b", f"{BAND_T1_BLANK}", "-s", f"{BAND_T1_STD}",
        "--window", "0", "8", "--style", "dot",
        "-n", "Band detector Topology 1",
        "-o", os.path.join(band_dir, "Band_detector_Topology_1")]))
    for rank in (1, 2):
        name = f"Band detector Mid range rank {rank}"
        runs.append(("band", name + "  [AU]", [
            "--mode", "band",
            "-d", os.path.join(MANU, "Band detector, Pulse generator",
                               f"3-node Band detector Mid range rank {rank}"),
            # one file of rank 2 is named '3-Mid Top2 0.2.fcs' (no 'aTc'), so the
            # concentration is read as the number at the end of the name instead
            "--x-pattern", r"([0-9.]+)$",
            "--window", "0", "8", "--style", "dot",
            "-n", name, "-o", os.path.join(band_dir, safe(name))]))
    return runs


# ── collecting the verdicts ─────────────────────────────────────────────────
VERDICT = re.compile(r"->\s*(WORKS|FAILS)")
SCORE = re.compile(r"score\s*=\s*(-?[0-9.]+)")
PEAK = re.compile(r"peak\s*=\s*([0-9.,]+)\s*(RPU|AU)\s*at\s*([0-9.]+)")


def read_report(path):
    """(verdict, score, unit, peak, x_peak, note) from a report.txt."""
    if not os.path.exists(path):
        return ("no report", "", "", "", "", "")
    txt = open(path).read()
    v = VERDICT.search(txt)
    s = SCORE.findall(txt)
    p = PEAK.search(txt)
    unit = p.group(2) if p else ("RPU" if "YFP_RPU" in txt else "AU")
    verdict, note = (v.group(1) if v else "?"), ""
    if unit == "AU":
        note = "no RPU reference: raw fluorescence"
        if "mode          : band" in txt:   # the 0.25 threshold is defined in RPU
            verdict, note = "n/a", "no RPU reference - band threshold cannot be applied"
    return (verdict, s[-1] if s else "", unit,
            p.group(1).replace(",", "") if p else "", p.group(3) if p else "", note)


def collect(out_root):
    """Walk the output tree and write summary.csv."""
    rows = []
    for group in ("logic", "band"):
        root = os.path.join(out_root, group)
        for dirpath, _, files in sorted(os.walk(root)):
            if "report.txt" not in files:
                continue
            name = os.path.relpath(dirpath, root).replace(os.sep, " / ")
            rows.append((group, name) + read_report(os.path.join(dirpath, "report.txt")))
    path = os.path.join(out_root, "summary.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "circuit", "verdict", "score", "unit", "peak",
                    "x_peak", "note"])
        w.writerows(rows)
    return path, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default=os.path.join(HERE, "all_circuits"),
                    help="output folder (default: ./all_circuits)")
    ap.add_argument("--only", nargs="+", choices=["logic", "band"],
                    help="run only these groups")
    ap.add_argument("--list", action="store_true", help="print the runs and exit")
    args = ap.parse_args()

    out_root = os.path.abspath(args.out)
    runs = [r for r in build_runs(out_root) if not args.only or r[0] in args.only]

    if args.list:
        for group, name, argv in runs:
            print(f"[{group}] {name}\n    {' '.join(argv)}\n")
        return
    os.makedirs(out_root, exist_ok=True)
    log_path = os.path.join(out_root, "run_all.log")
    failed = []
    with open(log_path, "w") as log:
        for i, (group, name, argv) in enumerate(runs, 1):
            head = f"[{i}/{len(runs)}] ({group}) {name}"
            print(head, flush=True)
            log.write("\n" + "=" * 78 + f"\n{head}\n"
                      + "  " + " ".join(argv) + "\n" + "=" * 78 + "\n")
            log.flush()
            t0 = time.time()
            p = subprocess.run([sys.executable, SCRIPT] + argv, cwd=HERE,
                               capture_output=True, text=True)
            log.write(p.stdout + p.stderr)
            log.flush()
            tag = "ok" if p.returncode == 0 else f"FAILED (exit {p.returncode})"
            print(f"      {tag}, {time.time() - t0:.0f}s", flush=True)
            if p.returncode:
                failed.append(name)
                print(p.stderr.strip()[-500:], flush=True)

    path, rows = collect(out_root)
    print(f"\n{len(rows)} result folder(s)")
    print(f"summary : {path}")
    print(f"log     : {log_path}")
    if failed:
        print("\nfailed runs:")
        for f in failed:
            print(f"  {f}")


if __name__ == "__main__":
    main()
