import sys
import json
import pickle
import argparse
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from dgd.utils.utils5 import (
    propagate_signals_through_graph,
    calculate_toxicity_score_bandpass,
    generate_and_filter_permutations_v2,
    save_valid_permutations,
    load_valid_permutations,
)

OUTPUT_SCALE_C = 0.4  

AMPLITUDE_SCALE = 0.222 

REFERENCE_ATC_BANDS = [
    ("A", 0.0170, 0.2537),
    ("B", 0.1162, 0.2319),
    ("C", 0.2387, 5.8829),
]

THRESHOLD_PRESETS = {
    "loose":     {"peak_min": 0.5, "growth_min": 0.5},
    "reference": {"peak_min": 0.25, "growth_min": 0.75},
    "strict":    {"peak_min": 2.0, "growth_min": 0.85},
}

def _thirds_bands(full_low, full_high):
    edges = np.logspace(np.log10(full_low), np.log10(full_high), 4)
    labels = ["low", "mid", "high"]
    return [(labels[i], float(edges[i]), float(edges[i + 1])) for i in range(3)]

def _resolve_bands(preset, full_low, full_high):
    if preset == "reference_aTc":
        return list(REFERENCE_ATC_BANDS)
    if preset == "thirds":
        return _thirds_bands(full_low, full_high)
    raise ValueError(f"Unknown band preset {preset!r}")


def _assign_parts(G_template, permutation, df):
    G = G_template.copy()
    nodes = sorted([n for n in G.nodes()
                    if G.nodes[n].get("type") not in ("input", "output")])
    for node, pidx in zip(nodes, permutation):
        row = df.iloc[pidx]
        for col in df.columns:
            G.nodes[node][col] = row[col]
    return G


def _parse_bands(band_strs):
    bands = []
    for s in band_strs:
        label, low, high = s.split(":")
        bands.append((label, float(low), float(high)))
    return bands


def _part_names(perm, df):
    return "|".join(f"{df.iloc[p]['Repressor']}_{df.iloc[p]['RBS']}" for p in perm)


def evaluate_design(G, perm, df, inp, out, full_low, full_high,
                     gate_toxicity_df, bands, peak_min, growth_min,
                     composition, n_sweep, input_scale=1.0,
                     output_scale=AMPLITUDE_SCALE):

    G_test = _assign_parts(G, perm, df)

    growth, _ = calculate_toxicity_score_bandpass(
        G_test, inp, full_low, full_high, gate_toxicity_df, n_sweep=n_sweep,
        composition=composition)

    band_scores = {}
    for label, blow, bhigh in bands:
        x_vals_band = np.logspace(np.log10(blow), np.log10(bhigh), n_sweep)
        out_vals = [float(propagate_signals_through_graph(
                        G_test, {inp: x * input_scale}, composition=composition,
                        output_scale=output_scale).get(out, 0.0))
                    for x in x_vals_band]
        peak = max(out_vals)
        edge_lo = out_vals[0]
        edge_hi = out_vals[-1]
        score = peak / max(edge_lo, edge_hi, 1e-12)
        passes = (peak >= peak_min) and (growth >= growth_min)
        band_scores[label] = {"score": score, "peak": peak, "edge_lo": edge_lo,
                               "edge_hi": edge_hi, "passes": passes}

    return {"perm": perm, "growth": growth, "bands": band_scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topology_pkl", type=str, default=None,
                        help="Path to optimal_topology.pkl (list containing one DiGraph). "
                             "Required unless --list_presets is used standalone.")
    parser.add_argument("--parts_path", type=str, default=None,
                        help="Path to JR response data JSON. Required unless "
                             "--list_presets is used standalone.")
    parser.add_argument("--growth_path", type=str,
                        default="dgd/data/growth_data_3_inputs_DeepCirc_JRs.json",
                        help="Path to gate growth/toxicity JSON")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Required unless --list_presets is used standalone.")
    parser.add_argument("--circuit_name", type=str, default=None,
                        help="Required unless --list_presets is used standalone.")
    parser.add_argument("--composition", type=str, default="sum_after_hill",
                        choices=["sum_before_hill", "sum_after_hill"])
    parser.add_argument("--input_scale", type=float, default=1.0,
                        help="Multiplies the swept input concentration before every "
                             "band's peak/score evaluation (default 1.0, no change). "
                             "Equivalent to rescaling every input-binding part's Ka by "
                             "1/input_scale, without touching the parts JSON. Growth is "
                             "still computed unscaled. Use this to match a topology that "
                             "was discovered under RL training with --input_scale.")
    parser.add_argument("--input_name", type=str, default=None,
                        help="Override the topology's input node to this named small "
                             "molecule (e.g. Ara, aTc, IPTG). Requires --inputs_path.")
    parser.add_argument("--inputs_path", type=str, default=None,
                        help="JSON with input name/low/high defs (full physiological "
                             "range used for the peak-location sweep).")
    parser.add_argument("--bands", type=str, nargs="+", default=None,
                        help="Named bands as label:low:high (peak-location windows, "
                             "not sweep-restriction ranges). Overrides --band_preset "
                             "when given.")
    parser.add_argument("--band_preset", type=str, default="thirds",
                        choices=["thirds", "reference_aTc"],
                        help="Named band-location preset used when --bands is not "
                             "given (default 'thirds'). See --list_presets.")
    parser.add_argument("--peak_min", type=float, default=None,
                        help="Minimum unscaled peak height to pass. Overrides "
                             "--threshold_preset when given.")
    parser.add_argument("--growth_min", type=float, default=None,
                        help="Minimum min-over-assigned-parts growth fraction to pass. "
                             "Overrides --threshold_preset when given.")
    parser.add_argument("--threshold_preset", type=str, default="reference",
                        choices=sorted(THRESHOLD_PRESETS),
                        help="Named (peak_min, growth_min) preset used when "
                             "--peak_min/--growth_min are not given (default "
                             "'reference'). See --list_presets.")
    parser.add_argument("--output_scale", type=float, default=AMPLITUDE_SCALE,
                        help=f"Passed straight into propagate_signals_through_graph's own "
                             f"output_scale (default {AMPLITUDE_SCALE}, rank #1's fitted "
                             f"experimental-RPU calibration -- see AMPLITUDE_SCALE at top "
                             f"of this file), replacing its internal default of 0.4, so "
                             f"peak/edge_lo/edge_hi come out of the simulator already "
                             f"calibrated. Does NOT change score/ranking (a ratio, "
                             f"invariant to any positive output_scale) -- only shifts what "
                             f"peak_min means in absolute terms. Pass 0.4 to recover the "
                             f"historical (uncalibrated) peak units.")
    parser.add_argument("--list_presets", action="store_true",
                        help="Print available band/threshold presets and exit. If "
                             "combined with --topology_pkl/--inputs_path/--input_name, "
                             "also resolves 'thirds' against that input's actual range.")
    parser.add_argument("--n_sweep", type=int, default=200,
                        help="Sweep resolution for peak-location detection over the "
                             "full input range (default 200).")
    parser.add_argument("--top_n", type=int, default=20,
                        help="How many top designs to save per band.")
    parser.add_argument("--compute_valid_permutations", action="store_true")
    parser.add_argument("--include_failing", action="store_true",
                        help="Also rank/save designs that fail peak_min/growth_min "
                             "(marked separately), instead of only passing designs.")
    args = parser.parse_args()

    if args.input_name is not None and args.inputs_path is None:
        parser.error("--input_name requires --inputs_path")

    threshold_defaults = THRESHOLD_PRESETS[args.threshold_preset]
    peak_min = args.peak_min if args.peak_min is not None else threshold_defaults["peak_min"]
    growth_min = args.growth_min if args.growth_min is not None else threshold_defaults["growth_min"]

    G = inp = out = full_low = full_high = None
    if args.topology_pkl is not None:
        with open(args.topology_pkl, "rb") as f:
            topo = pickle.load(f)
        G = topo[0] if isinstance(topo, list) else topo

        input_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "input"]
        output_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "output"]
        if len(input_nodes) != 1 or len(output_nodes) != 1:
            raise ValueError(f"Expected exactly 1 input and 1 output node, "
                              f"found {len(input_nodes)} input(s), {len(output_nodes)} output(s).")
        inp, out = input_nodes[0], output_nodes[0]

        if args.input_name is not None:
            with open(args.inputs_path) as f:
                inputs_cfg = json.load(f)
            name_to_range = {
                name: (float(inputs_cfg["inputs"][k]["low"]), float(inputs_cfg["inputs"][k]["high"]))
                for k, name in inputs_cfg["names"].items()
            }
            if args.input_name not in name_to_range:
                raise ValueError(f"--input_name {args.input_name!r} not found "
                                  f"(available: {sorted(name_to_range)})")
            low, high = name_to_range[args.input_name]
            G.nodes[inp]["name"] = args.input_name
            G.nodes[inp]["low"] = low
            G.nodes[inp]["high"] = high
            print(f"Input node {inp} overridden -> name={args.input_name} low={low} high={high}")

        full_low = float(G.nodes[inp].get("low", 0.01))
        full_high = float(G.nodes[inp].get("high", 10.0))

    if args.list_presets:
        print("Threshold presets (--threshold_preset):")
        for name, vals in THRESHOLD_PRESETS.items():
            print(f"  {name:10s} peak_min={vals['peak_min']}  growth_min={vals['growth_min']}")
        print("\nBand presets (--band_preset):")
        print(f"  reference_aTc  {REFERENCE_ATC_BANDS}")
        if full_low is not None:
            print(f"  thirds         {_thirds_bands(full_low, full_high)}  "
                  f"(resolved for sweep range [{full_low}, {full_high}])")
        else:
            print("  thirds         (pass --topology_pkl [+ --input_name/--inputs_path] "
                  "to resolve against an actual sweep range)")
        return

    for name, val in [("--topology_pkl", args.topology_pkl), ("--parts_path", args.parts_path),
                       ("--output_dir", args.output_dir), ("--circuit_name", args.circuit_name)]:
        if val is None:
            parser.error(f"{name} is required (unless using --list_presets standalone)")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Full sweep range: [{full_low}, {full_high}]")
    print(f"Output scale: {args.output_scale}  (peak_min={peak_min} is in these "
          f"calibrated units)")

    bands = _parse_bands(args.bands) if args.bands is not None else _resolve_bands(
        args.band_preset, full_low, full_high)
    print("Bands:", bands)

    with open(args.parts_path) as f:
        repressor_data = json.load(f)
    df = pd.DataFrame(repressor_data).reset_index(drop=True)
    num_classes = len(df)

    protein_groups = []
    for repressor_name in df["Repressor"].unique():
        matching_rows = df[df["Repressor"] == repressor_name].index.tolist()
        if len(matching_rows) > 1:
            protein_groups.append(set(matching_rows))

    with open(args.growth_path) as f:
        growth_data = json.load(f)
    gate_toxicity_df = pd.DataFrame(growth_data)
    known_gate_names = set(gate_toxicity_df["gate_name"])
    for _, row in df.iterrows():
        name = f"{row['RBS']}_{row['Repressor']}"
        if name not in known_gate_names:
            print(f"WARNING: no growth data for {name}, "
                  f"log_interpolate_growth will default it to growth=1.0")

    gate_count = len([n for n in G.nodes() if G.nodes[n].get("type") not in ("input", "output")])
    parts_stem = Path(args.parts_path).stem
    perm_path = output_dir / f"valid_permutations_{gate_count}_gates_{parts_stem}.h5"
    if args.compute_valid_permutations or not perm_path.is_file():
        print("Computing valid gate permutations...")
        valid_permutations = generate_and_filter_permutations_v2(
            list(range(num_classes)), gate_count, protein_groups, max_per_group=1
        )
        save_valid_permutations(valid_permutations, perm_path)
    else:
        print(f"Loading valid permutations from {perm_path}")
        valid_permutations = load_valid_permutations(perm_path)
    print(f"Total valid permutations: {len(valid_permutations)}")

    all_results = []
    for i, perm in enumerate(valid_permutations):
        r = evaluate_design(G, tuple(perm), df, inp, out, full_low, full_high,
                             gate_toxicity_df, bands, peak_min, growth_min,
                             args.composition, args.n_sweep, input_scale=args.input_scale,
                             output_scale=args.output_scale)
        all_results.append(r)
        if i % 300 == 0:
            print(f"progress {i}/{len(valid_permutations)}")

    def part_names(perm):
        return _part_names(perm, df)

    for label, blow, bhigh in bands:
        band_designs = list(all_results)
        if not args.include_failing:
            band_designs = [r for r in band_designs if r["bands"][label]["passes"]]
        band_designs.sort(key=lambda r: -r["bands"][label]["score"])

        csv_path = output_dir / f"{args.circuit_name}_band_{label}_designs.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["rank", "permutation", "parts", "score", "peak", "growth", "passes"])
            for rank, r in enumerate(band_designs[:args.top_n], 1):
                writer.writerow([rank, list(r["perm"]), part_names(r["perm"]),
                                 f"{r['bands'][label]['score']:.4f}",
                                 f"{r['bands'][label]['peak']:.4f}",
                                 f"{r['growth']:.4f}", r["bands"][label]["passes"]])
        n_pass = sum(1 for r in all_results if r["bands"][label]["passes"])
        print(f"\nBand {label} [{blow}, {bhigh}]: {n_pass}/{len(all_results)} pass "
              f"(peak>={peak_min}, growth>={growth_min})")
        print(f"  Saved top {min(args.top_n, len(band_designs))} -> {csv_path}")
        for rank, r in enumerate(band_designs[:5], 1):
            print(f"    {rank}. {part_names(r['perm'])}  "
                  f"score={r['bands'][label]['score']:.4f}  "
                  f"peak={r['bands'][label]['peak']:.4f}  growth={r['growth']:.4f}")

    with open(output_dir / f"{args.circuit_name}_band_detector_all_results.pkl", "wb") as f:
        pickle.dump({"bands": bands, "results": all_results,
                     "peak_min": peak_min, "growth_min": growth_min,
                     "composition": args.composition,
                     "output_scale": args.output_scale}, f)
    print(f"\nFull results saved -> "
          f"{output_dir / f'{args.circuit_name}_band_detector_all_results.pkl'}")


if __name__ == "__main__":
    main()
