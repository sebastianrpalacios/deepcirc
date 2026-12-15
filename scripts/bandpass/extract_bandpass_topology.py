from __future__ import annotations

import argparse
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dgd.environments.drl3env_bandpass_gen import (
    _simulate_bandpass_graph,
    _graph_fulfills_bandpass_criteria,
)


def _find_registry(path: Path) -> Path:
    if path.is_file():
        return path
    final = path / "final_registry.pkl"
    if final.exists():
        return final
    snapshots = sorted(
        path.glob("registry_*.pkl"),
        key=lambda p: int(re.sub(r"[^0-9]", "", p.stem) or "0"),
    )
    if not snapshots:
        raise FileNotFoundError(f"No registry pkl found under {path}")
    return snapshots[-1]


def _load_ranked_entries(registry_path: Path) -> list[tuple[float, nx.DiGraph]]:
    with open(registry_path, "rb") as f:
        registry = pickle.load(f)
    entries = [(score, g) for bucket in registry.values() for g, score in bucket]
    entries.sort(key=lambda x: -x[0])
    return entries


def _essential_inputs(g: nx.DiGraph, output_node) -> list:
    ancestors = nx.ancestors(g, output_node)
    return [n for n, d in g.nodes(data=True) if d.get("type") == "input" and n in ancestors]


@dataclass
class CircuitStats:
    orig_rank: int
    score: float
    g: nx.DiGraph
    single_input: bool
    input_names: list
    orig_gates: int
    pruned_gates: int | None = None
    n_edges: int | None = None
    all_wired: bool | None = None

    def describe(self) -> str:
        names = ",".join(self.input_names) or "-"
        if not self.single_input:
            return f"gates={self.orig_gates}  essential_input={names}  [multi-input, not directly extractable]"
        return (f"gates={self.pruned_gates}  edges={self.n_edges}  "
                f"all_wired={self.all_wired}  essential_input={names}")


def _circuit_stats(orig_rank: int, score: float, g: nx.DiGraph) -> CircuitStats:
    output_nodes = [n for n, d in g.nodes(data=True) if d.get("type") == "output"]
    if len(output_nodes) != 1:
        return CircuitStats(orig_rank, score, g, single_input=False, input_names=[],
                             orig_gates=len([n for n, d in g.nodes(data=True)
                                             if d.get("type") not in ("input", "output")]))
    out = output_nodes[0]
    essential = _essential_inputs(g, out)
    orig_gates = len([n for n, d in g.nodes(data=True) if d.get("type") not in ("input", "output")])
    names = [g.nodes[n].get("name", str(n)) for n in essential]
    if len(essential) != 1:
        return CircuitStats(orig_rank, score, g, single_input=False, input_names=names,
                             orig_gates=orig_gates)

    inp = essential[0]
    keep = {inp, out} | (nx.descendants(g, inp) & nx.ancestors(g, out))
    pruned = g.subgraph(keep)
    pruned_gates = len(keep) - 2
    return CircuitStats(orig_rank, score, g, single_input=True, input_names=names,
                         orig_gates=orig_gates, pruned_gates=pruned_gates,
                         n_edges=pruned.number_of_edges(),
                         all_wired=(pruned_gates == orig_gates))


def _passes_filters(stats: CircuitStats, args) -> bool:
    if not stats.single_input:
        return False
    if args.input_name is not None and args.input_name not in stats.input_names:
        return False
    if args.min_gates is not None and stats.pruned_gates < args.min_gates:
        return False
    if args.max_gates is not None and stats.pruned_gates > args.max_gates:
        return False
    if args.min_edges is not None and stats.n_edges < args.min_edges:
        return False
    if args.max_edges is not None and stats.n_edges > args.max_edges:
        return False
    if args.all_wired and not stats.all_wired:
        return False
    return True


def _any_filter_given(args) -> bool:
    return any(v is not None for v in (args.input_name, args.min_gates, args.max_gates,
                                        args.min_edges, args.max_edges)) \
        or args.all_wired or args.sort_by == "edges"


def extract_topology(g: nx.DiGraph) -> nx.DiGraph:
    output_nodes = [n for n, d in g.nodes(data=True) if d.get("type") == "output"]
    if len(output_nodes) != 1:
        raise ValueError(f"Expected exactly 1 output node, found {len(output_nodes)}.")
    out = output_nodes[0]

    essential = _essential_inputs(g, out)
    if len(essential) != 1:
        names = [g.nodes[n].get("name", str(n)) for n in essential]
        raise ValueError(
            f"Circuit's output depends on {len(essential)} input(s) ({names or 'none'}), "
            f"but bandpass_nngpa.py requires exactly 1. Pick a different --rank/filters."
        )
    inp = essential[0]

    keep = {inp, out} | (nx.descendants(g, inp) & nx.ancestors(g, out))
    pruned = g.subgraph(keep).copy()

    for n, d in pruned.nodes(data=True):
        if d.get("type") not in ("input", "output"):
            role = d.get("role", "repressor")
            pruned.nodes[n].clear()
            pruned.nodes[n].update(type="internal", role=role)

    gate_nodes = sorted(n for n in pruned.nodes() if n not in (inp, out))
    mapping = {inp: 0, out: 1, **{n: 2 + i for i, n in enumerate(gate_nodes)}}
    return nx.relabel_nodes(pruned, mapping)


def find_redundant_edge_variants(g: nx.DiGraph, *, threshold: float, n_sweep_points: int,
                                  composition: str, input_scale: float,
                                  output_scale: float) -> list[tuple[nx.DiGraph, float]]:
    """
    Starting from the registered (fully part-assigned) circuit `g`, find every
    edge-removed variant that still fulfills the band-pass registry criteria
    (score > threshold, same check `train_bandpass_edges.py` itself uses to
    decide whether a circuit belongs in the registry -- see
    `_simulate_bandpass_graph` / `_graph_fulfills_bandpass_criteria` in
    dgd/environments/drl3env_bandpass_gen.py).

    Iterative/breadth-first: try removing each edge from `g`; any removal
    that keeps the circuit above threshold is kept as a new candidate, and
    the same process is repeated on *that* candidate too, continuing until no
    further single-edge removal (from any candidate found so far) still
    clears the threshold. Candidates are deduplicated by their exact edge
    set -- node identities never change here (only `extract_topology()`,
    applied afterward, relabels/prunes), so this is exact, not an
    isomorphism check.

    Returns a list of (graph, score) pairs, starting with `(g, <g's own
    freshly re-simulated score>)` followed by every valid edge-removed
    variant found, in discovery order (fewest edges removed first).
    """
    def _score(graph: nx.DiGraph) -> float:
        return _simulate_bandpass_graph(
            graph, n_sweep_points, composition,
            input_scale=input_scale, output_scale=output_scale,
        )

    base_score = _score(g)
    results = [(g, base_score)]
    seen_edge_sets = {frozenset(g.edges())}
    frontier = [g]

    while frontier:
        next_frontier = []
        for cur in frontier:
            for u, v in list(cur.edges()):
                cand = cur.copy()
                cand.remove_edge(u, v)
                edge_key = frozenset(cand.edges())
                if edge_key in seen_edge_sets:
                    continue
                seen_edge_sets.add(edge_key)
                score = _score(cand)
                if _graph_fulfills_bandpass_criteria(cand, score, threshold):
                    results.append((cand, score))
                    next_frontier.append(cand)
        frontier = next_frontier

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Extract a ranked (and optionally filtered) circuit from a "
                     "band-pass RL registry as a single-input topology pickle "
                     "for bandpass_nngpa.py"
    )
    parser.add_argument("--registry", required=True, type=str,
                         help="Path to final_registry.pkl, or a run directory "
                              "(auto-detects final_registry.pkl, falls back to the "
                              "latest registry_*.pkl snapshot).")
    parser.add_argument("--top_n", type=int, default=15,
                         help="Rows to print when listing (default 15).")
    parser.add_argument("--rank", type=int, default=None,
                         help="1-indexed rank of the circuit to extract, by score "
                              "descending -- within the filtered list if any filters "
                              "are given, otherwise within the full registry. Omit to "
                              "just list the top circuits.")
    parser.add_argument("--output", type=str, default=None,
                         help="Output path for the extracted topology pickle. "
                              "Required when --rank is given.")
    parser.add_argument("--input_name", type=str, default=None,
                         help="Keep only circuits whose single essential input has "
                              "this name (e.g. aTc). Implies single-input circuits only.")
    parser.add_argument("--n_gates", type=int, default=None,
                         help="Exact gate count in the pruned (post-extraction) topology "
                              "(i.e. total nodes minus the fixed input/output = n_gates + 2). "
                              "Shorthand for --min_gates N --max_gates N; cannot be combined "
                              "with either.")
    parser.add_argument("--min_gates", type=int, default=None,
                         help="Minimum gate count in the pruned (post-extraction) topology.")
    parser.add_argument("--max_gates", type=int, default=None,
                         help="Maximum gate count in the pruned (post-extraction) topology.")
    parser.add_argument("--min_edges", type=int, default=None,
                         help="Minimum edge count in the pruned (post-extraction) topology.")
    parser.add_argument("--max_edges", type=int, default=None,
                         help="Maximum edge count in the pruned (post-extraction) topology.")
    parser.add_argument("--all_wired", action="store_true",
                         help="Keep only circuits where every originally registered gate "
                              "survives pruning (i.e. every gate already has a path from "
                              "the essential input to the output -- no dead-end gates).")
    parser.add_argument("--sort_by", choices=["score", "edges"], default="score",
                         help="Order to rank candidates in before --rank is applied. "
                              "'score' (default): highest score first. 'edges': fewest "
                              "edges first (ties broken by score) -- use this to find the "
                              "sparsest topology matching your other filters, e.g. "
                              "--n_gates 3 --sort_by edges --rank 1 for the simplest "
                              "fully-connected 3-gate circuit. Implies single-input circuits "
                              "only, like the other filters.")
    parser.add_argument("--find_redundant_edges", action="store_true",
                         help="Disabled by default. When set (and --rank is given), in "
                              "addition to the normal extracted topology, also search for "
                              "edges that can be removed from the registered circuit while "
                              "it still fulfills the band-pass registry criteria (score > "
                              "--bandpass_score_threshold, the same check "
                              "train_bandpass_edges.py itself uses). Repeats on every "
                              "edge-removed variant found, until no further removal keeps "
                              "the circuit passing. Every variant found is saved alongside "
                              "the normal output -- this never changes or removes the normal "
                              "(unreduced) extracted topology.")
    parser.add_argument("--bandpass_score_threshold", type=float, default=0.3,
                         help="Score threshold for --find_redundant_edges (default 0.3, "
                              "matching train_bandpass_edges.py's own default).")
    parser.add_argument("--composition", choices=["sum_before_hill", "sum_after_hill"],
                         default="sum_before_hill",
                         help="Composition rule for --find_redundant_edges's re-simulation "
                              "-- must match whatever the registry's circuits were actually "
                              "trained/scored under (default sum_before_hill).")
    parser.add_argument("--input_scale", type=float, default=1.0,
                         help="Input-concentration scale for --find_redundant_edges's "
                              "re-simulation -- match the training run's own --input_scale "
                              "(default 1.0, i.e. unscaled).")
    parser.add_argument("--output_scale", type=float, default=0.4,
                         help="Output scale for --find_redundant_edges's re-simulation "
                              "(default 0.4; has no effect on the score itself, a peak/edge "
                              "ratio is invariant to it, but kept for consistency).")
    parser.add_argument("--n_sweep_points", type=int, default=50,
                         help="Sweep points for --find_redundant_edges's re-simulation "
                              "(default 50, matching train_bandpass_edges.py's own default).")
    args = parser.parse_args()

    if args.rank is not None and args.output is None:
        parser.error("--output is required when --rank is given")
    if args.n_gates is not None:
        if args.min_gates is not None or args.max_gates is not None:
            parser.error("--n_gates cannot be combined with --min_gates/--max_gates")
        args.min_gates = args.max_gates = args.n_gates

    registry_path = _find_registry(Path(args.registry))
    raw_entries = _load_ranked_entries(registry_path)
    print(f"Loaded {len(raw_entries)} registered circuits from {registry_path}\n")

    all_stats = [_circuit_stats(i, score, g) for i, (score, g) in enumerate(raw_entries, start=1)]

    filtered = _any_filter_given(args)
    candidates = [s for s in all_stats if _passes_filters(s, args)] if filtered else all_stats
    if args.sort_by == "edges":
        candidates.sort(key=lambda s: (s.n_edges, -s.score))

    if args.rank is None:
        if filtered:
            print(f"{'rank':>4}  {'orig_rank':>9}  {'score':>8}  details")
        else:
            print(f"{'rank':>4}  {'score':>8}  details")
        for i, stats in enumerate(candidates[:args.top_n], start=1):
            if filtered:
                print(f"{i:>4}  {stats.orig_rank:>9}  {stats.score:>8.4f}  {stats.describe()}")
            else:
                print(f"{i:>4}  {stats.score:>8.4f}  {stats.describe()}")
        n_matched = len(candidates)
        print(f"\n{n_matched} circuit(s) match" + (" the given filters." if filtered else "."))
        print("Re-run with --rank <N> --output <path> to extract a circuit.")
        return

    if not (1 <= args.rank <= len(candidates)):
        scope = "filtered list" if filtered else "registry"
        raise ValueError(f"--rank {args.rank} out of range (1..{len(candidates)} in the {scope})")

    stats = candidates[args.rank - 1]
    print(f"Selected (orig_rank={stats.orig_rank}): score={stats.score:.4f}  {stats.describe()}")
    topology = extract_topology(stats.g)

    inp = 0
    print(f"\nExtracted topology: input={topology.nodes[inp]}, "
          f"{len(topology) - 2} gate(s), edges={list(topology.edges())}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(topology, f)
    print(f"Saved: {output_path}")

    if args.find_redundant_edges:
        print(f"\nSearching for edge-removed variants that still fulfill the "
              f"band-pass registry criteria (score > {args.bandpass_score_threshold})...")
        variants = find_redundant_edge_variants(
            stats.g,
            threshold=args.bandpass_score_threshold,
            n_sweep_points=args.n_sweep_points,
            composition=args.composition,
            input_scale=args.input_scale,
            output_scale=args.output_scale,
        )
        print(f"Original score (re-simulated): {variants[0][1]:.4f}")
        print(f"Found {len(variants) - 1} edge-removed variant(s) retaining a "
              f"band-pass function (plus the original, unreduced circuit).")

        variants_dir = output_path.parent / f"{output_path.stem}_redundant_edge_variants"
        if len(variants) > 1:
            variants_dir.mkdir(parents=True, exist_ok=True)

        # Skip variants[0] (the original circuit, already saved above unchanged).
        saved = 0
        for raw_g, score in sorted(variants[1:], key=lambda rg: rg[0].number_of_edges()):
            try:
                variant_topology = extract_topology(raw_g)
            except ValueError as e:
                print(f"  [skip] edges={raw_g.number_of_edges()} score={score:.4f}: {e}")
                continue
            saved += 1
            variant_path = variants_dir / f"variant_{saved:03d}.pkl"
            with open(variant_path, "wb") as f:
                pickle.dump(variant_topology, f)
            print(f"  [{saved}] edges={list(variant_topology.edges())} "
                  f"score={score:.4f} -> {variant_path}")

        if saved:
            print(f"\nSaved {saved} variant topology/topologies to: {variants_dir}")
        elif len(variants) > 1:
            print("\nAll edge-removed variants broke the single-essential-input "
                  "invariant after pruning -- none were saved.")


if __name__ == "__main__":
    main()
