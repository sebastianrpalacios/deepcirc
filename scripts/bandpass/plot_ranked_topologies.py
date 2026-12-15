from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_bandpass_topology import (
    _find_registry,
    _load_ranked_entries,
    _circuit_stats,
    _passes_filters,
    _any_filter_given,
    extract_topology,
)
from plot_topology_diagram import plot_topology


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw plain (no-parts) topology diagrams for multiple ranks "
                     "out of a band-pass RL registry."
    )
    parser.add_argument("--registry", required=True, type=str,
                         help="Path to final_registry.pkl, or a run directory "
                              "(see extract_bandpass_topology.py for auto-detection).")
    parser.add_argument("--output_dir", required=True, type=str,
                         help="Directory to save topology_rank<N>.<fmt> into.")
    parser.add_argument("--rank", type=int, nargs="+", default=None,
                         help="Specific 1-indexed ranks to plot (within the filtered/sorted "
                              "list). Overrides --top_n.")
    parser.add_argument("--top_n", type=int, default=5,
                         help="Plot ranks 1..N when --rank is omitted (default 5).")
    parser.add_argument("--fmt", type=str, default="pdf",
                         help="Output image format (default pdf).")
    parser.add_argument("--input_name", type=str, default=None)
    parser.add_argument("--n_gates", type=int, default=None)
    parser.add_argument("--min_gates", type=int, default=None)
    parser.add_argument("--max_gates", type=int, default=None)
    parser.add_argument("--min_edges", type=int, default=None)
    parser.add_argument("--max_edges", type=int, default=None)
    parser.add_argument("--all_wired", action="store_true")
    parser.add_argument("--sort_by", choices=["score", "edges"], default="score")
    args = parser.parse_args()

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

    if not candidates:
        raise ValueError("No circuits match the given filters.")

    ranks = args.rank if args.rank else list(range(1, min(args.top_n, len(candidates)) + 1))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for rank in ranks:
        if not (1 <= rank <= len(candidates)):
            print(f"Skipping rank {rank}: out of range (1..{len(candidates)} in the "
                  f"{'filtered list' if filtered else 'registry'})")
            continue
        stats = candidates[rank - 1]
        try:
            topology = extract_topology(stats.g)
        except ValueError as e:
            print(f"Skipping rank {rank} (orig_rank={stats.orig_rank}, score={stats.score:.4f}): {e}")
            continue
        output_path = output_dir / f"topology_rank{rank}.{args.fmt}"
        saved_path = plot_topology(topology, output_path)
        print(f"rank {rank} (orig_rank={stats.orig_rank}, score={stats.score:.4f}): "
              f"{stats.describe()} -> {saved_path}")


if __name__ == "__main__":
    main()
