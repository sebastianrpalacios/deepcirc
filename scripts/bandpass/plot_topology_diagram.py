from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dgd.utils.utils5 import plot_circuit_layered


def _load_topology(path: Path) -> nx.DiGraph:
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj[0] if isinstance(obj, list) else obj


def plot_topology(g: nx.DiGraph, output_path: Path) -> Path:
    input_names = {n: d["name"] for n, d in g.nodes(data=True)
                   if d.get("type") == "input" and "name" in d}
    return plot_circuit_layered(
        g,
        outdir=str(output_path.parent),
        name=output_path.stem,
        fmt=output_path.suffix.lstrip(".") or "pdf",
        rankdir="LR",
        input_names=input_names,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw a topology pickle in the combinational-logic-NNGPA "
                     "layered Graphviz style."
    )
    parser.add_argument("--topology_pkl", required=True, type=str,
                         help="Path to a topology pickle from extract_bandpass_topology.py.")
    parser.add_argument("--output", required=True, type=str,
                         help="Output image path (extension sets the format, e.g. .pdf/.svg/.png).")
    args = parser.parse_args()

    g = _load_topology(Path(args.topology_pkl))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    saved_path = plot_topology(g, output_path)
    print(f"Saved: {saved_path}")


if __name__ == "__main__":
    main()
