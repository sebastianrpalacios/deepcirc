# Environment for combinational logic circuit design and optimization.
# Generative variant: the agent builds a graph from scratch by adding nodes and
# edges one step at a time.  Internal nodes carry a 'role' attribute
# ('repressor' or 'activator'); edges are unweighted.  Feedback and self-loops
# are permitted for internal (non-source / non-sink) nodes.
# Reward is computed once at the end of the episode via a pluggable simulation.
from __future__ import annotations
import json
import time
import os
from dataclasses import dataclass
from itertools import product
from typing import Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import networkx as nx
from networkx.algorithms import weisfeiler_lehman_graph_hash
from scipy.integrate import solve_ivp
from scipy.optimize import root



# ---------------------------------------------------------------------------
# Node-type constants
# ---------------------------------------------------------------------------
# Stored as the string node attribute "type" to match the NNGPA graph format:
#   input nodes    → type='input'
#   internal nodes → type='internal'
#   output nodes   → type='output'
# Internal nodes also receive all biological-part columns directly as node
# attributes (Repressor, RBS, ymaxa, ymina, Ka, n, Toxicity (RPU), …) plus
# a private '_part_idx' integer used for observation encoding and masking.

_INPUT    = 'input'
_INTERNAL = 'internal'
_OUTPUT   = 'output'

_TYPE_IDX = {_INPUT: 0, _INTERNAL: 1, _OUTPUT: 2}   # for one-hot encoding

_TYPE_FEAT_DIM = 3   # one-hot: [is_input, is_internal, is_output]

# ---------------------------------------------------------------------------
# Node-role constants  (internal nodes only)
# ---------------------------------------------------------------------------
_REPRESSOR = 'repressor'
_ACTIVATOR  = 'activator'
_ROLE_IDX   = {_REPRESSOR: 0, _ACTIVATOR: 1}
_ROLE_FEAT_DIM = 2   # one-hot: [is_repressor, is_activator]

# Total node feature dim = _TYPE_FEAT_DIM + _ROLE_FEAT_DIM + num_parts, computed per instance.

# ---------------------------------------------------------------------------
# Action layout  (N = max_nodes, P = num_parts, E = N²)
#
# Edges are unweighted; the role ('repressor'/'activator') is chosen when
# adding a node, not when adding an edge.
#
# R = len(roles),  S = max(P, 1)  (slots per role)
#
# add_node block spans R*S actions (role-major, part-minor):
#   role 0, parts 0..S-1  →  actions 1      .. S
#   role 1, parts 0..S-1  →  actions S+1    .. 2S
#   ...
#   role R-1, parts 0..S-1 → actions (R-1)*S+1 .. R*S
#
# Then:
#   R*S+1 .. R*S+E   → add edge  i→j  (unweighted, E = N²)
#   R*S+E+1          → terminate episode early
# ---------------------------------------------------------------------------

# Simulations
@dataclass
class SimConfig:
    xi: float = 0.025          # mRNA / (min * RPU)
    gamma_m: float = 0.025     # 1 / min
    t_final: float = 500.0
    n_timepoints: int = 1000
    atol: float = 1e-9
    rtol: float = 1e-7
    max_root_tries: int = 20
    eps: float = 1e-12
    # How a gate with multiple incoming regulators combines them:
    #   "sum_before_hill" (default) - one shared promoter: the raw upstream
    #       RPU values are summed first, then passed through the gate's own
    #       Hill curve once:  y = hill(sum(x_i))
    #   "sum_after_hill"  - two independent promoters (model A): the gate's
    #       Hill curve is applied separately to each upstream input, and the
    #       resulting fluxes are added (minus (k-1)*ymin to avoid
    #       double-counting the shared baseline):
    #           y = sum(hill(x_i)) - (k - 1) * ymin
    composition: str = "sum_before_hill"


class GeneticCircuitSimulator:
    """
    General NOT/NOR simulator for NetworkX graphs.

    Assumptions:
      - input nodes have attrs: type='input', low=<RPU>, high=<RPU>
      - internal nodes have attrs:
            role  = 'repressor' or 'activator'
            ymina or ymin
            ymaxa or ymax
            Ka or K
            n
      - output nodes are pure readouts with one incoming edge
      - edges carry no weight; the source node's role determines the
        regulatory effect (repressor → inhibitory input, activator →
        activating/pass-through input)
      - the effective repressive input to a gate is the sum of all upstream
        RPU values (both roles contribute additively for now)
      - state variable for each internal node is mRNA-like, converted back to RPU by:
            output_RPU = gamma_m / xi * mRNA
    """

    def __init__(self, graph: nx.DiGraph, config: SimConfig | None = None):
        self.g = graph.copy()
        self.cfg = config or SimConfig()

        self.input_nodes = [
            n for n, d in self.g.nodes(data=True)
            if d.get("type") == _INPUT
        ]
        self.gate_nodes = [
            n for n, d in self.g.nodes(data=True)
            if d.get("type") == _INTERNAL
        ]
        self.output_nodes = [
            n for n, d in self.g.nodes(data=True)
            if d.get("type") == _OUTPUT
        ]

        self.gate_index = {node: i for i, node in enumerate(self.gate_nodes)}
        self._validate_graph()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def simulate_dynamic(
        self,
        input_values: dict[Any, float],
        y0_rpu: dict[Any, float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """
        Simulate ODE dynamics for fixed input promoter activities.

        Returns:
          {
            "t": array,
            "m": array with shape (time, gates),
            "gate_rpu": dict[node -> array],
            "output_rpu": dict[node -> array],
            "final_gate_rpu": dict[node -> float],
            "final_output_rpu": dict[node -> float],
          }
        """
        y0_mrna = self._initial_state_mrna(y0_rpu)

        t_eval = np.linspace(0.0, self.cfg.t_final, self.cfg.n_timepoints)

        sol = solve_ivp(
            fun=lambda t, m: self.ode_rhs(t, m, input_values),
            t_span=(0.0, self.cfg.t_final),
            y0=y0_mrna,
            t_eval=t_eval,
            method="RK45",
            atol=self.cfg.atol,
            rtol=self.cfg.rtol,
            max_step=self.cfg.t_final / self.cfg.n_timepoints,
        )

        if not sol.success:
            raise RuntimeError(f"ODE solve failed: {sol.message}")

        m_time = sol.y.T
        rpu_time = self.mrna_to_rpu(m_time)

        gate_rpu = {
            node: rpu_time[:, idx]
            for node, idx in self.gate_index.items()
        }

        output_rpu = {
            node: self._output_trace(node, gate_rpu, input_values)
            for node in self.output_nodes
        }

        return {
            "t": sol.t,
            "m": m_time,
            "gate_rpu": gate_rpu,
            "output_rpu": output_rpu,
            "final_gate_rpu": {k: float(v[-1]) for k, v in gate_rpu.items()},
            "final_output_rpu": {k: float(v[-1]) for k, v in output_rpu.items()},
        }

    def simulate_steady_state(
        self,
        input_values: dict[Any, float],
        guesses_rpu: list[dict[Any, float] | np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """
        Solve steady state directly using scipy.optimize.root.

        For feedback circuits, multiple steady states may exist. This tries
        several initial conditions and returns unique solutions.
        """
        guesses = self._make_root_guesses(guesses_rpu)
        solutions = []

        for guess_mrna in guesses:
            res = root(
                fun=lambda m: self.ode_rhs(0.0, m, input_values),
                x0=guess_mrna,
                method="hybr",
            )

            if not res.success:
                continue

            m_ss = np.maximum(res.x, 0.0)
            rpu_ss = self.mrna_to_rpu(m_ss)

            if not self._is_duplicate_solution(rpu_ss, solutions):
                gate_rpu = {
                    node: float(rpu_ss[idx])
                    for node, idx in self.gate_index.items()
                }
                output_rpu = {
                    node: float(self._output_value(node, gate_rpu, input_values))
                    for node in self.output_nodes
                }
                solutions.append({
                    "m": m_ss,
                    "gate_rpu": gate_rpu,
                    "output_rpu": output_rpu,
                    "residual_norm": float(np.linalg.norm(
                        self.ode_rhs(0.0, m_ss, input_values)
                    )),
                })

        return {
            "num_steady_states": len(solutions),
            "steady_states": solutions,
        }

    def simulate_truth_table(
        self,
        mode: str = "dynamic",
    ) -> list[dict[str, Any]]:
        """
        Simulate all LOW/HIGH combinations for input nodes.

        mode:
          - "dynamic"
          - "steady"
        """
        rows = []

        for bits in product([0, 1], repeat=len(self.input_nodes)):
            input_values = {}
            input_state = {}

            for node, bit in zip(self.input_nodes, bits):
                attrs = self.g.nodes[node]
                low = float(attrs.get("low", 0.0))
                high = float(attrs.get("high", 1.0))
                val = high if bit else low
                input_values[node] = val
                input_state[node] = bit

            if mode == "dynamic":
                sim = self.simulate_dynamic(input_values)
                outputs = sim["final_output_rpu"]
                gates = sim["final_gate_rpu"]
            elif mode == "steady":
                sim = self.simulate_steady_state(input_values)
                if sim["num_steady_states"] == 0:
                    outputs = {}
                    gates = {}
                else:
                    # For combinational circuits this should usually be one.
                    outputs = sim["steady_states"][0]["output_rpu"]
                    gates = sim["steady_states"][0]["gate_rpu"]
            else:
                raise ValueError("mode must be 'dynamic' or 'steady'")

            rows.append({
                "bits": bits,
                "input_state": input_state,
                "input_values": input_values,
                "gate_rpu": gates,
                "output_rpu": outputs,
                "raw": sim,
            })

        return rows

    # ------------------------------------------------------------------
    # Core model
    # ------------------------------------------------------------------

    def ode_rhs(
        self,
        _t: float,
        m: np.ndarray,
        input_values: dict[Any, float],
    ) -> np.ndarray:
        """
        dm_i/dt = xi * f_i(input_RPU) - gamma_m * m_i
        """
        m = np.maximum(np.asarray(m, dtype=float), 0.0)
        current_gate_rpu = {
            node: float(self.mrna_to_rpu(m[self.gate_index[node]]))
            for node in self.gate_nodes
        }

        dm = np.zeros(len(self.gate_nodes), dtype=float)

        for node in self.gate_nodes:
            idx = self.gate_index[node]
            y_rpu = self._gate_flux_rpu(
                node=node,
                gate_rpu=current_gate_rpu,
                input_values=input_values,
            )
            dm[idx] = self.cfg.xi * y_rpu - self.cfg.gamma_m * m[idx]

        return dm

    def mrna_to_rpu(self, m: np.ndarray | float) -> np.ndarray | float:
        return (self.cfg.gamma_m / self.cfg.xi) * m

    def rpu_to_mrna(self, rpu: np.ndarray | float) -> np.ndarray | float:
        return (self.cfg.xi / self.cfg.gamma_m) * rpu

    def _gate_response_rpu(self, node: Any, x: float) -> float:
        """
        Repressive Hill function:
            y = ymin + (ymax - ymin) * K^n / (x^n + K^n)

        Equivalent to:
            y = ymin + (ymax - ymin) / (1 + (x/K)^n)
        """
        attrs = self.g.nodes[node]

        ymin = float(attrs.get("ymina", attrs.get("ymin")))
        ymax = float(attrs.get("ymaxa", attrs.get("ymax")))
        K = float(attrs.get("Ka", attrs.get("K")))
        n = float(attrs["n"])

        x = max(float(x), self.cfg.eps)
        K = max(K, self.cfg.eps)

        return ymin + (ymax - ymin) / (1.0 + (x / K) ** n)

    def _incoming_values_rpu(
        self,
        node: Any,
        gate_rpu: dict[Any, float],
        input_values: dict[Any, float],
    ) -> list[float]:
        """Return the raw (non-negative) upstream RPU value feeding *node* from
        each incoming edge, in edge-iteration order."""
        incoming_values = []

        for src, _, _ in self.g.in_edges(node, data=True):
            src_type = self.g.nodes[src].get("type")

            if src_type == _INPUT:
                val = float(input_values[src])
            elif src_type == _INTERNAL:
                val = float(gate_rpu[src])
            else:
                raise ValueError(f"Output node {src!r} cannot feed gate {node!r}")

            incoming_values.append(max(val, 0.0))

        if not incoming_values:
            raise ValueError(f"Internal gate {node!r} has no incoming inputs.")

        return incoming_values

    def _effective_input_rpu(
        self,
        node: Any,
        gate_rpu: dict[Any, float],
        input_values: dict[Any, float],
    ) -> float:
        """
        Computes the input signal seen by a gate under the "sum_before_hill"
        composition rule.

        For Cello-style NOR gates, tandem input promoters are approximated as
        additive RNAP fluxes:
            x = sum(upstream RPU)

        The source node's 'role' attribute ('repressor' or 'activator')
        describes the regulatory function.  Both roles contribute additively
        to the effective input for the repressive Hill function.
        """
        return float(np.sum(
            self._incoming_values_rpu(node, gate_rpu, input_values)
        ))

    def _gate_flux_rpu(
        self,
        node: Any,
        gate_rpu: dict[Any, float],
        input_values: dict[Any, float],
    ) -> float:
        """
        Computes the transcriptional output flux (RPU) of a gate from its
        upstream regulator(s), dispatching on ``self.cfg.composition``:

          - "sum_before_hill" (default): one shared promoter.  Upstream RPU
                values are summed first, then passed through the gate's Hill
                curve once:  y = hill(sum(x_i))
          - "sum_after_hill": two independent promoters (model A).  The
                gate's Hill curve is applied separately to each upstream
                input and the resulting fluxes are added, subtracting
                (k - 1) * ymin so the shared baseline isn't double-counted:
                    y = sum(hill(x_i)) - (k - 1) * ymin
        """
        incoming = self._incoming_values_rpu(node, gate_rpu, input_values)

        if self.cfg.composition == "sum_after_hill":
            attrs = self.g.nodes[node]
            ymin = float(attrs.get("ymina", attrs.get("ymin")))
            k = len(incoming)
            return float(
                sum(self._gate_response_rpu(node, x) for x in incoming)
                - (k - 1) * ymin
            )

        if self.cfg.composition != "sum_before_hill":
            raise ValueError(
                f"Unknown composition rule {self.cfg.composition!r}; "
                "expected 'sum_before_hill' or 'sum_after_hill'."
            )

        return self._gate_response_rpu(node, float(np.sum(incoming)))

    # ------------------------------------------------------------------
    # Output readout
    # ------------------------------------------------------------------

    def _output_value(
        self,
        output_node: Any,
        gate_rpu: dict[Any, float],
        input_values: dict[Any, float],
    ) -> float:
        preds = list(self.g.predecessors(output_node))

        if len(preds) != 1:
            raise ValueError(
                f"Output node {output_node!r} must have exactly one predecessor."
            )

        src = preds[0]
        src_type = self.g.nodes[src].get("type")

        if src_type == _INPUT:
            return float(input_values[src])
        if src_type == _INTERNAL:
            return float(gate_rpu[src])

        raise ValueError(f"Invalid output predecessor {src!r}")

    def _output_trace(
        self,
        output_node: Any,
        gate_rpu_traces: dict[Any, np.ndarray],
        input_values: dict[Any, float],
    ) -> np.ndarray:
        preds = list(self.g.predecessors(output_node))

        if len(preds) != 1:
            raise ValueError(
                f"Output node {output_node!r} must have exactly one predecessor."
            )

        src = preds[0]
        src_type = self.g.nodes[src].get("type")

        if src_type == _INPUT:
            n = self.cfg.n_timepoints
            return np.full(n, float(input_values[src]))
        if src_type == _INTERNAL:
            return gate_rpu_traces[src]

        raise ValueError(f"Invalid output predecessor {src!r}")

    # ------------------------------------------------------------------
    # Initialization and validation
    # ------------------------------------------------------------------

    def _initial_state_mrna(
        self,
        y0_rpu: dict[Any, float] | np.ndarray | None,
    ) -> np.ndarray:
        if y0_rpu is None:
            # Start all gates at 0 RPU.
            rpu = np.zeros(len(self.gate_nodes), dtype=float)

        elif isinstance(y0_rpu, dict):
            rpu = np.array(
                [float(y0_rpu.get(node, 0.0)) for node in self.gate_nodes],
                dtype=float,
            )

        else:
            rpu = np.asarray(y0_rpu, dtype=float)
            if rpu.shape != (len(self.gate_nodes),):
                raise ValueError(
                    f"y0_rpu must have shape {(len(self.gate_nodes),)}"
                )

        return np.asarray(self.rpu_to_mrna(rpu), dtype=float)

    def _make_root_guesses(
        self,
        guesses_rpu: list[dict[Any, float] | np.ndarray] | None,
    ) -> list[np.ndarray]:
        if guesses_rpu is not None:
            return [self._initial_state_mrna(g) for g in guesses_rpu]

        n = len(self.gate_nodes)
        if n == 0:
            return []

        # Per-gate log-scale bounds from node attributes.
        # Using per-gate bounds (rather than a single global max_y) gives the
        # solver a realistic starting region for each gate individually.
        log_lo = np.array([
            max(float(self.g.nodes[nd].get("ymina", self.g.nodes[nd].get("ymin", 1e-4))), 1e-6)
            for nd in self.gate_nodes
        ])
        log_hi = np.array([
            float(self.g.nodes[nd].get("ymaxa", self.g.nodes[nd].get("ymax", 1.0)))
            for nd in self.gate_nodes
        ])
        log_hi = np.maximum(log_hi, log_lo * 10)  # guarantee a valid log range

        guesses: list[np.ndarray] = []

        # --- Structured extremes ------------------------------------------------
        guesses.append(log_lo.copy())                    # all gates at their min
        guesses.append(log_hi.copy())                    # all gates at their max
        guesses.append(np.sqrt(log_lo * log_hi))         # geometric mean

        # Asymmetric pairs: gate i at its max while all others are at their min,
        # and vice-versa.  These are the most likely starting points to find a
        # saddle node that the symmetric guesses above slide past.
        for i in range(n):
            lo_flip = log_lo.copy(); lo_flip[i] = log_hi[i]
            hi_flip = log_hi.copy(); hi_flip[i] = log_lo[i]
            guesses.append(lo_flip)
            guesses.append(hi_flip)

        # --- Log-spaced grid ---------------------------------------------------
        # For small n a full-factorial grid covers the space systematically.
        # For larger n the grid explodes, so fall back to log-uniform random.
        n_per_dim = max(2, int(round(self.cfg.max_root_tries ** (1.0 / n))))
        grid = [
            np.logspace(np.log10(lo), np.log10(hi), n_per_dim)
            for lo, hi in zip(log_lo, log_hi)
        ]
        if n_per_dim ** n <= self.cfg.max_root_tries * 5:
            for combo in product(*grid):
                guesses.append(np.array(combo, dtype=float))
        else:
            rng = np.random.default_rng(0)
            for _ in range(self.cfg.max_root_tries):
                log_rand = rng.uniform(np.log10(log_lo), np.log10(log_hi))
                guesses.append(10.0 ** log_rand)

        return [np.asarray(self.rpu_to_mrna(g), dtype=float) for g in guesses]

    def _is_duplicate_solution(
        self,
        rpu_ss: np.ndarray,
        solutions: list[dict[str, Any]],
        tol: float = 1e-5,
    ) -> bool:
        for sol in solutions:
            existing = np.array([
                sol["gate_rpu"][node]
                for node in self.gate_nodes
            ])
            if np.linalg.norm(rpu_ss - existing) < tol:
                return True
        return False

    def _validate_graph(self) -> None:
        for node in self.gate_nodes:
            attrs = self.g.nodes[node]
            missing = []
            for a, b in [("ymina", "ymin"), ("ymaxa", "ymax"), ("Ka", "K")]:
                if a not in attrs and b not in attrs:
                    missing.append(f"{a}/{b}")
            if "n" not in attrs:
                missing.append("n")
            if missing:
                raise ValueError(
                    f"Internal node {node!r} is missing parameters: {missing}"
                )

        for node in self.input_nodes:
            attrs = self.g.nodes[node]
            if "low" not in attrs or "high" not in attrs:
                raise ValueError(
                    f"Input node {node!r} must have 'low' and 'high' attrs."
                )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _make_single_node_graph() -> nx.DiGraph:
    """Return the canonical one-node starting graph."""
    g = nx.DiGraph()
    g.add_node(0, type=_INTERNAL)   # type='internal'
    return g


def _self_sustaining_nodes(g: nx.DiGraph) -> set:
    """Return the set of internal nodes that form the maximal self-sustaining
    subgraph (same pruning used by _simulate_graph)."""
    wired = {n for n, d in g.nodes(data=True) if d.get("type") == _INTERNAL}
    changed = True
    while changed:
        changed = False
        sub = g.subgraph(wired)
        # Self-loops don't count: a node needs an incoming edge from a *different* node.
        dangling = {n for n in wired if sum(1 for u in sub.predecessors(n) if u != n) == 0}
        if dangling:
            wired -= dangling
            changed = True
    return wired


def _strip_selfloop_isolates(g: nx.DiGraph) -> nx.DiGraph:
    """Return a copy of g with internal nodes removed if their only edges are self-loops."""
    to_remove = [
        n for n, d in g.nodes(data=True)
        if d.get("type") == _INTERNAL
        and not any(u != n for u in g.predecessors(n))
        and not any(v != n for v in g.successors(n))
    ]
    if not to_remove:
        return g.copy()
    cleaned = g.copy()
    cleaned.remove_nodes_from(to_remove)
    return cleaned


def _compute_graph_hash(g: nx.DiGraph) -> str:
    # Hash only the self-sustaining internal subgraph so that dangling nodes
    # and output/input connectivity don't create spurious registry buckets.
    wired = _self_sustaining_nodes(g)
    tmp = g.subgraph(wired).copy()
    for node in tmp.nodes:
        tmp.nodes[node]["_type_role"] = tmp.nodes[node].get("role", _REPRESSOR)
    return weisfeiler_lehman_graph_hash(
        tmp, node_attr="_type_role", iterations=30, digest_size=16
    )


def _simulate_graph(g: nx.DiGraph) -> float:
    """
    Score the graph by oscillation amplitude.

    Operates only on the self-sustaining internal-node subgraph: iteratively
    removes gates with no incoming edge from another gate until the remaining
    set is fully internally driven (or empty).  This avoids crashes from
    disconnected output nodes and skips dangling gate nodes that cannot
    participate in feedback oscillation.

    Uses staggered initial conditions to break symmetry and expose limit-cycle
    behaviour.  Returns the mean log10 peak-to-trough ratio across surviving
    gate nodes in the final 40 % of the trajectory.  Returns 0.0 on any error
    or missing parameters.
    """
    gate_nodes = [n for n, d in g.nodes(data=True) if d.get("type") == _INTERNAL]
    if not gate_nodes:
        return 0.0
    for node in gate_nodes:
        attrs = g.nodes[node]
        has_ymin = "ymina" in attrs or "ymin" in attrs
        has_ymax = "ymaxa" in attrs or "ymax" in attrs
        has_K    = "Ka"    in attrs or "K"    in attrs
        if not (has_ymin and has_ymax and has_K and "n" in attrs):
            return 0.0

    # Iteratively prune gates that have no incoming edge from another gate in
    # the surviving set.  What remains is the maximal self-sustaining subgraph
    # (nodes that lie on or downstream of an internal feedback cycle).
    # Self-loops don't count: a node needs an incoming edge from a *different* node.
    wired = set(gate_nodes)
    changed = True
    while changed:
        changed = False
        sub_view = g.subgraph(wired)
        isolated = {n for n in wired if sum(1 for u in sub_view.predecessors(n) if u != n) == 0}
        if isolated:
            wired -= isolated
            changed = True
    if not wired:
        return 0.0

    sub = g.subgraph(wired).copy()
    # Re-tag all nodes in the copy as _INTERNAL so the simulator categorises
    # them correctly (the subgraph retains original attrs, but make sure).
    for n in sub.nodes:
        sub.nodes[n]["type"] = _INTERNAL

    # Stagger initial conditions across wired nodes to break the symmetric
    # fixed point and expose limit-cycle behaviour.
    wired_list = list(wired)
    y0: dict[int, float] = {}
    for i, node in enumerate(wired_list):
        attrs = g.nodes[node]
        ymax = float(attrs.get("ymaxa", attrs.get("ymax", 1.0)))
        ymin = max(float(attrs.get("ymina", attrs.get("ymin", 1e-4))), 1e-9)
        phase = i % 3
        y0[node] = ymax if phase == 0 else ((ymax * ymin) ** 0.5 if phase == 1 else ymin)
    try:
        cfg = SimConfig(t_final=1000.0, n_timepoints=2000)
        sim = GeneticCircuitSimulator(sub, config=cfg)
        result = sim.simulate_dynamic({}, y0_rpu=y0)   # no input nodes in subgraph
    except Exception:
        return 0.0
    n_tail = max(1, int(0.4 * len(result["t"])))
    eps = 1e-9
    scores = []
    for trace in result["gate_rpu"].values():
        tail = trace[-n_tail:]
        hi = float(tail.max())
        # Skip gates that are essentially OFF (hi < 1e-4 RPU).  The ODE solver
        # can produce tiny negative values (numerical artifact) for near-zero
        # signals; clipping to eps would then give a spuriously large hi/eps
        # ratio and a false oscillation score.
        if hi < 1e-4:
            continue
        lo = max(float(tail.min()), eps)
        scores.append(np.log10(hi / lo))
    return float(np.max(scores)) if scores else 0.0


def _graph_fulfills_criteria(g: nx.DiGraph, sim_result: float) -> bool:
    """Store graphs that show at least a modest oscillation amplitude (~2×)."""
    return sim_result > 0.3


def _load_inputs(path: str) -> dict:
    """Load input signal data from a JSON file and return the parsed dict."""
    with open(path) as f:
        return json.load(f)


def _make_initial_graph(inputs_data: dict) -> nx.DiGraph:
    """
    Build the starting graph from input signal data.

    Layout (node IDs):
      0 .. num_inputs-1  → input nodes   (type='input',    attrs: name, low, high)
      num_inputs         → output node   (type='output')
      num_inputs + 1     → initial internal node  (type='internal'; no part yet)
    """
    g  = nx.DiGraph()
    order = inputs_data.get("order", sorted(inputs_data["inputs"].keys()))
    for new_id, key in enumerate(order):
        k     = str(key)
        name  = inputs_data["names"][k]
        low   = inputs_data["inputs"][k]["low"]
        high  = inputs_data["inputs"][k]["high"]
        g.add_node(new_id, type=_INPUT, name=name, low=low, high=high)

    num_inputs  = len(order)
    output_id   = num_inputs
    internal_id = num_inputs + 1
    g.add_node(output_id,   type=_OUTPUT)    # type='output'
    g.add_node(internal_id, type=_INTERNAL)  # type='internal'; no part yet
    return g


def _load_parts(path: str) -> list[dict]:
    """
    Load biological parts from a column-oriented JSON file and return them as a
    list of per-part dicts.  Each dict contains all fields present in the file
    (e.g. Repressor, RBS, ymaxa, ymina, Ka, n, Toxicity (RPU)).
    """
    with open(path) as f:
        raw = json.load(f)
    keys = list(raw.keys())
    n = len(raw[keys[0]])
    return [{k: raw[k][i] for k in keys} for i in range(n)]


def _is_valid_edge(g: nx.DiGraph, src: int, tgt: int) -> bool:
    """
    Return True iff the directed edge src → tgt is consistent with type rules:

    * Input nodes are pure sources  → they may not receive edges.
    * Output nodes are pure sinks   → they may not send edges.
    * Self-loops are only allowed   for internal nodes.
    * Back-edges (cycle-forming)    are only allowed between two internal nodes.
    """
    if src not in g.nodes or tgt not in g.nodes:
        return False

    src_type = g.nodes[src]["type"]
    tgt_type = g.nodes[tgt]["type"]

    if tgt_type == _INPUT:          # inputs never receive edges
        return False
    if src_type == _OUTPUT:         # outputs never send edges
        return False
    if src == tgt:                  # self-loop
        return src_type == _INTERNAL

    # Check whether this edge would close a cycle.
    # nx.has_path(g, tgt, src) is True iff tgt can reach src, meaning
    # adding src→tgt would create a cycle.
    try:
        creates_cycle = nx.has_path(g, tgt, src)
    except nx.NetworkXError:
        creates_cycle = False

    if creates_cycle:
        return src_type == _INTERNAL and tgt_type == _INTERNAL

    return True


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class DRL3envGen(gym.Env):
    """
    Generative graph-building environment.

    Each episode the agent starts from a seed graph and iteratively modifies
    it. With probability ``registry_resample_prob`` (default 1.0) the seed is
    sampled uniformly from the shared registry (a random non-empty hash
    bucket, then a random entry within it); otherwise -- or always, while the
    registry is still empty -- it's the fixed base graph. When a registry
    seed is used, each of its edges is also kept only with probability
    ``registry_resample_keep_edges`` (default 1.0 = keep them all), leaving
    the agent to rediscover the rest. Available atomic actions are:

        no-op              – leave the graph unchanged
        add_node role [p]  – append a new internal node with the given role
        add_edge i→j       – add an unweighted directed edge
        terminate          – end the episode early

    The ``roles`` parameter controls which node roles the agent may add
    (default ``('repressor',)``; pass ``('repressor', 'activator')`` or
    ``('activator',)`` to change the available set).

    The reward is emitted only at the terminal step and is derived from
    ``_simulate_graph`` / ``_compute_reward``.  Override those methods (or
    the module-level stubs) to plug in domain-specific logic.
    """

    def __init__(
        self,
        max_nodes: int,
        initial_graph: nx.DiGraph | None = None,
        *,
        roles: tuple[str, ...] = (_REPRESSOR,),
        inputs_path: str | None = None,
        parts_path: str | None = None,
        shared_registry=None,
        registry_lock=None,
        best_sim_result_across_workers=None,
        best_graph_across_workers=None,
        registry_read_only: bool = False,
        max_registry_size: int | None = None,
        max_steps: int = 20,
        show_plots: bool = False,
        log_info: bool = True,
        strict_iso_check: bool = False,
        registry_resample_prob: float = 1.0,
        registry_resample_keep_edges: float = 1.0,
    ):
        super().__init__()

        # Probability, per reset, of seeding the episode's starting graph from
        # the shared registry (sampled uniformly: a random non-empty hash
        # bucket, then a random entry within it) rather than the fixed base
        # graph. Default 1.0 preserves the original always-resample behavior;
        # pass a lower value for a mix of from-scratch and registry-seeded
        # episodes (mirrors --registry_resample_prob in the band-pass
        # edges-only environment, though there it seeds only the gate *parts*
        # since that env pre-places gates and only wires edges -- here it
        # seeds the full graph, topology and parts together, since this env's
        # agent can both add gates and wire them).
        self.registry_resample_prob = float(registry_resample_prob)

        # When a registry seed is used, probability each of its edges is also
        # kept (independently, per edge) -- all seeded nodes (inputs, output,
        # gates with their part assignments) are always kept either way.
        # Default 1.0 keeps every edge, i.e. the seed is reproduced exactly
        # (matching the pre-existing behavior). A lower value leaves some of
        # the seed's gates partially or fully disconnected, so the agent has
        # to rediscover that wiring (or find a different one) during the rest
        # of the episode -- mirrors --registry_resample_keep_edges in the
        # band-pass edges-only environment, with the same meaning (a
        # per-edge coin flip), just applied to a full seed graph instead of a
        # pre-placed-but-unwired one.
        self.registry_resample_keep_edges = float(registry_resample_keep_edges)

        # --- registry & multiprocessing ---------------------------------
        self._shared_registry   = shared_registry
        self._registry_lock     = registry_lock
        self._max_registry_size = max_registry_size
        self._global_best_sim_result_across_workers = best_sim_result_across_workers
        self._global_best_graph_across_workers      = best_graph_across_workers
        self._registry_read_only = registry_read_only
        self.strict_iso_check    = strict_iso_check

        # --- roles ------------------------------------------------------
        _valid_roles = {_REPRESSOR, _ACTIVATOR}
        if not roles or not all(r in _valid_roles for r in roles):
            raise ValueError(
                f"roles must be a non-empty subset of {_valid_roles!r}, got {roles!r}"
            )
        self._roles = tuple(roles)

        if self._shared_registry is not None:
            if self._registry_lock is None:
                raise ValueError(
                    "registry_lock is required when using shared_registry"
                )
            if self._global_best_sim_result_across_workers is None:
                raise ValueError(
                    "best_sim_result_across_workers is required when using shared_registry"
                )

        # --- misc -------------------------------------------------------
        self._owner_pid = os.getpid()
        self.show_plots = show_plots
        self.log_info   = log_info
        self.max_nodes  = max_nodes
        self.max_steps  = max_steps

        # --- base (seed) graph ------------------------------------------
        if initial_graph is not None:
            self._base_graph = initial_graph.copy()
            for n in self._base_graph.nodes:
                if "type" not in self._base_graph.nodes[n]:
                    self._base_graph.nodes[n]["type"] = _INTERNAL  # 'internal'
        elif inputs_path is not None:
            self._inputs_data = _load_inputs(inputs_path)
            self._base_graph  = _make_initial_graph(self._inputs_data)
        else:
            self._inputs_data = None
            self._base_graph  = _make_single_node_graph()

        # --- biological parts -------------------------------------------
        if parts_path is not None:
            self._parts: list[dict] = _load_parts(parts_path)
        else:
            self._parts = []
        self.num_parts = len(self._parts)
        # node feature vector: [is_input, is_internal, is_output, is_repressor, is_activator, part_0, ..., part_P-1]
        self._node_feat_dim = _TYPE_FEAT_DIM + _ROLE_FEAT_DIM + self.num_parts

        # repressor → [part indices]  (for masking)
        self._repressor_to_parts: dict[str, list[int]] = {}
        for i, part in enumerate(self._parts):
            rep = part["Repressor"]
            self._repressor_to_parts.setdefault(rep, []).append(i)

        # --- episode state ----------------------------------------------
        self.current_solution: nx.DiGraph | None = None
        self.current_step_in_episode = 0
        self._sim_result_this_episode: float | None = None
        self._best_sim_result_in_episode: float = float("-inf")
        self._best_graph_in_episode: nx.DiGraph | None = None
        self._best_sim_result_in_worker = float("-inf")

        # --- action space -----------------------------------------------
        _N = max_nodes
        # len(roles) * max(P, 1) slots: role-major, part-minor
        _slots_per_role  = max(self.num_parts, 1)
        _add_node_slots  = len(self._roles) * _slots_per_role
        self._slots_per_role = _slots_per_role
        _edge_slots      = _N * _N                        # unweighted i→j
        self._add_node_slots = _add_node_slots
        self._edge_slots     = _edge_slots
        self._edge_start     = 1 + _add_node_slots
        self.TERMINATE_ID    = self._edge_start + _edge_slots
        self.action_space    = spaces.Discrete(self.TERMINATE_ID + 1)

        # --- observation space ------------------------------------------
        self.observation_space = spaces.Dict({
            "node_features": spaces.Box(
                0.0, 1.0, shape=(max_nodes, self._node_feat_dim), dtype=np.float32
            ),
            "adj_matrix": spaces.Box(
                0.0, 1.0, shape=(max_nodes, max_nodes), dtype=np.float32
            ),
            "best_energy": spaces.Box(
                0.0, np.inf, shape=(1,), dtype=np.float32
            ),
            "num_nodes": spaces.Box(
                0.0, float(max_nodes), shape=(1,), dtype=np.float32
            ),
            "steps_left": spaces.Box(
                0.0, float(max_steps), shape=(1,), dtype=np.float32
            ),
        })

    # -----------------------------------------------------------------------
    # Gymnasium interface
    # -----------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)

        self.current_step_in_episode     = 0
        self._sim_result_this_episode    = None
        self._best_sim_result_in_episode = float("-inf")
        self._best_graph_in_episode      = None

        if self.log_info:
            t0 = time.perf_counter()

        # Sample start state from the shared registry when it is non-empty and
        # the per-reset registry_resample_prob draw succeeds; otherwise fall
        # back to the fixed base graph.
        # Filter empty buckets: setdefault() in _maybe_save_to_registry can
        # create a key with [] before the append, causing a race if reset reads
        # it in between.
        if self._shared_registry is not None:
            keys = tuple(h for h, b in self._shared_registry.items() if b)
        else:
            keys = ()
        if keys and self.np_random.random() >= self.registry_resample_prob:
            keys = ()
        if keys:
            h      = keys[int(self.np_random.integers(len(keys)))]
            bucket = self._shared_registry[h]
            if bucket:
                stored_graph, _ = bucket[int(self.np_random.integers(len(bucket)))]
                if self.registry_resample_keep_edges >= 1.0:
                    self.current_solution = stored_graph.copy()
                else:
                    # Keep every node (inputs, output, gates + their part
                    # assignments) but each edge only with probability
                    # registry_resample_keep_edges, independently -- leaves the
                    # agent to rediscover some or all of the seed's wiring.
                    seeded = nx.DiGraph()
                    seeded.add_nodes_from(stored_graph.nodes(data=True))
                    for u, v in stored_graph.edges():
                        if self.np_random.random() < self.registry_resample_keep_edges:
                            seeded.add_edge(u, v)
                    self.current_solution = seeded
            else:
                self.current_solution = self._base_graph.copy()
        else:
            self.current_solution = self._base_graph.copy()

        if self.log_info:
            dt = (time.perf_counter() - t0) * 1e3
            print(
                f"Reset: {len(self.current_solution)} nodes, "
                f"{self.current_solution.number_of_edges()} edges  ({dt:.1f} ms)"
            )

        return self._build_obs(), {}

    def action_masks(self):
        """
        Returns a boolean mask of shape (TERMINATE_ID + 1,).

        Rules enforced when parts are loaded:
          - A repressor may appear at most once in the graph.  All parts that
            share a repressor already in use are masked for add_node actions
            across all role slots.
          - No masking is applied when no parts are loaded.
        Edge rules (always enforced):
          - Internal nodes: max 2 incoming edges.
          - Output node:    max 1 incoming edge.
          - Input/internal nodes: max 4 outgoing edges.
        """
        mask = np.ones(self.TERMINATE_ID + 1, dtype=bool)

        if self.num_parts > 0:
            used_repressors = self._used_repressors()

            # --- add_node block: mask all role-slots for already-used parts ---
            for p in range(self.num_parts):
                if self._parts[p]["Repressor"] in used_repressors:
                    for r_idx in range(len(self._roles)):
                        mask[1 + r_idx * self._slots_per_role + p] = False

        # --- edge block: validity + in-degree and out-degree limits --------
        # In-degree:  internal max 2, output max 1 (from an internal node only).
        # Out-degree: input/internal max 4.
        # Also mask edges where source or target doesn't exist in the current
        # graph, or where the source is an output node / target is an input node
        # (type constraints that _apply_add_edge would silently ignore).
        # Input → output edges are also masked: validity requires the output's
        # single driver to be an internal node, so wasting that slot on an input
        # edge would permanently invalidate the graph.
        existing_nodes = set(self.current_solution.nodes())
        blocked_targets: set[int] = set()
        blocked_sources: set[int] = set()
        output_nodes:    set[int] = set()
        input_nodes:     set[int] = set()
        for node, data in self.current_solution.nodes(data=True):
            node_type = data.get("type", _INTERNAL)
            if node_type == _INTERNAL and self.current_solution.in_degree(node) >= 2:
                blocked_targets.add(node)
            elif node_type == _OUTPUT:
                output_nodes.add(node)
                if self.current_solution.in_degree(node) >= 1:
                    blocked_targets.add(node)
            elif node_type == _INPUT:
                input_nodes.add(node)
                blocked_targets.add(node)    # inputs never receive edges
            if node_type in (_INPUT, _INTERNAL) and self.current_solution.out_degree(node) >= 4:
                blocked_sources.add(node)

        N = self.max_nodes
        for a in range(self._edge_slots):
            i, j = divmod(a, N)
            if (i not in existing_nodes or j not in existing_nodes
                    or i in blocked_sources or j in blocked_targets
                    or i in output_nodes                        # output nodes cannot send edges
                    or (i in input_nodes and j in output_nodes)):  # input → output wastes the output's only slot
                mask[self._edge_start + a] = False

        # --- terminate: only allowed when the graph is valid ------------
        if not self._is_valid_graph():
            mask[self.TERMINATE_ID] = False

        return mask

    def _is_valid_graph(self) -> bool:
        """
        A graph is simulatable when:
          - At least one internal node has an incoming edge from another internal
            node (i.e. the self-sustaining subgraph is non-empty).
          - No internal node has more than 2 incoming edges.
          - No output node has more than 1 incoming edge.
          - Dangling internal nodes (0 in-edges) are allowed; they are pruned
            away inside _simulate_graph before the ODE is run.
        """
        has_wired_internal = False
        for node, data in self.current_solution.nodes(data=True):
            node_type = data.get("type", _INTERNAL)
            if node_type == _INTERNAL:
                in_deg = self.current_solution.in_degree(node)
                if in_deg > 2:
                    return False
                if in_deg >= 1:
                    has_wired_internal = True
            elif node_type == _OUTPUT:
                if self.current_solution.in_degree(node) > 1:
                    return False
        return has_wired_internal

    def _used_repressors(self) -> set[str]:
        """Return the set of repressor names currently assigned in the graph."""
        used: set[str] = set()
        for _, data in self.current_solution.nodes(data=True):
            rep = data.get("Repressor", None)
            if rep is not None:
                used.add(rep)
        return used

    def get_part(self, node: int) -> dict | None:
        """Return the biological part dict assigned to *node*, or None."""
        if self.current_solution is None or node not in self.current_solution.nodes:
            return None
        idx = self.current_solution.nodes[node].get("_part_idx", None)
        if idx is None:
            return None
        return self._parts[idx]

    def step(self, action: int):
        self.current_step_in_episode += 1
        done = self.current_step_in_episode >= self.max_steps

        decoded = self._decode_action(action)

        if decoded[0] == "terminate":
            done = True
        elif decoded[0] == "add_node":
            self._apply_add_node(decoded[1], decoded[2])
        elif decoded[0] == "add_edge":
            _, src, tgt = decoded
            self._apply_add_edge(src, tgt)
        # "noop" → nothing to do

        reward = 0.0
        if done:
            if self._is_valid_graph():
                sim_result = _simulate_graph(self.current_solution)
                self._sim_result_this_episode    = sim_result
                if sim_result > self._best_sim_result_in_episode:
                    self._best_sim_result_in_episode = sim_result
                    self._best_graph_in_episode = self.current_solution.copy()
                reward = self._compute_reward(sim_result)
                self._best_sim_result_in_worker = max(self._best_sim_result_in_worker, sim_result)
                self._maybe_save_to_registry(sim_result)
            else:
                self._sim_result_this_episode = None

            if self.show_plots:
                self._draw_graph(
                    f"Episode end – valid={self._is_valid_graph()}  "
                    f"nodes={len(self.current_solution)}"
                )

        if self.log_info:
            print(
                f"step={self.current_step_in_episode}  action={decoded}  done={done}  "
                f"nodes={len(self.current_solution)}  "
                f"edges={self.current_solution.number_of_edges()}  "
                f"reward={reward:.4f}"
            )

        return self._build_obs(), reward, done, False, {}

    def close(self):
        super().close()

    def render(self):
        if self.show_plots:
            self._draw_graph("Current graph")

    # -----------------------------------------------------------------------
    # Action helpers
    # -----------------------------------------------------------------------

    def _decode_action(self, action: int) -> tuple:
        if action == 0:
            return ("noop",)
        if action == self.TERMINATE_ID:
            return ("terminate",)
        # add_node block: actions 1 .. _add_node_slots  (role-major, part-minor)
        if action <= self._add_node_slots:
            a        = action - 1   # 0-indexed within the block
            role     = self._roles[a // self._slots_per_role]
            part_idx = (a % self._slots_per_role) if self.num_parts > 0 else None
            return ("add_node", part_idx, role)
        # Edge block: unweighted i→j
        N = self.max_nodes
        a = action - self._edge_start
        i, j = divmod(a, N)
        return ("add_edge", i, j)

    def _apply_add_node(self, part_idx: int | None = None, role: str = _REPRESSOR):
        if len(self.current_solution) >= self.max_nodes:
            if self.log_info:
                print("add_node skipped: max_nodes reached")
            return
        used = set(self.current_solution.nodes())
        new_id = next(c for c in range(self.max_nodes) if c not in used)
        # Build node attributes to match the NNGPA graph format:
        # all part columns stored directly + private _part_idx for obs encoding.
        attrs: dict = {"type": _INTERNAL, "role": role}
        if part_idx is not None and self.num_parts > 0:
            for col, val in self._parts[part_idx].items():
                attrs[col] = val
            attrs["_part_idx"] = part_idx
        self.current_solution.add_node(new_id, **attrs)
        if self.log_info:
            name = (self._parts[part_idx].get("Repressor", part_idx)
                    if part_idx is not None else "none")
            print(f"  Added internal node {new_id}  role={role}  part={name}")

    def _apply_add_edge(self, src: int, tgt: int):
        if src not in self.current_solution.nodes or tgt not in self.current_solution.nodes:
            if self.log_info:
                print(f"  add_edge ({src}→{tgt}) skipped: node absent")
            return
        if self.current_solution.has_edge(src, tgt):
            if self.log_info:
                print(f"  add_edge ({src}→{tgt}) skipped: edge exists")
            return
        if not _is_valid_edge(self.current_solution, src, tgt):
            if self.log_info:
                print(f"  add_edge ({src}→{tgt}) skipped: constraint violation")
            return
        tgt_type = self.current_solution.nodes[tgt].get("type", _INTERNAL)
        max_in   = 1 if tgt_type == _OUTPUT else 2
        if self.current_solution.in_degree(tgt) >= max_in:
            if self.log_info:
                print(f"  add_edge ({src}→{tgt}) skipped: target in-degree limit ({max_in}) reached")
            return
        src_type = self.current_solution.nodes[src].get("type", _INTERNAL)
        if src_type in (_INPUT, _INTERNAL) and self.current_solution.out_degree(src) >= 4:
            if self.log_info:
                print(f"  add_edge ({src}→{tgt}) skipped: source out-degree limit (4) reached")
            return
        self.current_solution.add_edge(src, tgt)
        if self.log_info:
            print(f"  Added edge {src}→{tgt}")

    # -----------------------------------------------------------------------
    # Reward  (override or replace _simulate_graph for domain-specific logic)
    # -----------------------------------------------------------------------

    def _compute_reward(self, sim_result: float) -> float:
        """
        Placeholder – transform the raw simulation result into a reward scalar.
        Override in a subclass or monkey-patch for domain-specific shaping.
        """
        # TODO: implement reward shaping
        return float(sim_result)

    # -----------------------------------------------------------------------
    # Registry management
    # -----------------------------------------------------------------------

    def populate_registry_with_base_graph(self):
        """
        Seed the shared registry with the base graph if it is currently empty.
        Call this once before spawning workers.
        """
        if self._shared_registry is None:
            return
        with self._registry_lock:
            if len(self._shared_registry):
                return
            sim_result = _simulate_graph(self._base_graph)
            if _graph_fulfills_criteria(self._base_graph, sim_result):
                h = _compute_graph_hash(self._base_graph)
                self._shared_registry[h] = [(self._base_graph.copy(), sim_result)]
                self._update_global_best(sim_result)

    def _maybe_save_to_registry(self, sim_result: float):
        if self._shared_registry is None or self._registry_read_only:
            return
        if not _graph_fulfills_criteria(self.current_solution, sim_result):
            return

        with self._registry_lock:
            if (
                self._max_registry_size is not None
                and len(self._shared_registry) >= self._max_registry_size
            ):
                return

            h      = _compute_graph_hash(self.current_solution)
            bucket = self._shared_registry.setdefault(h, [])

            clean = _strip_selfloop_isolates(self.current_solution)
            if self.strict_iso_check:
                already = any(
                    nx.is_isomorphic(
                        clean, g,
                        node_match=lambda a, b: (
                            a.get("type") == b.get("type") and
                            a.get("role") == b.get("role")
                        ),
                    )
                    for g, _ in bucket
                )
                if not already:
                    bucket.append((clean, sim_result))
                    self._shared_registry[h] = bucket
                    self._update_global_best(sim_result)
            else:
                # One graph per WL-hash bucket (fast, approximate de-duplication)
                if not bucket:
                    bucket.append((clean, sim_result))
                    self._shared_registry[h] = bucket
                    self._update_global_best(sim_result)

            if self.log_info:
                total = sum(len(b) for b in self._shared_registry.values())
                print(f"  registry size = {total}")

    def _update_global_best(self, sim_result: float):
        if (
            self._global_best_sim_result_across_workers is not None
            and sim_result > self._global_best_sim_result_across_workers.value
        ):
            self._global_best_sim_result_across_workers.value = sim_result
            if self._global_best_graph_across_workers is not None:
                self._global_best_graph_across_workers["graph"] = nx.node_link_data(
                    self.current_solution
                )
                self._global_best_graph_across_workers["score"] = sim_result

    # -----------------------------------------------------------------------
    # Observation builder
    # -----------------------------------------------------------------------

    def _build_obs(self) -> dict:
        N     = self.max_nodes
        feats = np.zeros((N, self._node_feat_dim), dtype=np.float32)
        adj   = np.zeros((N, N), dtype=np.float32)

        for node, data in self.current_solution.nodes(data=True):
            if node < N:
                type_str = data.get("type", _INTERNAL)
                feats[node, _TYPE_IDX[type_str]] = 1.0                    # type one-hot
                role = data.get("role", None)
                if role in _ROLE_IDX:
                    feats[node, _TYPE_FEAT_DIM + _ROLE_IDX[role]] = 1.0   # role one-hot
                p = data.get("_part_idx", None)
                if p is not None:
                    feats[node, _TYPE_FEAT_DIM + _ROLE_FEAT_DIM + p] = 1.0  # part one-hot

        for src, tgt in self.current_solution.edges():
            if src < N and tgt < N:
                adj[src, tgt] = 1.0                                        # unweighted

        best = (self._best_sim_result_in_episode
                if self._best_sim_result_in_episode > float("-inf")
                else 0.0)
        return {
            "node_features": feats,
            "adj_matrix":    adj,
            "best_energy":   np.array([float(best)], dtype=np.float32),
            "num_nodes":     np.array([float(len(self.current_solution))], dtype=np.float32),
            "steps_left":    np.array(
                [float(self.max_steps - self.current_step_in_episode)], dtype=np.float32
            ),
        }

    # -----------------------------------------------------------------------
    # Visualization
    # -----------------------------------------------------------------------

    def _draw_graph(self, title: str):
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return
        _type_colors = {_INPUT: "lightgreen", _OUTPUT: "salmon"}
        node_colors = []
        for n in self.current_solution.nodes():
            ntype = self.current_solution.nodes[n].get("type", _INTERNAL)
            if ntype == _INTERNAL:
                role = self.current_solution.nodes[n].get("role", None)
                col = ("steelblue" if role == _REPRESSOR
                       else "orange" if role == _ACTIVATOR
                       else "lightblue")
            else:
                col = _type_colors.get(ntype, "grey")
            node_colors.append(col)
        edge_colors = ["dimgray"] * self.current_solution.number_of_edges()
        plt.figure(figsize=(5, 5))
        pos = nx.spring_layout(self.current_solution, seed=42)
        nx.draw(
            self.current_solution, pos,
            with_labels=True,
            node_color=node_colors,
            edge_color=edge_colors,
            node_size=400, font_size=8, arrows=True,
        )
        plt.title(title)
        plt.show()
