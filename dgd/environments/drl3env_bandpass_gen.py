"""
Band-pass filter environment.

The agent builds a genetic circuit whose steady-state output is HIGH only
when its input concentration falls in an intermediate range (low input →
low output, mid input → high output, high input → low output).

Scoring: log10(peak_output / max(output_at_min_input, output_at_max_input))
evaluated by sweeping the active input signal through its full concentration
range using Hill-function composition (no ODE — steady-state approximation).
The active input is swept over `n_sweep_points` log-spaced concentrations
between its `low` and `high` values; all other inputs are held at their `low`
value (off state).  If multiple inputs are wired, the one yielding the
highest band-pass score is used.

Circuits with directed cycles are rejected at the validity check (topological
sort is required for Hill composition).  Self-loops are therefore invalid.

Inherits all graph-building machinery (action space, masking, registry,
observation) from DRL3envGen and overrides only simulation/scoring and
validity logic.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import networkx as nx
from networkx.algorithms import weisfeiler_lehman_graph_hash

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dgd.environments.drl3env_loader_main_gen import (
    DRL3envGen,
    _INPUT, _INTERNAL, _OUTPUT,
    _strip_selfloop_isolates,
)
from dgd.utils.utils5 import propagate_signals_through_graph


# ---------------------------------------------------------------------------
# Band-pass scoring helpers
# ---------------------------------------------------------------------------

def _bandpass_wired_nodes(g: nx.DiGraph) -> set:
    """Return internal nodes reachable from at least one active (wired) input."""
    active_inputs = {
        n for n, d in g.nodes(data=True)
        if d.get("type") == _INPUT and g.out_degree(n) > 0
    }
    gate_nodes = {n for n, d in g.nodes(data=True) if d.get("type") == _INTERNAL}

    complete: set = set()
    for n in gate_nodes:
        attrs = g.nodes[n]
        if (("ymina" in attrs or "ymin" in attrs)
                and ("ymaxa" in attrs or "ymax" in attrs)
                and ("Ka" in attrs or "K" in attrs)
                and "n" in attrs):
            complete.add(n)

    reachable: set = set()
    changed = True
    while changed:
        changed = False
        for n in complete:
            if n not in reachable:
                if any(pred in (active_inputs | reachable)
                       for pred in g.predecessors(n)):
                    reachable.add(n)
                    changed = True
    return reachable


def _score_one_input(g: nx.DiGraph, sweep_node: int, all_input_nodes: list,
                     n_sweep_points: int,
                     composition: str = "sum_before_hill",
                     input_scale: float = 1.0,
                     output_scale: float = 0.4) -> float:
    """
    Evaluate band-pass quality for a single swept input node.

    Sweeps `sweep_node` from its low to high concentration; all other
    input nodes are fixed at their low value.  Returns log10(peak / edge_max)
    where edge_max = max(output at min concentration, output at max concentration).
    The score is continuous down to 0.0 (fold_change == 1, no peak at all);
    it is not floored at the registry's 2x acceptance threshold, so partial
    band-pass shapes below that bar still produce a nonzero, informative
    reward. Returns 0.0 if the circuit fails to simulate or produces no
    measurable output.

    ``composition`` selects how multi-input gates combine their upstream
    regulators (see `propagate_signals_through_graph`): "sum_before_hill"
    (default, one shared promoter) or "sum_after_hill" (model A, two
    independent promoters).

    ``input_scale`` multiplies the swept concentration before it is fed to
    `propagate_signals_through_graph` (default 1.0, no change). Scaling the
    input this way is mathematically equivalent to rescaling every input-
    binding part's Ka by 1/input_scale (the Hill function only depends on
    x/Ka), so it reproduces a Ka recalibration without editing the parts
    JSON -- see the aTc calibration test in
    scripts/bandpass/plot_bandpass_ka_calibration_test.py.

    ``output_scale`` is forwarded to `propagate_signals_through_graph`
    (default 0.4, matching its historical hardcoded constant). Note this
    has NO effect on the returned score: fold_change = peak/edge_max is a
    ratio of two outputs from the same call, so any positive multiplicative
    output_scale cancels out algebraically. It is threaded through purely so
    every simulation call in this environment can be run under the same
    output calibration used elsewhere (e.g. the amplitude-matched
    calibration in the rank #1/#2 experimental-overlay plots), not because
    it changes training.
    """
    sweep_data = g.nodes[sweep_node]
    low  = float(sweep_data.get("low",  0.01))
    high = float(sweep_data.get("high", 10.0))

    fixed_bg = {
        n: float(g.nodes[n].get("low", 0.01))
        for n in all_input_nodes if n != sweep_node
    }

    x_vals = np.logspace(
        np.log10(max(low,  1e-6)),
        np.log10(max(high, 1e-5)),
        n_sweep_points,
    )

    out_node = next(
        n for n, d in g.nodes(data=True) if d.get("type") == _OUTPUT
    )
    output_vals = []
    try:
        for x in x_vals:
            signals = {sweep_node: x * input_scale}
            signals.update(fixed_bg)
            result = propagate_signals_through_graph(g, signals, composition=composition,
                                                       output_scale=output_scale)
            output_vals.append(float(result.get(out_node, 0.0)))
    except Exception:
        return 0.0

    output_vals = np.array(output_vals)
    peak     = float(output_vals.max())
    edge_max = float(max(output_vals[0], output_vals[-1]))

    if peak < 1e-9:
        return 0.0
    edge_max = max(edge_max, 1e-12)

    fold_change = peak / edge_max
    return float(np.log10(fold_change))


def _simulate_bandpass_graph(g: nx.DiGraph, n_sweep_points: int = 50,
                              composition: str = "sum_before_hill",
                              input_scale: float = 1.0,
                              output_scale: float = 0.4) -> float:
    """
    Score the circuit for band-pass filter quality.

    Checks acyclicity, then sweeps each wired input and returns the best
    band-pass score across all of them.  Returns 0.0 on failure or if no
    input shows band-pass behaviour.

    ``composition`` selects how multi-input gates combine their upstream
    regulators: "sum_before_hill" (default, one shared promoter) or
    "sum_after_hill" (model A, two independent promoters).

    ``input_scale`` and ``output_scale`` are forwarded to `_score_one_input`
    (defaults 1.0 and 0.4, i.e. no change from historical behavior) -- see
    its docstring.
    """
    input_nodes = [n for n, d in g.nodes(data=True) if d.get("type") == _INPUT]
    output_nodes = [n for n, d in g.nodes(data=True) if d.get("type") == _OUTPUT]

    if not input_nodes or not output_nodes:
        return 0.0

    if not nx.is_directed_acyclic_graph(g):
        return 0.0

    active_inputs = [n for n in input_nodes if g.out_degree(n) > 0]
    if not active_inputs:
        return 0.0

    best = 0.0
    for node in active_inputs:
        s = _score_one_input(g, node, input_nodes, n_sweep_points, composition,
                              input_scale=input_scale, output_scale=output_scale)
        if s > best:
            best = s
    return best


def _compute_bandpass_hash(g: nx.DiGraph) -> str:
    """Hash the topology relevant to band-pass evaluation."""
    input_nodes  = {n for n, d in g.nodes(data=True) if d.get("type") == _INPUT}
    output_nodes = {n for n, d in g.nodes(data=True) if d.get("type") == _OUTPUT}
    wired = _bandpass_wired_nodes(g)
    relevant = input_nodes | wired | output_nodes
    tmp = g.subgraph(relevant).copy()
    for node in tmp.nodes:
        tmp.nodes[node]["_hash_key"] = (
            tmp.nodes[node].get("type", _INTERNAL)
            + "_" + tmp.nodes[node].get("role", "")
        )
    return weisfeiler_lehman_graph_hash(
        tmp, node_attr="_hash_key", iterations=30, digest_size=16
    )


def _graph_fulfills_bandpass_criteria(_g: nx.DiGraph, score: float,
                                       threshold: float = 0.3) -> bool:
    """
    Accept circuits scoring above `threshold` (default 0.3, i.e. log10(2) —
    at least ~2x peak-to-edge fold change).

    The default was calibrated against the "sum_before_hill" composition
    rule. Under "sum_after_hill" (model A), even experimentally-validated
    real circuits (e.g. B#2, score ~0.101) score well below 0.3, since two
    independent promoters produce a much weaker fold-change than one shared
    promoter for the same parts. Pass a lower `threshold` when training with
    composition="sum_after_hill" so such circuits can still register.
    """
    return score > threshold


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class DRL3envBandpass(DRL3envGen):
    """
    Band-pass filter variant of DRL3envGen.

    Uses Hill-function composition to evaluate the steady-state output as the
    active input concentration is swept continuously from low to high.
    Rewards circuits that produce high output only in an intermediate
    concentration range.  All graph-building mechanics are inherited; only
    simulation, validity, and registry hashing are overridden.

    Directed cycles (including self-loops) are invalid because topological
    sort is required for Hill-function composition.

    ``inputs_path`` is required.

    Parameters
    ----------
    composition : str
        How multi-input gates combine their upstream regulators:
        "sum_before_hill" (default — one shared promoter, `y = hill(sum(x_i))`)
        or "sum_after_hill" (model A — two independent promoters,
        `y = sum(hill(x_i)) - (k-1)*ymin`). See `propagate_signals_through_graph`.
    bandpass_score_threshold : float
        Minimum score (log10 fold-change) for a circuit to be saved to the
        registry / counted as the global best (see
        `_graph_fulfills_bandpass_criteria`). Default 0.3 (~2x fold-change),
        calibrated for "sum_before_hill". Lower this for "sum_after_hill"
        runs — real circuits score much lower under that composition (e.g.
        B#2 scores ~0.101).
    input_scale : float
        Multiplies the swept input concentration before every simulation
        call (default 1.0, no change) -- see `_score_one_input`.
    output_scale : float
        Forwarded to `propagate_signals_through_graph` as its output-node
        multiplier (default 0.4, matching the historical hardcoded
        constant). Has no effect on the reward itself (a peak/edge ratio is
        invariant to any positive multiplicative output_scale); provided so
        every simulation call in this environment can be run under a
        different output calibration if needed.
    dense_reward : bool
        Both modes now simulate the graph at *every* step (not just the
        terminal one), so a good circuit found mid-episode is always
        registered even if later actions (e.g. mandatory extra edges under
        `all_wired`) degrade the final graph. They differ in *when* the
        agent is paid:
          - False (default): reward is withheld all episode and paid once,
            at the terminal step, equal to the *best* reward seen anywhere
            in the episode — not the reward of whichever graph happens to
            exist at the end. Mirrors the combinational-circuit env's
            energy-minimization pattern (`drl3env_loader6_main.py`): track
            a running best every step, convert it to a reward only at
            termination.
          - True: reward is paid incrementally, every step, equal to the
            improvement over the running best so far:
            `reward_t = max(0, score(t) - best_so_far)`.
        Per-step simulation is cheap for the static engine used here, but do
        not enable either mode on the ODE-based dynamic/fixed-duration
        variants without checking cost, since those simulate a full ODE
        trajectory per call.
    """

    def __init__(
        self,
        max_nodes: int,
        initial_graph=None,
        *,
        inputs_path: str | None = None,
        n_sweep_points: int = 50,
        composition: str = "sum_before_hill",
        bandpass_score_threshold: float = 0.3,
        dense_reward: bool = False,
        input_scale: float = 1.0,
        output_scale: float = 0.4,
        **kwargs,
    ):
        if not inputs_path:
            raise ValueError(
                "DRL3envBandpass requires inputs_path "
                "(input nodes define the sweep range)"
            )
        self.n_sweep_points = n_sweep_points
        self.composition = composition
        self.bandpass_score_threshold = bandpass_score_threshold
        self.dense_reward = dense_reward
        self.input_scale = input_scale
        self.output_scale = output_scale
        super().__init__(max_nodes, initial_graph, inputs_path=inputs_path, **kwargs)

    # -----------------------------------------------------------------------
    # Override: validity
    # -----------------------------------------------------------------------

    def _is_valid_graph(self) -> bool:
        """
        Valid for band-pass scoring when:
          - Graph is acyclic (DAG) — required for Hill-function composition
          - Output node has exactly 1 incoming edge from an internal node
          - That internal node has at least one predecessor (input or internal)
          - At least one internal node is directly driven by an input node
        """
        g = self.current_solution

        if not nx.is_directed_acyclic_graph(g):
            return False

        output_nodes = [
            n for n, d in g.nodes(data=True)
            if d.get("type") == _OUTPUT
        ]
        if not output_nodes:
            return False

        output_node = output_nodes[0]
        preds = list(g.predecessors(output_node))
        if len(preds) != 1:
            return False

        driver = preds[0]
        if g.nodes[driver].get("type") != _INTERNAL:
            return False

        driver_fed = any(
            g.nodes[p].get("type") in (_INPUT, _INTERNAL)
            for p in g.predecessors(driver)
        )
        if not driver_fed:
            return False

        input_nodes = {
            n for n, d in g.nodes(data=True)
            if d.get("type") == _INPUT
        }
        for n, d in g.nodes(data=True):
            if d.get("type") != _INTERNAL:
                continue
            if any(p in input_nodes for p in g.predecessors(n)):
                return True

        return False

    # -----------------------------------------------------------------------
    # Override: step (use band-pass simulator)
    # -----------------------------------------------------------------------

    def step(self, action: int):
        self.current_step_in_episode += 1
        done = self.current_step_in_episode >= self.max_steps

        if self.current_step_in_episode == 1:
            self._best_reward_in_episode = 0.0

        decoded = self._decode_action(action)

        if decoded[0] == "terminate":
            done = True
        elif decoded[0] == "add_node":
            self._apply_add_node(decoded[1], decoded[2])
        elif decoded[0] == "add_edge":
            _, src, tgt = decoded
            self._apply_add_edge(src, tgt)

        reward = 0.0
        if not self.dense_reward:
            # Score every step (like dense mode) so a good circuit found
            # mid-episode is never missed just because later mandatory
            # actions (e.g. all_wired) change the graph. Unlike dense mode,
            # no reward is paid out along the way — it's withheld and paid
            # in one lump sum at episode end, equal to the *best* reward
            # seen anywhere in the episode (not the reward of whichever
            # graph happens to exist at the final step). This mirrors the
            # combinational-circuit env's energy-minimization pattern
            # (drl3env_loader6_main.py): track a running best every step,
            # only convert it into a reward at termination.
            #
            # `_compute_reward` is invoked here, immediately, against the
            # graph that produced `sim_result` — not deferred to episode
            # end — because subclass overrides (e.g.
            # DRL3envBandpassEdgesOnlyAllWired._compute_reward) gate on
            # `self.current_solution`'s current wiring; evaluating it later
            # against a different (final) graph would silently apply the
            # wrong graph's gate to this score.
            if self._is_valid_graph():
                sim_result = _simulate_bandpass_graph(
                    self.current_solution, self.n_sweep_points, self.composition,
                    input_scale=self.input_scale, output_scale=self.output_scale,
                )
                if done:
                    self._sim_result_this_episode = sim_result
                if sim_result > self._best_sim_result_in_episode:
                    self._best_sim_result_in_episode = sim_result
                    self._best_graph_in_episode = self.current_solution.copy()
                self._best_sim_result_in_worker = max(
                    self._best_sim_result_in_worker, sim_result
                )
                self._maybe_save_to_registry(sim_result)
                step_reward = self._compute_reward(sim_result)
                if step_reward > self._best_reward_in_episode:
                    self._best_reward_in_episode = step_reward
            elif done:
                self._sim_result_this_episode = None

            if done:
                reward = self._best_reward_in_episode
        else:
            # Dense mode: score every step; reward only the improvement over
            # the episode's running best (0.0 on no improvement or an
            # invalid intermediate graph). Registry save is attempted on
            # every valid step (not gated on beating the running best) —
            # `_maybe_save_to_registry` has its own threshold/dedup gating,
            # and a fully-wired passing circuit can have a lower raw score
            # than an earlier not-fully-wired dead-end state, which must not
            # suppress it from ever being registered.
            if self._is_valid_graph():
                sim_result = _simulate_bandpass_graph(
                    self.current_solution, self.n_sweep_points, self.composition,
                    input_scale=self.input_scale, output_scale=self.output_scale,
                )
                if done:
                    self._sim_result_this_episode = sim_result
                self._maybe_save_to_registry(sim_result)
                if sim_result > self._best_sim_result_in_episode:
                    prev_best = self._best_sim_result_in_episode
                    prev_reward = (
                        self._compute_reward(prev_best)
                        if prev_best > float("-inf") else 0.0
                    )
                    self._best_sim_result_in_episode = sim_result
                    self._best_graph_in_episode = self.current_solution.copy()
                    self._best_sim_result_in_worker = max(
                        self._best_sim_result_in_worker, sim_result
                    )
                    reward = max(0.0, self._compute_reward(sim_result) - prev_reward)
            elif done:
                self._sim_result_this_episode = None

        if done:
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

    # -----------------------------------------------------------------------
    # Override: registry (band-pass hash + band-pass criteria)
    # -----------------------------------------------------------------------

    def populate_registry_with_base_graph(self):
        if self._shared_registry is None:
            return
        with self._registry_lock:
            if len(self._shared_registry):
                return
            sim_result = _simulate_bandpass_graph(
                self._base_graph, self.n_sweep_points, self.composition,
                input_scale=self.input_scale, output_scale=self.output_scale,
            )
            if _graph_fulfills_bandpass_criteria(
                self._base_graph, sim_result, self.bandpass_score_threshold
            ):
                h = _compute_bandpass_hash(self._base_graph)
                self._shared_registry[h] = [(self._base_graph.copy(), sim_result)]
                self._update_global_best(sim_result)

    def _maybe_save_to_registry(self, sim_result: float):
        if self._shared_registry is None or self._registry_read_only:
            return
        if not _graph_fulfills_bandpass_criteria(
            self.current_solution, sim_result, self.bandpass_score_threshold
        ):
            return

        with self._registry_lock:
            if (
                self._max_registry_size is not None
                and len(self._shared_registry) >= self._max_registry_size
            ):
                return

            h      = _compute_bandpass_hash(self.current_solution)
            bucket = self._shared_registry.setdefault(h, [])
            clean  = _strip_selfloop_isolates(self.current_solution)

            if self.strict_iso_check:
                already = any(
                    nx.is_isomorphic(
                        clean, g,
                        node_match=lambda a, b: (
                            a.get("type") == b.get("type")
                            and a.get("role") == b.get("role")
                        ),
                    )
                    for g, _ in bucket
                )
                if not already:
                    bucket.append((clean, sim_result))
                    self._shared_registry[h] = bucket
                    self._update_global_best(sim_result)
            else:
                if not bucket:
                    bucket.append((clean, sim_result))
                    self._shared_registry[h] = bucket
                    self._update_global_best(sim_result)

            if self.log_info:
                total = sum(len(b) for b in self._shared_registry.values())
                print(f"  registry size = {total}")
