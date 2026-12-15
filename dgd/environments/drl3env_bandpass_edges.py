"""
Band-pass filter environment — edges-only variant.

At the start of every episode, n_gates internal nodes are pre-placed with
randomly-sampled (non-duplicate) parts drawn from the parts library.
The agent's only job is to wire them: it can only add edges and terminate.
All add_node actions are masked out.

This dramatically shrinks the effective action space and removes the need to
simultaneously discover the right number of gates AND the right topology.

Optional registry-seeded resets
-------------------------------
By default every episode draws a fresh set of random distinct gate parts, so
the shared solutions registry is written but never read back. With
``registry_resample_prob > 0`` a fraction of episodes instead pre-place the
gates with the *part set* of a random passing circuit already in the registry
(same edges-only task — the agent still wires from scratch). This is purely a
non-uniform prior over which gate-part triples the policy practises on; it
falls back to random placement while the registry is still empty (cold start)
or if the picked entry does not have exactly ``n_gates`` parted nodes.
``registry_resample_keep_edges`` optionally re-adds a random subset of the
seed topology's edges as well, so the agent starts partly wired.
"""
from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dgd.environments.drl3env_loader_main_gen import _INTERNAL, _OUTPUT, _REPRESSOR
from dgd.environments.drl3env_bandpass_gen import DRL3envBandpass


class DRL3envBandpassEdgesOnly(DRL3envBandpass):
    """
    Band-pass environment where the agent only adds edges.

    At each reset, n_gates internal nodes are pre-placed with randomly-sampled
    (non-repeating) parts.  The add_node portion of the action space is fully
    masked so the agent cannot alter the node set — it only wires them.

    Parameters
    ----------
    n_gates : int
        Number of internal nodes pre-placed each episode (default 3).
    All other parameters forwarded to DRL3envBandpass / DRL3envGen.
    """

    def __init__(self, max_nodes: int, initial_graph=None, *,
                 n_gates: int = 3,
                 registry_resample_prob: float = 0.0,
                 registry_resample_keep_edges: float = 0.0,
                 **kwargs):
        self.n_gates = n_gates
        self.registry_resample_prob = float(registry_resample_prob)
        self.registry_resample_keep_edges = float(registry_resample_keep_edges)
        super().__init__(max_nodes, initial_graph, **kwargs)

    # ------------------------------------------------------------------
    # Override reset: start from base graph + pre-placed internal nodes
    # ------------------------------------------------------------------

    def _maybe_pick_registry_seed(self):
        """Return a random passing circuit from the shared registry whose gate
        part set should be reused this episode, or None to fall back to random
        part placement (registry disabled / cold start / draw not taken)."""
        if (self.registry_resample_prob <= 0.0
                or getattr(self, "_shared_registry", None) is None):
            return None
        if self.np_random.random() >= self.registry_resample_prob:
            return None

        lock = getattr(self, "_registry_lock", None)
        if lock is not None:
            with lock:
                buckets = list(self._shared_registry.values())
        else:
            buckets = list(self._shared_registry.values())

        items = [g for bucket in buckets for (g, _score) in bucket]
        if not items:
            return None
        return items[int(self.np_random.integers(len(items)))]

    def reset(self, *, seed=None, options=None):
        # Call gymnasium reset to set the RNG seed, then do base-class
        # bookkeeping.
        import gymnasium as gym
        gym.Env.reset(self, seed=seed, options=options)

        self.current_step_in_episode     = 0
        self._sim_result_this_episode    = None
        self._best_sim_result_in_episode = float("-inf")
        self._best_graph_in_episode      = None

        # Start from the fixed base graph (inputs + output, no internal nodes)
        self.current_solution = self._base_graph.copy()

        want = min(self.n_gates, self.num_parts) if self.num_parts > 0 else 0
        placed_from_seed = False

        # Optionally reuse the gate part set of a random registry topology.
        seed_graph = self._maybe_pick_registry_seed()
        if seed_graph is not None and want > 0:
            seed_internal = sorted(
                n for n, d in seed_graph.nodes(data=True)
                if d.get("type") == _INTERNAL and "_part_idx" in d
            )
            if len(seed_internal) == want:
                for n in seed_internal:
                    d = seed_graph.nodes[n]
                    self._apply_add_node(part_idx=int(d["_part_idx"]),
                                         role=d.get("role", _REPRESSOR))
                # Same base graph + same n_gates => the i-th gate always gets
                # the same node id, so the seed's node ids line up with the
                # freshly placed ones and its edges can be re-added directly.
                if (self.registry_resample_keep_edges > 0.0
                        and set(seed_graph.nodes())
                        == set(self.current_solution.nodes())):
                    for u, v in seed_graph.edges():
                        if self.np_random.random() < self.registry_resample_keep_edges:
                            self._apply_add_edge(int(u), int(v))
                placed_from_seed = True

        # Default: pre-place n_gates internal nodes with random distinct parts.
        if not placed_from_seed and want > 0:
            part_indices = self.np_random.choice(
                self.num_parts, size=want, replace=False
            )
            for pi in part_indices:
                self._apply_add_node(part_idx=int(pi), role=_REPRESSOR)

        return self._build_obs(), {}

    # ------------------------------------------------------------------
    # Override action_masks: mask all add_node actions
    # ------------------------------------------------------------------

    def action_masks(self) -> np.ndarray:
        mask = super().action_masks()
        # add_node actions occupy indices 1 .. _edge_start - 1
        mask[1:self._edge_start] = False
        return mask


class DRL3envBandpassEdgesOnlyAllWired(DRL3envBandpassEdgesOnly):
    """
    Edges-only band-pass environment that only rewards circuits where every
    pre-placed internal gate has a directed path to the output node.

    This forces the agent to wire all n_gates into the functional circuit
    rather than leaving some as dead-ends.  Dead-end gates receive signal but
    their output protein never reaches the output node, so they contribute
    nothing to the band-pass response.  Here the reward is zeroed out whenever
    any gate is a dead-end, pushing the agent to discover topologies where all
    gates are part of the functional path.
    """

    def _all_gates_functional(self) -> bool:
        """Return True iff every internal node can reach the output node."""
        g = self.current_solution
        out_nodes = [n for n, d in g.nodes(data=True) if d.get("type") == _OUTPUT]
        if not out_nodes:
            return False
        out_node  = out_nodes[0]
        ancestors = nx.ancestors(g, out_node)
        internal  = [n for n, d in g.nodes(data=True) if d.get("type") == _INTERNAL]
        return bool(internal) and all(n in ancestors for n in internal)

    def _compute_reward(self, sim_result: float) -> float:
        if not self._all_gates_functional():
            return 0.0
        return super()._compute_reward(sim_result)

    def _maybe_save_to_registry(self, sim_result: float):
        if not self._all_gates_functional():
            return
        super()._maybe_save_to_registry(sim_result)
