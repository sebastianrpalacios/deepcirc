from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
import torch as th
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dgd.environments.drl3env_loader_main_gen import (
    _INPUT, _INTERNAL, _OUTPUT, _REPRESSOR,
    _load_parts, _load_inputs,
)
from dgd.environments.drl3env_bandpass_gen import _compute_bandpass_hash
from dgd.environments.drl3env_bandpass_edges import (
    DRL3envBandpassEdgesOnly,
    DRL3envBandpassEdgesOnlyAllWired,
)
from dgd.models.GAT_and_MLP_feature_extractor_with_scalars import GAT

policy_kwargs = dict(
    features_extractor_class=GAT,
    features_extractor_kwargs=dict(features_dim=128),
    net_arch=dict(pi=[100, 100, 100, 100, 100], vf=[100, 100, 100, 100, 100]),
)

_REPO_ROOT  = Path(__file__).resolve().parents[2]
_PARTS_PATH = str(_REPO_ROOT / "dgd" / "data" / "parts_PhlF_P2.json")


def _make_initial_graph(inputs_path: str) -> nx.DiGraph:
    data  = _load_inputs(inputs_path)
    order = data.get("order", sorted(data["inputs"].keys()))
    g = nx.DiGraph()
    for new_id, key in enumerate(order):
        k = str(key)
        g.add_node(
            new_id,
            type=_INPUT,
            name=data["names"][k],
            low=float(data["inputs"][k]["low"]),
            high=float(data["inputs"][k]["high"]),
        )
    g.add_node(len(order), type=_OUTPUT)
    return g


class PerEnvReturnCallback(BaseCallback):
    def __init__(self, gamma: float, *, record_every_ep: int = 1,
                 dump_every_steps: int = 2_000, verbose: int = 0):
        super().__init__(verbose)
        self.gamma            = gamma
        self.record_every_ep  = record_every_ep
        self.dump_every_steps = dump_every_steps

    def _on_training_start(self) -> None:
        n = self.model.get_env().num_envs
        self._running      = np.zeros(n, dtype=np.float32)
        self._running_disc = np.zeros(n, dtype=np.float32)
        self._gamma_pow    = np.ones(n,  dtype=np.float32)
        self._ep_counts    = [0] * n
        self.episode_returns = [[] for _ in range(n)]

    def _on_step(self) -> bool:
        rewards = self.locals["rewards"]
        dones   = self.locals["dones"]
        self._running      += rewards
        self._running_disc += self._gamma_pow * rewards
        self._gamma_pow    *= self.gamma
        for i, done in enumerate(dones):
            if done:
                self.episode_returns[i].append(self._running[i].item())
                if self._ep_counts[i] % self.record_every_ep == 0:
                    self.logger.record(f"env{i}/episode_return",
                                       self._running[i].item())
                    self.logger.record(f"env{i}/episode_return_disc",
                                       self._running_disc[i].item())
                self._running[i]      = 0.0
                self._running_disc[i] = 0.0
                self._gamma_pow[i]    = 1.0
                self._ep_counts[i]   += 1
        if self.num_timesteps % self.dump_every_steps == 0:
            self.logger.dump(self.num_timesteps)
        return True


class BestScoreCallback(BaseCallback):
    def __init__(self, shared_best):
        super().__init__()
        self.shared_best = shared_best

    def _on_training_start(self) -> None:
        self.logger.record("custom/best_bandpass_score", 0.0)
        self.logger.dump(0)

    def _on_step(self) -> bool:
        if self.shared_best is not None:
            self.logger.record("custom/best_bandpass_score",
                               float(self.shared_best.value))
        return True


class PeriodicRegistryCallback(BaseCallback):
    def __init__(self, shared_registry, output_folder: str,
                 every_n_steps: int = 32_000):
        super().__init__()
        self.shared_registry = shared_registry
        self.output_folder   = Path(output_folder)
        self.every_n_steps   = every_n_steps

    def _on_step(self) -> bool:
        if (self.shared_registry is not None
                and self.num_timesteps % self.every_n_steps == 0):
            import pickle
            snap = dict(self.shared_registry)
            fname = self.output_folder / f"registry_{self.num_timesteps:_}.pkl"
            with open(fname, "wb") as f:
                pickle.dump(snap, f)
        return True


if __name__ == "__main__":
    t_total_start = time.perf_counter()

    parser = argparse.ArgumentParser(
        description="Train band-pass filter agent — edges only"
    )
    parser.add_argument("--inputs_path",     type=str,   required=True)
    parser.add_argument("--parts_path",      type=str,   default=None)
    parser.add_argument("--n_gates",         type=int,   default=3,
                        help="Internal nodes pre-placed each episode")
    parser.add_argument("--max_nodes",       type=int,   default=None,
                        help="Total node slots (default: n_gates + n_inputs + 1)")
    parser.add_argument("--max_steps",       type=int,   default=20)
    parser.add_argument("--n_envs",          type=int,   default=80)
    parser.add_argument("--n_steps",         type=int,   default=40)
    parser.add_argument("--n_epochs",        type=int,   default=4)
    parser.add_argument("--batch_size",      type=int,   default=160)
    parser.add_argument("--total_timesteps", type=int,   default=1_000_000)
    parser.add_argument("--learning_rate",   type=float, default=3e-4)
    parser.add_argument("--entropy_coef",    type=float, default=0.01)
    parser.add_argument("--max_grad_norm",   type=float, default=0.5)
    parser.add_argument("--discount",        type=float, default=0.99)
    parser.add_argument("--global_seed",     type=int,   default=None)
    parser.add_argument("--output_folder",   type=str,   default="runs/bandpass_edges")
    parser.add_argument("--n_sweep_points",  type=int,   default=50)
    parser.add_argument("--composition",     type=str,   default="sum_after_hill",
                        choices=["sum_before_hill", "sum_after_hill"],
                        help="Gate composition rule (see propagate_signals_through_graph)")
    parser.add_argument("--bandpass_score_threshold", type=float, default=0.05,
                        help="Min score to save a circuit to the registry / count "
                             "as global best. Default 0.05 is calibrated for "
                             "sum_after_hill (e.g. real circuit B#2 scores only "
                             "~0.101 under that composition); raise it towards 0.3 "
                             "(~2x fold-change) for sum_before_hill runs.")
    parser.add_argument("--use_registry",      action="store_true", default=False)
    parser.add_argument("--checkpoints",       action="store_true", default=False)
    parser.add_argument("--periodic_registry", action="store_true", default=False)
    parser.add_argument("--all_wired",         action="store_true", default=False,
                        help="Only reward/save circuits where every gate has a path to the output")
    parser.add_argument("--input_scale",     type=float, default=1.0,
                        help="Multiplies the swept input concentration before every "
                             "simulation call (default 1.0, no change). Equivalent to "
                             "rescaling every input-binding part's Ka by 1/input_scale, "
                             "without touching the parts JSON -- see the aTc calibration "
                             "test in scripts/bandpass/plot_bandpass_ka_calibration_test.py.")
    parser.add_argument("--output_scale",    type=float, default=0.4,
                        help="Multiplies the output node's signal in every simulation call "
                             "(default 0.4, matching the historical hardcoded constant in "
                             "propagate_signals_through_graph). Has NO effect on training: "
                             "the reward is a peak/edge ratio, invariant to any positive "
                             "multiplicative output_scale. Provided so training can be run "
                             "under a different output calibration for consistency with "
                             "other analysis (e.g. the amplitude-matched experimental-"
                             "overlay calibration), not because it changes learned circuits.")
    parser.add_argument("--dense_reward",      action="store_true", default=False,
                        help="Score every step (not just the terminal one) and reward "
                             "only the improvement over the episode's running-best score. "
                             "Also registers a new episode-best the moment it's found, "
                             "instead of only at episode end. Helps when the terminal-only "
                             "reward is too sparse for the value function to learn from "
                             "(e.g. sum_after_hill, where most random circuits score 0).")
    parser.add_argument("--registry_resample_prob", type=float, default=0.0,
                        help="Per-episode probability that the edges-only env pre-places "
                             "its gates with the part set of a random passing circuit "
                             "already in the shared registry, instead of a fresh random "
                             "distinct-part draw. 0.0 (default) reproduces the original "
                             "write-only-registry behaviour. Requires --use_registry; "
                             "silently falls back to random placement while the registry "
                             "is still empty (cold start).")
    parser.add_argument("--registry_resample_keep_edges", type=float, default=0.0,
                        help="When an episode is registry-seeded (see "
                             "--registry_resample_prob), also re-add each edge of that "
                             "circuit's topology with this probability, so the agent "
                             "starts partly wired. 0.0 (default) = parts only, wire from "
                             "scratch.")

    args = parser.parse_args()

    if args.global_seed is None:
        args.global_seed = int.from_bytes(os.urandom(4), "little")
    random.seed(args.global_seed)
    np.random.seed(args.global_seed)
    th.manual_seed(args.global_seed)
    print(f"Seed: {args.global_seed}")

    Path(args.output_folder).mkdir(parents=True, exist_ok=True)

    parts_path  = args.parts_path if args.parts_path else _PARTS_PATH
    inputs_path = args.inputs_path
    print(f"Inputs:        {inputs_path}")
    print(f"Parts:         {parts_path}")
    print(f"n_gates:       {args.n_gates}")
    print(f"Sweep points:  {args.n_sweep_points}")
    print(f"Composition:   {args.composition}")
    print(f"Input scale:   {args.input_scale}")
    print(f"Output scale:  {args.output_scale}")
    print(f"Score thresh:  {args.bandpass_score_threshold}")
    print(f"Dense reward:  {args.dense_reward}")
    print(f"Reg resample:  prob={args.registry_resample_prob} "
          f"keep_edges={args.registry_resample_keep_edges}")

    initial_graph = _make_initial_graph(inputs_path)
    n_inputs = sum(1 for _, d in initial_graph.nodes(data=True)
                   if d.get("type") == _INPUT)

    max_nodes = args.max_nodes or (n_inputs + 1 + args.n_gates)
    print(f"max_nodes:     {max_nodes}  ({n_inputs} inputs + 1 output + {args.n_gates} gates)")

    if args.use_registry:
        manager           = multiprocessing.Manager()
        shared_registry   = manager.dict()
        registry_lock     = manager.Lock()
        shared_best       = manager.Value("d", 0.0)
        shared_best_graph = manager.dict()
        print("Registry enabled")
    else:
        shared_registry = registry_lock = shared_best = shared_best_graph = None
        print("Registry disabled")

    env_cls = DRL3envBandpassEdgesOnlyAllWired if args.all_wired else DRL3envBandpassEdgesOnly

    def make_env(read_only: bool = False):
        return env_cls(
            max_nodes=max_nodes,
            initial_graph=initial_graph,
            n_gates=args.n_gates,
            registry_resample_prob=args.registry_resample_prob,
            registry_resample_keep_edges=args.registry_resample_keep_edges,
            inputs_path=inputs_path,
            n_sweep_points=args.n_sweep_points,
            composition=args.composition,
            bandpass_score_threshold=args.bandpass_score_threshold,
            dense_reward=args.dense_reward,
            input_scale=args.input_scale,
            output_scale=args.output_scale,
            roles=(_REPRESSOR,),
            parts_path=parts_path,
            shared_registry=shared_registry,
            registry_lock=registry_lock,
            best_sim_result_across_workers=shared_best,
            best_graph_across_workers=shared_best_graph,
            registry_read_only=read_only,
            max_steps=args.max_steps,
            show_plots=False,
            log_info=False,
        )

    def make_train_env():
        return make_env(read_only=False)

    print(f"Creating {args.n_envs} parallel environments …")
    vec_env = make_vec_env(
        make_train_env,
        n_envs=args.n_envs,
        vec_env_cls=SubprocVecEnv,
        seed=args.global_seed,
    )

    print("Initialising model …")
    model = MaskablePPO(
        "MultiInputPolicy",
        vec_env,
        verbose=0,
        n_steps=args.n_steps,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        ent_coef=args.entropy_coef,
        max_grad_norm=args.max_grad_norm,
        gamma=args.discount,
        seed=args.global_seed,
        policy_kwargs=policy_kwargs,
    )

    logger = configure(str(args.output_folder), ["stdout", "csv", "tensorboard"])
    model.set_logger(logger)

    callbacks = [PerEnvReturnCallback(gamma=args.discount)]
    if shared_best is not None:
        callbacks.append(BestScoreCallback(shared_best))
    if args.checkpoints:
        callbacks.append(CheckpointCallback(
            save_freq=max(50_000 // args.n_envs, 1),
            save_path=str(Path(args.output_folder) / "checkpoints"),
            name_prefix="model",
        ))
    if args.periodic_registry and shared_registry is not None:
        callbacks.append(PeriodicRegistryCallback(
            shared_registry, args.output_folder
        ))

    print(f"Logging to {args.output_folder}")
    print("Training …")
    t_train_start = time.perf_counter()

    from rich.progress import Progress, BarColumn, TimeElapsedColumn, TimeRemainingColumn
    with Progress(
        "[progress.description]{task.description}",
        BarColumn(),
        "[progress.percentage]{task.percentage:>3.0f}%",
        TimeElapsedColumn(), "<", TimeRemainingColumn(),
        "·", "[bold]{task.completed:,}[/bold]/{task.total:,}",
        refresh_per_second=0.2,
    ) as progress:
        task = progress.add_task("Training", total=args.total_timesteps)

        class _ProgressCallback(BaseCallback):
            def _on_step(self):
                progress.update(task, completed=self.num_timesteps)
                return True

        callbacks.append(_ProgressCallback())
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=CallbackList(callbacks),
            reset_num_timesteps=True,
        )

    t_train_end = time.perf_counter()
    train_elapsed = t_train_end - t_train_start
    h, rem = divmod(int(train_elapsed), 3600)
    m, s   = divmod(rem, 60)

    model_path = Path(args.output_folder) / "trained_model"
    model.save(str(model_path))
    print(f"Model saved → {model_path}")

    if shared_registry is not None:
        import pickle
        reg_path = Path(args.output_folder) / "final_registry.pkl"
        with open(reg_path, "wb") as f:
            pickle.dump(dict(shared_registry), f)
        print(f"Final registry saved → {reg_path}  ({len(shared_registry)} graphs)")

    print(f"Training time : {h}h {m}m {s}s")

    meta = {
        "script":        str(Path(__file__).resolve()),
        "timestamp":     datetime.now().isoformat(),
        "args":          vars(args),
        "max_nodes":     max_nodes,
        "training_time": train_elapsed,
        "platform":      platform.node(),
    }
    with open(Path(args.output_folder) / "run_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata saved → {Path(args.output_folder) / 'run_meta.json'}")
