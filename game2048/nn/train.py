"""Afterstate Double-TD training pipeline and CLI for 2048."""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import random
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

from ..engine import Game2048
from .agent import AfterstateAgent, compute_legal_afterstates
from .config import PRESETS, ModelConfig, TrainConfig, get_preset
from .model import Board2048Net
from .replay import ReplayBuffer, TransitionBatch
from .symmetry import random_d4_augment_torch

try:
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised in stdlib-only envs
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _require_torch() -> Any:
    if not _HAS_TORCH:
        raise ImportError(
            "PyTorch is required for game2048.nn training. "
            "Install with: pip install -e '.[train]'"
        )
    return torch


def select_device(device: str = "auto") -> Any:
    """Resolve 'auto' -> cuda -> mps -> cpu, or return an explicit torch.device."""
    t = _require_torch()
    if device == "auto":
        if t.cuda.is_available():
            return t.device("cuda")
        if hasattr(t.backends, "mps") and t.backends.mps.is_available():
            return t.device("mps")
        return t.device("cpu")
    return t.device(device)


class Trainer:
    """Vectorized Afterstate Double-TD trainer with D4 augmentation and Polyak EMA."""

    def __init__(self, model_config: ModelConfig, train_config: TrainConfig) -> None:
        t = _require_torch()
        self.model_config = model_config
        self.train_config = train_config
        self.device = select_device(train_config.device)

        random.seed(train_config.seed)
        t.manual_seed(train_config.seed)
        if t.cuda.is_available():
            t.cuda.manual_seed_all(train_config.seed)

        self.py_rng = random.Random(train_config.seed)
        self.online_net = Board2048Net(model_config).to(self.device)
        self.target_net = copy.deepcopy(self.online_net).to(self.device)
        self.target_net.eval()
        for param in self.target_net.parameters():
            param.requires_grad_(False)

        self.optimizer = t.optim.AdamW(
            self.online_net.parameters(),
            lr=train_config.lr,
            weight_decay=train_config.weight_decay,
        )

        approx_updates = max(
            1,
            (
                max(0, train_config.total_env_steps - train_config.warmup_steps)
                // train_config.train_every_env_steps
            )
            * train_config.updates_per_step,
        )
        self.scheduler = t.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=approx_updates,
            eta_min=train_config.min_lr,
        )

        self.buffer = ReplayBuffer(train_config.replay_capacity, size=model_config.size)
        self.agent = AfterstateAgent(
            model=self.online_net,
            device=self.device,
            gamma=train_config.gamma,
            reward_scale=train_config.reward_scale,
        )

        self.envs = [
            Game2048(
                size=model_config.size,
                seed=self.py_rng.randrange(0, 2**32),
                keep_playing=True,
            )
            for _ in range(train_config.num_envs)
        ]
        self._env_ep_steps = [0] * train_config.num_envs
        self.env_steps = 0
        self.num_updates = 0
        self.best_eval_score = float("-inf")
        self._recent_scores: deque[int] = deque(maxlen=100)
        self._recent_greedy_scores: deque[int] = deque(maxlen=100)
        self._recent_max_tiles: deque[int] = deque(maxlen=100)
        self._zero_after = [
            [[0] * model_config.size for _ in range(model_config.size)] for _ in range(4)
        ]

        self.save_dir = Path(train_config.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.save_dir / "metrics.jsonl"

    def epsilon_for_step(self, env_step: int) -> float:
        """Linearly anneal exploration epsilon from eps_start to eps_end."""
        cfg = self.train_config
        progress = min(1.0, max(0.0, env_step / float(cfg.eps_decay_steps)))
        return cfg.eps_start + (cfg.eps_end - cfg.eps_start) * progress

    def epsilons_for_step(self, env_step: int) -> list[float]:
        """Return per-env exploration epsilons (stratified when enabled)."""
        eps_max = self.epsilon_for_step(env_step)
        cfg = self.train_config
        if not cfg.stratified_eps or cfg.num_envs < 4:
            return [eps_max] * cfg.num_envs
        num_greedy = max(1, cfg.num_envs // 4)
        num_explore = cfg.num_envs - num_greedy
        epsilons = [0.0] * num_greedy
        if num_explore == 1:
            epsilons.append(eps_max)
        else:
            low = min(cfg.eps_end, eps_max)
            step = (eps_max - low) / float(num_explore - 1)
            for idx in range(num_explore):
                epsilons.append(low + step * idx)
        return epsilons

    def _autocast_ctx(self) -> Any:
        t = _require_torch()
        # Benchmark on Apple M4 MPS showed float32 is ~1.9x faster than bfloat16 autocast
        # for 4x4 conv/GroupNorm networks, so automatic bfloat16 AMP targets CUDA only.
        if self.train_config.use_amp and self.device.type == "cuda":
            return t.amp.autocast(device_type="cuda", dtype=t.bfloat16)
        return contextlib.nullcontext()

    def compute_td_loss(self, batch: TransitionBatch) -> Any:
        """Compute NaN-safe Double-TD (or standard TD) SmoothL1 loss.

        Evaluates only legal `next_afterstates` for action selection and only
        the single chosen non-terminal afterstate on `target_net`.
        """
        t = _require_torch()
        cfg = self.train_config
        b, _, s, _ = batch.next_afterstates.shape

        cur_after = batch.afterstates
        nxt_after = batch.next_afterstates
        if cfg.augment_symmetry:
            cur_after = random_d4_augment_torch(cur_after, rng=self.py_rng)
            nxt_after = random_d4_augment_torch(nxt_after, rng=self.py_rng)

        with self._autocast_ctx():
            pred_v = self.online_net(cur_after).to(dtype=t.float32)

        scaled_rewards = batch.next_rewards * cfg.reward_scale
        flat_next = nxt_after.reshape(b * 4, s, s)
        flat_legal = batch.next_legal.reshape(-1)

        with t.no_grad(), self._autocast_ctx():
            if cfg.double_td:
                online_next_v_flat = t.zeros((b * 4,), dtype=t.float32, device=self.device)
                if bool(flat_legal.any()):
                    online_next_v_flat[flat_legal] = self.online_net(
                        flat_next[flat_legal]
                    ).to(dtype=t.float32)
                online_next_v = online_next_v_flat.reshape(b, 4)
                online_q = scaled_rewards + cfg.gamma * online_next_v
                masked_online_q = online_q.masked_fill(~batch.next_legal, -1e9)
                best_actions = masked_online_q.argmax(dim=1)

                batch_idx = t.arange(b, device=self.device)
                chosen_r = scaled_rewards[batch_idx, best_actions]
                chosen_after = nxt_after[batch_idx, best_actions]
                non_done = ~batch.dones
                chosen_v = t.zeros((b,), dtype=t.float32, device=self.device)
                if bool(non_done.any()):
                    chosen_v[non_done] = self.target_net(
                        chosen_after[non_done]
                    ).to(dtype=t.float32)
                bootstrap = chosen_r + cfg.gamma * chosen_v
            else:
                target_next_v_flat = t.zeros((b * 4,), dtype=t.float32, device=self.device)
                if bool(flat_legal.any()):
                    target_next_v_flat[flat_legal] = self.target_net(
                        flat_next[flat_legal]
                    ).to(dtype=t.float32)
                target_next_v = target_next_v_flat.reshape(b, 4)
                target_q = scaled_rewards + cfg.gamma * target_next_v
                masked_target_q = target_q.masked_fill(~batch.next_legal, -1e9)
                bootstrap = masked_target_q.max(dim=1).values

            # torch.where avoids 0.0 * (-inf) = NaN on terminal states
            td_target = t.where(batch.dones, t.zeros_like(bootstrap), bootstrap)

        return F.smooth_l1_loss(pred_v, td_target, beta=cfg.huber_beta)

    def _soft_update_target(self) -> None:
        t = _require_torch()
        tau = self.train_config.target_tau
        with t.no_grad():
            for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
                tp.mul_(1.0 - tau).add_(op, alpha=tau)

    def update_step(self) -> float:
        """Sample a batch, perform one gradient step, and update target EMA."""
        t = _require_torch()
        self.online_net.train()
        batch = self.buffer.sample(self.train_config.batch_size, device=self.device)
        loss = self.compute_td_loss(batch)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(self.online_net.parameters(), self.train_config.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        self._soft_update_target()
        self.num_updates += 1
        return float(loss.detach().cpu().item())

    def save_checkpoint(self, path: str | Path, extra: Optional[dict[str, Any]] = None) -> Path:
        """Persist model, target, optimizer, scheduler, configs, and progress."""
        t = _require_torch()
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "model_config": self.model_config.to_dict(),
            "train_config": self.train_config.to_dict(),
            "online_state_dict": self.online_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "env_steps": self.env_steps,
            "num_updates": self.num_updates,
            "best_eval_score": self.best_eval_score,
        }
        if extra is not None:
            payload["extra"] = extra
        t.save(payload, dest)
        return dest

    def load_checkpoint(self, path: str | Path, load_optimizer: bool = True) -> dict[str, Any]:
        """Restore weights (and optionally optimizer/scheduler/counters) from a checkpoint."""
        t = _require_torch()
        ckpt = t.load(Path(path), map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_state_dict"])
        self.target_net.load_state_dict(ckpt["target_state_dict"])
        if load_optimizer and "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if load_optimizer and "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.env_steps = int(ckpt.get("env_steps", 0))
        self.num_updates = int(ckpt.get("num_updates", 0))
        self.best_eval_score = float(ckpt.get("best_eval_score", float("-inf")))
        return ckpt

    def _log_metrics(self, record: dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def train(self) -> dict[str, Any]:
        """Run the full training loop until `train_config.total_env_steps`."""
        cfg = self.train_config
        start_time = time.perf_counter()
        start_env_steps = self.env_steps
        eval_time_total = 0.0
        last_log_step = self.env_steps
        last_eval_step = self.env_steps
        steps_since_train = 0
        recent_losses: deque[float] = deque(maxlen=100)

        precomputed = [compute_legal_afterstates(env.board) for env in self.envs]
        zero_rewards = [0.0, 0.0, 0.0, 0.0]
        zero_legal = [False, False, False, False]

        while self.env_steps < cfg.total_env_steps:
            eps_max = self.epsilon_for_step(self.env_steps)
            eps_list = self.epsilons_for_step(self.env_steps)
            boards = [env.board for env in self.envs]
            actions, chosen_after_exps, _ = self.agent.select_actions_batch(
                boards,
                epsilon=eps_list,
                rng=self.py_rng,
                precomputed=precomputed,
            )

            batch_after: list[list[list[int]]] = []
            batch_next_after: list[list[list[list[int]]]] = []
            batch_next_rew: list[list[float]] = []
            batch_next_legal: list[list[bool]] = []
            batch_dones: list[bool] = []

            for i, env in enumerate(self.envs):
                res = env.move(actions[i])
                self._env_ep_steps[i] += 1
                batch_after.append(chosen_after_exps[i])

                if res.over:
                    batch_next_after.append(self._zero_after)
                    batch_next_rew.append(zero_rewards)
                    batch_next_legal.append(zero_legal)
                    batch_dones.append(True)
                    self._recent_scores.append(env.score)
                    if eps_list[i] == 0.0:
                        self._recent_greedy_scores.append(env.score)
                    self._recent_max_tiles.append(env.max_tile)
                    env.reset(seed=self.py_rng.randrange(0, 2**32))
                    self._env_ep_steps[i] = 0
                    precomputed[i] = compute_legal_afterstates(env.board)
                else:
                    nxt = compute_legal_afterstates(env.board)
                    batch_next_after.append(nxt[0])
                    batch_next_rew.append(nxt[1])
                    batch_next_legal.append(nxt[2])
                    batch_dones.append(False)
                    precomputed[i] = nxt

            self.buffer.add_batch(
                batch_after,
                batch_next_after,
                batch_next_rew,
                batch_next_legal,
                batch_dones,
            )
            step_inc = len(self.envs)
            self.env_steps += step_inc
            steps_since_train += step_inc

            if len(self.buffer) >= max(cfg.warmup_steps, cfg.batch_size):
                if steps_since_train >= cfg.train_every_env_steps:
                    for _ in range(cfg.updates_per_step):
                        recent_losses.append(self.update_step())
                    steps_since_train = 0

            if self.env_steps - last_log_step >= cfg.log_every_steps:
                train_elapsed = max(1e-6, time.perf_counter() - start_time - eval_time_total)
                mean_score = (
                    sum(self._recent_scores) / len(self._recent_scores)
                    if self._recent_scores
                    else 0.0
                )
                greedy_score = (
                    sum(self._recent_greedy_scores) / len(self._recent_greedy_scores)
                    if self._recent_greedy_scores
                    else 0.0
                )
                mean_loss = (
                    sum(recent_losses) / len(recent_losses) if recent_losses else 0.0
                )
                lr = float(self.optimizer.param_groups[0]["lr"])
                best_tile = max(self._recent_max_tiles) if self._recent_max_tiles else 0
                fps = (self.env_steps - start_env_steps) / train_elapsed
                record = {
                    "type": "train",
                    "env_steps": self.env_steps,
                    "updates": self.num_updates,
                    "buffer": len(self.buffer),
                    "eps": round(eps_max, 5),
                    "stratified_eps": cfg.stratified_eps,
                    "lr": lr,
                    "loss": mean_loss,
                    "recent_mean_score": mean_score,
                    "recent_greedy_score": greedy_score,
                    "recent_max_tile": best_tile,
                    "steps_per_sec": fps,
                }
                self._log_metrics(record)
                g_part = f" g_score={greedy_score:.0f}" if cfg.stratified_eps else ""
                print(
                    f"[step {self.env_steps:>8d}] upd={self.num_updates:<6d} "
                    f"loss={mean_loss:.5f} eps={eps_max:.3f} lr={lr:.2e} "
                    f"score={mean_score:.0f}{g_part} max_tile={best_tile} "
                    f"fps={fps:.0f}"
                )
                last_log_step = self.env_steps

            if self.env_steps - last_eval_step >= cfg.eval_every_steps:
                t_eval = time.perf_counter()
                eval_metrics = self.agent.evaluate_policy(
                    num_episodes=cfg.eval_episodes,
                    seed=cfg.seed + 10_000,
                    depth=1,
                    symmetry_avg=cfg.eval_symmetry_avg,
                    size=self.model_config.size,
                )
                eval_time_total += time.perf_counter() - t_eval
                eval_metrics["type"] = "eval"
                eval_metrics["env_steps"] = self.env_steps
                self._log_metrics(eval_metrics)
                print(
                    f"  [eval {self.env_steps:>8d}] mean={eval_metrics['mean_score']:.0f} "
                    f"median={eval_metrics['median_score']:.0f} "
                    f"max={eval_metrics['max_score']} "
                    f"tile={eval_metrics['max_tile']} "
                    f"r1024={eval_metrics['reach_1024']:.2f} "
                    f"r2048={eval_metrics['reach_2048']:.2f}"
                )
                self.save_checkpoint(self.save_dir / "latest.pt", extra=eval_metrics)
                if eval_metrics["mean_score"] > self.best_eval_score:
                    self.best_eval_score = float(eval_metrics["mean_score"])
                    self.save_checkpoint(self.save_dir / "best.pt", extra=eval_metrics)
                last_eval_step = self.env_steps

        final_metrics = self.agent.evaluate_policy(
            num_episodes=cfg.eval_episodes,
            seed=cfg.seed + 20_000,
            depth=1,
            symmetry_avg=cfg.eval_symmetry_avg,
            size=self.model_config.size,
        )
        final_metrics["type"] = "final_eval"
        final_metrics["env_steps"] = self.env_steps
        self._log_metrics(final_metrics)
        self.save_checkpoint(self.save_dir / "latest.pt", extra=final_metrics)
        if final_metrics["mean_score"] >= self.best_eval_score:
            self.best_eval_score = float(final_metrics["mean_score"])
            self.save_checkpoint(self.save_dir / "best.pt", extra=final_metrics)
        return final_metrics


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the training / evaluation CLI argument parser (no PyTorch needed)."""
    parser = argparse.ArgumentParser(
        prog="game2048-train",
        description="Train or evaluate the 2048 Afterstate Double-TD neural network.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="default_m4",
        help="Hyperparameter preset (default: default_m4).",
    )
    parser.add_argument("--device", default=None, help="Device: auto, mps, cuda, or cpu.")
    parser.add_argument("--total-steps", type=int, default=None, help="Total environment steps.")
    parser.add_argument("--num-envs", type=int, default=None, help="Parallel environments.")
    parser.add_argument("--batch-size", type=int, default=None, help="SGD minibatch size.")
    parser.add_argument("--lr", type=float, default=None, help="Peak learning rate.")
    parser.add_argument("--gamma", type=float, default=None, help="Discount factor.")
    parser.add_argument("--channels", type=int, default=None, help="Network channel width.")
    parser.add_argument("--num-blocks", type=int, default=None, help="Residual block count.")
    parser.add_argument("--save-dir", default=None, help="Directory for checkpoints & metrics.")
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume or evaluate.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate --resume model.")
    parser.add_argument("--eval-depth", type=int, default=1, help="Eval search depth (1 or 2).")
    parser.add_argument("--eval-episodes", type=int, default=None, help="Evaluation episodes.")
    parser.add_argument(
        "--train-every",
        type=int,
        default=None,
        help="Environment steps between gradient update bursts.",
    )
    parser.add_argument(
        "--updates-per-step",
        type=int,
        default=None,
        help="Gradient updates executed per update burst.",
    )
    parser.add_argument(
        "--no-stratified-eps",
        action="store_true",
        help="Disable per-env stratified exploration epsilons.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable bfloat16 autocast on CUDA.",
    )
    parser.add_argument(
        "--eval-symmetry-avg",
        action="store_true",
        help="Average value estimates across all 8 D4 symmetries during evaluation.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _require_torch()

    model_cfg, train_cfg = get_preset(args.preset)
    if args.device is not None:
        train_cfg.device = args.device
    if args.total_steps is not None:
        train_cfg.total_env_steps = args.total_steps
    if args.num_envs is not None:
        train_cfg.num_envs = args.num_envs
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.lr is not None:
        train_cfg.lr = args.lr
        train_cfg.min_lr = min(train_cfg.min_lr, args.lr * 0.1)
    if args.gamma is not None:
        train_cfg.gamma = args.gamma
    if args.channels is not None:
        model_cfg.channels = args.channels
    if args.num_blocks is not None:
        model_cfg.num_blocks = args.num_blocks
    if args.save_dir is not None:
        train_cfg.save_dir = args.save_dir
    if args.seed is not None:
        train_cfg.seed = args.seed
    if args.eval_episodes is not None:
        train_cfg.eval_episodes = args.eval_episodes
    if args.train_every is not None:
        train_cfg.train_every_env_steps = args.train_every
    if args.updates_per_step is not None:
        train_cfg.updates_per_step = args.updates_per_step
    if args.no_stratified_eps:
        train_cfg.stratified_eps = False
    if args.no_amp:
        train_cfg.use_amp = False
    if args.eval_symmetry_avg:
        train_cfg.eval_symmetry_avg = True

    if args.eval_only:
        if not args.resume:
            parser.error("--eval-only requires --resume <checkpoint_path>.")
        t = _require_torch()
        device = select_device(train_cfg.device)
        ckpt = t.load(Path(args.resume), map_location=device)
        loaded_model_cfg = ModelConfig.from_dict(ckpt["model_config"])
        saved_train_cfg = ckpt.get("train_config", {})
        eval_gamma = (
            args.gamma
            if args.gamma is not None
            else float(saved_train_cfg.get("gamma", train_cfg.gamma))
        )
        eval_reward_scale = float(
            saved_train_cfg.get("reward_scale", train_cfg.reward_scale)
        )
        model = Board2048Net(loaded_model_cfg).to(device)
        model.load_state_dict(ckpt["online_state_dict"])
        agent = AfterstateAgent(
            model=model,
            device=device,
            gamma=eval_gamma,
            reward_scale=eval_reward_scale,
        )
        print(
            f"Evaluating {args.resume} on {device} | "
            f"episodes={train_cfg.eval_episodes} depth={args.eval_depth} "
            f"symmetry_avg={train_cfg.eval_symmetry_avg} gamma={eval_gamma}",
            flush=True,
        )
        metrics = agent.evaluate_policy(
            num_episodes=train_cfg.eval_episodes,
            seed=train_cfg.seed,
            depth=args.eval_depth,
            symmetry_avg=train_cfg.eval_symmetry_avg,
            size=loaded_model_cfg.size,
            progress=True,
        )
        print(json.dumps(metrics, indent=2))
        return 0

    trainer = Trainer(model_cfg, train_cfg)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    print(
        f"Training Board2048Net ({trainer.online_net.count_parameters():,} params) "
        f"on {trainer.device} | preset={args.preset}"
    )
    final_metrics = trainer.train()
    print("Final evaluation:")
    print(json.dumps(final_metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
