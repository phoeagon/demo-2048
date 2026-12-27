"""Afterstate greedy, epsilon-greedy, and 2-ply expectimax agents + evaluation."""

from __future__ import annotations

import random
import statistics
from typing import Any, Optional, Sequence

from ..engine import DEFAULT_SIZE, Action, Game2048, possible_spawns, slide_board
from .symmetry import NUM_SYMMETRIES, all_d4_symmetries_torch

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised in stdlib-only envs
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

_ACTIONS = (Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT)


def _require_torch() -> Any:
    if not _HAS_TORCH:
        raise ImportError(
            "PyTorch is required for game2048.nn. Install with: pip install -e '.[train]'"
        )
    return torch


def board_to_exp_grid(board: Sequence[Sequence[int]]) -> list[list[int]]:
    """Convert raw tile values to integer log2 exponents (0 for empty)."""
    return [[(int(v).bit_length() - 1) if v > 0 else 0 for v in row] for row in board]


def compute_legal_afterstates(
    board: Sequence[Sequence[int]],
) -> tuple[list[list[list[int]]], list[float], list[bool]]:
    """Compute all 4 action afterstates (exponents), raw rewards, and legality mask."""
    after_exps: list[list[list[int]]] = []
    rewards: list[float] = []
    legal: list[bool] = []
    for act in _ACTIONS:
        res = slide_board(board, act)
        after_exps.append(board_to_exp_grid(res.board))
        rewards.append(float(res.gained))
        legal.append(res.moved)
    return after_exps, rewards, legal


class AfterstateAgent:
    """Policy wrapper selecting actions from an afterstate value network V(s')."""

    def __init__(
        self,
        model: Any,
        device: Any = "cpu",
        gamma: float = 0.99,
        reward_scale: float = 1.0 / 2048.0,
    ) -> None:
        _require_torch()
        self.model = model
        self.device = device
        self.gamma = float(gamma)
        self.reward_scale = float(reward_scale)

    def evaluate_afterstates(self, exps_tensor: Any, symmetry_avg: bool = False) -> Any:
        """Evaluate a batch of exponent boards `(N, size, size)` with no grad."""
        t = _require_torch()
        if exps_tensor.shape[0] == 0:
            return t.empty((0,), dtype=t.float32, device=self.device)

        was_training = self.model.training
        self.model.eval()
        try:
            with t.no_grad():
                x = exps_tensor.to(device=self.device)
                if not symmetry_avg:
                    return self.model(x).to(dtype=t.float32)

                # Stack all 8 D4 symmetries -> (8*N, size, size) and average values
                syms = all_d4_symmetries_torch(x)
                n = x.shape[0]
                flat = syms.reshape(NUM_SYMMETRIES * n, x.shape[-2], x.shape[-1])
                vals = self.model(flat).to(dtype=t.float32).reshape(NUM_SYMMETRIES, n)
                return vals.mean(dim=0)
        finally:
            if was_training:
                self.model.train()

    def select_actions_batch(
        self,
        boards: Sequence[Sequence[Sequence[int]]],
        epsilon: float = 0.0,
        symmetry_avg: bool = False,
        rng: Optional[random.Random] = None,
        precomputed: Optional[Sequence[tuple[list[list[list[int]]], list[float], list[bool]]]] = None,
    ) -> tuple[
        list[int],
        list[list[list[int]]],
        list[tuple[list[list[list[int]]], list[float], list[bool]]],
    ]:
        """Select actions for a batch of boards in a single forward pass."""
        t = _require_torch()
        precomp = (
            list(precomputed)
            if precomputed is not None
            else [compute_legal_afterstates(b) for b in boards]
        )
        n = len(boards)
        if n == 0:
            return [], [], []

        chooser_float = rng.random if rng is not None else random.random
        chooser_item = rng.choice if rng is not None else random.choice

        actions: list[int] = [0] * n
        need_eval_env_indices: list[int] = []
        eval_exps: list[list[list[int]]] = []
        eval_meta: list[tuple[int, int, float]] = []  # (env_idx, action_id, reward)

        for i in range(n):
            after_exps, rewards, legal = precomp[i]
            legal_ids = [a for a, ok in enumerate(legal) if ok]
            if not legal_ids:
                actions[i] = 0
                continue
            if epsilon > 0.0 and chooser_float() < epsilon:
                actions[i] = chooser_item(legal_ids)
                continue
            need_eval_env_indices.append(i)
            for a in legal_ids:
                eval_exps.append(after_exps[a])
                eval_meta.append((i, a, rewards[a]))

        if eval_exps:
            exps_t = t.tensor(eval_exps, dtype=t.uint8)
            values = self.evaluate_afterstates(exps_t, symmetry_avg=symmetry_avg).cpu().tolist()
            best_score: dict[int, float] = {}
            for (env_idx, act_id, rew), val in zip(eval_meta, values):
                score = rew * self.reward_scale + self.gamma * float(val)
                prev = best_score.get(env_idx)
                if prev is None or score > prev:
                    best_score[env_idx] = score
                    actions[env_idx] = act_id

        chosen_after_exps = [precomp[i][0][actions[i]] for i in range(n)]
        return actions, chosen_after_exps, precomp

    def select_action(
        self,
        game: Game2048,
        epsilon: float = 0.0,
        symmetry_avg: bool = False,
        rng: Optional[random.Random] = None,
    ) -> int:
        """Select a single action for `game` using 1-ply afterstate evaluation."""
        actions, _, _ = self.select_actions_batch(
            [game.board],
            epsilon=epsilon,
            symmetry_avg=symmetry_avg,
            rng=rng,
        )
        return actions[0]

    def select_action_expectimax(
        self,
        game: Game2048,
        depth: int = 2,
        symmetry_avg: bool = False,
    ) -> int:
        """Select an action using 1-ply greedy or exact 2-ply expectimax search."""
        if depth <= 1:
            return self.select_action(game, epsilon=0.0, symmetry_avg=symmetry_avg)

        t = _require_torch()
        legal_actions = game.legal_actions()
        if not legal_actions:
            return 0
        if len(legal_actions) == 1:
            return int(legal_actions[0])

        # Enumerate all chance outcomes and leaf afterstates across all root actions
        action_entries: list[tuple[int, float, list[tuple[float, list[tuple[float, int]]]]]] = []
        leaf_exps: list[list[list[int]]] = []

        for act in legal_actions:
            after1 = game.afterstate(act)
            spawns = possible_spawns(after1.board)
            spawn_records: list[tuple[float, list[tuple[float, int]]]] = []
            for spawn_board, prob in spawns:
                next_exps, next_rews, next_legal = compute_legal_afterstates(spawn_board)
                leaf_refs: list[tuple[float, int]] = []
                for a2, ok in enumerate(next_legal):
                    if ok:
                        leaf_idx = len(leaf_exps)
                        leaf_exps.append(next_exps[a2])
                        leaf_refs.append((next_rews[a2], leaf_idx))
                spawn_records.append((prob, leaf_refs))
            action_entries.append((int(act), float(after1.gained), spawn_records))

        if leaf_exps:
            leaf_tensor = t.tensor(leaf_exps, dtype=t.uint8)
            leaf_vals = self.evaluate_afterstates(
                leaf_tensor, symmetry_avg=symmetry_avg
            ).cpu().tolist()
        else:
            leaf_vals = []

        best_action = int(legal_actions[0])
        best_total = float("-inf")
        for act_id, r1, spawn_records in action_entries:
            expected_next = 0.0
            for prob, leaf_refs in spawn_records:
                if not leaf_refs:
                    continue
                best_leaf = max(
                    r2 * self.reward_scale + self.gamma * float(leaf_vals[idx])
                    for r2, idx in leaf_refs
                )
                expected_next += prob * best_leaf
            total = r1 * self.reward_scale + self.gamma * expected_next
            if total > best_total:
                best_total = total
                best_action = act_id

        return best_action

    def evaluate_policy(
        self,
        num_episodes: int = 20,
        seed: int = 0,
        depth: int = 1,
        symmetry_avg: bool = False,
        size: int = DEFAULT_SIZE,
    ) -> dict[str, Any]:
        """Run deterministic greedy/expectimax evaluation episodes and report metrics."""
        if num_episodes < 1:
            raise ValueError(f"num_episodes must be >= 1, got {num_episodes}.")

        seeder = random.Random(seed)
        scores: list[int] = []
        steps_list: list[int] = []
        max_tiles: list[int] = []
        thresholds = (512, 1024, 2048, 4096, 8192)

        for _ in range(num_episodes):
            game = Game2048(size=size, seed=seeder.randrange(0, 2**32), keep_playing=True)
            steps = 0
            while not game.is_terminated:
                action = self.select_action_expectimax(
                    game, depth=depth, symmetry_avg=symmetry_avg
                )
                res = game.move(action)
                if not res.moved:
                    break
                steps += 1
            scores.append(game.score)
            steps_list.append(steps)
            max_tiles.append(game.max_tile)

        metrics: dict[str, Any] = {
            "episodes": num_episodes,
            "mean_score": float(statistics.mean(scores)),
            "median_score": float(statistics.median(scores)),
            "max_score": int(max(scores)),
            "mean_steps": float(statistics.mean(steps_list)),
            "max_tile": int(max(max_tiles)),
        }
        for th in thresholds:
            metrics[f"reach_{th}"] = sum(1 for m in max_tiles if m >= th) / float(num_episodes)
        return metrics
