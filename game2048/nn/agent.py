"""Afterstate greedy, epsilon-greedy, and 2-ply expectimax agents + evaluation."""

from __future__ import annotations

import random
import statistics
import time
from typing import Any, Optional, Sequence, Union

from ..engine import DEFAULT_SIZE, Action, BoardTuple, Game2048, possible_spawns, slide_board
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

    def evaluate_afterstates(
        self,
        exps_tensor: Any,
        symmetry_avg: bool = False,
        max_batch_size: int = 1024,
    ) -> Any:
        """Evaluate a batch of exponent boards `(N, size, size)` with no grad.

        Splits large batches into chunks so peak GPU/MPS memory stays bounded.
        """
        t = _require_torch()
        n_total = int(exps_tensor.shape[0])
        if n_total == 0:
            return t.empty((0,), dtype=t.float32, device=self.device)

        chunk_size = (
            max(1, max_batch_size // NUM_SYMMETRIES)
            if symmetry_avg
            else max(1, max_batch_size)
        )
        was_training = self.model.training
        self.model.eval()
        try:
            with t.no_grad():
                outputs: list[Any] = []
                for start in range(0, n_total, chunk_size):
                    x = exps_tensor[start : start + chunk_size].to(device=self.device)
                    if not symmetry_avg:
                        outputs.append(self.model(x).to(dtype=t.float32))
                    else:
                        # Stack all 8 D4 symmetries -> (8*k, size, size) and average values
                        syms = all_d4_symmetries_torch(x)
                        k = x.shape[0]
                        flat = syms.reshape(NUM_SYMMETRIES * k, x.shape[-2], x.shape[-1])
                        vals = self.model(flat).to(dtype=t.float32).reshape(NUM_SYMMETRIES, k)
                        outputs.append(vals.mean(dim=0))
                return outputs[0] if len(outputs) == 1 else t.cat(outputs, dim=0)
        finally:
            if was_training:
                self.model.train()

    def select_actions_batch(
        self,
        boards: Sequence[Sequence[Sequence[int]]],
        epsilon: Union[float, Sequence[float]] = 0.0,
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

        if isinstance(epsilon, (int, float)):
            eps_list = [float(epsilon)] * n
        else:
            if len(epsilon) != n:
                raise ValueError(f"Expected {n} epsilon values, got {len(epsilon)}.")
            eps_list = [float(e) for e in epsilon]

        chooser_float = rng.random if rng is not None else random.random
        chooser_item = rng.choice if rng is not None else random.choice

        actions: list[int] = [0] * n
        eval_exps: list[list[list[int]]] = []
        eval_meta: list[tuple[int, int, float]] = []  # (env_idx, action_id, reward)

        for i in range(n):
            after_exps, rewards, legal = precomp[i]
            legal_ids = [a for a, ok in enumerate(legal) if ok]
            if not legal_ids:
                actions[i] = 0
                continue
            eps_i = eps_list[i]
            if eps_i > 0.0 and chooser_float() < eps_i:
                actions[i] = chooser_item(legal_ids)
                continue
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

    def select_actions_expectimax_batch(
        self,
        games: Sequence[Game2048],
        symmetry_avg: bool = False,
    ) -> list[int]:
        """Select exact 2-ply expectimax actions for a batch of games.

        Deduplicates identical leaf afterstate boards across all active games
        and evaluates all unique leaves in chunked batched forward passes.
        """
        t = _require_torch()
        n = len(games)
        actions = [0] * n
        leaf_to_idx: dict[BoardTuple, int] = {}
        leaf_exps: list[list[list[int]]] = []
        # (game_idx, list of (action_id, r1, list of (prob, list of (r2, leaf_idx))))
        game_entries: list[
            tuple[int, list[tuple[int, float, list[tuple[float, list[tuple[float, int]]]]]]]
        ] = []

        for g_idx, game in enumerate(games):
            legal_actions = game.legal_actions()
            if not legal_actions:
                actions[g_idx] = 0
                continue
            if len(legal_actions) == 1:
                actions[g_idx] = int(legal_actions[0])
                continue

            action_entries: list[tuple[int, float, list[tuple[float, list[tuple[float, int]]]]]] = []
            for act in legal_actions:
                after1 = game.afterstate(act)
                spawns = possible_spawns(after1.board)
                spawn_records: list[tuple[float, list[tuple[float, int]]]] = []
                for spawn_board, prob in spawns:
                    leaf_refs: list[tuple[float, int]] = []
                    for a2 in _ACTIONS:
                        res2 = slide_board(spawn_board, a2)
                        if not res2.moved:
                            continue
                        leaf_idx = leaf_to_idx.get(res2.board)
                        if leaf_idx is None:
                            leaf_idx = len(leaf_exps)
                            leaf_to_idx[res2.board] = leaf_idx
                            leaf_exps.append(board_to_exp_grid(res2.board))
                        leaf_refs.append((float(res2.gained), leaf_idx))
                    spawn_records.append((prob, leaf_refs))
                action_entries.append((int(act), float(after1.gained), spawn_records))
            game_entries.append((g_idx, action_entries))

        if leaf_exps:
            leaf_tensor = t.tensor(leaf_exps, dtype=t.uint8)
            leaf_vals = self.evaluate_afterstates(
                leaf_tensor, symmetry_avg=symmetry_avg
            ).cpu().tolist()
        else:
            leaf_vals = []

        for g_idx, action_entries in game_entries:
            best_action = action_entries[0][0]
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
            actions[g_idx] = best_action

        return actions

    def select_action_expectimax(
        self,
        game: Game2048,
        depth: int = 2,
        symmetry_avg: bool = False,
    ) -> int:
        """Select an action using 1-ply greedy or exact 2-ply expectimax search."""
        if depth <= 1:
            return self.select_action(game, epsilon=0.0, symmetry_avg=symmetry_avg)
        return self.select_actions_expectimax_batch([game], symmetry_avg=symmetry_avg)[0]

    def evaluate_policy(
        self,
        num_episodes: int = 20,
        seed: int = 0,
        depth: int = 1,
        symmetry_avg: bool = False,
        size: int = DEFAULT_SIZE,
        progress: bool = False,
    ) -> dict[str, Any]:
        """Run deterministic batched greedy/expectimax evaluation and report metrics."""
        if num_episodes < 1:
            raise ValueError(f"num_episodes must be >= 1, got {num_episodes}.")

        seeder = random.Random(seed)
        thresholds = (512, 1024, 2048, 4096, 8192)
        start_time = time.perf_counter()

        games = [
            Game2048(size=size, seed=seeder.randrange(0, 2**32), keep_playing=True)
            for _ in range(num_episodes)
        ]
        steps_list = [0] * num_episodes
        active_indices = [i for i, g in enumerate(games) if not g.is_terminated]
        completed = num_episodes - len(active_indices)
        precomputed = (
            {i: compute_legal_afterstates(games[i].board) for i in active_indices}
            if depth <= 1
            else {}
        )
        ply = 0

        while active_indices:
            if depth <= 1:
                boards = [games[i].board for i in active_indices]
                precomp_list = [precomputed[i] for i in active_indices]
                actions, _, _ = self.select_actions_batch(
                    boards,
                    epsilon=0.0,
                    symmetry_avg=symmetry_avg,
                    precomputed=precomp_list,
                )
            else:
                active_games = [games[i] for i in active_indices]
                actions = self.select_actions_expectimax_batch(
                    active_games, symmetry_avg=symmetry_avg
                )

            ply += 1
            next_active: list[int] = []
            for idx, act in zip(active_indices, actions):
                game = games[idx]
                res = game.move(act)
                if not res.moved:
                    precomputed.pop(idx, None)
                    completed += 1
                    if progress:
                        elapsed = time.perf_counter() - start_time
                        print(
                            f"[eval ep {completed}/{num_episodes}] "
                            f"score={game.score} tile={game.max_tile} "
                            f"steps={steps_list[idx]} ({elapsed:.1f}s)",
                            flush=True,
                        )
                    continue
                steps_list[idx] += 1
                if game.is_terminated:
                    precomputed.pop(idx, None)
                    completed += 1
                    if progress:
                        elapsed = time.perf_counter() - start_time
                        print(
                            f"[eval ep {completed}/{num_episodes}] "
                            f"score={game.score} tile={game.max_tile} "
                            f"steps={steps_list[idx]} ({elapsed:.1f}s)",
                            flush=True,
                        )
                else:
                    if depth <= 1:
                        precomputed[idx] = compute_legal_afterstates(game.board)
                    next_active.append(idx)
            active_indices = next_active

            if progress and active_indices and ply % 100 == 0:
                elapsed = time.perf_counter() - start_time
                max_sc = max(g.score for g in games)
                max_tl = max(g.max_tile for g in games)
                print(
                    f"[eval ply {ply}] active={len(active_indices)}/{num_episodes} "
                    f"max_score={max_sc} max_tile={max_tl} ({elapsed:.1f}s)",
                    flush=True,
                )

        scores = [g.score for g in games]
        max_tiles = [g.max_tile for g in games]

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
