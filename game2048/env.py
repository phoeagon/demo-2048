"""Neural-network / RL environment wrappers around Game2048."""

from __future__ import annotations

import math
import random
from typing import Any, Optional, Sequence

from .engine import (
    DEFAULT_SIZE,
    BoardTuple,
    Game2048,
    possible_spawns as _possible_spawns,
)

try:
    import numpy as np  # type: ignore[import-not-found]

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover - exercised in stdlib-only envs
    np = None
    _HAS_NUMPY = False

VALID_OBS_MODES = ("exponents", "values", "one_hot", "normalized_log2")
VALID_REWARD_MODES = ("score", "log2_score")
VALID_ILLEGAL_MOVE_MODES = ("noop", "terminate", "raise")


def _should_use_numpy(use_numpy: Optional[bool]) -> bool:
    if use_numpy is None:
        return _HAS_NUMPY
    if use_numpy and not _HAS_NUMPY:
        raise ImportError("numpy is requested (use_numpy=True) but is not installed.")
    return use_numpy


def board_to_values(
    board: Sequence[Sequence[int]],
    use_numpy: Optional[bool] = None,
) -> Any:
    """Encode board as a 2D matrix of raw tile integers (0 for empty)."""
    data = [[int(v) for v in row] for row in board]
    if _should_use_numpy(use_numpy):
        return np.array(data, dtype=np.int64)
    return data


def board_to_exponents(
    board: Sequence[Sequence[int]],
    use_numpy: Optional[bool] = None,
) -> Any:
    """Encode board as exact integer log2 exponents (0 for empty, 1 for 2, 11 for 2048)."""
    data = [[(int(v).bit_length() - 1) if v > 0 else 0 for v in row] for row in board]
    if _should_use_numpy(use_numpy):
        return np.array(data, dtype=np.int64)
    return data


def board_to_one_hot(
    board: Sequence[Sequence[int]],
    num_channels: int = 18,
    use_numpy: Optional[bool] = None,
) -> Any:
    """Encode board as a (num_channels, size, size) float tensor.

    Channel 0 represents empty cells; channel k represents tile value 2^k,
    clamped to num_channels - 1. Default 18 covers up to 2^17 = 131072.
    """
    if num_channels < 2:
        raise ValueError(f"num_channels must be >= 2, got {num_channels}.")
    size = len(board)
    max_channel = num_channels - 1
    if _should_use_numpy(use_numpy):
        arr = np.zeros((num_channels, size, size), dtype=np.float32)
        for r in range(size):
            for c in range(size):
                val = int(board[r][c])
                ch = (val.bit_length() - 1) if val > 0 else 0
                if ch > max_channel:
                    ch = max_channel
                arr[ch, r, c] = 1.0
        return arr

    tensor = [[[0.0] * size for _ in range(size)] for _ in range(num_channels)]
    for r in range(size):
        for c in range(size):
            val = int(board[r][c])
            ch = (val.bit_length() - 1) if val > 0 else 0
            if ch > max_channel:
                ch = max_channel
            tensor[ch][r][c] = 1.0
    return tensor


def board_to_normalized_log2(
    board: Sequence[Sequence[int]],
    max_exp: float = 17.0,
    use_numpy: Optional[bool] = None,
) -> Any:
    """Encode board as floats in [0.0, 1.0] via log2(tile) / max_exp."""
    if max_exp <= 0:
        raise ValueError(f"max_exp must be > 0, got {max_exp}.")
    denom = float(max_exp)
    data = [
        [min(((int(v).bit_length() - 1) / denom), 1.0) if v > 0 else 0.0 for v in row]
        for row in board
    ]
    if _should_use_numpy(use_numpy):
        return np.array(data, dtype=np.float32)
    return data


class Env2048:
    """Gymnasium-style environment wrapping Game2048 for neural network training.

    Defaults `keep_playing=True` so RL agents continue past 2048 while still
    exposing `won` and `just_won` in `info`.
    """

    def __init__(
        self,
        size: int = DEFAULT_SIZE,
        seed: Optional[int] = None,
        obs_mode: str = "exponents",
        reward_mode: str = "score",
        keep_playing: bool = True,
        illegal_move_mode: str = "noop",
        illegal_move_penalty: float = 0.0,
        max_steps: Optional[int] = None,
        num_channels: int = 18,
        max_exp: float = 17.0,
        use_numpy: Optional[bool] = None,
    ) -> None:
        if obs_mode not in VALID_OBS_MODES:
            raise ValueError(f"Invalid obs_mode {obs_mode!r}; expected one of {VALID_OBS_MODES}.")
        if reward_mode not in VALID_REWARD_MODES:
            raise ValueError(
                f"Invalid reward_mode {reward_mode!r}; expected one of {VALID_REWARD_MODES}."
            )
        if illegal_move_mode not in VALID_ILLEGAL_MOVE_MODES:
            raise ValueError(
                f"Invalid illegal_move_mode {illegal_move_mode!r}; "
                f"expected one of {VALID_ILLEGAL_MOVE_MODES}."
            )
        if max_steps is not None and max_steps < 1:
            raise ValueError(f"max_steps must be >= 1 or None, got {max_steps}.")

        self.size = int(size)
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode
        self.keep_playing = bool(keep_playing)
        self.illegal_move_mode = illegal_move_mode
        self.illegal_move_penalty = float(illegal_move_penalty)
        self.max_steps = max_steps
        self.num_channels = int(num_channels)
        self.max_exp = float(max_exp)
        self.use_numpy = _should_use_numpy(use_numpy)
        self.step_count = 0
        self.game = Game2048(size=self.size, seed=seed, keep_playing=self.keep_playing)

    def _encode_board(self, board: Sequence[Sequence[int]]) -> Any:
        if self.obs_mode == "exponents":
            return board_to_exponents(board, use_numpy=self.use_numpy)
        if self.obs_mode == "values":
            return board_to_values(board, use_numpy=self.use_numpy)
        if self.obs_mode == "one_hot":
            return board_to_one_hot(
                board, num_channels=self.num_channels, use_numpy=self.use_numpy
            )
        return board_to_normalized_log2(board, max_exp=self.max_exp, use_numpy=self.use_numpy)

    def _compute_reward(self, gained: int) -> float:
        if self.reward_mode == "score":
            return float(gained)
        return math.log2(gained) if gained > 0 else 0.0

    def _build_info(
        self,
        moved: bool,
        gained: int,
        just_won: bool,
        spawned_pos: Optional[tuple[int, int]] = None,
        spawned_value: Optional[int] = None,
        afterstate: Optional[BoardTuple] = None,
    ) -> dict[str, Any]:
        return {
            "score": self.game.score,
            "gained": gained,
            "max_tile": self.game.max_tile,
            "won": self.game.won,
            "just_won": just_won,
            "over": self.game.over,
            "moved": moved,
            "step": self.step_count,
            "spawned_pos": spawned_pos,
            "spawned_value": spawned_value,
            "legal_action_mask": self.game.legal_action_mask(),
            "afterstate": (
                self._encode_board(afterstate) if afterstate is not None else None
            ),
        }

    def reset(self, seed: Optional[int] = None) -> tuple[Any, dict[str, Any]]:
        """Reset the environment and return (observation, info)."""
        self.step_count = 0
        self.game.reset(seed=seed, keep_playing=self.keep_playing)
        obs = self._encode_board(self.game.board)
        info = self._build_info(moved=False, gained=0, just_won=False)
        return obs, info

    def afterstate(self, action: int) -> tuple[Any, float, bool]:
        """Compute (encoded_afterstate, reward, moved) without mutating env state."""
        after = self.game.afterstate(action)
        return (
            self._encode_board(after.board),
            self._compute_reward(after.gained),
            after.moved,
        )

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Advance the environment by one action."""
        after_res = self.game.afterstate(action)
        after_board: Optional[BoardTuple] = after_res.board if after_res.moved else None
        result = self.game.move(action)

        if not result.moved:
            if self.illegal_move_mode == "raise":
                raise ValueError(f"Illegal move {action!r}: board would not change or game is terminated.")
            reward = self.illegal_move_penalty
            terminated = True if self.illegal_move_mode == "terminate" else self.game.is_terminated
            truncated = False
        else:
            self.step_count += 1
            reward = self._compute_reward(result.gained)
            terminated = self.game.is_terminated
            truncated = bool(
                self.max_steps is not None
                and self.step_count >= self.max_steps
                and not terminated
            )

        obs = self._encode_board(self.game.board)
        info = self._build_info(
            moved=result.moved,
            gained=result.gained,
            just_won=result.just_won,
            spawned_pos=result.spawned_pos,
            spawned_value=result.spawned_value,
            afterstate=after_board,
        )
        return obs, reward, terminated, truncated, info

    def legal_action_mask(self) -> list[bool]:
        """Return a 4-element boolean mask [UP, RIGHT, DOWN, LEFT]."""
        return self.game.legal_action_mask()

    def possible_spawns(self, board: Optional[Sequence[Sequence[int]]] = None) -> list[tuple[Any, float]]:
        """Return (encoded_board, probability) pairs for all possible spawns."""
        target = self.game.board if board is None else board
        return [(self._encode_board(b), p) for b, p in _possible_spawns(target)]

    def clone(self) -> Env2048:
        """Return an independent deep copy of this environment."""
        cloned = Env2048.__new__(Env2048)
        cloned.size = self.size
        cloned.obs_mode = self.obs_mode
        cloned.reward_mode = self.reward_mode
        cloned.keep_playing = self.keep_playing
        cloned.illegal_move_mode = self.illegal_move_mode
        cloned.illegal_move_penalty = self.illegal_move_penalty
        cloned.max_steps = self.max_steps
        cloned.num_channels = self.num_channels
        cloned.max_exp = self.max_exp
        cloned.use_numpy = self.use_numpy
        cloned.step_count = self.step_count
        cloned.game = self.game.clone()
        return cloned

    def render(self) -> str:
        """Return an ASCII rendering of the current game state."""
        return self.game.render_ascii()


class VectorEnv2048:
    """Synchronous batched wrapper over multiple Env2048 instances."""

    def __init__(
        self,
        num_envs: int,
        seed: Optional[int] = None,
        **env_kwargs: Any,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}.")
        self.num_envs = int(num_envs)
        self._env_kwargs = dict(env_kwargs)
        seeds = self._derive_seeds(seed)
        self.envs = [Env2048(seed=s, **self._env_kwargs) for s in seeds]

    def _derive_seeds(self, seed: Optional[int]) -> list[Optional[int]]:
        if seed is None:
            return [None] * self.num_envs
        seeder = random.Random(seed)
        return [seeder.randrange(0, 2**32) for _ in range(self.num_envs)]

    def reset(self, seed: Optional[int] = None) -> tuple[list[Any], list[dict[str, Any]]]:
        """Reset all sub-environments and return (observations, infos)."""
        seeds = self._derive_seeds(seed) if seed is not None else [None] * self.num_envs
        obs_list: list[Any] = []
        info_list: list[dict[str, Any]] = []
        for env, s in zip(self.envs, seeds):
            obs, info = env.reset(seed=s)
            obs_list.append(obs)
            info_list.append(info)
        return obs_list, info_list

    def step(
        self,
        actions: Sequence[int],
        auto_reset: bool = True,
    ) -> tuple[list[Any], list[float], list[bool], list[bool], list[dict[str, Any]]]:
        """Step all sub-environments in lockstep."""
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {len(actions)}.")

        obs_list: list[Any] = []
        rewards: list[float] = []
        terminateds: list[bool] = []
        truncateds: list[bool] = []
        infos: list[dict[str, Any]] = []

        for env, act in zip(self.envs, actions):
            obs, reward, terminated, truncated, info = env.step(act)
            if auto_reset and (terminated or truncated):
                info["final_observation"] = obs
                info["final_info"] = dict(info)
                obs, _ = env.reset()
            obs_list.append(obs)
            rewards.append(reward)
            terminateds.append(terminated)
            truncateds.append(truncated)
            infos.append(info)

        return obs_list, rewards, terminateds, truncateds, infos

    def legal_action_masks(self) -> list[list[bool]]:
        """Return legal action masks for all sub-environments."""
        return [env.legal_action_mask() for env in self.envs]
