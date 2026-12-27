"""Compact uint8 CPU replay buffer for Afterstate Double-TD training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ..engine import DEFAULT_SIZE

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised in stdlib-only envs
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _require_torch() -> Any:
    if not _HAS_TORCH:
        raise ImportError(
            "PyTorch is required for game2048.nn. Install with: pip install -e '.[train]'"
        )
    return torch


@dataclass
class TransitionBatch:
    """Batch of transitions for vectorized Double-TD updates."""

    afterstates: Any       # uint8 (B, size, size)
    next_afterstates: Any  # uint8 (B, 4, size, size)
    next_rewards: Any      # float32 (B, 4) - unscaled merge rewards
    next_legal: Any        # bool (B, 4)
    dones: Any             # bool (B,)


class ReplayBuffer:
    """Fixed-capacity ring buffer storing compact uint8 exponent boards on CPU.

    Memory per 4x4 transition:
        afterstate (16B) + next_afterstates (64B) + next_rewards (16B)
        + next_legal (4B) + done (1B) = 101 bytes (~20 MB for 200k transitions).
    """

    def __init__(self, capacity: int, size: int = DEFAULT_SIZE) -> None:
        t = _require_torch()
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}.")
        if size < 1:
            raise ValueError(f"size must be >= 1, got {size}.")

        self.capacity = int(capacity)
        self.size = int(size)
        self._pos = 0
        self._full = False

        self.afterstates = t.zeros((self.capacity, self.size, self.size), dtype=t.uint8)
        self.next_afterstates = t.zeros((self.capacity, 4, self.size, self.size), dtype=t.uint8)
        self.next_rewards = t.zeros((self.capacity, 4), dtype=t.float32)
        self.next_legal = t.zeros((self.capacity, 4), dtype=t.bool)
        self.dones = t.zeros((self.capacity,), dtype=t.bool)

    def __len__(self) -> int:
        return self.capacity if self._full else self._pos

    def add(
        self,
        afterstate: Sequence[Sequence[int]],
        next_afterstates: Sequence[Sequence[Sequence[int]]],
        next_rewards: Sequence[float],
        next_legal: Sequence[bool],
        done: bool,
    ) -> None:
        """Store a single transition."""
        t = _require_torch()
        idx = self._pos
        self.afterstates[idx] = t.tensor(afterstate, dtype=t.uint8)
        self.next_afterstates[idx] = t.tensor(next_afterstates, dtype=t.uint8)
        self.next_rewards[idx] = t.tensor(next_rewards, dtype=t.float32)
        self.next_legal[idx] = t.tensor(next_legal, dtype=t.bool)
        self.dones[idx] = bool(done)

        self._pos += 1
        if self._pos >= self.capacity:
            self._pos = 0
            self._full = True

    def add_batch(
        self,
        afterstates: Any,
        next_afterstates: Any,
        next_rewards: Any,
        next_legal: Any,
        dones: Any,
    ) -> None:
        """Store a batch of transitions with ring-buffer wraparound."""
        t = _require_torch()
        a_t = afterstates if isinstance(afterstates, t.Tensor) else t.tensor(afterstates, dtype=t.uint8)
        na_t = (
            next_afterstates
            if isinstance(next_afterstates, t.Tensor)
            else t.tensor(next_afterstates, dtype=t.uint8)
        )
        nr_t = (
            next_rewards
            if isinstance(next_rewards, t.Tensor)
            else t.tensor(next_rewards, dtype=t.float32)
        )
        nl_t = next_legal if isinstance(next_legal, t.Tensor) else t.tensor(next_legal, dtype=t.bool)
        d_t = dones if isinstance(dones, t.Tensor) else t.tensor(dones, dtype=t.bool)

        n = int(a_t.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            self.afterstates.copy_(a_t[-self.capacity :].to(dtype=t.uint8, device="cpu"))
            self.next_afterstates.copy_(na_t[-self.capacity :].to(dtype=t.uint8, device="cpu"))
            self.next_rewards.copy_(nr_t[-self.capacity :].to(dtype=t.float32, device="cpu"))
            self.next_legal.copy_(nl_t[-self.capacity :].to(dtype=t.bool, device="cpu"))
            self.dones.copy_(d_t[-self.capacity :].to(dtype=t.bool, device="cpu"))
            self._pos = 0
            self._full = True
            return

        end = self._pos + n
        if end <= self.capacity:
            self.afterstates[self._pos : end] = a_t.to(dtype=t.uint8, device="cpu")
            self.next_afterstates[self._pos : end] = na_t.to(dtype=t.uint8, device="cpu")
            self.next_rewards[self._pos : end] = nr_t.to(dtype=t.float32, device="cpu")
            self.next_legal[self._pos : end] = nl_t.to(dtype=t.bool, device="cpu")
            self.dones[self._pos : end] = d_t.to(dtype=t.bool, device="cpu")
        else:
            first = self.capacity - self._pos
            second = n - first
            self.afterstates[self._pos :] = a_t[:first].to(dtype=t.uint8, device="cpu")
            self.next_afterstates[self._pos :] = na_t[:first].to(dtype=t.uint8, device="cpu")
            self.next_rewards[self._pos :] = nr_t[:first].to(dtype=t.float32, device="cpu")
            self.next_legal[self._pos :] = nl_t[:first].to(dtype=t.bool, device="cpu")
            self.dones[self._pos :] = d_t[:first].to(dtype=t.bool, device="cpu")

            self.afterstates[:second] = a_t[first:].to(dtype=t.uint8, device="cpu")
            self.next_afterstates[:second] = na_t[first:].to(dtype=t.uint8, device="cpu")
            self.next_rewards[:second] = nr_t[first:].to(dtype=t.float32, device="cpu")
            self.next_legal[:second] = nl_t[first:].to(dtype=t.bool, device="cpu")
            self.dones[:second] = d_t[first:].to(dtype=t.bool, device="cpu")
            self._full = True

        self._pos = end % self.capacity
        if self._pos == 0:
            self._full = True

    def sample(self, batch_size: int, device: Any = "cpu") -> TransitionBatch:
        """Sample a uniform random batch and move tensors to `device`."""
        t = _require_torch()
        length = len(self)
        if length < batch_size:
            raise ValueError(f"Cannot sample {batch_size} transitions from buffer of size {length}.")
        indices = t.randint(0, length, (batch_size,), dtype=t.int64)
        return TransitionBatch(
            afterstates=self.afterstates[indices].to(device=device),
            next_afterstates=self.next_afterstates[indices].to(device=device),
            next_rewards=self.next_rewards[indices].to(device=device),
            next_legal=self.next_legal[indices].to(device=device),
            dones=self.dones[indices].to(device=device),
        )
