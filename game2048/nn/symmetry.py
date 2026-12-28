"""Dihedral (D4) symmetry transforms for 2048 boards (pure Python + MPS-safe PyTorch)."""

from __future__ import annotations

import random
from typing import Any, Optional, Sequence

NUM_SYMMETRIES = 8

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


def _validate_sym_id(sym_id: int) -> int:
    if not isinstance(sym_id, int) or isinstance(sym_id, bool) or not (0 <= sym_id < NUM_SYMMETRIES):
        raise ValueError(f"sym_id must be an integer in [0, {NUM_SYMMETRIES - 1}], got {sym_id!r}.")
    return sym_id


def transform_board_py(board: Sequence[Sequence[int]], sym_id: int) -> list[list[int]]:
    """Apply one of the 8 D4 symmetries to a 2D square board.

    Symmetry IDs:
        0: identity
        1: 90 deg clockwise (transpose + horizontal flip)
        2: 180 deg (vertical + horizontal flip)
        3: 270 deg clockwise (transpose + vertical flip)
        4: horizontal flip
        5: main-diagonal transpose
        6: vertical flip
        7: anti-diagonal transpose (transpose + vertical + horizontal flip)
    """
    sid = _validate_sym_id(sym_id)
    grid = [[int(v) for v in row] for row in board]
    n = len(grid)
    if sid == 0:
        return grid
    if sid == 1:
        return [[grid[n - 1 - c][r] for c in range(n)] for r in range(n)]
    if sid == 2:
        return [[grid[n - 1 - r][n - 1 - c] for c in range(n)] for r in range(n)]
    if sid == 3:
        return [[grid[c][n - 1 - r] for c in range(n)] for r in range(n)]
    if sid == 4:
        return [row[::-1] for row in grid]
    if sid == 5:
        return [[grid[c][r] for c in range(n)] for r in range(n)]
    if sid == 6:
        return [row[:] for row in grid[::-1]]
    # sid == 7
    return [[grid[n - 1 - c][n - 1 - r] for c in range(n)] for r in range(n)]


def transform_board_torch(x: Any, sym_id: int) -> Any:
    """Apply a D4 symmetry to the last two dims `(..., H, W)` using MPS-safe ops."""
    _require_torch()
    sid = _validate_sym_id(sym_id)
    if sid == 0:
        return x
    if sid == 1:
        return x.transpose(-2, -1).flip(-1)
    if sid == 2:
        return x.flip(-2, -1)
    if sid == 3:
        return x.transpose(-2, -1).flip(-2)
    if sid == 4:
        return x.flip(-1)
    if sid == 5:
        return x.transpose(-2, -1)
    if sid == 6:
        return x.flip(-2)
    # sid == 7
    return x.transpose(-2, -1).flip(-2, -1)


def random_d4_augment_torch(
    x: Any,
    rng: Optional[random.Random] = None,
    num_chunks: int = 1,
) -> Any:
    """Augment a batched tensor `(B, ..., H, W)` with random D4 symmetries.

    Defaults to `num_chunks=1` (single batched transpose/flip op) to minimize
    kernel-launch overhead on MPS/GPU. Pass `num_chunks=8` for finer mixing.
    """
    t = _require_torch()
    batch_size = x.shape[0]
    if batch_size == 0:
        return x
    chooser = rng.randrange if rng is not None else random.randrange
    eff_chunks = min(max(1, int(num_chunks)), NUM_SYMMETRIES, batch_size)
    if eff_chunks <= 1:
        return transform_board_torch(x, chooser(NUM_SYMMETRIES)).contiguous()
    chunks = t.tensor_split(x, eff_chunks, dim=0)
    transformed = [transform_board_torch(chunk, chooser(NUM_SYMMETRIES)) for chunk in chunks]
    return t.cat(transformed, dim=0).contiguous()


def all_d4_symmetries_torch(x: Any) -> Any:
    """Return all 8 D4 symmetries stacked along dim 0: shape `(8, *x.shape)`."""
    t = _require_torch()
    return t.stack([transform_board_torch(x, sid) for sid in range(NUM_SYMMETRIES)], dim=0)
