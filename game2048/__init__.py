"""Faithful Python implementation of https://2048.io/ for neural network training."""

from .engine import (
    DEFAULT_SIZE,
    SPAWN_FOUR_PROB,
    SPAWN_TWO_PROB,
    START_TILES,
    WIN_TILE,
    Action,
    AfterstateResult,
    Game2048,
    MoveResult,
    collapse_line_left,
    has_moves_available,
    legal_actions_for_board,
    possible_spawns,
    slide_board,
)
from .env import (
    Env2048,
    VectorEnv2048,
    board_to_exponents,
    board_to_normalized_log2,
    board_to_one_hot,
    board_to_values,
)

__all__ = [
    "Action",
    "AfterstateResult",
    "DEFAULT_SIZE",
    "Env2048",
    "Game2048",
    "MoveResult",
    "SPAWN_FOUR_PROB",
    "SPAWN_TWO_PROB",
    "START_TILES",
    "VectorEnv2048",
    "WIN_TILE",
    "board_to_exponents",
    "board_to_normalized_log2",
    "board_to_one_hot",
    "board_to_values",
    "collapse_line_left",
    "has_moves_available",
    "legal_actions_for_board",
    "possible_spawns",
    "slide_board",
]
