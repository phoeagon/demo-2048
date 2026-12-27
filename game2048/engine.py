"""Faithful core game engine matching https://2048.io/ rules."""

from __future__ import annotations

import copy
import functools
import random
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Optional, Sequence

DEFAULT_SIZE = 4
START_TILES = 2
WIN_TILE = 2048
SPAWN_TWO_PROB = 0.9
SPAWN_FOUR_PROB = 0.1

BoardTuple = tuple[tuple[int, ...], ...]
BoardGrid = list[list[int]]
Coord = tuple[int, int]  # (row, col)


class Action(IntEnum):
    """Direction IDs matching 2048.io: 0=Up, 1=Right, 2=Down, 3=Left."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


_VALID_ACTIONS = (Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT)


@dataclass(frozen=True)
class MoveResult:
    """Result returned by Game2048.move()."""

    moved: bool
    score: int
    gained: int
    max_tile: int
    won: bool
    just_won: bool
    over: bool
    spawned_pos: Optional[Coord] = None
    spawned_value: Optional[int] = None


@dataclass(frozen=True)
class AfterstateResult:
    """Deterministic board transition after sliding/merging, before spawning."""

    board: BoardTuple
    moved: bool
    gained: int
    max_tile: int
    won_hit: bool


def _validate_action(action: int) -> Action:
    if isinstance(action, bool) or not isinstance(action, int):
        raise ValueError(f"Invalid action {action!r}; expected 0 (UP), 1 (RIGHT), 2 (DOWN), or 3 (LEFT).")
    try:
        return Action(action)
    except ValueError as exc:
        raise ValueError(
            f"Invalid action {action!r}; expected 0 (UP), 1 (RIGHT), 2 (DOWN), or 3 (LEFT)."
        ) from exc


@functools.lru_cache(maxsize=65536)
def collapse_line_left(line: tuple[int, ...]) -> tuple[tuple[int, ...], int, bool]:
    """Collapse a single line toward index 0 using 2048.io merge rules.

    Rules:
    - Non-zero tiles pack toward index 0 in their original relative order.
    - Equal adjacent tiles merge pairwise starting from the leading edge (index 0).
    - A tile created by a merge cannot merge again in the same move.
    - For 3 consecutive equal tiles moving left: [2, 2, 2, 0] -> [4, 2, 0, 0].
    - For 4 consecutive equal tiles moving left: [2, 2, 2, 2] -> [4, 4, 0, 0].

    Returns:
        (new_line, gained_score, won_hit)
    """
    nonzero = [v for v in line if v != 0]
    merged: list[int] = []
    gained = 0
    won_hit = False

    i = 0
    n = len(nonzero)
    while i < n:
        if i + 1 < n and nonzero[i] == nonzero[i + 1]:
            val = nonzero[i] * 2
            merged.append(val)
            gained += val
            if val == WIN_TILE:
                won_hit = True
            i += 2
        else:
            merged.append(nonzero[i])
            i += 1

    if len(merged) < len(line):
        merged.extend([0] * (len(line) - len(merged)))
    return tuple(merged), gained, won_hit


def _to_board_tuple(board: Sequence[Sequence[int]]) -> BoardTuple:
    return tuple(tuple(int(cell) for cell in row) for row in board)


def slide_board(board: Sequence[Sequence[int]], action: int) -> AfterstateResult:
    """Compute the deterministic afterstate of sliding `board` in `action`."""
    act = _validate_action(action)
    old_board = _to_board_tuple(board)
    size = len(old_board)
    if size == 0 or any(len(row) != size for row in old_board):
        raise ValueError("Board must be a non-empty square matrix.")

    total_gained = 0
    won_hit = False

    if act == Action.LEFT:
        rows: list[tuple[int, ...]] = []
        for row in old_board:
            new_row, gained, hit = collapse_line_left(row)
            rows.append(new_row)
            total_gained += gained
            if hit:
                won_hit = True
        new_board = tuple(rows)
    elif act == Action.RIGHT:
        rows = []
        for row in old_board:
            new_rev, gained, hit = collapse_line_left(row[::-1])
            rows.append(new_rev[::-1])
            total_gained += gained
            if hit:
                won_hit = True
        new_board = tuple(rows)
    elif act == Action.UP:
        grid = [[0] * size for _ in range(size)]
        for c in range(size):
            col = tuple(old_board[r][c] for r in range(size))
            new_col, gained, hit = collapse_line_left(col)
            total_gained += gained
            if hit:
                won_hit = True
            for r in range(size):
                grid[r][c] = new_col[r]
        new_board = tuple(tuple(row) for row in grid)
    else:  # Action.DOWN
        grid = [[0] * size for _ in range(size)]
        for c in range(size):
            col_rev = tuple(old_board[r][c] for r in range(size - 1, -1, -1))
            new_col_rev, gained, hit = collapse_line_left(col_rev)
            new_col = new_col_rev[::-1]
            total_gained += gained
            if hit:
                won_hit = True
            for r in range(size):
                grid[r][c] = new_col[r]
        new_board = tuple(tuple(row) for row in grid)

    moved = new_board != old_board
    max_tile = max((max(row) for row in new_board), default=0)
    return AfterstateResult(
        board=new_board,
        moved=moved,
        gained=total_gained,
        max_tile=max_tile,
        won_hit=won_hit,
    )


def has_moves_available(board: Sequence[Sequence[int]]) -> bool:
    """Return True iff the board has an empty cell or any adjacent equal pair."""
    size = len(board)
    for r in range(size):
        row = board[r]
        for c in range(size):
            val = row[c]
            if val == 0:
                return True
            if c + 1 < size and row[c + 1] == val:
                return True
            if r + 1 < size and board[r + 1][c] == val:
                return True
    return False


def legal_actions_for_board(board: Sequence[Sequence[int]]) -> list[Action]:
    """Return all actions that change `board`."""
    return [act for act in _VALID_ACTIONS if slide_board(board, act).moved]


def possible_spawns(board: Sequence[Sequence[int]]) -> list[tuple[BoardTuple, float]]:
    """Enumerate every possible post-spawn board and its exact probability.

    Matches 2048.io:
    - Each empty cell is chosen uniformly with probability 1 / k.
    - Spawn value is 2 with probability 0.9, or 4 with probability 0.1.
    """
    base = _to_board_tuple(board)
    size = len(base)
    empty: list[Coord] = [
        (r, c)
        for c in range(size)
        for r in range(size)
        if base[r][c] == 0
    ]
    k = len(empty)
    if k == 0:
        return []

    prob_two = SPAWN_TWO_PROB / k
    prob_four = SPAWN_FOUR_PROB / k
    outcomes: list[tuple[BoardTuple, float]] = []
    for r, c in empty:
        row = base[r]
        row_two = row[:c] + (2,) + row[c + 1 :]
        row_four = row[:c] + (4,) + row[c + 1 :]
        board_two = base[:r] + (row_two,) + base[r + 1 :]
        board_four = base[:r] + (row_four,) + base[r + 1 :]
        outcomes.append((board_two, prob_two))
        outcomes.append((board_four, prob_four))
    return outcomes


def _draw_uniform(rng: Any) -> float:
    if hasattr(rng, "random"):
        return float(rng.random())
    if hasattr(rng, "next"):
        return float(rng.next())
    raise TypeError("rng must expose a .random() or .next() method returning a float in [0, 1).")


def _clone_rng(rng: Any) -> Any:
    if isinstance(rng, random.Random):
        cloned = random.Random()
        cloned.setstate(rng.getstate())
        return cloned
    return copy.deepcopy(rng)


class Game2048:
    """Stateful 2048 game engine faithful to https://2048.io/."""

    def __init__(
        self,
        size: int = DEFAULT_SIZE,
        seed: Optional[int] = None,
        rng: Optional[Any] = None,
        keep_playing: bool = False,
        board: Optional[Sequence[Sequence[int]]] = None,
        score: int = 0,
        won: bool = False,
        over: Optional[bool] = None,
    ) -> None:
        if size < 1:
            raise ValueError(f"Board size must be >= 1, got {size}.")
        if seed is not None and rng is not None:
            raise ValueError("Provide either `seed` or `rng`, not both.")

        self.size = int(size)
        self.rng: Any = rng if rng is not None else random.Random(seed)
        self.keep_playing = bool(keep_playing)
        self.score = int(score)
        self.won = bool(won)

        if board is None:
            self.board: BoardGrid = [[0] * self.size for _ in range(self.size)]
            self.over = False
            self.max_tile = 0
            self.add_start_tiles()
        else:
            if len(board) != self.size or any(len(row) != self.size for row in board):
                raise ValueError(f"Expected a {self.size}x{self.size} board.")
            self.board = [[int(cell) for cell in row] for row in board]
            self.max_tile = self._compute_max_tile()
            self.over = (not has_moves_available(self.board)) if over is None else bool(over)

    def _compute_max_tile(self) -> int:
        return max((max(row) for row in self.board), default=0)

    def reset(
        self,
        seed: Optional[int] = None,
        keep_playing: Optional[bool] = None,
    ) -> BoardGrid:
        """Reset the game to a fresh starting position."""
        if seed is not None:
            self.rng = random.Random(seed)
        if keep_playing is not None:
            self.keep_playing = bool(keep_playing)
        self.board = [[0] * self.size for _ in range(self.size)]
        self.score = 0
        self.won = False
        self.over = False
        self.max_tile = 0
        self.add_start_tiles()
        return self.get_board()

    def add_start_tiles(self) -> None:
        """Spawn the initial tiles (2 random tiles in 2048.io)."""
        for _ in range(START_TILES):
            self.add_random_tile()

    @property
    def is_terminated(self) -> bool:
        """Return True when game is over, or won while not in keep-playing mode."""
        return self.over or (self.won and not self.keep_playing)

    def continue_playing(self) -> None:
        """Allow continued play after reaching 2048."""
        self.keep_playing = True

    def available_cells(self) -> list[Coord]:
        """Return empty (row, col) cells in 2048.io column-major order (x outer, y inner)."""
        return [
            (r, c)
            for c in range(self.size)
            for r in range(self.size)
            if self.board[r][c] == 0
        ]

    def add_random_tile(self) -> Optional[tuple[Coord, int]]:
        """Spawn a single tile using 2048.io's exact RNG draw order.

        Draws value first (< 0.9 -> 2, else 4), then picks an empty cell
        uniformly from `available_cells()`.
        """
        empty = self.available_cells()
        if not empty:
            return None

        value = 2 if _draw_uniform(self.rng) < SPAWN_TWO_PROB else 4
        idx = int(_draw_uniform(self.rng) * len(empty))
        if idx >= len(empty):  # Defensive guard for non-standard RNGs returning 1.0
            idx = len(empty) - 1
        row, col = empty[idx]
        self.board[row][col] = value
        if value > self.max_tile:
            self.max_tile = value
        return (row, col), value

    def idle_result(self) -> MoveResult:
        """Return a no-op MoveResult reflecting the current state."""
        return MoveResult(
            moved=False,
            score=self.score,
            gained=0,
            max_tile=self.max_tile,
            won=self.won,
            just_won=False,
            over=self.over,
            spawned_pos=None,
            spawned_value=None,
        )

    def afterstate(self, action: int) -> AfterstateResult:
        """Return the deterministic post-slide, pre-spawn afterstate."""
        return slide_board(self.board, action)

    def move(self, action: int) -> MoveResult:
        """Execute a move following 2048.io's exact semantics."""
        if self.is_terminated:
            return self.idle_result()

        prev_won = self.won
        after = slide_board(self.board, action)
        if not after.moved:
            return self.idle_result()

        self.board = [list(row) for row in after.board]
        self.score += after.gained
        if after.max_tile > self.max_tile:
            self.max_tile = after.max_tile
        if after.won_hit:
            self.won = True

        spawned = self.add_random_tile()
        spawned_pos: Optional[Coord] = None
        spawned_value: Optional[int] = None
        if spawned is not None:
            spawned_pos, spawned_value = spawned

        if not self.moves_available():
            self.over = True

        return MoveResult(
            moved=True,
            score=self.score,
            gained=after.gained,
            max_tile=self.max_tile,
            won=self.won,
            just_won=self.won and not prev_won,
            over=self.over,
            spawned_pos=spawned_pos,
            spawned_value=spawned_value,
        )

    def moves_available(self) -> bool:
        """Return True iff at least one empty cell or orthogonal match exists."""
        return has_moves_available(self.board)

    def legal_actions(self) -> list[Action]:
        """Return all actions that would change the board (empty if terminated)."""
        if self.is_terminated:
            return []
        return legal_actions_for_board(self.board)

    def legal_action_mask(self) -> list[bool]:
        """Return a 4-element mask indexed by Action (UP, RIGHT, DOWN, LEFT)."""
        if self.is_terminated:
            return [False, False, False, False]
        return [slide_board(self.board, act).moved for act in _VALID_ACTIONS]

    def get_board(self) -> BoardGrid:
        """Return a deep copy of the current board as row-major lists."""
        return [row[:] for row in self.board]

    def clone(self) -> Game2048:
        """Return an independent deep copy including RNG state."""
        cloned = Game2048.__new__(Game2048)
        cloned.size = self.size
        cloned.rng = _clone_rng(self.rng)
        cloned.keep_playing = self.keep_playing
        cloned.score = self.score
        cloned.won = self.won
        cloned.over = self.over
        cloned.max_tile = self.max_tile
        cloned.board = [row[:] for row in self.board]
        return cloned

    def get_state(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the game state."""
        return {
            "size": self.size,
            "board": self.get_board(),
            "score": self.score,
            "won": self.won,
            "over": self.over,
            "keep_playing": self.keep_playing,
            "max_tile": self.max_tile,
        }

    @classmethod
    def from_state(
        cls,
        state: dict[str, Any],
        seed: Optional[int] = None,
        rng: Optional[Any] = None,
    ) -> Game2048:
        """Restore a Game2048 instance from a snapshot produced by `get_state()`."""
        return cls(
            size=int(state["size"]),
            seed=seed,
            rng=rng,
            keep_playing=bool(state.get("keep_playing", False)),
            board=state["board"],
            score=int(state.get("score", 0)),
            won=bool(state.get("won", False)),
            over=bool(state.get("over", False)),
        )

    def render_ascii(self) -> str:
        """Format the board as a human-readable ASCII grid."""
        width = max(4, len(str(self.max_tile)) + 1)
        sep = "+" + "+".join(["-" * (width + 1)] * self.size) + "+"
        lines = [f"Score: {self.score} | Max Tile: {self.max_tile}"]
        lines.append(sep)
        for row in self.board:
            cells = [f"{v if v else '.':>{width}} " for v in row]
            lines.append("|" + "|".join(cells) + "|")
            lines.append(sep)
        if self.over:
            lines.append("Status: Game Over")
        elif self.won and not self.keep_playing:
            lines.append("Status: You Win! (call continue_playing() to keep going)")
        elif self.won:
            lines.append("Status: Playing past 2048")
        return "\n".join(lines)
