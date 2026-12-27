"""Differential parity & statistical tests against https://2048.io/ JS logic."""

from __future__ import annotations

import math
import random
import unittest
from typing import Any, Optional

from game2048.engine import Game2048

# Verbatim Python transcription of https://2048.io/assets/index-Cd1jmwBe.js
_AD = 2048
_ND = {
    0: {"x": 0, "y": -1},
    1: {"x": 1, "y": 0},
    2: {"x": 0, "y": 1},
    3: {"x": -1, "y": 0},
}


class _Tile:
    def __init__(self, position: dict[str, int], value: int = 2) -> None:
        self.x = position["x"]
        self.y = position["y"]
        self.value = value
        self.previousPosition: Optional[dict[str, int]] = None
        self.mergedFrom: Optional[list[_Tile]] = None

    def savePosition(self) -> None:
        self.previousPosition = {"x": self.x, "y": self.y}

    def updatePosition(self, position: dict[str, int]) -> None:
        self.x = position["x"]
        self.y = position["y"]


class _Grid:
    def __init__(self, size: int, previous_state: Optional[list[list[Any]]] = None) -> None:
        self.size = size
        self.cells = self.fromState(previous_state) if previous_state else self.empty()

    def empty(self) -> list[list[Optional[_Tile]]]:
        return [[None for _ in range(self.size)] for _ in range(self.size)]

    def fromState(self, state: list[list[Any]]) -> list[list[Optional[_Tile]]]:
        cells: list[list[Optional[_Tile]]] = []
        for x in range(self.size):
            col: list[Optional[_Tile]] = []
            for y in range(self.size):
                val = state[x][y]
                col.append(_Tile({"x": x, "y": y}, val) if val else None)
            cells.append(col)
        return cells

    def eachCell(self, callback: Any) -> None:
        for x in range(self.size):
            for y in range(self.size):
                callback(x, y, self.cells[x][y])

    def availableCells(self) -> list[dict[str, int]]:
        cells: list[dict[str, int]] = []
        self.eachCell(lambda x, y, tile: None if tile else cells.append({"x": x, "y": y}))
        return cells

    def randomAvailableCell(self, rng: Any) -> Optional[dict[str, int]]:
        cells = self.availableCells()
        if cells:
            return cells[math.floor(rng.next() * len(cells))]
        return None

    def cellsAvailable(self) -> bool:
        return len(self.availableCells()) > 0

    def cellAvailable(self, cell: dict[str, int]) -> bool:
        return self.cellContent(cell) is None

    def withinBounds(self, pos: dict[str, int]) -> bool:
        return 0 <= pos["x"] < self.size and 0 <= pos["y"] < self.size

    def cellContent(self, cell: dict[str, int]) -> Optional[_Tile]:
        if self.withinBounds(cell):
            return self.cells[cell["x"]][cell["y"]]
        return None

    def insertTile(self, tile: _Tile) -> None:
        self.cells[tile.x][tile.y] = tile

    def removeTile(self, tile: _Tile) -> None:
        self.cells[tile.x][tile.y] = None


class Reference2048IO:
    """Direct transcription of class `an` in https://2048.io/assets/index-Cd1jmwBe.js."""

    def __init__(self, rng: Any, size: int = 4, state: Optional[dict[str, Any]] = None) -> None:
        self.rng = rng
        self.size = size
        self.score = 0
        self.over = False
        self.won = False
        self.keepPlaying = False
        self.maxTile = 0
        self.startTiles = 2
        if state:
            self.grid = _Grid(size, state["grid"])
            self.score = state.get("score", 0)
            self.over = state.get("over", False)
            self.won = state.get("won", False)
            self.keepPlaying = state.get("keepPlaying", False)
        else:
            self.grid = _Grid(size)
            self.addStartTiles()
        self.maxTile = self.computeMaxTile()

    def computeMaxTile(self) -> int:
        m = 0
        for x in range(self.size):
            for y in range(self.size):
                tile = self.grid.cells[x][y]
                if tile and tile.value > m:
                    m = tile.value
        return m

    def addStartTiles(self) -> None:
        for _ in range(self.startTiles):
            self.addRandomTile()

    def addRandomTile(self) -> None:
        if not self.grid.cellsAvailable():
            return
        value = 2 if self.rng.next() < 0.9 else 4
        cell = self.grid.randomAvailableCell(self.rng)
        if cell:
            self.grid.insertTile(_Tile(cell, value))
            if value > self.maxTile:
                self.maxTile = value

    def isTerminated(self) -> bool:
        return self.over or (self.won and not self.keepPlaying)

    def continuePlaying(self) -> None:
        self.keepPlaying = True

    def idleResult(self) -> dict[str, Any]:
        return {
            "moved": False,
            "score": self.score,
            "gained": 0,
            "maxTile": self.maxTile,
            "won": self.won,
            "justWon": False,
            "over": self.over,
        }

    def prepareTiles(self) -> None:
        def _prep(_x: int, _y: int, tile: Optional[_Tile]) -> None:
            if tile:
                tile.mergedFrom = None
                tile.savePosition()

        self.grid.eachCell(_prep)

    def moveTile(self, tile: _Tile, cell: dict[str, int]) -> None:
        self.grid.removeTile(tile)
        tile.updatePosition(cell)
        self.grid.insertTile(tile)

    def buildTraversals(self, vec: dict[str, int]) -> dict[str, list[int]]:
        traversals = {"x": list(range(self.size)), "y": list(range(self.size))}
        if vec["x"] == 1:
            traversals["x"].reverse()
        if vec["y"] == 1:
            traversals["y"].reverse()
        return traversals

    def findFarthestPosition(self, cell: dict[str, int], vec: dict[str, int]) -> dict[str, dict[str, int]]:
        while True:
            previous = cell
            cell = {"x": previous["x"] + vec["x"], "y": previous["y"] + vec["y"]}
            if not (self.grid.withinBounds(cell) and self.grid.cellAvailable(cell)):
                break
        return {"farthest": previous, "next": cell}

    def movesAvailable(self) -> bool:
        return self.grid.cellsAvailable() or self.tileMatchesAvailable()

    def tileMatchesAvailable(self) -> bool:
        for x in range(self.size):
            for y in range(self.size):
                tile = self.grid.cellContent({"x": x, "y": y})
                if tile:
                    for direction in (0, 1, 2, 3):
                        vec = _ND[direction]
                        other = self.grid.cellContent({"x": x + vec["x"], "y": y + vec["y"]})
                        if other and other.value == tile.value:
                            return True
        return False

    def move(self, direction: int) -> dict[str, Any]:
        if self.isTerminated():
            return self.idleResult()
        vec = _ND[direction]
        traversals = self.buildTraversals(vec)
        prev_won = self.won
        moved = False
        gained = 0
        self.prepareTiles()

        for x in traversals["x"]:
            for y in traversals["y"]:
                cell = {"x": x, "y": y}
                tile = self.grid.cellContent(cell)
                if not tile:
                    continue
                positions = self.findFarthestPosition(cell, vec)
                nxt = self.grid.cellContent(positions["next"])
                if nxt and nxt.value == tile.value and not nxt.mergedFrom:
                    merged = _Tile(positions["next"], tile.value * 2)
                    merged.mergedFrom = [tile, nxt]
                    self.grid.insertTile(merged)
                    self.grid.removeTile(tile)
                    tile.updatePosition(positions["next"])
                    self.score += merged.value
                    gained += merged.value
                    if merged.value > self.maxTile:
                        self.maxTile = merged.value
                    if merged.value == _AD:
                        self.won = True
                else:
                    self.moveTile(tile, positions["farthest"])
                if not (cell["x"] == tile.x and cell["y"] == tile.y):
                    moved = True

        if moved:
            self.addRandomTile()
            if not self.movesAvailable():
                self.over = True

        return {
            "moved": moved,
            "score": self.score,
            "gained": gained,
            "maxTile": self.maxTile,
            "won": self.won,
            "justWon": self.won and not prev_won,
            "over": self.over,
        }

    def to_row_major(self) -> list[list[int]]:
        """Convert cells[x][y] to row-major board[row][col] (row=y, col=x)."""
        return [
            [self.grid.cells[x][y].value if self.grid.cells[x][y] else 0 for x in range(self.size)]
            for y in range(self.size)
        ]


class LCG:
    """Simple deterministic Linear Congruential Generator exposing .next()."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def next(self) -> float:
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state / 4294967296.0


def _row_major_to_col_major(board: list[list[int]]) -> list[list[int]]:
    size = len(board)
    return [[board[y][x] for y in range(size)] for x in range(size)]


class TestParity2048IO(unittest.TestCase):
    def _assert_equal_state(
        self,
        ref: Reference2048IO,
        game: Game2048,
        ref_res: dict[str, Any],
        game_res: Any,
        context: str,
    ) -> None:
        self.assertEqual(game.board, ref.to_row_major(), f"Board mismatch ({context})")
        self.assertEqual(game_res.moved, ref_res["moved"], f"moved mismatch ({context})")
        self.assertEqual(game_res.score, ref_res["score"], f"score mismatch ({context})")
        self.assertEqual(game_res.gained, ref_res["gained"], f"gained mismatch ({context})")
        self.assertEqual(game_res.max_tile, ref_res["maxTile"], f"max_tile mismatch ({context})")
        self.assertEqual(game_res.won, ref_res["won"], f"won mismatch ({context})")
        self.assertEqual(game_res.just_won, ref_res["justWon"], f"just_won mismatch ({context})")
        self.assertEqual(game_res.over, ref_res["over"], f"over mismatch ({context})")
        self.assertEqual(game.is_terminated, ref.isTerminated(), f"is_terminated mismatch ({context})")

    def test_differential_fuzz_320_games(self) -> None:
        action_picker = random.Random(204800)
        for seed in range(320):
            keep_playing = seed % 2 == 0
            ref_rng = LCG(seed + 1)
            game_rng = LCG(seed + 1)
            ref = Reference2048IO(ref_rng)
            game = Game2048(rng=game_rng, keep_playing=keep_playing)
            if keep_playing:
                ref.continuePlaying()

            self.assertEqual(game.board, ref.to_row_major(), f"Initial board mismatch seed={seed}")
            self.assertEqual(game.max_tile, ref.maxTile)

            steps = 0
            while not ref.isTerminated() and steps < 500:
                action = action_picker.randrange(4)
                ref_res = ref.move(action)
                game_res = game.move(action)
                self._assert_equal_state(ref, game, ref_res, game_res, f"seed={seed}, step={steps}, act={action}")
                steps += 1

            # Verify post-termination no-op behavior
            for action in (0, 1, 2, 3):
                ref_res = ref.move(action)
                game_res = game.move(action)
                self._assert_equal_state(ref, game, ref_res, game_res, f"terminated seed={seed}, act={action}")

    def test_differential_2048_win_and_continue(self) -> None:
        scenarios = [
            [
                [1024, 1024, 0, 0],
                [512, 256, 128, 64],
                [2, 2, 2, 2],
                [0, 4, 4, 4],
            ],
            [
                [0, 1024, 0, 1024],
                [1024, 1024, 0, 0],
                [2, 0, 2, 2],
                [4, 4, 8, 8],
            ],
        ]
        for idx, start_board in enumerate(scenarios):
            ref_rng = LCG(9001 + idx)
            game_rng = LCG(9001 + idx)
            ref = Reference2048IO(ref_rng, state={"grid": _row_major_to_col_major(start_board)})
            game = Game2048(board=start_board, rng=game_rng, keep_playing=False)

            for act in (3, 1, 0, 2):
                ref_res = ref.move(act)
                game_res = game.move(act)
                self._assert_equal_state(ref, game, ref_res, game_res, f"win_scenario={idx}, paused act={act}")

            ref.continuePlaying()
            game.continue_playing()
            for step, act in enumerate((1, 2, 3, 0, 3, 2, 1, 0)):
                ref_res = ref.move(act)
                game_res = game.move(act)
                self._assert_equal_state(ref, game, ref_res, game_res, f"win_scenario={idx}, cont step={step}")

    def test_spawn_value_distribution_and_cell_uniformity(self) -> None:
        trials = 40000
        rng = random.Random(12345)

        # 1) Empty 4x4 board (16 empty cells)
        value_counts = {2: 0, 4: 0}
        cell_counts = [0] * 16
        for _ in range(trials):
            game = Game2048(board=[[0] * 4 for _ in range(4)], rng=rng)
            spawned = game.add_random_tile()
            self.assertIsNotNone(spawned)
            (r, c), val = spawned  # type: ignore[misc]
            value_counts[val] += 1
            cell_counts[r * 4 + c] += 1

        p2 = value_counts[2] / trials
        p4 = value_counts[4] / trials
        self.assertGreaterEqual(p2, 0.892)
        self.assertLessEqual(p2, 0.908)
        self.assertGreaterEqual(p4, 0.092)
        self.assertLessEqual(p4, 0.108)

        expected_empty = trials / 16.0
        chi2_empty = sum((cnt - expected_empty) ** 2 / expected_empty for cnt in cell_counts)
        # Critical value for df=15, alpha=0.001 is 37.697
        self.assertLess(chi2_empty, 37.697)

        # 2) Partially filled board (9 empty cells)
        partial = [
            [2, 0, 4, 0],
            [0, 8, 0, 16],
            [32, 0, 0, 0],
            [0, 64, 128, 0],
        ]
        empty_positions = [(r, c) for r in range(4) for c in range(4) if partial[r][c] == 0]
        self.assertEqual(len(empty_positions), 9)
        partial_counts = {pos: 0 for pos in empty_positions}
        for _ in range(trials):
            game = Game2048(board=partial, rng=rng)
            spawned = game.add_random_tile()
            self.assertIsNotNone(spawned)
            pos, _val = spawned  # type: ignore[misc]
            partial_counts[pos] += 1

        expected_partial = trials / 9.0
        chi2_partial = sum((cnt - expected_partial) ** 2 / expected_partial for cnt in partial_counts.values())
        # Critical value for df=8, alpha=0.001 is 26.124
        self.assertLess(chi2_partial, 26.124)


if __name__ == "__main__":
    unittest.main()
