"""Unit tests for game2048.engine."""

from __future__ import annotations

import math
import unittest

from game2048.engine import (
    Action,
    Game2048,
    collapse_line_left,
    has_moves_available,
    possible_spawns,
    slide_board,
)


class FixedRNG:
    """Deterministic RNG yielding pre-programmed floats in [0, 1)."""

    def __init__(self, values: list[float]) -> None:
        self._values = list(values)
        self._idx = 0

    def next(self) -> float:
        if self._idx >= len(self._values):
            raise AssertionError("FixedRNG exhausted unexpectedly.")
        val = self._values[self._idx]
        self._idx += 1
        return val


class TestEngine(unittest.TestCase):
    def test_initialization(self) -> None:
        game = Game2048(seed=42)
        self.assertEqual(game.size, 4)
        self.assertEqual(game.score, 0)
        self.assertFalse(game.won)
        self.assertFalse(game.over)
        self.assertFalse(game.keep_playing)
        self.assertFalse(game.is_terminated)

        tiles = [v for row in game.board for v in row if v != 0]
        self.assertEqual(len(tiles), 2)
        self.assertTrue(all(v in (2, 4) for v in tiles))
        self.assertEqual(game.max_tile, max(tiles))

    def test_collapse_line_left_edge_cases(self) -> None:
        self.assertEqual(collapse_line_left((0, 0, 0, 0)), ((0, 0, 0, 0), 0, False))
        self.assertEqual(collapse_line_left((2, 2, 2, 0)), ((4, 2, 0, 0), 4, False))
        self.assertEqual(collapse_line_left((0, 2, 2, 2)), ((4, 2, 0, 0), 4, False))
        self.assertEqual(collapse_line_left((2, 0, 2, 2)), ((4, 2, 0, 0), 4, False))
        self.assertEqual(collapse_line_left((2, 2, 0, 2)), ((4, 2, 0, 0), 4, False))
        self.assertEqual(collapse_line_left((2, 2, 2, 2)), ((4, 4, 0, 0), 8, False))
        self.assertEqual(collapse_line_left((4, 2, 2, 0)), ((4, 4, 0, 0), 4, False))
        self.assertEqual(collapse_line_left((0, 2, 2, 4)), ((4, 4, 0, 0), 4, False))
        self.assertEqual(collapse_line_left((1024, 1024, 0, 0)), ((2048, 0, 0, 0), 2048, True))

    def test_three_consecutive_equal_tiles_all_directions(self) -> None:
        # RIGHT: leading (rightmost) two merge
        for row in ([2, 2, 2, 0], [0, 2, 2, 2], [2, 0, 2, 2], [2, 2, 0, 2]):
            board = [row, [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
            after = slide_board(board, Action.RIGHT)
            self.assertEqual(after.board[0], (0, 0, 2, 4))
            self.assertEqual(after.gained, 4)
            self.assertTrue(after.moved)

        # LEFT: leading (leftmost) two merge
        for row in ([2, 2, 2, 0], [0, 2, 2, 2], [2, 0, 2, 2], [2, 2, 0, 2]):
            board = [row, [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
            after = slide_board(board, Action.LEFT)
            self.assertEqual(after.board[0], (4, 2, 0, 0))
            self.assertEqual(after.gained, 4)
            self.assertTrue(after.moved)

        # UP: leading (topmost) two merge
        for col_vals in ([2, 2, 2, 0], [0, 2, 2, 2], [2, 0, 2, 2], [2, 2, 0, 2]):
            board = [[col_vals[r], 0, 0, 0] for r in range(4)]
            after = slide_board(board, Action.UP)
            self.assertEqual(tuple(after.board[r][0] for r in range(4)), (4, 2, 0, 0))
            self.assertEqual(after.gained, 4)

        # DOWN: leading (bottommost) two merge
        for col_vals in ([2, 2, 2, 0], [0, 2, 2, 2], [2, 0, 2, 2], [2, 2, 0, 2]):
            board = [[col_vals[r], 0, 0, 0] for r in range(4)]
            after = slide_board(board, Action.DOWN)
            self.assertEqual(tuple(after.board[r][0] for r in range(4)), (0, 0, 2, 4))
            self.assertEqual(after.gained, 4)

    def test_four_consecutive_equal_tiles_all_directions(self) -> None:
        row_board = [[2, 2, 2, 2], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        self.assertEqual(slide_board(row_board, Action.LEFT).board[0], (4, 4, 0, 0))
        self.assertEqual(slide_board(row_board, Action.LEFT).gained, 8)
        self.assertEqual(slide_board(row_board, Action.RIGHT).board[0], (0, 0, 4, 4))
        self.assertEqual(slide_board(row_board, Action.RIGHT).gained, 8)

        col_board = [[2, 0, 0, 0], [2, 0, 0, 0], [2, 0, 0, 0], [2, 0, 0, 0]]
        up_after = slide_board(col_board, Action.UP)
        down_after = slide_board(col_board, Action.DOWN)
        self.assertEqual(tuple(up_after.board[r][0] for r in range(4)), (4, 4, 0, 0))
        self.assertEqual(up_after.gained, 8)
        self.assertEqual(tuple(down_after.board[r][0] for r in range(4)), (0, 0, 4, 4))
        self.assertEqual(down_after.gained, 8)

    def test_no_double_merging_chaining(self) -> None:
        cases = [
            ([4, 2, 2, 0], Action.RIGHT, (0, 0, 4, 4), 4),
            ([0, 2, 2, 4], Action.LEFT, (4, 4, 0, 0), 4),
            ([2, 2, 4, 0], Action.RIGHT, (0, 0, 4, 4), 4),
            ([4, 4, 8, 0], Action.RIGHT, (0, 0, 8, 8), 8),
            ([0, 8, 4, 4], Action.LEFT, (8, 8, 0, 0), 8),
        ]
        for row, action, expected_row, expected_gained in cases:
            board = [row, [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
            after = slide_board(board, action)
            self.assertEqual(after.board[0], expected_row)
            self.assertEqual(after.gained, expected_gained)

    def test_invalid_move_spawns_no_tile(self) -> None:
        board = [
            [2, 4, 0, 0],
            [8, 16, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
        game = Game2048(board=board, seed=7)
        before = game.get_board()
        res = game.move(Action.LEFT)
        self.assertFalse(res.moved)
        self.assertEqual(res.gained, 0)
        self.assertIsNone(res.spawned_pos)
        self.assertIsNone(res.spawned_value)
        self.assertEqual(game.board, before)
        self.assertEqual(game.score, 0)
        self.assertFalse(game.over)

    def test_win_spawns_tile_and_pauses_until_continue(self) -> None:
        board = [
            [1024, 1024, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
        rng = FixedRNG([0.0, 0.0, 0.0, 0.0])  # always spawns 2 at first empty cell
        game = Game2048(board=board, rng=rng, keep_playing=False)

        res = game.move(Action.LEFT)
        self.assertTrue(res.moved)
        self.assertTrue(res.won)
        self.assertTrue(res.just_won)
        self.assertFalse(res.over)
        self.assertEqual(res.gained, 2048)
        self.assertEqual(res.score, 2048)
        self.assertEqual(res.max_tile, 2048)
        # Spawn still happens on the winning move
        self.assertEqual(res.spawned_value, 2)
        self.assertIsNotNone(res.spawned_pos)
        self.assertEqual(sum(1 for r in game.board for v in r if v != 0), 2)
        self.assertTrue(game.is_terminated)

        # Moves are no-ops while paused at win screen
        board_at_win = game.get_board()
        noop = game.move(Action.RIGHT)
        self.assertFalse(noop.moved)
        self.assertFalse(noop.just_won)
        self.assertTrue(noop.won)
        self.assertEqual(game.board, board_at_win)

        # Continue playing unlocks further moves
        game.continue_playing()
        self.assertFalse(game.is_terminated)
        cont = game.move(Action.RIGHT)
        self.assertTrue(cont.moved)
        self.assertTrue(cont.won)
        self.assertFalse(cont.just_won)

    def test_simultaneous_win_and_game_over(self) -> None:
        board = [
            [1024, 1024, 4, 8],
            [16, 32, 64, 128],
            [256, 512, 16, 32],
            [64, 128, 256, 512],
        ]
        # Spawning a 4 into (0, 3) leaves no adjacent matches (neighbors are 8 and 128)
        rng = FixedRNG([0.95, 0.0])
        game = Game2048(board=board, rng=rng, keep_playing=False)
        res = game.move(Action.LEFT)
        self.assertTrue(res.moved)
        self.assertTrue(res.won)
        self.assertTrue(res.just_won)
        self.assertTrue(res.over)
        self.assertEqual(res.spawned_pos, (0, 3))
        self.assertEqual(res.spawned_value, 4)

    def test_game_over_detection(self) -> None:
        full_no_match = [
            [2, 4, 8, 16],
            [32, 64, 128, 256],
            [512, 1024, 2, 4],
            [8, 16, 32, 64],
        ]
        self.assertFalse(has_moves_available(full_no_match))

        horiz_match = [row[:] for row in full_no_match]
        horiz_match[2][3] = 2
        self.assertTrue(has_moves_available(horiz_match))

        vert_match = [row[:] for row in full_no_match]
        vert_match[3][1] = 1024
        self.assertTrue(has_moves_available(vert_match))

        # 15 tiles where spawn fills the 16th cell and ends the game
        almost_over = [
            [2, 4, 8, 16],
            [32, 64, 128, 256],
            [512, 1024, 2, 4],
            [8, 16, 32, 0],
        ]
        # Right shift on row 3? No, all rows locked except shifting row 3 into (3,3).
        # Let's spawn a 2 at (3,0) after moving RIGHT on row 3 (neighbors 8 and 512 -> no match).
        rng = FixedRNG([0.0, 0.0])  # value=2, only empty cell (3,0)
        game = Game2048(board=almost_over, rng=rng)
        res = game.move(Action.RIGHT)
        self.assertTrue(res.moved)
        self.assertEqual(res.spawned_pos, (3, 0))
        self.assertEqual(res.spawned_value, 2)
        self.assertTrue(res.over)

    def test_high_tile_no_overflow(self) -> None:
        board = [
            [65536, 65536, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
        after = slide_board(board, Action.LEFT)
        self.assertEqual(after.board[0], (131072, 0, 0, 0))
        self.assertEqual(after.gained, 131072)
        self.assertEqual(after.max_tile, 131072)
        self.assertFalse(after.won_hit)

    def test_possible_spawns(self) -> None:
        board = [
            [2, 4, 8, 16],
            [32, 64, 128, 256],
            [512, 0, 2, 4],
            [8, 16, 32, 0],
        ]
        outcomes = possible_spawns(board)
        self.assertEqual(len(outcomes), 4)  # 2 empty cells * {2, 4}
        total_prob = sum(p for _, p in outcomes)
        self.assertTrue(math.isclose(total_prob, 1.0, rel_tol=1e-12, abs_tol=1e-12))

        probs_two = [p for b, p in outcomes if b[2][1] == 2 or b[3][3] == 2]
        probs_four = [p for b, p in outcomes if b[2][1] == 4 or b[3][3] == 4]
        self.assertEqual(len(probs_two), 2)
        self.assertEqual(len(probs_four), 2)
        for p in probs_two:
            self.assertTrue(math.isclose(p, 0.45))
        for p in probs_four:
            self.assertTrue(math.isclose(p, 0.05))

    def test_clone_and_state_round_trip(self) -> None:
        game = Game2048(seed=99)
        cloned = game.clone()
        legal = game.legal_actions()
        self.assertTrue(legal)

        r1 = game.move(legal[0])
        r2 = cloned.move(legal[0])
        self.assertEqual(r1, r2)
        self.assertEqual(game.board, cloned.board)

        # Diverge after cloning
        next_legal = game.legal_actions()
        if next_legal:
            game.move(next_legal[0])
            self.assertNotEqual(game.board, cloned.board)

        snapshot = game.get_state()
        restored = Game2048.from_state(snapshot, seed=123)
        self.assertEqual(restored.get_state(), snapshot)
        self.assertEqual(restored.board, game.board)

    def test_invalid_action_raises(self) -> None:
        game = Game2048(seed=1)
        for bad in (-1, 4, 99, True, "left"):  # type: ignore[list-item]
            with self.assertRaises(ValueError):
                game.move(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
