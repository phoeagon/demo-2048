"""Tests for game2048.env (Env2048, VectorEnv2048, encodings)."""

from __future__ import annotations

import math
import unittest

from game2048.engine import Action
from game2048.env import (
    Env2048,
    VectorEnv2048,
    board_to_exponents,
    board_to_normalized_log2,
    board_to_one_hot,
    board_to_values,
)


class TestEnv(unittest.TestCase):
    def test_encodings(self) -> None:
        board = [
            [0, 2, 4, 8],
            [16, 32, 64, 128],
            [256, 512, 1024, 2048],
            [4096, 8192, 65536, 131072],
        ]
        vals = board_to_values(board, use_numpy=False)
        self.assertEqual(vals, board)

        exps = board_to_exponents(board, use_numpy=False)
        self.assertEqual(
            exps,
            [
                [0, 1, 2, 3],
                [4, 5, 6, 7],
                [8, 9, 10, 11],
                [12, 13, 16, 17],
            ],
        )

        norm = board_to_normalized_log2(board, max_exp=17.0, use_numpy=False)
        self.assertEqual(norm[0][0], 0.0)
        self.assertTrue(math.isclose(norm[2][3], 11.0 / 17.0))
        self.assertTrue(math.isclose(norm[3][3], 1.0))

        one_hot = board_to_one_hot(board, num_channels=18, use_numpy=False)
        self.assertEqual(len(one_hot), 18)
        self.assertEqual(len(one_hot[0]), 4)
        self.assertEqual(len(one_hot[0][0]), 4)
        # Check every cell has exactly one hot channel matching its exponent
        for r in range(4):
            for c in range(4):
                col = [one_hot[ch][r][c] for ch in range(18)]
                self.assertEqual(sum(col), 1.0)
                self.assertEqual(col.index(1.0), exps[r][c])

    def test_obs_modes_and_deterministic_seed(self) -> None:
        for mode in ("exponents", "values", "one_hot", "normalized_log2"):
            env_a = Env2048(seed=42, obs_mode=mode, use_numpy=False)
            env_b = Env2048(seed=42, obs_mode=mode, use_numpy=False)
            obs_a, info_a = env_a.reset(seed=42)
            obs_b, info_b = env_b.reset(seed=42)
            self.assertEqual(obs_a, obs_b)
            self.assertEqual(info_a["legal_action_mask"], info_b["legal_action_mask"])
            self.assertIsNone(info_a["afterstate"])

            legal = [i for i, ok in enumerate(info_a["legal_action_mask"]) if ok]
            self.assertTrue(legal)
            step_a = env_a.step(legal[0])
            step_b = env_b.step(legal[0])
            self.assertEqual(step_a, step_b)
            self.assertIsNotNone(step_a[4]["afterstate"])

    def test_reward_modes(self) -> None:
        board = [
            [4, 4, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
        env_score = Env2048(reward_mode="score", use_numpy=False)
        env_score.game = env_score.game.__class__(board=board, seed=1, keep_playing=True)
        _, reward_score, _, _, info_score = env_score.step(Action.LEFT)
        self.assertEqual(reward_score, 8.0)
        self.assertEqual(info_score["gained"], 8)

        env_log = Env2048(reward_mode="log2_score", use_numpy=False)
        env_log.game = env_log.game.__class__(board=board, seed=1, keep_playing=True)
        _, reward_log, _, _, _ = env_log.step(Action.LEFT)
        self.assertEqual(reward_log, 3.0)

    def test_illegal_move_modes(self) -> None:
        locked_left = [
            [2, 4, 0, 0],
            [8, 16, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]

        env_noop = Env2048(illegal_move_mode="noop", illegal_move_penalty=-1.5, use_numpy=False)
        env_noop.game = env_noop.game.__class__(board=locked_left, seed=1, keep_playing=True)
        _, reward, terminated, truncated, info = env_noop.step(Action.LEFT)
        self.assertEqual(reward, -1.5)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info["moved"])
        self.assertIsNone(info["afterstate"])

        env_term = Env2048(illegal_move_mode="terminate", illegal_move_penalty=-5.0, use_numpy=False)
        env_term.game = env_term.game.__class__(board=locked_left, seed=1, keep_playing=True)
        _, reward, terminated, truncated, info = env_term.step(Action.LEFT)
        self.assertEqual(reward, -5.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info["moved"])

        env_raise = Env2048(illegal_move_mode="raise", use_numpy=False)
        env_raise.game = env_raise.game.__class__(board=locked_left, seed=1, keep_playing=True)
        with self.assertRaises(ValueError):
            env_raise.step(Action.LEFT)

    def test_keep_playing_default_true_and_max_steps_truncation(self) -> None:
        board = [
            [1024, 1024, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
        env = Env2048(use_numpy=False)
        env.game = env.game.__class__(board=board, seed=5, keep_playing=True)
        _, _, terminated, truncated, info = env.step(Action.LEFT)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["won"])
        self.assertTrue(info["just_won"])

        env_trunc = Env2048(seed=10, max_steps=1, use_numpy=False)
        _, init_info = env_trunc.reset()
        legal_act = init_info["legal_action_mask"].index(True)
        _, _, terminated, truncated, _ = env_trunc.step(legal_act)
        self.assertFalse(terminated)
        self.assertTrue(truncated)

    def test_afterstate_spawns_and_clone(self) -> None:
        env = Env2048(seed=77, obs_mode="values", use_numpy=False)
        env.reset(seed=77)
        mask = env.legal_action_mask()
        act = mask.index(True)
        after_obs, after_rew, moved = env.afterstate(act)
        self.assertTrue(moved)
        self.assertGreaterEqual(after_rew, 0.0)
        spawns = env.possible_spawns(after_obs)
        self.assertTrue(spawns)
        self.assertTrue(math.isclose(sum(p for _, p in spawns), 1.0, rel_tol=1e-12))

        cloned = env.clone()
        self.assertEqual(env.step(act), cloned.step(act))

    def test_vector_env_auto_reset(self) -> None:
        vec = VectorEnv2048(num_envs=4, seed=101, max_steps=1, use_numpy=False)
        obs_list, info_list = vec.reset(seed=101)
        self.assertEqual(len(obs_list), 4)
        self.assertEqual(len(info_list), 4)

        masks = vec.legal_action_masks()
        actions = [m.index(True) for m in masks]
        next_obs, rewards, terminateds, truncateds, infos = vec.step(actions, auto_reset=True)
        self.assertEqual(len(next_obs), 4)
        self.assertEqual(len(rewards), 4)
        self.assertTrue(all(not t for t in terminateds))
        self.assertTrue(all(tr for tr in truncateds))
        for i, info in enumerate(infos):
            self.assertIn("final_observation", info)
            self.assertIn("final_info", info)
            # Auto-reset occurred so live env step_count is back to 0
            self.assertEqual(vec.envs[i].step_count, 0)
            self.assertEqual(info["final_info"]["step"], 1)


if __name__ == "__main__":
    unittest.main()
