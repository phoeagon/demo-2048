"""Tests for game2048.nn (pure-Python always run; PyTorch tests auto-skip if absent)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from game2048.engine import Action, Game2048, slide_board
from game2048.nn import (
    NUM_SYMMETRIES,
    PRESETS,
    ModelConfig,
    TrainConfig,
    get_preset,
    transform_board_py,
)
from game2048.nn.train import build_arg_parser

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

_ACTION_MAPS: dict[int, dict[Action, Action]] = {
    0: {Action.UP: Action.UP, Action.RIGHT: Action.RIGHT, Action.DOWN: Action.DOWN, Action.LEFT: Action.LEFT},
    1: {Action.UP: Action.RIGHT, Action.RIGHT: Action.DOWN, Action.DOWN: Action.LEFT, Action.LEFT: Action.UP},
    2: {Action.UP: Action.DOWN, Action.RIGHT: Action.LEFT, Action.DOWN: Action.UP, Action.LEFT: Action.RIGHT},
    3: {Action.UP: Action.LEFT, Action.RIGHT: Action.UP, Action.DOWN: Action.RIGHT, Action.LEFT: Action.DOWN},
    4: {Action.UP: Action.UP, Action.RIGHT: Action.LEFT, Action.DOWN: Action.DOWN, Action.LEFT: Action.RIGHT},
    5: {Action.UP: Action.LEFT, Action.RIGHT: Action.DOWN, Action.DOWN: Action.RIGHT, Action.LEFT: Action.UP},
    6: {Action.UP: Action.DOWN, Action.RIGHT: Action.RIGHT, Action.DOWN: Action.UP, Action.LEFT: Action.LEFT},
    7: {Action.UP: Action.RIGHT, Action.RIGHT: Action.UP, Action.DOWN: Action.LEFT, Action.LEFT: Action.DOWN},
}


class TestNNPurePython(unittest.TestCase):
    def test_config_validation_and_round_trip(self) -> None:
        m = ModelConfig()
        t = TrainConfig()
        self.assertEqual(ModelConfig.from_dict(m.to_dict()), m)
        self.assertEqual(TrainConfig.from_dict(t.to_dict()), t)

        with self.assertRaises(ValueError):
            ModelConfig(channels=10, use_line_context=True)
        with self.assertRaises(ValueError):
            ModelConfig(channels=64, norm_groups=6)
        with self.assertRaises(ValueError):
            TrainConfig(gamma=0.0)
        with self.assertRaises(ValueError):
            TrainConfig(replay_capacity=32, batch_size=64)

    def test_presets(self) -> None:
        self.assertEqual(set(PRESETS.keys()), {"fast_cpu", "default_m4", "strong"})
        for name in PRESETS:
            m1, t1 = get_preset(name)
            m2, t2 = get_preset(name)
            self.assertEqual(m1, m2)
            self.assertEqual(t1, t2)
            m1.channels = 32
            self.assertNotEqual(m1.channels, m2.channels)
        with self.assertRaises(ValueError):
            get_preset("nonexistent")

    def test_d4_symmetries_distinct_and_equivariant(self) -> None:
        board = [
            [0, 2, 4, 8],
            [16, 32, 0, 64],
            [128, 2, 2, 0],
            [256, 512, 1024, 2048],
        ]
        seen = set()
        expected_multiset = sorted(v for row in board for v in row)
        for sid in range(NUM_SYMMETRIES):
            tb = transform_board_py(board, sid)
            seen.add(tuple(tuple(row) for row in tb))
            self.assertEqual(sorted(v for row in tb for v in row), expected_multiset)
            for act, mapped_act in _ACTION_MAPS[sid].items():
                after_orig = slide_board(board, act)
                after_trans = slide_board(tb, mapped_act)
                self.assertEqual(
                    transform_board_py(after_orig.board, sid),
                    [list(row) for row in after_trans.board],
                    f"Equivariance failed for sym_id={sid}, act={act}",
                )
                self.assertEqual(after_orig.gained, after_trans.gained)
                self.assertEqual(after_orig.moved, after_trans.moved)

        self.assertEqual(len(seen), 8)
        with self.assertRaises(ValueError):
            transform_board_py(board, 8)

    def test_arg_parser(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--preset",
                "fast_cpu",
                "--device",
                "cpu",
                "--total-steps",
                "5000",
                "--eval-depth",
                "2",
                "--eval-symmetry-avg",
            ]
        )
        self.assertEqual(args.preset, "fast_cpu")
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.total_steps, 5000)
        self.assertEqual(args.eval_depth, 2)
        self.assertTrue(args.eval_symmetry_avg)

    @unittest.skipIf(_HAS_TORCH, "Only verifies graceful error when PyTorch is absent")
    def test_graceful_missing_torch_error(self) -> None:
        from game2048.nn import Board2048Net

        with self.assertRaises(ImportError) as ctx:
            Board2048Net(ModelConfig())
        self.assertIn("pip install -e '.[train]'", str(ctx.exception))


@unittest.skipUnless(_HAS_TORCH, "PyTorch is not installed")
class TestNNWithTorch(unittest.TestCase):
    def test_model_shapes_and_line_context(self) -> None:
        from game2048.nn import Board2048Net

        for use_ctx in (True, False):
            cfg = ModelConfig(
                channels=32,
                num_blocks=2,
                head_channels=16,
                head_hidden=32,
                norm_groups=8,
                use_line_context=use_ctx,
            )
            net = Board2048Net(cfg)
            self.assertGreater(net.count_parameters(), 0)

            single = torch.randint(0, 12, (4, 4), dtype=torch.uint8)
            out_single = net(single)
            self.assertEqual(out_single.shape, ())
            self.assertTrue(torch.isfinite(out_single).all())

            batch_exp = torch.randint(0, 12, (5, 4, 4), dtype=torch.uint8)
            out_exp = net(batch_exp)
            self.assertEqual(out_exp.shape, (5,))
            self.assertTrue(torch.isfinite(out_exp).all())

            batch_oh = torch.zeros((5, 18, 4, 4), dtype=torch.float32)
            batch_oh[:, 0, :, :] = 1.0
            out_oh = net(batch_oh)
            self.assertEqual(out_oh.shape, (5,))
            self.assertTrue(torch.isfinite(out_oh).all())

    def test_torch_symmetries_match_python(self) -> None:
        from game2048.nn import transform_board_torch

        board = [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [8, 9, 10, 11],
            [12, 13, 14, 15],
        ]
        x = torch.tensor(board, dtype=torch.uint8)
        for sid in range(NUM_SYMMETRIES):
            py_res = transform_board_py(board, sid)
            t_res = transform_board_torch(x, sid).tolist()
            self.assertEqual(t_res, py_res, f"Mismatch for sym_id={sid}")

    def test_replay_buffer_wraparound_and_sample(self) -> None:
        from game2048.nn import ReplayBuffer

        buf = ReplayBuffer(capacity=5, size=4)
        board = [[0] * 4 for _ in range(4)]
        next_boards = [board] * 4
        for i in range(8):
            buf.add(board, next_boards, [float(i)] * 4, [True, False, True, False], i == 7)
        self.assertEqual(len(buf), 5)
        batch = buf.sample(4)
        self.assertEqual(batch.afterstates.shape, (4, 4, 4))
        self.assertEqual(batch.afterstates.dtype, torch.uint8)
        self.assertEqual(batch.next_afterstates.shape, (4, 4, 4, 4))
        self.assertEqual(batch.next_rewards.shape, (4, 4))
        self.assertEqual(batch.next_rewards.dtype, torch.float32)
        self.assertEqual(batch.next_legal.dtype, torch.bool)
        self.assertEqual(batch.dones.dtype, torch.bool)

    def test_agent_and_expectimax_legal_actions(self) -> None:
        from game2048.nn import AfterstateAgent, Board2048Net

        net = Board2048Net(
            ModelConfig(channels=32, num_blocks=1, head_channels=8, head_hidden=16, norm_groups=8)
        )
        agent = AfterstateAgent(net, device="cpu")
        game = Game2048(seed=42)
        legal = game.legal_actions()
        self.assertIn(agent.select_action(game, symmetry_avg=False), legal)
        self.assertIn(agent.select_action(game, symmetry_avg=True), legal)
        self.assertIn(agent.select_action_expectimax(game, depth=2), legal)

    def test_trainer_smoke_save_resume(self) -> None:
        from game2048.nn import Trainer

        with tempfile.TemporaryDirectory() as tmpdir:
            m_cfg = ModelConfig(
                channels=32, num_blocks=1, head_channels=8, head_hidden=16, norm_groups=8
            )
            t_cfg = TrainConfig(
                num_envs=4,
                total_env_steps=64,
                warmup_steps=16,
                train_every_env_steps=8,
                updates_per_step=1,
                batch_size=8,
                replay_capacity=128,
                eval_every_steps=32,
                eval_episodes=2,
                log_every_steps=32,
                save_dir=tmpdir,
                device="cpu",
            )
            trainer = Trainer(m_cfg, t_cfg)
            metrics = trainer.train()
            self.assertIn("mean_score", metrics)
            self.assertTrue((Path(tmpdir) / "latest.pt").exists())
            self.assertTrue((Path(tmpdir) / "best.pt").exists())
            self.assertTrue((Path(tmpdir) / "metrics.jsonl").exists())

            resumed = Trainer(m_cfg, t_cfg)
            resumed.load_checkpoint(Path(tmpdir) / "latest.pt")
            self.assertEqual(resumed.env_steps, trainer.env_steps)
            self.assertEqual(resumed.num_updates, trainer.num_updates)


if __name__ == "__main__":
    unittest.main()
