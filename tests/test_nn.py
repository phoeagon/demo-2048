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
        self.assertTrue({"fast_cpu", "default_m4", "strong"}.issubset(PRESETS.keys()))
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
                "--train-every",
                "32",
                "--updates-per-step",
                "2",
                "--no-stratified-eps",
                "--no-amp",
                "--eval-depth",
                "2",
                "--eval-symmetry-avg",
            ]
        )
        self.assertEqual(args.preset, "fast_cpu")
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.total_steps, 5000)
        self.assertEqual(args.train_every, 32)
        self.assertEqual(args.updates_per_step, 2)
        self.assertTrue(args.no_stratified_eps)
        self.assertTrue(args.no_amp)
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

    def test_stratified_epsilons_and_per_env_selection(self) -> None:
        import random
        from game2048.nn import AfterstateAgent, Board2048Net, Trainer

        with tempfile.TemporaryDirectory() as tmpdir:
            m_cfg = ModelConfig(
                channels=32, num_blocks=1, head_channels=8, head_hidden=16, norm_groups=8
            )
            t_cfg = TrainConfig(
                num_envs=8,
                batch_size=8,
                replay_capacity=64,
                eps_start=0.12,
                eps_end=0.01,
                eps_decay_steps=1000,
                stratified_eps=True,
                save_dir=tmpdir,
                device="cpu",
            )
            trainer = Trainer(m_cfg, t_cfg)
            eps_list = trainer.epsilons_for_step(0)
            self.assertEqual(len(eps_list), 8)
            self.assertEqual(eps_list[:2], [0.0, 0.0])
            self.assertAlmostEqual(eps_list[2], 0.01)
            self.assertAlmostEqual(eps_list[-1], 0.12)

            t_cfg.stratified_eps = False
            self.assertEqual(trainer.epsilons_for_step(0), [0.12] * 8)

            net = Board2048Net(m_cfg)
            agent = AfterstateAgent(net, device="cpu")
            games = [Game2048(seed=10 + i) for i in range(4)]
            boards = [g.board for g in games]
            actions, _, _ = agent.select_actions_batch(
                boards, epsilon=[0.0, 1.0, 0.0, 1.0], rng=random.Random(7)
            )
            for g, a in zip(games, actions):
                self.assertIn(a, g.legal_actions())
            with self.assertRaises(ValueError):
                agent.select_actions_batch(boards, epsilon=[0.0, 0.1])

    def test_batched_evaluate_policy_matches_serial(self) -> None:
        import random
        import statistics
        from game2048.nn import AfterstateAgent, Board2048Net

        torch.manual_seed(123)
        net = Board2048Net(
            ModelConfig(channels=32, num_blocks=1, head_channels=8, head_hidden=16, norm_groups=8)
        )
        agent = AfterstateAgent(net, device="cpu")
        batched = agent.evaluate_policy(num_episodes=6, seed=99, depth=1, symmetry_avg=False)

        seeder = random.Random(99)
        scores = []
        steps_list = []
        max_tiles = []
        for _ in range(6):
            g = Game2048(size=4, seed=seeder.randrange(0, 2**32), keep_playing=True)
            steps = 0
            while not g.is_terminated:
                act = agent.select_action(g, epsilon=0.0, symmetry_avg=False)
                if not g.move(act).moved:
                    break
                steps += 1
            scores.append(g.score)
            steps_list.append(steps)
            max_tiles.append(g.max_tile)

        self.assertEqual(batched["mean_score"], float(statistics.mean(scores)))
        self.assertEqual(batched["median_score"], float(statistics.median(scores)))
        self.assertEqual(batched["max_score"], int(max(scores)))
        self.assertEqual(batched["mean_steps"], float(statistics.mean(steps_list)))
        self.assertEqual(batched["max_tile"], int(max(max_tiles)))

    def test_batched_expectimax_matches_serial(self) -> None:
        import random
        import statistics
        from game2048.nn import AfterstateAgent, Board2048Net

        torch.manual_seed(321)
        net = Board2048Net(
            ModelConfig(channels=32, num_blocks=1, head_channels=8, head_hidden=16, norm_groups=8)
        )
        agent = AfterstateAgent(net, device="cpu")

        # Chunking parity check
        sample_exps = torch.randint(0, 10, (10, 4, 4), dtype=torch.uint8)
        for sym_avg in (False, True):
            full = agent.evaluate_afterstates(sample_exps, symmetry_avg=sym_avg, max_batch_size=1000)
            chunked = agent.evaluate_afterstates(sample_exps, symmetry_avg=sym_avg, max_batch_size=3)
            self.assertLess(float((full - chunked).abs().max().item()), 1e-5)

        # Batched depth=2 vs serial depth=2 on identical seeds
        batched = agent.evaluate_policy(num_episodes=2, seed=77, depth=2, symmetry_avg=False)
        seeder = random.Random(77)
        scores = []
        steps_list = []
        max_tiles = []
        for _ in range(2):
            g = Game2048(size=4, seed=seeder.randrange(0, 2**32), keep_playing=True)
            steps = 0
            while not g.is_terminated:
                act = agent.select_action_expectimax(g, depth=2, symmetry_avg=False)
                if not g.move(act).moved:
                    break
                steps += 1
            scores.append(g.score)
            steps_list.append(steps)
            max_tiles.append(g.max_tile)

        self.assertEqual(batched["mean_score"], float(statistics.mean(scores)))
        self.assertEqual(batched["median_score"], float(statistics.median(scores)))
        self.assertEqual(batched["max_score"], int(max(scores)))
        self.assertEqual(batched["mean_steps"], float(statistics.mean(steps_list)))
        self.assertEqual(batched["max_tile"], int(max(max_tiles)))

    def test_sparse_td_loss_matches_full_reference(self) -> None:
        import torch.nn.functional as F
        from game2048.nn import Trainer, TransitionBatch

        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as tmpdir:
            m_cfg = ModelConfig(
                channels=32, num_blocks=1, head_channels=8, head_hidden=16, norm_groups=8
            )
            for double_td in (True, False):
                t_cfg = TrainConfig(
                    num_envs=4,
                    batch_size=8,
                    replay_capacity=64,
                    augment_symmetry=False,
                    double_td=double_td,
                    use_amp=False,
                    save_dir=tmpdir,
                    device="cpu",
                )
                trainer = Trainer(m_cfg, t_cfg)
                cur = torch.randint(0, 10, (8, 4, 4), dtype=torch.uint8)
                nxt = torch.randint(0, 10, (8, 4, 4, 4), dtype=torch.uint8)
                rews = torch.rand((8, 4), dtype=torch.float32) * 1024.0
                legal = torch.tensor(
                    [
                        [True, False, True, False],
                        [False, True, True, True],
                        [True, True, True, True],
                        [False, False, False, False],  # terminal
                        [True, False, False, False],
                        [False, True, False, True],
                        [False, False, False, False],  # terminal
                        [True, True, False, True],
                    ],
                    dtype=torch.bool,
                )
                dones = torch.tensor(
                    [False, False, False, True, False, False, True, False], dtype=torch.bool
                )
                batch = TransitionBatch(cur, nxt, rews, legal, dones)

                sparse_loss = trainer.compute_td_loss(batch)

                # Naive full-grid reference
                pred_v = trainer.online_net(cur).to(torch.float32)
                scaled_r = rews * t_cfg.reward_scale
                flat_nxt = nxt.reshape(32, 4, 4)
                with torch.no_grad():
                    t_next_v = trainer.target_net(flat_nxt).reshape(8, 4)
                    if double_td:
                        o_next_v = trainer.online_net(flat_nxt).reshape(8, 4)
                        o_q = (scaled_r + t_cfg.gamma * o_next_v).masked_fill(~legal, -1e9)
                        best_a = o_q.argmax(dim=1, keepdim=True)
                        chosen_r = scaled_r.gather(1, best_a).squeeze(1)
                        chosen_v = t_next_v.gather(1, best_a).squeeze(1)
                        boot = chosen_r + t_cfg.gamma * chosen_v
                    else:
                        t_q = (scaled_r + t_cfg.gamma * t_next_v).masked_fill(~legal, -1e9)
                        boot = t_q.max(dim=1).values
                    ref_target = torch.where(dones, torch.zeros_like(boot), boot)
                ref_loss = F.smooth_l1_loss(pred_v, ref_target, beta=t_cfg.huber_beta)
                self.assertTrue(torch.isfinite(sparse_loss))
                self.assertLess(float((sparse_loss - ref_loss).abs().item()), 1e-6)

                # All-terminal edge case (no legal moves, all done)
                all_done = TransitionBatch(
                    cur,
                    nxt,
                    rews,
                    torch.zeros_like(legal),
                    torch.ones_like(dones),
                )
                all_done_loss = trainer.compute_td_loss(all_done)
                self.assertTrue(torch.isfinite(all_done_loss))


if __name__ == "__main__":
    unittest.main()
