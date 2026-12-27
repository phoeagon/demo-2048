# 2048 (`2048.io`-Faithful Python Engine & RL Environment)

A standalone, zero-dependency Python implementation of 2048 verified directly against the bundled JavaScript engine served by [https://2048.io/](https://2048.io/) (`assets/index-Cd1jmwBe.js`). Designed for neural network training, reinforcement learning, expectimax/MCTS planning, and parity verification.

## Verified `https://2048.io/` Rules

Every ambiguous rule below was extracted directly from `https://2048.io/assets/index-Cd1jmwBe.js`:

| Rule | Exact `2048.io` Behavior |
| --- | --- |
| **Board size & start** | 4×4 grid (`cells[x][y]`). Spawns `startTiles = 2` random tiles on distinct empty cells. Initial `score = 0`, `won = false`, `over = false`, `keepPlaying = false`. |
| **Action encoding** | `0 = UP`, `1 = RIGHT`, `2 = DOWN`, `3 = LEFT`. |
| **New tile value distribution** | `rng.next() < 0.9 ? 2 : 4` (**90% `2`, 10% `4`**). |
| **New tile location** | **Uniform random** over all currently empty cells (`cells[Math.floor(rng.next() * cells.length)]`). RNG draws the **value first**, then selects the cell from empty cells traversed column-major (`x = 0..3` outer, `y = 0..3` inner). |
| **No-op / illegal move** | If no tile slides or merges (`moved == false`), **no new tile spawns** and score/state stay unchanged. |
| **3 consecutive equal tiles** | Traversal starts from the leading (destination) edge toward the trailing edge, so the **two tiles closest to the move direction merge**: moving RIGHT on `[2, 2, 2, 0]` → `[0, 0, 2, 4]`; moving LEFT on `[0, 2, 2, 2]` → `[4, 2, 0, 0]`. |
| **4 consecutive equal tiles** | Merges into two independent pairs: `[2, 2, 2, 2]` LEFT → `[4, 4, 0, 0]` (`+8`), RIGHT → `[0, 0, 4, 4]` (`+8`). |
| **No double-merging (chaining)** | A tile created by a merge sets `mergedFrom` and cannot merge again during the same move: `[4, 2, 2, 0]` RIGHT → `[0, 0, 4, 4]` (`+4`), **not** `[0, 0, 0, 8]`. |
| **Scoring** | Each merge of two `v` tiles creates `2v` and adds **`2v`** to `score`. Spawning tiles adds `0`. |
| **Winning at 2048** | Creating a `2048` tile sets `won = true` (`justWon = true` only on that move). **A new tile still spawns and `movesAvailable()` still runs on the winning move.** |
| **Keep playing / termination** | `isTerminated = over \|\| (won && !keepPlaying)`. While terminated, `move()` is a no-op until `continuePlaying()` sets `keepPlaying = true`. |
| **Game over** | Checked after every valid move + spawn: `over = true` iff there are **no empty cells** AND **no orthogonally adjacent equal tiles**. |

## Quick Start

### Core Engine (`Game2048`)

```python
from game2048 import Action, Game2048

game = Game2048(seed=42)
result = game.move(Action.LEFT)
print(result)
print(game.render_ascii())
```

### RL / Neural Network Environment (`Env2048`)

`Env2048` follows a Gymnasium-style API without requiring `gymnasium`. It defaults to `keep_playing=True` so agents continue past 2048 while still reporting `won` and `just_won` in `info`. When `numpy` is installed, observations are returned as `np.ndarray`; otherwise pure Python nested lists are returned (zero required dependencies).

```python
from game2048 import Env2048

env = Env2048(
    seed=42,
    obs_mode="one_hot",        # "exponents" | "values" | "one_hot" | "normalized_log2"
    reward_mode="log2_score",  # "score" | "log2_score"
    illegal_move_mode="noop",  # "noop" | "terminate" | "raise"
)
obs, info = env.reset()
mask = info["legal_action_mask"]  # [UP, RIGHT, DOWN, LEFT]
action = mask.index(True)
obs, reward, terminated, truncated, info = env.step(action)
```

### Batched Environments (`VectorEnv2048`)

```python
from game2048 import VectorEnv2048

vec = VectorEnv2048(num_envs=8, seed=123, obs_mode="exponents")
obs_batch, info_batch = vec.reset()
actions = [m.index(True) for m in vec.legal_action_masks()]
obs_batch, rewards, terminateds, truncateds, infos = vec.step(actions, auto_reset=True)
```

### Afterstate & Exact Chance-Node Planning (Expectimax / MCTS)

```python
from game2048 import Game2048, possible_spawns

game = Game2048(seed=7)
for action in game.legal_actions():
    after = game.afterstate(action)
    chances = possible_spawns(after.board)  # exact (next_board, probability) pairs
    # sum(prob for _, prob in chances) == 1.0
```

## Interactive CLI

Play in the terminal using Arrow keys, WASD, or Vim (`hjkl`):

```bash
python3 -m game2048 --seed 42
```

Options: `--size 4`, `--seed INT`, `--keep-playing`.

## Neural Network & Training Pipeline

Under `game2048/nn/` is a PyTorch **Afterstate Double-TD** value network and training pipeline built specifically for 4×4 2048:

- **Afterstate Value Learning (`V(s')`)**: Evaluates the deterministic post-slide, pre-spawn board instead of raw `Q(s, a)`, eliminating random-spawn variance from the value target. Picks $a^* = \arg\max_a [r_{\text{scaled}}(s, a) + \gamma V_\theta(\text{afterstate}(s, a))]$.
- **Architecture (`Board2048Net`)**: One-hot encodes integer exponent boards `(B, 4, 4)` into `18` channels (`0` = empty through `2^17 = 131072`). Uses a **multi-scale stem** combining `3×3` local conv + `1×4` full-row conv + `4×1` full-column conv, followed by `GroupNorm` + `SiLU` residual blocks and a compact scalar value head.
- **Training stability**: Compact `uint8` replay buffer (~101 bytes/transition), NaN-safe Double-TD with `SmoothL1Loss(beta=1.0)`, exact **$D_4$ (8-way) symmetry augmentation** using MPS-safe ops, `reward_scale = 1/2048`, `AdamW` + cosine LR decay, gradient clipping, and Polyak EMA target updates.
- **Evaluation**: Supports 1-ply greedy, 8-way symmetry averaging (`--eval-symmetry-avg`), and exact **2-ply expectimax** over `possible_spawns` (`--eval-depth 2`).

### Install Training Dependencies

Core `game2048` remains zero-dependency. Install PyTorch + NumPy in a virtual environment to train:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[train]"
```

### Train, Resume, and Evaluate

```bash
# Recommended preset for Apple Silicon (M4 / MPS) or GPU (auto-detects cuda -> mps -> cpu)
python3 -m game2048.nn.train --preset default_m4 --save-dir checkpoints/run1

# Resume from latest checkpoint
python3 -m game2048.nn.train --preset default_m4 --resume checkpoints/run1/latest.pt --total-steps 2000000

# Evaluate best checkpoint with 2-ply expectimax + 8-way symmetry averaging
python3 -m game2048.nn.train --eval-only --resume checkpoints/run1/best.pt --eval-depth 2 --eval-episodes 50 --eval-symmetry-avg
```

### Suggested Starting Hyperparameters

| Parameter | `fast_cpu` | `default_m4` | `strong` |
| --- | ---: | ---: | ---: |
| `channels` / `num_blocks` | `64` / `2` | `128` / `4` | `192` / `6` |
| `head_channels` / `head_hidden` | `16` / `64` | `32` / `128` | `32` / `256` |
| `num_envs` | `8` | `16` | `32` |
| `total_env_steps` | `200,000` | `1,000,000` | `5,000,000` |
| `warmup_steps` | `4,000` | `10,000` | `25,000` |
| `batch_size` | `128` | `256` | `512` |
| `lr` → `min_lr` | `5e-4` → `5e-5` | `3e-4` → `3e-5` | `2e-4` → `1e-5` |
| `gamma` | `0.99` | `0.99` | `0.995` |
| `replay_capacity` | `50,000` | `200,000` | `500,000` |
| `eps_start` → `eps_end` | `0.15` → `0.01` | `0.15` → `0.005` | `0.12` → `0.002` |
| `eps_decay_steps` | `100,000` | `300,000` | `1,000,000` |
| `target_tau` / `huber_beta` | `0.005` / `1.0` | `0.005` / `1.0` | `0.005` / `1.0` |

## Running Tests

The suite uses Python's standard `unittest` module and includes:
- Core mechanics & edge-case tests (`tests/test_engine.py`)
- Differential fuzz tests against a verbatim transcription of `https://2048.io/assets/index-Cd1jmwBe.js` over 320 full games + statistical distribution checks over 40,000 spawns (`tests/test_parity_2048io.py`)
- RL environment, encoding, and batched vector-env tests (`tests/test_env.py`)
- Neural network config, $D_4$ symmetry equivariance, and optional PyTorch tests (`tests/test_nn.py` — PyTorch tests run automatically when `torch` is installed)

```bash
python3 -m unittest discover -s tests -v
```
