# 2048 — Faithful `2048.io` Engine, Afterstate Double-TD AI, Web Demos & Chrome Extension

A standalone Python implementation of 2048 verified verbatim against [https://2048.io/](https://2048.io/) (`assets/index-Cd1jmwBe.js`), paired with a PyTorch **Afterstate Double-TD** neural network training pipeline, **two GitHub Pages browser demos** (zero backend), and a **Manifest V3 Chrome extension** for `2048.io`.

## Live Browser Demos (GitHub Pages)

Both demos run the exported 1M-step **`float16` neural network (2.42 MB)** locally inside a Web Worker:

1. **Clean 2048 (`docs/index.html`) — Default**
   - Distraction-free classic 2048 interface (light/dark mode, touch/Arrow/WASD/hjkl support).
   - Uses **Balanced 2/4** neural-network spawning (~90% `2` / ~10% `4`, saving lethal spots and rebalancing back) with **no extra AI UI or customization controls**.
2. **Full AI & Spawn Lab (`docs/lab.html`)**
   - Interactive AI playback: **Step** (`.`), **Play / Pause** (`Space`), **Fast-Forward** (`F`), **+10 / +50 Burst**, **Hint** + 4-direction Q-value bars (`↑ → ↓ ←`).
   - Search modes: `1-Ply (Fast)`, `1-Ply + D4 (8×)`, `2-Ply Expectimax` (with leaf deduplication).
   - All 7 tile generation modes: `1: Balanced 2/4 (~90/10)` (default), `Balanced Scaled (≤ max/512, ≤¼×)`, `Balanced Superscale (N×256, ≥50% 2s)`, `Balanced Devil (~90/10 😈)`, `Off (Fair RNG)`, `2: Best 2 or 4`, `3: Best Any Tile`.
     - **Balanced Scaled**: unlocks powers of 2 up to `max(4, floor(maxTile / 512))` (e.g. `8` at `4096`, `16` at `8192`) with target weights `w(2)=0.9, w(4)=0.1, w(2v)=0.25·w(v)` (normalized so every larger tier has **≤ ¼** the probability of the previous tier), using per-tier credit/debt balancing.
     - **Balanced Superscale**: keeps **at least 50% `2`s** and splits the remainder proportionally among `N >= 4` by the board frequency of `N × 256` (e.g., `1024 + 2048` → `50% 2, 25% 4, 25% 8`; falls back to standard `90/10` until `1024` appears), using beneficial NN placement + credit balancing.
     - **Balanced Devil**: keeps the ~90% `2` / ~10% `4` distribution while adversarially picking the worst `(row, col, value)` that minimizes the player's post-spawn value (taking kill shots when available).
   - `Auto-continue 2048`, `Auto-restart`, live `4s%` balance stats, and checkpoint metadata card.

Preview locally:
```bash
python3 -m http.server -d docs 8080
# Clean demo: http://localhost:8080/
# Full lab:   http://localhost:8080/lab.html
```

## Latest Trained Checkpoint (1,000,016 Steps)

Trained with `Board2048Net` (**1,266,881 params**, `128ch`, `4` residual blocks, row/column line-context stem, `gamma=0.995`, Afterstate Double-TD + $D_4$ augmentation) on Apple M4 (`mps`, ~190–210 fps):

| Metric (1-ply greedy, 20 eps) | Value |
| --- | ---: |
| Mean score | **17,209.2** |
| Median score | **14,086.0** |
| Max score | **34,596** |
| Reach `512` / `1024` / `2048` | **90%** / **75%** / **35%** |
| Exported `float16` size / max error | **2.42 MB** / **0.000669** |

## Verified `https://2048.io/` Rules

Every ambiguous rule below was extracted directly from `https://2048.io/assets/index-Cd1jmwBe.js`:

| Rule | Exact `2048.io` Behavior |
| --- | --- |
| **Board size & start** | 4×4 grid (`cells[x][y]`). Spawns `startTiles = 2` random tiles on distinct empty cells. Initial `score = 0`, `won = false`, `over = false`, `keepPlaying = false`. |
| **Action encoding** | `0 = UP`, `1 = RIGHT`, `2 = DOWN`, `3 = LEFT`. |
| **New tile value distribution** | `rng.next() < 0.9 ? 2 : 4` (**90% `2`, 10% `4`**). |
| **New tile location** | **Uniform random** over all currently empty cells. RNG draws the **value first**, then selects from empty cells traversed column-major (`x = 0..3` outer, `y = 0..3` inner). |
| **No-op / illegal move** | If no tile slides or merges (`moved == false`), **no new tile spawns**. |
| **3 consecutive equal tiles** | Traversal starts from the leading edge, so the **two tiles closest to the move direction merge**: RIGHT `[2, 2, 2, 0]` → `[0, 0, 2, 4]`; LEFT `[0, 2, 2, 2]` → `[4, 2, 0, 0]`. |
| **4 consecutive equal tiles** | Merges into two independent pairs: `[2, 2, 2, 2]` LEFT → `[4, 4, 0, 0]` (`+8`). |
| **No double-merging (chaining)** | Merged tiles set `mergedFrom` and cannot merge again in the same move: `[4, 2, 2, 0]` RIGHT → `[0, 0, 4, 4]` (`+4`). |
| **Scoring** | Merging two `v` tiles creates `2v` and adds **`2v`** to `score`. |
| **Winning at 2048** | Sets `won = true` (`justWon = true` only on that move). A new tile **still spawns** and `movesAvailable()` **still runs** on the winning move. |
| **Keep playing / termination** | `isTerminated = over \|\| (won && !keepPlaying)`. Moves are no-ops until `continuePlaying()`. |
| **Game over** | `over = true` iff there are **no empty cells** AND **no orthogonally adjacent equal tiles**. |

## Quick Start (Python Engine & Training)

### Core Engine (`Game2048`) & RL Env (`Env2048`)
Core `game2048` has **zero required dependencies** (Python ≥ 3.9):

```python
from game2048 import Action, Env2048, Game2048, possible_spawns

game = Game2048(seed=42)
result = game.move(Action.LEFT)
print(game.render_ascii())

env = Env2048(seed=42, obs_mode="one_hot", reward_mode="log2_score")
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(info["legal_action_mask"].index(True))
```

### Training Pipeline (`game2048/nn/`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[train]"

# Train on Apple M4 (MPS) / CUDA / CPU
game2048-train --preset default_m4 --save-dir checkpoints/run1

# Evaluate with 2-ply expectimax
game2048-train --eval-only --resume checkpoints/run1/best.pt --eval-depth 2 --eval-episodes 20

# Export updated weights to both the Chrome extension and GitHub Pages demos
python -m game2048.nn.export_web --checkpoint checkpoints/run1/best.pt --out chrome_extension/model
python -m game2048.nn.export_web --checkpoint checkpoints/run1/best.pt --out docs/model --icons-dir ""
```

| Parameter | `fast_cpu` | `default_m4` | `m4_2` | `strong` |
| --- | ---: | ---: | ---: | ---: |
| `channels` / `num_blocks` | `64` / `2` | `128` / `4` | `128` / `4` | `192` / `6` |
| `num_envs` | `8` | `32` | `32` | `32` |
| `train_every` / `updates_per_step` | `16` / `2` | `32` / `2` | `32` / `2` | `32` / `2` |
| `batch_size` | `128` | `256` | `256` | `512` |
| `lr` → `min_lr` | `5e-4` → `5e-5` | `3e-4` → `3e-5` | `3e-4` → `3e-5` | `2e-4` → `1e-5` |
| `gamma` | `0.99` | `0.99` | `0.995` | `0.995` |
| `eps_start` → `eps_end` | `0.15` → `0.01` | `0.12` → `0.005` | `0.12` → `0.005` | `0.12` → `0.002` |
| `stratified_eps` | `True` | `True` | `True` | `True` |

## Chrome Extension (`chrome_extension/`)

Runs the same local `float16` neural network directly on `https://2048.io/` with Step, Play/Pause, Fast-Forward, +10/+50 Burst, Hint, and all 3 Tile Hijack modes (via a `MAIN`-world `document_start` hook).

1. Open `chrome://extensions` and enable **Developer mode**
2. Click **Load unpacked** → select `chrome_extension/`
3. Open or **refresh** [https://2048.io/](https://2048.io/)

## Repository Layout

```text
.
├── .github/workflows/
│   ├── ci.yml                # Python 3.11/3.12 tests + Node JS syntax check
│   └── pages.yml             # Automatic GitHub Pages deployment for docs/
├── game2048/
│   ├── engine.py             # Faithful 2048.io game rules & expectimax helpers
│   ├── env.py                # Gymnasium-style Env2048 & VectorEnv2048
│   ├── cli.py                # Terminal game (Arrows / WASD / hjkl)
│   └── nn/                   # Board2048Net, Afterstate Double-TD, D4 symmetry, fp16 exporter
├── docs/                     # GitHub Pages site (relative paths, zero backend)
│   ├── index.html            # Default clean 2048 demo (Balanced 2/4 only)
│   ├── lab.html              # Full AI & Spawn Customization Lab
│   ├── css/style.css
│   ├── js/                   # Web Worker, game engine, inference, UI controllers
│   ├── model/                # Exported 1M-step float16 weights (2.42 MB)
│   └── favicon.png
├── chrome_extension/         # Manifest V3 extension for https://2048.io/
│   ├── manifest.json
│   ├── icons/
│   ├── model/                # Exported 1M-step float16 weights (2.42 MB)
│   └── src/                  # Service worker, page_hook.js, Shadow DOM panel, popup
└── tests/                    # Engine, env, 2048.io parity, NN, extension & docs tests
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

Includes core mechanics (`test_engine.py`), RL environments (`test_env.py`), 320-game differential fuzzing & 40,000-trial statistical checks against verbatim `2048.io` logic (`test_parity_2048io.py`), neural net & $D_4$ equivariance (`test_nn.py`), JS-vs-PyTorch parity & `page_hook.js` capture via macOS `jsc` (`test_extension_parity.py`), and GitHub Pages demo checks (`test_docs_demo.py`).

## License

[MIT](LICENSE)
