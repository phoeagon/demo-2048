"""Parity & integrity tests for the Chrome extension JS engine and fp16 neural net."""

from __future__ import annotations

import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from game2048.engine import Action, Game2048, slide_board
from game2048.nn.symmetry import NUM_SYMMETRIES, transform_board_py

REPO_ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = REPO_ROOT / "chrome_extension"
GAME_LOGIC_JS = EXT_DIR / "src" / "game_logic.js"
INFERENCE_JS = EXT_DIR / "src" / "inference.js"
MODEL_META = EXT_DIR / "model" / "model_meta.json"
WEIGHTS_BIN = EXT_DIR / "model" / "weights.fp16.bin"
CHECKPOINT_PT = REPO_ROOT / "checkpoints" / "run1" / "best.pt"
JSC_BIN = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc")

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


class TestExtensionParity(unittest.TestCase):
    def test_manifest_assets_and_icons_exist(self) -> None:
        manifest_path = EXT_DIR / "manifest.json"
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["manifest_version"], 3)
        self.assertTrue((EXT_DIR / manifest["background"]["service_worker"]).exists())
        self.assertTrue((EXT_DIR / manifest["action"]["default_popup"]).exists())
        for icon_path in manifest["icons"].values():
            p = EXT_DIR / icon_path
            self.assertTrue(p.exists(), f"Missing icon: {p}")
            self.assertGreater(p.stat().st_size, 0)
        has_main_hook = any(
            cs.get("world") == "MAIN"
            and cs.get("run_at") == "document_start"
            and "src/page_hook.js" in cs.get("js", [])
            for cs in manifest["content_scripts"]
        )
        self.assertTrue(has_main_hook, "manifest.json must register page_hook.js in MAIN world at document_start")
        for cs in manifest["content_scripts"]:
            for js_rel in cs["js"]:
                self.assertTrue((EXT_DIR / js_rel).exists())
        self.assertTrue(MODEL_META.exists(), "Run export_web to generate model_meta.json")
        self.assertTrue(WEIGHTS_BIN.exists(), "Run export_web to generate weights.fp16.bin")

        meta = json.loads(MODEL_META.read_text(encoding="utf-8"))
        expected_bytes = meta["total_params"] * 2
        self.assertEqual(WEIGHTS_BIN.stat().st_size, expected_bytes)

    @unittest.skipUnless(JSC_BIN.exists(), "macOS JavaScriptCore CLI (jsc) not available")
    def test_js_game_logic_and_d4_symmetry_parity(self) -> None:
        rng = random.Random(2048)
        boards: list[list[list[int]]] = []
        # Include tricky edge cases plus 100 random boards
        boards.extend(
            [
                [[2, 2, 2, 0], [0, 2, 2, 2], [2, 2, 2, 2], [4, 2, 2, 0]],
                [[1024, 1024, 0, 0], [0, 0, 0, 0], [2, 0, 2, 2], [4, 4, 8, 8]],
            ]
        )
        palette = [0, 0, 0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
        for _ in range(100):
            boards.append([[rng.choice(palette) for _ in range(4)] for _ in range(4)])

        expected_slides = []
        expected_syms = []
        for b in boards:
            row_slides = []
            for a in (0, 1, 2, 3):
                res = slide_board(b, a)
                row_slides.append(
                    {
                        "board": [list(r) for r in res.board],
                        "moved": res.moved,
                        "gained": res.gained,
                        "maxTile": res.max_tile,
                        "wonHit": res.won_hit,
                    }
                )
            expected_slides.append(row_slides)
            exps = [[(v.bit_length() - 1) if v > 0 else 0 for v in r] for r in b]
            expected_syms.append(
                [
                    [x for r in transform_board_py(exps, sid) for x in r]
                    for sid in range(NUM_SYMMETRIES)
                ]
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            payload_path = Path(tmpdir) / "payload.json"
            payload_path.write_text(
                json.dumps({"boards": boards, "slides": expected_slides, "syms": expected_syms}),
                encoding="utf-8",
            )
            driver = Path(tmpdir) / "driver.js"
            driver.write_text(
                f"""
                load({json.dumps(str(GAME_LOGIC_JS))});
                const data = JSON.parse(readFile({json.dumps(str(payload_path))}));
                const L = Game2048Logic;
                for (let i = 0; i < data.boards.length; i++) {{
                  const b = data.boards[i];
                  for (let a = 0; a < 4; a++) {{
                    const got = L.slideBoard(b, a);
                    const exp = data.slides[i][a];
                    if (JSON.stringify(got) !== JSON.stringify(exp)) {{
                      throw new Error("slide mismatch i=" + i + " a=" + a + " got=" + JSON.stringify(got) + " exp=" + JSON.stringify(exp));
                    }}
                  }}
                  const exps = L.boardToExps(b);
                  for (let sid = 0; sid < 8; sid++) {{
                    const got = Array.from(L.transformExpsD4(exps, sid));
                    const exp = data.syms[i][sid];
                    if (JSON.stringify(got) !== JSON.stringify(exp)) {{
                      throw new Error("sym mismatch i=" + i + " sid=" + sid + " got=" + JSON.stringify(got) + " exp=" + JSON.stringify(exp));
                    }}
                  }}
                }}
                print("OK " + data.boards.length);
                """,
                encoding="utf-8",
            )
            proc = subprocess.run([str(JSC_BIN), str(driver)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn(f"OK {len(boards)}", proc.stdout)

    @unittest.skipUnless(
        _HAS_TORCH and JSC_BIN.exists() and CHECKPOINT_PT.exists() and MODEL_META.exists(),
        "Requires PyTorch, jsc, best.pt, and exported model",
    )
    def test_js_neural_net_matches_pytorch_best_checkpoint(self) -> None:
        from game2048.nn import AfterstateAgent, Board2048Net, ModelConfig

        ckpt = torch.load(CHECKPOINT_PT, map_location="cpu")
        meta = json.loads(MODEL_META.read_text(encoding="utf-8"))
        m_cfg = ModelConfig.from_dict(ckpt["model_config"])
        net = Board2048Net(m_cfg)
        net.load_state_dict(ckpt["online_state_dict"])
        net.eval()

        gamma = meta["gamma"]
        reward_scale = meta["reward_scale"]
        agent = AfterstateAgent(net, device="cpu", gamma=gamma, reward_scale=reward_scale)

        rng = random.Random(99)
        boards: list[list[list[int]]] = []
        # Generate 16 realistic boards at varied progression depths
        for _ in range(16):
            g = Game2048(seed=rng.randrange(0, 2**32), keep_playing=True)
            steps = rng.randrange(0, 120)
            for _ in range(steps):
                legal = g.legal_actions()
                if not legal:
                    break
                g.move(rng.choice(legal))
            boards.append(g.get_board())

        exps_list = [
            [[(v.bit_length() - 1) if v > 0 else 0 for v in r] for r in b]
            for b in boards
        ]
        with torch.no_grad():
            py_vals = net(torch.tensor(exps_list, dtype=torch.uint8)).tolist()

        # Check greedy 1-ply action on all 16 boards, and 2-ply expectimax on 2 boards
        py_1ply = [agent.select_action(Game2048(board=b, keep_playing=True)) for b in boards]
        py_2ply = [
            agent.select_action_expectimax(Game2048(board=b, keep_playing=True), depth=2)
            for b in boards[:2]
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            payload_path = Path(tmpdir) / "nn_payload.json"
            payload_path.write_text(
                json.dumps({"boards": boards, "exps": exps_list}), encoding="utf-8"
            )
            driver = Path(tmpdir) / "nn_driver.js"
            driver.write_text(
                f"""
                load({json.dumps(str(GAME_LOGIC_JS))});
                load({json.dumps(str(INFERENCE_JS))});
                const meta = JSON.parse(readFile({json.dumps(str(MODEL_META))}));
                const raw = readFile({json.dumps(str(WEIGHTS_BIN))}, "binary");
                const buf = raw instanceof ArrayBuffer
                  ? raw
                  : raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
                const weights = Board2048Inference.decodeFloat16Buffer(buf);
                const net = new Board2048Inference.Board2048NetJS(meta, weights);
                const data = JSON.parse(readFile({json.dumps(str(payload_path))}));

                const jsVals = [];
                for (let i = 0; i < data.exps.length; i++) {{
                  const flat = new Uint8Array(16);
                  for (let r = 0; r < 4; r++)
                    for (let c = 0; c < 4; c++)
                      flat[r * 4 + c] = data.exps[i][r][c];
                  jsVals.push(net.forwardExps(flat));
                }}

                const t0 = Date.now();
                const js1Ply = [];
                for (let i = 0; i < data.boards.length; i++) {{
                  js1Ply.push(net.chooseMove(data.boards[i], {{ mode: "1ply" }}).action);
                }}
                const dt1Ply = Date.now() - t0;

                const js2Ply = [
                  net.chooseMove(data.boards[0], {{ mode: "2ply" }}).action,
                  net.chooseMove(data.boards[1], {{ mode: "2ply" }}).action,
                ];

                print(JSON.stringify({{ jsVals: jsVals, js1Ply: js1Ply, js2Ply: js2Ply, dt1Ply: dt1Ply }}));
                """,
                encoding="utf-8",
            )
            proc = subprocess.run([str(JSC_BIN), str(driver)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            out = json.loads(proc.stdout.strip())

        max_diff = max(abs(a - b) for a, b in zip(py_vals, out["jsVals"]))
        self.assertLess(max_diff, 1e-2, f"Max diff too large: {max_diff}")
        # JS returns -1 on terminal (no-move) boards while Python returns sentinel 0
        expected_1ply = [
            -1 if not Game2048(board=b, keep_playing=True).legal_actions() else act
            for b, act in zip(boards, py_1ply)
        ]
        self.assertEqual(out["js1Ply"], expected_1ply)
        self.assertEqual(out["js2Ply"], py_2ply)
        print(
            f"\n  [JS parity] max_abs_diff={max_diff:.6f}, "
            f"16x 1-ply={out['dt1Ply']} ms ({out['dt1Ply']/16.0:.1f} ms/move)",
            flush=True,
        )

    @unittest.skipUnless(
        JSC_BIN.exists() and MODEL_META.exists() and WEIGHTS_BIN.exists(),
        "Requires jsc and exported model",
    )
    def test_js_hijack_modes_in_jsc(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            driver = Path(tmpdir) / "hijack_driver.js"
            driver.write_text(
                f"""
                load({json.dumps(str(GAME_LOGIC_JS))});
                load({json.dumps(str(INFERENCE_JS))});
                const meta = JSON.parse(readFile({json.dumps(str(MODEL_META))}));
                const raw = readFile({json.dumps(str(WEIGHTS_BIN))}, "binary");
                const buf = raw instanceof ArrayBuffer
                  ? raw
                  : raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
                const weights = Board2048Inference.decodeFloat16Buffer(buf);
                const net = new Board2048Inference.Board2048NetJS(meta, weights);

                // 1) Emergency save test: only (3,3) empty; value 2 is lethal, value 4 allows merge with (3,2)=4
                const saveBoard = [
                  [2, 4, 8, 16],
                  [32, 64, 128, 256],
                  [512, 1024, 2, 32],
                  [8, 16, 4, 0],
                ];
                const savePlan1 = net.chooseSpawn(saveBoard, {{
                  mode: "balanced_2_4",
                  balanceState: {{ totalSpawns: 10, countFours: 5 }},
                }});
                if (savePlan1.value !== 4 || savePlan1.row !== 3 || savePlan1.col !== 3) {{
                  throw new Error("Mode 1 failed emergency save: " + JSON.stringify(savePlan1));
                }}

                // 2) Mode 2: only returns 2 or 4 on an empty valid cell
                const midBoard = [
                  [1024, 512, 256, 64],
                  [128, 64, 32, 16],
                  [8, 4, 2, 0],
                  [0, 0, 0, 0],
                ];
                const plan2 = net.chooseSpawn(midBoard, {{ mode: "best_2_4" }});
                if ((plan2.value !== 2 && plan2.value !== 4) || midBoard[plan2.row][plan2.col] !== 0) {{
                  throw new Error("Mode 2 invalid spawn: " + JSON.stringify(plan2));
                }}

                // 3) Mode 3: on a board with 1024 and adjacent empty cell, should pick a high value (> 4)
                const highBoard = [
                  [1024, 0, 0, 0],
                  [512, 256, 128, 64],
                  [32, 16, 8, 4],
                  [0, 0, 0, 2],
                ];
                const plan3 = net.chooseSpawn(highBoard, {{ mode: "best_any" }});
                if (!(plan3.value > 4) || highBoard[plan3.row][plan3.col] !== 0) {{
                  throw new Error("Mode 3 should spawn > 4 tile, got: " + JSON.stringify(plan3));
                }}

                // 4) Mode 1 balance check over 40 simulated moves (should stay near 10% 4s)
                let b = [
                  [2, 0, 0, 0],
                  [0, 4, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                ];
                const bal = {{ totalSpawns: 0, countFours: 0 }};
                for (let step = 0; step < 40; step++) {{
                  const mv = net.chooseMove(b, {{ mode: "1ply" }});
                  if (mv.action < 0) break;
                  const after = Game2048Logic.slideBoard(b, mv.action);
                  const sp = net.chooseSpawn(after.board, {{ mode: "balanced_2_4", balanceState: bal }});
                  if (sp.value !== 2 && sp.value !== 4) {{
                    throw new Error("Mode 1 returned non-2/4: " + sp.value);
                  }}
                  b = Game2048Logic.cloneBoard(after.board);
                  b[sp.row][sp.col] = sp.value;
                  bal.totalSpawns++;
                  if (sp.value === 4) bal.countFours++;
                }}
                const fourRatio = bal.countFours / bal.totalSpawns;
                if (fourRatio < 0.03 || fourRatio > 0.22) {{
                  throw new Error("Mode 1 fourRatio out of range: " + fourRatio + " (" + bal.countFours + "/" + bal.totalSpawns + ")");
                }}

                // 5) Regression test on screenshot board: avoid zero-merge stall 2@(0,3)
                const shotBoard = [
                  [0, 0, 0, 0],
                  [8, 8, 2, 0],
                  [16, 128, 4, 4],
                  [512, 256, 64, 2],
                ];
                const shot4 = net.chooseSpawn(shotBoard, {{
                  mode: "balanced_2_4",
                  balanceState: {{ totalSpawns: 455, countFours: 45 }},
                }});
                if (shot4.value !== 4 || shot4.row !== 1 || shot4.col !== 3) {{
                  throw new Error("Expected beneficial 4@(1,3) on screenshot board, got: " + JSON.stringify(shot4));
                }}
                const shot2 = net.chooseSpawn(shotBoard, {{
                  mode: "balanced_2_4",
                  balanceState: {{ totalSpawns: 455, countFours: 48 }},
                }});
                if (shot2.value !== 2 || (shot2.row === 0 && shot2.col === 3)) {{
                  throw new Error("Expected non-stall 2 on screenshot board, got: " + JSON.stringify(shot2));
                }}
                if (!((shot2.row === 0 && shot2.col === 2) || (shot2.row === 1 && shot2.col === 3))) {{
                  throw new Error("Expected merge-enabling 2@(0,2) or (1,3) on screenshot board, got: " + JSON.stringify(shot2));
                }}

                print(JSON.stringify({{ savePlan1: savePlan1, plan2: plan2, plan3: plan3, bal: bal, fourRatio: fourRatio, shot4: shot4, shot2: shot2 }}));
                """,
                encoding="utf-8",
            )
            proc = subprocess.run([str(JSC_BIN), str(driver)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            out = json.loads(proc.stdout.strip())
            print(
                f"\n  [Hijack modes] mode3={out['plan3']['value']}@({out['plan3']['row']},{out['plan3']['col']}), "
                f"mode1_4s={out['bal']['countFours']}/{out['bal']['totalSpawns']} ({out['fourRatio']*100:.1f}%)",
                flush=True,
            )

    @unittest.skipUnless(JSC_BIN.exists(), "macOS JavaScriptCore CLI (jsc) not available")
    def test_page_hook_captures_2048io_engine_in_jsc(self) -> None:
        page_hook_js = EXT_DIR / "src" / "page_hook.js"
        with tempfile.TemporaryDirectory() as tmpdir:
            driver = Path(tmpdir) / "hook_driver.js"
            driver.write_text(
                f"""
                // Minimal browser window + CustomEvent shim for jsc
                const _listeners = new Map();
                const window = {{
                  addEventListener(name, fn) {{
                    if (!_listeners.has(name)) _listeners.set(name, []);
                    _listeners.get(name).push(fn);
                  }},
                  dispatchEvent(evt) {{
                    const arr = _listeners.get(evt.type) || [];
                    for (let i = 0; i < arr.length; i++) arr[i](evt);
                  }},
                }};
                function CustomEvent(type, init) {{
                  this.type = type;
                  this.detail = init && init.detail;
                }}

                let hookReady = false;
                const spawnedEvents = [];
                window.addEventListener("__game2048_hook_ready", () => {{ hookReady = true; }});
                window.addEventListener("__game2048_tile_spawned", (e) => {{ spawnedEvents.push(e.detail); }});

                // Save origDP BEFORE loading page_hook.js
                const origDP = Object.defineProperty;
                // Load page_hook.js BEFORE 2048.io script
                load({json.dumps(str(page_hook_js))});

                // Verbatim 2048.io helpers & classes (Si, Ei, E, Rn, Vr, an)
                var Si=Object.defineProperty;
                var Ei=(t,e,n)=>e in t?Si(t,e,{{enumerable:!0,configurable:!0,writable:!0,value:n}}):t[e]=n;
                var E=(t,e,n)=>Ei(t,typeof e!="symbol"?e+"":e,n);
                class Rn{{constructor(e,n=2){{E(this,"x");E(this,"y");E(this,"value");E(this,"previousPosition",null);E(this,"mergedFrom",null);this.x=e.x,this.y=e.y,this.value=n}}}}
                class Vr{{
                  constructor(e,n){{E(this,"size");E(this,"cells");this.size=e,this.cells=n?this.fromState(n):this.empty()}}
                  empty(){{const e=[];for(let n=0;n<this.size;n++){{const r=[];for(let s=0;s<this.size;s++)r.push(null);e.push(r)}}return e}}
                  fromState(e){{const n=[];for(let s=0;s<this.size;s++){{const i=[];for(let o=0;o<this.size;o++){{const a=e[s][o]??null;i.push(a?new Rn(a.position,a.value):null)}}n.push(i)}}return n}}
                  randomAvailableCell(e){{const n=this.availableCells();if(n.length)return n[Math.floor(e.next()*n.length)]}}
                  availableCells(){{const e=[];for(let r=0;r<this.size;r++)for(let s=0;s<this.size;s++){{const v=this.cells[r][s];if(!v)e.push({{x:r,y:s}})}}return e}}
                  cellsAvailable(){{return this.availableCells().length>0}}
                  insertTile(e){{this.cells[e.x][e.y]=e}}
                }}
                class an{{
                  constructor(e,n=4,r){{
                    E(this,"size");E(this,"grid");E(this,"maxTile",0);E(this,"rng");E(this,"startTiles",2);
                    this.rng=e;this.size=n;
                    this.grid=r?new Vr(n,r.grid.cells):new Vr(n);
                    if(!r)this.addStartTiles();
                  }}
                  addStartTiles(){{for(let e=0;e<this.startTiles;e++)this.addRandomTile()}}
                  addRandomTile(){{
                    if(!this.grid.cellsAvailable())return;
                    const e=this.rng.next()<.9?2:4,n=this.grid.randomAvailableCell(this.rng);
                    n&&(this.grid.insertTile(new Rn(n,e)),e>this.maxTile&&(this.maxTile=e));
                  }}
                }}

                const rng = {{ next: () => 0.1 }};
                const game1 = new an(rng, 4);

                if (!hookReady) throw new Error("Hook did not activate on first new an()");
                if ("startTiles" in ({{}})) throw new Error("Object.prototype.startTiles was not cleaned up!");
                if (Object.defineProperty !== origDP) throw new Error("Object.defineProperty was not restored!");

                // Verify initial 2 start tiles were unaffected
                const startCount = 16 - game1.grid.availableCells().length;
                if (startCount !== 2) throw new Error("Expected 2 start tiles, got " + startCount);

                // Enable Mode 3 and set an explicit one-shot plan for row=1, col=2, value=1024
                window.dispatchEvent(new CustomEvent("__game2048_hijack_config", {{ detail: {{ mode: "best_any", resetBalance: true }} }}));
                const b1 = [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]];
                for (let r = 0; r < 4; r++)
                  for (let c = 0; c < 4; c++)
                    b1[r][c] = game1.grid.cells[c][r] ? game1.grid.cells[c][r].value : 0;
                const key1 = b1.map(r => r.join(",") + ";").join("");
                window.dispatchEvent(new CustomEvent("__game2048_set_spawn_plan", {{ detail: {{ boardKey: key1, row: 1, col: 2, value: 1024, source: "nn" }} }}));
                game1.addRandomTile();

                const inserted = game1.grid.cells[2][1];
                if (!inserted || inserted.value !== 1024) {{
                  throw new Error("Expected hijacked 1024 at col=2,row=1, got: " + JSON.stringify(inserted));
                }}
                if (game1.maxTile !== 1024) {{
                  throw new Error("Expected maxTile=1024, got " + game1.maxTile);
                }}
                if (spawnedEvents.length !== 1 || spawnedEvents[0].value !== 1024) {{
                  throw new Error("Unexpected spawned events: " + JSON.stringify(spawnedEvents));
                }}

                // Verify hook persists across new an() (simulating restart)
                const game2 = new an(rng, 4);
                if (16 - game2.grid.availableCells().length !== 2) {{
                  throw new Error("Restart game2 did not start with 2 tiles");
                }}
                game2.addRandomTile();
                if (spawnedEvents.length !== 2) {{
                  throw new Error("Hook did not persist across restart()");
                }}

                print("HOOK_OK");
                """,
                encoding="utf-8",
            )
            proc = subprocess.run([str(JSC_BIN), str(driver)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("HOOK_OK", proc.stdout)

    @unittest.skipUnless(
        JSC_BIN.exists() and MODEL_META.exists() and WEIGHTS_BIN.exists(),
        "Requires jsc and exported model",
    )
    def test_balanced_scaled_mode_in_jsc(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            driver = Path(tmpdir) / "scaled_driver.js"
            driver.write_text(
                f"""
                load({json.dumps(str(GAME_LOGIC_JS))});
                load({json.dumps(str(INFERENCE_JS))});
                const meta = JSON.parse(readFile({json.dumps(str(MODEL_META))}));
                const raw = readFile({json.dumps(str(WEIGHTS_BIN))}, "binary");
                const buf = raw instanceof ArrayBuffer
                  ? raw
                  : raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
                const weights = Board2048Inference.decodeFloat16Buffer(buf);
                const net = new Board2048Inference.Board2048NetJS(meta, weights);

                // 1) Verify scaledSpawnDistribution invariants
                const testMaxes = [2, 1024, 2048, 4096, 8192, 16384, 65536];
                for (const m of testMaxes) {{
                  const dist = Board2048Inference.scaledSpawnDistribution(m);
                  const expectedMax = Math.max(4, Math.floor(m / 512));
                  if (dist.maxAllowed !== expectedMax) {{
                    throw new Error("bad maxAllowed for " + m + ": " + dist.maxAllowed);
                  }}
                  let sum = 0;
                  for (let i = 0; i < dist.values.length; i++) {{
                    const v = dist.values[i];
                    sum += dist.probs[v];
                    if (i > 0) {{
                      const prev = dist.values[i - 1];
                      const ratio = dist.probs[v] / dist.probs[prev];
                      if (ratio > 0.25 + 1e-12) {{
                        throw new Error("ratio > 0.25 for m=" + m + " " + prev + "->" + v + ": " + ratio);
                      }}
                    }}
                  }}
                  if (Math.abs(sum - 1.0) > 1e-12) {{
                    throw new Error("probs do not sum to 1 for m=" + m + ": " + sum);
                  }}
                }}

                // 2) Verify chooseSpawn never exceeds max(4, maxTile / 512)
                const boardsByMax = [
                  [2048, [[2048, 1024, 512, 0], [256, 128, 64, 32], [16, 8, 4, 2], [0, 0, 0, 0]]],
                  [4096, [[4096, 1024, 512, 0], [256, 128, 64, 32], [16, 8, 4, 2], [0, 0, 0, 0]]],
                  [8192, [[8192, 1024, 512, 0], [256, 128, 64, 32], [16, 8, 4, 2], [0, 0, 0, 0]]],
                ];
                for (const [m, b] of boardsByMax) {{
                  const cap = Math.max(4, Math.floor(m / 512));
                  const sp = net.chooseSpawn(b, {{ mode: "balanced_scaled" }});
                  if (sp.value > cap || b[sp.row][sp.col] !== 0) {{
                    throw new Error("spawn exceeded cap " + cap + ": " + JSON.stringify(sp));
                  }}
                }}

                // 3) Emergency save on 8192 board: only (3,3) empty; 2 & 4 lethal, 8 merges with (3,2)=8
                const save8Board = [
                  [2, 16, 32, 64],
                  [128, 256, 512, 1024],
                  [2048, 4096, 8192, 16],
                  [32, 64, 8, 0],
                ];
                const save8 = net.chooseSpawn(save8Board, {{
                  mode: "balanced_scaled",
                  balanceState: {{ totalSpawns: 20, countFours: 5, counts: {{ 2: 12, 4: 5, 8: 3 }}, credits: {{ 4: -3, 8: -2, 16: -1 }} }},
                }});
                if (save8.value !== 8 || save8.row !== 3 || save8.col !== 3) {{
                  throw new Error("balanced_scaled failed emergency save with 8: " + JSON.stringify(save8));
                }}

                // 4) 50-move balance check with 4096 tile on board (allowed: [2, 4, 8])
                let b = [
                  [4096, 2, 0, 0],
                  [0, 4, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                ];
                const bal = {{ totalSpawns: 0, countFours: 0, counts: {{}}, credits: {{}} }};
                for (let step = 0; step < 50; step++) {{
                  const mv = net.chooseMove(b, {{ mode: "1ply" }});
                  if (mv.action < 0) break;
                  const after = Game2048Logic.slideBoard(b, mv.action);
                  let maxBefore = 0;
                  for (let r = 0; r < 4; r++)
                    for (let c = 0; c < 4; c++)
                      if (after.board[r][c] > maxBefore) maxBefore = after.board[r][c];
                  const cap = Math.max(4, Math.floor(maxBefore / 512));
                  const sp = net.chooseSpawn(after.board, {{ mode: "balanced_scaled", balanceState: bal }});
                  if (sp.value > cap) {{
                    throw new Error("step " + step + " exceeded cap " + cap + ": " + sp.value);
                  }}
                  for (const v of sp.allowedValues) {{
                    if (v >= 4) bal.credits[v] = (bal.credits[v] || 0) + sp.probs[v];
                  }}
                  if (sp.value >= 4) bal.credits[sp.value] = (bal.credits[sp.value] || 0) - 1;
                  bal.counts[sp.value] = (bal.counts[sp.value] || 0) + 1;
                  bal.totalSpawns++;
                  if (sp.value === 4) bal.countFours++;
                  b = Game2048Logic.cloneBoard(after.board);
                  b[sp.row][sp.col] = sp.value;
                }}
                const r4 = (bal.counts[4] || 0) / bal.totalSpawns;
                const r8 = (bal.counts[8] || 0) / bal.totalSpawns;
                if (r4 < 0.03 || r4 > 0.22) {{
                  throw new Error("balanced_scaled 4 ratio out of range: " + r4);
                }}
                if (r8 > 0.10) {{
                  throw new Error("balanced_scaled 8 ratio too high: " + r8);
                }}
                print(JSON.stringify({{ bal: bal, r4: r4, r8: r8 }}));
                """,
                encoding="utf-8",
            )
            proc = subprocess.run([str(JSC_BIN), str(driver)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            out = json.loads(proc.stdout.strip())
            print(
                f"\n  [Balanced scaled] total={out['bal']['totalSpawns']} "
                f"counts={out['bal']['counts']} "
                f"(4s={out['r4']*100:.1f}%, 8s={out['r8']*100:.1f}%)",
                flush=True,
            )

    @unittest.skipUnless(
        JSC_BIN.exists() and MODEL_META.exists() and WEIGHTS_BIN.exists(),
        "Requires jsc and exported model",
    )
    def test_balanced_devil_mode_in_jsc(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            driver = Path(tmpdir) / "devil_driver.js"
            driver.write_text(
                f"""
                load({json.dumps(str(GAME_LOGIC_JS))});
                load({json.dumps(str(INFERENCE_JS))});
                const meta = JSON.parse(readFile({json.dumps(str(MODEL_META))}));
                const raw = readFile({json.dumps(str(WEIGHTS_BIN))}, "binary");
                const buf = raw instanceof ArrayBuffer
                  ? raw
                  : raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
                const weights = Board2048Inference.decodeFloat16Buffer(buf);
                const net = new Board2048Inference.Board2048NetJS(meta, weights);

                // 1) Kill shot with 4: only (3,3) empty; 2 merges with (3,2)=2 (survives), 4 is lethal
                const kill4Board = [
                  [4, 8, 16, 32],
                  [64, 128, 256, 512],
                  [1024, 2048, 4, 8],
                  [16, 32, 2, 0],
                ];
                const k4 = net.chooseSpawn(kill4Board, {{
                  mode: "balanced_devil",
                  balanceState: {{ totalSpawns: 10, countFours: 5 }},
                }});
                if (k4.value !== 4 || k4.row !== 3 || k4.col !== 3) {{
                  throw new Error("balanced_devil missed lethal 4 kill shot: " + JSON.stringify(k4));
                }}

                // 2) Kill shot with 2: only (3,3) empty; 4 merges with (3,2)=4 (survives), 2 is lethal
                const kill2Board = [
                  [2, 4, 8, 16],
                  [32, 64, 128, 256],
                  [512, 1024, 2, 32],
                  [8, 16, 4, 0],
                ];
                const k2 = net.chooseSpawn(kill2Board, {{
                  mode: "balanced_devil",
                  balanceState: {{ totalSpawns: 10, countFours: 0 }},
                }});
                if (k2.value !== 2 || k2.row !== 3 || k2.col !== 3) {{
                  throw new Error("balanced_devil missed lethal 2 kill shot: " + JSON.stringify(k2));
                }}

                // 3) Adversarial check: devil score < best_2_4 score on mid-game board
                const midBoard = [
                  [1024, 512, 256, 64],
                  [128, 64, 32, 16],
                  [8, 4, 2, 0],
                  [0, 0, 0, 0],
                ];
                const bestPlan = net.chooseSpawn(midBoard, {{ mode: "best_2_4" }});
                const devilPlan = net.chooseSpawn(midBoard, {{ mode: "balanced_devil" }});
                if (!(devilPlan.score < bestPlan.score)) {{
                  throw new Error("devil not worse than best: devil=" + devilPlan.score + " best=" + bestPlan.score);
                }}

                // 4) 40-move balance check
                let b = [
                  [2, 0, 0, 0],
                  [0, 4, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                ];
                const bal = {{ totalSpawns: 0, countFours: 0 }};
                for (let step = 0; step < 40; step++) {{
                  const mv = net.chooseMove(b, {{ mode: "1ply" }});
                  if (mv.action < 0) break;
                  const after = Game2048Logic.slideBoard(b, mv.action);
                  const sp = net.chooseSpawn(after.board, {{ mode: "balanced_devil", balanceState: bal }});
                  if (sp.value !== 2 && sp.value !== 4) {{
                    throw new Error("balanced_devil returned non-2/4: " + sp.value);
                  }}
                  b = Game2048Logic.cloneBoard(after.board);
                  b[sp.row][sp.col] = sp.value;
                  bal.totalSpawns++;
                  if (sp.value === 4) bal.countFours++;
                }}
                const r4 = bal.countFours / bal.totalSpawns;
                if (r4 > 0.22) {{
                  throw new Error("balanced_devil 4 ratio too high: " + r4 + " (" + bal.countFours + "/" + bal.totalSpawns + ")");
                }}
                print(JSON.stringify({{ bestScore: bestPlan.score, devilScore: devilPlan.score, bal: bal, r4: r4 }}));
                """,
                encoding="utf-8",
            )
            proc = subprocess.run([str(JSC_BIN), str(driver)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            out = json.loads(proc.stdout.strip())
            print(
                f"\n  [Balanced devil] devilQ={out['devilScore']:.2f} < bestQ={out['bestScore']:.2f}, "
                f"4s={out['bal']['countFours']}/{out['bal']['totalSpawns']} ({out['r4']*100:.1f}%)",
                flush=True,
            )

    @unittest.skipUnless(
        JSC_BIN.exists() and MODEL_META.exists() and WEIGHTS_BIN.exists(),
        "Requires jsc and exported model",
    )
    def test_balanced_superscale_mode_in_jsc(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            driver = Path(tmpdir) / "superscale_driver.js"
            driver.write_text(
                f"""
                load({json.dumps(str(GAME_LOGIC_JS))});
                load({json.dumps(str(INFERENCE_JS))});
                const meta = JSON.parse(readFile({json.dumps(str(MODEL_META))}));
                const raw = readFile({json.dumps(str(WEIGHTS_BIN))}, "binary");
                const buf = raw instanceof ArrayBuffer
                  ? raw
                  : raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
                const weights = Board2048Inference.decodeFloat16Buffer(buf);
                const net = new Board2048Inference.Board2048NetJS(meta, weights);

                const approx = (a, b, tol) => Math.abs(a - b) <= (tol || 1e-6);

                // 1) Exact distribution unit tests
                const dEarly = Board2048Inference.superscaleSpawnDistribution([
                  [512, 256, 128, 64],
                  [32, 16, 8, 4],
                  [2, 0, 0, 0],
                  [0, 0, 0, 0],
                ]);
                if (JSON.stringify(dEarly.values) !== "[2,4]" || !approx(dEarly.probs[2], 0.9) || !approx(dEarly.probs[4], 0.1)) {{
                  throw new Error("Bad early dist: " + JSON.stringify(dEarly));
                }}

                const dEq = Board2048Inference.superscaleSpawnDistribution([
                  [2048, 1024, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                ]);
                if (JSON.stringify(dEq.values) !== "[2,4,8]" || !approx(dEq.probs[2], 0.5) || !approx(dEq.probs[4], 0.25) || !approx(dEq.probs[8], 0.25)) {{
                  throw new Error("Bad 1024+2048 dist: " + JSON.stringify(dEq));
                }}

                const dWeighted = Board2048Inference.superscaleSpawnDistribution([
                  [2048, 2048, 1024, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                ]);
                if (
                  JSON.stringify(dWeighted.values) !== "[2,4,8]" ||
                  !approx(dWeighted.probs[2], 0.5) ||
                  !approx(dWeighted.probs[4], 1 / 6) ||
                  !approx(dWeighted.probs[8], 2 / 6)
                ) {{
                  throw new Error("Bad 1024+2x2048 dist: " + JSON.stringify(dWeighted));
                }}

                const dMore512 = Board2048Inference.superscaleSpawnDistribution([
                  [512, 512, 1024, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                ]);
                if (
                  JSON.stringify(dMore512.values) !== "[2,4]" ||
                  !approx(dMore512.probs[2], 2 / 3) ||
                  !approx(dMore512.probs[4], 1 / 3)
                ) {{
                  throw new Error("Bad 2x512+1024 dist: " + JSON.stringify(dMore512));
                }}

                const d4096 = Board2048Inference.superscaleSpawnDistribution([
                  [4096, 0, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                ]);
                if (JSON.stringify(d4096.values) !== "[2,16]" || !approx(d4096.probs[2], 0.5) || !approx(d4096.probs[16], 0.5)) {{
                  throw new Error("Bad 4096 dist: " + JSON.stringify(d4096));
                }}

                // 2) 60-step simulated game starting with 1024 & 2048 (target: 50% 2, 25% 4, 25% 8 initially)
                let b = [
                  [2048, 1024, 64, 16],
                  [16, 8, 4, 2],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                ];
                const bal = {{ totalSpawns: 0, countFours: 0, counts: {{}}, credits: {{}} }};
                for (let step = 0; step < 60; step++) {{
                  const mv = net.chooseMove(b, {{ mode: "1ply" }});
                  if (mv.action < 0) break;
                  const after = Game2048Logic.slideBoard(b, mv.action);
                  const expectedDist = Board2048Inference.superscaleSpawnDistribution(after.board);
                  const sp = net.chooseSpawn(after.board, {{ mode: "balanced_superscale", balanceState: bal }});
                  if (!expectedDist.values.includes(sp.value)) {{
                    throw new Error("Unexpected superscale value " + sp.value + " not in " + JSON.stringify(expectedDist.values));
                  }}
                  b = Game2048Logic.cloneBoard(after.board);
                  b[sp.row][sp.col] = sp.value;
                  bal.totalSpawns++;
                  bal.counts[sp.value] = (bal.counts[sp.value] || 0) + 1;
                  if (sp.value === 4) bal.countFours++;
                  for (let i = 0; i < expectedDist.values.length; i++) {{
                    const v = expectedDist.values[i];
                    if (v >= 4) bal.credits[v] = (bal.credits[v] || 0) + expectedDist.probs[v];
                  }}
                  if (sp.value >= 4) bal.credits[sp.value] = (bal.credits[sp.value] || 0) - 1;
                }}
                const r2 = (bal.counts[2] || 0) / bal.totalSpawns;
                if (r2 < 0.42) {{
                  throw new Error("Superscale 2s ratio too low: " + r2 + " counts=" + JSON.stringify(bal.counts));
                }}
                if (!(bal.counts[4] > 0) || !(bal.counts[8] > 0)) {{
                  throw new Error("Expected both 4 and 8 spawns in 1024+2048 game: " + JSON.stringify(bal.counts));
                }}

                print(JSON.stringify({{ bal: bal, r2: r2 }}));
                """,
                encoding="utf-8",
            )
            proc = subprocess.run([str(JSC_BIN), str(driver)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            out = json.loads(proc.stdout.strip())
            print(
                f"\n  [Balanced superscale] total={out['bal']['totalSpawns']} "
                f"counts={out['bal']['counts']} (2s={out['r2']*100:.1f}%)",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
