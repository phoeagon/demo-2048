"""Structural, relative-path, model, and JS syntax checks for docs/ GitHub Pages demos."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
EXT_DIR = REPO_ROOT / "chrome_extension"
JSC_BIN = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc")


class TestDocsDemo(unittest.TestCase):
    def test_docs_files_and_model_parity(self) -> None:
        required = [
            DOCS_DIR / ".nojekyll",
            DOCS_DIR / "favicon.png",
            DOCS_DIR / "index.html",
            DOCS_DIR / "lab.html",
            DOCS_DIR / "css" / "style.css",
            DOCS_DIR / "js" / "game_logic.js",
            DOCS_DIR / "js" / "inference.js",
            DOCS_DIR / "js" / "worker.js",
            DOCS_DIR / "js" / "worker_pool.js",
            DOCS_DIR / "js" / "game_ui.js",
            DOCS_DIR / "js" / "app_default.js",
            DOCS_DIR / "js" / "app_lab.js",
            DOCS_DIR / "model" / "model_meta.json",
            DOCS_DIR / "model" / "weights.fp16.bin",
            REPO_ROOT / ".github" / "workflows" / "ci.yml",
            REPO_ROOT / ".github" / "workflows" / "pages.yml",
            REPO_ROOT / ".gitignore",
            REPO_ROOT / "LICENSE",
        ]
        for path in required:
            self.assertTrue(path.exists(), f"Missing required file: {path}")

        docs_meta = json.loads((DOCS_DIR / "model" / "model_meta.json").read_text(encoding="utf-8"))
        ext_meta = json.loads((EXT_DIR / "model" / "model_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(docs_meta["env_steps"], ext_meta["env_steps"])
        self.assertEqual(docs_meta["total_params"], ext_meta["total_params"])
        self.assertGreaterEqual(docs_meta["env_steps"], 1_000_000)

        expected_bytes = docs_meta["total_params"] * 2
        self.assertEqual((DOCS_DIR / "model" / "weights.fp16.bin").stat().st_size, expected_bytes)
        self.assertEqual((EXT_DIR / "model" / "weights.fp16.bin").stat().st_size, expected_bytes)

    def test_clean_default_vs_full_lab_and_relative_urls(self) -> None:
        index_html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
        lab_html = (DOCS_DIR / "lab.html").read_text(encoding="utf-8")

        # Clean default page: balanced 2/4 only, zero extra AI/customization controls
        self.assertIn("app_default.js", index_html)
        self.assertIn("./lab.html", index_html)
        for forbidden_id in (
            "sel-mode",
            "sel-hijack",
            "btn-step",
            "btn-play",
            "btn-ff",
            "btn-hint",
            "balanced_scaled",
            "balanced_superscale",
            "balanced_devil",
        ):
            self.assertNotIn(forbidden_id, index_html, f"Clean index.html should not contain {forbidden_id}")

        # Full Lab page: all customization & AI playback controls
        self.assertIn("app_lab.js", lab_html)
        self.assertIn("./index.html", lab_html)
        for required_id in (
            "sel-mode",
            "sel-hijack",
            "balanced_scaled",
            "balanced_superscale",
            "balanced_devil",
            "btn-step",
            "btn-play",
            "btn-ff",
            "btn-b10",
            "btn-b50",
            "btn-hint",
            "rng-speed",
            "chk-continue",
            "chk-restart",
        ):
            self.assertIn(required_id, lab_html, f"lab.html missing {required_id}")

        # Ensure no root-absolute asset URLs (must work under /<repo-name>/ on GitHub Pages)
        for name, html in (("index.html", index_html), ("lab.html", lab_html)):
            abs_refs = re.findall(r'(?:src|href)="/(?!/)', html)
            self.assertEqual(abs_refs, [], f"{name} contains root-absolute URL(s): {abs_refs}")

        # Verify shared JS files match extension copies
        for fname in ("game_logic.js", "inference.js"):
            self.assertEqual(
                (DOCS_DIR / "js" / fname).read_text(encoding="utf-8"),
                (EXT_DIR / "src" / fname).read_text(encoding="utf-8"),
                f"docs/js/{fname} drifted from chrome_extension/src/{fname}",
            )

    @unittest.skipUnless(JSC_BIN.exists(), "macOS JavaScriptCore CLI (jsc) not available")
    def test_all_js_files_parse_cleanly(self) -> None:
        js_files = sorted(list((DOCS_DIR / "js").glob("*.js")) + list((EXT_DIR / "src").glob("*.js")))
        self.assertGreaterEqual(len(js_files), 10)
        with tempfile.TemporaryDirectory() as tmpdir:
            checker = Path(tmpdir) / "syntax_check.js"
            paths_json = json.dumps([str(p) for p in js_files])
            checker.write_text(
                f"""
                const files = {paths_json};
                for (const f of files) {{
                  const src = readFile(f);
                  new Function(src);
                }}
                print("SYNTAX_OK " + files.length);
                """,
                encoding="utf-8",
            )
            proc = subprocess.run([str(JSC_BIN), str(checker)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn(f"SYNTAX_OK {len(js_files)}", proc.stdout)

    @unittest.skipUnless(JSC_BIN.exists(), "macOS JavaScriptCore CLI (jsc) not available")
    def test_slide_with_trace_matches_slide_board(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            driver = Path(tmpdir) / "trace_check.js"
            driver.write_text(
                f"""
                load({json.dumps(str(DOCS_DIR / 'js' / 'game_logic.js'))});
                load({json.dumps(str(DOCS_DIR / 'js' / 'game_ui.js'))});
                let seed = 20481234;
                const rand = () => {{ seed = (1664525 * seed + 1013904223) >>> 0; return seed / 4294967296; }};
                const palette = [0, 0, 0, 2, 4, 8, 16, 32, 64, 128, 1024, 2048];
                const boards = [
                  [[2, 2, 2, 0], [0, 2, 2, 2], [2, 2, 2, 2], [4, 2, 2, 0]],
                  [[1024, 1024, 0, 0], [2, 0, 2, 2], [4, 4, 8, 8], [0, 0, 0, 0]],
                ];
                for (let k = 0; k < 50; k++) {{
                  const b = [];
                  for (let r = 0; r < 4; r++) {{
                    const row = [];
                    for (let c = 0; c < 4; c++) row.push(palette[Math.floor(rand() * palette.length)]);
                    b.push(row);
                  }}
                  boards.push(b);
                }}

                for (let i = 0; i < boards.length; i++) {{
                  const b = boards[i];
                  for (let a = 0; a < 4; a++) {{
                    const ref = Game2048Logic.slideBoard(b, a);
                    const tr = Game2048UI.slideWithTrace(b, a);
                    if (
                      JSON.stringify(tr.board) !== JSON.stringify(ref.board) ||
                      tr.moved !== ref.moved ||
                      tr.gained !== ref.gained ||
                      tr.maxTile !== ref.maxTile ||
                      tr.wonHit !== ref.wonHit
                    ) {{
                      throw new Error("trace mismatch i=" + i + " a=" + a);
                    }}
                    // Verify every trace tile matches destination value and valid source coords
                    const check = [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]];
                    for (const t of tr.tiles) {{
                      check[t.row][t.col] = t.value;
                      if (t.mergedFrom) {{
                        if (t.mergedFrom.length !== 2) throw new Error("bad mergedFrom len");
                        for (const s of t.mergedFrom) {{
                          if (b[s.r][s.c] !== s.value || s.value * 2 !== t.value) {{
                            throw new Error("bad merge source i=" + i + " a=" + a);
                          }}
                        }}
                      }} else if (b[t.fromRow][t.fromCol] !== t.value) {{
                        throw new Error("bad slide source i=" + i + " a=" + a);
                      }}
                    }}
                    if (JSON.stringify(check) !== JSON.stringify(ref.board)) {{
                      throw new Error("trace reconstruction mismatch i=" + i + " a=" + a);
                    }}
                  }}
                }}
                print("TRACE_OK " + boards.length);
                """,
                encoding="utf-8",
            )
            proc = subprocess.run([str(JSC_BIN), str(driver)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("TRACE_OK 52", proc.stdout)

    def test_single_flight_precompute_and_select_blur(self) -> None:
        app_lab = (DOCS_DIR / "js" / "app_lab.js").read_text(encoding="utf-8")
        app_default = (DOCS_DIR / "js" / "app_default.js").read_text(encoding="utf-8")
        worker_js = (DOCS_DIR / "js" / "worker.js").read_text(encoding="utf-8")
        pool_js = (DOCS_DIR / "js" / "worker_pool.js").read_text(encoding="utf-8")
        content_js = (EXT_DIR / "src" / "content.js").read_text(encoding="utf-8")
        bg_js = (EXT_DIR / "src" / "background.js").read_text(encoding="utf-8")

        for name, src in (("app_lab.js", app_lab), ("app_default.js", app_default)):
            self.assertNotIn("PRECOMPUTE_SPAWNS", src, f"{name} should not queue unbounded PRECOMPUTE_SPAWNS")
            self.assertIn("Board2048WorkerPool", src, f"{name} should use multi-worker pool")
            self.assertIn(".chooseSpawn(", src, f"{name} should use pooled chooseSpawn")
            self.assertIn("precomputeInFlight", src, f"{name} should gate precompute single-in-flight")
            self.assertIn("urgentSpawnPending", src, f"{name} should prioritize urgent async spawn")

        self.assertIn('msg.type === "INIT_DATA"', worker_js)
        self.assertIn('msg.type === "EVAL_BATCH"', worker_js)
        self.assertIn("collectSpawnAfterstates", pool_js)
        self.assertIn("selectSpawnFromCache", pool_js)
        self.assertIn("valueCache", pool_js)

        self.assertIn("elMode.blur()", app_lab)
        self.assertIn("elHijack.blur()", app_lab)
        self.assertIn("snapshotBalanceState()", app_lab)
        self.assertIn("await game.whenIdle()", app_lab)

        self.assertNotIn("PRECOMPUTE_SPAWNS", content_js)
        self.assertIn('type: "CHOOSE_SPAWN_FOR_ACTION"', content_js)
        self.assertIn("precomputeInFlight", content_js)
        self.assertIn("elMode.blur()", content_js)
        self.assertIn("elHijack.blur()", content_js)
        self.assertIn('msg.type === "CHOOSE_SPAWN_FOR_ACTION"', bg_js)

    @unittest.skipUnless(JSC_BIN.exists(), "macOS JavaScriptCore CLI (jsc) not available")
    def test_collect_and_select_spawn_matches_choose_spawn(self) -> None:
        meta_path = DOCS_DIR / "model" / "model_meta.json"
        weights_path = DOCS_DIR / "model" / "weights.fp16.bin"
        if not meta_path.exists() or not weights_path.exists():
            self.skipTest("Exported model files missing")
        with tempfile.TemporaryDirectory() as tmpdir:
            driver = Path(tmpdir) / "batch_spawn_parity.js"
            driver.write_text(
                f"""
                load({json.dumps(str(DOCS_DIR / 'js' / 'game_logic.js'))});
                load({json.dumps(str(DOCS_DIR / 'js' / 'inference.js'))});
                const meta = JSON.parse(readFile({json.dumps(str(meta_path))}));
                const raw = read({json.dumps(str(weights_path))}, "binary");
                const u8 = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
                const weights = Board2048Inference.decodeFloat16Buffer(
                  u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength)
                );
                const net = new Board2048Inference.Board2048NetJS(meta, weights);

                const boards = [
                  [[0, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0], [0, 0, 2, 0]],
                  [[0, 4, 0, 0], [0, 2, 0, 2], [2, 32, 4, 32], [128, 512, 256, 64]],
                  [[2, 4, 8, 0], [4, 16, 32, 0], [8, 64, 128, 4], [16, 256, 512, 1024]],
                  [[2, 4, 8, 16], [4, 16, 32, 64], [8, 64, 128, 256], [16, 512, 4096, 0]],
                ];
                const modes = ["balanced_2_4", "balanced_devil", "balanced_scaled", "balanced_superscale", "best_2_4", "best_any"];
                const bal = {{ totalSpawns: 39, countFours: 3, counts: {{ 2: 36, 4: 3 }}, credits: {{ 4: 0.92, 8: 0.15 }} }};

                let checked = 0;
                for (let bi = 0; bi < boards.length; bi++) {{
                  const b = boards[bi];
                  for (let mi = 0; mi < modes.length; mi++) {{
                    const mode = modes[mi];
                    const opts = {{ mode: mode, gamma: meta.gamma, rewardScale: meta.reward_scale, balanceState: bal }};
                    const ref = net.chooseSpawn(b, opts);

                    const collected = Board2048Inference.collectSpawnAfterstates(b, mode);
                    const valueMap = new Map();
                    for (let i = 0; i < collected.count; i++) {{
                      const v = net.forwardExps(collected.expsFlat.subarray(i * 16, i * 16 + 16));
                      valueMap.set(collected.keys[i], v);
                    }}
                    const got = Board2048Inference.selectSpawnFromCache(
                      b,
                      (board) => {{
                        const key = Game2048Logic.boardKey(board);
                        if (!valueMap.has(key)) throw new Error("Missing key for mode=" + mode + " board=" + bi);
                        return valueMap.get(key);
                      }},
                      Object.assign({{ uniqueEvals: collected.count }}, opts)
                    );

                    if (
                      got.row !== ref.row ||
                      got.col !== ref.col ||
                      got.value !== ref.value ||
                      got.score !== ref.score
                    ) {{
                      throw new Error(
                        "Mismatch mode=" + mode + " board=" + bi +
                        " ref=" + JSON.stringify(ref) + " got=" + JSON.stringify(got)
                      );
                    }}
                    checked++;
                  }}
                }}
                print("BATCH_SPAWN_PARITY_OK " + checked);
                """,
                encoding="utf-8",
            )
            proc = subprocess.run([str(JSC_BIN), str(driver)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("BATCH_SPAWN_PARITY_OK 24", proc.stdout, f"stdout={proc.stdout}\nstderr={proc.stderr}")

    @unittest.skipUnless(JSC_BIN.exists(), "macOS JavaScriptCore CLI (jsc) not available")
    def test_game_ui_async_spawn_queue_and_restart_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            driver = Path(tmpdir) / "async_ui_check.js"
            driver.write_text(
                f"""
                const makeEl = (id) => {{
                  const children = [];
                  return {{
                    id: id || "",
                    className: "",
                    textContent: "",
                    innerHTML: "",
                    style: {{}},
                    offsetWidth: 0,
                    children: children,
                    appendChild(c) {{ children.push(c); return c; }},
                    querySelector() {{ return null; }},
                    addEventListener() {{}},
                    remove() {{}},
                  }};
                }};
                const els = {{}};
                for (const id of [
                  "tile-layer", "score", "score-box", "best-score",
                  "game-overlay", "overlay-text", "btn-keep-playing",
                  "btn-retry", "btn-new-game", "board-container"
                ]) els[id] = makeEl(id);
                globalThis.document = {{
                  getElementById: (id) => els[id] || null,
                  createElement: (tag) => makeEl(tag),
                  createDocumentFragment: () => makeEl("frag"),
                  addEventListener() {{}},
                }};
                globalThis.localStorage = {{
                  _m: new Map(),
                  getItem(k) {{ return this._m.has(k) ? this._m.get(k) : null; }},
                  setItem(k, v) {{ this._m.set(k, String(v)); }},
                  removeItem(k) {{ this._m.delete(k); }},
                }};

                load({json.dumps(str(DOCS_DIR / 'js' / 'game_logic.js'))});
                load({json.dumps(str(DOCS_DIR / 'js' / 'game_ui.js'))});

                const deferreds = [];
                const spawnedLog = [];
                const afterLog = [];
                let idleFired = false;

                const game = new Game2048UI({{
                  storagePrefix: "test_async_",
                  onResolveSpawn: () => new Promise((resolve) => deferreds.push(resolve)),
                  onSpawned: (sp) => spawnedLog.push(sp),
                  onAfterMove: (info) => afterLog.push(info),
                }});

                game.board = [
                  [2, 0, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                ];
                game.over = false;
                game.won = false;
                game.keepPlaying = false;

                // 1) First move triggers async spawn, immediately slides, sets pendingMove
                const r1 = game.move(1, {{ fromUser: true }}); // RIGHT
                if (!r1.moved || !r1.pending || !game.pendingMove) {{
                  throw new Error("Expected pending async move: " + JSON.stringify(r1));
                }}
                if (game.board[0][3] !== 2) throw new Error("Expected tile to have slid right");
                if (deferreds.length !== 1) throw new Error("Expected 1 deferred spawn");

                game.whenIdle().then(() => {{ idleFired = true; }});

                // 2) Second user move while pending is queued (keep latest only)
                const r2 = game.move(0, {{ fromUser: true }}); // UP (will be overwritten)
                const r3 = game.move(2, {{ fromUser: true }}); // DOWN
                if (!r2.queued || !r3.queued || game.queuedUserAction !== 2) {{
                  throw new Error("Expected latest user action (DOWN=2) queued");
                }}

                // Resolve first async spawn -> places 4 @ (0,0), fires callbacks, replays queued DOWN
                deferreds[0]({{ row: 0, col: 0, value: 4, source: "nn" }});

                // Drain microtasks via chained Promise, then assert state & test restart cancel
                Promise.resolve().then(() => Promise.resolve()).then(() => {{
                  if (!idleFired) throw new Error("Expected whenIdle to resolve");
                  if (spawnedLog.length !== 1 || spawnedLog[0].value !== 4 || spawnedLog[0].source !== "nn") {{
                    throw new Error("Unexpected spawnedLog: " + JSON.stringify(spawnedLog));
                  }}
                  if (afterLog.length !== 1 || afterLog[0].action !== 1) {{
                    throw new Error("Unexpected afterLog: " + JSON.stringify(afterLog));
                  }}
                  if (!game.pendingMove || deferreds.length !== 2) {{
                    throw new Error("Expected queued DOWN move to start second async spawn");
                  }}
                  if (game.board[3][0] !== 4 || game.board[3][3] !== 2) {{
                    throw new Error("Expected queued DOWN to slide both tiles down: " + JSON.stringify(game.board));
                  }}

                  // 3) Restart mid-flight cancels the stale pending spawn
                  game.restart(true);
                  if (game.pendingMove || game.queuedUserAction !== null) {{
                    throw new Error("Expected restart to clear pendingMove and queue");
                  }}
                  deferreds[1]({{ row: 1, col: 1, value: 128, source: "stale" }});
                  return Promise.resolve().then(() => Promise.resolve());
                }}).then(() => {{
                  if (spawnedLog.length !== 1 || afterLog.length !== 1) {{
                    throw new Error("Stale spawn should have been ignored after restart");
                  }}
                  for (let r = 0; r < 4; r++) {{
                    for (let c = 0; c < 4; c++) {{
                      if (game.board[r][c] === 128) throw new Error("Stale tile leaked onto restarted board");
                    }}
                  }}
                  print("ASYNC_UI_OK");
                }}).catch((err) => {{
                  print("ASYNC_UI_ERR: " + err.message);
                }});
                """,
                encoding="utf-8",
            )
            proc = subprocess.run([str(JSC_BIN), str(driver)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("ASYNC_UI_OK", proc.stdout, f"stdout={proc.stdout}\nstderr={proc.stderr}")


if __name__ == "__main__":
    unittest.main()
