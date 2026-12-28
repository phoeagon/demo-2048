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


if __name__ == "__main__":
    unittest.main()
