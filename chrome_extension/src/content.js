/* Content script injected into https://2048.io/ with Shadow DOM AI controller. */
(function () {
  "use strict";

  if (window.__GAME2048_AI_EXT_LOADED__) return;
  window.__GAME2048_AI_EXT_LOADED__ = true;

  const ACTION_KEYS = ["ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft"];
  const ACTION_ARROWS = ["↑", "→", "↓", "←"];
  const ACTION_NAMES = ["Up", "Right", "Down", "Left"];

  const state = {
    mode: "1ply",
    hijackMode: "off", // "off" | "balanced_2_4" | "balanced_scaled" | "balanced_devil" | "best_2_4" | "best_any"
    hookReady: false,
    balanceState: { totalSpawns: 0, countFours: 0, counts: {}, credits: {} },
    lastSpawn: null,
    precomputeGen: 0,
    precomputeInFlight: false,
    precomputeActions: [],
    precomputeBoard: null,
    precomputeSnapshot: null,
    speedMs: 120,
    autoContinue: true,
    autoRestart: false,
    collapsed: false,
    running: null, // null | "play" | "ff" | "burst"
    burstRemaining: 0,
    burstTotal: 0,
    busy: false,
    runId: 0,
    sessionMoves: 0,
    modelInfo: null,
    lastResult: null,
    statusText: "Loading model...",
  };

  function emitPageEvent(name, detail) {
    window.dispatchEvent(new CustomEvent(name, { detail: detail }));
  }

  function syncHijackConfig(resetBalance) {
    if (resetBalance) {
      state.balanceState = { totalSpawns: 0, countFours: 0, counts: {}, credits: {} };
      state.lastSpawn = null;
    }
    emitPageEvent("__game2048_hijack_config", {
      mode: state.hijackMode,
      resetBalance: Boolean(resetBalance),
    });
  }

  function cancelPrecompute() {
    state.precomputeGen++;
    state.precomputeActions = [];
    state.precomputeBoard = null;
    state.precomputeSnapshot = null;
    emitPageEvent("__game2048_set_precomputed", { plans: {}, merge: false });
  }

  function pumpPrecompute() {
    if (
      state.precomputeInFlight ||
      state.hijackMode === "off" ||
      state.running !== null ||
      !state.hookReady ||
      !state.precomputeBoard ||
      !state.precomputeSnapshot ||
      state.precomputeActions.length === 0
    ) {
      return;
    }
    const action = state.precomputeActions.shift();
    const gen = state.precomputeGen;
    const board = state.precomputeBoard;
    const snap = state.precomputeSnapshot;
    state.precomputeInFlight = true;
    sendMessage({
      type: "CHOOSE_SPAWN_FOR_ACTION",
      board: board,
      action: action,
      hijackMode: snap.hijackMode,
      balanceState: snap.balanceState,
    })
      .then((resp) => {
        if (gen !== state.precomputeGen || state.hijackMode === "off") return;
        if (resp && resp.moved && resp.boardKey && resp.spawnPlan) {
          const plans = {};
          plans[resp.boardKey] = resp.spawnPlan;
          emitPageEvent("__game2048_set_precomputed", { plans: plans, merge: true });
        }
      })
      .catch(() => {
        // Fallback heuristic inside page_hook.js handles any missed precompute
      })
      .finally(() => {
        state.precomputeInFlight = false;
        if (state.precomputeActions.length > 0) {
          pumpPrecompute();
        }
      });
  }

  function precomputeForManualPlay() {
    if (state.hijackMode === "off" || state.running !== null || !state.hookReady) {
      cancelPrecompute();
      return;
    }
    const gs = readGameState();
    if (!gs || gs.over) {
      cancelPrecompute();
      return;
    }
    cancelPrecompute();
    state.precomputeBoard = gs.board;
    state.precomputeActions = [0, 1, 2, 3];
    state.precomputeSnapshot = {
      hijackMode: state.hijackMode,
      balanceState: {
        totalSpawns: state.balanceState.totalSpawns,
        countFours: state.balanceState.countFours,
        counts: Object.assign({}, state.balanceState.counts),
        credits: Object.assign({}, state.balanceState.credits),
      },
    };
    pumpPrecompute();
  }

  /* -------------------- Reading & Controlling 2048.io -------------------- */

  function boardKey(board) {
    let s = "";
    for (let r = 0; r < 4; r++) {
      s += board[r][0] + "," + board[r][1] + "," + board[r][2] + "," + board[r][3] + ";";
    }
    return s;
  }

  function hasOverlayClass(cls) {
    const msg = document.querySelector(".game-message");
    return Boolean(msg && msg.classList.contains(cls));
  }

  function readBoardFromStorage() {
    try {
      const raw = localStorage.getItem("gameState");
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || !parsed.grid || !Array.isArray(parsed.grid.cells)) return null;
      const cells = parsed.grid.cells;
      const board = [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
      ];
      for (let x = 0; x < 4; x++) {
        const col = cells[x];
        if (!Array.isArray(col)) return null;
        for (let y = 0; y < 4; y++) {
          const tile = col[y];
          board[y][x] = tile && typeof tile.value === "number" ? tile.value : 0;
        }
      }
      return {
        board: board,
        score: typeof parsed.score === "number" ? parsed.score : 0,
        over: Boolean(parsed.over) || hasOverlayClass("game-over"),
        wonOverlay: hasOverlayClass("game-won"),
        source: "storage",
      };
    } catch (_err) {
      return null;
    }
  }

  function readBoardFromDOM() {
    const container = document.querySelector(".tile-container");
    if (!container) return null;
    const board = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ];
    const mergedFlag = [
      [false, false, false, false],
      [false, false, false, false],
      [false, false, false, false],
      [false, false, false, false],
    ];

    const tiles = container.querySelectorAll(".tile");
    for (let i = 0; i < tiles.length; i++) {
      const el = tiles[i];
      let col = -1;
      let row = -1;
      for (let j = 0; j < el.classList.length; j++) {
        const cls = el.classList[j];
        if (cls.startsWith("tile-position-")) {
          const parts = cls.split("-");
          if (parts.length === 4) {
            col = parseInt(parts[2], 10) - 1;
            row = parseInt(parts[3], 10) - 1;
          }
          break;
        }
      }
      if (col < 0 || col > 3 || row < 0 || row > 3) continue;
      const inner = el.querySelector(".tile-inner");
      const val = inner ? parseInt(inner.textContent, 10) : 0;
      if (!Number.isFinite(val) || val <= 0) continue;

      const isMerged = el.classList.contains("tile-merged");
      if (isMerged) {
        board[row][col] = val;
        mergedFlag[row][col] = true;
      } else if (!mergedFlag[row][col] && val > board[row][col]) {
        board[row][col] = val;
      }
    }

    const scoreEl = document.querySelector(".score-container");
    const score = scoreEl ? parseInt(scoreEl.textContent, 10) || 0 : 0;
    return {
      board: board,
      score: score,
      over: hasOverlayClass("game-over"),
      wonOverlay: hasOverlayClass("game-won"),
      source: "dom",
    };
  }

  function readGameState() {
    return readBoardFromStorage() || readBoardFromDOM();
  }

  function dispatchArrowMove(action) {
    const key = ACTION_KEYS[action];
    if (!key) return;
    document.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: key,
        code: key,
        bubbles: true,
        cancelable: true,
      })
    );
  }

  function clickSelector(selector) {
    const el = document.querySelector(selector);
    if (!el) return false;
    el.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));
    return true;
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function nextFrame() {
    return new Promise((resolve) => requestAnimationFrame(() => resolve()));
  }

  function sendMessage(payload) {
    return new Promise((resolve, reject) => {
      try {
        chrome.runtime.sendMessage(payload, (response) => {
          const err = chrome.runtime.lastError;
          if (err) return reject(new Error(err.message));
          if (!response || !response.ok) {
            return reject(new Error((response && response.error) || "Unknown worker error"));
          }
          resolve(response);
        });
      } catch (e) {
        reject(e);
      }
    });
  }

  /* -------------------- AI Execution & Control Loop -------------------- */

  function stopRunner(statusMsg) {
    state.runId++;
    state.running = null;
    state.burstRemaining = 0;
    state.burstTotal = 0;
    state.busy = false;
    if (statusMsg) state.statusText = statusMsg;
    renderUI();
    if (state.hijackMode !== "off" && state.hookReady) {
      setTimeout(() => precomputeForManualPlay(), 0);
    }
  }

  async function ensureOverlayCleared(gs) {
    if (gs.wonOverlay) {
      if (state.autoContinue) {
        clickSelector(".keep-playing-button");
        await sleep(30);
        return true;
      }
      stopRunner("Paused at 2048!");
      return false;
    }
    if (gs.over) {
      if (state.autoRestart && state.running !== null) {
        clickSelector(".retry-button") || clickSelector(".restart-button");
        state.sessionMoves = 0;
        await sleep(100);
        return true;
      }
      stopRunner("Game over");
      return false;
    }
    return true;
  }

  async function executeSingleStep(expectedRunId) {
    const gs = readGameState();
    if (!gs) {
      state.statusText = "Waiting for board...";
      renderUI();
      return false;
    }
    const okOverlay = await ensureOverlayCleared(gs);
    if (!okOverlay || expectedRunId !== state.runId) return false;

    const fresh = readGameState();
    if (!fresh || fresh.over) {
      if (fresh && fresh.over) return ensureOverlayCleared(fresh);
      return false;
    }

    const beforeKey = boardKey(fresh.board);
    state.busy = true;
    renderUI();

    let resp;
    try {
      resp = await sendMessage({
        type: "PREDICT",
        board: fresh.board,
        mode: state.mode,
        hijackMode: state.hijackMode,
        balanceState: {
          totalSpawns: state.balanceState.totalSpawns,
          countFours: state.balanceState.countFours,
          counts: Object.assign({}, state.balanceState.counts),
          credits: Object.assign({}, state.balanceState.credits),
        },
      });
    } catch (err) {
      state.busy = false;
      stopRunner("Error: " + (err && err.message ? err.message : err));
      return false;
    }
    state.busy = false;

    if (expectedRunId !== state.runId) return false;
    const res = resp.result;
    state.lastResult = res;

    if (res.action < 0) {
      const check = readGameState();
      if (check && check.over && state.autoRestart && state.running !== null) {
        clickSelector(".retry-button") || clickSelector(".restart-button");
        state.sessionMoves = 0;
        syncHijackConfig(true);
        await sleep(80);
        return true;
      }
      stopRunner("Game over (no moves)");
      return false;
    }

    const nowGs = readGameState();
    if (!nowGs || boardKey(nowGs.board) !== beforeKey) {
      state.statusText = "Board changed — skipped stale move";
      renderUI();
      return true;
    }

    if (state.hijackMode !== "off" && resp.spawnPlan && resp.spawnBoardKey) {
      emitPageEvent("__game2048_set_spawn_plan", {
        boardKey: resp.spawnBoardKey,
        row: resp.spawnPlan.row,
        col: resp.spawnPlan.col,
        value: resp.spawnPlan.value,
        source: resp.spawnPlan.source || "nn",
        probs: resp.spawnPlan.probs || null,
        allowedValues: resp.spawnPlan.allowedValues || null,
      });
    }

    dispatchArrowMove(res.action);
    state.sessionMoves++;
    const afterGs = readGameState();
    if (afterGs && afterGs.wonOverlay && state.autoContinue) {
      clickSelector(".keep-playing-button");
    }

    const ms = res.elapsedMs !== undefined ? res.elapsedMs.toFixed(1) : "?";
    state.statusText =
      ACTION_ARROWS[res.action] +
      " " +
      ACTION_NAMES[res.action] +
      " (" +
      ms +
      " ms" +
      (state.mode === "2ply" ? ", " + res.uniqueLeaves + " leaves" : "") +
      ")";
    renderUI();
    return true;
  }

  async function doStepOnce() {
    if (state.running !== null) {
      stopRunner("Paused");
    }
    cancelPrecompute();
    const id = ++state.runId;
    await executeSingleStep(id);
    if (state.running === null && state.hijackMode !== "off" && state.hookReady) {
      setTimeout(() => precomputeForManualPlay(), 0);
    }
  }

  async function doHint() {
    const gs = readGameState();
    if (!gs) return;
    if (gs.over) {
      state.statusText = "Game over";
      renderUI();
      return;
    }
    const id = ++state.runId;
    state.running = null;
    state.busy = true;
    state.statusText = "Thinking...";
    renderUI();
    try {
      const resp = await sendMessage({ type: "PREDICT", board: gs.board, mode: state.mode });
      if (id !== state.runId) return;
      state.lastResult = resp.result;
      const r = resp.result;
      state.statusText =
        r.action >= 0
          ? "Hint: " + ACTION_ARROWS[r.action] + " " + ACTION_NAMES[r.action] + " (" + r.elapsedMs.toFixed(1) + " ms)"
          : "No legal moves";
    } catch (err) {
      state.statusText = "Error: " + err.message;
    } finally {
      state.busy = false;
      renderUI();
    }
  }

  async function startRunner(kind, burstCount) {
    if (state.running === kind && kind !== "burst") {
      stopRunner("Paused");
      return;
    }
    cancelPrecompute();
    const id = ++state.runId;
    state.running = kind;
    state.burstTotal = kind === "burst" ? burstCount : 0;
    state.burstRemaining = kind === "burst" ? burstCount : 0;
    state.statusText =
      kind === "ff"
        ? "Fast-forwarding..."
        : kind === "burst"
        ? "Burst 0/" + burstCount
        : "Playing...";
    renderUI();

    let stepsSincePaint = 0;
    while (state.runId === id && state.running === kind) {
      const ok = await executeSingleStep(id);
      if (!ok || state.runId !== id || state.running !== kind) break;

      if (kind === "burst") {
        state.burstRemaining--;
        if (state.burstRemaining <= 0) {
          stopRunner("Burst done (" + state.burstTotal + " moves)");
          break;
        }
        state.statusText =
          "Burst " + (state.burstTotal - state.burstRemaining) + "/" + state.burstTotal;
        renderUI();
      }

      if (kind === "ff" || kind === "burst") {
        stepsSincePaint++;
        if (stepsSincePaint >= 2 || state.mode !== "1ply") {
          stepsSincePaint = 0;
          await nextFrame();
        } else {
          await sleep(0);
        }
      } else {
        const delay = Math.max(0, state.speedMs);
        if (delay === 0) {
          await nextFrame();
        } else {
          await sleep(delay);
        }
      }
    }
  }

  function doNewGame() {
    stopRunner("New game");
    state.lastResult = null;
    state.sessionMoves = 0;
    syncHijackConfig(true);
    clickSelector(".restart-button") || clickSelector(".retry-button");
    renderUI();
    if (state.hijackMode !== "off") {
      setTimeout(() => precomputeForManualPlay(), 60);
    }
  }

  /* -------------------- Floating Shadow DOM UI -------------------- */

  const host = document.createElement("div");
  host.id = "game2048-ai-extension-host";
  host.style.cssText =
    "position:fixed;top:16px;right:16px;z-index:2147483647;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;";
  document.documentElement.appendChild(host);

  const shadow = host.attachShadow({ mode: "open" });
  shadow.innerHTML = `
    <style>
      * { box-sizing: border-box; }
      .card {
        width: 248px;
        background: rgba(28, 25, 23, 0.94);
        color: #f5f0e6;
        border: 1px solid rgba(237, 194, 46, 0.35);
        border-radius: 12px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.38);
        backdrop-filter: blur(8px);
        overflow: hidden;
        user-select: none;
        font-size: 12px;
      }
      .card.collapsed { width: auto; }
      .card.collapsed .body { display: none; }
      .header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 8px 10px;
        background: rgba(237, 194, 46, 0.14);
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        cursor: move;
        gap: 8px;
      }
      .title-wrap { display: flex; align-items: center; gap: 6px; font-weight: 700; color: #edc22e; }
      .badge {
        font-size: 10px;
        font-weight: 500;
        color: #d6ccc2;
        background: rgba(255, 255, 255, 0.08);
        padding: 1px 6px;
        border-radius: 99px;
      }
      .icon-btn {
        background: transparent;
        border: none;
        color: #d6ccc2;
        cursor: pointer;
        font-size: 14px;
        line-height: 1;
        padding: 2px 5px;
        border-radius: 5px;
      }
      .icon-btn:hover { background: rgba(255, 255, 255, 0.12); color: #fff; }
      .body { padding: 10px; display: flex; flex-direction: column; gap: 8px; }
      .row { display: flex; gap: 6px; align-items: center; }
      button.ctrl {
        flex: 1;
        border: 1px solid rgba(255, 255, 255, 0.12);
        background: #3a342f;
        color: #f5f0e6;
        border-radius: 7px;
        padding: 6px 4px;
        font-size: 12px;
        font-weight: 600;
        cursor: pointer;
        transition: background 0.12s, border-color 0.12s, transform 0.06s;
      }
      button.ctrl:hover { background: #4a423b; border-color: rgba(237, 194, 46, 0.5); }
      button.ctrl:active { transform: translateY(1px); }
      button.ctrl.primary { background: #edc22e; color: #1c1917; border-color: #edc22e; }
      button.ctrl.primary:hover { background: #f2cf4e; }
      button.ctrl.active { background: #e67e22; color: #fff; border-color: #f39c12; }
      button.ctrl.ff-active { background: #e05a47; color: #fff; border-color: #f07b6b; }
      button.ctrl.small { padding: 4px 6px; font-size: 11px; }
      select {
        flex: 1;
        background: #2c2724;
        color: #f5f0e6;
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 6px;
        padding: 4px 6px;
        font-size: 11px;
        outline: none;
      }
      .label { color: #b8aea2; font-size: 11px; white-space: nowrap; }
      input[type="range"] { flex: 1; accent-color: #edc22e; cursor: pointer; }
      .checks { display: flex; justify-content: space-between; font-size: 11px; color: #d6ccc2; }
      .checks label { display: flex; align-items: center; gap: 4px; cursor: pointer; }
      .checks input { accent-color: #edc22e; cursor: pointer; }
      .bars {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 4px;
        background: rgba(0, 0, 0, 0.25);
        padding: 6px;
        border-radius: 7px;
      }
      .bar-cell { display: flex; flex-direction: column; align-items: center; gap: 2px; font-size: 11px; }
      .bar-track {
        width: 100%;
        height: 22px;
        background: rgba(255, 255, 255, 0.06);
        border-radius: 4px;
        position: relative;
        overflow: hidden;
      }
      .bar-fill {
        position: absolute;
        bottom: 0; left: 0; right: 0;
        background: #7c7268;
        transition: height 0.08s;
      }
      .bar-cell.best .bar-fill { background: #edc22e; }
      .bar-cell.best .bar-dir { color: #edc22e; font-weight: 700; }
      .bar-cell.illegal { opacity: 0.3; }
      .bar-val { font-size: 9px; color: #b8aea2; font-variant-numeric: tabular-nums; }
      .status {
        font-size: 11px;
        color: #d6ccc2;
        background: rgba(0, 0, 0, 0.28);
        padding: 5px 8px;
        border-radius: 6px;
        display: flex;
        justify-content: space-between;
        gap: 6px;
        font-variant-numeric: tabular-nums;
      }
      .status-main { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .hijack-info {
        font-size: 10px;
        color: #c8bfb4;
        background: rgba(237, 194, 46, 0.08);
        border: 1px solid rgba(237, 194, 46, 0.22);
        border-radius: 6px;
        padding: 4px 7px;
        line-height: 1.35;
        font-variant-numeric: tabular-nums;
      }
      .hijack-info.warn {
        color: #f6b26b;
        background: rgba(230, 126, 34, 0.14);
        border-color: rgba(230, 126, 34, 0.35);
      }
      .hijack-info.hidden { display: none; }
      .hint-keys { font-size: 10px; color: #8c8277; text-align: center; }
    </style>
    <div class="card" id="card">
      <div class="header" id="drag-handle">
        <div class="title-wrap">
          <span>2048 AI</span>
          <span class="badge" id="model-badge">loading</span>
        </div>
        <button class="icon-btn" id="btn-collapse" title="Collapse / Expand">–</button>
      </div>
      <div class="body">
        <div class="row">
          <button class="ctrl" id="btn-step" title="Single Step (.)">▶| Step</button>
          <button class="ctrl primary" id="btn-play" title="Play / Pause (Space)">▶ Play</button>
          <button class="ctrl" id="btn-ff" title="Fast-Forward (F)">⏩ FF</button>
        </div>
        <div class="row">
          <button class="ctrl small" id="btn-b10">+10</button>
          <button class="ctrl small" id="btn-b50">+50</button>
          <button class="ctrl small" id="btn-hint">Hint</button>
          <button class="ctrl small" id="btn-restart" title="New Game">↺ New</button>
        </div>
        <div class="row">
          <span class="label">Mode</span>
          <select id="sel-mode">
            <option value="1ply">1-Ply (Fast)</option>
            <option value="1ply_d4">1-Ply + D4 (8×)</option>
            <option value="2ply">2-Ply Expectimax</option>
          </select>
        </div>
        <div class="row">
          <span class="label">Spawn</span>
          <select id="sel-hijack">
            <option value="off">Off (Fair RNG)</option>
            <option value="balanced_2_4">1: Balanced 2/4 (~90/10)</option>
            <option value="balanced_scaled">Balanced Scaled (≤ max/512)</option>
            <option value="balanced_superscale">Balanced Superscale (N×256, ≥50% 2s)</option>
            <option value="balanced_devil">Balanced Devil (~90/10 😈)</option>
            <option value="best_2_4">2: Best 2 or 4</option>
            <option value="best_any">3: Best Any Tile</option>
          </select>
        </div>
        <div class="hijack-info hidden" id="hijack-info"></div>
        <div class="row">
          <span class="label">Delay</span>
          <input type="range" id="rng-speed" min="0" max="500" step="10" value="120" />
          <span class="label" id="lbl-speed" style="min-width:36px;text-align:right;">120ms</span>
        </div>
        <div class="checks">
          <label><input type="checkbox" id="chk-continue" checked />Auto-continue</label>
          <label><input type="checkbox" id="chk-restart" />Auto-restart</label>
        </div>
        <div class="bars" id="bars">
          ${[0, 1, 2, 3]
            .map(
              (a) => `
            <div class="bar-cell" data-a="${a}">
              <div class="bar-track"><div class="bar-fill" style="height:0%"></div></div>
              <div class="bar-dir">${ACTION_ARROWS[a]}</div>
              <div class="bar-val">—</div>
            </div>`
            )
            .join("")}
        </div>
        <div class="status">
          <span class="status-main" id="status-main">Loading model...</span>
          <span id="status-moves">#0</span>
        </div>
        <div class="hint-keys">Keys: Space Play/Pause · . Step · F Fast-Forward</div>
      </div>
    </div>
  `;

  const elCard = shadow.getElementById("card");
  const elBadge = shadow.getElementById("model-badge");
  const elCollapse = shadow.getElementById("btn-collapse");
  const elStep = shadow.getElementById("btn-step");
  const elPlay = shadow.getElementById("btn-play");
  const elFF = shadow.getElementById("btn-ff");
  const elB10 = shadow.getElementById("btn-b10");
  const elB50 = shadow.getElementById("btn-b50");
  const elHint = shadow.getElementById("btn-hint");
  const elRestart = shadow.getElementById("btn-restart");
  const elMode = shadow.getElementById("sel-mode");
  const elHijack = shadow.getElementById("sel-hijack");
  const elHijackInfo = shadow.getElementById("hijack-info");
  const elSpeed = shadow.getElementById("rng-speed");
  const elSpeedLbl = shadow.getElementById("lbl-speed");
  const elContinue = shadow.getElementById("chk-continue");
  const elAutoRestart = shadow.getElementById("chk-restart");
  const elStatus = shadow.getElementById("status-main");
  const elMoves = shadow.getElementById("status-moves");
  const elBarCells = Array.from(shadow.querySelectorAll(".bar-cell"));

  function renderUI() {
    elCard.classList.toggle("collapsed", state.collapsed);
    elCollapse.textContent = state.collapsed ? "+" : "–";

    if (state.modelInfo) {
      const kSteps = Math.round(state.modelInfo.env_steps / 1000);
      elBadge.textContent = kSteps + "k";
      elBadge.title =
        "best.pt | steps=" +
        state.modelInfo.env_steps +
        " | eval_mean=" +
        Math.round(state.modelInfo.best_eval_score) +
        " | gamma=" +
        state.modelInfo.gamma;
    }

    elPlay.textContent = state.running === "play" ? "⏸ Pause" : "▶ Play";
    elPlay.classList.toggle("active", state.running === "play");
    elPlay.classList.toggle("primary", state.running !== "play");

    elFF.textContent = state.running === "ff" ? "⏸ Stop" : "⏩ FF";
    elFF.classList.toggle("ff-active", state.running === "ff");

    elSpeedLbl.textContent = state.speedMs + "ms";
    elStatus.textContent = state.statusText;
    elMoves.textContent = "#" + state.sessionMoves;

    if (state.hijackMode === "off") {
      elHijackInfo.classList.add("hidden");
      elHijackInfo.classList.remove("warn");
    } else if (!state.hookReady) {
      elHijackInfo.classList.remove("hidden");
      elHijackInfo.classList.add("warn");
      elHijackInfo.textContent = "Refresh 2048.io tab to activate tile hijack hook.";
    } else {
      elHijackInfo.classList.remove("hidden", "warn");
      const parts = [];
      const b = state.balanceState;
      if (state.lastSpawn) {
        parts.push(
          "Last: " +
            state.lastSpawn.value +
            " @ (" +
            (state.lastSpawn.row + 1) +
            "," +
            (state.lastSpawn.col + 1) +
            ")" +
            (state.lastSpawn.source === "fallback" ? "*" : "")
        );
      } else {
        parts.push("Hook active");
      }
      if (b.totalSpawns > 0) {
        if ((state.hijackMode === "balanced_scaled" || state.hijackMode === "balanced_superscale") && b.counts) {
          const minTier = state.hijackMode === "balanced_superscale" ? 2 : 4;
          const tiers = Object.keys(b.counts)
            .map((k) => Number(k))
            .filter((v) => v >= minTier && b.counts[v] > 0)
            .sort((a, c) => a - c);
          if (tiers.length > 0) {
            parts.push(
              tiers
                .map((v) => v + ": " + ((100 * b.counts[v]) / b.totalSpawns).toFixed(1) + "%")
                .join(" · ")
            );
          } else {
            parts.push("4+: 0.0% (0/" + b.totalSpawns + ")");
          }
        } else {
          const pct = ((100 * b.countFours) / b.totalSpawns).toFixed(1);
          parts.push("4s: " + pct + "% (" + b.countFours + "/" + b.totalSpawns + ")");
        }
      }
      elHijackInfo.textContent = parts.join(" · ");
    }

    const r = state.lastResult;
    if (!r) {
      for (const cell of elBarCells) {
        cell.classList.remove("best", "illegal");
        cell.querySelector(".bar-fill").style.height = "0%";
        cell.querySelector(".bar-val").textContent = "—";
      }
      return;
    }

    const validScores = r.scores.filter((s, idx) => r.legal[idx] && typeof s === "number");
    const minS = validScores.length ? Math.min.apply(null, validScores) : 0;
    const maxS = validScores.length ? Math.max.apply(null, validScores) : 1;
    const span = maxS - minS;

    for (let a = 0; a < 4; a++) {
      const cell = elBarCells[a];
      const fill = cell.querySelector(".bar-fill");
      const val = cell.querySelector(".bar-val");
      cell.classList.toggle("best", a === r.action);
      cell.classList.toggle("illegal", !r.legal[a]);
      if (r.legal[a] && typeof r.scores[a] === "number") {
        const pct = span > 1e-6 ? 18 + 82 * ((r.scores[a] - minS) / span) : 100;
        fill.style.height = Math.max(8, Math.min(100, pct)).toFixed(0) + "%";
        val.textContent = r.scores[a].toFixed(2);
      } else {
        fill.style.height = "0%";
        val.textContent = "×";
      }
    }
  }

  /* Wire controls */
  elCollapse.addEventListener("click", (e) => {
    e.stopPropagation();
    state.collapsed = !state.collapsed;
    renderUI();
  });
  elStep.addEventListener("click", () => doStepOnce());
  elPlay.addEventListener("click", () => startRunner("play"));
  elFF.addEventListener("click", () => startRunner("ff"));
  elB10.addEventListener("click", () => startRunner("burst", 10));
  elB50.addEventListener("click", () => startRunner("burst", 50));
  elHint.addEventListener("click", () => doHint());
  elRestart.addEventListener("click", () => doNewGame());
  elMode.addEventListener("change", () => {
    state.mode = elMode.value;
    state.statusText = "Mode: " + elMode.options[elMode.selectedIndex].text;
    elMode.blur();
    renderUI();
  });
  elHijack.addEventListener("change", () => {
    state.hijackMode = elHijack.value;
    syncHijackConfig(true);
    state.statusText = "Spawn: " + elHijack.options[elHijack.selectedIndex].text;
    elHijack.blur();
    renderUI();
    if (state.hijackMode !== "off") {
      precomputeForManualPlay();
    } else {
      cancelPrecompute();
    }
  });
  elSpeed.addEventListener("input", () => {
    state.speedMs = parseInt(elSpeed.value, 10) || 0;
    renderUI();
  });
  elContinue.addEventListener("change", () => {
    state.autoContinue = elContinue.checked;
  });
  elAutoRestart.addEventListener("change", () => {
    state.autoRestart = elAutoRestart.checked;
  });

  /* Draggable header */
  const dragHandle = shadow.getElementById("drag-handle");
  let dragging = false;
  let dragOffsetX = 0;
  let dragOffsetY = 0;
  dragHandle.addEventListener("mousedown", (e) => {
    if (e.target === elCollapse) return;
    dragging = true;
    const rect = host.getBoundingClientRect();
    dragOffsetX = e.clientX - rect.left;
    dragOffsetY = e.clientY - rect.top;
    host.style.right = "auto";
    host.style.left = rect.left + "px";
    host.style.top = rect.top + "px";
    e.preventDefault();
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const x = Math.max(4, Math.min(window.innerWidth - 60, e.clientX - dragOffsetX));
    const y = Math.max(4, Math.min(window.innerHeight - 40, e.clientY - dragOffsetY));
    host.style.left = x + "px";
    host.style.top = y + "px";
  });
  window.addEventListener("mouseup", () => {
    dragging = false;
  });

  /* Keyboard shortcuts (ignore inside inputs and when modifiers held) */
  document.addEventListener("keydown", (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const tag = (e.target && e.target.tagName ? e.target.tagName : "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (e.key === " ") {
      e.preventDefault();
      startRunner("play");
    } else if (e.key === ".") {
      e.preventDefault();
      doStepOnce();
    } else if (e.key === "f" || e.key === "F") {
      e.preventDefault();
      startRunner("ff");
    }
  });

  /* Events from MAIN-world page_hook.js */
  window.addEventListener("__game2048_hook_ready", () => {
    state.hookReady = true;
    syncHijackConfig(false);
    renderUI();
    if (state.hijackMode !== "off") {
      precomputeForManualPlay();
    }
  });
  window.addEventListener("__game2048_tile_spawned", (e) => {
    const d = e && e.detail;
    if (!d) return;
    state.lastSpawn = { row: d.row, col: d.col, value: d.value, source: d.source };
    if (typeof d.totalSpawns === "number" && typeof d.countFours === "number") {
      state.balanceState.totalSpawns = d.totalSpawns;
      state.balanceState.countFours = d.countFours;
    }
    if (d.counts && typeof d.counts === "object") {
      state.balanceState.counts = Object.assign({}, d.counts);
    }
    if (d.credits && typeof d.credits === "object") {
      state.balanceState.credits = Object.assign({}, d.credits);
    }
    renderUI();
    if (state.running === null && state.hijackMode !== "off") {
      setTimeout(() => precomputeForManualPlay(), 0);
    }
  });
  emitPageEvent("__game2048_hook_ping", {});

  /* Initial model load */
  renderUI();
  sendMessage({ type: "GET_MODEL_INFO" })
    .then((resp) => {
      state.modelInfo = resp.info;
      state.statusText = "Ready (eval avg " + Math.round(resp.info.best_eval_score) + ")";
      renderUI();
    })
    .catch((err) => {
      state.statusText = "Load err: " + err.message;
      renderUI();
    });
})();
