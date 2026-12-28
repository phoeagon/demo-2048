/* Full AI & Spawn Customization Lab controller for docs/lab.html. */
(function () {
  "use strict";

  const Logic = window.Game2048Logic;
  const ARROWS = Logic.ACTION_ARROWS;
  const NAMES = Logic.ACTION_NAMES;

  window.setupThemeToggle(document.getElementById("btn-theme"));

  const state = {
    mode: "1ply",
    hijackMode: "balanced_2_4",
    speedMs: 80,
    autoContinue: true,
    autoRestart: false,
    running: null, // null | "play" | "ff" | "burst"
    burstRemaining: 0,
    burstTotal: 0,
    runId: 0,
    sessionMoves: 0,
    workerReady: false,
    balanceState: { totalSpawns: 0, countFours: 0, counts: {}, credits: {} },
    lastSpawn: null,
    lastResult: null,
    statusText: "Loading neural net...",
    modelInfo: null,
  };

  const precomputedPlans = new Map();
  let precomputeGen = 0;
  let precomputeInFlight = false;
  let precomputeTasks = [];
  let precomputeSnapshot = null;
  let urgentSpawnPending = false;
  let msgSeq = 0;
  const pending = new Map();
  const worker = new Worker("./js/worker.js");
  worker.onmessage = (event) => {
    const msg = event.data || {};
    const cb = pending.get(msg.id);
    if (cb) {
      pending.delete(msg.id);
      if (msg.ok) cb.resolve(msg);
      else cb.reject(new Error(msg.error || "Worker error"));
    }
  };

  function callWorker(payload) {
    return new Promise((resolve, reject) => {
      const id = ++msgSeq;
      pending.set(id, { resolve: resolve, reject: reject });
      worker.postMessage(Object.assign({ id: id }, payload));
    });
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }
  function nextFrame() {
    return new Promise((resolve) => requestAnimationFrame(() => resolve()));
  }

  /* UI references */
  const elBadge = document.getElementById("model-badge");
  const elStep = document.getElementById("btn-step");
  const elPlay = document.getElementById("btn-play");
  const elFF = document.getElementById("btn-ff");
  const elB10 = document.getElementById("btn-b10");
  const elB50 = document.getElementById("btn-b50");
  const elHint = document.getElementById("btn-hint");
  const elResetBal = document.getElementById("btn-reset-bal");
  const elMode = document.getElementById("sel-mode");
  const elHijack = document.getElementById("sel-hijack");
  const elSpeed = document.getElementById("rng-speed");
  const elSpeedLbl = document.getElementById("lbl-speed");
  const elContinue = document.getElementById("chk-continue");
  const elAutoRestart = document.getElementById("chk-restart");
  const elStatus = document.getElementById("status-main");
  const elMoves = document.getElementById("status-moves");
  const elSpawnLast = document.getElementById("spawn-last");
  const elSpawnBal = document.getElementById("spawn-balance");
  const elBarCells = Array.from(document.querySelectorAll(".bar-cell"));

  const elMSteps = document.getElementById("m-steps");
  const elMMean = document.getElementById("m-mean");
  const elMMax = document.getElementById("m-max");
  const elMR2048 = document.getElementById("m-r2048");
  const elMParams = document.getElementById("m-params");

  function renderPanel() {
    elPlay.textContent = state.running === "play" ? "⏸ Pause" : "▶ Play";
    elPlay.classList.toggle("active-play", state.running === "play");
    elPlay.classList.toggle("accent", state.running !== "play");

    elFF.textContent = state.running === "ff" ? "⏸ Stop" : "⏩ FF";
    elFF.classList.toggle("active-ff", state.running === "ff");

    elSpeedLbl.textContent = state.speedMs + "ms";
    elStatus.textContent = state.statusText;
    elMoves.textContent = "#" + state.sessionMoves;

    if (state.lastSpawn) {
      elSpawnLast.textContent =
        "Spawn: " +
        state.lastSpawn.value +
        " @ (" +
        (state.lastSpawn.row + 1) +
        "," +
        (state.lastSpawn.col + 1) +
        ")" +
        (state.lastSpawn.source === "fallback" ? "*" : "");
    } else {
      elSpawnLast.textContent = "Last spawn: —";
    }

    const b = state.balanceState;
    if (b.totalSpawns > 0) {
      if (state.hijackMode === "balanced_scaled" && b.counts) {
        const tiers = Object.keys(b.counts)
          .map((k) => Number(k))
          .filter((v) => v >= 4 && b.counts[v] > 0)
          .sort((a, c) => a - c);
        if (tiers.length > 0) {
          elSpawnBal.textContent = tiers
            .map((v) => v + ": " + ((100 * b.counts[v]) / b.totalSpawns).toFixed(1) + "%")
            .join(" · ");
        } else {
          elSpawnBal.textContent = "4+: 0.0% (0/" + b.totalSpawns + ")";
        }
      } else {
        const pct = ((100 * b.countFours) / b.totalSpawns).toFixed(1);
        elSpawnBal.textContent = "4s: " + pct + "% (" + b.countFours + "/" + b.totalSpawns + ")";
      }
    } else {
      elSpawnBal.textContent = "4s: —";
    }

    const info = state.modelInfo;
    if (info) {
      elBadge.textContent = Math.round(info.env_steps / 1000) + "k steps";
      elMSteps.textContent = info.env_steps.toLocaleString();
      elMMean.textContent = Math.round(info.best_eval_score).toLocaleString();
      const ex = info.extra || {};
      elMMax.textContent = ex.max_score ? ex.max_score.toLocaleString() : "—";
      elMR2048.textContent =
        typeof ex.reach_2048 === "number" ? Math.round(ex.reach_2048 * 100) + "%" : "—";
      elMParams.textContent = (info.total_params / 1e6).toFixed(2) + "M";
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
        const pct = span > 1e-6 ? 16 + 84 * ((r.scores[a] - minS) / span) : 100;
        fill.style.height = Math.max(8, Math.min(100, pct)).toFixed(0) + "%";
        val.textContent = r.scores[a].toFixed(2);
      } else {
        fill.style.height = "0%";
        val.textContent = "×";
      }
    }
  }

  function snapshotBalanceState() {
    return {
      totalSpawns: state.balanceState.totalSpawns,
      countFours: state.balanceState.countFours,
      counts: Object.assign({}, state.balanceState.counts),
      credits: Object.assign({}, state.balanceState.credits),
    };
  }

  function cancelPrecompute() {
    precomputeGen++;
    precomputeTasks = [];
    precomputeSnapshot = null;
    precomputedPlans.clear();
  }

  function resetBalance() {
    state.balanceState = { totalSpawns: 0, countFours: 0, counts: {}, credits: {} };
    state.lastSpawn = null;
    cancelPrecompute();
  }

  function scaledSpawnDistribution(maxTile) {
    const maxAllowed = Math.max(4, Math.floor((Number(maxTile) || 0) / 512));
    const values = [];
    const raw = [];
    let v = 2;
    while (v <= maxAllowed) {
      values.push(v);
      if (v === 2) raw.push(0.9);
      else if (v === 4) raw.push(0.1);
      else raw.push(raw[raw.length - 1] * 0.25);
      v *= 2;
    }
    let sum = 0;
    for (let i = 0; i < raw.length; i++) sum += raw[i];
    const probs = {};
    for (let i = 0; i < values.length; i++) probs[values[i]] = raw[i] / sum;
    return { values: values, probs: probs, maxAllowed: maxAllowed };
  }

  function fallbackSpawn(board) {
    if (state.hijackMode === "off") return null;
    const empty = [];
    let maxTile = 0;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const v = board[r][c];
        if (v === 0) empty.push([r, c]);
        else if (v > maxTile) maxTile = v;
      }
    }
    if (!empty.length) return null;
    if (state.hijackMode === "best_any") {
      return { row: empty[0][0], col: empty[0][1], value: Math.max(4, Math.min(maxTile, 2048)), source: "fallback" };
    }
    if (state.hijackMode === "balanced_scaled") {
      const dist = scaledSpawnDistribution(maxTile);
      let val = 2;
      for (let i = 1; i < dist.values.length; i++) {
        const tier = dist.values[i];
        if ((Number(state.balanceState.credits[tier]) || 0) >= 0.9) {
          val = tier;
          break;
        }
      }
      return {
        row: empty[0][0],
        col: empty[0][1],
        value: val,
        source: "fallback",
        probs: dist.probs,
        allowedValues: dist.values,
      };
    }
    if (state.hijackMode === "balanced_devil") {
      const bal = 0.1 * state.balanceState.totalSpawns - state.balanceState.countFours;
      const val = bal >= 0.9 ? 4 : 2;
      let worstCell = empty[0];
      let worstScore = 1e9;
      for (let i = 0; i < empty.length; i++) {
        const r = empty[i][0];
        const c = empty[i][1];
        const adjMatch =
          (r > 0 && board[r - 1][c] === val) ||
          (r < 3 && board[r + 1][c] === val) ||
          (c > 0 && board[r][c - 1] === val) ||
          (c < 3 && board[r][c + 1] === val);
        const isCorner = (r === 0 || r === 3) && (c === 0 || c === 3);
        const s = (adjMatch ? 10 : 0) + (isCorner ? 3 : 0);
        if (s < worstScore) {
          worstScore = s;
          worstCell = [r, c];
        }
      }
      return { row: worstCell[0], col: worstCell[1], value: val, source: "fallback" };
    }
    const bal = 0.1 * state.balanceState.totalSpawns - state.balanceState.countFours;
    const val =
      state.hijackMode === "balanced_2_4"
        ? bal >= 0.9
          ? 4
          : Math.random() < 0.9
          ? 2
          : 4
        : 2;
    return { row: empty[0][0], col: empty[0][1], value: val, source: "fallback" };
  }

  function pumpPrecompute() {
    if (
      precomputeInFlight ||
      urgentSpawnPending ||
      !state.workerReady ||
      state.hijackMode === "off" ||
      state.running !== null ||
      precomputeTasks.length === 0 ||
      !precomputeSnapshot
    ) {
      return;
    }
    const task = precomputeTasks.shift();
    const gen = precomputeGen;
    const snap = precomputeSnapshot;
    precomputeInFlight = true;
    callWorker({
      type: "CHOOSE_SPAWN",
      afterBoard: task.afterBoard,
      hijackMode: snap.hijackMode,
      balanceState: snap.balanceState,
    })
      .then((resp) => {
        if (gen !== precomputeGen || state.hijackMode === "off") return;
        if (resp && resp.spawnPlan) {
          precomputedPlans.set(task.key, resp.spawnPlan);
        }
      })
      .catch((err) => {
        if (typeof console !== "undefined" && console.warn) {
          console.warn("Precompute spawn failed:", err);
        }
      })
      .finally(() => {
        precomputeInFlight = false;
        if (precomputeTasks.length > 0 && !urgentSpawnPending) {
          pumpPrecompute();
        }
      });
  }

  function precomputeForManual(preferredAction) {
    if (
      !state.workerReady ||
      state.hijackMode === "off" ||
      state.running !== null ||
      game.isTerminated() ||
      game.pendingMove
    ) {
      cancelPrecompute();
      return;
    }
    cancelPrecompute();
    const order = [];
    if (typeof preferredAction === "number" && preferredAction >= 0 && preferredAction < 4) {
      order.push(preferredAction);
    }
    for (let a = 0; a < 4; a++) {
      if (a !== preferredAction) order.push(a);
    }
    const seen = new Set();
    const tasks = [];
    for (let i = 0; i < order.length; i++) {
      const res = Logic.slideBoard(game.board, order[i]);
      if (!res.moved) continue;
      const key = Logic.boardKey(res.board);
      if (seen.has(key)) continue;
      seen.add(key);
      tasks.push({ key: key, afterBoard: res.board });
    }
    precomputeTasks = tasks;
    precomputeSnapshot = {
      hijackMode: state.hijackMode,
      balanceState: snapshotBalanceState(),
    };
    pumpPrecompute();
  }

  const game = new window.Game2048UI({
    storagePrefix: "game2048_lab_v1_",
    onResolveSpawn: (afterBoard) => {
      if (state.hijackMode === "off") return null;
      const key = Logic.boardKey(afterBoard);
      if (precomputedPlans.has(key)) {
        const plan = precomputedPlans.get(key);
        precomputedPlans.delete(key);
        return plan;
      }
      if (state.workerReady) {
        cancelPrecompute();
        urgentSpawnPending = true;
        const modeSnap = state.hijackMode;
        const balSnap = snapshotBalanceState();
        const boardCopy = Logic.cloneBoard(afterBoard);
        return callWorker({
          type: "CHOOSE_SPAWN",
          afterBoard: boardCopy,
          hijackMode: modeSnap,
          balanceState: balSnap,
        })
          .then((resp) => (resp && resp.spawnPlan ? resp.spawnPlan : fallbackSpawn(boardCopy)))
          .catch(() => fallbackSpawn(boardCopy))
          .finally(() => {
            urgentSpawnPending = false;
            pumpPrecompute();
          });
      }
      return fallbackSpawn(afterBoard);
    },
    onSpawned: (sp) => {
      state.lastSpawn = sp;
      if (sp.value === 2 || sp.value === 4 || state.hijackMode !== "off") {
        state.balanceState.totalSpawns++;
        state.balanceState.counts[sp.value] = (state.balanceState.counts[sp.value] || 0) + 1;
        if (sp.value === 4) state.balanceState.countFours++;
        if (state.hijackMode === "balanced_scaled") {
          const dist =
            sp.probs && Array.isArray(sp.allowedValues)
              ? { values: sp.allowedValues, probs: sp.probs }
              : scaledSpawnDistribution(game.maxTile);
          for (let i = 0; i < dist.values.length; i++) {
            const v = dist.values[i];
            if (v >= 4) {
              state.balanceState.credits[v] =
                (Number(state.balanceState.credits[v]) || 0) + dist.probs[v];
            }
          }
          if (sp.value >= 4) {
            state.balanceState.credits[sp.value] =
              (Number(state.balanceState.credits[sp.value]) || 0) - 1;
          }
        }
      }
      renderPanel();
    },
    onAfterMove: (info) => {
      if (!info.over && state.running === null && state.hijackMode !== "off") {
        precomputeForManual(info.action);
      }
    },
    onRestart: (isUser) => {
      if (isUser) stopRunner("New game");
      state.lastResult = null;
      state.sessionMoves = 0;
      resetBalance();
      renderPanel();
      if (state.hijackMode !== "off") precomputeForManual();
    },
    onUserKey: () => {
      if (state.running !== null) stopRunner("Paused (manual move)");
    },
  });

  function stopRunner(msg) {
    state.runId++;
    state.running = null;
    state.burstRemaining = 0;
    state.burstTotal = 0;
    if (msg) state.statusText = msg;
    renderPanel();
    if (state.workerReady && state.hijackMode !== "off" && !game.isTerminated() && !game.pendingMove) {
      precomputeForManual();
    }
  }

  async function executeAIStep(expectedRunId) {
    if (!state.workerReady) {
      state.statusText = "Waiting for model...";
      renderPanel();
      return false;
    }
    await game.whenIdle();
    if (expectedRunId !== state.runId) return false;
    if (game.won && !game.keepPlaying) {
      if (state.autoContinue) {
        game.continuePlaying();
      } else {
        stopRunner("Paused at 2048!");
        return false;
      }
    }
    if (game.over) {
      if (state.autoRestart && state.running !== null) {
        game.restart(false);
        await sleep(50);
        return true;
      }
      stopRunner("Game over");
      return false;
    }

    const beforeKey = Logic.boardKey(game.board);
    const resp = await callWorker({
      type: "PREDICT",
      board: game.board,
      mode: state.mode,
      hijackMode: state.hijackMode,
      balanceState: snapshotBalanceState(),
    });
    if (expectedRunId !== state.runId) return false;
    const res = resp.result;
    state.lastResult = res;
    if (res.action < 0) {
      stopRunner("Game over");
      return false;
    }
    if (Logic.boardKey(game.board) !== beforeKey) {
      return true;
    }

    const moved = game.move(res.action, {
      explicitSpawn: state.hijackMode !== "off" ? resp.spawnPlan : null,
      fromUser: false,
    });
    if (moved.moved) {
      state.sessionMoves++;
      if (game.won && !game.keepPlaying && state.autoContinue) {
        game.continuePlaying();
      }
    }
    state.statusText =
      ARROWS[res.action] +
      " " +
      NAMES[res.action] +
      " (" +
      res.elapsedMs.toFixed(1) +
      " ms" +
      (state.mode === "2ply" ? ", " + res.uniqueLeaves + " leaves" : "") +
      ")";
    renderPanel();
    return true;
  }

  async function doStepOnce() {
    if (state.running !== null) stopRunner("Paused");
    cancelPrecompute();
    const id = ++state.runId;
    await executeAIStep(id);
  }

  async function doHint() {
    if (!state.workerReady || game.isTerminated()) return;
    stopRunner("Thinking...");
    cancelPrecompute();
    const id = state.runId;
    await game.whenIdle();
    if (id !== state.runId) return;
    const resp = await callWorker({ type: "PREDICT", board: game.board, mode: state.mode });
    if (id !== state.runId) return;
    state.lastResult = resp.result;
    const r = resp.result;
    state.statusText =
      r.action >= 0
        ? "Hint: " + ARROWS[r.action] + " " + NAMES[r.action] + " (" + r.elapsedMs.toFixed(1) + " ms)"
        : "No legal moves";
    renderPanel();
    if (state.hijackMode !== "off" && !game.isTerminated() && !game.pendingMove) {
      precomputeForManual();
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
      kind === "ff" ? "Fast-forwarding..." : kind === "burst" ? "Burst 0/" + burstCount : "Playing...";
    renderPanel();

    let count = 0;
    while (state.runId === id && state.running === kind) {
      const ok = await executeAIStep(id);
      if (!ok || state.runId !== id || state.running !== kind) break;
      if (kind === "burst") {
        state.burstRemaining--;
        if (state.burstRemaining <= 0) {
          stopRunner("Burst done (" + state.burstTotal + ")");
          break;
        }
        state.statusText = "Burst " + (state.burstTotal - state.burstRemaining) + "/" + state.burstTotal;
        renderPanel();
      }
      if (kind === "ff" || kind === "burst") {
        count++;
        if (count >= 2 || state.mode !== "1ply") {
          count = 0;
          await nextFrame();
        } else {
          await sleep(0);
        }
      } else if (state.speedMs === 0) {
        await nextFrame();
      } else {
        await sleep(state.speedMs);
      }
    }
  }

  elStep.addEventListener("click", () => doStepOnce());
  elPlay.addEventListener("click", () => startRunner("play"));
  elFF.addEventListener("click", () => startRunner("ff"));
  elB10.addEventListener("click", () => startRunner("burst", 10));
  elB50.addEventListener("click", () => startRunner("burst", 50));
  elHint.addEventListener("click", () => doHint());
  elResetBal.addEventListener("click", () => {
    resetBalance();
    renderPanel();
    precomputeForManual();
  });
  elMode.addEventListener("change", () => {
    state.mode = elMode.value;
    state.statusText = "Search: " + elMode.options[elMode.selectedIndex].text;
    elMode.blur();
    renderPanel();
  });
  elHijack.addEventListener("change", () => {
    state.hijackMode = elHijack.value;
    resetBalance();
    state.statusText = "Spawn: " + elHijack.options[elHijack.selectedIndex].text;
    elHijack.blur();
    renderPanel();
    if (state.hijackMode !== "off") precomputeForManual();
  });
  elSpeed.addEventListener("input", () => {
    state.speedMs = parseInt(elSpeed.value, 10) || 0;
    renderPanel();
  });
  elContinue.addEventListener("change", () => {
    state.autoContinue = elContinue.checked;
  });
  elAutoRestart.addEventListener("change", () => {
    state.autoRestart = elAutoRestart.checked;
  });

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

  renderPanel();
  callWorker({ type: "INIT" })
    .then((resp) => {
      state.workerReady = true;
      state.modelInfo = resp.info;
      state.statusText = "Ready (1-ply avg " + Math.round(resp.info.best_eval_score).toLocaleString() + ")";
      renderPanel();
      if (state.hijackMode !== "off") precomputeForManual();
    })
    .catch((err) => {
      state.statusText = "Load error: " + err.message;
      renderPanel();
    });
})();
