/* Clean default 2048 app: balanced 2/4 neural-network spawning with zero extra UI clutter. */
(function () {
  "use strict";

  const Logic = window.Game2048Logic;
  const HIJACK_MODE = "balanced_2_4";

  window.setupThemeToggle(document.getElementById("btn-theme"));

  const balanceState = { totalSpawns: 0, countFours: 0 };
  const precomputedPlans = new Map();
  let workerReady = false;
  let msgSeq = 0;
  let precomputeGen = 0;
  let precomputeInFlight = false;
  let precomputeTasks = [];
  let precomputeSnapshot = null;
  let urgentSpawnPending = false;
  const pending = new Map();

  let worker = null;
  try {
    worker = new Worker("./js/worker.js");
    worker.onmessage = (event) => {
      const msg = event.data || {};
      const cb = pending.get(msg.id);
      if (cb) {
        pending.delete(msg.id);
        if (msg.ok) cb.resolve(msg);
        else cb.reject(new Error(msg.error || "Worker error"));
      }
    };
  } catch (_err) {
    worker = null;
  }

  function callWorker(payload) {
    if (!worker) return Promise.reject(new Error("Worker unavailable"));
    return new Promise((resolve, reject) => {
      const id = ++msgSeq;
      pending.set(id, { resolve: resolve, reject: reject });
      worker.postMessage(Object.assign({ id: id }, payload));
    });
  }

  function fallbackBalancedSpawn(board) {
    const empty = [];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        if (board[r][c] === 0) empty.push([r, c]);
      }
    }
    if (!empty.length) return null;
    const balance = 0.1 * balanceState.totalSpawns - balanceState.countFours;
    const val = balance >= 0.9 ? 4 : balance <= -1.0 ? 2 : Math.random() < 0.9 ? 2 : 4;
    let bestCell = empty[0];
    let bestScore = -1e9;
    for (let i = 0; i < empty.length; i++) {
      const r = empty[i][0];
      const c = empty[i][1];
      let s = ((r === 0 || r === 3) && (c === 0 || c === 3) ? 3 : 0);
      if (r > 0 && board[r - 1][c] === val) s += 8;
      if (r < 3 && board[r + 1][c] === val) s += 8;
      if (c > 0 && board[r][c - 1] === val) s += 8;
      if (c < 3 && board[r][c + 1] === val) s += 8;
      if (s > bestScore) {
        bestScore = s;
        bestCell = [r, c];
      }
    }
    return { row: bestCell[0], col: bestCell[1], value: val, source: "fallback" };
  }

  function cancelPrecompute() {
    precomputeGen++;
    precomputeTasks = [];
    precomputeSnapshot = null;
    precomputedPlans.clear();
  }

  function pumpPrecompute() {
    if (
      precomputeInFlight ||
      urgentSpawnPending ||
      !workerReady ||
      !worker ||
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
      hijackMode: HIJACK_MODE,
      balanceState: snap,
    })
      .then((resp) => {
        if (gen !== precomputeGen) return;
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

  function precomputeNextSpawns(board, preferredAction) {
    if (!workerReady || !worker || game.isTerminated() || game.pendingMove) {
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
      const res = Logic.slideBoard(board, order[i]);
      if (!res.moved) continue;
      const key = Logic.boardKey(res.board);
      if (seen.has(key)) continue;
      seen.add(key);
      tasks.push({ key: key, afterBoard: res.board });
    }
    precomputeTasks = tasks;
    precomputeSnapshot = {
      totalSpawns: balanceState.totalSpawns,
      countFours: balanceState.countFours,
    };
    pumpPrecompute();
  }

  const game = new window.Game2048UI({
    storagePrefix: "game2048_clean_v1_",
    onResolveSpawn: (afterBoard) => {
      const key = Logic.boardKey(afterBoard);
      if (precomputedPlans.has(key)) {
        const plan = precomputedPlans.get(key);
        precomputedPlans.delete(key);
        return plan;
      }
      if (workerReady && worker) {
        cancelPrecompute();
        urgentSpawnPending = true;
        const balSnap = {
          totalSpawns: balanceState.totalSpawns,
          countFours: balanceState.countFours,
        };
        const boardCopy = Logic.cloneBoard(afterBoard);
        return callWorker({
          type: "CHOOSE_SPAWN",
          afterBoard: boardCopy,
          hijackMode: HIJACK_MODE,
          balanceState: balSnap,
        })
          .then((resp) => (resp && resp.spawnPlan ? resp.spawnPlan : fallbackBalancedSpawn(boardCopy)))
          .catch(() => fallbackBalancedSpawn(boardCopy))
          .finally(() => {
            urgentSpawnPending = false;
            pumpPrecompute();
          });
      }
      return fallbackBalancedSpawn(afterBoard);
    },
    onSpawned: (sp) => {
      balanceState.totalSpawns++;
      if (sp.value === 4) balanceState.countFours++;
    },
    onAfterMove: (info) => {
      if (!info.over) precomputeNextSpawns(info.board, info.action);
    },
    onRestart: () => {
      balanceState.totalSpawns = 0;
      balanceState.countFours = 0;
      cancelPrecompute();
      precomputeNextSpawns(game.board);
    },
  });

  if (worker) {
    callWorker({ type: "INIT" })
      .then(() => {
        workerReady = true;
        precomputeNextSpawns(game.board);
      })
      .catch(() => {
        workerReady = false;
      });
  }
})();
