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
  let precomputeSeq = 0;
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

  async function precomputeNextSpawns(board) {
    if (!workerReady || !worker) return;
    const seq = ++precomputeSeq;
    try {
      const resp = await callWorker({
        type: "PRECOMPUTE_SPAWNS",
        board: board,
        hijackMode: HIJACK_MODE,
        balanceState: {
          totalSpawns: balanceState.totalSpawns,
          countFours: balanceState.countFours,
        },
      });
      if (seq !== precomputeSeq) return;
      precomputedPlans.clear();
      const plans = resp.plans || {};
      const keys = Object.keys(plans);
      for (let i = 0; i < keys.length; i++) {
        precomputedPlans.set(keys[i], plans[keys[i]]);
      }
    } catch (_err) {}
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
      return fallbackBalancedSpawn(afterBoard);
    },
    onSpawned: (sp) => {
      balanceState.totalSpawns++;
      if (sp.value === 4) balanceState.countFours++;
    },
    onAfterMove: (info) => {
      if (!info.over) precomputeNextSpawns(info.board);
    },
    onRestart: () => {
      balanceState.totalSpawns = 0;
      balanceState.countFours = 0;
      precomputedPlans.clear();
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
