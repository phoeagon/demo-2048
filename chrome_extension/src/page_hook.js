/* MAIN-world hook injected at document_start to hijack new tile spawns in 2048.io. */
(function () {
  "use strict";

  if (window.__GAME2048_PAGE_HOOK_INSTALLED__) return;
  window.__GAME2048_PAGE_HOOK_INSTALLED__ = true;

  let hooked = false;
  let hijackMode = "off"; // "off" | "balanced_2_4" | "balanced_scaled" | "balanced_devil" | "best_2_4" | "best_any"
  let pendingOneShot = null; // { boardKey, row, col, value, source, probs, allowedValues }
  const precomputedPlans = new Map(); // boardKey -> { row, col, value, source, probs, allowedValues }
  const balanceState = { totalSpawns: 0, countFours: 0, counts: {}, credits: {} };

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

  function superscaleSpawnDistribution(board) {
    let c2 = 0;
    const highCounts = {};
    let highTotal = 0;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const v = board[r][c];
        if (v === 512) {
          c2++;
        } else if (v >= 1024) {
          const n = Math.floor(v / 256);
          if (n >= 4 && n * 256 === v) {
            highCounts[n] = (highCounts[n] || 0) + 1;
            highTotal++;
          }
        }
      }
    }
    if (highTotal === 0) {
      return { values: [2, 4], probs: { 2: 0.9, 4: 0.1 } };
    }
    const rawP2 = c2 / (c2 + highTotal);
    const p2 = Math.max(0.5, rawP2);
    const rem = 1 - p2;
    const highVals = Object.keys(highCounts)
      .map((k) => Number(k))
      .sort((a, b) => a - b);
    const values = [2].concat(highVals);
    const probs = { 2: p2 };
    for (let i = 0; i < highVals.length; i++) {
      const n = highVals[i];
      probs[n] = rem * (highCounts[n] / highTotal);
    }
    return { values: values, probs: probs };
  }

  function boardKey(board) {
    let s = "";
    for (let r = 0; r < 4; r++) {
      s += board[r][0] + "," + board[r][1] + "," + board[r][2] + "," + board[r][3] + ";";
    }
    return s;
  }

  function extractBoard(grid) {
    const size = grid.size || 4;
    const board = [];
    let occupied = 0;
    for (let r = 0; r < size; r++) {
      const row = [];
      for (let c = 0; c < size; c++) {
        const col = grid.cells[c];
        const tile = col ? col[r] : null;
        const val = tile && typeof tile.value === "number" ? tile.value : 0;
        if (val > 0) occupied++;
        row.push(val);
      }
      board.push(row);
    }
    return { board: board, occupied: occupied };
  }

  function hasAdjacentMatch(board, r, c, value) {
    if (r > 0 && board[r - 1][c] === value) return true;
    if (r < 3 && board[r + 1][c] === value) return true;
    if (c > 0 && board[r][c - 1] === value) return true;
    if (c < 3 && board[r][c + 1] === value) return true;
    return false;
  }

  function fallbackHeuristicSpawn(board, mode) {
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

    if (mode === "best_any") {
      // Look for an empty cell adjacent to the largest tile to merge immediately
      let best = null;
      for (let i = 0; i < empty.length; i++) {
        const r = empty[i][0];
        const c = empty[i][1];
        const neighbors = [];
        if (r > 0 && board[r - 1][c] > 0) neighbors.push(board[r - 1][c]);
        if (r < 3 && board[r + 1][c] > 0) neighbors.push(board[r + 1][c]);
        if (c > 0 && board[r][c - 1] > 0) neighbors.push(board[r][c - 1]);
        if (c < 3 && board[r][c + 1] > 0) neighbors.push(board[r][c + 1]);
        for (let j = 0; j < neighbors.length; j++) {
          const v = neighbors[j];
          if (!best || v > best.value) best = { row: r, col: c, value: v, source: "fallback" };
        }
      }
      if (best) return best;
      return { row: empty[0][0], col: empty[0][1], value: Math.max(4, Math.min(maxTile, 2048)), source: "fallback" };
    }

    // Mode 1 (balanced_2_4) / Balanced Scaled / Balanced Superscale / Mode 2 (best_2_4) quick heuristic
    if (mode === "balanced_scaled" || mode === "balanced_superscale") {
      const dist =
        mode === "balanced_superscale"
          ? superscaleSpawnDistribution(board)
          : scaledSpawnDistribution(maxTile);
      let chosenVal = 2;
      for (let i = 1; i < dist.values.length; i++) {
        const val = dist.values[i];
        if ((Number(balanceState.credits[val]) || 0) >= 0.9) {
          chosenVal = val;
          break;
        }
      }
      let bestCell = empty[0];
      let bestScore = -1e9;
      for (let i = 0; i < empty.length; i++) {
        const r = empty[i][0];
        const c = empty[i][1];
        const isCorner = (r === 0 || r === 3) && (c === 0 || c === 3);
        const s = (isCorner ? 3 : 0) + (hasAdjacentMatch(board, r, c, chosenVal) ? 10 : 0);
        if (s > bestScore) {
          bestScore = s;
          bestCell = [r, c];
        }
      }
      return {
        row: bestCell[0],
        col: bestCell[1],
        value: chosenVal,
        source: "fallback",
        probs: dist.probs,
        allowedValues: dist.values,
      };
    }

    if (mode === "balanced_devil") {
      const balance = 0.1 * balanceState.totalSpawns - balanceState.countFours;
      const val = balance >= 0.9 ? 4 : 2;
      let worstCell = empty[0];
      let worstScore = 1e9;
      for (let i = 0; i < empty.length; i++) {
        const r = empty[i][0];
        const c = empty[i][1];
        const isCorner = (r === 0 || r === 3) && (c === 0 || c === 3);
        let neighborMax = 0;
        if (r > 0 && board[r - 1][c] > neighborMax) neighborMax = board[r - 1][c];
        if (r < 3 && board[r + 1][c] > neighborMax) neighborMax = board[r + 1][c];
        if (c > 0 && board[r][c - 1] > neighborMax) neighborMax = board[r][c - 1];
        if (c < 3 && board[r][c + 1] > neighborMax) neighborMax = board[r][c + 1];
        // Smaller score = worse for player (avoid merges, trap near high tiles / away from corners)
        const s =
          (hasAdjacentMatch(board, r, c, val) ? 10 : 0) +
          (isCorner ? 3 : 0) -
          (neighborMax > 0 ? Math.log2(neighborMax) * 0.5 : 0);
        if (s < worstScore) {
          worstScore = s;
          worstCell = [r, c];
        }
      }
      return { row: worstCell[0], col: worstCell[1], value: val, source: "fallback" };
    }

    let wantFour = false;
    if (mode === "balanced_2_4") {
      const balance = 0.1 * balanceState.totalSpawns - balanceState.countFours;
      wantFour = balance >= 0.9;
    }
    let bestCell = empty[0];
    let bestScore = -1e9;
    let bestVal = wantFour ? 4 : 2;
    const vals = mode === "best_2_4" ? [2, 4] : wantFour ? [4, 2] : [2, 4];

    for (let i = 0; i < empty.length; i++) {
      const r = empty[i][0];
      const c = empty[i][1];
      const isCorner = (r === 0 || r === 3) && (c === 0 || c === 3);
      for (let vi = 0; vi < vals.length; vi++) {
        const v = vals[vi];
        let s = (isCorner ? 3 : 0) + (hasAdjacentMatch(board, r, c, v) ? 10 : 0);
        if (mode === "balanced_2_4" && v !== (wantFour ? 4 : 2)) s -= 12;
        if (s > bestScore) {
          bestScore = s;
          bestCell = [r, c];
          bestVal = v;
        }
      }
    }
    return { row: bestCell[0], col: bestCell[1], value: bestVal, source: "fallback" };
  }

  function emit(name, detail) {
    try {
      window.dispatchEvent(new CustomEvent(name, { detail: detail }));
    } catch (_err) {
      // Ignore event errors in non-DOM test environments
    }
  }

  function patchEnginePrototype(proto) {
    if (hooked || typeof proto.addRandomTile !== "function") return;
    hooked = true;
    const origAddRandomTile = proto.addRandomTile;

    proto.addRandomTile = function () {
      if (hijackMode === "off" || !this.grid || !this.grid.cellsAvailable()) {
        return origAddRandomTile.call(this);
      }

      const extracted = extractBoard(this.grid);
      // Leave initial 2 start tiles completely normal
      if (extracted.occupied < 2) {
        return origAddRandomTile.call(this);
      }

      const key = boardKey(extracted.board);
      let plan = null;
      if (pendingOneShot && pendingOneShot.boardKey === key) {
        plan = pendingOneShot;
        pendingOneShot = null;
      } else if (precomputedPlans.has(key)) {
        plan = precomputedPlans.get(key);
        precomputedPlans.delete(key);
      } else {
        plan = fallbackHeuristicSpawn(extracted.board, hijackMode);
      }

      if (
        !plan ||
        plan.row < 0 ||
        plan.row > 3 ||
        plan.col < 0 ||
        plan.col > 3 ||
        extracted.board[plan.row][plan.col] !== 0 ||
        !(plan.value > 0)
      ) {
        return origAddRandomTile.call(this);
      }

      const avail = this.grid.availableCells();
      let targetIdx = -1;
      for (let i = 0; i < avail.length; i++) {
        if (avail[i].x === plan.col && avail[i].y === plan.row) {
          targetIdx = i;
          break;
        }
      }
      if (targetIdx < 0) {
        return origAddRandomTile.call(this);
      }

      // Rigged 2-draw RNG: draw 1 -> value (<0.9 => 2), draw 2 -> exact cell index
      const origRng = this.rng;
      let drawCount = 0;
      this.rng = {
        next: function () {
          drawCount++;
          if (drawCount === 1) return 0.5;
          return (targetIdx + 0.5) / avail.length;
        },
      };

      try {
        origAddRandomTile.call(this);
      } finally {
        this.rng = origRng;
      }

      const colArr = this.grid.cells[plan.col];
      const inserted = colArr ? colArr[plan.row] : null;
      if (inserted) {
        inserted.value = plan.value;
        if (plan.value > this.maxTile) {
          this.maxTile = plan.value;
        }
      }

      let maxTileBefore = 0;
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 4; c++) {
          if (extracted.board[r][c] > maxTileBefore) maxTileBefore = extracted.board[r][c];
        }
      }

      balanceState.totalSpawns++;
      balanceState.counts[plan.value] = (balanceState.counts[plan.value] || 0) + 1;
      if (plan.value === 4) {
        balanceState.countFours++;
      }
      if (hijackMode === "balanced_scaled" || hijackMode === "balanced_superscale") {
        const dist =
          plan.probs && Array.isArray(plan.allowedValues)
            ? { values: plan.allowedValues, probs: plan.probs }
            : hijackMode === "balanced_superscale"
            ? superscaleSpawnDistribution(extracted.board)
            : scaledSpawnDistribution(maxTileBefore);
        for (let i = 0; i < dist.values.length; i++) {
          const v = dist.values[i];
          if (v >= 4) {
            balanceState.credits[v] = (Number(balanceState.credits[v]) || 0) + dist.probs[v];
          }
        }
        if (plan.value >= 4) {
          balanceState.credits[plan.value] = (Number(balanceState.credits[plan.value]) || 0) - 1;
        }
      }

      emit("__game2048_tile_spawned", {
        row: plan.row,
        col: plan.col,
        value: plan.value,
        source: plan.source || "nn",
        boardKey: key,
        totalSpawns: balanceState.totalSpawns,
        countFours: balanceState.countFours,
        counts: Object.assign({}, balanceState.counts),
        credits: Object.assign({}, balanceState.credits),
      });
    };

    emit("__game2048_hook_ready", { hooked: true });
  }

  /* Temporary Object.prototype sentinel to capture 2048.io's GameEngine prototype (`an`). */
  const origDefineProperty = Object.defineProperty;
  let sentinelActive = true;

  function cleanupSentinel() {
    if (!sentinelActive) return;
    sentinelActive = false;
    try {
      delete Object.prototype.startTiles;
    } catch (_err) {
      // Ignore cleanup failures
    }
    try {
      Object.defineProperty = origDefineProperty;
    } catch (_err) {
      // Ignore restore failures
    }
  }

  try {
    origDefineProperty(Object.prototype, "startTiles", {
      configurable: true,
      enumerable: false,
      writable: true,
      value: undefined,
    });

    Object.defineProperty = function (target, prop, descriptor) {
      const res = origDefineProperty(target, prop, descriptor);
      if (sentinelActive && prop === "startTiles" && target && typeof target === "object") {
        const proto = Object.getPrototypeOf(target);
        if (proto && proto !== Object.prototype && typeof proto.addRandomTile === "function") {
          cleanupSentinel();
          patchEnginePrototype(proto);
        }
      }
      return res;
    };
  } catch (_err) {
    cleanupSentinel();
  }

  /* Listen for control events from isolated-world content.js. */
  window.addEventListener("__game2048_hijack_config", function (e) {
    const d = (e && e.detail) || {};
    if (typeof d.mode === "string") hijackMode = d.mode;
    if (d.resetBalance) {
      balanceState.totalSpawns = 0;
      balanceState.countFours = 0;
      balanceState.counts = {};
      balanceState.credits = {};
      pendingOneShot = null;
      precomputedPlans.clear();
    }
    if (hijackMode === "off") {
      pendingOneShot = null;
      precomputedPlans.clear();
    }
  });

  window.addEventListener("__game2048_set_spawn_plan", function (e) {
    const d = e && e.detail;
    if (!d || typeof d.boardKey !== "string") return;
    pendingOneShot = {
      boardKey: d.boardKey,
      row: d.row,
      col: d.col,
      value: d.value,
      source: d.source || "nn",
      probs: d.probs || null,
      allowedValues: d.allowedValues || null,
    };
  });

  window.addEventListener("__game2048_set_precomputed", function (e) {
    const d = e && e.detail;
    if (!d || !d.plans || typeof d.plans !== "object") return;
    if (!d.merge) precomputedPlans.clear();
    const keys = Object.keys(d.plans);
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      const p = d.plans[k];
      if (p) precomputedPlans.set(k, p);
    }
  });

  window.addEventListener("__game2048_hook_ping", function () {
    if (hooked) emit("__game2048_hook_ready", { hooked: true });
  });
})();
