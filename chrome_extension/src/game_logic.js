/* Core 2048.io game rules and D4 symmetry helpers (MV3 Service Worker + jsc compatible). */
(function (root) {
  "use strict";

  const BOARD_SIZE = 4;
  const WIN_TILE = 2048;
  const SPAWN_TWO_PROB = 0.9;
  const SPAWN_FOUR_PROB = 0.1;

  const ACTIONS = { UP: 0, RIGHT: 1, DOWN: 2, LEFT: 3 };
  const ACTION_NAMES = ["Up", "Right", "Down", "Left"];
  const ACTION_ARROWS = ["↑", "→", "↓", "←"];
  const ACTION_KEYS = ["ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft"];

  function tileToExp(val) {
    if (val <= 0) return 0;
    return Math.round(Math.log2(val));
  }

  function boardToExps(board) {
    const out = new Uint8Array(16);
    for (let r = 0; r < 4; r++) {
      const row = board[r];
      const base = r * 4;
      for (let c = 0; c < 4; c++) {
        out[base + c] = tileToExp(row[c]);
      }
    }
    return out;
  }

  function collapseLineLeft(a, b, c, d) {
    const nz = [];
    if (a !== 0) nz.push(a);
    if (b !== 0) nz.push(b);
    if (c !== 0) nz.push(c);
    if (d !== 0) nz.push(d);

    const out = [0, 0, 0, 0];
    let outIdx = 0;
    let gained = 0;
    let wonHit = false;
    let i = 0;
    const n = nz.length;
    while (i < n) {
      if (i + 1 < n && nz[i] === nz[i + 1]) {
        const val = nz[i] * 2;
        out[outIdx++] = val;
        gained += val;
        if (val === WIN_TILE) wonHit = true;
        i += 2;
      } else {
        out[outIdx++] = nz[i];
        i += 1;
      }
    }
    return { line: out, gained: gained, wonHit: wonHit };
  }

  function slideBoard(board, action) {
    const next = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ];
    let gained = 0;
    let wonHit = false;
    let moved = false;
    let maxTile = 0;

    if (action === 3) {
      // LEFT
      for (let r = 0; r < 4; r++) {
        const row = board[r];
        const res = collapseLineLeft(row[0], row[1], row[2], row[3]);
        gained += res.gained;
        if (res.wonHit) wonHit = true;
        for (let c = 0; c < 4; c++) {
          const v = res.line[c];
          next[r][c] = v;
          if (v !== row[c]) moved = true;
          if (v > maxTile) maxTile = v;
        }
      }
    } else if (action === 1) {
      // RIGHT
      for (let r = 0; r < 4; r++) {
        const row = board[r];
        const res = collapseLineLeft(row[3], row[2], row[1], row[0]);
        gained += res.gained;
        if (res.wonHit) wonHit = true;
        for (let c = 0; c < 4; c++) {
          const v = res.line[3 - c];
          next[r][c] = v;
          if (v !== row[c]) moved = true;
          if (v > maxTile) maxTile = v;
        }
      }
    } else if (action === 0) {
      // UP
      for (let c = 0; c < 4; c++) {
        const res = collapseLineLeft(board[0][c], board[1][c], board[2][c], board[3][c]);
        gained += res.gained;
        if (res.wonHit) wonHit = true;
        for (let r = 0; r < 4; r++) {
          const v = res.line[r];
          next[r][c] = v;
          if (v !== board[r][c]) moved = true;
          if (v > maxTile) maxTile = v;
        }
      }
    } else if (action === 2) {
      // DOWN
      for (let c = 0; c < 4; c++) {
        const res = collapseLineLeft(board[3][c], board[2][c], board[1][c], board[0][c]);
        gained += res.gained;
        if (res.wonHit) wonHit = true;
        for (let r = 0; r < 4; r++) {
          const v = res.line[3 - r];
          next[r][c] = v;
          if (v !== board[r][c]) moved = true;
          if (v > maxTile) maxTile = v;
        }
      }
    } else {
      throw new Error("Invalid action: " + action);
    }

    return {
      board: next,
      moved: moved,
      gained: gained,
      maxTile: maxTile,
      wonHit: wonHit,
    };
  }

  function legalActions(board) {
    const acts = [];
    for (let a = 0; a < 4; a++) {
      if (slideBoard(board, a).moved) acts.push(a);
    }
    return acts;
  }

  function boardKey(board) {
    let s = "";
    for (let r = 0; r < 4; r++) {
      const row = board[r];
      s += row[0] + "," + row[1] + "," + row[2] + "," + row[3] + ";";
    }
    return s;
  }

  function cloneBoard(board) {
    return [
      [board[0][0], board[0][1], board[0][2], board[0][3]],
      [board[1][0], board[1][1], board[1][2], board[1][3]],
      [board[2][0], board[2][1], board[2][2], board[2][3]],
      [board[3][0], board[3][1], board[3][2], board[3][3]],
    ];
  }

  function possibleSpawns(board) {
    const empty = [];
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        if (board[r][c] === 0) empty.push([r, c]);
      }
    }
    const k = empty.length;
    if (k === 0) return [];
    const p2 = SPAWN_TWO_PROB / k;
    const p4 = SPAWN_FOUR_PROB / k;
    const out = [];
    for (let i = 0; i < k; i++) {
      const r = empty[i][0];
      const c = empty[i][1];
      const b2 = cloneBoard(board);
      b2[r][c] = 2;
      out.push({ board: b2, prob: p2 });
      const b4 = cloneBoard(board);
      b4[r][c] = 4;
      out.push({ board: b4, prob: p4 });
    }
    return out;
  }

  /* Match game2048/nn/symmetry.py D4 transform IDs 0..7 on flat Uint8Array(16). */
  function transformExpsD4(exps, symId) {
    const out = new Uint8Array(16);
    if (symId === 0) {
      out.set(exps);
      return out;
    }
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        let sr = r;
        let sc = c;
        if (symId === 1) {
          sr = 3 - c;
          sc = r;
        } else if (symId === 2) {
          sr = 3 - r;
          sc = 3 - c;
        } else if (symId === 3) {
          sr = c;
          sc = 3 - r;
        } else if (symId === 4) {
          sr = r;
          sc = 3 - c;
        } else if (symId === 5) {
          sr = c;
          sc = r;
        } else if (symId === 6) {
          sr = 3 - r;
          sc = c;
        } else if (symId === 7) {
          sr = 3 - c;
          sc = 3 - r;
        } else {
          throw new Error("Invalid symId: " + symId);
        }
        out[r * 4 + c] = exps[sr * 4 + sc];
      }
    }
    return out;
  }

  root.Game2048Logic = {
    BOARD_SIZE: BOARD_SIZE,
    WIN_TILE: WIN_TILE,
    SPAWN_TWO_PROB: SPAWN_TWO_PROB,
    SPAWN_FOUR_PROB: SPAWN_FOUR_PROB,
    ACTIONS: ACTIONS,
    ACTION_NAMES: ACTION_NAMES,
    ACTION_ARROWS: ACTION_ARROWS,
    ACTION_KEYS: ACTION_KEYS,
    tileToExp: tileToExp,
    boardToExps: boardToExps,
    collapseLineLeft: collapseLineLeft,
    slideBoard: slideBoard,
    legalActions: legalActions,
    boardKey: boardKey,
    cloneBoard: cloneBoard,
    possibleSpawns: possibleSpawns,
    transformExpsD4: transformExpsD4,
  };
})(typeof globalThis !== "undefined" ? globalThis : this);
