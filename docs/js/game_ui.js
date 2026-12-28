/* Standalone 2048 game controller and DOM renderer matching https://2048.io/ rules. */
(function (root) {
  "use strict";

  const Logic = root.Game2048Logic;
  const KEY_TO_ACTION = {
    ArrowUp: 0,
    ArrowRight: 1,
    ArrowDown: 2,
    ArrowLeft: 3,
    w: 0,
    d: 1,
    s: 2,
    a: 3,
    k: 0,
    l: 1,
    j: 2,
    h: 3,
  };

  function setupThemeToggle(buttonEl) {
    const key = "game2048_demo_theme";
    const apply = (theme) => {
      document.documentElement.setAttribute("data-theme", theme);
      if (buttonEl) buttonEl.textContent = theme === "dark" ? "☀" : "☾";
    };
    let saved = null;
    try {
      saved = localStorage.getItem(key);
    } catch (_err) {}
    if (!saved) {
      saved =
        window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
          ? "dark"
          : "light";
    }
    apply(saved);
    if (buttonEl) {
      buttonEl.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
        const next = cur === "dark" ? "light" : "dark";
        try {
          localStorage.setItem(key, next);
        } catch (_err) {}
        apply(next);
      });
    }
  }

  function hasMovesAvailable(board) {
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const v = board[r][c];
        if (v === 0) return true;
        if (c < 3 && board[r][c + 1] === v) return true;
        if (r < 3 && board[r + 1][c] === v) return true;
      }
    }
    return false;
  }

  function randomFairSpawn(board) {
    const empty = [];
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        if (board[r][c] === 0) empty.push([r, c]);
      }
    }
    if (!empty.length) return null;
    const value = Math.random() < 0.9 ? 2 : 4;
    const pos = empty[Math.floor(Math.random() * empty.length)];
    return { row: pos[0], col: pos[1], value: value, source: "fair" };
  }

  function posTransform(row, col) {
    return (
      "translate(calc(" +
      col +
      " * (100% + var(--gap))), calc(" +
      row +
      " * (100% + var(--gap))))"
    );
  }

  function slideWithTrace(board, action) {
    const next = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ];
    const tiles = [];
    let gained = 0;
    let wonHit = false;
    let moved = false;
    let maxTile = 0;

    for (let lineIdx = 0; lineIdx < 4; lineIdx++) {
      const coords = [];
      for (let i = 0; i < 4; i++) {
        if (action === 3) coords.push([lineIdx, i]); // LEFT
        else if (action === 1) coords.push([lineIdx, 3 - i]); // RIGHT
        else if (action === 0) coords.push([i, lineIdx]); // UP
        else if (action === 2) coords.push([3 - i, lineIdx]); // DOWN
        else throw new Error("Invalid action: " + action);
      }

      const nz = [];
      for (let i = 0; i < 4; i++) {
        const r = coords[i][0];
        const c = coords[i][1];
        const v = board[r][c];
        if (v !== 0) nz.push({ value: v, r: r, c: c });
      }

      let dstIdx = 0;
      let i = 0;
      const n = nz.length;
      while (i < n) {
        const dst = coords[dstIdx++];
        const dr = dst[0];
        const dc = dst[1];
        if (i + 1 < n && nz[i].value === nz[i + 1].value) {
          const a = nz[i];
          const b = nz[i + 1];
          const val = a.value * 2;
          next[dr][dc] = val;
          gained += val;
          if (val === Logic.WIN_TILE) wonHit = true;
          if (val > maxTile) maxTile = val;
          moved = true;
          tiles.push({ value: val, row: dr, col: dc, mergedFrom: [a, b] });
          i += 2;
        } else {
          const a = nz[i];
          next[dr][dc] = a.value;
          if (a.value > maxTile) maxTile = a.value;
          if (a.r !== dr || a.c !== dc) moved = true;
          tiles.push({
            value: a.value,
            row: dr,
            col: dc,
            fromRow: a.r,
            fromCol: a.c,
            mergedFrom: null,
          });
          i += 1;
        }
      }
    }

    return {
      board: next,
      tiles: tiles,
      moved: moved,
      gained: gained,
      maxTile: maxTile,
      wonHit: wonHit,
    };
  }

  class Game2048UI {
    constructor(options) {
      const opts = options || {};
      this.storagePrefix = opts.storagePrefix || "game2048_clean_";
      this.onResolveSpawn = opts.onResolveSpawn || null;
      this.onAfterMove = opts.onAfterMove || null;
      this.onRestart = opts.onRestart || null;
      this.onSpawned = opts.onSpawned || null;
      this.onUserKey = opts.onUserKey || null;

      this.tileLayer = document.getElementById(opts.tileLayerId || "tile-layer");
      this.scoreEl = document.getElementById(opts.scoreId || "score");
      this.scoreBoxEl = document.getElementById(opts.scoreBoxId || "score-box");
      this.bestEl = document.getElementById(opts.bestId || "best-score");
      this.overlayEl = document.getElementById(opts.overlayId || "game-overlay");
      this.overlayTextEl = document.getElementById(opts.overlayTextId || "overlay-text");
      this.keepBtnEl = document.getElementById(opts.keepBtnId || "btn-keep-playing");
      this.retryBtnEl = document.getElementById(opts.retryBtnId || "btn-retry");
      this.restartBtnEl = document.getElementById(opts.restartBtnId || "btn-new-game");
      this.boardContainerEl = document.getElementById(opts.boardId || "board-container");

      this.board = this._emptyBoard();
      this.score = 0;
      this.bestScore = this._loadBestScore();
      this.maxTile = 0;
      this.won = false;
      this.keepPlaying = false;
      this.over = false;
      this.pendingMove = false;
      this.queuedUserAction = null;
      this._moveToken = 0;
      this._idleWaiters = [];

      if (!this._loadState()) {
        this._initFresh();
      }

      this._bindEvents();
      this.render({ gained: 0, spawned: null });
    }

    _emptyBoard() {
      return [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
      ];
    }

    _initFresh() {
      this.board = this._emptyBoard();
      this.score = 0;
      this.maxTile = 0;
      this.won = false;
      this.keepPlaying = false;
      this.over = false;
      for (let i = 0; i < 2; i++) {
        const sp = randomFairSpawn(this.board);
        if (sp) {
          this.board[sp.row][sp.col] = sp.value;
          if (sp.value > this.maxTile) this.maxTile = sp.value;
        }
      }
      this._saveState();
    }

    _loadBestScore() {
      try {
        return parseInt(localStorage.getItem(this.storagePrefix + "best"), 10) || 0;
      } catch (_err) {
        return 0;
      }
    }

    _saveBestScore() {
      try {
        localStorage.setItem(this.storagePrefix + "best", String(this.bestScore));
      } catch (_err) {}
    }

    _loadState() {
      try {
        const raw = localStorage.getItem(this.storagePrefix + "state");
        if (!raw) return false;
        const parsed = JSON.parse(raw);
        if (!parsed || !Array.isArray(parsed.board) || parsed.board.length !== 4) return false;
        this.board = parsed.board.map((r) => r.slice(0, 4).map((v) => Number(v) || 0));
        this.score = Number(parsed.score) || 0;
        this.won = Boolean(parsed.won);
        this.keepPlaying = Boolean(parsed.keepPlaying);
        this.over = Boolean(parsed.over);
        this.maxTile = 0;
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < 4; c++) {
            if (this.board[r][c] > this.maxTile) this.maxTile = this.board[r][c];
          }
        }
        return true;
      } catch (_err) {
        return false;
      }
    }

    _saveState() {
      try {
        if (this.over) {
          localStorage.removeItem(this.storagePrefix + "state");
        } else {
          localStorage.setItem(
            this.storagePrefix + "state",
            JSON.stringify({
              board: this.board,
              score: this.score,
              won: this.won,
              keepPlaying: this.keepPlaying,
              over: this.over,
            })
          );
        }
      } catch (_err) {}
    }

    _resolveIdle() {
      if (!this._idleWaiters.length) return;
      const waiters = this._idleWaiters;
      this._idleWaiters = [];
      for (let i = 0; i < waiters.length; i++) waiters[i]();
    }

    whenIdle() {
      if (!this.pendingMove) return Promise.resolve();
      return new Promise((resolve) => {
        this._idleWaiters.push(resolve);
      });
    }

    _validateSpawn(spawn) {
      if (
        !spawn ||
        spawn.row < 0 ||
        spawn.row > 3 ||
        spawn.col < 0 ||
        spawn.col > 3 ||
        this.board[spawn.row][spawn.col] !== 0 ||
        !(spawn.value > 0)
      ) {
        return randomFairSpawn(this.board);
      }
      return spawn;
    }

    _createTileEl(val, row, col, extraClass) {
      const tile = document.createElement("div");
      const classes = ["tile", "tile-" + val];
      if (val > 2048) classes.push("tile-super");
      if (extraClass) classes.push(extraClass);
      tile.className = classes.join(" ");
      tile.style.transform = posTransform(row, col);

      const inner = document.createElement("div");
      inner.className = "tile-inner";
      inner.textContent = String(val);
      tile.appendChild(inner);
      return tile;
    }

    _updateOverlay() {
      if (!this.overlayEl || !this.overlayTextEl) return;
      if (this.over) {
        this.overlayEl.className = "game-overlay visible";
        this.overlayTextEl.textContent = "Game Over";
        if (this.keepBtnEl) this.keepBtnEl.style.display = "none";
      } else if (this.won && !this.keepPlaying) {
        this.overlayEl.className = "game-overlay visible won";
        this.overlayTextEl.textContent = "You Win!";
        if (this.keepBtnEl) this.keepBtnEl.style.display = "";
      } else {
        this.overlayEl.className = "game-overlay";
      }
    }

    isTerminated() {
      return this.over || (this.won && !this.keepPlaying);
    }

    continuePlaying() {
      this.keepPlaying = true;
      this._saveState();
      this.render({ gained: 0, spawned: null });
    }

    restart(isUser) {
      this._moveToken++;
      this.pendingMove = false;
      this.queuedUserAction = null;
      this._resolveIdle();
      this._initFresh();
      this.render({ gained: 0, spawned: null });
      if (this.onRestart) this.onRestart(Boolean(isUser));
    }

    move(action, options) {
      const opts = options || {};
      if (this.isTerminated()) return { moved: false };
      if (this.pendingMove) {
        if (opts.fromUser) {
          this.queuedUserAction = action;
          return { moved: false, queued: true };
        }
        return { moved: false, pending: true };
      }
      const after = slideWithTrace(this.board, action);
      if (!after.moved) return { moved: false };

      this.board = after.board;
      this.score += after.gained;
      if (this.score > this.bestScore) {
        this.bestScore = this.score;
        this._saveBestScore();
      }
      if (after.maxTile > this.maxTile) this.maxTile = after.maxTile;
      const prevWon = this.won;
      if (after.wonHit) this.won = true;

      let spawnOrPromise = opts.explicitSpawn || null;
      if (!spawnOrPromise && this.onResolveSpawn) {
        spawnOrPromise = this.onResolveSpawn(this.board);
      }

      if (spawnOrPromise && typeof spawnOrPromise.then === "function") {
        this.pendingMove = true;
        const token = ++this._moveToken;
        const fromUser = Boolean(opts.fromUser);
        this.render({
          gained: after.gained,
          spawned: null,
          tiles: after.tiles,
          suppressOverlay: true,
        });

        Promise.resolve(spawnOrPromise)
          .catch(() => null)
          .then((resolved) => {
            if (token !== this._moveToken) return;
            const spawn = this._validateSpawn(resolved);
            if (spawn) {
              this.board[spawn.row][spawn.col] = spawn.value;
              if (spawn.value > this.maxTile) this.maxTile = spawn.value;
              if (this.onSpawned) this.onSpawned(spawn);
            }
            if (!hasMovesAvailable(this.board)) {
              this.over = true;
            }
            this._saveState();
            if (spawn && this.tileLayer) {
              this.tileLayer.appendChild(
                this._createTileEl(spawn.value, spawn.row, spawn.col, "tile-new-async")
              );
            }
            this._updateOverlay();
            this.pendingMove = false;
            this._resolveIdle();
            if (this.onAfterMove) {
              this.onAfterMove({
                action: action,
                board: this.board,
                score: this.score,
                gained: after.gained,
                won: this.won,
                justWon: this.won && !prevWon,
                over: this.over,
                spawn: spawn,
                fromUser: fromUser,
              });
            }
            if (this.queuedUserAction !== null && !this.isTerminated()) {
              const nextAct = this.queuedUserAction;
              this.queuedUserAction = null;
              this.move(nextAct, { fromUser: true });
            }
          });

        return {
          moved: true,
          pending: true,
          gained: after.gained,
          won: this.won,
          justWon: this.won && !prevWon,
          over: false,
          spawn: null,
        };
      }

      const spawn = this._validateSpawn(spawnOrPromise);

      if (spawn) {
        this.board[spawn.row][spawn.col] = spawn.value;
        if (spawn.value > this.maxTile) this.maxTile = spawn.value;
        if (this.onSpawned) this.onSpawned(spawn);
      }

      if (!hasMovesAvailable(this.board)) {
        this.over = true;
      }

      this._saveState();
      this.render({ gained: after.gained, spawned: spawn, tiles: after.tiles });
      if (this.onAfterMove) {
        this.onAfterMove({
          action: action,
          board: this.board,
          score: this.score,
          gained: after.gained,
          won: this.won,
          justWon: this.won && !prevWon,
          over: this.over,
          spawn: spawn,
          fromUser: Boolean(opts.fromUser),
        });
      }
      return {
        moved: true,
        gained: after.gained,
        won: this.won,
        justWon: this.won && !prevWon,
        over: this.over,
        spawn: spawn,
      };
    }

    render(meta) {
      const info = meta || {};
      this.scoreEl.textContent = String(this.score);
      this.bestEl.textContent = String(this.bestScore);

      if (info.gained > 0 && this.scoreBoxEl) {
        const old = this.scoreBoxEl.querySelector(".score-addition");
        if (old) old.remove();
        const add = document.createElement("div");
        add.className = "score-addition";
        add.textContent = "+" + info.gained;
        this.scoreBoxEl.appendChild(add);
      }

      // Render tiles with slide/merge/appear animations matching 2048.io
      const frag = document.createDocumentFragment();
      const sp = info.spawned;
      const toSlide = [];

      if (info.tiles) {
        for (let i = 0; i < info.tiles.length; i++) {
          const t = info.tiles[i];
          if (t.mergedFrom) {
            for (let m = 0; m < t.mergedFrom.length; m++) {
              const src = t.mergedFrom[m];
              const srcEl = this._createTileEl(src.value, src.r, src.c, null);
              frag.appendChild(srcEl);
              if (src.r !== t.row || src.c !== t.col) {
                toSlide.push({ el: srcEl, row: t.row, col: t.col });
              }
            }
            frag.appendChild(this._createTileEl(t.value, t.row, t.col, "tile-merged"));
          } else {
            const el = this._createTileEl(t.value, t.fromRow, t.fromCol, null);
            frag.appendChild(el);
            if (t.fromRow !== t.row || t.fromCol !== t.col) {
              toSlide.push({ el: el, row: t.row, col: t.col });
            }
          }
        }
        if (sp) {
          frag.appendChild(this._createTileEl(sp.value, sp.row, sp.col, "tile-new"));
        }
      } else {
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < 4; c++) {
            const v = this.board[r][c];
            if (!v) continue;
            frag.appendChild(
              this._createTileEl(v, r, c, sp && sp.row === r && sp.col === c ? "tile-new" : null)
            );
          }
        }
      }

      this.tileLayer.innerHTML = "";
      this.tileLayer.appendChild(frag);

      if (toSlide.length > 0) {
        // Force reflow so browser commits starting transforms before transitioning
        void this.tileLayer.offsetWidth;
        for (let i = 0; i < toSlide.length; i++) {
          const item = toSlide[i];
          item.el.style.transform = posTransform(item.row, item.col);
        }
      }

      if (!info.suppressOverlay) {
        this._updateOverlay();
      }
    }

    _bindEvents() {
      if (this.restartBtnEl) {
        this.restartBtnEl.addEventListener("click", () => this.restart(true));
      }
      if (this.retryBtnEl) {
        this.retryBtnEl.addEventListener("click", () => this.restart(true));
      }
      if (this.keepBtnEl) {
        this.keepBtnEl.addEventListener("click", () => this.continuePlaying());
      }

      document.addEventListener("keydown", (e) => {
        if (e.altKey || e.ctrlKey || e.metaKey) return;
        const tag = (e.target && e.target.tagName ? e.target.tagName : "").toLowerCase();
        if (tag === "input" || tag === "textarea" || tag === "select") return;
        const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
        if (k === "r") {
          e.preventDefault();
          this.restart(true);
          return;
        }
        const act = KEY_TO_ACTION[k];
        if (act !== undefined) {
          e.preventDefault();
          if (this.onUserKey) this.onUserKey(act);
          this.move(act, { fromUser: true });
        }
      });

      if (this.boardContainerEl) {
        let sx = 0;
        let sy = 0;
        this.boardContainerEl.addEventListener(
          "touchstart",
          (e) => {
            if (e.touches.length !== 1) return;
            sx = e.touches[0].clientX;
            sy = e.touches[0].clientY;
          },
          { passive: true }
        );
        this.boardContainerEl.addEventListener(
          "touchend",
          (e) => {
            if (e.changedTouches.length !== 1) return;
            const dx = e.changedTouches[0].clientX - sx;
            const dy = e.changedTouches[0].clientY - sy;
            const ax = Math.abs(dx);
            const ay = Math.abs(dy);
            if (Math.max(ax, ay) < 18) return;
            const act = ax > ay ? (dx > 0 ? 1 : 3) : dy > 0 ? 2 : 0;
            if (this.onUserKey) this.onUserKey(act);
            this.move(act, { fromUser: true });
          },
          { passive: true }
        );
      }
    }
  }

  Game2048UI.slideWithTrace = slideWithTrace;
  root.Game2048UI = Game2048UI;
  root.setupThemeToggle = setupThemeToggle;
})(typeof globalThis !== "undefined" ? globalThis : this);
