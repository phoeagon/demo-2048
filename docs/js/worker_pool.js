/* Multi-worker neural network pool with shared value cache for fast parallel spawn search. */
(function (root) {
  "use strict";

  const Logic = root.Game2048Logic;
  const Inference = root.Board2048Inference;
  const MAX_CACHE_ENTRIES = 4096;

  class Board2048WorkerPool {
    constructor(options) {
      const opts = options || {};
      this.workerUrl = opts.workerUrl || "./js/worker.js";
      this.metaUrl = opts.metaUrl || "./model/model_meta.json";
      this.weightsUrl = opts.weightsUrl || "./model/weights.fp16.bin";
      const maxWorkers = typeof opts.maxWorkers === "number" ? opts.maxWorkers : 6;
      const hc =
        typeof navigator !== "undefined" && typeof navigator.hardwareConcurrency === "number"
          ? navigator.hardwareConcurrency
          : 4;
      this.poolSize = Math.min(maxWorkers, Math.max(2, hc));

      this.workers = [];
      this.pending = [];
      this.msgSeq = 0;
      this.meta = null;
      this.info = null;
      this.ready = false;
      this.valueCache = new Map();
      this._initPromise = null;
    }

    _spawnWorker(index) {
      const w = new Worker(this.workerUrl);
      const pendingMap = new Map();
      w.onmessage = (event) => {
        const msg = event.data || {};
        const cb = pendingMap.get(msg.id);
        if (cb) {
          pendingMap.delete(msg.id);
          if (msg.ok) cb.resolve(msg);
          else cb.reject(new Error(msg.error || "Worker error"));
        }
      };
      w.onerror = (err) => {
        const e = new Error((err && err.message) || "Worker crashed");
        pendingMap.forEach((cb) => cb.reject(e));
        pendingMap.clear();
      };
      this.workers[index] = w;
      this.pending[index] = pendingMap;
      return w;
    }

    _callWorker(index, payload, transferList) {
      return new Promise((resolve, reject) => {
        const id = ++this.msgSeq;
        this.pending[index].set(id, { resolve: resolve, reject: reject });
        const msg = Object.assign({ id: id }, payload);
        if (transferList && transferList.length > 0) {
          this.workers[index].postMessage(msg, transferList);
        } else {
          this.workers[index].postMessage(msg);
        }
      });
    }

    _trimCacheIfNeeded() {
      if (this.valueCache.size <= MAX_CACHE_ENTRIES) return;
      const targetDrop = this.valueCache.size - (MAX_CACHE_ENTRIES >> 1);
      let dropped = 0;
      const iter = this.valueCache.keys();
      while (dropped < targetDrop) {
        const step = iter.next();
        if (step.done) break;
        this.valueCache.delete(step.value);
        dropped++;
      }
    }

    init() {
      if (this._initPromise) return this._initPromise;
      this._initPromise = (async () => {
        const [metaRes, weightsRes] = await Promise.all([
          fetch(this.metaUrl),
          fetch(this.weightsUrl),
        ]);
        if (!metaRes.ok) throw new Error("Failed to load model_meta.json: " + metaRes.status);
        if (!weightsRes.ok) {
          throw new Error("Failed to load weights.fp16.bin: " + weightsRes.status);
        }
        const [meta, weightsBuf] = await Promise.all([metaRes.json(), weightsRes.arrayBuffer()]);

        const initPromises = [];
        for (let i = 0; i < this.poolSize; i++) {
          this._spawnWorker(i);
          initPromises.push(
            this._callWorker(i, {
              type: "INIT_DATA",
              meta: meta,
              weightsBuf: weightsBuf,
            })
          );
        }
        const responses = await Promise.all(initPromises);
        this.meta = meta;
        this.info = responses[0].info;
        this.ready = true;
        return this.info;
      })().catch((err) => {
        this._initPromise = null;
        throw err;
      });
      return this._initPromise;
    }

    async evalBoards(keys, expsFlat) {
      if (!this.ready) await this.init();
      const uncachedKeys = [];
      const uncachedOffsets = [];
      const seen = new Set();
      for (let i = 0; i < keys.length; i++) {
        const key = keys[i];
        if (this.valueCache.has(key) || seen.has(key)) continue;
        seen.add(key);
        uncachedKeys.push(key);
        uncachedOffsets.push(i * 16);
      }
      const total = uncachedKeys.length;
      if (total === 0) return;

      const workerCount = Math.min(total, this.workers.length);
      const baseChunk = Math.floor(total / workerCount);
      const remainder = total % workerCount;

      const jobs = [];
      let cursor = 0;
      for (let wi = 0; wi < workerCount; wi++) {
        const len = baseChunk + (wi < remainder ? 1 : 0);
        const start = cursor;
        const chunkU8 = new Uint8Array(len * 16);
        for (let j = 0; j < len; j++) {
          const srcOff = uncachedOffsets[start + j];
          chunkU8.set(expsFlat.subarray(srcOff, srcOff + 16), j * 16);
        }
        cursor += len;
        jobs.push(
          this._callWorker(
            wi,
            { type: "EVAL_BATCH", count: len, expsFlat: chunkU8 },
            [chunkU8.buffer]
          ).then((resp) => {
            const vals =
              resp.values instanceof Float32Array ? resp.values : new Float32Array(resp.values);
            for (let j = 0; j < len; j++) {
              this.valueCache.set(uncachedKeys[start + j], vals[j]);
            }
          })
        );
      }
      await Promise.all(jobs);
      this._trimCacheIfNeeded();
    }

    async chooseSpawn(afterBoard, options) {
      if (!this.ready) await this.init();
      const opts = options || {};
      const mode = opts.mode || "balanced_2_4";
      const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
      const collected = Inference.collectSpawnAfterstates(afterBoard, mode);
      if (collected.count > 0) {
        await this.evalBoards(collected.keys, collected.expsFlat);
      }
      return Inference.selectSpawnFromCache(
        afterBoard,
        (b) => this.valueCache.get(Logic.boardKey(b)),
        {
          mode: mode,
          gamma: this.meta.gamma,
          rewardScale: this.meta.reward_scale,
          balanceState: opts.balanceState,
          uniqueEvals: collected.count,
          t0: t0,
        }
      );
    }

    async predict(board, mode) {
      if (!this.ready) await this.init();
      const resp = await this._callWorker(0, {
        type: "PREDICT",
        board: board,
        mode: mode || "1ply",
        hijackMode: "off",
      });
      return resp.result;
    }

    terminate() {
      for (let i = 0; i < this.workers.length; i++) {
        if (this.workers[i]) this.workers[i].terminate();
      }
      this.workers = [];
      this.pending = [];
      this.ready = false;
    }
  }

  root.Board2048WorkerPool = Board2048WorkerPool;
})(typeof globalThis !== "undefined" ? globalThis : this);
