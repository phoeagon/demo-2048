/* Web Worker hosting the local float16 Board2048Net model for GitHub Pages demos. */
"use strict";

importScripts("game_logic.js", "inference.js");

let modelPromise = null;

async function getModel() {
  if (!modelPromise) {
    modelPromise = (async () => {
      const [metaRes, weightsRes] = await Promise.all([
        fetch("../model/model_meta.json"),
        fetch("../model/weights.fp16.bin"),
      ]);
      if (!metaRes.ok) throw new Error("Failed to load model_meta.json: " + metaRes.status);
      if (!weightsRes.ok) throw new Error("Failed to load weights.fp16.bin: " + weightsRes.status);

      const [meta, weightsBuf] = await Promise.all([metaRes.json(), weightsRes.arrayBuffer()]);
      const weightsF32 = globalThis.Board2048Inference.decodeFloat16Buffer(weightsBuf);
      const net = new globalThis.Board2048Inference.Board2048NetJS(meta, weightsF32);
      return { meta: meta, net: net };
    })().catch((err) => {
      modelPromise = null;
      throw err;
    });
  }
  return modelPromise;
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  const id = msg.id;
  try {
    if (msg.type === "INIT_DATA") {
      const meta = msg.meta;
      const weightsBuf = msg.weightsBuf;
      const weightsF32 = globalThis.Board2048Inference.decodeFloat16Buffer(weightsBuf);
      const net = new globalThis.Board2048Inference.Board2048NetJS(meta, weightsF32);
      modelPromise = Promise.resolve({ meta: meta, net: net });
      self.postMessage({
        id: id,
        ok: true,
        info: {
          env_steps: meta.env_steps,
          best_eval_score: meta.best_eval_score,
          gamma: meta.gamma,
          reward_scale: meta.reward_scale,
          total_params: meta.total_params,
          model_config: meta.model_config,
          extra: meta.extra || {},
        },
      });
      return;
    }

    if (msg.type === "EVAL_BATCH") {
      const { net } = await getModel();
      const count = msg.count | 0;
      const expsFlat =
        msg.expsFlat instanceof Uint8Array ? msg.expsFlat : new Uint8Array(msg.expsFlat);
      const values = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        values[i] = net.forwardExps(expsFlat.subarray(i * 16, i * 16 + 16));
      }
      self.postMessage({ id: id, ok: true, values: values }, [values.buffer]);
      return;
    }

    if (msg.type === "INIT") {
      const { meta } = await getModel();
      self.postMessage({
        id: id,
        ok: true,
        info: {
          env_steps: meta.env_steps,
          best_eval_score: meta.best_eval_score,
          gamma: meta.gamma,
          reward_scale: meta.reward_scale,
          total_params: meta.total_params,
          model_config: meta.model_config,
          extra: meta.extra || {},
        },
      });
      return;
    }

    if (msg.type === "PREDICT") {
      const { meta, net } = await getModel();
      const result = net.chooseMove(msg.board, {
        mode: msg.mode || "1ply",
        gamma: meta.gamma,
        rewardScale: meta.reward_scale,
      });
      let spawnPlan = null;
      let spawnBoardKey = null;
      if (msg.hijackMode && msg.hijackMode !== "off" && result.action >= 0) {
        const after = globalThis.Game2048Logic.slideBoard(msg.board, result.action);
        if (after.moved) {
          spawnBoardKey = globalThis.Game2048Logic.boardKey(after.board);
          spawnPlan = net.chooseSpawn(after.board, {
            mode: msg.hijackMode,
            gamma: meta.gamma,
            rewardScale: meta.reward_scale,
            balanceState: msg.balanceState,
          });
        }
      }
      self.postMessage({
        id: id,
        ok: true,
        result: result,
        spawnPlan: spawnPlan,
        spawnBoardKey: spawnBoardKey,
      });
      return;
    }

    if (msg.type === "PRECOMPUTE_SPAWNS") {
      const { meta, net } = await getModel();
      if (!msg.hijackMode || msg.hijackMode === "off") {
        self.postMessage({ id: id, ok: true, plans: {} });
        return;
      }
      const plans = net.precomputeSpawnsForBoard(msg.board, {
        mode: msg.hijackMode,
        gamma: meta.gamma,
        rewardScale: meta.reward_scale,
        balanceState: msg.balanceState,
      });
      self.postMessage({ id: id, ok: true, plans: plans });
      return;
    }

    if (msg.type === "CHOOSE_SPAWN") {
      const { meta, net } = await getModel();
      const spawnPlan = net.chooseSpawn(msg.afterBoard, {
        mode: msg.hijackMode || "balanced_2_4",
        gamma: meta.gamma,
        rewardScale: meta.reward_scale,
        balanceState: msg.balanceState,
      });
      self.postMessage({ id: id, ok: true, spawnPlan: spawnPlan });
      return;
    }

    self.postMessage({ id: id, ok: false, error: "Unknown message type: " + msg.type });
  } catch (err) {
    self.postMessage({
      id: id,
      ok: false,
      error: String(err && err.message ? err.message : err),
    });
  }
};
