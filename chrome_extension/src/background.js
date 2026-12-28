/* MV3 service worker hosting the local float16 Board2048Net model. */
"use strict";

importScripts("game_logic.js", "inference.js");

let modelPromise = null;

async function getModel() {
  if (!modelPromise) {
    modelPromise = (async () => {
      const metaUrl = chrome.runtime.getURL("model/model_meta.json");
      const weightsUrl = chrome.runtime.getURL("model/weights.fp16.bin");
      const [metaRes, weightsRes] = await Promise.all([fetch(metaUrl), fetch(weightsUrl)]);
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

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || typeof msg.type !== "string") return false;

  if (msg.type === "GET_MODEL_INFO") {
    getModel()
      .then(({ meta }) => {
        sendResponse({
          ok: true,
          info: {
            env_steps: meta.env_steps,
            best_eval_score: meta.best_eval_score,
            gamma: meta.gamma,
            reward_scale: meta.reward_scale,
            total_params: meta.total_params,
            model_config: meta.model_config,
            extra: meta.extra || {},
            source_checkpoint: meta.source_checkpoint || "best.pt",
          },
        });
      })
      .catch((err) => {
        sendResponse({ ok: false, error: String(err && err.message ? err.message : err) });
      });
    return true;
  }

  if (msg.type === "PREDICT") {
    getModel()
      .then(({ meta, net }) => {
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
        sendResponse({
          ok: true,
          result: result,
          spawnPlan: spawnPlan,
          spawnBoardKey: spawnBoardKey,
        });
      })
      .catch((err) => {
        sendResponse({ ok: false, error: String(err && err.message ? err.message : err) });
      });
    return true;
  }

  if (msg.type === "CHOOSE_SPAWN_FOR_ACTION") {
    getModel()
      .then(({ meta, net }) => {
        if (!msg.hijackMode || msg.hijackMode === "off") {
          sendResponse({ ok: true, moved: false, spawnPlan: null });
          return;
        }
        const after = globalThis.Game2048Logic.slideBoard(msg.board, msg.action);
        if (!after.moved) {
          sendResponse({ ok: true, moved: false, spawnPlan: null });
          return;
        }
        const boardKey = globalThis.Game2048Logic.boardKey(after.board);
        const spawnPlan = net.chooseSpawn(after.board, {
          mode: msg.hijackMode,
          gamma: meta.gamma,
          rewardScale: meta.reward_scale,
          balanceState: msg.balanceState,
        });
        sendResponse({
          ok: true,
          moved: true,
          boardKey: boardKey,
          spawnPlan: spawnPlan,
        });
      })
      .catch((err) => {
        sendResponse({ ok: false, error: String(err && err.message ? err.message : err) });
      });
    return true;
  }

  if (msg.type === "PRECOMPUTE_SPAWNS") {
    getModel()
      .then(({ meta, net }) => {
        if (!msg.hijackMode || msg.hijackMode === "off") {
          sendResponse({ ok: true, plans: {} });
          return;
        }
        const plans = net.precomputeSpawnsForBoard(msg.board, {
          mode: msg.hijackMode,
          gamma: meta.gamma,
          rewardScale: meta.reward_scale,
          balanceState: msg.balanceState,
        });
        sendResponse({ ok: true, plans: plans });
      })
      .catch((err) => {
        sendResponse({ ok: false, error: String(err && err.message ? err.message : err) });
      });
    return true;
  }

  return false;
});
