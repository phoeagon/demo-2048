"use strict";

const metaEl = document.getElementById("meta");
const openBtn = document.getElementById("open-btn");

openBtn.addEventListener("click", () => {
  chrome.tabs.create({ url: "https://2048.io/" });
});

chrome.runtime.sendMessage({ type: "GET_MODEL_INFO" }, (resp) => {
  if (chrome.runtime.lastError || !resp || !resp.ok) {
    metaEl.textContent = "Failed to load model metadata.";
    return;
  }
  const info = resp.info;
  const maxTile = info.extra && info.extra.max_tile ? info.extra.max_tile : "—";
  const maxScore = info.extra && info.extra.max_score ? info.extra.max_score : "—";
  metaEl.innerHTML = `
    <div class="row"><span class="k">Train Steps</span><span class="v">${info.env_steps.toLocaleString()}</span></div>
    <div class="row"><span class="k">Eval Mean</span><span class="v">${Math.round(info.best_eval_score).toLocaleString()}</span></div>
    <div class="row"><span class="k">Eval Best</span><span class="v">${typeof maxScore === "number" ? maxScore.toLocaleString() : maxScore} (${maxTile})</span></div>
    <div class="row"><span class="k">Parameters</span><span class="v">${info.total_params.toLocaleString()}</span></div>
    <div class="row"><span class="k">Gamma</span><span class="v">${info.gamma}</span></div>
    <div class="row"><span class="k">Format</span><span class="v">float16 (local)</span></div>
  `;
});
