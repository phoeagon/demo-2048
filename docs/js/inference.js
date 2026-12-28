/* Fast pure-JS Board2048Net inference with float16 LUT decoding (MV3 SW + jsc compatible). */
(function (root) {
  "use strict";

  const Logic = root.Game2048Logic;

  function buildFloat16LUT() {
    const lut = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) {
      const sign = (i & 0x8000) ? -1 : 1;
      const exp = (i >> 10) & 0x1f;
      const frac = i & 0x03ff;
      if (exp === 0) {
        lut[i] = sign * (frac / 1024) * Math.pow(2, -14);
      } else if (exp === 31) {
        lut[i] = frac === 0 ? sign * Infinity : NaN;
      } else {
        lut[i] = sign * (1 + frac / 1024) * Math.pow(2, exp - 15);
      }
    }
    return lut;
  }

  const FP16_LUT = buildFloat16LUT();

  function decodeFloat16Buffer(buffer) {
    const u16 = new Uint16Array(buffer);
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) {
      out[i] = FP16_LUT[u16[i]];
    }
    return out;
  }

  function siluInPlace(buf, len) {
    for (let i = 0; i < len; i++) {
      const x = buf[i];
      buf[i] = x / (1 + Math.exp(-x));
    }
  }

  function groupNormInPlace(buf, channels, numGroups, weight, bias, applySilu) {
    const chPerGroup = channels / numGroups;
    const spatial = 16;
    const groupSize = chPerGroup * spatial;
    const invN = 1 / groupSize;
    const eps = 1e-5;

    for (let g = 0; g < numGroups; g++) {
      const start = g * groupSize;
      const end = start + groupSize;
      let sum = 0;
      for (let i = start; i < end; i++) sum += buf[i];
      const mean = sum * invN;

      let varSum = 0;
      for (let i = start; i < end; i++) {
        const d = buf[i] - mean;
        varSum += d * d;
      }
      const invStd = 1 / Math.sqrt(varSum * invN + eps);

      const cStart = g * chPerGroup;
      for (let lc = 0; lc < chPerGroup; lc++) {
        const c = cStart + lc;
        const w = weight[c] * invStd;
        const b = bias[c];
        const base = c * spatial;
        if (applySilu) {
          for (let p = 0; p < spatial; p++) {
            const v = (buf[base + p] - mean) * w + b;
            buf[base + p] = v / (1 + Math.exp(-v));
          }
        } else {
          for (let p = 0; p < spatial; p++) {
            buf[base + p] = (buf[base + p] - mean) * w + b;
          }
        }
      }
    }
  }

  /* Pack (inCh, 4, 4) into im2col (inCh*9, 16) for 3x3 stride=1 pad=1 convolution. */
  function im2col3x3(input, inCh, colBuf) {
    for (let c = 0; c < inCh; c++) {
      const inBase = c * 16;
      const colBaseC = c * 144; // 9 * 16
      for (let kh = 0; kh < 3; kh++) {
        for (let kw = 0; kw < 3; kw++) {
          const dstBase = colBaseC + (kh * 3 + kw) * 16;
          for (let oh = 0; oh < 4; oh++) {
            const ih = oh + kh - 1;
            const outRowBase = dstBase + oh * 4;
            if (ih < 0 || ih >= 4) {
              colBuf[outRowBase] = 0;
              colBuf[outRowBase + 1] = 0;
              colBuf[outRowBase + 2] = 0;
              colBuf[outRowBase + 3] = 0;
            } else {
              const inRowBase = inBase + ih * 4;
              for (let ow = 0; ow < 4; ow++) {
                const iw = ow + kw - 1;
                colBuf[outRowBase + ow] = (iw >= 0 && iw < 4) ? input[inRowBase + iw] : 0;
              }
            }
          }
        }
      }
    }
  }

  /* Unrolled 16-column GEMM: out(outCh, 16) = weight(outCh, kLen) @ colBuf(kLen, 16). */
  function conv3x3FromCol(colBuf, weight, outCh, kLen, out, outOffset) {
    for (let oc = 0; oc < outCh; oc++) {
      const wBase = oc * kLen;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      let s4 = 0, s5 = 0, s6 = 0, s7 = 0;
      let s8 = 0, s9 = 0, s10 = 0, s11 = 0;
      let s12 = 0, s13 = 0, s14 = 0, s15 = 0;
      for (let k = 0; k < kLen; k++) {
        const w = weight[wBase + k];
        const cBase = k * 16;
        s0 += w * colBuf[cBase];
        s1 += w * colBuf[cBase + 1];
        s2 += w * colBuf[cBase + 2];
        s3 += w * colBuf[cBase + 3];
        s4 += w * colBuf[cBase + 4];
        s5 += w * colBuf[cBase + 5];
        s6 += w * colBuf[cBase + 6];
        s7 += w * colBuf[cBase + 7];
        s8 += w * colBuf[cBase + 8];
        s9 += w * colBuf[cBase + 9];
        s10 += w * colBuf[cBase + 10];
        s11 += w * colBuf[cBase + 11];
        s12 += w * colBuf[cBase + 12];
        s13 += w * colBuf[cBase + 13];
        s14 += w * colBuf[cBase + 14];
        s15 += w * colBuf[cBase + 15];
      }
      const oBase = outOffset + oc * 16;
      out[oBase] = s0;
      out[oBase + 1] = s1;
      out[oBase + 2] = s2;
      out[oBase + 3] = s3;
      out[oBase + 4] = s4;
      out[oBase + 5] = s5;
      out[oBase + 6] = s6;
      out[oBase + 7] = s7;
      out[oBase + 8] = s8;
      out[oBase + 9] = s9;
      out[oBase + 10] = s10;
      out[oBase + 11] = s11;
      out[oBase + 12] = s12;
      out[oBase + 13] = s13;
      out[oBase + 14] = s14;
      out[oBase + 15] = s15;
    }
  }

  /* Conv2d(inCh, outCh, kernel=(1, 4)) -> expand to (outCh, 4, 4). */
  function convRow1x4Broadcast(input, inCh, weight, outCh, out, outOffset) {
    const kLen = inCh * 4;
    for (let oc = 0; oc < outCh; oc++) {
      const wBase = oc * kLen;
      const oBase = outOffset + oc * 16;
      for (let r = 0; r < 4; r++) {
        let sum = 0;
        const r4 = r * 4;
        for (let ic = 0; ic < inCh; ic++) {
          const iBase = ic * 16 + r4;
          const wi = wBase + ic * 4;
          sum +=
            weight[wi] * input[iBase] +
            weight[wi + 1] * input[iBase + 1] +
            weight[wi + 2] * input[iBase + 2] +
            weight[wi + 3] * input[iBase + 3];
        }
        out[oBase + r4] = sum;
        out[oBase + r4 + 1] = sum;
        out[oBase + r4 + 2] = sum;
        out[oBase + r4 + 3] = sum;
      }
    }
  }

  /* Conv2d(inCh, outCh, kernel=(4, 1)) -> expand to (outCh, 4, 4). */
  function convCol4x1Broadcast(input, inCh, weight, outCh, out, outOffset) {
    const kLen = inCh * 4;
    for (let oc = 0; oc < outCh; oc++) {
      const wBase = oc * kLen;
      const oBase = outOffset + oc * 16;
      for (let c = 0; c < 4; c++) {
        let sum = 0;
        for (let ic = 0; ic < inCh; ic++) {
          const iBase = ic * 16 + c;
          const wi = wBase + ic * 4;
          sum +=
            weight[wi] * input[iBase] +
            weight[wi + 1] * input[iBase + 4] +
            weight[wi + 2] * input[iBase + 8] +
            weight[wi + 3] * input[iBase + 12];
        }
        out[oBase + c] = sum;
        out[oBase + 4 + c] = sum;
        out[oBase + 8 + c] = sum;
        out[oBase + 12 + c] = sum;
      }
    }
  }

  /* Conv2d(inCh, outCh, kernel=1x1) on 4x4 grid. */
  function conv1x1(input, inCh, weight, outCh, out) {
    for (let oc = 0; oc < outCh; oc++) {
      const wBase = oc * inCh;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      let s4 = 0, s5 = 0, s6 = 0, s7 = 0;
      let s8 = 0, s9 = 0, s10 = 0, s11 = 0;
      let s12 = 0, s13 = 0, s14 = 0, s15 = 0;
      for (let ic = 0; ic < inCh; ic++) {
        const w = weight[wBase + ic];
        const iBase = ic * 16;
        s0 += w * input[iBase];
        s1 += w * input[iBase + 1];
        s2 += w * input[iBase + 2];
        s3 += w * input[iBase + 3];
        s4 += w * input[iBase + 4];
        s5 += w * input[iBase + 5];
        s6 += w * input[iBase + 6];
        s7 += w * input[iBase + 7];
        s8 += w * input[iBase + 8];
        s9 += w * input[iBase + 9];
        s10 += w * input[iBase + 10];
        s11 += w * input[iBase + 11];
        s12 += w * input[iBase + 12];
        s13 += w * input[iBase + 13];
        s14 += w * input[iBase + 14];
        s15 += w * input[iBase + 15];
      }
      const oBase = oc * 16;
      out[oBase] = s0;
      out[oBase + 1] = s1;
      out[oBase + 2] = s2;
      out[oBase + 3] = s3;
      out[oBase + 4] = s4;
      out[oBase + 5] = s5;
      out[oBase + 6] = s6;
      out[oBase + 7] = s7;
      out[oBase + 8] = s8;
      out[oBase + 9] = s9;
      out[oBase + 10] = s10;
      out[oBase + 11] = s11;
      out[oBase + 12] = s12;
      out[oBase + 13] = s13;
      out[oBase + 14] = s14;
      out[oBase + 15] = s15;
    }
  }

  function linear(input, inLen, weight, bias, outLen, out, applySilu) {
    for (let o = 0; o < outLen; o++) {
      const wBase = o * inLen;
      let sum = bias[o];
      for (let i = 0; i < inLen; i++) {
        sum += weight[wBase + i] * input[i];
      }
      out[o] = applySilu ? sum / (1 + Math.exp(-sum)) : sum;
    }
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
    for (let i = 0; i < values.length; i++) {
      probs[values[i]] = raw[i] / sum;
    }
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

  function emptyCells(board) {
    const cells = [];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        if (board[r][c] === 0) cells.push([r, c]);
      }
    }
    return cells;
  }

  function cellPriority(board, r, c) {
    const isCorner = (r === 0 || r === 3) && (c === 0 || c === 3);
    const isEdge = r === 0 || r === 3 || c === 0 || c === 3;
    let score = isCorner ? 10 : isEdge ? 4 : 1;
    const dirs = [
      [-1, 0],
      [1, 0],
      [0, -1],
      [0, 1],
    ];
    for (let d = 0; d < 4; d++) {
      const nr = r + dirs[d][0];
      const nc = c + dirs[d][1];
      if (nr >= 0 && nr < 4 && nc >= 0 && nc < 4 && board[nr][nc] > 0) {
        score += Math.log2(board[nr][nc]);
      }
    }
    return score;
  }

  function hasLineOfSightMatch(board, r, c, value) {
    const dirs = [
      [-1, 0],
      [1, 0],
      [0, -1],
      [0, 1],
    ];
    for (let d = 0; d < 4; d++) {
      const dr = dirs[d][0];
      const dc = dirs[d][1];
      let nr = r + dr;
      let nc = c + dc;
      while (nr >= 0 && nr < 4 && nc >= 0 && nc < 4) {
        const v = board[nr][nc];
        if (v !== 0) {
          if (v === value) return true;
          break;
        }
        nr += dr;
        nc += dc;
      }
    }
    return false;
  }

  function getSpawnCandidatePairs(afterBoard, mode, empty) {
    const pairs = [];
    if (mode === "balanced_2_4" || mode === "best_2_4" || mode === "balanced_devil") {
      for (let i = 0; i < empty.length; i++) {
        const r = empty[i][0];
        const c = empty[i][1];
        pairs.push({ r: r, c: c, value: 2 });
        pairs.push({ r: r, c: c, value: 4 });
      }
      return { pairs: pairs, allowedValues: null, probs: null };
    }

    if (mode === "balanced_scaled" || mode === "balanced_superscale") {
      let dist;
      if (mode === "balanced_superscale") {
        dist = superscaleSpawnDistribution(afterBoard);
      } else {
        let maxTile = 0;
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < 4; c++) {
            if (afterBoard[r][c] > maxTile) maxTile = afterBoard[r][c];
          }
        }
        dist = scaledSpawnDistribution(maxTile);
      }
      const allowedValues = dist.values;
      const prioritizedEmpty = empty
        .map(([r, c]) => ({ r: r, c: c, pri: cellPriority(afterBoard, r, c) }))
        .sort((a, b) => b.pri - a.pri);
      const baseCells =
        prioritizedEmpty.length <= 8 ? prioritizedEmpty : prioritizedEmpty.slice(0, 8);
      const topTwoCells = prioritizedEmpty.slice(0, 2);

      for (let vi = 0; vi < allowedValues.length; vi++) {
        const val = allowedValues[vi];
        const cellKeys = new Set();
        const addCell = (r, c) => {
          const ck = r * 4 + c;
          if (!cellKeys.has(ck)) {
            cellKeys.add(ck);
            pairs.push({ r: r, c: c, value: val });
          }
        };
        if (val <= 4 || empty.length <= 8) {
          for (let ci = 0; ci < empty.length; ci++) addCell(empty[ci][0], empty[ci][1]);
        } else {
          for (let ci = 0; ci < baseCells.length; ci++) addCell(baseCells[ci].r, baseCells[ci].c);
          for (let ci = 0; ci < prioritizedEmpty.length; ci++) {
            const p = prioritizedEmpty[ci];
            if (hasLineOfSightMatch(afterBoard, p.r, p.c, val)) addCell(p.r, p.c);
          }
          for (let ci = 0; ci < topTwoCells.length; ci++) {
            addCell(topTwoCells[ci].r, topTwoCells[ci].c);
          }
        }
      }
      return { pairs: pairs, allowedValues: allowedValues, probs: dist.probs };
    }

    // Mode 3: best_any
    const valueSet = new Set([2, 4]);
    let maxTile = 0;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const v = afterBoard[r][c];
        if (v > 0) {
          valueSet.add(v);
          if (v > maxTile) maxTile = v;
        }
      }
    }
    valueSet.add(Math.min(Math.max(8, maxTile * 2), 2048));
    const candidateValues = Array.from(valueSet).sort((a, b) => a - b);

    const prioritizedEmpty = empty
      .map(([r, c]) => ({ r: r, c: c, pri: cellPriority(afterBoard, r, c) }))
      .sort((a, b) => b.pri - a.pri);
    const baseCells =
      prioritizedEmpty.length <= 8 ? prioritizedEmpty : prioritizedEmpty.slice(0, 8);
    const topTwoCells = prioritizedEmpty.slice(0, 2);

    for (let vi = 0; vi < candidateValues.length; vi++) {
      const val = candidateValues[vi];
      const cellKeys = new Set();
      const addCell = (r, c) => {
        const ck = r * 4 + c;
        if (!cellKeys.has(ck)) {
          cellKeys.add(ck);
          pairs.push({ r: r, c: c, value: val });
        }
      };
      if (val <= 4) {
        for (let ci = 0; ci < baseCells.length; ci++) addCell(baseCells[ci].r, baseCells[ci].c);
      } else {
        for (let ci = 0; ci < prioritizedEmpty.length; ci++) {
          const p = prioritizedEmpty[ci];
          if (hasLineOfSightMatch(afterBoard, p.r, p.c, val)) addCell(p.r, p.c);
        }
        for (let ci = 0; ci < topTwoCells.length; ci++) {
          addCell(topTwoCells[ci].r, topTwoCells[ci].c);
        }
      }
    }
    return { pairs: pairs, allowedValues: null, probs: null };
  }

  function collectSpawnAfterstates(afterBoard, mode) {
    const empty = emptyCells(afterBoard);
    if (empty.length === 0) {
      return { count: 0, keys: [], expsFlat: new Uint8Array(0) };
    }
    const spec = getSpawnCandidatePairs(afterBoard, mode || "balanced_2_4", empty);
    const seen = new Map();
    for (let i = 0; i < spec.pairs.length; i++) {
      const p = spec.pairs[i];
      const bSpawn = Logic.cloneBoard(afterBoard);
      bSpawn[p.r][p.c] = p.value;
      for (let a = 0; a < 4; a++) {
        const res = Logic.slideBoard(bSpawn, a);
        if (!res.moved) continue;
        const key = Logic.boardKey(res.board);
        if (!seen.has(key)) {
          seen.set(key, Logic.boardToExps(res.board));
        }
      }
    }
    const count = seen.size;
    const keys = new Array(count);
    const expsFlat = new Uint8Array(count * 16);
    let idx = 0;
    seen.forEach((exps, key) => {
      keys[idx] = key;
      expsFlat.set(exps, idx * 16);
      idx++;
    });
    return { count: count, keys: keys, expsFlat: expsFlat };
  }

  function countEmpty(board) {
    let n = 0;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        if (board[r][c] === 0) n++;
      }
    }
    return n;
  }

  function selectSpawnFromCache(afterBoard, evalAfterFn, options) {
    const opts = options || {};
    const mode = opts.mode || "balanced_2_4";
    const gamma = typeof opts.gamma === "number" ? opts.gamma : 0.99;
    const rewardScale = typeof opts.rewardScale === "number" ? opts.rewardScale : 1;
    const balanceState = opts.balanceState || { totalSpawns: 0, countFours: 0 };
    const t0 =
      typeof opts.t0 === "number"
        ? opts.t0
        : typeof performance !== "undefined"
        ? performance.now()
        : Date.now();

    const empty = emptyCells(afterBoard);
    if (empty.length === 0) return null;

    const emptyBefore = empty.length;
    const isBeneficial = mode !== "balanced_devil";

    const evalCandidate = (r, c, value) => {
      const bSpawn = Logic.cloneBoard(afterBoard);
      bSpawn[r][c] = value;
      let bestQ = -Infinity;
      for (let a = 0; a < 4; a++) {
        const res = Logic.slideBoard(bSpawn, a);
        if (!res.moved) continue;
        let q = res.gained * rewardScale + gamma * evalAfterFn(res.board);
        if (isBeneficial) {
          const freed = countEmpty(res.board) - (emptyBefore - 1);
          if (freed > 0) q += 0.006 * freed;
          if (res.gained === 0) q -= 0.008;
        }
        if (q > bestQ) bestQ = q;
      }
      return bestQ;
    };

    const buildResult = (plan) => ({
      row: plan.row,
      col: plan.col,
      value: plan.value,
      score: Number.isFinite(plan.score) ? plan.score : null,
      mode: mode,
      source: "nn",
      uniqueEvals: typeof opts.uniqueEvals === "number" ? opts.uniqueEvals : 0,
      elapsedMs: (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0,
    });

    if (mode === "balanced_2_4" || mode === "best_2_4") {
      let best2 = { row: empty[0][0], col: empty[0][1], value: 2, score: -Infinity };
      let best4 = { row: empty[0][0], col: empty[0][1], value: 4, score: -Infinity };
      let lethalCount = 0;

      for (let i = 0; i < empty.length; i++) {
        const r = empty[i][0];
        const c = empty[i][1];
        const q2 = evalCandidate(r, c, 2);
        if (!Number.isFinite(q2)) lethalCount++;
        if (q2 > best2.score) best2 = { row: r, col: c, value: 2, score: q2 };
        const q4 = evalCandidate(r, c, 4);
        if (!Number.isFinite(q4)) lethalCount++;
        if (q4 > best4.score) best4 = { row: r, col: c, value: 4, score: q4 };
      }

      if (mode === "best_2_4") {
        return buildResult(best4.score > best2.score ? best4 : best2);
      }

      const totalSpawns = Number(balanceState.totalSpawns) || 0;
      const countFours = Number(balanceState.countFours) || 0;
      const fourBalance = 0.1 * totalSpawns - countFours;
      const inDanger = empty.length <= 3 || lethalCount > 0;
      const diff = best4.score - best2.score;

      let chosen = best2;
      if (!Number.isFinite(best2.score) && Number.isFinite(best4.score)) {
        chosen = best4;
      } else if (!Number.isFinite(best4.score) && Number.isFinite(best2.score)) {
        chosen = best2;
      } else if (fourBalance >= 1.5 && !inDanger && diff > -0.012) {
        chosen = best4;
      } else if (fourBalance <= -2.0) {
        chosen = best2;
      } else {
        const thresh = (inDanger ? 0.016 : 0.024) - 0.022 * fourBalance;
        chosen = diff > thresh ? best4 : best2;
      }
      return buildResult(chosen);
    }

    if (mode === "balanced_devil") {
      let worst2 = { row: empty[0][0], col: empty[0][1], value: 2, score: Infinity };
      let worst4 = { row: empty[0][0], col: empty[0][1], value: 4, score: Infinity };

      for (let i = 0; i < empty.length; i++) {
        const r = empty[i][0];
        const c = empty[i][1];
        const q2 = evalCandidate(r, c, 2);
        if (q2 < worst2.score) worst2 = { row: r, col: c, value: 2, score: q2 };
        const q4 = evalCandidate(r, c, 4);
        if (q4 < worst4.score) worst4 = { row: r, col: c, value: 4, score: q4 };
      }

      const totalSpawns = Number(balanceState.totalSpawns) || 0;
      const countFours = Number(balanceState.countFours) || 0;
      const fourBalance = 0.1 * totalSpawns - countFours;
      const inDanger = empty.length <= 3;
      const hurtDiff = worst2.score - worst4.score;

      let chosen = worst2;
      if (!Number.isFinite(worst2.score)) {
        chosen = worst2;
      } else if (!Number.isFinite(worst4.score)) {
        chosen = worst4;
      } else if (fourBalance >= 0.9 && hurtDiff > -0.2) {
        chosen = worst4;
      } else if (fourBalance <= -1.5) {
        chosen = (inDanger && hurtDiff > 0.12) || hurtDiff > 0.35 ? worst4 : worst2;
      } else {
        const thresh = (inDanger ? 0.04 : 0.09) - 0.1 * fourBalance;
        chosen = hurtDiff > thresh ? worst4 : worst2;
      }
      return buildResult(chosen);
    }

    const spec = getSpawnCandidatePairs(afterBoard, mode, empty);

    if (mode === "balanced_scaled" || mode === "balanced_superscale") {
      const allowedValues = spec.allowedValues;
      const probs = spec.probs;
      const credits = balanceState.credits || {};
      const bestByVal = {};
      for (let vi = 0; vi < allowedValues.length; vi++) {
        const v = allowedValues[vi];
        bestByVal[v] = { row: empty[0][0], col: empty[0][1], value: v, score: -Infinity };
      }
      let lethalCount = 0;
      for (let i = 0; i < spec.pairs.length; i++) {
        const p = spec.pairs[i];
        const q = evalCandidate(p.r, p.c, p.value);
        if (!Number.isFinite(q)) lethalCount++;
        if (q > bestByVal[p.value].score) {
          bestByVal[p.value] = { row: p.r, col: p.c, value: p.value, score: q };
        }
      }

      const inDanger = empty.length <= 3 || lethalCount > 0;
      const best2 = bestByVal[2];
      let chosen = best2;

      if (mode === "balanced_superscale") {
        let totalHighCredit = 0;
        for (let vi = 1; vi < allowedValues.length; vi++) {
          totalHighCredit += Number(credits[allowedValues[vi]]) || 0;
        }
        if (!Number.isFinite(best2.score)) {
          let bestSave = null;
          for (let vi = 1; vi < allowedValues.length; vi++) {
            const cand = bestByVal[allowedValues[vi]];
            if (Number.isFinite(cand.score) && (!bestSave || cand.score > bestSave.score)) {
              bestSave = cand;
            }
          }
          if (bestSave) chosen = bestSave;
        } else {
          let bestPayback = null;
          let bestPaybackCredit = -Infinity;
          if (!inDanger) {
            for (let vi = 1; vi < allowedValues.length; vi++) {
              const val = allowedValues[vi];
              const cand = bestByVal[val];
              if (!Number.isFinite(cand.score)) continue;
              const credit = Number(credits[val]) || 0;
              const diff = cand.score - best2.score;
              if (
                (credit >= 0.9 || totalHighCredit >= 1.2) &&
                credit > 0 &&
                diff > -0.015 &&
                credit > bestPaybackCredit
              ) {
                bestPayback = cand;
                bestPaybackCredit = credit;
              }
            }
          }
          if (bestPayback) {
            chosen = bestPayback;
          } else if (totalHighCredit > -2.0) {
            let bestSurplus = 0;
            for (let vi = 1; vi < allowedValues.length; vi++) {
              const val = allowedValues[vi];
              const cand = bestByVal[val];
              if (!Number.isFinite(cand.score)) continue;
              const credit = Number(credits[val]) || 0;
              if (credit <= -1.5) continue;
              const diff = cand.score - best2.score;
              const thresh =
                (inDanger ? 0.012 : 0.020) -
                0.022 * credit -
                0.010 * Math.max(0, totalHighCredit) +
                (probs[val] < 0.15 ? 0.006 : 0);
              const surplus = diff - thresh;
              if (surplus > bestSurplus) {
                bestSurplus = surplus;
                chosen = cand;
              }
            }
          }
        }
      } else {
        if (!Number.isFinite(best2.score)) {
          for (let vi = 1; vi < allowedValues.length; vi++) {
            const cand = bestByVal[allowedValues[vi]];
            if (Number.isFinite(cand.score)) {
              chosen = cand;
              break;
            }
          }
        } else {
          let bestPayback = null;
          let bestPaybackCredit = 0;
          if (!inDanger) {
            for (let vi = 1; vi < allowedValues.length; vi++) {
              const val = allowedValues[vi];
              const cand = bestByVal[val];
              if (!Number.isFinite(cand.score)) continue;
              const credit = Number(credits[val]) || 0;
              const diff = cand.score - best2.score;
              if (credit >= 1.5 && diff > -0.012 && credit > bestPaybackCredit) {
                bestPayback = cand;
                bestPaybackCredit = credit;
              }
            }
          }
          if (bestPayback) {
            chosen = bestPayback;
          } else {
            let bestSurplus = 0;
            for (let vi = 1; vi < allowedValues.length; vi++) {
              const val = allowedValues[vi];
              const cand = bestByVal[val];
              if (!Number.isFinite(cand.score)) continue;
              const credit = Number(credits[val]) || 0;
              if (credit <= -2.0) continue;
              const diff = cand.score - best2.score;
              const tierIdx = Math.max(0, Math.round(Math.log2(val)) - 2);
              const thresh = (inDanger ? 0.016 : 0.024) + 0.008 * tierIdx - 0.022 * credit;
              const surplus = diff - thresh;
              if (surplus > bestSurplus) {
                bestSurplus = surplus;
                chosen = cand;
              }
            }
          }
        }
      }

      const res = buildResult(chosen);
      res.probs = probs;
      res.allowedValues = allowedValues;
      return res;
    }

    // Mode 3: best_any
    let bestAny = { row: empty[0][0], col: empty[0][1], value: 2, score: -Infinity };
    for (let i = 0; i < spec.pairs.length; i++) {
      const p = spec.pairs[i];
      const q = evalCandidate(p.r, p.c, p.value);
      if (q > bestAny.score) {
        bestAny = { row: p.r, col: p.c, value: p.value, score: q };
      }
    }
    return buildResult(bestAny);
  }

  class Board2048NetJS {
    constructor(meta, weightsFloat32) {
      this.meta = meta;
      this.cfg = meta.model_config;
      this.weights = new Map();
      for (let i = 0; i < meta.tensors.length; i++) {
        const info = meta.tensors[i];
        this.weights.set(
          info.name,
          weightsFloat32.subarray(info.offset, info.offset + info.length)
        );
      }

      const c = this.cfg.channels;
      const inCh = this.cfg.num_channels;
      const maxColCh = Math.max(inCh, c);

      // Reusable scratch buffers (zero GC per forward pass)
      this.hBuf = new Float32Array(inCh * 16);
      this.colBuf = new Float32Array(maxColCh * 9 * 16);
      this.xBuf = new Float32Array(c * 16);
      this.rBuf = new Float32Array(c * 16);
      this.headBuf = new Float32Array(this.cfg.head_channels * 16);
      this.fc1Buf = new Float32Array(this.cfg.head_hidden);
      this.fc2Buf = new Float32Array(1);
    }

    _w(name) {
      const arr = this.weights.get(name);
      if (!arr) throw new Error("Missing tensor weight: " + name);
      return arr;
    }

    forwardExps(exps) {
      const cfg = this.cfg;
      const inCh = cfg.num_channels;
      const maxCh = inCh - 1;
      const c = cfg.channels;
      const ng = cfg.norm_groups;
      const spatial = 16;

      // 1) One-hot encode (inCh, 4, 4)
      const h = this.hBuf;
      h.fill(0);
      for (let p = 0; p < spatial; p++) {
        let ch = exps[p];
        if (ch > maxCh) ch = maxCh;
        h[ch * spatial + p] = 1.0;
      }

      // 2) Multi-scale stem
      im2col3x3(h, inCh, this.colBuf);
      const x = this.xBuf;
      if (cfg.use_line_context) {
        const localCh = c >> 1;
        const lineCh = c >> 2;
        conv3x3FromCol(this.colBuf, this._w("stem_local.weight"), localCh, inCh * 9, x, 0);
        convRow1x4Broadcast(h, inCh, this._w("stem_row.weight"), lineCh, x, localCh * spatial);
        convCol4x1Broadcast(
          h,
          inCh,
          this._w("stem_col.weight"),
          lineCh,
          x,
          (localCh + lineCh) * spatial
        );
      } else {
        conv3x3FromCol(this.colBuf, this._w("stem_local.weight"), c, inCh * 9, x, 0);
      }
      groupNormInPlace(x, c, ng, this._w("stem_norm.weight"), this._w("stem_norm.bias"), true);

      // 3) Residual tower
      const r = this.rBuf;
      const kLen = c * 9;
      const cSpatial = c * spatial;
      for (let bi = 0; bi < cfg.num_blocks; bi++) {
        const prefix = "blocks." + bi + ".";
        im2col3x3(x, c, this.colBuf);
        conv3x3FromCol(this.colBuf, this._w(prefix + "conv1.weight"), c, kLen, r, 0);
        groupNormInPlace(r, c, ng, this._w(prefix + "norm1.weight"), this._w(prefix + "norm1.bias"), true);

        im2col3x3(r, c, this.colBuf);
        conv3x3FromCol(this.colBuf, this._w(prefix + "conv2.weight"), c, kLen, r, 0);
        groupNormInPlace(r, c, ng, this._w(prefix + "norm2.weight"), this._w(prefix + "norm2.bias"), false);

        for (let i = 0; i < cSpatial; i++) {
          x[i] += r[i];
        }
        siluInPlace(x, cSpatial);
      }

      // 4) Value head
      conv1x1(x, c, this._w("head_conv.weight"), cfg.head_channels, this.headBuf);
      groupNormInPlace(
        this.headBuf,
        cfg.head_channels,
        ng,
        this._w("head_norm.weight"),
        this._w("head_norm.bias"),
        true
      );
      linear(
        this.headBuf,
        cfg.head_channels * spatial,
        this._w("head_fc1.weight"),
        this._w("head_fc1.bias"),
        cfg.head_hidden,
        this.fc1Buf,
        true
      );
      linear(
        this.fc1Buf,
        cfg.head_hidden,
        this._w("head_fc2.weight"),
        this._w("head_fc2.bias"),
        1,
        this.fc2Buf,
        false
      );
      return this.fc2Buf[0];
    }

    predictValue(exps, symmetryAvg) {
      if (!symmetryAvg) return this.forwardExps(exps);
      let sum = 0;
      for (let sid = 0; sid < 8; sid++) {
        sum += this.forwardExps(Logic.transformExpsD4(exps, sid));
      }
      return sum / 8;
    }

    chooseMove(board, options) {
      const opts = options || {};
      const mode = opts.mode || "1ply";
      const gamma = typeof opts.gamma === "number" ? opts.gamma : this.meta.gamma;
      const rewardScale =
        typeof opts.rewardScale === "number" ? opts.rewardScale : this.meta.reward_scale;
      const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();

      const legal = [false, false, false, false];
      const scores = [null, null, null, null];
      const values = [null, null, null, null];
      const afterstates = [null, null, null, null];
      let legalCount = 0;

      for (let a = 0; a < 4; a++) {
        const res = Logic.slideBoard(board, a);
        afterstates[a] = res;
        if (res.moved) {
          legal[a] = true;
          legalCount++;
        }
      }

      if (legalCount === 0) {
        return {
          action: -1,
          scores: scores,
          values: values,
          legal: legal,
          mode: mode,
          uniqueLeaves: 0,
          elapsedMs: (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0,
        };
      }

      let uniqueLeaves = 0;
      if (mode === "2ply") {
        const cache = new Map();
        const evalBoard = (b) => {
          const key = Logic.boardKey(b);
          let v = cache.get(key);
          if (v === undefined) {
            v = this.forwardExps(Logic.boardToExps(b));
            cache.set(key, v);
          }
          return v;
        };

        for (let a = 0; a < 4; a++) {
          if (!legal[a]) continue;
          const after1 = afterstates[a];
          if (legalCount === 1) {
            scores[a] = after1.gained * rewardScale;
            continue;
          }
          const spawns = Logic.possibleSpawns(after1.board);
          let expectedNext = 0;
          for (let s = 0; s < spawns.length; s++) {
            const sp = spawns[s];
            let bestLeaf = -Infinity;
            let hasMove = false;
            for (let a2 = 0; a2 < 4; a2++) {
              const res2 = Logic.slideBoard(sp.board, a2);
              if (!res2.moved) continue;
              hasMove = true;
              const v2 = evalBoard(res2.board);
              const sc2 = res2.gained * rewardScale + gamma * v2;
              if (sc2 > bestLeaf) bestLeaf = sc2;
            }
            if (hasMove) expectedNext += sp.prob * bestLeaf;
          }
          values[a] = expectedNext;
          scores[a] = after1.gained * rewardScale + gamma * expectedNext;
        }
        uniqueLeaves = cache.size;
      } else {
        const symAvg = mode === "1ply_d4";
        for (let a = 0; a < 4; a++) {
          if (!legal[a]) continue;
          const after = afterstates[a];
          const v = this.predictValue(Logic.boardToExps(after.board), symAvg);
          values[a] = v;
          scores[a] = after.gained * rewardScale + gamma * v;
          uniqueLeaves += symAvg ? 8 : 1;
        }
      }

      let bestAction = -1;
      let bestScore = -Infinity;
      for (let a = 0; a < 4; a++) {
        if (legal[a] && scores[a] > bestScore) {
          bestScore = scores[a];
          bestAction = a;
        }
      }

      const elapsedMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0;
      return {
        action: bestAction,
        scores: scores,
        values: values,
        legal: legal,
        mode: mode,
        uniqueLeaves: uniqueLeaves,
        elapsedMs: elapsedMs,
      };
    }

    _emptyCells(board) {
      return emptyCells(board);
    }

    _cellPriority(board, r, c) {
      return cellPriority(board, r, c);
    }

    _hasLineOfSightMatch(board, r, c, value) {
      return hasLineOfSightMatch(board, r, c, value);
    }

    chooseSpawn(afterBoard, options) {
      const opts = options || {};
      const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
      const afterCache = new Map();
      const evalAfter = (b) => {
        const key = Logic.boardKey(b);
        let v = afterCache.get(key);
        if (v === undefined) {
          v = this.forwardExps(Logic.boardToExps(b));
          afterCache.set(key, v);
        }
        return v;
      };
      const res = selectSpawnFromCache(afterBoard, evalAfter, {
        mode: opts.mode || "balanced_2_4",
        gamma: typeof opts.gamma === "number" ? opts.gamma : this.meta.gamma,
        rewardScale:
          typeof opts.rewardScale === "number" ? opts.rewardScale : this.meta.reward_scale,
        balanceState: opts.balanceState,
        t0: t0,
      });
      if (res) res.uniqueEvals = afterCache.size;
      return res;
    }

    precomputeSpawnsForBoard(board, options) {
      const plans = {};
      for (let a = 0; a < 4; a++) {
        const res = Logic.slideBoard(board, a);
        if (!res.moved) continue;
        const key = Logic.boardKey(res.board);
        if (plans[key] !== undefined) continue;
        const plan = this.chooseSpawn(res.board, options);
        if (plan) plans[key] = plan;
      }
      return plans;
    }
  }

  root.Board2048Inference = {
    decodeFloat16Buffer: decodeFloat16Buffer,
    Board2048NetJS: Board2048NetJS,
    scaledSpawnDistribution: scaledSpawnDistribution,
    superscaleSpawnDistribution: superscaleSpawnDistribution,
    collectSpawnAfterstates: collectSpawnAfterstates,
    selectSpawnFromCache: selectSpawnFromCache,
  };
})(typeof globalThis !== "undefined" ? globalThis : this);
