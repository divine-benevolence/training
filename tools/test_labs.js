#!/usr/bin/env node
/* Tests for assets/js/tr-core.js — the arithmetic behind every lab and figure.
   Each check pins a number the chapters quote or a property the labs rely on.
   Run: node tools/test_labs.js */
'use strict';
const path = require('path');
const C = require(path.join(__dirname, '..', 'assets', 'js', 'tr-core.js'));
let fails = 0, n = 0;
function ok(cond, msg) { n++; if (!cond) { fails++; console.error('FAIL ' + msg); } }
function near(a, b, tol, msg) { ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), msg + ': got ' + a + ', want ' + b); }

// ---- Ch 1: the playground MLP has correct gradients and learns
{
  const d = C.toyData('spiral', 40, 0.02, 4), P = C.mlpInit(6, 9), idx = [...Array(40).keys()];
  const g = C.mlpGrad(P, d, idx, 1e-3); let worst = 0;
  for (const k of C.MLP_KEYS) for (let q = 0; q < P[k].length; q++) {
    const o = P[k][q], e = 1e-5;
    P[k][q] = o + e; const lp = C.mlpGrad(P, d, idx, 1e-3).loss; P[k][q] = o - e; const lm = C.mlpGrad(P, d, idx, 1e-3).loss; P[k][q] = o;
    const num = (lp - lm) / (2 * e); worst = Math.max(worst, Math.abs(num - g.G[k][q]) / Math.max(1e-6, Math.abs(num) + Math.abs(g.G[k][q])));
  }
  ok(worst < 1e-5, 'MLP gradient check, worst relative error ' + worst);
  const D = C.toyData('moons', 200, 0.08, 4), Q = C.mlpInit(12, 9), st = {}, r = C.rng(1);
  for (let s = 0; s < 800; s++) { const b = []; for (let k = 0; k < 32; k++) b.push(Math.floor(r() * 200)); C.mlpStep(Q, C.mlpGrad(Q, D, b, 0).G, 'adam', 0.02, st, 5); }
  ok(C.mlpAccuracy(Q, D) > 0.95, 'Adam fits two moons');
}

// ---- Ch 4: optimizer race — every optimizer gets near a minimum on the ravine without diverging
for (const o of Object.keys(C.OPTS)) {
  const p = C.race('ravine', o, 400, 1, 0, 7);
  ok(!p.diverged, o + ' does not diverge on the ravine');
}
ok(C.race('ravine', 'sgd', 300, 3, 0, 7).diverged, 'SGD at 3x its tuned LR diverges on the ravine');
ok(C.distToMin('ravine', C.race('ravine', 'adam', 300, 1, 0, 7).slice(-1)[0]) < 0.2, 'Adam reaches the ravine minimum');

// ---- Ch 5: schedules
{
  const c = { peak: 1, min: 0, warmup: 100, total: 1000, decay: 0.2 };
  near(C.lrAt('cosine', 550, c), 0.5, 1e-9, 'cosine is at half peak halfway through decay');
  near(C.lrAt('wsd', 799, c), 1, 1e-9, 'WSD is flat before the cooldown');
  near(C.lrAt('wsd', 1000, c), 0, 1e-9, 'WSD ends at min');
  near(C.lrAt('wsd', 900, c), 1 - Math.sqrt(0.5), 1e-9, 'WSD 1-sqrt cooldown at its midpoint');
  near(C.lrAt('cosine', 0, c), 0.01, 1e-9, 'warmup starts at peak/warmup');
  ok(C.lrArea('wsd', c) > C.lrArea('cosine', c), 'WSD spends more area at high LR than cosine');
}

// ---- Ch 6: initialisation keeps (or fails to keep) the signal
{
  const k = C.actStats(20, 64, 'kaiming', 'relu', false, 3).stds, s = C.actStats(20, 64, 'small', 'relu', false, 3).stds;
  ok(k[19] > 0.3 && k[19] < 3, 'Kaiming + ReLU holds activation scale over 20 layers: ' + k[19]);
  ok(s[19] < 1e-10, 'std 0.01 init vanishes over 20 layers: ' + s[19]);
}

// ---- Ch 8: critical batch size — at B = B_noise steps are 2x the minimum and examples 2x the minimum
{
  const t = C.batchTradeoff(1000, 1000, 100);
  near(t.stepsRel, 2, 1e-12, 'steps at B = B_noise'); near(t.examplesRel, 2, 1e-12, 'examples at B = B_noise');
}

// ---- Ch 11: formats and loss scaling
near(C.qFormat(1 + 1 / 16, 'e4m3'), 1, 0, 'E4M3 rounds 1.0625 to even (1.0)');
near(C.qFormat(1 + 3 / 16, 'e4m3'), 1.25, 0, 'E4M3 rounds 1.1875 up to 1.25');
near(C.qFormat(500, 'e4m3'), 448, 0, 'E4M3 saturates at 448');
near(C.qFormat(0.3, 'e2m1'), 0.5, 0, 'E2M1 rounds 0.3 to the subnormal 0.5');
near(C.qFormat(5.1, 'e2m1'), 6, 0, 'E2M1 grid has no 5: 5.1 rounds to 6');
near(C.qFormat(1 + Math.pow(2, -9), 'bf16'), 1, 0, 'BF16 has 7 mantissa bits');
near(C.qFormat(65519, 'fp16'), 65504, 0, 'FP16 max is 65504');
{
  const a = C.lossScaleStats(-28, 3, 1, 'fp16'), b = C.lossScaleStats(-28, 3, Math.pow(2, 12), 'fp16');
  ok(a.underflow > 0.3 && b.underflow < 0.05, 'a 2^12 loss scale rescues most FP16 underflow');
  ok(C.lossScaleStats(-28, 3, 1, 'bf16').underflow < 1e-6, 'BF16 does not underflow these gradients');
}

// ---- Ch 12: memory — 16 bytes/parameter for mixed-precision AdamW, Korthikanti activations
{
  const m = C.memory({ model: 'llama8b', s: 4096, b: 1, ckpt: 'none', flash: true, sp: false });
  near((m.weights + m.grads + m.optim) / 8.03e9, 16, 1e-9, 'mixed-precision AdamW = 16 B/param');
  near(m.perLayerAct, 4096 * 4096 * 34, 1e-9, 'per-layer activations sbh·34 with flash attention, TP=1');
  const z3 = C.memory({ model: 'llama8b', s: 4096, b: 1, zero: 3, dp: 8 });
  near((z3.weights + z3.grads + z3.optim) / 8.03e9, 2, 1e-9, 'ZeRO-3 over 8 ranks = 2 B/param');
}

// ---- Ch 13: FLOPs and MFU
near(C.flopsPerToken(1e9, 0, 0, 0), 6e9, 1e-12, '6N FLOPs per token');
near(C.trainDays(70e9, 15e12, 1024, 989, 0.4), 6 * 70e9 * 15e12 / (1024 * 989e12 * 0.4) / 86400, 1e-12, 'days to train');

// ---- Ch 15: ring all-reduce leaves every rank with every contribution after 2(n-1) steps
for (const n of [2, 3, 4, 5, 8]) {
  const st = C.ringState(n, 2 * (n - 1)), full = (1 << n) - 1;
  ok(st.every(row => row.every(c => c === full)), 'ring all-reduce complete for n=' + n);
  const mid = C.ringState(n, n - 1);
  ok(mid.every((row, r) => row[(r + 1) % n] === full), 'after reduce-scatter each rank owns one reduced chunk, n=' + n);
}
near(C.collBytes('allreduce', 1, 8), 1.75, 1e-12, 'all-reduce sends 2(n-1)/n of the buffer');

// ---- Ch 19: pipeline bubbles match the closed forms
for (const [p, m] of [[4, 8], [4, 16], [8, 32]]) {
  near(C.pipeline('gpipe', p, m).bubble, C.bubbleFormula('gpipe', p, m), 1e-9, `GPipe bubble p=${p} m=${m}`);
  near(C.pipeline('1f1b', p, m).bubble, C.bubbleFormula('1f1b', p, m), 1e-9, `1F1B bubble p=${p} m=${m}`);
  near(C.pipeline('interleaved', p, m, 2).bubble, C.bubbleFormula('interleaved', p, m, 2), 1e-9, `interleaved bubble p=${p} m=${m}`);
  ok(C.pipeline('zb', p, m).bubble < C.pipeline('1f1b', p, m).bubble, `zero-bubble beats 1F1B p=${p} m=${m}`);
  ok(Math.max(...C.pipeline('1f1b', p, m).peak) <= p, `1F1B keeps at most p microbatches in flight p=${p}`);
  ok(Math.max(...C.pipeline('gpipe', p, m).peak) === m, `GPipe keeps all m microbatches in flight p=${p}`);
}

// ---- Ch 21: planner
{
  const r = C.plan({ model: 'llama70b', gpus: 64, tp: 8, pp: 4, cp: 1, gpu: 'h100', s: 8192, b: 1, batchTokens: 4 * 1024 * 1024, opt: 'adamw', zero: 1, ckpt: 'selective' });
  ok(r.dp === 2 && r.issues.length === 0, 'Llama-70B on 64 H100 with TP8 PP4 ZeRO-1 plans cleanly: ' + JSON.stringify(r.issues));
}

// ---- Ch 25: Chinchilla
{
  const o = C.chinOpt(5.76e23, 'epoch'), h = C.chinOpt(5.76e23, 'hoffmann');
  ok(o.N > 65e9 && o.N < 80e9 && o.D > 1.2e12 && o.D < 1.5e12, 'Epoch refit at Chinchilla compute → ~70B params, ~1.4T tokens: ' + o.N);
  ok(o.ratio > 15 && o.ratio < 25, 'Epoch refit: ~20 tokens per parameter: ' + o.ratio);
  ok(h.ratio > 80, 'Hoffmann printed approach-3 parameters imply ~90 tokens/param (the inconsistency Besiroglu et al. found): ' + h.ratio);
}

// ---- Ch 26: RoPE scaling
{
  const pi = C.ropeScale('pi', 128, 500000, 4, 8192), yarn = C.ropeScale('yarn', 128, 500000, 4, 8192);
  ok(pi.every(x => Math.abs(x - 0.25) < 1e-12), 'PI scales every frequency by 1/s');
  near(yarn[0], 1, 1e-12, 'YaRN leaves the fastest frequency alone'); near(yarn[63], 0.25, 1e-12, 'YaRN fully interpolates the slowest');
  near(C.yarnTemp(4), 1 + 0.1 * Math.log(4), 1e-12, 'YaRN attention temperature');
}

// ---- Ch 28: LoRA count for Llama-3.1-8B, r=16, all linear layers
near(C.loraParams('llama8b', 16, ['q', 'k', 'v', 'o', 'gate', 'up', 'down']), 41943040, 0, 'LoRA r=16 all-linear on Llama-3.1-8B = 41.9M');

// ---- Ch 29–30: preference and policy-gradient pieces
near(C.prefLoss('dpo', 0, 0.1), Math.log(2), 1e-12, 'DPO loss at zero margin = ln 2');
near(C.prefGrad('dpo', 0, 0.1), -0.05, 1e-12, 'DPO gradient at zero margin = -β/2');
near(C.ppoObj(1.5, 1, 0.2, 0.28), 1.28, 1e-12, 'clip-higher caps r·A at 1+ε_high');
ok(!C.ppoGradActive(1.5, 1, 0.2, 0.28) && C.ppoGradActive(1.1, 1, 0.2, 0.28), 'gradient stops outside the clip region');
{
  const a = C.groupAdv([1, 0, 0, 0], 'grpo');
  near(a.reduce((s, x) => s + x, 0), 0, 1e-9, 'group advantages sum to zero');
  ok(C.groupAdv([1, 1, 1, 1], 'grpo').every(x => x === 0), 'all-correct group has no signal');
}

// ---- Ch 32: fake quant and STE
near(C.fakeQ(0.26, 0.1, 4), 0.3, 1e-12, 'fake-quant rounds to the grid');
near(C.fakeQ(5, 0.1, 4), 0.7, 1e-12, 'fake-quant clamps at qmax·s');
ok(C.steGrad(5, 0.1, 4, 'clipped') === 0 && C.steGrad(0.2, 0.1, 4, 'clipped') === 1, 'clipped STE zeroes gradients outside the range');
ok(C.sqnrGauss(8, 4) > C.sqnrGauss(4, 4) + 20, 'SQNR grows ~6 dB per bit');

// ---- Ch 34: block scaling helps with outliers
{
  const X = C.makeTensor(128, 256, 4, 40, 21);
  const t = C.blockQuant(X, 128, 256, 'tensor', 'e2m1').sqnr, nv = C.blockQuant(X, 128, 256, 'nv16', 'e2m1').sqnr;
  ok(nv > t + 5, 'NVFP4 16-element scaling beats per-tensor FP4 on an outlier tensor: ' + nv.toFixed(1) + ' vs ' + t.toFixed(1));
}

// ---- Ch 40: visual tokens and the compute split, as printed in the chapter
ok(C.imageTokens({ mode: 'fixed', fixed: 336, patch: 14 }) === 576, 'LLaVA-1.5: 336 px at patch 14 is 576 tokens');
ok(C.imageTokens({ mode: 'native', w: 1344, h: 1008, patch: 14, merge: 2 }) === 1728, 'native 1344x1008 with 2x2 merge is 1,728 tokens');
ok(C.imageTokens({ mode: 'native', w: 1920, h: 1080, patch: 14, merge: 2 }) === 2691, 'native 1920x1080 with 2x2 merge is 2,691 tokens');
ok(C.imageTokens({ mode: 'tiles', w: 1344, h: 1008, patch: 14, merge: 2, tile: 448 }) === 1792, '3x2 tiles of 448 + thumbnail is 1,792 tokens');
ok(C.videoTokens(64, 2, C.imageTokens({ mode: 'native', w: 448, h: 448, patch: 14, merge: 2 })) === 8192, '64 frames, pairs merged, 448 px: 8,192 tokens');
near(C.vlmFlops(8e9, 0.6e9, 1728, 210, 2, true).vitShare, 0.21, 0.02, 'trained encoder is about a fifth of the FLOPs for one photo');
ok(C.vlmFlops(8e9, 0.6e9, 1728, 210, 2, false).vitShare < C.vlmFlops(8e9, 0.6e9, 1728, 210, 2, true).vitShare / 2, 'a frozen encoder costs a third of a trained one');

// ---- Ch 41: pass@k, pass^k and error bars
near(C.passAtK(16, 8, 1), 0.5, 1e-12, 'pass@1 is c/n'); near(C.passHatK(16, 8, 1), 0.5, 1e-12, 'pass^1 is c/n');
ok(C.passAtK(16, 10, 8) === 1 && C.passHatK(16, 7, 8) === 0, 'pass@k saturates, pass^k vanishes, at the edges');
near(C.passAtK(10, 3, 2), 1 - (7 * 6) / (10 * 9), 1e-12, 'unbiased pass@k estimator');
{
  const b1 = C.betaPass(0.6, 1.5, 1), b8 = C.betaPass(0.6, 1.5, 8);
  near(b1.at, 0.6, 1e-12, 'Beta mean is pass@1'); near(b1.hat, 0.6, 1e-12, 'and pass^1');
  near(b8.at, 0.919, 0.02, 'pass@8 for Beta(0.9, 0.6) matches the chapter');
  // the chapter's 500-task sample printed pass^8 = 0.265; the population value E[p^8] is lower
  near(b8.hat, (0.9 / 1.5) * (1.9 / 2.5) * (2.9 / 3.5) * (3.9 / 4.5) * (4.9 / 5.5) * (5.9 / 6.5) * (6.9 / 7.5) * (7.9 / 8.5), 1e-12, 'pass^8 for Beta(0.9, 0.6) is E[p^8]');
  const se = C.passSE(0.6, 1.5, 16, 500);
  near(1.96 * se.tasks, 0.029, 0.1, '95 % CI over tasks at n = 16, N = 500');
  near(C.ncdf(0.019 / C.passSE(0.6, 1.5, 1, 500).paired), 0.79, 0.04, 'one trial ranks a 2-point-better agent right ~79 % of the time');
  near(C.ncdf(0.019 / C.passSE(0.6, 1.5, 4, 500).paired), 0.94, 0.03, 'four trials: ~94 %');
}

console.log((n - fails) + '/' + n + ' checks passed');
process.exit(fails ? 1 : 0);
