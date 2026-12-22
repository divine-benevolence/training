/* Training 101 — core arithmetic for the labs and figures.
   Pure functions only (no DOM). Loaded in the browser as window.TC and in Node by tools/test_labs.js,
   which checks them against the numbers printed in the chapters. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.TC = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  var C = {};

  // ------------------------------------------------------------ utilities
  C.rng = function (seed) { // mulberry32
    var a = (seed >>> 0) || 1;
    return function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  };
  C.gauss = function (r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  C.clamp = function (x, a, b) { return x < a ? a : x > b ? b : x; };
  C.erf = function (x) { // Abramowitz–Stegun 7.1.26, |err| < 1.5e-7
    var s = x < 0 ? -1 : 1; x = Math.abs(x);
    var t = 1 / (1 + 0.3275911 * x);
    var y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  };
  C.ncdf = function (z) { return 0.5 * (1 + C.erf(z / Math.SQRT2)); };
  C.fmtBytes = function (b) {
    var u = ['B', 'KB', 'MB', 'GB', 'TB', 'PB'], i = 0; b = Math.abs(b);
    while (b >= 1000 && i < u.length - 1) { b /= 1000; i++; }
    return (b >= 100 ? b.toFixed(0) : b >= 10 ? b.toFixed(1) : b.toFixed(2)) + ' ' + u[i];
  };
  C.fmtSI = function (x, d) {
    d = d === undefined ? 2 : d; var a = Math.abs(x);
    var s = [[1e24, 'Y'], [1e21, 'Z'], [1e18, 'E'], [1e15, 'P'], [1e12, 'T'], [1e9, 'G'], [1e6, 'M'], [1e3, 'k']];
    for (var i = 0; i < s.length; i++) if (a >= s[i][0]) return (x / s[i][0]).toFixed(d) + s[i][1];
    return x.toFixed(d);
  };
  C.sigmoid = function (x) { return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)); };
  C.logsig = function (x) { return x >= 0 ? -Math.log1p(Math.exp(-x)) : x - Math.log1p(Math.exp(x)); };
  C.softmax = function (z, T) {
    T = T || 1; var m = -Infinity, i, out = new Array(z.length), s = 0;
    for (i = 0; i < z.length; i++) if (z[i] / T > m) m = z[i] / T;
    for (i = 0; i < z.length; i++) { out[i] = Math.exp(z[i] / T - m); s += out[i]; }
    for (i = 0; i < z.length; i++) out[i] /= s;
    return out;
  };
  C.kl = function (p, q) { var s = 0; for (var i = 0; i < p.length; i++) if (p[i] > 0) s += p[i] * Math.log(p[i] / Math.max(q[i], 1e-300)); return s; };

  // ============================================================ Ch 1 — a whole training loop in the browser
  // 2-D toy datasets: 'spiral' | 'moons' | 'circles' | 'xor'; labels 0/1; noise is the std of jitter.
  C.toyData = function (kind, n, noise, seed) {
    var r = C.rng(seed || 4), X = [], Y = [], i;
    for (i = 0; i < n; i++) {
      var y = i % 2, x0, x1, t;
      if (kind === 'spiral') { t = 0.25 + 3.2 * (Math.floor(i / 2) / (n / 2)); var a = t * 2.4 + y * Math.PI; x0 = t * Math.cos(a) / 3.5; x1 = t * Math.sin(a) / 3.5; }
      else if (kind === 'moons') { t = Math.PI * r(); if (y) { x0 = 1 - Math.cos(t) - 0.5; x1 = 0.5 - Math.sin(t) - 0.25; } else { x0 = Math.cos(t) - 0.5; x1 = Math.sin(t) - 0.25; } x0 *= 0.9; x1 *= 0.9; }
      else if (kind === 'circles') { t = 2 * Math.PI * r(); var rad = y ? 0.35 : 0.85; x0 = rad * Math.cos(t); x1 = rad * Math.sin(t); }
      else { x0 = r() * 2 - 1; x1 = r() * 2 - 1; y = (x0 * x1 > 0) ? 1 : 0; }
      X.push([x0 + noise * C.gauss(r), x1 + noise * C.gauss(r)]); Y.push(y);
    }
    return { X: X, Y: Y };
  };
  // a 2 → H → H → 1 tanh MLP with a sigmoid output, trained with binary cross-entropy.
  C.mlpInit = function (H, seed) {
    var r = C.rng(seed || 9), mk = function (a, b, sd) { var w = []; for (var i = 0; i < a * b; i++) w.push(C.gauss(r) * sd); return w; };
    var P = { H: H, W1: mk(2, H, Math.sqrt(1 / 2)), b1: mk(1, H, 0), W2: mk(H, H, Math.sqrt(1 / H)), b2: mk(1, H, 0), W3: mk(H, 1, Math.sqrt(1 / H)), b3: [0] };
    return P;
  };
  C.mlpForward = function (P, x) {
    var H = P.H, h1 = [], h2 = [], i, j, s;
    for (j = 0; j < H; j++) { s = P.b1[j] + x[0] * P.W1[j] + x[1] * P.W1[H + j]; h1.push(Math.tanh(s)); }
    for (j = 0; j < H; j++) { s = P.b2[j]; for (i = 0; i < H; i++) s += h1[i] * P.W2[i * H + j]; h2.push(Math.tanh(s)); }
    s = P.b3[0]; for (i = 0; i < H; i++) s += h2[i] * P.W3[i];
    return { h1: h1, h2: h2, z: s, p: C.sigmoid(s) };
  };
  // loss and gradients over a mini-batch (arrays of indices into data)
  C.mlpGrad = function (P, data, idx, wd) {
    var H = P.H, G = { W1: new Array(2 * H).fill(0), b1: new Array(H).fill(0), W2: new Array(H * H).fill(0), b2: new Array(H).fill(0), W3: new Array(H).fill(0), b3: [0] }, loss = 0, i, j, k;
    for (k = 0; k < idx.length; k++) {
      var x = data.X[idx[k]], y = data.Y[idx[k]], f = C.mlpForward(P, x);
      loss += -(y ? C.logsig(f.z) : C.logsig(-f.z));
      var dz = (f.p - y) / idx.length, d2 = [], d1 = [];
      G.b3[0] += dz;
      for (i = 0; i < H; i++) { G.W3[i] += f.h2[i] * dz; d2.push(dz * P.W3[i] * (1 - f.h2[i] * f.h2[i])); }
      for (j = 0; j < H; j++) G.b2[j] += d2[j];
      for (i = 0; i < H; i++) { var acc = 0; for (j = 0; j < H; j++) { G.W2[i * H + j] += f.h1[i] * d2[j]; acc += P.W2[i * H + j] * d2[j]; } d1.push(acc * (1 - f.h1[i] * f.h1[i])); }
      for (j = 0; j < H; j++) { G.b1[j] += d1[j]; G.W1[j] += x[0] * d1[j]; G.W1[H + j] += x[1] * d1[j]; }
    }
    loss /= idx.length;
    if (wd) ['W1', 'W2', 'W3'].forEach(function (n) { for (var q = 0; q < P[n].length; q++) { G[n][q] += wd * P[n][q]; loss += 0.5 * wd * P[n][q] * P[n][q]; } });
    return { loss: loss, G: G };
  };
  C.MLP_KEYS = ['W1', 'b1', 'W2', 'b2', 'W3', 'b3'];
  C.gradNorm = function (G) { var s = 0; C.MLP_KEYS.forEach(function (n) { G[n].forEach(function (g) { s += g * g; }); }); return Math.sqrt(s); };
  // one optimizer step on all tensors; opt: 'sgd' | 'momentum' | 'adam'; st holds state
  C.mlpStep = function (P, G, opt, lr, st, clip) {
    var gn = C.gradNorm(G), sc = clip && gn > clip ? clip / gn : 1;
    st.t = (st.t || 0) + 1;
    C.MLP_KEYS.forEach(function (n) {
      if (!st[n]) st[n] = { m: new Array(P[n].length).fill(0), v: new Array(P[n].length).fill(0) };
      var S = st[n];
      for (var q = 0; q < P[n].length; q++) {
        var g = G[n][q] * sc;
        if (opt === 'sgd') P[n][q] -= lr * g;
        else if (opt === 'momentum') { S.m[q] = 0.9 * S.m[q] + g; P[n][q] -= lr * S.m[q]; }
        else { S.m[q] = 0.9 * S.m[q] + 0.1 * g; S.v[q] = 0.999 * S.v[q] + 0.001 * g * g; P[n][q] -= lr * (S.m[q] / (1 - Math.pow(0.9, st.t))) / (Math.sqrt(S.v[q] / (1 - Math.pow(0.999, st.t))) + 1e-8); }
      }
    });
    return gn;
  };
  C.mlpAccuracy = function (P, data) { var c = 0; for (var i = 0; i < data.X.length; i++) c += ((C.mlpForward(P, data.X[i]).p > 0.5 ? 1 : 0) === data.Y[i]) ? 1 : 0; return c / data.X.length; };

  // ============================================================ Ch 4 — optimizers on 2-D surfaces
  C.SURFACES = {
    ravine: { name: 'Ill-conditioned ravine', dom: [-3.2, 3.2, -2.4, 2.4], start: [-2.8, 1.6], min: [0, 0],
      f: function (x, y) { var u = 0.8 * x + 0.6 * y, v = -0.6 * x + 0.8 * y; return 0.5 * (0.6 * u * u + 30 * v * v) / 10; },
      g: function (x, y) { var u = 0.8 * x + 0.6 * y, v = -0.6 * x + 0.8 * y, gu = 0.6 * u / 10, gv = 30 * v / 10; return [0.8 * gu - 0.6 * gv, 0.6 * gu + 0.8 * gv]; },
      lr: { sgd: 0.5, momentum: 0.03, nesterov: 0.03, adagrad: 1.5, rmsprop: 0.1, adam: 0.25, lion: 0.06 } },
    rosenbrock: { name: 'Rosenbrock banana', dom: [-2, 2, -1, 3], start: [-1.2, 1], min: [1, 1],
      f: function (x, y) { return ((1 - x) * (1 - x) + 100 * (y - x * x) * (y - x * x)) / 100; },
      g: function (x, y) { return [(-2 * (1 - x) - 400 * x * (y - x * x)) / 100, 200 * (y - x * x) / 100]; },
      lr: { sgd: 0.21, momentum: 0.165, nesterov: 0.11, adagrad: 0.4, rmsprop: 0.035, adam: 0.3, lion: 0.011 } },
    saddle: { name: 'Saddle point', dom: [-2.5, 2.5, -2.2, 2.2], start: [-2.3, 0.02], min: [0, 1.41421356],
      f: function (x, y) { return 0.5 * x * x - 0.5 * y * y + 0.125 * y * y * y * y + 0.3; },
      g: function (x, y) { return [x, -y + 0.5 * y * y * y]; },
      lr: { sgd: 0.03, momentum: 0.004, nesterov: 0.004, adagrad: 0.2, rmsprop: 0.015, adam: 0.03, lion: 0.04 } },
    beale: { name: 'Beale (flat plateau)', dom: [-4.5, 4.5, -4.5, 4.5], start: [4, 4], min: [3, 0.5],
      f: function (x, y) { var a = 1.5 - x + x * y, b = 2.25 - x + x * y * y, c = 2.625 - x + x * y * y * y; return Math.log1p(a * a + b * b + c * c); },
      g: function (x, y) {
        var a = 1.5 - x + x * y, b = 2.25 - x + x * y * y, c = 2.625 - x + x * y * y * y, F = a * a + b * b + c * c;
        var gx = 2 * a * (y - 1) + 2 * b * (y * y - 1) + 2 * c * (y * y * y - 1), gy = 2 * a * x + 4 * b * x * y + 6 * c * x * y * y;
        return [gx / (1 + F), gy / (1 + F)];
      },
      lr: { sgd: 0.028, momentum: 0.0056, nesterov: 0.0056, adagrad: 0.28, rmsprop: 0.018, adam: 0.035, lion: 0.088 } },
    himmelblau: { name: 'Himmelblau (four minima)', dom: [-5, 5, -5, 5], start: [-0.3, -0.9], min: [3, 2], mins: [[3, 2], [-2.805118, 3.131312], [-3.77931, -3.283186], [3.584428, -1.848126]],
      f: function (x, y) { var a = x * x + y - 11, b = x + y * y - 7; return Math.log1p(a * a + b * b); },
      g: function (x, y) { var a = x * x + y - 11, b = x + y * y - 7, F = a * a + b * b; return [(4 * a * x + 2 * b) / (1 + F), (2 * a + 4 * b * y) / (1 + F)]; },
      lr: { sgd: 0.1, momentum: 0.015, nesterov: 0.01, adagrad: 0.08, rmsprop: 0.008, adam: 0.013, lion: 0.02 } }
  };
  C.OPTS = {
    sgd: { name: 'SGD', col: 'c4' }, momentum: { name: 'Momentum', col: 'c1' }, nesterov: { name: 'Nesterov', col: 'c6' },
    adagrad: { name: 'AdaGrad', col: 'c3' }, rmsprop: { name: 'RMSProp', col: 'c2' }, adam: { name: 'Adam', col: 'c5' }, lion: { name: 'Lion (sign)', col: 'acc' }
  };
  // one update; st carries the optimizer state for this trajectory
  C.optStep = function (name, st, g, lr) {
    var i, d = [0, 0];
    st.t = (st.t || 0) + 1;
    if (!st.m) { st.m = [0, 0]; st.v = [0, 0]; }
    for (i = 0; i < 2; i++) {
      var gi = g[i];
      switch (name) {
        case 'sgd': d[i] = -lr * gi; break;
        case 'momentum': st.m[i] = 0.9 * st.m[i] + gi; d[i] = -lr * st.m[i]; break;
        case 'nesterov': st.m[i] = 0.9 * st.m[i] + gi; d[i] = -lr * (gi + 0.9 * st.m[i]); break;
        case 'adagrad': st.v[i] += gi * gi; d[i] = -lr * gi / (Math.sqrt(st.v[i]) + 1e-8); break;
        case 'rmsprop': st.v[i] = 0.99 * st.v[i] + 0.01 * gi * gi; d[i] = -lr * gi / (Math.sqrt(st.v[i]) + 1e-8); break;
        case 'adam':
          st.m[i] = 0.9 * st.m[i] + 0.1 * gi; st.v[i] = 0.999 * st.v[i] + 0.001 * gi * gi;
          var mh = st.m[i] / (1 - Math.pow(0.9, st.t)), vh = st.v[i] / (1 - Math.pow(0.999, st.t));
          d[i] = -lr * mh / (Math.sqrt(vh) + 1e-8); break;
        case 'lion':
          var c = 0.9 * st.m[i] + 0.1 * gi; d[i] = -lr * (c > 0 ? 1 : c < 0 ? -1 : 0);
          st.m[i] = 0.99 * st.m[i] + 0.01 * gi; break;
      }
    }
    return d;
  };
  // run one optimizer for n steps; noise = std of Gaussian gradient noise (minibatch stand-in)
  C.race = function (surf, opt, n, lrMult, noise, seed) {
    var S = C.SURFACES[surf], lr = S.lr[opt] * (lrMult || 1), r = C.rng(seed || 7), st = {};
    var x = S.start[0], y = S.start[1], path = [[x, y, S.f(x, y)]];
    var D = S.dom, span = Math.max(D[1] - D[0], D[3] - D[2]);
    for (var k = 0; k < n; k++) {
      var g = S.g(x, y);
      if (noise) { g[0] += noise * C.gauss(r); g[1] += noise * C.gauss(r); }
      var d = C.optStep(opt, st, g, lr);
      x += d[0]; y += d[1];
      if (!isFinite(x) || !isFinite(y) || Math.abs(x) > 20 * span || Math.abs(y) > 20 * span) { path.push([x, y, Infinity]); path.diverged = true; break; }
      path.push([x, y, S.f(x, y)]);
    }
    return path;
  };
  C.distToMin = function (surf, p) { var S = C.SURFACES[surf], ms = S.mins || [S.min], d = Infinity; ms.forEach(function (m) { d = Math.min(d, Math.hypot(p[0] - m[0], p[1] - m[1])); }); return d; };

  // ============================================================ Ch 5 — learning-rate schedules
  // cfg: { peak, min, warmup, total, decay (WSD decay fraction), every, gamma }
  C.lrAt = function (kind, s, c) {
    var peak = c.peak, mn = c.min === undefined ? 0 : c.min, w = c.warmup || 0, T = c.total;
    if (kind === 'onecycle') { // PyTorch OneCycleLR defaults: pct_start .3, div 25, final_div 1e4, cosine
      var p0 = 0.3 * T, lo = peak / 25, fin = lo / 1e4;
      if (s <= p0) return lo + (peak - lo) * 0.5 * (1 - Math.cos(Math.PI * s / p0));
      return fin + (peak - fin) * 0.5 * (1 + Math.cos(Math.PI * Math.min(1, (s - p0) / (T - p0))));
    }
    if (s < w) return peak * (s + 1) / w;
    var u = Math.min(1, (s - w) / Math.max(1, T - w));
    switch (kind) {
      case 'constant': return peak;
      case 'linear': return mn + (peak - mn) * (1 - u);
      case 'cosine': return mn + (peak - mn) * 0.5 * (1 + Math.cos(Math.PI * u));
      case 'step': return peak * Math.pow(c.gamma || 0.1, Math.floor((s - w) / (c.every || Math.max(1, Math.floor((T - w) / 3)))));
      case 'invsqrt': return peak * Math.sqrt(Math.max(1, w)) / Math.sqrt(Math.max(s, w, 1));
      case 'wsd': {
        var dStart = T - Math.round((c.decay || 0.2) * T);
        if (s < dStart) return peak;
        var v = Math.min(1, (s - dStart) / Math.max(1, T - dStart));
        return mn + (peak - mn) * (1 - Math.sqrt(v)); // 1-sqrt cooldown
      }
    }
    return peak;
  };
  C.schedule = function (kind, c, n) { n = n || 200; var out = []; for (var i = 0; i <= n; i++) { var s = Math.round(i * c.total / n); out.push([s, C.lrAt(kind, s, c)]); } return out; };
  C.lrArea = function (kind, c) { var a = 0; for (var s = 0; s < c.total; s++) a += C.lrAt(kind, s, c); return a; };

  // ============================================================ Ch 6 — activation statistics through depth
  // init: 'small' (std .01) | 'xavier' (1/sqrt n) | 'kaiming' (sqrt(2/n)) | 'large' (std 1)
  C.actStats = function (depth, width, init, act, resid, seed) {
    var r = C.rng(seed || 3), B = 64, n = width, L, i, j, k;
    var std = init === 'small' ? 0.01 : init === 'xavier' ? Math.sqrt(1 / n) : init === 'kaiming' ? Math.sqrt(2 / n) : 1;
    var x = new Float64Array(B * n); for (i = 0; i < x.length; i++) x[i] = C.gauss(r);
    var stds = [], dead = [];
    var f = act === 'tanh' ? Math.tanh : act === 'linear' ? function (z) { return z; } : function (z) { return z > 0 ? z : 0; };
    var alpha = resid ? 1 / Math.sqrt(depth) : 0;
    for (L = 0; L < depth; L++) {
      var W = new Float64Array(n * n); for (i = 0; i < W.length; i++) W[i] = std * C.gauss(r);
      var y = new Float64Array(B * n), zero = 0;
      for (k = 0; k < B; k++) for (j = 0; j < n; j++) {
        var s = 0; for (i = 0; i < n; i++) s += x[k * n + i] * W[i * n + j];
        var a = f(s); if (a === 0 && act === 'relu') zero++;
        y[k * n + j] = resid ? x[k * n + j] + alpha * a : a;
      }
      var m = 0, v = 0; for (i = 0; i < y.length; i++) m += y[i]; m /= y.length; for (i = 0; i < y.length; i++) v += (y[i] - m) * (y[i] - m);
      stds.push(Math.sqrt(v / y.length)); dead.push(zero / y.length); x = y;
    }
    return { stds: stds, dead: dead };
  };

  // ============================================================ Ch 8 — critical batch size (McCandlish et al. 2018)
  C.batchTradeoff = function (B, Bnoise, Smin) { var S = Smin * (1 + Bnoise / B), E = Smin * Bnoise * (1 + B / Bnoise); return { steps: S, examples: E, stepsRel: S / Smin, examplesRel: E / (Smin * Bnoise) }; };

  // ============================================================ Ch 11 — floating-point ranges and loss scaling
  C.FORMATS = {
    fp32: { name: 'FP32', e: 8, m: 23, max: 3.4028234663852886e38, minN: Math.pow(2, -126), minS: Math.pow(2, -149) },
    tf32: { name: 'TF32', e: 8, m: 10, max: 3.40116e38, minN: Math.pow(2, -126), minS: Math.pow(2, -136) },
    bf16: { name: 'BF16', e: 8, m: 7, max: 3.3895313892515355e38, minN: Math.pow(2, -126), minS: Math.pow(2, -133) },
    fp16: { name: 'FP16', e: 5, m: 10, max: 65504, minN: Math.pow(2, -14), minS: Math.pow(2, -24) },
    e4m3: { name: 'FP8 E4M3', e: 4, m: 3, max: 448, minN: Math.pow(2, -6), minS: Math.pow(2, -9) },
    e5m2: { name: 'FP8 E5M2', e: 5, m: 2, max: 57344, minN: Math.pow(2, -14), minS: Math.pow(2, -16) },
    e2m1: { name: 'FP4 E2M1', e: 2, m: 1, max: 6, minN: 1, minS: 0.5 }
  };
  // gradients with log2|g| ~ Normal(mu, sigma), multiplied by `scale` (a power of two).
  // Values below half the smallest subnormal flush to zero; above max overflow (inf → step skipped).
  C.lossScaleStats = function (mu, sigma, scale, fmt) {
    var F = C.FORMATS[fmt], sh = Math.log2(scale), z = function (v) { return (Math.log2(v) - (mu + sh)) / sigma; };
    var under = C.ncdf(z(F.minS / 2)), sub = C.ncdf(z(F.minN)) - under, over = 1 - C.ncdf(z(F.max));
    return { underflow: under, subnormal: sub, overflow: over, normal: 1 - under - sub - over };
  };
  // round x to the nearest value of a minifloat (ebits, mbits), IEEE-style bias, saturating at fmt max (no inf)
  C.roundMini = function (x, ebits, mbits, maxv) {
    if (x === 0 || !isFinite(x)) return x;
    var sgn = x < 0 ? -1 : 1, a = Math.abs(x), bias = Math.pow(2, ebits - 1) - 1;
    if (a >= maxv) return sgn * maxv;
    var e = Math.floor(Math.log2(a)); if (e < 1 - bias) e = 1 - bias;
    var q = Math.pow(2, e - mbits), v = a / q, f = Math.floor(v), d = v - f;
    var r = d > 0.5 || (d === 0.5 && (f % 2 === 1)) ? f + 1 : f;
    return sgn * Math.min(r * q, maxv);
  };
  C.qFormat = function (x, fmt) {
    if (fmt === 'e4m3') return C.roundMini(x, 4, 3, 448);
    if (fmt === 'e5m2') return C.roundMini(x, 5, 2, 57344);
    if (fmt === 'e2m1') return C.roundMini(x, 2, 1, 6);
    if (fmt === 'bf16') { var b = new Float32Array([x]), u = new Uint32Array(b.buffer); var lsb = (u[0] >>> 16) & 1; u[0] = (u[0] + 0x7FFF + lsb) & 0xFFFF0000; return b[0]; }
    if (fmt === 'fp16') return C.roundMini(x, 5, 10, 65504);
    return Math.fround(x);
  };

  // ============================================================ Ch 12/17/21 — training memory model
  C.MODELS = {
    gpt2:   { name: 'GPT-2 small (124 M)', N: 0.124e9, L: 12, h: 768, a: 12, V: 50257 },
    llama1b: { name: 'Llama-3.2-1B', N: 1.24e9, L: 16, h: 2048, a: 32, V: 128256 },
    llama8b: { name: 'Llama-3.1-8B', N: 8.03e9, L: 32, h: 4096, a: 32, V: 128256 },
    llama70b: { name: 'Llama-3.1-70B', N: 70.6e9, L: 80, h: 8192, a: 64, V: 128256 },
    llama405b: { name: 'Llama-3.1-405B', N: 405.9e9, L: 126, h: 16384, a: 128, V: 128256 }
  };
  C.GPUS = {
    a100: { name: 'A100 80GB', mem: 80, bf16: 312, fp8: null, nvl: 300 },
    h100: { name: 'H100 SXM 80GB', mem: 80, bf16: 989, fp8: 1979, nvl: 450 },
    h200: { name: 'H200 141GB', mem: 141, bf16: 989, fp8: 1979, nvl: 450 },
    b200: { name: 'B200 180GB', mem: 180, bf16: 2250, fp8: 4500, nvl: 900 },
    b300: { name: 'B300 288GB', mem: 288, bf16: 2250, fp8: 4500, nvl: 900 },
    mi300x: { name: 'MI300X 192GB', mem: 192, bf16: 1307, fp8: 2615, nvl: 448 },
    mi355x: { name: 'MI355X 288GB', mem: 288, bf16: 2500, fp8: 5000, nvl: 538 },
    tpuv5p: { name: 'TPU v5p 95GB', mem: 95, bf16: 459, fp8: null, nvl: null },
    ironwood: { name: 'TPU v7 Ironwood 192GB', mem: 192, bf16: 2307, fp8: 4614, nvl: 600 }
  };
  C.OPT_BYTES = { adamw: 12, adamw8: 6, sgdm: 8, sgd: 4, muon: 8, adafactor: 4.1 }; // master FP32 (4) + states
  // cfg: { model or N,L,h,a,V ; s, b (micro-batch) ; wBytes, gBytes ; opt ; zero (0-3) ; dp, tp, pp, cp ; ckpt: 'none'|'selective'|'full' ; flash (bool) ; sp (bool) ; m (microbatches) }
  C.memory = function (c) {
    var M = c.model ? C.MODELS[c.model] : c, N = M.N, L = M.L, h = M.h, a = M.a, V = M.V;
    var s = c.s, b = c.b, tp = c.tp || 1, pp = c.pp || 1, dp = c.dp || 1, cp = c.cp || 1, z = c.zero || 0;
    var shard = N / (tp * pp);
    var wB = c.wBytes === undefined ? 2 : c.wBytes, gB = c.gBytes === undefined ? 2 : c.gBytes, oB = C.OPT_BYTES[c.opt || 'adamw'];
    var weights = shard * wB / (z >= 3 ? dp : 1);
    var grads = shard * gB / (z >= 2 ? dp : 1);
    var optim = shard * oB / (z >= 1 ? dp : 1);
    var sl = s / cp; // tokens per GPU along the sequence
    var attnTerm = c.flash === false ? 5 * a * sl / h : 0;
    var perLayer;
    if (c.ckpt === 'full') perLayer = 2 * sl * b * h / (c.sp === false ? 1 : tp);
    else if (c.ckpt === 'selective') perLayer = sl * b * h * (c.sp === false ? (10 + 24 / tp) : 34 / tp);
    else perLayer = sl * b * h * ((c.sp === false ? (10 + 24 / tp) : 34 / tp) + attnTerm / tp);
    var layersHere = L / pp, inflight = Math.min(pp, c.m || pp); // 1F1B: stage 0 holds pp microbatches
    var acts = perLayer * layersHere * inflight;
    if (c.ckpt === 'full') acts += sl * b * h * 34 / tp; // one layer re-materialised during its backward
    var logits = (pp > 1 ? 0 : 1) * sl * b * V * 4 / tp; // fp32 logits on the last stage (shown for pp = 1)
    if (pp > 1 && c.lastStage) logits = sl * b * V * 4 / tp;
    var total = weights + grads + optim + acts + logits;
    return { weights: weights, grads: grads, optim: optim, acts: acts, logits: logits, total: total, perLayerAct: perLayer };
  };

  // ============================================================ Ch 13 — FLOPs and MFU
  C.flopsPerToken = function (N, L, h, s) { return 6 * N + 12 * L * h * s; }; // training: fwd+bwd, PaLM appendix B
  C.mfu = function (tokPerSecPerGpu, N, L, h, s, peakTF) { return tokPerSecPerGpu * C.flopsPerToken(N, L, h, s) / (peakTF * 1e12); };
  C.trainDays = function (N, D, gpus, peakTF, mfu) { return 6 * N * D / (gpus * peakTF * 1e12 * mfu) / 86400; };

  // ============================================================ Ch 15 — collectives
  // ring all-reduce of M bytes on n ranks, link bandwidth B (bytes/s, per direction), latency alpha (s)
  C.ringAllReduce = function (M, n, B, alpha) { return 2 * (n - 1) * (alpha + M / (n * B)); };
  C.treeAllReduce = function (M, n, B, alpha) { return 2 * Math.ceil(Math.log2(n)) * alpha + 2 * M / B; }; // idealised pipelined double tree
  C.busBw = function (M, n, t) { return M / t * 2 * (n - 1) / n; };
  // per-rank bytes sent for each collective on n ranks, M = full buffer size
  C.collBytes = function (op, M, n) {
    switch (op) { case 'allreduce': return 2 * (n - 1) / n * M; case 'reducescatter': case 'allgather': return (n - 1) / n * M;
      case 'alltoall': return (n - 1) / n * M; case 'broadcast': return M; } return 0;
  };
  // the state of every chunk after `step` steps of ring all-reduce (n ranks, n chunks)
  // returns state[r][c] = set of contributing ranks (as bitmask) held by rank r for chunk c
  C.ringState = function (n, step) {
    var st = [], r, c, k;
    for (r = 0; r < n; r++) { st.push([]); for (c = 0; c < n; c++) st[r].push(1 << r); }
    for (k = 0; k < Math.min(step, 2 * (n - 1)); k++) {
      var nxt = st.map(function (row) { return row.slice(); });
      for (r = 0; r < n; r++) {
        var to = (r + 1) % n;
        if (k < n - 1) { c = ((r - k) % n + n) % n; nxt[to][c] = st[to][c] | st[r][c]; }
        else { var kk = k - (n - 1); c = ((r + 1 - kk) % n + n) % n; nxt[to][c] = st[r][c]; }
      }
      st = nxt;
    }
    return st;
  };

  // ============================================================ Ch 19 — pipeline schedules
  // kinds: gpipe | 1f1b | interleaved (v chunks) | zb (zero-bubble H1-style greedy, B split into B + W)
  // times: tf (forward), tb (backward = input+weight grad), for zb tb is split equally into B and W.
  C.pipeline = function (kind, p, m, v, tf, tb) {
    v = kind === 'interleaved' ? (v || 2) : 1; tf = tf || 1; tb = tb || 2;
    var ops = [], d, i;
    var key = function (t, mb, vs) { return t + ':' + mb + ':' + vs; };
    var orders = [];
    for (d = 0; d < p; d++) orders.push([]);
    if (kind === 'gpipe') {
      for (d = 0; d < p; d++) { for (i = 0; i < m; i++) orders[d].push(['F', i, d]); for (i = 0; i < m; i++) orders[d].push(['B', i, d]); }
    } else if (kind === '1f1b') {
      for (d = 0; d < p; d++) {
        var warm = Math.min(p - d - 1, m), f = 0, b = 0;
        for (i = 0; i < warm; i++) orders[d].push(['F', f++, d]);
        while (f < m) { orders[d].push(['F', f++, d]); orders[d].push(['B', b++, d]); }
        while (b < m) orders[d].push(['B', b++, d]);
      }
    } else if (kind === 'interleaved') {
      var total = m * v;
      var fId = function (k) { var g = Math.floor(k / (p * v)), ch = Math.floor(k / p) % v; return [g * p + k % p, ch]; };
      var bId = function (k) { var g = Math.floor(k / (p * v)), ch = v - 1 - Math.floor(k / p) % v; return [g * p + k % p, ch]; };
      for (d = 0; d < p; d++) {
        var w2 = Math.min((p - d - 1) * 2 + (v - 1) * p, total), fk = 0, bk = 0, q;
        for (i = 0; i < w2; i++) { q = fId(fk++); orders[d].push(['F', q[0], q[1] * p + d]); }
        while (fk < total) { q = fId(fk++); orders[d].push(['F', q[0], q[1] * p + d]); q = bId(bk++); orders[d].push(['B', q[0], q[1] * p + d]); }
        while (bk < total) { q = bId(bk++); orders[d].push(['B', q[0], q[1] * p + d]); }
      }
    }
    var VS = p * v, dur = { F: tf / v, B: tb / v, W: 0 }, end = {}, busy = [];
    for (d = 0; d < p; d++) busy.push(0);
    var depOf = function (t, mb, vs) {
      if (t === 'F') return vs > 0 ? [key('F', mb, vs - 1)] : [];
      if (t === 'B') return vs < VS - 1 ? [key('B', mb, vs + 1), key('F', mb, vs)] : [key('F', mb, vs)];
      if (t === 'W') return [key('B', mb, vs)];
      return [];
    };
    if (kind !== 'zb') {
      var ptr = []; for (d = 0; d < p; d++) ptr.push(0);
      var left = 0; for (d = 0; d < p; d++) left += orders[d].length;
      var guard = 0;
      while (left > 0 && guard++ < 100000) {
        var progressed = false;
        for (d = 0; d < p; d++) {
          if (ptr[d] >= orders[d].length) continue;
          var o = orders[d][ptr[d]], deps = depOf(o[0], o[1], o[2]), ready = 0, ok = true;
          for (i = 0; i < deps.length; i++) { if (end[deps[i]] === undefined) { ok = false; break; } ready = Math.max(ready, end[deps[i]]); }
          if (!ok) continue;
          var st = Math.max(busy[d], ready), du = dur[o[0]];
          end[key(o[0], o[1], o[2])] = st + du; busy[d] = st + du;
          ops.push({ d: d, t: o[0], mb: o[1], vs: o[2], s: st, e: st + du }); ptr[d]++; left--; progressed = true;
        }
        if (!progressed) break;
      }
    } else {
      // zero-bubble (ZB-H1 flavour): B = input-grad, W = weight-grad, each tb/2; priority B > F (within the 1F1B in-flight limit) > W
      dur = { F: tf, B: tb / 2, W: tb / 2 };
      var nf = [], nb = [], wq = [], infl = [], doneOps = 0, totalOps = 3 * m * p;
      for (d = 0; d < p; d++) { nf.push(0); nb.push(0); wq.push([]); infl.push(0); }
      var g2 = 0;
      while (doneOps < totalOps && g2++ < 100000) {
        // pick the device that can start something earliest
        var best = null;
        for (d = 0; d < p; d++) {
          var cands = [];
          if (nb[d] < m && end[key('F', nb[d], d)] !== undefined && (d === p - 1 || end[key('B', nb[d], d + 1)] !== undefined)) {
            var rb = Math.max(end[key('F', nb[d], d)], d === p - 1 ? 0 : end[key('B', nb[d], d + 1)]);
            cands.push({ t: 'B', mb: nb[d], r: rb, pr: 0 });
          }
          if (nf[d] < m && infl[d] < p - d && (d === 0 || end[key('F', nf[d], d - 1)] !== undefined)) {
            cands.push({ t: 'F', mb: nf[d], r: d === 0 ? 0 : end[key('F', nf[d], d - 1)], pr: 1 });
          }
          if (wq[d].length) cands.push({ t: 'W', mb: wq[d][0], r: end[key('B', wq[d][0], d)], pr: 2 });
          for (i = 0; i < cands.length; i++) {
            var cs = Math.max(busy[d], cands[i].r); cands[i].st = cs;
          }
          cands.sort(function (x, y) { return (x.st - y.st) || (x.pr - y.pr); });
          // prefer higher priority if it can start no later than a lower-priority op would finish
          var pick = null;
          for (i = 0; i < cands.length; i++) { if (!pick || (cands[i].pr < pick.pr && cands[i].st <= pick.st + 1e-9)) pick = cands[i]; }
          if (pick && (!best || pick.st < best.st - 1e-9 || (Math.abs(pick.st - best.st) < 1e-9 && pick.pr < best.pr))) best = { d: d, c: pick, st: pick.st };
        }
        if (!best) break;
        var c2 = best.c, dd = best.d, du2 = dur[c2.t];
        end[key(c2.t, c2.mb, dd)] = best.st + du2; busy[dd] = best.st + du2;
        ops.push({ d: dd, t: c2.t, mb: c2.mb, vs: dd, s: best.st, e: best.st + du2 });
        if (c2.t === 'F') { nf[dd]++; infl[dd]++; } else if (c2.t === 'B') { nb[dd]++; wq[dd].push(c2.mb); } else { wq[dd].shift(); infl[dd]--; }
        doneOps++;
      }
    }
    var span = 0, work = 0; ops.forEach(function (o) { span = Math.max(span, o.e); work += o.e - o.s; });
    // peak in-flight microbatches per device (F done, last backward piece not yet done)
    var peak = [];
    for (d = 0; d < p; d++) {
      var ev = [];
      ops.forEach(function (o) {
        if (o.d !== d) return;
        if (o.t === 'F') ev.push([o.e, 1]);
        if ((kind === 'zb' && o.t === 'W') || (kind !== 'zb' && o.t === 'B')) ev.push([o.e, -1]);
      });
      ev.sort(function (x, y) { return x[0] - y[0] || x[1] - y[1]; });
      var cur = 0, mx = 0; ev.forEach(function (e) { cur += e[1]; mx = Math.max(mx, cur); });
      peak.push(mx / v); // in units of a full-stage microbatch of activations
    }
    return { ops: ops, span: span, bubble: 1 - work / (p * span), peak: peak, ideal: m * (tf + tb) };
  };
  C.bubbleFormula = function (kind, p, m, v) { if (kind === 'interleaved') return ((p - 1) / v) / (m + (p - 1) / v); return (p - 1) / (m + p - 1); };

  // ============================================================ Ch 21 — parallelism planner
  C.plan = function (c) {
    var M = C.MODELS[c.model], G = c.gpus, tp = c.tp, pp = c.pp, cp = c.cp || 1, dp = G / (tp * pp * cp);
    var issues = [];
    if (dp !== Math.floor(dp) || dp < 1) issues.push('GPUs must be divisible by TP × PP × CP');
    dp = Math.max(1, Math.floor(dp));
    if (tp > (c.perNode || 8)) issues.push('TP spans nodes: its all-reduces leave NVLink');
    if (M.a % tp) issues.push('attention heads (' + M.a + ') not divisible by TP');
    if (M.L % pp) issues.push('layers (' + M.L + ') not divisible by PP');
    var seqs = c.batchTokens / c.s, m = Math.max(1, Math.floor(seqs / (dp * c.b)));
    if (seqs / (dp * c.b) < 1) issues.push('global batch too small for this DP × micro-batch');
    var mem = C.memory({ model: c.model, s: c.s, b: c.b, opt: c.opt, zero: c.zero, dp: dp * cp, tp: tp, pp: pp, cp: cp, ckpt: c.ckpt, m: m, flash: true });
    var gpu = C.GPUS[c.gpu];
    var fits = mem.total <= gpu.mem * 1e9 * 0.92;
    if (!fits) issues.push('does not fit: ' + C.fmtBytes(mem.total) + ' > ' + Math.round(gpu.mem * 0.92) + ' GB usable');
    var bubble = pp > 1 ? C.bubbleFormula('1f1b', pp, m) : 0;
    var tpBytes = tp > 1 ? 4 * M.L / pp * c.b * (c.s / cp) * M.h * 2 * m * 2 * (tp - 1) / tp : 0; // 4 AR per layer (fwd+bwd), ring factor
    var dpBytes = dp > 1 ? 2 * (dp - 1) / dp * (M.N / (tp * pp)) * 2 : 0;
    return { dp: dp, m: m, mem: mem, fits: fits, bubble: bubble, tpBytes: tpBytes, dpBytes: dpBytes, issues: issues };
  };

  // ============================================================ Ch 25 — scaling laws (Hoffmann et al. 2022, approach 3)
  C.CHIN = { hoffmann: { E: 1.69, A: 406.4, B: 410.7, a: 0.34, b: 0.28 }, epoch: { E: 1.8172, A: 482.01, B: 2085.43, a: 0.3478, b: 0.3658 } };
  C.chinLoss = function (N, D, fit) { var P = C.CHIN[fit || 'hoffmann']; return P.E + P.A / Math.pow(N, P.a) + P.B / Math.pow(D, P.b); };
  C.chinOpt = function (Cf, fit) {
    var P = C.CHIN[fit || 'hoffmann'], G = Math.pow(P.a * P.A / (P.b * P.B), 1 / (P.a + P.b));
    var N = G * Math.pow(Cf / 6, P.b / (P.a + P.b)), D = Cf / 6 / N;
    return { N: N, D: D, ratio: D / N, loss: C.chinLoss(N, D, fit) };
  };

  // ============================================================ Ch 26 — RoPE scaling
  C.ropeWavelengths = function (d, base) { var out = []; for (var i = 0; i < d / 2; i++) out.push(2 * Math.PI * Math.pow(base, 2 * i / d)); return out; };
  // returns per-pair scale applied to the frequency (1 = unchanged, 1/s = fully interpolated)
  C.ropeScale = function (method, d, base, s, Ltrain, alpha, beta) {
    var lam = C.ropeWavelengths(d, base), out = [];
    alpha = alpha || 1; beta = beta || 32;
    for (var i = 0; i < lam.length; i++) {
      if (method === 'none') out.push(1);
      else if (method === 'pi') out.push(1 / s);
      else if (method === 'ntk') { var b2 = base * Math.pow(s, d / (d - 2)); out.push(Math.pow(base, 2 * i / d) / Math.pow(b2, 2 * i / d)); }
      else if (method === 'yarn') {
        var rr = Ltrain / lam[i], g = rr < alpha ? 0 : rr > beta ? 1 : (rr - alpha) / (beta - alpha);
        out.push((1 - g) / s + g);
      }
    }
    return out;
  };
  C.yarnTemp = function (s) { return 0.1 * Math.log(s) + 1; };

  // ============================================================ Ch 28 — LoRA / QLoRA accounting
  C.LORA_MODELS = {
    llama8b: { name: 'Llama-3.1-8B', N: 8.03e9, L: 32, h: 4096, kv: 1024, ff: 14336 },
    llama70b: { name: 'Llama-3.1-70B', N: 70.6e9, L: 80, h: 8192, kv: 1024, ff: 28672 },
    qwen7b: { name: 'Qwen2.5-7B', N: 7.62e9, L: 28, h: 3584, kv: 512, ff: 18944 }
  };
  C.loraParams = function (model, r, targets) {
    var M = C.LORA_MODELS[model], sh = { q: [M.h, M.h], k: [M.h, M.kv], v: [M.h, M.kv], o: [M.h, M.h], gate: [M.h, M.ff], up: [M.h, M.ff], down: [M.ff, M.h] }, n = 0;
    targets.forEach(function (t) { var s = sh[t]; n += r * (s[0] + s[1]); });
    return n * M.L;
  };
  C.ftMemory = function (model, mode, r, targets) {
    var M = C.LORA_MODELS[model], P = C.loraParams(model, r, targets);
    if (mode === 'full') return { base: M.N * 2, train: M.N * (2 + 12), P: M.N };          // bf16 weights + bf16 grads + fp32 master/m/v
    if (mode === 'lora') return { base: M.N * 2, train: P * (2 + 2 + 12), P: P };
    return { base: M.N * 4.127 / 8, train: P * (2 + 2 + 12), P: P };                         // QLoRA: NF4 + double-quant ≈ 4.127 bits
  };

  // ============================================================ Ch 29 — preference losses on the reward margin
  // m = β-free log-ratio margin: [log πθ(yw)/πref(yw)] − [log πθ(yl)/πref(yl)]
  C.prefLoss = function (kind, m, beta, gamma, tau) {
    switch (kind) {
      case 'dpo': return -C.logsig(beta * m);
      case 'ipo': var t = m - 1 / (2 * tau); return t * t;
      case 'simpo': return -C.logsig(beta * m - gamma);
      case 'hinge': return Math.max(0, 1 - beta * m);
    }
  };
  C.prefGrad = function (kind, m, beta, gamma, tau) { // dL/dm
    switch (kind) {
      case 'dpo': return -beta * C.sigmoid(-beta * m);
      case 'ipo': return 2 * (m - 1 / (2 * tau));
      case 'simpo': return -beta * C.sigmoid(-(beta * m - gamma));
      case 'hinge': return beta * m < 1 ? -beta : 0;
    }
  };

  // ============================================================ Ch 30 — PPO clipping and group advantages
  C.ppoObj = function (r, A, epsLo, epsHi) { var c = Math.min(Math.max(r, 1 - epsLo), 1 + epsHi); return Math.min(r * A, c * A); };
  C.ppoGradActive = function (r, A, epsLo, epsHi) { return A >= 0 ? r < 1 + epsHi : r > 1 - epsLo; };
  C.groupAdv = function (rewards, mode) {
    var n = rewards.length, mu = 0, v = 0, i;
    for (i = 0; i < n; i++) mu += rewards[i]; mu /= n;
    for (i = 0; i < n; i++) v += (rewards[i] - mu) * (rewards[i] - mu);
    var sd = Math.sqrt(v / Math.max(1, n - 1));
    return rewards.map(function (x) { return mode === 'drgrpo' ? x - mu : (sd > 0 ? (x - mu) / (sd + 1e-6) : 0); });
  };
  // per-token weight on the policy-gradient term for sample i under each loss aggregation
  C.tokenWeights = function (adv, lens, mode, Lmax) {
    var tot = lens.reduce(function (s, x) { return s + x; }, 0), G = lens.length;
    return adv.map(function (a, i) {
      if (mode === 'grpo') return a / (G * lens[i]);           // mean over tokens, then over samples
      if (mode === 'dapo') return a / tot;                     // token-level mean over the group
      return a / (G * (Lmax || Math.max.apply(null, lens)));   // Dr. GRPO: constant normaliser
    });
  };

  // ============================================================ Ch 32 — fake quantization, STE, LSQ
  C.fakeQ = function (x, s, bits) { var qmax = Math.pow(2, bits - 1) - 1, qmin = -qmax - 1; return s * C.clamp(Math.round(x / s), qmin, qmax); };
  C.steGrad = function (x, s, bits, kind) {
    var qmax = Math.pow(2, bits - 1) - 1, qmin = -qmax - 1, v = x / s;
    if (kind === 'ste') return 1;
    return v >= qmin && v <= qmax ? 1 : 0; // clipped STE (also what LSQ/PACT pass to x)
  };
  C.lsqGradS = function (x, s, bits) { // d q / d s (Esser et al. 2020, eq. 3), before the gradient scale
    var qmax = Math.pow(2, bits - 1) - 1, qmin = -qmax - 1, v = x / s;
    if (v <= qmin) return qmin; if (v >= qmax) return qmax;
    return -v + Math.round(v);
  };
  C.sqnrGauss = function (bits, clipSigmas, n, seed) {
    var r = C.rng(seed || 5), s = clipSigmas / (Math.pow(2, bits - 1) - 1), es = 0, xs = 0;
    for (var i = 0; i < (n || 20000); i++) { var x = C.gauss(r), q = C.fakeQ(x, s, bits); es += (x - q) * (x - q); xs += x * x; }
    return 10 * Math.log10(xs / es);
  };
  // toy: one latent weight w, loss (q(w) - target)^2, trained with STE + SGD; shows oscillation across a rounding boundary
  C.steToy = function (target, s, lr, steps) {
    var w = 0, out = [];
    for (var k = 0; k < steps; k++) { var q = s * Math.round(w / s), g = 2 * (q - target); w -= lr * g; out.push([w, s * Math.round(w / s)]); }
    return out;
  };

  // ============================================================ Ch 33 — QAD toy: a quantized head vs its BF16 teacher
  C.qadToy = function (bits, seed, V, H) {
    V = V || 12; H = H || 48; var r = C.rng(seed || 11), i, j;
    var W = [], h = []; for (j = 0; j < H; j++) h.push(C.gauss(r));
    for (i = 0; i < V; i++) { var row = []; for (j = 0; j < H; j++) row.push(C.gauss(r) * (0.35 + 0.08 * i) / Math.sqrt(H) * 3); W.push(row); }
    var Wq = W.map(function (row) { var mx = 0; row.forEach(function (x) { mx = Math.max(mx, Math.abs(x)); }); var qm = Math.pow(2, bits - 1) - 1, s = mx / qm; return row.map(function (x) { return C.fakeQ(x, s, bits); }); });
    var mul = function (M) { return M.map(function (row) { var t = 0; for (var k = 0; k < H; k++) t += row[k] * h[k]; return t; }); };
    return { zt: mul(W), zs: mul(Wq) };
  };
  C.tv = function (p, q) { var s = 0; for (var i = 0; i < p.length; i++) s += Math.abs(p[i] - q[i]); return s / 2; };

  // ============================================================ Ch 34 — scaling granularity for FP8/FP4 GEMM inputs
  C.makeTensor = function (rows, cols, outlierCols, mag, seed) {
    var r = C.rng(seed || 21), X = new Float64Array(rows * cols), oc = {};
    for (var k = 0; k < outlierCols; k++) oc[Math.floor(r() * cols)] = 1;
    for (var i = 0; i < rows; i++) for (var j = 0; j < cols; j++) X[i * cols + j] = C.gauss(r) * (oc[j] ? mag : 1) * (1 + 0.5 * Math.sin(i * 0.37));
    return X;
  };
  // scheme: tensor | row | tile128 | block128 | mx32 | nv16 ; fmt: e4m3 | e2m1
  C.blockQuant = function (X, rows, cols, scheme, fmt) {
    var Q = new Float64Array(X.length), maxv = fmt === 'e2m1' ? 6 : 448;
    var groups = function (cb) {
      var i, j;
      if (scheme === 'tensor') { var all = []; for (i = 0; i < X.length; i++) all.push(i); cb(all); return; }
      if (scheme === 'row') { for (i = 0; i < rows; i++) { var g = []; for (j = 0; j < cols; j++) g.push(i * cols + j); cb(g); } return; }
      var bw = scheme === 'tile128' ? 128 : scheme === 'mx32' ? 32 : scheme === 'nv16' ? 16 : 128, bh = scheme === 'block128' ? 128 : 1;
      for (var i0 = 0; i0 < rows; i0 += bh) for (var j0 = 0; j0 < cols; j0 += bw) {
        var gg = []; for (i = i0; i < Math.min(rows, i0 + bh); i++) for (j = j0; j < Math.min(cols, j0 + bw); j++) gg.push(i * cols + j); cb(gg);
      }
    };
    groups(function (idx) {
      var amax = 0; idx.forEach(function (k) { amax = Math.max(amax, Math.abs(X[k])); });
      var s = amax / maxv || 1;
      if (scheme === 'mx32') s = Math.pow(2, Math.ceil(Math.log2(amax / maxv))) || 1;          // E8M0 power-of-two scale, rounded up
      if (scheme === 'nv16') s = C.roundMini(amax / maxv, 4, 3, 448) || 1;                        // FP8 E4M3 block scale
      idx.forEach(function (k) { Q[k] = C.qFormat(X[k] / s, fmt) * s; });
    });
    var es = 0, xs = 0; for (var i = 0; i < X.length; i++) { es += (X[i] - Q[i]) * (X[i] - Q[i]); xs += X[i] * X[i]; }
    return { sqnr: 10 * Math.log10(xs / es), relErr: Math.sqrt(es / xs) };
  };

  // ------------------------------------------------------------ Ch 40 — visual token budget
  // patches of patch×patch pixels; merge×merge neighbours folded into one token
  C.gridTokens = function (h, w, patch, merge) { var s = patch * (merge || 1); return Math.ceil(h / s) * Math.ceil(w / s); };
  // o: { mode: 'fixed' | 'native' | 'tiles', w, h, patch, merge, fixed (px), tile (px), maxTiles, maxPixels }
  C.imageTokens = function (o) {
    var patch = o.patch || 14, merge = o.merge || 1;
    if (o.mode === 'fixed') return C.gridTokens(o.fixed || 336, o.fixed || 336, patch, merge);
    if (o.mode === 'tiles') {
      var tile = o.tile || 448, cols = Math.max(1, Math.round(o.w / tile)), rows = Math.max(1, Math.round(o.h / tile)), mt = o.maxTiles || 12;
      while (cols * rows > mt) { if (cols >= rows) cols--; else rows--; }
      return (cols * rows + 1) * C.gridTokens(tile, tile, patch, merge);
    }
    var w = o.w, h = o.h;
    if (o.maxPixels && w * h > o.maxPixels) { var f = Math.sqrt(o.maxPixels / (w * h)); w = Math.floor(w * f); h = Math.floor(h * f); }
    return C.gridTokens(h, w, patch, merge);
  };
  // frames sampled from a video, `tmerge` consecutive frames merged into one
  C.videoTokens = function (frames, tmerge, perFrame) { return frames > 0 ? Math.ceil(frames / (tmerge || 1)) * perFrame : 0; };
  // training FLOPs ≈ 6·N per token for the LLM over all tokens; the encoder runs on merge² patches per visual token,
  // 6·N if it is trained, 2·N (forward only) if frozen
  C.vlmFlops = function (nLlm, nVit, visTokens, textTokens, merge, vitTrained) {
    var llm = 6 * nLlm * (visTokens + textTokens), vit = (vitTrained ? 6 : 2) * nVit * visTokens * (merge || 1) * (merge || 1);
    return { llm: llm, vit: vit, vitShare: vit / (llm + vit) };
  };

  // ------------------------------------------------------------ Ch 41 — pass@k, pass^k, error bars
  C.passAtK = function (n, c, k) { if (n - c < k) return 1; var q = 1; for (var i = 0; i < k; i++) q *= (n - c - i) / (n - i); return 1 - q; };
  C.passHatK = function (n, c, k) { if (c < k) return 0; var q = 1; for (var i = 0; i < k; i++) q *= (c - i) / (n - i); return q; };
  // tasks with success probability p ~ Beta(mean·conc, (1 − mean)·conc): expected pass@k and pass^k over tasks
  C.betaPass = function (mean, conc, k) {
    var a = mean * conc, b = (1 - mean) * conc, any = 1, all = 1;
    for (var i = 0; i < k; i++) { any *= (b + i) / (a + b + i); all *= (a + i) / (a + b + i); }
    return { at: 1 - any, hat: all };
  };
  // standard errors for pass@1 measured as the mean over N tasks of n trials each
  C.passSE = function (mean, conc, n, N) {
    var varP = mean * (1 - mean) / (conc + 1), within = mean * (1 - mean) - varP;
    return {
      tasks: Math.sqrt((varP + within / n) / N),          // over which tasks were drawn (the benchmark's own CI)
      paired: Math.sqrt(2 * within / (n * N))             // two agents on the same tasks: trial noise only
    };
  };

  return C;
});
