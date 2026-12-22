/* Training 101 — the labs. Each <div class="lab" data-lab="ID"></div> in a chapter is built here from
   the pure functions in tr-core.js (window.TC), which tools/test_labs.js checks in Node.
   Labs redraw on theme change; animated labs respect prefers-reduced-motion. */
(function () {
  'use strict';
  var C = window.TC; if (!C) return;
  var NS = 'http://www.w3.org/2000/svg';
  var REDUCED = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  function sv(tag, a, p) { var e = document.createElementNS(NS, tag); for (var k in a) if (a[k] !== undefined) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; }
  function el(tag, cls, html, p) { var e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; if (p) p.appendChild(e); return e; }
  function txt(p, x, y, s, cls, anchor, extra) { var t = sv('text', Object.assign({ x: x, y: y, 'class': cls || 'sv-ms', 'text-anchor': anchor || 'start' }, extra || {}), p); t.textContent = s; return t; }
  function cssv(n) { return getComputedStyle(document.documentElement).getPropertyValue('--' + n).trim(); }
  var _cx = document.createElement('canvas').getContext('2d');
  function rgb(c) { _cx.fillStyle = '#000'; _cx.fillStyle = c; var s = _cx.fillStyle; if (s[0] === '#') return [parseInt(s.slice(1, 3), 16), parseInt(s.slice(3, 5), 16), parseInt(s.slice(5, 7), 16)]; var m = s.match(/[\d.]+/g); return [+m[0], +m[1], +m[2]]; }
  function mix(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
  function rgbs(c, al) { return 'rgba(' + Math.round(c[0]) + ',' + Math.round(c[1]) + ',' + Math.round(c[2]) + ',' + (al === undefined ? 1 : al) + ')'; }
  function kcol(k) { return k === 'acc' ? 'var(--acc)' : 'var(--' + k + ')'; }
  function fmt(x, d) { if (!isFinite(x)) return '∞'; var a = Math.abs(x); if (a !== 0 && (a < 1e-3 || a >= 1e6)) return x.toExponential(d === undefined ? 1 : d); return x.toFixed(d === undefined ? (a < 1 ? 3 : a < 100 ? 2 : 0) : d); }
  function pct(x, d) { return (100 * x).toFixed(d === undefined ? 1 : d) + ' %'; }
  function sci(x) { var e = Math.floor(Math.log10(x)), m = x / Math.pow(10, e); return m.toFixed(m < 10 ? 2 : 1) + 'e' + e; }

  // ------------------------------------------------------------------ lab shell and controls
  var REG = {}, REDRAW = [];
  var TITLES = {
    playground: ['Train a network in your browser', 'A real two-hidden-layer MLP with hand-written backprop. Every frame runs a few optimizer steps on mini-batches; the background is the model’s prediction.'],
    optrace: ['Optimizer race', 'Seven optimizers start from the same point on the same surface. Each uses a learning rate tuned for that surface, scaled by the multiplier; noise stands in for minibatch gradients.'],
    lrsched: ['Schedule designer', 'Overlay schedules on one run. The area under the curve is the total distance budget the optimizer gets to spend.'],
    init: ['Activations through depth', 'A batch of 64 random inputs goes through a deep stack of random layers. The chart shows the standard deviation of the activations after each layer (log scale).'],
    batch: ['Critical batch size', 'Steps S and examples E needed to reach a fixed loss: S = S_min(1 + B_noise/B), E = E_min(1 + B/B_noise). Drag the batch size along the curve.'],
    precision: ['Loss scaling and the representable window', 'Gradients spread over many powers of two. Multiplying the loss by 2^k shifts the whole distribution right; the format decides what survives.'],
    memory: ['Training memory calculator', 'Bytes per GPU for one training step: weights, gradients, optimizer states (with FP32 master weights), activations for the in-flight micro-batches, and FP32 logits.'],
    mfu: ['FLOPs, MFU and days to train', 'Training FLOPs per token ≈ 6N + 12·L·h·s (the attention term). MFU compares achieved model FLOPs to the hardware peak.'],
    allreduce: ['Ring all-reduce, step by step', 'Each rank starts with its own gradient split into n chunks. Reduce-scatter (n−1 steps) sums one chunk per rank; all-gather (n−1 steps) shares the sums.'],
    pipeline: ['Pipeline schedule simulator', 'Each row is a pipeline stage (one GPU). F = forward, B = backward, W = weight-gradient (zero-bubble splits B). Grey is idle: the bubble.'],
    planner: ['N-D parallelism planner', 'Pick a model and a cluster, then a layout. DP is whatever is left: GPUs ÷ (TP × PP × CP).'],
    scaling: ['Compute-optimal planner', 'The Chinchilla loss surface L(N, D) = E + A/N^α + B/D^β along the iso-FLOP line 6ND = C. Move the model size off the optimum to see what over- or under-training costs.'],
    rope: ['RoPE context extension', 'Each pair of dimensions in a RoPE head rotates at its own frequency. Stretching the context by s means deciding, per frequency, how much to slow it down.'],
    lora: ['LoRA / QLoRA budget', 'Trainable parameters and memory (excluding activations) for fine-tuning in BF16 with AdamW.'],
    dpo: ['Preference losses on the margin', 'm = log-ratio margin of chosen over rejected, relative to the reference model. The loss and its gradient as functions of m.'],
    grpo: ['Group advantages and clipping', 'Sample a group of answers to one prompt, reward each 0 or 1, and turn rewards into advantages. Right: the clipped PPO objective as the probability ratio moves.'],
    kdtemp: ['Distillation temperature and the direction of KL', 'Left: a teacher’s softened distribution. Right: a one-mode student fitted to a two-mode teacher with forward KL (covers both modes) and reverse KL (picks one).'],
    ste: ['Fake quantization and the straight-through estimator', 'Left: the staircase the forward pass sees, and the identity the STE pretends it is. Right: SQNR against the clipping range.'],
    qad: ['QAD on a toy LM head', 'A 12-way output layer is quantized. The teacher (full precision) and student (quantized) next-token distributions for one hidden state.'],
    vistok: ['Visual token budget', 'One training sample of a vision-language model: images, video frames and text become one sequence. Patch size 14; the encoder has 0.6 B parameters.'],
    passk: ['pass@k, pass^k and the error bar', 'A benchmark whose tasks differ in difficulty (per-task success ~ Beta). Expected pass@k and pass^k as k grows, and the uncertainty of one evaluation run.'],
    fp8: ['Scaling granularity for FP8 / FP4', 'A 128×256 activation tensor with a few large outlier channels, quantized with one scale per tensor, per row, per 1×128 tile, per 128×128 block, per 32 (MXFP8) or per 16 (NVFP4).']
  };
  function shell(root, id) {
    var t = TITLES[id] || [id, ''];
    root.id = root.id || 'lab-' + id;
    root.innerHTML = '';
    var head = el('div', 'lab-head', '', root);
    el('span', 'lab-kind', 'lab', head); el('span', 'lab-title', root.getAttribute('data-title') || t[0], head); el('span', 'lab-desc', root.getAttribute('data-desc') || t[1], head);
    var body = el('div', 'lab-body', '', root);
    return { root: root, body: body, ctl: el('div', 'lab-ctl', '', body), stage: el('div', 'lab-stage', '', body), read: el('div', 'lab-read', '', body), note: el('div', 'lab-note', '', body) };
  }
  // slider: o = { k, min, max, step, v, log, f (formatter) }
  function slider(p, label, o, on) {
    var lab = el('label', '', '', p); el('span', 'lc-k', label, lab);
    var inp = el('input', '', undefined, lab); inp.type = 'range';
    var out = el('output', '', '', lab);
    var toV = function (u) { return o.log ? Math.pow(10, u) : u; }, toU = function (v) { return o.log ? Math.log10(v) : v; };
    inp.min = toU(o.min); inp.max = toU(o.max); inp.step = o.step || (o.log ? 0.01 : 1); inp.value = toU(o.v);
    inp.setAttribute('aria-label', label);
    var api = { get: function () { var v = toV(+inp.value); return o.snap ? o.snap(v) : v; }, set: function (v) { inp.value = toU(v); show(); }, input: inp };
    function show() { out.textContent = o.f ? o.f(api.get()) : fmt(api.get()); }
    inp.addEventListener('input', function () { show(); on && on(); });
    show(); return api;
  }
  function select(p, label, opts, v, on) {
    var lab = el('label', '', '', p); if (label) el('span', 'lc-k', label, lab);
    var s = el('select', '', '', lab); s.setAttribute('aria-label', label || 'option');
    opts.forEach(function (o) { var op = el('option', '', o[1], s); op.value = o[0]; });
    s.value = v; s.addEventListener('change', function () { on && on(); });
    return { get: function () { return s.value; }, set: function (x) { s.value = x; }, input: s };
  }
  function toggle(p, label, opts, v, on, multi) {
    var wrap = el('span', '', '', p); if (label) el('span', 'lc-k', label + ' ', wrap);
    var g = el('span', 'lab-tog', '', wrap), cur = multi ? (v || []).slice() : v;
    var btns = opts.map(function (o) {
      var b = el('button', '', o[1], g); b.type = 'button'; b.setAttribute('data-v', o[0]);
      b.addEventListener('click', function () {
        if (multi) { var i = cur.indexOf(o[0]); if (i >= 0) { if (cur.length > 1) cur.splice(i, 1); } else cur.push(o[0]); } else cur = o[0];
        paint(); on && on();
      });
      return b;
    });
    function paint() { btns.forEach(function (b) { var x = b.getAttribute('data-v'); b.setAttribute('aria-pressed', String(multi ? cur.indexOf(x) >= 0 : cur === x)); }); }
    paint();
    return { get: function () { return multi ? cur.slice() : cur; }, set: function (x) { cur = x; paint(); } };
  }
  function chips(p, opts, on) { // opts: [id, label, colorKey, checked]
    var st = {};
    opts.forEach(function (o) {
      var lab = el('label', 'lab-chk', '', p); lab.style.setProperty('--k', kcol(o[2]));
      var c = el('input', '', undefined, lab); c.type = 'checkbox'; c.checked = o[3] !== false; st[o[0]] = c.checked;
      el('i', '', '', lab); el('span', '', o[1], lab);
      c.addEventListener('change', function () { st[o[0]] = c.checked; on && on(); });
    });
    return { get: function () { return Object.keys(st).filter(function (k) { return st[k]; }); } };
  }
  function button(p, label, on, primary) { var b = el('button', 'lab-btn' + (primary ? ' primary' : ''), label, p); b.type = 'button'; b.addEventListener('click', on); return b; }
  function readouts(p, items) { // items: [label, value, cls]
    p.innerHTML = items.map(function (it) { return '<div' + (it[2] ? ' class="' + it[2] + '"' : '') + '><b>' + it[1] + '</b><span>' + it[0] + '</span></div>'; }).join('');
  }
  function legend(p, items) { var d = el('div', 'lab-legend', '', p); items.forEach(function (it) { var s = el('span', '', '', d); var i = el('i', '', '', s); i.style.background = kcol(it[0]); s.appendChild(document.createTextNode(it[1])); }); return d; }

  // ------------------------------------------------------------------ a small SVG plotting helper
  // o: { w, h, x:[a,b], y:[a,b], logx, logy, xt, yt, xf, yf, xl, yl, padL, padB }
  function plot(parent, o) {
    var W = o.w || 640, H = o.h || 260, L = o.padL || 46, R = o.padR || 14, T = o.padT || 14, B = o.padB || 32;
    var svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': o.label || 'chart' }, parent);
    var tx = o.logx ? Math.log10 : function (v) { return v; }, ty = o.logy ? Math.log10 : function (v) { return v; };
    var X = function (v) { return L + (W - L - R) * (tx(v) - tx(o.x[0])) / (tx(o.x[1]) - tx(o.x[0])); };
    var Y = function (v) { return T + (H - T - B) * (1 - (ty(v) - ty(o.y[0])) / (ty(o.y[1]) - ty(o.y[0]))); };
    var grid = sv('g', {}, svg);
    (o.xt || []).forEach(function (v) { sv('line', { x1: X(v), x2: X(v), y1: T, y2: H - B, 'class': 'sv-grid' }, grid); txt(grid, X(v), H - B + 14, o.xf ? o.xf(v) : fmt(v), 'sv-ms', 'middle'); });
    (o.yt || []).forEach(function (v) { sv('line', { x1: L, x2: W - R, y1: Y(v), y2: Y(v), 'class': 'sv-grid' }, grid); txt(grid, L - 6, Y(v) + 3, o.yf ? o.yf(v) : fmt(v), 'sv-ms', 'end'); });
    sv('path', { d: 'M' + L + ' ' + T + 'V' + (H - B) + 'H' + (W - R), 'class': 'sv-axis' }, svg);
    if (o.xl) txt(svg, (L + W - R) / 2, H - 4, o.xl, 'sv-m', 'middle');
    if (o.yl) txt(svg, 10, T + (H - T - B) / 2, o.yl, 'sv-m', 'middle', { transform: 'rotate(-90 10 ' + (T + (H - T - B) / 2) + ')' });
    var g = sv('g', {}, svg);
    var clamp = function (v, ax) { return ax === 'y' ? C.clamp(v, Math.min(T, H - B) - 2, Math.max(T, H - B) + 2) : v; };
    return {
      svg: svg, g: g, X: X, Y: Y, W: W, H: H, L: L, R: R, T: T, B: B,
      line: function (pts, stroke, w, dash, cls) {
        var d = ''; pts.forEach(function (p, i) { if (!isFinite(p[1]) || (o.logy && p[1] <= 0)) return; d += (d ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + clamp(Y(p[1]), 'y').toFixed(1); });
        return sv('path', { d: d, fill: 'none', stroke: stroke, 'stroke-width': w || 2, 'stroke-dasharray': dash, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'class': cls }, g);
      },
      dot: function (x, y, r, fill, stroke) { return sv('circle', { cx: X(x), cy: Y(y), r: r || 4, fill: fill || 'var(--acc)', stroke: stroke || 'var(--surface)', 'stroke-width': 1.5 }, g); },
      vline: function (x, stroke, dash) { return sv('line', { x1: X(x), x2: X(x), y1: T, y2: H - B, stroke: stroke || 'var(--ink-4)', 'stroke-dasharray': dash || '4 4', 'stroke-width': 1.2 }, g); },
      hline: function (y, stroke, dash) { return sv('line', { x1: L, x2: W - R, y1: Y(y), y2: Y(y), stroke: stroke || 'var(--ink-4)', 'stroke-dasharray': dash || '4 4', 'stroke-width': 1.2 }, g); },
      rect: function (x0, x1, y0, y1, fill, op) { return sv('rect', { x: Math.min(X(x0), X(x1)), y: Math.min(Y(y0), Y(y1)), width: Math.abs(X(x1) - X(x0)), height: Math.abs(Y(y1) - Y(y0)), fill: fill, opacity: op === undefined ? 1 : op }, g); },
      label: function (x, y, s, cls, anchor, fill) { var t = txt(g, X(x), Y(y), s, cls || 'sv-m', anchor); if (fill) t.style.fill = fill; return t; }
    };
  }
  function ticksLog(a, b) { var out = []; for (var e = Math.ceil(Math.log10(a) - 1e-9); e <= Math.floor(Math.log10(b) + 1e-9); e++) out.push(Math.pow(10, e)); return out; }
  function ticksLin(a, b, n) { var step = Math.pow(10, Math.floor(Math.log10((b - a) / (n || 5)))), m = (b - a) / step / (n || 5); step *= m > 5 ? 10 : m > 2 ? 5 : m > 1 ? 2 : 1; var out = []; for (var v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toFixed(10)); return out; }
  function expLabel(v) { var e = Math.round(Math.log10(v)); return e === 0 ? '1' : e === 1 ? '10' : '10' + String(e).split('').map(function (c) { return '⁰¹²³⁴⁵⁶⁷⁸⁹'['0123456789'.indexOf(c)] || (c === '-' ? '⁻' : c); }).join(''); }
  function sizeCanvas(cv, w, h) { var dpr = Math.min(2, window.devicePixelRatio || 1); cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); var ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); return ctx; }

  // ------------------------------------------------------------------ the loss-surface race (home hero + Ch 4 lab)
  function Race(stage, cfg) {
    var cv = el('canvas', '', undefined, stage), ctx = null, W = 0, H = 0, field = null, fieldKey = '', k = 0, paths = {}, raf = 0, self = {};
    function project(S) { var D = S.dom, sx = W / (D[1] - D[0]), sy = H / (D[3] - D[2]); return { x: function (v) { return (v - D[0]) * sx; }, y: function (v) { return H - (v - D[2]) * sy; } }; }
    function buildField(S) {
      var res = 3, nx = Math.ceil(W / res) + 1, ny = Math.ceil(H / res) + 1, D = S.dom, vals = new Float64Array(nx * ny), mn = Infinity, mx = -Infinity, i, j;
      for (j = 0; j < ny; j++) for (i = 0; i < nx; i++) { var x = D[0] + (D[1] - D[0]) * i / (nx - 1), y = D[3] - (D[3] - D[2]) * j / (ny - 1), f = S.f(x, y); vals[j * nx + i] = f; if (f < mn) mn = f; if (f > mx) mx = f; }
      for (i = 0; i < vals.length; i++) vals[i] = Math.log(1e-3 + (vals[i] - mn) / (mx - mn + 1e-12));
      var lo = Math.log(1e-3), hi = Math.log(1 + 1e-3), NL = 14;
      var off = document.createElement('canvas'); off.width = Math.round(W); off.height = Math.round(H); var oc = off.getContext('2d');
      var surf = rgb(cssv('surface')), sunk = rgb(cssv('sunk')), acc = rgb(cssv('c1')), ink = rgb(cssv('ink-3'));
      var dark = (surf[0] + surf[1] + surf[2]) < 300;
      for (j = 0; j < ny - 1; j++) for (i = 0; i < nx - 1; i++) {
        var u = (vals[j * nx + i] - lo) / (hi - lo), lev = Math.floor(u * NL) / NL;
        var c = mix(mix(surf, acc, dark ? 0.28 : 0.20), sunk, 1 - Math.pow(1 - lev, 1.4)); c = mix(c, surf, lev * 0.55);
        oc.fillStyle = rgbs(c); oc.fillRect(i * res, j * res, res + 0.5, res + 0.5);
      }
      // iso-lines by marching squares
      oc.strokeStyle = rgbs(ink, dark ? 0.32 : 0.26); oc.lineWidth = 0.8; oc.beginPath();
      for (var l = 1; l < NL; l++) {
        var th = lo + (hi - lo) * l / NL;
        for (j = 0; j < ny - 1; j++) for (i = 0; i < nx - 1; i++) {
          var a = vals[j * nx + i], b = vals[j * nx + i + 1], c2 = vals[(j + 1) * nx + i + 1], d = vals[(j + 1) * nx + i];
          var code = (a > th ? 8 : 0) | (b > th ? 4 : 0) | (c2 > th ? 2 : 0) | (d > th ? 1 : 0); if (code === 0 || code === 15) continue;
          var X0 = i * res, Y0 = j * res, e = function (p, q) { return (th - p) / (q - p); };
          var top = [X0 + res * e(a, b), Y0], right = [X0 + res, Y0 + res * e(b, c2)], bot = [X0 + res * e(d, c2), Y0 + res], left = [X0, Y0 + res * e(a, d)];
          var segs = { 1: [left, bot], 2: [bot, right], 3: [left, right], 4: [top, right], 5: [left, top, bot, right], 6: [top, bot], 7: [left, top], 8: [left, top], 9: [top, bot], 10: [left, bot, top, right], 11: [top, right], 12: [left, right], 13: [bot, right], 14: [left, bot] }[code];
          for (var s = 0; s < segs.length; s += 2) { oc.moveTo(segs[s][0], segs[s][1]); oc.lineTo(segs[s + 1][0], segs[s + 1][1]); }
        }
      }
      oc.stroke();
      return off;
    }
    function compute() {
      paths = {};
      cfg.opts().forEach(function (o) { paths[o] = C.race(cfg.surf(), o, cfg.steps, cfg.lrMult ? cfg.lrMult() : 1, cfg.noise ? cfg.noise() : 0, 7); });
    }
    function draw() {
      var r = stage.getBoundingClientRect(); if (!r.width) return;
      if (Math.abs(r.width - W) > 1 || Math.abs((cfg.height ? cfg.height(r.width) : r.height) - H) > 1 || !ctx) { W = r.width; H = cfg.height ? cfg.height(W) : r.height; if (cfg.height) cv.style.height = H + 'px'; ctx = sizeCanvas(cv, W, H); fieldKey = ''; }
      var S = C.SURFACES[cfg.surf()], key = cfg.surf() + '|' + W + '|' + H + '|' + document.documentElement.getAttribute('data-theme');
      if (key !== fieldKey) { field = buildField(S); fieldKey = key; }
      ctx.clearRect(0, 0, W, H); ctx.drawImage(field, 0, 0, W, H);
      var P = project(S);
      (S.mins || [S.min]).forEach(function (m) { var x = P.x(m[0]), y = P.y(m[1]); ctx.strokeStyle = cssv('ink-2'); ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(x - 5, y - 5); ctx.lineTo(x + 5, y + 5); ctx.moveTo(x + 5, y - 5); ctx.lineTo(x - 5, y + 5); ctx.stroke(); });
      var sx = P.x(S.start[0]), sy = P.y(S.start[1]);
      ctx.fillStyle = cssv('ink'); ctx.beginPath(); ctx.arc(sx, sy, 4.5, 0, 7); ctx.fill();
      Object.keys(paths).forEach(function (o) {
        var p = paths[o], n = Math.min(k, p.length - 1), col = cssv(C.OPTS[o].col === 'acc' ? 'acc' : C.OPTS[o].col);
        ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.lineJoin = 'round'; ctx.globalAlpha = 0.95; ctx.beginPath();
        for (var i = 0; i <= n; i++) { var x = P.x(p[i][0]), y = P.y(p[i][1]); if (!isFinite(x) || !isFinite(y)) break; if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }
        ctx.stroke(); ctx.globalAlpha = 1;
        var q = p[n]; if (isFinite(q[0]) && isFinite(q[1])) { var hx = P.x(q[0]), hy = P.y(q[1]); ctx.fillStyle = col; ctx.beginPath(); ctx.arc(hx, hy, 5, 0, 7); ctx.fill(); ctx.strokeStyle = cssv('surface'); ctx.lineWidth = 1.5; ctx.stroke(); }
      });
      ctx.font = '600 11px ' + (cssv('f-mono') || 'monospace'); ctx.fillStyle = cssv('ink-3'); ctx.fillText(S.name, 10, 18);
      if (cfg.onFrame) cfg.onFrame(k, paths);
    }
    function tick() { k += cfg.speed || 2; draw(); if (k < cfg.steps) raf = requestAnimationFrame(tick); else { raf = 0; if (cfg.onDone) cfg.onDone(); } }
    self.restart = function () { cancelAnimationFrame(raf); compute(); k = REDUCED ? cfg.steps : 0; if (REDUCED) draw(); else raf = requestAnimationFrame(tick); };
    self.redraw = function () { fieldKey = ''; draw(); };
    self.paths = function () { return paths; };
    self.stop = function () { cancelAnimationFrame(raf); raf = 0; };
    window.addEventListener('resize', function () { draw(); });
    return self;
  }

  // the home hero
  (function hero() {
    var box = $('#heroRace'); if (!box) return;
    var stage = $('.hr-stage', box), ctl = $('#hrCtl'), stepEl = $('#hrStep'), touched = false, timer = 0;
    var surfs = ['rosenbrock', 'ravine', 'beale', 'saddle', 'himmelblau'], si = 0;
    var sel = el('select', '', '', ctl); sel.setAttribute('aria-label', 'Loss surface');
    surfs.forEach(function (s) { var o = el('option', '', C.SURFACES[s].name, sel); o.value = s; });
    var on = {}; Object.keys(C.OPTS).forEach(function (o) { on[o] = true; });
    Object.keys(C.OPTS).forEach(function (o) {
      var lab = el('label', 'lab-chk', '', ctl); lab.style.setProperty('--k', kcol(C.OPTS[o].col));
      var c = el('input', '', undefined, lab); c.type = 'checkbox'; c.checked = true; el('i', '', '', lab); el('span', '', C.OPTS[o].name, lab);
      c.addEventListener('change', function () { on[o] = c.checked; touched = true; race.restart(); });
    });
    el('span', 'hr-sp', '', ctl);
    var rp = button(ctl, 'replay', function () { touched = true; race.restart(); });
    rp.className = 'lab-btn';
    var race = Race(stage, {
      surf: function () { return sel.value; }, opts: function () { return Object.keys(on).filter(function (o) { return on[o]; }); }, steps: 320, speed: 2,
      onFrame: function (k) { if (stepEl) stepEl.textContent = 'step ' + Math.min(k, 320); },
      onDone: function () { if (touched || REDUCED) return; clearTimeout(timer); timer = setTimeout(function () { if (touched) return; si = (si + 1) % surfs.length; sel.value = surfs[si]; race.restart(); }, 2600); }
    });
    sel.addEventListener('change', function () { touched = true; clearTimeout(timer); race.restart(); });
    REDRAW.push(race.redraw);
    race.restart();
  })();

  // ================================================================== Ch 1 — playground
  REG.playground = function (root) {
    var s = shell(root, 'playground');
    var ds = select(s.ctl, 'data', [['spiral', 'spiral'], ['moons', 'two moons'], ['circles', 'circles'], ['xor', 'xor']], 'spiral', reset);
    var opt = toggle(s.ctl, 'optimizer', [['sgd', 'SGD'], ['momentum', 'momentum'], ['adam', 'Adam']], 'adam', function () { st = {}; });
    var lr = slider(s.ctl, 'lr', { min: 1e-4, max: 3, log: true, v: 0.02, f: function (v) { return v.toPrecision(2); } });
    var bs = slider(s.ctl, 'batch', { min: 1, max: 240, step: 1, v: 32, f: function (v) { return String(v); } });
    var hid = slider(s.ctl, 'width', { min: 2, max: 32, step: 1, v: 16, f: function (v) { return String(v); } }, reset);
    var clip = select(s.ctl, 'clip', [['0', 'off'], ['1', '‖g‖ ≤ 1'], ['5', '‖g‖ ≤ 5']], '5');
    var wd = select(s.ctl, 'L2', [['0', '0'], ['0.0001', '1e-4'], ['0.001', '1e-3'], ['0.01', '1e-2']], '0');
    var playB = button(s.ctl, 'play', function () { running ? stop() : start(); }, true);
    button(s.ctl, 'step', function () { stop(); steps(1); paint(); });
    button(s.ctl, 'reset', function () { reset(); });
    var split = el('div', 'lab-split', '', s.stage); s.stage.classList.add('lab-plain');
    var cvBox = el('div', '', '', split), cv = el('canvas', '', undefined, cvBox), side = el('div', '', '', split);
    var N = 240, data, P, st, hist, step, running = false, raf = 0, rr = C.rng(3), ctx, CW = 0;
    function reset() { data = C.toyData(ds.get(), N, ds.get() === 'spiral' ? 0.02 : 0.08, 4); P = C.mlpInit(Math.round(hid.get()), 9); st = {}; hist = []; step = 0; paint(); }
    function steps(n) {
      for (var i = 0; i < n; i++) {
        var b = [], B = Math.round(bs.get()); for (var q = 0; q < B; q++) b.push(Math.floor(rr() * N));
        var g = C.mlpGrad(P, data, b, +wd.get()), gn = C.mlpStep(P, g.G, opt.get(), lr.get(), st, +clip.get());
        step++; if (!isFinite(g.loss)) { stop(); break; }
        var prev = hist.length ? hist[hist.length - 1][1] : g.loss; hist.push([step, 0.9 * prev + 0.1 * g.loss, gn]);
      }
    }
    function paintField() {
      var w = cvBox.getBoundingClientRect().width || 300; if (Math.abs(w - CW) > 1 || !ctx) { CW = w; ctx = sizeCanvas(cv, w, w); cv.style.height = w + 'px'; }
      var G = 60, cell = CW / G, c0 = rgb(cssv('c1')), c1 = rgb(cssv('c5')), bg = rgb(cssv('surface'));
      for (var j = 0; j < G; j++) for (var i = 0; i < G; i++) {
        var x = -1.25 + 2.5 * (i + 0.5) / G, y = 1.25 - 2.5 * (j + 0.5) / G, p = C.mlpForward(P, [x, y]).p;
        var c = mix(bg, p > 0.5 ? c1 : c0, Math.min(1, Math.abs(p - 0.5) * 2) * 0.42); ctx.fillStyle = rgbs(c); ctx.fillRect(i * cell, j * cell, cell + 0.6, cell + 0.6);
      }
      for (var k = 0; k < N; k++) {
        var X = data.X[k], px = (X[0] + 1.25) / 2.5 * CW, py = (1.25 - X[1]) / 2.5 * CW;
        ctx.beginPath(); ctx.arc(px, py, 3.2, 0, 7); ctx.fillStyle = data.Y[k] ? rgbs(c1) : rgbs(c0); ctx.fill(); ctx.strokeStyle = rgbs(bg); ctx.lineWidth = 1; ctx.stroke();
      }
    }
    function paint() {
      paintField(); side.innerHTML = '';
      var last = hist.length ? hist[hist.length - 1] : [0, NaN, NaN], mx = Math.max(10, step);
      var pl = plot(side, { w: 360, h: 170, x: [0, mx], y: [0.001, 2], logy: true, yt: [0.001, 0.01, 0.1, 1], yf: expLabel, xt: ticksLin(0, mx, 4), xf: function (v) { return v >= 1000 ? (v / 1000) + 'k' : String(v); }, xl: 'step', yl: 'loss', padL: 40 });
      pl.line(hist.map(function (h) { return [h[0], h[1]]; }), 'var(--acc)', 2);
      var pg = plot(side, { w: 360, h: 120, x: [0, mx], y: [0.001, 10], logy: true, yt: [0.001, 0.1, 10], yf: expLabel, xt: [], xl: '', yl: '‖g‖', padL: 40, padB: 10 });
      if (+clip.get()) pg.hline(+clip.get(), 'var(--c5)');
      pg.line(hist.map(function (h) { return [h[0], h[2]]; }), 'var(--c6)', 1.2);
      var acc = C.mlpAccuracy(P, data);
      readouts(s.read, [['step', String(step)], ['epoch', (step * bs.get() / N).toFixed(1)], ['loss (EMA)', isFinite(last[1]) ? last[1].toFixed(3) : '—', !isFinite(last[1]) && step ? 'warn' : ''], ['accuracy', pct(acc, 0), acc > 0.97 ? 'good' : ''], ['grad norm', isFinite(last[2]) ? last[2].toFixed(2) : '—'], ['lr', lr.get().toPrecision(2)]]);
    }
    function loop() { steps(REDUCED ? 50 : 4); paint(); if (running) raf = requestAnimationFrame(loop); }
    function start() { running = true; playB.textContent = 'pause'; loop(); }
    function stop() { running = false; playB.textContent = 'play'; cancelAnimationFrame(raf); }
    s.note.innerHTML = 'Try: <b>SGD at lr 3</b> (diverges — the loss turns to NaN), <b>batch 1</b> (noisy loss, still learns), <b>width 2</b> on the spiral (cannot fit: underfitting), clipping off with a large lr. The decision boundary is the model; the loss curve is all you usually get to see.';
    reset(); REDRAW.push(function () { ctx = null; paint(); });
  };

  // ================================================================== Ch 4 — optimizer race
  REG.optrace = function (root) {
    var s = shell(root, 'optrace');
    var surf = select(s.ctl, 'surface', Object.keys(C.SURFACES).map(function (k) { return [k, C.SURFACES[k].name]; }), 'rosenbrock', function () { race.restart(); });
    var lrm = slider(s.ctl, 'lr ×', { min: 0.1, max: 10, log: true, v: 1, f: function (v) { return v.toFixed(2); } }, function () { race.restart(); });
    var noise = slider(s.ctl, 'noise', { min: 0, max: 1, step: 0.05, v: 0, f: function (v) { return v.toFixed(2); } }, function () { race.restart(); });
    button(s.ctl, 'replay', function () { race.restart(); }, true);
    var ch = el('div', 'lab-ctl', '', s.body); s.body.insertBefore(ch, s.stage);
    var opts = chips(ch, Object.keys(C.OPTS).map(function (o) { return [o, C.OPTS[o].name, C.OPTS[o].col]; }), function () { race.restart(); });
    var race = Race(s.stage, {
      surf: surf.get, opts: opts.get, lrMult: lrm.get, noise: noise.get, steps: 400, speed: 3,
      height: function (w) { return Math.min(460, w * 0.62); },
      onFrame: function (k, paths) {
        var rows = Object.keys(paths).map(function (o) {
          var p = paths[o], q = p[Math.min(k, p.length - 1)], d = C.distToMin(surf.get(), q);
          return [C.OPTS[o].name, p.diverged && k >= p.length - 1 ? 'diverged' : 'dist ' + fmt(d, 2), p.diverged && k >= p.length - 1 ? 'warn' : d < 0.05 ? 'good' : ''];
        });
        readouts(s.read, rows);
      }
    });
    s.note.innerHTML = 'The ✕ marks the minimum (Himmelblau has four). On the <b>ravine</b>, plain SGD zig-zags across the steep direction while momentum and Adam run along the floor; on <b>Beale</b>’s plateau, sign-based Lion and adaptive methods keep moving where SGD’s tiny gradient stalls. Raise the multiplier until something diverges — the lowest diverging multiplier is that optimizer’s stability edge.';
    REDRAW.push(race.redraw); race.restart();
  };

  // ================================================================== Ch 5 — schedules
  REG.lrsched = function (root) {
    var s = shell(root, 'lrsched');
    var KINDS = [['cosine', 'cosine', 'c1'], ['linear', 'linear', 'c3'], ['wsd', 'WSD', 'c5'], ['step', 'step', 'c4'], ['invsqrt', 'inv-sqrt', 'c6'], ['onecycle', 'one-cycle', 'c2'], ['constant', 'constant', 'ink-4']];
    var kinds = toggle(s.ctl, 'show', KINDS.map(function (k) { return [k[0], k[1]]; }), ['cosine', 'wsd'], draw, true);
    var warm = slider(s.ctl, 'warmup', { min: 0, max: 0.2, step: 0.005, v: 0.02, f: function (v) { return pct(v, 1); } }, draw);
    var dec = slider(s.ctl, 'WSD decay', { min: 0.05, max: 0.5, step: 0.01, v: 0.2, f: function (v) { return pct(v, 0); } }, draw);
    var mn = slider(s.ctl, 'final lr', { min: 0, max: 0.3, step: 0.01, v: 0.1, f: function (v) { return pct(v, 0) + ' of peak'; } }, draw);
    function draw() {
      s.stage.innerHTML = '';
      var T = 10000, c = { peak: 1, min: mn.get(), warmup: Math.round(warm.get() * T), total: T, decay: dec.get() };
      var pl = plot(s.stage, { w: 680, h: 260, x: [0, T], y: [0, 1.05], xt: [0, 2000, 4000, 6000, 8000, 10000], xf: function (v) { return (v / 1000) + 'k'; }, yt: [0, 0.25, 0.5, 0.75, 1], yf: function (v) { return v.toFixed(2); }, xl: 'training step', yl: 'lr / peak' });
      var rows = [];
      kinds.get().forEach(function (k) {
        var meta = KINDS.filter(function (x) { return x[0] === k; })[0];
        pl.line(C.schedule(k, c, 300), 'var(--' + meta[2] + ')', 2.4);
        rows.push([meta[1] + ' area', pct(C.lrArea(k, c) / T, 0)]);
      });
      if (c.warmup) pl.vline(c.warmup, 'var(--ink-4)');
      readouts(s.read, rows);
      legend(s.stage, KINDS.filter(function (k) { return kinds.get().indexOf(k[0]) >= 0; }).map(function (k) { return [k[2], k[1]]; }));
    }
    s.note.innerHTML = '“Area” is the mean learning rate as a share of peak. WSD holds the peak longest, so you can branch a cooldown from any point of the stable phase — the reason it suits runs whose length is not fixed in advance. One-cycle has its own built-in warmup (30 %) and ignores the warmup slider.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 6 — activations through depth
  REG.init = function (root) {
    var s = shell(root, 'init');
    var ini = toggle(s.ctl, 'init', [['small', 'N(0, 0.01²)'], ['xavier', 'Xavier 1/n'], ['kaiming', 'Kaiming 2/n'], ['large', 'N(0, 1)']], 'xavier', draw);
    var act = toggle(s.ctl, 'activation', [['relu', 'ReLU'], ['tanh', 'tanh'], ['linear', 'linear']], 'relu', draw);
    var res = toggle(s.ctl, 'residual', [['0', 'off'], ['1', 'x + f(x)/√L']], '0', draw);
    var depth = slider(s.ctl, 'depth', { min: 4, max: 48, step: 1, v: 24, f: function (v) { return String(v); } }, draw);
    function draw() {
      var r = C.actStats(Math.round(depth.get()), 64, ini.get(), act.get(), res.get() === '1', 3), L = r.stds.length;
      s.stage.innerHTML = '';
      var pl = plot(s.stage, { w: 680, h: 250, x: [1, L], y: [1e-12, 1e8], logy: true, yt: [1e-12, 1e-8, 1e-4, 1, 1e4, 1e8], yf: expLabel, xt: ticksLin(1, L, 6), xl: 'layer', yl: 'activation std' });
      pl.rect(1, L, 0.1, 10, 'var(--c2)', 0.08); pl.hline(1, 'var(--c2)');
      var pts = r.stds.map(function (v, i) { return [i + 1, Math.max(1e-12, Math.min(1e8, v))]; });
      pl.line(pts, 'var(--acc)', 2.4); pts.forEach(function (p) { pl.dot(p[0], p[1], 2.6); });
      var last = r.stds[L - 1], bad = !(last > 0.1 && last < 10);
      readouts(s.read, [['std after layer 1', fmt(r.stds[0], 3)], ['std after layer ' + L, fmt(last, 3), bad ? 'warn' : 'good'], ['ratio per layer', fmt(Math.pow(last / r.stds[0], 1 / Math.max(1, L - 1)), 3)], act.get() === 'relu' ? ['dead units (last)', pct(r.dead[L - 1], 0)] : ['', '']]);
    }
    s.note.innerHTML = 'The green band is “healthy” (std between 0.1 and 10). Xavier keeps <b>tanh</b> and <b>linear</b> nets alive but halves the variance every layer under ReLU, because ReLU zeroes half the inputs; Kaiming’s factor of 2 compensates. A residual stream with 1/√L scaling holds the signal whatever the init — one reason deep transformers train at all.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 8 — critical batch size
  REG.batch = function (root) {
    var s = shell(root, 'batch');
    var bn = slider(s.ctl, 'B_noise', { min: 64, max: 1e6, log: true, v: 4096, f: function (v) { return C.fmtSI(v, 0); } }, draw);
    var b = slider(s.ctl, 'batch B', { min: 8, max: 4e6, log: true, v: 1024, f: function (v) { return C.fmtSI(v, 0); } }, draw);
    function draw() {
      s.stage.innerHTML = '';
      var BN = bn.get(), Smin = 1000, Emin = Smin * BN, pts = [];
      for (var e = 0.9; e <= 6.7; e += 0.05) { var B = Math.pow(10, e), t = C.batchTradeoff(B, BN, Smin); pts.push([t.examples / Emin, t.steps / Smin]); }
      var pl = plot(s.stage, { w: 680, h: 280, x: [1, 1000], y: [1, 1000], logx: true, logy: true, xt: [1, 10, 100, 1000], yt: [1, 10, 100, 1000], xf: function (v) { return v + '×'; }, yf: function (v) { return v + '×'; }, xl: 'examples (data) relative to the minimum E_min', yl: 'optimizer steps relative to S_min' });
      pl.line(pts, 'var(--ink-3)', 2);
      var t = C.batchTradeoff(BN, BN, Smin); pl.dot(t.examplesRel, t.stepsRel, 5, 'var(--c2)'); pl.label(t.examplesRel * 1.15, t.stepsRel * 1.25, 'B = B_noise', 'sv-ms');
      var u = C.batchTradeoff(b.get(), BN, Smin); pl.dot(Math.min(1000, u.examplesRel), Math.min(1000, u.stepsRel), 7, 'var(--acc)');
      readouts(s.read, [['steps / S_min', u.stepsRel.toFixed(2), u.stepsRel > 3 ? 'warn' : ''], ['examples / E_min', u.examplesRel.toFixed(2), u.examplesRel > 3 ? 'warn' : ''], ['B / B_noise', fmt(b.get() / BN, 2)], ['regime', b.get() < BN / 3 ? 'step-limited' : b.get() > 3 * BN ? 'data-wasteful' : 'near critical']]);
    }
    s.note.innerHTML = 'Below B_noise, doubling the batch nearly halves the steps for almost no extra data (perfect scaling). Above it, steps stop falling and each extra example buys little. B_noise grows as the loss falls, which is why large runs <b>ramp the batch size up</b> during training.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 11 — loss scaling
  REG.precision = function (root) {
    var s = shell(root, 'precision');
    var f = toggle(s.ctl, 'format', [['fp16', 'FP16'], ['bf16', 'BF16'], ['e4m3', 'FP8 E4M3'], ['e5m2', 'FP8 E5M2']], 'fp16', draw);
    var mu = slider(s.ctl, 'gradient centre', { min: -40, max: 0, step: 1, v: -24, f: function (v) { return '2^' + v; } }, draw);
    var sg = slider(s.ctl, 'spread σ', { min: 1, max: 8, step: 0.5, v: 4, f: function (v) { return v + ' octaves'; } }, draw);
    var sc = slider(s.ctl, 'loss scale', { min: 0, max: 24, step: 1, v: 0, f: function (v) { return '2^' + v; } }, draw);
    function draw() {
      s.stage.innerHTML = '';
      var F = C.FORMATS[f.get()], m = mu.get() + sc.get(), sig = sg.get();
      var pl = plot(s.stage, { w: 680, h: 230, x: [-60, 20], y: [0, 1.15], xt: [-60, -50, -40, -30, -20, -10, 0, 10, 20], xf: function (v) { return '2^' + v; }, yt: [], xl: 'magnitude |g| (log₂)', yl: '' , padL: 16 });
      var lmS = Math.log2(F.minS), lmN = Math.log2(F.minN), lmX = Math.log2(F.max);
      pl.rect(-60, lmS - 1, 0, 1.15, 'var(--c5)', 0.10); pl.rect(lmS - 1, lmN, 0, 1.15, 'var(--c4)', 0.12); pl.rect(lmN, Math.min(20, lmX), 0, 1.15, 'var(--c2)', 0.10); if (lmX < 20) pl.rect(lmX, 20, 0, 1.15, 'var(--c5)', 0.16);
      pl.label(-59, 1.08, 'flushed to 0', 'sv-ms'); pl.label(lmN + 0.6, 1.08, 'normal', 'sv-ms'); if (lmX < 20) pl.label(lmX + 0.5, 1.08, 'overflow', 'sv-ms');
      var pts = []; for (var x = -60; x <= 20; x += 0.25) pts.push([x, Math.exp(-0.5 * Math.pow((x - m) / sig, 2))]);
      pl.line(pts, 'var(--acc)', 2.6);
      var r = C.lossScaleStats(mu.get(), sig, Math.pow(2, sc.get()), f.get());
      readouts(s.read, [['flushed to zero', pct(r.underflow, 2), r.underflow > 0.01 ? 'warn' : 'good'], ['subnormal (lost bits)', pct(r.subnormal, 2), r.subnormal > 0.05 ? 'warn' : ''], ['overflow → inf', pct(r.overflow, 3), r.overflow > 1e-5 ? 'warn' : 'good'], ['normal', pct(r.normal, 2)]]);
    }
    s.note.innerHTML = 'FP16’s smallest subnormal is 2⁻²⁴ and its largest value 65 504: a 40-octave window. BF16 keeps FP32’s 8-bit exponent, so the same gradients fit without any scaling — the main reason BF16 replaced FP16 for training. A dynamic loss scaler raises the scale until an overflow appears, skips that step, halves the scale and tries again.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 12 — memory
  REG.memory = function (root) {
    var s = shell(root, 'memory');
    var model = select(s.ctl, 'model', Object.keys(C.MODELS).map(function (k) { return [k, C.MODELS[k].name]; }), 'llama8b', draw);
    var gpu = select(s.ctl, 'GPU', Object.keys(C.GPUS).map(function (k) { return [k, C.GPUS[k].name]; }), 'h100', draw);
    var seq = select(s.ctl, 'seq', [['1024', '1k'], ['2048', '2k'], ['4096', '4k'], ['8192', '8k'], ['16384', '16k'], ['32768', '32k'], ['131072', '128k']], '4096', draw);
    var mb = select(s.ctl, 'micro-batch', [['1', '1'], ['2', '2'], ['4', '4'], ['8', '8'], ['16', '16']], '1', draw);
    var opt = select(s.ctl, 'optimizer', [['adamw', 'AdamW (12 B)'], ['adamw8', '8-bit AdamW (6 B)'], ['muon', 'Muon (8 B)'], ['sgdm', 'SGD+mom (8 B)'], ['adafactor', 'Adafactor (~4 B)']], 'adamw', draw);
    var ck = toggle(s.ctl, 'checkpointing', [['none', 'none'], ['selective', 'selective'], ['full', 'full']], 'none', draw);
    var ctl2 = el('div', 'lab-ctl', '', s.body); s.body.insertBefore(ctl2, s.stage);
    var zero = toggle(ctl2, 'ZeRO', [['0', '0'], ['1', '1'], ['2', '2'], ['3', '3 / FSDP']], '0', draw);
    var dp = select(ctl2, 'DP', [['1', '1'], ['2', '2'], ['8', '8'], ['16', '16'], ['64', '64'], ['256', '256'], ['1024', '1024']], '8', draw);
    var tp = select(ctl2, 'TP', [['1', '1'], ['2', '2'], ['4', '4'], ['8', '8']], '1', draw);
    var pp = select(ctl2, 'PP', [['1', '1'], ['2', '2'], ['4', '4'], ['8', '8'], ['16', '16']], '1', draw);
    var cp = select(ctl2, 'CP', [['1', '1'], ['2', '2'], ['4', '4'], ['8', '8']], '1', draw);
    function draw() {
      var G = C.GPUS[gpu.get()], m = C.memory({ model: model.get(), s: +seq.get(), b: +mb.get(), opt: opt.get(), zero: +zero.get(), dp: +dp.get(), tp: +tp.get(), pp: +pp.get(), cp: +cp.get(), ckpt: ck.get(), flash: true, m: 2 * (+pp.get()) });
      var cap = G.mem * 1e9, parts = [['weights', m.weights, 'c1'], ['gradients', m.grads, 'c6'], ['optimizer + master', m.optim, 'c5'], ['activations', m.acts, 'c4'], ['logits (FP32)', m.logits, 'c2']];
      var top = Math.max(cap, m.total) * 1.02;
      s.stage.innerHTML = ''; var bars = el('div', 'lab-bars', '', s.stage); bars.classList.add('lab-pad');
      var row = function (lab, segs, val) { var r = el('div', 'bar-row', '', bars); el('span', '', lab, r); var tr = el('span', 'br-track', '', r); segs.forEach(function (sg) { var i = el('i', '', '', tr); i.style.width = (100 * sg[1] / top) + '%'; i.style.background = kcol(sg[2]); i.title = sg[0] + ': ' + C.fmtBytes(sg[1]); }); el('span', 'br-v', val, r); };
      row('per GPU', parts, C.fmtBytes(m.total));
      row(G.name, [['capacity', cap, 'rule-2']], G.mem + ' GB');
      parts.forEach(function (p) { row(p[0], [p], C.fmtBytes(p[1])); });
      legend(s.stage, parts.map(function (p) { return [p[2], p[0]]; }));
      var fits = m.total <= cap * 0.92;
      readouts(s.read, [['total per GPU', C.fmtBytes(m.total), fits ? 'good' : 'warn'], ['fits (92 % usable)', fits ? 'yes' : 'no', fits ? 'good' : 'warn'], ['states / param', fmt((m.weights + m.grads + m.optim) * (+tp.get()) * (+pp.get()) / C.MODELS[model.get()].N, 2) + ' B'], ['activations / layer', C.fmtBytes(m.perLayerAct)]]);
    }
    s.note.innerHTML = 'Model states follow the 2 + 2 + 12 = 16 bytes per parameter of mixed-precision AdamW (BF16 weights and gradients, FP32 master copy, m and v), divided by ZeRO stage and TP×PP. Activations use the Korthikanti et al. estimate s·b·h·34 per layer with FlashAttention and sequence parallelism; the first pipeline stage holds up to PP micro-batches. Fragmentation, CUDA context and communication buffers come on top — keep 8 % or more free.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 13 — MFU
  REG.mfu = function (root) {
    var s = shell(root, 'mfu');
    var model = select(s.ctl, 'model', Object.keys(C.MODELS).map(function (k) { return [k, C.MODELS[k].name]; }), 'llama8b', draw);
    var gpu = select(s.ctl, 'GPU', Object.keys(C.GPUS).map(function (k) { return [k, C.GPUS[k].name]; }), 'h100', draw);
    var prec = toggle(s.ctl, 'peak', [['bf16', 'BF16'], ['fp8', 'FP8']], 'bf16', draw);
    var seq = select(s.ctl, 'seq', [['2048', '2k'], ['4096', '4k'], ['8192', '8k'], ['32768', '32k']], '8192', draw);
    var tps = slider(s.ctl, 'tokens/s/GPU', { min: 100, max: 200000, log: true, v: 9000, f: function (v) { return C.fmtSI(v, 1); } }, draw);
    var ctl2 = el('div', 'lab-ctl', '', s.body); s.body.insertBefore(ctl2, s.stage);
    var toks = slider(ctl2, 'token budget', { min: 1e9, max: 1e14, log: true, v: 15e12, f: function (v) { return C.fmtSI(v, 1); } }, draw);
    var ng = slider(ctl2, 'GPUs', { min: 8, max: 100000, log: true, v: 4096, f: function (v) { return Math.round(v).toLocaleString(); } }, draw);
    function draw() {
      var M = C.MODELS[model.get()], G = C.GPUS[gpu.get()], peak = prec.get() === 'fp8' ? (G.fp8 || G.bf16) : G.bf16, S = +seq.get();
      var fpt = C.flopsPerToken(M.N, M.L, M.h, S), u = C.mfu(tps.get(), M.N, M.L, M.h, S, peak);
      var days = toks.get() * fpt / (Math.round(ng.get()) * tps.get() * fpt) / 86400;
      s.stage.innerHTML = ''; var bars = el('div', 'lab-bars lab-pad', '', s.stage);
      var row = function (lab, v, col, val) { var r = el('div', 'bar-row', '', bars); el('span', '', lab, r); var tr = el('span', 'br-track', '', r); var i = el('i', '', '', tr); i.style.width = Math.min(100, 100 * v) + '%'; i.style.background = kcol(col); el('span', 'br-v', val, r); };
      row('your MFU', u, u > 1 ? 'c5' : 'acc', pct(u, 1));
      row('good dense LLM', 0.42, 'c2', '35–45 %'); row('Llama 3 405B', 0.41, 'c1', '38–43 %'); row('typical FP8 (vs FP8 peak)', 0.3, 'c4', '~25–35 %');
      readouts(s.read, [['FLOPs / token', C.fmtSI(fpt, 2)], ['attention share', pct(12 * M.L * M.h * S / fpt, 1)], ['MFU', pct(u, 1), u > 1 ? 'warn' : u > 0.35 ? 'good' : ''], ['wall-clock', days > 2 ? days.toFixed(1) + ' days' : (days * 24).toFixed(1) + ' h'], ['GPU-hours', C.fmtSI(days * 24 * Math.round(ng.get()), 2)]]);
    }
    s.note.innerHTML = 'MFU above 100 % means the numbers are inconsistent — check the token rate or the precision of the peak. MFU counts only the model’s FLOPs: recomputation for activation checkpointing does useful-looking work that MFU ignores (HFU counts it). FP8 peaks are twice BF16, so the same step time reads as half the MFU.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 15 — ring all-reduce
  REG.allreduce = function (root) {
    var s = shell(root, 'allreduce');
    var n = slider(s.ctl, 'ranks', { min: 3, max: 8, step: 1, v: 4, f: function (v) { return String(v); } }, function () { k = 0; draw(); });
    var prevB = button(s.ctl, '◂ step', function () { stop(); k = Math.max(0, k - 1); draw(); });
    var nextB = button(s.ctl, 'step ▸', function () { stop(); k = Math.min(2 * (N() - 1), k + 1); draw(); });
    var playB = button(s.ctl, 'play', function () { if (timer) return stop(); if (k >= 2 * (N() - 1)) k = 0; playB.textContent = 'pause'; timer = setInterval(function () { if (k >= 2 * (N() - 1)) return stop(); k++; draw(); }, 900); draw(); }, true);
    var ctl2 = el('div', 'lab-ctl', '', s.body); s.body.insertBefore(ctl2, s.stage);
    var size = slider(ctl2, 'buffer', { min: 1e3, max: 1e10, log: true, v: 1e9, f: C.fmtBytes }, draw);
    var bw = slider(ctl2, 'link GB/s', { min: 10, max: 900, log: true, v: 400, f: function (v) { return v.toFixed(0); } }, draw);
    var lat = slider(ctl2, 'latency µs', { min: 1, max: 50, log: true, v: 5, f: function (v) { return v.toFixed(1); } }, draw);
    var k = 0, timer = 0;
    function N() { return Math.round(n.get()); }
    function stop() { clearInterval(timer); timer = 0; playB.textContent = 'play'; }
    function draw() {
      var nn = N(), st = C.ringState(nn, k), full = (1 << nn) - 1, cols = ['c1', 'c5', 'c2', 'c4', 'c6', 'c3', 'acc', 'ink-3'];
      s.stage.innerHTML = '';
      var W = 680, cw = Math.min(64, (W - 140) / nn), ch = 30, H = 46 + nn * (ch + 10) + 10;
      var svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Chunks held by each rank' }, s.stage);
      var phase = k === 0 ? 'start: each rank holds only its own gradient' : k <= nn - 1 ? 'reduce-scatter, step ' + k + ' of ' + (nn - 1) : 'all-gather, step ' + (k - nn + 1) + ' of ' + (nn - 1);
      txt(svg, 14, 20, phase, 'sv-tb');
      for (var c = 0; c < nn; c++) txt(svg, 120 + c * cw + cw / 2, 40, 'chunk ' + c, 'sv-ms', 'middle');
      for (var r = 0; r < nn; r++) {
        var y = 48 + r * (ch + 10);
        txt(svg, 14, y + ch / 2 + 4, 'rank ' + r, 'sv-m');
        for (c = 0; c < nn; c++) {
          var x = 120 + c * cw, mask = st[r][c], cnt = 0;
          sv('rect', { x: x + 2, y: y, width: cw - 4, height: ch, rx: 5, 'class': 'sv-sunk' }, svg);
          for (var q = 0; q < nn; q++) if (mask & (1 << q)) { sv('rect', { x: x + 4 + q * (cw - 8) / nn, y: y + 3, width: Math.max(1, (cw - 8) / nn - 1), height: ch - 6, rx: 2, fill: kcol(cols[q % cols.length]) }, svg); cnt++; }
          if (mask === full) sv('rect', { x: x + 1, y: y - 1, width: cw - 2, height: ch + 2, rx: 6, fill: 'none', stroke: 'var(--acc)', 'stroke-width': 2 }, svg);
        }
      }
      var M = size.get(), B = bw.get() * 1e9, a = lat.get() * 1e-6, tr = C.ringAllReduce(M, nn, B, a), tt = C.treeAllReduce(M, nn, B, a);
      readouts(s.read, [['step', k + ' / ' + 2 * (nn - 1)], ['sent per rank', C.fmtBytes(C.collBytes('allreduce', M, nn))], ['ring time', fmt(tr * 1e3, 3) + ' ms'], ['tree time (ideal)', fmt(tt * 1e3, 3) + ' ms'], ['bus bandwidth (ring)', fmt(C.busBw(M, nn, tr) / 1e9, 1) + ' GB/s'], ['faster', tr < tt ? 'ring' : 'tree']]);
    }
    s.note.innerHTML = 'Colours are contributions from each rank; a framed cell holds the full sum. Ring all-reduce sends 2(n−1)/n of the buffer per rank whatever n is — bandwidth-optimal — but takes 2(n−1) latency hops, so trees win for small messages on many ranks. NCCL picks between them (and others) per message size.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 19 — pipeline schedules
  REG.pipeline = function (root) {
    var s = shell(root, 'pipeline');
    var kind = toggle(s.ctl, 'schedule', [['gpipe', 'GPipe'], ['1f1b', '1F1B'], ['interleaved', 'interleaved'], ['zb', 'zero-bubble']], '1f1b', draw);
    var p = slider(s.ctl, 'stages p', { min: 2, max: 8, step: 1, v: 4, f: function (v) { return String(v); } }, draw);
    var m = slider(s.ctl, 'micro-batches m', { min: 1, max: 24, step: 1, v: 8, f: function (v) { return String(v); } }, draw);
    var v = slider(s.ctl, 'chunks v', { min: 2, max: 4, step: 1, v: 2, f: function (x) { return String(x); } }, draw);
    function draw() {
      var P = Math.round(p.get()), Mb = Math.round(m.get()), V = Math.round(v.get()), K = kind.get();
      if (K === 'interleaved' && Mb % P) { Mb = Math.max(P, Math.round(Mb / P) * P); }
      var r = C.pipeline(K, P, Mb, V, 1, 2);
      s.stage.innerHTML = '';
      var W = 700, L = 64, rowH = 26, H = 30 + P * (rowH + 6) + 24, sx = (W - L - 12) / r.span;
      var svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Pipeline schedule' }, s.stage);
      for (var d = 0; d < P; d++) { var y = 22 + d * (rowH + 6); txt(svg, 8, y + rowH / 2 + 4, 'GPU ' + d, 'sv-m'); sv('rect', { x: L, y: y, width: W - L - 12, height: rowH, rx: 4, fill: 'var(--sunk)' }, svg); }
      var colr = { F: 'var(--c1)', B: 'var(--c5)', W: 'var(--c3)' };
      r.ops.forEach(function (o) {
        var y = 22 + o.d * (rowH + 6), x = L + o.s * sx, w = Math.max(1, (o.e - o.s) * sx - 1);
        var chunk = K === 'interleaved' ? Math.floor(o.vs / P) : 0;
        sv('rect', { x: x, y: y + 1, width: w, height: rowH - 2, rx: 3, fill: colr[o.t], opacity: chunk ? 0.62 : 1 }, svg);
        if (w > 13) { var t = txt(svg, x + w / 2, y + rowH / 2 + 4, (o.mb + 1) + (K === 'interleaved' ? '' : ''), 'sv-ms', 'middle'); t.style.fill = 'var(--surface)'; t.style.fontWeight = 600; }
      });
      txt(svg, L, H - 6, 'time →  (forward = 1 unit, backward = 2 units' + (K === 'zb' ? ', split into B = 1 and W = 1' : '') + ')', 'sv-ms');
      legend(s.stage, [['c1', 'forward'], ['c5', K === 'zb' ? 'backward (input grad)' : 'backward'], ['c3', 'weight grad (zero-bubble)']]);
      var closed = K === 'zb' ? null : C.bubbleFormula(K, P, Mb, V);
      readouts(s.read, [['bubble (simulated)', pct(r.bubble, 1), r.bubble > 0.25 ? 'warn' : r.bubble < 0.1 ? 'good' : ''], ['closed form', closed === null ? 'n/a' : pct(closed, 1)], ['peak in-flight (GPU 0)', fmt(r.peak[0], 1) + ' mb'], ['step time', fmt(r.span, 1) + ' units'], ['ideal', fmt(r.ideal, 0) + ' units']]);
    }
    s.note.innerHTML = 'GPipe and 1F1B have the same bubble, (p−1)/(m+p−1), but GPipe keeps all m micro-batches of activations alive while 1F1B keeps at most p. Interleaving v chunks per GPU divides the bubble by v at the price of v× more point-to-point messages. Splitting the backward into input-gradient (B) and weight-gradient (W) lets W fill the bubble. Interleaved needs m to be a multiple of p.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 21 — planner
  REG.planner = function (root) {
    var s = shell(root, 'planner');
    var model = select(s.ctl, 'model', Object.keys(C.MODELS).map(function (k) { return [k, C.MODELS[k].name]; }), 'llama70b', draw);
    var gpu = select(s.ctl, 'GPU', Object.keys(C.GPUS).map(function (k) { return [k, C.GPUS[k].name]; }), 'h100', draw);
    var gpus = select(s.ctl, 'GPUs', [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384].map(function (x) { return [String(x), x.toLocaleString()]; }), '256', draw);
    var seq = select(s.ctl, 'seq', [['4096', '4k'], ['8192', '8k'], ['32768', '32k'], ['131072', '128k']], '8192', draw);
    var gb = select(s.ctl, 'global batch', [['1048576', '1M tok'], ['2097152', '2M tok'], ['4194304', '4M tok'], ['8388608', '8M tok'], ['16777216', '16M tok']], '4194304', draw);
    var ctl2 = el('div', 'lab-ctl', '', s.body); s.body.insertBefore(ctl2, s.stage);
    var tp = toggle(ctl2, 'TP', [['1', '1'], ['2', '2'], ['4', '4'], ['8', '8']], '8', draw);
    var pp = toggle(ctl2, 'PP', [['1', '1'], ['2', '2'], ['4', '4'], ['8', '8'], ['16', '16']], '4', draw);
    var cp = toggle(ctl2, 'CP', [['1', '1'], ['2', '2'], ['4', '4'], ['8', '8']], '1', draw);
    var zero = toggle(ctl2, 'ZeRO', [['0', '0'], ['1', '1'], ['3', '3']], '1', draw);
    var ck = toggle(ctl2, 'ckpt', [['none', 'none'], ['selective', 'sel.'], ['full', 'full']], 'selective', draw);
    function draw() {
      var r = C.plan({ model: model.get(), gpus: +gpus.get(), tp: +tp.get(), pp: +pp.get(), cp: +cp.get(), gpu: gpu.get(), s: +seq.get(), b: 1, batchTokens: +gb.get(), opt: 'adamw', zero: +zero.get(), ckpt: ck.get() });
      var G = C.GPUS[gpu.get()], m = r.mem, cap = G.mem * 1e9, top = Math.max(cap, m.total) * 1.02;
      s.stage.innerHTML = ''; var bars = el('div', 'lab-bars lab-pad', '', s.stage);
      var parts = [['weights', m.weights, 'c1'], ['grads', m.grads, 'c6'], ['optimizer', m.optim, 'c5'], ['activations', m.acts, 'c4'], ['logits', m.logits, 'c2']];
      var rw = el('div', 'bar-row', '', bars); el('span', '', 'memory / GPU', rw); var trk = el('span', 'br-track', '', rw);
      parts.forEach(function (p) { var i = el('i', '', '', trk); i.style.width = (100 * p[1] / top) + '%'; i.style.background = kcol(p[2]); i.title = p[0] + ' ' + C.fmtBytes(p[1]); });
      el('span', 'br-v', C.fmtBytes(m.total) + ' / ' + G.mem + ' GB', rw);
      var mesh = el('div', 'bar-row', '', bars); el('span', '', 'mesh', mesh); el('span', '', '<code>DP ' + r.dp + ' × PP ' + pp.get() + ' × CP ' + cp.get() + ' × TP ' + tp.get() + '</code>', mesh); el('span', 'br-v', (+gpus.get()).toLocaleString() + ' GPUs', mesh);
      legend(s.stage, parts.map(function (p) { return [p[2], p[0]]; }));
      if (r.issues.length) { var ul = el('ul', 'lab-issues', '', s.stage); r.issues.forEach(function (i) { el('li', '', i, ul); }); }
      readouts(s.read, [['data-parallel size', String(r.dp)], ['micro-batches / step', String(r.m)], ['pipeline bubble', pct(r.bubble, 1), r.bubble > 0.2 ? 'warn' : ''], ['TP traffic / step / GPU', C.fmtBytes(r.tpBytes)], ['DP traffic / step / GPU', C.fmtBytes(r.dpBytes)], ['verdict', r.issues.length ? r.issues.length + ' issue' + (r.issues.length > 1 ? 's' : '') : 'plausible', r.issues.length ? 'warn' : 'good']]);
    }
    s.note.innerHTML = 'Rules the planner applies: keep TP inside a node (NVLink), make layers divisible by PP and heads by TP, use CP only for long sequences, and leave enough micro-batches (m ≥ 4·PP) to shrink the bubble. Traffic is a rough per-step estimate: TP sends 4 activation all-reduces per layer per micro-batch; DP all-reduces the BF16 gradients once.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 25 — scaling laws
  REG.scaling = function (root) {
    var s = shell(root, 'scaling');
    var cf = slider(s.ctl, 'compute C', { min: 1e19, max: 1e26, log: true, v: 5.76e23, f: function (v) { return sci(v) + ' FLOPs'; } }, draw);
    var fit = toggle(s.ctl, 'fit', [['epoch', 'Epoch AI refit (2024)'], ['hoffmann', 'Hoffmann et al. as printed']], 'epoch', draw);
    var off = slider(s.ctl, 'model size ×', { min: 0.05, max: 8, log: true, v: 1, f: function (v) { return v.toFixed(2) + '× optimal'; } }, draw);
    function draw() {
      var Cc = cf.get(), o = C.chinOpt(Cc, fit.get()), pts = [];
      var lo = o.N / 100, hi = o.N * 100;
      for (var e = Math.log10(lo); e <= Math.log10(hi); e += 0.02) { var N = Math.pow(10, e); pts.push([N, C.chinLoss(N, Cc / 6 / N, fit.get())]); }
      var ymin = Math.min.apply(null, pts.map(function (p) { return p[1]; })), ymax = ymin + 0.6;
      s.stage.innerHTML = '';
      var pl = plot(s.stage, { w: 680, h: 260, x: [lo, hi], y: [ymin - 0.03, ymax], logx: true, xt: ticksLog(lo, hi), xf: function (v) { return C.fmtSI(v, 0); }, yt: ticksLin(ymin - 0.03, ymax, 5), yf: function (v) { return v.toFixed(2); }, xl: 'parameters N  (tokens D = C / 6N)', yl: 'predicted loss' });
      pl.line(pts, 'var(--ink-3)', 2.2);
      pl.vline(o.N, 'var(--c2)'); pl.dot(o.N, o.loss, 5.5, 'var(--c2)');
      var N2 = o.N * off.get(), D2 = Cc / 6 / N2, L2 = C.chinLoss(N2, D2, fit.get()); pl.dot(N2, Math.min(ymax, L2), 7, 'var(--acc)');
      // compute needed at the optimum to reach the same loss as the chosen point
      var lo2 = Cc / 1000, hi2 = Cc; for (var it = 0; it < 60; it++) { var mid = Math.sqrt(lo2 * hi2); if (C.chinOpt(mid, fit.get()).loss > L2) lo2 = mid; else hi2 = mid; }
      readouts(s.read, [['optimal N', C.fmtSI(o.N, 1)], ['optimal D', C.fmtSI(o.D, 2) + ' tok'], ['tokens / param', o.ratio.toFixed(1)], ['loss at optimum', o.loss.toFixed(3)], ['your N, D', C.fmtSI(N2, 1) + ', ' + C.fmtSI(D2, 1)], ['compute wasted', off.get() === 1 ? '0 %' : pct(1 - hi2 / Cc, 1), Math.abs(Math.log(off.get())) > 1 ? 'warn' : '']]);
    }
    s.note.innerHTML = 'At Chinchilla’s budget (5.76·10²³ FLOPs) the Epoch AI refit puts the optimum at ≈ 70 B parameters and 1.4 T tokens, as Chinchilla itself was trained; the parameters printed in Hoffmann et al. imply far more tokens per parameter — the inconsistency the 2024 replication found. “Compute wasted” is how much less compute the optimal model would need to reach your model’s loss. Modern models choose to over-train (small N, huge D) because inference is paid per parameter.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 26 — RoPE scaling
  REG.rope = function (root) {
    var s = shell(root, 'rope');
    var meth = toggle(s.ctl, 'method', [['none', 'none'], ['pi', 'PI'], ['ntk', 'NTK-aware'], ['yarn', 'YaRN']], 'yarn', draw, false);
    var sc = slider(s.ctl, 'stretch s', { min: 2, max: 32, log: true, v: 4, f: function (v) { return v.toFixed(1) + '×'; } }, draw);
    var base = select(s.ctl, 'base θ', [['10000', '10 000'], ['500000', '500 000']], '10000', draw);
    var Lt = select(s.ctl, 'trained ctx', [['2048', '2k'], ['4096', '4k'], ['8192', '8k']], '4096', draw);
    function draw() {
      var d = 128, B = +base.get(), lam = C.ropeWavelengths(d, B), S = sc.get(), Ltr = +Lt.get();
      var all = ['pi', 'ntk', 'yarn'], cols = { pi: 'c5', ntk: 'c4', yarn: 'c2', none: 'ink-4' };
      s.stage.innerHTML = '';
      var pl = plot(s.stage, { w: 680, h: 250, x: [1, 1e7], y: [0, 1.08], logx: true, xt: ticksLog(1, 1e7), xf: expLabel, yt: [0, 0.25, 0.5, 0.75, 1], yf: function (v) { return v.toFixed(2); }, xl: 'wavelength of the dimension pair (tokens)', yl: 'frequency multiplier' });
      pl.vline(Ltr, 'var(--ink-3)'); pl.label(Ltr * 1.2, 1.02, 'trained context', 'sv-ms');
      pl.hline(1 / S, 'var(--ink-4)');
      all.concat(['none']).forEach(function (mm) {
        var f = C.ropeScale(mm, d, B, S, Ltr, 1, 32), pts = lam.map(function (l, i) { return [l, f[i]]; });
        var on = mm === meth.get();
        pl.line(pts, 'var(--' + cols[mm] + ')', on ? 3 : 1.2, on ? null : '3 4');
      });
      var f = C.ropeScale(meth.get(), d, B, S, Ltr, 1, 32), kept = f.filter(function (x) { return x > 0.99; }).length, interp = f.filter(function (x) { return Math.abs(x - 1 / S) < 1e-3; }).length;
      readouts(s.read, [['pairs untouched', kept + ' / 64'], ['pairs fully interpolated', interp + ' / 64'], ['pairs longer than trained ctx', lam.filter(function (l) { return l > Ltr; }).length + ' / 64'], ['YaRN attention temp', meth.get() === 'yarn' ? C.yarnTemp(S).toFixed(3) : '—']]);
      legend(s.stage, [['c5', 'PI'], ['c4', 'NTK-aware'], ['c2', 'YaRN'], ['ink-4', 'none']]);
    }
    s.note.innerHTML = 'Position interpolation slows every frequency by 1/s, so nearby tokens become harder to tell apart. NTK-aware scaling raises the base, leaving high frequencies almost alone and slowing low ones. YaRN goes further: pairs that complete many rotations within the trained context are untouched, pairs with wavelengths longer than it are fully interpolated, and it sharpens attention with a temperature. Short fine-tuning on long data finishes the job.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 28 — LoRA budget
  REG.lora = function (root) {
    var s = shell(root, 'lora');
    var model = select(s.ctl, 'model', Object.keys(C.LORA_MODELS).map(function (k) { return [k, C.LORA_MODELS[k].name]; }), 'llama8b', draw);
    var r = slider(s.ctl, 'rank r', { min: 1, max: 256, log: true, v: 16, snap: function (v) { return Math.pow(2, Math.round(Math.log2(v))); }, f: function (v) { return String(v); } }, draw);
    var tg = toggle(s.ctl, 'targets', [['q', 'q'], ['k', 'k'], ['v', 'v'], ['o', 'o'], ['gate', 'gate'], ['up', 'up'], ['down', 'down']], ['q', 'k', 'v', 'o', 'gate', 'up', 'down'], draw, true);
    var gpu = select(s.ctl, 'GPU', [['24', '24 GB'], ['48', '48 GB'], ['80', '80 GB'], ['141', '141 GB']], '80', draw);
    function draw() {
      var M = C.LORA_MODELS[model.get()], R = r.get(), t = tg.get(), full = C.ftMemory(model.get(), 'full', R, t), lo = C.ftMemory(model.get(), 'lora', R, t), ql = C.ftMemory(model.get(), 'qlora', R, t);
      var cap = +gpu.get() * 1e9, top = Math.max(full.base + full.train, cap) * 1.02;
      s.stage.innerHTML = ''; var bars = el('div', 'lab-bars lab-pad', '', s.stage);
      [['full fine-tune', full], ['LoRA (BF16 base)', lo], ['QLoRA (NF4 base)', ql]].forEach(function (x) {
        var rw = el('div', 'bar-row', '', bars); el('span', '', x[0], rw); var tr = el('span', 'br-track', '', rw);
        var a = el('i', '', '', tr); a.style.width = (100 * x[1].base / top) + '%'; a.style.background = 'var(--c1)'; a.title = 'frozen/base weights';
        var b = el('i', '', '', tr); b.style.width = (100 * x[1].train / top) + '%'; b.style.background = 'var(--c5)'; b.title = 'trainable weights, grads, optimizer';
        el('span', 'br-v', C.fmtBytes(x[1].base + x[1].train), rw);
      });
      var cr = el('div', 'bar-row', '', bars); el('span', '', 'GPU', cr); var ct = el('span', 'br-track', '', cr); var ci = el('i', '', '', ct); ci.style.width = (100 * cap / top) + '%'; ci.style.background = 'var(--rule-2)'; el('span', 'br-v', gpu.get() + ' GB', cr);
      legend(s.stage, [['c1', 'base weights'], ['c5', 'trainable: weights + grads + AdamW states']]);
      readouts(s.read, [['LoRA params', C.fmtSI(lo.P, 1)], ['share of model', pct(lo.P / M.N, 2)], ['full FT states', C.fmtBytes(full.base + full.train)], ['QLoRA total', C.fmtBytes(ql.base + ql.train), ql.base + ql.train < cap * 0.8 ? 'good' : 'warn']]);
    }
    s.note.innerHTML = 'LoRA adds r·(d_in + d_out) parameters per adapted matrix. Memory here excludes activations, which with checkpointing usually add a few GB at 4k context. QLoRA stores the frozen base in 4-bit NF4 with double-quantized scales (≈ 4.13 bits per weight), so a 70 B model’s base fits in ≈ 36 GB.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 29 — preference losses
  REG.dpo = function (root) {
    var s = shell(root, 'dpo');
    var beta = slider(s.ctl, 'β', { min: 0.01, max: 1, log: true, v: 0.1, f: function (v) { return v.toFixed(3); } }, draw);
    var gam = slider(s.ctl, 'SimPO γ', { min: 0, max: 2, step: 0.05, v: 0.5, f: function (v) { return v.toFixed(2); } }, draw);
    var tau = slider(s.ctl, 'IPO τ', { min: 0.01, max: 1, log: true, v: 0.1, f: function (v) { return v.toFixed(2); } }, draw);
    var mm = slider(s.ctl, 'margin m', { min: -20, max: 20, step: 0.5, v: 0, f: function (v) { return v.toFixed(1); } }, draw);
    var K = [['dpo', 'DPO', 'c1'], ['ipo', 'IPO', 'c4'], ['simpo', 'SimPO', 'c2'], ['hinge', 'hinge (SLiC)', 'c5']];
    function draw() {
      s.stage.innerHTML = ''; var b = beta.get(), g = gam.get(), t = tau.get(), m0 = mm.get();
      var pl = plot(s.stage, { w: 680, h: 220, x: [-20, 20], y: [0, 4], xt: [-20, -10, 0, 10, 20], yt: [0, 1, 2, 3, 4], xl: 'margin m = log π/π_ref (chosen) − log π/π_ref (rejected)', yl: 'loss' });
      K.forEach(function (k) { var pts = []; for (var x = -20; x <= 20; x += 0.2) pts.push([x, C.prefLoss(k[0], x, b, g, t)]); pl.line(pts, 'var(--' + k[2] + ')', 2.2); });
      pl.vline(m0, 'var(--acc)'); pl.vline(1 / (2 * t), 'var(--c4)', '2 5');
      legend(s.stage, K.map(function (k) { return [k[2], k[1]]; }));
      readouts(s.read, K.map(function (k) { return [k[1] + ' dL/dm', fmt(C.prefGrad(k[0], m0, b, g, t), 4)]; }));
    }
    s.note.innerHTML = 'DPO’s gradient never quite reaches zero: it keeps pushing the margin up, which is how DPO can over-fit preference data and drive both likelihoods down. IPO’s squared loss has a target margin at 1/(2τ) (dashed) and pulls back if the model overshoots. SimPO drops the reference model and asks for a margin of at least γ/β in length-normalised log-likelihood (its m is that, not a log-ratio).';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 30 — GRPO
  REG.grpo = function (root) {
    var s = shell(root, 'grpo');
    var G = slider(s.ctl, 'group size G', { min: 2, max: 16, step: 1, v: 8, f: function (v) { return String(v); } }, resample);
    var p = slider(s.ctl, 'p(correct)', { min: 0, max: 1, step: 0.05, v: 0.3, f: function (v) { return v.toFixed(2); } }, resample);
    var agg = toggle(s.ctl, 'aggregation', [['grpo', 'GRPO (per-sample mean)'], ['dapo', 'DAPO (token-level)'], ['drgrpo', 'Dr. GRPO (constant)']], 'grpo', draw);
    button(s.ctl, 'resample', resample, true);
    var ctl2 = el('div', 'lab-ctl', '', s.body); s.body.insertBefore(ctl2, s.stage);
    var elo = slider(ctl2, 'ε_low', { min: 0.05, max: 0.4, step: 0.01, v: 0.2, f: function (v) { return v.toFixed(2); } }, draw);
    var ehi = slider(ctl2, 'ε_high', { min: 0.05, max: 0.4, step: 0.01, v: 0.28, f: function (v) { return v.toFixed(2); } }, draw);
    var rr = C.rng(5), rewards = [], lens = [];
    function resample() { rewards = []; lens = []; for (var i = 0; i < Math.round(G.get()); i++) { var ok = rr() < p.get(); rewards.push(ok ? 1 : 0); lens.push(Math.round((ok ? 300 : 700) * (0.5 + rr()))); } draw(); }
    function draw() {
      s.stage.innerHTML = ''; var split = el('div', 'lab-split', '', s.stage);
      var left = el('div', '', '', split), right = el('div', '', '', split);
      var A = C.groupAdv(rewards, agg.get() === 'drgrpo' ? 'drgrpo' : 'grpo'), w = C.tokenWeights(A, lens, agg.get());
      var n = rewards.length, W = 380, H = 230, bw = (W - 50) / n;
      var svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Group rewards and advantages' }, left);
      var amax = Math.max(1e-9, Math.max.apply(null, A.map(Math.abs))), wmax = Math.max(1e-12, Math.max.apply(null, w.map(function (x, i) { return Math.abs(x * lens[i]); })));
      txt(svg, 8, 14, 'advantage per sample', 'sv-ms'); txt(svg, 8, 128, 'total push on the sample (weight × its tokens)', 'sv-ms');
      sv('line', { x1: 40, x2: W - 8, y1: 70, y2: 70, 'class': 'sv-axis' }, svg); sv('line', { x1: 40, x2: W - 8, y1: 180, y2: 180, 'class': 'sv-axis' }, svg);
      for (var i = 0; i < n; i++) {
        var x = 44 + i * bw, h = 44 * A[i] / amax, col = rewards[i] ? 'var(--c2)' : 'var(--c5)';
        sv('rect', { x: x, y: h > 0 ? 70 - h : 70, width: bw - 4, height: Math.abs(h) || 0.5, rx: 2, fill: col }, svg);
        var h2 = 44 * w[i] * lens[i] / wmax; sv('rect', { x: x, y: h2 > 0 ? 180 - h2 : 180, width: bw - 4, height: Math.abs(h2) || 0.5, rx: 2, fill: col, opacity: 0.75 }, svg);
        txt(svg, x + (bw - 4) / 2, 222, String(lens[i]), 'sv-ms', 'middle');
      }
      txt(svg, 8, 222, 'tokens:', 'sv-ms');
      var pl = plot(right, { w: 340, h: 230, x: [0.4, 1.6], y: [-1.7, 1.7], xt: [0.5, 1, 1.5], yt: [-1.5, 0, 1.5], xl: 'probability ratio r = π/π_old', yl: 'objective', padL: 38 });
      var pp = [], pn = []; for (var r = 0.4; r <= 1.6; r += 0.01) { pp.push([r, C.ppoObj(r, 1, elo.get(), ehi.get())]); pn.push([r, C.ppoObj(r, -1, elo.get(), ehi.get())]); }
      pl.line(pp, 'var(--c2)', 2.4); pl.line(pn, 'var(--c5)', 2.4); pl.vline(1 - elo.get(), 'var(--ink-4)'); pl.vline(1 + ehi.get(), 'var(--ink-4)');
      pl.label(1.45, 1.45, 'A > 0', 'sv-ms'); pl.label(1.45, -1.5, 'A < 0', 'sv-ms');
      var right_ = rewards.reduce(function (a, b) { return a + b; }, 0);
      readouts(s.read, [['correct', right_ + ' / ' + n], ['signal', right_ === 0 || right_ === n ? 'none (all same)' : 'yes', right_ === 0 || right_ === n ? 'warn' : 'good'], ['clip range', (1 - elo.get()).toFixed(2) + ' – ' + (1 + ehi.get()).toFixed(2)]]);
    }
    s.note.innerHTML = 'If every answer in a group gets the same reward the advantages are all zero and the prompt teaches nothing — DAPO filters such groups out (dynamic sampling). With GRPO’s per-sample mean, a long wrong answer is penalised <b>less per token</b> than a short one, which can reward rambling; token-level (DAPO) or constant (Dr. GRPO) normalisers remove that bias. Clip-higher (ε_high > ε_low) lets low-probability tokens grow faster, which fights entropy collapse.';
    resample(); REDRAW.push(draw);
  };

  // ================================================================== Ch 31 — KD temperature and KL direction
  REG.kdtemp = function (root) {
    var s = shell(root, 'kdtemp');
    var T = slider(s.ctl, 'temperature T', { min: 0.25, max: 10, log: true, v: 1, f: function (v) { return v.toFixed(2); } }, draw);
    var gap = slider(s.ctl, 'teacher mode gap', { min: 0, max: 6, step: 0.1, v: 3.5, f: function (v) { return v.toFixed(1); } }, draw);
    var logits = [6.2, 4.9, 4.1, 2.2, 1.5, 1.1, 0.4, -0.2, -0.9, -1.4];
    function draw() {
      s.stage.innerHTML = ''; var split = el('div', 'lab-split', '', s.stage), left = el('div', '', '', split), right = el('div', '', '', split);
      var p = C.softmax(logits, T.get()), n = p.length;
      var pl = plot(left, { w: 360, h: 220, x: [-0.5, n - 0.5], y: [0, 1], xt: [], yt: [0, 0.25, 0.5, 0.75, 1], yf: function (v) { return v.toFixed(2); }, xl: 'vocabulary items (teacher logits fixed)', yl: 'p_T', padL: 38 });
      p.forEach(function (v, i) { pl.rect(i - 0.38, i + 0.38, 0, v, 'var(--acc)', 0.85); });
      var H = -p.reduce(function (a, q) { return a + (q > 0 ? q * Math.log(q) : 0); }, 0);
      // forward vs reverse KL: fit a single Gaussian to a two-mode teacher on a grid
      var X = [], tp = [], K = 81; for (var i = 0; i < K; i++) X.push(-6 + 12 * i / (K - 1));
      var g = gap.get(), nz = function (a) { var s2 = a.reduce(function (x, y) { return x + y; }, 0); return a.map(function (v) { return v / s2; }); };
      tp = nz(X.map(function (x) { return 0.6 * Math.exp(-0.5 * Math.pow((x + g / 2) / 0.7, 2)) + 0.4 * Math.exp(-0.5 * Math.pow((x - g / 2) / 0.7, 2)) + 1e-9; }));
      var best = { f: [Infinity], r: [Infinity] };
      for (var mu = -5; mu <= 5; mu += 0.1) for (var sd = 0.3; sd <= 4; sd += 0.05) {
        var q = nz(X.map(function (x) { return Math.exp(-0.5 * Math.pow((x - mu) / sd, 2)) + 1e-12; }));
        var kf = C.kl(tp, q), kr = C.kl(q, tp);
        if (kf < best.f[0]) best.f = [kf, q]; if (kr < best.r[0]) best.r = [kr, q];
      }
      var ymax = Math.max.apply(null, tp.concat(best.r[1])) * 1.1;
      var pr = plot(right, { w: 340, h: 220, x: [-6, 6], y: [0, ymax], xt: [-6, -3, 0, 3, 6], yt: [], xl: 'output space', yl: '', padL: 14 });
      pr.line(X.map(function (x, i) { return [x, tp[i]]; }), 'var(--ink-3)', 2.6);
      pr.line(X.map(function (x, i) { return [x, best.f[1][i]]; }), 'var(--c1)', 2.2);
      pr.line(X.map(function (x, i) { return [x, best.r[1][i]]; }), 'var(--c5)', 2.2);
      legend(right, [['ink-3', 'teacher'], ['c1', 'student, forward KL(p‖q)'], ['c5', 'student, reverse KL(q‖p)']]);
      readouts(s.read, [['top-1 prob at T', pct(p[0], 1)], ['entropy at T', H.toFixed(2) + ' nats'], ['T² gradient factor', (T.get() * T.get()).toFixed(2)], ['fwd-KL fit', best.f[0].toFixed(3)], ['rev-KL fit', best.r[0].toFixed(3)]]);
    }
    s.note.innerHTML = 'Raising T flattens the teacher, exposing its “dark knowledge” about which wrong answers are nearly right; the T² factor keeps gradient size comparable across temperatures. Forward KL (the classic distillation loss on fixed data) makes the student spread over all of the teacher’s modes; reverse KL (what on-policy distillation and RL-style objectives minimise) lets it commit to one — usually better when the student is too small to cover everything.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 32 — fake quant and STE
  REG.ste = function (root) {
    var s = shell(root, 'ste');
    var bits = slider(s.ctl, 'bits', { min: 2, max: 8, step: 1, v: 3, f: function (v) { return String(v); } }, draw);
    var clip = slider(s.ctl, 'clip at ± kσ', { min: 0.5, max: 8, step: 0.1, v: 2.5, f: function (v) { return v.toFixed(1) + 'σ'; } }, draw);
    var gk = toggle(s.ctl, 'gradient', [['ste', 'plain STE'], ['clipped', 'clipped STE'], ['lsq', 'LSQ ∂q/∂s']], 'clipped', draw);
    function draw() {
      s.stage.innerHTML = ''; var split = el('div', 'lab-split', '', s.stage), left = el('div', '', '', split), right = el('div', '', '', split);
      var b = Math.round(bits.get()), qmax = Math.pow(2, b - 1) - 1, sc = clip.get() / qmax, R = clip.get() * 1.6;
      var pl = plot(left, { w: 360, h: 260, x: [-R, R], y: [-R, R], xt: ticksLin(-R, R, 4), yt: ticksLin(-R, R, 4), xl: 'latent weight x', yl: 'q(x) and gradient', padL: 40 });
      var stair = [], id = [[-R, -R], [R, R]], grad = [];
      for (var x = -R; x <= R; x += R / 400) { stair.push([x, C.fakeQ(x, sc, b)]); grad.push([x, gk.get() === 'lsq' ? C.lsqGradS(x, sc, b) * sc : C.steGrad(x, sc, b, gk.get()) * R * 0.25]); }
      pl.line(id, 'var(--ink-4)', 1.2, '4 4'); pl.line(stair, 'var(--acc)', 2.4); pl.line(grad, 'var(--c6)', 1.8);
      pl.vline(-qmax * sc - sc, 'var(--c5)'); pl.vline(qmax * sc, 'var(--c5)');
      legend(left, [['acc', 'forward: q(x)'], ['ink-4', 'what the STE assumes (identity)'], ['c6', gk.get() === 'lsq' ? '∂q/∂s × s (LSQ step-size gradient)' : 'backward: ∂q/∂x (scaled)']]);
      var pts = []; for (var k = 0.5; k <= 8; k += 0.1) pts.push([k, C.sqnrGauss(b, k, 6000, 5)]);
      var ys = pts.map(function (p) { return p[1]; }), ymin = Math.floor(Math.min.apply(null, ys) / 5) * 5, ymax = Math.ceil(Math.max.apply(null, ys) / 5) * 5 + 2;
      var pr = plot(right, { w: 340, h: 260, x: [0.5, 8], y: [ymin, ymax], xt: [1, 2, 4, 6, 8], yt: ticksLin(ymin, ymax, 5), xl: 'clip range (σ) for Gaussian weights', yl: 'SQNR (dB)', padL: 38 });
      pr.line(pts, 'var(--c2)', 2.4); var bi = pts.reduce(function (a, p) { return p[1] > a[1] ? p : a; }, [0, -1e9]); pr.dot(bi[0], bi[1], 4, 'var(--c2)'); pr.vline(clip.get(), 'var(--acc)');
      readouts(s.read, [['levels', String(Math.pow(2, b))], ['step s', sc.toFixed(3)], ['SQNR here', C.sqnrGauss(b, clip.get(), 6000, 5).toFixed(1) + ' dB'], ['best clip', bi[0].toFixed(1) + 'σ → ' + bi[1].toFixed(1) + ' dB', 'good']]);
    }
    s.note.innerHTML = 'Rounding has zero gradient almost everywhere, so QAT pretends it is the identity in the backward pass (the straight-through estimator). The clipped STE also zeroes gradients for weights outside the range, so they stop drifting. Clipping trades rounding error (fine grid) against clipping error (cut tails); the best range grows with the bit-width — learning it is exactly what PACT and LSQ do.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 33 — QAD toy
  REG.qad = function (root) {
    var s = shell(root, 'qad');
    var bits = slider(s.ctl, 'weight bits', { min: 2, max: 8, step: 1, v: 3, f: function (v) { return String(v); } }, draw);
    var seed = 11; button(s.ctl, 'another input', function () { seed++; draw(); }, true);
    function draw() {
      var r = C.qadToy(Math.round(bits.get()), seed), pt = C.softmax(r.zt), ps = C.softmax(r.zs), V = pt.length;
      s.stage.innerHTML = '';
      var pl = plot(s.stage, { w: 680, h: 230, x: [-0.6, V - 0.4], y: [0, Math.max.apply(null, pt.concat(ps)) * 1.12], xt: [], yt: [0, 0.2, 0.4, 0.6, 0.8, 1].filter(function (v) { return v <= Math.max.apply(null, pt.concat(ps)) * 1.12; }), yf: function (v) { return v.toFixed(1); }, xl: 'next-token candidates', yl: 'probability' });
      for (var i = 0; i < V; i++) { pl.rect(i - 0.38, i - 0.02, 0, pt[i], 'var(--c1)'); pl.rect(i + 0.02, i + 0.38, 0, ps[i], 'var(--c5)'); }
      legend(s.stage, [['c1', 'teacher (full precision)'], ['c5', 'student (quantized weights)']]);
      var at = pt.indexOf(Math.max.apply(null, pt)), as = ps.indexOf(Math.max.apply(null, ps));
      readouts(s.read, [['KL(teacher ‖ student)', C.kl(pt, ps).toFixed(4), C.kl(pt, ps) > 0.05 ? 'warn' : 'good'], ['total variation', C.tv(pt, ps).toFixed(3)], ['top-1 agrees', at === as ? 'yes' : 'no', at === as ? 'good' : 'warn'], ['label CE (teacher top-1)', (-Math.log(ps[at])).toFixed(3)]]);
    }
    s.note.innerHTML = 'A one-hot label only cares about one bar; the KL to the teacher compares all of them. Even when the top-1 token still agrees, quantization has moved probability mass among the alternatives — exactly what decides sampled text, calibration and later RL. QAD trains the quantized student to put that mass back, using the full-precision model as the teacher instead of the (often unavailable) original training data.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 34 — scaling granularity
  REG.fp8 = function (root) {
    var s = shell(root, 'fp8');
    var oc = slider(s.ctl, 'outlier channels', { min: 0, max: 16, step: 1, v: 4, f: function (v) { return String(v); } }, draw);
    var mag = slider(s.ctl, 'outlier size', { min: 1, max: 200, log: true, v: 40, f: function (v) { return v.toFixed(0) + '×'; } }, draw);
    var fm = toggle(s.ctl, 'element format', [['e4m3', 'FP8 E4M3'], ['e2m1', 'FP4 E2M1']], 'e2m1', draw);
    var SCH = [['tensor', 'per-tensor', 'ink-3'], ['row', 'per-row (token)', 'c4'], ['tile128', '1×128 tiles (DeepSeek-V3)', 'c1'], ['block128', '128×128 blocks', 'c6'], ['mx32', 'MX: 32, E8M0 scale', 'c2'], ['nv16', 'NVFP4: 16, E4M3 scale', 'c5']];
    function draw() {
      var X = C.makeTensor(128, 256, Math.round(oc.get()), mag.get(), 21);
      var res = SCH.map(function (k) { return [k, C.blockQuant(X, 128, 256, k[0], fm.get())]; });
      var top = Math.max.apply(null, res.map(function (r) { return r[1].sqnr; })) * 1.05;
      s.stage.innerHTML = ''; var bars = el('div', 'lab-bars lab-pad', '', s.stage);
      res.forEach(function (r) { var rw = el('div', 'bar-row', '', bars); el('span', '', r[0][1], rw); var tr = el('span', 'br-track', '', rw); var i = el('i', '', '', tr); i.style.width = Math.max(0, 100 * r[1].sqnr / top) + '%'; i.style.background = kcol(r[0][2]); el('span', 'br-v', r[1].sqnr.toFixed(1) + ' dB', rw); });
      var best = res.reduce(function (a, r) { return r[1].sqnr > a[1].sqnr ? r : a; });
      readouts(s.read, [['best scheme', best[0][1].split(' (')[0]], ['its SQNR', best[1].sqnr.toFixed(1) + ' dB', 'good'], ['per-tensor SQNR', res[0][1].sqnr.toFixed(1) + ' dB', res[0][1].sqnr < 10 ? 'warn' : '']]);
    }
    s.note.innerHTML = 'SQNR is signal-to-quantization-noise in dB (higher is better; +6 dB ≈ one more bit). A single scale must cover the largest outlier, crushing every other value toward zero; per-row scales help only if outliers sit in a few rows, but activation outliers live in <b>channels</b> (columns). Small blocks along the row isolate each outlier’s damage — the design of DeepSeek-V3’s 1×128 tiles, MXFP8 and NVFP4. NVFP4’s finer E4M3 scale beats MX’s power-of-two scale at 4 bits.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 40 — visual token budget
  REG.vistok = function (root) {
    var s = shell(root, 'vistok');
    var mode = toggle(s.ctl, 'front end', [['fixed', 'fixed 336 px'], ['native', 'native'], ['tiles', '448 tiles']], 'native', draw);
    var mg = toggle(s.ctl, 'merge', [['1', '1×1'], ['2', '2×2']], '2', draw);
    var enc = toggle(s.ctl, 'encoder', [['train', 'trained'], ['frozen', 'frozen']], 'train', draw);
    var W = slider(s.ctl, 'image width', { min: 224, max: 3840, step: 16, v: 1344, f: function (v) { return v + ' px'; } }, draw);
    var H = slider(s.ctl, 'image height', { min: 224, max: 2160, step: 16, v: 1008, f: function (v) { return v + ' px'; } }, draw);
    var nI = slider(s.ctl, 'images per sample', { min: 0, max: 8, step: 1, v: 1, f: function (v) { return String(v); } }, draw);
    var nF = slider(s.ctl, 'video frames (448 px, pairs merged)', { min: 0, max: 256, step: 8, v: 0, f: function (v) { return String(v); } }, draw);
    var nT = slider(s.ctl, 'text tokens', { min: 10, max: 8000, step: 10, v: 210, f: function (v) { return String(v); } }, draw);
    var nL = toggle(s.ctl, 'LLM', [['1', '1 B'], ['3', '3 B'], ['8', '8 B'], ['32', '32 B'], ['72', '72 B']], '8', draw);
    function draw() {
      var merge = +mg.get(), per = C.imageTokens({ mode: mode.get(), w: W.get(), h: H.get(), patch: 14, merge: merge, fixed: 336, tile: 448 });
      var img = per * nI.get(), vid = C.videoTokens(nF.get(), 2, C.gridTokens(448, 448, 14, merge)), txt = nT.get(), tot = img + vid + txt;
      var fl = C.vlmFlops(+nL.get() * 1e9, 0.6e9, img + vid, txt, merge, enc.get() === 'train');
      s.stage.innerHTML = ''; var bars = el('div', 'lab-bars lab-pad', '', s.stage), top = Math.max(tot, 8192);
      [['image tokens', img, 'c4'], ['video tokens', vid, 'c6'], ['text tokens', txt, 'c2'], ['whole sample', tot, 'acc']].forEach(function (b) {
        var rw = el('div', 'bar-row', '', bars); el('span', '', b[0], rw); var tr = el('span', 'br-track', '', rw); var i = el('i', '', '', tr);
        i.style.width = (100 * b[1] / top) + '%'; i.style.background = kcol(b[2]); el('span', 'br-v', Math.round(b[1]).toLocaleString('en-US'), rw);
      });
      var fit = tot <= 8192 ? '8K' : tot <= 32768 ? '32K' : tot <= 131072 ? '128K' : 'over 128K';
      readouts(s.read, [['tokens per image', per.toLocaleString('en-US')], ['visual share of sequence', pct((img + vid) / tot, 0)], ['encoder share of FLOPs', pct(fl.vitShare, 0)], ['training FLOPs / sample', sci(fl.llm + fl.vit)], ['smallest context that fits', fit, tot > 131072 ? 'warn' : '']]);
    }
    s.note.innerHTML = 'A ViT makes one feature per 14-pixel patch; merging 2×2 neighbours divides the count by four. Fixed resolution is cheap but unreadable for small text; native resolution follows the pixel count; tiling cuts a large image into 448-px crops plus a thumbnail. Only the text answer carries loss, so a sample that is 90 % visual tokens spends most of its compute on context. A frozen encoder costs only its forward pass.';
    draw(); REDRAW.push(draw);
  };

  // ================================================================== Ch 41 — pass@k, pass^k and error bars
  REG.passk = function (root) {
    var s = shell(root, 'passk');
    var mu = slider(s.ctl, 'mean success per attempt', { min: 0.05, max: 0.95, step: 0.01, v: 0.6, f: function (v) { return pct(v, 0); } }, draw);
    var cc = slider(s.ctl, 'tasks alike ↔ all-or-nothing', { min: 0.3, max: 30, log: true, v: 1.5, f: function (v) { return 'Beta conc. ' + v.toFixed(1); } }, draw);
    var N = slider(s.ctl, 'tasks in the benchmark', { min: 50, max: 5000, log: true, v: 500, snap: Math.round, f: function (v) { return String(Math.round(v)); } }, draw);
    var n = slider(s.ctl, 'trials per task', { min: 1, max: 32, step: 1, v: 1, f: function (v) { return String(v); } }, draw);
    function draw() {
      var m = mu.get(), c = cc.get(), K = [], at = [], hat = [];
      for (var k = 1; k <= 64; k = k < 4 ? k + 1 : Math.round(k * 1.25)) { var b = C.betaPass(m, c, k); K.push(k); at.push([k, b.at]); hat.push([k, b.hat]); }
      s.stage.innerHTML = '';
      var pl = plot(s.stage, { w: 680, h: 240, x: [1, 64], y: [0, 1], logx: true, xt: [1, 2, 4, 8, 16, 32, 64], xf: function (v) { return String(v); }, yt: [0, 0.25, 0.5, 0.75, 1], yf: function (v) { return pct(v, 0); }, xl: 'k attempts', yl: 'success' });
      pl.hline(m, 'var(--ink-4)'); pl.line(at, 'var(--c1)', 2.6); pl.line(hat, 'var(--c5)', 2.6);
      legend(s.stage, [['c1', 'pass@k — any of k succeeds'], ['c5', 'pass^k — all k succeed'], ['ink-4', 'pass@1']]);
      var se = C.passSE(m, c, n.get(), N.get()), b8 = C.betaPass(m, c, 8);
      readouts(s.read, [['pass@1 ± 95 % (task sample)', pct(m, 0) + ' ± ' + (196 * se.tasks).toFixed(1) + ' pts'], ['pass@8', pct(b8.at, 0)], ['pass^8', pct(b8.hat, 0), b8.hat < 0.5 * m ? 'warn' : ''], ['gap ranked right 95 % of runs', (164.5 * se.paired).toFixed(1) + ' pts', 164.5 * se.paired > 2 ? 'warn' : 'good']]);
    }
    s.note.innerHTML = 'Per-task success p follows a Beta distribution: a small concentration means tasks are mostly always- or never-solved, a large one that every task is equally hard. pass@k (any attempt succeeds) rises with k, pass^k (every attempt succeeds) falls; both start at pass@1. The ± is the uncertainty from which tasks the benchmark happens to contain — more trials shrink it only a little. Comparing two agents on the same tasks cancels task difficulty, so the gap you can resolve depends on trials × tasks.';
    draw(); REDRAW.push(draw);
  };

  // ------------------------------------------------------------------ boot
  $$('.lab[data-lab]').forEach(function (root) {
    var id = root.getAttribute('data-lab');
    if (!REG[id]) { root.innerHTML = '<div class="lab-head"><span class="lab-kind">lab</span><span class="lab-title">Unknown lab: ' + id + '</span></div>'; return; }
    try { REG[id](root); } catch (e) { root.innerHTML = '<div class="lab-head"><span class="lab-kind">lab</span><span class="lab-title">This lab failed to start</span><span class="lab-desc">' + String(e && e.message) + '</span></div>'; if (window.console) console.error(e); }
  });
  var rt = 0;
  document.addEventListener('tr:theme', function () { clearTimeout(rt); rt = setTimeout(function () { REDRAW.forEach(function (f) { try { f(); } catch (e) {} }); }, 30); });
  window.TRLABS = { REG: REG, TITLES: TITLES };
})();
