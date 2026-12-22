/* Training 101 — figures. Two kinds:
   1. plates: <figure class="plate" data-plate="NAME"><div class="fig"></div><figcaption>…</figcaption></figure>
   2. algorithm-plate figures: <figure class="algo" data-fig="NAME">; tr-ui.js calls TRFIG.algoState(name, box, state)
      as the reader steps through the pseudocode (state = the line's data-s, or -1 before the first line).
   Everything is SVG drawn with the theme's CSS variables, so it follows the theme switch without a redraw. */
(function () {
  'use strict';
  var C = window.TC || {};
  var NS = 'http://www.w3.org/2000/svg';
  function sv(tag, a, p) { var e = document.createElementNS(NS, tag); for (var k in a) if (a[k] !== undefined && a[k] !== null) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; }
  function tx(p, x, y, s, cls, anchor, fill) { var t = sv('text', { x: x, y: y, 'class': cls || 'sv-t', 'text-anchor': anchor || 'middle' }, p); t.textContent = s; if (fill) t.style.fill = fill; return t; }
  function K(k) { return k === 'acc' ? 'var(--acc)' : 'var(--' + (k || 'ink-4') + ')'; }
  function svgIn(box, w, h, label) { box.innerHTML = ''; var s = sv('svg', { viewBox: '0 0 ' + w + ' ' + h, role: 'img', 'aria-label': label || 'figure' }, box); defs(s); return s; }
  function defs(s) {
    var d = sv('defs', {}, s);
    [['ar', 'var(--ink-4)'], ['arA', 'var(--acc)']].forEach(function (m) {
      var mk = sv('marker', { id: m[0] + uid, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, d);
      sv('path', { d: 'M0 0L10 5L0 10z', fill: m[1] }, mk);
    });
  }
  var uid = 'm' + Math.floor(Math.random() * 1e6);

  // ------------------------------------------------------------ declarative flow graphs
  // F = { w, h, nodes: { id: [x, y, w, h, title, sub, colorKey] }, edges: [[from, to, label, opts]], states: [[ids...], ...], notes: [[x,y,text]] }
  function clipPt(n, tx_, ty_) { // intersection of the segment centre→(tx,ty) with the box
    var cx = n[0] + n[2] / 2, cy = n[1] + n[3] / 2, dx = tx_ - cx, dy = ty_ - cy;
    if (!dx && !dy) return [cx, cy];
    var sx = dx ? (n[2] / 2) / Math.abs(dx) : Infinity, sy = dy ? (n[3] / 2) / Math.abs(dy) : Infinity, s = Math.min(sx, sy);
    return [cx + dx * s, cy + dy * s];
  }
  function flow(box, F, state) {
    var s = svgIn(box, F.w, F.h, F.label), on = {};
    if (state !== undefined && state >= 0 && F.states && F.states[state]) F.states[state].forEach(function (id) { on[id] = true; });
    var any = state !== undefined && state >= 0;
    (F.groups || []).forEach(function (g) { // [x, y, w, h, label, colorKey]
      sv('rect', { x: g[0], y: g[1], width: g[2], height: g[3], rx: 12, fill: 'none', stroke: K(g[5] || 'rule-2'), 'stroke-dasharray': '5 5', 'stroke-width': 1.2 }, s);
      tx(s, g[0] + 10, g[1] + 15, g[4], 'sv-ms', 'start');
    });
    (F.edges || []).forEach(function (e, i) {
      var a = F.nodes[e[0]], b = F.nodes[e[1]], o = e[3] || {}, id = e[0] + '>' + e[1], hot = on[id];
      var pts;
      if (o.via) { pts = [clipPt(a, o.via[0][0], o.via[0][1])].concat(o.via).concat([clipPt(b, o.via[o.via.length - 1][0], o.via[o.via.length - 1][1])]); }
      else { var bc = [b[0] + b[2] / 2, b[1] + b[3] / 2], ac = [a[0] + a[2] / 2, a[1] + a[3] / 2]; pts = [clipPt(a, bc[0], bc[1]), clipPt(b, ac[0], ac[1])]; }
      var d = pts.map(function (p, j) { return (j ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1); }).join('');
      sv('path', { d: d, fill: 'none', stroke: hot ? 'var(--acc)' : 'var(--ink-4)', 'stroke-width': hot ? 2.4 : 1.4, 'stroke-dasharray': o.dash ? '5 4' : null, 'marker-end': 'url(#' + (hot ? 'arA' : 'ar') + uid + ')', opacity: any && !hot ? 0.45 : 1 }, s);
      if (e[2]) { var m = o.lp || [(pts[0][0] + pts[pts.length - 1][0]) / 2, (pts[0][1] + pts[pts.length - 1][1]) / 2 - 6]; tx(s, m[0], m[1], e[2], 'sv-ms', 'middle', hot ? 'var(--acc)' : null); }
    });
    Object.keys(F.nodes).forEach(function (id) {
      var n = F.nodes[id], hot = on[id], col = K(n[6]);
      var g = sv('g', { opacity: any && !hot ? 0.5 : 1 }, s);
      sv('rect', { x: n[0], y: n[1], width: n[2], height: n[3], rx: 9, fill: 'var(--surface)', stroke: hot ? 'var(--acc)' : 'var(--rule-2)', 'stroke-width': hot ? 2.4 : 1.2 }, g);
      sv('rect', { x: n[0], y: n[1], width: 5, height: n[3], rx: 2, fill: col }, g);
      var cy = n[1] + n[3] / 2 + (n[5] ? -3 : 4);
      tx(g, n[0] + n[2] / 2 + 2, cy, n[4], 'sv-tb');
      if (n[5]) tx(g, n[0] + n[2] / 2 + 2, cy + 15, n[5], 'sv-ms');
    });
    (F.notes || []).forEach(function (t) { tx(s, t[0], t[1], t[2], t[3] || 'sv-ms', t[4] || 'middle'); });
    return s;
  }

  var FLOWS = {
    // Ch 1 — one training step
    step: { w: 720, h: 200, label: 'One training step',
      nodes: { data: [10, 70, 100, 52, 'batch', 'x, y', 'c4'], fwd: [140, 70, 110, 52, 'forward', 'ŷ = f(x; θ)', 'c1'], loss: [280, 70, 100, 52, 'loss', 'L(ŷ, y)', 'c5'], bwd: [410, 70, 110, 52, 'backward', '∇θ L', 'c6'], opt: [550, 70, 120, 52, 'optimizer', 'θ ← θ − η·u', 'c2'], zero: [550, 150, 120, 36, 'zero_grad', '', 'ink-4'] },
      edges: [['data', 'fwd'], ['fwd', 'loss'], ['loss', 'bwd'], ['bwd', 'opt'], ['opt', 'zero', '', { dash: 1 }], ['opt', 'fwd', 'next step', { via: [[610, 30], [195, 30]], lp: [400, 24], dash: 1 }]],
      notes: [[300, 150, 'activations saved by forward, consumed by backward', 'sv-ms']],
      states: [['data'], ['data>fwd', 'fwd'], ['fwd>loss', 'loss'], ['loss>bwd', 'bwd'], ['bwd>opt', 'opt'], ['opt>zero', 'zero'], ['opt>fwd']] },
    // Ch 11 — mixed precision with loss scaling
    mp: { w: 720, h: 230, label: 'Mixed-precision step',
      nodes: { master: [10, 20, 130, 50, 'FP32 master θ', 'kept by optimizer', 'c2'], cast: [180, 20, 120, 50, 'cast', 'θ → BF16/FP16', 'c4'], fwd: [340, 20, 130, 50, 'forward', 'autocast ops', 'c1'], scale: [510, 20, 190, 50, 'loss × S', 'FP16 only', 'c5'], bwd: [510, 150, 190, 50, 'backward', 'low-precision grads', 'c6'], unscale: [300, 150, 170, 50, 'unscale, check inf', 'g / S; skip if inf', 'c5'], upd: [10, 150, 250, 50, 'update in FP32', 'θ ← θ − η·u(g)', 'c2'] },
      edges: [['master', 'cast'], ['cast', 'fwd'], ['fwd', 'scale'], ['scale', 'bwd'], ['bwd', 'unscale'], ['unscale', 'upd'], ['upd', 'master']],
      states: [['master'], ['master>cast', 'cast'], ['cast>fwd', 'fwd'], ['fwd>scale', 'scale'], ['scale>bwd', 'bwd'], ['bwd>unscale', 'unscale'], ['unscale>upd', 'upd'], ['upd>master', 'master']] },
    // Ch 17 — FSDP per-layer lifecycle
    fsdp: { w: 720, h: 230, label: 'FSDP unit lifecycle',
      nodes: { shard: [10, 90, 120, 52, 'sharded θ', '1/N per GPU', 'c2'], ag1: [160, 20, 150, 52, 'all-gather', 'full layer θ', 'c1'], fwd: [340, 20, 120, 52, 'forward', 'then free θ', 'c1'], ag2: [160, 160, 150, 52, 'all-gather', 'again for backward', 'c6'], bwd: [340, 160, 120, 52, 'backward', 'full-size ∇θ', 'c6'], rs: [490, 160, 140, 52, 'reduce-scatter', '∇θ shard', 'c5'], step: [490, 90, 140, 52, 'optimizer', 'on own shard', 'c2'] },
      edges: [['shard', 'ag1'], ['ag1', 'fwd'], ['shard', 'ag2'], ['ag2', 'bwd'], ['bwd', 'rs'], ['rs', 'step'], ['step', 'shard', '', { via: [[560, 76], [70, 76]], dash: 1 }]],
      states: [['shard'], ['shard>ag1', 'ag1'], ['ag1>fwd', 'fwd'], ['shard>ag2', 'ag2'], ['ag2>bwd', 'bwd'], ['bwd>rs', 'rs'], ['rs>step', 'step'], ['step>shard', 'shard']] },
    // Ch 23 — the lifecycle
    lifecycle: { w: 760, h: 250, label: 'The LLM training lifecycle',
      groups: [[4, 8, 300, 236, 'pre-training: ~90 %+ of compute', 'c1'], [312, 8, 444, 236, 'post-training: small data, many stages', 'c5']],
      nodes: { pre: [18, 40, 130, 56, 'pre-training', '10–40 T tokens', 'c1'], mid: [160, 40, 130, 56, 'mid-training', 'anneal, long ctx', 'c2'], sft: [326, 40, 120, 56, 'SFT', '10⁵–10⁷ examples', 'c4'], pref: [460, 40, 130, 56, 'preference opt.', 'DPO / RLHF', 'c5'], rl: [604, 40, 136, 56, 'RL (verifiable)', 'GRPO family', 'c6'], dist: [326, 150, 200, 56, 'distillation', 'big → small models', 'c3'], qad: [540, 150, 200, 56, 'QAT / QAD', 'for 8- or 4-bit serving', 'c3'], base: [18, 150, 272, 56, 'base model', 'next-token predictor', 'ink-4'] },
      edges: [['pre', 'mid'], ['mid', 'sft'], ['sft', 'pref'], ['pref', 'rl'], ['mid', 'base', '', { dash: 1 }], ['rl', 'qad', '', { dash: 1 }], ['pref', 'dist', '', { dash: 1 }]] },
    // Ch 30 — the RL loop
    rlloop: { w: 740, h: 240, label: 'Training loop for RL with verifiable rewards',
      nodes: { prompts: [10, 90, 110, 52, 'prompts', 'with answers/tests', 'c4'], gen: [160, 20, 170, 52, 'rollout engine', 'G samples per prompt', 'c1'], rew: [380, 20, 150, 52, 'reward', 'verifier / tests', 'c2'], adv: [570, 20, 150, 52, 'advantages', 'group-normalised', 'c6'], train: [480, 160, 170, 52, 'trainer', 'clipped policy loss', 'c5'], sync: [200, 160, 180, 52, 'weight sync', 'trainer → engine', 'c3'] },
      edges: [['prompts', 'gen'], ['gen', 'rew'], ['rew', 'adv'], ['adv', 'train'], ['train', 'sync'], ['sync', 'gen']],
      states: [['prompts'], ['prompts>gen', 'gen'], ['gen>rew', 'rew'], ['rew>adv', 'adv'], ['adv>train', 'train'], ['train>sync', 'sync'], ['sync>gen', 'gen']] },
    // Ch 31 — logit distillation
    kd: { w: 720, h: 200, label: 'Logit distillation',
      nodes: { x: [10, 74, 90, 50, 'input', 'tokens', 'c4'], t: [150, 14, 150, 50, 'teacher', 'frozen, large', 'c1'], st: [150, 136, 150, 50, 'student', 'trainable', 'c5'], pt: [350, 14, 140, 50, 'softmax(z/T)', 'soft targets', 'c1'], ps: [350, 136, 140, 50, 'softmax(z/T)', 'student dist.', 'c5'], kl: [540, 74, 170, 50, 'T² · KL(p_T ‖ p_S)', '+ (1−α)·CE(y)', 'acc'] },
      edges: [['x', 't'], ['x', 'st'], ['t', 'pt'], ['st', 'ps'], ['pt', 'kl'], ['ps', 'kl'], ['kl', 'st', 'gradient', { via: [[625, 186], [225, 196]], dash: 1, lp: [430, 194] }]] },
    // Ch 32 — QAT graph
    qat: { w: 740, h: 210, label: 'A QAT forward pass',
      nodes: { w: [10, 20, 130, 50, 'FP32 weights', 'latent, trained', 'c2'], fqw: [180, 20, 150, 50, 'fake-quant W', 'round(W/s)·s', 'c3'], conv: [370, 80, 140, 50, 'conv / matmul', 'BN folded in', 'c1'], x: [10, 140, 130, 50, 'activations', 'from layer l−1', 'c4'], fqa: [180, 140, 150, 50, 'fake-quant A', 'observer / LSQ', 'c3'], out: [560, 80, 160, 50, 'next layer', 'STE in backward', 'c6'] },
      edges: [['w', 'fqw'], ['fqw', 'conv'], ['x', 'fqa'], ['fqa', 'conv'], ['conv', 'out']],
      states: [['w'], ['w>fqw', 'fqw'], ['x', 'x>fqa', 'fqa'], ['fqw>conv', 'fqa>conv', 'conv'], ['conv>out', 'out']] },
    // Ch 33 — QAD
    qad: { w: 740, h: 230, label: 'Quantization-aware distillation',
      nodes: { x: [6, 88, 126, 52, 'text batch', 'prompts + responses', 'c4'], tch: [150, 18, 180, 52, 'teacher', 'BF16 model, frozen', 'c1'], stu: [150, 158, 180, 52, 'student', 'same model, fake-quant', 'c3'], kl: [380, 88, 170, 52, 'KL(p_T ‖ p_S)', 'per token, T = 1', 'acc'], upd: [590, 158, 140, 52, 'update', 'BF16 master', 'c2'], ser: [590, 18, 140, 52, 'export', 'NVFP4 / INT4', 'c5'] },
      edges: [['x', 'tch'], ['x', 'stu'], ['tch', 'kl'], ['stu', 'kl'], ['kl', 'upd'], ['upd', 'stu', '', { via: [[660, 222], [240, 222]], dash: 1 }], ['upd', 'ser', '', { dash: 1 }]],
      states: [['x'], ['x>tch', 'tch'], ['x>stu', 'stu'], ['tch>kl', 'stu>kl', 'kl'], ['kl>upd', 'upd'], ['upd>stu', 'stu'], ['upd>ser', 'ser']] },
    // Ch 40 — an encoder + projector VLM; state = training stage, highlighted modules are trained
    vlm: { w: 740, h: 230, label: 'An encoder + projector vision-language model and what each stage trains',
      nodes: { img: [10, 20, 110, 52, 'image', 'pixels, any size', 'c4'], vit: [150, 20, 150, 52, 'vision encoder', 'ViT over patches', 'c1'], proj: [330, 20, 150, 52, 'projector', '2×2 merge + MLP', 'c3'], txt: [10, 150, 110, 52, 'text', 'prompt + answer', 'c4'], llm: [330, 150, 170, 52, 'language model', 'decoder', 'c2'], loss: [560, 150, 160, 52, 'loss', 'on text tokens only', 'c5'] },
      edges: [['img', 'vit'], ['vit', 'proj'], ['proj', 'llm', 'visual tokens', { lp: [458, 116] }], ['txt', 'llm', 'text tokens'], ['llm', 'loss']],
      notes: [[620, 52, 'highlighted = trained', 'sv-ms'], [620, 70, 'dimmed = frozen', 'sv-ms']],
      states: [['proj', 'loss', 'proj>llm', 'llm>loss'], ['vit', 'proj', 'llm', 'loss', 'img>vit', 'vit>proj', 'proj>llm', 'txt>llm', 'llm>loss'], ['proj', 'llm', 'loss', 'proj>llm', 'txt>llm', 'llm>loss'], ['llm', 'loss', 'txt>llm', 'llm>loss']] },
    // Ch 41 — multi-turn agentic RL
    agentloop: { w: 740, h: 240, label: 'Training loop for multi-turn agentic RL',
      nodes: { tasks: [10, 90, 110, 52, 'tasks', 'with checkers', 'c4'], pol: [160, 20, 170, 52, 'policy (engine)', 'next model turn', 'c1'], env: [160, 170, 170, 52, 'environments', 'G sandboxes per task', 'c3'], chk: [380, 170, 150, 52, 'checker', 'tests · state · answer', 'c2'], adv: [575, 170, 150, 52, 'advantages', 'within each task', 'c6'], train: [430, 20, 200, 52, 'trainer', 'loss on model tokens only', 'c5'] },
      edges: [['tasks', 'env'], ['pol', 'env', 'action', { via: [[212, 121]], lp: [182, 125] }], ['env', 'pol', 'observation', { via: [[278, 121]], lp: [322, 125] }], ['env', 'chk', 'final state', { lp: [365, 162] }], ['chk', 'adv'], ['adv', 'train'], ['train', 'pol', 'weight sync']],
      states: [['tasks', 'tasks>env', 'env'], ['pol', 'pol>env'], ['env', 'env>pol'], ['chk', 'env>chk'], ['adv', 'chk>adv'], ['train', 'adv>train', 'train>pol']] },
    // Ch 18 — Megatron MLP
    tp: { w: 740, h: 230, label: 'Tensor-parallel MLP',
      nodes: { x: [10, 88, 90, 52, 'X', 'replicated', 'c4'], f: [120, 88, 60, 52, 'f', 'identity', 'ink-3'], a1: [210, 18, 140, 52, 'X·A₁', 'GPU 0: columns', 'c1'], a2: [210, 158, 140, 52, 'X·A₂', 'GPU 1: columns', 'c1'], b1: [390, 18, 140, 52, 'GeLU(·)·B₁', 'GPU 0: rows', 'c5'], b2: [390, 158, 140, 52, 'GeLU(·)·B₂', 'GPU 1: rows', 'c5'], g: [570, 88, 70, 52, 'g', 'all-reduce', 'acc'], y: [660, 88, 70, 52, 'Y', '', 'c4'] },
      edges: [['x', 'f'], ['f', 'a1'], ['f', 'a2'], ['a1', 'b1'], ['a2', 'b2'], ['b1', 'g'], ['b2', 'g'], ['g', 'y']],
      notes: [[370, 124, 'no communication between the two matmuls', 'sv-ms']] }
  };

  // ------------------------------------------------------------ custom figures
  var DRAW = {};
  // Ch 11 — bit layouts of the training formats
  DRAW.formats = function (box) {
    var F = [['FP32', 1, 8, 23, '±3.4e38', '≈7.2 digits'], ['TF32', 1, 8, 10, '±3.4e38', 'tensor-core input'], ['BF16', 1, 8, 7, '±3.4e38', 'FP32 range, 3 digits'], ['FP16', 1, 5, 10, '±65 504', 'needs loss scaling'], ['FP8 E4M3', 1, 4, 3, '±448', 'forward (weights, acts)'], ['FP8 E5M2', 1, 5, 2, '±57 344', 'gradients'], ['FP4 E2M1', 1, 2, 1, '±6', 'with block scales']];
    var W = 760, cell = 15.5, x0 = 104, H = 26 + F.length * 34, s = svgIn(box, W, H, 'Bit layouts of training number formats');
    F.forEach(function (f, i) {
      var y = 16 + i * 34; tx(s, 8, y + 15, f[0], 'sv-tb', 'start');
      var bits = [['c5', f[1]], ['c1', f[2]], ['c2', f[3]]], x = x0;
      bits.forEach(function (b) { for (var k = 0; k < b[1]; k++) { sv('rect', { x: x, y: y, width: cell - 2, height: 20, rx: 3, fill: K(b[0]), opacity: 0.85 }, s); x += cell; } });
      tx(s, x + 8, y + 14, f[4] + ' · ' + f[5], 'sv-m', 'start');
    });
    var ly = H - 6; [['c5', 'sign'], ['c1', 'exponent (range)'], ['c2', 'mantissa (precision)']].forEach(function (l, i) { sv('rect', { x: 104 + i * 170, y: ly - 10, width: 12, height: 12, rx: 3, fill: K(l[0]) }, s); tx(s, 122 + i * 170, ly, l[1], 'sv-m', 'start'); });
  };
  // Ch 12 — bytes per parameter for mixed-precision AdamW
  DRAW.memstack = function (box) {
    var s = svgIn(box, 760, 170, 'Bytes per parameter in mixed-precision AdamW training');
    var parts = [['BF16 weights', 2, 'c1'], ['BF16 grads', 2, 'c6'], ['FP32 master', 4, 'c2'], ['Adam m (FP32)', 4, 'c5'], ['Adam v (FP32)', 4, 'c4']], x = 20, u = 44;
    parts.forEach(function (p) { sv('rect', { x: x, y: 40, width: p[1] * u - 4, height: 54, rx: 8, fill: K(p[2]), opacity: 0.88 }, s); tx(s, x + (p[1] * u - 4) / 2, 72, p[1] + ' B', 'sv-tb', 'middle', 'var(--surface)'); tx(s, x + (p[1] * u - 4) / 2, 114, p[0], 'sv-ms'); x += p[1] * u; });
    tx(s, x + 14, 66, '= 16 bytes', 'sv-tb', 'start'); tx(s, x + 14, 84, 'per parameter', 'sv-m', 'start');
    tx(s, 20, 24, 'model states only — activations come on top and grow with batch × sequence', 'sv-m', 'start');
    tx(s, 20, 150, '8 B model → 128 GB of states: more than one 80 GB GPU before a single activation is stored', 'sv-m', 'start');
  };
  // Ch 15 — the collectives
  DRAW.collectives = function (box) {
    var s = svgIn(box, 780, 330, 'The collective operations');
    var ops = [['broadcast', 'one → all'], ['reduce', 'all → one (sum)'], ['all-reduce', 'sum, everyone gets it'], ['reduce-scatter', 'sum, each gets 1/n'], ['all-gather', 'each 1/n → everyone'], ['all-to-all', 'transpose of chunks']];
    var col = ['c1', 'c5', 'c2', 'c4'];
    ops.forEach(function (o, i) {
      var gx = 10 + (i % 3) * 258, gy = 10 + Math.floor(i / 3) * 160;
      sv('rect', { x: gx, y: gy, width: 248, height: 150, rx: 12, 'class': 'sv-box' }, s);
      tx(s, gx + 12, gy + 20, o[0], 'sv-tb', 'start'); tx(s, gx + 236, gy + 20, o[1], 'sv-ms', 'end');
      for (var side = 0; side < 2; side++) for (var r = 0; r < 4; r++) {
        var bx = gx + 14 + side * 130, by = gy + 34 + r * 27; tx(s, bx + 6, by + 14, 'r' + r, 'sv-ms', 'start');
        for (var c = 0; c < 4; c++) {
          var cx = bx + 26 + c * 22, fill = null, k;
          if (side === 0) { // before
            if (o[0] === 'broadcast') fill = r === 0 ? col[0] : null;
            else if (o[0] === 'all-gather') fill = c === r ? col[r] : null;
            else if (o[0] === 'all-to-all') fill = col[r];
            else fill = col[r];
          } else { // after
            if (o[0] === 'broadcast') fill = col[0];
            else if (o[0] === 'reduce') fill = r === 0 ? 'acc' : null;
            else if (o[0] === 'all-reduce') fill = 'acc';
            else if (o[0] === 'reduce-scatter') fill = c === r ? 'acc' : null;
            else if (o[0] === 'all-gather') fill = col[c];
            else if (o[0] === 'all-to-all') fill = col[c];
          }
          sv('rect', { x: cx, y: by + 2, width: 19, height: 17, rx: 3, fill: fill ? K(fill) : 'var(--sunk)', stroke: fill ? 'none' : 'var(--rule-2)', opacity: fill ? 0.85 : 1 }, s);
          if (side === 1 && o[0] === 'all-to-all') { k = sv('text', { x: cx + 9.5, y: by + 14, 'class': 'sv-ms', 'text-anchor': 'middle' }, s); k.textContent = c; k.style.fill = 'var(--surface)'; }
        }
      }
      sv('path', { d: 'M' + (gx + 122) + ' ' + (gy + 88) + 'h12', stroke: 'var(--ink-3)', 'stroke-width': 1.6, 'marker-end': 'url(#ar' + uid + ')' }, s);
    });
  };
  // Ch 17 — ZeRO stages (interactive)
  DRAW.zero = function (box, st) {
    var stage = st === undefined ? 3 : st, s = svgIn(box, 760, 250, 'ZeRO stages: what each GPU stores');
    var n = 4, rows = [['parameters', 'c1', 3], ['gradients', 'c6', 2], ['optimizer states', 'c5', 1]];
    tx(s, 10, 20, stage === 0 ? 'DDP / ZeRO-0: every GPU stores everything' : 'ZeRO-' + stage + ': ' + ['', 'optimizer states sharded', 'states + gradients sharded', 'states + gradients + parameters sharded (FSDP)'][stage], 'sv-tb', 'start');
    for (var g = 0; g < n; g++) {
      var gx = 10 + g * 186; sv('rect', { x: gx, y: 34, width: 176, height: 200, rx: 12, 'class': 'sv-box' }, s); tx(s, gx + 88, 54, 'GPU ' + g, 'sv-m');
      rows.forEach(function (r, i) {
        var y = 66 + i * 54, sh = stage >= r[2], wFull = 156, unit = wFull / n;
        tx(s, gx + 10, y + 10, r[0], 'sv-ms', 'start');
        for (var c = 0; c < n; c++) { var own = !sh || c === g; sv('rect', { x: gx + 10 + c * unit, y: y + 16, width: unit - 3, height: 22, rx: 4, fill: own ? K(r[1]) : 'var(--sunk)', opacity: own ? 0.85 : 1, stroke: own ? 'none' : 'var(--rule)' }, s); }
      });
    }
  };
  // Ch 21 — a 2-node device mesh, highlight one parallel dimension
  DRAW.mesh = function (box, st) {
    var dim = ['tp', 'pp', 'dp'][st === undefined ? 0 : st] || 'tp', s = svgIn(box, 760, 260, 'A device mesh');
    // 32 GPUs: 4 nodes × 8; mesh (dp=2, pp=2, tp=8): rank = ((d*2)+p)*8 + t
    tx(s, 10, 20, { tp: 'TP groups: 8 GPUs inside a node (NVLink)', pp: 'PP groups: the same TP slot across 2 nodes', dp: 'DP groups: replicas of the whole pipeline' }[dim], 'sv-tb', 'start');
    var cols = ['c1', 'c5', 'c2', 'c4', 'c6', 'c3', 'acc', 'ink-3'];
    for (var node = 0; node < 4; node++) {
      var nx = 10 + node * 186; sv('rect', { x: nx, y: 34, width: 176, height: 210, rx: 12, 'class': 'sv-box' }, s); tx(s, nx + 88, 52, 'node ' + node, 'sv-m');
      for (var t = 0; t < 8; t++) {
        var rank = node * 8 + t, d = Math.floor(node / 2), p = node % 2, grp = dim === 'tp' ? node : dim === 'pp' ? d * 8 + t : p * 8 + t;
        var cx = nx + 14 + (t % 4) * 40, cy = 66 + Math.floor(t / 4) * 84;
        sv('rect', { x: cx, y: cy, width: 34, height: 70, rx: 6, fill: K(cols[grp % cols.length]), opacity: 0.8 }, s);
        var tt = tx(s, cx + 17, cy + 30, 'g' + rank, 'sv-ms'); tt.style.fill = 'var(--surface)';
        var t2 = tx(s, cx + 17, cy + 46, 'd' + d + 'p' + p + 't' + t, 'sv-ms'); t2.style.fill = 'var(--surface)'; t2.style.fontSize = '7.5px';
      }
    }
  };
  // Ch 15 — ring all-reduce, state = step
  DRAW.ring = function (box, st) {
    var n = 4, step = Math.max(0, st === undefined ? 0 : st), state = C.ringState ? C.ringState(n, step) : null, s = svgIn(box, 380, 300, 'Ring all-reduce state');
    if (!state) return;
    var cols = ['c1', 'c5', 'c2', 'c4'], full = (1 << n) - 1, R = 100, cx = 190, cy = 160;
    tx(s, 190, 20, step === 0 ? 'start' : step <= n - 1 ? 'reduce-scatter ' + step + '/' + (n - 1) : 'all-gather ' + (step - n + 1) + '/' + (n - 1), 'sv-tb');
    sv('circle', { cx: cx, cy: cy, r: R, fill: 'none', stroke: 'var(--rule-2)', 'stroke-dasharray': '4 5' }, s);
    for (var r = 0; r < n; r++) {
      var a = -Math.PI / 2 + r * 2 * Math.PI / n, x = cx + R * Math.cos(a) - 50, y = cy + R * Math.sin(a) - 22;
      sv('rect', { x: x, y: y, width: 100, height: 44, rx: 8, fill: 'var(--surface)', stroke: 'var(--rule-2)' }, s);
      tx(s, x + 50, y - 4, 'rank ' + r, 'sv-ms');
      for (var c = 0; c < n; c++) {
        var m = state[r][c], cnt = 0; for (var q = 0; q < n; q++) if (m & (1 << q)) cnt++;
        var bx = x + 8 + c * 22; sv('rect', { x: bx, y: y + 8, width: 19, height: 28, rx: 3, fill: 'var(--sunk)' }, s);
        sv('rect', { x: bx, y: y + 8 + 28 * (1 - cnt / n), width: 19, height: 28 * cnt / n, rx: 3, fill: m === full ? 'var(--acc)' : K(cols[c]), opacity: 0.85 }, s);
      }
    }
  };
  // Ch 19 — 1F1B on 4 stages, state = time slot
  DRAW.pp = function (box, st) {
    var s = svgIn(box, 380, 190, '1F1B pipeline'); if (!C.pipeline) return;
    var r = C.pipeline('1f1b', 4, 6, 1, 1, 2), sx = 340 / r.span, t = st === undefined || st < 0 ? r.span : st;
    for (var d = 0; d < 4; d++) { tx(s, 6, 36 + d * 36, 'S' + d, 'sv-ms', 'start'); sv('rect', { x: 30, y: 20 + d * 36, width: 340, height: 26, rx: 4, fill: 'var(--sunk)' }, s); }
    r.ops.forEach(function (o) { if (o.s >= t) return; var x = 30 + o.s * sx, w = (Math.min(o.e, t) - o.s) * sx - 1; sv('rect', { x: x, y: 21 + o.d * 36, width: Math.max(1, w), height: 24, rx: 3, fill: o.t === 'F' ? 'var(--c1)' : 'var(--c5)' }, s); if (w > 10) { var q = tx(s, x + w / 2, 37 + o.d * 36, String(o.mb + 1), 'sv-ms'); q.style.fill = 'var(--surface)'; } });
    sv('line', { x1: 30 + Math.min(t, r.span) * sx, x2: 30 + Math.min(t, r.span) * sx, y1: 14, y2: 168, stroke: 'var(--acc)', 'stroke-width': 1.5 }, s);
    tx(s, 30, 184, 'forward', 'sv-ms', 'start', 'var(--c1)'); tx(s, 100, 184, 'backward', 'sv-ms', 'start', 'var(--c5)');
  };
  // Ch 12 — activation checkpointing: memory over the step
  DRAW.ckpt = function (box) {
    var s = svgIn(box, 760, 230, 'Activation memory during one step, with and without checkpointing');
    var L = 12, W = 700, x0 = 50, H = 160, y0 = 190, n = 2 * L, dx = W / n;
    sv('path', { d: 'M' + x0 + ' 20V' + y0 + 'H' + (x0 + W), 'class': 'sv-axis' }, s);
    tx(s, x0 + W / 2, 222, 'forward through 12 layers, then backward', 'sv-m'); tx(s, 16, 30, 'memory', 'sv-ms', 'start');
    var none = [], ck = [], unit = H / L, B = 0.08; // a segment boundary (one layer input) is ~1/17 of a layer's activations
    for (var i = 0; i <= n; i++) {
      var a = i <= L ? i : n - i; none.push([x0 + i * dx, y0 - unit * a]);
      var m2 = i <= L ? Math.floor(i / 4) * B + (i % 4 ? 1 : 0) : (Math.ceil((n - i) / 4) - 1) * B + (((n - i) - 1) % 4 + 1) * ((n - i) > 0 ? 1 : 0);
      ck.push([x0 + i * dx, y0 - unit * Math.max(0, m2)]);
    }
    var path = function (p) { return p.map(function (q, j) { return (j ? 'L' : 'M') + q[0].toFixed(1) + ' ' + q[1].toFixed(1); }).join(''); };
    sv('path', { d: path(none) + 'V' + y0 + 'H' + x0 + 'z', fill: 'var(--c5)', opacity: 0.12 }, s); sv('path', { d: path(none), stroke: 'var(--c5)', 'stroke-width': 2.4, fill: 'none' }, s);
    sv('path', { d: path(ck) + 'V' + y0 + 'H' + x0 + 'z', fill: 'var(--c2)', opacity: 0.16 }, s); sv('path', { d: path(ck), stroke: 'var(--c2)', 'stroke-width': 2.4, fill: 'none' }, s);
    tx(s, x0 + L * dx, y0 - H - 6, 'peak: all 12 layers stored', 'sv-ms', 'middle', 'var(--c5)');
    tx(s, x0 + L * dx + 70, y0 - unit * 5.2, 'checkpoint every 4 layers: keep only segment inputs,', 'sv-ms', 'start', 'var(--c2)');
    tx(s, x0 + L * dx + 70, y0 - unit * 5.2 + 13, 're-run each segment’s forward during backward (≈ +1 forward)', 'sv-ms', 'start', 'var(--c2)');
  };
  // Ch 14 — anatomy of a loss curve
  DRAW.losscurve = function (box) {
    var s = svgIn(box, 760, 250, 'Anatomy of a training loss curve'), x0 = 50, W = 690, y0 = 210, H = 180, pts = [], r = C.rng ? C.rng(4) : Math.random;
    sv('path', { d: 'M' + x0 + ' 20V' + y0 + 'H' + (x0 + W), 'class': 'sv-axis' }, s);
    for (var i = 0; i <= 300; i++) {
      var u = i / 300, base = 0.22 + 0.78 * Math.exp(-u * 9) + 0.18 * Math.exp(-u * 1.6);
      if (u > 0.82) base -= 0.11 * Math.pow((u - 0.82) / 0.18, 0.8);
      if (i > 120 && i < 128) base += 0.24 * Math.exp(-(i - 121) * 0.6);
      base += ((C.gauss ? C.gauss(r) : 0) * 0.012) * (1 - u * 0.5);
      pts.push([x0 + u * W, y0 - H * Math.min(1, base)]);
    }
    sv('path', { d: pts.map(function (q, j) { return (j ? 'L' : 'M') + q[0].toFixed(1) + ' ' + q[1].toFixed(1); }).join(''), stroke: 'var(--acc)', 'stroke-width': 2, fill: 'none' }, s);
    var lab = function (x, y, t1, t2) { tx(s, x, y, t1, 'sv-tb', 'start'); if (t2) tx(s, x, y + 14, t2, 'sv-ms', 'start'); };
    lab(x0 + 40, 40, 'fast initial drop', 'unigram statistics, easy patterns');
    lab(x0 + 0.36 * W, 90, 'loss spike', 'bad batch, LR too high, logit growth');
    lab(x0 + 0.5 * W, 150, 'long slow plateau', 'most of the compute lives here');
    lab(x0 + 0.66 * W, 196, 'cooldown drop', 'LR decays → loss falls');
    tx(s, x0 + W / 2, 244, 'training tokens', 'sv-m');
  };

  // ------------------------------------------------------------ public API
  function draw(name, box, state) {
    if (FLOWS[name]) return flow(box, FLOWS[name], state);
    if (DRAW[name]) return DRAW[name](box, state);
    box.textContent = 'missing figure: ' + name;
  }
  window.TRFIG = {
    algoState: function (name, box, state) { if (!box) return; draw(name, box, state); },
    draw: draw, FLOWS: FLOWS, DRAW: DRAW
  };
  // plates; data-states="label1|label2|…" adds buttons that step the figure's state
  Array.prototype.forEach.call(document.querySelectorAll('figure.plate[data-plate]'), function (fig) {
    var name = fig.getAttribute('data-plate'), box = fig.querySelector('.fig') || fig.insertBefore(document.createElement('div'), fig.firstChild);
    box.className = 'fig';
    var labels = (fig.getAttribute('data-states') || '').split('|').filter(Boolean), cur = +(fig.getAttribute('data-state') || (labels.length ? 0 : -1));
    var target = box;
    if (labels.length) {
      var ctl = document.createElement('div'); ctl.className = 'fig-ctl'; box.appendChild(ctl);
      target = document.createElement('div'); box.appendChild(target);
      labels.forEach(function (l, i) { var b = document.createElement('button'); b.type = 'button'; b.textContent = l; b.addEventListener('click', function () { cur = i; paint(); }); ctl.appendChild(b); });
      var paint = function () { Array.prototype.forEach.call(ctl.children, function (b, i) { b.setAttribute('aria-pressed', String(i === cur)); }); draw(name, target, cur); };
      paint();
    } else draw(name, target, cur);
  });
  // algorithm plates with a figure get a holder for it
  Array.prototype.forEach.call(document.querySelectorAll('figure.algo[data-fig]'), function (fig) {
    // the figure gets a full-width strip under the code and the note
    Array.prototype.forEach.call(fig.querySelectorAll('.algo-note .algo-fig'), function (x) { x.parentNode.removeChild(x); });
    if (!fig.querySelector(':scope > .algo-fig')) { var f = document.createElement('div'); f.className = 'algo-fig'; fig.appendChild(f); }
  });
  document.dispatchEvent(new CustomEvent('tr:figs-ready'));
})();
