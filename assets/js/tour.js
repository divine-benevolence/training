/* The Big Picture: one drawing, and a camera that moves over it as you scroll. The same file is used by several guides.
   A guide's bigpic.js calls BP.world({ w, h, draw(svg, V), stops: [{ box: [x, y, w, h], on: ['id'] }] }).
   The text is ordinary HTML, written by _includes/tour.html from _data/bigpic.yml: without JavaScript it still reads. */
(function (root) {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg', V = {};
  var still = root.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  function add(el, kids) { [].concat(kids == null ? [] : kids).forEach(function (k) { if (k == null || k === false) return; if (Array.isArray(k)) add(el, k); else el.appendChild(typeof k === 'object' ? k : document.createTextNode(k)); }); return el; }
  V.s = function (tag, at, kids) { var e = document.createElementNS(NS, tag); for (var k in at || {}) if (at[k] != null) { if (k === 'on') for (var ev in at.on) e.addEventListener(ev, at.on[ev]); else e.setAttribute(k, at[k]); } return add(e, kids); };
  V.h = function (tag, at, kids) { var e = document.createElement(tag); for (var k in at || {}) if (at[k] != null) { if (k === 'on') for (var ev in at.on) e.addEventListener(ev, at.on[ev]); else if (k === 'html') e.innerHTML = at[k]; else e.setAttribute(k, at[k]); } return add(e, kids); };
  V.svg = function (w, h, kids, at) { at = at || {}; at.viewBox = '0 0 ' + w + ' ' + h; at.role = 'img'; at.class = 'v ' + (at.class || ''); return V.s('svg', at, kids); };
  V.g = function (x, y, kids, at) { at = at || {}; at.transform = 'translate(' + x + ' ' + y + ')'; return V.s('g', at, kids); };
  V.rect = function (x, y, w, h, c, at) { at = at || {}; at.x = x; at.y = y; at.width = Math.max(0, w); at.height = Math.max(0, h); at.class = c; return V.s('rect', at); };
  V.line = function (x1, y1, x2, y2, c, at) { at = at || {}; at.x1 = x1; at.y1 = y1; at.x2 = x2; at.y2 = y2; at.class = c || 'ln'; return V.s('line', at); };
  V.path = function (d, c, at) { at = at || {}; at.d = d; at.class = c || 'ln'; return V.s('path', at); };
  V.dot = function (x, y, r, c, at) { at = at || {}; at.cx = x; at.cy = y; at.r = r; at.class = c; return V.s('circle', at); };
  /* text: c = classes ("m" mid anchor, "e" end anchor, "b" bold, "sm", "mo" mono, "dim") */
  V.t = function (x, y, str, c, at) { at = at || {}; at.x = x; at.y = y; at.class = 'tx ' + (c || ''); return V.s('text', at, String(str)); };
  /* wrapped text, n characters per line */
  V.tw = function (x, y, str, n, lh, c) { var ws = String(str).split(' '), ls = [''], g = []; ws.forEach(function (w) { var l = ls.length - 1; if ((ls[l] + ' ' + w).length > n && ls[l]) ls.push(w); else ls[l] += (ls[l] ? ' ' : '') + w; }); ls.forEach(function (l, i) { g.push(V.t(x, y + i * lh, l, c)); }); return g; };
  V.arrow = function (x1, y1, x2, y2, c) { var a = Math.atan2(y2 - y1, x2 - x1), s = 6; return V.s('g', { class: 'ar ' + (c || '') }, [V.line(x1, y1, x2 - s * .7 * Math.cos(a), y2 - s * .7 * Math.sin(a), 'ln'), V.path('M' + x2 + ' ' + y2 + 'L' + (x2 - s * Math.cos(a - .45)) + ' ' + (y2 - s * Math.sin(a - .45)) + 'L' + (x2 - s * Math.cos(a + .45)) + ' ' + (y2 - s * Math.sin(a + .45)) + 'Z', 'hd2')]); };
  V.lin = function (a, b, c, d) { return function (x) { return c + (x - a) / (b - a) * (d - c); }; };
  V.log = function (a, b, c, d) { var la = Math.log(a), lb = Math.log(b); return function (x) { return c + (Math.log(x) - la) / (lb - la) * (d - c); }; };
  V.poly = function (pts) { return 'M' + pts.map(function (p) { return p[0].toFixed(1) + ' ' + p[1].toFixed(1); }).join('L'); };
  V.fmt = function (n, d) { if (!isFinite(n)) return '∞'; var a = Math.abs(n); if (d == null) d = a >= 100 ? 0 : a >= 10 ? 1 : 2; return n.toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: 0 }); };
  V.si = function (n) { var u = ['', 'K', 'M', 'B', 'T'], i = 0; while (Math.abs(n) >= 1000 && i < 4) { n /= 1000; i++; } return V.fmt(n, n < 10 ? 2 : n < 100 ? 1 : 0) + u[i]; };
  V.rng = function (seed) { var a = seed >>> 0; return function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; };
  V.tour = function (el, world) {
    var stage = el.querySelector('.tour-stage'), cards = [].slice.call(el.querySelectorAll('.stop-card')), svg = V.svg(world.w, world.h, null, { class: 'world', preserveAspectRatio: 'xMidYMid meet' });
    world.draw(svg, V); stage.insertBefore(svg, stage.firstChild);
    var cur = -1, from = [0, 0, world.w, world.h], to = from.slice(), t0 = 0, raf = 0, now = from.slice();
    var dots = V.h('div', { class: 'tour-dots', 'aria-hidden': 'true' }, cards.map(function (c, i) { return V.h('i', { on: { click: function () { c.scrollIntoView({ block: 'center', behavior: still ? 'auto' : 'smooth' }); } } }); })); stage.appendChild(dots);
    function ease(t) { return t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }
    function frame(ts) { var p = still ? 1 : Math.min(1, (ts - t0) / 1100), e = ease(p); var q = Math.pow(to[2] / from[2], e), z = Math.abs(to[2] - from[2]) < from[2] * .02 ? e : (from[2] * q - from[2]) / (to[2] - from[2]); now = from.map(function (a, i) { return a + (to[i] - a) * z; }); svg.setAttribute('viewBox', now.map(function (n) { return +n.toPrecision(7); }).join(' ')); if (p < 1) raf = requestAnimationFrame(frame); }
    function go(i) {
      if (i === cur) return; cur = i; var s = world.stops[i] || {}; cancelAnimationFrame(raf); from = now.slice(); to = (s.box || [0, 0, world.w, world.h]).slice(); t0 = performance.now();
      cards.forEach(function (c, j) { c.classList.toggle('on', j === i); }); [].forEach.call(dots.children, function (d, j) { d.classList.toggle('on', j === i); d.classList.toggle('past', j < i); });
      svg.querySelectorAll('.lit').forEach(function (n) { n.classList.remove('lit'); }); svg.classList.toggle('focus', !!(s.on && s.on.length));
      if (world.enter) world.enter(i, svg); (s.on || []).forEach(function (id) { var n = svg.querySelector('#' + id); if (n) n.classList.add('lit'); });
      svg.setAttribute('data-stop', i); raf = requestAnimationFrame(frame);
    }
    function pick() { var mid = innerHeight * (innerWidth < 900 ? .8 : .55), best = 0, bd = 1e9; cards.forEach(function (c, i) { var r = c.getBoundingClientRect(), d = Math.abs(r.top + r.height / 2 - mid); if (d < bd) { bd = d; best = i; } }); go(best); }
    addEventListener('scroll', pick, { passive: true }); addEventListener('resize', pick); pick();
  };

  V.world = function (w) { V.w = w; if (typeof document === 'undefined') return; function go() { var el = document.getElementById('tour'); if (el) V.tour(el, w); } if (document.readyState === 'loading') addEventListener('DOMContentLoaded', go); else go(); };
  root.BP = V; if (typeof module !== 'undefined' && module.exports) module.exports = V;
})(typeof window !== 'undefined' ? window : globalThis);
