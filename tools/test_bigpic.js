/* Checks the Big Picture without a browser: every stop has a card and a drawing, boxes lie inside the world, and the
   numbers in the text are the numbers the drawing computes. The facts of this guide are in bigpic.facts.js beside this file.
     node TOOLS/test_bigpic.js */
'use strict';
const fs = require('fs'), path = require('path'), root = path.join(__dirname, '..');
const ids = new Set(); let texts = [];
class El { constructor(n) { this.n = n; this.a = {}; this.c = []; this.style = {}; this.classList = { add() {}, toggle() {}, remove() {} }; }
  setAttribute(k, v) { v = String(v); if (/NaN|undefined|Infinity/.test(v)) bad(`<${this.n} ${k}="${v.slice(0, 60)}">`); if (k === 'id') { if (ids.has(v)) bad('id twice: ' + v); ids.add(v); } this.a[k] = v; }
  getAttribute(k) { return this.a[k]; } appendChild(c) { if (c) this.c.push(c); return c; } append(...x) { x.forEach(c => this.appendChild(c)); } insertBefore(c) { return this.appendChild(c); } addEventListener() {} set textContent(t) { if (/NaN|undefined/.test(String(t))) bad('text: ' + t); texts.push(String(t)); } }
let fails = 0, n = 0; const bad = m => { fails++; console.log('  FAIL ' + m); }, ok = (c, m) => { n++; if (!c) bad(m); };
const W = require(path.join(root, 'assets/js/bigpic.js')), V = globalThis.BP;   // before the stub, so that it does not look for a page
globalThis.document = { createElementNS: (_, n) => new El(n), createElement: n => new El(n), createTextNode: t => { if (/NaN|undefined/.test(String(t))) bad('text: ' + t); texts.push(String(t)); return new El('#text'); }, readyState: 'complete', getElementById: () => null };
const svg = new El('svg'); W.draw(svg, V);
const src = fs.readFileSync(path.join(root, '_data/bigpic.yml'), 'utf8'), cards = src.split(/^- h: /m).slice(1);
ok(cards.length === W.stops.length, `${cards.length} cards, ${W.stops.length} stops`);
W.stops.forEach((s, i) => { (s.on || []).forEach(id => ok(ids.has(id), `stop ${i + 1}: nothing drawn with id ${id}`)); const [x, y, w, h] = s.box; ok(w > 50 && h > 50 && x >= -80 && y >= -80 && x + w <= W.w + 80 && y + h <= W.h + 80, `stop ${i + 1}: box outside the world`); });
const plain = src.replace(/<[^>]+>/g, '');
const facts = require('./bigpic.facts.js')(W, V);
facts.forEach(([value, said]) => { ok(said.includes(String(value)), `computed ${value}, but the text says “${said}”`); ok(plain.includes(said), `not in the text any more: “${said}”`); });
console.log(`${n - fails}/${n} checks of the Big Picture, ${ids.size} parts drawn, ${facts.length} numbers compared`); process.exit(fails ? 1 : 0);
