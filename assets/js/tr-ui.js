/* Training 101 — interface: preferences, run log, search, progress, code blocks, algorithm plates. */
(function () {
  'use strict';
  var TR = window.TR || {}, doc = document.documentElement;
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var store = {
    get: function (k, d) { try { var v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
    set: function (k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} },
    del: function (k) { try { localStorage.removeItem(k); } catch (e) {} }
  };
  var norm = function (p) { return (p || '/').replace(/\.html$/, '').replace(/\/index$/, '/').replace(/\/$/, '') || '/'; };
  var here = norm(TR.path);
  var chapterPaths = (TR.paths || []).map(norm);
  var SVGNS = 'http://www.w3.org/2000/svg';
  var sv = function (tag, attrs, parent) { var e = document.createElementNS(SVGNS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
  window.TRUI = { store: store, sv: sv };

  // ------------------------------------------------------- preferences
  var THEMES = [
    { v: 'paper', n: 'Paper', bg: '#F6F3EC', ink: '#1B2030', a: '#C0480F', dots: true },
    { v: 'light', n: 'Light', bg: '#FFFFFF', ink: '#15171C', a: '#C0480F' },
    { v: 'night', n: 'Night', bg: '#111317', ink: '#EAE8E3', a: '#FF8D5C' },
    { v: 'contour', n: 'Contour', bg: '#EDEFE4', ink: '#1C2A21', a: '#B04E18', topo: true },
    { v: 'chalk', n: 'Chalk', bg: '#1C2925', ink: '#EEF1E8', a: '#F6D46B' },
    { v: 'magma', n: 'Magma', bg: '#120B1D', ink: '#F6ECF6', a: '#FF9A57', glow: true }
  ];
  var CODE_THEMES = [
    { v: 'auto', n: 'Auto', d: 'matches page' }, { v: 'porcelain', n: 'Porcelain', d: 'light, cool' }, { v: 'ledger', n: 'Ledger', d: 'light, warm' },
    { v: 'fjord', n: 'Fjord', d: 'dark, blue-grey' }, { v: 'ember', n: 'Ember', d: 'dark, warm' }, { v: 'abyss', n: 'Abyss', d: 'black, vivid' }
  ];
  var DEFAULTS = { theme: 'paper', accent: 'auto', code: 'auto', size: 'm', prose: 'serif' };
  var prefs = Object.assign({}, DEFAULTS, store.get('tr-prefs', {}));
  function applyPrefs() {
    Object.keys(DEFAULTS).forEach(function (k) { doc.setAttribute('data-' + k, prefs[k]); });
    $$('[data-pref]').forEach(function (g) { $$('[data-v]', g).forEach(function (b) { b.setAttribute('aria-checked', String(b.getAttribute('data-v') === prefs[g.getAttribute('data-pref')])); }); });
    $$('.cb-menu button[data-v]').forEach(function (b) { b.setAttribute('aria-checked', String(b.getAttribute('data-v') === prefs.code)); });
    var tc = $('meta[name="theme-color"]'); if (tc) tc.setAttribute('content', getComputedStyle(doc).getPropertyValue('--bg').trim() || '#F6F3EC');
    document.dispatchEvent(new CustomEvent('tr:theme'));
  }
  function setPref(k, v) { prefs[k] = v; store.set('tr-prefs', prefs); applyPrefs(); }
  var thBox = $('.themegrid');
  if (thBox) THEMES.forEach(function (t) {
    var b = document.createElement('button'); b.className = 'th-card'; b.setAttribute('role', 'radio'); b.setAttribute('data-v', t.v); b.title = t.n;
    var mini = '<span class="th-mini" style="background:' + t.bg + '">' +
      '<svg viewBox="0 0 100 40" preserveAspectRatio="none">' +
      (t.dots ? '<pattern id="pd' + t.v + '" width="6" height="6" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".6" fill="' + t.ink + '" opacity=".18"/></pattern><rect width="100" height="40" fill="url(#pd' + t.v + ')"/>' : '') +
      (t.topo ? '<g fill="none" stroke="#4E6E52" stroke-opacity=".35"><ellipse cx="82" cy="10" rx="26" ry="14"/><ellipse cx="82" cy="10" rx="16" ry="8"/><ellipse cx="82" cy="10" rx="7" ry="3.5"/></g>' : '') +
      (t.glow ? '<radialGradient id="pg' + t.v + '"><stop offset="0" stop-color="#8C2981" stop-opacity=".7"/><stop offset="1" stop-color="#8C2981" stop-opacity="0"/></radialGradient><circle cx="10" cy="0" r="40" fill="url(#pg' + t.v + ')"/>' : '') +
      '<rect x="8" y="8" width="34" height="3" rx="1.5" fill="' + t.ink + '" opacity=".85"/><rect x="8" y="15" width="48" height="2" rx="1" fill="' + t.ink + '" opacity=".35"/><rect x="8" y="20" width="40" height="2" rx="1" fill="' + t.ink + '" opacity=".35"/>' +
      '<path d="M8 36 C 22 36 26 24 40 27 S 70 34 92 33" stroke="' + t.a + '" stroke-width="2" fill="none" stroke-linecap="round"/></svg></span>';
    b.innerHTML = mini + '<span class="th-name">' + t.n + '</span>';
    thBox.appendChild(b);
  });
  var ctBox = $('.codethemes');
  if (ctBox) CODE_THEMES.forEach(function (t) { var b = document.createElement('button'); b.className = 'ct-chip'; b.setAttribute('role', 'radio'); b.setAttribute('data-v', t.v); b.innerHTML = '<b>' + t.n + '</b>' + t.d; ctBox.appendChild(b); });
  $$('[data-pref]').forEach(function (g) {
    g.addEventListener('click', function (e) { var b = e.target.closest('[data-v]'); if (b) setPref(g.getAttribute('data-pref'), b.getAttribute('data-v')); });
  });
  applyPrefs();
  var prefsBox = $('#prefs'), prefsBtn = $('#prefsOpen');
  function openPrefs(open) { if (!prefsBox) return; prefsBox.hidden = !open; prefsBtn.setAttribute('aria-expanded', String(open)); }
  if (prefsBtn) prefsBtn.addEventListener('click', function (e) { e.stopPropagation(); openPrefs(prefsBox.hidden); });
  document.addEventListener('click', function (e) {
    if (prefsBox && !prefsBox.hidden && !prefsBox.contains(e.target) && e.target !== prefsBtn) openPrefs(false);
    $$('.cb-menu').forEach(function (m) { if (!m.hidden && !m.parentNode.contains(e.target)) m.hidden = true; });
  });

  // --------------------------------------------------------- run log (navigator)
  var desktop = function () { return window.innerWidth >= 1180; };
  var navBtn = $('#navToggle'), scrim = $('#scrim');
  function setNav(open, persist) {
    document.body.classList.toggle('rl-open', open);
    if (navBtn) navBtn.setAttribute('aria-expanded', String(open));
    if (scrim) scrim.hidden = !open || desktop();
    if (persist) store.set('tr-nav', open);
  }
  var wide = document.body.classList.contains('is-wide');
  setNav(desktop() && !wide && store.get('tr-nav', true) !== false, false);
  if (navBtn) navBtn.addEventListener('click', function () { setNav(!document.body.classList.contains('rl-open'), true); });
  if (scrim) scrim.addEventListener('click', function () { setNav(false, false); });
  window.addEventListener('resize', function () { if (scrim) scrim.hidden = !document.body.classList.contains('rl-open') || desktop(); });
  var cur = $('.rl-item.is-here'); if (cur) { var list = $('#rlList'); if (list) list.scrollTop = Math.max(0, cur.offsetTop - 140); }
  var filter = $('#navFilter');
  if (filter) {
    filter.addEventListener('input', function () {
      var q = filter.value.trim().toLowerCase();
      var lastPart = null, partHas = false;
      $$('#rlList > li').forEach(function (li) {
        if (li.classList.contains('rl-part')) { if (lastPart) lastPart.classList.toggle('hide', !partHas && !!q); lastPart = li; partHas = false; return; }
        var hit = !q || li.textContent.toLowerCase().indexOf(q) !== -1; li.classList.toggle('hide', !hit); if (hit) partHas = true;
      });
      if (lastPart) lastPart.classList.toggle('hide', !partHas && !!q);
    });
    filter.addEventListener('keydown', function (e) { if (e.key === 'Enter') { var a = $('#rlList > li.rl-item:not(.hide) a'); if (a) location.href = a.href; } });
  }

  // ---------------------------------------------------- content polish
  var content = $('#content');
  if (content) {
    var h1 = $('h1', content);
    var back = $$('p', content).filter(function (p) { return /^←\s*Back to/.test(p.textContent.trim()); });
    back.forEach(function (p) { p.classList.add('back-link'); });
    var bq = h1 && h1.nextElementSibling; while (bq && bq.classList && bq.classList.contains('back-link')) bq = bq.nextElementSibling;
    if (bq && bq.tagName === 'BLOCKQUOTE') bq.classList.add('dek');
    if (TR.chapter) {
      var secs = $$('h2', content).filter(function (h) { return !h.closest('.tour, .ten'); }).filter(function (h) { return !/^(Key Takeaways|Check Yourself|References)$/i.test(h.textContent.trim()); });
      secs.forEach(function (h, i) {
        var no = document.createElement('span'); no.className = 'h-no';
        no.innerHTML = '§' + String(i + 1).padStart(2, '0') + '<i>' + TR.n + '.' + (i + 1) + '</i>'; h.insertBefore(no, h.firstChild);
      });
      $$('h2', content).filter(function (h) { return !h.closest('.tour, .ten'); }).forEach(function (h) { if (/^(Key Takeaways|Check Yourself|References)$/i.test(h.textContent.trim())) h.classList.add('h-end'); });
    }
    $$('h2[id], h3[id]', content).forEach(function (h) { var a = document.createElement('a'); a.className = 'anchor'; a.href = '#' + h.id; a.textContent = '#'; a.setAttribute('aria-label', 'Link to this section'); h.appendChild(a); });
    $$('table', content).forEach(function (t) { if (t.closest('.tbl, .lab')) return; var w = document.createElement('div'); w.className = 'tbl'; t.parentNode.insertBefore(w, t); w.appendChild(t); });
    $$('figure.plate', content).forEach(function (f, i) { var c = $('figcaption', f); if (c && !$('.fg-no', c)) { var s = document.createElement('span'); s.className = 'fg-no'; s.textContent = 'Figure ' + TR.n + '.' + (i + 1); c.insertBefore(s, c.firstChild); } });
  }

  // ------------------------------------------------------------- code
  $$('#content div.highlighter-rouge').forEach(function (b) {
    var m = b.className.match(/language-(\w+)/), lang = m ? m[1] : 'text';
    var pre = $('pre', b); if (!pre) return;
    var prev = b.previousElementSibling;
    var isOut = (lang === 'text' || lang === 'plaintext') && prev && prev.classList.contains('language-python') && prev.classList.contains('highlighter-rouge');
    var head = document.createElement('div'); head.className = 'cb-head';
    var src = pre.textContent;
    if (isOut) {
      b.classList.add('is-output'); prev.classList.add('has-output');
      head.innerHTML = '<span class="cb-lang">stdout</span><span class="cb-sp"></span><span>printed by the block above</span>';
      var ptag = $('.cb-tag', prev); if (ptag) { ptag.textContent = 'ran · output below'; ptag.classList.remove('norun'); }
    } else {
      var norun = /^\s*#\s*no-run/.test(src);
      head.innerHTML = '<span class="cb-lang">' + lang + '</span>' + (lang === 'python' ? '<span class="cb-tag' + (norun ? ' norun' : '') + '">' + (norun ? 'needs GPU / cluster · not run here' : 'python') + '</span>' : '') +
        '<span class="cb-sp"></span><button class="cb-btn cb-theme" type="button" aria-haspopup="true">theme</button><button class="cb-btn cb-copy" type="button">copy</button>';
    }
    var hl = $('.highlight', b) || b; hl.insertBefore(head, hl.firstChild);
    var cp = $('.cb-copy', head);
    if (cp) cp.addEventListener('click', function () {
      var txt = pre.textContent;
      var ok = function () { cp.textContent = 'copied'; cp.classList.add('ok'); setTimeout(function () { cp.textContent = 'copy'; cp.classList.remove('ok'); }, 1400); };
      if (navigator.clipboard) navigator.clipboard.writeText(txt).then(ok, function () {}); else ok();
    });
    var tb = $('.cb-theme', head);
    if (tb) {
      var menu = document.createElement('div'); menu.className = 'cb-menu'; menu.hidden = true;
      CODE_THEMES.forEach(function (t) { var o = document.createElement('button'); o.setAttribute('data-v', t.v); o.setAttribute('role', 'radio'); o.textContent = t.n; o.addEventListener('click', function () { setPref('code', t.v); menu.hidden = true; }); menu.appendChild(o); });
      hl.appendChild(menu);
      tb.addEventListener('click', function (e) { e.stopPropagation(); $$('.cb-menu').forEach(function (x) { if (x !== menu) x.hidden = true; }); menu.hidden = !menu.hidden; });
    }
  });
  applyPrefs();

  // ------------------------------------------------- algorithm plates
  $$('figure.algo').forEach(function (fig) {
    var lines = $$('ol.algo-lines > li', fig), note = $('.algo-note', fig), body = $('.algo-body', fig), cap = $('figcaption', fig);
    if (!lines.length || !body) return;
    if (!note) { note = document.createElement('div'); note.className = 'algo-note'; body.appendChild(note); }
    var figBox = $('.algo-fig', fig), hasFig = !!fig.getAttribute('data-fig');
    if (!hasFig) body.classList.add('no-fig');
    var nk = document.createElement('div'); nk.className = 'an-k'; var nt = document.createElement('div'); nt.className = 'an-t';
    note.insertBefore(nt, note.firstChild); note.insertBefore(nk, nt);
    var ctl = document.createElement('div'); ctl.className = 'algo-ctl';
    ctl.innerHTML = '<span class="algo-pos"></span><button data-a="prev" type="button" aria-label="Previous line">◂</button><button data-a="next" type="button" aria-label="Next line">▸</button><button data-a="play" type="button">play</button>';
    cap.appendChild(ctl);
    var pos = $('.algo-pos', ctl), idx = -1, timer = null;
    var intro = fig.getAttribute('data-intro') || 'Step through the lines, or press play. Each line explains what it does and why.';
    function show(i) {
      idx = Math.max(-1, Math.min(lines.length - 1, i));
      lines.forEach(function (l, j) { l.classList.toggle('on', j === idx); l.classList.toggle('done', j < idx); });
      if (idx < 0) { nk.textContent = 'how to read this plate'; nt.innerHTML = intro; pos.textContent = '0/' + lines.length; }
      else { nk.textContent = 'line ' + (idx + 1); nt.innerHTML = lines[idx].getAttribute('data-note') || ''; pos.textContent = (idx + 1) + '/' + lines.length; }
      figBox = $('.algo-fig', fig); if (hasFig && window.TRFIG && figBox) window.TRFIG.algoState(fig.getAttribute('data-fig'), figBox, idx < 0 ? -1 : +(lines[idx].getAttribute('data-s') || idx));
      if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([nt]).catch(function () {});
    }
    function stop() { if (timer) { clearInterval(timer); timer = null; $('[data-a="play"]', ctl).textContent = 'play'; } }
    ctl.addEventListener('click', function (e) {
      var a = e.target.getAttribute('data-a'); if (!a) return;
      if (a === 'prev') { stop(); show(idx - 1); } else if (a === 'next') { stop(); show(idx + 1); }
      else if (a === 'play') {
        if (timer) { stop(); return; }
        if (idx >= lines.length - 1) show(-1);
        e.target.textContent = 'pause';
        timer = setInterval(function () { if (idx >= lines.length - 1) { stop(); return; } show(idx + 1); }, 2600);
      }
    });
    lines.forEach(function (l, j) { l.setAttribute('tabindex', '0'); l.addEventListener('click', function () { stop(); show(j); }); l.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); stop(); show(j); } }); });
    fig.addEventListener('keydown', function (e) {
      if (e.key === 'ArrowDown' || e.key === 'ArrowRight') { e.preventDefault(); stop(); show(idx + 1); if (lines[idx]) lines[idx].focus(); }
      if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') { e.preventDefault(); stop(); show(idx - 1); if (lines[idx]) lines[idx].focus(); }
    });
    document.addEventListener('tr:figs-ready', function () { show(idx); });
    show(-1);
  });

  // -------------------------------------------- the course's own LR schedule
  // The course is drawn as a training run: linear warmup over Part 0–I, a stable plateau, then cosine decay.
  var NCH = chapterPaths.length;
  function courseLr(i) { var w = 4, T = NCH - 1, stable = Math.round(T * 0.55); if (i < w) return (i + 1) / w; if (i <= stable) return 1; var u = (i - stable) / (T - stable); return 0.06 + 0.94 * 0.5 * (1 + Math.cos(Math.PI * u)); }
  function courseLoss(i) { return 0.18 + 0.82 * Math.exp(-i / (NCH * 0.33)) + 0.02 * Math.sin(i * 1.7); }
  var sched = $('#chSched'), chIdx = chapterPaths.indexOf(here);
  if (sched && chIdx >= 0) {
    var W = 400, H = 46, svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, preserveAspectRatio: 'none' }, sched);
    var X = function (i) { return 4 + (W - 8) * i / (NCH - 1); }, Y = function (v) { return H - 8 - (H - 16) * v; };
    var d = '', dd = '';
    for (var i = 0; i < NCH; i++) { d += (i ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(courseLr(i)).toFixed(1); if (i <= chIdx) dd += (i ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(courseLr(i)).toFixed(1); }
    sv('path', { d: d, 'class': 'cs-curve' }, svg); if (dd) sv('path', { d: dd, 'class': 'cs-done' }, svg);
    sv('circle', { cx: X(chIdx), cy: Y(courseLr(chIdx)), r: 5, 'class': 'cs-dot' }, svg);
    var lab = $('#chLr'); if (lab) lab.textContent = 'step ' + chIdx + ' of ' + (NCH - 1) + ' · lr = ' + courseLr(chIdx).toFixed(2) + ' × peak · ' + (chIdx < 4 ? 'warmup' : chIdx <= Math.round((NCH - 1) * 0.55) ? 'stable phase' : 'decay phase');
  }

  // ------------------------------------------------- reading progress
  // tr-progress = { "/04_optimizers": { s: [section ids seen], n: 9, done: 1 } }
  var prog = store.get('tr-progress', {});
  function level(p) { var r = prog[p]; if (!r) return 0; if (r.done) return 4; return r.n ? Math.min(3, Math.floor(4 * (r.s || []).length / r.n)) : 0; }
  function drawRunCurve(svgEl) {
    if (!svgEl) return; while (svgEl.firstChild) svgEl.removeChild(svgEl.firstChild);
    // your reading as a training run: x = chapters read so far, y = the run's loss after k chapters.
    // The dashed ghost is the whole course; the solid part is how far you have got.
    var W = 200, H = 36, n = NCH, X = function (k) { return 3 + (W - 8) * k / Math.max(1, n); };
    var Lk = function (k) { return 0.1 + 0.9 * Math.exp(-3.2 * k / n); }, Y = function (v) { return 4 + (H - 8) * (1 - v); };
    var full = '', d = '', done = 0, k;
    for (k = 0; k < n; k++) if (level(chapterPaths[k]) === 4) done++;
    for (k = 0; k <= n; k++) full += (k ? 'L' : 'M') + X(k).toFixed(1) + ' ' + Y(Lk(k)).toFixed(1);
    for (k = 0; k <= done; k++) d += (k ? 'L' : 'M') + X(k).toFixed(1) + ' ' + Y(Lk(k)).toFixed(1);
    sv('path', { d: 'M2 ' + (H - 1) + 'H' + (W - 2), 'class': 'rc-axis' }, svgEl);
    sv('path', { d: full, 'class': 'rc-full' }, svgEl);
    if (done) sv('path', { d: d + 'L' + X(done).toFixed(1) + ' ' + H + 'L' + X(0) + ' ' + H + 'Z', 'class': 'rc-area' }, svgEl);
    if (done) sv('path', { d: d, 'class': 'rc-done' }, svgEl);
    sv('circle', { cx: X(done).toFixed(1), cy: Y(Lk(done)).toFixed(1), r: 2.6, 'class': 'rc-dot' }, svgEl);
  }
  function paintProgress() {
    $$('a[data-path]').forEach(function (a) {
      var p = norm(a.getAttribute('data-path')), lv = level(p);
      $$('.rl-meter i', a).forEach(function (c, j) { c.classList.toggle('on', j < lv); });
      var li = a.closest('.rl-item'); if (li) li.classList.toggle('read', lv === 4);
    });
    var done = chapterPaths.filter(function (p) { return level(p) === 4; }).length;
    drawRunCurve($('#rlCurve')); drawRunCurve($('#pfCurve'));
    var rc = $('#rlCount'); if (rc) rc.textContent = done + '/' + NCH + ' read';
    var pc = $('#pfCount'); if (pc) pc.textContent = done + ' of ' + NCH + ' chapters read';
    var mr = $('#markRead'); if (mr) mr.setAttribute('aria-pressed', String(level(here) === 4));
    document.dispatchEvent(new CustomEvent('tr:progress', { detail: { level: level, paths: chapterPaths } }));
  }
  window.TRUI.level = level;
  function wireReset(btn) {
    if (!btn) return; var label = btn.textContent, armed = null;
    btn.addEventListener('click', function (e) {
      e.stopPropagation();
      if (!armed) { btn.classList.add('confirm'); btn.textContent = 'Click again to reset'; armed = setTimeout(function () { btn.classList.remove('confirm'); btn.textContent = label; armed = null; }, 3200); return; }
      clearTimeout(armed); armed = null; btn.classList.remove('confirm'); prog = {}; store.del('tr-progress'); seen = {}; paintProgress(); paintToc(); btn.textContent = 'Cleared'; setTimeout(function () { btn.textContent = label; }, 1400);
    });
  }
  wireReset($('#rlReset')); wireReset($('#pfReset'));
  var mr = $('#markRead');
  if (mr) mr.addEventListener('click', function () {
    var r = prog[here] || { s: [], n: 0 }; r.done = level(here) === 4 ? 0 : 1; prog[here] = r; store.set('tr-progress', prog); paintProgress();
  });
  // section tracking: a section counts as read when its end scrolls into view
  var h2s = (content && TR.chapter) ? $$('h2[id]', content).filter(function (h) { return !h.classList.contains('h-end'); }) : [];
  var seen = {};
  if (prog[here] && prog[here].s) prog[here].s.forEach(function (id) { seen[id] = true; });
  var toc = $('#rlToc');
  if (toc) h2s.forEach(function (h) {
    var li = document.createElement('li'), a = document.createElement('a'); a.href = '#' + h.id; a.setAttribute('data-sec', h.id);
    var t = h.cloneNode(true); $$('.h-no, .anchor', t).forEach(function (x) { x.remove(); }); a.textContent = t.textContent.trim(); li.appendChild(a); toc.appendChild(li);
  });
  function paintToc() { $$('#rlToc a').forEach(function (a) { a.classList.toggle('seen', !!seen[a.getAttribute('data-sec')]); }); }
  function record() {
    if (!h2s.length) return;
    var r = prog[here] || { s: [], n: h2s.length }; r.n = h2s.length; r.s = Object.keys(seen);
    if (r.s.length >= r.n) r.done = 1;
    prog[here] = r; store.set('tr-progress', prog); paintProgress(); paintToc();
  }
  // ---- loss-curve reading progress in the top bar
  var lbInk = $('#lbInk'), lbGhost = $('#lbGhost');
  var lossPts = (function () { var pts = [], r = 0.37; for (var i = 0; i <= 200; i++) { var t = i / 200; r = (r * 9301 + 49297) % 233280 / 233280; var y = 2 + 10 * (0.08 + 0.92 * Math.exp(-4.2 * t)) + (r - 0.5) * 2.4 * (1 - t * 0.6); pts.push([t * 1000, Math.max(1.2, Math.min(13, y))]); } return pts; })();
  var lossD = function (upto) { var d = '', n = Math.max(1, Math.round(upto * 200)); for (var i = 0; i <= n; i++) d += (i ? 'L' : 'M') + lossPts[i][0].toFixed(1) + ' ' + (14 - lossPts[i][1]).toFixed(2); return d; };
  if (lbGhost) lbGhost.setAttribute('d', lossD(1));
  var lastP = -1;
  function onScroll() {
    var y = window.scrollY, H = document.documentElement.scrollHeight - window.innerHeight, p = H > 0 ? Math.min(1, Math.max(0, y / H)) : 0;
    document.body.classList.toggle('scrolled', y > 40);
    var q = Math.round(p * 200) / 200; if (q !== lastP && lbInk) { lastP = q; lbInk.setAttribute('d', p > 0.002 ? lossD(q) : ''); }
    var changed = false, vh = window.innerHeight;
    h2s.forEach(function (h, i) {
      if (seen[h.id]) return;
      var nextTop = i + 1 < h2s.length ? h2s[i + 1].getBoundingClientRect().top : (($('.h-end', content) || $('.ch-end') || content).getBoundingClientRect().top);
      if (nextTop < vh * 0.85) { seen[h.id] = true; changed = true; }
    });
    if (changed) record();
    var nowId = null; h2s.forEach(function (h) { if (h.getBoundingClientRect().top < vh * 0.3) nowId = h.id; });
    $$('#rlToc a').forEach(function (a) { a.classList.toggle('now', a.getAttribute('data-sec') === nowId); });
  }
  var ticking = false;
  window.addEventListener('scroll', function () { if (!ticking) { ticking = true; requestAnimationFrame(function () { ticking = false; onScroll(); }); } }, { passive: true });
  paintProgress(); paintToc(); onScroll();

  // -------------------------------------- home: the course as a training run
  var course = $('#courseCurve');
  if (course) {
    var titles = TR.titles || [], parts = window.TR_PARTS || [];
    var CW = 1000, CH = 230, padL = 34, padR = 14, padT = 26, padB = 34;
    var cx = function (i) { return padL + (CW - padL - padR) * i / (NCH - 1); }, cy = function (v) { return padT + (CH - padT - padB) * (1 - v); };
    var csvg = sv('svg', { viewBox: '0 0 ' + CW + ' ' + CH, role: 'img', 'aria-label': 'The course drawn as a training loss curve; one point per chapter' }, course);
    parts.forEach(function (pt, k) {
      var a = chapterPaths.indexOf(norm(pt.first)), b = chapterPaths.indexOf(norm(pt.last)); if (a < 0 || b < 0) return;
      var x0 = (a === 0 ? padL - 12 : (cx(a) + cx(a - 1)) / 2), x1 = (b === NCH - 1 ? CW - padR + 4 : (cx(b) + cx(b + 1)) / 2);
      sv('rect', { x: x0, y: 4, width: x1 - x0, height: CH - 8, rx: 8, 'class': 'cv-band' + (k % 2 ? ' alt' : '') }, csvg);
      var tl = sv('text', { x: x0 + 8, y: 17, 'class': 'cv-part' }, csvg); tl.textContent = pt.label;
    });
    var path = '', done = '';
    for (var i2 = 0; i2 < NCH; i2++) path += (i2 ? 'L' : 'M') + cx(i2).toFixed(1) + ' ' + cy(courseLoss(i2) * 0.92).toFixed(1);
    sv('path', { d: path, 'class': 'cv-path' }, csvg);
    var donePath = sv('path', { d: '', 'class': 'cv-done' }, csvg);
    var tip = $('#courseTip'), dots = [];
    for (var j = 0; j < NCH; j++) (function (j) {
      var a = sv('a', { href: (TR.base || '') + (TR.paths[j]) + '.html' }, csvg);
      var c = sv('circle', { cx: cx(j), cy: cy(courseLoss(j) * 0.92), r: 6.5, 'class': 'cv-dot' }, a);
      var t = sv('text', { x: cx(j), y: CH - 14, 'class': 'cv-n' }, csvg); t.textContent = TR.chapters[j];
      var show = function () { if (tip) tip.innerHTML = '<b>' + TR.chapters[j] + ' · ' + titles[j] + '</b>' + (level(chapterPaths[j]) === 4 ? ' — read ✓' : level(chapterPaths[j]) > 0 ? ' — in progress' : ''); };
      a.addEventListener('mouseenter', show); a.addEventListener('focus', show);
      dots.push(c);
    })(j);
    var paintCourse = function () {
      var d = '', last = -1;
      for (var k = 0; k < NCH; k++) { var lv = level(chapterPaths[k]); dots[k].setAttribute('class', 'cv-dot' + (lv === 4 ? ' read' : lv > 0 ? ' part' : '')); if (lv === 4) last = k; }
      for (k = 0; k <= last; k++) d += (k ? 'L' : 'M') + cx(k).toFixed(1) + ' ' + cy(courseLoss(k) * 0.92).toFixed(1);
      donePath.setAttribute('d', d);
    };
    paintCourse(); document.addEventListener('tr:progress', paintCourse);
  }

  // ------------------------------------------------------------- search
  var pal = $('#palette'), palIn = $('#palInput'), palRes = $('#palResults'), index = null, sel = 0, items = [];
  function loadIndex(cb) {
    if (index) return cb();
    fetch((TR.base || '') + '/assets/data/search.json').then(function (r) { return r.json(); }).then(function (j) { index = j; cb(); }).catch(function () { index = []; cb(); });
  }
  var KIND = { page: 'chapter', sec: 'section', tech: 'technique', recipe: 'recipe', lab: 'lab', term: 'glossary' };
  function score(it, q) {
    var t = it.t.toLowerCase(), k = (it.k || '').toLowerCase(), s = (it.s || '').toLowerCase(), sc = 0, words = q.split(/\s+/).filter(Boolean);
    for (var i = 0; i < words.length; i++) {
      var w = words[i];
      if (t === w) sc += 60; else if (t.indexOf(w) === 0) sc += 30; else if (new RegExp('\\b' + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).test(t)) sc += 22; else if (t.indexOf(w) !== -1) sc += 14;
      else if (k.indexOf(w) !== -1) sc += 8; else if (s.indexOf(w) !== -1) sc += 4; else return 0;
    }
    return sc + ({ page: 6, tech: 5, recipe: 4, lab: 4, sec: 0, term: 2 }[it.kind] || 0);
  }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function render() {
    var q = palIn.value.trim().toLowerCase();
    if (!q) items = index.filter(function (it) { return it.kind === 'page'; }).slice(0, 12);
    else items = index.map(function (it) { return [score(it, q), it]; }).filter(function (x) { return x[0] > 0; }).sort(function (a, b) { return b[0] - a[0]; }).slice(0, 40).map(function (x) { return x[1]; });
    sel = 0;
    if (!items.length) { palRes.innerHTML = '<li class="pal-empty">Nothing matches “' + esc(q) + '”.</li>'; return; }
    var rx = q ? new RegExp('(' + q.split(/\s+/).filter(Boolean).map(function (w) { return w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }).join('|') + ')', 'ig') : null;
    palRes.innerHTML = items.map(function (it, i) {
      var t = esc(it.t); if (rx) t = t.replace(rx, '<mark>$1</mark>');
      return '<li' + (i === 0 ? ' class="on"' : '') + ' role="option"><a href="' + (TR.base || '') + it.u + '"><span class="pr-k">' + (KIND[it.kind] || it.kind) + (it.n ? '<br>' + esc(it.n) : '') + '</span><span class="pr-t">' + t + '</span><span class="pr-s">' + esc(it.s || '') + '</span></a></li>';
    }).join('');
  }
  function move(dlt) { var lis = $$('li', palRes); if (!lis.length) return; sel = (sel + dlt + lis.length) % lis.length; lis.forEach(function (l, i) { l.classList.toggle('on', i === sel); }); lis[sel].scrollIntoView({ block: 'nearest' }); }
  function openPal() { if (!pal) return; pal.hidden = false; palIn.value = ''; loadIndex(render); setTimeout(function () { palIn.focus(); }, 10); }
  function closePal() { if (pal) pal.hidden = true; }
  var sb = $('#searchOpen'); if (sb) sb.addEventListener('click', openPal);
  if (pal) {
    pal.addEventListener('click', function (e) { if (e.target === pal) closePal(); });
    palIn.addEventListener('input', function () { if (index) render(); });
    palIn.addEventListener('keydown', function (e) {
      if (e.key === 'ArrowDown') { e.preventDefault(); move(1); } else if (e.key === 'ArrowUp') { e.preventDefault(); move(-1); }
      else if (e.key === 'Enter') { var a = $$('li a', palRes)[sel]; if (a) { location.href = a.href; closePal(); } } else if (e.key === 'Escape') closePal();
    });
  }
  document.addEventListener('keydown', function (e) {
    var tag = (e.target.tagName || '').toLowerCase(), typing = tag === 'input' || tag === 'textarea' || tag === 'select' || e.target.isContentEditable;
    if ((e.key === 'k' && (e.metaKey || e.ctrlKey)) || (e.key === '/' && !typing)) { e.preventDefault(); openPal(); }
    else if (e.key === 'Escape') { closePal(); openPrefs(false); if (!desktop()) setNav(false, false); }
  });
  /* Technique Index: filter tiles by family chip and free text (techniques.md). */
  var tq = $('#tixQ'), tg = $('#tixGrid');
  if (tq && tg) {
    var tiles = $$('.tix', tg), chips = $$('.tix-chip'), tc = $('#tixCount'), fam = '';
    var tFilter = function () {
      var words = tq.value.trim().toLowerCase().split(/\s+/).filter(Boolean), n = 0;
      tiles.forEach(function (el) {
        var q = el.getAttribute('data-q') || '';
        var ok = (!fam || el.getAttribute('data-fam') === fam) && words.every(function (w) { return q.indexOf(w) >= 0; });
        el.classList.toggle('hide', !ok); if (ok) n++;
      });
      if (tc) tc.textContent = n + ' of ' + tiles.length;
    };
    chips.forEach(function (c) {
      c.addEventListener('click', function () {
        fam = c.getAttribute('data-fam') || '';
        chips.forEach(function (o) { o.setAttribute('aria-pressed', o === c ? 'true' : 'false'); });
        tFilter();
      });
    });
    tq.addEventListener('input', tFilter);
    var hq = /[?&]q=([^&]+)/.exec(location.search);
    if (hq) tq.value = decodeURIComponent(hq[1].replace(/\+/g, ' '));
    tFilter();
  }
})();
