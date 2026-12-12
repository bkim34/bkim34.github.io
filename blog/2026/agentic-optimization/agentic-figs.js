/* Figures for the agentic-optimization post: the looping overview, the bit-allocation map,
   and the "nudge a weight" rounding figure. The overview is a schematic; the bit map is the
   allocation of our Fisher-guided checkpoint (112 weight matrices of Qwen2.5-1.5B-Instruct). */
(function () {
  'use strict';
  if (typeof document === 'undefined') return;

  var NS = 'http://www.w3.org/2000/svg';
  // bits per matrix, one character per transformer layer (0..27)
  var ROWS = [
    { name: 'Attention q, k, v', short: 'attn q, k, v', bits: '6666666666666666666666666664' },
    { name: 'Attention output',  short: 'attn output',  bits: '6644466666666666666666444434' },
    { name: 'MLP gate, up',      short: 'MLP gate, up', bits: '3444443344444444444443333336' },
    { name: 'MLP down',          short: 'MLP down',     bits: '3663333444444444444443333336' }
  ];
  var NL = 28;
  var BITCOL = { 6: '#a3162e', 4: '#dcdcdc', 3: '#8fb8e8' };
  function el(parent, tag, attrs, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    parent.appendChild(e); return e;
  }
  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function clamp(p) { return p < 0 ? 0 : p > 1 ? 1 : p; }
  function ease(p) { p = clamp(p); return (1 - Math.cos(Math.PI * p)) / 2; }
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ============================ looping overview ============================ */
  function initHero() {
    var svgA = document.getElementById('ao-hero-bits'), svgB = document.getElementById('ao-hero-search'), svgC = document.getElementById('ao-hero-agent');
    if (!svgA || !svgB || !svgC) return;
    var LOOP = 16000, T_FLIP0 = 1500, T_FLIP1 = 5000, T_TURN0 = 6000, T_TURN1 = 9600, CYCLE = 2000;

    /* panel 1: uniform 4-bit map turning into the mixed-precision map */
    var x0 = 92, cw = 8.6, y0 = 40, rh = 30, rgap = 12, cells = [], r, c;
    el(svgA, 'text', { x: x0, y: 26, 'font-size': 10, fill: '#666' }, 'one cell = one weight matrix, layers 0 to 27 →');
    for (r = 0; r < 4; r++) {
      el(svgA, 'text', { x: x0 - 8, y: y0 + r * (rh + rgap) + rh / 2 + 3.5, 'text-anchor': 'end', 'font-size': 10.5, fill: '#444' }, ROWS[r].short);
      for (c = 0; c < NL; c++) {
        var b = +ROWS[r].bits.charAt(c);
        var rect = el(svgA, 'rect', { x: x0 + c * cw, y: y0 + r * (rh + rgap), width: cw - 1.2, height: rh, fill: BITCOL[4] });
        if (b !== 4) cells.push({ rect: rect, bits: b });
      }
    }
    var rngA = mulberry32(7), i, j, tmp;
    for (i = cells.length - 1; i > 0; i--) { j = Math.floor(rngA() * (i + 1)); tmp = cells[i]; cells[i] = cells[j]; cells[j] = tmp; }
    var capA = el(svgA, 'text', { x: 170, y: 222, 'text-anchor': 'middle', 'font-size': 11.5, fill: '#333', 'font-weight': 700 }, '');
    el(svgA, 'text', { x: 170, y: 239, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#666' }, '4 bits per weight on average, before and after');

    /* panel 2: mirrored pairs on a stepped reward landscape (schematic) */
    var SX = 246, SY = 66, RING = 26, STRETCH = 1.25;
    for (i = 7; i >= 1; i--) el(svgB, 'ellipse', { cx: SX, cy: SY, rx: RING * i * STRETCH, ry: RING * i, fill: i % 2 ? '#fafafa' : '#f1f2f6', stroke: '#dfe1e8', 'stroke-width': 1 });
    el(svgB, 'text', { x: SX, y: SY + 5, 'text-anchor': 'middle', 'font-size': 15, fill: '#444' }, '★');
    el(svgB, 'text', { x: SX, y: SY + 19, 'text-anchor': 'middle', 'font-size': 9.5, fill: '#666' }, 'higher reward');
    var NP = 6, pairEls = [];
    for (i = 0; i < NP; i++) pairEls.push({
      line: el(svgB, 'line', { stroke: '#bbb', 'stroke-width': 1.2 }),
      a: el(svgB, 'circle', { r: 4.2 }), b: el(svgB, 'circle', { r: 4.2 })
    });
    var arrow = el(svgB, 'line', { stroke: '#222', 'stroke-width': 2.4, 'stroke-linecap': 'round' });
    var dot = el(svgB, 'circle', { r: 5.5, fill: '#222', stroke: '#fff', 'stroke-width': 1.5 });
    var capB = el(svgB, 'text', { x: 12, y: 239, 'font-size': 11, fill: '#333' }, '');
    function band(x, y) { var dx = (x - SX) / STRETCH, dy = y - SY; return Math.floor(Math.sqrt(dx * dx + dy * dy) / RING); }
    // precompute the whole loop so every pass looks the same
    var plan = [];
    (function () {
      var rng = mulberry32(11), px = 66, py = 196, t, k;
      var starts = [0, 2000, 4000, T_TURN1, T_TURN1 + 2000, T_TURN1 + 4000];
      for (k = 0; k < starts.length; k++) {
        var big = starts[k] >= T_TURN1, sig = big ? 27 : 9, pairs = [], ux = 0, uy = 0, ties = 0;
        for (t = 0; t < NP; t++) {
          var ang = rng() * Math.PI, rad = sig * (0.75 + 0.5 * rng());
          var dx = rad * Math.cos(ang), dy = rad * Math.sin(ang);
          var bp = band(px + dx, py + dy), bm = band(px - dx, py - dy);
          if (bp === bm) ties++;
          ux += (bm - bp) * dx / rad; uy += (bm - bp) * dy / rad;
          pairs.push({ dx: dx, dy: dy, bp: bp, bm: bm });
        }
        var n = Math.sqrt(ux * ux + uy * uy), len = n > 0 ? (big ? 34 : 12) : 0;
        var nx = px + (n > 0 ? len * ux / n : 0), ny = py + (n > 0 ? len * uy / n : 0);
        plan.push({ t0: starts[k], px: px, py: py, nx: nx, ny: ny, pairs: pairs, ties: ties, big: big });
        px = nx; py = ny;
      }
    })();

    /* panel 3: the phone and the cloud agent exchanging diagnostics and operations */
    function box(y, title, sub) {
      el(svgC, 'rect', { x: 60, y: y, width: 200, height: 46, rx: 8, fill: '#fff', stroke: '#c9ccd6', 'stroke-width': 1.3 });
      el(svgC, 'text', { x: 160, y: y + 20, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, fill: '#222' }, title);
      el(svgC, 'text', { x: 160, y: y + 35, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#666' }, sub);
    }
    box(10, 'Cloud', 'LLM agent');
    box(186, 'Phone', '4-bit model + forward-only search');
    el(svgC, 'line', { x1: 86, y1: 186, x2: 86, y2: 62, stroke: '#9ca3af', 'stroke-width': 1.4 });
    el(svgC, 'polygon', { points: '86,56 81.5,64 90.5,64', fill: '#9ca3af' });
    el(svgC, 'line', { x1: 234, y1: 56, x2: 234, y2: 180, stroke: '#9ca3af', 'stroke-width': 1.4 });
    el(svgC, 'polygon', { points: '234,186 229.5,178 238.5,178', fill: '#9ca3af' });
    el(svgC, 'text', { x: 78, y: 121, 'text-anchor': 'end', 'font-size': 9.5, fill: '#666' }, 'scores,');
    el(svgC, 'text', { x: 78, y: 133, 'text-anchor': 'end', 'font-size': 9.5, fill: '#666' }, 'failures');
    el(svgC, 'text', { x: 242, y: 127, 'font-size': 9.5, fill: '#666' }, 'operations');
    var upDot = el(svgC, 'circle', { cx: 86, r: 4.5, fill: '#5b5fc7', opacity: 0 });
    var downDot = el(svgC, 'circle', { cx: 234, r: 4.5, fill: '#f09228', opacity: 0 });
    var OPS = [
      { name: 'inspect', t0: T_TURN0, msg: 'most pairs tie: no signal', dir: 'up' },
      { name: 'configure', t0: T_TURN0 + 1000, msg: 'try larger changes (σ ↑)', dir: 'down' },
      { name: 'evaluate', t0: T_TURN0 + 2000, msg: 'held-out score improves', dir: 'up' },
      { name: 'commit', t0: T_TURN0 + 2800, msg: 'keep the change', dir: 'down' }
    ];
    var opEls = OPS.map(function (o, k) {
      var y = 88 + k * 19;
      var bg = el(svgC, 'rect', { x: 110, y: y - 12, width: 100, height: 16, rx: 8, fill: '#f3f4f6' });
      var tx = el(svgC, 'text', { x: 160, y: y, 'text-anchor': 'middle', 'font-size': 10.5, 'font-family': 'ui-monospace, Menlo, monospace', fill: '#555' }, o.name);
      return { bg: bg, tx: tx };
    });
    var capC = el(svgC, 'text', { x: 160, y: 246, 'text-anchor': 'middle', 'font-size': 11, fill: '#333' }, '');

    function frame(t) {
      // panel 1
      var done = Math.floor(clamp((t - T_FLIP0) / (T_FLIP1 - T_FLIP0)) * cells.length);
      for (var k = 0; k < cells.length; k++) cells[k].rect.setAttribute('fill', k < done ? BITCOL[cells[k].bits] : BITCOL[4]);
      capA.textContent = t < T_FLIP0 ? 'Uniform: 4 bits everywhere' : 'Mixed: 6 bits where we train, 3 where it matters least';
      // panel 2
      var cur = plan[0], idle = false;
      for (k = 0; k < plan.length; k++) if (t >= plan[k].t0) cur = plan[k];
      var u = t - cur.t0;
      if (u > CYCLE) { idle = true; u = CYCLE; }
      var move = ease((u - 1400) / 500);
      var cxp = cur.px + (cur.nx - cur.px) * move, cyp = cur.py + (cur.ny - cur.py) * move;
      dot.setAttribute('cx', cxp); dot.setAttribute('cy', cyp);
      for (k = 0; k < NP; k++) {
        var p = cur.pairs[k], pe = pairEls[k], vis = !idle && u >= k * 110 && u < 1400 ? 1 : 0, tie = p.bp === p.bm;
        pe.line.setAttribute('x1', cur.px - p.dx); pe.line.setAttribute('y1', cur.py - p.dy);
        pe.line.setAttribute('x2', cur.px + p.dx); pe.line.setAttribute('y2', cur.py + p.dy);
        pe.a.setAttribute('cx', cur.px + p.dx); pe.a.setAttribute('cy', cur.py + p.dy);
        pe.b.setAttribute('cx', cur.px - p.dx); pe.b.setAttribute('cy', cur.py - p.dy);
        pe.a.setAttribute('fill', tie ? '#c4c7cf' : (p.bp < p.bm ? '#a3162e' : '#f0c4cb'));
        pe.b.setAttribute('fill', tie ? '#c4c7cf' : (p.bm < p.bp ? '#a3162e' : '#f0c4cb'));
        pe.line.setAttribute('opacity', vis); pe.a.setAttribute('opacity', vis); pe.b.setAttribute('opacity', vis);
      }
      var showArrow = !idle && u >= 900 && u < 1400 && (cur.nx !== cur.px || cur.ny !== cur.py);
      arrow.setAttribute('x1', cur.px); arrow.setAttribute('y1', cur.py); arrow.setAttribute('x2', cur.nx); arrow.setAttribute('y2', cur.ny);
      arrow.setAttribute('opacity', showArrow ? 1 : 0);
      var inTurn = t >= T_TURN0 && t < T_TURN1;
      capB.textContent = inTurn ? 'paused for the agent’s turn' :
        (cur.ties + ' of ' + NP + ' pairs tie' + (cur.big ? ' after the change' : ': small changes, same reward'));
      // panel 3
      var active = -1;
      for (k = 0; k < OPS.length; k++) if (inTurn && t >= OPS[k].t0) active = k;
      for (k = 0; k < OPS.length; k++) {
        opEls[k].bg.setAttribute('fill', k === active ? '#222' : '#f3f4f6');
        opEls[k].tx.setAttribute('fill', k === active ? '#fff' : '#555');
      }
      upDot.setAttribute('opacity', 0); downDot.setAttribute('opacity', 0);
      if (active >= 0) {
        var q = clamp((t - OPS[active].t0) / 700);
        if (OPS[active].dir === 'up') { upDot.setAttribute('opacity', 1); upDot.setAttribute('cy', 186 - 124 * q); }
        else { downDot.setAttribute('opacity', 1); downDot.setAttribute('cy', 56 + 124 * q); }
        capC.textContent = OPS[active].name + ': ' + OPS[active].msg;
      } else capC.textContent = t < T_TURN0 ? 'the phone trains; the agent waits for its turn' : 'training continues with the new settings';
    }
    if (reduce) { frame(LOOP - 600); return; }
    var start = null, visible = true;
    if ('IntersectionObserver' in window) new IntersectionObserver(function (es) { visible = es[0].isIntersecting; }).observe(svgA);
    function tick(now) {
      if (start === null) start = now;
      if (visible) frame((now - start) % LOOP);
      window.requestAnimationFrame(tick);
    }
    window.requestAnimationFrame(tick);
  }

  /* ============================ bit-allocation map ============================ */
  function initBitmap() {
    var wrap = document.getElementById('ao-bitmap');
    if (!wrap) return;
    var W = 640, H = 208, x0 = 128, cw = 17.6, y0 = 10, rh = 32, rgap = 9, mode = 'mixed', rects = [], r, c;
    var svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H); svg.setAttribute('role', 'img');
    el(svg, 'title', {}, 'Bits assigned to each of the 112 weight matrices, by matrix type and transformer layer');
    var info = document.getElementById('ao-bitmap-info');
    var DEFAULT_INFO = { mixed: 'Hover or tap a cell to see one matrix.', uniform: 'The public checkpoint: every matrix gets 4 bits, and plain QES trains all of them.' };
    function describe(r, c) {
      var b = mode === 'mixed' ? +ROWS[r].bits.charAt(c) : 4;
      var what = mode === 'uniform' ? '4 bits' : (b === 6 ? '6 bits, trained first' : b === 3 ? '3 bits, frozen' : '4 bits');
      return 'Layer ' + c + ' · ' + ROWS[r].name + ' · ' + what;
    }
    for (r = 0; r < 4; r++) {
      el(svg, 'text', { x: x0 - 10, y: y0 + r * (rh + rgap) + rh / 2 + 4, 'text-anchor': 'end', 'font-size': 12, fill: '#444' }, ROWS[r].name);
      for (c = 0; c < NL; c++) {
        var rect = el(svg, 'rect', { x: x0 + c * cw, y: y0 + r * (rh + rgap), width: cw - 2, height: rh, rx: 1.5, tabindex: 0 });
        rect.style.transition = 'fill .35s ease'; rect.style.cursor = 'pointer';
        (function (rect, r, c) {
          function on() { info.textContent = describe(r, c); rect.setAttribute('stroke', '#222'); rect.setAttribute('stroke-width', 1.6); }
          function off() { rect.removeAttribute('stroke'); rect.removeAttribute('stroke-width'); }
          rect.addEventListener('mouseenter', on); rect.addEventListener('focus', on); rect.addEventListener('click', on);
          rect.addEventListener('mouseleave', off); rect.addEventListener('blur', off);
        })(rect, r, c);
        rects.push({ rect: rect, r: r, c: c });
      }
    }
    for (c = 0; c < NL; c += 3) el(svg, 'text', { x: x0 + c * cw + (cw - 2) / 2, y: y0 + 4 * (rh + rgap) + 8, 'text-anchor': 'middle', 'font-size': 11, fill: '#666' }, c);
    el(svg, 'text', { x: x0 + NL * cw / 2, y: H - 4, 'text-anchor': 'middle', 'font-size': 11.5, fill: '#444' }, 'Transformer layer');
    wrap.appendChild(svg);
    function paint() {
      rects.forEach(function (o) { o.rect.setAttribute('fill', BITCOL[mode === 'mixed' ? +ROWS[o.r].bits.charAt(o.c) : 4]); });
      info.textContent = DEFAULT_INFO[mode];
      Array.prototype.forEach.call(document.querySelectorAll('#ao-bitmap-mode button'), function (b) { b.setAttribute('aria-pressed', b.dataset.mode === mode ? 'true' : 'false'); });
    }
    Array.prototype.forEach.call(document.querySelectorAll('#ao-bitmap-mode button'), function (b) {
      b.addEventListener('click', function () { mode = this.dataset.mode; paint(); });
    });
    paint();
  }

  /* ============================ nudge a weight ============================ */
  function initRound() {
    var wrap = document.getElementById('ao-round');
    if (!wrap) return;
    var slider = document.getElementById('ao-round-u'), uVal = document.getElementById('ao-round-u-val');
    var btn = document.getElementById('ao-round-apply'), rst = document.getElementById('ao-round-reset'), out = document.getElementById('ao-round-out');
    var FINE = 63 / 15;          // a 6-bit grid has 4.2 times as many steps over the same range
    var MAXPOS = 3.2, n = 0, u = +slider.value;
    var W = 640, H = 178, x0 = 214, x1 = 620, lo = -0.4, hi = 3.6;
    function X(v) { return x0 + (v - lo) / (hi - lo) * (x1 - x0); }
    var ROWDEF = [
      { label: '4 bits, each update rounded', y: 40 },
      { label: '4 bits, updates accumulate', y: 86 },
      { label: '6 bits, updates accumulate', y: 132 }
    ];
    function positions() {
      var want = n * u;
      return [0,                                   // round(0 + u) = 0 for any u below half a step
              Math.round(want),                    // residual carried across updates
              Math.round(want * FINE) / FINE, want];
    }
    function draw() {
      wrap.innerHTML = '';
      var svg = document.createElementNS(NS, 'svg');
      svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H); svg.setAttribute('role', 'img');
      el(svg, 'title', {}, 'Where a weight ends up after repeated small updates on a 4-bit grid with rounding, a 4-bit grid with accumulation, and a 6-bit grid with accumulation');
      var pos = positions(), want = pos[3], k, v;
      el(svg, 'line', { x1: X(want), x2: X(want), y1: 16, y2: 150, stroke: '#f09228', 'stroke-width': 1.4, 'stroke-dasharray': '4 3' });
      el(svg, 'text', { x: X(want), y: 11, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#b45309' }, 'where the optimizer wants it');
      ROWDEF.forEach(function (row, i) {
        el(svg, 'text', { x: x0 - 16, y: row.y + 4, 'text-anchor': 'end', 'font-size': 12, fill: '#333' }, row.label);
        el(svg, 'line', { x1: X(lo), x2: X(hi), y1: row.y, y2: row.y, stroke: '#9ca3af' });
        var stepSize = i === 2 ? 1 / FINE : 1;
        for (k = Math.ceil(lo / stepSize); k * stepSize <= hi; k++) {
          v = k * stepSize;
          el(svg, 'line', { x1: X(v), x2: X(v), y1: row.y - (i === 2 ? 5 : 8), y2: row.y + (i === 2 ? 5 : 8), stroke: '#9ca3af', 'stroke-width': 1 });
        }
        var off = Math.abs(pos[i] - want);
        el(svg, 'circle', { cx: X(pos[i]), cy: row.y, r: 6.5, fill: i === 0 ? '#9ca3af' : (i === 1 ? '#5b5fc7' : '#a3162e'), stroke: '#fff', 'stroke-width': 1.5 });
        el(svg, 'text', { x: X(pos[i]), y: row.y + 22, 'text-anchor': 'middle', 'font-size': 10, fill: '#555' }, n === 0 ? 'start' : 'off by ' + off.toFixed(2));
      });
      for (k = 0; k <= 3; k++) el(svg, 'text', { x: X(k), y: 170, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#666' }, k === 0 ? '0' : '+' + k);
      el(svg, 'text', { x: x0 - 16, y: 170, 'text-anchor': 'end', 'font-size': 10.5, fill: '#666' }, 'movement, in 4-bit steps');
      wrap.appendChild(svg);
      uVal.textContent = u.toFixed(2);
      btn.disabled = (n + 1) * u > MAXPOS;
      out.innerHTML = n === 0 ? 'Each press applies the same small update to one weight on three grids.' :
        'After <b>' + n + '</b> update' + (n === 1 ? '' : 's') + ' of ' + u.toFixed(2) + ' steps, the optimizer wants the weight at <b>+' + want.toFixed(2) + '</b>. ' +
        'Rounding every update leaves it at <b>0</b>. Accumulating on the 4-bit grid gives <b>+' + pos[1] + '</b>, in whole-step jumps. ' +
        'On the 6-bit grid it sits at <b>+' + pos[2].toFixed(2) + '</b>.';
    }
    slider.addEventListener('input', function () { u = +this.value; n = 0; draw(); });
    btn.addEventListener('click', function () { n++; draw(); });
    rst.addEventListener('click', function () { n = 0; draw(); });
    draw();
  }

  function init() { initHero(); initBitmap(); initRound(); }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
