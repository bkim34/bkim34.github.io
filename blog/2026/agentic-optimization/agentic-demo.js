/* Agentic optimization toy demo: a self-contained miniature of the project's training loop.
   A small 4-bit classifier (144 integer weight codes) is adapted to a new task with forward
   passes only: mirrored random perturbations, a 0/1 reward per example, and updates that
   accumulate until they are large enough to move a code. The "agent" is a short list of
   hand-written rules standing in for the cloud LLM. It makes the same kinds of changes the
   real agent committed in our runs: step sizes, batch size, an example-selection rule, and
   returning to the best checkpoint.                                                        */
(function (root) {
  'use strict';

  var K = 4;            // classes
  var G = 12;           // weight groups ("matrices")
  var FPG = 3;          // input features per group
  var L = 4;            // latent factors behind the inputs
  var NOISE = 0.25;     // feature noise, relative to the feature's scale
  var D = G * FPG;      // input features
  var NW = K * D;       // weights in total
  var LEVELS = 15;      // 4-bit codes: 0..15
  var N_TRAIN = 240, N_VAL = 200, N_TEST = 1000;
  var PAIRS = 8;        // mirrored pairs per iteration
  var BATCH = 40;       // training examples per iteration
  var BUDGET = 30000;   // on-device evaluations per run
  var TURN_EVERY = 3;   // iterations between agent turns
  var ALPHA_CAP = 1.2;
  var TASK_SEED = 20261211;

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
  function gauss(rng) { // Box-Muller
    var u = 0, v = 0;
    while (u === 0) u = rng();
    v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function groupOf(j) { return Math.floor(j / FPG); }  // feature -> group

  /* ---------- the task: a pretrained model, and a new task it has to adapt to ----------
     Inputs are redundant, as in a large network: every feature is a scaled, noisy view of the
     same few latent factors, so many different sets of weights can express the same change. */
  function buildTask() {
    var rng = mulberry32(TASK_SEED), g, k, j, i, l;
    var scale = [];
    for (g = 0; g < G; g++) scale.push(2.2 * Math.pow(0.72, g));
    for (i = G - 1; i > 0; i--) { j = Math.floor(rng() * (i + 1)); k = scale[i]; scale[i] = scale[j]; scale[j] = k; }
    var mix = [];                                  // feature j reads direction mix[j] of the latent factors
    for (j = 0; j < D; j++) {
      var u = [], nrm = 0;
      for (l = 0; l < L; l++) { u.push(gauss(rng)); nrm += u[l] * u[l]; }
      mix.push(u.map(function (v) { return v / Math.sqrt(nrm); }));
    }
    var W0 = [];
    for (k = 0; k < K; k++) { W0.push([]); for (j = 0; j < D; j++) W0[k].push(2 * rng() - 1); }
    // what the pretrained model computes from the latent factors, and what the new task wants instead
    var Mt = [];
    for (k = 0; k < K; k++) {
      Mt.push([]);
      for (l = 0; l < L; l++) {
        var m = 0;
        for (j = 0; j < D; j++) m += W0[k][j] * scale[groupOf(j)] * mix[j][l];
        Mt[k].push(m + gauss(rng));
      }
    }
    function sample(n) {
      var X = [], Y = [];
      for (var a = 0; a < n; a++) {
        var z = [], x = [], best = 0, bv = -Infinity;
        for (l = 0; l < L; l++) z.push(gauss(rng));
        for (var b = 0; b < D; b++) {
          var v = 0;
          for (l = 0; l < L; l++) v += mix[b][l] * z[l];
          x.push(scale[groupOf(b)] * (v + NOISE * gauss(rng)));
        }
        for (k = 0; k < K; k++) { var s = 0; for (l = 0; l < L; l++) s += Mt[k][l] * z[l]; if (s > bv) { bv = s; best = k; } }
        X.push(x); Y.push(best);
      }
      return { X: X, Y: Y, n: n };
    }
    return { W0: W0, train: sample(N_TRAIN), val: sample(N_VAL), test: sample(N_TEST) };
  }
  function predict(W, x) {
    var b = 0, bv = -Infinity, k, j, s;
    for (k = 0; k < K; k++) { s = 0; for (j = 0; j < D; j++) s += W[k][j] * x[j]; if (s > bv) { bv = s; b = k; } }
    return b;
  }

  /* ---------- 4-bit checkpoint: integer codes on a per-group uniform grid ---------- */
  function quantize(task) {
    var lo = [], step = [], codes = [], g, k, j;
    for (g = 0; g < G; g++) {
      var mn = Infinity, mx = -Infinity;
      for (k = 0; k < K; k++) for (j = g * FPG; j < (g + 1) * FPG; j++) { mn = Math.min(mn, task.W0[k][j]); mx = Math.max(mx, task.W0[k][j]); }
      var pad = 0.25 * (mx - mn); mn -= pad; mx += pad;   // headroom so training can move the extreme weights
      lo.push(mn); step.push((mx - mn) / LEVELS);
    }
    for (k = 0; k < K; k++) {
      codes.push([]);
      for (j = 0; j < D; j++) { g = groupOf(j); codes[k].push(clampCode(Math.round((task.W0[k][j] - lo[g]) / step[g]))); }
    }
    return { lo: lo, step: step, codes: codes };
  }
  function clampCode(c) { return Math.max(0, Math.min(LEVELS, c)); }
  function dequant(ck, codes) {
    var W = [], k, j, g;
    for (k = 0; k < K; k++) { W.push([]); for (j = 0; j < D; j++) { g = groupOf(j); W[k].push(ck.lo[g] + ck.step[g] * codes[k][j]); } }
    return W;
  }
  function accuracy(W, set) {
    var c = 0;
    for (var i = 0; i < set.n; i++) if (predict(W, set.X[i]) === set.Y[i]) c++;
    return c / set.n;
  }
  function correctVector(W, set, idx) {
    var out = [];
    for (var a = 0; a < idx.length; a++) out.push(predict(W, set.X[idx[a]]) === set.Y[idx[a]] ? 1 : 0);
    return out;
  }
  function copyCodes(c) { return c.map(function (r) { return r.slice(); }); }
  function zeros() { var z = []; for (var k = 0; k < K; k++) { z.push([]); for (var j = 0; j < D; j++) z[k].push(0); } return z; }

  /* ---------- a training run ---------- */
  function newRun(task, opts) {
    var ck = quantize(task);
    var run = {
      task: task, opts: opts, ck: ck,
      codes: copyCodes(ck.codes), resid: zeros(),
      sigma: opts.sigma, alpha: opts.alpha, batch: BATCH, selectRule: false, frozen: false,
      rng: mulberry32((opts.seed >>> 0) * 2654435761 + 97),
      evals: 0, iter: 0, done: false,
      curve: [], log: [], last: null,
      useful: [],       // per training example: how often recent candidates disagreed on it
      recentTies: [], best: null, sinceBest: 0, turns: 0, commits: 0
    };
    for (var i = 0; i < N_TRAIN; i++) run.useful.push(1);
    run.curve.push({ evals: 0, test: accuracy(dequant(ck, run.codes), task.test), val: null });
    return run;
  }
  function pickBatch(run) {
    var idx = [], i, n = run.batch, rng = run.rng;
    if (!run.selectRule) { for (i = 0; i < n; i++) idx.push(Math.floor(rng() * N_TRAIN)); return idx; }
    // selection rule: favor examples on which recent candidates disagreed (they carry the signal)
    var tot = 0, cum = [];
    for (i = 0; i < N_TRAIN; i++) { tot += 0.15 + run.useful[i]; cum.push(tot); }
    for (i = 0; i < n; i++) {
      var u = rng() * tot, a = 0, b = N_TRAIN - 1;
      while (a < b) { var m = (a + b) >> 1; if (cum[m] < u) a = m + 1; else b = m; }
      idx.push(a);
    }
    return idx;
  }
  function stochRound(v, rng) { var f = Math.floor(v); return f + (rng() < v - f ? 1 : 0); }

  /* one iteration: PAIRS mirrored perturbations, each scored on the same batch.
     sigma and alpha are both measured in code steps. */
  function iterate(run) {
    if (run.done) return null;
    var task = run.task, ck = run.ck, rng = run.rng, k, j, i, p;
    var idx = pickBatch(run);
    var pairs = [], diffs = [], ties = 0;
    var seen = idx.map(function () { return 0; }), hits = idx.map(function () { return 0; });
    for (p = 0; p < PAIRS; p++) {
      var delta = [], plus = copyCodes(run.codes), minus = copyCodes(run.codes);
      for (k = 0; k < K; k++) {
        delta.push([]);
        for (j = 0; j < D; j++) {
          var d = run.frozen ? 0 : stochRound(run.sigma * gauss(rng), rng);
          delta[k].push(d);
          plus[k][j] = clampCode(run.codes[k][j] + d);
          minus[k][j] = clampCode(run.codes[k][j] - d);
        }
      }
      var cp = correctVector(dequant(ck, plus), task.train, idx), cm = correctVector(dequant(ck, minus), task.train, idx);
      var rp = 0, rm = 0;
      for (i = 0; i < idx.length; i++) { rp += cp[i]; rm += cm[i]; seen[i] += 2; hits[i] += cp[i] + cm[i]; }
      if (rp === rm) ties++;
      pairs.push({ rp: rp, rm: rm, delta: delta });
      diffs.push((rp - rm) / idx.length);
    }
    run.evals += 2 * PAIRS * idx.length;
    // examples on which candidates disagreed are the informative ones
    for (i = 0; i < idx.length; i++) {
      var split = hits[i] > 0 && hits[i] < seen[i] ? 1 : 0;
      run.useful[idx[i]] = 0.6 * run.useful[idx[i]] + 0.8 * split;
    }
    // update: each direction weighted by its normalized reward difference; sub-step updates accumulate
    var sd = 0;
    for (p = 0; p < PAIRS; p++) sd += diffs[p] * diffs[p] / PAIRS;
    sd = Math.sqrt(sd);
    var moved = 0, pending = 0;
    if (sd > 0 && !run.frozen) {
      for (k = 0; k < K; k++) for (j = 0; j < D; j++) {
        var acc = 0;
        for (p = 0; p < PAIRS; p++) acc += (diffs[p] / sd) * pairs[p].delta[k][j];
        run.resid[k][j] += run.alpha * acc / (PAIRS * Math.max(run.sigma, 0.35));
        var whole = Math.round(run.resid[k][j]);
        if (whole !== 0) {
          var nc = clampCode(run.codes[k][j] + whole);
          if (nc !== run.codes[k][j]) moved++;
          run.codes[k][j] = nc; run.resid[k][j] -= whole;
        }
        if (Math.abs(run.resid[k][j]) > 0.1) pending++;
      }
    }
    run.iter++;
    run.recentTies.push(ties / PAIRS);
    var W = dequant(ck, run.codes);
    var pt = { evals: run.evals, test: accuracy(W, task.test), val: null, commit: false };
    run.last = { pairs: pairs.map(function (q) { return { rp: q.rp, rm: q.rm }; }), ties: ties, moved: moved, pending: pending, batch: idx.length };
    if (run.opts.agent && run.iter % TURN_EVERY === 0) agentTurn(run, W, pt);
    run.curve.push(pt);
    if (run.evals >= BUDGET) run.done = true;
    return run.last;
  }

  /* ---------- the stand-in agent: a few hand-written rules ---------- */
  function fmtK(n) { return n >= 1000 ? (n / 1000).toFixed(1) + 'K' : String(n); }
  function pct(v) { return (100 * v).toFixed(1) + '%'; }
  function agentTurn(run, W, pt) {
    var task = run.task;
    var val = accuracy(W, task.val);            // the validation check counts toward the budget
    run.evals += N_VAL; pt.evals = run.evals; pt.val = val;
    run.turns++;
    var recent = run.recentTies.slice(-TURN_EVERY);
    var tieRate = recent.reduce(function (a, b) { return a + b; }, 0) / recent.length;
    var acts = [];
    var entry = { evals: run.evals, turn: run.turns, val: val, tieRate: tieRate, acts: acts };
    run.log.push(entry);
    if (run.frozen) return;
    if (!run.best || val > run.best.val) { run.best = { val: val, codes: copyCodes(run.codes), evals: run.evals }; run.sinceBest = 0; }
    else run.sinceBest++;
    if (run.turns === 1) {
      // first turn: take more, smaller-batch steps and start favoring informative examples
      var a0 = run.alpha; run.alpha = Math.min(2, run.alpha * 2); run.batch = Math.max(10, Math.round(run.batch / 2)); run.selectRule = true;
      acts.push('α ' + a0.toFixed(2) + ' → ' + run.alpha.toFixed(2));
      acts.push('batch ' + BATCH + ' → ' + run.batch);
      acts.push('selection rule: favor examples the candidates disagree on');
    }
    if (tieRate >= 0.45 && run.sigma < 3) {
      var s0 = run.sigma; run.sigma = Math.min(3, run.sigma * 1.6);
      acts.push('σ ' + s0.toFixed(2) + ' → ' + run.sigma.toFixed(2) + ' (too many ties)');
    }
    if (val < run.best.val - 0.04) {
      run.codes = copyCodes(run.best.codes); run.resid = zeros();
      var a1 = run.alpha; run.alpha = run.alpha * 0.5; run.sinceBest = 0;
      acts.push('return to best (' + pct(run.best.val) + ' at ' + fmtK(run.best.evals) + ')');
      acts.push('α ' + a1.toFixed(2) + ' → ' + run.alpha.toFixed(2));
      pt.test = accuracy(dequant(run.ck, run.codes), task.test);
    } else if (run.sinceBest >= 3 && run.turns > 1) {
      var a2 = run.alpha; run.alpha = run.alpha * 0.5; run.sinceBest = 0;
      acts.push('α ' + a2.toFixed(2) + ' → ' + run.alpha.toFixed(2) + ' (no gain for 3 turns)');
    } else if (run.turns > 1 && run.sinceBest === 0 && run.alpha < ALPHA_CAP) {
      // a new best validation score: take larger steps
      var a3 = run.alpha; run.alpha = Math.min(ALPHA_CAP, run.alpha * 1.5);
      acts.push('α ' + a3.toFixed(2) + ' → ' + run.alpha.toFixed(2) + ' (new best)');
    }
    if (run.alpha < 0.03) {
      run.codes = copyCodes(run.best.codes); pt.test = accuracy(dequant(run.ck, run.codes), task.test);
      run.frozen = true;
      acts.push('weights frozen at the best checkpoint');
    }
    if (acts.length) { run.commits++; pt.commit = true; }
  }
  function runToEnd(run) { while (!run.done) iterate(run); return run; }

  var core = { PAIRS: PAIRS, BATCH: BATCH, BUDGET: BUDGET, TURN_EVERY: TURN_EVERY, N_VAL: N_VAL, NW: NW,
               buildTask: buildTask, newRun: newRun, iterate: iterate, runToEnd: runToEnd, fmtK: fmtK };
  if (typeof module !== 'undefined' && module.exports) module.exports = core;
  root.AgenticDemo = core;

  /* =============================== UI =============================== */
  if (typeof document === 'undefined') return;

  var SVGNS = 'http://www.w3.org/2000/svg';
  var COL = { plain: '#2a7de1', agent: '#a6192e' };
  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  function svgEl(svg, tag, attrs, text) {
    var e = document.createElementNS(SVGNS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    svg.appendChild(e); return e;
  }
  function newSvg(W, H, label) {
    var svg = document.createElementNS(SVGNS, 'svg');
    svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H); svg.setAttribute('role', 'img');
    var t = document.createElementNS(SVGNS, 'title'); t.textContent = label; svg.appendChild(t);
    return svg;
  }

  var ui = { agent: false, sigma: 0.3, alpha: 0.1, seed: 0, run: null, ghosts: [], timer: null, task: null };

  function init() {
    if (!$('aodemo')) return;
    ui.task = buildTask();
    Array.prototype.forEach.call($('ao-opt').querySelectorAll('button'), function (b) {
      b.addEventListener('click', function () { ui.agent = this.dataset.opt === 'agent'; sync(); reset(); });
    });
    $('ao-sigma').addEventListener('input', function () { ui.sigma = +this.value; sync(); reset(); });
    $('ao-alpha').addEventListener('input', function () { ui.alpha = +this.value; sync(); reset(); });
    $('ao-seed').addEventListener('change', function () { ui.seed = (+this.value || 0) >>> 0; reset(); });
    $('ao-step').addEventListener('click', function () { stopPlay(); step(); });
    $('ao-play').addEventListener('click', function () { if (ui.timer) stopPlay(); else play(); });
    $('ao-run').addEventListener('click', function () { stopPlay(); runToEnd(ui.run); render(); });
    $('ao-reset').addEventListener('click', function () { stopPlay(); reset(); });
    $('ao-clear').addEventListener('click', function () { ui.ghosts = []; render(); });
    ui.sigma = +$('ao-sigma').value; ui.alpha = +$('ao-alpha').value; ui.seed = (+$('ao-seed').value || 0) >>> 0;
    sync();
    ui.run = newRun(ui.task, { agent: ui.agent, sigma: ui.sigma, alpha: ui.alpha, seed: ui.seed });
    render();
  }
  function sync() {
    Array.prototype.forEach.call($('ao-opt').querySelectorAll('button'), function (b) {
      b.setAttribute('aria-pressed', (b.dataset.opt === 'agent') === ui.agent ? 'true' : 'false');
    });
    $('ao-sigma-val').textContent = ui.sigma.toFixed(2);
    $('ao-alpha-val').textContent = ui.alpha.toFixed(2);
  }
  function reset() {
    stopPlay();
    if (ui.run && ui.run.iter > 0) { ui.ghosts.push(ui.run); if (ui.ghosts.length > 5) ui.ghosts.shift(); }
    ui.run = newRun(ui.task, { agent: ui.agent, sigma: ui.sigma, alpha: ui.alpha, seed: ui.seed });
    render();
  }
  function step() { if (ui.run.done) return; iterate(ui.run); render(); if (ui.run.done) stopPlay(); }
  function play() {
    if (ui.run.done) reset();
    $('ao-play').textContent = 'Pause';
    ui.timer = setInterval(step, 130);
  }
  function stopPlay() { if (ui.timer) { clearInterval(ui.timer); ui.timer = null; } if ($('ao-play')) $('ao-play').textContent = 'Play'; }

  function render() {
    var run = ui.run;
    renderPairs(run); renderReadouts(run); renderCurve(); renderLog(run);
    $('ao-step').disabled = run.done; $('ao-run').disabled = run.done;
    $('ao-clear').disabled = ui.ghosts.length === 0;
    $('ao-count').textContent = fmtK(Math.min(run.evals, BUDGET)) + ' / ' + fmtK(BUDGET);
  }

  function renderPairs(run) {
    var W = 440, H = 196, padL = 40, padR = 8, padT = 26, padB = 30, iw = W - padL - padR, ih = H - padT - padB;
    var svg = newSvg(W, H, 'Batch accuracy of each mirrored pair of candidate models in the latest iteration');
    var last = run.last, p;
    if (!last) {
      svgEl(svg, 'rect', { x: padL, y: padT, width: iw, height: ih, fill: '#fafafa', stroke: '#e5e7eb' });
      svgEl(svg, 'text', { x: padL + iw / 2, y: padT + ih / 2 - 6, 'text-anchor': 'middle', 'font-size': 11.5, fill: '#6b7280' }, 'Press Next iteration: the phone scores 8 mirrored pairs');
      svgEl(svg, 'text', { x: padL + iw / 2, y: padT + ih / 2 + 10, 'text-anchor': 'middle', 'font-size': 11.5, fill: '#6b7280' }, 'of random weight changes on the same batch of examples.');
    } else {
      var lo = Infinity, hi = -Infinity, n = last.batch;
      last.pairs.forEach(function (q) { lo = Math.min(lo, q.rp, q.rm); hi = Math.max(hi, q.rp, q.rm); });
      lo = Math.max(0, lo - 3); hi = Math.min(n, hi + 2); if (hi - lo < 6) hi = Math.min(n, lo + 6);
      var y = function (v) { return padT + ih - ((v - lo) / (hi - lo)) * ih; };
      var ticks = [lo, Math.round((lo + hi) / 2), hi];
      ticks.forEach(function (t) {
        svgEl(svg, 'line', { x1: padL, x2: W - padR, y1: y(t), y2: y(t), stroke: '#eee' });
        svgEl(svg, 'text', { x: padL - 5, y: y(t) + 3.5, 'text-anchor': 'end', 'font-size': 9, fill: '#6b7280' }, Math.round(100 * t / n) + '%');
      });
      var bw = iw / PAIRS, barW = bw * 0.3;
      for (p = 0; p < PAIRS; p++) {
        var q = last.pairs[p], cx = padL + bw * p + bw / 2, tie = q.rp === q.rm;
        var cPlus = tie ? '#c4c7cf' : '#5b5fc7', cMinus = tie ? '#9ca3af' : '#5b5fc7';
        svgEl(svg, 'rect', { x: cx - barW - 1, y: y(q.rp), width: barW, height: Math.max(1, y(lo) - y(q.rp)), fill: cPlus });
        svgEl(svg, 'rect', { x: cx + 1, y: y(q.rm), width: barW, height: Math.max(1, y(lo) - y(q.rm)), fill: '#fff', stroke: cMinus, 'stroke-width': 1.2 });
        var d = q.rp - q.rm;
        svgEl(svg, 'text', { x: cx, y: Math.min(y(q.rp), y(q.rm)) - 5, 'text-anchor': 'middle', 'font-size': 9.5, fill: tie ? '#9ca3af' : '#333', 'font-weight': tie ? 400 : 700 }, tie ? 'tie' : (d > 0 ? '+' + d : '−' + (-d)));
        svgEl(svg, 'text', { x: cx, y: H - padB + 13, 'text-anchor': 'middle', 'font-size': 9.5, fill: '#555' }, 'pair ' + (p + 1));
      }
      svgEl(svg, 'line', { x1: padL, x2: W - padR, y1: y(lo), y2: y(lo), stroke: '#999' });
    }
    svgEl(svg, 'text', { x: padL - 32, y: 12, 'font-size': 10, fill: '#666' }, 'batch accuracy of each candidate (label: examples gained by + over −)');
    var wrap = $('ao-pairs'); wrap.innerHTML = ''; wrap.appendChild(svg);
  }

  function renderReadouts(run) {
    var last = run.last;
    var rows = [
      ['perturbation σ', run.sigma.toFixed(2), run.sigma !== run.opts.sigma],
      ['step size α', run.frozen ? 'frozen' : run.alpha.toFixed(2), run.alpha !== run.opts.alpha],
      ['batch size', String(run.batch), run.batch !== BATCH],
      ['tied pairs', last ? last.ties + ' of ' + PAIRS : '–'],
      ['codes moved', last ? last.moved + ' of ' + NW : '–'],
      ['still accumulating', last ? String(last.pending) : '–']
    ];
    $('ao-readouts').innerHTML = rows.map(function (r) {
      return '<div><span class="k">' + r[0] + '</span><span class="v' + (r[2] ? ' red' : '') + '">' + r[1] + '</span></div>';
    }).join('');
    var msg;
    if (!last) msg = '<span class="wait">Each pair applies one random change to the weight codes in both directions (+ and −). The pair’s reward difference decides how far the weights move along that change.</span>';
    else if (run.frozen) msg = 'The agent has frozen the weights at its best checkpoint; the remaining evaluations change nothing.';
    else {
      var wasted = last.ties * 2 * last.batch;
      msg = 'Iteration ' + run.iter + ': ';
      msg += last.ties === 0 ? 'every pair told the two directions apart. ' :
        '<b>' + last.ties + '</b> of ' + PAIRS + ' pairs tied, so ' + wasted + ' of the ' + (2 * PAIRS * last.batch) + ' evaluations gave no signal. ';
      msg += last.moved === 0 ? 'No code moved: the update was smaller than one 4-bit step everywhere, and it is kept for later.' :
        '<b>' + last.moved + '</b> code' + (last.moved === 1 ? '' : 's') + ' moved by a full 4-bit step; ' + last.pending + ' more hold a partial update.';
    }
    $('ao-verdict').innerHTML = msg;
  }

  function linePath(curve, X, Y) {
    var d = '';
    for (var i = 0; i < curve.length; i++) d += (i ? ' L' : 'M') + X(Math.min(curve[i].evals, BUDGET)).toFixed(1) + ' ' + Y(curve[i].test).toFixed(1);
    return d;
  }
  function renderCurve() {
    var W = 440, H = 212, padL = 40, padR = 12, padT = 14, padB = 34, iw = W - padL - padR, ih = H - padT - padB;
    var runs = ui.ghosts.concat([ui.run]), lo = 0.45, hi = 0.85;
    runs.forEach(function (r) { r.curve.forEach(function (pt) { lo = Math.min(lo, Math.floor(pt.test * 20) / 20); hi = Math.max(hi, Math.ceil(pt.test * 20) / 20); }); });
    var X = function (e) { return padL + (e / BUDGET) * iw; };
    var Y = function (v) { return padT + ih - ((v - lo) / (hi - lo)) * ih; };
    var svg = newSvg(W, H, 'Test accuracy against on-device evaluations for the current run and earlier runs');
    for (var g = Math.ceil(lo * 10) / 10; g <= hi + 1e-9; g += 0.1) {
      svgEl(svg, 'line', { x1: padL, x2: W - padR, y1: Y(g), y2: Y(g), stroke: '#eee' });
      svgEl(svg, 'text', { x: padL - 5, y: Y(g) + 3.5, 'text-anchor': 'end', 'font-size': 9, fill: '#6b7280' }, Math.round(g * 100) + '%');
    }
    [0, 10000, 20000, 30000].forEach(function (e) {
      svgEl(svg, 'line', { x1: X(e), x2: X(e), y1: padT + ih, y2: padT + ih + 4, stroke: '#999' });
      svgEl(svg, 'text', { x: X(e), y: padT + ih + 15, 'text-anchor': 'middle', 'font-size': 9.5, fill: '#555' }, e ? e / 1000 + 'K' : '0');
    });
    svgEl(svg, 'line', { x1: padL, x2: W - padR, y1: padT + ih, y2: padT + ih, stroke: '#999' });
    svgEl(svg, 'text', { x: padL + iw / 2, y: H - 4, 'text-anchor': 'middle', 'font-size': 10, fill: '#555' }, 'on-device evaluations');
    runs.forEach(function (r, i) {
      var cur = i === runs.length - 1, c = r.opts.agent ? COL.agent : COL.plain;
      var a = { d: linePath(r.curve, X, Y), fill: 'none', stroke: c, 'stroke-width': cur ? 2.2 : 1.3, 'stroke-opacity': cur ? 1 : 0.45, 'stroke-linejoin': 'round' };
      if (!r.opts.agent) a['stroke-dasharray'] = cur ? '6 3' : '4 3';
      svgEl(svg, 'path', a);
      if (cur) {
        r.curve.forEach(function (pt) { if (pt.commit) svgEl(svg, 'circle', { cx: X(Math.min(pt.evals, BUDGET)), cy: Y(pt.test), r: 2.8, fill: '#222' }); });
        var lastPt = r.curve[r.curve.length - 1];
        svgEl(svg, 'circle', { cx: X(Math.min(lastPt.evals, BUDGET)), cy: Y(lastPt.test), r: 3.6, fill: r.opts.agent ? c : '#fff', stroke: c, 'stroke-width': 1.8 });
        var lx = X(Math.min(lastPt.evals, BUDGET)), anchor = lx > W - 60 ? 'end' : 'start';
        svgEl(svg, 'text', { x: lx + (anchor === 'end' ? -7 : 7), y: Y(lastPt.test) - 7, 'text-anchor': anchor, 'font-size': 10.5, 'font-weight': 700, fill: '#222' }, (100 * lastPt.test).toFixed(1) + '%');
      }
    });
    var wrap = $('ao-curve'); wrap.innerHTML = ''; wrap.appendChild(svg);
  }

  function renderLog(run) {
    var el = $('ao-log'), html = '';
    if (!run.opts.agent) {
      html = '<li class="none">Plain QES: no agent. σ, α and the batch size stay where you set them for the whole run.</li>';
    } else if (run.log.length === 0) {
      html = '<li class="none">The agent gets a turn every ' + TURN_EVERY + ' iterations. Each turn starts with a validation check (' + N_VAL + ' evaluations, counted toward the budget).</li>';
    } else {
      for (var i = run.log.length - 1; i >= 0; i--) {
        var e = run.log[i];
        html += '<li><span class="ev">' + fmtK(e.evals) + '</span><span class="what">validation ' + pct(e.val) + ', ' + Math.round(100 * e.tieRate) + '% ties' +
          (e.acts.length ? ' → <b>' + e.acts.map(esc).join('; ') + '</b>' : ' → <span class="nochange">no change</span>') + '</span></li>';
      }
    }
    el.innerHTML = html;
    $('ao-log-count').textContent = run.opts.agent && run.turns ? '(' + run.commits + ' change' + (run.commits === 1 ? '' : 's') + ' in ' + run.turns + ' turns)' : '';
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})(typeof window !== 'undefined' ? window : this);
