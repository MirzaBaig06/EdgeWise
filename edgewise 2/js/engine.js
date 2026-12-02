/* EdgeWise ML engine: no dependencies, runs in browser or Node */
const EW = (() => {
let seed = 42;
const reseed = s => { seed = s; };
const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(rnd() || 1e-12)) * Math.cos(2 * Math.PI * rnd());
const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const mean = a => a.reduce((s, v) => s + v, 0) / (a.length || 1);
const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
const median = a => { const s = [...a].sort((x, y) => x - y), n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : 0; };

function parseCSV(text) {
  text = text.replace(/^﻿/, '');
  const first = text.slice(0, text.indexOf('\n') + 1 || text.length);
  const delim = [',', ';', '\t', '|'].map(d => [d, first.split(d).length]).sort((a, b) => b[1] - a[1])[0][0];
  const rows = []; let row = [], cur = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; }
    else if (c === '"' && cur === '') q = true;
    else if (c === delim) { row.push(cur); cur = ''; }
    else if (c === '\n' || c === '\r') { if (c === '\r' && text[i + 1] === '\n') i++; row.push(cur); cur = ''; if (row.some(v => v.trim() !== '')) rows.push(row); row = []; }
    else cur += c;
  }
  row.push(cur); if (row.some(v => v.trim() !== '')) rows.push(row);
  if (rows.length < 2) throw new Error('The file needs a header row and data rows.');
  const seen = {};
  const header = rows[0].map((h, i) => { let n = h.trim() || 'column_' + (i + 1); if (seen[n]) n += '_' + (++seen[n]); else seen[n] = 1; return n; });
  if (header.length < 2) throw new Error('The file needs at least two columns.');
  return { header, rows: rows.slice(1).map(r => header.map((_, i) => (r[i] ?? '').trim())), delim };
}

const MISSING = /^(|na|n\/a|nan|null|none|\?|-)$/i;
const NUM = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;
const DATE = /^(\d{4}[-\/]\d{1,2}[-\/]\d{1,2}|\d{1,2}[-\/]\d{1,2}[-\/]\d{2,4})([ T].*)?$|^\d{1,2}:\d{2}(:\d{2})?$/;

function profile(data) {
  return data.header.map((name, i) => {
    const vals = data.rows.map(r => r[i]);
    const present = vals.filter(v => !MISSING.test(v));
    const uniq = new Set(present);
    const nNum = present.filter(v => NUM.test(v)).length;
    const nDate = present.filter(v => DATE.test(v)).length;
    let type = 'category';
    if (present.length && nNum / present.length > 0.95) type = 'number';
    else if (present.length && nDate / present.length > 0.9) type = 'date';
    const c = { name, i, type, missing: vals.length - present.length, unique: uniq.size };
    if (type === 'number') {
      const n = present.filter(v => NUM.test(v)).map(Number);
      let lo = Infinity, hi = -Infinity; for (const v of n) { if (v < lo) lo = v; if (v > hi) hi = v; }
      Object.assign(c, { min: lo, max: hi, mean: mean(n), std: std(n), median: median(n), integer: n.every(Number.isInteger) });
    }
    const counts = {}; for (const v of present) counts[v] = (counts[v] || 0) + 1;
    c.top = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 30);
    // identifier or constant columns carry no learnable signal
    let drop = null;
    if (uniq.size <= 1) drop = 'only one value';
    else if (type === 'date') drop = 'date/time (used for ordering only)';
    else if (/^(id|uid|udi|index|row|sr\.?no|s\.?no|serial|unnamed.*)$|(_id|\sid)$/i.test(name) && uniq.size > present.length * 0.9) drop = 'looks like an ID';
    else if (type === 'category' && uniq.size > Math.min(50, present.length * 0.5)) drop = 'too many different text values';
    else if (type === 'number' && c.integer && uniq.size === vals.length && present.every((v, k) => k === 0 || Number(v) - Number(present[k - 1]) === 1)) drop = 'looks like a row number';
    c.drop = drop;
    return c;
  });
}

const taskFor = c => c.type === 'number' && !(c.unique <= 10 && c.integer) ? 'regression' : 'classification';

function guessTarget(cols) {
  const ok = cols.filter(c => !c.drop && !(taskFor(c) === 'classification' && c.unique > 20));
  if (!ok.length) return null;
  const hint = /(target|label|class|output|outcome|result|status|fail|fault|occup|quality|activity|anomaly|species|price|consum|energy|demand|yield|rul|^y$)/i;
  const score = c => (hint.test(c.name) ? 100 : 0) + (c.i === cols.length - 1 ? 50 : 0) + c.i / cols.length;
  return ok.sort((a, b) => score(b) - score(a))[0].i;
}

// A feature that almost reproduces the target on its own is probably leaking the answer
function findLeaks(data, cols, t, task, feats) {
  const leaks = [];
  const rows = data.rows.filter(r => !MISSING.test(r[t]));
  for (const f of feats) {
    if (task === 'regression' && cols[f].type === 'number') {
      const p = rows.filter(r => NUM.test(r[f])).map(r => [+r[f], +r[t]]);
      const mx = mean(p.map(v => v[0])), my = mean(p.map(v => v[1]));
      let sxy = 0, sx = 0, sy = 0; for (const [x, y] of p) { sxy += (x - mx) * (y - my); sx += (x - mx) ** 2; sy += (y - my) ** 2; }
      if (sx && sy && Math.abs(sxy / Math.sqrt(sx * sy)) > 0.998) leaks.push(f);
    } else if (task === 'classification' && cols[f].unique <= 50) {
      const m = new Map(); for (const r of rows) { if (!m.has(r[f])) m.set(r[f], new Set()); m.get(r[f]).add(r[t]); }
      if ([...m.values()].every(s => s.size === 1) && rows.length / m.size > 5) leaks.push(f);
    }
  }
  return leaks;
}

function prepare(data, cols, t, feats, opts = {}) {
  reseed(opts.seed ?? 42);
  const task = taskFor(cols[t]);
  let rows = data.rows.filter(r => !MISSING.test(r[t]) && (task !== 'regression' || NUM.test(r[t])));
  const notes = [];
  if (rows.length < 30) throw new Error('At least 30 rows with a value in the target column are needed.');
  if (!feats.length) throw new Error('No input columns are selected. Tick at least one above, then train again.');
  const classes = task === 'classification' ? [...new Set(rows.map(r => r[t]))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true })) : null;
  if (classes && classes.length < 2) throw new Error('The target has only one class.');
  if (classes && classes.length > 20) throw new Error('The target has more than 20 classes.');
  const cap = opts.cap || 5000;
  const dateCol = cols.find(c => c.type === 'date');
  let ordered = !!dateCol;
  if (rows.length > cap) {
    const keep = shuffle(rows.map((_, i) => i)).slice(0, cap).sort((a, b) => a - b);
    notes.push(`Large file: using a random sample of ${cap} of ${rows.length} rows to keep training fast.`);
    rows = keep.map(i => rows[i]);
  }
  const n = rows.length, a = Math.floor(n * 0.6), b = Math.floor(n * 0.8);
  let idx = rows.map((_, i) => i), parts;
  if (ordered) {
    parts = [idx.slice(0, a), idx.slice(a, b), idx.slice(b)];
    if (classes && !parts.every(p => new Set(p.map(i => rows[i][t])).size === classes.length)) {
      ordered = false;
      notes.push('A time column exists, but a time-ordered split would leave classes out, so a random split was used. Scores may be optimistic.');
    } else notes.push(`Time column "${dateCol.name}" found: trained on earlier rows and tested on later ones (file order is assumed to be time order).`);
  }
  if (!ordered) {
    parts = [[], [], []];
    const groups = classes ? classes.map(c => idx.filter(i => rows[i][t] === c)) : [idx];
    for (const g of groups) { shuffle(g); const x = Math.round(g.length * 0.6), y = Math.round(g.length * 0.8); parts[0].push(...g.slice(0, x)); parts[1].push(...g.slice(x, y)); parts[2].push(...g.slice(y)); }
    parts.forEach(shuffle);
  }
  // fit preprocessing on training rows only
  const enc = feats.map(f => {
    const c = cols[f];
    if (c.type === 'number') {
      const v = parts[0].map(i => rows[i][f]).filter(s => NUM.test(s)).map(Number);
      return { f, name: c.name, num: true, med: median(v), mean: mean(v), std: std(v) || 1, min: c.min, max: c.max, integer: c.integer };
    }
    const m = {}; for (const i of parts[0]) { const s = rows[i][f]; if (!MISSING.test(s)) m[s] = (m[s] || 0) + 1; }
    const cats = Object.keys(m).sort((x, y) => m[y] - m[x]).slice(0, 20);
    return { f, name: c.name, num: false, cats, mode: cats[0] };
  });
  const raw = i => enc.map(e => { const s = rows[i][e.f]; if (e.num) return NUM.test(s) ? +s : NaN; return MISSING.test(s) ? null : s; });
  const y = i => classes ? classes.indexOf(rows[i][t]) : +rows[i][t];
  const [train, val, test] = parts.map(p => ({ raw: p.map(raw), y: p.map(y) }));
  const ys = classes ? null : { mean: mean(train.y), std: std(train.y) || 1 };
  return { task, classes, enc, train, val, test, ys, notes, n, target: cols[t].name };
}

function transform(enc, raw) {
  return raw.map(r => {
    const out = [];
    enc.forEach((e, k) => {
      if (e.num) out.push(((Number.isNaN(r[k]) ? e.med : r[k]) - e.mean) / e.std);
      else { const v = r[k] ?? e.mode; for (const c of e.cats) out.push(v === c ? 1 : 0); }
    });
    return out;
  });
}

/* ---------- models: fit(X, y, K) returns {predict(x), bytes} ; K = 0 means regression ---------- */
const argmax = a => a.reduce((b, v, i) => v > a[b] ? i : b, 0);
const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((p, v) => p + v, 0); return e.map(v => v / s); };

function solve(A, b) {
  const n = b.length;
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
    for (let r = c + 1; r < n; r++) { const f = A[r][c] / A[c][c]; for (let k = c; k < n; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c]; }
  }
  const w = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = b[r]; for (let k = r + 1; k < n; k++) s -= A[r][k] * w[k]; w[r] = s / A[r][r]; }
  return w;
}

function linearRegression(X, y) {
  const d = X[0].length + 1, A = Array.from({ length: d }, () => new Array(d).fill(0)), b = new Array(d).fill(0);
  X.forEach((x, i) => { const v = [1, ...x]; for (let j = 0; j < d; j++) { b[j] += v[j] * y[i]; for (let k = 0; k < d; k++) A[j][k] += v[j] * v[k]; } });
  for (let j = 0; j < d; j++) A[j][j] += j ? 1e-3 : 1e-9;
  const w = solve(A, b);
  return { predict: x => x.reduce((s, v, j) => s + v * w[j + 1], w[0]), bytes: d * 4, explain: () => ({ kind: 'sum' }) };
}

// logistic regression (softmax) and linear SVM (one-vs-rest hinge)
function linearClassifier(kind) {
  return (X, y, K) => {
    const d = X[0].length, W = Array.from({ length: K }, () => new Array(d + 1).fill(0));
    const idx = X.map((_, i) => i), epochs = Math.max(20, Math.min(150, Math.ceil(60000 / X.length)));
    for (let ep = 0; ep < epochs; ep++) {
      shuffle(idx);
      const lr = (kind === 'svm' ? 0.05 : 0.2) / (1 + ep * 0.1);
      for (const i of idx) {
        const x = X[i], z = W.map(w => { let s = w[d]; for (let j = 0; j < d; j++) s += w[j] * x[j]; return s; });
        const p = kind === 'logistic' ? softmax(z) : null;
        for (let k = 0; k < K; k++) {
          const t = y[i] === k ? 1 : -1;
          const g = kind === 'logistic' ? p[k] - (y[i] === k ? 1 : 0) : (t * z[k] < 1 ? -t : 0);
          const w = W[k];
          for (let j = 0; j < d; j++) w[j] -= lr * (g * x[j] + 1e-4 * w[j]);
          w[d] -= lr * g;
        }
      }
    }
    const z = x => W.map(w => x.reduce((s, v, j) => s + v * w[j], w[d]));
    return { predict: x => argmax(z(x)), bytes: K * (d + 1) * 4, explain: x => kind === 'logistic' ? { kind: 'prob', v: softmax(z(x)) } : { kind: 'score', v: z(x) } };
  };
}

function knn(X, y, K) {
  const k = Math.min(7, X.length);
  const nearest = x => {
      const best = [];
      for (let i = 0; i < X.length; i++) {
        let s = 0; const r = X[i];
        for (let j = 0; j < x.length; j++) { const t = r[j] - x[j]; s += t * t; }
        if (best.length < k || s < best[best.length - 1][0]) { let p = best.length; while (p > 0 && best[p - 1][0] > s) p--; best.splice(p, 0, [s, y[i]]); if (best.length > k) best.pop(); }
      }
      return best.map(v => v[1]);
  };
  const count = l => { const c = new Array(K).fill(0); for (const v of l) c[v]++; return c; };
  return {
    predict: x => K ? argmax(count(nearest(x))) : mean(nearest(x)),
    explain: x => K ? { kind: 'neighbours', v: count(nearest(x)) } : { kind: 'values', v: nearest(x) },
    bytes: X.length * (X[0].length + 1) * 4
  };
}

function naiveBayes(X, y, K) {
  const d = X[0].length;
  const stats = Array.from({ length: K }, (_, k) => {
    const r = X.filter((_, i) => y[i] === k);
    const mu = [], v = [];
    for (let j = 0; j < d; j++) { const c = r.map(x => x[j]); const m = mean(c); mu.push(m); v.push(mean(c.map(z => (z - m) ** 2)) + 1e-2); }
    return { lp: Math.log((r.length + 1) / (X.length + K)), mu, v };
  });
  const z = x => stats.map(s => x.reduce((a, z, j) => a - 0.5 * Math.log(s.v[j]) - (z - s.mu[j]) ** 2 / (2 * s.v[j]), s.lp));
  return { predict: x => argmax(z(x)), bytes: K * (2 * d + 1) * 4, explain: x => ({ kind: 'prob', v: softmax(z(x)) }) };
}

function buildTree(X, y, K, ids, o, depth, imp) {
  const n = ids.length;
  let counts, sum = 0, sq = 0, impurity;
  if (K) { counts = new Array(K).fill(0); for (const i of ids) counts[y[i]]++; impurity = n - counts.reduce((s, c) => s + c * c, 0) / n; }
  else { for (const i of ids) { sum += y[i]; sq += y[i] * y[i]; } impurity = sq - sum * sum / n; }
  const leaf = () => { o.nodes++; return { v: K ? argmax(counts) : sum / n, p: K ? counts.map(c => c / n) : null }; };
  if (depth >= o.maxDepth || n < o.minSplit || impurity < 1e-9) return leaf();
  const d = X[0].length;
  let feats = [...Array(d).keys()]; if (o.mtry < d) feats = shuffle(feats).slice(0, o.mtry);
  let best = null;
  for (const j of feats) {
    const s = ids.slice().sort((a, b) => X[a][j] - X[b][j]);
    const L = K ? new Array(K).fill(0) : null; let ls = 0, lq = 0;
    let lsq = 0, rsq = K ? counts.reduce((a, c) => a + c * c, 0) : 0;
    for (let p = 0; p < n - 1; p++) {
      const i = s[p], nl = p + 1, nr = n - nl;
      if (K) { const c = y[i]; lsq += 2 * L[c] + 1; rsq -= 2 * (counts[c] - L[c]) - 1; L[c]++; }
      else { ls += y[i]; lq += y[i] * y[i]; }
      if (X[i][j] === X[s[p + 1]][j] || nl < o.minLeaf || nr < o.minLeaf) continue;
      const child = K ? (nl - lsq / nl) + (nr - rsq / nr) : (lq - ls * ls / nl) + ((sq - lq) - (sum - ls) ** 2 / nr);
      if (!best || child < best.child) best = { child, j, t: (X[i][j] + X[s[p + 1]][j]) / 2 };
    }
  }
  if (!best || impurity - best.child < 1e-9) return leaf();
  imp[best.j] += impurity - best.child;
  const l = [], r = []; for (const i of ids) (X[i][best.j] <= best.t ? l : r).push(i);
  o.nodes++;
  return { j: best.j, t: best.t, l: buildTree(X, y, K, l, o, depth + 1, imp), r: buildTree(X, y, K, r, o, depth + 1, imp) };
}
const walk = (node, x) => { while (node.l) node = x[node.j] <= node.t ? node.l : node.r; return node; };

function decisionTree(X, y, K) {
  const o = { maxDepth: 8, minSplit: 8, minLeaf: 3, mtry: Infinity, nodes: 0 }, imp = new Array(X[0].length).fill(0);
  const root = buildTree(X, y, K, X.map((_, i) => i), o, 0, imp);
  const path = x => { const steps = []; let n = root; while (n.l) { const left = x[n.j] <= n.t; steps.push({ j: n.j, t: n.t, left }); n = left ? n.l : n.r; } return { kind: 'path', steps }; };
  return { predict: x => walk(root, x).v, bytes: o.nodes * 12, imp, explain: path };
}

function randomForest(X, y, K) {
  const d = X[0].length, trees = [], imp = new Array(d).fill(0); let nodes = 0;
  for (let t = 0; t < 30; t++) {
    const ids = Array.from({ length: Math.min(X.length, 3000) }, () => Math.floor(rnd() * X.length));
    const o = { maxDepth: 10, minSplit: 6, minLeaf: 2, mtry: Math.max(1, Math.round(K ? Math.sqrt(d) : d * 0.6)), nodes: 0 };
    trees.push(buildTree(X, y, K, ids, o, 0, imp)); nodes += o.nodes;
  }
  return {
    predict: x => {
      if (!K) return mean(trees.map(t => walk(t, x).v));
      const s = new Array(K).fill(0); for (const t of trees) { const p = walk(t, x).p; for (let k = 0; k < K; k++) s[k] += p[k]; } return argmax(s);
    },
    bytes: nodes * 12, imp,
    explain: x => {
      const v = trees.map(t => walk(t, x).v);
      if (!K) return { kind: 'trees', v };
      const c = new Array(K).fill(0); for (const t of trees) walk(t, x).p.forEach((p, k) => { c[k] += p / trees.length; }); return { kind: 'forest', v: c };
    }
  };
}

// multi-class AdaBoost (SAMME) with shallow trees, using weighted resampling
function adaBoost(X, y, K) {
  const n = X.length; let w = new Array(n).fill(1 / n); const learners = []; let nodes = 0;
  for (let m = 0; m < 30; m++) {
    const cum = []; w.reduce((s, v, i) => (cum[i] = s + v), 0);
    const ids = Array.from({ length: n }, () => { const u = rnd() * cum[n - 1]; let lo = 0, hi = n - 1; while (lo < hi) { const md = (lo + hi) >> 1; if (cum[md] < u) lo = md + 1; else hi = md; } return lo; });
    const o = { maxDepth: 2, minSplit: 4, minLeaf: 1, mtry: Infinity, nodes: 0 };
    const tree = buildTree(X, y, K, ids, o, 0, new Array(X[0].length).fill(0));
    const wrong = X.map((x, i) => walk(tree, x).v !== y[i]);
    const err = w.reduce((s, v, i) => s + (wrong[i] ? v : 0), 0);
    if (err >= 1 - 1 / K) continue;
    const alpha = Math.log((1 - err + 1e-10) / (err + 1e-10)) + Math.log(K - 1);
    learners.push({ tree, alpha }); nodes += o.nodes;
    if (err < 1e-10) break;
    w = w.map((v, i) => wrong[i] ? v * Math.exp(alpha) : v);
    const s = w.reduce((a, v) => a + v, 0); w = w.map(v => v / s);
  }
  const votes = x => { const s = new Array(K).fill(0); for (const l of learners) s[walk(l.tree, x).v] += l.alpha; return s; };
  return { predict: x => argmax(votes(x)), bytes: nodes * 12 + learners.length * 4, explain: x => { const s = votes(x), t = s.reduce((a, v) => a + v, 0) || 1; return { kind: 'boost', v: s.map(v => v / t), n: learners.length }; } };
}

function neuralNet(X, y, K) {
  const d = X[0].length, H = 16, O = K || 1;
  const W1 = Array.from({ length: H }, () => Array.from({ length: d + 1 }, () => gauss() / Math.sqrt(d + 1)));
  const W2 = Array.from({ length: O }, () => Array.from({ length: H + 1 }, () => gauss() / Math.sqrt(H + 1)));
  const fwd = x => {
    const h = W1.map(w => { let s = w[d]; for (let j = 0; j < d; j++) s += w[j] * x[j]; return Math.tanh(s); });
    const o = W2.map(w => { let s = w[H]; for (let j = 0; j < H; j++) s += w[j] * h[j]; return s; });
    return { h, o };
  };
  const idx = X.map((_, i) => i), epochs = Math.max(30, Math.min(300, Math.ceil(120000 / X.length)));
  for (let ep = 0; ep < epochs; ep++) {
    shuffle(idx); const lr = 0.03 / (1 + ep * 3 / epochs);
    for (const i of idx) {
      const x = X[i], { h, o } = fwd(x);
      const g = K ? softmax(o).map((p, k) => p - (y[i] === k ? 1 : 0)) : [Math.max(-3, Math.min(3, o[0] - y[i]))];
      const gh = h.map((v, a) => (1 - v * v) * g.reduce((s, gk, k) => s + gk * W2[k][a], 0));
      for (let k = 0; k < O; k++) { for (let a = 0; a < H; a++) W2[k][a] -= lr * g[k] * h[a]; W2[k][H] -= lr * g[k]; }
      for (let a = 0; a < H; a++) { for (let j = 0; j < d; j++) W1[a][j] -= lr * gh[a] * x[j]; W1[a][d] -= lr * gh[a]; }
    }
  }
  return { predict: x => K ? argmax(fwd(x).o) : fwd(x).o[0], bytes: (H * (d + 1) + O * (H + 1)) * 4, explain: x => K ? { kind: 'prob', v: softmax(fwd(x).o) } : { kind: 'net' } };
}

const MODELS = {
  classification: [['Logistic regression', linearClassifier('logistic')], ['k-Nearest neighbours', knn], ['Naive Bayes', naiveBayes], ['Linear SVM', linearClassifier('svm')], ['Decision tree', decisionTree], ['Random forest', randomForest], ['AdaBoost', adaBoost], ['Neural network', neuralNet]],
  regression: [['Linear regression', linearRegression], ['k-Nearest neighbours', knn], ['Decision tree', decisionTree], ['Random forest', randomForest], ['Neural network', neuralNet]]
};

/* ---------- training, scoring, faults ---------- */
function fitModel(P, fit, rawX, y) {
  const X = transform(P.enc, rawX), K = P.classes ? P.classes.length : 0;
  const yy = K ? y : y.map(v => (v - P.ys.mean) / P.ys.std);
  const m = fit(X, yy, K);
  const explain = row => {
    const r = m.explain(transform(P.enc, [row])[0]);
    const slots = P.enc.flatMap((e, k) => e.num ? [{ e, k }] : e.cats.map(cat => ({ e, k, cat })));
    if (r.kind === 'path') r.steps = r.steps.map(s => {
      const { e, cat } = slots[s.j];
      if (e.num) return { name: e.name, value: Number.isNaN(row[s.k]) ? e.med : row[slots[s.j].k], op: s.left ? 'at most' : 'above', limit: s.t * e.std + e.mean };
      return { name: e.name, value: row[slots[s.j].k], op: s.left ? 'is not' : 'is', limit: cat };
    });
    if (!K && (r.kind === 'values' || r.kind === 'trees')) r.v = r.v.map(v => v * P.ys.std + P.ys.mean);
    return r;
  };
  return { explain, bytes: m.bytes, imp: m.imp, predictRaw: rows => transform(P.enc, rows).map(x => { const o = m.predict(x); return K ? o : o * P.ys.std + P.ys.mean; }) };
}

function metrics(P, y, p) {
  if (P.classes) {
    const K = P.classes.length, cm = Array.from({ length: K }, () => new Array(K).fill(0));
    y.forEach((v, i) => cm[v][p[i]]++);
    const present = [...Array(K).keys()].filter(k => cm[k].some(v => v) || cm.some(r => r[k]));
    const f1 = mean(present.map(k => { const tp = cm[k][k], fn = cm[k].reduce((s, v) => s + v, 0) - tp, fp = cm.reduce((s, r) => s + r[k], 0) - tp; return tp ? 2 * tp / (2 * tp + fp + fn) : 0; }));
    return { score: f1, f1, accuracy: mean(y.map((v, i) => v === p[i] ? 1 : 0)), cm };
  }
  const m = mean(y), sse = y.reduce((s, v, i) => s + (v - p[i]) ** 2, 0), sst = y.reduce((s, v) => s + (v - m) ** 2, 0);
  const r2 = sst ? 1 - sse / sst : 0;
  return { score: r2, r2, mae: mean(y.map((v, i) => Math.abs(v - p[i]))), rmse: Math.sqrt(sse / y.length) };
}

// level 0..1. noise: std dev = level x sensor spread; missing: share of values lost; frozen: key sensor stuck
function applyFault(P, rows, type, level, key) {
  const stuck = rows[0] ? rows[0][key] : 0;
  return rows.map(r => r.map((v, k) => {
    const e = P.enc[k];
    if (type === 'noise') return e.num && !Number.isNaN(v) ? v + gauss() * e.std * level : v;
    if (type === 'missing') return rnd() < level ? (e.num ? NaN : null) : v;
    if (type === 'frozen') return k === key ? stuck : v;
    return v;
  }));
}
const FAULTS = ['noise', 'missing', 'frozen'];
function stress(P, model, set, level, key) {
  const out = {};
  for (const f of FAULTS) {
    reseed(1000 + FAULTS.indexOf(f)); // same damaged data for every model
    out[f] = metrics(P, set.y, model.predictRaw(applyFault(P, set.raw, f, level, key))).score;
  }
  out.mean = mean(FAULTS.map(f => out[f]));
  return out;
}

// which input matters most: shuffle one column at a time and measure the score drop
function importance(P, model, set) {
  const base = metrics(P, set.y, model.predictRaw(set.raw)).score;
  return P.enc.map((e, k) => {
    reseed(7 + k);
    const col = shuffle(set.raw.map(r => r[k]));
    return { name: e.name, k, drop: base - metrics(P, set.y, model.predictRaw(set.raw.map((r, i) => r.map((v, j) => j === k ? col[i] : v)))).score };
  }).sort((a, b) => b.drop - a.drop);
}

function hardenedData(P, level) {
  reseed(99);
  const raw = P.train.raw.slice(), y = P.train.y.slice();
  P.train.raw.forEach((r, i) => {
    raw.push(r.map((v, k) => {
      const e = P.enc[k], u = rnd();
      if (u < level * 0.8) return e.num ? NaN : null;
      return e.num && !Number.isNaN(v) ? v + gauss() * e.std * level : v;
    })); y.push(P.train.y[i]);
  });
  return { raw, y };
}

function kmeans(data, cols, feats, cap = 3000) {
  reseed(5);
  let rows = data.rows; if (rows.length > cap) rows = shuffle(rows.slice()).slice(0, cap);
  const f = feats.filter(i => cols[i].type === 'number');
  if (f.length < 2) return null;
  const X = rows.map(r => f.map(i => ((NUM.test(r[i]) ? +r[i] : cols[i].median) - cols[i].mean) / (cols[i].std || 1)));
  const d2 = (a, b) => a.reduce((s, v, j) => s + (v - b[j]) ** 2, 0);
  const run = k => {
    let C = [X[Math.floor(rnd() * X.length)]];
    while (C.length < k) { const d = X.map(x => Math.min(...C.map(c => d2(x, c)))); let u = rnd() * d.reduce((s, v) => s + v, 0), i = 0; while ((u -= d[i]) > 0 && i < X.length - 1) i++; C.push(X[i]); }
    let lab = [];
    for (let it = 0; it < 30; it++) {
      lab = X.map(x => argmax(C.map(c => -d2(x, c))));
      C = C.map((c, a) => { const m = X.filter((_, i) => lab[i] === a); return m.length ? c.map((_, j) => mean(m.map(x => x[j]))) : c; });
    }
    const S = shuffle(X.map((_, i) => i)).slice(0, 400);
    const sil = mean(S.map(i => {
      const ds = Array.from({ length: k }, () => []);
      for (const j of S) if (j !== i) ds[lab[j]].push(Math.sqrt(d2(X[i], X[j])));
      const own = ds[lab[i]]; if (!own.length) return 0;
      const a = mean(own), b = Math.min(...ds.filter((v, c) => c !== lab[i] && v.length).map(mean));
      return Number.isFinite(b) ? (b - a) / Math.max(a, b) : 0;
    }));
    return { k, sil, lab, C };
  };
  const best = [2, 3, 4, 5, 6].map(run).sort((a, b) => b.sil - a.sil)[0];
  return { k: best.k, silhouette: best.sil, features: f.map(i => cols[i].name), groups: best.C.map((c, a) => ({ size: best.lab.filter(l => l === a).length, centre: c.map((v, j) => v * (cols[f[j]].std || 1) + cols[f[j]].mean) })) };
}

return { parseCSV, profile, taskFor, guessTarget, findLeaks, prepare, transform, MODELS, fitModel, metrics, stress, importance, hardenedData, applyFault, kmeans, reseed, rnd, gauss, MISSING, NUM };
})();
if (typeof module !== 'undefined') module.exports = EW;
