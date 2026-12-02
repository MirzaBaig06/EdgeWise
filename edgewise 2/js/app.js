(() => {
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const tick = () => new Promise(r => setTimeout(r, 20));
const fmt = v => !Number.isFinite(v) ? '-' : Math.abs(v) >= 1000 ? v.toFixed(0) : +v.toPrecision(4) + '';
const kb = b => b < 1024 ? b + ' B' : b < 1048576 ? (b / 1024).toFixed(1) + ' KB' : (b / 1048576).toFixed(2) + ' MB';
const BUDGETS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
const FNAME = { noise: 'Noisy sensors', missing: 'Missing readings', frozen: 'Key sensor frozen' };
let data, cols, source, S = null, run = 0, busy = false, orig = null, fixInfo = null, fixSel = { dup: true, out: false };

const status = (msg, bad) => { for (const id of ['status', 'status2']) { $(id).textContent = msg; $(id).className = bad ? 'err' : ''; } };
function show(view) { $('home').hidden = view !== 'home'; $('app').hidden = view !== 'app'; window.scrollTo({ top: 0, behavior: 'instant' }); }
function table(head, rows, classes = []) {
  return '<table><thead><tr>' + head.map(h => `<th>${esc(h)}</th>`).join('') + '</tr></thead><tbody>' +
    rows.map((r, i) => `<tr class="${classes[i] || ''}">` + r.map(c => `<td>${c && c.html !== undefined ? c.html : esc(c)}</td>`).join('') + '</tr>').join('') + '</tbody></table>';
}
const scoreText = v => S.P.classes ? (v * 100).toFixed(1) + '%' : v.toFixed(3);
const bar = v => ({ html: `<div class="row" style="flex-wrap:nowrap"><div class="bar" style="width:90px"><i style="width:${Math.max(0, Math.min(1, v)) * 100}%"></i></div>${scoreText(v)}</div>` });
const metricName = () => S.P.classes ? 'F1 score' : 'R²';

/* ---------- loading ---------- */
function load(text, name) {
  if (busy) return;
  try {
    data = EW.parseCSV(text);
    cols = EW.profile(data);
    source = name; S = null; $('doctorCard').hidden = true;
    show('app'); $('results').hidden = true;
    const t = EW.guessTarget(cols);
    showOverview();
    $('target').innerHTML = cols.filter(c => c.type !== 'date' && c.unique > 1).map(c => `<option value="${c.i}">${esc(c.name)}</option>`).join('');
    if (t === null) { showTask(null); status('Could not find a column suitable to predict. Choose one yourself, or check the file.', true); $('features').innerHTML = ''; $('decisions').innerHTML = ''; return; }
    $('target').value = t;
    chooseFeatures(t);
    orig = data; fixInfo = null; fixSel = { dup: true, out: false }; renderDoctor(false);
    train();
  } catch (e) { show('home'); status('Could not read this file: ' + e.message, true); }
}

function showOverview() {
  const missing = cols.reduce((s, c) => s + c.missing, 0);
  $('overview').innerHTML =
    `<div class="tiles">${[['Rows', data.rows.length], ['Columns', cols.length], ['Numeric', cols.filter(c => c.type === 'number').length], ['Missing cells', missing]].map(([k, v]) => `<div class="tile"><span class="mut">${k}</span><b>${v}</b></div>`).join('')}</div>
     <p class="mut">${esc(source)}</p><div class="scroll" style="max-height:280px;overflow:auto">` +
    table(['Column', 'Type', 'Missing', 'Different values', 'Range or most common'], cols.map(c => [c.name, c.type, c.missing, c.unique, c.type === 'number' ? `${fmt(c.min)} to ${fmt(c.max)}` : c.top.slice(0, 3).map(v => v[0].slice(0, 20)).join(', ')])) + '</div>';
}

function showTask(t) {
  const box = $('taskBox'); box.hidden = t === null;
  if (t === null) return;
  const c = cols[t], reg = EW.taskFor(c) === 'regression';
  box.innerHTML = `<b>Task type: ${reg ? 'Regression' : 'Classification'}</b>
    <p>Target variable: <strong>${esc(c.name)}</strong> (${reg ? 'continuous numeric values' : `${c.unique} classes`}). ${reg ? 'The models estimate a numeric value for each record.' : 'The models assign each record to one of these classes.'}</p>`;
}

function chooseFeatures(t) {
  showTask(t);
  const task = EW.taskFor(cols[t]);
  const usable = cols.filter(c => c.i !== t && !c.drop).map(c => c.i);
  const leaks = EW.findLeaks(data, cols, t, task, usable);
  $('features').innerHTML = cols.filter(c => c.i !== t).map(c => {
    const why = c.drop || (leaks.includes(c.i) ? 'may give away the answer' : '');
    return `<label class="chip"><input type="checkbox" value="${c.i}" ${why ? '' : 'checked'} ${c.drop ? 'disabled' : ''}>${esc(c.name)}${why ? ` <span class="mut">(${why})</span>` : ''}</label>`;
  }).join('');
}

/* ---------- training ---------- */
function setBusy(b) { busy = b; for (const el of [$('retrain'), $('harden'), $('target'), $('browse'), $('cluster'), $('again'), $('planRun'), ...document.querySelectorAll('[data-sample]')]) el.disabled = b; }

async function train() {
  const id = ++run, t = +$('target').value;
  const feats = [...document.querySelectorAll('#features input:checked')].map(e => +e.value);
  setBusy(true); $('results').hidden = true; $('form').innerHTML = '';
  try {
    status('Preparing data…'); await tick();
    const P = EW.prepare(data, cols, t, feats);
    S = { P, models: [] };
    const num = P.enc.filter(e => e.num).length;
    const d = [
      `Task: <b>${P.task}</b> of "${esc(P.target)}"${P.classes ? ` (${P.classes.length} classes)` : ''}.`,
      `${P.train.y.length} rows for training, ${P.val.y.length} for choosing the model, ${P.test.y.length} held back for the final check.`,
      `Missing numbers are filled with the median, ${num} numeric column(s) are standardised and ${P.enc.length - num} text column(s) are one-hot encoded.`
    ];
    const notes = [...P.notes.map(esc)];
    if (P.classes) {
      const counts = P.classes.map((_, k) => P.train.y.filter(v => v === k).length);
      if (Math.min(...counts) / P.train.y.length < 0.5 / P.classes.length) notes.push('Classes are imbalanced. Models are ranked by F1 score, not accuracy.');
    }
    if (P.n < 200) notes.push('This is a small dataset, so treat the scores as rough.');
    const leaked = EW.findLeaks(data, cols, t, P.task, feats);
    if (leaked.length) notes.push('A selected column may give away the answer: ' + leaked.map(i => esc(cols[i].name)).join(', ') + '.');
    $('decisions').innerHTML = '<ul>' + d.map(x => `<li>${x}</li>`).join('') + '</ul>' + notes.map(x => `<div class="note">${x}</div>`).join('');

    const list = EW.MODELS[P.task];
    for (let i = 0; i < list.length; i++) {
      const [name, fit] = list[i];
      status(`Training ${name} (${i + 1} of ${list.length})…`); await tick();
      if (id !== run) return;
      EW.reseed(100 + i);
      const t0 = performance.now();
      const m = EW.fitModel(P, fit, P.train.raw, P.train.y);
      const secs = (performance.now() - t0) / 1000;
      S.models.push({ name, fit, m, secs, val: EW.metrics(P, P.val.y, m.predictRaw(P.val.raw)), test: EW.metrics(P, P.test.y, m.predictRaw(P.test.raw)) });
    }
    status('Stress testing…'); await tick();
    // find the key sensor using the best clean model
    const strongest = [...S.models].sort((a, b) => b.val.score - a.val.score)[0];
    S.imp = EW.importance(P, strongest.m, P.val); S.impModel = strongest.name; S.key = S.imp[0].k;
    $('level').value = 30; faultRun();
    $('results').hidden = false; $('clusters').innerHTML = ''; $('hardened').innerHTML = ''; $('copied').textContent = ''; $('reportText').hidden = true;
    renderImportance(); recommend(); buildForm(); $('planUI').hidden = true; $('planOut').innerHTML = ''; renderDoctor(true);
    status('Done. Your results are ready below.');
  } catch (e) { status(e.message, true); }
  finally { setBusy(false); }
}

/* ---------- results ---------- */
function faultRun() {
  const level = $('level').value / 100;
  $('lLabel').textContent = $('level').value + '%';
  for (const x of S.models) x.stress = EW.stress(S.P, x.m, S.P.val, level, S.key);
}

function ranking() {
  const w = $('weight').value / 100, budget = BUDGETS[$('budget').value] * 1024;
  for (const x of S.models) {
    x.fits = x.m.bytes <= budget * 0.8 ? 'likely to fit' : x.m.bytes <= budget ? 'borderline' : 'unlikely to fit';
    x.total = (1 - w) * Math.max(0, x.val.score) + w * Math.max(0, x.stress.mean);
  }
  const order = [...S.models].sort((a, b) => (b.m.bytes <= budget) - (a.m.bytes <= budget) || b.total - a.total || a.m.bytes - b.m.bytes);
  return { order, best: order[0], budget, w };
}

function recommend() {
  clearReport();
  $('sheetMsg').textContent = '';
  const { order, best, budget, w } = ranking();
  S.best = best;
  $('wLabel').textContent = w === 0.5 ? 'balanced' : w < 0.5 ? `accuracy on clean data (${100 - w * 100}%)` : `surviving faults (${w * 100}%)`;
  $('bLabel').textContent = BUDGETS[$('budget').value] + ' KB';
  const P = S.P;
  let base;
  if (P.classes) {
    const c = P.classes.map((_, k) => P.train.y.filter(v => v === k).length), major = c.indexOf(Math.max(...c));
    base = EW.metrics(P, P.test.y, P.test.y.map(() => major)).score;
  } else base = EW.metrics(P, P.test.y, P.test.y.map(() => P.ys.mean)).score;
  const weak = best.test.score - base < (P.classes ? 0.05 : 0.1);
  const worst = Object.keys(FNAME).sort((a, b) => best.stress[a] - best.stress[b])[0];
  $('reco').innerHTML =
    `<p class="big">${esc(best.name)}</p>
     <div class="tiles">
       <div class="tile"><span class="mut">${metricName()} on held-back data</span><b>${scoreText(best.test.score)}</b></div>
       <div class="tile"><span class="mut">${P.classes ? 'Accuracy' : 'Average error (MAE)'}</span><b>${P.classes ? (best.test.accuracy * 100).toFixed(1) + '%' : fmt(best.test.mae)}</b></div>
       <div class="tile"><span class="mut">Average ${metricName()} under faults</span><b>${scoreText(best.stress.mean)}</b></div>
       <div class="tile"><span class="mut">Estimated model size</span><b>${kb(best.m.bytes)}</b></div>
     </div>
     <p class="plain"><b>In plain words:</b> ${esc(plainSummary(best))}</p>
     <p>It has the highest weighted score ${best.m.bytes <= budget ? 'among models within your memory budget' : 'overall'}. Its weakest case is <b>${FNAME[worst].toLowerCase()}</b>.</p>
     ${best.m.bytes > budget ? '<div class="note">No model fits this memory budget. Raise the budget or use fewer inputs.</div>' : ''}
     ${weak ? '<div class="note">This is barely better than guessing. The inputs may not explain the target.</div>' : ''}
     <p class="mut">Edge-readiness is estimated from stored parameters and has not been tested on hardware.</p>`;
  $('board').innerHTML = table(['Model', metricName() + ' (clean)', metricName() + ' (faults)', 'Weighted', 'Size (est.)', 'Edge-readiness (est.)', 'Training time'],
    order.map(x => [x.name, bar(x.val.score), bar(x.stress.mean), scoreText(x.total), kb(x.m.bytes), x.fits, x.secs.toFixed(2) + ' s']), order.map(x => x === best ? 'best' : ''));
  $('boardNote').textContent = (P.classes ? 'F1 score balances missed cases and false alarms across classes; 100% is perfect.' : 'R² of 1 is perfect; 0 is no better than guessing the average.') + ' The leaderboard uses the model-choosing rows; the recommendation card shows the held-back rows.';
  const n = S.models.length, over = S.models.filter(x => x.m.bytes > budget).length, next = order[1];
  const clean = Math.max(0, best.val.score), faulty = Math.max(0, best.stress.mean);
  $('choice').innerHTML = [
    `${n} models were trained on the same ${P.train.y.length} rows and compared on ${P.val.y.length} other rows.`,
    `Each got a clean-data score and an average score under sensor faults at ${$('level').value}% strength.`,
    `Weighted score = ${Math.round((1 - w) * 100)}% clean score + ${Math.round(w * 100)}% fault score. For ${esc(best.name)}: ${scoreText(clean)} and ${scoreText(faulty)} give <b>${scoreText(best.total)}</b>.`,
    over === n ? `No model fits the ${BUDGETS[$('budget').value]} KB memory budget, so size did not rule any out.` : over ? `${over} model(s) are larger than the ${BUDGETS[$('budget').value]} KB memory budget, so they are ranked below those that fit.` : `All models are within the ${BUDGETS[$('budget').value]} KB memory budget.`,
    `${esc(best.name)} ranks first. Next is ${esc(next.name)} with a weighted score of ${scoreText(next.total)}${next.m.bytes > budget && over < n ? ', but it is over the memory budget' : ''}.`,
    `It was then checked on ${P.test.y.length} rows not used for training or choosing, and scored ${scoreText(best.test.score)}.`
  ].map(x => `<li>${x}</li>`).join('');
  $('faults').innerHTML = table(['Model', 'No fault', ...Object.values(FNAME)], order.map(x => [x.name, bar(x.val.score), ...Object.keys(FNAME).map(f => bar(x.stress[f]))]), order.map(x => x === best ? 'best' : ''));
  const sel = $('predModel'), keep = sel.dataset.user === '1' ? sel.value : best.name;
  sel.innerHTML = order.map(x => `<option>${esc(x.name)}</option>`).join(''); sel.value = keep; predict();
}

function renderImportance() {
  const max = Math.max(...S.imp.map(v => v.drop), 1e-9);
  $('importance').innerHTML = table(['Input', 'Influence'], S.imp.slice(0, 10).map(v => [v.name, { html: `<div class="bar" style="width:220px"><i style="width:${Math.max(0, v.drop) / max * 100}%"></i></div>` }])) +
    `<p class="mut">Measured with ${esc(S.impModel)} by scrambling one input at a time. "Key sensor frozen" freezes <b>${esc(S.P.enc[S.key].name)}</b>.</p>`;
}

/* ---------- prediction form ---------- */
let lastAns = null;
function buildForm() {
  lastAns = null;
  $('predModel').dataset.user = '';
  $('predName').textContent = S.P.target;
  $('form').innerHTML = S.P.enc.map((e, k) => e.num
    ? `<label>${esc(e.name)}: <b id="v${k}">${fmt(e.med)}</b><input type="range" data-k="${k}" min="${e.min}" max="${e.max}" step="${e.integer ? 1 : (e.max - e.min) / 200 || 1}" value="${e.med}"></label>`
    : `<label>${esc(e.name)}<select data-k="${k}">${e.cats.map(c => `<option>${esc(c)}</option>`).join('')}</select></label>`).join('');
  predict();
}
function predict() {
  if (!S || !$('form').children.length) return;
  const x = S.models.find(m => m.name === $('predModel').value); if (!x) return;
  const row = S.P.enc.map((e, k) => {
    const el = $('form').querySelector(`[data-k="${k}"]`); if (!el) return e.num ? e.med : e.mode;
    if (e.num) { $('v' + k).textContent = fmt(+el.value); return +el.value; }
    return el.value;
  });
  const p = x.m.predictRaw([row])[0];
  $('pred').textContent = S.P.classes ? S.P.classes[p] : fmt(p);
  const P = S.P;
  const all = S.models.map(m => { const q = m.m.predictRaw([row])[0], e = m.m.explain(row); let c = null;
    if (P.classes) c = ['prob', 'forest', 'boost'].includes(e.kind) ? e.v[q] : e.kind === 'neighbours' ? e.v[q] / e.v.reduce((s, v) => s + v, 0) : null;
    return { name: m.name, q, c }; });
  const me = all.find(m => m.name === x.name);
  $('conf').textContent = P.classes ? (me.c === null ? 'This model does not give a confidence share.' : `Confidence: ${(me.c * 100).toFixed(0)}%. This is the model's own estimate, not a guarantee.`) : '';
  explainPrediction(x, row, p, all);
}

function explainPrediction(x, row, p, all) {
  const P = S.P, r = x.m.explain(row), answer = P.classes ? P.classes[p] : fmt(p);
  const shares = (title, v) => `<p>${title}</p>` + table(['Answer', 'Share'], P.classes.map((c, k) => [c, (v[k] * 100).toFixed(1) + '%']), P.classes.map((_, k) => k === p ? 'best' : ''));
  const range = v => `${fmt(Math.min(...v))} to ${fmt(Math.max(...v))}`;
  let how = '';
  if (r.kind === 'path') how = `<p>Decision path. The tree evaluated these conditions in order and reached <b>${esc(answer)}</b>:</p><ol>` +
    r.steps.map(s => `<li>${esc(s.name)} = ${esc(typeof s.value === 'number' ? fmt(s.value) : s.value)}, which ${s.op === 'is' || s.op === 'is not' ? s.op : 'is ' + s.op} ${esc(typeof s.limit === 'number' ? fmt(s.limit) : s.limit)}</li>`).join('') + '</ol>';
  else if (r.kind === 'forest') how = shares('Ensemble vote. 30 decision trees each voted, and the answer with the largest share is selected.', r.v);
  else if (r.kind === 'boost') how = shares(`Weighted vote across ${r.n} shallow trees. Trees with fewer training errors carry more weight.`, r.v);
  else if (r.kind === 'neighbours') how = `<p>Nearest-neighbour vote across the ${r.v.reduce((s, v) => s + v, 0)} most similar training rows.</p>` + table(['Answer', 'Similar rows'], P.classes.map((c, k) => [c, r.v[k]]), P.classes.map((_, k) => k === p ? 'best' : ''));
  else if (r.kind === 'values') how = `<p>Average of the ${r.v.length} most similar training rows, whose target values range from ${range(r.v)}.</p>`;
  else if (r.kind === 'trees') how = `<p>Average of 30 tree estimates, which range from ${range(r.v)}.</p>`;
  else if (r.kind === 'prob') how = shares(`${esc(x.name)} estimated a probability for each answer and the highest is selected. These are model estimates, not guarantees.`, r.v);
  else if (r.kind === 'score') how = '<p>Linear SVM decision scores. The answer with the highest score is selected.</p>' + table(['Answer', 'Score'], P.classes.map((c, k) => [c, r.v[k].toFixed(2)]), P.classes.map((_, k) => k === p ? 'best' : ''));
  else if (r.kind === 'sum') how = '<p>Linear model. The prediction is a base value plus a weighted contribution from each input, with weights fitted to the training data.</p>';
  else how = '<p>Neural network with 16 hidden units. Its internal weights do not reduce to simple rules.</p>';

  // sweep each input across its range, others held at the current values
  const N = 21, colours = ['#4338e0', '#ff7a66', '#2fb5a8', '#d9a400', '#8a8fb8', '#2fae6a', '#b44fd4', '#5b8def'];
  const vals = P.enc.map(e => e.num ? Array.from({ length: N }, (_, i) => { const v = e.min + (e.max - e.min) * i / (N - 1); return e.integer ? Math.round(v) : v; }) : e.cats);
  const rows = [], at = [];
  P.enc.forEach((_, k) => { at.push(rows.length); for (const v of vals[k]) rows.push(row.map((c, j) => j === k ? v : c)); });
  const out = x.m.predictRaw(rows);
  const items = P.enc.map((e, k) => {
    const ys = out.slice(at[k], at[k] + vals[k].length), n = ys.length, cur = e.num ? Math.max(0, Math.min(1, (row[k] - e.min) / ((e.max - e.min) || 1))) : (Math.max(0, vals[k].indexOf(row[k])) + .5) / n;
    if (P.classes) {
      const diff = ys.map((y, i) => y !== p ? i : -1).filter(i => i >= 0), ci = Math.min(n - 1, Math.floor(cur * n));
      const near = diff.length ? diff.reduce((b, i) => Math.abs(i - ci) < Math.abs(b - ci) ? i : b) : -1;
      let text = `Stays ${esc(answer)} across the whole range.`;
      if (near >= 0) text = e.num ? `Changes to ${esc(P.classes[ys[near]])} when ${esc(e.name)} is ${near < ci ? 'below' : 'above'} about ${fmt(vals[k][near])}.` : `Changes to ${esc(P.classes[ys[near]])} if ${esc(e.name)} is ${esc(vals[k][near])}.`;
      return { e, k, ys, n, cur, score: diff.length / n, tie: near >= 0 ? Math.abs(near - ci) : 99, text };
    }
    const lo = Math.min(...ys), hi = Math.max(...ys);
    return { e, k, ys, n, cur, score: hi - lo, tie: 0, text: e.num ? `${ys[n - 1] >= ys[0] ? 'Rises' : 'Falls'} as ${esc(e.name)} increases: ${fmt(ys[0])} to ${fmt(ys[n - 1])}.` : `Prediction ranges from ${fmt(lo)} to ${fmt(hi)} across categories.` };
  }).filter(f => f.score > 0).sort((a, b) => b.score - a.score || a.tie - b.tie).slice(0, 4);
  const gl = P.classes ? 0 : Math.min(...out), gh = P.classes ? 1 : Math.max(...out), W = 420;
  const strip = f => {
    const w = W / f.n; let s = `<svg viewBox="0 0 ${W} 34" role="img" aria-label="How the answer changes as ${esc(f.e.name)} varies">`;
    if (P.classes) f.ys.forEach((y, i) => { s += `<rect x="${i * w}" y="12" width="${w + .5}" height="18" fill="${colours[y % colours.length]}"><title>${esc(f.e.num ? fmt(f.e.min + (f.e.max - f.e.min) * i / (f.n - 1)) : f.e.cats[i])}: ${esc(P.classes[y])}</title></rect>`; });
    else { const X = i => (i + .5) * w, Y = v => 30 - (v - gl) / ((gh - gl) || 1) * 24; s += `<polyline fill="none" stroke="var(--acc)" stroke-width="2.5" points="${f.ys.map((y, i) => X(i) + ',' + Y(y)).join(' ')}"/>`; }
    return s + `<path d="M${f.cur * W - 6} 0 L${f.cur * W + 6} 0 L${f.cur * W} 9 Z" fill="var(--ink)"/></svg>`;
  };
  const used = new Set(items.flatMap(f => f.ys)), legend = P.classes && items.length ? '<p class="legend">' + [...used].sort().map(y => `<span><i style="background:${colours[y % colours.length]}"></i>${esc(P.classes[y])}</span>`).join('') + '</p>' : '';
  const drivers = items.length ? items.map(f => `<div class="drv"><div class="dh"><b>${esc(f.e.name)}</b><span class="v">now ${esc(f.e.num ? fmt(row[f.k]) : row[f.k])}</span></div><span>${f.text}</span>${strip(f)}</div>`).join('') + legend
    : '<p class="mut">No single input can change this answer on its own, so it is stable around these values.</p>';

  // agreement between models
  let agree;
  if (P.classes) { const other = all.filter(m => m.q !== p); agree = `<b>${all.length - other.length} of ${all.length} models</b> agree on ${esc(answer)}.` + (other.length ? ` Different answer: ${other.map(m => `${esc(m.name)} (${esc(P.classes[m.q])})`).join(', ')}.` : ''); }
  else { const q = all.map(m => m.q); agree = `Models predict between <b>${fmt(Math.min(...q))}</b> and <b>${fmt(Math.max(...q))}</b>.`; }
  const changed = P.classes && lastAns !== null && lastAns !== answer; const prev = lastAns; lastAns = answer;
  const note = changed ? ` <b>The answer changed from ${esc(prev)} to ${esc(answer)}.</b>` : '';
  const old = $('why').querySelector('.agree'); if (old && !changed) old.classList.remove('flash');
  const detail = `<p class="mut">Model: ${esc(x.name)}, fitted on ${P.train.y.length} training rows. Inputs are scaled using training-set statistics before scoring.</p>${how}<h3>Every model</h3><div class="scroll">` +
    table(['Model', 'Prediction', ...(P.classes ? ['Confidence'] : [])], all.map(m => [m.name, P.classes ? P.classes[m.q] : fmt(m.q), ...(P.classes ? [m.c === null ? '-' : (m.c * 100).toFixed(0) + '%'] : [])]), all.map(m => m.name === x.name ? 'best' : '')) + '</div>';
  const open = $('why').querySelector('details') && $('why').querySelector('details').open;
  $('why').innerHTML = `<p class="agree${changed ? ' flash' : ''}" role="status">${agree}${note}</p>
    <h3>What drives this prediction</h3><p class="mut">Each strip shows how the result changes as one input moves across its range, other inputs unchanged. The marker shows where you are now.</p>${drivers}
    <details${open ? ' open' : ''}><summary>Model details and every model's prediction</summary>${detail}</details>`;
}

/* ---------- extras ---------- */
async function harden() {
  if (busy || !S) return;
  setBusy(true);
  const x = S.best, P = S.P, level = Math.max(0.05, $('level').value / 100);
  $('hardened').innerHTML = '<p class="mut">Retraining…</p>'; await tick();
  try {
    const h = EW.hardenedData(P, level);
    EW.reseed(500);
    const m = EW.fitModel(P, x.fit, h.raw, h.y);
    const clean = EW.metrics(P, P.val.y, m.predictRaw(P.val.raw)).score;
    const st = EW.stress(P, m, P.val, level, S.key);
    const rows = [['No fault', x.val.score, clean], ...Object.keys(FNAME).map(f => [FNAME[f], x.stress[f], st[f]]), ['Average under faults', x.stress.mean, st.mean]];
    const gain = st.mean - x.stress.mean;
    $('hardened').innerHTML = `<h3>${esc(x.name)} at ${Math.round(level * 100)}% fault strength</h3>` +
      table(['Condition', 'Before', 'After', 'Change'], rows.map(([n, a, b]) => [n, bar(a), bar(b), (b - a >= 0 ? '+' : '') + (S.P.classes ? ((b - a) * 100).toFixed(1) + ' points' : (b - a).toFixed(3))])) +
      `<p>${gain > 0.005 ? 'Hardening helped under faults.' : gain < -0.005 ? 'Hardening made this model worse under faults, so keep the original.' : 'Hardening made little difference.'}</p>`;
  } finally { setBusy(false); }
}

async function cluster() {
  if (busy || !S) return;
  setBusy(true); $('clusters').innerHTML = '<p class="mut">Searching for groups…</p>'; await tick();
  try {
    const feats = S.P.enc.map(e => e.f), r = EW.kmeans(data, cols, feats);
    if (!r) { $('clusters').innerHTML = '<p>Clustering needs at least two numeric inputs.</p>'; return; }
    $('clusters').innerHTML = `<p>Best result: <b>${r.k} groups</b> (silhouette ${r.silhouette.toFixed(2)}; closer to 1 means clearer separation).${r.silhouette < 0.25 ? ' The groups are weak.' : ''}</p>` +
      table(['Group', 'Rows', ...r.features], r.groups.map((g, i) => [i + 1, g.size, ...g.centre.map(fmt)]));
  } finally { setBusy(false); }
}

function report() {
  const b = S.best, P = S.P;
  const text = [`EdgeWise summary: ${source}`, `Task: ${P.task} of "${P.target}" using ${P.enc.map(e => e.name).join(', ')}`,
    `Rows: ${P.n} (60% train, 20% model choice, 20% final check)`, `Recommended model: ${b.name}`,
    `Held-back ${metricName()}: ${scoreText(b.test.score)}`, `Average ${metricName()} under faults (${$('level').value}%): ${scoreText(b.stress.mean)}`,
    `Estimated size: ${kb(b.m.bytes)} (${b.fits}; not tested on hardware)`, '', 'All models (clean / faults / size):',
    ...S.models.map(x => `- ${x.name}: ${scoreText(x.val.score)} / ${scoreText(x.stress.mean)} / ${kb(x.m.bytes)}`)].join('\n');
  const fallback = () => { $('reportText').hidden = false; $('reportText').value = text; $('reportText').select(); $('copied').textContent = 'Copy the text from the box below.'; };
  try { navigator.clipboard.writeText(text).then(() => { $('copied').textContent = 'Copied.'; }, fallback); } catch (e) { fallback(); }
}

/* ---------- plain-language summary ---------- */
function plainSummary(b) {
  const P = S.P, cls = !!P.classes, top = S.imp[0], level = $('level').value;
  const pts = d => cls ? (Math.abs(d) * 100).toFixed(1) + ' points' : Math.abs(d).toFixed(3);
  const key = P.enc[S.key].name, st = b.stress, clean = b.val.score;
  const worst = Object.keys(FNAME).sort((x, y) => st[x] - st[y])[0];
  return `${b.name} is recommended for predicting ${P.target}. It scored ${scoreText(b.test.score)} (${metricName()}) on rows it never saw during training or model selection. ` +
    `${top.name} is the most influential input: scrambling it lowers the score by ${pts(top.drop)}, measured with ${S.impModel}. ` +
    `At ${level}% fault strength the score goes from ${scoreText(clean)} on clean data to ${scoreText(st.noise)} with noisy sensors, ${scoreText(st.missing)} with missing readings and ${scoreText(st.frozen)} when ${key} is frozen. ` +
    `The biggest drop comes from ${{ noise: 'noisy sensors', missing: 'missing readings', frozen: 'a frozen key sensor' }[worst]}. The model needs about ${kb(b.m.bytes)} (estimated, not tested on hardware).`;
}

/* ---------- data health check ---------- */
const quant = (a, q) => { const s = [...a].sort((x, y) => x - y), i = (s.length - 1) * q, lo = Math.floor(i); return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (i - lo); };
function diagnose(t) {
  const rows = data.rows, n = rows.length, task = EW.taskFor(cols[t]);
  const seen = new Set(), dup = new Set();
  rows.forEach((r, i) => { const k = r.join('\u0001'); if (seen.has(k)) dup.add(i); else seen.add(k); });
  const out = new Set(), outCols = [], stuck = [];
  for (const c of cols) {
    if (c.i === t || c.type !== 'number' || c.drop) continue;
    const v = []; let run = 1, best = 1, prev = null;
    rows.forEach(r => {
      const s = r[c.i];
      if (EW.MISSING.test(s) || !EW.NUM.test(s)) { run = 1; prev = null; return; }
      v.push(+s); run = s === prev ? run + 1 : 1; prev = s; if (run > best) best = run;
    });
    if (c.unique > 10 && best >= 20) stuck.push([c.name, best]);
    if (v.length < 30) continue;
    const q1 = quant(v, .25), q3 = quant(v, .75), iqr = q3 - q1;
    if (!(iqr > 0)) continue;
    const lo = q1 - 3 * iqr, hi = q3 + 3 * iqr; let cnt = 0;
    rows.forEach((r, i) => { if (EW.NUM.test(r[c.i])) { const x = +r[c.i]; if (x < lo || x > hi) { out.add(i); cnt++; } } });
    if (cnt) outCols.push([c.name, cnt]);
  }
  const missing = cols.filter(c => c.i !== t && c.missing / n > 0.2).map(c => [c.name, c.missing]);
  let imbalance = null;
  if (task === 'classification') {
    const cnt = {}; rows.forEach(r => { if (!EW.MISSING.test(r[t])) cnt[r[t]] = (cnt[r[t]] || 0) + 1; });
    const tot = Object.values(cnt).reduce((s, v) => s + v, 0), e = Object.entries(cnt).sort((x, y) => x[1] - y[1])[0];
    if (e && e[1] / tot < 0.1) imbalance = [e[0], e[1] / tot];
  }
  return { n, dup, out, outCols: outCols.sort((x, y) => y[1] - x[1]), stuck, missing, imbalance };
}

function renderDoctor(done) {
  const t = +$('target').value; if (!data || !Number.isFinite(t) || !cols[t]) return;
  const d = diagnose(t), card = $('doctorCard'); card.hidden = false;
  const items = [];
  const pct = k => (k / d.n * 100).toFixed(1) + '%';
  const fix = (id, text, on) => `<label><input type="checkbox" id="${id}" ${on ? 'checked' : ''}>${text}</label>`;
  items.push(d.dup.size ? `<b>${d.dup.size} duplicate ${d.dup.size === 1 ? 'row' : 'rows'} (${pct(d.dup.size)}).</b> Repeated rows can make scores look better than they are.<br>${fix('fixDup', 'Remove duplicate rows', fixSel.dup)}` : 'No duplicate rows.');
  items.push(d.out.size ? `<b>${d.out.size} ${d.out.size === 1 ? 'row' : 'rows'} (${pct(d.out.size)}) ${d.out.size === 1 ? 'has' : 'have'} a reading far outside the usual range</b> (more than 3 × the interquartile range beyond the middle half). Most affected: ${d.outCols.slice(0, 3).map(c => esc(c[0]) + ' (' + c[1] + ')').join(', ')}. These may be sensor spikes or genuine rare events.<br>${fix('fixOut', 'Remove rows with extreme readings', fixSel.out)}` : 'No extreme readings found.');
  if (d.stuck.length) items.push(`<b>Possibly stuck sensor:</b> ${d.stuck.map(c => esc(c[0]) + ' repeats the same value for ' + c[1] + ' rows in a row').join('; ')}. This assumes the file is in time order. Check the sensor if it is.`);
  if (d.missing.length) items.push(`<b>Many missing values:</b> ${d.missing.map(c => esc(c[0]) + ' (' + c[1] + ' rows)').join(', ')}. Consider unticking these inputs above.`);
  if (d.imbalance) items.push(`<b>Imbalanced classes:</b> "${esc(d.imbalance[0])}" is only ${(d.imbalance[1] * 100).toFixed(1)}% of rows. Models are ranked by F1 score for this reason.`);
  if (d.n < 200) items.push(`<b>Small dataset:</b> ${d.n} rows. Treat the scores as rough.`);
  let html = items.map(x => `<div class="issue">${x}</div>`).join('');
  if (d.dup.size || d.out.size) html += `<p class="row"><button class="primary" id="applyFix">Apply selected fixes and retrain</button></p>`;
  if (fixInfo) {
    html += `<p class="row"><button id="undoFix">Undo fixes (restore original file)</button></p>`;
    if (done && S && S.best) {
      const a = { rows: data.rows.length, model: S.best.name, score: S.best.test.score }, b = fixInfo.before;
      html += `<h3>Before and after</h3>` + table(['', 'Before fixes', 'After fixes'], [['Rows', b.rows, a.rows], ['Recommended model', b.model, a.model], [metricName() + ' on held-back rows', scoreText(b.score), scoreText(a.score)]]) +
        `<p class="mut">The held-back rows differ between the two runs, so treat small differences as noise.</p>`;
    }
  }
  $('doctor').innerHTML = html;
}
$('doctor').addEventListener('change', e => { if (e.target.id === 'fixDup') fixSel.dup = e.target.checked; if (e.target.id === 'fixOut') fixSel.out = e.target.checked; });
$('doctor').addEventListener('click', e => {
  if (busy || !S || !S.best) return;
  if (e.target.id === 'applyFix') {
    const d = diagnose(+$('target').value), drop = new Set([...(fixSel.dup ? d.dup : []), ...(fixSel.out ? d.out : [])]);
    if (!drop.size) return status('Tick at least one fix first.', true);
    const keep = data.rows.filter((_, i) => !drop.has(i));
    if (keep.length < 100) return status('Those fixes would leave fewer than 100 rows. Choose fewer fixes.', true);
    fixInfo = { before: { rows: data.rows.length, model: S.best.name, score: S.best.test.score } };
    data = { header: data.header, rows: keep, delim: data.delim }; cols = EW.profile(data); showOverview(); train();
  }
  if (e.target.id === 'undoFix') { fixInfo = null; data = orig; cols = EW.profile(data); showOverview(); train(); }
});

/* ---------- sensor budget planner ---------- */
function subsetScore(ks, set) {
  const P2 = { ...S.P, enc: ks.map(k => S.P.enc[k]) }, pick = r => ks.map(k => r[k]);
  const m = EW.fitModel(P2, S.plan.fit, S.plan.raw.map(pick), S.plan.y);
  return EW.metrics(P2, set.y, m.predictRaw(set.raw.map(pick))).score;
}
async function planAnalyse() {
  if (busy || !S || !S.best) return;
  setBusy(true);
  try {
    const P = S.P, d = P.enc.length, step = Math.max(1, Math.ceil(P.train.y.length / 1500));
    const idx = P.train.y.map((_, i) => i).filter(i => i % step === 0);
    S.plan = { fit: EW.MODELS[P.task].find(m => m[0] === 'Decision tree')[1], raw: idx.map(i => P.train.raw[i]), y: idx.map(i => P.train.y[i]), list: [] };
    const cand = S.imp.map(v => v.k).slice(0, 12), exact = cand.length <= 8, seen = new Map();
    const add = ks => { ks = [...ks].sort((a, b) => a - b); const key = ks.join(); if (!seen.has(key)) { const x = { ks, score: subsetScore(ks, P.val) }; seen.set(key, x); S.plan.list.push(x); } return seen.get(key); };
    S.plan.exact = exact; S.plan.limited = d > cand.length;
    if (exact) {
      const total = 2 ** cand.length - 1;
      for (let m = 1; m <= total; m++) { add(cand.filter((_, j) => (m >> j) & 1)); if (m % 8 === 0) { status(`Testing sensor combinations (${m} of ${total})…`); await tick(); } }
    } else {
      let cur = [];
      while (cur.length < cand.length) {
        let best = null; status(`Testing sensor combinations (${cur.length + 1} of ${cand.length} sensors)…`); await tick();
        for (const k of cand) if (!cur.includes(k)) { const x = add([...cur, k]); if (!best || x.score > best.score) best = x; }
        cur = best.ks;
      }
    }
    add(P.enc.map((_, k) => k));
    const mx = Math.max(...S.imp.map(v => v.drop), 1e-9), tot = S.imp.reduce((s, v) => s + Math.max(0, v.drop), 0) || 1, byK = new Map(S.imp.map(v => [v.k, v]));
    $('planCosts').innerHTML = '<div class="srow shead"><span>Sensor</span><span>Value to the prediction</span><span>Cost</span></div>' + P.enc.map((e, k) => { const v = byK.get(k) || { drop: 0 };
      return `<div class="srow"><span>${esc(e.name)}</span><span class="row" style="flex-wrap:nowrap;gap:8px"><span class="bar" style="flex:1"><i style="width:${Math.max(0, v.drop) / mx * 100}%"></i></span><span class="mut" style="min-width:3em;text-align:right">${Math.round(Math.max(0, v.drop) / tot * 100)}%</span></span><input type="number" min="0" step="any" value="1" id="pc${k}" aria-label="Cost of ${esc(e.name)}"></div>`; }).join('');
    const full = S.plan.list.find(x => x.ks.length === d).score; S.plan.full = full;
    $('planTarget').value = 2;
    $('planChart').hidden = true; $('planGraph').textContent = 'Generate graph';
    $('planUI').hidden = false; renderPlan(); status('Sensor combinations analysed.');
  } catch (e) { status(e.message, true); } finally { setBusy(false); }
}
function renderPlan() {
  const pl = S.plan, P = S.P, d = P.enc.length, allowed = +$('planTarget').value / 100, full = pl.full, target = full - allowed;
  const cost = ks => ks.reduce((s, k) => s + (+$('pc' + k).value || 0), 0), names = ks => ks.map(k => esc(P.enc[k].name)).join(', ');
  const loss = v => P.classes ? ((full - v) * 100).toFixed(1) + ' points' : (full - v).toFixed(3) + ' R²';
  const change = v => { const c = full - v; return Math.abs(c) < 0.0005 ? 'None' : (c > 0 ? '-' : '+') + (P.classes ? (Math.abs(c) * 100).toFixed(1) + ' points' : Math.abs(c).toFixed(3)); };
  $('planTL').textContent = allowed === 0 ? 'none' : P.classes ? (allowed * 100).toFixed(1) + ' percentage points' : allowed.toFixed(2) + ' R²';
  const all = pl.list.find(x => x.ks.length === d), allCost = cost(all.ks);
  const ok = pl.list.filter(x => x.score >= target - 1e-9).sort((a, b) => cost(a.ks) - cost(b.ks) || b.score - a.score || a.ks.length - b.ks.length), pick = ok[0];
  const keep = pick.ks, drop = P.enc.map((_, k) => k).filter(k => !keep.includes(k)), c = cost(keep), saved = allCost - c;
  const test = subsetScore(keep, P.test);
  let head;
  if (!drop.length) head = `<b>Keep all ${d} sensors.</b> At this tolerance no sensor can be removed without ${allowed === 0 ? 'losing any' : 'losing more than ' + $('planTL').textContent} of ${metricName()}. Allow a larger drop to see what could be saved.`;
  else head = `<b>Keep ${keep.length} of ${d} sensors.</b> ${allCost > 0 && saved > 0 ? `This reduces sensor cost by ${Math.round(saved / allCost * 100)}% (${+allCost.toFixed(2)} to ${+c.toFixed(2)}) ` : 'This removes ' + drop.length + ' sensor' + (drop.length > 1 ? 's' : '') + ' '}and ${metricName()} moves from ${scoreText(full)} to ${scoreText(pick.score)}${full - pick.score > 0.0005 ? ` (${loss(pick.score)} lower)` : ''}.`;
  const chips = (ks, cls) => ks.length ? ks.map(k => `<span class="chip ${cls}">${esc(P.enc[k].name)}</span>`).join(' ') : '<span class="mut">None</span>';
  const rows = [];
  for (let k = 1; k <= d; k++) { const g = pl.list.filter(x => x.ks.length === k).sort((a, b) => b.score - a.score)[0]; if (g) rows.push(g); }
  $('planOut').innerHTML = `<div class="plain">${head}</div>
    <div class="cols" style="margin-top:12px"><div><h3>Keep</h3><p class="row">${chips(keep, 'keep')}</p></div><div><h3>Leave out</h3><p class="row">${chips(drop, 'drop')}</p></div></div>
    <p class="mut">Check on the held-back rows, which were not used to choose this set: ${metricName()} ${scoreText(test)}.</p>
    <h3>Cost against accuracy</h3><p class="mut">The best set of each size. The highlighted row is the recommendation.</p><div class="scroll">` +
    table(['Sensors', 'Which ones', 'Cost', metricName(), 'Change from all sensors'], rows.map(g => [g.ks.length, { html: names(g.ks) }, +cost(g.ks).toFixed(2), bar(g.score), change(g.score)]), rows.map(g => g.ks.join() === keep.join() ? 'best' : '')) + '</div>' +
    `<p class="mut">Scores come from a decision tree used as a fast stand-in for the recommended model, so other models will score differently. ${pl.limited ? 'With many inputs, only the 12 most influential were searched step by step, so a better combination may exist. ' : pl.exact ? 'Every combination was tested. ' : 'Combinations were built up one sensor at a time, so a better one may exist. '}Costs use your own units.</p>`;
  drawPlanChart();
}
function drawPlanChart() {
  const pl = S.plan, P = S.P, d = P.enc.length, box = $('planChart');
  if (!pl || box.hidden) return;
  const cost = ks => ks.reduce((s, k) => s + (+$('pc' + k).value || 0), 0), target = pl.full - $('planTarget').value / 100;
  const pts = pl.list.map(x => ({ x: cost(x.ks), y: x.score, n: x.ks.length, ks: x.ks })).sort((a, b) => a.x - b.x || b.y - a.y);
  const front = []; let best = -Infinity; for (const p of pts) if (p.y > best + 1e-9) { front.push(p); best = p.y; }
  const ok = pts.filter(p => p.y >= target - 1e-9).sort((a, b) => a.x - b.x || b.y - a.y || a.n - b.n)[0];
  const W = 640, H = 330, L = 56, R = 18, T = 16, B = 46, xs0 = Math.max(1e-9, ...pts.map(p => p.x)), mag = 10 ** Math.floor(Math.log10(xs0 / 4)), stp = [1, 2, 2.5, 5, 10].map(m => m * mag).find(v => v >= xs0 / 4), xs = stp * Math.ceil(xs0 / stp - 1e-9), lo = Math.min(...pts.map(p => p.y), target), hi = Math.max(...pts.map(p => p.y));
  const y0 = Math.max(0, Math.floor((lo - 0.03) * 20) / 20), y1 = Math.min(1, Math.ceil((hi + 0.02) * 20) / 20) || 1;
  const X = v => L + v / xs * (W - L - R), Y = v => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B), fy = v => P.classes ? Math.round(v * 100) + '%' : v.toFixed(2), fx = v => String(+v.toFixed(2));
  const nm = p => p.ks.map(k => P.enc[k].name).join(', ');
  let s = `<svg class="pchart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Chart of ${metricName()} against total sensor cost. The table above gives the same numbers.">`;
  for (let i = 0; i <= 4; i++) { const v = y0 + (y1 - y0) * i / 4; s += `<line class="ax" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${fy(v)}</text>`; }
  for (let v = 0; v <= xs + 1e-9; v += stp) s += `<text x="${X(v)}" y="${H - B + 18}" text-anchor="middle">${fx(v)}</text>`;
  s += `<text x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle">Total sensor cost (your units)</text><text transform="translate(14 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${metricName()}</text>`;
  s += `<line class="th" x1="${L}" x2="${W - R}" y1="${Y(target)}" y2="${Y(target)}"/><text class="thl" x="${W - R - 4}" y="${Y(target) + 16}" text-anchor="end">Lowest score you accept (${scoreText(target)})</text>`;
  for (const p of pts) s += `<circle class="dot" cx="${X(p.x)}" cy="${Y(p.y)}" r="3.5"><title>${p.n} sensor${p.n > 1 ? 's' : ''}: ${esc(nm(p))}. Cost ${fx(p.x)}, ${metricName()} ${scoreText(p.y)}</title></circle>`;
  s += `<polyline class="fr" points="${front.map(p => X(p.x) + ',' + Y(p.y)).join(' ')}"/>`;
  for (const p of front) { const r = ok && p === ok; s += `<circle class="${r ? 'rec' : 'pt'}" cx="${X(p.x)}" cy="${Y(p.y)}" r="${r ? 8 : 5.5}"><title>${p.n} sensor${p.n > 1 ? 's' : ''}: ${esc(nm(p))}. Cost ${fx(p.x)}, ${metricName()} ${scoreText(p.y)}</title></circle><text class="lb" x="${X(p.x)}" y="${Y(p.y) - 13}" text-anchor="middle">${p.n}</text>`; }
  s += '</svg>';
  box.innerHTML = '<h3>Accuracy for different sensor costs</h3><p class="mut">Each grey dot is one combination of sensors. The line joins the best score available at each cost, and its labels give the number of sensors. The large ring is the recommendation. Change the costs above and the graph redraws.</p>' + s +
    '<p class="legend"><span><i style="background:var(--line)"></i>Every combination tested</span><span><i style="background:var(--acc)"></i>Best score at each cost</span><span><i style="background:var(--signal);border:2px solid var(--acc)"></i>Recommended</span></p>';
}
$('planGraph').onclick = () => { const box = $('planChart'); box.hidden = !box.hidden; $('planGraph').textContent = box.hidden ? 'Generate graph' : 'Hide graph'; drawPlanChart(); };
$('planRun').onclick = planAnalyse;
$('planCosts').addEventListener('input', () => S && S.plan && renderPlan());
$('planTarget').oninput = () => S && S.plan && renderPlan();

/* ---------- visual report ---------- */
let downloads = null, reportHTML = '';
const css = document.createElement('style'); css.textContent = EWReport.CSS; document.head.appendChild(css);
function clearReport() { reportHTML = ''; $('reportBody').hidden = true; $('reportBody').innerHTML = ''; $('download').hidden = true; $('copied').textContent = ''; $('reportText').hidden = true; }
function generate() {
  if (busy || !S || !S.best) return;
  if (!$('rTitle').value.trim()) { clearReport(); $('copied').textContent = 'Enter a report name first.'; $('rTitle').focus(); return; }
  reportHTML = EWReport.build(S, { source, level: +$('level').value, size: kb, title: $('rTitle').value.trim(), author: $('rAuthor').value.trim(), summary: plainSummary(S.best) });
  $('reportBody').innerHTML = reportHTML; $('reportBody').hidden = false; $('download').hidden = false;
  $('copied').textContent = 'Report ready below. Generate it again after changing any setting.';
}
async function download() {
  const data = EWReport.file(reportHTML), filename = ($('rTitle').value.trim().replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-+|-+$/g, '').slice(0, 60) || 'edgewise-report') + '.html';
  try {
    if (downloads) await downloads.save({ filename, data });
    else if (window.claude) { $('copied').textContent = 'Downloading is not available in this view. Open the published page in a browser and try again.'; return; }
    else { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([data], { type: 'text/html' })); a.download = filename; a.click(); }
    $('copied').textContent = 'Saved. Open the file and use Print, then Save as PDF, if you need a PDF.';
  } catch (e) { $('copied').textContent = 'The report was not saved. Press Download report to try again.'; }
}
if (window.claude && window.claude.use) window.claude.use('downloads').then(d => { downloads = d; });

/* ---------- fault test spreadsheet ---------- */
function faultCSV() {
  const P = S.P, level = +$('level').value;
  // text beginning with = + - @ would be run as a formula by spreadsheet apps
  const cell = v => { let s = String(v); if (typeof v !== 'number' && /^[=+\-@\t\r]/.test(s)) s = "'" + s; return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
  const score = v => P.classes ? (v * 100).toFixed(1) + '%' : +v.toFixed(3);
  const rows = [
    ['EdgeWise sensor fault test'], ['Dataset', source], ['Column predicted', P.target], ['Fault strength', level + '%'],
    ['Recommended model', S.best.name], ['Frozen input', P.enc[S.key].name], ['Score shown', P.classes ? 'F1 score' : 'R squared'], [],
    ['Model', 'No fault', ...Object.values(FNAME), 'Average under faults', 'Change from no fault', 'Recommended'],
    ...ranking().order.map(x => [x.name, score(x.val.score), ...Object.keys(FNAME).map(f => score(x.stress[f])), score(x.stress.mean),
      P.classes ? ((x.stress.mean - x.val.score) * 100).toFixed(1) + ' points' : +(x.stress.mean - x.val.score).toFixed(3), x === S.best ? 'Yes' : '']),
    [], ['Faults are simulated. The slider does not change the frozen sensor test.']
  ];
  return '\uFEFF' + rows.map(r => r.map(cell).join(',')).join('\r\n');
}
async function saveSheet() {
  if (busy || !S || !S.best) return;
  const filename = `sensor-test-${$('level').value}pct.csv`, msg = t => { $('sheetMsg').textContent = t; };
  try {
    const data = faultCSV();
    if (downloads) await downloads.save({ filename, data });
    else if (window.claude) return msg('Downloading is not available in this view. Open the published page in a browser and try again.');
    else { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([data], { type: 'text/csv' })); a.download = filename; a.click(); }
    msg('Saved ' + filename + '. Open it in Excel, Numbers or Google Sheets.');
  } catch (e) { msg('The spreadsheet was not saved. Press Generate spreadsheet to try again.'); }
}

/* ---------- synthetic samples ---------- */
function sample(kind) {
  EW.reseed(2024);
  const r = EW.rnd, g = EW.gauss, out = [];
  if (kind === 'room') {
    out.push('temperature_c,humidity_pct,light_lux,co2_ppm,occupancy');
    for (let i = 0; i < 1500; i++) {
      const o = r() < 0.35 ? 1 : 0;
      out.push([(22 + o * 1.2 + g() * 0.9).toFixed(2), (42 + o * 3 + g() * 5).toFixed(1), Math.max(0, (o ? 390 : 120) + g() * 110).toFixed(0), Math.max(380, (o ? 850 : 520) + g() * 170).toFixed(0), o ? 'occupied' : 'empty'].join(','));
    }
  } else if (kind === 'machine') {
    out.push('machine_type,air_temp_k,speed_rpm,torque_nm,vibration_mm_s,tool_wear_min,status');
    for (let i = 0; i < 2000; i++) {
      const type = ['L', 'M', 'H'][Math.floor(r() * 3)], air = 300 + g() * 2, rpm = 1500 + g() * 180, tq = 40 + g() * 10, wear = r() * 240, vib = 2.5 + wear / 160 + g() * 0.5;
      const risk = (tq - 40) / 9 + (wear - 160) / 50 + (vib - 3.4) * 1.1 + g() * 0.5;
      out.push([type, air.toFixed(1), rpm.toFixed(0), tq.toFixed(1), vib.toFixed(2), r() < 0.02 ? '' : wear.toFixed(0), risk > 1.4 ? 'failure' : 'normal'].join(','));
    }
  } else {
    out.push('outdoor_temp_c,humidity_pct,people,hour,weekend,energy_kwh');
    for (let i = 0; i < 1500; i++) {
      const t = 28 + g() * 7, h = 40 + g() * 12, hour = Math.floor(r() * 24), wk = r() < 0.28 ? 1 : 0;
      const p = Math.max(0, Math.round((hour > 7 && hour < 19 && !wk ? 25 : 3) + g() * 5));
      const e = 12 + Math.max(0, t - 22) * 1.8 + p * 0.6 + h * 0.05 + (hour > 12 && hour < 17 ? 4 : 0) + g() * 2.5;
      out.push([t.toFixed(1), h.toFixed(1), p, hour, wk ? 'yes' : 'no', e.toFixed(2)].join(','));
    }
  }
  return out.join('\n');
}

/* ---------- events ---------- */
async function readFile(f) {
  if (!f || busy) return;
  if (f.size > 20 * 1048576) return status('This file is over 20 MB. Use a smaller extract.', true);
  if (/\.(xlsx?|zip|pdf|png|jpe?g)$/i.test(f.name)) return status('Only CSV or TSV text files work. In Excel, use Save As, then CSV.', true);
  load(await f.text(), f.name);
}
$('browse').onclick = () => $('file').click();
$('file').onchange = e => { readFile(e.target.files[0]); e.target.value = ''; };
const drop = $('drop');
$('again').onclick = () => { status(''); show('home'); };
document.querySelectorAll('[data-go]').forEach(b => b.onclick = () => { const el = $(b.dataset.go); if (el.offsetParent) el.scrollIntoView(); });
for (const ev of ['dragover', 'dragleave', 'drop']) drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.toggle('over', ev === 'dragover'); if (ev === 'drop') readFile(e.dataTransfer.files[0]); });
document.querySelectorAll('[data-sample]').forEach(b => b.onclick = () => load(sample(b.dataset.sample), 'Synthetic sample: ' + b.textContent));
$('target').onchange = () => { chooseFeatures(+$('target').value); train(); };
$('retrain').onclick = train;
$('weight').oninput = recommend;
$('budget').oninput = recommend;
$('level').oninput = () => { $('lLabel').textContent = $('level').value + '%'; };
$('level').onchange = () => { faultRun(); $('hardened').innerHTML = ''; recommend(); };
$('form').addEventListener('input', predict);
$('resetForm').onclick = () => { if (!S) return; S.P.enc.forEach((e, k) => { const el = $('form').querySelector(`[data-k="${k}"]`); if (el) el.value = e.num ? e.med : e.mode; }); predict(); };
$('predModel').onchange = () => { $('predModel').dataset.user = '1'; predict(); };
$('harden').onclick = harden;
$('cluster').onclick = cluster;
$('copy').onclick = report;
$('gen').onclick = generate;
$('sheet').onclick = saveSheet;
$('toUpload').onclick = () => { window.scrollTo({ top: 0 }); $('browse').focus({ preventScroll: true }); };
$('download').onclick = download;
$('rTitle').oninput = $('rAuthor').oninput = clearReport;
})();
