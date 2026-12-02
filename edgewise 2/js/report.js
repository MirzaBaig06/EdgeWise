/* Visual report: inline SVG charts so the downloaded file is self-contained */
const EWReport = (() => {
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = v => !Number.isFinite(v) ? '-' : Math.abs(v) >= 1000 ? v.toFixed(0) : +v.toPrecision(3) + '';
const cut = (s, n = 24) => String(s).length > n ? String(s).slice(0, n - 1) + '…' : String(s);
const BLUE = '#2a78d6', ORANGE = '#eb6834', AQUA = '#1baf7a', INK = '#161a3d', MUT = '#575d82', GRID = '#dde0f0';
const T = (x, y, s, o = {}) => `<text x="${x}" y="${y}" font-size="${o.size || 12}" fill="${o.fill || INK}" text-anchor="${o.a || 'start'}"${o.b ? ' font-weight="700"' : ''}>${esc(s)}</text>`;
const svg = (w, h, label, body) => `<div class="rscroll"><svg viewBox="0 0 ${w} ${h}" style="width:100%;max-width:${w}px;min-width:${Math.min(w, 460)}px;font-family:system-ui,sans-serif" role="img" aria-label="${esc(label)}">${body}</svg></div>`;
const legend = items => `<p class="legend">${items.map(([n, c]) => `<span><i style="background:${c}"></i>${esc(n)}</span>`).join('')}</p>`;
const table = (head, rows) => `<div class="rscroll"><table><tr>${head.map(h => `<th>${esc(h)}</th>`).join('')}</tr>${rows.map(r => `<tr>${r.map(c => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</table></div>`;

// horizontal bars; rows: [label, [values]]
function hbars(label, rows, colors, names, show, max) {
  const bh = 12, gap = 2, group = names.length * (bh + gap) + 12, left = 170, W = 640, span = W - left - 70;
  const body = rows.map(([name, vals], i) => {
    const y = 6 + i * group;
    return T(left - 8, y + group / 2 - 3, cut(name), { a: 'end' }) + vals.map((v, k) => {
      const w = Math.max(0, Math.min(1, v / max)) * span, yy = y + k * (bh + gap);
      return `<rect x="${left}" y="${yy}" width="${w}" height="${bh}" rx="3" fill="${colors[k]}"><title>${esc(name)}, ${esc(names[k])}: ${esc(show(v))}</title></rect>` + T(left + w + 6, yy + 10, show(v), { size: 11, fill: MUT });
    }).join('');
  }).join('');
  return svg(W, rows.length * group + 8, label, `<line x1="${left}" y1="0" x2="${left}" y2="${rows.length * group + 4}" stroke="${GRID}"/>` + body);
}

function columns(label, names, values, xTitle) {
  const W = 640, H = 250, max = Math.max(...values, 1), step = 580 / values.length;
  return svg(W, H, label, `<line x1="40" y1="200" x2="620" y2="200" stroke="${GRID}"/>` + values.map((v, i) => {
    const h = v / max * 165, x = 40 + i * step + 2;
    return `<rect x="${x}" y="${200 - h}" width="${Math.min(step - 4, 90)}" height="${h}" rx="3" fill="${BLUE}"><title>${esc(names[i])}: ${v} rows</title></rect>` +
      T(x + Math.min(step - 4, 90) / 2, 194 - h, v, { a: 'middle', size: 11, fill: MUT }) +
      (values.length <= 8 || i % 2 === 0 ? T(x + Math.min(step - 4, 90) / 2, 216, cut(names[i], 12), { a: 'middle', size: 11 }) : '');
  }).join('') + T(330, 242, xTitle, { a: 'middle', fill: MUT }));
}

function confusion(classes, cm) {
  const n = classes.length, cell = Math.max(34, Math.min(100, 440 / n)), left = 140, top = 46, W = left + n * cell + 10, H = top + n * cell + 10;
  let body = T(left + n * cell / 2, 14, 'Predicted', { a: 'middle', fill: MUT }) + T(8, top - 8, 'Actual', { fill: MUT });
  classes.forEach((c, i) => { body += T(left + i * cell + cell / 2, top - 8, cut(c, Math.floor(cell / 8)), { a: 'middle' }) + T(left - 8, top + i * cell + cell / 2 + 4, cut(c, 18), { a: 'end' }); });
  cm.forEach((row, i) => {
    const total = row.reduce((s, v) => s + v, 0) || 1;
    row.forEach((v, j) => {
      const share = v / total, mix = (a, b) => Math.round(a + (b - a) * share);
      body += `<rect x="${left + j * cell + 1}" y="${top + i * cell + 1}" width="${cell - 2}" height="${cell - 2}" rx="4" fill="rgb(${mix(236, 18)},${mix(243, 68)},${mix(252, 140)})"><title>Actual ${esc(classes[i])}, predicted ${esc(classes[j])}: ${v}</title></rect>` +
        T(left + j * cell + cell / 2, top + i * cell + cell / 2 + (n > 8 ? 4 : 0), v, { a: 'middle', size: n > 8 ? 11 : 17, b: 1, fill: share > 0.5 ? '#fff' : INK }) +
        (n <= 8 ? T(left + j * cell + cell / 2, top + i * cell + cell / 2 + 17, (share * 100).toFixed(0) + '%', { a: 'middle', size: 11, fill: share > 0.5 ? '#fff' : MUT }) : '');
    });
  });
  return svg(W, H, 'Confusion matrix', body);
}

function lines(label, xs, series, show) {
  const W = 640, H = 270, all = series.flatMap(s => s.v), lo = Math.min(0, ...all.map(v => Math.max(v, -1))), hi = 1;
  const X = i => 55 + i * 540 / (xs.length - 1), Y = v => 220 - (Math.max(v, lo) - lo) / (hi - lo) * 200;
  let body = '';
  for (let k = 0; k <= 4; k++) { const v = lo + (hi - lo) * k / 4; body += `<line x1="55" y1="${Y(v)}" x2="595" y2="${Y(v)}" stroke="${GRID}"/>` + T(48, Y(v) + 4, show(v), { a: 'end', size: 11, fill: MUT }); }
  xs.forEach((x, i) => { body += T(X(i), 238, x + '%', { a: 'middle', size: 11 }); });
  for (const s of series) body += `<polyline fill="none" stroke="${s.color}" stroke-width="2" points="${s.v.map((v, i) => `${X(i)},${Y(v)}`).join(' ')}"/>` +
    s.v.map((v, i) => `<circle cx="${X(i)}" cy="${Y(v)}" r="4" fill="${s.color}" stroke="#fff" stroke-width="1.5"><title>${esc(s.name)} at ${xs[i]}% strength: ${esc(show(v))}</title></circle>`).join('');
  return svg(W, H, label, body + T(325, 262, 'Fault strength', { a: 'middle', fill: MUT }));
}

function scatter(actual, pred) {
  const all = [...actual, ...pred], lo = Math.min(...all), hi = Math.max(...all), sc = v => (v - lo) / ((hi - lo) || 1);
  return svg(440, 400, 'Actual against predicted values', `<path d="M50 10V350H430" fill="none" stroke="${GRID}"/><line x1="50" y1="350" x2="430" y2="10" stroke="${MUT}" stroke-dasharray="4"/>` +
    actual.slice(0, 500).map((v, i) => `<circle cx="${50 + sc(v) * 380}" cy="${350 - sc(pred[i]) * 340}" r="3" fill="${BLUE}" opacity=".6"><title>Actual ${fmt(v)}, predicted ${fmt(pred[i])}</title></circle>`).join('') +
    T(50, 366, fmt(lo), { size: 11 }) + T(430, 366, fmt(hi), { a: 'end', size: 11 }) + T(44, 350, fmt(lo), { a: 'end', size: 11 }) + T(44, 18, fmt(hi), { a: 'end', size: 11 }) +
    T(240, 390, 'Actual', { a: 'middle', fill: MUT }) + `<text transform="translate(14 180) rotate(-90)" text-anchor="middle" font-size="12" fill="${MUT}">Predicted</text>`);
}

function histogram(values, bins = 10) {
  const lo = Math.min(...values), hi = Math.max(...values), w = (hi - lo) / bins || 1, c = new Array(bins).fill(0);
  for (const v of values) c[Math.min(bins - 1, Math.floor((v - lo) / w))]++;
  return { names: c.map((_, i) => fmt(lo + i * w)), counts: c };
}

function build(S, o) {
  const P = S.P, b = S.best, cls = !!P.classes;
  const metric = cls ? 'F1 score' : 'R²', show = cls ? v => (v * 100).toFixed(1) + '%' : v => v.toFixed(2);
  const ys = [...P.train.y, ...P.val.y, ...P.test.y], pred = b.m.predictRaw(P.test.raw);
  const parts = [];
  const sec = (title, text, body) => parts.push(`<section><h3>${esc(title)}</h3><p>${esc(text)}</p>${body}</section>`);

  const tiles = [['Recommended model', b.name], [metric + ' (final check)', show(b.test.score)], cls ? ['Accuracy', show(b.test.accuracy)] : ['Average error (MAE)', fmt(b.test.mae)], [metric + ' under faults', show(b.stress.mean)], ['Estimated size', o.size(b.m.bytes)]];
  sec('Summary', `Task: ${P.task} of "${P.target}" from ${P.enc.length} input column(s), using ${P.n} rows (60% training, 20% model choice, 20% final check).`,
    `<div class="rtiles">${tiles.map(([k, v]) => `<div><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join('')}</div>` + table(['Input columns'], [[P.enc.map(e => e.name).join(', ')]]));

  if (o.summary) sec('Key findings', o.summary, '');

  if (cls) sec('Class balance', 'Number of rows for each answer in the data used.', columns('Rows per class', P.classes, P.classes.map((_, k) => ys.filter(v => v === k).length), P.target));
  else { const h = histogram(ys); sec('Distribution of the target', 'How many rows fall in each range. Labels show where each range starts.', columns('Distribution of target values', h.names, h.counts, P.target)); }

  const order = [...S.models].sort((a, c) => c.val.score - a.val.score);
  sec('Model comparison', `${metric} on the model-choosing rows, with clean data and with simulated sensor faults at ${o.level}% strength.`,
    legend([['Clean data', BLUE], ['With faults', ORANGE]]) + hbars('Model comparison', order.map(x => [x.name, [x.val.score, x.stress.mean]]), [BLUE, ORANGE], ['clean', 'faults'], show, 1) +
    table(['Model', 'Clean', 'With faults', 'Size (est.)'], order.map(x => [x.name, show(x.val.score), show(x.stress.mean), o.size(x.m.bytes)])));

  if (cls) {
    const cm = b.test.cm;
    sec('Confusion matrix', `${b.name} on the final-check rows. The diagonal holds correct answers. Shading and percentages are shares of each actual class.`, confusion(P.classes, cm));
    sec('Score for each class', 'Precision: how often a predicted class is right. Recall: how many true cases were found.',
      table(['Class', 'Precision', 'Recall', 'F1 score', 'Rows'], P.classes.map((c, k) => {
        const tp = cm[k][k], act = cm[k].reduce((s, v) => s + v, 0), pr = cm.reduce((s, r) => s + r[k], 0);
        return [c, pr ? show(tp / pr) : '-', act ? show(tp / act) : '-', act + pr ? show(2 * tp / (act + pr)) : '-', act];
      })));
  } else {
    sec('Actual against predicted', `${b.name} on the final-check rows. Points on the dashed line are exact.`, scatter(P.test.y, pred));
    const h = histogram(P.test.y.map((v, i) => pred[i] - v));
    sec('Prediction errors', 'Predicted minus actual. A good model has most errors close to zero.', columns('Distribution of errors', h.names, h.counts, 'Error (start of each range)'));
  }

  const top = S.imp.slice(0, 10), max = Math.max(...top.map(v => v.drop), 1e-9);
  sec('Which inputs matter most', `Drop in ${metric} when one input is scrambled, measured with ${S.impModel}. A longer bar means more influence.`,
    hbars('Input influence', top.map(v => [v.name, [Math.max(0, v.drop)]]), [BLUE], ['drop in score'], v => cls ? (v * 100).toFixed(1) + ' pts' : v.toFixed(3), max));

  const levels = [0, 10, 20, 30, 40, 50, 60];
  const runs = levels.map(l => EW.stress(P, b.m, P.val, l / 100, S.key));
  const series = [['Noisy sensors', 'noise', BLUE], ['Missing readings', 'missing', ORANGE], ['Key sensor frozen', 'frozen', AQUA]].map(([name, k, color]) => ({ name, color, v: runs.map(r => r[k]) }));
  sec('How faults affect the recommended model', `${metric} of ${b.name} as faults get stronger. A frozen sensor (${P.enc[S.key].name}) does not depend on strength.`,
    legend(series.map(s => [s.name, s.color])) + lines('Score against fault strength', levels, series, show) + table(['Fault strength', ...series.map(s => s.name)], levels.map((l, i) => [l + '%', ...series.map(s => show(s.v[i]))])));

  sec('Limits of these results', 'Model size is estimated from stored parameters and was not tested on hardware. Sensor faults are simulated. Scores apply to this dataset only.', '');

  const meta = [o.author && 'Prepared by ' + o.author, 'Dataset: ' + o.source, 'Date: ' + new Date().toLocaleDateString()].filter(Boolean);
  return `<h2>${esc(o.title || 'EdgeWise model report')}</h2>${meta.map(m => `<p class="meta">${esc(m)}</p>`).join('')}${parts.join('')}`;
}

const CSS = `.report{background:#fff;color:${INK};font:14px/1.55 system-ui,sans-serif;border:1px solid ${GRID};border-radius:12px;padding:24px;margin-top:14px;color-scheme:light}
.report h2{font-size:24px;margin:0 0 8px}.report h3{font-size:17px;margin:0 0 4px}.report section{border-top:1px solid ${GRID};padding-top:18px;margin-top:22px;break-inside:avoid}.report p{margin:4px 0 10px}.report .meta{color:${MUT};margin:0}
.report table{border-collapse:collapse;width:100%;font-size:13px;margin-top:8px}.report th,.report td{border-bottom:1px solid ${GRID};padding:6px 8px;text-align:left}.report th{color:${MUT}}
.report .rscroll{overflow-x:auto}.report .rtiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}.report .rtiles div{background:#f1f3fb;border-radius:10px;padding:10px}.report .rtiles span{color:${MUT};display:block;font-size:12px}.report .rtiles b{font-size:19px}
.report .legend{display:flex;flex-wrap:wrap;gap:16px}.report .legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px}
@media print{.report{border:0;padding:0}.report .rscroll svg{min-width:0!important}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}`;
const file = body => `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>EdgeWise report</title><style>body{margin:0 auto;max-width:760px;padding:12px}${CSS}</style></head><body><div class="report">${body}</div></body></html>`;
return { build, file, CSS };
})();
