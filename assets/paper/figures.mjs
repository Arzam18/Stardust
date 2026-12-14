// Draws the paper's diagrams and chess boards as standalone SVG files.
//   node assets/paper/figures.mjs [nets-cmp.csv]
// The CSV (from `stardust compare-nets --csv`) adds the evaluator-agreement
// scatter plot and the two example boards.
import { pieceSvg } from '../../web/pieces.js';
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const INK = '#18334a', TEXT = '#191919', MUTED = '#666666', GRID = '#e3e3e3';
const EVAL = '#257de0', WORTH = '#f47230'; // the evaluator and the search-worthiness network, in every figure
const FONT = 'font-family="Helvetica, Arial, sans-serif"';

const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
function svg(w, h, body, title) {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" ${FONT} role="img" aria-label="${esc(title)}">
<title>${esc(title)}</title>
<rect width="${w}" height="${h}" fill="#ffffff"/>
<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="${INK}"/></marker></defs>
${body}
</svg>\n`;
}
// A box with a bold title and up to three lines; `tone` colors its border.
function box(x, y, w, h, title, lines = [], tone = INK, fill = 0.06) {
  let s = `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${tone}" fill-opacity="${fill}" stroke="${tone}" stroke-width="1.6"/>`;
  const n = lines.length, top = y + h / 2 - (n * 18) / 2 + 4;
  s += `<text x="${x + w / 2}" y="${n ? top : y + h / 2 + 6}" font-size="16" font-weight="700" fill="${TEXT}" text-anchor="middle">${esc(title)}</text>`;
  lines.forEach((l, i) => {
    s += `<text x="${x + w / 2}" y="${top + 21 + i * 18}" font-size="13.5" fill="${MUTED}" text-anchor="middle">${esc(l)}</text>`;
  });
  return s;
}
const arrow = (pts, dash = false, color = INK) =>
  `<path d="M${pts.map(p => p.join(' ')).join(' L')}" fill="none" stroke="${color}" stroke-width="1.8"${dash ? ' stroke-dasharray="5 4"' : ''} marker-end="url(#a)"/>`;
const label = (x, y, t, size = 13, color = MUTED, anchor = 'middle', weight = 400) =>
  `<text x="${x}" y="${y}" font-size="${size}" fill="${color}" text-anchor="${anchor}" font-weight="${weight}">${esc(t)}</text>`;
const write = (name, text) => { writeFileSync(join(HERE, name), text); console.log('wrote', name); };

// Figure: the two networks. The evaluator scores positions; the move pruner
// looks at the position after each move and says explore or prune.
{
  let b = '';
  b += box(20, 150, 160, 70, 'Position after', ['a candidate move']);
  b += box(240, 40, 260, 90, 'Evaluator (NNUE)', ['768 inputs × 8 king buckets', '→ 1,024 per side (incremental)'], EVAL);
  b += box(560, 40, 190, 90, 'Two outputs', ['score', 'expected error'], EVAL);
  b += box(240, 240, 260, 90, 'Move pruner input', ['32 (gauge) or 512 per side', 'own weights, incremental'], WORTH);
  b += box(560, 240, 190, 90, '32 → 32 → 1', ['P(worth exploring)'], WORTH);
  b += box(810, 40, 170, 90, 'Search', ['PVS, learned', 'search constants']);
  b += box(810, 240, 170, 90, 'Verdict per move', ['explore: full depth', 'prune: not searched'], WORTH, 0.12);
  b += arrow([[180, 175], [210, 175], [210, 85], [236, 85]]);
  b += arrow([[180, 195], [210, 195], [210, 285], [236, 285]]);
  b += arrow([[500, 85], [556, 85]]);
  b += arrow([[750, 85], [806, 85]]);
  b += arrow([[500, 285], [556, 285]]);
  b += arrow([[750, 285], [806, 285]]);
  b += arrow([[895, 240], [895, 134]]);
  b += arrow([[370, 130], [370, 236]], true, WORTH);
  b += label(380, 190, 'starts as a copy of the evaluator’s', 12, MUTED, 'start');
  b += label(380, 205, 'most important neurons', 12, MUTED, 'start');
  b += label(500, 372, 'The evaluator says how good a position is. The pruner says whether a deeper look could make this move the one to play.', 14, TEXT);
  write('fig-architecture.svg', svg(1000, 392, b, 'The evaluator scores positions; the move pruner looks at the position after each move and says whether it is worth exploring.'));
}

// Figure: the move pruner at one node.
{
  let b = '';
  const node = (x, y, r, tone, fill) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${tone}" stroke-width="1.8"/>`;
  const edge = (x1, y1, x2, y2, tone = INK, dash = false) => `<path d="M${x1} ${y1} L${x2} ${y2}" stroke="${tone}" stroke-width="1.6"${dash ? ' stroke-dasharray="4 4"' : ''}/>`;
  const cx = 480;
  b += label(cx, 30, 'A quiet middlegame position: the evaluator says 0.00', 16, TEXT, 'middle', 700);
  b += node(cx, 70, 13, INK, '#ffffff');
  // [static score after the move, verdict, note]
  const kids = [
    ['+0.1', 'first', 'searched first (best so far)'],
    ['−0.2', 'explore', ''],
    ['−0.9', 'prune', ''],
    ['−1.4', 'prune', ''],
    ['−3.0', 'explore', 'a sacrifice: deep search likes it'],
    ['−0.6', 'prune', ''],
    ['−2.1', 'prune', ''],
  ];
  kids.forEach(([score, v, note], i) => {
    const x = 120 + i * 120, y = 140;
    const live = v !== 'prune';
    const tone = v === 'explore' ? WORTH : v === 'first' ? INK : '#bbbbbb';
    b += edge(cx, 83, x, y - 10, live ? INK : GRID, !live);
    b += node(x, y, 10, tone, v === 'explore' ? '#fde3d6' : '#ffffff');
    b += label(x + 15, y + 5, score, 12.5, TEXT, 'start');
    if (live) {
      const len = v === 'first' ? 150 : 150;
      b += `<path d="M${x} ${y + 10} L${x - 16} ${y + 10 + len} L${x + 16} ${y + 10 + len} Z" fill="${tone}" fill-opacity="0.10" stroke="${tone}" stroke-width="1"/>`;
      b += label(x, y + 182, v === 'first' ? 'always searched' : 'explore', 13, v === 'explore' ? WORTH : INK, 'middle', 700);
    } else {
      b += label(x, y + 30, '×', 18, '#999999');
      b += label(x, y + 52, 'prune', 13, MUTED);
    }
    if (note && v === 'explore') b += label(x, y + 200, note, 12, WORTH);
  });
  b += label(cx, 372, 'Numbers: the evaluator’s score after each move, for the side moving. Triangles: subtrees searched at full depth. × = never searched.', 13, TEXT);
  b += label(cx, 392, 'The pruner does not score positions. It answers one question per move: could a deep search make this the move to play?', 13, TEXT);
  write('fig-move-pruner.svg', svg(960, 410, b, 'At one node the move pruner keeps the moves worth exploring, including a sacrifice the evaluator scores badly, and leaves the rest unsearched.'));
}

// Figure: how a move label is made.
{
  let b = '';
  b += box(30, 40, 250, 96, 'Position P', ['from a self-play game', 'searched to depth 16', '→ best score V'], INK);
  b += box(360, 40, 250, 96, 'Each legal move m', ['the position after m', 'searched to depth 15', 'null window at V − 50'], INK);
  b += box(690, 22, 240, 62, 'explore', ['m scores ≥ V − 50'], WORTH, 0.12);
  b += box(690, 96, 240, 62, 'prune', ['m scores < V − 50'], MUTED, 0.06);
  b += arrow([[280, 88], [356, 88]]);
  b += arrow([[610, 70], [686, 55]]);
  b += arrow([[610, 106], [686, 125]]);
  b += label(480, 192, 'P’s search fills the hash table, so each move’s search is cheap: about 240,000 labels an hour on one core.', 13, TEXT);
  b += label(480, 214, 'Every label is judged by a depth-16 search. No other engine’s evaluations are used.', 13, TEXT);
  write('fig-move-labels.svg', svg(960, 236, b, 'A move label: the parent is searched to depth 16, each move to depth 15 with a null window just below the best score.'));
}

// Figure: one node, revisited by iterative deepening, becomes a label.
{
  let b = '';
  const iters = [[13, 'd − 1 (or d − 2)', 'shallower'], [14, 'd', 'as searched'], [17, 'd + 3 or more', 'deeper']];
  b += label(30, 34, 'Root searched to depth 16 or more. Iterations 13, 14, … 17 each pass the same node n at ply 9:', 15, TEXT, 'start', 700);
  iters.forEach(([it, depth, role], i) => {
    const x = 40 + i * 300;
    b += box(x, 60, 250, 80, `Iteration ${it}`, [`n searched to ${depth}`, role === 'deeper' ? 'result: above α?' : 'result: above α?'], i === 2 ? INK : INK, i === 2 ? 0.12 : 0.05);
  });
  b += arrow([[290, 100], [336, 100]]);
  b += arrow([[590, 100], [636, 100]]);
  b += label(465, 172, 'Each result is exact or a bound; a bound that cannot tell “above α” is dropped.', 13);
  b += box(110, 200, 330, 84, 'safe', ['shallower agrees with deeper', '→ searching n less would not have mattered'], WORTH, 0.08);
  b += box(520, 200, 330, 84, 'worthy', ['deeper rises above α, as searched does not', '→ pruning n would have missed something'], WORTH, 0.08);
  b += label(480, 316, 'Saved with n: depth left, static score − α, evaluator error. Cost: nothing beyond the search itself.', 13, TEXT);
  write('fig-harvest.svg', svg(960, 336, b, 'Harvesting labels: iterative deepening already searches each node shallower, as asked, and deeper, so every asked node in one deep search becomes a label.'));
}

// Figure: one training round.
{
  let b = '';
  b += box(20, 40, 190, 90, 'Self-play games', ['3,000 nodes a move', 'every 8th position']);
  b += box(260, 40, 210, 90, 'Label moves', ['depth 16 per position', 'every legal move'], WORTH);
  b += box(520, 40, 190, 90, 'Train', ['≤30M labels, 40 min', 'early stopping'], WORTH);
  b += box(760, 40, 210, 90, 'Prune thresholds', ['keep 95–99% of moves', 'worth exploring'], WORTH);
  b += box(760, 190, 210, 90, 'Depth check', ['nodes and time to depth 13', 'with and without'], INK);
  b += box(520, 190, 190, 90, 'Screen', ['10+0.1 vs no model', 'best version goes on'], INK);
  b += box(260, 190, 210, 90, '60+0.6 games', ['vs last champion', 'vs no model'], INK);
  b += box(20, 190, 190, 90, 'Champion', ['best.worth', 'carried to the next round'], INK, 0.14);
  b += arrow([[210, 85], [256, 85]]);
  b += arrow([[470, 85], [516, 85]]);
  b += arrow([[710, 85], [756, 85]]);
  b += arrow([[865, 130], [865, 186]]);
  b += arrow([[760, 235], [714, 235]]);
  b += arrow([[520, 235], [474, 235]]);
  b += arrow([[260, 235], [214, 235]]);
  b += arrow([[115, 280], [115, 318], [365, 318], [365, 284]], true);
  b += label(240, 338, 'the opponent in the next round', 12);
  b += label(495, 22, 'About six hours on one 4-core Kaggle CPU session; four more sessions harvest labels for the next round.', 13, TEXT);
  write('fig-pipeline.svg', svg(990, 352, b, 'One move-pruner round: label moves, train, set thresholds, check depth, screen, then play the new model against the last champion at 60+0.6.'));
}

// Figure: what the node-level verdicts (the earlier design) did to one node's subtree.
{
  let b = '';
  const node = (x, y, r, tone, fill) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${tone}" stroke-width="1.8"/>`;
  const edge = (x1, y1, x2, y2, tone = INK, dash = false) => `<path d="M${x1} ${y1} L${x2} ${y2}" stroke="${tone}" stroke-width="1.6"${dash ? ' stroke-dasharray="4 4"' : ''}/>`;
  const panels = [
    ['Usual rules', 'late quiet moves pruned or reduced', [1, 1, 0.6, 0, 0], INK],
    ['Worthy', 'nothing pruned: the quiet defence is searched', [1, 1, 1, 1, 1], WORTH],
    ['Dead', 'every move 1–2 plies shallower', [0.7, 0.7, 0.45, 0, 0], MUTED],
  ];
  panels.forEach(([title, sub, depth, tone], p) => {
    const cx = 160 + p * 320;
    b += label(cx, 30, title, 16, TEXT, 'middle', 700);
    b += label(cx, 50, sub, 12.5);
    b += node(cx, 80, 11, tone, p === 1 ? '#fde3d6' : '#ffffff');
    depth.forEach((d, i) => {
      const x = cx - 120 + i * 60;
      if (d === 0) {
        b += edge(cx, 91, x, 130, GRID, true) + node(x, 138, 8, '#bbbbbb', '#ffffff');
        b += label(x, 162, '×', 15, '#999999');
        return;
      }
      b += edge(cx, 91, x, 130) + node(x, 138, 8, INK, '#ffffff');
      const len = 30 + d * 90;
      b += `<path d="M${x} 146 L${x - 14} ${146 + len} L${x + 14} ${146 + len} Z" fill="${INK}" fill-opacity="0.08" stroke="${INK}" stroke-width="1"/>`;
    });
    if (p === 1) b += label(cx + 120, 290, 'the quiet 5th move', 12, WORTH);
  });
  b += label(480, 330, 'Triangles: the subtree each move gets (taller = searched deeper). × = pruned without a search.', 13, TEXT);
  write('fig-verdicts.svg', svg(960, 348, b, 'At a node the model calls worthy nothing is pruned; at a dead node every move is searched shallower; elsewhere the usual rules apply.'));
}

// Chart: nodes to depth 13 against agreement with a depth-16 search, for every
// way of cutting tried (assets/paper/depth-checks.csv, from `stardust depth-check`).
{
  const rows = readFileSync(join(HERE, 'depth-checks.csv'), 'utf8').trim().split('\n').slice(1).map(l => {
    const [key, group, what, nodes, agree] = l.split(',');
    return { key, group, what, nodes: +nodes, agree: +agree };
  });
  const W = 1000, H = 560, L = 70, T = 30, PW = 520, PH = 450;
  const x0 = 0.5, x1 = 1.05, y0 = 40, y1 = 90;
  const px = v => L + ((v - x0) / (x1 - x0)) * PW, py = v => T + PH - ((v - y0) / (y1 - y0)) * PH;
  const tone = { baseline: INK, control: '#8c8c8c', node: WORTH, move: EVAL };
  let b = '';
  for (let v = 0.6; v <= 1.0001; v += 0.1) b += `<path d="M${px(v)} ${T} V${T + PH}" stroke="${GRID}"/>` + label(px(v), T + PH + 20, v.toFixed(1), 12);
  for (let v = 40; v <= 90; v += 10) b += `<path d="M${L} ${py(v)} H${L + PW}" stroke="${GRID}"/>` + label(L - 8, py(v) + 4, v, 12, MUTED, 'end');
  const a = rows.find(r => r.key === 'A'), c = rows.find(r => r.key === 'B');
  b += `<path d="M${px(c.nodes)} ${py(c.agree)} L${px(a.nodes)} ${py(a.agree)}" stroke="${INK}" stroke-width="1.4" stroke-dasharray="5 4"/>`;
  b += label(px(0.80), py(83.6) - 10, 'plain search, depth 12 → 13', 12, INK);
  for (const r of rows) {
    b += `<circle cx="${px(r.nodes)}" cy="${py(r.agree)}" r="9" fill="${tone[r.group]}" stroke="#ffffff" stroke-width="2"/>`;
    b += `<text x="${px(r.nodes)}" y="${py(r.agree) + 4}" font-size="${r.key.length > 1 ? 8.5 : 10.5}" font-weight="700" fill="#ffffff" text-anchor="middle">${esc(r.key)}</text>`;
  }
  b += label(L + PW / 2, T + PH + 46, 'Nodes to reach depth 13, relative to no model', 14, TEXT);
  b += `<text transform="translate(22 ${T + PH / 2}) rotate(-90)" font-size="14" fill="${TEXT}" text-anchor="middle">Same move as depth 16, of 100</text>`;
  // Key, grouped.
  let y = T + 6;
  const names = { baseline: 'Plain search', control: 'Random controls', node: 'Node-level verdicts (earlier design)', move: 'Move pruner' };
  for (const g of ['baseline', 'control', 'node', 'move']) {
    const rs = rows.filter(r => r.group === g);
    if (!rs.length) continue;
    b += label(L + PW + 30, y + 12, names[g], 13, TEXT, 'start', 700);
    y += 22;
    for (const r of rs) {
      b += `<circle cx="${L + PW + 40}" cy="${y + 7}" r="8" fill="${tone[g]}"/>` + `<text x="${L + PW + 40}" y="${y + 11}" font-size="${r.key.length > 1 ? 8 : 10}" font-weight="700" fill="#fff" text-anchor="middle">${esc(r.key)}</text>`;
      b += label(L + PW + 56, y + 12, r.what, 12.5, MUTED, 'start');
      y += 21;
    }
    y += 8;
  }
  write('fig-tradeoff.svg', svg(W, H, b, 'Nodes to depth 13 against agreement with a depth-16 search: no node-level design and no move-pruner version so far sits above the line of plain search.'));
}

// Chess boards and the evaluator scatter plot, from compare-nets output.
const csvPath = process.argv[2];
if (csvPath && existsSync(csvPath)) {
  const rows = readFileSync(csvPath, 'utf8').trim().split('\n').map(l => {
    const [a, b, ...fen] = l.split(',');
    return { a: +a, b: +b, fen: fen.join(',') };
  });
  // Scatter: one series, thin dots, the line of agreement, recessive grid.
  const W = 640, H = 600, L = 80, T = 30, S = 480, lim = 1000;
  const px = v => L + ((Math.max(-lim, Math.min(lim, v)) + lim) / (2 * lim)) * S;
  const py = v => T + S - ((Math.max(-lim, Math.min(lim, v)) + lim) / (2 * lim)) * S;
  let b = '';
  for (let v = -lim; v <= lim; v += 250) {
    b += `<path d="M${px(v)} ${T} V${T + S} M${L} ${py(v)} H${L + S}" stroke="${GRID}" stroke-width="1"/>`;
    b += label(px(v), T + S + 20, v, 12) + label(L - 8, py(v) + 4, v, 12, MUTED, 'end');
  }
  b += `<path d="M${px(-lim)} ${py(-lim)} L${px(lim)} ${py(lim)}" stroke="${MUTED}" stroke-width="1.2" stroke-dasharray="5 4"/>`;
  const step = Math.max(1, Math.ceil(rows.length / 4000)); // keep the file small
  const shown = rows.filter((_, i) => i % step === 0);
  for (const r of shown) b += `<circle cx="${px(r.a).toFixed(1)}" cy="${py(r.b).toFixed(1)}" r="1.6" fill="${EVAL}" fill-opacity="0.35"/>`;
  b += label(L + S / 2, T + S + 46, '512-neuron evaluator, centipawns (side to move)', 14, TEXT);
  b += `<text transform="translate(24 ${T + S / 2}) rotate(-90)" font-size="14" fill="${TEXT}" text-anchor="middle">1,024-neuron evaluator, centipawns</text>`;
  b += label(px(lim) - 6, py(lim) + 18, 'equal scores', 12, MUTED, 'end');
  b += label(L + S / 2, H - 16, `${shown.length.toLocaleString('en')} of ${rows.length.toLocaleString('en')} self-play positions; scores beyond ±1,000 drawn at the edge`, 12.5);
  write('fig-evaluators.svg', svg(W, H, b, 'Static scores of the same positions from the 512- and 1,024-neuron evaluators lie close to the line of equal scores.'));

  // Two boards: the median disagreement and the largest one.
  const by = [...rows].map(r => ({ ...r, d: Math.abs(r.a - r.b) })).sort((x, y) => x.d - y.d);
  const near = by.filter(r => Math.abs(r.a) <= 600 && Math.abs(r.b) <= 600);
  const picks = [['typical', near[Math.floor(near.length / 2)]], ['largest', near[near.length - 1]]];
  for (const [name, r] of picks) {
    write(`board-${name}.svg`, board(r.fen, `512: ${r.a > 0 ? '+' : ''}${r.a} cp   ·   1,024: ${r.b > 0 ? '+' : ''}${r.b} cp`));
    console.log(name, r.fen, r.a, r.b);
  }
}

function board(fen, caption) {
  const [place, stm] = fen.split(' ');
  const Q = 56, O = 28;
  let b = '';
  place.split('/').forEach((row, r) => {
    let f = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) { f += +ch; continue; }
      const code = (ch === ch.toUpperCase() ? 'w' : 'b') + ch.toLowerCase();
      const inner = pieceSvg(code).replace(/^<svg[^>]*>/, '').replace(/<\/svg>$/, '');
      b += `<svg x="${O + f * Q}" y="${O + r * Q}" width="${Q}" height="${Q}" viewBox="0 0 45 45" class="art ${code[0] === 'w' ? 'white' : 'black'}">${inner}</svg>`;
      f++;
    }
  });
  let sq = '';
  for (let r = 0; r < 8; r++) for (let f = 0; f < 8; f++)
    sq += `<rect x="${O + f * Q}" y="${O + r * Q}" width="${Q}" height="${Q}" fill="${(r + f) % 2 ? '#b58863' : '#f0d9b5'}"/>`;
  let coords = '';
  for (let i = 0; i < 8; i++) {
    coords += label(O + i * Q + Q / 2, O + 8 * Q + 18, 'abcdefgh'[i], 13);
    coords += label(O - 12, O + i * Q + Q / 2 + 5, 8 - i, 13);
  }
  const style = `<style>.art{stroke:#000;stroke-width:1.5;stroke-linejoin:round;stroke-linecap:round}.art.white{fill:#fff}.art.black{fill:#000}.art .n{fill:none}.art .f{fill:#000}.art.black .l{stroke:#ececec}.art.black .f{fill:#ececec;stroke:#ececec}.art.black g.f{fill:#000;stroke:none}.art.black .e{fill:#ececec;stroke:none}</style>`;
  const w = O * 2 + 8 * Q, h = O + 8 * Q + 58;
  const turn = stm === 'w' ? 'White to move' : 'Black to move';
  return svg(w, h, style + sq + b + coords + label(w / 2, h - 12, `${turn}   ·   ${caption}`, 14, TEXT), `Chess position ${fen}`);
}
