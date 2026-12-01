/* Synthetic Data Explorer: one page, four views (Faces, What varies, One example, Run). No library, no outside
   request: everything comes from this server's /api, /img, /thumb and /mesh. */
'use strict';
(() => {
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (v, d = 2) => v == null ? '?' : (Math.round(v * 10 ** d) / 10 ** d).toLocaleString('en-US', { maximumFractionDigits: d }).replace('-', '−');
const int = v => v == null ? '?' : Math.round(v).toLocaleString('en-US');
const plural = (n, w, ws) => `${int(n)} ${n === 1 ? w : (ws || w + 's')}`;
const NUMW = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'];
const numw = n => NUMW[n] ?? int(n);
const pad3 = n => String(n).padStart(3, '0');
const TONES = { T1_light: 'Light', T2_medium: 'Medium', T3_tan: 'Tan', T4_deep: 'Deep' };
const PLACES = { home: 'Home', office: 'Office', park_nature: 'Park or nature', studio: 'Photo studio', night: 'Night', beach_mountain: 'Beach or mountain', built: 'Built grey studio' };
const KINDS = { softbox: 'Softbox', window: 'Window', ceiling: 'Ceiling light', lamp: 'Lamp', flash: 'Flash', fill: 'Fill light', screen: 'Screen glow', shop_window: 'Shop window', street_lamp: 'Street lamp', pendant: 'Pendant lamp', ring: 'Ring light' };
const ANGLES = { front: 'Front', profile: 'Profile', high: 'From above', low: 'From below', close: 'Close-up' };
const AREAS = { face: 'Face shape', skin: 'Skin', eyes: 'Eyes', light: 'Light', camera: 'Camera', env: 'Light', hair: 'Hair', brows: 'Brows', lashes: 'Lashes', beard: 'Beard' };
const AREA_ORDER = ['camera', 'light', 'env', 'skin', 'eyes', 'hair', 'brows', 'lashes', 'beard', 'face'];
const areaName = a => (AREAS[a] || cap1(words(a))).split(' ')[0];
const words = s => String(s ?? '').replace(/_/g, ' ');
const cap1 = s => { s = String(s ?? ''); return s ? s[0].toUpperCase() + s.slice(1) : s; };
const FACETS = {
  tone: ['Skin tone', v => TONES[v] || words(v), (r, v) => r.tone === v],
  place: ['Place', v => PLACES[v] || words(v), (r, v) => r.place === v],
  setup: ['Light set-up', (v, S) => (S.rows.find(r => r.setup === v) || {}).setup_label || words(v), (r, v) => r.setup === v],
  light: ['Added light', v => KINDS[v] || words(v), (r, v) => r.light_kinds.includes(v)],
  person: ['Person', v => 'Person ' + v, (r, v) => String(r.person) === String(v)],
  feature: ['Feature moved', v => words(v), (r, v) => r.features.includes(v)],
  angle: ['Reference angle', v => ANGLES[v] || words(v), (r, v) => r.angles.includes(v)],
  env: ['Place number', v => v, (r, v) => String(r.env) === String(v)],
  fault: ['Picture', () => 'with a visible fault', r => !!r.fault],
  area: ['The code changes', v => (AREAS[v] || words(v)).toLowerCase(), (r, v) => r.areas.includes(v)],
};
const STATUS = [['kept', 'Kept'], ['waiting', 'Waiting'], ['running', 'Being made'], ['dropped', 'Dropped'], ['again', 'To be made again'], ['failed', 'Did not finish']];

const S = { ds: 0, g: null, rows: [], byId: new Map(), list: [], sel: -1, sig: '', view: 'faces',
  f: { q: '', group: '', type: '', status: '', facets: {} }, show: 'photo', size: 190,
  eid: null, ep: null, step: 0, mode: 'story', st: 'side', refIx: 0, pics: [], sl: { a: 0, b: 0, x: 50, set: false },
  gl: { show: 'final', cmp: 'start', max: 0 }, varies: null, variesSig: '', lastEid: null };
try { const p = JSON.parse(localStorage.getItem('sdx') || '{}'); if (p.show) S.show = p.show; if (p.size) S.size = p.size; if (p.last) S.lastEid = p.last; } catch (e) { /* private mode */ }
const save = () => { try { localStorage.setItem('sdx', JSON.stringify({ show: S.show, size: S.size, last: S.lastEid })); } catch (e) { /* ignore */ } };

/* ------------------------------------------------------------------ data */
async function getJSON(url) { const r = await fetch(url, { cache: 'no-store' }); if (!r.ok) throw new Error(r.status); return r.json(); }
async function loadGallery() {
  let g; try { g = await getJSON('/api/gallery?ds=' + S.ds); } catch (e) { if (!S.g) $('grid').innerHTML = '<p class="err">The explorer server did not answer. Is it still running?</p>'; return false; }
  const sig = g.rows.map(r => r.id + r.status + (r.photo ? 1 : 0) + (r.shot ? 1 : 0)).join('|');
  const changed = sig !== S.sig; S.g = g; S.sig = sig;
  if (changed) { S.rows = g.rows; S.byId = new Map(g.rows.map(r => [r.id, r]));
    for (const r of g.rows) r._hay = [r.ask, r.type_label, r.status_label, 'person ' + r.person, TONES[r.tone], PLACES[r.place], r.setup_label, r.light_kinds.map(k => KINDS[k] || k).join(' '), r.features.map(words).join(' '), r.env ? 'place ' + r.env : '', r.task, 'example ' + r.n].join(' ').toLowerCase(); }
  renderChrome(); return changed;
}
function renderChrome() {
  const g = S.g, t = g.run.total; document.title = g.title; $('dsname').textContent = g.name;
  const pick = $('dspick'), opts = g.datasets.map(d => `<option value="${d.i}">${esc(d.name)} · ${plural(d.n, 'example')}</option>`).join('');
  pick.hidden = g.datasets.length < 2; $('dsname').hidden = !pick.hidden; if (pick.dataset.o !== opts) { pick.dataset.o = opts; pick.innerHTML = opts; } pick.value = String(S.ds);
  const seg = k => t.want ? `<i class="s-${k}" style="width:${100 * t[k] / Math.max(t.want, t.kept + t.waiting + t.running)}%"></i>` : '';
  $('strip').innerHTML = `<span><b class="num">${int(t.kept)}</b> kept of ${int(t.want)} wanted</span><span class="bar">${seg('kept')}${seg('waiting')}${seg('running')}</span>`;
  $('introp').innerHTML = `<b>Each example is one conversation</b>: an instruction, the Python the model should write, and what the 3D software answered. Every face is rendered; none is a photo of a real person. ${g.run.solver ? 'The code was written by a scripted solver, and the model learns by imitating it.' : ''}`;
  $('tally').innerHTML = `<div><b>${int(t.made)}<small> / ${int(t.want)}</small></b>examples made</div><div><b>${int(t.kept)}</b>kept for training</div><div><b>${int(new Set(S.rows.filter(r => r.made).map(r => r.person)).size)}</b>different people shown</div>`;
}

/* ------------------------------------------------------------------ routing */
function parseHash() {
  const h = location.hash.replace(/^#\/?/, ''), [path, query] = h.split('?'), parts = path.split('/').filter(Boolean), q = new URLSearchParams(query || '');
  return { parts, q };
}
function filterHash(f) {
  const q = new URLSearchParams(); if (f.q) q.set('q', f.q); if (f.group) q.set('group', f.group); if (f.type) q.set('type', f.type); if (f.status) q.set('status', f.status);
  for (const [k, v] of Object.entries(f.facets)) q.set(k, v); const s = q.toString(); return '#/' + (s ? '?' + s : '');
}
function go(hash) { if (location.hash === hash) route(); else location.hash = hash; }
function facesHash() { return filterHash(S.f); }
function route() {
  const { parts, q } = parseHash(); let view = 'faces';
  if (parts[0] === 'varies') view = 'varies'; else if (parts[0] === 'run') view = 'run'; else if (parts[0] === 'e' || parts[0] === 'example') view = 'example';
  const prev = S.view; S.view = view;
  for (const v of ['faces', 'varies', 'example', 'run']) $('v-' + v).hidden = v !== view;
  document.querySelectorAll('#nav a').forEach(a => a.classList.toggle('on', a.dataset.v === view));
  if (!S.g) return;
  if (view === 'faces') {
    const f = { q: q.get('q') || '', group: q.get('group') || '', type: q.get('type') || '', status: q.get('status') || '', facets: {} };
    for (const k of Object.keys(FACETS)) if (q.get(k)) f.facets[k] = q.get(k);
    S.f = f; if ($('q').value !== f.q) $('q').value = f.q; renderFaces();
  } else if (view === 'varies') openVaries();
  else if (view === 'run') renderRun();
  else {
    let eid = parts[0] === 'e' ? parts[1] : null;
    $('v-example').classList.toggle('nosuch', !!eid && !S.byId.has(eid));
    if (eid && !S.byId.has(eid)) {      /* an address that names no example of this run: say so, do not open another one */
      S.eid = null; S.ep = null; $('exmeta').innerHTML = `<a href="${esc(facesHash())}">All faces</a>`; $('extitle').textContent = 'No such example';
      $('story').innerHTML = `<p class="err">This address does not name an example of “${esc(S.g.name)}”. The link may be mistyped, or the example may belong to another run${S.g.datasets.length > 1 ? ' (choose the run at the top)' : ''}.</p><p><a class="btn" href="${esc(facesHash())}">See all examples</a></p>`; return; }
    if (!eid) { const pick = S.byId.has(S.lastEid) ? S.lastEid : (S.rows.find(r => r.kind === 'full' && r.status === 'kept') || S.rows.find(r => r.made) || S.rows[0] || {}).id;
      if (pick) { history.replaceState(null, '', '#/e/' + pick); eid = pick; } }
    if (eid) openExample(eid, parts[2] === 'raw' ? 'raw' : 'story'); else $('story').innerHTML = '<p class="err">No example has been made yet.</p>';
  }
  if (view !== prev && view !== 'example') window.scrollTo(0, view === 'faces' ? (S.facesY || 0) : 0);
}

/* ------------------------------------------------------------------ faces */
function match(r, f, skip) {
  if (skip !== 'group' && f.group && r.group !== f.group) return false;
  if (skip !== 'group' && f.type && r.type !== f.type) return false;
  if (skip !== 'status' && f.status && r.status !== f.status) return false;
  for (const [k, v] of Object.entries(f.facets)) if (v != null && !FACETS[k][2](r, v)) return false;
  if (f.q) for (const w of f.q.toLowerCase().split(/\s+/)) if (w && !r._hay.includes(w)) return false;
  return true;
}
function renderFaces() {
  const g = S.g, f = S.f, cnt = (pred, skip) => S.rows.filter(r => match(r, f, skip) && pred(r)).length;
  $('fgroup').innerHTML = `<button data-group="" class="${!f.group ? 'on' : ''}">All<span class="num">${cnt(() => true, 'group')}</span></button>` +
    g.groups.map(x => `<button data-group="${x.key}" class="${f.group === x.key ? 'on' : ''}">${esc(x.label)}<span class="num">${cnt(r => r.group === x.key, 'group')}</span></button>`).join('');
  $('fstatus').innerHTML = STATUS.filter(([k]) => S.rows.some(r => r.status === k)).map(([k, l]) => `<button data-status="${k}" class="${f.status === k ? 'on' : ''}" title="Show only: ${esc(l.toLowerCase())}. Click again to show all.">${esc(l)}<span class="num">${cnt(r => r.status === k, 'status')}</span></button>`).join('');
  document.querySelectorAll('#fshow button').forEach(b => b.classList.toggle('on', b.dataset.show === S.show));
  document.querySelectorAll('#fsize button').forEach(b => b.classList.toggle('on', +b.dataset.size === S.size));
  document.documentElement.style.setProperty('--tile', S.size + 'px');
  /* the ways to narrow the sheet, each a list with counts; a facet that has no list (reached from What varies) is a chip */
  const lists = { tone: Object.keys(TONES), place: Object.keys(PLACES), setup: null, person: null, area: AREA_ORDER, feature: null };
  $('facetbar').innerHTML = '<span class="lab">Narrow by</span>' + Object.keys(lists).map(k => {
    const vals = new Map(); for (const r of S.rows) { if (!match(r, { ...f, facets: { ...f.facets, [k]: undefined } }, null, k)) continue; for (const v of facetVals(r, k)) vals.set(v, (vals.get(v) || 0) + 1); }
    let keys = [...vals.keys()]; if (f.facets[k] && !vals.has(f.facets[k])) keys.push(f.facets[k]);
    keys = lists[k] ? [...lists[k].filter(x => keys.includes(x)), ...keys.filter(x => !lists[k].includes(x))] : k === 'person' ? keys.sort((a, b) => a - b) : keys.sort((a, b) => (vals.get(b) || 0) - (vals.get(a) || 0) || String(a).localeCompare(String(b)));
    if (!keys.length) return '';
    return `<select data-facet="${k}" class="${f.facets[k] ? 'on' : ''}" aria-label="${esc(FACETS[k][0])}"><option value="">${esc(FACETS[k][0])}: any</option>${keys.map(v => `<option value="${esc(v)}" ${String(f.facets[k]) === String(v) ? 'selected' : ''}>${esc(cap1(String(FACETS[k][1](v, S))))} (${vals.get(v) || 0})</option>`).join('')}</select>`;
  }).join('') + (f.q || f.group || f.status || Object.keys(f.facets).length ? '<button class="clear" id="clearall2">Clear all</button>' : '');
  const chips = Object.entries(f.facets).filter(([k]) => !(k in lists)).map(([k, v]) => `<button class="chip on x" data-drop="${k}" title="Remove this filter">${esc(FACETS[k][0])}: ${esc(FACETS[k][1](v, S))}</button>`);
  if (f.group && f.group !== 'full') chips.push(...g.types.filter(t => t.group === f.group && S.rows.some(r => r.type === t.key)).map(t => `<button class="chip ${f.type === t.key ? 'on' : ''}" data-type="${esc(t.key)}" title="${esc(t.blurb)}">${esc(t.label)} <span class="num">${cnt(r => r.type === t.key, 'group')}</span></button>`));
  $('row2').innerHTML = chips.join(''); $('row2').hidden = !chips.length;
  S.list = S.rows.filter(r => match(r, f));
  const n = S.list.length, t = g.run.total, tiles = S.rows.length, unmade = S.rows.filter(r => !r.made), nRun = unmade.filter(r => r.status === 'running').length, people = new Set(S.rows.filter(r => r.made).map(r => r.person)).size;
  const nFault = S.rows.filter(r => r.fault).length;
  $('legend').innerHTML = `<p><b class="num">${n === tiles ? int(tiles) : int(n) + ' of ' + int(tiles)}</b> tiles${n === tiles ? '' : ' shown'}. All ${int(tiles)}: ${int(t.made)} examples made${nRun ? ` + ${int(nRun)} being made now` : ''}${unmade.length - nRun ? ` + ${int(unmade.length - nRun)} stopped before anything was written` : ''}. Of the ${int(t.made)} made, ${int(t.kept)} are kept, ${int(t.waiting)} wait for the adults-only check${t.dropped ? `, ${int(t.dropped)} ${t.dropped === 1 ? 'was' : 'were'} dropped` : ''}. ${int(people)} different people so far; ${int(g.n_people)} are prepared for the whole run, spares included.</p>
    <p>${S.show === 'photo' ? '<b>Scene photo:</b> the person in their own light (the reference of a full build, the starting scene of an edit).' : '<b>Check shot:</b> the same plain studio shot of every head, taken after the code ran. The model never sees it.'} Point at a tile for the other picture.
    <span class="keyline"><i class="k-num">014</i> place in the plan: full builds, then edits, spares last. A gap is an example not made yet.</span>
    <span class="keyline"><i class="k-dot"></i> waiting for its check</span><span class="keyline"><i class="k-x"></i> dropped or stopped</span><span class="keyline"><i class="k-sel"></i> opened last</span>${nFault ? `<span class="keyline"><i class="k-flt">fault</i> <a href="${esc(fhash('fault', 'yes'))}">${int(nFault)} with green or teal patches</a></span>` : ''}</p>`;
  const key = S.list.map(r => r.id + r.status + (r.photo ? 1 : 0) + (r.shot ? 1 : 0) + (r.fault ? 'f' : '')).join('|');
  if ($('grid').dataset.key !== key) {
    $('grid').dataset.key = key;
    $('grid').innerHTML = S.list.map((r, i) => {
      const a = r.photo || r.shot, b = r.photo ? r.shot : null, bad = ['dropped', 'again', 'failed'].includes(r.status);
      const line = r.group === 'full' ? `${plural(r.angles.length, 'reference photo')}${r.place ? ', ' + (PLACES[r.place] || words(r.place)).toLowerCase() : ''}` : r.ask;
      return `<a class="tile ${r.status}" role="listitem" href="#/e/${r.id}" data-i="${i}" aria-label="Example ${r.n}, ${esc(r.type_label)}, ${esc(r.status_label)}"><span class="pic">${a ? `<img class="a" loading="lazy" decoding="async" alt="" src="${a}">` : `<span class="none">${r.status === 'running' ? 'Being made now' : 'No picture'}</span>`}${b ? `<img class="b" loading="lazy" decoding="async" alt="" data-src="${b}">` : ''}<span class="cap"><span>${esc(r.type_label)}</span><i class="num">${pad3(r.n)}</i></span>${r.fault ? '<span class="flt" title="A colour test found green or teal patches on this face: a rendering fault.">fault</span>' : ''}${bad ? '<svg class="x" viewBox="0 0 100 100" preserveAspectRatio="none"><path d="M6 8 Q48 46 95 93 M93 6 Q52 50 7 95" fill="none" stroke="#ff5a47" stroke-width="5" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>' : r.status !== 'kept' ? '<span class="dot"></span>' : ''}</span><span class="line" title="${esc(r.ask)}">${esc(line)}</span></a>`;
    }).join('');
    S.sel = -1; const back = S.list.findIndex(r => r.id === S.lastEid); if (back >= 0) selTile(back, false);     /* the tile opened last keeps its frame */
  }
  /* the picture switch never rebuilds the tiles: the other picture loads behind and fades in, so nothing goes blank */
  $('grid').classList.toggle('shot', S.show === 'shot'); if (S.show === 'shot') for (const tl of $('grid').children) loadB(tl);
  $('empty').hidden = n > 0;
  if (!n) { const ws = (f.q || '').toLowerCase().split(/\s+/).filter(Boolean), gone = (g.absent || []).filter(a => ws.some(w => a.words.some(x => x === w || (w.length > 3 && x.startsWith(w)))));
    $('empty').innerHTML = !S.rows.length ? 'No example has been made yet. This page refreshes by itself.' : (gone.length ? gone.map(a => `<p class="gone"><b>${esc(a.label)} ${a.label.endsWith('s') ? 'are' : 'is'} not in this run.</b> ${esc(a.text)}</p>`).join('') : 'No example matches these filters. ') + '<button id="clearall">Show all examples</button>'; }
}
function facetVals(r, k) { return k === 'tone' ? (r.tone ? [r.tone] : []) : k === 'place' ? (r.place ? [r.place] : []) : k === 'setup' ? (r.setup ? [r.setup] : []) : k === 'person' ? (r.person != null ? [r.person] : []) : k === 'area' ? r.areas : k === 'feature' ? r.features : []; }
function setFilter(patch) { const f = { ...S.f, facets: { ...S.f.facets }, ...patch }; go(filterHash(f)); }
function loadB(tile) { const b = tile.querySelector('img.b'); if (b && !b.src && b.dataset.src) { b.onload = () => b.classList.add('ok'); b.src = b.dataset.src; } }
function selTile(i, scroll) {
  const tiles = $('grid').children; if (!tiles.length) return; i = Math.max(0, Math.min(tiles.length - 1, i));
  if (tiles[S.sel]) tiles[S.sel].classList.remove('sel', 'flip'); S.sel = i; tiles[i].classList.add('sel'); loadB(tiles[i]);
  if (scroll) tiles[i].scrollIntoView({ block: 'nearest' });
}
$('tools').addEventListener('click', ev => {
  const b = ev.target.closest('button'); if (!b) return; const d = b.dataset;
  if (b.id === 'clearall2') { $('q').value = ''; go('#/'); }
  else if ('group' in d) setFilter({ group: d.group, type: '' });
  else if ('status' in d) setFilter({ status: S.f.status === d.status ? '' : d.status });
  else if ('type' in d) setFilter({ type: S.f.type === d.type ? '' : d.type });
  else if ('drop' in d) { const facets = { ...S.f.facets }; delete facets[d.drop]; setFilter({ facets }); }
  else if ('show' in d) { S.show = d.show; save(); renderFaces(); }
  else if ('size' in d) { S.size = +d.size; save(); renderFaces(); }
});
let qT = 0; $('q').addEventListener('input', () => { clearTimeout(qT); qT = setTimeout(() => { const f = { ...S.f, q: $('q').value.trim() }; history.replaceState(null, '', filterHash(f)); S.f = f; renderFaces(); }, 90); });
$('grid').addEventListener('mouseover', ev => { const t = ev.target.closest('.tile'); if (t) loadB(t); });
$('grid').addEventListener('click', () => { S.facesY = window.scrollY; });
$('empty').addEventListener('click', ev => { if (ev.target.id === 'clearall') go('#/'); });
$('facetbar').addEventListener('change', ev => { const s = ev.target.closest('select'); if (!s) return; const facets = { ...S.f.facets }; if (s.value) facets[s.dataset.facet] = s.value; else delete facets[s.dataset.facet]; setFilter({ facets }); });

/* ------------------------------------------------------------------ what varies */
const sPhoto = (r, k = 1) => r && r.photo ? `/thumb/s/${r.id}/scene${k}.png` : null;
const fhash = (k, v) => '#/?' + new URLSearchParams({ [k]: v }).toString();
function bars(items, facet, max) {
  max = max || Math.max(1, ...items.map(x => x.n));
  return `<div class="bars">${items.map(x => `<button data-go="${esc(fhash(facet, x.key))}" title="Show these ${x.n} in the gallery"><span>${esc(x.label)}</span><span class="track"><i style="width:${100 * x.n / max}%"></i></span><span class="num">${x.n}</span></button>`).join('')}</div>`;
}
function dial(d, opt = {}) {
  if (!d || !d.n) return '';
  const lo = d.lo ?? d.min, hi = d.hi ?? d.max, span = (hi - lo) || 1, B = 36, bins = new Array(B).fill(0);
  for (const v of d.values) bins[Math.max(0, Math.min(B - 1, Math.floor((v - lo) / span * B)))]++;
  const m = Math.max(...bins), u = d.unit, f = v => u === 'f/' ? 'f/' + fmt(v, 1) : u === 'share' ? fmt(100 * v, Math.abs(hi - lo) < .5 ? 1 : 0) + '%' : u === '×' ? '× ' + fmt(v, opt.d ?? 2) : fmt(v, opt.d ?? 2) + (u ? ' ' + u : '');
  const vals = [...new Set(d.values)];
  const said = d.distinct === 1 ? `always ${f(d.min)}` : d.distinct <= 6 ? `only ${vals.map(v => f(v)).join(', ')}` : `${f(d.min)} to ${f(d.max)}`;
  return `<div class="dial"><div class="dl"><b>${esc(d.label)}</b><span>${said}${d.distinct > 6 ? `, ${int(d.distinct)} different values` : ''}</span></div>
    <svg viewBox="0 0 ${B * 10} 40" preserveAspectRatio="none" aria-hidden="true"><rect x="0" y="38" width="${B * 10}" height="1" fill="#555"/>${bins.map((c, i) => c ? `<rect x="${i * 10 + 1}" y="${37 - 34 * c / m}" width="8" height="${34 * c / m}" fill="${d.distinct <= 6 ? '#ffd60a' : '#cfcfcf'}"/>` : '').join('')}</svg>
    <div class="ax"><span>${d.lo != null ? 'allowed from ' + f(lo) : f(lo)}</span><span>${d.lo != null ? 'to ' + f(hi) : f(hi)}</span></div></div>`;
}
function strips(items, facet, pic, crop, small) {
  return items.map(x => `<div class="strip-row"><button data-go="${esc(fhash(facet, x.key))}" title="Show these in the gallery"><span>${esc(x.label)}</span><b class="num">${x.n}</b><small>${small ? small(x) : x.n === 1 ? 'example' : 'examples'}</small></button><div class="strip ${crop ? 'crop' : ''}">${x.ids.map(id => { const u = pic(id); return u ? `<a href="#/e/${Array.isArray(id) ? id[0] : id}"><img loading="lazy" decoding="async" alt="" src="${u}"></a>` : ''; }).join('')}</div></div>`).join('');
}
async function openVaries() {
  const el = $('v-varies');
  if (S.varies && S.variesSig === S.sig) return;
  if (!S.varies) el.innerHTML = `<div class="page-head"><h1>What varies from one example to the next, and what does not</h1><p>Counting what the examples made so far contain. This takes a few seconds the first time.</p></div>${'<div class="sec skel"><header><i></i><i></i><i></i></header><div><i></i></div></div>'.repeat(3)}`;
  let v; try { v = await getJSON('/api/varies?ds=' + S.ds); } catch (e) { el.innerHTML = '<p class="err">The tallies could not be loaded.</p>'; return; }
  S.varies = v; S.variesSig = S.sig;
  if (!v.n) { el.innerHTML = '<div class="page-head"><h1>What varies from one example to the next, and what does not</h1><p>No example has been made in this run yet, so there is nothing to count. This page fills in by itself as examples arrive.</p></div>'; return; }
  renderVaries();
}
function renderVaries() {
  const v = S.varies, el = $('v-varies'), by = S.byId, P = v.people, F = v.fixed, mesh = F.mesh || {};
  const withPhoto = P.sample.map(id => by.get(id)).filter(r => r && r.photo), sample = withPhoto.filter(r => !r.fault);
  const nFault = S.rows.filter(r => r.fault).length;
  const off = P.offset_mm || [], rep = Object.fromEntries(P.repeat.map(x => [x.times, x.people]));
  const fl = v.face.features, maxL = Math.max(1, ...fl.map(f => f.limit || 0)), groups = [...new Set(fl.map(f => f.group))];
  const featRows = groups.map(g => `<div class="g">${esc(cap1(g))}</div>` + fl.filter(f => f.group === g).map(f => {
    const L = f.limit || maxL, x = mm => 150 + 146 * mm / maxL;
    const pc = mm => 50 + 48.6 * mm / maxL;
    return `<button data-go="${esc(fhash('feature', f.key))}" ${f.edits.length ? '' : 'disabled'} title="${f.edits.length ? 'Show the examples that move this feature' : 'No example moves this feature yet'}">${esc(f.label)}</button>
      <span class="dots" aria-hidden="true"><i class="bar" style="left:${pc(-L)}%;width:${pc(L) - pc(-L)}%"></i><i class="mid"></i>${f.edits.map(mm => `<i class="d" style="left:${pc(mm)}%"></i>`).join('')}</span>
      <span class="r">${f.edits.length ? plural(f.edits.length, 'move') : 'no move'}, up to ±${fmt(L, 1)} mm</span>`;
  }).join('')).join('');
  const meas = v.face.measured, spread = Math.max(1, ...meas.map(m => m.max - m.min));
  const lens = F.lens || { distinct: [], n: 0 }, scope = F.out_of_scope || [];
  const lensEdits = S.rows.filter(r => r.made && /\blens\b|focal/i.test(r.ask) && r.areas.includes('camera')).length;
  const envs = v.light.envs, cd = Object.fromEntries(v.camera.dials.map(d => [d.key, d])), one = k => cd[k] && cd[k].distinct === 1;
  const camFixed = [one('yaw') && one('pitch') ? `<b>straight on</b> (turned ${fmt(cd.yaw.min, 0)}°, tilted ${fmt(cd.pitch.min, 0)}°)` : '', one('roll') ? `no roll` : '', one('lens') ? `<b>${fmt(cd.lens.min, 0)} mm lens</b>` : '', one('fstop') ? `<b>f/${fmt(cd.fstop.min, 1)}</b>` : '', one('face_frac') ? `the face fills <b>${fmt(cd.face_frac.min * 100, 0)}%</b> of the frame height` : ''].filter(Boolean);
  const rigs = v.light.setups.filter(s => s.key.startsWith('rig_')).length, H = v.face.heads, clean = r => r && r.photo && !r.fault;
  const placeSmall = x => x.key === 'built' ? `${x.n === 1 ? 'scene' : 'scenes'}, lit by lamps only` : `${x.n === 1 ? 'scene' : 'scenes'} in ${plural(x.envs, 'place')}`;
  const onePlace = v.light.places.filter(x => x.envs === 1 && x.n > 3);
  el.innerHTML = `
  <div class="page-head"><h1>What varies from one example to the next, and what does not</h1>
    <p>Counted from the ${int(v.n)} examples made so far (${int(v.planned)} planned). The pictures are real examples; click any picture, bar or row to see those examples in the gallery.</p></div>

  ${(v.absent || []).length ? `<div class="absent" id="s-absent"><h2>Not in this run</h2><div class="cells">${v.absent.map(a => `<div><b>${esc(a.label)}</b><span>${esc(a.text)}</span></div>`).join('')}</div><p>A model trained on this data alone has never seen any of these change.</p></div>` : ''}

  ${nFault ? `<div class="faultnote" id="s-fault"><b>Pictures with a visible fault.</b> ${plural(nFault, 'scene photo shows', 'scene photos show')} green or teal patches on the face, which the renderer should not make. A simple colour test finds them; they are marked in the gallery and left out of the picture strips on this page. The test does not catch the hard-edged red patches that some light-skinned faces also show, so some of those are still in the strips below. <a href="#/?fault=yes">Show the ${nFault === 1 ? 'marked one' : int(nFault) + ' marked ones'}</a></div>` : ''}

  <div class="sec" id="s-people"><header><h2>${P.bases ? `${int(P.n)} people, all mixed from the same ${P.bases === 3 ? 'three' : int(P.bases)} base heads` : plural(P.n, 'person', 'people')}</h2>
    ${P.bases ? `<p>Every person is a new face, but not a new head. Each one is a different mix of the <b>same ${int(P.bases)} scanned base heads</b>, mixed separately for different regions of the face, then pushed a little further at random${off.length ? ` (the furthest any point moves is ${fmt(off[0], 1)} to ${fmt(off[off.length - 1], 1)} mm)` : ''}.</p>` : '<p>How these faces were mixed is not recorded for this run.</p>'}
    <p>${rep[2] ? `${int(rep[2])} people appear in two examples, the rest in one.` : 'Each person appears once.'} Each picture is that person's own scene photo: the person as staged, in their own light.</p></header>
    <div><div class="sheetbox" tabindex="0"><div class="sheet">${sample.map(r => `<a href="${esc(fhash('person', r.person))}" title="Person ${r.person}: show their examples"><img loading="lazy" decoding="async" alt="" src="${sPhoto(r)}"><i class="num">${r.person}</i></a>`).join('')}</div></div>
      <p class="hint under">${int(sample.length)} people with a scene photo, in the order of their numbers. Scroll inside the sheet to see them all; click one for that person's examples.${withPhoto.length > sample.length ? ` ${plural(withPhoto.length - sample.length, 'person is', 'people are')} left out here because the photo has a marked rendering fault.` : ''}</p></div></div>

  <div class="sec" id="s-face"><header><h2>Face shape, in millimetres</h2>
    <p>The model never touches the mesh. It moves <b>${fl.length} named features</b> by millimetres, and the software reshapes the head and refuses a move that would break it.</p>
    <p>Each yellow dot is one move the code made. The grey bar is how far that feature is allowed to go.</p></header>
    <div><div class="sub meshsub"><h3>One mesh for every head</h3>
      <p class="hint">${mesh.verts ? `<b>${int(mesh.verts)} points</b> joined into <b>${int(mesh.tris)} triangles</b>. ` : ''}Every head in this run has exactly these, connected in the same way; one face differs from another only in where the points sit. Drawn here: the neutral head every full build starts from.</p>
      <div class="wire"><figure><canvas id="wire1" width="560" height="700"></canvas><figcaption>Front</figcaption></figure><figure><canvas id="wire2" width="560" height="700"></canvas><figcaption>Three-quarter</figcaption></figure><figure><canvas id="wire3" width="560" height="700"></canvas><figcaption>Close-up of the eye and nose</figcaption></figure></div><p class="hint" id="wiremsg"></p></div>
    ${H && H.features.length ? `<div class="sub"><h3>What a move looks like</h3>
      <p class="hint">The ${numw(H.features.length)} features the code moves most, adding up all its moves. Each pair is the same neutral head with that one feature moved to the two ends the code used in this run. Colour shows how far each point of the surface went: grey for not at all, yellow to red for <span id="headmax">more</span>. Some features stay local; others pull a large part of the face with them.</p>
      <div class="heads" id="heads">${H.features.map(f => `<div class="hd"><button data-go="${esc(fhash('feature', f.key))}" title="Show the examples that move this feature"><b>${esc(cap1(f.label))}</b><small>${plural(f.n, 'move')}</small></button><div class="pair">${['lo', 'hi'].map(k => `<figure><canvas width="300" height="380" data-key="${f[k].key}" data-yaw="${/projection|depth/.test(f.key) ? 1.05 : .5}"></canvas><figcaption>${f[k].mm > 0 ? '+' : f[k].mm < 0 ? '−' : ''}${fmt(Math.abs(f[k].mm), 1)} mm</figcaption></figure>`).join('')}</div></div>`).join('')}</div></div>` : ''}
    <div class="cols"><div class="sub"><h3>How far the code moves each feature</h3><p class="hint">${int(v.face.n_edits)} moves in ${int(v.n)} examples. Click a feature to see its examples.</p><div class="feat">${featRows}</div></div>
    <div class="sub"><h3>How much the people differ</h3><p class="hint">Ten features the software measures on the front reference photo, over the ${int(meas[0] ? meas[0].n : 0)} full builds made so far.</p>
      ${meas.length ? `<table class="t"><tr><th>Feature</th><th>Smallest</th><th>Middle</th><th>Largest</th><th>Spread</th><th></th></tr>${meas.map(m => `<tr><td>${esc(m.label)}</td><td>${fmt(m.min, 1)}</td><td>${fmt(m.median, 1)}</td><td>${fmt(m.max, 1)}</td><td>${fmt(m.max - m.min, 1)} mm</td><td class="bar"><i style="width:${100 * (m.max - m.min) / spread}%"></i></td></tr>`).join('')}</table><p class="hint under">All in millimetres. "Middle" is the median: half of the people are below it.</p>` : '<p class="hint">No full build has been measured yet.</p>'}</div></div></div></div>

  <div class="sec" id="s-skin"><header><h2>Skin: ${int(v.skin.sets.used)} texture sets in ${numw(v.skin.tones.length)} tones</h2>
    <p>Each person gets one of <b>${int(v.skin.sets.of)} skin texture sets</b> (${int(v.skin.sets.used)} used so far), one of ${numw(v.skin.tones.length)} tones, and small random shifts of colour, shine, pore depth and redness.</p>
    <p>The close-ups are cut from each person's own scene photo, the picture the tone label belongs to. The light differs from one to the next, so compare tones with care.</p></header>
    <div><div class="sub">${strips(v.skin.tones, 'tone', id => clean(by.get(id)) ? sPhoto(by.get(id)) : null, true)}</div>
    <div class="cols">${v.skin.dials.filter(d => d.key !== 'whites').map(d => dial(d, { d: 3 })).join('')}</div></div></div>

  <div class="sec" id="s-light"><header><h2>Light: ${int(envs.used)} real places${rigs ? ` and ${numw(rigs)} studio set-up${rigs > 1 ? 's' : ''}` : ''}</h2>
    <p>Most scenes are lit by a <b>360° photograph of a real place</b>, turned and dimmed at random, often with one or two added lamps. The rest use a plain grey studio with a fixed set of lights.</p>
    <p>${int(envs.once)} of the ${int(envs.used)} places are used once. The most used one appears ${envs.top[0] ? int(envs.top[0][1]) : 0} times. Places are numbered here; their file names are not shown.</p>
    <p>These are scene photos. A full build shows them to the model; an edit starts in this light but the model gets no picture of it.</p></header>
    <div><div class="sub">${strips(v.light.places, 'place', id => clean(by.get(id)) ? sPhoto(by.get(id)) : null, false, placeSmall)}
      ${onePlace.length ? `<p class="hint under">${onePlace.map(x => `<b>${esc(x.label)}: ${int(x.n)} scenes, 1 place.</b> Every ${esc(x.label.toLowerCase())} scene is lit by the same photograph, only turned and dimmed differently.`).join(' ')}</p>` : ''}</div>
    <div class="cols"><div class="sub"><h3>Light set-ups</h3>${bars(v.light.setups, 'setup')}</div>
      <div class="sub"><h3>Kinds of added light</h3><p class="hint">How many scenes have each kind. ${int(v.light.n_lights)} added lights in all.</p>${bars(v.light.kinds, 'light')}</div></div>
    <div class="cols">${v.light.dials.map(d => dial(d, { d: d.key === 'strength' ? 2 : 0 })).join('')}</div></div></div>

  <div class="sec" id="s-camera"><header><h2>Camera: ${numw(v.camera.angles.length)} angles, ${lens.distinct.length === 1 ? 'one lens' : numw(lens.distinct.length) + ' lenses'}</h2>
    <p>A full build gets two or three reference photos: always a front view, then a profile or a view from above or below, and sometimes a close-up.</p>
    <p>The lens does not vary: <b>${lens.distinct.length === 1 ? fmt(lens.distinct[0], 0) + ' mm in all ' + int(lens.n) + ' scenes' : lens.distinct.map(x => fmt(x, 0)).join(', ') + ' mm'}</b>. White balance follows the light of the place.</p></header>
    <div><div class="sub">${strips(v.camera.angles, 'angle', id => clean(by.get(id[0])) ? sPhoto(by.get(id[0]), id[1]) : null)}</div>
    <div class="sub"><h3>The front photo's camera</h3><p class="hint">The first reference photo, which is also where every edit starts.</p>
      ${camFixed.length ? `<p class="fixedline">The same in all ${int(lens.n)} scenes: ${camFixed.join(', ')}.</p>` : ''}
      <div class="cols">${v.camera.dials.filter(d => d.distinct > 1).concat(v.camera.second || []).map(d => dial(d, { d: d.key === 'face_frac' ? 2 : d.key === 'fstop' ? 1 : 0 })).join('')}</div></div></div></div>

  ${(v.other || []).map(o => `<div class="sec" id="s-other-${esc(o.key)}"><header><h2>${esc(o.label)}</h2>
    <p>These ${esc(o.label.toLowerCase())} commands are new to this viewer, so it has no special pictures for them yet. This is the plain count: each command the examples use, and the values it was given.</p></header>
    <div class="types other">${o.calls.map(c => `<button data-go="${esc(fhash('area', o.key))}"><b>${esc(cap1(c.label))}</b><span>${c.args.map(a => `<span class="arg"><i>${esc(a.label)}</i> ${a.kind === 'range' ? (a.distinct === 1 ? `always ${fmt(a.min)}${esc(a.unit || '')}` : `${fmt(a.min)} to ${fmt(a.max)}${esc(a.unit || '')}, ${int(a.distinct)} different values`) : a.values.map(x => `${esc(x.value)} <em>${int(x.n)}</em>`).join(', ')}</span>`).join('') || 'No settings.'}</span><span class="cnt"><b class="num">${int(c.n)}</b> ${c.n === 1 ? 'use' : 'uses'}</span></button>`).join('')}</div></div>`).join('')}

  <div class="sec" id="s-types"><header><h2>${cap1(numw(v.types.length))} ${v.types.length === 1 ? 'kind' : 'kinds'} of task</h2>
    <p>One kind is the full job: build a person from photos, about ten steps of code. ${v.types.length > 1 ? `The other ${numw(v.types.length - 1)} are short drills: one instructed change, or a recovery from a mistake.` : ''}</p>
    <p><b>${int(F.no_pictures)} of ${int(v.n)}</b> examples contain no picture at all. Only full builds show the model pictures.</p></header>
    <div class="types">${v.types.map(t => `<button data-go="#/?${new URLSearchParams({ group: t.group, type: t.key })}"><b>${esc(t.label)}</b><span>${esc(t.blurb)}${t.example ? `<q>${esc(t.example.length > 150 ? t.example.slice(0, 150) + '…' : t.example)}</q>` : ''}</span><span class="cnt"><b class="num">${int(t.made)}</b> made of ${int(t.want)}</span></button>`).join('')}</div></div>

  <div class="sec" id="s-fixed"><header><h2>Also the same in every example</h2>
    <p>The strip at the top lists what this run leaves out. These things are in the run, but never change.</p></header>
    <div class="fixed">
      <div><h3>The mesh, checked</h3><p>${mesh.verts ? `<b>${int(mesh.verts)} points and ${int(mesh.tris)} triangles</b>, the same count in ${mesh.same_size ? 'all ' : ''}${int(mesh.faces)} face shapes this viewer has rebuilt.` : 'One head mesh for everyone.'}</p></div>
      ${(v.other || []).some(o => o.key === 'eyes') ? '' : `<div><h3>The eyes</h3><p>The only eye setting the examples use is the brightness of the whites (× ${fmt((v.skin.dials.find(d => d.key === 'whites') || {}).min)} to × ${fmt((v.skin.dials.find(d => d.key === 'whites') || {}).max)}).</p></div>`}
      <div><h3>Lens</h3><p><b>${lens.distinct.map(x => fmt(x, 0)).join(', ')} mm</b> in every scene. ${lensEdits ? `${plural(lensEdits, 'edit asks', 'edits ask')} for a different lens.` : 'No edit asks for another lens.'}</p></div>
      ${scope.some(s => /T5|deep tone/.test(s)) ? '<div><h3>The two darkest skin tones</h3><p>The skin library has six tone steps. This run uses <b>four</b>; the two deepest are switched off.</p></div>' : ''}
      <div><h3>Who wrote the code</h3><p><b>A scripted solver</b>, the same one for every example. No person and no neural network wrote any of the code the model will imitate.</p></div>
      ${P.bases ? `<div><h3>The base heads</h3><p>All ${int(P.n)} people are mixes of the <b>same ${int(P.bases)} base heads</b>. The faces differ by millimetres, not by family.</p></div>` : ''}
    </div></div>`;
  drawVariesHeads(v);
}
/* the wireframe of the mesh and the "one feature moved" heads: drawn once the page stands, and again while some are
   still being built */
let headsT = 0;
async function drawVariesHeads(v) {
  clearTimeout(headsT); const H = v.face.heads, msg = $('wiremsg'); if (!msg) return;
  const none = t => { msg.textContent = t; document.querySelector('.wire').hidden = true; const h = $('heads'); if (h) h.closest('.sub').hidden = true; };
  if (!H || !H.base) return none('The 3D shapes of this run are not on this machine, so the mesh cannot be drawn here.');
  try { await G.topology(); const base = await G.mesh(H.base); if (S.varies !== v) return;
    if (!Snap.init()) return none('This browser has no WebGL, so the mesh cannot be drawn here.');
    Snap.draw($('wire1'), base, null, { wire: true, yaw: 0, pitch: 0 }); Snap.draw($('wire2'), base, null, { wire: true, yaw: .75 }); Snap.draw($('wire3'), base, null, { wire: true, yaw: .4, zoom: 3, up: .16 });
    const got = []; let waiting = 0;
    for (const cv of document.querySelectorAll('#heads canvas')) { try { got.push([cv, await G.mesh(cv.dataset.key)]); cv.closest('figure').classList.remove('wait'); } catch (e) { cv.closest('figure').classList.add('wait'); waiting++; } }
    if (S.varies !== v || !got.length) { if (waiting) headsT = setTimeout(() => S.view === 'varies' && S.varies === v && drawVariesHeads(v), 15000); return; }
    const gaps = got.map(([, m]) => gapOf(base.pos, m.pos, G.topo.mask, false)), max = SCALES.find(x => x >= Math.max(1, ...gaps.map(g => g.p95))) || 50;   /* one colour scale for all the heads */
    for (const [cv, m] of got) Snap.draw(cv, m, G.colours(m.pos, base.pos, max).c, { yaw: +cv.dataset.yaw });
    $('headmax').textContent = `${max} mm or more`;
    if (waiting) headsT = setTimeout(() => S.view === 'varies' && S.varies === v && drawVariesHeads(v), 15000);
  } catch (e) { none('The mesh is still being prepared. It appears here within a minute or two.'); headsT = setTimeout(() => S.view === 'varies' && S.varies === v && renderVaries(), 20000); }
}
$('v-varies').addEventListener('click', ev => { const b = ev.target.closest('[data-go]'); if (b && !b.disabled) { S.facesY = 0; go(b.dataset.go); } });

/* ------------------------------------------------------------------ run */
function renderRun() {
  const g = S.g, r = g.run, t = r.total;
  const mark = m => m.id ? `<a class="s-${m.s}" href="#/e/${m.id}" title="${esc((STATUS.find(s => s[0] === m.s) || [])[1] || m.s)}: open this example"></a>` : `<i class="s-${m.s}"></i>`;
  $('v-run').innerHTML = `<div class="page-head"><h1><span class="num">${int(t.kept)}</span> kept of <span class="num">${int(t.want)}</span> wanted</h1>
    <p>${int(t.made)} examples are made. ${t.waiting ? plural(t.waiting, 'is', 'are') + ' waiting for the adults-only check. ' : ''}${t.running ? plural(t.running, 'is', 'are') + ' being made right now. ' : ''}${t.dropped ? plural(t.dropped, 'was', 'were') + ' dropped. ' : 'None was dropped. '}${t.again ? plural(t.again, 'was', 'were') + ' stopped and will be made again. ' : ''}${r.stopped ? 'The run has been stopped.' : t.kept + t.waiting + t.running < t.want ? 'The run is still going; this page refreshes by itself.' : ''}</p></div>
    <div class="key"><span><i class="s-kept"></i>Kept</span><span><i class="s-waiting"></i>Made, waiting for its check</span><span><i class="s-running"></i>Being made</span><span><i class="s-todo"></i>Not started</span><span><i class="s-dropped"></i>Dropped</span><span><i class="s-again"></i>Stopped, to be made again</span>${t.failed ? '<span><i class="s-failed"></i>Did not finish</span>' : ''}<span>One mark is one example, in the order of their numbers. Click a mark to open it.</span></div>
    <div class="runrows">${r.types.map(x => `<div class="runrow"><div><b>${esc(x.label)}</b></div><div class="marks">${x.marks.map(mark).join('')}</div><div class="cnt"><b class="num">${int(x.kept)}</b> of ${int(x.want)} kept</div></div>`).join('')}</div>
    <div class="drops"><h2>${r.drops.length ? `Not in the set: ${r.drops.length}` : 'Nothing was dropped'}</h2>${r.drops.map(d => `<div><a href="#/e/${d.id}"><span class="num">${pad3(d.n)}</span><b>${esc(d.type_label)}</b></a><span><b>${esc(d.status_label)}.</b> ${esc(d.why)}${d.next_try ? ' It was made again.' : d.replaced_by ? ` Its place is taken by <a href="#/e/${d.replaced_by.id}">example ${pad3(d.replaced_by.n)}</a>, a spare.` : d.status === 'dropped' ? ' No spare has been made in its place yet.' : ''}</span></div>`).join('')}</div>
    ${g.numbers_url ? `<p class="more">Money, machines and timing are on the <a href="${esc(g.numbers_url)}">numbers page</a>.</p>` : ''}`;
}

/* ------------------------------------------------------------------ one example */
const PY = /(#[^\n]*)|("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')|\b(\d+(?:\.\d+)?)\b|\b(if|else|elif|for|in|try|except|not|and|or|None|True|False|def|return|import|from|as|while|with|lambda|is|pass|raise)\b|\b(cg(?:\.[A-Za-z_]\w*)+)|\b(abs|min|max|len|range|print|float|int|round|sum|sorted|str)\b(?=\()/g;
function hl(src) { let out = '', last = 0, m; PY.lastIndex = 0;
  while ((m = PY.exec(src))) { out += esc(src.slice(last, m.index)); const c = m[1] ? 'c' : m[2] ? 's' : m[3] ? 'd' : m[4] ? 'k' : m[5] ? 'cg' : 'f'; out += `<span class="${c}">${esc(m[0])}</span>`; last = PY.lastIndex; }
  return out + esc(src.slice(last)); }
const replyHtml = t => t.split('\n').map(l => /^\[cell \d+ ok|^submit:/.test(l) ? `<span class="ok">${esc(l)}</span>` : /Error|Traceback|failed\]|refused/.test(l) ? `<span class="er">${esc(l)}</span>` : esc(l)).join('\n');
/* the answer in plain words first; the exact text the model reads is one click away */
function saidHtml(s) { const said = s.said || [], MAX = 7, li = x => `<li class="${x.kind}">${esc(x.t)}</li>`;
  return `<div class="io">The software answers</div>${said.length ? `<ul class="said">${said.slice(0, MAX).map(li).join('')}${said.length > MAX ? `<li class="more"><details><summary>and ${said.length - MAX} more lines</summary><ul class="said">${said.slice(MAX).map(li).join('')}</ul></details></li>` : ''}</ul>` : ''}<details class="exact"><summary>The exact text the model reads</summary><pre class="reply">${replyHtml(s.text || '(nothing)')}</pre></details>`; }
const mThumb = u => u ? u.replace('/img/', '/thumb/m/') : u;
async function openExample(eid, mode) {
  const turned = S.mode !== mode; S.mode = mode; document.querySelectorAll('#exmode button').forEach(b => b.classList.toggle('on', b.dataset.mode === mode));
  if (S.eid === eid && S.ep) { renderStory(); if (turned) window.scrollTo(0, 0); return; }
  S.eid = eid; S.ep = null; S.step = 0; S.refIx = 0; S.sl.set = false; S.lastEid = eid; save();
  const row = S.byId.get(eid); renderExHead(row, null); $('story').innerHTML = ''; window.scrollTo(0, 0);
  let ep; try { ep = await getJSON('/api/episode/' + eid); } catch (e) { $('story').innerHTML = '<p class="err">This example could not be loaded.</p>'; return; }
  if (S.eid !== eid) return;
  S.ep = ep; const p = ep.plain || {};
  const pics = ep.images.map(im => ({ ...im })), hasRef = pics.some(x => x.kind === 'ref');
  if (!hasRef) for (const ph of (p.photos || []).slice(0, p.kind === 'small' ? 1 : 3).reverse()) pics.unshift({ id: 'scene' + ph.k, kind: 'scene', url: ph.url, step: 0, label: p.kind === 'small' ? 'Starting scene' : ph.label });
  let nr = 0; for (const x of pics) { if (x.kind === 'ref') { x.label = (p.angles && ANGLES[p.angles[nr]]) ? 'Reference: ' + ANGLES[p.angles[nr]].toLowerCase() : 'Reference ' + (nr + 1); nr++; } else if (x.kind === 'render') x.label = 'Render, step ' + (x.step + 1); else if (x.kind === 'final') x.label = 'Check shot'; }
  S.pics = pics;
  const fc = ep.faces || {}, ok = k => fc[k] && fc[k].key && fc[k].ready;
  const moved = ok('start') && ok('final') && fc.final.key !== fc.start.key;
  S.gl.show = ok('final') ? 'final' : ok('target') ? 'target' : 'start'; S.gl.cmp = p.kind === 'full' ? (ok('target') && S.gl.show !== 'target' ? 'target' : 'none') : (moved ? 'start' : 'none');
  renderExHead(row, ep); renderStory(); buildFilm(); buildSlider(); build3D();
  /* an edit of the face shape opens on the 3D heat map: it is the only view that shows that edit itself */
  setStage(p.kind === 'small' && moved ? 'three' : 'side', true); setStep(0, false);
}
function renderExHead(row, ep) {
  const p = (ep && ep.plain) || row || {}, list = (S.list.some(r => r.id === S.eid) ? S.list : S.rows), ix = list.findIndex(r => r.id === S.eid);
  const title = (p.ask || '').split(/(?<=\.)\s/)[0] || p.type_label || '';
  $('exmeta').innerHTML = `<a href="${esc(facesHash())}">All faces</a><span>${esc(p.type_label || '')}</span><span title="Its number in the plan. It stays the same while the run goes on.">Example <b class="num">${pad3(p.n || 0)}</b></span><span class="st ${p.status || ''}" title="${esc(p.why || '')}">${esc(p.status_label || '')}</span>${p.person ? `<a href="${esc(fhash('person', p.person))}" title="Show every example of this person">Person ${p.person}</a>` : ''}${p.words ? `<span title="The length of the whole training text of this example">${int(p.words)} words</span>` : ''}${p.fault ? '<span class="flt" title="A colour test found green or teal patches on the face in the scene photo: a rendering fault.">Rendering fault in the scene photo</span>' : ''}`;
  $('extitle').innerHTML = title ? `<q>${esc(title)}</q>` : '';
  $('exprev').disabled = ix <= 0; $('exnext').disabled = ix < 0 || ix >= list.length - 1;
  $('exprev').onclick = () => ix > 0 && go('#/e/' + list[ix - 1].id); $('exnext').onclick = () => ix >= 0 && ix < list.length - 1 && go('#/e/' + list[ix + 1].id);
}
function shapeHtml(rows) {
  const z = r => r.z == null ? 0 : Math.max(-4, Math.min(4, r.z));
  return `<div class="shape"><div class="cap">Reference against this render, in millimetres. The bar shows the gap against how exact the measurement is; yellow means clearly off.</div><table class="t"><tr><th>Feature</th><th>Reference</th><th>Render</th><th>Gap</th><th></th></tr>${rows.map(r => `<tr><td>${esc(words(r.name))}</td><td>${fmt(r.target)}</td><td>${fmt(r.current)}</td><td class="${r.over ? 'off' : ''}">${r.delta > 0 ? '+' : ''}${fmt(r.delta)}</td><td class="z"><svg viewBox="0 0 160 12" preserveAspectRatio="none"><rect x="40" y="0" width="1" height="12" fill="#444"/><rect x="120" y="0" width="1" height="12" fill="#444"/><rect x="79.5" y="0" width="1" height="12" fill="#777"/><rect x="${z(r) < 0 ? 80 + 20 * z(r) : 80}" y="3" width="${Math.abs(20 * z(r))}" height="6" fill="${r.over ? '#ffd60a' : '#cfcfcf'}"/></svg></td></tr>`).join('')}</table></div>`;
}
function colourChips(groups) {
  const out = []; for (const g of groups) { const kv = Object.fromEntries(g.items);
    if (g.kind === 'compare_colour' && kv.de2000 != null) out.push(`<span title="How different the two colours look. Below about 2 is hard to see.">Colour gap${g.region ? ', ' + esc(g.region === 'sclera' ? 'whites of the eyes' : words(g.region)) : ''} <b>${fmt(kv.de2000)}</b></span>`);
    else if (g.kind === 'camera_pose' && kv.yaw_deg != null) out.push(`<span>Camera turn in ${g.a.startsWith('ref') ? 'the reference' : 'the render'} <b>${fmt(kv.yaw_deg, 1)}°</b></span>`); }
  return out.length ? `<div class="chips">${out.join('')}</div>` : '';
}
function renderStory() {
  const ep = S.ep, p = ep.plain || {}, el = $('story'); if (!ep) return;
  if (S.mode === 'raw') {
    if (!ep.raw) el.innerHTML = '<p class="err">This attempt wrote no example, so there is no training text.</p>';
    else { const cut = ep.raw.indexOf('\n<<', 4), head = cut > 0 ? ep.raw.slice(0, cut).trimEnd() : '', body = cut > 0 ? ep.raw.slice(cut + 1) : ep.raw;
      const mark = t => esc(t).replace(/^&lt;&lt;.*&gt;&gt;$/gm, m => `<span class="h">${m}</span>`).replace(/^\[picture [^\]]*\]$/gm, m => `<span class="p">${m}</span>`);
      el.innerHTML = `<p class="raw-note">This is the whole example as one text, in the order it is trained on: the standing instructions, then each message, each piece of code and each answer from the software. A picture is one line in square brackets. The trainer adds the model's own chat markers around these parts; the lines in yellow stand in for them. Names of places are replaced by numbers in this viewer.</p>
        ${head ? `<details class="sys rawsys"><summary>The standing instructions: ${int(p.words_standing)} of this example's ${int(p.words)} words. Every example starts with this same text, so it is folded away here. Click to read it.</summary><pre class="raw">${mark(head)}</pre></details>` : ''}<pre class="raw">${mark(body)}</pre>`; }
    $('stage').style.visibility = 'visible'; return;
  }
  const out = [], f = ep.failure;
  const fell = p.fell || {}, exl = x => `<a href="#/e/${x.id}">example ${pad3(x.n)}</a>`;
  if ((f && !f.soft) || ['dropped', 'again', 'failed'].includes(p.status)) out.push(`<div class="fail"><b>${esc(p.status_label || 'Dropped')}.</b> ${esc(p.why || '')}${fell.step ? `<p>${esc(fell.step)}</p>` : ''}${fell.next_try ? `<p>It was made again: ${exl(fell.next_try)}, second try (${esc(fell.next_try.status_label.toLowerCase())}).</p>` : fell.replaced_by ? `<p>Its place in the set is taken by ${exl(fell.replaced_by)}, a spare of the same kind (${esc(fell.replaced_by.status_label.toLowerCase())}).</p>` : p.status === 'dropped' ? '<p>No spare has been made in its place yet.</p>' : ''}</div>`);
  else if (fell.replaces) out.push(`<div class="note">This is a spare. It was made because ${exl(fell.replaces)} was dropped.</div>`);
  const dl = lines => `<dl>${lines.map(l => `<dt>${esc(l.area)}</dt><dd>${esc(l.text)}</dd>`).join('')}</dl>`;
  const who = `Person ${p.person} of ${p.n_people}${p.blend ? `: a mix of ${p.blend} base heads` : ''}${p.offset_mm != null ? `, pushed up to ${fmt(p.offset_mm, 1)} mm further at random` : ''}.`;
  if (p.kind === 'full') out.push(`<div class="box"><h4>Before the conversation</h4><p>The model starts with a neutral, average head in a plain grey studio. It gets ${plural((p.angles || []).length || S.pics.filter(x => x.kind === 'ref').length, 'reference photo')} and a budget of renders.</p><p>The answer it is working towards, which it never sees as numbers: ${esc(who)}</p>${dl(p.person_scene || [])}</div>`);
  else out.push(`<div class="box"><h4>Before the conversation</h4><p>The scene is already built: ${esc(who)} The model is not shown these settings or any picture. It gets only the instruction.</p>${dl(p.person_scene || [])}</div>`);
  if (p.match) out.push(matchHtml(p));
  if (ep.system) out.push(`<details class="sys"><summary>The standing instructions every example starts with (${int(ep.system.split(/\s+/).length)} words)</summary><pre>${esc(ep.system)}</pre></details>`);
  ep.steps.forEach((s, i) => {
    const pics = (s.images || []).filter(im => im.url);
    const shots = pics.length ? `<div class="shots">${pics.map(im => `<button data-pic="${esc(im.url)}" title="Show large"><img loading="lazy" alt="" src="${mThumb(im.url)}"><span>${im.kind === 'ref' ? 'reference' : 'shown to the model'}</span></button>`).join('')}</div>` : '';
    if (!s.name) { out.push(`<div class="step" data-i="${i}"><span class="n num">${i + 1}</span><div class="who">${i === 0 ? 'The task' : 'A new instruction'}</div><p class="say"><q>${esc(s.text)}</q></p>${shots}</div>`); return; }
    const pr = s.parsed || {}, sub = s.name === 'submit';
    const who2 = sub ? 'The model submits' : s.context ? 'Earlier step, already in the session. The model reads it; it is not scored on it.' : 'The model writes code';
    const budget = pr.renders_used != null ? `<span>Renders used <b>${pr.renders_used}</b> of ${pr.budget}</span>` : '';
    out.push(`<div class="step ${s.context ? 'ctx' : ''}" data-i="${i}"><span class="n num">${i + 1}</span><div class="who">${who2}</div><h3>${esc(s.caption || '')}</h3>
      ${s.code ? `<pre class="code">${hl(s.code)}</pre>` : ''}${saidHtml(s)}
      ${pr.shape && pr.shape.length ? shapeHtml(pr.shape) : ''}${pr.groups ? colourChips(pr.groups).replace('</div>', budget + '</div>') || (budget ? `<div class="chips">${budget}</div>` : '') : ''}${shots}</div>`);
  });
  const fin = S.pics.find(x => x.kind === 'final');
  if (ep.summary.has_record) out.push(`<div class="box"><h4>Outcome</h4><p><b>${esc(p.status_label)}.</b> ${esc(p.why)}</p><p>${plural(ep.steps.filter(s => s.name === 'python' && !s.context).length, 'piece')} of code, ${p.pictures ? plural(p.pictures, 'picture') + ' shown to the model' : 'no picture shown to the model'}${p.secs ? ', made in ' + (p.secs >= 90 ? fmt(p.secs / 60, 1) + ' minutes' : fmt(p.secs, 0) + ' seconds') : ''}${p.words ? `, ${int(p.words)} words of training text (${int(p.words_standing)} of them are the standing instructions every example starts with)` : ''}.</p>${fin ? '<p>After submitting, the software takes one standard check shot (plain studio, front view). It is used for checking the data and is not part of what the model sees.</p>' : ''}</div>`);
  el.innerHTML = out.join(''); fillMatch(ep);
}
function matchHtml(p) {
  const mark = r => r.same === true ? '<td class="m same">Same</td>' : r.same === false ? '<td class="m diff">Differs</td>' : '<td class="m">Not compared</td>';
  return `<div class="box match"><h4>How close the built head is to the reference</h4><p id="mverdict" class="verdict">${esc(verdict(p, null))}</p>
    <table class="t"><tr><th></th><th>In the reference photos</th><th>What the code built</th><th></th></tr>
    ${p.match.map(r => `<tr><td>${esc(r.what)}</td><td>${esc(r.want)}</td><td>${esc(r.got)}${r.note ? `<small>${esc(r.note)}</small>` : ''}</td>${mark(r)}</tr>`).join('')}
    <tr id="mshape"><td>Face shape in 3D</td><td>the person's head</td><td>Measuring…</td><td class="m"></td></tr></table>
    <p class="hint">The reference column is the scene the photos were rendered from. The model never sees these numbers, only the photos.</p></div>`;
}
function verdict(p, g) {
  const rows = p.match || [], same = rows.filter(r => r.same === true), diff = rows.filter(r => r.same === false), low = s => s[0].toLowerCase() + s.slice(1);
  let t = `Of ${same.length + diff.length} things compared, ${same.length} match the reference${same.length ? ' (' + same.map(r => low(r.what)).join(', ') + ')' : ''}${diff.length ? ' and ' + diff.length + ' do not (' + diff.map(r => low(r.what)).join(', ') + ')' : ''}.`;
  if (g) t += ` In 3D the built face is ${fmt(g.end.mid, 1)} mm from the person's at a typical point; the neutral start was ${fmt(g.start.mid, 1)} mm, so the code ended ${gapWord(g)} the person than it started.`;
  return t;
}
async function fillMatch(ep) {
  if (!ep.plain || !ep.plain.match) return; const g = await shapeGaps(ep), row = $('mshape'); if (S.ep !== ep || !row) return;
  if (!g) { row.children[2].textContent = 'The 3D shapes of this example are not built yet.'; return; }
  const w = gapWord(g);
  row.children[2].innerHTML = `${fmt(g.end.mid, 1)} mm away at a typical point (95% within ${fmt(g.end.p95, 1)} mm)<small>The neutral start was ${fmt(g.start.mid, 1)} mm away (95% within ${fmt(g.start.p95, 1)} mm). Heads lined up first; rebuilt in this browser, not an official measurement.</small>`;
  row.children[3].className = 'm ' + (w === 'closer to' ? 'same' : 'diff'); row.children[3].textContent = w === 'closer to' ? 'Closer than the start' : w === 'further from' ? 'Further than the start' : 'No closer than the start';
  $('mverdict').textContent = verdict(ep.plain, g);
}
function setStep(i, scroll) {
  const steps = [...document.querySelectorAll('#story .step')]; if (!steps.length) { updateStage(); return; }
  i = Math.max(0, Math.min(steps.length - 1, i)); S.step = i;
  steps.forEach((s, k) => s.classList.toggle('sel', k === i));
  if (scroll) { const y = steps[i].getBoundingClientRect().top + window.scrollY - 130; spyOff = performance.now() + 250; window.scrollTo(0, y); }
  updateStage();
}
let spyOff = 0, spyT = 0;
window.addEventListener('scroll', () => { if (S.view !== 'example' || S.mode !== 'story' || spyT) return; spyT = requestAnimationFrame(() => { spyT = 0; if (performance.now() < spyOff) return;
  const steps = document.querySelectorAll('#story .step'); let pick = 0; steps.forEach((s, k) => { if (s.getBoundingClientRect().top < innerHeight * 0.42) pick = k; });
  if (steps.length && pick !== S.step) { S.step = pick; steps.forEach((s, k) => s.classList.toggle('sel', k === pick)); updateStage(); } }); }, { passive: true });
function curPic() { const ep = S.ep, last = ep.steps.length - 1, fin = S.pics.find(x => x.kind === 'final'); let cur = null;
  for (const x of S.pics) if (x.kind === 'render' && x.step <= S.step) cur = x;
  if (fin && (S.step >= last || !S.pics.some(x => x.kind === 'render'))) cur = fin; return cur; }
function updateStage() {
  const ep = S.ep; if (!ep) return; const p = ep.plain || {}, refs = S.pics.filter(x => x.kind === 'ref' || x.kind === 'scene'), L = refs[Math.min(S.refIx, refs.length - 1)];
  let R = curPic(), early = false; const firstRen = S.pics.find(x => x.kind === 'render');
  if (!R && firstRen && refs.length > 1) { R = refs.find(x => x !== L); early = true; }
  const put = (img, tag, msg, x, none) => { if (x) { if (img.dataset.u !== x.url) { img.dataset.u = x.url; img.src = x.url; } img.hidden = false; tag.textContent = x.label; tag.hidden = false; msg.textContent = ''; } else { img.hidden = true; img.removeAttribute('src'); img.dataset.u = ''; tag.hidden = true; msg.textContent = none; } };
  put($('imgL'), $('tagL'), $('msgL'), L, 'No scene photo was staged for this person.');
  put($('imgR'), $('tagR'), $('msgR'), R, ep.summary.has_record ? 'Nothing to look at yet. Up to this step the model has rendered no picture that it looked at.' : 'This attempt wrote no example, so there is no render.');
  $('stfault').hidden = !p.fault;
  const ar = p.areas || [], lookOnly = ar.length && ar.every(a => a === 'camera' || a === 'light' || a === 'env');
  $('stnote').textContent = S.st !== 'side' ? '' : p.kind === 'small'
    ? (lookOnly ? 'This run stored no picture of the change itself. Left: the scene before the edit, which the model is not shown. Right: a standard studio shot taken afterwards with its own light and camera, so a camera or lighting change cannot be seen in it.'
      : ar.includes('face') ? 'Left: the scene before the edit, which the model is not shown. Right: a standard studio shot taken after it, in different light. To see the change of shape itself, open "3D shape".'
      : 'Left: the scene before the edit, which the model is not shown. Right: a standard studio shot taken after it. The light differs between the two, so they show the change only roughly.')
    : early ? `Two of the reference photos the model was given. It has not looked at a render of its own yet; the first one comes at step ${firstRen.step + 1}. Scroll the story and the right picture follows.`
    : R && R.kind === 'final' ? 'Left: a reference photo the model was given. Right: the standard check shot taken after submitting, in plain studio light. The model never sees it.'
    : 'Left: a reference photo the model was given. Right: the newest picture the model has looked at by the selected step. Scroll the story and it follows.';
  document.querySelectorAll('#film button').forEach(b => { const x = S.pics[+b.dataset.k]; b.classList.toggle('on', x === L || x === R); });
  const stp = ep.steps[Math.min(S.step, ep.steps.length - 1)] || {}, net = stp.net || [], undone = stp.undone || [], so = $('sofar');
  const say = e => `${esc(e.what)}${e.value ? ' <b>' + esc(e.value) + '</b>' : ''}${e.n > 1 && e.area === 'face' ? ' (' + e.n + ' moves added up)' : ''}`;
  const areas = [...new Set(net.map(e => e.area))].sort((a, b) => (AREA_ORDER.indexOf(a) + 99) % 99 - (AREA_ORDER.indexOf(b) + 99) % 99);
  so.hidden = S.st !== 'side' || (!net.length && !undone.length);
  so.innerHTML = `<h4>What the code has changed, after step ${S.step + 1}</h4>${net.length ? `<dl>${areas.map(a => `<dt>${esc(areaName(a))}</dt><dd>${net.filter(e => e.area === a).map(say).join(', ')}</dd>`).join('')}</dl>` : '<p>Nothing is in force.</p>'}${undone.length ? `<p class="undone">Taken back at this step: ${undone.map(say).join(', ')}.</p>` : ''}${p.replay_why ? `<p class="undone">This list may be incomplete: ${esc(p.replay_why)}.</p>` : ''}`;
}
function buildFilm() { $('film').innerHTML = S.pics.map((x, k) => `<button data-k="${k}" title="${esc(x.label)}"><img loading="lazy" alt="" src="${mThumb(x.url).replace('/thumb/m/', '/thumb/s/')}"><span>${esc(x.label.replace('Reference: ', '').replace('Render, ', ''))}</span></button>`).join(''); }
$('film').addEventListener('click', ev => { const b = ev.target.closest('button'); if (!b) return; const x = S.pics[+b.dataset.k];
  if (x.kind === 'ref' || x.kind === 'scene') { S.refIx = S.pics.filter(y => y.kind === 'ref' || y.kind === 'scene').indexOf(x); updateStage(); }
  else setStep(x.kind === 'final' ? S.ep.steps.length - 1 : x.step, S.mode === 'story'); if (S.st !== 'side') setStage('side'); });
$('story').addEventListener('click', ev => { const pic = ev.target.closest('[data-pic]'), st = ev.target.closest('.step');
  if (pic) { const x = S.pics.find(y => y.url === pic.dataset.pic); if (x && (x.kind === 'ref' || x.kind === 'scene')) { S.refIx = S.pics.filter(y => y.kind === 'ref' || y.kind === 'scene').indexOf(x); } if (st) setStep(+st.dataset.i, false); if (S.st !== 'side') setStage('side'); updateStage(); return; }
  if (st && !ev.target.closest('pre, summary, a, button') && !String(getSelection())) setStep(+st.dataset.i, false); });
function setStage(m, quiet) { S.st = m; for (const k of ['side', 'slider', 'three']) $('st-' + k).hidden = k !== m;
  document.querySelectorAll('#stmode button').forEach(b => b.classList.toggle('on', b.dataset.st === m)); $('film').hidden = m !== 'side';
  G.active = m === 'three'; if (m === 'three') update3D(); if (m === 'slider') drawSlider(); if (!quiet) updateStage(); }
$('stmode').addEventListener('click', ev => { const b = ev.target.closest('button'); if (b) setStage(b.dataset.st); });
$('exmode').addEventListener('click', ev => { const b = ev.target.closest('button'); if (b && S.eid) { history.replaceState(null, '', '#/e/' + S.eid + (b.dataset.mode === 'raw' ? '/raw' : '')); openExample(S.eid, b.dataset.mode); if (b.dataset.mode === 'story') setStep(S.step, false); } });

/* ---- slider */
function buildSlider() {
  const ims = S.pics, ctl = $('slctl');
  if (ims.length < 2) { $('slider').style.visibility = 'hidden'; ctl.textContent = ims.length ? 'This example has one picture only, so there is nothing to compare.' : 'This example has no picture.'; ctl._p = []; return; }
  $('slider').style.visibility = 'visible';
  const rens = ims.filter(i => i.kind === 'render'), fin = ims.find(i => i.kind === 'final'), ref = ims.find(i => i.kind === 'ref' || i.kind === 'scene'), ix = im => ims.indexOf(im), presets = [];
  if (ref && rens.length) presets.push(['Reference and last render', ix(ref), ix(rens[rens.length - 1])]);
  if (rens.length > 1) presets.push(['First and last render', ix(rens[0]), ix(rens[rens.length - 1])]);
  if (ref && fin) presets.push([ref.kind === 'scene' ? 'Starting scene and check shot' : 'Reference and check shot', ix(ref), ix(fin)]);
  if (rens.length && fin) presets.push(['Last render and check shot', ix(rens[rens.length - 1]), ix(fin)]);
  if (!presets.length) presets.push(['First two pictures', 0, 1]);
  if (!S.sl.set) { S.sl.a = presets[0][1]; S.sl.b = presets[0][2]; S.sl.x = 50; }
  ctl.innerHTML = `<span class="seg">${presets.map((p, k) => `<button data-pre="${k}" class="${p[1] === S.sl.a && p[2] === S.sl.b ? 'on' : ''}">${esc(p[0])}</button>`).join('')}</span><span>Drag the yellow line.</span>`;
  ctl._p = presets; ctl._weak = presets[0][0] === 'First two pictures'; drawSlider();
}
function drawSlider() { const a = S.pics[S.sl.a], b = S.pics[S.sl.b]; if (!a || !b) return;
  if ($('slA').dataset.u !== a.url) { $('slA').dataset.u = a.url; $('slA').src = a.url; } if ($('slB').dataset.u !== b.url) { $('slB').dataset.u = b.url; $('slB').src = b.url; }
  $('slAt').textContent = a.label; $('slBt').textContent = b.label; $('slA').style.clipPath = `inset(0 ${100 - S.sl.x}% 0 0)`; $('slH').style.left = S.sl.x + '%'; }
$('slctl').addEventListener('click', ev => { const b = ev.target.closest('[data-pre]'); if (!b) return; const p = $('slctl')._p[+b.dataset.pre]; S.sl.a = p[1]; S.sl.b = p[2]; S.sl.set = true; buildSlider(); });
(() => { const el = $('slider'); let down = false; const mv = ev => { const r = el.getBoundingClientRect(); S.sl.x = Math.max(0, Math.min(100, (ev.clientX - r.left) / r.width * 100)); drawSlider(); };
  el.addEventListener('pointerdown', ev => { down = true; el.setPointerCapture(ev.pointerId); mv(ev); }); el.addEventListener('pointermove', ev => down && mv(ev)); el.addEventListener('pointerup', () => down = false); el.addEventListener('pointercancel', () => down = false); })();

/* ---- 3D shape: plain WebGL, no library. A viewer's rebuild of the head from the stored face: a look, not a measure. */
const RAMP = [[.7, .7, .7], [.74, .66, .36], [1, .84, .04], [1, .35, .28]];      /* same grey as the plain head, then gold, yellow, red */
const FLAB = { start: 'Start', final: 'After the code', target: 'Person to match' };
const VS = 'attribute vec3 p,n,c;uniform mat4 mvp;uniform mat4 view;varying vec3 vn,vc;void main(){gl_Position=mvp*vec4(p,1.);vn=mat3(view)*n;vc=c;}', FS = 'precision mediump float;varying vec3 vn,vc;void main(){vec3 N=normalize(vn);float d=max(dot(N,normalize(vec3(.35,.45,.82))),0.);float f=max(dot(N,normalize(vec3(-.6,.1,.5))),0.);float rim=pow(1.-max(N.z,0.),3.);vec3 col=vc*(.26+.74*d+.18*f)+vec3(.9,.9,.9)*rim*.12;gl_FragColor=vec4(col,1.);}';
/* where a head sits: the middle of its face region and how big it is */
function frameOf(pos, mask) { const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < mask.length; i++) if (mask[i]) for (let k = 0; k < 3; k++) { const v = pos[i * 3 + k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
  return { centre: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2 - 1.5, (lo[2] + hi[2]) / 2 - 4], rad: Math.max(hi[0] - lo[0], hi[1] - lo[1]) * .62 }; }
/* Still pictures of a head for What varies: one hidden WebGL canvas, drawn and then copied into ordinary canvases,
   so a page of twenty heads costs one graphics context. */
const Snap = { gl: undefined,
  init() { if (this.gl !== undefined) return !!this.gl; const cv = this.cv = document.createElement('canvas'), gl = cv.getContext('webgl', { antialias: true, preserveDrawingBuffer: true }); this.gl = gl || null; if (!gl) return false;
    const sh = (t, src) => { const o = gl.createShader(t); gl.shaderSource(o, src); gl.compileShader(o); return o; }, pr = this.pr = gl.createProgram();
    gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(pr); gl.useProgram(pr); this.buf = {};
    for (const a of ['p', 'n', 'c']) { this.buf[a] = gl.createBuffer(); const loc = gl.getAttribLocation(pr, a); gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[a]); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0); }
    const T = G.topo.tris, seen = new Set(), ed = []; for (let i = 0; i < T.length; i += 3) for (const [a, b] of [[T[i], T[i + 1]], [T[i + 1], T[i + 2]], [T[i + 2], T[i]]]) { const k = a < b ? a * 65536 + b : b * 65536 + a; if (!seen.has(k)) { seen.add(k); ed.push(a, b); } }
    this.nEdge = ed.length; this.tri = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.tri); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, T, gl.STATIC_DRAW);
    this.edge = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.edge); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(ed), gl.STATIC_DRAW);
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.CULL_FACE); gl.clearColor(0, 0, 0, 0); return true; },
  /* to: a <canvas>; mesh {pos, nrm}; col: a colour per point, or null for plain grey; o {yaw, pitch, zoom, up, wire} */
  draw(to, mesh, col, o = {}) { if (!this.init()) return false; const gl = this.gl, w = to.width, h = to.height, n = mesh.pos.length;
    if (this.cv.width !== w || this.cv.height !== h) { this.cv.width = w; this.cv.height = h; } gl.viewport(0, 0, w, h); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!col) { col = this.grey && this.grey.length === n ? this.grey : (this.grey = new Float32Array(n).fill(o.wire ? .9 : .7)); if (col[0] !== (o.wire ? .9 : .7)) col.fill(o.wire ? .9 : .7); }
    for (const [k, v] of [['p', mesh.pos], ['n', mesh.nrm], ['c', col]]) { gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[k]); gl.bufferData(gl.ARRAY_BUFFER, v, gl.DYNAMIC_DRAW); }
    const fr = frameOf(mesh.pos, G.topo.mask), C = [fr.centre[0], fr.centre[1] + (o.up || 0) * fr.rad, fr.centre[2]], dist = fr.rad * 3.6 / (o.zoom || 1), yaw = o.yaw ?? .45, pitch = o.pitch ?? .06;
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), R = [cy, sp * sy, -cp * sy, 0, 0, cp, sp, 0, sy, -sp * cy, cp * cy, 0, 0, 0, 0, 1];
    R[12] = -(R[0] * C[0] + R[4] * C[1] + R[8] * C[2]); R[13] = -(R[1] * C[0] + R[5] * C[1] + R[9] * C[2]); R[14] = -(R[2] * C[0] + R[6] * C[1] + R[10] * C[2]) - dist;
    const f = 1 / Math.tan(28 * Math.PI / 360), nr = dist * .2, far = dist * 3, P = [f / (w / h), 0, 0, 0, 0, f, 0, 0, 0, 0, (far + nr) / (nr - far), -1, 0, 0, 2 * far * nr / (nr - far), 0], M = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) M[c * 4 + r] = P[r] * R[c * 4] + P[4 + r] * R[c * 4 + 1] + P[8 + r] * R[c * 4 + 2] + P[12 + r] * R[c * 4 + 3];
    gl.uniformMatrix4fv(gl.getUniformLocation(this.pr, 'mvp'), false, M); gl.uniformMatrix4fv(gl.getUniformLocation(this.pr, 'view'), false, new Float32Array(R));
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.tri);
    if (o.wire) { /* fill the depth only, a little pushed back, then draw the edges: the far side of the head stays hidden */
      gl.colorMask(false, false, false, false); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1); gl.drawElements(gl.TRIANGLES, G.topo.t * 3, gl.UNSIGNED_SHORT, 0);
      gl.colorMask(true, true, true, true); gl.disable(gl.POLYGON_OFFSET_FILL); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.edge); gl.drawElements(gl.LINES, this.nEdge, gl.UNSIGNED_SHORT, 0); }
    else gl.drawElements(gl.TRIANGLES, G.topo.t * 3, gl.UNSIGNED_SHORT, 0);
    const c2 = to.getContext('2d'); c2.clearRect(0, 0, w, h); c2.drawImage(this.cv, 0, 0); return true; } };
const G = { gl: null, topo: null, meshes: new Map(), cur: null, from: null, t0: 0, yaw: .45, pitch: .08, dist: 0, centre: [0, 0, 0], rad: 10, active: false,
  async topology() { if (this.topo) return this.topo; const r = await fetch('/mesh/topology'); if (!r.ok) throw new Error('no topology'); const b = await r.arrayBuffer(), dv = new DataView(b);
    const n = dv.getUint32(8, true), t = dv.getUint32(12, true), pinned = dv.getUint32(16, true), tris = new Uint16Array(b, 20, t * 3); let off = 20 + t * 6; off += (4 - off % 4) % 4;
    return this.topo = { n, t, pinned, tris, mask: new Uint8Array(b, off, n) }; },
  async mesh(key) { if (this.meshes.has(key)) return this.meshes.get(key); const r = await fetch('/mesh/' + key); if (!r.ok) throw new Error('no mesh'); const b = await r.arrayBuffer();
    const pos = new Float32Array(b, 12, new DataView(b).getUint32(8, true) * 3), m = { pos, nrm: this.normals(pos) }; this.meshes.set(key, m); return m; },
  normals(p) { const T = this.topo.tris, n = new Float32Array(p.length);
    for (let i = 0; i < T.length; i += 3) { const a = T[i] * 3, b = T[i + 1] * 3, c = T[i + 2] * 3, ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx; n[a] += x; n[a + 1] += y; n[a + 2] += z; n[b] += x; n[b + 1] += y; n[b + 2] += z; n[c] += x; n[c + 1] += y; n[c + 2] += z; }
    for (let i = 0; i < n.length; i += 3) { const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1; n[i] /= l; n[i + 1] /= l; n[i + 2] /= l; } return n; },
  init() { if (this.gl) return true; const cv = $('gl'), gl = cv.getContext('webgl', { antialias: true, preserveDrawingBuffer: true }); if (!gl) return false; this.gl = gl;
    const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); return o; }, pr = gl.createProgram();
    gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(pr); gl.useProgram(pr); this.pr = pr; this.buf = {};
    for (const a of ['p', 'n', 'c']) { this.buf[a] = gl.createBuffer(); const loc = gl.getAttribLocation(pr, a); gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[a]); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0); }
    this.ix = gl.createBuffer(); gl.enable(gl.DEPTH_TEST); gl.enable(gl.CULL_FACE); gl.clearColor(0, 0, 0, 0);
    let down = null; cv.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
    cv.addEventListener('pointermove', e => { if (!down) return; this.yaw += (e.clientX - down[0]) * .008; this.pitch = Math.max(-1.3, Math.min(1.3, this.pitch + (e.clientY - down[1]) * .008)); down = [e.clientX, e.clientY]; this.draw(); });
    cv.addEventListener('pointerup', () => down = null); cv.addEventListener('pointercancel', () => down = null);
    cv.addEventListener('wheel', e => { e.preventDefault(); this.dist = Math.max(this.rad * 1.2, Math.min(this.rad * 9, this.dist * Math.exp(e.deltaY * .0012))); this.draw(); }, { passive: false });
    cv.addEventListener('dblclick', () => { this.yaw = .45; this.pitch = .08; this.dist = this.rad * 3.6; this.draw(); });
    new ResizeObserver(() => this.draw()).observe(cv); return true; },
  frame(pos) { const m = this.topo.mask; let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < m.length; i++) if (m[i]) for (let k = 0; k < 3; k++) { const v = pos[i * 3 + k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
    this.centre = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2 - 1.5, (lo[2] + hi[2]) / 2 - 4]; this.rad = Math.max(hi[0] - lo[0], hi[1] - lo[1]) * .62; if (!this.dist) this.dist = this.rad * 3.6; },
  colours(a, b, max) { const n = this.topo.n, m = this.topo.mask, c = new Float32Array(n * 3), d = b ? new Float32Array(n) : null; let stats = null;
    if (b) { const arr = []; let mx = 0, sum = 0; for (let i = 0; i < n; i++) { const v = 10 * Math.hypot(a[i * 3] - b[i * 3], a[i * 3 + 1] - b[i * 3 + 1], a[i * 3 + 2] - b[i * 3 + 2]); d[i] = v; if (m[i]) { arr.push(v); sum += v; if (v > mx) mx = v; } }
      arr.sort((x, y) => x - y); const q = (arr.length - 1) * .95, f = Math.floor(q), p95 = arr[f] + (arr[Math.min(f + 1, arr.length - 1)] - arr[f]) * (q - f); stats = { p95, max: mx, mean: sum / arr.length };
      if (!max) max = SCALES.find(v => v >= p95 * 1.15) || 50; }
    for (let i = 0; i < n; i++) { let r = .7, g = .7, bl = .7; if (d) { const t = Math.min(1, d[i] / max) * 3, k = Math.min(2, Math.floor(t)), u = t - k, A = RAMP[k], B = RAMP[k + 1]; r = A[0] + (B[0] - A[0]) * u; g = A[1] + (B[1] - A[1]) * u; bl = A[2] + (B[2] - A[2]) * u; }
      const dim = m[i] ? 1 : (d ? .7 : .82); c[i * 3] = r * dim; c[i * 3 + 1] = g * dim; c[i * 3 + 2] = bl * dim; }
    return { c, stats, max }; },
  show(mesh, col) { this.from = this.cur && this.cur.pos.length === mesh.pos.length ? { pos: this.live || this.cur.pos, nrm: this.liveN || this.cur.nrm, col: this.liveC || this.cur.col } : null; this.cur = { pos: mesh.pos, nrm: mesh.nrm, col }; this.t0 = performance.now(); this.anim(); },
  anim() { if (this.raf) cancelAnimationFrame(this.raf); const step = () => { const t = Math.min(1, (performance.now() - this.t0) / 480), e = t < .5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2, c = this.cur, f = this.from;
      if (f && t < 1) { const n = c.pos.length, P = new Float32Array(n), N = new Float32Array(n), C = new Float32Array(n); for (let i = 0; i < n; i++) { P[i] = f.pos[i] + (c.pos[i] - f.pos[i]) * e; N[i] = f.nrm[i] + (c.nrm[i] - f.nrm[i]) * e; C[i] = f.col[i] + (c.col[i] - f.col[i]) * e; }
        this.live = P; this.liveN = N; this.liveC = C; this.upload(P, N, C); this.raf = requestAnimationFrame(step); }
      else { this.live = this.liveN = this.liveC = null; this.upload(c.pos, c.nrm, c.col); this.raf = 0; } this.draw(); }; step(); },
  upload(p, n, c) { const gl = this.gl; for (const [k, v] of [['p', p], ['n', n], ['c', c]]) { gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[k]); gl.bufferData(gl.ARRAY_BUFFER, v, gl.DYNAMIC_DRAW); }
    if (!this.ixSet) { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ix); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.topo.tris, gl.STATIC_DRAW); this.ixSet = true; } },
  draw() { const gl = this.gl; if (!gl || !this.cur || !this.active) return; const cv = $('gl'), dpr = Math.min(2, devicePixelRatio || 1), w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr); if (!w || !h) return;
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; } gl.viewport(0, 0, w, h); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch), C = this.centre;
    const R = [cy, sp * sy, -cp * sy, 0, 0, cp, sp, 0, sy, -sp * cy, cp * cy, 0, 0, 0, 0, 1];
    R[12] = -(R[0] * C[0] + R[4] * C[1] + R[8] * C[2]); R[13] = -(R[1] * C[0] + R[5] * C[1] + R[9] * C[2]); R[14] = -(R[2] * C[0] + R[6] * C[1] + R[10] * C[2]) - this.dist;
    const f = 1 / Math.tan(28 * Math.PI / 360), nr = this.dist * .2, fr = this.dist * 3, P = [f / (w / h), 0, 0, 0, 0, f, 0, 0, 0, 0, (fr + nr) / (nr - fr), -1, 0, 0, 2 * fr * nr / (nr - fr), 0], M = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) M[c * 4 + r] = P[r] * R[c * 4] + P[4 + r] * R[c * 4 + 1] + P[8 + r] * R[c * 4 + 2] + P[12 + r] * R[c * 4 + 3];
    gl.uniformMatrix4fv(gl.getUniformLocation(this.pr, 'mvp'), false, M); gl.uniformMatrix4fv(gl.getUniformLocation(this.pr, 'view'), false, new Float32Array(R));
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ix); gl.drawElements(gl.TRIANGLES, this.topo.t * 3, gl.UNSIGNED_SHORT, 0); } };
/* Slide and turn head B onto head A so that their face regions overlap best (least squares, Horn's method), and
   return B's points in A's place. Without this a whole-head shift of a few millimetres hides the shape. */
function lineUp(A, B, mask) {
  let n = 0; const ca = [0, 0, 0], cb = [0, 0, 0];
  for (let i = 0; i < mask.length; i++) if (mask[i]) { n++; for (let k = 0; k < 3; k++) { ca[k] += A[i * 3 + k]; cb[k] += B[i * 3 + k]; } }
  if (!n) return B; for (let k = 0; k < 3; k++) { ca[k] /= n; cb[k] /= n; }
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < mask.length; i++) if (mask[i]) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) M[r][c] += (B[i * 3 + r] - cb[r]) * (A[i * 3 + c] - ca[c]);
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = M;
  const N = [[xx + yy + zz, yz - zy, zx - xz, xy - yx], [yz - zy, xx - yy - zz, xy + yx, zx + xz], [zx - xz, xy + yx, -xx + yy - zz, yz + zy], [xy - yx, zx + xz, yz + zy, -xx - yy + zz]];
  let sh = 0; for (const r of N) for (const v of r) sh += Math.abs(v); let q = [1, 0, 0, 0];
  for (let it = 0; it < 200; it++) { const p = [0, 0, 0, 0]; for (let r = 0; r < 4; r++) { for (let c = 0; c < 4; c++) p[r] += N[r][c] * q[c]; p[r] += sh * q[r]; } const l = Math.hypot(...p) || 1; q = p.map(v => v / l); }
  const [w, x, y, z] = q, R = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]];
  const out = new Float32Array(B.length);
  for (let i = 0; i < B.length; i += 3) { const bx = B[i] - cb[0], by = B[i + 1] - cb[1], bz = B[i + 2] - cb[2]; for (let r = 0; r < 3; r++) out[i + r] = R[r][0] * bx + R[r][1] * by + R[r][2] * bz + ca[r]; }
  return out;
}
/* How far apart two heads are over the face region, in mm, after lining them up: {mid, p95, max}. */
function gapOf(A, B, mask, align) { const Bl = align ? lineUp(A, B, mask) : B, d = [];
  for (let i = 0; i < mask.length; i++) if (mask[i]) d.push(10 * Math.hypot(A[i * 3] - Bl[i * 3], A[i * 3 + 1] - Bl[i * 3 + 1], A[i * 3 + 2] - Bl[i * 3 + 2]));
  d.sort((a, b) => a - b); const at = f => { const q = (d.length - 1) * f, lo = Math.floor(q); return d[lo] + (d[Math.min(lo + 1, d.length - 1)] - d[lo]) * (q - lo); };
  return { mid: at(.5), p95: at(.95), max: d[d.length - 1], lined: Bl }; }
/* For a full build: the neutral start and the built head, each against the person. Cached on the example. */
async function shapeGaps(ep) {
  if (ep._gaps !== undefined) return ep._gaps; const fc = ep.faces || {}, ok = k => fc[k] && fc[k].key && fc[k].ready;
  if (!ok('start') || !ok('target') || !ok('final')) return ep._gaps = null;
  try { const topo = await G.topology(), [s, t, f] = await Promise.all(['start', 'target', 'final'].map(k => G.mesh(fc[k].key)));
    return ep._gaps = { start: gapOf(t.pos, s.pos, topo.mask, true), end: gapOf(t.pos, f.pos, topo.mask, true) }; } catch (e) { return ep._gaps = null; } }
const gapWord = g => g.end.mid < g.start.mid * .9 ? 'closer to' : g.end.mid > g.start.mid * 1.1 ? 'further from' : 'about as far from';
const FACES = ['start', 'final', 'target'], SCALES = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50];
function build3D() {
  const fc = S.ep.faces || {}, p = S.ep.plain || {}, ok = k => fc[k] && fc[k].key && fc[k].ready;
  if (!ok(S.gl.show)) S.gl.show = FACES.find(ok) || 'start';
  const same = k => ok(k) && ok(S.gl.show) && fc[k].key === fc[S.gl.show].key;
  if (S.gl.cmp !== 'none' && (!ok(S.gl.cmp) || same(S.gl.cmp))) S.gl.cmp = 'none';
  const why = k => !fc[k] ? 'there is no such head for this example' : fc[k].why ? (k === 'target' && p.kind !== 'full' ? 'a single edit has no person to match' : !S.ep.summary.has_record ? 'this attempt wrote no example' : fc[k].why) : fc[k].ready ? '' : 'its 3D shape is still being built and appears within a minute';
  const off = (name, k) => k !== 'none' && (!ok(k) || (name === 'cmp' && same(k)));
  const seg = (name, val, items) => `<span class="seg">${items.map(k => `<button data-${name}="${k}" class="${val === k ? 'on' : ''}" ${off(name, k) ? 'disabled' : ''}>${k === 'none' ? 'Off' : FLAB[k]}</button>`).join('')}</span>`;
  const notes = FACES.filter(k => !ok(k)).map(k => `"${FLAB[k]}" is off: ${why(k)}.`);
  if (ok('start') && ok('final') && fc.start.key === fc.final.key) notes.push('The code did not change the face shape here, so "Start" and "After the code" are the same head.');
  $('glctl').innerHTML = `<span>Show</span>${seg('show', S.gl.show, FACES)}<span>Colour by distance to</span>${seg('cmp', S.gl.cmp, ['none', ...FACES])}${notes.length ? `<p class="glwhy">${notes.map(esc).join(' ')}</p>` : ''}`;
  if (S.st === 'three') update3D();
}
async function update3D() {
  if (!G.active || !S.ep) return; const seq = G.seq = (G.seq || 0) + 1, ep = S.ep, fc = ep.faces || {}, eid = S.eid, a = fc[S.gl.show], b = S.gl.cmp !== 'none' ? fc[S.gl.cmp] : null, msg = $('glmsg'), read = $('glread');
  const off = t => { msg.textContent = t; read.hidden = $('glramp').hidden = true; G.cur = null; if (G.gl) G.gl.clear(G.gl.COLOR_BUFFER_BIT | G.gl.DEPTH_BUFFER_BIT); };
  $('stnote').textContent = 'The head rebuilt in your browser from the stored face shape. Drag to turn, scroll to zoom, double-click to reset. A look, not an official measurement.';
  if (!a || !a.key) return off('No 3D shape for this example' + (a && a.why ? ': ' + a.why + '.' : '.'));
  if (!a.ready) return off('The 3D shape of this example is still being built. It appears within a minute; open the example again then.');
  if (!G.init()) return off('This browser has no WebGL, so the 3D view is off.');
  try { await G.topology(); const ma = await G.mesh(a.key), mb = b && b.key && b.ready ? await G.mesh(b.key) : null; if (eid !== S.eid || seq !== G.seq) return;
    if (!G.cur || G._eid !== eid) { G.frame(ma.pos); G._eid = eid; }
    /* two different people are lined up first (their heads do not sit in the same place); one head before and after an
       edit is not, so the picture shows exactly what the edit moved */
    const two = S.gl.show === 'target' || S.gl.cmp === 'target', gap = mb ? gapOf(ma.pos, mb.pos, G.topo.mask, two) : null;
    let g = null, max = S.gl.max; if (mb && two && ep.plain && ep.plain.kind === 'full') { g = await shapeGaps(ep); if (eid !== S.eid || seq !== G.seq) return; }
    if (g && !max) max = SCALES.find(v => v >= Math.max(g.start.p95, g.end.p95) * 1.15) || 50;      /* one scale for start and result */
    const col = G.colours(ma.pos, gap && gap.lined, max); msg.textContent = ''; G.show(ma, col.c);
    $('glramp').hidden = !mb; read.hidden = false;
    if (mb) { $('glmax').textContent = `grey: the same · red: ${col.max} mm or more apart`;
      const more = g ? ` The neutral start is ${fmt(g.start.mid, 1)} mm from the person at a typical point and the built head ${fmt(g.end.mid, 1)} mm: the code ended <b>${gapWord(g)}</b> the person than it started.` : '';
      read.innerHTML = two
        ? `<b class="num">${fmt(gap.mid, 1)} mm apart at a typical point of the face</b> <span>${esc(FLAB[S.gl.show])} against ${esc(FLAB[S.gl.cmp].toLowerCase())}. 95% of the face is within ${fmt(gap.p95, 1)} mm; the largest gap is ${fmt(gap.max, 1)} mm. The two heads are lined up first, so a shift of the whole head does not count.${more}</span>`
        : `<b class="num">${gap.max < 0.05 ? 'Nothing moved' : `The surface moved up to ${fmt(gap.max, 1)} mm`}</b> <span>${esc(FLAB[S.gl.show])} against ${esc(FLAB[S.gl.cmp].toLowerCase())}. ${gap.mid < 0.05 ? 'Most of the face did not move at all' : `A typical point of the face moved ${fmt(gap.mid, 1)} mm`}; 95% of it moved less than ${fmt(gap.p95, 1)} mm. Same head before and after, so nothing is lined up: the colour shows what the code moved.${more}</span>`; }
    else read.innerHTML = `<b>${esc(FLAB[S.gl.show])}</b> <span>${a.sums && Object.keys(a.sums).length ? 'The code moved: ' + Object.entries(a.sums).map(([k, v]) => esc(words(k)) + ' ' + (v > 0 ? '+' : '') + fmt(v) + ' mm').join(', ') + '.' : 'Pick a head under "Colour by distance to" to see where two heads differ.'}</span>`;
  } catch (e) { off('The 3D shape could not be loaded.'); }
}
$('glctl').addEventListener('click', ev => { const b = ev.target.closest('button'); if (!b || b.disabled) return; if (b.dataset.show) S.gl.show = b.dataset.show; if (b.dataset.cmp) S.gl.cmp = b.dataset.cmp; build3D(); });

/* ------------------------------------------------------------------ keyboard */
document.addEventListener('keydown', ev => {
  const inField = /INPUT|SELECT|TEXTAREA/.test(ev.target.tagName);
  if (ev.key === 'Escape') { if (inField) { ev.target.blur(); return; } if (S.view === 'example') return go(facesHash()); if (S.view === 'faces' && (S.f.q || S.f.group || S.f.status || Object.keys(S.f.facets).length)) return go('#/'); }
  if (inField || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  if (S.view === 'faces') {
    const cols = getComputedStyle($('grid')).gridTemplateColumns.split(' ').length || 1, k = ev.key;
    if (k === '/') $('q').focus();
    else if (k === 'ArrowRight' || k === 'l') selTile(S.sel + 1, true); else if (k === 'ArrowLeft' || k === 'h') selTile(S.sel - 1, true);
    else if (k === 'ArrowDown' || k === 'j') selTile(S.sel < 0 ? 0 : S.sel + cols, true); else if (k === 'ArrowUp' || k === 'k') selTile(S.sel - cols, true);
    else if (k === 'Home') selTile(0, true); else if (k === 'End') selTile(1e9, true);
    else if (k === 'Enter' && S.list[S.sel]) { S.facesY = window.scrollY; go('#/e/' + S.list[S.sel].id); }
    else if (k === ' ' && $('grid').children[S.sel]) $('grid').children[S.sel].classList.toggle('flip');
    else return; ev.preventDefault();
  } else if (S.view === 'example' && S.ep) {
    const k = ev.key;
    if (k === ']') $('exnext').click(); else if (k === '[') $('exprev').click();
    else if (k === 'r') $('exmode').querySelector(`[data-mode="${S.mode === 'raw' ? 'story' : 'raw'}"]`).click();
    else if (k === '1') setStage('side'); else if (k === '2') setStage('slider'); else if (k === '3') setStage('three');
    else if (S.mode === 'story' && (k === 'ArrowDown' || k === 'ArrowRight' || k === 'j')) setStep(S.step + 1, true);
    else if (S.mode === 'story' && (k === 'ArrowUp' || k === 'ArrowLeft' || k === 'k')) setStep(S.step - 1, true);
    else return; ev.preventDefault();
  }
});
$('dspick').addEventListener('change', async ev => { S.ds = +ev.target.value; S.sig = ''; S.varies = null; S.ep = null; S.eid = null; S.lastEid = null; S.facesY = 0; $('grid').dataset.key = '';
  await loadGallery(); if (location.hash === '#/') route(); else location.hash = '#/'; ev.target.blur(); });
window.addEventListener('hashchange', () => { if (S.view === 'faces') S.facesY = S.facesY || 0; route(); });

/* ------------------------------------------------------------------ start, and keep fresh while the run writes */
(async () => {
  route();
  await loadGallery(); route();
  setInterval(async () => { if (document.hidden) return; const changed = await loadGallery(); if (!changed) return;
    if (S.view === 'faces') renderFaces(); else if (S.view === 'run') renderRun(); else if (S.view === 'varies') openVaries(); }, 20000);
})();
})();
