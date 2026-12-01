/* Synthetic Data Explorer, the Live page (#/live): what the data run and the training are doing now. It asks this
   server's /api/live every POLL_MS and redraws only the parts whose content changed, so nothing flickers. No library,
   no outside request. sets.js opens and closes it (window.LivePage). */
'use strict';
(() => {
const POLL_MS = 10000;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const int = v => v == null ? '?' : Math.round(v).toLocaleString('en-US');
const fmt = (v, d = 2) => v == null || Number.isNaN(+v) ? '?' : (+v).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const usd = v => v == null ? '?' : 'USD ' + fmt(v, 2);
const pnum = id => String(id || '').replace(/^dev/, '');
const hm = ts => ts == null ? '' : new Date(ts * 1000).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });
const hms = ts => ts == null ? '' : new Date(ts * 1000).toLocaleTimeString('en-GB');
const ago = s => s == null ? '' : s < 5 ? 'just now' : s < 90 ? `${Math.round(s)} s ago` : s < 5400 ? `${Math.round(s / 60)} min ago` : `${(s / 3600).toFixed(1)} h ago`;
const dur = s => { if (s == null) return '?'; const m = Math.round(s / 60); return m < 1 ? 'under a minute' : m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, '0')} min`; };
const share = (a, b) => b ? Math.max(0, Math.min(100, 100 * a / b)) : 0;
const plural = (n, w, ws) => `${int(n)} ${n === 1 ? w : (ws || w + 's')}`;
const words = s => String(s ?? '').replace(/_/g, ' ');

const L = { st: null, at: 0, down: false, timer: null, tick: null, sets: [], html: {}, open: false, problemsOnly: false, seen: new Set(), first: true };
const set = (id, html) => { const el = $(id); if (el && L.html[id] !== html) { el.innerHTML = html; L.html[id] = html; } };
const now = () => L.st ? L.st.now + (Date.now() - L.at) / 1000 : Date.now() / 1000;      /* the server's clock, carried on */

function shell() {
  $('v-live').innerHTML = `<div class="lv">
  <header class="lvnow"><div class="lvsay"><h1 id="lv-say">Reading what the run has written</h1><p class="sub" id="lv-sub"></p><p class="lvbehind" id="lv-behind"></p><p class="lvlast" id="lv-last"></p><p class="lvwhen" id="lv-when"></p></div><aside class="lvmoney" id="lv-money"></aside></header>
  <section class="lvsec" id="lv-run"><div class="lvhead"><h2>Data run</h2><p id="lv-runline"></p></div>
    <div class="lvstages" id="lv-stages"></div>
    <div class="lvpics"><div><h3>Latest finished builds <span id="lv-bn"></span></h3><div id="lv-builds" class="lvgrid"></div><div id="lv-bempty"></div></div>
      <div><h3>Latest photos <span id="lv-pn"></span></h3><div id="lv-photos" class="lvgrid"></div><div id="lv-pempty"></div></div></div>
    <p class="lvheld" id="lv-held"></p>
    <div class="lvcols"><div><div id="lv-blocks"></div><div class="lvlog" id="lv-log"></div></div><div class="lvside" id="lv-side"></div></div>
  </section>
  <section class="lvsec" id="lv-train"></section>
</div>`;
  L.html = {};
}

async function poll() {
  try { const r = await fetch('/api/live' + (L.run ? '?run=' + encodeURIComponent(L.run) : ''), { cache: 'no-store' }); if (!r.ok) throw new Error(r.status); L.st = await r.json(); L.at = Date.now(); L.down = false; }
  catch (e) { L.down = true; }
  if (L.open) render();
  mark();
}
function mark() {                                    /* the Live entry in the header shows the state on every view */
  const a = $('livelink'); if (!a) return; const s = L.st, bad = !!(s && s.alarm) || L.down;
  a.classList.toggle('busy', !!(s && s.busy && !bad)); a.classList.toggle('stale', bad);
  a.title = L.down ? "This page's own server did not answer" : s ? s.sentence : 'Live';
}

function render() {
  const s = L.st; if (!s) { if (L.down) set('lv-say', "This page's own server did not answer."); return; }
  const head = document.querySelector('#v-live .lvnow'); if (head) head.classList.toggle('alarm', !!s.alarm || L.down);
  if (L.down) { set('lv-say', esc(`This page's own server has not answered since ${hm(L.at / 1000)}.`));
    set('lv-sub', esc('Everything on this page is as it was then; the run itself may be going on. The page said then: ' + s.sentence)); }
  else { set('lv-say', esc(s.sentence)); set('lv-sub', esc(s.sub || '')); }
  renderBehind(s); renderWhen(); renderMoney(s); renderRun(s.run, s); renderTrain(s);
  const lv = document.querySelector('#v-live .lv'); if (lv) lv.classList.toggle('trainfirst', s.phase === 'train');
  L.first = false; fillAgo();
}
function fillAgo() { const t = now(); document.querySelectorAll('#v-live [data-ago]').forEach(e => { const w = ago(t - e.dataset.ago); if (e.textContent !== w) e.textContent = w; }); }
const count = n => n === 1 ? 'one machine' : n === 2 ? 'two machines' : n === 3 ? 'three machines' : `${int(n)} machines`;
/* behind plan, and why: from the plan file when it says so, else from the machines that failed before this one */
function renderBehind(s) {
  const r = s.run || {}, b = r.behind, c = r.cost || {}, out = [];
  if (r.started && r.stage !== 'done') {
    if (b) out.push(`Behind plan by about ${dur(b.min * 60)}${b.why ? ': ' + b.why.replace(/[.\s]+$/, '') : ''}.`);
    else if (c.machines_before && c.rented_at && r.first && c.rented_at - r.first > 300) out.push(`Behind: ${count(c.machines_before)} failed and ${c.machines_before === 1 ? 'was' : 'were'} deleted before this one, so the set-up began again ${dur(c.rented_at - r.first)} after the first start.`);
    if (r.late_min != null && Math.abs(r.late_min) >= 5) out.push(`At the measured pace this stage ends ${dur(Math.abs(r.late_min) * 60)} ${r.late_min > 0 ? 'later' : 'earlier'} than planned.`);
  }
  set('lv-behind', out.map(t => `<span>${esc(t)}</span>`).join(''));
  const n = s.phase !== 'train' && r.note; set('lv-last', n ? `<b>The run's last report, ${esc(hm(n.t))}</b> ${esc(n.text)}` : '');
}
function renderWhen() {
  const s = L.st; if (!s) return; const t = now(), a = s.alarm;
  const late = s.last != null ? t - s.last : null, what = s.phase === 'train' ? 'Last word from the training machine' : 'Last report from the data run';
  set('lv-when', (L.down ? `<span class="lvmark down">Page server down: no answer for ${esc(dur((Date.now() - L.at) / 1000))}</span>` : '') +
    (a ? `<span class="lvmark stale">${esc(a.label)}${a.since != null ? ' ' + esc(dur(t - a.since)) : ''}</span>` : '') +
    (s.last != null ? `<span>${what} <b class="num">${esc(hms(s.last))}</b>, ${esc(ago(late))}</span>` : '<span>Nothing has been written yet</span>') +
    `<span>This page asked at <b class="num">${esc(hms(L.at / 1000))}</b> and asks again every ${POLL_MS / 1000} s</span>`);
}
/* money: the total so far, counted up to now, the data run and the training under it, each against its own stop line
   (26 Nov: not "today": the data run and the training ran over two days) */
function renderMoney(s) {
  const c = s.run.cost || {}, m = s.money || {}, tc = s.train && s.train.current, T = tc && !tc.fake ? tc.cost || {} : null;
  const meter = (cur, stop) => stop ? `<div class="lvmeter${cur >= stop ? ' over' : cur >= .8 * stop ? ' near' : ''}"><i style="width:${share(cur || 0, stop).toFixed(1)}%"></i><u></u></div>` : '';
  const parts = [c.usd != null ? c : null, T && T.usd != null ? T : null].filter(Boolean);
  let h = '';
  if (parts.length) {
    const tot = parts.reduce((a, p) => a + p.usd, 0), fin = p => p === c ? c.off : !!(tc && tc.done), old = parts.filter(p => p.basis !== 'computed' && !fin(p) && p.as_of != null), cur = parts.filter(p => p.basis === 'computed'),
      asof = old.length ? Math.min(...old.map(p => p.as_of)) : Math.max(...(cur.length ? cur : parts).map(p => p.as_of).filter(v => v != null));     /* a final part does not date the total; a part only reported does */
    h += `<div><span class="big">${esc(usd(tot))}</span> spent so far${Number.isFinite(asof) ? `, as of <b class="num">${esc(hm(asof))}</b>` : ''}</div><p class="dim">${T && T.usd != null ? 'The data run and the training together.' : 'The data run; training has not started.'}</p>`;
  }
  if (c.usd != null || c.stop != null) {
    const nb = c.machines_before || 0, was = nb === 1 ? 'that failed and was deleted' : 'that failed and were deleted';
    const how = c.basis === 'computed' ? `Counted up to ${hm(c.as_of)}: ` + (c.before_usd != null && (nb || c.before_usd > 0) ? `${usd(c.before_usd)} ${nb ? `for ${count(nb)} ${was}` : 'before this machine'}, plus ` : '') + `this machine since ${hm(c.rented_at)} at ${usd(c.per_hour)} an hour.` + (nb && c.before_usd == null ? ` The cost of ${count(nb)} ${was} is not known and not in this figure.` : '')
      : c.usd != null ? `As the run last reported it at ${hm(c.as_of)}${c.off ? '; the machine is no longer billed.' : '; there is no price to count up from.'}${nb ? ` It includes ${count(nb)} ${was}.` : ''}` : 'No cost reported yet.';
    h += `<div class="part"><div class="row"><span>Data run</span><span>${esc(usd(c.usd ?? 0))}${c.stop != null ? ` of the ${esc(usd(c.stop))} stop line` : ''}</span></div>${meter(c.usd || 0, c.stop)}<p class="dim">${esc(how)}</p></div>`;
  }
  if (T && T.usd != null) {
    const tb = T.before_usd ? `${usd(T.before_usd)} for ${T.machines_before ? count(T.machines_before) : 'machines'} before this one that failed or were replaced, plus ` : '';
    const how = T.basis === 'computed' ? `Counted up to ${hm(T.as_of)}: ${tb}the training machine since ${hm(T.since)} at ${usd(T.per_hour)} an hour.` : `As the training last reported it${T.as_of != null ? ' at ' + hm(T.as_of) : ''}${tb ? ', with ' + tb.replace(/, plus $/, '') : ''}${tc.done ? '; the run has ended, and the page cannot see whether its machine is still billed' : ''}.`;
    h += `<div class="part"><div class="row"><span>Training</span><span>${esc(usd(T.usd))}${T.stop != null ? ` of its own ${esc(usd(T.stop))} stop line` : ''}</span></div>${meter(T.usd, T.stop)}<p class="dim">${esc(how)}</p></div>`;
  }
  if (c.stop != null) h += `<p class="dim">A stop line is the spend at which a run is stopped. ${T && T.stop != null ? `There are two separate ones: ${usd(c.stop)} for the data run and ${usd(T.stop)} for the training.` : `The data run's is ${usd(c.stop)}; the training has its own, separate one.`}</p>`;
  if (c.per_hour != null) h += `<div class="row"><span>The data run's machine</span><span>${esc(usd(c.per_hour))} an hour${c.state ? ', ' + esc(c.state) : ''}</span></div>`;
  if (c.deadline != null && !c.off) h += `<div class="row"><span>This machine deletes itself at</span><span>${esc(hm(c.deadline))}<br><span class="dim">a safety limit, not the run's end</span></span></div>`;
  if (m.known) {
    h += `<div class="row"><span>Credit left</span><span>${esc(usd(m.credit_usd))}</span></div>`;
    const ms = m.machines || [];
    h += `<div class="row"><span>Machines running now</span><span>${ms.length ? ms.map(x => `${esc(x.gpu)}, ${esc(usd(x.usd_per_hour))} an hour${x.age_h != null ? ', up ' + esc(dur(x.age_h * 3600)) : ''}`).join('<br>') : 'none for this project'}${m.others ? `<br><span class="dim">${int(m.others)} other, not this project</span>` : ''}</span></div>`;
    h += `<p class="dim">Credit read at ${esc(hm(m.at))}; read again every ${Math.round((m.every_s || 300) / 60)} min.${m.failed_at && m.failed_at > m.at ? ' The last read failed.' : ''}</p>`;
  } else if (m.asked) h += `<p class="dim">${m.failed_at ? 'The credit could not be read.' : 'Reading the credit.'}</p>`;
  set('lv-money', h);
}

const pic = (tok, size) => `/live/pic/${size || 's'}/${tok}`;
/* how many tiles fill `rows` rows of a picture grid at its present width (the grid's own column rule) */
function fit(id, rows) { const el = $(id); if (!el) return 6; const cs = getComputedStyle(el), w = el.clientWidth, pw = parseFloat(cs.getPropertyValue('--pw')) || 100, n = parseFloat(cs.getPropertyValue('--n')) || 2, gap = parseFloat(cs.columnGap) || 10;
  return Math.max(1, Math.floor((w + gap) / (pw * n + 2 + gap))) * rows; }
function setKey(key) { return key && L.sets.some(x => x.key === key && x.people > 0) ? key : null; }
function tile(x, pics, n, fresh) {
  const sk = setKey(x.set);
  const inner = `<span class="pp" style="--n:${n}">${pics.map(p => p ? `<img src="${pic(p)}" alt="" loading="lazy" decoding="async">` : '<span>no photo on this laptop yet</span>').join('')}</span>
    <span class="cap"><b>${esc(pnum(x.pid))}</b><span>${esc(x.block || '')}</span><em data-ago="${x.t}"></em></span>`;
  return sk ? `<a class="lvt${fresh ? ' fresh' : ''}" href="#/${esc(sk)}/p/${esc(x.pid)}" title="Open this person in the set">${inner}</a>`
    : `<a class="lvt${fresh ? ' fresh' : ''}" data-box="${esc(pics.filter(Boolean).join(','))}" data-cap="${esc('Person ' + pnum(x.pid) + (x.block ? ', ' + x.block : ''))}" title="Look closer. The person opens in the people view once the set exists.">${inner}</a>`;
}
function renderRun(r, s) {
  /* the stage line */
  const pace0 = r.pace || {}, plan = r.plan || {}, ppl = r.photos.unit === 'people' ? 'people' : 'photos';
  const working = r.stage !== 'done' && r.stage !== 'export', paceNow = [
    working && pace0.photos_per_min != null && r.photos.done < r.photos.total ? `${fmt(pace0.photos_per_min, 1)} ${ppl} a minute over the last ${dur(pace0.photos_per_min_over_s)}` : '',
    working && (r.stage === 'builds' || r.batches.done > 0) && pace0.batches_per_hour != null ? `${fmt(pace0.batches_per_hour, 1)} batches an hour over the last ${dur(pace0.batches_per_hour_over_s)}` : ''].filter(Boolean).join(', ');
  set('lv-runline', r.started ? esc([r.first ? `First report ${hm(r.first)}` : '', r.streams ? `${int(r.streams)} render jobs side by side` : '', paceNow].filter(Boolean).join(', ')) : 'Not started yet');
  set('lv-stages', r.stages.map(g => {
    const part = (g.open || []).length > 0;                   /* some blocks are not counted yet: no share of the whole */
    const p = part ? 0 : g.total ? share(g.done, g.total) : g.state === 'done' ? 100 : 0;
    const cnt = g.total != null ? `<b>${int(g.done)}</b>of ${int(g.total)} ${esc(g.unit)}${part ? ` known so far; more batches of ${esc(g.open.join(' and '))} are still to come`: ''}` : g.state === 'done' ? 'done' : g.state === 'now' ? 'now' : 'not yet';
    const end = g.state === 'done' ? '' : g.measured_end ? `ends about ${hm(g.measured_end)}, measured${g.planned_end ? ` (planned ${hm(g.planned_end)})` : ''}` : g.planned_end ? `planned to end ${hm(g.planned_end)}` : g.state === 'now' && g.total != null ? 'no end time yet' : '';
    const stuck = r.stuck && r.stuck.what === g.key ? `<span class="stuck">no progress since ${esc(hm(r.stuck.since))}</span>` : '';
    return `<div class="lvstage ${g.state}${stuck ? ' stuck' : ''}"><div class="name"><span class="dot"></span>${esc(g.label)}</div><div class="cnt">${cnt}${end ? `<span class="end">${esc(end)}</span>` : ''}${stuck}</div><div class="bar"><i style="width:${p.toFixed(2)}%"></i></div></div>`;
  }).join(''));
  /* the newest pictures */
  const bn = r.builds_new || [], pn = r.photos_new || [], d = r.on_disk || {};
  const freshB = new Set(), freshP = new Set();
  for (const x of bn) { const k = 'b' + x.pid + x.build; if (!L.seen.has(k)) { if (!L.first) freshB.add(k); L.seen.add(k); } }
  for (const x of pn) { const k = 'p' + x.pid + x.pics.length; if (!L.seen.has(k)) { if (!L.first) freshP.add(k); L.seen.add(k); } }
  if (freshB.size > bn.length / 2) freshB.clear();          /* most of the row at once is a first load, not news */
  if (freshP.size > pn.length / 2) freshP.clear();
  const unread = (d.batches || 0) - (d.batches_read != null ? d.batches_read : d.batches || 0);
  set('lv-bn', d.full_builds || unread ? `${d.full_builds ? `${int(d.full_builds)} full builds on this laptop, photo beside the finished head` : ''}${unread ? `${d.full_builds ? '; ' : ''}still reading ${int(unread)} older ${unread === 1 ? 'batch' : 'batches'}` : ''}` : '');
  set('lv-pn', d.people ? `${int(d.photos)} photos of ${int(d.people)} people on this laptop` : '');
  set('lv-builds', bn.slice(0, fit('lv-builds', 2)).map(x => tile(x, [x.photo, x.build], 2, freshB.has('b' + x.pid + x.build))).join(''));
  set('lv-photos', pn.slice(0, fit('lv-photos', 3)).map(x => tile(x, x.pics.slice(0, 3), 3, freshP.has('p' + x.pid + x.pics.length))).join(''));
  set('lv-bempty', bn.length ? '' : `<div class="lvempty"><b>No finished build has arrived yet.</b>${!r.batches.done && r.eta.photos_end ? `Builds start when the photos are made, about ${esc(hm(r.eta.photos_end))} at the measured pace. ` : !r.batches.done && (plan.builds_start || plan.photos_end) ? `Builds are planned to start ${esc(hm(plan.builds_start || plan.photos_end))}. ` : ''}Each one appears here as a pair: the reference photo beside the head the build made.</div>`);
  set('lv-pempty', pn.length ? '' : `<div class="lvempty"><b>No photo has arrived yet.</b>${r.started ? 'The machine sends them in parts; the newest people appear here, three photos each.' : 'The data run has not started.'}</div>`);
  const held = Object.entries(r.held_back || {});
  set('lv-held', held.length ? esc(`Not shown, because of the place check (pictures made in a background where the people detector found people are never shown): ${held.map(([k, n]) => `${int(n)} ${{ flagged: 'in a flagged place', 'unknown place': 'in a place the check does not know', 'no draw': 'without a draw record' }[k] || k}`).join(', ')}.`) : '');
  /* blocks */
  const byDisk = d.by_block || {}, anyNow = r.stage;
  const bar = (a, b, on, unit) => b ? `<div class="lvbar${on ? ' now' : ''}"><div class="t"><i style="width:${share(a || 0, b).toFixed(2)}%"></i></div><div class="v"><b>${int(a || 0)}</b> of ${int(b)}${unit && unit !== 'open' ? `<span class="u">${esc(unit)}</span>` : ''}</div></div>` : `<span class="dim">${unit === 'open' ? 'not counted yet by the run' : 'not started'}</span>`;
  const here = (b, k) => [k.people ? `${int(k.people)} people's photos` : '', k.full_builds ? `${int(k.full_builds)} builds` : '', b.photos_on_laptop ? 'all photos, says the run' : ''].filter(Boolean).join(', ');
  const defd = r.deferred || [], defPeople = defd.reduce((a, b) => a + (b.people || 0), 0);
  const rows = (r.blocks || []).map(b => { const k = byDisk[b.key] || {};
    if (b.deferred) return `<tr class="def"><td>${esc(b.label)}</td><td class="n">${b.people != null ? int(b.people) : ''}</td><td colspan="2" class="dim">Deferred to the end or another day: not counted in the totals${b.photos_done ? `; ${int(b.photos_done)} ${ppl === 'people' ? 'people photographed' : 'photos made'} so far` : ''}</td><td class="n">${here(b, k)}</td></tr>`;
    return `<tr><td>${esc(b.label)}</td><td class="n">${b.people != null ? int(b.people) : ''}</td><td>${bar(b.photos_done, b.photos_total, anyNow === 'photos' && b.photos_done < b.photos_total)}</td><td>${bar(b.batches_done, b.batches_total, anyNow === 'builds' && b.batches_done < b.batches_total, b.batches_open ? 'open' : '')}</td><td class="n">${here(b, k)}</td></tr>`; }).join('');
  const P = r.planned || {};
  set('lv-blocks', `<h3>By block <span>a block is one part of the data: the training set, or one of the sets held out to test the model</span></h3><table class="lvtab"><thead><tr><th>Block</th><th>People</th><th>${ppl === 'people' ? 'People photographed' : 'Photos made'}</th><th>Batches of builds done</th><th>Arrived on this laptop</th></tr></thead><tbody>${rows || '<tr><td colspan="5" class="dim">No block has reported yet.</td></tr>'}
    <tr class="tot"><td>${defd.length ? 'All but the deferred' : 'All'}</td><td class="n">${P.people != null ? int(P.people - defPeople) : ''}</td><td>${bar(r.photos.done, r.photos.total, false)}</td><td>${bar(r.batches.done, r.batches.total, false, (r.batches.open || []).length ? 'known so far' : '')}</td><td class="n">${d.people ? `${int(d.people)} people's photos` : ''}${d.people && d.full_builds ? ', ' : ''}${d.full_builds ? `${int(d.full_builds)} builds` : ''}</td></tr></tbody></table>
    ${P.full_builds != null ? `<p class="dim" style="font-size:13.5px;margin-top:10px">Planned for the whole run: ${int(P.people)} people, ${int(P.photos)} photos, ${int(P.full_builds)} full builds (a whole head made step by step from photos) and ${int(P.short_tasks)} short tasks (one small step, asked alone) in ${int(P.batches)} batches (a batch is one job of builds on the machine, about ${int(Math.round((P.full_builds + P.short_tasks) / P.batches))} builds and tasks).${defd.length ? ` ${int(defPeople)} of these people, in ${plural(defd.length, 'block')}, are deferred to the end or another day and are not in the totals above.` : ''}${r.batches.with_deferred ? ` The run has not yet said how many of the ${int(r.batches.total)} batches belong to the deferred blocks, so that total still counts them.` : ''}${(r.batches.open || []).length ? ` The run has not yet counted the batches of ${esc(r.batches.open.join(' and '))}: ${int(r.batches.total)} is the number known so far, and no end of the builds is measured from it.` : ''}</p>` : ''}`);
  /* the side strip: pace and end, kept share */
  const pace = r.pace || {}, k = r.kept;
  const when2 = (got, want) => got ? `about ${hm(got)}, measured${want ? `<br><span class="dim">planned ${hm(want)}</span>` : ''}` : want ? `${hm(want)}, planned` : '';
  const rng = plan.builds_end_range, ends = [['Photos end', when2(r.eta.photos_end, plan.photos_end)], ['Builds start', plan.builds_start && (r.stage === 'builds' || r.batches.done > 0) ? `already started<br><span class="dim">planned ${hm(plan.builds_start)}</span>` : when2(null, plan.builds_start)], ['Builds of the training set start', plan.train_builds_start !== plan.builds_start ? when2(null, plan.train_builds_start) : ''],
    ['Builds end', when2(r.eta.builds_end, plan.builds_end) + (rng && !r.eta.builds_end ? `<br><span class="dim">between ${hm(rng[0])} and ${hm(rng[1])}</span>` : '')], ['The whole data run ends', when2(null, plan.run_end)]].filter(x => x[1]);
  let side = `<div><h3>Pace and end times</h3><dl>
    ${working && pace.photos_per_min != null && r.photos.done < r.photos.total ? `<dt>Photos, over the last ${esc(dur(pace.photos_per_min_over_s))}</dt><dd>${fmt(pace.photos_per_min, 1)} ${ppl} a minute</dd>` : ''}
    ${working && pace.batches_per_hour != null && (r.stage === 'builds' || r.batches.done > 0) ? `<dt>Builds, over the last ${esc(dur(pace.batches_per_hour_over_s))}</dt><dd>${fmt(pace.batches_per_hour, 1)} batches an hour</dd>` : ''}
    ${ends.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('')}
    ${r.streams ? `<dt>Render jobs side by side (streams)</dt><dd>${int(r.streams)}</dd>` : ''}</dl>
    <p class="note">${r.stuck ? `No progress: the count has not moved since ${esc(hm(r.stuck.since))}, though reports keep arriving. ` : ''}${ends.length ? `"Measured" is worked out from the pace once the count has risen at two reports; "planned" is the plan${plan.written_at ? ' written at ' + esc(hm(plan.written_at)) : ''}.` : 'No end time yet: there is no plan file, and a measured end needs the count to rise at two reports.'}${pace.photos_per_min == null && pace.batches_per_hour == null ? ' The pace shows after two reports of the stage.' : ''}</p></div>`;
  const KT = k && k.totals, kden = KT ? (KT.checked != null ? KT.checked : KT.built) : 0;
  if (KT && kden > 0) { const T = KT, dr = T.dropped || [], mx = Math.max(1, ...dr.map(x => x[1])), den = b => b.checked != null ? b.checked : b.built;
    side += `<div><h3>Kept by the export</h3><dl><dt>Full builds kept, of those checked so far</dt><dd>${int(T.kept)} of ${int(kden)} (${fmt(100 * T.kept / kden, 0)} %)</dd>${T.checked != null && T.built != null ? `<dt>Built and on this laptop</dt><dd>${int(T.built)}</dd>` : ''}${T.longest_tokens ? `<dt>Longest example</dt><dd>${int(T.longest_tokens)} tokens</dd>` : ''}</dl>
      ${dr.length ? `<div class="why">${dr.map(([w, n]) => `<span>Dropped: ${esc(w)}</span><span class="t"><i style="width:${(100 * n / mx).toFixed(1)}%"></i></span><b>${int(n)}</b>`).join('')}</div>` : '<p class="note">Nothing dropped so far.</p>'}
      ${(k.blocks || []).filter(b => den(b) > 0).length > 1 ? `<dl style="margin-top:10px">${k.blocks.filter(b => den(b) > 0).map(b => `<dt>${esc(b.label)}</dt><dd>${int(b.kept)} of ${int(den(b))}</dd>`).join('')}</dl>` : ''}</div>`;
  } else side += '<div><h3>Kept by the export</h3><p class="note">The export checks every finished build and keeps the sound ones. The kept share and the reasons for dropped builds appear here when the first builds have been checked.</p></div>';
  side += '<div><h3 id="lv-proh"></h3><div class="lvchart" id="lv-cprog"></div></div>';
  if (L.sideFrame !== side) { L.sideFrame = side; $('lv-side').innerHTML = side; delete L.html['lv-proh']; delete L.html['lv-cprog']; }
  const building = r.batches.done > 0, idx = building ? 2 : 1, ser = (r.series || []).filter(q => q[idx] != null).map(q => [q[0], q[idx]]), tot = building ? r.batches.total : r.photos.total, endAt = building ? r.eta.builds_end : r.eta.photos_end;
  set('lv-proh', ser.length > 1 ? `${building ? 'Batches of builds done' : r.photos.unit === 'people' ? 'People photographed' : 'Photos made'} over time` : '');
  set('lv-cprog', ser.length > 1 ? chart('lv-cprog', { h: 150, ml: 52, x0: ser[0][0], x1: endAt || null, y0: 0, y1: tot ? tot * 1.04 : null, xfmt: hm, label: 'Progress over time', ref: tot ? { y: tot, label: (building && (r.batches.open || []).length ? 'known so far ' : 'all ') + int(tot) } : null, series: [{ name: building ? 'batches done' : 'made', color: COL.s1, pts: ser }], yfmt: short }) : '');
  /* the log */
  const log = (r.log || []).filter(x => !L.problemsOnly || x.kind === 'problem');
  set('lv-log', `<div class="lvlogh"><h3>What happened <span>${plural(r.log_total || 0, 'entry', 'entries')}, ${plural(r.problems || 0, 'problem')}, newest first</span></h3>${r.problems ? `<a class="lvtoggle" data-lvprob="1">${L.problemsOnly ? 'Show everything' : 'Show problems only'}</a>` : ''}</div>
    ${log.length ? `<ol>${log.map(x => `<li class="${x.kind}"><time>${esc(hm(x.t))}</time><span class="who">${esc(x.who)}</span><span class="blk">${esc(x.block || x.stage)}</span><span class="note">${esc(x.note)}${x.n > 1 ? ` <em>${int(x.n)} times, first at ${esc(hm(x.first))}</em>` : ''}</span></li>`).join('')}</ol>` : '<p class="dim" style="margin-top:8px;font-size:14px">Milestones and problems of the run are listed here as they are reported.</p>'}`);
}

function openBox(toks, cap) {
  let b = $('lvbox'); if (!b) { b = document.createElement('div'); b.id = 'lvbox'; b.hidden = true; document.body.appendChild(b); }
  b.innerHTML = `<a class="x" data-lvclose="1">Close (Esc)</a><div class="in">${toks.map(t => `<img src="${pic(t, 'f')}" alt="">`).join('')}</div><div class="c">${esc(cap || '')}</div>`; b.hidden = false;
}
function closeBox() { const b = $('lvbox'); if (b) b.hidden = true; }
document.addEventListener('click', e => {
  const t = e.target.closest('[data-box], [data-lvclose], [data-lvprob], [data-lvrun], #lvbox'); if (!t) return;
  if (t.dataset.lvrun) { const newest = ((L.st.train.runs || []).slice(-1)[0] || {}).name; L.run = t.dataset.lvrun === newest ? null : t.dataset.lvrun; poll(); }
  else if (t.dataset.box) { e.preventDefault(); openBox(t.dataset.box.split(',').filter(Boolean), t.dataset.cap); }
  else if (t.dataset.lvprob) { L.problemsOnly = !L.problemsOnly; render(); }
  else closeBox();
});
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeBox(); });
window.addEventListener('resize', () => { if (L.open && L.st) render(); });

/* ------------------------------------------------------------------ charts (inline SVG; one axis each) */
const COL = { s1: '#3987e5', s2: '#d95926', s3: '#199e70' };   /* fixed order; validated together on this surface (dataviz validator) */
const charts = new Map();
function ticks(lo, hi, n) {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw)), m = raw / p, st = (m > 5 ? 10 : m > 2 ? 5 : m > 1 ? 2 : 1) * p, out = [];
  for (let v = Math.ceil(lo / st - 1e-9) * st; v <= hi + st * 1e-9; v += st) out.push(Math.abs(v) < st * 1e-9 ? 0 : +v.toPrecision(12));
  return out;
}
const short = v => { const a = Math.abs(v); return a >= 1e6 ? (v / 1e6).toFixed(1).replace(/\.0$/, '') + 'M' : a >= 1e4 ? (v / 1e3).toFixed(0) + 'k' : a >= 100 ? int(v) : a >= 1 ? (+v.toFixed(2)).toString() : a === 0 ? '0' : a >= 0.001 ? (+v.toPrecision(2)).toString() : v.toExponential(0); };
/* o: {h, series: [{name, color, pts: [[x, y]], dots}], x0, x1, y0?, y1?, yfmt, ref: {y, label}, xname} */
function chart(id, o) {
  const el = $(id), W = Math.max(260, el ? el.clientWidth : 600), H = o.h || 200, ml = o.ml || 46, yf0 = o.yfmt || short, mr = o.endLabels ? Math.min(170, 16 + 6.9 * Math.max(8, ...o.series.filter(s => s.pts.length).map(s => (s.name + ' ' + (o.efmt || yf0)(s.pts[s.pts.length - 1][1])).length))) : 14, mt = 12, mb = 26;
  const all = o.series.flatMap(s => s.pts), refs = (o.refs || (o.ref ? [o.ref] : [])).filter(q => q && q.y != null), ys = all.map(p => p[1]).concat(refs.map(q => q.y));
  if (!all.length) return `<p class="dim lvnochart">No value yet.</p>`;
  let y0 = o.y0 != null ? o.y0 : Math.min(...ys), y1 = o.y1 != null ? o.y1 : Math.max(...ys); if (y1 === y0) { y1 = y0 + (Math.abs(y0) || 1) * .1; if (o.y0 == null) y0 -= (Math.abs(y0) || 1) * .1; }
  if (o.y1 == null) y1 += (y1 - y0) * .06; if (o.y0 == null) y0 = Math.max(o.floor != null ? o.floor : -Infinity, y0 - (y1 - y0) * .06);
  const x0 = o.x0 != null ? o.x0 : Math.min(...all.map(p => p[0])), x1 = Math.max(o.x1 != null ? o.x1 : -Infinity, ...all.map(p => p[0]), x0 + 1);
  const X = x => ml + (x - x0) / (x1 - x0) * (W - ml - mr), Y = y => mt + (1 - (y - y0) / (y1 - y0)) * (H - mt - mb), yf = o.yfmt || short;
  let g = '';
  /* end labels: at their line's height, pushed apart so that no two overlap */
  const ends = o.endLabels ? o.series.filter(s => s.pts.length).map(s => ({ s, y: Y(s.pts[s.pts.length - 1][1]) + 4 })).sort((a, b) => a.y - b.y) : [];
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 15) ends[i].y = ends[i - 1].y + 15;
  const over = ends.length ? ends[ends.length - 1].y - (H - mb + 2) : 0; if (over > 0) for (let i = ends.length - 1; i >= 0; i--) { ends[i].y = Math.min(ends[i].y, H - mb + 2 - 15 * (ends.length - 1 - i)); }
  const endY = new Map(ends.map(e => [e.s, e.y]));
  for (const t of ticks(y0, y1, H < 140 ? 3 : 5)) g += `<line x1="${ml}" x2="${W - mr}" y1="${Y(t).toFixed(1)}" y2="${Y(t).toFixed(1)}" class="gr"/><text x="${ml - 8}" y="${(Y(t) + 4).toFixed(1)}" class="ax" text-anchor="end">${esc(yf(t))}</text>`;
  for (const t of ticks(x0, x1, Math.max(2, Math.floor((W - ml - mr) / 110)))) g += `<text x="${X(t).toFixed(1)}" y="${H - 7}" class="ax" text-anchor="middle">${esc((o.xfmt || int)(t))}</text>`;
  g += `<text x="${W - mr}" y="${H - 7}" class="ax" text-anchor="end" dx="${o.endLabels ? 40 : 0}">${o.endLabels ? esc(o.xname || 'step') : ''}</text>`;
  let rprev = -99; for (const q of refs.map(q => ({ q, y: Y(q.y) })).sort((a, b) => a.y - b.y)) { let ty = q.y - 6 < mt + 8 ? q.y + 15 : q.y - 6; if (ty - rprev < 14) ty = rprev + 14; rprev = ty;
    g += `<line x1="${ml}" x2="${W - mr}" y1="${q.y.toFixed(1)}" y2="${q.y.toFixed(1)}" class="rf"/><text x="${W - mr - 5}" y="${ty.toFixed(1)}" class="rl" text-anchor="end">${esc(q.q.label)}</text>`; }
  if (o.mark != null) g += `<line x1="${X(o.mark).toFixed(1)}" x2="${X(o.mark).toFixed(1)}" y1="${mt}" y2="${H - mb}" class="nowl"/>`;
  for (const s of o.series) { if (!s.pts.length) continue;
    g += `<path d="${s.pts.map((p, i) => (i ? 'L' : 'M') + X(p[0]).toFixed(1) + ' ' + Y(p[1]).toFixed(1)).join('')}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    if (s.dots) g += s.pts.map(p => `<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="4.5" fill="${s.color}" class="dt"/>`).join('');
    if (o.endLabels) { const p = s.pts[s.pts.length - 1]; g += `<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="4.5" fill="${s.color}" class="dt"/><text x="${(X(p[0]) + 10).toFixed(1)}" y="${(endY.get(s) || Y(p[1]) + 4).toFixed(1)}" class="el">${esc(s.name)} ${esc((o.efmt || yf)(p[1]))}</text>`; } }
  g += `<line class="xh" y1="${mt}" y2="${H - mb}" x1="-9" x2="-9"/>`;
  charts.set(id, { o, X, Y, x0, x1, ml, mr, W, H, yf });
  return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(o.label || '')}">${g}</svg><div class="tip" hidden></div>`;
}
document.addEventListener('pointermove', e => {
  const box = e.target.closest && e.target.closest('.lvchart'); document.querySelectorAll('.lvchart .tip').forEach(t => { if (!box || t.parentNode !== box) { t.hidden = true; const xh = t.parentNode.querySelector('.xh'); if (xh) { xh.setAttribute('x1', -9); xh.setAttribute('x2', -9); } } });
  if (!box) return; const m = charts.get(box.id), svg = box.querySelector('svg'), tip = box.querySelector('.tip'); if (!m || !svg || !tip) return;
  const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * m.W / r.width, xv = m.x0 + (px - m.ml) / (m.W - m.ml - m.mr) * (m.x1 - m.x0);
  const xs = [...new Set(m.o.series.flatMap(s => s.pts.map(p => p[0])))]; if (!xs.length) return;
  const x = xs.reduce((a, b) => Math.abs(b - xv) < Math.abs(a - xv) ? b : a), xh = svg.querySelector('.xh'); xh.setAttribute('x1', m.X(x)); xh.setAttribute('x2', m.X(x));
  tip.textContent = ''; const head = document.createElement('div'); head.className = 'th'; head.textContent = m.o.xfmt ? m.o.xfmt(x) : `${m.o.xname || 'step'} ${int(x)}`; tip.appendChild(head);
  for (const s of m.o.series) { const near = s.pts.reduce((a, b) => Math.abs(b[0] - x) < Math.abs(a[0] - x) ? b : a, s.pts[0]); if (!near || Math.abs(near[0] - x) > (m.x1 - m.x0) * .03 && near[0] !== x) continue;
    const row = document.createElement('div'), sw = document.createElement('i'), b = document.createElement('b'), n = document.createElement('span'); sw.style.background = s.color; b.textContent = (s.tfmt || m.yf)(near[1], near); n.textContent = s.name + (near[0] !== x ? `, at ${(m.o.xfmt || int)(near[0])}` : ''); row.append(sw, b, n); tip.appendChild(row); }
  tip.hidden = false; const left = m.X(x) * r.width / m.W; tip.style.left = Math.min(Math.max(4, left + 12), r.width - tip.offsetWidth - 4) + 'px'; tip.style.top = '8px';
});

/* ------------------------------------------------------------------ training */
const SETW = { heldout: 'the held-out set', held_out: 'the held-out set', dev: 'the development set', eval: 'the evaluation set', val: 'the validation set', test_full: 'the test set, full builds', test_small: 'the test set, short tasks', live: 'live builds', train: 'the training set' };
const SETN = { dev: 'people held out for checks during training', val: 'a second group of held-out people', live: 'the model builds whole heads on the laptop, from photos of held-out people' };
const mkey = s => String(s || '').toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
const cap = t => t.charAt(0).toUpperCase() + t.slice(1);
const setw = st => SETW[mkey(st)] || st;
/* a measure (one name on one set) from the server: {set, metric, unit, better, what, refs, points: [[step, value, n]]} */
const pv = (m, p) => p[1] == null ? null : m.unit === 'share' ? (p[1] <= 1 ? p[1] : p[2] ? p[1] / p[2] : null) : p[1];
const mText = (m, p) => { if (!p || p[1] == null) return 'no value'; if (m.unit === 'share') { const sh = pv(m, p); return sh == null ? fmt(p[1], 2) : p[2] ? `${int(Math.round(sh * p[2]))} of ${int(p[2])}` : `${fmt(100 * sh, 1)} %`; }
  return fmt(p[1], m.unit === 'loss' ? 3 : 2) + (m.unit && !['loss', 'count'].includes(m.unit) ? ' ' + m.unit : ''); };
const mTitle = m => cap(m.metric.replace(/_/g, ' ')) + (m.set && !mkey(m.metric).startsWith(mkey(m.set)) ? `, on ${setw(m.set)}` : '');
const TSTATE = { done: ['finished', ''], failed: ['failed', ' stale'], stopped: ['stopped before the end', ' stale'] };
/* one measure: its title and newest value, its chart with the comparison lines of its own rows, the trainer's sentence */
function measure(id, m, c, h) {
  const pts = m.points.filter(p => pv(m, p) != null), last = pts[pts.length - 1], sh = m.unit === 'share';
  const better = m.better === 'lower' ? 'lower is better' : m.better === 'higher' ? 'higher is better' : '';
  set(id + 'h', `${esc(mTitle(m))} <span>${last ? esc(mText(m, last)) + ' at step ' + int(last[0]) : 'no value yet'}${better ? ', ' + better : ''}</span>`);
  const refs = (m.refs || []).filter(r => r.y != null).slice(0, 4).map(r => ({ y: r.y, label: / (of|in) \d/.test(r.label) ? r.label : `${r.label} ${fmt(r.y, 2)}` }));
  set(id, chart(id, { h, x0: 0, x1: c.steps || null, y0: sh ? 0 : null, y1: sh ? 1.04 : null, floor: 0, refs, label: mTitle(m),
    series: [{ name: m.metric, color: COL.s1, dots: true, pts: pts.map(p => [p[0], pv(m, p), p]), tfmt: (v, p) => mText(m, p[2]) }], yfmt: sh ? v => v > 1 ? '' : fmt(100 * v, 0) + ' %' : short }));
  const cmp = (m.refs || []).filter(r => r.text).map(r => `${r.label.split(':')[0]}: ${r.text}`);
  set(id + 'w', (m.what ? `<span>${esc(m.what)}</span>` : '') + (cmp.length ? `<span class="dim">The dashed line: ${esc(cmp.join('; '))}.</span>` : refs.length ? `<span class="dim">The dashed ${refs.length > 1 ? 'lines are' : 'line is'} what this row of results itself gives to compare with.</span>` : ''));
}
function renderTrain(s) {
  const T = s.train || {}, c = T.current, R = s.run || {};
  if (!c) { charts.forEach((v, k) => { if (k.startsWith('lv-c')) charts.delete(k); });
    $('lv-train').classList.remove('fake');
    const at = R.eta && R.eta.builds_end ? `, about ${hm(R.eta.builds_end)} at the measured pace` : R.plan && R.plan.run_end ? `, planned ${hm(R.plan.run_end)}` : '';
    return set('lv-train', `<div class="lvhead"><h2>Training</h2><p>Not started yet</p></div><div class="lvempty"><b>Training starts when the data run is finished${esc(at)}.</b>This part then shows the same held-out people at every checkpoint, photo beside the head the model builds, with the loss, the evaluation results and any problem.</div>`); }
  if (!$('lv-thead')) { $('lv-train').innerHTML = `<div class="lvhead"><h2>Training</h2><span id="lv-tmark"></span><p id="lv-tline"></p></div><div id="lv-tpick" class="lvpick"></div><p class="lvnote" id="lv-tnote"></p><div id="lv-thead"></div>
    <div class="lvlearn"><div class="lvlearnh"><h3>Held-out people, checkpoint by checkpoint <span id="lv-ln"></span></h3><span id="lv-lt"></span></div><div id="lv-learn"></div></div>
    <div id="lv-lead"></div>
    <details class="lvall" id="lv-all"${L.allOpen ? ' open' : ''}><summary id="lv-allsum">All measures</summary><div id="lv-allin"></div></details>
    <div class="lvcols lvtcols"><div id="lv-tprob"></div><div id="lv-tlog"></div></div>`;
    for (const k of Object.keys(L.html)) { const e = $(k); if (!e || $('lv-train').contains(e)) delete L.html[k]; } L.leadKeys = L.allKeys = null; }
  $('lv-train').classList.toggle('fake', !!c.fake);
  const m = c.metric_last || {}, f = c.fake, runs = T.runs || [], info = c.info || {}, cost = c.cost || {}, K = c.state_kind;
  set('lv-tpick', runs.length > 1 ? `<span>${int(runs.length)} runs, newest first</span>` + runs.slice().reverse().map(r => `<button type="button" data-lvrun="${esc(r.name)}"${r.name === c.name ? ' class="on" aria-pressed="true"' : ''}>${esc(r.name)}${r.fake ? ' (fake)' : ''}${r.step != null ? `, step ${int(r.step)}` : ''}</button>`).join('') : '');
  set('lv-tmark', (f ? '<span class="lvmark fake">FAKE run: stand-in numbers and pictures, not a result</span>' : '') +
    (TSTATE[K] ? `<span class="lvmark${TSTATE[K][1]}">${TSTATE[K][0]}</span>` : K === 'unknown' ? `<span class="lvmark stale">${c.state === 'none' ? 'no state given' : `state "${esc(c.state)}": not a healthy state`}</span>` : '') +
    (c.alarm && c.alarm.kind !== 'state' ? `<span class="lvmark stale">${esc(c.alarm.label)}${c.alarm.since != null ? ' ' + esc(dur(now() - c.alarm.since)) : ''}</span>` : ''));
  set('lv-tline', esc([info.model || '', info.rows ? `${int(info.rows)} training examples` : '', info.epochs ? `${fmt(info.epochs, 0)} ${info.epochs === 1 ? 'pass' : 'passes'} through them` : '', info.gpu || '', info.doing && c.running ? `now: ${info.doing}` : ''].filter(Boolean).join(', ')));
  set('lv-tnote', info.note ? `<b>The run's own note</b> ${esc(info.note)}` : '');
  const p = c.steps ? share(c.step || 0, c.steps) : 0, end = m.eta_s != null && m.t != null ? m.t + m.eta_s : null, ok = c.running && !c.alarm;
  const fact = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`;
  set('lv-thead', `<div class="lvtprog"><div class="say"><b>${c.step != null ? `Step ${int(c.step)}` : 'No step yet'}</b>${c.steps ? ` of ${int(c.steps)}` : ''}${m.epoch != null ? `, pass ${fmt(m.epoch, 2)} through the examples` : ''}</div>
    <dl>${m.elapsed_s != null ? fact('Running for', esc(dur(m.elapsed_s))) : ''}${m.eta_s > 0 && ok && c.state === 'training' && end > now() - 60 ? fact('Time left', `${m.eta_s >= 30 ? 'about ' : ''}${esc(dur(m.eta_s))}${end ? `, done about ${esc(hm(end))}` : ''}`) : ''}${cost.usd != null ? fact('Cost so far', `${esc(usd(cost.usd))}${cost.stop != null ? ` of the ${esc(usd(cost.stop))} stop line` : ''}, ${cost.basis === 'computed' ? 'counted up to' : 'as last reported at'} ${esc(hm(cost.as_of))}`) : ''}${info.best_loss != null ? fact('Lowest held-out loss the trainer has seen', `${fmt(info.best_loss, 3)}${info.best_step != null ? ` at step ${int(info.best_step)}` : ''}, on the development set`) : ''}${m.tokens_per_s != null ? fact('Speed', `${int(m.tokens_per_s)} tokens (word pieces) a second`) : ''}${m.gpu_mem_gb != null ? fact('Graphics memory', `${fmt(m.gpu_mem_gb, 1)} GB`) : ''}${m.t != null ? fact('Last step reported', esc(hms(m.t))) : ''}${c.sync && c.sync.at ? fact('Last good read from the training machine', `${esc(hms(c.sync.at))}${c.sync.failed ? `, ${int(c.sync.failed)} failed since` : ''}`) : ''}</dl>
    <div class="t"><i style="width:${p.toFixed(2)}%"></i></div></div>`);
  renderLearn(c);
  renderLead(c, T.reference || {});
  renderAll(c);
  const pr = c.problems || [];
  set('lv-tprob', `<h3>Problems <span>${pr.length ? int(pr.length) : 'none'}</span></h3>${pr.length ? `<ol class="lvprob${pr.some(x => x.step != null) ? '' : ' nostep'}">${pr.map(x => `<li><time>${esc(hm(x.t))}</time><span>${x.step != null ? 'step ' + int(x.step) : ''}</span><span>${esc(x.what)}</span></li>`).join('')}</ol>` : '<p class="dim" style="font-size:14px">No failed evaluation, loss spike or stall so far.</p>'}`);
  const lg = (c.log || []).slice().sort((a, b) => (b.t || 0) - (a.t || 0));
  set('lv-tlog', `<h3>What happened <span>newest first</span></h3>${lg.length ? `<ol class="lvprob plain${lg.some(x => x.step != null) ? '' : ' nostep'}">${lg.slice(0, 40).map(x => `<li class="${x.kind}"><time>${esc(hm(x.t))}</time><span>${x.step != null ? 'step ' + int(x.step) : ''}</span><span>${esc(x.note)}</span></li>`).join('')}</ol>` : '<p class="dim" style="font-size:14px">Nothing reported yet.</p>'}`);
}
/* "is it learning": the loss and the three results that answer it, large, each with the trainer's own sentence */
function renderLead(c, ref) {
  const M = c.measures || [], pts = c.metrics || [], x1 = c.steps || null;
  const lead = [2, 3, 4].map(n => M.find(m => m.lead === n) || (n === 3 ? M.find(m => m.lead === 3.5) : null)).filter(Boolean);
  const l1 = M.find(m => m.lead === 1), l2 = l1 ? M.find(m => m !== l1 && m.unit === 'loss' && m.metric === l1.metric) : null, held = [l1, l2].filter(Boolean);
  const keys = lead.map(m => m.key).join('~');
  if (L.leadKeys !== keys) { L.leadKeys = keys; $('lv-lead').innerHTML = `<h3>Is it learning? <span>the measures to watch; a checkpoint is a state of the model saved and tested during training</span></h3>
    <div class="lvleadg"><div class="lvm"><h4 id="lv-lossh"></h4><div class="lvleg" id="lv-lossleg"></div><div class="lvchart" id="lv-closs"></div><p class="what" id="lv-lossw"></p></div>
    ${lead.map((m, i) => `<div class="lvm"><h4 id="lv-cl${i}h"></h4><div class="lvchart" id="lv-cl${i}"></div><p class="what" id="lv-cl${i}w"></p></div>`).join('') || '<div class="lvm"><p class="dim" style="font-size:14px">The results of the checks appear here after the first checkpoint.</p></div>'}</div>`;
    for (const k of Object.keys(L.html)) if (/^lv-(loss|closs|cl\d)/.test(k)) delete L.html[k]; [...charts.keys()].filter(k => /^lv-cl\d/.test(k)).forEach(k => charts.delete(k)); }
  const train = pts.filter(q => q.loss != null).map(q => [q.step, q.loss]), hcol = [COL.s2, COL.s3], same = l2 && l2.metric === l1.metric;
  const hser = held.map((m, i) => ({ m, name: `${m.metric}, on ${setw(m.set)}`, short: same ? setw(m.set).replace(/^the | set$/g, '') : m.metric, color: hcol[i], pts: m.points.filter(p => p[1] != null).map(p => [p[0], p[1]]) }));
  const lastT = train[train.length - 1], lastH = hser[0] && hser[0].pts[hser[0].pts.length - 1];
  set('lv-lossh', `Loss <span>${lastT ? `training ${fmt(lastT[1], 3)} at step ${int(lastT[0])}` : 'no value yet'}${lastH ? `; ${esc(hser[0].name)} ${fmt(lastH[1], 3)} at step ${int(lastH[0])}` : ''}, lower is better</span>`);
  set('lv-lossleg', `<span><i style="background:${COL.s1}"></i>training loss, every step</span>${hser.map(h => `<span><i style="background:${h.color}"></i>${esc(h.name)}, at each check</span>`).join('')}<a class="lvtoggle" data-lvall="zoom">${L.lossZoom ? 'Show the axis from zero' : 'Zoom in on the values'}</a>`);
  const rnote = ref._note && ref._note.label;
  set('lv-closs', chart('lv-closs', { h: 250, x0: 0, x1, y0: L.lossZoom ? null : 0, floor: 0, endLabels: true, label: 'Loss by step', refs: l1 ? (l1.refs || []).filter(r => r.y != null).map(r => ({ y: r.y, label: `${r.label} ${fmt(r.y, 3)}` })) : [],
    series: [{ name: 'training', color: COL.s1, pts: train }, ...hser.map(h => ({ name: h.short, color: h.color, pts: h.pts, dots: true }))], yfmt: v => v === 0 ? '0' : fmt(v, v < 1 ? 2 : 1), efmt: v => fmt(v, 3) }));
  set('lv-lossw', `<span>Loss says how far the model's next words are from the right ones, on average; lower is better. Training loss is measured on the examples it learns from. Held-out loss is measured on people it never learns from${l1 ? ` (here ${esc(setw(l1.set))}${SETN[l1.set] ? ': ' + SETN[l1.set] : ''})` : ''}; if it rises while the training loss falls, the model is learning its examples by heart.</span>${l1 && l1.what ? `<span>${esc(l1.what)}</span>` : ''}${rnote ? `<span class="dim">${esc(rnote)}</span>` : ''}`);
  lead.forEach((m, i) => measure('lv-cl' + i, m, c, 250));
}
/* everything else, folded: the trainer's own gauges, every other measure, and the table */
function renderAll(c) {
  const M = c.measures || [], pts = c.metrics || [], x1 = c.steps || null, shown = new Set();
  [2, 3, 4].forEach(n => { const m = M.find(q => q.lead === n) || (n === 3 ? M.find(q => q.lead === 3.5) : null); if (m) shown.add(m.key); });
  const rest = M.filter(m => !shown.has(m.key) && m.lead !== 1), keys = rest.map(m => m.key).join('~');
  set('lv-allsum', `All measures <span>${plural(rest.length, 'more result')} over the checkpoints, the trainer's gauges, and everything as a table</span>`);
  if (!L.allOpen) return;
  if (L.allKeys !== keys) { L.allKeys = keys; $('lv-allin').innerHTML = `<h3>The trainer's gauges <span>how the training itself runs, step by step</span></h3>
    <div class="lvmini"><div><h4 id="lv-h1"></h4><div class="lvchart" id="lv-clr"></div><p class="what">How big a change each step may make to the model. It is raised at the start and lowered towards the end by plan.</p></div>
      <div><h4 id="lv-h2"></h4><div class="lvchart" id="lv-cspeed"></div><p class="what">Word pieces (tokens) the machine works through each second. A drop means the machine is slower, for example when it shares its card.</p></div>
      <div><h4 id="lv-h3"></h4><div class="lvchart" id="lv-cgrad"></div><p class="what">How hard each step pushes on the model (the gradient norm). A sudden jump can mean a bad example or an unstable step.</p></div>
      <div><h4 id="lv-h4"></h4><div class="lvleg" id="lv-kindleg"></div><div class="lvchart" id="lv-ckind"></div><p class="what">A full build is a whole head made step by step from photos; a short task is one small step of that, asked alone.</p></div></div>
    <h3 style="margin-top:28px">Every other result <span>each point is one checkpoint; a dashed line is a figure to compare with, given by the result itself</span></h3>
    <p class="what" style="margin:-2px 0 16px"><span>Words used here: a cell is one piece of code the model writes and runs; a build is a head made cell by cell; look-and-fix means the model is shown a picture of a build with a planted fault and must repair it; a measure is a tool the model calls to read something off a photo, and it may refuse.</span></p>
    <div class="lvevals">${rest.map((m, i) => `<div class="lvm"><h4 id="lv-ce${i}h"></h4><div class="lvchart" id="lv-ce${i}"></div><p class="what" id="lv-ce${i}w"></p></div>`).join('') || '<p class="dim" style="font-size:14px">No other result yet.</p>'}</div><div id="lv-evtab"></div>`;
    for (const k of Object.keys(L.html)) if (/^lv-(ce\d|evtab|h\d|clr|cspeed|cgrad|ckind|kindleg)/.test(k)) delete L.html[k]; [...charts.keys()].filter(k => /^lv-ce\d/.test(k)).forEach(k => charts.delete(k)); }
  const mini = (hid, id, title, key, yfmt, last) => { const d = pts.filter(q => q[key] != null).map(q => [q.step, q[key]]); set(hid, `${esc(title)} <span>${d.length ? esc(last(d[d.length - 1][1])) : ''}</span>`); set(id, chart(id, { h: 120, x0: 0, x1, y0: 0, ml: 56, series: [{ name: title.toLowerCase(), color: COL.s1, pts: d }], yfmt, label: title })); };
  mini('lv-h1', 'lv-clr', 'Learning rate', 'lr', v => v === 0 ? '0' : v.toExponential(1).replace('.0e', 'e').replace('e-', 'e−').replace('e+', 'e'), v => v === 0 ? '0' : v.toExponential(2).replace('e-', 'e−'));
  mini('lv-h2', 'lv-cspeed', 'Speed', 'tokens_per_s', short, v => `${int(v)} tokens a second`);
  mini('lv-h3', 'lv-cgrad', 'Gradient norm', 'grad_norm', v => fmt(v, 1), v => fmt(v, 2));
  const lf = pts.filter(q => q.loss_full != null).map(q => [q.step, q.loss_full]), ls = pts.filter(q => q.loss_short != null).map(q => [q.step, q.loss_short]);
  set('lv-h4', 'Training loss by kind of example'); set('lv-kindleg', lf.length || ls.length ? `<span><i style="background:${COL.s1}"></i>full builds</span><span><i style="background:${COL.s2}"></i>short tasks</span>` : '');
  set('lv-ckind', chart('lv-ckind', { h: 120, x0: 0, x1, y0: 0, ml: 56, label: 'Training loss by kind of example', series: [{ name: 'full builds', color: COL.s1, pts: lf }, { name: 'short tasks', color: COL.s2, pts: ls }], yfmt: v => fmt(v, 2) }));
  rest.forEach((m, i) => measure('lv-ce' + i, m, c, 150));
  /* the same numbers as a table: one row per checkpoint, scrolling inside its own box */
  const steps = [...new Set(M.flatMap(m => m.points.map(p => p[0])))].sort((a, b) => a - b);
  const lossAt = st => { const q = pts.filter(x => x.loss != null && x.step <= st); return q.length ? q[q.length - 1].loss : null; };
  set('lv-evtab', steps.length ? `<h3 style="margin-top:28px">The checkpoints as a table <span>newest first; scroll sideways for more columns</span></h3><div class="lvscroll"><table class="lvtab"><thead><tr><th>Step</th><th>Training loss</th>${M.map(m => `<th>${esc(mTitle(m))}</th>`).join('')}</tr></thead><tbody>${steps.slice().reverse().map(st => `<tr><td class="n">${int(st)}</td><td class="n">${lossAt(st) != null ? fmt(lossAt(st), 3) : ''}</td>${M.map(m => { const p = m.points.find(q => q[0] === st); return `<td class="n">${p ? esc(mText(m, p)) : ''}</td>`; }).join('')}</tr>`).join('')}</tbody></table></div>` : '');
}
/* the heart of the page: one row per held-out person, the photo and then the model's build at each checkpoint */
function renderLearn(c) {
  const S = c.samples || {}, steps = S.steps || [], people = S.people || [], el = $('lv-learn');
  if (!steps.length || !people.length) { set('lv-ln', ''); set('lv-lt', ''); return set('lv-learn', `<div class="lvempty"><b>No sample has been written yet.</b>After each checkpoint the model builds the same held-out people again. Their pictures line up here, one row per person, so the change from checkpoint to checkpoint can be seen.</div>`); }
  const w = el.clientWidth || 1200, cmin = w >= 1700 ? 132 : 108, fitN = Math.max(2, Math.floor((w - cmin - 14) / (cmin + 3))), shownN = L.allSteps ? steps.length : Math.min(steps.length, fitN),
    cw = L.allSteps ? cmin : Math.max(cmin, Math.min(shownN <= 4 ? 250 : w >= 1700 ? 190 : 140, Math.floor((w - 14) / (shownN + 1) - 3)));
  let cols = steps; if (!L.allSteps && steps.length > fitN) { const pick = new Set(); for (let i = 0; i < fitN; i++) pick.add(steps[Math.round(i * (steps.length - 1) / (fitN - 1))]); cols = steps.filter(x => pick.has(x)); }
  /* 26 Nov: the final model is also built, once, on evaluation people: with sets known, two groups under their own heads */
  const sets = S.sets || {}, ev = people.filter(p => sets[p] === 'eval'), dv = people.filter(p => sets[p] !== 'eval');
  const groups = ev.length ? [{ ids: dv, h: `Development people: built at every checkpoint (${plural(dv.length, 'person', 'people')})` },
    { ids: ev, h: `Evaluation people: built once, by the final model at step ${int(steps[steps.length - 1])} (${plural(ev.length, 'person', 'people')})` }].filter(g => g.ids.length) : [{ ids: people, h: '' }];
  const last = steps[steps.length - 1], many = groups.some(g => g.ids.length > 6);
  const hb = Object.values(S.held_back || {}).reduce((a, b) => a + b, 0);
  set('lv-ln', `${ev.length ? `${plural(dv.length, 'development person', 'development people')} and ${plural(ev.length, 'evaluation person', 'evaluation people')}` : plural(people.length, 'person', 'people')}, ${plural(steps.length, 'checkpoint')}; held-out means the model never trains on them; click any picture or box to read what the model wrote${hb ? `; ${plural(hb, 'sample')} not shown because of the place check` : ''}`);
  set('lv-lt', (steps.length > fitN ? `<a class="lvtoggle" data-lvall="steps">${L.allSteps ? 'Fit the checkpoints to the page' : `Show every checkpoint (${int(steps.length)})`}</a>` : '') + (many ? `<a class="lvtoggle" data-lvall="people">${L.allPeople ? `Show six people${groups.length > 1 ? ' of each set' : ''}` : `Show all ${int(people.length)} people`}</a>` : ''));
  const clip = t => t.length > 96 ? t.slice(0, 94).replace(/\s+\S*$/, '') + ' …' : t;
  const cell = (pid, st) => { const x = (S.cells[pid] || {})[st]; if (!x) return sets[pid] === 'eval' ? '<span class="no"></span>' : '<span class="no">not built at this checkpoint</span>';
    const tip = `Person ${esc(pnum(pid))} at step ${int(st)}: read what the model wrote`;
    return x.build ? `<a data-sample="${esc(pid)}|${st}" title="${tip}"><img src="${pic(x.build)}" alt="" loading="lazy" decoding="async"></a>`
      : `<a class="no why" data-sample="${esc(pid)}|${st}" title="${tip}"><b>No picture</b><span>${esc(clip(x.why || 'No reason was written.'))}</span><u>Open the sample</u></a>`; };
  const photo = pid => { const xs = Object.values(S.cells[pid] || {}), x = xs.find(v => v.photo); return x ? `<a data-box="${x.photo}" data-cap="Person ${esc(pnum(pid))}, the photo"><img src="${pic(x.photo)}" alt="" loading="lazy"></a>` : `<span class="no">${xs.some(v => v.held) ? 'photo held back' : 'no photo was written'}</span>`; };   /* 26 Nov: a person who never ran has no photo; it was not held back */
  set('lv-learn', `<div class="lvmx${L.allSteps ? ' scroll' : ''}" style="--cw:${cw}px;--k:${cols.length}"><div class="hd"><span>the photo</span>${cols.map(st => `<span class="${st === last ? 'new' : ''}">step ${int(st)}${st === last ? ', newest' : ''}</span>`).join('')}</div>
    ${groups.map(g => (g.h ? `<div class="grp">${esc(g.h)}</div>` : '') + (L.allPeople ? g.ids : g.ids.slice(0, 6)).map(pid => `<div class="rw"><div class="ph">${photo(pid)}<b>${esc(pnum(pid))}</b></div>${cols.map(st => `<div class="${st === last ? 'new' : ''}">${cell(pid, st)}</div>`).join('')}</div>`).join('')).join('')}</div>`);
  if (L.allSteps) { const m = el.querySelector('.lvmx'); if (m && !L.scrolled) { m.scrollLeft = m.scrollWidth; L.scrolled = true; } }
}
/* one sample, large: photo, build, the numbers and the trace the model wrote; left and right step through the checkpoints */
async function openSample(pid, st) {
  const c = L.st && L.st.train && L.st.train.current; if (!c) return; const S = c.samples, steps = S.steps.filter(x => (S.cells[pid] || {})[x]);
  L.sample = { pid, st: +st, run: c.name }; let b = $('lvsample'); if (!b) { b = document.createElement('div'); b.id = 'lvsample'; document.body.appendChild(b); }
  const x = (S.cells[pid] || {})[st] || {}, i = steps.indexOf(+st);
  b.hidden = false; document.body.classList.add('noscroll');
  b.innerHTML = `<div class="in"><header><div><b>Person ${esc(pnum(pid))}</b> at step ${int(st)}${x.ended ? `, ${esc(x.ended)}` : ''}${c.fake ? ' <span class="lvmark fake">FAKE run</span>' : ''}</div>
      <nav>${i > 0 ? `<a data-sample="${esc(pid)}|${steps[i - 1]}">Earlier checkpoint (left arrow)</a>` : ''}${i < steps.length - 1 ? `<a data-sample="${esc(pid)}|${steps[i + 1]}">Later checkpoint (right arrow)</a>` : ''}<a data-lvsclose="1">Close (Esc)</a></nav></header>
    <div class="bd"><div class="pics"><figure>${x.photo ? `<img src="${pic(x.photo, 'm')}" alt="">` : `<span class="no">${x.held ? 'held back by the place check' : 'no photo was written'}</span>`}<figcaption>The photo</figcaption></figure><figure>${x.build ? `<img src="${pic(x.build, 'm')}" alt="">` : `<span class="no why"><b>No picture of a build</b><span>${esc(x.why || '')}</span></span>`}<figcaption>The model's build at step ${int(st)}${c.fake ? ', from a FAKE run' : ''}</figcaption></figure>
      <dl id="lvnums"><dt class="dim">Reading the numbers</dt></dl></div>
      <div class="tr"><h3>What the model wrote</h3><pre id="lvtrace">Reading the trace</pre></div></div></div>`;
  try { const r = await fetch(`/api/live/sample?run=${encodeURIComponent(c.name)}&step=${st}&person=${encodeURIComponent(pid)}`, { cache: 'no-store' }); const d = r.ok ? await r.json() : null;
    if (!(L.sample && L.sample.pid === pid && L.sample.st === +st)) return;
    $('lvtrace').textContent = d && d.trace != null ? d.trace : 'No trace was written for this sample.';
    $('lvnums').innerHTML = ((d && d.numbers) || []).map(n => `<dt>${esc(n.k)}</dt><dd>${esc(n.v)}${n.what ? `<small>${esc(n.what)}</small>` : ''}</dd>`).join('') || '<dt class="dim">No numbers were written for this sample.</dt>';
  } catch (e) { if ($('lvtrace')) $('lvtrace').textContent = 'The trace did not load.'; }
}
function closeSample() { const b = $('lvsample'); if (b && !b.hidden) { b.hidden = true; L.sample = null; document.body.classList.remove('noscroll'); } }
document.addEventListener('click', e => {
  const t = e.target.closest('[data-sample], [data-lvsclose], [data-lvall]'); if (!t) { if (e.target.id === 'lvsample') closeSample(); return; }
  if (t.dataset.sample) { e.preventDefault(); const [pid, st] = t.dataset.sample.split('|'); openSample(pid, st); }
  else if (t.dataset.lvall) { if (t.dataset.lvall === 'steps') { L.allSteps = !L.allSteps; L.scrolled = false; } else if (t.dataset.lvall === 'zoom') L.lossZoom = !L.lossZoom; else L.allPeople = !L.allPeople; render(); }
  else closeSample();
});
document.addEventListener('toggle', e => { if (e.target.id === 'lv-all' && L.allOpen !== e.target.open) { L.allOpen = e.target.open; if (L.open && L.st) render(); } }, true);
document.addEventListener('keydown', e => { if (!L.sample) return; if (e.key === 'Escape') return closeSample();
  const c = L.st && L.st.train && L.st.train.current; if (!c) return; const steps = c.samples.steps.filter(x => (c.samples.cells[L.sample.pid] || {})[x]), i = steps.indexOf(L.sample.st);
  if (e.key === 'ArrowLeft' && i > 0) openSample(L.sample.pid, steps[i - 1]); if (e.key === 'ArrowRight' && i < steps.length - 1) openSample(L.sample.pid, steps[i + 1]); });

window.LivePage = {
  open(sets) { L.sets = sets || []; if (!L.open) { L.open = true; L.first = true; shell(); } if (L.st) render(); poll(); clearInterval(L.tick); L.tick = setInterval(() => { if (L.open) { renderWhen(); fillAgo(); } }, 1000); },
  close() { L.open = false; clearInterval(L.tick); closeBox(); closeSample(); },
  start() { if (!L.timer) { poll(); L.timer = setInterval(poll, POLL_MS); } },             /* the header's mark stays current on every view */
  rerender: () => { if (L.open) render(); }
};
})();
