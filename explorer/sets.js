/* Synthetic Data Explorer, the sets of people with hair (R3b and every set made the same way). One page, five views:
   People (the wall), One person, What varies, Traces, Model. No library, no outside request: everything comes from
   this server's /api/sets, /api/s/<set>/... and /s/<set>/img|thumb/... The one thing the page writes is a review
   flag ("defect" + a note), sent to POST /api/s/<set>/flag. */
'use strict';
(() => {
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (v, d = 2) => v == null || Number.isNaN(+v) ? '?' : (Math.round(v * 10 ** d) / 10 ** d).toLocaleString('en-US', { maximumFractionDigits: d }).replace('-', '−');
const int = v => v == null ? '?' : Math.round(v).toLocaleString('en-US');
const pct = (a, b, d = 0) => b ? fmt(100 * a / b, d) + ' %' : '?';
const plural = (n, w, ws) => `${int(n)} ${n === 1 ? w : (ws || w + 's')}`;
const words = s => String(s ?? '').replace(/_/g, ' ');
const cap1 = s => { s = String(s ?? ''); return s ? s[0].toUpperCase() + s.slice(1) : s; };
const sgn = (v, unit = '', d = 1) => v == null ? '?' : (v > 0 ? '+' : v < 0 ? '−' : '') + fmt(Math.abs(v), d) + unit;
const pnum = id => String(id || '').replace(/^dev/, '');
const median = a => { const b = a.filter(x => x != null).sort((x, y) => x - y); return b.length ? (b.length % 2 ? b[(b.length - 1) / 2] : (b[b.length / 2 - 1] + b[b.length / 2]) / 2) : null; };
const span = a => { a = a.filter(x => x != null && Number.isFinite(x)); if (!a.length) return '?'; const lo = Math.min(...a), hi = Math.max(...a); return lo === hi ? int(lo) : `${int(lo)} to ${int(hi)}`; };
const HFAM = { straight: 'Straight', wavy: 'Wavy', curly: 'Curly', coily: 'Coily', none: 'No hair' };
const ANGLE = { front: 'front', threequarter: 'three-quarter', profile: 'profile', high: 'from above', low: 'from below', close: 'close-up' };
const CAM = { v1: 'Near the front', v2: 'Wider range (v2)' };
const CHUNK = 240;                                 /* tiles drawn at once; the next lot comes when the end scrolls near */
const BUILT_KIND = { own: 'The finished head in the scene the build set up itself: its last own picture. Not a copy of the photo\'s camera or light', match: 'Head the script built, in the view and light of photo 1', render: 'Head the script built (last render)', final: 'Check shot after the task', start: 'Short tasks only: no full build of this person is in the set. This is the head one of their short tasks starts from' };
const BLK = { train: 'training', heldout: 'held out', eval: 'eval', test_full: 'test, full builds', test_small: 'test, short tasks', dev: 'dev' };
const TONE_OPEN = 'planted tone, not put right';   /* the one name of a planted skin tone that no later cell sets back */
/* Round A sets (the server says format 'round_a'): builds from references that look like real photos. A "match" picture
   copies the photo's own camera and light from the photo's data, so it is never the scene the build set up itself. */
const MATCH_WORDS = 'same camera and light as the photo (copied from the photo\'s data)', OWN_WORDS = 'the build\'s own scene';
const RA_BUILD = 'The build: the finished head in the scene the build set up itself (its last own picture)';
const UNK = { framing: 'Framing', lens: 'Lens', pitch: 'Camera tilt', light: 'Lamps, white balance, exposure', place: 'Place', none: 'Nothing left out' };
/* Round B (24 Nov): the face controls are read from one front photo with the face at rest (the read-out) */
const FREAD = { ref1: 'The main photo', ref2: 'Photo 2', ref3: 'Photo 3', none: 'No photo could be read: no face edit' };
const DROP_MORE = { dropped_flat_picture: 'A picture of the example is flat (all black or one colour) or cannot be opened' };
const DROP_ORDER = ['kept', 'place_light_differs', 'final_cheek_gap', 'failed_cell', 'tone_not_set_back', 'invisible_fault', 'other'];
const dropWhy = (k, long) => ((S.W.dropped_why || {})[k] || {})[long ? 'long' : 'short'] || words(k);
const dropShort = d => d.why.map(k => dropWhy(k)).join(', ');
const PMODE = { given: 'Named', studio: 'Built studio lights, no place', words: 'A kind and a cue word', kind: 'Not noted' };
const EXPRW = { smile: 'closed smile', smile_teeth: 'smile showing teeth', neutral: 'at rest' };
const RA_KEY = { pair: 'Each pair: reference photo 1 on the left; on the right the finished head in the scene the build set up itself (its last own picture, not a copy of the photo\'s camera or light). Click a pair to look closer.',
  refs: 'Every reference photo of each person: the main photo first (it can be off-centre, loose or tight, rolled, turned, or carry an expression), then one or two more. Click to look closer.',
  built: 'Only the finished head, in the scene the build set up itself. Click to look closer.' };

const S = { sets: [], old: false, set: null, W: null, rows: [], byId: new Map(), list: [], flags: {}, canFlag: false, view: 'people',
  f: { q: '', facets: {}, sort: '' }, show: 'pair', size: 'm', open: {}, pid: null, P: null, tab: 'full', seen: 'story', wallN: CHUNK,
  vblock: '', tr: { id: null, data: null, mode: 'seen', kind: '', block: '', q: '' }, M: null, mf: { kind: '', exact: '' }, mopen: null,
  loupe: null, cache: new Map(), lastPid: {}, sessPid: {}, seenIds: {}, lastWall: {}, mixOpen: null };
try { const p = JSON.parse(localStorage.getItem('sdx3') || '{}'); if (p.show) S.show = p.show; if (p.size) S.size = p.size; if (p.lastPid) S.lastPid = p.lastPid; } catch (e) { /* private mode */ }
try { const p = JSON.parse(localStorage.getItem('sdx3seen') || '{}'); if (p && typeof p === 'object') S.seenIds = p; } catch (e) { /* private mode */ }
/* "looked at": a convenience of this browser only (the review's result is the flags, which the server keeps) */
const seenList = () => Array.isArray(S.seenIds[S.set]) ? S.seenIds[S.set] : (S.seenIds[S.set] = []);
const isSeen = id => seenList().includes(id);
const saveSeen = () => { try { localStorage.setItem('sdx3seen', JSON.stringify(S.seenIds)); } catch (e) { /* ignore */ } };
function markSeen(id) { if (!id || isSeen(id)) return; seenList().push(id); saveSeen(); }
const save = () => { try { localStorage.setItem('sdx3', JSON.stringify({ show: S.show, size: S.size, lastPid: S.lastPid })); } catch (e) { /* ignore */ } };

async function getJSON(url) { const r = await fetch(url, { cache: 'no-store' }); if (!r.ok) throw new Error(String(r.status)); return r.json(); }
const img = k => `/s/${S.set}/img/${k}`;
const th = (k, s = 'm') => `/s/${S.set}/thumb/${s}/${k}`;
const refKeys = r => r.refs || [];
const hairWords = v => String(((S.W.evidence.style_table || {})[v] || {}).plain || words(v || '')).replace(/^an? /, '');

/* ------------------------------------------------------------------ labels */
const L = {
  block: v => (S.W.blocks.find(b => b.key === v) || {}).label || cap1(words(v)),
  hfam: v => HFAM[v] || 'Not recorded',
  hair: v => v ? cap1(hairWords(v)) : 'No hair',
  hlen: v => v ? cap1(v) : 'No hair',
  hcol: v => S.W.hair_colours[v] || cap1(words(v || 'not recorded')),
  grey: v => ({ none: 'No grey', some: 'Some grey', much: 'Half grey or more' }[v]),
  tone: v => S.W.tones[v] || cap1(words(v || 'not recorded')),
  age: v => v ? v + ' wrinkles' : 'Not recorded',
  stubble: v => v === 'None' ? 'No stubble' : v ? v + ' stubble' : 'Not recorded',
  iris: v => S.W.iris_words[v] || cap1(words(v || 'not recorded')),
  light: v => v === 'built' ? 'Built studio lights' : S.W.places[v] || cap1(words(v || 'not recorded')),
  lsrc: v => ({ hdri: 'A photographed place', rig: 'Built studio lights' }[v] || 'Not recorded'),
  angle: v => cap1(ANGLE[v] || words(v)),
  sfam: v => v === 'any' ? 'Before and after' : v ? (S.W.kinds.find(k => k.key === v) || {}).label || cap1(words(v)) : 'No short task',
  flag: v => ({ flagged: 'Flagged as defect', clear: 'Not flagged', unseen: 'Not looked at yet', seen: 'Looked at' }[v]),
  has: v => ({ full: 'Has a full build', nofull: 'No full build', slip: 'Build has a planted skin tone', tone_off: 'Ends in another skin tone', tex_off: 'Ends with another texture set' }[v]),
  fix: v => FIXS[v] || cap1((S.W.fault_words || {})[v] || words(v)),
  cam: v => CAM[v] || 'Not recorded',
  unk: v => UNK[v] || cap1(words(v)),
  pmode: v => PMODE[v] || cap1(words(v)),
  refu: v => v === 'none' ? 'No measure refused' : refusalWhy(v),
  pexpr: v => ({ expr: 'With an expression', rest: 'Face at rest' }[v] || v),
  fread: v => FREAD[v] || cap1(words(v)),
  drop: v => v === 'kept' ? 'Kept' : 'Dropped: ' + dropWhy(v),
  pend: v => ({ posed: 'A later photo\'s expression (photo 1 at rest)', asphoto: 'No such mismatch' }[v] || v),
};
/* how the wall can be ordered: [key, label, value of a row (null: goes last), largest first?, how a tile says it] */
const SORTS = [
  ['', 'Person number', null, false, null],
  ['gap_d', 'Hidden-fit gap on the old fit points (mostly teeth and mouth), largest first', r => r.full ? r.fit_end : null, true, r => fmt(r.fit_end, 2) + ' mm'],
  ['gap_a', 'Hidden-fit gap on the old fit points (mostly teeth and mouth), smallest first', r => r.full ? r.fit_end : null, false, r => fmt(r.fit_end, 2) + ' mm'],
  ['seen_d', 'Gap to the true head on the seen face after the build, largest first', r => r.seen_end, true, r => seenTile(r)],
  ['seen_a', 'Gap to the true head on the seen face after the build, smallest first', r => r.seen_end, false, r => seenTile(r)],
  ['seen_g', 'Gap to the true head on the seen face: closed most by the build first', r => r.seen_end != null && r.seen_start != null ? r.seen_start - r.seen_end : null, true, r => seenTile(r)],
  ['de_d', 'End cheek colour gap, largest first', r => r.de, true, r => 'ΔE ' + fmt(r.de, 2)],
];
const SORT = Object.fromEntries(SORTS.map(x => [x[0], x]));
function seenTile(r) { return r.seen_start != null && r.seen_start === r.seen_end ? fmt(r.seen_end, 2) + ' mm, face not edited' : (r.seen_start != null ? fmt(r.seen_start, 2) + ' to ' : '') + fmt(r.seen_end, 2) + ' mm'; }
/* one person's gap to the true head on the seen face, in words (the build agent's own table) */
function seenLine(g, dropped) {
  if (!g || (g.built_front == null && g.built_3d == null)) return '';
  const one = (name, a, b) => b == null ? '' : `${name} ${a != null ? `from <b>${fmt(a, 2)} mm</b> at the start head to ` : ''}<b>${fmt(b, 2)} mm</b> built${a != null && a > 0 ? ` (${b <= a ? 'closed by' : 'wider by'} ${fmt(100 * Math.abs(a - b) / a, 0)} %)` : ''}`;
  const parts = [one('front view', g.start_front, g.built_front), one('in 3-D', g.start_3d, g.built_3d)].filter(Boolean);
  return `<p class="fitline seen"><b>Gap to the true head on the seen face:</b> ${parts.join('; ')}. It is the mean distance between this person's true head and ${dropped ? 'the dropped build' : 'the build'}${g.points ? ` over ${int(g.points)} points of the head skin a photo can see` : ''}; smaller is closer${g.face_edits === 0 ? '; this build made no face edit, so its head is the start head' : g.face_edits != null ? `; the build made ${plural(g.face_edits, 'face edit')}` : ''}.</p>`;
}
const greyOf = r => r.grey == null ? null : r.grey <= 0 ? 'none' : r.grey < 0.5 ? 'some' : 'much';
const personFlags = id => Object.values(S.flags).filter(f => f.person === id);
/* [key, title, values of a row, fixed order or null, hint] */
// short names of the planted faults, for the narrow filter column; the person page spells each one out
const FIXS = { framing: 'Head size', offset: 'Head position', yaw: 'View turn', light_side: 'Light side', light_strength: 'Light strength', hair_style: 'Hair style', hair_missing: 'Hair left out',
  hair_present: 'Unwanted hair', hair_colour: 'Hair colour', hair_grey: 'Grey share', iris: 'Iris colour', texture: 'Skin texture', feature: 'Face feature', tone: 'Planted skin tone',
  lighter_share: 'Skin fine-tune', expr_name: 'Expression', expr_strength: 'Expression strength', none: 'No fault' };
const FACETS = [
  ['flag', 'Review', r => [personFlags(r.id).length ? 'flagged' : 'clear', isSeen(r.id) ? 'seen' : 'unseen'], ['flagged', 'unseen', 'seen'], 'Flags are kept by the server. "Looked at" is remembered by this browser: a person counts once opened large or as a page.'],
  ['block', 'Block', r => [r.block], null, 'Which part of the data a person belongs to.'],
  ['fix', 'Planted fault', r => r.full ? ((r.planted || []).length ? [...new Set(r.planted.map(fixKey))] : ['none']) : [], ['framing', 'offset', 'yaw', 'light_side', 'light_strength', 'hair_style', 'hair_missing', 'hair_present', 'hair_colour', 'hair_grey', 'iris', 'texture', 'feature', 'tone', 'lighter_share', 'expr_name', 'expr_strength', 'none'], 'Not a defect. A share of the builds carry a fault planted on purpose: one value is written wrong, the picture shows it, and a later cell puts it right. The tile says "fix shown". Each row is one kind of fault.'],
  ['unk', 'Not noted in the task', r => r.ra && r.ra.unknown ? (r.ra.unknown.length ? r.ra.unknown : ['none']) : [], ['framing', 'lens', 'pitch', 'light', 'place', 'none'], 'Capture facts of photo 1 that the task left out ("not noted"). A build can miss more than one.'],
  ['pmode', 'Place in the task', r => r.ra && r.ra.place ? [r.ra.place] : [], ['given', 'studio', 'words', 'kind'], 'How the task gave the place the photo was taken in: by name, as a kind with one cue word, or not at all.'],
  ['refu', 'Refused measure', r => r.ra && r.ra.refused ? (r.ra.refused.length ? r.ra.refused : ['none']) : [], null, 'A measure that gave no reading in this build, by its reason. Kept as it happened: not a defect.'],
  ['fread', 'Face read from the photo', r => r.ra && r.ra.readout ? [r.ra.readout] : [], ['ref1', 'ref2', 'ref3', 'none'], 'One measure reads the face controls from a front photo with the face at rest, and the build sets each once. It asks the main photo first, then each later photo in turn. Where every photo is refused, no face control is set from a photo.'],
  ['drop', 'Full build in the export', r => r.dropped ? r.dropped.why : r.full && ((S.W.evidence || {}).ra || {}).made ? ['kept'] : [], DROP_ORDER, 'The export left some full builds out. They are shown here, marked "dropped" with the reason, and are not in the training data.'],
  ['pend', 'Final picture', r => r.ra && r.ra.ends_posed != null && (r.ra.expr_cell || []).length ? [r.ra.ends_posed ? 'posed' : 'asphoto'] : [], ['posed', 'asphoto'], 'Builds that set an expression. In some, photo 1 shows a face at rest, the build sets the expression of a later photo, and its last picture still carries it.'],
  ['pexpr', 'Main photo', r => r.ra && r.ra.photo_expr && r.ra.photo_expr.length ? [r.ra.photo_expr[0] ? 'expr' : 'rest'] : [], ['expr', 'rest'], 'Whether photo 1 shows an expression or a face at rest.'],
  ['sfam', 'Short task', r => (r.shorts || []).length ? ['any', ...new Set(r.shorts.map(x => x.fam))] : [''], null, 'Pick a kind to see its tasks on the wall: the head before and after, with the instruction.'],
  ['hfam', 'Hair', r => [r.hfam || ''], ['straight', 'wavy', 'curly', 'coily', 'none'], ''],
  ['hcol', 'Hair colour', r => [r.hcol || ''], ['black', 'dark_brown', 'brown', 'light_brown', 'blond', 'red'], 'The class of the drawn melanin and red share. The brows take the same colour.'],
  ['tone', 'Skin tone', r => [r.tone || ''], ['T1_light', 'T2_medium', 'T3_tan', 'T4_deep'], ''],
  ['age', 'Skin age', r => [r.age || ''], ['Low', 'Medium', 'High'], 'The wrinkle level of the person\'s skin texture: the only age signal in the data. There is no age in years.'],
  ['iris', 'Iris', r => [r.iris || ''], ['dark_brown', 'brown', 'hazel', 'amber', 'green', 'blue', 'grey'], ''],
  ['light', 'Light', r => [r.light || ''], ['home', 'office', 'studio', 'built', 'park_nature', 'beach_mountain', 'night'], 'What lights the reference photos: a kind of photographed place, or studio lights built in the scene.'],
  ['hair', 'Hair style', r => [r.hair || ''], null, 'One stored hair piece per style, placed on every head that gets it.'],
  ['grey', 'Grey', r => [greyOf(r) || ''], ['none', 'some', 'much'], ''],
  ['cam', 'Photo 1 camera', r => [r.cam || ''], ['v1', 'v2'], 'How photo 1 was drawn. Near the front: the first camera range. Wider range (v2): a wider turn and tilt for photo 1, and the extra photo drawn as a three-quarter view, a profile, or a view from above or below.'],
  ['angle', 'Other photos', r => r.angles || [], ['threequarter', 'profile', 'high', 'low', 'close'], ''],
  ['has', 'Build', r => [r.full ? 'full' : 'nofull'].concat(r.slip ? ['slip'] : [], r.tone_end ? ['tone_off'] : [], r.tex_end ? ['tex_off'] : []), ['full', 'nofull', 'slip', 'tone_off', 'tex_off'], 'The last two compare what the build ends with against what the person was drawn with.'],
];
const FKEY = Object.fromEntries(FACETS.map(f => [f[0], f]));
const isRA = () => !!(S.W && S.W.format === 'round_a');
const refusalWhy = k => ((((S.W.evidence || {}).ra || {}).refusals || []).find(x => x.key === k) || {}).short || cap1(words(k));

/* ------------------------------------------------------------------ boot, sets, routing */
function parseHash() {
  const h = location.hash.replace(/^#\/?/, ''), [path, query] = h.split('?'), parts = path.split('/').filter(Boolean);
  return { parts, q: new URLSearchParams(query || '') };
}
const base = () => '#/' + S.set;
function wallHash(f = S.f) {
  const q = new URLSearchParams(); if (f.q) q.set('q', f.q); if (f.sort) q.set('sort', f.sort);
  for (const [k, vs] of Object.entries(f.facets)) if (vs && vs.length) q.set(k, vs.join('~'));
  const s = q.toString(); return base() + '/people' + (s ? '?' + s : '');
}
const homeWall = () => base() + '/people' + (S.rows.some(r => r.block === 'train') ? '?block=train' : '');
const withFacet = (k, v) => wallHash({ q: '', sort: '', facets: { [k]: [v] } });
function go(hash) { if (location.hash === hash) route(); else location.hash = hash; }

async function boot() {
  try { const r = await getJSON('/api/sets'); S.sets = r.sets; S.old = r.old; S.oldName = r.old_name; S.oldNote = r.old_note; S.live = !!r.live && !!window.LivePage; } catch (e) { $('wall').innerHTML = '<p class="err">The explorer server did not answer. Is it still running?</p>'; return; }
  if (S.live) { $('livelink').hidden = false; window.LivePage.start(); }
  renderSwitch(); route();
}
/* the Live page (live.js): the data run and the training as they happen. It belongs to no set. */
function showLive() {
  for (const v of ['people', 'person', 'varies', 'traces', 'model']) { $('v-' + v).hidden = true; $('v-' + v).classList.remove('loading'); }
  const prev = S.view; S.view = 'live'; closeLoupe(true); closeFlag(); $('v-live').hidden = false; document.body.classList.add('onlive'); $('livelink').classList.add('on');
  const key = S.set || (S.sets.find(s => s.people > 0) || S.sets[0] || {}).key;
  document.querySelectorAll('#nav a').forEach(a => { a.classList.remove('on'); const v = a.dataset.v; if (!a.getAttribute('href') && key) a.href = '#/' + key + (v === 'people' ? '' : '/' + (v === 'person' ? 'p' : v)); });
  renderSwitch(); document.title = 'Synthetic Data Explorer: Live'; window.LivePage.open(S.sets);
  if (prev !== 'live') window.scrollTo(0, 0);
}
function leaveLive() { if (!S.live) return; $('v-live').hidden = true; document.body.classList.remove('onlive'); $('livelink').classList.remove('on'); window.LivePage.close(); }
function renderSwitch() {
  $('setsw').innerHTML = S.sets.map(s => `<button data-set="${esc(s.key)}" class="${s.key === S.set && S.view !== 'live' ? 'on' : ''}" title="${esc(s.name + (s.note ? ': ' + s.note : ''))}">${esc(s.name)}<span class="num">${int(s.people)}</span></button>`).join('') +
    (S.old ? `<a href="/r3a" title="${esc(S.oldNote || 'An older set, kept for reference.')}">${esc(S.oldName || 'Older set')}</a>` : '');
}
async function loadSet(key, force) {
  if (S.set === key && S.W && !force) return true;
  S.set = key; S.W = null; S.P = null; S.M = null; S.tr.data = null; S.tr.id = null;
  let w, fl;
  try { [w, fl] = await Promise.all([getJSON(`/api/s/${key}/wall`), getJSON(`/api/s/${key}/flags`)]); } catch (e) { $('wall').innerHTML = '<p class="err">This set did not load. Is the server still running?</p>'; return false; }
  if (S.set !== key) return false;
  S.W = w; S.rows = w.rows; S.byId = new Map(w.rows.map(r => [r.id, r])); S.flags = fl.flags || {};
  const asks = new Map(w.rows.flatMap(r => (r.shorts || []).map(x => [x.id, x.ask]))); for (const x of w.recs) if (x.ask == null) x.ask = asks.get(x.id) || '';
  S.canFlag = !!(S.sets.find(s => s.key === key) || {}).can_flag;
  for (const r of S.rows) r._hay = [r.id, pnum(r.id), L.block(r.block), L.hfam(r.hfam), L.hair(r.hair), r.hair, L.hcol(r.hcol) + ' hair', L.tone(r.tone) + ' skin', L.iris(r.iris) + ' eyes', L.light(r.light), (r.shorts || []).map(x => L.sfam(x.fam) + ' ' + x.ask).join(' '), (r.planted || []).map(x => x.what).join(' '), (r.lkinds || []).join(' ')].join(' ').toLowerCase();
  document.title = 'Synthetic Data Explorer: ' + w.name; renderSwitch(); renderChrome(); return true;
}
function renderChrome() {
  const s = S.sets.find(x => x.key === S.set) || {}, fv = Object.values(S.flags), n = new Set(fv.map(f => f.person)).size, npic = fv.filter(f => f.picture).length;
  $('setline').textContent = S.W ? `${int(S.rows.length)} people, ${int(S.W.recs.length)} examples` : s.name || '';
  $('flagc').innerHTML = S.canFlag ? `<i></i><b class="num">${int(n)}</b> flagged${npic ? `, ${plural(npic, 'picture')}` : ''}` : '';
  $('flagc').title = `${plural(n, 'person', 'people')} with a flag: ${plural(fv.length - npic, 'flag')} on a whole person, ${plural(npic, 'flag')} on one picture. Click to list them with their notes.`; $('flagc').href = withFacet('flag', 'flagged');
  $('flagc').classList.toggle('some', n > 0);
  document.querySelectorAll('#nav a').forEach(a => { const v = a.dataset.v; a.href = v === 'people' ? S.lastWall[S.set] || base() : base() + '/' + (v === 'person' ? 'p' : v); a.hidden = v === 'model' && S.W && !S.W.has_model; });
}
async function route() {
  const { parts, q } = parseHash();
  if (parts[0] === 'live' && S.live) return showLive();
  if (S.view === 'live') { S.view = null; leaveLive(); renderSwitch(); if (S.W) document.title = 'Synthetic Data Explorer: ' + S.W.name; }
  let key = parts[0]; if (!S.sets.some(s => s.key === key)) { key = (S.sets.find(s => s.people > 0) || S.sets[0] || {}).key; if (!key) return; history.replaceState(null, '', '#/' + key); return route(); }
  const v0 = parts[1] || 'people', view = { people: 'people', p: 'person', varies: 'varies', traces: 'traces', model: 'model' }[v0] || 'people';
  const fresh = S.set !== key; if (fresh) { for (const v of ['people', 'person', 'varies', 'traces', 'model']) $('v-' + v).classList.add('loading'); }
  if (!await loadSet(key)) return;
  if (!parts[1]) { history.replaceState(null, '', homeWall()); return route(); }      /* a set opens on its training block */
  for (const v of ['people', 'person', 'varies', 'traces', 'model']) { $('v-' + v).hidden = v !== view; $('v-' + v).classList.remove('loading'); }
  document.querySelectorAll('#nav a').forEach(a => a.classList.toggle('on', a.dataset.v === view));
  const prev = S.view; S.view = view; closeLoupe(true); closeFlag();
  if (view === 'people') {
    const f = { q: q.get('q') || '', facets: {}, sort: SORT[q.get('sort')] ? q.get('sort') : '' }; for (const [k] of FACETS) if (q.get(k)) f.facets[k] = q.get(k).split('~');
    S.f = f; S.lastWall[S.set] = location.hash; if ($('q').value !== f.q) $('q').value = f.q; renderChrome(); renderPeople();
  } else if (view === 'person') {
    const pid = parts[2] || S.sessPid[S.set] || (S.rows.find(r => r.block === 'train' && r.full && r.short && !r.out) || S.rows.find(r => r.full && r.short) || S.rows[0] || {}).id;
    if (pid && !parts[2]) history.replaceState(null, '', base() + '/p/' + pid);
    if (pid) S.sessPid[S.set] = pid;                         /* "One person" comes back to the person open in this visit */
    openPerson(pid, parts[3], parts[4]);
  } else if (view === 'varies') { S.vblock = q.get('block') || ''; renderVaries(); }
  else if (view === 'traces') openTraces(parts[2], q);
  else if (view === 'model') openModel(q);
  if (view !== prev || view !== 'people') window.scrollTo(0, view === 'people' ? (S.wallY || 0) : 0);
}

/* ------------------------------------------------------------------ people: the strip and the wall */
function matches(r, f, skip) {
  for (const [k, vs] of Object.entries(f.facets)) { if (k === skip || !vs || !vs.length) continue; const have = FKEY[k][2](r); if (!vs.some(v => have.includes(v))) return false; }
  if (f.q) for (const w of f.q.toLowerCase().split(/\s+/)) if (w && !r._hay.includes(w)) return false;
  return true;
}
function facetCounts(k) {
  const m = new Map(); for (const r of S.rows) { if (!matches(r, S.f, k)) continue; for (const v of FKEY[k][2](r)) m.set(v, (m.get(v) || 0) + 1); } return m;
}
function irisChip(v) { const rs = S.rows.filter(r => r.iris === v && r.iris_rgb).sort((a, b) => a.imel - b.imel); return rs.length ? rs[rs.length >> 1].iris_rgb : null; }
function renderStrip() {
  const out = [];
  for (const [k, title, , order, hint] of FACETS) {
    if (k === 'flag' && !S.canFlag) continue;
    const m = facetCounts(k), sel = S.f.facets[k] || [];
    let keys = order ? order.filter(v => m.has(v) || sel.includes(v)) : [...m.keys()].sort((a, b) => (m.get(b) || 0) - (m.get(a) || 0) || String(a).localeCompare(String(b)));
    if (k === 'block') keys = S.W.blocks.map(b => b.key).filter(v => m.has(v) || sel.includes(v));
    if (k === 'sfam') keys = (m.has('any') ? ['any'] : []).concat(S.W.kinds.map(x => x.key).filter(v => m.has(v)), [...m.keys()].filter(v => v && v !== 'any' && !S.W.kinds.some(x => x.key === v)), m.has('') ? [''] : []);
    if (order) for (const v of m.keys()) if (!keys.includes(v)) keys.push(v);
    if (k === 'flag') keys = ['flagged', 'unseen', 'seen'].filter(v => v === 'flagged' || (m.has(v) && seenList().length));
    if (!keys.length || (keys.length === 1 && keys[0] === '' )) continue;
    const max = k === 'flag' ? Math.max(1, S.rows.length) : Math.max(1, ...keys.map(v => m.get(v) || 0)), long = (k === 'hair' || keys.length > 9) && !S.open[k] && !sel.length;
    const shown = long ? (k === 'hair' ? [] : keys.slice(0, 7)) : keys;
    out.push(`<div class="fg${sel.length ? ' has' : ''}"><h3 title="${esc(hint)}">${esc(title)}${sel.length ? `<button class="fclear" data-fclear="${k}">clear</button>` : ''}</h3>` + shown.map(v => {
      const n = m.get(v) || 0, chip = k === 'iris' ? irisChip(v) : null;
      return `<button class="fr${sel.includes(v) ? ' on' : ''}${n ? '' : ' zero'}" data-f="${k}" data-v="${esc(v)}"${k === 'block' ? ` title="${esc((S.W.blocks.find(b => b.key === v) || {}).blurb || '')}"` : ''}><span class="l" title="${esc(L[k](v))}">${chip ? `<i class="sw" style="background:${esc(chip)}"></i>` : ''}${esc(L[k](v))}</span><i class="bar"><i style="width:${(100 * n / max).toFixed(1)}%"></i></i><b class="num">${int(n)}</b></button>`;
    }).join('') + (long ? `<button class="fmore" data-fopen="${k}">${k === 'hair' ? `show the ${keys.length} styles` : `all ${keys.length}`}</button>` : '') + (k === 'flag' && seenList().length ? '<button class="fmore" data-seenreset="1" title="Start the looked-at count again. Flags stay.">forget what I looked at</button>' : '') + '</div>');
  }
  $('facets').innerHTML = out.join('');
}
const fixKey = x => x.stage === 'tone' ? 'tone' : x.kind || x.stage;
const outWords = r => r.out ? 'Not trained on: ' + ((S.W.out_words || {})[r.out] || words(r.out)) : '';
/* the planted fault a tile shows as a pair when the wall is filtered by planted faults */
function faultOf(r) { const sel = (S.f.facets.fix || []).filter(v => v !== 'none'); return sel.length && S.show !== 'refs' ? (r.planted || []).find(x => sel.includes(fixKey(x)) && x.wrong && x.fixed) : null; }
function tileHTML(r) {
  const fl = personFlags(r.id), refs = refKeys(r), sz = S.size === 's' || (S.size === 'm' && S.show !== 'built') ? 's' : 'm', pf = faultOf(r);
  const startOnly = r.built_kind === 'start', noFull = !r.full;
  const pic = (k, lab) => `<span class="tc"><img loading="lazy" decoding="async" src="${th(k, sz)}" alt="">${lab ? `<i>${lab}</i>` : ''}</span>`, none = txt => `<span class="tc"><span class="nopic ntxt">${txt}</span></span>`;
  let cells;
  if (pf) cells = pic(pf.wrong, 'wrong on purpose') + pic(pf.fixed, pf.unfixed ? 'end of the build, not put right' : 'put right');
  else if (S.show === 'refs') cells = [0, 1, 2].map(k => refs[k] ? pic(refs[k], '') : none(k === 2 && refs.length === 2 ? 'two photos' : 'no photo')).join('');
  else { const right = r.built ? pic(r.built, startOnly ? 'start head of a short task' : '') : none(noFull ? 'short tasks only; they render no picture' : 'this build renders no picture');
    cells = S.show === 'pair' ? (refs[0] ? pic(refs[0], '') : none('no photo')) + right : right; }
  const hair = r.hfam === 'none' ? 'no hair' : hairWords(r.hair), so = SORT[S.f.sort] || SORTS[0], sv = so[2] && so[2](r) != null ? so[4](r) : '';
  const open = (r.planted || []).some(x => x.unfixed), tags = [];
  if (!(S.f.facets.block || []).length) tags.push(`<span class="blk">${esc(BLK[r.block] || L.block(r.block).toLowerCase())}</span>`);
  if (r.dropped && S.show !== 'refs') tags.push(`<span class="outm drop" title="${esc('Dropped by the export, not in the training data. ' + r.dropped.why.map(k => dropWhy(k, true)).join(' '))}">dropped: ${esc(dropShort(r.dropped))}</span>`);
  else if (noFull && S.show !== 'refs') tags.push('<span class="nb" title="No full build of this person is in the set: only short tasks.">short tasks only</span>');
  if (r.out && S.show !== 'refs') tags.push(`<span class="outm" title="${esc(outWords(r))}">not trained on</span>`);
  if ((r.planted || []).length && S.show !== 'refs' && !pf) tags.push(`<span class="fixm" title="Planted on purpose, not a defect: ${esc(r.planted.map(x => x.what).join('; '))} written wrong in one cell${open ? '. In this build it is never put right' : ' and put right in a later one'}. The picture here is the end of the build.">${open ? TONE_OPEN : 'fix shown'}</span>`);
  return `<div class="pt${pf ? ' fault' : ''}${fl.length ? ' flagged' : ''}${isSeen(r.id) ? ' seen' : ''}${r.id === S.lastPid[S.set] ? ' sel' : ''}" role="listitem" data-id="${r.id}">
    <button class="pics" ${pf ? `data-fault="${r.id}"` : `data-loupe="${r.id}"`} title="Look closer (large)">${cells}${fl.length ? '<span class="mark">defect</span>' : ''}<span class="tags">${tags.join('')}</span></button>
    <a class="cap" href="${base()}/p/${r.id}" title="Open this person: photos, build, short task, drawn values"><b class="num">${pnum(r.id)}</b>${sv ? `<em class="sv num" title="${esc(so[1])}">${esc(sv)}</em>` : ''}<span>${pf ? esc(cap1(pf.what)) + ', ' : ''}${esc(hair)}${r.hcol && r.hfam !== 'none' ? ', ' + esc(L.hcol(r.hcol).toLowerCase()) : ''}</span>${r.iris_rgb ? `<i class="sw" style="background:${esc(r.iris_rgb)}" title="Iris: ${esc(L.iris(r.iris))}"></i>` : ''}</a>
    ${S.canFlag ? `<button class="flagb" data-flag="${r.id}" title="${fl.length ? 'Flagged. Click to change the note or remove the flag' : 'Flag this person as a defect'}">${fl.length ? 'flagged' : 'flag'}</button>` : ''}${fl.length ? `<p class="fnote" title="${esc(flagWords(r, fl))}">${esc(flagWords(r, fl))}</p>` : ''}</div>`;
}
/* the wall of one kind of short task: the head before the instruction and after it, with the instruction */
function taskTileHTML(r, t, k) {
  const sz = S.size === 's' || S.size === 'm' ? 's' : 'm', cell = (key, lab) => key ? `<span class="tc"><img loading="lazy" decoding="async" src="${th(key, sz)}" alt=""><i>${lab}</i></span>` : `<span class="tc"><span class="nopic"></span><i>${t.fam === 'cannot_do' ? 'nothing to change' : 'no second picture'}</i></span>`;
  return `<div class="pt task${isSeen(r.id) ? ' seen' : ''}" role="listitem" data-id="${r.id}">
    <button class="pics" data-task="${r.id}|${k}" title="Look closer: before and after">${cell(t.before, 'before')}${cell(t.after && t.after !== t.before ? t.after : null, t.after_kind === 'check' ? 'after (check shot)' : 'after')}</button>
    <a class="cap ask" href="${base()}/p/${r.id}/short/${k}" title="${esc(t.ask)}"><b class="num">${pnum(r.id)}</b><span><em>${esc(L.sfam(t.fam))}</em>${esc(t.ask)}</span></a></div>`;
}
const SWATCH = { hcol: { black: '#1d1814', dark_brown: '#3b2a1f', brown: '#6a4a30', light_brown: '#9b7751', blond: '#d6b674', red: '#a44a2b' }, tone: { T1_light: '#e6c2a6', T2_medium: '#c79570', T3_tan: '#9a6843', T4_deep: '#573826' } };
const mixIsOpen = () => S.mixOpen == null ? window.innerHeight > 860 : S.mixOpen;   /* a short screen starts with the bars only */
/* the mix at a glance: one bar per thing that varies, counted over the people now on the wall */
function mixHTML(list) {
  if (!list.length) return '';
  const grey = ['#e4e4e4', '#b9b9b9', '#909090', '#6c6c6c', '#4e4e4e', '#3a3a3a', '#2c2c2c'];
  const one = (k, title) => { const [, , get, order] = FKEY[k], m = new Map(); for (const r of list) for (const v of get(r)) if (v) m.set(v, (m.get(v) || 0) + 1);
    const keys = (order || [...m.keys()]).filter(v => m.has(v)); if (!keys.length) return ''; const tot = keys.reduce((a, v) => a + m.get(v), 0);
    const col = (v, i) => k === 'iris' ? irisChip(v) || grey[i % 7] : (SWATCH[k] || {})[v] || grey[i % 7];
    return `<div class="mx"><h4>${title}</h4><div class="mxbar">${keys.map((v, i) => `<button data-f="${k}" data-v="${esc(v)}" style="flex:${m.get(v)};background:${esc(col(v, i))}" title="${esc(L[k](v))}: ${int(m.get(v))} (${pct(m.get(v), tot)}). Click to show only these."></button>`).join('')}</div><p>${keys.map(v => `<span><b class="num">${int(m.get(v))}</b> ${esc(L[k](v).toLowerCase().replace(' wrinkles', ''))}</span>`).join('')}</p></div>`; };
  return `<button class="mxmore" data-mixtoggle="1" title="The counts under each bar">${mixIsOpen() ? 'hide the counts' : 'show the counts'}</button>` + one('hfam', 'Hair') + one('hcol', 'Hair colour') + one('tone', 'Skin tone') + one('age', 'Wrinkles') + one('iris', 'Eyes') + one('light', 'Light') + (list.some(r => r.cam) ? one('cam', 'Photo 1 camera') : '') + one('angle', 'Other photos');
}
/* A Round A set's numbers: what the tasks left out, how the place was given and fitted, which measures refused, the
   expressions in the photos. Counted by the server from the builds shown; each row opens those builds on the wall. */
function raSumHTML(open) {
  const A = (S.W.evidence || {}).ra; if (!A || !A.builds) return '';
  const n = A.builds, f = A.fit || {}, c = A.colour || {}, sh = A.shape || {};
  const link = (k, v, lab, cnt, sub) => `<a class="rr${cnt ? '' : ' zero'}" href="${esc(withFacet(k, v))}" title="${esc((sub ? sub + '. ' : '') + 'Click to show these builds on the wall.')}"><span>${esc(lab)}</span><b class="num">${int(cnt)}</b></a>`;
  const row = (lab, cnt, sub) => `<div class="rr${cnt ? '' : ' zero'}"${sub ? ` title="${esc(sub)}"` : ''}><span>${esc(lab)}</span><b class="num">${int(cnt)}</b></div>`;
  const blk = (title, body, hint) => `<div class="rb"><h4${hint ? ` title="${esc(hint)}"` : ''}>${esc(title)}</h4>${body}</div>`;
  const lightRows = Object.entries(f.light || {}).map(([k, v]) => row({ agree: 'Light like the photo\'s at the end', differ: 'Light unlike the photo\'s at the end', unread: 'Light not readable at the end' }[k] || words(k), v)).join('');
  const shapeRows = Object.entries(sh).sort((a, b) => (a[0] === 'none') - (b[0] === 'none') || a[0].localeCompare(b[0])).map(([k, v]) => row(k === 'ref1' ? 'On the main photo' : k === 'none' ? 'On no photo: rows not edited' : 'On photo ' + k.replace(/^ref/, '') + ' instead', v, k === 'none' ? 'No photo of the person shows the mouth at rest in a front view, so the four measured rows keep their start values.' : '')).join('');
  const photos = (A.expr.photos || []).map(x => { const by = Object.entries(x.by).sort((a, b) => b[1] - a[1]); return row(`Photo ${x.photo}${x.photo === 1 ? ' (main)' : ''}, of ${int(x.n)}`, x.n - x.rest, by.map(([w, k]) => `${w} ${int(k)}`).join(', ') || 'all at rest') + (by.length > 4 ? by.slice(0, 3) : by).map(([w, k]) => `<div class="rr rrs"><span>${esc(w)}</span><b class="num">${int(k)}</b></div>`).join('') + (by.length > 4 ? `<div class="rr rrs" title="${esc(by.slice(3).map(([w, k]) => `${w} ${int(k)}`).join(', '))}"><span>${int(by.length - 3)} other expressions</span><b class="num">${int(by.slice(3).reduce((a, x) => a + x[1], 0))}</b></div>` : ''); }).join('');
  const lim = (A.limits || []).find(x => /match view/.test(x));
  const sub = (lab, cnt) => `<div class="rr rrs"><span>${esc(lab)}</span><b class="num">${int(cnt)}</b></div>`;
  /* Round B: the camera tilt can be left out; a build without light notes gets one lamp from the light measure */
  const hasPitch = Object.keys(A.pitch || {}).length > 0, fm = A.fit_made, made = A.made || 0, dropN = made ? made - n : 0;
  const unkRow = k => link('unk', k, UNK[k], A.unknown[k])
    + (k === 'pitch' ? (A.pitch.read ? sub('read from photo 1', A.pitch.read) : '') + (A.pitch.default ? sub('not readable: the camera\'s own tilt kept', A.pitch.default) : '') : '')
    + (k === 'light' && A.key ? (A.key.azimuth ? sub('one lamp where the key light was read', A.key.azimuth) : '') + (A.key.side ? sub('one lamp to the side read (side only)', A.key.side) : '') + (A.key.none ? sub('no key light read: no lamp', A.key.none) : '') : '');
  const fitBody = fm ? row('Light like the photo\'s at the end: kept', (fm.light || {}).agree || 0) + link('drop', 'place_light_differs', 'Light unlike the photo\'s: dropped', (fm.light || {}).differ || 0, 'The rule that drops them: a place that was not noted is kept only when its light agrees with the photo\'s at the end') + ((fm.light || {}).unread ? row('Light not readable at the end: kept', fm.light.unread) : '') + row('Turned the place', fm.turned) + row('Tried another place', fm.another) + row('Ended in the photo\'s own place', fm.same_place) + row('Ended in another place of the kind', fm.other_place)
    : lightRows + row('Turned the place', f.turned) + row('Tried another place', f.another) + row('Ended in the photo\'s own place', f.same_place) + row('Ended in another place of the kind', f.other_place);
  const ro = A.readout || {}, face = A.face, hasRead = Object.keys(ro).length > 0;
  const ctl = xs => xs.map(x => `${words(x.control)} (error ${fmt(x.err, 2)} mm)`).join(', ');
  const readBody = hasRead ? ['ref1', 'ref2', 'ref3', 'none'].filter(k => ro[k] != null || k === 'none').map(k => link('fread', k, FREAD[k], ro[k] || 0)).join('') + (face ? row('Face controls a photo can give', face.set.length, ctl(face.set)) + row('Face controls it cannot: left as they start', face.left.length, ctl(face.left)) : '') : '';
  const dropBody = made ? DROP_ORDER.filter(k => k !== 'kept' && (A.dropped || {})[k]).map(k => link('drop', k, cap1(dropWhy(k)), A.dropped[k], dropWhy(k, true))).join('') + link('drop', 'kept', 'Kept', n) : '';
  const blocks = [blk('Not noted in the task', ['framing', 'lens'].concat(hasPitch ? ['pitch'] : [], ['light', 'place']).map(unkRow).join('') + link('unk', 'none', UNK.none, A.unknown.nothing), 'A build can miss more than one fact.'),
    blk('How the task gave the place', ['given', 'studio', 'words', 'kind'].map(k => link('pmode', k, PMODE[k], A.place[k])).join(''), 'Not noted: any place of the kind the photo shows will do.'),
    blk(fm ? `Place fit (${plural(fm.builds, 'build')} made, no place noted)` : `Place fit (${plural(f.builds, 'build')}, no place noted)`, fitBody, 'The build compares the light in its own view with the photo\'s. Unlike: it turns the place or tries another.' + (fm ? ' Counted over every build made, kept or dropped.' : '')),
    made ? blk(`Dropped by the export (${int(dropN)} of ${int(made)} made)`, dropBody, 'Full builds the export left out, by its reason. They are shown on the wall, marked, and are in no other count of this page.') : '',
    blk(`Refused measures (${int(A.refused_builds)} of ${int(n)} builds)`, (A.refusals || []).map(x => link('refu', x.key, x.short, x.builds, x.why + '. ' + `${plural(x.times, 'time')}: ${int(x.on_photo)} on a photo, ${int(x.on_own)} on the build's own picture`)).join('') || row('None', 0), 'Counted in builds. The script keeps a refusal: it does not ask again and writes no fix from a missing reading.'),
    hasRead ? blk('Face read from the photo', readBody, 'One measure reads the face controls from a front photo with the face at rest; the build sets each once. Asked: the main photo, then each later photo in turn.') : '',
    blk(hasRead ? 'Shape compare: where its four rows were measured' : 'Where the face rows were measured', shapeRows + row('Colour compare refused', c.refused) + row('No cheek colour reading', c.no_cheek, 'Builds kept with no cheek colour reading at all.'), 'The four face rows the shape compare gives (chin height, philtrum length, upper and lower lip height).'),
    blk('Expressions in the photos', photos + row('Builds with an expression cell', A.expr.cells, Object.entries(A.expr.calls || {}).map(([k, v]) => `cg.expr.${k} ${int(v)}`).join(', ')) + (A.expr.ends_posed ? link('pend', 'posed', 'Final picture with a later photo\'s expression', A.expr.ends_posed, 'Photo 1 shows a face at rest; the build sets the expression of a later photo, and its last picture still carries it') : ''), 'How many photos carry an expression, by photo, and how many builds set one.')].filter(Boolean);
  const body = blocks.join('');
  const errs = xs => { const v = xs.map(x => x.err).filter(x => x != null); return v.length ? `${fmt(Math.min(...v), 2)} to ${fmt(Math.max(...v), 2)} mm` : ''; };
  const faceLine = face && hasRead ? `<p class="ralimit pc"><b>Face read from the photo.</b> The read-out gives ${plural(face.set.length, 'face control')} from one front photo with the face at rest, and the build sets each once (error per control on ${int(face.held_out)} people it was not fitted on: ${errs(face.set)}; fitted on ${int(face.fitted_on)}). ${plural(face.left.length, 'control')} it cannot read well enough ${face.left.length === 1 ? 'stays' : 'stay'} as the start head has ${face.left.length === 1 ? 'it' : 'them'}: ${esc(face.left.map(x => words(x.control)).join(', '))}. In ${plural(ro.none || 0, 'kept build')} no photo could be read, so no face control was set from a photo.</p>` : '';
  const agree = Object.keys(A.file || {}).length ? (A.differs || []).length ? `The export's stats file differs in ${plural(A.differs.length, 'count')}: ${A.differs.map(d => `${d.key} (here ${int(d.here)}, file ${int(d.file)})`).join('; ')}.` : 'The export\'s stats file gives the same counts.' : '';
  return `<details class="rasumd"${open ? ' open' : ''}><summary><b>What the ${int(n)} ${made ? 'kept ' : ''}full ${n === 1 ? 'build was' : 'builds were'} given, and what they did</b><span>Not noted in the task: ${['framing', 'lens'].concat(hasPitch ? ['pitch'] : [], ['light', 'place']).map(k => `${esc(UNK[k].toLowerCase())} ${int(A.unknown[k])}`).join('; ')}. A measure refused in ${plural(A.refused_builds, 'build')}. ${plural(((A.expr.photos || [])[0] || {}).n - ((A.expr.photos || [])[0] || {}).rest || 0, 'main photo')} with an expression.${made ? ` Dropped by the export: ${int(dropN)} of ${int(made)} builds made (${DROP_ORDER.filter(k => (A.dropped || {})[k]).map(k => `${esc(dropWhy(k))} ${int(A.dropped[k])}`).join(', ')}); shown marked.` : ''}</span></summary>
    <div class="ragrid${blocks.length > 6 ? ' g4' : ''}">${body}</div>
    ${faceLine}
    <p class="ralimit pc">The ${made ? 'kept ' : ''}builds render ${int(A.pictures.own + A.pictures.match)} pictures: ${int(A.pictures.own)} in the builds' own scene, ${int(A.pictures.match)} with the ${esc(MATCH_WORDS)}. ${esc(agree)}</p>
    ${A.limits && A.limits.length ? `<p class="ralimit"><b>Limit.</b> ${lim ? `In the ${plural(A.limit_builds, 'build')} whose task left out framing, lens${hasPitch ? ', camera tilt' : ''} or light, the in-between pictures and the shape compare still use the photo's real camera, light and exposure (the pictures labelled “${esc(MATCH_WORDS)}”). They cannot show whether the build's own camera and light are right: only the camera step, the place fit and the last look show the build's own scene. <span title="${esc(A.limits.join(' '))}">In the stats file's own words: hover here.</span>` : A.limits.map(esc).join(' ')}</p>` : ''}</details>`;
}
/* what a person's flags say, for the wall: "whole person: note; photo 2: note" */
function flagWords(r, fl) {
  const what = k => { const m = /^ref\.[^.]+\.(\d)$/.exec(k || ''); return !k ? 'person' : m ? 'photo ' + m[1] : k === r.built ? 'build' : k === r.check ? 'check shot' : 'a picture'; };
  return fl.slice().sort((a, b) => (a.picture ? 1 : 0) - (b.picture ? 1 : 0)).map(f => `${what(f.picture)}: ${f.note || 'no note'}`).join('; ');
}
function renderPeople() {
  renderStrip();
  document.querySelectorAll('#wshow button').forEach(b => b.classList.toggle('on', b.dataset.show === S.show));
  document.querySelectorAll('#wsize button').forEach(b => b.classList.toggle('on', b.dataset.size === S.size));
  S.list = S.rows.filter(r => matches(r, S.f));
  const so = SORT[S.f.sort] || SORTS[0];
  if (so[2]) { const g = so[2], sign = so[3] ? -1 : 1; S.list = S.list.slice().sort((a, b) => { const x = g(a), y = g(b); return (x == null) - (y == null) || (x == null ? 0 : sign * (x - y)) || (a.id < b.id ? -1 : 1); }); }
  const sorts = SORTS.filter(x => !x[2] || S.rows.some(r => x[2](r) != null));
  $('wsort').innerHTML = sorts.map(x => `<option value="${x[0]}"${x[0] === so[0] ? ' selected' : ''}>${esc(x[1])}</option>`).join(''); $('wsortl').hidden = sorts.length < 2;
  const wall = $('wall'); wall.className = `wall sz-${S.size} show-${S.show}`;
  const chips = []; if (S.f.q) chips.push(`<button class="chip on x" data-dropq="1">“${esc(S.f.q)}”</button>`);
  for (const [k, vs] of Object.entries(S.f.facets)) for (const v of vs || []) chips.push(`<button class="chip on x" data-f="${k}" data-v="${esc(v)}" title="Remove this filter">${esc(FKEY[k][1])}: ${esc(L[k](v))}</button>`);
  if (chips.length) chips.push('<button class="clearall" id="clearall">Show everyone</button>');
  $('chips').innerHTML = chips.join(''); $('chips').hidden = !chips.length;
  const built = S.list.filter(r => r.full).length, seenN = S.list.filter(r => isSeen(r.id)).length;
  $('wcount').innerHTML = `<b class="num">${S.list.length === S.rows.length ? int(S.rows.length) : int(S.list.length) + ' of ' + int(S.rows.length)}</b> people${S.list.length === S.rows.length ? '' : ' shown'}, ${int(built)} with a full build${S.list.some(r => r.dropped) ? `, ${plural(S.list.filter(r => r.dropped).length, 'dropped build')} shown marked` : ''}${seenN ? `, <b class="num">${int(seenN)}</b> looked at` : ''}`;
  const kinds = (S.f.facets.sfam || []).filter(Boolean), tasks = kinds.length ? S.list.flatMap(r => (r.shorts || []).map((t, k) => [r, t, k]).filter(x => kinds.includes('any') || kinds.includes(x[1].fam))) : null;
  const faults = !tasks && S.show !== 'refs' && (S.f.facets.fix || []).some(v => v !== 'none');
  if (faults) wall.className = `wall sz-${S.size} show-pair`;
  if (tasks) { wall.className = `wall sz-${S.size} show-pair tasks`; $('wcount').innerHTML = `<b class="num">${int(tasks.length)}</b> short ${tasks.length === 1 ? 'task' : 'tasks'} of ${plural(S.list.length, 'person', 'people')}`; }
  document.querySelectorAll('#wshow button').forEach(b => { b.disabled = !!tasks; });
  const rs = $('rasum'); if (rs) { const was = rs.dataset.set === S.set ? rs.querySelector('details') : null, A = (S.W.evidence || {}).ra || {}, tall = A.made || Object.keys(A.readout || {}).length, open = was ? was.open : window.innerHeight > (tall ? 1300 : 860); rs.dataset.set = S.set;   /* a short screen starts with the one line, so the people stay in view (a Round B set has two rows of counts) */ rs.innerHTML = raSumHTML(open); rs.hidden = !rs.innerHTML; }
  $('mix').innerHTML = mixHTML(S.list); $('mix').hidden = !S.list.length; $('mix').classList.toggle('closed', !mixIsOpen());
  const who = (tasks ? 'tasks' + kinds.join() : '') + (faults ? 'faults' + S.f.facets.fix.join() : '') + ((S.f.facets.block || []).length ? '' : 'blk') + S.set + '|' + S.f.sort + '|' + S.list.map(r => r.id).join(',');
  const key = who + '|' + S.show + '|' + S.size + '|' + Object.values(S.flags).map(f => f.person + (f.picture || '') + (f.note || '')).join(',') + '|' + seenN + '|' + (S.lastPid[S.set] || '');
  if (S._who !== who) { S._who = who; S.wallN = CHUNK; }                   /* other people or another order: start at the top */
  S._tiles = tasks || S.list; S._tile = tasks ? x => taskTileHTML(...x) : tileHTML;
  if (wall.dataset.key !== key) { wall.dataset.key = key; const n = Math.min(Math.max(S.wallN, CHUNK), S._tiles.length); wall.dataset.n = n;
    wall.innerHTML = S._tiles.slice(0, n).map(S._tile).join('') + (n < S._tiles.length ? '<div class="more" id="wmore"></div>' : ''); moreNote(); watchMore(); }
  const some = f => S.list.some(f), keyParts = [];
  if (tasks) keyParts.push('Each pair: the head before the instruction and after the script carried it out, with the instruction under it. Click a pair to look closer; the arrow keys flip between before and after. Remove the short-task filter to see people again.');
  else {
    keyParts.push(faults ? 'Each pair: the build\'s own picture with the planted fault on the left, the picture after the cell that puts it right on the right. Not the end of the build: skin and face may still be unset. Click a pair to look closer.'
      : isRA() ? RA_KEY[S.show] || RA_KEY.pair : S.show === 'pair' ? 'Each pair: reference photo 1 on the left, the head the script built from the photos on the right, in the same view' + (some(r => r.out === 'place_other') ? '.' : ' and light.') + ' Click a pair to look closer.'
      : S.show === 'refs' ? 'Every reference photo of each person: the front view first, then a three-quarter view, a profile, a view from above or below, or a close-up. Click to look closer.' : 'Only the head the script built, in the view of reference photo 1. Click to look closer.');
    if (!faults && S.show !== 'refs') {
      if (some(r => !r.full && !r.dropped)) keyParts.push('"Short tasks only": no full build of the person is in the set; the picture is the head a short task starts from' + (some(r => !r.full && !r.built) ? ', or a line of text when those tasks render no picture.' : '.'));
      if (some(r => r.dropped)) keyParts.push('"Dropped": the export left this person\'s full build out, for the reason on the tile. It is not in the training data; the picture is its last own picture.');
      if (some(r => (r.planted || []).length)) keyParts.push('"Fix shown": a fault was planted and put right; the picture is the end of the build.' + (some(r => (r.planted || []).some(x => x.unfixed)) ? ` "${cap1(TONE_OPEN)}": the one build that never sets its planted skin tone back.` : ''));
      if (some(r => r.out === 'place_other')) keyParts.push('"Not trained on": built in another place of the same kind than the photo\'s, so the light does not match.');
    }
    keyParts.push('Yellow frame: opened last. Grey dot: looked at.');
  }
  $('wkey').textContent = S.list.length ? keyParts.join(' ') : '';
  const none = !S.list.length; $('wempty').hidden = !none;
  if (none) $('wempty').innerHTML = !S.rows.length ? `<div class="gone"><b>Nothing of this set has landed yet.</b>${esc((S.sets.find(s => s.key === S.set) || {}).note || '')} This page looks again every 20 seconds and fills in by itself.</div>` : 'Nobody matches these filters. <button id="clearall2">Show everyone</button>';
}
/* the wall draws CHUNK tiles and adds the next lot when its end comes near: 2,000 people stay quick */
function moreNote() { const m = $('wmore'); if (m) m.textContent = `${int(+$('wall').dataset.n)} of ${int(S._tiles.length)} shown. Scroll for more.`; }
function wallMore(upTo) {
  const wall = $('wall'), m = $('wmore'); if (!m || S.view !== 'people') return;
  const from = +wall.dataset.n, to = Math.min(Math.max(from + CHUNK, upTo || 0), S._tiles.length);
  m.insertAdjacentHTML('beforebegin', S._tiles.slice(from, to).map(S._tile).join('')); wall.dataset.n = to; S.wallN = to;
  if (to >= S._tiles.length) m.remove(); else { moreNote(); watchMore(); }
}
const moreIO = 'IntersectionObserver' in window ? new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) wallMore(); }, { rootMargin: '1400px 0px' }) : null;
function watchMore() { const m = $('wmore'); if (!m) return; if (moreIO) { moreIO.disconnect(); moreIO.observe(m); } else wallMore(S._tiles.length); }
function toggleFacet(k, v) {
  const f = { q: S.f.q, sort: S.f.sort, facets: { ...S.f.facets } }, cur = new Set(f.facets[k] || []);
  if (cur.has(v)) cur.delete(v); else cur.add(v);
  if (cur.size) f.facets[k] = [...cur]; else delete f.facets[k];
  S.wallY = 0; go(wallHash(f));
}

/* ------------------------------------------------------------------ flags */
function flagTarget(person, picture) { return picture ? `${person}|${picture}` : person; }
function openFlag(person, picture, label) {
  if (!S.canFlag) return;
  const cur = S.flags[flagTarget(person, picture)], box = $('flagbox');
  box.innerHTML = `<form class="fb"><h2>${cur ? 'Flagged as defect' : 'Flag a defect'}</h2><p>Person ${esc(pnum(person))}${picture ? `, one picture: ${esc(label || 'this picture')}` : ', the whole person'}</p>
    <textarea id="fbnote" rows="3" maxlength="600" placeholder="What is wrong? (optional)">${esc(cur ? cur.note : '')}</textarea>
    <div class="row"><button type="submit" class="btn primary">${cur ? 'Save note' : 'Flag as defect'}</button>${cur ? '<button type="button" class="btn" id="fbrm">Remove flag</button>' : ''}<button type="button" class="btn ghost" id="fbx">Cancel</button><span class="hint">Enter saves, Esc cancels</span></div></form>`;
  box.hidden = false; box._t = { person, picture: picture || null }; $('fbnote').focus();
}
function closeFlag() { $('flagbox').hidden = true; }
async function sendFlag(on) {
  const t = $('flagbox')._t; if (!t) return;
  let r; try {
    r = await fetch(`/api/s/${S.set}/flag`, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Explorer': 'flag' }, body: JSON.stringify({ person: t.person, picture: t.picture, on, note: $('fbnote').value }) });
    if (!r.ok) throw new Error(String(r.status)); S.flags = (await r.json()).flags || {};
  } catch (e) { $('flagbox').querySelector('.hint').textContent = 'Not saved: the server refused or did not answer.'; return; }
  closeFlag(); renderChrome();
  if (S.view === 'people') renderPeople(); else if (S.view === 'person' && S.P) renderPerson();
  if (S.loupe) drawLoupe();
}
const picFlag = (person, key) => S.flags[flagTarget(person, key)];

/* ------------------------------------------------------------------ the loupe: pictures large, for judging */
function personPics(r) {
  const ex = (r.ra && r.ra.photo_expr) || [];
  const out = refKeys(r).map((k, i) => { const a = isRA() ? [i === 0 ? 'the main photo' : '', ex[i] || ''].filter(Boolean).join(', ') : i === 0 ? 'front' : r.angles && r.angles[i - 1] ? ANGLE[r.angles[i - 1]] || r.angles[i - 1] : ''; return { key: k, label: `Reference photo ${i + 1}` + (a ? `, ${a}` : ''), short: a || 'photo ' + (i + 1), ref: true }; });
  if (r.built) out.push({ key: r.built, label: r.dropped ? `Dropped by the export (${dropShort(r.dropped)}): the finished head in the scene the build set up itself (its last own picture)` : r.built_kind === 'own' ? RA_BUILD : r.built_kind === 'start' ? 'Short tasks only: the head one of this person\'s short tasks starts from' : 'The head the script built, in the view' + (r.out === 'place_other' ? ' of photo 1 (another place of the same kind: not trained on)' : ' and light of photo 1'), short: r.built_kind === 'start' ? 'task start' : 'build', built: true });
  if (r.check && r.check !== r.built) out.push({ key: r.check, label: 'Check shot: the front view rendered after submit', short: 'check shot' });
  return out;
}
function openLoupe(id, pics, a, compare) {
  const r = S.byId.get(id); if (!r) return;
  pics = pics || personPics(r); if (!pics.length) return;
  const b = pics.findIndex(p => p.built);
  S.loupe = { id, pics, a: a || 0, b: compare === false || b < 0 ? null : b, own: !!arguments[1], zoom: 0 };
  $('loupe').hidden = false; document.body.classList.add('noscroll'); drawLoupe();
}
function closeLoupe(quiet) { if (!S.loupe) return; S.loupe = null; $('loupe').hidden = true; document.body.classList.remove('noscroll'); if (!quiet && S.view === 'people') { const at = (S._tiles || []).findIndex(x => (Array.isArray(x) ? x[0] : x).id === S.lastPid[S.set]); if (at >= +$('wall').dataset.n) wallMore(at + 1); const t = document.querySelector(`.pt[data-id="${S.lastPid[S.set]}"]`); if (t) t.scrollIntoView({ block: 'nearest' }); } }
function drawLoupe() {
  const lp = S.loupe, r = S.byId.get(lp.id), A = lp.pics[lp.a], B = !lp.zoom && lp.b != null && lp.b !== lp.a ? lp.pics[lp.b] : null;
  const ix = S.list.findIndex(x => x.id === lp.id), fl = personFlags(lp.id).filter(f => !f.picture)[0];
  const pane = (p, side) => { const f = picFlag(lp.id, p.key); return `<figure class="lpane${f ? ' flagged' : ''}"><img src="${img(p.key)}" alt="" data-lz="1" draggable="false" title="${lp.zoom ? 'Drag to move. Click: ' + (lp.zoom === 1 ? 'twice the size' : 'fit the window') : 'Click: full size'}"><figcaption><span>${esc(p.label)}</span>${S.canFlag ? `<button data-pflag="${esc(p.key)}" data-plabel="${esc(p.label)}" class="${f ? 'on' : ''}" title="Flag this one picture as a defect${side === 'a' ? ' (key F)' : ''}">${f ? 'flagged: ' + esc(f.note || 'defect') : 'Flag this picture'}</button>` : ''}</figcaption></figure>`; };
  const facts = cap1([L.hair(r.hair) + (r.hcol && r.hfam !== 'none' ? ', ' + L.hcol(r.hcol) : ''), r.tone ? L.tone(r.tone) + ' skin' : '', r.age ? r.age + ' wrinkles' : '', r.iris ? L.iris(r.iris) + ' eyes' : '', r.light ? L.light(r.light) + ' light' : ''].filter(Boolean).join(', ').toLowerCase());
  $('loupe').innerHTML = `<div class="lhead"><div><b class="num">Person ${pnum(lp.id)}</b><span>${esc(L.block(r.block))}</span><span class="facts">${esc(facts)}</span>${ix >= 0 ? `<span class="pos num">${ix + 1} of ${S.list.length}</span>` : ''}</div>
      <div class="lbtn">${S.canFlag ? `<button class="btn${fl ? ' red' : ''}" data-flag="${lp.id}" title="Key D">${fl ? 'Person flagged' + (fl.note ? ': ' + esc(fl.note.slice(0, 40)) : '') : 'Flag person as defect'}</button>` : ''}<a class="btn" href="${base()}/p/${lp.id}" title="Key Enter">Open person</a><button class="btn ghost" id="lclose" title="Esc">Close</button></div></div>
    <div class="lstage${B ? ' two' : ''}${lp.zoom ? ' zoom' : ''}">${pane(A, 'a')}${B ? pane(B, 'b') : ''}</div>
    <div class="lfoot"><div class="lfilm">${lp.pics.map((p, k) => `<button class="${k === lp.a ? 'on' : ''}${k === lp.b && B ? ' cmp' : ''}${picFlag(lp.id, p.key) ? ' flagged' : ''}" data-la="${k}" title="${esc(p.label)}"><img src="${th(p.key, 's')}" alt=""><span>${esc(p.short || p.label)}</span></button>`).join('')}</div>
      <div class="lkeys"><kbd>←</kbd><kbd>→</kbd> next picture ${ix >= 0 ? '<kbd>↑</kbd><kbd>↓</kbd> next person ' : ''}<kbd>C</kbd> ${B ? 'one picture' : 'beside the build'} <kbd>Z</kbd> ${lp.zoom === 1 ? 'twice the size' : lp.zoom === 2 ? 'fit the window' : 'full size'} <kbd>F</kbd> flag picture <kbd>D</kbd> flag person <kbd>Esc</kbd> close</div></div>`;
  if (lp.zoom) { const st = $('loupe').querySelector('.lstage'), im = st.querySelector('img');
    const place = () => { im.style.width = im.naturalWidth * lp.zoom + 'px'; st.scrollLeft = (st.scrollWidth - st.clientWidth) / 2; st.scrollTop = (st.scrollHeight - st.clientHeight) * 0.3; };
    if (im.complete && im.naturalWidth) place(); else im.addEventListener('load', place); }
  S.lastPid[S.set] = lp.id; save(); markSeen(lp.id);
}
function loupeStep(d) { const lp = S.loupe; lp.a = (lp.a + d + lp.pics.length) % lp.pics.length; drawLoupe(); }
function loupePerson(d) {
  const lp = S.loupe, ix = S.list.findIndex(x => x.id === lp.id); if (ix < 0 || lp.own) return;
  const nx = S.list[ix + d]; if (!nx) return; const pics = personPics(nx); if (!pics.length) return;
  const b = pics.findIndex(p => p.built); S.loupe = { id: nx.id, pics, a: Math.min(lp.a, pics.length - 1), b: lp.b == null || b < 0 ? null : b, own: false, zoom: lp.zoom }; drawLoupe();
}

/* ------------------------------------------------------------------ code, replies, diffs */
function hl(code) {
  return String(code ?? '').replace(/("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')|(#[^\n]*)|\b(cg(?:\.[A-Za-z_][A-Za-z0-9_]*)+)|(-?\b\d+(?:\.\d+)?\b)|\b(try|except|print|None|True|False|for|in|if|else|import|from|as)\b|([&<>])/g,
    (m, s, c, call, num, kw, ch) => s ? `<i class="s">${esc(s)}</i>` : c ? `<i class="c">${esc(c)}</i>` : call ? `<i class="f">${call}</i>` : num ? `<i class="d">${num}</i>` : kw ? `<i class="k">${kw}</i>` : esc(ch));
}
function lcs(a, b) {
  const n = a.length, m = b.length, t = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) t[i][j] = a[i] === b[j] ? t[i + 1][j + 1] + 1 : Math.max(t[i + 1][j], t[i][j + 1]);
  const ops = []; let i = 0, j = 0;
  while (i < n && j < m) { if (a[i] === b[j]) { ops.push(['=', a[i]]); i++; j++; } else if (t[i + 1][j] >= t[i][j + 1]) ops.push(['-', a[i++]]); else ops.push(['+', b[j++]]); }
  while (i < n) ops.push(['-', a[i++]]); while (j < m) ops.push(['+', b[j++]]); return ops;
}
const toks = s => s.split(/([(),=\s"]+)/);
function inline(a, b, side) { const o = lcs(toks(a), toks(b)); return o.filter(x => x[0] === '=' || x[0] === side).map(x => x[0] === '=' ? esc(x[1]) : `<mark>${esc(x[1])}</mark>`).join(''); }
/* two columns: what the script wrote, what the model wrote; lines that differ are marked, and inside a pair of lines
   that make the same call only the differing values */
function diffHTML(gold, pred) {
  const ops = lcs(String(gold).split('\n'), String(pred).split('\n')), left = [], right = [];
  for (let k = 0; k < ops.length; k++) {
    const [op, ln] = ops[k];
    if (op === '=') { left.push(`<div>${hl(ln)}</div>`); right.push(`<div>${hl(ln)}</div>`); continue; }
    const dels = [], adds = []; while (k < ops.length && ops[k][0] !== '=') { (ops[k][0] === '-' ? dels : adds).push(ops[k][1]); k++; } k--;
    const head = s => (s.match(/^\s*[\w.]+\(?/) || [''])[0], used = new Set();
    for (const d of dels) { const j = adds.findIndex((x, q) => !used.has(q) && head(x) === head(d)); if (j >= 0) { used.add(j); left.push(`<div class="chg">${inline(d, adds[j], '-')}</div>`); right.push(`<div class="chg">${inline(d, adds[j], '+')}</div>`); } else { left.push(`<div class="del">${esc(d) || ' '}</div>`); right.push('<div class="gap"> </div>'); } }
    adds.forEach((x, q) => { if (!used.has(q)) { left.push('<div class="gap"> </div>'); right.push(`<div class="add">${esc(x) || ' '}</div>`); } });
  }
  return `<div class="diff"><div><h5>The script wrote</h5><pre>${left.join('')}</pre></div><div><h5>The trained model wrote</h5><pre>${right.join('')}</pre></div></div>`;
}
function replyHTML(text) {
  return esc(text).replace(/^(\[cell \d+ ok[^\n]*\]|submit: [^\n]*)$/gm, '<i class="ok">$1</i>').replace(/^(\[cell \d+ failed[^\n]*\]|Traceback[^\n]*|[\w.]*Error: [^\n]*)$/gm, '<i class="bad">$1</i>');
}
const splitWords = t => t.dropped ? `Not in the training export: dropped (${dropShort({ why: t.dropped })})` : t.out ? `Kept by the export (${t.split === 'train' ? 'train.jsonl' : t.split === 'heldout' ? 'val.jsonl, held out' : L.block(t.split || '').toLowerCase()}) but not trained on: ${(S.W.out_words || {})[t.out] || words(t.out)}` : t.split === 'train' ? 'In the training file (train.jsonl)' : t.split === 'heldout' ? 'Held out: in val.jsonl, never trained on' : t.split ? `In the export as ${L.block(t.split).toLowerCase()}, never trained on` : 'Not in the training export';
const picTag = p => p.view ? `${isRA() ? (String(p.view).startsWith('match:') ? MATCH_WORDS.replace('the photo ', 'photo ' + String(p.view).slice(9) + ' ') : OWN_WORDS + (p.view === 'front' ? '' : ', ' + words(p.view))) : String(p.view).startsWith('match:') ? 'same view as photo ' + String(p.view).slice(9) : words(p.view)}${p.tier === 'P2' ? ', final quality' : p.tier === 'P1' ? ', preview' : ''}` : (p.label || '');

/* ------------------------------------------------------------------ one person */
async function openPerson(pid, tab, sidx) {
  const el = $('v-person'); if (!pid) { el.innerHTML = '<p class="err">Nobody is in this set yet.</p>'; return; }
  if (tab === 'short' || tab === 'full') { S.tab = tab; S.sidx = tab === 'short' ? Math.max(0, parseInt(sidx, 10) || 0) : 0; } else S.sidx = 0;
  if (S.P && S.P.id === pid) { renderPerson(); return; }
  S.pid = pid; el.classList.add('loading');
  let p; try { p = await getJSON(`/api/s/${S.set}/person/${pid}`); } catch (e) { el.classList.remove('loading'); el.innerHTML = `<div class="page-head"><h1>No such person</h1><p>“${esc(pid)}” is not a person of this set. <a class="lnk" href="${base()}/people">See everyone</a></p></div>`; return; }
  if (S.pid !== pid) return; S.P = p; S.lastPid[S.set] = pid; save(); el.classList.remove('loading');
  if (!p.shorts) p.shorts = p.short ? [p.short] : [];
  if (S.tab === 'short' ? !p.shorts.length : !p.full) S.tab = p.full ? 'full' : 'short';
  renderPerson(); window.scrollTo(0, 0);
}
/* a drawn photo in the task's own words: turn, roll, tilt, lens, and where the face sits in the frame */
const shotWords = s => `turned ${sgn(s.yaw, '°')}, rolled ${sgn(s.roll, '°')}, tilted ${sgn(s.pitch, '°')}, ${fmt(s.focal, 0)} mm lens; face height ${fmt(s.frac, 2)} of the frame, face centre at ${fmt(s.face_y, 2)}, sideways offset ${sgn(s.offset_x, '', 2)}`;
const exprCall = x => { const a = String(x.args || ''), nm = (/name="([^"]*)"/.exec(a) || [])[1], k = (/intensity=([\d.]+)/.exec(a) || [])[1], mm = (/mm=([\d.]+)/.exec(a) || [])[1];
  return x.call === 'set' && nm ? `${EXPRW[nm] || words(nm)}${k ? ', strength ' + fmt(+k, 2) : ''}` : x.call === 'open_jaw' && mm ? `jaw open ${fmt(+mm, 1)} mm` : `${words(x.call)} (${a})`; };
const onWords = x => x.on ? 'photo ' + int(x.on) : 'the build\'s own picture';
const measureWords = m => m === 'face_points' ? 'face read' : words(m);
/* what a cell of a Round A build has beyond its code: a refused measure and what the script did next, a place
   look-up page, an expression */
function raCellHTML(c) {
  const r = c.ra; if (!r) return '';
  const out = (r.refused || []).map(x => `<div class="refu"><b>Refused: ${esc(x.why)}</b> <span>(${esc(measureWords(x.measure))} on ${esc(onWords(x))})</span>${x.rows.length ? `<p>Rows without a reading: ${esc(x.rows.map(words).join(', '))}.</p>` : ''}<p>The tool said: “${esc(x.said)}”</p><p class="nx"><b>What the script did next.</b> ${esc(x.next)}</p></div>`);
  if (r.lookup) out.push(`<p class="ranote"><b>Place look-up page.</b> The query “${esc(r.lookup.query)}”${r.lookup.page > 1 ? `, page ${int(r.lookup.page)}` : ''} lists ${plural(r.lookup.listed, 'place')}${r.lookup.more ? `; ${int(r.lookup.more)} more are on later pages` : ' and no more'}. Each place is shown as a number (“place_012”), never by its name.</p>`);
  if (r.read) { const top = r.read.rows.slice().sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 3);
    out.push(`<p class="ranote"><b>Face read from the photo.</b> Photo ${int(r.read.photo)} gives ${plural(r.read.rows.length, 'face control')}. Each line it printed: the control, its edit from the start head in mm, and the error of that edit in mm. Largest edits: ${esc(top.map(x => `${words(x[0])} ${sgn(x[1], ' mm', 2)} (error ${fmt(x[2], 2)})`).join(', '))}.</p>`); }
  if (r.set_from_read) out.push(`<p class="ranote"><b>Face read from the photo.</b> This cell sets the ${plural(r.set_from_read, 'control')} the read-out gave, each once, by the edit it printed. A control set here is not stepped again from the shape compare.</p>`);
  for (const x of (r.light || []).filter(x => x.az == null)) out.push(`<p class="ranote"><b>Light read as a side only.</b> On ${esc(onWords(x))} the light measure gave the side of the key light (${esc(x.side)}, the subject's) and no direction or ratio: no one key light fits the shading.</p>`);
  if ((r.expr || []).length) out.push(`<p class="ranote"><b>Expression.</b> This cell sets: ${esc(r.expr.map(exprCall).join('; '))}.</p>`);
  if (r.phase === 'place_turn' || r.phase === 'place_next') out.push(`<p class="ranote"><b>Place fit.</b> The sentence above is what the build saw when it compared the light in its own view with the photo's. This cell ${r.phase === 'place_turn' ? 'turns the place' : 'sets another place of the same kind'} and renders its own view again.</p>`);
  return out.join('');
}
/* the capture notes of a Round A task: each fact given or "not noted", the photo's own value, what the build did */
function raNotesHTML(p, t) {
  const ra = t && t.ra; if (!ra) return '';
  const s = (p.shots || [])[0] || {}, li = p.light || {}, unk = ra.unknown, codes = t.steps.flatMap(x => x.calls.map(c => c.code || '')).join('\n');
  const lines = String(t.ask || '').split('\n').map(x => x.trim()).filter(Boolean), notes = lines.length >= 3 ? lines.slice(1, -1) : lines;
  const NN = '<mark class="nn">not noted</mark>', said = k => unk == null ? 'not recorded' : unk.includes(k) ? NN : 'given';
  const lamps = (li.lights || []).length ? li.lights.map(x => `${words(x.kind)} ${fmt(x.power_w, 0)} W${x.colour_k != null ? ', ' + fmt(x.colour_k, 0) + ' K' : ''}`).join('; ') : 'no lamp';
  const placeOwn = li.source === 'rig' ? 'built studio lights, no photographed place' : `place ${int(li.place)} (${L.light(li.cls).toLowerCase()}), turned ${fmt(li.turn, 0)}°, brightness × ${fmt(li.strength, 2)}`;
  const look = (ra.lookups || [])[0], fit = [];
  if (ra.place === 'kind') { if (look) fit.push(`Looked up “${look.query}”: ${plural(look.listed, 'place')} listed${look.more ? `, ${int(look.more)} more on later pages` : ''}.`);
    fit.push(ra.place_tries || ra.place_turns ? `Place fit: ${[ra.place_turns ? 'turned the place ' + (ra.place_turns === 1 ? 'once' : int(ra.place_turns) + ' times') : '', ra.place_tries ? 'tried ' + plural(ra.place_tries, 'other place') : ''].filter(Boolean).join(' and ')}.` : 'Place fit: kept the first place it set.');
    if (ra.place_light) fit.push({ agree: 'At the end the light is like the photo\'s.', differ: 'At the end the light is still unlike the photo\'s.', unread: 'At the end the light could not be read in one of the two pictures.' }[ra.place_light] || '');
    if (ra.same_place != null) fit.push(ra.same_place ? 'It ended in the photo\'s own place.' : `It ended in place ${int(li.place_end)}, another place of the same kind.`); }
  const rows = [
    ['Framing', said('framing'), `face height ${fmt(s.frac, 2)} of the frame, face centre at ${fmt(s.face_y, 2)}, sideways offset ${sgn(s.offset_x, '', 2)}`, unk && unk.includes('framing') ? (/set_framing\([^)\n]*p1\["face_frac"\]/.test(codes) ? 'Set from the pose measure\'s reading of photo 1.' : 'No cell sets it from a reading of the photo.') : ''],
    ['Lens', said('lens'), `${fmt(s.focal, 0)} mm`, unk && unk.includes('lens') ? (/cg\.camera\.set_lens\(/.test(codes) ? 'A cell sets a lens all the same.' : 'No cell sets a lens: the build keeps the lens it starts with.') : ''],
    ['Camera tilt', said('pitch'), `tilted ${sgn(s.pitch, '°')}`, unk && unk.includes('pitch') ? (ra.pitch === 'read' ? 'Set from the pose measure\'s reading of photo 1.' : ra.pitch === 'default' ? 'The pose measure gave no tilt for photo 1 (a face turned over 20°, or lips apart): the build keeps the camera\'s own tilt.' : 'No cell sets it from a reading of the photo.') : ''],
    ['Lamps, white balance, exposure', said('light'), `${lamps}${li.wb_k ? '; white balance ' + fmt(li.wb_k, 0) + ' K' : ''}`, unk && unk.includes('light') ? (ra.key_by === 'azimuth' ? 'One lamp is put where the light measure read the key light in photo 1.' : ra.key_by === 'side' ? 'The light measure gave only the side of the key light in photo 1: one lamp is put 45° to that side.' : ra.key_light === false ? 'The light measure read no key light in photo 1: no lamp is added.' : 'No lamp is added from a reading of the photo.') + (ra.colour_refused ? ' The colour compare refuses a photo whose light was not noted.' : '') : ''],
    ['Place', ra.place === 'kind' ? NN + ' any place of the kind will do' : ra.place === 'words' ? 'a kind and one cue word, not the name' : ra.place === 'studio' ? 'given: built studio lights' : ra.place === 'given' ? 'named' : 'not recorded', placeOwn, fit.join(' ')]];
  const miss = unk == null ? [] : unk.concat(ra.place === 'kind' ? ['place'] : []);
  return `<section class="ranotes"><div class="raq"><h3>What the task said about photo 1</h3><blockquote>${notes.map(esc).join('<br>')}</blockquote><p class="hint">${miss.length ? `Not noted in this task: <b>${esc(miss.map(k => UNK[k].toLowerCase()).join('; '))}</b>.` : 'This task left out none of the capture facts.'} The notes describe photo 1 only.</p></div>
    <table class="rafacts"><thead><tr><th>Capture fact</th><th>In the task</th><th>How photo 1 was really taken (the draw)</th><th>What the build did about it</th></tr></thead><tbody>${rows.map(r => `<tr class="${/class="nn"/.test(r[1]) ? 'miss' : ''}"><th>${esc(r[0])}</th><td>${r[1]}</td><td>${esc(r[2])}${/class="nn"/.test(r[1]) ? ' <small>the build was not told</small>' : ''}</td><td>${esc(r[3])}</td></tr>`).join('')}</tbody></table></section>`;
}
/* a Round A build at a glance: its refusals, its place, its expression, each with the cell to read */
function raBuildHTML(p, t) {
  const ra = t.ra; if (!ra) return '';
  const cl = n => `<button class="lnk" data-jump="cell-${int(n)}">cell ${int(n)}</button>`, at = [], items = { push(x, n) { at.push([n, x]); } };
  const fitCells = t.steps.flatMap(x => x.calls).filter(c => c.ra && (c.ra.phase === 'place_turn' || c.ra.phase === 'place_next'));
  for (const l of ra.lookups || []) items.push(`<b>Place look-up</b>, ${cl(l.cell)}: “${esc(l.query)}”${l.page > 1 ? `, page ${int(l.page)}` : ''} lists ${plural(l.listed, 'place')}${l.more ? `, ${int(l.more)} more on later pages` : ''}.`, l.cell - 0.2);
  for (const c of fitCells) items.push(`<b>Place fit</b>, ${cl(c.cell)}: ${c.ra.phase === 'place_turn' ? 'the place is turned' : 'another place of the kind is set'}.`, c.cell - 0.1);
  for (const x of ra.refused || []) items.push(`<b>Refused</b>, ${cl(x.cell)}: ${esc(x.why.replace(/^[^:]*: /, ''))} (${esc(measureWords(x.measure))} on ${esc(onWords(x))}). ${esc(x.next)}`, x.cell);
  for (const x of ra.expr || []) items.push(`<b>Expression</b>, ${cl(x.cell)}: ${esc(exprCall(x))}.`, x.cell);
  if (ra.readout) { const asked = (ra.read_asked || []).map(k => 'photo ' + int(k)), rd = (ra.reads || [])[0], setc = t.steps.flatMap(x => x.calls).find(c => c.ra && c.ra.set_from_read);
    if (rd) items.push(`<b>Face read from the photo</b>, ${cl(rd.cell)}: photo ${int(rd.photo)} gave ${plural(rd.rows.length, 'face control')}${asked.length > 1 ? ` (asked in turn: ${esc(asked.join(', '))})` : ''}${setc ? `; ${cl(setc.cell)} sets each once` : ''}.`, rd.cell - 0.3);
    else items.push(`<b>No photo could be read: no face edit.</b> The read-out refused ${esc(asked.length ? asked.join(' and ') : 'every photo')}, so no face control was set from a photo.`, 0); }
  for (const c of t.steps.flatMap(x => x.calls)) for (const x of ((c.ra || {}).light || []).filter(x => x.az == null)) items.push(`<b>Light read as a side only</b>, ${cl(c.cell)}: on ${esc(onWords(x))} the light measure gave the side of the key light (${esc(x.side)}) and no direction.`, c.cell + 0.1);
  const ee = ra.expr_end;
  if (ee && ee.main_rest && !ee.rest) items.push(`<b>The last picture carries an expression</b>, ${cl(ra.own_cell)}: ${esc(exprCall(ee))}${(ee.photos || []).length ? ', the expression of photo ' + ee.photos.map(int).join(' and ') : ''}. Photo 1 shows a face at rest.`, ra.own_cell + 0.2);
  const list = at.sort((a, b) => a[0] - b[0]).map(x => x[1]);
  return `<section class="rabuild"><h3>In this build</h3><p class="hint">${int(ra.n_own)} of its pictures show ${esc(OWN_WORDS)}; ${int(ra.n_match)} are the ${esc(MATCH_WORDS)}, so they are not the scene the build set up.</p>${list.length ? `<ul>${list.map(x => `<li>${x}</li>`).join('')}</ul>` : '<p class="hint">No measure refused, no place was looked up and no expression was set.</p>'}</section>`;
}
function valueRows(p) {
  const sk = p.skin || {}, h = p.hair || {}, ir = p.iris || {}, li = p.light || {}, f = p.face || {}, rows = [];
  const red = Object.entries(sk.redness || {}).map(([k, v]) => `${k} ${fmt(v, 2)}`).join(', ');
  rows.push(['Hair', h.known === false ? 'not recorded' : h.family === 'none' ? 'No scalp hair. The brows still take the hair colour below.' : `<b>${esc(cap1(hairWords(h.style)))}</b> <code>${esc(h.style)}</code>, ${esc(h.family)}, ${esc(h.length || '')}${h.source ? `; the hair was made ${h.source === 'DiffLocks' ? 'with DiffLocks' : 'in this project'}` : ''}`]);
  if (h.melanin != null) rows.push(['Hair colour', `<b>${esc(L.hcol(h.colour))}</b>: melanin ${fmt(h.melanin, 3)}, red share ${fmt(h.redness, 3)}, grey share ${fmt(h.grey, 2)}`]);
  if (ir.melanin != null) rows.push(['Iris', `${ir.rgb ? `<i class="sw big" style="background:${esc(ir.rgb)}"></i>` : ''}<b>${esc(L.iris(ir.cls))}</b>: pigment ${fmt(ir.melanin, 3)}, yellow-red share ${fmt(ir.pheo, 2)}, scatter ${fmt(ir.scatter, 2)} with power ${fmt(ir.power, 1)}${p.sclera != null ? `; whites of the eyes × ${fmt(p.sclera, 2)}` : ''}`]);
  if (sk.tone) rows.push(['Skin', `<b>${esc(L.tone(sk.tone))}</b> tone of texture set ${int(sk.index)}${sk.wrinkles ? ` (${esc(sk.wrinkles.toLowerCase())} wrinkles, ${sk.stubble === 'None' ? 'no' : esc(String(sk.stubble).toLowerCase())} stubble, ${esc(String(sk.marks).toLowerCase())} marks)` : ''}; fine-tune ${sgn(sk.lighter, '', 3)} lighter, ${sgn(sk.warmer, '', 3)} warmer; shine ${fmt(sk.oiliness, 2)}, pore depth × ${fmt(sk.detail, 2)}${red ? `; redness ${esc(red)}` : ''}`]);
  if (li.cls) rows.push(['Light', `<b>${esc(L.light(li.cls))}</b>, ${li.source === 'rig' ? 'built studio lights, no photographed place' : `a photographed place (place ${int(li.place)}${li.indoor ? ', ' + esc(li.indoor) : ''}${li.time ? ', ' + esc(words(li.time)) : ''}) turned ${fmt(li.turn, 0)}°, brightness × ${fmt(li.strength, 2)}`}${(li.lights || []).length ? '; added: ' + li.lights.map(x => `${esc(words(x.kind))} ${fmt(x.power_w, 0)} W${x.colour_k != null ? ' ' + fmt(x.colour_k, 0) + ' K' : ''}`).join(', ') : '; no added light'}${li.wb_k ? `; white balance ${fmt(li.wb_k, 0)} K` : ''}${li.place_end ? (isRA() ? `. <b>The full build ends in place ${int(li.place_end)}</b>, another place of the same kind: the task did not note the place` : `. <b>The full build stands in place ${int(li.place_end)}</b>, another place of the same kind: not trained on`) : ''}`]);
  if (isRA() && (p.shots || []).length) rows.push(['Photos', p.shots.map((s, k) => `photo ${k + 1}: ${esc(shotWords(s))}; ${s.expr ? `<b>${esc(s.expr.words)}</b>${s.expr.strength != null ? ', strength ' + fmt(s.expr.strength, 2) : ''}` : 'face at rest'}`).join('<br>')]);
  else if ((p.shots || []).length) rows.push(['Camera', p.shots.map((s, k) => `photo ${k + 1} ${esc(ANGLE[s.angle] || s.angle || '')}: turned ${sgn(s.yaw, '°')}, tilted ${sgn(s.pitch, '°')}, ${fmt(s.focal, 0)} mm, face ${fmt(100 * s.frac, 0)} % of the frame height`).join('<br>')]);
  if ((f.bases || []).length) rows.push(['Face', `<div class="mix">${f.bases.map(b => `<span title="Preset head ${int(b[0])}: ${fmt(100 * b[1], 0)} %" style="flex:${Math.max(b[1], 0.02)}"></span>`).join('')}</div><b>${f.bases.map(b => `head ${int(b[0])} ${fmt(100 * b[1], 0)} %`).join(', ')}</b>. A mix of ${f.bases.length} of the preset heads (shown by number)${f.regions_own ? `; ${int(f.regions_own)} of ${int(f.regions)} face regions get their own mix` : ''}; then pushed up to ${fmt(f.offset_mm, 1)} mm at random. Nearest single preset: ${f.nearest ? 'head ' + int(f.nearest) : '?'}.${f.fit_end != null ? ` Moving ${f.fit_moves ? int(f.fit_moves) + ' ' : 'the '}face features can bring the neutral start head to within ${fmt(f.fit_end, 2)} mm of this face on average (start ${fmt(f.fit_start, 2)} mm, worst point ${fmt(f.fit_end_max, 1)} mm).` : ''}`]);
  return rows;
}
function stepHTML(t, st, k) {
  if (st.role === 'user') {
    return `<li class="step user"><span class="n"></span><div class="body"><div class="who">The instruction</div><blockquote>${esc(st.text)}</blockquote>${st.pics.length ? `<div class="pics">${st.pics.map(p => `<button data-zoom="${p.key}" data-zlabel="${esc(p.label)}"><img src="${th(p.key)}" alt=""><span>${esc(p.label)}</span></button>`).join('')}</div>` : ''}</div></li>`;
  }
  const cellNo = (st.calls[0] || {}).cell, pw = (t.planted || []).find(x => x.wrong_cell === cellNo), pf = (t.planted || []).find(x => x.fix_cell === cellNo);
  const ptag = (pw ? `<span class="tr plant" title="Planted on purpose, not a defect">wrong on purpose: ${esc(pw.what)}</span>` : '') + (pf ? `<span class="tr plant fix">the fix for cell ${int(pf.wrong_cell)}</span>` : '');
  const trained = st.trained, m = st.model, why = st.no_loss === 'dropped' ? 'Not trained on: the export dropped this build.' : st.no_loss === 'slip' || st.no_loss === 'fault' ? 'Not trained on: this cell holds a mistake planted on purpose. The model reads it and learns the fix in a later cell, not the mistake.' : st.no_loss === 'history' ? 'Not trained on: this happened before the task began. The model reads it as history.' : '';
  const calls = st.calls.map(c => `<div class="call${c.ok ? '' : ' failed'}"><p class="capn">${esc(c.caption)}</p>${c.tool === 'python' ? `<pre class="code">${hl(c.code)}</pre>` : '<pre class="code"><i class="f">submit()</i></pre>'}
      ${c.reply ? `<div class="reply"><span class="rl">it printed</span><pre>${replyHTML(c.reply)}</pre></div>` : ''}
      ${raCellHTML(c)}
      ${c.pics.length ? `<div class="pics">${c.pics.map(p => `<button data-zoom="${p.key}" data-zlabel="${esc('Cell ' + (c.cell || '') + ': ' + picTag(p))}"><img src="${th(p.key)}" alt=""><span>${esc(picTag(p))}</span></button>`).join('')}</div>` : ''}</div>`).join('');
  const ph = ((st.calls[0] || {}).ra || {}).label;
  let mh = '';
  if (m) mh = m.exact ? '<div class="mans same"><b>Trained model: the same cell, character for character.</b></div>' : `<div class="mans diffr"><b>Trained model: a different cell.</b>${m.hit_cap ? ' It ran into the length limit.' : ''}${m.text ? ` It said: “${esc(m.text)}”` : ''}${m.tool === (st.calls[0] || {}).tool ? diffHTML((st.calls[0] || {}).code || '', m.code) : `<pre class="code">${esc(m.raw)}</pre>`}</div>`;
  return `<li class="step ${trained ? 'trained' : 'context'}"${cellNo ? ` id="cell-${int(cellNo)}"` : ''}><span class="n"></span><div class="body"><div class="who">${st.calls[0] && st.calls[0].tool === 'submit' ? 'Submit' : 'Cell ' + ((st.calls[0] || {}).cell || '')}${ph ? `<span class="ph">${esc(ph)}</span>` : ''}<span class="tr ${trained ? 'yes' : 'no'}" title="${esc(why)}">${trained ? 'trained on' : 'read only, not trained on'}</span>${ptag}</div>${st.text ? `<blockquote class="says">${esc(st.text)}</blockquote>` : ''}${why ? `<p class="why">${esc(why)}</p>` : ''}${calls}${mh}</div></li>`;
}
/* faults planted on purpose in a look-and-fix build: the wrong picture, the picture after the fix, the reason */
function plantedHTML(t, p) {
  const n = t.planted.length, kept = t.planted.filter(x => x.unfixed).length;
  const one = x => { const fixedLab = x.unfixed ? 'End of the build' : 'Put right, cell ' + x.fix_cell;
    const why = x.type === 'slip'
      ? `<p>The planted skin tone: the first skin tone class is written wrong on purpose: <b>${esc(L.tone(x.wrong_value))}</b>${(p.skin || {}).tone ? `; this person was drawn ${esc(L.tone(p.skin.tone).toLowerCase())}` : ''}. No sentence is written for this kind. The cause is the cheek colour reading that follows${(x.gaps || []).length ? `: ${x.gaps.map(g => fmt(g, 1)).join(', then ')} (CIEDE2000; under about 2 is hard to see)` : ''}.</p>${x.unfixed ? `<p class="kept"><b>${cap1(TONE_OPEN)}.</b> No later cell sets the tone class again; only the fine-tune moves${t.end_tone ? `, and the build ends in ${esc(L.tone(t.end_tone).toLowerCase())}` : ''}.</p>` : `<p>Cell ${int(x.fix_cell)} sets the tone class again${t.end_tone ? ` (the build ends in ${esc(L.tone(t.end_tone).toLowerCase())})` : ''}.</p>`}`
      : `${x.say ? `<blockquote>“${esc(x.say)}”</blockquote><p>The sentence the fix cell opens with. Then it writes only the right call and shows the picture again.</p>` : '<p>The fix cell writes only the right call and shows the picture again.</p>'}`;
    return `<div class="pl"><div class="plp"><button data-zoom="${x.wrong_pic}" data-zlabel="Wrong on purpose (${esc(x.what)}), before cell ${x.fix_cell || ''}"><img src="${th(x.wrong_pic)}" alt=""><span>Wrong on purpose, cell ${int(x.wrong_cell)}</span></button><button data-zoom="${x.fixed_pic}" data-zlabel="${esc(fixedLab)}"><img src="${th(x.fixed_pic)}" alt=""><span>${esc(fixedLab)}</span></button></div>
      <div class="plt"><h4>Wrong on purpose: ${esc(x.what)}</h4>${why}${x.stage === 'shot' || x.stage === 'looks' ? '<p>Both pictures are from that early stage of the build: the skin and the face shape are set in later cells.</p>' : ''}</div></div>`; };
  return `<section class="planted"><h3>Planted on purpose: ${n === 1 ? 'one fault this build shows' : n + ' faults this build shows'}${kept ? (n === 1 ? ' and does not put right' : `; ${kept} of them it does not put right`) : ' and puts right'}</h3>
    <p class="hint">Not a defect of the data. The script writes one value wrong so that the model learns to look at its own picture next to the photos, see what does not match and fix it. The wrong cell is only read (not trained on); the fix is what gets trained. The picture at the top of this page is the end of the build${kept ? '' : ', after the fix'}.</p>${t.planted.map(one).join('')}</section>`;
}
function traceHTML(t, p) {
  if (!t) return '';
  const head = [], pics = t.steps.flatMap(s => s.calls.flatMap(c => c.pics));
  if (t.kind === 'short') {
    const first = t.before ? { key: t.before } : pics[0], last = t.after ? { key: t.after } : pics[pics.length - 1];
    head.push(`<div class="ask"><div class="who">${esc(t.label)}. ${esc(t.blurb)}</div><blockquote>${esc(t.ask)}</blockquote></div>`);
    if (first && last && first.key !== last.key) head.push(`<div class="ba"><button data-zoom="${first.key}" data-zlabel="Before"><img src="${img(first.key)}" alt=""><span>Before</span></button><button data-zoom="${last.key}" data-zlabel="After"><img src="${img(last.key)}" alt=""><span>After</span></button></div>`);
    else if (first) head.push(`<div class="ba one"><button data-zoom="${first.key}" data-zlabel="The one picture of this task"><img src="${img(first.key)}" alt=""><span>The only picture this task renders${t.family === 'cannot_do' ? ': nothing can be changed' : ''}</span></button></div>`);
    if (t.start.length) head.push(`<details class="start"><summary>The head this task starts from: ${t.start.length} settings of this person</summary><table class="kv">${t.start.map(e => `<tr><th>${esc(cap1(e.what))}</th><td>${esc(e.value)}</td></tr>`).join('')}</table></details>`);
  } else {
    const drawn = (p.skin || {}), off = [];
    if (t.end_tone && drawn.tone && t.end_tone !== drawn.tone) off.push(`the ${esc(L.tone(t.end_tone).toLowerCase())} skin tone class (this person was drawn ${esc(L.tone(drawn.tone).toLowerCase())})`);
    if (t.end_tex != null && drawn.index != null && t.end_tex !== drawn.index) off.push(`skin texture set ${int(t.end_tex)} (drawn with set ${int(drawn.index)})`);
    if (off.length) head.push(`<p class="fitline off"><b>This build does not end on the drawn skin.</b> It ends with ${off.join(' and ')}.</p>`);
    if (t.out === 'place_other') head.push(`<p class="fitline off"><b>Not trained on: this build stands in another place than the photos.</b> The instruction gave only the kind of place (its name was "not noted"). The build looked places of that kind up and set place ${int((p.light || {}).place_end)}; the photos were lit by place ${int((p.light || {}).place)}. Turn and strength are the photo's, so the light and the background do not match.</p>`);
    if (t.dropped) head.push(`<p class="fitline off"><b>Dropped by the export: this build is not in the training data.</b> ${esc(t.dropped.map(k => dropWhy(k, true)).join(' '))}${t.dropped.includes('final_cheek_gap') && t.de != null ? ` Its last cheek reading is ${fmt(t.de, 2)}.` : ''}${t.dropped.includes('invisible_fault') && (t.planted || []).length ? ` Planted in this build: ${esc(t.planted.map(x => x.what).join('; '))}.` : ''} It is shown as the job wrote it, so that what the rule throws out can be seen.</p>`);
    if (t.ra) head.push(raBuildHTML(p, t));
    if ((t.planted || []).length) head.push(plantedHTML(t, p));
    const film = t.steps.flatMap(s => s.calls.flatMap(c => c.pics.map(x => ({ ...x, cell: c.cell, off: !s.trained }))));
    if (film.length > 1) { const wrong = new Set((t.planted || []).map(x => x.wrong_pic)), fixed = new Set((t.planted || []).filter(x => !x.unfixed).map(x => x.fixed_pic)), end = p.built;
      head.push(`<section class="bstrip"><h3>The build, picture by picture</h3><p class="hint">The ${int(film.length)} pictures this build renders, in order. The model sees each one before it writes the next cell.${t.ra ? ` “Own scene”: the camera, place and light the build set up itself. “Photo's camera and light”: the ${esc(MATCH_WORDS)}, not the build's scene.` : ''}</p><div class="filmrow">${film.map(x => { const m = String(x.view).startsWith('match:'), tag = wrong.has(x.key) ? 'wrong on purpose' : fixed.has(x.key) ? 'put right' : x.key === end ? (t.ra ? 'the build' : 'end of the build') : '';
        return `<button data-zoom="${x.key}" data-zlabel="${esc('Cell ' + x.cell + ': ' + picTag(x) + (tag ? ' (' + tag + ')' : ''))}" class="${wrong.has(x.key) ? 'w' : fixed.has(x.key) ? 'f' : x.key === end ? 'e' : ''}"><img loading="lazy" src="${th(x.key)}" alt=""><span><b class="num">cell ${int(x.cell)}</b>${tag ? ' ' + tag : ''}${t.ra ? `<em class="${m ? 'mt' : 'ow'}">${m ? 'photo\'s camera and light' : 'own scene'}</em>` : tag || m ? '' : ' ' + esc(words(x.view || ''))}</span></button>`; }).join('')}</div></section>`); }
  }
  if (t.kind !== 'short') { const sl = seenLine(p.seen, !!t.dropped); if (sl) head.push(sl); }
  const shp = (/^ref(\d)$/.exec((t.ra || {}).shape || '') || [0, 1])[1];
  if (t.kind !== 'short' && t.shape) head.push(t.shape.then_moved
    ? `<p class="fitline">The script measured ${int(t.shape.n)} face distances against photo ${shp} once, before its last face moves: the mean gap was ${fmt(t.shape.mean_mm, 1)} mm and the largest ${fmt(t.shape.max_mm, 1)} mm. The cells after it move the face; no later measurement exists.${(p.face || {}).fit_end != null ? ` The draw's own fit says how close those moves can bring the start head to this person: ${fmt(p.face.fit_end, 2)} mm on average (from ${fmt(p.face.fit_start, 2)} mm).` : ''}</p>`
    : `<p class="fitline">At the end of this build the script measured ${int(t.shape.n)} face distances against photo ${shp}: ${int(t.shape.out)} are still off by more than twice their measuring error, the mean gap is ${fmt(t.shape.mean_mm, 1)} mm and the largest ${fmt(t.shape.max_mm, 1)} mm.</p>`);
  const meta = [splitWords(t), t.n_tokens ? `${int(t.n_tokens)} tokens, ${int(t.n_loss)} of them trained on` : '', `${t.steps.filter(s => s.role !== 'user').length} model turns`].filter(Boolean).join('. ');
  let k = 0; const nm = t.steps.filter(s => s.model).length, ne = t.steps.filter(s => s.model && s.model.exact).length;
  return `${head.join('')}<p class="tmeta">${esc(meta)}.${t.dropped ? '' : ` <a class="lnk" href="${base()}/traces/${t.id}">Read it as the model does</a>`}</p>${t.has_model ? `<p class="mline"><b>Trained model on this example:</b> ${int(ne)} of ${int(nm)} turns written exactly as the script did. Each turn was generated with the script's own earlier cells as history; the model's code was not run here.</p>` : ''}<ol class="steps">${t.steps.map(s => stepHTML(t, s, ++k)).join('')}</ol>`;
}
function renderPerson() {
  if (S.P) markSeen(S.P.id);
  const p = S.P, el = $('v-person'), r = S.byId.get(p.id) || {}, fl = personFlags(p.id), pf = fl.find(f => !f.picture);
  const pics = p.refs.map((x, i) => ({ key: x.key, label: `Photo ${i + 1}: ${ANGLE[x.angle] || x.angle || 'reference'}`, sub: p.shots[i] ? `turned ${sgn(p.shots[i].yaw, '°')}, tilted ${sgn(p.shots[i].pitch, '°')}, ${fmt(p.shots[i].focal, 0)} mm` : '', ref: true }));
  if (p.built) pics.push({ key: p.built, label: p.built_kind === 'start' ? 'Start head of a short task' : 'Built by the script', sub: (BUILT_KIND[p.built_kind] || '') + (r.out === 'place_other' && p.built_kind === 'match' ? ' (in another place of the same kind: not trained on)' : ''), built: true });
  if (p.check && p.check !== p.built) pics.push({ key: p.check, label: 'Check shot', sub: 'The front view the software renders after submit. The model never sees it.' });
  if (isRA()) {                       /* the build stands beside photo 1; every photo says how it was taken */
    p.refs.forEach((x, i) => { const s = p.shots[i]; pics[i].label = `Photo ${i + 1}${i === 0 ? ', the main photo' : ''}`; pics[i].sub = s ? shotWords(s) : ''; pics[i].tag = s && s.expr ? s.expr.words + (s.expr.strength != null ? ' ' + fmt(s.expr.strength, 2) : '') : s ? 'face at rest' : ''; });
    const b = pics.findIndex(x => x.built);
    if (b > 1 && p.built_kind === 'own') { const cell = p.full ? (p.full.steps.flatMap(x => x.calls).find(c => c.pics.some(q => q.key === p.built)) || {}).cell : null;
      pics[b].label = 'The build'; if (p.full && p.full.dropped) pics[b].tag = 'dropped: ' + dropShort({ why: p.full.dropped }); pics[b].sub = `The finished head in the scene the build set up itself: its last own picture${cell ? ' (cell ' + int(cell) + ')' : ''}. Not a copy of the photo's camera or light.`; pics.splice(1, 0, pics.splice(b, 1)[0]); }
  }
  S._ppics = pics;
  const shorts = p.shorts || [], sidx = Math.min(S.sidx || 0, Math.max(0, shorts.length - 1));
  const tabs = [['full', p.full && p.full.dropped ? 'Full build, dropped' : 'Full build', p.full, 0]].concat(shorts.map((x, i) => ['short', shorts.length > 1 ? x.label : 'Short task', x, i])).filter(x => x[2]);
  const t = S.tab === 'short' ? shorts[sidx] : p.full;
  el.innerHTML = `<div class="phead"><div><div class="meta"><a href="${esc(wallHash())}">Everyone</a><span>${esc(L.block(p.block))}</span><span class="num">${int(p.n)} of ${int(p.of)}</span>${fl.length ? `<span class="mark">${fl.length === 1 ? 'defect flagged' : fl.length + ' defect flags'}</span>` : ''}</div><h1>Person <span class="num">${pnum(p.id)}</span></h1>${!p.full && (p.shorts || []).length ? '<p class="pnote">Short tasks only: no full build of this person is in the set.</p>' : ''}${p.full && p.full.dropped ? `<p class="pnote">The export dropped this person's full build (${esc(dropShort({ why: p.full.dropped }))}). It is shown below, marked, and is not in the training data.</p>` : ''}</div>
      <div class="ctl">${S.canFlag ? `<button class="btn${pf ? ' red' : ''}" data-flag="${p.id}">${pf ? 'Flagged' + (pf.note ? ': ' + esc(pf.note.slice(0, 50)) : '') : 'Flag as defect'}</button>` : ''}<a class="icon${p.prev ? '' : ' off'}" ${p.prev ? `href="${base()}/p/${p.prev}"` : ''} title="Previous person ( [ )">&#8249;</a><a class="icon${p.next ? '' : ' off'}" ${p.next ? `href="${base()}/p/${p.next}"` : ''} title="Next person ( ] )">&#8250;</a></div></div>
    <div class="pshots n${pics.length}${isRA() ? ' ra' : ''}" style="--pn:${pics.length}">${pics.map((x, i) => { const f = picFlag(p.id, x.key); return `<figure class="${x.ref ? 'ref' : 'bld'}${f ? ' flagged' : ''}"><button data-pzoom="${i}" title="Look closer"><img src="${img(x.key)}" alt=""></button><figcaption><b>${esc(x.label)}${x.tag ? `<i class="ptag${x.tag === 'face at rest' ? '' : ' ex'}">${esc(x.tag)}</i>` : ''}</b><span>${esc(x.sub)}</span>${S.canFlag ? `<button class="pf${f ? ' on' : ''}" data-pflag="${esc(x.key)}" data-plabel="${esc(x.label)}">${f ? 'flagged' : 'flag'}</button>` : ''}</figcaption></figure>`; }).join('')}</div>
    ${raNotesHTML(p, p.full)}
    <div class="pcols"><aside class="vals"><h2>What was drawn for this person</h2><table class="kv">${valueRows(p).map(([a, b]) => `<tr><th>${esc(a)}</th><td>${b}</td></tr>`).join('') || '<tr><td>The drawn values of this person are not there (yet).</td></tr>'}</table>
        ${(p.probes || []).length ? `<p class="also">The trained model was also tried live on this person: <a class="lnk" href="${base()}/model?probe=${esc(p.probes[0].id)}">${plural(p.probes.length, 'probe case')}</a>.</p>` : ''}${(p.live || []).length ? `<p class="also">The trained model built this person live: <a class="lnk" href="${base()}/model?live=1">see its build</a>.</p>` : ''}</aside>
      <div class="story">${tabs.length ? `<div class="seg ptabs">${tabs.map(x => `<button data-tab="${x[0]}" data-sidx="${x[3]}" class="${S.tab === x[0] && (x[0] === 'full' || x[3] === sidx) ? 'on' : ''}"${x[0] === 'short' ? ` title="${esc(x[2].ask)}"` : ''}>${esc(x[1])}<span class="num">${x[2].steps.filter(s => s.role !== 'user').length} turns</span></button>`).join('')}</div>` : '<p class="err">No example was made for this person (yet): only the reference photos exist.</p>'}${traceHTML(t, p)}</div></div>`;
}

/* ------------------------------------------------------------------ what varies */
function pick(rows, n) { if (rows.length <= n) return rows; const out = []; for (let k = 0; k < n; k++) out.push(rows[Math.floor(k * rows.length / n)]); return out; }
const angleKey = (r, v) => { const i = (r.angles || []).indexOf(v); return i < 0 ? null : (r.refs || [])[i + 1]; };          /* the photo of that kind */
function faces(rows, n, use, v) { const key = r => use === 'angle' ? angleKey(r, v) : use === 'ref' ? (r.n_refs ? 'ref.' + r.id + '.1' : null) : r.built;
  return `<span class="fcs">${pick(rows.filter(key), n).map(r => `<a href="${base()}/p/${r.id}" title="Person ${pnum(r.id)}"><img loading="lazy" src="${th(key(r), 's')}" alt=""></a>`).join('')}</span>`; }
/* the planted faults as pairs: the wrong picture and the picture after the fix */
function faultPairs(rows, v, n) { const of = r => (r.planted || []).find(x => fixKey(x) === v && x.wrong && x.fixed);
  return `<span class="fcs prs">${pick(rows.filter(of), n).map(r => { const x = of(r); return `<a href="${base()}/p/${r.id}/full" title="Person ${pnum(r.id)}: ${esc(x.what)}, wrong on purpose and ${x.unfixed ? 'not put right (the end of the build)' : 'put right'}"><img loading="lazy" src="${th(x.wrong, 's')}" alt=""><img loading="lazy" src="${th(x.fixed, 's')}" alt=""></a>`; }).join('')}</span>`; }
function tally(rows, fk, n = 7, use) {
  const [k, , get, order] = FKEY[fk], m = new Map(); for (const r of rows) for (const v of get(r)) { if (!m.has(v)) m.set(v, []); m.get(v).push(r); }
  let keys = order ? order.filter(v => m.has(v)) : [...m.keys()].sort((a, b) => m.get(b).length - m.get(a).length); for (const v of m.keys()) if (!keys.includes(v)) keys.push(v);
  const max = Math.max(1, ...keys.map(v => m.get(v).length));
  return `<div class="tl">${keys.map(v => `<div class="trow"><a class="l" href="${esc(withFacet(k, v))}" title="Show these people on the wall">${k === 'iris' && irisChip(v) ? `<i class="sw" style="background:${esc(irisChip(v))}"></i>` : ''}${esc(L[k](v))}</a><span class="c"><b class="num">${int(m.get(v).length)}</b><i class="bar"><i style="width:${(100 * m.get(v).length / max).toFixed(1)}%"></i></i><span class="pc num">${pct(m.get(v).length, rows.length)}</span></span>${n ? (use === 'pairs' && v !== 'none' ? faultPairs(m.get(v), v, Math.ceil(n / 2)) : faces(m.get(v), n, use === 'pairs' ? '' : use, v)) : ''}</div>`).join('')}</div>`;
}
/* a strip of dots: one per person, placed by a number */
function dots(rows, get, lo, hi, unit, d = 2, colour) {
  const vs = rows.map(r => [get(r), r]).filter(x => x[0] != null); if (!vs.length) return '<p class="hint">Not recorded.</p>';
  const a = lo ?? Math.min(...vs.map(x => x[0])), b = hi ?? Math.max(...vs.map(x => x[0])), W = 560, bins = new Map();
  const cs = vs.map(([v, r]) => { const x = Math.round((b > a ? (v - a) / (b - a) : 0.5) * (W - 8) / 4) * 4 + 4, y = bins.get(x) || 0; bins.set(x, y + 1); return `<circle cx="${x}" cy="${46 - y * 4}" r="1.7"${colour ? ` style="fill:${esc(colour(r) || '#bbb')};opacity:1"` : ''}/>`; });
  const top = Math.max(...bins.values()), mn = Math.min(...vs.map(x => x[0])), mx = Math.max(...vs.map(x => x[0]));
  return `<div class="dots"><svg viewBox="0 ${46 - Math.max(top, 8) * 4 - 4} ${W} ${Math.max(top, 8) * 4 + 12}" preserveAspectRatio="none" style="height:${Math.min(120, Math.max(top, 8) * 4 + 12)}px">${cs.join('')}</svg><div class="ax"><span>${fmt(a, d)}${unit}</span><span>drawn from ${fmt(mn, d)} to ${fmt(mx, d)}${unit}, median ${fmt(median(vs.map(x => x[0])), d)}${unit}</span><span>${fmt(b, d)}${unit}</span></div></div>`;
}
function scatter(rows, gx, gy, xr, yr, xl, yl) {
  const W = 300, H = 220, pts = rows.filter(r => gx(r) != null && gy(r) != null).map(r => `<circle cx="${(30 + (gx(r) - xr[0]) / (xr[1] - xr[0]) * (W - 40)).toFixed(1)}" cy="${(H - 26 - (gy(r) - yr[0]) / (yr[1] - yr[0]) * (H - 40)).toFixed(1)}" r="${rows.length > 600 ? 1.3 : 2.2}"/>`).join('');
  return `<svg class="scat" viewBox="0 0 ${W} ${H}"><rect x="30" y="14" width="${W - 40}" height="${H - 40}"/>${pts}<text x="30" y="${H - 8}">${xr[0]}</text><text x="${W - 10}" y="${H - 8}" text-anchor="end">${xr[1]} ${xl}</text><text x="26" y="${H - 28}" text-anchor="end">${yr[0]}</text><text x="26" y="22" text-anchor="end">${yr[1]}</text><text x="30" y="10">${yl}</text></svg>`;
}
function renderVaries() {
  const W = S.W, ev = W.evidence, el = $('v-varies'), rows = S.vblock ? S.rows.filter(r => r.block === S.vblock) : S.rows;
  if (!S.rows.length) { el.innerHTML = '<div class="page-head"><h1>Nothing of this set has landed yet</h1></div>'; return; }
  const blocks = W.blocks.filter(b => S.rows.some(r => r.block === b.key));
  const sec = (id, title, text, body) => `<section class="sec" id="s-${id}"><header><h2>${title}</h2>${text}</header><div>${body}</div></section>`;
  const sub = (title, hint, body) => `<div class="sub"><h3>${title}</h3>${hint ? `<p class="hint">${hint}</p>` : ''}${body}</div>`;
  const st = ev.style_table || {}, styles = Object.keys(st), used = new Set(rows.map(r => r.hair).filter(Boolean));
  const withHair = rows.filter(r => r.hair), bald = rows.filter(r => r.hfam === 'none');
  const tex = new Map(); for (const r of rows) if (r.tex != null) tex.set(r.tex, (tex.get(r.tex) || 0) + 1);
  const nIndex = +(ev.n_index || [])[0] || 0, nTones = (ev.tones || []).length, texMax = Math.max(1, ...tex.values());
  const pre = new Map(); for (const r of rows) for (const [n, w] of r.bases || []) { const x = pre.get(n) || [0, 0]; x[0]++; x[1] += w; pre.set(n, x); }
  const nPool = +ev.presets_pool || 0, preKeys = Array.from({ length: +ev.heads || 0 }, (_, k) => k + 1).sort((a, b) => ((pre.get(b) || [0])[0]) - ((pre.get(a) || [0])[0]) || a - b), preMax = Math.max(1, ...[...pre.values()].map(x => x[0]));
  const places = new Set(rows.map(r => r.place).filter(Boolean)), kinds = new Map(); for (const r of rows) for (const k of new Set(r.lkinds || [])) kinds.set(k, (kinds.get(k) || 0) + 1);
  const focal = new Map(); for (const r of rows) if (r.focal != null) focal.set(r.focal, (focal.get(r.focal) || 0) + 1);
  const builds = rows.filter(r => r.shape), fitted = rows.filter(r => r.fit_end != null);
  const outShare = builds.length ? builds.reduce((s, r) => s + r.shape.out, 0) / builds.reduce((s, r) => s + r.shape.n, 0) : null;
  const recs = W.recs.filter(x => !S.vblock || x.block === S.vblock), kindN = k => recs.filter(x => x.family === k);
  const hairBody = ['straight', 'wavy', 'curly', 'coily'].map(fam => { const ks = styles.filter(s => st[s].family === fam && used.has(s)).sort((a, b) => rows.filter(r => r.hair === b).length - rows.filter(r => r.hair === a).length); const n = rows.filter(r => r.hfam === fam).length;
    return sub(`${HFAM[fam]}: ${int(n)} people, ${int(ks.length)} styles`, '', `<div class="tl wide">${ks.map(s => { const rs = rows.filter(r => r.hair === s); return `<div class="trow"><a class="l" href="${esc(withFacet('hair', s))}" title="Show these people on the wall">${esc(cap1(hairWords(s)))}<small>${esc(s)}, ${esc(st[s].length || '')}${st[s].source === 'DiffLocks' ? ', DiffLocks' : ''}</small></a><span class="c"><b class="num">${int(rs.length)}</b></span>${faces(rs, 14)}</div>`; }).join('')}</div>`); }).join('') +
    sub(`No hair: ${int(bald.length)} people`, '', `<div class="tl wide"><div class="trow"><a class="l" href="${esc(withFacet('hfam', 'none'))}">No scalp hair<small>hair.remove()</small></a><span class="c"><b class="num">${int(bald.length)}</b></span>${faces(bald, 14)}</div></div>`);
  const fixed = [];
  const add = (t, d) => fixed.push(`<li><b>${t}</b><span>${d}</span></li>`);
  add(`One head mesh for everyone: ${plural((ev.topology || []).length, 'topology')}`, `Every person's file of drawn values names the same mesh layout (${(ev.topology || []).length === 1 ? 'one hash' : (ev.topology || []).length + ' hashes'}: ${esc(String((ev.topology || [])[0] || '?').slice(0, 12))}…). Faces differ only by where its points sit.`);
  add(`Every face is a mix of the same ${int(nPool)} preset heads`, `Each person mixes ${span(rows.map(r => (r.bases || []).length).filter(Boolean))} of them, some face regions separately, then every point is pushed at random, by up to ${fmt(median(rows.map(r => r.offset_mm)), 1)} mm for the median person and ${fmt(Math.max(...rows.map(r => r.offset_mm || 0)), 1)} mm at most. Nothing else shapes a face.`);
  if (builds.length) add('The built face often does not match the reference face', `A build starts from one neutral head and moves a fixed list of face features${fitted.length ? ` (${span(fitted.map(r => r.fit_moves))} of them per person)` : ''}. ${fitted.length ? `Fitting those to the person's true face brings the start head to within ${fmt(median(fitted.map(r => r.fit_end)), 2)} mm of the person on average (median over ${int(fitted.length)} people; start ${fmt(median(fitted.map(r => r.fit_start)), 2)} mm).` : ''} ${builds.filter(r => r.shape.then_moved).length * 2 > builds.length ? `In the ${int(builds.length)} full builds here the script measures the face once (${span(builds.map(r => r.shape.n))} distances against photo 1) and then moves it; no measurement comes after the last moves. At that one measurement ${fmt(100 * outShare, 0)} % of the distances are off by more than twice their measuring error (median largest gap ${fmt(median(builds.map(r => r.shape.max_mm)), 1)} mm).` : `In the ${int(builds.length)} full builds here the script's last measurement still has ${fmt(100 * outShare, 0)} % of the measured distances off by more than twice their measuring error (median largest gap ${fmt(median(builds.map(r => r.shape.max_mm)), 1)} mm).`} There is no likeness score in the data: judge it on the wall, photo beside build.`);
  if (nIndex) add(`Skin comes from ${int(nIndex)} texture sets in ${int(nTones)} tones: ${int(nIndex * nTones)} skins`, `These ${int(rows.length)} people use ${int(tex.size)} of the ${int(nIndex)} texture sets. Wrinkles, stubble and marks come with the texture set: no call changes one of them alone.`);
  add(`Expressions: ${(ev.expressions || []).map(esc).join(', ') || 'none recorded'} only`, 'Every render call in this set asks for the same expression, and no call can change it.');
  add('One light per person, used as it is', `All photos of a person share one light: ${int(rows.filter(r => r.lsrc === 'hdri').length)} people are lit by a photographed place, ${int(rows.filter(r => r.lsrc === 'rig').length)} by studio lights built in the scene. The task text gives the light in its capture notes and the build copies it: no example changes the light to match a photo by eye.${recs.some(x => x.out) ? ` In ${int(recs.filter(x => x.out).length)} full builds the notes give only the kind of place, and the build stands in another place of that kind (marked "not trained on").` : ''}`);
  add(`Hair: ${int(used.size)} stored styles`, `A person's hair is one stored style placed on their head, with a seed and a colour. No call changes length, parting or density.${(ev.styles_unused || []).length ? ` Never used here: ${ev.styles_unused.map(esc).join(', ')}.` : ''} Brows have no control of their own: they take the hair colour.`);
  if ((ev.no_call || []).length) add('No call exists for: ' + ev.no_call.map(esc).join(', '), `The instructions say so, and ${int(W.recs.filter(x => x.family === 'cannot_do').length)} short tasks teach the model to say it cannot be done.`);
  if ((ev.calls_unused || []).length) add(`${plural(ev.calls_unused.length, 'call')} the model is told about but no example uses`, ev.calls_unused.map(c => `<code>cg.${esc(c)}</code>`).join(' '));
  add('No age in years, no person label', 'No file of this set carries one. The only age signal is the wrinkle level of the skin texture. The mix of faces is whatever the draw gave: look at the wall.');
  const yawMax = Math.ceil(Math.max(1, ...rows.map(r => Math.abs(r.yaw || 0)))), pLo = Math.floor(Math.min(0, ...rows.map(r => r.pitch || 0))), pHi = Math.ceil(Math.max(1, ...rows.map(r => r.pitch || 0)));
  const camRange = v => { const rs = rows.filter(r => r.cam === v && r.yaw != null); return rs.length ? `turned ${fmt(Math.min(...rs.map(r => r.yaw)), 0)}° to ${sgn(Math.max(...rs.map(r => r.yaw)), '°', 0)}, tilted ${fmt(Math.min(...rs.map(r => r.pitch)), 0)}° to ${sgn(Math.max(...rs.map(r => r.pitch)), '°', 0)}` : ''; };
  const fulls = rows.filter(r => r.full), withFault = fulls.filter(r => (r.planted || []).length);
  const bl = k => recs.filter(x => x.block === k), isFull = x => x.kind === 'full' && !x.out, outs = recs.filter(x => x.out), anyOut = W.recs.some(x => x.out);
  const numRows = blocks.map(b => `<tr><th title="${esc(b.blurb)}">${esc(b.label)}</th><td class="num">${int(rows.filter(r => r.block === b.key).length)}</td><td class="num">${int(bl(b.key).filter(isFull).length)}</td><td class="num">${int(bl(b.key).filter(x => x.kind !== 'full').length)}</td>${anyOut ? `<td class="num dim">${int(bl(b.key).filter(x => x.out).length)}</td>` : ''}</tr>`).join('');
  const numbers = `<table class="nums"><thead><tr><th></th><th>People</th><th>Full builds</th><th>Short tasks</th>${anyOut ? '<th title="Full builds that stand in another place of the same kind than their photo, because the instruction did not name the place. Shown and marked, not trained on, and not in the count of full builds.">Set aside</th>' : ''}</tr></thead><tbody>${numRows}<tr class="tot"><th>${S.vblock ? 'This block' : 'All'}</th><td class="num">${int(rows.length)}</td><td class="num">${int(recs.filter(isFull).length)}</td><td class="num">${int(recs.filter(x => x.kind !== 'full').length)}</td>${anyOut ? `<td class="num dim">${int(outs.length)}</td>` : ''}</tr></tbody></table>${anyOut ? `<p class="hint numnote">Set aside: full builds that stand in another place than their photo. They are shown and marked "not trained on".</p>` : ''}`;
  const dw = ev.drop_words || {}, PART = { train: 'Train and held-out', test_full3: 'Test: full builds', test_small3: 'Test: short tasks', eval3y: 'Eval', dev3y: 'Dev' }, PARTB = { train: ['train', 'heldout'], test_full3: ['test_full'], test_small3: ['test_small'], eval3y: ['eval'], dev3y: ['dev'] };
  const outOf = part => (PARTB[part] || []).map(k => [k, W.recs.filter(x => x.out && x.block === k).length]).filter(x => x[1]);
  const dropped = (ev.dropped || []).map(d => { const subs = Object.keys(d.dropped).filter(k => /^full_dropped_/.test(k) && k !== 'full_dropped_measure_or_cell' && k !== 'full_dropped_invisible_fault'), main = Object.keys(d.dropped).filter(k => !/\.(full|short)$/.test(k) && !subs.includes(k));
    const line = k => `<tr${subs.includes(k) ? ' class="subr"' : ''}><th>${esc(dw[k] || DROP_MORE[k] || cap1(words(k)))}</th><td class="num">${int(d.dropped[k])}</td><td>${d.dropped[k + '.full'] != null || d.dropped[k + '.short'] != null ? `${plural(d.dropped[k + '.full'] || 0, 'full build')}, ${plural(d.dropped[k + '.short'] || 0, 'short task')}` : ''}</td></tr>`;
    const oo = outOf(d.part), on = oo.reduce((a, x) => a + x[1], 0);
    const rowsOut = main.flatMap(k => k === 'full_dropped_measure_or_cell' ? [k, ...subs] : [k]).map(line).join('') + (on ? `<tr class="late"><th>Full build: ${esc((W.out_words || {}).place_other || '')}. Found after the export: still shown, marked "not trained on"</th><td class="num">${int(on)}</td><td>${oo.length > 1 ? oo.map(x => `${int(x[1])} ${esc(BLK[x[0]] || x[0])}`).join(', ') : ''}</td></tr>` : '');
    return `<div class="dropb"><h3>${esc(PART[d.part] || cap1(words(d.part)))}</h3><p>The boxes wrote ${int((d.read.full || 0) + (d.read.short || 0))} examples (${int(d.read.full || 0)} full builds, ${int(d.read.short || 0)} short tasks)${d.not_written ? ` and gave up on ${int(d.not_written)}` : ''}. The export kept <b class="num">${int(d.kept.all || 0)}</b>: ${int(d.kept.full || 0)} full builds and ${int(d.kept.short || 0)} short tasks of ${int(d.people)} people.</p>${rowsOut ? `<table class="nums drop"><tbody>${rowsOut}</tbody></table>` : '<p class="hint">Nothing was left out.</p>'}</div>`; }).join('');
  const JUMP = [['numbers', 'Numbers'], ['rounda', 'Round A'], ['hair', 'Hair'], ['fixed', 'Fixed or weak'], ['colour', 'Hair colour'], ['skin', 'Skin'], ['eyes', 'Eyes'], ['light', 'Light'], ['camera', 'Camera'], ['face', 'Face shape'], ['tasks', 'Tasks'], ['planted', 'Planted faults'], ['dropped', 'Left out']];
  el.innerHTML = `<div class="page-head vhead" id="s-numbers"><div><h1>What changes from person to person, and what never does</h1><p>Counted from ${S.vblock ? 'the ' + int(rows.length) + ' people of one block' : 'all ' + int(rows.length) + ' people'} of this set${W.kept_only ? (W.adult_check === false ? ': every example of its export' : ': only what the export kept') : ''}. The faces are real examples: click one to open the person, click a row to see everyone with that value on the wall.</p></div>
      <div class="vnums">${numbers}</div>
      <div class="seg vblock"><button data-vblock="" class="${S.vblock ? '' : 'on'}">Everyone<span class="num">${int(S.rows.length)}</span></button>${blocks.map(b => `<button data-vblock="${b.key}" class="${S.vblock === b.key ? 'on' : ''}" title="${esc(b.blurb)}">${esc(b.label)}<span class="num">${int(S.rows.filter(r => r.block === b.key).length)}</span></button>`).join('')}</div></div>
    <nav class="vjump" aria-label="Sections of this page">${JUMP.filter(x => x[0] === 'planted' ? withFault.length : x[0] === 'dropped' ? dropped : x[0] === 'rounda' ? !!ev.ra : true).map(x => `<button data-jump="s-${x[0]}">${x[1]}</button>`).join('')}</nav>
    ${ev.ra ? `<section class="sec" id="s-rounda"><header><h2>Round A: photos like real ones</h2><p>Up to three reference photos per person. The main photo can be off-centre, loose or tight, rolled, turned, and can carry an expression. The task may leave capture facts out, and a measure may refuse a photo for a real reason.${Object.keys(ev.ra.readout || {}).length ? ' Round B adds: the notes can also leave out the camera tilt, the face controls are read from a photo, and the light measure can answer with a side only.' : ''} Counted over all ${ev.ra.made ? 'kept ' : ''}full builds of the set.</p></header><div class="rasum">${raSumHTML(true)}</div></section>` : ''}
    ${sec('hair', `Hair: ${int(used.size)} styles in four families, and ${int(bald.length)} bald heads`, `<p>The style is drawn evenly over the stored styles, whatever the face: no person label and no age goes into the draw. That is why long hair and short crops land on every kind of head.</p>`, hairBody)}
    <section class="sec weak" id="s-fixed"><header><h2>What is fixed or weak</h2><p>Plainly, with the numbers this set gives.</p></header><ul class="weaklist">${fixed.join('')}</ul></section>
    ${sec('colour', 'Hair colour', '<p>Six colour classes; which are likely leans with the skin tone. Grey is a separate share on top.</p>', `<div class="cols">${sub('Colour class', '', tally(rows, 'hcol', 6))}${sub('Melanin against red share', 'One dot per person. Melanin: 0.35 light blond, 0.99 black.', scatter(rows.filter(r => r.hmel != null), r => r.hmel, r => r.hred, [0.3, 1], [0, 1], 'melanin', 'red share'))}</div>${sub('Grey', '', tally(rows, 'grey', 8))}`)}
    ${sec('skin', 'Skin', '<p>One tone and one texture set per person. The wrinkle level of the texture is the only age signal.</p>', `<div class="cols">${sub('Tone', '', tally(rows, 'tone', 5))}${sub('Wrinkle level of the texture', '', tally(rows, 'age', 5))}</div>${nIndex ? sub(`Texture sets: ${int(tex.size)} of ${int(nIndex)} used`, 'One cell per texture set, brighter when more people have it.', `<div class="cells">${Array.from({ length: nIndex }, (_, i) => `<i title="set ${i}: ${int(tex.get(i) || 0)} people" style="opacity:${tex.get(i) ? 0.25 + 0.75 * tex.get(i) / texMax : 0.07}"></i>`).join('')}</div>`) : ''}`)}
    ${sec('eyes', 'Eyes', `<p>${int(new Set(rows.map(r => r.iris).filter(Boolean)).size)} iris classes. The chip is the colour the project's own iris model gives for the drawn values.</p><p>Blue, green or grey eyes by skin tone: ${(FKEY.tone[3]).filter(t => rows.some(r => r.tone === t)).map(t => { const rs = rows.filter(r => r.tone === t); return `${L.tone(t).toLowerCase()} ${int(rs.filter(r => ['blue', 'green', 'grey'].includes(r.iris)).length)} of ${int(rs.length)}`; }).join(', ')}.</p>`, `<div class="cols">${sub('Iris class', '', tally(rows, 'iris', 5))}${sub('Iris pigment', 'One dot per person, in its own iris colour.', dots(rows, r => r.imel, 0, null, '', 2, r => r.iris_rgb))}</div>`)}
    ${sec('light', `Light: ${int(places.size)} photographed places and a built studio`, `<p>Each person has one light for all their photos: ${int(rows.filter(r => r.lsrc === 'hdri').length)} are lit by a photographed place, ${int(rows.filter(r => r.lsrc === 'rig').length)} by studio lights built in the scene. Place names are not shown; the class is.</p>`, `<div class="cols">${sub('What lights the photos', 'The faces are reference photos, where the light shows.', tally(rows, 'light', 5, 'ref'))}${sub('Added lights', `${int(rows.filter(r => (r.lkinds || []).length).length)} of ${int(rows.length)} people have at least one. Each row counts the people with that kind of lamp.`, `<div class="tl">${[...kinds.entries()].sort((a, b) => b[1] - a[1]).map(([k, n]) => `<div class="trow"><span class="l">${esc(cap1(words(k)))}</span><span class="c"><b class="num">${int(n)}</b><i class="bar"><i style="width:${(100 * n / Math.max(...kinds.values())).toFixed(1)}%"></i></i></span></div>`).join('')}</div>`)}</div>${sub('White balance', '', dots(rows, r => r.wb, null, null, ' K', 0))}`)}
    ${sec('camera', 'Camera', `<p>Photo 1 is the ${isRA() ? 'main photo' : 'front view'} the build matches: turned ${fmt(Math.max(...rows.map(r => Math.abs(r.yaw || 0))), 0)}° at most and tilted ${fmt(Math.max(...rows.map(r => Math.abs(r.pitch || 0))), 0)}° at most. The second and third photo are a three-quarter view, a profile, a view from above or below, or a close-up; ${int(rows.filter(r => r.n_refs === 2).length)} people have two photos, ${int(rows.filter(r => r.n_refs >= 3).length)} have three.</p>`, `${rows.some(r => r.cam) ? sub('Photo 1: which camera range', `Near the front: ${camRange('v1') || 'nobody here'}. Wider range (v2): ${camRange('v2') || 'nobody here'}. In v2 the extra photo is also drawn from ranges and can be a three-quarter view.`, tally(rows, 'cam', 7, 'ref')) : ''}<div class="cols">${sub('Photo 1: turn and tilt', 'One dot per person, in degrees.', scatter(rows, r => r.yaw, r => r.pitch, [-yawMax, yawMax], [pLo, pHi], '° turn', '° tilt'))}${sub('Photo 1: lens', '', `<div class="tl">${[...focal.entries()].sort((a, b) => a[0] - b[0]).map(([k, n]) => `<div class="trow"><span class="l">${fmt(k, 0)} mm</span><span class="c"><b class="num">${int(n)}</b><i class="bar"><i style="width:${(100 * n / Math.max(...focal.values())).toFixed(1)}%"></i></i></span></div>`).join('')}</div>`)}</div>${sub('How much of the frame the face fills', '', dots(rows, r => r.frac == null ? null : 100 * r.frac, null, null, ' %', 0))}${sub('The other photos', 'A person counts once for each kind they have. The faces are the photos of that kind.', tally(rows, 'angle', 7, 'angle'))}`)}
    ${sec('face', `Face shape: mixes of ${int(nPool)} preset heads`, `<p>How often each preset is one of a person's base heads: ${int(pre.size)} of ${int(nPool)} are used, each by ${span([...pre.values()].map(x => x[0]))} people.</p><p class="hint">The preset heads are shown by number, not by name. They say nothing about the people here, who carry no person label and no age.</p>`, `<div class="prebars">${preKeys.map(n => { const x = pre.get(n) || [0, 0]; return `<div><span>Head ${int(n)}</span><i class="bar"><i style="width:${(100 * x[0] / preMax).toFixed(1)}%"></i></i><b class="num">${int(x[0])}</b></div>`; }).join('')}</div>${sub('How far the random push moves a point at most', '', dots(rows, r => r.offset_mm, 0, null, ' mm', 1))}`)}
    ${sec('tasks', `Tasks: one long kind and ${int(W.kinds.filter(k => k.key !== 'full_episode' && kindN(k.key).length).length)} short kinds`, `<p>A full build here is ${span(recs.filter(x => x.kind === 'full').map(x => x.cells))} cells of code. A short task is one instruction on a finished head.</p>`, `<div class="tl wide tasks">${W.kinds.map(k => { const xs = kindN(k.key); return xs.length ? `<a class="trow" href="${base()}/traces/${xs[0].id}?kind=${encodeURIComponent(k.key)}"><span class="l">${esc(k.label)}<small>${esc(k.blurb)}${xs.some(x => x.out) ? ` ${int(xs.filter(x => x.out).length)} more are set aside (not trained on).` : ''}</small></span><span class="c"><b class="num">${int(xs.filter(x => !x.out).length)}</b></span><span class="eg">“${esc(xs[Math.floor(xs.length / 2)].ask.length > 150 ? xs[Math.floor(xs.length / 2)].ask.slice(0, 150).replace(/\s+\S*$/, '') + ' …' : xs[Math.floor(xs.length / 2)].ask)}”</span></a>` : ''; }).join('')}</div>`)}
    ${withFault.length ? sec('planted', `Planted faults: ${int(withFault.length)} of ${int(fulls.length)} full builds carry one`, `<p>Not defects. One value is written wrong on purpose, the build's own picture shows it, and a later cell puts it right. The wrong cell is read by the model but not trained on; the fix is. A build can carry more than one.</p><p class="hint">Head size: how much of the frame the head fills. View turn: the camera stands too far to one side. Unwanted hair: hair on a head that has none. Planted skin tone: the first skin tone class is wrong and a later cell corrects it${fulls.some(r => (r.planted || []).some(x => x.unfixed)) ? ` (${int(fulls.filter(r => (r.planted || []).some(x => x.unfixed)).length)} build never sets it back: "${TONE_OPEN}")` : ''}. Each pair of pictures: wrong on purpose, then put right.</p>`, tally(fulls, 'fix', 8, 'pairs')) : ''}
    ${dropped ? `<section class="sec" id="s-dropped"><header><h2>Left out</h2><p>${ev.ra && ev.ra.made ? `The ${plural(ev.ra.made - ev.ra.builds, 'full build')} the export dropped ${ev.ra.made - ev.ra.builds === 1 ? 'is' : 'are'} shown on the people wall and on the person's page, marked "dropped" with the reason, so that what each rule throws out can be seen. They are in no count of this page but the table below. Nothing else that the export left out is shown.` : 'Numbers only: nothing that the export left out is shown anywhere in this explorer.'}</p>${anyOut ? `<p>One group was found after the export: ${int(W.recs.filter(x => x.out).length)} full builds that stand in another place than their photo. They are in the export's files, so they stay viewable here, marked "not trained on", and are counted apart.</p>` : ''}</header><div class="dropgrid">${dropped}</div></section>` : ''}`;
}

/* ------------------------------------------------------------------ traces: the example as the model reads it */
function traceList() {
  const t = S.tr, W = S.W; let xs = W.recs;
  if (t.kind) xs = xs.filter(x => x.family === t.kind); if (t.block) xs = xs.filter(x => x.block === t.block);
  if (t.q) { const ws = t.q.toLowerCase().split(/\s+/).filter(Boolean), hay = x => x._hay || (x._hay = [x.ask, x.person, pnum(x.person), L.sfam(x.family), x.kind === 'full' ? 'full build' : 'short task', (x.planted || []).map(k => `${words(k)} ${FIXS[k] || ''} ${(W.fault_words || {})[k] || ''} planted fault`).join(' '), x.out ? 'not trained on another place' : ''].join(' ').toLowerCase()); xs = xs.filter(x => ws.every(w => hay(x).includes(w))); }
  return xs;
}
async function openTraces(id, q) {
  const t = S.tr, el = $('v-traces'); if (q.get('kind') != null) t.kind = q.get('kind');
  if (!S.W.recs.length) { el.innerHTML = '<div class="page-head"><h1>No example has landed yet</h1></div>'; return; }
  if (!id) { const xs = traceList(); id = t.id || (S.W.recs.find(x => x.kind === 'full' && x.slip && x.split === 'train') || xs[0] || S.W.recs[0]).id; history.replaceState(null, '', base() + '/traces/' + id); }
  renderTraces();
  if (t.data && t.data.id === id) return;
  t.id = id; let d; try { d = await getJSON(`/api/s/${S.set}/trace/${id}`); } catch (e) { $('trbody').innerHTML = '<p class="err">This address names no example of this set.</p>'; return; }
  if (t.id !== id) return; t.data = d; renderTraces();
}
function seenHTML(d) {
  const blk = (cls, who, note, body) => `<div class="tb ${cls}"><div class="gut"><b>${who}</b><span>${note}</span></div><div class="txt">${body}</div></div>`;
  const out = [blk('ctx', 'system', 'read, not trained on', `<details${S.tr.sys ? ' open' : ''} id="sysd"><summary>The standing instructions and the list of calls: ${int(S.W.system_words)} words, the same in every example</summary><pre>${esc(d.system)}</pre></details>`)];
  for (const s of d.steps) {
    if (s.role === 'user') { out.push(blk('ctx', 'user', 'read, not trained on', `<pre>${esc(s.text)}</pre>${s.pics.map(p => `<button class="tp" data-zoom="${p.key}" data-zlabel="${esc(p.label)}"><img src="${th(p.key)}" alt=""><span>picture ${(p.size || []).join('×')}</span></button>`).join('')}`)); continue; }
    out.push(blk(s.trained ? 'loss' : 'ctx skip', 'assistant', s.trained ? 'trained on' : s.no_loss === 'slip' || s.no_loss === 'fault' ? 'planted wrong cell: read, not trained on' : 'history: read, not trained on', `<pre>${hl(s.as_seen)}</pre>`));
    for (const c of s.calls) out.push(blk('ctx', 'tool reply', 'read, not trained on', `<pre>${replyHTML(c.reply)}</pre>${c.pics.map(p => `<button class="tp" data-zoom="${p.key}" data-zlabel="${esc(picTag(p))}"><img src="${th(p.key)}" alt=""><span>picture ${(p.size || []).join('×')}</span></button>`).join('')}`));
  }
  return out.join('');
}
function rawText(d) {
  const out = ['[system: read, not trained on]\n' + d.system];
  for (const s of d.steps) {
    if (s.role === 'user') { out.push('[user: read, not trained on]\n' + s.text + s.pics.map(p => `\n[picture ${(p.size || []).join('x')}]`).join('')); continue; }
    out.push(`[assistant: ${s.trained ? 'trained on' : s.no_loss === 'slip' || s.no_loss === 'fault' ? 'planted wrong cell, read, not trained on' : 'history, read, not trained on'}]\n` + s.as_seen);
    for (const c of s.calls) out.push('[tool reply: read, not trained on]\n' + c.reply + c.pics.map(p => `\n[picture ${(p.size || []).join('x')}]`).join(''));
  }
  return out.join('\n\n');
}
function renderTraces() {
  const t = S.tr, W = S.W, el = $('v-traces'), xs = traceList(), d = t.data && t.data.id === t.id ? t.data : null;
  const kinds = W.kinds.filter(k => W.recs.some(x => x.family === k.key)), blocks = W.blocks.filter(b => W.recs.some(x => x.block === b.key));
  const row = x => `<a class="trw${x.id === t.id ? ' on' : ''}" href="${base()}/traces/${x.id}"><b>${esc((W.kinds.find(k => k.key === x.family) || {}).label || x.family)}</b><span class="num">${pnum(x.person)}</span><span class="ask">${esc(x.kind === 'full' ? (x.out ? 'Not trained on. ' : '') + ((x.planted || []).length ? `Planted: ${x.planted.map(k => (FIXS[k] || words(k)).toLowerCase().replace(/^planted /, '')).join(', ')}` : 'Build the person in the reference photos') : x.ask)}</span><i class="num">${x.n_tokens ? int(x.n_tokens) : ''}</i></a>`;
  const pos = xs.findIndex(x => x.id === t.id);
  el.innerHTML = `<div class="trwrap"><aside class="trlist"><div class="trf"><select id="trkind" aria-label="Kind of task"><option value="">Every kind (${int(W.recs.length)})</option>${kinds.map(k => `<option value="${esc(k.key)}" ${t.kind === k.key ? 'selected' : ''}>${esc(k.label)} (${int(W.recs.filter(x => x.family === k.key).length)})</option>`).join('')}</select>
        <select id="trblock" aria-label="Block"><option value="">Every block</option>${blocks.map(b => `<option value="${b.key}" ${t.block === b.key ? 'selected' : ''}>${esc(b.label)} (${int(W.recs.filter(x => x.block === b.key).length)})</option>`).join('')}</select>
        <input id="trq" type="search" placeholder="Search instructions, faults, people" value="${esc(t.q)}" aria-label="Search instructions, planted faults and person numbers"></div>
        <p class="hint">${int(xs.length)} examples. The number on the right is the example's length in tokens.</p><div class="trrows">${xs.slice(0, 400).map(row).join('')}${xs.length > 400 ? `<p class="hint">${int(xs.length - 400)} more: narrow the list.</p>` : ''}</div></aside>
      <div class="trmain">${d ? `<div class="trhead"><div><div class="meta"><span>${esc(d.label)}</span><a href="${base()}/p/${d.person}">Person ${pnum(d.person)}</a><span>${esc(L.block(d.block))}</span><span>${esc(splitWords(d))}</span></div>
          <h1>${d.n_tokens ? `<span class="num">${int(d.n_tokens)}</span> tokens read, <span class="num">${int(d.n_loss)}</span> trained on` : 'One example, as the model reads it'}</h1>
          <p class="legend2"><i class="k loss"></i> The model is trained to write the yellow-edged turns. <i class="k ctx"></i> Everything else it only reads: the instructions, the photos, what the software printed, and cells marked as history or planted wrong cells.</p><p class="hint masked">Masked on this page only: every place id reads place_NNN and file paths read [path]. The model is trained on the real ones.${d.out ? ' ' + esc(splitWords(d)) + '.' : ''}</p></div>
          <div class="ctl"><span class="seg"><button data-trmode="seen" class="${t.mode === 'seen' ? 'on' : ''}">Marked up</button><button data-trmode="raw" class="${t.mode === 'raw' ? 'on' : ''}">One raw text</button></span>${pos > 0 ? `<a class="icon" href="${base()}/traces/${xs[pos - 1].id}" title="Previous">&#8249;</a>` : '<a class="icon off">&#8249;</a>'}${pos >= 0 && pos < xs.length - 1 ? `<a class="icon" href="${base()}/traces/${xs[pos + 1].id}" title="Next">&#8250;</a>` : '<a class="icon off">&#8250;</a>'}</div></div>
        <div id="trbody">${t.mode === 'raw' ? `<pre class="rawtext">${esc(rawText(d))}</pre>` : seenHTML(d)}</div>` : '<div id="trbody"><p class="hint">Loading the example.</p></div>'}</div></div>`;
}

/* ------------------------------------------------------------------ the trained model */
async function openModel(q) {
  const el = $('v-model');
  if (!S.M) { el.innerHTML = '<div class="page-head"><h1>Loading the model\'s results</h1></div>'; try { S.M = await getJSON(`/api/s/${S.set}/model`); } catch (e) { el.innerHTML = '<p class="err">The model results did not load.</p>'; return; } }
  renderModel();
  const pr = q.get('probe'); if (pr) { const n = document.getElementById('pr-' + pr); if (n) { n.classList.add('sel'); n.scrollIntoView({ block: 'center' }); } } else if (q.get('live')) { const n = $('m-live'); if (n) n.scrollIntoView(); }
}
function renderModel() {
  const M = S.M, el = $('v-model'), T = M.turns;
  if (!T.length && !M.probes.length) { el.innerHTML = '<div class="page-head"><h1>No model has been run on this set</h1><p>When a trained model\'s answers for the held-out people exist, they appear here next to the script\'s.</p></div>'; return; }
  const ex = T.filter(t => t.exact).length, bex = T.filter(t => t.base_exact).length, people = new Set(T.map(t => t.person)).size;
  const kinds = M.kinds.filter(k => T.some(t => t.family === k.key));
  const met = (M.metrics || {}).tuned || {}, agree = met.all && met.all.turns === T.length && met.all.turn_exact === `${ex}/${T.length}`;
  const krows = kinds.map(k => { const ts = T.filter(t => t.family === k.key), e = ts.filter(t => t.exact).length, b = ts.filter(t => t.base_exact).length; return `<tr class="${S.mf.kind === k.key ? 'on' : ''}" data-mkind="${esc(k.key)}"><th>${esc(k.label)}</th><td class="num">${int(new Set(ts.map(t => t.rec)).size)}</td><td class="num">${int(ts.length)}</td><td class="barc"><i class="bar"><i style="width:${(100 * e / ts.length).toFixed(1)}%"></i></i></td><td class="num">${int(e)}</td><td class="num">${pct(e, ts.length)}</td><td class="num dim">${pct(b, ts.length)}</td></tr>`; }).join('');
  /* full builds: exact share by step */
  const fb = T.filter(t => t.kind === 'full'), steps = [...new Set(fb.map(t => t.step))].sort((a, b) => a - b);
  const byRec = new Map(); for (const t of T) { if (S.mf.kind && t.family !== S.mf.kind) continue; if (!byRec.has(t.rec)) byRec.set(t.rec, []); byRec.get(t.rec).push(t); }
  let recs = [...byRec.entries()]; if (S.mf.exact === 'no') recs = recs.filter(([, ts]) => ts.some(t => !t.exact)); if (S.mf.exact === 'yes') recs = recs.filter(([, ts]) => ts.every(t => t.exact));
  recs.sort((a, b) => (a[1][0].kind === 'full' ? 0 : 1) - (b[1][0].kind === 'full' ? 0 : 1) || a[0].localeCompare(b[0]));
  const recInfo = id => S.W.recs.find(x => x.id === id) || {};
  const rrow = ([id, ts]) => { const r = S.byId.get(ts[0].person) || {}, info = recInfo(id); ts.sort((a, b) => a.turn - b.turn);
    return `<div class="mrow${S.mopen === id ? ' open' : ''}" data-mrec="${id}"><a class="who" href="${base()}/p/${ts[0].person}/${ts[0].kind === 'full' ? 'full' : 'short'}" title="Open the person">${r.built ? `<img src="${th(r.built, 's')}" alt="">` : ''}</a><div class="what"><b>${esc((M.kinds.find(k => k.key === ts[0].family) || {}).label || ts[0].family)}</b><span>${esc(ts[0].kind === 'full' ? 'Person ' + pnum(ts[0].person) : info.ask || '')}</span></div><div class="sq">${ts.map(t => `<i class="${t.exact ? 'y' : 'n'}${t.tool === 'submit' ? ' sub' : ''}" title="Turn ${t.step + 1}: ${t.exact ? 'the same as the script' : 'different from the script'}"></i>`).join('')}</div><span class="num sc">${ts.filter(t => t.exact).length}/${ts.length}</span></div>${S.mopen === id ? `<div class="mdetail" id="mdetail">${S._md && S._md.id === id ? modelDetail(S._md) : '<p class="hint">Loading.</p>'}</div>` : ''}`; };
  const cats = [...new Set(M.probes.map(p => p.category))], catWords = c => cap1(String(c || '').replace(/^HDRI\b/, 'A photographed place').replace('(v1 cases)', '(cases of the first probe set)'));
  const mfull = met.full, bfull = ((M.metrics || {}).base || {}).full, soft = m => `${fmt(m.python_cell_parses_pct, 0)} %, ${fmt(m.call_fn_right_pct, 0)} % and ${fmt(m.call_fn_and_args_right_pct, 0)} %`;
  const probe = p => { const r = S.byId.get(p.person) || {}; return `<article class="probe ${p.passed ? 'passed' : 'failed'}" id="pr-${esc(p.id)}"><button class="pic" data-zoom="${p.pic || ''}" data-zlabel="What the model's code produced" ${p.pic ? '' : 'disabled'}>${p.pic ? `<img src="${th(p.pic)}" alt="">` : ''}</button><div class="pb"><div class="verdict">${p.passed ? 'passed' : 'failed'}</div><blockquote>${esc(p.ask)}</blockquote><p class="about">${esc(cap1(p.what || ''))}. On <a class="lnk" href="${base()}/p/${p.person}">person ${pnum(p.person)}</a>.</p>
      ${p.text.length ? `<p class="said">It said: “${esc(p.text.join(' '))}”</p>` : ''}${p.cells.filter(c => c[0] === 'python').length ? `<pre class="code">${p.cells.filter(c => c[0] === 'python').map(c => hl(c[1])).join('\n<i class="c"># next cell</i>\n')}</pre>` : '<p class="said">It wrote no code and submitted.</p>'}
      ${p.cells.some(c => String(c[1]).includes('not_a_place')) ? '<p class="about">not_a_place stands for a word the model passed as a place id that the catalogue does not have. Like every place id, the word itself is not shown.</p>' : ''}
      ${p.passed ? (p.behaviour ? `<p class="why ok">${esc(cap1(p.behaviour))}.</p>` : '') : `<p class="why">${esc(whyWords(p))}</p>`}</div></article>`; };
  el.innerHTML = `<div class="page-head"><h1>How the trained model did on people it never saw</h1><p>${int(people)} held-out people, ${int(byRecAll(T))} examples, ${int(T.length)} turns. For each turn the model was given the script's own history and asked for the next cell. It wrote exactly the script's cell in <b>${int(ex)} of ${int(T.length)} turns (${pct(ex, T.length)})</b>; before training, the same model did so in ${int(bex)}.${agree ? ' These counts are made here from the answer files and agree with the run\'s own metrics file.' : ''}</p>
      <p class="hint">Exact is a hard yardstick: a full build's numbers depend on measurements, so a cell can be reasonable and still not identical. ${M.config ? `Training: ${int(M.config.train_examples)} examples, ${int(M.config.epochs)} passes, adapter rank ${int(M.config.r)}${M.done && M.done.train_seconds ? `, ${fmt(M.done.train_seconds / 60, 0)} minutes on one ${esc(M.config.gpu || 'GPU')}` : ''}.` : ''}</p>
      ${mfull && mfull.python_cell_parses_pct != null ? `<p class="hint">Softer yardsticks from the run's metrics file, full builds only: share of cells that are valid Python, share of calls that name the right function, share of calls with the right function and the right values: ${soft(mfull)}${bfull && bfull.python_cell_parses_pct != null ? ` (before training: ${soft(bfull)})` : ''}.</p>` : ''}</div>
    <section class="sec"><header><h2>By kind of task</h2><p>Short tasks: ${int(T.filter(t => t.kind !== 'full' && t.exact).length)} of ${int(T.filter(t => t.kind !== 'full').length)} turns exact. Full builds: ${int(fb.filter(t => t.exact).length)} of ${int(fb.length)}.</p><p class="hint">Click a row to list only that kind below.</p></header><div>
      <table class="mt"><thead><tr><th></th><th>examples</th><th>turns</th><th></th><th>exact turns</th><th>after training</th><th>before training</th></tr></thead><tbody>${krows}</tbody></table>
      ${steps.length ? `<div class="sub"><h3>Full builds, turn by turn</h3><p class="hint">Share of the ${int(new Set(fb.map(t => t.rec)).size)} held-out builds whose turn is exactly the script's.</p><div class="stepbars">${steps.map(s => { const ts = fb.filter(t => t.step === s), e = ts.filter(t => t.exact).length; return `<div title="${int(e)} of ${int(ts.length)}"><i style="height:${(100 * e / ts.length).toFixed(1)}%"></i><b class="num">${pct(e, ts.length)}</b><span>turn ${s + 1}</span></div>`; }).join('')}</div></div>` : ''}</div></section>
    <section class="sec"><header><h2>Every held-out example</h2><p>One square per turn: light is exactly the script's cell, red is not. Click a row to read both versions.</p>
      <div class="seg"><button data-mexact="" class="${S.mf.exact ? '' : 'on'}">All</button><button data-mexact="no" class="${S.mf.exact === 'no' ? 'on' : ''}">With a difference</button><button data-mexact="yes" class="${S.mf.exact === 'yes' ? 'on' : ''}">All exact</button></div>${S.mf.kind ? `<p><button class="chip on x" data-mkind="">${esc((M.kinds.find(k => k.key === S.mf.kind) || {}).label)}</button></p>` : ''}</header><div class="mrows">${recs.map(rrow).join('') || '<p class="hint">None.</p>'}</div></section>
    ${M.probes.length ? `<section class="sec" id="m-probes"><header><h2>${int(M.probes.length)} live probes: ${int(M.probes.filter(p => p.passed).length)} passed</h2><p>New sentences the training data does not contain, run for real: the model's code was executed and the result checked. The picture is what its code produced.</p><p class="hint">The sentences are shown as they were sent. A “her” or “his” in one is the probe's wording: the data has no person label for anyone.</p>
      <table class="mt small"><tbody>${cats.map(c => { const ps = M.probes.filter(p => p.category === c); return `<tr><th>${esc(catWords(c))}</th><td class="num">${ps.filter(p => p.passed).length} of ${ps.length}</td></tr>`; }).join('')}</tbody></table></header><div class="probes">${M.probes.map(probe).join('')}</div></section>` : ''}
    ${M.live.length ? `<section class="sec" id="m-live"><header><h2>${int(M.live.length)} full builds, run live</h2><p>The model built these held-out people on its own, cell after cell, with its own code executed. Left to right: the reference photo, the script's head, the model's head (its check shot).</p></header><div>${M.live.map(liveHTML).join('')}</div></section>` : ''}`;
}
const byRecAll = T => new Set(T.map(t => t.rec)).size;
function whyWords(p) {
  const out = [];
  for (const [k, v] of Object.entries(p.missing || {})) out.push(v && typeof v === 'object' && 'asked' in v ? `${k}: asked for ${v.asked}, is ${v.is}` : `${k}: ${typeof v === 'string' ? v : JSON.stringify(v)}`);
  for (const [k, v] of Object.entries(p.unasked || {})) out.push(`changed without being asked: ${k} = ${typeof v === 'string' ? v : JSON.stringify(v)}`);
  if (p.errors.length) out.push(`${plural(p.errors.length, 'error')} while running`);
  return out.length ? 'Not reached. ' + out.join('; ') + '.' : (p.why || 'Failed.');
}
const PAIR = { 'hair.grow_style.style': 'Hair style', 'hair.set_colour.melanin': 'Hair melanin', 'hair.set_colour.redness': 'Hair red share', 'eyes.set_iris_melanin.od550': 'Iris pigment', 'skin.set_tone.tone': 'Skin tone', 'skin.set_texture.index': 'Skin texture set', 'skin.set_tone_offset.lighter_share': 'Skin fine-tune, lighter', 'camera.set_view.yaw_deg': 'Camera turn', 'camera.set_lens.focal_mm': 'Lens', 'env.set_hdri.hdri_id': 'Photographed place', 'env.set_hdri.rotation_deg': 'Place turned by' };
function pairValue(k, v) {
  if (v === 'None' || v === '') return 'none';
  if (k.endsWith('.hdri_id')) return v.replace(/^hdri_id="(.*)"$/, '$1').replace('place_', 'place ');
  if (k.endsWith('.tone')) return L.tone(v); if (k.endsWith('.style')) return hairWords(v);
  if (k.endsWith('_deg')) return v + '°'; if (k.endsWith('_mm')) return v + ' mm'; return v;
}
function liveHTML(x) {
  const r = S.byId.get(x.person) || {};
  return `<div class="live"><div class="lpics">${r.n_refs ? `<button data-zoom="ref.${x.person}.1" data-zlabel="Reference photo 1"><img src="${th('ref.' + x.person + '.1')}" alt=""><span>reference</span></button>` : ''}${r.check ? `<button data-zoom="${r.check}" data-zlabel="The script's head, check shot"><img src="${th(r.check)}" alt=""><span>script</span></button>` : ''}${x.pic ? `<button data-zoom="${x.pic}" data-zlabel="The model's head, check shot"><img src="${th(x.pic)}" alt=""><span>trained model</span></button>` : ''}</div>
    <div><h3><a class="lnk" href="${base()}/p/${x.person}">Person ${pnum(x.person)}</a>: ${x.submitted ? 'finished and submitted' : 'did not finish'} in ${int(x.model_turns)} turns (script: ${int(x.script_turns)}), ${x.errors ? plural(x.errors, 'cell') + ' failed' : 'no cell failed'}${x.seconds ? `, ${int(x.seconds)} s` : ''}</h3>
      <p class="hint">Face moves in the same direction as the script's: ${esc(String(x.same_sign || '?'))}. Skin colour difference to the reference in CIEDE2000 units (under about 2 is hard to see), the readings its own cells printed, in order: model ${(x.de_model || []).map(v => fmt(v, 1)).join(', ') || '?'}; script ${(x.de_script || []).map(v => fmt(v, 1)).join(', ') || '?'}.</p>
      <table class="kv pairs"><thead><tr><th></th><th>trained model</th><th>script</th></tr></thead>${x.pairs.map(([k, a, b]) => `<tr class="${a === b ? 'same' : ''}"><th>${esc(PAIR[k] || words(k))}</th><td>${esc(pairValue(k, a))}</td><td>${esc(pairValue(k, b))}</td></tr>`).join('')}</table></div></div>`;
}
function modelDetail(d) {
  let k = 0; return `<ol class="steps">${d.steps.map(s => { k++; if (s.role === 'user') return `<li class="step user"><span class="n"></span><div class="body"><div class="who">The instruction</div><blockquote>${esc(s.text)}</blockquote></div></li>`;
    const m = s.model, c = s.calls[0] || {}; if (!m) return `<li class="step context"><span class="n"></span><div class="body"><div class="who">${c.tool === 'submit' ? 'Submit' : 'Cell ' + (c.cell || '')}<span class="tr no">history, no answer asked</span></div><pre class="code">${hl(c.code || '')}</pre></div></li>`;
    return `<li class="step ${m.exact ? 'same' : 'differs'}"><span class="n"></span><div class="body"><div class="who">${c.tool === 'submit' ? 'Submit' : 'Cell ' + (c.cell || '')}<span class="tr ${m.exact ? 'yes' : 'bad'}">${m.exact ? 'exactly the script\'s' : 'different'}</span>${s.base ? `<span class="tr no">untrained model: ${s.base.exact ? 'exact' : 'different'}</span>` : ''}</div>${m.exact ? `<pre class="code">${c.tool === 'submit' ? '<i class="f">submit()</i>' : hl(c.code)}</pre>` : m.tool === c.tool ? diffHTML(c.code || '', m.code) + (m.text ? `<p class="said">It also said: “${esc(m.text)}”</p>` : '') : `<div class="diff"><div><h5>The script wrote</h5><pre>${c.tool === 'submit' ? 'submit()' : hl(c.code)}</pre></div><div><h5>The trained model wrote</h5><pre>${esc(m.raw)}</pre></div></div>`}</div></li>`; }).join('')}</ol>`;
}
async function openModelRec(id) {
  S.mopen = S.mopen === id ? null : id; S._md = null; renderModel();
  const row = document.querySelector(`.mrow[data-mrec="${id}"]`); if (row) row.scrollIntoView({ block: S.mopen ? 'start' : 'nearest' });
  if (!S.mopen) return;
  let d; try { d = await getJSON(`/api/s/${S.set}/trace/${id}`); } catch (e) { return; }
  if (S.mopen !== id) return; S._md = d; const n = $('mdetail'); if (n) n.innerHTML = modelDetail(d);
}

/* ------------------------------------------------------------------ events */
document.addEventListener('click', e => {
  const t = e.target.closest('[data-set],[data-f],[data-fclear],[data-fopen],[data-show],[data-size],[data-loupe],[data-flag],[data-pflag],[data-la],[data-lz],[data-seenreset],[data-task],[data-fault],[data-mixtoggle],[data-jump],[data-zoom],[data-pzoom],[data-tab],[data-vblock],[data-trmode],[data-mkind],[data-mexact],[data-mrec],[data-dropq],#clearall,#clearall2,#lclose,#fbx,#fbrm');
  if (!t) { if (e.target === $('loupe')) closeLoupe(); if (e.target === $('flagbox')) closeFlag(); return; }
  const d = t.dataset;
  if (t.id === 'fbx') return closeFlag(); if (t.id === 'fbrm') return sendFlag(false); if (t.id === 'lclose') return closeLoupe();
  if (d.flag) { e.preventDefault(); return openFlag(d.flag, null); }
  if (d.pflag) { e.preventDefault(); e.stopPropagation(); return openFlag(S.loupe ? S.loupe.id : S.P.id, d.pflag, d.plabel); }
  if (d.la != null) { S.loupe.a = +d.la; return drawLoupe(); }
  if (d.lz) { if (drag && drag.moved) return; S.loupe.zoom = (S.loupe.zoom + 1) % 3; return drawLoupe(); }
  if (d.seenreset) { S.seenIds[S.set] = []; saveSeen(); if (S.f.facets.flag) { const f = { q: S.f.q, sort: S.f.sort, facets: { ...S.f.facets } }; f.facets.flag = f.facets.flag.filter(v => v === 'flagged'); if (!f.facets.flag.length) delete f.facets.flag; return go(wallHash(f)); } return renderPeople(); }
  if (d.set) return go('#/' + d.set + ({ people: '', person: '', varies: '/varies', traces: '/traces', model: '' }[S.view] || ''));
  if (d.fclear) { const f = { q: S.f.q, sort: S.f.sort, facets: { ...S.f.facets } }; delete f.facets[d.fclear]; return go(wallHash(f)); }
  if (d.fopen) { S.open[d.fopen] = true; return renderStrip(); }
  if (d.f) return toggleFacet(d.f, d.v);
  if (d.dropq) return go(wallHash({ q: '', sort: S.f.sort, facets: S.f.facets }));
  if (t.id === 'clearall' || t.id === 'clearall2') return go(base() + '/people');
  if (d.show) { S.show = d.show; save(); return renderPeople(); }
  if (d.size) { S.size = d.size; save(); return renderPeople(); }
  if (d.loupe) return openLoupe(d.loupe);
  if (d.mixtoggle) { S.mixOpen = !mixIsOpen(); return renderPeople(); }
  if (d.jump) { const n = $(d.jump); if (n) n.scrollIntoView({ block: 'start' }); return; }
  if (d.fault) { const r = S.byId.get(d.fault), x = r && faultOf(r); if (!x) return openLoupe(d.fault);
    return openLoupe(d.fault, [{ key: x.wrong, label: 'Wrong on purpose: ' + x.what, short: 'wrong' }, { key: x.fixed, label: x.unfixed ? 'The end of the build: not put right' : 'After the cell that puts it right', short: x.unfixed ? 'end' : 'put right' }].concat(personPics(r)), 0, false); }
  if (d.task) { const [pid, k] = d.task.split('|'), t = ((S.byId.get(pid) || {}).shorts || [])[+k]; if (!t) return;
    const pics = [t.before ? { key: t.before, label: 'Before: “' + t.ask + '”', short: 'before' } : null, t.after && t.after !== t.before ? { key: t.after, label: 'After: “' + t.ask + '”', short: 'after' } : null].filter(Boolean);
    return pics.length ? openLoupe(pid, pics, 0, false) : go(base() + '/p/' + pid + '/short/' + k); }
  if (d.pzoom != null) return openLoupe(S.P.id, S._ppics, +d.pzoom, false);
  if (d.zoom) { const scope = t.closest('.filmrow, .lpics, .plp, .steps, #trbody, .ba, .probes') || document, all = [...scope.querySelectorAll('[data-zoom]')].filter(x => x.dataset.zoom), pics = all.map(x => ({ key: x.dataset.zoom, label: x.dataset.zlabel || '' })), pid = S.view === 'person' && S.P ? S.P.id : (S.tr.data && S.view === 'traces' ? S.tr.data.person : (S.rows[0] || {}).id);
    const pr = t.closest('.probe, .live'); const owner = pr ? ((pr.querySelector('a.lnk') || {}).getAttribute ? pr.querySelector('a.lnk').getAttribute('href').split('/p/')[1] : pid) : pid;
    return openLoupe(owner || pid, pics, Math.max(0, all.indexOf(t)), false); }
  if (d.tab) { S.tab = d.tab; S.sidx = +(d.sidx || 0); history.replaceState(null, '', base() + '/p/' + S.P.id + '/' + d.tab + (S.tab === 'short' && S.sidx ? '/' + S.sidx : '')); return renderPerson(); }
  if (d.vblock != null) return go(base() + '/varies' + (d.vblock ? '?block=' + d.vblock : ''));
  if (d.trmode) { S.tr.mode = d.trmode; return renderTraces(); }
  if (d.mexact != null) { S.mf.exact = d.mexact; return renderModel(); }
  if (d.mkind != null && !e.target.closest('a')) { S.mf.kind = S.mf.kind === d.mkind ? '' : d.mkind; renderModel(); const n = document.querySelector('.mrows'); if (n && d.mkind) n.scrollIntoView({ block: 'start' }); return; }
  if (d.mrec && !e.target.closest('a, .mdetail')) return openModelRec(d.mrec);
});
document.addEventListener('submit', e => { if (e.target.closest('#flagbox')) { e.preventDefault(); sendFlag(true); } });
document.addEventListener('change', e => {
  if (e.target.id === 'wsort') { S.wallY = 0; go(wallHash({ q: S.f.q, sort: e.target.value, facets: S.f.facets })); }
  if (e.target.id === 'trkind') { S.tr.kind = e.target.value; const xs = traceList(); if (xs.length) go(base() + '/traces/' + xs[0].id); else renderTraces(); }
  if (e.target.id === 'trblock') { S.tr.block = e.target.value; const xs = traceList(); if (xs.length) go(base() + '/traces/' + xs[0].id); else renderTraces(); }
});
let qt = 0;
document.addEventListener('input', e => {
  if (e.target.id === 'q') { clearTimeout(qt); qt = setTimeout(() => { history.replaceState(null, '', wallHash({ q: $('q').value.trim(), sort: S.f.sort, facets: S.f.facets })); S.f.q = $('q').value.trim(); renderPeople(); }, 120); }
  if (e.target.id === 'trq') { clearTimeout(qt); const v = e.target.value; qt = setTimeout(() => { S.tr.q = v; renderTraces(); const n = $('trq'); if (n) { n.focus(); n.setSelectionRange(v.length, v.length); } }, 200); }
});
document.addEventListener('toggle', e => { if (e.target.id === 'sysd') S.tr.sys = e.target.open; }, true);
document.addEventListener('keydown', e => {
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
  if (!$('flagbox').hidden) { if (e.key === 'Escape') closeFlag(); else if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendFlag(true); } return; }
  if (S.loupe) {
    if (e.key === 'Escape') closeLoupe(); else if (e.key === 'ArrowRight') loupeStep(1); else if (e.key === 'ArrowLeft') loupeStep(-1);
    else if (e.key === 'ArrowDown') { e.preventDefault(); loupePerson(1); } else if (e.key === 'ArrowUp') { e.preventDefault(); loupePerson(-1); }
    else if (e.key === 'c' || e.key === 'C') { const b = S.loupe.pics.findIndex(p => p.built); S.loupe.b = S.loupe.b == null && b >= 0 ? b : null; drawLoupe(); }
    else if (e.key === 'z' || e.key === 'Z') { S.loupe.zoom = (S.loupe.zoom + 1) % 3; drawLoupe(); }
    else if ((e.key === 'f' || e.key === 'F') && S.canFlag) { e.preventDefault(); const A = S.loupe.pics[S.loupe.a]; openFlag(S.loupe.id, A.key, A.label); }
    else if (e.key === 'd' || e.key === 'D') { e.preventDefault(); openFlag(S.loupe.id, null); } else if (e.key === 'Enter') go(base() + '/p/' + S.loupe.id);
    return;
  }
  if (typing) { if (e.key === 'Escape') document.activeElement.blur(); return; }
  if (e.key === '/' && S.view === 'people') { e.preventDefault(); $('q').focus(); }
  if (S.view === 'person' && S.P) { if (e.key === '[' && S.P.prev) go(base() + '/p/' + S.P.prev); if (e.key === ']' && S.P.next) go(base() + '/p/' + S.P.next); if (e.key === 'd' || e.key === 'D') openFlag(S.P.id, null); }
});
/* a picture at full size: drag it to move around */
let drag = null;
document.addEventListener('pointerdown', e => { const st = e.target.closest('.lstage.zoom'); drag = st && e.button === 0 ? { st, x: e.clientX, y: e.clientY, l: st.scrollLeft, t: st.scrollTop, moved: false } : null; });
document.addEventListener('pointermove', e => { if (!drag || !(e.buttons & 1)) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true; drag.st.scrollLeft = drag.l - dx; drag.st.scrollTop = drag.t - dy; });
document.addEventListener('dragstart', e => { if (e.target.closest && e.target.closest('.lstage')) e.preventDefault(); });
window.addEventListener('scroll', () => { if (S.view === 'people' && !S.loupe) S.wallY = window.scrollY; }, { passive: true });
window.addEventListener('hashchange', route);
/* a set that is still landing: look again now and then, and when the page gets the focus back */
async function refresh() {
  if (document.hidden || S.loupe || !$('flagbox').hidden) return;
  let r; try { r = await getJSON('/api/sets'); } catch (e) { return; }
  const was = S.sets.find(s => s.key === S.set), now = r.sets.find(s => s.key === S.set), keys = r.sets.map(s => s.key).join();
  const changed = keys !== S.sets.map(s => s.key).join() || (was && now && (was.people !== now.people || was.examples !== now.examples || was.stamp !== now.stamp));
  S.sets = r.sets; S.old = r.old; renderSwitch();
  if (changed && now && S.view !== 'person') { await loadSet(S.set, true); route(); }
}
setInterval(refresh, 20000); window.addEventListener('focus', refresh);
boot();
})();
