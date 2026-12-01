// Likeness Lab: one hero stage with an eye-aligned photo -> render wipe on a dark background, plus a
// contact sheet drawn in the same canvas. Every image is a precomputed RGBA cutout with feathered crop
// edges (web/assets/lab, not shipped: the likeness-v1 renders and the two photos), so no grey or white
// backdrop ever shows. Holding Space flicks photo / render.
import { $, radioGroup, tween, ease, motion } from './util.js';
import { DEMO_ID, fetchHeadPositions, fetchLikeness } from './stage.js';

const L = {
  view: 'front', kind: 'textured', landmarks: false, sheet: false, wipe: 50, mode: 'wipe',
  align: null, cache: {}, swept: false, active: false, drawPending: false, moved: null,
};
const EYE_Y = 0.41;      // eyes sit 41% from the top of the stage
const FACE_LEN = 0.42;   // eye-midpoint to chin, as a share of stage height (face fills the stage)
let hooks = { openStudio: () => {} };

// cutouts in web/assets/lab; the three-quarter photo was not used for the shape or the skin (the '3q' renders
// are posed with the camera and expression fitted to it)
const SRC = {
  photo: { front: 'photo_front', '3q': 'photo_q34' },
  textured: { front: 'render_front', '3q': 'render_q34' },
  clay: { front: 'clay_front', '3q': 'clay_q34' },
};

// Face-recognition likeness: ArcFace cosine (insightface buffalo_l, BGR input), measured offline on the
// public-domain demo set (the 2012 portrait, and a second 2012 photo of him as the unseen photo). Every row is
// against the unseen photo. Not a held-out test: Obama was the development example for this script.
// Scores are cut to three decimals, never rounded up. The clay score is below 0; its bar is drawn at 0.
const ARCFACE = [
  { label: 'Two real photos of him', v: 0.701, ref: true },
  { label: 'This head · posed like the unseen photo', v: 0.340, hero: true },
  { label: 'This head · front view, no expression', v: 0.388 },
  { label: 'Same head as grey clay, posed · shape only', v: 0.0, text: '&lt; 0' },
];

export function initLab(h) {
  hooks = { ...hooks, ...h };
  // any view or skin change returns to the wipe (a held-and-released Space must not leave the stage stuck)
  radioGroup($('#lab-view'), (v) => { L.view = v; setMode('wipe'); });
  radioGroup($('#lab-fit'), (v) => { L.kind = v; setMode('wipe'); });
  $('#lab-landmarks').addEventListener('click', (e) => {
    L.landmarks = !L.landmarks; e.currentTarget.setAttribute('aria-pressed', String(L.landmarks));
    setMode('wipe');
  });
  $('#lab-sheet').addEventListener('click', (e) => {
    L.sheet = !L.sheet; e.currentTarget.setAttribute('aria-pressed', String(L.sheet));
    $('#lab-stage').classList.toggle('sheet-mode', L.sheet);
    $('#lab-stage').setAttribute('aria-label', L.sheet ? 'Contact sheet: photo, textured render and clay render, front and three-quarter' : 'Photo to render comparison');
    draw();
  });
  $('#lab-open-studio').addEventListener('click', () => hooks.openStudio());
  renderScale();

  const stage = $('#lab-stage');
  let dragging = false;
  const setFromX = (clientX) => {
    const r = stage.getBoundingClientRect();
    setWipe(((clientX - r.left) / r.width) * 100);
  };
  stage.addEventListener('pointerdown', (e) => {
    if (L.sheet) return;
    dragging = true; stage.setPointerCapture(e.pointerId); L.mode = 'wipe'; setFromX(e.clientX);
  });
  stage.addEventListener('pointermove', (e) => { if (dragging) setFromX(e.clientX); });
  stage.addEventListener('pointerup', () => { dragging = false; });
  stage.addEventListener('pointercancel', () => { dragging = false; });
  stage.addEventListener('keydown', (e) => {
    if (L.sheet) return;
    const step = e.shiftKey ? 10 : 2;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') { e.preventDefault(); L.mode = 'wipe'; setWipe(L.wipe - step); }
    if (e.key === 'ArrowRight' || e.key === 'ArrowUp') { e.preventDefault(); L.mode = 'wipe'; setWipe(L.wipe + step); }
    if (e.key === 'Home') { e.preventDefault(); L.mode = 'wipe'; setWipe(0); }
    if (e.key === 'End') { e.preventDefault(); L.mode = 'wipe'; setWipe(100); }
  });
  // Hold Space: full photo while held, full render on release. Any drag/arrow returns to the wipe.
  window.addEventListener('keydown', (e) => {
    if (!L.active || L.sheet || e.code !== 'Space' || e.repeat) return;
    const a = document.activeElement;
    if (a && a !== stage && a !== document.body && a.matches('button, input, select, textarea, summary, a, [role="radio"]')) return;
    e.preventDefault();
    setMode('photo');
  });
  window.addEventListener('keyup', (e) => {
    if (!L.active || L.sheet || e.code !== 'Space' || L.mode !== 'photo') return;
    e.preventDefault();
    setMode('render');
  });
  new ResizeObserver(() => { placeWipe(); draw(); }).observe(stage);
}

function setMode(m) {
  L.mode = m;
  const pts = L.view === 'front'
    ? 'Points the fit was matched to · white photo, blue render'
    : 'Face outline points · this photo set the pose only';
  $('#lab-mode').textContent = m === 'photo' ? 'Photo · release Space for the render'
    : m === 'render' ? 'Render · drag to compare again'
    : L.landmarks ? pts : '';
  $('#lab-mode').hidden = !$('#lab-mode').textContent;
  $('#lab-wipe').style.opacity = m === 'wipe' ? '1' : '0';
  $('#lab-tag-left').textContent = L.view === 'front' ? 'Photo · used for the fit' : 'Photo · not used for the shape';
  draw();
}

function setWipe(v) {
  L.wipe = Math.max(0, Math.min(100, v));
  if (L.mode !== 'wipe') setMode('wipe');
  const st = $('#lab-stage');
  st.setAttribute('aria-valuenow', String(Math.round(L.wipe)));
  st.setAttribute('aria-valuetext', `${Math.round(L.wipe)}% photo`);
  placeWipe();
  draw();
}

function placeWipe() {
  const st = $('#lab-stage');
  $('#lab-wipe').style.transform = `translateX(${(L.wipe / 100) * st.clientWidth}px)`;
  st.style.setProperty('--eye', `${EYE_Y * 100}%`);
}

export async function activateLab() {
  L.active = true;
  if (!L.align) {
    try { L.align = await (await fetch('/static/assets/lab/likeness_align.json')).json(); } catch (_) { L.align = {}; }
  }
  if (!L.moved) loadMoved();
  setMode(L.mode);
  await Promise.all([img(SRC.photo[L.view]), img(SRC[L.kind][L.view])]);
  placeWipe();
  draw();
  if (!L.swept) {
    L.swept = true;
    if (motion.reduced) { setWipe(50); return; }
    setWipe(10);
    await tween(700, (k) => setWipe(10 + 80 * k), ease.inOut);
    await tween(700, (k) => setWipe(90 - 40 * k), ease.inOut);
  }
}

export function deactivateLab() { L.active = false; }

function img(name) {
  if (!L.cache[name]) {
    L.cache[name] = new Promise((resolve) => {
      const im = new Image();
      im.onload = () => (im.decode ? im.decode().catch(() => {}) : Promise.resolve()).then(() => resolve(im));
      im.onerror = () => { delete L.cache[name]; resolve(null); };   // a failed load is retried next draw
      im.src = `/static/assets/lab/${name}.webp`;
    });
  }
  return L.cache[name];
}

// place an image so its eye midpoint sits at (cx, cy) and eye-to-chin spans faceLen pixels
function alignedRect(name, im, cx, cy, faceLen) {
  const a = (L.align || {})[name];
  const cw = im.naturalWidth, ch = im.naturalHeight;
  const eye = a ? [(a.eyeA[0] + a.eyeB[0]) / 2, (a.eyeA[1] + a.eyeB[1]) / 2] : [0.5, 0.36];
  const chin = a ? a.chin : [0.5, 0.63];
  const len = Math.hypot((chin[0] - eye[0]) * cw, (chin[1] - eye[1]) * ch);
  const s = faceLen / Math.max(len, 1);
  return { x: cx - eye[0] * cw * s, y: cy - eye[1] * ch * s, w: cw * s, h: ch * s };
}

// one draw at a time; a request that arrives mid-draw (e.g. while images load) runs right after it
async function draw() {
  if (!L.active) return;
  if (L.drawPending) { L.drawAgain = true; return; }
  L.drawPending = true;
  try {
    await new Promise((r) => requestAnimationFrame(r));
    await drawNow();
  } finally {
    L.drawPending = false;
  }
  if (L.drawAgain) { L.drawAgain = false; draw(); }
}

async function drawNow() {
  const canvas = $('#lab-canvas');
  const SWc = canvas.clientWidth, SHc = canvas.clientHeight;
  if (!SWc || !SHc) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(SWc * dpr) || canvas.height !== Math.round(SHc * dpr)) {
    canvas.width = Math.round(SWc * dpr); canvas.height = Math.round(SHc * dpr);
  }
  const SW = canvas.width, SH = canvas.height;
  const ctx = canvas.getContext('2d');
  if (L.sheet) { await drawSheet(ctx, SW, SH, dpr); return; }

  // load first, then clear: the old frame stays up while a new image decodes
  const pName = SRC.photo[L.view], rName = SRC[L.kind][L.view];
  const [photo, render] = await Promise.all([img(pName), img(rName)]);
  ctx.fillStyle = '#05070C';
  ctx.fillRect(0, 0, SW, SH);
  // narrow (phone) stages: the width limits the face so the three-quarter head is not cropped
  const cx = SW / 2, cy = EYE_Y * SH, fl = Math.min(FACE_LEN * SH, 0.5 * SW);
  const drawOne = (name, im) => { if (im) { const r = alignedRect(name, im, cx, cy, fl); ctx.drawImage(im, r.x, r.y, r.w, r.h); } };
  if (L.mode === 'photo') drawOne(pName, photo);
  else if (L.mode === 'render') drawOne(rName, render);
  else {
    const x = (L.wipe / 100) * SW;
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, x, SH); ctx.clip(); drawOne(pName, photo); ctx.restore();
    ctx.save(); ctx.beginPath(); ctx.rect(x, 0, SW - x, SH); ctx.clip(); drawOne(rName, render); ctx.restore();
  }
  if (L.landmarks) {
    // both point sets in the same eye-aligned frame: photo in ink, render in accent; the gap is the error
    if (photo) drawContours(ctx, pName, alignedRect(pName, photo, cx, cy, fl), 'rgba(238,243,250,.8)', dpr);
    if (render) drawContours(ctx, rName, alignedRect(rName, render, cx, cy, fl), '#6CC4FF', dpr);
  }
}

// 2 x 3 grid: front / unseen three-quarter by photo / textured / clay, each eye-aligned on the dark stage
async function drawSheet(ctx, SW, SH, dpr) {
  const cols = ['photo', 'textured', 'clay'];
  const colTxt = ['Photo', 'Render', 'Clay'];
  const rows = ['front', '3q'];
  const padTop = 28 * dpr, gap = 8 * dpr;
  const tw = (SW - gap * 4) / 3, th = (SH - padTop - gap * 3) / 2;
  const rowTxt = tw / dpr < 220 ? ['Front', '¾ unseen'] : ['Front · used for the fit', '¾ · not used for the shape'];
  const ims = await Promise.all(rows.flatMap((r) => cols.map((c) => img(SRC[c][r]))));
  ctx.fillStyle = '#05070C';
  ctx.fillRect(0, 0, SW, SH);
  ctx.font = `500 ${11 * dpr}px "Geist Mono", ui-monospace, monospace`;
  ctx.textBaseline = 'middle';
  rows.forEach((r, ri) => cols.forEach((c, ci) => {
    const im = ims[ri * 3 + ci];
    const x0 = gap + ci * (tw + gap), y0 = padTop + gap + ri * (th + gap);
    ctx.save();
    ctx.beginPath(); ctx.rect(x0, y0, tw, th); ctx.clip();
    ctx.fillStyle = '#0B1018'; ctx.fillRect(x0, y0, tw, th);
    if (im) {
      const fl = Math.min(th * 0.34, tw * 0.42);
      const rc = alignedRect(SRC[c][r], im, x0 + tw / 2, y0 + th * 0.4, fl);
      ctx.drawImage(im, rc.x, rc.y, rc.w, rc.h);
    }
    // fade each tile's lower edge into the stage, as on the wipe (hides crop edges below the shoulders)
    const g = ctx.createLinearGradient(0, y0 + th * 0.68, 0, y0 + th);
    g.addColorStop(0, 'rgba(11,16,24,0)');
    g.addColorStop(1, 'rgba(11,16,24,1)');
    ctx.fillStyle = g;
    ctx.fillRect(x0, y0 + th * 0.68, tw, th * 0.32);
    ctx.restore();
    if (ci === 0) {
      ctx.fillStyle = 'rgba(5,7,12,.72)';
      const t = rowTxt[ri].toUpperCase();
      const w = ctx.measureText(t).width + 16 * dpr;
      ctx.fillRect(x0 + 8 * dpr, y0 + th - 30 * dpr, w, 22 * dpr);
      ctx.fillStyle = '#A9B6C8';
      ctx.fillText(t, x0 + 16 * dpr, y0 + th - 19 * dpr);
    }
  }));
  ctx.fillStyle = '#7C8BA1';
  cols.forEach((c, ci) => ctx.fillText(colTxt[ci].toUpperCase(), gap + ci * (tw + gap) + 8 * dpr, padTop / 2 + 4 * dpr));
}

function drawContours(ctx, name, r, color, dpr) {
  const a = (L.align || {})[name];
  const pairs = (L.align || {})._contours;
  if (!a || !a.lm || !pairs) return;
  const X = (k) => r.x + a.lm[2 * k] * r.w, Y = (k) => r.y + a.lm[2 * k + 1] * r.h;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.25 * dpr;
  ctx.beginPath();
  for (const [i, j] of pairs) { ctx.moveTo(X(i), Y(i)); ctx.lineTo(X(j), Y(j)); }
  ctx.stroke();
  ctx.restore();
}

function renderScale() {
  $('#lab-scale').innerHTML = ARCFACE.map((r) => `
    <li class="${r.hero ? 'hero' : ''}${r.ref ? ' ref' : ''}">
      <span class="sc-lbl">${r.label}</span>
      <span class="sc-bar"><i style="transform:scaleX(${r.v.toFixed(3)})"></i></span>
      <span class="ro-s">${r.text || r.v.toFixed(3)}</span>
    </li>`).join('');
}

// Mean distance of the head surface from the average MetaHuman head, computed here from the served meshes.
async function loadMoved() {
  L.moved = {};
  fetchLikeness(DEMO_ID).then((lk) => {
    if (!lk) return;
    $('#lab-r3').textContent = `${Number(lk.median_px_err).toFixed(2)} px`;
    $('#lab-r3-why').textContent = `Median gap between the front photo's 2D face points and the render's (${lk.median_pct_iod}% of the eye distance). Matches 2D points only; not a likeness score.`;
    if (lk.seconds) $('#lab-now-line').textContent = `Each portrait is fitted in about ${Math.round(lk.seconds / 30) / 2} minutes on this laptop.`.replace('3.5 minutes', '3½ minutes');
  }).catch(() => {});
  try {
    const ids = [DEMO_ID, 'obama_new', 'obama_old', 'mean'];
    const H = await Promise.all(ids.map((id) => fetchHeadPositions(id)));
    const M = H[3].head;
    // the served meshes are in centimetres (head about 37 cm tall); report millimetres
    const mm = (A) => {
      let s = 0; const n = Math.min(A.length, M.length) / 3;
      for (let i = 0; i < n * 3; i += 3) s += Math.hypot(A[i] - M[i], A[i + 1] - M[i + 1], A[i + 2] - M[i + 2]);
      return (s / n) * 10;
    };
    let ymin = Infinity, ymax = -Infinity;
    for (let i = 1; i < M.length; i += 3) { ymin = Math.min(ymin, M[i]); ymax = Math.max(ymax, M[i]); }
    const unit = ymax - ymin > 5 ? 1 : 100;   // metres would give a 0.37 span
    const [lk, dna, ra] = [mm(H[0].head) * unit, mm(H[1].head) * unit, mm(H[2].head) * unit];
    L.moved = { lk, dna, ra };
    $('#lab-r2').textContent = `${lk.toFixed(1)} mm`;
    $('#lab-r2-why').textContent = `Mean distance of the head surface from the average MetaHuman head. Earlier DNA-slider fit ${dna.toFixed(1)} mm, Round A ${ra.toFixed(1)} mm. Moving further is not the same as looking more like him.`;
  } catch (_) {
    $('#lab-r2-why').textContent = 'The head meshes could not be loaded from the local server.';
  }
}
