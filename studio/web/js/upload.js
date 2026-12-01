// Upload -> build -> reveal. A drop anywhere starts a build. Progress is a 4-step list driven by the
// real job status of the likeness-v1 fitter: extract -> shape fit -> paint skin from the photo -> hair/colour rules.
import { S, fetchHeadPositions, setBaseFromHead, dressHead, playReveal } from './stage.js';
import { $, $$, fmtTime } from './util.js';

const STEPS = ['detect', 'fit', 'paint', 'hair'];
// job.step -> [our step, fill within that step] (general_fitter.py: extract, stage1 = fit, stage2 = texture, stage3 = rules)
const MAP = {
  queued: ['detect', 0.2], extract: ['detect', 0.6],
  load_dna: ['fit', 0.1], stage0: ['fit', 0.3], stage1: ['fit', 0.6], stage2: ['paint', 0.5], stage3: ['hair', 0.5],
};

const B = { jobId: null, poll: 0, timer: 0, t0: 0, frontB64: '', sideB64: '', active: null, stepT0: {}, stepT1: {}, failures: 0, running: false };
let hooks = { onOpenPanel: () => {}, onHeadReady: () => {}, onBuildStart: () => {}, onBuildEnd: () => {}, onReject: () => {} };

export function initUpload(h) {
  hooks = { ...hooks, ...h };
  for (const id of ['file-front', 'file-hero']) {
    $(`#${id}`).addEventListener('change', (e) => {
      const f = e.target.files && e.target.files[0];
      e.target.value = '';
      if (f) handleFile(f);
    });
  }
  $('#file-side').addEventListener('change', async (e) => {
    const f = e.target.files && e.target.files[0];
    e.target.value = '';
    if (!f || !B.frontB64) return;
    if (!f.type.startsWith('image/')) { showError('That file is not an image. Try a JPG or PNG.'); return; }
    B.sideB64 = await readImage(f);
    startBuild({ withSide: true });
  });
  $('#btn-retry-photo').addEventListener('click', () => $('#file-front').click());

  // window-wide drop target
  let depth = 0;
  const dz = $('#dropzone');
  const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');
  window.addEventListener('dragenter', (e) => { if (!hasFiles(e)) return; e.preventDefault(); depth++; dz.hidden = false; });
  window.addEventListener('dragover', (e) => { if (!hasFiles(e)) return; e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; });
  window.addEventListener('dragleave', (e) => { if (!hasFiles(e)) return; depth = Math.max(0, depth - 1); if (!depth) dz.hidden = true; });
  window.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0; dz.hidden = true;
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) handleFile(f, { x: e.clientX, y: e.clientY });
  });
}

export const isBuilding = () => B.running;

function readImage(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onerror = () => reject(new Error('could not read the file'));
    r.onload = () => {
      const url = r.result;
      // Downscale very large photos so the upload stays well under the server's 30 MB limit.
      const img = new Image();
      img.onload = () => {
        const long = Math.max(img.naturalWidth, img.naturalHeight);
        if (long <= 2600) { resolve(url); return; }
        const k = 2600 / long;
        const c = document.createElement('canvas');
        c.width = Math.round(img.naturalWidth * k); c.height = Math.round(img.naturalHeight * k);
        c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
        resolve(c.toDataURL('image/jpeg', 0.92));
      };
      img.onerror = () => reject(new Error('the image could not be decoded'));
      img.src = url;
    };
    r.readAsDataURL(file);
  });
}

export async function handleFile(file, from = null) {
  // check the file before anything opens: a wrong file gets a short message, not a stopped build
  if (!file.type || !file.type.startsWith('image/')) {
    hooks.onReject(`“${file.name}” is not an image. Drop a JPG or PNG portrait.`);
    return;
  }
  if (B.running) { hooks.onReject('A head is still building. Wait for it to finish, then drop the next portrait.'); return; }
  let url;
  try { url = await readImage(file); } catch (e) { hooks.onReject(`That photo could not be read (${e.message}). Try a JPG or PNG.`); return; }
  hooks.onOpenPanel();
  $('#build').hidden = false;
  $('#upload-zone').hidden = true;
  B.frontB64 = url; B.sideB64 = '';
  const img = $('#build-thumb');
  img.src = url;
  flyThumb(from);
  startBuild({ withSide: false });
}

function flyThumb(from) {
  const card = $('#thumb-card');
  card.classList.remove('arrive');
  void card.offsetWidth;
  const r = card.getBoundingClientRect();
  const fx = from ? from.x - (r.left + r.width / 2) : window.innerWidth / 2 - (r.left + r.width / 2);
  const fy = from ? from.y - (r.top + r.height / 2) : window.innerHeight / 2 - (r.top + r.height / 2);
  card.style.setProperty('--fx', `${fx}px`);
  card.style.setProperty('--fy', `${fy}px`);
  card.style.setProperty('--fs', '1.6');
  card.classList.add('arrive');
}

function resetSteps() {
  B.active = null; B.stepT0 = {}; B.stepT1 = {};
  $$('#build-steps li').forEach((li) => {
    li.dataset.state = 'pending';
    li.querySelector('.step-line i').style.transform = 'scaleX(0)';
    li.querySelector('.step-msg').textContent = '';
    li.querySelector('.step-time').textContent = '';
  });
  $('#build-error').hidden = true;
  $('#side-offer').hidden = true;
}

function setStep(key, fill, msg) {
  const idx = STEPS.indexOf(key);
  const now = performance.now() / 1000;
  STEPS.forEach((k, i) => {
    const li = $(`#build-steps li[data-step="${k}"]`);
    if (i < idx) {
      if (li.dataset.state !== 'done') {
        li.dataset.state = 'done';
        li.querySelector('.step-line i').style.transform = 'scaleX(1)';
        if (B.stepT0[k] === undefined) B.stepT0[k] = now;
        B.stepT1[k] = now;
        li.querySelector('.step-time').textContent = fmtTime(B.stepT1[k] - B.stepT0[k]);
      }
    } else if (i === idx) {
      if (B.stepT0[k] === undefined) B.stepT0[k] = now;
      li.dataset.state = 'active';
      li.querySelector('.step-line i').style.transform = `scaleX(${Math.max(0.03, Math.min(1, fill)).toFixed(3)})`;
      if (msg) li.querySelector('.step-msg').textContent = msg;
    }
  });
  B.active = key;
}

function finishSteps() {
  const now = performance.now() / 1000;
  for (const k of STEPS) {
    const li = $(`#build-steps li[data-step="${k}"]`);
    li.dataset.state = 'done';
    li.querySelector('.step-line i').style.transform = 'scaleX(1)';
    if (B.stepT0[k] === undefined) B.stepT0[k] = now;
    if (B.stepT1[k] === undefined) B.stepT1[k] = now;
    li.querySelector('.step-time').textContent = fmtTime(B.stepT1[k] - B.stepT0[k]);
  }
  B.active = null;
}

function tick() {
  const now = performance.now() / 1000;
  $('#build-elapsed').textContent = fmtTime(now - B.t0);
  if (B.active) {
    const li = $(`#build-steps li[data-step="${B.active}"]`);
    li.querySelector('.step-time').textContent = fmtTime(now - (B.stepT0[B.active] ?? now));
  }
  const pct = progressFraction();
  hooks.onProgress?.(pct);
}

function progressFraction() {
  if (!B.active) return B.running ? 0 : 1;
  const i = STEPS.indexOf(B.active);
  const li = $(`#build-steps li[data-step="${B.active}"]`);
  const m = /scaleX\(([\d.]+)\)/.exec(li.querySelector('.step-line i').style.transform);
  const f = m ? Number(m[1]) : 0;
  const weights = [0.15, 0.45, 0.25, 0.15];
  let acc = 0;
  for (let k = 0; k < i; k++) acc += weights[k];
  return acc + weights[i] * f;
}

function showError(msg) {
  B.running = false;
  clearInterval(B.poll); clearInterval(B.timer);
  if (B.active) $(`#build-steps li[data-step="${B.active}"]`).dataset.state = 'error';
  $('#build-eyebrow').textContent = 'Stopped';
  $('#build-error-msg').textContent = msg;
  $('#build-error').hidden = false;
  S.field?.setConverge(false);
  hooks.onBuildEnd(false);
}

async function startBuild({ withSide }) {
  resetSteps();
  clearInterval(B.poll); clearInterval(B.timer);
  B.running = true;
  B.failures = 0;
  B.t0 = performance.now() / 1000;
  $('#build-eyebrow').textContent = 'Building';
  $('#build-title').textContent = withSide ? 'Your head, with side view' : 'Your head';
  setStep('detect', 0.05, 'Sending the photo to the GPU');
  B.timer = setInterval(tick, 500);
  tick();
  S.field?.setConverge(true);
  hooks.onBuildStart();
  try {
    const res = await fetch('/api/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ front_b64: B.frontB64, tq_b64: withSide ? B.sideB64 : '' }),
    });
    let j = {};
    try { j = await res.json(); } catch (_) { j = {}; }
    if (!res.ok || !j.job_id) throw new Error(j.error || `server answered ${res.status}`);
    B.jobId = j.job_id;
    B.poll = setInterval(pollJob, 1200);
    pollJob();
  } catch (e) {
    showError(`The build could not start: ${e.message}.`);
  }
}

async function pollJob() {
  const jid = B.jobId;
  if (!jid || !B.running) return;
  let st;
  try {
    const r = await fetch(`/api/job/${jid}`);
    st = await r.json();
    if (!r.ok) throw new Error(st.error || `HTTP ${r.status}`);
    B.failures = 0;
  } catch (e) {
    B.failures++;
    if (B.failures >= 4 && B.active) {
      $(`#build-steps li[data-step="${B.active}"] .step-msg`).textContent = 'Waiting for the local server…';
    }
    return;
  }
  if (jid !== B.jobId || !B.running) return;
  if (st.step === 'error') { showError(`${st.message || 'The fit failed.'}`); return; }
  if (st.step === 'done') {
    clearInterval(B.poll);
    await finishBuild(jid, st);
    return;
  }
  const m = MAP[st.step] || ['detect', 0.1];
  setStep(m[0], m[1], st.message);
}

async function finishBuild(jid, st) {
  try {
    setStep('hair', 0.6, 'Loading the head, painted skin and hair');
    await fetchHeadPositions(jid);
    S.customHeadId = jid;
    setBaseFromHead(jid);
    S.hairStyle = 'auto';
    await dressHead(jid);   // photo albedo, iris from the photo, the hair style the rules picked
    const tone = st.auto_tone || S.skinTone;
    finishSteps();
    B.running = false;
    clearInterval(B.timer);
    $('#build-eyebrow').textContent = 'Ready';
    $('#build-elapsed').textContent = `${fmtTime(performance.now() / 1000 - B.t0)} total`;
    S.field.setConverge(false);
    $('#side-offer').hidden = !!B.sideB64;
    hooks.onHeadReady({ jid, tone, thumb: B.frontB64 });
    await playReveal();
    hooks.onBuildEnd(true);
  } catch (e) {
    showError(`The head was built but could not be loaded: ${e.message}.`);
  }
}
