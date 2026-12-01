// "Mirror me": local MediaPipe face tracking drives the 51 blendshapes and head pose.
// Flow: explainer sheet (first use) -> PiP with "Starting camera" -> 1 s neutral calibration ring
// (baseline subtracted) -> handshake (blink + nod) -> "Tracking · N fps"; "Face lost" after 500 ms.
// All errors are shown inline in the PiP. Nothing leaves the browser.
import * as THREE from 'three';
import { S, playHandshake } from './stage.js';
import { $ } from './util.js';

// MediaPipe's WASM runtime prints routine "INFO: ..." lines through console.error; keep real errors only.
{
  const err = console.error.bind(console);
  console.error = (...a) => {
    const first = typeof a[0] === 'string' ? a[0] : '';
    if (/^(INFO|I\d{4}|W\d{4}).*(XNNPACK|TensorFlow Lite|delegate|gl_context|landmark)/i.test(first) || /^INFO:/.test(first)) return;
    err(...a);
  };
  // its glog warnings ("W1129 ... face_landmarker_graph.cc ...") arrive through console.warn
  const warn = console.warn.bind(console);
  console.warn = (...a) => {
    const first = typeof a[0] === 'string' ? a[0] : '';
    if (/^W\d{4} [\d:.]+ +\d+ [\w.]+\.cc:\d+\]/.test(first)) return;
    warn(...a);
  };
}

const MP_VER = '0.10.17';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const CALIB_S = 1.0;
const LOST_MS = 500;
const RING = 213.6;

export const W = {
  active: false, starting: false, landmarker: null, stream: null, raf: 0, lastVideoTime: -1,
  lastFaceAt: 0, detDt: 33, calib: null, baseline: null, prevScores: null, energy: 0, detTimes: [],
  jawOpen: false, mirror: true, state: 'off',
};
let hooks = { onChannels: () => {}, onStateChange: () => {} };

const sheetSeenKey = 'chargen.camera.explained';

export function initWebcam(h) {
  hooks = { ...hooks, ...h };
  $('#cam-allow').addEventListener('click', () => {
    try { localStorage.setItem(sheetSeenKey, '1'); } catch (_) { /* storage blocked: ask again next time */ }
    $('#cam-sheet').close();
    start();
  });
  $('#cam-cancel').addEventListener('click', () => { $('#cam-sheet').close(); $('#btn-mirror').focus(); });
  $('#pip-retry').addEventListener('click', () => start());
  $('#pip-close').addEventListener('click', () => stop());

  const menuBtn = $('#pip-menu-btn'), menu = $('#pip-menu');
  const items = () => Array.from(menu.querySelectorAll('button'));
  const closeMenu = (focusBtn = false) => {
    menu.hidden = true; menuBtn.setAttribute('aria-expanded', 'false');
    if (focusBtn) menuBtn.focus();
  };
  menuBtn.addEventListener('click', () => {
    const open = menu.hidden;
    menu.hidden = !open;
    menuBtn.setAttribute('aria-expanded', String(open));
    if (open) items()[0].focus();
  });
  menu.addEventListener('keydown', (e) => {
    const list = items();
    const i = list.indexOf(document.activeElement);
    if (e.key === 'ArrowDown') { e.preventDefault(); list[(i + 1) % list.length].focus(); }
    if (e.key === 'ArrowUp') { e.preventDefault(); list[(i - 1 + list.length) % list.length].focus(); }
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeMenu(true); }
    if (e.key === 'Tab') closeMenu();
  });
  document.addEventListener('pointerdown', (e) => {
    if (!menu.hidden && !menu.contains(e.target) && e.target !== menuBtn && !menuBtn.contains(e.target)) closeMenu();
  });
  $('#opt-pose').addEventListener('click', (e) => {
    S.followPose = !S.followPose;
    e.currentTarget.setAttribute('aria-checked', String(S.followPose));
  });
  $('#opt-mirror').addEventListener('click', (e) => {
    W.mirror = !W.mirror;
    e.currentTarget.setAttribute('aria-checked', String(W.mirror));
    $('#pip-video').classList.toggle('mirrored', W.mirror);
  });
  $('#opt-channels').addEventListener('click', () => { closeMenu(); hooks.onChannels(); });
  $('#pip-all').addEventListener('click', () => hooks.onChannels());
  $('#opt-stop').addEventListener('click', () => { closeMenu(); stop(); $('#btn-mirror').focus(); });
}

export function requestMirror() {
  if (W.active || W.starting) { stop(); return; }
  let seen = false;
  try { seen = localStorage.getItem(sheetSeenKey) === '1'; } catch (_) { seen = false; }
  if (!seen) { $('#cam-sheet').showModal(); $('#cam-allow').focus(); return; }
  start();
}

function setChip(state, text) {
  W.state = state;
  const chip = $('#pip-chip');
  if (chip.dataset.state === state && $('#pip-chip-text').textContent === text) return;
  chip.dataset.state = state;
  // re-insert the text node so the 200 ms crossfade replays on state changes
  const span = $('#pip-chip-text');
  if (span.textContent !== text) {
    const n = span.cloneNode(false);
    n.textContent = text;
    span.replaceWith(n);
  }
}

function showError(msg) {
  $('#pip-error-msg').textContent = msg;
  $('#pip-error').hidden = false;
  $('#calib-ring').hidden = true;
  $('#calib-label').hidden = true;
  setChip('error', 'Camera off');
  hooks.onStateChange(false);   // nothing drives the face now: presets work again
}

function setMirrorButton(on) {
  const b = $('#btn-mirror');
  b.setAttribute('aria-pressed', String(on));
  $('#mirror-label').textContent = on ? 'Stop mirroring' : 'Mirror me';
}

async function getLandmarker() {
  if (W.landmarker) return W.landmarker;
  const mod = await import(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}/vision_bundle.mjs`);
  const { FaceLandmarker, FilesetResolver } = mod;
  const fileset = await FilesetResolver.forVisionTasks(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}/wasm`);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode: 'VIDEO', numFaces: 1,
    outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
  });
  try {
    W.landmarker = await FaceLandmarker.createFromOptions(fileset, opts('GPU'));
  } catch (_) {
    W.landmarker = await FaceLandmarker.createFromOptions(fileset, opts('CPU'));
  }
  return W.landmarker;
}

function explain(err) {
  const n = err && err.name;
  if (n === 'NotAllowedError' || n === 'SecurityError') return 'Camera access was blocked. Allow it in the browser’s site settings, then try again.';
  if (n === 'NotFoundError' || n === 'OverconstrainedError' || n === 'DevicesNotFoundError') return 'No camera was found on this computer.';
  if (n === 'NotReadableError' || n === 'TrackStartError') return 'The camera is busy in another app. Close it there, then try again.';
  return `Face tracking could not start (${(err && err.message) || 'unknown error'}).`;
}

export async function start() {
  if (W.starting) return;
  W.starting = true;
  const pip = $('#pip');
  pip.hidden = false;
  $('#pip-error').hidden = true;
  setChip('starting', 'Starting camera');
  setMirrorButton(true);
  hooks.onStateChange(true);
  const video = $('#cam-video');
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const e = new Error('this browser has no camera access here'); e.name = 'NotFoundError'; throw e;
    }
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 400, facingMode: 'user' }, audio: false });
    W.stream = stream;
    video.srcObject = stream;
    await video.play();
    setChip('starting', 'Loading face tracker');
    const lm = await getLandmarker();
    if (!W.stream) return; // stopped meanwhile
    W.active = true;
    W.calib = null; W.baseline = null; W.prevScores = null; W.energy = 0; W.detDt = 33; W.lastFaceAt = performance.now();
    S.tracking = true;
    S.targetWeights.fill(0);
    setChip('calibrating', 'Calibrating');
    $('#calib-label').textContent = 'Hold a neutral face';
    $('#calib-ring').hidden = false;
    $('#calib-label').hidden = false;
    $('#calib-fill').setAttribute('stroke-dashoffset', String(RING));
    loop(lm);
  } catch (err) {
    console.info('webcam:', err && err.name, err && err.message);
    stopStream();
    S.tracking = false;
    setMirrorButton(false);
    showError(explain(err));
  } finally {
    W.starting = false;
  }
}

function stopStream() {
  if (W.raf) cancelAnimationFrame(W.raf);
  W.raf = 0;
  if (W.stream) W.stream.getTracks().forEach((t) => t.stop());
  W.stream = null;
  const v = $('#cam-video');
  v.srcObject = null;
}

export function stop() {
  W.active = false;
  stopStream();
  S.tracking = false;
  S.targetWeights.fill(0);
  S.field?.setWarm(0);
  setMirrorButton(false);
  $('#pip').hidden = true;
  $('#pip-menu').hidden = true;
  setChip('off', 'Camera off');
  hooks.onStateChange(false);
}

const mat4 = new THREE.Matrix4();
const euler = new THREE.Euler(0, 0, 0, 'YXZ');

function drawLandmarks(canvas, video, landmarks) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.round(canvas.clientWidth * dpr), ch = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, cw, ch);
  if (!landmarks || !landmarks.length) return;
  const vw = video.videoWidth || 640, vh = video.videoHeight || 400;
  const sc = Math.max(cw / vw, ch / vh);
  const ox = (cw - vw * sc) / 2, oy = (ch - vh * sc) / 2;
  ctx.globalAlpha = 0.5;
  ctx.fillStyle = '#6CC4FF';
  const px = Math.max(1, Math.round(dpr));
  for (const p of landmarks[0]) ctx.fillRect(ox + p.x * vw * sc, oy + p.y * vh * sc, px, px);
  ctx.globalAlpha = 1;
}

function loop(landmarker) {
  const video = $('#cam-video');
  const overlay = $('#cam-overlay');
  const step = () => {
    if (!W.active) return;
    W.raf = requestAnimationFrame(step);
    if (video.readyState < 2 || video.currentTime === W.lastVideoTime) { checkLost(); return; }
    W.lastVideoTime = video.currentTime;
    const now = performance.now();
    let res;
    try { res = landmarker.detectForVideo(video, now); } catch (e) { showError(explain(e)); stop(); return; }
    if (W.detTimes.length) W.detDt += (now - W.detTimes[W.detTimes.length - 1] - W.detDt) * 0.2;
    W.detTimes.push(now);
    while (W.detTimes.length && now - W.detTimes[0] > 1000) W.detTimes.shift();
    drawLandmarks(overlay, video, res.faceLandmarks);
    const hasFace = res.faceBlendshapes && res.faceBlendshapes.length > 0;
    if (hasFace) {
      W.lastFaceAt = now;
      handleFace(res, now);
    }
    checkLost();
  };
  step();
}

function checkLost() {
  const now = performance.now();
  if (!W.active) return;
  // 500 ms on a normal machine; on a slow one allow three detection intervals so a face is not
  // reported lost between two detections
  if (now - W.lastFaceAt > Math.max(LOST_MS, 3 * W.detDt)) {
    if (!W.baseline) {
      // still calibrating and no face in view: say so instead of an endless "Calibrating"
      if (W.state !== 'lost') {
        setChip('lost', 'No face found');
        $('#calib-label').textContent = 'Face the camera to begin';
        $('#calib-fill').setAttribute('stroke-dashoffset', String(RING));
      }
      W.calib = null; // restart calibration when the face returns
    } else if (W.state !== 'lost') setChip('lost', 'Face lost');
    for (let i = 0; i < S.targetWeights.length; i++) S.targetWeights[i] *= 0.9;
    S.targetRot.pitch *= 0.9; S.targetRot.yaw *= 0.9; S.targetRot.roll *= 0.9;
  }
}

function handleFace(res, now) {
  const cats = res.faceBlendshapes[0].categories;
  // 1 s neutral calibration; the mean becomes the baseline
  if (!W.baseline) {
    if (W.state !== 'calibrating') {
      setChip('calibrating', 'Calibrating');
      $('#calib-label').textContent = 'Hold a neutral face';
    }
    if (!W.calib) W.calib = { t0: now, sum: new Float32Array(cats.length), n: 0 };
    const c = W.calib;
    cats.forEach((cat, i) => { c.sum[i] += cat.score; });
    c.n++;
    const p = Math.min(1, (now - c.t0) / (CALIB_S * 1000));
    $('#calib-fill').setAttribute('stroke-dashoffset', String(RING * (1 - p)));
    if (p >= 1) {
      W.baseline = Array.from(c.sum, (s) => Math.min(0.6, s / c.n));
      $('#calib-ring').hidden = true;
      $('#calib-label').hidden = true;
      playHandshake();
      setChip('tracking', 'Tracking');
    }
    return;
  }
  const fps = W.detTimes.length;
  const label = `Tracking · ${fps} fps`;
  if (W.state !== 'tracking' || (S.frameCount % 15 === 0)) setChip('tracking', label);

  const scores = new Float32Array(cats.length);
  let energy = 0;
  S.targetWeights.fill(0);
  cats.forEach((cat, i) => {
    const b = W.baseline[i] || 0;
    const v = Math.max(0, (cat.score - b) / (1 - b));
    scores[i] = v;
    if (W.prevScores) energy += Math.abs(v - W.prevScores[i]);
    let name = cat.categoryName;
    if (W.mirror) {
      if (name.endsWith('Left')) name = `${name.slice(0, -4)}Right`;
      else if (name.endsWith('Right')) name = `${name.slice(0, -5)}Left`;
    }
    const idx = S.arkitNameToIdx[name];
    if (idx !== undefined) S.targetWeights[idx] = Math.min(1.15, v * 1.08);
  });
  W.prevScores = scores;
  // energy: sum of |delta blendshape| per frame, smoothed over 250 ms
  const dt = 1 / Math.max(15, W.detTimes.length || 30);
  const a = 1 - Math.exp(-dt / 0.25);
  W.energy += (energy - W.energy) * a;
  S.field.feedEnergy(W.energy);
  const byName = (n) => { const i = cats.findIndex((c) => c.categoryName === n); return i >= 0 ? scores[i] : 0; };
  const jaw = byName('jawOpen');
  if (jaw > 0.4 && !W.jawOpen) S.field.sendWave(1.2, 0.35);
  W.jawOpen = jaw > 0.4 ? true : jaw < 0.3 ? false : W.jawOpen;
  S.field.setWarm((byName('mouthSmileLeft') + byName('mouthSmileRight')) / 2);

  if (res.facialTransformationMatrixes && res.facialTransformationMatrixes.length) {
    mat4.fromArray(res.facialTransformationMatrixes[0].data);
    euler.setFromRotationMatrix(mat4, 'YXZ');
    const sgn = W.mirror ? -1 : 1;
    S.targetRot.pitch = THREE.MathUtils.clamp(euler.x * 0.85, -0.45, 0.45);
    S.targetRot.yaw = THREE.MathUtils.clamp(euler.y * sgn * 0.9, -0.65, 0.65);
    S.targetRot.roll = THREE.MathUtils.clamp(euler.z * sgn * 0.85, -0.45, 0.45);
    if (S.frameCount % 6 === 0) {
      const d = (r) => Math.round(THREE.MathUtils.radToDeg(r));
      $('#pip-pose').textContent = `Yaw ${d(S.targetRot.yaw)}° · Pitch ${d(S.targetRot.pitch)}°`;
    }
  }
}
