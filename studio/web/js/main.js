// Chargen Studio front end: boot, opening shot, tabs, studio chrome and wiring.
import {
  S, DEMO_ID, initStage, applyShaderMode, applyLightingPreset, loadGroom, loadSkinTextures, loadEyeTexture, setHoloDim,
  setFrameMode, setSheetLift, cameraToRest, playReveal, setBaseFromHead, measureFraming, fetchHeadPositions, dressHead,
} from './stage.js';
import { buildChannels, resetChannels, updateChannelReadouts } from './rig.js';
import { initWebcam, requestMirror, W as Cam } from './webcam.js';
import { initUpload, isBuilding } from './upload.js';
import { initLab, activateLab, deactivateLab } from './lab.js';
import { $, $$, clamp, ease, motion, radioGroup } from './util.js';

const params = new URLSearchParams(location.search);
let firstRun = true;
try { firstRun = localStorage.getItem('chargen.studio.seen') !== '1'; } catch (_) { firstRun = true; }
if (params.has('first')) firstRun = true;
const markSeen = () => { try { localStorage.setItem('chargen.studio.seen', '1'); } catch (_) { /* fine */ } };

const UI = { tab: 'studio', hasHead: !firstRun, panelOpen: false, drawerOpen: false, lookOpen: false, exprOpen: false, cinema: false };
window.__chargen = { S, UI, measureFraming, field: () => S.field };

// ------------------------------------------------------------------ opening shot (<= 2.6 s, skippable)
const intro = { t0: performance.now(), done: false, keyStart: null, uiAdded: false, fieldT: 0 };
function finishIntro() {
  if (intro.done) return;
  intro.done = true;
  document.body.classList.remove('intro', 'intro-ui');
  window.removeEventListener('keydown', skip);
  window.removeEventListener('pointerdown', skip);
  if (S.ready) {
    S.lightGain.key = 1; S.lightGain.rim = 1;
    if (S.camAnim) S.camAnim.t0 = -1e9;
  } else {
    intro.late = true;   // the head arrives after the intro: lights come up then, without a camera move
  }
}
function introFrame() {
  const e = (performance.now() - intro.t0) / 1000;
  const fieldTarget = UI.tab === 'studio' ? 1 : 0.6;
  if (!intro.done) {
    intro.fieldT = motion.reduced ? 1 : clamp(e / 1.2, 0, 1);
    if (S.ready && intro.keyStart === null) {
      intro.keyStart = Math.max(0.6, e);
      if (!motion.reduced) cameraToRest(1400, 0.25);
    }
    if (intro.keyStart !== null) {
      const k = motion.reduced ? 1 : clamp((e - intro.keyStart) / 1.4, 0, 1);
      const r = motion.reduced ? 1 : clamp((e - intro.keyStart - 0.2) / 1.4, 0, 1);
      S.lightGain.key = ease.inOut(k); S.lightGain.rim = ease.inOut(r);
    }
    if ((e >= 1.8 || motion.reduced) && !intro.uiAdded) { intro.uiAdded = true; document.body.classList.add('intro-ui'); }
    if (e >= 2.6) finishIntro();   // hard cap: the opening shot never runs past 2.6 s
  } else if (intro.late && !S.ready) {
    S.lightGain.key = 0; S.lightGain.rim = 0;
  } else {
    if (intro.late) { intro.late = false; S.camAnim = null; cameraToRest(motion.reduced ? 1 : 500); }
    const k = motion.reduced ? 1 : 0.1;
    S.lightGain.key += (1 - S.lightGain.key) * k;
    S.lightGain.rim += (1 - S.lightGain.rim) * k;
  }
  const cur = S.field.uniforms.uGlobal.value;
  const tgt = (intro.done ? 1 : intro.fieldT) * fieldTarget;
  S.field.uniforms.uGlobal.value = intro.done ? cur + (tgt - cur) * 0.08 : tgt;
}
// stays armed until the intro ends, so an early key press (before 150 ms) does not use it up
function skip() { if (intro.uiAdded || performance.now() - intro.t0 > 150) finishIntro(); }
window.addEventListener('keydown', skip);
window.addEventListener('pointerdown', skip);

// ------------------------------------------------------------------ tabs
const TABS = ['studio', 'lab'];
function placeUnderline() {
  const btn = $(`.tabs [data-tab="${UI.tab}"]`);
  const nav = $('.tabs');
  const ul = $('#tab-underline');
  const x = btn.offsetLeft + 12, w = btn.offsetWidth - 24;
  ul.style.transform = `translateX(${x}px) scaleX(${w / 100})`;
  void nav.offsetWidth;
}

function switchTab(name, { instant = false, focus = false } = {}) {
  if (!TABS.includes(name) || name === UI.tab) { placeUnderline(); return; }
  const prev = UI.tab;
  UI.tab = name;
  S.tab = name;
  $$('.tabs [role="tab"]').forEach((b) => {
    const on = b.dataset.tab === name;
    b.setAttribute('aria-selected', String(on));
    b.tabIndex = on ? 0 : -1;
    if (on && focus) b.focus();
  });
  placeUnderline();
  closeLook();
  closeExpr();
  const oldV = $(`#view-${prev}`), newV = $(`#view-${name}`);
  const show = () => {
    oldV.hidden = true;
    oldV.classList.remove('leaving');
    newV.hidden = false;
    if (!instant && !motion.reduced) {
      newV.classList.add('entering');
      setTimeout(() => newV.classList.remove("entering"), 300 + 6 * 50 + 40);
    }
    updateTopbar();
  };
  if (instant || motion.reduced) show();
  else { oldV.classList.add('leaving'); setTimeout(show, 120); }
  if (name === 'studio') {
    if (S.ready && !instant) cameraToRest(900, 0.12);
    setFrameMode(frameModeFor());
  }
  if (name === 'lab') activateLab(); else deactivateLab();
  if (location.hash !== `#${name}`) history.replaceState(null, '', `#${name}`);
}

function updateTopbar() {
  const v = $(`#view-${UI.tab}`);
  $('#topbar').classList.toggle('scrolled', v.classList.contains('view-scroll') && v.scrollTop > 8);
}

function wireTabs() {
  $$('.tabs [role="tab"]').forEach((b) => b.addEventListener('click', () => switchTab(b.dataset.tab)));
  $('.tabs').addEventListener('keydown', (e) => {
    const i = TABS.indexOf(document.activeElement && document.activeElement.dataset.tab);
    if (i < 0) return;
    if (e.key === 'ArrowRight') { e.preventDefault(); switchTab(TABS[(i + 1) % 3], { focus: true }); }
    if (e.key === 'ArrowLeft') { e.preventDefault(); switchTab(TABS[(i + 2) % 3], { focus: true }); }
  });
  $$('.view-scroll').forEach((v) => v.addEventListener('scroll', updateTopbar, { passive: true }));
  window.addEventListener('resize', placeUnderline);
  document.fonts && document.fonts.ready.then(placeUnderline);
}

// ------------------------------------------------------------------ studio chrome
function frameModeFor() {
  if (!UI.hasHead) return 'first';
  if (UI.panelOpen || UI.drawerOpen) return 'panel';
  return 'center';
}

function setPanel(open, { focus = false } = {}) {
  UI.panelOpen = open;
  if (open && UI.drawerOpen) setDrawer(false);
  const create = $('#create');
  create.dataset.open = String(open);
  $('#create-panel').hidden = !open;
  $('#create-chip').setAttribute('aria-expanded', String(open));
  setFrameMode(frameModeFor());
  if (open && focus) $('#create-close').focus();
  if (!open && focus) $('#create-chip').focus();
}

function setDrawer(open, { focus = false } = {}) {
  UI.drawerOpen = open;
  if (open && UI.panelOpen) setPanel(false);
  if (open && !$('#chan-list').children.length) buildChannels();
  $('#channels').hidden = !open;
  $('#btn-channels').setAttribute('aria-expanded', String(open));
  setFrameMode(frameModeFor());
  if (open && focus) $('#channels-close').focus();
}

// Look is anchored to the right edge by CSS (it never covers the face); Expression sits over its button.
function positionExpr() {
  const pop = $('#expr-pop'), btn = $('#btn-expr');
  if (window.innerWidth < 720) { pop.style.left = ''; return; }
  const r = btn.getBoundingClientRect();
  pop.style.left = `${clamp(r.left, 16, window.innerWidth - 216)}px`;
}
function openExpr() {
  closeLook();
  UI.exprOpen = true;
  positionExpr();
  $('#expr-pop').hidden = false;
  $('#btn-expr').setAttribute('aria-expanded', 'true');
  setSheetLift($('#expr-pop').getBoundingClientRect().top);
  const cur = $('#expr [aria-checked="true"]');
  cur && cur.focus();
}
function closeExpr(focusBtn = false) {
  if (!UI.exprOpen) return;
  UI.exprOpen = false;
  $('#expr-pop').hidden = true;
  $('#btn-expr').setAttribute('aria-expanded', 'false');
  setSheetLift(UI.lookOpen ? $('#look-pop').getBoundingClientRect().top : null);
  if (focusBtn) $('#btn-expr').focus();
}
function syncLookRows() {
  const photo = S.shaderMode === 'photoreal';
  $$('#look-pop .mat-row').forEach((r) => {
    r.setAttribute('aria-disabled', String(!photo));
    r.querySelectorAll('button, select').forEach((c) => { c.disabled = !photo; });
  });
  $('#look-note').hidden = photo;
  if (!photo) $('#look-note').textContent = `Hair, skin and eyes show in Photo mode only. ${{ holo: 'Holo', wire: 'Wire', clay: 'Clay' }[S.shaderMode]} draws the bare surface.`;
}
function openLook() {
  closeExpr();
  UI.lookOpen = true;
  syncLookRows();
  $('#look-pop').hidden = false;
  $('#btn-look').setAttribute('aria-expanded', 'true');
  setSheetLift($('#look-pop').getBoundingClientRect().top);
  syncScrollCue($('#look-pop'));
  const first = $('#look-pop [role="radio"][aria-checked="true"]');
  first && first.focus();
}
function syncScrollCue(el) {
  el.classList.toggle('scrolls-more', el.scrollTop + el.clientHeight < el.scrollHeight - 4);
}
function closeLook(focusBtn = false) {
  if (!UI.lookOpen) return;
  UI.lookOpen = false;
  $('#look-pop').hidden = true;
  $('#btn-look').setAttribute('aria-expanded', 'false');
  setSheetLift(UI.exprOpen ? $('#expr-pop').getBoundingClientRect().top : null);
  if (focusBtn) $('#btn-look').focus();
}

const SUBJECT_LABEL = { demo: 'Demo · Barack Obama', obama_new: 'Demo · earlier DNA-slider fit', obama_old: 'Demo · Round A fit', mean: 'Average head', custom: 'Your portrait' };
function setChip(subject, thumb) {
  $('#chip-label').textContent = SUBJECT_LABEL[subject] || 'Head';
  const av = $('#chip-avatar');
  if (subject === 'custom' && thumb) av.style.backgroundImage = `url("${thumb}")`;
  else if (subject === 'mean') av.style.backgroundImage = 'radial-gradient(circle at 50% 38%, #56647A 0 26%, #101724 27%)';
  else av.style.backgroundImage = 'url("/api/compare/real_front")';
}

function showStudioChrome(animate = true) {
  for (const id of ['create', 'dock']) {
    const el = $(`#${id}`);
    el.hidden = false;
    if (animate && !motion.reduced) { el.style.animation = 'none'; void el.offsetWidth; el.style.animation = `rise-8 420ms var(--ease-out) both ${id === 'dock' ? 60 : 0}ms`; }
  }
}

async function enterDemo({ reveal = true } = {}) {
  markSeen();
  const fr = $('#first-run');
  fr.classList.add('out');
  setTimeout(() => { fr.hidden = true; }, 420);
  UI.hasHead = true;
  setFrameMode(frameModeFor());
  setHoloDim(1);
  showStudioChrome(true);
  if (S.shaderMode !== 'photoreal') { applyShaderMode('photoreal'); lookGroups.shader && lookGroups.shader.set('photoreal'); }
  if (!reveal) return;
  $('#create-chip').focus({ preventScroll: true });
  await playReveal();
}

let customThumb = '';
let lookGroups = {};
let subjectSeq = 0;
// Any head pick ends in Photo mode at full brightness with a reveal scan (also after a failed first run).
async function selectSubject(v) {
  const hid = v === 'custom' ? S.customHeadId : v === 'demo' ? DEMO_ID : v;
  if (!hid) return;
  const seq = ++subjectSeq;
  try {
    if (!UI.hasHead) enterDemo({ reveal: false });
    await fetchHeadPositions(hid);
    if (seq !== subjectSeq) return;
    setBaseFromHead(hid);
    setChip(v, customThumb);
    const lk = await dressHead(hid);
    if (seq !== subjectSeq) return;
    syncLookFromHead(lk);
    setHoloDim(1);
    applyShaderMode('photoreal');
    lookGroups.shader && lookGroups.shader.set('photoreal');
    syncLookRows();
    await playReveal();
  } catch (e) { console.warn('subject', e); }
}
// reflect a head's own skin/iris/hair in the Look controls
function syncLookFromHead(lk) {
  if (!lookGroups.tone) return;
  lookGroups.tone.set(S.skinSource === 'photo' ? 'photo' : S.skinTone);
  lookGroups.eye.set(S.eyePreset);
  lookGroups.hair.set(['auto', 'obama_fade', 'fade_4c', 'none'].includes(S.hairStyle) ? S.hairStyle : 'auto');
  $('#lbl-tone').closest('.pop-row').querySelector('[data-v="photo"]').disabled = !(lk && lk.files && lk.files.albedo);
}

function wireStudio() {
  $('#btn-demo').addEventListener('click', enterDemo);
  $('#create-chip').addEventListener('click', () => setPanel(!UI.panelOpen, { focus: true }));
  $('#create-close').addEventListener('click', () => setPanel(false, { focus: true }));
  // 'change' does not fire for the radio that is already checked, but after a failed first build the
  // checked demo is still only the dim holo placeholder: a click on it must still bring the head up.
  $$('#subjects input').forEach((r) => {
    r.addEventListener('change', () => r.checked && selectSubject(r.value));
    r.addEventListener('click', () => { if (r.checked && S.shaderMode !== 'photoreal') selectSubject(r.value); });
  });
  const EXPR_TXT = { neutral: 'Neutral', smile: 'Smile', surprise: 'Surprise', wink: 'Wink', angry: 'Intense', speak: 'Speak' };
  radioGroup($('#expr'), (v) => {
    if ($('#expr').getAttribute('aria-disabled') === 'true') return;
    S.presetMode = v; S.dirtyGeom = true;
    $('#expr-value').textContent = EXPR_TXT[v] || v;
  });
  $('#expr').addEventListener('click', (e) => { if (e.target.closest('[role="radio"]') && $('#expr').getAttribute('aria-disabled') !== 'true') closeExpr(true); });
  $('#btn-expr').addEventListener('click', () => (UI.exprOpen ? closeExpr() : openExpr()));
  $('#expr-pop').addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeExpr(true); }
    if (e.key === 'Enter') { e.preventDefault(); closeExpr(true); }
  });
  $('#btn-channels').addEventListener('click', () => { closeLook(); setDrawer(!UI.drawerOpen, { focus: true }); });
  $('#channels-close').addEventListener('click', () => { setDrawer(false); $('#btn-look').focus(); });
  $('#channels-reset').addEventListener('click', resetChannels);
  $('#btn-look').addEventListener('click', () => (UI.lookOpen ? closeLook() : openLook()));
  $('#look-pop').addEventListener('scroll', (e) => syncScrollCue(e.currentTarget), { passive: true });
  window.addEventListener('resize', () => { if (UI.lookOpen) syncScrollCue($('#look-pop')); });
  $('#btn-mirror').addEventListener('click', requestMirror);
  $('#btn-reset').addEventListener('click', () => {
    S.controls.autoRotate = false;
    lookGroups.motion && lookGroups.motion.set('still');
    cameraToRest(900);
  });

  // look options
  lookGroups.shader = radioGroup($('#look-pop [data-opt="shader"]'), (v) => { applyShaderMode(v); syncLookRows(); });
  lookGroups.hair = radioGroup($('#look-pop [data-opt="hair"]'), (v) => loadGroom(S.activeHeadId, v).then(() => applyShaderMode(S.shaderMode)).catch(() => {}));
  radioGroup($('#look-pop [data-opt="light"]'), (v) => applyLightingPreset(v));
  const albedoUrl = () => (S.likeness[S.activeHeadId] && S.likeness[S.activeHeadId].files && S.likeness[S.activeHeadId].files.albedo ? `/api/job/${S.activeHeadId}/albedo` : null);
  lookGroups.tone = radioGroup($('#look-pop [data-opt="tone"]'), (v) => {
    if (v === 'photo') { const a = albedoUrl(); if (a) loadSkinTextures(S.skinIdx, S.skinTone, { albedo: a }).catch(() => {}); return; }
    loadSkinTextures(S.skinIdx, v).catch(() => {});
  });
  lookGroups.eye = radioGroup($('#look-pop [data-opt="eye"]'), (v) => loadEyeTexture(v).catch(() => {}));
  lookGroups.motion = radioGroup($('#look-pop [data-opt="motion"]'), (v) => { S.controls.autoRotate = v === 'orbit'; });
  $('#skin-select').addEventListener('change', (e) => {
    loadSkinTextures(Number(e.target.value), S.skinTone, { albedo: S.skinSource === 'photo' ? albedoUrl() : null }).catch(() => {});
  });
  window.__toneGroup = lookGroups.tone;

  document.addEventListener('pointerdown', (e) => {
    if (UI.lookOpen && !$('#look-pop').contains(e.target) && !$('#btn-look').contains(e.target)) closeLook();
    if (UI.exprOpen && !$('#expr-pop').contains(e.target) && !$('#btn-expr').contains(e.target)) closeExpr();
  });
  $('#look-pop').addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeLook(true); }
  });

  // cinema
  const cinemaBtn = $('#btn-cinema');
  const exitBtn = $('#cinema-exit');
  let hintTimer = 0;
  const showHint = () => {
    exitBtn.classList.add('show');
    clearTimeout(hintTimer);
    hintTimer = setTimeout(() => exitBtn.classList.remove('show'), 1800);
  };
  const setCinema = (on) => {
    UI.cinema = on;
    document.body.classList.toggle('cinema', on);
    cinemaBtn.setAttribute('aria-pressed', String(on));
    exitBtn.hidden = !on;
    if (on) { if (UI.tab !== 'studio') switchTab('studio'); closeLook(); closeExpr(); showHint(); }
  };
  cinemaBtn.addEventListener('click', () => setCinema(!UI.cinema));
  exitBtn.addEventListener('click', () => { setCinema(false); cinemaBtn.focus(); });
  window.addEventListener('pointermove', () => { if (UI.cinema) showHint(); }, { passive: true });

  window.addEventListener('keydown', (e) => {
    const typing = e.target && e.target.matches && e.target.matches('input[type="text"], textarea, select');
    if (e.key === 'Escape') {
      if (UI.cinema) { setCinema(false); return; }
      if (UI.lookOpen) { closeLook(true); return; }
      if (UI.exprOpen) { closeExpr(true); return; }
      if (UI.drawerOpen) { setDrawer(false); $('#btn-look').focus(); return; }
      if (UI.panelOpen) { setPanel(false, { focus: true }); return; }
    }
    if (!typing && (e.key === 'c' || e.key === 'C') && !e.metaKey && !e.ctrlKey && !e.altKey && UI.hasHead) setCinema(!UI.cinema);
  });

  window.addEventListener('arkit-ready', () => { if (UI.drawerOpen) buildChannels(); });
  window.addEventListener('resize', () => { if (UI.exprOpen) positionExpr(); });
}

let toastTimer = 0;
function toast(msg) {
  const t = $('#toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 5000);
}

// ------------------------------------------------------------------ boot
function boot() {
  wireTabs();
  wireStudio();
  initLab({ openStudio: () => switchTab('studio') });
  initWebcam({
    onChannels: () => setDrawer(true, { focus: true }),
    onStateChange: (on) => {
      // while the webcam drives the face the presets are paused, and say so
      $('#expr').setAttribute('aria-disabled', String(on));
      $('#expr-note').hidden = !on;
      $('#expr-value').textContent = on ? 'Webcam' : ($('#expr [aria-checked="true"]') || { textContent: 'Neutral' }).textContent;
      $('#expr-value').classList.toggle('live', on);
    },
  });
  initUpload({
    onOpenPanel: () => {
      if (UI.tab !== 'studio') switchTab('studio');
      if (!UI.hasHead) {
        markSeen();
        UI.hasHead = true;
        const fr = $('#first-run');
        fr.classList.add('out');
        setTimeout(() => { fr.hidden = true; }, 420);
        showStudioChrome(true);
      }
      setPanel(true);
    },
    onReject: (msg) => toast(msg),
    onBuildStart: () => { $('#chip-sub').textContent = 'Building'; $('#create').dataset.building = 'true'; },
    onBuildEnd: (ok) => {
      $('#chip-sub').textContent = 'Change head';
      $('#create').dataset.building = 'false';
      if (ok) setTimeout(() => { if (!isBuilding() && document.activeElement && !$('#create-panel').contains(document.activeElement)) setPanel(false); }, 1600);
    },
    onHeadReady: ({ jid, thumb }) => {
      customThumb = thumb;
      setHoloDim(1);
      $('#subject-custom').hidden = false;
      $('#subject-custom input').checked = true;
      setChip('custom', thumb);
      applyShaderMode('photoreal');
      lookGroups.shader && lookGroups.shader.set('photoreal');
      syncLookFromHead(S.likeness[jid]);
      syncLookRows();
      window.dispatchEvent(new CustomEvent('custom-head', { detail: { jid } }));
    },
  });

  // studio initial state
  const status = $('#stage-status');
  if (firstRun) {
    $('#first-run').hidden = false;
    applyShaderMode('holo');
    setHoloDim(0.25);
  } else {
    showStudioChrome(false);
  }
  setChip('demo');
  setFrameMode(frameModeFor());
  S.onFrame.push(introFrame);
  let fc = 0;
  S.onFrame.push(() => {
    fc++;
    if (fc % 4 === 0) updateChannelReadouts(UI.drawerOpen, !$('#pip').hidden && Cam.active, Cam.state === 'tracking');
  });

  initStage({ onStatus: (t) => { status.textContent = t; } })
    .then(() => {
      if (firstRun && !UI.hasHead) { applyShaderMode('holo'); setHoloDim(0.25); }
      else if (S.shaderMode !== 'photoreal') applyShaderMode('photoreal');
      syncLookFromHead(S.likeness[DEMO_ID]);
      status.classList.add('done');
      setTimeout(() => { status.hidden = true; }, 300);
    })
    .catch((err) => {
      console.error(err);
      status.textContent = 'The head could not load. Is the local server running?';
      status.style.color = 'var(--warn)';
    });

  const h = location.hash.replace('#', '');
  if (TABS.includes(h) && h !== 'studio') switchTab(h, { instant: true });
  window.addEventListener('hashchange', () => {
    const t = location.hash.replace('#', '');
    if (TABS.includes(t)) switchTab(t);
  });
  placeUnderline();
  updateTopbar();
}

boot();
