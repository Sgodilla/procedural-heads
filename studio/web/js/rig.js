// Face channels: the "All channels" drawer (live value + manual offset per blendshape)
// and the slim top-4 list under the webcam picture.
import { S } from './stage.js';
import { $, escapeHtml } from './util.js';

const NAMES = {
  jawOpen: 'Jaw open', jawForward: 'Jaw forward', jawLeft: 'Jaw left', jawRight: 'Jaw right',
  mouthClose: 'Lips closed', mouthFunnel: 'Lip funnel', mouthPucker: 'Lip pucker',
  mouthLeft: 'Mouth left', mouthRight: 'Mouth right', mouthRollLower: 'Roll lower lip', mouthRollUpper: 'Roll upper lip',
  mouthShrugLower: 'Shrug lower lip', mouthShrugUpper: 'Shrug upper lip', cheekPuff: 'Cheek puff', browInnerUp: 'Inner brow up',
};

export function channelLabel(name) {
  if (NAMES[name]) return NAMES[name];
  const side = name.endsWith('Left') ? ' L' : name.endsWith('Right') ? ' R' : '';   // short side tags keep labels whole
  const core = name.replace(/(Left|Right)$/, '');
  const words = core.replace(/([A-Z])/g, ' $1').toLowerCase().trim().split(' ');
  const map = { mouth: '', eye: 'eye', brow: 'brow', cheek: 'cheek', nose: 'nose' };
  const first = words[0] in map ? map[words[0]] : words[0];
  const rest = words.slice(1).join(' ');
  const txt = `${first ? `${first} ` : ''}${rest}${side}`.trim();
  return txt.charAt(0).toUpperCase() + txt.slice(1);
}

let rows = [];

export function buildChannels() {
  const list = $('#chan-list');
  if (!S.arkitReady || !list) return;
  list.innerHTML = S.arkitNames.map((n, i) => `
    <div class="chan" data-i="${i}">
      <label for="ch-${i}">${escapeHtml(channelLabel(n))}</label>
      <input type="range" id="ch-${i}" min="0" max="100" value="0" data-name="${escapeHtml(n)}" />
      <span class="ro-s" aria-hidden="true">0.00</span>
    </div>`).join('');
  rows = Array.from(list.querySelectorAll('.chan')).map((el) => ({
    el, input: el.querySelector('input'), val: el.querySelector('.ro-s'), i: Number(el.dataset.i),
  }));
  for (const r of rows) {
    r.input.style.setProperty('--v', '0%');
    r.input.addEventListener('input', () => {
      const v = Number(r.input.value) / 100;
      S.manualWeights[r.input.dataset.name] = v;
      r.input.style.setProperty('--v', `${r.input.value}%`);
      S.dirtyGeom = true;
    });
  }
}

export function resetChannels() {
  S.manualWeights = {};
  for (const r of rows) { r.input.value = 0; r.input.style.setProperty('--v', '0%'); }
  S.dirtyGeom = true;
}

export function updateChannelReadouts(drawerOpen, pipOpen, faceInView = true) {
  if (!S.arkitReady) return;
  if (drawerOpen) {
    for (const r of rows) {
      const w = Math.min(1, Math.max(0, S.weights[r.i]));
      r.input.style.setProperty('--live', `${(w * 100).toFixed(1)}%`);
      r.val.textContent = w.toFixed(2);
    }
  }
  if (pipOpen) {
    const empty = $('#pip-empty');
    if (empty) {
      empty.hidden = faceInView;
      $('#pip-top').hidden = !faceInView;
      if (!faceInView) return;
    }
    const top = S.arkitNames
      .map((n, i) => [n, S.weights[i]])
      .sort((a, b) => b[1] - a[1])
      .slice(0, 4);
    const ol = $('#pip-top');
    if (ol.children.length !== 4) {
      ol.innerHTML = '<li><span class="lbl"></span><span class="bar"><i></i></span><span class="ro-s"></span></li>'.repeat(4);
    }
    top.forEach(([n, w], k) => {
      const li = ol.children[k];
      const v = Math.min(1, Math.max(0, w));
      li.children[0].textContent = channelLabel(n);
      li.children[1].firstChild.style.transform = `scaleX(${v.toFixed(3)})`;
      li.children[2].textContent = v.toFixed(2);
    });
  }
}
