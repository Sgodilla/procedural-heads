// Hero stage: one WebGL canvas for the neuron field and the MetaHuman head.
// Pipeline per frame: field -> its own target; head -> composer target (alpha kept);
// OutputPass (ACES, exposure .95) -> composite (background, halo, field under the head's alpha)
// -> UnrealBloom (threshold .9, strength .25, radius .4) -> grade (vignette .35, grain 2.5%).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { NeuronField } from './field.js';
import { fetchBinary, clamp, lerp, ease, motion, smoothstep } from './util.js';

export const PARTS = ['head', 'teeth', 'eyeL', 'eyeR', 'eyeShell', 'eyelashes'];
// The demo head is the finished likeness-v1 fit of the Obama front photo (an ordinary upload job).
export const DEMO_ID = 'u_504b3a54fc';
const FOV = 19;
const FRAME_FRAC = 0.46;  // crown-to-chin share of the viewport height
const EYE_FROM_TOP = 0.40;
const DEG = Math.PI / 180;

export const S = {
  ready: false,
  tab: 'studio',
  renderer: null, composer: null, camera: null, controls: null, scene: null, headRoot: null, field: null,
  lights: {}, lightMode: 'studio', lightGain: { key: 0, rim: 0 },
  meshes: {}, geoms: {}, materials: {}, wireOverlay: null,
  textures: {}, texLoader: new THREE.TextureLoader(),
  shaderMode: 'photoreal', holoDim: 1, skinIdx: 3, skinTone: 's2', skinSource: 'library', eyePreset: 'dark_brown', hairStyle: 'auto',
  likeness: {},  // hid -> likeness-v1 summary (albedo, hair, iris) when the head has one
  hairObj: null, hairCapObj: null, browObj: null, browBasePos: null, browAnchorSplit: null, headOrigToSplit: null,
  headCache: {}, basePos: {}, activeHeadId: DEMO_ID, customHeadId: null,
  arkitNames: [], arkitNameToIdx: {}, arkitScale: 1e-5, arkitDeltas: {}, arkitReady: false,
  weights: new Float32Array(64), targetWeights: new Float32Array(64), manualWeights: {},
  presetMode: 'neutral', tracking: false, followPose: true,
  targetRot: { pitch: 0, yaw: 0, roll: 0 }, smoothRot: { pitch: 0, yaw: 0, roll: 0 },
  dirtyGeom: true, frameCount: 0,
  metrics: null, rest: null,
  frameShiftPx: 0, frameShiftTarget: 0, frameMode: 'center',
  camAnim: null, controlsLocked: false,
  scan: { active: false },
  handshake: null,
  gaze: { x: 0, y: 0, next: 0 }, blink: { next: 2.5, t0: -1 },
  onFrame: [],
};

// Shared uniforms for every head material: bust fade, scan reveal.
const U = {
  uScanY: { value: 10 },
  uScanOn: { value: 0 },
  uPxWorld: { value: 0.0005 },
  uFadeHi: { value: -0.135 },
  uFadeLo: { value: -0.205 },
  uChinY: { value: -0.1 },
  uNeck: { value: new THREE.Vector2(0, -0.02) },
  uNeckR: { value: new THREE.Vector2(0.085, 0.15) },
  uScanColor: { value: new THREE.Color('#6CC4FF').multiplyScalar(3.2) },
  uTime: { value: 0 },
  uHoloDim: { value: 1 },
  uRimK: { value: 0.5 },
  uRimColor: { value: new THREE.Color(0x8cc8ff) },
};

const HEAD_GLSL = /* glsl */`
  varying vec3 vLoc;
  uniform float uScanY, uScanOn, uPxWorld, uFadeHi, uFadeLo, uChinY, uTime, uHoloDim, uRimK;
  uniform vec3 uRimColor;
  uniform vec2 uNeck, uNeckR;
  uniform vec3 uScanColor;
  float bustFade(vec3 p) {
    float fy = smoothstep(uFadeLo, uFadeHi, p.y);
    float below = 1.0 - smoothstep(uChinY - 0.05, uChinY - 0.005, p.y);
    float r = length(vec2(p.x - uNeck.x, (p.z - uNeck.y) * 0.85));
    float fr = 1.0 - smoothstep(uNeckR.x, uNeckR.y, r);
    float side = 1.0 - smoothstep(0.115, 0.165, abs(p.x - uNeck.x));   // shoulders fade before their cut edge
    return fy * mix(1.0, fr * side, below);
  }
`;

// mode: 'reveal' (shown above the scan line), 'pending' (shown below it), 'none'
function patchMaterial(mat, { mode = 'reveal', fade = true, key = '' } = {}) {
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, U);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vLoc;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvLoc = position;');
    let body = '';
    if (mode === 'reveal') {
      body += `
        if (uScanOn > 0.5) {
          float dy = vLoc.y - uScanY;
          if (dy < 0.0) discard;
          float px = dy / uPxWorld;
          float band = (px < 2.0 ? 1.0 : 0.0) + exp(-px / 40.0) * 0.3;
          gl_FragColor.rgb += uScanColor * band;
        }`;
    } else if (mode === 'pending') {
      body += `
        if (uScanOn < 0.5 || vLoc.y > uScanY) discard;
        float px2 = (uScanY - vLoc.y) / uPxWorld;
        gl_FragColor.rgb += uScanColor * exp(-px2 / 40.0) * 0.25;`;
    }
    if (fade) body += `
        gl_FragColor.a *= bustFade(vLoc);
        if (gl_FragColor.a < 0.004) discard;`;
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>\n${HEAD_GLSL}`)
      .replace('#include <premultiplied_alpha_fragment>', `${body}\n#include <premultiplied_alpha_fragment>`);
  };
  mat.customProgramCacheKey = () => `chargen-${mode}-${fade}-${key}`;
  return mat;
}

function holoMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: U,
    transparent: true,
    depthWrite: false,
    vertexShader: /* glsl */`
      varying vec3 vLoc; varying vec3 vN; varying vec3 vV;
      void main() {
        vLoc = position;
        vN = normalize(normalMatrix * normal);
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vV = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */`
      ${HEAD_GLSL}
      varying vec3 vN; varying vec3 vV;
      void main() {
        float fres = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.2);
        float lines = 0.6 + 0.4 * smoothstep(0.2, 0.8, sin(vLoc.y * 900.0));
        vec3 deep = vec3(0.012, 0.16, 0.83);
        vec3 acc = vec3(0.15, 0.55, 1.0);
        vec3 col = mix(deep, acc, fres) * lines;
        float a = clamp(0.06 + fres * 0.7, 0.0, 0.85) * bustFade(vLoc) * uHoloDim;
        if (a < 0.004) discard;
        gl_FragColor = vec4(col, a);
      }`,
  });
}

function buildMaterials() {
  const skinMat = patchMaterial(new THREE.MeshPhysicalMaterial({
    color: 0xffffff, roughness: 0.55, metalness: 0,
    clearcoat: 0.04, clearcoatRoughness: 0.5,
    sheen: 0.2, sheenRoughness: 0.6, sheenColor: new THREE.Color('#FFD9C7'),
    normalScale: new THREE.Vector2(0.75, 0.75), aoMapIntensity: 0.55,
    transparent: true, depthWrite: true,
  }), { key: 'skin' });
  // Warm subsurface lift in the mid shadows (kept from the earlier build).
  const prev = skinMat.onBeforeCompile;
  skinMat.onBeforeCompile = (sh, r) => {
    prev(sh, r);
    sh.fragmentShader = sh.fragmentShader.replace('#include <opaque_fragment>', `#include <opaque_fragment>
      // Cool rim on the head's silhouette (ears, jaw, cheek edge): a view-space fresnel term, so it reads at
      // any camera angle without a light that also hits the neck. Faded out below the chin.
      {
        // geometric normal (not the pore normal map), so the rim follows the outline, not skin texture
        float facing = clamp(dot(normalize(vNormal), normalize(vViewPosition)), 0.0, 1.0);
        float rimF = pow(1.0 - facing, 4.0);
        float headOnly = smoothstep(uChinY - 0.012, uChinY + 0.025, vLoc.y);
        // only where the key light is not already doing the work: shadow-side ears, jaw and cheek edge
        float lumR = dot(gl_FragColor.rgb, vec3(0.2126, 0.7152, 0.0722));
        float unlit = 1.0 - smoothstep(0.03, 0.22, lumR);
        // outer head only: ears, jaw sides, cheek and temple edges; not the nose, lips or eyelids
        float lateral = smoothstep(0.035, 0.06, abs(vLoc.x - uNeck.x));
        gl_FragColor.rgb += uRimColor * (uRimK * rimF * headOnly * unlit * lateral);
      }
      float lumS = dot(gl_FragColor.rgb, vec3(0.299, 0.587, 0.114));
      gl_FragColor.rgb += vec3(0.05, 0.014, 0.008) * smoothstep(0.01, 0.2, lumS) * (1.0 - smoothstep(0.2, 0.6, lumS));`);
  };
  const teethMat = patchMaterial(new THREE.MeshStandardMaterial({ color: 0xd9d1c5, roughness: 0.3 }), { fade: false, key: 'teeth' });
  const eyeMat = patchMaterial(new THREE.MeshPhysicalMaterial({
    color: 0xffffff, roughness: 0.08, clearcoat: 1, clearcoatRoughness: 0.02,
  }), { fade: false, key: 'eye' });
  const eyeShellMat = patchMaterial(new THREE.MeshPhysicalMaterial({
    color: 0x160f0d, roughness: 0.02, clearcoat: 1, clearcoatRoughness: 0.01,
    transparent: true, opacity: 0.22, depthWrite: false,
  }), { fade: false, key: 'shell' });
  const lashMat = patchMaterial(new THREE.MeshStandardMaterial({
    color: 0x14100e, roughness: 0.65, side: THREE.DoubleSide, transparent: true, opacity: 0.88,
  }), { fade: false, key: 'lash' });
  const wireMat = patchMaterial(new THREE.MeshBasicMaterial({
    color: new THREE.Color('#6CC4FF'), wireframe: true, transparent: true, opacity: 0.3, depthWrite: false,
  }), { mode: 'none', key: 'wire' });
  const pendingWireMat = patchMaterial(new THREE.MeshBasicMaterial({
    color: new THREE.Color('#6CC4FF'), wireframe: true, transparent: true, opacity: 0.3, depthWrite: false,
  }), { mode: 'pending', key: 'pending' });
  const clayMat = patchMaterial(new THREE.MeshStandardMaterial({ color: 0xb9c3cf, roughness: 0.6, transparent: true }), { mode: 'none', key: 'clay' });
  S.materials = { skinMat, teethMat, eyeMat, eyeShellMat, lashMat, wireMat, pendingWireMat, clayMat, holoMat: holoMaterial() };
}

// ------------------------------------------------------------------ textures
function loadTex(url, srgb) {
  return new Promise((resolve, reject) => {
    S.texLoader.load(url, (tex) => {
      tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      tex.flipY = true;
      tex.anisotropy = 8;
      resolve(tex);
    }, undefined, reject);
  });
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error(`could not load ${url}`));
    im.src = url;
  });
}

// The likeness texture paints the neck band below the jaw from the photo too, which bakes the shirt
// collar and chin shadow into the skin as a dark line. Here that band (UV v > 0.735 in the MetaHuman
// Face_Basecolor layout) falls back to the library skin, tinted to the albedo's own unpainted skin.
async function photoAlbedoTexture(albedoUrl, idx, tone) {
  const cover = albedoUrl.replace(/\/albedo$/, '/coverage');
  let A, C, Lb;
  try {
    [A, C, Lb] = await Promise.all([loadImage(albedoUrl), loadImage(cover), loadImage(`/api/tex/skin/${idx}/${tone}/basecolor`)]);
  } catch (_) {
    return loadTex(albedoUrl, true);
  }
  const w = A.naturalWidth, h = A.naturalHeight;
  const px = (im) => {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const x = c.getContext('2d', { willReadFrequently: true });
    x.drawImage(im, 0, 0, w, h);
    return [c, x, x.getImageData(0, 0, w, h)];
  };
  const [canvas, ctx, a] = px(A);
  const c = px(C)[2].data, l = px(Lb)[2].data, d = a.data;
  // tint of the unpainted skin relative to the library texture
  const sa = [0, 0, 0], sl = [0, 0, 0];
  for (let i = 0; i < d.length; i += 64) {
    if (c[i] > 5) continue;
    for (let k = 0; k < 3; k++) { sa[k] += d[i + k]; sl[k] += l[i + k]; }
  }
  const ratio = sa.map((v, k) => (sl[k] > 0 ? v / sl[k] : 1));
  for (let y = Math.floor(h * 0.735); y < h; y++) {
    const keep = 1 - Math.min(1, (y / h - 0.735) / 0.02);
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const wt = (c[i] / 255) * (1 - keep);
      if (wt <= 0) continue;
      for (let k = 0; k < 3; k++) d[i + k] = d[i + k] * (1 - wt) + Math.min(255, l[i + k] * ratio[k]) * wt;
    }
  }
  ctx.putImageData(a, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.flipY = true;
  tex.anisotropy = 8;
  return tex;
}

export async function loadSkinTextures(idx, tone, { albedo = null } = {}) {
  S.skinIdx = idx; S.skinTone = tone;
  S.skinSource = albedo ? 'photo' : 'library';
  const m = S.materials.skinMat;
  const [c, n, a] = await Promise.all([
    albedo ? photoAlbedoTexture(albedo, idx, tone) : loadTex(`/api/tex/skin/${idx}/${tone}/basecolor`, true),
    loadTex(`/api/tex/skin/${idx}/${tone}/normal`, false),
    loadTex(`/api/tex/skin/${idx}/${tone}/cavity`, false),
  ]);
  for (const [k, t] of [['skinColor', c], ['skinNormal', n], ['skinCavity', a]]) {
    if (S.textures[k]) S.textures[k].dispose();
    S.textures[k] = t;
  }
  m.map = c; m.normalMap = n; m.aoMap = a;
  m.needsUpdate = true;
}

// likeness-v1 summary for a job head (null for the library heads)
export async function fetchLikeness(hid) {
  if (hid in S.likeness) return S.likeness[hid];
  let lk = null;
  if (/^u_[a-z0-9]{4,40}$/i.test(hid)) {
    try {
      const r = await fetch(`/api/job/${hid}/likeness`);
      if (r.ok) lk = await r.json();
    } catch (_) { lk = null; }
  }
  S.likeness[hid] = lk;
  return lk;
}

// iris melanin (rules.py scale, about 0-5) -> nearest eye texture preset
export function irisPreset(lk) {
  const m = lk && lk.iris && lk.iris.melanin;
  if (m == null) return 'dark_brown';
  return m >= 3.5 ? 'dark_brown' : m >= 2.5 ? 'brown' : m >= 1.5 ? 'hazel' : 'blue';
}

// Skin, eyes and hair for a head: a likeness head wears its photo albedo, rule-picked iris and auto groom.
export async function dressHead(hid, { tone = null } = {}) {
  const lk = await fetchLikeness(hid);
  const jobs = [];
  if (lk && lk.files && lk.files.albedo) {
    const sk = lk.skin || {};
    const idx = Number.isFinite(sk.index) ? sk.index : S.skinIdx;
    jobs.push(loadSkinTextures(idx, sk.folder || tone || S.skinTone, { albedo: `/api/job/${hid}/albedo` }));
    jobs.push(loadEyeTexture(irisPreset(lk)));
  } else if (S.skinSource === 'photo' || tone) {
    jobs.push(loadSkinTextures(S.skinIdx, tone || S.skinTone));
  }
  jobs.push(loadGroom(hid, S.hairStyle || 'auto'));   // 'auto' = the server's photo rule (obama_fade for library heads)
  await Promise.all(jobs);
  return lk;
}

export async function loadEyeTexture(preset) {
  S.eyePreset = preset;
  const tex = await loadTex(`/api/tex/eye/${preset}`, true);
  if (S.textures.eye) S.textures.eye.dispose();
  S.textures.eye = tex;
  S.materials.eyeMat.map = tex;
  S.materials.eyeMat.needsUpdate = true;
}

// ------------------------------------------------------------------ lighting
const LIGHT_PRESETS = {
  // key 35-45 deg camera-right and 30 deg up; fill ~0.55 (about 4:1); hemi <= 0.25; two cool rims; chin kicker
  studio: { key: 2.3, keyAz: 40, keyEl: 30, fill: 0.42, hemi: 0.16, rim: 2.6, kick: 0.15, env: 0.24, rimShader: 0.45 },
  rim: { key: 1.9, keyAz: 38, keyEl: 26, fill: 0.34, hemi: 0.14, rim: 3.6, kick: 0.12, env: 0.2, rimShader: 0.75 },
  dramatic: { key: 2.9, keyAz: 62, keyEl: 34, fill: 0.18, hemi: 0.08, rim: 2.2, kick: 0.08, env: 0.16, rimShader: 0.35 },
};

function dirFromAngles(az, el) {
  return new THREE.Vector3(Math.sin(az * DEG) * Math.cos(el * DEG), Math.sin(el * DEG), Math.cos(az * DEG) * Math.cos(el * DEG));
}

export function applyLightingPreset(mode) {
  S.lightMode = mode;
  const L = S.lights;
  if (!L.key) return;
  const p = LIGHT_PRESETS[mode] || LIGHT_PRESETS.studio;
  L.key.position.copy(dirFromAngles(p.keyAz, p.keyEl)).multiplyScalar(2);
  L.base = p;
  updateLightGains();
}

function updateLightGains() {
  const L = S.lights, p = L.base;
  if (!p) return;
  const g = S.lightGain;
  L.key.intensity = p.key * g.key;
  L.fill.intensity = p.fill * g.key;
  L.hemi.intensity = p.hemi * Math.max(0.35, g.key);
  L.kick.intensity = p.kick * g.key;
  L.rimL.intensity = p.rim * g.rim;
  L.rimR.intensity = p.rim * g.rim * 0.9;
  U.uRimK.value = (p.rimShader ?? 0.5) * g.rim;
}

// ------------------------------------------------------------------ shader modes
export function applyShaderMode(mode) {
  S.shaderMode = mode;
  const showGroom = mode === 'photoreal';
  if (S.hairCapObj) S.hairCapObj.visible = showGroom && S.hairStyle !== 'none';
  if (S.hairObj) S.hairObj.visible = showGroom && S.hairStyle !== 'none';
  if (S.browObj) S.browObj.visible = showGroom;
  const M = S.materials;
  if (S.depthMesh) S.depthMesh.visible = mode === 'holo' || mode === 'wire' || S.scan.active;
  for (const name of PARTS) {
    const m = S.meshes[name];
    if (!m) continue;
    if (mode === 'photoreal') {
      m.visible = name !== 'eyelashes';
      m.material = name === 'head' ? M.skinMat : name === 'teeth' ? M.teethMat : name === 'eyeShell' ? M.eyeShellMat : M.eyeMat;
    } else {
      m.visible = name === 'head' || ((name === 'eyeL' || name === 'eyeR') && mode === 'clay');
      m.material = mode === 'wire' ? M.wireMat : mode === 'holo' ? M.holoMat : M.clayMat;
    }
  }
}

export function setHoloDim(v) { U.uHoloDim.value = v; }

// ------------------------------------------------------------------ geometry
async function fetchHeadPositions(hid) {
  if (S.headCache[hid]) return S.headCache[hid];
  const { meta, dataOffset, buffer } = await fetchBinary(`/api/head/${hid}`);
  const out = {};
  for (const name of PARTS) {
    const info = meta.parts[name];
    out[name] = new Float32Array(buffer, dataOffset + info.off, info.n_verts * 3);
  }
  S.headCache[hid] = out;
  return out;
}
export { fetchHeadPositions };

export function setBaseFromHead(hid) {
  const src = S.headCache[hid];
  if (!src) return;
  for (const name of PARTS) S.basePos[name] = new Float32Array(src[name]);
  S.activeHeadId = hid;
  S.dirtyGeom = true;
  computeMetrics();
}

export function morphHeads(aId, bId, t) {
  const A = S.headCache[aId], B = S.headCache[bId];
  if (!A || !B) return;
  for (const name of PARTS) {
    const dst = S.basePos[name], a = A[name], b = B[name];
    for (let i = 0; i < dst.length; i++) dst[i] = a[i] + (b[i] - a[i]) * t;
  }
  S.dirtyGeom = true;
}

// Measure crown, eyes, chin and neck from the current head, so framing and the bust fade follow the mesh.
function computeMetrics() {
  const h = S.basePos.head, eL = S.basePos.eyeL, eR = S.basePos.eyeR;
  if (!h || !eL || !eR) return;
  let ey = 0, ez = 0, n = 0;
  for (const e of [eL, eR]) for (let i = 0; i < e.length; i += 3) { ey += e[i + 1]; ez += e[i + 2]; n++; }
  ey /= n; ez /= n;
  // crown: highest midline vertex. chin: walk down the midline profile in 4 mm bins from 6 cm under
  // the eyes; the chin is where the profile falls back toward the neck.
  let crown = -1;
  const BIN = 0.004, NB = 64;
  const zmax = new Float32Array(NB).fill(-1);
  for (let i = 0; i < h.length; i += 3) {
    const x = h[i], y = h[i + 1], z = h[i + 2];
    if (Math.abs(x) < 0.05 && y > crown) crown = y;
    if (Math.abs(x) < 0.02 && y < ey) {
      const b = Math.floor((ey - y) / BIN);
      if (b < NB && z > zmax[b]) zmax[b] = z;
    }
  }
  let chin = ey - 0.125;
  for (let b = Math.ceil(0.06 / BIN); b < NB; b++) {
    if (zmax[b] > -1 && zmax[b] < ez - 0.02) { chin = ey - b * BIN; break; }
  }
  const face = ey - chin;
  let H = crown - chin;
  if (!(crown - ey > 0.7 * face && crown - ey < 1.35 * face)) H = 2.0 * face;
  // neck centre just under the jaw
  let nx = 0, nz = 0, nn = 0;
  for (let i = 0; i < h.length; i += 3) {
    const y = h[i + 1];
    if (y < chin - 0.02 && y > chin - 0.04) { nx += h[i]; nz += h[i + 2]; nn++; }
  }
  if (nn) { nx /= nn; nz /= nn; }
  S.metrics = { eyeY: ey, eyeZ: ez, crownY: chin + H, chinY: chin, H, neckX: nx, neckZ: nz };
  U.uChinY.value = chin;
  U.uFadeHi.value = chin - 0.035;
  U.uFadeLo.value = chin - 0.105;
  U.uNeck.value.set(nx, nz);
  computeRest();
}

function computeRest() {
  const m = S.metrics;
  if (!m) return;
  const W = S.W || window.innerWidth, Hs = S.H || window.innerHeight;
  const narrow = W < 720 || W / Hs < 0.8;
  // phones: during first run the head is small and high so it clears the copy below it; in the Studio it
  // fills the screen (about 40% crown-to-chin, eyes 36% down) so there is no dead band above the dock
  const first = S.frameMode === 'first';
  const frac = !narrow ? FRAME_FRAC
    : first ? Math.min(FRAME_FRAC, 0.34 * Math.min(1, (W / Hs) / 0.6))
    : Math.min(FRAME_FRAC, 0.40 * Math.min(1, (W / Hs) / 0.44));
  const eyeTop = !narrow ? EYE_FROM_TOP : first ? 0.3 : 0.36;
  const visH = m.H / frac;
  const d = visH / (2 * Math.tan((FOV * DEG) / 2));
  const ty = m.eyeY - (0.5 - eyeTop) * visH;
  S.rest = {
    d, visH,
    target: new THREE.Vector3(0, ty, m.eyeZ - 0.04),
    position: new THREE.Vector3(0, ty, m.eyeZ + d),
  };
  U.uPxWorld.value = visH / Math.max(1, S.H || window.innerHeight);
  if (S.controls) {
    S.controls.minDistance = d * 0.55;
    S.controls.maxDistance = d * 1.5;
  }
}

export function applyRigLogicMorphs() {
  if (!S.meshes.head) return;
  const has = S.arkitReady;
  const active = [];
  let maxDelta = 0;
  if (has) {
    for (let k = 0; k < S.arkitNames.length; k++) {
      const manual = S.manualWeights[S.arkitNames[k]] || 0;
      const goal = Math.min(1.2, Math.max(0, S.targetWeights[k] + manual));
      const d = (goal - S.weights[k]) * 0.35;
      S.weights[k] += d;
      if (Math.abs(d) > maxDelta) maxDelta = Math.abs(d);
      if (S.weights[k] > 0.003) active.push(k);
    }
  }
  if (!S.dirtyGeom && maxDelta < 0.0004) return;
  const sc = S.arkitScale;
  const recompute = S.dirtyGeom || S.frameCount % 2 === 0;
  for (const name of PARTS) {
    const geom = S.geoms[name], base = S.basePos[name];
    if (!geom || !base) continue;
    const attr = geom.attributes.position;
    const arr = attr.array;
    arr.set(base);
    if (has && active.length) {
      const deltas = S.arkitDeltas[name];
      const stride = base.length;
      for (const k of active) {
        const w = S.weights[k] * sc;
        const off = k * stride;
        for (let i = 0; i < stride; i++) arr[i] += deltas[off + i] * w;
      }
    }
    attr.needsUpdate = true;
    if (recompute && name !== 'eyeShell' && name !== 'eyelashes') geom.computeVertexNormals();
  }
  if (S.browObj && S.browBasePos && S.browAnchorSplit) {
    const hb = S.basePos.head, hc = S.geoms.head.attributes.position.array;
    const bAttr = S.browObj.geometry.attributes.position, bArr = bAttr.array, bBase = S.browBasePos, anc = S.browAnchorSplit;
    for (let i = 0; i < anc.length; i++) {
      const hi = anc[i] * 3, bi = i * 3;
      bArr[bi] = bBase[bi] + (hc[hi] - hb[hi]);
      bArr[bi + 1] = bBase[bi + 1] + (hc[hi + 1] - hb[hi + 1]);
      bArr[bi + 2] = bBase[bi + 2] + (hc[hi + 2] - hb[hi + 2]);
    }
    bAttr.needsUpdate = true;
  }
  S.dirtyGeom = false;
}

export async function loadGroom(hid, style) {
  S.hairStyle = style;
  const { meta, dataOffset, buffer } = await fetchBinary(`/api/groom/${hid}/${style}`);
  for (const k of ['hairCapObj', 'hairObj', 'browObj']) {
    if (S[k]) { S.headRoot.remove(S[k]); S[k].geometry.dispose(); S[k].material.dispose(); S[k] = null; }
  }
  const photo = S.shaderMode === 'photoreal';
  if (meta.n_cap_verts > 0 && meta.n_cap_tris > 0) {
    const cPos = new Float32Array(buffer, dataOffset + meta.cpos_off, meta.n_cap_verts * 3);
    const cU8 = new Uint8Array(buffer, dataOffset + meta.ccol_off, meta.n_cap_verts * 4);
    // cap colours are sRGB bytes (alpha is linear): convert, or the scalp under the hair reads mid-grey
    const cCol = new Float32Array(cU8.length);
    for (let i = 0; i < cU8.length; i++) {
      const c = cU8[i] / 255;
      cCol[i] = i % 4 === 3 ? c : (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    }
    const cTri = new Uint32Array(buffer, dataOffset + meta.ctri_off, meta.n_cap_tris * 3);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(cPos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(cCol, 4));
    g.setIndex(new THREE.BufferAttribute(cTri, 1));
    g.computeVertexNormals();
    // Hair albedo is capped (colour multiplier) so the hair never outshines the face.
    const mat = patchMaterial(new THREE.MeshStandardMaterial({
      vertexColors: true, color: 0x9a9a9a, roughness: 0.92, transparent: true, depthWrite: false,
    }), { fade: false, key: 'cap' });
    S.hairCapObj = new THREE.Mesh(g, mat);
    S.hairCapObj.renderOrder = 2;
    S.hairCapObj.visible = photo && style !== 'none';
    S.headRoot.add(S.hairCapObj);
  }
  if (meta.n_hair_verts > 0) {
    const hPos = new Float32Array(buffer, dataOffset + meta.hpos_off, meta.n_hair_verts * 3);
    const hU8 = new Uint8Array(buffer, dataOffset + meta.hcol_off, meta.n_hair_verts * 3);
    // Strand colours arrive as sRGB bytes; they used to go in as if linear, which lifted the grey
    // strands (about 5%) to unlit near-white specks. Convert to linear, cap the brightness so no strand
    // outshines the skin, and thin each strand toward its tip (alpha 0.8 at the root, 0.25 at the tip).
    const toLin = (u) => { const c = u / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
    const LIN = new Float32Array(256).map((_, i) => toLin(i));
    const MAX_L = 0.045;   // linear luminance cap (about sRGB 0.23)
    const nV = meta.n_hair_verts;
    const hCol = new Float32Array(nV * 4);
    for (let v = 0; v < nV; v++) {
      let r = LIN[hU8[3 * v]], gg = LIN[hU8[3 * v + 1]], bb = LIN[hU8[3 * v + 2]];
      const l = 0.2126 * r + 0.7152 * gg + 0.0722 * bb;
      const k = l > MAX_L ? MAX_L / l : 1.4;   // dark strands get a small lift so they read against the cap
      hCol[4 * v] = r * k; hCol[4 * v + 1] = gg * k; hCol[4 * v + 2] = bb * k;
    }
    // strands are runs of joined segments (vertex pairs); find each run and fade along it
    const nS = nV / 2;
    const same = (a, b) => Math.abs(hPos[3 * a] - hPos[3 * b]) < 1e-7 && Math.abs(hPos[3 * a + 1] - hPos[3 * b + 1]) < 1e-7 && Math.abs(hPos[3 * a + 2] - hPos[3 * b + 2]) < 1e-7;
    for (let s0 = 0; s0 < nS;) {
      let s1 = s0 + 1;
      while (s1 < nS && same(2 * s1, 2 * s1 - 1)) s1++;
      const n = s1 - s0;
      for (let j = 0; j < n; j++) {
        const s = s0 + j;
        hCol[4 * (2 * s) + 3] = 0.8 - 0.55 * (j / n);
        hCol[4 * (2 * s + 1) + 3] = 0.8 - 0.55 * ((j + 1) / n);
      }
      s0 = s1;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(hPos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(hCol, 4));
    const mat = patchMaterial(new THREE.LineBasicMaterial({ vertexColors: true, color: 0xffffff, transparent: true, opacity: 1, depthWrite: false }), { fade: false, key: 'hair' });
    S.hairObj = new THREE.LineSegments(g, mat);
    S.hairObj.renderOrder = 3;
    S.hairObj.visible = photo && style !== 'none';
    S.headRoot.add(S.hairObj);
  }
  if (meta.n_brow_verts > 0) {
    const bPos = new Float32Array(buffer, dataOffset + meta.bpos_off, meta.n_brow_verts * 3);
    const bAnc = new Int32Array(buffer, dataOffset + meta.banc_off, meta.n_brow_verts);
    S.browBasePos = new Float32Array(bPos);
    const split = new Int32Array(bAnc.length);
    if (S.headOrigToSplit) for (let i = 0; i < bAnc.length; i++) split[i] = S.headOrigToSplit[bAnc[i]];
    S.browAnchorSplit = split;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(bPos), 3));
    const mat = patchMaterial(new THREE.LineBasicMaterial({ color: 0x1c1512, transparent: true, opacity: 0.56 }), { fade: false, key: 'brow' });
    S.browObj = new THREE.LineSegments(g, mat);
    S.browObj.renderOrder = 3;
    S.browObj.visible = photo;
    S.headRoot.add(S.browObj);
  }
  S.dirtyGeom = true;
}

async function loadArkitBasis() {
  const { meta, dataOffset, buffer } = await fetchBinary('/api/arkit');
  S.arkitNames = meta.names;
  S.arkitScale = meta.scale_m;
  S.arkitNameToIdx = {};
  meta.names.forEach((n, i) => { S.arkitNameToIdx[n] = i; });
  for (const name of PARTS) {
    const info = meta.parts[name];
    S.arkitDeltas[name] = new Int16Array(buffer, dataOffset + info.off, info.n_bs * info.n_verts * 3);
  }
  S.arkitReady = true;
  window.dispatchEvent(new CustomEvent('arkit-ready'));
}

// ------------------------------------------------------------------ expressions
function setW(name, val) {
  const i = S.arkitNameToIdx[name];
  if (i !== undefined) S.targetWeights[i] = val;
}

function applyPresetExpression(t) {
  S.targetWeights.fill(0);
  const m = S.presetMode;
  // natural blinks every 3-6 s (150 ms)
  let blink = 0;
  if (S.blink.t0 < 0 && t > S.blink.next) S.blink.t0 = t;
  if (S.blink.t0 >= 0) {
    const p = (t - S.blink.t0) / 0.16;
    if (p >= 1) { S.blink.t0 = -1; S.blink.next = t + 3 + Math.random() * 3; } else blink = Math.sin(Math.PI * p) * 0.95;
  }
  if (m === 'neutral') { setW('eyeBlinkLeft', blink); setW('eyeBlinkRight', blink); }
  else if (m === 'smile') {
    setW('mouthSmileLeft', 0.8); setW('mouthSmileRight', 0.8);
    setW('cheekSquintLeft', 0.45); setW('cheekSquintRight', 0.45); setW('jawOpen', 0.14);
    setW('eyeBlinkLeft', blink); setW('eyeBlinkRight', blink);
  } else if (m === 'surprise') {
    setW('browInnerUp', 0.9); setW('browOuterUpLeft', 0.82); setW('browOuterUpRight', 0.82);
    setW('eyeWideLeft', 0.72); setW('eyeWideRight', 0.72); setW('jawOpen', 0.62); setW('mouthFunnel', 0.3);
  } else if (m === 'wink') {
    setW('eyeBlinkLeft', 0.95); setW('mouthSmileLeft', 0.7); setW('mouthSmileRight', 0.3); setW('browOuterUpRight', 0.5);
  } else if (m === 'angry') {
    setW('browDownLeft', 0.88); setW('browDownRight', 0.88); setW('eyeSquintLeft', 0.5); setW('eyeSquintRight', 0.5);
    setW('mouthFrownLeft', 0.62); setW('mouthFrownRight', 0.62); setW('noseSneerLeft', 0.45); setW('noseSneerRight', 0.45);
  } else if (m === 'speak') {
    const jaw = 0.08 + 0.36 * Math.abs(Math.sin(t * 5)) * (0.5 + 0.5 * Math.sin(t * 2.1));
    setW('jawOpen', jaw);
    setW('mouthSmileLeft', 0.24 + 0.2 * Math.sin(t * 1.7)); setW('mouthSmileRight', 0.24 + 0.2 * Math.sin(t * 1.7));
    setW('mouthFunnel', 0.25 * Math.max(0, Math.sin(t * 3.6))); setW('mouthPucker', 0.22 * Math.max(0, Math.cos(t * 2.8)));
    setW('browInnerUp', 0.3 * Math.max(0, Math.sin(t * 1.2)));
    setW('eyeBlinkLeft', blink); setW('eyeBlinkRight', blink);
  }
  // eye micro-saccades every 2-4 s
  if (!motion.reduced) {
    if (t > S.gaze.next) {
      const back = Math.random() < 0.4;
      S.gaze.x = back ? 0 : (Math.random() * 2 - 1) * 0.09;
      S.gaze.y = back ? 0 : (Math.random() * 2 - 1) * 0.06;
      S.gaze.next = t + 2 + Math.random() * 2;
    }
    const gx = S.gaze.x, gy = S.gaze.y;
    if (gx > 0) { setW('eyeLookOutLeft', gx); setW('eyeLookInRight', gx); } else { setW('eyeLookInLeft', -gx); setW('eyeLookOutRight', -gx); }
    if (gy > 0) { setW('eyeLookUpLeft', gy); setW('eyeLookUpRight', gy); } else { setW('eyeLookDownLeft', -gy); setW('eyeLookDownRight', -gy); }
  }
}

// Mirror handshake: wake from a 40% blink with a 2 degree nod over 600 ms.
export function playHandshake() { S.handshake = { t0: performance.now() / 1000 }; }

// ------------------------------------------------------------------ framing
export function setFrameMode(mode) {
  const was = S.frameMode;
  S.frameMode = mode;
  updateFrameTarget();
  // on phones the first-run and Studio framings differ in size, so a switch moves the camera
  const W = S.W || window.innerWidth, H = S.H || window.innerHeight;
  if ((W < 720 || W / H < 0.8) && (was === 'first') !== (mode === 'first') && S.metrics) {
    computeRest();
    if (S.camAnim) { S.camAnim.endPos = S.rest.position.clone(); S.camAnim.endTgt = S.rest.target.clone(); }
    else if (S.ready && S.camera) cameraToRest(600);
  }
}

// Phones: while a bottom sheet (Look, Expression) is open, lift the head just enough that the chin clears the
// sheet's top edge (sheetTop in CSS px; null when no sheet is open).
export function setSheetLift(sheetTop) {
  S.sheetTop = sheetTop == null ? null : sheetTop;
  updateFrameTarget();
}
function updateFrameTarget() {
  const W = window.innerWidth;
  S.frameShiftYTarget = 0;
  if (W < 720 && S.sheetTop != null && S.metrics && S.camera) {
    const H = S.H || window.innerHeight;
    const f = measureFraming();
    const chinPx = f.chinFromTop * H + (S.frameShiftY || 0);   // chin without any lift
    S.frameShiftYTarget = Math.max(0, Math.min(0.22 * H, chinPx + 12 - S.sheetTop));
  }
  if (W < 720) S.frameShiftTarget = 0;   // phones: panels are sheets over the head
  else if (S.frameMode === 'first') S.frameShiftTarget = W * 0.12;
  else if (S.frameMode === 'panel') S.frameShiftTarget = (24 + 300 + 24) / 2;
  else S.frameShiftTarget = 0;
}

export function cameraToRest(durationMs = 900, fromExtra = 0) {
  if (!S.rest) return Promise.resolve();
  const { target, position } = S.rest;
  const startPos = S.camera.position.clone();
  const startTgt = S.controls.target.clone();
  if (fromExtra) {
    const dir = position.clone().sub(target).normalize();
    startPos.copy(position).addScaledVector(dir, fromExtra);
    startTgt.copy(target);
  }
  S.controlsLocked = true;
  S.controls.enabled = false;
  S.camAnim = { t0: performance.now(), dur: motion.reduced ? 1 : durationMs, startPos, startTgt, endPos: position.clone(), endTgt: target.clone() };
  return new Promise((r) => { S.camAnim.done = r; });
}

// ------------------------------------------------------------------ scan reveal
export function playReveal(durationMs = 1600) {
  const m = S.metrics;
  if (!m || motion.reduced) {
    applyShaderMode('photoreal');
    U.uScanOn.value = 0;
    S.field?.sendWave(2.4, 0.3);
    return Promise.resolve();
  }
  applyShaderMode('photoreal');
  S.wireOverlay.visible = true;
  U.uScanOn.value = 1;
  const top = m.crownY + 0.01, bottom = U.uFadeLo.value - 0.01;
  U.uScanY.value = top;
  S.scan = { active: true, t0: performance.now(), dur: durationMs, top, bottom };
  S.depthMesh.visible = true;
  return new Promise((r) => { S.scan.done = r; });
}

function stepReveal(now) {
  const sc = S.scan;
  if (!sc.active) return;
  const t = clamp((now - sc.t0) / sc.dur, 0, 1);
  U.uScanY.value = lerp(sc.top, sc.bottom, ease.inOut(t));
  if (t >= 1) {
    sc.active = false;
    U.uScanOn.value = 0;
    S.wireOverlay.visible = false;
    S.depthMesh.visible = S.shaderMode === 'holo' || S.shaderMode === 'wire';
    S.field.sendWave(2.4, 0.3);   // one slow outward wave when the reveal lands
    sc.done && sc.done();
  }
}

// ------------------------------------------------------------------ init + loop
let compositePass, gradePass, bloomPass, headPass;

export async function initStage({ onStatus } = {}) {
  const canvas = document.getElementById('gl');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance', alpha: false });
  const pr = Math.min(window.devicePixelRatio || 1, 2);
  renderer.setPixelRatio(pr);
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.95;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  S.renderer = renderer;
  S.W = window.innerWidth; S.H = window.innerHeight;

  const field = new NeuronField();
  field.setSize(S.W, S.H, pr);
  S.field = field;

  const scene = new THREE.Scene();
  S.scene = scene;
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.35;
  pmrem.dispose();

  const camera = new THREE.PerspectiveCamera(FOV, S.W / S.H, 0.05, 20);
  camera.position.set(0, 0, 1.6);
  S.camera = camera;
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.enablePan = false;
  controls.minPolarAngle = 62 * DEG;
  controls.maxPolarAngle = 104 * DEG;
  controls.rotateSpeed = 0.6;
  controls.autoRotateSpeed = 0.8;
  S.controls = controls;

  const hemi = new THREE.HemisphereLight(0xdde8f5, 0x0a0f18, 0.22);
  const key = new THREE.DirectionalLight(0xfff1e4, 2.4);
  const fill = new THREE.DirectionalLight(0xe6eef8, 0.55);
  fill.position.set(-1.6, 0.25, 1.1);
  // cool rims from behind and to the side, so they graze the ears, jaw line and neck edge
  const rimL = new THREE.DirectionalLight(0x8cc8ff, 3.4);
  rimL.position.set(-1.7, 0.45, -1.0);
  const rimR = new THREE.DirectionalLight(0x8cc8ff, 3.4);
  rimR.position.set(1.75, 0.3, -0.95);
  const kick = new THREE.DirectionalLight(0xffe8d8, 0.15);
  kick.position.set(0, -1.2, 1.4);
  scene.add(hemi, key, fill, rimL, rimR, kick);
  S.lights = { hemi, key, fill, rimL, rimR, kick };
  applyLightingPreset('studio');

  const headRoot = new THREE.Group();
  headRoot.visible = false;
  scene.add(headRoot);
  S.headRoot = headRoot;
  buildMaterials();

  // composer
  const rt = new THREE.WebGLRenderTarget(S.W * pr, S.H * pr, { type: THREE.HalfFloatType, samples: 4 });
  const composer = new EffectComposer(renderer, rt);
  composer.setPixelRatio(pr);
  composer.setSize(S.W, S.H);
  headPass = new RenderPass(scene, camera, null, new THREE.Color(0x000000), 0);
  composer.addPass(headPass);
  composer.addPass(new OutputPass());
  compositePass = new ShaderPass({
    uniforms: {
      tDiffuse: { value: null },
      tField: { value: null },
      uBg: { value: new THREE.Vector3(5 / 255, 7 / 255, 12 / 255) },
      uHalo: { value: new THREE.Vector3(14 / 255, 30 / 255, 54 / 255) },
      uHaloC: { value: new THREE.Vector2(0.5, 0.55) },
      uHaloR: { value: 0.42 },
      uHaloOn: { value: 0 },
      uAspect: { value: S.W / S.H },
    },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: /* glsl */`
      uniform sampler2D tDiffuse; uniform sampler2D tField;
      uniform vec3 uBg; uniform vec3 uHalo; uniform vec2 uHaloC; uniform float uHaloR; uniform float uHaloOn; uniform float uAspect;
      varying vec2 vUv;
      void main() {
        vec4 s = texture2D(tDiffuse, vUv);
        vec3 f = texture2D(tField, vUv).rgb;
        vec2 d = (vUv - uHaloC) * vec2(uAspect, 1.0);
        float h = 1.0 - smoothstep(0.0, uHaloR, length(d));
        h = h * h;
        vec3 under = mix(uBg, uHalo, h * uHaloOn) + f;
        gl_FragColor = vec4(s.rgb + under * (1.0 - clamp(s.a, 0.0, 1.0)), 1.0);
      }`,
  });
  compositePass.uniforms.tField.value = field.rt.texture; // ShaderPass drops render-target textures when cloning
  composer.addPass(compositePass);
  bloomPass = new UnrealBloomPass(new THREE.Vector2(S.W, S.H), 0.25, 0.4, 0.9);
  composer.addPass(bloomPass);
  gradePass = new ShaderPass({
    uniforms: { tDiffuse: { value: null }, uAspect: { value: S.W / S.H }, uTime: { value: 0 }, uRes: { value: new THREE.Vector2(S.W * pr, S.H * pr) } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: /* glsl */`
      uniform sampler2D tDiffuse; uniform float uAspect; uniform float uTime; uniform vec2 uRes;
      varying vec2 vUv;
      float hash(vec2 p) { p = fract(p * vec2(443.897, 441.423)); p += dot(p, p.yx + 19.19); return fract((p.x + p.y) * p.x); }
      void main() {
        vec3 c = texture2D(tDiffuse, vUv).rgb;
        vec2 p = (vUv - 0.5) * vec2(uAspect, 1.0);
        float v = smoothstep(0.35, 1.05, length(p));
        c *= 1.0 - 0.35 * v;
        float n = hash(floor(vUv * uRes) + fract(uTime) * 917.0) - 0.5;
        c += n * 0.025;
        gl_FragColor = vec4(c, 1.0);
      }`,
  });
  composer.addPass(gradePass);
  S.composer = composer;

  window.addEventListener('resize', onResize);

  requestAnimationFrame(frame);

  // ---- data
  onStatus?.('Loading head');
  const topo = await fetchBinary('/api/topology');
  if (topo.meta.head_orig_to_split_len) {
    S.headOrigToSplit = new Int32Array(topo.buffer, topo.dataOffset + topo.meta.head_orig_to_split_off, topo.meta.head_orig_to_split_len / 4);
  }
  await fetchHeadPositions(DEMO_ID);
  for (const name of PARTS) {
    const p = topo.meta.parts[name];
    const uvs = new Float32Array(topo.buffer, topo.dataOffset + p.uv_off, p.n_verts * 2);
    const tris = new Uint32Array(topo.buffer, topo.dataOffset + p.tri_off, p.n_tris * 3);
    const base = new Float32Array(S.headCache[DEMO_ID][name]);
    S.basePos[name] = base;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(base), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    g.setAttribute('uv1', new THREE.BufferAttribute(uvs, 2));
    g.setIndex(new THREE.BufferAttribute(tris, 1));
    g.computeVertexNormals();
    const mesh = new THREE.Mesh(g, S.materials.skinMat);
    headRoot.add(mesh);
    S.geoms[name] = g;
    S.meshes[name] = mesh;
  }
  // Depth-only pre-pass so holo / wire / the reveal only show the nearest surface (no mouth bag, no back lines).
  S.depthMesh = new THREE.Mesh(S.geoms.head, new THREE.MeshBasicMaterial({ colorWrite: false, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }));
  S.depthMesh.renderOrder = -1;
  S.depthMesh.visible = false;
  headRoot.add(S.depthMesh);
  applyShaderMode(S.shaderMode);
  S.wireOverlay = new THREE.Mesh(S.geoms.head, S.materials.pendingWireMat);
  S.wireOverlay.visible = false;
  S.wireOverlay.renderOrder = 4;
  headRoot.add(S.wireOverlay);
  computeMetrics();
  camera.position.copy(S.rest.position);
  controls.target.copy(S.rest.target);
  controls.update();

  const dressP = dressHead(DEMO_ID).catch((e) => console.warn('dress', e));
  loadArkitBasis().catch((e) => console.warn('arkit', e));
  fetchHeadPositions('mean').catch(() => {});
  await dressP;
  S.ready = true;
  return S;
}

function onResize() {
  const W = window.innerWidth, H = window.innerHeight;
  const pr = Math.min(window.devicePixelRatio || 1, 2);
  S.W = W; S.H = H;
  S.renderer.setPixelRatio(pr);
  S.renderer.setSize(W, H, false);
  S.composer.setPixelRatio(pr);
  S.composer.setSize(W, H);
  S.field.setSize(W, H, pr);
  compositePass.uniforms.uAspect.value = W / H;
  gradePass.uniforms.uAspect.value = W / H;
  gradePass.uniforms.uRes.value.set(W * pr, H * pr);
  S.camera.aspect = W / H;
  S.camera.updateProjectionMatrix();
  computeRest();
  updateFrameTarget();
}

const tmpV = new THREE.Vector3();
function project(x, y, z) {
  tmpV.set(x, y, z);
  S.headRoot.localToWorld(tmpV);
  tmpV.project(S.camera);
  return { x: tmpV.x, y: tmpV.y };
}

let lastT = performance.now() / 1000;
function frame(nowMs) {
  requestAnimationFrame(frame);
  const now = nowMs / 1000;
  const dt = clamp(now - lastT, 0, 0.1);
  lastT = now;
  S.frameCount++;
  U.uTime.value = now;
  for (const f of S.onFrame) f(dt, now);

  const studio = S.tab === 'studio';
  const headVisible = studio && S.headRoot.children.length > 0 && S.showHead !== false;
  S.headRoot.visible = headVisible;

  // camera animation (dolly / reset / entry)
  if (S.camAnim) {
    const a = S.camAnim;
    const t = clamp((nowMs - a.t0) / a.dur, 0, 1);
    const k = ease.inOut(t);
    S.camera.position.lerpVectors(a.startPos, a.endPos, k);
    S.controls.target.lerpVectors(a.startTgt, a.endTgt, k);
    if (t >= 1) {
      S.camAnim = null;
      S.controls.enabled = true;
      S.controlsLocked = false;
      a.done && a.done();
    }
  }
  // free-stage centring via a view offset (eased)
  S.frameShift = lerp(S.frameShift || 0, S.frameShiftTarget, Math.min(1, dt * 4));
  S.frameShiftY = lerp(S.frameShiftY || 0, S.frameShiftYTarget || 0, Math.min(1, dt * 5));
  S.camera.setViewOffset(S.W, S.H, -S.frameShift, S.frameShiftY, S.W, S.H);

  if (headVisible) {
    stepReveal(nowMs);
    if (!S.tracking) applyPresetExpression(now);
    // idle life: +-0.4 deg pitch breathing on 5.5 s
    const breath = motion.reduced || S.tracking ? 0 : 0.4 * DEG * Math.sin((now * 2 * Math.PI) / 5.5);
    let nod = 0;
    if (S.handshake) {
      const p = (now - S.handshake.t0) / 0.6;
      if (p >= 1) S.handshake = null;
      else {
        nod = 2 * DEG * Math.sin(Math.PI * p);
        const b = 0.4 * (1 - p);
        setW('eyeBlinkLeft', Math.max(b, S.targetWeights[S.arkitNameToIdx.eyeBlinkLeft] || 0));
        setW('eyeBlinkRight', Math.max(b, S.targetWeights[S.arkitNameToIdx.eyeBlinkRight] || 0));
      }
    }
    const follow = S.tracking && S.followPose;
    const r = S.smoothRot;
    r.pitch += ((follow ? S.targetRot.pitch : 0) - r.pitch) * 0.24;
    r.yaw += ((follow ? S.targetRot.yaw : 0) - r.yaw) * 0.24;
    r.roll += ((follow ? S.targetRot.roll : 0) - r.roll) * 0.24;
    S.headRoot.rotation.set(r.pitch + breath + nod, r.yaw, r.roll, 'YXZ');
    applyRigLogicMorphs();
  }
  if (!S.controlsLocked) S.controls.update();
  S.camera.updateMatrixWorld();

  // field + halo follow the head on screen
  const m = S.metrics;
  if (m && headVisible) {
    const c = project(0, (m.crownY + m.chinY) / 2, m.eyeZ);
    S.field.setFace(c.x, c.y, true);
    compositePass.uniforms.uHaloC.value.set(c.x * 0.5 + 0.5, c.y * 0.5 + 0.5);
    const dist = S.camera.position.distanceTo(S.controls.target) - 0.04;
    compositePass.uniforms.uHaloR.value = 0.9 * (m.H / S.rest.visH) * (S.rest.d / Math.max(dist, 0.1));
    compositePass.uniforms.uHaloOn.value = lerp(compositePass.uniforms.uHaloOn.value, S.lightGain.key, 0.1);
  } else {
    S.field.setFace(0, 0, false);
    compositePass.uniforms.uHaloOn.value = lerp(compositePass.uniforms.uHaloOn.value, 0, 0.1);
  }
  // field shares the head camera's yaw/pitch (orbit) plus webcam yaw parallax
  const off = S.camera.position.clone().sub(S.controls.target);
  const yaw = Math.atan2(off.x, off.z);
  const pitch = Math.asin(clamp(off.y / Math.max(off.length(), 1e-6), -1, 1));
  S.field.setShare(-yaw - (S.tracking ? S.smoothRot.yaw * 0.15 : 0), pitch * 0.5);

  updateLightGains();
  S.scene.environmentIntensity = ((S.lights.base && S.lights.base.env) || 0.24) * S.lightGain.key;
  S.field.update(dt, now);
  S.field.render(S.renderer);
  gradePass.uniforms.uTime.value = motion.reduced ? 0 : now;
  S.composer.render(dt);
}

// Measurements for the reviewer checklist (crown/chin/eye positions as viewport fractions).
export function measureFraming() {
  const m = S.metrics;
  if (!m) return null;
  S.camera.updateMatrixWorld();
  const toTop = (p) => (1 - (p.y * 0.5 + 0.5));
  const crown = project(0, m.crownY, m.eyeZ - 0.03);
  const chin = project(0, m.chinY, m.eyeZ);
  const eye = project(0, m.eyeY, m.eyeZ);
  const fadeEnd = project(0, U.uFadeLo.value, m.neckZ);
  return {
    crownToChin: toTop(chin) - toTop(crown),
    eyeFromTop: toTop(eye),
    chinFromTop: toTop(chin),
    bustGoneAt: toTop(fadeEnd),
    headCenterX: (eye.x * 0.5 + 0.5),
  };
}
