// Neuron field: a separate three.js scene drawn behind the head into its own render target.
// Spec: ~350 soft somas in three depth bands (z -2/-5/-9) with exp fog, curved dendrites to the
// 2 nearest neighbours in each band, slow drift + 0.6 deg/s rotation, 8-12 s breathing, idle pulses
// <= 0.4/s that never start in the face zone, webcam energy raising the pulse rate, a radial wave
// on jaw-open, and mouse parallax <= 12 px. Reduced motion freezes drift and drops pulses to 0.1/s.
import * as THREE from 'three';
import { motion, clamp, lerp } from './util.js';

const hex = (h) => {
  const n = parseInt(h.slice(1), 16);
  return new THREE.Vector3(((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255);
};
// Display-space colours (the field target is composited after tone mapping).
const ACCENT = hex('#6CC4FF');
const DEEP = hex('#1F6FEB');
const WARM = hex('#8FD3FF');
const INK = hex('#EEF3FA');

const VFOV = 50;
const UW = 1.14;                 // soma window in NDC units (a little wider than the screen)
const FACE_R = [0.4, 0.7];       // face ellipse semi-axes in NDC (40% x 70% of the viewport)
const ROT_RATE = (0.6 * Math.PI) / 180; // rad/s about Y
const SEG = 8;                   // segments per curved dendrite
const MAX_PULSES = 48;

const BANDS = [
  // far: bokeh, mid, near: crisp (<= 25 somas)
  { z: 9, n: 220, size: [14, 30], alpha: [0.22, 0.46], speed: 1.0, soft: 1.0, edge: [0.16, 0.40], par: 0.22, pulse: 12 },
  { z: 5, n: 100, size: [6, 10], alpha: [0.10, 0.20], speed: 0.85, soft: 0.45, edge: [0.07, 0.19], par: 0.5, pulse: 8 },
  { z: 2, n: 25, size: [4, 6], alpha: [0.06, 0.15], speed: 0.6, soft: 0.0, edge: [0.05, 0.15], par: 1.0, pulse: 7 },
];

const rand = (a, b) => a + Math.random() * (b - a);
const wrap = (x, w) => ((((x + w) % (2 * w)) + 2 * w) % (2 * w)) - w;

const COMMON = /* glsl */`
  uniform vec2 uFace;
  uniform float uFaceOn;
  uniform float uWaveR;
  uniform float uWaveAmp;
  uniform float uGlobal;
  uniform float uFog;
  float faceRho(vec2 ndc) { return length((ndc - uFace) / vec2(${FACE_R[0].toFixed(2)}, ${FACE_R[1].toFixed(2)})); }
  float faceMul(vec2 ndc) { return mix(1.0, mix(0.28, 1.0, smoothstep(0.9, 1.35, faceRho(ndc))), uFaceOn); }
  float waveAdd(vec2 ndc) { float d = (faceRho(ndc) - uWaveR) / 0.22; return uWaveAmp * exp(-d * d); }
  float fogVis(float depth) { float f = uFog * depth; return exp(-f * f); }
`;

export class NeuronField {
  constructor() {
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(VFOV, 16 / 9, 0.1, 60);
    this.rt = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, depthBuffer: false });
    this.W = 1920; this.H = 1080;
    this.uniforms = {
      uFace: { value: new THREE.Vector2(0, 0.2) },
      uFaceOn: { value: 1 },
      uWaveR: { value: 0 },
      uWaveAmp: { value: 0 },
      uGlobal: { value: 0 },
      uFog: { value: 0.12 },
      uPR: { value: 1 },
      uColor: { value: ACCENT.clone() },
      uLineColor: { value: DEEP.clone().lerp(ACCENT, 0.55) },
      uPulseColor: { value: ACCENT.clone().lerp(INK, 0.45) },
    };
    this.rot = [0, 0, 0];
    this.energy = 0;
    this.energyFed = 0;
    this.converge = 0; this.convergeT = 0;
    this.warm = 0;
    this.mouse = { x: 0, y: 0, tx: 0, ty: 0 };
    this.share = { yaw: 0, pitch: 0 };
    this.wave = null;
    this.pulses = [];
    this.stats = { spawned: [], blockedFace: 0 };
    this._build();
    window.addEventListener('pointermove', (e) => {
      this.mouse.tx = (e.clientX / window.innerWidth) * 2 - 1;
      this.mouse.ty = (e.clientY / window.innerHeight) * 2 - 1;
    }, { passive: true });
  }

  _build() {
    const fc = { x: 0, y: 0.2 };
    const somas = [];
    BANDS.forEach((B, b) => {
      for (let i = 0; i < B.n; i++) {
        // Loose torus around the face: few inside the face ellipse, most in a ring, some spread out.
        let u = 0, v = 0;
        for (let k = 0; k < 40; k++) {
          u = rand(-UW, UW); v = rand(-UW, UW);
          const rho = Math.hypot((u - fc.x) / FACE_R[0], (v - fc.y) / FACE_R[1]);
          const w = rho < 0.95 ? 0.08 : rho < 2.3 ? 1.0 : 0.5;
          if (Math.random() < w) break;
        }
        somas.push({
          b, u0: u, v0: v,
          ampPx: rand(18, 40), w1: 0, w2: 0, p1: rand(0, 6.28), p2: rand(0, 6.28),
          dz: rand(-0.12, 0.12) * B.z,
          a: rand(B.alpha[0], B.alpha[1]), size: rand(B.size[0], B.size[1]), soft: B.soft,
          breathT: rand(8, 12), breathP: rand(0, 6.28), flare: 0,
          u: u, v: v, x: 0, y: 0, z: -B.z,
        });
        const s = somas[somas.length - 1];
        const speed = rand(1, 4); // px/s
        s.w1 = speed / s.ampPx; s.w2 = (speed / s.ampPx) * rand(0.6, 1.3);
      }
    });
    this.somas = somas;

    // 2 nearest neighbours within the band (aspect-corrected), deduplicated.
    const edges = [];
    const seen = new Set();
    const asp = 16 / 9;
    for (let i = 0; i < somas.length; i++) {
      const a = somas[i];
      const near = [];
      for (let j = 0; j < somas.length; j++) {
        if (j === i || somas[j].b !== a.b) continue;
        const d = Math.hypot((somas[j].u0 - a.u0) * asp, somas[j].v0 - a.v0);
        near.push([d, j]);
      }
      near.sort((p, q) => p[0] - q[0]);
      for (const [, j] of near.slice(0, 2)) {
        const key = i < j ? `${i}-${j}` : `${j}-${i}`;
        if (seen.has(key)) continue;
        seen.add(key);
        const B = BANDS[a.b];
        edges.push({ a: i, b: j, bow: rand(-0.24, 0.24), lift: rand(-0.06, 0.06) * B.z, alpha: rand(B.edge[0], B.edge[1]) });
      }
    }
    this.edges = edges;

    const n = somas.length;
    const sGeo = new THREE.BufferGeometry();
    this.sPos = new Float32Array(n * 3);
    this.sAlpha = new Float32Array(n);
    const sSize = new Float32Array(n), sSoft = new Float32Array(n);
    somas.forEach((s, i) => { sSize[i] = s.size; sSoft[i] = s.soft; });
    sGeo.setAttribute('position', new THREE.BufferAttribute(this.sPos, 3));
    sGeo.setAttribute('aAlpha', new THREE.BufferAttribute(this.sAlpha, 1));
    sGeo.setAttribute('aSize', new THREE.BufferAttribute(sSize, 1));
    sGeo.setAttribute('aSoft', new THREE.BufferAttribute(sSoft, 1));
    this.sGeo = sGeo;

    const blend = {
      transparent: true, depthTest: false, depthWrite: false,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
      blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor,
    };
    const pointsVS = /* glsl */`
      ${COMMON}
      uniform float uPR;
      attribute float aSize; attribute float aAlpha; attribute float aSoft;
      varying float vA; varying float vSoft;
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        vec2 ndc = gl_Position.xy / gl_Position.w;
        float w = waveAdd(ndc);
        vA = (aAlpha + w * 0.5) * faceMul(ndc) * fogVis(-mv.z) * uGlobal;
        vSoft = aSoft;
        gl_PointSize = aSize * uPR * (1.0 + w * 0.35);
      }`;
    const somaFS = /* glsl */`
      uniform vec3 uColor;
      varying float vA; varying float vSoft;
      void main() {
        vec2 p = gl_PointCoord * 2.0 - 1.0;
        float d = length(p);
        if (d > 1.0) discard;
        float crisp = exp(-d * d * 9.0) * 0.75 + (1.0 - smoothstep(0.16, 0.24, d)) * 0.6;
        float soft = (1.0 - smoothstep(0.62, 1.0, d)) * 0.7 + exp(-d * d * 3.0) * 0.3;
        float a = clamp(vA * mix(crisp, soft, vSoft), 0.0, 1.0);
        gl_FragColor = vec4(uColor * a, a);
      }`;
    this.somaMat = new THREE.ShaderMaterial({ uniforms: this.uniforms, vertexShader: pointsVS, fragmentShader: somaFS, ...blend });
    this.scene.add(new THREE.Points(sGeo, this.somaMat));

    const lv = edges.length * SEG * 2;
    this.lPos = new Float32Array(lv * 3);
    this.lAlpha = new Float32Array(lv);
    const lGeo = new THREE.BufferGeometry();
    lGeo.setAttribute('position', new THREE.BufferAttribute(this.lPos, 3));
    lGeo.setAttribute('aAlpha', new THREE.BufferAttribute(this.lAlpha, 1));
    this.lGeo = lGeo;
    this.lineMat = new THREE.ShaderMaterial({
      uniforms: this.uniforms,
      vertexShader: /* glsl */`
        ${COMMON}
        attribute float aAlpha; varying float vA;
        void main() {
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * mv;
          vec2 ndc = gl_Position.xy / gl_Position.w;
          vA = (aAlpha + waveAdd(ndc) * 0.35) * faceMul(ndc) * fogVis(-mv.z) * uGlobal;
        }`,
      fragmentShader: /* glsl */`
        uniform vec3 uLineColor; varying float vA;
        void main() { float a = clamp(vA, 0.0, 1.0); gl_FragColor = vec4(uLineColor * a, a); }`,
      ...blend,
    });
    this.scene.add(new THREE.LineSegments(lGeo, this.lineMat));

    this.pPos = new Float32Array(MAX_PULSES * 3);
    this.pAlpha = new Float32Array(MAX_PULSES);
    this.pSize = new Float32Array(MAX_PULSES);
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute('position', new THREE.BufferAttribute(this.pPos, 3));
    pGeo.setAttribute('aAlpha', new THREE.BufferAttribute(this.pAlpha, 1));
    pGeo.setAttribute('aSize', new THREE.BufferAttribute(this.pSize, 1));
    pGeo.setAttribute('aSoft', new THREE.BufferAttribute(new Float32Array(MAX_PULSES), 1));
    this.pGeo = pGeo;
    this.pulseMat = new THREE.ShaderMaterial({
      uniforms: this.uniforms,
      vertexShader: pointsVS.replace('vA = (aAlpha + w * 0.5)', 'vA = aAlpha'),
      fragmentShader: /* glsl */`
        uniform vec3 uPulseColor;
        varying float vA; varying float vSoft;
        void main() {
          vec2 p = gl_PointCoord * 2.0 - 1.0;
          float d = length(p);
          if (d > 1.0) discard;
          float m = exp(-d * d * 6.0) + (1.0 - smoothstep(0.12, 0.2, d)) * 0.5;
          float a = clamp(vA * m, 0.0, 1.0);
          gl_FragColor = vec4(uPulseColor * a, a);
        }`,
      ...blend,
    });
    // Pulses are already capped at 0.45 opacity, so keep them out of the fog fade only partially.
    this.scene.add(new THREE.Points(pGeo, this.pulseMat));
  }

  setSize(w, h, pr) {
    this.W = w; this.H = h;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.rt.setSize(Math.round(w * pr), Math.round(h * pr));
    this.uniforms.uPR.value = pr;
  }

  // Public controls ---------------------------------------------------------
  setFace(ndcX, ndcY, on) {
    this.uniforms.uFace.value.set(ndcX, ndcY);
    this.uniforms.uFaceOn.value = on ? 1 : 0;
  }
  setShare(yaw, pitch) { this.share.yaw = yaw; this.share.pitch = pitch; }
  feedEnergy(e) { this.energyFed = e; this._fedAt = performance.now(); }
  setWarm(v) { this.warm = clamp(v, 0, 1); }
  setConverge(on) { this.convergeT = on ? 1 : 0; }
  sendWave(durationS = 1.2, amp = 0.35) {
    this.wave = { t0: performance.now() / 1000, dur: durationS, amp };
  }
  get faceCenter() { return this.uniforms.uFace.value; }

  _faceRho(u, v) {
    const f = this.uniforms.uFace.value;
    return Math.hypot((u - f.x) / FACE_R[0], (v - f.y) / FACE_R[1]);
  }

  _spawn(now) {
    const E = this.edges;
    for (let k = 0; k < 16; k++) {
      const e = E[(Math.random() * E.length) | 0];
      const dir = Math.random() < 0.5;
      const s0 = this.somas[dir ? e.a : e.b];
      const s1 = this.somas[dir ? e.b : e.a];
      if (Math.abs(s0.u - s1.u) > 0.6 || Math.abs(s0.v - s1.v) > 0.6) continue;
      if (Math.abs(s0.u) > 1 || Math.abs(s0.v) > 1) continue;
      if (this.uniforms.uFaceOn.value > 0.5 && this._faceRho(s0.u, s0.v) < 1.05) { this.stats.blockedFace++; continue; }
      this.pulses.push({ e, dir, t0: now, dur: rand(2.5, 4) });
      this.stats.spawned.push(now);
      if (this.stats.spawned.length > 400) this.stats.spawned.shift();
      return;
    }
  }

  update(dt, now) {
    const reduced = motion.reduced;
    const W = this.W, H = this.H, aspect = W / H;
    const th = Math.tan((VFOV * Math.PI) / 360);
    const hHalf = Math.atan(th * aspect);
    const m = this.mouse;
    m.x += (m.tx - m.x) * Math.min(1, dt * 2.5);
    m.y += (m.ty - m.y) * Math.min(1, dt * 2.5);
    this.converge += (this.convergeT - this.converge) * Math.min(1, dt * 1.2);

    // Energy: fed by the webcam each frame (already smoothed over 250 ms); decays if the feed stops.
    if (this._fedAt && performance.now() - this._fedAt < 200) this.energy = this.energyFed;
    else this.energy *= Math.exp(-dt / 0.25);
    const col = this.uniforms.uColor.value;
    col.copy(ACCENT).lerp(WARM, 0.06 * this.warm);

    if (!reduced) for (let b = 0; b < 3; b++) this.rot[b] += (dt * ROT_RATE * BANDS[b].speed) / hHalf;

    const fc = this.uniforms.uFace.value;
    const conv = this.converge;
    const somas = this.somas;
    const sPos = this.sPos, sAlpha = this.sAlpha;
    const halfW = W / 2, halfH = H / 2;
    for (let i = 0; i < somas.length; i++) {
      const s = somas[i];
      const B = BANDS[s.b];
      const drift = reduced ? 0 : 1;
      let u = s.u0 + this.rot[s.b] + drift * (s.ampPx / halfW) * Math.sin(now * s.w1 + s.p1)
        + (this.share.yaw / hHalf) * lerp(0.6, 1.0, B.par) + (m.x * 12 * B.par) / halfW;
      let v = s.v0 + drift * (s.ampPx / halfH) * Math.cos(now * s.w2 + s.p2)
        + (this.share.pitch / ((VFOV * Math.PI) / 360)) * lerp(0.6, 1.0, B.par) - (m.y * 12 * B.par) / halfH;
      u = wrap(u, UW); v = wrap(v, UW);
      if (conv > 0.001) {
        u = fc.x + (u - fc.x) * (1 - 0.14 * conv);
        v = fc.y + (v - fc.y) * (1 - 0.14 * conv);
      }
      s.u = u; s.v = v;
      const z = B.z + s.dz;
      s.x = u * z * th * aspect; s.y = v * z * th; s.z = -z;
      sPos[i * 3] = s.x; sPos[i * 3 + 1] = s.y; sPos[i * 3 + 2] = s.z;
      s.flare *= Math.exp(-dt / 1.2);
      const breath = reduced ? 1 : 1 + 0.08 * Math.sin((now * 2 * Math.PI) / s.breathT + s.breathP);
      const edgeFade = clamp((UW - Math.abs(u)) / 0.1, 0, 1) * clamp((UW - Math.abs(v)) / 0.1, 0, 1);
      sAlpha[i] = (s.a * breath + s.flare * 0.3) * edgeFade;
    }
    this.sGeo.attributes.position.needsUpdate = true;
    this.sGeo.attributes.aAlpha.needsUpdate = true;

    // Dendrites: quadratic curves with a sideways bow and a little depth lift.
    const lPos = this.lPos, lAlpha = this.lAlpha;
    let k = 0;
    for (let ei = 0; ei < this.edges.length; ei++) {
      const e = this.edges[ei];
      const A = somas[e.a], Bs = somas[e.b];
      const broken = Math.abs(A.u - Bs.u) > 0.6 || Math.abs(A.v - Bs.v) > 0.6;
      const dx = Bs.x - A.x, dy = Bs.y - A.y;
      const cx = (A.x + Bs.x) / 2 - dy * e.bow, cy = (A.y + Bs.y) / 2 + dx * e.bow, cz = (A.z + Bs.z) / 2 + e.lift;
      e.cx = cx; e.cy = cy; e.cz = cz; e.broken = broken;
      const fade = broken ? 0 : e.alpha * Math.min(sAlpha[e.a] / (A.a || 1), sAlpha[e.b] / (Bs.a || 1), 1.2);
      let px = A.x, py = A.y, pz = A.z;
      for (let sgi = 1; sgi <= SEG; sgi++) {
        const t = sgi / SEG, it = 1 - t;
        const qx = it * it * A.x + 2 * it * t * cx + t * t * Bs.x;
        const qy = it * it * A.y + 2 * it * t * cy + t * t * Bs.y;
        const qz = it * it * A.z + 2 * it * t * cz + t * t * Bs.z;
        lPos[k * 3] = px; lPos[k * 3 + 1] = py; lPos[k * 3 + 2] = pz; lAlpha[k] = fade; k++;
        lPos[k * 3] = qx; lPos[k * 3 + 1] = qy; lPos[k * 3 + 2] = qz; lAlpha[k] = fade; k++;
        px = qx; py = qy; pz = qz;
      }
    }
    this.lGeo.attributes.position.needsUpdate = true;
    this.lGeo.attributes.aAlpha.needsUpdate = true;

    // Pulses: Poisson spawning; 0.3/s idle (spec cap 0.5/s) up to 2.5/s with webcam energy; 0.1/s for reduced motion.
    const eNorm = clamp(this.energy / 0.25, 0, 1);
    const rate = reduced ? 0.1 : (0.3 + 2.2 * eNorm) * (1 + 0.5 * conv);
    if (this.uniforms.uGlobal.value > 0.2 && Math.random() < rate * dt && this.pulses.length < MAX_PULSES) this._spawn(now);
    const pPos = this.pPos, pAlpha = this.pAlpha, pSize = this.pSize;
    for (let i = this.pulses.length - 1; i >= 0; i--) {
      const p = this.pulses[i];
      const s = (now - p.t0) / p.dur;
      if (s >= 1 || p.e.broken) {
        if (s >= 1) somas[p.dir ? p.e.b : p.e.a].flare = 1;
        this.pulses.splice(i, 1);
      }
    }
    for (let i = 0; i < MAX_PULSES; i++) {
      const p = this.pulses[i];
      if (!p) { pAlpha[i] = 0; continue; }
      const e = p.e;
      const A = somas[e.a], Bs = somas[e.b];
      const s = clamp((now - p.t0) / p.dur, 0, 1);
      const t = p.dir ? s : 1 - s, it = 1 - t;
      pPos[i * 3] = it * it * A.x + 2 * it * t * e.cx + t * t * Bs.x;
      pPos[i * 3 + 1] = it * it * A.y + 2 * it * t * e.cy + t * t * Bs.y;
      pPos[i * 3 + 2] = it * it * A.z + 2 * it * t * e.cz + t * t * Bs.z;
      pAlpha[i] = 0.45 * Math.pow(Math.sin(Math.PI * s), 0.8) / Math.max(0.3, Math.exp(-Math.pow(0.12 * BANDS[A.b].z, 2)));
      pSize[i] = BANDS[A.b].pulse;
    }
    this.pGeo.attributes.position.needsUpdate = true;
    this.pGeo.attributes.aAlpha.needsUpdate = true;
    this.pGeo.attributes.aSize.needsUpdate = true;

    // Radial wave from behind the head.
    if (this.wave) {
      const w = this.wave;
      const s = (now - w.t0) / w.dur;
      if (s >= 1) { this.wave = null; this.uniforms.uWaveAmp.value = 0; }
      else {
        this.uniforms.uWaveR.value = lerp(0.3, 2.8, 1 - Math.pow(1 - s, 2));
        this.uniforms.uWaveAmp.value = w.amp * (1 - s) * (reduced ? 0.4 : 1);
      }
    }
  }

  render(renderer) {
    renderer.setRenderTarget(this.rt);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, false, false);
    renderer.render(this.scene, this.camera);
    renderer.setRenderTarget(null);
  }

  pulseRate(windowS = 20) {
    const now = performance.now() / 1000;
    return this.stats.spawned.filter((t) => now - t < windowS).length / windowS;
  }
}
