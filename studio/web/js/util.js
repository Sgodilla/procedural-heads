// Small shared helpers: DOM, easing, tweening, reduced motion, binary fetch.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, t) => a + (b - a) * t;
export const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

// Easing from the spec: out-expo (.16,1,.3,1) for entering, in-out (.65,0,.35,1) for camera and sweeps,
// out-quad for hover. These are close analytic stand-ins for the CSS beziers.
export const ease = {
  linear: (t) => t,
  outExpo: (t) => (t >= 1 ? 1 : 1 - Math.pow(2, -10 * t)),
  inOut: (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2),
  outQuad: (t) => 1 - (1 - t) * (1 - t),
};

const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
export const motion = { reduced: mq.matches };
mq.addEventListener('change', (e) => { motion.reduced = e.matches; });

// rAF tween. Resolves when done. Returns a promise with .cancel().
export function tween(durationMs, onUpdate, easeFn = ease.inOut) {
  let raf = 0;
  let cancelled = false;
  const p = new Promise((resolve) => {
    if (durationMs <= 0 || motion.reduced) { onUpdate(1, 1); resolve(); return; }
    const t0 = performance.now();
    const step = (now) => {
      if (cancelled) { resolve(); return; }
      const t = clamp((now - t0) / durationMs, 0, 1);
      onUpdate(easeFn(t), t);
      if (t < 1) raf = requestAnimationFrame(step); else resolve();
    };
    raf = requestAnimationFrame(step);
  });
  p.cancel = () => { cancelled = true; cancelAnimationFrame(raf); };
  return p;
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

export function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// Server packs binaries as: uint32 header length, JSON header, raw data.
export function parsePackedBinary(buf) {
  const dv = new DataView(buf);
  const hdrLen = dv.getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hdrLen)));
  return { meta, dataOffset: 4 + hdrLen, buffer: buf };
}

export async function fetchBinary(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} on ${url}`);
  return parsePackedBinary(await res.arrayBuffer());
}

// Radio-group behaviour for [role=radiogroup] containers of [role=radio] buttons:
// click selects, arrow keys move selection, roving tabindex.
export function radioGroup(container, onChange) {
  const items = () => $$('[role="radio"]', container);
  const select = (btn, fire = true) => {
    items().forEach((b) => {
      const on = b === btn;
      b.setAttribute('aria-checked', on ? 'true' : 'false');
      b.tabIndex = on ? 0 : -1;
    });
    if (fire) onChange(btn.dataset.v ?? btn.dataset.preset ?? btn.dataset.metric, btn);
  };
  items().forEach((b) => {
    b.tabIndex = b.getAttribute('aria-checked') === 'true' ? 0 : -1;
    b.addEventListener('click', () => { if (container.getAttribute('aria-disabled') !== 'true') select(b); });
  });
  container.addEventListener('keydown', (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(e.key)) return;
    if (container.getAttribute('aria-disabled') === 'true') return;
    const list = items();
    const i = list.indexOf(document.activeElement);
    if (i < 0) return;
    e.preventDefault();
    let j = i;
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') j = (i + 1) % list.length;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') j = (i - 1 + list.length) % list.length;
    if (e.key === 'Home') j = 0;
    if (e.key === 'End') j = list.length - 1;
    list[j].focus();
    select(list[j]);
  });
  return {
    set(value, fire = false) {
      const b = items().find((x) => (x.dataset.v ?? x.dataset.preset ?? x.dataset.metric) === value);
      if (b) select(b, fire);
    },
  };
}

// Keep the native range fill (--v) in sync with its value.
export function syncRange(input) {
  const upd = () => {
    const min = Number(input.min || 0), max = Number(input.max || 100);
    input.style.setProperty('--v', `${((Number(input.value) - min) / (max - min || 1)) * 100}%`);
  };
  input.addEventListener('input', upd);
  upd();
  return upd;
}
