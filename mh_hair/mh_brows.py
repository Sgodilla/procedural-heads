"""Strand eyebrows on a MetaHuman head. chargen mh_hair, 2026-11-10.

The brow region is defined once on the shared topology (mh_topology.BROW_ROW*_UV: the UV places of the rig's two brow
joint rows), so the same call grows brows in the same anatomical place on every MetaHuman. Sizes are in millimetres on
the character's own surface. Each hair is bound to the skin triangle under its root (mh_topology.bind_strands) and is
rebuilt rigidly in that triangle's frame for every expression, so the brows travel and turn with the skin when the rig
raises, lowers or knits them.

  P, radius, rec = grow(topo, V, params)                       # numpy only: strands (S, K, 3), radii (S, K)
  obj, bind, rec = build(head_obj_world_verts, topo, params)   # Blender: curves object + binding
  update(obj, bind, V_posed)                                   # after head.pose(...)

Tool parameters (BROW_DEFAULTS; all JSON):
  density_cm2      hairs per cm2 in the full part of the band (count overrides it: hairs per brow)
  thickness_mm     band height at the head (medial end), at the arch (60 % along) and at the tail end
  length_mm        [min, max] hair length in the body of the brow; head_length / tail_length scale it at the ends
  shape            {row_blend, row_blend_tail, start, end, raise_mm, arch_mm, tail_drop_mm}: where the spine runs
                   (mh_topology.brow_spine): start / end trim or extend the brow, raise / arch / tail_drop move it
  edge_soft        share of the half height over which the density fades (upper edge; the lower edge fades over
                   edge_soft_lower, real brows are crisper below); head_fade: share of the length over which the
                   medial end thins out (0 = a blunt block)
  angle_deg        growth direction against the spine (0 = toward the tail, 90 = straight up): 'head' at the medial
                   end, 'lower' / 'upper' for the lower and the upper edge of the body (they converge), 'tail'
  angle_jitter_deg, lift_deg (angle off the skin at the root), lay_down (how fast the hair bends back to the skin)
  root_um, tip_um, radius_jitter      hair radius at the root and the tip (micrometres)
  stray            {'share', 'spread_mm'}: a few hairs outside the band (the fuzzy outline of a real brow)
  skin_tint        {'strength', 'radius_mm', 'full', 'spec_cut'}: the skin under the brow darkened toward the hair colour
                   by the local root count (skin_weights; wired by mh_scalp.apply with its own attribute): real brow skin
                   is shaded by the hairs and dotted with follicles, strands alone on clean skin look plucked
  colour           h1/groom.py's colour block; melanin / redness default to the hair's
  seed
"""
import math

import numpy as np

import mh_topology as mt

BROW_DEFAULTS = {
    'seed': 0, 'density_cm2': 240.0, 'count': None,
    'thickness_mm': [8.5, 7.5, 2.5], 'length_mm': [6.5, 11.5], 'head_length': 0.8, 'tail_length': 0.75,
    'shape': {'row_blend': 0.12, 'row_blend_tail': 0.3, 'start': 0.36, 'end': 4.25, 'raise_mm': 0.0, 'arch_mm': 0.0,
              'tail_drop_mm': 0.0, 'points': 33},
    'edge_soft': 0.6, 'edge_soft_lower': 0.35, 'head_fade': 0.16,
    'angle_deg': {'head': 80.0, 'lower': 32.0, 'upper': -24.0, 'tail': -8.0},
    'angle_jitter_deg': 9.0, 'lift_deg': 14.0, 'lay_down': 0.5, 'points': 7,
    'root_um': 36.0, 'tip_um': 8.0, 'radius_jitter': 0.2,
    'stray': {'share': 0.07, 'spread_mm': 2.2},
    'skin_tint': {'strength': 0.25, 'radius_mm': 2.2, 'full': 25, 'spec_cut': 0.5},
    'colour': {'melanin': 0.95, 'redness': 0.25, 'colour_map': 'note_v4', 'model': 'CHIANG', 'roughness': 0.36,
               'radial_roughness': 0.42, 'conc_sigma': 0.25, 'random_roughness': 0.15, 'tip_bleach': 0.1,
               'gradient': [0.3, 1.0]},
}
OBJ = 'MHHair_brows'
MAT = 'MHHair_brows_mat'


def _merge(params):
    p = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BROW_DEFAULTS.items()}
    for k, v in (params or {}).items():
        if isinstance(v, dict) and isinstance(p.get(k), dict):
            p[k].update(v)
        else:
            p[k] = v
    return p


def _spine(topo, V, side, shape):
    """Spine with the tail lifted toward the upper joint row (row_blend -> row_blend_tail along the brow)."""
    s0 = dict(shape)
    X, up, n = topo.brow_spine(V, side, s0)
    rbt = shape.get('row_blend_tail')
    if rbt is not None and abs(float(rbt) - float(shape['row_blend'])) > 1e-9:
        Xu, _, _ = topo.brow_spine(V, side, dict(s0, row_blend=float(shape['row_blend']) + 1.0))   # one full row up
        s = np.linspace(0, 1, len(X))[:, None]
        w = (float(rbt) - float(shape['row_blend'])) * s ** 1.5
        X = X + w * (Xu - X)
        ti, _, q, _ = mt.closest_on_mesh(X, V, topo.T)
        X = q
        _, _, n = mt.tri_frames(V, topo.T[ti])
        tan = mt._unit(np.gradient(X, axis=0))
        up = np.cross(n, tan)
        up = mt._unit(np.where(up[:, 2:3] < 0, -up, up))
    return X, up, n


def grow(topo, V, params=None):
    """Both brows as strands. Returns (P (S, K, 3) world, radius (S, K), meta {'side', 's', 't'}, record)."""
    p = _merge(params)
    V = np.asarray(V, np.float64)
    rng = np.random.default_rng([int(p['seed']), 1717])
    K = int(p['points'])
    th = [float(x) * 1e-3 for x in p['thickness_mm']]
    ang = p['angle_deg']
    out_P, out_r, out_side, out_s, out_t = [], [], [], [], []
    rec = {'params': p, 'sides': {}}
    ctr = np.asarray(topo.frame(V)['centre'], np.float64)      # a point well inside the head: orients normals outward
    Cen = V[topo.T].mean(1)
    for side in ('L', 'R'):
        X, up, nrm = _spine(topo, V, side, p['shape'])
        cand = np.nonzero(((Cen > X.min(0) - 0.02) & (Cen < X.max(0) + 0.02)).all(1))[0]   # skin near this brow
        seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
        cum = np.r_[0.0, np.cumsum(seg)]
        Ls = float(cum[-1])
        su = cum / Ls

        def half(s):
            h = 0.5 * np.interp(s, [0.0, 0.6, 1.0], th)
            return h * np.sqrt(np.clip(s / 0.05, 0, 1)) * np.sqrt(np.clip((1 - s) / 0.04, 0.05, 1))

        sg = np.linspace(0, 1, 400)
        hh = 2 * half(sg)
        area = float(((hh[1:] + hh[:-1]) * 0.5 * np.diff(sg)).sum() * Ls)
        n_main = int(p['count']) if p.get('count') else int(round(float(p['density_cm2']) * area * 1e4))
        n_stray = int(round(n_main * float(p['stray'].get('share', 0.0))))
        hmax = float(half(sg).max())
        roots_s, roots_t, stray = [], [], []
        while len(roots_s) < n_main:
            m = 4 * (n_main - len(roots_s)) + 64
            s = rng.random(m)
            t = rng.uniform(-1, 1, m)
            acc = rng.random(m) < half(s) / hmax                     # area-uniform in the band
            soft = np.where(t > 0, float(p['edge_soft']), float(p['edge_soft_lower']))
            edge = 1.0 - 0.9 * mt_smooth(1.0 - soft, 1.0, np.abs(t))  # density fades toward the outline
            hf_ = float(p.get('head_fade', 0.0))
            if hf_ > 0:                                               # the medial end starts sparse, not as a block
                edge = edge * (0.3 + 0.7 * mt_smooth(0.0, hf_, s))
            acc &= rng.random(m) < edge
            roots_s += s[acc].tolist()
            roots_t += t[acc].tolist()
        roots_s, roots_t = np.array(roots_s[:n_main]), np.array(roots_t[:n_main])
        stray = np.zeros(n_main, bool)
        if n_stray:
            s2 = rng.uniform(0.02, 0.98, n_stray)
            sp = float(p['stray'].get('spread_mm', 2.0)) * 1e-3
            t2 = np.sign(rng.uniform(-0.6, 1.0, n_stray)) * (1.0 + rng.random(n_stray) * sp / np.maximum(half(s2), 1e-4))
            roots_s, roots_t = np.r_[roots_s, s2], np.r_[roots_t, t2]
            stray = np.r_[stray, np.ones(n_stray, bool)]
        S = len(roots_s)
        c0 = np.stack([np.interp(roots_s, su, X[:, k]) for k in range(3)], 1)
        u0 = mt._unit(np.stack([np.interp(roots_s, su, up[:, k]) for k in range(3)], 1))
        tan = mt._unit(np.gradient(X, axis=0))
        lat0 = mt._unit(np.stack([np.interp(roots_s, su, tan[:, k]) for k in range(3)], 1))
        root = c0 + u0 * (roots_t * half(roots_s))[:, None]
        tri, w, q, _ = mt.closest_on_mesh(root, V, topo.T, cand=cand)
        _, _, n = mt.tri_frames(V, topo.T[tri])
        n = np.where((n * (q - ctr[None])).sum(1, keepdims=True) < 0, -n, n)      # outward
        lat = mt._unit(lat0 - (lat0 * n).sum(1, keepdims=True) * n)
        upv = mt._unit(u0 - (u0 * n).sum(1, keepdims=True) * n)
        # growth angle against the spine: head zone -> body (lower / upper edge converge) -> tail
        tt = 0.5 * (np.clip(roots_t, -1, 1) + 1.0)                    # 0 = lower edge, 1 = upper edge
        body = float(ang['lower']) + (float(ang['upper']) - float(ang['lower'])) * tt
        wh = 1.0 - mt_smooth(0.06, 0.26, roots_s)
        wt = mt_smooth(0.72, 0.95, roots_s)
        a = body * (1 - wh) * (1 - wt) + float(ang['head']) * wh + float(ang['tail']) * wt * (1 - wh)
        a = a + (12.0 * (0.5 - tt)) * wh                              # the head fans: lower hairs lean lateral
        a = np.radians(a + rng.normal(0, float(p['angle_jitter_deg']), S) * np.where(stray, 1.8, 1.0))
        d = np.cos(a)[:, None] * lat + np.sin(a)[:, None] * upv
        lo, hi = [float(x) * 1e-3 for x in p['length_mm']]
        zone = 1.0 - (1 - float(p['head_length'])) * wh - (1 - float(p['tail_length'])) * wt
        L = rng.uniform(lo, hi, S) * zone * (1.0 - 0.22 * np.abs(np.clip(roots_t, -1, 1))) * np.where(stray, 0.7, 1.0)
        lift = math.radians(float(p['lift_deg']))
        d = mt._unit(d * math.cos(lift) + n * math.sin(lift))
        pts = np.empty((S, K, 3))
        pts[:, 0] = q + n * 5e-5
        cur = pts[:, 0].copy()
        lay = float(p['lay_down']) * math.sin(lift) * 2.0 / (K - 1)
        bend = rng.normal(0, 0.05, S)[:, None] * np.cross(n, d)       # a slight sideways curve, per hair
        for k in range(1, K):
            d = mt._unit(d - lay * n + bend / (K - 1))
            cur = cur + d * (L / (K - 1))[:, None]
            pts[:, k] = cur
        # keep every point just above the skin (the hair lies on it, it never dips in)
        flat = pts[:, 1:].reshape(-1, 3)
        ti2, w2, q2, d2 = mt.closest_on_mesh(flat, V, topo.T, k=6, cand=cand)
        _, _, n2 = mt.tri_frames(V, topo.T[ti2])
        n2 = np.where((n2 * (q2 - ctr[None])).sum(1, keepdims=True) < 0, -n2, n2)
        hgt = ((flat - q2) * n2).sum(1)
        low = hgt < 1.2e-4
        flat[low] = flat[low] + n2[low] * (1.2e-4 - hgt[low])[:, None]
        pts[:, 1:] = flat.reshape(S, K - 1, 3)
        r0 = float(p['root_um']) * 1e-6 * (1 + float(p['radius_jitter']) * rng.standard_normal(S).clip(-2, 2))
        r0 = r0 * np.where(stray, 0.7, 1.0)
        prof = np.linspace(1.0, 0.0, K) ** 0.8
        rad = float(p['tip_um']) * 1e-6 + (r0[:, None] - float(p['tip_um']) * 1e-6) * prof[None]
        out_P.append(pts)
        out_r.append(rad)
        out_side += [side] * S
        out_s.append(roots_s)
        out_t.append(roots_t)
        rec['sides'][side] = {'hairs': int(S), 'stray': int(stray.sum()), 'spine_length_mm': round(Ls * 1e3, 1),
                              'band_area_cm2': round(area * 1e4, 3),
                              'spine_start': [round(float(x), 4) for x in X[0]], 'spine_end': [round(float(x), 4) for x in X[-1]],
                              'spine_top_z': round(float(X[:, 2].max()), 4),
                              'length_mm_p10_50_90': [round(1e3 * float(x), 2) for x in np.percentile(L, [10, 50, 90])],
                              'points_lifted_above_skin': int(low.sum())}
    P = np.concatenate(out_P)
    meta = {'side': np.array(out_side), 's': np.concatenate(out_s), 't': np.concatenate(out_t)}
    rec['hairs'] = int(len(P))
    return P, np.concatenate(out_r).astype(np.float32), meta, rec


def mt_smooth(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0 + 1e-300), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def build(topo, V, params=None, scene=None, name=OBJ):
    """Grow the brows on the NEUTRAL head, bind them, make the curves object and its material (inside Blender).
    Returns (object, binding, record)."""
    import time
    import mh_strands as ms
    t0 = time.time()
    p = _merge(params)
    P, rad, meta, rec = grow(topo, V, p)
    bind = mt.bind_strands(P, V, topo.T)
    obj = ms.make_curves(name, P=P, radius=rad, scene=scene)
    rec['pigment'] = ms.hair_material(obj, p['colour'], MAT if name == OBJ else name + '_mat', seed=int(p['seed']) + 3)
    rec['seconds'] = round(time.time() - t0, 2)
    return obj, bind, rec


def update(obj, bind, V_posed):
    """Brows on the posed head: every hair rebuilt in its root triangle's frame. Returns the root displacement stats."""
    import mh_strands as ms
    P = mt.pose_strands(bind, V_posed, rigid=True)
    ms.set_positions(obj, P)
    return P


def skin_weights(topo, V, roots, params=None):
    """Per-vertex weight of the skin tint under the brows: strength x min(1, n / full), n = brow roots within
    radius_mm of the vertex on the neutral head. Returns (w (nv,) float32, record)."""
    st = dict(BROW_DEFAULTS['skin_tint'], **(params or {}))
    V = np.asarray(V, np.float64)
    R = np.asarray(roots, np.float64)
    r = float(st['radius_mm']) * 1e-3
    lo, hi = R.min(0) - r, R.max(0) + r
    ids = np.nonzero(topo.outer & ((V > lo) & (V < hi)).all(1))[0]
    w = np.zeros(len(V), np.float32)
    if len(ids):
        d2 = ((V[ids][:, None, :] - R[None, :, :]) ** 2).sum(-1)
        n = (d2 < r * r).sum(1)
        w[ids] = (float(st['strength']) * np.minimum(1.0, n / float(st['full']))).astype(np.float32)
    return w, {'params': st, 'verts_tinted': int((w > 0.01).sum()), 'w_max': round(float(w.max()), 3)}
