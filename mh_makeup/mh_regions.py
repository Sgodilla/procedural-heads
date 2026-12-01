"""Makeup regions of the MetaHuman head, defined ONCE on the shared topology and UV layout. chargen mh_makeup,
2026-11-10. Pure numpy (no Blender, no image library).

Every MetaHuman head has the same faces and the same UV layout (mh_hair/mh_topology.py), so a region drawn in UV
space is the same anatomical place on every character, and it rides the skin through every expression. Three kinds of
definition are used here, in this order of preference:

  1. topology rings. The outer skin's UV island has three holes: the mouth and the two eyes (each a thin slit in UV).
     The n-th ring of vertices around a hole is an edge loop of the mesh, the same loop on every head:
       mouth ring  5     the line where the closed lips meet (rings 0-4 are the wet inner lip)
       mouth ring 16     the vermilion border, cupid's bow included (checked on eight heads' base colour maps)
       eye ring 0-5      the lid margin (the wet rim / waterline); upper ring 6.5 and lower ring 5.4 = the lash lines
                         (upper: where the DNA's lash cards are rooted; lower: set from renders, see LASH_RING_LO)
       upper ring 13     the lid crease (the rig's FACIAL_*_EyelidUpperFurrow joints sit on rings 12-14)
     Ring numbers are turned into millimetres from the lid margin / lip opening with tables measured on one head
     (EYE_UP_MM ...), so liner thickness, lid height and so on are given in mm. They are nominal mm: a head with a
     larger eye gets a proportionally larger region, which is what makeup does.
  2. rig landmarks. UV positions of rig joints (the nearest skin point of the joint, as mh_topology does for brows
     and hairline): cheek, cheekbone, nose, temple, jaw, chin, under-eye; a few points placed between joints by hand.
  3. the brow spine of mh_topology (the rig's two brow joint rows), shared with the strand brows of mh_hair/mh_brows.

  atlas = Atlas(topo, res=2048)                 # topo = mh_topology.Topology (from a head object, or a dump)
  m = atlas.mask('liner_upper', thickness_mm=1.2, wing_mm=6)      # (res, res) float32 in 0..1, row 0 = v 0
  atlas.names()                                 # every region with its parameters and defaults
  atlas.points_world(V)                         # the landmark points on one character (for checks)

Conventions: u > 0.5 is the subject's left; every region is defined on the left half and mirrored. Image row 0 is
v = 0 (Blender's pixel order). Sizes in UV use MM_U / MM_V (mm per UV unit on the face, across and up).

Read-off and drawn numbers. Every number read off a MetaHuman head (MM_U, MM_V, the slit positions MOUTH_V / EYE_V /
EYE_U, the ring-to-mm tables, the landmarks LMK) and every UV value drawn by hand on its layout (the windows WIN, the
face outline FACE_POLY_DRAWN, the jaw line JAW_LINE_DRAWN, the places of the face regions and the small offsets from
the eye corners, PLACES) lives in mh_anchor_uv_v1.json, not here: mh_hair/build_mh_anchors.py builds it from your own
MetaHuman export (the drawn sets from its --drawn file) and mh_topology.anchor_set() reads it ($CHARGEN_MH_ANCHORS).
They are loaded on first use (_load()); without the file every use refuses with a "not built" message. Where a drawn
line or place passes through a read-off point it names it instead of copying its numbers.
"""
import hashlib
import json

import numpy as np

# lash lines. Upper: where the upper lash cards are rooted (their roots sit on rings 5-8). Lower: 5.4, set from renders:
# the lower cards leave the lid margin and lie back on the skin, so their nearest-skin points (ring 7.3) are below the
# visible lash line; a liner drawn there left a strip of bare skin under the lashes (first parameter sheet)
LASH_RING_UP, LASH_RING_LO = 6.5, 5.4
CREASE_RING = 13.0
LIP_BORDER_RING, LIP_CONTACT_RING = 16.0, 5.0
RING_MAX = 32
WIN_NAMES = ('mouth', 'eye_L', 'eye_R', 'brow', 'face')   # the UV windows (u0, u1, v0, v1) regions are drawn in
# FACE_POLY_DRAWN: outline of the made-up face (left half): hairline (mh_topology.HAIRLINE_UV), in front of the ear, jaw
# edge, chin; JAW_LINE_DRAWN: the jaw edge. A string names a read-off point: 'hairline:<name>' or 'lmk:<name>';
# ('u:lmk:<name>', v) takes that point's u only. Both come from the anchor file (MAKEUP_DRAWN_UV), as PLACES does.
READ_OFF = ('MM_U', 'MM_V', 'MOUTH_V', 'EYE_V', 'EYE_U', 'EYE_UP_MM', 'EYE_LO_MM', 'LIP_UP_MM', 'LIP_LO_MM', 'LMK',
            'FACE_POLY', 'JAW_LINE', 'DEFINITION', 'WIN', 'FACE_POLY_DRAWN', 'JAW_LINE_DRAWN', 'PLACES')
# the lines of MAKEUP_DRAWN_UV (lists of points); face_poly and jaw_line are FACE_POLY_DRAWN and JAW_LINE_DRAWN, every
# other name is in PLACES: a point, a line, a (low, high) range, a (du, dv) offset or a du number
LINES = ('face_poly', 'jaw_line', 'nose_bridge', 'nose_sides', 'cheek_hollow', 'bronzer_cheek')


def _resolve(points, hairline, lmk):
    def one(p):
        if isinstance(p, str):
            kind, name = p.split(':', 1)
            return hairline[name] if kind == 'hairline' else lmk[name]
        if isinstance(p[0], str):
            return (lmk[p[0].split(':', 2)[2]][0], p[1])
        return tuple(p)
    return tuple(one(p) for p in points)


def _item(p):
    """One drawn value in this module's types: a name (str), ('u:lmk:<name>', v), a tuple of floats, or a float."""
    if isinstance(p, (str, int, float)):
        return p if isinstance(p, str) else float(p)
    return (p[0], float(p[1])) if isinstance(p[0], str) else tuple(float(x) for x in p)


def _drawn(name, v):
    """A MAKEUP_DRAWN_UV value: a tuple of items for a line (LINES), else one item."""
    return tuple(_item(p) for p in v) if name in LINES else _item(v)


def _topology():
    try:
        import mh_topology
    except ImportError:                                  # mh_hair is not on sys.path: it sits beside this folder
        import os
        import sys
        sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mh_hair'))
        import mh_topology
    return mh_topology


def _load():
    """Put the read-off and drawn numbers into this module's names on first use (from mh_topology.anchor_set)."""
    if 'LMK' in globals():
        return
    mt = _topology()
    sc = mt.anchor_set('MAKEUP_SCALARS')
    mm = mt.anchor_set('MAKEUP_RING_MM')
    lmk = {k: (float(u), float(v)) for k, (u, v) in mt.anchor_set('MAKEUP_LMK').items()}
    hairline = {n: (u, v) for n, u, v in mt._anchor('HAIRLINE_UV')}
    win = mt.anchor_set('MAKEUP_WIN_UV')
    drawn = {k: _drawn(k, v) for k, v in mt.anchor_set('MAKEUP_DRAWN_UV').items()}
    face, jaw = drawn.pop('face_poly'), drawn.pop('jaw_line')
    places = {k: v if isinstance(v, float) else _resolve(v, hairline, lmk) if k in LINES
              else _resolve((v,), hairline, lmk)[0] for k, v in drawn.items()}
    g = {'MM_U': float(sc['MM_U']), 'MM_V': float(sc['MM_V']), 'MOUTH_V': float(sc['MOUTH_V']),
         'EYE_V': float(sc['EYE_V']), 'EYE_U': tuple(float(x) for x in sc['EYE_U']),
         'EYE_UP_MM': tuple(float(x) for x in mm['EYE_UP_MM']), 'EYE_LO_MM': tuple(float(x) for x in mm['EYE_LO_MM']),
         'LIP_UP_MM': tuple(float(x) for x in mm['LIP_UP_MM']), 'LIP_LO_MM': tuple(float(x) for x in mm['LIP_LO_MM']),
         'FACE_POLY': _resolve(face, hairline, lmk), 'JAW_LINE': _resolve(jaw, hairline, lmk)}
    g.update({'WIN': {k: tuple(float(x) for x in win[k]) for k in WIN_NAMES}, 'FACE_POLY_DRAWN': face,
              'JAW_LINE_DRAWN': jaw, 'PLACES': places})
    # a short hash of every constant: part of the name of cached mask images, so a changed definition is never served
    # from an old cache (a change to the region FUNCTIONS below or to PLACES still needs the cache folder emptied by
    # hand: the hash input is the one the cache names were made with)
    g['DEFINITION'] = hashlib.sha1(repr((g['MM_U'], g['MM_V'], g['MOUTH_V'], g['EYE_V'], g['EYE_U'], g['EYE_UP_MM'],
                                         g['EYE_LO_MM'], g['LIP_UP_MM'], g['LIP_LO_MM'], LASH_RING_UP, LASH_RING_LO,
                                         CREASE_RING, LIP_BORDER_RING, LIP_CONTACT_RING, RING_MAX,
                                         sorted(g['WIN'].items()), sorted(lmk.items()), g['FACE_POLY'],
                                         g['JAW_LINE'])).encode()).hexdigest()[:8]
    g['LMK'] = lmk                                   # last: its presence marks the module as loaded
    globals().update(g)


def __getattr__(name):
    if name in READ_OFF:
        _load()
        return globals()[name]
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def smooth(e0, e1, x):
    t = np.clip((np.asarray(x, np.float32) - e0) / np.maximum(np.asarray(e1 - e0, np.float32), 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def boundary_loops(topo):
    """Ordered vertex loops round the holes of the outer-skin island: {'mouth', 'eye_L', 'eye_R', 'neck'}."""
    _load()
    Fm = topo.F[topo.main]
    E = np.concatenate([Fm[:, [0, 1]], Fm[:, [1, 2]], Fm[:, [2, 3]], Fm[:, [3, 0]]])
    key = np.minimum(E[:, 0], E[:, 1]) * (topo.nv + 1) + np.maximum(E[:, 0], E[:, 1])
    uq, cnt = np.unique(key, return_counts=True)
    b = uq[cnt == 1]
    a0, a1 = (b // (topo.nv + 1)).tolist(), (b % (topo.nv + 1)).tolist()
    adj = {}
    for x, y in zip(a0, a1):
        adj.setdefault(x, []).append(y)
        adj.setdefault(y, []).append(x)
    seen, out = set(), {}
    for s in adj:
        if s in seen:
            continue
        loop, cur, prev = [s], s, None
        seen.add(s)
        while True:
            nx = [n for n in adj[cur] if n != prev and n not in seen]
            if not nx:
                break
            prev, cur = cur, nx[0]
            loop.append(cur)
            seen.add(cur)
        c = topo.vuv[loop].mean(0)
        if c[1] < 0.1:
            name = 'neck'
        elif abs(c[0] - 0.5) < 0.05 and abs(c[1] - MOUTH_V) < 0.05:
            name = 'mouth'
        elif abs(c[1] - EYE_V) < 0.05:
            name = 'eye_L' if c[0] > 0.5 else 'eye_R'
        else:
            name = f'other_{len(out)}'
        out[name] = np.array(loop)
    return out


def vertex_rings(topo, loop, n=RING_MAX):
    """Ring number of every outer-skin vertex: edges to walk from the loop (0 on it), capped at n."""
    Fm = topo.F[topo.main]
    E = np.concatenate([Fm[:, [0, 1]], Fm[:, [1, 2]], Fm[:, [2, 3]], Fm[:, [3, 0]]])
    r = np.full(topo.nv, n, np.int32)
    r[loop] = 0
    for k in range(1, n):
        new = np.concatenate([E[r[E[:, 0]] == k - 1, 1], E[r[E[:, 1]] == k - 1, 0]])
        new = new[r[new] == n]
        if not len(new):
            break
        r[new] = k
    return r


def raster(topo, val, win, res):
    """A per-vertex value drawn into the UV window win = (u0, u1, v0, v1): float32 (h, w), NaN where the outer skin
    has no texel. Barycentric over the outer-skin triangles; pixel (x, y) is the texel centre ((x + .5) / res, ...)."""
    x0, x1 = int(np.floor(win[0] * res)), int(np.ceil(win[1] * res))
    y0, y1 = int(np.floor(win[2] * res)), int(np.ceil(win[3] * res))
    out = np.full((y1 - y0, x1 - x0), np.nan, np.float32)
    P = topo.TUV * res - 0.5
    lo, hi = P.min(1), P.max(1)
    sel = np.nonzero((hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1))[0]
    val = np.asarray(val, np.float64)
    T = topo.T
    for t in sel.tolist():
        a, b, c = P[t]
        ix0, ix1 = max(int(np.ceil(lo[t, 0])), x0), min(int(np.floor(hi[t, 0])), x1 - 1)
        iy0, iy1 = max(int(np.ceil(lo[t, 1])), y0), min(int(np.floor(hi[t, 1])), y1 - 1)
        if ix1 < ix0 or iy1 < iy0:
            continue
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-14:
            continue
        X, Y = np.meshgrid(np.arange(ix0, ix1 + 1), np.arange(iy0, iy1 + 1))
        w0 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den
        w1 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den
        w2 = 1.0 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if m.any():
            v = w0 * val[T[t, 0]] + w1 * val[T[t, 1]] + w2 * val[T[t, 2]]
            out[Y[m] - y0, X[m] - x0] = v[m]
    return out


def seg_dist(U, V, P):
    """Distance in mm (MM_U / MM_V metric) from grid points to the polyline P (k, 2), and the position along it
    (0..1 by arc length) of the nearest point."""
    _load()
    P = np.asarray(P, np.float64) * np.array([MM_U, MM_V])
    X, Y = U * MM_U, V * MM_V
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    best = np.full(U.shape, np.inf, np.float32)
    pos = np.zeros(U.shape, np.float32)
    for i in range(len(P) - 1):
        a, d = P[i], P[i + 1] - P[i]
        L2 = float(d @ d) or 1e-12
        t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / L2, 0.0, 1.0)
        dist = np.hypot(X - (a[0] + t * d[0]), Y - (a[1] + t * d[1])).astype(np.float32)
        m = dist < best
        best = np.where(m, dist, best)
        pos = np.where(m, ((cum[i] + t * seg[i]) / max(cum[-1], 1e-12)).astype(np.float32), pos)
    return best, pos


def blob(U, V, c, s_mm, power=2.0):
    """exp(-0.5 d^power) with d the distance from c in units of (s_mm[0] across, s_mm[1] up)."""
    _load()
    d2 = ((U - c[0]) * MM_U / s_mm[0]) ** 2 + ((V - c[1]) * MM_V / s_mm[1]) ** 2
    return np.exp(-0.5 * d2 ** (power / 2.0)).astype(np.float32)


def band(U, V, P, half_mm, soft_mm, taper=None):
    """1 within half_mm of the polyline P, falling to 0 over soft_mm; taper = (start, end) scales the half width
    along the line."""
    d, pos = seg_dist(U, V, P)
    h = half_mm
    if taper is not None:
        h = half_mm * (taper[0] + (taper[1] - taper[0]) * pos)
    return 1.0 - smooth(0.0, 1.0, (d - h) / max(soft_mm, 1e-6))


def upsample(a, k):
    """(h, w) -> (h k, w k), bilinear, texel centres aligned."""
    h, w = a.shape
    y = (np.arange(h * k) + 0.5) / k - 0.5
    x = (np.arange(w * k) + 0.5) / k - 0.5
    y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
    x0 = np.clip(np.floor(x).astype(int), 0, w - 2)
    fy = np.clip(y - y0, 0.0, 1.0).astype(np.float32)[:, None]
    fx = np.clip(x - x0, 0.0, 1.0).astype(np.float32)[None, :]
    r0, r1 = a[y0], a[y0 + 1]
    top = r0[:, x0] * (1 - fx) + r0[:, x0 + 1] * fx
    bot = r1[:, x0] * (1 - fx) + r1[:, x0 + 1] * fx
    return top * (1 - fy) + bot * fy


def inside_poly(U, V, poly):
    """Even-odd inside test for grid points (row by row to keep the memory small)."""
    poly = np.asarray(poly, np.float64)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    out = np.zeros(U.shape, bool)
    for i in range(len(poly)):
        if y0[i] == y1[i]:
            continue
        cond = (y0[i] > V) != (y1[i] > V)
        xi = x0[i] + (V - y0[i]) * (x1[i] - x0[i]) / (y1[i] - y0[i])
        out ^= cond & (U < xi)
    return out


class Atlas:
    """The regions as images in UV space. Head-independent: built from the shared topology only."""

    def __init__(self, topo, res=2048):
        _load()
        self.topo, self.res = topo, int(res)
        self.loops = boundary_loops(topo)
        for k in ('mouth', 'eye_L', 'eye_R'):
            if k not in self.loops:
                raise RuntimeError(f'outer-skin island has no {k} hole: not the MetaHuman head layout')
        self.rings = {k: vertex_rings(topo, self.loops[k]) for k in ('mouth', 'eye_L', 'eye_R')}
        self._f, self._cache = {}, {}

    # ------------------------------------------------------------------------------------------ grids and fields
    def grid(self, win):
        """(U, V, y0, x0) of the texel centres in a window."""
        r = self.res
        x0, x1 = int(np.floor(win[0] * r)), int(np.ceil(win[1] * r))
        y0, y1 = int(np.floor(win[2] * r)), int(np.ceil(win[3] * r))
        U, V = np.meshgrid(((np.arange(x0, x1) + 0.5) / r).astype(np.float32), ((np.arange(y0, y1) + 0.5) / r).astype(np.float32))
        return U, V, y0, x0

    def field(self, key):
        """Ring field of 'mouth', 'eye_L' or 'eye_R' in its window (float32; texels off the skin take ring 0)."""
        if key not in self._f:
            f = raster(self.topo, self.rings[key].astype(np.float64), WIN[key], self.res)
            self._f[key] = np.nan_to_num(f, nan=0.0)
        return self._f[key]

    def eye(self, side):
        """Coordinates round one eye, in the left eye's terms: ring R, upper (bool), s (0 inner corner .. 1 outer
        corner), up_mm / lo_mm (mm outside the upper / lower lash line; negative on the lid margin), U, V folded."""
        key = f'eye_{side}'
        R = self.field(key)
        U, V, y0, x0 = self.grid(WIN[key])
        Uf = U if side == 'L' else 1.0 - U
        ring = np.arange(len(EYE_UP_MM), dtype=np.float32)
        up_mm = np.interp(R, ring, EYE_UP_MM).astype(np.float32) - float(np.interp(LASH_RING_UP, ring, EYE_UP_MM))
        lo_mm = np.interp(R, ring, EYE_LO_MM).astype(np.float32) - float(np.interp(LASH_RING_LO, ring, EYE_LO_MM))
        s = (Uf - EYE_U[0]) / (EYE_U[1] - EYE_U[0])
        # between the corners the slit parts the lids (hard); beyond them upper and lower skin meet (soft, 2.5 mm)
        hard = (V > EYE_V).astype(np.float32)
        soft = smooth(-0.004, 0.004, V - EYE_V)
        upper = np.where((s > 0.0) & (s < 1.0), hard, soft).astype(np.float32)
        return {'R': R, 'upper': upper, 'lower': 1.0 - upper, 's': s, 'up_mm': up_mm, 'lo_mm': lo_mm,
                'U': Uf, 'V': V, 'y0': y0, 'x0': x0}

    def _place(self, parts):
        out = np.zeros((self.res, self.res), np.float32)
        for a, y0, x0 in parts:
            h, w = a.shape
            out[y0:y0 + h, x0:x0 + w] = np.maximum(out[y0:y0 + h, x0:x0 + w], np.clip(a, 0.0, 1.0))
        return out

    def _eyes(self, fn):
        parts = []
        for side in 'LR':
            e = self.eye(side)
            parts.append((fn(e).astype(np.float32), e['y0'], e['x0']))
        return self._place(parts)

    def _face(self, fn, win='face', coarse=None):
        """A face-scale region: fn(U folded to the left half, V) on a grid `coarse` times coarser than the atlas
        (soft regions only; default 4 at 2048), then bilinear to the atlas resolution."""
        win = WIN[win] if isinstance(win, str) else win
        k = int(coarse or max(1, self.res // 512))
        if k <= 1:
            U, V, y0, x0 = self.grid(win)
            return self._place([(fn(0.5 + np.abs(U - 0.5), V).astype(np.float32), y0, x0)])
        r = self.res
        x0, x1 = int(np.floor(win[0] * r / k)), int(np.ceil(win[1] * r / k))
        y0, y1 = int(np.floor(win[2] * r / k)), int(np.ceil(win[3] * r / k))
        U, V = np.meshgrid(((np.arange(x0, x1) + 0.5) * k / r).astype(np.float32), ((np.arange(y0, y1) + 0.5) * k / r).astype(np.float32))
        a = fn(0.5 + np.abs(U - 0.5), V).astype(np.float32)
        return self._place([(upsample(a, k), y0 * k, x0 * k)])

    def _mouth(self, fn):
        R = self.field('mouth')
        U, V, y0, x0 = self.grid(WIN['mouth'])
        return self._place([(fn(R, 0.5 + np.abs(U - 0.5), V).astype(np.float32), y0, x0)])

    # ------------------------------------------------------------------------------------------ the regions
    def mask(self, name, **kw):
        """Region `name` with its shape parameters, cached. (res, res) float32, 0..1."""
        key = name + json.dumps(kw, sort_keys=True)
        if key not in self._cache:
            if name not in REGIONS:
                raise KeyError(f'unknown region {name!r}: one of {sorted(REGIONS)}')
            p = dict(REGIONS[name]['params'], **kw)
            bad = [k for k in kw if k not in REGIONS[name]['params']]
            if bad:
                raise KeyError(f'region {name!r} has no parameter {bad}: {sorted(REGIONS[name]["params"])}')
            self._cache[key] = getattr(self, '_r_' + name)(**p)
        return self._cache[key]

    @staticmethod
    def names():
        return {k: {'what': v['what'], 'params': v['params']} for k, v in REGIONS.items()}

    # lips ---------------------------------------------------------------------------------------------------------
    def _lip(self, R, overdraw_mm, soft_mm, inner_ring):
        rb = LIP_BORDER_RING + overdraw_mm / 1.0           # about 1 mm a ring at the border
        return smooth(inner_ring - 1.5, inner_ring + 0.5, R) * (1.0 - smooth(rb - soft_mm, rb + soft_mm, R))

    def _r_lips(self, overdraw_mm, soft_mm, inner_ring, part):
        def fn(R, U, V):
            m = self._lip(R, overdraw_mm, soft_mm, inner_ring)
            if part == 'upper':
                m = m * (V > MOUTH_V)
            elif part == 'lower':
                m = m * (V <= MOUTH_V)
            return m
        return self._mouth(fn)

    def _r_lip_liner(self, overdraw_mm, width_mm, soft_mm):
        def fn(R, U, V):
            rb = LIP_BORDER_RING + overdraw_mm
            return 1.0 - smooth(0.0, 1.0, (np.abs(R - (rb - 0.5 * width_mm)) - 0.5 * width_mm) / max(soft_mm, 1e-6))
        return self._mouth(fn)

    def _r_lip_centre(self, width_mm, soft):
        def fn(R, U, V):
            core = smooth(LIP_CONTACT_RING, LIP_CONTACT_RING + 3.0, R) * (1.0 - smooth(LIP_BORDER_RING - 5.0 * soft, LIP_BORDER_RING - 1.0, R))
            return core * np.exp(-0.5 * ((U - 0.5) * MM_U / width_mm) ** 2)
        return self._mouth(fn)

    def _r_lips_all(self, grow_mm):
        """Everything inside the vermilion border, the inner lip included (what foundation must stay off)."""
        return self._mouth(lambda R, U, V: 1.0 - smooth(LIP_BORDER_RING + grow_mm - 0.4, LIP_BORDER_RING + grow_mm + 0.4, R))

    def _r_cupid_bow(self, width_mm, height_mm):
        def fn(R, U, V):
            up = (V > MOUTH_V)
            return up * smooth(LIP_BORDER_RING + 0.2, LIP_BORDER_RING + 1.2, R) * (1.0 - smooth(LIP_BORDER_RING + height_mm, LIP_BORDER_RING + height_mm + 2.0, R)) \
                * np.exp(-0.5 * ((U - 0.5) * MM_U / width_mm) ** 2)
        return self._mouth(fn)

    # eyes ---------------------------------------------------------------------------------------------------------
    def _r_liner_upper(self, thickness_mm, start, inner_taper, wing_mm, wing_angle_deg, wing_thickness, soft_mm):
        def fn(e):
            s, d = e['s'], e['up_mm']
            t = thickness_mm * (inner_taper + (1.0 - inner_taper) * smooth(start, start + 0.6, s))
            m = smooth(-0.9, -0.9 + soft_mm, d) * (1.0 - smooth(0.0, 1.0, (d - t) / soft_mm)) * smooth(start - 0.08, start + 0.08, s)
            m = m * e['upper']
            if wing_mm > 0:
                a = np.radians(wing_angle_deg)
                p0 = np.array([EYE_U[1] + PLACES['wing_offset'][0], EYE_V + PLACES['wing_offset'][1]])
                p1 = p0 + wing_mm * np.array([np.cos(a) / MM_U, np.sin(a) / MM_V])
                w = band(e['U'], e['V'], [p0, p1], max(0.5 * thickness_mm * wing_thickness, 0.25), soft_mm, taper=(1.0, 0.12))
                m = np.maximum(m, w * (e['s'] > 0.9))
            return m
        return self._eyes(fn)

    def _r_liner_lower(self, thickness_mm, start, soft_mm):
        def fn(e):
            d = e['lo_mm']
            return e['lower'] * smooth(-0.5, -0.5 + soft_mm, d) * (1.0 - smooth(0.0, 1.0, (d - thickness_mm) / soft_mm)) \
                * smooth(start - 0.15, start + 0.15, e['s'])
        return self._eyes(fn)

    def _r_waterline(self, which, soft_mm):
        """The lid margin between the lashes and the eye: 'lower' (kohl on the waterline), 'upper' (tightline)."""
        def fn(e):
            d = e['lo_mm'] if which == 'lower' else e['up_mm']
            side = e['lower'] if which == 'lower' else e['upper']
            return side * smooth(-2.4, -2.4 + soft_mm, d) * (1.0 - smooth(-0.3, -0.3 + soft_mm, d)) * smooth(0.02, 0.15, e['s']) * (1.0 - smooth(0.97, 1.03, e['s']))
        return self._eyes(fn)

    def _r_lid(self, height_mm, soft_mm, inner, outer):
        """The mobile lid: from the upper lash line to height_mm above it (the crease is at about 7 mm)."""
        def fn(e):
            d = e['up_mm']
            return e['upper'] * smooth(-0.3, 0.5, d) * (1.0 - smooth(height_mm - soft_mm, height_mm + soft_mm, d)) \
                * smooth(inner - 0.1, inner + 0.1, e['s']) * (1.0 - smooth(outer - 0.02, outer + 0.1, e['s']))
        return self._eyes(fn)

    def _r_crease(self, centre_mm, width_mm, outer_bias):
        def fn(e):
            d = e['up_mm']
            w = np.exp(-0.5 * ((d - centre_mm) / width_mm) ** 2)
            return e['upper'] * w * (1.0 - outer_bias + outer_bias * smooth(0.1, 0.9, e['s'])) * smooth(-0.15, 0.1, e['s']) * (1.0 - smooth(1.05, 1.25, e['s']))
        return self._eyes(fn)

    def _r_outer_v(self, size_mm, lift_mm, lower):
        """The outer corner 'V': a soft wedge over the outer third of the lid, out past the corner, and (lower > 0)
        a little under the outer third of the lower lash line."""
        def fn(e):
            c = (EYE_U[1] + PLACES['outer_v_du'], EYE_V + (2.5 + lift_mm) / MM_V)
            m = blob(e['U'], e['V'], c, (size_mm, 0.8 * size_mm)) * e['upper'] * smooth(-0.3, 0.6, e['up_mm'])
            if lower > 0:
                lo = e['lower'] * smooth(-0.3, 0.3, e['lo_mm']) * (1.0 - smooth(0.5, 3.5, e['lo_mm'])) * smooth(0.45, 0.95, e['s'])
                m = np.maximum(m, lower * lo)
            return m
        return self._eyes(fn)

    def _r_brow_bone(self, centre_mm, width_mm):
        def fn(e):
            d = e['up_mm']
            return e['upper'] * np.exp(-0.5 * ((d - centre_mm) / width_mm) ** 2) * smooth(0.3, 0.7, e['s']) * (1.0 - smooth(1.05, 1.3, e['s']))
        return self._eyes(fn)

    def _r_inner_corner(self, size_mm):
        c = (EYE_U[0] + PLACES['inner_corner_du'], EYE_V)
        return self._eyes(lambda e: blob(e['U'], e['V'], c, (size_mm, size_mm)) * (e['R'] > 5.0))

    def _r_lower_smudge(self, depth_mm, start):
        def fn(e):
            d = e['lo_mm']
            return e['lower'] * smooth(-0.4, 0.2, d) * (1.0 - smooth(0.3 * depth_mm, depth_mm, d)) * smooth(start - 0.2, start + 0.2, e['s'])
        return self._eyes(fn)

    def _r_under_eye(self, depth_mm, top_mm):
        """Under-eye: from top_mm below the lower lash line down to depth_mm (tear trough and eye bag), a little
        wider than the eye and deeper at the inner corner (the concealer triangle)."""
        def fn(e):
            d = e['lo_mm']
            dep = depth_mm * (1.0 + 0.25 * (1.0 - np.clip(e['s'], 0.0, 1.0)))
            return e['lower'] * smooth(top_mm - 0.8, top_mm + 1.2, d) * (1.0 - smooth(0.55 * dep, dep, d)) \
                * smooth(-0.35, 0.0, e['s']) * (1.0 - smooth(0.95, 1.3, e['s']))
        return self._eyes(fn)

    def _r_eye_rim(self, grow_mm):
        """The lid margin and everything inside it (what foundation and powder stay off)."""
        def fn(e):
            return np.where(e['upper'] > 0.5, 1.0 - smooth(-0.6 + grow_mm, 0.2 + grow_mm, e['up_mm']), 1.0 - smooth(-0.6 + grow_mm, 0.2 + grow_mm, e['lo_mm']))
        return self._eyes(fn)

    # brows --------------------------------------------------------------------------------------------------------
    def _r_brow(self, thickness_mm, soft_mm, start, end, row_blend, raise_mm):
        """The brow band of mh_hair/mh_brows.py (the same spine; thickness at head / arch / tail in mm)."""
        sp = self.topo.brow_spine_uv('L', {'start': start, 'end': end, 'row_blend': row_blend})
        sp = sp + np.array([0.0, raise_mm / MM_V])

        def fn(U, V):
            d, pos = seg_dist(U, V, sp)
            h = 0.5 * np.interp(pos, [0.0, 0.6, 1.0], thickness_mm)
            return (1.0 - smooth(0.0, 1.0, (d - h) / soft_mm)) * smooth(0.0, 0.08, pos + 0.02)
        return self._face(fn, 'brow', coarse=1)

    # face ---------------------------------------------------------------------------------------------------------
    def _r_face(self, edge_mm, neck_mm, keep_off_lips, keep_off_eyes, keep_off_nostrils):
        """Where foundation goes: the face inside hairline, ears and jaw edge, fading over edge_mm (neck_mm under the
        jaw), off the lips, the lid margins and the nostril openings."""
        poly = np.array(FACE_POLY)
        fade = PLACES['face_fade_v']
        # closed across the midline (any u < 0.5 does it: the grid is folded onto u >= 0.5) at the two ends' rows
        ends = [[0.4, poly[-1, 1]], [0.4, poly[0, 1]]]

        def fn(U, V):
            d, pos = seg_dist(U, V, poly)
            ins = inside_poly(U, V, np.concatenate([poly, ends]))
            e = edge_mm + (neck_mm - edge_mm) * (1.0 - smooth(*fade, V))            # the jaw part of the outline fades further
            sd = np.where(ins, d, -d)
            m = smooth(-0.5, 0.5, sd / np.maximum(e, 1e-3))
            if keep_off_nostrils:
                m = m * (1.0 - blob(U, V, LMK['nostril'], (5.2, 3.6), power=4.0))
            return m
        m = self._face(fn)
        if keep_off_lips:
            m = m * (1.0 - self.mask('lips_all'))
        if keep_off_eyes:
            m = m * (1.0 - self.mask('eye_rim'))
        return m

    def _r_t_zone(self, width_mm):
        def fn(U, V):
            f = blob(U, V, LMK['forehead_mid'], (2.6 * width_mm, 0.9 * width_mm))
            n = band(U, V, [PLACES['t_zone_top'], LMK['nose_tip']], 0.55 * width_mm, 0.6 * width_mm)
            c = blob(U, V, LMK['chin'], (0.9 * width_mm, 0.7 * width_mm))
            return np.maximum(np.maximum(f, n), c)
        return self._face(fn)

    def _r_forehead(self, width_mm, height_mm):
        return self._face(lambda U, V: blob(U, V, PLACES['forehead'], (width_mm, height_mm), power=3.0))

    def _r_nose_bridge(self, width_mm, soft_mm):
        return self._face(lambda U, V: band(U, V, PLACES['nose_bridge'], 0.5 * width_mm, soft_mm))

    def _r_nose_tip(self, size_mm):
        return self._face(lambda U, V: blob(U, V, PLACES['nose_tip'], (size_mm, size_mm)))

    def _r_nose_sides(self, width_mm, soft_mm):
        return self._face(lambda U, V: band(U, V, PLACES['nose_sides'], 0.5 * width_mm, soft_mm))

    def _r_cheek_apple(self, size_mm, lift_mm, out_mm):
        c = (LMK['cheek_apple'][0] + out_mm / MM_U, LMK['cheek_apple'][1] + lift_mm / MM_V)
        return self._face(lambda U, V: blob(U, V, c, (1.15 * size_mm, 0.85 * size_mm)))

    def _r_cheekbone(self, width_mm, soft_mm, low_mm):
        """Along the cheekbone from under the outer half of the eye up toward the top of the ear."""
        P = np.array([LMK['cheekbone_a'], LMK['cheekbone_b'], LMK['cheekbone_c']]) - np.array([0.0, low_mm / MM_V])
        return self._face(lambda U, V: band(U, V, P, 0.5 * width_mm, soft_mm, taper=(0.75, 1.0)))

    def _r_cheek_hollow(self, width_mm, soft_mm):
        """Under the cheekbone: from in front of the ear toward the corner of the mouth, ending under the outer
        corner of the eye (where contour goes)."""
        P = PLACES['cheek_hollow']
        return self._face(lambda U, V: band(U, V, P, 0.5 * width_mm, soft_mm, taper=(1.0, 0.55)))

    def _r_jaw(self, width_mm, soft_mm):
        return self._face(lambda U, V: band(U, V, JAW_LINE, 0.5 * width_mm, soft_mm))

    def _r_temple(self, size_mm):
        return self._face(lambda U, V: blob(U, V, PLACES['temple'], (1.0 * size_mm, 0.8 * size_mm)))

    def _r_bronzer(self, size_mm):
        """Where the sun lands: temples and forehead edge, the top of the cheekbones, a little on the jaw (the '3')."""
        def fn(U, V):
            t = blob(U, V, PLACES['bronzer_temple'], (1.2 * size_mm, 0.9 * size_mm))
            c = band(U, V, PLACES['bronzer_cheek'], 0.5 * size_mm, 0.8 * size_mm)
            j = 0.55 * band(U, V, JAW_LINE[2:], 0.35 * size_mm, 0.7 * size_mm)
            return np.maximum(np.maximum(t, c), j)
        return self._face(fn)

    def _r_chin(self, size_mm):
        return self._face(lambda U, V: blob(U, V, LMK['chin'], (size_mm, 0.8 * size_mm)))

    def _r_around_nose(self, size_mm):
        """The crease beside the nostril wing and the start of the nasolabial fold (redness; concealer)."""
        c = PLACES['around_nose']
        return self._face(lambda U, V: np.maximum(blob(U, V, c, (0.7 * size_mm, size_mm)), 0.7 * blob(U, V, LMK['nasolabial'], (size_mm, 1.4 * size_mm)))
                          * (1.0 - blob(U, V, LMK['nostril'], (5.2, 3.6), power=4.0)))

    # ------------------------------------------------------------------------------------------ checks
    def outline(self, key):
        """UV polyline of a named line: 'vermilion' (mouth ring 16), 'lip_contact' (ring 5), 'lash_upper_L',
        'lash_lower_L', 'crease_L' ... as the ordered vertices of that ring (integer rings only)."""
        hole, ring = {'vermilion': ('mouth', 16), 'lip_contact': ('mouth', 5), 'lash_upper_L': ('eye_L', 6),
                      'lash_lower_L': ('eye_L', 5), 'crease_L': ('eye_L', 13), 'lash_upper_R': ('eye_R', 6),
                      'crease_R': ('eye_R', 13)}[key]
        ids = np.nonzero(self.rings[hole] == ring)[0]
        uv = self.topo.vuv[ids]
        c = uv.mean(0)
        o = np.argsort(np.arctan2(uv[:, 1] - c[1], (uv[:, 0] - c[0]) * 0.25))
        return ids[o], uv[o]

    def points_world(self, V):
        """Landmark points on one character: {name: [x, y, z]} for both sides (left names; right = name + '_R')."""
        names = list(LMK)
        uv = np.array([LMK[n] for n in names])
        L = self.topo.to_world(uv, V)
        Rr = self.topo.to_world(np.c_[1.0 - uv[:, 0], uv[:, 1]], V)
        out = {n: L[i] for i, n in enumerate(names)}
        out.update({n + '_R': Rr[i] for i, n in enumerate(names)})
        return out


REGIONS = {
    'lips': {'what': 'the vermilion: lip contact line to the vermilion border (mouth rings 5-16)',
             'params': {'overdraw_mm': 0.0, 'soft_mm': 0.45, 'inner_ring': 3.5, 'part': 'both'}},
    'lip_liner': {'what': 'a line just inside the vermilion border', 'params': {'overdraw_mm': 0.0, 'width_mm': 1.2, 'soft_mm': 0.5}},
    'lip_centre': {'what': 'the middle of both lips (gloss highlight, ombre)', 'params': {'width_mm': 9.0, 'soft': 1.0}},
    'lips_all': {'what': 'everything inside the vermilion border, inner lip included', 'params': {'grow_mm': 0.0}},
    'cupid_bow': {'what': "the skin just above the cupid's bow", 'params': {'width_mm': 5.0, 'height_mm': 2.5}},
    'liner_upper': {'what': 'upper lash line, with an optional wing past the outer corner',
                    'params': {'thickness_mm': 1.0, 'start': 0.12, 'inner_taper': 0.45, 'wing_mm': 0.0, 'wing_angle_deg': 28.0,
                               'wing_thickness': 1.0, 'soft_mm': 0.35}},
    'liner_lower': {'what': 'lower lash line, from `start` (0 inner .. 1 outer) outward', 'params': {'thickness_mm': 0.8, 'start': 0.45, 'soft_mm': 0.4}},
    'waterline': {'what': 'the lid margin inside the lashes (kohl)', 'params': {'which': 'lower', 'soft_mm': 0.5}},
    'lid': {'what': 'the mobile upper lid', 'params': {'height_mm': 6.5, 'soft_mm': 1.6, 'inner': 0.02, 'outer': 1.0}},
    'crease': {'what': 'the lid crease and the socket above it', 'params': {'centre_mm': 7.5, 'width_mm': 2.2, 'outer_bias': 0.5}},
    'outer_v': {'what': 'outer corner of the eye', 'params': {'size_mm': 5.5, 'lift_mm': 2.0, 'lower': 0.0}},
    'brow_bone': {'what': 'under the arch of the brow', 'params': {'centre_mm': 12.5, 'width_mm': 2.4}},
    'inner_corner': {'what': 'inner corner of the eye', 'params': {'size_mm': 2.2}},
    'lower_smudge': {'what': 'a soft band under the lower lashes', 'params': {'depth_mm': 3.0, 'start': 0.3}},
    'under_eye': {'what': 'tear trough and eye bag', 'params': {'depth_mm': 13.0, 'top_mm': 1.2}},
    'eye_rim': {'what': 'the lid margins and inside', 'params': {'grow_mm': 0.0}},
    'brow': {'what': 'the brow band (mh_topology brow spine)', 'params': {'thickness_mm': [7.0, 6.0, 2.0], 'soft_mm': 1.5, 'start': 0.36, 'end': 4.25,
                                                                         'row_blend': 0.2, 'raise_mm': 0.0}},
    'face': {'what': 'where foundation goes', 'params': {'edge_mm': 14.0, 'neck_mm': 30.0, 'keep_off_lips': True, 'keep_off_eyes': True,
                                                        'keep_off_nostrils': True}},
    't_zone': {'what': 'forehead centre, nose and chin', 'params': {'width_mm': 16.0}},
    'forehead': {'what': 'forehead', 'params': {'width_mm': 42.0, 'height_mm': 13.0}},
    'nose_bridge': {'what': 'the ridge of the nose', 'params': {'width_mm': 5.0, 'soft_mm': 3.0}},
    'nose_tip': {'what': 'tip of the nose', 'params': {'size_mm': 4.0}},
    'nose_sides': {'what': 'the side walls of the nose (contour)', 'params': {'width_mm': 4.0, 'soft_mm': 4.0}},
    'cheek_apple': {'what': 'the apple of the cheek', 'params': {'size_mm': 13.0, 'lift_mm': 0.0, 'out_mm': 0.0}},
    'cheekbone': {'what': 'along the top of the cheekbone', 'params': {'width_mm': 9.0, 'soft_mm': 6.0, 'low_mm': 0.0}},
    'cheek_hollow': {'what': 'under the cheekbone (contour)', 'params': {'width_mm': 11.0, 'soft_mm': 9.0}},
    'jaw': {'what': 'the edge of the jaw (contour)', 'params': {'width_mm': 10.0, 'soft_mm': 9.0}},
    'temple': {'what': 'temple and the corner of the forehead (contour)', 'params': {'size_mm': 13.0}},
    'bronzer': {'what': 'temples, top of the cheekbones and jaw', 'params': {'size_mm': 14.0}},
    'chin': {'what': 'chin', 'params': {'size_mm': 9.0}},
    'around_nose': {'what': 'beside the nostril wings and the top of the nasolabial fold', 'params': {'size_mm': 7.0}},
}
