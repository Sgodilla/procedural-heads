"""Regions of the MetaHuman head, defined ONCE on the shared topology. chargen mh_hair. Pure numpy.

Every MetaHuman head (head_lod0_mesh: 24,049 vertices, 24,002 quads) has the same faces and the same UV layout
('DiffuseUV'), so a place given in UV space is the same anatomical place on every character. This file holds those
places and the code that maps them onto one character's vertices:

  LMK_UV        nose tip, subnasale, pogonion, menton, trichion, the point in front of each ear
  BROW_ROW*_UV  the two rows of the rig's brow joints (FACIAL_L_ForeheadInA/InB/Mid/OutA/OutB 1 and 2), as UV points
  HAIRLINE_UV   the natural hairline of the subject's left half, front midline -> temple -> sideburn -> round the ear
                -> nape midline. Its front part is the first joint of each of the rig's scalp rows (FACIAL_C_Hair1,
                FACIAL_L_12IPV_Hair1, FACIAL_L_HairA1 / B1 / C1); the sideburn, the ear and the nape are anatomical
                rules measured on one head (README in the docstring of scalp()).
These UV points are read off a MetaHuman head, so they are not in this repository. anchor_set() reads them at run
time from mh_anchor_uv_v1.json ($CHARGEN_MH_ANCHORS), which mh_hair/build_mh_anchors.py builds from your own
MetaHuman export: the joint points as the nearest surface point of each joint, then its UV; the hand-measured points
from a file you give it. Without that file every use refuses with a "not built" message. The same file holds the
other read-off points (the beard anchors of mh_beard, the makeup landmarks and tables of mh_makeup) and the values
drawn by hand on the UV layout or measured by hand on Epic's maps (the beard polygons and boxes, the makeup windows
and places, the eye-map radii of mh_look/mh_eyes.py, the bust rows of mh_look/mh_body_match.py, the skin-label bands).
The joint points were checked on other characters by mh_check_regions.py (the UV points against that character's
own rig joints). Result on mh02, mh03, mh04, mh06 and mh15 (none of them used for the definition): the 20
brow points land 0.01 mm (median) and at most 0.03 mm from that character's own brow joints, the 9 front-hairline
points at most 0.02 mm from its scalp joints. Epic's rig places these joints at fixed places of the topology, so the
UV definition and the joints are the same thing; UV needs no rig import.

Conventions: Blender world frame as the Poly Hammer import gives it: metres, z up, the face looks down -y, +x is the
subject's left. In UV, u > 0.5 is the subject's left. The right half is the mirror u -> 1 - u.

  topo = Topology(F, UVF)                 # quads (nf, 4) and their loop UVs (nf, 4, 2); see from_object()
  P = topo.to_world(uv, V)                # UV points -> this character's surface
  sc = topo.scalp(V, params)              # scalp region: face / triangle / vertex masks, hairline polylines, area
  fr = topo.frame(V)                      # the frame dict h1/hairfit.py works in (brow, third, scalp sphere, chin...)
  sp = topo.brow_spine(V, 'L', params)    # brow spine polyline on the surface
"""
import json
import os

import numpy as np

HEAD_VERTS, HEAD_FACES = 24049, 24002

# ---------------------------------------------------------------------------------------------- shared definitions
# ---------------------------------------------------------------------------------------------- read-off points
# The UV points read off or drawn on a MetaHuman head live in mh_anchor_uv_v1.json, never in this file (see the
# docstring).
ANCHORS_ENV = 'CHARGEN_MH_ANCHORS'
ANCHORS_FILE = 'mh_anchor_uv_v1.json'
ANCHORS_DEFAULT = '/data/chargen_data/metahuman/mh_anchors'
ANCHORS_NOT_BUILT = ('{name}: not built. It holds UV values read off or drawn on a MetaHuman head and its maps, so '
                     'it is not in this repository: run mh_hair/build_mh_anchors.py with your own MetaHuman access and '
                     'point $CHARGEN_MH_ANCHORS at the file (or its folder)')
ANCHORS_NAMES = ('LMK_UV', 'BROW_ROW1_UV', 'BROW_ROW2_UV', 'HAIRLINE_UV', 'HAIRLINE_SCALE_M_PER_UV')
_ANCHORS = {}


def anchors_path():
    """$CHARGEN_MH_ANCHORS: the file itself or the folder that holds mh_anchor_uv_v1.json."""
    p = os.environ.get(ANCHORS_ENV) or ANCHORS_DEFAULT
    return p if p.endswith('.json') else os.path.join(p, ANCHORS_FILE)


def anchor_set(name):
    """One set of read-off or drawn values from the anchor file (read once per path). A missing file or set
    refuses."""
    path = anchors_path()
    if path not in _ANCHORS:
        if not os.path.exists(path):
            raise FileNotFoundError(ANCHORS_NOT_BUILT.format(name=os.path.basename(path)))
        with open(path, encoding='utf-8') as f:
            _ANCHORS[path] = json.load(f)
    sets = _ANCHORS[path].get('sets', {})
    if name not in sets:
        missing = _ANCHORS[path].get('missing', [])
        hint = (f' (hand-measured or hand-drawn values missing: {", ".join(missing)}; give them to '
                'mh_hair/build_mh_anchors.py --measured / --drawn)') if missing else ''
        raise KeyError(f'{os.path.basename(path)} has no set {name}{hint}')
    return sets[name]


def _anchor(name):
    """The read-off sets in the types this module uses (tuples, a dict of tuples, (name, u, v) rows)."""
    a = anchor_set(name)
    if name == 'LMK_UV':
        return {k: (float(u), float(v)) for k, (u, v) in a.items()}
    if name in ('BROW_ROW1_UV', 'BROW_ROW2_UV'):
        return tuple((float(u), float(v)) for u, v in a)
    if name == 'HAIRLINE_UV':
        return tuple((n, float(u), float(v)) for n, u, v in a)
    if name == 'HAIRLINE_SCALE_M_PER_UV':
        return float(a)
    raise KeyError(name)


def __getattr__(name):
    if name in ANCHORS_NAMES:
        return _anchor(name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


# which hairline points each scalp parameter moves (mm toward the crown; negative = lower / fuller)
HAIRLINE_GROUPS = {
    'front_mm': ('front_mid', 'front_in', 'front_out'),
    'temple_mm': ('temple_corner', 'temple_low'),
    'sideburn_mm': ('sideburn_front', 'sideburn_bottom_f', 'sideburn_bottom_b'),
    'nape_mm': ('mastoid', 'nape_30', 'nape_15', 'nape_mid'),
}
SCALP_DEFAULTS = {'front_mm': 0.0, 'temple_mm': 0.0, 'peak_mm': 0.0, 'sideburn_mm': 0.0, 'nape_mm': 0.0,
                  'subdiv': 6}
BROW_SHAPE_DEFAULTS = {'row_blend': 0.12, 'start': 0.36, 'end': 4.25, 'raise_mm': 0.0, 'arch_mm': 0.0,
                       'tail_drop_mm': 0.0, 'points': 33}


def _unit(v, eps=1e-12):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def mirror_uv(uv):
    uv = np.array(uv, np.float64)
    uv[..., 0] = 1.0 - uv[..., 0]
    return uv


def points_in_polygon(pts, poly):
    """Even-odd test, vectorised: pts (m, 2), poly (k, 2) closed implicitly."""
    pts = np.asarray(pts, np.float64)
    poly = np.asarray(poly, np.float64)
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x0, y0 = poly[:, 0][None], poly[:, 1][None]
    x1, y1 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    cond = (y0 > y) != (y1 > y)
    with np.errstate(divide='ignore', invalid='ignore'):
        xi = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return (cond & (x < xi)).sum(1) % 2 == 1


def resample_polyline(P, n):
    """n points at equal arc length along the polyline P (k, d)."""
    P = np.asarray(P, np.float64)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])], 1)


def closest_point_triangle(p, a, b, c):
    """Closest points on triangles (a, b, c) to points p, all (n, 3) (Ericson 5.1.5; as harness/difflocks_import)."""
    eps = 1e-30
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = 1.0 / np.where(np.abs(va + vb + vc) < eps, eps, va + vb + vc)
    res = a + ab * (vb * denom)[:, None] + ac * (vc * denom)[:, None]
    done = np.zeros(len(p), bool)
    for m, val in (
            ((d1 <= 0) & (d2 <= 0), lambda: a),
            ((d3 >= 0) & (d4 <= d3), lambda: b),
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), lambda: a + ab * (d1 / np.where(np.abs(d1 - d3) < eps, eps, d1 - d3))[:, None]),
            ((d6 >= 0) & (d5 <= d6), lambda: c),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), lambda: a + ac * (d2 / np.where(np.abs(d2 - d6) < eps, eps, d2 - d6))[:, None]),
            ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
             lambda: b + (c - b) * ((d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < eps, eps, (d4 - d3) + (d5 - d6)))[:, None])):
        m = m & ~done
        if m.any():
            res[m] = val()[m]
            done |= m
    return res


def barycentric(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
    d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.stack([1 - v - w, v, w], -1)


def knn(X, Q, k=1, chunk=256):
    """Indices (len(X), k) of the k nearest rows of Q to each row of X (brute force, chunked)."""
    Qf = np.asarray(Q, np.float32)
    qq = (Qf * Qf).sum(1)
    out = np.empty((len(X), k), np.int64)
    for s in range(0, len(X), chunk):
        x = np.asarray(X[s:s + chunk], np.float32)
        d2 = qq[None, :] - 2.0 * (x @ Qf.T)
        if k == 1:
            out[s:s + chunk, 0] = np.argmin(d2, 1)
        else:
            j = np.argpartition(d2, k, axis=1)[:, :k]
            out[s:s + chunk] = j
    return out


def closest_on_mesh(X, V, T, k=10, cand=None):
    """Closest point of the triangle mesh (V, T) to each X (m, 3): triangle index (into T), barycentric weights, the
    point, the distance. Candidates: the k triangles with the nearest centroids (exact for points near the surface on a
    mesh whose triangles are small against the query distance)."""
    X = np.asarray(X, np.float64)
    Tc = T if cand is None else T[cand]
    C = V[Tc].mean(1)
    kk = min(k, len(Tc))
    idx = knn(X, C, kk)
    m = len(X)
    tri = Tc[idx.ravel()]
    p = np.repeat(X, kk, axis=0)
    q = closest_point_triangle(p, V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]])
    d = np.linalg.norm(p - q, axis=1).reshape(m, kk)
    best = d.argmin(1)
    rows = np.arange(m) * kk + best
    ti = idx[np.arange(m), best]
    tb = Tc[ti]
    w = barycentric(q[rows], V[tb[:, 0]], V[tb[:, 1]], V[tb[:, 2]])
    if cand is not None:
        ti = np.asarray(cand)[ti]
    return ti, w, q[rows], d[np.arange(m), best]


def tri_frames(V, T):
    """Per triangle: unit tangent (edge a -> b), bitangent, normal. (n, 3) each."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    t = _unit(b - a)
    n = _unit(np.cross(b - a, c - a))
    return t, np.cross(n, t), n


class Topology:
    """Faces and UVs of head_lod0_mesh (the same for every MetaHuman) and what follows from them."""

    def __init__(self, F, UVF, n_verts=None):
        self.F = np.asarray(F, np.int64)
        self.UVF = np.asarray(UVF, np.float64)
        self.nv = int(n_verts or self.F.max() + 1)
        self.nf = len(self.F)
        self.main = self._main_island()
        Fm, Um = self.F[self.main], self.UVF[self.main]
        self.T = np.concatenate([Fm[:, [0, 1, 2]], Fm[:, [0, 2, 3]]])          # outer-skin triangles
        self.TUV = np.concatenate([Um[:, [0, 1, 2]], Um[:, [0, 2, 3]]])
        fi = np.nonzero(self.main)[0]
        self.tri_face = np.concatenate([fi, fi])
        self.vuv = np.full((self.nv, 2), np.nan)                                # per-vertex UV on the main island
        self.vuv[Fm.ravel()] = Um.reshape(-1, 2)
        self.outer = np.isfinite(self.vuv[:, 0])                                # vertices of the outer skin
        self._grid = None

    @classmethod
    def from_object(cls, obj, uv_layer='DiffuseUV'):
        """From a Blender mesh object (all faces must be quads, as head_lod0_mesh is)."""
        me = obj.data
        nf = len(me.polygons)
        lt = np.empty(nf, np.int32)
        me.polygons.foreach_get('loop_total', lt)
        if not (lt == 4).all():
            raise RuntimeError(f'{obj.name}: {int((lt != 4).sum())} faces are not quads; not head_lod0_mesh topology')
        vi = np.empty(nf * 4, np.int32)
        me.loops.foreach_get('vertex_index', vi)
        uvl = me.uv_layers.get(uv_layer) or me.uv_layers.active
        uv = np.empty(nf * 8, np.float32)
        uvl.data.foreach_get('uv', uv)
        return cls(vi.reshape(nf, 4), uv.reshape(nf, 4, 2), n_verts=len(me.vertices))

    def is_metahuman_head(self):
        return self.nv == HEAD_VERTS and self.nf == HEAD_FACES

    def _main_island(self):
        """The largest UV island = the outer skin (the mouth bag and the two eye sockets are small islands in the top
        corners of the layout)."""
        key = np.round(self.UVF.reshape(-1, 2) * 1e5).astype(np.int64)
        lk = self.F.ravel() * (10 ** 12) + key[:, 0] * (10 ** 6) + key[:, 1]
        _, inv = np.unique(lk, return_inverse=True)
        inv = inv.reshape(-1, 4)
        lab = np.arange(inv.max() + 1)
        for _ in range(400):                       # min-label propagation over faces (converges in a few dozen rounds)
            m = lab[inv].min(1)
            new = lab.copy()
            np.minimum.at(new, inv.ravel(), np.repeat(m, 4))
            if np.array_equal(new, lab):
                break
            lab = new
        fl = lab[inv[:, 0]]
        ids, cnt = np.unique(fl, return_counts=True)
        return fl == ids[cnt.argmax()]

    # ------------------------------------------------------------------------------------------ UV <-> surface
    def locate(self, uv, chunk=64):
        """UV points (m, 2) -> (triangle index into self.T, barycentric weights). A point outside every triangle
        (in a seam gap) takes the triangle it is nearest to being inside."""
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        a, b, c = self.TUV[:, 0], self.TUV[:, 1], self.TUV[:, 2]
        v0, v1 = b - a, c - a
        den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        den = np.where(np.abs(den) < 1e-18, 1e-18, den)
        tri = np.empty(len(uv), np.int64)
        W = np.empty((len(uv), 3))
        for s in range(0, len(uv), chunk):
            p = uv[s:s + chunk]
            v2 = p[:, None, :] - a[None]
            v = (v2[..., 0] * v1[None, :, 1] - v2[..., 1] * v1[None, :, 0]) / den[None]
            w = (v0[None, :, 0] * v2[..., 1] - v0[None, :, 1] * v2[..., 0]) / den[None]
            u = 1 - v - w
            mn = np.minimum(np.minimum(u, v), w)
            j = mn.argmax(1)
            r = np.arange(len(p))
            tri[s:s + chunk] = j
            W[s:s + chunk] = np.stack([u[r, j], v[r, j], w[r, j]], 1)
        W = np.clip(W, 0.0, None)
        W /= W.sum(1, keepdims=True)
        return tri, W

    def to_world(self, uv, V):
        tri, W = self.locate(uv)
        return (W[:, :, None] * np.asarray(V, np.float64)[self.T[tri]]).sum(1)

    def world_to_uv(self, X, V, cand=None):
        """Nearest surface point of each X -> its UV (and the triangle, weights, distance)."""
        ti, w, q, d = closest_on_mesh(X, np.asarray(V, np.float64), self.T, cand=cand)
        return (w[:, :, None] * self.TUV[ti]).sum(1), ti, w, d

    def uv_scale(self, uv, direction, V):
        """World metres per UV unit at UV points along UV directions (the triangle's UV -> world Jacobian)."""
        tri, _ = self.locate(uv)
        Vt = np.asarray(V, np.float64)[self.T[tri]]
        Ut = self.TUV[tri]
        e1, e2 = Vt[:, 1] - Vt[:, 0], Vt[:, 2] - Vt[:, 0]
        d1, d2 = Ut[:, 1] - Ut[:, 0], Ut[:, 2] - Ut[:, 0]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        det = np.where(np.abs(det) < 1e-18, 1e-18, det)
        dPdu = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det[:, None]
        dPdv = (-e1 * d2[:, 0:1] + e2 * d1[:, 0:1]) / det[:, None]
        n = np.asarray(direction, np.float64).reshape(-1, 2)
        return np.linalg.norm(dPdu * n[:, 0:1] + dPdv * n[:, 1:2], axis=1)

    # ------------------------------------------------------------------------------------------ landmarks, frame
    def landmarks(self, V):
        lmk = _anchor('LMK_UV')
        L = {k: self.to_world([uv], V)[0] for k, uv in lmk.items()}
        L['pre_ear_R'] = self.to_world([mirror_uv(lmk['pre_ear_L'])], V)[0]
        for side in 'LR':
            r2 = np.array(_anchor('BROW_ROW2_UV'))
            r1 = np.array(_anchor('BROW_ROW1_UV'))
            uv = 0.5 * (r2[2] + r1[2])                       # between the two Mid joints: the top of the brow arch
            L[f'brow_{side}'] = self.to_world([uv if side == 'L' else mirror_uv(uv)], V)[0]
        return L

    def frame(self, V):
        """The head frame of h1/hairfit.py (its head_frame() needs the ICT landmark ids): brow = mean of the two brow
        arch tops, subnasale, third = brow z - subnasale z, the scalp sphere fitted to the outer-skin vertices above
        brow + 0.3 third, ear_mid and half_width from the points in front of the ears, the chin (menton), x_mid."""
        V = np.asarray(V, np.float64)
        L = self.landmarks(V)
        brow = 0.5 * (L['brow_L'] + L['brow_R'])
        sub = L['subnasale']
        third = float(brow[2] - sub[2])
        up = V[self.outer & (V[:, 2] > brow[2] + 0.3 * third)]
        A = np.c_[2 * up, np.ones(len(up))]
        x = np.linalg.lstsq(A, (up ** 2).sum(1), rcond=None)[0]
        c, R = x[:3], float(np.sqrt(x[3] + x[:3] @ x[:3]))
        return {'brow': brow, 'subnasale': sub, 'ear_mid': 0.5 * (L['pre_ear_L'] + L['pre_ear_R']), 'third': third,
                'chin': L['menton'], 'x_mid': float(np.mean([L['nose_tip'][0], sub[0], L['trichion'][0]])),
                'centre': c, 'radius': R, 'half_width': float(abs(L['pre_ear_L'][0] - L['pre_ear_R'][0]) / 2),
                'trichion': L['trichion'], 'nose_tip': L['nose_tip']}

    # ------------------------------------------------------------------------------------------ scalp, hairline
    def hairline_uv(self, V=None, params=None):
        """The left-half hairline polyline in UV with the scalp parameters applied. A parameter of d mm moves its
        points d mm along the surface toward the crown (the UV direction normal to the polyline, scaled by this
        character's own UV -> world Jacobian; without V the anchor file's HAIRLINE_SCALE_M_PER_UV is used). 'peak_mm' lowers
        the front midpoint only (widow's peak)."""
        P = dict(SCALP_DEFAULTS, **(params or {}))
        hl = _anchor('HAIRLINE_UV')
        names = [h[0] for h in hl]
        uv = np.array([[h[1], h[2]] for h in hl], np.float64)
        tan = np.gradient(uv, axis=0)
        nrm = _unit(np.stack([-tan[:, 1], tan[:, 0]], 1))             # left of the travel direction = into the scalp
        nrm[0] = (0.0, 1.0)                                            # the midline points move along the midline
        shift = np.zeros(len(uv))
        for key, group in HAIRLINE_GROUPS.items():
            d = float(P.get(key, 0.0))
            if d:
                for g in group:
                    shift[names.index(g)] += d
        if float(P.get('peak_mm', 0.0)):
            shift[0] -= float(P['peak_mm'])
        if np.any(shift):
            scale = self.uv_scale(uv, nrm, V) if V is not None else np.full(len(uv), _anchor('HAIRLINE_SCALE_M_PER_UV'))
            uv = uv + nrm * (shift * 1e-3 / np.maximum(scale, 1e-3))[:, None]
            uv[0, 0] = 0.5
        return uv, names

    def scalp(self, V=None, params=None):
        """The scalp region and the hairline.
        Region = the outer-skin faces whose UV centre lies on the crown side of the hairline polyline (left half, and
        its mirror). Where the line runs: front midline at the rig's FACIAL_C_Hair1, temple corner at the rig's
        HairB1, down to HairC1, a short sideburn in front of the ear ending level with the middle of the ear, up and
        over the ear 8 mm above the helix, down behind it to the mastoid, across the nape 40 mm below the ear-lobe
        level.
        Returns {'faces' (nf,) bool, 'tris' (nt,) bool on self.T, 'verts' (nv,) bool, 'hairline_uv' {'L','R'},
        'hairline' {'L','R'} world polylines (when V is given), 'area_cm2', 'params'}."""
        P = dict(SCALP_DEFAULTS, **(params or {}))
        hl, names = self.hairline_uv(V, P)
        n = max(2, int(P['subdiv']))
        dense = np.concatenate([np.linspace(hl[i], hl[i + 1], n, endpoint=False) for i in range(len(hl) - 1)] + [hl[-1:]])
        poly = np.concatenate([dense, [[1.5, dense[-1, 1]], [1.5, 1.5], [0.5, 1.5]]])
        c = self.UVF.mean(1)
        cm = c.copy()
        cm[:, 0] = np.where(c[:, 0] < 0.5, 1.0 - c[:, 0], c[:, 0])
        faces = self.main & points_in_polygon(cm, poly)
        verts = np.zeros(self.nv, bool)
        verts[self.F[faces].ravel()] = True
        out = {'faces': faces, 'tris': faces[self.tri_face], 'verts': verts, 'params': P, 'names': names,
               'hairline_uv': {'L': dense, 'R': mirror_uv(dense)}}
        if V is not None:
            V = np.asarray(V, np.float64)
            out['hairline'] = {'L': self.to_world(dense, V), 'R': self.to_world(mirror_uv(dense), V)}
            q = V[self.F[faces]]
            a = 0.5 * (np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
                       + np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 0]), axis=1))
            out['area_cm2'] = round(float(a.sum()) * 1e4, 1)
        return out

    def edge_distance(self, mask_verts, V, max_m=0.04):
        """Per vertex: distance (m) along mesh edges from the boundary of a vertex mask, positive inside, negative
        outside, clipped at +-max_m. Dijkstra-free: repeated edge relaxation (the mesh is small)."""
        V = np.asarray(V, np.float64)
        E = np.concatenate([self.F[self.main][:, [0, 1]], self.F[self.main][:, [1, 2]], self.F[self.main][:, [2, 3]],
                            self.F[self.main][:, [3, 0]]])
        ln = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        m = np.asarray(mask_verts, bool)
        cross = m[E[:, 0]] != m[E[:, 1]]
        d = np.full(self.nv, np.inf)
        b = np.unique(E[cross].ravel())
        # boundary vertices start at half the crossing edge length (the line runs between them)
        half = np.full(self.nv, np.inf)
        np.minimum.at(half, E[cross, 0], 0.5 * ln[cross])
        np.minimum.at(half, E[cross, 1], 0.5 * ln[cross])
        d[b] = half[b]
        for _ in range(400):
            nd = d.copy()
            np.minimum.at(nd, E[:, 0], d[E[:, 1]] + ln)
            np.minimum.at(nd, E[:, 1], d[E[:, 0]] + ln)
            ch = nd < d - 1e-9
            d = nd
            if not ch.any() or float(nd[ch].min()) > max_m:      # the front has passed max_m everywhere
                break
        d = np.minimum(d, max_m)
        return np.where(m, d, -d)

    # ------------------------------------------------------------------------------------------ brows
    def brow_spine_uv(self, side='L', params=None):
        """UV polyline of one brow spine, medial -> lateral. The spine runs along the rig's lower brow joint row,
        moved row_blend of the way to the upper row. 'start' and 'end' are positions on that five-joint polyline in
        joint units (0 = InA, 1 = InB, 2 = Mid, 3 = OutA, 4 = OutB): start 0.36 is 36 % of the way from InA to InB
        (just medial of the inner canthus) and end 4.25 is a quarter segment past OutB."""
        P = dict(BROW_SHAPE_DEFAULTS, **(params or {}))
        r2, r1 = np.array(_anchor('BROW_ROW2_UV')), np.array(_anchor('BROW_ROW1_UV'))
        ctrl = r2 + float(P['row_blend']) * (r1 - r2)
        t = np.linspace(float(P['start']), float(P['end']), int(P['points']))
        i = np.clip(np.floor(t).astype(int), 0, len(ctrl) - 2)
        w = (t - i)[:, None]
        uv = ctrl[i] * (1 - w) + ctrl[i + 1] * w               # linear, extrapolating past the last joint
        # light smoothing of the joint polyline's corners
        k = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
        k /= k.sum()
        for d in range(2):
            uv[:, d] = np.convolve(np.pad(uv[:, d], 2, mode='edge'), k, mode='valid')
        return uv if side == 'L' else mirror_uv(uv)

    def brow_spine(self, V, side='L', params=None):
        """World polyline of one brow spine on this character, with the shape offsets: raise_mm (whole brow up),
        arch_mm (extra at the arch, 62 % along), tail_drop_mm (the last third bends down). Returns (points (n, 3),
        up (n, 3) unit in-surface direction toward the forehead, normals (n, 3))."""
        P = dict(BROW_SHAPE_DEFAULTS, **(params or {}))
        V = np.asarray(V, np.float64)
        uv = self.brow_spine_uv(side, P)
        tri, W = self.locate(uv)
        X = (W[:, :, None] * V[self.T[tri]]).sum(1)
        _, _, n = tri_frames(V, self.T[tri])
        tan = _unit(np.gradient(X, axis=0))
        up = np.cross(n, tan)
        up = _unit(np.where((up[:, 2:3] < 0), -up, up))
        s = np.linspace(0, 1, len(X))
        off = (float(P['raise_mm']) + float(P['arch_mm']) * np.exp(-0.5 * ((s - 0.62) / 0.2) ** 2)
               - float(P['tail_drop_mm']) * np.clip((s - 0.66) / 0.34, 0, 1) ** 1.5) * 1e-3
        if np.any(off):
            X = X + up * off[:, None]
            ti, w, q, _ = closest_on_mesh(X, V, self.T)
            X = q
            _, _, n = tri_frames(V, self.T[ti])
            tan = _unit(np.gradient(X, axis=0))
            up = np.cross(n, tan)
            up = _unit(np.where((up[:, 2:3] < 0), -up, up))
        return X, up, n


# ------------------------------------------------------------------------------------------------ strand binding
def bind_strands(P, V, T, tri=None, bary=None, cand=None):
    """Bind strands P (S, K, 3) to the surface: each strand rides the triangle under its root. Stored: the triangle's
    vertex ids, the root's barycentric weights and every point of the strand in that triangle's frame (tangent,
    bitangent, normal), so pose_strands() can rebuild the strand rigidly on a deformed mesh."""
    V = np.asarray(V, np.float64)
    P = np.asarray(P, np.float64)
    if tri is None:
        tri, bary, _, _ = closest_on_mesh(P[:, 0], V, T, cand=cand)
    Tt = T[tri]
    o = (bary[:, :, None] * V[Tt]).sum(1)
    t, b, n = tri_frames(V, Tt)
    d = P - o[:, None, :]
    local = np.stack([(d * t[:, None]).sum(-1), (d * b[:, None]).sum(-1), (d * n[:, None]).sum(-1)], -1)
    return {'tris': Tt, 'bary': bary, 'local': local.astype(np.float32)}


def pose_strands(bind, V1, rigid=True, V0=None, P0=None):
    """Strands on the deformed mesh V1. rigid=True: rotation and translation of the root triangle's frame (brows,
    lashes, short hairs). rigid=False: translation by the root's displacement only (scalp hair, as h1/hairfit.py;
    needs V0 and P0)."""
    V1 = np.asarray(V1, np.float64)
    Tt, w = bind['tris'], bind['bary']
    o = (w[:, :, None] * V1[Tt]).sum(1)
    if not rigid:
        o0 = (w[:, :, None] * np.asarray(V0, np.float64)[Tt]).sum(1)
        return np.asarray(P0, np.float64) + (o - o0)[:, None, :]
    t, b, n = tri_frames(V1, Tt)
    L = bind['local'].astype(np.float64)
    return o[:, None, :] + L[..., 0:1] * t[:, None] + L[..., 1:2] * b[:, None] + L[..., 2:3] * n[:, None]


def sample_triangles(V, T, n, seed=0):
    """Area-uniform samples: points (n, 3), unit normals, triangle index, barycentric weights."""
    rng = np.random.default_rng(seed)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    nrm = np.cross(b - a, c - a)
    area = np.linalg.norm(nrm, axis=1) / 2
    tri = rng.choice(len(T), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    P = (w[:, :, None] * V[T[tri]]).sum(1)
    return P, _unit(nrm[tri]), tri, w
