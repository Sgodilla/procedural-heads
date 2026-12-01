"""Facial-hair regions of the MetaHuman head, defined ONCE in UV space on the shared topology. chargen mh_beard,
2026-11-10. Pure numpy.

Every MetaHuman head has the same faces and the same UV layout (mh_hair/mh_topology.py), so a polygon drawn in UV is
the same anatomical place on every character. REGIONS_UV holds seven polygons for the subject's LEFT half (u >= 0.5);
the right half is the mirror u -> 1 - u. A polygon whose first and last points lie on the midline (u = 0.5) is closed
along the midline, and that closing edge is not a border (moustache, soul patch, chin and neck run across the middle).
The polygons, EXCLUDE_UV, BARE_UV and the UV boxes of the lower face are drawn on one head's UV layout, so they are
not in this repository either: they come from the anchor file's BEARD_REGIONS_UV, BEARD_EXCLUDE_UV, BEARD_BARE_UV
and BEARD_BOXES_UV sets (mh_hair/build_mh_anchors.py --drawn), read on first use (regions_uv(), exclude_uv(),
bare_points(), boxes_uv()); without the file they refuse with the same "not built" message.

  moustache    nose base -> upper vermilion border, out past the mouth corner (the "tails")
  soul_patch   under the middle of the lower lip
  chin         mentolabial fold -> round the chin -> 8 mm under it; up to the mouth corners at the sides
  jaw          a band on both sides of the mandible border, chin -> jaw angle -> front of the ear lobe
  cheeks       above the jaw band, up to a natural cheek line (moustache corner -> sideburn)
  sideburns    in front of the ear, from the top of the scalp's sideburn tongue (mh_topology.HAIRLINE_UV: the
               region overlaps the whole tongue) down to the jaw band; with scalp hair, mh_beard.grow takes out the
               scalp faces that carry hair and fills the ones the groom left bare (no gap, no double layer)
  neck         under the mandible border down to the larynx
EXCLUDE_UV: the lip vermilion (no root ever lands on it, whatever the parameters say).

The polygons were drawn on mh01 over its base-colour map and its geometry, with the rig's own skin joints as guides
(FACIAL_L_Sideburn1-6, FACIAL_L_Jawline*, FACIAL_C_Chin*, FACIAL_*_Lip*Skin, FACIAL_*_UnderChin, FACIAL_*_Neck*).
ANCHOR_JOINTS names those joints and the regions each must lie in. Their UVs on a real head are read off a
MetaHuman head, so they are not in this repository: mh_hair/build_mh_anchors.py measures them on your own MetaHuman
export (the nearest skin point of each joint, then its UV) into mh_anchor_uv_v1.json, and anchor_uv() reads them
back through mh_topology.anchor_set(). Without that file anchor_uv() refuses with a "not built" message. A region
check maps the anchors onto another character and measures the distance to that character's own joints, and says
which regions each joint must lie in. One sideburn border point is the hairline's 'sideburn_front' point: the polygon
names it ('hairline:sideburn_front') and Regions reads it from the same file.

Soft edges are in MILLIMETRES on the character's own surface: a polygon's border is mapped onto the head as a 3D
polyline, a point's signed distance d to it (positive inside) gives the weight smoothstep(0, soft_mm, d + grow_mm
+ edge noise). So the polygon is the outer limit of growth, the weight reaches 1 soft_mm inside it, grow_mm > 0 widens
a region and < 0 shrinks it from every side; trim_mm moves one named border only ('neckline': the neck's lower
border up, 'cheekline': the cheek line down).

  rg = Regions(topo, V)                          # borders of this character (once per head)
  W = rg.weights(uv, X, params)                  # {region: (n,) weight 0..1} at surface points X with UVs uv
  Wv = rg.vertex_weights(params)                 # the same per mesh vertex (skin tint)
"""
import os
import sys

import numpy as np

REGION_NAMES = ('moustache', 'soul_patch', 'chin', 'jaw', 'cheeks', 'sideburns', 'neck')
EXCLUDE_NAMES = ('lips',)
# places that must stay bare, as UV points (the middle of each lip, a nostril, the nose tip, the ear, the cheekbone,
# under the eye); a point may be a landmark of the anchor file ('lmk:nose_tip', read by bare_uv())
BARE_NAMES = ('upper_lip', 'lower_lip', 'lip_side', 'nostril', 'nose_tip', 'ear', 'cheekbone', 'under_eye')
# UV boxes on the folded left half: 'vertex' (vertex_weights), 'lower_face' (lower_face_tris), 'skin' (skin_tris) are
# (u_max, v_min, v_max); 'skin_cut' (u_max, v_min) is taken out of the skin box (the eyes and the nose bridge)
BOX_NAMES = ('vertex', 'lower_face', 'skin', 'skin_cut')
# parts of a border that a style trims by a distance: (region, first point, last point) of its polygon
BORDER_PARTS = {'neckline': ('neck', 9, 18), 'cheekline': ('cheeks', 0, 5)}
SOFT_MM = {'moustache': 2.5, 'soul_patch': 2.5, 'chin': 4.0, 'jaw': 5.0, 'cheeks': 7.0, 'sideburns': 3.5, 'neck': 8.0}
# rig skin joints of the subject's left side and centre, with the regions each must lie in: (joint, expect). expect =
# regions of which at least one must hold the joint, () = the joint must lie in no region, None = no membership rule
# (distance test only). Their UVs come from anchor_uv().
ANCHOR_JOINTS = (
    ('FACIAL_C_LipUpperSkin', ('moustache',)), ('FACIAL_L_LipUpperSkin', ('moustache',)),
    ('FACIAL_L_LipUpperOuterSkin', ('moustache',)), ('FACIAL_C_LipLowerSkin', ('soul_patch',)),
    ('FACIAL_C_Chin1', ('chin',)), ('FACIAL_C_Chin2', ('chin',)), ('FACIAL_C_Chin3', ('chin',)),
    ('FACIAL_L_Chin2', ('chin',)), ('FACIAL_L_ChinSide', ('chin',)), ('FACIAL_L_Jawline1', ('jaw',)),
    ('FACIAL_L_Jawline2', ('jaw',)), ('FACIAL_L_12IPV_Jawline5', ('jaw',)), ('FACIAL_L_JawBulge', ('jaw',)),
    ('FACIAL_L_CheekLower1', ('cheeks',)), ('FACIAL_L_CheekLower2', ('cheeks',)),
    ('FACIAL_L_Masseter', ('cheeks', 'sideburns')), ('FACIAL_L_JawRecess', ('sideburns',)),
    ('FACIAL_L_Sideburn5', None), ('FACIAL_L_Sideburn6', None), ('FACIAL_C_UnderChin', ('neck',)),
    ('FACIAL_L_UnderChin', ('neck', 'jaw')), ('FACIAL_L_NeckA1', ('neck',)), ('FACIAL_C_12IPV_NeckB1', ('neck',)),
    ('FACIAL_L_Nostril', ()), ('FACIAL_L_CheekOuter1', ()), ('FACIAL_L_CheekInner2', ()), ('FACIAL_L_Ear', ()),
    ('FACIAL_C_NeckB', ()), ('FACIAL_L_NeckB2', ()),
)


def mirror_u(uv):
    """UV folded onto the left half (u >= 0.5)."""
    uv = np.array(uv, np.float64)
    uv[..., 0] = 0.5 + np.abs(uv[..., 0] - 0.5)
    return uv


def _topology():
    try:
        import mh_topology
    except ImportError:                                  # mh_hair is not on sys.path: it sits beside this folder
        sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mh_hair'))
        import mh_topology
    return mh_topology


def _poly(poly):
    """A drawn polygon in this module's types: (u, v) tuples, 'hairline:<name>' strings kept."""
    return tuple(p if isinstance(p, str) else (float(p[0]), float(p[1])) for p in poly)


def regions_uv():
    """REGIONS_UV: {region: polygon} in REGION_NAMES order, from the anchor file (BEARD_REGIONS_UV)."""
    r = _topology().anchor_set('BEARD_REGIONS_UV')
    return {k: _poly(r[k]) for k in REGION_NAMES}


def exclude_uv():
    """EXCLUDE_UV: {'lips': polygon}, from the anchor file (BEARD_EXCLUDE_UV)."""
    r = _topology().anchor_set('BEARD_EXCLUDE_UV')
    return {k: _poly(r[k]) for k in EXCLUDE_NAMES}


def bare_points():
    """BARE_UV: {name: (u, v) or 'lmk:<name>'} in BARE_NAMES order, from the anchor file (BEARD_BARE_UV)."""
    r = _topology().anchor_set('BEARD_BARE_UV')
    return {k: r[k] if isinstance(r[k], str) else (float(r[k][0]), float(r[k][1])) for k in BARE_NAMES}


def boxes_uv():
    """The lower-face UV boxes {name: tuple} (BOX_NAMES), from the anchor file (BEARD_BOXES_UV)."""
    r = _topology().anchor_set('BEARD_BOXES_UV')
    return {k: tuple(float(x) for x in r[k]) for k in BOX_NAMES}


def __getattr__(name):
    if name == 'REGIONS_UV':
        return regions_uv()
    if name == 'EXCLUDE_UV':
        return exclude_uv()
    if name == 'BARE_UV':
        return bare_points()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def anchor_uv():
    """((joint, u, v, expect), ...) in ANCHOR_JOINTS order, from the anchor file (mh_hair/build_mh_anchors.py)."""
    uv = _topology().anchor_set('BEARD_ANCHOR_UV')
    missing = [n for n, _ in ANCHOR_JOINTS if n not in uv]
    if missing:
        raise ValueError(f'the anchor file has no UV for {", ".join(missing)}; build it again with '
                         'mh_hair/build_mh_anchors.py')
    return tuple((n, float(uv[n][0]), float(uv[n][1]), e) for n, e in ANCHOR_JOINTS)


def bare_uv():
    """BARE_UV with the named landmark read from the anchor file."""
    pts = bare_points()
    names = [v for v in pts.values() if isinstance(v, str)]
    lmk = _topology()._anchor('LMK_UV') if names else {}
    return {k: lmk[v.split(':', 1)[1]] if isinstance(v, str) else v for k, v in pts.items()}


def resolve_points(poly):
    """A polygon with every 'hairline:<name>' entry replaced by that hairline point from the anchor file."""
    if not any(isinstance(p, str) for p in poly):
        return poly
    hl = {n: (u, v) for n, u, v in _topology()._anchor('HAIRLINE_UV')}
    return tuple(hl[p.split(':', 1)[1]] if isinstance(p, str) else p for p in poly)

def _smooth(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0 + 1e-300), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def points_in_polygon(pts, poly):
    """Even-odd test, vectorised (as mh_topology.points_in_polygon)."""
    pts = np.asarray(pts, np.float64)
    poly = np.asarray(poly, np.float64)
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x0, y0 = poly[:, 0][None], poly[:, 1][None]
    x1, y1 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    cond = (y0 > y) != (y1 > y)
    with np.errstate(divide='ignore', invalid='ignore'):
        xi = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return (cond & (x < xi)).sum(1) % 2 == 1


def border_uv(poly, step=0.004):
    """The border of a left-half polygon as dense UV points: every edge except a closing edge on the midline."""
    P = np.asarray(poly, np.float64)
    n = len(P)
    out = []
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        if abs(a[0] - 0.5) < 1e-9 and abs(b[0] - 0.5) < 1e-9:
            continue                                            # the midline is not a border
        m = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
        out.append(a[None] + (b - a)[None] * np.linspace(0, 1, m)[:, None])
    return np.concatenate(out)


def dist_to_points(X, B, chunk=2048):
    """Distance from each X (n, 3) to the nearest of the points B (m, 3). Float64 about B's centre: in float32 at
    world coordinates (1.5 m) the squared-distance cancellation is good to half a millimetre only."""
    B = np.asarray(B, np.float64)
    c = B.mean(0)
    B = B - c
    X = np.asarray(X, np.float64) - c
    bb = (B * B).sum(1)
    out = np.empty(len(X), np.float64)
    for s in range(0, len(X), chunk):
        x = X[s:s + chunk]
        d2 = (x * x).sum(1)[:, None] + bb[None] - 2.0 * (x @ B.T)
        out[s:s + chunk] = np.sqrt(np.maximum(d2.min(1), 0.0))
    return out


def wave_noise(X, wavelength, seed, octaves=2):
    """Smooth noise in about -1..1 at points X (n, 3): a sum of random plane waves (wavelength in metres)."""
    rng = np.random.default_rng([int(seed), 911])
    X = np.asarray(X, np.float64)
    out = np.zeros(len(X))
    tot = 0.0
    for o in range(octaves):
        lam = float(wavelength) / (2 ** o)
        amp = 0.5 ** o
        for _ in range(6):
            k = rng.standard_normal(3)
            k *= 2 * np.pi / lam / np.linalg.norm(k)
            out += amp * np.sin(X @ k + rng.uniform(0, 2 * np.pi))
        tot += amp * 6
    return out / np.sqrt(tot * 3.0)                             # roughly unit range for six waves per octave


def uv_to_world(topo, uv, V, cand, k=8):
    """UV points -> surface points of this character, looking only at the triangles `cand` (indices into topo.T):
    the k triangles with the nearest UV centroids, then the one the point is inside (or nearest to being inside).
    A point no candidate holds falls back to mh_topology's full search."""
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    TUV = topo.TUV[cand]
    C = TUV.mean(1).astype(np.float32)
    x = uv.astype(np.float32)
    d2 = (x * x).sum(1)[:, None] + (C * C).sum(1)[None] - 2.0 * (x @ C.T)
    n = len(uv)
    best = np.full(n, -np.inf)
    out_t = np.zeros(n, np.int64)
    out_w = np.zeros((n, 3))
    r = np.arange(n)
    for _ in range(min(k, len(C))):
        j = d2.argmin(1)
        d2[r, j] = np.inf
        a, b, c = TUV[j, 0], TUV[j, 1], TUV[j, 2]
        v0, v1, v2 = b - a, c - a, uv - a
        den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        den = np.where(np.abs(den) < 1e-18, 1e-18, den)
        vv = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) / den
        ww = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) / den
        w3 = np.stack([1 - vv - ww, vv, ww], 1)
        mn = w3.min(1)
        up = mn > best
        best = np.where(up, mn, best)
        out_t[up] = j[up]
        out_w[up] = w3[up]
    tri = np.asarray(cand)[out_t]
    bad = best < -1e-3
    if bad.any():
        t2, w2 = topo.locate(uv[bad])
        tri[bad] = t2
        out_w[bad] = w2
    W = np.clip(out_w, 0.0, None)
    W /= W.sum(1, keepdims=True)
    return (W[:, :, None] * np.asarray(V, np.float64)[topo.T[tri]]).sum(1)


class Regions:
    """The seven regions on one character: 3D borders (both sides) and weights at surface points."""

    def __init__(self, topo, V, regions=None, exclude=None, step=0.004):
        self.topo = topo
        self.V = np.asarray(V, np.float64)
        self.poly = {k: np.asarray(resolve_points(v), np.float64) for k, v in (regions or regions_uv()).items()}
        self.excl = {k: np.asarray(resolve_points(v), np.float64) for k, v in (exclude or exclude_uv()).items()}
        self.border = {}
        cand = self.lower_face_tris(pad=0.03)
        for k, p in {**self.poly, **self.excl}.items():
            b = border_uv(p, step)
            bm = b.copy()
            bm[:, 0] = 1.0 - bm[:, 0]
            self.border[k] = uv_to_world(topo, np.concatenate([b, bm]), self.V, cand)
        self.part = {}
        for k, (reg, i0, i1) in BORDER_PARTS.items():
            pts = self.poly[reg][i0:i1 + 1]
            b = np.concatenate([pts[i][None] + (pts[i + 1] - pts[i])[None] * np.linspace(0, 1, max(2, int(np.ceil(np.linalg.norm(pts[i + 1] - pts[i]) / step)) + 1))[:, None]
                                for i in range(len(pts) - 1)])
            bm = b.copy()
            bm[:, 0] = 1.0 - bm[:, 0]
            self.part[k] = (reg, uv_to_world(topo, np.concatenate([b, bm]), self.V, cand))

    def signed_mm(self, name, uv, X):
        """Signed distance (mm, positive inside) of surface points X (n, 3) with UVs uv (n, 2) to a region's border."""
        poly = self.poly.get(name)
        if poly is None:
            poly = self.excl[name]
        inside = points_in_polygon(mirror_u(uv), poly)
        d = dist_to_points(X, self.border[name]) * 1e3
        return np.where(inside, d, -d)

    def weights(self, uv, X, params=None, seed=0):
        """{region: weight (n,)} at surface points. params: {'soft_mm': {region: mm}, 'grow_mm': {region: mm},
        'trim_mm': {'neckline': mm, 'cheekline': mm} (the neck's lower border moved up / the cheek line moved down
        by that distance, the rest of the region untouched), 'edge_noise_mm': amplitude of the irregular border,
        'edge_noise_wavelength_mm', 'lip_margin_mm'}. The lips are cut out of every region (roots: at the vermilion
        border; the skin tint, which lives on mesh vertices, lip_margin_mm outside it)."""
        p = params or {}
        soft = dict(SOFT_MM, **(p.get('soft_mm') or {}))
        grow = p.get('grow_mm') or {}
        amp = float(p.get('edge_noise_mm', 0.0))
        nz = wave_noise(X, float(p.get('edge_noise_wavelength_mm', 6.0)) * 1e-3, seed) * amp if amp > 0 else 0.0
        keep = np.ones(len(X))
        lm = float(p.get('lip_margin_mm', 0.0))                  # > 0: the cut is complete this far outside the lips
        for k in self.excl:
            keep *= 1.0 - _smooth(-0.3, 0.3, self.signed_mm(k, uv, X) + lm)
        W = {}
        for k in self.poly:
            d = self.signed_mm(k, uv, X) + float(grow.get(k, 0.0)) + nz
            W[k] = _smooth(0.0, max(float(soft[k]), 1e-3), d) * keep
        for part, mm in (p.get('trim_mm') or {}).items():
            if part in self.part and float(mm) > 0:
                reg, B = self.part[part]
                dp = dist_to_points(X, B) * 1e3 - float(mm) + nz
                W[reg] = W[reg] * _smooth(0.0, max(float(soft[reg]), 1e-3), dp)
        return W

    def vertex_weights(self, params=None, seed=0):
        """The weights at the mesh vertices of the lower face (zeros elsewhere): {region: (nv,) float32}."""
        topo = self.topo
        uvm = mirror_u(np.nan_to_num(topo.vuv, nan=-1.0))
        b = boxes_uv()['vertex']
        ids = np.nonzero(topo.outer & (uvm[:, 0] < b[0]) & (uvm[:, 1] > b[1]) & (uvm[:, 1] < b[2]))[0]
        W = self.weights(topo.vuv[ids], self.V[ids], params, seed)
        out = {}
        for k, w in W.items():
            a = np.zeros(topo.nv, np.float32)
            a[ids] = w
            out[k] = a
        return out

    def lower_face_tris(self, pad=0.0):
        """Indices into topo.T of the triangles that can carry facial hair (UV box round all regions)."""
        c = mirror_u(self.topo.TUV.mean(1))
        b = boxes_uv()['lower_face']
        return np.nonzero((c[:, 0] < b[0] + pad) & (c[:, 1] > b[1] - pad) & (c[:, 1] < b[2] + pad))[0]

    def skin_tris(self):
        """The triangles facial hair can touch near its roots: the lower-face box without the eyes and the nose
        bridge (indices into topo.T)."""
        c = mirror_u(self.topo.TUV.mean(1))
        bx = boxes_uv()
        b, cut = bx['skin'], bx['skin_cut']
        eyes = (c[:, 1] > cut[1]) & (c[:, 0] < cut[0])
        return np.nonzero((c[:, 0] < b[0]) & (c[:, 1] > b[1]) & (c[:, 1] < b[2]) & ~eyes)[0]

    def areas_cm2(self, n=60000, seed=3, params=None):
        """Area of each region on this character (weight > 0.5) and of their union, by area samples. cm2."""
        import mh_topology as mt
        cand = self.lower_face_tris()
        T = self.topo.T[cand]
        X, _, tri, w = mt.sample_triangles(self.V, T, n, seed)
        uv = (w[:, :, None] * self.topo.TUV[cand][tri]).sum(1)
        a = self.V[T]
        tot = float(np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1).sum() / 2) * 1e4
        W = self.weights(uv, X, params)
        out = {k: round(tot * float((v > 0.5).mean()), 2) for k, v in W.items()}
        out['union'] = round(tot * float((np.max(np.stack(list(W.values())), 0) > 0.5).mean()), 2)
        return out
