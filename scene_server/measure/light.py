"""measure.light (P13 D3, service side, venv_tools): the key light's direction and the key/fill ratio
from the face's shading (ruling Q1 of batch 2).

A shading fit over skin-only regions: frozen colour.region_masks' forehead, cheek_R, cheek_L and nose (each 3x3-eroded
and ANDed with the selfie segmenter's face-skin class, so beard and hair are out; the brows are regions of their own,
so they are out too). Each pixel's light Y (scene_light: the Rec.709 luminance of frozen lab.u8_to_lin, re-encoded as
an sRGB code value and mapped back through the neutral tone curve of Blender's AgX view, which is read at run time
from the AgX LUT file of the user's own Blender install: AGX_* and TEXT_NO_LUT below) is fitted as
    Y = A max(0, n . l) + B
with n the normal of the visible face-mesh triangle under the pixel and l the key's unit direction: a grid over l
(GRID_STEP_DEG, then FINE_STEP_DEG around the best), A > 0 and B >= 0 by least squares at each l. The normal is
constant within a triangle, so the least squares run on per-triangle sums (sums(): each used triangle's pixel count
and sum of Y; review M1 of 17 Nov): the fit's memory is at most 898 triangles x the grid's directions, whatever the
image size (a per-pixel matrix took 3.8 GB at a P2 frame's default framing and grew with the pixel count).

Normals: the DETECTED face mesh, i.e. the detection's 468 points (x, y px; z px, MediaPipe's depth) in a camera frame
with y up and z towards the camera, joined by the canonical mesh's triangles (canon.canonical_triangles, the pinned
face_landmarker bundle), rotated into the head frame by the facial matrix (canonical -> camera). Each pixel takes the
nearest triangle over it (triangle_raster: far to near, so a nose in front of a far cheek wins). Head frame: canon.py's
(x the subject's left, y up, z out of the face), so the angles are mh_env's and env.add_light's: key_az_deg =
atan2(l_x, l_z) in [-180, 180) (0 = in front of the face, + = towards the subject's left); the fit's elevation is
asin(l_y) (+ = above).

Returns {key_az_deg, key_el_deg, key_fill_ratio, fit_r2, key_side} (key_side and the None azimuth of a side-only
answer: ROUND B below): key_el_deg is ALWAYS None (not measured; the fixed decision
tree of D3 ruling (a), 16 Nov, below); key_fill_ratio = (A + B) / B, the light on skin facing the
key over the light on skin the key does not reach (at most RATIO_CAP); fit_r2 = the fit's R^2 over the pixels (ruling
Q1 (b)). Not measured, with fixed texts and never a number: fit_r2 below R2_MIN, or little direct
light: key_fill_ratio below RATIO_MIN, whatever the azimuth (no separate |az| > 90 refusal: a key behind the face
plane that reaches the face is measured; D3 ruling (2) of 16 Nov).
Why the tone curve (D3 ruling (a), 16 Nov: designed on the dev renders, the first hold and held-out 1, 103 P1 renders,
2 faces, 5 HDRIs and a grey world): the renders are AgX images, whose highlights are compressed (an inverse-sRGB value
of 0.7 is about 2 in scene light), so the most-lit skin read too dark and the fit lowered a high sun's elevation (mean
-6.1 deg, worst -15.7) and pulled side keys towards the front (az errors to 16.4 deg). A sky / ground fill term
(B + C n_y) and a first-order fill made it worse (el errors to -55 deg: the term trades with the key's elevation); a
fitted power of the values helped less. With AgX undone on dev: az errors at most 7.0 deg (grey), 11.9 (low sun),
9.7 (high sun); a key straight behind the head (sky light only) fits ratio at most 1.78, every front-lit case at
least 5.2, so RATIO_MIN = 3.0 (between them, on a log scale); back-lit keys that rim-light the face fit R^2 at most
0.25, so R2_MIN stays 0.5. Elevation on dev: unbiased on average, but 9-15 deg high for pure side keys. For a photo
(not an AgX image), the curve stands in for its unknown tone curve. Frozen before the fresh held-out hold (sha256
83e9b894...).
The fresh held-out (16 Nov; 3 new HDRIs by the frozen dominance rule, one low sun and two high, x 12 rotations, on
fresh_f1, a v2.1 start face, and identity_v21 L2_0040): every measured azimuth within 15 deg (worst 13.5, mean 3.9;
48 of 72 measured; the refusals 20 poor fits and 4 with little direct light), every sweep monotone, the low sun's
back-lit rotations refused (in every sweep the 4 views with the sun 132-168 deg from the front were refused, and the
2 at 102-108 deg, behind the face plane but reaching it, were measured); the elevation read high (mean +4.1 deg,
worst +13.2; 8 of 48 over 8 deg). So, by the tree fixed before the data, the elevation is not measured: key_el_deg is
None, and the azimuth and the ratio ship. reading() keeps the fit's elevation for the tests; it is never served.
Refused with fixed texts too: no reliable face (or no facial matrix), and too few skin pixels.

ROUND B (the coordinator's ruling on the scoping report): the answer gains key_side, and two kinds of
picture that were refused are answered.
  key_side   'left' / 'right' (the subject's, as + / - azimuth) or 'front' (a measured azimuth within SIDE_FRONT_DEG).
  1. RATIO_MIN 3.0 -> 1.5 for a key the fit puts in front of the face plane (|az| <= BACK_AZ_DEG): azimuth and ratio
     are served. A key the fit puts behind the face plane is served at RATIO_CLEAR 3.0 or more only, as before.
  2. No one key (R^2 under R2_MIN, or a ratio under the floor) and the fit not behind the face plane: a side-only
     answer, key_az_deg and key_fill_ratio None, key_side the brighter cheek's (mean scene light over colour's
     cheek_L and cheek_R masks; each at least SIDE_MIN_PX pixels), where the brighter is over SIDE_CHEEKS x the other.
     Cheeks more even than that: refused as before.
  3. The back-light case (the fit behind the face plane without a clear key): refused, TEXT_BEHIND.
Fitted on the train blocks (3,964 photos of 2,216 people; tools/r3b/laptop/round_b/fit_light.py), where a truth is
known for 1,159: a grey world's lamps (their net direction), or a lamp-free place whose key direction other people's
well-fitted photos agree on (turned by the photo's rotation). There: rule 1 served 80 photos lit from the side,
azimuth error median 10.2 deg (lamp-free places; 90 % within 23), 2 over 40 deg; rule 2 served 75, the side wrong in
4 (5 %). Places whose key is behind the head: 133 of 174 refused; of the 41 answered about half give the side the
key is not on (the face is lit by the rest of the place there). HELD-OUT people (dev, eval, the test blocks and
Round A's laptop photos; 1,003 photos, a truth for 262): rule 1 served 22 lit from the side, error median 10.3 deg,
90 % within 24.9, none over 40; rule 2 served 13, none wrong; behind: 31 of 38 refused, 7 answered, 4 of them
wrong. Two photos of one person under one light (a near-front view and a close-up; 282 held-out pairs): both
answered in 199 (127 before), never with opposite sides, no two azimuths over 40 deg apart.
"""
import hashlib
import math
import os

import numpy as np

from . import canon as CN
from . import colour as CO
from . import lab as LAB
from . import registry
from . import rules

NAME = 'measure.light'
SKIN = ('forehead', 'cheek_R', 'cheek_L', 'nose')
MIN_PX = 1000
R2_MIN = 0.5
RATIO_MIN = 1.5                       # Round B (3.0 before): the floor for a key in front of the face plane
RATIO_CLEAR = 3.0                     # the floor for a key the fit puts behind the face plane (the floor before)
BACK_AZ_DEG = 90.0
RATIO_CAP = 50.0
SIDE_CHEEKS = 1.15                    # a side-only answer: the brighter cheek's light over the other's, more than this
SIDE_MIN_PX = 50
SIDE_FRONT_DEG = 15.0
SIDES = ('left', 'front', 'right')    # key_side: the subject's left (+ azimuth), in front, the subject's right
CHEEKS = ('cheek_L', 'cheek_R')
# The tone curve undone: the neutral axis of Blender's AgX Base (sRGB) view. It is read at run time from the AgX LUT
# of the user's own Blender 5.2.3 install (AGX_LUT_NAME: a 3D LUT of 57 nodes per axis, shipped with Blender under
# GPL-3.0-or-later). This repository includes neither the file nor any value read from it. The curve is the mean of
# r, g and b at the LUT's 57 diagonal nodes (r = g = b), rounded to 7 decimals (read_curve), on the LUT's log2 input
# encoding (AGX_LOG2). The LUT's output is power-2.4 encoded, and the display encoding is sRGB.
# Where the file is looked for (lut_path): $CHARGEN_AGX_LUT, the file itself; else beside the Blender binary, at
# <the binary's folder>/5.2/datafiles/colormanagement/luts/AgX_Base_sRGB.cube, the binary being $CHARGEN_BLENDER or
# backend.py's default (<repository>/vendor/blender/blender-5.2.3-linux-x64/blender). The file's bytes must hash to
# AGX_CUBE_SHA256, and the 57 values read from them to AGX_CURVE_SHA256 (their little-endian float64 bytes): the
# measure was calibrated on exactly that curve. No such file, or another file: every light call is refused before
# anything is read from the image (TEXT_NO_LUT, a Defect: the agent sees a fixed reason, and the detail says what to
# install or set). The curve is read once per process. The measure client passes both variables to the service.
AGX_LUT_ENV = 'CHARGEN_AGX_LUT'
BLENDER_ENV = 'CHARGEN_BLENDER'
AGX_LUT_NAME = 'AgX_Base_sRGB.cube'
AGX_LUT_DIR = ('5.2', 'datafiles', 'colormanagement', 'luts')     # under the folder of the Blender 5.2.3 binary
BLENDER_DEFAULT = ('vendor', 'blender', 'blender-5.2.3-linux-x64', 'blender')     # under the repository (backend.py)
AGX_CUBE_SHA256 = 'e707a36f3e90ee79bc342332febf91334c02ce3974cac700ece00ca9d4507491'
AGX_CURVE_SHA256 = '446e48de434b979d8fbbe123bb5beaa40461c41e9dbd2b38008929cda262fe0a'
AGX_SIZE = 57                         # LUT_3D_SIZE: nodes per axis, so the curve has 57 values
AGX_MAX_BYTES = 16 << 20              # a larger file is not the LUT
# The LUT's input: log2 of the scene light, from 10 stops under mid grey (0.18) to 15 stops over it (the LUT file's
# header gives the stops). The two ends are rounded as Blender's colour configuration writes them (5 and 10 decimals).
AGX_STOPS = (-10.0, 15.0)
AGX_LOG2 = (round(math.log2(0.18) + AGX_STOPS[0], 5), round(math.log2(0.18) + AGX_STOPS[1], 10))
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRID_STEP_DEG, FINE_STEP_DEG = 3.0, 0.5
EL_RANGE_DEG = (-60.0, 87.0)
REC709 = (0.2126, 0.7152, 0.0722)

TEXT_NO_FACE = ("light: no face was found reliably in {iid}; the light is read from the face's shading, so render it "
                "in view")
TEXT_FEW = ('light: too few skin pixels on the forehead, cheeks and nose in {iid} to read the light (hidden, covered '
            'or out of frame); the light is not measured in this image')
TEXT_POOR_FIT = ('light: the face shading in {iid} does not fit one key light well enough to read it; the light is not '
                 'measured in this image')
TEXT_BEHIND = ('light: little direct light reaches the face in {iid} (the key is behind the head, or the light is '
               'flat); the light is not measured in this image')
# the detail of the Defect when the AgX LUT cannot be used (server side; {why}: LutError's text)
TEXT_NO_LUT = ('measure.light needs the AgX tone curve file of Blender 5.2.3, ' + AGX_LUT_NAME + ' ({why}). Install '
               'Blender 5.2.3 and set $' + BLENDER_ENV + ' to its blender binary (the file is then <the binary\'s '
               'folder>/' + '/'.join(AGX_LUT_DIR) + '/' + AGX_LUT_NAME + '), or set $' + AGX_LUT_ENV + ' to the '
               'file. It is read from your install at run time; this repository does not include it')


class LutError(ValueError):
    """The AgX LUT cannot be used: no file, another file, or not a 3D LUT of AGX_SIZE nodes."""


def _srgb_encode(y):
    y = np.clip(y, 0.0, 1.0)
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055)


def lut_path():
    """Where the AgX LUT is looked for: $CHARGEN_AGX_LUT when set, else beside the Blender binary (the comment at
    AGX_LUT_ENV)."""
    p = os.environ.get(AGX_LUT_ENV)
    if p:
        return os.path.abspath(os.path.expanduser(p))
    blender = os.environ.get(BLENDER_ENV) or os.path.join(_REPO, *BLENDER_DEFAULT)
    return os.path.join(os.path.dirname(os.path.realpath(blender)), *AGX_LUT_DIR, AGX_LUT_NAME)


def read_curve(path, sha256=AGX_CUBE_SHA256, size=AGX_SIZE):
    """The neutral axis of the .cube 3D LUT at path: the mean of r, g and b at each of its `size` diagonal nodes
    (r = g = b; a .cube file lists r fastest, then g, then b), rounded to 7 decimals, as a tuple of floats. LutError:
    no regular file, bytes whose sha256 is not `sha256`, or not a 3D LUT of `size` nodes on the domain 0 to 1."""
    if not os.path.isfile(path):
        raise LutError(f'no file at {path}')
    try:
        with open(path, 'rb') as f:
            raw = f.read(AGX_MAX_BYTES + 1)
    except OSError as e:
        raise LutError(f'{path} cannot be read ({type(e).__name__})')
    got = hashlib.sha256(raw).hexdigest()
    if got != sha256:
        raise LutError(f'{path}: sha256 {got[:12]} is not the pinned {sha256[:12]}')
    n, dom, rows = None, {'DOMAIN_MIN': (0.0,) * 3, 'DOMAIN_MAX': (1.0,) * 3}, []
    try:
        for ln in raw.decode('ascii').splitlines():
            t = ln.split()
            if not t or t[0].startswith('#') or t[0] == 'TITLE':
                continue
            if t[0] == 'LUT_3D_SIZE' and len(t) == 2:
                n = int(t[1])
            elif t[0] in dom and len(t) == 4:
                dom[t[0]] = tuple(float(v) for v in t[1:])
            elif len(t) == 3:
                rows.append(t)
            else:
                raise ValueError('an unknown line')
        if n != size or len(rows) != size ** 3 or dom != {'DOMAIN_MIN': (0.0,) * 3, 'DOMAIN_MAX': (1.0,) * 3}:
            raise ValueError(f'not {size} nodes per axis on the domain 0 to 1')
        i = np.arange(size)
        v = np.array([rows[k] for k in i * (1 + size + size * size)], np.float64)
    except (UnicodeDecodeError, ValueError) as e:
        raise LutError(f'{path}: not a 3D LUT of {size} nodes ({e})')
    if not np.all(np.isfinite(v)):
        raise LutError(f'{path}: not a 3D LUT of {size} nodes (a value is not finite)')
    return tuple(float(x) for x in np.round(v.mean(1), 7))


def curve_sha256(curve):
    """sha256 of a curve's values as little-endian float64 bytes (AGX_CURVE_SHA256 pins the LUT's)."""
    return hashlib.sha256(np.asarray(curve, '<f8').tobytes()).hexdigest()


def lut_curve():
    """The AgX LUT's curve, read from lut_path() and checked against both pins; LutError says why not."""
    path = lut_path()
    c = read_curve(path)
    if curve_sha256(c) != AGX_CURVE_SHA256:
        raise LutError(f'{path}: the curve read from it is not the pinned one')
    return c


def _nodes(curve):
    """(log2 allocation x, PNG code value) of a curve's nodes, strictly increasing (a flat top kept once)."""
    x = np.linspace(0.0, 1.0, len(curve))
    code = _srgb_encode(np.asarray(curve, np.float64) ** 2.4)
    keep = np.concatenate([[True], np.diff(code) > 1e-9])
    return x[keep], code[keep]


_CURVE = {}                           # 'nodes': (x, code) of the curve undone, once read


def use_curve(curve):
    """Undo `curve` (AGX_SIZE values from 0 to 1, non-decreasing, as read_curve gives them) in place of the LUT's;
    None: read the LUT at the next use. The tests' stand-in curve comes in here."""
    _CURVE.clear()
    if curve is None:
        return
    c = np.asarray(curve, np.float64)
    if c.shape != (AGX_SIZE,) or not np.all(np.isfinite(c)) or c.min() < 0.0 or c.max() > 1.0 or \
            np.any(np.diff(c) < 0.0):
        raise ValueError(f'a curve is {AGX_SIZE} non-decreasing values from 0 to 1')
    _CURVE['nodes'] = _nodes(c)


def curve_nodes():
    """(x, code) of the curve undone: the LUT's, read once per process (or use_curve's). No usable LUT: a Defect
    ('a missing input') whose detail, TEXT_NO_LUT, says why and what to install or set."""
    if 'nodes' not in _CURVE:
        try:
            c = lut_curve()
        except LutError as e:
            raise rules.Defect('a missing input', TEXT_NO_LUT.format(why=e))
        _CURVE['nodes'] = _nodes(c)
    return _CURVE['nodes']


def scene_light(lin):
    """Scene light (up to the exposure's scale) of Rec.709 luminances of frozen lab.u8_to_lin values: their sRGB code
    values, mapped back through AgX's neutral tone curve."""
    xs, code = curve_nodes()
    x = np.interp(_srgb_encode(np.asarray(lin, np.float64)), code, xs)
    lo, hi = AGX_LOG2
    return np.power(2.0, x * (hi - lo) + lo)


def display_of(y):
    """The inverse of scene_light (tests: a synthetic face painted as an AgX image): scene light -> the linear Rec.709
    value lab.u8_to_lin gives back."""
    xs, code = curve_nodes()
    lo, hi = AGX_LOG2
    x = (np.log2(np.clip(np.asarray(y, np.float64), 2.0 ** lo, None)) - lo) / (hi - lo)
    c = np.interp(x, xs, code)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def unit(az_deg, el_deg):
    """Head-frame unit vectors of (az, el) in degrees (broadcast)."""
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.stack(np.broadcast_arrays(np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)), -1)


def _grid(az, el):
    A, E = np.meshgrid(np.asarray(az, np.float64), np.asarray(el, np.float64), indexing='ij')
    return A.ravel(), E.ravel()


def sums(tri, y):
    """The fit's sufficient statistics over the selected pixels (tri: each pixel's triangle, y: its light): the used
    triangles (sorted), their pixel counts and sums of y, the pixels' sum of y^2 and their total sum of squares."""
    tri = np.asarray(tri, np.int64)
    y = np.asarray(y, np.float64)
    c = np.bincount(tri, minlength=CN.N_TRIS).astype(np.float64)
    s = np.bincount(tri, weights=y, minlength=CN.N_TRIS)
    used = np.flatnonzero(c)
    return used, c[used], s[used], float((y * y).sum()), float(((y - y.mean()) ** 2).sum())


def fit(n, st, az, el):
    """The best (az, el, A, B, r2) of Y = A max(0, n.l) + B over directions (az, el) (1-d arrays); A > 0, B >= 0.
    n: (k, 3) normals of st's k used triangles (st = sums()); every pixel of a triangle shares its normal, so the
    per-direction sums over pixels are the counts and sums of y times the triangle's shading."""
    _used, c, s, syy, tss = st
    D = unit(az, el)
    S = np.clip(n @ D.T, 0.0, None)                                    # (used triangles, directions)
    m, sy = float(c.sum()), float(s.sum())
    Ss, Sss, Ssy = c @ S, c @ (S * S), s @ S
    det = Sss * m - Ss * Ss
    with np.errstate(divide='ignore', invalid='ignore'):
        A = (Ssy * m - Ss * sy) / det
        Bc = (Sss * sy - Ss * Ssy) / det
        rss = syy - 2 * A * Ssy - 2 * Bc * sy + A * A * Sss + 2 * A * Bc * Ss + Bc * Bc * m
    rss = np.where(np.isfinite(A) & np.isfinite(Bc) & (A > 0) & (Bc >= 0), rss, np.inf)
    k = int(np.argmin(rss))
    if not math.isfinite(float(rss[k])) or tss <= 0:
        return None
    return float(az[k]), float(el[k]), float(A[k]), float(Bc[k]), 1.0 - float(rss[k]) / tss


def solve(nh, st):
    """The coarse grid, then the fine grid around its best: (az, el, A, B, r2) or None. nh: (898, 3) normals of
    every triangle; st = sums()."""
    n = nh[st[0]]
    lo, hi = EL_RANGE_DEG
    best = fit(n, st, *_grid(np.arange(-180.0, 180.0, GRID_STEP_DEG), np.arange(lo, hi + 1e-9, GRID_STEP_DEG)))
    if best is None:
        return None
    a0, e0 = best[0], best[1]
    off = np.arange(-GRID_STEP_DEG, GRID_STEP_DEG + 1e-9, FINE_STEP_DEG)
    az = (a0 + off + 180.0) % 360.0 - 180.0
    el = np.clip(e0 + off, lo, hi)
    return fit(n, st, *_grid(az, np.unique(el))) or best


def normals_head(det):
    """(898, 3) head-frame unit normals of the detection's face-mesh triangles, and their mean depth (larger =
    farther), or None without a facial matrix."""
    mat = det.get('mat')
    if mat is None:
        return None
    T = CN.canonical_triangles()
    pts = np.asarray(det['pts'], np.float64)[:CN.N_VERTS]
    z = np.asarray(det['z'], np.float64)[:CN.N_VERTS]
    G = np.stack([pts[:, 0], -pts[:, 1], -z], 1)                       # y up, z towards the camera (px)
    nrm = np.cross(G[T[:, 1]] - G[T[:, 0]], G[T[:, 2]] - G[T[:, 0]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    if float(np.median(nrm[:, 2])) < 0:                                 # outward = towards the camera, most of them
        nrm = -nrm
    R = np.asarray(mat, np.float64)[:3, :3]
    return nrm @ R, z[T].mean(1)                                        # R^T n: canonical (head) frame


def triangle_raster(pts, depth, shape):
    """(H, W) int32: the nearest face-mesh triangle under each pixel, -1 for none. Each triangle is filled straight
    into the raster with its own index, far to near, so the nearer one wins (review N6: no full-frame pass per
    triangle)."""
    import cv2
    T = CN.canonical_triangles()
    P = np.round(np.asarray(pts, np.float64)[:CN.N_VERTS] * 8).astype(np.int32)
    ras = np.full(shape, -1, np.int32)
    for t in np.argsort(-depth, kind='stable'):
        cv2.fillConvexPoly(ras, P[T[t]], int(t), shift=3)
    return ras


def inputs(ctx, image, cheeks=None):
    """(nh, tri, Y): every triangle's head-frame normal (898, 3), and each selected skin pixel's triangle and scene
    light; or the body's refusal (no reliable face, too few skin pixels). cheeks (a dict, filled): the mean scene
    light of each cheek's pixels (CHEEKS; a cheek under SIDE_MIN_PX pixels is left out)."""
    det = ctx.det(image)
    if det is None or not det.get('found') or det.get('mat') is None:
        ctx.refuse(TEXT_NO_FACE.format(iid=image.id))
    rgb = ctx.rgb(image)
    shape = rgb.shape[:2]
    nh, depth = normals_head(det)
    masks = CO.region_masks(det['pts'], ctx.seg(image), shape)
    sel = np.zeros(shape, bool)
    for r in SKIN:
        sel |= masks[r]
    ras = triangle_raster(det['pts'], depth, shape)
    sel &= ras >= 0
    if int(sel.sum()) < MIN_PX:
        ctx.refuse(TEXT_FEW.format(iid=image.id))
    lin = LAB.u8_to_lin(rgb)
    lum = lin[..., 0] * REC709[0] + lin[..., 1] * REC709[1] + lin[..., 2] * REC709[2]
    if cheeks is not None:
        for r in CHEEKS:
            mk = masks[r] & (ras >= 0)
            if int(mk.sum()) >= SIDE_MIN_PX:
                cheeks[r] = float(np.mean(scene_light(lum[mk])))
    return nh, ras[sel], scene_light(lum[sel])


def side_of(az):
    """key_side of a measured azimuth."""
    return SIDES[1] if abs(az) < SIDE_FRONT_DEG else SIDES[0] if az > 0 else SIDES[2]


def cheek_side(cheeks):
    """The side of the brighter cheek ('left' / 'right', the subject's), or None: a cheek not read, or the two
    within SIDE_CHEEKS of each other."""
    a, b = (cheeks.get(k) for k in CHEEKS)
    if a is None or b is None or min(a, b) <= 0:
        return None
    if max(a, b) <= SIDE_CHEEKS * min(a, b):
        return None
    return SIDES[0] if a > b else SIDES[2]


def decide(az, ratio, r2, cheeks):
    """What a fit (its azimuth, ratio and R^2) and the cheeks' light give: ('key', side) the azimuth and the ratio
    are served; ('side', side) the side alone; ('refuse', text). The module text's ROUND B."""
    poor = r2 < R2_MIN
    if not poor and (ratio >= RATIO_CLEAR or (ratio >= RATIO_MIN and abs(az) <= BACK_AZ_DEG)):
        return 'key', side_of(az)
    if abs(az) > BACK_AZ_DEG:                                           # the back-light case
        return 'refuse', TEXT_BEHIND
    side = cheek_side(cheeks)
    if side is None:
        return 'refuse', TEXT_POOR_FIT if poor else TEXT_BEHIND
    return 'side', side


def reading(ctx, image):
    """(az, el, ratio, r2, side) of the shading fit, or the body's refusal. el is internal: the body serves None.
    A side-only answer (Round B, the module text): az, el and ratio are None. The tone curve first: without a usable
    AgX LUT, nothing is read from the image (curve_nodes' Defect)."""
    curve_nodes()
    cheeks = {}
    nh, tri, Y = inputs(ctx, image, cheeks)
    got = solve(nh, sums(tri, Y))
    if got is None:
        ctx.refuse(TEXT_POOR_FIT.format(iid=image.id))
    az, el, A, B, r2 = got
    ratio = RATIO_CAP if B <= A / (RATIO_CAP - 1.0) else (A + B) / B
    kind, what = decide(az, ratio, r2, cheeks)
    if kind == 'refuse':
        ctx.refuse(what.format(iid=image.id))
    if kind == 'key':
        return az, el, ratio, r2, what
    return None, None, None, r2, what


@registry.body(NAME)
def light(ctx, image):
    az, _el, ratio, r2, side = reading(ctx, image)
    return {'key_az_deg': None if az is None else _r(az, 1), 'key_el_deg': None,
            'key_fill_ratio': None if ratio is None else _r(ratio, 2), 'fit_r2': _r(r2, 3), 'key_side': side}


def _r(x, nd):
    y = round(float(x), nd)
    return 0.0 if y == 0 else y
