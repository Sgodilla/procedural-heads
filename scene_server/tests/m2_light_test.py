"""P13 D3: measure.light (light.py), the key light's direction and the key/fill ratio from the face's shading.
Runs IN venv_tools' interpreter (cv2 for the frozen colour masks; m2_run.py re-runs it there).
    <venv_tools>/bin/python -I -B scene_server/tests/m2_light_test.py      (m2_run.py --tools)
  Body      synthetic faces: MediaPipe's canonical face projected (orthographic, a known head rotation), each pixel
            shaded Y = A max(0, n . l) + B in scene light with n the CANONICAL mesh's own triangle normal (not the
            body's: the GL flip, the depth sign and the facial matrix are checked against an independent frame),
            painted grey through a stand-in tone curve (light.display_of on STAND_IN: not Blender's AgX curve); no
            MetaHuman data. Known lights recovered, the head turn removed, the sign conventions, the fixed refusals
            (no face, too few pixels, a poor fit, little direct light). Round B: the floor RATIO_MIN 1.5 for a key
            in front of the face plane and RATIO_CLEAR 3.0 for one behind it, key_side, the side-only answer from
            the cheeks and the back-light refusal.
            key_el_deg is always None (the fresh held-out's outcome); the fit's elevation is checked via reading().
            Review of 17 Nov: the per-triangle fit against the old per-pixel fit, its memory on 600,000 skin pixels
            (a child process under an address-space limit), the nearest triangle winning where the mesh overlaps
            (an independent depth test), an azimuth near +-180, and a coloured face (the Rec.709 weights).
  Spec      the registry row (built, flat, its five keys) and MEASURE_MODULES.
  Lut       the AgX LUT loader (read_curve) on small stand-in .cube files the test writes, the files it refuses,
            where it looks (lut_path), every call refused without the LUT, and Blender's own LUT when it is found
            ($CHARGEN_AGX_LUT, or beside $CHARGEN_BLENDER; that test skips otherwise).
  Client    the real spec through MeasureClient on an in-process Dispatcher; the leak scan on P3-key records.
"""
import math
import os
import sys
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_common as C  # noqa: E402
from m2_service_test import ASSETS_OK, ASSETS_WHY, test_assets  # noqa: E402
import numpy as np  # noqa: E402
from measure import canon  # noqa: E402
from measure import colour as CO  # noqa: E402
from measure import lab as LAB  # noqa: E402
from measure import light as L  # noqa: E402
from measure import colour_body, pose, readout  # noqa: E402,F401  (every MEASURE_MODULES body bound)
from measure import shape_body  # noqa: E402,F401
from measure import face_fit_body  # noqa: E402,F401  (the fitter round)
from measure import hair_read_body  # noqa: E402,F401  (fit.4)
MC, SV, rules, registry = C.MC, C.SV, C.rules, C.registry
W, H = 768, 1024                                           # a P2 frame
SCALE, CENTRE = 26.0, (384.0, 520.0)                       # px per cm; the canonical origin's pixel
if ASSETS_OK:
    SV.repoint_assets(test_assets())                       # the worktree has no assets/: the main tree's, copied
# The tests' tone curve, a stand-in that is clearly NOT Blender's AgX curve: Reinhard's y / (1 + y), a textbook curve,
# sampled on 57 log2 nodes from 10 stops under mid grey (0.18) to 15 over it and power-2.4 encoded, as the LUT's
# neutral axis is. The tests paint faces and read them back through it; Blender's file is never needed for that.
STAND_IN_LOG2 = (math.log2(0.18) - 10.0, math.log2(0.18) + 15.0)


def reinhard(y):
    y = np.asarray(y, np.float64)
    return y / (1.0 + y)


STAND_IN = tuple(float(v) for v in reinhard(2.0 ** np.linspace(*STAND_IN_LOG2, L.AGX_SIZE)) ** (1 / 2.4))
L.use_curve(STAND_IN)


def rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])


def rot_x(deg):
    a = math.radians(deg)
    return np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])


def detection(Rh=None, scale=SCALE):
    """A detection of the canonical face turned by Rh (canonical -> GL camera: x right, y up, z towards the camera),
    projected orthographically: pts (478, 2) px, z px (MediaPipe's: larger = farther), mat (4, 4)."""
    Rh = np.eye(3) if Rh is None else Rh
    G = canon.canonical_mesh() @ Rh.T * scale
    pts = np.zeros((478, 2))
    pts[:468, 0] = CENTRE[0] + G[:, 0]
    pts[:468, 1] = CENTRE[1] - G[:, 1]
    pts[468:] = pts[[33, 133, 362, 263, 1, 4, 10, 152, 61, 291]]       # iris points: unused by the light
    z = np.zeros(478)
    z[:468] = -G[:, 2]
    mat = np.eye(4)
    mat[:3, :3] = Rh
    return {'pts': pts, 'z': z, 'mat': mat, 'found': True, 'n_found': 9, 'pose': (0.0, 0.0, 0.0)}


def true_normals():
    """(898, 3) outward unit normals of the canonical mesh's triangles, in the head frame (from the mesh alone)."""
    V, T = canon.canonical_mesh(), canon.canonical_triangles()
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n if float(np.median(n[:, 2])) > 0 else -n


def lin_to_u8(y):
    y = np.clip(y, 0.0, 1.0)
    s = np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055)
    return np.round(s * 255.0).astype(np.uint8)


WARM, COOL = np.array([1.5, 0.9, 0.6]), np.array([0.6, 1.0, 1.6])     # key-lit and fill-lit skin colours


def lum709(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def scene(az, el, A=0.55, B=0.08, Rh=None, noise=0.0, seed=0, scale=SCALE, seg=None, coloured=False):
    """(rgb, det, seg): the face lit by a key at (az, el) in the HEAD frame plus a flat fill B. coloured: the skin
    goes from COOL (fill only) to WARM (full key) with the key's share of the light, each pixel's colour scaled to a
    Rec.709 luminance of 1, so the luminance is the grey face's and only the right channel weights read it."""
    det = detection(Rh, scale)
    Rh = det['mat'][:3, :3]
    depth = det['z'][canon.canonical_triangles()].mean(1)
    ras = L.triangle_raster(det['pts'], depth, (H, W))
    n = true_normals()
    y = np.full((H, W), 0.02)
    m = ras >= 0
    y[m] = A * np.clip(n[ras[m]] @ L.unit(az, el), 0.0, None) + B
    if noise:
        y = y + np.random.default_rng(seed).normal(0.0, noise, y.shape)
    if coloured:
        t = np.zeros((H, W))
        t[m] = np.clip((y[m] - B) / A, 0.0, 1.0)
        chroma = COOL + t[..., None] * (WARM - COOL)
        chroma /= lum709(chroma)[..., None]
        rgb = lin_to_u8(L.display_of(y)[..., None] * chroma)
        return rgb, det, np.full((H, W), CO.FACE_SKIN, np.uint8) if seg is None else seg
    rgb = np.repeat(lin_to_u8(L.display_of(y))[..., None], 3, 2)
    return rgb, det, np.full((H, W), CO.FACE_SKIN, np.uint8) if seg is None else seg


class Img:
    def __init__(self, iid='r1'):
        self.id, self.kind, self.tier, self.view, self.version = iid, 'render', 'P2', 'front', 1
        self.size, self.shot, self.sha256 = [W, H], C.shot_m1('hdri'), iid * 8


class Ctx(SV.Ctx):
    def __init__(self, data):
        super().__init__(None, {})
        self.data = data

    def rgb(self, img):
        return self.data[img.id][0]

    def det(self, img):
        return self.data[img.id][1]

    def seg(self, img):
        return self.data[img.id][2]


def light(data, iid='r1'):
    return L.light(Ctx({iid: data}), image=Img(iid))


def got(test, data, iid='r1'):
    """light(), with a refusal failing the test (a face that must be measured)."""
    try:
        return light(data, iid)
    except SV._Refuse as e:
        test.fail(f'refused: {e}')


def el_of(data, iid='r1'):
    """The fit's internal elevation (reading()); the body never serves it."""
    return L.reading(Ctx({iid: data}), image=Img(iid))[1]


def refused(test, fn):
    """The refusal text; anything else (a value, a defect, another exception) fails the test."""
    try:
        fn()
    except SV._Refuse as e:
        return str(e)
    except Exception as e:                                 # noqa: BLE001
        test.fail(f'not a refusal: {type(e).__name__}: {str(e)[:120]}')
    test.fail('no refusal')


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


@unittest.skipUnless(ASSETS_OK, ASSETS_WHY)
class Body(unittest.TestCase):
    def test_known_lights_are_recovered(self):
        """Keys in front, to the sides, above, below and behind the face plane (but reaching it): az (and the fit's
        internal el) within 1.5 deg, the ratio (A + B) / B within 5 %, R^2 near 1; key_el_deg is None."""
        for az, el in ((0, 0), (40, 20), (-60, 10), (25, -20), (-15, 45), (110, 15)):
            v = light(scene(az, el))
            self.assertLess(abs(wrap(v['key_az_deg'] - az)), 1.5, (az, el, v))
            self.assertIsNone(v['key_el_deg'])
            self.assertLess(abs(el_of(scene(az, el)) - el), 1.5, (az, el))
            self.assertAlmostEqual(v['key_fill_ratio'], (0.55 + 0.08) / 0.08, delta=0.05 * (0.55 + 0.08) / 0.08)
            self.assertGreater(v['fit_r2'], 0.95)

    def test_the_head_turn_is_removed(self):
        """A key fixed in the head frame reads the same under a turned and tilted head (the facial matrix)."""
        for Rh in (rot_y(30.0), rot_y(-25.0) @ rot_x(12.0)):
            v = light(scene(35, 15, Rh=Rh))
            self.assertLess(abs(wrap(v['key_az_deg'] - 35)), 1.5, v)
            self.assertLess(abs(el_of(scene(35, 15, Rh=Rh)) - 15), 1.5)

    def test_sign_conventions(self):
        """Independent of the fit: a key at +az (the subject's left) brightens the image's right half of the face
        (a front view mirrors the subject); the body says +az. A key above (+el) brightens the forehead over the
        chin; the fit says +el (internal: never served)."""
        rgb, det, _ = scene(60, 0)
        pts = det['pts']
        mid = int(round(CENTRE[0]))
        face = rgb[..., 0].astype(float)
        left_cheek, right_cheek = pts[425], pts[205]                     # the subject's left / right cheek
        self.assertGreater(left_cheek[0], mid)                           # the subject's left is image right
        self.assertGreater(face[int(left_cheek[1]), int(left_cheek[0])], face[int(right_cheek[1]), int(right_cheek[0])])
        self.assertGreater(light((rgb, det, _))['key_az_deg'], 0)
        rgb, det, s = scene(0, 40)
        fh, ch = det['pts'][151], det['pts'][199]                        # forehead, chin
        self.assertGreater(int(rgb[int(fh[1]), int(fh[0]), 0]), int(rgb[int(ch[1]), int(ch[0]), 0]))
        self.assertGreater(el_of((rgb, det, s)), 0)

    def test_little_direct_light_is_not_measured(self):
        """Round B (3.0 whatever the azimuth before): a key in front of the face plane is measured from a
        ratio of RATIO_MIN 1.5; under it, with the cheeks near even (a key near the front), the light is refused."""
        self.assertEqual((L.RATIO_MIN, L.RATIO_CLEAR, L.BACK_AZ_DEG, L.R2_MIN), (1.5, 3.0, 90.0, 0.5))
        B = 0.1
        for ratio, measured in ((1.35, False), (1.65, True), (2.7, True), (3.3, True)):
            data = scene(20, 10, A=(ratio - 1.0) * B, B=B)
            if measured:
                v = light(data)
                self.assertAlmostEqual(v['key_fill_ratio'], ratio, delta=0.1)
                self.assertLess(abs(v['key_az_deg'] - 20), 1.5)
                self.assertEqual(v['key_side'], 'left')
            else:
                self.assertEqual(refused(self, lambda: light(data)), L.TEXT_BEHIND.format(iid='r1'))

    def test_a_weak_key_behind_the_face_plane_is_refused(self):
        """Round B, the back-light case: a key the fit puts behind the face plane is served from RATIO_CLEAR 3.0
        only (the rule before), and under it the picture is refused: no side-only answer either."""
        B = 0.1
        for ratio, measured in ((1.65, False), (2.7, False), (3.3, True)):
            data = scene(-115, 10, A=(ratio - 1.0) * B, B=B)
            if measured:
                v = light(data)
                self.assertLess(abs(wrap(v['key_az_deg'] + 115)), 2.0, v)
                self.assertEqual(v['key_side'], 'right')
            else:
                self.assertEqual(refused(self, lambda: light(data)), L.TEXT_BEHIND.format(iid='r1'))
        noisy = scene(-130, 10, A=0.3, B=0.2, noise=0.3)                # a poor fit behind the plane: refused too
        self.assertEqual(refused(self, lambda: light(noisy)), L.TEXT_BEHIND.format(iid='r1'))

    def test_a_side_only_answer(self):
        """Round B: no one key (a poor fit, or a ratio under the floor) with one cheek clearly brighter: the side,
        and no azimuth or ratio. The side is the subject's (as the azimuth's sign)."""
        self.assertEqual((L.SIDE_CHEEKS, L.SIDE_MIN_PX, L.SIDES), (1.15, 50, ('left', 'front', 'right')))
        for data, side in ((scene(60, 10, A=0.3, B=0.2, noise=0.3), 'left'),         # a poor fit
                           (scene(-60, 10, A=0.3, B=0.2, noise=0.3), 'right'),
                           (scene(60, 10, A=0.035, B=0.1), 'left'),                  # a good fit, ratio 1.35
                           (scene(-60, 10, A=0.035, B=0.1), 'right')):
            v = light(data)
            self.assertEqual((v['key_az_deg'], v['key_el_deg'], v['key_fill_ratio'], v['key_side']),
                             (None, None, None, side), v)
            self.assertIs(type(v['fit_r2']), float)
            self.assertEqual(rules.value_problems(registry.spec(L.NAME), v), [])
        even = scene(0, 10, A=0.3, B=0.2, noise=0.3)                     # a poor fit with even cheeks: refused
        self.assertEqual(refused(self, lambda: light(even)), L.TEXT_POOR_FIT.format(iid='r1'))

    def test_the_side_of_the_cheeks_and_of_an_azimuth(self):
        self.assertEqual([L.side_of(a) for a in (0.0, 14.9, -14.9, 15.0, -15.0, 115.0, -179.0)],
                         ['front', 'front', 'front', 'left', 'right', 'left', 'right'])
        c = L.cheek_side
        self.assertEqual(c({'cheek_L': 1.16, 'cheek_R': 1.0}), 'left')
        self.assertEqual(c({'cheek_L': 1.0, 'cheek_R': 1.16}), 'right')
        self.assertIsNone(c({'cheek_L': 1.15, 'cheek_R': 1.0}))          # not over SIDE_CHEEKS
        self.assertIsNone(c({'cheek_L': 1.0, 'cheek_R': 1.14}))
        self.assertIsNone(c({'cheek_L': 2.0}))                           # a cheek not read
        self.assertIsNone(c({'cheek_L': 2.0, 'cheek_R': 0.0}))
        self.assertIsNone(c({}))
        rgb, det, seg = scene(60, 10, A=0.035, B=0.1)                    # a cheek under SIDE_MIN_PX pixels: no side
        cheeks = {}
        L.inputs(Ctx({'r1': (rgb, det, seg)}), Img('r1'), cheeks)
        self.assertEqual(sorted(cheeks), ['cheek_L', 'cheek_R'])
        self.assertGreater(cheeks['cheek_L'], 1.15 * cheeks['cheek_R'])

    def test_a_key_behind_the_face_plane_is_measured(self):
        """Ruling (2): no separate |az| > 90 refusal: a key behind the face plane that reaches the face is read."""
        v = light(scene(-115, 10, A=0.6, B=0.05))
        self.assertLess(abs(wrap(v['key_az_deg'] + 115)), 2.0, v)

    def test_a_poor_fit_is_not_measured(self):
        data = scene(20, 10, A=0.02, B=0.4, noise=0.08)
        self.assertEqual(refused(self, lambda: light(data)), L.TEXT_POOR_FIT.format(iid='r1'))

    def test_no_face(self):
        rgb, det, seg = scene(0, 0)
        for d in (None, dict(det, found=False), dict(det, mat=None)):
            self.assertEqual(refused(self, lambda: light((rgb, d, seg))), L.TEXT_NO_FACE.format(iid='r1'))

    def test_too_few_skin_pixels(self):
        small = scene(0, 0, scale=4.0)
        self.assertEqual(refused(self, lambda: light(small)), L.TEXT_FEW.format(iid='r1'))
        rgb, det, _ = scene(0, 0)
        no_skin = np.zeros((H, W), np.uint8)                             # the segmenter finds no face skin
        self.assertEqual(refused(self, lambda: light((rgb, det, no_skin))), L.TEXT_FEW.format(iid='r1'))

    def test_skin_only(self):
        """The fit reads face skin only: a bright patch outside the face-skin class changes nothing."""
        rgb, det, seg = scene(30, 10)
        v0 = got(self, (rgb, det, seg))
        seg2, rgb2 = seg.copy(), rgb.copy()
        y0, x0 = int(det['pts'][425][1]), int(det['pts'][425][0])
        seg2[y0 - 30:y0 + 30, x0 - 30:x0 + 30] = 0                       # not face skin (a beard, a hand)
        rgb2[y0 - 30:y0 + 30, x0 - 30:x0 + 30] = 255
        v1 = got(self, (rgb2, det, seg2))
        self.assertLess(abs(v1['key_az_deg'] - v0['key_az_deg']), 1.0)
        self.assertLess(abs(v1['fit_r2'] - v0['fit_r2']), 0.02)

    def test_values_are_plain(self):
        v = light(scene(-30, 5))
        self.assertEqual(tuple(v), registry.all_specs()[L.NAME]['keys'])
        for k, x in v.items():
            if k == 'key_el_deg':
                self.assertIsNone(x)                                     # not measured (type 'none')
                continue
            if k == 'key_side':
                self.assertEqual(x, 'right')
                continue
            self.assertIs(type(x), float, k)
            self.assertTrue(math.isfinite(x), k)
        self.assertEqual(rules.value_problems(registry.spec(L.NAME), v), [])
        self.assertEqual(L._r(-0.04, 1), 0.0)
        self.assertEqual(str(L._r(-0.04, 1)), '0.0')                      # never a negative zero

    def test_elevation_is_never_served(self):
        """The fresh held-out's outcome (D3 ruling (a)'s tree): key_el_deg is None for every measured light, while
        the fit's elevation is read (and would be right on these synthetic faces)."""
        for az, el in ((0, 30), (50, -10), (-70, 45)):
            v = light(scene(az, el))
            self.assertEqual(list(v), ['key_az_deg', 'key_el_deg', 'key_fill_ratio', 'fit_r2', 'key_side'])
            self.assertIsNone(v['key_el_deg'])
            self.assertTrue(all(type(v[k]) is float for k in ('key_az_deg', 'key_fill_ratio', 'fit_r2')))

    def test_the_tone_curve_is_undone(self):
        """scene_light inverts display_of over the faces' range; it is monotone; it undoes the stand-in curve as the
        test computes it (Reinhard's y / (1 + y), within the 57 nodes' interpolation: under 1 %, so 2 % here); the
        log2 encoding is 10 stops under mid grey to 15 over it; the same face painted as plain sRGB (no tone curve)
        reads a different ratio (the curve matters)."""
        y = np.array([0.003, 0.02, 0.1, 0.18, 0.5, 1.0, 2.0, 4.0])
        np.testing.assert_allclose(L.scene_light(L.display_of(y)), y, rtol=1e-6)
        c = np.linspace(0.0, 1.0, 2001)
        self.assertTrue(np.all(np.diff(L.scene_light(c)) >= 0))
        np.testing.assert_allclose(L.scene_light(reinhard(y)), y, rtol=0.02)
        self.assertEqual(L.AGX_STOPS, (-10.0, 15.0))
        np.testing.assert_allclose(L.AGX_LOG2, STAND_IN_LOG2, atol=1e-5)
        rgb, det, seg = scene(30, 10)
        plain = np.repeat(lin_to_u8(np.clip(L.scene_light(LAB.u8_to_lin(rgb[..., 0])), 0, 1))[..., None], 3, 2)
        self.assertNotAlmostEqual(light((plain, det, seg))['key_fill_ratio'], light((rgb, det, seg))['key_fill_ratio'],
                                  delta=0.5)

    def test_fit_is_exact_on_its_own_model(self):
        """fit(): noiseless Y = A max(0, n . l) + B on the grid's own direction gives A, B and R^2 = 1."""
        n = true_normals()
        y = 0.4 * np.clip(n @ L.unit(30.0, 12.0), 0.0, None) + 0.1
        st = L.sums(np.arange(len(n)), y)                              # one pixel per triangle
        az, el, A, B, r2 = L.fit(n, st, np.array([0.0, 30.0, -30.0]), np.array([12.0, 12.0, 12.0]))
        self.assertEqual((az, el), (30.0, 12.0))
        self.assertAlmostEqual(A, 0.4, places=9)
        self.assertAlmostEqual(B, 0.1, places=9)
        self.assertAlmostEqual(r2, 1.0, places=9)


    def test_fit_matches_the_per_pixel_fit(self):
        """Review M1: the per-triangle sums give the old per-pixel fit's direction, A, B and R^2 (1e-9 relative) on
        the test faces' own inputs (the old fit here, its directions in chunks so the test stays small)."""
        for case in ((0, 0), (40, 20), (-115, 10), (25, -20)):
            nh, tri, Y = L.inputs(Ctx({'r1': scene(*case, noise=0.01)}), Img('r1'))
            self.assertGreater(len(Y), 30000)
            new = L.solve(nh, L.sums(tri, Y))
            old = per_pixel_solve(nh[tri], Y)
            self.assertEqual(new[:2], old[:2], case)
            for a, b in zip(new[2:], old[2:]):
                self.assertLess(abs(a - b), 1e-9 * max(abs(b), 1e-6), case)

    def test_fit_memory_is_bounded(self):
        """Review M1: sums() and solve() on 600,000 skin pixels (a 3000 x 4000 reference at the default framing) in a
        child process: under an address-space limit of its size + 1.5 GiB (a per-pixel matrix would need 29 GB and
        fail), numpy's traced peak under 256 MiB, and the key found."""
        import json
        import subprocess
        ss = os.path.dirname(os.path.dirname(os.path.abspath(L.__file__)))
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        p = subprocess.run([sys.executable, '-I', '-B', '-c', MEMORY_CHILD, ss, '600000'], capture_output=True,
                           text=True, timeout=300, env=env)
        self.assertEqual(p.returncode, 0, p.stderr[-600:])
        out = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertLess(out['peak_mib'], 256.0, out)
        self.assertLess(abs(wrap(out['az'] - 30.0)), 1.0, out)

    def test_the_nearest_triangle_wins(self):
        """Review R3: where the mesh overlaps itself (the head turned 65 deg: the nose over the far cheek), a pixel
        takes the nearest triangle (smallest mean depth) of those that contain it, by an independent test at whole
        pixels at least 1 px inside or outside every triangle's edges."""
        det = detection(rot_y(65.0))
        T = canon.canonical_triangles()
        depth = det['z'][T].mean(1)
        ras = L.triangle_raster(det['pts'], depth, (H, W))
        V = det['pts'][:468][T]                                           # (898, 3, 2)
        lo, hi = np.floor(det['pts'][:468].min(0)).astype(int), np.ceil(det['pts'][:468].max(0)).astype(int)
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1, 2), np.arange(lo[1], hi[1] + 1, 2))
        q = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64)
        e0, e1 = V, np.roll(V, -1, axis=1)                                # each triangle's 3 edges
        ed = e1 - e0
        area = np.sign(ed[:, 0, 0] * ed[:, 1, 1] - ed[:, 0, 1] * ed[:, 1, 0])
        rel = q[:, None, None, :] - e0[None]
        dist = area[None, :, None] * (ed[None, ..., 0] * rel[..., 1] - ed[None, ..., 1] * rel[..., 0]) / \
            (np.linalg.norm(ed, axis=-1)[None] + 1e-12)
        dmin = dist.min(-1)                                               # (points, triangles)
        inside, unsure = dmin > 1.0, np.abs(dmin) <= 1.0
        keep = (inside.sum(1) >= 2) & ~unsure.any(1)
        self.assertGreater(int(keep.sum()), 100)                          # the overlap is there
        for i in np.flatnonzero(keep):
            cand = np.flatnonzero(inside[i])
            want = int(cand[np.argmin(depth[cand])])
            self.assertEqual(int(ras[int(q[i, 1]), int(q[i, 0])]), want, q[i])

    def test_an_azimuth_near_180(self):
        """Review R6: a key 179.5 deg from the front (behind and above the head: it still lights the top of the face)
        reads 179.5 inside [-180, 180): the fine grid around the coarse -180 wraps."""
        n = true_normals()
        y = 0.5 * np.clip(n @ L.unit(179.5, 55.0), 0.0, None) + 0.05
        az, el, A, B, r2 = L.solve(n, L.sums(np.arange(len(n)), y))
        self.assertTrue(-180.0 <= az < 180.0, az)
        self.assertLess(abs(wrap(az - 179.5)), 0.6, az)
        self.assertLess(abs(el - 55.0), 1.0, el)

    def test_a_coloured_face(self):
        """Review R7: skin whose colour follows the key's share of the light (warm where lit, cool in the fill) with
        the grey face's Rec.709 luminance reads the grey face's key and ratio."""
        for az, el in ((40, 20), (-60, 10)):
            v = got(self, scene(az, el, coloured=True))
            self.assertLess(abs(wrap(v['key_az_deg'] - az)), 1.5, (az, el, v))
            self.assertAlmostEqual(v['key_fill_ratio'], (0.55 + 0.08) / 0.08, delta=0.05 * (0.55 + 0.08) / 0.08)


MEMORY_CHILD = r"""
import json, resource, sys, tracemalloc
sys.path.insert(0, sys.argv[1])
import numpy as np
from measure import light as L
size = [int(x.split()[1]) * 1024 for x in open('/proc/self/status') if x.startswith('VmSize:')][0]
resource.setrlimit(resource.RLIMIT_AS, (size + (3 << 29), size + (3 << 29)))
npx = int(sys.argv[2])
rng = np.random.default_rng(0)
n = rng.normal(size=(898, 3))
n[:, 2] = np.abs(n[:, 2]) + 0.5
n /= np.linalg.norm(n, axis=1, keepdims=True)
tri = rng.integers(0, 898, npx)
y = 0.5 * np.clip(n[tri] @ L.unit(30.0, 10.0), 0.0, None) + 0.1 + rng.normal(0.0, 0.01, npx)
tracemalloc.start()
got = L.solve(n, L.sums(tri, y))
peak = tracemalloc.get_traced_memory()[1]
print(json.dumps({'peak_mib': peak / 2 ** 20, 'az': got[0], 'el': got[1]}))
"""


def per_pixel_solve(n, y, chunk=250):
    """The fit before review M1 (per pixel), its directions in chunks: the reference for the per-triangle sums."""
    def fit(az, el):
        D = L.unit(az, el)
        m, sy = float(len(y)), float(y.sum())
        Ss, Sss, Ssy = np.empty(len(az)), np.empty(len(az)), np.empty(len(az))
        for i in range(0, len(az), chunk):
            S = np.clip(n @ D[i:i + chunk].T, 0.0, None)
            Ss[i:i + chunk], Sss[i:i + chunk], Ssy[i:i + chunk] = S.sum(0), (S * S).sum(0), (S * y[:, None]).sum(0)
        det = Sss * m - Ss * Ss
        with np.errstate(divide='ignore', invalid='ignore'):
            A = (Ssy * m - Ss * sy) / det
            Bc = (Sss * sy - Ss * Ssy) / det
            rss = float((y * y).sum()) - 2 * A * Ssy - 2 * Bc * sy + A * A * Sss + 2 * A * Bc * Ss + Bc * Bc * m
        rss = np.where(np.isfinite(A) & np.isfinite(Bc) & (A > 0) & (Bc >= 0), rss, np.inf)
        k = int(np.argmin(rss))
        tss = float(((y - y.mean()) ** 2).sum())
        return float(az[k]), float(el[k]), float(A[k]), float(Bc[k]), 1.0 - float(rss[k]) / tss
    lo, hi = L.EL_RANGE_DEG
    best = fit(*L._grid(np.arange(-180.0, 180.0, L.GRID_STEP_DEG), np.arange(lo, hi + 1e-9, L.GRID_STEP_DEG)))
    off = np.arange(-L.GRID_STEP_DEG, L.GRID_STEP_DEG + 1e-9, L.FINE_STEP_DEG)
    return fit(*L._grid((best[0] + off + 180.0) % 360.0 - 180.0, np.unique(np.clip(best[1] + off, lo, hi))))


@unittest.skipUnless(ASSETS_OK, ASSETS_WHY)
class Spec(unittest.TestCase):
    def test_the_row(self):
        s = registry.all_specs()[L.NAME]
        self.assertEqual(s['status'], 'built')
        self.assertEqual(s['layout'], 'flat')
        self.assertEqual(s['keys'], ('key_az_deg', 'key_el_deg', 'key_fill_ratio', 'fit_r2', 'key_side'))
        self.assertEqual(s['types'], {'key_az_deg': 'num_or_none', 'key_el_deg': 'none',
                                      'key_fill_ratio': 'num_or_none', 'fit_r2': 'num', 'key_side': 'str'})
        v = {'key_az_deg': 10.0, 'key_el_deg': None, 'key_fill_ratio': 5.0, 'fit_r2': 0.9, 'key_side': 'front'}
        self.assertEqual(rules.value_problems(s, v), [])
        self.assertEqual(rules.value_problems(s, dict(v, key_az_deg=None, key_fill_ratio=None, key_side='left')), [])
        self.assertNotEqual(rules.value_problems(s, dict(v, key_side=None)), [])     # a side is always given
        self.assertNotEqual(rules.value_problems(s, dict(v, fit_r2=None)), [])
        self.assertNotEqual(rules.value_problems(s, dict(v, key_el_deg=12.0)), [])   # a number there is a problem (N1)
        self.assertIn('measure.light', registry.MEASURE_MODULES)
        self.assertEqual(registry.spec_problems(), [])
        self.assertIs(registry.BODIES[L.NAME], L.light)
        self.assertEqual(registry.bind_problems(), [])


# A stand-in .cube file the Lut tests write (NOT Blender's LUT): node (r, g, b) holds one function of each channel's
# input level, a different one per channel, so only the mean of the three is the neutral axis.
CUBE_CHANNELS = (lambda t: t ** 0.9, lambda t: 0.95 * t ** 0.8, lambda t: 0.9 * t ** 1.1)


def stand_in_cube(name, n=5, size_line=None, domain_max='1 1 1', extra=''):
    """(path, sha256, neutral axis) of a small stand-in .cube 3D LUT under the temp root, r fastest as .cube files
    list it; the neutral axis is the test's own: the mean of the three channels at each level."""
    t = np.linspace(0.0, 1.0, n)
    lines = ['TITLE "stand-in"', '# written by m2_light_test: not a Blender file', 'DOMAIN_MIN 0 0 0',
             f'DOMAIN_MAX {domain_max}', size_line or f'LUT_3D_SIZE {n}']
    for b in range(n):
        for g in range(n):
            for r in range(n):
                lines.append(' '.join(f'{f(t[k]):.9f}' for f, k in zip(CUBE_CHANNELS, (r, g, b))))
    data = ('\n'.join(lines) + '\n' + extra).encode('ascii')
    path = C.inside(os.path.join(C.TMP(), name))
    with open(path, 'wb') as fh:
        fh.write(data)
    import hashlib
    axis = [sum(float(f'{f(x):.9f}') for f in CUBE_CHANNELS) / 3.0 for x in t]
    return path, hashlib.sha256(data).hexdigest(), axis


class NoRead(Ctx):
    """A context whose image is never to be read: a call refused for the tone curve stops before the image."""

    def __init__(self):
        super().__init__({})

    def rgb(self, img):
        raise AssertionError('the image was read')

    det = seg = rgb


class Lut(unittest.TestCase):
    """The AgX LUT loader and the refusal without it (no MediaPipe files needed: nothing reads a face here)."""

    def tearDown(self):
        L.use_curve(STAND_IN)                              # the other tests' curve, whatever a test here set

    def test_the_loader_reads_the_neutral_axis(self):
        """read_curve: the mean of r, g and b at each diagonal node (r = g = b), rounded to 7 decimals."""
        path, sha, axis = stand_in_cube('lut_ok.cube')
        got = L.read_curve(path, sha256=sha, size=5)
        self.assertEqual(len(got), 5)
        self.assertTrue(all(type(v) is float and round(v, 7) == v for v in got), got)
        np.testing.assert_allclose(got, axis, rtol=0.0, atol=1e-7)
        self.assertEqual(L.read_curve(path, sha256=sha, size=5), got)
        self.assertEqual(L.curve_sha256(got), L.curve_sha256(list(got)))
        self.assertNotEqual(L.curve_sha256(got), L.curve_sha256(got[:-1] + (got[-1] + 1e-7,)))

    def test_the_loader_refuses_other_files(self):
        """No file, bytes that are not the pinned ones, another node count, a line that is not a LUT row, another
        domain: each a LutError that says which."""
        path, sha, _axis = stand_in_cube('lut_ok.cube')
        cases = [(lambda: L.read_curve(path + '.none', sha256=sha, size=5), 'no file at'),
                 (lambda: L.read_curve(path, size=5), 'is not the pinned'),          # Blender's pin, not this file's
                 (lambda: L.read_curve(path, sha256=sha), 'not a 3D LUT of 57 nodes'),
                 (lambda: L.read_curve(path, sha256=sha, size=4), 'not a 3D LUT of 4 nodes')]
        for name, kw in (('lut_short.cube', {'size_line': 'LUT_3D_SIZE 4'}),
                         ('lut_line.cube', {'extra': '0.5 0.5\n'}),
                         ('lut_domain.cube', {'domain_max': '2 2 2'}),
                         ('lut_nan.cube', {'extra': ''})):
            p, s, _a = stand_in_cube(name, **kw)
            if name == 'lut_nan.cube':
                with open(p, 'rb') as fh:
                    raw = fh.read().replace(b'\n0.000000000 0.000000000 0.000000000\n', b'\nnan nan nan\n', 1)
                with open(p, 'wb') as fh:
                    fh.write(raw)
                import hashlib
                s = hashlib.sha256(raw).hexdigest()
            cases.append((lambda p=p, s=s: L.read_curve(p, sha256=s, size=5), 'not a 3D LUT of 5 nodes'))
        for fn, words in cases:
            with self.assertRaises(L.LutError) as cm:
                fn()
            self.assertIn(words, str(cm.exception))

    def test_where_the_lut_is_looked_for(self):
        """$CHARGEN_AGX_LUT is the file; else <the Blender binary's folder>/5.2/datafiles/colormanagement/luts/, the
        binary $CHARGEN_BLENDER (a link to it followed) or backend.py's default under the repository."""
        from unittest import mock
        tail = ('5.2', 'datafiles', 'colormanagement', 'luts', 'AgX_Base_sRGB.cube')
        root = C.inside(os.path.join(C.TMP(), 'blender_install'))
        os.makedirs(os.path.join(root, 'bin'), exist_ok=True)
        binary = os.path.join(root, 'blender')
        open(binary, 'w').close()
        link = os.path.join(root, 'bin', 'blender')
        if not os.path.lexists(link):
            os.symlink(binary, link)
        with mock.patch.dict(os.environ):
            os.environ.pop(L.AGX_LUT_ENV, None)
            os.environ.pop(L.BLENDER_ENV, None)
            self.assertEqual(L.lut_path(), os.path.join(
                os.path.dirname(os.path.realpath(os.path.join(C.ROOT, 'vendor', 'blender', 'blender-5.2.3-linux-x64',
                                                              'blender'))), *tail))
            os.environ[L.BLENDER_ENV] = link
            self.assertEqual(L.lut_path(), os.path.join(root, *tail))
            os.environ[L.AGX_LUT_ENV] = os.path.join(root, 'my.cube')
            self.assertEqual(L.lut_path(), os.path.join(root, 'my.cube'))
        self.assertEqual((L.AGX_LUT_ENV, L.BLENDER_ENV), ('CHARGEN_AGX_LUT', 'CHARGEN_BLENDER'))

    def test_without_the_lut_every_call_is_refused(self):
        """No LUT, or a file that is not Blender's: the body raises a Defect ('a missing input') before it reads the
        image, whose detail names the file and both variables; a later good curve is used (no failure kept)."""
        from unittest import mock
        path, _sha, _axis = stand_in_cube('lut_other.cube')
        for where, words in ((os.path.join(C.TMP(), 'none', 'AgX_Base_sRGB.cube'), 'no file at'),
                             (path, 'is not the pinned')):
            with mock.patch.dict(os.environ, {L.AGX_LUT_ENV: where}):
                L.use_curve(None)
                for _ in range(2):
                    with self.assertRaises(rules.Defect) as cm:
                        L.light(NoRead(), image=Img())
                    e = cm.exception
                    self.assertEqual(e.reason, 'a missing input')
                    for w in (words, 'AgX_Base_sRGB.cube', '$CHARGEN_AGX_LUT', '$CHARGEN_BLENDER', 'Blender 5.2.3',
                              'does not include it'):
                        self.assertIn(w, e.detail)
                    with self.assertRaises(rules.Defect):
                        L.reading(NoRead(), Img())
        L.use_curve(STAND_IN)
        np.testing.assert_allclose(L.scene_light(L.display_of([0.1, 1.0])), [0.1, 1.0], rtol=1e-6)
        with self.assertRaises(ValueError):
            L.use_curve(STAND_IN[:-1])
        with self.assertRaises(ValueError):
            L.use_curve(tuple(reversed(STAND_IN)))

    def test_the_curve_pin(self):
        """A file whose curve is not AGX_CURVE_SHA256's (here read_curve stands in for one) is refused as well."""
        from unittest import mock
        with mock.patch.object(L, 'read_curve', lambda path: STAND_IN):
            with self.assertRaises(L.LutError) as cm:
                L.lut_curve()
            self.assertIn('the curve read from it is not the pinned one', str(cm.exception))
            L.use_curve(None)
            with self.assertRaises(rules.Defect):
                L.curve_nodes()
        self.assertNotEqual(L.curve_sha256(STAND_IN), L.AGX_CURVE_SHA256)

    def test_the_refusal_through_the_client(self):
        """The real spec and body behind MeasureClient: the agent's text is the fixed defect text (no path, no
        variable); the detail, with what to install or set, stays in the client's details."""
        from unittest import mock

        class Refused(Exception):
            pass
        rec = C.shot_m1('hdri')
        server = C.FakeServer({'r1': C.rec('r1', C.write_png('lut_r1.png'), tier='P2', shot=dict(rec, tier='P2'))})
        d = SV.Dispatcher()
        hello = d.hello
        d.hello = lambda: dict(hello(), pins_ok=True)      # the frozen files are m2_pins_test's, not this test's
        client = MC.MeasureClient(starter=lambda: MC.LocalTransport(d), refused=Refused)
        self.addCleanup(client.close)
        with mock.patch.dict(os.environ, {L.AGX_LUT_ENV: os.path.join(C.TMP(), 'none', 'AgX_Base_sRGB.cube')}):
            L.use_curve(None)
            with self.assertRaises(Refused) as cm:
                client.measure(L.NAME, {'image': 'r1'}, server)
        text = str(cm.exception)
        self.assertIn('measure.light: the measure service could not measure this (a missing input; ref', text)
        self.assertFalse(any(w in text for w in ('CHARGEN', 'cube', os.sep)), text)
        self.assertIn('$CHARGEN_AGX_LUT', client.details.items[-1]['detail'])
        self.assertIsNone(client.down)                     # the service stays up for the other measures

    def test_blenders_own_lut(self):
        """Blender 5.2.3's AgX LUT, when it is found: its bytes are the pinned ones (read_curve checks them), and the
        57 values read from it hash to AGX_CURVE_SHA256, the curve the measure was calibrated on."""
        path = L.lut_path()
        if not os.path.isfile(path):
            self.skipTest(f'needs Blender 5.2.3\'s {L.AGX_LUT_NAME}: no file at {path} (set ${L.AGX_LUT_ENV} to the '
                          f'file, or ${L.BLENDER_ENV} to the Blender 5.2.3 binary)')
        c = L.read_curve(path)
        self.assertEqual(len(c), L.AGX_SIZE)
        self.assertEqual(L.curve_sha256(c), L.AGX_CURVE_SHA256)
        self.assertTrue(all(b >= a for a, b in zip(c, c[1:])))
        self.assertEqual(L.lut_curve(), c)
        L.use_curve(None)
        xs, code = L.curve_nodes()
        x2, code2 = L._nodes(c)
        self.assertTrue(np.array_equal(xs, x2) and np.array_equal(code, code2))


@unittest.skipUnless(ASSETS_OK, ASSETS_WHY)
class Client(unittest.TestCase):
    """The real spec and body through MeasureClient on an in-process Dispatcher whose Ctx is given synthetic faces."""

    def setUp(self):
        self.data = {}
        self._orig = SV.Ctx.rgb, SV.Ctx.det, SV.Ctx.seg
        data = self.data
        SV.Ctx.rgb = lambda ctx, img: data[img.id][0]
        SV.Ctx.det = lambda ctx, img: data[img.id][1]
        SV.Ctx.seg = lambda ctx, img: data[img.id][2]
        d = SV.Dispatcher()
        hello = d.hello
        d.hello = lambda: dict(hello(), pins_ok=True)      # the frozen files are m2_pins_test's (a tree without the
        #                                                    shape calibration file still serves the light here)
        import server as PS
        self.Refused = PS.Refused
        self.client = MC.MeasureClient(starter=lambda: MC.LocalTransport(d), refused=PS.Refused)
        self.rec = C.shot_m1('hdri', n_lights_built=2, hdri_id='planted_meadow_dusk', stats_label='synthetic_set')
        self.server = C.FakeServer({
            'ref1': C.rec('ref1', C.write_png(f'{self.id()}_ref1.png'), kind='reference', shot=self.rec),
            'r1': C.rec('r1', C.write_png(f'{self.id()}_r1.png'), tier='P2', shot=dict(self.rec, tier='P2'))})

    def tearDown(self):
        SV.Ctx.rgb, SV.Ctx.det, SV.Ctx.seg = self._orig
        self.client.close()

    def test_served(self):
        self.data.update({'r1': scene(40, 20), 'ref1': scene(-20, 10)})
        out = self.client.measure(L.NAME, {'image': 'r1'}, self.server)
        self.assertEqual(out['kind'], 'light')
        self.assertEqual(list(out['value']), ['key_az_deg', 'key_el_deg', 'key_fill_ratio', 'fit_r2', 'key_side'])
        self.assertLess(abs(out['value']['key_az_deg'] - 40), 1.5)
        self.assertEqual(out['value']['key_side'], 'left')
        out = self.client.measure(L.NAME, {'image': 'ref1'}, self.server)
        self.assertLess(abs(out['value']['key_az_deg'] + 20), 1.5)
        self.data['r1'] = scene(-60, 10, A=0.035, B=0.1)                # Round B: a side-only answer, served
        out = self.client.measure(L.NAME, {'image': 'r1'}, self.server)
        self.assertEqual([out['value'][k] for k in ('key_az_deg', 'key_fill_ratio', 'key_side')],
                         [None, None, 'right'])

    def test_refusal_through_the_client(self):
        self.data.update({'r1': scene(20, 10, A=0.035, B=0.1)})
        with self.assertRaises(self.Refused) as cm:
            self.client.measure(L.NAME, {'image': 'r1'}, self.server)
        self.assertIn('little direct light reaches the face in r1', str(cm.exception))

    def test_texts_pass_the_leak_scan(self):
        images = {'image': [C.img('ref1', kind='reference', shot=self.rec), C.img('r1', shot=self.rec)]}
        hidden = rules.secret_strings(images)
        self.assertTrue(any(len(s) >= 6 for s in hidden))
        for t in (L.TEXT_NO_FACE, L.TEXT_FEW, L.TEXT_POOR_FIT, L.TEXT_BEHIND):
            for iid in ('ref1', 'ref5', 'r1', 'r24'):
                s = t.format(iid=iid)
                self.assertEqual(rules.clean_text(s), s)
                self.assertEqual(rules.leak_problems(s, hidden), [], s)
                self.assertFalse(any(ch.isdigit() for ch in s.replace(iid, '')), s)
        self.data.update({'r1': scene(40, 20)})
        v = self.client.measure(L.NAME, {'image': 'r1'}, self.server)['value']
        self.assertEqual(rules.leak_problems(v, hidden), [])

    def test_scan_would_catch_a_leaf(self):
        hidden = rules.secret_strings({'image': [C.img('ref1', kind='reference', shot=self.rec),
                                                 C.img('r1', shot=self.rec)]})
        leaf = sorted(s for s in hidden if len(s) >= 6)[0]
        self.assertNotEqual(rules.leak_problems(L.TEXT_BEHIND.format(iid=leaf), hidden), [])


if __name__ == '__main__':
    unittest.main()
