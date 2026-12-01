"""P13 D4: measure.camera_pose (pose.py), the camera's yaw, pitch and roll about the face from MediaPipe's points.
Runs IN venv_tools' interpreter (cv2's PnP; m2_run.py re-runs it there).
    <venv_tools>/bin/python -I -B scene_server/tests/m2_pose_test.py      (m2_run.py --tools)
  Body      synthetic detections: MediaPipe's canonical face (turned by HEAD_TILT_DEG, the generator's head frame)
            seen by a camera built here as P4's camera.set_view / set_lens build it (sensor_fit VERTICAL, 24 mm over
            the image height; orbit about the face centre, tracked '-Z' up 'Y', then rolled), perspective-projected;
            no MetaHuman data. Known views recovered at the nominal lens and near it at others (the fit's pitch via
            reading(): the fit's own), the sign conventions checked on the image itself, HEAD_TILT_DEG's effect at
            yaw 0, distance_m and focal_mm always None, the fixed refusals (no face, a fit that fails,
            a face too small to fit: review S1 of 17 Nov, with any OpenCV error in the fit a failed fit).
  Pitch     Round B: pitch_deg is the line over the fit's pitch for a face at rest inside the yaw limit
            and the served range; None beyond the yaw limit, with the lips apart, outside the range.
  Framing   Round A: face_frac, face_y and offset_x of the picture, in camera.set_framing's units. The
            synthetic camera here frames as photostyle._camera does (the distance 1.25 x span / face_frac x lens /
            24 about the face centre, then a lens shift that puts the centre at (0.5 + offset_x, face_y)), with the
            canonical face's span and centre written here as numbers; a set framing is read back at the nominal
            lens and near it at others, at yaw up to 39 and with roll; the signs on the image; the chin term; None
            (all three) beyond the yaw limit, with a key point out of the frame or too many points out of it.
  Spec      the registry row (built, flat, its eight keys and types) and MEASURE_MODULES.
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
from measure import pose as P  # noqa: E402
from measure import colour_body, light, readout, shape_body  # noqa: E402,F401  (every MEASURE_MODULES body bound)
from measure import face_fit_body  # noqa: E402,F401  (the fitter round)
from measure import hair_read_body  # noqa: E402,F401  (fit.4)
MC, SV, rules, registry = C.MC, C.SV, C.rules, C.registry
W, H = 768, 1024                                           # a P2 frame
FACE_FRAC = 0.36                                           # camera.set_framing's default: face height / frame height
if ASSETS_OK:
    SV.repoint_assets(test_assets())                       # the worktree has no assets/: the main tree's, copied


def head(tilt=None):
    """(468, 3) m: the canonical face in the generator's head frame (turned by tilt about x), and its face centre:
    x 0, y midway between eye level + 2.2 cm and the chin, z 0.5 cm behind the eye corners (built here, not P's)."""
    V = canon.canonical_mesh() / 100.0
    eye = [33, 133, 362, 263]
    ctr = np.array([0.0, 0.5 * (V[eye, 1].mean() + 0.022 + V[152, 1]), V[eye, 2].mean() - 0.005])
    t = math.radians(P.HEAD_TILT_DEG if tilt is None else tilt)
    c, s = math.cos(t), math.sin(t)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return V @ Rx.T, Rx @ ctr


def project(yaw, pitch, roll, lens_mm=85.0, tilt=None, noise=0.0, seed=0):
    """(478, 2) px: P4's camera at (yaw, pitch, roll) about the face centre, at the distance that frames the face at
    about FACE_FRAC of the height for this lens."""
    V, ctr = head(tilt)
    a, e, r = (math.radians(x) for x in (yaw, pitch, roll))
    zc = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])   # target -> camera
    dist = 0.155 / FACE_FRAC * lens_mm / 24.0             # a 15.5 cm face (MediaPipe's) at FACE_FRAC
    cam = ctr + zc * dist
    xc = np.cross([0.0, 1.0, 0.0], zc)
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    x2, y2 = math.cos(r) * xc + math.sin(r) * yc, -math.sin(r) * xc + math.cos(r) * yc
    q = V - cam
    f = lens_mm * H / 24.0
    zz = -(q @ zc)
    pts = np.zeros((478, 2))
    pts[:468, 0] = W / 2 + f * (q @ x2) / zz
    pts[:468, 1] = H / 2 - f * (q @ y2) / zz
    pts[468:] = pts[[33, 133, 362, 263, 1, 4, 10, 152, 61, 291]]       # iris points: unused by the pose
    if noise:
        pts = pts + np.random.default_rng(seed).normal(0.0, noise, pts.shape)
    return pts


def scene(yaw, pitch, roll, **kw):
    return scene_of(project(yaw, pitch, roll, **kw))


def scene_of(pts):
    det = {'pts': pts, 'found': True, 'n_found': 9, 'pose': (0.0, 0.0, 0.0), 'mat': np.eye(4), 'z': np.zeros(478)}
    return np.zeros((H, W, 3), np.uint8), det, None


def framed(yaw, pitch, roll, face_frac, face_y, offset_x, lens_mm=85.0, closed=True):
    """(478, 2) px: the canonical face framed as photostyle._camera frames a head: the camera on the orbit about the
    face centre (CTR_UP_M above head()'s) at 1.25 x SPAN_M / face_frac x lens / 24, rolled about its axis, and the
    frame shifted (a lens shift) so the centre lands at (0.5 + offset_x, face_y from the top)."""
    V, ctr = head()
    c = ctr + np.array([CTR_LEFT_M, CTR_UP_M, 0.0])
    a, e, r = (math.radians(x) for x in (yaw, pitch, roll))
    zc = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    cam = c + zc * (1.25 * SPAN_M / face_frac * lens_mm / 24.0)
    xc = np.cross([0.0, 1.0, 0.0], zc)
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    x2, y2 = math.cos(r) * xc + math.sin(r) * yc, -math.sin(r) * xc + math.cos(r) * yc
    q = V - cam
    f = lens_mm * H / 24.0
    zz = -(q @ zc)
    pts = np.zeros((478, 2))
    pts[:468, 0] = (0.5 + offset_x) * W + f * (q @ x2) / zz
    pts[:468, 1] = face_y * H - f * (q @ y2) / zz
    if closed:
        pts[14] = pts[13]            # the lips closed, as a face at rest reads (the canonical face's are 5.5 mm apart)
    pts[468:] = pts[[33, 133, 362, 263, 1, 4, 10, 152, 61, 291]]
    return pts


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


def measure(data, iid='r1'):
    return P.camera_pose(Ctx({iid: data}), image=Img(iid))


def read(data, iid='r1'):
    """The fit's (yaw, pitch, roll) (reading()); the body serves yaw and roll, and the pitch on its line."""
    return P.reading(Ctx({iid: data}), image=Img(iid))


def refused(test, fn):
    """The refusal text; anything else (a value, a defect, another exception) fails the test."""
    try:
        fn()
    except SV._Refuse as e:
        return str(e)
    except Exception as e:                                 # noqa: BLE001
        test.fail(f'not a refusal: {type(e).__name__}: {str(e)[:120]}')
    test.fail('no refusal')


VIEWS = ((0, 0, 0), (30, 0, 0), (-25, 10, 5), (15, -15, -8), (45, 20, 12), (-60, -10, -12), (0, 25, 0))
KEYS = ['yaw_deg', 'pitch_deg', 'roll_deg', 'distance_m', 'focal_mm', 'face_frac', 'face_y', 'offset_x']
FRAMING = ('face_frac', 'face_y', 'offset_x')
SPAN_M, CTR_UP_M = 0.14505, 0.00266                        # the canonical face's brow-to-chin span and its centre
SPAN_CHIN, CTR_UP_CHIN = 0.8542, -0.04042                  # (above pose's own CTR): pose.py's constants, as numbers
LIP_REST_M, LOWER_LIP_REST, LIP_DROP_SHARE = 0.002, -0.0405, 0.93
CTR_LEFT_M = -0.00043                                    # the centre's place across the face (+ = the subject's left)


@unittest.skipUnless(ASSETS_OK, ASSETS_WHY)
class Body(unittest.TestCase):
    def errs(self, a, view):
        return [abs(x - y) for x, y in zip(a, view)]

    def got(self, data):
        """read(), with a refusal failing the test (a known view must be measured)."""
        try:
            return read(data)
        except SV._Refuse as e:
            self.fail(f'refused: {e}')

    def test_known_views_at_the_nominal_lens(self):
        """At 85 mm (the nominal focal) every angle of the fit within 0.2 deg; with 0.7 px point noise within 0.5 deg.
        The body serves the fit's yaw and roll (rounded to 0.1)."""
        for view in VIEWS:
            a = self.got(scene(*view))
            self.assertLess(max(self.errs(a, view)), 0.2, (view, a))
            v = measure(scene(*view))
            self.assertEqual((v['yaw_deg'], v['roll_deg']), (P._r(a[0]), P._r(a[2])))
            a = self.got(scene(*view, noise=0.7, seed=sum(view) % 7))
            self.assertLess(max(self.errs(a, view)), 0.5, (view, a))

    def test_other_lenses_read_near(self):
        """The focal is not read: at 50 and 135 mm the angles stay within 1.5 deg (35 mm within 3)."""
        for lens, tol in ((50.0, 1.5), (135.0, 1.5), (35.0, 3.0)):
            for view in VIEWS:
                a = read(scene(*view, lens_mm=lens))
                self.assertLess(max(self.errs(a, view)), tol, (lens, view, a))

    def test_signs_on_the_image(self):
        """+ yaw (towards the subject's left): the nose tip moves to image left of the eyes' midpoint; + pitch (above):
        the nose tip drops towards the mouth; + roll: the subject's left eye (image right) sits lower in the image."""
        nose, eyes = 1, [33, 133, 362, 263]
        p = project(25, 0, 0)
        self.assertLess(p[nose, 0], p[eyes, 0].mean())
        self.assertGreater(measure(scene(25, 0, 0))['yaw_deg'], 20)
        lo, hi = project(0, -15, 0), project(0, 15, 0)
        self.assertGreater(hi[nose, 1] - hi[eyes, 1].mean(), lo[nose, 1] - lo[eyes, 1].mean())
        self.assertGreater(read(scene(0, 15, 0))[1], 10)
        p = project(0, 0, 8)
        self.assertGreater(p[263, 1], p[33, 1])
        self.assertGreater(measure(scene(0, 0, 8))['roll_deg'], 6)

    def test_head_tilt_lowers_the_pitch_at_yaw_0(self):
        """The untilted canonical face seen at pitch p reads p - HEAD_TILT_DEG, yaw and roll unchanged."""
        for pitch in (-15, 0, 15):
            yaw, p, roll = read(scene(0, pitch, 0, tilt=0.0))
            self.assertAlmostEqual(p, pitch - P.HEAD_TILT_DEG, delta=0.2)
            self.assertAlmostEqual(yaw, 0.0, delta=0.2)
            self.assertAlmostEqual(roll, 0.0, delta=0.2)
        self.assertEqual(P.HEAD_TILT_DEG, -0.2)                         # set on the two set faces, frozen

    def test_distance_and_focal_are_never_numbers(self):
        """D4 ruling Q-a (i): distance_m and focal_mm are None for every measured view. (The canonical face's lips
        are apart, so its pitch is None too: Pitch below.)"""
        for view in VIEWS:
            for lens in (35.0, 85.0, 200.0):
                v = measure(scene(*view, lens_mm=lens))
                self.assertEqual(list(v), KEYS)
                self.assertIsNone(v['pitch_deg'])
                self.assertIsNone(v['distance_m'])
                self.assertIsNone(v['focal_mm'])
                self.assertTrue(all(type(v[k]) is float for k in ('yaw_deg', 'roll_deg')))

    def test_no_face_is_refused(self):
        rgb, det, _ = scene(0, 0, 0)
        for d in (None, dict(det, found=False)):
            t = refused(self, lambda: measure((rgb, d, None)))
            self.assertEqual(t, P.TEXT_NO_FACE.format(iid='r1'))

    def test_a_failed_fit_is_refused(self):
        rgb, det, _ = scene(0, 0, 0)
        bad_nan = det['pts'].copy()
        bad_nan[5] = np.nan
        bad_line = det['pts'].copy()
        bad_line[:, 1] = H / 2                                       # every point on one line (0.47)
        bad_mix = det['pts'].copy()
        bad_mix[:468] = bad_mix[np.random.default_rng(3).permutation(468)]   # not a face's layout
        for pts in (bad_nan, bad_line, bad_mix):
            t = refused(self, lambda: measure((rgb, dict(det, pts=pts), None)))
            self.assertEqual(t, P.TEXT_FIT.format(iid='r1'))

    def test_fit_max_boundary(self):
        """FIT_MAX 0.15 of the points' spread: a face whose points move off the model by 0.12 of it is measured, by
        0.18 of it refused (each point pushed along a fixed random direction)."""
        self.assertEqual(P.FIT_MAX, 0.15)
        rgb, det, _ = scene(10, 5, 0)
        p = det['pts'][:468]
        spread = float(np.sqrt(np.mean(np.sum((p - p.mean(0)) ** 2, 1))))
        u = np.random.default_rng(5).normal(size=(468, 2))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        for k, ok in ((0.12, True), (0.18, False)):
            pts = det['pts'].copy()
            pts[:468] += k * spread * u
            if ok:
                self.assertIn('yaw_deg', measure((rgb, dict(det, pts=pts), None)))
            else:
                self.assertEqual(refused(self, lambda: measure((rgb, dict(det, pts=pts), None))),
                                 P.TEXT_FIT.format(iid='r1'))

    def small(self, height_px):
        """A front view scaled about its centre so that its 468 points span height_px vertically."""
        rgb, det, _ = scene(0, 0, 0)
        p = det['pts'].copy()
        c = p[:468].mean(0)
        return rgb, dict(det, pts=(p - c) * (height_px / float(np.ptp(p[:468, 1]))) + c), None

    def test_a_small_face_is_refused(self):
        """Review S1: faces 13 and 24 px tall in a 1024-px frame (OpenCV's SQPnP asserts on them) are refused with
        the fixed small-face text, never a defect; MIN_FACE_FRAC 0.06 of the height: 0.05 refused, 0.07 measured."""
        self.assertEqual(P.MIN_FACE_FRAC, 0.06)
        for h in (13.0, 24.0, 0.05 * H):
            self.assertEqual(refused(self, lambda: measure(self.small(h))), P.TEXT_SMALL.format(iid='r1'), h)
        v = measure(self.small(0.07 * H))
        self.assertLess(abs(v['yaw_deg']), 1.0, v)
        self.assertLess(abs(v['roll_deg']), 1.0, v)

    def test_a_failed_pnp_is_a_failed_fit(self):
        """Review S1: an OpenCV error inside the fit (SQPnP's spread assertion on a 24-px face, or one point
        repeated 468 times) is a failed fit: fit() returns None and never raises."""
        p = scene(0, 0, 0)[1]['pts'][:468]
        c = p.mean(0)
        for pts in ((p - c) * (24.0 / float(np.ptp(p[:, 1]))) + c, np.full((468, 2), 300.0)):
            try:
                got = P.fit(pts, W, H)
            except Exception as e:                         # noqa: BLE001
                self.fail(f'fit raised {type(e).__name__}: {str(e)[:100]}')
            self.assertIsNone(got)

    def test_the_fit_takes_the_468_points(self):
        """The iris points (468-477) are not fitted: moving them changes nothing."""
        rgb, det, _ = scene(-25, 10, 5)
        pts = det['pts'].copy()
        pts[468:] += 40.0
        self.assertEqual(measure((rgb, det, None)), measure((rgb, dict(det, pts=pts), None)))


FRAMES = ((0.36, 0.45, 0.0), (0.2, 0.32, 0.28), (0.62, 0.58, -0.1), (0.5, 0.4, -0.28), (0.3, 0.58, 0.2),
          (0.15, 0.3, 0.3), (0.62, 0.45, 0.0))
FRAME_VIEWS = ((0, 0, 0), (30, 0, 0), (-25, 10, 5), (15, -10, -6), (39, 14, 6), (-39, -10, -6), (0, 14, 0))


@unittest.skipUnless(ASSETS_OK, ASSETS_WHY)
class Framing(unittest.TestCase):
    def got(self, pts):
        """The body's three framing values of a picture with these points (a refusal fails the test)."""
        try:
            v = measure(scene_of(pts))
        except SV._Refuse as e:
            self.fail(f'refused: {e}')
        self.assertEqual(list(v), KEYS)
        return tuple(v[k] for k in FRAMING)

    def test_the_constants(self):
        self.assertEqual((P.SPAN_M, P.SPAN_CHIN, P.CTR_UP_M, P.CTR_UP_CHIN), (SPAN_M, SPAN_CHIN, CTR_UP_M, CTR_UP_CHIN))
        self.assertEqual(P.CTR_LEFT_M, CTR_LEFT_M)
        self.assertEqual((P.SPAN_TO_FRAME, P.FRAMING_YAW_MAX, P.FRAMING_OUT_MAX, P.FRAMING_CHIN_MAX),
                         (1.25, 45.0, 0.10, 0.25))
        self.assertEqual((P.INNER_LIPS, P.LIP_REST_M, P.LOWER_LIP_REST, P.LIP_DROP_SHARE),
                         ((13, 14), LIP_REST_M, LOWER_LIP_REST, LIP_DROP_SHARE))
        self.assertEqual(P.FRAMING_KEYS, FRAMING)

    def test_a_set_framing_is_read_back(self):
        """At the nominal lens the three values of a framed view are read within 0.002 (face_frac within 0.4 % of
        itself), over set_framing's ranges, at yaw up to 39 and with roll; each is a float of 3 decimals."""
        for view in FRAME_VIEWS:
            for fr in FRAMES:
                v = self.got(framed(*view, *fr))
                self.assertTrue(all(type(x) is float and x == round(x, 3) for x in v), (view, fr, v))
                self.assertLess(abs(v[0] - fr[0]), 0.001 + 0.004 * fr[0], (view, fr, v))
                self.assertLess(abs(v[1] - fr[1]), 0.002, (view, fr, v))
                self.assertLess(abs(v[2] - fr[2]), 0.002, (view, fr, v))

    def test_other_lenses_read_near(self):
        """The focal is not read: at 50 and 135 mm face_frac stays within 1.5 % of itself and the centre within
        0.004 (35 mm: 3 % and 0.006)."""
        for lens, rel, tol in ((50.0, 0.015, 0.004), (135.0, 0.015, 0.004), (35.0, 0.03, 0.006)):
            for view in FRAME_VIEWS:
                for fr in FRAMES:
                    v = self.got(framed(*view, *fr, lens_mm=lens))
                    self.assertLess(abs(v[0] - fr[0]), 0.001 + rel * fr[0], (lens, view, fr, v))
                    self.assertLess(max(abs(v[1] - fr[1]), abs(v[2] - fr[2])), tol, (lens, view, fr, v))

    def test_signs_on_the_image(self):
        """+ offset_x: the face to the image right of the middle; a larger face_y: the face lower in the image; a
        larger face_frac: a larger face."""
        eyes = [33, 133, 362, 263]
        p = framed(0, 0, 0, 0.36, 0.45, 0.2)
        self.assertGreater(p[eyes, 0].mean(), 0.65 * W)
        self.assertGreater(self.got(p)[2], 0.19)
        self.assertLess(self.got(framed(0, 0, 0, 0.36, 0.45, -0.2))[2], -0.19)
        lo, hi = framed(0, 0, 0, 0.36, 0.33, 0.0), framed(0, 0, 0, 0.36, 0.57, 0.0)
        self.assertGreater(hi[152, 1], lo[152, 1] + 0.2 * H)
        self.assertGreater(self.got(hi)[1], self.got(lo)[1] + 0.23)
        small, big = framed(0, 0, 0, 0.2, 0.45, 0.0), framed(0, 0, 0, 0.6, 0.45, 0.0)
        self.assertGreater(np.ptp(big[:468, 1]), 2.9 * np.ptp(small[:468, 1]))
        self.assertGreater(self.got(big)[0], self.got(small)[0] + 0.39)

    def test_the_centre_sits_off_the_midline_by_ctr_left(self):
        """CTR_LEFT_M < 0: the centre lies towards the subject's right, the image left in a front view: the canonical
        face's own midline centre (CTR_UP_M up, nothing across) framed at offset_x 0 reads CTR_LEFT_M across, in
        frame widths at the face's scale."""
        self.assertLess(CTR_LEFT_M, 0)
        V, ctr = head()
        f, dist = 85.0 * H / 24.0, 1.25 * SPAN_M / 0.6 * 85.0 / 24.0
        q = V - (ctr + np.array([0.0, CTR_UP_M, 0.0]) + np.array([0.0, 0.0, dist]))       # the camera in front
        pts = np.zeros((478, 2))
        pts[:468, 0] = 0.5 * W + f * q[:, 0] / -q[:, 2]
        pts[:468, 1] = 0.45 * H - f * q[:, 1] / -q[:, 2]
        pts[14] = pts[13]
        v = self.got(pts)
        self.assertAlmostEqual(v[2], CTR_LEFT_M * f / dist / W, delta=0.0006)
        self.assertLess(v[2], -0.0005)
        self.assertAlmostEqual(v[1], 0.45, delta=0.001)

    def test_the_span_is_the_frame_height_over_1_25(self):
        """face_frac 0.5 at 85 mm: SPAN_M at the centre's distance covers 0.5 / 1.25 of the frame height (photostyle's
        rule, written out): the camera stands 1.25 x SPAN_M / 0.5 x 85 / 24 m away."""
        dist = 1.25 * SPAN_M / 0.5 * 85.0 / 24.0
        self.assertAlmostEqual(SPAN_M * (85.0 * H / 24.0) / dist / H, 0.4, places=9)
        self.assertAlmostEqual(self.got(framed(0, 0, 0, 0.5, 0.5, 0.0))[0], 0.5, delta=0.002)

    def test_the_centre_follows_the_face_not_the_frame(self):
        """The same picture moved by whole pixels: offset_x and face_y move by the same share of the frame, face_frac
        stays; rolled about the face centre: nothing moves."""
        base = framed(10, 5, 0, 0.3, 0.45, 0.0)
        a = self.got(base)
        b = self.got(base + np.array([0.1 * W, -0.08 * H]))
        self.assertAlmostEqual(b[2] - a[2], 0.1, delta=0.002)
        self.assertAlmostEqual(b[1] - a[1], -0.08, delta=0.002)
        self.assertAlmostEqual(b[0], a[0], delta=0.002)
        for roll in (-6, 6, 12):
            c = self.got(framed(10, 5, roll, 0.3, 0.45, 0.0))
            self.assertLess(max(abs(x - y) for x, y in zip(a, c)), 0.002, (roll, a, c))

    def test_the_chin_term(self):
        """A longer face (the chin point lower than the canonical face's by a share k of its eye-to-chin length)
        reads a larger face_frac, by SPAN_CHIN x k of itself, and a lower centre, by -CTR_UP_CHIN x k metres at the
        face's scale; a shorter one the reverse."""
        fr = (0.4, 0.45, 0.0)
        base = framed(0, 0, 0, *fr)
        a = self.got(base)
        d = base[152, 1] - base[[33, 133, 362, 263], 1].mean()
        px_per_m = fr[0] * H / (1.25 * SPAN_M)
        for k in (0.1, -0.08):
            pts = base.copy()
            pts[152, 1] += k * d
            b = self.got(pts)
            self.assertAlmostEqual(b[0] / a[0], 1.0 + SPAN_CHIN * k, delta=0.006, msg=str((k, a, b)))
            self.assertAlmostEqual(b[1] - a[1], -CTR_UP_CHIN * k * px_per_m / H, delta=0.0015, msg=str((k, a, b)))
            self.assertAlmostEqual(b[2], a[2], delta=0.002)

    def test_the_lips_apart_term(self):
        """An open jaw lowers the chin, and the lower lip with it. With the lips over LIP_REST_M apart, the lower
        lip's place under the eye line is read against its rest place (1 + LOWER_LIP_REST of the fitted face's), and
        LIP_DROP_SHARE of that drop (at most the lips' opening) is taken off the eye-to-chin length before the chin
        term. So: a jaw opened by j (the lower lip and the chin both down by j from the rest place) reads as the face
        at rest within the share left over; the lower lip down without the chin reads a shorter face, by the formula;
        the upper lip raised alone (a smile with teeth: the lower lip not under its rest place) changes nothing; nor
        do lips up to LIP_REST_M apart."""
        fr = (0.4, 0.45, 0.0)
        base = framed(0, 0, 0, *fr)
        a = self.got(base)
        px = fr[0] * H / (1.25 * SPAN_M)                                   # px per metre at the face
        eyes = base[[33, 133, 362, 263], 1].mean()
        d = base[152, 1] - eyes
        l_mod = framed(0, 0, 0, *fr, closed=False)[14, 1] - eyes           # the canonical face's own lower lip
        rest = (1.0 + LOWER_LIP_REST) * l_mod + eyes                       # the lower lip's rest place (image y)
        self.assertGreater(rest, base[14, 1] + 0.002 * px)                 # the closed lips sit above it here
        for j in (0.004, 0.008, 0.014):                                    # the jaw open by j metres
            pts = base.copy()
            pts[14, 1] = rest + j * px
            gap = pts[14, 1] - pts[13, 1]
            self.assertGreater(gap, (LIP_REST_M + j) * px)                 # so the drop is not capped by the opening
            b = self.got(pts)                                              # the chin where it was: a shorter face
            self.assertAlmostEqual(b[0] / a[0], 1.0 - SPAN_CHIN * LIP_DROP_SHARE * j * px / d, delta=0.004,
                                   msg=str((j, a, b)))
            self.assertLess(b[0], a[0] - 0.006 * j / 0.004)
            pts[152, 1] += j * px                                          # the chin down with the jaw
            b = self.got(pts)
            self.assertAlmostEqual(b[0] / a[0], 1.0 + SPAN_CHIN * (1.0 - LIP_DROP_SHARE) * j * px / d, delta=0.004,
                                   msg=str((j, a, b)))
            self.assertLess(abs(b[0] - a[0]), 0.004, (j, a, b))
            self.assertLess(abs(b[1] - a[1]), 0.002, (j, a, b))
        pts = base.copy()
        pts[13, 1] -= 0.008 * px                                           # the upper lip raised by 8 mm, alone
        self.assertEqual(self.got(pts), a)
        pts[14, 1] = pts[13, 1] + 0.0035 * px                              # and the lower lip up after it: still
        self.assertLess(pts[14, 1], rest)                                  # apart, still above its rest place
        self.assertEqual(self.got(pts), a)
        pts = base.copy()
        pts[13, 1] = rest + 0.010 * px - 0.003 * px                        # both lips low (a long upper lip) and
        pts[14, 1] = rest + 0.010 * px                                     # 3 mm apart: at most 3 mm - LIP_REST_M
        b = self.got(pts)
        self.assertAlmostEqual(b[0] / a[0], 1.0 - SPAN_CHIN * LIP_DROP_SHARE * (0.003 - LIP_REST_M) * px / d,
                               delta=0.003, msg=str((a, b)))
        for gap_m in (0.001, 0.0019):                                      # lips at rest: nothing, wherever they sit
            pts = base.copy()
            pts[14, 1] = rest + 0.006 * px
            pts[13, 1] = pts[14, 1] - gap_m * px
            self.assertEqual(self.got(pts), a, gap_m)

    def test_none_beyond_the_yaw_limit(self):
        """Past FRAMING_YAW_MAX (45) the three are None together, and yaw and roll are still served; at 44 numbers."""
        for yaw in (44, -44):
            self.assertTrue(all(type(x) is float for x in self.got(framed(yaw, 0, 0, 0.36, 0.45, 0.0))), yaw)
        for yaw in (47, -47, 60, -75):
            v = measure(scene_of(framed(yaw, 0, 0, 0.36, 0.45, 0.0)))
            self.assertEqual([v[k] for k in FRAMING], [None] * 3, yaw)
            self.assertAlmostEqual(v['yaw_deg'], yaw, delta=0.5)

    def test_none_when_the_face_leaves_the_frame(self):
        """The chin or an eye corner out of the frame: None (all three). Over FRAMING_OUT_MAX (0.10) of the 468
        points out of it: None. A few points out (the forehead's top) with the key points in: numbers."""
        base = framed(0, 0, 0, 0.6, 0.45, 0.0)

        def out_share(p):
            q = p[:468]
            return 1.0 - float(((q[:, 0] >= 0) & (q[:, 0] <= W - 1) & (q[:, 1] >= 0) & (q[:, 1] <= H - 1)).mean())
        low = base + np.array([0.0, H - 1 - base[152, 1] + 2.0])       # the chin 2 px under the frame
        self.assertLess(out_share(low), 0.10)
        self.assertEqual(self.got(low), (None,) * 3)
        side = base + np.array([-base[33, 0] - 2.0, 0.0])              # one eye corner 2 px out at the left
        self.assertEqual(self.got(side), (None,) * 3)
        side = base + np.array([W - 1 - base[263, 0] - 15.0, 0.0])     # the other 15 px inside the right edge: read
        self.assertLess(out_share(side), 0.10)
        self.assertTrue(all(type(x) is float for x in self.got(side)))
        side[263, 0] = W + 1.0                                         # that one point out at the right
        self.assertLess(out_share(side), 0.10)
        self.assertEqual(self.got(side), (None,) * 3)
        ys = np.sort(base[:468, 1])
        few, many = base - np.array([0.0, ys[20] + 0.5]), base - np.array([0.0, ys[60] + 0.5])     # the top cut
        self.assertTrue(0.03 < out_share(few) < 0.10 < out_share(many) < 0.2, (out_share(few), out_share(many)))
        self.assertGreater(min(few[[33, 133, 362, 263, 152], 1].min(), many[[33, 133, 362, 263, 152], 1].min()), 0)
        v = self.got(few)
        self.assertTrue(all(type(x) is float for x in v), v)
        self.assertAlmostEqual(v[0], 0.6, delta=0.004)
        self.assertEqual(self.got(many), (None,) * 3)

    def test_none_when_the_chin_is_far_off_the_fit(self):
        """An eye-to-chin length over FRAMING_CHIN_MAX (0.25) off the fitted face's: not read (None), never scaled."""
        base = framed(0, 0, 0, 0.4, 0.45, 0.0)
        d = base[152, 1] - base[[33, 133, 362, 263], 1].mean()
        for k, ok in ((0.2, True), (0.32, False), (-0.2, True), (-0.32, False)):
            pts = base.copy()
            pts[152, 1] += k * d
            v = self.got(pts)
            self.assertEqual(all(x is not None for x in v), ok, (k, v))
            self.assertEqual(any(x is not None for x in v), ok, (k, v))

    def test_the_framing_takes_the_468_points(self):
        base = framed(-25, 10, 5, 0.3, 0.5, 0.1)
        pts = base.copy()
        pts[468:] += 40.0
        self.assertEqual(self.got(base), self.got(pts))


@unittest.skipUnless(ASSETS_OK, ASSETS_WHY)
class Pitch(unittest.TestCase):
    """Round B: pitch_deg on the camera's scale (PITCH_OFFSET_DEG + PITCH_SLOPE x the fit's pitch), or None."""

    def rest(self, yaw, pitch, roll=0.0, gap_m=0.0, lens_mm=85.0):
        """The canonical face with the inner lips gap_m apart (0: closed, a face at rest)."""
        pts = framed(yaw, pitch, roll, 0.36, 0.45, 0.0, lens_mm=lens_mm)
        px = 0.36 * H / 1.25 / SPAN_M                                     # px per metre at the face centre
        pts[14, 1] = pts[13, 1] + gap_m * px
        return pts

    def test_the_constants(self):
        self.assertEqual((P.PITCH_OFFSET_DEG, P.PITCH_SLOPE), (-2.4, 0.959))
        self.assertEqual((P.PITCH_YAW_MAX, P.PITCH_RANGE), (20.0, (-12.0, 14.0)))

    def test_the_line(self):
        """A face at rest inside the yaw limit: the served pitch is the line over the fit's own pitch, rounded to
        0.1 (the canonical face's fit reads the camera's pitch, so the served value is the line at that pitch)."""
        for yaw, pitch, lens in ((0, 0, 85.0), (10, 8, 85.0), (-15, -6, 85.0), (5, 12, 50.0), (-8, 3, 135.0)):
            data = scene_of(self.rest(yaw, pitch, lens_mm=lens))
            fit = read(data)[1]
            self.assertLess(abs(fit - pitch), 1.5, (yaw, pitch, lens))
            v = measure(data)['pitch_deg']
            self.assertIs(type(v), float)
            self.assertEqual(v, P._r(P.PITCH_OFFSET_DEG + P.PITCH_SLOPE * fit))
        lo, hi = (measure(scene_of(self.rest(0, p)))['pitch_deg'] for p in (-5, 10))
        self.assertAlmostEqual(hi - lo, 15 * P.PITCH_SLOPE, delta=0.3)     # + = the camera above the face

    def test_none_beyond_the_yaw_limit(self):
        for yaw, served in ((19.0, True), (-19.0, True), (21.5, False), (-21.5, False), (40.0, False)):
            v = measure(scene_of(self.rest(yaw, 5)))
            self.assertEqual(v['pitch_deg'] is not None, served, yaw)
            self.assertIs(type(v['yaw_deg']), float)                       # the yaw is served either way

    def test_none_with_the_lips_apart(self):
        for gap_m, served in ((0.0, True), (0.0015, True), (0.0025, False), (0.008, False)):
            v = measure(scene_of(self.rest(5, 4, gap_m=gap_m)))
            self.assertEqual(v['pitch_deg'] is not None, served, gap_m)
        self.assertAlmostEqual(P.lips_apart_m(self.rest(5, 4, gap_m=0.004)[:468], W, H,
                                              P.solve(self.rest(5, 4, gap_m=0.004)[:468], W, H)), 0.004, delta=0.0004)

    def test_none_outside_the_range(self):
        """The line holds inside PITCH_RANGE only: a served value beyond either end is None, never clipped."""
        inv = lambda served: (served - P.PITCH_OFFSET_DEG) / P.PITCH_SLOPE     # noqa: E731
        for end, sign in ((P.PITCH_RANGE[0], -1), (P.PITCH_RANGE[1], 1)):
            self.assertIsNotNone(measure(scene_of(self.rest(0, inv(end) - sign * 1.0)))['pitch_deg'], end)
            self.assertIsNone(measure(scene_of(self.rest(0, inv(end) + sign * 1.5)))['pitch_deg'], end)

    def test_the_pitch_takes_the_fit_given(self):
        pts = self.rest(5, 4)[:468]
        sol = P.solve(pts, W, H)
        self.assertEqual(P.pitch(pts, W, H, sol), P.PITCH_OFFSET_DEG + P.PITCH_SLOPE * sol[1])
        self.assertIsNone(P.pitch(pts, W, H, (25.0,) + tuple(sol[1:])))


class Spec(unittest.TestCase):
    def test_the_row(self):
        s = registry.all_specs()[P.NAME]
        self.assertEqual(s['status'], 'built')
        self.assertEqual(s['layout'], 'flat')
        self.assertEqual(s['keys'], tuple(KEYS))
        self.assertEqual(s['types'], {'yaw_deg': 'num', 'pitch_deg': 'num_or_none', 'roll_deg': 'num',
                                      'distance_m': 'none', 'focal_mm': 'none', 'face_frac': 'num_or_none',
                                      'face_y': 'num_or_none', 'offset_x': 'num_or_none'})
        v = {'yaw_deg': 10.0, 'pitch_deg': None, 'roll_deg': 0.0, 'distance_m': None, 'focal_mm': None,
             'face_frac': 0.36, 'face_y': 0.45, 'offset_x': -0.1}
        self.assertEqual(rules.value_problems(s, v), [])
        self.assertEqual(rules.value_problems(s, dict(v, face_frac=None, face_y=None, offset_x=None)), [])
        for k in ('distance_m', 'focal_mm'):                              # a number there is a problem (N1)
            self.assertNotEqual(rules.value_problems(s, dict(v, **{k: 1.0})), [], k)
        self.assertEqual(rules.value_problems(s, dict(v, pitch_deg=4.2)), [])       # Round B: a number or None
        for bad in ('4.2', True, [4.2]):
            self.assertNotEqual(rules.value_problems(s, dict(v, pitch_deg=bad)), [], bad)
        for k in FRAMING:                                                 # a number or None, nothing else; required
            for bad in ('0.36', True, [0.36]):
                self.assertNotEqual(rules.value_problems(s, dict(v, **{k: bad})), [], (k, bad))
            self.assertNotEqual(rules.value_problems(s, {a: b for a, b in v.items() if a != k}), [], k)
        self.assertIn('measure.pose', registry.MEASURE_MODULES)
        self.assertEqual(registry.spec_problems(), [])
        self.assertIs(registry.BODIES[P.NAME], P.camera_pose)
        self.assertEqual(registry.bind_problems(), [])
        self.assertEqual(P.NOMINAL_FOCAL_MM, 85.0)
        self.assertEqual(P.SENSOR_H_MM, 24.0)


@unittest.skipUnless(ASSETS_OK, ASSETS_WHY)
class Client(unittest.TestCase):
    """The real spec and body through MeasureClient on an in-process Dispatcher whose Ctx is given synthetic faces."""

    def setUp(self):
        self.data = {}
        self._orig = SV.Ctx.rgb, SV.Ctx.det
        data = self.data
        SV.Ctx.rgb = lambda ctx, img: data[img.id][0]
        SV.Ctx.det = lambda ctx, img: data[img.id][1]
        d = SV.Dispatcher()
        import server as PS
        self.Refused = PS.Refused
        self.client = MC.MeasureClient(starter=lambda: MC.LocalTransport(d), refused=PS.Refused)
        self.rec = C.shot_m1('hdri', n_lights_built=2, hdri_id='planted_meadow_dusk', stats_label='synthetic_set')
        self.server = C.FakeServer({
            'ref1': C.rec('ref1', C.write_png(f'{self.id()}_ref1.png'), kind='reference', shot=self.rec),
            'r1': C.rec('r1', C.write_png(f'{self.id()}_r1.png'), tier='P2', shot=dict(self.rec, tier='P2'))})

    def tearDown(self):
        SV.Ctx.rgb, SV.Ctx.det = self._orig
        self.client.close()

    def test_served(self):
        self.data.update({'r1': scene(30, 0, 0), 'ref1': scene(-20, 10, 5)})
        out = self.client.measure(P.NAME, {'image': 'r1'}, self.server)
        self.assertEqual(out['kind'], 'pose')
        self.assertEqual(list(out['value']), KEYS)
        self.assertLess(abs(out['value']['yaw_deg'] - 30), 0.5)
        self.assertIsNone(out['value']['focal_mm'])
        self.assertTrue(all(type(out['value'][k]) is float for k in FRAMING), out['value'])
        self.data['ref1'] = scene_of(framed(-20, 10, 5, 0.3, 0.55, 0.2))        # a reference: the same reading
        out = self.client.measure(P.NAME, {'image': 'ref1'}, self.server)
        for k, want in zip(FRAMING, (0.3, 0.55, 0.2)):
            self.assertAlmostEqual(out['value'][k], want, delta=0.003, msg=k)
        self.data['r1'] = scene(60, 0, 0)                                       # past the yaw limit: None, served
        far = self.client.measure(P.NAME, {'image': 'r1'}, self.server)['value']
        self.assertEqual([far[k] for k in FRAMING], [None] * 3)
        self.assertLess(abs(far['yaw_deg'] - 60), 0.5)
        self.assertLess(abs(out['value']['yaw_deg'] + 20), 0.5)
        self.assertLess(abs(out['value']['roll_deg'] - 5), 0.5)
        self.assertIsNone(far['pitch_deg'])                                     # past the pitch's yaw limit too
        self.data['r1'] = scene_of(framed(-12, 10, 0, 0.3, 0.55, 0.0))          # at rest, inside it: the line
        near = self.client.measure(P.NAME, {'image': 'r1'}, self.server)['value']
        self.assertAlmostEqual(near['pitch_deg'], P.PITCH_OFFSET_DEG + P.PITCH_SLOPE * 10, delta=1.5)

    def test_refusal_through_the_client(self):
        rgb, det, _ = scene(0, 0, 0)
        self.data.update({'r1': (rgb, dict(det, found=False), None)})
        with self.assertRaises(self.Refused) as cm:
            self.client.measure(P.NAME, {'image': 'r1'}, self.server)
        self.assertIn('no face was found reliably in r1', str(cm.exception))

    def test_texts_pass_the_leak_scan(self):
        images = {'image': [C.img('ref1', kind='reference', shot=self.rec), C.img('r1', shot=self.rec)]}
        hidden = rules.secret_strings(images)
        self.assertTrue(any(len(s) >= 6 for s in hidden))
        for t in (P.TEXT_NO_FACE, P.TEXT_FIT, P.TEXT_SMALL):
            for iid in ('ref1', 'ref5', 'r1', 'r24'):
                s = t.format(iid=iid)
                self.assertEqual(rules.clean_text(s), s)
                self.assertEqual(rules.leak_problems(s, hidden), [], s)
                self.assertFalse(any(ch.isdigit() for ch in s.replace(iid, '')), s)
        self.data.update({'r1': scene(30, 0, 0)})
        v = self.client.measure(P.NAME, {'image': 'r1'}, self.server)['value']
        self.assertEqual(rules.leak_problems(v, hidden), [])

    def test_scan_would_catch_a_leaf(self):
        hidden = rules.secret_strings({'image': [C.img('ref1', kind='reference', shot=self.rec),
                                                 C.img('r1', shot=self.rec)]})
        leaf = sorted(s for s in hidden if len(s) >= 6)[0]
        self.assertNotEqual(rules.leak_problems(P.TEXT_FIT.format(iid=leaf), hidden), [])


if __name__ == '__main__':
    unittest.main()
