"""measure.camera_pose (P13 D4, service side, venv_tools): the camera's yaw, pitch and roll about the
face, from the 468 face-mesh points of MediaPipe's 478 (the shared TTA9 detection, its per-point median; the 10 iris
points are not used) and MediaPipe's canonical face (canon.py: the 468-vertex metric mesh of the frozen
face_landmarker.task; not MetaHuman data).

A perspective-n-point fit (OpenCV SQPnP, then Levenberg-Marquardt) of the 468 canonical vertices to the detected
points at a FIXED nominal focal length (NOMINAL_FOCAL_MM over SENSOR_H_MM of image height, P4's camera convention:
f_px = focal_mm * H / 24; the principal point the image centre). The angles are the camera's, seen from the face
centre CTR in the head frame (x the subject's left, y up, z out of the face), as camera.set_view sets them: yaw_deg
+ = the camera towards the subject's left, pitch_deg + = the camera above the face, roll_deg = the camera's turn
about its own axis. CTR: x 0; y midway between eye level + 2.2 cm and the chin; z 0.5 cm behind the eye corners
(the generator's face centre). The canonical face sits tilted against the generator's head frame; HEAD_TILT_DEG
turns it about its x axis before the fit (at yaw 0 this lowers the pitch by HEAD_TILT_DEG and leaves yaw and roll),
set on 2 library faces and tested on 2 others (D4 ruling Q-b (i) of 16 Nov; identity_v21 faces picked label-free by
sha256 order): on P4's camera (main ffd206e), front views at pitch 0 and +-15 of L2_0040 and L3_0150 read the pitch
-0.17 deg off on average (sd 1.64, 6 renders), so -0.2. (Renders of the older M0 camera read +5.8: that camera's
convention, not the face's tilt.)

distance_m and focal_mm are always None, never a number (D4 ruling Q-a (i) of 16 Nov): on 85 mm renders a focal
search over the fit's error found 20-60 mm, so one image does not fix the focal, nor the distance with it; and a
reference's shot record is private. The angles hardly depend on the focal chosen (85 mm and 600 mm gave the
same angles on the D3 renders), so they are read at the nominal one.
pitch_deg was always None until Round B (D4 ruling (a) of 16 Nov, after the frozen test failed): pose.py frozen (b689ebbc...)
with HEAD_TILT_DEG set on L2_0040 and L3_0150, the test faces L2_1075 and L2_0241 read yaw within 0.6 deg and roll
within 0.9, but the pitch +3 and +7 deg off (pass: 5). A rigid fit of the canonical face cannot tell the camera's
pitch from the face's own brow-to-chin profile, so the bias depends on the face. HEAD_TILT_DEG stays as frozen; it
feeds no served value. reading() keeps the fit's own pitch for the tests.

PITCH (Round B): pitch_deg is served on the camera's scale, as a number with a stated error, or None.
A photo that comes with no notes has no other source of its camera's pitch, and the face rows that depend on it
(chin_height moves about 5 mm per 10 degrees) cannot be compared without it. The face's own part of the fit's pitch
is not removed (terms of the chin, nose and brow lengths took nothing off the error): one straight line puts the
fit's pitch on camera.set_view's scale, served = PITCH_OFFSET_DEG + PITCH_SLOPE x fit, fitted by least squares on
the 22 Nov set's TRAIN-block photos only (tools/r3b/laptop/round_b/fit_pitch.py on cache_lm.py's cache: 3,466 photos
of 2,209 people at rest, 50-135 mm, drawn pitch -16..26). Error on held-out people, served minus drawn, degrees:
  dev + eval (162 photos)   mean -0.17   sd 2.13   90 % within 3.60   worst 7.0
  test blocks (625)         mean +0.07   sd 2.33   90 % within 3.85   worst 7.4
  Round A sheet photos (47; framing off centre, roll, closed-lip expressions)   +0.37   2.05   3.67   4.8
The lens moves it by under 0.3 (50 against 135 mm). Most of the error is the face's own: two photos of one person
err alike (the difference of their errors: sd 1.17), so two pictures of ONE face compare to about 1 degree, and a
photo against a render of another head to the 2.3 above.
None (never a guessed number): the fit's |yaw| over PITCH_YAW_MAX (held-out photos beyond it read 2.2 low); the
inner lips over LIP_REST_M apart (a dropped jaw lengthens the face; the train photos are all at rest, and the 19
held-out photos with the lips apart read with sd 3.1); a served value outside PITCH_RANGE (beyond it the line no
longer holds: the 104 held-out photos outside read 4.1 low).
Refused with fixed texts (never a number): an image with no reliable face; a face too small to fit (review S1 of 17
Nov): the 468 points' larger extent under MIN_FACE_FRAC of the image height (OpenCV's SQPnP asserts on the spread of
the points over the focal; at the nominal lens it failed below about 40 px of face in a 1024-px frame, 0.039 of the
height, and read 48 px exactly, so 0.06 leaves a margin); a fit that fails (any OpenCV error inside the fit is a
failed fit, never an exception) or fits poorly: the reprojection RMS over the points' RMS spread about their mean
above FIT_MAX (the D3 dev renders, 101 front views of 2 faces: median 0.064, worst 0.083; 468 points on one line 0.47).

FRAMING (Round A): face_frac, face_y and offset_x of the face in the picture, in camera.set_framing's
units, so that a reference's reading passed to camera.set_framing frames the render as the photo is framed. From the
picture alone (the same points and fit as the angles; no shot record, no trusted input), the same code on references
and renders. What set_framing means (photostyle._camera on the held frame of mh_import.landmarks): the face centre is
on the midline at the eyeballs' depth, midway between 2.2 cm above eye level and the chin's underside; span is that
brow-to-chin length; the camera stands 1.25 x span / face_frac x lens / 24 from the centre, so the span covers
face_frac / 1.25 of the frame height at the centre's distance; a lens shift puts the centre at (0.5 + offset_x of the
width, face_y of the height from the top). Read here (framing()):
  chin      this face's eye-line-to-chin length (the 4 eye corners' mean to point 152, along the head's up axis in
            the image) over the fitted canonical face's, minus 1: the rigid fit takes the face's size, not its length
  span      SPAN_M x (1 + SPAN_CHIN x chin) x f / depth, in px (f the nominal focal, depth the fit's depth of CTR)
  centre    the fit's projection of CTR + (CTR_LEFT_M, CTR_UP_M + CTR_UP_CHIN x chin, 0)
  face_frac = 1.25 x span / H, face_y = centre y / H, offset_x = centre x / W - 0.5, each rounded to 3 decimals; not
  clipped to set_framing's ranges (a face larger than 0.7 of the frame reads larger than 0.7).
An open jaw lowers the chin, which is not the framing's chin (the frame is held from the face at rest). When the
inner lips (13, 14) are over LIP_REST_M apart, the lower lip's distance under the eye line is compared with its rest
place (1 + LOWER_LIP_REST of the fitted face's), and LIP_DROP_SHARE of that drop (at most the lips' opening) is taken
off the eye-to-chin length. A smile with teeth mostly lifts the upper lip, so it takes little; closed lips take none.
Constants, all from this project's own renders with their shot records, by least squares in code:
  SPAN_M, SPAN_CHIN, CTR_LEFT_M, CTR_UP_M, CTR_UP_CHIN   the 22 Nov review set (r3b stage_eval3y: 67 people, 137
            pictures at |yaw| <= 39, at rest, centred, face_frac 0.28-0.60, 50-135 mm)
  LOWER_LIP_REST   the same 137 pictures' mean; LIP_REST_M 2 mm: above their largest lip gap (1.7 mm; mean 0.25)
  LIP_DROP_SHARE   the 7 pictures of Round A's sheet 1 with the lips apart (face_frac error 0.010 -> 0.005 mean;
            left one out: 0.006)
Held-out check, Round A sheet 1 (24 other people, 58 pictures, 52 measured: face_frac 0.23-0.60, face_y 0.34-0.57,
offset_x -0.27..0.17, roll -4..6, 50-135 mm, 12 with an expression), mean absolute error / 95th percentile:
  |yaw| 0-18 (34)   face_frac 0.005 / 0.012   face_y 0.002 / 0.005   offset_x 0.001 / 0.004
  18-25 (8)                   0.004 / 0.008          0.001 / 0.003            0.001 / 0.002
  26-39 (10)                  0.006 / 0.010          0.004 / 0.007            0.002 / 0.005
(the review set itself: 0.005 / 0.013, 0.002 / 0.004, 0.001 / 0.003 at 0-18; its 20 pictures at yaw 20, pitch 24 read
face_frac 0.010 / 0.017, low by 0.009). Other lenses than the nominal: about 1 % of face_frac at 50 mm.
None for all three keys (yaw and roll are still served; never a guessed number):
  - the fit's |yaw| over FRAMING_YAW_MAX: tested to 39 (the main photos' range); no picture between 39 and 78 was
    there to test, and at 78 MediaPipe finds few faces;
  - an eye corner or the chin point outside the frame, or over FRAMING_OUT_MAX of the 468 points outside it: on 1,096
    re-framed crops of the review set (a zoomed, shifted, rolled crop about the face centre is the same camera with
    another framing) the worst face_frac error was 0.037 (7.3 % of itself) under this rule and 0.36 without it. No
    crop inside Round A's drawn ranges (face_frac 0.20-0.62, face_y 0.32-0.58, |offset_x| <= 0.28) was None; from
    face_frac 0.5 with |offset_x| near 0.3 the face leaves the frame's side;
  - a chin term beyond +-FRAMING_CHIN_MAX (points that are not a face's proportions).
"""
import math

import numpy as np

from . import canon as CN
from . import registry

NAME = 'measure.camera_pose'
NOMINAL_FOCAL_MM = 85.0
SENSOR_H_MM = 24.0
HEAD_TILT_DEG = -0.2
FIT_MAX = 0.15
MIN_FACE_FRAC = 0.06
EYE_CORNERS = (33, 133, 362, 263)
CHIN = 152
FRAMING_KEYS = ('face_frac', 'face_y', 'offset_x')
SPAN_TO_FRAME = 1.25                 # photostyle._camera: the frame height is 1.25 x span / face_frac at the face
SPAN_M = 0.14505
SPAN_CHIN = 0.8542
CTR_UP_M = 0.00266
CTR_LEFT_M = -0.00043
CTR_UP_CHIN = -0.04042
INNER_LIPS = (13, 14)                # the upper and the lower lip's inner edge, on the midline
LIP_REST_M = 0.002
LOWER_LIP_REST = -0.0405
LIP_DROP_SHARE = 0.93
FRAMING_YAW_MAX = 45.0
FRAMING_OUT_MAX = 0.10
FRAMING_CHIN_MAX = 0.25
PITCH_OFFSET_DEG = -2.4              # served pitch = PITCH_OFFSET_DEG + PITCH_SLOPE x the fit's pitch (module text: PITCH)
PITCH_SLOPE = 0.959
PITCH_YAW_MAX = 20.0
PITCH_RANGE = (-12.0, 14.0)
TEXT_NO_FACE = ('camera_pose: no face was found reliably in {iid}; the camera pose is read from the face, so render '
                'it in view')
TEXT_FIT = 'camera_pose: the face points in {iid} do not fit a head; the camera pose is not measured in this image'
TEXT_SMALL = ('camera_pose: the face in {iid} is too small to read the camera pose; render it larger (a closer '
              'framing)')
_C = {}


def model():
    """(468, 3) canonical vertices in metres, turned by HEAD_TILT_DEG about x, and the face centre in that frame."""
    if 'v' not in _C:
        V = CN.canonical_mesh().astype(np.float64) / 100.0
        eye_y = V[list(EYE_CORNERS), 1].mean()
        ctr = np.array([0.0, 0.5 * (eye_y + 0.022 + V[CHIN, 1]), V[list(EYE_CORNERS), 2].mean() - 0.005])
        t = math.radians(HEAD_TILT_DEG)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(t), -math.sin(t)], [0.0, math.sin(t), math.cos(t)]])
        _C['v'], _C['ctr'] = V @ Rx.T, Rx @ ctr
    return _C['v'], _C['ctr']


def solve(pts, W, H):
    """pts (468, 2) image points (px) -> (yaw, pitch, roll, R, t, f): the angles in degrees, and the fitted camera
    (model point X -> R @ X + t in the camera's frame, x right, y down, z forward; f the nominal focal in px), or
    None when the fit fails."""
    import cv2
    V, ctr = model()
    f = NOMINAL_FOCAL_MM * H / SENSOR_H_MM
    # the principal point the image centre; moving it barely moves yaw and roll (the face-to-camera direction hardly
    # depends on it: review R8 of 17 Nov, a near-equivalent mutant)
    K = np.array([[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]])
    pts = np.ascontiguousarray(pts, np.float64)
    if pts.shape != (len(V), 2) or not np.all(np.isfinite(pts)):
        return None
    try:
        ok, rv, tv = cv2.solvePnP(V, pts, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
        rv, tv = cv2.solvePnPRefineLM(V, pts, K, None, rv, tv)
        if not (np.all(np.isfinite(rv)) and np.all(np.isfinite(tv))):
            return None
        pr = cv2.projectPoints(V, rv, tv, K, None)[0][:, 0]
        R = cv2.Rodrigues(rv)[0]
    except cv2.error:                                                # e.g. SQPnP's spread assertion: a failed fit
        return None
    spread = float(np.sqrt(np.mean(np.sum((pts - pts.mean(0)) ** 2, 1))))
    if not spread > 0 or float(np.sqrt(np.mean(np.sum((pr - pts) ** 2, 1)))) > FIT_MAX * spread:
        return None
    if float(np.median((V @ R.T + tv[:, 0])[:, 2])) <= 0:            # the face behind the camera
        return None
    d = -R.T @ tv[:, 0] - ctr
    dist = float(np.linalg.norm(d))
    if dist <= 0:
        return None
    zc = d / dist
    xc = np.cross([0.0, 1.0, 0.0], zc)
    if float(np.linalg.norm(xc)) < 1e-9:                             # straight above or below: yaw is undefined
        return None
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    u = -R[1]                                                        # the camera's up (OpenCV y is down)
    yaw = math.degrees(math.atan2(d[0], d[2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, d[1] / dist))))
    roll = math.degrees(math.atan2(-float(u @ xc), float(u @ yc)))
    return yaw, pitch, roll, R, tv[:, 0].copy(), f


def fit(pts, W, H):
    """pts (468, 2) image points (px) -> (yaw, pitch, roll) in degrees, or None when the fit fails."""
    got = solve(pts, W, H)
    return None if got is None else got[:3]


def framing(pts, W, H, sol):
    """(face_frac, face_y, offset_x) of the face in the picture, in camera.set_framing's units, from the points and
    their fit sol (solve()'s answer); None when the framing is not read (the module text: FRAMING)."""
    yaw, _pitch, _roll, R, t, f = sol
    pts = np.asarray(pts, np.float64)
    if not abs(yaw) <= FRAMING_YAW_MAX:
        return None
    inside = (pts[:, 0] >= 0) & (pts[:, 0] <= W - 1) & (pts[:, 1] >= 0) & (pts[:, 1] <= H - 1)
    key = list(EYE_CORNERS) + [CHIN]
    lip_up, lip_low = INNER_LIPS
    if not bool(inside[key].all()) or 1.0 - float(inside.mean()) > FRAMING_OUT_MAX:
        return None
    V, ctr = model()

    def proj(X):
        q = np.atleast_2d(X) @ R.T + t
        return np.stack([W / 2.0 + f * q[:, 0] / q[:, 2], H / 2.0 + f * q[:, 1] / q[:, 2]], 1)

    c0 = proj(ctr)[0]
    up = proj(ctr + np.array([0.0, 0.01, 0.0]))[0] - c0              # the head's up axis in the image
    n = float(np.linalg.norm(up))
    depth = float((R @ ctr + t)[2])                                  # of the face centre, along the fit's axis
    if not (n > 0 and depth > 0):
        return None
    down = -up / n
    mod = proj(V[key + [lip_low]])
    eyes_mod, eyes_pic = mod[:4].mean(0), pts[list(EYE_CORNERS)].mean(0)
    d_mod = float((mod[4] - eyes_mod) @ down)                        # eye line to chin: the fitted canonical face
    d_pic = float((pts[CHIN] - eyes_pic) @ down)                     # and this face
    l_mod = float((mod[5] - eyes_mod) @ down)                        # eye line to the lower lip, the same two
    l_pic = float((pts[lip_low] - eyes_pic) @ down)
    if not (d_mod > 0 and d_pic > 0 and l_mod > 0):
        return None
    scale = f / depth                                                # px per metre at the face centre
    opened = max(0.0, float((pts[lip_low] - pts[lip_up]) @ down) - LIP_REST_M * scale)     # the lips apart, px
    drop = min(max(0.0, l_pic / l_mod - 1.0 - LOWER_LIP_REST) * l_mod, opened)   # the lower lip under its rest place
    chin = (d_pic - LIP_DROP_SHARE * drop) / d_mod - 1.0             # the chin, taken back up by the jaw's share
    if not abs(chin) <= FRAMING_CHIN_MAX:
        return None
    span_px = SPAN_M * (1.0 + SPAN_CHIN * chin) * scale              # the brow-to-chin span at the face centre, px
    c = proj(ctr + np.array([CTR_LEFT_M, CTR_UP_M + CTR_UP_CHIN * chin, 0.0]))[0]
    out = SPAN_TO_FRAME * span_px / H, float(c[1]) / H, float(c[0]) / W - 0.5
    return out if all(math.isfinite(x) for x in out) else None


def lips_apart_m(pts, W, H, sol):
    """The inner lips' distance along the head's up axis in the image, in metres at the face centre's depth (the
    fit's scale), or None when the fit gives no up axis."""
    _yaw, _pitch, _roll, R, t, f = sol
    pts = np.asarray(pts, np.float64)
    _V, ctr = model()
    q = np.stack([ctr, ctr + np.array([0.0, 0.01, 0.0])]) @ R.T + t
    p = np.stack([W / 2.0 + f * q[:, 0] / q[:, 2], H / 2.0 + f * q[:, 1] / q[:, 2]], 1)
    up = p[1] - p[0]
    n, depth = float(np.linalg.norm(up)), float(q[0, 2])
    if not (n > 0 and depth > 0):
        return None
    lip_up, lip_low = INNER_LIPS
    return float((pts[lip_low] - pts[lip_up]) @ (-up / n)) * depth / f


def pitch(pts, W, H, sol):
    """The camera's pitch in camera.set_view's degrees (+ = the camera above the face) from the fit sol (solve()'s
    answer), or None when it is not read in this picture (the module text: PITCH)."""
    yaw, raw = float(sol[0]), float(sol[1])
    if not abs(yaw) <= PITCH_YAW_MAX:
        return None
    gap = lips_apart_m(pts, W, H, sol)
    if gap is None or not gap <= LIP_REST_M:
        return None
    p = PITCH_OFFSET_DEG + PITCH_SLOPE * raw
    return p if PITCH_RANGE[0] <= p <= PITCH_RANGE[1] and math.isfinite(p) else None


def _read(ctx, image, say=None):
    """(solve()'s answer, the 468 points, W, H), or the body's refusal (say: another measure's own refusal text)."""
    det = ctx.det(image)
    if det is None or not det.get('found'):
        ctx.refuse(say or TEXT_NO_FACE.format(iid=image.id))
    H, W = ctx.rgb(image).shape[:2]
    n = len(model()[0])
    pts = np.asarray(det['pts'], np.float64)[:n]
    sized = pts.shape == (n, 2) and bool(np.all(np.isfinite(pts)))     # else solve() refuses it (TEXT_FIT)
    if sized and float(np.ptp(pts, 0).max()) < MIN_FACE_FRAC * H:      # too small for SQPnP (review S1)
        ctx.refuse(say or TEXT_SMALL.format(iid=image.id))
    got = solve(pts, W, H)
    if got is None:
        ctx.refuse(say or TEXT_FIT.format(iid=image.id))
    return got, pts, W, H


def reading(ctx, image):
    """(yaw, pitch, roll) of the fit, or the body's refusal. The pitch is the fit's own (the body serves pitch())."""
    return _read(ctx, image)[0][:3]


@registry.body(NAME)
def camera_pose(ctx, image):
    sol, pts, W, H = _read(ctx, image)
    yaw, _pitch, roll = sol[:3]
    pt = pitch(pts, W, H, sol)
    out = {'yaw_deg': _r(yaw), 'pitch_deg': None if pt is None else _r(pt), 'roll_deg': _r(roll), 'distance_m': None,
           'focal_mm': None}
    fr = framing(pts, W, H, sol)
    out.update(zip(FRAMING_KEYS, (None,) * 3 if fr is None else (_r(x, 3) for x in fr)))
    return out


def _r(x, nd=1):
    y = round(float(x), nd)
    return 0.0 if y == 0 else y
