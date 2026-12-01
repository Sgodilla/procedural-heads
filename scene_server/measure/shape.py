"""compare_shape's image side: one image -> the 13 observed features in mm, and the target estimates (SPEC D6).

REVIEW1 Q7 item 10: no single-image shape function existed (only e9_named / front_measures main() loops). This is it:
  m = measures_mm(pts_px, mm_per_px)              # {feature: mm}, the 10 named (E9 q3c) + 3 iris (v2_checks)
  y, se = estimate(m, form='abs')                 # fit_measured.FaceFit.estimate's formulas, without the E2 model
The formulas are e9_named.measure ('xw', 'dy', 'dist_side', 'dy_side'; front view, image y down) and
front_measures.iris_img, on MediaPipe points chosen by the frozen landmark -> MediaPipe map (named_pts.json, built by
e9_named.lmk_to_mp). VALID FOR FRONT VIEWS ONLY: the calibration (E9 q3c, v2_checks) is 200 front pilot renders
(s1: yaw 0, pitch 3, face_frac 0.36). front_ok() refuses |yaw| > FRONT_MAX_YAW by the MediaPipe matrix.

mm scale (REVIEW1 Q7 item 4): E9 used the TRUE eye-centre depth (e9lib.Shot.mmpp_face), a truth input. Here the scale
comes from the shot's camera record: mm_per_px_face_ctr (mh_render.cam_info at the head frame's centre), times
(record long side / image long side) when postfx resized the image. The two scales differ by a per-face factor (the
eye centres sit in front of the frame centre), so the frozen E9 intercepts carry a small bias under this scale; E10
reports it (truth arm) and its proposed spec fits a camera-matched calibration.

freeze(): writes data/shape_calibration_v1.json (+ .sha256) from e9_summary.json q3c, v2_checks/front_measures.json
and named_pts.json; parity with serverlib/fit_measured.calibration() is exact (checked in freeze()).
"""
import json
import math
import os

import numpy as np

from . import DATA, frozen_json, sha256_file

NAMED = ['jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width', 'eye_height',
         'upper_lip_height', 'lower_lip_height', 'brow_height']
IRIS = ['iris_spacing', 'iris_drop_nasion', 'iris_rise_menton']
OBSERVED = NAMED + IRIS                       # fit_measured.OBSERVED order
KINDS = {                                     # e2lib.FEATURES (name: kind, landmark names)
    'jaw_width': ('xw', ('jaw_angle',)),
    'chin_height': ('dy', ('lip_border_lo', 'menton')),
    'philtrum_length': ('dy', ('subnasale', 'lip_border_up')),
    'nose_length': ('dy', ('nasion', 'subnasale')),
    'eye_spacing': ('xw', ('eye_inner',)),
    'eye_width': ('dist_side', ('eye_inner', 'eye_outer')),
    'eye_height': ('dy_side', ('lid_up', 'lid_lo')),
    'upper_lip_height': ('dy', ('lip_border_up', 'lip_contact_up')),
    'lower_lip_height': ('dy', ('lip_contact_lo', 'lip_border_lo')),
    'brow_height': ('dy_side', ('brow_mid', 'lid_up')),
}
IR_R, IR_L = 468, 473
K_ABS, K_PAIR = 1.0, 1.45                     # SPEC D6 / fit_measured
FRONT_MAX_YAW = 25.0                          # degrees (MediaPipe matrix); s5 close-ups reach 18
CAL_FILE = os.path.join(DATA, 'shape_calibration_v1.json')
SRC = {'e9_summary': '/data/chargen_data/primitives_2026-11-11/e9_observe/e9_summary.json',
       'named_pts': '/data/chargen_data/primitives_2026-11-11/e9_observe/named_pts.json'}
_CAL = {}


def calibration():
    if not _CAL:
        _CAL.update(frozen_json('shape_calibration'))
    return _CAL


def mp_map():
    return {k: int(v) for k, v in calibration()['landmark_to_mediapipe'].items()}


def _named(kind, ls, P, mp):
    g = lambda n: P[mp[n]]                    # noqa: E731
    if kind == 'xw':
        return g(ls[0] + '_L')[0] - g(ls[0] + '_R')[0]
    if kind == 'dy':
        return -(g(ls[0])[1] - g(ls[1])[1])
    if kind == 'dist_side':
        return 0.5 * sum(np.linalg.norm(g(ls[0] + s) - g(ls[1] + s)) for s in ('_L', '_R'))
    if kind == 'dy_side':
        return 0.5 * sum(-(g(ls[0] + s)[1] - g(ls[1] + s)[1]) for s in ('_L', '_R'))
    raise ValueError(kind)


def measures_mm(pts_px, mm_per_px, mp=None):
    """{feature: mm} of the 13 observed features from 478 MediaPipe points (pixels, image axes) and the scale."""
    mp = mp or mp_map()
    P = np.asarray(pts_px, np.float64) * float(mm_per_px)
    out = {f: float(_named(*KINDS[f], P, mp)) for f in NAMED}
    yc = 0.5 * (P[IR_R][1] + P[IR_L][1])
    out['iris_spacing'] = float(P[IR_L][0] - P[IR_R][0])
    out['iris_drop_nasion'] = float(yc - P[mp['nasion']][1])
    out['iris_rise_menton'] = float(P[mp['menton']][1] - yc)
    return out


def mm_per_px(cam_record, image_shape=None):
    """The shot's scale (mm per pixel at the head frame centre) for an image of image_shape (H, W): the camera
    record's mm_per_px_face_ctr at its own resolution, scaled when the image was resized (postfx)."""
    s = float(cam_record['mm_per_px_face_ctr'])
    if image_shape is not None and cam_record.get('res'):
        s *= max(cam_record['res']) / float(max(image_shape[:2]))
    return s


def front_ok(pose):
    """(ok, why): the abs calibration is front-only."""
    if pose is None:
        return False, 'no pose'
    if abs(pose[0]) > FRONT_MAX_YAW:
        return False, f'|yaw| {abs(pose[0]):.1f} > {FRONT_MAX_YAW}'
    return True, ''


def estimate(m_ref, form='abs', f_current=None, m_render=None, k=None, cal=None):
    """fit_measured.FaceFit.estimate: per feature y and se. 'abs': y = (m_ref - intercept) / slope (cal: per-feature
    {slope, intercept} overrides, e.g. a camera-matched calibration); 'pair': y = f_current + (m_ref - m_render) /
    slope. se = hypot(k * single_image_sd, shot_sd)."""
    if form not in ('abs', 'pair'):
        raise ValueError(form)
    k = (K_ABS if form == 'abs' else K_PAIR) if k is None else k
    C = calibration()['features']
    y, se = {}, {}
    for f in OBSERVED:
        c = C[f]
        if form == 'abs':
            lc = (cal or {}).get(f, c)
            y[f] = (m_ref[f] - lc['intercept']) / lc['slope']
        else:
            y[f] = f_current[f] + (m_ref[f] - m_render[f]) / c['slope']
        se[f] = float(math.hypot(k * c['single_image_sd_mm'], c['shot_sd_mm']))
    return y, se


def freeze(out=CAL_FILE, check_against_fit_measured=True):
    """Write the frozen calibration from the experiment files and check it against fit_measured.calibration()."""
    q = json.load(open(SRC['e9_summary']))['q3c_named_measures']
    fm_path = os.path.join(os.path.dirname(os.path.dirname(DATA)), '..', 'design', 'primitives', 'v2_checks',
                           'front_measures.json')
    fm_path = os.path.normpath(fm_path)
    fm = json.load(open(fm_path))['iris']
    named_pts = json.load(open(SRC['named_pts']))['landmark_to_mediapipe']
    feats = {}
    for f in NAMED:
        feats[f] = {k: q[f][k] for k in ('slope', 'intercept', 'r2', 'single_image_sd_mm')}
        feats[f]['shot_sd_mm'] = q[f]['mdc_mm_all'] / 2
    for f in IRIS:
        feats[f] = {k: fm[f][k] for k in ('slope', 'intercept', 'r2', 'single_image_sd_mm')}
        feats[f]['shot_sd_mm'] = fm[f]['mdc_mm_all'] / 2
    need = sorted({ls + s for f in NAMED for ls in KINDS[f][1] for s in ('', '_L', '_R')} | {'nasion', 'menton'})
    mp = {k: int(named_pts[k]['mp_point']) for k in need if k in named_pts}
    for f in NAMED:                           # every point a formula reads is in the map
        kind, ls = KINDS[f]
        names = [l + s for l in ls for s in (('_L', '_R') if kind in ('xw', 'dist_side', 'dy_side') else ('',))]
        miss = [n for n in names if n not in mp]
        if miss:
            raise KeyError(f'{f}: no MediaPipe point for {miss}')
    rec = {'what': 'compare_shape frozen calibration v1 (front view, studio light; E9 q3c + v2_checks iris)',
           'view': 'front (s1: yaw 0, pitch 3, face_frac 0.36, 768x1024); scale of the source: true eye-centre depth',
           'sources': {'e9_summary': {'path': SRC['e9_summary'], 'sha256': sha256_file(SRC['e9_summary'])},
                       'front_measures': {'path': 'design/primitives/v2_checks/front_measures.json',
                                          'sha256': sha256_file(fm_path)},
                       'named_pts': {'path': SRC['named_pts'], 'sha256': sha256_file(SRC['named_pts'])}},
           'k_abs': K_ABS, 'k_pair': K_PAIR, 'features': feats, 'landmark_to_mediapipe': mp}
    if check_against_fit_measured:
        import subprocess
        import sys
        prim = os.path.normpath(os.path.join(os.path.dirname(os.path.dirname(DATA)), '..', 'design', 'primitives'))
        code = ('import json, sys; sys.dont_write_bytecode = True; sys.path.insert(0, %r); import fit_measured; '
                'print("@@CAL@@" + json.dumps(fit_measured.calibration()))' % os.path.join(prim, 'serverlib'))
        r = subprocess.run([sys.executable, '-I', '-B', '-c', code], capture_output=True, text=True, check=True)
        ref = json.loads(r.stdout.split('@@CAL@@', 1)[1])
        if ref != feats:
            raise RuntimeError('frozen calibration differs from fit_measured.calibration()')
        rec['parity'] = 'equal to serverlib/fit_measured.calibration() (all 13 features, all keys)'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    with open(out + '.sha256', 'w') as f:
        f.write(sha256_file(out) + '  ' + os.path.basename(out) + '\n')
    return rec
