"""measure.face_points (Round B, service side, venv_tools): the face controls read from one photo's
face points (the read-out). Served under api.json's measure name for the face points (never built before; api.json is
not edited: families_r3a's rule), with rows of its own: the model-facing text says what it returns.

A calibrated instrument like shape.calibration() (the coordinator's ruling of 24 Nov): a LINEAR read-out of the
landmark reader's 468 face points, fitted on our own renders against the mesh truth. No judgement of a model: the
points are the frozen reader's, the read-out a committed table (data/readout_table_v1.json, TABLE_SHA256) made by
tools/r3b/laptop/round_b/fit_readout.py.

What it reads: for each face control of the table (face.adjust_<control>), edit_mm: the edit from the start head that
brings the head nearest the photo's (the fitted edits of the people's true meshes: the values the builds were scripted
from before), with se_mm, the read-out's error on people it was not fitted on. A control whose error is not clearly
under its spread has no row: it is left at the start.

How: the 468 points are centred, scaled to unit size and turned onto the table's mean shape (no camera record: the
photo's scale, place in the frame and roll drop out), projected on the table's shape components, and with the pose
fit's yaw and pitch (and their squares) give each control by one linear map.

Fitted on TRAIN-block people only (the main photo, ref1); the error stated per control comes from held-out people
(the table's 'held' rows: dev and eval; fit_readout.py prints the test blocks too). It refuses outside what it was
fitted on: a face the pose fit turns over YAW_MAX, a fitted pitch outside the table's range, lips apart or another
expression signal (expr_signal), no reliable face.
"""
import hashlib
import json
import os

import numpy as np

from . import expr_signal as XS
from . import pose as PO
from . import registry
from . import shape as S

NAME = 'measure.face_points'
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'readout_table_v1.json')
TABLE_SHA256 = 'e4706096615538f837f2bc8f75381808734a1327e0bd43e581e0265b4acbc17f'    # fit_readout.py --write prints it
N_PTS = 468
YAW_MAX = 20.0
KEYS = ('edit_mm', 'se_mm')
TEXT_NO_FACE = ('face_points: no face was found reliably in {iid}; the face controls are read from a front view of '
                'the whole face')
TEXT_NOT_FRONT = ('face_points: {iid} is not a front view (the read-out was fitted on faces turned at most 20 deg, '
                  'seen from near eye level); read a front photo')
TEXT_NOT_REST = ('face_points: the face in {iid} is not at rest (lips apart, a smile or lowered lids); the read-out '
                 'was fitted on faces at rest')
_T = {}


def table(path=None):
    """The committed table, checked against TABLE_SHA256 (path: fit_readout.py's own file, unchecked)."""
    key = path or TABLE
    if key not in _T:
        raw = open(key, 'rb').read()
        if path is None and hashlib.sha256(raw).hexdigest() != TABLE_SHA256:
            raise ImportError('readout_table_v1.json is not the pinned table')
        _T[key] = {k: _array(v) for k, v in json.loads(raw.decode('ascii')).items()}
    return _T[key]


def _array(v):
    """A table value as its array: names str, served bool, counts int, every other number float32 (as fitted)."""
    flat = np.asarray(v).ravel().tolist()
    if all(isinstance(x, str) for x in flat):
        return np.array(v)
    if all(isinstance(x, bool) for x in flat):
        return np.array(v, dtype=bool)
    if all(isinstance(x, int) for x in flat):
        return np.array(v, dtype=np.int64)
    return np.array(v, dtype=np.float32)


def table_text(t):
    """The table as its file's text (fit_readout.py --write): one key per line, a matrix one row per line, every
    number the shortest text of its float32."""
    def cell(x):
        return x if isinstance(x, (str, bool, int)) else float(str(np.float32(x)))

    def conv(a):
        return [conv(x) for x in a] if isinstance(a, list) else cell(a)
    lines = []
    for k in sorted(t):
        a = np.asarray(t[k])
        v = conv((a.astype(np.float32) if a.dtype.kind == 'f' else a).tolist())
        if a.ndim == 2:
            lines.append(json.dumps(k) + ': [\n' + ',\n'.join(json.dumps(r) for r in v) + '\n]')
        else:
            lines.append(json.dumps(k) + ': ' + json.dumps(v))
    return '{\n' + ',\n'.join(lines) + '\n}\n'


def align(pts, mean):
    """(468, 2) points centred, at unit size, turned (no mirror) onto the mean shape."""
    x = np.asarray(pts, np.float64)[:N_PTS, :2]
    x = x - x.mean(0)
    x = x / np.sqrt((x ** 2).sum())
    U, _s, Vt = np.linalg.svd(x.T @ mean)
    D = np.diag([1.0, float(np.sign(np.linalg.det(U @ Vt)))])
    return x @ (U @ D @ Vt)


def pose_terms(yaw, pitch):
    return np.array([pitch, yaw, pitch * pitch, yaw * yaw], np.float64)


def in_range(yaw, pitch, t):
    return abs(yaw) <= YAW_MAX and float(t['pitch_range'][0]) <= pitch <= float(t['pitch_range'][1])


def edits(pts, yaw, pitch, t):
    """Every control's edit (mm) of the table, from one photo's points and the pose fit's yaw and pitch."""
    v = (align(pts, t['mean_shape']) - t['mean_shape']).ravel()
    p = (pose_terms(yaw, pitch) - t['pose_mu']) / t['pose_sd']
    return t['y0'] + v @ t['M'] + p @ t['C']


@registry.body(NAME)
def face_points(ctx, image):
    det = ctx.det(image)
    if det is None or not det.get('found'):
        ctx.refuse(TEXT_NO_FACE.format(iid=image.id))
    sol, pts, _W, _H = PO._read(ctx, image, say=TEXT_NO_FACE.format(iid=image.id))    # too small, no fit: this text
    t = table()
    if not in_range(float(sol[0]), float(sol[1]), t):
        ctx.refuse(TEXT_NOT_FRONT.format(iid=image.id))
    fl = XS.flags(XS.values(det, S.measures_mm(det['pts'], 1.0)['eye_spacing']))
    if any(fl.values()):
        ctx.refuse(TEXT_NOT_REST.format(iid=image.id))
    e = edits(pts, float(sol[0]), float(sol[1]), t)
    return {str(n): {'edit_mm': _r(np.clip(e[j], t['lo'][j], t['hi'][j])), 'se_mm': _r(t['se'][j])}
            for j, n in enumerate(t['names']) if bool(t['served'][j])}


def _r(x):
    y = round(float(x), 2)
    return 0.0 if y == 0 else y
