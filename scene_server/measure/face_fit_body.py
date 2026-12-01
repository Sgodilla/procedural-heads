"""measure.face_fit (service side, venv_tools): the photo fitter (photo_fit.py) as a measure the model
calls. It fits one label-free head shape to the landmark reader's points on 1-3 photos together (each photo its own
camera and expression) and returns:
  shape     {'weights': 405 numbers}: face.set_shape's argument (the fitted shape in the frozen weight space, from the
            start head: FitModel.weights, the map of build_shape_map.py)
  <control> {'fit_mm'}: the fitted shape's reading of each face control (from the start head), a second opinion beside
            measure.face_points' rows
  photo<k>  the photo's id, its fitted yaw, the expression read ('rest' or the strongest row), how far the fitted points
            sit from the photo's (fit_pct, median over the used points, % of the eye distance; mouth_pct for the mouth
            alone), and the overlay's point lists (ov_photo, ov_fit: [x, y] px of the drawn landmarks), which the
            server takes out and draws into an overlay image the model can look at (proto/overlay.py)
Every number is code on the frozen reader's points; no learned judge.

Each photo's expression is the tool's own read (auto_read): the served expression tests
(expr_signal.py, the read-out's and compare_shape's: parted lips, a smile, closed lids) on the reader's points and
scores, from the picture alone. A photo with none of them is held at rest (its expression at zero); a photo with any
has its expression fitted (the shape is the neutral one under it), and with a smile or parted lips its mouth points
are left out of the shape. That read decides; the arguments are the caller's claims about the photos:
  rest      ids of photos the caller sees at rest; a photo whose read disagrees is fitted as read, and the reply says
            so (the photo's row: call=overruled, and a plain line)
  exclude   'id:region' strings: a region's points left out of that photo (regions: eyes, brows, nose, mouth,
            cheeks); the mouth follows the read as above (a claim that disagrees is overruled); the other regions are
            left out as asked
Before 30 Nov the arguments decided; a model cannot see an expression in its pictures (the fv1 model's step-1873
tests: 4 of 10 face_fit cells right, 0 of 4 photos with an expression), the tests can (TRAIN study:
tools/fitter/expr_detect_study.py, auto_gate.py). A photo turned past YAW_MAX is refused, never guessed.

Files (MetaHuman-derived; D: on the laptop, a rented machine only by upload, never git): $CHARGEN_FITTER_DIR (default
the laptop's /data/chargen_data/agent_tmp/fitter/model) holds fit_model_v2.npz and reader_calib_v1.npz, each pinned
by its sha256 here (PINS).
"""
import hashlib
import os

import numpy as np

from . import expr_signal as XS
from . import photo_fit as PF
from . import registry, rules
from . import shape as SH

NAME = 'measure.face_fit'
DIR_DEFAULT = '/data/chargen_data/agent_tmp/fitter/model'
PINS = {'model': ('fit_model_v2.npz', 'e43148fdf8feb258'), 'calib': ('reader_calib_v1.npz', '3594e10a7e86c720')}
BUILT_BY = {'model': 'tools/fitter/build_fit_model.py',
            'calib': 'tools/fitter/calibrate_bias.py (then calibrate_oval_points.py)'}
FILES = dict(PINS)                         # (name, sha256 prefix): the full sha256 is checked by its first 16 hex
YAW_MAX = 60.0
MAX_PHOTOS = 3
EXCLUDABLE = ('eyes', 'brows', 'nose', 'mouth', 'cheeks')
PHOTO_ROWS = tuple(f'photo{k}' for k in range(1, MAX_PHOTOS + 1))
TEXT_NO_FACE = 'face_fit: no face was found reliably in {iid}; fit on photos that show the face'
TEXT_TURNED = ('face_fit: {iid} is turned too far (yaw about {yaw:.0f} deg; at most {lim:.0f}): fit on the other '
               'photos')
TEXT_ARGS = 'face_fit: {what}'
_CACHE = {}
PHOTO_KEYS = ('image', 'yaw_deg', 'expression', 'reads', 'mouth', 'call', 'fit_pct', 'mouth_pct', 'ov_photo', 'ov_fit')
SIGNS = (('smile', 'a smile'), ('lips_apart', 'parted lips'), ('lids', 'lowered lids'))
SPEC = dict(kind='fit', images={'images': 'many'}, args=('rest', 'exclude'), status='built', layout='rows',
            keys=dict({'*': ('fit_mm',), 'shape': ('weights',)}, **{r: PHOTO_KEYS for r in PHOTO_ROWS}),
            optional_rows=PHOTO_ROWS[1:], owner='fitter',
            types={'fit_mm': 'num', 'weights': 'num_list', 'image': 'str', 'yaw_deg': 'num', 'expression': 'str',
                   'reads': 'str', 'mouth': 'str', 'call': 'str',
                   'fit_pct': 'num', 'mouth_pct': 'num', 'ov_photo': 'num_list', 'ov_fit': 'num_list'})
OV_REGIONS = ('eyes', 'brows', 'nose', 'mouth', 'oval')
OV_MAX = 160                               # drawn landmarks per photo at most (every k-th of the visible ones)


def _path(key):
    return os.path.join(os.environ.get('CHARGEN_FITTER_DIR') or DIR_DEFAULT, FILES[key][0])


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def assets():
    """(FitModel, Calibration), loaded once and checked against the pins (a pin of None: not pinned yet, refused)."""
    if 'm' not in _CACHE:
        for key in FILES:
            name, pin = FILES[key]
            if not os.path.exists(_path(key)):
                raise rules.Defect('a missing input', PF.NOT_BUILT.format(name=name, tool=BUILT_BY[key]))
            if pin is None or not _sha(_path(key)).startswith(pin) or len(pin) < 16:
                raise rules.Defect('a missing input', f'{name}: not the pinned fitter file')
        _CACHE['m'] = (PF.FitModel(_path('model')), PF.Calibration(_path('calib')))
    return _CACHE['m']


def _parse(ctx, images, rest, exclude):
    ids = [im.id for im in images]
    if not 1 <= len(images) <= MAX_PHOTOS or len(set(ids)) != len(ids):
        ctx.refuse(TEXT_ARGS.format(what=f'images: 1 to {MAX_PHOTOS} different photos'))
    rest = list(rest or [])
    if any(r not in ids for r in rest):
        ctx.refuse(TEXT_ARGS.format(what='rest names a photo that is not in images'))
    ex = {i: [] for i in ids}
    for e in exclude or []:
        iid, _, reg = str(e).partition(':')
        if iid not in ex or reg not in EXCLUDABLE:
            ctx.refuse(TEXT_ARGS.format(
                what=f'exclude takes "<photo id>:<region>" with a region of {", ".join(EXCLUDABLE)}'))
        ex[iid].append(reg)
    return ids, set(rest), ex


def auto_read(det):
    """What one photo shows, from the picture alone (the served expression tests on the reader's read: the same
    formula as readout.py and shape_body.py): {'rest', 'mouth_out', 'signs' (words), 'flags'}."""
    pts = np.asarray(det['pts'], np.float64)
    fl = XS.flags(XS.values(det, SH.measures_mm(pts, 1.0)['eye_spacing']))
    signs = [w for k, w in SIGNS if fl[k]]
    return {'rest': not signs, 'mouth_out': bool(fl['smile'] or fl['lips_apart']), 'signs': signs, 'flags': fl}


def plan(ids, reads, rest_ids, ex):
    """Per photo id: (rest, exclude regions, call) from the tool's reads and the caller's claims. call: 'none' (no
    claim about this photo), 'agrees' or 'overruled' (a claim of rest, or of the mouth left out, that the read does
    not share; the read is used)."""
    out = {}
    for i in ids:
        a = reads[i]
        claim_rest, claim_mouth = i in rest_ids, 'mouth' in ex[i]
        regions = [r for r in ex[i] if r != 'mouth'] + (['mouth'] if a['mouth_out'] else [])
        if not claim_rest and not claim_mouth:
            call = 'none'
        else:
            bad = (claim_rest and not a['rest']) or (claim_mouth and not a['mouth_out'])
            call = 'overruled' if bad else 'agrees'
        out[i] = (a['rest'], tuple(regions), call)
    return out


def fit_value(model, calib, photos, ids):
    """The reply's value from prepared photos (photo_fit.fit_photos rows) and their image ids (the unit tests call it
    with a synthetic model)."""
    f = PF.fit_photos(model, photos, calib=calib)
    value = {'shape': {'weights': model.weights(f.z)}}
    if value['shape']['weights'] is None:
        raise rules.Defect('a missing input', 'the fit model has no weights map (fit_model_v2)')
    for name, t in model.controls(f.z).items():
        value[name[len('face.adjust_'):]] = {'fit_mm': _r(t)}
    ov = [PF.REGIONS.index(r) for r in OV_REGIONS if r in PF.REGIONS]
    for k, (v, iid) in enumerate(zip(f.views, ids)):
        res, uv, idx, vis = f.residuals(v)
        err = np.linalg.norm(uv - v.pts[idx], axis=1) / v.iod
        used = vis & np.isin(model.region[idx], [PF.REGIONS.index(r) for r in PF.REGIONS
                                                 if r not in v.exclude and r != 'oval'])
        ex = f.expression(v, top=1)
        uv = uv.copy()
        draw = np.where(vis & np.isin(model.region[idx], ov))[0]
        if f.use_contour and 'oval' not in v.exclude:
            # the outline (v2): its photo points against the fitted head's silhouette in their direction (the
            # point the fit compares them with), not the fixed mesh point; the other oval points are not drawn
            got = f.contour_rows(v)
            cr, c = got if got else ([], None)
            C = model.cand_mean + model.cand_B[:, :, :f.K] @ f.z + model.cand_E @ v.e - model.centre
            cuv, _ = v.project(C)
            pos = {int(i): k for k, i in enumerate(idx)}
            on = set()
            for j, u, _rg, i in cr:
                if int(i) in pos:
                    uv[pos[int(i)]] = c + u * float(((cuv[j] - c) * u).sum())
                    on.add(pos[int(i)])
            draw = np.array([k for k in draw if model.region[idx[k]] != PF.REGIONS.index('oval') or k in on], np.int64)
        draw = draw[::max(1, -(-len(draw) // OV_MAX))]
        value[PHOTO_ROWS[k]] = {'image': iid, 'yaw_deg': _r(v.yaw_pitch_roll()[0]),
                                'expression': 'rest' if v.rest or not ex else next(iter(ex)),
                                'reads': photos[k].get('reads') or ('rest' if photos[k].get('rest') else 'expression'),
                                'mouth': 'left out' if 'mouth' in (photos[k].get('exclude') or ()) else 'used',
                                'call': photos[k].get('call') or 'none',
                                'fit_pct': _r(100.0 * float(np.median(err[used])) if used.any() else 0.0),
                                'mouth_pct': _r(res.get('mouth', 0.0)),
                                'ov_photo': [[_r(x), _r(y)] for x, y in v.pts[idx][draw]],
                                'ov_fit': [[_r(x), _r(y)] for x, y in uv[draw]]}
    return value


@registry.body(NAME)
def face_fit(ctx, images, rest=None, exclude=None):
    images = images if isinstance(images, list) else [images]
    ids, rest_ids, ex = _parse(ctx, images, rest, exclude)
    photos, reads = [], {}
    for im in images:
        det = ctx.det(im)
        if det is None or not det.get('found') or det.get('pose') is None:
            ctx.refuse(TEXT_NO_FACE.format(iid=im.id))
        H, W = ctx.rgb(im).shape[:2]
        yaw0 = -float(det['pose'][0])                     # mp.pose_from_R's yaw has the other sign
        if abs(yaw0) > YAW_MAX:
            ctx.refuse(TEXT_TURNED.format(iid=im.id, yaw=abs(yaw0), lim=YAW_MAX))
        reads[im.id] = auto_read(det)
        photos.append({'pts': np.asarray(det['pts'], np.float64), 'W': W, 'H': H, 'yaw0': yaw0})
    for ph, iid in zip(photos, ids):
        r, regions, call = plan(ids, reads, rest_ids, ex)[iid]
        a = reads[iid]
        ph.update(rest=r, exclude=regions, call=call, reads='rest' if a['rest'] else 'expression: ' + ', '.join(a['signs']))
    model, calib = assets()
    return fit_value(model, calib, photos, ids)


def _r(x):
    y = round(float(x), 2)
    return 0.0 if y == 0 else y
