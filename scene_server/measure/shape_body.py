"""measure.compare_shape's body (P13 D1, service side, venv_tools).

The pair form only (S14; SPEC v3.4 Y-4): for each (reference, render) pair, WP3's frozen shape.py measures the 13
observed features of both images in mm (measures_mm on the TTA9 points, mm_per_px from each image's shot record) and
estimates the target, y = f_current + (m_ref - m_render) / slope, se = hypot(k_pair x single_image_sd, shot_sd) with
k_pair = 1.45 (shape.estimate, unchanged). Several pairs: y is their mean; se is not reduced (Sim2's rule, so the
gates read one noise per feature). f_current is the authority's value of the renders' face (providers.f_current: the
renders' document through backend.face, never the target); it is printed as current_mm (ruling Q1 of 09:11).

Rows (R3a): the 10 named features, no iris row (ruling Q5 of 09:11); each {target_mm, se_mm, current_mm, form='pair'},
then 'fit_args': face.fit_measured's 20 named-feature keyword arguments in api.json's order (Q5 of 17:3x), only when
the trusted fit_ok is True (providers.fit_ok: the fit would be served on the renders' face).
Refused with fixed texts (agent-facing, no numbers): a pair image with no reliable face (the plain pass finds none, or
fewer than 7 of the 9 TTA passes do), an image that is not a front view (|yaw| > 25 deg by the MediaPipe matrix on
either image: the frozen calibration is front-only), and an image whose record carries no mm scale.

A reference that shows an expression (Round A, only where expressions are built: the trusted pose_signal):
the picture's own signal (expr_signal: lips apart, stretched lips, lowered lids) names the measures that photo
cannot give; a feature no pair gives has no row, a 'pose' row carries the flags seen (True shows), and fit_args is
printed only when all ten rows are. The shot record of a reference is never asked (a real photo has none).
"""
import math

from . import expr_signal as XS
from . import registry, rules
from . import shape as S

FEATURES = registry.SHAPE_FEATURES
if tuple(S.NAMED) != FEATURES:                       # fail closed at the service's start (the MEASURE_MODULES import)
    raise ImportError('registry.SHAPE_FEATURES is not frozen shape.NAMED')
FIT_ARGS = registry.SHAPE_FIT_ARGS
FORM = 'pair'

TEXT_NO_FACE = ('compare_shape: no face was found reliably in {iid}; compare_shape reads renders and references that '
                'show the whole face')
TEXT_NOT_FRONT = ('compare_shape: {iid} is not a front view (the shape calibration reads front views only); compare '
                  'a front reference with its match render')
TEXT_NO_SCALE = 'compare_shape: {iid} carries no camera scale; compare_shape reads references and renders that do'


def _r2(x):
    """Round to 2 decimals; -0.0 prints as 0.0."""
    y = round(float(x), 2)
    return 0.0 if y == 0 else y


def _scale(ctx, img):
    """mm per pixel of this image: its shot record's projection.mm_per_px_face_ctr at the record's res, scaled to the
    decoded image (frozen shape.mm_per_px). A missing or non-numeric scale refuses (a photo reference has none)."""
    shot = img.shot if isinstance(img.shot, dict) else {}
    proj = shot.get('projection')
    v = proj.get('mm_per_px_face_ctr') if isinstance(proj, dict) else None
    res = shot.get('res')
    if not (rules.is_num(v) and v > 0 and isinstance(res, list) and len(res) == 2 and
            all(rules.is_num(r) and r > 0 for r in res)):
        ctx.refuse(TEXT_NO_SCALE.format(iid=img.id))
    return S.mm_per_px({'mm_per_px_face_ctr': float(v), 'res': [float(r) for r in res]}, ctx.rgb(img).shape)


def _measures(ctx, img, want_det=False):
    det = ctx.det(img)
    if det is None or not det.get('found'):
        ctx.refuse(TEXT_NO_FACE.format(iid=img.id))
    ok, _ = S.front_ok(det.get('pose'))
    if not ok:
        ctx.refuse(TEXT_NOT_FRONT.format(iid=img.id))
    m = S.measures_mm(det['pts'], _scale(ctx, img))
    return (m, det) if want_det else m


def _f_current(x):
    if not (isinstance(x, dict) and set(x) == set(S.OBSERVED) and all(rules.is_num(v) for v in x.values())):
        raise rules.Defect('a missing input', 'f_current: not the 13 observed features as finite numbers')
    return {f: float(v) for f, v in x.items()}


@registry.body('measure.compare_shape')
def compare_shape(ctx, refs, renders):
    if not (isinstance(refs, list) and isinstance(renders, list) and 1 <= len(refs) == len(renders) <= 5):
        raise rules.Defect('a missing input', 'refs and renders: 1-5 images each, one render per reference')
    cur = _f_current(ctx.trusted.get('f_current'))
    fit_ok = ctx.trusted.get('fit_ok')
    if not isinstance(fit_ok, bool):
        raise rules.Defect('a missing input', 'fit_ok: not a bool')
    pose_signal = ctx.trusted.get('pose_signal')
    if not isinstance(pose_signal, bool):
        raise rules.Defect('a missing input', 'pose_signal: not a bool')
    ys, se, seen = {f: [] for f in FEATURES}, None, dict(XS.NONE)
    for ref, ren in zip(refs, renders):
        (m_ref, det), m_ren = _measures(ctx, ref, want_det=True), _measures(ctx, ren)
        skip = ()
        if pose_signal:                      # the photo's own signal; scale-free (a share of the eye spacing in px)
            fl = XS.flags(XS.values(det, S.measures_mm(det['pts'], 1.0)['eye_spacing']))
            skip = XS.skipped(fl)
            seen = {k: seen[k] or fl[k] for k in XS.FLAGS}
        y, se = S.estimate(m_ref, form='pair', f_current=cur, m_render=m_ren)
        for f in FEATURES:
            if f not in skip:
                ys[f].append(y[f])
    out = {}
    for f in FEATURES:
        if not ys[f]:
            continue
        t = math.fsum(ys[f]) / len(ys[f])
        out[f] = {'target_mm': _r2(t), 'se_mm': _r2(se[f]), 'current_mm': _r2(cur[f]), 'form': FORM}
    if any(seen.values()):
        out['pose'] = {k: bool(seen[k]) for k in XS.FLAGS}
    if not all(f in out for f in FEATURES):          # a posed reference: no fit of the ten from fewer rows
        return out
    if fit_ok:
        fa = {f'{f}_mm': out[f]['target_mm'] for f in FEATURES}
        fa.update({f'{f}_se_mm': out[f]['se_mm'] for f in FEATURES})
        out['fit_args'] = {k: fa[k] for k in FIT_ARGS}
    return out
