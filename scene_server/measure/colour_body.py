"""measure.skin_colour and measure.compare_colour (P13 D2, service side, venv_tools).

Both read WP3's frozen colour.skin_colour (MediaPipe's 478 points, the selfie segmenter's face-skin class, ONE Lab
conversion: lab.py) on the display pixels, linearised (api.json: not de-lit). A region's colour is the median of its
pixels' CIELAB (frozen lab.stats, at least MIN_PX pixels).

  skin_colour(image, region)          {L, a, b, ita_deg, n_px}; regions cheeks, forehead, nose, chin, jaw (frozen
                                      colour.MERGED: cheek is both cheeks, jaw both sides). ita_deg is None when
                                      b <= 0.5 (frozen lab.ita's rule).
  compare_colour(ref, render, region) {de2000, dL, da, db}: render minus reference (Sim2's sign), de2000 by frozen
                                      lab.de2000; regions cheeks, lips, eyelid, under_eye, jaw and sclera. The S57 rule
                                      (records equal on light and ev) is the authority's and the service's pre-check
                                      (ruling Q4 of 09:09). ratio_dL / ratio_da / ratio_db are deferred: absent from
                                      the value (ruling Q4 of 17:3x; registry.R3A_REFUSED).
Sclera (ruling Q3 of 17:3x, new code): both eyes pooled; each eye = the frozen eye contour (colour.EYE_R / EYE_L, the
lid margins) filled and eroded 3x3 (off the lid line), minus the iris disc (centre 468 / 473, radius = the mean
distance of 469-472 / 474-477 from it, plus IRIS_MARGIN_PX); no segmenter restriction. Fewer than MIN_PX pixels: not
measured (a fixed text, never a number).
Refused with fixed texts: a region not measured in R3a (skin_colour neck; compare_colour hair, brows, clothes:
registry.R3A_REFUSED, counted by the refusal text), an image with no reliable face, and a region with too few pixels.
R3b: compare_colour reads the region hair (the segmenter's hair class, eroded 3x3; the median Lab of its
pixels as for a skin region): a build's hair colour against the reference photo's, in the reference's view.
"""
import numpy as np

from . import colour as CO
from . import lab as LAB
from . import registry, rules

SKIN = 'measure.skin_colour'
COMPARE = 'measure.compare_colour'
SKIN_REGIONS = {'cheeks': 'cheek', 'forehead': 'forehead', 'nose': 'nose', 'chin': 'chin', 'jaw': 'jaw'}
HAIR = '<hair>'      # R3b: the segmenter's hair class, eroded 3x3 (off the outline); needs a face too
COMPARE_REGIONS = {'cheeks': 'cheek', 'lips': 'lips', 'eyelid': 'lid', 'under_eye': 'under_eye', 'jaw': 'jaw',
                   'sclera': None, 'hair': HAIR}
HAIR_CLASS = 1       # mp.segment's category mask: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes
MIN_PX = 200
IRIS = ((468, (469, 470, 471, 472)), (473, (474, 475, 476, 477)))
IRIS_MARGIN_PX = 1.0

TEXT_NOT_R3A = registry.R3A_REFUSED_TEXT
TEXT_NO_FACE = '{name}: no face was found reliably in {iid}; the colour is read on the face, so render it in view'
TEXT_FEW = ('{name}: too few {region} pixels in {iid} to read (hidden, covered or out of frame); the region is not '
            'measured in this image')
TEXT_SCLERA = ('{name}: too few sclera pixels in {iid} (both eyes, iris and lid margins left out); the sclera is not '
               'measured in this image')


def _r2(x):
    y = round(float(x), 2)
    return 0.0 if y == 0 else y


def _part(ctx, name, region, table):
    short = name.split('.', 1)[1]
    if region in registry.R3A_REFUSED.get(name, {}).get('region', ()):
        ctx.refuse(TEXT_NOT_R3A.format(name=short, what=f'region {region}'))
    if region not in table:
        raise rules.Defect('a missing input', f'region {str(region)[:20]!r}')
    return table[region]


def sclera_mask(pts, shape):
    """(H, W) bool: both eyes' contours filled, eroded 3x3, minus each iris disc."""
    import cv2
    H, W = shape
    P = np.asarray(pts, np.float64)
    m = np.zeros((H, W), np.uint8)
    for ring in (CO.EYE_R, CO.EYE_L):
        cv2.fillPoly(m, [np.round(P[ring] * 8).astype(np.int32)], 1, shift=3)
    m = cv2.erode(m, np.ones((3, 3), np.uint8))
    for c, ring in IRIS:
        r = float(np.mean(np.linalg.norm(P[list(ring)] - P[c], axis=1))) + IRIS_MARGIN_PX
        cv2.circle(m, (int(round(P[c][0] * 8)), int(round(P[c][1] * 8))), int(round(r * 8)), 0, -1, shift=3)
    return m > 0


def _stats(ctx, name, img, region, part):
    """The region's frozen lab.stats on this image, or the fixed refusal."""
    short = name.split('.', 1)[1]
    det = ctx.det(img)
    if det is None or not det.get('found'):
        ctx.refuse(TEXT_NO_FACE.format(name=short, iid=img.id))
    rgb = ctx.rgb(img)
    if part is None:
        s = LAB.stats(LAB.u8_to_lin(rgb)[sclera_mask(det['pts'], rgb.shape[:2])], min_px=MIN_PX)
        if s is None:
            ctx.refuse(TEXT_SCLERA.format(name=short, iid=img.id))
        return s
    if part == HAIR:
        import cv2
        m = cv2.erode((np.asarray(ctx.seg(img)) == HAIR_CLASS).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        s = LAB.stats(LAB.u8_to_lin(rgb)[m], min_px=MIN_PX)
        if s is None:
            ctx.refuse(TEXT_FEW.format(name=short, region=region, iid=img.id))
        return s
    s = CO.skin_colour(rgb_u8=rgb, pts=det['pts'], cm=ctx.seg(img), min_px=MIN_PX)['regions'][part]
    if s is None:
        ctx.refuse(TEXT_FEW.format(name=short, region=region, iid=img.id))
    return s


@registry.body(SKIN)
def skin_colour(ctx, image, region):
    s = _stats(ctx, SKIN, image, region, _part(ctx, SKIN, region, SKIN_REGIONS))
    return {'L': _r2(s['L']), 'a': _r2(s['a']), 'b': _r2(s['b']),
            'ita_deg': None if s['ita'] is None else _r2(s['ita']), 'n_px': int(s['n_px'])}


@registry.body(COMPARE)
def compare_colour(ctx, ref, render, region):
    part = _part(ctx, COMPARE, region, COMPARE_REGIONS)
    a, b = _stats(ctx, COMPARE, ref, region, part), _stats(ctx, COMPARE, render, region, part)
    l1, l2 = (a['L'], a['a'], a['b']), (b['L'], b['a'], b['b'])
    return {'de2000': _r2(LAB.de2000(l1, l2)), 'dL': _r2(l2[0] - l1[0]), 'da': _r2(l2[1] - l1[1]),
            'db': _r2(l2[2] - l1[2])}
