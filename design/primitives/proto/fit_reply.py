"""face.fit_measured's reply, as the real server builds it (scene_server/backend.py FaceAuthority.fit_report, WP1 change
1b, 6ac5aae; WP1 rulings notes 2, 3 and 5), for Sim2 (make_example.py) to answer with the same shape, rounding and text
(post-E7 queue item e; SPEC D2: one reply shape on both backends). The shape and definitions are shared, the numbers
are not: Sim2 computes them on its own synthetic world, where they track the fit's true gain, which the real server's
do not (make_example.py's block comment). So Sim2 fit replies serve dry runs and R1 pre-checks only, never training
data (R2_RULINGS C7 and C8), and a pre-check reads them for mechanics only, never for a metric or a decision.

The reply says what THIS call did to the face:
  ok              True
  moved_mm_p95    the 95th percentile of how far the face moved (mm), from the face before this call to the fitted
                  face (the real server: over the 24,049 head vertices of the two rests; Sim2: over its modelled
                  feature values)
  quality         {feature: {before, after}} for each feature the call gives a target, in OBSERVED order:
                  (face - target) / se on the face before this call (its fit, mixes and deltas) and on the face after
                  it; a missing or zero se is 1.0 mm
  cleared_deltas  the number of face deltas the fit cleared (the face delta calls of the document before the call)
  text            the same numbers on one line (an XML tool call prints the text, not the dict)
  iris            'held_at_start', only when the call gives none of the 6 iris arguments (fit_reply_v2, P13 item 5,
                  16 Nov): the fit kept the 3 iris features at the start face's values (the real server anchors them
                  there, backend.IRIS_HOLD_SE_MM; Sim2's per-feature fit never moves an untargeted feature); absent
                  when all 6 are given, so such a reply is fit_reply_v1's byte for byte
moved_mm_p95 and the quality values are rounded to 2 decimals and are never -0.0 (the text prints them with 2
decimals, the quality values with a sign). prior_d2 and guard_scale are not returned (WP1 rulings note 3): neither
server scales a fit back, and on the 240 fits of the WP1 change 1b review prior_d2 did not predict whether a fit
helped (|r| <= 0.13).
Pure Python (math only): no numpy, no file and nothing at import, so Sim2 keeps importing without the model folder or
D:. backend.py keeps its own copy (any edit there forces new sidecars); proto/tests/test_sim2_parity.py's CrossBackend
test pins the two: the same inputs give byte-identical replies, and percentile() equals np.percentile bit for bit."""
import math

VERSION = 'fit_reply_v2'          # v1: the reply of 6ac5aae (unchanged by 01e223a); v2: + 'iris' when it was held
KEYS = ('ok', 'moved_mm_p95', 'quality', 'cleared_deltas', 'text')         # every reply; then 'iris' when held
IRIS_KEY, IRIS_HELD = 'iris', 'held_at_start'
OBSERVED = ('jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width', 'eye_height',
            'upper_lip_height', 'lower_lip_height', 'brow_height', 'iris_spacing', 'iris_drop_nasion',
            'iris_rise_menton')   # serverlib/fit_measured.py OBSERVED (NAMED + IRIS) and Sim2's SIM2_OBS; tested


IRIS = OBSERVED[10:]


def iris_held(kw):
    """True when the fit's arguments give none of the 6 iris arguments (absent or None): the fit holds the iris."""
    return all(kw.get(f + s) is None for f in IRIS for s in ('_mm', '_se_mm'))


def round2(x):
    """A reply number: rounded to 2 decimals, -0.0 as 0.0 (backend.round2)."""
    return round(float(x), 2) + 0.0


def fit_targets(kw):
    """({feature: target mm}, {feature: se mm}) of face.fit_measured's canonical arguments, in OBSERVED order: the
    features with a target only; a missing or zero se is 1.0 mm (backend.fit_targets)."""
    tg = {f: float(kw[f + '_mm']) for f in OBSERVED if kw.get(f + '_mm') is not None}
    se = {f: float(kw.get(f + '_se_mm') or 1.0) for f in tg}
    return tg, se


def percentile(values, p):
    """np.percentile(values, p) with numpy's default method ('linear'), in plain Python and bit for bit: the virtual
    index (n - 1) * (p / 100) between the two neighbouring sorted values, then numpy's _lerp, which interpolates down
    from the upper value when the fraction is 0.5 or more."""
    xs = sorted(float(v) for v in values)
    if not xs:
        raise ValueError('percentile of no values')
    i = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(i)
    if lo >= len(xs) - 1:
        return xs[-1]
    t = i - lo
    a, b = xs[lo], xs[lo + 1]
    d = b - a
    return b - d * (1.0 - t) if t >= 0.5 else a + d * t


def text_of(p95, quality, cleared):
    """The reply's one line: exactly the string FaceAuthority.fit_report builds."""
    return (f'face.fit_measured: the head moved {p95:.2f} mm (p95) from the face before this call; cleared {cleared} '
            f'face deltas; residual (face - target) / se, before -> after: '
            + ', '.join(f'{f} {q["before"]:+.2f} -> {q["after"]:+.2f}' for f, q in quality.items()))


def reply(moved_p95_mm, before, after, kw, cleared):
    """The reply dict, keys in KEYS order. moved_p95_mm: the unrounded p95 (mm); before, after: {feature: value mm} of
    the face before this call and after it, as the fit observes it (at least every targeted feature); kw: the fit's
    canonical arguments (the document's face_fit after the call); cleared: the face deltas the fit cleared."""
    tg, se = fit_targets(kw)
    p95 = round2(moved_p95_mm)
    quality = {f: {'before': round2((before[f] - tg[f]) / se[f]), 'after': round2((after[f] - tg[f]) / se[f])}
               for f in tg}
    n = int(cleared)
    out = {'ok': True, 'moved_mm_p95': p95, 'quality': quality, 'cleared_deltas': n, 'text': text_of(p95, quality, n)}
    if iris_held(kw):
        out[IRIS_KEY] = IRIS_HELD
    return out
