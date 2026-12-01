"""Expression, gaze and blink sampler v0 for the ICT head's 53 ARKit-named shape keys (G3 plumbing; plan section 1.5).

A placeholder with the plan's start values: G16 replaces it with the GNM control layer and re-weights the mix to
MediaPipe statistics. Pure numpy; runs inside Blender and in the tests.

  style = person_style(person_seed)                 # per person: control gains LogNormal(0, 0.15), L/R bias N(0, 0.08)
  e = sample(image_seed, style)                     # per image: class, FACS band, weights, blink, gaze request
  lid = gaze_lid_weights(yaw_l, pitch_l, yaw_r, pitch_r)   # eyeLook* lid shapes that go with an eyeball rotation

ICT's eyeLook* keys move only the lids (the eyeballs are rigid meshes), so gaze is an eyeball rotation (photostyle
rotates ICT_Eye_L/R about their centres) plus these lid weights. Degrees per unit weight are not given by ICT:
GAZE_DEG_H and GAZE_DEG_V are assumptions until G16 calibrates them.
"""
import numpy as np

VERSION = 'expr_v0'
KEYS = ('browDown_L', 'browDown_R', 'browInnerUp_L', 'browInnerUp_R', 'browOuterUp_L', 'browOuterUp_R', 'cheekPuff_L',
        'cheekPuff_R', 'cheekSquint_L', 'cheekSquint_R', 'eyeBlink_L', 'eyeBlink_R', 'eyeLookDown_L', 'eyeLookDown_R',
        'eyeLookIn_L', 'eyeLookIn_R', 'eyeLookOut_L', 'eyeLookOut_R', 'eyeLookUp_L', 'eyeLookUp_R', 'eyeSquint_L',
        'eyeSquint_R', 'eyeWide_L', 'eyeWide_R', 'jawForward', 'jawLeft', 'jawOpen', 'jawRight', 'mouthClose',
        'mouthDimple_L', 'mouthDimple_R', 'mouthFrown_L', 'mouthFrown_R', 'mouthFunnel', 'mouthLeft', 'mouthLowerDown_L',
        'mouthLowerDown_R', 'mouthPress_L', 'mouthPress_R', 'mouthPucker', 'mouthRight', 'mouthRollLower',
        'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper', 'mouthSmile_L', 'mouthSmile_R', 'mouthStretch_L',
        'mouthStretch_R', 'mouthUpperUp_L', 'mouthUpperUp_R', 'noseSneer_L', 'noseSneer_R')
GAZE_KEYS = tuple(k for k in KEYS if k.startswith('eyeLook'))
FACE_KEYS = tuple(k for k in KEYS if not k.startswith('eyeLook'))
GAZE_DEG_H, GAZE_DEG_V = 30.0, 25.0          # assumed eyeball rotation at lid weight 1 (horizontal, vertical)

CLASSES = (('neutral', 0.30), ('closed_smile', 0.20), ('open_smile', 0.12), ('laugh', 0.05), ('talk', 0.10),
           ('surprise', 0.04), ('frown', 0.04), ('sad', 0.03), ('disgust', 0.02), ('fear', 0.01), ('one_sided', 0.03),
           ('pucker', 0.02), ('blink_wink', 0.02), ('squint_sun', 0.02))
BANDS = (('A', 0.15, 0.10, 0.25), ('B', 0.30, 0.25, 0.45), ('C', 0.30, 0.45, 0.65), ('D', 0.17, 0.65, 0.85),
         ('E', 0.08, 0.85, 1.00))


def _both(name, w):
    return {f'{name}_L': w, f'{name}_R': w}


# class -> (weights scaled by the intensity, absolute ranges drawn uniformly)
RECIPES = {
    'closed_smile': ({**_both('mouthSmile', 1.0), **_both('cheekSquint', 0.6), **_both('eyeSquint', 0.3)}, {}),
    'open_smile': ({**_both('mouthSmile', 1.0), **_both('cheekSquint', 0.6), **_both('eyeSquint', 0.3),
                    **_both('mouthUpperUp', 0.4), **_both('mouthLowerDown', 0.4)}, {'jawOpen': (0.05, 0.3)}),
    'laugh': ({**_both('mouthSmile', 1.0), **_both('cheekSquint', 0.8), **_both('eyeSquint', 0.6),
               **_both('mouthUpperUp', 0.3), **_both('mouthLowerDown', 0.5)}, {'jawOpen': (0.3, 0.6)}),
    'talk': ({**_both('browInnerUp', 0.25), **_both('mouthLowerDown', 0.2)}, {'jawOpen': (0.03, 0.15)}),
    'surprise': ({**_both('browInnerUp', 1.0), **_both('browOuterUp', 0.8), **_both('eyeWide', 0.8), 'jawOpen': 0.4}, {}),
    'frown': ({**_both('browDown', 1.0), **_both('noseSneer', 0.5), **_both('mouthPress', 0.6)}, {}),
    'sad': ({**_both('browInnerUp', 0.9), **_both('mouthFrown', 0.8)}, {}),
    'disgust': ({**_both('noseSneer', 1.0), **_both('mouthUpperUp', 0.7)}, {}),
    'fear': ({**_both('browInnerUp', 1.0), **_both('browOuterUp', 0.6), **_both('eyeWide', 0.9),
              **_both('mouthStretch', 0.7)}, {}),
    'one_sided': ({**_both('mouthSmile', 1.0), **_both('cheekSquint', 0.4)}, {}),
    'pucker': ({}, {'mouthPucker': (0.4, 1.0)}),
    'blink_wink': ({**_both('eyeBlink', 1.0)}, {}),
    'squint_sun': ({**_both('browDown', 0.3), **_both('cheekSquint', 0.3)}, {'eyeSquint_L': (0.3, 0.8)}),
}


def person_style(person_seed):
    r = np.random.default_rng([int(person_seed), 21])
    g = r.lognormal(0.0, 0.15, len(FACE_KEYS))
    return {'gains': {k: round(float(v), 4) for k, v in zip(FACE_KEYS, g)}, 'lr_bias': round(float(r.normal(0, 0.08)), 4)}


def _pick(r, table):
    p = np.array([x[1] for x in table], np.float64)
    return int(r.choice(len(table), p=p / p.sum()))


def sample(image_seed, style=None):
    r = np.random.default_rng([int(image_seed), 17])
    cls = CLASSES[_pick(r, CLASSES)][0]
    bi = _pick(r, BANDS)
    band, _, lo, hi = BANDS[bi]
    inten = float(r.uniform(lo, hi))
    w = {}
    if cls == 'neutral':
        for k in r.choice(FACE_KEYS, size=int(r.integers(0, 4)), replace=False):
            w[str(k)] = float(r.uniform(0.0, 0.1))
    else:
        scaled, absolute = RECIPES[cls]
        if cls == 'laugh':
            inten = max(inten, 0.65)                          # a laugh is a strong smile
        for k, v in scaled.items():
            w[k] = v * inten
        for k, (a, b) in absolute.items():
            w[k] = float(r.uniform(a, b))
        if cls == 'squint_sun':
            w['eyeSquint_R'] = w['eyeSquint_L']
        if cls == 'talk':
            w['mouthFunnel' if r.random() < 0.5 else 'mouthPucker'] = 0.3 * inten
    one_sided = cls == 'one_sided' or (cls not in ('neutral', 'blink_wink') and r.random() < 0.15)
    side = 'L' if r.random() < 0.5 else 'R'
    lr = float(r.normal(0, 0.1))
    if cls == 'blink_wink' and r.random() < 0.5:
        w[f'eyeBlink_{"R" if side == "L" else "L"}'] = 0.0      # a wink
    elif one_sided:
        other = 'R' if side == 'L' else 'L'
        for k in list(w):
            if k.endswith('_' + other):
                w[k] *= 0.2
    else:
        for k in list(w):
            if k.endswith('_L'):
                w[k] *= 1 + lr
            elif k.endswith('_R'):
                w[k] *= 1 - lr
    if style:
        b = float(style.get('lr_bias', 0.0))
        for k in list(w):
            w[k] *= float(style['gains'].get(k, 1.0)) * ((1 + b) if k.endswith('_L') else (1 - b) if k.endswith('_R') else 1)
    # blinks on top of the class: full 4%, partial 7% (plan: 3-5% and 5-10%)
    u = r.random()
    blink_kind = 'none'
    if cls == 'blink_wink':
        blink_kind = 'class'
    elif u < 0.04:
        blink_kind = 'full'
        w['eyeBlink_L'] = w['eyeBlink_R'] = 1.0
    elif u < 0.11:
        blink_kind = 'partial'
        w['eyeBlink_L'] = w['eyeBlink_R'] = float(r.uniform(0.3, 0.7))
    # gaze: 60% at the camera, 25% within +-10 deg of it, 15% further away (+-30 deg horizontal, +-25 vertical)
    g = r.random()
    if g < 0.60:
        gaze = {'mode': 'camera', 'yaw_deg': 0.0, 'pitch_deg': 0.0}
    elif g < 0.85:
        rad, ang = 10.0 * np.sqrt(r.random()), r.uniform(0, 2 * np.pi)
        gaze = {'mode': 'near', 'yaw_deg': round(float(rad * np.cos(ang)), 2), 'pitch_deg': round(float(rad * np.sin(ang)), 2)}
    else:
        gaze = {'mode': 'away', 'yaw_deg': round(float(r.uniform(-30, 30)), 2), 'pitch_deg': round(float(r.uniform(-25, 25)), 2)}
    w = _exclusions({k: float(np.clip(v, 0.0, 1.0)) for k, v in w.items()})
    return {'version': VERSION, 'class': cls, 'band': band, 'intensity': round(inten, 4), 'one_sided': bool(one_sided),
            'side': side if one_sided else None, 'lr_gain': round(lr, 4), 'blink': blink_kind,
            'weights': {k: round(v, 4) for k, v in sorted(w.items()) if round(v, 4) > 0}, 'gaze': gaze}


def _exclusions(w):
    """mouthClose <= jawOpen; pucker excludes stretch; a blink excludes eyes-wide; the weights sum to at most 4."""
    if w.get('mouthClose', 0) > w.get('jawOpen', 0):
        w['mouthClose'] = w.get('jawOpen', 0)
    if w.get('mouthPucker', 0) > 0:
        w.pop('mouthStretch_L', None)
        w.pop('mouthStretch_R', None)
    for s in ('L', 'R'):
        if w.get(f'eyeBlink_{s}', 0) > 0.3:
            w.pop(f'eyeWide_{s}', None)
    tot = sum(w.values())
    if tot > 4.0:
        w = {k: v * 4.0 / tot for k, v in w.items()}
    return w


def gaze_lid_weights(yaw_l, pitch_l, yaw_r, pitch_r):
    """Lid shapes for eyeball rotations in degrees (yaw > 0 toward the character's left, +X; pitch > 0 up).
    ICT's _L is the character's left eye (+X): looking toward +X is 'out' for it and 'in' for the right eye."""
    w = {}
    for side, yaw, pitch in (('L', yaw_l, pitch_l), ('R', yaw_r, pitch_r)):
        h = float(np.clip(abs(yaw) / GAZE_DEG_H, 0, 1))
        v = float(np.clip(abs(pitch) / GAZE_DEG_V, 0, 1))
        toward_plus_x = yaw > 0
        hk = ('eyeLookOut_' if toward_plus_x == (side == 'L') else 'eyeLookIn_') + side
        if h > 0:
            w[hk] = round(h, 4)
        if v > 0:
            w[('eyeLookUp_' if pitch > 0 else 'eyeLookDown_') + side] = round(v, 4)
    return w
