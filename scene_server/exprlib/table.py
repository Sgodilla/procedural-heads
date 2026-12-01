"""The expression table. chargen scene_server/exprlib; pure data and arithmetic, standard library only.

A face pose is four dials, each a list of raw rig controls (the names after 'CTRL_expressions_') scaled by the dial:
  expression   one NAMED expression at a strength 0..1 (EXPRESSIONS: its controls at strength 1)
  jaw          jaw opening 0..1 (on top of the expression)
  blink        both eyes closing 0..1
  gaze         where the eyes look, yaw and pitch in degrees (+yaw = the subject's left, +pitch = up)
Every row of the basis (basis.py) is ONE dial at ONE knot, evaluated on the rigs of the base heads with every other
control at zero; a dial between knots is linear between the two neighbours (0 is the neutral face). The four dials'
movements add up. Where two dials move the same skin (a jaw opening under a smile, a blink under a squint) the sum is
not the rig's own answer for both controls at once: the named expressions that need an open mouth carry their own jaw
opening for that reason.
"""
KNOTS = (0.25, 0.5, 0.75, 1.0)            # the strengths each named expression, the jaw and the blink are stored at
GAZE_KNOTS = (0.5, 1.0)                    # the control values each gaze direction is stored at
GAZE_DIRS = ('left', 'right', 'up', 'down')
VERSION = 'expr_table_v1'


def _lr(**kw):
    """{'mouthCornerPull': 0.9} -> both sides at that value."""
    out = {}
    for k, v in kw.items():
        out[k + 'L'] = out[k + 'R'] = float(v)
    return out


def _ud(name, v):
    """A lip control that has four corners (UL, UR, DL, DR)."""
    return {name + s: float(v) for s in ('UL', 'UR', 'DL', 'DR')}


EXPRESSIONS = {
    'smile': {**_lr(mouthCornerPull=0.9, eyeCheekRaise=0.45, noseNasolabialDeepen=0.3, eyeSquintInner=0.15)},
    'smile_teeth': {**_lr(mouthCornerPull=1.0, eyeCheekRaise=0.6, mouthUpperLipRaise=0.5, mouthLowerLipDepress=0.35,
                          noseNasolabialDeepen=0.5, eyeSquintInner=0.25), 'jawOpen': 0.12},
    'laugh': {**_lr(mouthCornerPull=1.0, eyeCheekRaise=0.9, mouthUpperLipRaise=0.6, mouthLowerLipDepress=0.5,
                    eyeSquintInner=0.5, eyeBlink=0.25, noseWrinkle=0.2, browRaiseOuter=0.2), 'jawOpen': 0.5},
    'surprise': {**_lr(browRaiseIn=1.0, browRaiseOuter=1.0, eyeWiden=1.0, eyeUpperLidUp=0.5),
                 **_ud('mouthFunnel', 0.2), 'jawOpen': 0.45},
    'fear': {**_lr(browRaiseIn=1.0, browLateral=0.6, eyeWiden=1.0, mouthStretch=0.8, mouthLowerLipDepress=0.4,
                   neckStretch=0.6), 'jawOpen': 0.25},
    'angry': {**_lr(browDown=1.0, browLateral=0.6, eyeSquintInner=0.4, eyeUpperLidUp=0.3, noseWrinkle=0.4,
                    mouthLipsPress=0.4, jawClench=0.5, jawChinRaiseD=0.3), **_ud('mouthPress', 0.6),
              **_ud('mouthLipsTighten', 0.5)},
    'sad': {**_lr(browRaiseIn=0.9, browLateral=0.5, mouthCornerDepress=0.8, jawChinRaiseD=0.5, eyeBlink=0.15)},
    'disgust': {**_lr(noseWrinkle=1.0, mouthUpperLipRaise=0.8, browDown=0.6, eyeSquintInner=0.5, eyeCheekRaise=0.4,
                      mouthCornerDepress=0.3, mouthLowerLipDepress=0.2)},
    'frown': {**_lr(browDown=0.8, browLateral=0.8, eyeSquintInner=0.2, mouthLipsPress=0.3)},
    'squint': {**_lr(eyeSquintInner=1.0, eyeCheekRaise=0.5, browDown=0.3)},
    'pucker': {**_ud('mouthLipsPurse', 1.0), **_ud('mouthFunnel', 0.3)},
    'smirk': {'mouthCornerPullL': 0.85, 'mouthDimpleL': 0.4, 'eyeCheekRaiseL': 0.3, 'mouthLeft': 0.15,
              'browRaiseOuterR': 0.3},
}
NAMES = tuple(EXPRESSIONS)                 # the order of the call's enum and of the basis rows
JAW = {'jawOpen': 1.0}
BLINK = _lr(eyeBlink=1.0)
GAZE = {'left': _lr(eyeLookLeft=1.0), 'right': _lr(eyeLookRight=1.0), 'up': _lr(eyeLookUp=1.0),
        'down': _lr(eyeLookDown=1.0)}
PREFIX = 'CTRL_expressions_'


def scaled(controls, k):
    return {PREFIX + n: float(v) * float(k) for n, v in controls.items()}


def rows():
    """The basis rows in order: [(row name, {raw control: value})]. Row names: '<expression>@<knot>', 'jaw@<knot>',
    'blink@<knot>', 'gaze_<dir>@<knot>'."""
    out = []
    for n in NAMES:
        out += [(f'{n}@{k}', scaled(EXPRESSIONS[n], k)) for k in KNOTS]
    out += [(f'jaw@{k}', scaled(JAW, k)) for k in KNOTS]
    out += [(f'blink@{k}', scaled(BLINK, k)) for k in KNOTS]
    for d in GAZE_DIRS:
        out += [(f'gaze_{d}@{k}', scaled(GAZE[d], k)) for k in GAZE_KNOTS]
    return out


def knot_mix(value, knots):
    """A dial value -> [(knot index or None for the neutral, weight)], linear between neighbours; 0 <= value <=
    knots[-1]."""
    v = float(value)
    if not 0.0 <= v <= knots[-1] + 1e-12:
        raise ValueError(f'dial value {value!r} outside 0..{knots[-1]}')
    if v <= 0.0:
        return []
    lo, lo_i = 0.0, None
    for i, k in enumerate(knots):
        if v <= k + 1e-12:
            t = (v - lo) / (k - lo)
            out = [(i, t)]
            if lo_i is not None and t < 1.0:
                out.append((lo_i, 1.0 - t))
            return out
        lo, lo_i = k, i
    return [(len(knots) - 1, 1.0)]
