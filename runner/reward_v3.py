"""RL step 0: reward v3, a code-only reward for one whole build episode, paid once at hand-in and never
shown to the model. A new module beside runner/reward.py (P25's reward_v2 inputs, mode 'r3a'): nothing pinned is
changed and nothing here is imported by the episode process.

    R = clip(sum_k W[k] * S_k - P_tokens - P_errors - P_expr, -1, R_MAX)      a VALID episode
    R = R_FAIL = -1.2                                            never handed in, a failed or differing rebuild, a
                                                                 guard refusal, or more than TOKENS_CAP tokens

Every term S_k is signed and anchored: the START head scores 0 by construction, the TRUTH scores 1 (for shape: the
level of the visible-face fit of the 23 controls, which is about as near as the face controls get). No AI output is
read anywhere: the terms are formulas on the true mesh, the true record of the person and shot, and the episode's own
call log.

  shape   0.5 * ((g3_start - g3_final) / S3_MM + (g2_start - g2_final) / S2_MM), soft-capped (below). g3: mean
          distance, mm, between the face points of two heads after a rigid fit (no scale); g2: the same in the front
          view after a fit with scale. The face points are the project's ONE visible-face region ('seen', ruled
          25 Nov: tools/rl0/rl0_lib.seen_rule runs the repo's one definition, mesh_feats_seen.py's region_rule). S3_MM and S2_MM are
          ONE fixed scale for every person: the median gain, over the TRAIN block's people, of the 23 controls fitted
          on that region. No per-person ratio (reward_v2's lesson). The scale is a median, so half of all fits
          gain more than 1: nothing is clipped at 1. Up to 1 the term is the value itself; above 1 it keeps rising,
          ever more slowly, towards SHAPE_MAX = 1.5 (soft_cap: 1 + 0.5 * tanh((x - 1) / 0.5)), so a nearer head
          always earns more and R can pass 1 (its top is R_MAX). Below, it is clipped at -1. When the
          p95 of the 3-D distances is worse than the start head's, the term is capped at 0: an edit that helps the
          mean and wrecks a part of the face earns nothing. p95 and the per-region gaps are logged.
  skin, hair, eyes, light, camera (version A, no rendering)
          S = clip((d_start - d_final) / max(d_start, FLOOR[k]), -1, 1), d = a distance in [0, 1] between a state
          and the true record (skin_distance, hair_distance, eyes_distance, light_distance, camera_distance). Where
          the start is at least FLOOR away from the truth, the truth scores exactly 1; where the start was already
          nearly right the most a build can earn shrinks with it (and a change for the worse still costs).
  P_tokens  P_TOKENS_AT_CAP * (tokens - TOKENS_FREE) / (TOKENS_CAP - TOKENS_FREE) above TOKENS_FREE; over TOKENS_CAP
            the episode is invalid.
  P_errors  P_ERROR_EACH per error cell beyond ERRORS_FREE, at most P_ERRORS_MAX.
  P_expr    P_EXPR when the expression the head is handed in with is not the MAIN photo's (ruled 25 Nov: at rest when
            photo 1 is at rest): expr_differs. The do-nothing hand-in pays it too when photo 1 shows an expression,
            so its R is -P_EXPR there (its six terms are still exactly 0).

The state of a build is read from its call log (the S73 log a record carries as 'server_calls': every accepted call,
turn -1 = the trusted start): state_of_log. doc.undo is followed as the server does it; a doc.restore cannot be
followed from the log, so such an episode is not scored (None), never guessed.

Version B (designed, not built here; it needs Blender): see VERSION_B.
Pure: the standard library and numpy.
"""
import copy
import math

import numpy as np

VERSION = 'reward_v3_a2'
R_FAIL = -1.2
W = {'shape': 0.35, 'skin': 0.20, 'hair': 0.15, 'eyes': 0.05, 'light': 0.15, 'camera': 0.10}   # first guesses
# Per point set (tools/rl0/rl0_lib.FaceModel.point_sets), (3-D mm, front-view mm).
# 'seen' (PAID): the visible face, 12,851 head-skin points. Scale: the median gain of the visible-face
#        fit of the 23 controls over the TRAIN block's 3,422 people (tools/rl0/shape_scale.py on the build agent's
#        fits, exact meshes, 25 Nov): SEEN_SCALE_NOTE.
# 'fit'  (logged only): the old points of the hidden 3-D fit (mouth, chin, cheeks, teeth; no eye, brow or forehead
#        point) and that fit's median gain.
S3_MM, S2_MM = 0.956, 0.572
SEEN_SCALE_NOTE = ('train block, 3,422 people: 3-D 1.93 -> 0.95 mm (median gain 0.956), front view 1.32 -> 0.74 mm '
                   '(median gain 0.572); the fit is above 1 for 50 % of them and above 1.5 for 10.6 %')
SHAPE_SCALES = {'seen': (S3_MM, S2_MM), 'fit': (0.45, 0.24)}
SHAPE_MAX = 1.5                      # the shape term's soft top: the fit's level is 1, a nearer build earns more
FLOOR = {'skin': 0.10, 'hair': 0.10, 'eyes': 0.05, 'light': 0.10, 'camera': 0.10}     # near the 10th percentile of the
#                                    start's distance over the 96 rehearsal people (eyes: 0.044; skin 0.23; camera 0.21)
TOKENS_FREE, TOKENS_CAP, P_TOKENS_AT_CAP = 14_000, 16_000, 0.2   # the cap is the trainer's limit
P_EXPR, EXPR_TOL = 0.05, 0.25        # the hand-in's expression is not the main photo's; a number's tolerance
ERRORS_FREE, P_ERROR_EACH, P_ERRORS_MAX = 2, 0.05, 0.2
CM_TO_MM = 10.0
P95 = 95
RECORD_TERMS = ('skin', 'hair', 'eyes', 'light', 'camera')
PUBLIC_KEYS = ('version', 'R', 'valid', 'why', 'terms', 'weights', 'p_tokens', 'p_errors', 'p_expr', 'shape_capped')

VERSION_B = """Version B (later; one Blender job per episode on the box that rebuilt the head, about the cost of the
final step's two fronts):
  skin, eyes, hair colour: the rebuilt head and the true head, each with ITS OWN skin, eyes and hair but on the SAME
      true mesh and at rest, rendered from the fixed evaluation camera under the ONE fixed evaluation light
      (serverlib/data/r3a_eval_shot.json). Per region the mean CIE Lab colour over the region's pixels, the regions
      taken from an object-index / material-index pass of the true mesh (cheeks, forehead, nose, chin, lips, sclera,
      iris, hair, brows): never a learned face detector. d = mean over regions of min(1, dE2000 / 10); the same
      anchoring against a render of the start head. A wrong tone with an offset that brings the cheek back still
      differs on the lips, the nose and the ears, so the regions are scored one by one, never as one face mean.
  hair shape: the same two renders' hair masks (object index) from front and side: 1 - overlap of the two masks.
  light: a grey clay head (the true mesh, one diffuse grey material, no hair), rendered twice from the photo's
      camera: under the true shot record's light and under the build's final env, white balance and exposure.
      d = the mean absolute difference of the two pictures in log2 luminance over the face pixels (mesh mask), over
      2 stops, plus the mean chroma difference; anchored against the start rig.
  camera: stays version A (the parameters are the truth).
"""


def clip(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ------------------------------------------------------------------------------------------------ the call log
# api.json's defaults of the slots the distances read (runner/tests/m4_reward_v3_test.py checks them against api.json)
DEFAULTS = {
    'skin.set_tone_offset': {'lighter_share': 0.0, 'warmer_share': 0.0},
    'skin.set_oiliness': {'share': 0.5},
    'skin.set_detail': {'strength': 1.0},
    'eyes.set_iris_melanin': {'od550': 1.9},
    'eyes.set_iris_pheomelanin': {'share': 0.8},
    'eyes.set_iris_scatter': {'strength': 2.0, 'power': 1.0},
    'eyes.set_sclera_brightness': {'gain': 1.0},
    'camera.set_view': {'yaw_deg': 0.0, 'pitch_deg': 0.0, 'roll_deg': 0.0},
    'camera.set_lens': {'focal_mm': 85.0},
    'camera.set_aperture': {'fstop': 5.6, 'dof': True},
    'camera.set_framing': {'face_frac': 0.36, 'face_y': 0.45, 'offset_x': 0.0},
    'camera.set_white_balance': {'kelvin': 'scene', 'tint_offset': 0.0},
    'camera.set_ev_offset': {'ev': 0.0},
}
LIGHT_DEFAULTS = {'azimuth_deg': 0.0, 'elevation_deg': 10.0, 'distance_m': 1.5, 'size_m': 0.5}
REDNESS_REGIONS = ('cheeks', 'nose', 'chin', 'forehead', 'ears')
TONES = ('T1_light', 'T2_medium', 'T3_tan', 'T4_deep')
NEUTRAL_K = 6500.0
EDIT_NS = ('face', 'skin', 'eyes', 'hair', 'env', 'camera', 'expr', 'brows', 'lashes', 'beard', 'makeup', 'top',
           'world')
HAIR_KNOWN = ('hair.grow_style', 'hair.set_colour', 'hair.remove')
START_FACE_OP = 'r3a_start_face'
SHAPE_CALL = 'face.set_shape'    # the fitter round: the face's full shape, kept in the face state under this key


class LogError(ValueError):
    """The call log cannot be followed to one final state (a doc.restore, an undo past the log's start, a malformed
    row): the episode is not scored from it."""


def empty_state():
    return {'face': {}, 'slots': {}, 'redness': {}, 'hair': {'style': None, 'colour': None, 'other': 0},
            'world': None, 'lights': [], 'n_lights': 0, 'expr': [], 'unknown': []}


def _apply(st, name, args):
    ns = name.split('.', 1)[0]
    if name.startswith('face.adjust_'):
        d = args.get('delta_mm')
        if not _num(d):
            raise LogError(f'{name}: no delta_mm')
        st['face'][name] = st['face'].get(name, 0.0) + float(d)
    elif name == SHAPE_CALL:                     # absolute, as the server applies it: the shape, and no deltas yet
        w = args.get('weights')
        if not (isinstance(w, list) and w and all(_num(x) for x in w)):
            raise LogError(f'{name}: no weights')
        st['face'] = {SHAPE_CALL: [float(x) for x in w]}
    elif name == 'skin.set_redness':
        if args.get('region') not in REDNESS_REGIONS or not _num(args.get('share', 0.0)):
            raise LogError('skin.set_redness: region or share')
        st['redness'][args['region']] = float(args.get('share', 0.0))
    elif name in ('skin.set_texture', 'skin.set_tone') or name in DEFAULTS:
        st['slots'][name] = dict(st['slots'].get(name, {}), **args)
    elif name == 'hair.grow_style':
        st['hair'] = {'style': args.get('style'), 'colour': st['hair']['colour'], 'other': 0}
    elif name == 'hair.set_colour':
        st['hair']['colour'] = dict(st['hair']['colour'] or {}, **args)
    elif name == 'hair.remove':
        st['hair'] = {'style': None, 'colour': st['hair']['colour'], 'other': 0}
    elif ns == 'hair':
        st['hair']['other'] += 1                 # an edit version A cannot place against the true record: counted
    elif name == 'env.set_hdri':
        st['world'] = dict({'kind': 'hdri', 'rotation_deg': 0.0, 'strength': 1.0}, **args)
    elif name == 'env.set_grey_world':
        st['world'] = dict({'kind': 'grey', 'level': 0.35, 'rgb': [0.5, 0.5, 0.52]}, **args)
    elif name == 'env.add_light':
        st['n_lights'] += 1
        st['lights'].append(dict(LIGHT_DEFAULTS, **dict(args, name=args.get('name') or f'light{st["n_lights"]}')))
    elif name == 'env.remove_light':
        st['lights'] = [x for x in st['lights'] if x.get('name') != args.get('name')]
    elif name == 'env.clear_lights':
        st['lights'] = []
    elif name == 'expr.reset':
        st['expr'] = []
    elif ns == 'expr':
        st['expr'] = [c for c in st['expr'] if c[0] != name or name == 'expr.set_control'] + [(name, dict(args))]
    elif ns in EDIT_NS:
        st['unknown'].append(name)               # a primitive this module has no distance for: listed, not scored


def state_of_log(calls):
    """The final state of a call log ([{turn, name, args}], in order; turn -1 = the trusted start and setup) and the
    state after the start alone: (start_state, final_state). Slots keep the arguments a later partial call leaves
    out, face.adjust_* deltas add up, one world at a time, lights by name. doc.undo(cells=n) goes back to the state
    before the last n cells that changed anything (a cell: one turn, or the log's own 'cell' label), as the server
    does, dropping that cell's own earlier edits. LogError on a doc.restore or an undo the log cannot follow."""
    if not isinstance(calls, list):
        raise LogError('the log is not a list')
    st = empty_state()
    for c in calls:
        if not (isinstance(c, dict) and type(c.get('turn')) is int and isinstance(c.get('name'), str)
                and isinstance(c.get('args'), dict)):
            raise LogError('a log row is not {turn, name, args}')
        if c['turn'] < 0 and c['name'] != START_FACE_OP:
            _apply(st, c['name'], c['args'])
    start = copy.deepcopy(st)
    stack, key, before, changed = [], None, None, False

    def close():
        if key is not None and changed:
            stack.append(before)

    for c in calls:
        if c['turn'] < 0:
            continue
        k = (c['turn'], c.get('cell'))
        if k != key:
            close()
            key, before, changed = k, copy.deepcopy(st), False
        name = c['name']
        if name == 'doc.restore':
            raise LogError('doc.restore: the log does not hold the checkpoint')
        if name == 'doc.undo':
            n = c['args'].get('cells', 1)
            if type(n) is not int or not 1 <= n <= len(stack):
                raise LogError('doc.undo past the cells the log holds')
            st = stack[-n]
            del stack[-n:]
            before, changed = copy.deepcopy(st), False
        elif name.split('.', 1)[0] in EDIT_NS:
            _apply(st, name, c['args'])
            changed = True
    return start, st


def expr_differs(a, b):
    """True when two expression states ([(call, args)], state_of_log's 'expr') are not the same expression: other
    calls or names, or a number more than EXPR_TOL apart. Two heads at rest ([] and []) are the same."""
    ka = sorted((c[0], str(c[1].get('name', ''))) for c in a)
    kb = sorted((c[0], str(c[1].get('name', ''))) for c in b)
    if ka != kb:
        return True
    for (_n, xa), (_m, xb) in zip(sorted(a, key=lambda c: (c[0], str(c[1].get('name', '')))),
                                  sorted(b, key=lambda c: (c[0], str(c[1].get('name', ''))))):
        for k in set(xa) | set(xb):
            va, vb = xa.get(k), xb.get(k)
            if _num(va) and _num(vb):
                if abs(float(va) - float(vb)) > EXPR_TOL:
                    return True
            elif va != vb:
                return True
    return False


def slot(st, name, arg):
    v = st['slots'].get(name, {}).get(arg)
    return DEFAULTS.get(name, {}).get(arg) if v is None else v


# ------------------------------------------------------------------------------------------------ distances (A)
def _d(a, b, scale):
    """|a - b| / scale, at most 1; 1 when a value is missing or not a number."""
    if not (_num(a) and _num(b)):
        return 1.0
    return min(1.0, abs(float(a) - float(b)) / scale)


def _wsum(parts):
    """sum of weight * value over [(weight, value)], left to right; the weights sum to 1."""
    tot = 0.0
    for w, v in parts:
        tot = tot + w * v
    return tot


# the draw's ranges (r3a_target's skin.ranges): each part's scale is the width of what a drawn person can differ by
SKIN_SCALE = {'lighter_share': 0.16, 'warmer_share': 0.10, 'oiliness': 0.5, 'detail': 0.5, 'redness': 0.10}
SKIN_W = {'tone': 0.35, 'offset': 0.15, 'texture': 0.25, 'redness': 0.10, 'oiliness': 0.075, 'detail': 0.075}
TEXTURE_OTHER_MIN = 0.3              # another index with the true index's three attribute levels


def texture_distance(a, b, table=None):
    """0 for the same library index. Another index: TEXTURE_OTHER_MIN + the rest by how far its three attribute
    levels are from the true index's (table: one row per index, [wrinkles, stubble, marks], each Epic's level of that
    texture attribute scaled to 0..1: prim/skin_find's table, the one find(kind='skin') shows the model); 1 without a
    table or for an index it does not hold."""
    if type(a) is not int or type(b) is not int:
        return 1.0
    if a == b:
        return 0.0
    if not table or not (0 <= a < len(table) and 0 <= b < len(table)):
        return 1.0
    tot = 0.0
    for x, y in zip(table[a], table[b]):
        tot = tot + abs(float(x) - float(y))
    return TEXTURE_OTHER_MIN + (1.0 - TEXTURE_OTHER_MIN) * tot / 3.0


def skin_distance(st, tr, table=None):
    ta, tb = slot(st, 'skin.set_tone', 'tone'), slot(tr, 'skin.set_tone', 'tone')
    tone = abs(TONES.index(ta) - TONES.index(tb)) / (len(TONES) - 1.0) if ta in TONES and tb in TONES else 1.0
    off = 0.5 * (_d(slot(st, 'skin.set_tone_offset', 'lighter_share'), slot(tr, 'skin.set_tone_offset', 'lighter_share'),
                    SKIN_SCALE['lighter_share'])
                 + _d(slot(st, 'skin.set_tone_offset', 'warmer_share'), slot(tr, 'skin.set_tone_offset', 'warmer_share'),
                      SKIN_SCALE['warmer_share']))
    red = 0.0
    for r in REDNESS_REGIONS:
        red = red + _d(st['redness'].get(r, 0.0), tr['redness'].get(r, 0.0), SKIN_SCALE['redness'])
    parts = {'tone': tone, 'offset': off,
             'texture': texture_distance(slot(st, 'skin.set_texture', 'index'), slot(tr, 'skin.set_texture', 'index'),
                                         table),
             'redness': red / len(REDNESS_REGIONS),
             'oiliness': _d(slot(st, 'skin.set_oiliness', 'share'), slot(tr, 'skin.set_oiliness', 'share'),
                            SKIN_SCALE['oiliness']),
             'detail': _d(slot(st, 'skin.set_detail', 'strength'), slot(tr, 'skin.set_detail', 'strength'),
                          SKIN_SCALE['detail'])}
    return _wsum([(SKIN_W[k], parts[k]) for k in SKIN_W]), parts


# mh_hair2/styles2.json's group and length of each stored style (the test checks the table against the file)
STYLE_GROUPS = ('straight', 'wavy', 'curly', 'coily')
STYLE_LENGTHS = ('very short', 'short', 'medium', 'long')
STYLE_ATTR = {
    'buzz_straight': (0, 0), 'short_straight': (0, 1), 'short_straight_b': (0, 1), 'fade_straight': (0, 1),
    'mid_straight': (0, 2), 'bob_straight': (0, 2), 'bob_straight_b': (0, 2), 'long_straight': (0, 3),
    'long_straight_b': (0, 3), 'short_wavy': (1, 1), 'short_wavy_b': (1, 1), 'mid_wavy': (1, 2), 'lob_wavy': (1, 2),
    'long_wavy': (1, 3), 'long_wavy_b': (1, 3), 'long_wavy_c': (1, 3), 'short_curly': (2, 1), 'mid_curly': (2, 2),
    'curly_3c_short': (2, 1), 'curly_3c_medium': (2, 2), 'curly_3b_long': (2, 3), 'twa_4c': (3, 1),
    'short_4a': (3, 1), 'fade_4c': (3, 0), 'afro_4b': (3, 2), 'puff_4a': (3, 2), 'twists': (3, 2), 'braids': (3, 3),
}                                        # 'tied back' (puff_4a) counts as medium
STYLE_OTHER_MIN = 0.3
HAIR_W = {'style': 0.6, 'colour': 0.4}
HAIR_SCALE = {'melanin': 0.695, 'redness': 1.0, 'grey_share': 0.95}      # api.json's ranges
HAIR_OTHER_EACH, HAIR_OTHER_MAX = 0.15, 0.3


def style_distance(a, b):
    if a == b:
        return 0.0
    if a not in STYLE_ATTR or b not in STYLE_ATTR:
        return 1.0
    (ga, la), (gb, lb) = STYLE_ATTR[a], STYLE_ATTR[b]
    return STYLE_OTHER_MIN + (1.0 - STYLE_OTHER_MIN) * 0.5 * (abs(ga - gb) / 3.0 + abs(la - lb) / 3.0)


def hair_distance(st, tr):
    """1 when one head has hair and the other has none; 0 for two bald heads; else the style (the same stored style,
    or how far its group and length are) and the colour values. Hair edits the true record does not hold (cuts,
    combs, ...) cannot be placed by version A: each adds HAIR_OTHER_EACH to the style part."""
    ha, hb = st['hair'], tr['hair']
    if (ha['style'] is None) != (hb['style'] is None):
        return 1.0, {'presence': 1.0}
    if ha['style'] is None:
        return 0.0, {'presence': 0.0}
    sd = min(1.0, style_distance(ha['style'], hb['style'])
             + min(HAIR_OTHER_MAX, HAIR_OTHER_EACH * abs(ha['other'] - hb['other'])))
    ca, cb = ha['colour'] or {}, hb['colour'] or {}
    cd = 0.0
    for k in ('melanin', 'redness', 'grey_share'):
        cd = cd + _d(ca.get(k, 0.0 if k == 'grey_share' else None), cb.get(k, 0.0 if k == 'grey_share' else None),
                     HAIR_SCALE[k])
    parts = {'presence': 0.0, 'style': sd, 'colour': cd / 3.0}
    return _wsum([(HAIR_W['style'], sd), (HAIR_W['colour'], cd / 3.0)]), parts


EYES_W = {'melanin': 0.45, 'pheomelanin': 0.15, 'scatter': 0.15, 'sclera': 0.25}
EYES_SCALE = {'od550': 5.2, 'share': 1.0, 'strength': 3.7, 'power': 4.2, 'gain': 0.4}


def eyes_distance(st, tr):
    g = lambda s, n, a: slot(s, n, a)                                                    # noqa: E731
    parts = {'melanin': _d(g(st, 'eyes.set_iris_melanin', 'od550'), g(tr, 'eyes.set_iris_melanin', 'od550'),
                           EYES_SCALE['od550']),
             'pheomelanin': _d(g(st, 'eyes.set_iris_pheomelanin', 'share'), g(tr, 'eyes.set_iris_pheomelanin', 'share'),
                               EYES_SCALE['share']),
             'scatter': 0.5 * (_d(g(st, 'eyes.set_iris_scatter', 'strength'), g(tr, 'eyes.set_iris_scatter', 'strength'),
                                  EYES_SCALE['strength'])
                               + _d(g(st, 'eyes.set_iris_scatter', 'power'), g(tr, 'eyes.set_iris_scatter', 'power'),
                                    EYES_SCALE['power'])),
             'sclera': _d(g(st, 'eyes.set_sclera_brightness', 'gain'), g(tr, 'eyes.set_sclera_brightness', 'gain'),
                          EYES_SCALE['gain'])}
    return _wsum([(EYES_W[k], parts[k]) for k in EYES_W]), parts


LIGHT_W = {'world': 0.45, 'lights': 0.35, 'wb': 0.10, 'ev': 0.10}
LIGHT_FLOOR_W = 1.0                  # W / m^2-like floor: no light and a faint light are near each other
MIRED_SCALE, EV_SCALE = 100.0, 1.0


def _light_sums(lights):
    """(L0, L1 [3], C [3], softness) of a light list: w = power_w / distance_m^2 per light; L0 = sum w; L1 = sum of
    w x the unit direction to the light; C = the w-weighted mean gel colour; softness = the w-weighted mean of
    size_m / distance_m."""
    l0, l1, col, soft = 0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0
    for x in lights:
        p, dist = x.get('power_w'), x.get('distance_m')
        if not (_num(p) and _num(dist) and dist > 0 and p >= 0):
            continue
        w = float(p) / (float(dist) * float(dist))
        az, el = math.radians(float(x.get('azimuth_deg', 0.0))), math.radians(float(x.get('elevation_deg', 0.0)))
        d = (math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az))
        gel = x.get('gel_rgb')
        gel = [float(v) for v in gel] if isinstance(gel, (list, tuple)) and len(gel) == 3 and all(map(_num, gel)) \
            else [1.0, 1.0, 1.0]
        l0 = l0 + w
        for i in range(3):
            l1[i] = l1[i] + w * d[i]
            col[i] = col[i] + w * gel[i]
        soft = soft + w * float(x.get('size_m', 0.5)) / float(dist)
    if l0 > 0:
        col, soft = [v / l0 for v in col], soft / l0
    else:
        col, soft = [1.0, 1.0, 1.0], 0.0
    return l0, l1, col, soft


def lights_distance(a, b):
    a0, a1, ac, asf = _light_sums(a)
    b0, b1, bc, bsf = _light_sums(b)
    amount = min(1.0, abs(math.log2((a0 + LIGHT_FLOOR_W) / (b0 + LIGHT_FLOOR_W))) / 4.0)
    side = math.sqrt(sum((a1[i] - b1[i]) ** 2 for i in range(3))) / (a0 + b0 + LIGHT_FLOOR_W)
    if a0 > 0 and b0 > 0:
        colour = min(1.0, sum(abs(ac[i] - bc[i]) for i in range(3)) / 3.0 / 0.2)
        soft = min(1.0, abs(math.log2(max(asf, 1e-3) / max(bsf, 1e-3))) / 3.0)
    else:
        colour = soft = 0.0 if a0 == b0 else 1.0
    return 0.35 * amount + 0.45 * min(1.0, side) + 0.10 * colour + 0.10 * soft


def world_distance(a, b, hdri_class=None):
    """Two worlds: 1 when one is a place and the other the grey surround. Two grey surrounds: the level and colour.
    Two places: the same place by its turn (over 180 degrees) and strength (over 2 stops); another place of the same
    kind (hdri_class: {id: class}, the drawable manifest's) half way; another kind of place, or no table, far."""
    if a is None or b is None or a.get('kind') != b.get('kind'):
        return 1.0
    if a['kind'] == 'grey':
        ra, rb = a.get('rgb') or [0, 0, 0], b.get('rgb') or [0, 0, 0]
        return 0.5 * _d(a.get('level'), b.get('level'), 1.0) + 0.5 * min(1.0, sum(abs(x - y) for x, y in zip(ra, rb)) / 3.0)
    sa, sb = a.get('strength'), b.get('strength')
    strength = min(1.0, abs(math.log2(sa / sb)) / 2.0) if _num(sa) and _num(sb) and sa > 0 and sb > 0 else 1.0
    if a.get('hdri_id') == b.get('hdri_id'):
        ra, rb = a.get('rotation_deg'), b.get('rotation_deg')
        rot = abs((float(ra) - float(rb) + 180.0) % 360.0 - 180.0) / 180.0 if _num(ra) and _num(rb) else 1.0
        return 0.3 * rot + 0.2 * strength
    same_kind = bool(hdri_class) and hdri_class.get(a.get('hdri_id')) is not None and \
        hdri_class.get(a.get('hdri_id')) == hdri_class.get(b.get('hdri_id'))
    return (0.25 + 0.15 if same_kind else 0.5 + 0.3) + 0.2 * strength


def _kelvin(st):
    k = slot(st, 'camera.set_white_balance', 'kelvin')
    return float(k) if _num(k) and k > 0 else NEUTRAL_K


def light_distance(st, tr, hdri_class=None):
    parts = {'world': world_distance(st['world'], tr['world'], hdri_class),
             'lights': lights_distance(st['lights'], tr['lights']),
             'wb': min(1.0, abs(1e6 / _kelvin(st) - 1e6 / _kelvin(tr)) / MIRED_SCALE),
             'ev': _d(slot(st, 'camera.set_ev_offset', 'ev'), slot(tr, 'camera.set_ev_offset', 'ev'), EV_SCALE)}
    return _wsum([(LIGHT_W[k], parts[k]) for k in LIGHT_W]), parts


CAMERA_W = {'view': 0.35, 'lens': 0.20, 'aperture': 0.10, 'framing': 0.35}
CAMERA_SCALE = {'yaw_deg': 30.0, 'pitch_deg': 15.0, 'roll_deg': 10.0, 'face_frac': 0.2, 'face_y': 0.15,
                'offset_x': 0.15}


def camera_distance(st, tr):
    g = lambda n, a: (slot(st, n, a), slot(tr, n, a))                                    # noqa: E731
    view = sum(_d(*g('camera.set_view', k), CAMERA_SCALE[k]) for k in ('yaw_deg', 'pitch_deg', 'roll_deg')) / 3.0
    fa, fb = g('camera.set_lens', 'focal_mm')
    lens = min(1.0, abs(math.log2(fa / fb)) / 1.5) if _num(fa) and _num(fb) and fa > 0 and fb > 0 else 1.0
    na, nb = g('camera.set_aperture', 'fstop')
    da, db = g('camera.set_aperture', 'dof')
    ap = 0.5 * (min(1.0, abs(math.log2(na / nb)) / 2.0) if _num(na) and _num(nb) and na > 0 and nb > 0 else 1.0) \
        + 0.5 * (0.0 if bool(da) == bool(db) else 1.0)
    fr = sum(_d(*g('camera.set_framing', k), CAMERA_SCALE[k]) for k in ('face_frac', 'face_y', 'offset_x')) / 3.0
    parts = {'view': view, 'lens': lens, 'aperture': ap, 'framing': fr}
    return _wsum([(CAMERA_W[k], parts[k]) for k in CAMERA_W]), parts


def record_distances(st, tr, tables=None):
    """{term: (d, parts)} of a state against the true state, the five version-A terms."""
    t = tables or {}
    return {'skin': skin_distance(st, tr, t.get('skin')), 'hair': hair_distance(st, tr),
            'eyes': eyes_distance(st, tr), 'light': light_distance(st, tr, t.get('hdri_class')),
            'camera': camera_distance(st, tr)}


def anchored(d_start, d_final, floor):
    """(d_start - d_final) / max(d_start, floor), clipped to [-1, 1]: 0 at the start, 1 at the truth when the start
    is at least floor away."""
    return clip((d_start - d_final) / max(d_start, floor))


# ------------------------------------------------------------------------------------------------ shape
def _rigid(a, t):
    ca, ct = a.mean(0), t.mean(0)
    U, _s, Vt = np.linalg.svd((a - ca).T @ (t - ct))
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))])
    return (a - ca) @ (U @ D @ Vt) + ct


def gap3_mm(a, t):
    """Per-point distance, mm, between face points a and t (N, 3; cm) after the rigid fit of a onto t (no scale)."""
    return np.linalg.norm(_rigid(a, t) - t, axis=1) * CM_TO_MM


def gap2_mm(a, t, fv):
    """The front view's: the two axes fv, a fitted onto t with rotation, shift AND scale (a photo fixes no size)."""
    A, T = a[:, fv] - a[:, fv].mean(0), t[:, fv] - t[:, fv].mean(0)
    U, s, Vt = np.linalg.svd(A.T @ T)
    D = np.diag([1.0, float(np.sign(np.linalg.det(U @ Vt)))])
    k = (s * np.diag(D)).sum() / (A ** 2).sum()
    return np.linalg.norm(k * A @ (U @ D @ Vt) - T, axis=1) * CM_TO_MM


def front_axes(r0):
    """The two axes of the front view of a head's face points: across (the axis the face is centred on) and up (the
    longer of the other two); fit_readout.py's rule."""
    ext, mean = np.ptp(r0, axis=0), r0.mean(0)
    ax = int(np.argmin(np.abs(mean) / ext))
    up = int(np.argmax(np.where(np.arange(3) == ax, -1, ext)))
    return [ax, up]


def shape_numbers(pts, truth, fv, regions=None):
    """{g3, g2, p95, regions {name: mean mm}} of face points against the true head's (cm, the same points)."""
    pts, truth = np.asarray(pts, np.float64), np.asarray(truth, np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape != truth.shape:
        raise ValueError('shape_numbers: two (N, 3) point sets')
    if not (np.isfinite(pts).all() and np.isfinite(truth).all()):
        raise ValueError('shape_numbers: a point set is not finite')
    d3 = gap3_mm(pts, truth)
    out = {'g3': float(d3.mean()), 'g2': float(gap2_mm(pts, truth, fv).mean()), 'p95': float(np.percentile(d3, P95)),
           'regions': {}}
    for name, m in (regions or {}).items():
        if m.any():
            out['regions'][name] = float(d3[m].mean())
    return out


def shape_raw(start, final, s3=S3_MM, s2=S2_MM):
    """The shape term before its clip and cap (a private number: it orders builds that both reach the clip)."""
    return 0.5 * ((start['g3'] - final['g3']) / s3 + (start['g2'] - final['g2']) / s2)


def soft_cap(x):
    """x up to 1; above 1 a curve that starts with the same slope and rises, ever more slowly, towards SHAPE_MAX
    (never flat, so a nearer head always earns more); clipped at -1 below."""
    if x > 1.0:
        return 1.0 + (SHAPE_MAX - 1.0) * math.tanh((x - 1.0) / (SHAPE_MAX - 1.0))
    return max(-1.0, x)


def shape_term(start, final, s3=S3_MM, s2=S2_MM):
    """(S_shape, capped): start and final are shape_numbers() against the same true head; s3, s2: the fixed scales
    of the point set they were measured on (SHAPE_SCALES)."""
    s = soft_cap(shape_raw(start, final, s3, s2))
    capped = final['p95'] > start['p95'] and s > 0.0
    return (0.0 if capped else s), capped


# ------------------------------------------------------------------------------------------------ the reward
def validity(ep):
    """(valid, why). Checked in this order: handed in; the rebuild ran; the rebuilt document equals the live one; no
    guard refused at hand-in; the token cap."""
    checks = [('never handed in', ep.get('submitted')), ('rebuild failed', ep.get('rebuild_ok')),
              ('rebuild differs from the live document', ep.get('rebuild_equals_live')),
              ('guard refused at hand-in', not ep.get('guard_refused_at_submit')),
              ('token cap', _num(ep.get('tokens')) and ep['tokens'] <= TOKENS_CAP)]
    for why, ok in checks:
        if not ok:
            return False, why
    return True, ''


def penalties(tokens, error_cells, expr_differs_=False):
    p_tok = P_TOKENS_AT_CAP * max(0.0, float(tokens) - TOKENS_FREE) / (TOKENS_CAP - TOKENS_FREE)
    p_err = min(P_ERRORS_MAX, P_ERROR_EACH * max(0, int(error_cells) - ERRORS_FREE))
    return p_tok, p_err, (P_EXPR if expr_differs_ else 0.0)


def r_max(weights=None):
    """The top of R: every record term at 1 and the shape term at SHAPE_MAX."""
    w = weights or W
    return sum(w[k] for k in RECORD_TERMS) + w['shape'] * SHAPE_MAX


R_MAX = r_max()


def reward(ep, weights=None, s3=S3_MM, s2=S2_MM):
    """ep: {submitted, rebuild_ok, rebuild_equals_live, guard_refused_at_submit, tokens, error_cells, expr_differs,
    shape {start, final} (shape_numbers of the start head and of the build, against the true head),
    d {term: (d_start, d_final)} for RECORD_TERMS}. Returns {R, valid, why, terms, weights, p_tokens, p_errors,
    p_expr, shape_capped}; R is None when a term of a valid episode is missing or not finite (never scored on a
    guess)."""
    w = dict(weights or W)
    ok, why = validity(ep)
    if not ok:
        return {'R': R_FAIL, 'valid': False, 'why': why, 'terms': None, 'weights': w, 'p_tokens': None,
                'p_errors': None, 'p_expr': None, 'shape_capped': None}
    try:
        s, capped = shape_term(ep['shape']['start'], ep['shape']['final'], s3, s2)
        terms = {'shape': s}
        for k in RECORD_TERMS:
            d0, d1 = ep['d'][k]
            if not (_num(d0) and _num(d1)):
                raise ValueError(k)
            terms[k] = anchored(float(d0), float(d1), FLOOR[k])
        if type(ep.get('expr_differs')) is not bool:
            raise ValueError('expr_differs')
        p_tok, p_err, p_expr = penalties(ep['tokens'], ep.get('error_cells', 0), ep['expr_differs'])
    except (KeyError, TypeError, ValueError) as e:
        return {'R': None, 'valid': True, 'why': f'a reward input is missing or not finite ({e})', 'terms': None,
                'weights': w, 'p_tokens': None, 'p_errors': None, 'p_expr': None, 'shape_capped': None}
    raw = 0.0
    for k in ('shape',) + RECORD_TERMS:
        raw = raw + w[k] * terms[k]
    r = clip(raw - p_tok - p_err - p_expr, -1.0, r_max(w))
    if not math.isfinite(r):
        return {'R': None, 'valid': True, 'why': 'R is not finite', 'terms': None, 'weights': w, 'p_tokens': None,
                'p_errors': None, 'p_expr': None, 'shape_capped': None}
    return {'R': r, 'valid': True, 'why': '', 'terms': terms, 'weights': w, 'p_tokens': p_tok, 'p_errors': p_err,
            'p_expr': p_expr, 'shape_capped': bool(capped)}


def public_block(out):
    """What a record may carry: the scaled terms, weights and penalties, never an mm value, a distance or a part of
    the true record (those stay in the scorer's local-only output)."""
    return {'version': VERSION, **{k: copy.deepcopy(out.get(k)) for k in PUBLIC_KEYS if k != 'version'}}


# ------------------------------------------------------------------------------------------------ a record
def error_cells(turns):
    """Cells of a record's turns that failed: a python call whose result is not ok."""
    n = 0
    for t in turns or []:
        if t.get('role') == 'user':
            continue
        for c in t.get('calls') or []:
            if c.get('name') == 'python' and (c.get('result') or {}).get('ok') is not True:
                n += 1
    return n


def record_validity(rec):
    """The validity flags of a written record (runner/records.py's meta.runner)."""
    r = (rec.get('meta') or {}).get('runner') or {}
    rb = r.get('rebuild') or {}
    return {'submitted': r.get('submitted') is True, 'rebuild_ok': r.get('rebuild_ok') is True,
            'rebuild_equals_live': r.get('same') is True and rb.get('status', 'ok') in ('ok', 'no_pair', 'guard'),
            'guard_refused_at_submit': rb.get('status') == 'guard'}


def score_record(rec, truth_state, shape_of, tokens, tables=None, weights=None, s3=S3_MM, s2=S2_MM):
    """One written record against one person's truth. truth_state: the true record as a state (state_of_log of the
    start rows and the true calls, the MAIN photo's expression calls among them); shape_of(face_sums) -> shape_numbers of the start head with those summed
    face.adjust_* edits (on top of face.set_shape's weights where the log set a shape: key SHAPE_CALL), against the
    true head; tokens: the episode's token count. Returns (reward(), private) where
    private holds the mm values and distances (local only)."""
    flags = record_validity(rec)
    ep = dict(flags, tokens=tokens, error_cells=error_cells(rec.get('turns')))
    priv = {'tokens': tokens, 'error_cells': ep['error_cells']}
    ok, _why = validity(ep)
    if not ok:
        return reward(ep, weights, s3, s2), priv
    try:
        start, final = state_of_log(rec.get('server_calls'))
    except LogError as e:
        return {'R': None, 'valid': True, 'why': f'the call log cannot be followed ({e})', 'terms': None,
                'weights': dict(weights or W), 'p_tokens': None, 'p_errors': None, 'p_expr': None, 'shape_capped': None}, priv
    d0, d1 = record_distances(start, truth_state, tables), record_distances(final, truth_state, tables)
    ep['d'] = {k: (d0[k][0], d1[k][0]) for k in RECORD_TERMS}
    ep['shape'] = {'start': shape_of(start['face']), 'final': shape_of(final['face'])}
    ep['expr_differs'] = expr_differs(final['expr'], truth_state['expr'])
    priv.update(shape=ep['shape'], shape_raw=shape_raw(ep['shape']['start'], ep['shape']['final'], s3, s2), d={k: {'start': d0[k][0], 'final': d1[k][0], 'parts_start': d0[k][1],
                                          'parts_final': d1[k][1]} for k in RECORD_TERMS},
                expr_final=[list(c) for c in final['expr']], expr_main=[list(c) for c in truth_state['expr']],
                expr_differs=ep['expr_differs'], hair_other=final['hair']['other'],
                unknown_calls=sorted(set(final['unknown'])))
    return reward(ep, weights, s3, s2), priv
