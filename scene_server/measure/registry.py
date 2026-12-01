"""The measure specs: one row per api.json measure (BUILD_PLAN 1.5; M2). Standard library only, so
the authority (which runs the pre-checks and the providers) and the measure service (which runs the bodies) read the
same table; the service's hello carries specs_digest() and the client refuses a service whose digest differs.

A row:
  name           api.json's name (measure.x)
  kind           the reply's 'kind'
  images         {role: 'one' | 'many'}: the call's image arguments (api.json args)
  args           the call's other arguments (proto checks their values against api.json before the hook)
  tiers          the render tiers it takes; P0 is refused where api.json / SPEC say so (S14, S15; proto P0_REFUSED)
  shot_match     None | 'edit' (image_a vs image_b) | 'pair' (ref vs render) | 'pairs' (refs[i] vs renders[i]) (S57)
  match_groups   which record groups must agree (rules.GROUPS); colour: light and ev
  layout, keys   'flat' (keys: a tuple) or 'rows' (keys: {row name or '*': tuple}) (S16; rules.value_problems)
  deferred       keys api.json lists that this build leaves out (absent from the value)
  optional_rows  rows that may be absent ('rows' layout)
  types          {key: rules.TYPE_OK rule}: REQUIRED for every key of a built spec ('num' is never a bool; None only
                 where the rule is num_or_none / str_or_none, and ALWAYS where it is 'none': a key a ruling keeps
                 unmeasured, e.g. light's key_el_deg (D3) and camera_pose's pitch, distance and focal (D4))
  post           rule post-checks (rules.rule_problems): no_star_at_p1, reading_only, whole_edit_logged, pair_form_only;
                 a built spec with any of them uses the rows layout (no_star_at_p1 / reading_only: 'star' and
                 'verdict' in every row but 'meta'; pair_form_only: a 'form' key in some row)
  trusted        authority-side provider names (client.PROVIDERS) whose JSON outputs the body reads as ctx.trusted
  status         'pending' (not built: refused), 'built' (a body serves it), 'refused_r3a' (not served in R3a)
  owner          the package that builds the body

A body (service side, a module listed in MEASURE_MODULES) is `@body('measure.x') def f(ctx, **args) -> dict`.
P13 and P14 flip their rows to 'built', fill keys, and add their module to MEASURE_MODULES (a reviewed change).
"""
import copy
import hashlib
import json

from . import rules

NOT_BUILT = '{name}: this measure is not built yet on the real server'

# api.json's measures (13). keys stay None until the owning package builds the body (then they are required).
_P0_OFF = ('P1', 'P2')
_ALL = ('P0', 'P1', 'P2')

# compare_shape in R3a (P13 D1): the 10 named features (frozen shape.NAMED; no iris rows, ruling Q5 of 09:11), each
# row {target_mm, se_mm, current_mm, form}, plus 'fit_args': face.fit_measured's named-feature keyword arguments in
# api.json's order (ruling Q5 of 17:3x), an optional row: printed only when the fit would be served on the renders'
# face (providers.fit_ok). shape_body.py checks SHAPE_FEATURES against shape.NAMED at import.
SHAPE_FEATURES = ('jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width',
                  'eye_height', 'upper_lip_height', 'lower_lip_height', 'brow_height')
SHAPE_ROW = ('target_mm', 'se_mm', 'current_mm', 'form')
SHAPE_FIT_ARGS = tuple(f + '_mm' for f in SHAPE_FEATURES) + tuple(f + '_se_mm' for f in SHAPE_FEATURES)
SHAPE_POSE = ('lips_apart', 'smile', 'lids')       # Round A: expr_signal.FLAGS, the 'pose' row
SHAPE_SKIPPABLE = ('chin_height', 'philtrum_length', 'nose_length', 'eye_height', 'upper_lip_height',
                   'lower_lip_height', 'brow_height')      # expr_signal.SKIPPABLE: a posed reference gives no such row
_SHAPE_KEYS = dict({f: SHAPE_ROW for f in SHAPE_FEATURES}, fit_args=SHAPE_FIT_ARGS, pose=SHAPE_POSE)
_SHAPE_TYPES = dict({'target_mm': 'num', 'se_mm': 'num', 'current_mm': 'num', 'form': 'str'},
                    **{a: 'num' for a in SHAPE_FIT_ARGS}, **{a: 'bool' for a in SHAPE_POSE})

# What R3a leaves out of a built measure (rulings Q4 and Q6 of 17:3x; R-12: api.json stays whole, the refusals are
# counted). A refused region answers R3A_REFUSED_TEXT (one fixed form, so a report counts it); a refused key is in
# the spec's 'deferred' and absent from the value.
R3A_REFUSED = {
    'measure.skin_colour': {'region': ('neck',)},
    'measure.compare_colour': {'region': ('brows', 'clothes'), 'keys': ('ratio_dL', 'ratio_da', 'ratio_db')},   # R3b: hair is read
}
R3A_REFUSED_TEXT = '{name}: {what} is not measured by this server version'
_COLOUR_KEYS = ('de2000', 'dL', 'da', 'db', 'ratio_dL', 'ratio_da', 'ratio_db')
# measure.light (P13 D3, batch 2): api.json's three keys plus fit_r2, the fit's quality (ruling Q1 (b) of batch 2);
# key_el_deg is always None (not measured: D3 ruling (a)'s decision tree on the fresh held-out)
# Round B: key_side ('left' / 'front' / 'right'); key_az_deg and key_fill_ratio are None in a side-only
# answer (light.py's ROUND B)
_LIGHT_KEYS = ('key_az_deg', 'key_el_deg', 'key_fill_ratio', 'fit_r2', 'key_side')
# measure.camera_pose (P13 D4): api.json's five keys; distance_m and focal_mm are always None (ruling Q-a (i)), and
# pitch_deg was too until Round B (served on the camera's scale with a stated error, or None: pose.py's
# PITCH). Round A: the framing of the face in the
# picture in camera.set_framing's units (face_frac, face_y, offset_x), each a number or None (not read in this image)
_POSE_KEYS = ('yaw_deg', 'pitch_deg', 'roll_deg', 'distance_m', 'focal_mm', 'face_frac', 'face_y', 'offset_x')
_FIT_PHOTOS = ('photo1', 'photo2', 'photo3')
_FIT_PHOTO_ROW = ('image', 'yaw_deg', 'expression', 'reads', 'mouth', 'call', 'fit_pct', 'mouth_pct', 'ov_photo', 'ov_fit')
_FIT_KEYS = dict({'*': ('fit_mm',), 'shape': ('weights',)}, **{r: _FIT_PHOTO_ROW for r in _FIT_PHOTOS})
_FIT_TYPES = {'fit_mm': 'num', 'weights': 'num_list', 'image': 'str', 'yaw_deg': 'num', 'expression': 'str',
              'reads': 'str', 'mouth': 'str', 'call': 'str', 'fit_pct': 'num', 'mouth_pct': 'num', 'ov_photo': 'num_list', 'ov_fit': 'num_list'}
SPECS = {
    # Round B: the face controls read from one photo's face points (readout.py): a row per served control
    'measure.face_points': dict(kind='points', images={'image': 'one'}, args=(), tiers=_ALL, status='built',
                                layout='rows', keys={'*': ('edit_mm', 'se_mm')},
                                types={'edit_mm': 'num', 'se_mm': 'num'}, owner='Round B'),
    # the fitter round: one head shape fitted to 1-3 photos' face points (face_fit_body.py): the shape row
    # (face.set_shape's 405 weights), a row per face control (fit_mm: the fitted shape's reading) and one row per photo
    # (photo1..photo3; ov_photo / ov_fit: the overlay's points, which the server draws and takes out)
    'measure.face_fit': dict(kind='fit', images={'images': 'many'}, args=('rest', 'exclude'), tiers=_ALL,
                             status='built', layout='rows', keys=_FIT_KEYS, optional_rows=_FIT_PHOTOS[1:],
                             types=_FIT_TYPES, owner='fitter'),
    'measure.compare_edit': dict(kind='edit', images={'image_a': 'one', 'image_b': 'one'}, args=(), tiers=_P0_OFF,
                                 shot_match='edit', match_groups=('camera', 'light', 'ev'),
                                 post=('no_star_at_p1', 'reading_only', 'whole_edit_logged'), owner='P13'),
    'measure.compare_shape': dict(kind='shape', images={'refs': 'many', 'renders': 'many'}, args=(), tiers=_P0_OFF,
                                  shot_match='pairs', match_groups=('camera', 'light', 'ev'),
                                  post=('pair_form_only',), status='built', layout='rows', keys=_SHAPE_KEYS,
                                  optional_rows=('fit_args', 'pose') + SHAPE_SKIPPABLE, types=_SHAPE_TYPES,
                                  trusted=('f_current', 'fit_ok', 'pose_signal'),
                                  owner='P13'),
    'measure.skin_colour': dict(kind='colour', images={'image': 'one'}, args=('region',), tiers=_P0_OFF,
                                status='built', layout='flat', keys=('L', 'a', 'b', 'ita_deg', 'n_px'),
                                types={'L': 'num', 'a': 'num', 'b': 'num', 'ita_deg': 'num_or_none', 'n_px': 'num'},
                                owner='P13'),
    'measure.compare_colour': dict(kind='colour', images={'ref': 'one', 'render': 'one'}, args=('region',),
                                   tiers=_P0_OFF, shot_match='pair', match_groups=('light', 'ev'), status='built',
                                   layout='flat', keys=_COLOUR_KEYS,
                                   deferred=R3A_REFUSED['measure.compare_colour']['keys'],
                                   types={k: 'num' for k in _COLOUR_KEYS}, owner='P13'),
    # fit.4: the hair's texture read from one photo (hair_read_body.py); fit.5 (the same day): with tight
    # hair's length: texture tight-crop / tight-longer / loose / none, length close crop / longer / not read / none
    'measure.hair': dict(kind='hair', images={'image': 'one'}, args=(), tiers=_P0_OFF, status='built', layout='flat',
                         keys=('texture', 'length'), types={'texture': 'str', 'length': 'str'}, owner='fitter'),
    'measure.iris_colour': dict(kind='iris', images={'image': 'one'}, args=(), tiers=_P0_OFF, status='refused_r3a',
                                owner='P14 (after G24)'),
    'measure.brows': dict(kind='brows', images={'image': 'one'}, args=(), tiers=_ALL, status='refused_r3a',
                          owner='P13 (full R3)'),
    'measure.light': dict(kind='light', images={'image': 'one'}, args=(), tiers=_ALL, status='built', layout='flat',
                          keys=_LIGHT_KEYS, types={'key_az_deg': 'num_or_none', 'key_el_deg': 'none',
                                                   'key_fill_ratio': 'num_or_none', 'fit_r2': 'num',
                                                   'key_side': 'str'},
                          owner='P13'),
    'measure.camera_pose': dict(kind='pose', images={'image': 'one'}, args=(), tiers=_ALL, status='built',
                                layout='flat', keys=_POSE_KEYS,
                                types={'yaw_deg': 'num', 'pitch_deg': 'num_or_none', 'roll_deg': 'num',
                                       'distance_m': 'none', 'focal_mm': 'none', 'face_frac': 'num_or_none',
                                       'face_y': 'num_or_none', 'offset_x': 'num_or_none'}, owner='P13'),
    'measure.expression': dict(kind='expression', images={'image': 'one'}, args=(), tiers=_ALL, owner='P14-lite'),
    'measure.skin_detail': dict(kind='detail', images={'image': 'one'}, args=('region', 'band_mm'), tiers=_ALL,
                                owner='P14-lite'),
    'measure.segment': dict(kind='segment', images={'image': 'one'}, args=(), tiers=_ALL, owner='P14-lite'),
}
DEFAULTS = dict(shot_match=None, match_groups=(), layout=None, keys=None, deferred=(), optional_rows=(), types={},
                post=(), trusted=(), status='pending', noise=None)
STATUSES = ('pending', 'built', 'refused_r3a')
POSTS = ('no_star_at_p1', 'reading_only', 'whole_edit_logged', 'pair_form_only')

# service-side body modules (imported by the service at start; an import error refuses the start). P13's names are
# stable (R2h-a's conventions preflight lists scene_server/measure/*.py): shape_body, colour_body, light, pose, edit.
MEASURE_MODULES = ('measure.shape_body', 'measure.colour_body', 'measure.light', 'measure.pose',
                   'measure.readout', 'measure.face_fit_body', 'measure.hair_read_body')

BODIES = {}


def body(name):
    """Register a measure body (service side). A second body for one name is an error."""
    def deco(fn):
        if name in BODIES and BODIES[name] is not fn:
            raise ValueError(f'{name}: a second body')
        BODIES[name] = fn
        return fn
    return deco


def spec(name, specs=None):
    """The full spec row of `name` (defaults filled), or None for a name the table does not hold."""
    row = (SPECS if specs is None else specs).get(name)
    if row is None:
        return None
    out = dict(copy.deepcopy(DEFAULTS), **copy.deepcopy(row))
    out['name'] = name
    return out


def all_specs(specs=None):
    return {n: spec(n, specs) for n in sorted(SPECS if specs is None else specs)}


def spec_problems(specs=None):
    """Static problems of the table (both sides check it at start)."""
    out = []
    for n, s in all_specs(specs).items():
        if not n.startswith('measure.'):
            out.append(f'{n}: not a measure name')
        if s['status'] not in STATUSES:
            out.append(f'{n}: status {s["status"]!r}')
        if not s['tiers'] or any(t not in rules.TIERS for t in s['tiers']):
            out.append(f'{n}: tiers {s["tiers"]!r}')
        if s['shot_match'] not in (None, 'edit', 'pair', 'pairs'):
            out.append(f'{n}: shot_match {s["shot_match"]!r}')
        if s['shot_match'] is not None and not s['match_groups']:
            out.append(f'{n}: shot_match without match_groups')
        if any(g not in rules.GROUPS for g in s['match_groups']):
            out.append(f'{n}: match_groups {s["match_groups"]!r}')
        if any(p not in POSTS for p in s['post']):
            out.append(f'{n}: post {s["post"]!r}')
        roles = {'edit': ('image_a', 'image_b'), 'pair': ('ref', 'render'), 'pairs': ('refs', 'renders')}
        need = roles.get(s['shot_match'], ())
        if any(r not in s['images'] for r in need):
            out.append(f'{n}: shot_match {s["shot_match"]} needs images {need}')
        if any(v not in ('one', 'many') for v in s['images'].values()):
            out.append(f'{n}: image roles {s["images"]!r}')
        if s['status'] == 'built':
            if s['layout'] not in ('flat', 'rows'):
                out.append(f'{n}: built without a layout')
            elif s['layout'] == 'flat' and not (isinstance(s['keys'], (tuple, list)) and s['keys']):
                out.append(f'{n}: built flat without keys')
            elif s['layout'] == 'rows' and not (isinstance(s['keys'], dict) and s['keys']):
                out.append(f'{n}: built rows without keys')
            if not isinstance(s['types'], dict) or any(t not in rules.TYPE_OK for t in s['types'].values()):
                out.append(f'{n}: types {s["types"]!r}')
            else:                                        # review MUST 1: every key typed (no untyped cell is served)
                ks = s['keys']
                keys = (list(ks) if s['layout'] == 'flat' and isinstance(ks, (tuple, list)) else
                        [k for row in ks.values() if isinstance(row, (tuple, list)) for k in row]
                        if s['layout'] == 'rows' and isinstance(ks, dict) else [])
                untyped = sorted({k for k in keys if k not in s['types']})
                if untyped:
                    out.append(f'{n}: built with untyped keys {untyped[:8]}')
            for p in s['post']:                          # review SHOULD 3: the S14/S15 rules need rows and their keys
                if s['layout'] != 'rows' or not isinstance(s['keys'], dict):
                    out.append(f'{n}: post rule {p} needs the rows layout')
                    continue
                for r, row in s['keys'].items():
                    if r == 'meta':
                        continue
                    if not isinstance(row, (tuple, list)):
                        out.append(f'{n}: post rule {p}: row {r} keys')
                        continue
                    miss = [k for k in rules.POST_ROW_KEYS.get(p, ()) if k not in row]
                    if miss:
                        out.append(f'{n}: post rule {p}: row {r} lacks {miss}')
                if p == 'pair_form_only' and not any(isinstance(row, (tuple, list)) and 'form' in row
                                                     for row in s['keys'].values()):
                    out.append(f'{n}: post rule pair_form_only: no row has a form key')
            if s['noise'] is not None:
                out.append(f'{n}: noise is P15\'s (the repeat_sd table); not served before it is pinned')
    return out


def built(specs=None):
    return sorted(n for n, s in all_specs(specs).items() if s['status'] == 'built')


def bind_problems(bodies=None, specs=None):
    """Every built spec has a body and every body a built spec (fail closed at the service's start)."""
    bodies = BODIES if bodies is None else bodies
    b = set(built(specs))
    out = [f'{n}: built but no body' for n in sorted(b - set(bodies))]
    out += [f'{n}: a body without a built spec' for n in sorted(set(bodies) - b)]
    return out


def specs_digest(specs=None):
    """sha256 over the filled spec table and the S57 shot table (the hello check)."""
    blob = json.dumps({'specs': all_specs(specs), 'shot_table': rules.SHOT_TABLE}, sort_keys=True, default=list,
                      separators=(',', ':'))
    return hashlib.sha256(blob.encode()).hexdigest()
