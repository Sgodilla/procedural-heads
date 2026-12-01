"""The expression basis: how each base head's rig moves the face, and its mix for any face. chargen
scene_server/exprlib; numpy only (the episode process).

The basis folder ($CHARGEN_EXPR_BASIS, default <mh_lib>/expr/expr_basis_v1; MetaHuman-derived: D: and boxes only,
never git) holds
  deltas.npy   int16 [rows, presets, 33845, 3]: posed minus neutral of every table row (table.rows()) on every base
               head's own Epic rig, in DNA cm times 1/STEP_CM (0.002 mm steps), the 9 LOD0 meshes in rest order
  meta.json    {version, table, rows, presets (the face model's preset names, in its order), step_cm, deltas_sha256,
               gaze_deg {dir: degrees of eyeball turn at control 1}, jaw_mm (incisor gap at jaw 1), ...}
A face is its group weights Wg [15, presets] (e2lib.Model). Rule `pr` (mh_trial/scale/README.md) mixes the base heads'
rigs per vertex with the weights  A[v, a] = sum_p patch_weight[v, p] * Wg[group(p), a];  this module mixes the base
heads' posed MOVEMENTS with the same A:  move[v] = sum_a A[v, a] * delta_a[v].  The rest shape is the face's own
(with its edits); only the movement is mixed. Measured against rule pr's own rigs of four pilot
people, every row at full strength: skin p95 0.02-0.4 mm (the jaw fully open is the worst row: p95 0.2-1.4 mm, max
4.5 mm on one face); teeth and eyeballs under 0.1 mm, lashes under 0.6 mm.
"""
import hashlib
import json
import os

import numpy as np

from . import table as T

VERSION = 'expr_basis_v1'
STEP_CM = 2e-4
NV = 33845
GROUPS = [(0,), (1, 2), (3,), (4,), (5, 6), (7, 8), (9, 10), (11, 12), (13,), (14, 15), (16,), (17,), (18,), (20, 21),
          (19,)]                                    # e2lib.GROUPS
ENV = 'CHARGEN_EXPR_BASIS'


class ExprError(ValueError):
    pass


SET, API_SET = 'expr.set', 'expr.set_preset'
CALLS = (SET, API_SET, 'expr.blink', 'expr.open_jaw', 'expr.set_gaze', 'expr.reset')   # served; the rest refused


# cg.expr.set_preset names -> (the table's expression, its strength at intensity 1): the table's twelve names as they
# are, and api.json v3.3's two that are the same movement under another name. api.json's 'talk' has no row in
# expr_table_v1 and its intensity range ends at 1.2 where the rigs' controls end at 1.0: both are refused with their
# reason. The table's names are outside api.json's enum: a server that builds 'expr' adds them to the loaded language
# in memory (backend.BlenderBackend), api.json's bytes and pins unchanged.
API_NAMES = dict({n: (n, 1.0) for n in T.NAMES}, smile_mild=('smile', 0.5), open_smile=('smile_teeth', 1.0))


def register(lang):
    """Make a loaded language (dsl.Lang) take the built expressions; in memory only, api.json's bytes and pins are
    unchanged. (1) The table's names join the api's named-expression call. (2) The call an agent writes is
    cg.expr.set(name, intensity): the same dial under a name without the api name's last word, which the R-1 scan
    refuses in any text a model reads; its names are neutral and the table's twelve, its intensity 0..1. The document
    keeps one of the two (scene_doc.EXPR_NAMED: the later call wins)."""
    p = lang.prims[API_SET]
    rng = p['name']['range']
    rng.extend(n for n in API_NAMES if n not in rng)
    if SET not in lang.prims:
        lang.prims[SET] = {'name': dict(p['name'], range=['neutral'] + list(T.NAMES)),
                           'intensity': dict(p['intensity'], range=[0.0, 1.0])}
        lang.prim_order[SET] = lang.prim_order[API_SET]


def state_of_slots(slots, meta):
    """A document's cg.expr.* slots ({(name, selector): kwargs}) -> the expression state pose_of takes. open_jaw is in
    mm at the incisors: the jaw dial is mm over the basis's jaw_mm (the opening at dial 1, mean of the base heads)."""
    def row(name):
        return slots.get((name, ())) or {}
    p, st = row(SET) or row(API_SET), {}
    if p.get('name', 'neutral') != 'neutral':
        if p['name'] not in API_NAMES:
            raise ExprError(f'expr.set: {p["name"]!r} is not built; built: neutral, {", ".join(T.NAMES)}')
        k = float(p.get('intensity', 1.0))
        if not 0.0 <= k <= 1.0:
            raise ExprError(f'expr.set: intensity {k}: the built expressions end at 1.0 (0..1)')
        name, scale = API_NAMES[p['name']]
        st.update(name=name, strength=k * scale)
    b, j, g = row('expr.blink'), row('expr.open_jaw'), row('expr.set_gaze')
    if b.get('amount'):
        st['blink'] = float(b['amount'])
    if j.get('mm'):
        st['jaw'] = min(float(j['mm']) / float(meta['jaw_mm']), 1.0)
    if g.get('yaw_deg'):
        st['gaze_yaw_deg'] = float(g['yaw_deg'])
    if g.get('pitch_deg'):
        st['gaze_pitch_deg'] = float(g['pitch_deg'])
    return st


def default_folder(lib):
    return os.environ.get(ENV) or os.path.join(lib, 'expr', VERSION)


def pose_of(expr):
    """The canonical pose of a document's expression state: {'name', 'strength', 'jaw', 'blink', 'gaze_yaw_deg',
    'gaze_pitch_deg'}, every key present, floats rounded to 4 places. None or a neutral pose gives None."""
    if not expr:
        return None
    name = expr.get('name') or 'neutral'
    s = round(float(expr.get('strength', 1.0 if name != 'neutral' else 0.0)), 4)
    if name != 'neutral' and name not in T.EXPRESSIONS:
        raise ExprError(f'expression {name!r}: one of neutral, {", ".join(T.NAMES)}')
    if name == 'neutral' or s == 0.0:
        name, s = 'neutral', 0.0
    p = {'name': name, 'strength': s, 'jaw': round(float(expr.get('jaw', 0.0)), 4),
         'blink': round(float(expr.get('blink', 0.0)), 4),
         'gaze_yaw_deg': round(float(expr.get('gaze_yaw_deg', 0.0)), 4),
         'gaze_pitch_deg': round(float(expr.get('gaze_pitch_deg', 0.0)), 4)}
    for k in ('strength', 'jaw', 'blink'):
        if not 0.0 <= p[k] <= 1.0:
            raise ExprError(f'expression {k} {p[k]}: 0..1')
    if p['name'] == 'neutral' and not any(p[k] for k in ('jaw', 'blink', 'gaze_yaw_deg', 'gaze_pitch_deg')):
        return None
    return p


def pose_key(pose):
    return None if pose is None else hashlib.sha256(json.dumps(pose, sort_keys=True, separators=(',', ':'))
                                                    .encode()).hexdigest()


class Basis:
    def __init__(self, folder, patch_weights, preset_names=None):
        """folder: the basis folder; patch_weights: <mh_lib>/patch_weights.npz; preset_names: the face model's preset
        short names in its order (checked against the basis when given)."""
        with open(os.path.join(folder, 'meta.json')) as f:
            self.meta = json.load(f)
        if self.meta.get('version') != VERSION or self.meta.get('table') != T.VERSION:
            raise ExprError('the expression basis is not this code\'s version')
        self.rows = {n: i for i, n in enumerate(self.meta['rows'])}
        if [n for n, _ in T.rows()] != self.meta['rows']:
            raise ExprError('the expression basis rows are not the table\'s')
        if preset_names is not None and list(preset_names) != list(self.meta['presets']):
            raise ExprError('the expression basis presets are not the face model\'s, in its order')
        self.D = np.load(os.path.join(folder, 'deltas.npy'), mmap_mode='r')
        if self.D.shape != (len(self.rows), len(self.meta['presets']), NV, 3) or self.D.dtype != np.int16:
            raise ExprError('deltas.npy is not int16 [rows, presets, 33845, 3]')
        with np.load(patch_weights, allow_pickle=False) as z:
            self.PW = np.asarray(z['W'], np.float64)                              # [NV, 22]
        self.group_of_patch = np.zeros(22, int)
        for g, ps in enumerate(GROUPS):
            for p in ps:
                self.group_of_patch[p] = g
        self.step = float(self.meta['step_cm'])
        self._A = (None, None)

    def vertex_weights(self, Wg):
        """[15, presets] group weights -> A [NV, presets] (rule pr's per-vertex anchor weights)."""
        Wg = np.asarray(Wg, np.float64)
        key = hashlib.sha256(np.ascontiguousarray(Wg).tobytes()).hexdigest()
        if self._A[0] != key:
            self._A = (key, self.PW @ Wg[self.group_of_patch])
        return self._A[1]

    def row_terms(self, pose):
        """[(row index, weight)] of a canonical pose (pose_of)."""
        out = []

        def dial(prefix, value, knots):
            for i, w in T.knot_mix(value, knots):
                out.append((self.rows[f'{prefix}@{knots[i]}'], w))
        own = {}
        if pose['name'] != 'neutral':
            dial(pose['name'], pose['strength'], T.KNOTS)
            own = T.EXPRESSIONS[pose['name']]
        # the jaw and blink dials come on top of what the expression itself opens or closes, up to the rig's own end
        # (control 1): a laugh's own jaw opening or lid closing takes its share of the dial's travel
        s = pose['strength']
        dial('jaw', min(pose['jaw'], 1.0 - s * own.get('jawOpen', 0.0)), T.KNOTS)
        dial('blink', min(pose['blink'], 1.0 - s * max(own.get('eyeBlinkL', 0.0), own.get('eyeBlinkR', 0.0))), T.KNOTS)
        g = self.meta['gaze_deg']
        for value, pos, neg in ((pose['gaze_yaw_deg'], 'left', 'right'), (pose['gaze_pitch_deg'], 'up', 'down')):
            if value:
                d = pos if value > 0 else neg
                c = min(abs(value) / float(g[d]), 1.0)
                dial(f'gaze_{d}', c, T.GAZE_KNOTS)
        return out

    def masks(self, pose):
        """{weight name: 0..1}: the rig's animated-map weights of a canonical pose (prim/skin_anim's skin maps), the
        rows' recorded weights (meta 'masks': RigLogic's output at each table row) mixed as the movement is. The
        weights follow the controls alone, so one rig's serve every face. {} for None."""
        if pose is None:
            return {}
        names = self.meta['rows']
        acc = {}
        for r, w in self.row_terms(pose):
            for k, v in sorted((self.meta.get('masks') or {}).get(names[r], {}).items()):
                acc[k] = acc.get(k, 0.0) + w * float(v)
        return {k: round(min(max(v, 0.0), 1.0), 4) for k, v in sorted(acc.items()) if v >= 0.004}

    def move(self, Wg, pose):
        """The pose's movement of every vertex, float64 [NV, 3] DNA cm."""
        A = self.vertex_weights(Wg)
        out = np.zeros((NV, 3), np.float64)
        for r, w in self.row_terms(pose):          # plain elementwise sums in a fixed order (no BLAS: the same
            k = w * self.step                       # bytes on every machine)
            for a in range(A.shape[1]):
                out += (k * A[:, a, None]) * np.asarray(self.D[r, a], np.float64)
        return out

    def posed(self, Wg, rest, pose):
        """float32 [NV, 3]: the rest (float32 DNA cm) moved by the pose."""
        if pose is None:
            return np.ascontiguousarray(rest, '<f4')
        return np.ascontiguousarray(np.asarray(rest, np.float64) + self.move(Wg, pose), '<f4')
