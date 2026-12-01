"""Identity faces, sampler v2: v1's draw with REGION-RELATIVE placement. chargen mh_trial, 2026-11-12.
Pure Python (no numpy): runs on the box and in the stub tests.

  python3 -I identity_spec_v2.py --presets <lib>/presets/preset_coeffs.json --pool pool.json \
          --table <lib_v2>/placement_table_v2.json --out <lib_v2>/identities [--levels L0,L1,L2,L3] [--first 1] [--count 200]
  python3 -I identity_spec_v2.py --presets ... --pool ... --table ... --out ... --verify

Why (review A of 12 Nov 2026, M1 / M3). In v1 (identity_spec.py) each patch group may take its own preset mix, and a
patch's mix also sets its TRANSLATION. Over the presets the patch translations differ mostly by one offset of the whole
face (SD about 6 mm up and down, 5 mm front and back, 33 mm range, against 0.7-2.6 mm for one patch relative to the
others), so a group mixed from other presets than its neighbours is placed up to 2-3 cm away from them: eyes at or above
the nasion, brows below the upper lid.

Sampler v2
  draw    person k, the base mix, the per-group mixes and the weight noise are v1's, bit for bit: v1's random streams
          (keyed 'identity_v1') and v1's construction of the weights. v1 and v2 of person k differ ONLY in placement.
  shape   every patch keeps v1's coefficients, rotation and scale: the mix of its group's weights (`patch_weights`).
  place   each group g (a mirrored pair moves as one) gets ONE translation delta_g, added to the translation of each of
          its patches, so that the group's ANCHOR equals the same group's anchor in the person's base face (L0; the
          `placement weights` are the base mix). The anchor of g in a face:
              sum_{p in g} sum_{v in S_p} own_p(v)  /  sum_{p in g} sum_{v in S_p} Dtr[v, p]
          S_p = the head-skin vertices patch p reaches (presets model pidx_p, head mesh only); own_p(v) = Dtr[v, p] t_p +
          M(q_p) L_p[v], patch p's own part of vertex v in the presets model (L_p = sum_j w_pj Z_pj; M = Epic's matrix of
          the raw quaternion; Dtr = the translation field, cm of mesh per cm of state). With the placement table
          (placement_table.py: A_p = sum_{v in S_p} Dtr[v, p], z_pj = sum_{v in S_p} Z_pj[v]):
              anchor_g = sum_p (A_p t_p + M(q_p) sum_j w_pj z_pj) / sum_p A_p
              delta_g  = anchor_g(base face) - anchor_g(v1 face),     t_p(v2) = t_p(v1) + delta_g   (p in g)
          Adding delta to t_p moves own_p(v) by Dtr[v, p] delta, so the v2 anchor equals the base anchor exactly.
          A group whose weights equal the placement weights (every group at L0; at L1 the groups without their own mix)
          and patch 19 (the anchor patch, always the base mix) are not touched, so v2's L0 is v1's L0 exactly.
  why translation only (measured on the presets, WP4 explore/ex2): a group's best rigid fit onto another preset's
          group turns it 0.3-0.7 deg (p50; 1.8 deg p95) but shifts it 2-10 mm (25 mm p95). Turning a patch would also
          turn its rig's blend-shape directions, and the presets model's rotation lever arms are not reliable; a
          translation moves the head mesh exactly by Dtr (probe check 0.0007 mm).
  head skin anchor: the skin is what joins a region to its neighbours; eyeballs, teeth, lashes and the other inner
          meshes ride with their region's skin as part of its shape.
  guards  an attempt is accepted when v1's state of it passes v1's guards (layout, finite, near_preset) AND the v2
          state passes the same guards; a v2-only refusal is counted as 'v2_<guard>' and the next attempt is drawn
          (then person k is no longer v1's person k at that level: listed in identity_index.json, 'diverged').

State (<level>/<id>/state.json): v1's fields, `patch_weights` = the SHAPE weights per group (as in v1; the rig recipe
finds them again from the coefficients), version 'identity_v2', draw_version 'identity_v1', and `placement`:
  rule, placement_weights (the base mix, preset short names), table_sha256, delta_cm {group: [dx, dy, dz]} (state cm;
  zeros for untouched groups), groups_placed, v1_coeffs_sha256 (v1's state of the same draw).
The coefficients are the mix of patch_weights EXCEPT the translation entries of the placed groups. So:
  - identity_spec.py --verify and face_model.py's check_mix refuse v2 states (on purpose: they would be read as v1);
  - e2lib.Model.rest(weights) and anything else that rebuilds a face from its weights alone gives v1's placement;
  - rest mesh: identity_v2_rest.py (the presets model with the state's own translations);
  - rig: the unchanged recipe (run_identity_rigs.sh rule pr, --entries coef: the coefficient mixes are the shape
    weights, residual 0); joint rest positions come from the joint model on the v2 rest mesh (local vertex mixes, so
    they move with their region); blend-shape deltas, skin weights and joint behaviour do not depend on a translation.
`--verify` rebuilds every v2 state from patch_weights, placement_weights and the table, entry by entry, and recomputes
every delta. For the agent's mix_region: region_delta() / apply_delta() (below) place one region's new mix relative to
the face's weights before the mix.

Arithmetic (found 12 Nov 2026). Python 3.12 made the builtin sum() of floats compensated (Neumaier). The v1 library
(lib_2026-11-10) was drawn with the old left-to-right sum: under Python 3.12 / 3.13, identity_spec.py draws other
weights for most persons (140 of 172 faces checked; exact_weights / exactify accept a draw on sum(w) == 1.0), while its
--verify still passes (it rebuilds from the stored weights; differences up to 1.1e-13). With lr_sum (the old sum) in
identity_spec and anchors_spec, the same check gives all 172 faces bit for bit. So everything here that runs v1 code
does so inside v1_arithmetic(), and v2's own sums are explicit left-to-right loops: v2 draws v1's library persons and
rebuilds its states exactly on any Python 3.
"""
import argparse
import contextlib
import functools
import hashlib
import json
import math
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anchors_spec as AS  # noqa: E402
import identity_spec as IS  # noqa: E402

VERSION = 'identity_v2'
DRAW_VERSION = IS.VERSION                  # the random streams and weights of v1: same persons
RULE = 'group_anchor_translation_v1'
TABLE_KIND = 'chargen placement table v1'
QUAT_AT, TRANS_AT = 1, 5                   # in a patch block: scale 1, quaternion x, y, z, w, translation 3, count, coefficients


# --------------------------------------------------------------------------------------------- v1's arithmetic
def lr_sum(xs, start=0):
    """sum() as Python had it before 3.12: plain left-to-right addition."""
    acc = start
    for x in xs:
        acc = acc + x
    return acc


_NONE = object()
_V1_LOCK = threading.RLock()               # held for the whole of an outermost v1_arithmetic context
_V1_STATE = {'depth': 0, 'saved': None}


@contextlib.contextmanager
def v1_arithmetic():
    """Run identity_spec / anchors_spec with lr_sum in place of the builtin sum (their module globals; restored when the
    outermost context exits). Threads: the swap is process-wide, so one re-entrant lock is held for the whole context:
    contexts in different threads never overlap (a second thread waits), and nested contexts in one thread swap once.
    identity_spec / anchors_spec code that another thread runs OUTSIDE any context while a context is open still sees
    lr_sum: run all v1 code inside this context (everything in this module does)."""
    with _V1_LOCK:
        if _V1_STATE['depth'] == 0:
            _V1_STATE['saved'] = [(m, m.__dict__.get('sum', _NONE)) for m in (IS, AS)]
            for m, _ in _V1_STATE['saved']:
                m.sum = lr_sum
        _V1_STATE['depth'] += 1
        try:
            yield
        finally:
            _V1_STATE['depth'] -= 1
            if _V1_STATE['depth'] == 0:
                for m, s in _V1_STATE['saved']:
                    if s is _NONE:
                        del m.sum
                    else:
                        m.sum = s
                _V1_STATE['saved'] = None


def v1_math(fn):
    """Decorator: fn runs inside v1_arithmetic()."""
    @functools.wraps(fn)
    def run(*a, **k):
        with v1_arithmetic():
            return fn(*a, **k)
    return run


# --------------------------------------------------------------------------------------------- the placement table
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def short(name):
    return str(name).split('/')[-1]


def load_table(path, presets=None):
    """The placement table (placement_table.py make): {'kind', 'n_patches', 'A': [P], 'z': {preset short name: [P x [x, y, z]]},
    ...}. With presets, every preset must be in it. Adds 'sha256' (of the file)."""
    with open(path) as fh:                 # closed at once (no ResourceWarning)
        T = json.load(fh)
    if T.get('kind') != TABLE_KIND:
        raise RuntimeError(f'{path}: not a placement table ({T.get("kind")!r})')
    P = int(T['n_patches'])
    if len(T['A']) != P or any(len(v) != P or any(len(c) != 3 for c in v) for v in T['z'].values()):
        raise RuntimeError(f'{path}: A or z do not have {P} patches of 3 numbers')
    if presets is not None:
        miss = sorted({short(p) for p in presets} - set(T['z']))
        if miss:
            raise RuntimeError(f'{path}: presets missing from the table: {miss}')
    T['sha256'] = file_sha256(path)
    return T


def rot_raw(x, y, z, w):
    """Epic's matrix of the quaternion AS IT STANDS (not normalised): face_model.rot_matrix."""
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def patch_sum(table, p, block, wd):
    """Patch p's own part of its head-skin support, summed (cm x vertices): A_p t_p + M(q_p) sum_j w_j z_pj.
    block = the patch's state entries [scale, x, y, z, w, tx, ty, tz, N, ...]; wd = {preset short name: weight} of the
    patch's local shape (the weights its coefficients are the mix of)."""
    x, y, z, w = (float(c) for c in block[QUAT_AT:QUAT_AT + 4])
    t = [float(c) for c in block[TRANS_AT:TRANS_AT + 3]]
    R = rot_raw(x, y, z, w)
    zm = [0.0, 0.0, 0.0]
    for n in sorted(wd):
        zp = table['z'][n][p]
        for i in range(3):
            zm[i] += wd[n] * zp[i]
    A = float(table['A'][p])
    return [A * t[i] + R[i][0] * zm[0] + R[i][1] * zm[1] + R[i][2] * zm[2] for i in range(3)]


def group_anchor(table, patches, state, blocks, wd):
    """The anchor of the group `patches` in the face `state` whose group weights are wd (short names): cm."""
    num, den = [0.0, 0.0, 0.0], 0.0
    for p in patches:
        s0, s1 = blocks[p]
        s = patch_sum(table, p, state[s0:s1], wd)
        for i in range(3):
            num[i] += s[i]
        den += float(table['A'][p])
    if not den > 0.0:
        raise RuntimeError(f'group {patches}: no translation field on its support')
    return [num[i] / den for i in range(3)]


def region_delta(table, patches, shape_state, shape_w, place_state, place_w, blocks):
    """THE placement function: the common translation (state cm) that puts the group `patches` of `shape_state` (local
    shapes mixed with shape_w) where the same group sits in `place_state` (mixed with place_w). Weights: {preset short
    name: weight}. Add it to the translation of every patch of the group with apply_delta. For the agent's mix_region:
    shape = the face with the region's new mix, place = the face before the mix (the region keeps its place)."""
    a = group_anchor(table, patches, place_state, blocks, place_w)
    b = group_anchor(table, patches, shape_state, blocks, shape_w)
    return [a[i] - b[i] for i in range(3)]


def apply_delta(state, blocks, patches, delta):
    """In place: translation of every patch of the group += delta (state cm)."""
    for p in patches:
        s0 = blocks[p][0]
        for i in range(3):
            state[s0 + TRANS_AT + i] = state[s0 + TRANS_AT + i] + delta[i]
    return state


def gkey(g):
    return '+'.join(str(x) for x in g)


def coeffs_sha256(v):
    return hashlib.sha256(json.dumps([float(x) for x in v]).encode()).hexdigest()


# --------------------------------------------------------------------------------------------- the draw
class Sampler2(IS.Sampler):
    """v1's Sampler (its person, patch_mixes, noise_dirs, build and check, unchanged) plus the v2 placement. The public
    methods run inside v1_arithmetic(); call v1's inherited methods directly only inside it."""

    @v1_math
    def __init__(self, presets, pool_names, table, seed=IS.SEED, pairs=IS.PAIRS):
        super().__init__(presets, pool_names, seed, pairs)
        self.table = table
        if int(table['n_patches']) != len(self.blocks):
            raise RuntimeError(f"placement table has {table['n_patches']} patches, the presets {len(self.blocks)}")
        miss = sorted({short(p) for p in presets} - set(table['z']))
        if miss:
            raise RuntimeError(f'presets missing from the placement table: {miss}')

    def place(self, v1_state, used, base_state, base_w):
        """v2 state of a v1 draw: (state, {group key: delta}, [placed group keys]). used = v1's build weights per group
        key (full preset names); base_state / base_w = the person's L0 state and base mix (full names)."""
        v = list(v1_state)
        deltas, placed = {}, []
        bw = {short(p): x for p, x in base_w.items()}
        for g in self.groups:
            key = gkey(g)
            wd = used[key]
            if wd == base_w:
                deltas[key] = [0.0, 0.0, 0.0]
                continue
            d = region_delta(self.table, g, v1_state, {short(p): x for p, x in wd.items()}, base_state, bw, self.blocks)
            apply_delta(v, self.blocks, g, d)
            deltas[key] = d
            placed.append(key)
        return v, deltas, placed

    @v1_math
    def face2(self, level, k, base, v, used, attempts, pmix, deltas, placed, v1_state):
        near = IS.nearest_preset(v, self.presets, self.scale)
        w_all = [x for wd in used.values() for x in wd.values()]
        groups_new = [] if pmix is None else [gkey(g) for g in self.groups if pmix.get(g) is not None]
        return {'id': f'{level}_{k:04d}', 'version': VERSION, 'draw_version': DRAW_VERSION, 'level': level, 'k': k, 'seed': self.seed,
                'base': {'presets': [short(p) for p in base['presets']], 'weights': base['weights']},
                'groups_with_own_mix': groups_new,
                'patch_mixes': None if pmix is None else {gkey(g): (None if m is None else {
                    'presets': [short(p) for p in m['presets']], 'weights': m['weights'], 'share': m['share'],
                    'mix': {short(p): x for p, x in m['mix'].items()}}) for g, m in pmix.items()},
                'noise_sigma': IS.NOISE[level], 'attempts': dict(attempts),
                'patch_weights': {g: {short(p): x for p, x in sorted(wd.items())} for g, wd in used.items()},
                'placement': {'rule': RULE, 'placement_weights': {short(p): x for p, x in sorted(zip(base['presets'], base['weights']))},
                              'table_sha256': self.table.get('sha256'), 'delta_cm': deltas, 'groups_placed': placed,
                              'max_abs_delta_mm': round(10.0 * max([abs(c) for d in deltas.values() for c in d] or [0.0]), 4),
                              'v1_coeffs_sha256': coeffs_sha256(v1_state)},
                'weights_min': round(min(w_all), 4), 'weights_max': round(max(w_all), 4),
                'nearest_preset': short(near[1]), 'nearest_preset_in_preset_distances': near[0],
                'n_patches': len(self.blocks), 'n_entries': len(v), 'coeffs': v}

    @v1_math
    def accept(self, v1_state, used, base_state, base_w):
        """(v2 state, deltas, placed, None) or (None, None, None, why)."""
        why = self.check(v1_state)
        if why is not None:
            return None, None, None, why
        v, deltas, placed = self.place(v1_state, used, base_state, base_w)
        why = self.check(v)
        return (v, deltas, placed, None) if why is None else (None, None, None, 'v2_' + why)

    @v1_math
    def ladder(self, k):
        """Person k at L0-L3 (v1's draw, v2's placement): ({level: face}, {level: {refusal: count}})."""
        out, refused, att = {}, {lv: {} for lv in IS.LADDER}, {}
        zero = {gkey(g): [0.0, 0.0, 0.0] for g in self.groups}
        for a in range(1, IS.MAX_TRIES + 1):                         # L0: the base (no placement: it IS the placement)
            base = self.person(k, a)
            v, used = self.build(base, None, None, 0.0)
            why = self.check(v)
            if why is None:
                att['base'] = a
                base_state, base_w = v, dict(zip(base['presets'], base['weights']))
                out['L0'] = self.face2('L0', k, base, v, used, att, None, dict(zero), [], v)
                break
            refused['L0'][why] = refused['L0'].get(why, 0) + 1
        else:
            raise RuntimeError(f'person {k}: no base in {IS.MAX_TRIES} draws')
        for a in range(1, IS.MAX_TRIES + 1):                         # L1: + per-group mixes
            pmix, _s = self.patch_mixes(k, a, base)
            v1, used = self.build(base, pmix, None, 0.0)
            v, deltas, placed, why = self.accept(v1, used, base_state, base_w)
            if why is None:
                att['patch'] = a
                out['L1'] = self.face2('L1', k, base, v, used, att, pmix, deltas, placed, v1)
                break
            refused['L1'][why] = refused['L1'].get(why, 0) + 1
        else:
            raise RuntimeError(f'person {k}: no patch mixes in {IS.MAX_TRIES} draws')
        for level in ('L2', 'L3'):                                   # + weight noise
            for a in range(1, IS.MAX_TRIES + 1):
                ndir, _s = self.noise_dirs(k, a, base)
                v1, used = self.build(base, pmix, ndir, IS.NOISE[level])
                v, deltas, placed, why = self.accept(v1, used, base_state, base_w)
                if why is None:
                    out[level] = self.face2(level, k, base, v, used, dict(att, noise=a), pmix, deltas, placed, v1)
                    break
                refused[level][why] = refused[level].get(why, 0) + 1
            else:
                raise RuntimeError(f'person {k}: no {level} noise in {IS.MAX_TRIES} draws')
        return out, refused


# --------------------------------------------------------------------------------------------- rebuild, verify
@v1_math
def base_state_of(face, presets):
    """The person's base face (L0) from the placement weights: every patch mixed with the base mix."""
    pw = face['placement']['placement_weights']
    keys = list(face['patch_weights'])
    return IS.rebuild({'id': face.get('id'), 'n_patches': face['n_patches'], 'patch_weights': {g: dict(pw) for g in keys}}, presets)


@v1_math
def rebuild2(face, presets, table=None):
    """A v2 state from its weights: v1's rebuild of patch_weights, then each group's translation + delta_cm (the stored
    deltas; with `table`, the deltas are computed again and returned too). Returns (state, recomputed deltas or None)."""
    names, blocks = AS.check_presets(presets)
    v = IS.rebuild(face, presets)
    pl = face['placement']
    recomputed = None
    if table is not None:
        recomputed = {}
        base = base_state_of(face, presets)
        shape = list(v)
        for key in pl['delta_cm']:
            g = tuple(int(x) for x in key.split('+'))
            if key in pl['groups_placed']:
                recomputed[key] = region_delta(table, g, shape, face['patch_weights'][key], base, pl['placement_weights'], blocks)
            else:
                recomputed[key] = [0.0, 0.0, 0.0]
    for key in pl['groups_placed']:
        apply_delta(v, blocks, tuple(int(x) for x in key.split('+')), pl['delta_cm'][key])
    return v, recomputed


@v1_math
def verify2(out, presets, table, levels):
    """Every v2 state on disk again from its weights, placement weights and the table: per level the number of faces,
    the largest difference to the stored state, the largest difference of a recomputed delta, wrong versions or tables,
    groups placed although their weights equal the placement weights (or not placed although they differ)."""
    names, blocks = AS.check_presets(presets)
    rep = {}
    for lv in [x for x in levels if x in IS.LADDER]:
        d = os.path.join(out, lv)
        n, worst, worst_d, bad_version, bad_table, bad_rule, exact = 0, 0.0, 0.0, 0, 0, 0, True
        for cid in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            f = os.path.join(d, cid, 'state.json')
            if not os.path.exists(f):
                continue
            face = json.load(open(f))
            n += 1
            if face.get('version') != VERSION or face.get('draw_version') != DRAW_VERSION or face['placement'].get('rule') != RULE:
                bad_version += 1
                continue
            bad_table += face['placement'].get('table_sha256') != table.get('sha256')
            v, rec = rebuild2(face, presets, table)
            worst = max(worst, max(abs(x - y) for x, y in zip(v, face['coeffs'])))
            pl = face['placement']
            worst_d = max(worst_d, max(abs(a - b) for key in pl['delta_cm'] for a, b in zip(rec[key], pl['delta_cm'][key])))
            pw = pl['placement_weights']
            for key, wd in face['patch_weights'].items():
                if key == '19':
                    bad_rule += wd != pw
                    continue
                bad_rule += (key in pl['groups_placed']) == (wd == pw)
            exact &= all(math.fsum(wd.values()) == 1.0 for wd in face['patch_weights'].values()) and math.fsum(pw.values()) == 1.0
        rep[lv] = {'faces': n, 'largest_difference_to_the_stored_state': worst, 'largest_difference_of_a_recomputed_delta_cm': worst_d,
                   'wrong_version_or_rule': bad_version, 'other_table': bad_table, 'placed_flag_wrong': bad_rule, 'weights_sum_to_exactly_1': exact}
    return rep


def label_of(f):
    lab = IS.label_of(f)
    lab.update(version=f.get('version'), groups_placed=f['placement']['groups_placed'], max_abs_delta_mm=f['placement']['max_abs_delta_mm'])
    return lab


@v1_math
def main(argv=None):
    ap = argparse.ArgumentParser(prog='identity_spec_v2.py')
    ap.add_argument('--presets', required=True, help='{preset path: [face state]} as written by mh_library --mode presets')
    ap.add_argument('--pool', required=True, help='a JSON list of the preset names the draw may use')
    ap.add_argument('--table', required=True, help='placement_table_v2.json (placement_table.py make)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--levels', default='L0,L1,L2,L3')
    ap.add_argument('--first', type=int, default=1)
    ap.add_argument('--count', type=int, default=200)
    ap.add_argument('--seed', type=int, default=IS.SEED)
    ap.add_argument('--verify', action='store_true', help='draw nothing: rebuild every v2 state on disk from its weights and the table')
    a = ap.parse_args(argv)
    presets = json.load(open(a.presets))
    table = load_table(a.table, presets)
    levels = [x for x in a.levels.split(',') if x]
    bad = [lv for lv in levels if lv not in IS.LADDER]
    if bad:
        raise SystemExit(f'sampler v2 draws L0-L3 only (asked for {bad}); PR and L4 stay with identity_spec.py')
    if a.verify:
        rep = verify2(a.out, presets, table, levels)
        print('@@IDENTITY_V2_VERIFY@@', json.dumps(rep))
        return rep
    pool_names = IS.load_pool(a.pool)
    os.makedirs(a.out, exist_ok=True)
    idx_f = os.path.join(a.out, 'identity_index.json')
    idx = json.load(open(idx_f)) if os.path.exists(idx_f) else {'version': VERSION, 'draw_version': DRAW_VERSION, 'levels': {}}
    labels = {lv: {} for lv in levels}
    res = {lv: {'written': 0, 'kept': 0, 'relabelled': 0} for lv in levels}
    S = Sampler2(presets, pool_names, table, a.seed)
    tot = {lv: {} for lv in IS.LADDER}
    diverged = {lv: [] for lv in IS.LADDER}
    for k in range(a.first, a.first + a.count):
        faces, refused = S.ladder(k)
        for lv in IS.LADDER:
            for why, n in refused[lv].items():
                tot[lv][why] = tot[lv].get(why, 0) + n
                if why.startswith('v2_'):
                    diverged[lv].append(k)
            if lv in levels:
                res[lv][IS.write_face(a.out, faces[lv])] += 1
                labels[lv][faces[lv]['id']] = label_of(faces[lv])
    for lv in IS.LADDER:
        if lv in levels:
            e = idx['levels'].setdefault(lv, {'runs': []})
            n_ref = sum(tot[lv].values())
            e['runs'] = [r for r in e['runs'] if (r.get('first'), r.get('count'), r.get('seed')) != (a.first, a.count, a.seed)]
            e['runs'].append({'first': a.first, 'count': a.count, 'seed': a.seed, 'refused': tot[lv], 'refused_draws': n_ref,
                              'share_refused': round(n_ref / (a.count + n_ref), 4), 'diverged_from_v1': sorted(set(diverged[lv]))})
    idx.update(pool=[short(p) for p in S.pool], groups=[gkey(g) for g in S.groups],
               preset_to_preset_distance=round(S.scale, 4), min_preset_dist=IS.MIN_PRESET_DIST, placement_rule=RULE,
               placement_table_sha256=table['sha256'],
               settings={'base_n': IS.BASE_N, 'patch_n': IS.PATCH_N, 'p_patch': IS.P_PATCH,
                         'p_replace': IS.P_REPLACE, 'blend_share': IS.BLEND_T, 'noise_sigma': IS.NOISE})
    for lv in levels:
        lf = os.path.join(a.out, lv, 'labels.json')
        old = json.load(open(lf)) if os.path.exists(lf) else {}
        old.update(labels[lv])
        os.makedirs(os.path.join(a.out, lv), exist_ok=True)
        json.dump(old, open(lf + '.tmp', 'w'), indent=1)
        os.replace(lf + '.tmp', lf)
    json.dump(idx, open(idx_f + '.tmp', 'w'), indent=1)
    os.replace(idx_f + '.tmp', idx_f)
    print('@@IDENTITY_SPEC_V2@@', json.dumps(res), 'refused:', json.dumps({lv: tot[lv] for lv in levels}),
          'diverged from v1:', json.dumps({lv: sorted(set(diverged[lv])) for lv in levels}), '->', a.out)
    return res


if __name__ == '__main__':
    main()
    sys.exit(0)
