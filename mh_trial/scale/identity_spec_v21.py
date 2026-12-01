"""Identity faces, sampler v2.1: v2 plus ONE joint proportion offset per person. chargen mh_trial, 2026-11-12.
Pure Python (no numpy): runs on the box and in the stub tests. The mesh guards are numpy (mesh_guard_v21.py) and come in
as a callable; without one, only v1's guards apply.

  python3 -I identity_spec_v21.py --presets <lib>/presets/preset_coeffs.json --pool pool.json \
          --table <lib_v2>/placement_table_v2.json --out <lib_v21>/s075/identities --verify
  python3 -I identity_spec_v21.py --presets ... --pool ... --table ... --basis-out <lib_v21>/offset_basis.json
  (the library itself is built with the guards by identity_v21_build.py)

Why (review A of WP4 v2). v2 puts every region at the base face's anchors, so the proportions
between regions come only from the base mix, an average of 3-5 presets: the cross-group spread of v2 is 62 % of the
presets', the same as L0, and the median cross-group span ratio 0.63-0.70. Per-region placement noise brings the
impossible faces back (review A's what-if A). What-if B, adopted here: ONE offset per person that moves all 14 group
anchors together, drawn with the presets' own correlations, applied at L0 and inherited by L1-L3.

The offset of person k (the same at every level)
  basis   for each preset j of the sampler's one pool (the 28 free presets of the pool file), X_j = the anchors
          of the 14 groups (identity_spec_v2.group_anchor, the preset on its own) minus the preset's centre c_j = (sum of
          patch_sum over all 22 patches) / (sum of A_p), the translation-field-weighted mean of its head skin; Xc_j = X_j
          minus the mean over the 28. A [28 x 42] matrix, cm: how the presets' regions sit relative to their own face.
  draw    z = 28 values random.Random(stream).gauss(0, 1), stream = int(sha256('identity_v21:<seed>:<k>:offset:<attempt>')
          [:16], 16), a new stream (v1's streams are keyed 'identity_v1': the draw of the person does not change). A z with
          |z|^2 > 41.337 (the chi-square 0.95 quantile for 28 degrees of freedom) is drawn again from the same stream
          (counted: chi2_rejections).
          o = s * (sum_j z_j Xc_j) / sqrt(27): Gaussian with s^2 x the presets' covariance of relative anchors, truncated;
          it lies in the presets' span. s is fixed per library (0.5, 0.75 or 1.0; PREREG_WP4_v21.md picks one).
  apply   every patch p of group g: t_p += o_g (patch 19, the anchor patch, never). L0: on v1's L0 (= v2's L0); L1-L3: on
          v2's face of the same level. So v2.1 = v2 + Dtr x offset: each region still sits where the person's base face
          puts it, and the base face's proportions are moved, once, for the whole person.
  guards  an attempt is refused when a face of the person (L0, L1, L2, L3 for k <= 200; L2 alone for k > 200) fails v1's
          guards (layout, finite, near_preset -> 'v21_<guard>') or the mesh guard callable ('v21_mesh_<why>'; the library
          build passes mesh_guard_v21.MeshGuard). Then attempt + 1 (a new stream). After MAX_TRIES refused attempts the
          person is HELD BACK: no face of the person is written at that s.

State (<level>/<id>/state.json): v2's fields (v1's draw, v2's `placement` with its deltas), version 'identity_v21', and
  offset: rule, s, attempt, stream_seed, chi2_limit, chi2_rejections, z, z2, offset_cm {group: [dx, dy, dz]} (state cm),
          max_abs_offset_mm, basis_sha256, basis_presets, refused {why: count} (the attempts before), guard (the mesh
          guard's numbers for this face, when a guard ran)
  v2_coeffs_sha256: v2's state of the same face; coeffs = v2's coeffs with the translations of every group + o_g.
So, as for v2: identity_spec.py --verify and face_model's check_mix refuse v2.1 states; the rest mesh is the presets model
with the state's own translations (face_model.rest_from_presets(..., check_mix=False), after rebuild21); the rig is the
unchanged recipe (rule pr, --entries coef: the mixes are the shape weights) on the v2.1 rest mesh.
`--verify` rebuilds every v2.1 state: v1's rebuild of patch_weights, v2's deltas (recomputed from the table and compared),
the offset again from (seed, k, attempt, s) and the basis (z and offset compared), entry by entry.

Arithmetic: all v1 code runs inside identity_spec_v2.v1_arithmetic() (the left-to-right sum the v1 library was drawn
with); every sum here is an explicit left-to-right loop, so a state rebuilds bit for bit on any Python 3.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anchors_spec as AS  # noqa: E402
import identity_spec as IS  # noqa: E402
import identity_spec_v2 as V2  # noqa: E402

VERSION = 'identity_v21'
DRAW_VERSION = IS.VERSION
OFFSET_RULE = 'person_joint_offset_v1'
CHI2_95 = {28: 41.337}                     # chi-square 0.95 quantile by degrees of freedom (scipy chi2.ppf(0.95, 28) = 41.3371)
S_VALUES = (0.5, 0.75, 1.0)
MAX_TRIES = IS.MAX_TRIES                   # 40, as v1
LEVEL_PERSONS = {'L0': 200, 'L1': 200, 'L2': 1200, 'L3': 200}     # the v1 / v2 library: persons k = 1 .. n per level


def lr(xs):
    return V2.lr_sum(xs, 0.0)


# --------------------------------------------------------------------------------------------- the basis
@V2.v1_math
def offset_basis(presets, pool, table):
    """The presets' relative group anchors: {'presets': [28 short names], 'groups': [14 keys], 'Xc': [28 x 42] cm (rows:
    presets, columns: group-major x, y, z), 'mean': [42], 'table_sha256', 'sha256'}. pool = the sampler's pool (full preset keys)."""
    names, blocks = AS.check_presets(presets)
    members = sorted(pool)
    groups = IS.groups_of(len(blocks))
    if any(19 in g for g in groups):
        raise RuntimeError('the anchor patch is in a group')
    a_tot = lr([float(a) for a in table['A']])
    rows = []
    for n in members:
        v, w = presets[n], {V2.short(n): 1.0}
        c = [0.0, 0.0, 0.0]
        for p in range(len(blocks)):
            s0, s1 = blocks[p]
            ps = V2.patch_sum(table, p, v[s0:s1], w)
            c = [c[i] + ps[i] for i in range(3)]
        c = [c[i] / a_tot for i in range(3)]
        row = []
        for g in groups:
            a = V2.group_anchor(table, g, v, blocks, w)
            row += [a[i] - c[i] for i in range(3)]
        rows.append(row)
    n, m = len(rows), len(rows[0])
    mean = [lr([r[c] for r in rows]) / n for c in range(m)]
    xc = [[r[c] - mean[c] for c in range(m)] for r in rows]
    basis = {'presets': [V2.short(x) for x in members], 'groups': [V2.gkey(g) for g in groups], 'Xc': xc, 'mean': mean,
             'table_sha256': table.get('sha256')}
    basis['sha256'] = basis_sha256(basis)
    return basis


def basis_sha256(basis):
    return hashlib.sha256(json.dumps({k: basis[k] for k in ('presets', 'groups', 'Xc')}).encode()).hexdigest()


# --------------------------------------------------------------------------------------------- the offset
def offset_stream(seed, k, attempt):
    """The offset stream of person k, attempt a: (random.Random, its seed). New key: v1's streams are untouched."""
    s = int(hashlib.sha256(f'{VERSION}:{seed}:{k}:offset:{attempt}'.encode()).hexdigest()[:16], 16)
    return random.Random(s), s


def draw_z(seed, k, attempt, n):
    """(z [n], |z|^2, chi2_rejections, stream_seed): standard normal z, redrawn from the same stream while |z|^2 > the
    chi-square 0.95 quantile."""
    rng, s = offset_stream(seed, k, attempt)
    lim = CHI2_95[n]
    rej = 0
    while True:
        z = [rng.gauss(0.0, 1.0) for _ in range(n)]
        z2 = lr([x * x for x in z])
        if z2 <= lim:
            return z, z2, rej, s
        rej += 1
        if rej > 100000:
            raise RuntimeError('the chi-square truncation rejects every draw')


def offset_of(z, s, basis):
    """{group key: [dx, dy, dz]} state cm: s * (sum_j z_j Xc_j) / sqrt(n - 1)."""
    xc = basis['Xc']
    n, m = len(xc), len(xc[0])
    if len(z) != n:
        raise ValueError(f'z has {len(z)} values, the basis {n} presets')
    root = math.sqrt(n - 1)
    out = []
    for c in range(m):
        acc = 0.0
        for j in range(n):
            acc = acc + z[j] * xc[j][c]
        out.append(s * acc / root)
    return {g: out[3 * i:3 * i + 3] for i, g in enumerate(basis['groups'])}


def apply_offset(state, blocks, offset):
    """A new state: the translation of every patch of each group + its offset (identity_spec_v2.apply_delta)."""
    v = list(state)
    for key, o in offset.items():
        g = tuple(int(x) for x in key.split('+'))
        if 19 in g:
            raise ValueError('the anchor patch never moves')
        V2.apply_delta(v, blocks, g, o)
    return v


# --------------------------------------------------------------------------------------------- the draw
class Sampler21:
    """v2's sampler (v1's draw, v2's placement) plus the person's offset at one s. `person` takes v2's faces of a person
    (from the v2 library, or `ladder` draws them); `guard(k, {level: v2.1 state}, {level: v2 face}, sampler)` -> (ok,
    {'why': str, 'levels': {level: numbers}}) may refuse an attempt."""

    def __init__(self, presets, pool_names, table, s, seed=IS.SEED, basis=None, max_tries=MAX_TRIES):
        if not (isinstance(s, float) and s > 0.0):
            raise ValueError(f's must be a positive float, not {s!r}')
        self.S2 = V2.Sampler2(presets, pool_names, table, seed)
        self.presets, self.table, self.s, self.seed, self.max_tries = presets, table, s, seed, max_tries
        self.blocks, self.groups = self.S2.blocks, self.S2.groups
        self.basis = basis if basis is not None else offset_basis(presets, self.S2.pool, table)
        if self.basis.get('table_sha256') != table.get('sha256') or basis_sha256(self.basis) != self.basis['sha256']:
            raise RuntimeError('the offset basis was made with another placement table, or was changed')

    @V2.v1_math
    def check_all(self, cand):
        for lv in sorted(cand):
            why = self.S2.check(cand[lv])
            if why is not None:
                return f'v21_{why}'
        return None

    @V2.v1_math
    def face21(self, v2_face, v, attempt, z, z2, rej, stream_seed, offset, refused, guard_levels):
        near = IS.nearest_preset(v, self.presets, self.S2.scale)
        f = dict(v2_face)
        f.update(version=VERSION, draw_version=DRAW_VERSION, nearest_preset=V2.short(near[1]), nearest_preset_in_preset_distances=near[0])
        f['offset'] = {'rule': OFFSET_RULE, 's': self.s, 'attempt': attempt, 'stream_seed': stream_seed, 'chi2_limit': CHI2_95[len(z)],
                       'chi2_rejections': rej, 'z': z, 'z2': z2, 'offset_cm': offset,
                       'max_abs_offset_mm': round(10.0 * max(abs(c) for o in offset.values() for c in o), 4),
                       'basis_sha256': self.basis['sha256'], 'basis_presets': self.basis['presets'], 'refused': dict(refused),
                       'guard': guard_levels}
        f['v2_coeffs_sha256'] = V2.coeffs_sha256(v2_face['coeffs'])
        f['coeffs'] = v
        return f

    def person(self, k, v2_faces, guard=None):
        """({level: v2.1 face}, info) for person k, or (None, info) when every attempt is refused (held back).
        info: attempt, refused {why: count}, log [{attempt, why, guard numbers}]."""
        if not v2_faces:
            raise ValueError(f'person {k}: no v2 faces')
        for lv, f in v2_faces.items():
            if f.get('k') != k or f.get('level') != lv or f.get('version') != V2.VERSION:
                raise ValueError(f'person {k}: {lv} is not a v2 face of this person')
        refused, log = {}, []
        n = len(self.basis['Xc'])
        for a in range(1, self.max_tries + 1):
            z, z2, rej, ss = draw_z(self.seed, k, a, n)
            o = offset_of(z, self.s, self.basis)
            cand = {lv: apply_offset(f['coeffs'], self.blocks, o) for lv, f in v2_faces.items()}
            why, info = self.check_all(cand), None
            if why is None and guard is not None:
                ok, info = guard(k, cand, v2_faces, self)
                if not ok:
                    why = 'v21_mesh_' + info['why']
            if why is None:
                lv_info = (info or {}).get('levels') or {}
                faces = {lv: self.face21(v2_faces[lv], cand[lv], a, z, z2, rej, ss, o, refused, lv_info.get(lv)) for lv in sorted(cand)}
                return faces, {'attempt': a, 'refused': refused, 'log': log, 'held_back': False}
            refused[why] = refused.get(why, 0) + 1
            log.append({'attempt': a, 'why': why, 'z2': z2, 'max_abs_offset_mm': round(10.0 * max(abs(c) for x in o.values() for c in x), 4),
                        'guard': (info or {}).get('levels')})
        return None, {'attempt': None, 'refused': refused, 'log': log, 'held_back': True}

    def ladder(self, k, guard=None):
        """Person k at L0-L3 from scratch: v2's ladder, then the offset. ({level: face} or None, info, v2 refusals)."""
        faces2, refused2 = self.S2.ladder(k)
        faces, info = self.person(k, faces2, guard)
        return faces, info, refused2


# --------------------------------------------------------------------------------------------- rebuild, verify
@V2.v1_math
def rebuild21(face, presets, table, basis):
    """A v2.1 state from its weights: v1's rebuild, v2's stored deltas (recomputed too, with the table), the offset again
    from (seed, k, attempt, s) and the basis. Returns (state, {'deltas': recomputed v2 deltas, 'offset_same': stored z,
    |z|^2, rejections, stream seed and offset equal the recomputed ones})."""
    if face.get('version') != VERSION or face.get('draw_version') != DRAW_VERSION:
        raise ValueError(f"{face.get('id')}: version {face.get('version')!r} / {face.get('draw_version')!r} is not {VERSION} / {DRAW_VERSION}")
    off = face['offset']
    if off.get('rule') != OFFSET_RULE or off.get('basis_sha256') != basis['sha256'] or off.get('basis_presets') != basis['presets']:
        raise ValueError(f"{face.get('id')}: another offset rule or basis")
    names, blocks = AS.check_presets(presets)
    v, rec = V2.rebuild2(face, presets, table)
    z, z2, rej, ss = draw_z(face['seed'], face['k'], off['attempt'], len(basis['Xc']))
    o = offset_of(z, off['s'], basis)
    same = z == off['z'] and z2 == off['z2'] and rej == off['chi2_rejections'] and ss == off['stream_seed'] and o == off['offset_cm']
    return apply_offset(v, blocks, o), {'deltas': rec, 'offset_same': same}


@V2.v1_math
def verify21(out, presets, table, basis, levels):
    """Every v2.1 state on disk again: per level the number of faces, the largest difference to the stored state, the
    largest difference of a recomputed v2 delta, offsets that differ, wrong versions / tables / s, v2 groups placed
    against the rule, and whether every weight set sums to exactly 1."""
    names, blocks = AS.check_presets(presets)
    rep = {}
    for lv in [x for x in levels if x in IS.LADDER]:
        d = os.path.join(out, lv)
        n, worst, worst_d, off_bad, bad_version, bad_table, bad_rule, exact, s_set = 0, 0.0, 0.0, 0, 0, 0, 0, True, set()
        for cid in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            f = os.path.join(d, cid, 'state.json')
            if not os.path.exists(f):
                continue
            face = json.load(open(f))
            n += 1
            try:
                v, info = rebuild21(face, presets, table, basis)
            except ValueError:
                bad_version += 1
                continue
            pl = face['placement']
            if pl.get('rule') != V2.RULE:
                bad_version += 1
                continue
            bad_table += pl.get('table_sha256') != table.get('sha256')
            worst = max(worst, max(abs(x - y) for x, y in zip(v, face['coeffs'])))
            rec = info['deltas']
            worst_d = max(worst_d, max(abs(a - b) for key in pl['delta_cm'] for a, b in zip(rec[key], pl['delta_cm'][key])))
            off_bad += not info['offset_same']
            s_set.add(face['offset']['s'])
            pw = pl['placement_weights']
            for key, wd in face['patch_weights'].items():
                if key == '19':
                    bad_rule += wd != pw
                    continue
                bad_rule += (key in pl['groups_placed']) == (wd == pw)
            exact &= all(math.fsum(wd.values()) == 1.0 for wd in face['patch_weights'].values()) and math.fsum(pw.values()) == 1.0
        rep[lv] = {'faces': n, 'largest_difference_to_the_stored_state': worst, 'largest_difference_of_a_recomputed_delta_cm': worst_d,
                   'offset_differs': off_bad, 'wrong_version_rule_or_basis': bad_version, 'other_table': bad_table, 'placed_flag_wrong': bad_rule,
                   'weights_sum_to_exactly_1': exact, 's_values': sorted(s_set)}
    return rep


def label_of(f):
    lab = IS.label_of(f)
    lab.update(version=f.get('version'), groups_placed=f['placement']['groups_placed'], max_abs_delta_mm=f['placement']['max_abs_delta_mm'],
               s=f['offset']['s'], offset_attempt=f['offset']['attempt'], max_abs_offset_mm=f['offset']['max_abs_offset_mm'])
    return lab


def main(argv=None):
    ap = argparse.ArgumentParser(prog='identity_spec_v21.py')
    ap.add_argument('--presets', required=True)
    ap.add_argument('--pool', required=True, help='a JSON list of the preset names the draw may use')
    ap.add_argument('--table', required=True, help='placement_table_v2.json (the v2 table, unchanged)')
    ap.add_argument('--out', default='', help='an s folder\'s identities/ (for --verify)')
    ap.add_argument('--levels', default='L0,L1,L2,L3')
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--basis-out', default='', help='write the offset basis (MetaHuman-derived numbers: D: or the box only)')
    a = ap.parse_args(argv)
    presets = json.load(open(a.presets))
    table = V2.load_table(a.table, presets)
    with V2.v1_arithmetic():
        pool = IS.make_pool(presets, IS.load_pool(a.pool))
    basis = offset_basis(presets, pool, table)
    if a.basis_out:
        json.dump(basis, open(a.basis_out + '.tmp', 'w'))
        os.replace(a.basis_out + '.tmp', a.basis_out)
        print('@@OFFSET_BASIS@@', a.basis_out, basis['sha256'], len(basis['presets']), 'presets', len(basis['groups']), 'groups')
    if a.verify:
        rep = verify21(a.out, presets, table, basis, [x for x in a.levels.split(',') if x])
        print('@@IDENTITY_V21_VERIFY@@', json.dumps(rep))
        return rep
    return None


if __name__ == '__main__':
    main()
    sys.exit(0)
