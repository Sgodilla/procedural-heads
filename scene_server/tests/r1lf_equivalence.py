"""R1-LF equivalence: the label-free placed-edit guard against the old one (main 9dfcdaf's
placed_guard.py: Sampler2 with presets_meta, MeshGuard from the v1 library's PR states), the old guard loaded
in-process from git. Prints counts, tallies and max |difference| only: no labels, no face ids, no preset names.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/r1lf_equivalence.py \
        --out /data/chargen_data/agent_tmp/r1lf/equivalence/<name>.json [--faces 20] [--all-l2]

  geometry   every array of the two MeshGuards (T, E, eye_e, Lmin, Lmax, Amin, Nm, Eb, the 10 dE) equal, dtype and
             bytes; the eval file lists equal
  v1 check   names, blocks and scale equal (scale bit for bit)
  numbers    PlacedGuard.numbers of both guards, dict for dict, on each picked face's unedited stored state and on its
             unplaced coefficients (unplaced_guard); with --all-l2 on every identity_v21 L2 face's stored state
  records    the authority's evaluate() with the old guard put in (fa._guard) and with the new one: each canonical
             record (served: the state's edit_guard; refused: the type and text) byte for byte, on each picked face
             x 3 summed deltas (small, middle, large: refusals included), the R1-5 mixes of m1_placed_mix_test and
             seeded mixes (placed_mix authorities)
The picked faces: identity_v21 L2 ids sorted by sha256('r1lf-eq-v1|' + id), the first --faces. Exit 0 only when all
equal. When P26a's r3a_dev draws exist, run it on them too (not yet: 16 Nov).
  pool mean  (--pool-mean STATE SHA256, the coordinator's case of 16 Nov) P26a's R3a pooled-mean start, read only after
             its sha256 checks, admitted as r3a_faces.loaded_face does (T_place 0, offset 0): its numbers through both
             guards, and +3 mm on each of compare_shape's 10 named features through both authorities (verdict words,
             counts; records byte for byte)
  unplaced   the exposed PlacedGuard.unplaced() against the server's unplaced_guard on every unplaced pair
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from m0_common import B  # noqa: E402  (BLAS env first)

import numpy as np  # noqa: E402

FL = B.FL
SUMS = ({'face.adjust_eye_height': 1.0},
        {'face.adjust_nose_width': -5.0, 'face.adjust_jaw_width': 5.0},
        {'face.adjust_eye_spacing': -15.0, 'face.adjust_eye_width': 15.0})
SALT = 'r1lf-eq-v1|'
GEO_ATTRS = ('T', 'E', 'eye_e', 'Lmin', 'Lmax', 'Amin', 'Nm', 'Eb')


def old_module(base):
    """main BASE's placed_guard.py as a module (its own _OPENED cache), its __file__ the real one so its paths are
    the tree's."""
    repo = os.path.dirname(os.path.dirname(HERE))
    src = subprocess.run(['git', '-C', repo, 'show', f'{base}:scene_server/placed_guard.py'], check=True,
                         capture_output=True, text=True).stdout
    m = types.ModuleType(f'placed_guard_{base[:7]}')
    m.__file__ = os.path.join(os.path.dirname(HERE), 'placed_guard.py')
    exec(compile(src, f'{base[:7]}:scene_server/placed_guard.py', 'exec'), m.__dict__)
    return m, hashlib.sha256(src.encode()).hexdigest()


def same_array(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def num_diff(a, b, acc):
    """Counts the keys; max |diff| of the numeric ones into acc; True when the dicts are equal (floats bit for bit)."""
    eq = set(a) == set(b)
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if isinstance(x, str) or isinstance(y, str):
            ok = x == y
        else:
            d = abs(float(x) - float(y))
            acc[k] = max(acc.get(k, 0.0), d)
            ok = type(x) is type(y) and np.float64(x).tobytes() == np.float64(y).tobytes()
        eq = eq and ok
    return eq


def record(fa, fs):
    try:
        ev = fa.evaluate(fs)
        r = {'served': True, 'edit_guard': ev.state.get('edit_guard')}
    except (FL.FaceLibraryError, B.PlacedFaceRefusal, B.FaceGeometryError) as e:
        r = {'served': False, 'error': [type(e).__name__, str(e)]}
    return r, json.dumps(r, sort_keys=True).encode()


def kind(r):
    if r['served']:
        return 'served'
    why = r['error'][1]
    for tag in ('v1 guard', 'G1 ', 'G2 ', 'G3 '):
        if tag in why:
            return 'refused ' + tag.strip()
    return 'refused other'


R3A_FEATURES = ('jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width',
                'eye_height', 'upper_lip_height', 'lower_lip_height', 'brow_height')   # oracle_r2.FACE_FEATURES
POOL_STEP_MM = 3.0
G3_TEXT = re.compile(r'G3 (\d+) eye-region edges under 0\.5x \(its base has (\d+)\)')


def pool_mean_loaded(fa, state, sha):
    """The pooled mean as P26a's r3a_faces.loaded_face makes it (admit_pool_mean: T_place 0, no group placed, offset
    0 on the state's basis), put in the authority's face cache under its ref; the state is never relabelled."""
    import numpy as np
    _, table, _ = fa.libs.library('identity_v21').verifier()
    if state['placement'].get('table_sha256') != table['sha256'] or state['placement'].get('groups_placed') != [] \
            or any(v != [0.0, 0.0, 0.0] for v in state['offset']['offset_cm'].values()):
        raise SystemExit('the pooled mean is not zero-placed on the pinned table')
    off = state['offset']
    lf = FL.LoadedFace({'library': 'identity_v21', 'id': state['id'], 'sha256': sha}, state, 'identity_v21', (), None,
                       np.zeros((FL.N_PATCHES, 3), np.float64),
                       {'groups_placed': [], 'delta_cm': {}, 'table_sha256': table['sha256']}, 'identity_v21',
                       {'offset_cm': {x: [0.0, 0.0, 0.0] for x in off['offset_cm']}, 's': off['s'], 'attempt': None,
                        'basis_sha256': off['basis_sha256']})
    fa.libs._faces[('identity_v21', state['id'])] = lf
    return lf


def pool_mean_check(arg, fa_old, fa_new, g_old, g_new, numbers_pair, unplaced_pair, rec_pair, rep, NEW):
    """The coordinator's case: the pooled mean unedited (numbers, both guards) and +3 mm on each of the 10
    features through both authorities. Verdict words and counts only."""
    path, want = arg
    with open(path, 'rb') as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != want:
        raise SystemExit('the pooled-mean state is not the named sha256')
    state = json.loads(raw)
    out = {'sha256': want, 'label_keys_in_state': sorted(k for k in ('age',) if k in state),
           'step_mm': POOL_STEP_MM}
    lfo, lfn = pool_mean_loaded(fa_old, state, want), pool_mean_loaded(fa_new, state, want)
    numbers_pair(state)
    unplaced_pair(state['coeffs'])
    import face_model as FM
    rest = np.ascontiguousarray(FM.rest_from_presets(state, fa_new.model.M, check_mix=False), np.float32)
    words = {}
    for name, g in (('old', g_old), ('new', g_new)):
        num = g.numbers(rest, state['coeffs'])
        words[name] = {'verdict_against_itself': NEW.failures(num, num) or 'pass', 'v1_guards': num['v1_guards'],
                       'G1': num['G1_edges_under_0.25x'], 'G2_ok': num['G2_blink_pred'] <= NEW.G2_MAX,
                       'G3_eye_edges': num['G3_eye_edges_under_0.5x'], 'G3_flipped': num['G3_tris_flipped']}
    out['unedited'] = words
    per, same = {}, True
    for f in R3A_FEATURES:
        fs = {'load': dict(lfn.ref), 'start': None, 'fit': None, 'mix': {}, 'sum': {f'face.adjust_{f}': POOL_STEP_MM}}
        ro, bo = record(fa_old, fs)
        rn, bn = record(fa_new, fs)
        rec_pair(fa_old, fa_new, fs)
        row = {'old': kind(ro), 'new': kind(rn), 'same_bytes': bo == bn}
        for nm, r in (('old', ro), ('new', rn)):
            m = None if r['served'] else G3_TEXT.search(r['error'][1])
            if m:
                row[f'{nm}_G3_eye_edges_vs_base'] = [int(m.group(1)), int(m.group(2))]
        per[f] = row
        same = same and bo == bn and row['old'] == row['new']
    out['plus_3mm'] = per
    out['counts'] = {'features': len(per), 'served_old': sum(r['old'] == 'served' for r in per.values()),
                     'served_new': sum(r['new'] == 'served' for r in per.values()),
                     'same_bytes': sum(r['same_bytes'] for r in per.values())}
    out['note'] = ('authority-level +3.0 mm sums (the api clamps eye_height, eye_width and upper_lip_height below '
                   '3 mm at the server; the R2h-a fix1d ruling); the face as r3a_faces.loaded_face admits it')
    rep['pool_mean'] = out
    return same and words['old'] == words['new'] and not out['label_keys_in_state']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='9dfcdaf6ea0a961b9a5c17a97903298bb06f7346')
    ap.add_argument('--faces', type=int, default=20)
    ap.add_argument('--mixes', type=int, default=12)
    ap.add_argument('--all-l2', action='store_true')
    ap.add_argument('--pool-mean', nargs=2, metavar=('STATE_JSON', 'SHA256'),
                    help="P26a's R3a pooled-mean state (read only after its sha256 checks): unedited and +3 mm on each "
                         "of compare_shape's 10 named features")
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists')
    t0 = time.time()
    import placed_guard as NEW
    OLD, old_sha = old_module(a.base)
    # backend catches placed_guard.PlacedGuardRefusal: the old guard raises that class (its definition is unchanged)
    same_refusal = (OLD.PlacedGuardRefusal.__doc__ == NEW.PlacedGuardRefusal.__doc__
                    and OLD.PlacedGuardRefusal.__bases__ == NEW.PlacedGuardRefusal.__bases__)
    OLD.PlacedGuardRefusal = NEW.PlacedGuardRefusal
    rep = {'base': a.base, 'old_placed_guard_sha256': old_sha,
           'new_placed_guard_sha256': FL.file_sha256(NEW.__file__), 'checks': {}}
    fa_new, fa_old = B.FaceAuthority(), B.FaceAuthority()
    presets, table, _ = fa_new.libs.library('identity_v21').verifier()
    v1root = fa_new.libs.root('identity_v1')
    g_new = fa_new.guard()
    g_old = OLD.PlacedGuard(v1root, presets, table)
    fa_old._guard = g_old
    Gn, Go = g_new._open(), g_old._open()
    geo = {k: same_array(getattr(Go, k), getattr(Gn, k)) for k in GEO_ATTRS}
    geo['dE'] = len(Go.dE) == len(Gn.dE) == 10 and all(same_array(x, y) for x, y in zip(Go.dE, Gn.dE))
    geo['eval_files'] = Go.eval_files == Gn.eval_files
    import m1_label_free_guard_test as LT
    rep['geometry_sha256'] = {'old': LT.geometry_sha256(Go), 'new': LT.geometry_sha256(Gn),
                              'test_pin': LT.PRESET_GEOMETRY_SHA256}
    # the laptop's test pin: reported, not part of all_equal (derived floats can differ on another CPU's kernels)
    rep['geometry_sha256']['old_is_the_test_pin'] = rep['geometry_sha256']['old'] == LT.PRESET_GEOMETRY_SHA256
    geo['geometry_sha256_old_eq_new'] = rep['geometry_sha256']['old'] == rep['geometry_sha256']['new']
    geo['old_built_from_29_pr_states'] = len(Go.pr_files) == 29
    geo['new_reads_no_pr_state'] = tuple(Gn.pr_files) == ()
    rep['checks']['geometry'] = geo
    v1 = {'names': g_old._S2.names == g_new._S2.names, 'blocks': g_old._S2.blocks == g_new._S2.blocks,
          'scale_bits': np.float64(g_old._S2.scale).tobytes() == np.float64(g_new._S2.scale).tobytes(),
          'old_is_sampler2': type(g_old._S2).__name__ == 'Sampler2', 'new_is_v1check': type(g_new._S2) is NEW.V1Check}
    v1['refusal_class_unchanged'] = same_refusal
    rep['checks']['v1_check'] = v1

    lib = fa_new.libs.library('identity_v21')
    d = os.path.join(lib.root, 'identities', 'L2')
    ids = sorted(x for x in os.listdir(d) if os.path.isfile(os.path.join(d, x, 'state.json')))
    picked = sorted(ids, key=lambda x: hashlib.sha256((SALT + x).encode()).digest())[:a.faces]
    import face_model as FM
    acc, n_num, n_num_eq = {}, 0, 0
    tally_old, tally_new, n_rec, n_rec_eq = {}, {}, 0, 0

    def numbers_pair(state):
        nonlocal n_num, n_num_eq
        rest = np.ascontiguousarray(FM.rest_from_presets(state, fa_new.model.M, check_mix=False), np.float32)
        n_num += 1
        n_num_eq += num_diff(g_old.numbers(rest, state['coeffs']), g_new.numbers(rest, state['coeffs']), acc)

    def unplaced_pair(coeffs):
        nonlocal n_num, n_num_eq
        n_num += 2                                  # the server's unplaced_guard, old and new; and the exposed one
        n_num_eq += num_diff(fa_old.unplaced_guard(coeffs), fa_new.unplaced_guard(coeffs), acc)
        n_num_eq += num_diff(fa_old.unplaced_guard(coeffs), g_new.unplaced(coeffs), acc)

    def rec_pair(fo, fn, fs):
        nonlocal n_rec, n_rec_eq
        ro, bo = record(fo, fs)
        rn, bn = record(fn, fs)
        n_rec += 1
        n_rec_eq += bo == bn
        tally_old[kind(ro)] = tally_old.get(kind(ro), 0) + 1
        tally_new[kind(rn)] = tally_new.get(kind(rn), 0) + 1
        if ro.get('served') and rn.get('served'):
            num_diff(ro['edit_guard']['numbers'], rn['edit_guard']['numbers'], acc)

    for fid in picked:
        lf = fa_new.load('identity_v21', fid)
        numbers_pair(lf.state)
        unplaced_pair(lf.state['coeffs'])
        for sums in SUMS:
            rec_pair(fa_old, fa_new, {'load': dict(lf.ref), 'start': None, 'fit': None, 'mix': {},
                                      'sum': dict(sums)})
    # mixes (placed_mix authorities): the R1-5 pair and seeded ones on starts and picked loads
    fm_new, fm_old = B.FaceAuthority(placed_mix=True), B.FaceAuthority(placed_mix=True)
    fm_old._guard = OLD.PlacedGuard(fm_old.libs.root('identity_v1'), *fm_old.libs.library('identity_v21').verifier()[:2])
    P = fm_new.presets()
    regions = [rg for rg in B.REGION_PATCHES if rg != 'neck']
    stm = dict({}, **fm_new.start_ref())
    mixes = [{'load': None, 'start': dict(stm), 'fit': None, 'sum': {},
              'mix': {rg: {'preset': P[11], 'share': 1.0} for rg in rgs}} for rgs in (regions[:-1], regions)]
    allr = sorted(B.REGION_PATCHES)
    for i in range(a.mixes):
        h = hashlib.sha256(f'{SALT}mix{i}'.encode()).digest()
        rgs = sorted({allr[h[j] % len(allr)] for j in range(1 + h[10] % 4)})
        mix = {rg: {'preset': P[h[11 + j] % len(P)], 'share': (0.25, 0.5, 0.75, 1.0)[h[20 + j] % 4]}
               for j, rg in enumerate(rgs)}
        if i % 2:
            base = {'load': None, 'start': dict(fm_new.start_ref())}
        else:
            base = {'load': dict(fm_new.load('identity_v21', picked[i % len(picked)]).ref), 'start': None}
        mixes.append(dict(base, fit=None, sum={}, mix=mix))
    for fs in mixes:
        rec_pair(fm_old, fm_new, fs)
    pool_ok = True
    if a.pool_mean:
        pool_ok = pool_mean_check(a.pool_mean, fa_old, fa_new, g_old, g_new, numbers_pair, unplaced_pair, rec_pair,
                                  rep, NEW)
    rep['checks']['numbers'] = {'pairs': n_num, 'equal': n_num_eq}
    rep['checks']['records'] = {'pairs': n_rec, 'equal_bytes': n_rec_eq, 'tally_old': dict(sorted(tally_old.items())),
                                'tally_new': dict(sorted(tally_new.items()))}
    if a.all_l2:
        n0, e0 = n_num, n_num_eq
        for fid in ids:
            numbers_pair(fa_new.load('identity_v21', fid).state)
        rep['checks']['all_l2'] = {'faces': len(ids), 'pairs': n_num - n0, 'equal': n_num_eq - e0}
    rep['max_abs_diff'] = dict(sorted(acc.items()))
    rep['seconds'] = round(time.time() - t0, 1)
    ok = (all(geo.values()) and all(v1.values()) and n_num == n_num_eq and n_rec == n_rec_eq
          and all(v == 0.0 for v in acc.values()) and pool_ok)
    rep['all_equal'] = ok
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + '.part', 'w') as f:
        json.dump(rep, f, indent=1, sort_keys=True)
    os.replace(a.out + '.part', a.out)
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
