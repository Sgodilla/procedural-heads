"""The M1-entry compares, plain Python (PREREG_m1_entry_amendment_2026-11-13.md).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_compare_test.py

Synthetic arrays only (no MetaHuman data); the temporary files are removed after each test.
  AngleMetric   m1_ab_digest's corner-normal angle is float64 atan2(|a x b|, a . b) (review of items 8+1, S1): equal
                normals read exactly 0 (the old float32-norm arccos read about 0.02-0.03 deg); a known 0.005 deg
                rotation reads 0.005 deg; the self-test runs inside compare before any result is read
  WcrossPass    m1_wcross compare: `pass` needs code_differs empty apart from the two files PREREG 7 leaves unpinned
                (PREREG 4.4 validity); a dump with the forced left-to-right sum never passes
  WcrossSame    m1_wcross same (amendment A1's double build): equal only when W, the float32 rest and the float64 rest
                are equal bytes in every state; --builtins-sum is checked
  LegacyLoads   amendment A2's shim: a closed map of the registered states' six plain ids, each at its pinned
                state.json sha256; any other id or form refused; a canonical ref never rewritten
  RealDump      the REAL dump (a child process, the committed authority, the MetaHuman library on D:) on the registered
                states.json's 12 L/LE states and 8 S/R states: all evaluate, the 12 are converted, the float32 rest is
                the registered reference's bytes, the six stored faces' W too; its files go to CHARGEN_TEST_TMP on D:
"""
import builtins
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

import m1_ab_digest as AB  # noqa: E402
import m1_wcross as WX  # noqa: E402


def unit_normals(n, seed):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def rotate(n32, deg, seed):
    a = n32.astype(np.float64)
    k = np.cross(a, np.random.default_rng(seed).normal(size=a.shape))
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    t = np.radians(deg)
    return (a * np.cos(t) + np.cross(k, a) * np.sin(t)).astype(np.float32)


def old_arccos_deg(na, nb):
    """The metric before the S1 fix (m1_ab_digest at 2fd39d4, compare_mesh), kept here to show its floor."""
    la, lb = np.linalg.norm(na, axis=1), np.linalg.norm(nb, axis=1)
    cos = np.clip((na.astype(np.float64) * nb).sum(1) / np.maximum(la * lb, 1e-30), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def readj(p):
    with open(p) as f:
        return json.load(f)


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


class TmpDir(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='m1cmp-')
        self.addCleanup(shutil.rmtree, self.d, True)


# ============================================================================================ m1_ab_digest
def mesh_rec():
    return {'has_custom_normals': False, 'uv': [{'index': 0, 'active_render': True, 'sha256': 'u0'}],
            'attributes': {'POINT:FLOAT_VECTOR:position': 'p'}, 'smooth_sha256': 's', 'modifiers': [],
            'object': {k: False for k in AB.OBJ_FLAGS}, 'matrix_world': [1.0] * 16,
            'materials': [{'link': 'OBJECT', 'digest': 'm', 'description': {'a': 1}}]}


class AngleMetric(TmpDir):
    def test_equal_normals_read_exactly_zero(self):
        n = unit_normals(20000, 1)
        self.assertEqual(float(AB.normal_angles_deg(n, n.copy()).max()), 0.0)
        self.assertGreater(float(old_arccos_deg(n, n.copy()).max()), 0.01)       # the floor the fix removes

    def test_a_known_rotation_reads_its_angle(self):
        n = unit_normals(20000, 2)
        for deg in (0.005, 0.05, 1.0, 30.0):
            got = AB.normal_angles_deg(n, rotate(n, deg, 3))
            self.assertLessEqual(float(np.abs(got - deg).max()), AB.ANGLE_SELFTEST_TOL_DEG, deg)

    def test_right_and_opposite_angles_and_any_length(self):
        a = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], np.float32)
        b = np.array([[0, 1, 0], [0, -1, 0], [0, 0, 5], [3, 3, 0]], np.float32)
        got = AB.normal_angles_deg(a, b)
        np.testing.assert_allclose(got, [90.0, 180.0, 0.0, 45.0], atol=1e-12)
        self.assertEqual(float(AB.normal_angles_deg(np.zeros((2, 3)), np.zeros((2, 3))).max()), 0.0)

    def test_the_self_test_passes_and_reports(self):
        st = AB.angle_selftest()
        self.assertEqual(st['equal_max_deg'], 0.0)
        self.assertEqual(st['rotation_deg'], 0.005)
        self.assertLessEqual(st['rotation_max_err_deg'], AB.ANGLE_SELFTEST_TOL_DEG)
        lo, hi = st['rotation_read_deg']
        self.assertAlmostEqual(lo, 0.005, delta=AB.ANGLE_SELFTEST_TOL_DEG)
        self.assertAlmostEqual(hi, 0.005, delta=AB.ANGLE_SELFTEST_TOL_DEG)

    def test_the_self_test_fails_with_the_old_metric(self):
        real = AB.normal_angles_deg
        AB.normal_angles_deg = old_arccos_deg
        try:
            with self.assertRaises(AssertionError) as cm:
                AB.angle_selftest()
            self.assertIn('equal normals read', str(cm.exception))         # the equal == 0 check fires first (N3)
            AB.normal_angles_deg = lambda a, b: real(a, b) + 1e-9          # a tiny floor is refused too
            with self.assertRaises(AssertionError) as cm:
                AB.angle_selftest()
            self.assertIn('equal normals read', str(cm.exception))
        finally:
            AB.normal_angles_deg = real

    def test_compare_mesh_on_equal_and_rotated_normals(self):
        n = unit_normals(5000, 4)
        za = {'m:corner_normals': n, 'm:uv0': np.zeros((5000, 2), np.float32)}
        zb = dict(za, **{'m:corner_normals': n.copy()})
        o = AB.compare_mesh('m', mesh_rec(), mesh_rec(), za, zb)
        cn = o['corner_normals']
        self.assertTrue(cn['equal'] and o['all_equal'])
        self.assertEqual((cn['max_deg'], cn['p99_deg']), (0.0, 0.0))
        self.assertEqual(cn['over_deg'], {'0.01': 0, '0.1': 0, '1.0': 0})
        zr = dict(za, **{'m:corner_normals': rotate(n, 0.005, 5)})
        cr = AB.compare_mesh('m', mesh_rec(), mesh_rec(), za, zr)['corner_normals']
        self.assertFalse(cr['equal'])
        self.assertAlmostEqual(cr['max_deg'], 0.005, delta=AB.ANGLE_SELFTEST_TOL_DEG)
        self.assertEqual(cr['over_deg']['0.01'], 0)

    def test_compare_runs_the_self_test_and_records_it(self):
        n = unit_normals(300, 6)
        face = os.path.join(self.d, 'f1')
        os.makedirs(face)
        arrays = {}
        for m in AB.MESHES:
            arrays[f'{m}:corner_normals'] = n
            arrays[f'{m}:uv0'] = np.zeros((300, 2), np.float32)
        for p in 'AB':
            np.savez(os.path.join(face, f'{p}_abdigest.npz'), **arrays)
            with open(os.path.join(face, f'{p}_abdigest.json'), 'w') as f:
                json.dump({'meshes': {m: mesh_rec() for m in AB.MESHES}, 'world_digest': 'w', 'ev': '0.0'}, f)
        out = os.path.join(self.d, 'out', 'r.json')
        self.assertEqual(quiet(AB.compare, ['compare', '--root', self.d, '--faces', 'f1', '--out', out]), 0)
        r = readj(out)
        self.assertEqual(r['errors'], {})
        self.assertEqual(r['angle_selftest']['equal_max_deg'], 0.0)
        self.assertIn('atan2', r['angle_metric'])
        self.assertTrue(r['faces']['f1']['all_equal'])
        self.assertEqual({m['corner_normals']['max_deg'] for m in r['faces']['f1']['meshes'].values()}, {0.0})
        self.assertTrue(os.path.isfile(os.path.join(self.d, 'out', 'analysis_md5.log')))


# ============================================================================================ m1_wcross
N_ST, NV = 5, 40


def wmeta(**over):
    m = {'states_sha256': 'st', 'pins': [], 'pins_at_start': [], 'data_sha256': {'pool_cache.npz': 'p'},
         'frozen_basis_sha256': 'fb', 'face_orders': {'regions': list(WX.FACE_REGIONS_PIN),
                                                      'adjust': list(WX.FACE_ADJUST_PIN)},
         'python_impl': 'cpython', 'python': '3.12.7', 'sum_compensated': True, 'builtins_sum': 'builtin',
         'openblas_so_sha256': 'ob', 'numpy_core_so_sha256': 'nc', 'cpu': {'model': 'synthetic'}, 'numpy': '2.5.4',
         'openblas_live': {'core': 'SkylakeX', 'threads': 1},
         'code_sha256': {'scene_server/backend.py': 'b1', 'design/primitives/e2_face/e2lib.py': 'e1',
                         'design/primitives/dsl.py': 'd1', 'design/primitives/proto/scene_doc.py': 's1'}}
    m.update(over)
    return m


def warrays(seed=7):
    rng = np.random.default_rng(seed)
    return {'ids': np.array([f'R:{i}' for i in range(N_ST)]), 'W': rng.random((N_ST, 15, 29)),
            'R32': rng.normal(size=(N_ST, NV, 3)).astype(np.float32), 'R64': rng.normal(size=(N_ST, NV, 3))}


class WcrossBase(TmpDir):
    def dump(self, name, meta, arrays):
        p = os.path.join(self.d, name)
        np.savez(p, meta=np.array(json.dumps(meta)), **arrays)
        return p

    def compare(self, ma, mb, aa=None, ab=None):
        aa = aa or warrays()
        ab = ab or {k: v.copy() for k, v in aa.items()}
        ref, box = self.dump('ref.npz', ma, aa), self.dump('box.npz', mb, ab)
        out = os.path.join(self.d, 'cmp', 'w_result.json')
        rc = quiet(WX.compare, ['compare', '--ref', ref, '--box', box, '--out', out])
        return rc, readj(out)


class WcrossPass(WcrossBase):
    def test_equal_dumps_pass(self):
        rc, r = self.compare(wmeta(), wmeta())
        self.assertEqual((rc, r['pass'], r['valid']), (0, True, True))
        self.assertEqual(r['checks']['code_differs'], [])
        self.assertTrue(r['checks']['code_same'])
        self.assertIn('amendments_sha256', r)

    def test_a_pinned_module_that_differs_makes_it_invalid(self):
        mb = wmeta()
        mb['code_sha256'] = dict(mb['code_sha256'], **{'design/primitives/e2_face/e2lib.py': 'e2'})
        rc, r = self.compare(wmeta(), mb)
        self.assertTrue(r['b1_W'] and r['b2_rest64'] and r['b3_rest32'])   # the numbers alone would pass
        self.assertEqual((rc, r['pass'], r['valid'], r['checks']['code_same']), (1, False, False, False))
        self.assertEqual(r['checks']['code_differs'], ['design/primitives/e2_face/e2lib.py'])

    def test_a_module_loaded_on_one_machine_only_makes_it_invalid(self):
        mb = wmeta()
        mb['code_sha256'] = dict(mb['code_sha256'], **{'scene_server/extra.py': 'x'})
        rc, r = self.compare(wmeta(), mb)
        self.assertEqual((rc, r['pass'], r['checks']['code_differs']), (1, False, ['scene_server/extra.py']))

    def test_the_two_unpinned_files_may_differ(self):
        mb = wmeta()
        mb['code_sha256'] = dict(mb['code_sha256'], **{'design/primitives/dsl.py': 'd2',
                                                       'design/primitives/proto/scene_doc.py': 's2'})
        rc, r = self.compare(wmeta(), mb)
        self.assertEqual((rc, r['pass'], r['checks']['code_same']), (0, True, True))
        self.assertEqual(r['checks']['code_differs'], sorted(WX.CODE_UNPINNED))

    def test_a_forced_left_to_right_sum_never_passes(self):
        rc, r = self.compare(wmeta(), wmeta(builtins_sum='lr', sum_compensated=False))
        self.assertEqual((rc, r['pass'], r['checks']['python_3_12']), (1, False, False))

    def test_a_difference_over_the_w_tier_fails_while_valid(self):
        aa = warrays()
        ab = {k: v.copy() for k, v in aa.items()}
        ab['W'][2, 3, 4] += 2e-9
        rc, r = self.compare(wmeta(), wmeta(), aa, ab)
        self.assertEqual((rc, r['pass'], r['valid'], r['b1_W']), (1, False, True, False))


def lrmeta(**over):
    return wmeta(**dict({'builtins_sum': 'lr', 'sum_compensated': False}, **over))


class WcrossSame(WcrossBase):
    def same(self, ma, mb, aa, ab):
        a, b = self.dump('a.npz', ma, aa), self.dump('b.npz', mb, ab)
        out = os.path.join(self.d, 'same.json')
        rc = quiet(WX.same, ['same', '--a', a, '--b', b, '--out', out])
        return rc, readj(out)

    def test_equal_bytes_in_every_state(self):
        aa = warrays()
        rc, r = self.same(wmeta(), lrmeta(), aa, {k: v.copy() for k, v in aa.items()})
        self.assertEqual((rc, r['pass']), (0, True))
        self.assertEqual({k: v['equal_states'] for k, v in r['arrays'].items()}, {'W': N_ST, 'R32': N_ST, 'R64': N_ST})
        self.assertEqual((r['a']['builtins_sum'], r['b']['builtins_sum']), ('builtin', 'lr'))

    def test_one_ulp_in_one_state_differs(self):
        for key in ('W', 'R32', 'R64'):
            aa = warrays()
            ab = {k: v.copy() for k, v in aa.items()}
            ab[key][1, 0, 0] = np.nextafter(ab[key][1, 0, 0], ab[key].dtype.type(np.inf))
            rc, r = self.same(wmeta(), lrmeta(), aa, ab)
            self.assertEqual((rc, r['pass']), (1, False), key)
            self.assertEqual(r['arrays'][key]['equal_states'], N_ST - 1, key)
            self.assertEqual(r['arrays'][key]['first_differing'], ['R:1'], key)
            self.assertTrue(all(v['all_equal'] for k, v in r['arrays'].items() if k != key), key)

    def test_different_code_or_states_differ(self):
        aa = warrays()
        mb = lrmeta()
        mb['code_sha256'] = dict(mb['code_sha256'], **{'scene_server/backend.py': 'b2'})
        rc, r = self.same(wmeta(), mb, aa, {k: v.copy() for k, v in aa.items()})
        self.assertEqual((rc, r['pass'], r['same_code']), (1, False, False))
        rc, r = self.same(wmeta(), lrmeta(states_sha256='other'), aa, {k: v.copy() for k, v in aa.items()})
        self.assertEqual((rc, r['pass'], r['same_states']), (1, False, False))

    def refused_same(self, ma, mb, aa, ab, text):
        out = os.path.join(self.d, 'same.json')
        a, b = self.dump('a.npz', ma, aa), self.dump('b.npz', mb, ab)
        with self.assertRaises(SystemExit) as cm:
            quiet(WX.same, ['same', '--a', a, '--b', b, '--out', out])
        self.assertIn(text, str(cm.exception))
        self.assertFalse(os.path.exists(out))

    def test_the_two_builds_must_be_the_normal_and_the_plain_one(self):
        aa = warrays()
        cp = {k: v.copy() for k, v in aa.items()}
        self.refused_same(wmeta(), wmeta(), aa, cp, '--b must be the plain build')        # two normal builds
        self.refused_same(lrmeta(), lrmeta(), aa, cp, '--a must be the normal build')     # two plain builds
        self.refused_same(lrmeta(), wmeta(), aa, cp, '--a must be the normal build')      # swapped
        self.refused_same(wmeta(sum_compensated=False), lrmeta(), aa, cp, '--a must be the normal build')
        self.refused_same(wmeta(), lrmeta(sum_compensated=True), aa, cp, '--b must be the plain build')
        self.refused_same(wmeta(builtins_sum=None), lrmeta(), aa, cp, '--a must be the normal build')

    def test_no_states_or_no_states_sha256_is_refused(self):
        aa = warrays()
        cp = {k: v.copy() for k, v in aa.items()}
        self.refused_same(wmeta(states_sha256=None), lrmeta(states_sha256=None), aa, cp, 'without states_sha256')
        self.refused_same(wmeta(), lrmeta(states_sha256=''), aa, cp, 'without states_sha256')
        empty = {'ids': np.array([], dtype='<U4'), 'W': np.zeros((0, 15, 29)), 'R32': np.zeros((0, NV, 3), np.float32),
                 'R64': np.zeros((0, NV, 3))}
        self.refused_same(wmeta(), lrmeta(), empty, {k: v.copy() for k, v in empty.items()}, 'no states')

    def test_dump_swaps_builtins_sum_only_in_lr_mode(self):
        real = builtins.sum
        self.addCleanup(setattr, builtins, 'sum', real)
        # dump stops at the kernel-variable check, which comes after the swap and before numpy or the authority loads
        with mock.patch.dict(os.environ, {'OPENBLAS_CORETYPE': 'Haswell'}):
            with self.assertRaises(SystemExit) as cm:
                WX.dump(['dump', '--builtins-sum', 'lr'])
            self.assertIn('unset', str(cm.exception))
            self.assertIs(builtins.sum, WX.lr_sum)
            self.assertFalse(eval('sum([0.1] * 10) == 1.0', vars(WX)))     # the probe m1_wcross records reads False
            builtins.sum = real
            with self.assertRaises(SystemExit):
                WX.dump(['dump'])                                          # default: builtin
            self.assertIs(builtins.sum, real)
            self.assertTrue(eval('sum([0.1] * 10) == 1.0', vars(WX)))

    def test_the_left_to_right_sum(self):
        xs = [0.1] * 10
        self.assertEqual(WX.lr_sum(xs), 0.9999999999999999)
        self.assertEqual(WX.lr_sum([1, 2, 3], 4), 10)
        self.assertEqual(WX.lr_sum([]), 0)
        acc = 0.0
        for x in xs:
            acc += x
        self.assertEqual(WX.lr_sum(xs), acc)

    def test_dump_refuses_an_unknown_sum_mode(self):
        with self.assertRaises(SystemExit) as cm:
            WX.dump(['dump', '--builtins-sum', 'kahan'])
        self.assertIn('--builtins-sum builtin|lr', str(cm.exception))


REG_STATES = '/data/chargen_data/agent_tmp/wp1/m1_entry/states.json'
REG_MACHINE = '/data/chargen_data/agent_tmp/wp1/m1_entry/w_laptop_machine.json'


class LegacyLoads(TmpDir):
    def fake(self, content=b'{"version": "identity_v1"}'):
        p = os.path.join(self.d, 'state.json')
        with open(p, 'wb') as f:
            f.write(content)
        return p

    def test_a_listed_id_at_its_pin_is_converted(self):
        p = self.fake()
        pin = WX.sha256_file(p)
        with mock.patch.dict(WX.LEGACY_LOADS, {'L2_0887': pin}):
            seen = []
            load, conv = WX.legacy_load('L2_0887', lambda i: seen.append(i) or p)
        self.assertEqual(load, {'library': 'identity_v1', 'id': 'L2_0887', 'sha256': pin})
        self.assertEqual(conv, {'library': 'identity_v1', 'id': 'L2_0887', 'sha256': pin})
        self.assertEqual(seen, ['L2_0887'])                     # the file the authority reads was hashed

    def test_an_unlisted_id_is_refused(self):
        for bad in ('L2_0001', 'L1_0887', 'l2_0887', ''):
            with self.assertRaises(SystemExit) as cm:
                WX.legacy_load(bad, lambda i: self.fail('an unlisted id must not be looked up'))
            self.assertIn('is not one of the six', str(cm.exception))

    def test_a_changed_state_file_is_refused(self):
        p = self.fake(b'{"version": "identity_v1", "changed": 1}')
        with self.assertRaises(SystemExit) as cm:
            WX.legacy_load('L2_0887', lambda i: p)                  # the real pin, another file
        self.assertIn('not the pinned', str(cm.exception))

    def test_a_canonical_ref_is_never_rewritten(self):
        ref = {'library': 'identity_v2', 'id': 'L2_0887', 'sha256': 'f' * 64}
        load, conv = WX.legacy_load(ref, lambda i: self.fail('a canonical ref must not be looked up'))
        self.assertIs(load, ref)
        self.assertEqual((conv, ref), (None, {'library': 'identity_v2', 'id': 'L2_0887', 'sha256': 'f' * 64}))
        self.assertEqual(WX.legacy_load(None, None), (None, None))

    def test_unknown_load_forms_are_refused(self):
        for bad in (887, ['L2_0887'], {'id': 'L2_0887'}, {'library': 'identity_v1', 'id': 'L2_0887', 'sha256': 'x',
                                                         'extra': 1}, 1.5, True):
            with self.assertRaises(SystemExit) as cm:
                WX.legacy_load(bad, lambda i: self.fail('must not be looked up'))
            self.assertIn('refused', str(cm.exception))

    def test_the_map_is_closed_on_the_registered_states(self):
        self.assertEqual(sorted(WX.LEGACY_LOADS), ['L2_0078', 'L2_0306', 'L2_0528', 'L2_0835', 'L2_0887', 'L2_1048'])
        self.assertEqual(WX.LEGACY_LIBRARY, 'identity_v1')
        if not (os.path.isfile(REG_STATES) and os.path.isfile(REG_MACHINE)):
            self.skipTest(f'needs the registered states and their dump record: {REG_STATES} or {REG_MACHINE} is '
                          'missing (fixed paths)')
        self.assertEqual(WX.sha256_file(REG_STATES), '26ce43018f845a86047e7d116a91cc0055914602befa5f754798055f68ecb2a2')
        with open(REG_STATES) as f:
            doc = json.load(f)
        plain = sorted({st['fs']['load'] for st in doc['states'] if isinstance(st['fs'].get('load'), str)})
        self.assertEqual(plain, sorted(WX.LEGACY_LOADS))
        self.assertTrue(all(st['fs'].get('load') is None or isinstance(st['fs']['load'], str) for st in doc['states']))
        with open(REG_MACHINE) as f:
            m = json.load(f)
        self.assertEqual({k: m['data_sha256'][f'{k}/state.json'] for k in WX.LEGACY_LOADS}, WX.LEGACY_LOADS)


TEST_TMP_DEFAULT = '/data/chargen_data/agent_tmp/wp1/test_tmp'
REG_REF = '/data/chargen_data/agent_tmp/wp1/m1_entry/w_laptop.npz'
MH_LIB = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'


def d_test_dir(prefix):
    """A new 0700 folder under CHARGEN_TEST_TMP (default TEST_TMP_DEFAULT), which must be on D: (MetaHuman-derived
    rests are written there)."""
    base = os.path.realpath(os.environ.get('CHARGEN_TEST_TMP') or TEST_TMP_DEFAULT)
    if not base.startswith('/data/'):
        raise RuntimeError(f'CHARGEN_TEST_TMP must be a folder on D:, not {base}')
    os.makedirs(base, mode=0o700, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=base)


class RealDump(unittest.TestCase):
    def test_the_registered_states_run_through_the_real_dump(self):
        need = (REG_STATES, REG_REF, os.path.join(MH_LIB, 'face_model_presets.npz'))
        if not all(os.path.isfile(p) for p in need) or os.environ.get('CHARGEN_MH_LIB', MH_LIB) != MH_LIB:
            self.skipTest(f'needs the registered states, the reference dump and the MetaHuman library at its default '
                          f'path: {REG_STATES}, {REG_REF} or {MH_LIB}/face_model_presets.npz is missing, or '
                          '$CHARGEN_MH_LIB names another library')
        d = d_test_dir('m1dump-')
        self.addCleanup(shutil.rmtree, d, True)
        with open(REG_STATES) as f:
            doc = json.load(f)
        pick = [st for st in doc['states'] if st['id'].split(':')[0] in ('L', 'LE')]
        # no mixes: since R2 ruling (f) (P1) a default FaceAuthority, which m1_wcross.py (pinned: A2's row)
        # builds, refuses face.mix_region on every face, the registered v1 states' mixes too
        plain = [st for st in doc['states'] if not st['fs'].get('mix')]
        pick += [st for st in plain if st['id'].startswith('S:')][:4]
        pick += [st for st in plain if st['id'].startswith('R:')][:4]
        sub = os.path.join(d, 'states_sub.json')
        with open(sub, 'w') as f:
            json.dump(dict(doc, states=pick), f)
        out = os.path.join(d, 'w_sub.npz')
        env = {k: v for k, v in os.environ.items() if k not in WX.KERNEL_ENV}
        r = subprocess.run([sys.executable, '-I', '-B', os.path.join(HERE, 'm1_wcross.py'), 'dump', '--states', sub,
                            '--out', out], capture_output=True, text=True, env=env, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        z = dict(np.load(out, allow_pickle=False))
        meta = json.loads(str(z['meta']))
        ids = [str(x) for x in z['ids']]
        self.assertEqual(ids, [st['id'] for st in pick])
        self.assertEqual(len(ids), 20)
        self.assertEqual(meta['legacy_loads']['n_states'], 12)
        self.assertEqual({k: v['sha256'] for k, v in meta['legacy_loads']['faces'].items()}, WX.LEGACY_LOADS)
        self.assertEqual((meta['pins'], meta['builtins_sum'], meta['sum_compensated']), ([], 'builtin', True))
        ref = dict(np.load(REG_REF, allow_pickle=False))
        rid = {str(x): i for i, x in enumerate(ref['ids'])}
        for i, sid in enumerate(ids):
            j = rid[sid]
            self.assertEqual(z['R32'][i].tobytes(), ref['R32'][j].tobytes(), sid)        # 201/201 in the full dump
            self.assertLessEqual(float(np.abs(z['W'][i] - ref['W'][j]).max()), 2e-15, sid)
            if sid.startswith('L:'):
                self.assertEqual(z['W'][i].tobytes(), ref['W'][j].tobytes(), sid)        # the stored faces


if __name__ == '__main__':
    unittest.main(verbosity=2)
