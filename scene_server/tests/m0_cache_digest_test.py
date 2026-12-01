"""Part keys and UNKNOWN states, canonical digests and REVIEW1 must-fix 9's tolerance tiers (WP1,
12 Nov 2026). Plain Python, no data."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import unittest  # noqa: E402

import numpy as np  # noqa: E402

from m0_common import C, DG  # noqa: E402


def specs(face='f1', env=None, cam='default'):
    return {'face': {'template': 'topo:L2_1048', 'rest_sha256': face},
            'env': env or {'rig': 'studio', 'az_offset_deg': 20.0}, 'camera': {'framing': cam}}


class Keys(unittest.TestCase):
    def test_spec_key_is_canonical(self):
        a = {'b': 1, 'a': [1.5, 'x'], 'key': 'ignored'}
        b = {'a': [1.5, 'x'], 'b': 1}
        self.assertEqual(C.spec_key(a), C.spec_key(b))
        self.assertNotEqual(C.spec_key(b), C.spec_key({'a': [1.5, 'x'], 'b': 1.0000001}))
        with self.assertRaises(ValueError):
            C.spec_key({'x': float('nan')})

    def test_with_keys_order_and_upstream_keys(self):
        out = C.with_keys(specs())
        self.assertEqual([p for p, _ in out], ['face', 'env', 'camera'])
        k = {p: s['key'] for p, s in out}
        self.assertEqual(dict(out)['env']['up'], {'face': k['face']})
        self.assertEqual(dict(out)['camera']['up'], {'face': k['face']})
        for p, s in out:
            self.assertEqual(s['key'], C.spec_key(s))
        out2 = dict(C.with_keys(specs(face='f2')))           # a new face re-keys env and camera (C5.12)
        self.assertNotEqual(out2['env']['key'], k['env'])
        self.assertNotEqual(out2['camera']['key'], k['camera'])
        out3 = dict(C.with_keys(specs(cam='other')))         # a camera change touches nothing upstream
        self.assertEqual(out3['face']['key'], k['face'])
        self.assertEqual(out3['env']['key'], k['env'])
        with self.assertRaises(ValueError):
            C.with_keys({'face': {}, 'tattoo': {}})

    def test_every_part_has_a_c4_place(self):
        self.assertEqual(set(C.DEPENDS), set(C.PARTS))
        for p, ups in C.DEPENDS.items():
            for u in ups:
                self.assertLess(C.PARTS.index(u), C.PARTS.index(p), (u, p))   # upstream first


class Cache(unittest.TestCase):
    def test_materialize_builds_changed_parts_only(self):
        pc, log = C.PartCache(), []
        built = pc.materialize(C.with_keys(specs()), lambda p, s: log.append(p))
        self.assertEqual(built, ['face', 'env', 'camera'])
        self.assertEqual(pc.materialize(C.with_keys(specs()), lambda p, s: log.append(p)), [])
        self.assertEqual(pc.materialize(C.with_keys(specs(cam='x')), lambda p, s: log.append(p)), ['camera'])
        self.assertEqual(pc.materialize(C.with_keys(specs(face='f9')), lambda p, s: log.append(p)),
                         ['face', 'env', 'camera'])
        self.assertEqual(log, ['face', 'env', 'camera', 'camera', 'face', 'env', 'camera'])

    def test_write_ahead_unknown_on_a_failed_build(self):
        pc = C.PartCache()
        pc.materialize(C.with_keys(specs()), lambda p, s: None)
        seen = []

        def build(p, s):
            seen.append((p, pc.status(p)))                    # UNKNOWN while it is being built
            if p == 'env':
                raise RuntimeError('light check failed')
        with self.assertRaises(RuntimeError):
            pc.materialize(C.with_keys(specs(face='f2')), build)
        self.assertEqual(seen, [('face', C.UNKNOWN), ('env', C.UNKNOWN)])
        self.assertEqual(pc.status('face'), C.OK)
        self.assertEqual(pc.status('env'), C.UNKNOWN)
        self.assertIsNone(pc.key('env'))
        self.assertEqual(pc.status('camera'), C.OK)          # not touched after the failure ...
        self.assertTrue(pc.needs('camera', dict(C.with_keys(specs(face='f2')))['camera']['key']))   # ... but stale
        self.assertEqual(pc.report()['env']['failures'], 1)
        built = pc.materialize(C.with_keys(specs(face='f2')), lambda p, s: None)
        self.assertEqual(built, ['env', 'camera'])           # the failed part is rebuilt from scratch

    def test_key_must_match_the_spec(self):
        pc = C.PartCache()
        out = C.with_keys(specs())
        out[1][1]['rig'] = 'other'                           # a spec edited after its key was made
        with self.assertRaises(ValueError):
            pc.materialize(out, lambda p, s: None)
        with self.assertRaises(ValueError):
            pc.materialize([('face', dict(C.with_keys(specs()))['face'])] * 2, lambda p, s: None)

    def test_invalidate_from_marks_downstream(self):
        pc = C.PartCache()
        for p in C.PARTS:
            pc.commit(p, 'k')
        hit = pc.invalidate_from('hair')
        self.assertEqual(hit, ['hair', 'beard', 'skin'])
        self.assertEqual([p for p in C.PARTS if pc.status(p) == C.UNKNOWN], ['hair', 'beard', 'skin'])
        self.assertEqual(C.PartCache().invalidate_from('face'), list(C.PARTS))


class Digests(unittest.TestCase):
    def test_array_digest_covers_dtype_and_shape(self):
        a = np.arange(6, dtype=np.float32)
        self.assertNotEqual(DG.array_digest(a), DG.array_digest(a.reshape(2, 3)))
        self.assertNotEqual(DG.array_digest(a), DG.array_digest(a.astype(np.float64)))
        self.assertEqual(DG.array_digest(a), DG.array_digest(a.astype('>f4')))       # byte order normalized

    def test_mesh_digest_is_order_and_suffix_free(self):
        m = {'b': np.ones((3, 3), np.float32), 'a': np.zeros((2, 3), np.float32)}
        self.assertEqual(DG.mesh_digest(m), DG.mesh_digest({'a': m['a'], 'b': m['b']}))
        self.assertEqual(DG.mesh_digest(m), DG.mesh_digest({'a.001': m['a'], 'b': m['b']}))
        m2 = dict(m, b=m['b'].copy())
        m2['b'][0, 0] = np.nextafter(np.float32(1), np.float32(2))
        self.assertNotEqual(DG.mesh_digest(m), DG.mesh_digest(m2))

    def test_material_digest_ignores_node_order_and_names(self):
        n1 = {'type': 'ShaderNodeBsdfPrincipled', 'label': '', 'inputs': {'0:Base Color': [0.5, 0.5, 0.5, 1.0]},
              'props': {'image': 'skin.001'}}
        n2 = {'type': 'ShaderNodeOutputMaterial', 'label': '', 'inputs': {}, 'props': {}}
        d1 = {'nodes': [n1, n2], 'links': [[0, 'BSDF', 1, 'Surface']]}
        d2 = {'nodes': [n2, dict(n1, props={'image': 'skin'})], 'links': [[1, 'BSDF', 0, 'Surface']]}
        self.assertEqual(DG.material_digest(d1), DG.material_digest(d2))
        d3 = {'nodes': [n1, n2], 'links': []}
        self.assertNotEqual(DG.material_digest(d1), DG.material_digest(d3))
        n1b = dict(n1, inputs={'0:Base Color': [0.50000001, 0.5, 0.5, 1.0]})  # the same float32 value
        self.assertEqual(DG.material_digest({'nodes': [n1b, n2], 'links': d1['links']}), DG.material_digest(d1))

    def test_shot_digest_drops_timing(self):
        s = {'view': 'front', 'camera': {'lens_mm': 85.0}, 'render_s': 1.2, 'file': '/x/a.png'}
        self.assertEqual(DG.shot_digest(s), DG.shot_digest(dict(s, render_s=9.9, file='/y/b.png')))
        self.assertNotEqual(DG.shot_digest(s), DG.shot_digest(dict(s, view='left34')))


class Tiers(unittest.TestCase):
    """REVIEW1 must-fix 9: W equal bytes on one box, 1e-9 across machines; float64 rest 1e-6 mm; float32 equal bytes
    on one box, <= 2 ulp across machines; against the DNA import <= 1 um."""

    def test_w(self):
        rng = np.random.default_rng(0)
        W = rng.random((15, 29))
        self.assertTrue(DG.check('W', W, W.copy(), same_box=True)['ok'])
        W2 = W + 1e-12
        self.assertFalse(DG.check('W', W, W2, same_box=True)['ok'])
        self.assertTrue(DG.check('W', W, W2, same_box=False)['ok'])
        self.assertFalse(DG.check('W', W, W + 2e-9, same_box=False)['ok'])

    def test_rest64_mm(self):
        R = np.random.default_rng(1).random((100, 3)) * 100
        self.assertTrue(DG.check('rest64_mm', R, R + 9e-7, same_box=False)['ok'])
        self.assertFalse(DG.check('rest64_mm', R, R + 2e-6, same_box=False)['ok'])
        self.assertFalse(DG.check('rest64_mm', R, R + 1e-12, same_box=True)['ok'])

    def test_float32_ulp(self):
        a = np.array([1.0, -1.0, 0.0, 123.456, -0.0], np.float32)
        b = a.copy()
        self.assertTrue(DG.check('float32', a, b, same_box=True)['ok'])
        two = a.copy()
        for _ in range(2):
            two = np.nextafter(two, np.float32(np.inf))
        r = DG.check('float32', a, two, same_box=False)
        self.assertTrue(r['ok'], r)
        self.assertEqual(r['max_ulp'], 2)
        three = np.nextafter(two, np.float32(np.inf))
        self.assertFalse(DG.check('float32', a, three, same_box=False)['ok'])
        self.assertFalse(DG.check('float32', a, two, same_box=True)['ok'])
        self.assertEqual(int(DG.ulp_distance_f32(np.float32(0.0), np.float32(-0.0))), 0)
        self.assertEqual(int(DG.ulp_distance_f32(np.float32(-1e-45), np.float32(1e-45))), 2)   # across zero
        self.assertFalse(DG.check('float32', a, a.astype(np.float64), same_box=False)['ok'])  # dtype rule

    def test_dna_import(self):
        V = np.random.default_rng(2).random((50, 3)).astype(np.float32)
        self.assertTrue(DG.check('dna_import_m', V, V + 9e-7, same_box=True)['ok'])
        self.assertFalse(DG.check('dna_import_m', V, V + 2e-6, same_box=False)['ok'])

    def test_unknown_tier_and_shape(self):
        with self.assertRaises(KeyError):
            DG.check('rest32', np.zeros(3), np.zeros(3), True)
        self.assertFalse(DG.check('W', np.zeros(3), np.zeros(4), True)['ok'])


if __name__ == '__main__':
    unittest.main()
