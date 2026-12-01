"""Tests of p16_cac (PREREG P16 amendment A2.4 (ii) / A2.5). Plain numpy, temporary folders only.
    python -I scene_server/tests/test_p16_cac.py -v      (from the repo root)"""
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import zipfile
from contextlib import redirect_stdout

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p16_cac as C  # noqa: E402


def spec_cac(arrays):
    """The A2.5 byte string, built here independently of p16_cac."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.asarray(arrays[k])
        raw = np.ascontiguousarray(a).tobytes()
        h.update(k.encode() + b'\0' + a.dtype.str.encode() + b'\0' + ','.join(map(str, a.shape)).encode() + b'\0'
                 + len(raw).to_bytes(8, 'little') + raw)
    return h.hexdigest()


class CacTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='p16cac_')

    def tearDown(self):
        shutil.rmtree(self.d)

    def save(self, name, arrays):
        p = os.path.join(self.d, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez(p, **arrays)
        return p

    def base(self):
        rng = np.random.default_rng(3)
        return {'MHHair_scalp__position': rng.random((50, 3)).astype(np.float32), 'kept__main': np.arange(7, dtype=np.int64),
                'baby__r_bary': rng.random((4, 3)), 'flag': np.array(True), 'empty': np.zeros((2, 0), np.float64)}

    def test_matches_the_spec_bytes(self):
        a = self.base()
        self.assertEqual(C.cac(self.save('a.npz', a)), spec_cac(a))

    def test_known_vector(self):
        p = self.save('k.npz', {'b': np.array([1, 2], '<i4'), 'a': np.array(1.5, '<f8')})
        raw_a, raw_b = np.array(1.5, '<f8').tobytes(), np.array([1, 2], '<i4').tobytes()
        want = hashlib.sha256(b'a\0<f8\0\0' + (8).to_bytes(8, 'little') + raw_a
                              + b'b\0<i4\0002\0' + (8).to_bytes(8, 'little') + raw_b).hexdigest()
        self.assertEqual(C.cac(p), want)

    def test_order_and_timestamp_do_not_matter(self):
        a = self.base()
        p1 = self.save('one.npz', a)
        time.sleep(2.1)                                   # zip timestamps have 2 s resolution
        p2 = self.save('two.npz', dict(reversed(list(a.items()))))
        self.assertNotEqual(C.file_sha256(p1), C.file_sha256(p2))
        self.assertEqual(C.cac(p1), C.cac(p2))

    def test_fortran_order_is_canonicalised(self):
        a = self.base()
        b = dict(a)
        b['MHHair_scalp__position'] = np.asfortranarray(a['MHHair_scalp__position'])
        self.assertEqual(C.cac(self.save('c.npz', a)), C.cac(self.save('f.npz', b)))

    def test_one_ulp_changes_it(self):
        a = self.base()
        b = dict(a)
        v = a['MHHair_scalp__position'].copy()
        v[3, 1] = np.nextafter(v[3, 1], np.float32(2))
        b['MHHair_scalp__position'] = v
        self.assertNotEqual(C.cac(self.save('a.npz', a)), C.cac(self.save('b.npz', b)))

    def test_shape_dtype_and_key_matter(self):
        x = np.arange(6, dtype='<i4')
        ref = C.cac(self.save('r.npz', {'x': x.reshape(2, 3)}))
        self.assertNotEqual(ref, C.cac(self.save('s.npz', {'x': x.reshape(3, 2)})))
        self.assertNotEqual(ref, C.cac(self.save('t.npz', {'x': x.view('<f4').reshape(2, 3)})))
        self.assertNotEqual(ref, C.cac(self.save('u.npz', {'y': x.reshape(2, 3)})))

    def test_object_arrays_are_refused(self):
        p = self.save('o.npz', {'o': np.array([{'a': 1}], dtype=object)})
        with self.assertRaises(ValueError):
            C.cac(p)

    def test_member_order_inside_the_zip(self):
        a = self.base()
        p1 = self.save('z1.npz', a)
        p2 = os.path.join(self.d, 'z2.npz')
        with zipfile.ZipFile(p1) as zi, zipfile.ZipFile(p2, 'w') as zo:
            for n in reversed(zi.namelist()):
                zo.writestr(n, zi.read(n))
        self.assertEqual(C.cac(p1), C.cac(p2))


class PinsTest(unittest.TestCase):
    """make_pins and check on a fake golden folder laid out like the step-1 golden."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='p16pins_')
        self.gold = os.path.join(self.d, 'gold')
        self.box = os.path.join(self.d, 'box')
        rng = np.random.default_rng(5)
        self.arr = {'afro_4b.npz': {'MHHair__position': rng.random((20, 3)).astype(np.float32), 'kept__main': np.arange(4)},
                    'lash.npz': {'trace_lashes_1.0': rng.random((9, 3)).astype(np.float32)}}
        self.doc = {'hair': {'f1/afro_4b': {'arrays_file': None}}, 'lash': {}}
        for name, a in self.arr.items():
            p = os.path.join(self.gold, 'golden_arrays', 'f1', name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez(p, **a)
            rec = {'path': f'/elsewhere/golden/golden_arrays/f1/{name}', 'sha256': C.file_sha256(p), 'keys': len(a)}
            if name == 'lash.npz':
                self.doc['lash_arrays_file'] = rec
            else:
                self.doc['hair']['f1/afro_4b']['arrays_file'] = rec
        self.write_doc()
        self.out = os.path.join(self.d, 'pins.json')

    def tearDown(self):
        shutil.rmtree(self.d)

    def write_doc(self):
        os.makedirs(os.path.join(self.gold, 'golden'), exist_ok=True)
        with open(os.path.join(self.gold, 'golden', 'f1.json'), 'w') as f:
            json.dump(self.doc, f)

    def test_pins_ok(self):
        res, err = C.make_pins(self.gold, ['f1'], self.out)
        self.assertEqual(err, [])
        self.assertEqual(sorted(res['faces']['f1']), ['afro_4b.npz', 'lash.npz'])
        for name, a in self.arr.items():
            self.assertEqual(res['faces']['f1'][name], spec_cac(a))
        self.assertTrue(os.path.isfile(self.out))

    def test_pins_refuse_a_changed_file(self):
        p = os.path.join(self.gold, 'golden_arrays', 'f1', 'lash.npz')
        np.savez(p, **{'trace_lashes_1.0': np.zeros((9, 3), np.float32)})
        res, err = C.make_pins(self.gold, ['f1'], self.out)
        self.assertTrue(any('sha256 differs' in e for e in err))
        self.assertFalse(os.path.exists(self.out))

    def test_pins_refuse_missing_face_file_and_foreign_path(self):
        os.remove(os.path.join(self.gold, 'golden_arrays', 'f1', 'afro_4b.npz'))
        self.doc['lash_arrays_file']['path'] = '/x/golden/golden_difflocks_local/f1/lash.npz'
        self.write_doc()
        res, err = C.make_pins(self.gold, ['f1', 'nobody'], self.out)
        self.assertTrue(any('afro_4b.npz: missing' in e for e in err))
        self.assertTrue(any('outside golden_arrays' in e for e in err))
        self.assertTrue(any('nobody: no golden JSON' in e for e in err))
        self.assertFalse(os.path.exists(self.out))

    def test_pins_refuse_a_face_without_records(self):
        self.doc = {'hair': {}, 'lash': {}}
        self.write_doc()
        _res, err = C.make_pins(self.gold, ['f1'], self.out)
        self.assertTrue(any('records no array file' in e for e in err))

    def test_check_equal_differs_missing(self):
        C.make_pins(self.gold, ['f1'], self.out)
        sha = C.file_sha256(self.out)
        bdir = os.path.join(self.box, 'golden_arrays', 'f1')
        os.makedirs(bdir)
        a = dict(self.arr['afro_4b.npz'])
        np.savez(os.path.join(bdir, 'afro_4b.npz'), **dict(reversed(list(a.items()))))     # same content, other file
        res, err = C.check(self.out, sha, self.box, ['f1'], os.path.join(self.d, 'chk.json'))
        self.assertIsNone(err)
        self.assertEqual(res['faces']['f1'], {'afro_4b.npz': 'equal', 'lash.npz': 'missing'})
        self.assertEqual(res['valid']['f1'], ['afro_4b.npz'])
        v = a['MHHair__position'].copy()
        v[0, 0] = np.nextafter(v[0, 0], np.float32(2))
        a['MHHair__position'] = v
        np.savez(os.path.join(bdir, 'afro_4b.npz'), **a)
        res, err = C.check(self.out, sha, self.box, ['f1'], os.path.join(self.d, 'chk.json'))
        self.assertEqual(res['faces']['f1']['afro_4b.npz'], 'differs')
        self.assertEqual(res['valid']['f1'], [])

    def test_check_refuses_a_wrong_pins_sha_or_face(self):
        C.make_pins(self.gold, ['f1'], self.out)
        _res, err = C.check(self.out, '0' * 64, self.box, ['f1'], os.path.join(self.d, 'chk.json'))
        self.assertIn('sha256 differs', err)
        _res, err = C.check(self.out, C.file_sha256(self.out), self.box, ['f2'], os.path.join(self.d, 'chk.json'))
        self.assertIn('not in the pins file', err)

    def test_cli_exit_codes(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(C.main(['pins', self.gold, self.out, 'f1']), 0)
            sha = C.file_sha256(self.out)
            self.assertEqual(C.main(['check', self.out, sha, self.box, os.path.join(self.d, 'c.json'), 'f1']), 0)
            self.assertEqual(C.main(['check', self.out, '1' * 64, self.box, os.path.join(self.d, 'c.json'), 'f1']), 2)
            self.assertEqual(C.main(['pins', self.gold, os.path.join(self.d, 'p2.json'), 'zz']), 2)
            self.assertEqual(C.main(['bogus']), 2)
        self.assertIn('sha256 ' + sha, buf.getvalue())


if __name__ == '__main__':
    unittest.main()
