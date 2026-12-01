"""M1 item 1: identity_v2.1 in the face authority (v2.1 adopted by the coordinator at 22:19 EST).
Plain Python on the laptop with the real libraries (D:).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_face_v21_test.py

  AllV21Faces    every one of the 1,799 v2.1 faces (s075): the rest32 of load_face (through the authority) equals
                 s075/identities/rest/<id>.f32 byte for byte while e2lib's load_face_weights and load_level fail on any
                 v2.1 state; the loader sees one held-back face (L2_0865: no state at s 0.75); counts and the per-load
                 cost are printed
  Rest64         rest64 = Model.rest(W) + Dtr @ T_place (T_place = the v2 delta + the offset) is within the 1e-6 mm tier
                 of rest_from_presets' own float64 and 2 ulp of rest32, unedited and edited
  Refusals       a tampered coefficient, a tampered offset (alone, by its z, and with the coefficients made to match), a
                 tampered v2 delta with the coefficients made to match, a state drawn at s 0.5, another basis sha256,
                 a malformed offset block, another offset rule, another person's k, a v2 state in the v2.1 library, a
                 changed basis file or held_back.json, the held-back person (new work and replay); the tamper copies
                 are on D:, never in /tmp (library_copy_dir)
  Loaders        e2lib.load_face_weights and load_level never see a v2.1 state: unedited, edited, the generator endpoint
                 and a rebuild; a mutant that reads v2.1 W through load_face_weights is caught
  Edits          an edited v2.1 face keeps T_place exactly (version e2_face_edit_v21, with the basis sha256 and s): its
                 coefficients are the mix's + the v2 deltas + the offset in rebuild21's order, bit for bit; its rest
                 moves by Dtr @ T_place; mix_region and fit_measured are refused (placed)
  NoCollision    v1, v2 and v2.1 of one id never share a ref, a cache key, a part key or a digest set; v2.1 L0 is not
                 v1 L0 (the same W, another rest, T_place = the offset); a v2.1 record never rebuilds as v2
  Table          v2 is flagged "identity_v2 (superseded 12 Nov)" and is no start source; start_library() gives v2.1
                 (its start table pinned: part B item 3, m1_start_v21_test) and refuses it while START_REFUSED names
                 it or without a start table; the backend self test opens the v2.1 pins
  Mutants        dropping the offset from T_place (rest64), from the edited state, or from an unedited load is caught
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m0_common import B, C, DG, Driver, data_ok, face_authority, new_server  # noqa: E402  (BLAS env first)
import json  # noqa: E402
import hashlib  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
from m1_face_v2_test import (DATA_WHY, GUARD_PASSES, D_ROOT, fs_of, library_copy_dir, on_d, on_d_why,  # noqa: E402
                              rest64_ok, rest64_presets)

FL = B.FL
V21LIB = FL.library_root('identity_v21')
V2LIB = FL.library_root('identity_v2')
LEVELS = ('L0', 'L1', 'L2', 'L3')
HELD = ('L2_0865',)
SAMPLE = ('L2_0078', 'L2_0887', 'L1_0005', 'L3_0200', 'L0_0001', 'L2_0306')
SUMS = {'face.adjust_eye_height': 1.25, 'face.adjust_nose_width': -0.8}


def v21_ok():
    return data_ok() and os.path.isfile(os.path.join(V21LIB, 'held_back.json')) and \
        os.path.isfile(os.path.join(V2LIB, 'placement_table_v2.json'))


V21_WHY = (DATA_WHY + f', or {V21LIB}/held_back.json or {V2LIB}/placement_table_v2.json is missing '
           '(set $CHARGEN_MH_LIB_V21 and $CHARGEN_MH_LIB_V2 to the v2.1 and v2 libraries)')


def ids(level):
    d = os.path.join(V21LIB, 'identities', level)
    return sorted(i for i in os.listdir(d) if os.path.isfile(os.path.join(d, i, 'state.json')))


@contextmanager
def e2lib_never_sees_v21():
    """e2lib's readers fail on a v2.1 state (what WP4's guard patch will make them do) and record the call: a caller
    that swallows the exception is still caught by the list."""
    import e2lib as E
    seen, real = [], E.load_face_weights

    def weights(model, face, *a, **kw):
        if isinstance(face, dict) and face.get('version') == 'identity_v21':
            seen.append(('load_face_weights', face.get('id')))
            raise AssertionError('e2lib.load_face_weights got a v2.1 state')
        return real(model, face, *a, **kw)

    def level(*a, **kw):
        seen.append(('load_level', a[1:2]))
        raise AssertionError('e2lib.load_level was called')
    with mock.patch.object(E, 'load_face_weights', weights), mock.patch.object(E, 'load_level', level):
        yield seen


class TempV21(object):
    """A copy of the v2.1 library's pinned files (s075 and the basis one folder up) and a few states in a private
    folder on D: (library_copy_dir), to tamper with."""

    def __init__(self, faces):
        self._patches = []
        self.top = library_copy_dir('m1v21-')
        self.root = os.path.join(self.top, 's075')
        os.makedirs(self.root)
        shutil.copy(os.path.join(V21LIB, 'held_back.json'), os.path.join(self.root, 'held_back.json'))
        shutil.copy(os.path.join(V21LIB, os.pardir, 'offset_basis.json'), os.path.join(self.top, 'offset_basis.json'))
        for fid in faces:
            os.makedirs(os.path.dirname(self.path(fid)))
            shutil.copy(os.path.join(V21LIB, 'identities', fid[:2], fid, 'state.json'), self.path(fid))

    def path(self, fid):
        return os.path.join(self.root, 'identities', fid.split('_')[0], fid, 'state.json')

    def edit(self, fid, fn):
        with open(self.path(fid)) as f:
            st = json.load(f)
        fn(st)
        with open(self.path(fid), 'w') as f:
            json.dump(st, f)

    def write_manifest(self, extra=b''):
        """WP4's manifest for this copy (review S4), with the build's absolute paths: the held-back list's and the
        basis's rows are their pins (what WP4 recorded), each state's row its bytes now, so a tampered state reaches
        the admission checks below the manifest. extra: bytes appended. Returns the file's sha256."""
        spec = FL.LIBRARIES['identity_v21']
        fn, _, built = spec['manifest']
        rows = [(spec['basis'][1], os.path.join(os.path.dirname(built), 'offset_basis.json')),
                (spec['held_back'][1], os.path.join(built, 'held_back.json'))]
        for dp, _, names in sorted(os.walk(os.path.join(self.root, 'identities'))):
            if 'state.json' in names:
                p = os.path.join(dp, 'state.json')
                rows.append((FL.file_sha256(p), os.path.join(built, os.path.relpath(p, self.root))))
        data = ''.join(f'{h}  {p}\n' for h, p in rows).encode() + extra
        with open(os.path.join(self.root, fn), 'wb') as f:
            f.write(data)
        return hashlib.sha256(data).hexdigest()

    def libs(self, pin=None):
        """Libraries over the copy, the manifest pin patched to `pin` (default: a manifest written now) until
        close()."""
        spec = FL.LIBRARIES['identity_v21']
        fn, _, built = spec['manifest']
        p = mock.patch.dict(spec, {'manifest': (fn, pin or self.write_manifest(), built)})
        p.start()
        self._patches.append(p)
        return FL.Libraries({'identity_v1': B.MH_LIB, 'identity_v2': V2LIB, 'identity_v21': self.root})

    def close(self):
        while self._patches:
            self._patches.pop().stop()
        shutil.rmtree(self.top, ignore_errors=True)


@unittest.skipUnless(v21_ok(), V21_WHY)
class AllV21Faces(unittest.TestCase):
    def test_every_v21_rest_equals_the_library_file(self):
        fa = B.FaceAuthority()
        n, t_load, t_eval, by_level = 0, 0.0, 0.0, {}
        with e2lib_never_sees_v21() as seen:
            for lv in LEVELS:
                for fid in ids(lv):
                    t0 = time.time()
                    lf = fa.load('identity_v21', fid)
                    t1 = time.time()
                    ev = fa.evaluate(fs_of(lf.ref))
                    t2 = time.time()
                    want = np.fromfile(os.path.join(V21LIB, 'identities', 'rest', fid + '.f32'), '<f4')
                    self.assertEqual(ev.rest.tobytes(), want.tobytes(), fid)
                    self.assertEqual(ev.source, lf.ref, fid)
                    self.assertTrue(ev.placed, fid)
                    self.assertEqual(ev.flags, (), fid)
                    self.assertEqual(ev.version, 'identity_v21', fid)
                    n += 1
                    t_load += t1 - t0
                    t_eval += t2 - t1
                    by_level[lv] = by_level.get(lv, 0) + 1
                    fa._cache.clear()
                    fa.libs._faces.clear()
        self.assertEqual(seen, [])
        self.assertEqual(n, 1799)
        self.assertEqual(by_level, {'L0': 200, 'L1': 200, 'L2': 1199, 'L3': 200})
        lib = fa.libs.library('identity_v21')
        self.assertEqual(sorted(lib.held), list(HELD))
        with self.assertRaises(FL.FaceLibraryError) as cm:
            fa.load('identity_v21', 'L2_0865')
        self.assertIn('held back from new work', str(cm.exception))
        print(f'\nv2.1 rest32 == library file for {n} faces; held back seen by the loader: {len(lib.held)} '
              f'({", ".join(sorted(lib.held))}); per load (read + version dispatch + rebuild21 + T_place) '
              f'{1000 * t_load / n:.1f} ms, per evaluation (rest_from_presets + head checks) {1000 * t_eval / n:.1f} ms',
              flush=True)


@unittest.skipUnless(v21_ok(), V21_WHY)
class Rest64(unittest.TestCase):
    def test_unedited_and_edited_v21_faces(self):
        fa = face_authority()
        worst = 0.0
        for fid in SAMPLE:
            lf = fa.load('identity_v21', fid)
            for fs in (fs_of(lf.ref), fs_of(lf.ref, sum={'face.adjust_eye_height': 1.5, 'face.adjust_jaw_width': -2.0})):
                ev = fa.evaluate(fs)
                ok, a, b = rest64_ok(fa, ev)
                self.assertTrue(ok, (fid, a, b))
                worst = max(worst, a['max_abs'])
        print(f'\nv2.1 rest64 vs rest_from_presets float64: worst {worst:.3g} mm (tier 1e-6 mm)', flush=True)


@unittest.skipUnless(v21_ok(), V21_WHY)
@unittest.skipUnless(on_d(B.MH_LIB, V2LIB, V21LIB), on_d_why(B.MH_LIB, V2LIB, V21LIB))
class Refusals(unittest.TestCase):
    def setUp(self):
        self.t = TempV21(['L2_0078', 'L0_0001', 'L2_0887'])
        self.addCleanup(self.t.close)

    def refused(self, fid, words, **kw):
        libs = self.t.libs()
        with self.assertRaises(FL.FaceLibraryError) as cm:
            libs.load(kw.pop('library', 'identity_v21'), fid, **kw)
        self.assertIn(words, str(cm.exception))
        self.assertNotIn(self.t.top, str(cm.exception))                  # no paths in the text
        return str(cm.exception)

    def test_the_copies_live_on_d(self):
        """MUST 1 of the items 8+1 review: TempV21's copies (states, held_back.json, offset_basis.json) are on D: in a
        0700 folder, never in /tmp; a folder off D: is refused before anything is copied."""
        for p in (self.t.top, os.path.join(self.t.top, 'offset_basis.json'),
                  os.path.join(self.t.root, 'held_back.json'), self.t.path('L2_0078')):
            self.assertTrue(os.path.realpath(p).startswith(D_ROOT), p)
        self.assertEqual(os.stat(self.t.top).st_mode & 0o777, 0o700)
        before = set(os.listdir('/tmp'))
        with mock.patch.dict(os.environ, {'CHARGEN_TEST_TMP': '/tmp'}):
            with self.assertRaises(RuntimeError) as cm:
                TempV21(['L2_0078'])
        self.assertIn('must be a folder on D:', str(cm.exception))
        self.assertEqual({n for n in set(os.listdir('/tmp')) - before if n.startswith('m1v21-')}, set())

    def test_the_untouched_copy_loads(self):
        libs = self.t.libs()
        lf = libs.load('identity_v21', 'L2_0078')
        self.assertTrue(lf.placed)
        self.assertEqual(lf.version, 'identity_v21')
        self.assertFalse(lf.t_place[FL.ANCHOR_PATCH].any())
        np.testing.assert_array_equal(lf.t_place, FL.t_place_of(lf.state) + FL.t_offset_of(lf.offset['offset_cm']))
        self.assertEqual(lf.offset['s'], 0.75)
        self.assertEqual(lf.offset['basis_sha256'], FL.LIBRARIES['identity_v21']['basis'][2])
        l0 = libs.load('identity_v21', 'L0_0001')                        # L0: no v2 delta, the offset alone
        self.assertEqual(l0.placement['groups_placed'], [])
        np.testing.assert_array_equal(l0.t_place, FL.t_offset_of(l0.offset['offset_cm']))
        self.assertGreater(float(np.abs(l0.t_place).max()), 0.5)        # 7.3 mm: cm units

    def test_a_tampered_coefficient(self):
        def f(st):
            st['coeffs'][7] += 1e-9
        self.t.edit('L2_0078', f)
        self.refused('L2_0078', 'is not its weights + placement + offset')

    def test_a_tampered_offset_alone_or_by_its_z(self):
        def f(st):
            st['offset']['offset_cm']['7+8'][1] += 0.01
        self.t.edit('L2_0078', f)
        self.refused('L2_0078', 'the stored offset is not the one its seed, person, attempt and s draw')

        def g(st):
            st['offset']['z'][0] += 0.1
        self.t.edit('L0_0001', g)
        self.refused('L0_0001', 'the stored offset is not the one')

    def test_a_tampered_offset_with_matching_coefficients(self):
        V2, V21 = FL._v2(), FL._v21()
        lib = face_authority().libs.library('identity_v21')
        presets, table, blocks = lib.verifier()

        def f(st):                                # the coefficients rebuilt from the tampered offset, as rebuild21 adds it
            st['offset']['offset_cm']['7+8'][1] += 0.01
            v, _ = V2.rebuild2(st, presets, None)
            st['coeffs'] = V21.apply_offset(v, blocks, st['offset']['offset_cm'])
        self.t.edit('L2_0078', f)
        self.refused('L2_0078', 'is not its weights + placement + offset')

    def test_a_tampered_delta_with_matching_coefficients(self):
        """The v2.1 twin of m1_face_v2_test's (review of items 8+1, S2; it kills the mutant FL3, which drops the
        recomputed-delta comparison): a v2 delta tampered and the coefficients rebuilt from it as rebuild21 adds it
        (the stored deltas, then the stored offset). The offset still matches its draw; the recomputed delta does
        not."""
        V2, V21 = FL._v2(), FL._v21()
        presets, _, blocks = face_authority().libs.library('identity_v21').verifier()

        def f(st):
            self.assertIn('7+8', st['placement']['groups_placed'])
            st['placement']['delta_cm']['7+8'][1] += 0.01
            v, _ = V2.rebuild2(st, presets, None)
            st['coeffs'] = V21.apply_offset(v, blocks, st['offset']['offset_cm'])
        self.t.edit('L2_0078', f)
        msg = self.refused('L2_0078', 'a stored delta differs from the recomputed one')
        self.assertIn('by 0.01 cm', msg)

    def test_a_state_drawn_at_another_s(self):
        src = os.path.join(V21LIB, os.pardir, 's050', 'identities', 'L2', 'L2_0078', 'state.json')
        shutil.copy(src, self.t.path('L2_0078'))
        self.refused('L2_0078', "drawn at s 0.5, not this library's 0.75")

    def test_another_basis_rule_or_block(self):
        cases = [(lambda st: st['offset'].__setitem__('basis_sha256', '0' * 64), 'drawn with another offset basis'),
                 (lambda st: st['offset'].__setitem__('rule', 'person_joint_offset_v0'), 'offset rule'),
                 (lambda st: st['offset']['offset_cm'].pop('0'), 'the offset block is malformed'),
                 (lambda st: st['offset']['offset_cm'].__setitem__('19', [0.0, 0.0, 0.0]), 'malformed'),
                 (lambda st: st.__setitem__('k', 79), "and person 79, not its id's"),
                 (lambda st: st.__setitem__('draw_version', 'identity_v2'), 'draw version')]
        for fn, words in cases:
            self.t = TempV21(['L2_0078'])
            self.addCleanup(self.t.close)
            self.t.edit('L2_0078', fn)
            self.refused('L2_0078', words)

    def test_a_v2_state_in_the_v21_library(self):
        shutil.copy(os.path.join(V2LIB, 'identities', 'L2', 'L2_0887', 'state.json'), self.t.path('L2_0887'))
        self.refused('L2_0887', "state version 'identity_v2' is not this library's 'identity_v21'")

    def test_a_changed_basis_or_held_back_file(self):
        p = os.path.join(self.t.top, 'offset_basis.json')
        with open(p) as f:
            b = json.load(f)
        b['Xc'][0][0] += 1e-6
        with open(p, 'w') as f:
            json.dump(b, f)
        msg = self.refused('L2_0078', 'offset_basis.json has sha256')
        self.assertIn('not the pinned 130fa6ea447026ad', msg)
        os.remove(p)
        self.refused('L2_0078', 'offset_basis.json is missing')
        with open(os.path.join(self.t.root, 'held_back.json'), 'a') as f:
            f.write('\n')
        with self.assertRaises(FL.FaceLibraryError) as cm:
            self.t.libs().library('identity_v21')
        self.assertIn('held_back.json has sha256', str(cm.exception))

    def test_the_held_back_person(self):
        msg = self.refused('L2_0865', 'held back from new work')
        self.assertIn('all 40 attempts of person 865 at s 0.75 were refused (v21_mesh_blink 40); no face was '
                      'written (held_back.json)', msg)
        self.refused('L2_0865', 'held back from new work', replay=True, sha256='0' * 64)   # no state: nothing to replay
        self.refused('L2_0866', 'no stored face')                       # not held back, not in the copy

    def test_backend_load_face(self):
        s, b = new_server(mode='generator')
        out = b.load_face('L2_0078', 'identity_v21')
        self.assertEqual((out['version'], out['flags'], out['placed']), ('identity_v21', [], True))
        R = B._refused()
        s2, b2 = new_server(mode='generator')
        with self.assertRaises(R) as cm:
            b2.load_face('L2_0865', 'identity_v21')
        self.assertIn('held back from new work', str(cm.exception))
        self.assertNotIn('load_face', b2.gen)


@unittest.skipUnless(v21_ok(), V21_WHY)
class Loaders(unittest.TestCase):
    def test_e2lib_readers_never_see_a_v21_state(self):
        fa = B.FaceAuthority()
        face_authority()._cache.clear()                                 # the generator part below evaluates afresh
        with e2lib_never_sees_v21() as seen:
            for fid in ('L2_0078', 'L0_0001', 'L3_0200'):
                lf = fa.load('identity_v21', fid)
                fa.evaluate(fs_of(lf.ref))
                fa.evaluate(fs_of(lf.ref, sum=SUMS))
            s, b = new_server(mode='generator')
            b.load_face('L1_0005', 'identity_v21')
            d = Driver(s)
            d.cell([('face.adjust_nose_width', {'delta_mm': 1.0})])
            same, detail, text = s.verify_replay()
            self.assertTrue(same, detail)
            rb = b.rebuild(text)
            self.assertEqual(rb['digests'], b.digests())
        self.assertEqual(seen, [])

    def test_a_mutant_reading_v21_through_load_face_weights_is_caught(self):
        import e2lib as E
        fa = B.FaceAuthority()
        lf = fa.load('identity_v21', 'L2_0078')
        with mock.patch.object(B.FaceAuthority, 'library_weights', lambda self, lf: E.load_face_weights(self.model, lf.state)):
            with e2lib_never_sees_v21() as seen:
                with self.assertRaises(AssertionError):
                    fa.evaluate(fs_of(lf.ref))
        self.assertEqual(seen, [('load_face_weights', 'L2_0078')])

    def test_the_weights_are_the_states_and_v1s(self):
        """W read from the v2.1 state equals e2lib's reading of the v1 state of the same id (v2.1 keeps v1's draw)."""
        import e2lib as E
        fa = face_authority()
        for fid in ('L2_0078', 'L0_0001', 'L3_0200', 'L1_0005'):
            l21, l1 = fa.load('identity_v21', fid), fa.load('identity_v1', fid)
            self.assertEqual(fa.library_weights(l21).tobytes(), E.load_face_weights(fa.model, l1.state).tobytes())


@unittest.skipUnless(v21_ok(), V21_WHY)
class Edits(unittest.TestCase):
    def test_edited_v21_keeps_t_place(self):
        import e2lib  # noqa: F401  (first: e2lib puts face_model's folder on sys.path, so the test runs alone; S6)
        import face_model as FM
        V2, V21 = FL._v2(), FL._v21()
        fa = face_authority()
        _, _, blocks = fa.libs.library('identity_v21').verifier()
        for fid in ('L2_0078', 'L3_0200', 'L1_0005', 'L0_0001'):
            l1, l21 = fa.load('identity_v1', fid), fa.load('identity_v21', fid)
            e1, e21 = fa.evaluate(fs_of(l1.ref, sum=SUMS)), fa.evaluate(fs_of(l21.ref, sum=SUMS))
            self.assertEqual(e21.version, 'e2_face_edit_v21')
            self.assertEqual(e21.state['source'], l21.ref)
            self.assertEqual(e21.state['t_place_sha256'], DG.array_digest(l21.t_place))
            self.assertEqual(e21.state['offset_basis_sha256'], FL.LIBRARIES['identity_v21']['basis'][2])
            self.assertEqual(e21.state['offset_s'], 0.75)
            self.assertEqual(e1.W.tobytes(), e21.W.tobytes())            # the same edit of the same weights
            # bit for bit: the mix's coefficients + the v2 deltas, then the offset (rebuild21's order)
            v = [float(x) for x in e1.state['coeffs']]
            for key in l21.placement['groups_placed']:
                V2.apply_delta(v, blocks, FL.group_patches(key), l21.placement['delta_cm'][key])
            v = V21.apply_offset(v, blocks, l21.offset['offset_cm'])
            self.assertEqual(e21.state['coeffs'], v, fid)
            for p in range(FL.N_PATCHES):
                s0 = blocks[p][0] + FM.TRANS_AT
                t1, t2 = np.array(e1.state['coeffs'][s0:s0 + 3]), np.array(e21.state['coeffs'][s0:s0 + 3])
                np.testing.assert_allclose(t2 - t1, l21.t_place[p], rtol=0, atol=1e-12)
            moved = rest64_presets(e21.state, fa.model.M) - rest64_presets(e1.state, fa.model.M)
            np.testing.assert_allclose(moved, fa.model.Dtr @ l21.t_place, rtol=0, atol=1e-9)
            self.assertTrue(rest64_ok(fa, e21)[0])

    def test_mix_region_and_fit_refused_on_a_v21_face(self):
        fa = face_authority()
        lf = fa.load('identity_v21', 'L2_0078')
        with self.assertRaises(B.PlacedFaceRefusal) as cm:
            fa.evaluate(fs_of(lf.ref, fit={'eye_height_mm': 1.0}))
        self.assertEqual(str(cm.exception), B.FIT_PLACED_TEXT)
        with self.assertRaises(B.PlacedFaceRefusal):
            fa.evaluate(fs_of(lf.ref, mix={'nose': {'preset': fa.presets()[0], 'share': 0.3}}))
        s, b = new_server(mode='generator')
        b.load_face('L2_0078', 'identity_v21')
        k0 = b.live.key
        r = Driver(s).one('face.mix_region', region='nose', preset=fa.presets()[0], share=0.3)
        self.assertEqual(r.get('error'), B.mix_refusal_text())
        self.assertEqual(b.update_face().key, k0)


@unittest.skipUnless(v21_ok(), V21_WHY)
class NoCollision(unittest.TestCase):
    def test_v1_v2_and_v21_of_one_id(self):
        fa = face_authority()
        for fid in ('L2_0078', 'L0_0001', 'L3_0200'):
            lfs = [fa.load(lib, fid) for lib in ('identity_v1', 'identity_v2', 'identity_v21')]
            evs = [fa.evaluate(fs_of(lf.ref)) for lf in lfs]
            self.assertEqual(len({lf.ref['sha256'] for lf in lfs}), 3)
            self.assertEqual(len({C.spec_key({'fs': ev.fs}) for ev in evs}), 3)
            self.assertEqual([ev.flags for ev in evs], [(FL.V1_FLAG,), (FL.V2_FLAG,), ()])
            self.assertEqual(len({ev.w_digest for ev in evs}), 1, fid)  # one draw, three placements
            self.assertNotEqual(evs[2].key, evs[0].key, fid)            # v2.1 L0 is not v1 L0 (the offset moves it)
            self.assertNotEqual(evs[2].key, evs[1].key, fid)
            self.assertTrue(lfs[2].t_place.any(), fid)
            ds = []
            for lib in ('identity_v1', 'identity_v2', 'identity_v21'):
                s, b = new_server(mode='generator')
                b.load_face(fid, lib)
                ds.append((json.dumps(b.digests(), sort_keys=True, default=str),
                           dict(C.with_keys(b.specs()))['face']['key']))
            self.assertEqual(len({d[0] for d in ds}), 3, fid)
            self.assertEqual(len({d[1] for d in ds}), 3, fid)

    def test_a_v21_record_never_rebuilds_as_v2(self):
        s, b = new_server(mode='generator')
        b.load_face('L2_0078', 'identity_v21')
        Driver(s).cell([('face.adjust_nose_width', {'delta_mm': 1.0})])
        same, detail, text = s.verify_replay()
        self.assertTrue(same, detail)
        rb = b.rebuild(text)
        self.assertEqual(rb['digests'], b.digests())
        self.assertEqual(b.digests()['face']['version'], 'e2_face_edit_v21')
        b.gen['load_face'] = dict(b.gen['load_face'], library='identity_v2')    # the same id, the superseded library
        with self.assertRaises(B._refused()) as cm:
            b.rebuild(text)
        self.assertIn('not the record', str(cm.exception))


@unittest.skipUnless(v21_ok(), V21_WHY)
class Table(unittest.TestCase):
    def test_start_sources_and_flags(self):
        spec = FL.LIBRARIES
        self.assertEqual([n for n in spec if spec[n]['start_source']], ['identity_v21'])
        self.assertEqual(spec['identity_v2']['flags'], ('identity_v2 (superseded 12 Nov)',))
        self.assertEqual(spec['identity_v1']['flags'], ('v1 (R55, flag-only)',))
        self.assertEqual(spec['identity_v21']['s'], 0.75)
        self.assertEqual(FL.START_REFUSED, {})                  # part B item 3: the start table is pinned
        self.assertEqual(FL.start_library(), 'identity_v21')
        with mock.patch.dict(FL.START_REFUSED, {'identity_v21': 'refused for the test'}):
            with self.assertRaises(FL.FaceLibraryError) as cm:
                FL.start_library()
            self.assertEqual(str(cm.exception), 'refused for the test')
        with mock.patch.dict(FL.LIBRARIES['identity_v21']):
            del FL.LIBRARIES['identity_v21']['start']
            with self.assertRaises(FL.FaceLibraryError) as cm:
                FL.start_library()
            self.assertIn('no start table is pinned', str(cm.exception))
        pins = FL.Libraries().pins()
        self.assertEqual(pins['identity_v21']['basis']['basis_sha256'],
                         '5cedbe1161304084b7a2b22b842b29f55748c4b4b20279b935a4986d06b93636')
        self.assertEqual(pins['identity_v21']['held_back'],
                         '7b8daa729c02a1459f78b0f38767129390f36fe06bd1427b677ebb46aa2057ae')

    @unittest.skipUnless(on_d(B.MH_LIB, V2LIB, V21LIB), on_d_why(B.MH_LIB, V2LIB, V21LIB))
    def test_the_self_test_opens_the_v21_pins(self):
        s, b = new_server()
        self.assertEqual([p for p in b.self_test() if 'face library' in p], [])
        t = TempV21([])
        self.addCleanup(t.close)
        with open(os.path.join(t.top, 'offset_basis.json'), 'a') as f:
            f.write(' ')
        with mock.patch.object(b.face, 'libs', t.libs()):              # the shared authority gets its own back
            probs = [p for p in b.self_test() if 'face library' in p]
        self.assertEqual(len(probs), 1, probs)
        self.assertIn('face library identity_v21', probs[0])
        self.assertIn('offset_basis.json has sha256', probs[0])


@unittest.skipUnless(v21_ok(), V21_WHY)
class Mutants(unittest.TestCase):
    """Each mutant drops the offset somewhere; the checks above must catch it."""
    FACES = ('L2_0078', 'L0_0001')

    def test_t_place_without_the_offset(self):
        fa = B.FaceAuthority()
        with mock.patch.object(FL, 't_offset_of', lambda ocm: np.zeros((FL.N_PATCHES, 3))):
            caught = [not rest64_ok(fa, fa.evaluate(fs_of(fa.load('identity_v21', f).ref)))[0] for f in self.FACES]
        self.assertTrue(all(caught))

    def test_edited_state_without_the_offset(self):
        fa = B.FaceAuthority()

        def mutant(self, state, lf):              # v2's deltas only: the offset left out
            _, _, blocks = self.libs.library(lf.library).verifier()
            v = [float(x) for x in state['coeffs']]
            for key in lf.placement['groups_placed']:
                FL._v2().apply_delta(v, blocks, FL.group_patches(key), lf.placement['delta_cm'][key])
            return dict(state, coeffs=v)
        with mock.patch.object(B.FaceAuthority, 'placed_state', mutant):
            caught = []
            for f in self.FACES:
                ev = fa.evaluate(fs_of(fa.load('identity_v21', f).ref, sum={'face.adjust_eye_height': 1.0}))
                caught.append(not rest64_ok(fa, ev)[0])
        self.assertTrue(all(caught))

    def test_unedited_load_through_the_weights(self):
        fa = B.FaceAuthority()
        real = B.FaceAuthority.evaluate

        def mutant(self, fs):                     # the M0 hazard: an unedited load rebuilt from W (v1 placement)
            if fs.get('load') and not (fs.get('sum') or fs.get('mix') or fs.get('fit')):
                fs = dict(fs, sum={'face.adjust_eye_height': 0.0})        # forces face_dict(W), no T_place
                with mock.patch.object(B.FaceAuthority, 'placed_state', lambda s2, st, lf: st):
                    return real(self, fs)
            return real(self, fs)
        import placed_guard as PG
        caught = []
        with mock.patch.object(B.FaceAuthority, 'evaluate', mutant), \
                mock.patch.object(PG.PlacedGuard, 'check', GUARD_PASSES):     # the test's own detector decides
            for f in self.FACES:
                want = np.fromfile(os.path.join(V21LIB, 'identities', 'rest', f + '.f32'), '<f4')
                caught.append(fa.evaluate(fs_of(fa.load('identity_v21', f).ref)).rest.tobytes() != want.tobytes())
        self.assertTrue(all(caught))

    def test_with_the_guards_on_the_mutant_is_refused_or_detected(self):
        """The change-1 review SHOULD-1: with the guards on, the unedited load rebuilt from W is refused by them or
        detected by its rest bytes on every face, and refused on at least one."""
        fa = B.FaceAuthority()
        refused = []
        for f in self.FACES:
            lf = fa.load('identity_v21', f)
            want = np.fromfile(os.path.join(V21LIB, 'identities', 'rest', f + '.f32'), '<f4')
            with mock.patch.object(B.FaceAuthority, 'placed_state', lambda s2, st, lf: st):
                try:
                    ev = fa.evaluate(fs_of(lf.ref, sum={'face.adjust_eye_height': 0.0}))
                except B.PlacedFaceRefusal as e:
                    self.assertIn('fails its guards', str(e))
                    refused.append(f)
                    continue
            self.assertNotEqual(ev.rest.tobytes(), want.tobytes(), f)
        self.assertTrue(refused)


@unittest.skipUnless(v21_ok(), V21_WHY)
@unittest.skipUnless(on_d(B.MH_LIB, V2LIB, V21LIB), on_d_why(B.MH_LIB, V2LIB, V21LIB))
class Manifest(unittest.TestCase):
    """Review S4: every v2.1 state's bytes are WP4's (manifest_v21_s075.sha256, pinned), checked at load."""

    def copy(self, faces=('L2_0078', 'L0_0001')):
        t = TempV21(list(faces))
        self.addCleanup(t.close)
        return t

    def refused(self, libs, fid, words):
        with self.assertRaises(FL.FaceLibraryError) as cm:
            libs.load('identity_v21', fid)
        self.assertIn(words, str(cm.exception))
        self.assertNotIn('/mnt/', str(cm.exception))                     # no paths in the text
        return str(cm.exception)

    def test_the_pinned_manifest_names_every_state(self):
        spec = FL.LIBRARIES['identity_v21']
        mfst = FL.Libraries().library('identity_v21').manifest()
        self.assertEqual(len(mfst), 3601)
        on_disk = set()
        for lv in LEVELS:
            for fid in ids(lv):
                on_disk.add(f'identities/{lv}/{fid}/state.json')
        self.assertEqual({k for k in mfst if k.endswith('/state.json')}, on_disk)
        self.assertEqual(len(on_disk), 1799)
        self.assertEqual(sum(k.startswith('identities/rest/') for k in mfst), 1799)
        self.assertEqual((mfst['held_back.json'], mfst[os.path.join(os.pardir, 'offset_basis.json')]),
                         (spec['held_back'][1], spec['basis'][1]))
        self.assertFalse([k for k in mfst if 'L2_0865' in k])                 # the held-back person has no state

    def test_a_state_whose_bytes_are_not_the_manifest_s_is_refused(self):
        t = self.copy()
        pin = t.write_manifest()
        t.edit('L2_0078', lambda st: st.update(note='a byte changed'))
        libs = t.libs(pin)
        self.refused(libs, 'L2_0078', "not the manifest's")
        self.assertTrue(libs.load('identity_v21', 'L0_0001').placed)         # the untouched state still loads

    def test_a_tampered_state_of_another_level_is_refused_too(self):
        """The review of item 4, SHOULD-3: every level's state is checked, not only L2's (here L0)."""
        t = self.copy()
        pin = t.write_manifest()
        t.edit('L0_0001', lambda st: st.update(note='a byte changed'))
        libs = t.libs(pin)
        self.refused(libs, 'L0_0001', "not the manifest's")
        self.assertTrue(libs.load('identity_v21', 'L2_0078').placed)         # the untouched state still loads

    def test_a_state_missing_from_the_manifest_is_refused(self):
        t = self.copy()
        pin = t.write_manifest()
        os.makedirs(os.path.dirname(t.path('L2_0887')))
        shutil.copy(os.path.join(V21LIB, 'identities', 'L2', 'L2_0887', 'state.json'), t.path('L2_0887'))
        self.refused(t.libs(pin), 'L2_0887', "not in the library's manifest")

    def test_a_changed_missing_or_malformed_manifest_is_refused(self):
        t = self.copy()
        pin = t.write_manifest()                    # the file is there: its sha256 is checked against a wrong pin
        self.refused(t.libs('0' * 64), 'L2_0078', 'manifest_v21_s075.sha256 has sha256')
        os.remove(os.path.join(t.root, 'manifest_v21_s075.sha256'))
        self.refused(t.libs(pin), 'L2_0078', 'manifest_v21_s075.sha256 is missing')
        built = FL.LIBRARIES['identity_v21']['manifest'][2]
        for extra, words in ((b'not a row\n', 'line 5 is not'),                # 4 rows: basis, held back, 2 states
                             (('0' * 64 + '  /tmp/x.json\n').encode(), 'line 5 is not'),
                             (('0' * 64 + '  ' + built + '/held_back.json\n').encode(), 'names one file twice')):
            self.refused(t.libs(t.write_manifest(extra)), 'L2_0078', words)

    def test_the_manifest_s_rows_for_the_pinned_files_must_be_their_pins(self):
        t = self.copy()
        spec = FL.LIBRARIES['identity_v21']
        pin = t.write_manifest()
        p = os.path.join(t.root, 'manifest_v21_s075.sha256')
        data = open(p, 'rb').read().replace(spec['held_back'][1].encode(), b'1' * 64)
        with open(p, 'wb') as f:
            f.write(data)
        self.assertNotEqual(hashlib.sha256(data).hexdigest(), pin)
        libs = t.libs(hashlib.sha256(data).hexdigest())
        self.refused(libs, 'L2_0078', "row for held_back.json is not its pin")
        with self.assertRaises(FL.FaceLibraryError):
            libs.library('identity_v21').check_pins()

    def test_the_self_test_names_a_bad_manifest(self):
        s, b = new_server()
        t = self.copy([])
        t.write_manifest()                          # the file is there: its sha256 is checked against a wrong pin
        with mock.patch.object(b.face, 'libs', t.libs('0' * 64)):
            probs = [p for p in b.self_test() if 'face library' in p]
        self.assertEqual(len(probs), 1, probs)
        self.assertIn('face library identity_v21', probs[0])
        self.assertIn('manifest_v21_s075.sha256 has sha256', probs[0])


if __name__ == '__main__':
    unittest.main()
