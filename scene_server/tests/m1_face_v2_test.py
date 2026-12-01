"""M1 item 1: the face authority, v2-aware. Plain Python on the laptop with the real libraries (D:).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_face_v2_test.py

  AllV2Faces     every one of the 1,800 v2 faces: the rest32 of load_face (through the authority) equals
                 lib_2026-11-12_v2/identities/rest/<id>.f32 byte for byte (the six held-back faces as replays); the
                 loader's counts and the per-load cost are printed
  Rest64         rest64 = Model.rest(W) + Dtr @ T_place is within the 1e-6 mm tier of rest_from_presets' own float64
                 (unedited and edited faces), and float32(rest64) within 2 ulp of rest32
  Refusals       a tampered coefficient, a tampered delta (alone, and with the coefficients made to match), another
                 table sha256, a v2.1 state in the v2 library, an unknown version, a v1 state in the v2 library,
                 an id that is not the file's, a changed pinned file, a held-back face for new work, a replay with
                 another sha256, load_face without a library, the agent endpoint; the tamper copies are on D:, never
                 in /tmp (library_copy_dir)
  HeldBackRecords  a replayed held-back face's flag is in its evaluation, the generator reply, digests['face'] (also
                 after an edit and in a rebuild) and a render's shot record
  NoCollision    v1 and v2 of one id never share a ref, a cache key, a part key, a digest set or a rebuild; a record
                 of the v2 face never rebuilds as the v1 face; v2 results carry "identity_v2 (superseded 12 Nov)"
  Edits          an edited v2 face keeps T_place exactly (version e2_face_edit_v2); its rest is the edited v1 rest
                 + Dtr @ T_place; mix_region is refused with api.json's text and rolls back; fit_measured on a placed
                 face is refused by the authority; v1 loads keep M0's behaviour, flagged
  Order          load_face then start_from: the later call wins, with the replaced-edits note (its count from the
                 document before the call); undo brings the loaded face back; a load after a face part is refused;
                 live equals rebuild through every step
  Mutants        dropping T_place from rest64, from the edited state, or from the unedited load (face_dict(W) in
                 place of the stored state) is caught by the checks above
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m0_common import B, C, DG, SD, Driver, data_ok, face_authority, new_server  # noqa: E402  (BLAS env first)
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402

FL = B.FL
V2LIB = FL.library_root('identity_v2')
LEVELS_V2 = ('L0', 'L1', 'L2', 'L3')
HELD = ('L1_0198', 'L2_0198', 'L2_0865', 'L2_1115', 'L3_0198', 'L3_0120')
SAMPLE = ('L2_0078', 'L2_0887', 'L1_0005', 'L3_0200', 'L0_0001', 'L2_0306')
# The tamper copies (TempV2, TempV21) hold MetaHuman-derived states, tables, held_back.json and the offset basis:
# they live on D: (the licence rule; review of items 8+1, MUST 1), never in /tmp. CHARGEN_TEST_TMP names another
# folder on D:. CHARGEN_SESSION_BASE (m0_common: the session sockets) stays off D:: Unix sockets fail on the 9p mount.
TEST_TMP_DEFAULT = '/data/chargen_data/agent_tmp/wp1/test_tmp'
D_ROOT = '/data/'


def library_copy_dir(prefix):
    """A new private folder (0700) for copies of library files, under CHARGEN_TEST_TMP (default TEST_TMP_DEFAULT,
    created 0700). A folder that is not on D: is refused before anything is copied."""
    base = os.path.realpath(os.environ.get('CHARGEN_TEST_TMP') or TEST_TMP_DEFAULT)
    if not base.startswith(D_ROOT):
        raise RuntimeError(f'CHARGEN_TEST_TMP must be a folder on D: ({D_ROOT}), not {base}: the copies are '
                           f'MetaHuman-derived')
    try:
        os.makedirs(base, mode=0o700)
        os.chmod(base, 0o700)                     # makedirs' mode is masked by the umask
    except FileExistsError:
        pass
    return tempfile.mkdtemp(prefix=prefix, dir=base)


GUARD_PASSES = lambda self, rest32, coeffs, base: {'patched': 'the guard passes'}   # noqa: E731 (mutant tests)


def on_d(*roots):
    """True when every library root is on D: (the re-check of items 8+1, NOTE b): the tests that copy library files
    (MetaHuman-derived) run only there, and skip elsewhere (a box keeps its libraries on Vast) instead of erroring in
    library_copy_dir. A CHARGEN_TEST_TMP off D: is still refused while the libraries are on D:."""
    return all(os.path.realpath(r).startswith(D_ROOT) for r in roots)


def v2_ok():
    return data_ok() and os.path.isfile(os.path.join(V2LIB, 'placement_table_v2.json'))


DATA_WHY = (f'needs the MetaHuman library and the face-control data: {B.MH_LIB}/face_model_presets.npz or '
            f'{B.E2_OUT}/controls_anchored.npz is missing (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')
V2_WHY = DATA_WHY + f', or the v2 library\'s {V2LIB}/placement_table_v2.json is missing (set $CHARGEN_MH_LIB_V2)'


def on_d_why(*roots):
    """The skip reason of on_d(*roots)."""
    return (f'copies MetaHuman library files, so every library folder must be under {D_ROOT}: '
            + ', '.join(os.path.realpath(r) for r in roots))


def rest64_presets(face, model):
    """rest_from_presets' own float64 (face_model.py: the same lines without the float32 cast)."""
    import e2lib  # noqa: F401  (first: e2lib puts face_model's folder on sys.path; review S6)
    import face_model as FM
    blocks = model['blocks']
    m = FM.mix_weights(face, model['preset_names'])
    st = np.asarray(face['coeffs'], np.float64)
    R, s, t = FM.rigid_parts(st, blocks)
    v = model['c'] + model['Dtr'] @ t
    for p in range(len(blocks)):
        idx = model[f'pidx{p}']
        if len(idx):
            loc = np.tensordot(m[p], model[f'Z{p}'], axes=1) + (s[p] - 1.0) * model[f'K{p}']
            v[idx] += loc @ R[p].T
    return v


def ids(level):
    d = os.path.join(V2LIB, 'identities', level)
    return sorted(i for i in os.listdir(d) if os.path.isfile(os.path.join(d, i, 'state.json')))


def fs_of(ref, **kw):
    return dict({'load': dict(ref), 'start': None, 'fit': None, 'mix': {}, 'sum': {}}, **kw)


def rest64_ok(fa, ev):
    """The checks a mutant must fail: rest64 vs rest_from_presets' float64 (1e-6 mm) and vs rest32 (2 ulp)."""
    r64 = fa.rest64(ev)
    ref = rest64_presets(ev.state, fa.model.M)
    a = DG.check('rest64_mm', r64 * 10.0, ref * 10.0, same_box=False)
    b = DG.check('float32', r64.astype(np.float32), ev.rest, same_box=False)
    return a['ok'] and b['ok'], a, b


class TempV2(object):
    """A copy of the v2 library's pinned files and a few states in a private folder on D: (library_copy_dir), to
    tamper with."""

    def __init__(self, faces):
        self.root = library_copy_dir('m1v2-')
        for fn in ('placement_table_v2.json', 'held_back.json'):
            shutil.copy(os.path.join(V2LIB, fn), os.path.join(self.root, fn))
        for fid in faces:
            lv = fid.split('_')[0]
            os.makedirs(os.path.join(self.root, 'identities', lv, fid))
            shutil.copy(os.path.join(V2LIB, 'identities', lv, fid, 'state.json'), self.path(fid))

    def path(self, fid):
        return os.path.join(self.root, 'identities', fid.split('_')[0], fid, 'state.json')

    def edit(self, fid, fn):
        with open(self.path(fid)) as f:
            st = json.load(f)
        fn(st)
        with open(self.path(fid), 'w') as f:
            json.dump(st, f)

    def libs(self):
        return FL.Libraries({'identity_v1': B.MH_LIB, 'identity_v2': self.root})

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)


@unittest.skipUnless(v2_ok(), V2_WHY)
class AllV2Faces(unittest.TestCase):
    def test_every_v2_rest_equals_the_library_file(self):
        fa = B.FaceAuthority()
        n, t_load, t_eval, held_seen, by_level = 0, 0.0, 0.0, [], {}
        for lv in LEVELS_V2:
            for fid in ids(lv):
                t0 = time.time()
                try:
                    lf = fa.load('identity_v2', fid)
                except FL.FaceLibraryError as e:
                    self.assertIn('held back from new work', str(e), fid)
                    held_seen.append(fid)
                    sha = FL.file_sha256(os.path.join(V2LIB, 'identities', lv, fid, 'state.json'))
                    lf = fa.load('identity_v2', fid, replay=True, sha256=sha)
                t1 = time.time()
                ev = fa.evaluate(fs_of(lf.ref))
                t2 = time.time()
                want = np.fromfile(os.path.join(V2LIB, 'identities', 'rest', fid + '.f32'), '<f4')
                self.assertEqual(ev.rest.tobytes(), want.tobytes(), fid)
                self.assertEqual(ev.source, lf.ref, fid)
                self.assertTrue(ev.placed, fid)
                n += 1
                t_load += t1 - t0
                t_eval += t2 - t1
                by_level[lv] = by_level.get(lv, 0) + 1
                fa._cache.clear()
        self.assertEqual(n, 1800)
        self.assertEqual(by_level, {'L0': 200, 'L1': 200, 'L2': 1200, 'L3': 200})
        self.assertEqual(sorted(held_seen), sorted(HELD))
        lib = fa.libs.library('identity_v2')
        self.assertEqual(sorted(lib.held), sorted(HELD))
        print(f'\nv2 rest32 == library file for {n} faces; held back seen by the loader: {len(lib.held)} '
              f'({", ".join(sorted(lib.held))}); per load (read + version dispatch + rebuild2 + T_place) '
              f'{1000 * t_load / n:.1f} ms, per evaluation (rest_from_presets + head checks) {1000 * t_eval / n:.1f} ms',
              flush=True)


@unittest.skipUnless(v2_ok(), V2_WHY)
class Rest64(unittest.TestCase):
    def test_unedited_and_edited_v2_faces(self):
        fa = face_authority()
        worst = 0.0
        for fid in SAMPLE:
            lf = fa.load('identity_v2', fid)
            for fs in (fs_of(lf.ref), fs_of(lf.ref, sum={'face.adjust_eye_height': 1.5, 'face.adjust_jaw_width': -2.0})):
                ev = fa.evaluate(fs)
                ok, a, b = rest64_ok(fa, ev)
                self.assertTrue(ok, (fid, a, b))
                worst = max(worst, a['max_abs'])
        print(f'\nrest64 vs rest_from_presets float64: worst {worst:.3g} mm (tier 1e-6 mm)', flush=True)

    def test_v1_faces_keep_m0_rest64(self):
        fa = face_authority()
        lf = fa.load('identity_v1', 'L2_0887')
        ev = fa.evaluate(fs_of(lf.ref))
        self.assertIsNone(ev.t_place)
        self.assertEqual(fa.rest64(ev).tobytes(), fa.model.rest(ev.W).tobytes())


@unittest.skipUnless(v2_ok(), V2_WHY)
@unittest.skipUnless(on_d(B.MH_LIB, V2LIB), on_d_why(B.MH_LIB, V2LIB))
class Refusals(unittest.TestCase):
    def setUp(self):
        self.t = TempV2(['L2_0078', 'L2_0887', 'L2_0198', 'L0_0001'])
        self.addCleanup(self.t.close)

    def refused(self, fid, words, **kw):
        libs = self.t.libs()
        with self.assertRaises(FL.FaceLibraryError) as cm:
            libs.load(kw.pop('library', 'identity_v2'), fid, **kw)
        self.assertIn(words, str(cm.exception))
        self.assertNotIn(self.t.root, str(cm.exception))                 # no paths in the text
        return str(cm.exception)

    def test_the_copies_live_on_d(self):
        """MUST 1 of the items 8+1 review: the tamper copies are MetaHuman-derived, so they are on D: in a 0700 folder,
        never in /tmp; a folder off D: is refused before anything is copied."""
        for p in (self.t.root, os.path.join(self.t.root, 'placement_table_v2.json'), self.t.path('L2_0078')):
            self.assertTrue(os.path.realpath(p).startswith(D_ROOT), p)
        self.assertEqual(os.stat(self.t.root).st_mode & 0o777, 0o700)
        before = set(os.listdir('/tmp'))
        with mock.patch.dict(os.environ, {'CHARGEN_TEST_TMP': '/tmp'}):
            with self.assertRaises(RuntimeError) as cm:
                TempV2(['L2_0078'])
        self.assertIn('must be a folder on D:', str(cm.exception))
        self.assertEqual({n for n in set(os.listdir('/tmp')) - before if n.startswith('m1v2-')}, set())

    def test_the_untouched_copy_loads(self):
        lf = self.t.libs().load('identity_v2', 'L2_0078')
        self.assertTrue(lf.placed)
        self.assertGreater(float(np.abs(lf.t_place).max()), 1.0)         # 13.9 mm: cm units

    def test_a_tampered_coefficient(self):
        def f(st):
            st['coeffs'][7] += 1e-9
        self.t.edit('L2_0078', f)
        self.refused('L2_0078', 'is not its weights + placement')

    def test_a_tampered_delta(self):
        def f(st):
            st['placement']['delta_cm']['7+8'][1] += 0.01
        self.t.edit('L2_0078', f)
        self.refused('L2_0078', 'is not its weights + placement')

    def test_a_tampered_delta_with_matching_coefficients(self):
        presets, _, _ = face_authority().libs.library('identity_v2').verifier()

        def f(st):                                # the coefficients rebuilt from the tampered delta, as rebuild2 adds it
            st['placement']['delta_cm']['7+8'][1] += 0.01
            st['coeffs'], _ = FL._v2().rebuild2(st, presets, None)
        self.t.edit('L2_0078', f)
        msg = self.refused('L2_0078', 'differs from the recomputed one')
        self.assertIn('0.01', msg)

    def test_another_table(self):
        def f(st):
            st['placement']['table_sha256'] = '0' * 64
        self.t.edit('L2_0078', f)
        self.refused('L2_0078', 'drawn with another placement table')

    def test_a_v21_state_in_the_v2_library(self):
        """v2.1 is adopted (12 Nov 22:19 EST) as its own library: its state in the v2 library is refused by version
        (m1_face_v21_test covers the v2.1 library itself)."""
        v21 = FL.library_root('identity_v21')
        shutil.copy(os.path.join(v21, 'identities', 'L2', 'L2_0078', 'state.json'), self.t.path('L2_0078'))
        self.refused('L2_0078', "state version 'identity_v21' is not this library's 'identity_v2'")

    def test_unknown_version_and_library(self):
        def f(st):
            st['version'] = 'identity_v3'
        self.t.edit('L2_0078', f)
        self.refused('L2_0078', "is not this library's")
        self.refused('L2_0078', 'not in the pinned table', library='identity_v9')

    def test_a_v1_state_in_the_v2_library(self):
        shutil.copy(os.path.join(B.MH_LIB, 'identities', 'L2', 'L2_0887', 'state.json'), self.t.path('L2_0887'))
        self.refused('L2_0887', "is not this library's")

    def test_an_id_that_is_not_the_files(self):
        def f(st):
            st['id'] = 'L2_0079'
        self.t.edit('L2_0078', f)
        self.refused('L2_0078', 'the state names id')

    def test_a_changed_pinned_file(self):
        p = os.path.join(self.t.root, 'placement_table_v2.json')
        with open(p) as f:
            T = json.load(f)
        T['note'] = 'changed'
        with open(p, 'w') as f:
            json.dump(T, f)
        self.refused('L2_0078', 'not the pinned')
        with open(os.path.join(self.t.root, 'held_back.json'), 'a') as f:
            f.write('\n')
        with self.assertRaises(FL.FaceLibraryError) as cm:
            self.t.libs().library('identity_v2')
        self.assertIn('held_back.json has sha256', str(cm.exception))

    def test_held_back_new_work_and_replay(self):
        msg = self.refused('L2_0198', 'held back from new work')
        self.assertIn('predicted blink edge_ratio_max 17.202 > 14.85', msg)
        sha = FL.file_sha256(self.t.path('L2_0198'))
        libs = self.t.libs()
        lf = libs.load('identity_v2', 'L2_0198', replay=True, sha256=sha)
        self.assertEqual(libs.flags(lf), [FL.V2_FLAG,
                                          'held back: predicted blink edge_ratio_max 17.202 > 14.85 (held_back.json)'])
        self.refused('L2_0198', 'not the record', replay=True, sha256='f' * 64)
        self.refused('L2_0198', 'names the record', replay=True)

    def test_backend_load_face_refusals(self):
        s, b = new_server(mode='generator')
        R = B._refused()
        with self.assertRaises(R) as cm:
            b.load_face('L2_0078')
        self.assertIn('needs library=', str(cm.exception))
        with self.assertRaises(R) as cm:
            b.load_face('L2_0198', 'identity_v2')
        self.assertIn('held back from new work', str(cm.exception))
        self.assertNotIn('load_face', b.gen)
        s2, b2 = new_server()
        with self.assertRaises(R):
            b2.load_face('L2_0078', 'identity_v2')                       # the agent endpoint never loads
        self.assertIn('error', Driver(s2).one('doc.load_face', face_id='L2_0078'))


@unittest.skipUnless(v2_ok(), V2_WHY)
class OnD(unittest.TestCase):
    def test_copies_are_made_only_from_libraries_on_d(self):
        self.assertTrue(on_d(B.MH_LIB, V2LIB))
        self.assertFalse(on_d(B.MH_LIB, '/tmp'))
        self.assertFalse(on_d('/home/x/lib'))


@unittest.skipUnless(v2_ok(), V2_WHY)
class HeldBackRecords(unittest.TestCase):
    """Review of items 8+1, S3 (it kills the mutant BK7, which drops the held-back flag from evaluations and
    records): a replayed held-back face carries held_back.json's reason in its evaluation (unedited and edited), the
    generator reply, digests['face'] (also after an edit and in the rebuild of its record) and a render's shot
    record."""

    FID = 'L2_0198'
    FLAGS = [FL.V2_FLAG, 'held back: predicted blink edge_ratio_max 17.202 > 14.85 (held_back.json)']

    def test_a_replayed_held_back_face_is_flagged_in_every_record(self):
        from m1_item8_test import LeakyWorker    # a fake worker that writes render files into its own raw dir
        fa = face_authority()
        sha = FL.file_sha256(os.path.join(V2LIB, 'identities', 'L2', self.FID, 'state.json'))
        lf = fa.load('identity_v2', self.FID, replay=True, sha256=sha)
        self.assertEqual(lf.held_back, 'predicted blink edge_ratio_max 17.202 > 14.85 (held_back.json)')
        self.assertEqual(list(fa.evaluate(fs_of(lf.ref)).flags), self.FLAGS)
        self.assertEqual(list(fa.evaluate(fs_of(lf.ref, sum={'face.adjust_eye_height': 1.0})).flags), self.FLAGS)
        rec = {'library': 'identity_v2', 'source': lf.ref, 'version': 'identity_v2', 'flags': self.FLAGS,
               't_place': DG.array_digest(lf.t_place)}
        # the generator reply, digests['face'], an edit, and the record's rebuild (a replay with the state sha256)
        s, b = new_server(mode='generator')
        out = b.load_face(self.FID, 'identity_v2', sha256=sha, replay=True)
        self.assertEqual(out['flags'], self.FLAGS)
        self.assertEqual(b.digests()['face'], rec)
        Driver(s).cell([('face.adjust_nose_width', {'delta_mm': 1.0})])
        self.assertEqual(b.digests()['face']['flags'], self.FLAGS)
        same, detail, text = s.verify_replay()
        self.assertTrue(same, detail)
        rb = b.rebuild(text)
        self.assertEqual(rb['digests']['face']['flags'], self.FLAGS)
        self.assertEqual(rb['digests'], b.digests())
        # a render's shot record
        w = LeakyWorker(None, None)
        self.addCleanup(shutil.rmtree, w.sock_dir, True)
        s2, b2 = new_server(worker=w, mode='generator')
        self.addCleanup(b2.close)
        b2.load_face(self.FID, 'identity_v2', sha256=sha, replay=True)
        shots = b2.render(['front'], 'P1')
        self.assertEqual(len(shots), 1)
        self.assertEqual(shots[0]['shot']['face'], rec)
        self.assertEqual(shots[0]['shot']['view'], 'front')


@unittest.skipUnless(v2_ok(), V2_WHY)
class NoCollision(unittest.TestCase):
    def test_v1_and_v2_of_one_id(self):
        fa = face_authority()
        for fid in ('L2_0078', 'L2_0887', 'L0_0001'):
            l1, l2 = fa.load('identity_v1', fid), fa.load('identity_v2', fid)
            self.assertNotEqual(l1.ref, l2.ref)
            self.assertNotEqual(l1.ref['sha256'], l2.ref['sha256'])
            e1, e2 = fa.evaluate(fs_of(l1.ref)), fa.evaluate(fs_of(l2.ref))
            self.assertNotEqual(C.spec_key({'fs': e1.fs}), C.spec_key({'fs': e2.fs}))
            self.assertEqual(e1.flags, (FL.V1_FLAG,))
            self.assertEqual(e2.flags, (FL.V2_FLAG,))                   # superseded by v2.1
            self.assertEqual(e1.w_digest, e2.w_digest, fid)          # v2 keeps v1's weights exactly (by design)
            if fid == 'L0_0001':
                self.assertEqual(e1.key, e2.key)                     # v2's L0 is v1's L0: the same rest
            else:
                self.assertNotEqual(e1.key, e2.key)
            ds = []
            for lib in ('identity_v1', 'identity_v2'):
                s, b = new_server(mode='generator')
                b.load_face(fid, lib)
                ds.append((b.digests(), dict(C.with_keys(b.specs()))['face']['key']))
            self.assertNotEqual(ds[0][1], ds[1][1], fid)              # the worker's face part key
            self.assertNotEqual(ds[0][0]['face'], ds[1][0]['face'], fid)
            self.assertNotEqual(ds[0][0]['gen'], ds[1][0]['gen'], fid)

    def test_a_v2_record_never_rebuilds_as_v1(self):
        s, b = new_server(mode='generator')
        b.load_face('L2_0078', 'identity_v2')
        Driver(s).cell([('face.adjust_nose_width', {'delta_mm': 1.0})])
        same, detail, text = s.verify_replay()
        self.assertTrue(same, detail)
        rb = b.rebuild(text)
        self.assertEqual(rb['digests'], b.digests())
        b.gen['load_face'] = dict(b.gen['load_face'], library='identity_v1')    # the same id, the other library
        with self.assertRaises(B._refused()) as cm:
            b.rebuild(text)
        self.assertIn('not the record', str(cm.exception))


@unittest.skipUnless(v2_ok(), V2_WHY)
class Edits(unittest.TestCase):
    def test_edited_v2_keeps_t_place(self):
        import e2lib  # noqa: F401  (first: e2lib puts face_model's folder on sys.path, so the test runs alone; S6)
        import face_model as FM
        fa = face_authority()
        sums = {'face.adjust_eye_height': 1.25, 'face.adjust_nose_width': -0.8}
        for fid in ('L2_0078', 'L3_0200', 'L1_0005'):
            l1, l2 = fa.load('identity_v1', fid), fa.load('identity_v2', fid)
            e1, e2 = fa.evaluate(fs_of(l1.ref, sum=sums)), fa.evaluate(fs_of(l2.ref, sum=sums))
            self.assertEqual(e2.version, 'e2_face_edit_v2')
            self.assertEqual(e2.state['source'], l2.ref)
            self.assertEqual(e2.state['t_place_sha256'], DG.array_digest(l2.t_place))
            self.assertEqual(e1.version, 'e2_face_edit_v1')
            self.assertEqual(e1.W.tobytes(), e2.W.tobytes())            # the same edit of the same weights
            # the placed translations are the mix's plus T_place: patch by patch, entry by entry
            _, _, blocks = fa.libs.library('identity_v2').verifier()
            for p in range(FL.N_PATCHES):
                s0 = blocks[p][0] + FM.TRANS_AT
                t1, t2 = np.array(e1.state['coeffs'][s0:s0 + 3]), np.array(e2.state['coeffs'][s0:s0 + 3])
                np.testing.assert_allclose(t2 - t1, l2.t_place[p], rtol=0, atol=1e-12)
            # and the rest moves by exactly the translation field's share of it
            moved = rest64_presets(e2.state, fa.model.M) - rest64_presets(e1.state, fa.model.M)
            np.testing.assert_allclose(moved, fa.model.Dtr @ l2.t_place, rtol=0, atol=1e-9)
            self.assertTrue(rest64_ok(fa, e2)[0])

    def test_mix_region_refused_on_a_placed_face_and_rolled_back(self):
        s, b = new_server(mode='generator')
        b.load_face('L2_0078', 'identity_v2')
        d = Driver(s)
        k0 = b.live.key
        r = d.one('face.mix_region', region='nose', preset=face_authority().presets()[0], share=0.3)
        self.assertEqual(r.get('error'), B.mix_refusal_text())
        self.assertEqual(s.doc.face_mix, {})
        self.assertEqual(b.update_face().key, k0)
        self.assertIn('ok', d.one('face.reset_region', region='nose'))  # reset_region stays legal
        self.assertIn('ok', d.one('face.adjust_nose_width', delta_mm=0.5))

    def test_fit_on_a_placed_face_is_refused_by_the_authority(self):
        fa = face_authority()
        lf = fa.load('identity_v2', 'L2_0078')
        with self.assertRaises(B.PlacedFaceRefusal) as cm:
            fa.evaluate(fs_of(lf.ref, fit={'eye_height_mm': 1.0}))
        self.assertEqual(str(cm.exception), B.FIT_PLACED_TEXT)
        with self.assertRaises(B.PlacedFaceRefusal):
            fa.evaluate(fs_of(lf.ref, mix={'nose': {'preset': fa.presets()[0], 'share': 0.3}}))

    def test_v1_loads_keep_m0_and_are_flagged(self):
        import e2lib  # noqa: F401  (first: as in test_edited_v2_keeps_t_place; S6)
        import face_model as FM
        fa = face_authority()
        s, b = new_server(mode='generator')
        out = b.load_face('L2_0887', 'identity_v1')
        self.assertEqual(out['flags'], [FL.V1_FLAG])
        self.assertFalse(out['placed'])
        lf = fa.load('identity_v1', 'L2_0887')
        self.assertEqual(b.live.rest.tobytes(), FM.rest_from_presets(lf.state, fa.model.M).tobytes())
        self.assertEqual(b.digests()['face']['flags'], [FL.V1_FLAG])
        r = Driver(s).one('face.mix_region', region='nose', preset=fa.presets()[0], share=0.3)
        self.assertIn('ok', r)                                          # v1 is unplaced: item 6 refuses it for all


@unittest.skipUnless(v2_ok(), V2_WHY)
class Order(unittest.TestCase):
    def check_rebuild(self, s, b):
        same, detail, text = s.verify_replay()
        self.assertTrue(same, detail)

    def test_load_then_start_from_later_wins(self):
        fa = face_authority()
        s, b = new_server(mode='generator')
        b.load_face('L2_0078', 'identity_v2')
        k_load = b.live.key
        d = Driver(s)
        d.cell([('face.adjust_nose_width', {'delta_mm': 1.0}), ('face.adjust_jaw_width', {'delta_mm': -1.0})])
        k_edit = b.live.key
        self.check_rebuild(s, b)
        out, end = d.cell([('face.start_from', {})])
        self.assertIn('ok', out[0])
        self.assertIn('face.start_from: replaced the loaded face identity_v2/L2_0078 and its 2 face edits '
                      '(cg.doc.undo(cells=1) brings them back)', end['notes'])
        start = fa.evaluate({'load': None, 'start': {}, 'fit': None, 'mix': {}, 'sum': {}})
        self.assertEqual(b.live.key, start.key)                         # the start face, not the loaded one
        self.assertIsNone(b.live.source)
        self.check_rebuild(s, b)
        d.one('doc.undo', cells=1)
        self.assertEqual(b.update_face().key, k_edit)                   # the loaded face and its edits are back
        self.check_rebuild(s, b)
        d.one('doc.undo', cells=1)
        self.assertEqual(b.update_face().key, k_load)

    def test_note_without_edits_and_the_proto_note_after_a_start(self):
        s, b = new_server(mode='generator')
        b.load_face('L2_0887', 'identity_v1')
        d = Driver(s)
        _, end = d.cell([('face.start_from', {})])
        self.assertIn('face.start_from: replaced the loaded face identity_v1/L2_0887 (cg.doc.undo(cells=1) brings it '
                      'back)', end['notes'])
        _, end = d.cell([('face.adjust_nose_width', {'delta_mm': 1.0}), ('face.start_from', {})])
        self.assertIn('face.start_from: replaced 1 face edits (cg.doc.undo(cells=1) brings them back)', end['notes'])
        self.assertFalse([n for n in end['notes'] if 'loaded face' in n])     # the prototype's own note only

    def test_a_load_after_a_face_part_is_refused_and_a_second_bare_load_wins(self):
        s, b = new_server(mode='generator')
        b.load_face('L2_0887', 'identity_v1')
        b.load_face('L2_0078', 'identity_v2')                            # no face part yet: the later load wins
        self.assertEqual(b.gen['load_face']['library'], 'identity_v2')
        d = Driver(s)
        d.cell([('face.adjust_nose_width', {'delta_mm': 1.0})])
        with self.assertRaises(B._refused()) as cm:
            b.load_face('L2_0887', 'identity_v1')
        self.assertIn('already has a face', str(cm.exception))
        self.assertEqual(b.gen['load_face']['library'], 'identity_v2')
        s2, b2 = new_server(mode='generator')
        Driver(s2).cell([('face.start_from', {})])
        with self.assertRaises(B._refused()):
            b2.load_face('L2_0078', 'identity_v2')
        self.assertNotIn('load_face', b2.gen)

    def test_a_build_script_without_a_start_is_refused_as_the_prototype_does(self):
        """M1 ruling 3: where the prototype refuses (a build script with no face.start_from: server.py's end, the
        build-script path), the real server refuses the same way, a loaded face included; the character is kept."""
        s, b = new_server(mode='generator')
        b.load_face('L2_0078', 'identity_v2')
        k_load = b.live.key
        tok = s.attach('script')
        s.begin('build.py', script=True, client=tok)
        self.assertIn('ok', s.handle('face.adjust_nose_width', {'delta_mm': 1.0}, client=tok))
        end = s.end(True)
        self.assertTrue(end['refused'])
        self.assertTrue([n for n in end['notes'] if 'has no face.start_from: refused, the character was kept' in n],
                        end['notes'])
        self.assertEqual(s.doc.face_delta, {})
        self.assertEqual(b.gen['load_face']['id'], 'L2_0078')
        self.assertEqual(b.update_face().key, k_load)                    # the loaded face, without the script's edit
        self.check_rebuild(s, b)

    def test_shot_record_and_digests_carry_the_face(self):
        s, b = new_server(mode='generator')
        b.load_face('L2_0078', 'identity_v2')
        rec = b.digests()['face']
        lf = face_authority().load('identity_v2', 'L2_0078')
        self.assertEqual(rec, {'library': 'identity_v2', 'source': lf.ref, 'version': 'identity_v2',
                               'flags': [FL.V2_FLAG], 't_place': DG.array_digest(lf.t_place)})

    def test_the_worker_checks_the_face_source(self):
        sys.path.insert(0, B.HERE)
        import worker as WK
        s, b = new_server(mode='generator')
        b.load_face('L2_0078', 'identity_v2')
        sp = b.specs()
        self.assertEqual(sp['face']['source'], b.gen['load_face'])
        self.assertIsNone(WK.spec_problems(C.with_keys(sp), C.PartCache()))
        for bad in ({'library': 'identity_v2', 'id': 'L2_0078'}, dict(sp['face']['source'], sha256='X' * 64),
                    dict(sp['face']['source'], extra=1), 'identity_v2/L2_0078', dict(sp['face']['source'], id='')):
            order = C.with_keys(dict(sp, face=dict(sp['face'], source=bad)))
            self.assertIn('spec field source', WK.spec_problems(order, C.PartCache()) or '', bad)
        order = C.with_keys(dict(sp, face={k: v for k, v in sp['face'].items() if k != 'source'}))
        self.assertIn('source', WK.spec_problems(order, C.PartCache()) or '')


@unittest.skipUnless(v2_ok(), V2_WHY)
class Mutants(unittest.TestCase):
    """Each mutant drops T_place somewhere; the checks above must catch it."""

    def faces(self, fa):
        return [fa.load('identity_v2', f) for f in ('L2_0078', 'L3_0200')]

    def test_rest64_without_t_place(self):
        fa = B.FaceAuthority()
        with mock.patch.object(B.FaceAuthority, 'rest64', lambda self, ev: self.model.rest(ev.W)):
            caught = [not rest64_ok(fa, fa.evaluate(fs_of(lf.ref)))[0] for lf in self.faces(fa)]
        self.assertTrue(all(caught))

    def test_edited_state_without_t_place(self):
        import placed_guard as PG
        fa = B.FaceAuthority()
        with mock.patch.object(B.FaceAuthority, 'placed_state', lambda self, state, lf: state), \
                mock.patch.object(PG.PlacedGuard, 'check', GUARD_PASSES):     # the test's own detector decides
            caught = [not rest64_ok(fa, fa.evaluate(fs_of(lf.ref, sum={'face.adjust_eye_height': 1.0})))[0]
                      for lf in self.faces(fa)]
        self.assertTrue(all(caught))

    def test_unedited_load_through_the_weights(self):
        fa = B.FaceAuthority()
        real = B.FaceAuthority.evaluate

        def mutant(self, fs):                     # the M0 hazard: an unedited load rebuilt from W (v1 placement)
            if fs.get('load') and not (fs.get('sum') or fs.get('mix') or fs.get('fit')):
                fs = dict(fs, sum={'face.adjust_eye_height': 0.0})        # forces face_dict(W), no T_place offset
                with mock.patch.object(B.FaceAuthority, 'placed_state', lambda s2, st, lf: st):
                    return real(self, fs)
            return real(self, fs)
        import placed_guard as PG
        caught = []
        with mock.patch.object(B.FaceAuthority, 'evaluate', mutant), \
                mock.patch.object(PG.PlacedGuard, 'check', GUARD_PASSES):     # the test's own detector decides
            for lf in self.faces(fa):
                want = np.fromfile(os.path.join(V2LIB, 'identities', 'rest', lf.ref['id'] + '.f32'), '<f4')
                caught.append(fa.evaluate(fs_of(lf.ref)).rest.tobytes() != want.tobytes())
        self.assertTrue(all(caught))

    def test_with_the_guards_on_the_mutants_are_refused_or_detected(self):
        """The change-1 review SHOULD-1: with the guards on, the edited face without T_place is refused by them on
        these faces (by accident: the dropped T blows up G1 / G3), and none is served undetected."""
        fa = B.FaceAuthority()
        refused = []
        with mock.patch.object(B.FaceAuthority, 'placed_state', lambda self, state, lf: state):
            for lf in self.faces(fa):
                try:
                    ev = fa.evaluate(fs_of(lf.ref, sum={'face.adjust_eye_height': 1.0}))
                except B.PlacedFaceRefusal as e:
                    self.assertIn('fails its guards', str(e))
                    refused.append(lf.ref['id'])
                    continue
                self.assertFalse(rest64_ok(fa, ev)[0], lf.ref['id'])
        self.assertTrue(refused)


if __name__ == '__main__':
    unittest.main()
