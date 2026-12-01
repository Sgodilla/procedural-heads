"""P1: the face plumbing of M1 on the real server: R2 rulings (b), (f) and (j), and the coordinator's
rulings 1-3 of 15 Nov (16:29).

    cd procedural-heads && nice -n 19 <the pinned venv python> -I -B scene_server/tests/m1_p1_face_test.py

  Library    api.json's generator-only doc.load_face takes library=, whose values are facelib.LIBRARIES' names;
             BlenderBackend.load_face loads with it, and refuses a call without it, an unknown library and the agent
  Mix        ruling (f): a default authority refuses face.mix_region on every face, with api.json's text: an
             identity_v1 load and the registered v1 start (unplaced), an identity_v2 or identity_v21 load and a v2.1
             start (placed); at call time on the server (before any face too) and in evaluate (so a replayed file
             with a mix is refused); unplaced_mix serves the unplaced ones only and placed_mix the placed ones only;
             unplaced_mix is read-only, self_test() names it and an Episode refuses it
  Records    ruling (j): every face record names its library; every result of a v2.1 START carries the flag
             "identity_v21 interim", a v2.1 load and a v1 start do not; no reply, note, doc.show or
             doc.export text of the agent's endpoint prints a flag
  Export     ruling 2: the real server's file writes each feature's sum once as face.set_delta, after one comment,
             in FACE_ADJUST order; its rebuild (a replay server) reaches the same digests; the agent endpoint
             refuses face.set_delta; doc.show marks each sum; a replayed sum of an unbuilt control is refused as its
             adjust call is; ruling 3: the sum clamp's note names no pool box
  Anthro     ruling 1: on synthetic faces like A-4's (A4r3 5.1: each PR preset's one-hot W, the six lf features'
             totals, no mix), backend.evaluate's unplaced branch gives byte-equal rest, W and z405 at 2182a43 and on
             this tree, and each equals 5.1's build path written out; api.json's 36 face.adjust_* names, order and
             ranges equal 2182a43's (only the notes moved)
The anthro check builds 2182a43's code tree with git archive in a temp folder and runs each side in its own process
(python -I, one BLAS thread); a child prints and writes sha256s only, never arrays.
"""
import os
import sys

A4_COMMIT = '2182a4365de50f0aa2c8eb02c38a5bb2611e8554'
A4_FILES = {      # A4r3 5.1's build-path files at 2182a43 (sha256), the ones a child loads
    'scene_server/backend.py': '57c587038f4c83d2a113192de71382984a68058ffaac4bce25de8ed279378a8d',
    'scene_server/facelib.py': '17b6970b43c1903c3e6170c6c665c162a291dce6218cbb1c8706e860a6b36db1',
    'design/primitives/proto/scene_doc.py': '5d4c60ae4d2035810bf9f139edc72e3b0a07b039ca81b750ac0d1f0ca2dd8580',
    'design/primitives/dsl.py': '30b01c9cc0e352c927d9a186bb2e50a24464d1f2bb8172a6f9e0cedb2b1e5875',
    'design/primitives/e2_face/e2lib.py': '1407bcd8ca9941c30a17de3e917eb77accf1374aaa5614935bd452bdc4a826fd',
    'mh_trial/scale/face_model.py': '0b37e10c4885719b2a4268bb856d47d34508e5189df635ffa8e18c047222d4ff',
    'mh_trial/scale/identity_spec.py': 'a91376759d76cd6f3e45ac94c98f53fb80d5fb3acf99eda9618a8eb6e206f346',
}
A4_API_SHA = '6cfa94ff0e633ddebd82c3e956d7712e6f89b6c0001a8278be7035e135d6f9cf'     # 2182a43's api.json
P1_FILES = ('scene_server/backend.py', 'scene_server/facelib.py', 'design/primitives/proto/scene_doc.py')
# loaded files that later packages change on purpose; the anthro rows below must still be byte-equal
LATER_FILES = ('scene_server/cache.py',)     # P6: skin's keys (DEPENDS['skin'], ABSENT, with_keys(absent=))
LF = ('nose_length', 'nose_width', 'eye_width', 'mouth_width', 'upper_lip_height', 'lower_lip_height')
V1_LOADS = ('L2_0887', 'L2_0528', 'L2_0835')
BLAS_ENV = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')


def anthro_child(tree, out):
    """One side of the anthro check, in its own process: tree's scene_server and what it loads, nothing else."""
    for k in BLAS_ENV:
        os.environ[k] = '1'
    here = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
    sys.path[:] = [p for p in sys.path if os.path.realpath(p or '.') != here]
    tree = os.path.realpath(tree)
    sys.path.insert(0, os.path.join(tree, 'scene_server'))
    import hashlib
    import json
    import random
    from unittest import mock
    import numpy as np
    import backend as B
    import scene_doc as SD

    def h(a):
        a = np.ascontiguousarray(a)
        return hashlib.sha256(f'{a.dtype.str}{a.shape}'.encode() + a.tobytes()).hexdigest()

    def sha(p):
        with open(p, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()

    fa = B.FaceAuthority()
    M = fa.model                                    # e2lib first: face_model's folder goes onto sys.path
    import e2lib as E
    import face_model as FM
    cols = fa.controls()
    D, Bw = fa._D, fa.ws.B

    def z405_of(sums):              # A4r3 5.1 step 2, as written there
        z = np.zeros(405)
        for n in SD.FACE_ADJUST:
            t = sums.get(n, 0.0)
            if t:
                z = z + float(t) * D[:, cols[n[len('face.adjust_'):]]]
        return z

    def totals(seed):               # the six lf features' totals, within half of each one's per-call range
        rng = random.Random(seed)
        out = {}
        for f in LF:
            lo, hi = SD.LANG.prims['face.adjust_' + f]['delta_mm']['range']
            out['face.adjust_' + f] = round(rng.uniform(lo, hi) / 2, 6)
        return out

    def run(fs, base):
        row = {}
        fa._cache.clear()
        try:
            with mock.patch.object(fa, 'start_mean', lambda: base):
                Wb, Wm, W = fa.weight_parts(fs)
                ev = fa.evaluate(fs)
            row.update(ev_rest=h(ev.rest), ev_W=h(ev.W), wp_W=h(W), flags=list(ev.flags))
        except Exception as e:
            row['refused'] = f'{type(e).__name__}: {str(e)[:160]}'
        return row

    rows = {}
    for j, p in enumerate(M.names):                 # 5.1: W for preset p is 1.0 in p's column of every group
        W = np.zeros((len(E.GROUPS), M.J))
        W[:, j] = 1.0
        for k in (0, 1):
            sums = totals(20261115 + 100 * j + k) if k else {}
            fs = {'load': None, 'start': {}, 'fit': None, 'mix': {}, 'sum': sums}
            row = run(fs, W)
            z = z405_of(sums)
            W2 = W + (Bw @ z).reshape(W.shape)
            row.update(z405=h(z), W2=h(W2))
            try:                                # 5.1 steps 3-6
                state, Wx = M.face_dict(W2, 'scene_server')
                rest = FM.rest_from_presets(state, M.M, check_mix=True)
                row.update(a4_rest=h(np.ascontiguousarray(rest, np.float32)), a4_Wx=h(np.asarray(Wx, np.float64)),
                           a4_problems=len(B.head_geometry(rest)['problems']))
            except Exception as e:
                row['a4_refused'] = f'{type(e).__name__}: {str(e)[:160]}'
            rows[f'PR{j:02d}/{k}'] = row
    for fid in V1_LOADS:                            # real unplaced faces: identity_v1 loads with lf totals
        lf = fa.load('identity_v1', fid)
        for k in (0, 1):
            sums = totals(20261116 + V1_LOADS.index(fid) * 10 + k) if k else {}
            fs = {'load': dict(lf.ref), 'start': None, 'fit': None, 'mix': {}, 'sum': sums}
            row = run(fs, None)
            row['z405'] = h(z405_of(sums))
            rows[f'{fid}/{k}'] = row
    files, loaded = {}, {}                          # after the builds: identity_spec loads in face_dict
    for name in ('backend', 'facelib', 'scene_doc', 'dsl', 'e2lib', 'face_model', 'identity_spec'):
        p = os.path.realpath(sys.modules[name].__file__)
        if not p.startswith(tree + os.sep):
            raise SystemExit(f'{name} was loaded from outside the tree')
        files[os.path.relpath(p, tree)] = sha(p)
    for m in list(sys.modules.values()):            # every module this side loaded from its tree
        p = getattr(m, '__file__', None)
        if p and os.path.realpath(p).startswith(tree + os.sep):
            loaded[os.path.relpath(os.path.realpath(p), tree)] = sha(os.path.realpath(p))
    with open(out, 'w') as f:
        json.dump({'files': files, 'loaded': loaded, 'D': list(D.shape), 'B': list(Bw.shape),
                   'n_names': len(M.names), 'bo': M.names.index(E.BO), 'pins': B.pin_problems(), 'rows': rows}, f,
                  indent=1, sort_keys=True)


if __name__ == '__main__' and len(sys.argv) == 4 and sys.argv[1] == '--anthro-child':
    anthro_child(sys.argv[2], sys.argv[3])
    sys.exit(0)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m0_common import B, ROOT, SD, S, Driver, data_ok, face_authority, snapshot  # noqa: E402  (BLAS env first)
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tarfile  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

FL = B.FL
API = os.path.join(ROOT, 'design', 'primitives', 'api.json')
FLAG_TEXTS = (FL.V1_FLAG, FL.V2_FLAG, FL.V21_INTERIM_FLAG, B.PLACED_MIX_FLAG, 'interim (C12)', 'R55',
              'superseded 12 Nov', 'held back', 'TEST ONLY')          # the flags and their telling words
_FA = {}


def authority(kind='default'):
    """One FaceAuthority of each kind per test process: default, unplaced (unplaced_mix), placed (placed_mix), v1
    (v1_starts: the registered v1 start, no mix flag)."""
    if kind not in _FA:
        _FA[kind] = B.FaceAuthority(**{'default': {}, 'unplaced': {'unplaced_mix': True},
                                       'placed': {'placed_mix': True}, 'v1': {'v1_starts': True}}[kind])
    return _FA[kind]


def lib_ok(*names):
    return data_ok() and all(os.path.isdir(FL.library_root(n)) for n in names)


def table_ok():
    spec = FL.LIBRARIES['identity_v21']['start']
    d = os.environ.get(spec['env']) or spec['dir']
    return lib_ok('identity_v21') and os.path.isfile(os.path.join(d, spec['table'][0]))


DATA_WHY = (f'needs the MetaHuman library and the face-control data: {B.MH_LIB}/face_model_presets.npz or '
            f'{B.E2_OUT}/controls_anchored.npz is missing (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')


def lib_why(*names):
    """The skip reason of lib_ok(*names): data_ok()'s files, then each library folder and its variable."""
    return DATA_WHY + ', or a library folder is missing (' + ', '.join(
        f'{FL.library_root(n)}: ${FL.LIBRARIES[n]["env"]}' for n in names) + ')'


def table_why():
    """The skip reason of table_ok(): lib_ok('identity_v21') and the v2.1 start table."""
    spec = FL.LIBRARIES['identity_v21']['start']
    d = os.environ.get(spec['env']) or spec['dir']
    return (lib_why('identity_v21') + f', or the v2.1 start table {os.path.join(d, spec["table"][0])} is missing '
            f'(build it with scene_server/start_table_v21.py build; set ${spec["env"]} to its folder)')


def server(fa, mode='agent'):
    b = B.BlenderBackend(worker=None, face=fa, mode=mode, template={'kind': 'topo', 'face': 'L2_1048',
                                                                      'id': 'topo:L2_1048'})
    s = S.Server(b, budget=24)
    b.bind(s)
    return s, b


def fs_load(fa, lib, fid, mix=None, sums=None):
    return {'load': dict(fa.load(lib, fid).ref), 'start': None, 'fit': None, 'mix': mix or {}, 'sum': sums or {}}


def fs_start(fa, v21=False, mix=None, sums=None):
    st = dict(fa.start_ref()) if v21 else {}
    return {'load': None, 'start': st, 'fit': None, 'mix': mix or {}, 'sum': sums or {}}


def fit_args():
    import m0_face_test as F
    return F.fit_args(random.Random(7))


class LibraryArg(unittest.TestCase):
    def test_api_json_lists_the_library_argument(self):
        with open(API) as f:
            api = json.load(f)
        g = {x['name']: x for x in api['generator_only']}['doc.load_face']
        self.assertEqual([a['name'] for a in g['args']], ['face_id', 'library'])
        lib = g['args'][1]
        self.assertEqual((lib['type'], lib['range'], lib['default']), ('enum', sorted(FL.LIBRARIES), None))
        self.assertIn('doc.load_face', SD.LANG.gen_only)
        self.assertNotIn('doc.load_face', SD.LANG.prims)

    @unittest.skipUnless(lib_ok('identity_v1'), lib_why('identity_v1'))
    def test_load_face_with_without_and_with_an_unknown_library(self):
        fa = authority()
        s, b = server(fa, mode='generator')
        out = b.load_face('L2_0887', 'identity_v1')
        self.assertEqual((out.get('face'), out.get('library')), ('L2_0887', 'identity_v1'))
        self.assertEqual(b.digests()['face'].get('library'), 'identity_v1')
        for args, want in (((), 'needs library= (identity_v1, identity_v2, identity_v21)'),
                           (('identity_v9',), "library 'identity_v9' is not in the pinned table"),
                           ((None,), 'needs library=')):
            s2, b2 = server(fa, mode='generator')
            with self.assertRaises(S.Refused) as cm:
                b2.load_face('L2_0887', *args)
            self.assertIn(want, str(cm.exception), args)
            self.assertNotIn('load_face', b2.gen, args)
            self.assertIsNone(b2.live, args)
        s3, b3 = server(fa, mode='agent')
        with self.assertRaises(S.Refused) as cm:
            b3.load_face('L2_0887', 'identity_v1')
        self.assertIn('not available to the agent', str(cm.exception))
        r = Driver(s3).one('doc.load_face', face_id='L2_0887', library='identity_v1')
        self.assertEqual(r.get('error'), 'doc.load_face is not available to the agent')


@unittest.skipUnless(lib_ok('identity_v1', 'identity_v2', 'identity_v21'),
                     lib_why('identity_v1', 'identity_v2', 'identity_v21'))
class MixRefused(unittest.TestCase):
    def mix(self, fa):
        return {'nose': {'preset': fa.presets()[3], 'share': 0.4}}

    def faces(self, fa, mix):
        out = [('identity_v1 load', fs_load(fa, 'identity_v1', 'L2_0887', mix), False),
               ('registered v1 start', fs_start(fa, mix=mix), False),
               ('identity_v2 load', fs_load(fa, 'identity_v2', 'L2_0078', mix), True),
               ('identity_v21 load', fs_load(fa, 'identity_v21', 'L2_0835', mix), True)]
        if table_ok():
            out.append(('v2.1 start', fs_start(fa, v21=True, mix=mix), True))
        return out

    def test_a_default_authority_refuses_every_face_s_mix(self):
        fa = authority()
        for what, fs, placed in self.faces(fa, self.mix(fa)):
            fa._cache.clear()
            with self.assertRaises(B.PlacedFaceRefusal, msg=what) as cm:
                fa.evaluate(fs)
            self.assertEqual(str(cm.exception), B.mix_refusal_text(), what)
            self.assertIsNotNone(fa.evaluate(dict(fs, mix={})), what)            # the same face without the mix
        self.assertFalse(fa.unplaced_mix or fa.placed_mix)

    def test_each_test_flag_serves_its_own_kind_only(self):
        for kind in ('unplaced', 'placed'):
            fa = authority(kind)
            for what, fs, placed in self.faces(fa, self.mix(fa)):
                fa._cache.clear()
                if placed == (kind == 'placed'):
                    ev = fa.evaluate(fs)
                    self.assertIsNotNone(ev, (kind, what))
                else:
                    with self.assertRaises(B.PlacedFaceRefusal, msg=(kind, what)) as cm:
                        fa.evaluate(fs)
                    self.assertEqual(str(cm.exception), B.mix_refusal_text(), (kind, what))

    def test_the_server_refuses_a_mix_at_call_time(self):
        fa = authority()
        P = fa.presets()[3]
        s, b = server(fa)
        d = Driver(s)
        before = snapshot(s)
        r = d.one('face.mix_region', region='nose', preset=P, share=0.4)        # no face yet
        self.assertEqual(r.get('error'), B.mix_refusal_text())
        self.assertEqual(snapshot(s)[:3], before[:3])
        if table_ok():
            self.assertNotIn('error', d.one('face.start_from',))
            key = s.doc.key()
            self.assertEqual(d.one('face.mix_region', region='eyes', preset=P, share=0.5).get('error'),
                             B.mix_refusal_text())
            self.assertEqual(s.doc.key(), key)
        s, b = server(fa, mode='generator')                                       # an unplaced (v1) load
        b.load_face('L2_0887', 'identity_v1')
        d = Driver(s)
        key = s.doc.key()
        self.assertEqual(d.one('face.mix_region', region='nose', preset=P, share=0.4).get('error'),
                         B.mix_refusal_text())
        self.assertEqual(s.doc.key(), key)
        self.assertEqual(b.digests()['face'].get('library'), 'identity_v1')

    def test_the_v1_machinery_s_authority_still_mixes_on_v1_faces(self):
        """m0_common's shared authority (v1_starts, unplaced_mix): the M0/M1 tests' mixes on v1 starts are served."""
        fa = face_authority()
        self.assertTrue(fa.unplaced_mix)
        self.assertFalse(fa.placed_mix)
        s, b = server(fa)
        d = Driver(s)
        self.assertNotIn('error', d.one('face.start_from',))
        self.assertNotIn('error', d.one('face.mix_region', region='nose', preset=fa.presets()[3], share=0.4))
        self.assertTrue(s.doc.face_mix)
        self.assertEqual(b.self_test(), [B.UNPLACED_MIX_SELF_TEST])

    def test_a_replayed_mix_is_refused_without_a_mix_flag(self):
        s, b = server(face_authority())
        d = Driver(s)
        d.one('face.start_from',)
        self.assertNotIn('error', d.one('face.mix_region', region='nose', preset=b.face.presets()[3], share=0.4))
        text = s.export_text()
        self.assertIn('cg.face.mix_region(', text)
        s2, b2 = server(authority('v1'))                 # the same v1 start; no mix flag
        rb = b2.rebuild(text)
        self.assertIn('error', rb)
        self.assertIn(B.mix_refusal_text(), rb['error'])
        self.assertTrue(rb['error'].startswith('replay refused call '), rb['error'])

    def test_unplaced_mix_is_read_only_and_named_by_the_self_test(self):
        for made in (True, False):
            fa = B.FaceAuthority(unplaced_mix=made)
            with self.assertRaises(AttributeError):
                fa.unplaced_mix = not made
            self.assertIs(fa.unplaced_mix, made)
        s, b = server(authority('unplaced'))
        self.assertEqual(b.self_test(), [B.UNPLACED_MIX_SELF_TEST])
        s, b = server(authority())
        self.assertEqual(b.self_test(), [])

    def test_an_episode_refuses_an_unplaced_mix_authority(self):
        """As review of change 2, R1-1 for placed_mix: Episode(face=FaceAuthority(unplaced_mix=True)) refuses to
        start and closes its (fake) worker."""
        import episode as EP
        from m0_common import FakeWorker
        made = []

        def start(cls, *a, **k):
            made.append(FakeWorker())
            return made[-1]
        with mock.patch.object(B.WorkerClient, 'start', classmethod(start)):
            with self.assertRaises(RuntimeError) as cm:
                EP.Episode('topo:L2_1048', face=authority('unplaced'))
        self.assertIn('the backend failed its self-test (1 problems)', str(cm.exception))
        self.assertIn(B.UNPLACED_MIX_SELF_TEST, str(cm.exception))
        self.assertEqual(len(made), 1)
        self.assertTrue(made[0].closed)


@unittest.skipUnless(lib_ok('identity_v1', 'identity_v2', 'identity_v21'),
                     lib_why('identity_v1', 'identity_v2', 'identity_v21'))
class Records(unittest.TestCase):
    def test_every_face_record_names_its_library(self):
        fa = authority()
        cases = [('identity_v1', fs_load(fa, 'identity_v1', 'L2_0887')),
                 ('identity_v2', fs_load(fa, 'identity_v2', 'L2_0078')),
                 ('identity_v21', fs_load(fa, 'identity_v21', 'L2_0835')),
                 ('identity_v1', fs_start(fa))]
        if table_ok():
            cases.append(('identity_v21', fs_start(fa, v21=True)))
        for lib, fs in cases:
            for sums in ({}, {'face.adjust_nose_width': 0.5}):
                ev = fa.evaluate(dict(fs, sum=sums))
                self.assertEqual(ev.library, lib, (lib, fs['start'], sums))
                rec = ev.record()
                self.assertEqual(list(rec)[:1], ['library'], list(rec))       # the record starts with its library
                self.assertEqual(rec['library'], lib)
                self.assertEqual(json.loads(json.dumps(rec))['library'], lib)

    @unittest.skipUnless(table_ok(), table_why())
    def test_the_interim_flag_is_on_every_v21_start_result_only(self):
        self.assertEqual(FL.V21_INTERIM_FLAG, 'identity_v21 interim (C12)')          # the 16:29 ruling E's words
        fa = authority()
        for sums in ({}, {'face.adjust_nose_width': 0.5}):
            ev = fa.evaluate(fs_start(fa, v21=True, sums=sums))
            self.assertEqual(ev.flags, (FL.V21_INTERIM_FLAG,))
            self.assertEqual(ev.record()['flags'], [FL.V21_INTERIM_FLAG])
            self.assertEqual(fa.evaluate(fs_load(fa, 'identity_v21', 'L2_0835', sums=sums)).flags, ())
            self.assertEqual(fa.evaluate(fs_start(fa, sums=sums)).flags, (FL.V1_FLAG,))
            self.assertEqual(fa.evaluate(fs_load(fa, 'identity_v1', 'L2_0887', sums=sums)).flags, (FL.V1_FLAG,))
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from',)
        self.assertEqual(b.digests()['face']['flags'], [FL.V21_INTERIM_FLAG])
        self.assertNotIn('error', d.one('face.fit_measured', **fit_args()))
        self.assertNotIn('error', d.one('face.adjust_nose_width', delta_mm=1.0))
        self.assertEqual(b.live.flags, (FL.V21_INTERIM_FLAG,))
        same, detail, text = s.verify_replay()
        self.assertTrue(same, detail)
        self.assertEqual(b.rebuild(text)['digests']['face']['flags'], [FL.V21_INTERIM_FLAG])
        fa2 = authority('placed')                                    # a placed mix adds its own flag after it
        ev = fa2.evaluate(fs_start(fa2, v21=True, mix={'nose': {'preset': fa2.presets()[3], 'share': 0.4}}))
        self.assertEqual(ev.flags, (FL.V21_INTERIM_FLAG, B.PLACED_MIX_FLAG))

    def agent_texts(self, s, calls):
        d = Driver(s)
        out = []
        for c in calls:
            res, end = d.cell(c)
            out.append(json.dumps([res, end], default=str))
        out.append(s.export_text())
        return out

    def assert_no_flag(self, texts, what):
        for t in texts:
            for f in FLAG_TEXTS:
                self.assertNotIn(f, t, what)

    def test_no_agent_visible_text_prints_a_flag(self):
        R = SD.LANG.prims['face.adjust_nose_width']['delta_mm']['range'][1]
        cells = [[('face.adjust_nose_width', {'delta_mm': R})],
                 [('face.adjust_nose_width', {'delta_mm': 1.0}), ('face.adjust_jaw_width', {'delta_mm': -0.5})],
                 [('face.fit_measured', fit_args())],
                 [('face.mix_region', {'region': 'nose', 'preset': authority().presets()[3], 'share': 0.4})],
                 [('face.adjust_eye_depth', {'delta_mm': 1.0})],
                 [('doc.show', {'domain': d}) for d in S.SHOW_DOMAINS] + [('doc.export', {}), ('budget', {})],
                 [('doc.get', {'call': 'face.start_from'}), ('doc.get', {'call': 'face.adjust_nose_width'})],
                 [('render', {'views': ['front'], 'tier': 'P1'})],
                 [('doc.undo', {'cells': 1})]]
        sessions = [('v1 start (v1 machinery)', face_authority(), [('face.start_from', {})])]
        if table_ok():
            sessions.append(('v2.1 start', authority(), [('face.start_from', {})]))
        for what, fa, start in sessions:
            s, b = server(fa)
            texts = self.agent_texts(s, [start] + cells)
            self.assert_no_flag(texts, what)
            self.assertTrue(b.live.flags, what)                     # the face has a flag: the texts leave it out
        s, b = server(authority(), mode='generator')                 # a generator session's agent calls (v2 load)
        out = b.load_face('L2_0078', 'identity_v2')
        self.assertEqual(out['flags'], [FL.V2_FLAG])                # the generator's own reply names it
        self.assert_no_flag(self.agent_texts(s, cells[:2] + cells[5:]), 'identity_v2 load')
        self.assertEqual(b.live.flags, (FL.V2_FLAG,))


@unittest.skipUnless(data_ok(), DATA_WHY)
class RealExport(unittest.TestCase):
    def session(self):
        fa = authority() if table_ok() else face_authority()
        s, b = server(fa)
        d = Driver(s)
        self.assertNotIn('error', d.one('face.start_from',))
        return s, b, d

    def test_the_file_writes_each_sum_once_and_rebuilds(self):
        s, b, d = self.session()
        self.assertTrue(s.real)
        self.assertTrue(s.doc.sums)
        for n, v in (('face.adjust_nose_width', 1.0), ('face.adjust_jaw_width', -0.5), ('face.adjust_nose_width', 0.5),
                     ('face.adjust_chin_width', 0.25), ('face.adjust_chin_width', -0.25)):
            self.assertNotIn('error', d.one(n, delta_mm=v))
        text = s.export_text()
        calls = SD.parse_program(text)
        want = sorted([('nose_width', 1.5), ('jaw_width', -0.5), ('chin_width', 0.0)],
                      key=lambda x: SD.FACE_ADJUST.index('face.adjust_' + x[0]))
        self.assertEqual([(kw['feature'], kw['total_mm']) for n, kw in calls if n == SD.SET_DELTA], want)
        self.assertEqual([n for n, _ in calls if n.startswith('face.adjust_')], [])
        lines = text.splitlines()
        self.assertEqual(lines.count(SD.SUMS_COMMENT), 1)
        self.assertTrue(lines[lines.index(SD.SUMS_COMMENT) + 1].startswith('cg.face.set_delta('))
        same, detail, _ = s.verify_replay()
        self.assertTrue(same, detail)
        rb = b.rebuild(text)
        self.assertNotIn('error', rb)
        self.assertEqual(rb['digests'], b.digests())
        self.assertEqual(rb['program'], s.doc.program(SD.CHAR_NS))
        show = d.one('doc.show', domain='face_edits')['ok']
        self.assertIn('face.adjust_nose_width(delta_mm=1.5)' + S.SUM_MARK, show)
        self.assertNotIn('set_delta', show)

    def test_the_agent_endpoint_refuses_set_delta(self):
        s, b, d = self.session()
        key = s.doc.key()
        r = d.one('face.set_delta', feature='nose_width', total_mm=1.0)
        self.assertEqual(r.get('error'), 'face.set_delta is not available to the agent')
        self.assertEqual(s.doc.key(), key)

    def test_the_clamp_note_names_no_box(self):
        s, b, d = self.session()
        n = 'face.adjust_nose_width'
        R = SD.LANG.prims[n]['delta_mm']['range'][1]
        self.assertNotIn('error', d.one(n, delta_mm=R))
        _, end = d.cell([(n, {'delta_mm': 1.0})])
        notes = [x for x in end['notes'] if 'stays within' in x]
        self.assertEqual(len(notes), 1, end['notes'])
        self.assertTrue(notes[0].endswith(f'+-{R:g} mm'), notes[0])
        self.assertNotIn('box', notes[0])

    def test_a_replayed_sum_of_an_unbuilt_control_is_refused(self):
        s, b, d = self.session()
        self.assertNotIn('error', d.one('face.adjust_nose_width', delta_mm=1.0))
        self.assertNotIn('eye_depth', b.face.controls())
        r = d.one('face.adjust_eye_depth', delta_mm=1.0)
        self.assertIn('this control is not built yet', r.get('error', ''))
        text = s.export_text() + 'cg.face.set_delta(feature="eye_depth", total_mm=1.0)\n'
        rb = b.rebuild(text)
        self.assertIn('error', rb)
        self.assertIn('face.adjust_eye_depth: this control is not built yet on the real server', rb['error'])
        self.assertNotIn('error', b.rebuild(s.export_text()))


@unittest.skipUnless(data_ok() and shutil.which('git'), DATA_WHY + ', or git is not on PATH')
class AnthroBasis(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix='p1anthro-'))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def under(self, p):
        p = os.path.realpath(p)
        self.assertTrue(p.startswith(self.tmp + os.sep), p)          # hygiene: every path is in this test's temp dir
        return p

    def git(self, *a, **k):
        env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
        return subprocess.run(['git', '-C', ROOT] + list(a), env=env, capture_output=True, timeout=300, **k)

    def child(self, tree, name):
        out = self.under(os.path.join(self.tmp, name + '.json'))
        env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTHONHOME')}
        r = subprocess.run([sys.executable, '-I', '-B', os.path.abspath(__file__), '--anthro-child', tree, out],
                           capture_output=True, text=True, timeout=1200, env=env, cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        with open(out) as f:
            return json.load(f)

    def test_the_unplaced_branch_is_byte_equal_at_2182a43_and_here(self):
        if self.git('cat-file', '-e', A4_COMMIT + '^{commit}').returncode:
            self.skipTest('the commit 2182a43 is not in this repository')
        old = self.under(os.path.join(self.tmp, 'tree_2182a43'))
        os.makedirs(old)
        arc = self.git('archive', '--format=tar', A4_COMMIT, 'scene_server', 'design/primitives', 'mh_trial',
                       'mh_hair', 'mh_makeup')                                    # e2lib's sys.path folders
        self.assertEqual(arc.returncode, 0, arc.stderr[-500:])
        tar = self.under(os.path.join(self.tmp, 'tree.tar'))
        with open(tar, 'wb') as f:
            f.write(arc.stdout)
        with tarfile.open(tar) as t:
            t.extractall(old, filter='data')
        for rel, want in A4_FILES.items():
            with open(self.under(os.path.join(old, rel)), 'rb') as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), want, rel)
        a, b = self.child(old, 'before'), self.child(ROOT, 'after')
        self.assertEqual(a['files'], A4_FILES)                                            # 5.1's files, as pinned
        self.assertNotEqual(b['files']['scene_server/backend.py'], A4_FILES['scene_server/backend.py'])   # P1's
        moved = sorted(f for f in set(a['loaded']) & set(b['loaded']) if a['loaded'][f] != b['loaded'][f])
        self.assertEqual(sorted(set(moved) - set(P1_FILES) - set(LATER_FILES)), [],
                         'a loaded file neither P1 nor a later package changed differs')
        self.assertEqual((a['pins'], b['pins']), ([], []))
        self.assertEqual((a['D'], a['B'], a['n_names'], a['bo']), (b['D'], b['B'], b['n_names'], b['bo']))
        self.assertEqual(a['D'][0], 405)
        self.assertEqual(sorted(a['rows']), sorted(b['rows']))
        for k in a['rows']:
            self.assertEqual(a['rows'][k], b['rows'][k], k)                              # byte-equal, every key
        built, n = 0, a['n_names']
        for k, row in b['rows'].items():
            if not k.startswith('PR'):
                continue
            j, t = k[2:].split('/')
            if int(j) != a['bo'] and t == '0':                                           # every non-Bo face at T = 0
                self.assertNotIn('refused', row, k)
            if 'refused' not in row and 'a4_refused' not in row:
                self.assertEqual((row['ev_rest'], row['ev_W'], row['wp_W']), (row['a4_rest'], row['a4_Wx'], row['W2']),
                                 k)                                                       # evaluate IS 5.1's path
                self.assertEqual(row['a4_problems'], 0, k)
                built += 1
            else:
                self.assertEqual('refused' in row, 'a4_refused' in row or row.get('a4_problems', 0) > 0, k)
            if t == '1':                                                                  # the totals moved W
                self.assertNotEqual(row['z405'], b['rows'][f'PR{j}/0']['z405'], k)
        self.assertGreaterEqual(built, n - 1)
        self.assertEqual(sum('refused' not in r for k, r in b['rows'].items() if not k.startswith('PR')),
                         2 * len(V1_LOADS))
        print(f'\nanthro basis: {len(b["rows"])} faces ({built} built on 5.1\'s path; refused: '
              f'{sum("refused" in r for r in b["rows"].values())}), byte-equal at 2182a43 and here; loaded files '
              f'P1 changed: {", ".join(f for f in moved if f in P1_FILES)}; later packages changed: '
              f'{", ".join(f for f in moved if f in LATER_FILES) or "none"}', flush=True)

    def test_the_adjust_entries_keep_2182a43_s_names_order_and_ranges(self):
        """F1's check (the 16:29 F1-erratum note): the 36 face.adjust_* names, their order and ranges stay 2182a43's;
        their notes moved (P1's api_build edits)."""
        if self.git('cat-file', '-e', A4_COMMIT + '^{commit}').returncode:
            self.skipTest('the commit 2182a43 is not in this repository')
        r = self.git('show', f'{A4_COMMIT}:design/primitives/api.json')
        self.assertEqual(hashlib.sha256(r.stdout).hexdigest(), A4_API_SHA)
        old = json.loads(r.stdout)
        with open(API) as f:
            new = json.load(f)

        def adj(api):
            return [(p['name'], [(a['name'], a['type'], a['range'], a.get('default')) for a in p['args']])
                    for p in api['primitives'] if p['name'].startswith('face.adjust_')]
        self.assertEqual(len(adj(new)), 36)
        self.assertEqual(adj(old), adj(new))
        self.assertEqual([n for n, _ in adj(new)], list(SD.FACE_ADJUST))
        notes = [(p['args'][0].get('note'), q['args'][0].get('note'))
                 for p, q in zip([p for p in old['primitives'] if p['name'].startswith('face.adjust_')],
                                 [p for p in new['primitives'] if p['name'].startswith('face.adjust_')])]
        self.assertEqual(sum(a != b for a, b in notes), 28)
        self.assertFalse([b for a, b in notes if b and ('box' in b or 'keeps the' in b)])


if __name__ == '__main__':
    unittest.main(verbosity=2)
