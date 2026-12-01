"""face.set_shape on the real server's path (the fitter round). Plain Python on the laptop with the real
libraries (D:), no Blender.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m3_set_shape_test.py

  (Every test runs on the R3a start: the pooled-mean head through runner/r3a_faces' authority, the face the weights map
  of fit_model_v2 is built at.)
  Apply      on the placed start the shape is W = W0 + WeightSpace.B @ weights (its weights rounded to 4 decimals),
             T_place stays the face's, and the placed guards ran (state['edit_guard'])
  Order      deltas after a shape add on top of it; a second shape replaces the first and clears the deltas (a note);
             doc.undo brings the old face back
  File       the canonical file writes the shape once, after the start and before the deltas, and a replay server
             applies the file to the same face (the same rest, bit for bit)
  Refusals   a wrong length, a non-number, and a shape the guards refuse change nothing
  Varied     a varied person (r3a_faces.varied_state: the start's state plus a stored shape) loads as the start plus
             face.set_shape of that shape (the same W and rest); a stored shape the guards refuse does not load;
             admission refuses a changed base, a short shape and a label key
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m0_common import B, S, Driver, data_ok, snapshot  # noqa: E402  (BLAS env first)
import numpy as np  # noqa: E402

SD = B.SD
START = '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev/pool/pool_mean_state.json'
_FA = {}


FIT_MODEL = '/data/chargen_data/agent_tmp/fitter/model/fit_model_v2.npz'
_FM = {}


def weights(seed, scale=0.5):
    """A plausible shape: the fitter's weights map of a random draw of its shape coefficients (scale x N(0, 1));
    scale 12 makes one the guards refuse."""
    if 'm' not in _FM:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from measure import photo_fit as PF
        _FM['m'] = PF.FitModel(FIT_MODEL)
    m = _FM['m']
    return m.weights(np.random.default_rng(seed).standard_normal(m.K) * scale)


def fit_ok():
    return data_ok() and os.path.isfile(FIT_MODEL) and os.path.isfile(START)


FIT_WHY = (f'needs the MetaHuman library, the face-control data, the photo fitter model and the pooled-mean start '
           f'state: {B.MH_LIB}/face_model_presets.npz, {B.E2_OUT}/controls_anchored.npz, {FIT_MODEL} or {START} is '
           'missing (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT; the last two paths are fixed)')


def r3a_authority():
    if 'fa' not in _FA:
        import hashlib
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if root not in sys.path:
            sys.path.insert(0, root)
        import runner.r3a_faces as F
        with open(START, 'rb') as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        _FA['fa'] = F.authority_class()({F.POOL_MEAN_FACE: {'path': START, 'sha256': sha}}, screening=True)
        _FA['ref'] = (F.POOL_MEAN_FACE, F.LIBRARY_NAME, sha)
    return _FA['fa'], _FA['ref']


def loaded(replay=False):
    """A generator-mode server on the R3a authority with the pooled-mean start loaded (replay: a replay server, which
    applies the file's face.set_delta sums)."""
    fa, (fid, lib, sha) = r3a_authority()
    b = B.BlenderBackend(worker=None, face=fa, built=('face',), mode='generator',
                         template={'kind': 'topo', 'face': fid, 'library': lib, 'id': f'topo:{fid}'})
    s = S.Server(b, budget=0, publish=False, replay=True) if replay else S.Server(b, budget=24)
    b.bind(s)
    b.load_face(fid, lib, sha256=sha)
    return s, b, Driver(s)


@unittest.skipUnless(fit_ok(), FIT_WHY)
class Apply(unittest.TestCase):
    def test_the_shape_is_the_weight_space_step(self):
        s, b, D = loaded()
        W0, t0 = b.live.W.copy(), b.live.t_place.copy()
        w = weights(1)
        r = D.one('face.set_shape', weights=w)
        self.assertIn('ok', r, r)
        fa = b.face
        Wx = W0 + (fa.ws.B @ np.asarray(w)).reshape(W0.shape)
        np.testing.assert_allclose(b.live.W, Wx, rtol=0, atol=2e-12)     # exactify's rounding only
        np.testing.assert_array_equal(b.live.t_place, t0)
        self.assertIn('edit_guard', b.live.state)
        self.assertEqual(s.doc.face_shape, tuple(w))

    def test_weights_are_rounded_once(self):
        s, b, D = loaded()
        w = [x + 1.23456e-6 for x in weights(2)]
        self.assertIn('ok', D.one('face.set_shape', weights=w))
        self.assertEqual(list(s.doc.face_shape), [round(x, 4) + 0.0 for x in w])


@unittest.skipUnless(fit_ok(), FIT_WHY)
class Order(unittest.TestCase):
    def test_deltas_on_top_and_a_second_shape_replaces(self):
        s, b, D = loaded()
        D.one('face.set_shape', weights=weights(3))
        k_shape = b.live.key
        D.one('face.adjust_nose_width', delta_mm=1.0)
        self.assertNotEqual(b.live.key, k_shape)
        self.assertEqual(s.doc.face_sum, {'face.adjust_nose_width': 1.0})
        r, end = D.cell([('face.set_shape', {'weights': weights(4)})])
        self.assertIn('ok', r[0], r)
        self.assertTrue(any('replaced 1 face deltas' in n for n in end['notes']), end['notes'])
        self.assertEqual(s.doc.face_sum, {})
        D.one('doc.undo', cells=1)
        self.assertEqual(b.update_face().key, b.face.evaluate(b.face.canonical(s.doc, b.gen)).key)
        self.assertEqual(s.doc.face_sum, {'face.adjust_nose_width': 1.0})


@unittest.skipUnless(fit_ok(), FIT_WHY)
class File(unittest.TestCase):
    def test_the_file_and_its_replay(self):
        s, b, D = loaded()
        w = weights(5)
        D.one('face.set_shape', weights=w)
        D.one('face.adjust_jaw_width', delta_mm=-0.75)
        prog = s.doc.program(SD.CHAR_NS)
        names = [n for n, _ in prog if n.startswith('face.')]
        self.assertEqual(names, ['face.set_shape', 'face.set_delta'])
        text = SD.export_text(s.doc)
        calls = SD.parse_program(text)
        self.assertEqual(dict(calls)['face.set_shape']['weights'], w)
        s2, b2, D2 = loaded(replay=True)
        s2.begin('replay', client=D2.tok)
        for n, kw in calls:
            if n.startswith('face.'):
                r = s2.handle(n, kw, client=D2.tok)
                self.assertNotIn('error', r, (n, r))
        s2.end(True)
        np.testing.assert_array_equal(b2.update_face().rest, b.live.rest)


@unittest.skipUnless(fit_ok(), FIT_WHY)
class Refusals(unittest.TestCase):
    def test_bad_weights_change_nothing(self):
        s, b, D = loaded()
        for bad in (weights(6)[:-1], weights(6) + [0.0], ['x'] * SD.SHAPE_N):
            before = snapshot(s)
            r = D.one('face.set_shape', weights=bad)
            self.assertIn('error', r)
            self.assertEqual(snapshot(s)[0], before[0])

    def test_a_shape_the_guards_refuse(self):
        s, b, D = loaded()
        k0 = b.live.key
        r = D.one('face.set_shape', weights=weights(7, scale=12.0))
        self.assertIn('error', r)
        self.assertIn('guards', r['error'])
        self.assertIsNone(s.doc.face_shape)
        self.assertEqual(b.update_face().key, k0)


def varied_authority(states):
    """An R3a screening authority with the start and the given varied states (written to a temp folder)."""
    import hashlib
    import tempfile
    fa, (fid, lib, sha) = r3a_authority()
    import runner.r3a_faces as F
    d = tempfile.mkdtemp(prefix='m3v-')
    reg = {F.POOL_MEAN_FACE: {'path': START, 'sha256': sha}}
    for st in states:
        p = os.path.join(d, st['id'] + '.json')
        with open(p, 'wb') as f:
            f.write(F.canonical_bytes(st))
        reg[st['id']] = {'path': p, 'sha256': F.state_sha256(st)}
    return F, F.authority_class()(reg, screening=True), reg


@unittest.skipUnless(fit_ok(), FIT_WHY)
class Varied(unittest.TestCase):
    def test_a_varied_face_is_the_start_plus_its_shape(self):
        import json
        start = json.load(open(START))
        s, b, D = loaded()
        w = weights(11)
        D.cell([(SD.SET_SHAPE, {'weights': w})])
        want_W, want_rest = b.live.W.copy(), np.asarray(b.live.rest).copy()
        import runner.r3a_faces as F
        st = F.varied_state(start, 'dev60001', [round(float(x), 4) for x in w],
                            {'draw_version': 'test', 'seed': [1, 2, 3], 'kind': 'tail'})
        F, fa, reg = varied_authority([st])
        b2 = B.BlenderBackend(worker=None, face=fa, built=('face',), mode='generator',
                              template={'kind': 'topo', 'face': F.POOL_MEAN_FACE, 'library': F.LIBRARY_NAME,
                                        'id': f'topo:{F.POOL_MEAN_FACE}'})
        s2 = S.Server(b2, budget=24)
        b2.bind(s2)
        b2.load_face('dev60001', F.LIBRARY_NAME, sha256=reg['dev60001']['sha256'])
        b2.update_face()
        self.assertTrue(np.array_equal(b2.live.W, want_W))
        self.assertTrue(np.array_equal(np.asarray(b2.live.rest), want_rest))
        self.assertIn('edit_guard', b2.live.state)

    def test_refused_states(self):
        import json
        import runner.r3a_faces as F
        start = json.load(open(START))
        good = F.varied_state(start, 'dev60002', weights(12), {'draw_version': 'test', 'seed': [1], 'kind': 'tail'})
        inp = F.Inputs()
        F.admit_varied(good, inp)
        bad_base = dict(good, rule='other')
        short = dict(good, shape=good['shape'][:-1])
        label = dict(good, varied=dict(good['varied'], age='x'))
        for st in (bad_base, short, label):
            with self.assertRaises(F.R3aFaceError):
                F.admit_varied(st, inp)
        with self.assertRaises(F.R3aFaceError):
            F.varied_state(dict(start, rule='other'), 'dev60003', weights(12), good['varied'])

    def test_a_shape_the_guards_refuse_does_not_load(self):
        import json
        import runner.r3a_faces as F
        start = json.load(open(START))
        st = F.varied_state(start, 'dev60004', weights(13, scale=12), {'draw_version': 'test', 'seed': [1],
                                                                       'kind': 'tail'})
        F, fa, reg = varied_authority([st])
        b2 = B.BlenderBackend(worker=None, face=fa, built=('face',), mode='generator',
                              template={'kind': 'topo', 'face': F.POOL_MEAN_FACE, 'library': F.LIBRARY_NAME,
                                        'id': f'topo:{F.POOL_MEAN_FACE}'})
        s2 = S.Server(b2, budget=24)
        b2.bind(s2)
        with self.assertRaises(Exception):
            b2.load_face('dev60004', F.LIBRARY_NAME, sha256=reg['dev60004']['sha256'])
            b2.update_face()


if __name__ == '__main__':
    unittest.main()
