"""face.fit_measured without the iris on the real server, and the faces a fit is
refused on. Plain Python, no Blender: a BlenderBackend
without a worker, the proto Server, the real FaceAuthority (D: face data, read in place).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_fit_iris_test.py

R3a prints no iris row, so compare_shape's fit_args is the 20 named-feature arguments. Left out of the fit, the iris
features drifted up to 4.6 mm (the 16 Nov probe); the fit now anchors them at the fit's base, the start face's values,
with se backend.IRIS_HOLD_SE_MM, and the reply says iris='held_at_start'. Pinned here:
  - the 20-argument call is served on the real server, the reply carries the marker, the iris features are unchanged
    (a v2.1 placed start and a registered v1 start);
  - a partial iris set refuses with the proto's fixed text and changes nothing;
  - all 26 given: the fitted weights equal, byte for byte, the fit without this change (FaceFit / PlacedFit called
    directly with the call's targets), and the reply has no marker;
  - the anchor's cost: on 2 real fits the named-target RMS residual is within +0.15 mm of the fit that simply leaves
    the iris out (the 16 Nov probe: median 0.38 -> 0.48 mm).
FitRefusal:
  - FaceAuthority.fit_refusal: FIT_PLACED_TEXT for a loaded placed face, None for a start and an unplaced identity_v1
    load; at the authority an unplaced v1 fit is FaceFit.fit's, byte for byte. Through the server a fit on any loaded
    face is the proto's own start-first refusal (doc.face_start is None), before the authority: no internal error.
Nothing of the face is printed.
"""
import math
import os
import sys
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)
from m0_common import B, S, data_ok, snapshot  # noqa: E402   (m0_common pins the BLAS threads before numpy loads)

import numpy as np  # noqa: E402

import facelib as FL  # noqa: E402
import fit_reply as FR  # noqa: E402
from m0_common import Driver  # noqa: E402

IRIS_ARGS = S.FIT_IRIS_ARGS
NAMED = ('jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width', 'eye_height',
         'upper_lip_height', 'lower_lip_height', 'brow_height')
_FA = {}


def authority(v1=False):
    k = 'v1' if v1 else 'v21'
    if k not in _FA:
        _FA[k] = B.FaceAuthority(v1_starts=v1)
    return _FA[k]


# what data_ok() checks (m0_common): the MetaHuman library and the face-control data
DATA_WHY = (f'needs the MetaHuman library and the face-control data: {B.MH_LIB}/face_model_presets.npz or '
            f'{B.E2_OUT}/controls_anchored.npz is missing (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')


@unittest.skipUnless(data_ok(), DATA_WHY)
class FitIris(unittest.TestCase):
    V1 = False

    def setUp(self):
        self.fa = authority(self.V1)
        self.b = B.BlenderBackend(worker=None, face=self.fa, built=('face',),
                                  template={'kind': 'topo', 'face': 'L2_1048', 'id': 'topo:L2_1048'})
        self.s = S.Server(self.b, budget=24)
        self.b.bind(self.s)
        self.tok = self.s.attach('test')
        self.one('face.start_from')

    def tearDown(self):
        self.b.close()

    def one(self, name, **kw):
        self.s.begin('cell', client=self.tok)
        r = self.s.handle(name, kw, client=self.tok)
        self.s.end('error' not in r)
        return r

    def observed(self, doc=None):
        ev = self.fa.evaluate(self.fa.canonical(doc or self.s.doc, self.b.gen))
        return dict(zip(FR.OBSERVED, (float(v) for v in self.fa.fitter().observe_placed(ev.W, ev.t_place))))

    def targets(self, y0, seed, iris=False):
        rng = np.random.default_rng(seed)
        kw = {f'{f}_mm': round(y0[f] + float(rng.normal(0, 0.8)), 2) for f in NAMED}
        kw.update({f'{f}_se_mm': 1.0 for f in NAMED})
        if iris:
            kw.update({f'{f}_mm': round(y0[f] + float(rng.normal(0, 0.8)), 2) for f in FR.IRIS})
            kw.update({f'{f}_se_mm': 1.0 for f in FR.IRIS})
        return kw

    def test_twenty_arguments_are_served_and_the_iris_held(self):
        y0 = self.observed()
        r = self.one('face.fit_measured', **self.targets(y0, 11))
        self.assertIn('ok', r, r.get('error'))
        rep = r['ok']
        self.assertEqual(list(rep), list(FR.KEYS) + [B.IRIS_KEY])
        self.assertEqual(rep[B.IRIS_KEY], B.IRIS_HELD)
        self.assertEqual(B.IRIS_HOLD_SE_MM, 0.05)                           # review S3: the ruled se, pinned
        self.assertEqual(list(rep['quality']), list(NAMED))
        y1 = self.observed()
        for f in FR.IRIS:
            self.assertLessEqual(abs(y1[f] - y0[f]), 0.01, f)
        self.assertGreater(max(abs(y1[f] - y0[f]) for f in NAMED), 0.1)       # the fit did move the face

    def test_a_partial_iris_set_refuses(self):
        y0 = self.observed()
        full = self.targets(y0, 12, iris=True)
        for drop in (IRIS_ARGS[:1], IRIS_ARGS[2:], IRIS_ARGS[1::2]):
            before = snapshot(self.s)
            r = self.one('face.fit_measured', **{k: v for k, v in full.items() if k not in drop})
            self.assertEqual(r.get('error'), S.FIT_IRIS_PARTIAL, drop)
            self.assertEqual(snapshot(self.s)[:3], before[:3], drop)            # doc, scene, line unchanged

    def test_all_26_is_the_fit_as_before(self):
        y0 = self.observed()
        kw = self.targets(y0, 13, iris=True)
        self.assertFalse(B.iris_held(kw))
        r = self.one('face.fit_measured', **kw)
        self.assertIn('ok', r, r.get('error'))
        self.assertEqual(list(r['ok']), list(FR.KEYS))
        fs = self.fa.canonical(self.s.doc, self.b.gen)
        Wb = self.fa.weight_parts(fs)[0]
        W0, t = self.base(fs)
        tg, se = B.fit_targets(kw)
        direct = np.array(self.fa.fitter().fit(np.array(W0, np.float64, copy=True), tg, se,
                                               t_place=t), np.float64)
        self.assertEqual(Wb.tobytes(), direct.tobytes())

    def base(self, fs):
        if self.V1:
            return self.fa.start_mean(), None
        pool = self.fa.start_pool(fs['start'])
        return pool.W, pool.t_place

    def test_the_anchor_costs_little_named_fit(self):
        y0 = self.observed()
        fs0 = self.fa.canonical(self.s.doc, self.b.gen)
        W0, t = self.base(fs0)
        ff = self.fa.fitter()
        for seed in (21, 22):
            kw = self.targets(y0, seed)
            tg, se = B.fit_targets(kw)
            out = ff.fit(np.array(W0, np.float64, copy=True), tg, se, t_place=t)
            y_out = ff.observe_placed(out, t)
            r = self.one('face.fit_measured', **kw)
            self.assertIn('ok', r, r.get('error'))
            y_held = self.observed()
            idx = [FR.OBSERVED.index(f) for f in NAMED]
            rms_out = math.sqrt(sum((float(y_out[i]) - tg[FR.OBSERVED[i]]) ** 2 for i in idx) / len(idx))
            rms_held = math.sqrt(sum((y_held[f] - tg[f]) ** 2 for f in NAMED) / len(NAMED))
            self.assertLessEqual(rms_held, rms_out + 0.15, seed)
            print(f'  anchor cost, fit {seed}: named RMS {rms_out:.2f} -> {rms_held:.2f} mm', file=sys.stderr)


@unittest.skipUnless(data_ok(), DATA_WHY)
class FitIrisV1Start(FitIris):
    """The registered v1 start (FaceFit's own observation, no placement)."""
    V1 = True


V21_FACE, V1_FACE = 'L2_0016', 'L2_0887'


@unittest.skipUnless(data_ok() and all(os.path.isdir(FL.library_root(n)) for n in ('identity_v1', 'identity_v21')),
                     DATA_WHY + f', or the v1 or v2.1 library folder is missing ({FL.library_root("identity_v1")}, '
                     f'{FL.library_root("identity_v21")}; set $CHARGEN_MH_LIB and $CHARGEN_MH_LIB_V21)')
class FitRefusal(unittest.TestCase):
    def setUp(self):
        self.fa = authority()

    def fs(self, lf, fit=None, sums=None):
        return {'load': dict(lf.ref), 'start': None, 'fit': fit, 'mix': {}, 'sum': sums or {}}

    def targets(self, lf):
        ev = self.fa.evaluate(self.fs(lf))
        y = self.fa.fitter().observe_placed(ev.W, ev.t_place)
        kw = {f'{f}_mm': round(float(y[i]) + 0.5, 2) for i, f in enumerate(FR.OBSERVED)}
        kw.update({f'{f}_se_mm': 1.0 for f in FR.OBSERVED})
        return kw

    def test_fit_refusal_names_the_refused_faces(self):
        v21 = self.fa.load('identity_v21', V21_FACE)
        v1 = self.fa.load('identity_v1', V1_FACE)
        start = {'load': None, 'start': dict(self.fa.start_ref()), 'fit': None, 'mix': {}, 'sum': {}}
        self.assertIsNone(self.fa.fit_refusal(start))
        self.assertIsNone(self.fa.fit_refusal(self.fs(v1)))
        self.assertEqual(self.fa.fit_refusal(self.fs(v21)), B.FIT_PLACED_TEXT)
        self.assertIsNone(self.fa.fit_refusal({'load': None, 'start': None, 'fit': None, 'mix': {}, 'sum': {}}))

    def test_an_unplaced_v1_fit_is_facefits(self):
        lf = self.fa.load('identity_v1', V1_FACE)
        fit = self.targets(lf)
        tg, se = B.fit_targets(fit)                                       # FaceFit.fit's bytes
        direct = np.array(self.fa.fitter().fit(np.array(self.fa.library_weights(lf), np.float64, copy=True), tg, se),
                          np.float64)
        self.assertEqual(self.fa.weight_parts(self.fs(lf, fit=fit))[0].tobytes(), direct.tobytes())
        b = B.BlenderBackend(worker=None, face=self.fa, mode='generator', built=('face',),
                             template={'kind': 'topo', 'face': 'L2_1048', 'id': 'topo:L2_1048'})
        s = S.Server(b, budget=24)
        b.bind(s)
        try:
            b.load_face(V1_FACE, 'identity_v1')
            before = snapshot(s)
            r = Driver(s).one('face.fit_measured', **fit)
            self.assertTrue(r.get('error', '').startswith('face.fit_measured: the fit is centred on the start face'),
                            r)                                            # the proto's check, before the authority
            self.assertEqual(snapshot(s)[:3], before[:3])                 # doc, scene, line unchanged
            self.assertEqual(s.internal_errors, [])
        finally:
            b.close()


if __name__ == '__main__':
    unittest.main()
