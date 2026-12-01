"""The photo fitter (measure/photo_fit.py) on a SYNTHETIC shape model (random smooth basis on a synthetic point cloud;
no MetaHuman data). Runs in any interpreter with numpy (m2_run.py --tools too).
  Recover   noise-free points of a known shape seen by a known camera: the fit gives the shape back (front and a
            turned view; two views better than one), and the camera's yaw.
  Rest      a photo marked at rest holds its expression at zero; a free one explains a planted expression.
  Exclude   a region left out of a view does not move the shape (its points may be anything).
  Calib     the reader's offset: a known offset added to the points and taken off by the calibration gives the same
            fit; points with too few calibration photos get no offset.
  Controls  the map onto the face controls: a shape made by the controls' own Jacobian gives those edits back; every
            edit stays in its range.
"""
import math
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from measure import photo_fit as PF  # noqa: E402

K, NE = 12, 3


def synthetic_model(seed=0):
    rng = np.random.default_rng(seed)
    # a head-like ellipsoid cap of 478 points (cm, DNA axes: x left, y up, z front), centre at y = 160
    u = rng.uniform(-1.1, 1.1, 478)
    v = rng.uniform(-1.2, 1.0, 478)
    X = np.stack([7.0 * np.sin(u), 160.0 + 9.0 * v, 9.0 * np.cos(u) * np.cos(0.5 * v)], 1)
    X[468] = [3.2, 163.0, 8.0]                          # the two iris points: the inter-ocular distance
    X[473] = [-3.2, 163.0, 8.0]
    # smooth shape directions (low-order polynomials of the position), scaled to ~0.4 cm
    P = (X - X.mean(0)) / 8.0
    feats = [P[:, 0], P[:, 1], P[:, 2], P[:, 0] * P[:, 1], P[:, 1] ** 2, P[:, 0] ** 2]
    B = np.zeros((478, 3, K))
    for k in range(K):
        f = feats[k % len(feats)] * (1.0 + 0.3 * rng.standard_normal(478) * 0)
        d = rng.standard_normal(3)
        B[:, :, k] = 0.4 * f[:, None] * d[None, :] / np.linalg.norm(d)
    E = np.zeros((478, 3, NE))
    region = np.full(478, 5, np.int8)
    region[:60] = 0
    region[60:100] = 1
    region[100:160] = 2
    region[160:220] = 3
    region[468:] = 0
    mouth = region == 3
    E[mouth, 1, 0] = 0.5                                 # expression 0 lifts the mouth
    E[mouth, 0, 1] = 0.3 * np.sign(X[mouth, 0])          # expression 1 widens it
    E[:60, 1, 2] = -0.2                                  # expression 2 lowers the eye points
    tri = np.repeat(X[:, None, :], 3, 1) + np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0]])[None]
    tri[:, 2] += 0.0
    # corners ordered so the normal faces +z (the front): (e1 x e2) = +z
    tri_B = np.repeat(B[:, None], 3, 1)
    tight = np.ones(478, bool)
    tight[468:] = False
    cand = X[region == 5][:50]
    P3 = 40
    J = rng.standard_normal((P3, 3, 4)) * 0.1
    d = dict(K=np.int64(K), sigma=np.ones(K, np.float32), lm_mean=X, lm_B=B, lm_E=E, lm_tri_mean=tri, lm_tri_B=tri_B,
             lm_region=region, lm_tight=tight, oval_idx=np.arange(400, 436, dtype=np.int32), cand_mean=cand,
             cand_B=np.zeros((len(cand), 3, K)), cand_E=np.zeros((len(cand), 3, NE)),
             expr_rows=np.array(['e0', 'e1', 'e2']), head_centre=X.mean(0), map_names=np.array(
                 [f'face.adjust_c{i}' for i in range(4)]), map_r0=X[:P3], map_J=J,
             map_ranges=np.array([[-3.0, 3.0]] * 4), map_mean=X[:P3], map_B=np.zeros((P3, 3, K)),
             pca_sha256=np.array('x'), corr_sha256=np.array('x'), expr_sha256=np.array('x'),
             start_sha256=np.array('x'))
    g = np.random.default_rng(11)
    d.update(shape_z0=g.standard_normal(NW) * 0.1, shape_Zm=g.standard_normal((K, NW)) * 0.5)   # the v2 weights map
    return PF.FitModel(d), d


def photo(m, z, e, yaw_deg, W=768, H=1024, f=3072.0, dist=60.0):
    v = PF.View(np.zeros((478, 2)), W, H, yaw_deg=yaw_deg)
    v.t = np.array([0.0, 0.0, dist])
    v.logf = math.log(f)
    X = m.lm_mean + m.lm_B @ z + m.lm_E @ e - m.centre
    uv, _ = v.project(X)
    return uv


def gap(m, z, zt):
    a = m.lm_mean + m.lm_B @ z
    b = m.lm_mean + m.lm_B @ zt
    return float(np.linalg.norm(a - b, axis=1).mean())


class Recover(unittest.TestCase):
    def setUp(self):
        self.m, _ = synthetic_model()
        self.zt = np.random.default_rng(1).standard_normal(K) * 1.5

    def test_front_and_turned(self):
        m, zt = self.m, self.zt
        g0 = gap(m, np.zeros(K), zt)
        for yaw in (0.0, 25.0):
            uv = photo(m, zt, np.zeros(NE), yaw)
            f = PF.Fitter(m, [PF.View(uv, 768, 1024, rest=True, exclude=('oval',))], sigma=0.01).run()
            # depth is partly hidden in one front view (a synthetic basis with random depth parts): half the gap
            self.assertLess(gap(m, f.z, zt), (0.6 if yaw == 0.0 else 0.35) * g0, yaw)
            self.assertAlmostEqual(f.views[0].yaw_pitch_roll()[0], yaw, delta=2.0)

    def test_two_views_not_worse(self):
        m, zt = self.m, self.zt
        rng = np.random.default_rng(2)
        uv1 = photo(m, zt, np.zeros(NE), 0.0) + rng.normal(0, 1.0, (478, 2))
        uv2 = photo(m, zt, np.zeros(NE), 30.0) + rng.normal(0, 1.0, (478, 2))
        one = PF.Fitter(m, [PF.View(uv1, 768, 1024, rest=True, exclude=('oval',))], sigma=0.02).run()
        two = PF.Fitter(m, [PF.View(uv1, 768, 1024, rest=True, exclude=('oval',)),
                            PF.View(uv2, 768, 1024, yaw_deg=20.0, rest=True, exclude=('oval',))], sigma=0.02).run()
        self.assertLessEqual(gap(m, two.z, zt), gap(m, one.z, zt) * 1.05)


class Rest(unittest.TestCase):
    def test_rest_holds_expression(self):
        m, _ = synthetic_model()
        uv = photo(m, np.zeros(K), np.array([0.6, 0.0, 0.0]), 0.0)
        f = PF.Fitter(m, [PF.View(uv, 768, 1024, rest=True, exclude=('oval',))]).run()
        self.assertTrue(np.all(f.views[0].e == 0.0))
        g = PF.Fitter(m, [PF.View(uv, 768, 1024, rest=False, exclude=('oval',))], expr_prior=0.1).run()
        self.assertGreater(float(g.views[0].e[0]), 0.3)
        self.assertIn('e0', g.expression(g.views[0]))


class Exclude(unittest.TestCase):
    def test_excluded_region_does_not_move_shape(self):
        m, _ = synthetic_model()
        zt = np.random.default_rng(3).standard_normal(K)
        uv = photo(m, zt, np.zeros(NE), 0.0)
        bad = uv.copy()
        bad[m.region == 3] += 40.0                        # the mouth points far off (a smile the model cannot pose)
        a = PF.Fitter(m, [PF.View(uv, 768, 1024, rest=True, exclude=('oval', 'mouth'))], sigma=0.01).run()
        b = PF.Fitter(m, [PF.View(bad, 768, 1024, rest=True, exclude=('oval', 'mouth'))], sigma=0.01).run()
        self.assertLess(float(np.abs(a.z - b.z).max()), 1e-6)
        c = PF.Fitter(m, [PF.View(bad, 768, 1024, rest=True, exclude=('oval',))], sigma=0.01).run()
        self.assertGreater(float(np.abs(a.z - c.z).max()), 1e-3)


class Calib(unittest.TestCase):
    def test_offset_taken_off(self):
        m, _ = synthetic_model()
        zt = np.random.default_rng(4).standard_normal(K)
        uv = photo(m, zt, np.zeros(NE), 0.0)
        coef = np.zeros((478, 2, 3))
        coef[:, 0, 0] = 0.02                               # the reader puts every point 2 % of the iod to the right
        n = np.full(478, 100)
        cal = PF.Calibration({'coef': coef, 'n': n, 'yaw_range': np.array([-40.0, 40.0])})
        iod, R = PF.face_frame(uv)
        shifted = uv + (np.tile([0.02, 0.0], (478, 1)) @ R) * iod
        clean = PF.fit_photos(m, [{'pts': uv, 'W': 768, 'H': 1024, 'rest': True}], sigma=0.01)
        fixed = PF.fit_photos(m, [{'pts': shifted, 'W': 768, 'H': 1024, 'rest': True}], calib=cal, sigma=0.01)
        self.assertLess(gap(m, fixed.z, clean.z), 0.02)
        n2 = n.copy()
        n2[:10] = 5
        cal2 = PF.Calibration({'coef': coef, 'n': n2, 'yaw_range': np.array([-40.0, 40.0])})
        self.assertTrue(np.all(cal2.bias(0.0)[:10] == 0.0))
        self.assertTrue(np.allclose(cal2.bias(0.0)[10:, 0], 0.02))
        self.assertTrue(np.allclose(cal2.bias(99.0), cal2.bias(40.0)))    # clamped to the calibrated yaw range


class Controls(unittest.TestCase):
    def test_map_gives_edits_back(self):
        m, d = synthetic_model()
        edits = np.array([1.0, -0.5, 2.0, 0.0])
        m.map_mean = m.map_r0 + m.map_J @ edits            # the 'fitted shape' is exactly these edits at z = 0
        got = m.controls(np.zeros(K), ridge=1e-6)
        for nm, e in zip(m.map_names, edits):
            self.assertAlmostEqual(got[nm], e, delta=0.05)
        m.map_mean = m.map_r0 + m.map_J @ np.array([30.0, -30.0, 0.0, 0.0])
        got = m.controls(np.zeros(K))
        self.assertTrue(all(-3.0 <= v <= 3.0 for v in got.values()))


NW = 405                                 # face.set_shape's weights


class Weights(unittest.TestCase):
    """FitModel.weights: shape_z0 + zc @ shape_Zm, rounded to 4 decimals; None without the v2 map."""

    def test_map(self):
        m, d = synthetic_model()
        zc = np.random.default_rng(2).standard_normal(K)
        w = m.weights(zc)
        self.assertEqual(len(w), NW)
        np.testing.assert_allclose(w, d['shape_z0'] + zc @ d['shape_Zm'], atol=5.1e-5)
        self.assertEqual(m.weights(None), [round(float(x), 4) + 0.0 for x in d['shape_z0']])
        d2 = {k: v for k, v in d.items() if not k.startswith('shape_')}
        self.assertIsNone(PF.FitModel(d2).weights(zc))


class Body(unittest.TestCase):
    """measure.face_fit's body (face_fit_body.py) on the synthetic model: the reply's rows and the refusals."""

    def setUp(self):
        from measure import face_fit_body as FB, registry, rules
        self.FB, self.registry, self.rules = FB, registry, rules
        self.m, _ = synthetic_model()

    def test_value_rows_and_types(self):
        FB, registry, rules = self.FB, self.registry, self.rules
        zt = np.random.default_rng(5).standard_normal(K)
        photos = [{'pts': photo(self.m, zt, np.zeros(NE), 0.0), 'W': 768, 'H': 1024, 'rest': True},
                  {'pts': photo(self.m, zt, np.zeros(NE), 25.0), 'W': 768, 'H': 1024, 'yaw0': 20.0,
                   'exclude': ('mouth',)}]
        v = FB.fit_value(self.m, None, photos, ['ref1', 'ref2'])
        self.assertEqual(set(v), {'shape', 'c0', 'c1', 'c2', 'c3', 'photo1', 'photo2'})
        self.assertEqual(len(v['shape']['weights']), NW)
        self.assertEqual(set(v['c0']), {'fit_mm'})
        self.assertEqual(len(v['photo1']['ov_photo']), len(v['photo1']['ov_fit']))
        self.assertGreater(len(v['photo1']['ov_photo']), 0)
        self.assertLessEqual(len(v['photo1']['ov_photo']), FB.OV_MAX)
        self.assertEqual(v['photo1']['image'], 'ref1')
        self.assertEqual(v['photo1']['expression'], 'rest')
        self.assertAlmostEqual(v['photo2']['yaw_deg'], 25.0, delta=2.0)
        self.assertEqual(rules.value_problems(dict(registry.DEFAULTS, **FB.SPEC), v), [])
        sp = registry.spec('measure.face_fit')               # the registry's row is the body's SPEC
        for k in ('kind', 'images', 'args', 'layout', 'keys', 'optional_rows', 'types'):
            self.assertEqual(sp[k], FB.SPEC[k], k)

    def test_auto_read(self):
        """30 Nov: the tool's own read of a photo (the served expression tests on the reader's points and scores)."""
        from unittest import mock
        FB = self.FB
        pts = np.zeros((478, 2))
        pts[13], pts[14] = [100.0, 200.0], [100.0, 200.5]           # lips closed (gap 0.5 px of 60)
        rest = {'pts': pts, 'bs_names': ['mouthSmileLeft', 'mouthSmileRight', 'eyeBlinkLeft', 'eyeBlinkRight'],
                'bs': [0.02, 0.03, 0.05, 0.05]}
        smile = dict(rest, bs=[0.6, 0.55, 0.1, 0.1])
        open_ = dict(rest, pts=pts.copy())
        open_['pts'][14] = [100.0, 210.0]                           # 10 px of 60: parted lips
        lids = dict(rest, bs=[0.0, 0.0, 0.7, 0.8])
        with mock.patch.object(FB.SH, 'measures_mm', return_value={'eye_spacing': 60.0}):
            a = {k: FB.auto_read(d) for k, d in (('rest', rest), ('smile', smile), ('open', open_), ('lids', lids))}
        self.assertEqual((a['rest']['rest'], a['rest']['mouth_out'], a['rest']['signs']), (True, False, []))
        self.assertEqual((a['smile']['rest'], a['smile']['mouth_out'], a['smile']['signs']), (False, True, ['a smile']))
        self.assertEqual((a['open']['rest'], a['open']['mouth_out'], a['open']['signs']), (False, True, ['parted lips']))
        self.assertEqual((a['lids']['rest'], a['lids']['mouth_out']), (False, False))     # lids: expression fitted, mouth kept

    def test_plan_read_decides(self):
        """The read decides rest and the mouth; a claim that disagrees is overruled; other regions are kept as asked."""
        FB = self.FB
        reads = {'ref1': {'rest': False, 'mouth_out': True, 'signs': ['a smile']},
                 'ref2': {'rest': True, 'mouth_out': False, 'signs': []},
                 'ref3': {'rest': True, 'mouth_out': False, 'signs': []}}
        ids = ['ref1', 'ref2', 'ref3']
        p = FB.plan(ids, reads, {'ref1', 'ref2'}, {'ref1': [], 'ref2': ['mouth', 'brows'], 'ref3': []})
        self.assertEqual(p['ref1'], (False, ('mouth',), 'overruled'))   # claimed rest, shows a smile
        self.assertEqual(p['ref2'], (True, ('brows',), 'overruled'))    # claimed mouth out, reads at rest; brows kept
        self.assertEqual(p['ref3'], (True, (), 'none'))                 # no claim
        p = FB.plan(ids, reads, {'ref2'}, {'ref1': ['mouth'], 'ref2': [], 'ref3': []})
        self.assertEqual([p[i][2] for i in ids], ['agrees', 'agrees', 'none'])
        p = FB.plan(ids, reads, set(), {i: [] for i in ids})             # no rest / exclude: the read alone
        self.assertEqual([p[i][:2] for i in ids], [(False, ('mouth',)), (True, ()), (True, ())])

    def test_parse_refusals(self):
        FB = self.FB

        class Img:
            def __init__(self, i):
                self.id = i

        class Ctx:
            def refuse(self, text):
                raise ValueError(text)
        ctx = Ctx()
        ids, rest, ex = FB._parse(ctx, [Img('ref1'), Img('ref2')], ['ref1'], ['ref2:mouth'])
        self.assertEqual((ids, rest, ex), (['ref1', 'ref2'], {'ref1'}, {'ref1': [], 'ref2': ['mouth']}))
        for imgs, rest, exc in (([Img('ref1')] * 2, None, None), ([Img(f'r{i}') for i in range(4)], None, None),
                                ([Img('ref1')], ['ref2'], None), ([Img('ref1')], None, ['ref1:hair']),
                                ([Img('ref1')], None, ['ref3:mouth'])):
            with self.assertRaises(ValueError):
                FB._parse(ctx, imgs, rest, exc)

    def test_unpinned_files_refused(self):
        FB = self.FB
        FB._CACHE.clear()
        old = dict(FB.FILES)
        try:
            for pins in ((None, None), ('0' * 16, '0' * 16), ('ab', 'cd')):
                FB.FILES.update(model=(old['model'][0], pins[0]), calib=(old['calib'][0], pins[1]))
                with self.assertRaises(self.rules.Defect):
                    FB.assets()
        finally:
            FB.FILES.update(old)
            FB._CACHE.clear()


if __name__ == '__main__':
    unittest.main()
