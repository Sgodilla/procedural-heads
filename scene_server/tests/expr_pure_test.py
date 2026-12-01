"""Expressions, the authority side without Blender and without the library.

    cd procedural-heads && nice -n 19 <the lfm3-probe venv>/bin/python -I -B scene_server/tests/expr_pure_test.py

  Table   64 rows with unique names; every dial's knot mix is exact at a knot, linear between two, empty at 0
  Pose    pose_of: canonical keys, None for a neutral state, ranges refused; pose_key is stable; the document's
          cg.expr.* slots map to the dials (the jaw in mm over the basis's jaw_mm; an absent row is 0)
  Mix     on a synthetic basis (random int16, 3 base heads): a face that IS one base head moves exactly as that head;
          the movement is linear in the group weights; a strength between two knots is the knots' linear mix; the
          dials add; a gaze turns by the calibrated degrees, + yaw to 'left', and stops at control 1
The synthetic basis is written to a temporary folder and removed.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
if SS not in sys.path:
    sys.path.insert(0, SS)
from exprlib import basis as XB  # noqa: E402
from exprlib import table as T  # noqa: E402

J = 3


def make_basis(folder, seed=0):
    rng = np.random.default_rng(seed)
    rows = [n for n, _ in T.rows()]
    D = rng.integers(-500, 500, size=(len(rows), J, XB.NV, 3), dtype=np.int16)
    np.save(os.path.join(folder, 'deltas.npy'), D)
    PW = rng.random((XB.NV, 22)).astype(np.float32)
    PW /= PW.sum(1, keepdims=True)
    np.savez(os.path.join(folder, 'pw.npz'), W=PW)
    meta = {'version': XB.VERSION, 'table': T.VERSION, 'rows': rows, 'presets': [f'p{i}' for i in range(J)],
            'step_cm': XB.STEP_CM, 'gaze_deg': {'left': 40.0, 'right': 38.0, 'up': 30.0, 'down': 40.0},
            'jaw_mm': 32.0,
            'masks': {'smile@0.5': {'wm3.head_wm3_smile_L_msk': 0.2}, 'smile@0.75': {'wm3.head_wm3_smile_L_msk': 0.6},
                      'smile@1.0': {'wm3.head_wm3_smile_L_msk': 1.0, 'wm3.head_wm13_lips_UL_msk': 0.002},
                      'jaw@1.0': {'wm1.head_wm1_jawOpen_msk': 1.0}, 'blink@1.0': {'wm1.head_wm1_blink_L_msk': 0.9},
                      'laugh@1.0': {'wm1.head_wm1_blink_L_msk': 0.5}}}
    with open(os.path.join(folder, 'meta.json'), 'w') as f:
        json.dump(meta, f)
    return D, PW


class Table(unittest.TestCase):
    def test_rows(self):
        rows = T.rows()
        self.assertEqual(len(rows), len(T.NAMES) * len(T.KNOTS) + 2 * len(T.KNOTS) + 4 * len(T.GAZE_KNOTS))
        self.assertEqual(len({n for n, _ in rows}), len(rows))
        for _n, c in rows:
            self.assertTrue(c and all(k.startswith(T.PREFIX) and 0.0 < v <= 1.0 for k, v in c.items()))

    def test_knot_mix(self):
        self.assertEqual(T.knot_mix(0.0, T.KNOTS), [])
        for i, k in enumerate(T.KNOTS):
            self.assertEqual(T.knot_mix(k, T.KNOTS), [(i, 1.0)])
        m = dict(T.knot_mix(0.6, T.KNOTS))
        self.assertAlmostEqual(m[2], 0.4)
        self.assertAlmostEqual(m[1], 0.6)
        self.assertEqual(T.knot_mix(0.1, T.KNOTS), [(0, 0.4)])
        for bad in (-0.1, 1.2):
            with self.assertRaises(ValueError):
                T.knot_mix(bad, T.KNOTS)


class Pose(unittest.TestCase):
    def test_pose_of(self):
        self.assertIsNone(XB.pose_of(None))
        self.assertIsNone(XB.pose_of({}))
        self.assertIsNone(XB.pose_of({'name': 'neutral', 'strength': 1.0}))
        self.assertIsNone(XB.pose_of({'name': 'smile', 'strength': 0.0}))
        p = XB.pose_of({'name': 'smile', 'strength': 0.5})
        self.assertEqual(sorted(p), ['blink', 'gaze_pitch_deg', 'gaze_yaw_deg', 'jaw', 'name', 'strength'])
        self.assertEqual(XB.pose_key(p), XB.pose_key(XB.pose_of({'strength': 0.50000001, 'name': 'smile', 'jaw': 0})))
        self.assertNotEqual(XB.pose_key(p), XB.pose_key(XB.pose_of({'name': 'smile', 'strength': 0.6})))
        self.assertEqual(XB.pose_of({'blink': 1.0})['name'], 'neutral')
        for bad in ({'name': 'grin'}, {'name': 'smile', 'strength': 1.5}, {'jaw': -0.1}, {'blink': 2}):
            with self.assertRaises(XB.ExprError):
                XB.pose_of(bad)

    def test_slots(self):
        meta = {'jaw_mm': 32.0}
        self.assertEqual(XB.state_of_slots({}, meta), {})
        slots = {('expr.set_preset', ()): {'name': 'sad', 'intensity': 0.7}, ('expr.blink', ()): {'amount': 0.3},
                 ('expr.open_jaw', ()): {'mm': 16.0}, ('expr.set_gaze', ()): {'yaw_deg': -10.0, 'pitch_deg': 5.0},
                 ('skin.set_tone', ()): {'tone': 'T1_light'}}
        st = XB.state_of_slots(slots, meta)
        self.assertEqual(st, {'name': 'sad', 'strength': 0.7, 'blink': 0.3, 'jaw': 0.5, 'gaze_yaw_deg': -10.0,
                              'gaze_pitch_deg': 5.0})
        st = XB.state_of_slots({('expr.set_preset', ()): {'name': 'smile_mild', 'intensity': 0.5}}, meta)
        self.assertEqual((st['name'], round(st['strength'], 6)), ('smile', 0.25))
        self.assertEqual(XB.state_of_slots({('expr.set_preset', ()): {'name': 'open_smile'}}, meta),
                         {'name': 'smile_teeth', 'strength': 1.0})
        for bad in ({'name': 'talk'}, {'name': 'smile', 'intensity': 1.2}, {'name': 'grin'}):
            with self.assertRaises(XB.ExprError):
                XB.state_of_slots({('expr.set_preset', ()): bad}, meta)
        self.assertEqual(XB.state_of_slots({('expr.open_jaw', ()): {'mm': 99.0}}, meta)['jaw'], 1.0)
        self.assertIsNone(XB.pose_of(XB.state_of_slots({('expr.set_preset', ()): {'name': 'neutral'}}, meta)))


class Mix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='expr_pure_')
        cls.D, cls.PW = make_basis(cls.tmp)
        cls.B = XB.Basis(cls.tmp, os.path.join(cls.tmp, 'pw.npz'), preset_names=[f'p{i}' for i in range(J)])
        cls.rows = {n: i for i, (n, _) in enumerate(T.rows())}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def onehot(self, j):
        W = np.zeros((15, J))
        W[:, j] = 1.0
        return W

    def test_one_base_head(self):
        for j in range(J):
            mv = self.B.move(self.onehot(j), XB.pose_of({'name': 'smile', 'strength': 1.0}))
            want = self.D[self.rows['smile@1.0'], j].astype(np.float64) * XB.STEP_CM
            self.assertLess(np.abs(mv - want).max(), 1e-6)

    def test_linear_in_weights(self):
        rng = np.random.default_rng(1)
        Wa, Wb = rng.dirichlet(np.ones(J), 15), rng.dirichlet(np.ones(J), 15)
        p = XB.pose_of({'name': 'angry', 'strength': 0.75, 'jaw': 0.25})
        a, b, m = self.B.move(Wa, p), self.B.move(Wb, p), self.B.move(0.3 * Wa + 0.7 * Wb, p)
        self.assertLess(np.abs(m - (0.3 * a + 0.7 * b)).max(), 1e-6)

    def test_between_knots_and_dials_add(self):
        W = self.onehot(1)
        lo, hi = (self.D[self.rows[f'sad@{k}'], 1].astype(np.float64) * XB.STEP_CM for k in (0.5, 0.75))
        mv = self.B.move(W, XB.pose_of({'name': 'sad', 'strength': 0.6}))
        self.assertLess(np.abs(mv - (0.6 * lo + 0.4 * hi)).max(), 1e-6)
        first = self.D[self.rows['sad@0.25'], 1].astype(np.float64) * XB.STEP_CM
        self.assertLess(np.abs(self.B.move(W, XB.pose_of({'name': 'sad', 'strength': 0.1})) - 0.4 * first).max(), 1e-6)
        both = self.B.move(W, XB.pose_of({'name': 'sad', 'strength': 0.6, 'blink': 0.5}))
        blink = self.B.move(W, XB.pose_of({'blink': 0.5}))
        self.assertLess(np.abs(both - (mv + blink)).max(), 1e-6)

    def test_dials_stop_at_the_rig_end(self):
        W = self.onehot(2)

        def row(n):
            return self.D[self.rows[n], 2].astype(np.float64) * XB.STEP_CM
        got = self.B.move(W, XB.pose_of({'name': 'laugh', 'strength': 1.0, 'jaw': 1.0, 'blink': 1.0}))
        want = row('laugh@1.0') + row('jaw@0.5') + row('blink@0.75')     # laugh: jawOpen 0.5, eyeBlink 0.25 of its own
        self.assertLess(np.abs(got - want).max(), 1e-6)

    def test_gaze(self):
        W = self.onehot(0)

        def row(n):
            return self.D[self.rows[n], 0].astype(np.float64) * XB.STEP_CM
        self.assertLess(np.abs(self.B.move(W, XB.pose_of({'gaze_yaw_deg': 20.0})) - row('gaze_left@0.5')).max(), 1e-6)
        self.assertLess(np.abs(self.B.move(W, XB.pose_of({'gaze_yaw_deg': -38.0})) - row('gaze_right@1.0')).max(), 1e-6)
        self.assertLess(np.abs(self.B.move(W, XB.pose_of({'gaze_yaw_deg': -60.0})) - row('gaze_right@1.0')).max(), 1e-6)
        self.assertLess(np.abs(self.B.move(W, XB.pose_of({'gaze_pitch_deg': -40.0})) - row('gaze_down@1.0')).max(), 1e-6)

    def test_posed(self):
        rest = np.zeros((XB.NV, 3), np.float32)
        self.assertEqual(self.B.posed(self.onehot(0), rest, None).tobytes(), rest.tobytes())
        out = self.B.posed(self.onehot(0), rest, XB.pose_of({'jaw': 1.0}))
        self.assertEqual((out.dtype.str, out.shape), ('<f4', (XB.NV, 3)))

    def test_skin_weights_mix_as_the_movement_does(self):
        self.assertEqual(self.B.masks(None), {})
        self.assertEqual(self.B.masks(XB.pose_of({'name': 'smile', 'strength': 0.25})), {})         # a row with none
        self.assertEqual(self.B.masks(XB.pose_of({'name': 'smile', 'strength': 0.3})), {'wm3.head_wm3_smile_L_msk': 0.04})
        self.assertEqual(self.B.masks(XB.pose_of({'name': 'smile', 'strength': 0.625})), {'wm3.head_wm3_smile_L_msk': 0.4})
        self.assertEqual(self.B.masks(XB.pose_of({'name': 'smile', 'strength': 1.0})), {'wm3.head_wm3_smile_L_msk': 1.0})
        self.assertEqual(self.B.masks(XB.pose_of({'jaw': 1.0, 'blink': 1.0})),
                         {'wm1.head_wm1_blink_L_msk': 0.9, 'wm1.head_wm1_jawOpen_msk': 1.0})
        both = self.B.masks(XB.pose_of({'name': 'laugh', 'strength': 1.0, 'blink': 1.0}))             # never over 1
        self.assertLessEqual(both['wm1.head_wm1_blink_L_msk'], 1.0)

    def test_wrong_presets_refused(self):
        with self.assertRaises(XB.ExprError):
            XB.Basis(self.tmp, os.path.join(self.tmp, 'pw.npz'), preset_names=['p0', 'p2', 'p1'])


class SkinMaps(unittest.TestCase):
    """prim/skin_anim.py without Blender: the mask table, the weights' check, the weights picture."""
    @classmethod
    def setUpClass(cls):
        from prim import skin_anim as SA
        cls.SA = SA

    def test_every_mask_has_one_channel(self):
        SA = self.SA
        self.assertEqual(len(SA.MASKS), 37)
        self.assertEqual(len(set(SA.MASKS.values())), 37)
        self.assertEqual(len(SA.FILES), 10)
        per = {f: sorted(c for g, c in SA.MASKS.values() if g == f) for f in SA.FILES}
        self.assertEqual({f: len(c) for f, c in per.items() if len(c) != 4},
                         {'head_wm1_msk_04.tga': 3, 'head_wm2_msk_03.tga': 2, })
        self.assertTrue(all(c == list(range(len(c))) for c in per.values()))
        for m, (f, c) in SA.MASKS.items():                       # left before right, in the same file or the next
            if m.endswith('L_msk'):
                g, d = SA.MASKS[m[:-len('L_msk')] + 'R_msk']
                self.assertEqual((SA.FILES.index(g) * 4 + d) - (SA.FILES.index(f) * 4 + c), 1, m)
        self.assertEqual(len(SA.WEIGHTS), 41)                     # the lips' four masks serve two sets
        self.assertEqual(SA.WEIGHTS['wm3.head_wm13_lips_UL_msk'], (2, 'head_wm13_lips_UL_msk'))

    def test_weights_are_checked(self):
        SA = self.SA
        self.assertEqual(SA.check_weights({'wm1.head_wm1_jawOpen_msk': 0.5, 'wm2.head_wm2_browsDown_L_msk': 0.001}),
                         {'wm1.head_wm1_jawOpen_msk': 0.5})
        for bad in ({'wm2.head_wm1_jawOpen_msk': 0.5}, {'wm1.head_wm1_jawOpen_msk': 1.5},
                    {'wm1.head_wm1_jawOpen_msk': True}, {'x': 0.1}, [('wm1.head_wm1_jawOpen_msk', 0.5)]):
            with self.assertRaises(SA.WrinkleError):
                SA.check_weights(bad)

    def test_the_weights_picture(self):
        SA = self.SA
        arrays = {f: np.zeros((4, 4, 4), np.float32) for f in SA.FILES}
        f, c = SA.MASKS['head_wm1_jawOpen_msk']
        arrays[f][0, 0, c] = 1.0
        f, c = SA.MASKS['head_wm13_lips_UL_msk']
        arrays[f][1, 1, c] = 0.5
        f, c = SA.MASKS['head_wm1_blink_L_msk']
        arrays[f][0, 0, c] = 1.0
        pic, sets = SA.weight_picture(arrays, {'wm1.head_wm1_jawOpen_msk': 0.5, 'wm3.head_wm13_lips_UL_msk': 0.8})
        self.assertEqual(sets, ['wm1', 'wm3'])
        self.assertEqual([round(float(x), 4) for x in pic[0, 0]], [0.5, 0.0, 0.0, 1.0])
        self.assertEqual([round(float(x), 4) for x in pic[1, 1]], [0.0, 0.0, 0.4, 1.0])
        pic, sets = SA.weight_picture(arrays, {'wm1.head_wm1_jawOpen_msk': 0.9, 'wm1.head_wm1_blink_L_msk': 0.9})
        self.assertEqual((sets, float(pic[0, 0, 0])), (['wm1'], 1.0))               # two masks on one texel: at most 1
        self.assertEqual(SA.weight_picture(arrays, {'wm2.head_wm2_browsDown_L_msk': 0.9})[1], [])


class MouthLook(unittest.TestCase):
    """prim/mouth_look.py without Blender: a caller's values."""
    def test_values(self):
        from prim import mouth_look as ML
        self.assertEqual(ML._params(None), ML.PARAMS)
        p = ML._params({'soft_value': 1, 'soft_radius_mm': [3, 1, 1]})
        self.assertEqual((p['soft_value'], p['soft_radius_mm']), (1.0, (3.0, 1.0, 1.0)))
        self.assertEqual({k: v for k, v in p.items() if k not in ('soft_value', 'soft_radius_mm')},
                         {k: v for k, v in ML.PARAMS.items() if k not in ('soft_value', 'soft_radius_mm')})
        with self.assertRaises(ValueError):
            ML._params({'tongue': 1.0})
        self.assertLess(ML.PARAMS['mask_lo'], ML.PARAMS['mask_hi'])
        self.assertEqual(ML.PARAMS['gap_dark'], 0.0)              # creases: off


if __name__ == '__main__':
    unittest.main(verbosity=1)
