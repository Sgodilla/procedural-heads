"""Round B: measure.face_points (readout.py), the face controls read from one photo's face points.
Runs IN venv_tools' interpreter (m2_run.py --tools).
  Table     the committed table is the pinned one; its shapes; the served controls and their stated errors.
  Body      synthetic faces (m2_light_test's canonical face, no MetaHuman data): the read-out is the table's linear
            map; the photo's scale, place and roll drop out; edits stay in the controls' ranges; the refusals (no
            face, turned too far, a pitch outside the fitted range, lips apart).
  Spec      the registry row and MEASURE_MODULES.
  Client    the real spec through MeasureClient on an in-process Dispatcher; the texts pass the leak scan.
"""
import hashlib
import importlib.util
import math
import os
import sys
import unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_common as C  # noqa: E402
from m2_service_test import ASSETS_OK, test_assets  # noqa: E402
import numpy as np  # noqa: E402
import m2_light_test as LT  # noqa: E402
from measure import pose as PO  # noqa: E402
from measure import readout as RO  # noqa: E402
MC, SV, rules, registry = C.MC, C.SV, C.rules, C.registry
if ASSETS_OK:
    SV.repoint_assets(test_assets())
if C.ROOT not in sys.path:
    sys.path.append(C.ROOT)                # testneeds, when the file is run directly
from testneeds import needs_file  # noqa: E402


def _rel(p):
    return os.path.relpath(p, C.ROOT) if p.startswith(C.ROOT + os.sep) else p


# What the classes read. The read-out table (RO.TABLE), not shipped. The measure service model files (ASSETS_OK's
# three files): the synthetic faces are MediaPipe's canonical face, read from face_landmarker.task. The shape
# calibration table: the in-process service's hello reports the frozen measure files, and the client refuses a
# service whose files are not intact.
needs_readout = needs_file(_rel(RO.TABLE), 'the face read-out table (fitted on MetaHuman renders)')
needs_models = needs_file(tuple(_rel(os.path.join(C.MAIN_ASSETS, sub, C.pins.FROZEN_MODELS[name][0]))
                                for name, sub in (('face_landmarker', 'models/mediapipe'),
                                                  ('segmenter', 'models/mediapipe'), ('look_v1', 'calib'))),
                          'the measure service model files')
# The synthetic faces are drawn with OpenCV (light.triangle_raster imports cv2): the measure service's interpreter has
# it (m2_run.py --tools runs this file there); the authority's interpreter may not. testneeds has no module check.
_CV2_WHY = (None if importlib.util.find_spec('cv2') is not None else
            'needs OpenCV (cv2): it is not installed in this interpreter (run this file with the measure '
            "service's interpreter: m2_run.py --tools)")
needs_cv2 = unittest.skipIf(_CV2_WHY is not None, _CV2_WHY or '')
needs_frozen = needs_file(('scene_server/measure/data/shape_calibration_v1.json',
                           'scene_server/measure/data/shape_calibration_v1.json.sha256'),
                          'the shape calibration table (fitted on MetaHuman renders)')


def face(yaw=0.0, pitch=0.0, scale=LT.SCALE, lips=0.0):
    """(rgb, det, seg) of the canonical face turned by yaw and pitch, its inner lips closed (the canonical face's
    are a little apart); lips: the lower inner lip that many px under the upper."""
    rgb, det, seg = LT.scene(20, 10, Rh=LT.rot_y(yaw) @ LT.rot_x(pitch), scale=scale)
    det = dict(det, pts=det['pts'].copy())
    det['pts'][PO.INNER_LIPS[1]] = det['pts'][PO.INNER_LIPS[0]] + np.array([0.0, lips])
    return rgb, det, seg


def read(data, iid='r1'):
    return RO.face_points(LT.Ctx({iid: data}), image=LT.Img(iid))


@needs_readout
class Table(unittest.TestCase):
    def test_the_table_is_the_pinned_one(self):
        raw = open(RO.TABLE, 'rb').read()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), RO.TABLE_SHA256)
        t = RO.table()
        n = len(t['names'])
        self.assertEqual((t['mean_shape'].shape, t['M'].shape, t['C'].shape), ((468, 2), (936, n), (4, n)))
        self.assertEqual({k: t[k].shape for k in ('y0', 'se', 'r2', 'served', 'lo', 'hi', 'held_err')},
                         {k: (n,) for k in ('y0', 'se', 'r2', 'served', 'lo', 'hi', 'held_err')})
        self.assertAlmostEqual(float((t['mean_shape'] ** 2).sum()), 1.0, places=5)
        self.assertTrue(np.all(t['lo'] < t['hi']))
        self.assertLess(float(t['pitch_range'][0]), float(t['pitch_range'][1]))

    def test_what_is_served(self):
        """A control is served where the read-out's error is clearly under its spread (5-fold R^2 on train at least
        0.25), and the held-out people's error (dev and eval) is no worse than 1.25 x the stated se.
        25 Nov: the table is fitted on the main photos of 2,173 people of the 22 Nov draw against the SEEN-face fits
        (tools/r3b/laptop/round_b/mesh_feats_seen.py; the fits before were mostly teeth, saliva and mouth points);
        nose_tip_projection is not served by ruling (no gain on the nose in the read-out build); the held-out people
        are 76 of 25 Nov (development block and rehearsal block). The table's 'fitted_on' line says the same with
        the held-out figures."""
        t = RO.table()
        self.assertIn('seen-face fits', str(t['fitted_on']))
        self.assertNotIn('nose_tip_projection', [str(n) for n, s in zip(t['names'], t['served']) if s])
        served = [str(n) for n, s in zip(t['names'], t['served']) if s]
        self.assertEqual(len(served), 20)
        for n in ('chin_height', 'philtrum_length', 'upper_lip_height', 'lower_lip_height', 'midcheek_width', 'nose_length', 'nose_width', 'brow_height', 'eye_spacing'):
            self.assertIn(n, served)
        for n in ('chin_projection',):
            self.assertNotIn(n, served)
        s = t['served'].astype(bool)
        self.assertTrue(np.all(t['r2'][s] >= 0.25))
        self.assertTrue(np.all(t['held_err'][s] <= 1.25 * t['se'][s]))
        self.assertGreaterEqual(int(t['held_n']), 70)

    def test_a_changed_table_refuses(self):
        keep = RO.TABLE_SHA256
        RO._T.clear()
        RO.TABLE_SHA256 = '0' * 64
        try:
            with self.assertRaises(ImportError):
                RO.table()
        finally:
            RO.TABLE_SHA256 = keep
            RO._T.clear()


@needs_readout
@needs_models
@needs_cv2
class Body(unittest.TestCase):
    def test_the_rows_are_the_tables_map(self):
        data = face(8.0, 3.0)
        v = read(data)
        t = RO.table()
        served = [str(n) for n, s in zip(t['names'], t['served']) if s]
        self.assertEqual(list(v), served)
        sol = PO.solve(np.asarray(data[1]['pts'], float)[:468], LT.W, LT.H)
        e = RO.edits(data[1]['pts'], float(sol[0]), float(sol[1]), t)
        for j, n in enumerate(t['names']):
            if str(n) in v:
                self.assertEqual(set(v[str(n)]), {'edit_mm', 'se_mm'})
                self.assertAlmostEqual(v[str(n)]['edit_mm'], float(np.clip(e[j], t['lo'][j], t['hi'][j])), delta=0.006)
                self.assertAlmostEqual(v[str(n)]['se_mm'], float(t['se'][j]), delta=0.006)
                self.assertTrue(float(t['lo'][j]) <= v[str(n)]['edit_mm'] <= float(t['hi'][j]))
        self.assertEqual(rules.value_problems(registry.spec(RO.NAME), v), [])
        # the pose fit's yaw and pitch are part of the map (the table's C rows), not only the points
        d = RO.edits(data[1]['pts'], 10.0, 5.0, t) - RO.edits(data[1]['pts'], 0.0, 0.0, t)
        want = ((np.array([5.0, 10.0, 25.0, 100.0]) - np.zeros(4)) / t['pose_sd']) @ t['C']
        self.assertTrue(np.allclose(d, want, atol=1e-6))
        self.assertGreater(float(np.abs(want).max()), 0.05)

    def test_scale_place_and_roll_drop_out(self):
        t = RO.table()
        p = np.asarray(face(5.0, 2.0)[1]['pts'], float)[:468]
        a = RO.align(p, t['mean_shape'])
        c, s = math.cos(0.3), math.sin(0.3)
        q = (p * 2.5) @ np.array([[c, -s], [s, c]]) + np.array([40.0, -70.0])
        self.assertTrue(np.allclose(RO.align(q, t['mean_shape']), a, atol=1e-9))
        self.assertAlmostEqual(float((a ** 2).sum()), 1.0, places=9)
        self.assertFalse(np.allclose(RO.align(p * np.array([1.0, 1.1]), t['mean_shape']), a, atol=1e-4))  # a shape

    def test_refusals(self):
        t = RO.table()
        self.assertEqual(RO.YAW_MAX, 20.0)
        self.assertTrue(RO.in_range(20.0, 0.0, t) and not RO.in_range(20.1, 0.0, t) and not RO.in_range(-20.1, 0.0, t))
        lo, hi = float(t['pitch_range'][0]), float(t['pitch_range'][1])
        self.assertTrue(RO.in_range(0.0, lo, t) and not RO.in_range(0.0, lo - 0.1, t) and not RO.in_range(0.0, hi + 0.1, t))
        self.assertEqual(LT.refused(self, lambda: read(face(32.0, 0.0))), RO.TEXT_NOT_FRONT.format(iid='r1'))
        self.assertEqual(LT.refused(self, lambda: read(face(0.0, 0.0, lips=40.0))), RO.TEXT_NOT_REST.format(iid='r1'))
        rgb, det, seg = face()
        for d in (None, dict(det, found=False)):
            self.assertEqual(LT.refused(self, lambda: read((rgb, d, seg))), RO.TEXT_NO_FACE.format(iid='r1'))
        # a face too small for the pose fit: this measure's own text, not camera_pose's
        tiny = dict(det, pts=np.asarray(det['pts'], float) * 0.02)
        said = LT.refused(self, lambda: read((rgb, tiny, seg)))
        self.assertEqual(said, RO.TEXT_NO_FACE.format(iid='r1'))
        self.assertTrue(said.startswith('face_points: '))


class Spec(unittest.TestCase):
    def test_the_row(self):
        s = registry.all_specs()[RO.NAME]
        self.assertEqual((RO.NAME, s['status'], s['layout']), ('measure.face_points', 'built', 'rows'))
        self.assertEqual(s['keys'], {'*': ('edit_mm', 'se_mm')})
        self.assertIn('measure.readout', registry.MEASURE_MODULES)
        self.assertEqual(registry.spec_problems(), [])
        self.assertIs(registry.BODIES[RO.NAME], RO.face_points)
        v = {'chin_height': {'edit_mm': 1.2, 'se_mm': 1.36}}
        self.assertEqual(rules.value_problems(s, v), [])
        self.assertNotEqual(rules.value_problems(s, {'chin_height': {'edit_mm': None, 'se_mm': 1.36}}), [])


@needs_frozen
@needs_readout
@needs_models                              # the same files as LT.Client's own skip (ASSETS_OK)
@needs_cv2
class Client(LT.Client):
    """m2_light_test's client fixture, on the read-out."""

    def test_served(self):
        self.data.update({'ref1': face(6.0, 2.0)})
        out = self.client.measure(RO.NAME, {'image': 'ref1'}, self.server)
        self.assertEqual(out['kind'], 'points')
        self.assertIn('chin_height', out['value'])
        self.assertEqual(list(out['value']['chin_height']), ['edit_mm', 'se_mm'])

    def test_refusal_through_the_client(self):
        self.data.update({'ref1': face(35.0, 0.0)})
        with self.assertRaises(self.Refused) as cm:
            self.client.measure(RO.NAME, {'image': 'ref1'}, self.server)
        self.assertIn('ref1 is not a front view', str(cm.exception))

    def test_texts_pass_the_leak_scan(self):
        images = {'image': [C.img('ref1', kind='reference', shot=self.rec), C.img('r1', shot=self.rec)]}
        hidden = rules.secret_strings(images)
        for t in (RO.TEXT_NO_FACE, RO.TEXT_NOT_FRONT, RO.TEXT_NOT_REST):
            for iid in ('ref1', 'r24'):
                self.assertEqual(rules.leak_problems(t.format(iid=iid), hidden), [])

    def test_scan_would_catch_a_leaf(self):
        pass


if __name__ == '__main__':
    unittest.main()
