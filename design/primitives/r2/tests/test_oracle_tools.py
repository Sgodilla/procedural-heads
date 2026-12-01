"""r2/tests/test_oracle_tools.py (package R2h-a): the real-server scripts' fits and refusals (the noise calibration
and the conventions preflight), the pinned tables, and the dev driver's stand-ins (find, the stand-in measures, the
refusals, the records' stamps) without Blender. Pure.

    R2_TEST_TMP=/var/tmp/<ext4 folder> nice -n 19 ~/venvs/chargen-model/bin/python -I -B \\
        design/primitives/r2/tests/test_oracle_tools.py [--shuffle SEED] [--split] [-k PATTERN]
"""
import glob
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys

_spec = importlib.util.spec_from_file_location('r2_testlib', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                          'r2_testlib.py'))
T = importlib.util.module_from_spec(_spec)
sys.modules['r2_testlib'] = T
_spec.loader.exec_module(T)
T.require_lfm3()           # r2 loads only with the LFM3 tokenizer and chat template

NC, CV, CB, DV, TB, O, P = T.load_r2('r2.oracle_noise_calib', 'r2.oracle_conventions', 'r2.oracle_calib',
                                     'r2.oracle_dev', 'r2.oracle_tables', 'r2.oracle_r2', 'r2.oracle_ports')
sys.path.insert(0, T.HERE)
import oracle_fakes as F  # noqa: E402
TB.standins_for_missing()        # the measured tables may be absent (public repo): their stand-ins serve here

NOISE = sorted(n for n in TB.CONSTANTS if n.startswith('noise: '))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(T.HERE))))     # the tree (read only)
if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import has_git_object  # noqa: E402


class TestNoiseCalib(T.Base):
    """SHOULD 12 (re-ruled 11:38): the noise is the residual sd of a measure against known set values."""

    def test_offset_model(self):
        per = {'A': ([-10.0, 0.0, 10.0], [-8.0, 3.0, 11.0]),          # y - x = 2, 3, 1: mean 2, residuals 0, 1, -1
               'B': ([-10.0, 0.0, 10.0], [-10.0, float('nan'), 10.0])}  # NaN dropped: residuals 0, 0
        st = CB.pooled_sd(per, 'offset')
        self.assertAlmostEqual(st['per_face']['A'], 1.0)
        self.assertAlmostEqual(st['per_face']['B'], 0.0)
        self.assertEqual(st['dof'], 2 + 1)
        self.assertAlmostEqual(st['pooled_sd'], math.sqrt(2.0 / 3))
        self.assertFalse(st['degenerate'])

    def test_circular_offset_model(self):
        """A rotation of 330 is a turn of -30, and a key azimuth near the seam is not 358 deg off."""
        self.assertEqual(NC.known('noise: measure.light.key_az_deg', 330.0), -30.0)
        self.assertEqual(NC.known('noise: measure.camera_pose.yaw_deg', 10.0), 10.0)
        per = {'A': ([0.0, 30.0, -30.0], [179.0, -150.0, 148.0])}      # y - x folded: 179, 180, 178
        st = CB.pooled_sd(per, 'offset_circular')
        self.assertAlmostEqual(st['pooled_sd'], 1.0, places=6)
        self.assertGreater(CB.pooled_sd(per, 'offset')['pooled_sd'], 100.0)

    def test_linear_circular_model(self):
        """fix1b: the rotation sweep fits a measured slope on the circle: y = 178 + 0.98 x + wobble across the seam has
        a residual sd of the wobble, not of a turn."""
        xs = [-30.0, -15.0, 0.0, 15.0, 30.0]
        w = [0.5, -0.5, 0.0, -0.5, 0.5]
        per = {'A': (xs, [CB.fold(178.0 + 0.98 * x + e) for x, e in zip(xs, w)])}
        st = CB.pooled_sd(per, 'linear_circular')
        b = sum(x * e for x, e in zip(xs, w)) / sum(x * x for x in xs)
        mw = sum(w) / len(w)
        want = math.sqrt(sum((e - mw - b * x) ** 2 for x, e in zip(xs, w)) / 3)
        self.assertAlmostEqual(st['pooled_sd'], want, places=9)
        self.assertGreater(CB.pooled_sd(per, 'linear')['pooled_sd'], 100.0)
        self.assertEqual(NC.SWEEPS['noise: measure.light.key_az_deg'][7], 'linear_circular')
        self.assertEqual(NC.SWEEPS['noise: measure.camera_pose.yaw_deg'][7], 'linear')

    def test_linear_model(self):
        per = {'A': ([-0.05, 0.0, 0.05], [-4.0, 1.0, 6.0]),              # exact line: residual 0
               'B': ([-0.05, 0.0, 0.05], [-5.0, 1.0, 5.0])}              # slope 100, intercept 1/3: residuals
        st = CB.pooled_sd(per, 'linear')
        rb = [(-5.0 - 1 / 3) + 5.0, 1.0 - 1 / 3, (5.0 - 1 / 3) - 5.0]
        self.assertEqual(st['dof'], 2)
        self.assertAlmostEqual(st['pooled_sd'], math.sqrt(sum(r * r for r in rb) / 2))
        self.assertAlmostEqual(st['per_face']['A'], 0.0)

    def test_constants_are_the_tables_noise_names_and_drop_degenerate(self):
        self.assertEqual(sorted(NC.SWEEPS), NOISE)
        vals = {'A': {n: {'x': list(NC.SWEEPS[n][2]), 'y': [v + 0.1 * (-1) ** i for i, v in
                                                            enumerate(NC.SWEEPS[n][2])]} for n in NC.SWEEPS}}
        vals['A']['noise: measure.camera_pose.yaw_deg']['y'] = list(NC.SWEEPS['noise: measure.camera_pose.yaw_deg'][2])
        st = NC.stats(vals)
        c = NC.constants(st)
        self.assertTrue(st['noise: measure.camera_pose.yaw_deg']['degenerate'])
        self.assertNotIn('noise: measure.camera_pose.yaw_deg', c)
        self.assertEqual(sorted(c), [n for n in NOISE if n != 'noise: measure.camera_pose.yaw_deg'])
        self.assertTrue(all(v > 0 for v in c.values()))
        self.assertIsNone(st['face: nose_length']['pooled_sd'])

    def test_refusals(self):
        self.assertEqual(CB.refused_ids(['L2_0001', 'gen007', 'eval_people_3', 'GEN049', 'gen050']),
                         ['gen007', 'eval_people_3', 'GEN049'])
        for M in (NC, CV):
            with self.subTest(script=M.__name__):
                with self.assertRaises(SystemExit):
                    M.main(['--out', '/data/chargen_data/agent_tmp/r2h_oracle/x', '--faces', 'L2_0001,gen001',
                            '--refs-json', 'x', '--hdri', 'h'])
                with self.assertRaises(SystemExit):
                    M.main(['--out', os.path.join(self.tmp, 'x'), '--faces', 'L2_0001,L2_0002', '--refs-json', 'x',
                            '--hdri', 'h'])

    def test_result_file_and_sha(self):
        path, sha = CB.write_result(self.tmp, 'r.json', {'b': 1, 'a': [1.5]})
        with open(path, 'rb') as f:
            data = f.read()
        self.assertEqual(hashlib.sha256(data).hexdigest(), sha)
        self.assertEqual(json.loads(data), {'a': [1.5], 'b': 1})
        self.assertTrue(T.under(path, self.tmp))
        self.assertEqual(TB.file_sha256(path), sha)


def sweep(xs, slope, c, wobble):
    """ys = c + slope x + wobble x a residual pattern orthogonal to x and to the intercept (the fit stays exact)."""
    xs = list(xs)
    m = sum(xs) / len(xs)
    if len(xs) == 4:
        pat = [1.0, -1.0, -1.0, 1.0]                     # equally spaced: orthogonal to 1 and to x
    else:
        pat = [1.0, -2.0, 1.0] if abs(xs[1] - m) < 1e-12 else [-2.0, 1.0, 1.0]
    return xs, [c + slope * x + wobble * q for x, q in zip(xs, pat)]


DELTAS = CV.face_deltas(O.FACE_FEATURES, O.api_range)


def face_sweep(slope, wobble, target_drift=0.0, se=0.4, d=3.0, target_wobble=0.0):
    xs, cur = sweep((-d, 0.0, d), slope, 30.0, wobble)
    _, tg = sweep(xs, target_drift, 31.0, target_wobble)
    return xs, cur, tg, [se] * len(xs)


def conv_face(slope=1.0, c=3.0, wobble=0.3, rot_slope=1.0, sclera_slope=34.0, lighter_slope=100.0,
              warmer_slope=100.0, face_slope=1.0, features=None, text=None, sclera=None, target_drift=0.0,
              se_mm=0.4, target_wobble=0.0):
    rot_x = [0.0, 30.0, 330.0]
    _, rot_y = sweep([CB.fold(r) for r in rot_x], rot_slope, 40.0, wobble)
    feats = O.FACE_FEATURES if features is None else features
    return {'yaw': sweep(CV.YAWS, slope, c, wobble), 'rot': (rot_x, rot_y),
            'sclera': sclera or sweep(CV.SCLERA, sclera_slope, 2.0, wobble / 10),
            'lighter': sweep(CV.LIGHTER, lighter_slope, -1.0, wobble / 10),
            'warmer': sweep(CV.WARMER, warmer_slope, 0.5, wobble / 10),
            'face': {f: face_sweep(face_slope, wobble / 10, target_drift, se_mm, DELTAS[f], target_wobble)
                     for f in feats},
            'shape_text': text if text is not None else shape_text()}


def shape_text(rows=('jaw_width', 'nose_length'), keys=None):
    lines = [f'{f}: target_mm=30 se_mm=0.4 current_mm=31' for f in rows]
    lines.append('fit_args: jaw_width_mm=30 nose_length_mm=40')
    lines.append(f"keys {sorted(keys if keys is not None else list(rows))!r}")
    return '\n'.join(lines)


SLOPE_NAMES = sorted(n for n in TB.CONSTANTS if n.startswith('slope: '))


class TestConventions(T.Base):
    """MUST 2 and fix1b: the conventions preflight's checks and measured slopes (each gate from its own fit)."""

    def setUp(self):
        super().setUp()
        self.ok = {'A': conv_face(), 'B': conv_face(c=-2.0, wobble=-0.2)}

    def evaluate(self, faces):
        return CV.evaluate(faces, O.printed_features, O.FACE_FEATURES)

    def test_conventions_that_hold_pass_and_give_every_slope(self):
        passed, checks, consts, se = self.evaluate(self.ok)
        self.assertTrue(passed, checks)
        self.assertEqual(sorted(checks), sorted(CV.CHECKS))
        self.assertEqual(sorted(consts), SLOPE_NAMES)                      # exactly the names the pin must provide
        self.assertEqual(sorted(TB.PROVIDES['conventions']), SLOPE_NAMES)
        self.assertAlmostEqual(consts['slope: camera.set_view.yaw_deg yaw_deg'], 1.0, places=9)
        self.assertAlmostEqual(consts['slope: eyes.set_sclera_brightness.gain dL'], 34.0, places=9)
        self.assertAlmostEqual(consts['slope: skin.set_tone_offset.warmer_share db'], 100.0, places=9)
        self.assertTrue(all(se[n] > 0 for n in SLOPE_NAMES))

    def test_sclera_slope_is_measured_not_gated_to_one(self):
        """12:58 / 13:0x: the sclera slope (P5: about 34 per unit gain) passes; only its sign is gated."""
        for k in (34.0, 12.0, 80.0):
            with self.subTest(slope=k):
                faces = {'A': conv_face(sclera_slope=k), 'B': conv_face(c=-2.0, wobble=-0.2, sclera_slope=k)}
                passed, checks, consts, se = self.evaluate(faces)
                self.assertTrue(checks['sclera_slope']['passed'])
                self.assertAlmostEqual(consts['slope: eyes.set_sclera_brightness.gain dL'], k, places=9)

    def test_gate_to_one_has_a_floor(self):
        """13:0x item 3: |slope - 1| <= max(2 se, 0.03): a precise 0.98 passes, a precise 0.96 does not."""
        for k, ok in ((0.98, True), (1.025, True), (0.96, False), (1.05, False)):
            with self.subTest(slope=k):
                faces = {'A': conv_face(slope=k, wobble=0.01), 'B': conv_face(slope=k, c=-2.0, wobble=-0.01)}
                passed, checks, consts, se = self.evaluate(faces)
                self.assertEqual(checks['view_follows_set_view']['passed'], ok, checks['view_follows_set_view'])
                self.assertLess(2 * checks['view_follows_set_view']['se'], 0.03)

    def test_a_view_that_ignores_set_view_fails(self):
        """The P4 gap: a 'front' render that does not follow set_view has slope 0."""
        passed, checks, consts, se = self.evaluate({'A': conv_face(slope=0.0), 'B': conv_face(slope=0.0, wobble=-0.2)})
        self.assertFalse(passed)
        self.assertFalse(checks['view_follows_set_view']['passed'])
        self.assertNotIn('slope: camera.set_view.yaw_deg yaw_deg', consts)
        self.assertTrue(checks['rotation_moves_key_az']['passed'])

    def test_sign_flips_and_wrong_slopes_fail(self):
        for name, over, check, both in (('yaw sign', {'slope': -1.0}, 'view_follows_set_view', True),
                                        ('yaw sign on one face', {'slope': -1.0}, 'view_follows_set_view', False),
                                        ('yaw 1.5', {'slope': 1.5}, 'view_follows_set_view', True),
                                        ('yaw 0.9', {'slope': 0.9}, 'view_follows_set_view', True),
                                        ('rotation sign', {'rot_slope': -1.0}, 'rotation_moves_key_az', True),
                                        ('rotation sign on one face', {'rot_slope': -1.0}, 'rotation_moves_key_az',
                                         False),
                                        ('lighter sign', {'lighter_slope': -100.0}, 'tone_lighter_slope', True),
                                        ('warmer sign on one face', {'warmer_slope': -50.0}, 'tone_warmer_slope',
                                         False),
                                        ('sclera sign', {'sclera_slope': -34.0}, 'sclera_slope', True),
                                        ('sclera sign on one face', {'sclera_slope': -34.0}, 'sclera_slope', False),
                                        ('sclera missing', {'sclera': ([0.9, 1.0, 1.1], [None, None, 1.0])},
                                         'sclera_slope', True),
                                        ('face sign', {'face_slope': -0.8}, 'face_slopes', False)):
            with self.subTest(name=name):
                faces = dict(self.ok, B=conv_face(c=-2.0, wobble=-0.2, **over))
                if both:
                    faces['A'] = conv_face(**over)
                passed, checks, consts, se = self.evaluate(faces)
                self.assertFalse(passed)
                self.assertFalse(checks[check]['passed'])

    def test_one_flipped_face_of_three_fails(self):
        """The pool can pass with one face's sign flipped (its residuals widen the se): every face's own slope must
        be positive too."""
        faces = dict(self.ok, C=conv_face(slope=-1.0, c=1.0))
        passed, checks, consts, se = self.evaluate(faces)
        self.assertFalse(checks['view_follows_set_view']['passed'])
        self.assertLess(checks['view_follows_set_view']['face_slopes']['C'], 0)
        pool = CB.pooled_slope({f: d['yaw'] for f, d in faces.items()})
        self.assertLessEqual(abs(pool['slope'] - 1.0), CV.K_CONV * pool['se'])      # the pool alone would pass

    def test_a_slope_that_is_only_noise_fails(self):
        """S1 of the fix1b check: a sign-gated slope must clear K_CONV x se (the checker's probe: true sclera slope
        0.5 under 2 dL noise passed 52 of 200 seeds), and the gated-to-1 checks need se <= SE_MAX."""
        faces = {'A': conv_face(sclera_slope=0.5, wobble=20.0), 'B': conv_face(c=-2.0, sclera_slope=0.5, wobble=-20.0)}
        for f in faces.values():
            f['yaw'], f['rot'] = conv_face()['yaw'], conv_face()['rot']
        passed, checks, consts, se = self.evaluate(faces)
        sc = checks['sclera_slope']
        self.assertFalse(sc['passed'])
        self.assertLessEqual(sc['slope'], CV.K_CONV * sc['se'])
        self.assertTrue(all(v > 0 for v in sc['face_slopes'].values()))   # the old sign gate alone would pass
        self.assertNotIn('slope: eyes.set_sclera_brightness.gain dL', consts)
        wide = {'A': conv_face(slope=1.0, wobble=3.0), 'B': conv_face(slope=1.0, c=-2.0, wobble=-3.0)}
        passed, checks, consts, se = self.evaluate(wide)
        v = checks['view_follows_set_view']
        self.assertGreater(v['se'], CV.SE_MAX)
        self.assertLessEqual(abs(v['slope'] - 1.0), max(CV.K_CONV * v['se'], CV.MIN_TOL))   # the old gate passed
        self.assertFalse(v['passed'])

    def test_the_sclera_sweep_is_four_gains(self):
        self.assertEqual(CV.SCLERA, (0.8, 0.9, 1.0, 1.1))
        lo, hi = O.api_range('eyes.set_sclera_brightness', 'gain')
        self.assertTrue(all(lo <= g <= hi for g in CV.SCLERA))

    def test_a_target_that_moves_with_the_face_fails(self):
        """S3 of the fix1b check: a stale render (target_mm follows the edit) fails the face slope, though
        current_mm's slope is 1."""
        faces = {'A': conv_face(target_drift=1.0), 'B': conv_face(c=-2.0, wobble=-0.2, target_drift=1.0)}
        passed, checks, consts, se = self.evaluate(faces)
        f = checks['face_slopes']['per_feature']['jaw_width']
        self.assertAlmostEqual(f['slope'], 1.0, places=9)
        self.assertFalse(f['target_steady']['passed'])
        self.assertFalse(f['passed'])
        self.assertFalse(passed)
        self.assertNotIn('slope: face.adjust_jaw_width.delta_mm current_mm', consts)
        small = {'A': conv_face(target_drift=0.2), 'B': conv_face(c=-2.0, wobble=-0.2, target_drift=0.2)}
        passed, checks, consts, se = self.evaluate(small)                # 0.6 mm against 2 x 0.4: steady
        self.assertTrue(checks['face_slopes']['per_feature']['jaw_width']['target_steady']['passed'])
        self.assertTrue(passed, checks)
        bad = {'A': conv_face(), 'B': conv_face(c=-2.0, wobble=-0.2)}
        xs, cur, tg, ses = bad['A']['face']['jaw_width']
        bad['A']['face']['jaw_width'] = (xs, cur, [tg[0], None, tg[2]], ses)
        self.assertFalse(self.evaluate(bad)[1]['face_slopes']['per_feature']['jaw_width']['passed'])

    def jaw_target(self, **kw):
        faces = {'A': conv_face(**kw), 'B': conv_face(c=-2.0, wobble=-0.2, **kw)}
        passed, checks, consts, se = self.evaluate(faces)
        return passed, checks['face_slopes']['per_feature']['jaw_width'], consts

    def test_a_stale_render_with_a_wide_se_fails_the_target_slope(self):
        """S-a of the fix1c check: target_mm that follows the edit 1:1 passes the per-point bound once se_mm >=
        d / K_CONV (here 1.6 mm: 3 mm against 3.2); the pooled target slope refuses it."""
        passed, f, consts = self.jaw_target(target_drift=1.0, se_mm=1.6)
        t = f['target_steady']
        self.assertLessEqual(t['worst_ratio'], 1.0)                     # the fix1c gate alone would pass
        self.assertAlmostEqual(t['target_slope'], 1.0, places=9)
        self.assertFalse(t['slope_passed'])
        self.assertFalse(t['passed'])
        self.assertFalse(f['passed'])
        self.assertFalse(passed)
        self.assertNotIn('slope: face.adjust_jaw_width.delta_mm current_mm', consts)

    def test_one_target_jump_fails_the_per_point_bound(self):
        """S3 (fix1c) still holds beside S-a: one face's target jumps 1.5 mm at +d (r = 1.5 / (2 x 0.4) > 1) while
        the pooled target slope stays small (0.125 + 2 x 0.093 < 0.5): the per-point bound alone refuses it."""
        faces = {'A': conv_face(), 'B': conv_face(c=-2.0, wobble=-0.2)}
        xs, cur, tg, ses = faces['A']['face']['jaw_width']
        faces['A']['face']['jaw_width'] = (xs, cur, [tg[0], tg[1], tg[2] + 1.5], ses)
        passed, checks, consts, se = self.evaluate(faces)
        t = checks['face_slopes']['per_feature']['jaw_width']['target_steady']
        self.assertTrue(t['slope_passed'], t)
        self.assertGreater(t['worst_ratio'], 1.0)
        self.assertLess(t['worst_ratio'], 3.0)
        self.assertFalse(t['passed'])
        self.assertFalse(passed)

    def test_the_target_slope_gate_is_two_sided(self):
        """16 Nov ruling (19 Nov MH calib: TARGET_SLOPE_MAX = 0.75): |b_t| + K_CONV x se(b_t) < TARGET_SLOPE_MAX,
        either sign; a target that moves against the edit is refused like one that follows it."""
        for drift, ok in ((-0.8, False), (0.8, False), (-0.7, True), (0.7, True), (0.0, True)):
            with self.subTest(drift=drift):
                passed, f, consts = self.jaw_target(target_drift=drift, se_mm=1.6)
                t = f['target_steady']
                self.assertLessEqual(t['worst_ratio'], 1.0)
                self.assertAlmostEqual(t['target_slope'], drift, places=9)
                self.assertEqual((t['slope_passed'], t['passed'], f['passed']), (ok, ok, ok))

    def test_the_target_slope_gate_counts_its_se_and_is_strict(self):
        """b_t 0.55 passes when the fit is exact and fails when 2 se(b_t) takes it to 0.75 or more; b_t = 0.75 exactly
        fails (strict <)."""
        passed, f, consts = self.jaw_target(target_drift=0.55, se_mm=1.6)
        self.assertTrue(f['target_steady']['passed'])
        passed, f, consts = self.jaw_target(target_drift=0.55, se_mm=2.0, target_wobble=0.6)
        t = f['target_steady']
        self.assertAlmostEqual(t['target_slope'], 0.55, places=9)
        self.assertAlmostEqual(t['target_slope_se'], 0.2, places=9)
        self.assertLessEqual(t['worst_ratio'], 1.0)
        self.assertFalse(t['passed'])
        passed, f, consts = self.jaw_target(target_drift=0.75, se_mm=1.6)
        t = f['target_steady']
        self.assertEqual((t['target_slope'], t['target_slope_se']), (0.75, 0.0))
        self.assertFalse(t['passed'])
        self.assertEqual(CV.TARGET_SLOPE_MAX, 0.75)

    def test_face_deltas_are_inside_the_api_bounds(self):
        """16 Nov ruling: each feature's d is <= its api bound, read here from api.json itself (not a copy): 3 mm,
        or the bound where 3 would clip."""
        with open(os.path.join(ROOT, CB.API_JSON), encoding='utf-8') as f:
            api = json.load(f)
        by = {p['name']: {a['name']: a for a in p['args']} for p in api['primitives']}
        for feat in O.FACE_FEATURES:
            lo, hi = by[f'face.adjust_{feat}']['delta_mm']['range']
            with self.subTest(feature=feat):
                self.assertLessEqual(DELTAS[feat], min(hi, -lo))
                self.assertEqual(DELTAS[feat], min(CV.FACE_DELTA_MM, hi, -lo))
        self.assertEqual({f: d for f, d in DELTAS.items() if d != 3.0},
                         {'eye_width': 2.46, 'eye_height': 1.8, 'upper_lip_height': 2.88})
        self.assertEqual(CV.FACE_DELTA_MM, 3.0)
        with self.assertRaises(ValueError):
            CV.face_deltas(['jaw_width'], lambda call, arg: (0.0, 5.0))

    def test_face_sweep_never_clamps(self):
        """S-a: -d, +d, +d, -d: every call within the per-call range and every sum within +-R, as the server clamps
        (dsl.check_value per call, proto/server.py on the sum); the shapes are taken at sums -d and +d; back to 0."""
        for feat in O.FACE_FEATURES:
            lo, hi = O.api_range(f'face.adjust_{feat}', 'delta_mm')
            d, total, shapes = DELTAS[feat], 0.0, []
            for kind, v in CV.face_sweep(d):
                if kind == 'adjust':
                    self.assertTrue(lo <= v <= hi)
                    self.assertEqual(min(max(v, -hi - total), hi - total), v)
                    total += v
                else:
                    shapes.append((v, total))
            self.assertEqual(shapes, [(-d, -d), (d, d)])
            self.assertEqual(total, 0.0)

    def run_face(self, deltas=None, **kw):
        ep = F.PreflightEpisode(O.api_range, **kw)
        EP = F.PreflightEP(ep)
        out = CV.measure_face(EP, 'L2_dev', [], 'hdri_standin', 'CPU', 'identity_v21', O.FACE_FEATURES,
                              DELTAS if deltas is None else deltas)
        return ep, out

    def run_face_clean(self, **kw):
        """run_face that must not stop (a stop is this test's failure, not an error)."""
        try:
            return self.run_face(**kw)
        except RuntimeError as e:
            self.fail(f'measure_face stopped: {e}')

    def test_measure_face_on_a_fake_episode(self):
        """S-a end to end on PreflightEpisode: the face rows are at -d, 0, +d, every sum ends at 0, nothing is
        clamped, and two such faces pass every check with the fake's own slopes."""
        ep, out = self.run_face_clean()
        for feat in O.FACE_FEATURES:
            d = DELTAS[feat]
            with self.subTest(feature=feat):
                self.assertEqual(out['face'][feat], ([-d, 0.0, d], [30.0 - d, 30.0, 30.0 + d], [31.0] * 3,
                                                     [0.4] * 3))
                self.assertEqual([kw['delta_mm'] for n, kw in ep.calls if n == f'face.adjust_{feat}'],
                                 [-d, d, d, -d])
                self.assertEqual(ep.sums[f'face.adjust_{feat}'], 0.0)
        self.assertTrue(ep.closed)
        _, other = self.run_face_clean(base_az=-170.0)
        passed, checks, consts, se = self.evaluate({'A': out, 'B': other})
        self.assertTrue(passed, checks)
        self.assertEqual(sorted(consts), SLOPE_NAMES)
        self.assertAlmostEqual(consts['slope: eyes.set_sclera_brightness.gain dL'], 34.0, places=9)
        self.assertAlmostEqual(consts['slope: face.adjust_eye_height.delta_mm current_mm'], 1.0, places=9)

    def test_a_clamped_note_fails_the_cell(self):
        """16 Nov ruling: a preflight cell whose end reply notes a clamp, or says refused, stops the run."""
        clean = {'notes': ['a note'], 'refused': False}
        self.assertIs(CB.ended(clean, 'c'), clean)
        for name, reply, want in (
                ('clamp', {'notes': ['face.adjust_eye_height: delta_mm 3 clamped to 1.8 (range -1.8..1.8)'],
                           'refused': False}, 'clamped'),
                ('sum clamp', {'notes': ['x', 'face.adjust_eye_width: delta_mm 3 clamped to 0.46: the summed edit'],
                               'refused': False}, 'clamped'),
                ('refused', {'notes': [], 'refused': True}, 'refused'), ('none', None, 'no end reply')):
            with self.subTest(name=name):
                with self.assertRaisesRegex(RuntimeError, want):
                    CB.ended(reply, 'c')
        with self.assertRaisesRegex(RuntimeError, 'adjust eye_width -3: an argument was clamped'):
            self.run_face(deltas={f: 3.0 for f in O.FACE_FEATURES})
        ep = F.PreflightEpisode(O.api_range)                       # fix1c's -1.5, +3.0 on eye_height: clamped
        ep.begin('fix1c')
        ep.call('face.adjust_eye_height', delta_mm=-1.5)
        ep.call('face.adjust_eye_height', delta_mm=3.0)
        r = ep.end(True)
        self.assertTrue(any(CB.CLAMP_NOTE in n for n in r['notes']), r)
        self.assertAlmostEqual(ep.sums['face.adjust_eye_height'], 0.3, places=9)   # not the +1.5 it would record

    def test_noise_measure_face_on_a_fake_episode(self):
        """fix1d: the noise run's cells fail closed too: its sweeps run clean on PreflightEpisode, and a sweep that
        would clamp stops it."""
        ep = F.PreflightEpisode(O.api_range)
        try:
            vals, se = NC.measure_face(F.PreflightEP(ep), 'L2_dev', [], 'hdri_standin', 'CPU', 'identity_v21')
        except RuntimeError as e:
            self.fail(f'the noise measure_face stopped: {e}')
        self.assertEqual(sorted(vals), sorted(list(NC.SWEEPS) + [f'face: {f}' for f in NC.FACE_SWEEP]))
        self.assertEqual(vals['face: jaw_width']['y'], [28.5, 30.0, 31.5])
        self.assertTrue(ep.closed)
        old = NC.FACE_DELTAS
        try:
            NC.FACE_DELTAS = (-20.0, 0.0, 20.0)                       # past jaw_width's +-16.96: clamped
            with self.assertRaisesRegex(RuntimeError, 'an argument was clamped'):
                NC.measure_face(F.PreflightEP(F.PreflightEpisode(O.api_range)), 'L2_dev', [], 'hdri_standin', 'CPU',
                                'identity_v21')
        finally:
            NC.FACE_DELTAS = old

    def test_a_failed_face_slope_is_never_written(self):
        """N2 of the fix1b check."""
        faces = {'A': conv_face(), 'B': conv_face(c=-2.0, wobble=-0.2)}
        for d in faces.values():
            xs, cur, tg, ses = d['face']['nose_length']
            d['face']['nose_length'] = (xs, [-c for c in cur], tg, ses)
        passed, checks, consts, se = self.evaluate(faces)
        self.assertFalse(checks['face_slopes']['per_feature']['nose_length']['passed'])
        self.assertNotIn('slope: face.adjust_nose_length.delta_mm current_mm', consts)
        self.assertIn('slope: face.adjust_nose_length.delta_mm current_mm', se)
        self.assertIn('slope: face.adjust_jaw_width.delta_mm current_mm', consts)

    def test_provenance_is_recorded(self):
        """S2 of the fix1b check: HEAD, dirty flag, api.json and measure-module sha256, Blender version (None when
        no binary is given, never guessed). The comparison is the PREREG_R3a pin step's. N-c (fix1d): the measured
        files are every file the globs match: the measures under scene_server/measure and the prims the preflights
        call. This repository may be a plain copy (no git: head and dirty are None, never guessed), and it does not
        ship scene_server/measure/data/ (the shape calibration and read-out tables are fitted on MetaHuman renders):
        that pattern is then recorded as matching nothing, and every other pattern must match."""
        pv = CB.provenance(ROOT)
        self.assertEqual(sorted(pv), ['api_json_sha256', 'blender_version', 'dirty', 'dirty_paths', 'head',
                                      'measure_module_sha256'])
        if has_git_object('HEAD'):
            self.assertRegex(pv['head'], '^[0-9a-f]{40}$')
            self.assertIsInstance(pv['dirty'], bool)
        else:
            self.assertEqual((pv['head'], pv['dirty'], pv['dirty_paths']), (None, None, None))
        self.assertEqual(pv['api_json_sha256'], CB.file_sha256(os.path.join(ROOT, CB.API_JSON)))
        mods = pv['measure_module_sha256']
        self.assertEqual(mods, CB.measured_files(ROOT))
        for path in ('scene_server/measure/shape.py', 'scene_server/measure/colour.py', 'scene_server/measure/lab.py',
                     'scene_server/measure/data/shape_calibration_v1.json', 'scene_server/prim/eyes.py',
                     'scene_server/prim/skin.py', 'mh_env/env_prims.py', 'design/primitives/proto/chargen/camera.py',
                     'design/primitives/proto/chargen/eyes.py', 'design/primitives/proto/chargen/measure.py',
                     'design/primitives/proto/server.py', 'scene_server/backend.py', 'scene_server/worker.py'):
            self.assertEqual(mods.get(path), CB.file_sha256(os.path.join(ROOT, path)), path)
        data = 'scene_server/measure/data/*'
        none = sorted(k for k, v in mods.items() if v is None)
        shipped = [h for h in glob.glob(os.path.join(ROOT, data)) if os.path.isfile(h)]
        self.assertEqual(none, [] if shipped else [data], 'a pattern matched nothing')
        self.assertTrue(all(isinstance(v, str) and len(v) == 64 for k, v in mods.items() if k not in none))
        self.assertIsNone(pv['blender_version'])
        self.assertIsNone(CB.file_sha256(os.path.join(self.tmp, 'missing')))

    def git_repo(self):
        repo = os.path.join(self.tmp, 'repo')
        self.assert_paths([('repo', repo)])
        os.makedirs(repo)
        r = subprocess.run(['git', '-c', 'init.defaultBranch=main', 'init', '-q', repo], capture_output=True,
                           text=True, timeout=60, env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'))
        self.assertEqual(r.returncode, 0, r.stderr)
        return repo

    def test_dirty_flag_is_the_trees_state(self):
        """G23 of the fix1c check: the dirty flag's value, not only its type (a temp repo, no commit)."""
        repo = self.git_repo()
        pv = CB.provenance(repo)
        self.assertIs(pv['dirty'], False)
        self.assertEqual(pv['dirty_paths'], 0)
        self.assertIsNone(pv['head'])                                   # no commit: unknown, never guessed
        path = os.path.join(repo, 'scene_server', 'measure', 'shape.py')
        self.assert_paths([('file', path)])
        os.makedirs(os.path.dirname(path))
        with open(path, 'w') as f:
            f.write('x = 1\n')
        pv = CB.provenance(repo)
        self.assertIs(pv['dirty'], True)
        self.assertEqual(pv['dirty_paths'], 1)
        mods = pv['measure_module_sha256']
        self.assertEqual(mods.get('scene_server/measure/shape.py'), CB.file_sha256(path))
        self.assertIn('scene_server/prim/*.py', mods)                               # a pattern with no file: recorded
        self.assertIsNone(mods.get('scene_server/prim/*.py'))
        self.assertIsNone(CB.provenance(os.path.join(self.tmp, 'not_a_repo_dir'))['dirty'])

    def test_provenance_changes_name_what_moved(self):
        """N-c (fix1d): start and end are compared field by field and file by file."""
        p0 = {'head': 'a' * 40, 'dirty': False, 'dirty_paths': 0, 'api_json_sha256': 'b' * 64,
              'measure_module_sha256': {'scene_server/measure/shape.py': 'c' * 64, 'mh_env/*.py': None},
              'blender_version': None}
        self.assertEqual(CB.provenance_changes(p0, json.loads(json.dumps(p0))), [])
        for name, change, want in (
                ('module', {'measure_module_sha256': {'scene_server/measure/shape.py': 'd' * 64, 'mh_env/*.py': None}},
                 ['measure_module_sha256: scene_server/measure/shape.py']),
                ('new file', {'measure_module_sha256': {'scene_server/measure/shape.py': 'c' * 64,
                                                        'mh_env/env_prims.py': 'e' * 64}},
                 ['measure_module_sha256: mh_env/*.py', 'measure_module_sha256: mh_env/env_prims.py']),
                ('head', {'head': 'f' * 40}, ['head']), ('dirty', {'dirty': True, 'dirty_paths': 1},
                                                          ['dirty', 'dirty_paths']),
                ('api', {'api_json_sha256': None}, ['api_json_sha256']),
                ('blender', {'blender_version': 'Blender 5.2.3'}, ['blender_version'])):
            with self.subTest(name=name):
                self.assertEqual(CB.provenance_changes(p0, dict(p0, **change)), want)
        self.assertEqual(CB.provenance_changes(p0, None), ['provenance missing'])

    def test_provenance_is_taken_before_and_after_the_run(self):
        """N-c (fix1d): collect() takes the provenance before the first measurement and after the last."""
        events = []

        def prov():
            events.append('prov')
            return {'n': len(events)}

        def measure(face):
            events.append(face)
            return face.lower()
        got, start, end = CB.collect(['A', 'B'], measure, prov)
        self.assertEqual(events, ['prov', 'A', 'B', 'prov'])
        self.assertEqual((got, start, end), ({'A': 'a', 'B': 'b'}, {'n': 1}, {'n': 4}))

    def test_a_run_whose_provenance_changed_fails(self):
        """N-c (fix1d): the conventions run fails (check provenance_steady) and the noise run gives no constants."""
        passed, checks, consts, se = self.evaluate(self.ok)
        self.assertTrue(passed)
        p0 = CB.provenance(ROOT)
        p1 = dict(p0, head='0' * 40)
        ok, got = CV.steady(passed, checks, p0, dict(p0))
        self.assertTrue(ok)
        self.assertEqual(got['provenance_steady'], {'passed': True, 'changes': []})
        bad, got = CV.steady(passed, checks, p0, p1)
        self.assertFalse(bad)
        self.assertEqual(got['provenance_steady'], {'passed': False, 'changes': ['head']})
        self.assertNotIn('provenance_steady', checks)                         # the input is not changed
        n = 'noise: measure.camera_pose.yaw_deg'
        values = {f: {n: {'x': list(NC.SWEEPS[n][2]), 'y': [x + w for x, w in zip(NC.SWEEPS[n][2],
                                                                                    (0.5, -0.5, 0.0, 0.5, -0.5))]}}
                  for f in ('A', 'B')}
        res = NC.result(values, {}, p0, dict(p0))
        self.assertEqual((sorted(res['constants']), res['provenance_changes']), ([n], []))
        res = NC.result(values, {}, p0, p1)
        self.assertEqual((res['constants'], res['provenance_changes']), ({}, ['head']))
        self.assertEqual((res['provenance'], res['provenance_end']), (p0, p1))

    def test_one_flipped_face_of_five_fails_a_sign_gated_slope(self):
        """Every face's own slope must be > 0: four sclera faces at 34 and one at -5 pool to 26.2 +- 4.2, which
        clears the S1 gate (slope > 2 se), so only the per-face check refuses it."""
        faces = {f'F{i}': conv_face(wobble=0.3) for i in range(4)}
        faces['F4'] = conv_face(sclera=([0.8, 0.9, 1.0, 1.1], [2.0 - 5.0 * x for x in (0.8, 0.9, 1.0, 1.1)]))
        passed, checks, consts, se = self.evaluate(faces)
        sc = checks['sclera_slope']
        self.assertGreater(sc['slope'], CV.K_CONV * sc['se'])           # the pool alone would pass
        self.assertLess(sc['face_slopes']['F4'], 0)
        self.assertFalse(sc['passed'])
        self.assertNotIn('slope: eyes.set_sclera_brightness.gain dL', consts)

    def test_a_feature_never_printed_cannot_be_pinned(self):
        """A feature compare_shape never prints on the dev faces gets no slope: the result is incomplete, not passed."""
        feats = [f for f in O.FACE_FEATURES if f != 'eye_height']
        faces = {'A': conv_face(features=feats), 'B': conv_face(c=-2.0, wobble=-0.2, features=feats)}
        passed, checks, consts, se = self.evaluate(faces)
        self.assertFalse(passed)
        self.assertEqual(checks['face_slopes']['unmeasured'], ['eye_height'])
        self.assertTrue(checks['face_slopes']['passed'])
        self.assertNotIn('slope: face.adjust_eye_height.delta_mm current_mm', consts)

    def test_face_slopes_are_measured(self):
        faces = {'A': conv_face(face_slope=0.8), 'B': conv_face(c=-2.0, wobble=-0.2, face_slope=0.8)}
        passed, checks, consts, se = self.evaluate(faces)
        self.assertTrue(passed, checks)
        self.assertAlmostEqual(consts['slope: face.adjust_jaw_width.delta_mm current_mm'], 0.8, places=9)

    def test_light_sweep_is_circular(self):
        """The rotation sweep's residuals are taken on the circle: a key azimuth at the seam is not 360 deg off."""
        n = 'noise: measure.light.key_az_deg'
        xs = [NC.known(n, v) for v in NC.SWEEPS[n][2]]
        ys = [CB.fold(178.0 + x + w) for x, w in zip(xs, (0.5, -0.5, 0.5, -0.5, 0.0))]
        st = NC.stats({'A': {n: {'x': xs, 'y': ys}}})
        self.assertLess(st[n]['pooled_sd'], 1.0)

    def test_rotation_across_the_seam(self):
        faces = {'A': dict(conv_face(), rot=([0.0, 30.0, 330.0], [169.0, -159.5, 140.5])),
                 'B': dict(conv_face(), rot=([0.0, 30.0, 330.0], [-174.2, -145.4, 154.6]))}
        passed, checks, consts, se = self.evaluate(faces)
        self.assertTrue(checks['rotation_moves_key_az']['passed'], checks['rotation_moves_key_az'])
        self.assertAlmostEqual(checks['rotation_moves_key_az']['slope'], 1.0, places=9)

    def test_printed_features_must_match_the_result_keys(self):
        """The reviewer's rows-table layout: the parse finds nothing, the check fails."""
        table = 'feature  target_mm  se_mm  current_mm\njaw_width  30  0.4  31\nkeys [\'jaw_width\']'
        for name, text in (('table', table), ('one row missed', shape_text(rows=('jaw_width',),
                                                                           keys=['jaw_width', 'nose_length'])),
                           ('no features', shape_text(rows=(), keys=[])), ('empty', '')):
            with self.subTest(name=name):
                passed, checks, consts, se = self.evaluate(dict(self.ok, B=conv_face(text=text)))
                self.assertFalse(passed)
                self.assertFalse(checks['printed_features']['passed'])
        self.assertEqual(CV.split_keys(shape_text())[1], ['jaw_width', 'nose_length'])

    def test_conventions_pin_needs_a_passing_result_with_positive_slopes(self):
        old = (dict(TB.SOURCES), dict(TB.LOADED), dict(TB.CONSTANTS), dict(TB.PROVENANCE), dict(TB.CHOICES),
               dict(TB.CHOICE_SOURCE))
        try:
            slopes = {n: 2.0 for n in SLOPE_NAMES}
            ok = {'passed': True, 'provenance_changes': [], 'choices': {'sclera_step': 'linear'}}
            for name, payload, want in (('passed', dict(ok, constants=slopes), None),
                                        ('failed', dict(ok, passed=False, constants=slopes), 'did not pass'),
                                        ('zero slope', dict(ok, constants=dict(slopes, **{SLOPE_NAMES[0]: 0.0})),
                                         'not > 0'),
                                        ('missing', dict(ok, constants={}), 'not exactly'),
                                        ('provenance changed', dict(ok, constants=slopes, provenance_changes=['head']),
                                         'unchanged provenance'),
                                        ('no provenance record', {'passed': True, 'constants': slopes,
                                                                  'choices': {'sclera_step': 'linear'}},
                                         'unchanged provenance'),
                                        ('no choices', {'passed': True, 'constants': slopes,
                                                        'provenance_changes': []}, 'no choices recorded'),
                                        ('no sclera choice', dict(ok, constants=slopes, choices={}),
                                         'no sclera_step choice recorded'),
                                        ('cube-root sclera', dict(ok, constants=slopes,
                                                                  choices={'sclera_step': 'cuberoot_gain'}),
                                         'not available in R3a: no absolute sclera L* is printed'),
                                        ('unknown sclera', dict(ok, constants=slopes,
                                                                choices={'sclera_step': 'quadratic'}),
                                         'is not one of')):
                with self.subTest(name=name):
                    path, sha = CB.write_result(self.tmp, f'conv_{name}.json', payload)
                    TB.SOURCES['conventions'] = {'path': path, 'sha256': sha}
                    probs = [p for p in TB.load_sources() if 'conventions' in p]
                    if want is None:
                        self.assertEqual(probs, [])
                        self.assertEqual(TB.PROVENANCE[SLOPE_NAMES[0]], 'conventions')
                        self.assertEqual((TB.CHOICES, TB.CHOICE_SOURCE), ({'sclera_step': 'linear'},
                                                                          {'sclera_step': 'conventions'}))
                    else:
                        self.assertTrue(any(want in p for p in probs), probs)
        finally:
            for d, v in zip((TB.SOURCES, TB.LOADED, TB.CONSTANTS, TB.PROVENANCE, TB.CHOICES, TB.CHOICE_SOURCE), old):
                d.clear()
                d.update(v)


GAINS = (0.8, 0.9, 1.0, 1.1)


def cube(L0, ref, gains=GAINS, wobble=0.0):
    """Synthetic sclera dL under a linear-light gain: L = (L0 + 16) g^(1/3) - 16, less the reference's L*."""
    return [(L0 + 16.0) * g ** (1.0 / 3.0) - 16.0 - ref + wobble * (-1) ** i for i, g in enumerate(gains)]


def line(slope, c, gains=GAINS, wobble=0.0):
    return [slope * (g - 1.0) + c + wobble * (-1) ** i for i, g in enumerate(gains)]


class TestScleraModels(T.Base):
    """The sclera ruling of 16 Nov (items 1, 3, 4) and its rule (d): both fits recorded, the better one named,
    report-only; the oracle's step stays linear."""

    def test_cuberoot_data_names_the_cuberoot_model(self):
        faces = {'A': (GAINS, cube(85.0, 80.0)), 'B': (GAINS, cube(70.0, 78.0)), 'C': (GAINS, cube(90.0, 84.0))}
        m = CB.sclera_models(faces)
        self.assertEqual(m['better_fit'], 'cuberoot_gain')
        self.assertLess(m['cuberoot_gain']['pooled_sd'], 1e-9)
        self.assertGreater(m['linear']['pooled_sd'], 0.05)
        self.assertEqual((m['linear']['dof'], m['cuberoot_gain']['dof']), (6, 6))   # 2 parameters a face, both
        for face, L0 in (('A', 85.0), ('B', 70.0), ('C', 90.0)):
            self.assertAlmostEqual(m['cuberoot_gain']['fits'][face]['L0'], L0, places=6)
            self.assertAlmostEqual(m['cuberoot_gain']['fits'][face]['A'], L0 + 16.0, places=6)

    def test_linear_data_names_the_linear_model(self):
        faces = {'A': (GAINS, line(34.0, 5.0)), 'B': (GAINS, line(34.0, -3.0))}
        m = CB.sclera_models(faces)
        self.assertEqual(m['better_fit'], 'linear')
        self.assertLess(m['linear']['pooled_sd'], 1e-9)
        self.assertGreater(m['cuberoot_gain']['pooled_sd'], 0.05)

    def test_each_model_wins_on_its_own_data_under_noise(self):
        """With a 0.02 dL wobble each model still wins on data drawn from it (the curvature over 0.8-1.1 is about
        0.25 dL)."""
        self.assertEqual(CB.sclera_models({'A': (GAINS, cube(85.0, 80.0, wobble=0.02)),
                                           'B': (GAINS, cube(75.0, 80.0, wobble=-0.02))})['better_fit'],
                         'cuberoot_gain')
        self.assertEqual(CB.sclera_models({'A': (GAINS, line(34.0, 5.0, wobble=0.02)),
                                           'B': (GAINS, line(34.0, 0.0, wobble=-0.02))})['better_fit'], 'linear')

    def test_a_tie_names_the_cuberoot_model_and_no_dof_names_none(self):
        """'not worse' is <=: equal residuals (flat data: both 0) name the cube-root model; without residual dof
        neither is named."""
        m = CB.sclera_models({'A': (GAINS, [2.0] * 4), 'B': (GAINS, [-1.0] * 4)})
        self.assertEqual((m['linear']['pooled_sd'], m['cuberoot_gain']['pooled_sd']), (0.0, 0.0))
        self.assertEqual(m['better_fit'], 'cuberoot_gain')
        self.assertEqual(CB.sclera_models({'A': ((0.9, 1.0), (1.0, 4.0))})['better_fit'], 'none')

    def test_the_cuberoot_model_needs_positive_gains(self):
        self.assertEqual(CB.residuals((0.0, 0.9, 1.0), (1.0, 2.0, 3.0), 'cuberoot_gain'), ([], 0))
        m = CB.sclera_models({'A': ((-0.1, 0.9, 1.0, 1.1), (1.0, 2.0, 3.0, 4.0))})
        self.assertIsNone(m['cuberoot_gain']['fits']['A'])
        self.assertEqual(m['better_fit'], 'none')

    def test_the_step_report_takes_one_linear_step_and_predicts_what_is_left(self):
        """Report-only: from each sweep point the oracle's single linear step (gate strict, gain clipped); the dL left
        is the face's cube-root fit at the new gain; a point under the gate keeps its dL."""
        faces = {'A': (GAINS, cube(85.0, 80.0)), 'B': (GAINS, cube(85.0, 60.0))}
        r = CV.sclera_step_report(faces, 34.0, 5.0, 0.7, 1.1)
        rows = {(x['face'], x['gain']): x for x in r['rows']}
        self.assertEqual(r['n'], 8)
        at_gate = rows[('A', 1.0)]                                       # dL 5.0 = the gate: no step
        self.assertEqual((at_gate['dL'], at_gate['gate_fires'], at_gate['gain_new'], at_gate['dL_left']),
                         (5.0, False, 1.0, 5.0))
        up = rows[('A', 1.1)]
        self.assertTrue(up['gate_fires'])
        self.assertAlmostEqual(up['gain_new'], 1.1 - up['dL'] / 34.0)
        self.assertAlmostEqual(up['dL_left'], 101.0 * up['gain_new'] ** (1.0 / 3.0) - 96.0, places=6)
        self.assertLess(abs(up['dL_left']), 0.5)
        clipped = rows[('B', 0.8)]                                       # 0.8 - 17.8 / 34 is under 0.7
        self.assertEqual((clipped['gate_fires'], clipped['gain_new']), (True, 0.7))
        self.assertAlmostEqual(clipped['dL_left'], 101.0 * 0.7 ** (1.0 / 3.0) - 76.0, places=6)
        self.assertEqual(r['gate_fires'], sum(1 for x in r['rows'] if abs(x['dL']) > 5.0))
        self.assertEqual(r['abs_dL_left']['sorted'], sorted(abs(x['dL_left']) for x in r['rows']))
        self.assertEqual(r['abs_dL_left']['max'], max(abs(x['dL_left']) for x in r['rows']))

    def test_the_sclera_record_pins_the_linear_step(self):
        """Rule (d): the conventions result's choice is 'linear'; the gate is the oracle's own K x noise."""
        faces = {'A': (GAINS, cube(85.0, 80.0)), 'B': (GAINS, cube(70.0, 78.0))}
        rec = CV.sclera_record(faces, 34.0, O)
        self.assertEqual(rec['choices'], {'sclera_step': 'linear'})
        self.assertEqual(TB.choice_problems(rec['choices']), [])
        self.assertEqual(rec['sclera_models']['better_fit'], 'cuberoot_gain')       # recorded, not acted on
        self.assertEqual(rec['sclera_step_report']['gate'],
                         TB.CONSTANTS['k: eyes.sclera'] * TB.CONSTANTS['noise: measure.compare_colour.dL.sclera'])
        self.assertEqual(sorted(rec['sclera_step_report']['gate_sources']),
                         ['k: eyes.sclera', 'noise: measure.compare_colour.dL.sclera'])
        json.dumps(rec)

    def preflight_sclera(self, **kw):
        out = {}
        for face, ref_L in (('A', 80.0), ('B', 74.0)):
            ep = F.PreflightEpisode(O.api_range, ref_L=ref_L, **kw)
            try:
                out[face] = CV.measure_face(F.PreflightEP(ep), face, [], 'hdri_standin', 'CPU', 'identity_v21',
                                            O.FACE_FEATURES, DELTAS)['sclera']
            except RuntimeError as e:
                self.fail(f'measure_face stopped: {e}')
        return out

    def test_the_conventions_sweep_names_each_fake_model(self):
        """Both branches end to end on PreflightEpisode: a linear sclera names 'linear', a linear-light gain on L*
        names 'cuberoot_gain' (and recovers the fake's L0)."""
        lin = CB.sclera_models(self.preflight_sclera())
        self.assertEqual(lin['better_fit'], 'linear')
        cub = CB.sclera_models(self.preflight_sclera(sclera_model='cuberoot', sclera_L0=82.0))
        self.assertEqual(cub['better_fit'], 'cuberoot_gain')
        self.assertAlmostEqual(cub['cuberoot_gain']['fits']['A']['L0'], 82.0, places=6)

    def test_the_noise_result_records_both_fits(self):
        vals = {}
        for face, ref_L in (('A', 80.0), ('B', 70.0)):
            ep = F.PreflightEpisode(O.api_range, sclera_model='cuberoot', ref_L=ref_L)
            try:
                vals[face], _ = NC.measure_face(F.PreflightEP(ep), face, [], 'hdri_standin', 'CPU', 'identity_v21')
            except RuntimeError as e:
                self.fail(f'the noise measure_face stopped: {e}')
        prov = {'measure_module_sha256': {}}
        res = NC.result(vals, {}, prov, prov)
        m = res.get('sclera_models') or {}
        self.assertEqual(sorted(m), ['better_fit', 'cuberoot_gain', 'linear'])
        self.assertEqual(m['better_fit'], 'cuberoot_gain')
        self.assertEqual(m['linear']['dof'], 2)
        self.assertIn('noise: measure.compare_colour.dL.sclera', res['constants'])


class TestPinnedTables(T.Base):
    """SHOULD 9: the constants come from pinned JSONs (sha256 checked); frozen mode refuses anything else."""

    def setUp(self):
        super().setUp()
        self.saved = (dict(TB.SOURCES), dict(TB.CONSTANTS), dict(TB.PROVENANCE), dict(TB.LOADED), TB.STANDIN,
                      dict(TB.CHOICES), dict(TB.CHOICE_SOURCE))

    def tearDown(self):
        src, const, prov, loaded, standin, choices, choice_src = self.saved
        for d, v in ((TB.SOURCES, src), (TB.CONSTANTS, const), (TB.PROVENANCE, prov), (TB.LOADED, loaded),
                     (TB.CHOICES, choices), (TB.CHOICE_SOURCE, choice_src)):
            d.clear()
            d.update(v)
        TB.STANDIN = standin
        super().tearDown()

    def pin(self, key, constants=None, payload=None):
        body = payload if payload is not None else dict({'constants': constants},
                                                        **({'provenance_changes': []} if key in TB.RUN_KEYS else {}))
        path, sha = CB.write_result(self.tmp, f'{key}.json', body)
        TB.SOURCES[key] = {'path': path, 'sha256': sha}
        return path

    def pin_all(self):
        for key in ('k', 'noise'):
            self.pin(key, {n: TB.CONSTANTS[n] * 1.5 for n in TB.PROVIDES[key]})
        self.pin('conventions', payload={'passed': True, 'provenance_changes': [], 'choices': {'sclera_step': 'linear'},
                                         'constants': {n: TB.CONSTANTS[n] * 1.5 for n in TB.PROVIDES['conventions']}})

    def frozen_missing_row(self, row):
        """15:1x: in frozen mode with pinned tables, a start row the document lacks is oracle_failed at once
        (start_row_missing), never kept, and no base is guessed."""
        self.pin_all()
        TB.STANDIN = False
        self.assertEqual(TB.problems(frozen=True), [])
        task = [{'type': 'text', 'text': 'Build this person (an adult) under park nature light; references '
                                         'ref1-ref3.'}] + [{'type': 'image', 'size': [384, 512]}] * 3
        w = F.FakeWorld(unset_rows=(row,))
        rec, info = P.run_oracle(O.OraclePolicy(task, frozen=True), P.StepEpisode(w, task))
        self.assertTrue(info['frozen'])
        self.assertEqual((info['status'], info['fail_kind'], info['n_retries']),
                         ('oracle_failed', 'start_row_missing', 0))
        self.assertIn(row, info['why'])
        self.assertFalse(rec['kept'])
        self.assertFalse(rec['kept_if_frozen'])
        self.assertEqual([n for n, _ in w.calls if n in O.BASE_ROWS], [])
        self.assertEqual(DV.summary([{'crash': None, 'oracle': info}])['oracle_failed_by_kind'],
                         {'start_row_missing': 1})

    def test_summary_counts_failed_kinds_only(self):
        """G26 of the fix1c check: with a done record and a failed one, the done record never counts (kind None)."""
        recs = [{'crash': None, 'oracle': {'status': 'done', 'fail_kind': None}},
                {'crash': None, 'oracle': {'status': 'oracle_failed', 'fail_kind': 'plan_refused'}}]
        s = DV.summary(recs)
        self.assertEqual(s['oracle_failed_by_kind'], {'plan_refused': 1})
        self.assertEqual((s['n'], s['done']), (2, 1))

    def test_summary_reports_the_sclera_step_over_done_episodes(self):
        """Rule (d), report-only: how often the gate fired and the |dL| left, over done episodes only."""
        def r(status, fired, after):
            return {'crash': None, 'oracle': {'status': status, 'fail_kind': None if status == 'done' else 'x'},
                    'sclera': {'gate_fired': fired, 'dL_after': after}}
        s = DV.summary([r('done', True, -1.5), r('done', False, 0.5), r('done', True, 3.0),
                        r('oracle_failed', True, 9.0)])
        self.assertEqual((s['sclera_episodes'], s['sclera_gate_fired']), (3, 2))
        self.assertEqual(s['sclera_abs_dL_after'], {'sorted': [0.5, 1.5, 3.0], 'median': 1.5, 'max': 3.0})
        self.assertEqual(DV.summary([])['sclera_abs_dL_after'], {'sorted': [], 'median': None, 'max': None})

    def test_frozen_missing_sclera_row_fails_closed(self):
        self.frozen_missing_row('eyes.set_sclera_brightness')

    def test_frozen_missing_tone_offset_row_fails_closed(self):
        self.frozen_missing_row('skin.set_tone_offset')

    def test_pinned_sources_load_and_pass_frozen(self):
        k = TB.CONSTANTS['k: face.adjust']                  # whatever this tree holds (pin_all pins 1.5 times it)
        self.pin_all()
        TB.STANDIN = False
        self.assertEqual(TB.problems(frozen=True), [])
        self.assertEqual(TB.CONSTANTS['k: face.adjust'], k * 1.5)
        self.assertEqual(TB.PROVENANCE['noise: measure.light.key_az_deg'], 'noise')
        self.assertEqual(sorted(TB.LOADED), sorted(TB.SOURCES))

    def test_frozen_mode_refuses_a_choice_not_from_the_pin(self):
        """Item 3: with every pin loaded, a sclera choice still marked as the stand-in (the pin did not provide it) is
        refused in frozen mode, and only there."""
        self.pin_all()
        TB.STANDIN = False
        self.assertEqual(TB.problems(frozen=True), [])
        self.assertEqual(TB.CHOICE_SOURCE, {'sclera_step': 'conventions'})
        TB.CHOICE_SOURCE['sclera_step'] = 'standin'
        TB.LOADED.clear()
        for key in TB.SOURCES:
            TB.SOURCES[key] = None
        probs = TB.problems(frozen=True)
        self.assertIn("choice sclera_step comes from 'standin', not the conventions pin", probs)
        self.assertEqual([p for p in TB.problems(frozen=False) if 'choice' in p], [])

    def test_a_cuberoot_choice_is_refused_in_every_mode(self):
        """Rule (d): the cube-root step is not in R3a, whatever loaded it."""
        TB.CHOICES['sclera_step'] = 'cuberoot_gain'
        for frozen in (False, True):
            self.assertIn("choice sclera_step: 'cuberoot_gain' is not available in R3a: no absolute sclera L* is "
                          "printed", TB.problems(frozen=frozen))
        TB.CHOICES['sclera_step'] = 'cubic'
        self.assertTrue(any('is not one of' in p for p in TB.problems(frozen=False)))

    def test_a_conventions_result_with_the_sclera_record_loads(self):
        rec = CV.sclera_record({'A': (GAINS, cube(85.0, 80.0)), 'B': (GAINS, cube(70.0, 78.0))}, 34.0, O)
        for key in ('k', 'noise'):
            self.pin(key, {n: TB.CONSTANTS[n] * 1.5 for n in TB.PROVIDES[key]})
        self.pin('conventions', payload=dict(rec, passed=True, provenance_changes=[],
                                             constants={n: TB.CONSTANTS[n] * 1.5 for n in TB.PROVIDES['conventions']}))
        TB.STANDIN = False
        self.assertEqual(TB.problems(frozen=True), [])
        self.assertEqual(TB.CHOICES, {'sclera_step': 'linear'})

    def test_none_pins_are_refused_in_frozen_mode(self):
        """R16: with STANDIN False and every pin None, frozen mode names each None pin."""
        TB.STANDIN = False
        TB.LOADED.clear()
        for key in TB.SOURCES:
            TB.SOURCES[key] = None
        probs = TB.problems(frozen=True)
        for key in TB.SOURCES:
            self.assertIn(f'source pin {key!r} is None', probs)
        self.assertEqual(TB.problems(frozen=False), [])

    def test_a_noise_run_whose_provenance_changed_is_refused(self):
        """N-c (fix1d): a preflight result pins only with provenance_changes == []; the k table has no run."""
        self.pin_all()
        TB.STANDIN = False
        noise = {n: 1.0 for n in TB.PROVIDES['noise']}
        for name, extra in (('changed', {'provenance_changes': ['measure_module_sha256: scene_server/measure/lab.py']}),
                            ('missing', {})):
            with self.subTest(name=name):
                TB.LOADED.clear()
                self.pin('noise', payload=dict({'constants': noise}, **extra))
                probs = TB.problems(frozen=True)
                self.assertTrue(any("source 'noise': the run does not record an unchanged provenance" in p
                                    for p in probs), probs)
        self.assertEqual(TB.RUN_KEYS, ('noise', 'conventions'))
        TB.LOADED.clear()
        self.pin_all()
        self.pin('k', payload={'constants': {n: 2.5 for n in TB.PROVIDES['k']}})        # no provenance: not a run
        self.assertEqual(TB.problems(frozen=True), [])

    def test_a_changed_file_is_refused(self):
        self.pin_all()
        TB.STANDIN = False
        with open(TB.SOURCES['noise']['path'], 'a') as f:
            f.write(' ')
        probs = TB.problems(frozen=True)
        self.assertTrue(any("source 'noise': sha256" in p for p in probs), probs)
        self.assertTrue(any("source 'noise' is not loaded" in p for p in probs), probs)

    def test_wrong_names_or_values_are_refused(self):
        self.pin_all()
        TB.STANDIN = False
        noise = {n: 1.0 for n in TB.PROVIDES['noise']}
        for name, body in (('missing', dict(list(noise.items())[1:])), ('extra', dict(noise, **{'k: face.adjust': 1.0})),
                           ('nan', dict(noise, **{TB.PROVIDES['noise'][0]: float('nan')})),
                           ('bool', dict(noise, **{TB.PROVIDES['noise'][0]: True}))):
            with self.subTest(name=name):
                for d in (TB.LOADED,):
                    d.clear()
                self.pin('noise', body)
                probs = TB.problems(frozen=True)
                self.assertTrue(any("source 'noise'" in p for p in probs), probs)

    def test_a_standin_value_left_over_is_refused(self):
        self.pin_all()
        TB.STANDIN = False
        TB.PROVENANCE['k: eyes.sclera'] = 'standin'
        TB.SOURCES['k'] = None
        probs = TB.problems(frozen=True)
        self.assertIn("source pin 'k' is None", probs)
        self.assertTrue(any("'k: eyes.sclera' comes from 'standin'" in p for p in probs), probs)

    def test_standin_problem_names_slopes(self):
        """fix1d: the frozen-mode STANDIN refusal names the slopes (no step gains are left)."""
        TB.STANDIN = True
        self.assertIn('oracle_tables.STANDIN is True: the K, noise and slope values are stand-ins (dev runs only)',
                      TB.problems(frozen=True))

    def test_problems_dev_mode_and_finite(self):
        self.assertEqual(TB.problems(frozen=False), [])
        TB.CONSTANTS['k: face.adjust'] = float('inf')
        self.assertTrue(TB.problems(frozen=False))
        import numpy as np
        self.assertTrue(TB.finite(np.float32(2.0)))
        self.assertFalse(TB.finite(np.bool_(True)) or TB.finite('2.0') or TB.finite(True))


class StubServer:
    def __init__(self):
        self.images = {}


class StubB:
    class BlenderBackend:
        def __init__(self):
            self.server = None

        def on_prim(self, name, kw, server):
            return 'real'

        def find(self, kind, query):
            return ['real']


class StubS:
    class Refused(Exception):
        pass


class TestDevStandins(T.Base):
    def setUp(self):
        super().setUp()
        self.D = DV.make_backend_class(StubB, StubS)
        self.b = self.D()
        self.D.dev = {'target': 'L2_0002', 'ref': DV.draw_reference('L2_0002'), 'target_f': None}
        self.s = StubServer()

    def img(self, iid, kind='render', match=None, slots=None):
        self.s.images[iid] = {'image_id': iid, 'kind': kind, 'shot': {'match': match},
                              'state': {'slots': {(k, ()): v for k, v in (slots or {}).items()}}}
        return iid

    def test_standin_namespaces_are_kept_not_refused(self):
        for n in ('skin.set_tone', 'eyes.set_sclera_brightness', 'env.set_hdri', 'camera.set_view'):
            self.assertIsNone(self.b.on_prim(n, {}, self.s))
        self.assertEqual(self.b.on_prim('face.adjust_nose_length', {}, self.s), 'real')

    def test_find_follows_p3(self):
        rows = self.b.find('hdri', 'Park Nature')
        self.assertEqual([r[0] for r in rows], sorted(r[0] for r in rows))
        self.assertTrue(rows and all(r[1] == 'park_nature HDRI (env.set_hdri)' for r in rows))
        self.assertEqual(self.b.find('hdri', 'park_NATURE'), rows)
        self.assertEqual(len(self.b.find('hdri', '')), 8)
        sk = self.b.find('skin', '')
        self.assertTrue(all(r[0].startswith('skin_') and int(r[0].split('_', 1)[1]) >= 0 for r in sk))
        self.assertEqual(self.b.find('preset', 'x'), ['real'])

    def test_measures(self):
        ref = self.D.dev['ref']
        r1 = self.img('ref1', kind='reference')
        a = self.img('r1', slots={'env.set_hdri': {'hdri_id': 'hdri_011', 'rotation_deg': 30.0},
                                  'camera.set_view': {'yaw_deg': 5.0}})
        m = self.img('r2', match='ref1', slots={'skin.set_tone': {'tone': 'T1_light'},
                                                 'eyes.set_sclera_brightness': {'gain': 0.9}})
        v = self.b.measure('measure.light', {'image': a}, self.s)['value']
        self.assertAlmostEqual(v['key_az_deg'], DV.fold(150.0 + 30.0))
        lm = self.b.measure('measure.light', {'image': m}, self.s)['value']
        self.assertEqual(lm['key_az_deg'], ref['key_az_deg'])
        self.assertEqual(self.b.measure('measure.camera_pose', {'image': a}, self.s)['value']['yaw_deg'], 5.0)
        c = self.b.measure('measure.compare_colour', {'ref': r1, 'render': m, 'region': 'sclera'}, self.s)['value']
        self.assertAlmostEqual(c['dL'], round(DV.SCLERA_L0 - 10.0 - ref['sclera_l'], 2))
        c = self.b.measure('measure.compare_colour', {'ref': r1, 'render': m, 'region': 'cheeks'}, self.s)['value']
        lab = DV.STANDIN_TONE_LAB['T1_light']
        self.assertAlmostEqual(c['dL'], round(lab[0] - ref['lab'][0], 2))
        with self.assertRaises(StubS.Refused):
            self.b.measure('measure.compare_colour', {'ref': r1, 'render': a, 'region': 'cheeks'}, self.s)
        self.s.doc = type('Doc', (), {'slots': {('env.set_hdri', ()): {'hdri_id': 'hdri_011', 'rotation_deg': 10.0},
                                                ('camera.set_view', ()): {'yaw_deg': ref['yaw_deg'] + 1.0}}})()
        self.b.server = self.s
        o = self.b.outcomes()
        self.assertEqual(o['light_diff_az_deg'], round(DV.fold(160.0 - ref['key_az_deg']), 2))
        self.assertEqual(o['pose_diff_yaw_deg'], 1.0)

    def test_reference_draw_is_deterministic_and_in_range(self):
        a, b = DV.draw_reference('L2_0007'), DV.draw_reference('L2_0007')
        self.assertEqual(a, b)
        self.assertIn(a['light_class'], {h[1] for h in DV.STANDIN_HDRIS})
        self.assertTrue(-95 <= a['yaw_deg'] <= 95 and 24 <= a['focal_mm'] <= 200)

    def test_small_dev_episode_on_a_fake_episode(self):
        """The dev driver's small-task path (history cell, solver cells, submit, the document read) on an Episode
        stand-in over the fake world: undo_replace leaves the instructed edit only; nothing crashes."""
        w = F.FakeWorld()

        class Doc:
            def program(self, ns):
                return [(n, dict(kw)) for n, kw in w.calls if n.split('.')[0] in ns]

        class Ep:
            def __init__(self, *a, **kw):
                self.server, self.closed = type('Srv', (), {'doc': Doc()})(), False

            def load_face(self, face, library=None):
                return {'face': face}

            def run_cell(self, code):
                return w.run(code)

            def close(self):
                self.closed = True

        EP = type('EP', (), {'Episode': Ep})
        B = type('B', (), {'BlenderBackend': object})
        task = {'id': 't', 'family': 'undo_replace', 'call': 'skin.set_tone_offset', 'args': {'lighter_share': 0.05},
                'history': 'cg.skin.set_tone_offset(lighter_share=0.1)',
                'instruction': 'Undo the last change, then set lighter_share to 0.05.'}
        logs = []
        rec = DV.run_small_episode(EP, B, self.D, O, P, 'L2_0002', task, 'CPU', logs.append)
        self.assertIsNone(rec['crash'])
        self.assertTrue(rec['history_ok'])
        self.assertEqual(rec['status'], 'done')
        self.assertEqual(rec['undo_kind'], 'instructed')
        self.assertEqual(w.doc['lighter_share'], 0.05)
        self.assertEqual([c['ok'] for c in rec['cells']], [True, True])
        self.assertTrue(rec['not_for_training'])
        self.assertTrue(rec['submit_ok'])
        self.assertIs(B.BlenderBackend, object)                          # the patch is undone
        self.assertEqual(len(logs), 1)

    def test_small_dev_tasks_state_their_numbers(self):
        for task in DV.SMALL_TASKS:
            with self.subTest(task=task['id']):
                O.small_cells(task)

    def test_full_dev_episode_is_stamped_not_for_training(self):
        """R15: the dev driver's full-episode record carries not_for_training at the source, and is never kept (the
        tables are stand-ins and the mode is not frozen), on an Episode stand-in over the fake world."""
        target = 'L2_0002'
        ref = DV.draw_reference(target)
        w = F.FakeWorld(hdris=[('h_a', ref['light_class'], 10.0, 30.0), ('h_b', ref['light_class'], 90.0, 25.0)])

        class Backend:
            def face_error(self):
                return 1.0, {'nose_length': 1.0}

            def outcomes(self):
                return {}

        class Doc:
            def program(self, ns):
                return [(n, dict(kw)) for n, kw in w.calls if n.split('.')[0] in ns]

            @property
            def slots(self):
                return {(n, None): dict(kw) for n, kw in w.calls}

        class Ep:
            def __init__(self, *a, **kw):
                self.timing, self.backend = {}, Backend()
                self.server = type('Srv', (), {'doc': Doc()})()

            def load_face(self, face, library=None):
                return {'face': face}

            def run_cell(self, code):
                return w.run(code)

            def stats(self):
                return {}

            def close(self):
                pass

        EP = type('EP', (), {'Episode': Ep})
        B = type('B', (), {'BlenderBackend': object})
        rec = DV.run_episode(EP, B, self.D, O, P, 'L2_0001', target, 'CPU', lambda m: None)
        self.assertIsNone(rec['crash'])
        self.assertIs(rec.get('not_for_training'), True)
        self.assertIs(rec['kept'], False)
        self.assertEqual(rec['oracle']['status'], 'done')
        self.assertIs(rec['kept_if_frozen'], True)
        self.assertIs(rec['submit_ok'], True)
        self.assertEqual(rec['n_retries'], 0)
        self.assertEqual(rec['oracle']['light_query'], DV.norm(ref['light_class']))
        self.assertEqual(rec['dev_start_rows']['label'], DV.DEV_START_LABEL)
        self.assertEqual([n for n, _ in w.calls[:2]], ['eyes.set_sclera_brightness', 'skin.set_tone_offset'])
        self.assertEqual(rec['clip_hits'], O.clip_hits(w.calls))
        sc, g = rec['sclera'], [kw['gain'] for n, kw in w.calls if n == 'eyes.set_sclera_brightness']
        self.assertEqual((sc['gain_start'], sc['gain_final'], sc['gain_changed']), (g[0], g[-1], g[-1] != g[0]))
        self.assertEqual(sc['dL_start'], round(DV.SCLERA_L0 - ref['sclera_l'], 3))
        self.assertEqual(sc['gate_fired'], abs(sc['dL_start']) > sc['gate'])
        self.assertEqual(sc['dL_after'], round(DV.SCLERA_L0 + 100.0 * (g[-1] - 1.0) - ref['sclera_l'], 3))

    def test_dev_start_rows_hook(self):
        """13:0x item 1: the dev hook sets the sclera and tone-offset rows to their api defaults before the episode
        (the stand-in for R3a's start draw); frozen mode refuses it; a failed cell is an error."""
        w = F.FakeWorld()
        w.doc['gain'], w.doc['lighter_share'] = 0.8, 0.07
        ep = type('Ep', (), {'run_cell': lambda self, code: w.run(code)})()
        out = DV.dev_start_rows(ep, O)
        self.assertEqual(out, {'label': 'dev start rows (stand-in for R3a start draw)',
                               'rows': {'eyes.set_sclera_brightness': {'gain': 1.0},
                                        'skin.set_tone_offset': {'lighter_share': 0.0, 'warmer_share': 0.0}}})
        self.assertEqual((w.doc['gain'], w.doc['lighter_share'], w.doc['warmer_share']), (1.0, 0.0, 0.0))
        old = O.INP.summary
        try:
            O.INP.summary = lambda: {'mode': 'frozen'}
            with self.assertRaisesRegex(RuntimeError, 'frozen'):
                DV.dev_start_rows(ep, O)
        finally:
            O.INP.summary = old
        bad = type('Ep', (), {'run_cell': lambda self, code: {'ok': False, 'text': 'refused', 'images': []}})()
        with self.assertRaisesRegex(RuntimeError, 'the cell failed'):
            DV.dev_start_rows(bad, O)
        self.assertNotIn('default_for', vars(self.D))                     # the doc.get stand-in is gone
        self.assertIn('oracle_tables K/noise/slopes: STANDIN', DV.STANDINS)

    def test_dev_refuses_eval_and_test_people_and_ext4_output(self):
        with self.assertRaises(SystemExit):
            DV.main(['--out', '/data/chargen_data/agent_tmp/r2h_oracle/x', '--pairs', 'L2_0001:gen012'])
        with self.assertRaises(SystemExit):
            DV.main(['--out', os.path.join(self.tmp, 'x'), '--pairs', 'L2_0001:L2_0002'])


if __name__ == '__main__':
    sys.exit(T.main(sys.modules[__name__]))
