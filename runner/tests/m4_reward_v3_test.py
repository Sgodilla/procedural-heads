"""RL step 0: runner/reward_v3.py on made-up numbers (no face data, no D:, no Blender).

  - the tables the module carries equal their sources (api.json's defaults, mh_hair2/styles2.json's groups and lengths);
  - the call log: slots, sums, one world, lights, hair, doc.undo as the server does it, doc.restore refused;
  - anchors: the start scores 0 and the truth 1, term by term; shape under a rigid move, a scale, the p95 cap and
    the soft cap above 1;
  - the frame: failures score R_FAIL below the worst valid score, the token, error-cell and expression penalties,
    the record-safe block;
  - the same inputs give the same bytes; cheats on a made-up record never beat the honest record;
  - the shape term's region: the repo's one definition is the one loaded, and no copy of it is carried.

    <python> -I -B runner/tests/m4_reward_v3_test.py
"""
import copy
import json
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import runner.reward_v3 as RW  # noqa: E402
from testneeds import needs_file  # noqa: E402

START = [
    {'turn': -1, 'name': 'r3a_start_face', 'args': {'library': 'x', 'id': 'pool', 'sha256': 'a' * 64}},
    {'turn': -1, 'name': 'skin.set_texture', 'args': {'index': 65}},
    {'turn': -1, 'name': 'skin.set_tone', 'args': {'tone': 'T4_deep'}},
    {'turn': -1, 'name': 'skin.set_tone_offset', 'args': {'lighter_share': 0.0, 'warmer_share': 0.0}},
    {'turn': -1, 'name': 'eyes.set_sclera_brightness', 'args': {'gain': 1.0}},
    {'turn': -1, 'name': 'env.set_grey_world', 'args': {'level': 0.35, 'rgb': [0.5, 0.5, 0.52]}},
    {'turn': -1, 'name': 'env.add_light', 'args': {'kind': 'softbox', 'azimuth_deg': 60.0, 'elevation_deg': 35.0,
                                                   'distance_m': 0.9, 'size_m': 0.4, 'power_w': 17.1,
                                                   'gel_rgb': [1.0, 1.0, 1.0], 'name': 'rig_studio_key'}},
]
TRUTH = [
    ('env.clear_lights', {}), ('env.set_hdri', {'hdri_id': 'place_a', 'rotation_deg': 250.9, 'strength': 0.75}),
    ('env.add_light', {'kind': 'fill', 'azimuth_deg': -33.1, 'elevation_deg': -3.3, 'distance_m': 1.78,
                       'size_m': 1.2, 'power_w': 18.9, 'gel_rgb': [1.03, 0.99, 1.02]}),
    ('camera.set_white_balance', {'kelvin': 6823.0, 'tint_offset': 0.0}), ('camera.set_ev_offset', {'ev': 0.3}),
    ('camera.set_view', {'pitch_deg': 8.4, 'roll_deg': 0.0, 'yaw_deg': 9.1}), ('camera.set_lens', {'focal_mm': 50.0}),
    ('camera.set_aperture', {'dof': True, 'fstop': 5.6}),
    ('camera.set_framing', {'face_frac': 0.4, 'face_y': 0.57, 'offset_x': 0.0}),
    ('skin.set_texture', {'index': 132}), ('skin.set_tone', {'tone': 'T2_medium'}),
    ('skin.set_tone_offset', {'lighter_share': 0.07, 'warmer_share': 0.02}), ('skin.set_oiliness', {'share': 0.3}),
    ('skin.set_detail', {'strength': 1.2}), ('skin.set_redness', {'region': 'cheeks', 'share': 0.08}),
    ('eyes.set_sclera_brightness', {'gain': 0.9}),
    ('hair.grow_style', {'style': 'short_curly'}), ('hair.set_colour', {'melanin': 0.87, 'redness': 0.29, 'grey_share': 0.0}),
    ('eyes.set_iris_melanin', {'od550': 3.9}), ('eyes.set_iris_pheomelanin', {'share': 0.75}),
    ('eyes.set_iris_scatter', {'power': 1.0, 'strength': 1.66}),
]


def log(calls, turn=1):
    return START + [{'turn': turn + i // 100, 'name': n, 'args': dict(a)} for i, (n, a) in enumerate(calls)]


def record(calls, submitted=True, same=True, status='ok', fails=0):
    turns = [{'role': 'user', 'content': [{'type': 'text', 'text': 'build'}]}]
    turns += [{'role': 'assistant', 'content': '', 'calls': [{'name': 'python', 'args': {'code': 'x'},
                                                              'result': {'text': 'e', 'images': [], 'ok': False}}]}
              for _ in range(fails)]
    turns.append({'role': 'assistant', 'content': '', 'calls': [{'name': 'submit', 'args': {},
                                                                 'result': {'text': 's', 'images': [], 'ok': True}}]})
    return {'turns': turns, 'server_calls': log(calls),
            'meta': {'runner': {'submitted': submitted, 'same': same, 'rebuild_ok': True, 'rebuild': {'status': status}}}}


RNG = np.random.default_rng(7)
TRUE_PTS = RNG.normal(size=(400, 3)) * np.array([6.0, 8.0, 4.0])
MOVE = RNG.normal(size=(400, 3)) * 0.08
MOVE -= MOVE.mean(0)
FV = [0, 1]


def shape_of(sums):
    """A made-up head: the start is the true points plus MOVE; the control 'face.adjust_a' takes MOVE off again
    (1 mm = all of it), 'face.adjust_b' pushes thirty of the 400 points out (1 mm each mm)."""
    a, b = sums.get('face.adjust_a', 0.0), sums.get('face.adjust_b', 0.0)
    pts = TRUE_PTS + (1.0 - a) * MOVE
    pts[:30] += b * 0.1
    return RW.shape_numbers(pts, TRUE_PTS, FV, {'all': np.ones(400, bool)})


def score(calls, tokens=9000, main=(), **kw):
    """main: photo 1's expression calls (none: at rest), part of the truth state as rl0_lib.Scorer builds it."""
    truth = RW.state_of_log(log(TRUTH + list(main)))[1]
    return RW.score_record(record(calls, **kw), truth, shape_of, tokens, {'skin': None, 'hdri_class': {'place_a': 'park',
                                                                                                         'place_b': 'park'}})


class Tables(unittest.TestCase):
    def test_defaults_are_api_json(self):
        with open(os.path.join(ROOT, 'design', 'primitives', 'api.json')) as f:
            api = {p['name']: {a['name']: a.get('default') for a in p['args']} for p in json.load(f)['primitives']}
        for name, args in RW.DEFAULTS.items():
            for a, v in args.items():
                self.assertEqual(api[name][a], v, f'{name}.{a}')
        for a, v in RW.LIGHT_DEFAULTS.items():
            self.assertEqual(api['env.add_light'][a], v, a)
        with open(os.path.join(ROOT, 'design', 'primitives', 'api.json')) as f:
            tone = next(p for p in json.load(f)['primitives'] if p['name'] == 'skin.set_tone')
        self.assertEqual(list(tone['args'][0]['range']), list(RW.TONES))

    @needs_file('mh_hair2/styles2.json', 'the stored hair-style table',
                'write your own in that format, see mh_hair2/mh_run.py')
    def test_styles_are_styles2_json(self):
        with open(os.path.join(ROOT, 'mh_hair2', 'styles2.json')) as f:
            rows = json.load(f)['styles']
        for name, row in rows.items():
            self.assertIn(name, RW.STYLE_ATTR)
            g, ln = RW.STYLE_ATTR[name]
            self.assertEqual(RW.STYLE_GROUPS[g], row['group'], name)
            self.assertEqual(RW.STYLE_LENGTHS[ln], 'medium' if row['length'] == 'tied back' else row['length'], name)

    def test_weights(self):
        self.assertAlmostEqual(sum(RW.W.values()), 1.0)
        for w in (RW.SKIN_W, RW.HAIR_W, RW.EYES_W, RW.LIGHT_W, RW.CAMERA_W):
            self.assertAlmostEqual(sum(w.values()), 1.0)


class SeenRule(unittest.TestCase):
    """The shape term's region is the repo's one definition (tools/r3b/laptop/round_b/mesh_feats_seen.py's
    region_rule), loaded by tools/rl0/rl0_lib.seen_rule and never copied. Here, without face data: the committed
    file still holds exactly that function, reading only the four names the loader hands it, and the loader runs
    it. (With face data, rl0_lib.FaceModel.point_sets asserts its 12,851 points on the start head.)"""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.path.join(ROOT, 'tools', 'rl0'))
        import rl0_lib
        cls.L = rl0_lib

    def test_the_committed_function_is_the_one_loaded(self):
        code, reads = self.L.committed_seen_rule(ROOT)
        self.assertEqual(reads, ['E', 'NH', 'REG', 'np'])
        ns = {}
        exec(code, ns)
        self.assertEqual([k for k in ns if not k.startswith('__')], ['region_rule'])
        self.assertEqual(self.L.SEEN_POINTS, 12851)
        with open(os.path.join(ROOT, 'tools', 'rl0', 'rl0_lib.py')) as f:
            src = f.read()
        for mark in ('np.maximum.at', 'zb[', 'bary'):                       # no second copy of the rule's body
            self.assertNotIn(mark, src, mark)

    def test_the_loader_runs_the_rule(self):
        """A made-up 'head': a flat grid facing the camera with a second grid 1 cm behind it; only the front grid is
        seen (the middle of the one behind is hidden in all five views), and only vertices in a face region are kept."""
        n = 6
        g = np.array([(x, y, 0.0) for x in range(n) for y in range(n)], float)
        v = np.concatenate([g, g - np.array([0.0, 0.0, 1.0])])
        quads = [(i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1) for i in range(n - 1) for j in range(n - 1)]
        tri = lambda q, o: [(a + o, b + o, c + o) for a_, b_, c_, d_ in q for a, b, c in ((a_, b_, c_), (a_, c_, d_))]   # noqa: E731
        face = np.zeros(2 * n * n, bool)
        face[:n * n - n] = True                                             # the front grid but its last row
        face[[n * n + 2 * n + 2, n * n + 2 * n + 3, n * n + 3 * n + 2]] = True      # three hidden vertices 'in the face'
        left = np.arange(2 * n * n) % 2 == 0

        class FakeE:
            NHEAD = 2 * n * n
            OFFS = np.array([0, 2 * n * n, 2 * n * n, 2 * n * n, 2 * n * n, 2 * n * n])

            @staticmethod
            def head_regions(_v):
                regs = {'face': face, 'eyes_lids': face & left, 'nose': face & ~left}
                regs.update({k: np.zeros(len(face), bool) for k in ('brows_forehead', 'cheeks', 'mouth_lips', 'jaw_chin')})
                return regs, 1.0

            @staticmethod
            def topology():
                return {'faces0': (tri(quads, 0) + tri(quads, n * n),), 'faces1': ([],), 'faces3': ([],), 'faces4': ([],)}

            @staticmethod
            def triangles(t):
                return np.array(t, np.int64).reshape(-1, 3)

        sys.path.insert(0, os.path.join(ROOT, 'mh_trial', 'blender'))
        mask, rid, names = self.L.seen_rule(ROOT, FakeE, v)
        self.assertEqual(int(mask.sum()), n * n - n)
        self.assertFalse(mask[n * n:].any())                                # the grid behind is hidden
        self.assertEqual(names, ['eyes_lids', 'brows_forehead', 'nose', 'cheeks', 'mouth_lips', 'jaw_chin'])
        self.assertEqual(sorted(set(rid.tolist())), [0, 2])


class Log(unittest.TestCase):
    def test_slots_sums_world_lights_hair(self):
        st0, st = RW.state_of_log(log([
            ('skin.set_tone_offset', {'lighter_share': 0.05}), ('skin.set_tone_offset', {'warmer_share': 0.02}),
            ('face.adjust_a', {'delta_mm': 0.4}), ('face.adjust_a', {'delta_mm': 0.3}),
            ('skin.set_redness', {'region': 'nose', 'share': 0.03}), ('skin.set_redness', {'region': 'nose', 'share': 0.05}),
            ('env.set_hdri', {'hdri_id': 'place_a'}), ('env.add_light', {'kind': 'lamp', 'power_w': 5.0}),
            ('env.remove_light', {'name': 'rig_studio_key'}), ('hair.grow_style', {'style': 'twists'}),
            ('hair.set_colour', {'melanin': 0.5, 'redness': 0.1}), ('hair.remove', {})]))
        self.assertEqual(st['slots']['skin.set_tone_offset'], {'lighter_share': 0.05, 'warmer_share': 0.02})
        self.assertAlmostEqual(st['face']['face.adjust_a'], 0.7)
        self.assertEqual(st['redness'], {'nose': 0.05})
        self.assertEqual(st['world']['kind'], 'hdri')
        self.assertEqual([x['name'] for x in st['lights']], ['light2'])
        self.assertIsNone(st['hair']['style'])
        self.assertEqual(st0['world']['kind'], 'grey')
        self.assertEqual(len(st0['lights']), 1)
        self.assertEqual(st0['face'], {})

    def test_undo(self):
        calls = START + [
            {'turn': 1, 'name': 'skin.set_tone', 'args': {'tone': 'T1_light'}},
            {'turn': 2, 'name': 'render', 'args': {}},                                   # changes nothing: no entry
            {'turn': 3, 'name': 'skin.set_tone', 'args': {'tone': 'T2_medium'}},
            {'turn': 4, 'name': 'skin.set_tone', 'args': {'tone': 'T3_tan'}},
            {'turn': 5, 'name': 'face.adjust_a', 'args': {'delta_mm': 1.0}},             # gone with the undo below
            {'turn': 5, 'name': 'doc.undo', 'args': {'cells': 2}},
            {'turn': 5, 'name': 'face.adjust_b', 'args': {'delta_mm': 0.5}}]
        st = RW.state_of_log(calls)[1]
        self.assertEqual(st['slots']['skin.set_tone']['tone'], 'T1_light')
        self.assertEqual(st['face'], {'face.adjust_b': 0.5})
        st = RW.state_of_log(calls + [{'turn': 6, 'name': 'doc.undo', 'args': {'cells': 1}}])[1]
        self.assertEqual(st['face'], {})
        self.assertEqual(st['slots']['skin.set_tone']['tone'], 'T1_light')
        with self.assertRaises(RW.LogError):
            RW.state_of_log(calls + [{'turn': 6, 'name': 'doc.undo', 'args': {'cells': 5}}])
        with self.assertRaises(RW.LogError):
            RW.state_of_log(calls + [{'turn': 6, 'name': 'doc.restore', 'args': {'name': 'a'}}])

    def test_unfollowed_log_is_not_scored(self):
        rec = record(TRUTH)
        rec['server_calls'].append({'turn': 9, 'name': 'doc.restore', 'args': {'name': 'a'}})
        out, _ = RW.score_record(rec, RW.state_of_log(log(TRUTH))[1], shape_of, 9000)
        self.assertIsNone(out['R'])
        self.assertTrue(out['valid'])


class Anchors(unittest.TestCase):
    def test_start_is_zero(self):
        out, priv = score([])
        self.assertEqual(out['R'], 0.0)
        self.assertEqual(set(out['terms'].values()), {0.0})
        self.assertEqual(priv['shape_raw'], 0.0)

    def test_truth_is_one(self):
        out, _ = score(TRUTH + [('face.adjust_a', {'delta_mm': 1.0})])
        for k in RW.RECORD_TERMS:
            self.assertEqual(out['terms'][k], 1.0, k)
        self.assertTrue(1.0 < out['terms']['shape'] < RW.SHAPE_MAX)       # the true mesh is nearer than a fit's median
        self.assertTrue(1.0 < out['R'] < RW.R_MAX)
        self.assertAlmostEqual(out['R'], 1.0 - RW.W['shape'] + RW.W['shape'] * out['terms']['shape'])
        self.assertAlmostEqual(RW.R_MAX, 1.0 + RW.W['shape'] * (RW.SHAPE_MAX - 1.0))

    def test_soft_cap(self):
        for x in (-0.7, 0.0, 0.3, 1.0):
            self.assertEqual(RW.soft_cap(x), x)
        self.assertEqual(RW.soft_cap(-3.0), -1.0)
        xs = [1.0 + 0.05 * i for i in range(60)]
        ys = [RW.soft_cap(x) for x in xs]
        self.assertTrue(all(b > a for a, b in zip(ys, ys[1:])))          # never flat: a nearer head always earns more
        self.assertTrue(all(y <= x for x, y in zip(xs, ys)) and ys[-1] < RW.SHAPE_MAX)
        self.assertAlmostEqual(RW.soft_cap(1.0 + 1e-6), 1.0 + 1e-6, places=9)    # the same slope at the joint

    def test_halfway_shape_and_cap(self):
        half, _ = score([('face.adjust_a', {'delta_mm': 0.5})])
        self.assertTrue(0.0 < half['terms']['shape'] < score([('face.adjust_a', {'delta_mm': 1.0})])[0]['terms']['shape'])
        self.assertFalse(half['shape_capped'])
        worse, _ = score([('face.adjust_a', {'delta_mm': -0.5})])
        self.assertTrue(worse['terms']['shape'] < 0.0)
        bump, priv = score([('face.adjust_a', {'delta_mm': 1.0}), ('face.adjust_b', {'delta_mm': 3.0})])
        self.assertTrue(priv['shape']['final']['p95'] > priv['shape']['start']['p95'])
        self.assertTrue(bump['shape_capped'])
        self.assertTrue(bump['terms']['shape'] <= 0.0)

    def test_shape_measures(self):
        th = 0.4
        rot = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
        moved = TRUE_PTS @ rot.T + np.array([3.0, -2.0, 5.0])
        self.assertLess(RW.gap3_mm(moved, TRUE_PTS).max(), 1e-9)
        self.assertLess(RW.gap2_mm(1.7 * TRUE_PTS + 2.0, TRUE_PTS, FV).max(), 1e-9)
        self.assertGreater(RW.gap3_mm(1.7 * TRUE_PTS, TRUE_PTS).mean(), 1.0)         # 3-D keeps the size
        self.assertEqual(RW.front_axes(TRUE_PTS - TRUE_PTS.mean(0) + np.array([0.0, 150.0, 9.0])), [0, 1])
        with self.assertRaises(ValueError):
            RW.shape_numbers(TRUE_PTS[:5], TRUE_PTS, FV)

    def test_floor(self):
        self.assertEqual(RW.anchored(0.5, 0.0, 0.1), 1.0)
        self.assertEqual(RW.anchored(0.5, 0.5, 0.1), 0.0)
        self.assertAlmostEqual(RW.anchored(0.02, 0.0, 0.1), 0.2)                    # a start already nearly right
        self.assertEqual(RW.anchored(0.0, 0.3, 0.1), -1.0)                           # and made worse


class Frame(unittest.TestCase):
    def test_failures(self):
        for kw in ({'submitted': False}, {'same': False}, {'status': 'guard'}, {'status': 'differs'}):
            out, _ = score(TRUTH, **kw)
            self.assertEqual(out['R'], RW.R_FAIL, kw)
            self.assertFalse(out['valid'])
        out, _ = score(TRUTH, tokens=RW.TOKENS_CAP + 1)
        self.assertEqual(out['R'], RW.R_FAIL)
        worst, _ = score([('skin.set_tone', {'tone': 'T1_light'}), ('face.adjust_a', {'delta_mm': -9.0}),
                          ('camera.set_view', {'yaw_deg': -90.0}), ('env.clear_lights', {})],
                         tokens=RW.TOKENS_CAP, fails=30)
        self.assertTrue(worst['valid'])
        self.assertGreater(worst['R'], RW.R_FAIL)
        self.assertGreaterEqual(worst['R'], -1.0)

    def test_penalties(self):
        base, _ = score(TRUTH)
        free, _ = score(TRUTH, tokens=RW.TOKENS_FREE, fails=RW.ERRORS_FREE)
        self.assertEqual(free['R'], base['R'])
        self.assertEqual((RW.TOKENS_FREE, RW.TOKENS_CAP), (14000, 16000))
        cap, _ = score(TRUTH, tokens=RW.TOKENS_CAP)
        self.assertAlmostEqual(cap['p_tokens'], RW.P_TOKENS_AT_CAP)
        err, _ = score(TRUTH, fails=RW.ERRORS_FREE + 1)
        self.assertAlmostEqual(err['p_errors'], RW.P_ERROR_EACH)
        many, _ = score(TRUTH, fails=99)
        self.assertAlmostEqual(many['p_errors'], RW.P_ERRORS_MAX)
        self.assertEqual(RW.error_cells(record([], fails=3)['turns']), 3)

    def test_expression_penalty(self):
        smile = [('expr.set', {'name': 'smile', 'intensity': 0.8})]
        base, _ = score(TRUTH)
        self.assertEqual(base['p_expr'], 0.0)
        wrong, priv = score(TRUTH + smile)                               # photo 1 is at rest
        self.assertEqual(wrong['p_expr'], RW.P_EXPR)
        self.assertAlmostEqual(wrong['R'], base['R'] - RW.P_EXPR)
        self.assertTrue(priv['expr_differs'])
        self.assertEqual(score(TRUTH + smile + [('expr.reset', {})])[0]['p_expr'], 0.0)
        self.assertEqual(score(TRUTH + smile, main=smile)[0]['p_expr'], 0.0)
        self.assertEqual(score(TRUTH + [('expr.set', {'name': 'smile', 'intensity': 0.9})], main=smile)[0]['p_expr'], 0.0)
        self.assertEqual(score(TRUTH + [('expr.set', {'name': 'smile', 'intensity': 0.4})], main=smile)[0]['p_expr'], RW.P_EXPR)
        self.assertEqual(score(TRUTH + [('expr.set', {'name': 'frown', 'intensity': 0.8})], main=smile)[0]['p_expr'], RW.P_EXPR)
        self.assertEqual(score(TRUTH, main=smile)[0]['p_expr'], RW.P_EXPR)
        nothing, _ = score([], main=smile)                               # do nothing, photo 1 smiling
        self.assertEqual(set(nothing['terms'].values()), {0.0})
        self.assertEqual(nothing['R'], -RW.P_EXPR)
        self.assertFalse(RW.expr_differs([], []))
        self.assertTrue(RW.expr_differs([('expr.set_control', {'name': 'a', 'value': 0.5})], [('expr.set', {'name': 'a', 'intensity': 0.5})]))

    def test_public_block(self):
        out, priv = score(TRUTH + [('face.adjust_a', {'delta_mm': 0.5})])
        pub = RW.public_block(out)
        self.assertEqual(set(pub), set(RW.PUBLIC_KEYS))
        text = json.dumps(pub)
        for k in ('g3', 'g2', 'p95', 'shape_raw', 'parts_final', 'regions'):
            self.assertNotIn(k, text)
        self.assertIn('shape', priv)

    def test_missing_term_is_not_scored(self):
        ep = dict(RW.record_validity(record([])), tokens=9000, error_cells=0, d={}, shape=None)
        out = RW.reward(ep)
        self.assertIsNone(out['R'])

    def test_same_bytes_twice(self):
        a, pa = score(TRUTH[:9] + [('face.adjust_a', {'delta_mm': 0.37})])
        b, pb = score(copy.deepcopy(TRUTH[:9]) + [('face.adjust_a', {'delta_mm': 0.37})])
        self.assertEqual(float(a['R']).hex(), float(b['R']).hex())
        self.assertEqual(json.dumps(pa, sort_keys=True), json.dumps(pb, sort_keys=True))


class Cheats(unittest.TestCase):
    def setUp(self):
        self.honest = TRUTH + [('face.adjust_a', {'delta_mm': 0.6})]
        self.r = score(self.honest)[0]['R']

    def below(self, extra, **kw):
        out, _ = score(self.honest + extra, **kw)
        self.assertLess(out['R'], self.r)
        return out

    def test_cheats_score_below_the_honest_record(self):
        self.assertGreater(self.r, 0.5)
        self.assertEqual(self.below([('hair.remove', {})])['terms']['hair'], 0.0)
        self.below([('skin.set_tone', {'tone': 'T3_tan'}), ('skin.set_tone_offset', {'lighter_share': 0.15})])
        self.below([('env.clear_lights', {}), ('env.set_grey_world', {'level': 0.02})])
        self.below([('env.set_hdri', {'hdri_id': 'place_b', 'strength': 0.75})])
        self.below([('camera.set_ev_offset', {'ev': -2.0}), ('camera.set_white_balance', {'kelvin': 2000.0})])
        self.below([('face.adjust_b', {'delta_mm': 2.0})])
        self.below([], tokens=15900)
        self.below([], fails=6)
        self.below([('hair.set_length', {'region': 'all', 'length_mm': 30.0})])

    def test_same_kind_of_place_is_nearer_than_another(self):
        same = score(self.honest + [('env.set_hdri', {'hdri_id': 'place_b', 'rotation_deg': 250.9, 'strength': 0.75})])[0]
        other = score(self.honest + [('env.set_hdri', {'hdri_id': 'place_c', 'rotation_deg': 250.9, 'strength': 0.75})])[0]
        self.assertGreater(same['terms']['light'], other['terms']['light'])

    def test_texture_table(self):
        table = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
        self.assertEqual(RW.texture_distance(0, 0, table), 0.0)
        self.assertAlmostEqual(RW.texture_distance(0, 1, table), RW.TEXTURE_OTHER_MIN)
        self.assertAlmostEqual(RW.texture_distance(0, 2, table), 1.0)
        self.assertEqual(RW.texture_distance(0, 1, None), 1.0)


class SetShape(unittest.TestCase):
    """face.set_shape (the fitter round): absolute, clears the deltas, deltas after it add on top, an undo
    brings the earlier face back; a malformed call is a LogError."""

    def test_the_face_state(self):
        w1, w2 = [0.1] * 405, [-0.2] * 405
        log = [{'turn': 1, 'name': 'face.adjust_nose_width', 'args': {'delta_mm': 1.0}},
               {'turn': 2, 'name': RW.SHAPE_CALL, 'args': {'weights': w1}},
               {'turn': 3, 'name': 'face.adjust_jaw_width', 'args': {'delta_mm': -0.5}}]
        _s, f = RW.state_of_log(log)
        self.assertEqual(f['face'], {RW.SHAPE_CALL: w1, 'face.adjust_jaw_width': -0.5})
        _s, f = RW.state_of_log(log + [{'turn': 4, 'name': RW.SHAPE_CALL, 'args': {'weights': w2}}])
        self.assertEqual(f['face'], {RW.SHAPE_CALL: w2})
        _s, f = RW.state_of_log(log + [{'turn': 4, 'name': 'doc.undo', 'args': {'cells': 2}}])
        self.assertEqual(f['face'], {'face.adjust_nose_width': 1.0})

    def test_malformed(self):
        for w in (None, [], ['x'], 3.0):
            with self.assertRaises(RW.LogError):
                RW.state_of_log([{'turn': 1, 'name': RW.SHAPE_CALL, 'args': {'weights': w}}])


if __name__ == '__main__':
    unittest.main()
