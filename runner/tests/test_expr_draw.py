"""The expression draw, pure: runner/r3a_expr.py expr_rows, expr_draw, expr_shot, with_expression and
runner/r3a_expr_block.py block_of. No data, no Blender.

    cd procedural-heads && nice -n 19 <the lfm3-probe venv>/bin/python -I -B runner/tests/test_expr_draw.py
"""
import collections
import copy
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import r3a_expr_block as XBK  # noqa: E402
import r3a_expr as T  # noqa: E402    (T.TargetError is r3a_target's)


def shot(key, ref, name):
    return {'shot': key, 'ref': ref, 'pilot_name': name, 'view': 'front', 'tier': 'P2', 'expression': 'neutral',
            'mask_source': 'none', 'h3': {'zone': 'clear', 'margin_deg': 40.0},
            'slots': {'camera.set_view': {'yaw_deg': 0.0, 'pitch_deg': 0.0, 'roll_deg': 0.0}}}


def record(pid='dev40001', seed=9540001):
    return {'person_id': pid, 'seed': seed,
            'shots': [shot('s1', 'ref1', 's1_front_neutral_soft'), shot('s4', 'ref2', 's4_profile_neutral_top'),
                      shot('s5', 'ref3', 's5_close_neutral_soft')]}


class Rows(unittest.TestCase):
    def test_a_neutral_shot_has_no_rows(self):
        self.assertEqual(T.expr_rows(shot('s1', 'ref1', 'x_neutral_y')), [])
        with self.assertRaises(T.TargetError):
            T.expr_rows(dict(shot('s1', 'ref1', 'x'), expr={'calls': []}))

    def test_an_expression_shot_carries_its_calls(self):
        s = T.expr_shot(shot('s4', 'ref2', 's4_profile_neutral_top'), 'laugh', 0.6)
        self.assertEqual(T.expr_rows(s), [{'name': 'expr.set', 'args': {'name': 'laugh', 'intensity': 0.6}}])
        self.assertEqual((s['expression'], s['pilot_name']), ('laugh', 's4_profile_laugh_top'))
        old = dict(s, expr={'calls': [['expr.set_preset', {'name': 'laugh', 'intensity': 0.6}]]})    # the first block's
        self.assertEqual(T.expr_rows(old)[0]['name'], 'expr.set_preset')
        for bad in (dict(s, expr=None), dict(s, expr={'calls': s['expr']['calls'] + old['expr']['calls']}), dict(s, expr={'calls': [['expr.turn_head', {'yaw_deg': 5.0}]]}),
                    dict(s, expr={'calls': s['expr']['calls'] * 2}), dict(s, expression=None)):
            with self.assertRaises(T.TargetError):
                T.expr_rows(bad)

    def test_expr_shot_refusals(self):
        n = shot('s4', 'ref2', 's4_profile_neutral_top')
        for name, k in (('grin', 0.5), ('smile', 0.0), ('smile', 1.2)):
            with self.assertRaises(T.TargetError):
                T.expr_shot(n, name, k)
        with self.assertRaises(T.TargetError):
            T.expr_shot(T.expr_shot(n, 'sad', 0.5), 'smile', 0.5)


class Draw(unittest.TestCase):
    def test_the_draw_is_the_seeds(self):
        self.assertEqual(T.expr_draw(9540001, 'dev40001'), T.expr_draw(9540001, 'dev40001'))
        got = collections.Counter(T.expr_draw(9500000 + i, f'dev{40000 + i}') for i in range(3000))
        names = collections.Counter(n for (n, _k), c in got.items() for _ in range(c))
        self.assertEqual(set(names), {n for n, _ in T.EXPR_SHARES})
        for n, share in T.EXPR_SHARES:
            self.assertLess(abs(names[n] / 3000.0 - share), 0.03, n)
        self.assertEqual({k for _n, k in got}, set(T.EXPR_STRENGTHS))
        for n, cap in T.EXPR_CAPS.items():
            self.assertEqual({k for m, k in got if m == n}, {k for k in T.EXPR_STRENGTHS if k <= cap})
        self.assertAlmostEqual(sum(s for _, s in T.EXPR_SHARES), 1.0)

    def test_the_main_photo_stays_neutral(self):
        rec = record()
        before = copy.deepcopy(rec)
        out = T.with_expression(rec)
        self.assertEqual(rec, before)                          # the stored record is not changed
        name, k = T.expr_draw(rec['seed'], rec['person_id'])
        self.assertEqual(out['shots'][0], rec['shots'][0])
        self.assertEqual([s['expression'] for s in out['shots']], ['neutral', name, name])
        self.assertEqual([s['ref'] for s in out['shots']], ['ref1', 'ref2', 'ref3'])
        for s in out['shots'][1:]:
            self.assertEqual(T.expr_rows(s), [{'name': 'expr.set', 'args': {'name': name, 'intensity': k}}])
        self.assertEqual(out['expr_draw'], {'version': T.EXPR_DRAW_VERSION, 'name': name, 'intensity': k})

    def test_a_record_without_a_neutral_main_photo_is_refused(self):
        rec = record()
        rec['shots'] = rec['shots'][1:]
        with self.assertRaises(T.TargetError):
            T.with_expression(rec)


class Block(unittest.TestCase):
    def test_a_read_block_is_every_expression_on_the_main_camera(self):
        rec = record()
        blk = XBK.block_of(rec)
        self.assertEqual([n for n, _ in blk], ['neutral'] + [n for n, _ in T.EXPR_SHARES])
        self.assertTrue(all(k in T.EXPR_STRENGTHS and k <= T.EXPR_CAPS.get(n, 1.0) for n, k in blk[1:]))
        out = T.with_expression(rec, block=blk)
        self.assertEqual([s['ref'] for s in out['shots']], [f'ref{i + 1}' for i in range(13)])
        self.assertEqual(out['shots'][0], rec['shots'][0])               # the noise floor: the main photo as it is
        self.assertEqual(T.expr_rows(out['shots'][0]), [])
        self.assertEqual({s['shot'] for s in out['shots']}, {'s1'})
        self.assertEqual([s['expression'] for s in out['shots']], [n for n, _ in blk])
        self.assertTrue(all(s['slots'] == rec['shots'][0]['slots'] for s in out['shots']))
        with self.assertRaises(T.TargetError):
            T.with_expression(rec, block=[])

    def test_a_dial_block_is_every_dial_on_the_main_camera(self):
        rec = record()
        blk = XBK.dial_block()
        self.assertEqual([n for n, _ in blk], ['neutral'] + [n for n, _ in T.DIAL_BLOCK])
        out = T.with_expression(rec, block=blk)
        self.assertEqual(out['shots'][0], rec['shots'][0])
        self.assertEqual([s['ref'] for s in out['shots']], [f'ref{i + 1}' for i in range(len(blk))])
        self.assertEqual([s['expression'] for s in out['shots']], [n for n, _ in blk])
        self.assertTrue(all(s['slots'] == rec['shots'][0]['slots'] for s in out['shots']))
        for s, (label, calls) in zip(out['shots'][1:], T.DIAL_BLOCK):
            rows = T.expr_rows(s)                              # what the renderer sends: dial calls only
            self.assertEqual([(r['name'], r['args']) for r in rows], [(n, dict(kw)) for n, kw in calls], label)
            self.assertTrue(all(r['name'] in T.DIAL_CALLS for r in rows))
        self.assertEqual(len({s['pilot_name'] for s in out['shots']}), len(blk))
        n = shot('s1', 'ref1', 's1_front_neutral_soft')
        for label, calls in (('smile', T.DIAL_BLOCK[0][1]), ('neutral', T.DIAL_BLOCK[0][1]), ('x', ()),
                             ('x', (('expr.set', {'name': 'smile', 'intensity': 0.5}),)),
                             ('x', T.DIAL_BLOCK[0][1] * 2)):
            with self.assertRaises(T.TargetError):
                T.dial_shot(n, label, calls)


class Poses(unittest.TestCase):
    def test_any_photo_takes_a_pose_the_main_one_too(self):
        rec = record()
        before = copy.deepcopy(rec)
        out = T.with_poses(rec, {'ref1': [('expr.set', {'name': 'smile_teeth', 'intensity': 0.6}),
                                          ('expr.set_gaze', {'yaw_deg': 15, 'pitch_deg': 0.0})],
                                 'ref3': ('eyes_low', [('expr.blink', {'amount': 0.25})])})
        self.assertEqual(rec, before)
        self.assertEqual([s['expression'] for s in out['shots']], ['smile_teeth', 'neutral', 'eyes_low'])
        self.assertEqual(out['shots'][1], rec['shots'][1])
        self.assertEqual([(r['name'], r['args']) for r in T.expr_rows(out['shots'][0])],
                         [('expr.set', {'name': 'smile_teeth', 'intensity': 0.6}),
                          ('expr.set_gaze', {'yaw_deg': 15.0, 'pitch_deg': 0.0})])
        self.assertEqual(T.expr_rows(out['shots'][2]), [{'name': 'expr.blink', 'args': {'amount': 0.25}}])
        self.assertEqual(out['shots'][0]['slots'], rec['shots'][0]['slots'])          # its own camera and light
        self.assertEqual(sorted(out['expr_draw']['poses']), ['ref1', 'ref3'])

    def test_pose_refusals(self):
        n = shot('s1', 'ref1', 's1_front_neutral_soft')
        for calls, label in (([], None), ([('expr.blink', {'amount': 0.5})], None), ([('expr.blink', {'amount': 0.5})], 'smile'),
                             ([('expr.set', {'name': 'grin', 'intensity': 0.5})], None),
                             ([('expr.set', {'name': 'smile', 'intensity': 0.0})], None),
                             ([('expr.set_preset', {'name': 'smile', 'intensity': 0.5})], None),
                             ([('expr.blink', {'amount': 0.5}), ('expr.blink', {'amount': 0.2})], 'x'),
                             ([('expr.turn_head', {'yaw_deg': 5.0})], 'x')):
            with self.assertRaises(T.TargetError):
                T.pose_shot(n, calls, label)
        with self.assertRaises(T.TargetError):
            T.pose_shot(T.expr_shot(n, 'sad', 0.5), [('expr.blink', {'amount': 0.5})], 'x')
        with self.assertRaises(T.TargetError):
            T.with_poses(record(), {'ref9': [('expr.blink', {'amount': 0.5})]})


if __name__ == '__main__':
    unittest.main(verbosity=1)
