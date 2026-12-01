"""runner/r3a_expr_shift.py: the exporter's lookup of how far a known pose moves the shown face-shape rows. Plain Python.

    python -I -B runner/tests/test_expr_shift.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import r3a_expr as X  # noqa: E402
import r3a_expr_shift as S  # noqa: E402


class Shift(unittest.TestCase):
    def test_the_table_covers_every_drawn_pose(self):
        self.assertGreaterEqual(S.SHIFT_PEOPLE, 4)
        for band in ('front', 'turned'):
            for name, _share in X.EXPR_SHARES:
                self.assertEqual({0.3, 0.6, 0.9} - set(S.SHIFT[band][name]), set(), name)
                self.assertTrue(all(len(v) == len(S.ROWS) for v in S.SHIFT[band][name].values()))
            for key in ('expr.open_jaw', 'expr.blink', 'gaze_yaw', 'gaze_up', 'gaze_down'):
                self.assertIn(key, S.SHIFT[band])

    def test_a_photo_at_rest_shifts_nothing(self):
        for calls in (None, [], [['expr.set', {'name': 'neutral', 'intensity': 1.0}]], [['expr.blink', {'amount': 0.0}]]):
            self.assertEqual(S.pose_shift(calls), {r: 0.0 for r in S.ROWS})
            self.assertEqual(S.dirty_rows(calls, S.ROWS), ())

    def test_lookup_is_linear_between_points_and_flat_after(self):
        t = S.SHIFT['front']['angry']
        got = S.pose_shift([['expr.set', {'name': 'angry', 'intensity': 0.6}]])
        self.assertEqual([round(100 * got[r], 6) for r in S.ROWS], [round(v, 6) for v in t[0.6]])
        half = S.pose_shift([['expr.set', {'name': 'angry', 'intensity': 0.15}]])
        self.assertAlmostEqual(100 * half['chin_height'], t[0.3][0] / 2)
        mid = S.pose_shift([['expr.set', {'name': 'angry', 'intensity': 0.45}]])
        self.assertAlmostEqual(100 * mid['chin_height'], (t[0.3][0] + t[0.6][0]) / 2)
        self.assertEqual(S.pose_shift([['expr.set', {'name': 'angry', 'intensity': 1.0}]]),
                         S.pose_shift([['expr.set', {'name': 'angry', 'intensity': 0.9}]]))

    def test_the_rule_drops_what_the_signal_misses(self):
        """A weak closed-mouth pose the picture cannot tell from rest: the rows it shifts over 5 % are named; rows the
        build did not use cost nothing; calls add up; the turned table serves over 25 degrees."""
        angry = [['expr.set', {'name': 'angry', 'intensity': 0.3}]]
        self.assertEqual(S.dirty_rows(angry, S.ROWS), S.ROWS)
        self.assertEqual(S.dirty_rows(angry, ()), ())
        squint = [['expr.set', {'name': 'squint', 'intensity': 0.3}]]
        self.assertEqual(S.dirty_rows(squint, S.ROWS), ())
        both = S.pose_shift(squint + [['expr.open_jaw', {'mm': 8.0}]])
        self.assertAlmostEqual(both['chin_height'], S.pose_shift(squint)['chin_height'] +
                               S.pose_shift([['expr.open_jaw', {'mm': 8.0}]])['chin_height'])
        self.assertEqual(S.pose_shift(angry, yaw_deg=33.0), S.pose_shift(angry, yaw_deg=-33.0))
        self.assertNotEqual(S.pose_shift(angry, yaw_deg=33.0), S.pose_shift(angry, yaw_deg=10.0))
        down = S.pose_shift([['expr.set_gaze', {'yaw_deg': 0.0, 'pitch_deg': -20.0}]])
        self.assertEqual([round(100 * down[r], 6) for r in S.ROWS], list(S.SHIFT['front']['gaze_down'][20]))

    def test_refusals(self):
        with self.assertRaises(S.ShiftError):
            S.pose_shift([['expr.turn_head', {'yaw_deg': 5.0}]])
        with self.assertRaises(S.ShiftError):
            S.pose_shift([['expr.set', {'name': 'grin', 'intensity': 0.5}]])
        with self.assertRaises(S.ShiftError):
            S.dirty_rows([], ('jaw_width',))

    def test_rows_are_the_shown_rows(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                        'scene_server', 'measure'))
        import expr_signal as XS
        self.assertEqual(set(S.ROWS), set(XS.MOUTH))


if __name__ == '__main__':
    unittest.main(verbosity=1)
