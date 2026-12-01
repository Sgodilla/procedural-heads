"""The expression term at submit, pure: runner/submit.py expr_part on stand-in episodes.

    cd procedural-heads && nice -n 19 <the lfm3-probe venv>/bin/python -I -B runner/tests/test_expr_submit.py
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import submit as S  # noqa: E402


def pose(name, k):
    return {'name': name, 'strength': k, 'jaw': 0.0, 'blink': 0.0, 'gaze_yaw_deg': 0.0, 'gaze_pitch_deg': 0.0}


class Backend:
    def __init__(self, got, wants):
        self._got = got
        self._refs = [{'image_id': f'ref{i + 1}', 'shot': {'expression': None if w is None else {'pose': w}}}
                      for i, w in enumerate(wants)]

    def expr_pose(self):
        return self._got


class Ep:
    def __init__(self, got, wants):
        self.backend = Backend(got, wants)


class Term(unittest.TestCase):
    def test_no_expression_no_term(self):
        self.assertIsNone(S.expr_part(Ep(None, [None, None])))
        e = Ep(None, [None])
        del e.backend.__class__.expr_pose                          # a backend that builds no expressions
        try:
            self.assertIsNone(S.expr_part(e))
        finally:
            Backend.expr_pose = lambda self: self._got

    def test_the_photos_expression_against_the_builds(self):
        want = pose('smile', 0.6)
        self.assertEqual(S.expr_part(Ep(pose('smile', 0.5), [None, want, want])),
                         {'want': want, 'got': pose('smile', 0.5), 'same_name': True, 'd_strength': -0.1})
        r = S.expr_part(Ep(pose('sad', 0.6), [None, want]))
        self.assertEqual((r['same_name'], r['d_strength']), (False, None))
        r = S.expr_part(Ep(None, [None, want]))                    # the build left the face neutral
        self.assertEqual((r['got'], r['same_name'], r['d_strength']), (None, None, None))
        r = S.expr_part(Ep(pose('smile', 0.5), [None, None]))      # an expression nobody asked for
        self.assertEqual((r['want'], r['same_name']), (None, None))

    def test_the_main_photo_is_not_read(self):
        self.assertIsNone(S.expr_part(Ep(None, [pose('smile', 0.6), None])))


if __name__ == '__main__':
    unittest.main(verbosity=1)
