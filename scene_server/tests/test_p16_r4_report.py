"""Amendment A3's R4 G3 report (p16_rules.worst_root through compare(fixed_um=...)): the root that moved most, its
movement over delta_hat and its first-order amplification. Report only: G3's pass never depends on it. chargen P16.

  python -I -B scene_server/tests/test_p16_r4_report.py -v      (from the repo root; numpy only, synthetic data)
"""
import importlib.util
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('p16_rules_t', os.path.join(HERE, 'p16_rules.py'))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
UM = 1.0e-6


def group(root_moves_um, pts_per=3, ids=None):
    """A base and a perturbed group: strand i's root moves by root_moves_um[i] along x, its other points stay."""
    S = len(root_moves_um)
    counts = np.full(S, pts_per, np.int64)
    P = np.zeros((S * pts_per, 3), np.float64)
    P[:, 0] = np.arange(S * pts_per) * 1e-3
    P[:, 2] = 0.1
    Q = P.copy()
    st = np.arange(S) * pts_per
    Q[st, 0] += np.asarray(root_moves_um, np.float64) * UM
    ids = np.arange(100, 100 + S, dtype=np.int64) if ids is None else np.asarray(ids, np.int64)
    tri = np.arange(S, dtype=np.int64)
    bary = np.tile(np.array([[0.2, 0.3, 0.5]], np.float32), (S, 1))
    mk = lambda pts: {'pts': pts, 'counts': counts, 'ids': ids, 'r_tri': tri, 'r_bary': bary}  # noqa: E731
    return mk(P), mk(Q)


def terms(factor, factor_base):
    f, fb = np.asarray(factor, np.float64), np.asarray(factor_base, np.float64)
    return {'factor': f, 'factor_base': fb, 'anchored': np.ones(len(f), bool), 'B': 2.0 * UM * f}


class WorstRoot(unittest.TestCase):
    def g3(self, moves, t=None, dh=0.5 * UM, ids=None):
        b, p = group(moves, ids=ids)
        return R.compare('main', b, p, t, dh, fixed_um=1.0)

    def test_pass_case_reports_the_largest_root(self):
        rec = self.g3([0.2, 0.9, 0.4], terms([1.5, 12.0, 2.0], [1.6, 12.5, 2.1]))
        self.assertTrue(rec['pass'])
        w = rec['g3']['worst_root']
        self.assertEqual(w['strand_id'], 101)
        self.assertAlmostEqual(w['um'], 0.9, places=3)
        self.assertAlmostEqual(w['over_delta_hat'], 1.8, places=3)
        self.assertEqual(w['roots_over_bar'], 0)
        self.assertEqual((w['factor_ref'], w['factor_base'], w['anchored']), (12.0, 12.5, True))

    def test_fail_case_counts_roots_over_the_bar(self):
        rec = self.g3([1.1, 0.3, 1.05, 0.99], terms([16.3, 1.0, 9.0, 3.0], [16.0, 1.0, 9.5, 3.0]))
        self.assertFalse(rec['pass'])
        self.assertFalse(rec['g3']['pass'])
        w = rec['g3']['worst_root']
        self.assertEqual((w['strand_id'], w['roots_over_bar'], w['factor_ref'], w['factor_base']), (100, 2, 16.3, 16.0))
        self.assertAlmostEqual(rec['g3']['max_um'], 1.1, places=3)

    def test_pass_never_depends_on_the_report(self):
        for moves in ([0.2, 0.9], [1.2, 0.1], [1.0, 1.0]):
            with_t = self.g3(moves, terms([2.0, 3.0], [2.0, 3.0]))
            without = self.g3(moves, None)
            broken = self.g3(moves, terms([2.0], [2.0]))
            self.assertEqual(with_t['pass'], without['pass'])
            self.assertEqual(with_t['pass'], broken['pass'])
            self.assertEqual(with_t['g3']['max_um'], broken['g3']['max_um'])

    def test_no_terms_gives_no_factor(self):
        w = self.g3([0.2, 0.5], None)['g3']['worst_root']
        self.assertEqual(w['strand_id'], 101)
        self.assertNotIn('factor_ref', w)

    def test_mismatched_terms_are_not_measured(self):
        w = self.g3([0.2, 0.5], terms([2.0, 3.0, 4.0], [2.0, 3.0, 4.0]))['g3']['worst_root']
        self.assertEqual(list(w), ['not_measured'])
        self.assertIn('3 root terms for 2 roots', w['not_measured'])

    def test_id_follows_the_strand_not_the_position(self):
        w = self.g3([0.1, 0.7, 0.3], None, ids=[7, 3, 5])['g3']['worst_root']
        self.assertEqual(w['strand_id'], 3)

    def test_a_root_at_the_bar_is_not_over_it(self):
        w = R.worst_root(np.array([1.0 * UM, 0.5 * UM, 1.0000001 * UM]), None, np.array([1, 2, 3]), 0.5 * UM, 1.0)
        self.assertEqual((w['strand_id'], w['roots_over_bar']), (3, 1))
        w = R.worst_root(np.array([1.0 * UM, 0.5 * UM]), None, np.array([1, 2]), 0.5 * UM, 1.0)
        self.assertEqual((w['strand_id'], w['roots_over_bar']), (1, 0))

    def test_anchored_is_the_worst_roots_own(self):
        t = terms([2.0, 3.0], [2.0, 3.0])
        t['anchored'] = np.array([True, False])
        self.assertFalse(self.g3([0.2, 0.5], t)['g3']['worst_root']['anchored'])
        self.assertTrue(self.g3([0.6, 0.5], t)['g3']['worst_root']['anchored'])

    def test_zero_delta_hat_and_empty_group(self):
        self.assertIsNone(self.g3([0.0, 0.0], None, dh=0.0)['g3']['worst_root']['over_delta_hat'])
        self.assertIsNone(R.worst_root(np.zeros(0), None, np.zeros(0, np.int64), 0.5 * UM, 1.0))

    def test_failed_a_has_no_g3(self):
        b, p = group([0.1, 0.2])
        p = dict(p, ids=np.array([100, 999], np.int64))
        rec = R.compare('main', b, p, None, 0.5 * UM, fixed_um=1.0)
        self.assertFalse(rec['pass'])
        self.assertNotIn('g3', rec)


if __name__ == '__main__':
    sys.exit(0 if unittest.main(exit=False).result.wasSuccessful() else 1)
