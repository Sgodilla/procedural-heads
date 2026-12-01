"""A1.1's venue split in p16_inputs (P16_VENUE): the box part (every case but the DiffLocks ones) and the laptop part
(the DiffLocks cases only) are disjoint and together give every case; unset keeps every case. chargen P16.

  python -I -B scene_server/tests/test_p16_venue.py -v      (from the repo root; reads the F5 traces and the L2 names)
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)                 # testneeds, when the file is run directly
import p16_inputs as IN  # noqa: E402
from testneeds import needs_file  # noqa: E402

# What the case lists read: the F5 faces' cases come from their saved M0 gate traces (A.json); the D6 and dev faces
# are drawn from the v2.1 library's L2 identity folder; the DL16 cases list styles2.json's DiffLocks styles.
needs_traces = needs_file(tuple(os.path.join(IN.GATE, f, 'A.json') for f in sorted(IN.F5)),
                          'the M0 gate traces of the five F5 faces')
needs_pool = needs_file(os.path.join(IN.V21, 'identities', 'L2'), 'the MetaHuman library')
needs_styles = needs_file('mh_hair2/styles2.json', 'the stored hair-style table',
                          'write your own in that format, see mh_hair2/mh_run.py')


def faces():
    return sorted(IN.F5) + list(IN.d6_ids()) + ['mh01'] + list(IN.dev_ids())


class Venue(unittest.TestCase):
    def setUp(self):
        self._env = os.environ.pop('P16_VENUE', None)

    def tearDown(self):
        os.environ.pop('P16_VENUE', None)
        if self._env is not None:
            os.environ['P16_VENUE'] = self._env

    def parts(self, fn):
        allc = [c[0] for f in faces() for c in fn(f, None)]
        return allc, [c[0] for f in faces() for c in fn(f, 'box')], [c[0] for f in faces() for c in fn(f, 'dl')]

    @needs_traces
    @needs_pool
    def test_parts_are_disjoint_and_cover_every_case(self):
        for fn in (IN.hair_cases, IN.lash_cases, IN.r3_lash_cases):
            allc, box, dl = self.parts(fn)
            self.assertEqual(sorted(box + dl), sorted(allc), fn.__name__)
            self.assertFalse(set(box) & set(dl), fn.__name__)
            self.assertTrue(all(IN.is_difflocks_case(c) for c in dl), fn.__name__)
            self.assertFalse(any(IN.is_difflocks_case(c) for c in box), fn.__name__)

    @needs_traces
    @needs_pool
    def test_unset_keeps_the_old_lists(self):
        self.assertEqual(IN.hair_cases('p001'), IN.hair_cases_all('p001'))
        self.assertEqual(IN.lash_cases('p021'), IN.lash_cases_all('p021'))
        n_hair = sum(len(IN.hair_cases(f)) for f in sorted(IN.F5) + list(IN.d6_ids()))
        n_lash = sum(len(IN.r3_lash_cases(f)) for f in sorted(IN.F5) + list(IN.d6_ids()))
        self.assertEqual((n_hair, n_lash), (114, 38))          # 3e1 section 2.3: R3 114 hair, 38 lash

    @needs_traces
    @needs_pool
    def test_dl_part_is_the_four_f5_traces(self):
        dl = [c[0] for f in sorted(IN.F5) + list(IN.d6_ids()) for c in IN.hair_cases(f, 'dl')]
        self.assertEqual(sorted(dl), ['p001/trace_mid_wavy', 'p021/trace_mid_wavy', 'p108/trace_short_wavy_b',
                                      'p112/trace_short_wavy_b'])
        self.assertEqual([c for f in faces() for c in IN.lash_cases(f, 'dl')], [])

    @needs_traces
    def test_r4_by_venue(self):
        for f in sorted(IN.F5):
            h, l = IN.r4_cases(f, None)
            hb, lb = IN.r4_cases(f, 'box')
            hd, ld = IN.r4_cases(f, 'dl')
            self.assertEqual(sorted(c[0] for c in hb + hd), sorted(c[0] for c in h))
            self.assertEqual((lb, ld), (l, []))
            self.assertEqual(len(hd), 0 if f == 'p163' else 1)
        self.assertEqual(sum(len(p) for f in sorted(IN.F5) for p in IN.r4_cases(f, None)), 10)

    @needs_traces
    @needs_styles
    def test_environment_is_read(self):
        os.environ['P16_VENUE'] = 'box'
        self.assertEqual(IN.hair_cases('p001'), IN.hair_cases('p001', 'box'))
        self.assertEqual(len(IN.hair_cases('p001')), 10)
        os.environ['P16_VENUE'] = 'dl'
        self.assertEqual([c[0] for c in IN.hair_cases('p001')], ['p001/trace_mid_wavy'])
        self.assertEqual(IN.r3_lash_cases('p001'), [])
        self.assertEqual(len(IN.dl16_cases('mh01')), 16)
        os.environ['P16_VENUE'] = 'box'
        self.assertEqual(IN.dl16_cases('mh01'), [])
        os.environ['P16_VENUE'] = ''
        self.assertEqual(IN.hair_cases('p001'), IN.hair_cases_all('p001'))

    @needs_traces
    def test_other_values_are_refused(self):
        for bad in ('laptop', 'BOX', 'all'):
            os.environ['P16_VENUE'] = bad
            with self.assertRaises(ValueError):
                IN.hair_cases('p001')

    def test_the_venue_check_refuses_other_values(self):
        """The refusal at its source, with no data: every case list keeps a case through in_venue, which reads
        P16_VENUE through venue()."""
        for bad in ('laptop', 'BOX', 'all'):
            os.environ['P16_VENUE'] = bad
            with self.assertRaises(ValueError):
                IN.venue()
            with self.assertRaises(ValueError):
                IN.in_venue('p001/afro_4b')
        os.environ['P16_VENUE'] = 'dl'
        self.assertEqual((IN.venue(), IN.in_venue('p001/afro_4b'), IN.in_venue('p001/trace_mid_wavy')),
                         ('dl', False, True))
        os.environ['P16_VENUE'] = ''
        self.assertIsNone(IN.venue())
        self.assertTrue(IN.in_venue('p001/afro_4b') and IN.in_venue('p001/trace_mid_wavy'))


if __name__ == '__main__':
    sys.exit(0 if unittest.main(exit=False).result.wasSuccessful() else 1)
