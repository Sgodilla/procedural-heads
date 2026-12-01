"""A short run of fuzz_server.py's in-process parts as a regression test (rules review 1 P3/P4, SPEC D9): one long
session that is never reset, then short sessions that each end in submit() (some with a cell still open). Every fuzz
property P1-P9 must hold. The full run (100,000+ calls, wire garbage, calls through the kernel) is fuzz_server.py."""
import random
import unittest

from common import PROTO  # noqa: F401  (puts the prototype under test on sys.path first)

import fuzz_server as F


class FuzzSmoke(unittest.TestCase):
    def test_long_session_then_submits(self):
        st = F.Stats()
        rng = random.Random(20261111)
        long = F.part_long(3000, rng, st)
        F.part_sessions(4, rng, st)
        found = {k: v[:3] for k, v in st.found.items() if v}
        self.assertEqual(found, {})
        self.assertGreaterEqual(long['calls'], 3000)
        self.assertGreaterEqual(st.n['submits'], 5)
        self.assertGreater(st.n['failed_cells'], 20)
        self.assertGreater(st.n['refused'], 100)
        self.assertGreater(st.n['outside_calls'], 0)


if __name__ == '__main__':
    unittest.main()
