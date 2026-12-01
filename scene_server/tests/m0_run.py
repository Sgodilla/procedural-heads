"""Run the scene server's M0 tests.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m0_run.py \
        [-k SUBSTR] [--blender] [--json OUT]

Plain-Python files: m0_wire_test, m0_cache_digest_test, m0_face_test, m0_refusal_test, m0_peer_test. --blender adds
m0_worker_test (sets M0_BLENDER=1; laptop rules: one Blender at a time, -t 2, nice 19, MemAvailable >= 6 GB; its
steps skip when the slot is busy). The proto suite runs separately (proto/tests/run_tests.py). Exit status 0 when
every test passes (skips allowed).
"""
import argparse
import json
import os
import sys
import time
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)
sys.dont_write_bytecode = True
PLAIN = ('m0_wire_test', 'm0_cache_digest_test', 'm0_face_test', 'm0_refusal_test', 'm0_peer_test')


def iter_tests(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from iter_tests(t)
        else:
            yield t


def main(argv=None):
    ap = argparse.ArgumentParser(prog='m0_run.py')
    ap.add_argument('-k', default=None)
    ap.add_argument('--blender', action='store_true')
    ap.add_argument('--json', default=None)
    a = ap.parse_args(argv)
    if a.blender:
        os.environ['M0_BLENDER'] = '1'
    import m0_common  # noqa: F401  (environment and paths first)
    names = list(PLAIN) + (['m0_worker_test'] if a.blender else [])
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for n in names:
        for t in iter_tests(loader.loadTestsFromName(n)):
            if a.k is None or a.k in t.id():
                suite.addTest(t)
    t0 = time.time()
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    out = {'tests': res.testsRun, 'passed': res.testsRun - len(res.failures) - len(res.errors) - len(res.skipped),
           'failed': len(res.failures) + len(res.errors), 'skipped': len(res.skipped),
           'seconds': round(time.time() - t0, 1), 'files': names}
    print(json.dumps(out))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(out, f, indent=1)
    return 0 if res.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
