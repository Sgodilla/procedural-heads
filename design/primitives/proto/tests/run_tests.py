"""Run the prototype's regression tests.

    nice -n 19 ~/venvs/chargen-model/bin/python -I -B proto/tests/run_tests.py [-k SUBSTR] [--json OUT]

PROTO_DIR (environment) selects the prototype under test (default: this file's proto directory); the mutation runner
uses it to test planted-bug copies. Session directories go under CHARGEN_SESSION_BASE (default: a new temp dir).
The suite runs as a laptop harness: CHARGEN_LAPTOP=1 is set here, before any test imports sandbox (S66: without it
sandbox.py treats the process as a rented box with the one-episode lock). The box tests patch the mode or run
`sandbox.py --self-test` in a subprocess with their own environment.
Exit status 0 when every test passes (skips allowed)."""
import argparse
import json
import os
import sys
import time
import unittest

os.environ['CHARGEN_LAPTOP'] = '1'          # S66: a laptop entry point opts out of the box rule, exactly "1"
TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)
sys.dont_write_bytecode = True


def iter_tests(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from iter_tests(t)
        else:
            yield t


class Result(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rows, self._t0 = [], 0.0

    def startTest(self, test):
        self._t0 = time.monotonic()
        super().startTest(test)

    def _row(self, test, status, detail=''):
        self.rows.append({'test': test.id(), 'status': status, 'seconds': round(time.monotonic() - self._t0, 2),
                          'detail': detail[-1500:]})

    def addSuccess(self, test):
        super().addSuccess(test)
        self._row(test, 'ok')

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._row(test, 'FAIL', self._exc_info_to_string(err, test))

    def addError(self, test, err):
        super().addError(test, err)
        self._row(test, 'ERROR', self._exc_info_to_string(err, test))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._row(test, 'skip', reason)

    def addSubTest(self, test, subtest, err):
        """A failed subTest gets its own FAIL or ERROR row (AW13 item 9, ruling 5 of 15 Nov). Without it a failed
        subTest left no row: its test then gets neither addSuccess nor addFailure, so the run said "failed": 0 and
        exited 0. A passing subTest adds no row (its test's own row follows)."""
        super().addSubTest(test, subtest, err)
        if err is not None:
            self._row(subtest, 'FAIL' if issubclass(err[0], test.failureException) else 'ERROR',
                      self._exc_info_to_string(err, test))

    def addUnexpectedSuccess(self, test):
        """An @expectedFailure test that passes fails the run, as unittest's wasSuccessful() says."""
        super().addUnexpectedSuccess(test)
        self._row(test, 'FAIL', 'unexpected success (the test is marked @expectedFailure)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-k', action='append', default=[], help='run tests whose id contains this (repeatable)')
    ap.add_argument('--json', help='write per-test results here')
    ap.add_argument('-q', action='store_true', help='quiet: summary only')
    args = ap.parse_args()
    loader = unittest.TestLoader()
    suite = loader.discover(TESTS, pattern='test_*.py', top_level_dir=TESTS)
    tests = list(iter_tests(suite))
    if args.k:
        tests = [t for t in tests if any(k in t.id() for k in args.k)]
    stream = open(os.devnull, 'w') if args.q else sys.stderr
    runner = unittest.TextTestRunner(stream=stream, verbosity=0 if args.q else 2, resultclass=Result)
    t0 = time.monotonic()
    res = runner.run(unittest.TestSuite(tests))
    rows = res.rows
    bad = [r for r in rows if r['status'] in ('FAIL', 'ERROR')]
    summary = {'proto': os.environ.get('PROTO_DIR') or os.path.dirname(TESTS), 'tests': len(rows),
               'passed': sum(r['status'] == 'ok' for r in rows), 'failed': len(bad),
               'skipped': sum(r['status'] == 'skip' for r in rows), 'seconds': round(time.monotonic() - t0, 1)}
    if args.json:
        with open(args.json, 'w') as f:
            json.dump({'summary': summary, 'rows': rows}, f, indent=1)
    print(json.dumps(summary))
    for r in bad:
        print(f"{r['status']} {r['test']}\n{r['detail'][-800:]}")
    if not bad and not res.wasSuccessful():          # an outcome with no row of its own still fails the run
        print('FAIL: unittest reports an unsuccessful run that has no FAIL or ERROR row')
    sys.exit(1 if bad or not res.wasSuccessful() else 0)


if __name__ == '__main__':
    main()
