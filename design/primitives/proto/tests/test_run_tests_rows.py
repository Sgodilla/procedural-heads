"""run_tests.py's rows and exit status (AW13 item 9; ruling 5 of 15 Nov 2026: a must for P1).

Before the fix, Result had no addSubTest: a failed subTest left no row, its test got neither addSuccess nor
addFailure, and the run printed "failed": 0 and exited 0. Each case here copies run_tests.py into a fresh temp folder
next to one small test module, runs the copy in its own process and reads its --json rows and exit status.

    nice -n 19 <the pinned venv python> -I -B proto/tests/run_tests.py -k test_run_tests_rows
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, 'run_tests.py')

SUB_FAIL = '''
import unittest

class T(unittest.TestCase):
    def test_sub(self):
        for i in range(3):
            with self.subTest(i=i):
                self.assertNotEqual(i, 1)
'''
SUB_ERROR = '''
import unittest

class T(unittest.TestCase):
    def test_sub(self):
        for i in range(2):
            with self.subTest(i=i):
                if i == 1:
                    raise ValueError('planted')
'''
SUB_PASS = '''
import unittest

class T(unittest.TestCase):
    def test_sub(self):
        for i in range(3):
            with self.subTest(i=i):
                self.assertGreaterEqual(i, 0)
'''
XPASS = '''
import unittest

class T(unittest.TestCase):
    @unittest.expectedFailure
    def test_marked(self):
        pass
'''
NO_ROW = '''
import unittest

class T(unittest.TestCase):
    def test_hidden(self):
        # an unsuccessful outcome that reaches the result without any add* call of the runner's Result
        self._outcome.result.failures.append((self, 'planted: no row'))
'''


class RunnerRows(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix='p1_run_tests_'))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def under(self, p):
        p = os.path.realpath(p)
        self.assertTrue(p.startswith(self.tmp + os.sep), p)          # hygiene: every path is in this test's temp dir
        return p

    def run_copy(self, source):
        d = self.under(os.path.join(self.tmp, 'tests'))
        os.makedirs(d)
        shutil.copy(RUNNER, self.under(os.path.join(d, 'run_tests.py')))
        with open(self.under(os.path.join(d, 'test_planted.py')), 'w') as f:
            f.write(textwrap.dedent(source))
        out = self.under(os.path.join(self.tmp, 'rows.json'))
        env = {k: v for k, v in os.environ.items() if not k.startswith('CHARGEN_') and k != 'PROTO_DIR'}
        p = subprocess.run([sys.executable, '-I', '-B', os.path.join(d, 'run_tests.py'), '-q', '--json', out],
                           cwd=self.tmp, env=env, capture_output=True, text=True, timeout=120)
        with open(out) as f:
            res = json.load(f)
        u = subprocess.run([sys.executable, '-I', '-B', '-m', 'unittest', 'discover', '-s', d, '-t', d, '-p',
                            'test_planted.py'], cwd=self.tmp, env=env, capture_output=True, text=True, timeout=120)
        self.unittest_said = (u.returncode, u.stderr.strip().splitlines()[-1])     # the cross-check: unittest's runner
        return p, res

    def test_a_failing_subtest_gives_a_fail_row_and_a_nonzero_exit(self):
        p, res = self.run_copy(SUB_FAIL)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertEqual(res['summary']['failed'], 1, res)
        self.assertEqual([(r['status'], r['test']) for r in res['rows']],
                         [('FAIL', 'test_planted.T.test_sub (i=1)')])
        self.assertIn('AssertionError', res['rows'][0]['detail'])
        self.assertIn('FAIL test_planted.T.test_sub (i=1)', p.stdout)
        self.assertEqual(self.unittest_said, (1, 'FAILED (failures=1)'))

    def test_an_erroring_subtest_gives_an_error_row_and_a_nonzero_exit(self):
        p, res = self.run_copy(SUB_ERROR)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertEqual([(r['status'], r['test']) for r in res['rows']],
                         [('ERROR', 'test_planted.T.test_sub (i=1)')])
        self.assertIn('ValueError: planted', res['rows'][0]['detail'])
        self.assertEqual(self.unittest_said, (1, 'FAILED (errors=1)'))

    def test_passing_subtests_give_one_ok_row_and_exit_zero(self):
        """The control: subTests that pass add no rows; the test's own row is 'ok'."""
        p, res = self.run_copy(SUB_PASS)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual([(r['status'], r['test']) for r in res['rows']], [('ok', 'test_planted.T.test_sub')])
        self.assertEqual((res['summary']['tests'], res['summary']['passed'], res['summary']['failed']), (1, 1, 0))
        self.assertEqual(self.unittest_said, (0, 'OK'))

    def test_an_unexpected_success_fails_the_run(self):
        p, res = self.run_copy(XPASS)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertEqual([(r['status'], r['test']) for r in res['rows']], [('FAIL', 'test_planted.T.test_marked')])
        self.assertEqual(self.unittest_said, (1, 'FAILED (unexpected successes=1)'))

    def test_an_unsuccessful_run_without_a_row_still_exits_nonzero(self):
        p, res = self.run_copy(NO_ROW)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertEqual(res['summary']['failed'], 0, res)          # no row: only wasSuccessful() sees it
        self.assertIn('unittest reports an unsuccessful run', p.stdout)
        self.assertEqual(self.unittest_said, (1, 'FAILED (failures=1)'))


if __name__ == '__main__':
    unittest.main()
