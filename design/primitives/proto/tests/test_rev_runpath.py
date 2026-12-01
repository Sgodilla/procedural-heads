"""P22 peer-fix v3 (the v2 review's S4): a kill the kernel refuses when a run stops abnormally (a cell
that times out; sandbox.py Child.run, `if abnormal: self.kill()`) reaches the caller as SandboxError. It is never
turned into a normal 'timed out' result for the agent. The reviewer's test, with a cleanup that never signals a pid
the test has not checked: only the agent's own Popen, and only while it has not been reaped."""
import unittest
from unittest import mock

from common import SandboxCase

import sandbox


class RunPathFailsClosed(SandboxCase):
    def test_a_refused_kill_after_a_timeout_reaches_the_caller(self):
        srv, k = self.kernel(timeout=4.0)
        proc = k.child.proc
        try:
            with mock.patch.object(sandbox.os, 'killpg', side_effect=PermissionError(1, 'Operation not permitted')):
                with self.assertRaises(sandbox.SandboxError) as cm:
                    k.run('while True:\n    pass\n')
            self.assertIn('killpg: PermissionError', str(cm.exception))
        finally:
            if proc.poll() is None:                      # only under a mutant that never killed it
                proc.kill()
                proc.wait(10)


if __name__ == '__main__':
    unittest.main()
