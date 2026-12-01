"""P22 (20:05 and 20:35): Child.kill fails closed. A kill the kernel refuses (PermissionError
from killpg or kill: the process or its group is not ours to signal), or a process still alive 10 s after SIGKILL, is
no longer swallowed: the cleanup still runs (socket, token, closer), then SandboxError is raised. A process that is
already gone is not an error.

The child here is a plain `sleep` in its own session (no agent code, no lockdown); the refusal is simulated by
patching os.killpg or Popen.kill, since a same-uid laptop process can always be signalled."""
import os
import signal
import socket
import subprocess
import time
import unittest
from unittest import mock

from common import PROTO  # noqa: F401  (sys.path: the prototype under test, PROTO_DIR for the mutation runner)

import sandbox


class FakeServer:
    def __init__(self):
        self.detached, self.removed = [], []

    def detach(self, token):
        self.detached.append(token)

    def remove_closer(self, fn):
        self.removed.append(fn)


def gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


class KillFailsClosed(unittest.TestCase):
    def child(self):
        """A Child holding a real process (its own session and group), a socket, a token and a closer."""
        p = subprocess.Popen(['sleep', '60'], start_new_session=True, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def reap():
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(10)
        self.addCleanup(reap)
        a, b = socket.socketpair()
        self.addCleanup(b.close)
        c = sandbox.Child.__new__(sandbox.Child)
        c.server, c.proc, c.sock, c.token = FakeServer(), p, a, 'tok-1'
        return c, p, a

    def assert_cleaned(self, c, a):
        self.assertIsNone(c.proc)
        self.assertIsNone(c.sock)
        self.assertEqual(a.fileno(), -1, 'the socket is closed')
        self.assertIsNone(c.token)
        self.assertEqual(c.server.detached, ['tok-1'])
        self.assertEqual(len(c.server.removed), 1)

    def test_own_process_is_killed_without_error(self):
        c, p, a = self.child()
        c.kill()
        self.assertIsNotNone(p.returncode)
        self.assertTrue(gone(p.pid))
        self.assert_cleaned(c, a)

    def test_refused_group_kill_raises_after_cleanup(self):
        c, p, a = self.child()
        with mock.patch.object(sandbox.os, 'killpg', side_effect=PermissionError(1, 'Operation not permitted')):
            with self.assertRaises(sandbox.SandboxError) as cm:
                c.kill()
        self.assertIn('killpg: PermissionError', str(cm.exception))
        self.assert_cleaned(c, a)

    def test_refused_process_kill_raises_after_cleanup(self):
        c, p, a = self.child()
        with mock.patch.object(sandbox.os, 'killpg', side_effect=PermissionError(1, 'Operation not permitted')), \
                mock.patch.object(p, 'kill', side_effect=PermissionError(1, 'Operation not permitted')), \
                mock.patch.object(p, 'wait', return_value=None):
            with self.assertRaises(sandbox.SandboxError) as cm:
                c.kill()
        self.assertIn('killpg: PermissionError', str(cm.exception))
        self.assertIn('kill: PermissionError', str(cm.exception))
        self.assert_cleaned(c, a)

    def test_only_the_process_kill_refused_still_raises(self):
        c, p, a = self.child()
        with mock.patch.object(sandbox.os, 'killpg', side_effect=ProcessLookupError(3, 'No such process')), \
                mock.patch.object(p, 'kill', side_effect=PermissionError(1, 'Operation not permitted')), \
                mock.patch.object(p, 'wait', return_value=None):
            with self.assertRaises(sandbox.SandboxError) as cm:
                c.kill()
        self.assertIn('kill: PermissionError', str(cm.exception))
        self.assertNotIn('killpg', str(cm.exception))
        self.assert_cleaned(c, a)

    def test_alive_after_sigkill_raises_after_cleanup(self):
        c, p, a = self.child()
        with mock.patch.object(p, 'wait', side_effect=subprocess.TimeoutExpired(['sleep'], 10)):
            with self.assertRaises(sandbox.SandboxError) as cm:
                c.kill()
        self.assertIn('wait: TimeoutExpired', str(cm.exception))
        self.assert_cleaned(c, a)

    def test_a_process_already_gone_is_not_an_error(self):
        c, p, a = self.child()
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(10)
        t0 = time.monotonic()
        while not gone(p.pid) and time.monotonic() - t0 < 5:
            time.sleep(0.01)
        with mock.patch.object(sandbox.os, 'killpg', side_effect=ProcessLookupError(3, 'No such process')):
            c.kill()
        self.assert_cleaned(c, a)

    def test_a_second_kill_does_nothing(self):
        c, p, a = self.child()
        c.kill()
        c.kill()
        self.assertEqual(c.server.detached, ['tok-1'])


if __name__ == '__main__':
    unittest.main()
