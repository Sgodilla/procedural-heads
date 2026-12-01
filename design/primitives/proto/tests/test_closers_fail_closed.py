"""P22 (20:35): Server.close and Server.submit run every closer (each agent process's kill),
then raise the first failure, so a refused kill is never silent and never stops the other closers.

Synthetic closers check the order of events on each path; one test per path also uses a real agent process whose kill
the kernel "refuses" (os.killpg patched to raise PermissionError), so the SandboxError from Child.kill reaches the
caller through Kernel.close and the server."""
import os
import unittest
from unittest import mock

from common import SandboxCase, new_server

import sandbox


class Closers(unittest.TestCase):
    def setUp(self):
        self.calls = []

    def closer(self, name, exc=None):
        def fn():
            self.calls.append(name)
            if exc is not None:
                raise exc
        return fn

    def three(self, srv):
        first = sandbox.SandboxError('first refusal')
        srv.add_closer(self.closer('a', first))
        srv.add_closer(self.closer('b'))
        srv.add_closer(self.closer('c', ValueError('second failure')))
        return first

    def test_close_runs_all_then_raises_the_first(self):
        srv = new_server()
        root = srv.dirs()['root']
        first = self.three(srv)
        with self.assertRaises(sandbox.SandboxError) as cm:
            srv.close()
        self.assertIs(cm.exception, first)
        self.assertIn('ValueError: second failure', '\n'.join(getattr(cm.exception, '__notes__', [])))
        self.assertEqual(self.calls, ['a', 'b', 'c'])
        self.assertEqual(srv._closers, [])
        self.assertFalse(os.path.exists(root), 'the directories are removed before the raise')
        self.assertIsNone(srv.root)

    def test_submit_runs_all_then_raises_the_first(self):
        srv = new_server()
        first = self.three(srv)
        with self.assertRaises(sandbox.SandboxError) as cm:
            srv.submit()
        self.assertIs(cm.exception, first)
        self.assertEqual(self.calls, ['a', 'b', 'c'])
        self.assertEqual(srv._closers, [])
        self.assertTrue(srv.closed, 'the episode is over even when a kill failed')
        with self.assertRaises(sandbox.SandboxError) as cm2:
            srv.submit()                       # a second submit never returns a result either
        self.assertIs(cm2.exception, first)
        srv.close()

    def test_a_first_failure_that_refuses_notes_stops_nothing(self):
        class NoNotes(sandbox.SandboxError):
            def add_note(self, note):
                raise TypeError('no notes here')
        srv = new_server()
        first = NoNotes('first refusal')
        srv.add_closer(self.closer('a', first))
        srv.add_closer(self.closer('b', ValueError('second failure')))
        srv.add_closer(self.closer('c'))
        try:
            srv.close()
            raised = None
        except Exception as e:  # noqa: BLE001 - whatever comes out is checked below
            raised = e
        self.assertIs(raised, first, 'the first failure itself is raised, not the add_note error')
        self.assertEqual(self.calls, ['a', 'b', 'c'])
        self.assertEqual(srv._closers, [])

    def test_no_failure_no_raise(self):
        srv = new_server()
        srv.add_closer(self.closer('a'))
        srv.close()
        srv2 = new_server()
        srv2.add_closer(self.closer('b'))
        text, same, note = srv2.submit()
        self.assertTrue(same, note)
        self.assertEqual(self.calls, ['a', 'b'])
        srv2.close()


class RealKill(SandboxCase):
    def refused(self, path):
        srv, k = self.kernel()
        pid = k.child.proc.pid
        real_killpg = os.killpg
        with mock.patch.object(sandbox.os, 'killpg', side_effect=PermissionError(1, 'Operation not permitted')):
            with self.assertRaises(sandbox.SandboxError):
                srv.close() if path == 'close' else srv.submit()
        try:
            real_killpg(pid, 9)
        except ProcessLookupError:
            pass

    def test_close_raises_a_refused_kill(self):
        self.refused('close')

    def test_submit_raises_a_refused_kill(self):
        self.refused('submit')


if __name__ == '__main__':
    unittest.main()
