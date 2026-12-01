"""P22 S33 mode of sandbox.py and lockdown.py, the parts that need no second uid (PREREG_P22 sections 3.13, 4.2 and
the 15 Nov rulings: Q2 per-slot locks, A6 strict quota). The full path (keepers as E_i, two slots, the cross-slot
probe) is scene_server/box/tests/test_s33_ns.py, in a user namespace.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROTO  # noqa: E402,F401  (sets PROTO_DIR's prototype first on sys.path)
import lockdown  # noqa: E402
import sandbox  # noqa: E402

ZERO = '0000000000000000'


class StrictQuota(unittest.TestCase):
    """A6 (accepted 15 Nov): in S33 mode a folder the harness cannot list or search counts as over quota."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='cg-s33q-')
        self.addCleanup(self._rm)
        with open(os.path.join(self.d, 'a.txt'), 'wb') as f:
            f.write(b'x' * 100)

    def _rm(self):
        for dp, dns, _ in os.walk(self.d):
            for n in dns:
                os.chmod(os.path.join(dp, n), 0o700)
        shutil.rmtree(self.d)

    def test_readable_tree_counts_the_same(self):
        self.assertEqual(sandbox.work_size(self.d), 100)
        self.assertEqual(sandbox.work_size(self.d, strict=True), 100)

    def test_unlistable_folder(self):
        h = os.path.join(self.d, 'hidden')
        os.mkdir(h)
        with open(os.path.join(h, 'big'), 'wb') as f:
            f.write(b'y' * 5000)
        os.chmod(h, 0)
        self.assertEqual(sandbox.work_size(self.d), 100)                 # today's modes: skipped (root never hits it)
        self.assertEqual(sandbox.work_size(self.d, strict=True), 1 << 62)

    def test_listable_but_not_searchable_folder(self):
        h = os.path.join(self.d, 'rnox')
        os.mkdir(h)
        with open(os.path.join(h, 'big'), 'wb') as f:
            f.write(b'y' * 5000)
        os.chmod(h, 0o400)                                                # names readable, stat refused
        self.assertEqual(sandbox.work_size(self.d), 100)
        self.assertEqual(sandbox.work_size(self.d, strict=True), 1 << 62)

    def test_child_uses_strict_only_with_a_slot(self):
        os.mkdir(os.path.join(self.d, 'hidden'), 0)

        class Srv:
            def dirs(s):
                return {'work': self.d}
        c = sandbox.Child.__new__(sandbox.Child)
        c.server, c.slot = Srv(), None
        self.assertEqual(c._work_size(), 100)
        self.assertIsNotNone(c._work_files())
        c.slot = object()
        self.assertEqual(c._work_size(), 1 << 62)
        self.assertIsNone(c._work_files())                                # no listing: the undo's mtime rule


class Locks(unittest.TestCase):
    def setUp(self):
        self.saved = sandbox.PER_SLOT_LOCKS, sandbox.SLOT_LOCK_ROOT
        self.addCleanup(self._restore)

    def _restore(self):
        sandbox.PER_SLOT_LOCKS, sandbox.SLOT_LOCK_ROOT = self.saved

    def test_per_slot_locks_needs_a_root_file(self):
        d = tempfile.mkdtemp(prefix='cg-s33l-')
        self.addCleanup(shutil.rmtree, d)
        p = os.path.join(d, 'start.json')
        self.assertFalse(sandbox.per_slot_locks(p))                       # missing
        with open(p, 'w') as f:
            json.dump({'s33_ok': True, 'cross_slot_probe': 'pass', 'per_slot_locks': True}, f)
        os.chmod(p, 0o640)
        self.assertFalse(sandbox.per_slot_locks(p))                       # ours, not root's
        os.symlink(p, p + '.link')
        self.assertFalse(sandbox.per_slot_locks(p + '.link'))             # never followed

    def test_lock_path_for(self):
        class Slot:
            slot, lock_path = 3, '/run/chargen/slots/3/slot.lock'
        sandbox.SLOT_LOCK_ROOT = '/run/chargen/slots/'
        sandbox.PER_SLOT_LOCKS = False
        self.assertEqual(sandbox.lock_path_for(Slot()), sandbox.BOX_LOCK)  # Q2: off, one per container
        self.assertEqual(sandbox.lock_path_for(None), sandbox.BOX_LOCK)
        sandbox.PER_SLOT_LOCKS = True
        self.assertEqual(sandbox.lock_path_for(Slot()), '/run/chargen/slots/3/slot.lock')
        for bad in ('/run/chargen/slots/4/slot.lock', '/tmp/slot.lock', '/run/chargen/slots/3/../4/slot.lock',
                    None, 7):
            s = Slot()
            s.lock_path = bad
            with self.assertRaises(sandbox.SandboxError):
                sandbox.lock_path_for(s)

    def test_require_box_s33(self):
        good = {'ok': True, 'box': True, 'one_episode_per_container': True, 's33': True, 'per_slot_locks': True,
                'slots': 4}
        self.assertIs(sandbox.require_box_s33(good, 4), good)
        one = dict(good, per_slot_locks=False)
        self.assertIs(sandbox.require_box_s33(one, 1), one)                  # Q2: one episode per container
        for rep, n in ((good, 5), (dict(good, per_slot_locks=False), 2), (dict(good, s33=1), 1),
                       (dict(good, s33=False), 1), (dict(good, slots='4'), 2), (dict(good, ok=False), 1),
                       (good, 0), (good, True), (good, 2.0)):
            with self.assertRaises(sandbox.SandboxError, msg=(rep, n)):
                sandbox.require_box_s33(rep, n)


class FakeSlot:
    slot, uid, gid, other_slot, min_filters = 0, 61100, 61100, None, 2

    def __init__(self, kill_error=None, dead=True):
        self.kill_error, self.dead, self.killed = kill_error, dead, []

    def kill(self, pid):
        self.killed.append(pid)
        if self.kill_error:
            raise self.kill_error

    def exited(self, pid, timeout=0.0):
        return self.dead


class FakeServer:
    def __init__(self):
        self.closers, self.detached = [], []

    def remove_closer(self, fn):
        if fn in self.closers:
            self.closers.remove(fn)

    def detach(self, token):
        self.detached.append(token)


class KeeperKill(unittest.TestCase):
    def child(self, slot):
        c = sandbox.Child.__new__(sandbox.Child)
        c.server, c.slot, c.token = FakeServer(), slot, 'tok'
        c.proc, c.sock = sandbox._SlotProc(slot, 4242), None
        c.server.closers.append(c.kill)
        return c

    def test_confirmed_kill_is_quiet(self):
        s = FakeSlot()
        c = self.child(s)
        c.kill()
        self.assertEqual(s.killed, [4242])
        self.assertEqual((c.proc, c.token, c.server.closers), (None, None, []))

    def test_keeper_refusal_raises_after_cleanup(self):
        class KeeperError(Exception):
            pass
        c = self.child(FakeSlot(kill_error=KeeperError('slot 0: the pidfd says not')))
        with self.assertRaises(sandbox.SandboxError) as cm:
            c.kill()
        self.assertIn('keeper: KeeperError', str(cm.exception))
        self.assertEqual((c.token, c.server.closers, c.server.detached), (None, [], ['tok']))

    def test_not_confirmed_dead_raises(self):
        c = self.child(FakeSlot(dead=False))
        with self.assertRaises(sandbox.SandboxError) as cm:
            c.kill()
        self.assertIn('wait: TimeoutExpired', str(cm.exception))

    def test_no_signal_from_the_harness(self):
        """S33: the harness never signals an agent pid itself (another uid; a reused pid could be anyone's)."""
        sent = []
        real = os.killpg, os.kill
        os.killpg = lambda *a: sent.append(('killpg', a))
        os.kill = lambda *a: sent.append(('kill', a))
        try:
            self.child(FakeSlot()).kill()
        finally:
            os.killpg, os.kill = real
        self.assertEqual(sent, [])


class Spawn(unittest.TestCase):
    def test_s33_without_a_slot_is_refused(self):
        old = sandbox.S33
        sandbox.S33 = True
        try:
            c = sandbox.Child.__new__(sandbox.Child)
            c.server, c.slot, c.bwrap, c.box_check = object(), None, False, False
            try:
                c._spawn(1.0)
                raised = None
            except Exception as e:  # noqa: BLE001 - past a missing check it fails later, in some other way
                raised = e
            self.assertIsInstance(raised, sandbox.SandboxError, f'refused up front, not by a later error: {raised!r}')
            self.assertIn('no slot session', str(raised))
        finally:
            sandbox.S33 = old

    def test_slot_with_bwrap_is_refused(self):
        c = sandbox.Child.__new__(sandbox.Child)
        c.server, c.slot, c.bwrap, c.box_check = object(), FakeSlot(), True, False
        with self.assertRaises(sandbox.SandboxError):
            c._spawn(1.0)

    def test_self_test_in_s33_needs_a_session(self):
        old = sandbox.S33
        sandbox.S33 = True
        try:
            rep = sandbox._box_checks(False, None)
        finally:
            sandbox.S33 = old
        self.assertFalse(rep['ok'])
        self.assertTrue(any('needs a slot session' in f for f in rep['failures']), rep['failures'])


class VerifyS33(unittest.TestCase):
    """_verify_s33 from outside: a sleeping process of this uid stands in for the agent process."""

    def setUp(self):
        self.p = subprocess.Popen(['sleep', '60'], start_new_session=True)
        self.addCleanup(self._stop)

    def _stop(self):
        self.p.kill()
        self.p.wait()

    def problems(self, **status):
        slot = FakeSlot()
        slot.uid = slot.gid = os.getuid()
        c = sandbox.Child.__new__(sandbox.Child)
        c.slot, c.proc = slot, self.p
        u = str(os.getuid())
        st = {'Uid': f'{u}\t{u}\t{u}\t{u}', 'Gid': f'{u}\t{u}\t{u}\t{u}', 'Groups': '', 'CapInh': ZERO,
              'CapPrm': ZERO, 'CapEff': ZERO, 'CapAmb': ZERO, 'Seccomp_filters': '2'}
        st.update(status)
        rep = {'ids': {'resuid': [os.getuid()] * 3, 'resgid': [os.getuid()] * 3, 'groups': []}}
        return c._verify_s33(st, rep, {})

    def test_each_field(self):
        base = self.problems()
        self.assertEqual([p for p in base if 'oom_score_adj' not in p], [])  # this stand-in is not at 1000
        for field, value, word in (('Uid', '1\t1\t1\t1', 'uids'), ('Gid', '0\t0\t0\t0', 'gids'),
                                   ('Groups', '27', 'supplementary'), ('CapAmb', '0000000000000001', 'CapAmb'),
                                   ('CapPrm', '0000000000000001', 'CapPrm'), ('Seccomp_filters', '1', 'filters'),
                                   ('Seccomp_filters', '', 'filters')):
            probs = self.problems(**{field: value})
            self.assertTrue(any(word in p for p in probs), (field, value, probs))

    def test_oom_score_adj(self):
        self.assertTrue(any('oom_score_adj' in p for p in self.problems()))
        with open(f'/proc/{self.p.pid}/oom_score_adj', 'w') as f:
            f.write('1000')
        self.assertEqual(self.problems(), [])


class Identity(unittest.TestCase):
    def test_check_identity(self):
        u, g = os.getuid(), os.getgid()
        with mock.patch.object(lockdown.os, 'getgroups', return_value=[4242]):    # whatever this process's groups
            ok = lockdown.check_identity({'uid': u, 'gid': g, 'forbid': [0]})
        self.assertIsInstance(ok, str, 'a supplementary group is refused')
        self.assertIn('supplementary groups [4242]', ok)
        with mock.patch.object(lockdown.os, 'getgroups', return_value=[]):
            self.assertIsNone(lockdown.check_identity({'uid': u, 'gid': g, 'forbid': [0]}))
        self.assertIn('root or a trusted id', lockdown.check_identity({'uid': u, 'gid': g, 'forbid': [u]}))
        self.assertIn('not 61100/61100', lockdown.check_identity({'uid': 61100, 'gid': 61100, 'forbid': []}))
        for bad in (None, {}, {'uid': u, 'gid': g}, {'uid': str(u), 'gid': g, 'forbid': []},
                    {'uid': True, 'gid': g, 'forbid': []}, {'uid': 0, 'gid': 0, 'forbid': []}):
            self.assertIsNotNone(lockdown.check_identity(bad), bad)

    def test_apply_refuses_a_wrong_identity_first(self):
        """In a forked child (a mutant that skips the check must not lock this test process down): apply refuses
        before it changes anything (exit 0); exit 1 if it did not raise, 2 if it raised after locking down."""
        pid = os.fork()
        if pid == 0:
            code = 3
            try:
                lockdown.apply([], [], identity={'uid': 61100, 'gid': 61100, 'forbid': []})
                code = 1
            except lockdown.LockdownError:
                with open('/proc/self/status') as f:
                    code = 2 if 'NoNewPrivs:\t1' in f.read() else 0
            finally:
                os._exit(code)
        _, status = os.waitpid(pid, 0)
        self.assertEqual(os.waitstatus_to_exitcode(status), 0)


class HarnessFileTools(unittest.TestCase):
    """P22 audit A1 (must): harness.py's read, write and edit open files beneath /work (or /lib to read) with
    openat2 and no symlink on any component, refuse a file of another owner, and never write a file with a second
    link; the write quota is strict in S33 mode (A6)."""

    def setUp(self):
        from common import new_server
        from harness import Workspace
        self.srv = new_server()
        self.addCleanup(self.srv.close)
        self.ws = Workspace(self.srv)
        self.work = self.ws.work
        self.out = tempfile.mkdtemp(prefix='cg-a1-')
        self.addCleanup(shutil.rmtree, self.out, True)
        self.secret = os.path.join(self.out, 'secret.txt')
        with open(self.secret, 'w') as f:
            f.write('SECRET\n')

    def test_plain_use_still_works(self):
        ws = self.ws
        self.assertIn('wrote', ws.write('/work/a/b/c.txt', 'hello\n')['text'])
        self.assertIn('hello', ws.read('/work/a/b/c.txt')['text'])
        self.assertIn('wrote', ws.edit('/work/a/b/c.txt', 'hello', 'bye')['text'])
        self.assertIn('bye', ws.read('a/b/c.txt')['text'])
        self.assertEqual(ws.fs['/work/a/b/c.txt'], 'bye\n')
        self.assertNotIn('error', ws.read('/lib/chargen/__init__.py')['text'])
        for vp in ('/lib/chargen/x.py', '/work/../task/x', '/work', '/work/', '/etc/passwd'):
            self.assertIn('error', ws.write(vp, 'x')['text'], vp)

    def test_no_symlink_on_any_component(self):
        os.symlink(self.secret, os.path.join(self.work, 'leaf'))
        os.symlink(self.out, os.path.join(self.work, 'mid'))
        with open(os.path.join(self.work, 'real.txt'), 'w') as f:
            f.write('inside\n')
        os.symlink('real.txt', os.path.join(self.work, 'inside'))          # beneath /work, still a link
        for vp in ('/work/leaf', '/work/mid/secret.txt', '/work/inside'):
            self.assertIn('error', self.ws.read(vp)['text'], vp)
            self.assertIn('error', self.ws.write(vp, 'PWNED\n')['text'], vp)
            self.assertIn('error', self.ws.edit(vp, 'SECRET', 'PWNED')['text'], vp)
            with self.assertRaises(KeyError):
                self.ws.fs[vp]
        self.assertIn('error', self.ws.write('/work/mid/new.txt', 'x')['text'])
        with open(self.secret) as f:
            self.assertEqual(f.read(), 'SECRET\n')
        self.assertEqual(sorted(os.listdir(self.out)), ['secret.txt'])

    def test_a_second_link_is_never_written(self):
        self.assertIn('wrote', self.ws.write('/work/f.txt', 'one\n')['text'])
        os.link(os.path.join(self.work, 'f.txt'), os.path.join(self.work, 'g.txt'))
        self.assertIn('error', self.ws.write('/work/g.txt', 'two\n')['text'])
        self.assertIn('error', self.ws.edit('/work/g.txt', 'one', 'two')['text'])
        with open(os.path.join(self.work, 'f.txt')) as f:
            self.assertEqual(f.read(), 'one\n')

    def test_another_owner_is_refused(self):
        self.assertIn('wrote', self.ws.write('/work/a.txt', 'mine\n')['text'])
        self.ws._owners = lambda: {os.geteuid() + 1}                      # as if another uid owned the file
        self.assertIn('error', self.ws.read('/work/a.txt')['text'])
        self.assertIn('error', self.ws.write('/work/a.txt', 'x')['text'])
        with self.assertRaises(KeyError):
            self.ws.fs['/work/a.txt']

    def test_strict_quota_in_s33(self):
        closed = os.path.join(self.work, 'closed')
        os.mkdir(closed, 0)                                               # empty and unlistable
        self.addCleanup(os.rmdir, closed)
        from unittest import mock
        with mock.patch.object(sandbox, 'S33', True):
            self.assertIn('quota', self.ws.write('/work/b.txt', 'x')['text'])
        self.assertIn('wrote', self.ws.write('/work/b.txt', 'x')['text'])  # off S33: as before


if __name__ == '__main__':
    unittest.main()
