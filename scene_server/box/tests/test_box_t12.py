"""P22 threat T12, "an agent subverts its own keeper" (Q1 must): the harm stays in its own slot.

A fake keeper (a thread speaking keeper_proto, standing in for a keeper the agent took over) sends hostile replies. For
each, the trusted side (slots.Keeper / Session) must raise KeeperError, retire that slot, close every fd it was handed
(no fd leak), and leave another slot's keeper working. Laptop uid only: the "slot uid" here is this process's uid; the
cases that need a second uid (another slot's socket) are namespace tests (N2).
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext
from unittest import mock

BOX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BOX not in sys.path:
    sys.path.insert(0, BOX)

import keeper_proto as KP  # noqa: E402
import slots  # noqa: E402

UID, GID = os.getuid(), os.getgid()


def nfds():
    return len(os.listdir('/proc/self/fd'))


class FakeKeeper:
    """Answers each request with the next scripted reply: (obj or raw bytes, [fds]) or a callable(msg, fds)."""

    def __init__(self, script):
        self.mine, self.theirs = KP.pair()
        self.script = list(script)
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        for step in self.script:
            try:
                msg, fds = KP.recv(self.mine, nfds=None, timeout=20)
            except Exception:  # noqa: BLE001
                return
            for fd in fds:
                os.close(fd)
            obj, out = step(msg) if callable(step) else step
            if isinstance(obj, bytes):
                if out:
                    socket.send_fds(self.mine, [obj], out)
                else:
                    self.mine.send(obj)
            else:
                data = json.dumps(obj).encode()
                if out:
                    socket.send_fds(self.mine, [data], out)
                else:
                    self.mine.send(data)
            for fd in out:
                os.close(fd)

    def close(self):
        self.mine.close()
        self.theirs.close()


LL = {'abi': 7, 'fs': 0xFFFF, 'net': 3, 'scoped': 3, 'rules': 10}
HELLO = {'ok': True, 'slot': 0, 'uid': UID, 'gid': GID, 'pid': os.getpid(), 'version': 'x', 'landlock': LL}


def session_step(sess_script):
    """A 'session' reply carrying a SEQPACKET socket served by a nested fake keeper."""
    inner = FakeKeeper(sess_script)

    def step(msg):
        return {'ok': True}, [os.dup(inner.theirs.fileno())]
    return step, inner


class T12(unittest.TestCase):
    def setUp(self):
        self.procs = []
        self.base = nfds()

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
                p.wait(10)

    def sleeper(self):
        p = subprocess.Popen(['sleep', '60'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        self.procs.append(p)
        return p

    def keeper(self, script, slot=0):
        fk = FakeKeeper(script)
        self.addCleanup(fk.close)
        return slots.Keeper(fk.theirs, slot, UID, GID, timeout=10), fk

    def assert_retired(self, k, fn, *a):
        with self.assertRaises(slots.KeeperError):
            fn(*a)
        self.assertTrue(k.retired)
        with self.assertRaises(slots.KeeperError):
            k.hello()

    # ---- hello
    def test_honest_hello(self):
        k, _ = self.keeper([(HELLO, [])])
        self.assertEqual(k.hello()['slot'], 0)
        self.assertFalse(k.retired)

    def test_hello_lies(self):
        for bad in (dict(HELLO, uid=UID + 1), dict(HELLO, slot=3), dict(HELLO, pid=1), dict(HELLO, extra=1),
                    dict(HELLO, uid=True), {k: v for k, v in HELLO.items() if k != 'version'}, dict(HELLO, ok=1),
                    {k: v for k, v in HELLO.items() if k != 'landlock'}, dict(HELLO, landlock={}),
                    dict(HELLO, landlock=dict(LL, scoped=0)), dict(HELLO, landlock=dict(LL, fs=0xEFFF)),
                    dict(HELLO, landlock=dict(LL, rules=True))):
            k, _ = self.keeper([(bad, [])])
            self.assert_retired(k, k.hello)

    def test_oversize_and_not_json_and_nan(self):
        for raw in (b'{"x": "' + b'a' * (KP.MAX_MSG + 10) + b'"}', b'\xff\xfe', b'[1, 2]', b'{"ok": NaN}',
                    b'{"a": ' * 20 + b'1' + b'}' * 20):
            k, _ = self.keeper([(raw, [])])
            self.assert_retired(k, k.hello)

    # ---- session and spawn
    def spawn_with(self, reply, nfds_out=None):
        step, inner = session_step([reply])
        self.addCleanup(inner.close)
        k, _ = self.keeper([step])
        s = k.session()
        err = tempfile.TemporaryFile()
        self.addCleanup(err.close)
        return k, s, err

    def test_spawn_wrong_fd_kinds(self):
        p = self.sleeper()
        good_pidfd = lambda: os.pidfd_open(p.pid)  # noqa: E731
        cases = {
            'one_fd': lambda m: ({'ok': True, 'pid': p.pid}, [good_pidfd()]),
            'three_fds': lambda m: ({'ok': True, 'pid': p.pid}, [good_pidfd(), good_pidfd(), good_pidfd()]),
            'inet_socket': lambda m: ({'ok': True, 'pid': p.pid},
                                      [socket.socket(socket.AF_INET).detach(), good_pidfd()]),
            'file_not_socket': lambda m: ({'ok': True, 'pid': p.pid},
                                          [os.open('/dev/null', os.O_RDONLY), good_pidfd()]),
            'dgram_unix': lambda m: ({'ok': True, 'pid': p.pid},
                                     [socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM).detach(), good_pidfd()]),
            'pidfd_of_other_pid': lambda m: ({'ok': True, 'pid': p.pid},
                                             [socket.socketpair()[0].detach(), os.pidfd_open(os.getpid())]),
            'pid_of_another_uid': lambda m: ({'ok': True, 'pid': 1},
                                             [socket.socketpair()[0].detach(), os.pidfd_open(1)]),
            'not_a_pidfd': lambda m: ({'ok': True, 'pid': p.pid},
                                      [socket.socketpair()[0].detach(), os.open('/dev/null', os.O_RDONLY)]),
        }
        for name, reply in cases.items():
            k, s, err = self.spawn_with(reply)
            before = nfds()
            with self.assertRaises(slots.KeeperError, msg=name):
                s.spawn('/w', 'kernel', err.fileno())
            time.sleep(0.05)
            self.assertLessEqual(nfds(), before, f'{name}: a handed fd stayed open')
            self.assertTrue(k.retired, name)

    def test_honest_spawn_then_lying_kill(self):
        p = self.sleeper()

        def spawn(m):
            a, b = socket.socketpair()
            b.close()
            return {'ok': True, 'pid': p.pid}, [a.detach(), os.pidfd_open(p.pid)]
        step, inner = session_step([spawn, ({'ok': True, 'pid': p.pid}, [])])
        self.addCleanup(inner.close)
        k, _ = self.keeper([step])
        s = k.session()
        with tempfile.TemporaryFile() as err:
            pid, sock, _ = s.spawn('/w', 'kernel', err.fileno())
        sock.close()
        self.assertEqual(pid, p.pid)
        self.assertFalse(k.retired)
        with self.assertRaises(slots.KeeperError):           # the keeper says killed; the pidfd says alive
            s.kill(pid, confirm_s=0.5)
        self.assertTrue(k.retired)

    def test_each_endpoint_check_refuses_alone(self):
        """The agent endpoint's own checks, one at a time, with the reason: an AF_UNIX socket of the wrong type (a
        DGRAM or SEQPACKET pair, made by this uid, so its peer uid is right) and a stream socket whose peer uid
        cannot be read (None) are refused at the socket check, before the pid checks."""
        p = self.sleeper()

        def reply(kind):
            def spawn(m):
                a, b = socket.socketpair(socket.AF_UNIX, kind)
                b.close()
                return {'ok': True, 'pid': p.pid}, [a.detach(), os.pidfd_open(p.pid)]
            return spawn
        cases = (('dgram_pair', socket.SOCK_DGRAM, False, 'not an AF_UNIX stream socket'),
                 ('seqpacket_pair', socket.SOCK_SEQPACKET, False, 'not an AF_UNIX stream socket'),
                 ('peer_uid_unreadable', socket.SOCK_STREAM, True, 'not made by this slot'))
        for name, kind, unreadable, why in cases:
            k, s, err = self.spawn_with(reply(kind))
            with mock.patch.object(slots.wire, 'peer_uid', return_value=None) if unreadable else nullcontext():
                try:
                    s.spawn('/w', 'kernel', err.fileno())
                    raised = None
                except Exception as e:  # noqa: BLE001 - checked below
                    raised = e
            self.assertIsInstance(raised, slots.KeeperError, f'{name}: refused')
            self.assertIn(why, str(raised), name)
            self.assertTrue(k.retired, name)

    def test_the_agent_socket_is_checked_against_the_slot_records_uid(self):
        """keeper_uid in slots.check_agent_socket (m0_peer_test NAMED_UIDS) is the slot record's uid: Session.spawn
        passes k.uid. With the record saying UID + 1, a socket this process made (peer uid UID) is refused at the
        socket check itself, before the pid checks would refuse it anyway."""
        p = self.sleeper()

        def spawn(m):
            a, b = socket.socketpair()
            b.close()
            return {'ok': True, 'pid': p.pid}, [a.detach(), os.pidfd_open(p.pid)]
        step, inner = session_step([spawn])
        self.addCleanup(inner.close)
        fk = FakeKeeper([step])
        self.addCleanup(fk.close)
        k = slots.Keeper(fk.theirs, 0, UID + 1, GID, timeout=10)
        s = k.session()
        with tempfile.TemporaryFile() as err:
            with self.assertRaises(slots.KeeperError) as cm:
                s.spawn('/w', 'kernel', err.fileno())
        self.assertIn('the agent endpoint was not made by this slot', str(cm.exception))
        self.assertTrue(k.retired)

    def test_end_with_leftovers_retires(self):
        step, inner = session_step([({'ok': True, 'killed': 0, 'removed': 0, 'left': 3}, [])])
        self.addCleanup(inner.close)
        k, _ = self.keeper([step])
        s = k.session()
        with self.assertRaises(slots.KeeperError):
            s.end()
        self.assertTrue(k.retired)

    def test_session_fd_must_be_seqpacket(self):
        k, _ = self.keeper([lambda m: ({'ok': True}, [socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).detach()])])
        self.assert_retired(k, k.session)
        k, _ = self.keeper([lambda m: ({'ok': True}, [socket.socket(socket.AF_INET).detach()])])
        self.assert_retired(k, k.session)

    def test_harm_stays_in_the_slot(self):
        bad, _ = self.keeper([(dict(HELLO, uid=UID + 1), [])], slot=0)
        good, _ = self.keeper([(dict(HELLO, slot=1), []), (dict(HELLO, slot=1), [])], slot=1)
        with self.assertRaises(slots.KeeperError):
            bad.hello()
        self.assertTrue(bad.retired)
        self.assertEqual(good.hello()['slot'], 1)
        self.assertFalse(good.retired)
        self.assertEqual(good.hello()['slot'], 1)

    def test_no_fd_leak_over_the_whole_class(self):
        self.assertLessEqual(nfds(), self.base + 2)


# ------------------------------------------------------------------------------------------ the keeper's own domain
_DOMAIN_PROBE = r"""
import json, os, signal, socket, subprocess, sys
box, sessions, outside, shm, parent, abstract = sys.argv[1:7]
sys.path.insert(0, box)
import slot_keeper as SK
out = {}
def t(name, fn):
    try:
        fn()
        out[name] = 'ok'
    except OSError as e:
        out[name] = type(e).__name__
out['ll'] = SK.restrict(SK.keeper_rules(sessions, os.path.dirname(os.path.abspath(SK.__file__))), need={sessions})
t('write', lambda: open(os.path.join(sessions, 'a.txt'), 'w').write('x'))
t('mkdir', lambda: os.mkdir(os.path.join(sessions, 'd')))
t('unlink', lambda: os.unlink(os.path.join(sessions, 'a.txt')))
t('symlink', lambda: os.symlink('/etc/passwd', os.path.join(sessions, 'l')))
t('fifo', lambda: os.mkfifo(os.path.join(sessions, 'f')))
t('hardlink_in', lambda: os.link(outside, os.path.join(sessions, 'h')))
t('read_outside', lambda: open(outside).read())
t('list_tmp', lambda: os.listdir('/tmp'))
t('read_shm', lambda: open(shm).read())
t('read_etc', lambda: open('/etc/hostname').read())
t('proc', lambda: (os.listdir('/proc'), open('/proc/self/status').read()))
def oom():
    fd = os.open('/proc/self/oom_score_adj', os.O_WRONLY)
    try:
        os.write(fd, b'1000')
    finally:
        os.close(fd)
t('oom', oom)
t('devnull', lambda: os.close(os.open(os.devnull, os.O_RDWR)))
def connect():
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect('\0' + abstract)
    finally:
        s.close()
t('abstract_out', connect)
t('signal_out', lambda: os.kill(int(parent), 0))
def agent():
    p = subprocess.run([sys.executable, '-I', '-B', '-c', 'print(7 * 6)'], capture_output=True, text=True,
                       env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'}, cwd=sessions, timeout=60)
    if p.stdout.strip() != '42':
        raise OSError(p.stderr[-200:])
t('exec_python', agent)
def own_child():
    c = os.fork()
    if c == 0:
        signal.pause()
        os._exit(0)
    os.kill(c, signal.SIGKILL)
    os.waitpid(c, 0)
t('signal_own_child', own_child)
print(json.dumps(out))
"""


class KeeperDomain(unittest.TestCase):
    """T12 must: a subverted keeper is held by its own Landlock domain. slot_keeper.restrict with
    keeper_rules, in a fresh process of this uid: its slot's sessions folder works (no symlink, fifo or cross-folder
    link), everything else is closed (/tmp, /dev/shm, /etc, a file beside the folder), /proc and /dev/null work, it can
    still run Python for an agent and kill its own child, and (ABI >= 6) it cannot reach an abstract socket or signal a
    process outside its domain. Same uid throughout, so each refusal is Landlock's, not the uid's."""

    def test_the_domain(self):
        import shutil
        T = tempfile.mkdtemp(prefix='cg-kdom-')
        self.addCleanup(shutil.rmtree, T, True)
        sessions = os.path.join(T, 'sessions')
        os.mkdir(sessions)
        outside = os.path.join(T, 'outside.txt')
        with open(outside, 'w') as f:
            f.write('x')
        shm = f'/dev/shm/cg-kdom-{os.getpid()}'
        with open(shm, 'w') as f:
            f.write('x')
        self.addCleanup(os.unlink, shm)
        name = f'cg-kdom-{os.getpid()}'                    # abstract: the NUL is added at bind and connect
        lst = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.addCleanup(lst.close)
        lst.bind('\0' + name)
        lst.listen(1)
        p = subprocess.run([sys.executable, '-I', '-B', '-c', _DOMAIN_PROBE, BOX, sessions, outside, shm,
                            str(os.getpid()), name], capture_output=True, text=True, timeout=120,
                           env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'}, stdin=subprocess.DEVNULL)
        self.assertEqual(p.returncode, 0, p.stderr[-800:])
        r = json.loads(p.stdout.strip().splitlines()[-1])
        ll = r.pop('ll')
        import policy
        self.assertEqual(policy.keeper_landlock_problems(ll, ll['abi']), [], ll)
        want = {'write': 'ok', 'mkdir': 'ok', 'unlink': 'ok', 'proc': 'ok', 'oom': 'ok', 'devnull': 'ok',
                'exec_python': 'ok', 'signal_own_child': 'ok', 'symlink': 'PermissionError',
                'fifo': 'PermissionError', 'hardlink_in': 'OSError', 'read_outside': 'PermissionError',
                'list_tmp': 'PermissionError', 'read_shm': 'PermissionError', 'read_etc': 'PermissionError'}
        if ll['abi'] >= 6:
            want.update(abstract_out='PermissionError', signal_out='PermissionError')
        self.assertEqual({k: r[k] for k in want}, want)


if __name__ == '__main__':
    unittest.main()
