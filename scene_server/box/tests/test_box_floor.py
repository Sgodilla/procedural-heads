"""P22 process test P1 (PREREG_P22 draft 1 section 5.2; Q3 musts): the trusted floor, for real.

A child Python runs under trusted_exec.py (the floor applied before exec): every non-Unix socket family, io_uring,
ptrace and process_vm_readv are refused; socketpair(AF_UNIX) and a pathname Unix socket work; a grandchild it execs
keeps the floor; NoNewPrivs is 1. An IP socket inherited by the wrapper is refused before anything runs (exit 2), and
inet_fds() finds one in the scan. Laptop uid only; no namespace, no network traffic (no connect is ever made).
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest

BOX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BOX not in sys.path:
    sys.path.insert(0, BOX)

import trusted_exec as TE  # noqa: E402

TE_PATH = os.path.join(BOX, 'trusted_exec.py')
PROBE = r'''
import ctypes, json, os, socket, sys, tempfile
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
r = {}
for name, fam, typ in (('inet', socket.AF_INET, socket.SOCK_STREAM), ('inet6', socket.AF_INET6, socket.SOCK_DGRAM),
                       ('netlink', socket.AF_NETLINK, socket.SOCK_RAW), ('packet', 17, socket.SOCK_RAW),
                       ('vsock', 40, socket.SOCK_STREAM)):
    try:
        socket.socket(fam, typ).close(); r[name] = 'OPEN'
    except OSError as e:
        r[name] = e.errno
try:
    a, b = socket.socketpair(); a.close(); b.close(); r['socketpair_unix'] = 'OPEN'
except OSError as e:
    r['socketpair_unix'] = e.errno
d = tempfile.mkdtemp(prefix='cgfloor-')
try:
    s = socket.socket(socket.AF_UNIX); s.bind(os.path.join(d, 's')); s.listen(1)
    c = socket.socket(socket.AF_UNIX); c.connect(os.path.join(d, 's')); c.close(); s.close()
    r['pathname_unix'] = 'OPEN'
except OSError as e:
    r['pathname_unix'] = e.errno
finally:
    for f in os.listdir(d):
        os.unlink(os.path.join(d, f))
    os.rmdir(d)
buf = ctypes.create_string_buffer(120)
r['io_uring_setup'] = 'OPEN' if libc.syscall(425, 1, buf) >= 0 else ctypes.get_errno()
r['ptrace_attach_parent'] = 'OPEN' if libc.syscall(101, 16, os.getppid(), 0, 0) == 0 else ctypes.get_errno()
r['process_vm_readv'] = 'OPEN' if libc.syscall(310, os.getppid(), 0, 0, 0, 0, 0) >= 0 else ctypes.get_errno()
r['nnp'] = [l.split()[1] for l in open('/proc/self/status') if l.startswith('NoNewPrivs')][0]
r['seccomp'] = [l.split()[1] for l in open('/proc/self/status') if l.startswith('Seccomp:')][0]
if len(sys.argv) > 1 and sys.argv[1] == 'outer':
    import subprocess
    r['grandchild'] = json.loads(subprocess.run([sys.executable, '-I', '-B', '-c', sys.argv[2]],
                                                capture_output=True, text=True, timeout=60).stdout)
print(json.dumps(r))
'''
EPERM = 1


class FloorProcess(unittest.TestCase):
    def run_floor(self, *extra, pass_fds=()):
        argv = [sys.executable, '-I', '-B', TE_PATH, '--', sys.executable, '-I', '-B', '-c', PROBE, *extra]
        return subprocess.run(argv, capture_output=True, text=True, timeout=120, pass_fds=pass_fds,
                              env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'})

    def check(self, r, where):
        for k in ('inet', 'inet6', 'netlink', 'packet', 'vsock', 'io_uring_setup', 'ptrace_attach_parent',
                  'process_vm_readv'):
            self.assertEqual(r[k], EPERM, f'{where}: {k} must be refused with EPERM, got {r[k]!r}')
        self.assertEqual(r['socketpair_unix'], 'OPEN', where)
        self.assertEqual(r['pathname_unix'], 'OPEN', where)
        self.assertEqual(r['nnp'], '1', where)
        self.assertEqual(r['seccomp'], '2', where)

    def test_floor_holds_in_child_and_grandchild(self):
        p = self.run_floor('outer', PROBE)
        self.assertEqual(p.returncode, 0, p.stderr[-800:])
        r = json.loads(p.stdout)
        self.check(r, 'child')
        self.check(r['grandchild'], 'grandchild')

    def test_without_the_floor_the_probe_sees_open_sockets(self):
        """Control: the same probe outside the floor opens an IP socket (else the test above proves nothing)."""
        with open('/proc/self/status') as f:
            mode = [l.split()[1] for l in f if l.startswith('Seccomp:')][0]
        if mode != '0':
            self.skipTest(f'this process already runs under a seccomp filter (Seccomp {mode}, for example a '
                          "container's default profile), so the control cannot show a process without one")
        p = subprocess.run([sys.executable, '-I', '-B', '-c', PROBE], capture_output=True, text=True, timeout=60)
        r = json.loads(p.stdout)
        self.assertEqual(r['inet'], 'OPEN')
        self.assertEqual(r['seccomp'], '0')

    def test_an_inherited_ip_socket_is_refused_before_exec(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(s.close)
        p = self.run_floor(pass_fds=(s.fileno(),))
        self.assertEqual(p.returncode, 2, p.stdout[-300:])
        self.assertIn('non-Unix socket', p.stderr)
        self.assertEqual(p.stdout, '', 'the program never ran')

    def test_an_inherited_unix_socket_is_fine(self):
        a, b = socket.socketpair()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        p = self.run_floor(pass_fds=(a.fileno(),))
        self.assertEqual(p.returncode, 0, p.stderr[-800:])

    def test_inet_fds_scan(self):
        s = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        self.addCleanup(s.close)
        u = socket.socket(socket.AF_UNIX)
        self.addCleanup(u.close)
        found = dict(TE.inet_fds())
        self.assertIn(s.fileno(), found)
        self.assertEqual(found[s.fileno()], socket.AF_INET6)
        self.assertNotIn(u.fileno(), found)
        with tempfile.TemporaryFile() as f:
            self.assertNotIn(f.fileno(), dict(TE.inet_fds()))

    def test_close_fds_default_does_not_leak(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(s.close)
        p = self.run_floor()                                    # subprocess's default close_fds=True
        self.assertEqual(p.returncode, 0, p.stderr[-800:])


if __name__ == '__main__':
    unittest.main()
