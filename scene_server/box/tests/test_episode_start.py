"""P22 (Q1 and Q3 musts): the episode process's start, slots.episode_start, called first by
scene_server/episode.py: PR_SET_DUMPABLE 0, no inherited IP socket (the floor's fd scan; close_fds is the other
half), and in S33 mode a slot session or a refusal. Each case runs in a fresh process (dumpable and fds are
per process). The positive attach_session case needs a root-owned start.json: test_s33_ns.py's runner covers it.
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

BOX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SS = os.path.dirname(BOX)
PY = sys.executable
PROBE = ('import sys, ctypes, os\nsys.path.insert(0, {box!r})\nimport slots\n'
         'r = slots.episode_start(dict(os.environ))\n'
         'print("session", r, "dumpable", ctypes.CDLL(None).prctl(3, 0, 0, 0, 0))')


def run(code_or_argv, env=None, pass_fds=()):
    argv = code_or_argv if isinstance(code_or_argv, list) else [PY, '-I', '-B', '-c', code_or_argv]
    e = {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'}
    e.update(env or {})
    return subprocess.run(argv, env=e, capture_output=True, text=True, timeout=60, pass_fds=pass_fds,
                          stdin=subprocess.DEVNULL)


class EpisodeStart(unittest.TestCase):
    def test_off_s33_no_session_and_not_dumpable(self):
        p = run(PROBE.format(box=BOX))
        self.assertEqual(p.returncode, 0, p.stderr[-800:])
        self.assertIn('session None dumpable 0', p.stdout)

    def test_inherited_inet_socket_refused(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(s.close)
        s.set_inheritable(True)
        p = run(PROBE.format(box=BOX), pass_fds=(s.fileno(),))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('inherited non-Unix socket', p.stderr)

    def test_inherited_unix_socket_fine(self):
        a, b = socket.socketpair()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        b.set_inheritable(True)
        p = run(PROBE.format(box=BOX), pass_fds=(b.fileno(),))
        self.assertEqual(p.returncode, 0, p.stderr[-800:])

    def test_s33_needs_a_private_tmpdir(self):
        """T12 must: in S33 mode TMPDIR must be this uid's own 0700 folder, never /tmp or a link."""
        d = tempfile.mkdtemp(prefix='cg-eptmp-')                          # 0700, ours
        self.addCleanup(shutil.rmtree, d)
        os.mkdir(os.path.join(d, 'open'), 0o755)
        os.symlink(d, os.path.join(d, 'link'))
        for t in (None, '/tmp', os.path.join(d, 'open'), os.path.join(d, 'link'), os.path.join(d, 'missing'),
                  'relative'):
            env = {'CHARGEN_S33': '1'} | ({'TMPDIR': t} if t else {})
            p = run(PROBE.format(box=BOX), env=env)
            self.assertNotEqual(p.returncode, 0, t)
            self.assertIn('TMPDIR to be a private folder', p.stderr, t)
        p = run(PROBE.format(box=BOX), env={'CHARGEN_S33': '1', 'TMPDIR': d})
        self.assertIn('S33 mode without a slot session', p.stderr)            # past the TMPDIR check
        code = ('import os, sys, tempfile\nsys.path.insert(0, {box!r})\nimport slots\nos.umask(0o022)\n'
                't = slots.private_tmp({{"TMPDIR": {d!r}}})\n'
                'print(oct(os.umask(0)), t == tempfile.gettempdir() == {d!r})').format(box=BOX, d=d)
        p = run(code)
        self.assertEqual(p.stdout.split(), ['0o27', 'True'], p.stderr[-400:])

    def test_s33_without_a_session_refused(self):
        d = tempfile.mkdtemp(prefix='cg-eptmp-')
        self.addCleanup(shutil.rmtree, d)
        p = run(PROBE.format(box=BOX), env={'CHARGEN_S33': '1', 'TMPDIR': d})
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('S33 mode without a slot session', p.stderr)

    def test_s33_start_json_must_be_roots(self):
        d = tempfile.mkdtemp(prefix='cg-epstart-')
        self.addCleanup(shutil.rmtree, d)
        sj = os.path.join(d, 'start.json')
        with open(sj, 'w') as f:
            json.dump({'slot_table': [{'slot': 0, 'uid': 61100, 'gid': 61100}], 'sessions': ['/x'], 'locks': ['/y'],
                       'agent': '/z'}, f)
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        b.set_inheritable(True)
        p = run(PROBE.format(box=BOX), env={'CHARGEN_S33': '1', 'CHARGEN_SLOT': '0', 'CHARGEN_START_JSON': sj,
                                            'CHARGEN_SLOT_SESSION_FD': str(b.fileno()), 'TMPDIR': d},
                pass_fds=(b.fileno(),))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('not a root-owned file', p.stderr)

    def test_episode_py_checks_first(self):
        """episode.py runs the check before it parses a single argument (no args: argparse would exit 2)."""
        ep = os.path.join(SS, 'episode.py')
        p = run([PY, '-I', '-B', ep])
        self.assertEqual(p.returncode, 2, p.stderr[-400:])                 # argparse: --ctl is required
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(s.close)
        s.set_inheritable(True)
        p = run([PY, '-I', '-B', ep], pass_fds=(s.fileno(),))
        self.assertIn('inherited non-Unix socket', p.stderr, p.stderr[-400:])


if __name__ == '__main__':
    unittest.main()
