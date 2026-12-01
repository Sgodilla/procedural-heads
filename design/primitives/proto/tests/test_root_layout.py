"""The episode folders under a root harness, run for real (sandbox.Child._spawn's euid 0 branch; post-E7 queue item s).

On a rented box the harness runs as root and every agent process drops to uid 65534 (lockdown.apply). The server makes
work/out as the harness (server.py dirs()), so a root harness must give it to uid 65534 as it gives work itself
(sandbox._give_dir: opened with O_NOFOLLOW and changed through its fd; a link or a file at work/out is left alone, and a
missing one is no error). The base folder of the sessions stays as the box runner made it (0711). This laptop is
not root, so TestRootLayout runs a small harness as uid 0 in a user + mount namespace: `unshare --user --map-root-user
--map-users=1:<subuid>:65535 --map-groups=1:<subgid>:65535 --mount` (newuidmap/newgidmap with the user's /etc/subuid and
/etc/subgid ranges), so uid 65534 is a mapped uid and the chown to it and the child's drop to it happen for real (the
method of e7/test_e7_box.py TestRootLayout, change set 3). Inside the namespace only:
  - a private tmpfs on a fresh empty folder holds the session base (0711, as the box runner makes it), TMPDIR (1777)
    and the episode lock, so the root harness writes nothing outside it and no file of a subordinate uid is left;
  - each folder that other users cannot enter (the 0700 home) is covered by a 0711 folder that holds bind mounts of
    the Python install and this primitives folder only, so uid 65534 can reach them.
The inner harness (this file with --inner) starts real kernel children of the prototype under test (PROTO_DIR, as
common.py) and prints one JSON report; TestRootLayout checks it. TestWorkOutLaptop is the same write on the laptop path.
Skipped where unshare, newuidmap, newgidmap, mount, install or bash is missing from NS_PATH (the fixed PATH of both
namespace commands), the account (its passwd name or uid) has no subordinate uid or gid range of 65535, a namespace
with a tmpfs mount does not start, the Python install or the primitives folder is closed to other users, or the suite
itself runs as root."""
import json
import os
import pwd
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, PROTO, SandboxCase  # noqa: E402

AGENT = 65534
MARK = '@@ROOT_LAYOUT '
NS_PATH = '/usr/bin:/bin:/usr/sbin:/sbin'


def _ns_env(**more):
    """The one environment of every namespace command, setUp's probe and run_inner alike (R1-N9): a fixed PATH, the
    one setUp finds the tools on, so unshare's newuidmap and newgidmap resolve the same way in both."""
    return dict({'PATH': NS_PATH, 'LANG': 'C.UTF-8'}, **more)


def _subid_start(path, user, uid):
    """First id of the user's subordinate range in /etc/subuid or /etc/subgid if it holds at least 65535 ids."""
    try:
        with open(path) as fh:
            for line in fh:
                f = line.strip().split(':')
                if len(f) == 3 and f[0] in (user, str(uid)) and f[1].isdigit() and f[2].isdigit() and \
                        int(f[2]) >= 65535:
                    return int(f[1])
    except OSError:
        pass
    return None


def _open_to_others(path):
    return bool(os.stat(path).st_mode & 0o001)


def _covers(needed):
    """{closed folder: [needed paths under it]}: for each needed path, the topmost folder on the way to it that other
    users cannot enter. None if a needed path is itself closed (a cover could not open it), whether or not a folder
    above it is closed too (R1-N10: every needed path is checked, not only those under open folders)."""
    out = {}
    for p in sorted(set(needed), key=len):
        if not _open_to_others(p):
            return None
        if any(p == q or p.startswith(q + os.sep) for qs in out.values() for q in qs):
            continue
        parts = p.split(os.sep)
        for i in range(2, len(parts)):
            a = os.sep.join(parts[:i])
            if not _open_to_others(a):
                out.setdefault(a, []).append(p)
                break
    return out


def _inner(T):
    """As uid 0 in the namespace: real kernel children of PROTO_DIR's prototype; one JSON report on stdout."""
    import common
    import sandbox
    from kernel import Kernel

    def lay(d):
        out = {}
        for k, p in (('base', os.path.dirname(d['root'])), ('root', d['root']), ('lib', d['lib']), ('task', d['task']),
                     ('renders', d['renders']), ('work', d['work']), ('out', os.path.join(d['work'], 'out'))):
            try:
                st = os.lstat(p)
            except FileNotFoundError:
                out[k] = None
                continue
            kind = 'link' if os.path.islink(p) else ('dir' if os.path.isdir(p) else 'file')
            out[k] = {'mode': st.st_mode & 0o7777, 'uid': st.st_uid, 'gid': st.st_gid, 'kind': kind}
        return out

    def respawn(srv):
        try:
            sandbox.Child(srv, 'kernel', timeout=20.0).kill()
            return 'ok'
        except Exception as e:
            return f'{type(e).__name__}: {e}'[:300]

    with open('/proc/self/uid_map') as fh:
        rep = {'euid': os.geteuid(), 'uid_map': ' '.join(fh.read().split()), 'sandbox': sandbox.__file__}
    srv = common.new_server()
    try:
        d = srv.dirs()
        rep['before'] = lay(d)
        k = Kernel(srv, timeout=20.0)
        r = k.run('import os\nprint("ids", os.getuid(), os.getgid())')
        rep['child_ids'] = r['text'].splitlines()[0] if r['ok'] else r['text'][-300:]
        rep['box'] = {key: sandbox.box_self_test().get(key) for key in ('ok', 'euid', 'child_uid', 'box')}
        rep['after'] = lay(d)
        r = k.run('open("w.txt", "w").write("w")\nprint(open("w.txt").read())')
        rep['work_write'] = [r['ok'], r['text'][-300:]]
        r = k.run('import os\nos.makedirs("out/sub", exist_ok=True)\nopen("out/sub/o.txt", "w").write("o")\n'
                  'print(open("out/sub/o.txt").read(), sorted(os.listdir("out")))')
        rep['out_write'] = [r['ok'], r['text'][-300:]]
        rep['refused'] = {}
        for name in ('root', 'lib', 'task', 'renders'):
            r = k.run(f'open({os.path.join(d[name], "x.txt")!r}, "w").write("x")')
            rep['refused'][name] = (not r['ok']) and 'PermissionError' in r['text']
        r = k.run(f'open({os.path.join(os.path.dirname(d["root"]), "x.txt")!r}, "w").write("x")')
        rep['refused']['base'] = (not r['ok']) and 'PermissionError' in r['text']
        r = k.run('import shutil\nshutil.rmtree("out")')
        rep['agent_removed_out'] = r['ok']
        rep['respawn_no_out'] = respawn(srv)
        r = k.run('open("out", "w").write("a file, not a folder")')
        rep['agent_file_at_out'] = r['ok']
        rep['respawn_file_at_out'] = respawn(srv)
        # R1-N12: the harness's own 0600 file (uid 0) at work/out, where a chown, which O_DIRECTORY prevents, would
        # show (the agent's file above is uid 65534's already)
        os.unlink(os.path.join(d['work'], 'out'))
        os.close(os.open(os.path.join(d['work'], 'out'), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        rep['respawn_root_file_at_out'] = respawn(srv)
        st = os.lstat(os.path.join(d['work'], 'out'))
        rep['root_file_at_out'] = {'mode': st.st_mode & 0o7777, 'uid': st.st_uid, 'gid': st.st_gid,
                                   'file': os.path.isfile(os.path.join(d['work'], 'out'))}
        os.unlink(os.path.join(d['work'], 'out'))          # the agent cannot make a link (Landlock); the harness can
        target = os.path.join(T, 'tmp', 'link-target')
        os.mkdir(target, 0o700)
        os.symlink(target, os.path.join(d['work'], 'out'))
        rep['respawn_link_at_out'] = respawn(srv)
        st = os.stat(target)
        rep['link_target'] = {'mode': st.st_mode & 0o7777, 'uid': st.st_uid, 'gid': st.st_gid}
        rep['end'] = lay(d)
    finally:
        srv.close()
    print(MARK + json.dumps(rep, default=str), flush=True)


class TestRootLayout(unittest.TestCase):
    def setUp(self):
        if os.geteuid() == 0:
            self.skipTest('the suite runs as root: this test makes its own root in a user namespace')
        uid = os.getuid()
        try:
            user = pwd.getpwuid(uid).pw_name             # the account's name, not $USER (R1-N9)
        except KeyError:                                  # no passwd entry: /etc/subuid is matched by uid only
            user = ''
        sub, subg = _subid_start('/etc/subuid', user, uid), _subid_start('/etc/subgid', user, uid)
        tools = {t: shutil.which(t, path=NS_PATH) for t in ('unshare', 'newuidmap', 'newgidmap', 'mount', 'install',
                                                            'bash')}
        if not all(tools.values()) or sub is None or subg is None:
            self.skipTest(f'needs unshare, newuidmap, newgidmap, mount, install and bash on {NS_PATH} and a '
                          'subordinate uid and gid range of 65535 for this user in /etc/subuid and /etc/subgid')
        needed = [os.path.realpath(p) for p in (sys.base_prefix, sys.prefix, HERE, PROTO,
                                                os.path.dirname(os.path.abspath(__file__)))]
        self.cover = _covers(needed)
        if self.cover is None:
            self.skipTest('the Python install or the primitives folder is closed to other users')
        tmp = tempfile.gettempdir()
        if not all(_open_to_others(a) for a in [os.sep.join(tmp.split(os.sep)[:i]) or os.sep
                                                for i in range(1, len(tmp.split(os.sep)) + 1)]):
            tmp = '/tmp'                                  # only the empty mount point is made there
        self.T = tempfile.mkdtemp(prefix='cg-root-', dir=tmp)
        self.addCleanup(os.rmdir, self.T)                 # only ever the empty mount point outside the namespace
        self.sub, self.tools = sub, tools
        self.ns = [tools['unshare'], '--user', '--map-root-user', f'--map-users=1:{sub}:65535',
                   f'--map-groups=1:{subg}:65535', '--mount']
        p = subprocess.run(self.ns + [tools['mount'], '-t', 'tmpfs', '-o', 'size=1m', 'cg-probe', self.T],
                           capture_output=True, timeout=30, stdin=subprocess.DEVNULL, env=_ns_env())
        if p.returncode != 0:
            self.skipTest('a user + mount namespace with a tmpfs mount does not start here')

    def run_inner(self):
        q, T = shlex.quote, self.T
        mount, inst = q(self.tools['mount']), q(self.tools['install'])
        sh = ['set -eu', f'{mount} -t tmpfs -o mode=0711,size=64m cg-root-layout {q(T)}']
        for i, (closed, paths) in enumerate(sorted(self.cover.items())):
            s = f'{T}/cover{i}'
            sh.append(f'{inst} -d -m 0711 {q(s)}')
            for p in paths:
                dst = q(s + p[len(closed):])
                sh += [f'{inst} -d -m 0711 {dst}', f'{mount} --bind {q(p)} {dst}']
            sh.append(f'{mount} --rbind {q(s)} {q(closed)}')
        sh += [f'{inst} -d -m 1777 {q(T + "/tmp")}', f'{inst} -d -m 0711 {q(T + "/sessions")}',
               f'{inst} -d -m 0700 {q(T + "/locks")}',
               f'exec {q(sys.executable)} -I -B {q(os.path.abspath(__file__))} --inner {q(T)}']
        env = _ns_env(HOME=T, TMPDIR=T + '/tmp', PROTO_DIR=PROTO, CHARGEN_SESSION_BASE=T + '/sessions',
                      CHARGEN_BOX_LOCK=T + '/locks/chargen-episode.lock')
        p = subprocess.run(self.ns + [self.tools['bash'], '-c', '\n'.join(sh)], capture_output=True, text=True,
                           timeout=300, stdin=subprocess.DEVNULL, env=env)
        lines = [x for x in p.stdout.splitlines() if x.startswith(MARK)]
        self.assertEqual(len(lines), 1, (p.returncode, p.stdout[-2000:], p.stderr[-2000:]))
        return json.loads(lines[0][len(MARK):])

    def test_agent_writes_work_out_and_nothing_else_opens(self):
        r = self.run_inner()
        self.assertEqual(r['euid'], 0)
        self.assertIn(f'0 {os.getuid()} 1 1 {self.sub} 65535', r['uid_map'])   # root = this user; 65534 is mapped
        self.assertTrue(os.path.realpath(r['sandbox']).startswith(PROTO + os.sep), r['sandbox'])
        self.assertEqual(r['child_ids'], f'ids {AGENT} {AGENT}')                 # read in the child
        self.assertEqual(r['box'], {'ok': True, 'euid': 0, 'child_uid': AGENT, 'box': True})   # from /proc, outside
        self.assertEqual(r['work_write'][0], True, r['work_write'])
        self.assertEqual(r['out_write'], [True, r['out_write'][1]], r['out_write'])
        self.assertIn("o ['sub']", r['out_write'][1])
        b, a = r['before'], r['after']
        self.assertEqual((a['work']['uid'], a['work']['gid'], a['work']['mode']), (AGENT, AGENT, 0o700))
        self.assertEqual((a['out']['uid'], a['out']['gid'], a['out']['kind']), (AGENT, AGENT, 'dir'))
        self.assertEqual(a['out']['mode'], b['out']['mode'])                     # given, not opened
        self.assertEqual(a['base'], b['base'])                                   # the base stays as the runner made it
        self.assertEqual((a['base']['uid'], a['base']['mode']), (0, 0o711))
        for k in ('root', 'lib', 'task', 'renders'):
            self.assertEqual((a[k]['uid'], a[k]['gid'], a[k]['mode']), (0, 0, 0o755), k)
        self.assertEqual(r['refused'], dict.fromkeys(('root', 'lib', 'task', 'renders', 'base'), True))
        self.assertTrue(r['agent_removed_out'] and r['agent_file_at_out'], r)
        self.assertEqual((r['respawn_no_out'], r['respawn_file_at_out'], r['respawn_link_at_out']), ('ok',) * 3, r)
        self.assertEqual(r['respawn_root_file_at_out'], 'ok', r)
        self.assertEqual(r['root_file_at_out'], {'mode': 0o600, 'uid': 0, 'gid': 0, 'file': True})  # a file: not given
        self.assertEqual(r['link_target'], {'mode': 0o700, 'uid': 0, 'gid': 0})  # a link at work/out is never followed
        self.assertEqual((r['end']['out']['kind'], r['end']['base']), ('link', b['base']))


class TestWorkOutLaptop(SandboxCase):
    def test_agent_writes_work_out(self):
        """The laptop path (one uid): the same write as TestRootLayout's, which the root path must match."""
        srv, k = self.kernel()
        r = k.run('import os\nos.makedirs("out/sub", exist_ok=True)\nopen("out/sub/o.txt", "w").write("o")\n'
                  'print(open("out/sub/o.txt").read(), sorted(os.listdir("out")))')
        self.assertTrue(r['ok'], r['text'])
        self.assertIn("o ['sub']", r['text'])


if __name__ == '__main__' and sys.argv[1:2] == ['--inner']:
    _inner(sys.argv[2])
