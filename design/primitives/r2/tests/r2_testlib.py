"""Shared helpers of r2/tests (package TS3): the per-test temp folder and its path checks, fresh-interpreter children,
the E7 snapshot copy, independent E7-path checks (written here, not taken from r2_inputs) and the order runner
(normal, --shuffle SEED, --split: every test in its own interpreter, --one Class.test).

Path rule (E7_RULINGS note12, WP2 cs5c): every test's setUp makes its own temp folder under $R2_TEST_TMP (default: the
system temp folder; use an ext4 folder, never /data, since session folders hold code copies), points
CHARGEN_SESSION_BASE, TMPDIR, tempfile.tempdir and R2_TEST_ROOT into it, and asserts that every path the test writes
lies under it. No test writes anywhere else; E7's records are only ever read (copied into the temp folder).
Stray writes are caught in two ways, and only these:
  - Write log: an audit hook (WRITE_HOOK) installed in the test process when this module is imported and as the first
    statement of every direct child (each driver text Base.child runs). It records the write events listed at
    WRITE_HOOK (not calls relative to a directory fd). After each test Base checks that the test process's own writes
    all lay under its temp folder, and each test checks its children's logs, so a path global that a test failed to
    patch fails the test instead of writing into a repository tree or a record. The log does NOT see the processes a
    child starts (the sandbox's agent processes, any subprocess): grandchildren are outside it.
  - Listings: around each child, Base.child lists the tree's design/primitives (r2/, the e7 code, the dev-mode inputs)
    and the child's $R2_INPUTS and $E7_INPUTS when set (every path, kind, size, mtime and inode) before and after, and
    fails the test on any difference. That catches a write there by the child or by any process it starts. A
    grandchild's write anywhere else (outside the test's temp folder and those folders) is not detected.
"""
import argparse
import fnmatch
import hashlib
import importlib
import importlib.util
import json
import os
import random
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

os.environ['CHARGEN_LAPTOP'] = '1'          # S66: the test runner is a laptop entry point (set before sandbox loads)
HERE = os.path.dirname(os.path.abspath(__file__))           # r2/tests
R2 = os.path.dirname(HERE)                                   # r2/
PRIM = os.path.dirname(R2)                                   # design/primitives of this tree
E7_DIR = os.path.join(PRIM, 'e7')                            # E7's code: read as text, run only in E7 children
E7_INPUTS_ORIG = '/data/chargen_data/agent_tmp/wp2/e7_inputs_v3.3.1'    # read-only E7 record: only ever copied
E7_MANIFEST_MD5 = {'da20d422519959daa57097f9562bd873', 'd4cc17e5ea12944d280fb7db340de277'}   # v3.3.1, v3.3
TMP_BASE = os.path.abspath(os.environ.get('R2_TEST_TMP') or tempfile.gettempdir())
PY = sys.executable
CHILD_TIMEOUT_S = 1500
PINNED_E7 = {   # sha256 at f6e6318 (= 176f842): the files the r2 copies come from
    'e7/make_tasks.py': '9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962',
    'e7/run_e7.py': '530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17',
    'e7/sft_data.py': '792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e',
    'e7/e7_inputs.py': '4c468728d4e494a77b1fc4e89b12f9e8cf7f7ca235a26d1cdc70a1ec3f97bf75',
    'e7/tasks_small.jsonl': 'c1e3594ae2d224d8840be45fee4a1f8b17fa4dc1f1b6878f4bcac2bdc82e9d76',
    'e7/episodes_full.jsonl': 'ff5490db74fa5ef18a7228e31c101c17a944f096510d7df02e28ef868ac6e2be',
}


# ------------------------------------------------------------------------------------------------ write log
# Every write a process makes, from an audit hook installed before anything else runs in it: an open with a write flag
# (os.open and builtin open), mkdir, rename / replace, remove / unlink, rmdir, symlink, link, truncate, chmod, chown,
# utime, shutil.rmtree / copyfile / copytree / move, tempfile.mkdtemp / mkstemp. CPython 3.12 reports a default dir_fd
# as -1 (rmtree's as None); a call relative to a real directory fd is left out (shutil.rmtree's inner calls: the
# rmtree's own top folder is logged). The same text runs here (below) and first in every child (prepended to drivers).
WRITE_HOOK = r'''
import os as _wos, sys as _wsys
WROTE = []
_WFLAGS = _wos.O_WRONLY | _wos.O_RDWR | _wos.O_APPEND | _wos.O_CREAT | _wos.O_TRUNC
_WEV = {'os.mkdir': ((0,), (2,)), 'os.rename': ((0, 1), (2, 3)), 'os.remove': ((0,), (1,)), 'os.rmdir': ((0,), (1,)),
        'os.symlink': ((1,), (2,)), 'os.link': ((1,), (2, 3)), 'os.truncate': ((0,), ()), 'os.chmod': ((0,), (2,)),
        'os.chown': ((0,), (3,)), 'os.utime': ((0,), (3,)), 'shutil.rmtree': ((0,), (1,)),
        'shutil.copyfile': ((1,), ()), 'shutil.copytree': ((1,), ()), 'shutil.move': ((0, 1), ()),
        'tempfile.mkdtemp': ((0,), ()), 'tempfile.mkstemp': ((0,), ())}
def _wpath(x):
    if isinstance(x, _wos.PathLike):
        x = _wos.fspath(x)
    if isinstance(x, bytes):
        x = x.decode('utf-8', 'replace')
    return _wos.path.abspath(x) if isinstance(x, str) and x else None
def _write_hook(event, args):
    try:
        if event == 'open':
            if len(args) > 2 and isinstance(args[2], int) and args[2] & _WFLAGS:
                p = _wpath(args[0])
                if p:
                    WROTE.append(p)
        elif event in _WEV:
            paths, fds = _WEV[event]
            if any(i < len(args) and isinstance(args[i], int) and args[i] != -1 for i in fds):
                return
            for i in paths:
                p = _wpath(args[i]) if i < len(args) else None
                if p:
                    WROTE.append(p)
    except Exception:
        pass
_wsys.addaudithook(_write_hook)
'''
_W = {}
exec(WRITE_HOOK, _W)                 # this process's writes (Base checks each test's share of them)
WROTE = _W['WROTE']


def under(p, root):
    p, root = os.path.realpath(p), os.path.realpath(root)
    return p == root or p.startswith(root + os.sep)


def sha256_file(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def md5_file(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def require_lfm3():
    """At module level, before load_r2 of a module that activates r2_inputs (families, plans, drive, oracle_r2, ...):
    skip the whole test file unless the LFM3 tokenizer and chat template are there (testneeds.require_lfm3; the
    module is loaded by path, sys.path stays as it is)."""
    need = sys.modules.get('testneeds')
    if need is None:
        spec = importlib.util.spec_from_file_location('testneeds', os.path.join(os.path.dirname(os.path.dirname(PRIM)),
                                                                                 'testneeds.py'))
        need = importlib.util.module_from_spec(spec)
        sys.modules['testneeds'] = need
        spec.loader.exec_module(need)
    need.require_lfm3()


def load_r2(*names):
    """r2/ as a package loaded by path into this process, and the named modules (e.g. 'r2.r2_inputs')."""
    if 'r2' not in sys.modules:
        spec = importlib.util.spec_from_file_location('r2', os.path.join(R2, '__init__.py'),
                                                      submodule_search_locations=[R2])
        mod = importlib.util.module_from_spec(spec)
        sys.modules['r2'] = mod
        spec.loader.exec_module(mod)
    if not under(sys.modules['r2'].__file__, R2):
        raise RuntimeError(f'a different r2 is loaded: {sys.modules["r2"].__file__}')
    return [importlib.import_module(n) for n in names]


def listing(root):
    """{path relative to root: entry} of everything under root, links not followed: ('file', size, mtime_ns, inode),
    ('dir',), ('link', target) or ('other', mode); {} when root does not exist. Base.child compares one taken before
    each child with one taken after it."""
    out = {}
    if not os.path.lexists(root):
        return out
    for dp, dns, fns in os.walk(root):
        for name in sorted(dns) + sorted(fns):
            p = os.path.join(dp, name)
            rel = os.path.relpath(p, root)
            try:
                st = os.lstat(p)
            except FileNotFoundError:
                out[rel] = ('gone',)
                continue
            if stat.S_ISLNK(st.st_mode):
                out[rel] = ('link', os.readlink(p))
            elif stat.S_ISDIR(st.st_mode):
                out[rel] = ('dir',)
            elif stat.S_ISREG(st.st_mode):
                out[rel] = ('file', st.st_size, st.st_mtime_ns, st.st_ino)
            else:
                out[rel] = ('other', st.st_mode)
    return out


def listing_changes(before, after):
    """['added P', 'removed P', 'changed P'] between two listings of one folder (P relative to it)."""
    out = [f'added {p}' for p in sorted(set(after) - set(before))]
    out += [f'removed {p}' for p in sorted(set(before) - set(after))]
    out += [f'changed {p}' for p in sorted(set(before) & set(after)) if before[p] != after[p]]
    return out


def copy_tree(src, dst):
    """src copied file by file into a new dst (file bytes only: no permission bits, so the copy of a read-only record
    is writable and removable without any chmod)."""
    os.makedirs(dst)
    for dp, dns, fns in os.walk(src):
        dns.sort()
        rel = os.path.relpath(dp, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for fn in sorted(fns):
            shutil.copyfile(os.path.join(dp, fn), os.path.join(dst, rel, fn))
    return dst


# ------------------------------------------------------------------------------------------------ E7 paths (independent)
def e7_code_path(p):
    rp = os.path.realpath(p)
    return '/design/primitives/e7/' in rp + '/' or rp == '/root/e7' or rp.startswith('/root/e7/')


def e7_record_path(p):
    rp = os.path.realpath(p)
    return fnmatch.fnmatchcase(rp, '*/wp2/e7_inputs_v3.3*') or fnmatch.fnmatchcase(rp, '/root/e7/inputs_v3.3*')


def e7_snapshot_root(p):
    """The folder above p (or p) that holds E7's MANIFEST.json (by md5), else None."""
    d = os.path.realpath(p)
    while True:
        m = os.path.join(d, 'MANIFEST.json')
        if os.path.isfile(m) and md5_file(m) in E7_MANIFEST_MD5:
            return d
        up = os.path.dirname(d)
        if up == d:
            return None
        d = up


def e7_hits(res, allowed_root=None):
    """The three acceptance checks on a child's dump (and its opened paths): module files under design/primitives/e7/
    or wp2/e7_inputs_v3.3*, an 'e7_inputs' module, sys.path entries into an E7 snapshot. allowed_root: the
    equivalence test's own temp copy (r2's active inputs there)."""
    out = []
    for name, f in sorted(res['modules'].items()):
        snap = e7_snapshot_root(f)
        if e7_code_path(f) or e7_record_path(f) or (snap and not (allowed_root and under(snap, allowed_root))):
            out.append(f'module {name}: {f}')
    if 'e7_inputs' in res['names']:
        out.append('e7_inputs is loaded')
    for p in res['sys_path']:
        q = p or res.get('cwd') or ''
        snap = e7_snapshot_root(q) if q else None
        if q and (e7_code_path(q) or e7_record_path(q) or (snap and not (allowed_root and under(snap, allowed_root)))):
            out.append(f'sys.path {p}')
    for p in res.get('opened', []):
        if e7_code_path(p) or e7_record_path(p):
            out.append(f'opened {p}')
    return out


# ------------------------------------------------------------------------------------------------ base test
class Base(unittest.TestCase):
    """Per test: a new temp folder, the environment pointed into it, and the checks that every write path lies there
    (the test process's write log after each test; each child's log and the watched() listings in child())."""

    def setUp(self):
        os.makedirs(TMP_BASE, exist_ok=True)
        self._w0 = len(WROTE)
        self.tmp = tempfile.mkdtemp(prefix='r2t-', dir=TMP_BASE)
        self.addCleanup(self._assert_own_writes)      # registered first, so it runs last (after the folder's removal)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.paths = {k: os.path.join(self.tmp, k) for k in ('sessions', 'tmpdir', 'out', 'inputs', 'e7copy')}
        for k in ('sessions', 'tmpdir'):
            os.makedirs(self.paths[k])
        saved = {k: os.environ.get(k) for k in ('CHARGEN_SESSION_BASE', 'TMPDIR', 'R2_TEST_ROOT')}
        saved_tempdir = tempfile.tempdir

        def restore():
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            tempfile.tempdir = saved_tempdir
        self.addCleanup(restore)
        os.environ.update(CHARGEN_SESSION_BASE=self.paths['sessions'], TMPDIR=self.paths['tmpdir'],
                          R2_TEST_ROOT=self.tmp)
        tempfile.tempdir = self.paths['tmpdir']
        for k in ('R2_INPUTS', 'R2_INPUTS_PIN', 'R2_INPUTS_MODE', 'E7_INPUTS'):
            self.assertNotIn(k, os.environ, f'{k} is set in the test environment')
        self.assert_paths()

    def assert_paths(self, extra=()):
        """Every path this test writes lies under its temp folder (and that folder under TMP_BASE, off the repo)."""
        self.assertTrue(under(self.tmp, TMP_BASE))
        self.assertFalse(under(self.tmp, PRIM), self.tmp)
        self.assertFalse(self.tmp.startswith('/data/chargen_data/') and
                         not self.tmp.startswith('/data/chargen_data/agent_tmp/ts/'), self.tmp)
        for name, p in list(self.paths.items()) + [('CHARGEN_SESSION_BASE', os.environ['CHARGEN_SESSION_BASE']),
                                                   ('TMPDIR', os.environ['TMPDIR']),
                                                   ('R2_TEST_ROOT', os.environ['R2_TEST_ROOT']),
                                                   ('tempfile.gettempdir()', tempfile.gettempdir())] + list(extra):
            self.assertTrue(under(p, self.tmp), f'{name} = {p} is not under the test folder {self.tmp}')

    def writes_outside(self, paths):
        """The written paths (a write log) that lie outside this test's temp folder (os.devnull aside)."""
        return sorted({p for p in paths if p != os.devnull and not under(p, self.tmp)})

    def _assert_own_writes(self):
        self.assertEqual(self.writes_outside(WROTE[self._w0:]), [], f'the test wrote outside {self.tmp}')

    def assert_child_writes(self, res):
        """A child's write log (its dump's 'wrote') lies under this test's temp folder."""
        self.assertIsInstance(res.get('wrote'), list, 'the child sent no write log')
        self.assertEqual(self.writes_outside(res['wrote']), [], f'the child wrote outside {self.tmp}')

    def child_env(self, **extra):
        env = {k: v for k, v in os.environ.items() if k not in ('R2_INPUTS', 'R2_INPUTS_PIN', 'R2_INPUTS_MODE',
                                                                 'E7_INPUTS', 'PYTHONPATH', 'PYTHONHOME')}
        env.update(CHARGEN_LAPTOP='1', CHARGEN_SESSION_BASE=self.paths['sessions'], TMPDIR=self.paths['tmpdir'],
                   R2_TEST_ROOT=self.tmp)
        env.update(extra)
        for k in ('CHARGEN_SESSION_BASE', 'TMPDIR', 'R2_TEST_ROOT'):
            self.assertTrue(under(env[k], self.tmp), k)
        return env

    def watched(self, env):
        """The folders Base.child lists before and after a child: the tree's design/primitives (r2/, the e7 code and
        the dev-mode inputs) and the child's $R2_INPUTS and $E7_INPUTS, when set."""
        return list(dict.fromkeys([PRIM] + [os.path.abspath(env[k]) for k in ('R2_INPUTS', 'E7_INPUTS') if env.get(k)]))

    def child(self, code, args, out_name, **env):
        """Run code (a driver text) in a fresh `python -I -B -c` with cwd = the temp folder; return its JSON dump.
        Fails if any watched() folder changed while the child ran (a write by the child or by any process it
        started: the write log sees the child only)."""
        out = os.path.join(self.tmp, out_name)
        self.assert_paths([('child output', out)])
        cenv = self.child_env(**env)
        roots = self.watched(cenv)
        before = {root: listing(root) for root in roots}
        r = subprocess.run([PY, '-I', '-B', '-c', code] + list(args) + [out], cwd=self.tmp, env=cenv,
                           capture_output=True, text=True, timeout=CHILD_TIMEOUT_S)
        changed = [f'{root}: {c}' for root in roots for c in listing_changes(before[root], listing(root))]
        if changed:
            raise AssertionError(f'a watched folder changed while the child ran (the child or a process it started '
                                 f'wrote there; child rc {r.returncode}): ' + '; '.join(changed[:20]))
        if r.returncode != 0:
            raise AssertionError(f'child failed ({r.returncode}): {r.stderr[-3000:]}')
        with open(out, encoding='utf-8') as f:
            return json.load(f)

    def e7_copy(self):
        """E7's v3.3.1 inputs copied into this test's folder (the record itself is only read)."""
        dst = self.paths['e7copy']
        self.assert_paths([('e7 copy', dst)])
        copy_tree(E7_INPUTS_ORIG, dst)
        self.assertIn(md5_file(os.path.join(dst, 'MANIFEST.json')), E7_MANIFEST_MD5)
        return dst


# ------------------------------------------------------------------------------------------------ order runner
def _tests(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from _tests(t)
        else:
            yield t


def main(module, argv=None):
    """Run module's tests: in file order, --shuffle SEED (one shuffled order over all tests), --split (each test in
    its own fresh interpreter, in file or --shuffle order), --one Class.test, -k substring."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--shuffle', type=int, metavar='SEED')
    ap.add_argument('--split', action='store_true')
    ap.add_argument('--one', metavar='CLASS.TEST')
    ap.add_argument('-k', dest='pattern')
    args = ap.parse_args(argv)
    tests = list(_tests(unittest.TestLoader().loadTestsFromModule(module)))
    name = lambda t: t.id().split('.', 1)[1]     # noqa: E731  'Class.test'
    if args.pattern:
        tests = [t for t in tests if args.pattern in t.id()]
    if args.one:
        tests = [t for t in tests if name(t) == args.one]
        if len(tests) != 1:
            print(f'no test {args.one}')
            return 2
    if args.shuffle is not None:
        random.Random(args.shuffle).shuffle(tests)
    print('order:', ' '.join(name(t) for t in tests), flush=True)
    if args.split:
        bad = []
        for t in tests:
            r = subprocess.run([PY, '-I', '-B', module.__file__, '--one', name(t)], timeout=CHILD_TIMEOUT_S + 300)
            print(f'split {name(t)}: rc {r.returncode}', flush=True)
            if r.returncode:
                bad.append(name(t))
        print('SPLIT', 'FAIL' if bad else 'OK', len(tests), 'tests', bad, flush=True)
        return 1 if bad else 0
    res = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(tests))
    return 0 if res.wasSuccessful() else 1
