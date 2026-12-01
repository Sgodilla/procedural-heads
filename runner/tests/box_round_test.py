"""Tests for the box-round layer (L1a, 16-17 Nov 2026): runner/box_round.py, box_job.py, box_probe.py, judge_setup.py,
box_netlock.py (patch 4: the network lock; it is only ever installed in a child process, never in this one).

No Vast, no ssh, no network, no box: bench/vastbox.py is replaced by runner/tests/fake_vastbox.py (same verbs, state
keys and exit codes), whose "box" is a temp folder where `ssh CMD` runs `bash -c CMD`. The probes are the real
box_probe.py text with planted answers where a test needs one (a host without Landlock, another OpenBLAS core, a gemm
shape that dies by SIGSEGV), and otherwise the real answers of this laptop (its own native regime, its own kernel).
Every path is under TMPDIR (never the repository, never ~/.local/state, never D:); TS14 (the licence guard) and the
bundle guard run for real. The module runs with a temp HOME and the modules' defaults patched to temp paths, and checks
at its end that the real stop folders did not change (l1a_isolation; review SHOULD 7).

  TMPDIR=<scratch dir> PYTHONDONTWRITEBYTECODE=1 <the lfm3-probe venv python> -I -B runner/tests/box_round_test.py [-v]
"""
import ast
import contextlib
import errno
import functools
import hashlib
import importlib.util
import io
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BR = _load('l1a_box_round_under_test', os.path.join(ROOT, 'runner', 'box_round.py'))
BP = _load('l1a_box_probe_under_test', os.path.join(ROOT, 'runner', 'box_probe.py'))
BJ = _load('l1a_box_job_under_test', os.path.join(ROOT, 'runner', 'box_job.py'))
NL = _load('l1a_box_netlock_under_test', os.path.join(ROOT, 'runner', 'box_netlock.py'))     # never lock() here
ISO_MOD = _load('l1a_isolation_for_box_round', os.path.join(HERE, 'l1a_isolation.py'))
ST = BR.ST
FAKE_VB = os.path.join(HERE, 'fake_vastbox.py')
ENTRIES = os.path.join(HERE, 'box_job_entries.py')
HARNESS = os.path.join(HERE, 'netlock_harness.py')
BOXJOB = os.path.join(ROOT, 'runner', 'box_job.py')
NETLOCK = os.path.join(ROOT, 'runner', 'box_netlock.py')
PROTO = os.path.join(ROOT, 'design', 'primitives', 'proto')
HDRI_ENTRY = 'code/scene_server/box/hdri_fetch.py:main'
if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import file_reason, needs_file  # noqa: E402

# Every bundle build runs the real licence guard (design/primitives/serverlib/licence_guard.py), which fails closed:
# without its frozen list, the list's sha256 pin and the hair-style table it checks the list against, it refuses
# every bundle. A test that builds a bundle with the real guard needs all three.
LICENCE_LIST = ('design/primitives/frozen/licence_list.json', 'design/primitives/frozen/licence_list.json.sha256')


def needs_licence_list(fn):
    fn = needs_file('mh_hair2/styles2.json', 'the stored hair-style table')(fn)
    return needs_file(LICENCE_LIST, 'the frozen licence list of the private files')(fn)
# A stand-in for scene_server/box/hdri_fetch.py:main (bundled at its path): it makes an inet socket (no connect), so
# under the lock it would crash; it waits for a gate file (args[1]) and returns args[0] as its exit status.
REAL_REDNESS = '/data/chargen_data/metahuman/p6_regions/redness_regions_v1.json'   # MetaHuman-derived: D: only
HDRI_STANDIN = """import os, socket, time


def main(argv=None):
    rest, i, argv = [], 0, list(argv or [])
    while i < len(argv):                    # the real fetch's --out (patch 5; argparse's --o, --ou too): made, dropped
        k, eq, v = argv[i].partition('=')
        if k in ('--o', '--ou', '--out'):
            v = v if eq else argv[i + 1]
            os.makedirs(v, exist_ok=True)
            i += 1 if eq else 2
            continue
        rest.append(argv[i])
        i += 1
    argv = rest
    socket.socket(socket.AF_INET, socket.SOCK_STREAM).close()
    gate = argv[1] if len(argv) > 1 else None
    t0 = time.time()
    while gate and not os.path.exists(gate) and time.time() - t0 < 60:
        time.sleep(0.05)
    return int(argv[0])
"""
BASE = tempfile.mkdtemp(prefix='l1a_box_')
RULING = 'L1a test ruling (fake vastbox only)'
RUN = 'r3a-l1a-test-1'
ISO = ISO_MOD.Isolation(BASE)
# The reviewed AW2 gemm probe (scratchpad/aw2e/port/gemm_probe.py, sha 4ad219f0): its code and shapes, pinned (NIT).
GEMM_CODE_SHA256 = 'd2033853b3372f76f1abc85d5e19c971f2cd4e4175d776a3efb50c41594d8571'
GEMM_SHAPES_SHA256 = '073cb9939e18c9654735e526a42bc0ab5c6982611e9ccccedb736ce6e1159117'


def _under(path, d):
    path, d = os.path.realpath(path), os.path.realpath(d)
    return path == d or path.startswith(d.rstrip('/') + '/')


assert not _under(BASE, ROOT), f'{BASE} is inside the repository'


def setUpModule():
    ISO.start(BR, ST)


def tearDownModule():
    try:
        ISO.stop()
    finally:
        left = procs_under(BASE)                    # patch 4 v2: nothing started under BASE outlives the module
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        shutil.rmtree(BASE, ignore_errors=True)
        if left:
            print(f'!!! box_round_test: killed {len(left)} process(es) left under {BASE} !!!', file=sys.stderr)


def procs_under(base):
    """Live pids (not zombies, not this process) whose command line names BASE (this module's mkdtemp root)."""
    out, needle = [], base.encode()
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) == os.getpid():
            continue
        try:
            with open(f'/proc/{d}/cmdline', 'rb') as f:
                if needle not in f.read():
                    continue
            with open(f'/proc/{d}/stat') as f:
                if f.read().rsplit(')', 1)[-1].split()[0] == 'Z':
                    continue
        except OSError:
            continue
        out.append(int(d))
    return out


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb' if isinstance(data, bytes) else 'w') as f:
        f.write(data)
    return path


def read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def text(path):
    with open(path) as f:
        return f.read()


def write_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f)


def file_sha(rel):
    """The git_sha seam: the working tree's bytes stand for HEAD's blob (the L1a files are not committed yet)."""
    p = os.path.join(ROOT, rel)
    return BR.sha256_file(p) if os.path.isfile(p) else None


PLANT = '''
import json as _json
_PLANT_PATH = {plant!r}


def _plant(mode):
    try:
        with open(_PLANT_PATH) as _f:
            return _json.load(_f).get(mode)
    except (OSError, ValueError):
        return None


_real_host, _real_regime = host, regime


def host():
    p = _plant('host')
    return dict(_real_host(), **p) if p else _real_host()


def regime():
    r = _real_regime()
    for k, v in (_plant('regime_base') or {{}}).items():    # off the original laptop: its kernels (Box.plant)
        if isinstance(v, dict) and isinstance(r.get(k), dict):
            r[k].update(v)
        else:
            r[k] = v
    seq = _plant('regime_seq') or []
    cf = _PLANT_PATH + '.regime_calls'
    try:
        with open(cf) as f:
            n = int(f.read())
    except (OSError, ValueError):
        n = 0
    with open(cf, 'w') as f:
        f.write(str(n + 1))
    for k, v in ((seq[n] if n < len(seq) else None) or {{}}).items():
        if isinstance(v, dict) and isinstance(r.get(k), dict):
            r[k].update(v)
        else:
            r[k] = v
    return r


_real_gemm = gemm
_SEGV = 'import os, signal; os.kill(os.getpid(), signal.SIGSEGV)'


def gemm(timeout=600.0, shapes=None, runner=None):
    p = _plant('gemm') or {{'mode': 'fast'}}
    if p['mode'] == 'real':
        return _real_gemm(timeout)

    def fast(m, K, n, t):
        if p['mode'] == 'crash' and (m, K, n) == (8, 64, 8):
            return run_shape(m, K, n, t, code=_SEGV)
        return run_shape(m, K, n, t) if K <= 64 else (0, None)
    return _real_gemm(timeout, runner=fast)
'''



_NATIVE_PROBLEMS = []


def native_regime_problems():
    """Why this machine's numpy and OpenBLAS kernels are not the original laptop's (BR.LAPTOP_NATIVE); [] there.
    Probed once, the way test_laptop_native_is_this_laptop_s probes."""
    if not _NATIVE_PROBLEMS:
        import subprocess
        env = dict(os.environ)
        for k in BR.NATIVE_UNSET:
            env.pop(k, None)
        env['OPENBLAS_NUM_THREADS'] = '1'
        out = subprocess.run([sys.executable, '-I', '-B', os.path.join(ROOT, 'runner', 'box_probe.py'), 'regime'],
                             capture_output=True, text=True, env=env).stdout
        _NATIVE_PROBLEMS.append(BR.regime_problems(BR.parse_probe(out, 'regime')))
    return _NATIVE_PROBLEMS[0]


def box_regime_base():
    """The fake box's regime answer on a machine whose CPU kernels are not the original laptop's: the laptop's
    (BR.LAPTOP_NATIVE, and the AVX-512 features Blender needs), planted under any regime_seq a test plants. The fake
    box is this machine, so without it every round test would stop at REGIME_MISMATCH there; the tests about the
    kernels themselves use on_the_original_laptop. On the original laptop: nothing (the real answers)."""
    if not native_regime_problems():
        return {}
    ln = BR.LAPTOP_NATIVE
    feats = dict({k: True for k in BR.BLENDER_NEED}, **{k: False for k in BR.BLENDER_REFUSE})
    return {'regime_base': {'numpy': ln['numpy'], 'baseline': list(ln['baseline']),
                            'dispatch_on': list(ln['dispatch_on']), 'blas': {'core': ln['core']},
                            'features': feats}}


def on_the_original_laptop(fn):
    """Run the test only on a machine whose CPU kernels are the original laptop's: it compares them with
    BR.LAPTOP_NATIVE, the regime the rented boxes were checked against, so it cannot pass anywhere else."""
    @functools.wraps(fn)
    def run(self, *a, **k):
        p = native_regime_problems()
        if p:
            self.skipTest("compares this machine's CPU kernels with the original laptop's (runner/box_round.py "
                          'LAPTOP_NATIVE), so it passes only there: ' + '; '.join(p))
        return fn(self, *a, **k)
    return run


class Box:
    """One fake box: folders, the fake vastbox's settings and the planted probe answers."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.box = os.path.join(tmp, 'box')
        self.root = os.path.join(self.box, 'root')
        self.w = os.path.join(self.root, 'l1a')
        self.cg = os.path.join(self.box, 'sys', 'fs', 'cgroup')
        write(os.path.join(self.cg, 'cpu.max'), '1600000 100000\n')
        write(os.path.join(self.cg, 'pids.max'), '4096\n')
        write(os.path.join(self.cg, 'memory.max'), 'max\n')
        self.fake = os.path.join(tmp, 'fake')
        os.makedirs(self.fake)
        self.bin = os.path.join(tmp, 'bin')
        self.smi('NVIDIA H100 80GB HBM3, 81559, 580.65')
        self.conf = write(os.path.join(self.fake, 'conf.json'), json.dumps({
            'box': self.box, 'timer_root': self.root, 'calls': os.path.join(self.fake, 'calls.jsonl'),
            'faults': os.path.join(self.fake, 'faults.json'), 'procs': os.path.join(self.fake, 'procs'),
            'path': self.bin, 'dph': 0.42, 'machine_id': 9001,
            'owner': f'{os.getpid()}:{start_time(os.getpid())}'}))        # the fakes end when this process does
        self.plant_path = os.path.join(self.fake, 'plant.json')
        self.probe = write(os.path.join(self.fake, 'box_probe_planted.py'), self.planted_probe())
        self.faults({})
        self.plant({})

    def planted_probe(self):
        with open(os.path.join(ROOT, 'runner', 'box_probe.py')) as f:
            src = f.read()
        tail = "if __name__ == '__main__':"
        assert src.count(tail) == 1
        return src.replace(tail, PLANT.format(plant=self.plant_path) + '\n\n' + tail)

    def smi(self, line):
        write(os.path.join(self.bin, 'nvidia-smi'), f'#!/bin/bash\necho "{line}"\n')
        os.chmod(os.path.join(self.bin, 'nvidia-smi'), 0o755)

    def faults(self, F):
        write(os.path.join(self.fake, 'faults.json'), json.dumps(F))

    def plant(self, P):
        write(self.plant_path, json.dumps(dict(box_regime_base(), **P)))
        if os.path.exists(self.plant_path + '.regime_calls'):
            os.remove(self.plant_path + '.regime_calls')

    def calls(self):
        p = os.path.join(self.fake, 'calls.jsonl')
        if not os.path.exists(p):
            return []
        with open(p) as f:
            return [json.loads(x) for x in f]

    def stop_all(self):
        """Stop the processes this fake started (by pid, only while their command line is still ours), then any
        process whose command line names this box's own folders (a fake watchdog or timer, a job left running)."""
        p = os.path.join(self.fake, 'procs')
        pids = []
        if os.path.exists(p):
            with open(p) as f:
                pids = [int(x) for x in f if x.strip()]
        for pid in pids:
            try:
                with open(f'/proc/{pid}/cmdline', 'rb') as f:
                    cmd = f.read()
                if b'vast_watchdog.py' in cmd or b'deadline_epoch' in cmd:
                    os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        for pid in self.ours():
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    def ours(self, fakes_only=False):
        """Live pids (not zombies) whose command line names this box's fake folder (its watchdog file, its timer's
        procs path) or, unless fakes_only, its box folder (a job). Never another test's: the folders are mkdtemp's."""
        needles = [self.fake.encode()] + ([] if fakes_only else [self.box.encode()])
        out = []
        for d in os.listdir('/proc'):
            if not d.isdigit() or int(d) == os.getpid():
                continue
            try:
                with open(f'/proc/{d}/cmdline', 'rb') as f:
                    cmd = f.read()
            except OSError:
                continue
            if any(n in cmd for n in needles) and self.alive(int(d)):
                out.append(int(d))
        return out

    def alive(self, pid):
        try:
            with open(f'/proc/{int(pid)}/stat') as f:
                return f.read().rsplit(')', 1)[-1].split()[0] != 'Z'
        except (OSError, TypeError, ValueError):
            return False


def start_time(pid):
    """/proc/PID/stat's starttime (field 22): with the pid, it names one process for good."""
    with open(f'/proc/{pid}/stat') as f:
        return f.read().rsplit(')', 1)[1].split()[19]


def stop_box(test, B):
    """A cleanup (patch 4 v2): stop every process of fake box B, then check that no fake watchdog or timer of it
    outlives the test (a test fails if one does; it is killed either way)."""
    B.stop_all()
    t0 = time.time()
    while B.ours(fakes_only=True) and time.time() - t0 < 5:
        time.sleep(0.1)
    left = B.ours(fakes_only=True)
    for pid in left:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    if left:
        test.fail(f'fake watchdog or timer process(es) {left} outlived the test')


class Case(unittest.TestCase):
    ROLE = 'train'

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='t_', dir=BASE)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.B = Box(self.tmp)
        self.addCleanup(stop_box, self, self.B)
        self.home = os.path.join(self.tmp, 'home')
        self.d_root = os.path.join(self.tmp, 'D')
        self.data = os.path.join(self.d_root, 'box_round')
        os.makedirs(self.data)
        self.key = write(os.path.join(self.tmp, 'keys', 'id_test'), 'not a key\n')
        self.credits = [100.0, 99.75]
        self.stops = ST.StopStore(home=os.path.join(self.tmp, 'stops'), mirror=False)
        self.cfg = self.config()
        p = mock.patch.dict(os.environ, {'FAKE_VB_CONF': self.B.conf})
        p.start()
        self.addCleanup(p.stop)
        old = signal.signal(signal.SIGINT, signal.default_int_handler)   # NIT: also when SIGINT came in ignored
        self.addCleanup(signal.signal, signal.SIGINT, old)
        for p in (self.tmp, self.home, self.data):
            self.assertFalse(_under(p, ROOT))
        self.sessions = contextlib.ExitStack()                # patch 4, NIT 2: the steps run inside session() only
        self.addCleanup(self.close_sessions)                  # (runs before B.stop_all: cleanups are LIFO)

    def hold(self, r):
        """Open r's session() for the rest of the test (as the reader tests' Judge does); closed at cleanup, where a
        live box is torn down ('session done')."""
        with self.quiet():
            self.sessions.enter_context(r.session(RULING))
        return r

    def close_sessions(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.sessions.close()

    def config(self, **kw):
        args = dict(home=self.home, data_root=self.data, d_root=self.d_root, vastbox=FAKE_VB, python=sys.executable,
                    ssh_key=self.key, box_w=self.B.w, box_python=sys.executable, timer_root=self.B.root,
                    cgroup_root=self.B.cg, stops=self.stops, credit=self.credit, adopt_running=lambda: '',
                    sleep=lambda s: None, git_sha=file_sha, probe=self.B.probe,
                    ssh_argv=lambda st, cmd: ['bash', '-c', cmd],
                    env_mnt=os.path.join(self.B.root, 'fake_mnt_d'))     # never the laptop's /data (link_env)
        args.update(kw)
        return BR.Config(**args)

    def credit(self, env=None):
        return self.credits.pop(0) if self.credits else None

    def quiet(self):
        return contextlib.redirect_stdout(io.StringIO())

    def opened(self, role=None, run=RUN, session=True):
        r = BR.BoxRound.open(self.cfg, run, role or self.ROLE, RULING)
        return self.hold(r) if session else r

    def rented(self, role=None, **kw):
        r = self.opened(role)
        with self.quiet():
            r.rent(RULING, gpu='RTX 5090', **kw)
        return r

    def checked(self, role=None, **kw):
        r = self.rented(role)
        with self.quiet():
            r.check(RULING, **kw)
        return r

    def bundle(self, role, name, items, **kw):
        d = os.path.join(self.data, 'bundles', role)
        if os.path.exists(os.path.join(d, f'{name}.json')):          # a bundle is built once
            return BR.load_bundle(os.path.join(d, f'{name}.json'))
        return BR.build_bundle(role, name, items, d, git_sha=file_sha, **kw)

    def tools(self, role=None):
        return self.bundle(role or self.ROLE, 'l1a_tools', BR.tools_items(ROOT))

    def entries(self, role=None, name='entries'):
        return self.bundle(role or self.ROLE, name, [(ENTRIES, 'code/runner/tests/box_job_entries.py')])

    def staged(self, role=None):
        r = self.checked(role)
        with self.quiet():
            r.stage(self.tools(role), RULING)
            r.stage(self.entries(role), RULING)
        return r

    def wait_job(self, r, job, limit=60):
        t0 = time.time()
        while time.time() - t0 < limit:
            p = r.poll(job)
            if p['state'] != 'running':
                return p
            time.sleep(0.2)
        self.fail(f'job {job} did not end in {limit} s')

    def events(self, r):
        return [e['ev'] for e in r.events]

    def kill_job(self, job):
        """SIGKILL a job of the fake box (a process this test started), by the pid its launch wrote."""
        with open(os.path.join(self.B.w, 'jobs', job, 'pid')) as f:
            pid = int(f.read())
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def teardown(self, r):
        with self.quiet():
            return r.teardown('test end', RULING)


# ===================================================================================================== pure functions
class TestPure(unittest.TestCase):
    def test_command_problem(self):
        for c in ('pkill -f x', 'killall python', 'apt-get install x', 'apt install x', 'dpkg -i x', 'reboot',
                  'shutdown -h now', 'systemctl stop x', 'scp a b', 'rsync -a a b', 'git pull', 'cd x; git log'):
            with self.subTest(c):
                self.assertIsNotNone(BR.command_problem(c))
        for c in ('sha256sum a', 'echo digit', 'tar xf a.tar -C b', 'nvidia-smi', 'kill -0 12', 'mkdir -p x/apt_cache'):
            with self.subTest(c):
                self.assertIsNone(BR.command_problem(c))
        self.assertIsNotNone(BR.command_problem(''))
        with open(os.path.join(ROOT, 'runner', 'box_probe.py')) as f:
            self.assertIsNone(BR.command_problem(f.read()))          # the probe text itself can be sent

    def test_r3a_name_refusal(self):
        for p in ('code/mh_trial/ue/presets_meta.json', 'mh/Presets_Meta.json', 'x/DiffLocks_a/b.npz',
                  'x/difflocks/b.json', 'mh/hair/smplx_base.ply', 'a/famos_fit.npz', 'a/FLAME2023.pkl',
                  'data/mpi/a.json', 'a/nersemble_data/b', 'scalp.ply'):
            with self.subTest(p):
                self.assertTrue(BR.r3a_name_problems(p))
        for p in ('code/runner/box_job.py', 'data/keep/r/k0000/' + 'a' * 64 + '.jpg', 'code/mh_trial/ue/presets.py',
                  'mh/lib/impish.json'):
            with self.subTest(p):
                self.assertEqual(BR.r3a_name_problems(p), [])

    def test_extension_decision(self):
        kw = dict(max_hours=2.0, max_usd=1.0)
        t0 = 1_000_000.0
        self.assertEqual(BR.extension_decision(t0 + 600, t0, t0 + 3600, 0.4, True, **kw)[0], 'wait')
        self.assertEqual(BR.extension_decision(t0 + 7200, t0, t0 + 9000, 0.4, True, **kw)[0], 'stop')   # hours
        d = BR.extension_decision(t0 + 3600, t0, t0 + 4000, 0.9, True, **kw)
        self.assertEqual(d[0], 'stop')                                                                 # USD 0.9 + ...
        self.assertEqual(BR.extension_decision(t0 + 3000, t0, t0 + 3600, 0.4, False, **kw),
                         ('stop', 'no progress since the last extension (heartbeat, counters and steps unchanged)'))
        d = BR.extension_decision(t0 + 3000, t0, t0 + 3600, 0.4, True, **kw)
        self.assertEqual(d[0], 'extend')
        self.assertLessEqual(d[1], BR.EXT_MAX_MIN)
        self.assertLessEqual((3000 + d[1] * 60 + 300) / 3600, 2.0)                                    # never past
        self.assertEqual(BR.extension_decision(t0 + 3000, t0, t0 + 9000, 0.4, True, t0 + 3000 - 7300, **kw)[0],
                         'stop')                                                                       # stall

    def test_parse_probe(self):
        self.assertEqual(BR.parse_probe('x\n@@BOXPROBE@@ host {"a": 1}\n', 'host'), {'a': 1})
        with self.assertRaises(BR.BoxError):
            BR.parse_probe('@@BOXPROBE@@ timer {"a": 1}', 'host')
        with self.assertRaises(BR.BoxError):
            BR.parse_probe('@@BOXPROBE@@ host [1]', 'host')

    def test_host_problems(self):
        good = {'kernel': '6.8.0-49-generic', 'landlock_abi': 4, 'seccomp': '0', 'no_new_privs': '0'}
        self.assertEqual(BR.host_problems(good), [])
        for over, why in (({'landlock_abi': 0}, 'Landlock ABI 0'), ({'kernel': '5.4.0'}, 'older than 5.13'),
                          ({'seccomp': None}, 'Seccomp'), ({'no_new_privs': None}, 'NoNewPrivs')):
            with self.subTest(why):
                self.assertIn(why, ' '.join(BR.host_problems(dict(good, **over))))

    def test_timer_problems(self):
        good = {'deadline_epoch': 1300, 'pid': 5, 'alive': True, 'loop': True}
        self.assertEqual(BR.timer_problems(good, 1000), [])
        self.assertEqual(BR.timer_problems(dict(good, deadline_epoch=1360), 1000), [])
        for over, why in (({'deadline_epoch': None}, 'no deadline_epoch'), ({'deadline_epoch': 1361}, 'not this box'),
                          ({'alive': False}, 'not running'), ({'loop': False}, 'not the self-delete loop')):
            with self.subTest(why):
                self.assertIn(why, ' '.join(BR.timer_problems(dict(good, **over), 1000)))

    def test_workers_from_cpu_max_never_nproc(self):
        self.assertEqual(BR.workers_of({'cpus': 16, 'pids_max': 4096, 'nproc': 128}), (16, 2))
        self.assertEqual(BR.workers_of({'cpus': 64, 'pids_max': 512, 'nproc': 64}), (64, 4))
        self.assertEqual(BR.workers_of({'cpus': 3, 'pids_max': 'max'}), (3, 1))
        self.assertEqual(BR.workers_of({'cpus': None, 'nproc': 32}), (None, None))

    def test_cgroup_probe(self):
        with tempfile.TemporaryDirectory(dir=BASE) as d:
            write(os.path.join(d, 'cpu.max'), '1250000 100000\n')
            write(os.path.join(d, 'pids.max'), '2048\n')
            r = BP.cgroup(d)
            self.assertEqual((r['cpus'], r['pids_max'], r['version']), (12, 2048, 2))
            write(os.path.join(d, 'cpu.max'), 'max 100000\n')
            self.assertIsNone(BP.cgroup(d)['cpus'])
            os.remove(os.path.join(d, 'cpu.max'))
            write(os.path.join(d, 'cpu', 'cpu.cfs_quota_us'), '800000\n')
            write(os.path.join(d, 'cpu', 'cpu.cfs_period_us'), '100000\n')
            self.assertEqual((BP.cgroup(d)['cpus'], BP.cgroup(d)['version']), (8, 1))

    def test_regime_problems(self):
        good = {'numpy': '2.5.4', 'blas': {'core': 'SkylakeX'}, 'dispatch_on': ['AVX512_ICL', 'X86_V3', 'X86_V4'],
                'baseline': ['X86_V2'], 'env': {}}
        self.assertEqual(BR.regime_problems(good), [])
        for over, why in (({'blas': {'core': 'Haswell'}}, 'corename'), ({'numpy': '2.4.0'}, 'numpy 2.4.0'),
                          ({'dispatch_on': ['X86_V3']}, 'dispatch'), ({'env': {'OPENBLAS_CORETYPE': 'HASWELL'}},
                                                                       'OPENBLAS_CORETYPE is set')):
            with self.subTest(why):
                self.assertIn(why, ' '.join(BR.regime_problems(dict(good, **over))))

    def test_blender_problems(self):
        f = {'AVX512_SKX': True, 'AVX512_CLX': True, 'AVX512_CNL': True, 'AVX512_FP16': None}
        self.assertEqual(BR.blender_problems({'features': f}), [])
        self.assertIn('has AVX512_FP16', ' '.join(BR.blender_problems({'features': dict(f, AVX512_FP16=True)})))
        self.assertIn('lacks AVX512_CNL', ' '.join(BR.blender_problems({'features': dict(f, AVX512_CNL=False)})))

    def test_gemm_problems(self):
        self.assertEqual(BR.gemm_problems({'shapes': 28, 'crashes': 0}), [])
        self.assertTrue(BR.gemm_problems({'shapes': 27, 'crashes': 0}))
        self.assertTrue(BR.gemm_problems({'shapes': 28, 'crashes': 1, 'bad': []}))

    def test_gemm_shapes_are_the_reviewed_probe_s(self):
        self.assertEqual(len(BP.GEMM_SHAPES), 28)
        self.assertEqual(BP.GEMM_SHAPES[0], (8, 64, 8))
        self.assertEqual(BP.GEMM_SHAPES[-1], (1000, 20000, 1000))
        self.assertEqual(sha(BP.GEMM_CODE.encode()), GEMM_CODE_SHA256)                # NIT: pinned by sha
        self.assertEqual(sha(json.dumps(BP.GEMM_SHAPES).encode()), GEMM_SHAPES_SHA256)

    def test_run_shape_reports_a_signal(self):
        rc, why = BP.run_shape(8, 8, 8, 30, code='import os, signal; os.kill(os.getpid(), signal.SIGSEGV)')
        self.assertEqual(rc, -signal.SIGSEGV)
        self.assertIn('signal 11', why)
        self.assertEqual(BP.run_shape(8, 64, 8, 60), (0, None))

    def test_declared_env(self):
        self.assertEqual(BR.declared_env('server')[0], BR.NATIVE_UNSET)
        self.assertEqual(BR.declared_env('judge'), ((), BR.JUDGE_SET))                # lj_adult's (SHOULD 4)
        self.assertEqual(dict(BR.JUDGE_SET)['OPENBLAS_NUM_THREADS'], '8')
        self.assertEqual(BR.declared_env('train'), ((), ()))
        self.assertEqual(BR.declared_env('eval'), BR.declared_env('server'))           # native, like the server
        self.assertEqual(BR.env_prefix(('A',), (('B', '1'),)), 'env -u A B=1')
        self.assertEqual(BR.env_prefix(), '')

    def test_l1a_rules_are_a_clean_allowlist_per_role(self):
        BG = BR.bundle_guard()
        for role in BR.ROLES:
            with self.subTest(role):
                self.assertEqual(BG.allowlist_problems(BR.l1a_rules(role)), [])
        judge = {r.name for r in BR.l1a_rules('judge')}
        self.assertIn('keep_images', judge)
        self.assertIn('keep_images_png', judge)                          # patch 4: the G14 shots are PNGs
        self.assertNotIn('repo_code', judge)
        for role in ('server', 'eval', 'train', 'cpu'):
            self.assertFalse({'keep_images', 'keep_images_png'} & {r.name for r in BR.l1a_rules(role)})
        self.assertEqual(BR.GUARD_ROLE['train'], 'judge')                 # no MetaHuman file to a train box
        self.assertEqual(BR.GUARD_ROLE['eval'], 'server')                 # the eval box runs the scene server

    def test_constants_agree_with_their_sources(self):
        MB = _load('l1a_m1_box_v2_for_test', os.path.join(ROOT, 'scene_server', 'tests', 'm1_box_v2.py'))
        self.assertEqual(BR.M1_STAGE, MB.STAGE)
        self.assertEqual(BR.TOOLS, ('box_job.py', 'box_probe.py', 'judge_setup.py', 'box_netlock.py'))

    @needs_file('bench/vastbox.py', 'the machine-rental client')
    def test_keep_reader_s_ssh_options_are_vastbox_s(self):
        tree = ast.parse(text(os.path.join(ROOT, 'bench', 'vastbox.py')))
        opts = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(getattr(t, 'id', None) == 'SSH_OPTS' for t in n.targets)]
        KR = _load('l1a_keep_reader_for_test', os.path.join(ROOT, 'runner', 'keep_reader.py'))
        self.assertEqual(KR.SSH_OPTS, opts[0])

    @needs_file(['mh_trial/judge/lj_adult_readout.py', 'mh_trial/judge/lj_run.sh'],
                'the adults-only judge (removed from the pipeline)')
    def test_judge_setup_s_models_and_pins_are_the_judge_s(self):
        JS = _load('l1a_judge_setup_for_test', os.path.join(ROOT, 'runner', 'judge_setup.py'))
        RD = _load('l1a_readout_for_test', os.path.join(ROOT, 'mh_trial', 'judge', 'lj_adult_readout.py'))
        self.assertEqual({(r, v) for _, r, v in JS.MODELS}, {RD.JUDGE_MODEL, RD.SIGLIP_MODEL})
        run_sh = text(os.path.join(ROOT, 'mh_trial', 'judge', 'lj_run.sh'))
        for pin in JS.PIP_PINS[:2]:
            self.assertIn(f'"{pin}"', run_sh)

    @on_the_original_laptop
    def test_laptop_native_is_this_laptop_s(self):
        """LAPTOP_NATIVE is what this interpreter reports natively (run under the lfm3-probe venv)."""
        env = dict(os.environ)
        for k in BR.NATIVE_UNSET:
            env.pop(k, None)
        env['OPENBLAS_NUM_THREADS'] = '1'
        import subprocess
        out = subprocess.run([sys.executable, '-I', '-B', os.path.join(ROOT, 'runner', 'box_probe.py'), 'regime'],
                             capture_output=True, text=True, env=env).stdout
        rec = BR.parse_probe(out, 'regime')
        if rec.get('numpy') != BR.LAPTOP_NATIVE['numpy']:
            self.skipTest(f'not the pinned venv (numpy {rec.get("numpy")})')
        self.assertEqual(BR.regime_problems(rec), [])
        self.assertEqual(BR.blender_problems(rec), [])

    def test_static_scan_of_the_box_side_and_laptop_files(self):
        """No pkill/killall/apt/reboot in any command string, no `timeout` wrapper around vastbox create, the Vast key
        file never named, no scp/rsync/git sent to a box."""
        for n in ('box_round.py', 'box_job.py', 'box_probe.py', 'judge_setup.py', 'keep_reader.py', 'stops.py',
                  'box_netlock.py'):
            src = text(os.path.join(ROOT, 'runner', n))
            tree = ast.parse(src)
            strings = [x.value for x in ast.walk(tree) if isinstance(x, ast.Constant) and isinstance(x.value, str)]
            strings += [''.join(v.value for v in x.values if isinstance(v, ast.Constant))
                        for x in ast.walk(tree) if isinstance(x, ast.JoinedStr)]
            with self.subTest(n):
                self.assertNotIn('vastai/vast_api_key', src)
                self.assertNotIn("'timeout', ", src)
                for s in strings:
                    if s.startswith(('import ', 'the box command names', 'Why a box command', '"""', '(?<!')) or \
                            s in BR.R3A_DENY or len(s) > 3000:
                        continue
                    for w in ('pkill', 'killall', 'apt-get', 'reboot', 'scp ', 'rsync '):
                        self.assertFalse(w in s and 'never' not in s and 'no ' not in s, f'{n}: {s[:80]!r}')

    def test_config_refusals(self):
        with self.assertRaises(BR.BoxError):
            BR.Config(home=os.path.join(ROOT, 'x'), data_root=BASE, stops=ST.StopStore(home=BASE + '/s', mirror=False))
        with self.assertRaises(BR.BoxError):
            BR.Config(home=BASE + '/h', data_root=BASE + '/h/d', stops=ST.StopStore(home=BASE + '/s', mirror=False))

    def test_need_ruling(self):
        for bad in (None, '', 'short', 7):
            with self.assertRaises(BR.BoxError):
                BR._need_ruling(bad)
        BR._need_ruling(RULING)


# ===================================================================================================== box_job
class TestBoxJob(unittest.TestCase):
    def run_job(self, func, args=(), root=None):
        d = tempfile.mkdtemp(dir=BASE)
        status = os.path.join(d, 'st')
        p = subprocess.run([sys.executable, '-I', '-B', os.path.join(ROOT, 'runner', 'box_job.py'), '--status', status,
                            '--net', 'open', '--root', root or ROOT, '--entry', f'{ENTRIES}:{func}', '--', *args],
                           capture_output=True, text=True, timeout=60, cwd=BASE)
        files = {n: json.loads(text(os.path.join(status, n))) for n in ('result.json', 'stop.json', 'started.json')
                 if os.path.exists(os.path.join(status, n))}
        return p.returncode, files

    def test_the_working_folder_is_the_code_root(self):
        """Patch 4: every job starts in its code bundle's root (the tree with runner/ and r1_codeact/); a root that is
        not a folder, or an entry outside it, stops the job before the entry loads."""
        rc, f = self.run_job('cwd')
        self.assertEqual(rc, 0)
        self.assertEqual(f['result.json']['value'], {'cwd': os.path.realpath(ROOT), 'runner_here': True,
                                                     'r1_codeact_here': True,
                                                     'bundle': os.path.dirname(ROOT)})   # $CHARGEN_BOX_BUNDLE
        self.assertEqual(f['started.json']['root'], ROOT)
        for root in (os.path.join(ROOT, 'runner', 'tests', 'box_job_entries.py'), os.path.join(BASE, 'no_such'),
                     os.path.join(ROOT, 'scene_server')):
            with self.subTest(root=root):
                rc, f = self.run_job('cwd', root=root)
                self.assertEqual(rc, 11)
                self.assertNotIn('result.json', f)
                self.assertEqual((f['stop.json']['exception'], f['stop.json']['phase']), ('WorkingFolder', 'check'))

    def test_outcomes(self):
        rc, f = self.run_job('done')
        self.assertEqual((rc, f['result.json']['state']), (0, 'done'))
        self.assertNotIn('stop.json', f)
        rc, f = self.run_job('planned')
        self.assertEqual(rc, BJ.EXIT_PLANNED)
        s = f['stop.json']
        self.assertEqual((s['kind'], s['round'], s['groups'], s['dropped']), ('planned', 3, [1, 2], [['g7', 'timeout']]))
        rc, f = self.run_job('bare_planned')
        self.assertEqual((rc, f['stop.json']['round'], f['stop.json']['groups'], f['stop.json']['dropped']),
                         (BJ.EXIT_PLANNED, None, None, []))
        rc, f = self.run_job('engine_failure')
        self.assertEqual((rc, f['stop.json']['kind'], f['stop.json']['phase']), (BJ.EXIT_CRASH, 'crash', 'engine_build'))
        rc, f = self.run_job('crash')
        self.assertEqual((rc, f['stop.json']['kind'], f['stop.json']['exception']), (BJ.EXIT_CRASH, 'crash', 'ValueError'))
        self.assertIn('a crash', f['stop.json']['traceback'])
        rc, f = self.run_job('exit_nonzero')
        self.assertEqual((rc, f['stop.json']['kind']), (BJ.EXIT_CRASH, 'crash'))
        rc, f = self.run_job('no_such_function')
        self.assertEqual((rc, f['stop.json']['phase']), (BJ.EXIT_CRASH, 'load'))

    def test_status_files_are_write_once(self):
        d = tempfile.mkdtemp(dir=BASE)
        BJ.write_once(os.path.join(d, 'a.json'), {'x': 1})
        with self.assertRaises(FileExistsError):
            BJ.write_once(os.path.join(d, 'a.json'), {'x': 1})

    def test_is_planned(self):
        E = _load('l1a_entries_for_test', ENTRIES)
        self.assertTrue(BJ.is_planned(E.PlannedStop('x')))
        self.assertTrue(BJ.is_planned(E.BarePlanned('x')))
        self.assertFalse(BJ.is_planned(E.EngineFailure('x')))
        self.assertFalse(BJ.is_planned(ValueError('x')))
        self.assertFalse(BJ.is_planned(KeyboardInterrupt()))

    def test_planned_stop_classes_of_r1_codeact(self):
        """must 2: rollout_pump.PlannedStop and trl_codeact.DroppedGroupsStop are planned; EngineFailure is a crash."""
        src = text(os.path.join(ROOT, 'r1_codeact', 'rollout_pump.py'))
        tree = ast.parse(src)
        cls = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        kinds = {name: [ast.literal_eval(s.value) for s in c.body if isinstance(s, ast.Assign)
                        and any(getattr(t, 'id', None) == 'kind' for t in s.targets)] for name, c in cls.items()}
        self.assertEqual(kinds.get('PlannedStop'), ['planned'])
        self.assertIn('RuntimeError', [getattr(b, 'id', None) for b in cls['EngineFailure'].bases])


# ===================================================================================================== bundles
class TestBundles(Case):
    @needs_licence_list
    def test_a_bundle_is_deterministic_and_checked(self):
        a = BR.build_bundle('train', 'tools', BR.tools_items(ROOT), os.path.join(self.tmp, 'a'), git_sha=file_sha)
        b = BR.build_bundle('train', 'tools', BR.tools_items(ROOT), os.path.join(self.tmp, 'b'), git_sha=file_sha)
        self.assertEqual(a['tar_sha256'], b['tar_sha256'])
        self.assertEqual(a['files'], 4)
        with tarfile.open(a['tar']) as t:
            for m in t:
                self.assertEqual((m.mtime, m.uid, m.mode), (0, 0, 0o644))
        with self.assertRaises(BR.BoxError):                     # built once
            BR.build_bundle('train', 'tools', BR.tools_items(ROOT), os.path.join(self.tmp, 'a'), git_sha=file_sha)

    def test_a_code_file_must_be_its_committed_blob(self):
        with self.assertRaises(BR.BoxError) as cm:
            BR.build_bundle('train', 'x', BR.tools_items(ROOT), os.path.join(self.tmp, 'x'),
                            git_sha=lambda rel: '0' * 64)
        self.assertIn('is not the pinned', str(cm.exception))
        other = write(os.path.join(self.tmp, 'box_job.py'), 'x = 1\n')
        with self.assertRaises(BR.BoxError) as cm:
            BR.build_bundle('train', 'y', [(other, 'code/runner/box_job.py')], os.path.join(self.tmp, 'y'),
                            git_sha=file_sha)
        self.assertIn('ships from its own repository path', str(cm.exception))

    @needs_licence_list
    def test_r3a_names_and_difflocks_numbers_are_refused(self):
        img = write(os.path.join(self.tmp, 'presets_meta.json'), '{}')
        with self.assertRaises(BR.BoxError) as cm:
            BR.build_bundle('train', 'p', [(img, 'vendor/runtime/presets_meta.json')], os.path.join(self.tmp, 'p'),
                            pinsets={'runtime': {'vendor/runtime/presets_meta.json': BR.sha256_file(img)}})
        self.assertIn('presets_meta.json never ships', str(cm.exception))
        ok = write(os.path.join(self.tmp, 'w.bin'), 'runtime bytes')
        with self.assertRaises(BR.BoxError) as cm:
            BR.build_bundle('train', 'q', [(ok, 'vendor/runtime/w.bin')], os.path.join(self.tmp, 'q'),
                            pinsets={'runtime': {'vendor/runtime/w.bin': BR.sha256_file(ok)}},
                            difflocks_derived=['hair_density_mean'])
        self.assertIn('no ruling', str(cm.exception))
        d = BR.build_bundle('train', 'q', [(ok, 'vendor/runtime/w.bin')], os.path.join(self.tmp, 'q'),
                            pinsets={'runtime': {'vendor/runtime/w.bin': BR.sha256_file(ok)}},
                            difflocks_derived=['hair_density_mean'], rulings={'hair_density_mean': 'R2 C19 test'})
        self.assertEqual(d['difflocks_derived'], ['hair_density_mean'])

    @needs_licence_list
    def test_role_rules(self):
        with self.assertRaises(BR.BoxError) as cm:                # repo code never goes to a judge box
            BR.build_bundle('judge', 'e', [(ENTRIES, 'code/runner/tests/box_job_entries.py')],
                            os.path.join(self.tmp, 'e'), git_sha=file_sha)
        self.assertIn('not on the allowlist', str(cm.exception))
        img = write(os.path.join(self.tmp, 'i.jpg'), b'\xff\xd8 not a real jpeg')
        box = f'data/keep/{RUN}/k0000/{BR.sha256_file(img)}.jpg'
        with self.assertRaises(BR.BoxError):                      # keep images go to a judge box only
            BR.build_bundle('train', 'k', [(img, box)], os.path.join(self.tmp, 'k'),
                            pinsets={'keep': {box: BR.sha256_file(img)}})
        d = BR.build_bundle('judge', 'k', [(img, box)], os.path.join(self.tmp, 'k'),
                            pinsets={'keep': {box: BR.sha256_file(img)}}, kind='data')
        self.assertEqual(d['tops'], ['data'])
        png = write(os.path.join(self.tmp, 'i.png'), b'\x89PNG\r\n\x1a\n a stripped G14 shot')   # patch 4
        h = BR.sha256_file(png)
        box = f'data/keep/{RUN}/k0001/{h}.png'
        d = BR.build_bundle('judge', 'kp', [(png, box)], os.path.join(self.tmp, 'kp'), pinsets={'keep': {box: h}},
                            kind='data')
        self.assertEqual(d['tops'], ['data'])
        with self.assertRaises(BR.BoxError):                      # a PNG keep image goes to a judge box only
            BR.build_bundle('train', 'kq', [(png, box)], os.path.join(self.tmp, 'kq'), pinsets={'keep': {box: h}})
        with self.assertRaises(BR.BoxError):                      # pinned by the read's own sha256
            BR.build_bundle('judge', 'kr', [(png, box)], os.path.join(self.tmp, 'kr'),
                            pinsets={'keep': {box: 'c' * 64}}, kind='data')
        for ext in ('jpeg', 'webp', 'gif', 'tif', 'PNG'):
            with self.subTest(ext=ext), self.assertRaises(BR.BoxError) as cm:   # any other extension: no rule
                b2 = f'data/keep/{RUN}/k0002/{h}.{ext}'
                BR.build_bundle('judge', f'kx{ext.lower()}', [(png, b2)], os.path.join(self.tmp, f'kx{ext}'),
                                pinsets={'keep': {b2: h}}, kind='data')
            self.assertIn('not on the allowlist', str(cm.exception))

    def test_a_licence_refusal_raises_licence_stop(self):
        class LG:
            PRIVATE_DIRS = ()

            @staticmethod
            def _private_reason(p, walk=False):
                return None

            @staticmethod
            def manifest_from_paths(items):
                return items

            @staticmethod
            def check_bundle(m):
                return {'ok': False, 'files': len(m), 'refused': [{'path': m[0][1], 'why': ['a licensed root']}]}
        with self.assertRaises(BR.LicenceStop):
            BR.build_bundle('train', 'l', BR.tools_items(ROOT), os.path.join(self.tmp, 'l'), git_sha=file_sha, lg=LG)


# ===================================================================================================== the round
class TestOpenAndRent(Case):
    @needs_licence_list
    def test_happy_round(self):
        r = self.staged()
        with self.quiet():
            r.run('j1', 'entries', 'code/runner/tests/box_job_entries.py:done', [f'{self.B.w}/out/x.json'], RULING)
        p = self.wait_job(r, 'j1')
        self.assertEqual((p['state'], p['result']['state']), ('done', 'done'))
        local, s = r.fetch('out/x.json', 'x.json', RULING)
        self.assertTrue(_under(local, self.data))
        self.assertEqual(json.loads(text(local))['ok'], True)
        st = r.state()
        wd, timer_pid = st['watchdog_pid'], int(text(os.path.join(self.B.root, 'selfdelete.pid')))
        self.assertTrue(self.B.alive(wd) and self.B.alive(timer_pid))
        with self.quiet() as out:
            cost = r.teardown('done', RULING)
        self.assertTrue(cost['confirmed'])
        self.assertEqual((cost['credit_before'], cost['credit_after'], cost['credit_change']), (100.0, 99.75, -0.25))
        self.assertEqual(cost['dph_kind'], 'live')
        self.assertIn('COST box', out.getvalue())
        time.sleep(0.3)
        self.assertFalse(self.B.alive(wd) or self.B.alive(timer_pid))
        ev = self.events(r)
        for a, b in (('open', 'renting'), ('renting', 'rented'), ('rented', 'checked'), ('checked', 'staged'),
                     ('staged', 'run'), ('run', 'fetched'), ('fetched', 'deleted'), ('deleted', 'closed')):
            self.assertLess(ev.index(a), ev.index(b), (a, b))
        self.assertEqual(self.stops.read(RUN), None)              # a done job writes no stop record
        create = [c for c in self.B.calls() if c[0] == 'create'][0]
        for flag, v in (('--tries', '1'), ('--label', 'chargen-r3a-train'), ('--deadline-min', '85'),
                        ('--exclude-machines', BR.exclude_path(self.cfg))):
            self.assertEqual(create[create.index(flag) + 1], v)
        self.assertEqual(create[-1], r.vb_env()['VASTBOX_STATE'])          # this round's own vastbox state
        self.assertTrue(_under(r.vb_env()['VASTBOX_STATE'], self.home))
        self.assertTrue(os.path.exists(os.path.join(self.data, r.round_id, 'round.jsonl')))   # the D: mirror

    @needs_licence_list
    def test_job_env_is_the_declared_one(self):
        r = self.checked('cpu', regime_python=sys.executable)
        with self.quiet():
            r.stage(self.tools('cpu'), RULING)
            r.stage(self.entries('cpu'), RULING)
        with mock.patch.dict(os.environ, {'OPENBLAS_CORETYPE': 'HASWELL'}), self.quiet():
            r.run('e', 'entries', 'code/runner/tests/box_job_entries.py:env', [], RULING)
        p = self.wait_job(r, 'e')
        v = p['result']['value']
        self.assertEqual((v['OPENBLAS_CORETYPE'], v['OPENBLAS_NUM_THREADS'], v['CHARGEN_BOX_CPUS'],
                          v['CHARGEN_BOX_WORKERS'], v['BLENDER_THREADS']), (None, '1', '16', '2', '6'))
        self.teardown(r)

    def test_open_refusals(self):
        with self.assertRaises(BR.BoxError):
            BR.BoxRound.open(self.cfg, RUN, 'train', 'short')
        with self.assertRaises(BR.BoxError):
            BR.BoxRound.open(self.cfg, RUN, 'gpu', RULING)
        self.stops.write(RUN, {'run_id': RUN, 'kind': 'crash'})
        with self.assertRaises(ST.StopRecorded):
            self.opened()

    def test_another_round_s_unwatched_box_refuses_open_and_rent(self):
        r = self.rented()
        os.kill(r.state()['watchdog_pid'], signal.SIGKILL)
        time.sleep(0.2)
        with self.assertRaises(BR.BoxError) as cm:
            self.opened(run='r3a-other-1')
        self.assertIn('no live watchdog', str(cm.exception))
        with self.assertRaises(BR.WatchdogDead):
            r.ssh('true')
        with self.quiet():
            r.restart_watchdog(RULING)
        self.assertTrue(r.watchdog_alive())
        self.opened(run='r3a-other-2')
        self.teardown(r)
        write(os.path.join(self.home, 'judge-x', 'vastbox_state.json'),        # the state alone holds the marker
              json.dumps({'uncertain_create': {'create_call': 'c9', 'why': 'pending'}}))
        with self.assertRaises(BR.BoxError) as cm:
            self.opened(run='r3a-other-3')
        self.assertIn('an uncertain create call in its vastbox state', str(cm.exception))
        self.assertIn('box_round.py sweep judge-x', str(cm.exception))

    def test_a_judge_box_rents_an_rtx_pro_6000_ws_by_default(self):
        """L1a patch 7: the judge role's GPU default is Vast's 'RTX PRO 6000 WS' (the G14 read's box; its
        CLI has no --gpu); rent(gpu=) still overrides it, and a role without a default still refuses."""
        self.assertEqual(BR.ROLE_SPEC['judge']['gpu'], 'RTX PRO 6000 WS')
        r = self.opened('judge')
        with self.quiet():
            r.rent(RULING)
        create = [c for c in self.B.calls() if c[0] == 'create'][-1]
        self.assertEqual(create[create.index('--gpu') + 1], 'RTX PRO 6000 WS')
        self.assertEqual(create[create.index('--label') + 1], 'chargen-r3a-judge')
        self.teardown(r)
        r = self.opened('cpu', run='r3a-l1a-p7-cpu')
        with self.assertRaises(BR.BoxError) as cm:
            r.rent(RULING)
        self.assertIn('needs --gpu', str(cm.exception))

    def test_an_adopt_running_refuses_rent(self):
        r = self.opened()
        r.cfg.adopt_running = lambda: '123: python3 bench/vastbox.py adopt'
        with self.assertRaises(BR.BoxError) as cm:
            r.rent(RULING, gpu='RTX 5090')
        self.assertIn('adopt is running', str(cm.exception))
        self.assertEqual(self.B.calls(), [])

    def test_create_failures(self):
        self.B.faults({'create_rc': 4})
        r = self.opened()
        with self.quiet(), self.assertRaises(BR.BoxError):
            r.rent(RULING, gpu='RTX 5090')
        self.assertIn('rent_failed', self.events(r))
        self.assertFalse(r.live())
        with self.assertRaises(BR.BoxError):                      # rented once
            r.rent(RULING, gpu='RTX 5090')
        self.B.faults({'create_box_rc': 2})
        r2 = self.opened(run='r3a-l1a-test-2')
        with self.quiet(), self.assertRaises(BR.BoxError):
            r2.rent(RULING, gpu='RTX 5090')
        self.assertTrue(r2.state()['deleted'])                    # a box from a failed create is deleted at once
        self.assertIn('deleted', self.events(r2))

    def test_a_box_not_made_as_asked_is_refused(self):
        for F, why in (({'label': 'chargen-mi'}, 'label'), ({'no_account_key': True}, 'account key')):
            with self.subTest(why):
                self.B.faults(F)
                r = self.opened(run=f'r3a-l1a-{why[:5].strip()}')
                with self.quiet(), self.assertRaises(BR.BoxError) as cm:
                    r.rent(RULING, gpu='RTX 5090')
                self.assertIn(why, str(cm.exception))
                self.assertTrue(r.state()['deleted'])

    def test_no_watchdog_after_create(self):
        self.B.faults({'no_watchdog': True})
        r = self.opened()
        with self.quiet(), self.assertRaises(BR.WatchdogDead):
            r.rent(RULING, gpu='RTX 5090')
        self.assertIn('rented', self.events(r))
        with self.assertRaises(BR.WatchdogDead):
            r.check(RULING)
        self.teardown(r)

    def test_a_create_interrupted_is_waited_for(self):
        """F7 and the foreground rule: SIGINT while vastbox create runs does not cut it; the box is recorded."""
        self.B.faults({'create_sleep': 1.5})
        r = self.opened()
        threading.Timer(0.4, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        with self.quiet(), contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(KeyboardInterrupt):
            r.rent(RULING, gpu='RTX 5090')
        self.assertIn('waiting for it to end', err.getvalue())
        self.assertTrue(r.live())                                # created: the create ran to its end
        self.teardown(r)

    def test_resume_after_a_cut_create(self):
        r = self.opened()
        self.B.faults({'create_no_host': True})
        env = dict(os.environ, **r.vb_env())
        import subprocess
        subprocess.run([sys.executable, '-I', FAKE_VB, 'create', '--label', 'chargen-r3a-train'], env=env)
        r.log('renting', ruling=RULING, args=['cut'], credit_before=100.0)  # the harness cut the call here
        self.assertFalse(r.has('rented'))
        r.cfg.adopt_running = lambda: '99: vastbox.py adopt'
        with self.assertRaises(BR.BoxError):
            r.resume(RULING)
        r.cfg.adopt_running = lambda: ''
        with self.quiet():
            rec = r.resume(RULING)
        self.assertEqual(rec['id'], r.state()['id'])
        self.assertIn('adopting', self.events(r))
        self.assertEqual([c[0] for c in self.B.calls()][-1], 'adopt')
        with self.assertRaises(BR.BoxError):
            r.resume(RULING)
        self.teardown(r)


class TestCheck(Case):
    def test_landlock_refuses_server_and_cpu_and_is_recorded_for_judge(self):
        self.B.plant({'host': {'landlock_abi': 0, 'landlock_errno': 38}})
        r = self.rented('cpu')
        with self.quiet(), self.assertRaises(BR.HostRefused) as cm:
            r.check(RULING, regime_python=sys.executable)
        self.assertIn('HOST_NO_LANDLOCK', str(cm.exception))
        self.assertTrue(r.state()['deleted'])
        self.assertTrue(os.path.isfile(BR.exclude_path(self.cfg)), 'a refused host goes on the exclude list')
        with open(BR.exclude_path(self.cfg)) as f:
            ex = json.load(f)
        self.assertIn('9001', ex.get('machines') or {}, 'a refused host goes on the exclude list')
        self.assertEqual(ex['machines']['9001']['category'], 'HOST_NO_LANDLOCK')
        self.assertFalse([c for c in self.B.calls() if c[0] == 'put'])        # nothing uploaded
        self.B.plant({'host': {'landlock_abi': 0}})
        j = self.rented('judge')
        try:
            with self.quiet():
                rec = j.check(RULING)
        except BR.HostRefused as e:
            self.fail(f'Landlock 0 is record-only for a judge box, but it was refused: {e}')
        self.assertTrue(rec['host_record_only'])
        self.assertFalse(j.state().get('deleted'))
        self.teardown(j)

    def test_timer_must_be_armed_for_this_box(self):
        for F in ({'timer_skew': 600}, {'no_timer': True}):
            with self.subTest(F):
                self.B.faults(F)
                r = self.rented('judge')
                with self.quiet(), self.assertRaises(BR.HostRefused) as cm:
                    r.check(RULING)
                self.assertIn('TIMER_NOT_ARMED', str(cm.exception))

    @on_the_original_laptop
    def test_server_regime(self):
        r = self.rented('server')
        with self.assertRaises(BR.BoxError):
            r.check(RULING, regime_python=sys.executable)              # Blender's numpy is needed too
        with self.quiet():
            rec = r.check(RULING, regime_python=sys.executable, blender_python=sys.executable)
        self.assertEqual(rec['core'], 'SkylakeX')
        self.assertEqual((rec['cpus'], rec['workers']), (16, 2))
        probes = [e for e in r.events if e['ev'] == 'probe']
        self.assertEqual([e['mode'] for e in probes], ['host', 'timer', 'cgroup', 'gpu', 'netlock', 'regime',
                                                       'blender_regime', 'gemm'])    # patch 4 v2, S1: the lock
        reg = [e for e in probes if e['mode'] == 'regime'][0]
        self.assertIsNone(reg['rec']['env']['OPENBLAS_CORETYPE'])
        self.assertEqual(reg['rec']['env']['OPENBLAS_NUM_THREADS'], '1')
        gm = [e for e in probes if e['mode'] == 'gemm'][0]                      # the gemm probe: the same env
        self.assertEqual(gm['rec']['env'], reg['rec']['env'])
        self.assertEqual(gm['rec']['env']['OPENBLAS_NUM_THREADS'], '1')
        self.teardown(r)

    def test_regime_mismatch_refuses_server_and_cpu_only(self):
        for role, refused in (('server', True), ('cpu', True), ('judge', False)):
            with self.subTest(role):
                self.B.plant({'regime_seq': [{'blas': {'core': 'Haswell'}}]})
                r = self.rented(role)
                kw = dict(regime_python=sys.executable, blender_python=sys.executable) if role != 'judge' else {}
                if refused:
                    with self.quiet(), self.assertRaises(BR.HostRefused) as cm:
                        r.check(RULING, **kw)
                    self.assertIn('REGIME_MISMATCH', str(cm.exception))
                else:
                    with self.quiet():
                        r.check(RULING, **kw)
                    self.teardown(r)

    @on_the_original_laptop
    def test_blender_fp16_is_refused(self):
        self.B.plant({'regime_seq': [{}, {'features': {'AVX512_FP16': True}}]})
        r = self.rented('server')
        with self.quiet(), self.assertRaises(BR.HostRefused) as cm:
            r.check(RULING, regime_python=sys.executable, blender_python=sys.executable)
        self.assertIn('has AVX512_FP16', str(cm.exception))

    def test_a_gemm_crash_refuses_any_role(self):
        self.B.plant({'gemm': {'mode': 'crash'}})
        r = self.rented('judge')
        with self.quiet(), self.assertRaises(BR.HostRefused) as cm:
            r.check(RULING)
        self.assertIn('GEMM_CRASH', str(cm.exception))
        g = [e for e in r.events if e.get('mode') == 'gemm'][0]
        self.assertEqual(g['rec']['bad'][0]['rc'], -signal.SIGSEGV)
        self.assertEqual((g['rec']['env']['OPENBLAS_NUM_THREADS'], g['rec']['env']['OMP_NUM_THREADS']), ('8', '8'),
                         'the judge\'s gemm probe runs under its declared environment (JUDGE_SET)')

    def test_judge_gpu_size(self):
        self.B.smi('NVIDIA GeForce RTX 5090, 32607, 580.65')
        r = self.rented('judge')
        with self.quiet(), self.assertRaises(BR.HostRefused) as cm:
            r.check(RULING)
        self.assertIn('GPU_TOO_SMALL', str(cm.exception))

    @needs_licence_list
    def test_no_data_before_the_checks(self):
        r = self.rented()
        with self.assertRaises(BR.BoxError) as cm:
            r.stage(self.tools(), RULING)
        self.assertIn('no data before the checks', str(cm.exception))
        self.assertFalse([c for c in self.B.calls() if c[0] == 'put'])
        self.teardown(r)

    @needs_licence_list
    def test_a_runtime_bundle_goes_up_after_the_host_checks(self):
        rtf = write(os.path.join(self.tmp, 'numpy.bin'), 'runtime bytes')
        rt = self.bundle('cpu', 'runtime', [(rtf, 'vendor/runtime/numpy.bin')], kind='runtime',
                         pinsets={'runtime': {'vendor/runtime/numpy.bin': BR.sha256_file(rtf)}})
        r = self.rented('cpu')
        with self.quiet():
            r.check(RULING, regime_python=sys.executable, runtime=rt)
        ev = [(e['ev'], e.get('mode')) for e in r.events]
        self.assertLess(ev.index(('probe', 'gpu')), ev.index(('staged', None)))
        self.assertLess(ev.index(('staged', None)), ev.index(('probe', 'regime')))
        self.teardown(r)


class TestStage(Case):
    @needs_licence_list
    def test_a_licence_refusal_stops_the_run(self):
        r = self.checked()
        self.B.faults({'put_rc': 5})
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:
            r.stage(self.tools(), RULING)
        self.assertIsInstance(cm.exception, BR.LicenceStop)               # not a plain upload failure
        self.assertEqual((self.stops.read(RUN) or {}).get('kind'), 'licence')
        self.assertTrue(r.state()['deleted'])
        self.assertEqual(len([c for c in self.B.calls() if c[0] == 'put']), 1)      # no retry
        with self.assertRaises(ST.StopRecorded):
            self.opened()

    @needs_licence_list
    def test_the_box_checks_the_tar_before_unpacking(self):
        r = self.checked()
        self.B.faults({'put_corrupt': 2})
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:
            r.stage(self.tools(), RULING)
        self.assertIn('UPLOAD_BAD', str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(self.B.w, 'b', 'l1a_tools')))
        self.assertFalse(os.path.exists(os.path.join(self.B.w, 'upload', 'l1a_tools.tar')))
        self.teardown(r)

    @needs_licence_list
    def test_a_bundle_changed_after_its_check_is_not_sent(self):
        r = self.checked()
        d = self.tools()
        with open(d['tar'], 'ab') as f:
            f.write(b'\0' * 512)
        with self.assertRaises(BR.BoxError) as cm:
            r.stage(d, RULING)
        self.assertIn('changed after it was checked', str(cm.exception))
        self.assertFalse([c for c in self.B.calls() if c[0] == 'put'])
        self.teardown(r)

    @needs_licence_list
    def test_r3a_names_in_a_tar_are_refused_before_sending(self):
        r = self.checked()
        d = self.tools()
        tar = os.path.join(self.tmp, 'bad.tar')
        with tarfile.open(tar, 'w') as t:
            data = b'{}'
            t.addfile(BR._ti('code/mh_trial/ue/presets_meta.json', len(data)), io.BytesIO(data))
        d = dict(d, name='bad', tar=tar, tar_sha256=BR.sha256_file(tar))
        with self.assertRaises(BR.BoxError) as cm:
            r.stage(d, RULING)
        self.assertIn('presets_meta.json never ships', str(cm.exception))
        self.assertFalse([c for c in self.B.calls() if c[0] == 'put'])
        self.teardown(r)

    def test_a_bundle_for_another_role_is_refused(self):
        r = self.checked()
        with self.assertRaises(BR.BoxError):
            r.stage(self.tools('judge'), RULING)
        self.teardown(r)

    @on_the_original_laptop
    def test_stage_m1_uses_this_round_s_vastbox_files(self):
        r = self.checked('server', regime_python=sys.executable, blender_python=sys.executable)
        sd = os.path.join(self.tmp, 'm1stage')
        log = os.path.join(self.tmp, 'm1calls.jsonl')
        fake = write(os.path.join(self.tmp, 'fake_m1', 'm1_box_v2.py'),
                     'import json, os, sys\n'
                     f'open({log!r}, "a").write(json.dumps([sys.argv[1], {{k: os.environ.get(k) for k in '
                     '("M1V2_VASTBOX_STATE", "M1V2_VASTBOX_LOG", "M1V2_VASTBOX_JOURNAL")}]) + "\\n")\n'
                     'sys.exit(int(os.environ.get("FAKE_M1_RC", "0")))\n')
        r.cfg.m1_box, r.cfg.m1_stage = fake, sd
        tar = os.path.join(sd, 'mh_settings.tar')
        os.makedirs(sd)
        with tarfile.open(tar, 'w') as t:
            t.addfile(BR._ti('code/mh_trial/ue/presets_meta.json', 2), io.BytesIO(b'{}'))
        write(os.path.join(sd, 'stage.json'), json.dumps({'uploads': {'mh_settings.tar': BR.sha256_file(tar)}}))
        with self.assertRaises(BR.BoxError) as cm:
            r.stage_m1(RULING)
        self.assertIn('presets_meta.json never ships', str(cm.exception))
        self.assertFalse(os.path.exists(log))
        with tarfile.open(tar, 'w') as t:
            t.addfile(BR._ti('code/mh_trial/trial_spec.json', 2), io.BytesIO(b'{}'))
        write(os.path.join(sd, 'stage.json'), json.dumps({'uploads': {'mh_settings.tar': BR.sha256_file(tar)}}))
        with self.quiet():
            r.stage_m1(RULING)
        calls = [json.loads(x) for x in text(log).splitlines()]
        self.assertEqual([c[0] for c in calls], ['push', 'verify'])
        vb = r.vb_env()
        self.assertEqual(calls[0][1], {'M1V2_VASTBOX_STATE': vb['VASTBOX_STATE'], 'M1V2_VASTBOX_LOG': vb['VASTBOX_LOG'],
                                       'M1V2_VASTBOX_JOURNAL': vb['VASTBOX_JOURNAL']})
        with mock.patch.dict(os.environ, {'FAKE_M1_RC': '5'}), self.quiet(), self.assertRaises(BR.LicenceStop):
            r.stage_m1(RULING)
        self.assertEqual(self.stops.read(RUN)['kind'], 'licence')


@needs_licence_list
class TestRun(Case):
    def test_planned_and_crash_stops_write_the_run_s_stop_record(self):
        for func, kind, extra in (('planned', 'planned', {'round': 3, 'groups': [1, 2]}),
                                  ('bare_planned', 'planned', {'round': None, 'groups': None}),
                                  ('engine_failure', 'crash', {'phase': 'engine_build'}),
                                  ('crash', 'crash', {'phase': 'run'})):
            with self.subTest(func):
                run = f'r3a-l1a-{func.replace("_", "-")}'
                if os.path.isdir(self.B.w):
                    shutil.rmtree(self.B.w)                        # each round is a new box
                r = self.hold(BR.BoxRound.open(self.cfg, run, 'train', RULING))
                with self.quiet():
                    r.rent(RULING, gpu='RTX 5090')
                    r.check(RULING)
                    r.stage(self.tools(), RULING) if not r.has('staged', name='l1a_tools') else None
                    r.stage(self.entries(name=f'e-{func.replace("_", "-")}'), RULING)
                    r.run('j', f'e-{func.replace("_", "-")}', f'code/runner/tests/box_job_entries.py:{func}', [],
                          RULING)
                p = self.wait_job(r, 'j')
                self.assertEqual(p['state'], kind)
                rec = self.stops.read(run)
                self.assertEqual(rec['kind'], kind)
                for k, v in extra.items():
                    self.assertEqual(rec[k], v)
                with self.assertRaises(ST.StopRecorded):           # nothing more for this run
                    r.run('j2', 'l1a_tools', 'code/runner/box_job.py:main', [], RULING)
                self.teardown(r)

    def test_a_dead_job_is_a_crash(self):
        r = self.staged()
        with self.quiet():
            r.run('s', 'entries', 'code/runner/tests/box_job_entries.py:slow', ['600'], RULING)
        time.sleep(0.5)
        self.assertEqual(r.poll('s')['state'], 'running')
        pid = int(text(os.path.join(self.B.w, 'jobs', 's', 'pid')))
        os.kill(pid, signal.SIGKILL)
        time.sleep(0.3)
        p = r.poll('s')
        self.assertEqual(p['state'], 'dead')
        self.assertEqual((self.stops.read(RUN)['kind'], self.stops.read(RUN)['phase']), ('crash', 'dead'))
        self.teardown(r)

    def test_a_helper_job_writes_no_stop_record(self):
        r = self.staged()
        with self.quiet():
            r.run('h', 'entries', 'code/runner/tests/box_job_entries.py:crash', [], RULING, records_stop=False)
        self.assertEqual(self.wait_job(r, 'h')['state'], 'crash')
        self.assertIsNone(self.stops.read(RUN))
        self.teardown(r)

    def test_entry_and_job_names(self):
        r = self.staged()
        for job, entry in (('a b', 'code/x.py:f'), ('j', '/abs/x.py:f'), ('j', 'code/../x.py:f'), ('j', 'code/x:f'),
                           ('j', 'code/x.py:1f')):
            with self.subTest(job=job, entry=entry), self.assertRaises(BR.BoxError):
                r.run(job, 'entries', entry, [], RULING)
        with self.assertRaises(BR.BoxError):
            r.run('j', 'not_staged', 'code/x.py:f', [], RULING)
        with self.assertRaises(BR.BoxError) as cm:                  # patch 4: entries live under code/
            r.run('j', 'entries', 'data/x.py:f', [], RULING)
        self.assertIn("code/ tree", str(cm.exception))
        self.teardown(r)

    def test_run_refuses_relative_data_arguments(self):
        """Patch 4: the job runs in <W>/b/<bundle>/code, so an argument that starts with data/ (./data/,
        KEY=data/) or contains ../ is refused before any box call; an absolute data path, or a name that merely
        contains 'data', goes."""
        r = self.staged()
        n0 = len(self.B.calls())
        for i, args in enumerate((['data/x.json'], ['./data/x'], ['--out=data/x.json'], ['../x'], ['a/../b'],
                                  ['ok', '..'], ['--manifest', 'data/keep/m.json'])):
            with self.subTest(args=args), self.assertRaises(BR.BoxError) as cm:
                r.run(f'rel{i}', 'entries', 'code/runner/tests/box_job_entries.py:cwd', args, RULING)
            self.assertIn('relative to the bundle', str(cm.exception))
            self.assertFalse(r.has('run', job=f'rel{i}'))
        self.assertEqual(len(self.B.calls()), n0)
        W = self.cfg.box_w
        with self.quiet():
            r.run('abs', 'entries', 'code/runner/tests/box_job_entries.py:cwd',
                  [f'{W}/b/entries/data/x.json', 'database/y', '--k=metadata/z'], RULING)
        self.assertEqual(self.wait_job(r, 'abs')['state'], 'done')
        self.teardown(r)

    def test_a_job_runs_in_its_code_bundle_s_root(self):
        """Patch 4: the job's working folder is <W>/b/<bundle>/code, the folder that holds the bundle's r1_codeact/ and
        runner/ (L2b's trainer refuses any other), given to box_job as --root; box_round's cd and box_job's root agree."""
        r = self.checked()
        tree = self.bundle(self.ROLE, 'trainer', [(ENTRIES, 'code/runner/tests/box_job_entries.py'),
                                                  (os.path.join(ROOT, 'r1_codeact', 'session_protocol.py'),
                                                   'code/r1_codeact/session_protocol.py')])
        with self.quiet():
            r.stage(self.tools(), RULING)
            r.stage(tree, RULING)
            r.run('w', 'trainer', 'code/runner/tests/box_job_entries.py:cwd', [], RULING)
        p = self.wait_job(r, 'w')
        self.assertEqual(p['state'], 'done', p)
        holder = os.path.dirname(os.path.join(self.B.w, 'b', 'trainer', 'code', 'r1_codeact'))
        self.assertTrue(os.path.isfile(os.path.join(holder, 'r1_codeact', 'session_protocol.py')))
        got = p['result']['value']
        self.assertEqual(got['cwd'], os.path.realpath(holder))           # os.getcwd() in the job: r1_codeact/'s folder
        self.assertEqual(got, {'cwd': os.path.realpath(holder), 'runner_here': True, 'r1_codeact_here': True,
                               'bundle': os.path.join(self.B.w, 'b', 'trainer')})
        self.assertEqual(read(os.path.join(self.B.w, 'jobs', 'w', 'started.json'))['root'], holder)
        launch = [json.dumps(c) for c in self.B.calls() if '--root' in json.dumps(c)][-1]
        self.assertIn(f'cd {holder}; ', launch)                          # box_round's cd = box_job's --root
        self.assertIn(f'--root {holder} ', launch)
        self.teardown(r)


class TestExtendAndTend(Case):
    def test_extend_only_lengthens(self):
        r = self.checked('train')
        before = r.state()['deadline']
        n = len(self.B.calls())
        try:
            left = r.extend_to(30, RULING)                        # 85 min left already: no call
        except BR.BoxError as e:
            self.fail(f'extend_to(30) with 85 min left called vastbox extend (which sets now + 30): {e}')
        self.assertGreater(left, 80)
        self.assertEqual(len(self.B.calls()), n)
        self.assertGreaterEqual(r.state()['deadline'], before)
        with self.quiet():
            r.extend_to(88, RULING)
        after = r.state()['deadline']
        self.assertGreater(after, before)
        self.assertEqual(int(text(os.path.join(self.B.root, 'deadline_epoch'))), int(after + 300))
        self.B.faults({'extend_to': 60})                          # vastbox set the deadline to now + 1 min
        with self.assertRaises(BR.BoxError) as cm:
            r.extend_to(200 / 60 + 89, RULING)
        self.assertIn('EARLIER', str(cm.exception))
        self.teardown(r)

    def test_extend_never_passes_a_ceiling(self):
        r = self.checked('judge')
        n = len(self.B.calls())
        with self.assertRaises(BR.CeilingStop):
            r.extend_to(200, RULING)                              # judge: 1.5 h
        self.assertEqual(len(self.B.calls()), n)
        self.teardown(r)

    def test_tend(self):
        r = self.checked('judge')
        now = [time.time()]
        r.cfg.clock = lambda: now[0]
        self.assertEqual(r.tend(RULING)[0], 'wait')
        now[0] = r.state()['deadline'] - 10 * 60
        r.progress['progressed'] = False
        self.assertEqual(r.tend(RULING)[0], 'stop')
        r.progress['progressed'] = True
        now[0] = time.time()
        r.cfg.clock = time.time
        st = r.state()
        st['deadline'] = time.time() + 600
        write_json(r.vb_env()['VASTBOX_STATE'], st)
        d = r.tend(RULING)
        self.assertEqual(d[0], 'extend')
        self.assertGreater(r.state()['deadline'], time.time() + 600)
        self.assertFalse(r.progress['progressed'])
        self.teardown(r)


class TestFetchAndTeardown(Case):
    def setUp(self):
        super().setUp()
        self.r = self.checked('judge')
        write(os.path.join(self.B.w, 'out', 'o.json'), '{"o": 1}')

    def test_fetch_checks_the_sha_and_retries(self):
        self.B.faults({'get_corrupt': 1})
        local, s = self.r.fetch('out/o.json', 'o.json', RULING)
        self.assertEqual(s, sha(b'{"o": 1}'))
        self.assertEqual(BR.sha256_file(local), s)
        self.assertEqual(len([c for c in self.B.calls() if c[0] == 'get']), 2)
        with self.assertRaises(BR.BoxError):                      # never over a file
            self.r.fetch('out/o.json', 'o.json', RULING)
        self.B.faults({'get_corrupt': 3})
        with self.assertRaises(BR.BoxError):
            self.r.fetch('out/o.json', 'o2.json', RULING)
        self.assertEqual(sorted(os.listdir(os.path.dirname(local))), ['o.json'])
        for bad in ('/etc/passwd', '../x', 'out/../../x', 'a b'):
            with self.assertRaises(BR.BoxError):
                self.r.fetch(bad, 'z.json', RULING)
        self.teardown(self.r)

    def test_fetch_needs_d(self):
        os.rename(self.d_root, self.d_root + '_gone')
        try:
            with self.assertRaises(Exception) as cm:
                self.r.fetch('out/o.json', 'o.json', RULING)
            self.assertIsInstance(cm.exception, BR.DDown)                  # refused for D:, before any copy
            self.assertFalse([c for c in self.B.calls() if c[0] == 'get'])
        finally:
            if os.path.isdir(self.d_root):                                 # made again by a fetch that went on
                shutil.rmtree(self.d_root)
            os.rename(self.d_root + '_gone', self.d_root)
        self.teardown(self.r)

    def test_unconfirmed_deletes(self):
        for F in ({'delete_rc': 3}, {'status': 'running'}, {'boxes_rc': 1}):
            with self.subTest(F):
                r = self.r if F.get('delete_rc') else self.checked('judge')
                self.B.faults(F)
                with self.quiet(), contextlib.redirect_stderr(io.StringIO()) as err, \
                        self.assertRaises(BR.DeleteUnconfirmed):
                    r.teardown('test', RULING)
                self.assertIn('DELETE NOT CONFIRMED', err.getvalue())
                self.assertIn('delete_unconfirmed', self.events(r))
                if F.get('delete_rc'):
                    self.assertIn('delete never confirmed', ' '.join(BR.global_problems(self.cfg)))
                    with self.assertRaises(BR.BoxError):
                        self.opened(run='r3a-l1a-after')
                self.B.faults({})
                self.teardown(r)

    def test_session_tears_down_on_an_exception(self):
        with self.quiet(), self.assertRaises(ValueError):
            with self.r.session(RULING):
                raise ValueError('boom')
        self.assertTrue(self.r.state()['deleted'])
        self.assertIn('closed', self.events(self.r))
        r2 = self.checked('judge')                                # an interrupt (or a SIGTERM) in the body too
        with self.quiet(), self.assertRaises(KeyboardInterrupt):
            with r2.session(RULING):
                raise KeyboardInterrupt('the operator')
        self.assertTrue(r2.state()['deleted'], 'a KeyboardInterrupt in a session left its box')
        self.assertIn('closed', self.events(r2))


class TestCli(Case):
    def cli_defaults(self):
        return [mock.patch.object(BR, 'DEFAULT_HOME', self.home), mock.patch.object(BR, 'DEFAULT_DATA', self.data),
                mock.patch.object(BR, 'D_ROOT', self.d_root),
                mock.patch.object(ST, 'DEFAULT_HOME', os.path.join(self.tmp, 'cli_stops')),
                mock.patch.object(ST, 'DEFAULT_MIRROR', os.path.join(self.tmp, 'cli_mirror')),
                mock.patch.object(ST, 'D_ROOT', os.path.join(self.tmp, 'no_d'))]

    def test_open_and_status(self):
        with contextlib.ExitStack() as es:
            for p in self.cli_defaults():
                es.enter_context(p)
            out = es.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.assertEqual(BR.main(['open', RUN, 'judge', '--ruling', RULING]), 0)
            rid = out.getvalue().strip()
            self.assertEqual(BR.main(['status']), 0)
        self.assertIn(f'"round": "{rid}"', out.getvalue())
        for argv in (['session', rid, 'plan.json'], ['teardown', rid], ['sweep', rid], ['poll', rid, 'j']):
            with self.subTest(argv[0]), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                BR.main(argv)                                      # --ruling is required
        for verb in ('rent', 'resume', 'check', 'stage', 'stage-m1', 'run', 'tend', 'extend', 'fetch'):
            with self.subTest(verb), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                BR.main([verb, rid, '--ruling', RULING])           # ruling 1: no box step outside a session

    @needs_licence_list
    def test_the_session_verb(self):
        """`session ROUND PLAN.json`: rent -> check -> stage -> run -> wait -> fetch inside session(); the box is gone
        at the end, with the cost printed."""
        r = self.opened('cpu')
        plan = write(os.path.join(self.tmp, 'plan.json'), json.dumps({
            'rent': {'gpu': 'RTX 5090'}, 'check': {'regime_python': sys.executable},
            'stage': [self.tools('cpu')['tar'][:-4] + '.json', self.entries('cpu')['tar'][:-4] + '.json'],
            'run': [{'job': 'j1', 'bundle': 'entries', 'entry': 'code/runner/tests/box_job_entries.py:done',
                     'args': [f'{self.B.w}/out/x.json']}],
            'fetch': [{'remote': 'out/x.json', 'name': 'x.json'}], 'poll_s': 0.2}))
        with mock.patch.object(BR, 'Config', lambda: self.cfg), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(BR.main(['session', r.round_id, plan, '--ruling', RULING]), 0)
        res = json.loads(out.getvalue().strip().splitlines()[-1])
        self.assertEqual(res['jobs'], {'j1': 'done'})
        self.assertTrue(_under(res['fetched'][0][0], self.data))
        self.assertTrue(res['cost']['confirmed'])
        self.assertIn('COST box', out.getvalue())
        r = BR.BoxRound.load(self.cfg, r.round_id)
        self.assertTrue(r.state()['deleted'])
        ev = self.events(r)
        for a, b in (('rented', 'checked'), ('checked', 'staged'), ('staged', 'run'), ('run', 'fetched'),
                     ('fetched', 'deleted'), ('deleted', 'closed')):
            self.assertLess(ev.index(a), ev.index(b), (a, b))
        bad = write(os.path.join(self.tmp, 'bad.json'), json.dumps({'rent': {}, 'reboot': True}))
        r2 = self.opened('cpu', run='r3a-l1a-plan-2')
        with mock.patch.object(BR, 'Config', lambda: self.cfg), self.assertRaises(BR.BoxError) as cm:
            BR.main(['session', r2.round_id, bad, '--ruling', RULING])
        self.assertIn("unknown key 'reboot'", str(cm.exception))
        self.assertFalse([c for c in self.B.calls() if c[-1] == r2.vb_env()['VASTBOX_STATE']])


# ===================================================================================================== fix round 1
class TestJournalOrphans(Case):
    """MUST 1: vastbox's write-ahead uncertain_create marker lives only in the round's own journal until the state is
    saved; global_problems (open, rent) and resume read every round's journal too, and name vastbox sweep."""

    def test_a_crash_between_the_marker_and_the_state_save(self):
        r0 = self.opened(run='r3a-l1a-before')                    # opened before the crash
        self.B.faults({'crash_after_marker': True})
        r = self.opened()
        with self.quiet(), self.assertRaises(BR.BoxError):
            r.rent(RULING, gpu='RTX 5090')                         # vastbox died between its marker and save(st)
        self.B.faults({})
        self.assertEqual(r.state(), {})                           # no state at all: only the journal knows
        marks = BR.vb_journal(r.vb_env()['VASTBOX_JOURNAL'])[1]
        self.assertEqual(sorted(marks), ['c1'])
        probs = BR.global_problems(self.cfg)
        self.assertTrue(any(r.round_id in p and 'never resolved' in p and 'sweep' in p for p in probs), probs)
        n = len(self.B.calls())
        with self.assertRaises(BR.BoxError) as cm:
            self.opened(run='r3a-l1a-next')
        self.assertIn(f'box_round.py sweep {r.round_id}', str(cm.exception))
        with self.assertRaises(BR.BoxError) as cm:
            r0.rent(RULING, gpu='RTX 5090')
        self.assertIn('sweep', str(cm.exception))
        with self.assertRaises(BR.BoxError) as cm:
            r.resume(RULING)
        self.assertIn('sweep', str(cm.exception))
        self.assertNotIn('open a new round', str(cm.exception))
        self.assertEqual(len(self.B.calls()), n)                  # nothing reached vastbox
        with self.quiet():
            self.assertEqual(BR.sweep_round(self.cfg, r.round_id, RULING), 0)
        self.assertEqual([c[0] for c in self.B.calls()][-1], 'sweep')
        self.assertEqual(self.B.calls()[-1][-1], r.vb_env()['VASTBOX_STATE'])     # with that round's own files
        self.assertEqual(BR.global_problems(self.cfg), [])
        self.assertIn('swept', self.events(BR.BoxRound.load(self.cfg, r.round_id)))
        self.opened(run='r3a-l1a-next')

    def test_the_reviewer_s_p1_case(self):
        """A round folder whose journal alone holds the marker (no state, no round.jsonl)."""
        d = os.path.join(self.home, 'judge-20261116T235900-aaaaaa')
        write(os.path.join(d, 'vastbox_boxes.jsonl'), json.dumps(
            {'event': 'uncertain_create', 'create_call': 'c9', 'offer': 1, 'machine_id': 5,
             'label': 'chargen-r3a-judge', 'vast_label': 'chargen-r3a-judge-c9'}) + '\n')
        self.assertTrue(BR.global_problems(self.cfg))
        with self.assertRaises(BR.BoxError):
            self.opened(run='r3a-l1a-p1')
        self.assertFalse(self.B.calls())
        with self.quiet():
            self.assertEqual(BR.sweep_round(self.cfg, 'judge-20261116T235900-aaaaaa', RULING), 0)
        self.assertEqual(BR.global_problems(self.cfg), [])
        self.assertFalse(os.path.exists(os.path.join(d, 'round.jsonl')))   # nothing journalled there

    def test_open_and_unconfirmed_boxes_of_a_journal(self):
        cases = ((({'event': 'created', 'id': 11},), {'id': 11, 'deleted': True}, 'a crash orphan'),
                 (({'event': 'created', 'id': 12},), {}, 'a crash orphan'),
                 (({'event': 'created', 'id': 13}, {'event': 'delete_unconfirmed', 'id': 13}), {},
                  'delete never confirmed in its vastbox journal'),
                 (({'event': 'created', 'id': 14}, {'event': 'deleted', 'id': 14}), {'id': 14, 'deleted': True},
                  None),
                 (({'event': 'uncertain_create', 'create_call': 'x'}, {'event': 'uncertain_cleared',
                                                                     'create_call': 'x'}), {}, None))
        for i, (lines, st, want) in enumerate(cases):
            with self.subTest(want=want, i=i):
                d = os.path.join(self.home, f'train-x{i}')
                write(os.path.join(d, 'vastbox_boxes.jsonl'), ''.join(json.dumps(x) + '\n' for x in lines))
                write(os.path.join(d, 'vastbox_state.json'), json.dumps(st))
                probs = [p for p in BR.global_problems(self.cfg) if f'train-x{i}' in p]
                if want:
                    self.assertTrue(probs and want in probs[0] and 'sweep' in probs[0], probs)
                else:
                    self.assertEqual(probs, [])
                shutil.rmtree(d)
        r = self.rented()                                          # a live box with its watchdog: no problem
        self.assertEqual(BR.global_problems(self.cfg), [])
        self.teardown(r)
        self.assertEqual(BR.global_problems(self.cfg), [])

    @needs_file('bench/vastbox.py', 'the machine-rental client')
    def test_the_forked_journal_reader_agrees_with_vastbox(self):
        env = {'VASTBOX_HOME': os.path.join(self.tmp, 'vbhome'), 'VASTBOX_STATE': os.path.join(self.tmp, 'vbs.json'),
               'VASTBOX_JOURNAL': os.path.join(self.tmp, 'vbj.jsonl'), 'VASTBOX_LOG': os.path.join(self.tmp, 'vb.log')}
        with mock.patch.dict(os.environ, env):
            VB = _load('l1a_real_vastbox_for_journal', os.path.join(ROOT, 'bench', 'vastbox.py'))
        lines = ['{"event": "uncertain_create", "create_call": "a"}', 'not json', '[1, 2]', '{"event": "created"}',
                 '{"event": "created", "id": "21"}', '{"event": "running", "id": 21}',
                 '{"event": "uncertain_cleared", "create_call": "a"}', '{"event": "uncertain_create", "create_call": "b"}',
                 '{"event": "created", "id": 22}', '{"event": "delete_unconfirmed", "id": 22}',
                 '{"event": "created", "id": 23}', '{"event": "deleted", "id": 23}', '{"event": "x", "id": "nope"}',
                 '{"event": "uncertain_create", "create_call": "c", "id": 24}', '{"event": "created", "id": 25']
        for k in range(1, len(lines) + 1):
            with self.subTest(k=k):
                p = write(os.path.join(self.tmp, f'j{k}.jsonl'), '\n'.join(lines[:k]) + '\n')
                boxes, marks = BR.vb_journal(p)
                self.assertEqual({i: b['status'] for i, b in boxes.items()},
                                 {i: b['status'] for i, b in VB.read_journal(p).items()})
                self.assertEqual(marks, VB.open_markers(p))
        self.assertEqual(BR.vb_journal(os.path.join(self.tmp, 'none.jsonl')), ({}, {}))


class TestRuling1(Case):
    """MUST 2 (ruling 1): an exception at any step tears the box down; the host is excluded when the box is at
    fault."""

    def excluded(self):
        p = os.path.join(self.home, 'host_exclude_r3a.json')
        return '9001' in ((read(p) or {}).get('machines') or {}) if os.path.exists(p) else False

    def clear_exclude(self):
        p = os.path.join(self.home, 'host_exclude_r3a.json')
        if os.path.exists(p):
            os.remove(p)

    def test_check_tears_down_on_any_exception(self):
        probe = self.cfg.probe
        cases = [('laptop: the probe file is gone', {}, 'gone', FileNotFoundError, False),
                 ('laptop: an interrupt', {}, 'interrupt', KeyboardInterrupt, False),
                 ('ssh exit 255 (the reviewer\'s P2)', {'ssh_rc': 255, 'ssh_rc_match': "' gemm"}, None,
                  BR.HostRefused, True),
                 ('a probe timeout', {'ssh_rc': 124, 'ssh_rc_match': "' timer"}, None, BR.HostRefused, True),
                 ('a parse error', {'ssh_out': '@@BOXPROBE@@ host {not json', 'ssh_out_match': "' host"}, None,
                  BR.HostRefused, True)]
        for i, (what, F, laptop, exc, host) in enumerate(cases):
            with self.subTest(what):
                self.clear_exclude()
                if os.path.isdir(self.B.w):
                    shutil.rmtree(self.B.w)
                r = self.opened('judge', run=f'r3a-l1a-check-{i}')
                with self.quiet():
                    r.rent(RULING, gpu='H100 SXM')
                self.B.faults(F)
                r.cfg.probe = probe
                gpu = mock.patch.object(r, 'gpu_facts', side_effect=KeyboardInterrupt('ctrl-c')) \
                    if laptop == 'interrupt' else contextlib.nullcontext()
                if laptop == 'gone':
                    r.cfg.probe = os.path.join(self.tmp, 'no_probe.py')
                with self.quiet(), gpu, self.assertRaises(BaseException) as cm:
                    r.check(RULING)
                self.B.faults({})
                r.cfg.probe = probe
                self.assertIsInstance(cm.exception, exc)
                self.assertTrue(r.state()['deleted'], f'{what}: the box was left')
                self.assertIn('closed', self.events(r))
                self.assertEqual(self.excluded(), host, f'{what}: excluded {self.excluded()}')
                if host:
                    self.assertIn('BOX_FAULT', str(cm.exception))

    def plan(self, **over):
        p = {'rent': {'gpu': 'RTX 5090'}, 'stage': [self.tools()['tar'][:-4] + '.json',
                                                   self.entries()['tar'][:-4] + '.json'],
             'run': [{'job': 'j1', 'bundle': 'entries', 'entry': 'code/runner/tests/box_job_entries.py:done',
                      'args': [f'{self.B.w}/out/x.json']}],
             'fetch': [{'remote': 'out/x.json', 'name': 'x.json'}], 'poll_s': 0.2}
        p.update(over)
        return p

    @needs_licence_list
    def test_an_exception_at_each_step_leaves_no_box(self):
        crash = [{'job': 'j1', 'bundle': 'entries', 'entry': 'code/runner/tests/box_job_entries.py:crash'}]
        cases = [('rent: a box from a failed create', {'create_box_rc': 2}, {}, BR.BoxError, False),
                 ('rent: no watchdog', {'no_watchdog': True}, {}, BR.WatchdogDead, False),
                 ('check: ssh exit 255', {'ssh_rc': 255, 'ssh_rc_match': "' cgroup"}, {}, BR.HostRefused, True),
                 ('stage: a put that failed', {'put_rc': 1}, {}, BR.BoxError, False),
                 ('stage: the box refused the upload', {'put_corrupt': 1}, {}, BR.BoxFault, True),
                 ('run: the job did not start', {'ssh_rc': 1, 'ssh_rc_match': 'setsid'}, {}, BR.BoxError, False),
                 ('wait: the job crashed', {}, {'run': crash, 'fetch': []}, BR.BoxError, False),
                 ('fetch: every get failed', {'get_rc': 1}, {}, BR.BoxError, False),
                 ('a ceiling', {}, {'run': [dict(crash[0], entry='code/runner/tests/box_job_entries.py:slow',
                                                 args=['600'])], 'fetch': []}, BR.CeilingStop, False)]
        for i, (what, F, over, exc, host) in enumerate(cases):
            with self.subTest(what):
                self.clear_exclude()
                if os.path.isdir(self.B.w):
                    shutil.rmtree(self.B.w)
                r = self.opened(run=f'r3a-l1a-step-{i}')
                if what == 'a ceiling':
                    r.spec['max_hours'] = 1e-9                     # the first tend after the job started stops
                self.B.faults(F)
                with self.quiet(), contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(BaseException) as cm:
                    BR.run_session(r, self.plan(**over), RULING)
                self.B.faults({})
                self.assertIsInstance(cm.exception, exc, what)
                self.assertTrue(r.state()['deleted'], f'{what}: the box was left')
                self.assertTrue(BR.BoxRound.load(self.cfg, r.round_id).has('closed'))
                self.assertEqual(self.excluded(), host, what)
                if what == 'wait: the job crashed':
                    self.assertEqual(self.stops.read(f'r3a-l1a-step-{i}')['kind'], 'crash')
                if what == 'a ceiling':
                    self.kill_job('j1')                            # the fake box's job (our own process, by pid)
        if os.path.isdir(self.B.w):
            shutil.rmtree(self.B.w)
        r = self.opened(run='r3a-l1a-step-ok')
        with self.quiet():
            res = BR.run_session(r, self.plan(), RULING)
        self.assertEqual(res['jobs'], {'j1': 'done'})
        self.assertTrue(res['cost']['confirmed'])
        self.assertTrue(r.state()['deleted'])
        with self.assertRaises(BR.BoxError):                       # a closed round never rents again
            BR.run_session(r, self.plan(), RULING)

    @needs_licence_list
    def test_an_interrupt_in_a_session_tears_down(self):
        if os.path.isdir(self.B.w):
            shutil.rmtree(self.B.w)
        r = self.opened()
        calls = []

        def sleep(s):
            calls.append(s)
            raise KeyboardInterrupt('the operator, while the job runs')
        r.cfg.sleep = sleep
        plan = self.plan(run=[{'job': 'j1', 'bundle': 'entries', 'entry': 'code/runner/tests/box_job_entries.py:slow',
                               'args': ['600']}], fetch=[])
        with self.quiet(), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            BR.run_session(r, plan, RULING)
        self.assertTrue(calls)
        self.assertTrue(r.state()['deleted'])
        self.assertFalse(self.excluded())
        self.kill_job('j1')


class TestTeardownFirst(Case):
    """Review SHOULD 1: the teardown runs first; a failed stop write or exclude write never skips it; a
    DeleteUnconfirmed is never hidden."""

    @needs_licence_list
    def test_a_failing_stop_write_never_skips_the_licence_teardown(self):
        r = self.checked('train')
        self.B.faults({'put_rc': 5})

        class Boom(ST.StopStore):
            def write(self, run_id, record):
                raise ST.StopConflict('another record')
        r.cfg.stops = Boom(home=os.path.join(self.tmp, 'stops2'), mirror=False)
        with self.quiet(), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(BaseException) as cm:
            r.stage(self.tools('train'), RULING)
        self.assertIsInstance(cm.exception, BR.LicenceStop)
        self.assertIn('STOP RECORD WAS NOT WRITTEN', str(cm.exception))
        self.assertTrue(r.state()['deleted'], 'the licence stop never tore the box down')

    def test_a_failing_exclude_write_never_skips_the_host_teardown(self):
        self.B.plant({'host': {'landlock_abi': 0}})
        r = self.rented('cpu')
        write(BR.exclude_path(self.cfg), 'not json')               # add_exclude raises
        with self.quiet(), contextlib.redirect_stderr(io.StringIO()) as err, \
                self.assertRaises(BaseException) as cm:
            r.check(RULING, regime_python=sys.executable)
        self.assertIsInstance(cm.exception, BR.HostRefused)
        self.assertTrue(r.state()['deleted'])
        self.assertIn('the exclude list was not written', str(cm.exception))
        self.assertIn('NOT EXCLUDED', err.getvalue())

    @needs_licence_list
    def test_a_delete_unconfirmed_is_never_hidden(self):
        r = self.checked('train')
        self.B.faults({'put_rc': 5, 'delete_rc': 3})
        with self.quiet(), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(BR.BoxError) as cm:
            r.stage(self.tools('train'), RULING)
        self.assertIsInstance(cm.exception, BR.DeleteUnconfirmed)   # not LicenceStop
        self.assertEqual(self.stops.read(RUN)['kind'], 'licence')    # the stop record was still written
        self.assertIn('no retry', ' '.join(getattr(cm.exception, '__notes__', [])))
        self.B.faults({})
        self.teardown(r)
        self.B.plant({'host': {'landlock_abi': 0}})
        r = self.opened('cpu', run='r3a-l1a-host')
        with self.quiet():
            r.rent(RULING, gpu='RTX 5090')
        self.B.faults({'delete_rc': 3})
        with self.quiet(), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(BR.BoxError) as cm:
            r.check(RULING, regime_python=sys.executable)
        self.assertIsInstance(cm.exception, BR.DeleteUnconfirmed)   # not HostRefused
        self.assertIn('9001', read(BR.exclude_path(self.cfg))['machines'])
        self.B.faults({})
        self.teardown(r)
        self.B.plant({})
        r = self.opened('train', run='r3a-l1a-body')
        with self.quiet():
            r.rent(RULING, gpu='RTX 5090')
        self.B.faults({'delete_rc': 3})
        with self.quiet(), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(BR.DeleteUnconfirmed) as cm:
            with r.session(RULING):
                raise ValueError('the body')
        self.assertIsInstance(cm.exception.__context__, ValueError)
        self.B.faults({})
        self.teardown(r)


class TestSignalsAndProgress(Case):
    def test_a_signal_never_cuts_the_delete(self):
        """Review SHOULD 2: the delete is a child in its own session, waited for through SIGINT and SIGTERM; the
        interrupt is raised once the delete is confirmed."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(sig=sig):
                r = self.rented('judge')
                self.B.faults({'delete_sleep': 4})
                threading.Timer(1.5, lambda: os.kill(os.getpid(), sig)).start()
                with self.quiet(), contextlib.redirect_stderr(io.StringIO()) as err, \
                        self.assertRaises(KeyboardInterrupt):
                    with r.session(RULING):
                        r.teardown('done', RULING)
                self.B.faults({})
                self.assertIn('waiting for it to end', err.getvalue())
                self.assertTrue(r.state()['deleted'], 'the delete was cut')
                ev = self.events(r)
                self.assertIn('deleted', ev)
                self.assertIn('closed', ev)

    @needs_licence_list
    def test_the_stall_rule_holds_across_processes(self):
        """Review SHOULD 3: poll's observations are journalled and replayed on load."""
        r = self.staged()
        with self.quiet():
            r.run('s', 'entries', 'code/runner/tests/box_job_entries.py:slow', ['600'], RULING)
        self.addCleanup(self.kill_job, 's')
        now = [time.time()]
        self.cfg.clock = lambda: now[0]
        time.sleep(0.3)
        self.assertEqual(r.poll('s')['state'], 'running')
        r2 = BR.BoxRound.load(self.cfg, r.round_id)               # another process: the CLI
        self.assertEqual(r2.progress, r.progress)
        self.assertEqual(r2.progress['last_growth'], now[0])
        now[0] += (BR.STALL_MIN + 1) * 60
        d = BR.BoxRound.load(self.cfg, r.round_id).tend(RULING)
        self.assertEqual(d[0], 'stop')
        self.assertIn('stall', d[1])
        self.cfg.clock = time.time
        self.teardown(r)


class TestRegimeKeysAndQuota(Case):
    @needs_licence_list
    def test_run_env_never_sets_a_regime_key(self):
        """Review SHOULD 4 (the reviewer's P3)."""
        r = self.checked('cpu', regime_python=sys.executable)
        with self.quiet():
            r.stage(self.tools('cpu'), RULING)
            r.stage(self.entries('cpu'), RULING)
        for i, env in enumerate(({'OPENBLAS_CORETYPE': 'HASWELL'}, {'OPENBLAS_NUM_THREADS': '16'},
                                 {'OMP_NUM_THREADS': '4'}, {'MKL_NUM_THREADS': '2'}, {'NPY_DISABLE_CPU_FEATURES': 'X'},
                                 {'CHARGEN_BOX_CPUS': '99'}, {'BLENDER_THREADS': '64'})):
            with self.subTest(env=env), self.assertRaises(BR.BoxError) as cm:
                r.run(f'e{i}', 'entries', 'code/runner/tests/box_job_entries.py:env', [], RULING, env=env)
            self.assertIn('run(env) refused', str(cm.exception))
        self.assertFalse([e for e in r.events if e['ev'] == 'run'])
        with self.quiet():
            r.run('ok', 'entries', 'code/runner/tests/box_job_entries.py:env', [], RULING, env={'MY_FLAG': '1'})
        v = self.wait_job(r, 'ok')['result']['value']
        self.assertEqual((v['OPENBLAS_CORETYPE'], v['OPENBLAS_NUM_THREADS']), (None, '1'))
        for role in ('judge', 'train'):
            self.assertTrue(BR.env_problems(role, {'OPENBLAS_CORETYPE': 'HASWELL'}))
            self.assertTrue(BR.env_problems(role, {'OMP_NUM_THREADS': '2'}))
            self.assertEqual(BR.env_problems(role, {'HF_HOME': '/root/hf'}), [])
        self.assertTrue(BR.env_problems('judge', {'HF_HUB_OFFLINE': '0'}))           # a declared key, not BLAS
        self.assertEqual(BR.env_problems('train', {'HF_HUB_OFFLINE': '0'}), [])
        self.teardown(r)

    def test_a_cpu_box_without_a_quota_is_refused(self):
        """Review SHOULD 5: no cpu.max quota refuses server and cpu boxes; judge and train record it."""
        write(os.path.join(self.B.cg, 'cpu.max'), 'max 100000\n')
        r = self.rented('cpu')
        with self.quiet(), self.assertRaises(BR.HostRefused) as cm:
            r.check(RULING, regime_python=sys.executable)
        self.assertIn('NO_CPU_QUOTA', str(cm.exception))
        self.assertTrue(r.state()['deleted'])
        j = self.opened('judge', run='r3a-l1a-judge-q')
        with self.quiet():
            j.rent(RULING, gpu='H100 SXM')
            rec = j.check(RULING)
        self.assertIsNone(rec['cpus'])
        self.teardown(j)


class TestTornJournals(Case):
    """NIT: a torn last line is dropped and reported, so the round still loads and tears down."""

    def read(self, p):
        try:
            return BR.read_jsonl(p)
        except BR.BoxError as e:
            self.fail(f'a journal torn by a crash was refused: {e}')

    def test_read_and_append(self):
        p = os.path.join(self.tmp, 'j.jsonl')
        write(p, '{"ev": "a"}\n{"ev": "b"}\n{"ev": "tor')
        recs, notes = self.read(p)
        self.assertEqual([r['ev'] for r in recs], ['a', 'b'])
        self.assertIn('torn last line', notes[0])
        BR.append_jsonl(p, {'ev': 'c'})
        recs, notes = self.read(p)
        self.assertEqual([r['ev'] for r in recs], ['a', 'b', BR.TORN, 'c'])
        self.assertIn('torn line #2', notes[0])
        BR.append_jsonl(p, {'ev': 'd'})
        self.assertEqual([r['ev'] for r in self.read(p)[0]], ['a', 'b', BR.TORN, 'c', 'd'])
        write(p, '{"ev": "a"}\nnot json\n{"ev": "b"}\n')           # damage, not a crash: refused
        with self.assertRaises(BR.BoxError):
            BR.read_jsonl(p)

    def test_a_round_with_a_torn_last_line_tears_down(self):
        r = self.rented()
        with open(r.journal_path, 'ab') as f:
            f.write(b'{"ev": "probe", "mode": "ho')
        with contextlib.redirect_stderr(io.StringIO()) as err:
            r2 = BR.BoxRound.load(self.cfg, r.round_id)
        self.assertIn('torn last line', err.getvalue())
        with self.quiet():
            cost = r2.teardown('done', RULING)
        self.assertTrue(cost['confirmed'])
        with contextlib.redirect_stderr(io.StringIO()):
            ev = self.events(BR.BoxRound.load(self.cfg, r.round_id))
        self.assertEqual(ev[-3:], ['teardown', 'deleted', 'closed'])
        self.assertIn(BR.TORN, ev)


# ===================================================================================================== patch 4: network
def bpf_run(prog, nr, args=(), arch=None):
    """A seccomp BPF interpreter for the four opcodes box_netlock uses, over one struct seccomp_data."""
    a6 = [int(x) & (2 ** 64 - 1) for x in (list(args) + [0] * 6)[:6]]
    data = struct.pack('<iIQ6Q', nr, NL.AUDIT_ARCH_X86_64 if arch is None else arch, 0, *a6)
    acc, pc = 0, 0
    for _ in range(10000):
        code, jt, jf, k = prog[pc]
        if code == NL.BPF_LD_W_ABS:
            acc, pc = struct.unpack_from('<I', data, k)[0], pc + 1
        elif code == NL.BPF_JEQ_K:
            pc += 1 + (jt if acc == k else jf)
        elif code == NL.BPF_JGE_K:
            pc += 1 + (jt if acc >= k else jf)
        elif code == NL.BPF_RET_K:
            return k
        else:
            raise AssertionError(f'opcode {code:#x}')
    raise AssertionError('the program does not end')


class TestNetLockPure(unittest.TestCase):
    def test_the_filter_refuses_every_socket_domain_but_af_unix(self):
        P = NL.program()
        eperm, enosys = NL.RET_ERRNO | errno.EPERM, NL.RET_ERRNO | errno.ENOSYS
        for nr in (41, 53):                                                   # socket, socketpair
            with self.subTest(nr=nr):
                self.assertEqual(bpf_run(P, nr, [1, 1, 0]), NL.RET_ALLOW)
                self.assertEqual(bpf_run(P, nr, [1 | (5 << 32), 1, 0]), NL.RET_ALLOW)    # the kernel's int: low 32
                for dom in (0, 2, 3, 10, 16, 17, 38, 44, 0xFFFFFFFF):           # inet, ax25, inet6, netlink, packet...
                    self.assertEqual(bpf_run(P, nr, [dom, 1, 0]), eperm, dom)
        for nr in (425, 426, 427):                                           # io_uring: no socket without socket()
            self.assertEqual(bpf_run(P, nr, [1, 0]), enosys)
        for nr in (101, 311, 438):                                           # NIT 8: ptrace, process_vm_writev,
            self.assertEqual(bpf_run(P, nr, [2, 0]), eperm, nr)             # pidfd_getfd
        self.assertEqual(NL.DENIED, {'ptrace': 101, 'process_vm_writev': 311, 'pidfd_getfd': 438})
        for nr in (0, 1, 42, 43, 49, 50, 56, 57, 59, 272, 288, 310, 317, 434, 444):  # the rest is allowed
            self.assertEqual(bpf_run(P, nr, [2, 0]), NL.RET_ALLOW, nr)
        self.assertEqual(bpf_run(P, 41, [1], arch=0x40000003), NL.RET_KILL_PROCESS)      # i386 (socketcall)
        self.assertEqual(bpf_run(P, 0x40000000 + 41, [1]), NL.RET_KILL_PROCESS)            # x32
        self.assertEqual(NL.ALLOWED_DOMAINS, (socket_af_unix(),))
        self.assertEqual(NL.SECCOMP_FILTER_FLAG_TSYNC, 1)

    def test_problems_of_a_self_test_report(self):
        refused = {'rc': -1, 'errno': errno.EPERM}
        good = {'inet': {'made': False, 'errno': 1}, 'inet6': {'made': False, 'errno': 13}, 'unix': {'made': True},
                'socketpair': {'made': True}, 'no_new_privs': '1', 'seccomp': '2', 'seccomp_filters': '2',
                'ptrace': refused, 'pidfd_getfd': refused, 'process_vm_writev': refused}
        self.assertEqual(NL.problems(good, '1'), [])
        self.assertEqual(NL.problems(good, None), [])
        for over in ({'inet': {'made': True, 'errno': 0}}, {'inet6': {'made': True, 'errno': 0}},
                     {'inet6': {'made': False, 'errno': 97}}, {'inet': {'made': False, 'errno': 0}}, {'inet6': None},
                     {'unix': {'made': False, 'errno': 1}}, {'socketpair': {'made': False, 'errno': 1}},
                     {'no_new_privs': '0'}, {'seccomp': '0'}, {'seccomp': None},
                     {'ptrace': {'rc': -1, 'errno': errno.ESRCH}}, {'pidfd_getfd': {'rc': -1, 'errno': errno.EBADF}},
                     {'process_vm_writev': {'rc': 0, 'errno': 0}}, {'ptrace': None}):
            with self.subTest(over=over):
                self.assertNotEqual(NL.problems(dict(good, **over), '1'), [])
        self.assertNotEqual(NL.problems(good, '2'), [])                    # no filter more than before the lock
        self.assertNotEqual(NL.problems(None), [])
        self.assertNotEqual(NL.problems('x'), [])

    def test_the_lock_is_the_server_role_s_alone(self):
        self.assertEqual({r: BR.ROLE_SPEC[r]['net'] for r in BR.ROLES},
                         {'server': 'unix', 'eval': 'open', 'judge': 'open', 'train': 'open', 'cpu': 'open'})
        ev = BR.ROLE_SPEC['eval']
        self.assertEqual((ev['gpu'], ev['blender'], ev['landlock'], ev['regime'], ev['quota']),
                         ('RTX 5090', True, 'refuse', 'native', 'refuse'))
        self.assertEqual(BR.NET_OPEN_ALLOW, {HDRI_ENTRY: True})
        self.assertEqual(BR.LOCKED_SPEC_KEYS, ('net',))
        self.assertIn('box_netlock.py', BR.TOOLS)
        for plan, ok in (({'run': [{'job': 'f', 'bundle': 'b', 'entry': HDRI_ENTRY, 'net': 'open',
                                    'args': ['--out', '/hd']}]}, True),
                         ({'run': [{'job': 'f', 'bundle': 'b', 'entry': HDRI_ENTRY, 'net': 'unix'}]}, False),
                         ({'run': [{'job': 'f', 'bundle': 'b', 'entry': HDRI_ENTRY, 'net': True}]}, False),
                         ({'run': [{'job': 'f', 'bundle': 'b', 'entry': HDRI_ENTRY, 'args': ['--out=/hd']}]}, True),
                         ({'run': [{'job': 't', 'bundle': 'b', 'entry': 'code/r1_codeact/train.py:main',      # S2
                                    'net': 'open'}]}, False),
                         ({'run': [{'job': 't', 'bundle': 'b', 'entry': 'code/r1_codeact/train.py:main'}]}, True)):
            with self.subTest(plan=plan):
                self.assertEqual(BR.plan_problems(plan) == [], ok, BR.plan_problems(plan))

    def test_the_host_probe_records_capeff_and_unshare(self):
        h = BP.host()
        self.assertIn('cap_eff', h)
        self.assertIn('unshare_rn', h)
        self.assertIsInstance(h['unshare_rn'], dict)
        self.assertEqual(set(h['unshare_rn']), {'tool', 'rc', 'err', 'ok', 'syscall_errno'})
        self.assertIsInstance(h['unshare_rn']['syscall_errno'], int)
        with mock.patch.object(BP.shutil, 'which', lambda name: None):
            u = BP.unshare_rn()
        self.assertEqual((u['tool'], u['rc'], u['ok']), (None, None, False))
        self.assertIsInstance(u['syscall_errno'], int)
        for over in ({'unshare_rn': {'ok': False, 'rc': 1}}, {'unshare_rn': None}, {'cap_eff': '000001ffffffffff'},
                     {'cap_eff': None}):
            self.assertEqual(BR.host_problems(dict(h, **over)), BR.host_problems(h), over)    # never a refusal


def socket_af_unix():
    import socket
    return socket.AF_UNIX


class TestNetLockJob(unittest.TestCase):
    """box_job.py --net and box_netlock.py, each in its own process (the lock is never installed in this one)."""

    def job(self, net, func, args=(), harness=None, extra=()):
        d = tempfile.mkdtemp(dir=BASE)
        status = os.path.join(d, 'st')
        bj = ['--status', status, '--net', net, '--root', ROOT, *extra, '--entry', f'{ENTRIES}:{func}', '--', *args]
        cmd = [sys.executable, '-I', '-B'] + ([HARNESS, harness, '--'] if harness else [BOXJOB]) + bj
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        files = {n: read(os.path.join(status, n)) for n in ('result.json', 'stop.json', 'started.json', 'netlock.json',
                                                            'thread_first.json') if os.path.exists(os.path.join(status, n))}
        return p.returncode, files, p

    def marker(self):
        return os.path.join(tempfile.mkdtemp(dir=BASE), 'ran')

    def test_a_locked_job_tree_makes_no_socket_but_af_unix(self):
        m = self.marker()
        rc, f, p = self.job('unix', 'net_probe', [m])
        self.assertEqual(rc, 0, p.stdout[-800:] + p.stderr[-800:])
        v = f['result.json']['value']
        for k in ('inet', 'inet6', 'udp', 'netlink', 'pair_inet'):
            self.assertEqual(v['self'][k], errno.EPERM, k)
        self.assertEqual(v['self']['unix'], 0)
        self.assertEqual(v['status'], {'seccomp': '2', 'no_new_privs': '1'})
        g = v['grandchild']
        self.assertEqual((g['inet'], g['inet6'], g['unix'], g['seccomp'], g['no_new_privs'], g['depth']),
                         (errno.EPERM, errno.EPERM, 0, '2', '1', 2))                 # inherited across two execs
        self.assertEqual((v['socketpair'], v['unix_path'], v['mp_queue'], v['mp_pipe']), ('x', 'y', 7, 'z!'))
        self.assertEqual(v['io_uring_errno'], errno.ENOSYS)
        nl = f['netlock.json']
        self.assertIs(nl['ok'], True)
        self.assertEqual((nl['problems'], nl['self_test']['problems']), ([], []))
        self.assertEqual(nl['self_test']['child']['inet'], {'made': False, 'errno': errno.EPERM})
        self.assertEqual(f['started.json']['net'], 'unix')
        self.assertNotIn('stop.json', f)
        self.assertTrue(os.path.exists(m))

    def test_an_open_job_is_not_locked(self):
        rc, f, p = self.job('open', 'net_probe')
        self.assertEqual(rc, 0, p.stderr[-800:])
        v = f['result.json']['value']
        self.assertEqual((v['self']['inet'], v['grandchild']['inet']), (0, 0))
        self.assertNotIn('netlock.json', f)
        self.assertEqual(f['started.json']['net'], 'open')

    def test_a_lock_that_fails_stops_the_job_before_its_entry(self):
        rc, f, p = self.job('unix', 'net_probe', [self.marker()], harness='none')       # the harness itself is sound
        self.assertEqual(rc, 0, p.stderr[-800:])
        for fault, why in (('allow_inet', 'socket(AF_INET) was not refused'), ('no_install', 'not refused'),
                           ('install_raises', 'install broke'), ('child_missing', 'did not run'),
                           ('module_missing', 'No such file')):
            with self.subTest(fault):
                m = self.marker()
                rc, f, p = self.job('unix', 'net_probe', [m], harness=fault)
                self.assertEqual(rc, BJ.EXIT_CRASH, p.stderr[-800:])
                s = f['stop.json']
                self.assertEqual((s['kind'], s['phase']), ('crash', 'check'))
                self.assertNotIn('result.json', f)
                self.assertFalse(os.path.exists(m))                             # the entry never ran
                self.assertIs(f['netlock.json']['ok'], False)
                self.assertIn(why, json.dumps(f['netlock.json']['problems']))

    def test_a_thread_started_before_the_lock_is_locked_too(self):
        rc, f, p = self.job('unix', 'done', [], harness='thread_first')
        self.assertEqual(rc, 0, p.stderr[-800:])
        self.assertEqual(f['thread_first.json'], {'errno': errno.EPERM})

    def test_status_return(self):
        rc, f, _ = self.job('open', 'returns', ['0'], extra=['--status-return'])
        self.assertEqual((rc, f['result.json']['value']), (0, 0))
        rc, f, _ = self.job('open', 'returns', ['3'], extra=['--status-return'])
        self.assertEqual(rc, BJ.EXIT_CRASH)
        s = f['stop.json']
        self.assertEqual((s['kind'], s['phase'], s['exception']), ('crash', 'run', 'ExitStatus'))
        self.assertIn('exit status 3', s['message'])
        self.assertNotIn('result.json', f)
        rc, f, _ = self.job('open', 'returns', ['3'])                            # without the flag: a value
        self.assertEqual((rc, f['result.json']['value']), (0, 3))

    def test_net_is_required(self):
        for net in (None, 'tcp', ''):
            with self.subTest(net=net):
                status = os.path.join(tempfile.mkdtemp(dir=BASE), 'st')
                argv = [sys.executable, '-I', '-B', BOXJOB, '--status', status, '--root', ROOT] + \
                    (['--net', net] if net is not None else []) + ['--entry', f'{ENTRIES}:done']
                p = subprocess.run(argv, capture_output=True, text=True, timeout=60)
                self.assertEqual(p.returncode, 2)
                self.assertFalse(os.path.exists(status))
        status = os.path.join(tempfile.mkdtemp(dir=BASE), 'st')                 # patch 4: --root is required too
        p = subprocess.run([sys.executable, '-I', '-B', BOXJOB, '--status', status, '--net', 'open', '--entry',
                            f'{ENTRIES}:done'], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2)
        self.assertFalse(os.path.exists(status))

    def test_the_wrapper(self):
        code = ('import socket\ntry:\n    socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n    print("made")\n'
                'except OSError as e:\n    print("errno", e.errno)\n')
        p = subprocess.run([sys.executable, '-I', '-B', NETLOCK, '--', sys.executable, '-I', '-S', '-c', code],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual((p.returncode, p.stdout.strip()), (0, f'errno {errno.EPERM}'), p.stderr[-500:])
        self.assertIn('@@NETLOCK@@ locked', p.stderr)
        p = subprocess.run([sys.executable, '-I', '-B', NETLOCK, '--self-test'], capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr[-500:])
        p = subprocess.run([sys.executable, '-I', '-B', NETLOCK], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2)
        p = subprocess.run([sys.executable, '-I', '-B', HARNESS, 'wrapper_allow_inet'], capture_output=True,
                           text=True, timeout=120)
        self.assertEqual(p.returncode, NL.EXIT_REFUSED, p.stderr[-500:])
        self.assertIn('@@NETLOCK@@ refused', p.stderr)

    def test_the_wrapper_refuses_on_any_install_failure(self):
        """Patch 4 v2, NIT 6: whatever install() raises (an OSError, even a KeyboardInterrupt), the wrapper prints
        its refusal and exits EXIT_REFUSED, never a traceback with exit 1."""
        for fault, why in (('wrapper_install_raises', 'install broke'), ('wrapper_interrupt', 'KeyboardInterrupt')):
            with self.subTest(fault):
                p = subprocess.run([sys.executable, '-I', '-B', HARNESS, fault], capture_output=True, text=True,
                                   timeout=120)
                self.assertEqual(p.returncode, NL.EXIT_REFUSED, p.stderr[-500:])
                self.assertIn('@@NETLOCK@@ refused', p.stderr)
                self.assertIn(why, p.stderr)
                self.assertNotIn('Traceback', p.stderr)


_P4_BUNDLES = {}


class NetRoundCase(Case):
    """Helpers of the lock-per-role tests (no test of its own). Bundles are built once per module (the licence guard's
    walk of D: costs about 10 s a build) under BASE."""

    def cached(self, role, name, items, **kw):
        if (role, name) not in _P4_BUNDLES:
            _P4_BUNDLES[(role, name)] = BR.build_bundle(role, name, items, os.path.join(BASE, 'p4_bundles', role),
                                                        **dict({'git_sha': file_sha}, **kw))
        return _P4_BUNDLES[(role, name)]

    def tools(self, role=None):
        return self.cached(role or self.ROLE, 'l1a_tools', BR.tools_items(ROOT))

    def entries(self, role=None, name='entries'):
        return self.cached(role or self.ROLE, name, [(ENTRIES, 'code/runner/tests/box_job_entries.py')])

    def fresh_box(self):
        """A new fake box (a round stages its tools once per box folder): the next round rents it."""
        stop_box(self, self.B)
        self.B = Box(tempfile.mkdtemp(prefix='b_', dir=self.tmp))
        self.addCleanup(stop_box, self, self.B)
        os.environ['FAKE_VB_CONF'] = self.B.conf                    # setUp's patch.dict restores it
        self.cfg = self.config()

    def staged_role(self, role):
        s = BR.ROLE_SPEC[role]
        kw = {}
        if s['regime'] == 'native':
            kw['regime_python'] = sys.executable
        if s['blender']:
            kw['blender_python'] = sys.executable
        r = self.checked(role, **kw)
        with self.quiet():
            r.stage(self.tools(role), RULING)
            r.stage(self.entries(role), RULING)
        return r

    def hdri_bundle(self, role='server'):
        """The stand-in at scene_server/box/hdri_fetch.py of a fake repository (a code file ships from its own
        repository path), pinned by its own sha256 (the git seam)."""
        repo = os.path.join(BASE, 'p4_standin_repo')
        standin = os.path.join(repo, 'scene_server', 'box', 'hdri_fetch.py')
        if not os.path.exists(standin):
            write(standin, HDRI_STANDIN)
        return self.cached(role, 'hdri', [(standin, 'code/scene_server/box/hdri_fetch.py')], repo=repo,
                           git_sha=lambda rel: BR.sha256_file(standin) if rel == 'scene_server/box/hdri_fetch.py'
                           else None)

    def run_ev(self, r, job):
        return [e for e in r.events if e['ev'] == 'run' and e['job'] == job][0]

    def hd(self, tag='hd'):
        """An absolute folder for an HDRI fetch's --out (patch 5: a planned fetch names exactly one)."""
        return os.path.join(self.tmp, 'hdri_out', tag)


class TestNetLockRound(NetRoundCase):
    """The lock per role on the fake box (ruling (A)), the HDRI fetch's exception, the eval role's agent kernel."""

    @needs_licence_list
    def test_a_server_box_locks_every_job_and_eval_and_train_boxes_do_not(self):
        for role, locked in (('server', True), ('eval', False), ('train', False)):
            with self.subTest(role):
                self.fresh_box()
                r = self.staged_role(role)
                job = f'n{role}'
                with self.quiet():
                    r.run(job, 'entries', 'code/runner/tests/box_job_entries.py:net_probe', [], RULING)
                p = self.wait_job(r, job, 180)
                self.assertEqual(p['state'], 'done', p)
                v = p['result']['value']
                want = errno.EPERM if locked else 0
                self.assertEqual((v['self']['inet'], v['self']['inet6'] if locked else want, v['grandchild']['inet']),
                                 (want, want, want))
                self.assertEqual((v['socketpair'], v['unix_path'], v['mp_pipe']), ('x', 'y', 'z!'))
                self.assertEqual(self.run_ev(r, job)['net'], 'unix' if locked else 'open')
                st = read(os.path.join(self.B.w, 'jobs', job, 'started.json'))
                self.assertEqual(st['net'], 'unix' if locked else 'open')
                self.assertEqual(os.path.exists(os.path.join(self.B.w, 'jobs', job, 'netlock.json')), locked)
                self.teardown(r)

    @needs_licence_list
    def test_the_agent_kernel_has_no_network_in_an_eval_or_a_server_job(self):
        """Ruling (A): model-written code never has a network in any role: the eval box's jobs are open (vLLM),
        and the agent kernel there still runs under lockdown.py's own filter; under the server lock it starts too."""
        for role in ('eval', 'server'):
            with self.subTest(role):
                self.fresh_box()
                r = self.staged_role(role)
                job = f'k{role}'
                with self.quiet():
                    r.run(job, 'entries', 'code/runner/tests/box_job_entries.py:agent_kernel', [PROTO], RULING)
                p = self.wait_job(r, job, 180)
                self.assertEqual(p['state'], 'done', p)
                v = p['result']['value']
                self.assertEqual(v['verify'], [])
                self.assertIs(v['kernel_socket_refused'], True)
                self.assertIs(v['kernel_unix_socket_refused'], True)
                self.assertEqual((v['kernel_seccomp'], v['kernel_nnp']), ('2', '1'))
                self.assertEqual(v['job']['inet'], 0 if role == 'eval' else errno.EPERM)
                self.teardown(r)

    @needs_licence_list
    def test_net_open_is_only_for_the_hdri_fetch_and_only_first(self):
        r = self.staged_role('server')
        with self.quiet():
            r.stage(self.hdri_bundle(), RULING)
        with self.assertRaises(BR.BoxError) as cm:
            r.run('x', 'entries', 'code/runner/tests/box_job_entries.py:net_probe', [], RULING, net='open')
        self.assertIn('only for', str(cm.exception))
        for bad in ('unix', 'tcp', True):
            with self.assertRaises(BR.BoxError):
                r.run('x', 'hdri', HDRI_ENTRY, ['0'], RULING, net=bad)
        self.assertFalse(r.has('run'))
        gate = os.path.join(self.tmp, 'gate')
        with self.quiet():
            r.run('f', 'hdri', HDRI_ENTRY, ['0', gate], RULING, net='open', records_stop=False)
        ev = self.run_ev(r, 'f')
        self.assertEqual((ev['net'], ev['net_open_allow'], ev['status_return'], ev['records_stop']),
                         ('open', True, True, False))
        with self.assertRaises(BR.BoxError) as cm:                         # the open job has not ended
            r.run('n', 'entries', 'code/runner/tests/box_job_entries.py:net_probe', [], RULING)
        self.assertIn('have not ended', str(cm.exception))
        write(gate, 'go')
        p = self.wait_job(r, 'f', 120)
        self.assertEqual((p['state'], p['result']['value']), ('done', 0))   # it made its inet socket: open
        st = read(os.path.join(self.B.w, 'jobs', 'f', 'started.json'))
        self.assertEqual((st['net'], st['status_return']), ('open', True))
        with self.quiet():
            r.run('n', 'entries', 'code/runner/tests/box_job_entries.py:net_probe', [], RULING)
        p = self.wait_job(r, 'n', 180)
        self.assertEqual((p['state'], p['result']['value']['self']['inet']), ('done', errno.EPERM))
        self.assertEqual(self.run_ev(r, 'n')['net'], 'unix')
        with self.assertRaises(BR.BoxError) as cm:                         # a locked job has started: no more open
            r.run('f2', 'hdri', HDRI_ENTRY, ['0'], RULING, net='open')
        self.assertIn('before any locked job', str(cm.exception))
        self.teardown(r)

    @needs_licence_list
    def test_a_failed_hdri_fetch_is_a_crash_of_the_round_not_the_run(self):
        r = self.staged_role('server')
        with self.quiet():
            r.stage(self.hdri_bundle(), RULING)
            r.run('f', 'hdri', HDRI_ENTRY, ['1'], RULING, net='open', records_stop=False)
        p = self.wait_job(r, 'f', 120)
        self.assertEqual((p['state'], p['stop']['exception'], p['stop']['phase']), ('crash', 'ExitStatus', 'run'))
        self.assertIsNone(self.stops.read(RUN))
        self.teardown(r)

    @on_the_original_laptop
    def test_stage_m1_goes_to_eval_boxes_too(self):
        log = os.path.join(self.tmp, 'm1calls.jsonl')
        fake = write(os.path.join(self.tmp, 'fake_m1', 'm1_box_v2.py'),
                     f'import sys\nopen({log!r}, "a").write(sys.argv[1] + "\\n")\n')
        sd = os.path.join(self.tmp, 'm1stage')
        os.makedirs(sd)
        write(os.path.join(sd, 'stage.json'), json.dumps({'uploads': {}}))
        r = self.checked('train')
        r.cfg.m1_box, r.cfg.m1_stage = fake, sd
        with self.assertRaises(BR.BoxError) as cm:
            r.stage_m1(RULING)
        self.assertIn('server and eval boxes only', str(cm.exception))
        self.teardown(r)
        self.fresh_box()
        r = self.checked('eval', regime_python=sys.executable, blender_python=sys.executable)
        r.cfg.m1_box, r.cfg.m1_stage = fake, sd
        with self.quiet():
            r.stage_m1(RULING)
        self.assertEqual(text(log).split(), ['push', 'verify'])
        self.assertTrue(r.has('staged', name='m1_box_v2'))
        self.teardown(r)

    def test_spec_over_cannot_set_the_lock(self):
        for role, net in (('server', 'open'), ('eval', 'unix'), ('judge', 'unix')):
            with self.subTest(role), self.assertRaises(BR.BoxError) as cm:
                BR.BoxRound.open(self.cfg, RUN, role, RULING, spec_over={'net': net})
            self.assertIn("['net']", str(cm.exception))

    @on_the_original_laptop
    def test_capeff_and_unshare_are_recorded_never_refused(self):
        u = {'tool': '/usr/bin/unshare', 'rc': 1, 'err': 'unshare failed: Operation not permitted', 'ok': False,
             'syscall_errno': 1}
        self.B.plant({'host': {'cap_eff': '00000000a80425fb', 'unshare_rn': u}})
        r = self.rented('server')
        with self.quiet():
            rec = r.check(RULING, regime_python=sys.executable, blender_python=sys.executable)
        self.assertEqual((rec['cap_eff'], rec['unshare_rn']), ('00000000a80425fb', u))
        host = [e for e in r.events if e['ev'] == 'probe' and e['mode'] == 'host'][0]
        self.assertEqual((host['problems'], host['rec']['unshare_rn']), ([], u))
        self.assertEqual(r.last('checked')['unshare_rn'], u)
        self.teardown(r)

    @needs_licence_list
    def test_a_session_runs_the_open_job_first_and_to_its_end(self):
        r = self.opened('server')
        desc = lambda d: d['tar'][:-4] + '.json'                              # noqa: E731
        plan = write(os.path.join(self.tmp, 'plan.json'), json.dumps({
            'rent': {'gpu': 'RTX 5090'}, 'check': {'regime_python': sys.executable, 'blender_python': sys.executable},
            'stage': [desc(self.tools('server')), desc(self.entries('server')), desc(self.hdri_bundle())],
            'run': [{'job': 'n', 'bundle': 'entries', 'entry': 'code/runner/tests/box_job_entries.py:net_probe'},
                    {'job': 'f', 'bundle': 'hdri', 'entry': HDRI_ENTRY, 'args': ['0', '--out', self.hd()],
                     'net': 'open'}],
            'poll_s': 0.2}))
        with mock.patch.object(BR, 'Config', lambda: self.cfg), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(BR.main(['session', r.round_id, plan, '--ruling', RULING]), 0)
        res = json.loads(out.getvalue().strip().splitlines()[-1])
        self.assertEqual(res['jobs'], {'f': 'done', 'n': 'done'})
        r = BR.BoxRound.load(self.cfg, r.round_id)
        evs = [(e['ev'], e.get('job')) for e in r.events if e['ev'] in ('run', 'job_end')]
        self.assertEqual(evs, [('run', 'f'), ('job_end', 'f'), ('run', 'n'), ('job_end', 'n')])
        self.assertEqual((self.run_ev(r, 'f')['net'], self.run_ev(r, 'f')['records_stop'], self.run_ev(r, 'n')['net']),
                         ('open', False, 'unix'))
        self.assertTrue(r.state()['deleted'])

    @needs_licence_list
    def test_a_failed_open_job_ends_the_session_before_any_locked_job(self):
        r = self.opened('server')
        desc = lambda d: d['tar'][:-4] + '.json'                              # noqa: E731
        plan = {'rent': {'gpu': 'RTX 5090'}, 'check': {'regime_python': sys.executable, 'blender_python': sys.executable},
                'stage': [desc(self.tools('server')), desc(self.entries('server')), desc(self.hdri_bundle())],
                'run': [{'job': 'n', 'bundle': 'entries', 'entry': 'code/runner/tests/box_job_entries.py:net_probe'},
                        {'job': 'f', 'bundle': 'hdri', 'entry': HDRI_ENTRY, 'args': ['2', '--out', self.hd()],
                         'net': 'open'}],
                'poll_s': 0.2}
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:
            BR.run_session(r, plan, RULING)
        self.assertIn("'f': 'crash'", str(cm.exception))
        r = BR.BoxRound.load(self.cfg, r.round_id)
        self.assertEqual([(e['ev'], e.get('job')) for e in r.events if e['ev'] in ('run', 'job_end')],
                         [('run', 'f'), ('job_end', 'f')])
        self.assertIsNone(self.stops.read(RUN))                              # a helper's crash: the round, not the run
        self.assertTrue(r.state()['deleted'])



_CVT = None
ENV_OF = 'code/runner/tests/box_job_entries.py:env_of'


def converter_fixture():
    """scene_server/tests/m1_converter_test.py (its fake Blender and m1 W), loaded once with sys.path restored."""
    global _CVT
    if _CVT is None:
        saved = list(sys.path)
        try:
            _CVT = _load('l1a_m1_converter_for_test', os.path.join(ROOT, 'scene_server', 'tests', 'm1_converter_test.py'))
        finally:
            sys.path[:] = saved
    return _CVT


class TestConverterRound(Case):
    """Patch 5: on a server or eval box with the m1 stage the converter step (install_converter) runs first,
    under the network lock in either role, from the m1 stage's own root; no other job starts before it has ended done;
    then every job gets BLENDER_USER_RESOURCES and CHARGEN_BOX_TEMPLATE; a refusal is phase 'check' and keeps the gate
    shut; the session runs it after the open HDRI job and before the locked ones. The m1 W is a fixture (made-up
    bytes, the fake Blender of m1_converter_test.py); stage_m1 runs a fake m1_box_v2.py."""
    cached = TestNetLockRound.cached
    tools = TestNetLockRound.tools
    entries = TestNetLockRound.entries
    fresh_box = TestNetLockRound.fresh_box
    staged_role = TestNetLockRound.staged_role
    hdri_bundle = TestNetLockRound.hdri_bundle
    run_ev = TestNetLockRound.run_ev
    hd = TestNetLockRound.hd

    @contextlib.contextmanager
    def fine(self, what):
        """Quiet, and a BoxError on a path that must pass is a failed check (a mutant's kill counts by assertion)."""
        with self.quiet():
            try:
                yield
            except BR.BoxError as e:
                self.fail(f'{what}: {e}')

    def m1_fixture(self, tag, **mode):
        """(m1 W, fake Blender, its folder) under tag; the W holds the side script and bundle_guard.py at their repo
        paths under code/."""
        C = converter_fixture()
        w = C.make_w(os.path.join(self.tmp, tag, 'm1w'))
        for rel in ('scene_server/tests/m1_box_v2_side.py', 'scene_server/bundle_guard.py'):
            shutil.copyfile(os.path.join(ROOT, rel), write(os.path.join(w, 'code', rel), b''))
        os.makedirs(os.path.join(w, 'data', 'env'), exist_ok=True)          # the m1 stage's env part (link_env)
        write(os.path.join(w, BR.REDNESS_REL), '{"made": "up"}\n')           # the redness part (made-up bytes)
        folder = os.path.join(self.tmp, tag, 'bl')
        return w, C.make_blender(folder, **mode), folder

    def m1_cfg(self, cfg, w):
        fake = write(os.path.join(self.tmp, 'fake_m1', 'm1_box_v2.py'), 'import sys\nsys.exit(0)\n')
        sd = os.path.join(self.tmp, 'm1stage')
        if not os.path.exists(os.path.join(sd, 'stage.json')):
            write(os.path.join(sd, 'stage.json'), json.dumps({'uploads': {}}))
        cfg.m1_box, cfg.m1_stage, cfg.m1_w = fake, sd, w
        cfg.env_mnt = os.path.join(os.path.dirname(w), 'root', 'mnt', 'd')     # link_env's fake root (no mount)
        os.makedirs(os.path.dirname(cfg.env_mnt), exist_ok=True)

    def m1_box(self, role, tag=None, **mode):
        self.fresh_box()
        r = self.staged_role(role)
        w, bl, folder = self.m1_fixture(tag or role, **mode)
        self.m1_cfg(r.cfg, w)
        with self.quiet():
            r.stage_m1(RULING)
        return r, w, bl, folder

    @needs_licence_list
    def test_the_converter_runs_first_under_the_lock_and_then_every_job_gets_its_profile(self):
        C = converter_fixture()
        for role in ('server', 'eval'):
            with self.subTest(role):
                r, w, bl, folder = self.m1_box(role)
                self.assertTrue(r.m1_gated())
                with self.assertRaises(BR.BoxError) as cm:
                    r.run('x', 'entries', ENV_OF, [], RULING)
                self.assertIn('no job starts before the converter step', str(cm.exception))
                for job, bundle, entry in (('converter', 'entries', ENV_OF), ('c2', BR.M1_BUNDLE, BR.CONVERTER_ENTRY)):
                    with self.assertRaises(BR.BoxError) as cm:
                        r.run(job, bundle, entry, [w, bl], RULING)
                    self.assertIn('the converter step is', str(cm.exception))
                with self.quiet():
                    r.stage(self.hdri_bundle(role), RULING)
                    r.run('f', 'hdri', HDRI_ENTRY, ['0', '--out', self.hd(role)], RULING, net='open',
                          records_stop=False)
                self.assertEqual(self.wait_job(r, 'f', 120)['state'], 'done')
                with self.quiet():
                    ev = r.install_converter(RULING, blender=bl)
                self.assertEqual((ev['ev'], ev['blender']), ('converter_ok', bl))
                c = self.run_ev(r, 'converter')
                self.assertEqual((c['bundle'], c['entry'], c['args'], c['net'], c['records_stop']),
                                 (BR.M1_BUNDLE, BR.CONVERTER_ENTRY, [w, bl], 'unix', False))
                st = read(os.path.join(self.B.w, 'jobs', 'converter', 'started.json'))
                self.assertEqual((st['root'], st['net']), (os.path.join(w, 'code'), 'unix'))
                self.assertTrue(os.path.exists(os.path.join(self.B.w, 'jobs', 'converter', 'netlock.json')))
                calls = C.blender_calls(folder)
                self.assertEqual([x['kind'] for x in calls], ['install', 'enable', 'template'])
                self.assertEqual({x['inet'] for x in calls}, {errno.EPERM})          # Blender under the lock
                self.assertEqual(calls[0]['argv'][:3], ['-t', str(BR.BLENDER_THREADS), '--offline-mode'])
                with self.quiet():
                    r.run('x', 'entries', ENV_OF, ['BLENDER_USER_RESOURCES', 'CHARGEN_BOX_TEMPLATE'], RULING)
                p = self.wait_job(r, 'x', 120)
                self.assertEqual(p['state'], 'done', p)
                self.assertEqual(p['result']['value'], {'BLENDER_USER_RESOURCES': f'{w}/profile',
                                                        'CHARGEN_BOX_TEMPLATE': f'mh:{w}/mh/template/mh01'})
                self.assertEqual(self.run_ev(r, 'x')['net'], 'unix' if role == 'server' else 'open')
                n = len(r.events)
                with self.quiet():
                    self.assertEqual(r.install_converter(RULING, blender=bl)['ev'], 'converter_ok')
                self.assertEqual([e for e in r.events[n:] if e['ev'] == 'run'], [])     # done once per box
                self.assertEqual(len(C.blender_calls(folder)), 3)
                self.teardown(r)

    @needs_licence_list
    def test_a_refusal_is_phase_check_and_keeps_the_gate_shut(self):
        r, w, bl, folder = self.m1_box('server', template='fail')
        with self.assertRaises(BR.BoxError) as cm:
            r.install_converter(RULING)                  # no Blender beside the checked python (a venv)
        self.assertIn('no Blender binary', str(cm.exception))
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:
            r.install_converter(RULING, blender=bl)
        self.assertIn('phase check; no fallback', str(cm.exception))
        stop = read(os.path.join(self.B.w, 'jobs', 'converter', 'stop.json'))
        self.assertEqual((stop['kind'], stop['exception'], stop['phase']), ('crash', 'ConverterRefused', 'check'))
        self.assertIsNone(self.stops.read(RUN))          # the box's check, not the run's
        self.assertTrue(r.has('converter_refused'))
        self.assertFalse(r.has('converter_ok'))
        with self.assertRaises(BR.BoxError) as cm:
            r.run('x', 'entries', ENV_OF, [], RULING)
        self.assertIn('no job starts before the converter step', str(cm.exception))
        self.teardown(r)

    @needs_licence_list
    def test_a_box_without_the_m1_stage_has_no_gate_and_no_round_keys(self):
        self.fresh_box()
        r = self.staged_role('server')
        self.assertFalse(r.m1_gated())
        self.assertEqual(r.round_env(), [])
        with self.quiet():
            r.run('x', 'entries', ENV_OF, ['BLENDER_USER_RESOURCES', 'CHARGEN_BOX_TEMPLATE'], RULING)
        p = self.wait_job(r, 'x', 120)
        self.assertEqual(p['result']['value'], {'BLENDER_USER_RESOURCES': None, 'CHARGEN_BOX_TEMPLATE': None})
        with self.assertRaises(BR.BoxError) as cm:
            r.install_converter(RULING, blender='/x/blender')
        self.assertIn('stage the m1 bundle first', str(cm.exception))
        self.teardown(r)

    @needs_licence_list
    def test_a_session_runs_the_converter_after_the_open_job_and_before_the_locked_ones(self):
        r = self.opened('server')
        w, bl, folder = self.m1_fixture('session')
        self.m1_cfg(self.cfg, w)
        desc = lambda d: d['tar'][:-4] + '.json'                              # noqa: E731
        plan = {'rent': {'gpu': 'RTX 5090'}, 'check': {'regime_python': sys.executable, 'blender_python': sys.executable},
                'stage': [desc(self.tools('server')), desc(self.entries('server')), desc(self.hdri_bundle())],
                'stage_m1': True, 'converter': {'blender': bl},
                'run': [{'job': 'n', 'bundle': 'entries', 'entry': ENV_OF, 'args': ['CHARGEN_BOX_TEMPLATE']},
                        {'job': 'f', 'bundle': 'hdri', 'entry': HDRI_ENTRY, 'args': ['0', '--out', self.hd()],
                         'net': 'open'}],
                'poll_s': 0.2}
        try:
            with self.quiet():
                res = BR.run_session(r, plan, RULING)
        except BR.BoxError as e:
            self.fail(f'the session did not run the converter before the locked job: {e}')
        self.assertEqual(res['jobs'], {'f': 'done', 'converter': 'done', 'n': 'done'})
        r = BR.BoxRound.load(self.cfg, r.round_id)
        self.assertEqual([(e['ev'], e.get('job')) for e in r.events if e['ev'] in ('run', 'job_end')],
                         [('run', 'f'), ('job_end', 'f'), ('run', 'converter'), ('job_end', 'converter'),
                          ('run', 'n'), ('job_end', 'n')])
        self.assertEqual([self.run_ev(r, j)['net'] for j in ('f', 'converter', 'n')], ['open', 'unix', 'unix'])
        self.assertTrue(r.state()['deleted'])

    @needs_licence_list
    def test_a_server_job_gets_the_hdri_folder_and_a_cpu_job_does_not(self):
        """The coordinator, 17 Nov evening: every job on a server box with the m1 stage gets MH_ENV_HDRI_DIRS=<the
        --out folder of the box's latest HDRI fetch that ended done>, and none but the converter step and the fetch
        starts before one has (a crashed fetch, or a latest fetch without exactly one full --out, keeps them out); a
        cpu job gets nothing; run(env) never sets it, in any role. CHARGEN_HDRI_MANIFEST_DIR is never set (dropped:
        link_env instead). (On a server box the open fetch runs before any locked job, the converter included.)"""
        keys = ['MH_ENV_HDRI_DIRS', 'CHARGEN_HDRI_MANIFEST_DIR']
        gate = 'no job starts before an HDRI fetch'
        hd = self.hd()
        r, w, bl, folder = self.m1_box('server', tag='crashed')
        with self.fine('the HDRI fetch is refused'):
            r.stage(self.hdri_bundle(), RULING)
            r.run('f0', 'hdri', HDRI_ENTRY, ['1', '--out', hd], RULING, net='open', records_stop=False)
        self.assertNotEqual(self.wait_job(r, 'f0', 120)['state'], 'done')
        self.assertIsNone(r.hdri_out())
        with self.fine('the converter step is gated'):
            r.install_converter(RULING, blender=bl)                              # exempt: no fetch ended done
        self.assertNotIn('MH_ENV_HDRI_DIRS', dict(self.run_ev(r, 'converter')['env']['set']))
        with self.assertRaises(BR.BoxError) as cm:
            r.run('x0', 'entries', ENV_OF, keys, RULING)                       # a crashed fetch opens nothing
        self.assertIn(gate, str(cm.exception))
        self.assertFalse(r.has('run', job='x0'))
        self.teardown(r)
        r, w, bl, folder = self.m1_box('server')
        with self.fine('the HDRI fetch is refused'):
            r.stage(self.hdri_bundle(), RULING)
            r.run('f', 'hdri', HDRI_ENTRY, ['0', '--out', hd], RULING, net='open', records_stop=False)
        self.assertEqual(self.wait_job(r, 'f', 120)['state'], 'done')
        self.assertEqual(r.hdri_out(), hd)
        with self.fine('a server job after a done fetch is gated'):
            r.install_converter(RULING, blender=bl)
            r.run('x', 'entries', ENV_OF, keys, RULING)
        p = self.wait_job(r, 'x', 120)
        self.assertEqual(p['state'], 'done', p)
        self.assertEqual(p['result']['value'], {'MH_ENV_HDRI_DIRS': hd, 'CHARGEN_HDRI_MANIFEST_DIR': None})
        self.assertEqual(self.run_ev(r, 'x')['net'], 'unix')                    # the server job: locked
        self.assertEqual(dict(self.run_ev(r, 'converter')['env']['set'])['MH_ENV_HDRI_DIRS'], hd)
        r.events.append({'ev': 'run', 'job': 'g', 'entry': BR.HDRI_FETCH_ENTRY, 'args': ['--out', '/g']})
        self.assertEqual(r.hdri_out(), hd)                                      # a fetch that has not ended
        r.events.append({'ev': 'job_end', 'job': 'g', 'state': 'crash'})
        self.assertEqual(r.hdri_out(), hd)                                      # nor one that crashed
        r.events.append({'ev': 'job_end', 'job': 'g', 'state': 'done'})
        self.assertEqual(r.hdri_out(), '/g')
        self.assertEqual((HDRI_ENTRY, set(BR.NET_OPEN_ALLOW)), (BR.HDRI_FETCH_ENTRY, {BR.HDRI_FETCH_ENTRY}))
        r.events += [{'ev': 'run', 'job': 'g2', 'entry': BR.HDRI_FETCH_ENTRY, 'args': ['--out', '/a', '--out=/b']},
                     {'ev': 'job_end', 'job': 'g2', 'state': 'done'}]               # a latest fetch with a repeat
        self.assertIsNone(r.hdri_out())
        with self.assertRaises(BR.BoxError) as cm:
            r.run('x2', 'entries', ENV_OF, keys, RULING)
        self.assertIn(gate, str(cm.exception))
        del r.events[-5:]                                                       # the made-up ones
        self.teardown(r)
        self.fresh_box()
        r = self.staged_role('cpu')
        with self.quiet():
            r.run('c', 'entries', ENV_OF, keys, RULING)
        p = self.wait_job(r, 'c', 120)
        self.assertEqual(p['result']['value'], {k: None for k in keys})
        self.assertEqual(r.round_env(), [])
        self.teardown(r)
        for role in BR.ROLES:
            with self.subTest(role=role):
                self.assertTrue(any('MH_ENV_HDRI_DIRS' in x for x in BR.env_problems(role, {'MH_ENV_HDRI_DIRS': '/x'})))
        for args, want in ((['--out', '/a/b'], '/a/b'), (['--out=/a/b/'], '/a/b'), (['--out', 'rel'], None), ([], None),
                           (['--out'], None), (['0', '--manifest', '/m', '--out', '/o'], '/o'), (['--ou', '/a'], None),
                           (['--o=/a'], None), (['--out', '/a', '--out=/b'], None), (['--out', '/a//b/'], '/a/b'),
                           (['--out', '/a', '--o', '/b'], None)):
            with self.subTest(args=args):
                self.assertEqual(BR.out_arg(args), want)

    @needs_licence_list
    def test_server_and_render_jobs_get_ps1_s_part_folders_and_a_cpu_job_none(self):
        """The coordinator, 17 Nov evening: every job on a server or eval (render) box with the m1 stage gets PS1's
        part folders at their box paths under <m1 W> (ps1_final_2102.md sections 2 and 6); a cpu job gets none;
        run(env) never sets one, in any role. The paths are m1_box_v2's parts (its PART_PREFIX and the redness rule),
        and each key is one its reader reads (a source check: the readers are frozen)."""
        keys = [k for k, _ in BR.M1_PART_ENV]
        self.assertEqual(dict(BR.M1_PART_ENV), {
            'CHARGEN_MH_LIB': 'mh/lib', 'CHARGEN_MH_LIB_V2': 'mh/authority/lib_2026-11-12_v2',
            'CHARGEN_MH_LIB_V21': 'mh/authority/lib_2026-11-12_v21/s075', 'CHARGEN_E2_OUT': 'mh/authority/e2_face',
            'CHARGEN_START_V21': 'mh/authority/start_v21', 'CHARGEN_FIT_PRIOR_V21': 'mh/authority/fit_prior_v21',
            'CHARGEN_WP4_EVAL': 'mh/authority/wp4_eval', 'CHARGEN_REDNESS_TABLE': 'mh/redness/redness_regions_v1.json',
            'CHARGEN_R3A_E_MASK': 'mh/authority/r3a_e_mask/r3a_e_face_mask.json'})
        MB = _load('l1a_m1_box_v2_for_parts', os.path.join(ROOT, 'scene_server', 'tests', 'm1_box_v2.py'))
        src = text(os.path.join(ROOT, 'scene_server', 'tests', 'm1_box_v2.py'))
        for k, rel in BR.M1_PART_ENV:
            with self.subTest(part_of=k):
                part = {'CHARGEN_REDNESS_TABLE': 'redness', 'CHARGEN_MH_LIB': 'lib_core'}.get(k, 'authority')
                self.assertTrue((rel + '/').startswith(MB.PART_PREFIX[part]), (rel, MB.PART_PREFIX[part]))
        self.assertIn("'mh/redness/redness_regions_v1.json'", src)                 # the redness part's one file
        readers = {'CHARGEN_MH_LIB': 'scene_server/backend.py', 'CHARGEN_MH_LIB_V2': 'scene_server/facelib.py',
                   'CHARGEN_MH_LIB_V21': 'scene_server/facelib.py', 'CHARGEN_E2_OUT': 'scene_server/backend.py',
                   'CHARGEN_START_V21': 'scene_server/facelib.py', 'CHARGEN_FIT_PRIOR_V21': 'scene_server/facelib.py',
                   'CHARGEN_WP4_EVAL': 'scene_server/placed_guard.py',
                   'CHARGEN_REDNESS_TABLE': 'scene_server/prim/skinlib.py'}
        for k, f in readers.items():
            with self.subTest(reader=k):
                self.assertIn(f"'{k}'", text(os.path.join(ROOT, f)))
        self.assertIn("redness_regions_v1.json'", text(os.path.join(ROOT, 'scene_server', 'prim', 'skinlib.py')))
        WE = ast.parse(text(os.path.join(ROOT, 'scene_server', 'backend.py')))
        we = [ast.literal_eval(n.value) for n in WE.body if isinstance(n, ast.Assign)
              and any(getattr(x, 'id', None) == 'WORKER_ENV' for x in n.targets)][0]
        self.assertEqual(sorted(set(keys) - set(we)), sorted(keys))                # none reaches the worker (reported)
        self.assertIn('MH_ENV_HDRI_DIRS', we)
        r, w, bl, folder = self.m1_box('eval')
        with self.quiet():
            r.stage(self.hdri_bundle('eval'), RULING)
            r.run('f', 'hdri', HDRI_ENTRY, ['0', '--out', self.hd()], RULING, records_stop=False)
        self.assertEqual(self.wait_job(r, 'f', 120)['state'], 'done')
        with self.quiet():
            r.install_converter(RULING, blender=bl)
            r.run('x', 'entries', ENV_OF, keys, RULING)
        p = self.wait_job(r, 'x', 120)
        self.assertEqual(p['state'], 'done', p)
        self.assertEqual(p['result']['value'], {k: f'{w}/{rel}' for k, rel in BR.M1_PART_ENV})
        self.teardown(r)
        self.fresh_box()
        r = self.staged_role('cpu')
        with self.quiet():
            r.run('c', 'entries', ENV_OF, keys, RULING)
        p = self.wait_job(r, 'c', 120)
        self.assertEqual(p['result']['value'], {k: None for k in keys})
        self.teardown(r)
        for role in BR.ROLES:
            for k in keys:
                with self.subTest(role=role, key=k):
                    self.assertTrue(any(k in x for x in BR.env_problems(role, {k: '/x'})))

    def test_a_planned_hdri_fetch_has_exactly_one_full_out(self):
        """The coordinator, 17 Nov evening: plan_problems refuses an HDRI fetch job unless its args hold exactly one
        full --out X or --out=X with X absolute: an abbreviation argparse would take, a repeat or none is refused
        before any rent (and the session rents nothing)."""
        job = lambda args: {'run': [{'job': 'f', 'bundle': 'hdri', 'entry': HDRI_ENTRY, 'args': args}]}  # noqa: E731
        for args, text in ((['0', '--out', '/hd'], None), (['--out=/hd'], None),
                           (['0', '--out', '/a', '--report', '/r'], None),
                           (['0'], 'exactly one --out argument, not 0'), ([], 'exactly one --out argument, not 0'),
                           (['--ou', '/hd'], "'--ou' is an abbreviation"), (['--o=/hd'], "'--o' is an abbreviation"),
                           (['--out', '/a', '--out', '/b'], 'not 2'), (['--out=/a', '--ou=/b'], 'not 2'),
                           (['--out', 'hd'], 'is an absolute folder'), (['--out'], 'is an absolute folder'),
                           (['--out='], 'is an absolute folder')):
            with self.subTest(args=args):
                bad = BR.plan_problems(job(args))
                if text is None:
                    self.assertEqual(bad, [])
                else:
                    self.assertTrue(any(text in b for b in bad), bad)
        other = {'run': [{'job': 't', 'bundle': 'b', 'entry': 'code/r1_codeact/train.py:main', 'args': ['--ou', 'x']}]}
        self.assertEqual(BR.plan_problems(other), [])                           # other entries: their own args
        plan = dict(job(['0', '--ou', '/hd']), rent={'gpu': 'RTX 5090'})
        r = self.opened('server')
        n = len(self.B.calls())
        with self.assertRaises(BR.BoxError) as cm:
            BR.run_session(r, plan, RULING)
        self.assertIn("'--ou' is an abbreviation", str(cm.exception))
        self.assertFalse(r.has('renting') or r.has('rented'))
        self.assertEqual(len(self.B.calls()), n)                                # nothing was rented

    @needs_licence_list
    def test_a_converter_wait_with_no_answer_is_the_host_s_fault(self):
        """Patch 6 (review SHOULD 1): a BoxFault in the converter's wait (UNKNOWN_LIMIT polls with no answer) keeps its
        class through install_converter: the session's teardown records host_fault and excludes the host. Only the
        plain refusal is wrapped (test_a_refusal_is_phase_check_and_keeps_the_gate_shut)."""
        r = self.opened('server', run='r3a-l1a-p6-cvfault', session=False)
        w, bl, folder = self.m1_fixture('cvfault')
        self.m1_cfg(self.cfg, w)
        desc = lambda d: d['tar'][:-4] + '.json'                              # noqa: E731
        plan = {'rent': {'gpu': 'RTX 5090'},
                'check': {'regime_python': sys.executable, 'blender_python': sys.executable},
                'stage': [desc(self.tools('server')), desc(self.entries('server')), desc(self.hdri_bundle())],
                'stage_m1': True, 'converter': {'blender': bl},
                'run': [{'job': 'n', 'bundle': 'entries', 'entry': ENV_OF, 'args': []},
                        {'job': 'f', 'bundle': 'hdri', 'entry': HDRI_ENTRY, 'args': ['0', '--out', self.hd()],
                         'net': 'open'}],
                'poll_s': 0.2}
        B, run = self.B, r.run

        def run_then_no_answer(job, *a, **kw):
            out = run(job, *a, **kw)
            if job == BR.CONVERTER_JOB:                                         # from now on the pid probe is silent
                B.faults({'ssh_rc': 255, 'ssh_rc_match': "' pid "})
            return out
        r.run = run_then_no_answer
        self.cfg.sleep = lambda s: None if s == BR.UNKNOWN_PAUSE_S else time.sleep(0.2)
        with self.quiet(), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(BR.BoxError) as cm:
            BR.run_session(r, plan, RULING)
        self.B.faults({})
        self.assertIsInstance(cm.exception, BR.BoxFault)
        self.assertIn(f'{BR.UNKNOWN_LIMIT} polls in a row had no answer', str(cm.exception))
        r = BR.BoxRound.load(self.cfg, r.round_id)
        self.assertEqual([(e['error'], e['host_fault']) for e in r.events if e['ev'] == 'step_failed'],
                         [('BoxFault', True)])
        self.assertTrue(r.state()['deleted'])
        with open(BR.exclude_path(self.cfg)) as f:
            self.assertIn('BOX_FAULT', f.read())
        self.assertFalse(r.has('job_end', job='n') or r.has('run', job='n'))

    def test_a_plan_with_stage_m1_needs_exactly_one_hdri_fetch(self):
        """Patch 6 (review SHOULD 2): plan_problems refuses stage_m1 with any job outside NET_OPEN_ALLOW unless the
        plan holds exactly one HDRI fetch job; such a plan rents nothing."""
        locked = {'job': 'n', 'bundle': 'entries', 'entry': ENV_OF, 'args': []}
        fetch = lambda j: {'job': j, 'bundle': 'hdri', 'entry': HDRI_ENTRY,             # noqa: E731
                           'args': ['0', '--out', self.hd(j)], 'net': 'open'}
        text = 'stage_m1 with a locked job needs exactly one HDRI fetch job'
        for runs, n in (([locked], 0), ([locked, fetch('f1'), fetch('f2')], 2)):
            with self.subTest(fetches=n):
                plan = {'rent': {'gpu': 'RTX 5090'}, 'stage_m1': True, 'run': runs}
                self.assertTrue(any(text in b and f'not {n}' in b for b in BR.plan_problems(plan)),
                                BR.plan_problems(plan))
                r = self.opened('server', run=f'r3a-l1a-p6-nofetch-{n}')
                calls = len(self.B.calls())
                with self.assertRaises(BR.BoxError) as cm:
                    BR.run_session(r, plan, RULING)
                self.assertIn(text, str(cm.exception))
                self.assertFalse(r.has('renting') or r.has('rented'))
                self.assertEqual(len(self.B.calls()), calls)                    # nothing was rented
        for plan in ({'stage_m1': True, 'run': [locked, fetch('f')]}, {'stage_m1': True, 'run': [fetch('f')]},
                     {'stage_m1': True}, {'run': [locked]}):
            with self.subTest(plan=plan):
                self.assertEqual(BR.plan_problems(plan), [])

    def test_an_hdri_fetch_out_is_not_under_mnt_d_or_the_env_part(self):
        """Patch 6: an HDRI fetch's --out is never under /data (only link_env's two links go there) or
        inside the m1 stage's env part (M1_W/data/env)."""
        env = f'{BR.M1_W}/{BR.M1_ENV_REL}'
        for v, bad in (('/data', True), ('/data/chargen_data/x', True), ('/data/../data/x', True), (env, True),
                       (env + '/hdri', True), ('/datax', False), (BR.M1_W + '/data/envx', False),
                       ('/root/hdri', False)):
            with self.subTest(out=v):
                why = BR.out_problem(['0', '--out', v])
                if bad:
                    self.assertIn('--out is not under', str(why))
                else:
                    self.assertIsNone(why)

    @needs_licence_list
    def test_stage_refuses_a_bundle_named_m1_box_v2(self):
        """Patch 6: only stage_m1 puts the m1 stage up; a descriptor named m1_box_v2 is refused before
        anything is sent (it would make m1_gated() true without the stage)."""
        self.fresh_box()
        r = self.checked('server', regime_python=sys.executable, blender_python=sys.executable)
        d = BR.build_bundle('server', BR.M1_BUNDLE, [(ENTRIES, 'code/runner/tests/box_job_entries.py')],
                            os.path.join(self.tmp, 'm1name'), git_sha=file_sha)
        calls = len(self.B.calls())
        with self.assertRaises(BR.BoxError) as cm:
            r.stage(d, RULING)
        self.assertIn(f'a bundle may not be named {BR.M1_BUNDLE}', str(cm.exception))
        self.assertEqual(len(self.B.calls()), calls)
        self.assertFalse(r.has('staged', name=BR.M1_BUNDLE))
        self.assertFalse(r.m1_gated())
        self.teardown(r)

    @needs_licence_list
    def test_link_env_checks_the_box_s_answer(self):
        """Patch 6 (review NIT r01): an answer that says ok with links other than the two asked for is refused."""
        r, w, bl, folder = self.m1_box('server', tag='answer')
        other = [{'link': '/x/hdri', 'target': '/y', 'kept': False}, {'link': '/x/red', 'target': '/z', 'kept': False}]
        r.ssh = lambda cmd, timeout=None: (0, '@@ENVLINK@@ ' + json.dumps({'ok': True, 'links': other, 'made': []}))
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:
            r.link_env(RULING)
        self.assertIn('the env link step refused', str(cm.exception))
        self.assertFalse(r.has('env_linked'))
        self.assertTrue(r.has('env_link_refused'))
        del r.ssh
        self.teardown(r)

    def test_the_env_link_script_refuses_a_link_outside_the_mount_root(self):
        """Patch 6 (review NIT r02): ENV_LINK_SRC itself refuses a link that is not under MNT, making nothing."""
        root = os.path.join(self.tmp, 'r02')
        mnt, target = os.path.join(root, 'mnt', 'd'), os.path.join(root, 'W', 'data', 'env')
        os.makedirs(target)
        os.makedirs(os.path.dirname(mnt))
        before = self.tree_under(root)
        for link in (os.path.join(root, 'elsewhere', 'hdri'), mnt + 'x/hdri'):
            with self.subTest(link=link):
                p = subprocess.run([sys.executable, '-I', '-B', '-c', BR.ENV_LINK_SRC, mnt, link, target, 'dir'],
                                   capture_output=True, text=True, timeout=60)
                self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
                rec = json.loads(p.stdout.strip().splitlines()[-1][len('@@ENVLINK@@ '):])
                self.assertIn('a link is not under the mount root', rec['why'])
                self.assertEqual(self.tree_under(root), before)

    def tree_under(self, root):
        out = set()
        for d, dirs, files in os.walk(root):
            for n in dirs + files:
                out.add(os.path.relpath(os.path.join(d, n), root))
        return out

    @needs_licence_list
    def test_the_env_link_on_a_fake_root(self):
        """The coordinator, 17 Nov evening: after stage_m1, link_env makes exactly two links under <mnt> with their
        missing parent folders and nothing else: chargen_data/server_env/hdri_manifest_63f0221a -> <m1 W>/data/env and
        chargen_data/metahuman/p6_regions/redness_regions_v1.json -> <m1 W>/mh/redness/redness_regions_v1.json; done
        once; existing right links are kept; the converter step runs it first. The paths are PE.HDRI_MANIFEST_DIR and
        skinlib.SIDE_TABLE's default (frozen code: read from source)."""
        r, w, bl, folder = self.m1_box('server')
        mnt = r.cfg.env_mnt
        root = os.path.dirname(os.path.dirname(mnt))
        before = self.tree_under(root)
        with self.quiet():
            ev = r.link_env(RULING)
        link, rlink = os.path.join(mnt, BR.HDRI_LINK_REL), os.path.join(mnt, BR.REDNESS_LINK_REL)
        self.assertEqual([os.path.islink(link), os.path.islink(rlink)], [True, True])
        self.assertEqual(os.readlink(link), f'{w}/data/env')                     # the staged folder, exactly
        self.assertEqual(os.readlink(rlink), f'{w}/mh/redness/redness_regions_v1.json')   # the staged file, exactly
        self.assertEqual(ev['links'], [{'link': link, 'target': f'{w}/data/env', 'kept': False},
                                       {'link': rlink, 'target': f'{w}/{BR.REDNESS_REL}', 'kept': False}])
        self.assertEqual(ev['made'], [mnt, f'{mnt}/chargen_data', f'{mnt}/chargen_data/server_env',
                                      f'{mnt}/chargen_data/metahuman', f'{mnt}/chargen_data/metahuman/p6_regions'])
        made = {'mnt/d', 'mnt/d/chargen_data', 'mnt/d/chargen_data/server_env',
                'mnt/d/chargen_data/server_env/hdri_manifest_63f0221a', 'mnt/d/chargen_data/metahuman',
                'mnt/d/chargen_data/metahuman/p6_regions',
                'mnt/d/chargen_data/metahuman/p6_regions/redness_regions_v1.json'}
        self.assertEqual(self.tree_under(root) - before, made)                  # nothing else
        n = len(r.events)
        with self.quiet():
            self.assertEqual(r.link_env(RULING)['ev'], 'env_linked')
        self.assertEqual(len(r.events), n)                                        # once per box
        with self.quiet():
            r.install_converter(RULING, blender=bl)
        self.assertEqual(len([e for e in r.events if e['ev'] == 'env_linked']), 1)
        self.teardown(r)
        PE = ast.parse(text(os.path.join(ROOT, 'scene_server', 'prim', 'env.py')))
        pinned = [ast.literal_eval(n.value) for n in PE.body if isinstance(n, ast.Assign)
                  and any(getattr(t, 'id', None) == 'HDRI_MANIFEST_DIR' for t in n.targets)]
        self.assertEqual(pinned, [f'{BR.MNT_D}/{BR.HDRI_LINK_REL}'])
        SL = ast.parse(text(os.path.join(ROOT, 'scene_server', 'prim', 'skinlib.py')))
        side = [n.value for n in SL.body if isinstance(n, ast.Assign)
                and any(getattr(t, 'id', None) == 'SIDE_TABLE' for t in n.targets)]
        self.assertEqual(len(side), 1)                                          # os.environ.get(KEY) or '<default>'
        self.assertIsInstance(side[0], ast.BoolOp)
        self.assertEqual(side[0].values[0].args[0].value, 'CHARGEN_REDNESS_TABLE')
        self.assertEqual(ast.literal_eval(side[0].values[1]), f'{BR.MNT_D}/{BR.REDNESS_LINK_REL}')
        self.assertEqual(dict(BR.M1_PART_ENV)['CHARGEN_REDNESS_TABLE'], BR.REDNESS_REL)
        self.assertEqual(BR.MNT_D, '/data')
        self.assertEqual(self.config(env_mnt=None).env_mnt, BR.MNT_D)              # the default: the real path
        r, w, bl, folder = self.m1_box('server', tag='kept')                     # kept: a link to the same folder
        mnt = r.cfg.env_mnt
        os.makedirs(os.path.join(mnt, 'chargen_data', 'server_env'))
        os.symlink(f'{w}/data/env', os.path.join(mnt, BR.HDRI_LINK_REL))
        with self.quiet():
            self.assertEqual([x['kept'] for x in r.link_env(RULING)['links']], [True, False])
        self.teardown(r)

    @needs_licence_list
    def test_the_env_link_refuses(self):
        """link_env refuses, making nothing: where the mount root is a mount point (the laptop's D:, or /proc), where
        the link exists and is not a link to the env part, where the env part is not a real folder; and before
        stage_m1 or on a box without Blender."""
        cases = []
        r, w, bl, folder = self.m1_box('server')
        mnt = r.cfg.env_mnt
        r.cfg.env_mnt = '/proc'                                                  # a mount point on every Linux host
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:
            r.link_env(RULING)
        self.assertIn('/proc is a mount point', str(cm.exception))
        if os.path.ismount('/data'):                                            # the laptop's D:: refused first thing
            r.cfg.env_mnt = '/data'
            with self.quiet(), self.assertRaises(BR.BoxError) as cm:
                r.link_env(RULING)
            self.assertIn('/data is a mount point', str(cm.exception))
            cases.append('laptop D:')
        r.cfg.env_mnt = mnt
        root = os.path.dirname(os.path.dirname(mnt))
        os.makedirs(os.path.join(mnt, 'chargen_data', 'server_env'))
        other = os.path.join(self.tmp, 'other_env')
        os.makedirs(other)
        os.symlink(other, os.path.join(mnt, BR.HDRI_LINK_REL))                  # a link to another folder
        before = self.tree_under(root)
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:
            r.link_env(RULING)
        self.assertIn('exists and is not a link to', str(cm.exception))
        os.remove(os.path.join(mnt, BR.HDRI_LINK_REL))
        os.makedirs(os.path.join(mnt, BR.HDRI_LINK_REL))                        # a real folder there
        with self.quiet(), self.assertRaises(BR.BoxError):
            r.link_env(RULING)
        os.rmdir(os.path.join(mnt, BR.HDRI_LINK_REL))
        other2 = os.path.join(self.tmp, 'other_data')
        os.makedirs(other2)
        os.rename(os.path.join(mnt, 'chargen_data'), os.path.join(self.tmp, 'cd_aside'))
        os.symlink(other2, os.path.join(mnt, 'chargen_data'))                   # an ancestor of the link is a link
        before2 = self.tree_under(root) | self.tree_under(other2)
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:
            r.link_env(RULING)
        self.assertIn('an existing ancestor of the link', str(cm.exception))
        self.assertEqual(os.listdir(other2), [])
        self.assertEqual(self.tree_under(root) | self.tree_under(other2), before2)
        os.remove(os.path.join(mnt, 'chargen_data'))
        os.rename(os.path.join(self.tmp, 'cd_aside'), os.path.join(mnt, 'chargen_data'))
        shutil.rmtree(os.path.join(w, 'data', 'env'))
        os.symlink(other, os.path.join(w, 'data', 'env'))                       # the env part is a link, not a folder
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:
            r.link_env(RULING)
        self.assertIn('is not a real folder', str(cm.exception))
        os.remove(os.path.join(w, 'data', 'env'))
        os.makedirs(os.path.join(w, 'data', 'env'))                             # the env part is right again
        real_data = os.path.join(self.tmp, 'real_data')                         # patch 6 (review SHOULD 4): W/data is
        os.rename(os.path.join(w, 'data'), real_data)                           # a link to a real folder, so W/data/env
        os.symlink(real_data, os.path.join(w, 'data'))                          # is a real folder behind a link
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:
            r.link_env(RULING)
        self.assertIn('is not a real folder', str(cm.exception))
        os.remove(os.path.join(w, 'data'))
        os.rename(real_data, os.path.join(w, 'data'))
        red = os.path.join(w, BR.REDNESS_REL)
        os.rename(red, red + '.aside')
        for how in ('link', 'folder', 'missing'):                               # the redness target is wrong
            if how == 'link':
                os.symlink(red + '.aside', red)
            elif how == 'folder':
                os.makedirs(red)
            with self.subTest(redness_target=how), self.quiet(), self.assertRaises(BR.BoxError) as cm:
                r.link_env(RULING)
            self.assertIn('is not a real regular file', str(cm.exception))
            (os.remove if how == 'link' else os.rmdir if how == 'folder' else (lambda p: None))(red)
        os.rename(red + '.aside', red)
        rdir = os.path.join(mnt, os.path.dirname(BR.REDNESS_LINK_REL))
        os.makedirs(rdir)
        os.symlink(other, os.path.join(mnt, BR.REDNESS_LINK_REL))               # a redness link to elsewhere
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:
            r.link_env(RULING)
        self.assertIn('exists and is not a link to', str(cm.exception))
        os.remove(os.path.join(mnt, BR.REDNESS_LINK_REL))
        os.rmdir(rdir)
        os.rmdir(os.path.dirname(rdir))
        os.symlink(other2, os.path.join(mnt, 'chargen_data', 'metahuman'))     # a linked ancestor of the redness link
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:
            r.link_env(RULING)
        self.assertIn('an existing ancestor of the link', str(cm.exception))
        self.assertEqual(os.listdir(other2), [])
        os.remove(os.path.join(mnt, 'chargen_data', 'metahuman'))
        self.assertFalse(os.path.lexists(os.path.join(mnt, BR.HDRI_LINK_REL)))  # the first pair was never made
        self.assertEqual(self.tree_under(root) - before, set())
        self.assertFalse(r.has('env_linked'))
        self.assertEqual(len([e for e in r.events if e['ev'] == 'env_link_refused']), 11 + len(cases))   # + SHOULD 4
        os.symlink(other, os.path.join(w, 'data', 'env.aside'))
        os.rename(os.path.join(w, 'data', 'env'), os.path.join(w, 'data', 'env.real'))
        os.rename(os.path.join(w, 'data', 'env.aside'), os.path.join(w, 'data', 'env'))   # wrong again: a link
        with self.quiet(), self.assertRaises(BR.BoxError) as cm:                # the gate stays shut
            r.install_converter(RULING, blender=bl)
        self.assertIn('the env link step refused', str(cm.exception))
        self.assertFalse(r.has('run', job='converter'))
        self.teardown(r)
        self.fresh_box()
        r = self.staged_role('server')
        with self.assertRaises(BR.BoxError) as cm:
            r.link_env(RULING)
        self.assertIn('the env link needs the m1 stage', str(cm.exception))
        self.teardown(r)
        self.fresh_box()
        r = self.staged_role('train')
        with self.assertRaises(BR.BoxError) as cm:
            r.link_env(RULING)
        self.assertIn('for Blender boxes', str(cm.exception))
        self.teardown(r)
        compile(BR.ENV_LINK_SRC, 'env_link', 'exec')

    def test_skinlib_reads_the_redness_table_through_the_link(self):
        """The coordinator's ruling (17 Nov evening): in a fresh process with CHARGEN_REDNESS_TABLE unset and
        skinlib's default path moved onto a fake root, redness_table() loads the side table through the link that
        ENV_LINK_SRC made, and its pinned sha256 check passes; a wrong file behind the link fails closed. The real
        table is MetaHuman-derived: its copy lives on D: only, in a temp folder this test makes under CHARGEN_TEST_TMP
        (skipped when that is unset) and removes after; the folder's realpath is under /data/ and its st_dev is D:'s
        (patch 6, review SHOULD 3)."""
        root = os.environ.get('CHARGEN_TEST_TMP')
        if not os.path.isfile(REAL_REDNESS):
            self.skipTest(file_reason(REAL_REDNESS, 'the skin redness side table (made from MetaHuman textures)'))
        if not root or not os.path.ismount('/data'):
            self.skipTest('needs $CHARGEN_TEST_TMP set to a folder on the /data drive (the copy of the redness table '
                          'this test makes must stay on that drive)')
        real = os.path.realpath(root)
        self.assertTrue(real.startswith('/data/') and os.path.isdir(real), real)
        self.assertEqual(os.stat(real).st_dev, os.stat('/data').st_dev)       # on D: itself, not a folder under it
        base = tempfile.mkdtemp(prefix='l1a_redlink_', dir=real)
        self.addCleanup(shutil.rmtree, base, True)
        self.assertEqual(os.stat(base).st_dev, os.stat('/data').st_dev)
        probe = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
from prim import skinlib
assert 'CHARGEN_REDNESS_TABLE' not in os.environ
default = '/data/chargen_data/metahuman/p6_regions/redness_regions_v1.json'
assert skinlib.SIDE_TABLE == default, skinlib.SIDE_TABLE
path = sys.argv[2] + default[len('/data'):]
try:
    uv, sha = skinlib.redness_table(side_table=path)
    print(json.dumps({'ok': True, 'regions': sorted(uv), 'real': os.path.realpath(path)}))
except skinlib.SkinLibError as e:
    print(json.dumps({'ok': False, 'error': type(e).__name__, 'why': str(e)}))
"""
        env = {k: v for k, v in os.environ.items() if k != 'CHARGEN_REDNESS_TABLE'}
        for tag, good in (('good', True), ('wrong', False)):
            with self.subTest(tag):
                w = os.path.join(base, tag, 'W')
                tgt = os.path.join(w, BR.REDNESS_REL)
                os.makedirs(os.path.dirname(tgt))
                os.makedirs(os.path.join(w, 'data', 'env'))
                if good:
                    shutil.copyfile(REAL_REDNESS, tgt)
                else:
                    with open(REAL_REDNESS, 'rb') as f:
                        write(tgt, f.read() + b' ')                              # one byte more: not the pinned table
                mnt = os.path.join(base, tag, 'root', 'mnt', 'd')
                os.makedirs(os.path.dirname(mnt))
                p = subprocess.run([sys.executable, '-I', '-B', '-c', BR.ENV_LINK_SRC, mnt,
                                    os.path.join(mnt, BR.HDRI_LINK_REL), os.path.join(w, 'data', 'env'), 'dir',
                                    os.path.join(mnt, BR.REDNESS_LINK_REL), tgt, 'file'],
                                   capture_output=True, text=True, timeout=60)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                q = subprocess.run([sys.executable, '-I', '-B', '-c', probe, os.path.join(ROOT, 'scene_server'),
                                    os.path.join(base, tag, 'root', 'mnt', 'd')], env=env,
                                   capture_output=True, text=True, timeout=120)
                self.assertEqual(q.returncode, 0, q.stderr[-2000:])
                rec = json.loads(q.stdout.strip().splitlines()[-1])
                if good:
                    self.assertTrue(rec['ok'], rec)
                    self.assertEqual(rec['real'], tgt)
                    self.assertTrue({'nose', 'ears'} <= set(rec['regions']), rec)
                else:
                    self.assertEqual((rec['ok'], rec['error']), (False, 'SkinLibError'), rec)
                    self.assertIn('is not the pinned', rec['why'])

    def test_the_m1_bundle_s_root_the_round_keys_and_the_blender_beside_its_python(self):
        MB = _load('l1a_m1_box_v2_for_test', os.path.join(ROOT, 'scene_server', 'tests', 'm1_box_v2.py'))
        C = converter_fixture()
        self.assertEqual((BR.M1_W, BR.M1_TEMPLATE_REL), (MB.W, MB.TEMPLATE))
        self.assertEqual(BR.CONVERTER_ENTRY, 'code/' + MB.SIDE_REL + ':converter_job')
        self.assertTrue(callable(C.SIDE.converter_job))
        self.assertEqual(BR.M1_W, '/root/m1v2')
        r = self.opened('server')
        self.assertEqual(r.bundle_root(BR.M1_BUNDLE), self.cfg.m1_w)
        self.assertEqual(self.cfg.m1_w, BR.M1_W)                              # the default
        self.assertEqual(r.bundle_root('entries'), f'{self.cfg.box_w}/b/entries')
        for k in BR.ROUND_KEYS:
            self.assertTrue(any(k in p for p in BR.env_problems('server', {k: '/x'})), k)
        good = '/opt/bl/blender-5.2.3-linux-x64/5.2/python/bin/python3.13'
        for exe, want in ((good, '/opt/bl/blender-5.2.3-linux-x64/blender'),
                          ('/opt/venv/bin/python', None), ('/opt/bl/5.2/python/lib/python3.13', None),
                          ('opt/bl/x/5.2/python/bin/python3.13', None), ('', None)):
            with self.subTest(exe):
                r.events.append({'ev': 'probe', 'mode': 'blender_regime', 'rec': {'executable': exe}})
                self.assertEqual(r.blender_of(), want)
        for plan, text in (({'converter': {'blender': '/x'}}, 'converter needs stage_m1'),
                           ({'stage_m1': True, 'converter': {'blender': 'x'}}, 'converter.blender is an absolute'),
                           ({'stage_m1': True, 'converter': {'max_wait_s': 0}}, 'converter.max_wait_s'),
                           ({'stage_m1': True, 'converter': {'nope': 1}}, "converter: unknown key 'nope'")):
            with self.subTest(text):
                self.assertTrue(any(text in p for p in BR.plan_problems(plan)), BR.plan_problems(plan))
        self.assertEqual(BR.plan_problems({'stage_m1': True, 'converter': {'blender': '/x/blender', 'max_wait_s': 60}}),
                         [])


class TestPatch4Review(Case):
    """Patch 4's v2 review items: the ssh blip SHOULD, NIT 1 (a group signal; a SIGTERM in a session body, both in a
    forked child in its own process group, so a mutant fails by assertion and never kills the test process), NIT 2
    (session guards), NIT 3 (loader keys), NIT 4 (the in-flight create hint)."""
    PID = "' pid "                                     # the pid probe's command (mode 'pid' after the quoted source)

    def pauses(self):
        got = []
        self.cfg.sleep = got.append
        return got

    def unknowns(self, r, job):
        return [(e['n'], e['limit']) for e in r.events if e['ev'] == 'poll_unknown' and e.get('job') == job]

    @needs_licence_list
    def test_four_poll_blips_then_an_answer_go_on(self):
        r = self.staged()
        with self.quiet():
            r.run('b', 'entries', 'code/runner/tests/box_job_entries.py:done', [], RULING)
        self.assertEqual(self.wait_job(r, 'b')['state'], 'done')
        got = self.pauses()
        self.B.faults({'ssh_rc': 255, 'ssh_rc_match': self.PID, 'ssh_rc_times': 4})       # four blips in a row
        try:
            p = r.poll('b')
        except BR.BoxFault as e:
            self.fail(f'four blips ended the poll: {e}')
        finally:
            self.B.faults({})
        self.assertEqual(p['state'], 'done')
        self.assertEqual(self.unknowns(r, 'b'), [(1, 5), (2, 5), (3, 5), (4, 5)])
        self.assertEqual([e['after_unknown'] for e in r.events if e['ev'] == 'poll_answered'], [4])
        self.assertEqual(len(got), 4)                                   # a pause between the tries
        self.assertTrue(all(x == BR.UNKNOWN_PAUSE_S >= 10 for x in got), got)
        self.B.faults({'ssh_rc': 255, 'ssh_rc_match': '@@F end', 'ssh_rc_times': 1})   # the status read blips too
        try:
            self.assertEqual(r.poll('b')['state'], 'done')
        except BR.BoxFault as e:
            self.fail(f'a status-read blip ended the poll: {e}')
        finally:
            self.B.faults({})
        self.assertEqual(self.unknowns(r, 'b')[-1], (1, 5))
        self.assertTrue(r.live())
        self.teardown(r)

    @needs_licence_list
    def test_five_poll_blips_in_a_row_tear_the_session_down(self):
        r = self.opened(run='r3a-l1a-blip5', session=False)
        plan = {'rent': {'gpu': 'RTX 5090'}, 'stage': [self.tools()['tar'][:-4] + '.json',
                                                      self.entries()['tar'][:-4] + '.json'],
                'run': [{'job': 'j', 'bundle': 'entries', 'entry': 'code/runner/tests/box_job_entries.py:slow',
                         'args': ['600']}], 'poll_s': 0.2}
        n = {'sleeps': 0, 'pauses': 0}
        B = self.B

        def sleep(sec):
            if sec == BR.UNKNOWN_PAUSE_S:
                n['pauses'] += 1
                return
            n['sleeps'] += 1
            if n['sleeps'] == 2:                        # the job runs; from now on the pid probe has no answer
                B.faults({'ssh_rc': 255, 'ssh_rc_match': self.PID})
            time.sleep(0.2)
        self.cfg.sleep = sleep
        with self.quiet(), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(BR.BoxError) as cm:
            BR.run_session(r, plan, RULING)
        self.B.faults({})
        self.kill_job('j')
        self.assertIsInstance(cm.exception, BR.BoxFault)               # K8: never a plain BoxError
        self.assertIn('5 polls in a row had no answer', str(cm.exception))
        r = BR.BoxRound.load(self.cfg, r.round_id)
        self.assertEqual(self.unknowns(r, 'j'), [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)])
        self.assertEqual(n['pauses'], 4)
        self.assertTrue(r.state()['deleted'])           # torn down, the host excluded as the box's fault
        with open(BR.exclude_path(self.cfg)) as f:
            self.assertIn('BOX_FAULT', f.read())
        self.assertIsNone(self.stops.read('r3a-l1a-blip5'))   # the box's fault: the round ends, not the run

    def forked(self, body, sig, after_s):
        """body() in a forked child that leads its own process group (the test process is never signalled); SIG goes
        to that whole group AFTER_S seconds later. Returns the child's exit code: 7 = KeyboardInterrupt raised, 0 =
        returned, 9 = another exception, -N = killed by signal N."""
        pid = os.fork()
        if pid == 0:                                    # the child: never returns into unittest
            code = 9
            try:
                os.setpgid(0, 0)
                signal.signal(signal.SIGINT, signal.default_int_handler)
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    body()
                code = 0
            except KeyboardInterrupt:
                code = 7
            except BaseException:                       # noqa: BLE001
                code = 9
            os._exit(code)
        for _ in range(100):                            # the child leads its group before it is signalled
            try:
                if os.getpgid(pid) == pid:
                    break
            except ProcessLookupError:
                break
            time.sleep(0.02)
        time.sleep(after_s)
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            pass
        _, status = os.waitpid(pid, 0)
        return os.waitstatus_to_exitcode(status)

    def test_a_group_signal_never_cuts_the_delete(self):
        """NIT 1 (mutant N4): a Ctrl-C or `kill -TERM -<pgid>` reaches every process of the group: the vastbox delete
        child runs in its own session, so it ends and is confirmed; the caller then raises KeyboardInterrupt."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(sig=sig):
                r = self.rented('judge')
                self.B.faults({'delete_sleep': 3})

                def body():
                    with r.session(RULING):
                        r.teardown('done', RULING)
                code = self.forked(body, sig, 1.0)
                self.B.faults({})
                r2 = BR.BoxRound.load(self.cfg, r.round_id)
                self.assertTrue(r2.state().get('deleted'), 'the group signal cut the delete')
                self.assertFalse(r2.state().get('delete_unconfirmed'))
                self.assertIn('deleted', self.events(r2))
                self.assertEqual(code, 7)

    def test_a_sigterm_in_a_session_body_tears_down(self):
        """NIT 1 (mutant N5): a SIGTERM while the session's body runs (no child wait) becomes KeyboardInterrupt, and
        the session tears the box down before it ends."""
        r = self.rented('judge')

        def body():
            with r.session(RULING):
                time.sleep(30)
        code = self.forked(body, signal.SIGTERM, 1.0)
        r2 = BR.BoxRound.load(self.cfg, r.round_id)
        self.assertEqual(code, 7, 'the SIGTERM killed the process instead of ending the session')
        self.assertTrue(r2.state().get('deleted'))
        self.assertIn('closed', self.events(r2))

    @needs_licence_list
    def test_the_steps_run_only_inside_a_session(self):
        """NIT 2: rent, stage, stage_m1, run and fetch refuse outside the round's session(), before any box call."""
        r = self.opened(session=False)
        n0 = len(self.B.calls())
        for step, call in (('rent', lambda: r.rent(RULING, gpu='RTX 5090')),
                           ('stage', lambda: r.stage(self.tools(), RULING)),
                           ('stage_m1', lambda: r.stage_m1(RULING)),
                           ('run', lambda: r.run('x', 'entries', 'code/runner/tests/box_job_entries.py:done', [],
                                                 RULING)),
                           ('fetch', lambda: r.fetch('out/x.json', 'x.json', RULING))):
            with self.subTest(step), self.assertRaises(BR.BoxError) as cm:
                call()
            self.assertIn(f'{step} runs only inside the round\'s session()', str(cm.exception))
        self.assertEqual(len(self.B.calls()), n0)
        self.assertFalse(r.has('renting'))
        self.hold(r)
        with self.quiet():
            r.rent(RULING, gpu='RTX 5090')              # inside its session: as before
        self.assertTrue(r.live())
        self.teardown(r)

    def test_run_env_never_sets_a_loader_key(self):
        """NIT 3: LD_PRELOAD, LD_LIBRARY_PATH (and any LD_*) are refused in run(env) for every role."""
        for role in BR.ROLES:
            for k in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'LD_AUDIT'):
                with self.subTest(role=role, key=k):
                    probs = BR.env_problems(role, {k: '/usr/lib/wsl/lib'})
                    self.assertEqual(len(probs), 1)
                    self.assertIn('dynamic loader key', probs[0])
            self.assertEqual(BR.env_problems(role, {'CHARGEN_X': '1', 'XLD_PATH': '1'}), [])

    def test_run_env_never_sets_a_box_job_key(self):
        """box_job sets CHARGEN_BOX_STATUS and (patch 4) CHARGEN_BOX_BUNDLE itself: run(env) never does."""
        for role in BR.ROLES:
            for k in ('CHARGEN_BOX_BUNDLE', 'CHARGEN_BOX_STATUS'):
                with self.subTest(role=role, key=k):
                    probs = BR.env_problems(role, {k: '/x'})
                    self.assertEqual(len(probs), 1)
                    self.assertIn('set by box_job.py', probs[0])

    def test_an_uncertain_create_says_another_process_may_be_creating(self):
        """NIT 4: the open-marker refusal also names a create still running in another process."""
        d = os.path.join(self.home, 'other-round')
        os.makedirs(d)
        write(os.path.join(d, 'vastbox_state.json'), json.dumps({'uncertain_create': True}))
        probs = BR.global_problems(self.cfg)
        self.assertEqual(len(probs), 1)
        self.assertIn('CHECK THE VAST CONSOLE', probs[0])
        self.assertIn('or a create is running in another process right now: wait a minute', probs[0])


# The stand-ins of patch 4 v2's tests: a box_job that ignores --net, --root and --status-return (716156e's main read
# only the flags it knew; MODE 'claims' writes them into started.json but never locks; MODE 'bare' writes no
# started.json), and a box_netlock whose lock() is refused (a host whose container refuses seccomp or no_new_privs).
STALE_BOX_JOB = r"""import importlib.util, json, os, sys


def main(argv):
    head = argv[:argv.index('--')] if '--' in argv else argv
    rest = argv[argv.index('--') + 1:] if '--' in argv else []
    status, entry = head[head.index('--status') + 1], head[head.index('--entry') + 1]
    os.makedirs(status, exist_ok=True)
    rec = {'pid': os.getpid(), 'entry': entry, 'args': rest}
    if MODE == 'claims':
        rec.update(net=head[head.index('--net') + 1], root=head[head.index('--root') + 1],
                   status_return='--status-return' in head)
    if MODE != 'bare':
        with open(os.path.join(status, 'started.json'), 'w') as f:
            json.dump(rec, f)
    with open(os.path.join(status, 'heartbeat'), 'w') as f:      # patch 6 (NIT 1): a heartbeat, before the entry
        f.write('1\n')
    path, _, func = entry.rpartition(':')
    s = importlib.util.spec_from_file_location('e', path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    v = getattr(m, func)(rest)
    with open(os.path.join(status, 'result.json'), 'w') as f:
        json.dump({'state': 'done', 'value': v}, f)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
"""
NETLOCK_REFUSED = """class NetLockError(Exception):
    def __init__(self, message, record=None):
        super().__init__(message)
        self.record, self.phase = record, 'check'


def lock(python=None, timeout=60):
    raise NetLockError('the seccomp filter was refused (rc -1, errno 22)',
                       {'net': 'unix', 'ok': False, 'problems': ['the seccomp filter was refused (rc -1, errno 22)']})
"""
NETLOCK_STANDIN_REFUSES = """import sys
print('@@NETLOCK@@ refused {"problems": ["the seccomp filter was refused (rc -1, errno 22)"]}', file=sys.stderr)
sys.exit(11)
"""
MAIN_716 = '716156ec5c96e16b18666b77540f5a6e0c4b377a'          # the main patch 4 was first built on


def wait_file(path, limit=60):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > limit:
            raise AssertionError(f'{path} did not appear in {limit} s')
        time.sleep(0.1)


class TestPatch4V2(NetRoundCase):
    """Patch 4 v2 (review of 17 Nov 18:48): M1 (a) a stale l1a_tools bundle is refused at stage, (b) a job whose
    started.json or netlock.json do not match its launch raises at its first poll, (c) box_job refuses unknown
    options; S1 the lock's self-test in check and a lock refused at a job's start as the host's fault; S2 net 'open'
    only for NET_OPEN_ALLOW in every role; NIT 1-8; the reviewer's K1, K5, K7 and K8 mutants killed by assertion;
    no fake watchdog outlives its test."""
    PID = "' pid "

    def pauses(self):
        got = []
        self.cfg.sleep = got.append
        return got

    def unknowns(self, r, job):
        return [(e['n'], e['limit']) for e in r.events if e['ev'] == 'poll_unknown' and e.get('job') == job]

    def server(self):
        return self.staged_role('server')

    def tools_from(self, name, texts, role='server'):
        """An l1a_tools bundle for ROLE built from a fake repository whose runner/ holds TEXTS ({file: text}), pinned by
        its own bytes (so both guards pass on the laptop): only stage's HEAD check can refuse it."""
        repo = os.path.join(self.tmp, f'repo_{name}')
        items = []
        for n, t in texts.items():
            items.append((write(os.path.join(repo, 'runner', n), t), f'code/runner/{n}'))
        return BR.build_bundle(role, 'l1a_tools', items, os.path.join(self.tmp, f'bundles_{role}_{name}'), repo=repo,
                               git_sha=lambda rel: BR.sha256_file(os.path.join(repo, rel))
                               if os.path.isfile(os.path.join(repo, rel)) else None)

    def old_box_job(self):
        """716156e's runner/box_job.py when this checkout's git has it (None otherwise)."""
        p = subprocess.run(['git', '-C', ROOT, 'show', f'{MAIN_716}:runner/box_job.py'], capture_output=True,
                           text=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'), stdin=subprocess.DEVNULL)
        return p.stdout if p.returncode == 0 and 'def main' in p.stdout else None

    # ------------------------------------------------------------------------------------------------ M1
    @needs_licence_list
    def test_a_stale_tools_bundle_is_refused_on_a_server_box(self):
        """M1 (a): stage refuses an l1a_tools bundle unless its files are exactly code/runner/<TOOLS> and each one's
        sha256 is HEAD's (cfg.git_sha: the working tree's bytes here), before anything is sent."""
        now = {n: text(os.path.join(ROOT, 'runner', n)) for n in BR.TOOLS}
        cases = [('stale_box_job', dict(now, **{'box_job.py': now['box_job.py'] + '\n# a stale copy\n'}),
                  'code/runner/box_job.py: sha256'),
                 ('no_netlock', {n: t for n, t in now.items() if n != 'box_netlock.py'},
                  'code/runner/box_netlock.py: missing'),
                 ('extra', dict(now, **{'other.py': 'x = 1\n'}), 'code/runner/other.py: not one of the box tools')]
        old = self.old_box_job()
        if old is not None:                              # the reviewer's case: a bundle built before patch 4 v2
            cases.append(('box_job_716', dict(now, **{'box_job.py': old}), 'code/runner/box_job.py: sha256'))
        r = self.checked('server', regime_python=sys.executable, blender_python=sys.executable)
        n0 = len(self.B.calls())
        for name, texts, why in cases:
            with self.subTest(name), self.assertRaises(BR.BoxError) as cm:
                r.stage(self.tools_from(name, texts), RULING)
            self.assertIn('is not this laptop\'s box tools at HEAD', str(cm.exception))
            self.assertIn(why, str(cm.exception))
        self.assertEqual(len(self.B.calls()), n0)                          # refused before any box call
        self.assertFalse(r.has('staged', name='l1a_tools'))
        with self.quiet():
            r.stage(self.tools('server'), RULING)                           # HEAD's tools: staged
        self.assertTrue(r.has('staged', name='l1a_tools'))
        self.teardown(r)
        self.fresh_box()                                                    # patch 6 (NIT 3): every role, judge too
        r = self.checked('judge')
        n0 = len(self.B.calls())
        with self.assertRaises(BR.BoxError) as cm:
            r.stage(self.tools_from('judge_stale', cases[0][1], role='judge'), RULING)
        self.assertIn('is not this laptop\'s box tools at HEAD', str(cm.exception))
        self.assertIn(cases[0][2], str(cm.exception))
        self.assertEqual(len(self.B.calls()), n0)
        self.assertFalse(r.has('staged', name='l1a_tools'))
        self.teardown(r)

    def first_poll_raises(self, mode, running=False):
        """The first poll of a job run by the stand-in box_job MODE raises: after its entry ended (done), or, with
        running, while a slow entry runs (its heartbeat written, no result yet: patch 6, NIT 1)."""
        r = self.server()
        bj = os.path.join(self.B.w, 'b', 'l1a_tools', 'code', 'runner', 'box_job.py')
        write(bj, f'MODE = {mode!r}\n' + STALE_BOX_JOB)                      # the box's copy, after the stage
        entry, args = ('slow', ['600']) if running else ('done', [])
        with self.quiet():
            r.run('s', 'entries', f'code/runner/tests/box_job_entries.py:{entry}', args, RULING)
        wait_file(os.path.join(self.B.w, 'jobs', 's', 'heartbeat' if running else 'result.json'))
        with self.assertRaises(BR.BoxError) as cm:
            r.poll('s')
        self.assertNotIsInstance(cm.exception, BR.BoxFault)               # the tools' fault, not the host's
        self.assertIn('box_job did not run it as launched', str(cm.exception))
        self.assertFalse(r.has('job_end', job='s'))                       # never read as 'done'
        self.assertEqual([e['state'] for e in r.events if e['ev'] == 'launch_mismatch'],
                         ['running' if running else 'done'])
        self.teardown(r)
        return str(cm.exception)

    @needs_licence_list
    def test_a_box_job_that_ignores_net_makes_the_first_poll_raise(self):
        """M1 (b): a box_job that ignores --net, --root and --status-return (716156e's) writes a started.json without
        them: the first poll raises BoxError (the session tears the box down); its 'done' is never taken."""
        why = self.first_poll_raises('none')
        for k in ('net', 'root', 'status_return'):
            self.assertIn(f'started.json has {k} None', why)

    @needs_licence_list
    def test_a_unix_job_without_a_passed_lock_record_makes_the_poll_raise(self):
        """M1 (b): a box_job that records the launch's flags but never locks (no netlock.json) is caught too."""
        why = self.first_poll_raises('claims')
        self.assertIn("ran with net 'unix' but has no netlock.json with ok true", why)

    @needs_licence_list
    def test_a_job_that_ended_without_started_json_makes_the_poll_raise(self):
        """M1 (b): a job with a result but no started.json (a box_job older than its started record) is caught."""
        why = self.first_poll_raises('bare')
        self.assertIn('started.json is missing or not JSON', why)

    @needs_licence_list
    def test_a_running_job_with_a_heartbeat_and_no_started_json_makes_the_poll_raise(self):
        """patch 6 (NIT 1): M1 (b) judges a job while it runs: a heartbeat without started.json raises at the poll."""
        self.assertIn('started.json is missing or not JSON', self.first_poll_raises('bare', running=True))

    @needs_licence_list
    def test_a_running_unix_job_with_a_heartbeat_and_no_lock_record_makes_the_poll_raise(self):
        """patch 6 (NIT 1): a 'unix' job whose entry runs (a heartbeat) without a netlock.json with ok true raises at
        the poll, before it ends."""
        self.assertIn("ran with net 'unix' but has no netlock.json with ok true",
                      self.first_poll_raises('claims', running=True))

    def test_box_job_refuses_unknown_options(self):
        """M1 (c): an unknown, repeated or valueless option exits 2 before anything is written."""
        def argv(status, extra):
            return [sys.executable, '-I', '-B', BOXJOB, '--status', status, '--net', 'open', '--root', ROOT,
                    '--entry', f'{ENTRIES}:done'] + extra
        for extra in (['--bogus'], ['--net', 'unix'], ['--status-return', '--status-return'], ['--root'],
                      ['-x', '1'], ['--statusreturn'], ['--net-lock', 'unix']):
            with self.subTest(extra=extra):
                status = os.path.join(tempfile.mkdtemp(dir=BASE), 'st')
                p = subprocess.run(argv(status, extra), capture_output=True, text=True, timeout=60)
                self.assertEqual(p.returncode, 2, p.stderr[-300:])
                self.assertIn('box_job: ', p.stderr)
                self.assertFalse(os.path.exists(status))
        status = os.path.join(tempfile.mkdtemp(dir=BASE), 'st')                 # --root takes no option as its value
        p = subprocess.run([sys.executable, '-I', '-B', BOXJOB, '--status', status, '--net', 'open', '--entry',
                            f'{ENTRIES}:done', '--root', '--status-return'], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2, p.stderr[-300:])
        self.assertIn('--root needs a value', p.stderr)
        self.assertFalse(os.path.exists(status))
        d = tempfile.mkdtemp(dir=BASE)
        status, out = os.path.join(d, 'st'), os.path.join(d, 'o.json')
        p = subprocess.run(argv(status, ['--', out]), capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr[-300:])
        self.assertEqual(read(os.path.join(status, 'started.json'))['args'], [out])

    # ------------------------------------------------------------------------------------------------ S1
    @on_the_original_laptop
    def test_check_runs_the_lock_s_self_test_on_server_boxes_only(self):
        r = self.checked('server', regime_python=sys.executable, blender_python=sys.executable)
        nl = [e for e in r.events if e['ev'] == 'probe' and e['mode'] == 'netlock']
        self.assertEqual(len(nl), 1)
        self.assertEqual(nl[0]['rec']['rc'], 0)
        self.assertTrue(nl[0]['rec']['report'].startswith('@@NETLOCK@@ locked '))
        self.assertIn('"ok": true', nl[0]['rec']['report'])
        self.teardown(r)
        for role in ('eval', 'train'):
            with self.subTest(role):
                self.fresh_box()
                kw = {'regime_python': sys.executable, 'blender_python': sys.executable} if role == 'eval' else {}
                r = self.checked(role, **kw)
                self.assertFalse([e for e in r.events if e['ev'] == 'probe' and e['mode'] == 'netlock'])
                self.teardown(r)

    def test_check_refuses_a_host_that_cannot_hold_the_lock(self):
        """S1: a host whose container refuses the lock is refused at check (NETLOCK_REFUSED: torn down, excluded),
        before the gemm probe and before any data; no answer at all is the box's fault (BOX_FAULT)."""
        self.cfg = self.config(netlock=write(os.path.join(self.tmp, 'nl_refuses.py'), NETLOCK_STANDIN_REFUSES))
        r = self.rented('server')
        with self.quiet(), self.assertRaises(BR.HostRefused) as cm:
            r.check(RULING, regime_python=sys.executable, blender_python=sys.executable)
        self.assertIn('NETLOCK_REFUSED', str(cm.exception))
        self.assertTrue(r.state()['deleted'])
        self.assertFalse(r.has('checked'))
        self.assertNotIn('gemm', [e['mode'] for e in r.events if e['ev'] == 'probe'])
        with open(BR.exclude_path(self.cfg)) as f:
            self.assertIn('NETLOCK_REFUSED', f.read())
        self.fresh_box()
        r = self.rented('server')
        self.B.faults({'ssh_rc': 255, 'ssh_rc_match': 'SELF_TEST_TIMEOUT_S'})      # box_netlock's own text
        with self.quiet(), self.assertRaises(BR.HostRefused) as cm:
            r.check(RULING, regime_python=sys.executable, blender_python=sys.executable)
        self.B.faults({})
        self.assertIn('BOX_FAULT', str(cm.exception))
        self.assertIn('the netlock self-test gave no answer', str(cm.exception))

    @needs_licence_list
    def test_a_lock_refused_at_a_job_start_is_the_host_s_fault_without_a_stop_record(self):
        """S1: box_job's lock refused at the job's start (phase 'check', netlock.json ok false: the entry never ran)
        raises BoxFault at the poll (teardown, BOX_FAULT) and writes no run stop record."""
        r = self.server()
        write(os.path.join(self.B.w, 'b', 'l1a_tools', 'code', 'runner', 'box_netlock.py'), NETLOCK_REFUSED)
        with self.quiet():
            r.run('j', 'entries', 'code/runner/tests/box_job_entries.py:done', [], RULING)
        wait_file(os.path.join(self.B.w, 'jobs', 'j', 'stop.json'))
        lock = read(os.path.join(self.B.w, 'jobs', 'j', 'netlock.json'))
        self.assertIs(lock['ok'], False)
        with self.assertRaises(BR.BoxError) as cm:
            r.poll('j')
        self.assertIsInstance(cm.exception, BR.BoxFault)                   # K8 pattern (patch 6, NIT 2)
        self.assertIn('NETLOCK_REFUSED', str(cm.exception))
        self.assertIsNone(self.stops.read(RUN))
        end = [e for e in r.events if e['ev'] == 'job_end' and e['job'] == 'j']
        self.assertEqual([(e['state'], e['stop'], e.get('netlock_refused')) for e in end], [('crash', None, True)])
        self.teardown(r)

    @needs_licence_list
    def test_a_netlock_error_after_the_entry_started_writes_the_stop_record(self):
        """S1's other side: an entry that raises NetLockError itself (phase 'check' too) ran under a lock that
        passed (netlock.json ok true, its outside sockets recorded): the run's crash, with its stop record."""
        r = self.server()
        with self.quiet():
            r.run('e', 'entries', 'code/runner/tests/box_job_entries.py:netlock_error', [], RULING)
        try:
            p = self.wait_job(r, 'e', 120)
        except BR.BoxError as e:
            self.fail(f'an entry\'s own NetLockError was taken for a refused lock: {e}')
        self.assertEqual((p['state'], p['stop']['exception'], p['stop']['phase']), ('crash', 'NetLockError', 'check'))
        lock = read(os.path.join(self.B.w, 'jobs', 'e', 'netlock.json'))
        self.assertIs(lock['ok'], True)
        self.assertIsInstance(lock.get('outside_sockets'), dict)           # NIT 8: recorded, never refused
        self.assertEqual(self.stops.read(RUN)['kind'], 'crash')
        self.teardown(r)

    # ------------------------------------------------------------------------------------------------ S2, NIT 4, 5
    def test_net_open_is_only_for_the_allowlist_in_every_role(self):
        train = 'code/r1_codeact/train.py:main'
        for role in BR.ROLES:
            with self.subTest(role):
                r = BR.BoxRound.open(self.cfg, f'r3a-l1a-s2-{role}', role, RULING)
                with self.assertRaises(BR.BoxError) as cm:
                    r.job_net('t', train, 'open')
                self.assertIn("net='open' is only for", str(cm.exception))
                self.assertEqual(r.job_net('t', train, None), (BR.ROLE_SPEC[role]['net'], False))
                self.assertEqual(r.job_net('f', HDRI_ENTRY, 'open'), ('open', True))
                self.assertEqual(r.job_net('f', HDRI_ENTRY, None), (BR.ROLE_SPEC[role]['net'], True))   # patch 6, NIT 5
        bad = {'rent': {'gpu': 'RTX 5090'}, 'run': [{'job': 't', 'bundle': 'b', 'entry': train, 'net': 'open'}]}
        self.assertIn("run[0]: net='open' is only for", ' '.join(BR.plan_problems(bad)))

    @needs_licence_list
    def test_a_session_takes_its_helpers_from_the_allowlist(self):
        """S2: an entry in NET_OPEN_ALLOW is a helper (open, no run stop record, first and to its end) whether the
        plan says net 'open' or not."""
        r = self.opened('server')
        desc = lambda d: d['tar'][:-4] + '.json'                              # noqa: E731
        plan = {'rent': {'gpu': 'RTX 5090'}, 'check': {'regime_python': sys.executable, 'blender_python': sys.executable},
                'stage': [desc(self.tools('server')), desc(self.entries('server')), desc(self.hdri_bundle())],
                'run': [{'job': 'n', 'bundle': 'entries', 'entry': 'code/runner/tests/box_job_entries.py:done'},
                        {'job': 'f', 'bundle': 'hdri', 'entry': HDRI_ENTRY, 'args': ['0', '--out', self.hd()]}],
                'poll_s': 0.2}
        try:
            with self.quiet():
                res = BR.run_session(r, plan, RULING)
        except BR.BoxError as e:
            self.fail(f'the HDRI fetch did not run as the session\'s helper: {e}')
        self.assertEqual(res['jobs'], {'f': 'done', 'n': 'done'})
        r = BR.BoxRound.load(self.cfg, r.round_id)
        self.assertEqual([(e['ev'], e.get('job')) for e in r.events if e['ev'] in ('run', 'job_end')],
                         [('run', 'f'), ('job_end', 'f'), ('run', 'n'), ('job_end', 'n')])
        f, n = self.run_ev(r, 'f'), self.run_ev(r, 'n')
        self.assertEqual((f['net'], f['records_stop'], f['net_open_allow'], f['status_return']), ('open', False, True, True))
        self.assertEqual((n['net'], n['records_stop'], n['net_open_allow']), ('unix', True, False))

    def test_a_bad_plan_rents_nothing(self):
        """NIT 4: run()'s own checks of each planned job run in plan_problems, before any rent."""
        r = self.opened(session=False)
        n0 = len(self.B.calls())
        good = {'job': 'j', 'bundle': 'entries', 'entry': 'code/runner/tests/box_job_entries.py:done'}
        for over, why in (({'entry': 'runner/tests/box_job_entries.py:done'}, "not under the bundle's code/ tree"),
                          ({'entry': 'code/x.py'}, 'is FILE.py:FUNCTION'),
                          ({'args': ['a:data/x']}, 'bundle-relative path'), ({'args': ['x', '..']}, '.. component'),
                          ({'net': 'open'}, "net='open' is only for"), ({'net': 'unix'}, "net='unix' is only for the converter step"),
                          ({'job': 'a b'}, 'not a safe name'), ({'bundle': '../b'}, 'not a safe name'),
                          ({'args': [{'k': 1}]}, 'list of strings and numbers')):
            with self.subTest(over=over), self.assertRaises(BR.BoxError) as cm:
                BR.run_session(r, {'rent': {'gpu': 'RTX 5090'}, 'run': [dict(good, **over)]}, RULING)
            self.assertIn('session plan refused', str(cm.exception))
            self.assertIn(why, str(cm.exception))
        with self.assertRaises(BR.BoxError) as cm:
            BR.run_session(r, {'rent': {'gpu': 'RTX 5090'}, 'run': [good, good]}, RULING)
        self.assertIn("job 'j' is planned twice", str(cm.exception))
        self.assertEqual(len(self.B.calls()), n0)
        self.assertFalse(r.has('renting'))

    @needs_licence_list
    def test_relative_arguments_and_env_values(self):
        """NIT 1: every argument and env value is split on = : , @ and each piece checked; the reviewer's cases."""
        for a in ('a:data/x', '--paths=x.json:data/y.json', 'file:data/x', 'a,data/x', './/data/x', '././data/x',
                  'data', './data', '--out=data', 'K=./data', '@data/args', 'x:..', 'data/x', '../x', 'a/../b'):
            with self.subTest(a=a):
                self.assertIsNotNone(BR.relative_arg_problem(a))
        for a in ('/root/l1a/b/e/data/x.json', 'database/y', '--k=metadata/z', 'x.json', 'https://h:443/data',
                  'mode=fast', '--n=3', '/a/b..c', '...'):
            with self.subTest(ok=a):
                self.assertIsNone(BR.relative_arg_problem(a))
        r = self.staged()
        n0 = len(self.B.calls())
        with self.assertRaises(BR.BoxError) as cm:
            r.run('e1', 'entries', 'code/runner/tests/box_job_entries.py:done', [], RULING,
                  env={'CHARGEN_PATHS': 'x.json:data/y.json'})
        self.assertIn('env value', str(cm.exception))
        self.assertEqual(len(self.B.calls()), n0)
        self.teardown(r)

    # ------------------------------------------------------------------------------------------------ NIT 2, 3
    @needs_licence_list
    def test_probes_wait_120_s(self):
        """NIT 2: the pid probe (and probe()'s default) waits PROBE_TIMEOUT_S = 120 s, as the status read does."""
        r = self.staged()
        with self.quiet():
            r.run('t', 'entries', 'code/runner/tests/box_job_entries.py:done', [], RULING)
        self.wait_job(r, 't')
        to = lambda needle: {c[3] for c in self.B.calls() if c[0] == 'ssh' and needle in c[1]}     # noqa: E731
        self.assertEqual(BR.PROBE_TIMEOUT_S, 120)
        self.assertEqual(to(self.PID), {'120'})
        self.assertEqual(to("' host"), {'120'})
        self.teardown(r)

    def test_resume_runs_only_inside_the_session(self):
        """NIT 3: resume() refuses outside the round's session(), before any box call (as rent())."""
        r = self.opened(session=False)
        r.log('renting', ruling=RULING, args=[], credit_before=None)
        n0 = len(self.B.calls())
        with self.quiet(), self.assertRaises(Exception) as cm:
            r.resume(RULING)
        self.assertIsInstance(cm.exception, BR.BoxError)
        self.assertIn("resume runs only inside the round's session()", str(cm.exception))
        self.assertEqual(len(self.B.calls()), n0)

    # ------------------------------------------------------------------------------------------------ NIT 7: K1 K5 K7
    @needs_licence_list
    def test_a_dead_watchdog_in_a_poll_raises_at_once(self):
        """K1: WatchdogDead in poll is raised at once: never an unknown, never a pause."""
        r = self.staged()
        with self.quiet():
            r.run('w', 'entries', 'code/runner/tests/box_job_entries.py:slow', ['600'], RULING)
        self.addCleanup(self.kill_job, 'w')
        pid = r.state()['watchdog_pid']
        os.kill(pid, signal.SIGKILL)
        t0 = time.time()
        while self.B.alive(pid) and time.time() - t0 < 10:
            time.sleep(0.05)
        got = self.pauses()
        with self.assertRaises(BR.BoxError) as cm:
            r.poll('w')
        self.assertIsInstance(cm.exception, BR.WatchdogDead)
        self.assertEqual((self.unknowns(r, 'w'), got), ([], []))
        self.teardown(r)

    @needs_licence_list
    def test_the_hdri_fetch_reads_its_exit_status_on_an_eval_box(self):
        """K5: on an open role the HDRI fetch still gets --status-return: its exit status 1 is a crash."""
        r = self.staged_role('eval')
        with self.quiet():
            r.stage(self.hdri_bundle('eval'), RULING)
            r.run('f', 'hdri', HDRI_ENTRY, ['1'], RULING, records_stop=False)
        ev = self.run_ev(r, 'f')
        self.assertEqual((ev['net'], ev['status_return'], ev['net_open_allow']), ('open', True, True))
        p = self.wait_job(r, 'f', 120)
        self.assertEqual((p['state'], p['stop']['exception']), ('crash', 'ExitStatus'))
        self.assertIs(read(os.path.join(self.B.w, 'jobs', 'f', 'started.json'))['status_return'], True)
        self.teardown(r)

    def test_the_session_guard_is_per_round(self):
        """K7: one round's session never lets another round's steps run."""
        a = self.opened()
        b = self.opened(run='r3a-l1a-other', session=False)
        self.assertEqual((a.in_session(), b.in_session()), (True, False))
        n0 = len(self.B.calls())
        with self.assertRaises(BR.BoxError) as cm:
            b.rent(RULING, gpu='RTX 5090')
        self.assertIn("rent runs only inside the round's session()", str(cm.exception))
        self.assertEqual(len(self.B.calls()), n0)
        self.assertFalse(b.has('renting'))

    # ------------------------------------------------------------------------------------------------ the fakes
    def test_no_fake_watchdog_outlives_its_test(self):
        """A rented fake box's watchdog and timer are this test's; stop_box (every test's cleanup) leaves none."""
        self.rented()
        self.assertEqual(len(self.B.ours(fakes_only=True)), 2)
        stop_box(self, self.B)
        self.assertEqual(self.B.ours(fakes_only=True), [])

    def test_a_fake_watchdog_ends_when_its_test_process_is_gone(self):
        """A test process killed outright (no cleanup ran) leaves no fake behind: the fake's body ends once the
        process named by FAKE_VB_OWNER ('pid:starttime') is gone."""
        with open(FAKE_VB) as f:
            tree = ast.parse(f.read())
        sleeper = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and any(getattr(t, 'id', None) == 'SLEEPER' for t in n.targets)][0]
        owner = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        self.addCleanup(owner.kill)
        fake = subprocess.Popen([sys.executable, '-c', sleeper],
                                env=dict(os.environ, FAKE_VB_OWNER=f'{owner.pid}:{start_time(owner.pid)}'))
        self.addCleanup(fake.kill)
        time.sleep(1.5)
        self.assertIsNone(fake.poll())                                       # its owner lives: it sleeps on
        owner.kill()
        owner.wait()
        self.assertEqual(fake.wait(timeout=10), 0)


if __name__ == '__main__':
    unittest.main()
