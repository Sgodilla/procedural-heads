"""Box-side probes of the box-round layer (L1a). Standard library only: runner/box_round.py sends this
file's text inline (python -I -B -c <text> MODE ...) right after ssh, so nothing is uploaded before the host checks;
regime and gemm run under the role's pinned interpreter and declared environment (the caller sets both). Each mode
prints its rows and ends with one line '@@BOXPROBE@@ <mode> <json>'.

  host                 kernel, Landlock ABI (landlock_create_ruleset(NULL, 0, VERSION) = syscall 444 on x86_64),
                       Seccomp and NoNewPrivs from /proc/self/status (forked from e7_box.py's HOST_CHECK_PY, G28);
                       record only (patch 4): CapEff, and whether a child may make a user and network
                       namespace: `unshare --user --map-root-user --net true` (the laptop's `unshare -rn`; tool None
                       when there is no unshare) and the bare unshare(CLONE_NEWUSER | CLONE_NEWNET) syscall in a child
                       of this interpreter (its errno, 0 = allowed). box_round never refuses a host on these.
  cgroup [ROOT]        cpu.max (cpus = floor(quota / period); 'max': None), pids.max, memory.max (cgroup v2; v1
                       cpu.cfs_quota_us / cpu.cfs_period_us as a fallback); nproc and affinity are reported, never used
  timer [ROOT]         vastbox's on-box self-delete loop: ROOT/deadline_epoch and ROOT/selfdelete.pid, the pid alive
                       (not a zombie) with 'deadline_epoch' in its command line
  clock                one line per stdin line: the box's time.time(), until EOF or 'q' (box_round.clock_offset)
  regime               the interpreter, numpy and its dispatch, the loaded OpenBLAS corename (ctypes), the BLAS and
                       numpy environment, glibc and the CPU model and AVX-512 flags
  gemm                 the reviewed AW2 gemm probe (aw2e/port/gemm_probe.py, sha256 4ad219f0...): 28 float64 matmul
                       shapes, each in a fresh child of this interpreter under this environment; a child that dies by
                       a signal, exits non-zero or runs past --timeout is a crash
  sums ROOT SUMS [TOP...]   every 'sha256  path' line of SUMS (a file) under ROOT has that sha256; with TOPs, no other
                       regular file lies under ROOT/TOP, and no link or special file
  pid PIDFILE NEEDLE...     the pid in PIDFILE runs (not a zombie) and its command line holds every NEEDLE
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

MARK = '@@BOXPROBE@@'
GEMM_SHAPES = [(m, K, n) for K in (64, 256, 384, 512, 1024, 4096, 20000)
               for (m, n) in ((8, 8), (100, 405), (405, 100), (1000, 1000))]
GEMM_CODE = ("import numpy as np, sys; m,K,n=map(int,sys.argv[1:4]); r=np.random.default_rng(0); "
             "a=r.standard_normal((m,K)); b=r.standard_normal((K,n)); c=a@b; print(float(c.sum()))")
AVX512_FLAGS = ('avx512f', 'avx512cd', 'avx512bw', 'avx512dq', 'avx512vl', 'avx512ifma', 'avx512vbmi', 'avx512_vbmi2',
                'avx512_vnni', 'avx512_bitalg', 'avx512_vpopcntdq', 'avx512_bf16', 'avx512_fp16')
NUMPY_FEATURES = ('AVX512F', 'AVX512CD', 'AVX512_SKX', 'AVX512_CLX', 'AVX512_CNL', 'AVX512_ICL', 'AVX512_SPR',
                  'AVX512_FP16', 'X86_V2', 'X86_V3', 'X86_V4')
UNSHARE_TIMEOUT_S = 30
UNSHARE_CHILD = ("import ctypes; l = ctypes.CDLL(None, use_errno=True); "
                 "r = l.unshare(0x10000000 | 0x40000000); print(0 if r == 0 else ctypes.get_errno())")   # NEWUSER|NEWNET
ENV_KEYS = ('OPENBLAS_CORETYPE', 'NPY_DISABLE_CPU_FEATURES', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
            'MKL_NUM_THREADS', 'NPY_ENABLE_CPU_FEATURES')


def emit(mode, rec):
    print(MARK + ' ' + mode + ' ' + json.dumps(rec, sort_keys=True), flush=True)
    return rec


def _read(path, limit=1 << 16):
    try:
        with open(path) as f:
            return f.read(limit).strip()
    except (OSError, UnicodeDecodeError):
        return None


def host():
    import ctypes
    u = os.uname()
    r, err = -1, 0
    if u.machine == 'x86_64':
        libc = ctypes.CDLL(None, use_errno=True)
        r = libc.syscall(444, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
        err = ctypes.get_errno() if r < 0 else 0
    st = {}
    for line in (_read('/proc/self/status') or '').splitlines():
        k, _, v = line.partition(':')
        st[k] = v.strip()
    lsm = _read('/sys/kernel/security/lsm')
    return {'kernel': u.release, 'machine': u.machine, 'landlock_abi': int(r) if r >= 0 else 0, 'landlock_errno': err,
            'seccomp': st.get('Seccomp'), 'no_new_privs': st.get('NoNewPrivs'),
            'lsm': lsm if lsm is not None else 'unreadable', 'cap_eff': st.get('CapEff'), 'unshare_rn': unshare_rn()}


def unshare_rn(timeout=UNSHARE_TIMEOUT_S):
    """Record only: may a child make a user + network namespace here? Never raises."""
    out = {'tool': shutil.which('unshare'), 'rc': None, 'err': None, 'ok': False, 'syscall_errno': None}
    if out['tool']:
        try:
            p = subprocess.run([out['tool'], '--user', '--map-root-user', '--net', 'true'], capture_output=True,
                               text=True, timeout=timeout, stdin=subprocess.DEVNULL)
            out.update(rc=p.returncode, err=(p.stderr or '').strip()[-200:] or None, ok=p.returncode == 0)
        except (OSError, subprocess.SubprocessError) as e:
            out['err'] = f'{type(e).__name__}: {e}'[:200]
    try:
        p = subprocess.run([sys.executable, '-I', '-S', '-c', UNSHARE_CHILD], capture_output=True, text=True,
                           timeout=timeout, stdin=subprocess.DEVNULL)
        v = (p.stdout or '').strip()
        out['syscall_errno'] = int(v) if p.returncode == 0 and v.lstrip('-').isdigit() else None
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def cgroup(root='/sys/fs/cgroup'):
    out = {'root': root, 'cpu_max': None, 'quota': None, 'period': None, 'cpus': None, 'pids_max': None,
           'memory_max': None, 'version': None, 'nproc': os.cpu_count(), 'affinity': None}
    try:
        out['affinity'] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    cm = _read(os.path.join(root, 'cpu.max'))
    if cm is not None:
        out['version'] = 2
        out['cpu_max'] = cm
        parts = cm.split()
        if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) > 0:
            out['period'] = int(parts[1])
            if parts[0].isdigit():
                out['quota'] = int(parts[0])
                out['cpus'] = int(parts[0]) // int(parts[1])
    else:
        q, p = _read(os.path.join(root, 'cpu', 'cpu.cfs_quota_us')), _read(os.path.join(root, 'cpu', 'cpu.cfs_period_us'))
        if q is not None and p is not None:
            out['version'] = 1
            out['cpu_max'] = f'{q} {p}'
            if p.isdigit() and int(p) > 0:
                out['period'] = int(p)
                if q.lstrip('-').isdigit() and int(q) > 0:
                    out['quota'] = int(q)
                    out['cpus'] = int(q) // int(p)
    pm = _read(os.path.join(root, 'pids.max')) or _read(os.path.join(root, 'pids', 'pids.max'))
    out['pids_max'] = int(pm) if pm and pm.isdigit() else pm
    mm = _read(os.path.join(root, 'memory.max')) or _read(os.path.join(root, 'memory', 'memory.limit_in_bytes'))
    out['memory_max'] = int(mm) if mm and mm.isdigit() else mm
    return out


def proc_state(pid):
    """(alive, command line) of pid: alive is False for a missing process or a zombie."""
    stat = _read(f'/proc/{int(pid)}/stat')
    if stat is None:
        return False, ''
    state = stat.rsplit(')', 1)[-1].split()[:1]
    try:
        with open(f'/proc/{int(pid)}/cmdline', 'rb') as f:
            cmd = f.read().replace(b'\0', b' ').decode('utf-8', 'replace').strip()
    except OSError:
        cmd = ''
    return state != ['Z'], cmd


def timer(root='/root'):
    out = {'root': root, 'deadline_epoch': None, 'pid': None, 'alive': False, 'loop': False}
    d = _read(os.path.join(root, 'deadline_epoch'))
    out['deadline_epoch'] = int(d) if d and d.isdigit() else None
    p = _read(os.path.join(root, 'selfdelete.pid'))
    if p and p.isdigit():
        out['pid'] = int(p)
        out['alive'], cmd = proc_state(int(p))
        out['loop'] = 'deadline_epoch' in cmd
    out['box_epoch'] = time.time()
    return out


def clock():
    n = 0
    for line in sys.stdin:
        if line.strip() == 'q':
            break
        print(repr(time.time()), flush=True)
        n += 1
    return {'pings': n}


def blas_core():
    import ctypes
    out = {'lib': None, 'core': None, 'threads': None}
    libs = set()
    for ln in (_read('/proc/self/maps', 1 << 24) or '').splitlines():
        f = ln.split(None, 5)
        if len(f) == 6 and 'openblas' in os.path.basename(f[5]).lower():
            libs.add(f[5].strip())
    for path in sorted(libs):
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for pre, suf in (('scipy_', '64_'), ('', '64_'), ('', ''), ('scipy_', '')):
            core = getattr(lib, f'{pre}openblas_get_corename{suf}', None)
            if core is None:
                continue
            core.restype = ctypes.c_char_p
            out.update(lib=os.path.basename(path), core=(core() or b'').decode('ascii', 'replace'))
            get = getattr(lib, f'{pre}openblas_get_num_threads{suf}', None)
            if get is not None:
                get.restype = ctypes.c_int
                out['threads'] = int(get())
            return out
    return out


def regime():
    out = {'python': sys.version.split()[0], 'implementation': sys.implementation.name, 'executable': sys.executable,
           'env': {k: os.environ.get(k) for k in ENV_KEYS}}
    try:
        import numpy as np
        out['numpy'] = np.__version__
        try:
            from numpy._core import _multiarray_umath as M
        except ImportError:
            from numpy.core import _multiarray_umath as M
        feats = dict(getattr(M, '__cpu_features__', {}) or {})
        disp = list(getattr(M, '__cpu_dispatch__', []) or [])
        out['baseline'] = list(getattr(M, '__cpu_baseline__', []) or [])
        out['dispatch'] = disp
        out['dispatch_on'] = sorted(k for k in disp if feats.get(k))
        out['features'] = {k: feats.get(k) for k in NUMPY_FEATURES}
        out['blas'] = blas_core()
    except Exception as e:                                       # noqa: BLE001 - reported, the laptop decides
        out['numpy'] = None
        out['numpy_error'] = type(e).__name__
    try:
        out['glibc'] = os.confstr('CS_GNU_LIBC_VERSION')
    except (ValueError, OSError):
        out['glibc'] = None
    model, flags = None, set()
    for line in (_read('/proc/cpuinfo', 1 << 22) or '').splitlines():
        k, _, v = line.partition(':')
        if k.strip() == 'model name' and model is None:
            model = v.strip()
        elif k.strip() == 'flags' and not flags:
            flags = set(v.split())
    out['cpu_model'] = model
    out['cpu_flags'] = sorted(f for f in AVX512_FLAGS if f in flags)
    return out


def run_shape(m, K, n, timeout, python=None, code=GEMM_CODE):
    """One shape in a fresh child: (rc, why). rc 0 is clean; a signal gives -N; a timeout gives None."""
    try:
        p = subprocess.run([python or sys.executable, '-I', '-c', code, str(m), str(K), str(n)],
                           capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None, 'timeout'
    if p.returncode < 0:
        return p.returncode, f'killed by signal {-p.returncode}'
    if p.returncode:
        return p.returncode, (p.stderr or '').strip().splitlines()[-1:] or ['exit']
    return 0, None


def gemm(timeout=600.0, shapes=None, runner=None):
    shapes = GEMM_SHAPES if shapes is None else shapes
    runner = runner or run_shape
    rows, bad = [], []
    for m, K, n in shapes:
        rc, why = runner(m, K, n, timeout)
        print(m, K, n, rc, flush=True)
        rows.append([m, K, n, rc])
        if rc != 0:
            bad.append({'shape': [m, K, n], 'rc': rc, 'why': why if isinstance(why, str) else str(why)[:200]})
    return {'shapes': len(shapes), 'crashes': len(bad), 'bad': bad, 'rows': rows,
            'env': {k: os.environ.get(k) for k in ENV_KEYS}, 'python': sys.executable}


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sums(root, sums_file, tops=()):
    import stat as S
    probs, want = [], {}
    for n, ln in enumerate((_read(sums_file, 1 << 24) or '').splitlines(), 1):
        if not ln:
            continue
        h, sep, p = ln.partition('  ')
        if not sep or len(h) != 64 or any(c not in '0123456789abcdef' for c in h) or p.startswith('/') or \
                any(x in ('', '.', '..') for x in p.split('/')):
            probs.append(f'line {n} is not "sha256  relative/path"')
            continue
        want[p] = h
    if not want:
        probs.append('no file listed')
    for p, h in sorted(want.items()):
        full = os.path.join(root, p)
        try:
            st = os.lstat(full)
        except OSError:
            probs.append(f'{p}: missing')
            continue
        if not S.S_ISREG(st.st_mode):
            probs.append(f'{p}: not a regular file')
        elif sha_file(full) != h:
            probs.append(f'{p}: sha256 differs')
    for t in tops:
        top = os.path.join(root, t)
        for dp, dns, fns in os.walk(top):
            for fn in fns + [d for d in dns if os.path.islink(os.path.join(dp, d))]:
                full = os.path.join(dp, fn)
                rel = os.path.relpath(full, root).replace(os.sep, '/')
                st = os.lstat(full)
                if not S.S_ISREG(st.st_mode):
                    probs.append(f'{rel}: a link or special file')
                elif rel not in want:
                    probs.append(f'{rel}: not listed (an extra file)')
    return {'files': len(want), 'problems': probs[:200], 'n_problems': len(probs)}


def pid(pidfile, needles):
    p = _read(pidfile)
    if not p or not p.isdigit():
        return {'pid': None, 'alive': False, 'match': False}
    alive, cmd = proc_state(int(p))
    return {'pid': int(p), 'alive': alive, 'match': alive and all(x in cmd for x in needles)}


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    mode, rest = argv[0], argv[1:]
    if mode == 'host':
        emit(mode, host())
    elif mode == 'cgroup':
        emit(mode, cgroup(*rest[:1]))
    elif mode == 'timer':
        emit(mode, timer(*rest[:1]))
    elif mode == 'clock':
        emit(mode, clock())
    elif mode == 'regime':
        emit(mode, regime())
    elif mode == 'gemm':
        t = float(rest[rest.index('--timeout') + 1]) if '--timeout' in rest else 600.0
        emit(mode, gemm(t))
    elif mode == 'sums' and len(rest) >= 2:
        emit(mode, sums(rest[0], rest[1], tuple(rest[2:])))
    elif mode == 'pid' and len(rest) >= 2:
        emit(mode, pid(rest[0], rest[1:]))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
