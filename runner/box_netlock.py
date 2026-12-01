"""The network lock of a box job tree (L1a patch 4, rulings (b) and (A) of 17 Nov). Standard library
only; Linux x86_64. runner/box_job.py calls lock() first, before the job loads anything, when box_round starts it with
--net unix (role 'server': its whole job tree). Also a wrapper, for a laptop run under the same lock:

  PY -I -B box_netlock.py -- CMD [ARGS...]      install the lock, run the self-test, then exec CMD
  PY -I -B box_netlock.py --self-test           install the lock, run the self-test, exit 0 (or 11)

What it installs in this process, on every thread (SECCOMP_FILTER_FLAG_TSYNC), inherited by every child and across
every exec (Blender, the episode processes, the measure service, the agent kernel):
  - no_new_privs (prctl PR_SET_NO_NEW_PRIVS);
  - a seccomp filter: socket() and socketpair() whose domain (argument 0, the low 32 bits the kernel reads) is not
    AF_UNIX fail with EPERM; io_uring_setup, io_uring_enter and io_uring_register fail with ENOSYS (io_uring's
    IORING_OP_SOCKET makes a socket without socket(); ENOSYS makes a library fall back to plain syscalls);
    pidfd_getfd, ptrace and process_vm_writev fail with EPERM (patch 4 v2, review NIT 8: no descriptor is taken from,
    and no code is written into, a process outside the tree); a syscall of another architecture or of the x32 ABI
    kills the process (as lockdown.py does); everything else is allowed.
So no TCP, UDP, raw, packet or netlink socket can be made anywhere in the tree, while AF_UNIX sockets (the scene
worker's wire, the measure service, the runner's control socket), socketpairs, pipes and multiprocessing keep working.
The BPF structures and the architecture prologue are forked from design/primitives/proto/lockdown.py (_SockFilter,
_SockFprog, seccomp_program's first six instructions); a box tool never imports from design/ (G28). The agent kernel
keeps lockdown.py's own filter on top of this one (no sockets at all), in every role.

Not covered: an AF_UNIX socket to a process outside the tree that reaches the network for it (docker.sock, a resolver
socket), if one is reachable in the container: lock() records (never refuses) whether docker.sock, nscd's socket and
systemd-resolved's varlink socket exist, in the record box_job writes to netlock.json; an inet socket's descriptor
received over AF_UNIX (SCM_RIGHTS) from such a process. The tree holds no inet socket of its own: the lock comes first.

Self-test (fail closed): a child of the given interpreter (fork + exec, so it inherits the filter the way Blender and
the episode processes do) tries socket(AF_INET, SOCK_STREAM) and socket(AF_INET6, SOCK_STREAM): each must fail with
EPERM or EACCES; and ptrace(PEEKDATA, -1), pidfd_getfd(-1, 0, 0) and process_vm_writev(itself, nothing) must each fail
with EPERM (each is harmless without the filter: ESRCH, EBADF or ENOSYS, and 0 bytes). The child must also make an
AF_UNIX socket and an AF_UNIX socketpair, and show NoNewPrivs 1, Seccomp 2 and (where the kernel reports it) more seccomp filters than this process had before the lock. Any other result is a
failure: box_job stops the job (exit 11, stop.json kind 'crash', phase 'check'); the wrapper exits 11. A UDP and a
netlink socket are tried as well and recorded.
"""
import ctypes
import json
import os
import platform
import stat
import subprocess
import sys

EXIT_REFUSED = 11
MARK = '@@NETLOCK@@'
PR_SET_NO_NEW_PRIVS = 38
NR_SECCOMP = 317                                    # x86_64
SECCOMP_SET_MODE_FILTER = 1
SECCOMP_FILTER_FLAG_TSYNC = 1
AF_UNIX = 1
ALLOWED_DOMAINS = (AF_UNIX,)                        # socket() and socketpair() domains the tree may use
SOCKET_CALLS = {'socket': 41, 'socketpair': 53}
IO_URING = {'io_uring_setup': 425, 'io_uring_enter': 426, 'io_uring_register': 427}
DENIED = {'ptrace': 101, 'process_vm_writev': 311, 'pidfd_getfd': 438}     # patch 4 v2, NIT 8: EPERM
# patch 4 v2, NIT 8: recorded in the lock's record (never a refusal): sockets through which a process outside the tree
# could reach the network for it.
OUTSIDE_SOCKETS = ('/var/run/docker.sock', '/run/docker.sock', '/var/run/nscd/socket', '/run/nscd/socket',
                   '/run/systemd/resolve/io.systemd.Resolve')
EPERM, EACCES, ENOSYS = 1, 13, 38
REFUSED_ERRNOS = (EPERM, EACCES)                    # the ruling: socket(AF_INET/AF_INET6) must fail with one of these
AUDIT_ARCH_X86_64 = 0xC000003E
RET_KILL_PROCESS, RET_ERRNO, RET_ALLOW = 0x80000000, 0x00050000, 0x7FFF0000
BPF_LD_W_ABS, BPF_JEQ_K, BPF_JGE_K, BPF_RET_K = 0x20, 0x15, 0x35, 0x06
SELF_TEST_TIMEOUT_S = 60

# The self-test child: standard library only, run as PY -I -S -B -c CHILD. One line: MARK <json>.
CHILD = r'''
import json, os, socket
def made(fn):
    try:
        s = fn()
    except OSError as e:
        return {'made': False, 'errno': e.errno}
    for x in (s if isinstance(s, tuple) else (s,)):
        x.close()
    return {'made': True, 'errno': 0}
r = {'inet': made(lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM)),
     'inet6': made(lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM)),
     'inet_udp': made(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM)),
     'netlink': made(lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0)),
     'unix': made(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)),
     'socketpair': made(lambda: socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM))}
import ctypes
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
def sys_errno(nr, *a):
    ctypes.set_errno(0)
    r = libc.syscall(ctypes.c_long(nr), *[ctypes.c_long(x) for x in a])
    return {'rc': r, 'errno': ctypes.get_errno() if r == -1 else 0}
r.update(ptrace=sys_errno(101, 2, -1, 0, 0), pidfd_getfd=sys_errno(438, -1, 0, 0),
         process_vm_writev=sys_errno(311, os.getpid(), 0, 0, 0, 0, 0))
st = {}
with open('/proc/self/status') as f:
    for line in f:
        k, _, v = line.partition(':')
        st[k] = v.strip()
r.update(seccomp=st.get('Seccomp'), seccomp_filters=st.get('Seccomp_filters'), no_new_privs=st.get('NoNewPrivs'),
         pid=os.getpid())
print('@@NETLOCK@@ ' + json.dumps(r, sort_keys=True), flush=True)
'''


class NetLockError(Exception):
    """The lock could not be installed or failed its self-test. .record: what was found; .phase: 'check'."""

    def __init__(self, message, record=None):
        super().__init__(message)
        self.record = record
        self.phase = 'check'


class _SockFilter(ctypes.Structure):
    _fields_ = [('code', ctypes.c_uint16), ('jt', ctypes.c_uint8), ('jf', ctypes.c_uint8), ('k', ctypes.c_uint32)]


class _SockFprog(ctypes.Structure):
    _fields_ = [('len', ctypes.c_uint16), ('filter', ctypes.POINTER(_SockFilter))]


def program():
    """The filter as (code, jt, jf, k) tuples."""
    p = [(BPF_LD_W_ABS, 0, 0, 4),                       # arch
         (BPF_JEQ_K, 1, 0, AUDIT_ARCH_X86_64),
         (BPF_RET_K, 0, 0, RET_KILL_PROCESS),
         (BPF_LD_W_ABS, 0, 0, 0),                       # syscall number
         (BPF_JGE_K, 0, 1, 0x40000000),                 # x32 ABI
         (BPF_RET_K, 0, 0, RET_KILL_PROCESS)]
    n = len(ALLOWED_DOMAINS)
    for nr in SOCKET_CALLS.values():
        block = [(BPF_LD_W_ABS, 0, 0, 16)]             # args[0]: the domain (low 32 bits, little-endian)
        block += [(BPF_JEQ_K, n - i, 0, dom) for i, dom in enumerate(ALLOWED_DOMAINS)]    # a match: RET_ALLOW
        block += [(BPF_RET_K, 0, 0, RET_ERRNO | EPERM), (BPF_RET_K, 0, 0, RET_ALLOW)]
        p += [(BPF_JEQ_K, 0, len(block), nr)] + block  # another syscall skips the block (A still holds its number)
    for nr in IO_URING.values():
        p += [(BPF_JEQ_K, 0, 1, nr), (BPF_RET_K, 0, 0, RET_ERRNO | ENOSYS)]
    for nr in DENIED.values():
        p += [(BPF_JEQ_K, 0, 1, nr), (BPF_RET_K, 0, 0, RET_ERRNO | EPERM)]
    p.append((BPF_RET_K, 0, 0, RET_ALLOW))
    return p


def proc_status(path='/proc/self/status'):
    out = {}
    try:
        with open(path) as f:
            for line in f:
                k, _, v = line.partition(':')
                out[k] = v.strip()
    except OSError:
        pass
    return out


def install():
    """no_new_privs, then the filter on every thread of this process. Returns its record; raises NetLockError."""
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise NetLockError(f'the network lock supports Linux x86_64 only, not {platform.system()} {platform.machine()}')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.restype = ctypes.c_int
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.syscall.restype = ctypes.c_long
    before = proc_status()
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise NetLockError(f'no_new_privs was refused (errno {ctypes.get_errno()})')
    prog = program()
    arr = (_SockFilter * len(prog))(*[_SockFilter(*x) for x in prog])
    fprog = _SockFprog(len(prog), ctypes.cast(arr, ctypes.POINTER(_SockFilter)))
    r = libc.syscall(ctypes.c_long(NR_SECCOMP), ctypes.c_long(SECCOMP_SET_MODE_FILTER),
                     ctypes.c_long(SECCOMP_FILTER_FLAG_TSYNC), ctypes.c_void_p(ctypes.addressof(fprog)))
    if r != 0:                                          # > 0: the id of a thread that could not be synchronized
        raise NetLockError(f'the seccomp filter was refused (rc {r}, errno {ctypes.get_errno()})')
    after = proc_status()
    return {'instructions': len(prog), 'tsync': bool(SECCOMP_FILTER_FLAG_TSYNC),
            'filters_before': before.get('Seccomp_filters'), 'filters_after': after.get('Seccomp_filters'),
            'seccomp': after.get('Seccomp'), 'no_new_privs': after.get('NoNewPrivs')}


def _int(x):
    try:
        return int(str(x).strip())
    except (TypeError, ValueError):
        return None


def problems(child, filters_before=None):
    """Why a self-test child's report does not show the lock. Anything unexpected is a problem (fail closed)."""
    if not isinstance(child, dict):
        return ['the self-test child printed no report']
    out = []
    for k, name in (('inet', 'AF_INET'), ('inet6', 'AF_INET6')):
        r = child.get(k)
        if not isinstance(r, dict) or r.get('made') is not False or r.get('errno') not in REFUSED_ERRNOS:
            out.append(f'socket({name}) was not refused with EPERM or EACCES: {r}')
    for k in DENIED:
        r = child.get(k)
        if not isinstance(r, dict) or r.get('rc') != -1 or r.get('errno') != EPERM:
            out.append(f'{k} was not refused with EPERM: {r}')
    for k, name in (('unix', 'socket(AF_UNIX)'), ('socketpair', 'socketpair(AF_UNIX)')):
        r = child.get(k)
        if not isinstance(r, dict) or r.get('made') is not True:
            out.append(f'{name} does not work under the lock: {r}')
    if child.get('no_new_privs') != '1':
        out.append(f'the child has NoNewPrivs {child.get("no_new_privs")!r}, not 1')
    if child.get('seccomp') != '2':
        out.append(f'the child has Seccomp {child.get("seccomp")!r}, not 2 (a filter)')
    fb, fa = _int(filters_before), _int(child.get('seccomp_filters'))
    if fb is not None and fa is not None and fa <= fb:
        out.append(f'the child has {fa} seccomp filters; the job had {fb} before the lock')
    return out


def self_test(python=None, timeout=SELF_TEST_TIMEOUT_S, filters_before=None):
    """Run the self-test child under this process's filter. Returns {'python', 'rc', 'child', 'problems'}."""
    py = python or sys.executable
    rec = {'python': py, 'rc': None, 'child': None, 'problems': []}
    try:
        p = subprocess.run([py, '-I', '-S', '-B', '-c', CHILD], capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        rec['problems'] = [f'the self-test child did not run ({type(e).__name__}: {e})'[:300]]
        return rec
    child = None
    for line in (p.stdout or '').splitlines():
        if line.startswith(MARK + ' '):
            try:
                child = json.loads(line[len(MARK) + 1:])
            except ValueError:
                child = None
    rec['rc'], rec['child'] = p.returncode, child
    rec['problems'] = problems(child, filters_before)
    if p.returncode != 0:
        rec['problems'].append(f'the self-test child exited {p.returncode}: {(p.stderr or "").strip()[-300:]}')
    return rec


def outside_sockets():
    """NIT 8: {path: 'socket' | 'other'} of OUTSIDE_SOCKETS that exist (recorded, never refused)."""
    out = {}
    for p in OUTSIDE_SOCKETS:
        try:
            out[p] = 'socket' if stat.S_ISSOCK(os.stat(p).st_mode) else 'other'
        except OSError:
            pass
    return out


def lock(python=None, timeout=SELF_TEST_TIMEOUT_S):
    """install(), then self_test(). Returns the record ({'net': 'unix', 'ok': True, ...}); raises NetLockError (with
    .record) when either failed, whatever install() raised (patch 4 v2, NIT 6). The caller stops: nothing runs
    without a lock that passed its self-test."""
    rec = {'net': 'unix', 'ok': False, 'installed': None, 'self_test': None, 'problems': [],
           'outside_sockets': outside_sockets()}
    try:
        rec['installed'] = install()
    except Exception as e:                              # noqa: BLE001 - fail closed (NIT 6: an OSError too)
        rec['problems'] = [str(e) if isinstance(e, NetLockError) else f'{type(e).__name__}: {e}']
        raise NetLockError(rec['problems'][0], rec) from None
    st = self_test(python, timeout, filters_before=rec['installed'].get('filters_before'))
    rec['self_test'], rec['problems'] = st, list(st['problems'])
    if rec['problems']:
        raise NetLockError('the network lock failed its self-test: ' + '; '.join(rec['problems'][:4]), rec)
    rec['ok'] = True
    return rec


def main(argv):
    if argv == ['--self-test']:
        cmd = None
    elif argv[:1] == ['--'] and len(argv) > 1:
        cmd = argv[1:]
    else:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        rec = lock()
    except BaseException as e:                          # noqa: BLE001 - patch 4 v2, NIT 6: always 11, never a traceback
        rec = getattr(e, 'record', None) or {'problems': [f'{type(e).__name__}: {e}']}
        print(MARK + ' refused ' + json.dumps(rec, sort_keys=True, default=str), file=sys.stderr, flush=True)
        return EXIT_REFUSED
    print(MARK + ' locked ' + json.dumps(rec, sort_keys=True, default=str), file=sys.stderr, flush=True)
    if cmd is None:
        return 0
    try:
        os.execvp(cmd[0], cmd)
    except OSError as e:
        print(f'{MARK} exec of {cmd[0]!r} failed: {e}', file=sys.stderr, flush=True)
        return 127


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
