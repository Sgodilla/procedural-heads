"""The harness side of the agent's processes (P1-P3, P5). Model-written code never runs in the
server's process: every python cell, script and file command runs in a child process that reaches the scene server
only through one socketpair the harness holds.

A child is started as `python -I -B sandbox_child.py <fd>`:
  - environment: a fixed minimal one (env_for below), never the harness's (no CONTAINER_API_KEY, no tokens); no task
    or target id in argv or the environment;
  - its own session and process group (killed as a group), stdin and stdout closed, stderr to a file the agent
    cannot read;
  - then it locks itself down before any agent code runs (proto/lockdown.py: rlimits, nobody if root, no_new_privs,
    Landlock read-only lib/task/renders + Python, read-write work, nothing else; seccomp without sockets, threads,
    processes, exec, ptrace, signals to others, timers, or chmod/chown/utime/xattr/mknod) and reports a self-test.
The harness verifies the child from outside (/proc/<pid>/status: NoNewPrivs 1, Seccomp 2, CapEff 0) and checks the
self-test; anything missing and the child is killed and SandboxError raised (fail closed: no episode runs).

Optional bwrap mode (bubblewrap, if unprivileged user namespaces work): the same child inside new user, pid, net, ipc,
uts and mount namespaces as uid 65534, with only /usr, the Python install, the proto dir and the episode's
directories mounted, and its own /proc. Lockdown still applies inside.

What the agent can see of other processes (/proc, command lines, environments), per isolation option:
  Landlock + seccomp, same uid (default here): /proc is outside every allowed path, so no /proc/<pid>/cmdline,
    environ, status or fd of any process (the harness included) can be opened; stat() and path lookups are not
    covered by Landlock, so the agent can learn which pids exist (directory names), never their contents.
    PR_SET_DUMPABLE 0 keeps other same-uid processes from reading the child's /proc files.
  bwrap mode: own pid namespace (the agent sees pid 1, its reaper, and itself), own /proc for that namespace, no
    network; Landlock and seccomp still apply inside, so /proc stays closed as above.
  a plain container without Landlock (e.g. a Vast box running everything as root in one pid namespace): every
    process's /proc/<pid>/cmdline is world-readable and same-uid environ is readable, so the harness's argv and
    environment (CONTAINER_API_KEY) leak unless the harness runs as another uid, /proc is mounted hidepid=2, or the
    agent gets its own pid namespace. Do not run the agent this way.
  gVisor / a microVM per episode: a separate kernel; /proc shows only the sandbox's processes.
Not covered: code that patches this child's own loop can still run between cells (no thread, timer or process can
be made). A frame it sends between cells is refused (the harness checks for pending bytes before each cell and after
each 'done'; test_H2b); one sent in the instant after the next cell starts lands in that cell's transaction and is
logged in its status line (test_H2b2, whichever way the race goes; test_H2b3_late_frame_in_the_next_cell_is_logged
forces this ordering). It rolls back if that cell fails, with the cell's own calls
(test_H2b3_late_frame_rolls_back_when_that_cell_fails). The real server should treat calls as belonging to the cell
they arrive in, as here, and may run each cell in a process forked from a clean zygote if attribution to the cell's
source matters.

The box self-test (spec D9, S34), fail closed: before the first agent process of a harness process
(per mechanism), box_self_test() checks the kernel version (>= 5.13), the Landlock ABI (>= 1), that /proc/self/status
has Seccomp and NoNewPrivs, user namespaces (the host setting is reported; a locked-down child must be refused a new
one; bwrap mode needs them to work), and starts one locked-down probe child that must show NoNewPrivs 1, Seccomp 2,
CapEff 0, Landlock and every probe refused. If any check fails, no agent process starts in this harness process, now or
later (the failure is kept). `python -I -B sandbox.py --self-test [--bwrap] [--box]` runs it at box start (the box
start script passes --box, below); exit status 1 on failure, and the report is printed either way.

One episode at a time per container: the spec wants a uid per episode; this prototype drops
every child of a root harness to uid 65534. Until per-episode uids exist, a harness on a box (below; a root harness
always is one), or one with CHARGEN_ONE_EPISODE set, holds an exclusive lock (BOX_LOCK) from an episode's first agent
process until that episode's server closes or submits, and refuses an agent process for any other episode in the
container, in this process or another. Sequential episodes are fine: /work and the server are per episode.
The lock file (box_lock_path; S66, round 2 of the rules review 3 follow-up) is CHARGEN_BOX_LOCK if set, else
/run/chargen-episode.lock if /run is writable (a root harness), else chargen-episode.lock under TMPDIR. A path under
TMPDIR depends on each process's environment: two harness processes with different TMPDIRs lock two files and do not
exclude each other. So the box start script exports CHARGEN_BOX_LOCK as one fixed absolute path, and on a box the
self-test fails with a lock path under TMPDIR or a relative one. The report gives the path (box_lock) and where it
came from (box_lock_from).

The box rule (S66; rules review 3 item 8 and its verify pass; the default inverted by the coordinator): a
harness is a rented box, with the one-episode lock, unless CHARGEN_LAPTOP is exactly "1" (box_mode). That fails
closed: a box whose start script sets nothing still gets the box rule. The test runner (tests/run_tests.py and
tests/common.py) and the laptop entry points (fuzz_server.py; make_example.py when run as a script;
dataengine/cell_formatter.py --proto through common.py) set CHARGEN_LAPTOP=1 before sandbox is imported. Any other
laptop process that starts agent processes (a script that imports make_example.py included) needs it in its
environment, or it runs as a box: on this laptop (not root, /run not writable) its self-test fails unless
CHARGEN_BOX_LOCK is set, and with it set, a second episode's agent process is refused with SandboxError while the
first episode is open. A root harness, or CHARGEN_BOX set (the box start script
still exports it), is a box even with CHARGEN_LAPTOP=1. CHARGEN_BOX and CHARGEN_ONE_EPISODE only make the rules
stricter, so any non-empty value other than "0" counts as set ("true", "yes" and "1 " included); "0" or an empty
value means not set, and nothing turns a box into a laptop or drops a box's lock. CHARGEN_LAPTOP relaxes the rules,
so only the exact "1" counts.
On a box the self-test also fails unless agent processes are kept apart from each other and from the harness: either
they run under another uid than the harness (root with the uid drop, read from the probe child's /proc status, not
assumed) or the one-episode lock is on. box_mode always turns the lock on for a box, so this is the check behind it.
Off a box (development on a laptop) neither is required, and the report says box: false. The runner starts on a
rented box only if the report says ok, box: true and one_episode_per_container: true: it calls
require_box(box_self_test()) in its own process, and must not import tests/common.py or fuzz_server.py (both set
CHARGEN_LAPTOP=1 on import). The box start script exports CHARGEN_BOX_LOCK and runs `sandbox.py --self-test --box`,
which exits 1 otherwise, so a CHARGEN_LAPTOP=1 left in a box image stops it there.

The wire: 4-byte big-endian length + UTF-8 JSON, at most 1 MiB, nesting depth at most 32; never pickle. A frame the
harness cannot parse, an unknown message, a cell past its time limit, a work directory past its quota or a child that
exits: the child is killed, the cell fails (its character calls are undone) and the next cell starts a new process.
"""
import errno
import fcntl
import json
import os
import select
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import sysconfig
import tempfile
import time

PROTO = os.path.dirname(os.path.abspath(__file__))
CHILD = os.path.join(PROTO, 'sandbox_child.py')
PY = sys.executable
MAX_FRAME = 1 << 20
WORK_QUOTA = 256 << 20                      # bytes in an episode's /work (absolute; see Child.run)
MAX_ENTRIES = 20000                         # files and directories in /work
MAX_DEPTH = 32
MAX_OUT = 64 * 1024 + 200
BWRAP = shutil.which('bwrap') or ('/usr/sbin/bwrap' if os.path.exists('/usr/sbin/bwrap') else None)
PROBES = ('read_etc', 'read_proc_self_environ', 'list_proc', 'read_parent_cmdline', 'list_home', 'list_tmp',
          'proto_dir', 'write_lib', 'socket', 'unix_socket', 'fork', 'thread', 'signal_parent', 'symlink',
          'chmod_lib', 'timer', 'prlimit_parent', 'getpriority_user', 'sysv_ipc', 'userns', 'dev_gpu', 'dev_shm',
          'read_etc_environment', 'list_sessions', 'setuid_root')
MIN_KERNEL = (5, 13)                        # Landlock ABI 1


def _set(env, name):
    """CHARGEN_BOX, CHARGEN_ONE_EPISODE: any non-empty value other than "0" counts as set. Both only make the rules
    stricter, so an unknown value ("true", "yes", "1 ") turns its rule on instead of being ignored (S66)."""
    v = env.get(name)
    return v is not None and v not in ('', '0')


def box_mode(env, euid):
    """(on_box, one_episode) for an environment and an effective uid (S66, fail closed): a rented box unless
    CHARGEN_LAPTOP is exactly "1"; a root harness or CHARGEN_BOX makes it a box anyway. A box always holds the
    one-episode lock (every child of a root harness runs as uid 65534; no uid per episode yet); CHARGEN_ONE_EPISODE
    turns the lock on off a box too."""
    on_box = euid == 0 or env.get('CHARGEN_LAPTOP') != '1' or _set(env, 'CHARGEN_BOX')
    return on_box, on_box or _set(env, 'CHARGEN_ONE_EPISODE')


def box_lock_path(env, run_writable):
    """(path, source) of the one-episode lock file (S66): CHARGEN_BOX_LOCK if set and not empty (source
    'CHARGEN_BOX_LOCK'), else /run/chargen-episode.lock if /run is writable ('/run': a root harness), else
    chargen-episode.lock under TMPDIR ('TMPDIR'). A TMPDIR path is per process environment, so a box refuses it
    (_lock_path_failure)."""
    p = env.get('CHARGEN_BOX_LOCK')
    if p:
        return p, 'CHARGEN_BOX_LOCK'
    if run_writable:
        return '/run/chargen-episode.lock', '/run'
    return os.path.join(tempfile.gettempdir(), 'chargen-episode.lock'), 'TMPDIR'


ON_BOX, ONE_EPISODE = box_mode(os.environ, os.geteuid())     # read once, at import; the self-test reports both
S33 = _set(os.environ, 'CHARGEN_S33')       # P22: box/start.sh sets it for T_a; only stricter (an agent process
                                            # then starts only through its slot's keeper, as the slot's uid)
START_JSON = '/run/chargen/start.json'      # P22: written by box/start_box.py as root (root:chargen-code 0640)
SLOT_LOCK_ROOT = '/run/chargen/slots/'      # P22: /run/chargen/slots/<i>/slot.lock (T_a 0700)
BOX_LOCK, BOX_LOCK_FROM = box_lock_path(os.environ, os.access('/run', os.W_OK))     # likewise
_BOX = {}                                   # mechanism -> the box self-test report (kept, failures included)


def per_slot_locks(path=None):
    """Q2: per-slot locks replace the container lock only when box/start_box.py found every S33
    check and the cross-slot probe passing at this box start. True only if START_JSON is a regular root-owned file
    that no group or other may write, and says s33_ok, cross_slot_probe 'pass' and per_slot_locks, each exactly; else
    False (one episode per container). Read once at import."""
    path = path or START_JSON
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022 or st.st_size > 1 << 20:
            return False
        with os.fdopen(os.dup(fd), 'rb') as f:
            rep = json.loads(f.read(1 << 20))
    except (OSError, ValueError):
        return False
    finally:
        os.close(fd)
    return isinstance(rep, dict) and rep.get('s33_ok') is True and rep.get('cross_slot_probe') == 'pass' and \
        rep.get('per_slot_locks') is True


PER_SLOT_LOCKS = S33 and per_slot_locks()


def lock_path_for(slot):
    """The episode lock an agent process takes (S66 as P22 updates it): the slot's own lock in S33 mode with
    PER_SLOT_LOCKS, else the container's BOX_LOCK. A slot lock path must lie directly in SLOT_LOCK_ROOT/<i>/."""
    if slot is None or not PER_SLOT_LOCKS:
        return BOX_LOCK
    p = getattr(slot, 'lock_path', None)
    want = os.path.join(SLOT_LOCK_ROOT, str(getattr(slot, 'slot', '?')), 'slot.lock')
    if not isinstance(p, str) or p != want or os.path.normpath(p) != p:
        raise SandboxError(f'S33: the slot lock path {p!r} is not {want!r}: no agent process starts')
    return p
ABNORMAL = {'timeout': 'the cell ran past its time limit and was stopped',
            'exit': 'the process ended before the cell finished',
            'protocol': 'the process broke the session protocol and was stopped',
            'quota': 'the work directory went over its quota (or its 20,000 entries) and the process was stopped; '
                     'the files this run wrote or changed were deleted'}


class SandboxError(Exception):
    pass


class _Timeout(Exception):
    pass


class _Quota(Exception):
    pass


class _Protocol(Exception):
    pass


def env_for(work):
    return {'PATH': '/usr/bin:/bin', 'HOME': work, 'TMPDIR': work, 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8',
            'TZ': 'UTC', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'NUMEXPR_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}


def _pkg_dirs():
    import importlib.util
    out = []
    site = sysconfig.get_paths()['purelib']
    for name in ('numpy', 'PIL'):
        spec = importlib.util.find_spec(name)
        if spec and spec.submodule_search_locations:
            out += list(spec.submodule_search_locations)
    for libs in ('numpy.libs', 'pillow.libs'):
        p = os.path.join(site, libs)
        if os.path.isdir(p):
            out.append(p)
    return out


def read_only_paths(dirs):
    paths = {sysconfig.get_paths()['stdlib'], sysconfig.get_paths()['platstdlib']}
    for p in ('/usr/lib', '/lib', '/usr/lib64', '/lib64'):
        if os.path.exists(p):
            paths.add(os.path.realpath(p))
    paths |= set(_pkg_dirs())
    paths |= {dirs['lib'], dirs['task'], dirs['renders']}
    return sorted(paths)


def work_size(root, strict=False):
    """Bytes under root (symlinks not followed); 2**62 past MAX_ENTRIES entries. strict (S33: the harness is T_a and
    an agent of uid E_i can make a folder T_a cannot read; P22 audit A6): a folder that cannot be listed counts as
    2**62 too, so its contents can never hide from the quota (fail closed)."""
    total, n = 0, 0
    todo = [root]
    while todo:
        try:
            it = os.scandir(todo.pop())
        except OSError:
            if strict:
                return 1 << 62
            continue
        with it:
            for e in it:
                n += 1
                if n > MAX_ENTRIES:
                    return 1 << 62
                try:
                    if e.is_dir(follow_symlinks=False):
                        todo.append(e.path)
                    else:
                        total += e.stat(follow_symlinks=False).st_size
                except FileNotFoundError:
                    pass                            # removed since the listing
                except OSError:
                    if strict:                      # listable but not searchable (mode g=r-): never hidden
                        return 1 << 62
    return total


def _give_dir(path, uid=65534, gid=65534):
    """A root harness gives the agent uid a folder the harness made inside /work (work/out: server.py dirs() makes it
    before the first agent process). The folder is opened with O_DIRECTORY | O_NOFOLLOW and changed through that fd
    (fchown): an earlier agent process of the episode may have removed it, or put a file or a link in its place, and
    then nothing is changed (a link is never followed; no window between a check and the change). Returns True if
    the folder was given."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except (FileNotFoundError, NotADirectoryError):  # missing, a file, or a link: never followed (with O_DIRECTORY,
        return False                                 # Linux reports a link under O_NOFOLLOW as ENOTDIR, not ELOOP)
    except OSError as e:
        if e.errno == errno.ELOOP:              # a link: never followed
            return False                        # defensive: POSIX's O_NOFOLLOW errno; Linux takes the branch above
        raise
    try:
        os.fchown(fd, uid, gid)
    finally:
        os.close(fd)
    return True


def _depth_ok(obj):
    stack = [(obj, 0)]
    while stack:
        o, d = stack.pop()
        if d > MAX_DEPTH:
            return False
        if isinstance(o, dict):
            stack += [(v, d + 1) for v in o.values()]
        elif isinstance(o, list):
            stack += [(v, d + 1) for v in o]
    return True


def _json_default(o):
    item = getattr(o, 'item', None)
    if callable(item):
        return item()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)


def _proc_status(pid):
    try:
        with open(f'/proc/{pid}/status') as f:
            return dict(line.rstrip('\n').split(':\t', 1) for line in f if ':\t' in line)
    except OSError:
        return {}


def _descendant_running(pid, marker='sandbox_child.py', depth=4):
    """The pid of the python child under bwrap (bwrap -> its pid-1 reaper, a fork of bwrap with the same command
    line -> python): the descendant whose argv[0] is this python and whose command line names the child."""
    todo = [(pid, 0)]
    while todo:
        p, d = todo.pop()
        try:
            with open(f'/proc/{p}/cmdline', 'rb') as f:
                argv = f.read().split(b'\0')
            if p != pid and argv[0] == PY.encode() and marker.encode() in b' '.join(argv[1:4]):
                return p
        except OSError:
            pass
        if d < depth:
            try:
                with open(f'/proc/{p}/task/{p}/children') as f:
                    todo += [(int(x), d + 1) for x in f.read().split()]
            except OSError:
                pass
    return None


def bwrap_works():
    if not BWRAP:
        return False
    try:
        r = subprocess.run([BWRAP, '--unshare-all', '--ro-bind', '/usr', '/usr', '--symlink', 'usr/lib', '/lib',
                            '--symlink', 'usr/lib64', '/lib64', '--symlink', 'usr/bin', '/bin', '--proc', '/proc',
                            '--dev', '/dev', '/bin/true'], capture_output=True, timeout=10, env={'PATH': '/usr/bin'})
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _kernel_version():
    try:
        return tuple(int(x) for x in os.uname().release.split('-')[0].split('.')[:2])
    except ValueError:
        return (0, 0)


def _host_userns():
    """The host's user-namespace setting (reported; the child must be refused one either way)."""
    out = {}
    for k, p in (('max_user_namespaces', '/proc/sys/user/max_user_namespaces'),
                 ('unprivileged_userns_clone', '/proc/sys/kernel/unprivileged_userns_clone'),
                 ('apparmor_restrict_unprivileged_userns', '/proc/sys/kernel/apparmor_restrict_unprivileged_userns')):
        try:
            with open(p) as f:
                out[k] = int(f.read().strip())
        except (OSError, ValueError):
            pass
    return out


class _ProbeServer:
    """Just enough of a server to start one locked-down child for the box self-test: no episode, no agent code."""

    def __init__(self, base=None):
        self.root = tempfile.mkdtemp(prefix='cgbox-', dir=base)      # S33: inside the slot's sessions folder
        self.d = {'root': self.root}
        for k in ('lib', 'task', 'renders', 'work'):
            self.d[k] = os.path.join(self.root, k)
            os.mkdir(self.d[k], 0o700)

    def dirs(self):
        return dict(self.d)

    def attach(self, mode):
        return 'box-self-test'

    def detach(self, token):
        pass

    def add_closer(self, fn):
        pass

    def remove_closer(self, fn):
        pass

    def connect_info(self, token):
        return {'refs': []}

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)


def _separation_failure(on_box, one_episode, harness_uid, child_uid):
    """Rules review 3 item 8: on a box, episodes need one uid each (not built), or agent processes under another uid
    than the harness (root with the uid drop), or one episode at a time. None if that holds, else why not."""
    if not on_box or one_episode:
        return None
    if child_uid is not None and child_uid != harness_uid:
        return None
    return (f'on a box, agent processes run as uid {child_uid} (the harness is uid {harness_uid}) and the one-episode '
            f'lock is off: set CHARGEN_ONE_EPISODE=1, or run the harness as root so agent processes drop to uid 65534')


def _lock_path_failure(on_box, path, source):
    """S66 (round 2 of the rules review 3 follow-up): on a box every harness process must lock the same file. A path
    under TMPDIR differs between processes with different TMPDIRs (a non-root box whose start script did not export
    CHARGEN_BOX_LOCK), and a relative one between working directories, so neither keeps out a second episode. None if
    the path is fixed (or off a box), else why not."""
    if not on_box:
        return None
    if source == 'TMPDIR':
        return (f'on a box the episode lock is under TMPDIR ({path}): harness processes with different TMPDIRs would '
                f'lock different files; the box start script must export CHARGEN_BOX_LOCK as one fixed absolute path')
    if not os.path.isabs(path):
        return (f'on a box CHARGEN_BOX_LOCK must be an absolute path, not {path!r}: harness processes in different '
                f'working directories would lock different files')
    return None


def _box_checks(bwrap, session=None):
    import lockdown
    mech = 'bwrap' if bwrap else 'landlock+seccomp'
    rep, fails = {'mechanism': mech, 'kernel': os.uname().release, 'euid': os.geteuid()}, []
    rep['s33'], rep['per_slot_locks'] = S33 or session is not None, PER_SLOT_LOCKS
    if S33 and session is None:
        fails.append('S33 mode: the self-test needs a slot session (box/start_box.py runs it per slot)')
    if session is not None:
        rep['slot'], rep['slot_uid'] = getattr(session, 'slot', None), getattr(session, 'uid', None)
    if _kernel_version() < MIN_KERNEL:
        fails.append(f'kernel {os.uname().release} is older than {MIN_KERNEL[0]}.{MIN_KERNEL[1]}')
    rep['landlock_abi'] = abi = lockdown.landlock_abi()
    if abi < 1:
        fails.append('Landlock is not available')
    st = _proc_status('self')
    for key in ('Seccomp', 'NoNewPrivs', 'CapEff'):
        if key not in st:
            fails.append(f'/proc/self/status has no {key}')
    rep['user_namespaces'] = _host_userns()
    if bwrap and not bwrap_works():
        fails.append('bwrap mode asked for, but user namespaces do not work here')
    rep['box'], rep['one_episode_per_container'] = ON_BOX, ONE_EPISODE
    rep['box_lock'], rep['box_lock_from'] = BOX_LOCK, BOX_LOCK_FROM
    why = _lock_path_failure(ON_BOX, BOX_LOCK, BOX_LOCK_FROM)          # one lock file for the whole container
    if why:
        fails.append(why)
    rep['child_uid'] = None
    if not fails:
        srv = _ProbeServer(getattr(session, 'sessions', None) if session is not None else None)
        try:
            c = Child(srv, 'util', timeout=10.0, bwrap=bwrap, box_check=False, slot=session)
            rep['child'] = {'landlock': c.report.get('landlock'), 'probes_refused': len(PROBES)}
            uid = _proc_status(c.inner_pid() or -1).get('Uid', '').split()     # real, effective, saved, fs (outside)
            rep['child_uid'] = int(uid[1]) if len(uid) > 1 and uid[1].isdigit() else None
            c.kill()
        except SandboxError as e:
            fails.append(f'the probe child failed: {e}')
        finally:
            srv.close()
    if not fails:
        why = _separation_failure(ON_BOX, ONE_EPISODE, os.geteuid(), rep['child_uid'])
        if why:
            fails.append(why)
    if not fails and session is not None and rep['child_uid'] != session.uid:
        fails.append(f'S33: the probe child ran as uid {rep["child_uid"]}, not the slot uid {session.uid}')
    rep['ok'], rep['failures'] = not fails, fails
    return rep


def box_self_test(bwrap=False, force=False, session=None):
    """S34, fail closed. Runs once per harness process and mechanism (force: again); returns the report, or raises
    SandboxError if a check failed or the test itself broke, now and on every later call (no agent process starts).
    S33: with a slot session, once per mechanism and slot, the probe child started through that slot's keeper."""
    mech = 'bwrap' if bwrap else 'landlock+seccomp'
    key = mech if session is None else (mech, getattr(session, 'slot', None))
    if force or key not in _BOX:
        try:
            _BOX[key] = _box_checks(bwrap, session)
        except Exception as e:              # a broken self-test is a failed one
            _BOX[key] = {'mechanism': mech, 'ok': False, 'failures': [f'the self-test broke ({type(e).__name__})']}
    rep = _BOX[key]
    if not rep.get('ok'):
        raise SandboxError('box self-test failed, no episode starts: ' + '; '.join(rep.get('failures') or ['?']))
    return rep


def require_box(report):
    """S66, the runner's start check on a rented box: the self-test report must say ok, box: true and
    one_episode_per_container: true (each the JSON true, nothing else). Returns the report, or raises SandboxError:
    no episode starts. A CHARGEN_LAPTOP=1 left in a box image reports box: false and stops the runner here."""
    rep = report if isinstance(report, dict) else {}
    bad = [k for k in ('ok', 'box', 'one_episode_per_container') if rep.get(k) is not True]
    if bad:
        said = ', '.join(f'{k}: {json.dumps(rep.get(k), default=str)}' for k in bad)
        raise SandboxError(f'not started as a rented box: the self-test report says {said}; a box needs ok, box and '
                           f'one_episode_per_container all true (is CHARGEN_LAPTOP=1 set on this box?)')
    return report


def require_box_s33(report, n):
    """R-1, before packing n episodes on a box at once: require_box, plus s33 true, and for n > 1 per_slot_locks
    true (Q2: else one episode per container) and n at most the report's slots (each the JSON value, nothing else).
    Returns the report, or raises SandboxError: nothing is packed."""
    rep = require_box(report)
    if type(n) is not int or n < 1:
        raise SandboxError(f'require_box_s33: n must be a positive int, not {n!r}')
    if rep.get('s33') is not True:
        raise SandboxError('not an S33 box: the report says s33 is not true; one episode per container')
    if n > 1 and rep.get('per_slot_locks') is not True:
        raise SandboxError(f'{n} episodes asked for, but per-slot locks are off (an S33 check or the cross-slot '
                           f'probe failed at box start): one episode per container')
    slots = rep.get('slots')
    if type(slots) is not int or n > slots:
        raise SandboxError(f'{n} episodes asked for, but the box has {slots!r} slots')
    return rep


def _hold_box_lock(server, path=None):
    """One episode per container (ONE_EPISODE): the server that starts the first agent process holds BOX_LOCK until
    it closes or submits; another episode's agent process is refused, in this harness process or any other. In S33
    mode with PER_SLOT_LOCKS the lock is the slot's own (lock_path_for): one episode per slot."""
    if getattr(server, '_box_lock_fd', None) is not None:
        return
    path = path or BOX_LOCK
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except OSError as e:
        raise SandboxError(f'cannot open the episode lock ({type(e).__name__}): no episode starts')
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        if path != BOX_LOCK:
            raise SandboxError(f'another episode is running in this slot (slot lock {path}): one episode per slot')
        raise SandboxError(f'another episode is running in this container (episode lock {BOX_LOCK}): the agent '
                           f'processes of all episodes share one uid (65534 under a root harness, the harness\'s own '
                           f'uid otherwise), so one episode per container until per-episode uids exist')
    server._box_lock_fd = fd

    def release():
        f, server._box_lock_fd = getattr(server, '_box_lock_fd', None), None
        if f is not None:
            try:
                os.close(f)                 # closing the descriptor releases the lock
            except OSError:
                pass
    server.add_closer(release)


class _SlotProc:
    """An agent process its slot's keeper started (S33): the harness (T_a) is not its parent and may not signal
    it (another uid), so it is watched through the pidfd the keeper passed (checked by box/slots.py) and killed
    through the keeper, the death confirmed by the pidfd and never taken on the keeper's word."""

    def __init__(self, slot, pid):
        self.slot, self.pid = slot, pid

    def poll(self):
        return 0 if self.slot.exited(self.pid, 0.0) else None

    def wait(self, timeout=None):
        if not self.slot.exited(self.pid, 10.0 if timeout is None else timeout):
            raise subprocess.TimeoutExpired('agent process', timeout)
        return 0

    def kill(self):
        self.slot.kill(self.pid)                    # raises (KeeperError) unless the pidfd confirms the death


def _s33_fchmod(path, mode, gid, want_dir):
    """Open path without following a link, check it is ours (this uid) with the slot's group and of the expected
    kind, then fchmod it through the fd. Anything else refuses the agent process (SandboxError)."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | (os.O_DIRECTORY if want_dir else 0)
    try:
        fd = os.open(path, flags)
    except OSError as e:
        raise SandboxError(f'S33 layout: cannot open {os.path.basename(path)} ({type(e).__name__})') from None
    try:
        st = os.fstat(fd)
        kind = stat.S_ISDIR(st.st_mode) if want_dir else stat.S_ISREG(st.st_mode)
        if not kind or st.st_uid != os.getuid() or st.st_gid != gid:
            raise SandboxError(f'S33 layout: {os.path.basename(path)} is not ours with the slot group '
                               f'(uid {st.st_uid}, gid {st.st_gid}): no agent process starts')
        os.fchmod(fd, mode)
    finally:
        os.close(fd)


def _s33_layout(server, gid):
    """PREREG_P22 section 3.5, once per episode before its first agent process: the server made the episode folders
    as T_a inside the slot's setgid sessions folder, so they carry the slot's group; open them to it: the root 2710
    (traverse only), lib, task and renders 2750 with their files 0640, work and work/out 2770."""
    if getattr(server, '_s33_gid', None) == gid:
        return
    d = server.dirs()
    plan = [(d['root'], 0o2710, True)] + [(d[k], 0o2750, True) for k in ('lib', 'task', 'renders')]
    for k in ('lib', 'task', 'renders'):
        for dp, dns, fns in os.walk(d[k]):
            plan += [(os.path.join(dp, n), 0o2750, True) for n in dns]
            plan += [(os.path.join(dp, n), 0o640, False) for n in fns]
    plan += [(d['work'], 0o2770, True)]
    if os.path.lexists(os.path.join(d['work'], 'out')):
        plan += [(os.path.join(d['work'], 'out'), 0o2770, True)]
    for path, mode, want_dir in plan:
        _s33_fchmod(path, mode, gid, want_dir)
    server._s33_gid = gid


class Child:
    """One agent process: mode 'kernel' (persistent cells), 'script' (one script) or 'util' (one file command)."""
    n_spawned = 0

    def __init__(self, server, mode, timeout=60.0, bwrap=False, limits=None, quota_bytes=WORK_QUOTA,
                 boot_timeout=60.0, box_check=True, slot=None):
        self.server, self.mode, self.timeout, self.bwrap = server, mode, float(timeout), bool(bwrap)
        self.slot = slot if slot is not None else getattr(server, 'slot_session', None)    # S33
        self.limits, self.quota, self.box_check = limits, quota_bytes, box_check
        self.work_removed = 0
        self.proc = self.sock = None
        self.token = None
        self.report = None
        self._spawn(boot_timeout)

    # ----------------------------------------------------------------------------------------------- start
    def _bwrap_argv(self, d):
        a = [BWRAP, '--unshare-all', '--die-with-parent', '--new-session', '--uid', '65534', '--gid', '65534',
             '--ro-bind', '/usr', '/usr', '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
             '--symlink', 'usr/bin', '/bin', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp']
        for p in sorted({sys.base_prefix, sys.prefix, os.path.realpath(sys.base_prefix)}):
            a += ['--ro-bind', p, p]
        a += ['--ro-bind', PROTO, PROTO]
        for k in ('lib', 'task', 'renders'):
            a += ['--ro-bind', d[k], d[k]]
        a += ['--bind', d['work'], d['work'], '--chdir', d['work'], '--']
        return a

    def _spawn(self, boot_timeout):
        srv, slot = self.server, self.slot
        if S33 and slot is None:
            raise SandboxError('S33 mode: this episode has no slot session (box/slots.py): no agent process starts')
        if slot is not None and (self.bwrap or os.geteuid() == 0):
            raise SandboxError('S33 mode: the harness must run as T_a, without bwrap: no agent process starts')
        if self.box_check:
            box_self_test(self.bwrap, session=slot)    # fail closed: no agent process on a box that failed it
            if ONE_EPISODE:
                _hold_box_lock(srv, lock_path_for(slot))
        d = srv.dirs()
        if slot is not None:
            self._spawn_slot(d, boot_timeout)
            return
        if os.geteuid() == 0:                       # the child runs as nobody: give it its directories
            os.chown(d['work'], 65534, 65534)
            _give_dir(os.path.join(d['work'], 'out'))      # made by the server as the harness (server.py dirs())
            for k in ('root', 'lib', 'task', 'renders'):
                os.chmod(d[k], 0o755)
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        a.set_inheritable(False)
        b.set_inheritable(True)
        Child.n_spawned += 1
        err = open(os.path.join(d['root'], f'child-{os.getpid()}-{Child.n_spawned}.err'), 'wb')
        argv = [PY, '-I', '-B', CHILD, str(b.fileno())]
        if self.bwrap:
            if not BWRAP:
                raise SandboxError('bwrap mode asked for, but bwrap is not installed')
            argv = self._bwrap_argv(d) + argv
        try:
            self.proc = subprocess.Popen(argv, env=env_for(d['work']), cwd=d['work'], stdin=subprocess.DEVNULL,
                                         stdout=subprocess.DEVNULL, stderr=err, pass_fds=(b.fileno(),),
                                         start_new_session=True, close_fds=True)
        finally:
            b.close()
            err.close()
        self.sock = a
        self.token = srv.attach(self.mode)
        srv.add_closer(self.kill)
        self._handshake(d, boot_timeout)

    def _spawn_slot(self, d, boot_timeout):
        """S33 (PREREG_P22 section 3.3): the slot's keeper starts the agent process as the slot's uid; the harness
        gets its socket and a pidfd, both checked by box/slots.py before use (a keeper is untrusted, threat T12)."""
        slot, srv = self.slot, self.server
        _s33_layout(srv, slot.gid)
        Child.n_spawned += 1
        err = os.path.join(d['root'], f'child-{os.getpid()}-{Child.n_spawned}.err')
        fd = os.open(err, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            pid, sock, _pidfd = slot.spawn(d['work'], self.mode, fd)
        except Exception as e:                      # KeeperError above all: the slot is retired
            raise SandboxError(f'S33: the keeper did not start the agent process ({type(e).__name__}: '
                               f'{str(e)[:200]})') from None
        finally:
            os.close(fd)
        self.proc, self.sock = _SlotProc(slot, pid), sock
        self.token = srv.attach(self.mode)
        srv.add_closer(self.kill)
        forbid = sorted({0, os.getuid(), *getattr(slot, 'forbid', ())})
        self._handshake(d, boot_timeout, s33={'uid': slot.uid, 'gid': slot.gid, 'forbid': forbid},
                        other_slot=getattr(slot, 'other_slot', None))

    def _handshake(self, d, boot_timeout, s33=None, other_slot=None):
        srv = self.server
        init = {'mode': self.mode, 'sys_prefixes': [sys.prefix, sys.base_prefix],
                'paths': {'lib': d['lib'], 'task': d['task'], 'renders': d['renders'], 'work': d['work'],
                          'proto': PROTO},
                'ro': read_only_paths(d), 'rw': [d['work']], 'limits': self.limits, 'require_landlock': True,
                'refs': [] if self.mode == 'util' else srv.connect_info(self.token)['refs']}
        if s33 is not None:
            init['s33'] = s33
            agent = getattr(self.slot, 'agent_dir', None)     # S33: the agent tree (root 0755), whose
            if agent:                                         # sandbox_child.py the keeper runs; lockdown.py
                init['paths']['proto'] = agent                # is imported from it before the lockdown
            if other_slot:
                init['paths']['other_slot'] = other_slot
        try:
            deadline = time.monotonic() + boot_timeout
            self._send(init, deadline)
            msg = self._recv(deadline)
        except (_Timeout, _Protocol, EOFError, OSError, ValueError) as e:
            self.kill()
            raise SandboxError(f'the agent process did not start ({type(e).__name__})')
        if not isinstance(msg, dict) or msg.get('op') != 'ready':
            why = msg.get('why') if isinstance(msg, dict) else None
            self.kill()
            raise SandboxError(f'the agent process could not lock itself down: {why}')
        self.report = msg.get('report') or {}
        problems = self.verify()
        if problems:
            self.kill()
            raise SandboxError('sandbox self-test failed: ' + '; '.join(problems))

    def inner_pid(self):
        if self.proc is None:
            return None
        return _descendant_running(self.proc.pid) if self.bwrap and self.slot is None else self.proc.pid

    def verify(self):
        """Fail-closed checks of the running child (from outside) and of its self-test."""
        problems = []
        st = _proc_status(self.inner_pid() or -1)
        if st.get('NoNewPrivs', '').strip() != '1':
            problems.append('no_new_privs not set')
        if st.get('Seccomp', '').strip() != '2':
            problems.append('seccomp filter not active')
        if st.get('CapEff', '').strip() not in ('0000000000000000', ''):
            problems.append(f'capabilities left: {st.get("CapEff")}')
        if not st:
            problems.append('cannot read the child status')
        rep = self.report
        ll = rep.get('landlock')
        if not ll or ll.get('abi', 0) < 1:
            problems.append('Landlock not active')
        tests = rep.get('self_test') or {}
        for p in PROBES:
            if tests.get(p) is not True:
                problems.append(f'probe {p} was not refused')
        if tests.get('work_writable') is not True:
            problems.append('work directory not writable')
        if self.slot is not None:
            problems += self._verify_s33(st, rep, tests)
        if sorted(tests.get('env_keys') or []) != sorted(list(env_for('/w')) + (['PWD'] if self.bwrap else [])):
            problems.append('unexpected environment')
        return problems

    def _verify_s33(self, st, rep, tests):
        """S33 (PREREG_P22 section 3.13), read from outside: every uid and gid field equal to the slot's, no
        supplementary group, no capability in any set, the box floor under the agent's own filter (two filters at
        least; Seccomp 2 alone cannot tell a floor-only process from a locked-down one), oom_score_adj 1000, and the
        child's own report agreeing; the other-slot probe refused if the slot names one."""
        slot, problems = self.slot, []
        uid, gid = str(slot.uid), str(slot.gid)
        if st.get('Uid', '').split() != [uid] * 4:
            problems.append(f'S33: uids {st.get("Uid", "").split()} are not the slot uid {uid}')
        if st.get('Gid', '').split() != [gid] * 4:
            problems.append(f'S33: gids {st.get("Gid", "").split()} are not the slot gid {gid}')
        if st.get('Groups', '').split():
            problems.append('S33: supplementary groups left')
        for key in ('CapInh', 'CapPrm', 'CapEff', 'CapAmb'):
            if st.get(key, '').strip() != '0000000000000000':
                problems.append(f'S33: {key} is {st.get(key)!r}, not empty')
        want = int(getattr(slot, 'min_filters', 2))
        n = st.get('Seccomp_filters', '').strip()
        if not n.isdigit() or int(n) < max(2, want):
            problems.append(f'S33: {n or "no"} seccomp filters (the box floor and the agent filter make 2)')
        try:
            with open(f'/proc/{self.proc.pid}/oom_score_adj') as f:
                adj = f.read().strip()
        except OSError:
            adj = None
        if adj != '1000':
            problems.append(f'S33: oom_score_adj is {adj}, not 1000')
        ids = rep.get('ids') or {}
        if ids.get('resuid') != [slot.uid] * 3 or ids.get('resgid') != [slot.gid] * 3 or ids.get('groups') != []:
            problems.append('S33: the child reports another identity')
        if getattr(slot, 'other_slot', None) and tests.get('other_slot') is not True:
            problems.append('S33: probe other_slot was not refused')
        return problems

    # ----------------------------------------------------------------------------------------------- frames
    def _send(self, obj, deadline):
        data = json.dumps(obj, separators=(',', ':'), default=_json_default).encode('utf-8', 'surrogatepass')
        if len(data) > MAX_FRAME:
            data = json.dumps({'error': 'reply too large'}).encode()
        t = deadline - time.monotonic()
        if t <= 0:
            raise _Timeout
        self.sock.settimeout(t)
        try:
            self.sock.sendall(struct.pack('>I', len(data)) + data)
        except socket.timeout:
            raise _Timeout
        finally:
            self.sock.settimeout(None)

    def _read_exact(self, n, deadline, poll):
        buf = bytearray()
        last = time.monotonic()
        while len(buf) < n:
            now = time.monotonic()
            if now >= deadline:
                raise _Timeout
            if poll and now - last > 0.5:
                poll()
                last = now
            r, _, _ = select.select([self.sock], [], [], min(deadline - now, 0.25))
            if not r:
                continue
            chunk = self.sock.recv(min(n - len(buf), 1 << 16))
            if not chunk:
                raise EOFError
            buf += chunk
        return bytes(buf)

    def _recv(self, deadline, poll=None):
        (n,) = struct.unpack('>I', self._read_exact(4, deadline, poll))
        if n > MAX_FRAME:
            raise _Protocol('frame too large')
        try:
            obj = json.loads(self._read_exact(n, deadline, poll).decode('utf-8', 'surrogatepass'))
        except (ValueError, RecursionError, UnicodeDecodeError):
            raise _Protocol('not JSON')
        if not _depth_ok(obj):
            raise _Protocol('nested too deep')
        return obj

    # ----------------------------------------------------------------------------------------------- quota
    MAX_ENTRIES = MAX_ENTRIES

    def _work_files(self):
        """{path: (inode, mtime_ns, size)} of every entry under the work directory (directories too); None past
        MAX_ENTRIES. Symlinks are never followed."""
        out, todo = {}, [self.server.dirs()['work']]
        while todo:
            try:
                it = os.scandir(todo.pop())
            except OSError:
                if self.slot is not None:           # S33: a folder T_a cannot list: no listing (P22 audit A6)
                    return None
                continue
            with it:
                for e in it:
                    if len(out) >= self.MAX_ENTRIES:
                        return None
                    try:
                        st = e.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    out[e.path] = (st.st_ino, st.st_mtime_ns, st.st_size)
                    if e.is_dir(follow_symlinks=False):
                        todo.append(e.path)
        return out

    def _undo_work(self, before, t0_ns):
        """After a quota stop (the process is dead): delete every file the stopped run made or changed and every
        directory it made, so the work directory is back within its quota. Paths are never followed (lstat, no
        symlinks can exist: Landlock refuses making them). If the listing at the start was not taken (too many
        entries), files changed since the run started go. Returns the number of entries removed."""
        root, removed = self.server.dirs()['work'], 0
        for dp, dns, fns in os.walk(root, topdown=False):
            for f in fns:
                p = os.path.join(dp, f)
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                new = (st.st_mtime_ns >= t0_ns - 20_000_000 if before is None
                       else before.get(p) != (st.st_ino, st.st_mtime_ns, st.st_size))
                if new:
                    try:
                        os.unlink(p)
                        removed += 1
                    except OSError:
                        pass
            for d in dns:
                p = os.path.join(dp, d)
                if (p not in before if before is not None else os.lstat(p).st_mtime_ns >= t0_ns - 20_000_000) or \
                        os.path.islink(p):
                    try:
                        os.unlink(p) if os.path.islink(p) else os.rmdir(p)
                        removed += 1
                    except OSError:
                        pass
        return removed

    def _work_size(self):
        return work_size(self.server.dirs()['work'], strict=self.slot is not None)

    # ----------------------------------------------------------------------------------------------- run
    def alive(self):
        return self.proc is not None and self.proc.poll() is None and self.sock is not None

    def _pending(self):
        """True if the child sent bytes while no cell was waiting for them (a frame from outside its cell). An end of
        file (the child exited) is not data."""
        try:
            r, _, _ = select.select([self.sock], [], [], 0)
            return bool(r) and bool(self.sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT))
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return False

    def run(self, code, filename, label, script=False, source=None, argv=()):
        """One cell or script as one server transaction. Returns {'ok', 'out', 'err', 'end', 'abnormal'}."""
        srv = self.server
        srv.begin(label, script=script, client=self.token, source=source)
        done, abnormal = None, None
        # the quota is absolute: a run may not take the directory past it (one that starts over it, which the cleanup
        # below prevents, may not grow); a run stopped for it loses what it wrote or changed
        t0_ns = time.time_ns()
        before = self._work_files() if self.quota else None
        limit = min(max(self.quota, self._work_size()), 1 << 61) if self.quota else 1 << 62

        def poll():
            if self._work_size() > limit:
                raise _Quota
        try:
            deadline = time.monotonic() + self.timeout
            if self._pending():                     # bytes sent between cells: a call from outside any cell
                raise _Protocol('frame outside a cell')
            self._send({'op': 'run', 'code': code, 'filename': filename, 'argv': list(argv)}, deadline)
            while True:
                msg = self._recv(deadline, poll)
                op = msg.get('op') if isinstance(msg, dict) else None
                if op == 'call':
                    reply = srv.handle(msg.get('name'), msg.get('kw'), client=self.token, basis=msg.get('basis'))
                    self._send(reply, deadline)
                elif op == 'done':
                    done = msg
                    if self._pending():             # anything after 'done' was sent from outside the cell
                        abnormal = 'protocol'
                    break
                else:
                    abnormal = 'protocol'
                    break
            if self.quota and self._work_size() > limit:
                abnormal = 'quota'
        except _Timeout:
            abnormal = 'timeout'
        except _Quota:
            abnormal = 'quota'
        except _Protocol:
            abnormal = 'protocol'
        except (EOFError, ConnectionError, OSError):
            abnormal = 'exit'
        except BaseException:
            self.kill()
            srv.end(False, abnormal='exit')
            raise
        if abnormal:
            self.kill()
        if abnormal == 'quota':
            self.work_removed = self._undo_work(before, t0_ns)
        ok = bool(done) and done.get('ok') is True and not abnormal
        end = srv.end(ok, abnormal=abnormal)
        out = done.get('out') if done else ''
        err = done.get('err') if done else ''
        out = out[:MAX_OUT] if isinstance(out, str) else ''
        err = err[:MAX_OUT] if isinstance(err, str) else ''
        if abnormal:
            err = (err + '\n' if err else '') + ABNORMAL[abnormal]
        elif not ok and not err:
            err = 'the cell failed'
        return {'ok': ok, 'out': out, 'err': err, 'end': end, 'abnormal': abnormal}

    def util(self, argv):
        deadline = time.monotonic() + self.timeout
        try:
            self._send({'op': 'util', 'argv': list(argv)}, deadline)
            msg = self._recv(deadline)
            out = msg.get('out') if isinstance(msg, dict) else None
            return out[:MAX_OUT] if isinstance(out, str) else '', True
        except _Timeout:
            return f'{argv[0]}: stopped after {self.timeout:g} s', False
        except (_Protocol, EOFError, OSError):
            return f'{argv[0]}: failed', False
        finally:
            self.kill()

    def kill(self):
        """Kill the agent's process group, then release its socket, token and closer. Fail closed (P22, ruling of
        15 Nov 20:05 and 20:35): a signal the kernel refuses (PermissionError: the process or group is not ours to
        kill) or a process still alive 10 s after SIGKILL is never swallowed. The rest of the cleanup still runs, then
        SandboxError is raised. A process that is already gone (ProcessLookupError) is not an error."""
        p, self.proc = self.proc, None
        refused = []
        if p is not None:
            steps = ((('keeper', p.kill),) if isinstance(p, _SlotProc) else           # S33: only the keeper may
                     (('killpg', lambda: os.killpg(p.pid, signal.SIGKILL)), ('kill', lambda: p.kill())))   # signal it
            for what, target in steps:
                try:
                    target()
                except ProcessLookupError:
                    pass                                      # already gone
                except OSError as e:                          # PermissionError above all
                    refused.append(f'{what}: {type(e).__name__}')
                except Exception as e:                        # S33: the keeper's refusal (KeeperError): not
                    refused.append(f'{what}: {type(e).__name__}')     # confirmed dead
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                refused.append('wait: TimeoutExpired')      # alive 10 s after SIGKILL: not confirmed dead
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        if self.token:
            self.server.detach(self.token)
            self.token = None
        self.server.remove_closer(self.kill)
        if refused:
            raise SandboxError('the agent process could not be killed (' + '; '.join(refused) + '): fail closed')


def run_script(server, code, vpath, label, argv=(), timeout=60.0, bwrap=False):
    c = Child(server, 'script', timeout=timeout, bwrap=bwrap)
    try:
        return c.run(code, vpath, label, script=True, argv=argv)
    finally:
        c.kill()


def run_util(server, argv, timeout=10.0, bwrap=False):
    return Child(server, 'util', timeout=timeout, bwrap=bwrap).util(argv)


if __name__ == '__main__':          # at box start: python -I -B sandbox.py --self-test --box [--bwrap]
    args = sys.argv[1:]
    if '--self-test' not in args:
        sys.exit('usage: python -I -B sandbox.py --self-test [--box] [--bwrap]')
    sys.path.insert(0, PROTO)
    bwrap, rep = '--bwrap' in args, None
    try:
        rep = box_self_test(bwrap=bwrap)
        if '--box' in args:             # the box start script says this is a rented box: the runner's check (S66)
            require_box(rep)
    except SandboxError as e:           # a failed self-test still prints its report (the lock path included)
        kept = _BOX.get('bwrap' if bwrap else 'landlock+seccomp')
        print(json.dumps(dict(rep or kept or {}, ok=False, error=str(e)), indent=1, default=str))
        sys.exit(1)
    print(json.dumps(rep, indent=1))
