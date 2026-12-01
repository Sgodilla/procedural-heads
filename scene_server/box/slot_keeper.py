"""One slot's keeper (PREREG_P22 draft 1 section 3.3). Runs as the slot's uid E_i for the
box's life, started by start_box.py through drop.drop with the floor (trusted_exec) applied, PR_SET_DUMPABLE 0 and an
empty environment. Standard library only; it runs no agent code and reads no path from an agent.

    python -I -B slot_keeper.py --slot I --fd N --slot-base DIR --serve-uid T_A --child PATH

The channel (fd N) is a SEQPACKET socket inherited from start_box.py; only the runner holds the other end. Ops:
  hello                          -> slot, uid, gid, pid, version
  session                        -> a new SEQPACKET socket (one fd): one episode's session; one at a time
on a session socket:
  spawn {work, mode} + stderr fd -> pid, plus two fds: the harness end of the agent's socketpair and a pidfd
  kill {pid}                     -> the agent process group killed and reaped
  end                            -> every agent process of the session killed, every other process of this uid killed
                                    (a /proc scan), the session's work directories emptied; counts back
Anything else, a work path outside this slot's sessions folder, a link, or a folder not owned by T_a and this slot's
group is refused ({'ok': false}). The trusted side checks every reply (slots.py): this process is in its slot's trust
domain, never in the trusted side's.

Before it serves anything the keeper puts itself in its own Landlock domain (T12 must, keeper_rules): the
Python install and system libraries to read and execute, the agent tree to read, /proc (the end sweep; a new agent's
oom_score_adj), /dev/null, and its slot's sessions folder to read and write, with no symlink, fifo, socket or device
node and no link or rename across folders. /tmp, /dev/shm, /etc, /var/chargen/serve and other slots are closed; from
ABI 4 TCP is closed, from ABI 6 abstract Unix sockets and signals are scoped to its own domain. Every agent inherits
the domain under its own. A host without Landlock is refused (exit 2). hello reports the domain; T_a checks it.
"""
import argparse
import ctypes
import os
import resource
import shutil
import signal
import socket
import stat
import struct
import sys
import sysconfig

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:                            # run with -I: its own folder (the agent tree) is not on the path
    sys.path.insert(0, HERE)
_LD = HERE if os.path.isfile(os.path.join(HERE, 'lockdown.py')) else \
    os.path.join(os.path.dirname(os.path.dirname(HERE)), 'design', 'primitives', 'proto')  # the agent tree holds both
if _LD not in sys.path:
    sys.path.insert(1, _LD)
import keeper_proto as KP  # noqa: E402
import lockdown as LD  # noqa: E402

VERSION = 'slot_keeper_p22_v1'
MODES = ('kernel', 'script', 'util')
NPROC = 8
_libc = ctypes.CDLL(None, use_errno=True)


def env_for(work):
    """The agent's environment (proto/sandbox.py env_for, kept equal by test): no value from any request."""
    env = {'PATH': '/usr/bin:/bin', 'HOME': work, 'TMPDIR': work, 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8', 'TZ': 'UTC',
           'PYTHONDONTWRITEBYTECODE': '1'}
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[k] = '1'
    return env


RO_X = LD.READ | LD.FS_EXECUTE
PROC = LD.READ | LD.FS_WRITE_FILE
DEVNULL = LD.FS_READ_FILE | LD.FS_WRITE_FILE


def keeper_rules(sessions, agent):
    """(path, rights) of the keeper's Landlock domain (T12 must). sessions: this slot's sessions folder;
    agent: the agent tree. REFER is never granted, so nothing is linked or renamed across folders."""
    agent = os.path.realpath(agent)
    ro_x = {sys.prefix, sys.base_prefix, os.path.realpath(sys.base_prefix), '/usr/lib', '/lib', '/usr/lib64', '/lib64'}
    paths = sysconfig.get_paths()
    ro_x |= {paths[k] for k in ('stdlib', 'platstdlib', 'purelib', 'platlib')}
    ro_x |= {p for p in sys.path if p and os.path.isdir(p)}
    ro_x -= {agent, HERE}                               # the agent tree: read, never execute
    rules = [(p, RO_X) for p in sorted(ro_x)]
    rules += [(os.path.realpath(sys.executable), RO_X), (agent, LD.READ), (HERE, LD.READ),
              ('/etc/ld.so.cache', LD.FS_READ_FILE), ('/proc', PROC), (os.devnull, DEVNULL), (sessions, LD.WRITE)]
    return rules


def restrict(rules, need):
    """Put this process in a new Landlock domain: every filesystem right of the host's ABI handled, only rules
    granted; TCP bind and connect handled (ABI 4); abstract Unix sockets and signals scoped (ABI 6). A path in need
    that is missing refuses; other missing paths are skipped. Returns {'abi', 'fs', 'net', 'scoped', 'rules'}. Raises
    LD.LockdownError (or OSError)."""
    abi = LD.landlock_abi()
    if abi < 1:
        raise LD.LockdownError('Landlock is not available on this host')
    fs = (1 << 13) - 1
    if abi >= 2:
        fs |= LD.FS_REFER
    if abi >= 3:
        fs |= LD.FS_TRUNCATE
    if abi >= 5:
        fs |= LD.FS_IOCTL_DEV
    net = (LD.NET_BIND_TCP | LD.NET_CONNECT_TCP) if abi >= 4 else 0
    scoped = (LD.SCOPE_ABSTRACT_UNIX | LD.SCOPE_SIGNAL) if abi >= 6 else 0
    size = 24 if abi >= 6 else (16 if abi >= 4 else 8)
    attr = ctypes.create_string_buffer(struct.pack('<QQQ', fs, net, scoped)[:size], size)
    rfd = LD.libc.syscall(LD.NR_LANDLOCK_CREATE, attr, ctypes.c_size_t(size), ctypes.c_uint32(0))
    if rfd < 0:
        raise LD.LockdownError(f'landlock_create_ruleset failed (errno {ctypes.get_errno()})')
    n = 0
    try:
        for path, rights in rules:
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except FileNotFoundError:
                if path in need:
                    raise LD.LockdownError(f'a needed path is missing: {path}') from None
                continue
            try:
                allowed = rights & fs
                if not stat.S_ISDIR(os.fstat(fd).st_mode):
                    allowed &= LD.FILE_RIGHTS
                buf = ctypes.create_string_buffer(struct.pack('<Qi', allowed, fd), 12)
                if LD.libc.syscall(LD.NR_LANDLOCK_ADD_RULE, ctypes.c_int(rfd), ctypes.c_int(1), buf,
                                   ctypes.c_uint32(0)) < 0:
                    raise LD.LockdownError(f'landlock_add_rule failed (errno {ctypes.get_errno()})')
                n += 1
            finally:
                os.close(fd)
        if LD.libc.prctl(LD.PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise LD.LockdownError('no_new_privs refused')
        if LD.libc.syscall(LD.NR_LANDLOCK_RESTRICT, ctypes.c_int(rfd), ctypes.c_uint32(0)) < 0:
            raise LD.LockdownError(f'landlock_restrict_self failed (errno {ctypes.get_errno()})')
    finally:
        os.close(rfd)
    return {'abi': abi, 'fs': fs, 'net': net, 'scoped': scoped, 'rules': n}


class Keeper:
    def __init__(self, slot, chan, base, serve_uid, child, landlock=None):
        self.slot, self.chan, self.base, self.serve_uid, self.child = slot, chan, base, serve_uid, child
        self.landlock = landlock                      # restrict()'s report, for hello
        self.uid, self.gid = os.getuid(), os.getgid()
        self.session = None
        self.kids = {}                                 # pid -> pidfd
        self.works = set()

    # ---- checks
    def work_ok(self, work):
        sessions = os.path.join(self.base, 'sessions') + os.sep
        if not isinstance(work, str) or not work.startswith(sessions) or os.path.realpath(work) != work:
            return False
        try:
            st = os.lstat(work)
        except OSError:
            return False
        return stat.S_ISDIR(st.st_mode) and st.st_uid == self.serve_uid and st.st_gid == self.gid

    # ---- ops
    def op_spawn(self, msg, fds):
        work, mode = msg.get('work'), msg.get('mode')
        if set(msg) != {'op', 'work', 'mode'} or mode not in MODES or not self.work_ok(work) or len(fds) != 1:
            return {'ok': False}, []
        err = fds[0]
        if not stat.S_ISREG(os.fstat(err).st_mode):
            return {'ok': False}, []
        mine, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        pid = os.fork()
        if pid == 0:                                   # the agent process, before exec
            try:
                os.setsid()
                _libc.prctl(4, 1, 0, 0, 0)               # PR_SET_DUMPABLE 1: a non-dumpable process's /proc/self
                fd = os.open('/proc/self/oom_score_adj', os.O_WRONLY)  # files belong to root; exec resets it and
                os.write(fd, b'1000')                    # lockdown.apply sets 0 again before any agent code
                os.close(fd)                             # (no O_TRUNC: the domain grants /proc no truncate)
                os.nice(19 - os.nice(0))
                resource.setrlimit(resource.RLIMIT_NPROC, (NPROC, NPROC))
                devnull = os.open(os.devnull, os.O_RDWR)
                os.dup2(devnull, 0)
                os.dup2(devnull, 1)
                os.dup2(err, 2)
                fd = theirs.fileno()
                os.closerange(3, fd)
                os.closerange(fd + 1, 1 << 16)
                os.set_inheritable(fd, True)
                os.chdir(work)
                os.execve(sys.executable, [sys.executable, '-I', '-B', self.child, str(fd)], env_for(work))
            except BaseException as e:                   # to the episode's .err file (fd 2 by now), then exit
                try:
                    os.write(2, f'slot_keeper: the spawn failed: {type(e).__name__}: {e}'[:300].encode() + b'\n')
                except OSError:
                    pass
            finally:
                os._exit(127)
        theirs.close()
        os.close(err)
        pidfd = os.pidfd_open(pid)
        self.kids[pid] = os.dup(pidfd)
        self.works.add(work)
        out = [mine.detach(), pidfd]
        return {'ok': True, 'pid': pid}, out

    def _kill_reap(self, pid):
        """Kill through the pidfd (never a bare pid that could have been reused: ruling of 15 Nov 20:35), then the
        group. The child is never reaped before this point, so its pid and group id cannot be reused yet."""
        fd = self.kids.get(pid)
        if fd is not None:
            try:
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass
        fd = self.kids.pop(pid, None)
        if fd is not None:
            os.close(fd)

    def op_kill(self, msg):
        pid = msg.get('pid')
        if set(msg) != {'op', 'pid'} or pid not in self.kids:
            return {'ok': False}
        self._kill_reap(pid)
        return {'ok': True, 'pid': pid}

    def op_end(self, msg):
        if set(msg) != {'op'}:
            return {'ok': False}
        killed = 0
        for pid in list(self.kids):
            self._kill_reap(pid)
            killed += 1
        me = os.getpid()
        for name in os.listdir('/proc'):                # every other process of this uid: a fork that escaped
            if not name.isdigit() or int(name) == me:
                continue
            try:
                pfd = os.pidfd_open(int(name))          # pin the process first: a pidfd, never a bare pid
            except OSError:
                continue
            try:
                with open(f'/proc/{name}/status') as f:
                    uids = next((ln.split()[1:] for ln in f if ln.startswith('Uid:')), None)
                if uids and int(uids[0]) == self.uid:
                    signal.pidfd_send_signal(pfd, signal.SIGKILL)
                    killed += 1
            except (OSError, ValueError):
                pass
            finally:
                os.close(pfd)
        removed = left = 0
        for work in sorted(self.works):
            removed += self._wipe(work)
            try:
                left += len(os.listdir(work))
            except FileNotFoundError:
                pass                                    # T_a removed it: nothing left
            except OSError:
                left += 1
        self.works.clear()
        return {'ok': True, 'killed': killed, 'removed': removed, 'left': left}

    def _wipe(self, work):
        """Empty work (it stays: T_a owns it). Agent-made folders may be 0000: open them up as their owner first."""
        n = 0
        if not self.work_ok(work):
            return 0
        for name in os.listdir(work):
            p = os.path.join(work, name)

            def fix(fn, path, exc):
                try:
                    st = os.lstat(path)
                    if stat.S_ISDIR(st.st_mode) and st.st_uid == self.uid:
                        os.chmod(path, 0o700)
                        fn(path)
                except OSError:
                    pass
            try:
                st = os.lstat(p)
                if stat.S_ISDIR(st.st_mode):
                    if st.st_uid == self.uid:
                        os.chmod(p, 0o700)
                    shutil.rmtree(p, onexc=fix)
                else:
                    os.unlink(p)
                n += 1
            except OSError:
                continue
        return n

    # ---- loops
    def serve_session(self, sock):
        while True:
            try:
                msg, fds = KP.recv(sock, nfds=None)
            except (EOFError, OSError):
                break
            except KP.ProtoError:
                KP.send(sock, {'ok': False})
                continue
            op = msg.get('op')
            out = []
            if op == 'spawn':
                rep, out = self.op_spawn(msg, fds)
            else:
                for fd in fds:
                    os.close(fd)
                rep = self.op_kill(msg) if op == 'kill' else self.op_end(msg) if op == 'end' else {'ok': False}
            KP.send(sock, rep, out)
            for fd in out:
                os.close(fd)
            if op == 'end' and rep.get('ok'):
                break
        sock.close()

    def run(self):
        while True:
            try:
                msg, fds = KP.recv(self.chan, nfds=0)
            except EOFError:
                return 0
            except KP.ProtoError:
                KP.send(self.chan, {'ok': False})
                continue
            op = msg.get('op')
            if op == 'hello' and set(msg) == {'op'}:
                KP.send(self.chan, {'ok': True, 'slot': self.slot, 'uid': self.uid, 'gid': self.gid,
                                    'pid': os.getpid(), 'version': VERSION, 'landlock': self.landlock})
            elif op == 'session' and set(msg) == {'op'}:
                mine, theirs = KP.pair()
                KP.send(self.chan, {'ok': True}, [theirs.fileno()])
                theirs.close()
                self.serve_session(mine)                 # one session at a time: the channel waits
            else:
                KP.send(self.chan, {'ok': False})


def main(argv=None):
    ap = argparse.ArgumentParser(prog='slot_keeper.py')
    ap.add_argument('--slot', type=int, required=True)
    ap.add_argument('--fd', type=int, required=True)
    ap.add_argument('--slot-base', required=True)
    ap.add_argument('--serve-uid', type=int, required=True)
    ap.add_argument('--child', required=True)
    a = ap.parse_args(argv)
    _libc.prctl(4, 0, 0, 0, 0)                           # PR_SET_DUMPABLE 0 (the Q1 must)
    if os.getuid() == 0 or os.getuid() == a.serve_uid:
        print('slot_keeper: refused to run as root or as the trusted uid', file=sys.stderr)
        return 2
    chan = socket.socket(fileno=a.fd)
    if chan.family != socket.AF_UNIX or chan.type != socket.SOCK_SEQPACKET:
        return 2
    base = os.path.realpath(a.slot_base)
    sessions, agent = os.path.join(base, 'sessions'), os.path.dirname(os.path.realpath(a.child))
    try:
        ll = restrict(keeper_rules(sessions, agent), need={sessions, agent})
    except (LD.LockdownError, OSError) as e:
        print(f'slot_keeper: no Landlock domain ({type(e).__name__}: {str(e)[:200]}): refused', file=sys.stderr)
        return 2
    return Keeper(a.slot, chan, base, a.serve_uid, a.child, landlock=ll).run()


if __name__ == '__main__':
    sys.exit(main())
