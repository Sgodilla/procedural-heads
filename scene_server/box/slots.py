"""The trusted side's keeper client (PREREG_P22 draft 1 section 3.3; Q1 and its musts).

A keeper runs as its slot's uid E_i, so it is inside that slot's trust domain: an agent that escaped its own process
could take its keeper over (threat T12). The trusted side (uid T_a) therefore treats every reply as untrusted input:

  size and shape   keeper_proto: one record <= 64 KiB, a JSON object, exact keys and types, exactly the expected
                   number of fds (cut records and extra fds are refused and closed)
  passed fds       spawn returns two fds and both are checked before use: an AF_UNIX SOCK_STREAM socket whose peer
                   credentials are the keeper's uid, and a pidfd (its /proc/self/fdinfo names a Pid) for the pid the
                   reply gives, whose /proc status shows every Uid field equal to the slot's uid
  kills            confirmed through the pidfd (readable when the process has exited), never on the keeper's word
  any failure      KeeperError; the caller retires the slot (its lock stays held, no new episode uses it)

So a subverted keeper can make its own slot fail, and nothing more: it cannot hand the trusted side another slot's
socket, an IP socket, a file, a process of another uid, or a reply the trusted side would act on unchecked.
"""
import json
import os
import select
import socket
import stat

import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
if SS not in sys.path:
    sys.path.append(SS)
import keeper_proto as KP  # noqa: E402
import policy  # noqa: E402
import wire  # noqa: E402  (scene_server/wire.py: peer_uid, checked by m0_peer_test's static scan)

HELLO = {'ok': bool, 'slot': int, 'uid': int, 'gid': int, 'pid': int, 'version': str, 'landlock': dict}
SPAWNED = {'ok': bool, 'pid': int}
KILLED = {'ok': bool, 'pid': int}
ENDED = {'ok': bool, 'killed': int, 'removed': int, 'left': int}
SESSION = {'ok': bool}


class KeeperError(Exception):
    pass


def _status_uids(pid):
    try:
        with open(f'/proc/{pid}/status') as f:
            for line in f:
                if line.startswith('Uid:'):
                    return [int(x) for x in line.split()[1:]]
    except (OSError, ValueError):
        return None
    return None


def pidfd_pid(fd):
    """The pid a pidfd refers to (fdinfo 'Pid:'), or None if fd is not a pidfd."""
    try:
        if os.readlink(f'/proc/self/fd/{fd}') != 'anon_inode:[pidfd]':
            return None
        with open(f'/proc/self/fdinfo/{fd}') as f:
            for line in f:
                if line.startswith('Pid:'):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def check_agent_socket(fd, keeper_uid):
    """fd must be an AF_UNIX SOCK_STREAM socket made by the keeper (SO_PEERCRED uid = the keeper's uid)."""
    st = os.fstat(fd)
    if not stat.S_ISSOCK(st.st_mode):
        raise KeeperError('the agent endpoint is not a socket')
    s = socket.socket(fileno=os.dup(fd))
    try:
        if s.family != socket.AF_UNIX or s.type != socket.SOCK_STREAM:
            raise KeeperError('the agent endpoint is not an AF_UNIX stream socket')
        uid = wire.peer_uid(s)
        if uid is None or uid != keeper_uid:
            raise KeeperError('the agent endpoint was not made by this slot')
    finally:
        s.close()


class Keeper:
    """One slot's keeper, seen from T_a. chan: the SEQPACKET socket start_box.py passed to the runner."""

    def __init__(self, chan, slot, uid, gid, timeout=30.0, sessions=None, lock_path=None, forbid=(),
                 other_slot=None, min_filters=2, agent_dir=None):
        self.chan, self.slot, self.uid, self.gid, self.timeout = chan, slot, uid, gid, timeout
        self.sessions, self.lock_path, self.other_slot = sessions, lock_path, other_slot   # what sandbox.py reads
        self.forbid, self.min_filters = tuple(forbid), min_filters                          # (S33 mode)
        self.agent_dir = agent_dir
        self.retired = False

    def _ask(self, chan, msg, schema, nfds=0, send_fds=()):
        if self.retired:
            raise KeeperError(f'slot {self.slot} is retired')
        try:
            KP.send(chan, msg, send_fds)
            obj, fds = KP.recv(chan, nfds=nfds, timeout=self.timeout)
            KP.check(obj, schema)
        except (KP.ProtoError, OSError, EOFError, ValueError) as e:
            self.retired = True
            raise KeeperError(f'slot {self.slot}: a bad keeper reply ({type(e).__name__}: {str(e)[:120]})') from None
        if obj['ok'] is not True:
            for fd in fds:
                os.close(fd)
            self.retired = True
            raise KeeperError(f'slot {self.slot}: the keeper refused {msg.get("op")}')
        return obj, fds

    def hello(self):
        obj, _ = self._ask(self.chan, {'op': 'hello'}, HELLO)
        if (obj['slot'], obj['uid'], obj['gid']) != (self.slot, self.uid, self.gid) or \
                _status_uids(obj['pid']) != [self.uid] * 4:
            self.retired = True
            raise KeeperError(f'slot {self.slot}: the keeper is not who it should be')
        if policy.keeper_landlock_problems(obj['landlock'], obj['landlock'].get('abi')):     # T12 must: start_box
            self.retired = True                                       # checked the host's ABI; this is the claim
            raise KeeperError(f'slot {self.slot}: the keeper reports no Landlock domain')
        return obj

    def session(self):
        _, fds = self._ask(self.chan, {'op': 'session'}, SESSION, nfds=1)
        fd = fds[0]
        try:
            s = socket.socket(fileno=fd)
        except OSError:
            os.close(fd)
            self.retired = True
            raise KeeperError(f'slot {self.slot}: the session fd is not a socket') from None
        if s.family != socket.AF_UNIX or s.type != socket.SOCK_SEQPACKET:
            s.close()
            self.retired = True
            raise KeeperError(f'slot {self.slot}: the session fd is not a SEQPACKET Unix socket')
        return Session(self, s)


class Session:
    """One episode's channel to its slot's keeper. sandbox.Child (S33 mode) uses spawn, exited and kill, and reads the
    slot's identity and paths from the attributes below (the keeper's, set by the runner from start.json)."""
    def __init__(self, keeper, sock):
        self.k, self.sock = keeper, sock
        self.pids = {}                               # pid -> pidfd
        self.dead = set()                            # pids whose death the pidfd confirmed (kill or end)
        for a in ('slot', 'uid', 'gid', 'sessions', 'lock_path', 'forbid', 'other_slot', 'min_filters', 'agent_dir'):
            setattr(self, a, getattr(keeper, a))

    def spawn(self, work, mode, err_fd):
        k = self.k
        obj, fds = k._ask(self.sock, {'op': 'spawn', 'work': work, 'mode': mode}, SPAWNED, nfds=2,
                          send_fds=(err_fd,))
        sock_fd, pidfd = fds
        try:
            check_agent_socket(sock_fd, k.uid)
            if pidfd_pid(pidfd) != obj['pid'] or obj['pid'] <= 1:
                raise KeeperError('the pidfd does not name the reported pid')
            if _status_uids(obj['pid']) != [k.uid] * 4:
                raise KeeperError("the agent process does not run as the slot's uid")
        except (KeeperError, OSError) as e:
            for fd in fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            k.retired = True
            raise KeeperError(f'slot {k.slot}: {e}') from None
        self.pids[obj['pid']] = pidfd
        return obj['pid'], socket.socket(fileno=sock_fd), pidfd

    def exited(self, pid, timeout=0.0):
        fd = self.pids.get(pid)
        if fd is None:
            return True
        r, _, _ = select.select([fd], [], [], timeout)
        return bool(r)

    def kill(self, pid, confirm_s=10.0):
        k = self.k
        if pid in self.dead:                         # already confirmed dead (end ran first: the runner's order)
            return
        if pid not in self.pids:
            raise KeeperError(f'slot {k.slot}: pid {pid} is not one of this session')
        k._ask(self.sock, {'op': 'kill', 'pid': pid}, KILLED)
        if not self.exited(pid, confirm_s):
            k.retired = True
            raise KeeperError(f'slot {k.slot}: the keeper said the process was killed, the pidfd says not')
        os.close(self.pids.pop(pid))
        self.dead.add(pid)

    def end(self, confirm_s=10.0):
        k = self.k
        obj, _ = k._ask(self.sock, {'op': 'end'}, ENDED)
        alive = [p for p in self.pids if not self.exited(p, confirm_s)]
        self.dead |= set(self.pids) - set(alive)
        for fd in self.pids.values():
            os.close(fd)
        self.pids.clear()
        self.sock.close()
        if alive or obj['left'] != 0:
            k.retired = True
            raise KeeperError(f'slot {k.slot}: the end left {len(alive)} process(es) and {obj["left"]} entries')
        return obj


# ------------------------------------------------------------------------------------- the episode process's start
T_A, T_H = 61000, 61001                              # policy.py's trusted uids (never an agent's; lockdown forbids)


def attach_session(fd, slot, start_json):
    """The episode process's side of R-1: the runner got a session from slot's keeper (Keeper.session) and
    passed its fd; the slot's identity and paths come from start.json (start_box.py's, root-owned and not writable by
    group or other). Returns a Session for sandbox.Child (server.slot_session), or raises KeeperError."""
    try:
        sfd = os.open(start_json, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            st = os.fstat(sfd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022:
                raise KeeperError('start.json is not a root-owned file closed to writers')
            with os.fdopen(os.dup(sfd), 'rb') as f:
                start = json.loads(f.read(1 << 20))
        finally:
            os.close(sfd)
        row = next(r for r in start['slot_table'] if r['slot'] == slot)
        k = Keeper(None, slot, row['uid'], row['gid'], sessions=start['sessions'][slot],
                   lock_path=start['locks'][slot], forbid=(T_A, T_H), agent_dir=start['agent'])
    except (OSError, ValueError, KeyError, IndexError, TypeError, StopIteration) as e:
        raise KeeperError(f'slot {slot}: no usable start.json ({type(e).__name__})') from None
    try:
        s = socket.socket(fileno=fd)
    except OSError:
        raise KeeperError(f'slot {slot}: the session fd is not a socket') from None
    if s.family != socket.AF_UNIX or s.type != socket.SOCK_SEQPACKET:
        s.close()
        raise KeeperError(f'slot {slot}: the session fd is not a SEQPACKET Unix socket')
    return Session(k, s)


def private_tmp(env):
    """S33 (T12 must): T_a's own files stay its own. The umask gains 027 (nothing T_a makes is
    group-writable or readable by others), and TMPDIR must be an absolute folder, not a link, owned by this uid with
    no group or other access (start_box.py gives the runner /var/chargen/serve, T_a 0700); tempfile uses it from here
    on, never a shared /tmp a keeper can reach. Returns the folder; raises SystemExit otherwise."""
    import tempfile
    os.umask(os.umask(0o027) | 0o027)
    t = env.get('TMPDIR')
    try:
        st = os.lstat(t) if isinstance(t, str) and os.path.isabs(t) else None
    except OSError:
        st = None
    if st is None or not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
        raise SystemExit('episode: S33 mode needs TMPDIR to be a private folder of this uid (0700): refused')
    tempfile.tempdir = t
    return t


def episode_start(env):
    """Called first by scene_server/episode.py (Q1 and Q3): PR_SET_DUMPABLE 0 (no other
    process of this uid may read this one's memory or environment), then the floor's fd scan (an inherited socket that
    is not AF_UNIX refuses the episode: SystemExit), then in S33 mode (CHARGEN_S33 set) private_tmp (umask 027, a
    private TMPDIR) and the slot's keeper session from CHARGEN_SLOT_SESSION_FD, CHARGEN_SLOT and CHARGEN_START_JSON.
    Returns the Session, or None off S33."""
    import ctypes
    import trusted_exec
    ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0)           # PR_SET_DUMPABLE 0
    bad = trusted_exec.inet_fds()
    if bad:
        raise SystemExit(f'episode: {len(bad)} inherited non-Unix socket(s) (fds {[f for f, _ in bad]}): refused '
                         f'(W-5 floor, Q3)')
    v = env.get('CHARGEN_S33')
    if v is None or v in ('', '0'):
        return None
    private_tmp(env)
    try:
        return attach_session(int(env['CHARGEN_SLOT_SESSION_FD']), int(env['CHARGEN_SLOT']),
                              env['CHARGEN_START_JSON'])
    except (KeyError, ValueError) as e:
        raise SystemExit(f'episode: S33 mode without a slot session ({type(e).__name__}): refused') from None
