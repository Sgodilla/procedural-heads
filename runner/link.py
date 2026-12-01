"""SceneLink: the runner's side of one episode process (BUILD_PLAN 1.7, M4 exit 4, SPEC S30/S35).

One link starts exactly one fresh scene-server episode process (runner/scene_proc.py, which hosts
scene_server/episode.py's Episode and its own fresh scene worker), connects to its control socket in a new 0700
directory, and stops it at close. Nothing is ever reused (M4 exit 4, "No worker is ever reused"; S30, "one fresh
scene-server process per episode"):
  - start() runs once per link; a second start() raises;
  - the peer on the control socket must be the very process this link started (SO_PEERCRED pid == Popen pid) and our
    own uid;
  - every process a link starts is identified by (pid, start time from /proc/<pid>/stat), and an identity seen before
    in this runner process is refused (a pid alone may come back after wrap-around; with its start time it cannot);
  - close() asks the process to end and waits for it to exit; a process that has not exited is stopped (its own
    process group, which this link created), the stop is recorded, and close raises LinkError after the clean-up
    (P22's rule: a refused or forced stop is never silent). An error reply to 'close' (Episode.close raised) is a
    close problem too. The process is left unreaped (a zombie) until close() has dealt with its group, so the group's
    id (the process's pid) is still this link's whenever it is signalled: a process left in the group after the
    process exits is stopped (SIGTERM, then SIGKILL, to the group) and reported. Nothing outside this group is ever
    signalled: the scene worker (its own session) is only watched, by the runner (episode.py).

Errors: LinkError is the infrastructure's (the wire, a process that died, a timeout, a forced stop); RemoteError is an
exception raised inside a control op in the episode process (an unknown op, a bad argument). Neither is ever a model
error. A refused primitive call is not an exception: it comes back inside the op's reply, as the server says it.
The wire module is scene_server/wire.py, loaded by path (scene_server/ never goes on this process's sys.path: it holds
an episode.py of its own).
"""
import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENE_SERVER = os.path.join(ROOT, 'scene_server')
SCENE_PROC = os.path.join(HERE, 'scene_proc.py')
SOCKET_NAME = 'control.sock'           # scene_server/episode.py Episode.serve's name
START_TIMEOUT_S = 900.0                # the episode process's start: its worker, the template, the face data
OP_TIMEOUT_S = 900.0                   # one control op: a 120 s cell, or a submit with its rebuild pair
CLOSE_TIMEOUT_S = 120.0                # the process's own close: its kernel, its worker, its session folders
MAX_SOCK_PATH = 107                     # AF_UNIX sun_path: 108 bytes with the terminating NUL (Linux)
GROUP_GRACE_S = 5.0                    # after the process exits: how long a process left in its group may take to go


def _load_wire():
    name = 'runner_scene_wire'
    m = sys.modules.get(name)
    if m is None:
        spec = importlib.util.spec_from_file_location(name, os.path.join(SCENE_SERVER, 'wire.py'))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return m


wire = _load_wire()


class LinkError(RuntimeError):
    """The infrastructure failed (wire, process, timeout, forced stop): never the model's error."""


class RemoteError(RuntimeError):
    """A control op raised inside the episode process (its message is the process's)."""


def _stat(pid):
    """/proc/<pid>/stat's fields after the command name (state is [0], pgrp [2], start time [19]), or None."""
    try:
        with open(f'/proc/{int(pid)}/stat', 'rb') as f:
            s = f.read().decode('ascii', 'replace')
    except OSError:
        return None
    return s[s.rfind(')') + 2:].split()


def proc_start_time(pid):
    """Field 22 of /proc/<pid>/stat (start time in clock ticks since boot), or None when the process is gone."""
    rest = _stat(pid)
    try:
        return int(rest[19])
    except (TypeError, IndexError, ValueError):
        return None


def proc_gone(ident):
    """True when the process (pid, /proc start time) no longer runs: no /proc entry, another start time (the pid was
    reused), or a zombie or dead state (Z/X: it has exited and only waits to be reaped by its parent; P24a's final
    check NIT: wait_gone counted a zombie as alive). It only looks."""
    rest = _stat(ident[0])
    try:
        st, start = rest[0], int(rest[19])
    except (TypeError, IndexError, ValueError):
        return True
    return start != ident[1] or st in ('Z', 'X')


def group_members(pgid, exclude=()):
    """The live (not zombie) processes in process group pgid, from /proc (it only looks)."""
    out = []
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) in exclude:
            continue
        rest = _stat(d)
        if rest and len(rest) > 2 and rest[2] == str(pgid) and rest[0] not in ('Z', 'X'):
            out.append(int(d))
    return out


class SceneLink:
    """One episode process. args: the entry's arguments after --ctl (template, refs file, budget, ...)."""

    _seen = set()                      # (pid, start time) of every process a link started in this runner process
    _seen_lock = threading.Lock()

    def __init__(self, args, entry=SCENE_PROC, python=None, env=None, base_dir=None, start_timeout=START_TIMEOUT_S,
                 op_timeout=OP_TIMEOUT_S, close_timeout=CLOSE_TIMEOUT_S, clock=None):
        self.args, self.entry = [str(a) for a in args], entry
        self.python = python or sys.executable
        self.env = dict(os.environ if env is None else env)
        self.base_dir = base_dir
        self.start_timeout, self.op_timeout, self.close_timeout = start_timeout, op_timeout, close_timeout
        self.clock = clock or time.monotonic
        self.proc = self.conn = self.ctl = None
        self.identity = None
        self.started = self.closed = False
        self.failed = None             # the first LinkError's text: the episode cannot go on
        self.n = 0
        self.stopped_by_force = False
        self.exit_code = None
        self.close_reply = None        # the 'close' op's reply value (scene_proc adds the post-close infra_faults)
        self.log_tail = ''
        self.start_s = None

    # ------------------------------------------------------------------------------------------------ start
    def start(self):
        if self.started:
            raise LinkError('SceneLink.start(): a link starts one episode process, once (M4 exit 4: no process or '
                            'worker is ever reused)')
        self.started = True
        t0 = self.clock()
        base = self.base_dir or self.env.get('CHARGEN_SESSION_BASE') or None
        if base:
            os.makedirs(base, exist_ok=True)
        self.ctl = tempfile.mkdtemp(prefix='cgr-ctl-', dir=base)
        os.chmod(self.ctl, 0o700)
        sock = os.path.join(self.ctl, SOCKET_NAME)
        if len(os.fsencode(sock)) > MAX_SOCK_PATH:
            shutil.rmtree(self.ctl, ignore_errors=True)
            raise LinkError(f'the control socket path is {len(os.fsencode(sock))} bytes, over AF_UNIX\'s '
                            f'{MAX_SOCK_PATH}: use a shorter base folder ({base})')
        log_path = os.path.join(self.ctl, 'episode.log')
        cmd = [self.python, '-I', '-B', self.entry, '--ctl', self.ctl] + self.args
        logf = open(log_path, 'ab')
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                                         env=self.env, start_new_session=True, cwd=self.ctl)
        except BaseException:
            shutil.rmtree(self.ctl, ignore_errors=True)
            raise
        finally:
            logf.close()
        try:
            self._connect(os.path.join(self.ctl, SOCKET_NAME))
        except BaseException as e:
            self._fail(e)
            self._stop_process()
            self._cleanup()
            raise LinkError(f'the episode process did not start: {str(e)[:300]}; log: {self.log_tail[-600:]}') from e
        self.start_s = self.clock() - t0
        return self

    def _connect(self, path):
        t_end = time.monotonic() + self.start_timeout
        while True:
            if self._state() != 'running':
                self._reap()
                raise LinkError(f'the episode process exited with {self.proc.returncode} before it listened')
            if os.path.exists(path):
                break
            if time.monotonic() > t_end:
                raise LinkError(f'no control socket after {self.start_timeout:.0f} s')
            time.sleep(0.05)
        s = wire.connect_unix(path, timeout=30.0)
        pid = wire.peer_pid(s)                   # P22 NIT 5: one value per assignment, each followed at once
        if pid is None or pid != self.proc.pid:  # by its own refusing check (m0_peer_test's canonical form)
            s.close()
            raise LinkError(f'the control peer is pid {pid}, not the process this link started ({self.proc.pid})')
        uid = wire.peer_uid(s)
        if uid is None or uid != os.getuid():
            s.close()
            raise LinkError(f'the control peer uid {uid} is not ours')
        ident = (pid, proc_start_time(pid))
        if ident[1] is None:
            s.close()
            raise LinkError(f'the episode process {pid} has no start time in /proc')
        try:
            SceneLink._register(ident)
        except LinkError:
            s.close()
            raise
        self.identity = ident
        self.conn = wire.Conn(s)

    @classmethod
    def _register(cls, ident):
        """(pid, start time) of a new episode process: refused if any link in this runner process saw it before."""
        with cls._seen_lock:
            if ident in cls._seen:
                raise LinkError(f'episode process {ident} was started before in this runner (M4 exit 4)')
            cls._seen.add(ident)

    # ------------------------------------------------------------------------------------------------ ops
    def call(self, op, timeout=None, **kw):
        """One control op: its reply's 'ok' value. RemoteError when the op raised in the process; LinkError when the
        link is down or fails (and from then on for every op)."""
        if not self.started or self.closed:
            raise LinkError(f'{op}: the link is {"closed" if self.closed else "not started"}')
        if self.failed:
            raise LinkError(f'{op}: the link failed earlier ({self.failed[:200]})')
        self.n += 1
        msg = dict(kw, op=op, id=self.n)
        try:
            self.conn.send(msg, timeout=timeout or self.op_timeout)
            rep, _ = self.conn.recv(timeout=timeout or self.op_timeout)
        except (wire.WireError, OSError, EOFError) as e:
            self._fail(e)
            raise LinkError(f'{op}: the control link failed ({type(e).__name__}: {str(e)[:200]})') from e
        if rep.get('id') != self.n:
            self._fail(f'reply id {rep.get("id")!r} for request {self.n}')
            raise LinkError(f'{op}: the reply is for request {rep.get("id")!r}, not {self.n}')
        if 'error' in rep:
            if rep.get('wire'):
                self._fail(rep['error'])
                raise LinkError(f'{op}: {rep["error"]}')
            raise RemoteError(f'{op}: {rep["error"]}')
        return rep.get('ok')

    def _fail(self, e):
        if self.failed is None:
            self.failed = f'{type(e).__name__}: {e}' if isinstance(e, BaseException) else str(e)

    # ------------------------------------------------------------------------------------------------ close
    def _state(self):
        """'running', 'zombie' (exited, not yet reaped: its pid, the group's id, is still held) or 'reaped'."""
        p = self.proc
        if p is None or p.returncode is not None:
            return 'reaped'
        try:
            r = os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        except ChildProcessError:
            return 'reaped'
        return 'running' if r is None else 'zombie'

    def _reap(self):
        if self.proc is not None and self.proc.returncode is None and self._state() == 'zombie':
            self.proc.wait()
        if self.proc is not None:
            self.exit_code = self.proc.returncode

    def _wait(self, limit, group=False):
        """Wait up to limit s for the process to exit (unreaped), and with group, for its group to empty."""
        t_end = time.monotonic() + limit
        while True:
            st = self._state()
            if st != 'running' and not (group and st == 'zombie' and group_members(self.proc.pid, (self.proc.pid,))):
                return True
            if time.monotonic() > t_end:
                return False
            time.sleep(0.05)

    def alive(self):
        return self.proc is not None and self._state() == 'running'

    def close(self):
        """Ask the process to end, wait for it to exit, remove the control folder. Raises LinkError (after the clean-up)
        when the process had to be stopped or exited non-zero after a clean close."""
        if self.closed or not self.started:
            self.closed = True
            return {'exit_code': self.exit_code, 'stopped_by_force': self.stopped_by_force}
        self.closed = True
        problem = None
        try:
            if self.conn is not None and self.failed is None and self.alive():
                try:
                    self.n += 1
                    self.conn.send({'op': 'close', 'id': self.n}, timeout=self.close_timeout)
                    rep, _ = self.conn.recv(timeout=self.close_timeout)
                    self.close_reply = rep.get('ok') if isinstance(rep, dict) else None
                    if not isinstance(rep, dict) or 'error' in rep:     # Episode.close raised (review 4a)
                        kind = str((rep or {}).get('error', 'no reply')).split(':', 1)[0][:60] \
                            if isinstance(rep, dict) else 'not a reply'
                        problem = f'close: the episode process reported an error at close ({kind})'
                except (wire.WireError, OSError, EOFError) as e:
                    problem = f'close: {type(e).__name__}: {str(e)[:200]}'
            if not self._wait(self.close_timeout):
                problem = problem or f'the episode process did not exit within {self.close_timeout:.0f} s of close'
            if self.alive():
                self._stop_process()
                problem = problem or 'the episode process had to be stopped'
            elif self._state() == 'zombie' and not self._wait(GROUP_GRACE_S, group=True):
                left = len(group_members(self.proc.pid, (self.proc.pid,)))
                self._stop_process()
                problem = problem or f'{left} process(es) of the episode\'s group outlived it (stopped)'
            elif self._state() == 'reaped' and group_members(self.proc.pid):
                problem = problem or 'a process of the episode\'s group outlived it (reported only: its group id is ' \
                                     'no longer held)'
            self._reap()
            if problem is None and self.failed is None and self.exit_code != 0:
                problem = f'the episode process exited with {self.exit_code}'
        finally:
            self._cleanup()
        if problem:
            raise LinkError(f'{problem}; log: {self.log_tail[-600:]}')
        return {'exit_code': self.exit_code, 'stopped_by_force': self.stopped_by_force}

    def _stop_process(self):
        """Stop this link's own child and its process group (start_new_session: the group is the child's): SIGTERM,
        then SIGKILL, to the group, until the child has exited and the group is empty. Only while the child is
        unreaped (its pid, the group's id, cannot have been reused); a reaped child's group is never signalled."""
        p = self.proc
        st = self._state()
        if st == 'reaped' or (st == 'zombie' and not group_members(p.pid, (p.pid,))):
            self._reap()
            return
        self.stopped_by_force = True
        for sig, wait in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 10.0)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            if self._wait(wait, group=True):
                break
        self._reap()

    def _cleanup(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:                  # noqa: BLE001 - the socket is gone with the process either way
                pass
        if self.ctl:
            try:
                with open(os.path.join(self.ctl, 'episode.log'), 'rb') as f:
                    f.seek(0, 2)
                    f.seek(max(0, f.tell() - 4000))
                    self.log_tail = f.read().decode('utf-8', 'replace')
            except OSError:
                pass
            shutil.rmtree(self.ctl, ignore_errors=True)
