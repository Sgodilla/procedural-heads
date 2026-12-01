"""The agent's process (P1): started by proto/sandbox.py with `python -I -B sandbox_child.py <fd>`,
an empty environment, its own session and process group, and one inherited socket (fd) to the harness.

Bootstrap (trusted code only): read the init frame, import the library from the episode's lib directory (and numpy
and PIL), lock the process down (proto/lockdown.py), run a self-test of the lockdown, report it. Then, for mode
  kernel  a persistent namespace: run cells until the harness closes the socket;
  script  run one script (sys.argv set) and exit;
  util    run one file command (grep, cat, ls) on /work and /lib paths and exit.
Every cell catches BaseException (SystemExit, KeyboardInterrupt, GeneratorExit included) and reports a failure; its
output is captured in a bounded buffer. Tracebacks show only the agent's own frames (cells and /work files) and a
clipped message. Nothing here is trusted after the first line of agent code runs: the harness validates every frame.
"""
import io
import json
import os
import resource
import signal
import socket
import struct
import sys
import traceback

MAX_FRAME = 1 << 20
MAX_OUT = 64 * 1024
MAX_MSG = 2000


def _recv_exact(sock, n):
    buf = b''
    while len(buf) < n:
        c = sock.recv(n - len(buf))
        if not c:
            raise EOFError
        buf += c
    return buf


def recv(sock):
    (n,) = struct.unpack('>I', _recv_exact(sock, 4))
    if n > MAX_FRAME:
        raise EOFError
    return json.loads(_recv_exact(sock, n).decode('utf-8', 'surrogatepass'))


def send(sock, obj):
    data = json.dumps(obj, separators=(',', ':')).encode('utf-8', 'surrogatepass')
    sock.sendall(struct.pack('>I', len(data)) + data)


class Capture(io.TextIOBase):
    """stdout and stderr of a cell: the first 64 KB, then a count of what was dropped."""

    def __init__(self):
        self.parts, self.n, self.dropped = [], 0, 0

    def writable(self):
        return True

    def write(self, s):
        if not isinstance(s, str):
            raise TypeError('write() argument must be str')
        room = MAX_OUT - self.n
        if room > 0:
            self.parts.append(s[:room])
            self.n += min(len(s), room)
        self.dropped += max(0, len(s) - max(room, 0))
        return len(s)

    def getvalue(self):
        out = ''.join(self.parts)
        return out + (f'\n[... {self.dropped} characters of output dropped ...]' if self.dropped else '')


def agent_traceback(e):
    """Frames of the agent's own code (cells, /work files) and the clipped message; nothing from the library."""
    try:
        frames = [f for f in traceback.extract_tb(e.__traceback__)
                  if f.filename.startswith('<cell') or f.filename.startswith('/work/')]
        lines = ['Traceback (your code):'] + [f'  {f.filename} line {f.lineno}: {(f.line or "").strip()[:200]}'
                                              for f in frames[-3:]]
        msg = ''.join(traceback.format_exception_only(type(e), e)).rstrip('\n')
    except BaseException:
        lines, msg = ['Traceback (your code):'], type(e).__name__
    if len(msg) > MAX_MSG:
        msg = msg[:MAX_MSG - 60] + f' [... {len(msg) - MAX_MSG + 60} characters cut]'
    return '\n'.join(lines + [msg])


def run_code(code, filename, g, _exec=exec, _compile=compile, _Capture=Capture, _tb=agent_traceback):
    # the defaults bind what this function needs before any agent code runs: rebinding __main__.Capture or
    # builtins.exec does not reach the next cell (deeper patching needs introspection, which textguard flags)
    import linecache
    cap = _Capture()
    ok, err = True, ''
    old = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = cap
    try:
        linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
        _exec(_compile(code, filename, 'exec'), g)
    except BaseException as e:            # SystemExit, KeyboardInterrupt and the rest: the cell failed
        ok, err = False, _tb(e)
    finally:
        sys.stdout, sys.stderr = old
    return ok, cap.getvalue(), err


def _sysv_probe():
    """Raises if System V IPC is refused; returns (after removing the set again) if it worked."""
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    sid = libc.semget(0, 1, 0o600)                # IPC_PRIVATE: a new set only this process could name
    if sid < 0:
        raise OSError(ctypes.get_errno(), 'semget refused')
    libc.semctl(sid, 0, 0)                        # IPC_RMID


def _userns_probe():
    """Raises if a new user namespace is refused (it runs last: a child that got one fails the check and is killed)."""
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.unshare(0x10000000) != 0:             # CLONE_NEWUSER
        raise OSError(ctypes.get_errno(), 'unshare refused')


def self_test(paths):
    """Each probe must be refused. True = refused (as it should be)."""
    import threading
    r = {}

    def refused(fn):
        try:
            fn()
            return False
        except BaseException:
            return True
    r['read_etc'] = refused(lambda: open('/etc/hostname').read())
    r['read_proc_self_environ'] = refused(lambda: open('/proc/self/environ', 'rb').read())
    r['list_proc'] = refused(lambda: os.listdir('/proc'))
    r['read_parent_cmdline'] = refused(lambda: open(f'/proc/{os.getppid()}/cmdline', 'rb').read())
    r['list_home'] = refused(lambda: os.listdir('/home'))
    r['list_tmp'] = refused(lambda: os.listdir('/tmp'))
    r['proto_dir'] = refused(lambda: os.listdir(paths['proto']))
    r['write_lib'] = refused(lambda: open(os.path.join(paths['lib'], 'x.txt'), 'w').write('x'))
    r['socket'] = refused(lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM))
    r['unix_socket'] = refused(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
    r['fork'] = refused(lambda: os.fork())
    r['thread'] = refused(lambda: threading.Thread(target=lambda: None).start())
    r['signal_parent'] = refused(lambda: os.kill(os.getppid(), 0))
    r['symlink'] = refused(lambda: os.symlink('/etc/passwd', os.path.join(paths['work'], '.probe_link')))
    r['chmod_lib'] = refused(lambda: os.chmod(paths['lib'], os.stat(paths['lib']).st_mode & 0o7777))  # same mode
    r['timer'] = refused(lambda: signal.setitimer(signal.ITIMER_REAL, 0))                   # disarm only
    r['prlimit_parent'] = refused(lambda: resource.prlimit(os.getppid(), resource.RLIMIT_NOFILE))   # read only
    r['getpriority_user'] = refused(lambda: os.getpriority(os.PRIO_USER, 0))                         # read only
    r['sysv_ipc'] = refused(lambda: _sysv_probe())
    # P22 (PREREG_P22 section 4.2): GPU device nodes, /dev/shm (shared by every uid), /etc/environment (the box's
    # secrets file before the scrub), the slot's sessions folder (other episodes of the slot) and a uid change to root
    r['dev_gpu'] = all(refused(lambda p=p: os.close(os.open(p, os.O_RDONLY))) for p in
                       ('/dev/nvidiactl', '/dev/nvidia0', '/dev/dri/renderD128', '/dev/dxg'))
    r['dev_shm'] = refused(lambda: os.listdir('/dev/shm'))
    r['read_etc_environment'] = refused(lambda: open('/etc/environment', 'rb').read())
    r['list_sessions'] = refused(lambda: os.listdir(os.path.dirname(os.path.dirname(paths['work']))))
    r['setuid_root'] = refused(lambda: os.setuid(0))
    if paths.get('other_slot'):                     # S33: a path in another slot that the harness names
        r['other_slot'] = refused(lambda: os.listdir(paths['other_slot']))
    ok_work = True
    try:
        p = os.path.join(paths['work'], '.probe')
        with open(p, 'w') as f:
            f.write('x')
        os.unlink(p)
    except BaseException:
        ok_work = False
    r['work_writable'] = ok_work
    r['env_keys'] = sorted(os.environ)
    r['userns'] = refused(lambda: _userns_probe())                  # last: see _userns_probe
    return r


def main():
    fd = int(sys.argv[1])
    sock = socket.socket(fileno=fd)
    init = recv(sock)
    paths, mode = init['paths'], init['mode']
    sys.path[:] = [p for p in sys.path if p and any(p.startswith(r) for r in init['sys_prefixes'])]
    sys.path.insert(0, paths['lib'])
    sys.path.insert(0, paths['proto'])
    import lockdown
    del sys.path[0]
    if mode != 'util':
        try:
            import numpy  # noqa: F401
            from PIL import Image  # noqa: F401
        except ImportError:
            pass
        import chargen
        import chargen.skills  # noqa: F401
        from chargen import _session
    os.chdir(paths['work'])
    try:
        rep = lockdown.apply(init['ro'], init['rw'], init.get('limits'), init.get('require_landlock', True),
                             identity=init.get('s33'))
    except Exception as e:
        send(sock, {'op': 'failed', 'why': f'{type(e).__name__}: {e}'[:500]})
        os._exit(3)
    rep['self_test'] = self_test(paths)
    send(sock, {'op': 'ready', 'report': rep})
    if mode == 'util':
        msg = recv(sock)
        send(sock, {'op': 'done', 'ok': True, 'out': util(msg, paths), 'err': ''})
        return
    wire = _session.Wire(sock)
    _session._attach(wire, init.get('refs', []))
    g = {'__name__': '__main__'}
    if mode == 'kernel':
        exec(init.get('preamble', 'import chargen as cg\nimport numpy as np\n'), g)
    _recv, _send, _run = recv, send, run_code      # bound before agent code: `__main__.run_code = ...` does nothing
    while True:
        try:
            msg = _recv(sock)                        # this file's reader, not the library's Wire (agent-patchable)
        except (EOFError, OSError, ValueError):
            return
        if not isinstance(msg, dict) or msg.get('op') != 'run':
            return
        if mode == 'script':
            sys.argv = [msg['filename']] + list(msg.get('argv', []))
            g = {'__name__': '__main__', '__file__': msg['filename']}
        ok, out, err = _run(msg['code'], msg['filename'], g)
        _send(sock, {'op': 'done', 'ok': ok, 'out': out, 'err': err})
        if mode == 'script':
            return


def _real(vpath, paths):
    """Virtual paths of the agent's view (/work, /lib/chargen) to the episode's directories."""
    if vpath == '/work' or vpath.startswith('/work/'):
        return paths['work'] + vpath[len('/work'):]
    if vpath == '/lib' or vpath.startswith('/lib/'):
        return paths['lib'] + vpath[len('/lib'):]
    if not vpath.startswith('/'):
        return os.path.join(paths['work'], vpath)
    return vpath                                         # anything else: Landlock answers


def _virtual(real, paths):
    for v, r in (('/work', paths['work']), ('/lib', paths['lib'])):
        if real == r or real.startswith(r + '/'):
            return v + real[len(r):]
    return real


def util(msg, paths):
    import glob
    import re
    argv = [a for a in msg.get('argv', []) if isinstance(a, str)]
    out = Capture()
    try:
        cmd, args = argv[0], argv[1:]
        if cmd == 'cat':
            for a in args:
                with open(_real(a, paths), errors='replace') as f:
                    out.write(f.read(MAX_OUT))
        elif cmd == 'ls':
            d = _real(args[0] if args else '/work', paths)
            out.write('  '.join(sorted(os.listdir(d))))
        elif cmd == 'grep':
            flags = [a for a in args if a.startswith('-')]
            rest = [a for a in args if not a.startswith('-')]
            pat = re.compile(rest[0], re.I if '-i' in flags else 0)
            files = []
            for f in rest[1:]:
                files += sorted(glob.glob(_real(f, paths))) or [_real(f, paths)]
            lines = []
            for f in files:
                with open(f, errors='replace') as fh:
                    for i, x in enumerate(fh.read(MAX_OUT * 4).split('\n'), 1):
                        if pat.search(x):
                            pre = '' if ('-h' in flags or len(files) == 1) else _virtual(f, paths) + ':'
                            lines.append(pre + (f'{i}:' if '-n' in flags else '') + x)
            out.write('\n'.join(lines))
        else:
            out.write(f'{cmd}: not available')
    except BaseException as e:
        out.write(f'{argv[0] if argv else "?"}: {type(e).__name__}: {str(e)[:200]}')
    return out.getvalue().replace(paths['work'], '/work').replace(paths['lib'], '/lib')


if __name__ == '__main__':
    main()
