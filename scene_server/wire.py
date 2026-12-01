"""The scene server's wire (BUILD_PLAN M0, SPEC D9/S35): proto/sandbox.py's framing, for the episode process <-> scene
worker pipe and the episode's control endpoint. chargen scene_server, 12 Nov 2026.

A message is one JSON frame: a 4-byte big-endian length, then UTF-8 JSON (at most MAX_FRAME = 1 MiB, nesting depth at
most MAX_DEPTH = 32), exactly as sandbox.py. Never pickle. Strict JSON only: NaN and +-Infinity are refused both ways
(allow_nan=False / parse_constant, and parse_float for a number that overflows to inf, such as 1e400), so a
non-finite number can never reach a scene.

Binary attachments (REVIEW1 should-fix 4: a rest mesh is 406,140 bytes of float32, about 1.0-1.2 MB as JSON numbers,
which does not fit a frame): a message may list blobs in its "blobs" field as [{"n": bytes, "sha256": hex}, ...]
(at most MAX_BLOBS). Each blob then follows as one more frame: a 4-byte length and the raw bytes (at most MAX_BLOB).
The receiver checks every blob's length and sha256 against the list before the message is used.

Errors are WireError. A message that decodes but is wrong (a JSON value that is not an object, a blob whose hash
differs from its announcement) is CONTENT: the stream is still in step and the peer can answer with an error and go
on. FRAMING errors (WireError.framing True) mean the stream can no longer be trusted, so the connection is closed:
a length over the limit, a stream that ends inside a frame, a bad blob list, a blob of the wrong length, and (M0
review SHOULD, M1 item 8) ANY message body that does not decode (not UTF-8, not JSON, too deep, a non-finite number):
its blob list is inside the body, so the receiver cannot know how many blob frames follow, and reading on would take
a blob for the next message.

Python 3.12 (episode process) and Blender's Python 3.13 (worker): standard library only.
"""
import hashlib
import json
import select
import socket
import struct
import time

MAX_FRAME = 1 << 20                 # sandbox.py MAX_FRAME
MAX_DEPTH = 32                      # sandbox.py MAX_DEPTH
MAX_BLOB = 16 << 20                 # one binary attachment (a rest mesh is 406,140 bytes)
MAX_BLOBS = 16
HEADER = struct.Struct('>I')


class WireError(Exception):
    def __init__(self, msg, framing=False):
        super().__init__(msg)
        self.framing = framing


def _refuse_constant(name):
    raise ValueError(f'non-finite number {name} is not allowed')


def _finite_float(s):
    """parse_float: a JSON number that overflows float64 (1e400) would become inf without any NaN/Infinity token."""
    x = float(s)
    if x != x or x in (float('inf'), float('-inf')):
        raise ValueError(f'number {s[:40]} is not finite in float64')
    return x


def depth_ok(obj, limit=MAX_DEPTH):
    """True if obj nests at most `limit` containers deep (iterative: a deep object cannot overflow the stack)."""
    stack = [(obj, 0)]
    while stack:
        o, d = stack.pop()
        if d > limit:
            return False
        if isinstance(o, dict):
            stack += [(v, d + 1) for v in o.values()]
        elif isinstance(o, list):
            stack += [(v, d + 1) for v in o]
    return True


def encode(obj):
    """obj -> the bytes of one JSON frame body. WireError if it is not plain JSON, too deep, non-finite or too large."""
    if not depth_ok(obj):
        raise WireError('message nested too deep')
    try:
        data = json.dumps(obj, separators=(',', ':'), allow_nan=False, ensure_ascii=False).encode('utf-8')
    except (TypeError, ValueError, RecursionError) as e:
        raise WireError(f'message is not plain JSON ({type(e).__name__}: {str(e)[:120]})')
    if len(data) > MAX_FRAME:
        raise WireError(f'message too large ({len(data)} bytes; a frame holds at most {MAX_FRAME})')
    return data


def decode(data):
    """The bytes of one JSON frame body -> obj. WireError (content) if it is not UTF-8 strict JSON or too deep."""
    try:
        text = bytes(data).decode('utf-8')
    except UnicodeDecodeError:
        raise WireError('frame is not UTF-8')
    try:
        obj = json.loads(text, parse_constant=_refuse_constant, parse_float=_finite_float)
    except (ValueError, RecursionError) as e:
        raise WireError(f'frame is not JSON ({type(e).__name__}: {str(e)[:120]})')
    if not depth_ok(obj):
        raise WireError('frame nested too deep')
    return obj


def blob_meta(blobs):
    out = []
    for b in blobs:
        if not isinstance(b, (bytes, bytearray, memoryview)):
            raise WireError('a blob is bytes')
        b = bytes(b)
        if len(b) > MAX_BLOB:
            raise WireError(f'blob too large ({len(b)} bytes; at most {MAX_BLOB})')
        out.append({'n': len(b), 'sha256': hashlib.sha256(b).hexdigest()})
    return out


class Conn:
    """One framed connection over a connected stream socket. send()/recv() are not thread-safe; one caller each."""

    def __init__(self, sock):
        self.sock = sock
        self.closed = False

    # ------------------------------------------------------------------------------------------- sending
    def send(self, obj, blobs=(), timeout=None):
        if not isinstance(obj, dict):
            raise WireError('a message is a JSON object')
        blobs = [bytes(b) for b in blobs]
        if len(blobs) > MAX_BLOBS:
            raise WireError(f'at most {MAX_BLOBS} blobs per message')
        if blobs:
            obj = dict(obj, blobs=blob_meta(blobs))
        elif 'blobs' in obj:
            obj = {k: v for k, v in obj.items() if k != 'blobs'}
        data = encode(obj)
        parts = [HEADER.pack(len(data)), data]
        for b in blobs:
            parts += [HEADER.pack(len(b)), b]
        self.send_raw(b''.join(parts), timeout)

    def send_raw(self, data, timeout=None):
        """Raw bytes onto the stream (the fuzz tests use it to send malformed frames)."""
        self.sock.settimeout(timeout)
        try:
            self.sock.sendall(data)
        except socket.timeout:
            raise WireError('send timed out', framing=True)
        except OSError as e:
            raise WireError(f'send failed ({e.__class__.__name__})', framing=True)
        finally:
            try:
                self.sock.settimeout(None)
            except OSError:
                pass

    # ------------------------------------------------------------------------------------------- receiving
    def _read_exact(self, n, deadline):
        buf = bytearray()
        while len(buf) < n:
            wait = None if deadline is None else deadline - time.monotonic()
            if wait is not None and wait <= 0:
                raise WireError('receive timed out', framing=True)
            r, _, _ = select.select([self.sock], [], [], 0.5 if wait is None else min(wait, 0.5))
            if not r:
                continue
            try:
                chunk = self.sock.recv(min(n - len(buf), 1 << 16))
            except OSError as e:
                raise WireError(f'receive failed ({e.__class__.__name__})', framing=True)
            if not chunk:
                raise EOFError('peer closed the connection' if not buf else 'peer closed inside a frame')
            buf += chunk
        return bytes(buf)

    def _frame(self, limit, deadline):
        (n,) = HEADER.unpack(self._read_exact(4, deadline))
        if n > limit:
            raise WireError(f'frame of {n} bytes is over the {limit}-byte limit', framing=True)
        return self._read_exact(n, deadline)

    def recv(self, timeout=None):
        """(message, [blob bytes]). EOFError when the peer closed cleanly between frames. WireError: content errors
        (a body that decodes to a non-object; a blob hash that differs, after all announced blobs were read) leave the
        stream in step; framing errors do not, and a body that does not decode is one (its blob count is unknowable)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            body = self._frame(MAX_FRAME, deadline)
        except EOFError as e:
            if 'inside' in str(e):
                raise WireError(str(e), framing=True)
            raise
        try:
            obj = decode(body)
        except WireError as e:                        # M0 review SHOULD: never read on after an undecodable body
            raise WireError(f'{e} (the stream cannot be trusted after it)', framing=True)
        if not isinstance(obj, dict):
            raise WireError('a message is a JSON object')
        meta = obj.get('blobs')
        if meta is None:
            return obj, []
        if not isinstance(meta, list) or len(meta) > MAX_BLOBS or not all(
                isinstance(m, dict) and isinstance(m.get('n'), int) and not isinstance(m.get('n'), bool)
                and 0 <= m['n'] <= MAX_BLOB and isinstance(m.get('sha256'), str) and len(m['sha256']) == 64
                for m in meta):
            raise WireError('bad blob list (the stream cannot be trusted after it)', framing=True)
        blobs, bad = [], None
        for m in meta:
            try:
                b = self._frame(MAX_BLOB, deadline)
            except EOFError:
                raise WireError('peer closed inside a blob', framing=True)
            if len(b) != m['n']:
                raise WireError('blob length differs from its announcement', framing=True)
            if hashlib.sha256(b).hexdigest() != m['sha256']:
                bad = 'blob sha256 differs from its announcement'
            blobs.append(b)
        if bad:
            raise WireError(bad)
        return obj, blobs

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.sock.close()
            except OSError:
                pass


# ----------------------------------------------------------------------------------------------- sockets
def peer_uid(sock):
    """The connecting process's uid (SO_PEERCRED), or None where the platform has no such option."""
    try:
        creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i'))
        return struct.unpack('3i', creds)[1]
    except (OSError, AttributeError):
        return None


def peer_pid(sock):
    try:
        creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i'))
        return struct.unpack('3i', creds)[0]
    except (OSError, AttributeError):
        return None


def private_dir_ok(path):
    """True if path is a directory owned by this uid with mode 0700 (no group or other bits): the place for a
    pathname socket (SPEC D9: the control socket in a 0700 directory)."""
    import os
    import stat
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and (st.st_mode & 0o077) == 0


def listen_unix(dirpath, name='worker.sock', backlog=1):
    """A listening Unix socket at dirpath/name; refuses a directory that is not ours at mode 0700."""
    import os
    if not private_dir_ok(dirpath):
        raise WireError(f'socket directory {dirpath} is not ours at mode 0700')
    path = os.path.join(dirpath, name)
    if os.path.lexists(path):
        os.unlink(path)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(path)
    os.chmod(path, 0o600)
    s.listen(backlog)
    return s, path


def connect_unix(path, timeout=60.0):
    """Connect to a pathname socket, waiting up to `timeout` s for it to appear (a worker that is still starting)."""
    import os
    t_end = time.monotonic() + timeout
    last = None
    while time.monotonic() < t_end:
        if os.path.exists(path):
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(path)
                return s
            except OSError as e:
                last = e
                s.close()
        time.sleep(0.05)
    raise WireError(f'no socket at {path} after {timeout:.0f} s ({last})', framing=True)
