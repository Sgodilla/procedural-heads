"""The keeper channel (PREREG_P22 draft 1 section 3.3; Q1 musts). Standard library only: the
keeper (uid E_i) and the trusted side (uid T_a) both import it, from the agent tree and the code tree.

One SOCK_SEQPACKET socketpair per channel: each message is one record of at most MAX_MSG bytes of UTF-8 JSON (an
object, nesting depth at most 8), with at most MAX_FDS file descriptors attached (SCM_RIGHTS). The receiver refuses a
record that was cut (MSG_TRUNC), an ancillary block that was cut (MSG_CTRUNC), more fds than expected, a body that is
not a JSON object, or a schema mismatch (exact keys, exact types; bool is never an int). Every fd of a refused record
is closed before ProtoError is raised, so a lying peer cannot leak fds into the receiver.
"""
import array
import json
import os
import socket

MAX_MSG = 64 * 1024
MAX_FDS = 2
MAX_DEPTH = 8


class ProtoError(Exception):
    pass


def pair():
    return socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)


def _depth(o):
    stack, deepest = [(o, 1)], 0
    while stack:
        x, d = stack.pop()
        deepest = max(deepest, d)
        if isinstance(x, dict):
            stack += [(v, d + 1) for v in x.values()]
        elif isinstance(x, list):
            stack += [(v, d + 1) for v in x]
    return deepest


def send(sock, obj, fds=()):
    data = json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()
    if len(data) > MAX_MSG or len(fds) > MAX_FDS:
        raise ProtoError('message too large')
    if fds:
        socket.send_fds(sock, [data], list(fds))
    else:
        sock.send(data)


def recv(sock, nfds=0, timeout=None):
    """One record: (object, [fds]). Exactly nfds fds must come with it (nfds None: any number up to MAX_FDS)."""
    sock.settimeout(timeout)
    space = socket.CMSG_SPACE(MAX_FDS * array.array('i').itemsize)
    data, anc, flags, _ = sock.recvmsg(MAX_MSG + 1, space)
    fds = []
    for level, typ, cdata in anc:
        if level == socket.SOL_SOCKET and typ == socket.SCM_RIGHTS:
            a = array.array('i')
            a.frombytes(cdata[:len(cdata) - (len(cdata) % a.itemsize)])
            fds += list(a)

    def refuse(why):
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        raise ProtoError(why)
    if not data and not fds:
        raise EOFError('the peer closed the channel')
    if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(data) > MAX_MSG:
        refuse('a cut record')
    if nfds is not None and len(fds) != nfds:
        refuse(f'{len(fds)} fds where {nfds} were expected')
    try:
        obj = json.loads(data.decode('utf-8'), parse_constant=lambda c: refuse(f'constant {c}'))
    except (UnicodeDecodeError, ValueError):
        refuse('not JSON')
    if not isinstance(obj, dict) or _depth(obj) > MAX_DEPTH:
        refuse('not a JSON object of depth <= 8')
    return obj, fds


def check(obj, schema):
    """Exact keys and types. schema: {key: type or tuple of types}. bool never passes for int."""
    if set(obj) != set(schema):
        raise ProtoError(f'keys {sorted(obj)[:8]} are not {sorted(schema)}')
    for k, t in schema.items():
        v = obj[k]
        types = t if isinstance(t, tuple) else (t,)
        if isinstance(v, bool) and bool not in types:
            raise ProtoError(f'{k}: a bool')
        if not isinstance(v, types):
            raise ProtoError(f'{k}: {type(v).__name__}')
    return obj
