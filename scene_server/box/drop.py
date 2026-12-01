"""The one place a box process changes identity (PREREG_P22 draft 1 section 3.2). Used by start_box.py, which runs
as root for its own run only: every process it starts (keepers, the runner, the H3 lane) goes through drop() in the
forked child before exec. Standard library and ctypes only.

drop(uid, gid, groups): setgroups, then setresgid, then setresuid (the gid before the uid: a process without
CAP_SETGID cannot change its gid afterwards), no_new_privs, dumpable 0 unless asked, a umask; then it reads
/proc/self/status back and refuses (DropError) unless every Uid and Gid field is the target, Groups is exactly the
given set, CapPrm, CapEff and CapAmb are all zero, and NoNewPrivs is 1. A uid or gid of 0 is refused.
"""
import ctypes
import os

PR_SET_DUMPABLE, PR_SET_NO_NEW_PRIVS = 4, 38
_libc = ctypes.CDLL(None, use_errno=True)
_libc.prctl.restype = ctypes.c_int
_libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]


class DropError(Exception):
    pass


def status_fields(text):
    out = {}
    for line in (text or '').splitlines():
        k, sep, v = line.partition(':')
        if sep:
            out[k.strip()] = v.strip()
    return out


def identity_problems(status_text, uid, gid, groups=(), nnp=True):
    """Problems of a /proc/<pid>/status text against the target identity (an empty list is a pass)."""
    f = status_fields(status_text)
    probs = []
    if f.get('Uid', '').split() != [str(uid)] * 4:
        probs.append(f"Uid {f.get('Uid')!r} is not {uid} x4")
    if f.get('Gid', '').split() != [str(gid)] * 4:
        probs.append(f"Gid {f.get('Gid')!r} is not {gid} x4")
    if sorted(int(x) for x in f.get('Groups', '').split()) != sorted(set(groups)):
        probs.append(f"Groups {f.get('Groups')!r} is not {sorted(set(groups))}")
    for cap in ('CapPrm', 'CapEff', 'CapAmb'):
        v = f.get(cap)
        if v is None or int(v, 16) != 0:
            probs.append(f'{cap} {v!r} is not zero')
    if nnp and f.get('NoNewPrivs') != '1':
        probs.append(f"NoNewPrivs {f.get('NoNewPrivs')!r} is not 1")
    return probs


def drop(uid, gid, groups=(), umask=0o077, dumpable=False):
    """Become uid/gid with exactly `groups` as supplementary groups. Raises DropError."""
    for x in (uid, gid, *groups):
        if isinstance(x, bool) or not isinstance(x, int) or x < 0:
            raise DropError('ids are non-negative ints')
    if uid == 0 or gid == 0 or 0 in groups:
        raise DropError('a drop to root is refused')
    try:
        os.setgroups(sorted(set(groups)))
        os.setresgid(gid, gid, gid)
        os.setresuid(uid, uid, uid)
    except OSError as e:
        raise DropError(f'the identity change was refused ({type(e).__name__})') from None
    if _libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise DropError('no_new_privs refused')
    if not dumpable:
        _libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)
    os.umask(umask)
    with open('/proc/self/status') as f:
        probs = identity_problems(f.read(), uid, gid, groups)
    if probs:
        raise DropError('the drop did not hold: ' + '; '.join(probs))
    return {'uid': uid, 'gid': gid, 'groups': sorted(set(groups))}
