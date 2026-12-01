"""The network floor for trusted processes (SPEC W-5 as ruled on 15 Nov, PREREG_P22 draft 1 sections 3.8, 3.9).

On container hosts no network namespace can be made (Docker's default seccomp profile refuses unshare without
CAP_SYS_ADMIN), so W-5's "no interfaces" for the episode subtree is this seccomp filter, applied with no_new_privs
before exec and inherited by every descendant (the episode process, its scene worker and Blender, its measure
service, the keepers, and every agent process on top of the agent filter):

  socket, socketpair    refused (EPERM) unless the domain is AF_UNIX: no IP, netlink, packet or vsock socket
  io_uring_*            refused (io_uring can open sockets without the socket syscall)
  ptrace, process_vm_*, pidfd_getfd, kcmp
                        refused: a compromised worker cannot reach into another process of the same uid
  everything else       allowed; a wrong architecture or the x32 ABI kills the process

    python -I -B trusted_exec.py -- PROGRAM ARG...

checks that no inherited fd is an IP socket (refuses with exit 2 if one is), applies the floor, and execs PROGRAM. The
caller passes an empty environment plus the allowlist (envscrub.trusted_env) and close_fds=True with pass_fds.
inet_fds() is also called by the episode process at its start (the fd scan of the ruling's must).
"""
import ctypes
import os
import socket
import stat
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'design', 'primitives', 'proto')
_LD = HERE if os.path.isfile(os.path.join(HERE, 'lockdown.py')) else PROTO    # the agent tree holds both files
if _LD not in sys.path:
    sys.path.insert(0, _LD)
import lockdown as LD  # noqa: E402

AF_UNIX = 1
FLOOR_DENY = {'io_uring_setup': 425, 'io_uring_enter': 426, 'io_uring_register': 427, 'ptrace': 101,
              'process_vm_readv': 310, 'process_vm_writev': 311, 'pidfd_getfd': 438, 'kcmp': 312}
FLOOR_UNIX_ONLY = {'socket': 41, 'socketpair': 53}


class FloorError(Exception):
    pass


def floor_program():
    """The floor as (code, jt, jf, k) tuples (lockdown's BPF conventions)."""
    p = [(LD.BPF_LD_W_ABS, 0, 0, 4),
         (LD.BPF_JEQ_K, 1, 0, LD.AUDIT_ARCH_X86_64),
         (LD.BPF_RET_K, 0, 0, LD.RET_KILL_PROCESS),
         (LD.BPF_LD_W_ABS, 0, 0, 0),
         (LD.BPF_JGE_K, 0, 1, 0x40000000),
         (LD.BPF_RET_K, 0, 0, LD.RET_KILL_PROCESS)]
    for nr in sorted(FLOOR_DENY.values()):
        p += [(LD.BPF_JEQ_K, 0, 1, nr), (LD.BPF_RET_K, 0, 0, LD.RET_ERRNO | LD.EPERM)]
    for nr in sorted(FLOOR_UNIX_ONLY.values()):
        p += LD._arg_block(nr, [(0, [AF_UNIX], 'allow')])
    p.append((LD.BPF_RET_K, 0, 0, LD.RET_ALLOW))
    return p


def apply_floor():
    """no_new_privs, then the floor. Raises FloorError. Returns the number of instructions."""
    if LD.libc.prctl(LD.PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise FloorError('no_new_privs refused')
    prog = floor_program()
    arr = (LD._SockFilter * len(prog))(*[LD._SockFilter(*x) for x in prog])
    fprog = LD._SockFprog(len(prog), ctypes.cast(arr, ctypes.POINTER(LD._SockFilter)))
    if LD.libc.prctl(LD.PR_SET_SECCOMP, LD.SECCOMP_MODE_FILTER, ctypes.addressof(fprog), 0, 0) != 0:
        raise FloorError(f'the floor filter was refused (errno {ctypes.get_errno()})')
    return len(prog)


def open_fds():
    return sorted(int(n) for n in os.listdir('/proc/self/fd') if n.isdigit())


def inet_fds(fds=None):
    """[(fd, family)] of open fds that are sockets of any family but AF_UNIX (IP, netlink, packet, vsock ...). A
    socket whose family cannot be read counts as not Unix (fail closed)."""
    out = []
    for fd in (open_fds() if fds is None else fds):
        try:
            st = os.fstat(fd)
        except OSError:
            continue
        if not stat.S_ISSOCK(st.st_mode):
            continue
        try:
            d = os.dup(fd)
        except OSError:
            out.append((fd, -1))
            continue
        try:
            s = socket.socket(fileno=d)
            fam = int(s.family)
            s.detach()
        except OSError:
            fam = -1
        finally:
            try:
                os.close(d)
            except OSError:
                pass
        if fam != AF_UNIX:
            out.append((fd, fam))
    return out


def main(argv):
    if '--' not in argv:
        print('usage: trusted_exec.py -- PROGRAM ARG...', file=sys.stderr)
        return 2
    cut = argv.index('--')
    prog = argv[cut + 1:]
    if argv[:cut] or not prog:
        return 2
    bad = inet_fds()
    if bad:
        print(f'trusted_exec: {len(bad)} inherited non-Unix socket(s) (fds {[f for f, _ in bad]}): refused',
              file=sys.stderr)
        return 2
    apply_floor()
    os.execv(prog[0], prog)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
