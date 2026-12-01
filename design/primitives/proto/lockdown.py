"""Lockdown of the agent's processes (P1, P2d, P5 option 3): rlimits, a non-root uid, no_new_privs,
Landlock and a seccomp filter. Linux x86_64. Called by proto/sandbox_child.py before any agent code runs.

  rlimits    address space, CPU seconds, file size, open files, no core files
  uid        if the process runs as root (Vast boxes): setgroups([]), then uid/gid 65534 (nobody)
  NNP        prctl(PR_SET_NO_NEW_PRIVS): no setuid binary or file capability can raise privileges again
  dumpable   prctl(PR_SET_DUMPABLE, 0): other processes of the same uid cannot read /proc/<pid>/{environ,mem,...}
  Landlock   filesystem: read-only paths, read-write paths, nothing else (so /proc, /sys, /etc, /home and the
             design folder are closed; symlinks, devices, sockets, fifos and cross-directory links cannot be made);
             TCP bind/connect closed (ABI >= 4); abstract Unix sockets and signals scoped to the sandbox (ABI >= 6)
  seccomp    no socket(), connect(), bind(), listen(), accept(); no clone/fork/vfork (so no threads and no
             processes), no execve; no ptrace, process_vm_*, pidfd_*, kcmp; no mount, namespaces, keyrings, bpf,
             perf, io_uring, userfaultfd, kernel modules, reboot, clock or quota changes; no alarm, setitimer or
             POSIX timers (no code scheduled to run after its cell ends); no chmod, chown, utime, set/remove
             xattr or mknod (file metadata that Landlock does not cover; as uid 1000 the agent could otherwise
             chmod any file the user owns); no System V IPC or POSIX message queues (shared with other episodes);
             kill/tkill/tgkill and rt_(tg)sigqueueinfo only to the process itself; prlimit, sched_*, getpgid,
             getsid, get/setpriority and ioprio_* only on the process itself (same-uid processes such as the
             harness cannot be limited, reniced, pinned or mapped); fcntl F_SETOWN/F_SETOWN_EX/F_SETSIG/F_SETLEASE
             and ioctl FIOSETOWN/SIOCSPGRP refused (no SIGIO to other processes, no lease that stalls the harness). Wrong architecture or the x32 ABI kills the process.
The inherited socket to the harness keeps working (read, write, send, recv). Landlock does not cover stat() or path
lookups (names of files can still be probed, not their contents); seccomp closes every new socket, which also closes
pathname Unix sockets that Landlock cannot see (e.g. docker.sock).
"""
import ctypes
import os
import platform
import resource
import struct

libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
libc.prctl.restype = ctypes.c_int
libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]

PR_SET_DUMPABLE, PR_SET_SECCOMP, PR_SET_NO_NEW_PRIVS = 4, 22, 38
SECCOMP_MODE_FILTER = 2
NR_LANDLOCK_CREATE, NR_LANDLOCK_ADD_RULE, NR_LANDLOCK_RESTRICT = 444, 445, 446

# Landlock access rights
FS_EXECUTE, FS_WRITE_FILE, FS_READ_FILE, FS_READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
FS_REMOVE_DIR, FS_REMOVE_FILE, FS_MAKE_CHAR, FS_MAKE_DIR = 1 << 4, 1 << 5, 1 << 6, 1 << 7
FS_MAKE_REG, FS_MAKE_SOCK, FS_MAKE_FIFO, FS_MAKE_BLOCK, FS_MAKE_SYM = 1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12
FS_REFER, FS_TRUNCATE, FS_IOCTL_DEV = 1 << 13, 1 << 14, 1 << 15
FILE_RIGHTS = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE | FS_IOCTL_DEV
NET_BIND_TCP, NET_CONNECT_TCP = 1 << 0, 1 << 1
SCOPE_ABSTRACT_UNIX, SCOPE_SIGNAL = 1 << 0, 1 << 1
READ = FS_READ_FILE | FS_READ_DIR
WRITE = READ | FS_WRITE_FILE | FS_REMOVE_DIR | FS_REMOVE_FILE | FS_MAKE_DIR | FS_MAKE_REG | FS_TRUNCATE

# x86_64 syscall numbers
DENY = {
    'socket': 41, 'connect': 42, 'accept': 43, 'bind': 49, 'listen': 50, 'socketpair': 53, 'accept4': 288,
    'clone': 56, 'fork': 57, 'vfork': 58, 'execve': 59, 'execveat': 322,
    'ptrace': 101, 'process_vm_readv': 310, 'process_vm_writev': 311, 'kcmp': 312, 'pidfd_open': 434,
    'pidfd_getfd': 438, 'pidfd_send_signal': 424, 'process_madvise': 440, 'process_mrelease': 448,
    'mount': 165, 'umount2': 166, 'pivot_root': 155, 'chroot': 161, 'unshare': 272, 'setns': 308,
    'open_tree': 428, 'move_mount': 429, 'fsopen': 430, 'fsconfig': 431, 'fsmount': 432, 'fspick': 433,
    'mount_setattr': 442, 'swapon': 167, 'swapoff': 168, 'reboot': 169, 'sethostname': 170, 'setdomainname': 171,
    'iopl': 172, 'ioperm': 173, 'init_module': 175, 'delete_module': 176, 'finit_module': 313, 'kexec_load': 246,
    'kexec_file_load': 320, 'acct': 163, 'settimeofday': 164, 'clock_settime': 227, 'clock_adjtime': 305,
    'adjtimex': 159, 'syslog': 103, 'quotactl': 179, 'quotactl_fd': 443, 'lookup_dcookie': 212,
    'perf_event_open': 298, 'bpf': 321, 'userfaultfd': 323, 'io_uring_setup': 425, 'io_uring_enter': 426,
    'io_uring_register': 427, 'keyctl': 250, 'add_key': 248, 'request_key': 249, 'name_to_handle_at': 303,
    'open_by_handle_at': 304, 'personality': 135, 'uselib': 134, 'vhangup': 153, 'modify_ldt': 154,
    'move_pages': 279, 'migrate_pages': 256,
    'alarm': 37, 'setitimer': 38, 'timer_create': 222, 'timer_settime': 223,    # no code scheduled to run later
    # file metadata Landlock does not cover: without these the agent could chmod/chown/touch/tag any file its
    # uid owns, outside its directories too (a path lookup is enough), e.g. make a secret world-readable
    'chmod': 90, 'fchmod': 91, 'fchmodat': 268, 'fchmodat2': 452, 'chown': 92, 'fchown': 93, 'lchown': 94,
    'fchownat': 260, 'utime': 132, 'utimes': 235, 'futimesat': 261, 'utimensat': 280, 'setxattr': 188,
    'lsetxattr': 189, 'fsetxattr': 190, 'removexattr': 197, 'lremovexattr': 198, 'fremovexattr': 199,
    'setxattrat': 463, 'removexattrat': 466, 'mknod': 133, 'mknodat': 259,
    # System V IPC and POSIX message queues live in the IPC namespace the harness and other episodes share: a
    # channel between episodes and a way to exhaust host limits
    'shmget': 29, 'shmat': 30, 'shmctl': 31, 'shmdt': 67, 'semget': 64, 'semop': 65, 'semctl': 66, 'semtimedop': 220,
    'msgget': 68, 'msgsnd': 69, 'msgrcv': 70, 'msgctl': 71, 'mq_open': 240, 'mq_unlink': 241, 'mq_timedsend': 242,
    'mq_timedreceive': 243, 'mq_notify': 244, 'mq_getsetattr': 245,
    'get_robust_list': 274, 'fanotify_init': 300,
}
ENOSYS_INSTEAD = {'clone3'}                 # glibc falls back to clone (denied) on ENOSYS
DENY['clone3'] = 435
SELF_ONLY = {'kill': 62, 'tkill': 200, 'tgkill': 234, 'rt_sigqueueinfo': 129, 'rt_tgsigqueueinfo': 297}
# Calls that take another process's pid: same-uid processes (the harness, other episodes' agents) would otherwise be
# open to prlimit (lower the harness's RLIMIT_CPU / NOFILE / AS: kill or starve it), renice, CPU pinning, scheduler
# changes, and to a pid map (ESRCH vs EPERM). Only pid 0 (this process) or this process's own pid pass.
PID_ARG0 = {'prlimit64': 302, 'sched_setparam': 142, 'sched_getparam': 143, 'sched_setscheduler': 144,
            'sched_getscheduler': 145, 'sched_rr_get_interval': 148, 'sched_setaffinity': 203,
            'sched_getaffinity': 204, 'sched_setattr': 314, 'sched_getattr': 315, 'getpgid': 121, 'getsid': 124}
PRIO = {'getpriority': 140, 'setpriority': 141}         # only PRIO_PROCESS for this process (PRIO_USER = all of the uid)
IOPRIO = {'ioprio_get': 252, 'ioprio_set': 251}         # only IOPRIO_WHO_PROCESS for this process
# fcntl/ioctl commands refused: F_SETOWN / F_SETOWN_EX / F_SETSIG and FIOSETOWN / SIOCSPGRP send SIGIO to a chosen
# process (Landlock ABI >= 6 also scopes these signals); F_SETLEASE would make the harness's own open() of a work
# file block for the lease-break time (45 s by default).
FCNTL_DENY = (8, 15, 10, 1024)
IOCTL_DENY = (0x8901, 0x8902)
EPERM, ENOSYS = 1, 38
AUDIT_ARCH_X86_64 = 0xC000003E
RET_KILL_PROCESS, RET_ERRNO, RET_ALLOW = 0x80000000, 0x00050000, 0x7FFF0000
BPF_LD_W_ABS, BPF_JEQ_K, BPF_JGE_K, BPF_RET_K = 0x20, 0x15, 0x35, 0x06


class LockdownError(Exception):
    pass


def landlock_abi():
    r = libc.syscall(NR_LANDLOCK_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    return int(r) if r >= 0 else 0


def _landlock(ro, rw, abi):
    fs = (1 << 13) - 1
    if abi >= 2:
        fs |= FS_REFER
    if abi >= 3:
        fs |= FS_TRUNCATE
    if abi >= 5:
        fs |= FS_IOCTL_DEV
    net = (NET_BIND_TCP | NET_CONNECT_TCP) if abi >= 4 else 0
    scoped = (SCOPE_ABSTRACT_UNIX | SCOPE_SIGNAL) if abi >= 6 else 0
    size = 24 if abi >= 6 else (16 if abi >= 4 else 8)
    attr = ctypes.create_string_buffer(struct.pack('<QQQ', fs, net, scoped)[:size], size)
    rfd = libc.syscall(NR_LANDLOCK_CREATE, attr, ctypes.c_size_t(size), ctypes.c_uint32(0))
    if rfd < 0:
        raise LockdownError(f'landlock_create_ruleset failed (errno {ctypes.get_errno()})')
    rules = []
    try:
        for paths, rights in ((ro, READ), (rw, WRITE)):
            for p in paths:
                if not os.path.exists(p):
                    continue
                fd = os.open(p, os.O_PATH | os.O_CLOEXEC)
                try:
                    allowed = rights & fs
                    if not os.path.isdir(p):
                        allowed &= FILE_RIGHTS
                    buf = ctypes.create_string_buffer(struct.pack('<Qi', allowed, fd), 12)
                    if libc.syscall(NR_LANDLOCK_ADD_RULE, ctypes.c_int(rfd), ctypes.c_int(1), buf,
                                    ctypes.c_uint32(0)) < 0:
                        raise LockdownError(f'landlock_add_rule failed for a path (errno {ctypes.get_errno()})')
                    rules.append(p)
                finally:
                    os.close(fd)
        if libc.syscall(NR_LANDLOCK_RESTRICT, ctypes.c_int(rfd), ctypes.c_uint32(0)) < 0:
            raise LockdownError(f'landlock_restrict_self failed (errno {ctypes.get_errno()})')
    finally:
        os.close(rfd)
    return {'abi': abi, 'fs': fs, 'net': net, 'scoped': scoped, 'rules': len(rules)}


class _SockFilter(ctypes.Structure):
    _fields_ = [('code', ctypes.c_uint16), ('jt', ctypes.c_uint8), ('jf', ctypes.c_uint8), ('k', ctypes.c_uint32)]


class _SockFprog(ctypes.Structure):
    _fields_ = [('len', ctypes.c_uint16), ('filter', ctypes.POINTER(_SockFilter))]


def _arg_block(nr, conds, err=EPERM):
    """Instructions for one syscall whose arguments are checked: conds [(argument index, values, 'allow'|'deny')], all
    must pass (the low 32 bits are compared: every checked argument is an int or a pid_t). ALLOW or ERRNO."""
    code, fix, starts = [], [], []
    for i, (idx, values, kind) in enumerate(conds):
        starts.append(len(code))
        code.append([BPF_LD_W_ABS, 0, 0, 16 + 8 * idx])
        values = list(values)
        for j, v in enumerate(values):
            last = j == len(values) - 1
            if kind == 'allow':
                fix.append((len(code), 1, i + 1))                    # a match passes this condition
                if last:
                    fix.append((len(code), 2, 'bad'))
            else:
                fix.append((len(code), 1, 'bad'))
                if last:
                    fix.append((len(code), 2, i + 1))
            code.append([BPF_JEQ_K, 0, 0, v & 0xFFFFFFFF])
    starts.append(len(code))
    code.append([BPF_RET_K, 0, 0, RET_ALLOW])
    bad = len(code)
    code.append([BPF_RET_K, 0, 0, RET_ERRNO | err])
    for pos, field, target in fix:
        code[pos][field] = (bad if target == 'bad' else starts[target]) - pos - 1
    return [(BPF_JEQ_K, 0, len(code), nr)] + [tuple(c) for c in code]


def seccomp_program(pid):
    """The filter as (code, jt, jf, k) tuples."""
    p = [(BPF_LD_W_ABS, 0, 0, 4),                       # arch
         (BPF_JEQ_K, 1, 0, AUDIT_ARCH_X86_64),
         (BPF_RET_K, 0, 0, RET_KILL_PROCESS),
         (BPF_LD_W_ABS, 0, 0, 0),                       # syscall number
         (BPF_JGE_K, 0, 1, 0x40000000),                 # x32 ABI
         (BPF_RET_K, 0, 0, RET_KILL_PROCESS)]
    for name, nr in sorted(DENY.items(), key=lambda x: x[1]):
        err = ENOSYS if name in ENOSYS_INSTEAD else EPERM
        p += [(BPF_JEQ_K, 0, 1, nr), (BPF_RET_K, 0, 0, RET_ERRNO | err)]
    for nr in SELF_ONLY.values():                         # signals: to this process only
        p += _arg_block(nr, [(0, [pid], 'allow')])
    for nr in PID_ARG0.values():                          # other processes' limits, priority, CPUs: this one only
        p += _arg_block(nr, [(0, [0, pid], 'allow')])
    for nr in PRIO.values():
        p += _arg_block(nr, [(0, [0], 'allow'), (1, [0, pid], 'allow')])
    for nr in IOPRIO.values():
        p += _arg_block(nr, [(0, [1], 'allow'), (1, [0, pid], 'allow')])
    p += _arg_block(72, [(1, FCNTL_DENY, 'deny')])        # fcntl
    p += _arg_block(16, [(1, IOCTL_DENY, 'deny')])        # ioctl
    p.append((BPF_RET_K, 0, 0, RET_ALLOW))
    return p


def _seccomp(pid):
    prog = seccomp_program(pid)
    arr = (_SockFilter * len(prog))(*[_SockFilter(*x) for x in prog])
    fprog = _SockFprog(len(prog), ctypes.cast(arr, ctypes.POINTER(_SockFilter)))
    if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.addressof(fprog), 0, 0) != 0:
        raise LockdownError(f'seccomp filter refused (errno {ctypes.get_errno()})')
    return len(prog)


def _fsuid_fsgid():
    """The filesystem uid and gid (setfsuid/setfsgid with an invalid id change nothing and return the current one)."""
    return libc.setfsuid(0xFFFFFFFF) & 0xFFFFFFFF, libc.setfsgid(0xFFFFFFFF) & 0xFFFFFFFF


def check_identity(identity):
    """S33 (PREREG_P22 section 4.2): the process must already run as its slot's uid and gid, every id equal
    (real, effective, saved, filesystem), with no supplementary group, and never as root or a trusted uid. Nothing is
    dropped here: a process that is not exactly the slot's identity is refused. Returns None if it holds, else why
    not."""
    if not isinstance(identity, dict) or set(identity) != {'uid', 'gid', 'forbid'}:
        return 'S33 identity: a malformed identity'
    uid, gid, forbid = identity['uid'], identity['gid'], identity['forbid']
    if type(uid) is not int or type(gid) is not int or not isinstance(forbid, list) or \
            not all(type(f) is int for f in forbid):
        return 'S33 identity: a malformed identity'
    if uid == 0 or gid == 0 or uid in forbid or gid in forbid:
        return f'S33 identity: uid {uid} or gid {gid} is root or a trusted id'
    ru, rg, groups, fs = os.getresuid(), os.getresgid(), os.getgroups(), _fsuid_fsgid()
    if ru != (uid, uid, uid) or rg != (gid, gid, gid) or fs != (uid, gid):
        return f'S33 identity: runs as uids {list(ru)}, gids {list(rg)}, fs {list(fs)}, not {uid}/{gid}'
    if groups:
        return f'S33 identity: supplementary groups {groups}'
    return None


def apply(ro, rw, limits=None, require_landlock=True, identity=None):
    """Lock this process down. Raises LockdownError (the caller exits; the harness then refuses to run).
    identity (S33 mode): {'uid', 'gid', 'forbid'}; the process must already be exactly that identity
    (check_identity), and the root drop to 65534 below never runs."""
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise LockdownError('lockdown supports Linux x86_64 only')
    if identity is not None:
        why = check_identity(identity)
        if why:
            raise LockdownError(why)
    lim = {'as_bytes': 2 << 30, 'cpu_s': 3600, 'fsize_bytes': 64 << 20, 'nofile': 64}
    lim.update(limits or {})
    for res, val in ((resource.RLIMIT_AS, lim['as_bytes']), (resource.RLIMIT_CPU, lim['cpu_s']),
                     (resource.RLIMIT_FSIZE, lim['fsize_bytes']), (resource.RLIMIT_NOFILE, lim['nofile']),
                     (resource.RLIMIT_CORE, 0)):
        soft, hard = resource.getrlimit(res)
        val = val if hard == resource.RLIM_INFINITY else min(val, hard)
        resource.setrlimit(res, (val, val))
    if os.geteuid() == 0:                                  # Vast boxes run as root: drop to nobody
        if identity is not None:                           # S33: checked above; never reached (defence in depth)
            raise LockdownError('S33 identity: runs as root')
        os.setgroups([])
        os.setresgid(65534, 65534, 65534)
        os.setresuid(65534, 65534, 65534)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise LockdownError('no_new_privs refused')
    libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)
    abi = landlock_abi()
    ll = None
    if abi >= 1:
        ll = _landlock(ro, rw, abi)
    elif require_landlock:
        raise LockdownError('Landlock is not available on this kernel')
    n = _seccomp(os.getpid())
    return {'landlock': ll, 'seccomp_instructions': n, 'uid': os.getuid(), 'limits': lim,
            'ids': {'resuid': list(os.getresuid()), 'resgid': list(os.getresgid()), 'groups': os.getgroups()}}
