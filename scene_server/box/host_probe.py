"""Host facts for per-episode isolation (PREREG_P22 draft 1 section 6). Standard library only, one file, so the
box-round layer can pipe it over ssh right after the box starts, before any upload:

    ssh <box> python3 - < host_probe.py            (prints one JSON object; reads only)
    python3 host_probe.py --ns                     (also tries a network namespace in a forked child: start.sh)

The laptop side classifies the facts with policy.classify_host (HOST_NO_LANDLOCK and the other refusals). Nothing
here reads a file's contents except /proc and /sys status files: /etc/environment and /root are stat()ed only.
"""
import ctypes
import glob
import json
import os
import platform
import stat
import sys

NR_LANDLOCK_CREATE = 444
CLONE_NEWNET, CLONE_NEWUSER = 0x40000000, 0x10000000


def _read(path, limit=4096):
    try:
        with open(path) as f:
            return f.read(limit).strip()
    except OSError:
        return None


def _mode(path):
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return {'mode': oct(stat.S_IMODE(st.st_mode)), 'uid': st.st_uid, 'gid': st.st_gid,
            'kind': 'char' if stat.S_ISCHR(st.st_mode) else 'dir' if stat.S_ISDIR(st.st_mode) else 'other'}


def landlock_abi():
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        r = libc.syscall(NR_LANDLOCK_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
        return (int(r), 0) if r >= 0 else (0, ctypes.get_errno())
    except (OSError, AttributeError):
        return 0, -1


def status_fields():
    out = {}
    for line in (_read('/proc/self/status', 1 << 16) or '').splitlines():
        k, _, v = line.partition(':')
        out[k.strip()] = v.strip()
    return out


def mount_of(point):
    for line in (_read('/proc/self/mountinfo', 1 << 20) or '').splitlines():
        f = line.split()
        if len(f) > 9 and f[4] == point:
            sep = f.index('-')
            return {'fstype': f[sep + 1], 'options': f[5], 'super_options': f[sep + 3] if len(f) > sep + 3 else ''}
    return None


def try_unshare(flags):
    """Fork a child that calls unshare(flags) and exits: True if the kernel allowed it."""
    if not hasattr(os, 'unshare'):
        return None
    pid = os.fork()
    if pid == 0:
        try:
            os.unshare(flags)
            os._exit(0)
        except OSError:
            os._exit(1)
        except BaseException:
            os._exit(2)
    _, st = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(st) == 0


def facts(ns=False):
    st = status_fields()
    abi, abi_errno = landlock_abi()
    version = _read('/proc/version') or ''
    cg = '/sys/fs/cgroup'
    out = {
        'kernel': platform.release(), 'machine': platform.machine(), 'python': platform.python_version(),
        'wsl': ('microsoft' in version.lower() or 'wsl' in version.lower()) if version else None,
        'landlock_abi': abi, 'landlock_errno': abi_errno,
        'seccomp_field': 'Seccomp' in st, 'nnp_field': 'NoNewPrivs' in st,
        'seccomp_actions': (_read('/proc/sys/kernel/seccomp/actions_avail') or '').split(),
        'euid': os.geteuid(), 'cap_eff': st.get('CapEff'),
        'max_user_namespaces': _read('/proc/sys/user/max_user_namespaces'),
        'unprivileged_userns_clone': _read('/proc/sys/kernel/unprivileged_userns_clone'),
        'yama_ptrace_scope': _read('/proc/sys/kernel/yama/ptrace_scope'),
        'lsm': _read('/sys/kernel/security/lsm'),
        'proc_mount': mount_of('/proc'),
        'cgroup_mount': mount_of(cg),
        'cgroup': {n.replace('.', '_'): _read(os.path.join(cg, n)) for n in
                   ('cgroup.controllers', 'cgroup.subtree_control', 'cpu.max', 'memory.max', 'pids.max',
                    'pids.current')},
        'self_cgroup': _read('/proc/self/cgroup'),
        'nproc': os.cpu_count(),
        'mem_total_kb': next((int(x.split()[1]) for x in (_read('/proc/meminfo', 1 << 16) or '').splitlines()
                              if x.startswith('MemTotal:')), None),
        'devices': {p: _mode(p) for p in sorted(glob.glob('/dev/nvidia*') + glob.glob('/dev/dri/*'))},
        'dev_shm': _mode('/dev/shm'), 'tmp': _mode('/tmp'),
        'root_dir': _mode('/root'), 'etc_environment': _mode('/etc/environment'),
        'mps': bool(os.environ.get('CUDA_MPS_PIPE_DIRECTORY')) or bool(glob.glob('/tmp/nvidia-mps*')),
    }
    out['seccomp_filter'] = bool(out['seccomp_field'] and {'errno', 'kill_process'} <= set(out['seccomp_actions']))
    if ns:
        out['netns_as_is'] = try_unshare(CLONE_NEWNET)
        out['netns_in_userns'] = try_unshare(CLONE_NEWUSER | CLONE_NEWNET)
    return out


if __name__ == '__main__':
    print(json.dumps(facts(ns='--ns' in sys.argv[1:]), sort_keys=True))
