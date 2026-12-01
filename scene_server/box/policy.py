"""Box policy for per-episode isolation (SPEC S33; PREREG_P22 draft 1 sections 3.1, 3.12, 6). Pure: standard
library only, no system calls. start_box.py and the runner apply what these functions decide.

  identities   the trusted uids (T_a serves agents, T_h holds reserved H3 files), the gpu and code groups, and one uid
               and group per slot; every id is checked free on the host before use
  host         a host without Landlock (ABI 0), below kernel 5.13, without seccomp filters or not x86_64 is refused,
               with no fallback; a 'hiveos' kernel name is flagged, the ABI decides
  budget       K slots must fit the container's pids.max, memory.max and cpu.max (never nproc); a K that does not fit
               is refused, never lowered
"""
import re

T_A, T_H, GID_GPU, GID_CODE = 61000, 61001, 61002, 61003
NAMES = {T_A: 'chargen-serve', T_H: 'chargen-h3', GID_GPU: 'chargen-gpu', GID_CODE: 'chargen-code'}
SLOT_BASE, MAX_SLOTS = 61100, 64
RESERVED = (0, 65534)                      # root and nobody: never a slot or a trusted uid
MIN_KERNEL = (5, 13)
MIN_LANDLOCK_ABI = 1
# Draft constants until P23's C13 measurements pin them (PREREG draft 1).
PER_EPISODE = {'tasks': 96, 'mem_bytes': 6 << 30, 'cpus': 2.0}
RESERVE = {'tasks': 512, 'mem_bytes': 8 << 30, 'cpus': 2.0}


class PolicyError(Exception):
    pass


# --------------------------------------------------------------------------------------------- identities
def slot_table(k):
    """K slots: slot i runs as uid and gid SLOT_BASE + i, with no supplementary group."""
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_SLOTS:
        raise PolicyError(f'slots: an int from 1 to {MAX_SLOTS}')
    return [{'slot': i, 'uid': SLOT_BASE + i, 'gid': SLOT_BASE + i} for i in range(k)]


def trusted_ids():
    return {'uids': [T_A, T_H], 'gids': [T_A, T_H, GID_GPU, GID_CODE]}


def table_problems(table, used_uids=(), used_gids=()):
    """Problems with a slot table: ids out of range, shared, reserved, trusted, or already used on the host
    (used_uids/used_gids: from /etc/passwd, /etc/group and running processes)."""
    probs = []
    trusted = set(trusted_ids()['uids']) | set(trusted_ids()['gids'])
    seen_u, seen_g = set(), set()
    if not isinstance(table, list) or not table:
        return ['the slot table is empty']
    for i, row in enumerate(table):
        if not isinstance(row, dict):
            probs.append(f'slot {i}: malformed row')
            continue
        u, g = row.get('uid'), row.get('gid')
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in (u, g)) or row.get('slot') != i:
            probs.append(f'slot {i}: malformed row')
            continue
        if not (SLOT_BASE <= u < SLOT_BASE + MAX_SLOTS and SLOT_BASE <= g < SLOT_BASE + MAX_SLOTS):
            probs.append(f'slot {i}: uid {u} / gid {g} outside {SLOT_BASE}-{SLOT_BASE + MAX_SLOTS - 1}')
        if u in RESERVED or g in RESERVED:
            probs.append(f'slot {i}: a reserved id (0 or 65534)')
        if u in trusted or g in trusted:
            probs.append(f'slot {i}: a trusted id')
        if u in seen_u:
            probs.append(f'slot {i}: uid {u} shared with another slot')
        if g in seen_g:
            probs.append(f'slot {i}: gid {g} shared with another slot')
        seen_u.add(u)
        seen_g.add(g)
    for u in sorted(seen_u & set(used_uids)):
        probs.append(f'uid {u} is already in use on this host')
    for g in sorted(seen_g & set(used_gids)):
        probs.append(f'gid {g} is already in use on this host')
    for u in sorted(set(trusted_ids()['uids']) & set(used_uids)):
        probs.append(f'trusted uid {u} is already in use on this host')
    for g in sorted(set(trusted_ids()['gids']) & set(used_gids)):
        probs.append(f'trusted gid {g} is already in use on this host')
    return probs


def ids_in_passwd(text):
    """uids (field 3) of /etc/passwd lines; gids work the same on /etc/group."""
    out = set()
    for line in text.splitlines():
        f = line.split(':')
        if len(f) >= 3 and f[2].isdigit():
            out.add(int(f[2]))
    return out


# --------------------------------------------------------------------------------------------- host
def parse_kernel(release):
    m = re.match(r'(\d+)\.(\d+)', release or '')
    return (int(m.group(1)), int(m.group(2))) if m else None


def classify_host(facts):
    """facts: host_probe.py's report. Returns {'ok', 'refusals': [codes], 'flags': [...]}. Fail closed: a missing or
    malformed fact refuses."""
    ref, flags = [], []
    kern = parse_kernel(facts.get('kernel'))
    abi = facts.get('landlock_abi')
    if facts.get('machine') != 'x86_64':
        ref.append('not_x86_64')
    if kern is None:
        ref.append('kernel_unknown')
    elif kern < MIN_KERNEL:
        ref.append('kernel_below_5_13')
    if not isinstance(abi, int) or isinstance(abi, bool) or abi < MIN_LANDLOCK_ABI:
        ref.append('HOST_NO_LANDLOCK')
    if facts.get('seccomp_filter') is not True:
        ref.append('no_seccomp_filter')
    if facts.get('wsl') is not False:
        ref.append('wsl_or_unknown')
    if 'hiveos' in str(facts.get('kernel', '')).lower():
        flags.append('hiveos_kernel')
    if isinstance(abi, int) and not isinstance(abi, bool) and 1 <= abi < 6:
        flags.append(f'landlock_abi_{abi}_below_6')
    return {'ok': not ref, 'refusals': ref, 'flags': flags}


# --------------------------------------------------------------------------------------------- the keeper's Landlock
def keeper_landlock_expected(abi):
    """What slot_keeper.restrict reports on a host of Landlock ABI abi (T12 must): every filesystem right of
    that ABI handled (no symlink, fifo, socket or device node anywhere; REFER handled and never granted), TCP bind and
    connect handled from ABI 4, abstract Unix sockets and signals scoped from ABI 6."""
    fs = (1 << 13) - 1
    fs |= (1 << 13) if abi >= 2 else 0
    fs |= (1 << 14) if abi >= 3 else 0
    fs |= (1 << 15) if abi >= 5 else 0
    return {'abi': abi, 'fs': fs, 'net': 3 if abi >= 4 else 0, 'scoped': 3 if abi >= 6 else 0}


def keeper_landlock_problems(report, host_abi):
    """[] if a keeper's hello report shows the domain a host of Landlock ABI host_abi must give it; else what is
    wrong. The report is the keeper's claim: start_box.py checks it before any agent exists, so a keeper that never
    made its domain (or a host without Landlock) is refused."""
    keys = ('abi', 'fs', 'net', 'scoped', 'rules')
    if not isinstance(report, dict) or set(report) != set(keys) or any(type(report[k]) is not int for k in keys):
        return ['the keeper reports no Landlock domain']
    if type(host_abi) is not int or host_abi < MIN_LANDLOCK_ABI:
        return ['the host has no Landlock']
    want = keeper_landlock_expected(host_abi)
    probs = [f'Landlock {k} {report[k]} is not {v}' for k, v in want.items() if report[k] != v]
    if report['rules'] < 4:
        probs.append(f'Landlock: {report["rules"]} rules')
    return probs


# --------------------------------------------------------------------------------------------- budget
def parse_cpu_max(text):
    """cgroup v2 cpu.max: 'max 100000' -> None (no quota), '3000000 100000' -> 30.0 CPUs."""
    parts = (text or '').split()
    if len(parts) != 2:
        raise PolicyError('cpu.max: two fields')
    if parts[0] == 'max':
        return None
    q, p = int(parts[0]), int(parts[1])
    if q <= 0 or p <= 0:
        raise PolicyError('cpu.max: positive numbers')
    return q / p


def parse_max(text):
    """memory.max or pids.max: 'max' -> None (no limit), else an int."""
    t = (text or '').strip()
    if t == 'max':
        return None
    if not t.isdigit():
        raise PolicyError(f'not a cgroup limit: {t[:20]!r}')
    return int(t)


def budget(cg, k, per=None, reserve=None, host_cpus=None, host_mem=None):
    """Does K fit? cg: {'cpu_max', 'memory_max', 'pids_max', 'pids_current'} as read from /sys/fs/cgroup. host_cpus and
    host_mem apply only where the cgroup has no limit. Returns {'ok', 'k', 'k_max', 'why', 'cpus', 'mem', 'pids'}.
    Never lowers K: the caller refuses when ok is false."""
    per = dict(PER_EPISODE, **(per or {}))
    res = dict(RESERVE, **(reserve or {}))
    cpus = parse_cpu_max(cg.get('cpu_max'))
    cpus = cpus if cpus is not None else host_cpus
    mem = parse_max(cg.get('memory_max'))
    mem = mem if mem is not None else host_mem
    pids_max = parse_max(cg.get('pids_max'))
    pids_cur = parse_max(cg.get('pids_current'))
    why, caps = [], []
    if cpus is None or mem is None:
        why.append('no CPU or memory figure (cgroup unlimited and no host figure given)')
    else:
        caps.append(int((cpus - res['cpus']) // per['cpus']))
        caps.append(int((mem - res['mem_bytes']) // per['mem_bytes']))
    if pids_max is not None:
        if pids_cur is None:
            why.append('pids.current unreadable')
        else:
            caps.append(int((pids_max - pids_cur - res['tasks']) // per['tasks']))
    k_max = max(0, min(caps)) if caps and not why else 0
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        why.append('K must be a positive int')
    elif k > k_max:
        why.append(f'K = {k} does not fit: at most {k_max} (cpus {cpus}, memory {mem}, pids.max {pids_max})')
    return {'ok': not why, 'k': k, 'k_max': k_max, 'why': why, 'cpus': cpus, 'mem': mem, 'pids_max': pids_max}
