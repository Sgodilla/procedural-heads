"""The box start (PREREG_P22 sections 3.2, 3.5, 3.13 and 5.5): the only code that runs as root.

    start.sh -> python -I -B start_box.py --slots K --code DIR --agent DIR --manifest FILE -- RUNNER ARG...

Root holds for this process only. In order: refuse (euid 0, x86_64, not WSL, the agent tree's manifest), host facts,
the budget (K never lowered), the scrub, identities, GPU device group, layout, one keeper per slot (as E_i, under the
floor), the self-test as T_a through every keeper plus the cross-slot probe, start.json, the runner as T_a, and a last
check that no process this script started runs as root. Exit codes (section 5.5): 0 ok, 1 self-test, 2 usage,
3 host, 4 budget, 5 identities, 6 layout, 7 keepers, 8 scrub, 9 a root process left.

Every path it writes lies under --root (production "/"; the namespace tests use a tmpfs). It prints one JSON summary:
paths, pids, counts and the names of scrubbed variables, never a value of any.
"""
import argparse
import grp  # noqa: F401  (kept for operators reading group names in the summary)
import hashlib
import json
import os
import platform
import select
import socket
import stat
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import drop  # noqa: E402
import envscrub  # noqa: E402
import host_probe  # noqa: E402
import keeper_proto as KP  # noqa: E402
import policy  # noqa: E402
import trusted_exec  # noqa: E402

EXIT = {'ok': 0, 'selftest': 1, 'usage': 2, 'host': 3, 'budget': 4, 'ids': 5, 'layout': 6, 'keepers': 7,
        'scrub': 8, 'root_left': 9, 'runner': 10}
RUNNER_EXEC_S = 30.0          # the runner must reach its exec within this, or the start is refused (exit 10)
AGENT_FILES = ('sandbox_child.py', 'lockdown.py', 'slot_keeper.py', 'keeper_proto.py')


class Refused(Exception):
    def __init__(self, code, why):
        super().__init__(why)
        self.code = code


def P(root, *parts):
    return os.path.join(root, *[p.lstrip('/') for p in parts])


def paths(root, k):
    out = {'var': P(root, 'var/chargen'), 'serve': P(root, 'var/chargen/serve'), 'h3': P(root, 'var/chargen/h3'),
           'slots': P(root, 'var/chargen/slots'), 'run': P(root, 'run/chargen'), 'ctl': P(root, 'run/chargen/ctl'),
           'run_slots': P(root, 'run/chargen/slots'), 'start_json': P(root, 'run/chargen/start.json')}
    out['slot'] = [P(root, f'var/chargen/slots/{i}') for i in range(k)]
    out['sessions'] = [P(root, f'var/chargen/slots/{i}/sessions') for i in range(k)]
    out['lock'] = [P(root, f'run/chargen/slots/{i}/slot.lock') for i in range(k)]
    return out


# ------------------------------------------------------------------------------------------------ step 0: refuse
def refuse_host():
    if os.geteuid() != 0:
        raise Refused('host', 'start_box runs as root')
    if platform.machine() != 'x86_64':
        raise Refused('host', 'x86_64 only')
    try:
        with open('/proc/version') as f:
            v = f.read().lower()
    except OSError:
        v = ''
    if 'microsoft' in v or 'wsl' in v:
        raise Refused('host', 'WSL is not a box')


def check_manifest(agent, manifest):
    """Every file the manifest names has its sha256, and the agent tree holds no other .py file (a planted module
    would be imported by agent processes before their lockdown)."""
    try:
        with open(manifest, 'rb') as f:
            want = json.loads(f.read(1 << 20))
    except (OSError, ValueError):
        raise Refused('host', 'no readable manifest') from None
    if not isinstance(want, dict) or not want:
        raise Refused('host', 'the manifest is not a non-empty object')
    seen = set()
    for dp, _dns, fns in os.walk(agent):
        for n in fns:
            if n.endswith('.py'):
                seen.add(os.path.relpath(os.path.join(dp, n), agent))
    if seen - set(want):
        raise Refused('host', f'{len(seen - set(want))} agent-tree file(s) not in the manifest')
    for rel, sha in want.items():
        try:
            with open(os.path.join(agent, rel), 'rb') as f:
                got = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            raise Refused('host', f'manifest file missing: {rel}') from None
        if got != sha:
            raise Refused('host', f'manifest mismatch: {rel}')


# ------------------------------------------------------------------------------------------- steps 1-2: host, budget
def host_facts():
    facts = host_probe.facts()
    cls = policy.classify_host(facts)
    if cls.get('ok') is not True:
        raise Refused('host', 'host refused: ' + ', '.join(cls.get('refusals') or ['?']))
    facts['flags'] = cls.get('flags') or []
    return facts


def check_budget(facts, k):
    kb = facts.get('mem_total_kb')
    b = policy.budget(facts.get('cgroup') or {}, k, host_cpus=os.cpu_count(), host_mem=kb * 1024 if kb else None)
    if not b['ok']:
        raise Refused('budget', '; '.join(b['why']))
    return b


# ------------------------------------------------------------------------------------------------ step 3: scrub
def scrub(root, ta):
    """envscrub.scrub_plan on /etc/environment, /root and the profile files: modes and owners only. Then a T_a probe
    process must be refused /etc/environment and every file that names a secret-like variable. Returns the changed
    paths and the secret-like variable names found (names only, never a value)."""
    logical = ['/etc/environment', '/root', *envscrub.PROFILE_FILES]
    for d in envscrub.PROFILE_DIRS:
        try:
            logical += [os.path.join(d, n) for n in sorted(os.listdir(P(root, d)))]
        except OSError:
            pass
    files = {}
    for lp in logical:
        p = P(root, lp)
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode):
            continue
        text = None
        if stat.S_ISREG(st.st_mode):
            with open(p, 'r', errors='replace') as f:
                text = f.read(1 << 20)
        files[lp] = (st.st_mode, st.st_uid, st.st_gid, text)
    plan = envscrub.scrub_plan(files)
    for item in plan:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | (os.O_DIRECTORY if item['path'] == '/root' else 0)
        fd = os.open(P(root, item['path']), flags)
        try:
            if item.get('chown'):
                os.fchown(fd, *item['chown'])
            os.fchmod(fd, item['chmod'])
        finally:
            os.close(fd)
    names = sorted({n for (_m, _u, _g, t) in files.values() if t for n in envscrub.secret_names_in_text(t)})
    closed = [P(root, lp) for lp, (_m, _u, _g, t) in files.items()
              if lp == '/etc/environment' or (t and envscrub.secret_names_in_text(t))]
    bad = probe_as(ta, ta, [], lambda: [p for p in closed if _readable(p)])
    if bad is None or bad:
        raise Refused('scrub', f'{len(bad or [0])} scrubbed file(s) still readable by T_a (or the probe failed)')
    return {'changed': [x['path'] for x in plan], 'names': names}


def _readable(path):
    try:
        with open(path, 'rb') as f:
            f.read(1)
        return True
    except OSError:
        return False


def probe_as(uid, gid, groups, fn, timeout=30.0):
    """Run fn() in a forked child dropped to uid/gid/groups; its JSON result comes back through a pipe."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(r)
            drop.drop(uid, gid, groups)
            out = json.dumps(fn()).encode()
            os.write(w, out[:1 << 20])
        finally:
            os._exit(0)
    os.close(w)
    data = b''
    t = time.monotonic() + timeout
    while time.monotonic() < t:
        b = os.read(r, 1 << 16)
        if not b:
            break
        data += b
    os.close(r)
    os.waitpid(pid, 0)
    return json.loads(data or b'null')


# ---------------------------------------------------------------------------------------------- step 4: identities
def identities(root, table):
    used_u, used_g = set(), set()
    for f, s in (('/etc/passwd', used_u), ('/etc/group', used_g)):
        try:
            with open(P(root, f)) as fh:
                s |= set(policy.ids_in_passwd(fh.read()))
        except OSError:
            pass
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                with open(f'/proc/{d}/status') as fh:
                    for line in fh:
                        if line.startswith('Uid:'):
                            used_u |= {int(x) for x in line.split()[1:]}
            except OSError:
                pass
    probs = policy.table_problems(table, used_u, used_g)
    if probs:
        raise Refused('ids', '; '.join(probs))
    os.makedirs(P(root, '/etc'), exist_ok=True)
    with open(P(root, '/etc/passwd'), 'a') as fh:
        for uid in (policy.T_A, policy.T_H):
            fh.write(f'{policy.NAMES[uid]}:x:{uid}:{uid}::/nonexistent:/usr/sbin/nologin\n')
    with open(P(root, '/etc/group'), 'a') as fh:
        for gid in (policy.T_A, policy.T_H, policy.GID_GPU, policy.GID_CODE):
            fh.write(f'{policy.NAMES[gid]}:x:{gid}:\n')


# ---------------------------------------------------------------------------------------------- step 5: GPU group
def gpu_group(root):
    out = {}
    for d in ('/dev', '/dev/dri'):
        try:
            names = sorted(os.listdir(P(root, d)))
        except OSError:
            continue
        for n in names:
            if d == '/dev' and not n.startswith('nvidia'):
                continue
            p = os.path.join(P(root, d), n)
            try:
                st = os.lstat(p)
                if stat.S_ISLNK(st.st_mode) or stat.S_ISDIR(st.st_mode):
                    continue
                os.lchown(p, -1, policy.GID_GPU)
                os.chmod(p, 0o660)
                out[os.path.join(d, n)] = 'ok'
            except OSError as e:
                out[os.path.join(d, n)] = type(e).__name__        # allowed (Landlock covers agents); reported
    return out


# ------------------------------------------------------------------------------------------------ step 6: layout
def _mk(path, uid, gid, mode):
    os.makedirs(path, exist_ok=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        os.fchown(fd, uid, gid)
        os.fchmod(fd, mode)
    finally:
        os.close(fd)


def _tree(top, uid, gid, dmode, fmode, xmode):
    for dp, dns, fns in os.walk(top):
        _mk(dp, uid, gid, dmode)
        for n in fns:
            p = os.path.join(dp, n)
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise Refused('layout', f'not a regular file in a code tree: {os.path.relpath(p, top)}')
            os.lchown(p, uid, gid)
            os.chmod(p, xmode if st.st_mode & 0o111 else fmode)


def layout(root, k, table, code, agent):
    pa = paths(root, k)
    _tree(code, 0, policy.GID_CODE, 0o750, 0o640, 0o750)
    _tree(agent, 0, 0, 0o755, 0o644, 0o755)
    for d in ('var', 'slots', 'run', 'run_slots'):
        _mk(pa[d], 0, 0, 0o711)
    _mk(pa['serve'], policy.T_A, policy.T_A, 0o700)
    _mk(pa['h3'], policy.T_H, policy.T_H, 0o700)
    _mk(pa['ctl'], policy.T_A, policy.T_A, 0o700)
    for row in table:
        i = row['slot']
        _mk(pa['slot'][i], policy.T_A, row['gid'], 0o710)
        _mk(pa['sessions'][i], policy.T_A, row['gid'], 0o2710)       # setgid: episode roots take G_i
        _mk(os.path.dirname(pa['lock'][i]), policy.T_A, policy.T_A, 0o700)
    return pa


# ------------------------------------------------------------------------------------------------ step 7: keepers
def start_keepers(root, table, agent, pa, python, abi=None):
    keepers = []
    for row in table:
        i, uid, gid = row['slot'], row['uid'], row['gid']
        runner_end, keeper_end = KP.pair()
        pid = os.fork()
        if pid == 0:
            try:
                runner_end.close()
                fd = keeper_end.fileno()
                os.set_inheritable(fd, True)
                os.closerange(3, fd)
                os.closerange(fd + 1, 1 << 16)
                drop.drop(uid, gid, [], umask=0o007)
                env = {'PATH': envscrub.FIXED_PATH, 'LANG': 'C.UTF-8'}
                os.execve(python, [python, '-I', '-B', os.path.join(agent, 'trusted_exec.py'), '--',
                                   python, '-I', '-B', os.path.join(agent, 'slot_keeper.py'), '--slot', str(i),
                                   '--fd', str(fd), '--slot-base', pa['slot'][i], '--serve-uid', str(policy.T_A),
                                   '--child', os.path.join(agent, 'sandbox_child.py')], env)
            finally:
                os._exit(127)
        keeper_end.close()
        keepers.append({'slot': i, 'uid': uid, 'gid': gid, 'pid': pid, 'chan': runner_end})
    for kp in keepers:                                 # hello (the reply is checked), then the full status
        try:
            KP.send(kp['chan'], {'op': 'hello'})
            obj, _ = KP.recv(kp['chan'], nfds=0, timeout=30.0)
        except (OSError, EOFError, KP.ProtoError) as e:
            stop_keepers(keepers)
            raise Refused('keepers', f'slot {kp["slot"]}: no hello ({type(e).__name__})') from None
        if not isinstance(obj, dict) or obj.get('ok') is not True or obj.get('pid') != kp['pid']:
            stop_keepers(keepers)
            raise Refused('keepers', f'slot {kp["slot"]}: no valid hello')
        with open(f'/proc/{kp["pid"]}/status') as f:
            text = f.read()
        probs = drop.identity_problems(text, kp['uid'], kp['gid'], ())
        st = drop.status_fields(text)
        if st.get('Seccomp', '').strip() != '2':
            probs.append('the floor is not on (Seccomp is not 2)')
        probs += policy.keeper_landlock_problems(obj.get('landlock'), abi)     # T12 must: its own domain
        if probs:
            stop_keepers(keepers)
            raise Refused('keepers', f'slot {kp["slot"]}: ' + '; '.join(probs))
        kp['landlock'] = obj['landlock']
    return keepers


def stop_keepers(keepers):
    for kp in keepers:
        try:
            os.kill(kp['pid'], 9)                       # by pid only
        except ProcessLookupError:
            pass
        try:
            os.waitpid(kp['pid'], 0)
        except ChildProcessError:
            pass


# ---------------------------------------------------------------------------------------------- step 8: self-test
def selftest(root, k, table, code, agent, pa, keepers, cross=True):
    """As T_a (groups G_0..G_{K-1}, gpu, code; under the floor): sandbox.box_self_test through every slot's keeper,
    then the cross-slot probe (slot 0's probe child must be refused slot 1's sessions folder, and the reverse). Each
    child sees exactly one keeper channel; the report comes back as JSON."""
    groups = [r['gid'] for r in table] + [policy.GID_GPU, policy.GID_CODE]
    chans = {kp['slot']: kp['chan'] for kp in keepers}
    proto = os.path.join(code, 'design', 'primitives', 'proto')

    def run():
        trusted_exec.apply_floor()
        os.environ.clear()
        os.environ.update({'PATH': envscrub.FIXED_PATH, 'LANG': 'C.UTF-8', 'CHARGEN_S33': '1', 'CHARGEN_BOX': '1',
                           'CHARGEN_BOX_LOCK': P(root, '/run/chargen/ctl/container.lock'), 'HOME': pa['serve'],
                           'TMPDIR': pa['serve']})
        sys.path[:0] = [proto, HERE]
        import sandbox
        import slots
        out = {'slots': {}, 'cross_slot_probe': None}
        for row in table:
            i = row['slot']
            other = pa['sessions'][(i + 1) % k] if cross and k > 1 else None
            kp = slots.Keeper(chans[i], i, row['uid'], row['gid'], sessions=pa['sessions'][i],
                              lock_path=pa['lock'][i], forbid=(policy.T_A, policy.T_H), other_slot=other,
                              agent_dir=agent)
            try:
                kp.hello()
                sess = kp.session()
                rep = sandbox.box_self_test(session=sess, force=True)    # verify() refuses unless the
                out['slots'][i] = {'ok': rep.get('ok') is True, 'child_uid': rep.get('child_uid'),   # other-slot
                                   'other_slot': other}                                          # probe was refused
                sess.end()
            except Exception as e:                      # SandboxError, KeeperError: the slot fails
                out['slots'][i] = {'ok': False, 'why': f'{type(e).__name__}: {str(e)[:300]}'}
        if cross and k > 1:
            out['cross_slot_probe'] = 'pass' if all(v['ok'] and v.get('other_slot') for v in
                                                    out['slots'].values()) else 'fail'
        return out
    return probe_as(policy.T_A, policy.T_A, groups, run, timeout=600.0)


def write_start_json(pa, rep):
    data = json.dumps(rep, indent=1, sort_keys=True).encode()
    tmp = pa['start_json'] + '.tmp'
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o640)
    try:
        os.write(fd, data)
        os.fchown(fd, 0, policy.GID_CODE)
        os.fchmod(fd, 0o640)
    finally:
        os.close(fd)
    os.replace(tmp, pa['start_json'])


# ------------------------------------------------------------------------------------------------ step 9: runner
def start_runner(root, table, pa, keepers, argv, python):
    groups = [r['gid'] for r in table] + [policy.GID_GPU, policy.GID_CODE]
    fds = {kp['slot']: kp['chan'].fileno() for kp in keepers}
    env = envscrub.trusted_env(os.environ, pa['serve'], {
        'CHARGEN_S33': '1', 'CHARGEN_BOX': '1', 'CHARGEN_BOX_LOCK': P(root, '/run/chargen/ctl/container.lock'),
        'CHARGEN_KEEPER_FDS': ','.join(f'{i}:{fd}' for i, fd in sorted(fds.items())),
        'CHARGEN_START_JSON': pa['start_json'], 'TMPDIR': pa['serve']})
    rfd, wfd = os.pipe2(os.O_CLOEXEC)         # wfd closes at the exec: after the drop, never before (the error pipe)
    pid = os.fork()
    if pid == 0:
        try:
            os.close(rfd)
            for fd in fds.values():
                os.set_inheritable(fd, True)
            keep = sorted([*fds.values(), wfd])
            lo = 3
            for fd in keep:
                os.closerange(lo, fd)
                lo = fd + 1
            os.closerange(lo, 1 << 16)
            drop.drop(policy.T_A, policy.T_A, groups, umask=0o027)
            os.execve(argv[0], argv, env)
        finally:
            try:
                os.write(wfd, b'!')                 # any way out but the exec says so before the exit
            finally:
                os._exit(127)
    os.close(wfd)
    try:                                        # EOF means the exec (root_children read the runner's uid
        waiter = select.poll()                  # before its drop and refused a good start); any data means the
        waiter.register(rfd, select.POLLIN)     # child failed before it (subprocess's error pipe: EOF can come
        end = time.monotonic() + RUNNER_EXEC_S  # before a failed child is waitable). poll: no FD_SETSIZE limit
        while True:
            left = end - time.monotonic()
            if left <= 0 or not waiter.poll(left * 1000):
                raise Refused('runner', f'the runner did not reach its exec within {RUNNER_EXEC_S:g} s')
            if not os.read(rfd, 64):
                break
            raise Refused('runner', 'the runner failed before its exec')
    except BaseException:                       # any way out but EOF (a refusal, an error, a signal): the child is
        _kill_wait(pid)                         # killed and reaped here, once (a reaped pid is never signalled)
        raise
    finally:
        os.close(rfd)
    done, status = os.waitpid(pid, os.WNOHANG)
    if done:                                    # a backstop: the runner ended right after its exec
        raise Refused('runner', f'the runner ended before the start finished (wait status {status})')
    return pid


def _kill_wait(pid):
    """SIGKILL our own child by pid, then reap it (its pid cannot be reused before the wait)."""
    try:
        os.kill(pid, 9)
    except OSError:
        pass
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass


# ------------------------------------------------------------------------------------------- step 11: last check
def root_children(pids, proc='/proc'):
    """Pids among those this script started, and their descendants, that run as uid 0 (any of the four uids), or that
    cannot be checked while they live (fail closed; the S33 final check of 16 Nov, SHOULD 1). The uid is tested right
    after the status read. Every thread's children file is walked: a child forked by another thread is listed under
    that thread. A pid that is gone is skipped; a live pid, or a live thread, whose status or children cannot be read
    counts as bad (a kernel without CONFIG_PROC_CHILDREN refuses every start)."""
    bad, todo, seen = [], list(pids), set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        base = f'{proc}/{p}'
        try:
            with open(f'{base}/status') as f:
                st = drop.status_fields(f.read())
        except (OSError, ValueError):
            if os.path.exists(base):
                bad.append(p)
            continue
        if '0' in (st.get('Uid') or '0').split():
            bad.append(p)
        try:
            tids = os.listdir(f'{base}/task')
        except OSError:
            if os.path.exists(base) and p not in bad:
                bad.append(p)
            continue
        for t in tids:
            try:
                with open(f'{base}/task/{t}/children') as f:
                    todo += [int(x) for x in f.read().split()]
            except (OSError, ValueError):
                if os.path.exists(f'{base}/task/{t}') and p not in bad:
                    bad.append(p)
    return bad


def run(a):
    k, root = a.slots, a.root
    refuse_host()
    check_manifest(a.agent, a.manifest)
    facts = host_facts()
    bud = check_budget(facts, k)
    table = policy.slot_table(k)
    scrubbed = scrub(root, policy.T_A)
    identities(root, table)
    gpu = gpu_group(root)
    pa = layout(root, k, table, a.code, a.agent)
    keepers = start_keepers(root, table, a.agent, pa, a.python, facts.get('landlock_abi'))
    try:
        st = selftest(root, k, table, a.code, a.agent, pa, keepers)
    except Exception as e:
        stop_keepers(keepers)
        raise Refused('selftest', f'the self-test broke ({type(e).__name__})') from None
    ok = isinstance(st, dict) and all(v.get('ok') for v in (st.get('slots') or {}).values()) and \
        len(st.get('slots') or {}) == k
    rep = {'s33_ok': ok, 'cross_slot_probe': (st or {}).get('cross_slot_probe'), 'slots': k,
           'per_slot_locks': bool(ok and (k == 1 or (st or {}).get('cross_slot_probe') == 'pass')),
           'slot_table': table, 'paths': {x: pa[x] for x in ('serve', 'run', 'start_json')},
           'sessions': pa['sessions'], 'locks': pa['lock'], 'agent': a.agent,
           'keepers': [{'slot': kp['slot'], 'pid': kp['pid'], 'landlock': kp['landlock']} for kp in keepers],
           'gpu': gpu,
           'budget': {x: bud[x] for x in ('k', 'k_max')}, 'scrubbed': scrubbed, 'selftest': st}
    write_start_json(pa, rep)
    if not ok:
        stop_keepers(keepers)
        raise Refused('selftest', 'the S33 self-test failed on a slot')
    try:
        runner = start_runner(root, table, pa, keepers, a.runner, a.python)
    except BaseException:                               # a refusal, an error or a signal: no keeper is left running
        stop_keepers(keepers)
        raise
    for kp in keepers:
        kp['chan'].close()                              # root keeps no keeper channel
    bad = root_children([runner] + [kp['pid'] for kp in keepers])
    if bad:
        for p in [*bad, runner]:                        # by pid: nothing of a refused start keeps running
            try:
                os.kill(p, 9)
            except OSError:                             # gone (or, never as root, refused): go on to the rest
                pass
        try:
            os.waitpid(runner, 0)
        except ChildProcessError:
            pass
        stop_keepers(keepers)
        raise Refused('root_left', f'{len(bad)} process(es) started here run as root or could not be checked')
    rep['runner_pid'] = runner
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog='start_box.py')
    ap.add_argument('--slots', type=int, required=True)
    ap.add_argument('--code', required=True)
    ap.add_argument('--agent', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--root', default='/')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('runner', nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.runner[:1] == ['--']:
        a.runner = a.runner[1:]
    if not a.runner:
        print(json.dumps({'ok': False, 'exit': EXIT['usage'], 'why': 'no runner given'}))
        return EXIT['usage']
    try:
        rep = run(a)
    except Refused as e:
        print(json.dumps({'ok': False, 'exit': EXIT[e.code], 'why': str(e)[:500]}))
        return EXIT[e.code]
    except policy.PolicyError as e:
        print(json.dumps({'ok': False, 'exit': EXIT['usage'], 'why': str(e)[:500]}))
        return EXIT['usage']
    print(json.dumps(dict(rep, ok=True, exit=0), default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
