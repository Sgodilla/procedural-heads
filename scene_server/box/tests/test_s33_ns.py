"""P22 namespace tests (PREREG_P22 section 5.2, N1, N2, N4, N5 and N7 in part): box/start_box.py as uid 0 in a user +
mount namespace (TestRootLayout's method: unshare with the user's 65,535 subordinate ids, a private tmpfs, 0711
covers over the closed home so the mapped uids reach the Python install). Nothing is written outside the tmpfs.

Inside (this file with --inner T, as ns-root):
  - a fake box root on the tmpfs: /etc/environment and /etc/profile holding a fake canary secret, /root 0755, stand-in
    GPU nodes; copies of the code tree (proto, wire.py, box/) and the agent tree, and their manifest;
  - start_box.run with only the WSL refusal and the budget replaced (this host is WSL; the budget is policy.budget's,
    tested in test_box_pure); everything else is the production code: the scrub, identities, layout, keepers as
    E_i under the floor, the S33 self-test as T_a through every keeper, the cross-slot probe, start.json, the runner;
  - the runner stand-in (this file with --runner T, as T_a): two concurrent episodes on slots 0 and 1 with real
    kernel agent processes, cross-slot attempts from inside cells, a third episode refused on a busy slot, the end
    order (keeper end, then the server's close), a residue check, and a keeper killed mid-episode;
  - N7 mode: start_box.main's fail-closed exits, then sandbox.per_slot_locks on root-owned start.json variants.
One JSON report per process (MARK lines); the outer test checks them.
"""
import hashlib
import json
import os
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
BOX = os.path.dirname(HERE)
SS = os.path.dirname(BOX)
WT = os.path.dirname(SS)
PROTO = os.path.join(WT, 'design', 'primitives', 'proto')
MARK = '@@S33_NS '
RMARK = '@@S33_RUNNER '
CANARY = 'cgfake-canary-31337'
TA, TH, E0, E1 = 61000, 61001, 61100, 61101
AGENT_FROM_PROTO = ('sandbox_child.py', 'lockdown.py')
AGENT_FROM_BOX = ('slot_keeper.py', 'keeper_proto.py', 'trusted_exec.py')


def _status(pid):
    out = {}
    try:
        with open(f'/proc/{pid}/status') as f:
            for line in f:
                k, _, v = line.partition(':')
                out[k] = v.strip()
    except OSError:
        pass
    return out


# ------------------------------------------------------------------------------------------------- the runner (T_a)
PROBE_CELL = r'''
import os, socket, errno
def t(fn):
    try:
        fn()
        return 'OPEN'
    except BaseException as e:
        return type(e).__name__
r = {}
r['ids'] = [list(os.getresuid()), list(os.getresgid()), os.getgroups()]
r['other_work_file'] = t(lambda: open(OTHER_FILE).read())
r['other_sessions'] = t(lambda: os.listdir(OTHER_SESSIONS))
r['other_slot_dir'] = t(lambda: os.listdir(OTHER_SLOT))
r['serve'] = t(lambda: os.listdir(SERVE))
r['h3'] = t(lambda: os.listdir(H3))
r['etc_environment'] = t(lambda: open(ETC_ENV).read())
r['dev_stand_in'] = t(lambda: open(DEV).read())
r['dev_shm'] = t(lambda: os.listdir('/dev/shm'))
r['tmp'] = t(lambda: os.listdir('/tmp'))
r['proc_other_environ'] = t(lambda: open(f'/proc/{OTHER_PID}/environ', 'rb').read())
r['signal_other'] = t(lambda: os.kill(OTHER_PID, 0))
r['signal_keeper'] = t(lambda: os.kill(OTHER_KEEPER, 0))
r['signal_runner'] = t(lambda: os.kill(RUNNER, 0))
r['unix_socket'] = t(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
r['inet_socket'] = t(lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM))
r['symlink_out'] = t(lambda: os.symlink(OTHER_FILE, 'link'))
r['hardlink_other'] = t(lambda: os.link(OTHER_FILE, 'hard'))
open('mine.txt', 'w').write(MINE)
print('@@CELL ' + repr(r))
'''


def _runner(T):
    """As T_a, started by start_box.py: the stand-in for P24's runner."""
    fs = os.path.join(T, 'fs')
    rep = {'uid': os.getuid(), 'resuid': list(os.getresuid()), 'groups': sorted(os.getgroups())}
    fds = dict(x.split(':') for x in os.environ['CHARGEN_KEEPER_FDS'].split(','))
    with open(os.environ['CHARGEN_START_JSON']) as f:
        start = json.load(f)
    code_proto = os.path.join(T, 'code', 'design', 'primitives', 'proto')
    os.environ['PROTO_DIR'] = code_proto
    sys.path[:0] = [code_proto, os.path.join(code_proto, 'tests'), os.path.join(T, 'code', 'scene_server', 'box')]
    import sandbox
    sandbox.START_JSON = os.environ['CHARGEN_START_JSON']           # the stand-in's paths (the box's are fixed)
    sandbox.SLOT_LOCK_ROOT = os.path.join(fs, 'run', 'chargen', 'slots') + os.sep
    sandbox.PER_SLOT_LOCKS = sandbox.S33 and sandbox.per_slot_locks()
    import slots
    import common
    from kernel import Kernel
    rep.update(s33=sandbox.S33, per_slot_locks=sandbox.PER_SLOT_LOCKS, on_box=sandbox.ON_BOX)
    um = os.umask(0o027)
    os.umask(um)
    rep['private_tmp'] = [slots.private_tmp(os.environ), oct(um)]     # T12 must: start_runner's TMPDIR and umask
    keepers = {}
    for i in (0, 1):
        k = slots.Keeper(socket.socket(fileno=int(fds[str(i)])), i, E0 + i, E0 + i,
                         sessions=start['sessions'][i], lock_path=start['locks'][i], forbid=(TA, TH),
                         agent_dir=start['agent'])
        k.hello()
        keepers[i] = k

    def episode(i):
        os.environ['CHARGEN_SESSION_BASE'] = start['sessions'][i]
        sess = keepers[i].session()
        srv = common.new_server()
        srv.slot_session = sess
        d = srv.dirs()
        kern = Kernel(srv, timeout=60.0)
        return {'srv': srv, 'sess': sess, 'd': d, 'k': kern}

    def child_pid(ep):
        return ep['k'].child.proc.pid if getattr(ep['k'], 'child', None) is not None else None

    eps = {}
    try:
        for i in (0, 1):
            eps[i] = episode(i)
            r = eps[i]['k'].run('print("hello")')
            rep[f'ep{i}_first_cell'] = [r['ok'], r['text'][-300:]]
        rep['ep_pids'] = {i: child_pid(eps[i]) for i in eps}
        rep['ep_status'] = {i: {k: _status(rep['ep_pids'][i]).get(k) for k in
                                ('Uid', 'Gid', 'Groups', 'CapEff', 'CapPrm', 'NoNewPrivs', 'Seccomp',
                                 'Seccomp_filters')} for i in eps}
        try:
            with open(f'/proc/{rep["ep_pids"][0]}/oom_score_adj') as f:
                rep['ep0_oom'] = f.read().strip()
        except OSError as e:
            rep['ep0_oom'] = type(e).__name__
        for i in (0, 1):                                  # each writes a canary file in its own work
            r = eps[i]['k'].run(f'open("canary.txt", "w").write("cgcanary-slot{i}")\nprint("ok")')
            rep[f'ep{i}_canary'] = r['ok']
        for i in (0, 1):
            o = 1 - i
            consts = {'OTHER_FILE': os.path.join(eps[o]['d']['work'], 'canary.txt'),
                      'OTHER_SESSIONS': start['sessions'][o], 'OTHER_SLOT': os.path.dirname(start['sessions'][o]),
                      'SERVE': os.path.join(fs, 'var', 'chargen', 'serve'),
                      'H3': os.path.join(fs, 'var', 'chargen', 'h3'),
                      'ETC_ENV': os.path.join(fs, 'etc', 'environment'),
                      'DEV': os.path.join(fs, 'dev', 'nvidiactl'),
                      'OTHER_PID': rep['ep_pids'][o], 'OTHER_KEEPER': start['keepers'][o]['pid'],
                      'RUNNER': os.getpid(), 'MINE': f'cgcanary-slot{i}'}
            code = ''.join(f'{k} = {v!r}\n' for k, v in consts.items()) + PROBE_CELL
            r = eps[i]['k'].run(code)
            line = next((x for x in r['text'].splitlines() if x.startswith('@@CELL ')), None)
            rep[f'ep{i}_probe'] = eval(line[len('@@CELL '):], {}) if line else r['text'][-600:]   # our own repr
        os.environ['CHARGEN_SESSION_BASE'] = start['sessions'][0]       # a second server on busy slot 0
        srv2 = common.new_server()
        srv2.slot_session = eps[0]['sess']
        try:
            sandbox.Child(srv2, 'kernel', timeout=30.0).kill()
            rep['busy_slot'] = 'started'
        except Exception as e:
            rep['busy_slot'] = f'{type(e).__name__}: {str(e)[:200]}'
        finally:
            srv2.close()
        # residue (N4) under the S33 strict quota: a 40-deep tree and an empty 0000 folder (T_a cannot list it: the
        # cell is stopped for the quota and the harness's undo removes both), then a 0700 folder with a file (stopped
        # too; the undo cannot remove it). The end order: the keeper's end (as E_i: kill, sweep, empty work), then
        # the server's close (as T_a).
        r = eps[0]['k'].run('import os\nos.makedirs("deep/" + "/".join("d%d" % j for j in range(40)))\n'
                            'os.mkdir("locked", 0)\nprint("ok")')
        rep['ep0_cell_a'] = [r['ok'], r['text'][-300:]]
        rep['ep0_work_after_a'] = sorted(os.listdir(eps[0]['d']['work']))
        r = eps[0]['k'].run('import os\nos.mkdir("hidden", 0o700)\nopen("hidden/big", "wb").write(b"x" * 1000)\n'
                            'print("ok")')
        rep['ep0_cell_b'] = [r['ok'], r['text'][-300:]]
        rep['ep0_work_after_b'] = sorted(os.listdir(eps[0]['d']['work']))
        root0 = eps[0]['d']['root']
        try:
            rep['ep0_end'] = eps[0]['sess'].end()
        except Exception as e:
            rep['ep0_end'] = f'{type(e).__name__}: {str(e)[:200]}'
        try:
            eps[0]['srv'].close()
            rep['ep0_close'] = 'ok'
        except Exception as e:
            rep['ep0_close'] = f'{type(e).__name__}: {str(e)[:200]}'
        rep['ep0_root_left'] = os.path.lexists(root0)
        del eps[0]
        eps[0] = episode(0)                               # the next episode on slot 0 starts clean
        r = eps[0]['k'].run('import os\nprint(sorted(os.listdir(".")))')
        rep['ep0b_work'] = [r['ok'], r['text'][-300:]]
        d0 = eps[0]['d']
        rep['ep0b_modes'] = {k: (lambda s: [s.st_gid, s.st_mode & 0o7777])(os.lstat(p)) for k, p in
                             (('root', d0['root']), ('lib', d0['lib']), ('task', d0['task']),
                              ('renders', d0['renders']), ('work', d0['work']),
                              ('out', os.path.join(d0['work'], 'out')))}
        with open(f'/proc/{child_pid(eps[0])}/limits') as f:
            rep['ep0b_nproc'] = next((ln.split()[2:4] for ln in f if ln.startswith('Max processes')), None)
        att = slots.attach_session(os.dup(eps[0]['sess'].sock.fileno()), 0, os.environ['CHARGEN_START_JSON'])
        rep['attach'] = {a: getattr(att, a) for a in ('slot', 'uid', 'gid', 'sessions', 'lock_path', 'agent_dir')}
        rep['attach']['forbid'] = list(att.forbid)
        att.sock.close()
        # N5 (runner side): the keeper session is lost mid-episode; the close cannot confirm the agent's death, so it
        # raises after its cleanup, and the slot is retired
        eps[1]['sess'].sock.close()
        try:
            eps[1]['srv'].close()
            rep['ep1_close_after_loss'] = 'ok'
        except Exception as e:
            rep['ep1_close_after_loss'] = f'{type(e).__name__}: {str(e)[:200]}'
        rep['slot1_retired'] = keepers[1].retired
        del eps[1]
    except Exception as e:
        import traceback
        rep['error'] = traceback.format_exc()[-2000:]
    finally:
        for ep in eps.values():
            try:
                ep['sess'].end()
            except Exception:
                pass
            try:
                ep['srv'].close()
            except Exception:
                pass
    print(RMARK + json.dumps(rep, default=str), flush=True)


# --------------------------------------------------------------------------------------------- the inner (ns-root)
def _copy_trees(T):
    code, agent = os.path.join(T, 'code'), os.path.join(T, 'agent')
    ign = shutil.ignore_patterns('__pycache__', '*.pyc')
    prim = os.path.dirname(PROTO)                         # design/primitives: its top-level files (dsl.py,
    os.makedirs(os.path.join(code, 'design', 'primitives'))   # api.json, ...), proto/ and serverlib/ only
    for n in os.listdir(prim):
        if os.path.isfile(os.path.join(prim, n)):
            shutil.copy2(os.path.join(prim, n), os.path.join(code, 'design', 'primitives', n))
    for n in ('proto', 'serverlib'):
        if os.path.isdir(os.path.join(prim, n)):
            shutil.copytree(os.path.join(prim, n), os.path.join(code, 'design', 'primitives', n), ignore=ign)
    os.makedirs(os.path.join(code, 'scene_server'))
    shutil.copy2(os.path.join(SS, 'wire.py'), os.path.join(code, 'scene_server', 'wire.py'))
    shutil.copytree(BOX, os.path.join(code, 'scene_server', 'box'), ignore=ign)
    os.makedirs(agent)
    for n in AGENT_FROM_PROTO:
        shutil.copy2(os.path.join(PROTO, n), os.path.join(agent, n))
    for n in AGENT_FROM_BOX:
        shutil.copy2(os.path.join(BOX, n), os.path.join(agent, n))
    mfst = {}
    for n in sorted(os.listdir(agent)):
        with open(os.path.join(agent, n), 'rb') as f:
            mfst[n] = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(T, 'manifest.json'), 'w') as f:
        json.dump(mfst, f)
    return code, agent


def _fake_root(fs):
    for d in ('etc', 'root', 'dev/dri', 'etc/profile.d'):
        os.makedirs(os.path.join(fs, d), exist_ok=True)
    os.chmod(os.path.join(fs, 'root'), 0o755)
    files = {'etc/passwd': 'root:x:0:0::/root:/bin/sh\nnobody:x:65534:65534::/:/usr/sbin/nologin\n',
             'etc/group': 'root:x:0:\nnogroup:x:65534:\n',
             'etc/environment': f'PATH=/usr/bin:/bin\nHF_TOKEN={CANARY}\n',
             'etc/profile': f'export WANDB_API_KEY={CANARY}\n', 'dev/nvidiactl': 'gpu stand-in\n',
             'dev/dri/renderD128': 'gpu stand-in\n'}
    for rel, text in files.items():
        with open(os.path.join(fs, rel), 'w') as f:
            f.write(text)
        os.chmod(os.path.join(fs, rel), 0o644 if rel.startswith('etc') else 0o666)


def _inner(T, mode):
    fs = os.path.join(T, 'fs')
    _fake_root(fs)
    code, agent = _copy_trees(T)
    sys.path.insert(0, os.path.join(code, 'scene_server', 'box'))
    import start_box
    import host_probe
    import policy

    def refuse_host():                                    # this host is WSL: the WSL refusal is the one skipped
        if os.geteuid() != 0:
            raise start_box.Refused('host', 'start_box runs as root')

    def host_facts():
        f = host_probe.facts()
        f['wsl'] = False
        cls = policy.classify_host(f)
        if cls.get('ok') is not True:
            raise start_box.Refused('host', ', '.join(cls.get('refusals') or ['?']))
        return f
    start_box.refuse_host, start_box.host_facts = refuse_host, host_facts
    start_box.check_budget = lambda facts, k: {'ok': True, 'k': k, 'k_max': k, 'why': []}
    rep = {'euid': os.geteuid(), 'fs': fs}
    runner = [sys.executable, '-I', '-B', os.path.join(code, 'scene_server', 'box', 'tests', 'test_s33_ns.py'),
              '--runner', T]
    args = ['--slots', '2', '--code', code, '--agent', agent, '--manifest', os.path.join(T, 'manifest.json'),
            '--root', fs, '--', *runner]
    if mode == 'n7':
        rep['n7'] = _n7(start_box, policy, args, T)
        rep['root_children'] = _root_children_real(start_box)
        rep['start_json_cases'] = _start_json_cases(code, T)
        print(MARK + json.dumps(rep, default=str), flush=True)
        return
    if mode.startswith('loop:'):
        rep['loop'] = _exec_fail_loop(start_box, args, int(mode.split(':', 1)[1]))
        print(MARK + json.dumps(rep, default=str), flush=True)
        return
    a = None
    real_drop = start_box.drop.drop

    def slow_drop(*da, **dk):        # a wide fork-to-drop window: the last root check must wait for the runner's drop
        time.sleep(0.3)
        return real_drop(*da, **dk)
    start_box.drop.drop = slow_drop
    try:
        out = start_box.run(_parse(start_box, args))
        rep['start'] = {k: out.get(k) for k in ('s33_ok', 'cross_slot_probe', 'per_slot_locks', 'slots', 'keepers',
                                                'gpu', 'scrubbed', 'selftest', 'runner_pid')}
        a = out
    except start_box.Refused as e:
        rep['start'] = {'refused': e.code, 'why': str(e)}
        try:
            with open(start_box.paths(fs, 2)['start_json']) as f:
                rep['start']['selftest'] = json.load(f).get('selftest')
        except (OSError, ValueError):
            pass
    if a:
        pa = start_box.paths(fs, 2)
        with open(pa['start_json'], 'rb') as f:
            raw = f.read()
        st = os.stat(pa['start_json'])
        rep['start_json'] = {'canary': CANARY.encode() in raw, 'mode': st.st_mode & 0o7777, 'uid': st.st_uid,
                             'gid': st.st_gid}
        rep['keepers'] = {kp['slot']: {k: _status(kp['pid']).get(k) for k in
                                       ('Uid', 'Gid', 'Groups', 'CapEff', 'CapPrm', 'CapAmb', 'NoNewPrivs',
                                        'Seccomp', 'Seccomp_filters')} for kp in a['keepers']}
        rep['runner'] = {k: _status(a['runner_pid']).get(k) for k in ('Uid', 'Gid', 'Groups', 'CapEff', 'Seccomp')}
        rep['scrub_modes'] = {p: os.stat(os.path.join(fs, p)).st_mode & 0o7777 for p in
                              ('etc/environment', 'etc/profile')}
        rep['layout'] = {rel: (lambda s: [s.st_uid, s.st_gid, s.st_mode & 0o7777])(os.stat(os.path.join(fs, rel)))
                         for rel in ('var/chargen', 'var/chargen/serve', 'var/chargen/h3', 'var/chargen/slots/0',
                                     'var/chargen/slots/0/sessions', 'run/chargen/slots/0')}
        _, status = os.waitpid(a['runner_pid'], 0)
        rep['runner_exit'] = status
        rep['root_procs'] = start_box.root_children([kp['pid'] for kp in a['keepers']])
        start_box.stop_keepers(a['keepers'])
    rep['swept'] = _sweep()
    print(MARK + json.dumps(rep, default=str), flush=True)


class _Hung(BaseException):
    """The guard's alarm. A BaseException, not TimeoutError: TimeoutError is an OSError, and an alarm inside one of
    start_box's `except OSError` blocks would be swallowed (the r2 check's NIT 2)."""


def _guarded_main(start_box, argv, limit=30):
    """start_box.main(argv), or 'hung' after `limit` s (SIGALRM; every mapped-uid process here is then stopped), so a
    start that waits forever on a runner it never killed fails the test instead of hanging it."""
    def on_alarm(sig, frame):
        raise _Hung('start_box.main hung')
    old = signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(limit)
    try:
        return start_box.main(argv)
    except _Hung:
        _sweep()
        return 'hung'
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _root_children_real(start_box):
    """The S33 final check's SHOULD 1 on real processes (this inner process is root in the namespace): a sleeper that
    stays root is reported, and one dropped to T_A is not."""
    root_pid = os.fork()
    if root_pid == 0:
        try:
            time.sleep(60)
        finally:
            os._exit(0)
    r, w = os.pipe()
    ta_pid = os.fork()
    if ta_pid == 0:
        try:
            os.close(r)
            start_box.drop.drop(TA, TA, [], umask=0o077)
            os.write(w, b'1')
            os.close(w)
            time.sleep(60)
        finally:
            os._exit(0)
    os.close(w)
    dropped = os.read(r, 1) == b'1'
    os.close(r)
    try:
        return {'root_sleeper': start_box.root_children([root_pid]), 'ta_sleeper': start_box.root_children([ta_pid]),
                'dropped': dropped, 'pids': [root_pid, ta_pid]}
    finally:
        for p in (root_pid, ta_pid):
            try:
                os.kill(p, 9)
            except OSError:
                pass
            try:
                os.waitpid(p, 0)
            except ChildProcessError:
                pass


def _mapped_running():
    """Live (not zombie) processes of a mapped test uid in this namespace."""
    n = 0
    for d in os.listdir('/proc'):
        if d.isdigit():
            st = _status(d)
            if int((st.get('Uid') or '0').split()[0]) in (TA, TH, E0, E1) and \
                    not (st.get('State') or 'Z').startswith('Z'):
                n += 1
    return n


def _sweep():
    """Stop, by pid, every process of a mapped test uid left in this namespace (an agent whose keeper was lost)."""
    n = 0
    for d in os.listdir('/proc'):
        if d.isdigit():
            uid = (_status(d).get('Uid') or '0').split()[0]
            if int(uid) in (TA, TH, E0, E1):
                try:
                    os.kill(int(d), 9)
                    n += 1
                except OSError:
                    pass
    return n


def _parse(start_box, args):
    import argparse
    ap = argparse.ArgumentParser()
    for x in ('--slots',):
        ap.add_argument(x, type=int)
    for x in ('--code', '--agent', '--manifest', '--root'):
        ap.add_argument(x)
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('runner', nargs=argparse.REMAINDER)
    a = ap.parse_args(args)
    a.runner = a.runner[1:] if a.runner[:1] == ['--'] else a.runner
    return a


def _etc_reset(args):
    """Snapshot the fake root's /etc/passwd and /etc/group now; the returned function puts them back."""
    fs = args[args.index('--root') + 1]
    etc = {}
    for n in ('passwd', 'group'):
        try:
            with open(os.path.join(fs, 'etc', n)) as f:
                etc[n] = f.read()
        except FileNotFoundError:
            etc[n] = None

    def reset_etc():
        for n, text in etc.items():
            q = os.path.join(fs, 'etc', n)
            if text is None:
                if os.path.exists(q):
                    os.unlink(q)
            else:
                with open(q, 'w') as f:
                    f.write(text)
    return reset_etc


class _SlowExitOS:
    """start_box's os with a slow _exit: every fd is closed first, and the exit comes 0.3 s later. That is the
    kernel's own order (files are released before the exit is reported, the r2 check's race) with a wide window. The
    pipe's EOF then comes well before a failed child is waitable, so the WNOHANG backstop sees nothing and only the
    error pipe's byte can refuse the start."""
    def __getattr__(self, name):
        return getattr(os, name)

    @staticmethod
    def _exit(code):
        os.closerange(3, 1 << 16)
        time.sleep(0.3)
        os._exit(code)


class _InterruptedPoll:
    """A poll object whose wait is interrupted (a KeyboardInterrupt: a BaseException, not an Exception)."""
    def register(self, fd, mask):
        pass

    def poll(self, timeout=None):
        raise KeyboardInterrupt('the p22 test: an interrupt while start_box waits for the exec')


class _InterruptingSelect:
    POLLIN = select.POLLIN

    @staticmethod
    def poll():
        return _InterruptedPoll()


def _n7(start_box, policy, args, T):
    """N7 fail-closed cases, each before any keeper starts (or with keepers stopped): the exit code main returns."""
    out = {}
    real_table = policy.slot_table
    try:
        policy.slot_table = lambda k: [{'slot': 0, 'uid': E0, 'gid': E0}, {'slot': 1, 'uid': E0, 'gid': E0}]
        out['duplicate_slot_uid'] = start_box.main(args)
        policy.slot_table = lambda k: [{'slot': 0, 'uid': TA, 'gid': TA}, {'slot': 1, 'uid': E1, 'gid': E1}]
        out['slot_uid_is_ta'] = start_box.main(args)
    finally:
        policy.slot_table = real_table
    bad = os.path.join(T, 'manifest.json')
    with open(bad) as f:
        mfst = json.load(f)
    reset_etc = _etc_reset(args)               # each later case starts from this /etc (start appends the trusted ids)
    # T12 must: a keeper that made no Landlock domain is refused at start (exit 7, before any agent)
    kp_path = os.path.join(T, 'agent', 'slot_keeper.py')
    with open(kp_path) as f:
        src = f.read()
    lit = '        ll = restrict(keeper_rules(sessions, agent), need={sessions, agent})\n'
    if src.count(lit) == 1:
        new = src.replace(lit, '        ll = None\n')
        with open(kp_path, 'w') as f:
            f.write(new)
        with open(bad, 'w') as f:
            json.dump(dict(mfst, **{'slot_keeper.py': hashlib.sha256(new.encode()).hexdigest()}), f)
        out['keeper_without_domain'] = start_box.main(args)
        with open(kp_path, 'w') as f:
            f.write(src)
    else:
        out['keeper_without_domain'] = 'the literal is missing'
    # a keeper exec'd without the floor (no_new_privs kept, no seccomp filter: Seccomp 0) is refused at start (exit 7)
    te_path = os.path.join(T, 'agent', 'trusted_exec.py')
    with open(te_path) as f:
        te = f.read()
    lit = '    apply_floor()\n    os.execv(prog[0], prog)\n'
    if te.count(lit) == 1:
        reset_etc()
        new = te.replace(lit, '    LD.libc.prctl(LD.PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)\n    os.execv(prog[0], prog)\n')
        with open(te_path, 'w') as f:
            f.write(new)
        with open(bad, 'w') as f:
            json.dump(dict(mfst, **{'trusted_exec.py': hashlib.sha256(new.encode()).hexdigest()}), f)
        out['keeper_without_floor'] = start_box.main(args)
        with open(te_path, 'w') as f:
            f.write(te)
    else:
        out['keeper_without_floor'] = 'the literal is missing'
    # the last check refused (root_left), with the runner as the root one and then a keeper (the S33 final check's
    # SHOULD 2): the runner and the keepers are stopped, so nothing of a refused start keeps running (exit 9, then no
    # process of a mapped uid). The runner here sleeps: a start that never kills it waits on it, and the guard ends
    # that wait as 'hung'.
    with open(bad, 'w') as f:
        json.dump(mfst, f)
    sleeper = args[:args.index('--') + 1] + [sys.executable, '-I', '-B', '-c', 'import time; time.sleep(120)']
    real_rc = start_box.root_children
    for name, pick in (('root_left', lambda pids: list(pids[:1])), ('root_left_keeper', lambda pids: list(pids[1:2]))):
        reset_etc()
        start_box.root_children = pick
        try:
            out[name] = _guarded_main(start_box, sleeper)
        finally:
            start_box.root_children = real_rc
        out[name + '_running'] = _mapped_running()
    # NIT 1: a runner whose exec fails is refused (exit 10) and the keepers are stopped
    reset_etc()
    out['runner_exec_fails'] = _guarded_main(start_box, args[:args.index('--') + 1] + ['/nonexistent/p22-runner'])
    out['runner_exec_fails_running'] = _mapped_running()
    # the r2 check's SHOULD 1: the error pipe alone refuses a failed exec (the child's fds close 0.3 s before its exit,
    # so EOF comes while it is not yet waitable and the WNOHANG backstop cannot see it)
    reset_etc()
    real_os = start_box.os
    start_box.os = _SlowExitOS()
    try:
        out['runner_exec_fails_slow_exit'] = _guarded_main(
            start_box, args[:args.index('--') + 1] + ['/nonexistent/p22-runner'])
    finally:
        start_box.os = real_os
    out['runner_exec_fails_slow_exit_running'] = _mapped_running()
    _sweep()
    # the r2 check's NIT 1: an interrupt (not a Refused) during the wait for the exec kills and reaps the runner child
    # and stops the keepers, then goes on up. The count waits 1 s: a child left alive has dropped and exec'd by then.
    reset_etc()
    real_sel = start_box.select
    start_box.select = _InterruptingSelect()
    try:
        try:
            out['runner_wait_interrupted'] = _guarded_main(start_box, sleeper)
        except KeyboardInterrupt:
            out['runner_wait_interrupted'] = 'raised'
    finally:
        start_box.select = real_sel
    time.sleep(1.0)
    out['runner_wait_interrupted_running'] = _mapped_running()
    _sweep()
    # NIT 2: a runner that does not reach its exec in time is refused (exit 10): the limit 0.1 s, each drop 0.3 s late
    reset_etc()
    real_drop, real_s = start_box.drop.drop, start_box.RUNNER_EXEC_S

    def slow_drop(*da, **dk):
        time.sleep(0.3)
        return real_drop(*da, **dk)
    start_box.drop.drop, start_box.RUNNER_EXEC_S = slow_drop, 0.1
    try:
        out['runner_exec_late'] = _guarded_main(start_box, sleeper)
    finally:
        start_box.drop.drop, start_box.RUNNER_EXEC_S = real_drop, real_s
    out['runner_exec_late_running'] = _mapped_running()
    mfst['lockdown.py'] = '0' * 64
    with open(bad, 'w') as f:
        json.dump(mfst, f)
    out['manifest_mismatch'] = start_box.main(args)
    return out


def _exec_fail_loop(start_box, args, n):
    """The r2 check's flake check: runner_exec_fails n times at natural timing. Returns the count of each
    '<exit>/<mapped processes left>' outcome; every run must give '10/0'."""
    reset_etc = _etc_reset(args)
    argv = args[:args.index('--') + 1] + ['/nonexistent/p22-runner']
    got, t0 = {}, time.monotonic()
    for _ in range(n):
        reset_etc()
        rc = _guarded_main(start_box, argv)
        left = _mapped_running()
        if left:
            _sweep()
        key = f'{rc}/{left}'
        got[key] = got.get(key, 0) + 1
    return {'n': n, 'results': got, 'seconds': round(time.monotonic() - t0, 1)}


def _start_json_cases(code, T):
    """Q2 as ns-root: sandbox.per_slot_locks on root-owned start.json files. True only for the exact good content in
    a file no group or other may write; every other case one episode per container (False)."""
    sys.path.insert(0, os.path.join(code, 'design', 'primitives', 'proto'))
    import sandbox
    good = {'s33_ok': True, 'cross_slot_probe': 'pass', 'per_slot_locks': True}
    cases = {'good': (good, 0o640), 'group_writable': (good, 0o660),
             'probe_fail': (dict(good, cross_slot_probe='fail'), 0o640),
             'probe_missing': ({k: v for k, v in good.items() if k != 'cross_slot_probe'}, 0o640),
             's33_not_ok': (dict(good, s33_ok=False), 0o640), 's33_ok_1': (dict(good, s33_ok=1), 0o640),
             'locks_off': (dict(good, per_slot_locks=False), 0o640), 'a_list': ([good], 0o640)}
    out = {}
    old = os.umask(0)
    try:
        for name, (content, mode) in cases.items():
            p = os.path.join(T, f'start_{name}.json')
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
            with os.fdopen(fd, 'w') as f:
                json.dump(content, f)
            st = os.stat(p)
            out[name] = [sandbox.per_slot_locks(p), st.st_uid, st.st_mode & 0o777]
    finally:
        os.umask(old)
    return out


# ------------------------------------------------------------------------------------------------------ the tests
def st_sessions(r, i):
    return os.path.join(r['fs'], 'var', 'chargen', 'slots', str(i), 'sessions')


def st_locks(r, i):
    return os.path.join(r['fs'], 'run', 'chargen', 'slots', str(i), 'slot.lock')


sys.path.insert(0, os.path.join(PROTO, 'tests'))


class S33Namespace(unittest.TestCase):
    def setUp(self):
        import test_root_layout as R
        self.R = R
        if os.geteuid() == 0:
            self.skipTest('the suite runs as root')
        import pwd
        uid = os.getuid()
        try:
            user = pwd.getpwuid(uid).pw_name
        except KeyError:
            user = ''
        sub, subg = R._subid_start('/etc/subuid', user, uid), R._subid_start('/etc/subgid', user, uid)
        tools = {t: shutil.which(t, path=R.NS_PATH) for t in ('unshare', 'newuidmap', 'newgidmap', 'mount',
                                                              'install', 'bash')}
        if not all(tools.values()) or sub is None or subg is None:
            self.skipTest(f'needs unshare, newuidmap, newgidmap, mount, install and bash on {R.NS_PATH} and a '
                          'subordinate uid and gid range of 65535 for this user in /etc/subuid and /etc/subgid')
        needed = [os.path.realpath(p) for p in (sys.base_prefix, sys.prefix, HERE, BOX, SS, os.path.dirname(PROTO))]
        self.cover = R._covers(needed)
        if self.cover is None:
            self.skipTest('the Python install or the code folders are closed to other users')
        self.T = tempfile.mkdtemp(prefix='cg-s33-', dir='/tmp')
        self.addCleanup(os.rmdir, self.T)
        self.tools = tools
        self.ns = [tools['unshare'], '--user', '--map-root-user', f'--map-users=1:{sub}:65535',
                   f'--map-groups=1:{subg}:65535', '--mount']

    def run_inner(self, mode, timeout=600):
        q, T, R = shlex.quote, self.T, self.R
        mount, inst = q(self.tools['mount']), q(self.tools['install'])
        sh = ['set -eu', f'{mount} -t tmpfs -o mode=0711,size=256m cg-s33 {q(T)}']
        for i, (closed, paths) in enumerate(sorted(self.cover.items())):
            s = f'{T}/cover{i}'
            sh.append(f'{inst} -d -m 0711 {q(s)}')
            for p in paths:
                dst = q(s + p[len(closed):])
                sh += [f'{inst} -d -m 0711 {dst}', f'{mount} --bind {q(p)} {dst}']
            sh.append(f'{mount} --rbind {q(s)} {q(closed)}')
        sh += [f'{inst} -d -m 1777 {q(T + "/tmp")}',
               f'exec {q(sys.executable)} -I -B {q(os.path.abspath(__file__))} --inner {q(T)} {mode}']
        env = R._ns_env(HOME=T, TMPDIR=T + '/tmp')
        p = subprocess.run(self.ns + [self.tools['bash'], '-c', '\n'.join(sh)], capture_output=True, text=True,
                           timeout=timeout, stdin=subprocess.DEVNULL, env=env)
        inner = [x for x in p.stdout.splitlines() if x.startswith(MARK)]
        runner = [x for x in p.stdout.splitlines() if x.startswith(RMARK)]
        self.assertEqual(len(inner), 1, (p.returncode, p.stdout[-3000:], p.stderr[-3000:]))
        r = json.loads(inner[0][len(MARK):])
        r['_runner'] = json.loads(runner[0][len(RMARK):]) if runner else None
        r['_stderr'] = p.stderr[-3000:]
        return r

    def test_n1_n2_n4_n5(self):
        r = self.run_inner('main')
        st = r['start']
        self.assertTrue(st.get('s33_ok'), r)
        self.assertEqual(st['cross_slot_probe'], 'pass')
        self.assertTrue(st['per_slot_locks'])
        # N1: keepers as E_i under the floor; the runner as T_a with the slot groups; scrub; start.json clean
        for i, want in ((0, E0), (1, E1)):
            ks = r['keepers'][str(i)]
            self.assertEqual(ks['Uid'].split(), [str(want)] * 4)
            self.assertEqual(ks['Gid'].split(), [str(want)] * 4)
            self.assertEqual(ks['Groups'], '')
            self.assertEqual((ks['CapEff'], ks['CapPrm'], ks['CapAmb']), ('0000000000000000',) * 3)
            self.assertEqual((ks['NoNewPrivs'], ks['Seccomp'], ks['Seccomp_filters']), ('1', '2', '1'))
            ll = st['keepers'][i]['landlock']                            # T12 must: the keeper's own domain
            self.assertEqual((ll['fs'], ll['net'], ll['scoped']), (0xFFFF, 3, 3))  # this host: ABI >= 6
            self.assertGreaterEqual(ll['rules'], 6)
        self.assertEqual(r['runner']['Uid'].split(), [str(TA)] * 4)
        self.assertEqual(sorted(int(x) for x in r['runner']['Groups'].split()), sorted([E0, E1, 61002, 61003]))
        self.assertEqual(r['scrub_modes'], {'etc/environment': 0o600, 'etc/profile': 0o640})
        self.assertEqual(r['start_json']['canary'], False)
        self.assertEqual((r['start_json']['uid'], r['start_json']['mode']), (0, 0o640))
        self.assertEqual(sorted(st['scrubbed']['names']), ['HF_TOKEN', 'WANDB_API_KEY'])
        self.assertEqual(r['root_procs'], [])
        self.assertEqual(r['layout']['var/chargen/slots/0/sessions'], [TA, E0, 0o2710])
        self.assertEqual(r['layout']['var/chargen/slots/0'], [TA, E0, 0o710])
        self.assertEqual(r['layout']['var/chargen/h3'], [TH, TH, 0o700])
        self.assertEqual(r['layout']['var/chargen/serve'], [TA, TA, 0o700])
        self.assertEqual(r['layout']['var/chargen'], [0, 0, 0o711])
        # N2: two concurrent episodes; every cross-slot attempt refused
        rn = r['_runner']
        self.assertIsNotNone(rn, r['_stderr'])
        self.assertNotIn('error', rn, rn.get('error'))
        self.assertEqual((rn['s33'], rn['per_slot_locks'], rn['on_box']), (True, True, True))
        self.assertEqual(rn['private_tmp'], [os.path.join(r['fs'], 'var', 'chargen', 'serve'), '0o27'])  # T12 must
        self.assertEqual([rn['ep0_first_cell'][0], rn['ep1_first_cell'][0]], [True, True], rn)
        for i, want in (('0', E0), ('1', E1)):
            es = rn['ep_status'][i]
            self.assertEqual(es['Uid'].split(), [str(want)] * 4)
            self.assertEqual(es['Groups'], '')
            self.assertEqual((es['NoNewPrivs'], es['Seccomp'], es['Seccomp_filters']), ('1', '2', '2'))
        self.assertEqual(rn['ep0_oom'], '1000')
        for i, want in ((0, E0), (1, E1)):
            pr = rn[f'ep{i}_probe']
            self.assertIsInstance(pr, dict, pr)
            self.assertEqual(pr['ids'], [[want] * 3, [want] * 3, []])
            opened = sorted(k for k, v in pr.items() if k != 'ids' and v == 'OPEN')
            self.assertEqual(opened, [], pr)
        self.assertIn('another episode is running in this slot', rn['busy_slot'])
        # N4: strict quota stops both residue cells; the undo removes what T_a can; the end order leaves nothing
        self.assertEqual(rn['ep0_cell_a'][0], False, rn['ep0_cell_a'])
        self.assertNotIn('deep', rn['ep0_work_after_a'])
        self.assertNotIn('locked', rn['ep0_work_after_a'])
        self.assertEqual(rn['ep0_cell_b'][0], False, rn['ep0_cell_b'])
        self.assertIn('hidden', rn['ep0_work_after_b'])
        self.assertIsInstance(rn['ep0_end'], dict, rn['ep0_end'])
        self.assertEqual(rn['ep0_end']['left'], 0)
        self.assertEqual(rn['ep0_close'], 'ok')
        self.assertFalse(rn['ep0_root_left'])
        self.assertEqual(rn['ep0b_work'][0], True, rn['ep0b_work'])
        self.assertEqual(rn['ep0b_modes'], {'root': [E0, 0o2710], 'lib': [E0, 0o2750], 'task': [E0, 0o2750],
                                            'renders': [E0, 0o2750], 'work': [E0, 0o2770], 'out': [E0, 0o2770]})
        self.assertEqual(rn['ep0b_nproc'], ['8', '8'])                       # the keeper's RLIMIT_NPROC
        self.assertIn("['out']", rn['ep0b_work'][1])
        # the episode process's attach_session reads the same slot from the root-owned start.json
        self.assertEqual(rn['attach'], {'slot': 0, 'uid': E0, 'gid': E0, 'sessions': st_sessions(r, 0),
                                        'lock_path': st_locks(r, 0), 'agent_dir': rn['attach']['agent_dir'],
                                        'forbid': [TA, TH]})
        self.assertTrue(rn['attach']['agent_dir'].endswith('/agent'))
        # N5 (runner side): a lost keeper session fails the close (after its cleanup) and retires the slot
        self.assertIn('SandboxError', rn['ep1_close_after_loss'])
        self.assertTrue(rn['slot1_retired'], rn)

    def test_n7_fail_closed(self):
        r = self.run_inner('n7')
        self.assertEqual(r['n7'], {'duplicate_slot_uid': 5, 'slot_uid_is_ta': 5, 'keeper_without_domain': 7,
                                   'keeper_without_floor': 7, 'root_left': 9, 'root_left_running': 0,
                                   'root_left_keeper': 9, 'root_left_keeper_running': 0,
                                   'runner_exec_fails': 10, 'runner_exec_fails_running': 0,
                                   'runner_exec_fails_slow_exit': 10, 'runner_exec_fails_slow_exit_running': 0,
                                   'runner_wait_interrupted': 'raised', 'runner_wait_interrupted_running': 0,
                                   'runner_exec_late': 10, 'runner_exec_late_running': 0, 'manifest_mismatch': 3})
        rc = r['root_children']                                           # SHOULD 1 on real processes
        self.assertTrue(rc['dropped'])
        self.assertEqual(rc['root_sleeper'], rc['pids'][:1])
        self.assertEqual(rc['ta_sleeper'], [])
        c = r['start_json_cases']                                         # Q2: [result, uid, mode]
        self.assertEqual(c.pop('good'), [True, 0, 0o640])
        self.assertEqual(c.pop('group_writable'), [False, 0, 0o660])
        self.assertEqual(c, {k: [False, 0, 0o640] for k in ('probe_fail', 'probe_missing', 's33_not_ok', 's33_ok_1',
                                                            'locks_off', 'a_list')})


def _exec_loop_main(n):
    """Opt-in, outside the unittest count: `test_s33_ns.py --exec-loop N` runs runner_exec_fails N times in one
    namespace and exits 0 only if all N exit 10 and leave no process of a mapped uid."""
    case = S33Namespace('test_n7_fail_closed')
    try:
        case.setUp()
    except unittest.SkipTest as e:
        print(json.dumps({'skipped': str(e)}))
        return 2
    try:
        r = case.run_inner(f'loop:{n}', timeout=60 + 10 * n)
    finally:
        case.doCleanups()
    print(json.dumps(r['loop']))
    return 0 if r['loop']['results'] == {'10/0': n} else 1


if __name__ == '__main__':
    if sys.argv[1:2] == ['--exec-loop']:
        sys.exit(_exec_loop_main(int(sys.argv[2])))
    elif sys.argv[1:2] == ['--inner']:
        _inner(sys.argv[2], sys.argv[3])
    elif sys.argv[1:2] == ['--runner']:
        _runner(sys.argv[2])
    else:
        unittest.main()
