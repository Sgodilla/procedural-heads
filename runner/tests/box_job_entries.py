"""Job entries for the box-round tests (L1a): runner/box_job.py runs them on the fake box (a laptop
folder). Each takes box_job's argument list. No box, network or model."""
import json
import os
import time


class PlannedStop(Exception):
    """Stands in for r1_codeact.rollout_pump.PlannedStop (kind = 'planned', not a RuntimeError)."""
    kind = 'planned'

    def __init__(self, msg, round=None, groups=None, dropped=()):
        super().__init__(msg)
        self.round, self.groups, self.dropped = round, groups, tuple(dropped)


class BarePlanned(Exception):
    """A planned stop that carries no round, groups or dropped (L1b review NIT 7)."""
    kind = 'planned'


class EngineFailure(RuntimeError):
    """Stands in for rollout_pump.EngineFailure: a RuntimeError, so a crash even with kind = 'planned'."""
    kind = 'planned'
    phase = 'engine_build'


def done(args):
    out = args[0] if args else None
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, 'w') as f:
            json.dump({'ok': True, 'args': args}, f)
    return {'wrote': out}


def planned(args):
    raise PlannedStop('the planned stop of round 3', round=3, groups=[1, 2], dropped=[('g7', 'timeout')])


def bare_planned(args):
    raise BarePlanned('a planned stop with no round')


def engine_failure(args):
    raise EngineFailure('the engine did not build')


def crash(args):
    raise ValueError('a crash')


def exit_nonzero(args):
    raise SystemExit(4)


def slow(args):
    d = os.environ.get('CHARGEN_BOX_STATUS')
    for i in range(int(args[0]) if args else 600):
        if d:
            with open(os.path.join(d, 'progress.json.tmp'), 'w') as f:
                json.dump({'counters': {'step': i}}, f)
            os.replace(os.path.join(d, 'progress.json.tmp'), os.path.join(d, 'progress.json'))
        time.sleep(0.1)
    return {'steps': i + 1}


def env_of(args):
    """Patch 5: the job's values of the named environment keys."""
    return {k: os.environ.get(k) for k in args}


def env(args):
    return {k: os.environ.get(k) for k in ('OPENBLAS_CORETYPE', 'NPY_DISABLE_CPU_FEATURES', 'OPENBLAS_NUM_THREADS',
                                           'CHARGEN_BOX_CPUS', 'CHARGEN_BOX_WORKERS', 'BLENDER_THREADS')}


# ---------------------------------------------------------------- patch 4: the network lock (sockets, never a connect)
GRANDCHILD = r'''
import json, os, socket
def tryit(fam, typ):
    try:
        socket.socket(fam, typ).close()
        return 0
    except OSError as e:
        return e.errno
st = dict(l.split(':', 1) for l in open('/proc/self/status') if ':' in l)
print(json.dumps({'inet': tryit(socket.AF_INET, socket.SOCK_STREAM), 'inet6': tryit(socket.AF_INET6, socket.SOCK_STREAM),
                  'unix': tryit(socket.AF_UNIX, socket.SOCK_STREAM), 'seccomp': st['Seccomp'].strip(),
                  'no_new_privs': st['NoNewPrivs'].strip(), 'depth': 2}))
'''
CHILD = ('import subprocess, sys; p = subprocess.run([sys.executable, "-I", "-S", "-c", sys.argv[1]], '
         'capture_output=True, text=True, timeout=60); print(p.stdout.strip())')


def _sockets():
    """{kind: 0 if the socket was made (and closed at once; nothing connects), else its errno}."""
    import socket
    out = {}
    for name, fam, typ in (('inet', socket.AF_INET, socket.SOCK_STREAM), ('inet6', socket.AF_INET6, socket.SOCK_STREAM),
                           ('udp', socket.AF_INET, socket.SOCK_DGRAM), ('netlink', socket.AF_NETLINK, socket.SOCK_RAW),
                           ('unix', socket.AF_UNIX, socket.SOCK_STREAM)):
        try:
            socket.socket(fam, typ).close()
            out[name] = 0
        except OSError as e:
            out[name] = e.errno
    try:
        a, b = socket.socketpair(socket.AF_INET, socket.SOCK_STREAM)
        a.close(), b.close()
        out['pair_inet'] = 0
    except OSError as e:
        out['pair_inet'] = e.errno
    return out


def _status():
    with open('/proc/self/status') as f:
        st = dict(line.split(':', 1) for line in f if ':' in line)
    return {'seccomp': st.get('Seccomp', '').strip(), 'no_new_privs': st.get('NoNewPrivs', '').strip()}


def _put(q, v):
    q.put(v)


def _echo(conn):
    conn.send(conn.recv() + '!')
    conn.close()


def net_probe(args):
    """What the job tree may do with sockets: this process, a child and a grandchild (fork + exec), fork-context
    multiprocessing (a Queue: pipes; a duplex Pipe: an AF_UNIX socketpair), an AF_UNIX path socket, io_uring."""
    import ctypes
    import multiprocessing as mp
    import socket
    import subprocess
    import sys
    out = {'self': _sockets(), 'status': _status()}
    a, b = socket.socketpair()
    a.sendall(b'x')
    out['socketpair'] = b.recv(1).decode()
    a.close(), b.close()
    d = os.path.join(os.environ['CHARGEN_BOX_STATUS'], 'u')
    os.makedirs(d)
    cwd = os.getcwd()
    os.chdir(d)                                          # a relative name: AF_UNIX paths are short
    try:
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind('s')
        srv.listen(1)
        cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        cli.connect('s')
        conn, _ = srv.accept()
        cli.sendall(b'y')
        out['unix_path'] = conn.recv(1).decode()
        for s in (conn, cli, srv):
            s.close()
    finally:
        os.chdir(cwd)
    ctx = mp.get_context('fork')
    q = ctx.Queue()
    p = ctx.Process(target=_put, args=(q, 7))
    p.start()
    out['mp_queue'] = q.get(timeout=30)
    p.join(30)
    here, there = ctx.Pipe(duplex=True)
    p = ctx.Process(target=_echo, args=(there,))
    p.start()
    here.send('z')
    out['mp_pipe'] = here.recv()
    p.join(30)
    r = subprocess.run([sys.executable, '-I', '-S', '-c', CHILD, GRANDCHILD], capture_output=True, text=True,
                       timeout=120)
    out['grandchild'] = json.loads(r.stdout.strip().splitlines()[-1])
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    rc = libc.syscall(ctypes.c_long(425), ctypes.c_long(1), ctypes.c_void_p(0))      # io_uring_setup(1, NULL)
    out['io_uring_errno'] = ctypes.get_errno() if rc < 0 else 0
    if rc >= 0:
        os.close(rc)
    if args:
        with open(args[0], 'w') as f:                     # the entry ran (a lock that failed never gets here)
            f.write('ran\n')
    return out


def agent_kernel(args):
    """The agent kernel (proto/sandbox.py's Child, under lockdown.py) started from this job, in any role: its own
    self-test must refuse sockets (Child.verify fails closed). args[0]: the proto folder (the tree under test)."""
    import sys
    sys.path.insert(0, args[0])
    import sandbox as SB
    srv = SB._ProbeServer()
    try:
        c = SB.Child(srv, 'util', timeout=10.0, bwrap=False, box_check=False)
        try:
            st = c.report.get('self_test') or {}
            inner = SB._proc_status(c.inner_pid() or -1)
            out = {'kernel_socket_refused': st.get('socket'), 'kernel_unix_socket_refused': st.get('unix_socket'),
                   'kernel_seccomp': inner.get('Seccomp', '').strip(), 'kernel_nnp': inner.get('NoNewPrivs', '').strip(),
                   'verify': c.verify()}
        finally:
            c.kill()
    finally:
        srv.close()
    out['job'] = _sockets()
    return out


def cwd(args):
    """The job's working folder (patch 4: the code bundle's root, which holds runner/)."""
    return {'cwd': os.getcwd(), 'runner_here': os.path.isfile(os.path.join('runner', 'tests', 'box_job_entries.py')),
            'r1_codeact_here': os.path.isdir('r1_codeact'), 'bundle': os.environ.get('CHARGEN_BOX_BUNDLE')}


def returns(args):
    """--status-return: returns the int it is given."""
    return int(args[0]) if args else 0


class NetLockError(Exception):
    """Stands in for box_netlock.NetLockError raised by an entry's own code after it started (patch 4 v2, S1): its
    phase is 'check' too, but the job's lock had passed (netlock.json ok true), so it is the run's crash."""
    phase = 'check'


def netlock_error(args):
    raise NetLockError('an entry raised NetLockError itself')
