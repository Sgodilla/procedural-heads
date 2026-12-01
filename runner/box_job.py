"""The job wrapper on a box (L1a, must 2). Standard library only. runner/box_round.py starts it detached:

  PY -I -B box_job.py --status DIR --net unix|open --root CODE [--status-return] --entry FILE.py:FUNCTION [-- ARGS...]

It loads FILE.py by path, calls FUNCTION(ARGS) and maps the outcome to an exit code and one write-once file:
  returned (or SystemExit 0 / None)      exit 0   DIR/result.json {'state': 'done', 'value': <the return value if JSON>}
  a planned stop                         exit 10  DIR/stop.json {'kind': 'planned', ...}
  anything else (a crash)                exit 11  DIR/stop.json {'kind': 'crash', ...}
A planned stop is an exception whose class says kind = 'planned' and that is not a RuntimeError: r1_codeact's
rollout_pump.PlannedStop and its subclass trl_codeact.DroppedGroupsStop (must 2). Its round, groups and dropped are read
with getattr (L1b review NIT 7: a PlannedStop may lack them). rollout_pump.EngineFailure is a RuntimeError: a crash.
A KeyboardInterrupt (SIGTERM is turned into one) or a non-zero SystemExit is a crash. 'phase' is the exception's own
.phase if it has one (for example 'engine_build' for a failure while the engine is built), else 'run'.
DIR/started.json is written first (pid, entry, box UTC), and DIR/heartbeat is touched every HEARTBEAT_S seconds while
the job runs; the job may write DIR/progress.json ({'counters': {name: int}}) itself ($CHARGEN_BOX_STATUS is DIR).

--net (patch 4, rulings (b) and (A) of 17 Nov; required, so a launch can never leave it out): 'unix' locks the job's
whole process tree before the entry is loaded and before any thread starts (box_netlock.lock(): no_new_privs and a
seccomp filter that refuses every socket that is not AF_UNIX, inherited by every child), then runs its fail-closed
self-test; the record goes to DIR/netlock.json (write-once). A lock that cannot be installed or fails its self-test
stops the job before the entry runs: exit 11, stop.json kind 'crash', phase 'check'. 'open': no lock (box_round gives
it to the eval, judge, train and cpu roles, and to the server role's one allowlisted job, the HDRI fetch).
--root (patch 4, required): the code bundle's own root, the tree that holds runner/ and r1_codeact/ (on a box
<W>/b/<bundle>/code). Every job starts with its working folder there, and FILE.py must lie inside it: torch's relative
module files resolve against the working folder (r2's e7_guard), and L2b's trainer refuses to start anywhere else. A
root that is not a folder, or an entry outside it, stops the job before the entry loads: exit 11, stop.json kind
'crash', exception 'WorkingFolder', phase 'check'. DIR and FILE.py are made absolute first; a relative ARG resolves
against the code root. $CHARGEN_BOX_BUNDLE is set to the root's parent folder, the bundle (on a box <W>/b/<bundle>),
so an entry builds its data paths from it ($CHARGEN_BOX_BUNDLE/data/...); box_round.run refuses an ARG (or env value)
that names data/ or has a .. component in any piece split on = : , @ (patch 4 v2).
Patch 4 v2 (review M1 (c)): main() refuses an unknown, repeated or valueless option (exit 2, nothing written), so a
launch never passes a flag this box_job would ignore.
--status-return: the entry returns an exit status (an argparse main, e.g. scene_server/box/hdri_fetch.py:main): 0 or
None is done, any other value is a crash (exit 11, phase 'run'), never a 'done' with a value.
"""
import datetime
import importlib.util
import json
import os
import signal
import sys
import threading
import traceback

EXIT_DONE, EXIT_PLANNED, EXIT_CRASH = 0, 10, 11
HEARTBEAT_S = 30
NETS = ('unix', 'open')
HERE = os.path.dirname(os.path.abspath(__file__))
NL = None                                   # box_netlock, loaded by path from this folder on first use


def netlock():
    global NL
    if NL is None:
        s = importlib.util.spec_from_file_location('l1a_box_netlock', os.path.join(HERE, 'box_netlock.py'))
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
        NL = mod
    return NL


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def write_once(path, obj):
    data = (json.dumps(obj, sort_keys=True, default=str) + '\n').encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def is_planned(exc):
    return getattr(type(exc), 'kind', None) == 'planned' and not isinstance(exc, RuntimeError) \
        and isinstance(exc, Exception)


def stop_record(exc):
    if is_planned(exc):
        dropped = getattr(exc, 'dropped', ()) or ()
        try:
            dropped = json.loads(json.dumps(list(dropped), default=str))
        except (TypeError, ValueError):
            dropped = [str(x) for x in dropped]
        return {'kind': 'planned', 'exception': type(exc).__name__, 'message': str(exc)[:2000],
                'round': getattr(exc, 'round', None), 'groups': getattr(exc, 'groups', None), 'dropped': dropped,
                'phase': getattr(exc, 'phase', None) or 'run', 'box_utc': utc()}
    return {'kind': 'crash', 'exception': type(exc).__name__, 'message': str(exc)[:2000],
            'phase': getattr(exc, 'phase', None) or 'run', 'box_utc': utc(),
            'traceback': ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-6000:]}


def load_entry(spec):
    path, sep, func = spec.rpartition(':')
    if not sep or not path.endswith('.py') or not func.isidentifier():
        raise ValueError(f'--entry is FILE.py:FUNCTION, not {spec!r}')
    s = importlib.util.spec_from_file_location('box_job_entry', path)
    mod = importlib.util.module_from_spec(s)
    sys.modules['box_job_entry'] = mod
    s.loader.exec_module(mod)
    fn = getattr(mod, func)
    if not callable(fn):
        raise ValueError(f'{func} in {path} is not callable')
    return fn


def _sigterm(signum, frame):
    raise KeyboardInterrupt(f'signal {signum}')


def lock_net(status):
    """--net unix: the lock and its self-test, before anything else runs. Returns None, or the stop record."""
    try:
        rec = netlock().lock(sys.executable)
    except BaseException as e:                                   # noqa: BLE001 - fail closed: no lock, no job
        e.phase = 'check'
        rec = getattr(e, 'record', None) or {'net': 'unix', 'ok': False, 'problems': [f'{type(e).__name__}: {e}']}
        write_once(os.path.join(status, 'netlock.json'), dict(rec, ok=False, box_utc=utc()))
        return dict(stop_record(e), kind='crash', phase='check')
    write_once(os.path.join(status, 'netlock.json'), dict(rec, box_utc=utc()))
    return None


def code_root_problem(root, entry):
    """Why ROOT is not the job's working folder for ENTRY (FILE.py:FUNCTION), or None."""
    path = entry.rpartition(':')[0]
    if not root or not os.path.isdir(root):
        return f'--root {root!r} is not a folder'
    r, f = os.path.realpath(root), os.path.realpath(path)
    if not f.startswith(r + os.sep):
        return f'the entry {path!r} is not inside the code root {root!r}'
    return None


def run(status, entry, args, net, status_return=False, *, root):
    if net not in NETS:
        raise ValueError(f'--net is one of {NETS}, not {net!r}')
    status = os.path.abspath(status)
    path, sep, func = entry.rpartition(':')
    entry = f'{os.path.abspath(path)}{sep}{func}' if sep else entry
    root = os.path.abspath(root) if root else root
    os.makedirs(status, exist_ok=True)
    write_once(os.path.join(status, 'started.json'), {'pid': os.getpid(), 'entry': entry, 'args': list(args),
                                                       'net': net, 'status_return': bool(status_return),
                                                       'root': root, 'box_utc': utc()})
    why = code_root_problem(root, entry)
    if why is not None:                                          # before the lock and the entry: nothing ran
        write_once(os.path.join(status, 'stop.json'), {'kind': 'crash', 'exception': 'WorkingFolder',
                                                       'message': why[:2000], 'phase': 'check', 'box_utc': utc()})
        return EXIT_CRASH
    os.chdir(root)                                               # the job's working folder: the code root
    os.environ['CHARGEN_BOX_BUNDLE'] = os.path.dirname(root)     # the bundle (<W>/b/<bundle>): data at ./data
    if net == 'unix':                                            # first: no thread, no entry code before the lock
        stop = lock_net(status)
        if stop is not None:
            write_once(os.path.join(status, 'stop.json'), stop)
            return EXIT_CRASH
    hb = os.path.join(status, 'heartbeat')
    done = threading.Event()

    def beat():
        n = 0
        while not done.wait(HEARTBEAT_S if n else 0):
            n += 1
            try:
                with open(hb + '.tmp', 'w') as f:
                    f.write(f'{n} {utc()}\n')
                os.replace(hb + '.tmp', hb)
            except OSError:
                pass
    t = threading.Thread(target=beat, daemon=True)
    t.start()
    signal.signal(signal.SIGTERM, _sigterm)
    os.environ['CHARGEN_BOX_STATUS'] = os.path.abspath(status)          # the job's progress.json goes here
    try:
        try:
            fn = load_entry(entry)
        except BaseException as e:                               # noqa: BLE001 - an entry that cannot load: a crash
            e.phase = getattr(e, 'phase', None) or 'load'
            raise
        value = fn(list(args))
    except SystemExit as e:
        if e.code in (None, 0):
            write_once(os.path.join(status, 'result.json'), {'state': 'done', 'value': None, 'box_utc': utc()})
            return EXIT_DONE
        write_once(os.path.join(status, 'stop.json'), dict(stop_record(e), kind='crash'))
        return EXIT_CRASH
    except BaseException as e:                                   # noqa: BLE001 - every outcome is recorded
        rec = stop_record(e)
        write_once(os.path.join(status, 'stop.json'), rec)
        return EXIT_PLANNED if rec['kind'] == 'planned' else EXIT_CRASH
    finally:
        done.set()
    if status_return and not (value is None or (type(value) is int and value == 0)):
        write_once(os.path.join(status, 'stop.json'), {
            'kind': 'crash', 'exception': 'ExitStatus', 'message': f'the entry returned exit status {value!r}'[:2000],
            'phase': 'run', 'box_utc': utc()})
        return EXIT_CRASH
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        value = repr(value)[:2000]
    write_once(os.path.join(status, 'result.json'), {'state': 'done', 'value': value, 'box_utc': utc()})
    return EXIT_DONE


VALUE_FLAGS = ('--status', '--entry', '--net', '--root')
BARE_FLAGS = ('--status-return',)


def parse(argv):
    """The options before '--' (patch 4 v2, review M1 (c)): each of VALUE_FLAGS exactly once with a value, the
    BARE_FLAGS at most once, nothing else. Returns (options, rest); raises ValueError on an unknown, repeated or
    valueless flag: a launch this box_job does not understand never runs."""
    rest = argv[argv.index('--') + 1:] if '--' in argv else []
    head = argv[:argv.index('--')] if '--' in argv else list(argv)
    opts, i = {}, 0
    while i < len(head):
        k = head[i]
        if k in opts:
            raise ValueError(f'{k} is given twice')
        if k in BARE_FLAGS:
            opts[k] = True
            i += 1
        elif k in VALUE_FLAGS:
            if i + 1 >= len(head) or head[i + 1].startswith('--'):
                raise ValueError(f'{k} needs a value')
            opts[k] = head[i + 1]
            i += 2
        else:
            raise ValueError(f'unknown option {k!r}')
    missing = [k for k in VALUE_FLAGS if k not in opts]
    if missing:
        raise ValueError(f'{missing} are required')
    if opts['--net'] not in NETS:
        raise ValueError(f'--net is one of {NETS}, not {opts["--net"]!r}')
    return opts, rest


def main(argv):
    try:
        opts, rest = parse(argv)
    except ValueError as e:
        print(f'box_job: {e}', file=sys.stderr)
        print(__doc__, file=sys.stderr)
        return 2
    return run(opts['--status'], opts['--entry'], rest, opts['--net'], status_return='--status-return' in opts,
               root=opts['--root'])


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
