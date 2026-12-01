"""Fault injection for the network-lock tests (L1a patch 4). Never imported by a test process: a test
runs it as its own process, because the lock it installs can never be removed.

  PY -I -B netlock_harness.py FAULT -- BOX_JOB_ARGS...     box_job.main(BOX_JOB_ARGS) with FAULT applied
  PY -I -B netlock_harness.py wrapper_allow_inet           box_netlock.main(['--self-test']) with AF_INET allowed
  PY -I -B netlock_harness.py wrapper_install_raises       ... with install() raising OSError (patch 4 v2, NIT 6)
  PY -I -B netlock_harness.py wrapper_interrupt            ... with install() raising KeyboardInterrupt

FAULT (each must make box_job stop with exit 11, phase 'check', before the entry runs, except 'thread_first'):
  none              no fault
  allow_inet        the filter also allows AF_INET (the self-test child makes an inet socket)
  no_install        install() installs nothing (it returns a plausible record)
  install_raises    install() raises an OSError (not a NetLockError)
  child_missing     the self-test child's interpreter does not exist
  module_missing    box_netlock.py is not next to box_job.py
  thread_first      a thread started before the lock tries socket(AF_INET) after it: STATUS/thread_first.json holds
                    its errno (TSYNC: the filter covers a thread that existed before the lock)
box_job.py and box_netlock.py are loaded from this file's tree (runner/), so a mutant of either is what runs.
"""
import importlib.util
import json
import os
import socket
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.dirname(HERE)


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main(argv):
    fault = argv[0]
    NL = _load('l1a_box_netlock', os.path.join(RUNNER, 'box_netlock.py'))
    if fault == 'wrapper_allow_inet':
        NL.ALLOWED_DOMAINS = (NL.AF_UNIX, socket.AF_INET)
        return NL.main(['--self-test'])
    if fault in ('wrapper_install_raises', 'wrapper_interrupt'):
        def broken():
            raise OSError('install broke') if fault == 'wrapper_install_raises' else KeyboardInterrupt()
        NL.install = broken
        return NL.main(['--self-test'])
    BJ = _load('l1a_box_job_harness', os.path.join(RUNNER, 'box_job.py'))
    args = argv[argv.index('--') + 1:]
    if fault == 'allow_inet':
        NL.ALLOWED_DOMAINS = (NL.AF_UNIX, socket.AF_INET)
    elif fault == 'no_install':
        NL.install = lambda: {'instructions': 0, 'tsync': True, 'filters_before': None, 'filters_after': None,
                              'seccomp': '2', 'no_new_privs': '1'}
    elif fault == 'install_raises':
        def boom():
            raise OSError('install broke')
        NL.install = boom
    elif fault == 'child_missing':
        real = NL.self_test
        NL.self_test = lambda python=None, timeout=60, filters_before=None: real(
            '/nonexistent/python3', timeout, filters_before)
    elif fault == 'module_missing':
        BJ.HERE = os.path.join(HERE, 'no_such_folder')
        NL = None
    elif fault == 'thread_first':
        status = args[args.index('--status') + 1]
        go, res = threading.Event(), {}

        def later():
            go.wait(120)
            try:
                socket.socket(socket.AF_INET, socket.SOCK_STREAM).close()
                res['errno'] = 0
            except OSError as e:
                res['errno'] = e.errno
        t = threading.Thread(target=later, daemon=True)
        t.start()
        real_lock = NL.lock

        def lock(python=None, timeout=60):
            rec = real_lock(python, timeout)
            go.set()
            t.join(120)
            with open(os.path.join(status, 'thread_first.json'), 'w') as f:
                json.dump(res, f)
            return rec
        NL.lock = lock
    elif fault != 'none':
        raise SystemExit(f'unknown fault {fault!r}')
    BJ.NL = NL
    return BJ.main(args)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
