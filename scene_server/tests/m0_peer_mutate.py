"""Mutation check for P22's first diff (20:05 and 20:35): the peer-uid refusals in episode.py
and worker.py, Child.kill's fail-closed refusal in proto/sandbox.py, and Server.close / submit raising a failed closer.
One planted bug at a time, each in a fresh copy of the tree and a fresh process; a mutant is killed only by an
AssertionError in a named test.

    cd procedural-heads && bash <heavy-lock slot script> 900 ~/venvs/chargen-model/bin/python -I -B \
        scene_server/tests/m0_peer_mutate.py --scratch DIR [--json OUT]

The rules (the mutation-harness ruling of 14 Nov 09:01 and the audit follow-up of 10:13):
  - The files are snapshotted once, from the working tree, into DIR/_base: scene_server/, design/primitives/proto/ and
    design/primitives' top-level files. Every run (controls and mutants) is a fresh copy of that snapshot in
    DIR/<id>, deleted after its run, so an edit to the tree during the batch changes nothing.
  - Each mutant is a literal replacement that must apply exactly once in its copy; otherwise it is 'stale', never
    'killed'.
  - Controls: the unmutated snapshot runs before and after the mutants. Both must pass with no failure, no error and
    the expected number of tests, else the batch is void.
  - Killed means at least one named test failed with an AssertionError (unittest's failure). Errors, timeouts and
    crashes are 'not killed', listed with their reason.
  - Each run is a new process: the copy's own copy of this file with --child, under -I -B. The child checks that every
    repository module it loaded comes from its copy, and that no module came from the working tree; a violation voids
    that run.
  - The snapshotted files in the working tree are hashed before and after the batch; a difference voids the batch.
Box flags (CHARGEN_LAPTOP, CHARGEN_BOX, CHARGEN_ONE_EPISODE, CHARGEN_BOX_LOCK), PROTO_DIR and CHARGEN_SESSION_BASE are
removed from each child's environment; the test files set their own.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
PRIM_REL = os.path.join('design', 'primitives')
PY = sys.executable
SUITES = {'scene': ('scene_server/tests', ('m0_peer_test',), 10),
          'proto': ('design/primitives/proto/tests', ('test_kill_fail_closed', 'test_closers_fail_closed',
                                                      'test_rev_runpath'), 14)}
DROP_ENV = ('CHARGEN_LAPTOP', 'CHARGEN_BOX', 'CHARGEN_ONE_EPISODE', 'CHARGEN_BOX_LOCK', 'PROTO_DIR',
            'CHARGEN_SESSION_BASE')

EP_CHECK = ("        uid = wire.peer_uid(s)\n"
            "        if uid is None or uid != os.getuid():          # P22: a peer uid that cannot be read is refused "
            "(fail closed)\n"
            "            s.close()\n"
            "            raise SystemExit(f'control peer uid {uid} is not ours')\n")
WK_CHECK = ("            uid = wire.peer_uid(s)\n"
            "            if uid is None or uid != os.getuid():      # P22: a peer uid that cannot be read is refused "
            "(fail closed)\n"
            "                s.close()\n"
            "                raise SystemExit(f'peer uid {uid} is not ours')\n")
M = [
    {'id': 'episode_fail_open', 'suite': 'scene', 'file': 'scene_server/episode.py',
     'what': "episode.py's control peer check lets a None uid through again (main before P22)",
     'old': '        if uid is None or uid != os.getuid():',
     'new': '        if uid is not None and uid != os.getuid():'},
    {'id': 'worker_fail_open', 'suite': 'scene', 'file': 'scene_server/worker.py',
     'what': "worker.py's peer check lets a None uid through again (main before P22)",
     'old': '    if uid is None or uid != os.getuid():', 'new': '    if uid is not None and uid != os.getuid():'},
    {'id': 'episode_check_removed', 'suite': 'scene', 'file': 'scene_server/episode.py',
     'what': "episode.py's control peer check deleted", 'old': EP_CHECK, 'new': ''},
    {'id': 'worker_check_removed', 'suite': 'scene', 'file': 'scene_server/worker.py',
     'what': "worker.py's peer check deleted", 'old': WK_CHECK, 'new': ''},
    {'id': 'kill_swallows_permission', 'suite': 'proto', 'file': 'design/primitives/proto/sandbox.py',
     'what': 'Child.kill swallows PermissionError again (main before P22)',
     'old': '                except ProcessLookupError:\n                    pass                                      '
            '# already gone\n',
     'new': '                except (ProcessLookupError, PermissionError, OSError):\n                    pass'
            '                                      # already gone\n'},
    {'id': 'kill_never_raises', 'suite': 'proto', 'file': 'design/primitives/proto/sandbox.py',
     'what': 'Child.kill records a refused kill but never raises',
     'old': '        if refused:\n            raise SandboxError(',
     'new': '        if False:\n            raise SandboxError('},
    {'id': 'kill_raises_before_cleanup', 'suite': 'proto', 'file': 'design/primitives/proto/sandbox.py',
     'what': 'Child.kill raises at the refused signal, before the socket, token and closer are released',
     'old': "                except OSError as e:                          # PermissionError above all\n"
            "                    refused.append(f'{what}: {type(e).__name__}')",
     'new': "                except OSError as e:                          # PermissionError above all\n"
            "                    raise SandboxError(f'{what}: {type(e).__name__}')"},
    {'id': 'kill_wait_timeout_swallowed', 'suite': 'proto', 'file': 'design/primitives/proto/sandbox.py',
     'what': 'Child.kill swallows a process still alive 10 s after SIGKILL again (main before P22)',
     'old': "                refused.append('wait: TimeoutExpired')", 'new': '                pass'},
    {'id': 'close_swallows_again', 'suite': 'proto', 'file': 'design/primitives/proto/server.py',
     'what': "Server.close runs every closer but never raises the failure (main's silent close)",
     'old': '            self.root = None\n        if first is not None:\n            raise first\n',
     'new': '            self.root = None\n'},
    {'id': 'submit_swallows_again', 'suite': 'proto', 'file': 'design/primitives/proto/server.py',
     'what': "Server.submit runs every closer but never raises the failure (main's silent submit)",
     'old': "        if self.closer_failure is not None:        # this call's or an earlier one's: no submit returns "
            "after it\n            raise self.closer_failure\n",
     'new': ''},
    {'id': 'closers_stop_at_first', 'suite': 'proto', 'file': 'design/primitives/proto/server.py',
     'what': 'the first failing closer stops the others (close and submit)',
     'old': "                if first is None:\n                    first = e\n                else:\n                    try:\n"
            "                        first.add_note(f'another closer failed too: {type(e).__name__}: {str(e)[:300]}')\n"
            "                    except Exception:  # noqa: BLE001 - a first failure that refuses notes still stops "
            "no closer\n                        pass\n",
     'new': '                raise\n'},
    {'id': 'submit_open_after_failure', 'suite': 'proto', 'file': 'design/primitives/proto/server.py',
     'what': 'Server.submit leaves the episode open when a kill failed',
     'old': '        self._run_closers()\n        self.closed = True\n',
     'new': '        self._run_closers()\n'},
    # v3 (the v2 review of 16 Nov 08:30: S1, S2, S4, NIT 1)
    {'id': 'submit_sticky_raise_removed', 'suite': 'proto', 'file': 'design/primitives/proto/server.py',
     'what': 'Server.submit raises only its own call\'s closer failure: a second submit returns a result (S1)',
     'old': "        self._run_closers()\n        self.closed = True\n        if self.closer_failure is not None:        "
            "# this call's or an earlier one's: no submit returns after it\n            raise self.closer_failure\n",
     'new': '        first = self._run_closers()\n        self.closed = True\n        if first is not None:\n'
            '            raise first\n'},
    {'id': 'closers_add_note_removed', 'suite': 'proto', 'file': 'design/primitives/proto/server.py',
     'what': 'a later closer failure leaves no trace on the raised one (S2)',
     'old': "                else:\n                    try:\n                        first.add_note(f'another closer failed "
            "too: {type(e).__name__}: {str(e)[:300]}')\n                    except Exception:  # noqa: BLE001 - a "
            "first failure that refuses notes still stops no closer\n                        pass\n",
     'new': ''},
    {'id': 'run_abnormal_kill_swallowed', 'suite': 'proto', 'file': 'design/primitives/proto/sandbox.py',
     'what': "Child.run swallows a refused kill on an abnormal stop (the review's rv8; S4)",
     'old': "        if abnormal:\n            self.kill()\n        if abnormal == 'quota':\n",
     'new': "        if abnormal:\n            try:\n                self.kill()\n            except SandboxError:\n"
            "                pass\n        if abnormal == 'quota':\n"},
    {'id': 'scanner_uid_pin_removed', 'suite': 'scene', 'file': 'scene_server/tests/m0_peer_test.py',
     'what': "the scanner accepts any `!=` or `not in` comparator for peer_uid again (the review's rv3; NIT 1)",
     'old': '        differs = differs and isinstance(b.ops[0], ast.NotEq) and _one_uid(b.comparators[0], var, name)\n',
     'new': '        differs = differs\n'},
    # the v3 final review (after 09bf36c): the SHOULD (named uids) and the optional add_note guard
    {'id': 'scanner_named_uids_unchecked', 'suite': 'scene', 'file': 'scene_server/tests/m0_peer_test.py',
     'what': 'the scanner takes any plain name as the uid again (the NAMED_UIDS allowlist check dropped)',
     'old': '    return node.id in NAMED_UIDS.get(name, ())\n',
     'new': '    return True\n'},
    {'id': 'scanner_self_compare_ok', 'suite': 'scene', 'file': 'scene_server/tests/m0_peer_test.py',
     'what': 'the scanner takes `x != x` (the checked variable as its own uid)',
     'old': '    if not isinstance(node, ast.Name) or node.id == var:\n',
     'new': '    if not isinstance(node, ast.Name):\n'},
    {'id': 'add_note_unguarded', 'suite': 'proto', 'file': 'design/primitives/proto/server.py',
     'what': 'a first failure whose add_note raises stops the later closers and hides itself',
     'old': "                    try:\n                        first.add_note(f'another closer failed too: "
            "{type(e).__name__}: {str(e)[:300]}')\n                    except Exception:  # noqa: BLE001 - a first "
            "failure that refuses notes still stops no closer\n                        pass\n",
     'new': "                    first.add_note(f'another closer failed too: {type(e).__name__}: {str(e)[:300]}')\n"},
]


# ------------------------------------------------------------------------------------------------- the child
def child(copy, suite, out):
    import unittest
    tests_rel, mods, _ = SUITES[suite]
    tdir = os.path.join(copy, tests_rel)
    if suite == 'proto':
        os.environ['PROTO_DIR'] = os.path.join(copy, PRIM_REL, 'proto')
    sys.path.insert(0, tdir)
    sys.dont_write_bytecode = True
    rows = []

    class Result(unittest.TextTestResult):
        def addSuccess(self, test):
            super().addSuccess(test)
            rows.append({'test': test.id(), 'status': 'ok'})

        def addFailure(self, test, err):
            super().addFailure(test, err)
            rows.append({'test': test.id(), 'status': 'FAIL', 'exc': err[0].__name__,
                         'detail': self._exc_info_to_string(err, test)[-600:]})

        def addError(self, test, err):
            super().addError(test, err)
            rows.append({'test': test.id(), 'status': 'ERROR', 'exc': err[0].__name__,
                         'detail': self._exc_info_to_string(err, test)[-600:]})

        def addSubTest(self, test, subtest, err):
            super().addSubTest(test, subtest, err)
            if err is not None:
                fail = issubclass(err[0], test.failureException)
                rows.append({'test': subtest.id(), 'status': 'FAIL' if fail else 'ERROR', 'exc': err[0].__name__,
                             'detail': self._exc_info_to_string(err, test)[-600:]})

        def addSkip(self, test, reason):
            super().addSkip(test, reason)
            rows.append({'test': test.id(), 'status': 'skip', 'detail': reason})

    load_error = None
    try:
        suite_obj = unittest.defaultTestLoader.loadTestsFromNames(mods)
        unittest.TextTestRunner(stream=open(os.devnull, 'w'), resultclass=Result, verbosity=0).run(suite_obj)
    except BaseException as e:          # noqa: BLE001 - reported, never a kill
        load_error = f'{type(e).__name__}: {str(e)[:300]}'
    copy_real = os.path.realpath(copy)
    tree_real = os.path.realpath(ROOT_OF_TREE) if ROOT_OF_TREE else None
    outside = []
    for name, m in sorted(sys.modules.items()):
        f = getattr(m, '__file__', None)
        if not f:
            continue
        rf = os.path.realpath(f)
        if tree_real and (rf == tree_real or rf.startswith(tree_real + os.sep)):
            outside.append(f'{name}: {rf}')
    must = {'scene': ('episode', 'worker', 'wire'), 'proto': ('sandbox', 'server')}[suite]
    for name in must:
        f = getattr(sys.modules.get(name), '__file__', None)
        if not f or not os.path.realpath(f).startswith(copy_real + os.sep):
            outside.append(f'{name}: {f} (not from the copy)')
    with open(out, 'w') as fh:
        json.dump({'rows': rows, 'load_error': load_error, 'outside': outside}, fh, indent=1)


ROOT_OF_TREE = None


# ------------------------------------------------------------------------------------------------- the runner
def snapshot_files(root):
    """(relative path, absolute path) of every snapshotted file under root, sorted; __pycache__ and .pyc aside."""
    out = []
    for top in ('scene_server', os.path.join(PRIM_REL, 'proto')):
        for dp, dn, fn in os.walk(os.path.join(root, top)):
            dn[:] = sorted(d for d in dn if d != '__pycache__')
            for f in sorted(fn):
                if not f.endswith('.pyc'):
                    p = os.path.join(dp, f)
                    out.append((os.path.relpath(p, root), p))
    prim = os.path.join(root, PRIM_REL)
    for f in sorted(os.listdir(prim)):
        p = os.path.join(prim, f)
        if os.path.isfile(p) and not os.path.islink(p):
            out.append((os.path.relpath(p, root), p))
    return sorted(out)


def tree_hash(root):
    h = hashlib.sha256()
    n = 0
    for rel, p in snapshot_files(root):
        with open(p, 'rb') as f:
            h.update(rel.encode() + b'\0' + hashlib.sha256(f.read()).digest())
        n += 1
    return h.hexdigest(), n


def make_copy(base, dest):
    shutil.copytree(base, dest, symlinks=True)


def run_one(scratch, base, rid, suite, mutant=None, timeout=300):
    dest = os.path.join(scratch, rid)
    if os.path.lexists(dest):
        shutil.rmtree(dest)
    make_copy(base, dest)
    row = {'id': rid, 'suite': suite}
    try:
        if mutant is not None:
            p = os.path.join(dest, mutant['file'])
            with open(p, encoding='utf-8') as f:
                src = f.read()
            n = src.count(mutant['old'])
            if n != 1:
                row.update(result='stale', why=f"the literal occurs {n} times in {mutant['file']}")
                return row
            with open(p, 'w', encoding='utf-8') as f:
                f.write(src.replace(mutant['old'], mutant['new']))
        out = os.path.join(dest, '_child_result.json')
        env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
        argv = [PY, '-I', '-B', os.path.join(dest, 'scene_server', 'tests', 'm0_peer_mutate.py'), '--child', dest,
                suite, out, '--tree', ROOT]
        t0 = time.monotonic()
        try:
            cp = subprocess.run(argv, env=env, cwd=dest, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            row.update(result='not killed (timeout)', seconds=timeout)
            return row
        row['seconds'] = round(time.monotonic() - t0, 1)
        if not os.path.exists(out):
            row.update(result='not killed (no result)', rc=cp.returncode, stderr=cp.stderr[-800:])
            return row
        with open(out) as f:
            res = json.load(f)
        rows = res['rows']
        row.update(rc=cp.returncode, tests=len(rows), outside=res['outside'], load_error=res['load_error'],
                   failed=[r['test'] for r in rows if r['status'] == 'FAIL'],
                   errors=[r['test'] for r in rows if r['status'] == 'ERROR'],
                   exc={r['test']: r['exc'] for r in rows if r['status'] in ('FAIL', 'ERROR')})
        if res['outside']:
            row['result'] = 'void (a module outside the copy)'
        elif mutant is None:
            ok = (not row['failed'] and not row['errors'] and not res['load_error']
                  and row['tests'] == SUITES[suite][2])
            row['result'] = 'pass' if ok else 'control FAILED'
            if not ok:
                row['detail'] = [r.get('detail') for r in rows if r['status'] != 'ok'][:3]
        else:
            killers = [t for t in row['failed'] if row['exc'].get(t) == 'AssertionError']
            row['killed_by'] = killers
            row['result'] = 'killed' if killers else ('not killed (errors only)' if row['errors']
                                                      else 'not killed')
        return row
    finally:
        shutil.rmtree(dest, ignore_errors=True)


def main(argv=None):
    global ROOT_OF_TREE
    ap = argparse.ArgumentParser(prog='m0_peer_mutate.py')
    ap.add_argument('--scratch')
    ap.add_argument('--json')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--child', nargs=3, metavar=('COPY', 'SUITE', 'OUT'))
    ap.add_argument('--tree')
    a = ap.parse_args(argv)
    if a.child:
        ROOT_OF_TREE = a.tree
        child(*a.child)
        return 0
    if not a.scratch:
        ap.error('--scratch DIR is required')
    scratch = os.path.abspath(a.scratch)
    if os.path.realpath(scratch).startswith(os.path.realpath(ROOT) + os.sep):
        ap.error('--scratch must be outside the tree')
    os.makedirs(scratch, exist_ok=True)
    started = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    h0, nfiles = tree_hash(ROOT)
    base = os.path.join(scratch, '_base')
    if os.path.lexists(base):
        shutil.rmtree(base)
    for rel, p in snapshot_files(ROOT):
        d = os.path.join(base, rel)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(p, d)
    hb, _ = tree_hash(base)
    rows = []
    for s in SUITES:
        rows.append(run_one(scratch, base, f'control_before_{s}', s))
        print(json.dumps(rows[-1]), flush=True)
    void = [r for r in rows if r['result'] != 'pass']
    if not void:
        for m in M:
            if a.only and m['id'] not in a.only:
                continue
            r = run_one(scratch, base, m['id'], m['suite'], m)
            r['what'] = m['what']
            r['file'] = m['file']
            rows.append(r)
            print(json.dumps(r), flush=True)
        for s in SUITES:
            rows.append(run_one(scratch, base, f'control_after_{s}', s))
            print(json.dumps(rows[-1]), flush=True)
    h1, _ = tree_hash(ROOT)
    hb1, _ = tree_hash(base)
    shutil.rmtree(base, ignore_errors=True)
    controls = [r for r in rows if r['id'].startswith('control_')]
    mutants = [r for r in rows if not r['id'].startswith('control_')]
    batch_ok = (h0 == h1 == hb == hb1 and all(r['result'] == 'pass' for r in controls) and len(controls) == 4)
    summary = {'started': started, 'ended': time.strftime('%Y-%m-%d %H:%M:%S %Z'), 'python': sys.version.split()[0],
               'tree_files': nfiles, 'tree_hash_before': h0, 'tree_hash_after': h1, 'snapshot_hash': hb,
               'batch': 'valid' if batch_ok else 'VOID', 'mutants': len(mutants),
               'killed': sum(r['result'] == 'killed' for r in mutants),
               'not_killed': [r['id'] for r in mutants if r['result'] != 'killed']}
    print(json.dumps(summary, indent=1))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump({'summary': summary, 'rows': rows}, f, indent=1)
    return 0 if batch_ok and not summary['not_killed'] and summary['killed'] == len(mutants) else 1


if __name__ == '__main__':
    sys.exit(main())
