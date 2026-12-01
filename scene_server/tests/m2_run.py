"""Run P12's measure-service tests, each file in a fresh process (M2 exits 3-5).

    cd procedural-heads && nice -n 19 <lfm3-probe venv>/bin/python -I -B scene_server/tests/m2_run.py [--tools] [-k SUBSTR]
        [--json OUT]

The plain group runs on this interpreter (the authority's). --tools adds m2_service_test, which starts venv_tools'
interpreter ($CHARGEN_MEASURE_PYTHON, else <repo>/venv_tools/bin/python, else the main tree's beside a worktree) for
the service process. Exit 0 only when every file ran with no failure, no error and no skip but ALLOWED_SKIPS. Counts come from unittest's own
result in each child (subTest failures count as failures there; this runner has no subTest hole).
"""
import json
import os
import subprocess
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PLAIN = ('m2_pins_test', 'm2_static_test', 'm2_rules_test', 'm2_client_test', 'm2_authority_test', 'm2_shape_test')
TOOLS = ('m2_service_test', 'm2_shape_service_test', 'm2_colour_test', 'm2_light_test', 'm2_pose_test',
         'm2_readout_test')
# files that run IN venv_tools' interpreter (cv2 in process: P13's colour, light and pose bodies on given detections):
# `--one` re-runs itself under it, so m2_mutate's targets work the same way
IN_TOOLS = ('m2_colour_test', 'm2_light_test', 'm2_pose_test', 'm2_readout_test')


def tools_python():
    """$CHARGEN_MEASURE_PYTHON, else <repo>/venv_tools/bin/python, else the main tree's beside a worktree (m2_common's
    rule); None when none exists."""
    root = os.path.dirname(os.path.dirname(HERE))
    for c in (os.environ.get('CHARGEN_MEASURE_PYTHON'), os.path.join(root, 'venv_tools', 'bin', 'python'),
              os.path.join(os.path.dirname(os.path.dirname(root)), 'chargen', 'venv_tools', 'bin', 'python')):
        if c and os.path.isfile(c):
            return c
    return None
MARK = '@@M2_RESULT@@ '
# the only skip a run may report (review SHOULD 8): the E9R probe reads renders on D:, which may be unmounted. Any
# other skip (no venv_tools, no main assets, ...) fails the run: the core real-service tests never skip silently.
ALLOWED_SKIPS = {'m2_service_test.Real.test_probe_e9r_aggregates': 'D: is not mounted (E9R renders)',
                 'm2_shape_service_test.E9R.test_turned_render_refuses': 'D: is not mounted (E9R renders)',
                 'm2_shape_service_test.E9R.test_one_image_gives_current': 'D: is not mounted (E9R renders)',
                 'm2_shape_service_test.E9R.test_swap_and_scale': 'D: is not mounted (E9R renders)',
                 'm2_shape_test.RealAuthority.test_f_current_is_the_live_face': 'the face data on D: is not here',
                 'm2_shape_test.RealAuthority.test_no_face_yet_is_a_refusal': 'the face data on D: is not here',
                 'm2_colour_test.Real.test_e9r_reads': 'D: is not mounted (E9R renders)',
                 'm2_colour_test.ScleraGain.test_sclera_dl_follows_a_linear_gain': 'D: is not mounted (E9R renders)'}


def run_one(mod, k=None):
    sys.path.insert(0, HERE)
    m = __import__(mod)
    suite = unittest.defaultTestLoader.loadTestsFromModule(m)
    if k:
        suite = unittest.TestSuite(t for t in _flat(suite) if k in t.id())
    r = unittest.TextTestRunner(stream=sys.stderr, verbosity=1).run(suite)
    out = {'file': mod, 'ran': r.testsRun, 'failures': len(r.failures), 'errors': len(r.errors),
           'skipped': len(r.skipped), 'expected_failures': len(r.expectedFailures),
           'unexpected_successes': len(r.unexpectedSuccesses),
           'failed': sorted({t.id() for t, _ in r.failures + r.errors}),
           'skips': sorted({f'{t.id()}: {why}' for t, why in r.skipped})}
    print(MARK + json.dumps(out), flush=True)
    return 0 if r.wasSuccessful() else 1


def _allowed_skip(s):
    tid, _, why = s.partition(': ')
    return ALLOWED_SKIPS.get(tid) == why


def _flat(s):
    for t in s:
        if isinstance(t, unittest.TestSuite):
            yield from _flat(t)
        else:
            yield t


def main(argv):
    if argv[:1] == ['--one']:
        if argv[1] in IN_TOOLS and os.environ.get('M2_IN_TOOLS') != '1':
            py = tools_python()
            if py is None:
                print(MARK + json.dumps({'file': argv[1], 'ran': 0, 'failures': 0, 'errors': 1, 'skipped': 0,
                                         'failed': ['(no venv_tools interpreter)'], 'skips': []}), flush=True)
                return 1
            return subprocess.run([py, '-I', '-B', '-W', 'ignore::ResourceWarning', os.path.abspath(__file__)] + argv,
                                  env=dict(os.environ, M2_IN_TOOLS='1'), timeout=1800).returncode
        return run_one(argv[1], argv[2] if len(argv) > 2 else None)
    k = argv[argv.index('-k') + 1] if '-k' in argv else None
    out_json = argv[argv.index('--json') + 1] if '--json' in argv else None
    files = PLAIN + (TOOLS if '--tools' in argv else ())
    results, t0 = [], time.time()
    for mod in files:
        t = time.time()
        cmd = [sys.executable, '-I', '-B', '-W', 'ignore::ResourceWarning', os.path.abspath(__file__), '--one', mod] + \
            ([k] if k else [])
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        res = None
        for line in p.stdout.splitlines():
            if line.startswith(MARK):
                res = json.loads(line[len(MARK):])
        if res is None:
            res = {'file': mod, 'ran': 0, 'failures': 0, 'errors': 1, 'skipped': 0, 'failed': ['(no result line)'],
                   'skips': []}
        res['rc'] = p.returncode
        res['seconds'] = round(time.time() - t, 2)
        if p.returncode != 0:
            res['stderr_tail'] = p.stderr[-3000:]
        results.append(res)
        print(f'{mod}: ran {res["ran"]} fail {res["failures"]} err {res["errors"]} skip {res["skipped"]} '
              f'rc {p.returncode} ({res["seconds"]} s)', flush=True)
        for s in res.get('skips', []):
            print(f'    skipped: {s}', flush=True)
        if p.returncode != 0:
            print(res['stderr_tail'], flush=True)
    tot = {k2: sum(r.get(k2, 0) for r in results) for k2 in ('ran', 'failures', 'errors', 'skipped')}
    bad_skips = [s for r in results for s in r.get('skips', []) if not _allowed_skip(s)]
    for s in bad_skips:
        print(f'    NOT ALLOWED skip: {s}', flush=True)
    tot['skips_not_allowed'] = len(bad_skips)
    ok = all(r['rc'] == 0 and not r['failures'] and not r['errors'] for r in results) and not bad_skips
    print(f'TOTAL ran {tot["ran"]} failures {tot["failures"]} errors {tot["errors"]} skipped {tot["skipped"]} '
          f'(not allowed {len(bad_skips)}) '
          f'({round(time.time() - t0, 1)} s): {"OK" if ok else "FAILED"}', flush=True)
    if out_json:
        with open(out_json, 'w') as f:
            json.dump({'ok': ok, 'total': tot, 'files': results, 'python': sys.version.split()[0]}, f, indent=1)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
