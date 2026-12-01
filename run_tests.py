"""Run chargen's unit tests, one test file per subprocess, and print a summary.

    python3 run_tests.py [--python PY] [--jobs 4] [--timeout 600] [--json OUT] [-k REGEX] [--list] [--keep-tmp]

--python PY runs the tests with that interpreter (a venv with requirements.txt, and requirements-torch.txt for the
model tests). --json OUT writes every file's result, with each skipped test and its reason. --keep-tmp keeps the
temporary folder (HOME, session base, TMPDIR of the tests) and prints its path; without it the folder is removed when
the run ends.

Each test file runs in a fresh interpreter (the files put their own folders on sys.path and some set process-wide
environment). The runner sets a laptop-style, offline environment: no GPU (CUDA_VISIBLE_DEVICES empty), no Blender
(CHARGEN_BLENDER points nowhere unless you set it), a temporary HOME and session base.

Tests that need things this repository does not ship (MetaHuman assets and the data built from them, Blender 5.2.3,
a GPU, a rented machine, the private data folders, the LFM3 tokenizer files of $CHARGEN_LFM3_MODEL) skip themselves
unless the input is there, and the skip reason names it (most use testneeds.py at the repository root). A file that
cannot be imported because an optional package is not installed (jinja2, torch, bpy, cv2, ...) is counted as SKIPPED
with that reason, never as passed. Everything else that fails is a failure. Exit status 0 when nothing failed.
"""
import argparse, json, os, re, shutil, stat, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
TEST_DIRS = ('scene_server', 'runner', 'tools', 'explorer', 'design', 'training', 'studio', 'mh_env', 'mh_hair',
             'mh_hair2', 'mh_trial', 'mh_look', 'harness', 'photoreal', 'r1_codeact', 'h1', 'h1c')

DRIVER = r'''
import importlib.util, json, os, sys, unittest, io
path = sys.argv[1]
os.chdir(os.path.dirname(path))
sys.path.insert(0, os.path.dirname(path))
sys.path.insert(1, os.path.dirname(os.path.dirname(path)))
sys.path.append(os.environ['CHARGEN_TEST_ROOT'])
name = '_t_' + os.path.basename(path)[:-3]
out = {'file': path}
try:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
except unittest.SkipTest as e:
    out.update(status='skipped', reason=f'module skip: {e}'[:300]); print('@@RESULT@@' + json.dumps(out)); sys.exit(0)
except BaseException as e:
    out.update(status='import_error', reason=f'{type(e).__name__}: {e}'[:400]); print('@@RESULT@@' + json.dumps(out)); sys.exit(0)
suite = unittest.TestLoader().loadTestsFromModule(mod)
buf = io.StringIO()
res = unittest.TextTestRunner(stream=buf, verbosity=0).run(suite)
out.update(status='ran', tests=res.testsRun, failures=len(res.failures), errors=len(res.errors), skipped=len(res.skipped),
           expected_failures=len(res.expectedFailures), unexpected_successes=len(res.unexpectedSuccesses),
           detail=[(str(t), tb[-600:]) for t, tb in (res.failures + res.errors)[:5]],
           failed=[(t.id(), tb.strip().splitlines()[-1][:300] if tb.strip() else '') for t, tb in res.failures + res.errors],
           skips=[(t.id(), str(r)[:400]) for t, r in res.skipped])
print('@@RESULT@@' + json.dumps(out))
'''

# Optional packages: a test file that cannot be imported without one of these is skipped with the reason. numpy and
# Pillow are not optional. The first two groups come with requirements.txt and requirements-torch.txt; Blender's
# modules come with Blender, the measure tools' (cv2, mediapipe, scipy, ...) with their own environment.
PIP_BASE = ('jinja2', 'markupsafe', 'tokenizers', 'huggingface_hub', 'yaml')
PIP_TORCH = ('torch', 'torchvision', 'transformers', 'peft', 'accelerate', 'safetensors', 'psutil', 'regex')
OTHER = ('bpy', 'mathutils', 'bmesh', 'bpy_extras', 'addon_utils', 'unreal', 'gpu', 'cycles', 'cv2', 'mediapipe',
         'insightface', 'onnxruntime', 'scipy', 'matplotlib', 'vllm', 'trl', 'datasets')
OPTIONAL = re.compile(r"No module named '(" + '|'.join(re.escape(m) for m in PIP_BASE + PIP_TORCH + OTHER) + r")[.']")


def optional_reason(reason):
    """The skip reason for an import error that names a missing optional package, else None."""
    m = OPTIONAL.search(reason)
    if not m:
        return None
    how = ('pip install -r requirements.txt' if m.group(1) in PIP_BASE else
           'pip install -r requirements-torch.txt' if m.group(1) in PIP_TORCH else None)
    return 'needs an optional package that is not installed' + (f' ({how})' if how else '') + ': ' + reason


def remove_tmp(tmp):
    """Remove the run's temporary folder. A test may leave a folder without write permission: those are made
    writable first (real folders only; a link is removed, never followed). Returns True when the folder is gone."""
    for dp, dn, _fn in os.walk(tmp):
        for d in dn:
            p = os.path.join(dp, d)
            try:
                st = os.lstat(p)
                if stat.S_ISDIR(st.st_mode) and (st.st_mode & 0o700) != 0o700:
                    os.chmod(p, st.st_mode | 0o700)
            except OSError:
                pass
    shutil.rmtree(tmp, ignore_errors=True)
    return not os.path.lexists(tmp)


TMP_MAX = 50        # bytes: runner/link.py refuses a control socket path over 107 bytes, ~53 below the folder


def find_tests(k=None):
    out = []
    for d in TEST_DIRS:
        for dp, dn, fn in os.walk(os.path.join(ROOT, d)):
            dn[:] = [x for x in dn if x not in ('__pycache__',)]
            for f in sorted(fn):
                if f.endswith('.py') and (f.startswith('test_') or f.endswith('_test.py')):
                    p = os.path.join(dp, f)
                    if not k or re.search(k, os.path.relpath(p, ROOT)):
                        out.append(p)
    return sorted(out)


def run_one(path, timeout, py, env):
    t0 = time.monotonic()
    try:
        p = subprocess.run([py, '-I', '-B', '-c', DRIVER, path], capture_output=True, text=True, timeout=timeout, env=env)
        line = [l for l in p.stdout.splitlines() if l.startswith('@@RESULT@@')]
        r = json.loads(line[-1][10:]) if line else {'file': path, 'status': 'crash', 'reason': (p.stderr or p.stdout)[-400:]}
    except subprocess.TimeoutExpired:
        r = {'file': path, 'status': 'timeout', 'reason': f'over {timeout} s'}
    r['seconds'] = round(time.monotonic() - t0, 1)
    r['file'] = os.path.relpath(path, ROOT)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--timeout', type=int, default=600)
    ap.add_argument('--json')
    ap.add_argument('-k', help='regular expression on the test file path')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--keep-tmp', action='store_true', help='keep the temporary folder and print its path')
    a = ap.parse_args()
    files = find_tests(a.k)
    if a.list:
        print('\n'.join(os.path.relpath(f, ROOT) for f in files)); return 0
    tmp = tempfile.mkdtemp(prefix='chargen-tests-')
    if len(os.fsencode(tmp)) > TMP_MAX:
        print(f'warning: the temporary folder {tmp} is {len(os.fsencode(tmp))} bytes long; the tests that start an '
              f'episode put a control socket about 53 bytes below it, and a socket path may have at most 107 bytes, '
              f'so those tests fail: set TMPDIR to a short folder such as /tmp', file=sys.stderr, flush=True)
    try:
        return run(a, files, tmp)
    finally:
        if a.keep_tmp:
            print(f'temporary folder kept: {tmp}')
        elif not remove_tmp(tmp):
            print(f'could not remove the temporary folder {tmp}')


def run(a, files, tmp):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('CHARGEN_', 'TRAIN1_', 'R2_'))}
    env.update(HOME=os.path.join(tmp, 'home'), CHARGEN_LAPTOP='1', CHARGEN_SESSION_BASE=os.path.join(tmp, 'sess'),
               CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', TMPDIR=tmp,
               CHARGEN_BLENDER=os.environ.get('CHARGEN_BLENDER', os.path.join(tmp, 'no-blender')),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    os.makedirs(env['HOME']); os.makedirs(env['CHARGEN_SESSION_BASE'], mode=0o700)
    env['CHARGEN_TEST_ROOT'] = ROOT
    model = os.environ.get('CHARGEN_LFM3_MODEL')        # the model folder (files: testneeds.LFM3_PROCESSOR_FILES; no weights)
    if model:
        os.makedirs(os.path.join(env['HOME'], 'models'))
        os.symlink(os.path.abspath(os.path.expanduser(model)), os.path.join(env['HOME'], 'models', 'lfm3-vl-2b'))
        env['CHARGEN_LFM3_MODEL'] = os.path.join(env['HOME'], 'models', 'lfm3-vl-2b')
    results = []
    with ThreadPoolExecutor(a.jobs) as ex:
        for r in ex.map(lambda f: run_one(f, a.timeout, a.python, env), files):
            why = optional_reason(r.get('reason', '')) if r['status'] == 'import_error' else None
            if why:
                r['status'], r['reason'] = 'skipped', why
            results.append(r)
            print(f"{r['status']:13s} {r['file']}  {r.get('tests', '')}"
                  f"{' F%d E%d S%d K%d' % (r['failures'], r['errors'], r['skipped'], r['expected_failures']) if r['status'] == 'ran' else ''}  "
                  f"{r.get('reason', '')[:140]}", flush=True)
    tot = {'files': len(results), 'files_ran': sum(r['status'] == 'ran' for r in results),
           'files_skipped': sum(r['status'] == 'skipped' for r in results),
           'files_broken': sum(r['status'] in ('import_error', 'crash', 'timeout') for r in results),
           'tests': sum(r.get('tests', 0) for r in results),
           'failures': sum(r.get('failures', 0) + r.get('errors', 0) for r in results),
           'skipped_tests': sum(r.get('skipped', 0) for r in results),
           'known_failures': sum(r.get('expected_failures', 0) for r in results),
           'unexpected_successes': sum(r.get('unexpected_successes', 0) for r in results)}
    tot['passed'] = (tot['tests'] - tot['failures'] - tot['skipped_tests'] - tot['known_failures']
                     - tot['unexpected_successes'])
    print(json.dumps(tot))
    why = {}
    for r in results:
        for _, w in r.get('skips', []):
            why[w] = why.get(w, 0) + 1
        if r['status'] == 'skipped':
            why[r['reason']] = why.get(r['reason'], 0) + 1
    if why:
        print('most common skip reasons (tests; a skipped file counts once):')
        for w, n in sorted(why.items(), key=lambda x: -x[1])[:10]:
            print(f'  {n:5d}  {w[:200]}')
    if a.json:
        json.dump({'total': tot, 'results': sorted(results, key=lambda r: r['file'])}, open(a.json, 'w'), indent=1)
    return 0 if tot['failures'] == 0 and tot['files_broken'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
