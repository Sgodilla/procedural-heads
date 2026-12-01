"""P5 mutants of the eyes part (PREREG draft 2 §8.4). chargen scene_server, 15 Nov 2026.

    TMPDIR=/var/tmp/... nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_eyes_mutants.py \
        --kind pure|blender|all [--only M-4,M-5] --out TABLE.json

Each mutant runs in a FRESH full copy of the tree with NO links (review SHOULD 2, 16 Nov: the tree's files as
`git ls-files -co --exclude-standard` lists them, copied once into a base and copied again per mutant; a link
anywhere, or an edit whose real path is outside the copy, is a harness error) and a FRESH `python -I` process. A
kill counts only for the named reason:
  pure     a named test of m1_eyes_pure_test.py (or, written 'bk:Class.test', of m1_eyes_backend_test.py) FAILS
           (not ERROR) with an AssertionError raised by an assert line inside that test's own body (its line is
           recorded in the table);
  blender  m1_eyes_blender_test.py --quick (A, B, A against a fresh A; B-10's pattern switch; a T3 ok-False
           injection; B-15's half-done iris) shows the named fact.
M-0 is the control (no edit): every named test passes and every quick fact is clean. A mutation whose text is not
found exactly once is an ERROR of the harness, never a kill. The table holds names, line numbers and booleans only.
"""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
PY = sys.executable
PURE = 'scene_server/tests/m1_eyes_pure_test.py'
BKT = 'scene_server/tests/m1_eyes_backend_test.py'
BACKEND = 'scene_server/backend.py'
BLEND = 'scene_server/tests/m1_eyes_blender_test.py'
EYES = 'scene_server/prim/eyes.py'
BUILD = 'scene_server/prim/eyes_build.py'
WORKER = 'scene_server/worker.py'
SERVER = 'design/primitives/proto/server.py'
EPISODE = 'scene_server/episode.py'

# (id, what, kind, [(file, old, new)], killers, reason)
#   pure killers: 'Class.test_name'; blender killers: a fact of the quick summary
MUTANTS = [
    ('M-0', 'control: no edit', 'both', [], None, None),
    ('M-1', 'resolve drops limbal_strength (always the default)', 'pure',
     [(EYES, "out[key] = _check(key, kw[arg]) if arg in kw else DEFAULTS[key]",
       "out[key] = _check(key, kw[arg]) if arg in kw and key != 'limbal_strength' else DEFAULTS[key]")],
     ['Rows.test_s03_each_row_changes_only_its_keys'], None),
    ('M-2', 'ring_radius and limbal_width swapped in ROWS', 'pure',
     [(EYES, "('radius_share', 'ring_radius')", "('radius_share', 'limbal_width')"),
      (EYES, "('width_share', 'limbal_width')", "('width_share', 'ring_radius')")],
     ['Rows.test_s01_rows_equal_api_and_coverage'], None),
    ('M-3', 'default melanin 1.95', 'pure',
     [(EYES, "DEFAULTS = {'melanin': 1.9,", "DEFAULTS = {'melanin': 1.95,")],
     ['Rows.test_s04_defaults_and_world_equal_the_generator', 'Rows.test_s01_rows_equal_api_and_coverage'], None),
    ('M-6', 'K_iris without the pattern sha256', 'pure',
     [(EYES, "'pattern_sha256': spec['pattern_sha256'] or OWN, 'world_iris'", "'pattern_sha256': OWN, 'world_iris'")],
     ['Spec.test_s16_iris_key'], None),
    ('M-7', 'K_iris without the resolved values', 'pure',
     [(EYES, "body = {'iris': spec['iris'],", "body = {'iris': None,")],
     ['Spec.test_s16_iris_key'], None),
    ('M-9', 'world.set_eye_occlusion accepted on the agent endpoint', 'pure',
     [(SERVER, "if name in LANG.gen_only and not (self.replay and name in REPLAY_CALLS):",
       "if name in LANG.gen_only and name != 'world.set_eye_occlusion' and not (self.replay and name in REPLAY_CALLS):")],
     ['Rows.test_s07b_agent_endpoint_refuses_set_eye_occlusion'], None),
    ('M-10', 'eyes.set_pupil_diameter accepted by resolve', 'pure',
     [(EYES, "k[0].startswith('eyes.') and k[0] not in ROWS:",
       "k[0].startswith('eyes.') and k[0] not in ROWS and k[0] != 'eyes.set_pupil_diameter':")],
     ['Rows.test_s06_refusals'], None),
    ('M-11a', 'iris_scored True on the deep tone when the verdict names it', 'pure',
     [(EYES, "return tone in IRIS_TONES and tone in tuple(v['tones'])", "return tone in tuple(v['tones'])")],
     ['IrisOff.test_s09_iris_scored'], None),
    ('M-11b', 'iris_scored True before G24', 'pure',
     [(EYES, "    if v is None:\n        return False\n", "    if v is None:\n        return True\n")],
     ['IrisOff.test_s09_iris_scored'], None),
    ('M-14', 'edge_soft 0.06 in the world constants', 'pure',
     [(EYES, "'edge_soft': 0.05", "'edge_soft': 0.06")],
     ['Rows.test_s04_defaults_and_world_equal_the_generator'], None),
    ('M-15', 'the spec omits the occlusion values (always the defaults)', 'pure',
     [(EYES, "'occlusion': occlusion_values(gen)", "'occlusion': dict(OCC_DEFAULT)")],
     ['Rows.test_s07_set_eye_occlusion_values'], None),
    ('M-17', 'render does not refuse an UNKNOWN part outside M0 (Q6; on P6\'s held-part check)', 'pure',
     [(WORKER, "            if st != C.OK and (p in C.M0_PARTS or st != C.EMPTY):",
       "            if st != C.OK and p in C.M0_PARTS:")],
     ['WorkerPlain.test_s18_render_refuses_unknown_parts'], None),
    ('M-18', 'start_rows draws when eyes are not built (N5)', 'pure',
     [(EYES, "    if not eyes_built(built):\n        return []\n    return draw_iris",
       "    if not eyes_built(built) and False:\n        return []\n    return draw_iris")],
     ['StartDraw.test_s15b_start_rows_follow_built'], None),
    ('M-19', 'the spec cross rule (pattern own <-> no sha256) dropped', 'pure',
     [(EYES, "    if own != (spec['pattern_sha256'] is None):", "    if False:")],
     ['Spec.test_s12_spec_and_worker_checks'], None),
    ('M-20', 'worker VERSION not bumped (O3)', 'pure',
     [(WORKER, "VERSION = 'scene_worker_m0_v7'", "VERSION = 'scene_worker_m0_v6'")],
     ['WorkerPlain.test_s17_worker_parts_and_version'], None),
    ('M-4', 'no remove_occlusion before apply_occlusion (T1)', 'blender',
     [(BUILD, "    me.remove_occlusion(head)                                # T1: its own offset must not enter the read\n",
       "")],
     'diff_fields', 'attrs'),
    ('M-5', 'refresh_head reads neutral_co with the occlusion offset on (T2)', 'blender',
     [(WORKER, "    off = [m for o in head.meshes.values() for m in o.modifiers if m.name == OCC_MODIFIER and m.show_viewport]",
       "    off = []")],
     'diff_fields', 'neutral_shell'),
    ('M-21', "the backend's pattern table falls back to {} when it cannot be read (the review's R-03)", 'pure',
     [(BACKEND, "            except (E.EyesRefused, OSError, ValueError) as e:\n",
       "            except (E.EyesRefused, OSError, ValueError) as e:\n                self._eyes_table = {}\n"
       "                return self._eyes_table\n")],
     ['bk:TableUnreadable.test_bk10_no_pinned_table_refuses_every_eye_call'], None),
    ('M-22', "on_prim's call-time whole eyes spec removed (the review's R-17)", 'pure',
     [(BACKEND, "            self.eyes_spec(name)                  # the whole eyes spec",
       "            pass                  # the whole eyes spec")],
     ['bk:TableUnreadable.test_bk10_no_pinned_table_refuses_every_eye_call'], None),
    # the bb908f3 rebase: the 12:59 must's start row, its START_DRAWS carry, and S-11b's creation pin
    ('M-23', "START_DRAWS without the eyes' entry (no carry through a build script)", 'pure',
     [(EPISODE, "START_DRAWS = {'skin': SKIN_START, 'eyes': EYES_START, 'env': ENV_START}",
       "START_DRAWS = {'skin': SKIN_START, 'env': ENV_START}")],
     ['bk:StartCarry.test_bk12_a_build_script_keeps_or_replaces_the_sclera_row'], None),
    ('M-24', 'the start sets no eye row (the 12:59 must dropped)', 'pure',
     [(EPISODE, "    rows = EYES.start_defaults(frozenset(built))\n", "    rows = []\n")],
     ['bk:StartCarry.test_bk11_start_calls_set_the_sclera_row',
      'bk:StartCarryReal.test_bk13_the_real_server_reads_the_sclera_row'], None),
    ('M-25', 'start_defaults ignores built (an eye row on a start without eyes, N5)', 'pure',
     [(EYES, "    if not eyes_built(built):\n        return []\n    return [(row,",
       "    if False:\n        return []\n    return [(row,")],
     ['StartDraw.test_s21_start_defaults_set_the_sclera_row'], None),
    ('M-26', "the start's sclera row at the range top, not the api default", 'pure',
     [(EYES, "{arg: DEFAULTS[key] for arg, key in ROWS[row]}", "{arg: RANGES[key][1] for arg, key in ROWS[row]}")],
     ['StartDraw.test_s21_start_defaults_set_the_sclera_row'], None),
    ('M-27', "the default replaces the task's own sclera row", 'pure',
     [(EPISODE, "    add = [(n, dict(kw)) for n, kw in rows if n not in have]\n",
       "    add = [(n, dict(kw)) for n, kw in rows]\n")],
     ['bk:StartCarry.test_bk11_start_calls_set_the_sclera_row'], None),
    ('M-28', 'a UV map made in production outside the stub template (S-11b)', 'pure',
     [(BUILD, "    me.remove_occlusion(head)                                # T1: its own offset must not enter the read\n",
       "    me.remove_occlusion(head)                                # T1: its own offset must not enter the read\n"
       "    head.meshes['eyeLeft_lod0_mesh'].data.uv_layers.new(name='DiffuseUV')\n")],
     ['Static.test_s11b_fixture_never_in_production'], None),
    ('M-29', "the stub template's UVs on the topo template too (S-11b)", 'pure',
     [(WORKER, "uvs=(kind == 'stub'))", "uvs=(kind in ('stub', 'topo')))")],
     ['Static.test_s11b_fixture_never_in_production'], None),
    ('M-8', 'apply_cornea called in build_eyes', 'blender',
     [(BUILD, "    bpy.context.view_layer.update()\n    assert_cornea_off(scene)",
       "    me.apply_cornea(head, maps)\n    bpy.context.view_layer.update()\n    assert_cornea_off(scene)")],
     'first_error', 'the cornea is on'),
    ('M-12', "mh_eyes' ok False ignored (T3)", 'blender',
     [(BUILD, "        if rec.get('ok') is not True:\n            raise E.EyesRefused(f'eyes: the iris step failed",
       "        if False:\n            raise E.EyesRefused(f'eyes: the iris step failed")],
     'T3_refused', False),
    ('M-13', "the T4 removal of the step's own 0-user pattern images skipped", 'blender',
     [(BUILD, "        purge_patterns(patterns_dir)\n", "")],
     'orphans', 'positive'),
    ('M-16', 'the iris memo never invalidated (neither before apply_iris nor on failure)', 'blender',
     [(BUILD, "        memo['iris'] = None                                  # the material is about to change\n", ""),
      (BUILD, "    except BaseException:\n        memo['iris'] = None\n        raise", "    except BaseException:\n        raise")],
     'B15_equal', False),
]


def links_in(top):
    """Every symbolic link under top (files and folders)."""
    out = []
    for dp, dns, fns in os.walk(top):
        out += [os.path.join(dp, n) for n in dns + fns if os.path.islink(os.path.join(dp, n))]
    return out


def make_base(base):
    """One full copy of this tree's files, no links: `git ls-files -co --exclude-standard` (tracked and untracked,
    not ignored; files deleted from the working tree skipped), each a regular file inside ROOT, copied once."""
    r = subprocess.run(['git', '-C', ROOT, 'ls-files', '-co', '--exclude-standard', '-z'], capture_output=True,
                       check=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'))
    top = os.path.join(base, 'tree')
    os.mkdir(top)
    root_real = os.path.realpath(ROOT) + os.sep
    n = 0
    for rel in sorted({x for x in r.stdout.decode().split('\0') if x}):
        src = os.path.join(ROOT, rel)
        if not os.path.lexists(src):
            continue
        if os.path.islink(src) or not os.path.isfile(src) or not os.path.realpath(src).startswith(root_real):
            raise RuntimeError(f'not a regular file inside the tree: {rel}')
        os.makedirs(os.path.dirname(os.path.join(top, rel)), exist_ok=True)
        shutil.copyfile(src, os.path.join(top, rel))
        n += 1
    if n < 100 or links_in(top):
        raise RuntimeError(f'the base copy is not a full, link-free tree ({n} files)')
    return top


def make_copy(base, edits):
    """A fresh full copy of the base tree (no links, checked), then the edits, each of whose old text must occur
    exactly once, written only to files whose real path is inside the copy."""
    root = tempfile.mkdtemp(prefix='p5mut-', dir=base)
    os.rmdir(root)
    shutil.copytree(os.path.join(base, 'tree'), root, symlinks=True)
    bad = links_in(root)
    if bad:
        raise RuntimeError(f'{len(bad)} links in the mutant tree: {bad[:3]}')
    root_real = os.path.realpath(root) + os.sep
    for rel, old, new in edits:
        p = os.path.join(root, rel)
        if not os.path.realpath(p).startswith(root_real) or os.path.islink(p):
            raise RuntimeError(f'{rel}: the edit would land outside the mutant tree')
        with open(p) as f:
            s = f.read()
        n = s.count(old)
        if n != 1:
            raise RuntimeError(f'{rel}: the mutation text occurs {n} times')
        with open(p, 'w') as f:
            f.write(s.replace(old, new))
    return root


def test_spans(path):
    """{'Class.test': (first line, last line)} of the test methods in a test file."""
    out = {}
    tree = ast.parse(open(path).read())
    for c in tree.body:
        if isinstance(c, ast.ClassDef):
            for f in c.body:
                if isinstance(f, ast.FunctionDef) and f.name.startswith('test_'):
                    out[f'{c.name}.{f.name}'] = (f.lineno, f.end_lineno)
    return out


RUNNER = r"""
import importlib.util, json, sys, traceback, unittest
tf, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
spec = importlib.util.spec_from_file_location('p5pure', tf)
mod = importlib.util.module_from_spec(spec)
sys.modules['p5pure'] = mod
spec.loader.exec_module(mod)
res = {}

class R(unittest.TestResult):
    def _put(self, test, st, err=None):
        n = test.id().split('.', 1)[1]
        old = res.get(n)
        tb = ''.join(traceback.format_exception(*err)) if err else ''
        if old is None or old[0] == 'ok':
            res[n] = [st, tb]
        elif st != 'ok':
            res[n] = [old[0] if old[0] == 'ERROR' else st, old[1] + tb]
    def addSuccess(self, t): self._put(t, 'ok')
    def addFailure(self, t, e): self._put(t, 'FAIL', e)
    def addError(self, t, e): self._put(t, 'ERROR', e)
    def addSkip(self, t, why): self._put(t, 'skipped')
    def addSubTest(self, t, sub, e):
        if e is not None:
            self._put(t, 'FAIL' if issubclass(e[0], t.failureException) else 'ERROR', e)

suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n, mod) for n in names)
suite.run(R())
json.dump(res, open(out, 'w'))
"""


def run_tests(tf, names, env, cwd):
    """{test: (status, traceback text)} from a fresh `python -I` running the named tests of tf (subTest failures
    count: run_tests.py's hole is not inherited)."""
    fd, out = tempfile.mkstemp(suffix='.json', dir=cwd)
    os.close(fd)
    r = subprocess.run([PY, '-I', '-B', '-W', 'ignore', '-c', RUNNER, tf, out] + list(names), capture_output=True,
                       text=True, timeout=600, env=env, cwd=cwd)
    try:
        with open(out) as f:
            res = {k: tuple(v) for k, v in json.load(f).items()}
    except (OSError, ValueError):
        res = {}
    os.unlink(out)
    return r.returncode, res, (r.stdout + r.stderr)[-1500:]


def assertion_line(block, test_file, span):
    """The line number inside the named test's body where the AssertionError was raised, else None."""
    if not re.search(r'^AssertionError', block, re.M):         # the failure's own exception line
        return None
    lines = [int(x) for x in re.findall(r'File "' + re.escape(test_file) + r'", line (\d+)', block)]
    inside = [n for n in lines if span[0] <= n <= span[1]]
    return inside[-1] if inside else None


def run_pure(mid, edits, killers, base, env):
    root = make_copy(base, edits)
    names = killers or sorted({k for m in MUTANTS if m[2] == 'pure' for k in m[4]})
    t = time.time()
    row = {'id': mid, 'kind': 'pure', 'seconds': 0.0, 'rc': [], 'tests': {}}
    killed = False
    for prefix, rel in (('', PURE), ('bk:', BKT)):
        mine = [n[len(prefix):] for n in names if (n.startswith('bk:') if prefix else not n.startswith('bk:'))]
        tf = os.path.join(root, rel)
        if not mine or not os.path.isfile(tf):             # the main diff alone has no backend test file
            continue
        spans = test_spans(tf)
        rc, res, tail = run_tests(tf, mine, env, root)
        row['rc'].append(rc)
        if not res:
            row.setdefault('tail', tail)
        for n in mine:
            st, block = res.get(n, ('missing', ''))
            ln = assertion_line(block, tf, spans[n]) if st == 'FAIL' else None
            src = open(tf).read().splitlines()[ln - 1].strip()[:160] if ln else None
            row['tests'][prefix + n] = {'status': st, 'assert_line': ln, 'assert_src': src}
            killed = killed or (st == 'FAIL' and ln is not None)
    row['seconds'] = round(time.time() - t, 1)
    if mid == 'M-0':
        row['verdict'] = 'clean' if all(v['status'] == 'ok' for v in row['tests'].values()) else 'CONTROL FAILED'
    else:
        row['verdict'] = 'killed' if killed else (
            'error (not a kill)' if any(v['status'] in ('ERROR', 'missing') for v in row['tests'].values())
            else 'SURVIVED')
    shutil.rmtree(root, ignore_errors=True)
    return row


def run_blender(mid, edits, fact, want, base, env, out_dir):
    root = make_copy(base, edits)
    out = os.path.join(out_dir, f'quick_{mid}.json')
    t = time.time()
    r = subprocess.run([PY, '-I', '-B', '-W', 'ignore', os.path.join(root, BLEND), '--quick', out],
                       capture_output=True, text=True, timeout=900, env=env, cwd=root)
    row = {'id': mid, 'kind': 'blender', 'seconds': round(time.time() - t, 1), 'rc': r.returncode}
    s = {}
    if os.path.isfile(out):
        with open(out) as f:
            s = json.load(f)
    row.update({k: s.get(k) for k in ('first_error', 'checks', 'diff_fields', 'skipped')})
    if s.get('blender_failed'):
        row['blender_failed'] = s['blender_failed'][-600:]
    ck = s.get('checks') or {}
    clean = (s.get('first_error') is None and s.get('diff_fields') == [] and ck.get('orphans') == 0 and
             ck.get('T3_refused') is True and ck.get('B15_equal') is True)
    if mid == 'M-0':
        row['verdict'] = 'clean' if clean else 'CONTROL FAILED'
    elif s.get('skipped') or s.get('blender_failed') or not s:
        row['verdict'] = 'not run' if s.get('skipped') else 'error (not a kill)'
    else:
        if fact == 'diff_fields':
            hit = want in (s.get('diff_fields') or [])
        elif fact == 'first_error':
            hit = want in (s.get('first_error') or '')
        elif fact == 'orphans':
            hit = isinstance(ck.get('orphans'), int) and ck['orphans'] > 0
        else:
            hit = ck.get(fact) is want
        row['verdict'] = 'killed' if hit else 'SURVIVED'
        row['reason'] = f'{fact} {want!r}'
    shutil.rmtree(root, ignore_errors=True)
    return row


def main(argv):
    kind = argv[argv.index('--kind') + 1] if '--kind' in argv else 'all'
    only = set(argv[argv.index('--only') + 1].split(',')) if '--only' in argv else None
    out = argv[argv.index('--out') + 1]
    base = tempfile.mkdtemp(prefix='p5mutbase-', dir=os.environ.get('TMPDIR') or '/var/tmp')
    make_base(base)
    out_dir = os.path.dirname(os.path.abspath(out))
    env = dict(os.environ)
    rows = []
    for mid, what, k, edits, killers, want in MUTANTS:
        if only and mid not in only:
            continue
        if k == 'pure' and any(n.startswith('bk:') for n in killers) and not os.path.isfile(os.path.join(ROOT, BKT)):
            rows.append({'id': mid, 'kind': k, 'what': what, 'verdict': 'n/a: the backend turn is not applied'})
            print(f'{mid:6s} pure    n/a (no backend turn)          {what}', flush=True)
            continue
        try:
            if k in ('pure', 'both') and kind in ('pure', 'all'):
                row = run_pure(mid, edits, killers if k == 'pure' else None, base, env)
                row['what'] = what
                rows.append(row)
                print(f'{mid:6s} pure    {row["verdict"]:20s} {row["seconds"]:6.1f} s  {what}', flush=True)
            if k in ('blender', 'both') and kind in ('blender', 'all'):
                row = run_blender(mid, edits, killers, want, base, env, out_dir)
                row['what'] = what
                rows.append(row)
                print(f'{mid:6s} blender {row["verdict"]:20s} {row["seconds"]:6.1f} s  {what}', flush=True)
        except Exception as e:                          # noqa: BLE001 - a harness error is never a kill
            rows.append({'id': mid, 'kind': k, 'what': what, 'verdict': f'HARNESS ERROR: {type(e).__name__}: {e}'})
            print(f'{mid:6s} HARNESS ERROR {e}', flush=True)
    shutil.rmtree(base, ignore_errors=True)
    with open(out, 'w') as f:
        json.dump({'schema': 'p5_eyes mutants v1', 'rows': rows}, f, indent=1)
    bad = [r for r in rows if r['verdict'] not in ('killed', 'clean') and not r['verdict'].startswith('n/a')]
    print(f'{len(rows)} rows; not killed / not clean: {[r["id"] + " " + r["kind"] for r in bad]}', flush=True)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
