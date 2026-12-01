"""P26b's mutants of the G14 read (patch A): runner/r3a_g14_read.py and r3a_render.py's --skip-pool,
and the mutant harness that r3a_dataset_mutants.py (patch B) reuses, loaded by path.

P26a's harness form (runner/tests/r3a_target_mutants.py): each mutant must be killed by an assertion (FAIL) of a test
named for it; the source tree is never edited. Every mutant runs on its own copy: runner/ copied, the other top-level
folders hard-linked file by file, the other top-level entries symlinked (make_copy), so the harness refuses a main
checkout (.git a folder) or a tree sharing an inode with main's files (root_problem), refuses a mutant whose target
is not a runner/ file, and hashes every file a copy reaches through a link (linked_sources) before the run and again
after the baseline and after each mutant (a write, new file or missing file stops the batch). A fresh `python -I -B`
process per test file, stdin from /dev/null, warnings off, no BLAS thread variable; RUNNER_TEST_TMP and TMPDIR are a
folder next to the copy. Kills are counted by reason: FAIL = an assertion (a subTest's FAIL counts for its test),
ERROR = an exception (not a kill), ok = survived. Before any mutant the unmutated copy must pass every test file
involved (a skipped test is allowed but never kills), with every test of each file read. Each mutant's old text must
occur exactly once and the mutated file must compile. The work folder is removed at the end.

    nice -n 19 ~/venvs/chargen-model/bin/python -I -B runner/tests/r3a_g14_mutants.py \
        --work /var/tmp/p26b_tmp/mutants [--only ID,ID] [--json OUT]
Exit 0 when every mutant is killed by an assertion, else 1.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.dirname(HERE)
ROOT = os.path.dirname(RUNNER)
GR, RD = 'runner/r3a_g14_read.py', 'runner/r3a_render.py'
GT, ST = 'runner/tests/m4_r3a_g14_read_test.py', 'runner/tests/m4_r3a_small_start_test.py'
NAME = {GT: 'm4_r3a_g14_read_test', ST: 'm4_r3a_small_start_test'}
BLAS_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')

# (id, file, old, new, [(test file, 'Class.test')], what the mutant breaks)
MUTANTS = [
    # ---- the G14 read
    ('g01', GR, "        if sorted(where) != sorted(want):", "        if False:", [(GT, 'TestStage.test_refusals')],
     'the render folders need not cover the draw'),
    ('g02', GR, "        if sha256_bytes(data) != h or not data.startswith(PNG_MAGIC):",
     "        if sha256_bytes(data) != h:", [(GT, 'TestStage.test_a_non_png_file_is_refused')],
     'a staged shot need not be a PNG'),
    ('g03', GR, "        n = f'{h}.{EXT}'", "        n = f'{h}.jpg'", [(GT, 'TestStage.test_the_inputs')],
     'ruled (A): a name misstates its format'),
    ('g04', GR, "        if (rec.get('meta') or {}).get('face_state_sha256') != T.T_START_POOL_SHA:",
     "        if False:", [(GT, 'TestStage.test_refusals')], 'a pooled mean that is not T-START\'s'),
    ('g05', GR, "            if st == 'lost':\n                raise G14Error", "            if False:\n"
                "                raise G14Error", [(GT, 'TestRead.test_stops_tear_down')], 'a lost read waits on'),
    ('g06', GR, "    bad = output_problems(local, spec, screen)\n    if bad:",
     "    bad = output_problems(local, spec, screen)\n    if False:",
     [(GT, 'TestRead.test_the_output_is_checked_after_teardown')], 'the fetched output is not checked'),
    ('g07', GR, "    R.install_hook()                                     # R-1", "    pass  # R-1",
     [(GT, 'TestStage.test_r1_no_label_open_in_stage')], 'R-1: stage opens a label file'),
    ('g08', GR, "        if rnd.run_id != spec['run_id'] or rnd.role != 'judge':", "        if False:",
     [(GT, 'TestRead.test_resume_polls_first')], 'a resumed round of another run or role reads this one'),
    ('g09', GR, "        if sha256_file(os.path.join(os.path.dirname(path), n)) != sm['files'][n]:",
     "        if False:",
     [(GT, 'TestStage.test_load_spec_refuses_a_changed_file'),
      (GT, 'TestRead.test_a_changed_stage_file_refuses_before_any_box')], 'a changed input file is read'),
    ('g10', GR, "    if not rp.startswith(d.rstrip(os.sep) + os.sep):\n        return f'OUT is strictly under",
     "    if False:\n        return f'OUT is strictly under", [(GT, 'TestStage.test_refusals')],
     'addendum 1: real renders are copied outside D:'),
    ('g11', GR, "    if not os.path.ismount(D_MOUNT):", "    if False:", [(GT, 'TestStage.test_refusals')],
     'addendum 1: with D: absent the stage falls back to the folder under /data'),
    # ---- v2 review: the 7 survivors and error-only kills, and the v3 code
    ('g12', GR, "    if os.stat(near).st_dev != os.stat(D_MOUNT).st_dev:\n        return 'OUT is not on D:",
     "    if False:\n        return 'OUT is not on D:", [(GT, 'TestStage.test_out_is_made_on_d_only')],
     'addendum 1: OUT on another device than D:\'s'),
    ('g13', GR, "    if not (isinstance(sd, str) and os.path.realpath(sd) == os.path.join(",
     "    if False and (os.path.join(",
     [(GT, 'TestStage.test_load_spec_refuses_another_stage_dir_or_count')], 'a spec naming another stage folder'),
    ('g14', GR, "    if len(spec.get('images') or {}) != sm['n_images']:", "    if False:",
     [(GT, 'TestStage.test_load_spec_refuses_another_stage_dir_or_count')], 'a spec of another image count'),
    ('g15', GR, "    if not people_only and os.path.realpath(pool_dir) not in dirs:", "    if False:",
     [(GT, 'TestStage.test_refusals')],
     'a pool folder that is not a render folder'),
    ('g16', GR, "    except (R.RenderError, T.TargetError) as e:", "    except R.RenderError as e:",
     [(GT, 'TestStage.test_refusals')], 'a TargetError leaves stage unrefused (a traceback)'),
    ('g17', GR, "    if attempt not in (1, 2):", "    if False:",
     [(GT, 'TestRead.test_a_lost_attempt_names_attempt_2')],
     'a third attempt'),
    ('g18', GR, "    probs = people_folder_problems(dirs) if people_only else folder_problems(dirs, pool_dir)\n    if probs:",
     "    probs = people_folder_problems(dirs) if people_only else folder_problems(dirs, pool_dir)\n    if False:",
     [(GT, 'TestStage.test_the_folders_are_one_reads')],
     'SHOULD 1: folders of another device, tier, template, build or pooled mean are staged together'),
    ('g19', GR, "        diff = [k for k in SAME if sm.get(k) != psm[k]]",
     "        diff = [k for k in SAME if k != 'device' and sm.get(k) != psm[k]]",
     [(GT, 'TestStage.test_the_folders_are_one_reads')], 'SHOULD 1: a CPU folder with a GPU pool folder'),
    ('g20', GR, "        if not (isinstance(pf, dict) and {k: pf.get(k) for k in want} == want):",
     "        if not isinstance(pf, dict):", [(GT, 'TestStage.test_the_folders_are_one_reads')],
     'SHOULD 1: a pool_from of another pool folder'),
    ('g21', GR, "    if 'pool_from' in psm:\n        return ['the pool folder skipped",
     "    if False:\n        return ['the pool folder skipped", [(GT, 'TestStage.test_the_folders_are_one_reads')],
     'SHOULD 1: a skip folder as the pool folder'),
    ('g22', GR, "    why = d_problem(out)" + " " * 33 + "# again, just before the first write\n    if why:",
     "    why = None\n    if why:", [(GT, 'TestStage.test_out_is_made_on_d_only')],
     'SHOULD 2: no second D: check before the first write'),
    ('g23', GR, "    if not (os.path.isdir(out) and not os.path.islink(out)) or st.st_dev != os.stat(D_MOUNT).st_dev:",
     "    if not (os.path.isdir(out) and not os.path.islink(out)):", [(GT, 'TestStage.test_out_is_made_on_d_only')],
     'SHOULD 2: OUT made on another device'),
    ('g24', GR, "                    if errs['run'] > POLL_ERRORS_MAX:",
     "                    if errs['run'] > POLL_ERRORS_MAX + 1:",
     [(GT, 'TestRead.test_poll_errors_are_ridden_out')], 'SHOULD 4: a fourth failed poll in a row is ridden out'),
    ('g25', GR, "                errs['run'] = 0\n", "                pass\n",
     [(GT, 'TestRead.test_poll_errors_are_ridden_out')], 'SHOULD 4: failed polls in a row counted across good ones'),
    ('g26', GR, "    if not isinstance(imgs, dict) or imgs != spec['images']:",
     "    if not isinstance(imgs, dict) or sorted(imgs.values()) != sorted(spec['images'].values()):",
     [(GT, 'TestRead.test_the_output_is_checked_after_teardown')], 'NIT 2: the output\'s names are not checked'),
    ('g27', GR, "    r.add_argument('--ledger', default=MAIN_LEDGER,",
     "    r.add_argument('--ledger', default=os.path.join(ROOT, 'photoreal', 'block_ledger.json'),",
     [(GT, 'TestOther.test_the_ledger_default_is_mains')], 'NIT 3: the ledger default is this tree\'s'),
    ('g28', GR, "    rec, _state = T.pool_record(F.PoolSampler(inputs, F.SharedMeshGuard(inputs)))",
     "    rec, _state = T.pool_record(F.PoolSampler(F.Inputs(), F.SharedMeshGuard(inputs)))",
     [(GT, 'TestOther.test_default_pool_record')], 'NIT 4: the sampler and its guard read two inputs'),
    ('g29', GR, "    except OSError as e:\n        if a.cmd != 'stage':",
     "    except ValueError as e:\n        if a.cmd != 'stage':",
     [(GT, 'TestStage.test_a_plain_os_error_is_a_refusal')], 'NIT 5: a plain OSError is a traceback'),
    ('r08', RD, "    if pool_from is not None:\n        sm['pool_from'] = pool_from",
     "    if False:\n        sm['pool_from'] = pool_from", [(ST, 'SkipPool.test_a_later_hold_renders_its_people_only')],
     'a skip folder\'s manifest does not name its pool folder'),
    # ---- --skip-pool
    ('r01', RD, "            raise RenderError('--skip-pool is for production refs only (never with --smoke)')",
     "            pass", [(ST, 'SkipPool.test_refusals')], '--skip-pool with --smoke'),
    ('r02', RD, "        if probs:\n            raise RenderError('--skip-pool refused: '",
     "        if False:\n            raise RenderError('--skip-pool refused: '", [(ST, 'SkipPool.test_refusals')],
     'a pool folder of another pooled mean, tier, device or template is used'),
    ('r03', RD, "    if 'pool_from' in sm:\n        raise RenderError('the render folder skipped",
     "    if False:\n        raise RenderError('the render folder skipped",
     [(ST, 'SkipPool.test_a_later_hold_renders_its_people_only')], 'screen_pool reads a skip folder'),
    ('r04', RD, "        if hashlib.sha256(img).hexdigest() != r.get('image_sha256'):\n"
                "            return [f'its image of",
     "        if False:\n            return [f'its image of", [(ST, 'SkipPool.test_refusals')],
     'a pool folder\'s changed image is accepted'),
    ('r05', RD, "    if 'pool_from' in sm:\n        probs.append('it skipped the pooled mean itself')",
     "    if False:\n        probs.append('it skipped the pooled mean itself')", [(ST, 'SkipPool.test_refusals')],
     'a skip folder stands in for the pooled mean'),
    ('r06', RD, "    if sorted(str(r.get('ref')) for r in mine) != sorted(sh['ref'] for sh in shots):", "    if False:",
     [(ST, 'SkipPool.test_refusals')], 'a pool folder without each screening shot once is used'),
    ('r07', RD, "        if (r.get('env_status'), r.get('character_rows_sha256')) != (POOL_ENV_STATUS,\n" + " " * 70 +
                "T.sha_of(pool_start_rows(sh, pb))):",
     "        if r.get('env_status') != POOL_ENV_STATUS:", [(ST, 'SkipPool.test_refusals')],
     'a pool row of other start rows is used'),
]

LINE = re.compile(r'^(test_\w+) \(__main__\.(\w+)\.\1\)(?:\n[^\n]*?)? \.\.\. (ok|FAIL|ERROR|skipped[^\n]*|)$', re.M)
SUB = re.compile(r'^  (test_\w+) \(__main__\.(\w+)\.\1\) .*? \.\.\. (FAIL|ERROR)$', re.M)
RANK = {'FAIL': 3, 'ERROR': 2, 'ok': 1}


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:                                      # another filesystem: a plain copy
        shutil.copy2(src, dst)


MAIN_TREE = os.path.expandvars('${CHARGEN_REPO}')                  # the private main tree, when set
MAIN_PROBES = ('design/primitives/api.json', 'design/primitives/cheatsheet.txt', 'scene_server/facelib.py',
               'mh_character/mhc_spec.py', 'photoreal/split_guard.py')     # main files: no tree may share their inodes


def linked_sources(root):
    """Every path a mutant copy reaches through links to root (make_copy hard-links the top-level folders' files and
    symlinks the other top-level entries; P26a's harness symlinks them all): the top-level files, and every file
    under each top-level folder but runner/ and dot names, links followed (a symlinked folder's files and a
    symlink's target included, each real folder once), outside __pycache__."""
    out, seen = [], set()
    for n in sorted(os.listdir(root)):
        s = os.path.join(root, n)
        if n == 'runner' or n.startswith('.'):
            continue
        if not os.path.isdir(s):
            out.append(s)
            continue
        for d, dirs, files in os.walk(s, followlinks=True):
            r = os.path.realpath(d)
            if r in seen:
                dirs[:] = []
                continue
            seen.add(r)
            dirs[:] = sorted(x for x in dirs if x != '__pycache__')
            out += [os.path.join(d, f) for f in sorted(files)]
    return out


def tree_hash(root):
    """{path: sha256} of linked_sources(root) (a dangling link: its link text): the guard's before and after."""
    out = {}
    for p in linked_sources(root):
        try:
            with open(p, 'rb') as fh:
                out[p] = hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            out[p] = 'link:' + os.readlink(p) if os.path.islink(p) else 'unreadable'
    return out


def check_tree(root, before, when):
    """Stop the batch when a file a copy reaches through its links was written, added or removed."""
    after = tree_hash(root)
    changed = sorted(os.path.relpath(p, root) for p in set(before) | set(after) if before.get(p) != after.get(p))
    if changed:
        raise SystemExit(f'{when}: {len(changed)} file(s) of {root} reached through the copies\' links changed, '
                         f'appeared or went: {changed[:5]}')


def root_problem(root, main=None):
    """Why a harness may not make copies of root: a main checkout (.git a folder), or a tree one of whose linked files
    is one of main's (a hard-linked export of main, or a link into it: the st_dev and st_ino of MAIN_PROBES)."""
    if os.path.isdir(os.path.join(root, '.git')):
        return (f'{root} is a main checkout (.git is a folder): the copies link to its files, so run the harness '
                f'from a worktree or an export only')
    main = MAIN_TREE if main is None else main
    ids = set()
    for rel in MAIN_PROBES:
        try:
            st = os.stat(os.path.join(main, rel))
        except OSError:
            continue
        ids.add((st.st_dev, st.st_ino))
    for p in linked_sources(root) if ids else ():
        try:
            st = os.stat(p)
        except OSError:
            continue
        if (st.st_dev, st.st_ino) in ids:
            return f'{os.path.relpath(p, root)} of {root} is main\'s own file (a shared inode): never copy from it'
    return None


def target_ok(file):
    """A mutant's target: a relative path inside runner/ (the only folder a copy owns; the rest is linked)."""
    return isinstance(file, str) and not os.path.isabs(file) and os.path.normpath(file) == file and \
        file.startswith('runner/') and '..' not in file.split('/')


def make_copy(dst):
    """runner/ copied; every other top-level folder hard-linked file by file (its links kept as links), so each
    module's path lies inside the copy, as r2's e7_guard requires (a symlinked design/ is 'another chargen tree').
    Mutants change runner/ files only (mutate), so a linked file is never written."""
    os.makedirs(dst)
    for n in os.listdir(ROOT):
        if n.startswith('.'):
            continue
        s, d = os.path.join(ROOT, n), os.path.join(dst, n)
        if n == 'runner':
            shutil.copytree(RUNNER, d, ignore=shutil.ignore_patterns('__pycache__'))
        elif os.path.isdir(s) and not os.path.islink(s):
            shutil.copytree(s, d, symlinks=True, copy_function=_link_or_copy,
                            ignore=shutil.ignore_patterns('__pycache__'))
        else:
            os.symlink(s, d)


def mutate(dst, file, old, new):
    if not target_ok(file):
        raise SystemExit(f'{file}: mutants change runner/ files only (the rest of the copy is linked)')
    path = os.path.join(dst, file)
    with open(path) as fh:
        src = fh.read()
    n = src.count(old)
    if n != 1:
        raise SystemExit(f'{file}: the mutant text occurs {n} times, not once: {old[:60]!r}')
    out = src.replace(old, new)
    try:
        compile(out, path, 'exec', dont_inherit=True)
    except SyntaxError as e:
        raise SystemExit(f'{file}: the mutant does not compile (line {e.lineno}): {old[:60]!r}')
    with open(path, 'w') as fh:
        fh.write(out)


def parse(text):
    """{Class.test: status}: a test's worst status over its own line and its subTests' lines (FAIL > ERROR > ok)."""
    out = {}
    for t, c, s in LINE.findall(text):
        out[f'{c}.{t}'] = s.split()[0] if s else 'ok'
    for t, c, s in SUB.findall(text):
        k = f'{c}.{t}'
        if RANK.get(s, 0) > RANK.get(out.get(k), 0):
            out[k] = s
    return out


def run(dst, test, timeout, classes=()):
    env = {k: v for k, v in os.environ.items() if k not in BLAS_VARS}
    tmp = dst + '_tmp'
    os.makedirs(tmp, exist_ok=True)
    env.update(RUNNER_TEST_TMP=tmp, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE='1')
    try:
        p = subprocess.run([sys.executable, '-I', '-B', '-W', 'ignore', os.path.join(dst, test), '-v', *classes],
                           cwd=dst, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return {}, 'timeout'
    return parse(p.stderr), p.stderr


def n_defs(test):
    with open(os.path.join(ROOT, test)) as fh:
        return len(re.findall(r'^    def test_\w+\(self', fh.read(), re.M))


def run_mutants(mutants, names, argv=None, prog='r3a_g14_mutants.py'):
    """Run a mutant list (the MUTANTS form) with its test files' short names {path: name}: both mutant files' CLI."""
    ap = argparse.ArgumentParser(prog=prog)
    ap.add_argument('--work', required=True)
    ap.add_argument('--only', default='')
    ap.add_argument('--json')
    ap.add_argument('--timeout', type=float, default=600.0)
    a = ap.parse_args(argv)
    why = root_problem(ROOT)
    if why:
        raise SystemExit(why)
    work = os.path.realpath(a.work)
    if work == os.path.realpath(ROOT) or work.startswith(os.path.realpath(ROOT) + os.sep):
        raise SystemExit('--work must lie outside the repository')
    os.makedirs(work, exist_ok=True)
    base = tempfile.mkdtemp(prefix='p26b_mut_', dir=work)
    only = {x for x in a.only.split(',') if x}
    ids = [m[0] for m in mutants]
    if len(set(ids)) != len(ids):
        raise SystemExit(f'mutant ids listed twice: {sorted({i for i in ids if ids.count(i) > 1})}')
    if only - set(ids):
        raise SystemExit(f'--only names no mutant: {sorted(only - set(ids))}')
    todo = [m for m in mutants if not only or m[0] in only]
    bad = [m[0] for m in todo if not target_ok(m[1])]
    if bad:
        raise SystemExit(f'mutants whose target is not a runner/ file (refused before any run): {bad}')
    before = tree_hash(ROOT)
    rows, baseline = [], {}
    try:
        clean = os.path.join(base, 'clean')
        make_copy(clean)
        for test in sorted({t for m in todo for t, _ in m[4]}):
            res, err = run(clean, test, a.timeout)
            bad = sorted(k for k, v in res.items() if v not in ('ok', 'skipped'))
            if len(res) != n_defs(test) or bad:
                raise SystemExit(f'the unmutated copy: {test}: {len(res)} of {n_defs(test)} tests read, not ok: '
                                 f'{bad}\n{err[-3000:]}')
            baseline[test] = res
        check_tree(ROOT, before, 'after the baseline')
        for mid, file, old, new, kills, what in todo:
            missing = [k for t, k in kills if baseline[t].get(k) != 'ok']
            if missing:
                raise SystemExit(f'{mid}: killing tests {missing} are not in their test files, or skipped there')
            d = os.path.join(base, mid)
            make_copy(d)
            mutate(d, file, old, new)
            st = {}
            for test in sorted({t for t, _ in kills}):
                got, _err = run(d, test, a.timeout, sorted({k.split('.')[0] for t, k in kills if t == test}))
                for t, k in kills:
                    if t == test:
                        st[f'{names[t]}:{k}'] = got.get(k, 'missing')
            v = ('killed (assertion)' if 'FAIL' in st.values() else
                 'killed (error only)' if 'ERROR' in st.values() else 'SURVIVED')
            rows.append({'id': mid, 'file': file, 'what': what, 'tests': st, 'verdict': v})
            print(f'{mid} {v:20s} {what}', flush=True)
            shutil.rmtree(d)
            shutil.rmtree(d + '_tmp', ignore_errors=True)
            check_tree(ROOT, before, f'after {mid}')
    finally:
        shutil.rmtree(base)
    n = sum(r['verdict'] == 'killed (assertion)' for r in rows)
    summary = {'mutants': len(rows), 'killed_by_assertion': n,
               'killed_by_error_only': sum(r['verdict'] == 'killed (error only)' for r in rows),
               'survived': [r['id'] for r in rows if r['verdict'] == 'SURVIVED'],
               'error_only': [r['id'] for r in rows if r['verdict'] == 'killed (error only)'],
               'baseline_tests': {names[t]: len(r) for t, r in baseline.items()},
               'links_into': os.path.realpath(ROOT), 'linked_files_unchanged': len(before)}
    print(json.dumps(summary))
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump({'summary': summary, 'rows': rows}, fh, indent=1)
    return 0 if n == len(rows) else 1


def main(argv=None):
    return run_mutants(MUTANTS, NAME, argv)


if __name__ == '__main__':
    sys.exit(main())
