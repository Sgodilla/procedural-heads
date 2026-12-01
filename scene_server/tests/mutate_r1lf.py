"""Mutation check for R1-LF: the label-free placed-edit guard (placed_guard.py) and its tests
(m1_label_free_guard_test.py; m1_placed_fit_test's guard-pin tests). The harness is mutate_s33.py's: one planted bug
at a time, a fresh copy of a working-tree snapshot (scene_server, mh_trial, design/primitives: tracked and untracked
files, ignored ones and __pycache__ aside) and a fresh process per run, literal replacements that must apply once,
controls before and after, no module from the working tree, and the tree hash unchanged over the batch. Killed BY
REASON only: an AssertionError in the mutant's expected test whose message holds the expected text (EXPECT; the
review of 16 Nov, SHOULD 1); any other failure is 'not killed (other reason)'. Each row keeps cleaned failure lines.
Label reads in the batch: pg_sampler2_with_meta parses presets_meta, pg_meshguard_from_pr json-loads the 29 PR
states and pins_hash_meta hashes presets_meta; they run the old code's reads in-process and print nothing from them.
pins_open_u9 opens a u9_labels path that does not exist.

    cd procedural-heads && bash <heavy-lock slot script> 1190 ~/venvs/chargen-model/bin/python -I -B \
        scene_server/tests/mutate_r1lf.py --scratch /data/chargen_data/agent_tmp/r1lf/mut [--json OUT] [--only ID ..]
The scratch holds copies of the repo's tracked and untracked code only (as a worktree); the tests' MetaHuman-
derived copies go to CHARGEN_TEST_TMP on D:, which passes through. A scratch on /tmp runs a mutant in about 45 s; one
on the USB D: took about 2.2 min.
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
TOPS = ('scene_server', 'mh_trial', os.path.join('design', 'primitives'))
PY = sys.executable
SELF_REL = os.path.join('scene_server', 'tests', 'mutate_r1lf.py')
SUITES = {'lf': ('scene_server/tests', ('m1_label_free_guard_test',), 11),
          'pin': ('scene_server/tests', ('m1_placed_fit_test.Guards.test_the_self_test_names_a_changed_guard_input',
                                         'm1_placed_fit_test.Guards.test_a_guard_input_changed_after_the_self_test_'
                                         'refuses_the_edit',
                                         'm1_placed_fit_test.Guards.test_the_guard_pins_are_the_start_tables'), 3)}
MUST = ('placed_guard', 'backend', 'facelib')
DROP_ENV = ('CHARGEN_WP4_EVAL', 'CHARGEN_R1LF_GOLDEN', 'PYTHONPATH')
PG = 'scene_server/placed_guard.py'
PINS_AT = "    pp = os.path.join(v1root, PRESETS[0])\n"


def mut(mid, suite, file, what, old, new):
    return {'id': mid, 'suite': suite, 'file': file, 'what': what, 'old': old, 'new': new}


M = [
    # -- label reads (the audit)
    mut('pg_sampler2_with_meta', 'lf', PG, "the v1 check opens presets_meta again",
        "            self._S2 = V1Check(self.presets, self.table, IS, V2)",
        "            open(os.path.join(ROOT, 'mh_trial', 'ue', 'presets_meta.json'), 'rb').close()\n"
        "            self._S2 = V1Check(self.presets, self.table, IS, V2)"),
    mut('pg_meshguard_from_pr', 'lf', PG, "the preset geometries come from the PR states again",
        "                _OPENED[k] = preset_mesh_guard(MG, self.v1root, ed, pinned)",
        "                _OPENED[k] = MG.MeshGuard(self.v1root, ed)"),
    mut('pins_hash_meta', 'lf', PG, "check_pins hashes presets_meta again",
        PINS_AT, "    FL.file_sha256(os.path.join(ROOT, 'mh_trial', 'ue', 'presets_meta.json'))\n" + PINS_AT),
    mut('pins_list_pr', 'lf', PG, "check_pins lists identities/PR",
        PINS_AT, "    os.listdir(os.path.join(v1root, 'identities', 'PR'))\n" + PINS_AT),
    mut('pins_glob_pr', 'lf', PG, "check_pins globs the PR states (no file opened)",
        PINS_AT, "    __import__('glob').glob(os.path.join(v1root, 'identities', 'PR', '*', 'state.json'))\n" + PINS_AT),
    mut('pins_open_u9', 'lf', PG, "check_pins tries a u9_labels path (one that does not exist)",
        PINS_AT, "    try:\n        open(os.path.join(ROOT, 'u9_labels_absent_r1lf'))\n    except OSError:\n"
                 "        pass\n" + PINS_AT),
    # -- pins and checks
    mut('pins_presets_unchecked', 'lf', PG, "the self test does not check preset_coeffs.json's sha256",
        "    if not os.path.isfile(pp) or FL.file_sha256(pp) != PRESETS[1]:", "    if not os.path.isfile(pp):"),
    mut('pins_presets_unchecked_fit', 'pin', PG, "the same, against m1_placed_fit_test's guard-pin tests",
        "    if not os.path.isfile(pp) or FL.file_sha256(pp) != PRESETS[1]:", "    if not os.path.isfile(pp):"),
    mut('pinned_presets_unchecked', 'lf', PG, "pinned_presets parses bytes it did not check",
        "    if hashlib.sha256(raw).hexdigest() != PRESETS[1]:", "    if False:"),
    mut('presets_mismatch_ok', 'lf', PG, "a caller's presets other than the pinned file are used",
        "            if self.presets != pinned:", "            if False:"),
    mut('v1check_no_patch_count', 'lf', PG, "V1Check skips Sampler2's patch-count check",
        "        if int(table['n_patches']) != len(self.blocks):", "        if False:"),
    mut('v1check_no_missing', 'lf', PG, "V1Check skips Sampler2's missing-preset check",
        "        if miss:", "        if False:"),
    mut('v1check_passes_all', 'lf', PG, "V1Check.check passes every face",
        "        return self._check(self, v)", "        return None"),
    mut('v1check_scale_off', 'lf', PG, "V1Check's scale is not preset_scale",
        "            self.scale = IS.preset_scale(presets)", "            self.scale = IS.preset_scale(presets) * 0.999"),
    # -- the preset geometry
    mut('pmg_reverse_mean_order', 'lf', PG, "the presets in reverse order (Nm's mean order)",
        "    for nm in G_.preset_keys:", "    for nm in G_.preset_keys[::-1]:"),
    mut('pmg_one_rigid', 'lf', PG, "every preset with the first preset's rigid parts",
        "        face = {'coeffs': presets[nm],", "        face = {'coeffs': presets[G_.preset_keys[0]],"),
    mut('pmg_half_weight', 'lf', PG, "each preset at weight 0.5",
        "{g: {nm: 1.0} for g in MG.GROUP_KEYS}}", "{g: {nm: 0.5} for g in MG.GROUP_KEYS}}"),
    mut('pmg_no_patch19', 'lf', PG, "patch 19 (the anchor) left out of the preset mix",
        "{g: {nm: 1.0} for g in MG.GROUP_KEYS}}", "{g: {nm: 1.0} for g in MG.GROUP_KEYS[:-1]}}"),
    # (pmg_eye_patch, patch 18 left out of the eye argmax instead of 19, was EQUIVALENT on this library: eye_e is
    # identical, 9,888 eye edges either way, so no test can see it; hold D3, 16 Nov. Replaced by pmg_eye_one_patch.)
    mut('pmg_eye_one_patch', 'lf', PG, "the eye-region edges from eye patch 7 only (not 7 and 8)",
        "    eye_v = np_.isin(dom, [7, 8])", "    eye_v = np_.isin(dom, [7])"),
    mut('pmg_count_unchecked', 'lf', PG, "fewer than 29 presets accepted",
        "    if len(G) != 29:", "    if False:"),
    mut('pmg_amin_max', 'lf', PG, "Amin is the presets' largest area",
        "    G_.Amin = np_.min([g[1] for g in G], 0)", "    G_.Amin = np_.max([g[1] for g in G], 0)"),
    mut('pmg_blink_base', 'lf', PG, "the blink motion against the second pose, not the neutral",
        "        Ds.append(H[names.index('blink')] - H[0])", "        Ds.append(H[names.index('blink')] - H[1])"),
    # -- the control mutant: main's guard (labels read) must fail the audit
    mut('unplaced_scale_off', 'lf', PG, "unplaced() measures with another scale than the server's",
        "            near = self._IS.nearest_preset(v, self.presets, self._S2.scale)",
        "            near = self._IS.nearest_preset(v, self.presets, self._S2.scale * 2)"),
]

# the kill of each mutant: [(test id suffix, text or tuple of texts ALL in that test's AssertionError detail)], any
# one of them. The audit kills need the label-file assertion itself ('label files touched') with the file named, so a
# crashed audit child whose stderr names a label path is not a kill (the re-check of 16 Nov, NIT 1).
AUDIT = 'Audit.test_no_label_file_is_opened'
TOUCHED = 'label files touched'
GEOM = ('Units.test_the_geometry_is_the_verified_one_from_preset_coeffs', 'the guard geometry is not the verified build')
EXPECT = {
    'pg_sampler2_with_meta': [(AUDIT, (TOUCHED, 'presets_meta'))],
    'pg_meshguard_from_pr': [(AUDIT, (TOUCHED, 'identities/PR'))],
    'pins_hash_meta': [(AUDIT, (TOUCHED, 'presets_meta'))],
    'pins_list_pr': [(AUDIT, (TOUCHED, 'identities/PR'))],
    'pins_glob_pr': [(AUDIT, (TOUCHED, 'identities/PR'))],
    'pins_open_u9': [(AUDIT, (TOUCHED, 'u9_labels'))],
    'pins_presets_unchecked': [('Units.test_the_self_test_names_a_changed_preset_coeffs_pin',
                                'did not name the preset_coeffs.json pin')],
    'pins_presets_unchecked_fit': [('Guards.test_the_self_test_names_a_changed_guard_input',
                                    'did not name the preset_coeffs.json pin')],
    'pinned_presets_unchecked': [('Units.test_pinned_presets_checks_the_bytes_it_parses',
                                  'pinned_presets parsed unchecked bytes')],
    'presets_mismatch_ok': [('Units.test_other_presets_are_refused', 'other presets were accepted')],
    'v1check_no_patch_count': [('Units.test_sampler2s_table_checks', 'the patch-count check')],
    'v1check_no_missing': [('Units.test_sampler2s_table_checks', 'the missing-preset check')],
    'v1check_passes_all': [('Units.test_the_v1_check_on_presets_layouts_and_nans',
                            'the v1 check on the presets themselves')],
    'v1check_scale_off': [('Golden.test_labelled_faces_records_are_the_old_guards',
                           "cases whose record differs from the old guard's")],
    'pmg_reverse_mean_order': [GEOM],
    'pmg_one_rigid': [GEOM],
    'pmg_half_weight': [GEOM],
    'pmg_no_patch19': [GEOM],
    'pmg_eye_one_patch': [GEOM],
    'pmg_count_unchecked': [('Units.test_the_geometry_needs_all_29_presets', '28 presets accepted')],
    'pmg_amin_max': [GEOM],
    'pmg_blink_base': [GEOM],
    'unplaced_scale_off': [('Units.test_unplaced_is_the_servers_unplaced_guard',
                            "unplaced() is not the server's unplaced_guard")],
}
assert sorted(EXPECT) == sorted(m['id'] for m in M), 'every mutant names its kill'
for _m in M:
    _m['expect'] = EXPECT[_m['id']]


def child(copy, suite, out):
    import unittest
    tests_rel, mods, _ = SUITES[suite]
    tdir = os.path.join(copy, tests_rel)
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
                         'detail': self._exc_info_to_string(err, test)[-2500:]})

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
    for name in MUST:
        f = getattr(sys.modules.get(name), '__file__', None)
        if not f or not os.path.realpath(f).startswith(copy_real + os.sep):
            outside.append(f'{name}: {f} (not from the copy)')
    with open(out, 'w') as fh:
        json.dump({'rows': rows, 'load_error': load_error, 'outside': outside}, fh, indent=1)


ROOT_OF_TREE = None


# ------------------------------------------------------------------------------------------------- the runner
def snapshot_files(root):
    """(relative path, absolute path) of every snapshotted file: git's tracked and untracked (not ignored) files under
    TOPS, sorted; __pycache__ and .pyc aside."""
    cp = subprocess.run(['git', '-C', root, 'ls-files', '-co', '--exclude-standard', '-z', '--', *TOPS],
                        check=True, capture_output=True)
    out = []
    for rel in sorted(set(x.decode() for x in cp.stdout.split(b'\0') if x)):
        p = os.path.join(root, rel)
        if '__pycache__' in rel.split('/') or rel.endswith('.pyc') or not os.path.isfile(p) or os.path.islink(p):
            continue
        out.append((rel, p))
    return out


def tree_hash(root, files=None):
    h = hashlib.sha256()
    n = 0
    for rel, p in files if files is not None else snapshot_files(root):
        with open(p, 'rb') as f:
            h.update(rel.encode() + b'\0' + hashlib.sha256(f.read()).digest())
        n += 1
    return h.hexdigest(), n


def walk_files(base):
    out = []
    for dp, dn, fn in os.walk(base):
        dn[:] = sorted(d for d in dn if d != '__pycache__')
        for f in sorted(fn):
            if not f.endswith('.pyc') and f != '_child_result.json':
                p = os.path.join(dp, f)
                out.append((os.path.relpath(p, base), p))
    return sorted(out)


def reason_line(detail):
    """A failure's AssertionError line and, when the message runs on (a list or dict diff), its last line, where
    unittest puts the test's own message: one line, at most 320 characters."""
    lines = [x for x in detail.splitlines() if x.startswith('AssertionError')]
    tail = [x for x in detail.strip().splitlines() if x.strip()]
    first = lines[-1] if lines else (tail[-1] if tail else '')
    last = tail[-1] if tail else ''
    out = first[:160] + ('' if last == first else ' ... ' + last.strip()[-150:])
    return out[:320]


def run_one(scratch, base, rid, suite, mutant=None, timeout=420):
    dest = os.path.join(scratch, rid)
    if os.path.lexists(dest):
        shutil.rmtree(dest)
    shutil.copytree(base, dest, symlinks=True)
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
        argv = [PY, '-I', '-B', os.path.join(dest, SELF_REL), '--child', dest, suite, out, '--tree', ROOT]
        t0 = time.monotonic()
        try:
            cp = subprocess.run(argv, env=env, cwd=dest, capture_output=True, text=True, timeout=timeout,
                                stdin=subprocess.DEVNULL)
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
                   skipped=[r['test'] for r in rows if r['status'] == 'skip'],
                   exc={r['test']: r['exc'] for r in rows if r['status'] in ('FAIL', 'ERROR')})
        if res['outside']:
            row['result'] = 'void (a module outside the copy)'
        elif mutant is None:
            ok = (not row['failed'] and not row['errors'] and not row['skipped'] and not res['load_error']
                  and row['tests'] == SUITES[suite][2])
            row['result'] = 'pass' if ok else 'control FAILED'
            if not ok:
                row['detail'] = [r.get('detail') for r in rows if r['status'] != 'ok'][:3]
        else:
            fails = [r for r in rows if r['status'] == 'FAIL' and r['exc'] == 'AssertionError']
            killers = [r['test'] for r in fails
                       if any(r['test'].endswith(t) and all(x in r['detail'] for x in
                                                            (txt if isinstance(txt, tuple) else (txt,)))
                              for t, txt in mutant['expect'])]
            row['killed_by'] = killers
            row['expect'] = mutant['expect']
            row['reason'] = {'.'.join(r['test'].split('.')[-2:]): reason_line(r['detail']) for r in fails}
            row['result'] = ('killed' if killers else 'not killed (other reason)' if fails
                             else 'not killed (errors only)' if row['errors'] else 'not killed')
        return row

    finally:
        shutil.rmtree(dest, ignore_errors=True)


def main(argv=None):
    global ROOT_OF_TREE
    ap = argparse.ArgumentParser(prog='mutate_r1lf.py')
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
    files = snapshot_files(ROOT)
    h0, nfiles = tree_hash(ROOT, files)
    base = os.path.join(scratch, '_base')
    if os.path.lexists(base):
        shutil.rmtree(base)
    for rel, p in files:
        d = os.path.join(base, rel)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(p, d)
    hb, _ = tree_hash(base, walk_files(base))
    rows = []
    for s in SUITES:
        rows.append(run_one(scratch, base, f'control_before_{s}', s))
        print(json.dumps(rows[-1]), flush=True)
    void = [r for r in rows if r['result'] != 'pass']
    if not void:
        for m in M:
            if a.only is not None and m['id'] not in a.only:
                continue
            r = run_one(scratch, base, m['id'], m['suite'], m)
            r['what'] = m['what']
            r['file'] = m['file']
            rows.append(r)
            print(json.dumps(r), flush=True)
        for s in SUITES:
            rows.append(run_one(scratch, base, f'control_after_{s}', s))
            print(json.dumps(rows[-1]), flush=True)
    h1, _ = tree_hash(ROOT, snapshot_files(ROOT))
    hb1, _ = tree_hash(base, walk_files(base))
    shutil.rmtree(base, ignore_errors=True)
    controls = [r for r in rows if r['id'].startswith('control_')]
    mutants = [r for r in rows if not r['id'].startswith('control_')]
    batch_ok = (h0 == h1 and hb == hb1 == h0 and all(r['result'] == 'pass' for r in controls)
                and len(controls) == 2 * len(SUITES))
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
