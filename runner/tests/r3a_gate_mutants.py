"""P26a's mutants for R3a's markers and gate (runner/r3a_markers.py, runner/r3a_gate.py), 16 Nov 2026 (v2: the
part-1 fix round; x1-x6 are the part-1 review's own mutants, g24-g38 and m12-m13 the fix round's; n01-n29 are L1c's,
for the kind 'submitted' and its markers (the R3a keep-time amendment), n21-n29 for its keep-window exception to D1).

Each mutant must be killed by an assertion (FAIL) of a test named for it in m4_r3a_gate_test.py. The source tree is
never edited: every mutant runs on its own fresh copy of the files involved (FILES: runner/__init__.py, the two
modules, the test, facelib, and the contract test's screen.py, its PREREG, amendments and readout, and split_guard), in
a fresh process, with its own RUNNER_TEST_TMP next to the copy (screen.write_table refuses a path inside its
repository), stdin from /dev/null and warnings off (-W ignore). Kills are counted by reason (FAIL = an assertion;
ERROR = an exception, not a kill; ok = survived). Before any mutant, the
unmutated copy must pass every test. Each mutant's old text must occur exactly once in its file. The whole work folder
is removed at the end (it lies under --work, a folder of the caller's).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B runner/tests/r3a_gate_mutants.py \
        --work /data/chargen_data/agent_tmp/p26a/mutants [--only ID,ID] [--json OUT]
Exit 0 when every mutant is killed by an assertion, else 1.
"""
import argparse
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
FILES = ('runner/__init__.py', 'runner/r3a_markers.py', 'runner/r3a_gate.py', 'runner/tests/m4_r3a_gate_test.py',
         'scene_server/facelib.py', 'photoreal/split_guard.py', 'design/primitives/adult_screen/screen.py',
         'design/primitives/adult_screen/PREREG_G14_adult_screen.md',
         'design/primitives/adult_screen/PREREG_G14_amendment_2026-11-16_R3a.md',
         'design/primitives/adult_screen/PREREG_G14_amendment_2026-11-17_R3a_keep.md', 'mh_trial/judge/lj_adult_readout.py')
TEST = 'runner/tests/m4_r3a_gate_test.py'
GT, MK = 'runner/r3a_gate.py', 'runner/r3a_markers.py'
P, PM, MKR, GS = 'GatePerson', 'GatePoolMean', 'Markers', 'GateSubmitted'
X1 = ("passed = {s['image_sha256'] for rs in self.rows.values() for r in rs for s in (r.get('shots') or []) "
      "if isinstance(s, dict) and s.get('verdict') == PASS}")

# (id, file, old, new, killing tests 'Class.test', what the mutant breaks); x1-x6: the part-1 review's own mutants
MUTANTS = [
    ('g01', GT, "    if hashlib.sha256(data).hexdigest() != pin:", "    if False:",
     [f'{P}.test_pin'], 'a table or report whose bytes changed is read'),
    ('g02', GT, "        _need_sha(table_sha256, 'the R3a G14 table pin')\n", "        pass\n",
     [f'{P}.test_pin'], 'a malformed table pin is not refused as such'),
    ('g03', GT, "        if row['verdict'] != PASS:", "        if row['verdict'] == 'FAIL':",
     [f'{P}.test_verdicts', f'{PM}.test_refused'], 'INCOMPLETE and other verdicts pass'),
    ('g04', GT, "        if len(found) != 1:", "        if len(found) < 1:",
     [f'{P}.test_no_row_two_rows'], 'two rows for one person are accepted'),
    ('g05', GT, "'library': lib, 'block': block}", "'library': lib}",
     [f'{P}.test_each_field', f'{P}.test_subject_fields'], "the row's block is not compared"),
    ('g06', GT, "want = {'population': M.POPULATION, 'library': lib, 'block': block}",
     "want = {'library': lib, 'block': block}",
     [f'{P}.test_each_field'], "a person row's population is not compared"),
    ('g07', GT, "want = {'population': M.POPULATION, 'library': lib, 'block': block}",
     "want = {'population': M.POPULATION, 'block': block}",
     [f'{P}.test_each_field'], "a person row's library is not compared"),
    ('g08', GT, "        want['face_sha256'] = _need_sha(", "        _ = _need_sha(",
     [f'{P}.test_each_field', f'{P}.test_subject_fields', f'{PM}.test_refused'], 'face_sha256 is not compared'),
    ('g09', GT, "        want['recipe_sha256'] = _need_sha(", "        _ = _need_sha(",
     [f'{P}.test_each_field', f'{PM}.test_refused'], 'recipe_sha256 is not compared'),
    ('g10', GT, "        missing = sum(s not in passed for s in images)", "        missing = 0",
     [f'{P}.test_images', f'{PM}.test_refused'], 'handed-out images need no screened shot'),
    ('g11', GT, "for s in shots if s.get('verdict') == PASS}", "for s in shots}",
     [f'{P}.test_images'], 'a FAIL shot covers a handed-out image'),
    ('g12', GT, "            if pid != M.POOL_MEAN_ID:", "            if False:",
     [f'{PM}.test_refused'], 'the pooled mean may be any id'),
    ('g13', GT, "want = {'population': M.POOL_MEAN_POPULATION, 'library': lib}", "want = {'library': lib}",
     [f'{PM}.test_refused'], "the pooled mean row's population is not compared"),
    ('g14', GT, "        if kind not in KINDS:", "        if False:",
     [f'{P}.test_subject_fields'], 'an unknown kind is read as the pooled mean'),
    ('g15', GT, "        if 'cell' not in row or row['cell'] is not None:", "        if False:",
     [f'{P}.test_r3a_pass_only', f'{PM}.test_refused'], 'a row with a cell passes (R-1)'),
    ('g16', GT, "        if not (isinstance(amend, list) and any(", "        if False and (isinstance(amend, list) and any(",
     [f'{P}.test_r3a_pass_only', f'{PM}.test_refused'], 'a row from a pass that is not R3a passes'),
    ('g17', GT, "        return copy.deepcopy(row)", "        return row",
     [f'{P}.test_pass'], "the caller gets the gate's own row"),
    ('g18', GT, "            if not (isinstance(block, str) and block):", "            if False:",
     [f'{P}.test_subject_fields'], 'a subject without a block is not refused as such'),
    ('g19', GT, "        if not isinstance(images, (list, tuple)):", "        if False:",
     [f'{P}.test_subject_fields'], 'image_sha256 given as one string is read character by character'),
    ('g20', GT, "                    and isinstance(r.get('verdict'), str)):", "                    ):",
     [f'{P}.test_bad_tables'], 'a row without a verdict is not refused at load'),
    ('g21', GT, "    except (UnicodeDecodeError, ValueError, RecursionError):", "    except (RecursionError,):",
     [f'{P}.test_bad_tables'], 'a table that is not JSON escapes as another exception'),
    ('g22', GT, "        if not isinstance(rows, list):", "        if False:",
     [f'{P}.test_bad_tables'], 'a JSON table that is not a list is read'),
    ('g23', GT, "            if not (isinstance(pid, str) and pid):", "            if False:",
     [f'{P}.test_subject_fields'], 'a subject without a person_id is not refused as such'),
    ('x1', GT, "passed = {s['image_sha256'] for s in shots if s.get('verdict') == PASS}", X1,
     [f'{P}.test_images', 'GateContract.test_people_table'], "another person's PASS shot covers an image"),
    ('x2', GT, "        if 'cell' not in row or row['cell'] is not None:", "        if row.get('cell'):",
     [f'{P}.test_r3a_pass_only'], 'a falsy cell ({}, 0, empty) or no cell key passes'),
    ('x3', GT, "a.get('file') == AMENDMENT\n", "str(a.get('file')).endswith('_R3a.md')\n",
     [f'{P}.test_r3a_pass_only'], 'any amendment file name ending _R3a.md is accepted'),
    ('x4', MK, "    if m is not None and os.path.realpath(getattr(m, '__file__', '') or '') == os.path.realpath(FACELIB):",
     "    if m is not None:",
     [f'{MKR}.test_foreign_facelib_is_not_used'], 'a facelib module from another tree is read'),
    ('x5', GT, "            self.rows.setdefault(r['person_id'], []).append(r)", "            self.rows[r['person_id']] = [r]",
     [f'{P}.test_no_row_two_rows'], 'loading keeps only the last row of a person'),
    ('x6', GT, "    except (UnicodeDecodeError, ValueError, RecursionError):", "    except (UnicodeDecodeError, ValueError):",
     [f'{P}.test_bad_tables'], 'a deeply nested table escapes as RecursionError'),
    ('g24', GT, "and a.get('sha256') == AMENDMENT_SHA256 for a in amend)", "and SHA_RE.fullmatch(str(a.get('sha256'))) for a in amend)",
     [f'{P}.test_r3a_pass_only'], 'N1: the amendment sha256 is not pinned'),
    ('g25', GT, "return [json.loads(line, object_pairs_hook=_no_dup_keys)", "return [json.loads(line)",
     [f'{P}.test_bad_tables'], 'N2: a row with a repeated key keeps its last value'),
    ('g26', GT, "        return json.loads(txt, object_pairs_hook=_no_dup_keys)", "        return json.loads(txt)",
     [f'{P}.test_report'], 'N2: a report with a repeated key keeps its last value'),
    ('g27', GT, "    if not isinstance(path, (str, os.PathLike)):", "    if False:",
     [f'{P}.test_paths'], 'N3: an int path is read as a file descriptor'),
    ('g28', GT, "        if rep.get('go') is not True:", "        if False:",
     [f'{P}.test_report', f'{PM}.test_refused', 'GateContract.test_stopped_dry_and_other_passes'],
     'D1: a table from a pass that stopped gates'),
    ('g29', GT, "        if rep.get('go') is not True:", "        if not rep.get('go'):",
     [f'{P}.test_report'], "D1: a truthy go that is not true ('true', 1) passes"),
    ('g30', GT, "        if rep.get('dry_run') is not False:", "        if rep.get('dry_run'):",
     [f'{P}.test_report'], 'D1: a report that does not say it is not a dry run passes'),
    ('g31', GT, "        if rep.get('dry_run') is not False:", "        if False:",
     [f'{P}.test_report', f'{PM}.test_refused', 'GateContract.test_stopped_dry_and_other_passes'],
     'D1: a dry-run table gates'),
    ('g32', GT, "        if rep.get('table_sha256') != table_sha256:", "        if False:",
     [f'{P}.test_report'], "D1: a report of another pass vouches for this table"),
    ('g33', GT, "        rep = _parse(_read_pinned(report_path, report_sha256, 'R3a G14 report'), False, 'R3a G14 report')",
     "        rep = _parse(open(report_path, 'rb').read(), False, 'R3a G14 report')",
     [f'{P}.test_pin'], 'D1: the report is not pinned'),
    ('g34', GT, "        if not isinstance(rep, dict):", "        if False:",
     [f'{P}.test_report'], 'D1: a report that is not an object escapes as AttributeError'),
    ('g35', GT, "        lib = _library()", "        lib = M.library()",
     [f'{P}.test_library_errors_are_refusals'], 'S1: a library marker error escapes as MarkerError or ImportError'),
    ('g36', GT, "        if not (isinstance(shots, list) and all(", "        if False and (isinstance(shots, list) and all(",
     [f'{P}.test_malformed_shots'], 'S1: malformed shots escape as TypeError'),
    ('g37', GT, "        if 'image_sha256' not in subject:", "        if False:",
     [f'{P}.test_subject_fields'], 'S2: a person subject without an image list skips the image check'),
    ('g38', GT, "            del sys.modules['r3a_markers']\n", "            pass\n",
     [f'{MKR}.test_failed_marker_load_leaves_no_module'], 'N6: a failed markers load stays in sys.modules'),
    ('m01', MK, "RUN = 'r3a'", "RUN = 'r3'",
     [f'{MKR}.test_library_is_facelibs_v21_version', f'{MKR}.test_meta_and_check'], 'the run marker is wrong'),
    ('m02', MK, "    if rec.get('licence_tag') != LICENCE_TAG:", "    if False:",
     [f'{MKR}.test_each_marker_wrong_is_named'], 'the licence tag is not checked'),
    ('m03', MK, "    if clash:", "    if False:",
     [f'{MKR}.test_meta_and_check'], "a caller's meta overrides a marker"),
    ('m04', MK, "        if not (isinstance(lib, str) and lib.startswith('identity_v21')):", "        if False:",
     [f'{MKR}.test_library_refuses_a_bad_version'], 'a library string not starting identity_v21 is used'),
    ('m05', MK, "        lib = _facelib().LIBRARIES['identity_v21']['version']", "        lib = 'identity_v21'",
     [f'{MKR}.test_library_refuses_a_bad_version'], 'the library is a literal, not facelib'),
    ('m06', MK, "_LIBRARY = []\n", "_LIBRARY = []\n_facelib()\n",
     [f'{MKR}.test_import_loads_no_scene_server_and_no_numpy'], 'importing the markers loads facelib and numpy'),
    ('m07', MK, "(('library', lib), ('run', RUN), ('sampler', SAMPLER))", "(('library', lib), ('run', RUN))",
     [f'{MKR}.test_each_marker_wrong_is_named'], 'the sampler marker is not checked'),
    ('m08', MK, "        if POOL_MEAN_ID != f'r3a_pool_mean:{lib}':", "        if False:",
     [f'{MKR}.test_library_refuses_a_bad_version'], 'POOL_MEAN_ID may name another library'),
    ('m09', MK, "POOL_MEAN_POPULATION = 'r3a_pool_mean'", "POOL_MEAN_POPULATION = 'pool_mean'",
     [f'{MKR}.test_import_loads_no_scene_server_and_no_numpy', f'{MKR}.test_literals_match_their_sources'],
     "the G14 pool population is wrong"),
    ('m10', MK, "POPULATION = 'r3a'\n", "POPULATION = 'r3_probe'\n",
     [f'{MKR}.test_import_loads_no_scene_server_and_no_numpy', f'{MKR}.test_literals_match_their_sources'],
     'the G14 person population is wrong'),
    ('m11', MK, "        return ['the record is not an object']", "        return []",
     [f'{MKR}.test_each_marker_wrong_is_named'], 'a record that is not an object passes'),
    ('m12', MK, "BLOCK_KINDS = ('r3a_trn', 'r3a_eval', 'r3a_test', 'r3a_dev')", "BLOCK_KINDS = ('r3a_trn', 'r3a_eval', 'r3a_test')",
     [f'{MKR}.test_literals_match_their_sources'], "N4: the block kinds drift from split_guard's"),
    ('m13', GT, "AMENDMENT = 'PREREG_G14_amendment_2026-11-16_R3a.md'", "AMENDMENT = 'PREREG_G14_amendment_2026-11-17_R3a.md'",
     [f'{MKR}.test_literals_match_their_sources', 'GateContract.test_people_table'], "N4: the amendment drifts from screen.py's"),
    # L1c: kind 'submitted' (G14 keep time; the R3a keep-time amendment)
    ('n01', GT, "KINDS = (PERSON, POOL_MEAN, SUBMITTED)", "KINDS = (PERSON, POOL_MEAN)",
     [f'{GS}.test_kinds_do_not_cross'], "the kind 'submitted' is not served"),
    ('n02', GT, "            if not (isinstance(act, dict) and act.get('outcome') == KEPT):", "            if False:",
     [f'{GS}.test_only_kept_rows', 'GateContract.test_submitted_table'], 'a row the screen did not keep gates'),
    ('n03', GT, "KEPT = 'kept'", "KEPT = 'not_kept_run_stopped'",
     [f'{GS}.test_only_kept_rows'], 'the wrong outcome counts as kept'),
    ('n04', GT, "                       and a.get('sha256') == KEEP_AMENDMENT_SHA256 for a in amend):",
     "                       for a in amend):",
     [f'{GS}.test_both_amendments_at_their_pins'], 'amendment 2 is not pinned'),
    ('n05', GT, "a.get('file') == KEEP_AMENDMENT\n                       and ", "",
     [f'{GS}.test_both_amendments_at_their_pins'], "amendment 2's file name is not checked"),
    ('n06', GT, "            if len(shots) != 1:", "            if False:",
     [f'{GS}.test_each_row_field'], 'a submitted row with two shots gates'),
    ('n07', GT, "'library': lib, 'block': None}", "'library': lib}",
     [f'{GS}.test_each_row_field'], "a submitted row's block is not checked"),
    ('n08', GT, "want = {'population': M.SUBMITTED_POPULATION, 'library': lib, 'block': None}",
     "want = {'library': lib, 'block': None}",
     [f'{GS}.test_each_row_field', f'{GS}.test_kinds_do_not_cross', 'GateContract.test_submitted_table'],
     "a submitted row's population is not checked (R2's 'submitted' would gate R3a)"),
    ('n09', GT, "want = {'population': M.SUBMITTED_POPULATION, 'library': lib, 'block': None}",
     "want = {'population': M.SUBMITTED_POPULATION, 'block': None}",
     [f'{GS}.test_each_row_field'], "a submitted row's library is not checked"),
    ('n10', GT, "                if k in subject and subject[k] != v:", "                if False:",
     [f'{GS}.test_subject_fields'], "the subject's run_id and population are not checked against its id"),
    ('n11', GT, "and len(subject['image_sha256']) == 1)", ")",
     [f'{GS}.test_subject_fields'], 'a submitted subject may name no render, or two'),
    ('n12', MK, ":(0|[1-9][0-9]*)$')", ":([0-9]+)$')",
     [f'{MKR}.test_literals_match_their_sources', f'{GS}.test_ids'], 'keep order n with leading zeros'),
    ('n13', MK, "RUN_ID_RE = re.compile(r'^r3a-[A-Za-z0-9][A-Za-z0-9._-]{0,123}$')",
     "RUN_ID_RE = re.compile(r'^r3a-[A-Za-z0-9][A-Za-z0-9._-]*$')",
     [f'{MKR}.test_literals_match_their_sources'], "an R3a run ID longer than keep_time's"),
    ('n14', MK, "^submitted:(r3a-[A-Za-z0-9][A-Za-z0-9._-]{0,123}):", "^submitted:([A-Za-z0-9][A-Za-z0-9._-]{0,127}):",
     [f'{GS}.test_ids'], 'a submitted character of a run that is not R3a passes the id check'),
    ('n15', MK, "SUBMITTED_POPULATION = 'r3a_submitted'", "SUBMITTED_POPULATION = 'submitted'",
     [f'{MKR}.test_literals_match_their_sources', 'GateContract.test_submitted_table'],
     "the markers name R2's population"),
    ('n16', GT, "KEEP_AMENDMENT_SHA256 = 'd060c159", "KEEP_AMENDMENT_SHA256 = 'e060c159",
     [f'{MKR}.test_literals_match_their_sources', 'GateContract.test_submitted_table'], "amendment 2's pin drifts"),
    ('n17', GT, "KEEP_AMENDMENT = 'PREREG_G14_amendment_2026-11-17_R3a_keep.md'",
     "KEEP_AMENDMENT = 'PREREG_G14_amendment_2026-11-17_R3a.md'",
     [f'{MKR}.test_literals_match_their_sources', f'{GS}.test_both_amendments_at_their_pins'],
     "amendment 2's name drifts"),
    ('n18', GT, "        if kind != SUBMITTED:", "        if False:",
     [f'{P}.test_each_field', f'{P}.test_subject_fields', f'{PM}.test_refused'],
     'a person or the pooled mean skips its face and recipe check'),
    ('n19', GT, "        elif kind == POOL_MEAN:", "        elif kind != PERSON:",
     [f'{GS}.test_ids', f'{GS}.test_subject_fields'], 'a submitted subject is checked as the pooled mean'),
    ('n20', GT, "act.get('outcome') == KEPT)", "act.get('outcome') != 'dropped')",
     [f'{GS}.test_only_kept_rows', 'GateContract.test_submitted_table'], 'a PASS not kept at k* gates'),
    # L1c v2: the keep-window exception to D1 (the coordinator's ruling on D1 and PREREG section 5)
    ('n21', GT, "            return None                                 # any other stop: the pass may hide a FAIL (D1)",
     "            continue", [f'{GS}.test_keep_window_exception'], 'a keep-window stop with any other stop gates'),
    ('n22', GT, "                if int(m.group(2)) >= self.keep_windows[m.group(1)]:",
     "                if int(m.group(2)) > self.keep_windows[m.group(1)]:", [f'{GS}.test_keep_window_exception', 'GateContract.test_submitted_table'],
     'n = k* gates'),
    ('n23', GT, "                if int(m.group(2)) >= self.keep_windows[m.group(1)]:",
     "                if int(m.group(2)) == self.keep_windows[m.group(1)]:", [f'{GS}.test_keep_window_exception'], 'n > k* gates'),
    ('n24', GT, "                if set(self.keep_windows) != {m.group(1)}:", "                if m.group(1) not in self.keep_windows:",
     [f'{GS}.test_keep_window_exception'], "a pass stopped also at another run's keep window gates"),
    ('n25', GT, "        if rep.get('dry_run') is not False:", "        if rep.get('dry_run') is not False and rep.get('go') is True:",
     [f'{GS}.test_keep_window_exception'], 'a dry run with only keep-window stops gates'),
    ('n26', GT, "            self.keep_windows = _keep_windows(rep)\n", "            self.keep_windows = None\n",
     [f'{GS}.test_keep_window_exception', 'GateContract.test_submitted_table'], 'the PASS examples below k* never gate (PREREG section 5)'),
    ('n27', GT, "        if self.keep_windows is not None and kind != SUBMITTED:", "        if False:",
     [f'{GS}.test_keep_window_exception'], 'a person or the pooled mean gates from a pass that did not go'),
    ('n28', GT, "type(s.get('k_star')) is int) or s['run'] in out:", "s.get('k_star') is not None) or s['run'] in out:",
     [f'{GS}.test_keep_window_exception'], 'a keep-window stop without an int k* is taken'),
    ('n29', GT, "            if rep.get('go') is not False or self.keep_windows is None:",
     "            if self.keep_windows is None:", [f'{GS}.test_keep_window_exception'], 'a report whose go is not exactly false takes the exception'),
]

# unittest -v: 'test_x (__main__.Class.test_x) ... ok', or with a docstring's first line on a line of its own
LINE = re.compile(r'^(test_\w+) \(__main__\.(\w+)\.\1\)(?:\n[^\n]*?)? \.\.\. (ok|FAIL|ERROR|skipped.*)$', re.M)


def copy_tree(dst):
    for f in FILES:
        os.makedirs(os.path.dirname(os.path.join(dst, f)), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, f), os.path.join(dst, f))


def mutate(dst, file, old, new):
    path = os.path.join(dst, file)
    with open(path) as fh:
        src = fh.read()
    n = src.count(old)
    if n != 1:
        raise SystemExit(f'{file}: the mutant text occurs {n} times, not once: {old[:60]!r}')
    with open(path, 'w') as fh:
        fh.write(src.replace(old, new))


def run(dst, timeout):
    """{'Class.test': 'ok' | 'FAIL' | 'ERROR'} of one fresh run of the copied test file (verbose)."""
    env = dict(os.environ, RUNNER_TEST_TMP=dst + '_tmp', PYTHONDONTWRITEBYTECODE='1')   # outside the copy:
    # screen.write_table refuses a table inside its repository (the copy)
    try:
        # -W ignore: no warning (a mutant's unclosed file, say) splits a test's verbose line, which would read as
        # a survivor
        p = subprocess.run([sys.executable, '-I', '-B', '-W', 'ignore', os.path.join(dst, TEST), '-v'], cwd=dst,
                           env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'_': 'timeout'}, ''
    res = {f'{c}.{t}': s.split()[0] for t, c, s in LINE.findall(p.stderr)}
    return res, p.stderr


def main(argv=None):
    ap = argparse.ArgumentParser(prog='r3a_gate_mutants.py')
    ap.add_argument('--work', required=True, help='a folder of the caller (outside the repository); a fresh temp '
                                                  'folder is made inside it and removed at the end')
    ap.add_argument('--only', default='')
    ap.add_argument('--json')
    ap.add_argument('--timeout', type=float, default=300.0)
    a = ap.parse_args(argv)
    work = os.path.realpath(a.work)
    if work == os.path.realpath(ROOT) or work.startswith(os.path.realpath(ROOT) + os.sep):
        raise SystemExit('--work must lie outside the repository')
    os.makedirs(work, exist_ok=True)
    base = tempfile.mkdtemp(prefix='r3a_gate_mut_', dir=work)
    only = {x for x in a.only.split(',') if x}
    rows = []
    try:
        clean = os.path.join(base, 'clean')
        copy_tree(clean)
        res, err = run(clean, a.timeout)
        bad = sorted(k for k, v in res.items() if v != 'ok')
        with open(os.path.join(ROOT, TEST)) as fh:
            n_defs = len(re.findall(r'^    def test_\w+\(self', fh.read(), re.M))
        if len(res) != n_defs:
            bad.append(f'{n_defs} tests in the file, {len(res)} read from the run')
        if not res or bad:
            raise SystemExit(f'the unmutated copy does not pass: {bad or "no tests ran"}\n{err[-3000:]}')
        for mid, file, old, new, tests, what in MUTANTS:
            if only and mid not in only:
                continue
            missing = [t for t in tests if t not in res]
            if missing:
                raise SystemExit(f'{mid}: killing tests {missing} are not in the test file')
            d = os.path.join(base, mid)
            copy_tree(d)
            mutate(d, file, old, new)
            got, _err = run(d, a.timeout)
            st = {t: got.get(t, 'missing') for t in tests}
            v = ('killed (assertion)' if 'FAIL' in st.values() else
                 'killed (error only)' if 'ERROR' in st.values() else 'SURVIVED')
            rows.append({'id': mid, 'file': file, 'what': what, 'tests': st, 'verdict': v})
            print(f'{mid} {v:20s} {what}', flush=True)
            shutil.rmtree(d)
            shutil.rmtree(d + '_tmp', ignore_errors=True)
    finally:
        shutil.rmtree(base)
    n = sum(r['verdict'] == 'killed (assertion)' for r in rows)
    summary = {'mutants': len(rows), 'killed_by_assertion': n,
               'killed_by_error_only': sum(r['verdict'] == 'killed (error only)' for r in rows),
               'survived': [r['id'] for r in rows if r['verdict'] == 'SURVIVED'], 'baseline_tests': len(res)}
    print(json.dumps(summary))
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump({'summary': summary, 'rows': rows}, fh, indent=1)
    return 0 if n == len(rows) else 1


if __name__ == '__main__':
    sys.exit(main())
