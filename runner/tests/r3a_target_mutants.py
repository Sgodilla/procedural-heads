"""P26a's mutants for R3a's target builder (runner/r3a_target.py, r3a_start.py, r3a_reach.py, r3a_faces.py; part 3:
r3a_target_table.py, r3a_small.py, r3a_render.py; part 3b: people() and pngstrip at render time), 16-17 Nov 2026.

Each mutant must be killed by an assertion (FAIL) of a test named for it (only the named tests' classes run). The source tree is never edited: every
mutant runs on its own copy of runner/ (the mutated file changed there), whose other top-level folders are symlinks
to this tree's (read only by the tests; P26b's guards, r3a_g14_mutants.py: every file reached through them is hashed
before the run and again after the baseline and after each mutant, and a change, new file or missing file stops the
batch; the harness refuses a main checkout or a tree sharing an inode with main's files, and a mutant whose target is
not a runner/ file), in a fresh process per test file, stdin from
/dev/null, warnings off, no BLAS thread variable (the code sets its own), RUNNER_TEST_TMP next to the copy. Kills are counted by reason (FAIL = an assertion; ERROR =
an exception, not a kill; ok = survived). Before any mutant, the unmutated copy must pass every test file involved,
and every test of a file must appear in the run. Each mutant's old text must occur exactly once, and the mutated file
must compile (a mutant that does not parse is refused, never counted). The work folder is
removed at the end (it lies under --work, a folder of the caller's).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B runner/tests/r3a_target_mutants.py \
        --work /data/chargen_data/agent_tmp/p26a/mutants [--only ID,ID] [--json OUT]
Exit 0 when every mutant is killed by an assertion, else 1.
"""
import argparse
import importlib.util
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
TG, ST, RE, FA = 'runner/r3a_target.py', 'runner/r3a_start.py', 'runner/r3a_reach.py', 'runner/r3a_faces.py'
TT, SM, RD = 'runner/r3a_target_table.py', 'runner/r3a_small.py', 'runner/r3a_render.py'
PB, DR, AD, H3, SR, RC, AU = ('runner/tests/m4_person_blocks_test.py', 'runner/tests/m4_r3a_target_draw_test.py',
                              'runner/tests/m4_r3a_rows_gate_test.py', 'runner/tests/m4_h3_reserve_test.py',
                              'runner/tests/m4_r3a_start_test.py', 'runner/tests/m4_r3a_reach_test.py',
                              'runner/tests/m4_r3a_authority_test.py')
SS, SMT, RT = ('runner/tests/m4_r3a_small_start_test.py', 'runner/tests/m4_r3a_small_test.py',
               'runner/tests/m4_r3a_render_test.py')
NAME = {PB: 'm4_person_blocks_test', DR: 'm4_r3a_target_draw_test', AD: 'm4_r3a_rows_gate_test',
        H3: 'm4_h3_reserve_test', SR: 'm4_r3a_start_test', RC: 'm4_r3a_reach_test', AU: 'm4_r3a_authority_test',
        SS: 'm4_r3a_small_start_test', SMT: 'm4_r3a_small_test', RT: 'm4_r3a_render_test'}
BLAS_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
NOP = '(lambda *a, **k: None)'

# (id, file, old, new, [(test file, 'Class.test')], what the mutant breaks)
MUTANTS = [
    ('t01', TG, "            SG.check_seed(pid, seed)\n", "            pass\n",
     [(PB, 'R3aPersonBlocks.test_6_1_check_seed_then_check_use')], 'check_seed is skipped'),
    ('t02', TG, "            b = SG.check_use(pid, self.kind, test=M.TEST, ledger_path=self.path, run=self._run, "
                "block=self.block)", "            b = self.entry",
     [(PB, 'R3aPersonBlocks.test_6_1_check_seed_then_check_use'),
      (PB, 'R3aPersonBlocks.test_outside_the_block_and_spares')], 'check_use is skipped'),
    ('t03', TG, "b = SG.check_use(pid, self.kind, test=M.TEST,", "b = SG.check_use(pid, 'dev', test=M.TEST,",
     [(PB, 'R3aPersonBlocks.test_6_1_check_seed_then_check_use')], 'a purpose other than the block kind'),
    ('t04', TG, "        listed = self.SG.admitted(self.block, ledger_path=self.path)",
     "        listed = [f'dev{k}' for k in range(self.entry['lo'], self.entry['lo'] + self.entry['use_n'])]",
     [(PB, 'R3aPersonBlocks.test_refused_person_names_its_replacement'),
      (DR, 'R3aExtras.test_6_2_people_from_admitted')], 'people not from admitted()'),
    ('t05', TG, "        return str(e).replace(self._run, '<run ID>')", "        return str(e)",
     [(PB, 'R3aPersonBlocks.test_claim_and_run')], "split_guard's message keeps a run ID"),
    ('t06', TG, "        return 'nobody holds its place' if r is None else f'{r} holds its place now'",
     "        return ''", [(PB, 'R3aPersonBlocks.test_refused_person_names_its_replacement')],
     'a refusal does not name who holds the place'),
    ('t07', TG, "    seed, k = ledger.check(rec['person_id'])", "    seed, k = rec['seed'], rec['k']",
     [(PB, 'R3aReleaseLedger.test_release_needs_ledger_and_gate')], 'D2: release skips the ledger'),
    ('t08', TG, "    row = gate.check(GATE.PERSON,", f"    row = {NOP}(GATE.PERSON,",
     [(PB, 'R3aReleaseLedger.test_release_refusals')],
     'release skips the gate'),
    ('t09', TG, "    ledger.check(pid)\n", "    pass\n",
     [(PB, 'R3aReleaseLedger.test_start_face_ref')], 'D2: the start skips the ledger'),
    ('t10', TG, "    gate.check(GATE.POOL_MEAN,", f"    {NOP}(GATE.POOL_MEAN,",
     [(PB, 'R3aReleaseLedger.test_start_face_ref')],
     'the start skips the gate'),
    ('t11', TG, "'not_for_use': NOT_FOR_USE, ", "",
     [(DR, 'R3aExtras.test_r2_markers')], 'the draw manifest is not stamped not_for_use'),
    ('t12', TG, "    if _not_for_use(rec):\n        raise TargetError(f'{pid}: a not_for_use record", "    if False:\n        "
                "raise TargetError(f'{pid}: a not_for_use record",
     [(PB, 'R3aReleaseLedger.test_release_refusals')], 'a not_for_use record is released'),
    ('t13', TG, "        if held or not ok:", "        if False:",
     [(H3, 'R3aShots.test_reserved_or_undrawable_hdri_refused')], 'a reserved or undrawable HDRI is kept'),
    ('t14', TG, "        z, m = CAM.check_zone(cs['yaw_deg'], cs['pitch_deg'], 'generator', f'{pid} {key}')",
     "        z, m = 'clear', None", [(H3, 'R3aShots.test_band_and_margin_refused'),
                                     (H3, 'R3aShots.test_unchecked_registration_refuses_every_view')],
     'a shot is not checked against the H3 band'),
    ('t15', TG, "cs['pitch_deg'], 'generator', f'{pid} {key}')", "cs['pitch_deg'], 'agent', f'{pid} {key}')",
     [(H3, 'R3aShots.test_band_and_margin_refused')], 'a target shot may sit in the H3 margin'),
    ('t16', TG, "    if not out or out[0]['shot'] != 's1' or abs(out[0]['slots']['camera.set_view']['yaw_deg']) > "
                "top:", "    if not out:",
     [(H3, 'R3aShots.test_front_ref_and_neutral')], 'no front ref1 check'),
    ('t17', TG, "        if sh['expression']['name'] != 'neutral':\n            if key == 's5':", "        if False:\n"
                "            if key == 's5':",
     [(H3, 'R3aShots.test_front_ref_and_neutral')], 'a non-neutral shot is kept'),
    ('t18', TG, "        if bad:\n            raise TargetError(f'{pid} {key}: {bad}')", "        if False:\n            pass",
     [(H3, 'R3aShots.test_front_ref_and_neutral')], "check_slots' problem is ignored"),
    ('t19', TG, "                    if f.read() != data:", "                    if False:",
     [(DR, 'R3aExtras.test_write_never_overwrites')], 'a record file is overwritten'),
    ('t20', TG, "recipe = {'face': face_ref, 'skin': skin, 'eyes': eyes, 'env': env, 'shots': shots, 'code': self.code}",
     "recipe = {'face': face_ref, 'skin': skin, 'eyes': eyes, 'shots': shots, 'code': self.code}",
     [(DR, 'R3aExtras.test_recipe_and_face_sha')], 'the recipe sha256 leaves out the environment'),
    ('t21', TG, "    q = (hi - lo) / 4.0", "    q = 0.0",
     [(DR, 'R3aExtras.test_stream')], 'the full api range, not its middle half'),
    ('t22', TG, "    SK = dep('skin')\n    if tuple(SK.tones_active()) != TONES:", "    SK = dep('skin')\n    if False:",
     [(DR, 'R3aExtras.test_tones_checked')], 'the active tones are not checked (deep tones)'),
    ('t23', TG, "test=M.TEST, run_id=RUNID_NOTE)", "test=M.TEST, run_id=self.ledger._run)",
     [(DR, 'R3aExtras.test_run_id_never_written')], 'the run ID is recorded'),
    ('t24', TG, "    return {'person_id': M.POOL_MEAN_ID, 'population': M.POOL_MEAN_POPULATION, 'block': None,",
     "    return {'person_id': M.POOL_MEAN_ID, 'population': M.POPULATION, 'block': None,",
     [(DR, 'PoolMeanRecord.test_pool_record')], "the pooled mean's row has the people's population"),
    ('t25', TG, "            if pid in lib_ids:", "            if False:",
     [(DR, 'FaceCheck.test_face_check')], 'a v21 library face id is not checked'),
    ('t26', TG, "            if s in lib_shas:", "            if False:",
     [(DR, 'FaceCheck.test_face_check')], 'a v21 library state sha256 is not checked'),
    ('t27', TG, "            if s in seen:", "            if False:",
     [(DR, 'FaceCheck.test_face_check')], 'a repeated face state is not checked'),
    ('t28', TG, "        if b['kind'] not in M.BLOCK_KINDS:", "        if False:",
     [(PB, 'R3aPersonBlocks.test_not_an_r3a_block')], 'a block that is not an r3a block is used'),
    ('t29', TG, "    if not isinstance(ledger, Ledger) or ledger.block != rec.get('block'):",
     "    if not isinstance(ledger, Ledger):",
     [(PB, 'R3aReleaseLedger.test_release_refusals')], "release takes another block's ledger"),
    ('t30', TG, "    if (seed, k) != (rec['seed'], rec['k']):", "    if False:",
     [(PB, 'R3aReleaseLedger.test_release_refusals')], "a record's seed or k is not compared with split_guard's"),
    ('t31', TG, "'block': rec['block'], 'cell': None,", "'block': rec['block'], 'cell': {},",
     [(AD, 'R3aRows.test_7_2_people_rows')], 'a people row carries a cell'),
    ('t32', TG, "    rows, recs = [], []\n        for pid in self.people(first):",
     "    rows, recs = [], []\n        for pid in sorted(self.people(first), reverse=True):",
     [(DR, 'R3aExtras.test_manifest')], 'people out of id order'),
    ('s01', ST, "    pass_tmpl = all(v >= LIVE_MM for v in a_tmpl.values())", "    pass_tmpl = True",
     [(SR, 'TStartRun.test_a_liveness'), (SR, 'TStartRun.test_b_and_decision')], 'A is not applied to the template'),
    ('s02', ST, "    if b_tmpl['share_pct'] > b_pool['share_pct'] + TIE_POINTS:",
     "    if b_tmpl['share_pct'] > b_pool['share_pct']:", [(SR, 'Units.test_decide')], 'no 5-point tie rule'),
    ('s03', ST, "    within = sum(ranges[n][0] <= t[n] - f_start[n] <= ranges[n][1]",
     "    within = sum(abs(t[n] - f_start[n]) < ranges[n][1]", [(SR, 'Units.test_reach')], 'the range ends excluded'),
    ('s04', ST, "STEP_MM = 3.0", "STEP_MM = 1.0", [(SR, 'Units.test_constants'), (SR, 'TStartRun.test_a_liveness')],
     'the liveness step is not 3 mm'),
    ('s05', ST, "        if kind == 'load' and lf.t_place is not None:", "        if False:",
     [(SR, 'TStartRun.test_measure_is_the_scene_rest')], 'rest without T_place'),
    # the reachability count
    ('r01', RE, "            if e['edge_mm'] is not None and abs(c) > abs(e['edge_mm']):",
     "            if e['edge_mm'] is not None and abs(c) > abs(e['edge_mm']) + 0.5:",
     [(RC, 'Units.test_flags')], 'an edit past the edge is not flagged'),
    ('r02', RE, "            c = min(max(g, lo), hi)", "            c = g",
     [(RC, 'Units.test_flags')], 'the gap is not clamped to the api range'),
    ('r03', RE, "            if first_bad is None:\n                last_ok = d", "            if True:\n                last_ok = d",
     [(RC, 'Units.test_side_edge')], 'a step that passes again past a refusal moves the edge'),
    ('r04', RE, "            lo = mid\n        else:\n            hi = mid", "            hi = mid\n        else:\n            lo = mid",
     [(RC, 'Units.test_side_edge')], 'the bisection runs the wrong way'),
    ('r05', RE, "    out.append(round(bound, 6))\n", "",
     [(RC, 'Units.test_grid'), (RC, 'Units.test_side_edge')], 'the api range end is not probed'),
    ('r06', RE, "    if c.get('key') != key:", "    if False:",
     [(RC, 'Units.test_read_cache'), (RC, 'RealCount.test_cache_once_per_start')],
     'an edge cache with another key is used'),
    ('r07', RE, "            e = edge[f]['+' if c > 0 else '-']", "            e = edge[f]['+']",
     [(RC, 'Units.test_flags')], 'a minus gap is checked against the plus edge'),
    ('r08', TG, "    if res.get('flagged_opens') != 0:", "    if False:",
     [(RC, 'Units.test_reach_summary'), (RC, 'RealCount.test_audit_hook_counts_label_opens')],
     'a count that opened a label file is accepted'),
    ('r09', TG, "    if res.get('n_targets') != len(pids):", "    if False:",
     [(RC, 'Units.test_reach_summary')], 'a count of other people is accepted'),
    ('r10', TG, "x.get('person_id') not in pids", "x.get('person_id') is None",
     [(RC, 'Units.test_reach_summary')], 'a flag on someone outside the block is accepted'),
    ('r11', TG, "            if mfst['reach']['n_flagged']:\n", "            if False:\n",
     [(RC, 'StopPath.test_stopped_and_nothing_dropped')], 'a flagged block is not marked stopped'),
    ('r12', TG, "            if mfst.get('stopped'):\n                raise BlockStopped", "            if False:\n                raise BlockStopped",
     [(RC, 'StopPath.test_stopped_and_nothing_dropped'), (RC, 'StopPath.test_cli_exits_5')],
     'a flagged block carries on'),
    # the sticky stop and the block folder (review MUST 1, SHOULD 5, NITs)
    ('r13', TG, "    check_block_dir(block_dir, pid, rec)\n", "    pass\n",
     [(RC, 'StopPath.test_release_refuses_a_stopped_block'), (PB, 'R3aReleaseLedger.test_release_reads_the_block_folder')],
     'release does not read the block folder'),
    ('m01', TG, "    if os.path.lexists(os.path.join(d, STOP_FILE)):", "    if False:",
     [(RC, 'StopPath.test_a_marker_alone_stops'), (PB, 'R3aReleaseLedger.test_release_reads_the_block_folder')],
     'the stop marker is not checked'),
    ('m02', TG, "    if mfst.get('stopped') or not isinstance(reach, dict) or reach.get('n_flagged') != 0:", "    if False:",
     [(PB, 'R3aReleaseLedger.test_release_reads_the_block_folder')], 'a stopped or uncounted draw is served'),
    ('m03', TG, "    check_block_dir(block_dir, pid)\n", "    pass\n",
     [(RC, 'StopPath.test_start_face_ref_refuses_a_stopped_block'), (PB, 'R3aReleaseLedger.test_start_face_ref')],
     'the start does not read the block folder'),
    ('m04', TG, "            if os.path.lexists(os.path.join(self.out, STOP_FILE)):", "            if False:",
     [(RC, 'StopPath.test_a_later_draw_cannot_clear_the_stop')], 'a later draw runs in a stopped folder'),
    ('m05', TG, "            if os.path.lexists(os.path.join(self.out, 'manifest.json')):", "            if False:",
     [(RC, 'StopPath.test_a_finished_draw_refuses_another')], 'a second draw runs in a finished folder'),
    ('m06', TG, "                    write_excl(os.path.join(self.out, STOP_FILE),", "                    (lambda *a: None)("
                "os.path.join(self.out, STOP_FILE),",
     [(RC, 'StopPath.test_stop_marker'), (RC, 'StopPath.test_a_marker_alone_stops')], 'no stop marker is written'),
    ('m07', TG, "        if own != rec:", "        if False:",
     [(PB, 'R3aReleaseLedger.test_release_reads_the_block_folder')], "a record that is not the folder's is released"),
    ('m08', TG, "        if sha256_file(os.path.join(d, row['dir'], 'state.json')) != sha:", "        if False:",
     [(PB, 'R3aReleaseLedger.test_release_reads_the_block_folder')], 'a re-drawn state.json is released'),
    ('m09', TG, "    if not isinstance(pool_rec, dict) or (pool_rec.get('meta') or {}).get('face_state_sha256') != "
                "T_START_POOL_SHA:", "    if False:",
     [(PB, 'R3aReleaseLedger.test_start_face_ref')], "a pooled mean that is not T-START's is served"),
    ('m10', TG, "        if first is not None and (isinstance(first, bool) or not isinstance(first, int) or first < 1):",
     "        if False:", [(RC, 'StopPath.test_first_below_one')], '--first below 1 is taken'),
    ('m11', TG, "'reach': None, 'determinism': determinism()}", "'reach': None}",
     [(RC, 'StopPath.test_a_finished_draw_refuses_another')], 'no determinism record'),
    ('m12', TG, "                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', **BLAS1))",
     "                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))",
     [(RC, 'StopPath.test_runner_child_env')], "the count's process inherits the caller's BLAS threads"),
    # the reviewer's X1-X6 (part-2 review)
    ('x1', FA, "    if info['offset_same'] is not True:", "    if False:",
     [(DR, 'Admission.test_admit_person_refusals')], 'X1: admit_person without offset_same'),
    ('x2', TG, "    M.check(rec)\n    seed, k = ledger.check(rec['person_id'])",
     "    M.check(rec)\n    gate.check(GATE.PERSON, {'person_id': rec['person_id'], 'block': rec['block'], "
     "'face_sha256': rec['meta']['face_state_sha256'], 'recipe_sha256': rec['meta']['recipe_sha256'], "
     "'image_sha256': [r['image_sha256'] for r in refs]})\n    seed, k = ledger.check(rec['person_id'])",
     [(PB, 'R3aReleaseLedger.test_release_needs_ledger_and_gate')], 'X2: the gate before the ledger in release'),
    ('x3', RE, "           'guard_pins_sha256': hashlib.sha256(canon(guard_pins)).hexdigest(),\n", "",
     [(RC, 'Units.test_edge_key')], 'X3: the cache key without the guard pins'),
    ('x4', FA, "SAMPLER, list(inputs.free), None, None\n", "SAMPLER, list(inputs.free)[:27], None, None\n",
     [(DR, 'Admission.test_pool_is_the_28_free_presets'), (DR, 'Admission.test_pinned_shas')],
     'X4: a sampler pool of 27 presets'),
    ('x5', FA, "    if any(dict(w) != uw for w in pw.values()):", "    if False:",
     [(DR, 'Admission.test_admit_pool_mean_refusals')], 'X5: admit_pool_mean accepts non-uniform weights'),
    ('x6', TG, "        F.admit_draw(self.sampler, pid, seed, k, state)\n", "        pass\n",
     [(DR, 'Admission.test_draw_runs_admit_draw')], 'X6: the draw-time admit_draw is skipped'),
    # the cache key and folders (review SHOULD 1), the hook (NIT)
    ('k01', RE, "'fine_mm': fine, 'code': dict(code)}", "'fine_mm': fine}",
     [(RC, 'Units.test_edge_key')], 'the cache key without the code shas'),
    ('k02', RE, "'backend.py': os.path.abspath(B.__file__),", "",
     [(RC, 'RealCount.test_cache_once_per_start')], "backend.py's sha is not in the key"),
    ('k03', TG, "        d = os.path.join(self.cache_dir, f'start_{ssha[:16]}')", "        d = self.cache_dir",
     [(RC, 'RealCount.test_cache_once_per_start')], 'one cache folder for every start face'),
    ('k04', RE, "    return any(x in path for x in LABEL_PATHS) or ('/identities/' in path and path.endswith('state.json'))",
     "    return any(x in path for x in LABEL_PATHS)", [(RC, 'Units.test_label_open')],
     "the count's hook misses the library state files"),
    ('r14', RE, "    if start.get('id') != F.POOL_MEAN_FACE or data != F.canonical_bytes(F.start_state(sampler)):",
     "    if False:", [(RC, 'RealCount.test_start_must_be_pool_mean')], 'the count runs on another start face'),
    ('r15', RE, "            if label_open(os.fsdecode(args[0])):          # the library state files too\n"
                "                hits.append(1)",
     "            if label_open(os.fsdecode(args[0])):\n                pass",
     [(RC, 'RealCount.test_audit_hook_counts_label_opens')], "the count's audit hook counts nothing"),
    ('r16', TG, "        if res.get('start_sha256') != ssha:", "        if False:",
     [(RC, 'StopPath.test_runner_checks_its_start')], 'the runner accepts a count on another start'),
    # R3aFaceAuthority (the test replaces placed_guard.PlacedGuard with a class that raises before any file opens)
    ('f01', FA, "            return self.guard().unplaced(coeffs)",
     "            return {'v1_guards': 'pass', 'near_preset_distance': 9.9}",
     [(AD, 'R3aAuthorityGate.test_load_is_gated')], "the unplaced v1 guards are not the shared guard's"),
    ('f13', FA, "            return self._guard\n\n        def unplaced_guard", "            return None\n\n        def unplaced_guard",
     [(AD, 'R3aAuthorityGate.test_load_is_gated')], 'edits are not held to the shared guard'),
    ('p01', FA, "            elif ent.get('sha256') != T_START_POOL_SHA:", "            elif False:",
     [(AU, 'RegistryOnly.test_start_problems')], "start_problems does not pin T-START's sha"),
    ('p02', FA, "                self._r3a_read(POOL_MEAN_FACE, ent)", "                self._r3a(POOL_MEAN_FACE)",
     [(AU, 'RegistryOnly.test_start_problems')], 'start_problems reads the cache, not the file'),
    ('p03', FA, "        document_starts = False", "        document_starts = True",
     [(AU, 'RegistryOnly.test_start_problems')], 'the authority declares document starts'),
    ('p04', FA, "            if ent is None:\n                return [f'face start: the R3a registry has no {POOL_MEAN_FACE}']",
     "            if ent is None:\n                return []",
     [(AU, 'RegistryOnly.test_start_problems')], 'no pooled mean in the registry passes'),
    ('r17', RE, "        except self.B.PlacedFaceRefusal as e:\n            return refused_by(str(e))",
     "        except self.B.PlacedFaceRefusal as e:\n            return ''",
     [(RC, 'RealCount.test_edges')], "the count ignores the server's refusals"),
    ('r18', RE, "(r'flipped triangles', 'flips')", "(r'flipped triangle ', 'flips')",
     [(RC, 'Units.test_refused_by')], 'a G3 flip refusal is not named'),
    ('f02', FA, "            if gates is None and screening is not True:", "            if False:",
     [(AD, 'R3aAuthorityGate.test_load_is_gated')], 'an ungated authority that is not for screening'),
    ('f03', FA, "                    gate.check(kind, subj)\n", "                    pass\n",
     [(AD, 'R3aAuthorityGate.test_load_is_gated')], 'a face is served without its PASS row'),
    ('f04', FA, "            if sha256 is not None and sha256 != ent['sha256']:", "            if False:",
     [(AD, 'R3aAuthorityGate.test_load_is_gated')], 'a record naming another state sha256 is served'),
    ('f05', FA, "                if state.get('id') != fid:", "                if False:",
     [(AD, 'R3aAuthorityGate.test_load_is_gated')], 'a state naming another id is served'),
    # the registry only (review MUST 2); the probe's hook blocks every label open
    ('f06', FA, "            if not isinstance(face_id, str) or face_id not in self.r3a_faces:\n",
     "            if not isinstance(face_id, str) or face_id not in self.r3a_faces:\n"
     "                return super().load(library, face_id, replay=replay, sha256=sha256)\n",
     [(AU, 'RegistryOnly.test_outside_the_registry'), (AU, 'RegistryOnly.test_nothing_opened')],
     'load hands other ids to FaceAuthority'),
    ('f07', FA, "            if not isinstance(ref, dict) or ref.get('id') not in self.r3a_faces:\n",
     "            if not isinstance(ref, dict) or ref.get('id') not in self.r3a_faces:\n"
     "                return super().face_of(ref)\n",
     [(AU, 'RegistryOnly.test_outside_the_registry'), (AU, 'RegistryOnly.test_nothing_opened')],
     'face_of hands other refs to FaceAuthority'),
    ('f08', FA, "            if fs.get('start') is not None:\n                raise FL.FaceLibraryError(NO_START_TEXT)",
     "            if False:\n                raise FL.FaceLibraryError(NO_START_TEXT)",
     [(AU, 'RegistryOnly.test_no_document_start')], 'base_of takes a document start'),
    ('f09', FA, "        def start_mean(self, *a, **k):\n            raise FL.FaceLibraryError(NO_START_TEXT)",
     "        def start_mean(self, *a, **k):\n            return super().start_mean(*a, **k)",
     [(AU, 'RegistryOnly.test_no_document_start'), (AU, 'RegistryOnly.test_nothing_opened')],
     'start_mean reaches pool_cache'),
    ('f10', FA, "        def start_pool(self, *a, **k):\n            raise FL.FaceLibraryError(NO_START_TEXT)",
     "        def start_pool(self, *a, **k):\n            return super().start_pool(*a, **k)",
     [(AU, 'RegistryOnly.test_no_document_start')], 'start_pool serves the start pool'),
    ('f11', FA, "            if bad:                                  # part-2 review MUST 2: no v1 starts, no mix modes, no "
                "other roots\n", "            if False:\n",
     [(AU, 'RegistryOnly.test_constructor_arguments')], 'v1_starts, mix modes or roots are taken'),
    ('f12', FA, "            except (R3aFaceError, GATE.GateRefused, OSError, ValueError, KeyError, TypeError, AttributeError,\n"
                "                    IndexError) as e:",
     "            except (R3aFaceError, GATE.GateRefused, OSError, ValueError) as e:",
     [(AU, 'RegistryOnly.test_malformed_state')], 'a malformed state escapes as itself'),
    # ---- part 3 (16 Nov rulings 1-5): small_start, target_table, the table reader, precheck_adjust, r3a_render
    ('q01', TG, "    admit_release(rec, NO_IMAGES, gate, ledger, block_dir)\n", "    pass\n",
     [(SS, 'SmallStart.test_refusals'), (SS, 'SmallStart.test_no_image_is_handed_out')],
     'small_start skips release\'s admission'),
    ('q02', TG, "    setup = character_rows(rec) + env_rows(rec['env']['record']) + camera_rows(shot)",
     "    setup = env_rows(rec['env']['record']) + character_rows(rec) + camera_rows(shot)",
     [(SS, 'SmallStart.test_returns_the_start')], 'the setup rows out of order'),
    ('q03', TG, "    if rec['face']['ref'] != face:", "    if False:",
     [(SS, 'SmallStart.test_folder_refusals')], "a record's face ref that is not its R3a face is served"),
    ('q04', TG, "    if shot is None:\n        raise TargetError(f'{pid}: the target has no shot",
     "    if False:\n        raise TargetError(f'{pid}: the target has no shot",
     [(SS, 'SmallStart.test_refusals')], 'an unknown ref is not refused'),
    ('q05', TG, "    F.no_labels(out, pid)\n    return out", "    return out",
     [(SS, 'SmallStart.test_a_label_key_refuses')], 'a start carrying a label key is served'),
    ('q06', TG, "        elif tool == 'camera.exposure':\n            continue",
     "        elif tool == 'camera.exposure':\n            out.append(('camera.set_exposure', a))",
     [(SS, 'SmallStart.test_returns_the_start')], 'camera.exposure is sent'),
    ('q07', TG, "    return [{'name': n, 'args': {k: v for k, v in kw.items() if v is not None}} for n, kw in out]",
     "    return [{'name': n, 'args': kw} for n, kw in out]",
     [(SS, 'SmallStart.test_returns_the_start'), (RT, 'EnvMap.test_none_is_the_default')], 'None values are sent'),
    ('q08', TG, "    return [{'name': n, 'args': dict(shot['slots'][n])} for n in CAMERA_CALLS]",
     "    return [{'name': n, 'args': dict(shot['slots'][n])} for n in sorted(CAMERA_CALLS)]",
     [(SS, 'SmallStart.test_returns_the_start'), (RT, 'Shots.test_order')], 'the camera rows out of order'),
    ('q09', TG, "        admit_release(rec, refs, gate, ledger, d)                 "
                "# each image bound to its ref (S4)\n",
     "        pass\n", [(SS, 'TableWrite.test_refusals_write_nothing'), (SS, 'TableWrite.test_images_bound_to_refs')],
     "the table skips release's admission"),
    ('q10', TG, "        if r.get('shot') != s['ref']:", "        if False:",
     [(SS, 'TableWrite.test_refusals_write_nothing'), (SS, 'TableWrite.test_images_bound_to_refs')],
     "a ref handed out as another shot's is tabled"),
    ('q11', TG, "    write_once(path, data)\n    sha = hashlib.sha256(data).hexdigest()",
     "    open(path, 'wb').write(data)\n    sha = hashlib.sha256(data).hexdigest()",
     [(SS, 'TableWrite.test_write_once')], 'the table is overwritten'),
    ('q12', TG, "    if missing:\n        raise TargetError(f'{len(missing)} released",
     "    if False:\n        raise TargetError(f'{len(missing)} released",
     [(SS, 'TableWrite.test_refusals_write_nothing')], 'a released person outside the folder is dropped silently'),
    ('q13', TG, "    if refs is not NO_IMAGES and not isinstance(refs, (list, tuple)):\n"
                "        raise TargetError(f'{rec[\"person_id\"]}: release hands out",
     "    if False:\n        raise TargetError(f'{rec[\"person_id\"]}: release hands out",
     [(SS, 'TableWrite.test_release_needs_a_list')], 'release takes no refs'),
    ('q14', TG, "    if refs is not NO_IMAGES and len(refs) != len(rec['shots']):", "    if False:",
     [(PB, 'R3aReleaseLedger.test_release_refusals'), (SS, 'TableWrite.test_refusals_write_nothing')],
     'a refs count that is not the shots count is released'),
    ('q15', TG, "    images = [] if refs is NO_IMAGES else [r['image_sha256'] for r in refs]", "    images = []",
     [(SS, 'TableWrite.test_an_unscreened_image_refuses')], 'an image with no PASS shot is handed out'),
    ('q16', TG, "    for pid in [r['person_id'] for r in check_block_dir(d, next(iter(released)))[0]['people']]:",
     "    for pid in sorted(released, reverse=True):",
     [(SS, 'TableWrite.test_write_and_read')], 'the table is not in the manifest order'),
    ('q17', TG, "             'code': dict(code_shas(), **{'runner/r3a_target_table.py': sha256_file(TT.__file__)})}",
     "             'code': code_shas()}",
     [(SS, 'TableWrite.test_write_and_read')], "the table's code shas leave out the reader"),
    ('v01', TT, "        if hashlib.sha256(data).hexdigest() != sha256:              # before any parse",
     "        if False:", [(SS, 'TableRead.test_pin_before_parse')], 'the pin is not checked'),
    ('v02', TT, "    return json.loads(data, object_pairs_hook=_no_dup_keys, parse_constant=_no_constant)",
     "    return json.loads(data, parse_constant=_no_constant)", [(SS, 'TableRead.test_json')],
     'a duplicated key is taken'),
    ('v03', TT, "    return json.loads(data, object_pairs_hook=_no_dup_keys, parse_constant=_no_constant)",
     "    return json.loads(data, object_pairs_hook=_no_dup_keys)", [(SS, 'TableRead.test_json')], 'NaN is taken'),
    ('v04', TT, "    if bad:\n        raise TargetTableRefused(f'the table carries the label keys",
     "    if False:\n        raise TargetTableRefused(f'the table carries the label keys",
     [(SS, 'TableRead.test_label_keys')], 'a label key is taken'),
    ('v05', TT, "        if hashlib.sha256(mdata).hexdigest() != obj['draw_manifest_sha256']:", "        if False:",
     [(SS, 'TableRead.test_manifest')], 'another draw manifest is taken'),
    ('v06', TT, "            if m.get('face_state_sha256') != row['face']['face_state_sha256'] or \\\n"
                "                    m.get('recipe_sha256') != row['recipe_sha256']:", "            if False:",
     [(SS, 'TableRead.test_manifest')], "a row that is not the manifest's is taken"),
    ('v07', TT, "            if got != row['state_file']['sha256']:", "            if False:",
     [(SS, 'TableRead.test_manifest')], 'a changed state file is taken'),
    ('v08', TT, "        if _sha(row['refs_sha256'], f'{w}.refs_sha256') != "
                "refs_sha256([r['image_sha256'] for r in row['refs']]):",
     "        if _sha(row['refs_sha256'], f'{w}.refs_sha256') is None:",
     [(SS, 'TableRead.test_refs')], 'refs_sha256 is not recomputed'),
    ('v09', TT, "        if pid in people:", "        if False:", [(SS, 'TableRead.test_refs')],
     'a person listed twice is taken'),
    ('v10', TT, "        if row['refs_sha256'] in keys:", "        if False:", [(SS, 'TableRead.test_refs')],
     'refs listed twice are taken'),
    ('v11', TT, "        if row['face']['face_id'] != pid:", "        if False:", [(SS, 'TableRead.test_shape')],
     "a face_id that is not the person's is taken"),
    ('v12', TT, "        if row['face']['library'] != LIBRARY:", "        if False:", [(SS, 'TableRead.test_shape')],
     'another library is taken'),
    ('v13', TT, "        if meta.get('recipe_sha256') != row['recipe_sha256']:", "        if False:",
     [(SS, 'TableRead.test_lookup_and_meta')], "check_meta skips the recipe"),
    ('v14', TT, "        if meta.get('face_state_sha256') != row['face']['face_state_sha256']:", "        if False:",
     [(SS, 'TableRead.test_lookup_and_meta')], 'check_meta skips the face'),
    ('v15', TT, "        row = self.by_refs.get(refs_sha256(image_sha256s))",
     "        row = self.by_refs.get(refs_sha256(sorted(image_sha256s)))",
     [(SS, 'TableRead.test_lookup_and_meta')], 'the lookup ignores the ref order'),
    ('v16', TT, "            if tuple(c['name'] for c in r['camera']) != CAMERA_CALLS:", "            if False:",
     [(SS, 'TableRead.test_shape')], 'camera rows out of order are taken'),
    ('v17', TT, "    if obj['version'] != VERSION:", "    if False:", [(SS, 'TableRead.test_shape')],
     'another version is taken'),
    ('v18', TT, "    if not isinstance(obj, dict) or set(obj) != set(keys):",
     "    if not isinstance(obj, dict) or not set(keys) <= set(obj):", [(SS, 'TableRead.test_shape')],
     'an extra key is taken'),
    ('v19', TT, "        return copy.deepcopy(row)\n\n    @staticmethod", "        return row\n\n    @staticmethod",
     [(SS, 'TableRead.test_lookup_and_meta')], 'row() hands out the table itself'),
    ('v20', TT, "        self._check_manifest(obj)\n", "", [(SS, 'TableRead.test_manifest')],
     'the draw manifest is not checked'),
    ('w01', SM, "            d, msg = dsl.check_value(A['delta_mm'], kw['delta_mm'], name)",
     "            d, msg = float(kw['delta_mm']), ''",
     [(SMT, 'Plan.test_per_call_clamp'), (SMT, 'Plan.test_arguments')], 'no per-call check or clamp'),
    ('w02', SM, "        d2 = min(max(d, -R - off), R - off)", "        d2 = d", [(SMT, 'Plan.test_sum_clamp')],
     'no sum clamp'),
    ('w03', SM, "        if d2 == 0:\n            continue", "        if False:\n            continue",
     [(SMT, 'Plan.test_sum_clamp')], 'a call the clamp makes zero is evaluated'),
    ('w04', SM, "        n_eval += 1\n        try:", "        n_eval += 1\n        sums = trial\n        try:",
     [(SMT, 'Plan.test_a_refused_call_stops_the_plan')], 'a refused call keeps its sum'),
    ('w05', SM, "        if n_ops >= S.MAX_FACE_OPS:", "        if False:", [(SMT, 'Plan.test_max_face_ops')],
     'no face-op limit'),
    ('w06', SM, "              'sum': {n: trial[n] for n in SD.FACE_ADJUST if trial.get(n)}}",
     "              'sum': dict(trial)}", [(SMT, 'Plan.test_a_zero_sum_is_dropped')],
     'the face part keeps zero sums (not the canonical form)'),
    ('w07', SM, "            return result(False, i, RE.refused_by(str(e)), str(e))",
     "            return result(False, i, 'other', str(e))",
     [(SMT, 'Plan.test_codes'), (SMT, 'Plan.test_a_refused_call_stops_the_plan')], 'guard codes lost'),
    ('w08', SM, "'anchor' if 'anchor patch' in str(e) else 'library'", "'library'", [(SMT, 'Plan.test_codes')],
     'the anchor refusal is not told apart'),
    ('w09', SM, "    if not isinstance(entry, dict) or set(entry) != {face['id']} or "
                "entry[face['id']].get('sha256') != face['sha256']:",
     "    if not isinstance(entry, dict):", [(SMT, 'Authority.test_registry')],
     "a registry that is not the start's one face is taken"),
    ('w10', SM, "    authority.face_of(ref)                          "
                "# the authority serves this start's face (or refuses)\n",
     "    pass\n", [(SMT, 'Plan.test_the_authority_serves_the_start')],
     "an authority that does not serve the start is used"),
    ('w11', SM, "        if msg:\n            notes.append(f'{name}: {msg}')",
     "        if False:\n            notes.append(f'{name}: {msg}')", [(SMT, 'Plan.test_per_call_clamp')],
     'a per-call clamp is not reported'),
    ('w12', SM, "    fa.load(face['library'], face['id'], sha256=face['sha256'])\n    return fa", "    return fa",
     [(SMT, 'Authority.test_registry')], 'the start face is not read and admitted when the authority is built'),
    ('w13', SM, "        key = ev.key if ev is not None else None", "        key = None",
     [(SMT, 'Plan.test_face_part')],
     'the evaluated face is not named'),
    ('y01', RD, "    allowed = (KNOWN_SELF_TEST,) if smoke is True else ()", "    allowed = (KNOWN_SELF_TEST,)",
     [(RT, 'SelfTest.test_known_problem_refused_outside_the_smoke')], 'the smoke allowance outside the smoke'),
    ('y02', RD, "        if not (smoke is True and 'env.set_hdri refused' in str(e) and "
                "HDRI_NOT_IN_CATALOGUE in str(e)):",
     "        if not ('env.set_hdri refused' in str(e) and HDRI_NOT_IN_CATALOGUE in str(e)):",
     [(RT, 'EnvCell.test_catalogue_refusal_outside_the_smoke')], 'the HDRI fallback outside the smoke'),
    ('y03', RD, "            text = text.replace(h, '<hdri id>')", "            text = text",
     [(RT, 'EnvCell.test_catalogue_refusal_outside_the_smoke')], 'an HDRI id reaches an error text'),
    ('y04', RD, "            raise PermissionError(f'blocked label open ({k})')", "            pass",
     [(RT, 'Hook.test_blocks_before_the_open')], 'a label open is not blocked'),
    ('y05', RD, "    if '/identities/' in path and path.endswith('state.json'):", "    if False:",
     [(RT, 'Hook.test_label_kind')], 'a library state file is not a label path'),
    ('y06', RD, "    except T.TargetError as e:\n        raise RenderError(str(e)) from None\n\n\ndef shot_calls",
     "    except ZeroDivisionError as e:\n        raise RenderError(str(e)) from None\n\n\ndef shot_calls",
     [(RT, 'EnvMap.test_unknown_tool_refused')], 'an env map refusal escapes as a TargetError'),
    ('y07', RD, "        if k:\n            BLOCKED.append(k)", "        if k:\n            pass",
     [(RT, 'Hook.test_blocks_before_the_open')], 'a blocked open is not counted'),
    # ---- part 3 fix round (review 16 Nov 23:33: M1, M2, S1-S4, NITs; the reviewer's r2 and r8)
    ('q18', TG, "        if screened != {s['ref']}:", "        if False:",
     [(SS, 'TableWrite.test_images_bound_to_refs')], 'an image swapped between refs is handed out (S4)'),
    ('q19', TG, "        screened = {x.get('shot') for x in row['shots'] if x['image_sha256'] == r['image_sha256']",
     "        screened = {x.get('shot') for x in row['shots'] if x.get('shot') == s['ref']",
     [(SS, 'TableWrite.test_images_bound_to_refs')], "the binding trusts the caller's ref, not the image (S4)"),
    ('q21', TG, "    M.check(rec)\n    seed, k = ledger.check(rec['person_id'])",
     "    gate.check(GATE.PERSON, {'person_id': rec['person_id'], 'block': rec['block'], 'face_sha256': "
     "rec['meta']['face_state_sha256'], 'recipe_sha256': rec['meta']['recipe_sha256'], 'image_sha256': []})\n"
     "    M.check(rec)\n    seed, k = ledger.check(rec['person_id'])",
     [(SS, 'SmallStart.test_refusals')], "the gate is asked before split_guard's check (review r2)"),
    ('q22', TG, "    if not isinstance(ledger, Ledger) or ledger.block != rec.get('block'):",
     "    gate.check(GATE.PERSON, {'person_id': rec['person_id'], 'block': rec['block'], 'face_sha256': "
     "rec['meta']['face_state_sha256'], 'recipe_sha256': rec['meta']['recipe_sha256'], 'image_sha256': []})\n"
     "    if not isinstance(ledger, Ledger) or ledger.block != rec.get('block'):",
     [(SS, 'SmallStart.test_refusals')], 'the gate is asked before the ledger is checked (review r2)'),
    ('q23', TG, "    try:\n        TT.check_table(table)\n    except TT.TargetTableRefused as e:\n"
                "        raise TargetError(f'the target table: {e}') from None\n", "",
     [(SS, 'TableWrite.test_checked_before_it_is_written')], 'the table is written before it is checked (review r8)'),
    ('x01', TG, "    try:\n        write_excl(path, data)\n        return\n    except FileExistsError:\n        pass\n",
     "    if os.path.exists(path):\n        with open(path, 'rb') as f:\n            if f.read() != data:\n"
     "                raise TargetError('exists with other bytes')\n        return\n"
     "    with open(path + '.tmp', 'wb') as f:\n        f.write(data)\n    os.replace(path + '.tmp', path)\n"
     "    return\n",
     [(SS, 'TableWrite.test_never_through_a_link'), (SS, 'TableWrite.test_a_second_writer'),
      (SS, 'TableWrite.test_concurrent_writers')], "part 3 v1's writer: check, then .tmp and replace (M2)"),
    ('x02', TG, "    return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)",
     "    return os.open(path, flags | os.O_NONBLOCK)",
     [(SS, 'TableWrite.test_never_through_a_link'), (SS, 'ScreenInput.test_other_refusals')],
     'a rerun compares through a link (M2); the screen input is read through one'),
    ('x03', TG, "        with open(path, 'rb', opener=nofollow) as f:", "        with open(path, 'rb') as f:",
     [(SS, 'TableWrite.test_never_through_a_link')], 'a rerun compares through a link (M2)'),
    ('x04', TT, "    return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)",
     "    return os.open(path, flags | os.O_NONBLOCK)",
     [(SS, 'TableRead.test_no_link_is_read')], 'the reader follows links (M2)'),
    ('x05', TG, "    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW)",
     "    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW)",
     [(SS, 'TableWrite.test_write_once'), (SS, 'TableWrite.test_a_second_writer')], 'write_excl replaces (M2)'),
    ('x06', RD, "    with open(path, 'rb', opener=_target().nofollow) as f:", "    with open(path, 'rb') as f:",
     [(SS, 'ScreenInput.test_other_refusals')], 'the screen input is read through a link'),
    ('x07', RD, "        if os.path.lexists(os.path.join(out, n)):\n"
                "            raise RenderError(f'{n} exists in --out",
     "        if False:\n            raise RenderError(f'{n} exists in --out",
     [(RT, 'Refusals.test_written_once'), (SS, 'ScreenInput.test_run_stamps_smoke')],
     'a rerun into the same --out is not refused before the sessions'),
    ('y08', RD, "    if sm.get('smoke') is not False:\n        raise RenderError('a smoke render folder",
     "    if False:\n        raise RenderError('a smoke render folder",
     [(SS, 'ScreenInput.test_smoke_never_screened'), (SS, 'ScreenInput.test_run_stamps_smoke')],
     'a smoke manifest is screened (S2)'),
    ('y09', RD, "    if any(r.get('smoke') is not False for r in rows):", "    if False:",
     [(SS, 'ScreenInput.test_smoke_never_screened')], 'a smoke row is screened (S2)'),
    ('y10', RD, "                         'character_rows_sha256': character, 'smoke': smoke is True,",
     "                         'character_rows_sha256': character, 'smoke': False,",
     [(SS, 'CharacterPath.test_a_smoke_only_until_the_lift')], 'a smoke render row is not stamped (S2)'),
    ('y11', RD, "'episode_version': _episode().VERSION},\n          'smoke': smoke is True}",
     "'episode_version': _episode().VERSION},\n          'smoke': False}",
     [(SS, 'ScreenInput.test_run_stamps_smoke')], 'a smoke render manifest is not stamped (S2)'),
    ('y12', RD, "    if smoke is not True and not (S3_LIFTED is True and set(CHARACTER_PARTS) <= set(built)):",
     "    if False:", [(RT, 'Refusals.test_production_refs_refused'),
                     (SS, 'CharacterPath.test_a_smoke_only_until_the_lift'),
                     (RT, 'Template.test_production_behind_the_refusal')],
     'production refs render on the topo template (S3)'),
    ('y13', RD, "        if set(CHARACTER_PARTS) <= set(s.built):              # S3: the target table's character rows",
     "        if False:", [(SS, 'CharacterPath.test_character_rows_sent')], 'the character rows are not sent (S3)'),
    ('y16', RD, "    return [(r['name'], r['args']) for r in T.character_rows(target)]",
     "    return [(r['name'], r['args']) for r in T.character_rows(target)][:1]",
     [(SS, 'CharacterPath.test_character_rows_sent')], "the character cell is not the table's rows (S3)"),
    ('y17', RD, "                        r.get('character_rows_sha256') != char:", "                        False:",
     [(SS, 'ScreenInput.test_other_refusals')], 'a ref rendered without its character rows is screened (S3)'),
    ('y18', RD, "                if hashlib.sha256(img).hexdigest() != r.get('image_sha256'):",
     "                if False:",
     [(SS, 'ScreenInput.test_other_refusals')], "an image file that is not the row's is screened"),
    ('y19', RD, "                msha != sm.get('draw_manifest_sha256'):", "                False:",
     [(SS, 'ScreenInput.test_other_refusals')], "another draw's renders are screened"),
    ('y20', RD, "            T.check_block_dir(block_dir, pid, rec)\n            got = ", "            got = ",
     [(SS, 'ScreenInput.test_other_refusals')], "the screen input skips the record's own checks"),
    ('y21', RD, "            T.check_block_dir(base, r['person_id'], rec)\n", "",
     [(RT, 'Refusals.test_target_not_the_manifests')], "run() skips the record's own checks"),
    ('y15', RD, "        ids = set(self.hdri) | {kw.get('hdri_id') for _n, kw in calls if isinstance(kw, dict)}",
     "        ids = {kw.get('hdri_id') for _n, kw in calls if isinstance(kw, dict)}",
     [(RT, 'Scrub.test_render_returned'), (RT, 'Scrub.test_commit_undo_note')], "an earlier cell's HDRI id leaks"),
    ('y22', RD, "key=len, reverse=True)])", "key=len)])", [(RT, 'Scrub.test_render_returned')],
     'a shorter HDRI id first leaves the rest of a longer one'),
    ('y23', RD, "        return os.fsdecode(os.fspath(args[0]))",
     "        return args[0] if isinstance(args[0], str) else None",
     [(RT, 'Hook.test_blocks_before_the_open')], 'a PathLike label open is not seen'),
    ('y24', RD, "            raise RenderError(self.scrub(f'{label}: render returned {str(r)[:200]}'))",
     "            raise RenderError(f'{label}: render returned {str(r)[:200]}')",
     [(RT, 'Scrub.test_render_returned')], "'render returned' is not scrubbed"),
    ('y25', RD, "                    r['notes'].append(self.scrub(f'the cell was undone at commit: {str(e)[:300]}'))",
     "                    r['notes'].append(f'the cell was undone at commit: {str(e)[:300]}')",
     [(RT, 'Scrub.test_commit_undo_note')], 'the commit-time undo note is not scrubbed'),
    ('y26', RD, "        e = RenderError(self.scrub(text, calls))",            # P26b 17 Nov: Session.refusal
     "        e = RenderError((lambda t, c: t)(text, calls))",
     [(RT, 'Scrub.test_not_committed')], 'a cell that did not commit is not scrubbed'),
    ('q24', TG, "    return hashlib.sha256(json.dumps(setup, sort_keys=True, separators=(',', ':'), "
                "ensure_ascii=False,",
     "    return hashlib.sha256(json.dumps(setup, sort_keys=True, separators=(',', ':'), ensure_ascii=True,",
     [(SS, 'SmallStart.test_setup_sha256_form')], "setup_sha256 is not R2g-a's form (ASCII escapes)"),
    ('w14', SM, "        try:\n            authority.check_call(name, dict(kw, delta_mm=d2))    "
                "# on_prim: the control must be built (M1)\n        except S.Refused as e:\n"
                "            return result(False, i, 'control', str(e))\n", "",
     [(SMT, 'Plan.test_an_unbuilt_control')], 'an unbuilt control is not asked about (M1)'),
    ('w15', SM, "            return result(False, i, 'control', str(e))\n        if d2 == 0:\n            continue",
     "            return result(False, i, 'control', str(e))\n        if d2 == 0 and False:\n            continue",
     [(SMT, 'Plan.test_sum_clamp')], 'a call the clamp makes zero is evaluated after the control check'),
    ('w16', SM, "        if n_ops >= S.MAX_FACE_OPS:",
     "        try:\n            authority.check_call(name, dict(kw))\n        except S.Refused as e:\n"
     "            return result(False, i, 'control', str(e))\n        if n_ops >= S.MAX_FACE_OPS:",
     [(SMT, 'Plan.test_an_unbuilt_control')], 'the control is asked before the max-ops check (M1 order)'),
    ('w17', SM, "            authority.check_call(name, dict(kw, delta_mm=d2))",
     "            authority.check_call(name, dict(kw))",
     [(SMT, 'Plan.test_an_unbuilt_control')], 'the control is asked with the unclamped delta'),
    ('w18', SM, "            return result(False, i, 'control', str(e))",
     "            return result(False, i, 'args', str(e))",
     [(SMT, 'Plan.test_an_unbuilt_control')], "an unbuilt control's code is not 'control'"),
    ('w19', SM, "                                            f'{S.nearest(bad[0], list(A), 1)}')",
     "                                            f'')", [(SMT, 'Plan.test_arguments')],
     "the unknown-argument text drops the server's hint"),
    ('w20', SM, "        bad = [k for k in kw if k not in A]", "        bad = sorted(k for k in kw if k not in A)",
     [(SMT, 'Plan.test_arguments')], "the unknown argument named is not the server's"),
    # part 3b: people(kind, block_dir, n, gate, ledger, table) (R2g-a)
    ('n01', TG, "    return (n + 4) // 5", "    return n // 5",
     [(SS, 'People.test_n_spares'), (SS, 'People.test_small_in_manifest_order')], 'spares are floor(0.2 n)'),
    ('n02', TG, "    if kind not in PEOPLE_KINDS:", "    if kind is None:",
     [(SS, 'People.test_refusals')], 'an unknown kind is taken'),
    ('n03', TG, "    if isinstance(n, bool) or not isinstance(n, int) or n < 1:",
     "    if not isinstance(n, int) or n < 1:", [(SS, 'People.test_refusals')], 'n=True is taken as 1'),
    ('n04', TG, "    if isinstance(n, bool) or not isinstance(n, int) or n < 1:",
     "    if isinstance(n, bool) or not isinstance(n, int) or n < 0:", [(SS, 'People.test_refusals')],
     'n=0 returns empty lists'),
    ('n05', TG, "    if len(set(pids)) != len(pids):\n", "    if False:\n",
     [(SS, 'People.test_folder_refusals')], 'a person listed twice in the manifest is returned twice'),
    ('n06', TG, "    if not isinstance(gate, GATE.Gate):\n        raise GATE.GateRefused('people needs",
     "    if False:\n        raise GATE.GateRefused('people needs", [(SS, 'People.test_refusals')],
     'no gate reads as too few people'),
    ('n07', TG, "    if not isinstance(ledger, Ledger) or ledger.block != mfst.get('block'):\n"
                "        raise LedgerRefused('people",
     "    if not isinstance(ledger, Ledger):\n        raise LedgerRefused('people", [(SS, 'People.test_refusals')],
     "another block's ledger reads as too few people"),
    ('n08', TG, "    if kind == 'small' and table is not None:", "    if False:",
     [(SS, 'People.test_full_table_checks')], 'small takes a target table'),
    ('n09', TG, "        if not isinstance(table, TT.TargetTable):", "        if table is None:",
     [(SS, 'People.test_full_table_checks')], 'full takes a table that is not a pinned TargetTable'),
    ('n10', TG, "        if os.path.realpath(table.dir) != os.path.realpath(d) or \\\n", "        if False or \\\n",
     [(SS, 'People.test_full_table_checks')], "another folder's table (same manifest bytes) is taken"),
    ('n11', TG, "                table.obj['draw_manifest_sha256'] != sha256_file(os.path.join(d, 'manifest.json')):",
     "                False:", [(SS, 'People.test_full_table_checks')], 'a table of another manifest is taken'),
    ('n12', TG, "        if (table.obj['adult_table_sha256'], table.obj['adult_report_sha256']) != (gate.sha256, "
                "gate.report_sha256):", "        if False:",
     [(SS, 'People.test_full_table_checks')], 'a table written under another G14 table is taken'),
    ('n13', TG, "            refs = [{'shot': r['ref'], 'image_sha256': r['image_sha256']} for r in "
                "table.by_person[pid]['refs']]", "            refs = NO_IMAGES",
     [(SS, 'People.test_full_from_the_table')], 'full admits with no image (not the table refs)'),
    ('n14', TG, "            check_block_dir(d, pid, rec)                        # not released, but its folder is "
                "still checked\n", "            pass\n",
     [(SS, 'People.test_full_from_the_table')], "an unreleased person's tampered state file passes"),
    ('n15', TG, "        except LedgerRefused as e:\n            skipped['split_guard'] += 1",
     "        except TargetError as e:\n            skipped['split_guard'] += 1",
     [(SS, 'People.test_refusals')], "a tampered state file is skipped, not refused"),
    ('n16', TG, "        except LedgerRefused as e:\n            skipped['split_guard'] += 1\n"
                "            first = first or str(e)\n            continue\n", "",
     [(SS, 'People.test_small_in_manifest_order')], "split_guard's refusal of one person refuses the call"),
    ('n17', TG, "        except GATE.GateRefused as e:\n            skipped['gate'] += 1\n"
                "            first = first or str(e)\n            continue\n", "",
     [(SS, 'People.test_small_in_manifest_order')], "the gate's refusal of one person refuses the call"),
    ('n18', TG, "    spares = ok[n:n + n_spares(n)]", "    spares = ok[n:]",
     [(SS, 'People.test_small_in_manifest_order')], 'spares are every admissible person after the list'),
    ('n19', TG, "    if len(ok) < n:", "    if len(ok) < n + n_spares(n):",
     [(SS, 'People.test_small_in_manifest_order'), (SS, 'People.test_spares_run_short')],
     'too few spares refuses (the ruling corrected 17 Nov)'),
    ('n20', TG, "    pids = [r.get('person_id') for r in mfst.get('people') or []]",
     "    pids = sorted(r.get('person_id') for r in mfst.get('people') or [])",
     [(SS, 'People.test_small_in_manifest_order')], "id order, not the manifest's"),
    ('n21', TG, "            skipped['split_guard'] += 1", "            skipped['gate'] += 1",
     [(SS, 'People.test_small_in_manifest_order')], "split_guard's refusals are counted as the gate's"),
    ('n22', TG, "            skipped['table'] += 1", "            skipped['table'] += 0",
     [(SS, 'People.test_full_from_the_table')], 'people outside the table are not counted'),
    ('n23', TG, "    if len(ok) < n:", "    if len(ok) < n - 1:",
     [(SS, 'People.test_small_in_manifest_order'), (SS, 'People.test_spares_run_short')],
     'one person fewer than n is not refused'),
    ('n24', TG, "'spares_short': n_spares(n) - len(spares),", "'spares_short': 0,",
     [(SS, 'People.test_small_in_manifest_order'), (SS, 'People.test_spares_run_short')],
     'a short spare stock is not reported'),
    ('n25', TG, "'skipped': dict(skipped)}", "'skipped': {}}",
     [(SS, 'People.test_small_in_manifest_order'), (SS, 'People.test_full_from_the_table')],
     'the skips by cause are not reported'),
    ('n26', TG, "    spares = ok[n:n + n_spares(n)]", "    spares = ok[n:n + n_spares(n) - 1]",
     [(SS, 'People.test_spares_run_short')], 'one spare fewer than the stock allows'),
    # part 3b: pngstrip at render time
    ('b01', RD, "        data = P.strip(raw)", "        data = raw",
     [(RT, 'Strip.test_stores_strip_of_the_render'), (SS, 'CharacterPath.test_character_rows_sent')],
     'the raw render is stored'),
    ('b02', RD, "    write_once(dst, data)\n    return hashlib.sha256(data).hexdigest()",
     "    write_once(dst, raw)\n    return hashlib.sha256(data).hexdigest()",
     [(RT, 'Strip.test_stores_strip_of_the_render'), (SS, 'CharacterPath.test_character_rows_sent')],
     'the raw render is stored under the stripped sha'),
    ('b03', RD, "    write_once(dst, data)\n    return hashlib.sha256(data).hexdigest()",
     "    write_once(dst, data)\n    return hashlib.sha256(raw).hexdigest()",
     [(RT, 'Strip.test_stores_strip_of_the_render'), (SS, 'CharacterPath.test_character_rows_sent')],
     "image_sha256 is the raw render's"),
    ('b04', RD, "    if os.path.realpath(getattr(m, '__file__', '') or '') != os.path.realpath(PNGSTRIP):",
     "    if False:", [(RT, 'Strip.test_the_server_s_module')], 'another pngstrip module is used'),
    ('b05', RD, "    except ValueError as e:\n        raise RenderError(f'{os.path.basename(dst)}: the render is not",
     "    except KeyError as e:\n        raise RenderError(f'{os.path.basename(dst)}: the render is not",
     [(RT, 'Strip.test_not_a_png_refuses')], "strip's refusal is not a RenderError"),
    ('b06', RD, "    return pngstrip().stripped_problem(data) is None", "    return True",
     [(RT, 'Strip.test_stores_strip_of_the_render'), (SS, 'ScreenInput.test_other_refusals')],
     'any bytes read as stripped'),
    ('b08', RD, "                if not stripped(img):\n", "                if False:\n",
     [(SS, 'ScreenInput.test_other_refusals')], 'an unstripped image file is screened'),
    ('b09', RD, "          'png': {'pngstrip_sha256': sha256_file(PNGSTRIP),",
     "          'png': {'pngstrip_sha256': sha256_file(manifest_path),",
     [(SS, 'ScreenInput.test_run_stamps_smoke')], 'the screen manifest names another pngstrip file'),
    # part 3b item 3: the S3 switch behind the refusal (the mh template, character rows, the pooled mean's 32 shots)
    ('z01', RD, "S3_LIFTED = True ", "S3_LIFTED = False ",
     [(RT, 'Template.test_production_behind_the_refusal')], 'the lift is undone (S3_LIFTED False)'),
    ('z02', RD, "not (S3_LIFTED is True and set(CHARACTER_PARTS) <= set(built)):",
     "not (set(CHARACTER_PARTS) <= set(built)):",
     [(RT, 'Template.test_production_behind_the_refusal'), (SS, 'CharacterPath.test_a_smoke_only_until_the_lift')],
     'the mh template renders production refs before the lift'),
    ('z03', RD, "not (S3_LIFTED is True and set(", "not (S3_LIFTED and set(",
     [(RT, 'Template.test_production_behind_the_refusal')], 'a truthy S3_LIFTED lifts S3'),
    ('z04', RD, "    return TOPO_BUILT + (CHARACTER_PARTS if template_spec(template)[0] == 'mh' else ())",
     "    return TOPO_BUILT", [(RT, 'Template.test_spec_and_parts'), (RT, 'Template.test_session_templates')],
     'the mh template builds no skin or eyes'),
    ('z05', RD, "    if kind != 'mh' or not char.strip('/'):", "    if kind != 'mh':",
     [(RT, 'Template.test_spec_and_parts')], 'mh: without a character folder is taken'),
    ('z06', RD, """            tpl = {'kind': 'mh', 'char': char, 'id': f'mh:{os.path.basename(char.rstrip("/"))}'}""",
     """            tpl = {'kind': 'mh', 'char': char, 'id': f'mh:{char}'}""",
     [(RT, 'Template.test_session_templates')], "the mh template's id is not episode.parse_template's"),
    ('z07', RD, "        self.built = built_for(template) + (('expr',) if expr and kind == 'mh' else ())",
     "        self.built = TOPO_BUILT",
     [(RT, 'Template.test_session_templates')], "a session's built parts are the topo template's"),
    ('z08', RD, "                                            built=self.built)",
     "                                            built=TOPO_BUILT)",
     [(RT, 'Template.test_session_templates')], 'the backend builds the topo parts on the mh template'),
    ('z09', RD, "smoke=smoke,\n                           template=template, expr=has_expression([target]), **pk)",
     "smoke=smoke,\n                           expr=has_expression([target]), **pk)",
     [(SS, 'CharacterPath.test_character_rows_sent')], "a target's session is not on the template asked"),
    ('z10', RD, "    s = Session(faces, 'r3a-screen-pool-mean', device=device, threads=threads, smoke=smoke, "
                "template=template,", "    s = Session(faces, 'r3a-screen-pool-mean', device=device, threads=threads, "
                                      "smoke=smoke,",
     [(SS, 'CharacterPath.test_pool_mean_screening_shots')],
     "the pooled mean's session is not on the template asked"),
    ('z11', RD, "        rr, tm = render_target(t, faces, out, device, tier, threads, smoke, template=template, session=sess,",
     "        rr, tm = render_target(t, faces, out, device, tier, threads, smoke, session=sess,",
     [(SS, 'ScreenInput.test_run_stamps_smoke')], 'run() drops the template for the targets'),
    ('z12', RD, "    prows, ptm = render_pool_mean(pool_sha, faces, out, device, tier, threads, smoke, "
                "template=template, **dk)",
     "    prows, ptm = render_pool_mean(pool_sha, faces, out, device, tier, threads, smoke, **dk)",
     [(SS, 'ScreenInput.test_run_stamps_smoke')], 'run() drops the template for the pooled mean'),
    ('z13', RD, """                s.cell(f'pool mean {sh["ref"]} skin', [(r['name'], r['args']) for r in skin])""",
     "                pass", [(SS, 'CharacterPath.test_pool_mean_screening_shots')],
     "the pooled mean's shots are rendered without their skin cell"),
    ('z14', RD, "        if 'skin' in s.built:", "        if False:",
     [(SS, 'CharacterPath.test_pool_mean_screening_shots')], 'the mh template renders the pooled mean once'),
    ('z15', RD, "                                 character_rows_sha256=T.sha_of(st), summary=",
     "                                 character_rows_sha256=T.sha_of(pool_skin_rows(sh)), summary=",
     [(SS, 'CharacterPath.test_pool_mean_screening_shots')], "a pool row records its skin rows, not its start rows"),
    ('z16', RD, "pool_rec.get('person_id') != T.M.POOL_MEAN_ID or \\", "False or \\",
     [(SS, 'ScreenPool.test_refusals')], 'another record is screened as the pooled mean'),
    ('z17', RD, "            (pool_rec.get('meta') or {}).get('face_state_sha256') != "
                "sm.get('pool_mean_state_sha256'):",
     "            False:", [(SS, 'ScreenPool.test_refusals')], 'a pool record of another face is screened'),
    ('z18', RD, "    if pool_rec.get('shots') != shots:", "    if False:",
     [(SS, 'ScreenPool.test_refusals')], 'a pool record with other shots is screened'),
    ('z19', RD, "    if len(got) != len(mine) or set(got) != {sh['ref'] for sh in shots}:",
     "    if set(got) != {sh['ref'] for sh in shots}:",
     [(SS, 'ScreenPool.test_refusals')], 'a doubled pool row is screened'),
    ('z20', RD, "                r.get('character_rows_sha256') != T.sha_of(pool_start_rows(sh, built)):",
     "                False:",
     [(SS, 'ScreenPool.test_refusals')], 'a pool row with other start rows is screened'),
    ('z21', RD, "        if hashlib.sha256(img).hexdigest() != r.get('image_sha256'):\n"
                "            raise RenderError(f'r3a_pool_mean",
     "        if False:\n            raise RenderError(f'r3a_pool_mean",
     [(SS, 'ScreenPool.test_refusals')], "a pool image file not at its row's sha is screened"),
    ('z22', RD, "        if not stripped(img):\n            raise RenderError(f'r3a_pool_mean",
     "        if False:\n            raise RenderError(f'r3a_pool_mean",
     [(SS, 'ScreenPool.test_refusals')], 'an unstripped pool image is screened'),
    ('z23', RD, "    return [{'name': n, 'args': dict(kw)} for n, kw in shot['skin']]",
     "    return [{'name': n, 'args': dict(kw)} for n, kw in shot['skin']][:1]",
     [(SS, 'CharacterPath.test_pool_mean_screening_shots')], 'a pool shot sends only its texture'),
    ('z24', RD, """            f'mh:{os.path.basename(template_spec(template)[1].rstrip("/"))}')""",
     """            f'mh:{template_spec(template)[1]}')""",
     [(SS, 'ScreenPool.test_the_pool_row')], 'the render manifest names the template by its path'),
    ('z25', RD, "          'built': list(built_for(template)) + ['camera'],",
     "          'built': list(TOPO_BUILT) + ['camera'],",
     [(SS, 'ScreenPool.test_the_pool_row')], 'the render manifest names the topo parts on the mh template'),
    ('z26', RD, "                'smoke': smoke is True}", "                'smoke': False}",
     [(SS, 'CharacterPath.test_a_smoke_only_until_the_lift')], "a smoke pool row is not stamped (S2)"),
    # ---- the lift turn (ruling 1 of 17 Nov): the pooled mean renders in its full-episode start (pool_start_rows)
    ('d01', RD, "        calls, ref = [(n, dict(kw)) for n, kw in shot['skin']], shot['ref']",
     "        calls, ref = [], shot['ref']",
     [(SS, 'CharacterPath.test_pool_start_rows'), (SS, 'CharacterPath.test_pool_mean_screening_shots')],
     "a pool shot's start draws its skin instead of the shot's texture and tone"),
    ('d02', RD, "    rows, _rec = EP.start_calls(POOL_START_SEED, f'r3a_pool_mean/{ref}', calls, built=built)",
     "    rows, _rec = EP.start_calls(POOL_START_SEED, f'r3a_pool_mean/{ref}', calls, built=('face', 'skin'))",
     [(SS, 'CharacterPath.test_pool_start_rows')], "the pool start ignores the session's built parts (no env rig)"),
    ('d03', RD, "    rows, _rec = EP.start_calls(POOL_START_SEED, f'r3a_pool_mean/{ref}', calls, built=built)\n"
                "    return [{'name': n, 'args': dict(kw)} for n, kw in rows]",
     "    rows, _rec = EP.start_calls(POOL_START_SEED, f'r3a_pool_mean/{ref}', calls, built=built)\n"
     "    return [{'name': n, 'args': dict(kw)} for n, kw in rows if not n.startswith('env.')]",
     [(SS, 'CharacterPath.test_pool_start_rows')], 'the pool start drops the env start rig'),
    ('d04', RD, "            s.cell('pool mean start', [(r['name'], r['args']) for r in starts[0]])",
     "            pass", [(SS, 'CharacterPath.test_pool_mean_screening_shots')],
     'the pooled mean renders without its start cell'),
    ('d05', RD, "            s.cell('pool mean start', [(r['name'], r['args']) for r in starts[0]])",
     "            s.cell('pool mean start', [(r['name'], r['args']) for r in starts[0][:2]])",
     [(SS, 'CharacterPath.test_pool_mean_screening_shots')], "the start cell sends only the first shot's skin rows"),
    ('d06', RD, "                if st[:k] != pool_skin_rows(sh) or st[k:] != others:",
     "                if st[:k] != pool_skin_rows(sh):",
     [(SS, 'CharacterPath.test_pool_start_rows_checked')], "a shot whose other start rows differ is rendered"),
    ('d07', RD, "            s.cell('pool mean start', [(r['name'], r['args']) for r in st])",
     "            pass", [(SS, 'CharacterPath.test_a_smoke_only_until_the_lift')],
     'the topo pooled mean renders without the env start'),
    ('d08', RD, "    if not (isinstance(built, list) and set(CHARACTER_PARTS) <= set(built)):",
     "    if not isinstance(built, list):",
     [(SS, 'ScreenPool.test_smoke_and_topo_folders')], 'a folder that built no skin or eyes reaches the pool screen'),
    ('d09', RD, "    built = tuple(b for b in built if b != 'camera')",
     "    built = R3A_BUILT_STANDIN = ('face', 'skin')",
     [(SS, 'ScreenPool.test_the_pool_row')], "screen_pool's start rows are not of the folder's built parts"),
    ('d10', RD, "        if r.get('env_status') != POOL_ENV_STATUS or \\", "        if False or \\",
     [(SS, 'ScreenPool.test_refusals')], 'a pool row of another env status is screened'),
    ('d11', RD, "          'pool_start': {'function': 'scene_server/episode.start_calls', 'seed': POOL_START_SEED,",
     "          'pool_start': {'function': 'scene_server/episode.start_calls', 'seed': 1,",
     [(SS, 'ScreenInput.test_run_stamps_smoke')], 'the render manifest names another start seed'),
    ('d12', RD, "                'env_class': None, 'env_source': 'episode start environment', 'env_status': "
                "POOL_ENV_STATUS,", "                'env_class': None, 'env_source': 'episode start environment', "
                                   "'env_status': 'default',",
     [(SS, 'CharacterPath.test_pool_mean_screening_shots'), (SS, 'ScreenPool.test_the_pool_row')],
     "a pool row's env status is not the start's"),
    # ---- P24c's two items: release_target's refs keep image_sha256; meta.block in release and small_start
    ('c01', TG, "RELEASE_REF_KEYS = ('image_id', 'view', 'size', 'file', 'shot', 'image_sha256')",
     "RELEASE_REF_KEYS = ('image_id', 'view', 'size', 'file', 'shot')",
     [(PB, 'R3aReleaseLedger.test_release_needs_ledger_and_gate'), (SS, 'TableWrite.test_write_and_read')],
     "release_target drops image_sha256 from its refs"),
    ('c02', TG, "            'refs': [{k2: r[k2] for k2 in RELEASE_REF_KEYS} for r in refs]}",
     "            'refs': [dict(r) for r in refs]}",
     [(PB, 'R3aReleaseLedger.test_release_needs_ledger_and_gate')], "release_target passes every ref key through"),
    ('c03', TG, "            'meta': M.meta(person_id=rec['person_id'], block=rec['block'],\n",
     "            'meta': M.meta(person_id=rec['person_id'],\n",
     [(PB, 'R3aReleaseLedger.test_release_needs_ledger_and_gate'), (SS, 'TableWrite.test_write_and_read')],
     "release_target's meta has no block"),
    ('c04', TG, "           'meta': M.meta(person_id=pid, block=rec['block'], face_state_sha256=sha, recipe_sha256=rsha,",
     "           'meta': M.meta(person_id=pid, face_state_sha256=sha, recipe_sha256=rsha,",
     [(SS, 'SmallStart.test_returns_the_start')], "small_start's meta has no block"),
    ('c05', TG, "            'meta': M.meta(person_id=rec['person_id'], block=rec['block'],\n",
     "            'meta': M.meta(person_id=rec['person_id'], block=rec['person_id'],\n",
     [(PB, 'R3aReleaseLedger.test_release_needs_ledger_and_gate'), (SS, 'TableWrite.test_write_and_read')],
     "release_target's meta.block is not the block id"),
]

LINE = re.compile(r'^(test_\w+) \(__main__\.(\w+)\.\1\)(?:\n[^\n]*?)? \.\.\. (ok|FAIL|ERROR|skipped.*)$', re.M)


def _guards():
    """P26b's harness guards (r3a_g14_mutants.py: root_problem, tree_hash, check_tree, target_ok), one definition for
    both harnesses (shared rules addendum 1 item 4; the coordinator's 17 Nov ruling, in Patch B)."""
    spec = importlib.util.spec_from_file_location('r3a_target_mutants_guards', os.path.join(HERE, 'r3a_g14_mutants.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GD = _guards()


def make_copy(dst):
    os.makedirs(dst)
    for n in os.listdir(ROOT):
        if n == 'runner' or n.startswith('.'):
            continue
        os.symlink(os.path.join(ROOT, n), os.path.join(dst, n))
    shutil.copytree(RUNNER, os.path.join(dst, 'runner'), ignore=shutil.ignore_patterns('__pycache__'))


def mutate(dst, file, old, new):
    if not GD.target_ok(file):
        raise SystemExit(f'{file}: mutants change runner/ files only (the rest of a copy is linked to this tree)')
    path = os.path.join(dst, file)
    with open(path) as fh:
        src = fh.read()
    n = src.count(old)
    if n != 1:
        raise SystemExit(f'{file}: the mutant text occurs {n} times, not once: {old[:60]!r}')
    out = src.replace(old, new)
    try:                                   # in memory, no .pyc: a mutant that does not parse tests nothing (v2's f11)
        compile(out, path, 'exec', dont_inherit=True)
    except SyntaxError as e:
        raise SystemExit(f'{file}: the mutant does not compile (line {e.lineno}): {old[:60]!r}')
    with open(path, 'w') as fh:
        fh.write(out)


def run(dst, test, timeout, classes=()):
    env = {k: v for k, v in os.environ.items() if k not in BLAS_VARS}      # the plain brief environment (SHOULD 3)
    env.update(RUNNER_TEST_TMP=dst + '_tmp', PYTHONDONTWRITEBYTECODE='1')
    try:
        p = subprocess.run([sys.executable, '-I', '-B', '-W', 'ignore', os.path.join(dst, test), '-v', *classes],
                           cwd=dst,
                           env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {}, 'timeout'
    return {f'{c}.{t}': s.split()[0] for t, c, s in LINE.findall(p.stderr)}, p.stderr


def n_defs(test):
    with open(os.path.join(ROOT, test)) as fh:
        return len(re.findall(r'^    def test_\w+\(self', fh.read(), re.M))


def main(argv=None):
    ap = argparse.ArgumentParser(prog='r3a_target_mutants.py')
    ap.add_argument('--work', required=True)
    ap.add_argument('--only', default='')
    ap.add_argument('--json')
    ap.add_argument('--timeout', type=float, default=600.0)
    a = ap.parse_args(argv)
    why = GD.root_problem(ROOT)
    if why:
        raise SystemExit(why)
    work = os.path.realpath(a.work)
    if work == os.path.realpath(ROOT) or work.startswith(os.path.realpath(ROOT) + os.sep):
        raise SystemExit('--work must lie outside the repository')
    os.makedirs(work, exist_ok=True)
    base = tempfile.mkdtemp(prefix='r3a_target_mut_', dir=work)
    only = {x for x in a.only.split(',') if x}
    ids = [m[0] for m in MUTANTS]
    if len(set(ids)) != len(ids):
        raise SystemExit(f'mutant ids listed twice: {sorted({i for i in ids if ids.count(i) > 1})}')
    if only - set(ids):
        raise SystemExit(f'--only names no mutant: {sorted(only - set(ids))}')
    todo = [m for m in MUTANTS if not only or m[0] in only]
    bad = [m[0] for m in todo if not GD.target_ok(m[1])]
    if bad:
        raise SystemExit(f'mutants whose target is not a runner/ file (refused before any run): {bad}')
    before = GD.tree_hash(ROOT)
    rows, baseline = [], {}
    try:
        clean = os.path.join(base, 'clean')
        make_copy(clean)
        for test in sorted({t for m in todo for t, _ in m[4]}):
            res, err = run(clean, test, a.timeout)
            bad = sorted(k for k, v in res.items() if v != 'ok')
            if len(res) != n_defs(test) or bad:
                raise SystemExit(f'the unmutated copy: {test}: {len(res)} of {n_defs(test)} tests read, not ok: '
                                 f'{bad}\n{err[-3000:]}')
            baseline[test] = res
        GD.check_tree(ROOT, before, 'after the baseline')
        for mid, file, old, new, kills, what in todo:
            missing = [k for t, k in kills if k not in baseline[t]]
            if missing:
                raise SystemExit(f'{mid}: killing tests {missing} are not in their test files')
            d = os.path.join(base, mid)
            make_copy(d)
            mutate(d, file, old, new)
            st = {}
            for test in sorted({t for t, _ in kills}):
                got, _err = run(d, test, a.timeout, sorted({k.split('.')[0] for t, k in kills if t == test}))
                for t, k in kills:
                    if t == test:
                        st[f'{NAME[t]}:{k}'] = got.get(k, 'missing')
            v = ('killed (assertion)' if 'FAIL' in st.values() else
                 'killed (error only)' if 'ERROR' in st.values() else 'SURVIVED')
            rows.append({'id': mid, 'file': file, 'what': what, 'tests': st, 'verdict': v})
            print(f'{mid} {v:20s} {what}', flush=True)
            shutil.rmtree(d)
            shutil.rmtree(d + '_tmp', ignore_errors=True)
            GD.check_tree(ROOT, before, f'after {mid}')
    finally:
        shutil.rmtree(base)
    n = sum(r['verdict'] == 'killed (assertion)' for r in rows)
    summary = {'mutants': len(rows), 'killed_by_assertion': n,
               'killed_by_error_only': sum(r['verdict'] == 'killed (error only)' for r in rows),
               'survived': [r['id'] for r in rows if r['verdict'] == 'SURVIVED'],
               'baseline_tests': {NAME[t]: len(r) for t, r in baseline.items()},
               'links_into': os.path.realpath(ROOT), 'linked_files_unchanged': len(before)}
    print(json.dumps(summary))
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump({'summary': summary, 'rows': rows}, fh, indent=1)
    return 0 if n == len(rows) else 1


if __name__ == '__main__':
    sys.exit(main())
