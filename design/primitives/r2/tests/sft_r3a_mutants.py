"""R2i-a's mutant harness: each mutant of r2/sft_r3a.py or r2/loss_labels_r3a.py (and of L2a's
r2/sft_checks_r3a.py _export_real, whose dry= this patch ties to L2a's profile: ruling (A)) must be killed by an
assertion of a test named for it in r2/tests/test_sft_r3a.py.

    CHARGEN_TEST_TMP=<D: folder> R2_TEST_TMP=<ext4 folder> nice -n 19 ~/venvs/chargen-model/bin/python -I -B \\
        design/primitives/r2/tests/sft_r3a_mutants.py --work <ext4 scratch outside the worktree> [--only ID,ID]
        [--json OUT]

Rules (the 15 Nov mutation-harness lesson, as P24a's m4_runner_mutate): every mutant runs in fresh processes (the
test file with --one, one killing test at a time, until one fails); only a FAIL (an assertion) counts as a kill, an
ERROR is recorded as a crash and does not; the mutated file is restored byte-exact after each mutant (sha256 checked),
and r2/ must hold exactly the files it held before (no leftovers); a backup of the file sits in --work while a mutant
is applied, and a harness that finds a backup left over refuses to start until it is restored. Before any mutant,
the unmutated killing tests must all pass.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R2 = os.path.dirname(HERE)
TEST = os.path.join(HERE, 'test_sft_r3a.py')
W, M, X = 'sft_r3a.py', 'loss_labels_r3a.py', 'sft_checks_r3a.py'   # X: L2a's, _export_real only (ruling (A))
B = 'TestBuild.'

# (id, file, old, new, killing tests, what the mutant breaks)
MUTANTS = [
    ('l01', M, "    out = [({'role': 'system', 'content': system_text}, False)]",
     "    out = [({'role': 'system', 'content': R.SYSTEM['code']}, False)]",
     ['TestLossFork.test_the_mask_holds_on_every_fixture'], "the mask renders R2's cheat sheet, not R3a's text (F1)"),
    ('l02', M, "for c in t['calls']])}, role == 'assistant'))", "for c in t['calls']])}, True))",
     ['TestLossFork.test_the_mask_holds_on_every_fixture'], 'assistant_context turns carry loss'),
    ('l03', M, "        out.append(('assistant', 'solver' if t['role'] == 'assistant' else 'context'))",
     "        out.append(('assistant', 'solver'))",
     ['TestLossFork.test_the_mask_holds_on_every_fixture', 'TestLossFork.test_red_loss_on_each_masked_kind_is_caught'],
     'the checker reads assistant_context as a solver turn'),
    ('l04', M, "    return R.local_tokens([m for m, _ in train_messages_r3a(rec, system_text)], add_generation_prompt=False)",
     "    return R.local_tokens([m for m, _ in train_messages_r3a(rec, system_text)], add_generation_prompt=True)",
     ['TestLossFork.test_the_mask_holds_on_every_fixture'], 'the C13 count adds a generation prompt'),
    ('l05', M, "    if hashlib.sha256(data).hexdigest() != sysd['sha256']:", "    if False:",
     ['TestLossFork.test_record_tokens_reads_the_records_own_system_text'], "a system text of another sha is counted"),
    ('l06', M, "            if any(x != IGNORE for x in seg_lab):", "            if False:",
     ['TestLossFork.test_red_loss_on_each_masked_kind_is_caught'], 'loss on an image passes the checker'),
    ('l07', M, "    if msgs[0]['content'] != system_text:\n        return ['the system message is not the pinned system text']",
     "    if False:\n        return ['the system message is not the pinned system text']",
     ['TestLossFork.test_red_loss_on_each_masked_kind_is_caught'], 'the checker takes ids made under another system text'),
    ('w01', W, "        if not isinstance(t, dict) or t.get('role') != 'assistant':",
     "        if not isinstance(t, dict) or t.get('role') == 'user':",
     ['TestKeepRules.test_clean_records_pass'], 'rule (a) refuses a failed assistant_context cell'),
    ('w02', W, "            if not (isinstance(res, dict) and res.get('ok') is True):", "            if not isinstance(res, dict):",
     ['TestKeepRules.test_each_rule'], 'rule (a) passes a failed loss-turn cell'),
    ('w03', W, "    for k in ('submitted', 'same', 'rebuild_ok'):", "    for k in ('submitted', 'rebuild_ok'):",
     ['TestKeepRules.test_each_rule'], 'rule (b) passes same=False'),
    ('w04', W, "    if r.get('rebuild') is not None and not _rebuild_equal(r['rebuild']):",
     "    if False:", ['TestKeepRules.test_each_rule'], "rule (b) ignores P25's rebuild block"),
    ('w05', W, "('c', lambda r: export_problem(r, dry)),\n                     ('e', length_problem)):",
     "('e', length_problem)):",
     ['TestKeepRules.test_each_rule'], 'rule (c) is not checked'),
    ('w06', W, "    return None if n <= TOKEN_BOUND else", "    return None if n < TOKEN_BOUND else",
     ['TestKeepRules.test_each_rule'], 'the C13 bound is < 16,000, not <='),
    ('w07', W, "            why = f'the check raised {type(e).__name__}'", "            why = None",
     ['TestKeepRules.test_a_check_that_raises_is_a_problem'], 'a check that raises passes the record'),
    ('w08', W, "    if mode == 'r3a' and mix != MIX:", "    if False:",
     [B + 'test_short_mix_and_curation'], 'a short mix is built (padding by omission)'),
    ('w09', W, "        if marks:\n            return f'a dry marker", "        if False:\n            return f'a dry marker",
     [B + 'test_production_refuses_each_dry_marker'], 'production takes dry records'),
    ('w10', W, "        if sorted(marks) != ['block', 'dry_run', 'run_id']:",
     "        if not marks:", [B + 'test_dry_build_needs_every_marker'],
     'a dry build takes a record with one dry marker'),
    ('w11', W, "        if block != blocks['r3a']:", "        if False:",
     [B + 'test_production_needs_the_trn_block'], "production takes another r3a_trn block than the train split's"),
    ('w12', W, "    if outcome_kept != admitted_tasks:", "    if False:",
     [B + 'test_outcome_says_void_for_an_admitted_task'], 'an outcome log that hides an admit is accepted'),
    ('w13', W, "    if recount:", "    if False:", [B + 'test_recount_and_people_limits'],
     'a record that recounts to another n_tokens is kept'),
    ('w14', W, "        if per_person[pid][kind] > 1:", "        if False:", [B + 'test_recount_and_people_limits'],
     'a person gives two records of one kind'),
    ('w15', W, "    if 'refused' in rep or drops or len(views) != len(chosen) or rep.get('line_sha256') != chosen:",
     "    if 'refused' in rep:", [B + 'test_gate_refusal', B + 'test_the_admit_must_be_the_records'],
     "export_file's dropped records are tolerated"),
    ('w16', W, "    sft_sha = write_new(sft_path, b''.join(lines[s][0] + b'\\n' for s in chosen))",
     "    sft_sha = write_new(sft_path, b''.join(json.dumps(lines[s][1], sort_keys=True).encode() + b'\\n' "
     "for s in chosen))", [B + 'test_a_production_build'], 'the sft lines are re-serialized'),
    ('w17', W, "    if seen:\n        raise BuildRefused(f\"{seen} kept small", "    if False:\n        raise "
     "BuildRefused(f\"{seen} kept small", [B + 'test_the_test_list'],
     "a kept small train row may show a test row's prompt_key (TESTP, both modes)"),
    ('w18', W, "    if fmt != 'JPEG' or (strict and got != list(size or [])):", "    if fmt != 'JPEG':",
     [B + 'test_image_size_and_link'], 'an image of another size than stated is copied'),
    ('w19', W, "    if sha256_bytes(b) != sha:\n        raise BuildRefused(f'image {sha[:12]}: the file does not hash",
     "    if False:\n        raise BuildRefused(f'image {sha[:12]}: the file does not hash", [B + 'test_images'],
     'an image whose bytes do not hash to its name is copied'),
    ('w20', W, "    if os.path.islink(p) or not os.path.isfile(p):", "    if not os.path.isfile(p):",
     [B + 'test_image_size_and_link'], 'an image symlink is followed'),
    ('w21', W, "        if probs:\n            raise BuildRefused(f'the loss mask fails",
     "        if False:\n            raise BuildRefused(f'the loss mask fails", [B + 'test_a_mask_failure_stops_the_build'],
     'the mask check over the written lines is skipped'),
    ('w22', W, "    if not under_d(root):", "    if False:", [B + 'test_root_off_d'], 'a dataset root off D: is used'),
    ('w23', W, "    return sorted(ids, key=lambda i: (0 if kind[i] == 'full' else 1, pos[i]))", "    return list(ids)",
     [B + 'test_a_production_build'], 'the lines are not full first (ruling 9)'),
    ('w24', W, "    if pins_file is not None and mode != 'dry':", "    if False:", [B + 'test_dry_build'],
     'production takes a provisional pins file'),
    ('w25', W, "    if not (isinstance(view, dict) and set(view) <= set(EX.TRAIN_FIELDS['record'])):",
     "    if not isinstance(view, dict):", ['TestTrainLine.test_train_line'], 'a train line may carry meta'),
    ('w26', W, "    return json.dumps(view, allow_nan=False) + '\\n'", "    return json.dumps(view) + '\\n'",
     ['TestTrainLine.test_train_line'], 'a train line may carry NaN'),
    ('w27', W, "        manifest['not_for_training'] = True", "        pass", [B + 'test_dry_build'],
     "the dry manifest does not say not_for_training"),
    ('w28', W, "        if a.get('task_id') != r.get('task_id') or a.get('image_sha256') != ff.get('sha256'):",
     "        if False:", [B + 'test_the_admit_must_be_the_records'], "an admit of another render passes the record"),
    ('w29', W, "            gates[key].check('submitted', subject)", "            pass",
     [B + 'test_gate_refusal'], 'the keep-time gate is not asked'),
    ('w30', W, "        if offered != n:", "        if offered is None:", [B + 'test_recount_and_people_limits'],
     'a recount that differs is not caught'),
    ('w31', W, "    if isinstance(meta, dict) and meta.get('block') == dev_block:",
     "    if isinstance(meta, dict) and meta.get('block') == 'r3a_dev':", [B + 'test_block_ids_in_both_directions'],
     'the dry block marker compares meta.block with the kind (P26b\'s finding)'),
    ('w32', W, "    if not isinstance(b, dict) or b.get('kind') != KIND_OF[mode]:", "    if not isinstance(b, dict):",
     [B + 'test_the_kind_comes_from_the_ledger'], 'the ledger kind is not checked'),
    ('w33', W, "    if b.get('block') != meta.get('block'):", "    if False:",
     [B + 'test_the_kind_comes_from_the_ledger'], "meta.block need not be the person's ledger block"),
    ('w34', W, "        if len(got) != 1:", "        if False:", [B + 'test_split_blocks_come_from_r2g'],
     'SPLITS and FULL_SPLITS may disagree'),
    ('w35', W, "    if out['r3a'] == out['dry']:", "    if False:", [B + 'test_split_blocks_come_from_r2g'],
     'the train and dev splits may share a block'),
    ('w36', W, "        if not (isinstance(block, str) and block) or kind != KIND_OF[mode]:",
     "        if not (isinstance(block, str) and block):", [B + 'test_split_blocks_come_from_r2g'],
     "R2g-a's kind of the split is not checked"),
    ('w37', W, "        if block == blocks['r3a']:", "        if False:", [B + 'test_block_ids_in_both_directions'],
     "a dry build does not name the train block ID it refuses"),
    ('w38', W, "    marks = dry_markers(rec, blocks['dry'])", "    marks = dry_markers(rec, blocks['r3a'])",
     [B + 'test_block_ids_in_both_directions', B + 'test_dry_build'], 'the dry block marker reads the train block'),
    ('w39', W, "    if select_kept is not theirs:", "    if False:", [B + 'test_only_r2gs_select_kept'],
     "a build takes a select_kept other than R2g-a's"),
    ('w40', W, "    if 'runs' in kept:", "    if False:", [B + 'test_the_kept_manifest_form'],
     "a kept manifest with a 'runs' block is read"),
    ('w41', W, "    if missing:\n        raise BuildRefused(f'the kept manifest lacks",
     "    if False:\n        raise BuildRefused(f'the kept manifest lacks", [B + 'test_the_kept_manifest_form'],
     'a kept manifest that lacks a key is read'),
    ('w42', W, "    if set(rows) != set(admits):", "    if False:", [B + 'test_the_kept_manifest_form'],
     'records and admitted may name other records'),
    ('w43', W, "        if (r['task_id'], r['front_sha256'], r['n_tokens']) != (a.get('task_id'), a.get('image_sha256'),",
     "        if (r['task_id'], r['front_sha256'], kept['offered'].get(s)) != (a.get('task_id'), a.get('image_sha256'),",
     [B + 'test_the_kept_manifest_form'], "a records row's n_tokens need not be the offered count"),
    ('w44', W, "    if c.get('kept') != len(admits):", "    if False:", [B + 'test_the_kept_manifest_form'],
     'counts.kept need not be the number of admits'),
    ('w46', W, "    if c.get('offered') != len(kept['offered']):", "    if False:", [B + 'test_the_kept_manifest_form'],
     'counts.offered need not be len(offered) (ruled 17 Nov)'),
    ('w47', W, "    if sha256_bytes(data) != sha256:\n        raise BuildRefused(\"outcome_log.jsonl is not at",
     "    if False:\n        raise BuildRefused(\"outcome_log.jsonl is not at", [B + 'test_build_from_root'],
     "an outcome log that is not at the manifest's outcome_log_sha256 is read (ruled 17 Nov)"),
    ('w48', W, "    if set(outcomes) != set(ids_all):", "    if False:", [B + 'test_outcomes_are_one_per_item'],
     'outcomes that miss a task-list item are taken'),
    ('w49', W, "    if sha256_bytes(data) != plan_sha256:", "    if False:", [B + 'test_build_from_root'],
     "a plan.json that is not at the manifest's plan_sha256 is read"),
    # TESTP and the pins file's sha256
    ('w50', W, "        if mode == 'r3a':\n            raise BuildRefused(\"an r3a build needs",
     "        if False:\n            raise BuildRefused(\"an r3a build needs", [B + 'test_the_test_list'],
     'an r3a build without a test list goes on'),
    ('w51', W, "        if f[1] != 'small' or f[6] != 'test':", "        if f[1] != 'small':", [B + 'test_the_test_list'],
     "a test list of another split's rows is taken"),
    ('w52', W, "    if not rows:\n        raise BuildRefused('the test list is empty",
     "    if False:\n        raise BuildRefused('the test list is empty", [B + 'test_the_test_list'],
     'an empty test list is taken'),
    ('w53', W, "    if sha256_bytes(raw) != pin['sha256']:", "    if False:",
     [B + 'test_the_test_list', B + 'test_build_from_root'], 'a pinned list that is not at its sha256 is read'),
    ('w54', W, "        'pins_provisional': pins_sha is not None, 'pins_file_sha256': rep['pins_sha256'],",
     "        'pins_provisional': pins_sha is not None, 'pins_file_sha256': None,",
     [B + 'test_dry_build', B + 'test_a_production_build'], "the manifest does not record the pins file's sha256"),
    ('w55', W, "    test_list = plan_test if plan_test is not None else given", "    test_list = given",
     [B + 'test_build_from_root'], "plan.json's test_list pin is not read"),
    ('w56', W, "    if plan_test is not None and given is not None and given != plan_test:", "    if False:",
     [B + 'test_build_from_root'], "a caller's test list other than plan.json's is taken"),
    ('w57', W, "    if pins_sha is not None and sha256_bytes(_regular(EX.R3A_PINS_FILE, 'the pins file')) != pins_sha:",
     "    if False:", [B + 'test_dry_build'], 'a pins file changed during the build is not caught'),
    ('w58', W, "    return sum(any(p in x for p in long_tests for x in user_texts(v)) for v in views)", "    return 0",
     [B + 'test_the_test_list'], "'contained' is not counted"),
    # the fix round of 17 Nov (the exporter's N2 and N4 in the writer)
    ('w59', W, "('c', lambda r: export_problem(r, dry))", "('c', export_problem)",
     ['TestKeepRules.test_the_dry_flag', B + 'test_dry_build'], 'keep_problems drops its dry flag'),
    ('w60', W, "    _, _, prob = EX.r3a_record_problem(rec, r, pins, dry=dry is True)",
     "    _, _, prob = EX.r3a_record_problem(rec, r, pins)", ['TestKeepRules.test_the_dry_flag'],
     "export_problem checks every record as production"),
    ('w61', W, "        probs = keep_problems(rec, dry=mode == 'dry')", "        probs = keep_problems(rec)",
     [B + 'test_dry_build'], "the build re-checks dry records as production"),
    ('w62', W, "mode='r3a', dry=mode == 'dry')\n    drops", "mode='r3a')\n    drops", [B + 'test_dry_build'],
     "the dry build's first export is production"),
    ('w63', W, "                                  dry=mode == 'dry')", "                                  dry=False)",
     [B + 'test_dry_build'], "the dry build's second export is production"),
    ('w64', W, "    if rep2.get('pins_sha256') != rep.get('pins_sha256') or (pins_sha is not None",
     "    if False and (pins_sha is not None", [B + 'test_dry_build'],
     "the exports' pins sha256 is not bound to the build's pins file (N2)"),
    ('w65', W, "    if rep2.get('pins_sha256') != rep.get('pins_sha256') or (pins_sha is not None\n"
     "                                                              and rep.get('pins_sha256') != pins_sha):",
     "    if rep2.get('pins_sha256') != rep.get('pins_sha256'):", [B + 'test_dry_build'],
     "the exports' pins sha256 need not be the build's pins file's"),
    ('w66', W, "        if _regular(beside, 'r3a_markers.py beside the pins file') != _regular(",
     "        if False and _regular(beside, 'r3a_markers.py beside the pins file') != _regular(",
     [B + 'test_dry_build'],
     "another r3a_markers.py beside the provisional pins is taken"),
    # ruling (A) of 17 Nov: L2a's _export_real passes dry= by its profile (r2/sft_checks_r3a.py, in this patch)
    ('w67', X, "    dry = profile is not None and is_dry(profile)\n", "    dry = True\n",
     [B + 'test_l2a_exports_by_its_profile'], "L2a's export passes dry=True in production"),
    ('w68', X, "    dry = profile is not None and is_dry(profile)\n", "    dry = pins_file is not None\n",
     [B + 'test_l2a_exports_by_its_profile'], "a swapped pins file unlocks dry records in L2a's export"),
    # the 17 Nov review's mutants (m07 was void: equivalent by construction), with the tests that now kill them
    ('m01', W, "    if any(len(by_task.get(t, [])) != 1 for t in ids):",
     "    if any(len(by_task.get(t, [])) < 1 for t in ids):", [B + 'test_two_admitted_records_of_one_task'],
     'two admitted records of one task: the first is taken silently'),
    ('m02', W, "    if fmt != 'JPEG' or (strict and got != list(size or [])):",
     "    if (strict and got != list(size or [])):", [B + 'test_a_non_jpeg_image_refuses'],
     'an image that is not a JPEG is copied'),
    ('m03', W, "        elif text != system_text:", "        elif False:", [B + 'test_one_system_text_per_build'],
     'kept records under two system texts; the mask uses the first'),
    ('m04', W, "    seen = sum(k in test_keys for k in prompt_keys(small_kept)) if test_keys else 0",
     "    seen = sum(k in test_keys for k in prompt_keys(small_kept[:1])) if test_keys else 0",
     [B + 'test_the_test_list'], 'TESTP compares only the first kept small row'),
    ('m05', W, "    if not n:\n        return 'failed_turn: no loss turn'", "    if False:\n        return 'x'",
     ['TestKeepRules.test_no_loss_turn_fails_rule_a'], 'rule (a) passes a record with no loss turn'),
    ('m06', W, "        if not (isinstance(tid, str) and isinstance(row.get('outcome'), str)) or tid in out:",
     "        if not (isinstance(tid, str) and isinstance(row.get('outcome'), str)):",
     [B + 'test_a_repeated_task_in_the_outcome_log_refuses'],
     'an outcome log naming a task twice is read (the last outcome wins)'),
    ('m08', W, "    finally:\n        EX.R3A_PINS_FILE = old_pins", "    finally:\n        pass",
     [B + 'test_a_dry_build_restores_the_pins_file'],
     'a dry build leaves the provisional pins file in place for the process'),
    ('m09', W, "    if mode == 'r3a':\n        probs = commit_problems(commit)",
     "    if False:\n        probs = commit_problems(commit)", [B + 'test_a_production_build_runs_the_commit_check'],
     'a production build never runs the commit check (ruling 11)'),
    ('m11', W, "        run_dir = lines[s][2]\n", "        run_dir = os.path.join(real_root, sorted(log)[0])\n",
     [B + 'test_images_come_from_the_records_own_run'],
     "images are read from the first run folder, not the record's own (retargeted: the review's anchor bound a "
     "variable the rules loop never used, now removed)"),
    ('m12', W, "    if not log or any(r.get('out_root') != real_root for r in log.values()):",
     "    if not log:", [B + 'test_a_run_log_row_must_name_the_root_itself'],
     'F2: a run-log row whose out_root is a parent of the dataset root is taken'),
    # the fix round's own guards (17 Nov review S1, N1, N2, N3, N7)
    ('w69', W, "        if key not in r or r[key] != getattr(pins, pin, None):", "        if key not in r:",
     [B + 'test_the_records_pins_are_the_builds'], "S1: a record written under other pins is built"),
    ('w70', W, "    partial = os.path.join(out, FILES['train'] + PARTIAL)",
     "    partial = os.path.join(out, FILES['train'])",
     [B + 'test_a_mask_failure_stops_the_build'], 'N1: train.jsonl is written under its own name before the checks'),
    ('w71', W, "                if shas[h] != list(size or []):", "                if False:",
     [B + 'test_one_image_has_one_size'], 'N2: a second size for one image sha is taken'),
    ('w72', W, "                if (rec.get('provenance') or {}).get('run_id') != run_id:", "                if False:",
     [B + 'test_a_line_is_in_its_own_run_folder'], 'N3: a line found in another run folder is taken'),
    ('w73', W, "        if os.path.islink(p):\n            raise BuildRefused(f'{os.path.relpath(p, root)}",
     "        if False:\n            raise BuildRefused(f'{os.path.relpath(p, root)}",
     [B + 'test_a_symlinked_sft_folder_refuses'], 'N7: a symlinked <root>/sft is followed'),
    # commit_problems (ruling 11), killed by the self-contained TestCommitCheck (18 Nov fix: own throwaway repo)
    ('w74', W, "        if os.path.islink(path) or not os.path.isfile(path):\n"
     "            probs.append(f'{rel} is missing",
     "        if not os.path.isfile(path):\n            probs.append(f'{rel} is missing",
     ['TestCommitCheck.test_against_head'], 'commit check: a symlinked code file is followed'),
    ('w75', W, "f'{commit}:{rel}'", "f':{rel}'", ['TestCommitCheck.test_against_head'],
     'commit check: compares with the index, not the commit of record'),
    ('w76', W, "        if p.returncode != 0 or p.stdout.strip() != here:",
     "        if p.returncode == 0 and p.stdout.strip() != here:", ['TestCommitCheck.test_against_head'],
     'commit check: an unknown commit passes'),
    ('w77', W, "    if not (isinstance(commit, str) and COMMIT.fullmatch(commit)):",
     "    if not isinstance(commit, str):", ['TestCommitCheck.test_against_head'],
     'commit check: a commit that is not 40 hex digits is not named as such'),
]


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def listing():
    return sorted(os.path.relpath(os.path.join(dp, f), R2) for dp, dns, fns in os.walk(R2)
                  for f in fns if '__pycache__' not in dp)


def run_test(name, timeout):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    p = subprocess.run([sys.executable, '-I', '-B', TEST, '--one', name], env=env, capture_output=True, text=True,
                       timeout=timeout)
    out = p.stdout + p.stderr
    if p.returncode == 0:
        return 'ok', ''
    line = next((ln for ln in out.splitlines() if ln.rstrip().endswith((' ... FAIL', ' ... ERROR'))), '')
    if line.rstrip().endswith('FAIL'):
        return 'FAIL', out[-600:]
    return 'ERROR', out[-600:]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--only', default='')
    ap.add_argument('--json', default=None)
    ap.add_argument('--timeout', type=float, default=900.0)
    a = ap.parse_args(argv)
    work = os.path.realpath(a.work)
    if work.startswith(os.path.dirname(os.path.dirname(os.path.dirname(R2))) + os.sep):
        raise SystemExit('--work lies inside the worktree')
    bdir = os.path.join(work, 'backup')
    if os.path.exists(bdir) and os.listdir(bdir):
        raise SystemExit(f'a backup is left in {bdir}: restore it into r2/ first, then remove it')
    os.makedirs(bdir, exist_ok=True)
    only = set(x for x in a.only.split(',') if x)
    rows = [m for m in MUTANTS if not only or m[0] in only]
    if len({m[0] for m in MUTANTS}) != len(MUTANTS):
        raise SystemExit('duplicate mutant ids')
    before = listing()
    shas = {f: sha(os.path.join(R2, f)) for f in (W, M, X)}
    stale = [m[0] for m in rows if open(os.path.join(R2, m[1]), encoding='utf-8').read().count(m[2]) != 1]
    if stale:
        raise SystemExit(f'stale mutants (old text not exactly once): {stale}')
    base = sorted({t for m in rows for t in m[4]})
    bad = [(t, run_test(t, a.timeout)[0]) for t in base]
    bad = [x for x in bad if x[1] != 'ok']
    if bad:
        raise SystemExit(f'the unmutated killing tests do not all pass: {bad}')
    res = []
    for mid, fn, old, new, tests, what in rows:
        path = os.path.join(R2, fn)
        backup = os.path.join(bdir, fn)
        shutil.copyfile(path, backup)
        src = open(path, encoding='utf-8').read()
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(src.replace(old, new, 1))
            verdicts = []
            for t in tests:
                v, tail = run_test(t, a.timeout)
                verdicts.append((t, v))
                if v == 'FAIL':
                    break
        finally:
            shutil.copyfile(backup, path)
            os.remove(backup)
        if sha(path) != shas[fn]:
            raise SystemExit(f'{mid}: {fn} was not restored byte-exact')
        if listing() != before:
            raise SystemExit(f'{mid}: r2/ holds other files after the mutant: '
                             f'{sorted(set(listing()) ^ set(before))[:5]}')
        killed = any(v == 'FAIL' for _, v in verdicts)
        res.append({'id': mid, 'file': fn, 'what': what, 'killed': killed, 'verdicts': verdicts})
        print(f'{mid} {"KILLED" if killed else "SURVIVED"} {verdicts}', flush=True)
    out = {'mutants': len(res), 'killed': sum(r['killed'] for r in res),
           'survivors': [r['id'] for r in res if not r['killed']], 'rows': res}
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ('mutants', 'killed', 'survivors')}))
    return 0 if not out['survivors'] else 1


if __name__ == '__main__':
    sys.exit(main())
