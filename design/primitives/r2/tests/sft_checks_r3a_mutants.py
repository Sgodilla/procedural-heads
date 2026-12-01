"""Mutation check of L2a's tests (package L2a): each mutant removes or weakens one rule of
r2/sft_checks_r3a.py, and test_sft_checks_r3a must fail on it by an assertion.

Each mutant runs in a fresh child (python -I -B): the child loads r2/ as a package by path, applies its one edit to
the module's source in memory (the edit must match exactly once), executes the result as sys.modules
['r2.sft_checks_r3a'] (nothing is written to the tree), then runs the whole test module with
L2A_SKIP_PROCESSOR=1, its expected killer first. The run stops at the first assertion failure. A mutant is
  killed     a test failed by AssertionError (the only kind of kill counted);
  error      tests raised other exceptions and none failed by an assertion (not a kill);
  survived   every test passed;
  invalid    the edit did not match exactly once, or the mutated module did not load.
The control (no edit) must pass every test. Results are printed as JSON, one line per mutant, and the totals by reason.
Before every child the harness checks MemAvailable >= 12 GiB in code (waiting up to 30 min, else 'not_run'), and each
child runs at nice 19.

    L2A_TEST_TMP=/var/tmp/l2a_mut nice -n 19 PY -I -B sft_checks_r3a_mutants.py [--batch K/N] [--only NAME,...]
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
R2 = os.path.dirname(HERE)
TARGET = os.path.join(R2, 'sft_checks_r3a.py')

# (name, the test expected to kill it, old text, new text)
MUTANTS = (
    # C0 code
    ('code_inputs_mode', 'test_production_refuses_snapshot_inputs',
     "if prod and self.D.inputs_mode != 'dev':", 'if False:'),
    ('code_dirty_files', 'test_production_refuses_a_file_that_differs_from_the_commit',
     '            for rel in dirty:\n                r.bad(', '            for rel in []:\n                r.bad('),
    ('code_manifest_commit', 'test_production_refuses_a_manifest_of_another_commit',
     "if self.B is not None and get(self.B.manifest, 'commit') != self.commit:", 'if False:'),
    # C1 files
    ('files_dry_stamps', 'test_fault_files_not_for_training',
     '            if stamps:\n', '            if False:\n'),
    ('files_plan_provisional', 'test_fault_files_plan_provisional',
     "if any(isinstance(v, dict) and v.get('provisional') for v in (plan.get('pins') or {}).values()):", 'if False:'),
    ('files_file_sha', 'test_fault_files_train_sha',
     "if get(mfst, 'files', k, 'sha256') != B.shas[k]:", 'if False:'),
    ('files_run_lines', 'test_fault_files_runline_differs',
     'if runs[rid] is not None and B.sft_lines[i] not in runs[rid]:', 'if False:'),
    ('files_train_line', 'test_fault_files_train_reserialized',
     "if not line.endswith(b'\\n') or line[:-1] != B.train_lines[i]:", "if not line.endswith(b'\\n'):"),
    ('files_export_refused', 'test_an_export_refusal_is_named',
     "if not isinstance(rep, dict) or rep.get('refused'):", 'if not isinstance(rep, dict):'),
    ('files_export_drops', 'test_fault_mix_gate_refuses',
     "if drops or rep.get('records') != n or len(views) != n:", 'if False:'),
    ('files_manifest_pins', 'test_fault_files_pin_differs',
     'if pins.get(k) != D.pins.get(k):', 'if False:'),
    ('files_code_sha', 'test_fault_files_code_sha',
     "            if got != sha:\n                r.bad(f\"the manifest's code sha",
     "            if False:\n                r.bad(f\"the manifest's code sha"),
    ('files_dry_unstamped', 'test_dry_manifest_unstamped',
     "                if not x.get('not_for_training'):", '                if False:'),
    # C2 provenance
    ('prov_model_pin', 'test_fault_prov_other_oracle_everywhere',
     'if not (isinstance(model, str) and model == pin == want):', 'if not isinstance(model, str):'),
    ('prov_runlog_seed', 'test_fault_prov_seed_runlog',
     "for k in ('model', 'world', 'seed'):", "for k in ('model', 'world'):"),
    ('prov_dry_flag', 'test_fault_prov_dry_run_flag',
     'if not is_dry(prof) and not_false(dry):', 'if False:'),
    ('prov_dry_flag_truthy', 'test_prod_prod_dry_run_flag_zero', '    return v is not None and v is not False',
     '    return v not in (None, False)'),
    ('prov_dry_prefix', 'test_prod_prod_dry_run_id', 'if is_dry(prof) != rid.startswith(DRY_RUN_PREFIX):',
     'if False:'),
    ('prov_dry_needs_flag', 'test_dry_needs_every_marker',
     'if is_dry(prof) and dry is not True:', 'if False:'),
    ('prov_library_view', 'test_fault_prov_library_view',
     "for k, v in (('writer_mode', 'r3a'), ('library_view', 'r3a')):", "for k, v in (('writer_mode', 'r3a'),):"),
    ('prov_groom', 'test_fault_prov_groom',
     "for key, val in (('groom_builder', GROOM_BUILDER), ('wall_basis', D.wall_basis)):",
     "for key, val in (('wall_basis', D.wall_basis),):"),
    ('prov_claims', 'test_fault_prov_claim_string',
     "if t and sha256_bytes(t.encode('utf-8')) in claims:", 'if False:'),
    ('prov_check_record', 'test_fault_prov_evidence_kind',
     "            if why:\n                r.bad(f'{w}: records.check_record",
     "            if False:\n                r.bad(f'{w}: records.check_record"),
    # C3 mask
    ('mask_problems', 'test_fault_mask_planted_problem',
     '            for p in probs or []:', '            for p in []:'),
    ('mask_label_token', 'test_fault_mask_label_not_token',
     'if any(lab != -100 and lab != t for t, lab in zip(ids, labels)):', 'if False:'),
    ('mask_runs', 'test_fault_mask_shifted_span',
     '            elif got != want:', '            elif False:'),
    ('mask_count', 'test_fault_mask_manifest_loss_count',
     "if ml.get('n_loss_tokens') != n_loss:", 'if False:'),
    # C4 bound
    ('bound_over', 'test_fault_bound_over', '            if n > bound:', '            if False:'),
    ('bound_one_count', 'test_fault_bound_two_counts', '            elif len(val[0]) != n:', '            elif False:'),
    ('bound_manifest', 'test_fault_bound_manifest_n', "if not same_int(ml.get('n_tokens'), n):", 'if False:'),
    ('bound_offered', 'test_fault_bound_offered', 'if not same_int(offered.get(B.line_sha[i]), n):', 'if False:'),
    ('bound_offered_map', 'test_fault_bound_offered_map', 'if not same_int(offered_map.get(B.line_sha[i]), n):',
     'if False:'),
    ('bound_same_int', 'test_fault_bound_offered_float', '    return is_int(x) and x == n', '    return x == n'),
    # C5 images
    ('img_hash', 'test_fault_img_bytes_replaced', '            if sha256_bytes(b) != sha:', '            if False:'),
    ('img_unreferenced', 'test_fault_img_extra_listed',
     'for sha in sorted(set(present) - set(ref)):', 'for sha in []:'),
    ('img_missing', 'test_fault_img_missing', 'for sha in sorted(set(ref) - set(present)):', 'for sha in []:'),
    ('img_q90', 'test_fault_img_q75', '            if qt != q90:', '            if False:'),
    ('img_size', 'test_fault_img_size_stated',
     "if fmt != 'JPEG' or mode != 'RGB' or size != ref[sha]:", "if fmt != 'JPEG' or mode != 'RGB':"),
    ('img_processor', 'test_fault_img_processor',
     'if pc is not None and sha in good and pc.get(sha) != chat_n:', 'if False:'),
    ('img_count', 'test_fault_img_manifest_count',
     "if get(B.manifest, 'files', 'images', 'count') != len(present):", 'if False:'),
    # C6 ledger
    ('ledger_kind', 'test_fault_ledger_wrong_block',
     "if b is None or b.get('kind') != prof.block_kind:", 'if b is None:'),
    ('ledger_meta_block', 'test_fault_ledger_meta_block_missing', "if meta.get('block') != b.get('block'):", 'if False:'),
    ('ledger_once', 'test_fault_ledger_twice_small', '            if c > 1:', '            if c > 2:'),
    ('ledger_other_id', 'test_fault_ledger_other_id',
     "if s != b['block'] and any(m != pid for m in PERSON_ID.findall(s)):", 'if False:'),
    ('ledger_full_face', 'test_fault_ledger_full_face',
     "if get(row, 'face', 'face_state_sha256') != fsha:", 'if False:'),
    ('ledger_small_face', 'test_fault_ledger_small_face',
     "if not refs or any(x.get('id') != pid or x.get('sha256') != fsha for x in refs):", 'if not refs:'),
    ('ledger_admitted', 'test_fault_ledger_spare', "if pid not in listed[b['block']]:", 'if False:'),
    ('ledger_refs_order', 'test_fault_ledger_refs_order',
     'if not shown or None in pos or pos != sorted(set(pos)):', 'if not shown or None in pos:'),
    # C7 mix
    ('mix_counts', 'test_fault_mix_counts', '            if dict(fams) != want:', '            if False:'),
    ('mix_kept_counts', 'test_fault_mix_kept_counts',
     "and same_int(cnt.get('offered'), len(offered_map))):", '):'),
    ('mix_admits', 'test_fault_mix_admit_extra', 'if adm != sorted(B.line_sha):', 'if False:'),
    ('mix_plan_mix', 'test_fault_mix_plan_mix_sha', "if B.plan.get('mix_sha256') != D.mix_sha256():", 'if False:'),
    ('mix_kept_front', 'test_fault_mix_kept_front',
     "if x.get('front_sha256') != get(rec, 'meta', 'runner', 'final_front', 'sha256'):", 'if False:'),
    ('mix_rule_b', 'test_fault_mix_rule_b', 'if rule in KEEP_RULES_HERE:', "if rule == 'a':"),
    ('mix_gate', 'test_fault_mix_gate_refuses',
     "            if why:\n                r.bad(f'{w}: kept (d)", "            if False:\n                r.bad(f'{w}: kept (d)"),
    ('mix_select_kept', 'test_fault_mix_select_kept',
     'if got != [t for t, _s in sft_pairs]:', 'if False:'),
    ('mix_outcome_order', 'test_fault_mix_outcome_order',
     'if list(outcomes) != plan_ids:', 'if sorted(map(str, outcomes)) != sorted(map(str, plan_ids)):'),
    ('mix_split_rows', 'test_fault_mix_wrong_split_row',
     "                if row.get('split') != prof.split:\n                    continue\n", ''),
    # C8 overlap
    ('overlap_prompt', 'test_fault_overlap_prompt_seen', '                if key in test_keys:',
     '                if False:'),
    ('overlap_held', 'test_fault_overlap_held_image', '                if sha in held:', '                if False:'),
    # fix round 1 (review 17 Nov 15:12): M1 held-out inputs, S1 positive control
    ('ovl_split', 'test_fault_ovl_test_small_split',
     "elif any(x.get('split') != 'test' for x in rows):", 'elif False:'),
    ('ovl_quota_small', 'test_prod_prod_test_quota_small', '            if short:\n', '            if False:\n'),
    ('ovl_quota_full', 'test_prod_prod_test_quota_full', "if len(B.test_rows['full']) < D.full_test_n:", 'if False:'),
    ('ovl_table_object', 'test_fault_ovl_eval_not_object',
     "                r.bad(f'{name} is not an object')\n", ''),
    ('ovl_table_kind', 'test_fault_ovl_eval_block_kind', "if block_kind(B.ledger, t.get('block')) != kind:",
     'if False:'),
    ('ovl_table_rows', 'test_fault_ovl_table_no_rows', 'if not (isinstance(trows, list) and trows):',
     'if not isinstance(trows, list):'),
    ('ovl_row_refs', 'test_fault_ovl_table_row_no_ref',
     "                    r.bad(f'{name}: a row names no refs[].image_sha256')\n", ''),
    ('ovl_eval_only', 'test_fault_overlap_held_image', 'for name, kind in HELD_KINDS.items():',
     'for name, kind in list(HELD_KINDS.items())[1:]:'),
    ('ovl_own_key', 'test_fault_ovl_own_key', 'if own_key is None or key != own_key:', 'if False:'),
    # C6 ledger, fix round 1: the train target table's block, production's ledger (S3)
    ('ledger_target_kind', 'test_fault_ledger_target_block',
     "if B.target_table is not None and block_kind(led, get(B.target_table, 'block')) != prof.block_kind:",
     'if False:'),
    ('ledger_prod_override', 'test_prod_prod_ledger_override', "if B.inputs.get('ledger') is not None:", 'if False:'),
    ('ledger_prod_path', 'test_prod_prod_ledger_copy_elsewhere', 'if real(B.ledger_path) != real(PROD_LEDGER):',
     'if False:'),
    ('ledger_plan_sha', 'test_prod_prod_ledger_plan_sha',
     '                r.bad("plan.json\'s ledger is not {source, keep}, each with this ledger\'s sha256")',
     '                pass'),
    # fix round 2 S1: plan.json's ledger is exactly {source, keep}, both shas the ledger's
    ('ledger_plan_absent', 'test_prod_prod_ledger_plan_absent',
     'if not (isinstance(pl, dict) and set(pl) == PLAN_LEDGER_KEYS and',
     'if pl is not None and not (isinstance(pl, dict) and set(pl) == PLAN_LEDGER_KEYS and'),
    ('ledger_plan_null', 'test_prod_prod_ledger_plan_null',
     'if not (isinstance(pl, dict) and set(pl) == PLAN_LEDGER_KEYS and',
     'if isinstance(pl, dict) and not (set(pl) == PLAN_LEDGER_KEYS and'),
    ('ledger_plan_one_sided', 'test_prod_prod_ledger_plan_keep_only',
     "set(pl) == PLAN_LEDGER_KEYS and\n                    all(isinstance(pl[k], dict) and pl[k].get('sha256') == "
     "B.shas.get('ledger')\n                        for k in PLAN_LEDGER_KEYS)",
     "pl and set(pl) <= PLAN_LEDGER_KEYS and\n                    all(isinstance(pl[k], dict) and "
     "pl[k].get('sha256') == B.shas.get('ledger')\n                        for k in pl)"),
    ('ledger_plan_extra', 'test_prod_prod_ledger_plan_extra', 'set(pl) == PLAN_LEDGER_KEYS',
     'set(pl) >= PLAN_LEDGER_KEYS'),
    ('ledger_plan_keep_sha_only', 'test_prod_prod_ledger_plan_source_sha',
     '                        for k in PLAN_LEDGER_KEYS)):', "                        for k in ('keep',))):"),
    ('cli_ledger_env', 'test_cli_refuses_a_ledger_override_in_production',
     "if is_production(profile) and os.environ.get('CHARGEN_LEDGER'):", 'if False:'),
    # C5 images, fix round 1 (S2)
    ('img_final_front', 'test_fault_img_final_front', 'if set(ref) & fronts:', 'if False:'),
    # fix round 2 S2: production's own numbers; the quota's column (R3A_MIX index 5 = n_test)
    ('prod_counts', 'test_production_like_clean_passes',
     "PRODUCTION = Profile('production', 'r3a', 'r3a_trn', 'train', N_FULL, N_SMALL, 'R3A_MIX', N_FULL + N_SMALL,",
     "PRODUCTION = Profile('production', 'r3a', 'r3a_trn', 'train', None, None, 'R3A_MIX', 1,"),
    ('token_bound', 'test_production_like_clean_passes', 'TOKEN_BOUND = 16_000 ', 'TOKEN_BOUND = 160_000 '),
    ('dry_profile', 'test_production_like_clean_passes',
     "DRY = Profile('dry', 'dry', 'r3a_dev', 'dev', None, None, None, 10,",
     "DRY = Profile('dry', 'dry', 'r3a_dev', 'dev', None, None, None, 1,"),
    ('quota_col4', 'test_prod_prod_test_quota_small', 'have[D.fam_key(m[0], m[1], m[2])] < m[5]]',
     'have[D.fam_key(m[0], m[1], m[2])] < m[4]]'),
    ('quota_col3', 'test_prod_prod_test_quota_small', 'have[D.fam_key(m[0], m[1], m[2])] < m[5]]',
     'have[D.fam_key(m[0], m[1], m[2])] < m[3]]'),
    # fix round 2 N1: the held-out lists' ids, (person, kind) pairs and blocks; the tables' persons; every row's refs
    ('ovl_test_ids', 'test_fault_ovl_test_small_dup_id',
     'if len(set(map(str, ids))) != len(ids) or not all(', 'if not all('),
    ('ovl_test_ids_small_only', 'test_fault_ovl_test_full_dup_id', '            ids = [row_id(x) for x in rows]\n',
     "            ids = [row_id(x) for x in rows] if kind == 'small' else []\n"),
    ('ovl_test_pairs', 'test_fault_ovl_test_small_dup_person', 'if len(set(map(str, pids))) != len(pids):',
     'if False:'),
    ('ovl_test_pairs_small_only', 'test_fault_ovl_test_full_dup_person',
     'if len(set(map(str, pids))) != len(pids):', "if kind == 'small' and len(set(map(str, pids))) != len(pids):"),
    ('ovl_test_block_any', 'test_fault_ovl_test_small_person_trn',
     "if not (isinstance(b, dict) and b.get('kind') == 'r3a_test'):", 'if not isinstance(b, dict):'),
    ('ovl_test_block_small_only', 'test_fault_ovl_test_full_person_eval',
     '            for pid in pids:                          # fix 2 N1',
     "            for pid in (pids if kind == 'small' else []):  # fix 2 N1"),
    ('ovl_test_block_first', 'test_fault_ovl_test_small_person_trn',
     '            for pid in pids:                          # fix 2 N1',
     '            for pid in pids[:1]:  # fix 2 N1'),
    ('ovl_table_person_any', 'test_fault_ovl_eval_row_person',
     "if not (isinstance(b, dict) and b.get('block') == t.get('block')):", 'if not isinstance(b, dict):'),
    ('ovl_table_person_kind', 'test_fault_ovl_test_row_other_block',
     "if not (isinstance(b, dict) and b.get('block') == t.get('block')):",
     "if not (isinstance(b, dict) and b.get('kind') == kind):"),
    ('ovl_table_person_first', 'test_fault_ovl_eval_row_person',
     '            for x in trows:                           # fix 2 N1',
     '            for x in trows[:1]:  # fix 2 N1'),
    ('ovl_row_refs_first', 'test_fault_ovl_table_row_no_ref', '            for x in trows:\n                refs = ',
     '            for x in trows[:1]:\n                refs = '),
    ('ovl_key_dups_zero', 'test_duplicate_test_prompt_keys_are_counted_only',
     'key_dups = len(keys_) - len(set(keys_))', 'key_dups = 0'),
    ('ovl_key_dups_fail', 'test_duplicate_test_prompt_keys_are_counted_only',
     '                    key_dups = len(keys_) - len(set(keys_))   # reported only: R2g-a does not make them unique\n',
     '                    key_dups = len(keys_) - len(set(keys_))\n                    if key_dups:\n'
     "                        r.bad('duplicate test prompt keys')\n"),
    # fix round 2 N2: a dry_run marker alone on plan.json, the kept manifest or the build manifest
    ('files_dry_stamp', 'test_prod_prod_dry_stamp_plan',
     "if 'not_for_training' in x or not_false(x.get('dry_run'))]", "if 'not_for_training' in x]"),
    # fix round 2 N4: the CLI's own production refusal (not a later exit 2)
    ('cli_prod_commit', 'test_cli_refuses_production_without_a_commit_or_with_a_pins_file',
     '    if is_production(profile) and (a.commit is None or a.pins_file is not None):', '    if False:'),
    ('cli_prod_pins_file', 'test_cli_refuses_production_without_a_commit_or_with_a_pins_file',
     '    if is_production(profile) and (a.commit is None or a.pins_file is not None):',
     '    if is_production(profile) and a.commit is None:'),
    ('cli_build_off_d', 'test_cli_refuses_a_build_off_d', '    if not under(root, D_DATA):', '    if False:'),
    # the reviewer's S4 survivors, by name
    ('rv_opt_prod_missing', 'test_prod_prod_eval_table_null', '        if ent is None and not is_production(profile):',
     '        if ent is None:'),
    ('rv_mix_pin_prod', 'test_prod_prod_mix_pin',
     "if is_production(prof) and D.mix_sha256() != get(B.inputs, 'r3a_mix_sha256'):", 'if False:'),
    ('rv_claude_scan', 'test_fault_prov_claude_in_meta', 'if CLAUDE_WORDS.search(s) or D.claude_re.search(s):',
     'if False:'),
    ('rv_r1_system_text', 'test_fault_r1_system_text', 'if D.r1_hits(self.system_text):', 'if False:'),
    ('rv_prov_dataset_run', 'test_fault_prov_dataset_run',
     "if not (isinstance(run, str) and re.fullmatch(re.escape(run) + r'(\\.b[0-9]+)?', rid)):", 'if False:'),
    ('rv_image_limit', 'test_fault_img_over_limit', 'if len(items) > D.image_limit:', 'if False:'),
    ('rv_prod_file_names', 'test_prod_prod_file_names', 'if is_production(profile) and n != want:', 'if False:'),
    ('rv_runlog_out_root', 'test_fault_prov_out_root', "                if not (isinstance(row.get('out_root'), str) and",
     "                if False and (isinstance(row.get('out_root'), str) and"),
    # C9 R-1
    ('r1_values', 'test_fault_r1_value',
     "                if D.r1_hits(s):\n                    where[f'{name} value",
     "                if False:\n                    where[f'{name} value"),
    ('r1_keys', 'test_fault_r1_key', 'if k in bad_keys or D.r1_hits(k):', 'if False:'),
    # C10 system
    ('system_pin', 'test_fault_system_pin',
     'if not (isinstance(pins, dict) and pins.get(SYSTEM_FILE) == sha):', 'if False:'),
    ('system_blob', 'test_fault_system_blob', 'if blob is None or blob != B.system_bytes:', 'if False:'),
    # the run and the report
    ('run_load_blocks', 'test_a_load_error_blocks_every_check_but_code',
     "                if n not in ('files', 'code'):\n                    results[n].block('files')",
     "                if n not in ('files', 'code'):\n                    pass"),
    ('run_crash_fails', 'test_a_crashing_check_fails',
     "                    results[n].bad(f'the check crashed: {type(e).__name__}: {str(e)[:200]}')",
     '                    pass'),
    ('status_blocked', 'test_a_mask_failure_blocks_bound_and_images',
     "return 'failed' if self.n_problems else ('blocked' if self.blocked_by else 'passed')",
     "return 'failed' if self.n_problems else 'passed'"),
    ('report_production', 'test_clean_passes', "'production': bool(prod and passed)", "'production': bool(passed)"),
    ('report_pass_guard', 'test_pass_report_only_for_a_production_pass',
     "if name == REPORT_NAMES['production'] and not (rep.get('production') is True and",
     "if False and not (rep.get('production') is True and"),
)


def child(name):
    """Run in the child: apply the mutant, run the test module, print one JSON line."""
    import importlib
    import importlib.util
    import unittest
    os.environ['CHARGEN_LAPTOP'] = '1'
    spec = importlib.util.spec_from_file_location('r2', os.path.join(R2, '__init__.py'),
                                                  submodule_search_locations=[R2])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules['r2'] = pkg
    spec.loader.exec_module(pkg)
    with open(TARGET, encoding='utf-8') as f:
        src = f.read()
    if name != 'control':
        _n, _killer, old, new = next(m for m in MUTANTS if m[0] == name)
        if src.count(old) != 1:
            print(json.dumps({'mutant': name, 'result': 'invalid', 'why': f'the edit matches {src.count(old)} times'}))
            return 0
        src = src.replace(old, new)
    try:
        ms = importlib.util.spec_from_file_location('r2.sft_checks_r3a', TARGET)
        mod = importlib.util.module_from_spec(ms)
        sys.modules['r2.sft_checks_r3a'] = mod
        exec(compile(src, TARGET, 'exec'), mod.__dict__)     # noqa: S102 - our own module, edited in memory
    except Exception as e:                                  # noqa: BLE001
        print(json.dumps({'mutant': name, 'result': 'invalid', 'why': f'load: {type(e).__name__}: {e}'[:300]}))
        return 0
    sys.path.insert(0, HERE)
    import test_sft_checks_r3a as T                         # noqa: E402 - after the mutant is in sys.modules
    assert T.M is mod, 'the test module did not take the mutant'

    class StopOnFailure(unittest.TextTestResult):
        kinds = {}

        def addFailure(self, test, err):         # unittest calls it for AssertionError (failureException) only
            super().addFailure(test, err)
            self.kinds[test.id()] = err[0].__name__ if issubclass(err[0], AssertionError) else 'not-assertion'
            self.stop()

    def flat(x):
        return [t for y in x for t in flat(y)] if isinstance(x, unittest.TestSuite) else [x]
    tests = flat(unittest.defaultTestLoader.loadTestsFromModule(T))
    # the expected killer runs first (fix 2: a kill costs seconds, not the whole module); every other test follows in
    # the module's order, so a mutant the killer misses still meets every test
    killer = None if name == 'control' else next(m[1] for m in MUTANTS if m[0] == name)
    first = [t for t in tests if t.id().split('.')[-1] == killer]
    suite = unittest.TestSuite(first + [t for t in tests if t not in first])
    with open(os.devnull, 'w') as devnull:
        runner = unittest.TextTestRunner(stream=devnull, verbosity=0, resultclass=StopOnFailure)
        res = runner.run(suite)
    fails = [(t.id().split('.')[-1], StopOnFailure.kinds.get(t.id())) for t, _tb in res.failures]
    errs = [(t.id().split('.')[-1], (tb.strip().splitlines() or [''])[-1][:200]) for t, tb in res.errors]
    kills = [f for f in fails if f[1] == 'AssertionError']
    result = 'killed' if kills else ('error' if errs or fails else 'survived')
    print(json.dumps({'mutant': name, 'result': result, 'ran': res.testsRun, 'killed_by': kills[:3],
                      'errors': errs[:3], 'other_failures': [f for f in fails if f not in kills][:3]}))
    return 0


MEM_NEED_KB = 12 * 1024 * 1024


def mem_available_kb():
    with open('/proc/meminfo') as f:
        return next(int(x.split()[1]) for x in f if x.startswith('MemAvailable'))


def mem_gate(wait_s=1800):
    """None once MemAvailable >= 12 GiB (polled every 20 s for up to wait_s), else why the run was refused."""
    t0 = time.time()
    while mem_available_kb() < MEM_NEED_KB:
        if time.time() - t0 > wait_s:
            return f'MemAvailable {mem_available_kb()} kB < 12 GiB for {wait_s} s'
        time.sleep(20)
    return None


def main(argv):
    names = ['control'] + [m[0] for m in MUTANTS]
    if '--only' in argv:
        want = argv[argv.index('--only') + 1].split(',')
        names = [n for n in names if n in want]
    if '--batch' in argv:
        k, n = (int(x) for x in argv[argv.index('--batch') + 1].split('/'))
        names = [x for j, x in enumerate(names) if j % n == k - 1]
    tmp = os.environ.get('L2A_TEST_TMP') or '/var/tmp/l2a_mut'
    if not tmp.startswith('/var/tmp/l2a_'):
        print('L2A_TEST_TMP must be a /var/tmp/l2a_* folder', file=sys.stderr)
        return 2
    os.makedirs(tmp, exist_ok=True)
    env = dict(os.environ, L2A_SKIP_PROCESSOR='1', L2A_TEST_TMP=tmp, PYTHONDONTWRITEBYTECODE='1')
    killers = {m[0]: m[1] for m in MUTANTS}
    totals = {}
    for name in names:
        why = mem_gate()                           # coordinator 17 Nov: MemAvailable >= 12 GiB before every run
        if why:
            print(json.dumps({'mutant': name, 'result': 'not_run', 'why': why}), flush=True)
            totals['not_run'] = totals.get('not_run', 0) + 1
            continue
        t0 = time.time()
        r = subprocess.run(['nice', '-n', '19', sys.executable, '-I', '-B', os.path.abspath(__file__), '--child', name],
                           capture_output=True, text=True, timeout=900, env=env, cwd=tmp)
        line = next((x for x in reversed(r.stdout.splitlines()) if x.startswith('{')), None)
        out = json.loads(line) if line else {'mutant': name, 'result': 'invalid',
                                             'why': f'child exit {r.returncode}: {r.stderr.strip()[-300:]}'}
        out['seconds'] = round(time.time() - t0, 1)
        if name in killers:
            out['expected_killer'] = killers[name]
            out['killed_by_expected'] = any(k[0] == killers[name] for k in out.get('killed_by') or [])
        print(json.dumps(out), flush=True)
        key = 'control_' + out['result'] if name == 'control' else out['result']
        totals[key] = totals.get(key, 0) + 1
    print(json.dumps({'totals': totals}), flush=True)
    return 0


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--child':
        sys.exit(child(sys.argv[2]))
    sys.exit(main(sys.argv[1:]))
