"""P12's mutants: each one edits one line of a NEW measure file (never a frozen one; F17 edits backend.py and runs
only when backend_measure.patch is applied), runs its target test file in a fresh process (m2_run.py --one), and
restores the file byte-exact (sha256 checked). Kills are counted by reason:
'assertion' (a test failed on an assert), 'error' (only errors: an exception other than an assert, or no result), or
'survived'. A kill counts for the brief only when it is by assertion AND one of the failing tests is the expected one.

    cd procedural-heads && nice -n 19 <lfm3-probe venv>/bin/python -I -B scene_server/tests/m2_mutate.py [--json OUT] [-k ID]
        ($CHARGEN_MEASURE_PYTHON for the service-test mutant)

Safety: originals are copied to a backup folder and a marker file names the file under mutation; a run that finds a
marker restores from the backup and stops. Before any mutant, every target runs unmutated and must pass. After each
mutant the tree's file list under scene_server/ must equal the list before (leftover files have faked kills before),
and the mutant's own TMPDIR is removed.
"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
MEAS = os.path.join(SS, 'measure')
RUN = os.path.join(HERE, 'm2_run.py')

# (id, file under measure/, old (exactly once), new, target module, -k filter or None, expected failing test substring)
MUTANTS = [
    ('M01 pins: a frozen file sha mismatch ignored', 'pins.py',
     "        if got != want:\n            out.append(f'{rel}: sha256",
     "        if False:\n            out.append(f'{rel}: sha256", 'm2_pins_test', None, 'test_each_file_one_byte'),
    ('M02 pins: a model sha constant not checked', 'pins.py',
     "        if sha != want:\n            out.append(f'measure.FROZEN[{name!r}]: sha256",
     "        if False:\n            out.append(f'measure.FROZEN[{name!r}]: sha256", 'm2_pins_test', None,
     'test_model_constants'),
    ('M03 non-finite: nested dicts not walked', 'rules.py',
     "    elif isinstance(obj, dict):\n        for k, v in obj.items():\n            out += finite_problems(v",
     "    elif False:\n        for k, v in obj.items():\n            out += finite_problems(v", 'm2_rules_test', None,
     'test_nan_inf_at_any_depth'),
    ('M04 non-finite: inf passes (isnan only)', 'rules.py',
     "        if not math.isfinite(obj):", "        if math.isnan(obj):", 'm2_rules_test', None,
     'test_nan_inf_at_any_depth'),
    ('M05 non-finite: the server-only log not checked', 'rules.py',
     "    nf = finite_problems(value) + finite_problems(log, 'log')", "    nf = finite_problems(value)",
     'm2_rules_test', None, 'test_check_result_order_and_log'),
    ('M06 S57: the light group ignored', 'rules.py',
     "        if g not in groups:\n            continue",
     "        if g not in groups or g == 'light':\n            continue",
     'm2_rules_test', None, 'test_each_group_differs_by_name'),
    ('M07 S57: an unconfirmed record version accepted', 'rules.py',
     "    if row is None or row.get('confirmed') is not True:\n        raise Defect(",
     "    if row is None:\n        raise Defect(", 'm2_rules_test', None,
     'test_unknown_or_unconfirmed_version_fails_closed'),
    ('M08 Q4: light ignored for compare_colour', 'registry.py',
     "shot_match='pair', match_groups=('light', 'ev')", "shot_match='pair', match_groups=('ev',)", 'm2_rules_test',
     None, 'test_light_differs_refused'),
    ('M09 Q4: ev ignored for compare_colour', 'registry.py',
     "shot_match='pair', match_groups=('light', 'ev')", "shot_match='pair', match_groups=('light',)", 'm2_rules_test',
     None, 'test_ev_differs_refused'),
    ('M10 S15: P0 allowed for compare_edit', 'registry.py',
     "images={'image_a': 'one', 'image_b': 'one'}, args=(), tiers=_P0_OFF,",
     "images={'image_a': 'one', 'image_b': 'one'}, args=(), tiers=_ALL,", 'm2_authority_test', None,
     'test_p0_refused_through_authority'),
    ('M11 S15: the P1 star check reads image_b only', 'rules.py',
     "    tiers = {img.get('tier') for imgs in images.values() for img in imgs if img.get('kind') != 'reference'}",
     "    tiers = {img.get('tier') for img in images.get('image_b', []) if img.get('kind') != 'reference'}",
     'm2_rules_test', None, 'test_no_star_at_p1_either_image'),
    ('M12 S15 (Y-4): jaw_width not reading-only', 'rules.py',
     "READING_ONLY = ('chin_height', 'jaw_width')", "READING_ONLY = ('chin_height',)", 'm2_rules_test', None,
     'test_reading_only_chin_jaw'),
    ('M13 S15 (T3-6): whole-edit test not checked', 'rules.py',
     "    if 'whole_edit_logged' in post:", "    if False:", 'm2_rules_test', None, 'test_whole_edit_never_printed'),
    ('M14 S16: extra keys accepted', 'rules.py',
     "    want = [k for k in want if k not in deferred]\n    if list(got) != list(want):",
     "    want = [k for k in want if k not in deferred]\n    if [k for k in got if k in want] != list(want):",
     'm2_rules_test', None, 'test_flat_exact_keys'),
    ('M15 S16: the server-only log merged into the printed value', 'client.py',
     "        return {'kind': sp['kind'], 'value': value}",
     "        return {'kind': sp['kind'], 'value': dict(value, **log)}",
     'm2_client_test', None, 'test_flat_measure_answers_and_logs'),
    ('M16 bool counted as a number', 'rules.py',
     "    return isinstance(x, (int, float)) and not isinstance(x, bool)", "    return isinstance(x, (int, float))",
     'm2_rules_test', None, 'test_types_bool_is_not_num'),
    ('M17 S14: refs/renders length not checked', 'rules.py',
     "        if len(refs) != len(rens):", "        if False:", 'm2_rules_test', None, 'test_pairs_by_index'),
    ('M18 a path mark allowed in a body refusal text', 'rules.py',
     "    if any(m in s for m in PATH_MARKS):\n        raise Defect('a malformed result', 'refusal text",
     "    if False:\n        raise Defect('a malformed result', 'refusal text", 'm2_rules_test', None,
     'test_clean_text'),
    ('M19 the service sha re-check skipped', 'service.py',
     "    if hashlib.sha256(data).hexdigest() != d.get('sha256'):", "    if False:", 'm2_client_test', None,
     'test_file_changed_after_request_refused_by_service'),
    ('M20 the service skips its own pre-check', 'service.py',
     "        rules.pre_check(sp, images)\n        args = msg.get('args') or {}",
     "        args = msg.get('args') or {}", 'm2_client_test', None, 'test_service_runs_the_rules_itself'),
    ('M21 a crash leaves the client up (restart)', 'client.py',
     "        self.down = self._fault(name, reason, detail, infra=True)",
     "        self._fault(name, reason, detail, infra=True)", 'm2_client_test', None,
     'test_crash_marks_down_no_restart'),
    ('M22 a missing provider defaults to {}', 'client.py',
     "                raise self._defect(name, 'a missing input', f'no provider {pname}')",
     "                trusted[pname] = {}\n                continue", 'm2_client_test', None,
     'test_provider_missing_refused'),
    ('M23 a zoom accepted as an image', 'client.py',
     "        if kind == 'zoom':", "        if False:", 'm2_client_test', None, 'test_zoom_refused'),
    ('M24 the hello spec digest ignored', 'client.py',
     "        elif h.get('specs_digest') != want:", "        elif False:", 'm2_client_test', None,
     'test_spec_table_differs_from_service'),
    ('M25 S41: from-imports not scanned', 's41.py',
     "        elif isinstance(node, ast.ImportFrom):", "        elif False:", 'm2_static_test', None,
     'test_bad_forms_caught'),
    ('M26 the service accepts an unknown peer uid', 'service.py',
     "    if uid is None or uid != os.getuid():                    # P22's form",
     "    if uid is not None and uid != os.getuid():                    # P22's form", 'm2_service_test',
     'Uid.test_service', 'test_service_refuses_other_uid'),
    ('M27 no-leak: light/ev values sent to the service', 'client.py',
     "        sent = {r: [dict(i, shot=self._redact(i['shot'])) for i in v] for r, v in images.items()}",
     "        sent = {r: [dict(i) for i in v] for r, v in images.items()}", 'm2_authority_test', None,
     'test_bodies_never_see_hidden_values'),
    ('M28 no-leak: printed values not scanned', 'client.py',
     "        lp = rules.leak_problems(value, hidden)", "        lp = []", 'm2_authority_test', None,
     'test_echoed_token_refused'),
    ('M29 a log entry over 900 KiB kept (privlog pages whole entries)', 'client.py',
     "        if size > MAX_ENTRY_BYTES:", "        if False:", 'm2_client_test', None,
     'test_oversized_log_entry_refused'),
    # ---- fix round (review of 16 Nov 10:25): one or more mutants per finding, and the reviewer's R01, R24, R28
    ('F01 MUST 1: a built spec with untyped keys passes spec_problems', 'registry.py',
     "                if untyped:\n                    out.append(f'{n}: built with untyped keys",
     "                if False:\n                    out.append(f'{n}: built with untyped keys",
     'm2_client_test', None, 'test_built_specs_type_every_key'),
    ('F02 MUST 1: an untyped cell passes value_problems', 'rules.py',
     "    ok = TYPE_OK.get(want)\n", "    ok = TYPE_OK.get(want, lambda x: True)\n",
     'm2_rules_test', None, 'test_untyped_cell_refused'),
    ('F03 MUST 1: num accepts None', 'rules.py',
     "    'num': is_num,", "    'num': lambda x: x is None or is_num(x),",
     'm2_rules_test', None, 'test_review_probes_numeric_reading'),
    ('F04 MUST 2: slots sent in clear', 'rules.py',
     "CLEAR_VARIES = ('view', 'tier', 'res', 'projection', 'face_px_box', 'face_box', 'clay')",
     "CLEAR_VARIES = ('view', 'tier', 'res', 'projection', 'face_px_box', 'face_box', 'clay', 'slots')",
     'm2_authority_test', None, 'test_slots_value_never_reaches_a_body_or_the_agent'),
    ('F05 MUST 2: a blacklist (every varies key in clear)', 'rules.py',
     "    return {'version'} | set(row['camera']) | set(CLEAR_VARIES)",
     "    return {'version'} | set(row['camera']) | set(row['varies'])",
     'm2_authority_test', None, 'test_bodies_never_see_hidden_values'),
    ('F06 SHOULD 3: post rules allowed on a flat layout', 'registry.py',
     "                    out.append(f'{n}: post rule {p} needs the rows layout')\n",
     "                    pass\n",
     'm2_rules_test', None, 'test_review_probes_post_rules'),
    ('F07 SHOULD 3: the P1 star check reads the key star only', 'rules.py',
     "            if STAR_RE.search(k.lower()) and x not in (None, False):",
     "            if k == 'star' and x not in (None, False):",
     'm2_rules_test', None, 'test_review_probes_post_rules'),
    ('F08 SHOULD 3: reading-only rows check star and verdict only', 'rules.py',
     "            if row in READING_ONLY and not _is_reading_key(k) and",
     "            if row in READING_ONLY and k in ('star', 'verdict') and",
     'm2_rules_test', None, 'test_review_probes_post_rules'),
    ('F09 SHOULD 3: post rows need no star or verdict key', 'registry.py',
     "                    if miss:\n                        out.append(f'{n}: post rule {p}: row {r} lacks {miss}')",
     "                    if False:\n                        out.append(f'{n}: post rule {p}: row {r} lacks {miss}')",
     'm2_rules_test', None, 'test_post_rules_need_rows_with_star_and_verdict'),
    ('F10 SHOULD 4: a provider refusal text not leak-scanned', 'client.py',
     "                if rules.leak_problems(text, hidden):\n                    raise self._defect(name, 'a rule check "
     "failed', f'no-leak: provider",
     "                if False:\n                    raise self._defect(name, 'a rule check "
     "failed', f'no-leak: provider",
     'm2_client_test', None, 'test_provider_refusal_text_cleaned_and_scanned'),
    ('F11 SHOULD 4: a provider refusal text not cleaned', 'client.py',
     "                    text = rules.clean_text(str(e), 600)", "                    text = str(e)",
     'm2_client_test', None, 'test_provider_refusal_text_cleaned_and_scanned'),
    ('F12 SHOULD 5: loader attribute references not flagged', 's41.py',
     "            elif node.attr in LOADERS and id(node) not in computed_ok:", "            elif False:",
     'm2_static_test', None, 'test_review_bypass_forms'),
    ('F13 SHOULD 5: exec / eval / compile names not flagged', 's41.py',
     "            elif node.id in CODE_RUNNERS:", "            elif False:",
     'm2_static_test', None, 'test_review_bypass_forms'),
    ('F14 SHOULD 5: sys.meta_path mutation not flagged', 's41.py',
     "            elif node.attr in IMPORT_STATE and id(node) not in reads and not guard:", "            elif False:",
     'm2_static_test', None, 'test_review_bypass_forms'),
    ('F15 SHOULD 5: the allow-list matched by basename', 's41.py',
     "            out += source_problems(fh.read(), rel, ALLOW.get(rel, ()))",
     "            out += source_problems(fh.read(), rel, ALLOW.get('scene_server/measure/' + os.path.basename(f), ()))",
     'm2_static_test', None, 'test_computed_import_only_in_service'),
    ('F16 SHOULD 5: loader modules importable', 's41.py',
     "    if mod in LOADER_MODULES or top in LOADER_MODULES or \\\n",
     "    if False and \\\n",
     'm2_static_test', None, 'test_review_bypass_forms'),
    ('F17 SHOULD 6: backend close without the finally (patched tree only)', '../backend.py',
     "        try:\n            if self.measures is not None:\n                self.measures.close()             # P12: "
     "stops the measure service\n        finally:",
     "        if True:\n            if self.measures is not None:\n                self.measures.close()             # P12: "
     "stops the measure service\n        if True:",
     'm2_authority_test', None, 'test_worker_closed_even_if_measure_close_raises'),
    ('B01 P13: self_test without the measure pins (patched tree only)', '../backend.py',
     "        from measure import client as MC                 # P12: WP3's frozen measure files at their pins\n"
     "        out += MC.pin_problems()\n", "",
     'm2_authority_test', 'SelfTest', 'test_self_test_reports_a_broken_measure_pin'),
    ('F18 SHOULD 7: a reply without a log accepted', 'client.py',
     "        if 'log' not in ok:", "        ok.setdefault('log', {})\n        if 'log' not in ok:",
     'm2_client_test', None, 'test_reply_without_log_refused'),
    ('R01 (reviewer) S57: an absent key equals None', 'rules.py',
     "        ca = _canon({k: recs[0][k] for k in row[g] if k in recs[0]})\n"
     "        cb = _canon({k: recs[1][k] for k in row[g] if k in recs[1]})",
     "        ca = _canon({k: recs[0].get(k) for k in row[g]})\n        cb = _canon({k: recs[1].get(k) for k in row[g]})",
     'm2_rules_test', None, 'test_absent_differs_from_none'),
    ('R24 (reviewer) service: decoded size not checked against the record', 'service.py',
     "            if img.size is not None and [int(arr.shape[1]), int(arr.shape[0])] != list(img.size):",
     "            if False:", 'm2_service_test', 'test_decoded_size_checked', 'test_decoded_size_checked'),
    ('R28 (reviewer) S57: compare_shape camera group dropped', 'registry.py',
     "shot_match='pairs', match_groups=('camera', 'light', 'ev'),", "shot_match='pairs', match_groups=('light', 'ev'),",
     'm2_rules_test', None, 'test_compare_shape_camera_differs_refused'),
    ('F19 NIT a: row names not checked', 'rules.py',
     "    return isinstance(k, str) and KEY_RE.fullmatch(k) is not None and not any(m in k for m in PATH_MARKS)",
     "    return isinstance(k, str) and 0 < len(k) <= 64",
     'm2_rules_test', None, 'test_row_name_with_path_mark_refused'),
    ('F20 NIT b: record key names collected as secrets', 'rules.py',
     "                    for x in _strings(shot[k], keys=False):", "                    for x in _strings(shot[k]):",
     'm2_rules_test', None, 'test_secret_strings_leaf_values_only'),
    ('F21 NIT c: another call\'s token passes', 'rules.py',
     "        if TOKEN_RE.search(x):\n", "        if False:\n",
     'm2_rules_test', None, 'test_any_token_refused'),
    ('F22 NIT d: a render without a size accepted (client)', 'client.py',
     "        if size is not None or kind == 'render':", "        if size is not None:",
     'm2_client_test', None, 'test_render_without_size_refused'),
    ('F23 NIT d: a render without a size accepted (service)', 'service.py',
     "                if size is not None or d['kind'] == 'render':", "                if size is not None:",
     'm2_client_test', None, 'test_service_requires_render_size'),
    ('F24 NIT e: the service outlives its parent', 'service.py',
     "        if os.getppid() != ppid:\n            _drop_sock_dir(sock_dir)\n            os._exit(70)",
     "        if False:\n            _drop_sock_dir(sock_dir)\n            os._exit(70)",
     'm2_service_test', 'test_service_exits_when_its_parent_dies', 'test_service_exits_when_its_parent_dies'),
    ('F25 NIT e: the socket dir left at the accept timeout', 'service.py',
     "        _drop_sock_dir(sock_dir)                             # review NIT e: nothing left behind",
     "        pass", 'm2_service_test', 'test_accept_timeout_removes_the_socket_dir',
     'test_accept_timeout_removes_the_socket_dir'),
    ('F26 NIT f: the service takes a peer that is not its parent', 'service.py',
     "    if pid is None or pid != ppid:                           # review NIT f",
     "    if False and pid != ppid:                                # review NIT f",
     'm2_service_test', 'test_service_refuses_a_peer_that_is_not_its_parent',
     'test_service_refuses_a_peer_that_is_not_its_parent'),
    ('F27 NIT f: the client takes a peer that is not its child', 'client.py',
     "        if pid is None or pid != proc.pid:                   # review NIT f: our own child",
     "        if False:                                            # review NIT f: our own child",
     'm2_service_test', 'test_client_refuses_a_service_that_is_not_its_child',
     'test_client_refuses_a_service_that_is_not_its_child'),
    ('F28 NIT g: a record that cannot be tokenised escapes as an exception', 'client.py',
     "        except rules.Defect as e:\n            raise self._defect(name, e.reason, e.detail)\n"
     "        except Exception as e:                               # noqa: BLE001 (a record that cannot be redacted)",
     "        except ZeroDivisionError as e:\n            raise self._defect(name, e.reason, e.detail)\n"
     "        except ZeroDivisionError as e:", 'm2_client_test', None, 'test_unredactable_record_is_a_fixed_defect'),
    ('F29 NIT i: no fresh pycache prefix', 'client.py',
     "        cmd = [python, '-I', '-B', '-X', f'pycache_prefix={pyc}', script or SERVICE_PY,",
     "        cmd = [python, '-I', '-B', script or SERVICE_PY,",
     'm2_service_test', 'test_fresh_pycache_prefix', 'test_fresh_pycache_prefix'),
    # ---- review round 2 (follow-up 16 Nov): SHOULD A (scan set), SHOULD B (run-time guard + S41 forms), n1, n2
    ('G01 SHOULD A: the light group not scanned', 'rules.py',
     "    scan = set(row['light']) | set(row['ev']) |", "    scan = set(row['ev']) |",
     'm2_authority_test', 'test_ordinary_words_served_record_strings_refused',
     'test_ordinary_words_served_record_strings_refused'),
    ('G02 SHOULD A: every hidden key scanned (ordinary words refused)', 'rules.py',
     "            for k in scanned_keys(shot):", "            for k in hidden_keys(shot):",
     'm2_authority_test', 'test_ordinary_words_served_record_strings_refused',
     'test_ordinary_words_served_record_strings_refused'),
    ('G03 SHOULD A: the ev group not scanned', 'rules.py',
     "    scan = set(row['light']) | set(row['ev']) |", "    scan = set(row['light']) |",
     'm2_authority_test', 'test_ordinary_words_served_record_strings_refused',
     'test_ordinary_words_served_record_strings_refused'),
    ('G04 SHOULD A: unlisted keys not scanned', 'rules.py',
     "set(SCANNED_VARIES) | (set(shot) - listed)", "set(SCANNED_VARIES)",
     'm2_authority_test', 'test_ordinary_words_served_record_strings_refused',
     'test_ordinary_words_served_record_strings_refused'),
    ('G05 SHOULD A: an unknown version scans nothing', 'rules.py',
     "        return set(shot) - {'version'}\n    listed", "        return set()\n    listed",
     'm2_rules_test', 'test_scanned_keys', 'test_scanned_keys'),
    ('G06 SHOULD B: the client ignores a fatal reply', 'client.py',
     "        if rep.get('fatal'):  ", "        if False:  ",
     'm2_client_test', 'Guard', 'test_served_measure_then_mapped_library'),
    ('G07 SHOULD B: the guard skips /proc/self/maps', 'service.py',
     "        if any(m in low for m in M.DENY_MODULES):", "        if False:",
     'm2_client_test', 'Guard', 'test_served_measure_then_mapped_library'),
    ('G08 SHOULD B: the guard skips the import block', 'service.py',
     "    if not _face_id_blocked():\n        return 'the import block", "    if False:\n        return 'the import block",
     'm2_client_test', 'Guard', 'test_import_block_removed'),
    ('G09 SHOULD B: close not guarded', 'service.py',
     "GUARDED_OPS = ('measure', 'probe', 'close')", "GUARDED_OPS = ('measure', 'probe')",
     'm2_client_test', 'Guard', 'test_guard_at_close_is_an_infra_fault'),
    ('G10 SHOULD B: the client ignores a fatal close reply', 'client.py',
     "            if isinstance(rep, dict) and rep.get('fatal'):", "            if False:",
     'm2_client_test', 'Guard', 'test_guard_at_close_is_an_infra_fault'),
    ('G11 SHOULD B: serve() keeps running after a fatal reply', 'service.py',
     "        closing = msg.get('op') == 'close' or reply.get('fatal') is True",
     "        closing = msg.get('op') == 'close'",
     'm2_service_test', 'test_fatal_guard_reply_ends_serve', 'test_fatal_guard_reply_ends_serve'),
    ('G12 SHOULD B: hello reports the import block only', 'service.py',
     "'face_id_blocked': guard_problem() is None,", "'face_id_blocked': _face_id_blocked(),",
     'm2_client_test', 'Guard', 'test_hello_reports_the_guard'),
    ('G13 SHOULD B: no guard after a measure (real process, attrgetter evasion)', 'service.py',
     "        if self.guard and msg.get('op') in GUARDED_OPS:", "        if False:",
     'm2_service_test', 'test_runtime_guard_takes_the_service_down', 'test_runtime_guard_takes_the_service_down'),
    ('G14 SHOULD B: a bare getattr passes', 's41.py',
     "            elif node.id in REFLECT and id(node) not in called:", "            elif False:",
     'm2_static_test', None, 'test_review_round2_evasions'),
    ('G15 SHOULD B: attrgetter with a computed argument passes', 's41.py',
     "            if gname in GETTERS and (", "            if False and (",
     'm2_static_test', None, 'test_review_round2_evasions'),
    ('G16 SHOULD B: a process module import passes', 's41.py',
     "                if _process_module(a.name) and not spawn:", "                if False:",
     'm2_static_test', None, 'test_process_starts_flagged'),
    ('G17 SHOULD B: os.system / exec / spawn passes', 's41.py',
     "        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and \\",
     "        elif False and isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and \\",
     'm2_static_test', None, 'test_process_starts_flagged'),
    ('G18 SHOULD B: from os import system passes', 's41.py',
     "            if mod in ('os', 'posix') and any(", "            if False and any(",
     'm2_static_test', None, 'test_process_starts_flagged'),
    ('G19 SHOULD B: spawn_in_freeze covers all of shape.py', 's41.py',
     "        spawn = spawn_all or id(node) in in_freeze", "        spawn = spawn_all or 'spawn_in_freeze' in allow",
     'm2_static_test', None, 'test_process_starts_flagged'),
    ('G20 n1: the computed import passes anywhere in service.py', 's41.py',
     "    for node in (x for fn in fns for x in ast.walk(fn)):", "    for node in ast.walk(tree):",
     'm2_static_test', None, 'test_computed_import_only_in_prepare'),
    ('N4 (reviewer) n2: a wrong --parent not refused at start', 'service.py',
     "    if os.getppid() != ppid:\n        _drop_sock_dir(sock_dir)\n        raise StartRefused('the parent process is gone')",
     "    if False:\n        _drop_sock_dir(sock_dir)\n        raise StartRefused('the parent process is gone')",
     'm2_service_test', 'test_wrong_parent_refuses_at_start', 'test_wrong_parent_refuses_at_start'),
    # ---- backend order 16 Nov ~13:50 (P12 before P3): records without P3's s4.6 env fields
    ('H01 no P3: S57 required fields not checked (rules)', 'rules.py',
     "            if miss:\n                raise Defect('a missing input', f'{img.get(\"id\")}: record lacks {g} fields {miss}')",
     "            if False:\n                raise Defect('a missing input', f'{img.get(\"id\")}: record lacks {g} fields {miss}')",
     'm2_rules_test', 'NoP3', 'test_records_without_env_fields_fail_closed'),
    ('H02 no P3: S57 required fields not checked (authority)', 'rules.py',
     "            if miss:\n                raise Defect('a missing input', f'{img.get(\"id\")}: record lacks {g} fields {miss}')",
     "            if False:\n                raise Defect('a missing input', f'{img.get(\"id\")}: record lacks {g} fields {miss}')",
     'm2_authority_test', 'test_records_without_p3_env_fields', 'test_records_without_p3_env_fields'),
    # ---- 16 Nov ~17:00: the peer form (m0_peer_test) and P3's exact shot key sets
    ('F30 the client accepts an unknown peer uid', 'client.py',
     "        if uid is None or uid != os.getuid():                # P22's form (m0_peer_test)",
     "        if uid is not None and uid != os.getuid():           # P22's form (m0_peer_test)",
     'm2_service_test', 'test_client_refuses_other_uid', 'test_client_refuses_other_uid'),
    ('H03 P3 keys: n_lights_built unclassified', 'rules.py',
     ", 'rgb', 'n_lights_built'),", ", 'rgb'),",
     'm2_rules_test', 'test_p3_exact_key_sets_classified', 'test_p3_exact_key_sets_classified'),
    # ---- P13 D1 (16 Nov ~18:00): compare_shape's body (shape_body.py) and provider (providers.py)
    ('S01 D1: the abs form instead of the pair form', 'shape_body.py',
     "        y, se = S.estimate(m_ref, form='pair', f_current=cur, m_render=m_ren)",
     "        y, se = S.estimate(m_ref, form='abs', f_current=cur, m_render=m_ren)",
     'm2_shape_test', 'Body', 'test_same_points_give_current'),
    ('S02 D1: current_mm printed from the estimate, not the provider', 'shape_body.py',
     "'current_mm': _r2(cur[f])", "'current_mm': _r2(t)",
     'm2_shape_test', 'Body', 'test_pair_formula_and_scale'),
    ('S03 D1: several pairs: the first pair only', 'shape_body.py',
     "        t = math.fsum(ys[f]) / len(ys[f])", "        t = ys[f][0]",
     'm2_shape_test', 'Body', 'test_several_pairs_mean_and_se_kept'),
    ('S04 D1: a turned view is measured', 'shape_body.py',
     "    if not ok:\n        ctx.refuse(TEXT_NOT_FRONT", "    if False:\n        ctx.refuse(TEXT_NOT_FRONT",
     'm2_shape_test', 'Body', 'test_refusals_are_fixed_texts'),
    ('S05 D1: an unreliable detection is measured', 'shape_body.py',
     "    if det is None or not det.get('found'):", "    if det is None:",
     'm2_shape_test', 'Body', 'test_refusals_are_fixed_texts'),
    ('S06 D1: the record scale is not resized to the image', 'shape_body.py',
     "'res': [float(r) for r in res]}, ctx.rgb(img).shape)", "'res': [float(r) for r in res]}, None)",
     'm2_shape_test', 'Body', 'test_pair_formula_and_scale'),
    ('S07 D1: a zero scale is accepted', 'shape_body.py',
     "    if not (rules.is_num(v) and v > 0 and isinstance(res, list)",
     "    if not (rules.is_num(v) and isinstance(res, list)",
     'm2_shape_test', 'Body', 'test_scale_refusals'),
    ('S08 D1: fit_args se keys carry the targets', 'shape_body.py',
     "    fa.update({f'{f}_se_mm': out[f]['se_mm'] for f in FEATURES})",
     "    fa.update({f'{f}_se_mm': out[f]['target_mm'] for f in FEATURES})",
     'm2_shape_test', 'Body', 'test_fit_args_row'),
    ('S09 D1: f_current with extra keys accepted', 'shape_body.py',
     "    if not (isinstance(x, dict) and set(x) == set(S.OBSERVED)",
     "    if not (isinstance(x, dict) and set(x) >= set(S.OBSERVED)",
     'm2_shape_test', 'Body', 'test_bad_f_current_is_a_defect'),
    ('S10 D1: provider takes renders of several states', 'providers.py',
     "    if not rens or len({i.get('version') for i in rens}) != 1:", "    if not rens:",
     'm2_shape_test', 'Provider', 'test_refusals_and_defects'),
    ('S11 D1: provider maps the vector in another order', 'providers.py',
     "    return {f: float(y[i]) for i, f in enumerate(S.OBSERVED)}",
     "    return {f: float(y[i]) for i, f in enumerate(sorted(S.OBSERVED))}",
     'm2_shape_test', 'Provider', 'test_reads_the_render_state'),
    ('S12 D1: provider does not check the record version', 'providers.py',
     " or rec.get('version') != rens[0].get('version'):", ":",
     'm2_shape_test', 'Provider', 'test_refusals_and_defects'),
    ('S13 D1: the spec names no provider', 'registry.py',
     "types=_SHAPE_TYPES,\n                                  trusted=('f_current', 'fit_ok', 'pose_signal'),", "types=_SHAPE_TYPES,",
     'm2_shape_test', 'Spec', 'test_row_built_and_valid'),
    ('S14 D1: -0.0 printed', 'shape_body.py',
     "    return 0.0 if y == 0 else y", "    return y",
     'm2_shape_test', 'Body', 'test_no_negative_zero'),
    ('S15 D1: the provider reads the delta sums of another key', 'providers.py',
     "face_sum=state['face_delta'] or {},", "face_sum={},",
     'm2_shape_test', 'Provider', 'test_reads_the_render_state'),
    ('S17 D1: the real service measures a turned render', 'shape_body.py',
     "    if not ok:\n        ctx.refuse(TEXT_NOT_FRONT", "    if False:\n        ctx.refuse(TEXT_NOT_FRONT",
     'm2_shape_service_test', 'test_turned_render_refuses', 'test_turned_render_refuses'),
    ('S18 D1: the provider drops the face deltas', 'providers.py',
     "face_sum=state['face_delta'] or {},", "face_sum={},",
     'm2_shape_test', 'RealAuthority', 'test_f_current_is_the_live_face'),
    ('S19 D1: the provider drops the fit', 'providers.py',
     "return types.SimpleNamespace(face_start=state['face_start'], face_fit=state['face_fit'],",
     "return types.SimpleNamespace(face_start=state['face_start'], face_fit=None,",
     'm2_shape_test', 'RealAuthority', 'test_f_current_is_the_live_face'),
    # ---- P13 D2 (16 Nov ~18:10): skin_colour, compare_colour, the sclera mask (colour_body.py; registry rows)
    ('C01 D2: compare_colour reference minus render', 'colour_body.py',
     "'dL': _r2(l2[0] - l1[0])", "'dL': _r2(l1[0] - l2[0])",
     'm2_colour_test', 'Body', 'test_compare_sign_and_de2000'),
    ('C02 D2: Euclidean Lab distance for de2000', 'colour_body.py',
     "'de2000': _r2(LAB.de2000(l1, l2))", "'de2000': _r2(sum((x - y) ** 2 for x, y in zip(l1, l2)) ** 0.5)",
     'm2_colour_test', 'Body', 'test_compare_sign_and_de2000'),
    ('C03 D2: the iris stays in the sclera mask', 'colour_body.py',
     "        cv2.circle(m, (int(round(P[c][0] * 8)), int(round(P[c][1] * 8))), int(round(r * 8)), 0, -1, shift=3)",
     "        pass",
     'm2_colour_test', 'Body', 'test_sclera_reads_the_sclera_only'),
    ('C04 D2: one eye only', 'colour_body.py',
     "    for ring in (CO.EYE_R, CO.EYE_L):\n        cv2.fillPoly(m,",
     "    for ring in (CO.EYE_R,):\n        cv2.fillPoly(m,",
     'm2_colour_test', 'Body', 'test_sclera_reads_the_sclera_only'),
    ('C05 D2: the pixel floor lowered', 'colour_body.py',
     "MIN_PX = 200", "MIN_PX = 5",
     'm2_colour_test', 'Body', 'test_closed_eyes_and_small_faces_not_measured'),
    ('C06 D2: an R3a-refused region is not refused', 'colour_body.py',
     "    if region in registry.R3A_REFUSED.get(name, {}).get('region', ()):", "    if False:",
     'm2_colour_test', 'Body', 'test_r3a_refused_regions'),
    ('C07 D2: an unreliable detection is read', 'colour_body.py',
     "    if det is None or not det.get('found'):\n        ctx.refuse(TEXT_NO_FACE.format(name=short",
     "    if det is None:\n        ctx.refuse(TEXT_NO_FACE.format(name=short",
     'm2_colour_test', 'Body', 'test_no_face'),
    ('C08 D2: the ratio keys are not deferred', 'registry.py',
     "                                   deferred=R3A_REFUSED['measure.compare_colour']['keys'],\n", "",
     'm2_colour_test', 'Spec', 'test_rows_and_regions_match_api'),
    ('C09 D2: compare_colour takes records that differ in ev', 'registry.py',
     "match_groups=('light', 'ev'), status='built',", "match_groups=('light',), status='built',",
     'm2_colour_test', 'Client', 'test_ev_mismatch_refused_before_the_body'),
    ('C10 D2: skin regions read without the face-skin class', 'colour_body.py',
     "pts=det['pts'], cm=ctx.seg(img), min_px=MIN_PX)", "pts=det['pts'], cm=None, min_px=MIN_PX)",
     'm2_colour_test', 'Body', 'test_skin_class_restricts'),
    # ---- P13 batch 1 fix round 1 (16 Nov ~19:30): the review's SHOULDs 1-2 and NITs
    ('C11 fix1: canon parses without the sha check', 'canon.py',
     "        if hashlib.sha256(data).hexdigest() != FROZEN['face_landmarker'][1]:\n"
     "            raise FrozenDataError('face_landmarker: the bytes read are not the pinned bundle')\n", "",
     'm2_colour_test', 'Canon', 'test_the_sha_check_runs_before_the_parse'),
    ('C12 fix1: the sclera mask is not eroded', 'colour_body.py',
     "    m = cv2.erode(m, np.ones((3, 3), np.uint8))\n", "",
     'm2_colour_test', 'Body', 'test_the_mask_stays_off_the_lid_line'),
    ('S20 fix1: the render is measured at the reference scale', 'shape_body.py',
     "        (m_ref, det), m_ren = _measures(ctx, ref, want_det=True), _measures(ctx, ren)",
     "        (m_ref, det), m_ren = _measures(ctx, ref, want_det=True), S.measures_mm(ctx.det(ren)['pts'], "
     "_scale(ctx, ref))",
     'm2_shape_test', 'Body', 'test_unequal_scales_on_ref_and_render'),
    ('S21 fix1: the scale ignores a resized image', 'shape_body.py',
     "'res': [float(r) for r in res]}, ctx.rgb(img).shape)", "'res': [float(r) for r in res]}, None)",
     'm2_shape_test', 'Body', 'test_unequal_scales_on_ref_and_render'),
    ('S22 fix1: a reference id is taken as a render', 'providers.py',
     "        if i.get('kind') == 'reference':\n            raise rules.AgentRefusal(TEXT_RENDER_IDS",
     "        if False:\n            raise rules.AgentRefusal(TEXT_RENDER_IDS",
     'm2_shape_test', 'Provider', 'test_a_reference_given_as_a_render_is_refused'),
    ('S23 fix1: the render face key is not checked', 'providers.py',
     "        if not isinstance(shot, dict) or shot.get('face_key') != want:", "        if False:",
     'm2_shape_test', 'Provider', 'test_the_render_must_show_the_evaluated_face'),
    ('S24 fix1: the face key leaves out the template', 'providers.py',
     "    spec = {'template': (getattr(backend, 'template', None) or {}).get('id', 'template'), 'rest_sha256': ev.key,",
     "    spec = {'template': 'template', 'rest_sha256': ev.key,",
     'm2_shape_test', 'RealAuthority', 'test_f_current_is_the_live_face'),
    ('S25 fix1: fit_ok ignores a missing face_start', 'providers.py',
     "    if doc.face_start is None:", "    if False:",
     'm2_shape_test', 'Provider', 'test_fit_ok_asks_the_authority_on_the_render_state'),
    ('S26 fix1: fit_ok ignores fit_refusal', 'providers.py',
     "    return face.fit_refusal(face.canonical(doc, backend.gen)) is None", "    return True",
     'm2_shape_test', 'Provider', 'test_fit_ok_asks_the_authority_on_the_render_state'),
    ('S27 fix1: the body prints fit_args whatever fit_ok says', 'shape_body.py',
     "    if fit_ok:\n        fa =", "    if True:\n        fa =",
     'm2_shape_test', 'Body', 'test_fit_args_only_when_the_fit_is_served'),
    ('S28 fix1: a fit_ok that is not a bool is taken', 'shape_body.py',
     "    if not isinstance(fit_ok, bool):\n        raise", "    if False:\n        raise",
     'm2_shape_test', 'Body', 'test_fit_args_only_when_the_fit_is_served'),
    ('S29 fix1: fit_args is a required row', 'registry.py',
     "optional_rows=('fit_args', 'pose') + SHAPE_SKIPPABLE,", "optional_rows=('pose',) + SHAPE_SKIPPABLE,",
     'm2_shape_test', 'Body', 'test_fit_args_only_when_the_fit_is_served'),
    ('S30 fix1: fit_ok asks only fit_refusal (a loaded face passes)', 'providers.py',
     "    if doc.face_start is None:", "    if False:",
     'm2_shape_test', 'RealAuthority', 'test_fit_ok_is_false_on_loaded_faces'),
    ('S31 fix1: fit_args printed exactly when the fit is refused', 'shape_body.py',
     "    if fit_ok:\n        fa =", "    if not fit_ok:\n        fa =",
     'm2_shape_test', 'RealAuthority', 'test_an_r3a_face_prints_the_table_form_the_oracle_reads'),
    ('S32 fix1: the service prints fit_args whatever fit_ok says', 'shape_body.py',
     "    if fit_ok:\n        fa =", "    if True:\n        fa =",
     'm2_shape_service_test', 'E9R', 'test_one_image_gives_current'),
    # ---- P13 batch 2: D3 measure.light's inputs
    ('C13 D3: the triangle index buffer read one index off', 'canon.py',
     "    return V, np.asarray(idx, np.int64).reshape(N_TRIS, 3)",
     "    return V, np.roll(np.asarray(idx, np.int64), 1).reshape(N_TRIS, 3)",
     'm2_colour_test', 'Canon', 'test_canonical_triangles'),
    ('C14 D3: canonical_triangles hands out the cached array', 'canon.py',
     "    return _load()[1].copy()", "    return _load()[1]",
     'm2_colour_test', 'Canon', 'test_canonical_triangles'),
    ('L1 D3 (a): the AgX curve is not undone (display-linear luminance fitted)', 'light.py',
     "    return nh, ras[sel], scene_light(lum[sel])", "    return nh, ras[sel], lum[sel]",
     'm2_light_test', 'Body', 'test_known_lights_are_recovered'),
    ('L2: the tone curve read one node off', 'light.py',
     "    x = np.linspace(0.0, 1.0, len(curve))", "    x = np.linspace(0.0, 1.0, len(curve)) + 1 / 56",
     'm2_light_test', 'Body', 'test_the_tone_curve_is_undone'),
    ('L3 D3 (a): RATIO_CLEAR (RATIO_MIN before Round B) back at 2.5', 'light.py',
     "RATIO_CLEAR = 3.0  ", "RATIO_CLEAR = 2.5  ",
     'm2_light_test', 'Body', 'test_a_weak_key_behind_the_face_plane_is_refused'),
    ('L13 Round B: the floor of a key in front lowered to 1.2', 'light.py',
     "RATIO_MIN = 1.5  ", "RATIO_MIN = 1.2  ",
     'm2_light_test', 'Body', 'test_little_direct_light_is_not_measured'),
    ('L14 Round B: the back-light refusal gone (a side-only answer behind the face plane)', 'light.py',
     "    if abs(az) > BACK_AZ_DEG:      ", "    if abs(az) > 181.0:      ",
     'm2_light_test', 'Body', 'test_a_weak_key_behind_the_face_plane_is_refused'),
    ('L15 Round B: a side from near-even cheeks', 'light.py',
     "    if max(a, b) <= SIDE_CHEEKS * min(a, b):", "    if max(a, b) <= 1.0 * min(a, b):",
     'm2_light_test', 'Body', 'test_the_side_of_the_cheeks_and_of_an_azimuth'),
    ('L16 Round B: the side of the cheeks mirrored', 'light.py',
     "    return SIDES[0] if a > b else SIDES[2]", "    return SIDES[2] if a > b else SIDES[0]",
     'm2_light_test', 'Body', 'test_a_side_only_answer'),
    ('L17 Round B: a side-only answer keeps the azimuth of the fit', 'light.py',
     "    return None, None, None, r2, what", "    return az, el, None, r2, what",
     'm2_light_test', 'Body', 'test_a_side_only_answer'),
    ('R1 Round B read-out: a face turned past the fitted range is read', 'readout.py',
     "    return abs(yaw) <= YAW_MAX and ", "    return abs(yaw) <= 180.0 and ",
     'm2_readout_test', 'Body', 'test_refusals'),
    ('R2 Round B read-out: a face not at rest is read', 'readout.py',
     "    if any(fl.values()):", "    if False and any(fl.values()):",
     'm2_readout_test', 'Body', 'test_refusals'),
    ('R3 Round B read-out: every control printed, served or not', 'readout.py',
     "for j, n in enumerate(t['names']) if bool(t['served'][j])}", "for j, n in enumerate(t['names'])}",
     'm2_readout_test', 'Body', 'test_the_rows_are_the_tables_map'),
    ('R4 Round B read-out: the points not scaled to unit size', 'readout.py',
     "    x = x / np.sqrt((x ** 2).sum())", "    x = x / 1.0",
     'm2_readout_test', 'Body', 'test_scale_place_and_roll_drop_out'),
    ('R5 Round B read-out: the table not checked against its pin', 'readout.py',
     "        if path is None and hashlib", "        if False and hashlib",
     'm2_readout_test', 'Table', 'test_a_changed_table_refuses'),
    ('R7 Round B read-out: a face too small for the pose fit refused in camera_pose\'s words', 'readout.py',
     "PO._read(ctx, image, say=TEXT_NO_FACE.format(iid=image.id))", "PO._read(ctx, image)",
     'm2_readout_test', 'Body', 'test_refusals'),
    ('R6 Round B read-out: the pose terms left out', 'readout.py',
     "    return t['y0'] + v @ t['M'] + p @ t['C']", "    return t['y0'] + v @ t['M']",
     'm2_readout_test', 'Body', 'test_the_rows_are_the_tables_map'),
    ('L18 Round B: a weak key behind the face plane served', 'light.py',
     "(ratio >= RATIO_MIN and abs(az) <= BACK_AZ_DEG)", "(ratio >= RATIO_MIN)",
     'm2_light_test', 'Body', 'test_a_weak_key_behind_the_face_plane_is_refused'),
    ('L4: the log2 encoding of the tone curve off (its top end)', 'light.py',
     "round(math.log2(0.18) + AGX_STOPS[1], 10))", "round(math.log2(0.18) + 6.5, 10))",
     'm2_light_test', 'Body', 'test_the_tone_curve_is_undone'),
    ('L5: the LUT loader reads off the diagonal', 'light.py',
     "for k in i * (1 + size + size * size)]", "for k in i * (1 + size)]",
     'm2_light_test', 'Lut', 'test_the_loader_reads_the_neutral_axis'),
    ('L19: the LUT file\'s sha256 not checked', 'light.py',
     "    if got != sha256:\n        raise LutError(", "    if False:\n        raise LutError(",
     'm2_light_test', 'Lut', 'test_the_loader_refuses_other_files'),
    ('L20: the curve read from the LUT not checked against its pin', 'light.py',
     "    if curve_sha256(c) != AGX_CURVE_SHA256:", "    if False:",
     'm2_light_test', 'Lut', 'test_the_curve_pin'),
    ('L21: without the LUT, the image read before the refusal', 'light.py',
     "    curve_nodes()\n    cheeks = {}", "    cheeks = {}",
     'm2_light_test', 'Lut', 'test_without_the_lut_every_call_is_refused'),
    ('L22: $CHARGEN_AGX_LUT not read', 'light.py',
     "    p = os.environ.get(AGX_LUT_ENV)", "    p = None",
     'm2_light_test', 'Lut', 'test_where_the_lut_is_looked_for'),
    ('L6 D3 (a): the elevation served after the fresh held-out failed it', 'light.py',
     "'key_el_deg': None,", "'key_el_deg': _r(_el, 1),",
     'm2_light_test', 'Body', 'test_elevation_is_never_served'),
    # ---- P13 batch 2: D4 measure.camera_pose
    ('P1 D4: roll read with the wrong sign', 'pose.py',
     "    u = -R[1]  ", "    u = R[1]  ",
     'm2_pose_test', 'Body', 'test_signs_on_the_image'),
    ('P2 D4: yaw read with the wrong sign', 'pose.py',
     "    yaw = math.degrees(math.atan2(d[0], d[2]))", "    yaw = math.degrees(math.atan2(-d[0], d[2]))",
     'm2_pose_test', 'Body', 'test_signs_on_the_image'),
    ('P3 D4: the sensor read over the image width (not P4\'s sensor_fit VERTICAL)', 'pose.py',
     "    f = NOMINAL_FOCAL_MM * H / SENSOR_H_MM", "    f = NOMINAL_FOCAL_MM * W / SENSOR_H_MM",
     'm2_pose_test', 'Body', 'test_known_views_at_the_nominal_lens'),
    ('P4 D4: the iris points fitted (the last 468 of 478)', 'pose.py',
     "np.float64)[:n]", "np.float64)[-n:]",
     'm2_pose_test', 'Body', 'test_known_views_at_the_nominal_lens'),
    ('P5 D4: the poor-fit refusal gone', 'pose.py',
     "    if not spread > 0 or float(", "    if False and float(",
     'm2_pose_test', 'Body', 'test_a_failed_fit_is_refused'),
    ('P6 D4: FIT_MAX loosened', 'pose.py',
     "FIT_MAX = 0.15", "FIT_MAX = 0.2",
     'm2_pose_test', 'Body', 'test_fit_max_boundary'),
    ('P7 D4: a distance number served', 'pose.py',
     "'roll_deg': _r(roll), 'distance_m': None,", "'roll_deg': _r(roll), 'distance_m': 1.5,",
     'm2_pose_test', 'Body', 'test_distance_and_focal_are_never_numbers'),
    ('P8 D4: a face not found reliably is measured', 'pose.py',
     "    if det is None or not det.get('found'):", "    if det is None:",
     'm2_pose_test', 'Body', 'test_no_face_is_refused'),
    ('P10 Round B: the fit\'s own pitch served, not the line', 'pose.py',
     "    p = PITCH_OFFSET_DEG + PITCH_SLOPE * raw", "    p = raw",
     'm2_pose_test', 'Pitch', 'test_the_line'),
    ('P21 Round B: the pitch served beyond its yaw limit', 'pose.py',
     "    if not abs(yaw) <= PITCH_YAW_MAX:\n        return None\n    gap", "    if False:\n        return None\n    gap",
     'm2_pose_test', 'Pitch', 'test_none_beyond_the_yaw_limit'),
    ('P22 Round B: the pitch served with the lips apart', 'pose.py',
     "    if gap is None or not gap <= LIP_REST_M:", "    if gap is None:",
     'm2_pose_test', 'Pitch', 'test_none_with_the_lips_apart'),
    ('P23 Round B: a pitch outside the range clipped, not None', 'pose.py',
     "    return p if PITCH_RANGE[0] <= p <= PITCH_RANGE[1] and math.isfinite(p) else None",
     "    return min(max(p, PITCH_RANGE[0]), PITCH_RANGE[1])",
     'm2_pose_test', 'Pitch', 'test_none_outside_the_range'),
    ('P9 D4: the face centre at the canonical origin', 'pose.py',
     "    d = -R.T @ tv[:, 0] - ctr", "    d = -R.T @ tv[:, 0]",
     'm2_pose_test', 'Body', 'test_known_views_at_the_nominal_lens'),
    # ---- P13 batch 2 fix round (review of 17 Nov 02:38): its MUST, SHOULDs and mutant gaps
    ('L7 M1: the per-triangle light sums read as pixel counts', 'light.py',
     "    Ss, Sss, Ssy = c @ S, c @ (S * S), s @ S", "    Ss, Sss, Ssy = c @ S, c @ (S * S), c @ S",
     'm2_light_test', 'Body', 'test_fit_matches_the_per_pixel_fit'),
    ('L8 M1: the total sum of squares taken about zero', 'light.py',
     "float((y * y).sum()), float(((y - y.mean()) ** 2).sum())", "float((y * y).sum()), float((y * y).sum())",
     'm2_light_test', 'Body', 'test_fit_matches_the_per_pixel_fit'),
    ('L9 R3: the raster drawn near to far (the far triangle wins)', 'light.py',
     "    for t in np.argsort(-depth, kind='stable'):\n        cv2.fillConvexPoly(ras",
     "    for t in np.argsort(depth, kind='stable'):\n        cv2.fillConvexPoly(ras",
     'm2_light_test', 'Body', 'test_the_nearest_triangle_wins'),
    ('L10 R6: the fine grid\'s azimuth wrap dropped', 'light.py',
     "    az = (a0 + off + 180.0) % 360.0 - 180.0", "    az = a0 + off",
     'm2_light_test', 'Body', 'test_an_azimuth_near_180'),
    ('L11 R7: the Rec.709 weights reversed', 'light.py',
     "REC709 = (0.2126, 0.7152, 0.0722)", "REC709 = (0.0722, 0.7152, 0.2126)",
     'm2_light_test', 'Body', 'test_a_coloured_face'),
    ('L12 R4: the face-skin class not ANDed (every pixel skin)', 'light.py',
     "    masks = CO.region_masks(det['pts'], ctx.seg(image), shape)",
     "    masks = CO.region_masks(det['pts'], np.full(shape, CO.FACE_SKIN, np.uint8), shape)",
     'm2_light_test', 'Body', 'test_skin_only'),
    ('P11 S1: the small-face refusal gone', 'pose.py',
     "    if sized and float(np.ptp(pts, 0).max()) < MIN_FACE_FRAC * H:",
     "    if False and float(np.ptp(pts, 0).max()) < MIN_FACE_FRAC * H:",
     'm2_pose_test', 'Body', 'test_a_small_face_is_refused'),
    ('P12 S1: MIN_FACE_FRAC loosened', 'pose.py',
     "MIN_FACE_FRAC = 0.06", "MIN_FACE_FRAC = 0.04",
     'm2_pose_test', 'Body', 'test_a_small_face_is_refused'),
    ('P13 S1: an OpenCV error in the fit raised, not a failed fit', 'pose.py',
     "    except cv2.error:", "    except ZeroDivisionError:",
     'm2_pose_test', 'Body', 'test_a_failed_pnp_is_a_failed_fit'),
    ('R1 N1: the always-None type accepts a number', 'rules.py',
     "    'none': lambda x: x is None,", "    'none': lambda x: x is None or is_num(x),",
     'm2_light_test', 'Spec', 'test_the_row'),
]


PATCH_MARK = 'self.measures = None'                          # backend_measure.patch's first hunk


def bk(f):
    """The backup file name of a mutated file (backend.py lives one level up)."""
    return f.replace('../', 'up__').replace('/', '__')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def tree_files():
    out = set()
    for d, dirs, fs in os.walk(SS):
        dirs[:] = [x for x in dirs if x != '__pycache__']
        out |= {os.path.relpath(os.path.join(d, f), SS) for f in fs}
    return out


def run_target(mod, k, tmp_parent):
    tmp = tempfile.mkdtemp(prefix='mut-', dir=tmp_parent)
    env = dict(os.environ, TMPDIR=tmp)
    cmd = [sys.executable, '-I', '-B', '-W', 'ignore::ResourceWarning', RUN, '--one', mod] + ([k] if k else [])
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
    res = None
    for line in p.stdout.splitlines():
        if line.startswith('@@M2_RESULT@@ '):
            res = json.loads(line[len('@@M2_RESULT@@ '):])
    left = []
    for d, dirs, fs in os.walk(tmp):
        left += [os.path.relpath(os.path.join(d, x), tmp) for x in fs + dirs]
    shutil.rmtree(tmp, ignore_errors=True)
    return res, p.returncode, round(time.time() - t, 2), left, p.stderr[-1500:]


def classify(res, rc):
    if res is None:
        return 'error'
    if res['failures'] > 0:
        return 'assertion'
    if res['errors'] > 0 or rc != 0:
        return 'error'
    return 'survived'


def main(argv):
    out_json = argv[argv.index('--json') + 1] if '--json' in argv else None
    only = argv[argv.index('-k') + 1] if '-k' in argv else None
    tmp_parent = tempfile.mkdtemp(prefix='p12mut-', dir=os.environ.get('TMPDIR') or None)
    backup = os.path.join(tmp_parent, 'backup')
    marker = os.path.join(HERE, '.m2_mutate_marker.json')
    if os.path.exists(marker):                       # a killed run: restore and stop
        m = json.load(open(marker))
        shutil.copyfile(m['backup'], m['file'])
        ok = sha(m['file']) == m['sha']
        os.unlink(marker)
        print(f'restored {os.path.basename(m["file"])} from a killed run: sha {"ok" if ok else "MISMATCH"}')
        return 2

    def on_term(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, on_term)

    mutants = [m for m in MUTANTS if only is None or only in m[0]]
    patched = PATCH_MARK in open(os.path.join(SS, 'backend.py'), encoding='utf-8').read()
    skipped = [m[0] for m in mutants if m[1] == '../backend.py' and not patched]
    mutants = [m for m in mutants if m[0] not in skipped]
    for mid in skipped:
        print(f'{mid}: not run (needs backend_measure.patch applied)', flush=True)
    files = sorted({m[1] for m in mutants})
    os.makedirs(backup)
    orig = {}
    for f in files:
        p = os.path.join(MEAS, f)
        orig[f] = sha(p)
        shutil.copyfile(p, os.path.join(backup, bk(f)))
    before = tree_files()
    results = {'baseline': {}, 'mutants': [], 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'patched': patched,
               'not_run': skipped}
    for mod, k in sorted({(m[4], m[5]) for m in mutants}, key=lambda x: (x[0], x[1] or '')):
        res, rc, secs, left, err = run_target(mod, k, tmp_parent)
        ok = res is not None and rc == 0 and res['failures'] == 0 and res['errors'] == 0 and res['ran'] > 0
        results['baseline'][f'{mod} {k or ""}'.strip()] = {'ok': ok, 'ran': res and res['ran'], 'seconds': secs,
                                                           'leftover': left}
        print(f'baseline {mod} {k or ""}: {"ok" if ok else "FAILED"} ran {res and res["ran"]} ({secs} s)', flush=True)
        if not ok or left:
            print(err)
            return 3
    try:
        for mid, f, old, new, mod, k, expect in mutants:
            p = os.path.join(MEAS, f)
            src = open(p, encoding='utf-8').read()
            n = src.count(old)
            if n != 1:
                results['mutants'].append({'id': mid, 'status': f'not applied: old text found {n} times'})
                print(f'{mid}: NOT APPLIED ({n} matches)', flush=True)
                continue
            with open(marker, 'w') as fh:
                json.dump({'file': p, 'sha': orig[f], 'backup': os.path.join(backup, bk(f))}, fh)
            try:
                with open(p, 'w', encoding='utf-8') as fh:
                    fh.write(src.replace(old, new))
                assert sha(p) != orig[f]
                res, rc, secs, left, err = run_target(mod, k, tmp_parent)
            finally:
                shutil.copyfile(os.path.join(backup, bk(f)), p)
                restored = sha(p) == orig[f]
                if restored:
                    os.unlink(marker)
            if not restored:
                print(f'{mid}: RESTORE FAILED: {f}', flush=True)
                return 4
            kind = classify(res, rc)
            failed = (res or {}).get('failed', [])
            by_expected = any(expect in t for t in failed)
            extra = sorted(tree_files() - before)
            row = {'id': mid, 'file': f, 'target': f'{mod} {k or ""}'.strip(), 'kill': kind,
                   'by_expected_test': by_expected, 'failures': (res or {}).get('failures'),
                   'errors': (res or {}).get('errors'), 'ran': (res or {}).get('ran'), 'failed': failed[:6],
                   'seconds': secs, 'restored': restored, 'leftover_tmp': left, 'leftover_tree': extra}
            results['mutants'].append(row)
            print(f'{mid}: {kind}{" (expected test)" if by_expected else " (NOT the expected test)"} '
                  f'fail {row["failures"]} err {row["errors"]} ({secs} s)', flush=True)
            if extra or left:
                print(f'  LEFTOVER files: tree {extra} tmp {left}', flush=True)
                return 5
    finally:
        for f in files:
            p = os.path.join(MEAS, f)
            if sha(p) != orig[f]:
                shutil.copyfile(os.path.join(backup, bk(f)), p)
        if os.path.exists(marker) and all(sha(os.path.join(MEAS, f)) == orig[f] for f in files):
            os.unlink(marker)
    final = {f: sha(os.path.join(MEAS, f)) == orig[f] for f in files}
    good = [r for r in results['mutants'] if r.get('kill') == 'assertion' and r.get('by_expected_test')]
    results['summary'] = {'mutants': len(results['mutants']), 'killed_by_assertion_expected': len(good),
                          'killed_by_assertion': sum(r.get('kill') == 'assertion' for r in results['mutants']),
                          'killed_by_error': sum(r.get('kill') == 'error' for r in results['mutants']),
                          'survived': sum(r.get('kill') == 'survived' for r in results['mutants']),
                          'not_applied': sum('status' in r for r in results['mutants']),
                          'files_restored_byte_exact': final, 'tree_unchanged': tree_files() == before,
                          'finished': time.strftime('%Y-%m-%d %H:%M:%S')}
    shutil.rmtree(tmp_parent, ignore_errors=True)
    print(json.dumps(results['summary'], indent=1))
    if out_json:
        with open(out_json, 'w') as fh:
            json.dump(results, fh, indent=1)
    return 0 if all(final.values()) and results['summary']['tree_unchanged'] else 6


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
