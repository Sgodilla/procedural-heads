"""R2h-a's mutant run: each mutant edits one source file of the package in place, runs one test file in a fresh
`python -I -B` process, and is restored byte-exact (sha256 checked) before the next; kills are counted by reason:
'assertion' (the run reports failures and no errors), 'error' (errors only), 'mixed', or 'survived'. Before and after
every mutant the tree's `git status --porcelain --untracked-files=all` must be the same (no leftover file can fake a
kill or survive into the next mutant), and each test file must pass unmutated first.

    nice -n 19 ~/venvs/chargen-model/bin/python -I -B design/primitives/r2/tests/oracle_mutants.py \\
        --tmp /var/tmp/<ext4 folder> --out <result.json> [--only ID,...]
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))     # the worktree root
R2 = 'design/primitives/r2/'
TO, TS, TT = R2 + 'tests/test_oracle_r2.py', R2 + 'tests/test_oracle_score.py', R2 + 'tests/test_oracle_tools.py'
OR, OC, OS, OT = R2 + 'oracle_r2.py', R2 + 'oracle_cells.py', R2 + 'oracle_score.py', R2 + 'oracle_tables.py'
OP, OD = R2 + 'oracle_ports.py', R2 + 'oracle_dev.py'
CV, CB, NC = R2 + 'oracle_conventions.py', R2 + 'oracle_calib.py', R2 + 'oracle_noise_calib.py'

MUTANTS = [
    # ---- the first build's 30 (re-targeted where the fix round changed the text; 'b:' = the first build's id)
    ('rotation_sign', OR, "Mod(Expr('+', _d(az[1], az[0]), half)", "Mod(Expr('+', _d(az[0], az[1]), half)", TO,
     'P3: the HDRI rotation sign flipped'),
    ('rotation_flat_angle', OR, "            If(AngAbs(_d(*az)),", "            If(Abs(_d(*az)),", TO,
     'the rotation gate compares azimuths without folding them onto the circle'),
    ('face_gate_removed', OR,
     "        out.append(If(Abs(d), Expr('*', K('k: face.adjust'), Ref('s', f, 'se_mm')),\n"
     "                      [Call(f'face.adjust_{f}', {'delta_mm': Clip(step, f'face.adjust_{f}', 'delta_mm')})]))",
     "        out.append(Call(f'face.adjust_{f}', {'delta_mm': Clip(step, f'face.adjust_{f}', 'delta_mm')}))", TO,
     'C5: every printed feature edited, no K x se_mm gate'),
    ('face_delta_sign', OR, "        d = _d(Ref('s', f, 'target_mm'), Ref('s', f, 'current_mm'))",
     "        d = _d(Ref('s', f, 'current_mm'), Ref('s', f, 'target_mm'))", TO, 'the face correction sign flipped'),
    ('face_clip_removed', OR, "[Call(f'face.adjust_{f}', {'delta_mm': Clip(step, f'face.adjust_{f}', 'delta_mm')})]",
     "[Call(f'face.adjust_{f}', {'delta_mm': step})]", TO, 'a delta outside api.json\'s range is sent'),
    ('tone_pick_first', OR, "            Assign('tv', At(tones(), ArgMin('es'))),", "            Assign('tv', At(tones(), 0)),",
     TO, '16 Nov: the first tone in enum order, not the argmin of dE2000'),
    ('texture_call_added', OR, "        out += [Call('skin.set_tone', {'tone': t}),",
     "        out += [Call('skin.set_texture', {'index': Given(j, 'task')}), Call('skin.set_tone', {'tone': t}),", TO,
     '16 Nov: the oracle sets the texture index (it must keep the start\'s)'),
    ('hdri_pick_first', OR, "            Assign('hv', At('h', ArgMin('eh'), 0)),", "            Assign('hv', At('h', 0, 0)),",
     TO, 'the first listed HDRI (id order, P3), not the argmin by light'),
    ('skin_trial_own_view', OR, "                Call('render', {'views': [MATCH], 'tier': 'P1'}, assign=f'rs{j}'),",
     "                Call('render', {'views': [AGENT_VIEW], 'tier': 'P1'}, assign=f'rs{j}'),", TO,
     '09:17: a compare_colour reads the agent\'s own view, not match:ref1'),
    ('camera_fix_sign', OR, "_d(Ref(REF_POSE, 'yaw_deg'), Ref('ph', 'yaw_deg'))",
     "_d(Ref('ph', 'yaw_deg'), Ref(REF_POSE, 'yaw_deg'))", TO, 'the camera yaw correction sign flipped'),
    ('retry_twice', OR,
     "                if self.retried:\n                    return self._fail(f'step {i} ({PHASES[i]}) failed twice')",
     "                if self.retried and self.i < 0:\n"
     "                    return self._fail(f'step {i} ({PHASES[i]}) failed twice')", TO,
     'the stopping rule: a step retried without limit'),
    ('budget_check_removed', OR,
     "        if self.units + u > BUDGET:\n            return self._fail(f'step {i} ({PHASES[i]}) needs",
     "        if self.units + u > BUDGET * 2:\n            return self._fail(f'step {i} ({PHASES[i]}) needs", TO,
     'retries may plan past the 24-unit budget'),
    ('feature_row_needs_no_target', OR, """+ f + r'[\\'"]?\\s*[:=]\\s*\\{?[^\\n{}]*\\btarget_mm\\b', re.M)""",
     """+ f + r'[\\'"]?\\s*[:=]', re.M)""", TO,
     'b: weak_regex_loose, re-targeted: any "<feature>:" line (a note) read as a feature row'),
    ('iris_allowed', OR, "EYES_OPS = ('eyes.set_sclera_brightness',)",
     "EYES_OPS = ('eyes.set_sclera_brightness', 'eyes.set_iris_colour')", TO, 'Q5: an iris row allowed'),
    ('c13_stop_5pc', OR, 'REFUSAL_STOP = 0.02', 'REFUSAL_STOP = 0.05', TO, 'C13: the 2 % refusal stop loosened'),
    ('undo_after_edit', OR,
     "        return [[Call('doc.undo', {'cells': Lit(1, 'api default: doc.undo.cells')}), edit] + after], \\\n"
     "            {'undo_kind': 'instructed'}",
     "        return [[edit, Call('doc.undo', {'cells': Lit(1, 'api default: doc.undo.cells')})] + after], \\\n"
     "            {'undo_kind': 'instructed'}",
     TO, 'R-5: the instructed undo after the edit'),
    ('frozen_standin_allowed', OT, '    if frozen:\n        if STANDIN:', '    if frozen:\n        if not STANDIN:', TO,
     'Q7: stand-in K and noise allowed in frozen mode'),
    ('sclera_gain_sign', OR, "                      '-', Ref('gs', 'gain'),", "                      '+', Ref('gs', 'gain'),",
     TO, 'the sclera step sign flipped'),
    ('c5_reassigned_still_printed', OC, "        seen_printed = (seen_printed - made) | printed(step)",
     "        seen_printed = (seen_printed - made) | printed(step) | made", TO,
     'b: c5_same_step_allowed, re-targeted: a reassigned variable still counts as printed'),
    ('s_hair_nonzero_r3a', OS, "            inp['s_hair'], inp['makeup_extra'] = 0.0, 0",
     "            inp['s_hair'], inp['makeup_extra'] = 0.5, 0", TS, 'Q8 (i): s_hair is not 0 in r3a'),
    ('s_hair_default_outside_r3a', OS,
     "        elif 's_hair' not in inp:\n            raise KeyError('the reward inputs lack s_hair (fail closed)')",
     "        elif 's_hair' not in inp:\n            inp['s_hair'] = 0.0", TS, 'Q8 (i): s_hair defaults to 0 outside r3a'),
    ('s_hair_construction_check', OS, "        if mode != 'r3a' and 's_hair' not in provides:",
     "        if mode != 'r3a' and 's_hair' not in provides and False:", TS,
     'Q8 (i): a non-r3a score_fn without s_hair is built'),
    ('s_fixed_abs', OS, '        self.s_fixed = S_FIXED_MM_R3A', "        self.s_fixed = RW.S_FIXED_MM['abs']", TS,
     'Q8 (ii): S_FIXED_MM 1.10 (the abs form), not 0.90'),
    ('makeup_assert_removed', OS, "            if inp.get('makeup_extra', 0) != 0:",
     "            if inp.get('makeup_extra', 0) != 0 and False:", TS, 'Q8: makeup_extra not asserted 0'),
    ('n1_input_check_removed', OS, '        return [k for k in keys if k in inp and not finite(inp[k])',
     '        return [k for k in keys if k in inp and False', TS,
     'b: re-targeted (the NO_CAP clause; P25: the shared _nonfinite): N1: a non-finite reward input is scored'),
    ('p25_validity_skipped', OS, '        valid, _ = RW.validity(inp)\n', '        valid = True\n', TS,
     'P25 item 5: an invalid episode with a None term scores None, not R_FAIL'),
    ('p25_term_n1_before_validity', OS, '        if valid:                       # P25 item 5',
     '        if True:                        # P25 item 5', TS,
     'P25 item 5: the terms\' N1 also runs on invalid episodes (None instead of R_FAIL)'),
    ('p25_validity_n1_dropped', OS, '        nf = self._nonfinite(inp, VALIDITY_NUMERIC)\n',
     '        nf = []\n', TS, 'P25 item 5: a non-finite validity input is not N1'),
    ('filter_keeps_all', OS, '        (kept if target_of(t) in gains else dropped).append(t)', '        kept.append(t)', TS,
     'b: exclusion_not_counted, replaced (SHOULD 11): a target without a gain stays in the task list'),
    ('gain_mean', OS, '    gains = {t: statistics.median(v) for t, v in by.items()}',
     '    gains = {t: statistics.mean(v) for t, v in by.items()}', TS, 'Q8 (ii): the mean, not the median'),
    ('calib_circular_unfolded', CB, '        return [fold(v - c) for v in d], n - 1', '        return [v - c for v in d], n - 1',
     TT, 'b: repeat_sd_linear_az, replaced (SHOULD 12): the azimuth residuals not folded onto the circle'),

    # ---- the reviewer's 10 survivors (their strings; 'eq' = the same fault on the fix round's text)
    ('rev_R02_c13_ok_always', OR, "'c13_ok': n <= TOKEN_BOUND}", "'c13_ok': True}", TO,
     'C13: a record over 16,000 tokens is marked ok (kept)'),
    ('rev_R07_trial_rotation_kept', OR,
     "out += [Call('env.set_hdri', {'hdri_id': At('h', j, 0), 'rotation_deg': Lit(0.0, ROT0)}),",
     "out += [Call('env.set_hdri', {'hdri_id': At('h', j, 0)}),", TO,
     'env trials keep a prior rotation (KEEP) instead of setting 0'),
    ('rev_R09_eq_if_body_unchecked', OC, "check('a C5 decision', reads(s))",
     "check('a C5 decision', reads(s.lhs) | reads(s.rhs))", TO, 'C5 check ignores what an If body reads'),
    ('rev_R11_pin_delta_unchecked', OS, " or RW.DELTA_MM != DELTA_MM_R3A:", ":", TS,
     'score_fn does not refuse a moved DELTA_MM'),
    ('rev_R15_dev_episode_unstamped', OD,
     "rec = {'not_for_training': True, 'dev': True, 'standins': list(STANDINS), 'start': start, 'target': target,",
     "rec = {'dev': True, 'standins': list(STANDINS), 'start': start, 'target': target,", TT,
     'a dev full-episode record loses its not_for_training stamp'),
    ('rev_R16_sources_pins_unchecked', OT,
     "        out += [f'source pin {k!r} is None' for k, v in SOURCES.items() if v is None]", "        out += []", TT,
     'frozen mode accepts None source pins (STANDIN False)'),
    ('rev_R17_frozen_mode_never', OR, "    return INP.summary().get('mode') == 'frozen'", '    return False', TO,
     'OraclePolicy default never sees frozen mode'),
    ('rev_R18_score_frozen_default_false', OS,
     "frozen = (INP.summary().get('mode') == 'frozen') if frozen is None else frozen",
     'frozen = False if frozen is None else frozen', TS, 'score_fn default never sees frozen mode'),
    ('rev_R19_eq_small_status_ignores_failures', OP, "'done' if (rec['cells_failed'] == 0 and rec['submitted']",
     "'done' if (rec['submitted']", TO, 'a small task with a failed cell is done'),
    ('rev_R22_turn_cap_off_by_one', OP, 'if self.n_model_turns >= self.turn_cap:',
     'if self.n_model_turns > self.turn_cap:', TO, 'the step API allows one turn past the cap'),

    # ---- fix round 1: MUST 1 (the submit's result)
    ('M1_step_submit_ok_always', OP, "self.submitted, self.submit_ok = True, bool(r['ok'])",
     "self.submitted, self.submit_ok = True, True", TO, 'StepEpisode records a refused submit as accepted'),
    ('M1_stamp_ignores_submit_ok', OP, " and rec.get('submit_ok') is True and bool(rec['c13_ok'])",
     " and bool(rec['c13_ok'])", TO, 'kept without an accepted submit'),
    ('M1_policy_ignores_submit', OR,
     "oracle_failed.\"\"\"\n        self.pending = None\n        self.submit_ok = bool((last or {}).get('ok'))\n"
     "        if self.status == 'running':\n            if self.submit_ok:\n                self.status = 'done'",
     "oracle_failed.\"\"\"\n        self.pending = None\n        self.submit_ok = bool((last or {}).get('ok'))\n"
     "        if self.status == 'running':\n            if True:\n                self.status = 'done'", TO,
     'the policy calls a refused submit done'),
    ('M1_small_ignores_submit_ok', OP, " and rec['submit_ok'] is True\n", "\n", TO,
     'a small task with a refused submit is done'),
    ('M1_validity_hook_ignored', OP, "        ok = ok and v is True", "        ok = ok", TO,
     'the validity hook is called but not required'),
    # MUST 2 (conventions and the printed-feature guard)
    ('M2_no_feature_guard', OR, "                elif not self.features:\n                    return self._fail(",
     "                elif not self.features and False:\n                    return self._fail(", TO,
     'compare_shape rows the oracle cannot read give a zero-edit episode'),
    ('M2_conventions_pass_unchecked', OT,
     "    if key == 'conventions' and not (isinstance(payload, dict) and payload.get('passed') is True):",
     "    if False:", TT,
     'a failing conventions result can be pinned'),
    ('M2_conv_slope_gate_loose', CV, 'abs(b - 1.0) <= max(K_CONV * se, MIN_TOL)',
     'abs(b - 1.0) <= max(K_CONV * se, MIN_TOL) + 1.0', TT, 'the conventions slope gate is not its own fit'),
    ('M2_conv_face_sign_dropped', CV, "\n              and all(v is not None and v > 0 for v in each.values()))", ")",
     TT, 'a sign flip on one face is averaged away by the pool'),
    ('M2_conv_features_equal_dropped', CV, "'passed': bool(want) and got == want}", "'passed': bool(want)}", TT,
     'printed_features may miss result rows'),
    ('M2_conv_sign_any_face', CV, 'and all(v is not None and v > 0 for v in each.values()))',
     'and any(v is not None and v > 0 for v in each.values()))', TT, 'a slope sign holding on one face passes'),
    ('M2_calib_light_sweep_linear', NC, "'measure.light', None, 'key_az_deg', AGENT_VIEW, 'linear_circular'),",
     "'measure.light', None, 'key_az_deg', AGENT_VIEW, 'linear'),", TT,
     'SHOULD 12: the light sweep residuals taken off the circle'),
    # SHOULD 3 (C5 tightening)
    ('S3_call_reads_unchecked', OC, "                check(s.name, reads(s))", "                pass", TO,
     'a Call may read a name not visible at that point'),
    ('S3_rebind_keeps_visible', OC, "            visible.discard(var)", "            pass", TO,
     'a name reassigned in a cell stays visible'),
    ('S3_nonprinting_assign_allowed', OC, "if s.name != 'render' and not prints_result(s):", "if False:", TO,
     'a non-printing assigning call is allowed'),
    ('S3_if_body_assign_allowed', OC, "                    if c.assign:\n", "                    if False:\n", TO,
     'an If body may assign'),
    ('S3_given_allowed', OC, "            out.append(f'step {i}: a Given value ({x.v!r}) in a full plan')",
     "            pass", TO, 'Given allowed in a full plan'),
    ('S3_literals_unchecked', OR,
     "    out += c5_problems(plan) + given_problems(plan) + literal_problems(plan, query)",
     "    out += c5_problems(plan) + given_problems(plan)", TO, 'string literals may carry hidden choices'),
    ('S3_find_query_free', OR,
     "                    if not isinstance(v, str) or (query is not None and v != query):",
     "                    if not isinstance(v, str):", TO, 'the find query need not be the task\'s light words'),
    ('S3_texture_allowed_in_full', OR, "FULL_REFUSED = {'skin.set_texture':", "FULL_REFUSED = {'skin.set_texture_x':",
     TO, 'skin.set_texture allowed in a full plan'),
    # SHOULD 4 (printed bases)
    ('S4_sclera_base_api_default', OR, "'-', Ref('gs', 'gain'),",
     "'-', Lit(1.0, 'api default: eyes.set_sclera_brightness.gain'),", TO,
     'the sclera correction starts from the api default, not the printed gain'),
    # SHOULD 5 / 6
    ('S5_query_first_word', OR, "            q = m.group(1).strip()", "            q = m.group(1).strip().split()[0]",
     TO, 'the light query is not the task\'s whole light words'),
    ('S6_pick_by_az_and_ratio', OR,
     "        err = [Abs(_d(Ref(_lh(j), TRIAL_KEY), Ref(REF_LIGHT, TRIAL_KEY))) if j in have else NoReading()",
     "        err = [Expr('+', AngAbs(_d(Ref(_lh(j), 'key_az_deg'), Ref(REF_LIGHT, 'key_az_deg'))), "
     "Abs(_d(Ref(_lh(j), TRIAL_KEY), Ref(REF_LIGHT, TRIAL_KEY)))) if j in have else NoReading()", TO,
     'the HDRI pick weighs the azimuth the rotation fixes (R2h-real: re-targeted to the key/fill ratio pick)'),
    # SHOULD 7, 9, 10, 11, 13 and the NITs
    ('S7_kept_without_trust', OP, "    rec['kept'] = ok and trusted", "    rec['kept'] = ok", TO,
     'kept with stand-in tables or outside frozen mode'),
    ('S7_small_kept_not_frozen', OP, "    rec['kept'] = rec['kept_if_frozen'] and frozen",
     "    rec['kept'] = rec['kept_if_frozen']", TO, 'a small task kept outside frozen mode'),
    ('S9_sha_unchecked', OT, "    if sha != pin['sha256']:", "    if False:", TT, 'a pinned JSON loads without its sha'),
    ('S9_names_unchecked', OT, "    if not isinstance(got, dict) or sorted(got) != sorted(PROVIDES[key]):",
     "    if not isinstance(got, dict):", TT, 'a pinned JSON may provide other names'),
    ('S9_provenance_unchecked', OT, "                if src == 'standin' or n not in PROVIDES.get(src, ())]",
     "                if False]", TT, 'a stand-in value may serve frozen mode'),
    ('S10_standin_runs_count', OS, "    if r.get('tables_standin') is not False:", "    if False:", TS,
     'oracle gains from stand-in-table runs'),
    ('S10_frozen_foreign_allowed', OS, "    if bad and frozen:", "    if bad and False:", TS,
     'frozen mode drops foreign runs silently'),
    ('S11_unfiltered_allowed', OS, "        if unscored:\n", "        if unscored and False:\n", TS,
     'an unfiltered task list is accepted'),
    ('S13_n_retries_dropped', OP, "    rec['n_retries'] = info.get('n_retries', 0)", "    rec['n_retries'] = 0", TO,
     'n_retries not at the record\'s top level'),
    ('nit_c13_not_on_export', OP, "counter.add_record(stratum, export(rec) if export else rec['messages'])",
     "counter.add_record(stratum, rec['messages'])", TO, 'C13 counted on the oracle\'s record, not the export'),
    ('nit_c13_latch_released', OR, "            self.latched.add(stratum)", "            pass", TO,
     'a stopped stratum restarts when its share drops'),
    ('nit_c13_latch_not_enforced', OR, "        if stratum in self.latched:\n            raise RuntimeError",
     "        if False:\n            raise RuntimeError", TO, 'add() on a stopped stratum is accepted'),
    ('nit_listed_any_line', OR, """_LISTED_RE = re.compile(r'^\\s*[\\'"]?' + LISTED + r'[\\'"]?\\s+(\\d+)\\s*$', re.M)""",
     """_LISTED_RE = re.compile(LISTED + r'\\D*(\\d+)')""", TO, 'a note line counts as the listing length'),
    ('nit_no_cap_any_inf', OS, "and not (k in NO_CAP and isinstance(inp[k], float) and inp[k] == math.inf)",
     "and not (k in NO_CAP and isinstance(inp[k], float))", TS, 'wall_cap_s -inf or NaN scored'),
    ('nit_dev_find_not_normalised', OD,
     "rows = sorted((h for h in STANDIN_HDRIS if q in norm(h[0]) or q in norm(h[1])), key=lambda h: h[0])",
     "rows = sorted((h for h in STANDIN_HDRIS if q in h[0] or q in h[1]), key=lambda h: h[0])", TT,
     'the dev find stand-in does not normalise _ / space'),
    # ---- fix1b (12:58 measured step sizes; 13:0x items 1, 3, 5, 6)
    ('f1b_sclera_slope_multiplied', OR, "Expr('/', Ref('ce', 'dL'), K('slope: eyes.set_sclera_brightness.gain dL'))",
     "Expr('*', Ref('ce', 'dL'), K('slope: eyes.set_sclera_brightness.gain dL'))", TO,
     'the sclera step multiplies by the slope'),
    ('f1b_sclera_slope_wrong_name', OR, "Expr('/', Ref('ce', 'dL'), K('slope: eyes.set_sclera_brightness.gain dL'))",
     "Expr('/', Ref('ce', 'dL'), K('slope: skin.set_tone_offset.lighter_share dL'))", TO,
     'the sclera step uses another argument\'s slope (the stand-in 100, not the measured one)'),
    ('f1b_face_slope_multiplied', OR, "        step = Expr('/', d, K(f'slope: face.adjust_{f}.delta_mm current_mm'))",
     "        step = Expr('*', d, K(f'slope: face.adjust_{f}.delta_mm current_mm'))", TO,
     'the face step multiplies by the slope'),
    ('f1b_tone_slope_multiplied', OR, "Expr('/', Ref('cc', key), K(f'slope: skin.set_tone_offset.{arg} {key}'))",
     "Expr('*', Ref('cc', key), K(f'slope: skin.set_tone_offset.{arg} {key}'))", TO,
     'the tone offset step multiplies by the slope'),
    ('f1b_yaw_slope_multiplied', OR,
     "                      [Call('camera.set_view', _view(Expr('+', Ref(REF_POSE, 'yaw_deg'), Expr(\n"
     "                          '/', _d(",
     "                      [Call('camera.set_view', _view(Expr('+', Ref(REF_POSE, 'yaw_deg'), Expr(\n"
     "                          '*', _d(", TO, 'the yaw step multiplies by the slope'),
    # ---- R2h-real: the real measures' outputs and refusals
    ('R2h_pick_by_azimuth', OR, "TRIAL_KEY = 'key_fill_ratio'", "TRIAL_KEY = 'key_az_deg'", TO,
     'the HDRI pick ranks by the azimuth the rotation fixes'),
    ('R2h_absent_not_tracked', OR,
     "            self.absent += [v for v in not_measured(text) if v in made and v not in self.absent]",
     "            self.absent += []", TO, 'a refused measure is not noticed: a later cell reads None'),
    ('R2h_any_line_is_absent', OR, "if v in made and v not in self.absent]", "if v not in self.absent]", TO,
     'a not_measured line counts for a variable no Try of that cell assigns'),
    ('R2h_trials_without_ref_light', OR, "    return 1 if REF_LIGHT in absent else min(TOP_K, int(listed))",
     "    return min(TOP_K, int(listed))", TO, 'trials are run although the reference light was not measured'),
    ('R2h_pitch_set_from_none', OR,
     "            'roll_deg': Clip(Ref('p1', 'roll_deg'), 'camera.set_view', 'roll_deg')}",
     "            'roll_deg': Clip(Ref('p1', 'roll_deg'), 'camera.set_view', 'roll_deg'),\n"
     "            'pitch_deg': Clip(Ref('p1', 'pitch_deg'), 'camera.set_view', 'pitch_deg')}", TO,
     'set_view reads the pitch the real camera_pose never serves'),
    ('R2h_absent_check_removed', OR, "    out = scope_problems(plan) + absent_problems(plan, absent)",
     "    out = scope_problems(plan)", TO, 'a plan that reads an absent reading passes the static checks'),
    ('R2h_no_reading_wins', OC, """        return 'float("inf")'""", """        return 'float("-inf")'""", TO,
     'a trial without a reading wins the pick'),
    ('R2h_try_does_not_catch', OC, "'except cg.ChargenError:',", "'except ZeroDivisionError:',", TO,
     'a refused measure fails its cell (a retry: never kept)'),
    ('f1b_rotation_slope_multiplied', OR, "    turn_by = Expr('/', Expr('-', Mod(",
     "    turn_by = Expr('*', Expr('-', Mod(", TO, 'the rotation step multiplies by the slope'),
    ('f1b_rotation_not_folded', OR,
     "    turn_by = Expr('/', Expr('-', Mod(Expr('+', _d(az[1], az[0]), half), turn), half),",
     "    turn_by = Expr('/', _d(az[1], az[0]),", TO,
     'the azimuth difference is divided by the slope before folding (-345 / s, not 15 / s)'),
    ('f1b_tone_reset_removed', OR,
     "    out = [Call('skin.set_tone_offset', {a: Lit(0.0, f'api default: skin.set_tone_offset.{a}') for a in OFFSET_ARGS})]",
     "    out = []", TO, 'item 5: the start\'s tone offset biases the tone pick'),
    ('f1b_tone_base_pre_reset_value', OR,
     "    return Clip(Expr('-', Lit(0.0, f'api default: skin.set_tone_offset.{arg}'),",
     "    return Clip(Expr('-', Ref('ts', arg),", TO,
     'item 5: the offset step starts from the printed pre-reset offset, not the reset value'),
    ('f1b_clip_hits_never', OR, "                if abs(float(v) - b) <= tol:", "                if abs(float(v) - b) < -1:",
     TO, 'clip hits are never reported'),
    ('f1b_clip_hits_hi_as_lo', OR, "            for side, b in (('lo', lo), ('hi', hi)):",
     "            for side, b in (('lo', lo), ('lo', hi)):", TO, 'a clip at the top bound reported as the bottom'),
    ('f1b_c13_rate_at_small_n', OR,
     "        if (r >= REFUSAL_SMALL_N_STOP) if n < REFUSAL_MIN_N else (r > REFUSAL_STOP * n):",
     "        if r > REFUSAL_STOP * n:", TO, 'item 6: 2 % applied below 50 (one refusal of 10 stops)'),
    ('f1b_c13_small_n_bound_49', OR, "REFUSAL_MIN_N = 50 ", "REFUSAL_MIN_N = 49 ", TO,
     'item 6: the 2 % rate from 49 (one refusal of 49 stops)'),
    ('f1b_c13_small_n_bound_101', OR, "REFUSAL_MIN_N = 50 ", "REFUSAL_MIN_N = 101 ", TO,
     'item 6: the small-n rule runs to 100 (2 of 100 stops). REFUSAL_MIN_N = 51..100 is an equivalent mutant: for'
     ' n in 50..99 a second refusal is over 2 % and a first is not, so both rules stop at the same episode'),
    ('f1b_c13_small_n_third', OR, "REFUSAL_SMALL_N_STOP = 2 ", "REFUSAL_SMALL_N_STOP = 3 ", TO,
     'item 6: below 50 the stop waits for a third refusal'),
    ('f1b_conv_no_floor', CV, 'abs(b - 1.0) <= max(K_CONV * se, MIN_TOL)', 'abs(b - 1.0) <= K_CONV * se', TT,
     'item 3: the 0.03 floor dropped (a precise 0.98 fails)'),
    ('f1b_conv_floor_wide', CV, "MIN_TOL = 0.03", "MIN_TOL = 0.05", TT,
     'item 3: the floor widened (a precise 0.96 passes)'),
    ('f1b_conv_sclera_gated_to_one', CV, "    'sclera_slope': ('slope: eyes.set_sclera_brightness.gain dL', False),",
     "    'sclera_slope': ('slope: eyes.set_sclera_brightness.gain dL', True),", TT,
     'item 3: the sclera slope gated to 1'),
    ('f1b_conv_incomplete_passes', CV, "    passed = all(c['passed'] for c in checks.values()) and complete",
     "    passed = all(c['passed'] for c in checks.values())", TT,
     'a feature with no measured slope still passes (the pin would lack its name)'),
    ('f1b_conv_failed_slope_kept', CV,
     "    constants = {SLOPES[c][0]: checks[c]['slope'] for c in SLOPES if checks[c]['passed']}",
     "    constants = {SLOPES[c][0]: checks[c]['slope'] for c in SLOPES}", TT,
     'a failed check\'s slope is recorded as a constant'),
    ('f1b_tables_slope_sign_unchecked', OT, "    elif key == 'conventions' and not all(float(v) > 0 for v in got.values()):",
     "    elif False:", TT, 'a pinned slope of 0 or below loads'),
    ('f1b_dev_hook_frozen_allowed', OD, "    if O.frozen_mode():\n        raise RuntimeError(f'{DEV_START_LABEL}",
     "    if False:\n        raise RuntimeError(f'{DEV_START_LABEL}", TT, 'item 1: frozen mode runs the dev start hook'),
    ('f1b_dev_hook_not_called', OD, "        rec['dev_start_rows'] = dev_start_rows(ep, O)",
     "        rec['dev_start_rows'] = {'label': DEV_START_LABEL}", TT,
     'item 1: the dev episode does not set the start rows'),
    ('f1b_dev_hook_cell_unchecked', OD, "    if not r.get('ok'):\n        raise RuntimeError(f'{DEV_START_LABEL}: the cell",
     "    if False:\n        raise RuntimeError(f'{DEV_START_LABEL}: the cell", TT,
     'item 1: a failed start-rows cell is ignored'),
    ('f1b_calib_circular_unwrap_dropped', CB, "        return residuals([x for x, _ in p], [c + fold(y - c) for _, y in p], 'linear')",
     "        return residuals([x for x, _ in p], [y for _, y in p], 'linear')", TT,
     'the circular slope fit does not unwrap across the seam'),
    # ---- fix1c (15:3x ruling: start rows, S1-S4, N1-N5)
    ('c1c_start_row_retried', OR, "                if row:                              # deterministic",
     "                if False:                            # deterministic", TO,
     'a missing start row is retried and ends as a generic double failure'),
    ('c1c_start_row_any_call', OR, "        if m.group(1) in BASE_ROWS:\n            return m.group(1)",
     "        if True:\n            return m.group(1)", TO, 'any doc.get refusal counts as a missing start row'),
    ('c1c_fail_kind_dropped', OR, "'fail_kind': fail_kind(self.why),\n                'units': self.units,\n",
     "'fail_kind': None,\n                'units': self.units,\n", TO,
     'the failure kind is not recorded'),
    ('c1c_fail_kind_budget_as_twice', OR, "('over_budget', r'step \\d+ \\(\\w+\\) needs ')",
     "('over_budget', r'step \\d+ \\(\\w+\\) failed twice')", TO, 'an over-budget stop is counted as plan_refused'),
    ('c1c_dev_kind_uncounted', OD, "                if (r.get('oracle') or {}).get('status') == 'oracle_failed').items(),",
     "                if (r.get('oracle') or {}).get('status') == 'done').items(),", TT,
     'the dev summary counts the wrong records by kind'),
    ('c1c_standins_text', OD, "'oracle_tables K/noise/slopes: STANDIN'", "'oracle_tables K/noise/gains: STANDIN'", TT,
     'the STANDINS text still says gains'),
    ('c1c_s1_noise_gate_dropped', CV, "        passed = passed and b > K_CONV * se", "        passed = passed and True", TT,
     'S1: a sign-gated slope that is only noise passes'),
    ('c1c_s1_se_cap_dropped', CV, " <= max(K_CONV * se, MIN_TOL) and se <= SE_MAX", " <= max(K_CONV * se, MIN_TOL)", TT,
     'S1: the gated-to-1 tolerance widens with a noisy fit'),
    ('c1c_s1_sclera_narrow', CV, "SCLERA = (0.8, 0.9, 1.0, 1.1)", "SCLERA = (0.9, 1.0, 1.1)", TT,
     'S1: the sclera sweep stays 0.9-1.1'),
    ('c1c_s3_target_gate_dropped', CV,
     "            per_feature[feat]['passed'] = per_feature[feat]['passed'] and per_feature[feat]['target_steady']['passed']",
     "            per_feature[feat]['passed'] = per_feature[feat]['passed']", TT,
     'S3: a target that follows the edit passes'),
    ('c1c_s3_target_loose', CV, "            ok = ok and r <= 1.0", "            ok = ok and r <= 3.0", TT,
     'S3: the target may drift 3 x K x se'),
    ('c1c_s3_missing_target_ok', CV,
     "for v in (t, se, t0, s0)):\n                return none",
     "for v in (t, se, t0, s0)):\n                continue", TT, 'S3: a missing target or se is skipped, not failed'),
    ('c1c_s2_api_sha_dropped', CB, "'api_json_sha256': file_sha256(os.path.join(root, API_JSON)),",
     "'api_json_sha256': None,", TT, 'S2: api.json sha not recorded'),
    ('c1c_s2_blender_guessed', CB, "    version = None\n    if blender:", "    version = 'Blender 5.2.3 LTS'\n    if blender:",
     TT, 'S2: the Blender version is guessed when no binary is given'),
    ('c1c_s4_nested_str_allowed', OR,
     "                out.append(f'step {i}: {where}: a nested text literal {x!r}')", "                pass", TO,
     'S4: a nested text literal passes'),
    ('c1c_s4_at_sweep_any', OR, "                if sweep and list(x.base) not in sweeps:", "                if False:", TO,
     'S4: an At over any text list passes'),
    ('c1c_s4_h_index_any', OR, "                elif not (isinstance(x, At) and isinstance(first, ArgMin)):",
     "                elif False:", TO,
     'S4: h indexed by a printed value'),
    ('c1c_s4_h_column_any', OR, "                if rest != [0]:", "                if False:", TO,
     'S4: h[...] reads another column'),
    ('c1c_s4_one_trials_step', OR, "    if len(trial_steps) > 1:", "    if False:", TO,
     'S4: a later step indexes h by position'),
    ('c1c_s4_nh_unchecked', OR, "            if nh is not None and len(ints) != nh:", "            if False:", TO,
     'S4: more indexed trials than the listing allows'),
    ('c1c_n3_unit_anywhere', OR, "                if not (modulus or shift or unshift):", "                if False:", TO,
     'N3: a unit constant as a step size'),
    ('c1c_n3_shift_outside_mod', OR, " and isinstance(grand, Mod)\n                         and parent is grand.x)", ")",
     TO, 'N3: a half-turn added outside a Mod'),
    ('c1c_n4_digits_in_words', OR, "_NUM_RE = re.compile(r'(?<![\\w.])[-+]?\\d+(?:\\.\\d+)?(?!\\d|\\.\\d)')",
     "_NUM_RE = re.compile(r'[-+]?\\d+(?:\\.\\d+)?')", TO, 'N4: the 1 in ref1 counts as stated'),
    ('c1c_n5_empty_tasks', OS, "        if not tasks:\n", "        if False:\n", TS, 'N5: tasks=[] accepted'),
    ('c1c_n1_small_default_dev', OP, "    frozen = O.frozen_mode() if frozen is None else bool(frozen)\n    cells, info",
     "    frozen = False if frozen is None else bool(frozen)\n    cells, info", TO,
     'N1: run_small ignores the inputs mode by default'),
    # ---- fix1d (16 Nov rulings on the fix1c check): S-a, the sweep, fail-closed cells, N-a rules 1-3, N-b, N-c, N-d
    ('c1d_sa_target_slope_dropped', CV, "    return {'passed': ok and slope_ok,", "    return {'passed': ok,", TT,
     'S-a: the pooled target slope is not gated'),
    ('c1d_sa_target_slope_one_sided', CV, "abs(b) + K_CONV * se < TARGET_SLOPE_MAX", "b + K_CONV * se < TARGET_SLOPE_MAX",
     TT, 'S-a: the gate drops abs() (a target moving against the edit passes)'),
    ('c1d_sa_target_slope_se_dropped', CV, "abs(b) + K_CONV * se < TARGET_SLOPE_MAX", "abs(b) < TARGET_SLOPE_MAX", TT,
     'S-a: the target slope gate ignores its se'),
    ('c1d_sa_target_slope_le', CV, "abs(b) + K_CONV * se < TARGET_SLOPE_MAX", "abs(b) + K_CONV * se <= TARGET_SLOPE_MAX",
     TT, 'S-a: the gate is not strict'),
    ('c1d_sa_target_slope_max_wide', CV, "TARGET_SLOPE_MAX = 0.75 ", "TARGET_SLOPE_MAX = 1.5 ", TT,
     'S-a: a target that follows the edit 1:1 passes'),
    ('c1d_sa_deltas_unclipped', CV, "        d = min(FACE_DELTA_MM, hi, -lo)", "        d = FACE_DELTA_MM", TT,
     'S-a: 3 mm on every feature (eye_width, eye_height and upper_lip_height are clamped)'),
    ('c1d_sa_delta_narrow', CV, "FACE_DELTA_MM = 3.0 ", "FACE_DELTA_MM = 1.5 ", TT, 'S-a: the sweep stays +-1.5 mm'),
    ('c1d_sa_sweep_fix1c_order', CV,
     "    return [('adjust', -d), ('shape', -d), ('adjust', d), ('adjust', d), ('shape', d), ('adjust', -d)]",
     "    return [('adjust', -d), ('shape', -d), ('adjust', 2 * d), ('shape', d), ('adjust', -d)]", TT,
     "S-a: fix1c's one +2d call (clamped where 2d > R)"),
    ('c1d_sa_sweep_no_return', CV,
     "    return [('adjust', -d), ('shape', -d), ('adjust', d), ('adjust', d), ('shape', d), ('adjust', -d)]",
     "    return [('adjust', -d), ('shape', -d), ('adjust', d), ('adjust', d), ('shape', d)]", TT,
     'S-a: the sweep leaves the feature at +d'),
    ('c1d_cell_not_ended', CV, "            CB.ended(ep.end(True), label)", "            ep.end(True)", TT,
     'the conventions cells ignore a clamp note'),
    ('c1d_noise_cell_not_ended', NC, "            CB.ended(ep.end(True), label)", "            ep.end(True)", TT,
     'the noise cells ignore a clamp note'),
    ('c1d_ended_clamp_ok', CB, "    if clamped:\n", "    if False:\n", TT, 'ended() passes a clamped argument'),
    ('c1d_ended_refused_ok', CB, "    if reply.get('refused'):", "    if False:", TT, 'ended() passes a refused cell'),
    ('c1d_nc_steady_ignored', CV, "    return passed and not changes, dict(", "    return passed, dict(", TT,
     'N-c: a run whose provenance changed passes'),
    ('c1d_nc_end_taken_first', CB, "    out = {it: measure(it) for it in items}\n    return out, start, prov()",
     "    end = prov()\n    out = {it: measure(it) for it in items}\n    return out, start, end", TT,
     'N-c: the end provenance is taken before the run'),
    ('c1d_nc_module_changes_missed', CB,
     "            out += [f'{k}: {m}' for m in sorted(set(a) | set(b)) if a.get(m, 'absent') != b.get(m, 'absent')]",
     "            pass", TT, 'N-c: a measured file that changed is not seen'),
    ('c1d_nc_new_file_missed', CB, "for m in sorted(set(a) | set(b)) if", "for m in sorted(set(a)) if", TT,
     'N-c: a measured file that appears during the run is not seen'),
    ('c1d_nc_no_glob', CB, "        hits = sorted(h for h in glob.glob(os.path.join(root, pat)) if os.path.isfile(h))",
     "        hits = [os.path.join(root, pat)] if os.path.isfile(os.path.join(root, pat)) else []", TT,
     'N-c: the patterns are not expanded'),
    ('c1d_nc_prims_dropped', CB, "    'scene_server/prim/*.py',", "    'scene_server/prim/__init__.py',", TT,
     'N-c: the real server\'s face, eyes and skin parts are not recorded'),
    ('c1d_nc_pattern_unrecorded', CB, "            out[pat] = None", "            pass", TT,
     'N-c: a pattern with no file leaves no record'),
    ('c1d_nc_tables_unchecked', OT, "    if key in RUN_KEYS and not", "    if False and not", TT,
     'N-c: a preflight result whose provenance changed is pinned'),
    ('c1d_nc_noise_constants_kept', NC, "'constants': {} if changes else constants(st),", "'constants': constants(st),",
     TT, 'N-c: the noise run keeps its constants after a change'),
    ('c1d_nd_g23_dirty_constant', CB, "'dirty': None if status is None else bool(status),",
     "'dirty': None if status is None else False,", TT, 'G23: the dirty flag is constant'),
    ('c1d_nd_g26_done_counted', OD,
     "                (r.get('oracle') or {}).get('fail_kind') for r in recs\n"
     "                if (r.get('oracle') or {}).get('status') == 'oracle_failed').items(),",
     "                (r.get('oracle') or {}).get('fail_kind') for r in recs).items(),", TT,
     'G26: done records are counted under kind None'),
    ('c1d_standin_text_gain', OT, "the K, noise and slope values are stand-ins", "the K, noise and gain values are stand-ins",
     TT, 'the STANDIN refusal still says gain'),
    ('c1d_na_ref_h_unchecked', OR,
     "            if isinstance(x, (At, Ref)) and (x.base if isinstance(x, At) else x.var) == 'h':",
     "            if isinstance(x, At) and x.base == 'h':", TO, "N-a: Ref('h', ...) escapes h's index rules"),
    ('c1d_na_r1_dropped', OR,
     "                if not (path and isinstance(path[0], ArgMin) and all(isinstance(p, str) for p in path[1:])\n"
     "                        and not (sweep and len(path) > 1)):",
     "                if False:", TO, 'N-a rule 1: an At not on h picks by position'),
    ('c1d_na_r1_keys_any', OR, " and all(isinstance(p, str) for p in path[1:])\n", "\n", TO,
     'N-a rule 1: an int after the ArgMin'),
    ('c1d_na_r1_sweep_path_any', OR, "\n                        and not (sweep and len(path) > 1)):", "):", TO,
     'N-a rule 1: a sweep pick indexes into the chosen text'),
    ('c1d_na_base_unwalked', OR, "                    stack.append((where, x.base, False))", "                    pass", TO,
     'N-a: an At base (a list of values) is not walked'),
    ('c1d_na_r2_dropped', OR, "                if any(_is_int(p) for p in x.path) and x.var not in handles:",
     "                if False:", TO, 'N-a rule 2: a Ref indexes any variable by position'),
    ('c1d_na_r2_any_assigned', OR, "if c.name == 'render' and c.assign}", "if c.assign}", TO,
     'N-a rule 2: any assigned variable counts as a render handle'),
    ('c1d_na_r3_dropped', OR, "            if isinstance(x, (int, float)) and not top:", "            if False:", TO,
     'N-a rule 3: a nested bare number passes'),
    ('c1d_na_r3_top_too', OR, "            if isinstance(x, (int, float)) and not top:",
     "            if isinstance(x, (int, float)):", TO, 'N-a rule 3: a top-level number is reported twice'),
    ('c1d_nb_unit_after_rejected', OR, "(?!\\d|\\.\\d)')", "(?!\\.?\\w)')", TO,
     "N-b: '2mm' states no number"),
    ('c1d_nb_dotted_accepted', OR, "(?!\\d|\\.\\d)')", "(?!\\d)')", TO, "N-b: '2.5.1' states 2.5"),
    # the sclera ruling of 16 Nov, rule (d): fits and choice recorded, report-only
    ('c1d_sc_better_swapped', CB, "        better = 'cuberoot_gain' if cub['pooled_sd'] <= lin['pooled_sd'] else 'linear'",
     "        better = 'linear' if cub['pooled_sd'] <= lin['pooled_sd'] else 'cuberoot_gain'", TT,
     'the preflight names the other model (branch swap)'),
    ('c1d_sc_tie_linear', CB, "if cub['pooled_sd'] <= lin['pooled_sd'] else", "if cub['pooled_sd'] < lin['pooled_sd'] else",
     TT, "a tie names linear ('not worse' read as 'better')"),
    ('c1d_sc_cuberoot_as_linear', CB,
     "        return residuals([x ** (1.0 / 3.0) for x, _ in p], [y for _, y in p], 'linear')",
     "        return residuals([x for x, _ in p], [y for _, y in p], 'linear')", TT, 'the cube-root residual is the linear one'),
    ('c1d_sc_nonpositive_gain_ok', CB, "        if any(x <= 0 for x, _ in p):\n            return [], 0\n        return residuals(",
     "        return residuals(", TT, 'a gain of 0 is fitted in g^(1/3)'),
    ('c1d_sc_L0_offset_dropped', CB, "'L0': f[1] - LAB_OFFSET}", "'L0': f[1]}", TT, 'L0 recorded as A (no -16)'),
    ('c1d_sc_fit_cube_dropped', CB, "f = line_fit([x ** (1.0 / 3.0) for x, _ in p]", "f = line_fit([x for x, _ in p]",
     TT, 'the recorded fit is in g, not g^(1/3)'),
    ('c1d_sc_choice_r3a_any', OT, "R3A_CHOICES = {'sclera_step': ('linear',)}",
     "R3A_CHOICES = {'sclera_step': ('linear', 'cuberoot_gain')}", TT, 'R3a allows the cube-root step'),
    ('c1d_sc_read_pin_choices_unchecked', OT, "    if key == 'conventions':\n        out += choice_problems(", "    if False:\n        out += choice_problems(",
     TT, 'the pin is not checked for its choices'),
    ('c1d_sc_choice_not_loaded', OT, "                CHOICES[n], CHOICE_SOURCE[n] = (payload.get('choices') or {}).get(n), key",
     "                pass", TT, 'the pinned choice is not loaded'),
    ('c1d_sc_frozen_source_unchecked', OT, "                if src != 'conventions']", "                if False]", TT,
     'frozen mode takes a stand-in choice'),
    ('c1d_sc_problems_choice_dropped', OT, "            for n in CHOICE_VALUES if CHOICES.get(n) not in R3A_CHOICES[n]]",
     "            for n in CHOICE_VALUES if False]", TT, 'problems() takes any choice'),
    ('c1d_sc_report_gate_ge', CV, "            fires = abs(d) > gate", "            fires = abs(d) >= gate", TT,
     'the report fires at the gate (the oracle is strict)'),
    ('c1d_sc_report_no_clip', CV, "g_new = min(hi, max(lo, g - d / slope)) if", "g_new = (g - d / slope) if", TT,
     'the report does not clip the step'),
    ('c1d_sc_report_left_is_dL', CV, "if fit is not None else None) if fires else d", "if fit is not None else None) if False else d",
     TT, 'the report leaves dL as it was'),
    ('c1d_sc_record_cuberoot', CV, "SCLERA_STEP = 'linear' ", "SCLERA_STEP = 'cuberoot_gain' ", TT,
     'the conventions result pins the cube-root step'),
    ('c1d_sc_record_gate_k_only', CV, "O.TB.CONSTANTS[names[0]] * O.TB.CONSTANTS[names[1]],", "O.TB.CONSTANTS[names[0]],", TT,
     'the report gate is K alone'),
    ('c1d_sc_noise_models_missing', NC, "            'sclera_models': CB.sclera_models(sclera), 'provenance': prov0,",
     "            'provenance': prov0,", TT, 'the noise result does not record the sclera fits'),
    ('c1d_sc_dev_summary_all', OD, "if (r.get('oracle') or {}).get('status') == 'done' and r.get('sclera')]",
     "if r.get('sclera')]", TT, 'failed episodes count in the sclera report'),
    ('c1d_sc_dev_after_start', OD, "'gain_changed': g1 != g0, 'dL_after': dl1,", "'gain_changed': g1 != g0, 'dL_after': dl0,",
     TT, 'the dev record keeps the start dL as dL after'),
    # P13's note: numbers-only rows fail closed
    ('c1d_p13_empty_features_go_on', OR, "                elif not self.features:\n                    return self._fail('compare_shape printed",
     "                elif self.features is None:\n                    return self._fail('compare_shape printed", TO,
     'no feature row goes on to a zero-edit face step'),
    # the table form (every R3a face): the three the coordinator named, then the rest of the changed lines
    ('c1e_tf_target_col0', OR, "            row_d = dict(zip(cols, vals))",
     "            row_d = dict(zip(sorted(cols, key=lambda c: c != 'target_mm'), vals))", TO,
     'the header lookup takes target_mm as column 0'),
    ('c1e_tf_count_unchecked', OR, "            if len(vals) != len(cols) or not all(t in it for t in tail):",
     "            if False:", TO, 'the column-count check is gone'),
    ('c1e_tf_mixed_allowed', OR, "    if kv and heads:\n", "    if False:\n", TO, 'mixed print forms are read'),
    ('c1e_tf_numbers_unchecked', OR,
     "                if f in rows and all(rows[f][c] is not None for c in TABLE_NUMBERS if c in rows[f]))",
     "                if f in rows)", TO, 'a non-number in target_mm, se_mm or current_mm is a feature row'),
    ('c1e_tf_numbers_target_only', OR, "all(rows[f][c] is not None for c in TABLE_NUMBERS if c in rows[f]))",
     "rows[f]['target_mm'] is not None)", TO, 'a non-number in se_mm or current_mm is a feature row'),
    ('c1e_tf_nonfinite_ok', OR, "    return x if math.isfinite(x) else None", "    return x", TO, '1e999 (inf) is a number'),
    ('c1e_tf_token_loose', OR, "    if not _NUMBER_TOKEN_RE.match(token):\n        return None\n    x = float(token)",
     "    try:\n        x = float(token)\n    except ValueError:\n        return None", TO,
     "float() alone: '1_0' reads as 10"),
    ('c1e_tf_head_any_table', OR, "        if 'target_mm' not in cols:\n            continue",
     "        if False:\n            continue", TO, "another measure's table is read with the shape table"),
    ('c1e_tf_rows_past_other_lines', OR, "            if not r:\n                break\n            n_rows += 1",
     "            if not r:\n                continue\n            n_rows += 1",
     TO, 'the rows run past the next print'),
    ('c1e_tf_flags_unordered', OR, "            it = iter(flags)\n", "            it = flags\n", TO,
     'the True flags may come in any order or twice'),
    ('c1e_tf_dup_row_ok', OR, "            if name in rows:\n", "            if False:\n", TO, 'a second row of a name replaces the first'),
    ('c1e_tf_no_rows_ok', OR, "        if not n_rows:\n", "        if False:\n", TO, 'a header without rows is not named'),
    ('c1e_tf_dup_col_ok', OR, "        if len(set(cols)) != len(cols) or set(cols) & set(flags):",
     "        if False:", TO, 'a column named twice is read'),
    ('c1e_tf_partial_table_kept', OR, "    return ({}, probs) if probs else (rows, [])", "    return (rows, probs)", TO,
     'the good rows of a malformed table are kept'),
    ('c1e_tf_why_dropped', OR, "                                      'episode): ' + '; '.join(why)[:300])",
     "                                      'episode): ')", TO, 'the failure does not say why'),
    # ---- P25 fix round (review NIT 3): an episode invalid on a flag never scores None
    ('p25_nit3_flags_skipped', OS, "        if nf and flags_invalid(inp):   # P25 review NIT 3: an invalid episode never scores None",
     "        if False:", TS, 'NIT 3: a flag-invalid episode with a non-finite number scores None'),
    ('p25_nit3_guard_flag', OS, "        bool(inp.get('guard_refused_at_submit'))", "        False", TS,
     'NIT 3: a guard-refused episode with a non-finite number scores None'),
]

SUMMARY_RE = re.compile(r'^(OK|FAILED)( \((.*)\))?$', re.M)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def git_status():
    r = subprocess.run(['git', '-C', TREE, 'status', '--porcelain', '--untracked-files=all'], capture_output=True,
                       text=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'), timeout=120)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout


def run_test(test, tmp, timeout=900):
    env = dict(os.environ, R2_TEST_TMP=tmp, R1C_TEST_TMP=tmp, TMPDIR=tmp, CHARGEN_LAPTOP='1')
    for k in ('R2_INPUTS', 'R2_INPUTS_PIN', 'R2_INPUTS_MODE', 'E7_INPUTS'):
        env.pop(k, None)
    t = time.time()
    r = subprocess.run(['nice', '-n', '19', sys.executable, '-I', '-B', os.path.join(TREE, test)],
                       capture_output=True, text=True, env=env, timeout=timeout, cwd=TREE)
    out = r.stdout + r.stderr
    m = SUMMARY_RE.findall(out)
    status, detail = (m[-1][0], m[-1][2]) if m else ('NONE', '')
    nf = int((re.search(r'failures=(\d+)', detail) or [0, 0])[1])
    ne = int((re.search(r'errors=(\d+)', detail) or [0, 0])[1])
    return {'rc': r.returncode, 'status': status, 'failures': nf, 'errors': ne, 's': round(time.time() - t, 1),
            'tail': out[-1500:]}


def reason(res):
    if res['status'] == 'OK' and res['rc'] == 0:
        return 'survived'
    if res['failures'] and not res['errors']:
        return 'assertion'
    if res['errors'] and not res['failures']:
        return 'error'
    if res['failures'] and res['errors']:
        return 'mixed'
    return 'crash'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='')
    a = ap.parse_args(argv)
    os.makedirs(a.tmp, exist_ok=True)
    only = set(x for x in a.only.split(',') if x)
    todo = [m for m in MUTANTS if not only or m[0] in only]
    base_status = git_status()
    rows, base = [], {}
    for test in sorted({m[4] for m in todo}):
        res = run_test(test, a.tmp)
        base[test] = {k: res[k] for k in ('rc', 'status', 's')}
        if res['status'] != 'OK' or res['rc']:
            raise SystemExit(f'baseline {test} is not green: {res["tail"]}')
    for mid, rel, old, new, test, what in todo:
        path = os.path.join(TREE, rel)
        with open(path, 'rb') as f:
            orig = f.read()
        h0 = hashlib.sha256(orig).hexdigest()
        text = orig.decode()
        if text.count(old) != 1:
            rows.append({'id': mid, 'file': rel, 'what': what, 'reason': 'not applied',
                         'why': f'the old text occurs {text.count(old)} times'})
            continue
        try:
            with open(path, 'wb') as f:
                f.write(text.replace(old, new).encode())
            res = run_test(test, a.tmp)
        finally:
            with open(path, 'wb') as f:
                f.write(orig)
        if sha(path) != h0:
            raise SystemExit(f'{rel} was not restored byte-exact after {mid}')
        st = git_status()
        if st != base_status:
            raise SystemExit(f'the tree changed after {mid}:\n{st}')
        leftovers = sorted(os.listdir(a.tmp))
        row = {'id': mid, 'file': rel, 'test': test, 'what': what, 'reason': reason(res), 'failures': res['failures'],
               'errors': res['errors'], 'rc': res['rc'], 's': res['s'], 'leftovers': leftovers}
        if row['reason'] in ('survived', 'crash'):
            row['tail'] = res['tail']
        rows.append(row)
        print(f"{mid:30s} {row['reason']:10s} failures {res['failures']} errors {res['errors']} {res['s']} s",
              flush=True)
    summ = {'n': len(rows), 'by_reason': {}, 'baseline': base, 'restored_byte_exact': True,
            'tree_status_unchanged': True}
    for r in rows:
        summ['by_reason'][r['reason']] = summ['by_reason'].get(r['reason'], 0) + 1
    with open(a.out, 'w') as f:
        json.dump({'summary': summ, 'rows': rows}, f, indent=1)
    print(json.dumps(summ, indent=1))
    return 0 if summ['by_reason'].get('assertion', 0) == len(rows) else 1


if __name__ == '__main__':
    sys.exit(main())
