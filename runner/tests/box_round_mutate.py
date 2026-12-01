"""L1a's mutant harness, after runner/tests/m4_runner_mutate.py: each mutant must be killed by an
assertion of a test named for it. The mutants sit on L1a's must lines: runner/box_round.py, keep_reader.py, stops.py
and box_job.py; F2's lines in scene_server/tests/m1_box_v2.py. (The rollout pump's mutants are not here: their test
file is not in this repository.) Fix round 1 adds the n rows (MUST 1 and 2, the SHOULDs and NITs of the review) and the
reviewer's own eight as x1-x8 (scratchpad/l1a_review/mut_run.py, with the reviewer's killing tests). Patch 4 v2 (17 Nov,
evening) adds the f rows (the patch 4 review of 18:48: M1, S1, S2 and the NITs) and the k rows (that reviewer's K1, K2,
K5, K7 and K8). A row's old/new may be tuples: every pair is applied.

    TMPDIR=<scratch> nice -n 19 ~/venvs/chargen-model/bin/python -I -B runner/tests/box_round_mutate.py \
        --work <scratch folder outside the worktree> [--only ID,ID] [--json OUT] [--budget SECONDS]

--budget (heavy-slot holds are under 20 min): the harness stops at a mutant boundary, never inside one, when the next
mutant might not end within the budget (its estimate: the longest mutant of its suite so far, or the suite's baseline
time per test times its tests, x 1.5 + 30 s); the rows not run are listed (@@BUDGET ... not run: IDS, and not_run in
the JSON) for the next batch, and the exit status is 3.

Rules (the 15 Nov mutation-harness lesson, as m4_runner_mutate.py):
  - the worktree is never written: the harness copies it (no .git) to WORK/tree once and mutates only the copy; the
    copy gets its own .git at the worktree's HEAD, reading the repository's objects through an alternates line;
  - every mutant runs in a fresh process (its test file, only its killing tests, a fresh temp folder);
  - kills are counted by reason (FAIL = an assertion, ERROR = an exception, ok = survived); only an assertion counts;
  - the mutated file is restored byte-exact after each mutant (sha256 checked), and the copy's runner/, r1_codeact/
    and scene_server/tests/ must hold exactly the files they held before (no leftovers);
  - no process started from a mutant's temp folder may outlive it (the harness waits up to 90 s, never kills, and
    stops on a stray process);
  - before any mutant, the unmutated killing tests must all pass in the copy.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_ROOT = os.path.dirname(os.path.dirname(HERE))
WATCH = ('runner', 'r1_codeact', os.path.join('scene_server', 'tests'))

# suite -> (test file relative to the tree, how it runs)
SUITES = {
    'br': ('runner/tests/box_round_test.py', 'script'),
    'kr': ('runner/tests/keep_reader_test.py', 'script'),
    'kk': ('runner/tests/keep_reader_keep_test.py', 'script'),      # patch 4 (NIT 7): split out of 'kr'
    'st': ('runner/tests/stops_test.py', 'script'),
    'm1': ('scene_server/tests/m1_bundle_guard_test.py', 'script'),
    'cv': ('scene_server/tests/m1_converter_test.py', 'script'),     # patch 5: the converter and template step
}

B, R, ST, J = 'runner/box_round.py', 'runner/keep_reader.py', 'runner/stops.py', 'runner/box_job.py'
M = 'scene_server/tests/m1_box_v2.py'
N, P = 'runner/box_netlock.py', 'runner/box_probe.py'
S = 'scene_server/tests/m1_box_v2_side.py'
CR = 'TestConverterRound.'
CF = 'TestConverter.test_each_refusal_is_phase_check_and_runs_no_later_step'
CC = 'TestConverter.test_a_clean_box_installs_enables_and_loads_the_template'
LZ = 'TestLazyDifflocks.'
TC = 'TestTemplateCode.'

# (id, file, old, new, suite, killing tests, what the mutant breaks)
MUTANTS = [
    # ---------------------------------------------------------------- box_round: host checks (F4, open defaults)
    ('b01', B, "    if not isinstance(rec.get('landlock_abi'), int) or rec['landlock_abi'] < 1:", "    if False:",
     'br', ['TestPure.test_host_problems', 'TestCheck.test_landlock_refuses_server_and_cpu_and_is_recorded_for_judge'],
     'a host without Landlock passes the host check'),
    ('b02', B, "        if hp and s['landlock'] == 'refuse':", "        if False:",
     'br', ['TestCheck.test_landlock_refuses_server_and_cpu_and_is_recorded_for_judge'],
     'Landlock is record-only for server and cpu boxes too'),
    ('b03', B, "        if tp:\n            self.host_refused('TIMER_NOT_ARMED', tp)",
     "        if False:\n            self.host_refused('TIMER_NOT_ARMED', tp)",
     'br', ['TestCheck.test_timer_must_be_armed_for_this_box'], 'a box whose self-delete timer is not armed is used'),
    ('b04', B, "        if rp:\n            self.host_refused('REGIME_MISMATCH', rp)",
     "        if False:\n            self.host_refused('REGIME_MISMATCH', rp)",
     'br', ['TestCheck.test_regime_mismatch_refuses_server_and_cpu_only'], 'a server box with another BLAS regime is used'),
    ('b05', B, "    if blas.get('core') != ref['core']:", "    if False:",
     'br', ['TestPure.test_regime_problems'], 'another OpenBLAS corename passes the regime check'),
    ('b06', B, "            if bp:\n                self.host_refused('REGIME_MISMATCH', bp)",
     "            if False:\n                self.host_refused('REGIME_MISMATCH', bp)",
     'br', ['TestCheck.test_blender_fp16_is_refused'], "Blender's numpy with AVX512_FP16 is accepted"),
    ('b07', B, "        if gp:\n            self.host_refused('GEMM_CRASH', gp)",
     "        if False:\n            self.host_refused('GEMM_CRASH', gp)",
     'br', ['TestCheck.test_a_gemm_crash_refuses_any_role'], 'a box whose gemm probe crashes is used'),
    ('b08', B, "    if rec.get('crashes') != 0:", "    if False:",
     'br', ['TestPure.test_gemm_problems'], 'gemm crashes pass the probe check'),
    ('b09', B, "                if not add_exclude(self.cfg, st.get('machine_id'), exclude[0], exclude[1], st.get('id')):",
     "                if False:", 'br', ['TestCheck.test_landlock_refuses_server_and_cpu_and_is_recorded_for_judge'],
     'a refused host is not added to the exclude list'),
    ('b10', B, "            if self.live(st) or not self.has('closed'):\n                self.teardown(reason, ruling)",
     "            if False:\n                self.teardown(reason, ruling)",
     'br', ['TestCheck.test_landlock_refuses_server_and_cpu_and_is_recorded_for_judge'],
     'a refused host is left billing'),
    ('b11', B, "        if s['gpu_min_mib'] and (gpu.get('mib') or 0) < s['gpu_min_mib']:", "        if False:", 'br', ['TestCheck.test_judge_gpu_size'], 'a judge box with too little GPU memory is used'),
    # ---------------------------------------------------------------- box_round: rent (F7)
    ('b12', B, "        if adopt:\n            raise BoxError(f'a vastbox adopt is running",
     "        if False:\n            raise BoxError(f'a vastbox adopt is running",
     'br', ['TestOpenAndRent.test_an_adopt_running_refuses_rent'], 'rent runs while a vastbox adopt is pending'),
    ('b13', B, "'--label', LABEL_PREFIX + self.role, '--tries', '1',", "'--label', LABEL_PREFIX + self.role, '--tries', '3',",
     'br', ['TestOpenAndRent.test_happy_round'], 'create retries inside one foreground call (F7: --tries 1)'),
    ('b14', B, "'--deadline-min', str(DEADLINE_MIN),", "'--deadline-min', str(DEADLINE_MIN + 60),",
     'br', ['TestOpenAndRent.test_happy_round'], 'the self-delete deadline is set past the 85 min default'),
    ('b15', B, "        if not self.watchdog_alive(st):\n            raise WatchdogDead(f'box {st[\"id\"]} is up but",
     "        if False:\n            raise WatchdogDead(f'box {st[\"id\"]} is up but",
     'br', ['TestOpenAndRent.test_no_watchdog_after_create'], 'a box without a local watchdog is taken as rented'),
    ('b16', B, "        if not st.get('account_key') or os.path.realpath(st.get('ssh_key') or '') != "
               "os.path.realpath(self.cfg.ssh_key):", "        if False:",
     'br', ['TestOpenAndRent.test_a_box_not_made_as_asked_is_refused'], 'a box made with another ssh key is used'),
    ('b17', B, "        if probs:\n            raise BoxError('a box may be billing unwatched; nothing opened:",
     "        if False:\n            raise BoxError('a box may be billing unwatched; nothing opened:",
     'br', ['TestOpenAndRent.test_another_round_s_unwatched_box_refuses_open_and_rent'],
     'a round opens while another round\'s box bills unwatched'),
    # ---------------------------------------------------------------- box_round: stage (F6)
    ('b18', B, "        if not self.has('checked'):\n            raise BoxError('no data before the checks pass (check first",
     "        if False:\n            raise BoxError('no data before the checks pass (check first",
     'br', ['TestCheck.test_no_data_before_the_checks'], 'data goes up before the host checks pass'),
    ('b19', B, "        if desc.get('role') != self.role:", "        if False:",
     'br', ['TestStage.test_a_bundle_for_another_role_is_refused'], 'a bundle built for another role is sent'),
    ('b20', B, "            if sha256_file(desc[k]) != desc[f'{k}_sha256']:", "            if False:",
     'br', ['TestStage.test_a_bundle_changed_after_its_check_is_not_sent'], 'a bundle changed after its check is sent'),
    ('b21', B, "        if rc == LICENCE_REFUSED_RC:", "        if False:",
     'br', ['TestStage.test_a_licence_refusal_stops_the_run'], "vastbox put's licence refusal does not stop the run"),
    ('b22', B, "    if missing:\n        raise BoxError(f'bundle {name}: numbers derived from DiffLocks",
     "    if False:\n        raise BoxError(f'bundle {name}: numbers derived from DiffLocks",
     'br', ['TestBundles.test_r3a_names_and_difflocks_numbers_are_refused'],
     'DiffLocks-derived numbers ship without a ruling'),
    ('b23', B, "            if os.path.realpath(src) != os.path.realpath(os.path.join(repo, rel)):", "            if False:",
     'br', ['TestBundles.test_a_code_file_must_be_its_committed_blob'], 'a code file ships from outside its repo path'),
    # ---------------------------------------------------------------- box_round: runs and stops (musts 2, 6)
    ('b24', B, "            if run_ev.get('records_stop', True):", "            if True:",
     'br', ['TestRun.test_a_helper_job_writes_no_stop_record'], "a helper job's crash writes the run's stop record"),
    ('b25', B, "        kind = 'planned' if state == 'planned' else 'crash'", "        kind = 'crash'",
     'br', ['TestRun.test_planned_and_crash_stops_write_the_run_s_stop_record'], 'a planned stop is recorded as a crash'),
    # ---------------------------------------------------------------- box_round: extend, fetch, teardown (F4, F5)
    ('b26', B, "        if after < before:", "        if False:",
     'br', ['TestExtendAndTend.test_extend_only_lengthens'], 'an extend that moved the deadline earlier passes'),
    ('b27', B, "        if hours > self.spec['max_hours'] or float(st['dph']) * hours > self.spec['max_usd']:",
     "        if False:", 'br', ['TestExtendAndTend.test_extend_never_passes_a_ceiling'], 'extend passes a ceiling'),
    ('b28', B, "        if not self.cfg.d_up():\n            self.log('d_lost'",
     "        if False:\n            self.log('d_lost'",
     'br', ['TestFetchAndTeardown.test_fetch_needs_d'], 'outputs are fetched with D: down'),
    ('b29', B, "            if got == want:\n                break", "            if True:\n                break",
     'br', ['TestFetchAndTeardown.test_fetch_checks_the_sha_and_retries'], "a fetch is kept without the box's sha256"),
    ('b30', B, "        confirmed = rc == 0 and st.get('deleted') is True and status == 'GONE' and brc == 0",
     "        confirmed = rc == 0", 'br', ['TestFetchAndTeardown.test_unconfirmed_deletes'],
     'a delete counts as confirmed without status GONE and the boxes listing'),
    ('b31', B, "            if self.live() and not self.has('closed'):\n                self.fail_down('session', e, ruling)",
     "            if False:\n                self.fail_down('session', e, ruling)",
     'br', ['TestFetchAndTeardown.test_session_tears_down_on_an_exception'], 'a session that raises leaves its box'),
    # ---------------------------------------------------------------- keep_reader (F1 and the L1c v3 MUST)
    ('r01', R, "    try:\n        kr.record_stop()\n", "    try:\n        pass\n",
     'kk', ['TestStopRecordOnRestart.test_crash_after_the_record_was_written',
            'TestStopRecordOnRestart.test_crash_before_the_record_was_written'],
     'a restart after a crash between the stop line and stop_recorded writes no stop record'),
    ('r02', R, "        rel_out = f'{rel_dir}/a{spec[\"attempt\"]}/{spec[\"out_name\"]}'",
     "        rel_out = f'{rel_dir}/{spec[\"out_name\"]}'",
     'kk', ['TestWithKeepTime.test_a_lost_read_is_relaunched'], 'two attempts of a read share one OUT path'),
    ('r03', R, "        return not st.get('id') or (st.get('deleted') is True and not st.get('delete_unconfirmed'))",
     "        return not st.get('id') or st.get('deleted') is True or bool(st.get('delete_unconfirmed'))",
     'kr', ['TestReader.test_an_unconfirmed_delete_may_still_run'], 'an unconfirmed delete counts as a gone box'),
    ('r04', R, "        if rtt / 2 > MAX_HALF_RTT_S:", "        if False:",
     'kr', ['TestReader.test_clock_offset'], 'a clock offset with a slow round trip is accepted'),
    ('r05', R, "            if os.path.islink(p) or not os.path.isfile(p) or sha256_file(p) != h:", "            if False:",
     'kr', ['TestReader.test_launch_refusals'], 'a staged image that is not its sha256 is launched'),
    # ---------------------------------------------------------------- stops (must 6) and box_job (must 2)
    ('s01', ST, "    if _read(path) != data:", "    if False:",
     'st', ['TestWriteOnce.test_written_then_repeat_then_conflict'], 'another stop record counts as a repeat'),
    ('s02', ST, "os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)", "os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)",
     'st', ['TestWriteOnce.test_written_then_repeat_then_conflict'], 'a stop record is writable'),
    ('s03', ST, "        if self.exists(run_id):", "        if False:",
     'st', ['TestWriteOnce.test_refuse_if_stopped', 'TestWriteOnce.test_a_mirror_record_alone_refuses_and_conflicts'],
     'a stopped run starts again'),
    ('j01', J, "    return getattr(type(exc), 'kind', None) == 'planned' and not isinstance(exc, RuntimeError) \\",
     "    return getattr(type(exc), 'kind', None) == 'planned' \\",
     'br', ['TestBoxJob.test_is_planned'], "a RuntimeError with kind 'planned' (EngineFailure-like) is a planned stop"),
    # ---------------------------------------------------------------- m1_box_v2 (F2)
    ('m01', M, "    drop = PROFILE_SETTINGS_DROP.get(profile, ())", "    drop = ()",
     'm1', ['L1aF2.test_the_r3a_profile_ships_three_settings_files'], 'the r3a profile ships presets_meta.json'),
    ('m02', M, "    return BG.DENY + (R3A_DENY if profile == 'r3a' else ())", "    return BG.DENY",
     'm1', ['L1aF2.test_an_r3a_plan_with_presets_meta_is_refused_three_ways'], 'no r3a deny for presets_meta.json'),
    ('m03', M, "    if profile == 'r3a' and any(", "    if False and any(",
     'm1', ['L1aF2.test_an_r3a_plan_with_presets_meta_is_refused_three_ways'], 'no explicit r3a check'),
    ('m04', M, "for rel in settings_of(profile)}", "for rel in MH_SETTINGS}",
     'm1', ['L1aF2.test_an_r3a_plan_with_presets_meta_is_refused_three_ways',
            'L1aF2.test_the_r3a_profile_ships_three_settings_files'], 'the r3a pin-set rows hold presets_meta.json'),
    ('m05', M, "    if now + n * 60 <= before:", "    if False:",
     'm1', ['L1aF2Box.test_extend_never_shortens'], 'extend N shortens the deadline'),
    ('m06', M, "    if not isinstance(after, (int, float)) or after < before or after < now + n * 60 - 60:",
     "    if False:", 'm1', ['L1aF2Box.test_extend_never_shortens'], 'extend does not read the deadline back'),
    ('m07', M, "    if got != want:\n        if os.path.lexists(part):", "    if False:\n        if os.path.lexists(part):",
     'm1', ['L1aF2Box.test_fetch_checks_the_sha'], "fetch keeps a copy without the box's sha256"),
    ('m08', M, "    if r.returncode != 0 or st.get('deleted') is not True or st.get('delete_unconfirmed'):",
     "    if False:", 'm1', ['L1aF2Box.test_finish_reports_the_cost'], 'finish passes an unconfirmed delete'),
    ('m09', M, "    e = dict(os.environ, **env_vb())", "    e = dict(os.environ, **ENV_VB)",
     'm1', ['L1aF2Box.test_the_vastbox_files_come_from_the_override'], "vb() ignores a round's own vastbox files"),
    # ---------------------------------------------------------------- fix round 1: MUST 1, every journal
    ('n01', B, "        if marks:\n            out.append(f'round {rid}: uncertain create call(s)",
     "        if False:\n            out.append(f'round {rid}: uncertain create call(s)",
     'br', ['TestJournalOrphans.test_a_crash_between_the_marker_and_the_state_save',
            'TestJournalOrphans.test_the_reviewer_s_p1_case'],
     "MUST 1: a create marker only in a round's vastbox journal does not refuse open and rent"),
    ('n02', B, "            if b['status'] == 'open' and str(iid) != str(live):", "            if False:",
     'br', ['TestJournalOrphans.test_open_and_unconfirmed_boxes_of_a_journal'],
     'MUST 1: a box open in a vastbox journal that the state does not record live (a crash orphan) passes'),
    ('n03', B, "            elif b['status'] == 'UNCONFIRMED' and not (str(iid) == str(live) and st.get('delete_unconfirmed')):",
     "            elif False:", 'br', ['TestJournalOrphans.test_open_and_unconfirmed_boxes_of_a_journal'],
     "MUST 1: a delete never confirmed in a vastbox journal passes"),
    ('n04', B, "        probs = global_problems(self.cfg, own=self.round_id)   # MUST 1",
     "        probs = []   # MUST 1", 'br', ['TestJournalOrphans.test_a_crash_between_the_marker_and_the_state_save'],
     'MUST 1: resume ignores the journals and says "open a new round"'),
    ('n05', B, "        elif ev == 'uncertain_cleared':\n            marks.pop(r.get('create_call'), None)\n        try:",
     "        elif False:\n            marks.pop(r.get('create_call'), None)\n        try:",
     'br', ['TestJournalOrphans.test_the_forked_journal_reader_agrees_with_vastbox'],
     "MUST 1: the forked journal reader differs from vastbox's (a cleared marker stays open)"),
    # ---------------------------------------------------------------- MUST 2 (ruling 1): any exception tears down
    ('n06', B, "        except BaseException as e:                           # ruling 1: any other exception tears down "
               "too\n            self.fail_down('check', e, ruling)",
     "        except BaseException as e:                           # ruling 1: any other exception tears down "
     "too\n            pass", 'br', ['TestRuling1.test_check_tears_down_on_any_exception'],
     "MUST 2: a laptop-side exception in check leaves the box billing"),
    ('n07', B, "        except BoxFault as e:                                # ruling 1",
     "        except HostRefused as e:                             # ruling 1",
     'br', ['TestRuling1.test_check_tears_down_on_any_exception'],
     'MUST 2: a box that does not answer in check is not refused as a host fault'),
    ('n08', B, "        ex = (EXCLUDE_FAULT, [f'{step}: {e}'[:400]]) if isinstance(e, BoxFault) else None",
     "        ex = None", 'br', ['TestRuling1.test_an_exception_at_each_step_leaves_no_box'],
     "MUST 2: a box fault at a later step does not exclude the host"),
    ('n09', B, "        raise BoxFault(f'the {mode} probe gave no result", "        raise BoxError(f'the {mode} probe gave no result",
     'br', ['TestRuling1.test_check_tears_down_on_any_exception'],
     'MUST 2: ssh 255, a probe timeout or a parse error is not a box fault'),
    ('n10', R, "    with rnd.session(ruling):\n        if not rnd.has('rented'):",
     "    with contextlib.nullcontext():\n        if not rnd.has('rented'):",
     'kr', ['TestReader.test_judge_session_tears_down_at_any_step'], 'MUST 2: a judge round runs outside session()'),
    ('n11', R, "    if not rnd.in_session():\n        raise ReaderError(f'round {rnd.round_id}: prepare_judge runs",
     "    if False:\n        raise ReaderError(f'round {rnd.round_id}: prepare_judge runs",
     'kr', ['TestReader.test_box_steps_only_inside_a_session'], 'MUST 2: prepare_judge runs outside a session'),
    ('n12', R, "        if not r.in_session():\n            raise ReaderError(f'round {r.round_id}: the judge box is used",
     "        if False:\n            raise ReaderError(f'round {r.round_id}: the judge box is used",
     'kr', ['TestReader.test_box_steps_only_inside_a_session'], 'MUST 2: the reader launches outside a session'),
    ('n13', R, "        if not rnd.in_session():\n            raise ReaderError(f'{spec[\"read_id\"]}: its box",
     "        if False:\n            raise ReaderError(f'{spec[\"read_id\"]}: its box",
     'kr', ['TestReader.test_box_steps_only_inside_a_session'], "MUST 2: poll reaches a box outside its session"),
    # ---------------------------------------------------------------- SHOULD 1: teardown first, nothing hidden
    ('n16', B, "            self.teardown('licence refusal', ruling='must 4: a licence refusal stops the run')",
     "            pass", 'br', ['TestTeardownFirst.test_a_failing_stop_write_never_skips_the_licence_teardown',
                            'TestStage.test_a_licence_refusal_stops_the_run'], 'SHOULD 1: a licence stop leaves its box'),
    ('n17', B, "        except Exception as e:                               # noqa: BLE001 - reported; the teardown "
               "already ran\n            werr = e",
     "        except ZeroDivisionError as e:\n            werr = e",
     'br', ['TestTeardownFirst.test_a_failing_stop_write_never_skips_the_licence_teardown'],
     'SHOULD 1: a failed stop write replaces the LicenceStop'),
    ('n18', B, "        if err is not None:\n            err.add_note(msg", "        if False:\n            err.add_note(msg",
     'br', ['TestTeardownFirst.test_a_delete_unconfirmed_is_never_hidden'],
     'SHOULD 1: a LicenceStop hides the DeleteUnconfirmed of its teardown'),
    ('n19', B, "        if err is not None:\n            for n in notes:", "        if False:\n            for n in notes:",
     'br', ['TestTeardownFirst.test_a_delete_unconfirmed_is_never_hidden'],
     'SHOULD 1: a HostRefused hides the DeleteUnconfirmed of its teardown'),
    ('n20', B, "            except Exception as e:                           # noqa: BLE001 - reported; the teardown "
               "already ran\n                notes.append(f'the exclude list was not written",
     "            except ZeroDivisionError as e:\n                notes.append(f'the exclude list was not written",
     'br', ['TestTeardownFirst.test_a_failing_exclude_write_never_skips_the_host_teardown'],
     'SHOULD 1: a failed exclude write replaces the HostRefused'),
    # ---------------------------------------------------------------- SHOULD 2: the delete is waited for
    ('n21', B, "        rc, out, stopped = self._vb_child(['delete'], capture=True, limit_s=VB_DELETE_LIMIT_S)",
     "        p = subprocess.run([self.cfg.python, '-I', self.cfg.vastbox, 'delete'], capture_output=True, text=True, "
     "env=dict(os.environ, **self.vb_env()))\n        rc, out, stopped = p.returncode, p.stdout + p.stderr, None",
     'br', ['TestSignalsAndProgress.test_a_signal_never_cuts_the_delete'],
     "SHOULD 2: vastbox delete runs in the caller's process group, and a signal cuts it"),
    ('n22', B, "                    except KeyboardInterrupt as e:\n                        stopped = e",
     "                    except ZeroDivisionError as e:\n                        stopped = e",
     'br', ['TestSignalsAndProgress.test_a_signal_never_cuts_the_delete'],
     'SHOULD 2: an interrupt ends the wait for vastbox delete'),
    # ---------------------------------------------------------------- SHOULD 3: the stall rule under the CLI
    ('n23', B, "        self.log('observe', job=job, heartbeat=hb, counters=cn, state=state, t=t)", "        pass",
     'br', ['TestSignalsAndProgress.test_the_stall_rule_holds_across_processes'], 'SHOULD 3: observe() is not journalled'),
    ('n24', B, "            if e.get('ev') == 'observe':", "            if False:",
     'br', ['TestSignalsAndProgress.test_the_stall_rule_holds_across_processes'], 'SHOULD 3: no replay on load'),
    # ---------------------------------------------------------------- SHOULD 4 and 5: the regime and the quota
    ('n25', B, "        elif BLAS_KEY.match(k):", "        elif False:",
     'br', ['TestRegimeKeysAndQuota.test_run_env_never_sets_a_regime_key'], 'SHOULD 4: run(env) sets a BLAS key'),
    ('n26', B, "        if k in declared or k in JOB_KEYS:", "        if k in JOB_KEYS:",
     'br', ['TestRegimeKeysAndQuota.test_run_env_never_sets_a_regime_key'],
     "SHOULD 4: run(env) overrides a key of the role's declared environment"),
    ('n27', B, "        bad = env_problems(self.role, env)\n        if bad:", "        bad = []\n        if bad:",
     'br', ['TestRegimeKeysAndQuota.test_run_env_never_sets_a_regime_key'], 'SHOULD 4: run() never checks its env'),
    ('n28', B, "    if role == 'judge':\n        return (), JUDGE_SET", "    if role == 'judge':\n        return (), ()",
     'br', ['TestPure.test_declared_env', 'TestCheck.test_a_gemm_crash_refuses_any_role'],
     "SHOULD 4: the judge's probes run under another environment than lj_adult"),
    ('n29', R, "        unset, sets = BR.declared_env('judge')\n        env = ", "        unset, sets = (), ()\n        env = ",
     'kr', ['TestReader.test_a_read'], "SHOULD 4: lj_adult runs under another environment than the judge's declared one"),
    ('n30', B, "        if cpus is None and s['quota'] == 'refuse':", "        if cpus is None and self.role == 'server':",
     'br', ['TestRegimeKeysAndQuota.test_a_cpu_box_without_a_quota_is_refused'],
     'SHOULD 5: a cpu box with no cpu.max quota is used'),
    # ---------------------------------------------------------------- SHOULD 6: crash-atomic stops, the mirror
    ('n31', ST, "    tmp = os.path.join(d, f'.{name}.{os.getpid()}.{os.urandom(4).hex()}.tmp')", "    tmp = path",
     'st', ['TestCrashAtomic.test_the_name_never_shows_a_partial_file'],
     "SHOULD 6: the record is written at its own name (a crash leaves a partial record)"),
    ('n32', ST, "        except FileExistsError:\n            return _existing(path, data)",
     "        except FileExistsError:\n            return 'written'",
     'st', ['TestCrashAtomic.test_two_writers_of_the_same_record_never_conflict'],
     'SHOULD 6: a writer that lost the race reports its own record as written'),
    ('n33', ST, "                if p == self.path(run_id):\n                    self._mirror_quiet(run_id)",
     "                if False:\n                    self._mirror_quiet(run_id)",
     'st', ['TestCrashAtomic.test_read_and_refuse_write_a_missing_mirror'], 'SHOULD 6: read() never writes a missing mirror'),
    ('n34', ST, "            if os.path.isfile(self.path(run_id)):\n                self._mirror_quiet(run_id)",
     "            if False:\n                self._mirror_quiet(run_id)",
     'st', ['TestCrashAtomic.test_read_and_refuse_write_a_missing_mirror'],
     'SHOULD 6: refuse_if_stopped() never writes a missing mirror'),
    ('n35', R, "        store.mirror_missing(run_id)                  # a record written",
     "        pass                                          # a record written",
     'kk', ['TestStopRecordOnRestart.test_a_record_written_while_d_was_down_reaches_d_at_the_next_open'],
     'SHOULD 6: open_keep never writes a missing mirror'),
    # ---------------------------------------------------------------- SHOULD 8 and the NITs
    ('n36', R, "        except BR.LicenceStop as e:                      # must 4",
     "        except ZeroDivisionError as e:                   # must 4",
     'kr', ['TestReader.test_a_licence_refusal_at_launch_stops_the_run'],
     'SHOULD 8: a laptop-side licence refusal at launch leaves the box and writes no stop record'),
    ('n37', R, "        if spec['run_id'] != r.run_id:", "        if False:",
     'kr', ['TestReader.test_launch_refusals'], "NIT: launch takes a spec of another run"),
    ('n38', B, "            if i == len(lines) - 1:                        # no newline after it: the last write was cut",
     "            if False:", 'br', ['TestTornJournals.test_read_and_append'],
     'NIT: a torn last line makes the round unreadable'),
    ('n39', B, "        if size and os.pread(fd, 1, size - 1) != b'\\n':", "        if False:",
     'br', ['TestTornJournals.test_read_and_append'], 'NIT: a line appended after a torn one joins it'),
    ('n40', B, "        if rec.get('ev') == TORN and rec.get('line') in bad:", "        if False:",
     'br', ['TestTornJournals.test_read_and_append'], "NIT: the torn_line record does not close the torn line"),
    ('n41', M, "    if w in BOX_VERBS:\n        if not isinstance(a.ruling, str) or len(a.ruling.strip()) < 8:",
     "    if False:\n        if not isinstance(a.ruling, str) or len(a.ruling.strip()) < 8:",
     'm1', ['L1aRulingVerbs.test_box_verbs_need_a_ruling'], 'NIT: an m1_box_v2 box verb runs without --ruling'),
    # ---------------------------------------------------------------- the R3a help tree (17 Nov ruling)
    ('n42', M, "    if got != R3A_HELP_MANIFEST_SHA256:", "    if False:",
     'm1', ['L1aHelpTree.test_a_stage_without_the_pin_or_with_another_is_refused'],
     'an r3a stage ships a help tree other than the pinned one'),
    ('n43', M, "    if R3A_HELP_MANIFEST_SHA256 is None:", "    if False:",
     'm1', ['L1aHelpTree.test_a_stage_without_the_pin_or_with_another_is_refused'],
     'an r3a stage ships a help tree with no pin'),
    ('n44', M, "    if r3a_help_check(files, rec.get('profile')) != rec.get('r3a_help_manifest_sha256'):", "    if False:",
     'm1', ['L1aHelpTree.test_an_r3a_stage_ships_the_pinned_help_tree'],
     'push takes a stage that recorded another help tree manifest'),
    ('n45', M, "    return None if box.endswith(R3A_HELP_EXTS) else f'not a help file",
     "    return None if True else f'not a help file", 'm1', ['L1aHelpTree.test_a_fixture_tree_in_a_temp_repository'],
     'a file of another kind under the help tree ships'),
    ('n46', M, "    if R3A_HELP in PROFILE_CODE.get(profile, ()):     # the r3a profile", "    if False:     # the r3a profile",
     'm1', ['L1aHelpTree.test_an_r3a_stage_ships_the_pinned_help_tree'], 'the r3a profile ships no help tree'),
    ('n47', R, "                rnd.licence_stop(name, str(e))           # raises (LicenceStop, or the teardown's",
     "                pass  # (LicenceStop, or the teardown's",
     'kr', ['TestReader.test_judge_session_tears_down_at_any_step'],
     'must 4: a licence refusal of the judge code in prepare_judge writes no stop record'),
    ('n48', R, ("        _, pr = rnd.probe('pid', f'{att}/pid', out, timeout=BR.PROBE_TIMEOUT_S)     # patch 4 v2, NIT 2\n"
                "        rc, text = rnd.ssh(",
                "            raise ReaderError(f'{spec[\"read_id\"]}: the box did not answer ({rc}): {text.strip()[-200:]}')\n"
                "        return 'OUT_YES' in text"),
     ("        rc, text = rnd.ssh(",
      "            raise ReaderError(f'{spec[\"read_id\"]}: the box did not answer ({rc}): {text.strip()[-200:]}')\n"
      "        _, pr = rnd.probe('pid', f'{att}/pid', out, timeout=BR.PROBE_TIMEOUT_S)\n        return 'OUT_YES' in text"),
     'kr', ['TestReader.test_a_read_that_ends_between_the_two_box_checks_is_done'],
     'v1\'s order: OUT is checked before the process, so a read that ends between the checks is taken for lost'),
    # ---------------------------------------------------------------- patch 4: the network lock ((A), (c))
    ('p01', J, "    if net == 'unix':                                            # first: no thread, no entry code before the lock",
     "    if False:", 'br', ['TestNetLockJob.test_a_locked_job_tree_makes_no_socket_but_af_unix',
                          'TestNetLockRound.test_a_server_box_locks_every_job_and_eval_and_train_boxes_do_not'],
     'the ruling\'s mutant 1: the filter is skipped (a server job runs unlocked)'),
    ('p02', N, ("    r = libc.syscall(ctypes.c_long(NR_SECCOMP), ctypes.c_long(SECCOMP_SET_MODE_FILTER),\n"
                "                     ctypes.c_long(SECCOMP_FILTER_FLAG_TSYNC), ctypes.c_void_p(ctypes.addressof(fprog)))"),
     "    r = 0", 'br', ['TestNetLockJob.test_a_locked_job_tree_makes_no_socket_but_af_unix'],
     'the filter is skipped inside install() (no_new_privs only): the self-test must catch it'),
    ('p03', N, "ALLOWED_DOMAINS = (AF_UNIX,)", "ALLOWED_DOMAINS = (AF_UNIX, 2)",
     'br', ['TestNetLockPure.test_the_filter_refuses_every_socket_domain_but_af_unix',
            'TestNetLockJob.test_a_locked_job_tree_makes_no_socket_but_af_unix'],
     'the ruling\'s mutant 2: AF_INET is allowed'),
    ('p04', N, "ALLOWED_DOMAINS = (AF_UNIX,)", "ALLOWED_DOMAINS = (AF_UNIX, 10)",
     'br', ['TestNetLockPure.test_the_filter_refuses_every_socket_domain_but_af_unix',
            'TestNetLockJob.test_a_locked_job_tree_makes_no_socket_but_af_unix'], 'AF_INET6 is allowed'),
    ('p05', N, "    if rec['problems']:\n        raise NetLockError('the network lock failed its self-test: '",
     "    if False:\n        raise NetLockError('the network lock failed its self-test: '",
     'br', ['TestNetLockJob.test_a_lock_that_fails_stops_the_job_before_its_entry', 'TestNetLockJob.test_the_wrapper'],
     'the ruling\'s mutant 3: the self-test result is ignored (in lock())'),
    ('p06', J, "        if stop is not None:\n            write_once(os.path.join(status, 'stop.json'), stop)\n            return EXIT_CRASH",
     "        if False:\n            write_once(os.path.join(status, 'stop.json'), stop)\n            return EXIT_CRASH",
     'br', ['TestNetLockJob.test_a_lock_that_fails_stops_the_job_before_its_entry'],
     'the self-test result is ignored (in box_job: the entry runs after a failed lock)'),
    ('p07', N, "        if not isinstance(r, dict) or r.get('made') is not False or r.get('errno') not in REFUSED_ERRNOS:",
     "        if not isinstance(r, dict) or r.get('made') is not False:",
     'br', ['TestNetLockPure.test_problems_of_a_self_test_report'],
     'a refusal with another errno (EAFNOSUPPORT: no IPv6, not the filter) passes the self-test'),
    ('p08', N, "    for k, name in (('inet', 'AF_INET'), ('inet6', 'AF_INET6')):",
     "    for k, name in (('inet', 'AF_INET'),):",
     'br', ['TestNetLockPure.test_problems_of_a_self_test_report'], 'the self-test never checks AF_INET6'),
    ('p09', N, "SECCOMP_FILTER_FLAG_TSYNC = 1", "SECCOMP_FILTER_FLAG_TSYNC = 0",
     'br', ['TestNetLockJob.test_a_thread_started_before_the_lock_is_locked_too'],
     'no TSYNC: a thread that existed before the lock is not locked'),
    ('p10', N, "SOCKET_CALLS = {'socket': 41, 'socketpair': 53}", "SOCKET_CALLS = {'socket': 41}",
     'br', ['TestNetLockPure.test_the_filter_refuses_every_socket_domain_but_af_unix',
            'TestNetLockJob.test_a_locked_job_tree_makes_no_socket_but_af_unix'], 'socketpair\'s domain is not checked'),
    ('p11', N, "IO_URING = {'io_uring_setup': 425, 'io_uring_enter': 426, 'io_uring_register': 427}", "IO_URING = {}",
     'br', ['TestNetLockPure.test_the_filter_refuses_every_socket_domain_but_af_unix',
            'TestNetLockJob.test_a_locked_job_tree_makes_no_socket_but_af_unix'],
     'io_uring is allowed (IORING_OP_SOCKET makes a socket without socket())'),
    ('p12', N, "    if fb is not None and fa is not None and fa <= fb:", "    if False:",
     'br', ['TestNetLockPure.test_problems_of_a_self_test_report'],
     'a child with no filter more than before the lock passes (another layer\'s filter is taken for ours)'),
    ('p13', J, "    missing = [k for k in VALUE_FLAGS if k not in opts]",
     "    opts.setdefault('--net', 'open')\n    missing = [k for k in VALUE_FLAGS if k not in opts]",
     'br', ['TestNetLockJob.test_net_is_required'], 'a launch without --net runs open'),
    ('p14', J, "    if status_return and not (value is None or (type(value) is int and value == 0)):", "    if False:",
     'br', ['TestNetLockJob.test_status_return', 'TestNetLockRound.test_a_failed_hdri_fetch_is_a_crash_of_the_round_not_the_run'],
     'an entry that returned exit status 1 is done'),
    ('p15', B, "landlock='refuse', regime='native', blender=True, gpu_min_mib=0, quota='refuse', net='unix'),",
     "landlock='refuse', regime='native', blender=True, gpu_min_mib=0, quota='refuse', net='open'),",
     'br', ['TestNetLockPure.test_the_lock_is_the_server_role_s_alone',
            'TestNetLockRound.test_a_server_box_locks_every_job_and_eval_and_train_boxes_do_not'],
     'the server role runs open'),
    ('p16', B, "f'--status {status} --net {jnet} --root", "f'--status {status} --net open --root",
     'br', ['TestNetLockRound.test_a_server_box_locks_every_job_and_eval_and_train_boxes_do_not'],
     'run() launches every job open whatever job_net says'),
    ('p17', B, "    if net == 'open' and entry not in NET_OPEN_ALLOW:", "    if False:",
     'br', ['TestNetLockRound.test_net_open_is_only_for_the_hdri_fetch_and_only_first',
            'TestPatch4V2.test_net_open_is_only_for_the_allowlist_in_every_role',
            'TestPatch4V2.test_a_bad_plan_rents_nothing'],
     'any entry may ask for net=\'open\' on a server box'),
    ('p18', B, "            if any(e.get('net') != 'open' for e in runs):", "            if False:",
     'br', ['TestNetLockRound.test_net_open_is_only_for_the_hdri_fetch_and_only_first'],
     'the HDRI fetch may run open after Blender or an episode started'),
    ('p19', B, "        if open_left:", "        if False:",
     'br', ['TestNetLockRound.test_net_open_is_only_for_the_hdri_fetch_and_only_first'],
     'a locked job starts while the open HDRI fetch still runs'),
    ('p20', B, "        if fixed:", "        if False:",
     'br', ['TestNetLockRound.test_spec_over_cannot_set_the_lock'], 'spec_over={\'net\': \'open\'} unlocks a server round'),
    ('p21', B, "    if net not in (None, 'open', 'unix'):", "    if False:",
     'br', ['TestNetLockRound.test_net_open_is_only_for_the_hdri_fetch_and_only_first'],
     'run(net=\'unix\' or another value) is taken as the role\'s'),
    ('p22', B, ("            res = rnd.wait_jobs([j['job']], ruling, poll_s=plan.get('poll_s'), max_wait_s=plan.get('max_wait_s'))\n"
                "            out['jobs'][j['job']] = res[j['job']]['state']"), "            pass",
     'br', ['TestNetLockRound.test_a_session_runs_the_open_job_first_and_to_its_end',
            'TestNetLockRound.test_a_failed_open_job_ends_the_session_before_any_locked_job'],
     'a session does not wait for the open job before it starts the locked ones'),
    ('p23', B, "{\" --status-return\" if status_return else \"\"}", "{\"\"}",
     'br', ['TestNetLockRound.test_a_failed_hdri_fetch_is_a_crash_of_the_round_not_the_run'],
     'the HDRI fetch\'s exit status is not read (a failed fetch is done)'),
    ('p24', B, "    if not isinstance(rec.get('landlock_abi'), int) or rec['landlock_abi'] < 1:",
     "    if not (rec.get('unshare_rn') or {}).get('ok') or not isinstance(rec.get('landlock_abi'), int) or rec['landlock_abi'] < 1:",
     'br', ['TestNetLockRound.test_capeff_and_unshare_are_recorded_never_refused',
            'TestNetLockPure.test_the_host_probe_records_capeff_and_unshare'],
     'ruling (c) broken: a host where unshare -rn fails is refused'),
    ('p25', P, "            'lsm': lsm if lsm is not None else 'unreadable', 'cap_eff': st.get('CapEff'), 'unshare_rn': unshare_rn()}",
     "            'lsm': lsm if lsm is not None else 'unreadable', 'cap_eff': st.get('CapEff')}",
     'br', ['TestNetLockPure.test_the_host_probe_records_capeff_and_unshare'], 'the host probe drops the unshare record'),
    ('p26', B, "               'cap_eff': host.get('cap_eff'), 'unshare_rn': host.get('unshare_rn')}     # ruling (c): record only",
     "               }", 'br', ['TestNetLockRound.test_capeff_and_unshare_are_recorded_never_refused'],
     'the checked record drops CapEff and the unshare result'),
    ('p27', B, "        if not self.spec['blender']:\n            raise BoxError('m1_box_v2 bundles go to server and eval boxes only')",
     "        if self.role != 'server':\n            raise BoxError('m1_box_v2 bundles go to server and eval boxes only')",
     'br', ['TestNetLockRound.test_stage_m1_goes_to_eval_boxes_too'], 'an eval box cannot get the server bundle'),
    ('p28', B, "                rnd.run(j['job'], j['bundle'], j['entry'], j.get('args') or [], ruling, records_stop=False,",
     "                rnd.run(j['job'], j['bundle'], j['entry'], j.get('args') or [], ruling, records_stop=True,",
     'br', ['TestNetLockRound.test_a_session_runs_the_open_job_first_and_to_its_end'],
     'a failed HDRI fetch in a session writes the run\'s stop record'),
    # patch 4, the v2 review's items: one ssh blip never ends a round (SHOULD), NIT 1-4, the code root
    ('p33', B, "        except BoxFault as e:                            # no answer: unknown, as a failed status read is",
     "        except ZeroDivisionError as e:                   # no answer: unknown, as a failed status read is",
     'br', ['TestPatch4Review.test_four_poll_blips_then_an_answer_go_on'], 'one pid-probe blip ends the poll'),
    ('p34', B, "UNKNOWN_LIMIT = 5", "UNKNOWN_LIMIT = 2",
     'br', ['TestPatch4Review.test_four_poll_blips_then_an_answer_go_on'], 'two blips in a row end a round'),
    ('p35', B, "UNKNOWN_LIMIT = 5", "UNKNOWN_LIMIT = 9",
     'br', ['TestPatch4Review.test_five_poll_blips_in_a_row_tear_the_session_down'], 'five blips in a row go on'),
    ('p36', B, "                self.cfg.sleep(UNKNOWN_PAUSE_S)", "                pass",
     'br', ['TestPatch4Review.test_four_poll_blips_then_an_answer_go_on',
            'TestPatch4Review.test_five_poll_blips_in_a_row_tear_the_session_down'], 'no pause between the tries'),
    ('p37', B, "            self.log('poll_unknown', job=job, n=n, limit=UNKNOWN_LIMIT, why=str(p.get('why'))[-200:])",
     "            pass",
     'br', ['TestPatch4Review.test_four_poll_blips_then_an_answer_go_on'], 'an unknown poll is not journalled'),
    ('p38', R, "            except (BR.BoxFault, ReaderError) as e:", "            except ZeroDivisionError as e:",
     'kr', ['TestReader.test_four_view_blips_then_an_answer_go_on'], 'one blip ends a read'),
    ('p39', R, "                rnd.cfg.sleep(BR.UNKNOWN_PAUSE_S)", "                pass",
     'kr', ['TestReader.test_four_view_blips_then_an_answer_go_on'], 'the reader retries with no pause'),
    ('p40', R, "                if n == BR.UNKNOWN_LIMIT:", "                if n == 2:",
     'kr', ['TestReader.test_four_view_blips_then_an_answer_go_on'], 'two reader blips end a read'),
    ('p41', B, "        if not self.in_session():\n            raise BoxError(f'round {self.round_id}: {step} runs only",
     "        if False:\n            raise BoxError(f'round {self.round_id}: {step} runs only",
     'br', ['TestPatch4Review.test_the_steps_run_only_inside_a_session'], 'NIT 2: no session guard'),
    ('p42', B, "        self._need_session('rent')", "        pass",
     'br', ['TestPatch4Review.test_the_steps_run_only_inside_a_session'], 'NIT 2: rent outside a session'),
    ('p43', B, "        self._need_session('stage')", "        pass",
     'br', ['TestPatch4Review.test_the_steps_run_only_inside_a_session'], 'NIT 2: stage outside a session'),
    ('p44', B, "        self._need_session('stage_m1')", "        pass",
     'br', ['TestPatch4Review.test_the_steps_run_only_inside_a_session'], 'NIT 2: stage_m1 outside a session'),
    ('p45', B, "        self._need_session('run')", "        pass",
     'br', ['TestPatch4Review.test_the_steps_run_only_inside_a_session'], 'NIT 2: run outside a session'),
    ('p46', B, "        self._need_session('fetch')", "        pass",
     'br', ['TestPatch4Review.test_the_steps_run_only_inside_a_session'], 'NIT 2: fetch outside a session'),
    ('p47', B, "        elif LOADER_KEY.match(k):", "        elif False:",
     'br', ['TestPatch4Review.test_run_env_never_sets_a_loader_key'], 'NIT 3: LD_PRELOAD passes run(env)'),
    ('p48', B, "        inflight = ('; or a create is running in another process right now",
     "        inflight = ''[:0] and ('; or a create is running in another process right now",
     'br', ['TestPatch4Review.test_an_uncertain_create_says_another_process_may_be_creating'],
     'NIT 4: the refusal does not name a create in flight'),
    ('p49', B, "stdout=sink, stderr=subprocess.STDOUT if capture else None, start_new_session=True)",
     "stdout=sink, stderr=subprocess.STDOUT if capture else None, start_new_session=False)",
     'br', ['TestPatch4Review.test_a_group_signal_never_cuts_the_delete'],
     'the reviewer\'s N4: create/delete children share the process group (a group signal cuts them)'),
    ('p50', B, "            _SESSIONS['old'] = signal.signal(signal.SIGTERM, _sigterm_to_interrupt)",
     "            _SESSIONS['old'] = signal.getsignal(signal.SIGTERM)",
     'br', ['TestPatch4Review.test_a_sigterm_in_a_session_body_tears_down'],
     'the reviewer\'s N5: a SIGTERM in a session body kills the process, no teardown'),
    ('p51', J, "    os.chdir(root)                                               # the job's working folder: the code root",
     "    pass", 'br', ['TestBoxJob.test_the_working_folder_is_the_code_root'], 'box_job leaves the working folder'),
    ('p52', B, "        root = f'{self.bundle_root(bundle)}/code'        # patch 4: every job's working folder (box_job --root)",
     "        root = self.bundle_root(bundle)", 'br', ['TestRun.test_a_job_runs_in_its_code_bundle_s_root'],
     'a box job runs in the bundle folder, not its code root'),
    ('p53', J, "    if not f.startswith(r + os.sep):", "    if False:",
     'br', ['TestBoxJob.test_the_working_folder_is_the_code_root'], 'an entry outside the code root runs'),
    ('p54', B, "    if not path.startswith('code/'):                     # patch 4: the job runs in the bundle's code root",
     "    if False:", 'br', ['TestRun.test_entry_and_job_names'], 'an entry outside code/ is launched'),
    ('p55', ST, "                if not isinstance(rec, dict):", "                if False:",
     'st', ['TestWriteOnce.test_a_corrupt_record_is_named_and_still_refuses'], 'a garbled stop record reads as data'),
    ('p56', B, "        rel = [w for w in (relative_arg_problem(a) for a in list(args) + list((env or {}).values())) if w]",
     "        rel = []",
     'br', ['TestRun.test_run_refuses_relative_data_arguments', 'TestPatch4V2.test_relative_arguments_and_env_values'], 'run() launches a job with a data/ or ../ argument'),
    ('p57', B, "RELATIVE_SPLIT = re.compile(r'[=:,@]')", "RELATIVE_SPLIT = re.compile(r'[=]')",
     'br', ['TestPatch4V2.test_relative_arguments_and_env_values'],
     'patch 4 v2, NIT 1: a:data/x, x.json:data/y.json, a,data/x and @data/args go'),
    ('p58', J, "    os.environ['CHARGEN_BOX_BUNDLE'] = os.path.dirname(root)     # the bundle (<W>/b/<bundle>): data at ./data",
     "    pass", 'br', ['TestBoxJob.test_the_working_folder_is_the_code_root',
                         'TestRun.test_a_job_runs_in_its_code_bundle_s_root'], 'the job has no $CHARGEN_BOX_BUNDLE'),
    ('p59', B, "        elif k in BOX_JOB_KEYS:", "        elif False:",
     'br', ['TestPatch4Review.test_run_env_never_sets_a_box_job_key'], 'run(env) overrides $CHARGEN_BOX_BUNDLE'),
    # patch 4, for P26b's G14 judge read: a keep image is <sha256>.jpg or <sha256>.png, nothing else
    ('p29', R, "n not in tuple(f'{h}.{x}' for x in IMAGE_EXTS)", "not n.startswith(f'{h}.')",
     'kr', ['TestSpecImageNames.test_names'], 'a keep image may have any extension'),
    ('p30', R, "IMAGE_EXTS = ('jpg', 'png')", "IMAGE_EXTS = ('jpg',)",
     'kr', ['TestSpecImageNames.test_names', 'TestReader.test_a_read_of_png_images'], 'a PNG keep read is refused'),
    ('p31', B, "                BG.Rule('keep_images_png', 'data', 'data/keep/*/*/*.png', 'pinset:keep', g)]",
     "                ]",
     'br', ['TestPure.test_l1a_rules_are_a_clean_allowlist_per_role', 'TestBundles.test_role_rules'],
     'a PNG keep image cannot go to the judge box'),
    ('p32', B, "                BG.Rule('keep_images_png', 'data', 'data/keep/*/*/*.png', 'pinset:keep', g)]",
     "                BG.Rule('keep_images_png', 'data', 'data/keep/*/*/*', 'pinset:keep', g)]",
     'br', ['TestBundles.test_role_rules'], 'a keep image of any extension goes to the judge box'),
    # ---------------------------------------------------------------- the reviewer's eight (l1a_review/mut_run.py)
    ('x1', B, "        except BaseException as e:\n            if self.live() and not self.has('closed'):",
     "        except Exception as e:\n            if self.live() and not self.has('closed'):",
     'br', ['TestFetchAndTeardown.test_session_tears_down_on_an_exception'],
     'session(): a KeyboardInterrupt/SIGTERM in the body skips the teardown'),
    ('x2', R, "    except BaseException:\n        kr.close()\n        raise", "    except BaseException:\n        raise",
     'kk', ['TestStopRecordOnRestart.test_crash_after_the_record_was_written',
            'TestStopRecordOnRestart.test_crash_before_the_record_was_written',
            'TestStopRecordOnRestart.test_open_keep_sets_the_hook_itself'],
     'open_keep leaves the KeepRun open (lock held) when record_stop raises'),
    ('x3', B, "        if hp and s['landlock'] == 'refuse':", "        if hp:",
     'br', ['TestCheck.test_landlock_refuses_server_and_cpu_and_is_recorded_for_judge'],
     'Landlock 0 refuses judge and train boxes too'),
    ('x4', B, "        _, gm = self.probe('gemm', python=py, unset=unset, sets=sets, timeout=3600)",
     "        _, gm = self.probe('gemm', python=py, timeout=3600)",
     'br', ['TestCheck.test_server_regime', 'TestCheck.test_a_gemm_crash_refuses_any_role'],
     "the gemm probe runs without the role's declared environment"),
    ('x5', B, "            if self.live(st) and not st.get('delete_unconfirmed'):\n                self.teardown(f'rent failed",
     "            if False:\n                self.teardown(f'rent failed",
     'br', ['TestOpenAndRent.test_create_failures'], 'a box from a create that exited non-zero is left running'),
    ('x6', ST, "        if m and self._d_up() and os.path.isfile(m) and not os.path.lexists(p) and _read(m) != data:",
     "        if False:", 'st', ['TestWriteOnce.test_a_mirror_record_alone_refuses_and_conflicts'],
     'a local record is written although the D: mirror holds another one'),
    ('x7', B, "        if left >= minutes:\n            self.log('extend', minutes=minutes, call=False",
     "        if False:\n            self.log('extend', minutes=minutes, call=False",
     'br', ['TestExtendAndTend.test_extend_only_lengthens'],
     'extend_to calls vastbox extend although the deadline is far enough (vastbox would shorten it)'),
    ('x8', B, "        if st.get('uncertain_create'):\n            out.append(", "        if False:\n            out.append(",
     'br', ['TestOpenAndRent.test_another_round_s_unwatched_box_refuses_open_and_rent',
            'TestFetchAndTeardown.test_unconfirmed_deletes'], "open/rent ignore another round's uncertain create call"),
    # ---------------------------------------------------------------- patch 4 v2 (review of 17 Nov 18:48): M1, S1, S2, NITs
    ('f01', B, "        if name == TOOLS_BUNDLE:", "        if False:",
     'br', ['TestPatch4V2.test_a_stale_tools_bundle_is_refused_on_a_server_box'],
     "M1 (a): a stale l1a_tools bundle (716156e's box_job) is staged"),
    ('f02', B, "            if head is None or got[n] != head:", "            if head is None:",
     'br', ['TestPatch4V2.test_a_stale_tools_bundle_is_refused_on_a_server_box'],
     'M1 (a): a box tool whose bytes differ from HEAD is staged'),
    ('f03', B, "        out += [f'{n}: not one of the box tools' for n in sorted(set(got) - want)]", "        out += []",
     'br', ['TestPatch4V2.test_a_stale_tools_bundle_is_refused_on_a_server_box'],
     'M1 (a): an l1a_tools bundle with an extra file is staged'),
    ('f04', B, "        out += [f'{n}: missing' for n in sorted(want - set(got))]", "        out += []",
     'br', ['TestPatch4V2.test_a_stale_tools_bundle_is_refused_on_a_server_box'],
     'M1 (a): an l1a_tools bundle without box_netlock.py is staged'),
    ('f05', B, "        if bad:                                          # patch 4 v2, review M1 (b): never read as an outcome",
     "        if False:",
     'br', ['TestPatch4V2.test_a_box_job_that_ignores_net_makes_the_first_poll_raise',
            'TestPatch4V2.test_a_unix_job_without_a_passed_lock_record_makes_the_poll_raise',
            'TestPatch4V2.test_a_job_that_ended_without_started_json_makes_the_poll_raise'],
     'M1 (b): a job box_job did not run as launched is read as done'),
    ('f06', B, "    if ran and not (isinstance(lock, dict) and lock.get('ok') is True):", "    if False:",
     'br', ['TestPatch4V2.test_a_unix_job_without_a_passed_lock_record_makes_the_poll_raise'],
     'M1 (b): a locked job that ran without a passed lock record is read as done'),
    ('f07', B, "            return ['started.json is missing or not JSON']", "            return []",
     'br', ['TestPatch4V2.test_a_job_that_ended_without_started_json_makes_the_poll_raise'],
     'M1 (b): a job that ended without started.json is read as done'),
    ('f08', B, "    out = [f'started.json has {k} {started.get(k)!r}, the launch {v!r}' for k, v in want.items() if started.get(k) != v]",
     "    out = []",
     'br', ['TestPatch4V2.test_a_box_job_that_ignores_net_makes_the_first_poll_raise'],
     'M1 (b): started.json\'s net, root and status_return are not compared with the launch'),
    ('f09', J, "        else:\n            raise ValueError(f'unknown option {k!r}')", "        else:\n            i += 1",
     'br', ['TestPatch4V2.test_box_job_refuses_unknown_options'], 'M1 (c): box_job skips an unknown option'),
    ('f10', J, "        if k in opts:\n            raise ValueError(f'{k} is given twice')",
     "        if False:\n            raise ValueError(f'{k} is given twice')",
     'br', ['TestPatch4V2.test_box_job_refuses_unknown_options'], 'M1 (c): a repeated option takes its last value'),
    ('f11', J, "            if i + 1 >= len(head) or head[i + 1].startswith('--'):", "            if i + 1 >= len(head):",
     'br', ['TestPatch4V2.test_box_job_refuses_unknown_options'], 'M1 (c): an option takes the next option as its value'),
    ('f12', B, "        if s['net'] == 'unix':                           # patch 4 v2, review S1: the lock must hold on this host",
     "        if False:",
     'br', ['TestPatch4V2.test_check_runs_the_lock_s_self_test_on_server_boxes_only',
            'TestPatch4V2.test_check_refuses_a_host_that_cannot_hold_the_lock'],
     'S1: check never runs the lock\'s self-test'),
    ('f13', B, "        if rc != 0 or not last.startswith('@@NETLOCK@@ locked '):", "        if False:",
     'br', ['TestPatch4V2.test_check_refuses_a_host_that_cannot_hold_the_lock'],
     'S1: a host that refuses the lock passes check'),
    ('f14', B, "        if not marks and rc in (124, 255):", "        if False:",
     'br', ['TestPatch4V2.test_check_refuses_a_host_that_cannot_hold_the_lock'],
     'S1: a self-test with no answer is taken for a refused lock (the host excluded as NETLOCK_REFUSED)'),
    ('f15', B, "        if state == 'crash' and run_ev.get('net') == 'unix' and lock_refused(stop, lock):", "        if False:",
     'br', ['TestPatch4V2.test_a_lock_refused_at_a_job_start_is_the_host_s_fault_without_a_stop_record'],
     'S1: a lock refused at a job\'s start writes the run\'s stop record'),
    ('f16', B, "            and isinstance(lock, dict) and lock.get('ok') is False)", "            )",
     'br', ['TestPatch4V2.test_a_netlock_error_after_the_entry_started_writes_the_stop_record'],
     'S1: an entry\'s own NetLockError is taken for a refused lock (no stop record)'),
    ('f17', B, "        helpers = [j for j in plan.get('run') or [] if j['entry'] in NET_OPEN_ALLOW]",
     "        helpers = [j for j in plan.get('run') or [] if j.get('net') == 'open']",
     'br', ['TestPatch4V2.test_a_session_takes_its_helpers_from_the_allowlist'],
     'S2: the session takes its helpers from the plan\'s net flag'),
    ('f18', B, "        n = posixpath.normpath(piece)", "        n = piece",
     'br', ['TestPatch4V2.test_relative_arguments_and_env_values'], 'NIT 1: .//data/x, ./data and K=./data go'),
    ('f19', B, "        if '..' in piece.split('/'):", "        if False:",
     'br', ['TestPatch4V2.test_relative_arguments_and_env_values', 'TestRun.test_run_refuses_relative_data_arguments'],
     'NIT 1: a .. component goes'),
    ('f20', B, "for a in list(args) + list((env or {}).values())) if w]", "for a in list(args)) if w]",
     'br', ['TestPatch4V2.test_relative_arguments_and_env_values'], 'NIT 1: env values are not checked'),
    ('f21', B, "        out += [w for w in (relative_arg_problem(a) for a in args) if w]", "        pass",
     'br', ['TestPatch4V2.test_a_bad_plan_rents_nothing'], 'NIT 4: a plan\'s data/ argument is found only after rent'),
    ('f22', B, "    out += [w for w in (entry_problem(x.get('entry')), net_problem(x.get('entry'), x.get('net'))) if w]",
     "    pass",
     'br', ['TestPatch4V2.test_a_bad_plan_rents_nothing'], 'NIT 4: a plan\'s bad entry or net is found only after rent'),
    ('f23', B, "                out += [f'run[{i}]: {w}' for w in run_item_problems(x)]", "                pass",
     'br', ['TestPatch4V2.test_a_bad_plan_rents_nothing'], 'NIT 4: plan_problems skips run()\'s own checks'),
    ('f24', B, "    def probe(self, mode, *args, python=None, unset=(), sets=(), timeout=PROBE_TIMEOUT_S):",
     "    def probe(self, mode, *args, python=None, unset=(), sets=(), timeout=600):",
     'br', ['TestPatch4V2.test_probes_wait_120_s'], 'NIT 2: a probe waits 600 s'),
    ('f25', B, "            _, pr = self.probe('pid', f'{status}/pid', 'box_job.py', status, timeout=PROBE_TIMEOUT_S)",
     "            _, pr = self.probe('pid', f'{status}/pid', 'box_job.py', status, timeout=600)",
     'br', ['TestPatch4V2.test_probes_wait_120_s'], 'NIT 2: the pid probe waits 600 s'),
    ('f26', R, "        _, pr = rnd.probe('pid', f'{att}/pid', out, timeout=BR.PROBE_TIMEOUT_S)     # patch 4 v2, NIT 2",
     "        _, pr = rnd.probe('pid', f'{att}/pid', out, timeout=600)",
     'kr', ['TestReader.test_a_read'], 'NIT 2: the judge view\'s pid probe waits 600 s'),
    ('f27', B, "        self._need_session('resume')                     # patch 4 v2, review NIT 3: as rent()", "        pass",
     'br', ['TestPatch4V2.test_resume_runs_only_inside_the_session'], 'NIT 3: resume runs outside a session'),
    ('f28', N, "    except BaseException as e:                          # noqa: BLE001 - patch 4 v2, NIT 6: always 11, never a traceback",
     "    except NetLockError as e:",
     'br', ['TestNetLockJob.test_the_wrapper_refuses_on_any_install_failure'],
     'NIT 6: an interrupt in install() ends the wrapper with a traceback, not exit 11'),
    ('f29', N, "    for nr in DENIED.values():", "    for nr in ():",
     'br', ['TestNetLockPure.test_the_filter_refuses_every_socket_domain_but_af_unix',
            'TestNetLockJob.test_a_locked_job_tree_makes_no_socket_but_af_unix'],
     'NIT 8: ptrace, process_vm_writev and pidfd_getfd are allowed'),
    ('f30', N, "    for k in DENIED:\n        r = child.get(k)", "    for k in ():\n        r = child.get(k)",
     'br', ['TestNetLockPure.test_problems_of_a_self_test_report'],
     'NIT 8: the self-test does not check that ptrace and the like are refused'),
    ('f31', N, "           'outside_sockets': outside_sockets()}", "           }",
     'br', ['TestPatch4V2.test_a_netlock_error_after_the_entry_started_writes_the_stop_record'],
     'NIT 8: netlock.json does not record docker.sock, nscd or resolved'),
    ('f32', 'scene_server/bundle_guard.py', "    rows += [f\"  {w} ({n} file{'' if n == 1 else 's'})\" for w, n in sorted(only.items())]",
     "    pass",
     'm1', ['Allowlist.test_a_long_refusal_keeps_its_summary_and_goes_only_to_lines'],
     'a refusal of over 40 rows loses its \'goes only to\' line (2 m1 failures on main)'),
    # ---------------------------------------------------------------- patch 6: patch 4 v2's final-check NITs
    ('w01', B, "        if state in ('done', 'planned', 'crash') or hb:", "        if state in ('done', 'planned', 'crash'):",
     'br', ['TestPatch4V2.test_a_running_job_with_a_heartbeat_and_no_started_json_makes_the_poll_raise'],
     'NIT 1: a running job with a heartbeat but no started.json is not judged'),
    ('w02', B, "    ran = bool(hb) or state in ('done', 'planned')", "    ran = state in ('done', 'planned')",
     'br', ['TestPatch4V2.test_a_running_unix_job_with_a_heartbeat_and_no_lock_record_makes_the_poll_raise'],
     'NIT 1: a running unix job with a heartbeat needs no netlock.json with ok true'),
    ('w03', B, "            raise BoxFault(f'job {job}: the network lock could not be installed on this host",
     "            raise BoxError(f'job {job}: the network lock could not be installed on this host",
     'br', ['TestPatch4V2.test_a_lock_refused_at_a_job_start_is_the_host_s_fault_without_a_stop_record'],
     'NIT 2: a lock refused at a job start is a plain BoxError, not the host\'s fault'),
    ('w04', R, "            except (BR.BoxFault, ReaderError) as e:", "            except BR.BoxFault as e:",
     'kr', ['TestReader.test_an_ssh_failure_raises_in_poll_and_counts_alive'],
     'NIT 2: the reader retries a BoxFault only; a view\'s ReaderError ends the poll at once'),
    ('w05', B, "        if name == TOOLS_BUNDLE:", "        if name == TOOLS_BUNDLE and self.role == 'server':",
     'br', ['TestPatch4V2.test_a_stale_tools_bundle_is_refused_on_a_server_box'],
     'NIT 3: the tools HEAD check runs on server boxes only'),
    ('w06', B, "        return 'unix', bool(NET_OPEN_ALLOW.get(entry, False))  # patch 6 (NIT 5)",
     "        return 'unix', False  # patch 6 (NIT 5)",
     'br', ['TestPatch4V2.test_net_open_is_only_for_the_allowlist_in_every_role'],
     'NIT 5: a locked direct run of the HDRI fetch loses --status-return'),
    # ---------------------------------------------------------------- patch 6: patch 5 v2's review (00:46)
    ('y01', B, "            if type(e) is not BoxError:                  # patch 6 (review SHOULD 1)",
     "            if False:                  # patch 6 (review SHOULD 1)",
     'br', ['TestConverterRound.test_a_converter_wait_with_no_answer_is_the_host_s_fault'],
     'SHOULD 1: install_converter wraps a BoxFault into a plain BoxError (host not excluded)'),
    ('y02', B, "    if plan.get('stage_m1') and any(x.get('entry') not in NET_OPEN_ALLOW for x in runs) and len(fetches) != 1:",
     "    if False:",
     'br', ['TestConverterRound.test_a_plan_with_stage_m1_needs_exactly_one_hdri_fetch'],
     'SHOULD 2: a plan with stage_m1 and no HDRI fetch is rented'),
    ('y03', B, "    if os.path.islink(target) or not real or os.path.realpath(target) != target:",
     "    if os.path.islink(target) or not real:",
     'br', ['TestConverterRound.test_the_env_link_refuses'],
     'SHOULD 4 (r12): a target behind a linked W/data is taken'),
    ('y04', B, "rec.get('ok') is not True or got != [w[:2] for w in want]:", "rec.get('ok') is not True:",
     'br', ['TestConverterRound.test_link_env_checks_the_box_s_answer'],
     'NIT r01: link_env takes an ok answer with other links'),
    ('y05', B, "            or not link.startswith(mnt.rstrip('/') + '/'):", "            :",
     'br', ['TestConverterRound.test_the_env_link_script_refuses_a_link_outside_the_mount_root'],
     'NIT r02: ENV_LINK_SRC makes a link outside the mount root'),
    ('y06', S, "        if not isinstance(rec, dict) or rec.get('zip_sha256') != zsha or not _regular(toml):",
     "        if not isinstance(rec, dict) or rec.get('zip_sha256') != zsha:",
     'cv', ['TestConverter.test_an_existing_profile_without_the_extension_manifest_is_refused'],
     'NIT r07: an existing profile without the extension manifest is taken'),
    ('y07', B, "        if name == M1_BUNDLE:                            # patch 6: only stage_m1 stages the m1 stage",
     "        if False:                            # patch 6: only stage_m1 stages the m1 stage",
     'br', ['TestConverterRound.test_stage_refuses_a_bundle_named_m1_box_v2'],
     'NIT: stage() takes a descriptor named m1_box_v2'),
    ('y08', B, "    for root in (MNT_D, f'{M1_W}/{M1_ENV_REL}'):", "    for root in ():",
     'br', ['TestConverterRound.test_an_hdri_fetch_out_is_not_under_mnt_d_or_the_env_part'],
     'NIT: an HDRI fetch may write under /data or into the env part'),
    # ---------------------------------------------------------------- the reviewer's K1-K8 (review NIT 7)
    ('k1', B, "        except BoxFault as e:                            # no answer: unknown, as a failed status read is",
     "        except BoxError as e:                            # no answer: unknown, as a failed status read is",
     'br', ['TestPatch4V2.test_a_dead_watchdog_in_a_poll_raises_at_once'],
     'K1: poll counts any BoxError (WatchdogDead too) as unknown'),
    ('k2', R, "            except (BR.BoxFault, ReaderError) as e:", "            except Exception as e:",
     'kr', ['TestReader.test_a_dead_watchdog_in_a_view_raises_at_once'],
     'K2: the judge view retry swallows every exception'),
    ('k5', B, "            return 'open', bool(NET_OPEN_ALLOW.get(entry, False))", "            return 'open', False",
     'br', ['TestPatch4V2.test_the_hdri_fetch_reads_its_exit_status_on_an_eval_box'],
     'K5: the HDRI fetch loses --status-return on open roles'),
    ('k7', B, "        return self._sessions > 0", "        return _SESSIONS['n'] > 0",
     'br', ['TestPatch4V2.test_the_session_guard_is_per_round'], 'K7: the session guard accepts any round\'s session'),
    ('k8', B, "        raise BoxFault(f'job {job}: {UNKNOWN_LIMIT} polls in a row had no answer from the box",
     "        raise BoxError(f'job {job}: {UNKNOWN_LIMIT} polls in a row had no answer from the box",
     'br', ['TestPatch4Review.test_five_poll_blips_in_a_row_tear_the_session_down'],
     'K8: BoxError instead of BoxFault after 5 unknowns'),
    ('k8r', R, "                    raise BR.BoxFault(f'{spec[\"read_id\"]}: {BR.UNKNOWN_LIMIT} polls in a row",
     "                    raise BR.BoxError(f'{spec[\"read_id\"]}: {BR.UNKNOWN_LIMIT} polls in a row",
     'kr', ['TestReader.test_an_ssh_failure_raises_in_poll_and_counts_alive',
            'TestReader.test_five_view_blips_in_a_row_end_the_judge_session'],
     'K8 in the reader: BoxError instead of BoxFault after 5 unknown views'),
    # ---------------------------------------------------------------- patch 5: the converter and template step
    ('v01', S, "    if sums.get(CONVERTER_ZIP) != zsha or sums.get(CONVERTER_MANIFEST) != msha:", "    if False:",
     'cv', [CF], 'a converter zip or manifest that is not its SHA256SUMS row is installed'),
    ('v02', S, "    if zsha != want:", "    if False:", 'cv', [CF], "a zip that is not the manifest's is installed"),
    ('v03', S, "        if not isinstance(rec, dict) or rec.get('zip_sha256') != zsha or not _regular(toml):",
     "        if False:", 'cv', [CF], "a profile that is not this step's install is taken as installed"),
    ('v04', S, "        if os.path.islink(d) or (os.path.lexists(d) and not os.path.isdir(d)):", "        if False:",
     'cv', [CF], 'a linked profile or home is used'),
    ('v05', S, "        rc, out = _blender(bl, ['-t', t, '--offline-mode', '--command',",
     "        rc, out = _blender(bl, ['-t', t, '--command',", 'cv', [CC], 'the install runs without --offline-mode'),
    ('v06', S, "        if not _regular(toml):\n            raise ConverterRefused('the install left no",
     "        if False:\n            raise ConverterRefused('the install left no", 'cv', [CF],
     'an install that left no blender_manifest.toml passes'),
    ('v07', S, "    if not binds:", "    if False:", 'cv', [CF], 'an install without its py313 bindings passes'),
    ('v08', S, "    if rc != 0 or '@@CONVERTER_ENABLED@@' not in out:", "    if False:", 'cv', [CF],
     'a failed ph_addon.enable() passes'),
    ('v09', S, "    if rc != 0 or '@@TEMPLATE_OK@@' not in out:", "    if False:", 'cv', [CF],
     'a failed template load passes (a fallback)'),
    ('v10', S, "    env = {k: base[k] for k in BLENDER_ENV if k in base}", "    env = dict(base)", 'cv',
     ['TestSecrets.test_blender_gets_only_the_allowlisted_environment',
      'TestSecrets.test_no_secret_is_read_and_nothing_reaches_the_network'],
     "every variable (a token's too) reaches Blender"),
    ('v11', S, "    env.update(HOME=os.path.join(w, HOME_REL), BLENDER_USER_RESOURCES=os.path.join(w, PROFILE_REL))",
     "    env.update(BLENDER_USER_RESOURCES=os.path.join(w, PROFILE_REL))", 'cv',
     [CC, 'TestSecrets.test_no_secret_is_read_and_nothing_reaches_the_network'], "Blender keeps the caller's HOME"),
    ('v12', S, "        os.mkdir(prof, 0o700)", "        os.mkdir(prof, 0o755)", 'cv', [CC],
     'the profile is readable by every user'),
    ('v13', S, "    phase = 'check'", "    phase = 'run'", 'cv', [CF, 'TestConverter.test_converter_job_takes_w_and_the_blender'],
     "a refusal is not phase 'check'"),
    ('v14', S, "    if not _regular(os.path.join(char, 'manifest.json')):", "    if False:", 'cv', [CF],
     'a box without the template goes on to load it'),
    ('v15', S, "    base = ['-b', '--factory-startup', '--offline-mode', '-t', t,",
     "    base = ['-b', '--factory-startup', '-t', t,", 'cv', [CC], 'the probes run Blender without --offline-mode'),
    ('v16', S, "    if not os.path.exists(rec_p):                   # the install is this step's only once it is complete",
     "    if True:", 'cv', ['TestConverter.test_a_second_run_checks_again_without_installing', CC],
     'the install record is written again on every run (installed_utc moves)'),
    ('v20', M, "PROFILES = {'r3a': ('authority', 'lib_core', 'skins', 'redness', 'env', 'vendor', 'template', 'eyes',",
     "PROFILES = {'r3a': ('authority', 'lib_core', 'skins', 'redness', 'env', 'vendor', 'eyes',", 'cv',
     ['TestTemplatePart.test_r3a_and_full_ship_the_converter_and_the_template'], 'r3a ships no template'),
    ('v21', M, "                     src_roots=(TEMPLATE_SRC,)))", "                     src_roots=(BG.MH_LOCAL_ROOTS[0],)))",
     'cv', ['TestTemplatePart.test_the_template_rule',
            'TestTemplatePart.test_the_guard_takes_template_files_only_from_the_mh01_folder_to_server_and_render'],
     'the template rule takes any D: folder'),
    ('v22', M, "        if part == 'template' and not BG.under_roots(src, (TEMPLATE_SRC,)):",
     "        if False:", 'cv', ['TestTemplatePart.test_make_pinset_takes_regular_files_of_the_mh01_folder_only'],
     'make_pinset takes a template source outside mh01'),
    ('v23', M, "        if part == 'template' and not BG.under_roots(out[box][0], (TEMPLATE_SRC,)):",
     "        if False:", 'cv', ['TestTemplatePart.test_read_pinset_refuses_a_hand_made_row_outside_the_mh01_folder'],
     'read_pinset takes a hand-made template row outside mh01'),
    ('v30', B, "        if self.m1_gated() and not conv and entry not in NET_OPEN_ALLOW and \\",
     "        if False and \\", 'br', [CR + 'test_the_converter_runs_first_under_the_lock_and_then_every_job_gets_its_profile',
                                       CR + 'test_a_refusal_is_phase_check_and_keeps_the_gate_shut'],
     'a job starts on a Blender box before the converter step'),
    ('v31', B, "                     net='unix')", "                     net=None)", 'br',
     [CR + 'test_the_converter_runs_first_under_the_lock_and_then_every_job_gets_its_profile'],
     "the converter runs open on an eval box"),
    ('v32', B, "            self.run(CONVERTER_JOB, M1_BUNDLE, CONVERTER_ENTRY, [self.cfg.m1_w, bl], ruling, records_stop=False,",
     "            self.run(CONVERTER_JOB, M1_BUNDLE, CONVERTER_ENTRY, [self.cfg.m1_w, bl], ruling, records_stop=True,",
     'br', [CR + 'test_a_refusal_is_phase_check_and_keeps_the_gate_shut'],
     "a converter refusal writes the run's stop record"),
    ('v33', B, "('BLENDER_THREADS', BLENDER_THREADS)] + self.round_env() + sorted(",
     "('BLENDER_THREADS', BLENDER_THREADS)] + sorted(", 'br',
     [CR + 'test_the_converter_runs_first_under_the_lock_and_then_every_job_gets_its_profile'],
     'jobs get no BLENDER_USER_RESOURCES or CHARGEN_BOX_TEMPLATE'),
    ('v34', B, "        return self.cfg.m1_w if bundle == M1_BUNDLE else f'{self.cfg.box_w}/b/{bundle}'",
     "        return f'{self.cfg.box_w}/b/{bundle}'", 'br',
     [CR + 'test_the_m1_bundle_s_root_the_round_keys_and_the_blender_beside_its_python'],
     'the m1 bundle runs from <W>/b/m1_box_v2 (no such folder)'),
    ('v35', B, "        if rnd.m1_gated():                               # patch 5: before every other job",
     "        if False:", 'br', [CR + 'test_a_session_runs_the_converter_after_the_open_job_and_before_the_locked_ones'],
     'the session never runs the converter step'),
    ('v36', B, "        elif k in ROUND_KEYS:", "        elif False:", 'br',
     [CR + 'test_the_m1_bundle_s_root_the_round_keys_and_the_blender_beside_its_python'],
     'run(env) may set BLENDER_USER_RESOURCES or CHARGEN_BOX_TEMPLATE'),
    ('v37', B, "        if (job == CONVERTER_JOB or entry == CONVERTER_ENTRY) and not conv:", "        if False:", 'br',
     [CR + 'test_the_converter_runs_first_under_the_lock_and_then_every_job_gets_its_profile'],
     "another job takes the converter's name or entry"),
    ('v38', B, "                    return '/'.join(parts[:-4] + ['blender'])", "                    return '/'.join(parts[:-3] + ['blender'])",
     'br', [CR + 'test_the_m1_bundle_s_root_the_round_keys_and_the_blender_beside_its_python'],
     'the Blender binary is looked for in the wrong folder'),
    ('v39', B, "    if cv and not plan.get('stage_m1'):", "    if False:", 'br',
     [CR + 'test_the_m1_bundle_s_root_the_round_keys_and_the_blender_beside_its_python'],
     'a plan names the converter without the m1 stage'),
    ('v40', B, "        if not self.has('staged', name=M1_BUNDLE):\n            raise BoxError('stage the m1 bundle first",
     "        if False:\n            raise BoxError('stage the m1 bundle first", 'br',
     [CR + 'test_a_box_without_the_m1_stage_has_no_gate_and_no_round_keys'],
     'the converter step runs on a box without the m1 stage'),
    ('v41', 'mh_hair/mh_groom.py', "dl = _LazyDL()\nimport coilgen as cg  # noqa: E402",
     "import difflocks_import as dl  # noqa: E402\nimport coilgen as cg  # noqa: E402", 'cv',
     [LZ + 'test_mh_groom_imports_without_it_and_a_difflocks_call_fails_closed',
      LZ + 'test_no_module_level_import_or_use_of_it_in_the_four_files'],
     'R1: mh_groom imports difflocks_import at import time again'),
    ('v42', 'h1/groom.py', "N_OUTER = 11248                # = difflocks_import.ICT_OUTER_VERTS",
     "N_OUTER = dl.ICT_OUTER_VERTS                # = difflocks_import.ICT_OUTER_VERTS", 'cv',
     [LZ + 'test_no_module_level_import_or_use_of_it_in_the_four_files'],
     'R1: groom.py reads dl.<x> at import time (the template load would import difflocks_import)'),
    ('v47', 'h1/groom.py', "N_OUTER = 11248                # = difflocks_import.ICT_OUTER_VERTS",
     "N_OUTER = 11247                # = difflocks_import.ICT_OUTER_VERTS", 'cv',
     [LZ + 'test_groom_n_outer_equals_the_importers_ict_outer_verts'],
     'R1: the N_OUTER literal drifts from difflocks_import.ICT_OUTER_VERTS'),
    ('v43', 'mh_hair2/mh_run.py', "dl = _LazyDL()\nimport coilgen as cg  # noqa: E402",
     "import difflocks_import as dl  # noqa: E402\nimport coilgen as cg  # noqa: E402", 'cv',
     [LZ + 'test_no_module_level_import_or_use_of_it_in_the_four_files'],
     'R1: mh_run imports difflocks_import at import time again'),
    ('v44', 'mh_hair/mh_groom.py', "        try:\n            import difflocks_import\n        except",
     "        return lambda *a, **kw: None\n        try:\n            import difflocks_import\n        except", 'cv',
     [LZ + 'test_mh_groom_imports_without_it_and_a_difflocks_call_fails_closed',
      LZ + 'test_module_dl_resolves_when_it_is_present'],
     'R1: a DiffLocks call without difflocks_import passes silently (not fail-closed)'),
    ('v45', M, "                 'mh_hair2/mh_run.py', 'mh_hair2/mh_store.py')",
     "                 'mh_hair2/mh_store.py')", 'cv',
     [TC + 'test_the_template_load_s_code_ships_and_the_difflocks_importer_does_not',
      TC + 'test_the_real_collection_holds_the_template_code'], 'R2: mh_run.py does not ship'),
    ('v46', M, "    out += [R(f'template_code_{i}', 'code', f'code/{p}', 'git', SERVER_RENDER) for i, p in enumerate(TEMPLATE_CODE)]",
     "    out += [R(f'template_code_{i}', 'code', f'code/{p}', 'git', C) for i, p in enumerate(TEMPLATE_CODE)]", 'cv',
     [TC + 'test_a_judge_box_gets_none_of_the_template_code',
      TC + 'test_the_template_load_s_code_ships_and_the_difflocks_importer_does_not'],
     'R2: the template code goes to judge boxes too'),
    # the coordinator, 17 Nov evening: MH_ENV_HDRI_DIRS on Blender boxes; the env link step (link_env)
    ('h01', B, "        return out + ([('MH_ENV_HDRI_DIRS', hd)] if hd else [])", "        return out", 'br',
     [CR + 'test_a_server_job_gets_the_hdri_folder_and_a_cpu_job_does_not'], 'a server job does not get the HDRI fetch\'s folder'),
    ('h02', B, "              'MH_ENV_HDRI_DIRS')", "              )", 'br', [CR + 'test_a_server_job_gets_the_hdri_folder_and_a_cpu_job_does_not'],
     'run(env) may set MH_ENV_HDRI_DIRS'),
    ('h03', B, "                    self.has('job_end', job=e.get('job'), state='done'):", "                    True:",
     'br', [CR + 'test_a_server_job_gets_the_hdri_folder_and_a_cpu_job_does_not'], 'MH_ENV_HDRI_DIRS names a fetch that has not ended done'),
    ('h04', B, "            if e.get('ev') == 'run' and e.get('entry') == HDRI_FETCH_ENTRY and \\",
     "            if e.get('ev') == 'run' and \\", 'br', [CR + 'test_a_server_job_gets_the_hdri_folder_and_a_cpu_job_does_not'], 'any job\'s run is taken for the HDRI fetch'),
    ('h05', B, "            return posixpath.normpath(args[i + 1])", "            return args[i + 1]",
     'br', [CR + 'test_a_server_job_gets_the_hdri_folder_and_a_cpu_job_does_not'], 'an unnormalised --out is taken'),
    ('h06', B, "        self.link_env(ruling)                            # the coordinator, 17 Nov evening: before the converter",
     "        pass", 'br', [CR + 'test_the_env_link_refuses'], 'the converter step runs without the env link'),
    ('h07', B, "if os.path.ismount(mnt):", "if False:", 'br', [CR + 'test_the_env_link_refuses'], 'the env link runs where /data is a mount point'),
    ('h08', B, "    if os.path.islink(target) or not real or os.path.realpath(target) != target:", "    if not real:", 'br',
     [CR + 'test_the_env_link_refuses'], 'the env link points at a link, not the staged folder or file'),
    ('h09', B, "    if keep and not (os.path.islink(link) and os.readlink(link) == target):", "    if False:", 'br', [CR + 'test_the_env_link_refuses'],
     'an existing link to another folder (or a folder) is kept'),
    ('h10', B, "        os.symlink(target, link)\n    links.append(",
     "        os.symlink(target, link)\n        os.makedirs(mnt + '/chargen_data/x', exist_ok=True)\n    links.append(",
     'br', [CR + 'test_the_env_link_on_a_fake_root'], 'the env link makes something else under /data'),
    ('h11', B, "        want = [(f'{mnt.rstrip(\"/\")}/{HDRI_LINK_REL}', f'{self.cfg.m1_w}/{M1_ENV_REL}', 'dir'),",
     "        want = [(f'{mnt.rstrip(\"/\")}/{HDRI_LINK_REL}', f'{self.cfg.m1_w}/data', 'dir'),", 'br', [CR + 'test_the_env_link_on_a_fake_root'],
     'the link target is not the env part exactly'),
    ('h12', B, "HDRI_LINK_REL = 'chargen_data/server_env/hdri_manifest_63f0221a'",
     "HDRI_LINK_REL = 'chargen_data/server_env/hdri_manifest'", 'br', [CR + 'test_the_env_link_on_a_fake_root'], 'the link is not PE.HDRI_MANIFEST_DIR'),
    ('h13', B, "        if self.has('env_linked'):\n", "        if False:\n", 'br', [CR + 'test_the_env_link_on_a_fake_root'], 'the env link runs twice'),
    ('h14', B, "    if os.path.realpath(p) != p or not os.path.isdir(p):", "    if not os.path.isdir(p):", 'br', [CR + 'test_the_env_link_refuses'],
     'the env link writes through a linked ancestor'),
    ('h15', B, "        self.env_mnt = env_mnt or MNT_D", "        self.env_mnt = env_mnt or '/mnt/e'", 'br', [CR + 'test_the_env_link_on_a_fake_root'],
     'the env link\'s default root is not /data'),
    ('h16', B, "            raise BoxError(f'the env link is for Blender boxes (server, eval), not {self.role}')",
     "            pass", 'br', [CR + 'test_the_env_link_refuses'], 'the env link runs on a box without Blender'),
    # the coordinator, 17 Nov evening (third message): one full --out in a planned fetch; no job before a done fetch
    ('h17', B, "    if len(hits) != 1:", "    if not hits:", 'br', [CR + 'test_a_planned_hdri_fetch_has_exactly_one_full_out'], 'a repeated --out is taken'),
    ('h18', B, "OUT_FORMS = ('--o', '--ou', '--out')", "OUT_FORMS = ('--out',)", 'br', [CR + 'test_a_planned_hdri_fetch_has_exactly_one_full_out'],
     'an abbreviated --out is not named as one'),
    ('h19', B, "    elif a.startswith('--out='):", "    elif '=' in a:", 'br', [CR + 'test_a_planned_hdri_fetch_has_exactly_one_full_out'], '--o=X is taken for --out=X'),
    ('h20', B, "    if not posixpath.isabs(v):", "    if not v:", 'br', [CR + 'test_a_planned_hdri_fetch_has_exactly_one_full_out'], 'a relative --out is taken'),
    ('h21', B, "        if x.get('entry') == HDRI_FETCH_ENTRY:          # the coordinator, 17 Nov evening: one full --out",
     "        if False:", 'br', [CR + 'test_a_planned_hdri_fetch_has_exactly_one_full_out'], 'plan_problems takes an HDRI fetch without one full --out'),
    ('h22', B, "        if self.m1_gated() and not conv and entry not in NET_OPEN_ALLOW and not self.hdri_out():", "        if False:", 'br', [CR + 'test_a_server_job_gets_the_hdri_folder_and_a_cpu_job_does_not', CR + 'test_the_converter_runs_first_under_the_lock_and_then_every_job_gets_its_profile'],
     'a job starts on an m1 box before any HDRI fetch has ended done'),
    ('h23', B, "    if out_problem(args):\n        return None\n", "", 'br', [CR + 'test_a_server_job_gets_the_hdri_folder_and_a_cpu_job_does_not'],
     'a done fetch with a repeated --out still names a folder'),
    ('h24', B, "        if self.m1_gated() and not conv and entry not in NET_OPEN_ALLOW and not self.hdri_out():", "        if self.m1_gated() and entry not in NET_OPEN_ALLOW and not self.hdri_out():", 'br', [CR + 'test_a_server_job_gets_the_hdri_folder_and_a_cpu_job_does_not'],
     'the converter step waits for an HDRI fetch too'),
    ('h25', B, "        if self.m1_gated() and not conv and entry not in NET_OPEN_ALLOW and not self.hdri_out():", "        if self.m1_gated() and not conv and not self.hdri_out():", 'br', [CR + 'test_a_server_job_gets_the_hdri_folder_and_a_cpu_job_does_not'],
     'the HDRI fetch itself waits for an HDRI fetch'),
    # the coordinator, 17 Nov evening (main 3ce036e): PS1's part folders for server and render jobs
    ('h26', B, "        out += [(k, f'{self.cfg.m1_w}/{rel}') for k, rel in M1_PART_ENV]   # PS1's part folders (17 Nov evening)",
     "        pass", 'br', [CR + 'test_server_and_render_jobs_get_ps1_s_part_folders_and_a_cpu_job_none'], 'server and render jobs do not get PS1\'s part folders'),
    ('h27', B, "              'MH_ENV_HDRI_DIRS') + tuple(k for k, _ in M1_PART_ENV)", "              'MH_ENV_HDRI_DIRS')",
     'br', [CR + 'test_server_and_render_jobs_get_ps1_s_part_folders_and_a_cpu_job_none'], 'run(env) may set a part folder key'),
    ('h28', B, "               ('CHARGEN_MH_LIB_V21', 'mh/authority/lib_2026-11-12_v21/s075'),",
     "               ('CHARGEN_MH_LIB_V21', 'mh/authority/lib_2026-11-12_v21'),", 'br', [CR + 'test_server_and_render_jobs_get_ps1_s_part_folders_and_a_cpu_job_none'],
     'CHARGEN_MH_LIB_V21 is the v21 root, not its s075 folder'),
    ('h29', B, "REDNESS_REL = 'mh/redness/redness_regions_v1.json'",
     "REDNESS_REL = 'mh/redness'", 'br', [CR + 'test_server_and_render_jobs_get_ps1_s_part_folders_and_a_cpu_job_none'],
     'CHARGEN_REDNESS_TABLE names the folder, not the table file'),
    # the coordinator's ruling (17 Nov evening): link_env links skinlib's default side table path too
    ('h30', B, "REDNESS_LINK_REL = 'chargen_data/metahuman/p6_regions/redness_regions_v1.json'",
     "REDNESS_LINK_REL = 'chargen_data/metahuman/p6_regions/redness.json'", 'br', [CR + 'test_the_env_link_on_a_fake_root'],
     'the redness link is not skinlib.SIDE_TABLE\'s default'),
    ('h31', B, "'dir'),\n                (f'{mnt.rstrip(\"/\")}/{REDNESS_LINK_REL}', f'{self.cfg.m1_w}/{REDNESS_REL}', 'file')]",
     "'dir')]", 'br', [CR + 'test_the_env_link_on_a_fake_root'], 'link_env makes no redness link'),
    ('h32', B, "    real = os.path.isdir(target) if kind == 'dir' else os.path.isfile(target)",
     "    real = os.path.exists(target)", 'br', [CR + 'test_the_env_link_refuses'], 'a folder is taken for the redness file'),
    ('h33', B, "    plan.append((link, target, missing, keep))",
     "    plan.append((link, target, missing, keep))\n    keep or os.path.lexists(os.path.dirname(link)) and os.symlink(target, link)",
     'br', [CR + 'test_the_env_link_refuses'], 'a link is made before every pair has been checked'),
    ('v48', B, "    if net == 'unix' and entry != CONVERTER_ENTRY:", "    if False:",
     'br', ['TestNetLockRound.test_net_open_is_only_for_the_hdri_fetch_and_only_first'],
     "patch 5 on v2: net='unix' is taken for any entry, not only the converter step"),
]


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def snapshot(root):
    out = {}
    for w in WATCH:
        for dp, dns, fns in os.walk(os.path.join(root, w)):
            dns[:] = [d for d in dns if d != '__pycache__']
            for fn in fns:
                p = os.path.join(dp, fn)
                out[os.path.relpath(p, root)] = sha(p)
    return out


HEAD = re.compile(r'^(FAIL|ERROR): (\w+) \((?:[\w.]+\.)?(\w+)\.\2\)', re.M)


def procs_under(path):
    out = []
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            with open(f'/proc/{d}/cmdline', 'rb') as f:
                cmd = f.read().replace(b'\0', b' ').decode('utf-8', 'replace')
        except OSError:
            continue
        if path in cmd:
            out.append(int(d))
    return out


def wait_procs(path, limit=90.0):
    t_end = time.time() + limit
    while time.time() < t_end:
        if not procs_under(path):
            return []
        time.sleep(1.0)
    return procs_under(path)


def pairs(old, new):
    return list(zip(old, new)) if isinstance(old, tuple) else [(old, new)]


def run_tests(tree, suite, tests, tmp, timeout):
    rel, _how = SUITES[suite]
    env = {k: v for k, v in os.environ.items() if not k.startswith(('R1C_', 'RUNNER_', 'P8_', 'CHARGEN_SESSION'))}
    env.update(TMPDIR=tmp, PYTHONDONTWRITEBYTECODE='1', P8_TEST_TMP=tmp, R1C_TEST_TMP=tmp, CHARGEN_LAPTOP='1',
               HF_HUB_OFFLINE='1')
    env.pop('PYTHONPATH', None)
    cmd, cwd = [sys.executable, '-I', '-B', os.path.join(tree, rel)] + list(tests), tree    # every suite runs as a script
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        raw = e.stdout or ''
        out = (raw if isinstance(raw, str) else raw.decode('utf-8', 'replace')) + '\nTIMEOUT'
    res = {}
    for m in HEAD.finditer(out):
        res.setdefault(f'{m.group(3)}.{m.group(2)}', set()).add(m.group(1))
    ran = re.search(r'^Ran (\d+) tests? in ', out, re.M)
    complete = ran is not None and int(ran.group(1)) == len(tests)
    for t in tests:
        if t not in res:
            res[t] = {'ok'} if complete else {'missing'}
    return res, out, round(time.time() - t0, 1)


def verdict(res, tests):
    st = set().union(*(res.get(t, {'missing'}) for t in tests))
    if 'FAIL' in st:
        return 'killed (assertion)'
    if 'ERROR' in st:
        return 'killed (error only)'
    if st == {'ok'}:
        return 'SURVIVED'
    return 'unclear: ' + ','.join(sorted(st))


def copy_tree(src, dst):
    """The worktree without .git, __pycache__ and the harness's own work folder, into dst (made fresh)."""
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)

    def keep(ti):
        parts = ti.name.split('/')
        return None if '.git' in parts or '__pycache__' in parts else ti
    tmp_tar = dst + '.tar'
    with tarfile.open(tmp_tar, 'w') as tf:
        tf.add(src, arcname='.', filter=keep)
    with tarfile.open(tmp_tar) as tf:
        tf.extractall(dst, filter='tar')
    os.unlink(tmp_tar)
    # m1_box_v2 stages from git HEAD: the copy gets its own .git, detached at the worktree's HEAD, whose objects are
    # read through an alternates line (nothing is written to the source repository)
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')

    def git(*args, cwd=src):
        return subprocess.run(['git', '-C', cwd, *args], capture_output=True, text=True, check=True,
                              env=env).stdout.strip()
    common = os.path.realpath(os.path.join(src, git('rev-parse', '--git-common-dir')))
    head = git('rev-parse', 'HEAD')
    git('init', '-q', cwd=dst)
    with open(os.path.join(dst, '.git', 'objects', 'info', 'alternates'), 'w') as f:
        f.write(os.path.join(common, 'objects') + '\n')
    with open(os.path.join(dst, '.git', 'HEAD'), 'w') as f:
        f.write(head + '\n')
    git('read-tree', 'HEAD', cwd=dst)
    if git('rev-parse', 'HEAD', cwd=dst) != head:
        raise SystemExit('the copy is not at the worktree\'s HEAD')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True, help='a scratch folder outside the worktree (the tree copy, temp, logs)')
    ap.add_argument('--only', default='')
    ap.add_argument('--json', default=None)
    ap.add_argument('--timeout', type=float, default=900.0)
    ap.add_argument('--budget', type=float, default=None, help='seconds: stop at a mutant boundary before this')
    a = ap.parse_args(argv)
    t_start = time.time()
    work = os.path.realpath(a.work)
    if work == os.path.realpath(SRC_ROOT) or work.startswith(os.path.realpath(SRC_ROOT) + os.sep):
        raise SystemExit('--work must be outside the worktree')
    os.makedirs(work, exist_ok=True)
    tree = os.path.join(work, 'tree')
    copy_tree(SRC_ROOT, tree)
    only = {x for x in a.only.split(',') if x}
    muts = [m for m in MUTANTS if not only or m[0] in only]
    if len({m[0] for m in MUTANTS}) != len(MUTANTS):
        raise SystemExit('two mutants share an id')
    for m in muts:
        mid, f, old, new, suite = m[:5]
        if suite not in SUITES:
            raise SystemExit(f'{mid}: no suite {suite!r}')
        with open(os.path.join(tree, f), encoding='utf-8') as fh:
            text = fh.read()
        for o, nw in pairs(old, new):
            n = text.count(o)
            if n != 1:
                raise SystemExit(f'{mid}: the text to mutate occurs {n} times in {f}')
            text = text.replace(o, nw, 1)
    before = snapshot(tree)
    per_test, longest, not_run = {}, {}, []
    for suite in sorted({m[4] for m in muts}):
        tests_all = sorted({t for m in muts if m[4] == suite for t in m[5]})
        tmp = tempfile.mkdtemp(prefix=f'base_{suite}_', dir=work)
        res, out, dt = run_tests(tree, suite, tests_all, tmp, a.timeout * 3)
        stray = wait_procs(tmp)
        if stray:
            raise SystemExit(f'baseline {suite}: processes {stray} still run from {tmp}')
        shutil.rmtree(tmp, ignore_errors=True)
        with open(os.path.join(work, f'baseline_{suite}.log'), 'w') as fh:
            fh.write(out)
        bad = {t: sorted(s) for t, s in res.items() if s != {'ok'}}
        if bad:
            raise SystemExit(f'the unmutated killing tests of {suite} do not all pass: {bad}')
        print(f'baseline {suite}: {len(tests_all)} killing tests pass ({dt} s)', flush=True)
        per_test[suite] = dt / max(1, len(tests_all))
    rows = []
    for i, m in enumerate(muts):
        mid, f, old, new, suite, tests, what = m
        if a.budget is not None:
            est = max(longest.get(suite, 0.0), per_test.get(suite, 0.0) * len(tests)) * 1.5 + 30
            if time.time() - t_start + est > a.budget:
                not_run = [x[0] for x in muts[i:]]
                print(f'@@BUDGET {a.budget:.0f} s: stopped at a mutant boundary after {time.time() - t_start:.0f} s; '
                      f'not run: {",".join(not_run)}', flush=True)
                break
        path = os.path.join(tree, f)
        orig_sha = sha(path)
        with open(path, 'rb') as fh:
            orig = fh.read()
        tmp = tempfile.mkdtemp(prefix=mid + '_', dir=work)
        try:
            mutated = orig
            for o, nw in pairs(old, new):
                mutated = mutated.replace(o.encode('utf-8'), nw.encode('utf-8'), 1)
            with open(path, 'wb') as fh:
                fh.write(mutated)
            res, out, dt = run_tests(tree, suite, tests, tmp, a.timeout)
        finally:
            with open(path, 'wb') as fh:
                fh.write(orig)
            if sha(path) != orig_sha:
                raise SystemExit(f'{mid}: {f} was not restored byte-exact in the copy')
            stray = wait_procs(tmp)
            if stray:
                raise SystemExit(f'{mid}: processes {stray} still run from {tmp} after 90 s: stop them by pid')
            shutil.rmtree(tmp, ignore_errors=True)
        now = snapshot(tree)
        if now != before:
            raise SystemExit(f'{mid}: the copy changed after the mutant: '
                             f'{sorted(set(now) ^ set(before)) or [k for k in now if now[k] != before.get(k)]}')
        v = verdict(res, tests)
        with open(os.path.join(work, f'{mid}.log'), 'w') as fh:
            fh.write(out)
        rows.append({'id': mid, 'file': f, 'what': what, 'suite': suite, 'tests': tests, 'verdict': v,
                     'statuses': {t: sorted(s) for t, s in res.items()}, 'seconds': dt})
        print(f'{mid} {v:22s} {dt:7.1f}s  {f}: {what}', flush=True)
        longest[suite] = max(longest.get(suite, 0.0), dt)
    n_ass = sum(r['verdict'] == 'killed (assertion)' for r in rows)
    summary = {'mutants': len(rows), 'killed_by_assertion': n_ass,
               'killed_by_error_only': [r['id'] for r in rows if r['verdict'] == 'killed (error only)'],
               'survived': [r['id'] for r in rows if r['verdict'] == 'SURVIVED'],
               'unclear': [r['id'] for r in rows if r['verdict'].startswith('unclear')], 'not_run': not_run,
               'source_sha256': {f: sha(os.path.join(SRC_ROOT, f)) for f in sorted({m[1] for m in MUTANTS})},
               'rows': rows}
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(summary, fh, indent=1)
    print(f'{n_ass}/{len(rows)} killed by assertion' + (f'; {len(not_run)} not run (budget)' if not_run else ''))
    shutil.rmtree(tree, ignore_errors=True)
    return 3 if not_run else 0 if n_ass == len(rows) else 1


if __name__ == '__main__':
    sys.exit(main())
