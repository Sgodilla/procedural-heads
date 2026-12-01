"""L1c's mutant harness for runner/keep_time.py, P24a's pattern (runner/tests/m4_runner_mutate.py): each
mutant must be killed by an assertion of a test named for it.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B runner/tests/keep_time_mutate.py \
        --work <scratch folder outside the worktree> [--only ID,ID] [--json OUT]

Rules (the 15 Nov mutation-harness lesson): every mutant runs in a fresh process (keep_time_test.py, only its killing
tests, a fresh temp folder as TMPDIR); kills are counted by reason (FAIL = an assertion, ERROR = an exception, ok =
survived) and only an assertion kill counts; the mutated file is restored byte-exact after each mutant (sha256
checked); the runner/ folder must hold exactly the files it held before (no leftovers); no process started from a
mutant's temp folder may outlive it (the harness waits up to 90 s and never kills). A backup of the file sits in
--work while a mutant is applied; a harness that finds a backup left over refuses to start until it is restored.
Before any mutant, the unmutated killing tests must all pass.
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
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.dirname(HERE)
ROOT = os.path.dirname(RUNNER)
TEST = os.path.join(HERE, 'keep_time_test.py')
K = 'runner/keep_time.py'

# b2 (the keep review's mutant): the collect stamp t_c taken before the copy, not after it
B2_TC = "        t_c = self._now()                                   # must (d): after the copy, the write and the hash\n"
B2_OLD = ("        with open(path, 'rb') as f:\n            data = f.read()\n"
          "        if os.path.lexists(dest):                           # a crash after the copy, before the journal line\n"
          "            with open(dest, 'rb') as f:\n"
          "                if os.path.islink(dest) or f.read() != data:\n"
          "                    self._hold('output_conflict', f'{rd[\"out_name\"]} is in place with other bytes than the "
          "read\\'s '\n"
          "                                                  'output (never replaced, must 5 (c))')\n"
          "                    return 'held'\n"
          "        else:\n"
          "            os.makedirs(out_dir, exist_ok=True)\n"
          "            _write_once(dest, data)                          # must 5 (c): never over a file, read-only at "
          "creation\n"
          "        with open(dest, 'rb') as f:\n            data = f.read()\n"
          "        out_sha = sha256_bytes(data)\n"
          "        try:\n            J = json.loads(data)\n        except ValueError:\n            J = {}\n"
          "        J = J if isinstance(J, dict) else {}\n" + B2_TC)
B2_NEW = "        t_c = self._now()\n" + B2_OLD[:-len(B2_TC)]
PC = 'TestPassClosed.test_a_crash_at_each_point_ends_as_the_uncrashed_run'
JF = 'TestJournalFields'

# (id, file, old, new, killing tests, what the mutant breaks)
MUTANTS = [
    # must 5 (a): every output and every character so far
    ('k01', K, "            outs.append(p)", "            outs[:] = [p]",
     ['TestPassInputs.test_every_pass_gets_every_character_and_every_output'], '(a) the pass gets only the newest output'),
    ('k02', K, "'shots': [{'shot': 'front', 'image_sha256': self.chars[k]['image_sha256']}]} for k in range(n)]",
     "'shots': [{'shot': 'front', 'image_sha256': self.chars[k]['image_sha256']}]} for k in self.reads[-1]['chars']]",
     ['TestPassInputs.test_every_pass_gets_every_character_and_every_output'],
     "(a) the pass gets only the last read's characters"),
    ('k03', K, "            if sha256_bytes(data) != a['collect']['out_sha256']:", "            if False:",
     ['TestPassInputs.test_a_changed_output'], '(a) outputs are not re-hashed against the journal'),
    ('k04', K, "            return self._finish(op)\n        if self.status() != 'idle':",
     "            return self._finish(op)\n        if self.status() not in ('idle', 'pending'):",
     ['TestReads.test_one_read_at_a_time'], '(a) a pass runs while a read is pending'),
    ('k05', K, "        if extra:", "        if False:",
     ['TestPassInputs.test_an_output_the_journal_does_not_name'], '(a) an output the journal does not name is ignored'),
    ('k06', K, "            if images != want:", "            if False:",
     ['TestPassInputs.test_an_output_that_read_other_images'], "(a) an output's images are not checked against its stage"),
    # must 5 (b): one read at a time
    ('k07', K, "        self._usable('dispatch')\n        if self.status() != 'idle':",
     "        self._usable('dispatch')\n        if False:",
     ['TestReads.test_one_read_at_a_time'], '(b) dispatch does not check for a pending read first'),
    ('k08', K, "fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)", "fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)",
     ['TestOpen.test_one_process_per_run'], '(b) two processes keep one run'),
    ('k09', K,
     "        self._commit({'ev': 'dispatch', 'read_id': rid, 'attempt': 1, 'chars': chars, 'out_name': f'{rid}.json',\n"
     "                      'stage_sha256': sha256_bytes(manifest), 'offset_s': off, 'laptop_utc': _iso(t_d)})\n"
     "        self._launch(self.reads[-1], 1)",
     "        self.reader.launch({'run_id': self.run_id, 'read_id': rid, 'attempt': 1, 'stage_dir': stage,\n"
     "                            'images': images, 'out_name': f'{rid}.json'})\n"
     "        self._commit({'ev': 'dispatch', 'read_id': rid, 'attempt': 1, 'chars': chars, 'out_name': f'{rid}.json',\n"
     "                      'stage_sha256': sha256_bytes(manifest), 'offset_s': off, 'laptop_utc': _iso(t_d)})",
     ['TestReads.test_dispatch_gives_contiguous_n_in_offer_order_and_stages_exactly_their_renders'],
     '(b) the read is launched before its dispatch line is journalled'),
    ('k10', K, "        if order != collected:", "        if False:",
     ['FakeScreenCase.test_a_keep_order_other_than_the_collect_order_holds'],
     "(b) the screen's keep order is not cross-checked with the collect order"),
    ('k11', K, "        off = self._check_offset()\n        if self._unpassed():", "        off = self._check_offset()\n        if False:",
     ['TestReads.test_one_read_at_a_time'], '(b) a read is dispatched before the pass over the last one'),
    # must 5 (c): never re-run in place
    ('k12', K, "                if os.path.islink(dest) or f.read() != data:", "                if False:",
     ['TestReads.test_an_output_is_never_replaced'], '(c) an output already in place is taken as the read\'s'),
    ('k13', K, "        os.link(tmp, path)                                  # FileExistsError when path exists",
     "        os.replace(tmp, path)\n        os.link(path, tmp)",
     ['TestWriteOnce.test_write_once_never_replaces_and_leaves_no_temp_file'], '(c) a write-once file is replaced'),
    ('k14', K, "            del self.queue[:len(chars)]", "            pass",
     ['TestReads.test_a_dropped_example_is_never_read_again'], '(c) a dispatched example stays queued and is read again'),
    ('k15', K, "        self._check_stage(rd)\n", "",
     ['TestReads.test_relaunch_rules'], '(c) a re-launch reads other staged bytes'),
    ('k16', K, "        if self.reader.alive(spec):\n            raise KeepError(f'{rd[\"read_id\"]}: the lost attempt may still run",
     "        if False:\n            raise KeepError(f'{rd[\"read_id\"]}: the lost attempt may still run",
     ['TestReads.test_relaunch_rules'], '(c) a lost read is re-launched while its attempt may still run'),
    ('k17', K, "MAX_ATTEMPTS = 2  ", "MAX_ATTEMPTS = 3  ",
     ['TestReads.test_relaunch_rules'], '(c) a second loss does not hold the run'),
    # must 5 (d): the laptop window
    ('k18', K, "            if s is None or f_ is None or not in_window(t_d, t_c, s, f_):",
     "            if s is None or f_ is None:",
     ['TestWindow.test_a_start_one_second_early_is_held_and_stays_held'], '(d) no window check'),
    ('k19', K, "    return floor_s(t_d) <= started <= finished <= ceil_s(t_c)", "    return floor_s(t_d) <= started",
     ['TestWindow.test_a_finish_after_the_collect_second_is_held'], '(d) only started_utc is checked'),
    ('k20', K, "    return floor_s(t_d) <= started <= finished <= ceil_s(t_c)", "    return t_d <= started <= finished <= t_c",
     ['TestWindow.test_a_start_at_the_dispatch_second_is_inside', 'TestWindow.test_a_finish_in_the_collect_second_is_inside'],
     '(d) no whole-second rounding: good reads are refused'),
    ('k21', K, "        if not math.isfinite(off) or abs(off) > MAX_OFFSET_S:", "        if not math.isfinite(off):",
     ['TestReads.test_the_clock_offset'], '(d) a box clock more than 1 s off is accepted'),
    ('k22', K, "    return datetime.datetime.now(datetime.timezone.utc)",
     "    return datetime.datetime.fromtimestamp(__import__('time').monotonic(), datetime.timezone.utc)",
     ['TestOpen.test_the_default_clock_is_the_wall_clock'], '(d) the monotonic clock stamps the reads'),
    # R-2, run IDs
    ('k23', K, "        elif r3a_marks:", "        elif False:",
     ['TestOffer.test_r2_runs_refuse_every_r3a_marker'], 'R-2: an R2 run takes records with R3a markers'),
    ('k24', K, "            if meta.get('run') != R3A_RUN or meta.get('library') != self.library or rows[0].get('mode') != R3A_RUN:",
     "            if False:",
     ['TestR3aRun.test_r3a_records_and_markers'], 'R-2: an R3a run takes records without R3a markers'),
    ('k25', K, "        if mode != 'r3a' and run_id.lower().startswith('r3a'):", "        if False:",
     ['TestOpen.test_run_ids_modes_libraries_and_tags'], "an R2 run may take a run ID that starts 'r3a'"),
    ('k26', K, "        if mode == 'r3a' and not R3A_RUN_RE.fullmatch(run_id):", "        if False:",
     ['TestOpen.test_run_ids_modes_libraries_and_tags'], "an R3a run ID need not start 'r3a-'"),
    # C13 strata, duplicates
    ('k27', K, "        if not live:                                     # replay the C13 counter",
     "        if False:                                     # replay the C13 counter",
     ['TestOffer.test_c13_strata_refusals_and_the_latch'], 'the C13 latch is lost on a restart'),
    ('k28', K, "    return kind, family", "    return kind, 'all'",
     ['TestOffer.test_c13_strata_refusals_and_the_latch'], 'C13 strata are kinds only, not (kind, family)'),
    ('k29', K, "'duplicate_render' if isha in self.render_shas else 'queued'", "'queued'",
     ['TestOffer.test_a_duplicate_render_is_counted_and_never_read'], 'a duplicate render is not caught before its n'),
    ('k30', K, "        self._need_data_dir()\n        self._store_image(isha, img)",
     "        os.makedirs(self.data_dir, exist_ok=True)\n        self._store_image(isha, img)",
     ['TestOffer.test_data_root_down_changes_nothing'], 'an offer with D: down makes a data folder elsewhere'),
    # the screen's table, the gate, the stop
    ('k31', K, "        if printed != tsha:", "        if False:",
     ['FakeScreenCase.test_a_table_that_is_not_the_printed_one_holds'], 'the table is not the one the screen printed'),
    ('k32', K, "        if len(rows) != n or {r.get('person_id') for r in rows} != want:", "        if False:",
     ['FakeScreenCase.test_a_table_without_every_n_holds'], 'a table without every n is read'),
    ('k33', K, "            if act['outcome'] == 'kept' and r.get('verdict') != 'PASS':", "            if False:",
     ['FakeScreenCase.test_a_row_kept_without_a_pass_holds'], 'a row kept without a PASS is admitted'),
    ('k34', K, "            if o != 'kept':                                 # kept only in a pass that admits (_table_problem)\n"
               "                continue",
     "            if o not in ('kept', 'not_kept_run_stopped'):\n                continue",
     ['TestKeep.test_the_keep_window_stops_the_run_at_k_star'], 'examples at or after k* go to the gate'),
    ('k35', K, "                check(subject)", "                pass",
     ['TestKeep.test_a_gate_refusal_holds_and_admits_nothing_after_it',
      'TestKeep.test_a_fail_and_an_incomplete_read_are_dropped_the_rest_admitted'], 'examples are admitted without the gate'),
    ('k36', K, "                if o in ('dropped', 'not_kept_run_stopped'):", "                if False:",
     ['FakeScreenCase.test_an_admitted_example_that_a_later_table_drops_holds'],
     'an admitted example that a later table drops goes unnoticed'),
    ('k37', K, "            self.record_stop()\n        return dict(res", "            pass\n        return dict(res",
     ['TestKeep.test_the_keep_window_stops_the_run_at_k_star'], 'no stop record is written at k*'),
    ('k41', K, "        if kept and len(windows) != len(stops):", "        if False:",
     ['FakeScreenCase.test_a_row_kept_with_another_stop_holds'],
     "a row kept in a pass with a stop other than its run's keep-window stop is admitted"),
    ('k42', K, "        if not isinstance(rep, dict) or rep.get('go') is not (rc == 0) or rep.get('dry_run') is not False \\\n"
               "                or rep.get('table_sha256') != tsha:",
     "        if False:",
     ['FakeScreenCase.test_a_report_that_does_not_match_the_pass_holds'], "a report that does not match the pass is read"),
    ('k43', K, "                 'report_path': self.report_path(e['pass_id']), 'report_sha256': e['report_sha256']}",
     "                 'report_path': self.report_path(e['pass_id'])}",
     ['TestKeep.test_a_fail_and_an_incomplete_read_are_dropped_the_rest_admitted'],
     'the kept manifest lacks the report pin'),
    ('k44', K, "        if any(k >= x['k_star'] for x in windows for k in kept):", "        if False:",
     ['FakeScreenCase.test_a_row_kept_at_or_after_k_star_holds'], 'a row kept at or after k* is admitted'),
    ('k45', K, "                    check = self.gate(table, p['table_sha256'], report, p['report_sha256'])",
     "                    check = self.gate(table, p['table_sha256'], report, p['table_sha256'])",
     ['TestKeep.test_a_fail_and_an_incomplete_read_are_dropped_the_rest_admitted'], 'the gate gets the wrong report pin'),
    ('k46', K, "        if any(x.get('run') != self.run_id or type(x.get('k_star')) is not int or x['k_star'] < 0 for x in windows):",
     "        if False:",
     ['FakeScreenCase.test_another_runs_keep_window_stop_holds'], "another run's keep-window stop is taken"),
    ('k47', K, "                off = a['dispatch']['offset_s']", "                off = 0.0",
     ['TestWindow.test_a_window_hold_names_the_measured_clock_offset'],
     "a window hold does not name the journal's clock offset"),
    ('k48', K, "    return rc == 0 or (rc == 4 and isinstance(stops, list) and bool(stops) and all(k == 'keep_window' for k in stops))",
     "    return rc == 0",
     ['TestKeep.test_the_keep_window_stops_the_run_at_k_star'],
     'the pass that finds k* admits nothing (PREREG section 5)'),
    # v3 (the keep review's fix round): M1, S1, S3 (b1, b2, b3, b5), S4 and the NITs
    ('k50', K, "        self._commit({'ev': 'pass_closed', 'pass_id': pid, 'laptop_utc': _iso(self._now())})",
     "        pass", [PC, 'TestKeep.test_the_keep_window_stops_the_run_at_k_star'], 'M1: no pass_closed line'),
    ('k51', K, "        if self._open_pass() is not None:              # M1: until its pass_closed line, the pass is not done",
     "        if False:", ['TestPassClosed.test_no_dispatch_until_the_open_pass_is_finished'],
     'M1: _unpassed ignores an unclosed pass'),
    ('k52', K, "        last = next((p for p in reversed(self.passes) if p.get('rc') in (0, 4)), None)",
     "        last = next((p for p in reversed(self.passes) if p.get('rc') in (0, 4, 5)), None)",
     ['FakeScreenCase.test_no_dispatch_after_an_exit_5_pass'], 'b1: an exit-5 pass counts as the pass over the read'),
    ('k53', K, B2_OLD, B2_NEW, ['TestWindow.test_the_collect_stamp_is_taken_after_the_copy'],
     'b2: the collect stamp is taken before the copy'),
    ('k54', K, " or len(shots) != 1 \\\n                    or shots[0].get('image_sha256') != self.chars[k]['image_sha256']:",
     " or len(shots) != 1:", ['FakeScreenCase.test_a_row_with_another_render_holds'],
     "b3: a row's render is not checked against the n's"),
    ('k55', K, "            if i in self.render_shas:\n                raise KeepError('a queued offer whose render another",
     "            if False:\n                raise KeepError('a queued offer whose render another",
     ['TestOpen.test_a_replayed_queued_offer_of_a_held_render_is_refused'],
     'b5: a replayed queued offer of a held render is taken'),
    ('k56', K, "    if not real.startswith(top + '/'):", "    if False:",
     ['TestPlaces.test_the_data_root_is_a_folder_strictly_under_d_chargen_data_on_d'],
     'S1: a data root off /data/chargen_data/ is taken'),
    ('k57', K, "    if dev != os.stat(D_MOUNT).st_dev or dev == os.stat(LAPTOP_DISK).st_dev:", "    if False:",
     ['TestPlaces.test_the_data_root_is_a_folder_strictly_under_d_chargen_data_on_d'],
     "S1: a data root off D:'s device is taken"),
    ('k58', K, "        why = state_root_problem(state_root)", "        why = None",
     ['TestOpen.test_the_journal_only_on_the_place_the_state_check_takes'], 'S1: the state root is not checked'),
    ('k59', K, "    if fs != 'ext4':", "    if False:", ['TestPlaces.test_the_state_root_is_on_the_laptops_ext4_disk'],
     'S1: a journal on a RAM disk is taken'),
    ('k60', K, "    if not os.path.ismount(D_MOUNT):", "    if False:",
     ['TestPlaces.test_the_data_root_is_a_folder_strictly_under_d_chargen_data_on_d'],
     'S1: an unmounted D: is not seen'),
    ('k61', K, "        try:\n            text = data.decode('utf-8')\n        except UnicodeDecodeError as e:\n"
               "            raise KeepError(f'journal {self.journal_path}: not UTF-8 at byte {e.start} (fail closed; the "
               "coordinator '\n                            'rules)') from None\n",
     "        text = data.decode('utf-8', 'replace')\n", ['TestOpen.test_a_line_that_is_not_utf8_is_refused'],
     'S4: a line that is not UTF-8 is read'),
    ('k62', K, "        _check_fields(ev)\n", "",
     [f'{JF}.test_every_field_of_every_line_is_checked', f'{JF}.test_a_pass_line_with_reads_null_is_refused'],
     "S4: the journal's fields are not checked"),
    ('k63', K, "        if not done:\n            raise KeepError(f'pass {p[\"pass_id\"]} closed without its stop or hold",
     "        if False:\n            raise KeepError(f'pass {p[\"pass_id\"]} closed without its stop or hold",
     [f'{JF}.test_a_pass_closed_without_its_stop_is_refused'], 'M1: a pass closes without its stop'),
    ('k64', K, "            if op is not None:                          # M1: a crash after a pass line; finish it first",
     "            if False:", [PC], 'M1: a restart does not finish an open pass'),
    ('k65', K, "            if self.held is None and self.stopped is None:\n                admitted = self._admit_from(p)",
     "            if True:\n                admitted = self._admit_from(p)", [PC],
     "M1: a restart repeats the admits after the pass's hold"),
    ('k66', K, "        p = self._open_pass()\n        if p is None or p['pass_id'] != ev['pass_id'] or not _admits(",
     "        p = next((p for p in self.passes if p['pass_id'] == ev['pass_id']), None)\n"
     "        if p is None or p['pass_id'] != ev['pass_id'] or not _admits(",
     [f'{JF}.test_an_admit_after_its_pass_is_closed_is_refused'], 'M1: an admit after its pass is closed is taken'),
    ('k67', K, "calls it again with the same record.\"\"\"\n        if self._lock_fd is None:",
     "calls it again with the same record.\"\"\"\n        if False:",
     ['FakeScreenCase.test_record_stop_needs_the_open_run_and_repeats_the_same_record'],
     'NIT: record_stop runs on a closed KeepRun'),
    ('k68', K, "        if st in ('running', 'lost') and os.path.lexists(dest):", "        if False:",
     ['TestReads.test_an_output_in_place_while_the_reader_says_running_or_lost_holds'],
     'NIT: an output in place while the reader says running or lost does not hold'),
    ('k69', K, "                k = os.write(fd, b)\n                if k <= 0:\n                    raise OSError('a journal write "
               "wrote nothing')\n                b = b[k:]",
     "                os.write(fd, b)\n                b = b''", ['TestOpen.test_short_journal_writes_are_completed'],
     "NIT: os.write's count is not checked"),
    ('k71', K, "        if bool(stops) != (rc == 4):", "        if False:",
     ['FakeScreenCase.test_stops_that_are_not_the_exit_codes_hold'], "a report's stops that are not its exit "
     "code's are read"),
    ('k72', K, " or x['k_star'] < 0 for x in windows):", " for x in windows):",
     ['FakeScreenCase.test_a_negative_k_star_holds'], 'a negative k* is taken'),
    ('k70', K, "        if offset_s is not None:                        # a clock hold: the offset measured at dispatch",
     "        if False:", ['TestWindow.test_a_window_hold_names_the_measured_clock_offset'],
     'NIT: the clock hold has no structured offset'),
    ('k49', K, "        if stops is None or not all(isinstance(x, dict) for x in stops):", "        if stops is None:",
     ['FakeScreenCase.test_a_report_that_does_not_match_the_pass_holds'], 'a report with malformed stops is read'),
    ('k40', K, "        why = data_root_problem(self.data_root)", "        why = None",
     ['TestOpen.test_per_person_data_never_goes_on_the_laptop_disk'], 'per-person data goes on the laptop disk'),
    # the journal
    ('k38', K, "            if cfg != self._config():", "            if False:",
     ['TestOpen.test_a_reopen_keeps_the_configuration'], 'a run reopens under another configuration'),
    ('k39', K, "        if data and not data.endswith(b'\\n'):", "        if False:",
     ['TestOpen.test_a_torn_or_tampered_journal_is_refused'], 'a torn last journal line is replayed'),
]


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def snapshot():
    out = {}
    for dp, dns, fns in os.walk(RUNNER):
        for fn in fns:
            p = os.path.join(dp, fn)
            out[os.path.relpath(p, ROOT)] = sha(p)
    return out


HEAD = re.compile(r'^(FAIL|ERROR): (\w+) \(__main__\.(\w+)\.\2(?:\)| \[|\) \()', re.M)


def procs_under(path):
    """pids of live processes whose command line names path (a mutant's temp folder): its screen processes."""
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
    """Wait (never kill) until no process names path; the pids still there after limit seconds."""
    t_end = time.time() + limit
    while time.time() < t_end:
        left = procs_under(path)
        if not left:
            return []
        time.sleep(1.0)
    return procs_under(path)


def run_tests(tests, tmp, timeout):
    env = dict(os.environ, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE='1')
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, '-I', '-B', TEST] + list(tests), cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=timeout)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        out = ((e.stdout or b'') if isinstance(e.stdout, str) else (e.stdout or b'').decode('utf-8', 'replace')) \
            + '\nTIMEOUT'
    res = {}
    for m in HEAD.finditer(out):
        res.setdefault(f'{m.group(3)}.{m.group(2)}', set()).add(m.group(1))
    ran = re.search(r'^Ran (\d+) tests? in ', out, re.M)
    complete = ran is not None and int(ran.group(1)) == len(tests)
    for t in tests:                       # a test with no FAIL or ERROR heading in a complete run passed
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True, help='a scratch folder outside the worktree (backups, temp, logs)')
    ap.add_argument('--only', default='')
    ap.add_argument('--json', default=None)
    ap.add_argument('--timeout', type=float, default=600.0)
    a = ap.parse_args(argv)
    work = os.path.realpath(a.work)
    if work.startswith(os.path.realpath(ROOT) + os.sep):
        raise SystemExit('--work must be outside the worktree')
    os.makedirs(work, exist_ok=True)
    bdir = os.path.join(work, 'backup')
    if os.path.isdir(bdir) and os.listdir(bdir):
        raise SystemExit(f'a backup is left in {bdir}: restore it into the worktree first, then remove it')
    os.makedirs(bdir, exist_ok=True)
    only = {x for x in a.only.split(',') if x}
    muts = [m for m in MUTANTS if not only or m[0] in only]
    if len({m[0] for m in MUTANTS}) != len(MUTANTS):
        raise SystemExit('mutant ids repeat')
    before = snapshot()
    for mid, f, old, new, tests, _ in muts:
        with open(os.path.join(ROOT, f), encoding='utf-8') as fh:
            n = fh.read().count(old)
        if n != 1:
            raise SystemExit(f'{mid}: the text to mutate occurs {n} times in {f}')
    tests_all = sorted({t for m in muts for t in m[4]})
    tmp = tempfile.mkdtemp(prefix='base_', dir=work)
    res, out, dt = run_tests(tests_all, tmp, a.timeout * 2)
    shutil.rmtree(tmp, ignore_errors=True)
    bad = {t: s for t, s in res.items() if s != {'ok'}}
    if bad:
        with open(os.path.join(work, 'baseline.log'), 'w') as fh:
            fh.write(out)
        raise SystemExit(f'the unmutated killing tests do not all pass: {bad}')
    print(f'baseline: {len(tests_all)} killing tests pass ({dt} s)', flush=True)
    rows = []
    for mid, f, old, new, tests, what in muts:
        path = os.path.join(ROOT, f)
        orig_sha = sha(path)
        with open(path, 'rb') as fh:
            orig = fh.read()
        bak = os.path.join(bdir, os.path.basename(f))
        with open(bak, 'wb') as fh:
            fh.write(orig)
        tmp = tempfile.mkdtemp(prefix=mid + '_', dir=work)
        try:
            with open(path, 'wb') as fh:
                fh.write(orig.replace(old.encode('utf-8'), new.encode('utf-8'), 1))
            res, out, dt = run_tests(tests, tmp, a.timeout)
        finally:
            with open(path, 'wb') as fh:
                fh.write(orig)
            if sha(path) != orig_sha:
                raise SystemExit(f'{mid}: {f} was not restored byte-exact; the backup is {bak}')
            os.unlink(bak)
            stray = wait_procs(tmp)
            if stray:
                raise SystemExit(f'{mid}: processes {stray} still run from {tmp} after 90 s: stop them and remove '
                                 'the folder')
            shutil.rmtree(tmp, ignore_errors=True)
        now = snapshot()
        if now != before:
            raise SystemExit(f'{mid}: runner/ changed after the mutant: '
                             f'{sorted(set(now) ^ set(before)) or [k for k in now if now[k] != before.get(k)]}')
        v = verdict(res, tests)
        with open(os.path.join(work, f'{mid}.log'), 'w') as fh:
            fh.write(out)
        rows.append({'id': mid, 'file': f, 'what': what, 'tests': tests, 'verdict': v,
                     'statuses': {t: sorted(s) for t, s in res.items()}, 'seconds': dt})
        print(f'{mid} {v:22s} {dt:7.1f}s  {what}', flush=True)
    os.rmdir(bdir)
    n_ass = sum(r['verdict'] == 'killed (assertion)' for r in rows)
    summary = {'mutants': len(rows), 'killed_by_assertion': n_ass,
               'killed_by_error_only': sum(r['verdict'] == 'killed (error only)' for r in rows),
               'survived': [r['id'] for r in rows if r['verdict'] == 'SURVIVED'],
               'unclear': [r['id'] for r in rows if r['verdict'].startswith('unclear')], 'rows': rows}
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(summary, fh, indent=1)
    print(f'{n_ass}/{len(rows)} killed by assertion')
    return 0 if n_ass == len(rows) else 1


if __name__ == '__main__':
    sys.exit(main())
