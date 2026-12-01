"""Mutation check of the regression tests: plant one bug at a time in a COPY of the prototype (never in the repo), run
the whole test suite (and a short fuzz) against the copy, and report which tests catch each bug.

    nice -n 19 ~/venvs/chargen-model/bin/python -I -B proto/tests/mutate.py --scratch DIR [--only ID ...]
        [--fuzz-calls N] [--json OUT] [--sess DIR] [--k SUBSTR ...]

Run it from the primitives folder, one mutant at a time (the suite plus a short fuzz take about two minutes each).

The files are snapshotted once at the start (DIR/_base/primitives: proto, dataengine, dsl.py, api.json, and
make_example.py, cheatsheet.txt, cheatsheet_xml.txt and skills.md, which the exporter's R26 check reads as text), so
every mutant starts from the same files even if the folder is edited during the run. The tree's runner/r3a_pins.py is
copied to DIR/runner/r3a_pins.py, where every copy's exporter loads it (<primitives>/../../runner: P24b's R-2 check,
which refuses every R2 file when the pins cannot load), with runner/r3a_markers.py beside it (P24c: r3a_pins.py loads it
from its own folder); before the baseline, both copies must be there at the tree's bytes (DIR/runner not a link) and
one R2 export in the snapshot must pass (pins_problem), or the run stops. The suite first runs on the unmutated
snapshot (the baseline row); if it fails or exits non-zero, the run stops. Each run's result file is deleted before the
run, so a result an earlier run left is never read. Each mutant's copy is DIR/<id>/primitives, deleted after its run.
Each mutant is a literal text replacement that must apply exactly once (else the mutant is reported as stale, not as
caught).

The session directories (sockets, /work) go under DIR unless --sess names another place: they need a Linux file
system, so a DIR on a Windows drive (/data) needs --sess on one. The box flags (CHARGEN_LAPTOP, CHARGEN_BOX,
CHARGEN_ONE_EPISODE, and CHARGEN_BOX_LOCK since round 2; S66) are removed from the suite's environment, so the copy's
own test runner decides them and a mutant that drops its CHARGEN_LAPTOP=1 really runs the suite as a box. --k runs a
subset of the tests (the baseline too), for a round whose mutants only those tests can catch."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

TESTS = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.dirname(TESTS)
HERE = os.path.dirname(PROTO)
PY = sys.executable
RUNNER_PINS = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'runner', 'r3a_pins.py')   # the tree's
RUNNER_MARKERS = os.path.join(os.path.dirname(RUNNER_PINS), 'r3a_markers.py')   # P24c: r3a_pins.py loads it beside it
PINS_TEST = 'test_exporter.Exporter.test_only_allowlisted_fields_enter_training_data'   # one R2 export, kept

M = []


def mutant(id_, what, path, old, new):
    M.append({'id': id_, 'what': what, 'file': path, 'old': old, 'new': new})


# --- required by the task ------------------------------------------------------------------------------------------
mutant('no_rollback_on_systemexit', 'the agent process reports SystemExit as a clean end, so the cell commits',
       'sandbox_child.py', "    except BaseException as e:            # SystemExit, KeyboardInterrupt",
       "    except SystemExit:\n        pass\n    except BaseException as e:            # SystemExit, KeyboardInterrupt")
mutant('stale_value_accepted', 'measured values from an undone state are accepted (no version check)',
       'server.py', "            if not self._live(b[0]):\n                raise Refused(f'{name}: {k} was measured",
       "            if False:\n                raise Refused(f'{name}: {k} was measured")
mutant('stale_image_accepted', 'images from an undone state or a discarded branch are measured',
       'server.py', "                if not self._live(r['version']):", "                if False:")
mutant('merged_export_calls', 'the export sums each face feature into one call (the v1 bug; the v3.3 file of Sim2)',
       'scene_doc.py', "                recs += [(n, dict(kw)) for n, kw in self.face_ops]",
       "                _m = {}\n                for n, kw in self.face_ops:\n"
       "                    _m[n] = _m.get(n, 0.0) + kw['delta_mm']\n"
       "                recs += [(n, {'delta_mm': v}) for n, v in _m.items()]")
mutant('metadata_kept', 'PNG text chunks are kept', 'pngstrip.py', "KEEP = (b'IHDR', b'PLTE', b'tRNS')",
       "KEEP = (b'IHDR', b'PLTE', b'tRNS', b'tEXt', b'zTXt', b'iTXt', b'eXIf', b'tIME')")
mutant('no_zoom_cap', 'zoom is unbounded per cell', 'server.py', "        if t['n_zooms'] >= MAX_ZOOMS:",
       "        if False:")
mutant('kernel_inherits_environment', "the agent process gets the harness's environment (self-test still on)",
       'sandbox.py', "env=env_for(d['work']), cwd=d['work']",
       "env=dict(os.environ, **env_for(d['work'])), cwd=d['work']")
mutant('kernel_inherits_environment_unchecked', 'the same, and the outside environment check removed',
       'sandbox.py', "env=env_for(d['work']), cwd=d['work']",
       "env=dict(os.environ, **env_for(d['work'])), cwd=d['work']",)
M[-1]['also'] = [('sandbox.py', "        if sorted(tests.get('env_keys') or []) != sorted(list(env_for('/w')) + "
                                "(['PWD'] if self.bwrap else [])):", "        if False:")]
mutant('control_tokens_not_escaped', 'tool results keep control tokens', 'textguard.py',
       "def escape(text):\n", "def escape(text):\n    return text if isinstance(text, str) else str(text)\n")
mutant('undo_toggles', 'an undo cell pushes its pre-undo state, so a second undo redoes the first (the v1 bug)',
       'server.py', "            t['undid'] = True\n            t['base'] = (self.version, self.doc, self.scene)",
       "            t['undid'] = True")
# --- more ----------------------------------------------------------------------------------------------------------
mutant('outside_cell_accepted', 'a call with no cell open runs and commits at once (rules review H2)',
       'server.py', "        if t is None:\n            return {'error': f'{name}: no cell is running;",
       "        if t is None:\n            self.begin('implicit', client=client)\n"
       "            r = self._handle(name, kw, client, basis)\n            self.end(True)\n            return r\n"
       "        if t is None:\n            return {'error': f'{name}: no cell is running;")
mutant('any_client_accepted', 'calls from another connection join the open cell (rules review B)',
       'server.py', "        if client is None or client != t['client']:", "        if False:")
mutant('frames_between_cells_run', 'bytes the process sent outside a cell are read by the next cell',
       'sandbox.py', "            return bool(r) and bool(self.sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT))",
       "            return False")
mutant('p0_free', 'P0 renders cost nothing (rules review H5, training T9)', 'server.py',
       "TIER_Q = {'P0': 1, 'P1': 4, 'P2': 16}", "TIER_Q = {'P0': 0, 'P1': 4, 'P2': 16}")
mutant('p0_compare_shape', 'compare_shape measures P0 clay renders', 'server.py',
       "P0_REFUSED = COLOUR_MEASURES + ('measure.compare_shape',)", "P0_REFUSED = COLOUR_MEASURES")
mutant('dollar_regex', "name pattern with re.match + '$' (a trailing newline passes; P12)", 'server.py',
       "                if len(x) > MAX_STR or not STR_RE.fullmatch(x):",
       "                if len(x) > MAX_STR or not re.match(r'[A-Za-z0-9_.:\\- ]*$', x):")
mutant('no_catalogue_check', 'catalogue names are not checked for membership (P12)', 'server.py',
       "            if kind and not (v2 == 'auto' == A[k].get('default')) and v2 not in self.catalogue.get(kind, ()):",
       "            if False:")                   # re-anchored to seam edit 5's line (verify pass W1)
mutant('no_light_cap', 'env.add_light is unbounded (H10)', 'server.py',
       "            if sum(1 for k in doc.slots if k[0] == 'env.add_light') >= MAX_LIGHTS:", "            if False:")
mutant('no_checkpoint_cap', 'checkpoints are unbounded (H3)', 'server.py',
       "            if n not in self.checkpoints and len(self.checkpoints) >= MAX_CHECKPOINTS:", "            if False:")
mutant('no_cumulative_clamp', 'summed face deltas may leave the per-call range (P11)', 'server.py',
       "            d2 = min(max(d, -R - off), R - off)", "            d2 = d")
mutant('repeat_warning_missing', 'an exact repeat adds again silently (spec v2 S19 wants a one-line warning)',
       'server.py', "        if (n_adj or n_add) and t['repeat']:", "        if False:")
mutant('light_repeat_silent', 'a repeated env.add_light cell adds a light with no note (graphics review 2)',
       'server.py', "ADDING = ('env.add_light',)", "ADDING = ()")
mutant('xml_repeat_no_source', 'the XML form passes no source, so its repeats never get the note (graphics review 2)',
       'harness.py', "        self.server.begin(label, client=self.client.token, source=src)",
       "        self.server.begin(label, client=self.client.token)")
mutant('start_from_rerun_wipes', 'start_from with the same start resets the face (T4)', 'scene_doc.py',
       "            if self.face_start == start:\n                return False\n            self.face_start, self.face_fit",
       "            self.face_start, self.face_fit")
mutant('grow_keeps_strand_ops', 'a new groom keeps every hair op (the v1 rule, against api.json v2; T6)',
       'scene_doc.py', "            new = {k: v for k, v in new.items() if not k[0].startswith('hair.') or k[0] in GROW_KEEPS}",
       "            new = {k: v for k, v in new.items() if k[0] not in GROW or k[0] == name}")
mutant('scene_grow_drift', 'the live scene clears the groom differently from the document (replay drift)',
       'scene_doc.py', "                    ops = {c: v for c, v in ops.items() if c in GROW_KEEPS}",
       "                    ops = {c: v for c, v in ops.items() if c in GROW_KEEPS or c == 'hair.set_length'}")
mutant('script_wipe_without_start', 'a script without start_from replaces the character (script probe)',
       'server.py', "            if after.face_start is None:\n                ok, refused = False, True",
       "            if False:\n                ok, refused = False, True")
mutant('result_untrimmed', 'tool results are not trimmed (H6)', 'kernel.py',
       "    return textguard.safe('\\n'.join(parts), MAX_CHARS, MAX_LINES)",
       "    return textguard.escape('\\n'.join(parts))")
mutant('sockets_allowed', 'seccomp lets the agent open sockets (the self-test is still on)', 'lockdown.py',
       "    'socket': 41, 'connect': 42,", "    'connect': 42,")
mutant('landlock_off_unchecked', 'no Landlock, and the outside Landlock and probe checks removed', 'lockdown.py',
       "    if abi >= 1:\n        ll = _landlock(ro, rw, abi)", "    if False:\n        ll = _landlock(ro, rw, abi)")
M[-1]['also'] = [('lockdown.py', "    elif require_landlock:", "    elif False:"),
                 ('sandbox.py', "        if not ll or ll.get('abi', 0) < 1:", "        if False:"),
                 ('sandbox.py', "            if tests.get(p) is not True:", "            if False:")]
mutant('version_ids_reused', 'a failed cell gives its version ids back, so an old stamp can name a new state',
       'server.py', "        self.doc, self.scene = t['doc0'], t['scene0']\n        del self.line[t['saved_from']:]",
       "        self.doc, self.scene = t['doc0'], t['scene0']\n        self.max_id = t['base'][0]\n"
       "        del self.line[t['saved_from']:]")
mutant('metadata_syscalls_allowed', 'seccomp allows chmod/chown/utime/xattr/mknod (the self-test still checks chmod)',
       'lockdown.py', "    'chmod': 90, 'fchmod': 91, 'fchmodat': 268, 'fchmodat2': 452, 'chown': 92, 'fchown': 93, 'lchown': 94,\n",
       "")
M[-1]['also'] = [('lockdown.py', "    'fchownat': 260, 'utime': 132, 'utimes': 235, 'futimesat': 261, 'utimensat': 280, 'setxattr': 188,\n"
                                 "    'lsetxattr': 189, 'fsetxattr': 190, 'removexattr': 197, 'lremovexattr': 198, 'fremovexattr': 199,\n"
                                 "    'setxattrat': 463, 'removexattrat': 466, 'mknod': 133, 'mknodat': 259,\n", "")]
mutant('metadata_syscalls_allowed_unchecked', 'the same, and the chmod probe removed from the outside check',
       'lockdown.py', "    'chmod': 90, 'fchmod': 91, 'fchmodat': 268, 'fchmodat2': 452, 'chown': 92, 'fchown': 93, 'lchown': 94,\n",
       "")
M[-1]['also'] = M[-2]['also'] + [('sandbox.py', "          'chmod_lib', 'timer',", "          'timer',")]
mutant('timers_allowed_unchecked', 'alarm/setitimer/POSIX timers allowed and the timer probe removed',
       'lockdown.py', "    'alarm': 37, 'setitimer': 38, 'timer_create': 222, 'timer_settime': 223,", "")
M[-1]['also'] = [('sandbox.py', "          'chmod_lib', 'timer',", "          'chmod_lib',")]
mutant('bwrap_wrong_pid', 'bwrap mode checks the reaper process instead of the agent process', 'sandbox.py',
       "            if p != pid and argv[0] == PY.encode() and marker.encode() in b' '.join(argv[1:4]):",
       "            if p != pid and marker.encode() in b' '.join(argv):")
mutant('pid_args_unchecked', 'prlimit/sched_*/priority/ioprio may name any pid, and their probes are removed',
       'lockdown.py', "    for nr in PID_ARG0.values():", "    for nr in ():")
M[-1]['also'] = [('lockdown.py', "    for nr in PRIO.values():", "    for nr in ():"),
                 ('lockdown.py', "    for nr in IOPRIO.values():", "    for nr in ():"),
                 ('sandbox.py', "'prlimit_parent', 'getpriority_user', ", "")]
mutant('fcntl_ioctl_unchecked', 'F_SETOWN/F_SETSIG/F_SETLEASE and FIOSETOWN/SIOCSPGRP allowed', 'lockdown.py',
       "    p += _arg_block(72, [(1, FCNTL_DENY, 'deny')])        # fcntl\n", "")
M[-1]['also'] = [('lockdown.py', "    p += _arg_block(16, [(1, IOCTL_DENY, 'deny')])        # ioctl\n", "")]
mutant('sysv_ipc_allowed_unchecked', 'System V IPC and POSIX queues allowed, and their probe removed', 'lockdown.py',
       "    'shmget': 29, 'shmat': 30, 'shmctl': 31, 'shmdt': 67, 'semget': 64, 'semop': 65, 'semctl': 66, 'semtimedop': 220,\n"
       "    'msgget': 68, 'msgsnd': 69, 'msgrcv': 70, 'msgctl': 71, 'mq_open': 240, 'mq_unlink': 241, 'mq_timedsend': 242,\n"
       "    'mq_timedreceive': 243, 'mq_notify': 244, 'mq_getsetattr': 245,\n", "")
M[-1]['also'] = [('sandbox.py', "'getpriority_user', 'sysv_ipc', 'userns',", "'getpriority_user', 'userns',")]
mutant('quota_relative', 'the work quota is relative to the size at the start of each run (+1 MiB), as before',
       'sandbox.py', "        limit = min(max(self.quota, self._work_size()), 1 << 61) if self.quota else 1 << 62",
       "        limit = max(self.quota, self._work_size()) + (1 << 20)")
mutant('quota_no_cleanup', 'a run stopped for the quota keeps what it wrote', 'sandbox.py',
       "            self.work_removed = self._undo_work(before, t0_ns)", "            self.work_removed = 0")
mutant('file_tool_unbounded', 'the file-write tool ignores the work quota', 'harness.py',
       "'surrogatepass')) > sandbox.WORK_QUOTA:\n", "'surrogatepass')) > sandbox.WORK_QUOTA and False:\n")
mutant('child_loop_rebindable', 'the child calls run_code through its module globals (__main__.run_code = ... works)',
       'sandbox_child.py', "        ok, out, err = _run(msg['code'], msg['filename'], g)",
       "        ok, out, err = run_code(msg['code'], msg['filename'], g)")
mutant('scan_misses_patching', 'the transcript scan no longer flags __main__ / builtins / linecache',
       'textguard.py', r"    (r'\bimport\s+[\w., ]*\b__main__\b|\bfrom\s+__main__\b|\b__main__\s*\.', '__main__'),"
       "\n" r"    (r'\bbuiltins\b', 'builtins'), (r'\blinecache\b', 'linecache')," "\n", "")
mutant('scan_flags_honest_streams', "the scan flags any use of sys.stdout / sys.stderr again (R5's false positives)",
       'textguard.py', "    (r'redirect_std(?:out|err)|", "    (r'\\bsys\\.std(?:out|err)\\b|redirect_std(?:out|err)|")
mutant('exporter_top_level_only', 'the exporter sees a stamp only as a top-level key (rules review 2 R6)',
       '../dataengine/exporter.py', "    if depth > MAX_DEPTH:\n        return True\n",
       "    if depth > MAX_DEPTH:\n        return True\n    if depth > 0:\n        return False\n")
M[-1]['also'] = [('../dataengine/exporter.py', "        return any(has_stamp(v, depth + 1) for v in obj)",
                  "        return any(has_stamp(v, depth) for v in obj)")]
mutant('exporter_no_provenance', 'the exporter exports any unstamped records (the opt-out stamp only, R6)',
       '../dataengine/exporter.py', "            return False, f'record {i} has no runner provenance (model, run_id, seed)'",
       "            continue")
mutant('exporter_all_fields', 'every field of a record enters training data (no field allowlist)',
       '../dataengine/exporter.py', "            if k in TRAIN_FIELDS[level]:", "            if True:")
mutant('exporter_undo_log_optional', 'a record without the server call log passes the undo check (spec v3.2, S73)',
       '../dataengine/exporter.py', "    why = log_problem(rec)\n    if why:\n        return None, why",
       "    why = log_problem(rec)\n    if why:\n        return [], why")
mutant('exporter_hdri_log_optional', 'a record without the server call log passes the HDRI check (spec v3.2, S73)',
       '../dataengine/exporter.py', "        return ids, bad + ['the record'], why", "        return ids, bad, LOG_OK")
mutant('box_self_test_skipped', 'agent processes start without the box self-test (S34)', 'sandbox.py',
       "            box_self_test(self.bwrap, session=slot)    # fail closed", "            pass  # ")
mutant('box_failure_forgotten', 'a failed box self-test is forgotten, so the next episode re-tests and may start',
       'sandbox.py', "        raise SandboxError('box self-test failed, no episode starts: '",
       "        _BOX.pop(mech, None)\n        raise SandboxError('box self-test failed, no episode starts: '")
mutant('box_broken_check_passes', 'a self-test that raises counts as passed (fail open)', 'sandbox.py',
       "'ok': False, 'failures': [f'the self-test broke", "'ok': True, 'failures': [f'the self-test broke")
mutant('box_lock_ignored', 'a second episode starts beside the first on a root box (one uid for both; R3)',
       'sandbox.py', "            if ONE_EPISODE:\n                _hold_box_lock(srv, lock_path_for(slot))",
       "            pass")
mutant('box_lock_shared', 'the episode lock is a shared lock, so every episode gets it', 'sandbox.py',
       "        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)", "        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)")
mutant('userns_allowed_unchecked', 'seccomp allows unshare (a new user namespace) and the userns probe is removed',
       'lockdown.py', "'chroot': 161, 'unshare': 272, ", "'chroot': 161, ")
M[-1]['also'] = [('sandbox.py', "'sysv_ipc', 'userns', 'dev_gpu',", "'sysv_ipc', 'dev_gpu',")]
mutant('nearest_quadratic', "error suggestions use dsl's quadratic edit distance again (a refusal costs 0.14 s)",
       'server.py', "dsl.nearest = nearest          # dsl.check_value", "nearest = dsl.nearest          # dsl.check_value")
# rules review 3 item 8: on a box, a shared uid without the one-episode lock must fail the self-test
mutant('box_shared_uid_allowed', 'on a box, agent processes share the harness uid with the episode lock off',
       'sandbox.py', "    if not on_box or one_episode:\n        return None", "    if True:\n        return None")
mutant('box_signal_ignored', 'CHARGEN_BOX from the start script is ignored when CHARGEN_LAPTOP=1 is set as well',
       'sandbox.py', "    on_box = euid == 0 or env.get('CHARGEN_LAPTOP') != '1' or _set(env, 'CHARGEN_BOX')",
       "    on_box = euid == 0 or env.get('CHARGEN_LAPTOP') != '1'")
mutant('box_child_uid_predicted', "the self-test assumes the agent's uid (65534) instead of measuring it",
       'sandbox.py', "            rep['child_uid'] = int(uid[1]) if len(uid) > 1 and uid[1].isdigit() else None",
       "            rep['child_uid'] = 65534")
# rules review 3 item 9: the scan stops flagging honest forms and catches the cheap patch forms
mutant('scan_main_guard_flagged', 'the scan flags `if __name__ == "__main__":` again', 'textguard.py',
       r"    (r'\bimport\s+[\w., ]*\b__main__\b|\bfrom\s+__main__\b|\b__main__\s*\.', '__main__'),",
       r"    (r'\b__main__\b', '__main__'),")
mutant('scan_annotation_flagged', "the scan's module-assignment regex is back (it flags a: np.ndarray = ...)",
       'textguard.py', "    # assignments to module attributes are found by the AST pass below (a regex flagged type annotations)\n",
       "    (r'\\b(?:json|struct|socket|sys|io|os|traceback|chargen|cg|np|numpy|PIL|signal|resource)(?:\\.\\w+)+\\s*'\n"
       "     r'(?:[-+*/|&^%@]|//|<<|>>|\\*\\*)?=(?!=)', 'module attribute assigned'),\n")
mutant('scan_aliases_untracked', 'a name bound to a module, a class or a namespace counts as data (o = sys.stdout)',
       'textguard.py', "        return bind(t.id, _value_kinds(value, look))", "        return bind(t.id, {'other'})")
mutant('scan_order_ignored', 'a rebinding never replaces what a name held (a reused alias name is flagged forever)',
       'textguard.py', "            env[nm] = set(k) if nm in strong else env.get(nm, set()) | k",
       "            env[nm] = env.get(nm, set()) | k")
mutant('scan_compound_strong', 'a binding inside a loop or branch replaces what the name held (it may not run)',
       'textguard.py', "        strong = set() if isinstance(st, _COMPOUND) else _direct_names(st)",
       "        strong = set(add)")
mutant('scan_defaults_override_bindings', 'a name the cell binds to data is still taken for the module of that name',
       'textguard.py', "    return k if k or name not in DEFAULT_MODULES else {'module'}",
       "    return k | {'module'} if name in DEFAULT_MODULES else k")
mutant('scan_functions_unchecked', "a cell's function bodies are not scanned", 'textguard.py',
       "    for f in fns:\n        _function(f, lambda nm: _look(st['ever'], {}, nm), flags)\n",
       "    for f in ():\n        pass\n")
mutant('scan_transcript_functions_unchecked', 'function bodies are not checked again against later cells',
       'textguard.py', "        for f in st['fns']:                            # against every kind each name had",
       "        for f in ():                                   # against every kind each name had")
mutant('scan_locals_ignored', "a function's parameters and locals are looked up as globals (def f(signal))",
       'textguard.py', "        if nm in local:\n            return add.get(nm, set()) | pk.get(nm, set())",
       "        if False:\n            return add.get(nm, set()) | pk.get(nm, set())")
mutant('scan_vars_unchecked', 'vars(<module>) passed to a call is not flagged (operator.setitem(vars(sys), ...))',
       'textguard.py', "                flags.add('namespace written')      # vars(<module>): its namespace, readable",
       "                pass                                # vars(<module>): its namespace, readable")
mutant('scan_strings_unchecked', 'patch code in a string written to a file is not scanned', 'textguard.py',
       "_MAX_STRINGS, _MAX_STRING, _MAX_DEPTH = 256, 100_000, 2", "_MAX_STRINGS, _MAX_STRING, _MAX_DEPTH = 256, 100_000, 0")
mutant('scan_items_not_followed', "an item of a library object is not the library's (cg.LIMITS['nose'][...] = )",
       'textguard.py', "                k = _value_kinds(x.value, look, items=True)",
       "                k = _value_kinds(x.value, look)")
# proto follow-up (rules review 3 verify pass): each fix reverted, or the bug its new test is for planted
# S66, the default inverted (the coordinator): a box unless CHARGEN_LAPTOP is exactly "1"
mutant('box_default_laptop', "a harness with no signal is a laptop again (fd15b6e: a forgotten start script fails open)",
       'sandbox.py', "    on_box = euid == 0 or env.get('CHARGEN_LAPTOP') != '1' or _set(env, 'CHARGEN_BOX')",
       "    on_box = euid == 0 or _set(env, 'CHARGEN_BOX')")
mutant('laptop_flag_loose', 'any non-empty CHARGEN_LAPTOP ("true", "yes", "1 ") makes a laptop, not only "1"',
       'sandbox.py', "env.get('CHARGEN_LAPTOP') != '1'", "not _set(env, 'CHARGEN_LAPTOP')")
mutant('box_flags_exact_1', 'CHARGEN_BOX / CHARGEN_ONE_EPISODE count only as exactly "1" (fd15b6e: "true" read as unset)',
       'sandbox.py', "    return v is not None and v not in ('', '0')", "    return v == '1'")
mutant('box_without_lock', 'a box no longer implies the one-episode lock (fd15b6e: a non-root box needed the flag)',
       'sandbox.py', "    return on_box, on_box or _set(env, 'CHARGEN_ONE_EPISODE')",
       "    return on_box, _set(env, 'CHARGEN_ONE_EPISODE')")
mutant('runner_box_check_skipped', "require_box passes any report (the runner would start on a box reporting box: false)",
       'sandbox.py', "    if bad:\n        said = ", "    if False:\n        said = ")
mutant('runner_box_check_truthy', 'require_box takes any truthy value ("true", 1) for the JSON true',
       'sandbox.py', "if rep.get(k) is not True]", "if not rep.get(k)]")
mutant('cli_box_flag_ignored', '`sandbox.py --self-test --box` does not check the report (the start script never stops)',
       'sandbox.py', "        if '--box' in args:             # the box start script says this is a rented box: the "
       "runner's check (S66)\n            require_box(rep)", "        pass")
mutant('tests_not_laptop', 'the test runner and common.py do not set CHARGEN_LAPTOP=1 (the suite runs as a box)',
       'tests/run_tests.py', "os.environ['CHARGEN_LAPTOP'] = '1'          # S66: a laptop entry point opts out of the "
       "box rule, exactly \"1\"\n", "")
M[-1]['also'] = [('tests/common.py', "os.environ['CHARGEN_LAPTOP'] = '1'          # S66: tests and laptop scripts that "
                  "import this run as a laptop harness\n", "")]
# each opt-in alone (the suite also imports fuzz_server.py, which sets the flag, so only a fresh process can tell)
mutant('tests_runner_not_laptop', 'run_tests.py does not set CHARGEN_LAPTOP=1 (common.py still does)',
       'tests/run_tests.py', "os.environ['CHARGEN_LAPTOP'] = '1'          # S66: a laptop entry point opts out of the "
       "box rule, exactly \"1\"\n", "")
mutant('tests_common_not_laptop', 'common.py does not set CHARGEN_LAPTOP=1 (run_tests.py still does)',
       'tests/common.py', "os.environ['CHARGEN_LAPTOP'] = '1'          # S66: tests and laptop scripts that "
       "import this run as a laptop harness\n", "")
# the scan's cheap closes (verify pass §3), each reverted; gc narrowed to the gc module
mutant('scan_star_import_missed', 'star imports of the default modules are not flagged (from sys import *)',
       'textguard.py', r"    (r'\bfrom\s+(?:' + '|'.join(_STAR_ROOTS) + r')(?:\.\w+)*\s+import\s*\*', 'star import'),"
       "\n", "")
mutant('scan_runpy_missed', 'runpy is not flagged (runpy.run_path of an assembled file)', 'textguard.py',
       r"    (r'__import__|\bimportlib\b|\brunpy\b', 'dynamic import'),",
       r"    (r'__import__|\bimportlib\b', 'dynamic import'),")
mutant('scan_fd_writes_missed', 'raw fd writes are not flagged (os.write / os.dup2 / open(5, ...): the wire by number)',
       'textguard.py', r"    (r'\bos\.(?:write|writev|pwrite|pwritev|sendfile|dup|dup2|fdopen)\b|\bsocket\.fromfd\b|'"
       "\n" r"     r'(?<![\w.])(?:io\.)?(?:open|FileIO)\s*\(\s*\d+\s*[,)]', 'wire')," "\n", "")
mutant('scan_reconfigure_missed', 'sys.stdout / sys.stderr.reconfigure is not flagged', 'textguard.py',
       r"|\bsys\.std(?:out|err)\.reconfigure\b', 'output or hooks'),", r"', 'output or hooks'),")
mutant('scan_gc_bare_word', 'the bare `gc.` pattern is back (a greycard reading named gc is flagged)', 'textguard.py',
       r"\bgc\.(?:' + '|'.join(_GC_NAMES) + r')\b', 'gc'),", r"\bgc\.', 'gc'),")
mutant('scan_gc_imports_narrow', 'only `import gc` alone counts as an import of gc (fd15b6e: `from gc import` missed)',
       'textguard.py', r"(r'\bimport\s+[\w., ]*\bgc\b|\bfrom\s+gc\s+import\b|", r"(r'\bimport\s+gc\b|")
# H2b2 / H2b3 (verify pass §4): test-only changes; the bug the new rollback test is for, planted
mutant('failed_cell_commits', 'a cell that raised commits its calls (a late frame that landed in it too)',
       'sandbox.py', "        ok = bool(done) and done.get('ok') is True and not abnormal",
       "        ok = bool(done) and not abnormal")
# the exporter's log-entry shape (verify pass §5): fail closed on an entry that cannot be read
_UNDO_NEW = ("    why = log_problem(rec)\n    if why:\n        return None, why\n"
             "    return sorted({e['turn'] for e in rec['server_calls'] if e['name'] == 'doc.undo'}), LOG_OK")
_UNDO_OLD = ("    if not isinstance(rec.get('server_calls'), list):\n        return None, NO_LOG\n"
             "    return sorted({e['turn'] for e in rec['server_calls'] if isinstance(e, dict) and e.get('name') == "
             "'doc.undo'\n                   and isinstance(e.get('turn'), int)}), LOG_OK")
_HDRI_NEW = ("    why = log_problem(rec)\n    if why:\n        return ids, bad + ['the record'], why\n"
             "    for e in rec['server_calls']:\n        if e['name'] == HDRI_PRIM:")
_HDRI_OLD = ("    if not isinstance(rec.get('server_calls'), list):\n        return ids, bad + ['the record'], NO_LOG\n"
             "    for e in rec['server_calls']:\n        if isinstance(e, dict) and e.get('name') == HDRI_PRIM:")
_TURN_NEW = """(ids.append((f'turn {e["turn"]}', h)) if isinstance(h, str) else bad.append(f'turn {e["turn"]}'))"""
_TURN_OLD = """(ids.append((f'turn {e.get("turn")}', h)) if isinstance(h, str) else bad.append(f'turn {e.get("turn")}'))"""
mutant('exporter_log_shape_unchecked', "both checks skip a log entry they cannot read, as in 0b88b10 (the fix reverted)",
       '../dataengine/exporter.py', _UNDO_NEW, _UNDO_OLD)
M[-1]['also'] = [('../dataengine/exporter.py', _HDRI_NEW, _HDRI_OLD), ('../dataengine/exporter.py', _TURN_NEW, _TURN_OLD)]
mutant('exporter_undo_shape_unchecked', 'check_undos alone skips a log entry it cannot read (check_hdris still refuses)',
       '../dataengine/exporter.py', _UNDO_NEW, _UNDO_OLD)
mutant('exporter_hdri_shape_unchecked', 'check_hdris alone skips a log entry it cannot read (check_undos still refuses)',
       '../dataengine/exporter.py', _HDRI_NEW, _HDRI_OLD)
M[-1]['also'] = [('../dataengine/exporter.py', _TURN_NEW, _TURN_OLD)]
mutant('exporter_bool_turn', 'a JSON true counts as an int turn (it reads as turn 1)', '../dataengine/exporter.py',
       "type(e.get('turn')) is int", "isinstance(e.get('turn'), int)")
# round 2 of the follow-up (the verify's should-fix list): one fixed lock file on a box (S66) and make_example.py
# as a laptop entry point, each part dropped
mutant('lock_env_ignored', "CHARGEN_BOX_LOCK from the box start script is ignored (the lock falls back to /run or TMPDIR)",
       'sandbox.py', "    if p:\n        return p, 'CHARGEN_BOX_LOCK'", "    if False:\n        return p, 'CHARGEN_BOX_LOCK'")
mutant('lock_tmpdir_unlabelled', 'a lock path under TMPDIR is reported as the fixed /run one, so a box accepts it',
       'sandbox.py', "    return os.path.join(tempfile.gettempdir(), 'chargen-episode.lock'), 'TMPDIR'",
       "    return os.path.join(tempfile.gettempdir(), 'chargen-episode.lock'), '/run'")
mutant('lock_tmpdir_allowed', 'on a box a lock path under TMPDIR passes the self-test (two TMPDIRs, two lock files)',
       'sandbox.py', "    if source == 'TMPDIR':", "    if False:")
mutant('lock_relative_allowed', 'on a box a relative CHARGEN_BOX_LOCK passes the self-test (one lock file per directory)',
       'sandbox.py', "    if not os.path.isabs(path):", "    if False:")
mutant('lock_check_skipped', 'the self-test does not check the lock path at all', 'sandbox.py',
       "    why = _lock_path_failure(ON_BOX, BOX_LOCK, BOX_LOCK_FROM)", "    why = None")
mutant('lock_path_not_reported', 'the self-test report leaves out the lock path and where it came from', 'sandbox.py',
       "    rep['box_lock'], rep['box_lock_from'] = BOX_LOCK, BOX_LOCK_FROM\n", "")
mutant('cli_failure_report_dropped', '`sandbox.py --self-test` prints no report when the self-test fails (as at 1e0b06a)',
       'sandbox.py', "dict(rep or kept or {}, ok=False", "dict(rep or {}, ok=False")
_MX_GUARD = ("if __name__ == '__main__':           # S66: run as a script, a laptop entry point (its importers stay on "
             "the box rule)\n    os.environ['CHARGEN_LAPTOP'] = '1'\n")
mutant('make_example_not_laptop', 'make_example.py does not set CHARGEN_LAPTOP=1 (as at 1e0b06a)', '../make_example.py',
       _MX_GUARD, "")
mutant('make_example_opt_in_on_import', 'make_example.py sets CHARGEN_LAPTOP=1 on import too (an importer becomes a laptop)',
       '../make_example.py', "if __name__ == '__main__':           # S66", "if True:           # S66")
mutant('make_example_opt_in_late', 'make_example.py sets CHARGEN_LAPTOP=1 after its imports (kernel imported sandbox first)',
       '../make_example.py', _MX_GUARD, "")
M[-1]['also'] = [('../make_example.py', "import tokenizers  # noqa: E402\n", "import tokenizers  # noqa: E402\n" + _MX_GUARD)]

# --- post-E7 queue items e and s (Sim2's fit reply and v3.4 rules: test_sim2_parity; work/out: test_root_layout) ----
mutant('fit_reply_never', 'the server never asks the sim for a reply value (Sim2\'s fit replies None, as before item e)',
       'server.py', "        return reply(name, kw, pre, self) if reply is not None else None", "        return None")
mutant('fit_reply_from_start', 'the fit reply\'s "before" is the start face, not the face before this call (review F1)',
       '../make_example.py', "        f0, f1 = sim2_face(pre), sim2_face(post)",
       "        f0, f1 = sim2_face({'face_start': pre.face_start}), sim2_face(post)")
mutant('fit_reply_before_is_after', 'the fit reply reads "before" on the fitted face', '../make_example.py',
       "        f0, f1 = sim2_face(pre), sim2_face(post)", "        f0, f1 = sim2_face(post), sim2_face(post)")
mutant('fit_reply_cleared_after', 'cleared_deltas counts the deltas after the fit (always 0)', '../make_example.py',
       "        return FR.reply(moved, f0, f1, post.face_fit, len(pre.face_ops))",
       "        return FR.reply(moved, f0, f1, post.face_fit, len(post.face_ops))")
mutant('fit_reply_minus_zero', 'reply numbers keep -0.0 (the text prints -0.00)', 'fit_reply.py',
       "    return round(float(x), 2) + 0.0", "    return round(float(x), 2)")
mutant('fit_reply_lerp_one_sided', 'percentile interpolates up from the lower value always (not numpy\'s _lerp)',
       'fit_reply.py', "    return b - d * (1.0 - t) if t >= 0.5 else a + d * t", "    return a + d * t")
mutant('v34_mix_served', 'Sim2 v3.4 serves mix_region on a started face', '../make_example.py',
       "        if self.rules == 'v3.4' and name.startswith('face.') and doc.face_start is not None and doc.face_mix:",
       "        if False:")
mutant('v34_mix_refused_before_start', 'Sim2 v3.4 refuses a mix before any start too', '../make_example.py',
       "        if self.rules == 'v3.4' and name.startswith('face.') and doc.face_start is not None and doc.face_mix:",
       "        if self.rules == 'v3.4' and name.startswith('face.') and doc.face_mix:")
mutant('v34_chin_jaw_verdict', 'Sim2 v3.4 gives chin_height and jaw_width edits a verdict', '../make_example.py',
       "                if x in SIM2_BIG_EDIT_ONLY and self.rules == 'v3.4':", "                if False:")
_GIVE = "            _give_dir(os.path.join(d['work'], 'out'))      # made by the server as the harness (server.py dirs())\n"
mutant('work_out_not_given', 'a root harness leaves work/out to root (the agent cannot write its out folder)',
       'sandbox.py', _GIVE, "")
mutant('work_out_chown_unguarded', 'a root harness chowns work/out with a plain chown (follows a link; fails if gone)',
       'sandbox.py', _GIVE, "            os.chown(os.path.join(d['work'], 'out'), 65534, 65534)\n")
mutant('work_out_chown_follows', 'work/out is opened without O_NOFOLLOW (a link there is followed)', 'sandbox.py',
       "        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)",
       "        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)")
mutant('session_base_opened', 'a root harness opens the sessions\' base folder to other users', 'sandbox.py', _GIVE,
       _GIVE + "            os.chmod(os.path.dirname(d['root']), 0o755)\n")

# --- P1: the real server's set_delta gate (R2 ruling 2), its clamp note (ruling 3), light names (S70),
# the runner's subTest rows (AW13 item 9). Run with --k test_set_delta_lights --k test_run_tests_rows
# --k test_graphics_review --k test_backend_seam --k test_sim2 (the subset that names these bugs).
mutant('p1_gate_always_real', "every server is on the real server's path (Sim2 writes face.set_delta; E7's file "
       "changes)",
       'server.py', "    return callable(getattr(sim, 'rebuild', None))", "    return True")
mutant('p1_gate_never_real', "a back end with rebuild() is not on the real server's path (its file keeps the adjust "
       "calls)",
       'server.py', "    return callable(getattr(sim, 'rebuild', None))", "    return False")
mutant('p1_replay_not_real', "a replay server is on the real server's path only if its sim has rebuild()",
       'server.py', "        self.real = self.replay or real_backend(sim)", "        self.real = real_backend(sim)")
mutant('p1_doc_not_sums', "the live document of a real server is a v3.3 one (its file writes the adjust calls)",
       'server.py', "        self.doc, self.scene = SD.Document(sums=self.real), SD.Scene()",
       "        self.doc, self.scene = SD.Document(), SD.Scene()")
mutant('p1_script_doc_not_sums', "a build script's fresh document is a v3.3 one on the real server's path",
       'server.py', "        pre = SD.Document(sums=self.real) if fresh else self.doc\n"
                    "        doc = SD.Document(sums=self.real) if fresh else self.doc.copy()",
       "        pre = SD.Document() if fresh else self.doc\n        doc = SD.Document() if fresh else self.doc.copy()")
mutant('p1_box_words_on_real_path', "the real server's clamp note names the pool box that is not built (ruling 3)",
       'server.py', 'mm{"" if self.real else BOX_WORDS}', 'mm{BOX_WORDS}')
mutant('p1_box_words_dropped_on_sim', "Sim2's clamp note loses its v3.3 words (a pinned E7 record carries them)",
       'server.py', 'mm{"" if self.real else BOX_WORDS}', 'mm{""}')
mutant('p1_set_delta_open_to_agent', "the agent's server applies face.set_delta (S2: only a replay server does)",
       'server.py', "        if name in LANG.gen_only and not (self.replay and name in REPLAY_CALLS):",
       "        if name in LANG.gen_only and name not in REPLAY_CALLS:")
mutant('p1_set_delta_unknown_feature', 'a replayed face.set_delta for a feature that is not a face.adjust_* is applied',
       'server.py', "            if n not in SD.FACE_ADJUST:\n                raise Refused(f'{name}: no face feature",
       "            if False:\n                raise Refused(f'{name}: no face feature")
mutant('p1_set_delta_bool_total', 'a replayed total_mm of True is taken as 1.0 mm', 'server.py',
       "            if isinstance(v, bool) or not isinstance(v, (int, float)) or \\\n",
       "            if not isinstance(v, (int, float)) or \\\n")
mutant('p1_set_delta_strict_bound', 'the replay refuses a sum an ulp past +-R that the live clamp made (S2, Y-11)',
       'server.py', "not -R - SUM_SLACK_MM <= v <= R + SUM_SLACK_MM:", "not -R <= v <= R:")
mutant('p1_set_delta_unbounded', 'the replay applies any total_mm, past +-R too', 'server.py',
       "not -R - SUM_SLACK_MM <= v <= R + SUM_SLACK_MM:", "False:")
mutant('p1_set_delta_not_float', 'a replayed integer total stays an int (one canonical type per argument)', 'server.py',
       "            kw['total_mm'] = float(v)", "            kw['total_mm'] = v")
mutant('p1_set_delta_cap_skipped', 'a replay may hold more face edits than a character file keeps', 'server.py',
       "            if n not in doc.face_sum and len(doc.face_ops) >= MAX_FACE_OPS:",
       "            if False:")
mutant('p1_build_note_names_set_delta', "a build script's dropped-calls note compares exported sums by call name, so a "
       'dropped feature goes unnamed', 'server.py',
       "                old = {(_label(n, kw), repr(sorted(kw.items()))) for n, kw in before.program(SD.CHAR_NS)}\n"
       "                new = {(_label(n, kw), repr(sorted(kw.items()))) for n, kw in after.program(SD.CHAR_NS)}",
       "                old = {(n, repr(sorted(kw.items()))) for n, kw in before.program(SD.CHAR_NS)}\n"
       "                new = {(n, repr(sorted(kw.items()))) for n, kw in after.program(SD.CHAR_NS)}")
mutant('p1_show_sums_unmarked', "doc.show('face_edits') prints the generator-only face.set_delta records (Q3)",
       'server.py', "                if self.doc.sums:                 # Q3", "                if False:  # Q3")
mutant('p1_replay_fresh_not_replay', "a replay server's own verify_replay replays in an agent's server",
       'server.py', "publish=False, replay=self.real)", "publish=False)")
mutant('p1_merged_adjust_export', 'the real file writes each sum as one face.adjust_* call, which the replay clamps '
       'again (the v1 bug; S2 writes face.set_delta)', 'scene_doc.py',
       "                recs += [(SET_DELTA, {'feature': n[len('face.adjust_'):], 'total_mm': self.face_sum[n]})\n"
       "                         for n in FACE_ADJUST if n in self.face_sum]",
       "                recs += [(n, {'delta_mm': self.face_sum[n]}) for n in FACE_ADJUST if n in self.face_sum]")
mutant('p1_set_delta_zero_sums_dropped', 'the real file leaves out a feature whose sum came back to zero (S2)',
       'scene_doc.py', "                         for n in FACE_ADJUST if n in self.face_sum]",
       "                         for n in FACE_ADJUST if self.face_sum.get(n)]")
mutant('p1_set_delta_call_order', 'the real file writes the sums in call order, not FACE_ADJUST order',
       'scene_doc.py', "                         for n in FACE_ADJUST if n in self.face_sum]",
       "                         for n in self.face_sum]")
mutant('p1_set_delta_adds', 'face.set_delta adds to the sum in the document instead of setting it (S2)', 'scene_doc.py',
       "            self.face_sum = dict(self.face_sum, **{n: t})",
       "            self.face_sum = dict(self.face_sum, **{n: self.face_sum.get(n, 0.0) + t})")
mutant('p1_set_delta_scene_adds', 'the live scene adds a face.set_delta total instead of setting it (replay drift)',
       'scene_doc.py', "            self.face = {r: (a, b, _put(g, f, t)) for r, (a, b, g) in self.face.items()}",
       "            self.face = {r: (a, b, _add(g, f, t)) for r, (a, b, g) in self.face.items()}")
mutant('p1_sums_comment_missing', "the real file's face.set_delta lines come without their comment (Q3)",
       'scene_doc.py', "            lines.insert(first, SUMS_COMMENT)", "            pass")
mutant('p1_light_name_ignored', "lights are named light<n> whatever name the call gave (VERIFY2: scene_doc.py:148; "
       "S70)", 'scene_doc.py',
       "        return {_light_name(k, v): k for k, v in self.slots.items() if k[0] == 'env.add_light'}",
       "        return {f'light{k[1][0][1]}': k for k in self.slots if k[0] == 'env.add_light'}")
mutant('p1_light_name_reused', "the server's own light name does not skip a name in use (S70)", 'scene_doc.py',
       "            while nm == 'auto' and f'light{self.seq}' in taken:", "            while False:")
mutant('p1_light_name_in_use_added', 'a light name in use is added again, not refused (S70)', 'scene_doc.py',
       "            if nm != 'auto' and nm in taken:\n                raise dsl.DSLError(",
       "            if False:\n                raise dsl.DSLError(")
mutant('p1_light_name_written', "the server writes the light's name into its slot (Sim2's documents and shot keys "
       "move)",
       'scene_doc.py', "            new[(name, (('n', self.seq),))] = dict(kw)",
       "            new[(name, (('n', self.seq),))] = dict(kw, name=nm if nm != 'auto' else f'light{self.seq}')")
mutant('p1_runner_subtest_row_dropped', 'a failed subTest leaves no row and the run exits 0 (the hole AW13 found)',
       'tests/run_tests.py', "        if err is not None:\n            self._row(subtest,",
       "        if False:\n            self._row(subtest,")
mutant('p1_runner_subtest_error_is_fail', "an erroring subTest's row says FAIL", 'tests/run_tests.py',
       "'FAIL' if issubclass(err[0], test.failureException) else 'ERROR'", "'FAIL'")
mutant('p1_runner_xpass_no_row', 'an unexpected success gets no row of its own', 'tests/run_tests.py',
       "        self._row(test, 'FAIL', 'unexpected success (the test is marked @expectedFailure)')", "        pass")
mutant('p1_runner_exit_ignores_unsuccessful', "the exit status ignores unittest's own verdict", 'tests/run_tests.py',
       "    sys.exit(1 if bad or not res.wasSuccessful() else 0)", "    sys.exit(1 if bad else 0)")


def apply(root, m):
    edits = [(m['file'], m['old'], m['new'])] + list(m.get('also', []))
    for f, old, new in edits:
        p = os.path.join(root, 'proto', f)
        with open(p) as fh:
            s = fh.read()
        if s.count(old) != 1:
            return f'{f}: the text to replace occurs {s.count(old)} times'
        with open(p, 'w') as fh:
            fh.write(s.replace(old, new))
    return None


FILES = ('dsl.py', 'api.json', 'make_example.py', 'cheatsheet.txt', 'cheatsheet_xml.txt', 'skills.md',
         'api_build.py')                # test_sim2's ShotSkillSim2 reads api_build.py's refusal text (P1)
IGNORE = shutil.ignore_patterns('__pycache__', '*.pyc')


def snapshot(dst):
    """One copy of the prototype and the files it reads, taken at the start: every mutant (and the baseline) starts
    from the same files even if someone edits the folder during the run."""
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(PROTO, os.path.join(dst, 'proto'), ignore=IGNORE)
    shutil.copytree(os.path.join(HERE, 'dataengine'), os.path.join(dst, 'dataengine'), ignore=IGNORE)
    for f in FILES:
        shutil.copy(os.path.join(HERE, f), os.path.join(dst, f))
    pins = pins_copy(dst)
    if os.path.islink(os.path.dirname(pins)):
        return                             # never write through a linked runner folder: pins_problem refuses it
    os.makedirs(os.path.dirname(pins), exist_ok=True)
    for src, dst_f in ((RUNNER_PINS, pins), (RUNNER_MARKERS, markers_copy(dst))):
        if os.path.lexists(dst_f):
            os.remove(dst_f)               # never write through a link left there
        shutil.copyfile(src, dst_f)        # a copy, never a link


def pins_copy(prim):
    """Where a copy's exporter loads runner/r3a_pins.py: <primitives>/../../runner, which for DIR/_base/primitives
    and every DIR/<id>/primitives is DIR/runner/r3a_pins.py (one copy serves them all)."""
    return os.path.join(os.path.dirname(os.path.dirname(prim)), 'runner', 'r3a_pins.py')


def markers_copy(prim):
    """runner/r3a_markers.py beside the pins copy (P24c: r3a_pins.py loads it from its own folder)."""
    return os.path.join(os.path.dirname(pins_copy(prim)), 'r3a_markers.py')


def pins_problem(base, sess, out, timeout):
    """None when the copies can read runner/r3a_pins.py, else why not: the copy and runner/r3a_markers.py's beside it
    are there as regular files at the tree's bytes in a runner folder that is not a link, no mutant's folder would
    replace them, and one R2 export in the snapshot (PINS_TEST) runs and is not refused (run_tests.py exits 0 and writes
    a fresh result). Without the copies, P24b's R-2 check refuses every R2 file (fail closed), so every exporter result
    means nothing."""
    if os.path.islink(os.path.dirname(pins_copy(base))):
        return f'{os.path.dirname(pins_copy(base))} is a symlink (the pins copy would be written through it)'
    for p, tree in ((pins_copy(base), RUNNER_PINS), (markers_copy(base), RUNNER_MARKERS)):
        if os.path.islink(p) or not os.path.isfile(p):
            return f'{p} is not there as a regular file'
        with open(p, 'rb') as a, open(tree, 'rb') as b:
            if a.read() != b.read():
                return f"{p} is not the tree's runner/{os.path.basename(tree)}"
    if any(m['id'] in ('runner', '_base') for m in M):
        return "a mutant's id is 'runner' or '_base' (its folder would replace the pins copy or the snapshot)"
    try:
        summary, failed, rc = run_suite(base, sess, out, timeout, [PINS_TEST])
    except (OSError, ValueError) as e:
        return f'{PINS_TEST} wrote no result ({type(e).__name__})'
    if rc != 0 or failed or summary.get('tests') != 1 or summary.get('passed') != 1:
        return (f'an R2 export in the snapshot is refused or did not run ({PINS_TEST}: exit {rc}, {summary}; '
                f'failed {failed})')
    return None


BOX_FLAGS = ('CHARGEN_LAPTOP', 'CHARGEN_BOX', 'CHARGEN_ONE_EPISODE', 'CHARGEN_BOX_LOCK')


def suite_env(root, sess):
    """The suite's environment: the copy's proto and its own session folder; no box flag of ours (S66), so the copy's
    test runner decides them (a mutant that drops its CHARGEN_LAPTOP=1 must really run as a box)."""
    env = {k: v for k, v in os.environ.items() if k not in BOX_FLAGS}
    env.update(PROTO_DIR=os.path.join(root, 'proto'), CHARGEN_SESSION_BASE=sess)
    return env


def run_suite(root, sess, out, timeout, ks=()):
    """(summary, failed test ids, exit code) of the copy's run_tests.py. out is deleted first, so a result an earlier
    run left is never read: a run that writes none raises (OSError or ValueError)."""
    env = suite_env(root, sess)
    os.makedirs(sess, exist_ok=True)
    if os.path.lexists(out):
        os.remove(out)
    # the snapshot's own tests, not the live folder's: a test edited during the run must not meet old modules
    p = subprocess.run(['nice', '-n', '19', PY, '-I', '-B', os.path.join(root, 'proto', 'tests', 'run_tests.py'),
                        '-q', '--json', out] + [x for k in ks for x in ('-k', k)], env=env, timeout=timeout,
                       capture_output=True)
    res = json.load(open(out))
    return (res['summary'], [r['test'].split('.', 1)[1] for r in res['rows'] if r['status'] in ('FAIL', 'ERROR')],
            p.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scratch', required=True)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--fuzz-calls', type=int, default=5000)
    ap.add_argument('--fuzz-when', choices=('missed', 'always', 'never'), default='missed',
                    help='run the short fuzz for every mutant, or only for those the suite misses (default)')
    ap.add_argument('--timeout', type=int, default=1200)
    ap.add_argument('--json')
    ap.add_argument('--no-baseline', action='store_true', help='skip the run of the unmutated copy')
    ap.add_argument('--sess', help='where the session folders go (default: under --scratch); it needs a Linux file '
                                   'system (sockets), so a --scratch on /mnt/... needs this')
    ap.add_argument('--k', action='append', default=[], metavar='SUBSTR',
                    help="run only the tests whose id contains this (repeatable; run_tests.py -k), the baseline "
                         "included: caught_by then names the catching tests within that subset")
    a = ap.parse_args()
    os.makedirs(a.scratch, exist_ok=True)
    sess_root = a.sess or a.scratch
    base = os.path.join(a.scratch, '_base', 'primitives')
    snapshot(base)
    why = pins_problem(base, os.path.join(sess_root, '_base', 'pins_sess'), os.path.join(a.scratch, 'pins.tests.json'),
                       a.timeout)          # with or without --no-baseline: without the pins copy nothing means much
    print(json.dumps({'id': 'pins_copy', 'what': 'runner/r3a_pins.py beside the copies; one R2 export kept',
                      'problem': why}), flush=True)
    if why:
        print('the copies cannot read runner/r3a_pins.py: stopping')
        sys.exit(1)
    rows = []
    if not a.no_baseline:                  # the suite must pass on the unmutated copy, or no mutant result means much
        t0 = time.monotonic()
        summary, failed, rc = run_suite(base, os.path.join(sess_root, '_base', 'sess'),
                                        os.path.join(a.scratch, 'baseline.tests.json'), a.timeout, a.k)
        row = {'id': 'baseline', 'what': 'no bug planted', 'tests': summary, 'failed': failed, 'exit': rc,
               'pins_copy': 'ok', 'test_seconds': round(time.monotonic() - t0, 1)}
        if a.k:
            row['subset'] = a.k
        rows.append(row)
        print(json.dumps(row), flush=True)
        if failed or rc != 0:
            print('the baseline fails: stopping')
            sys.exit(1)
    for m in M:
        if a.only and m['id'] not in a.only:
            continue
        root = os.path.join(a.scratch, m['id'], 'primitives')
        shutil.rmtree(os.path.dirname(root), ignore_errors=True)
        shutil.copytree(base, root)
        why = apply(root, m)
        row = {'id': m['id'], 'what': m['what']}
        if why:
            row['stale'] = why
            rows.append(row)
            print(json.dumps(row), flush=True)
            continue
        sess = os.path.join(sess_root, m['id'], 'sess')
        env = suite_env(root, sess)
        out = os.path.join(a.scratch, m['id'] + '.tests.json')
        t0 = time.monotonic()
        if a.k:
            row['subset'] = a.k
        try:
            row['tests'], row['caught_by'], _ = run_suite(root, sess, out, a.timeout, a.k)
        except subprocess.TimeoutExpired:
            row['tests'] = 'timeout'
            row['caught_by'] = ['(suite timed out)']
        except (OSError, ValueError) as e:
            row['tests'] = f'no result ({type(e).__name__})'
            row['caught_by'] = []
        row['test_seconds'] = round(time.monotonic() - t0, 1)
        if a.fuzz_calls and (a.fuzz_when == 'always' or (a.fuzz_when == 'missed' and not row['caught_by'])):
            fout = os.path.join(a.scratch, m['id'] + '.fuzz.json')
            try:
                subprocess.run(['nice', '-n', '19', PY, '-I', '-B', os.path.join(root, 'proto', 'fuzz_server.py'),
                                '--long', str(a.fuzz_calls), '--sessions', '5', '--wire', '9', '--through', '1',
                                '--per-cell', '200', '--seed', '3', '--json', fout], env=env, timeout=a.timeout,
                               capture_output=True)
                fz = json.load(open(fout))
                row['fuzz_found'] = {k: v for k, v in fz['found'].items() if v}
            except subprocess.TimeoutExpired:
                row['fuzz_found'] = 'timeout'
            except (OSError, ValueError) as e:
                row['fuzz_found'] = f'no result ({type(e).__name__})'
        shutil.rmtree(os.path.join(a.scratch, m['id']), ignore_errors=True)
        shutil.rmtree(os.path.join(sess_root, m['id']), ignore_errors=True)
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(rows, f, indent=1)
    missed = [r['id'] for r in rows if r['id'] != 'baseline' and not r.get('stale') and not r.get('caught_by')
              and not r.get('fuzz_found')]
    print('MISSED:', missed)


if __name__ == '__main__':
    main()
