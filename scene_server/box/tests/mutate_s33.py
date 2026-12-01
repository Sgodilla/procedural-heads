"""Mutation check for P22's S33 diff (PREREG_P22 section 5.4; rulings of 15 Nov 2026: Q1 and T12, A6):
sandbox.py's S33 mode (strict quota, the per-slot lock rule, require_box_s33, the keeper spawn, verify and kill),
lockdown.py's identity check, the trusted-side keeper client (T12: a subverted keeper's harm stays in its slot), and
start_box.py / slot_keeper.py / trusted_exec.py end to end in a user namespace. The harness is m0_peer_mutate.py's
(the mutation-harness ruling of 14 Nov): one planted bug at a time, a fresh copy of a working-tree snapshot and a
fresh process per run, literal replacements that must apply once, controls before and after, killed only by an
AssertionError in a named test, no module from the working tree, and the tree hash unchanged over the batch.

    cd procedural-heads && bash <heavy-lock slot script> 1800 ~/venvs/chargen-model/bin/python -I -B \
        scene_server/box/tests/mutate_s33.py --scratch DIR [--json OUT]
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
SS = os.path.dirname(os.path.dirname(TESTS))
ROOT = os.path.dirname(SS)
PRIM_REL = os.path.join('design', 'primitives')
PY = sys.executable
SELF_REL = os.path.join('scene_server', 'box', 'tests', 'mutate_s33.py')
SUITES = {'proto': ('design/primitives/proto/tests', ('test_s33_mode',), 23),
          'box': ('scene_server/box/tests', ('test_box_pure', 'test_box_floor', 'test_box_t12', 'test_episode_start'),
                  57),
          'ns': ('scene_server/box/tests', ('test_s33_ns',), 2)}
MUST = {'proto': ('sandbox', 'lockdown', 'harness'),
        'box': ('slots', 'policy', 'envscrub', 'drop', 'trusted_exec', 'keeper_proto', 'slot_keeper'),
        'ns': ('test_s33_ns',)}
DROP_ENV = ('CHARGEN_LAPTOP', 'CHARGEN_BOX', 'CHARGEN_ONE_EPISODE', 'CHARGEN_BOX_LOCK', 'PROTO_DIR',
            'CHARGEN_SESSION_BASE', 'CHARGEN_S33')
SB, LD, BX = 'design/primitives/proto/sandbox.py', 'design/primitives/proto/lockdown.py', 'scene_server/box/'
HA = 'design/primitives/proto/harness.py'


def mut(mid, suite, file, what, old, new):
    return {'id': mid, 'suite': suite, 'file': file, 'what': what, 'old': old, 'new': new}


M = [
    # A6 (accepted 15 Nov 22:0x): the S33 strict quota
    mut('a6_unlistable_skipped', 'proto', SB, 'work_size skips an unlistable folder in strict mode',
        "            if strict:\n                return 1 << 62\n            continue", "            continue"),
    mut('a6_unsearchable_skipped', 'proto', SB, 'work_size skips an entry it cannot stat in strict mode',
        "                    if strict:                      # listable but not searchable (mode g=r-): never "
        "hidden\n"
        "                        return 1 << 62", "                    pass"),
    mut('a6_child_lenient', 'proto', SB, "Child._work_size is never strict",
        "return work_size(self.server.dirs()['work'], strict=self.slot is not None)",
        "return work_size(self.server.dirs()['work'])"),
    mut('a6_listing_lenient', 'proto', SB, "Child._work_files skips an unlistable folder with a slot",
        "                if self.slot is not None:           # S33: a folder T_a cannot list: no listing "
        "(P22 audit A6)\n                    return None\n", ""),
    mut('a6_ns_strict_off', 'ns', SB, 'end to end: work_size never strict (the 0700 folder hides from the quota)',
        "            if strict:\n                return 1 << 62\n            continue", "            continue"),
    # Q2: per-slot locks only when start_box says so
    mut('q2_start_json_any_owner', 'proto', SB, "per_slot_locks trusts a start.json root does not own",
        "if not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022", "if not stat.S_ISREG(st.st_mode)"),
    mut('q2_lock_path_unchecked', 'proto', SB, "lock_path_for takes any slot lock path",
        "if not isinstance(p, str) or p != want or os.path.normpath(p) != p:", "if not isinstance(p, str):"),
    mut('q2_require_ignores_locks', 'proto', SB, "require_box_s33 packs n > 1 with per-slot locks off",
        "if n > 1 and rep.get('per_slot_locks') is not True:", "if False:"),
    mut('q2_require_ignores_slots', 'proto', SB, "require_box_s33 packs more episodes than slots",
        "if type(slots) is not int or n > slots:", "if type(slots) is not int:"),
    mut('q2_ns_container_lock', 'ns', SB, 'end to end: the slot lock is never used (the container lock is)',
        "    if slot is None or not PER_SLOT_LOCKS:\n        return BOX_LOCK", "    if True:\n        return BOX_LOCK"),
    # spawn, verify, kill
    mut('s33_no_slot_allowed', 'proto', SB, 'S33 mode starts an agent process without a slot session',
        "if S33 and slot is None:\n            raise", "if False:\n            raise"),
    mut('verify_uid_unchecked', 'proto', SB, "verify ignores the agent's uids",
        "if st.get('Uid', '').split() != [uid] * 4:", "if False:"),
    mut('verify_groups_unchecked', 'proto', SB, "verify ignores supplementary groups",
        "        if st.get('Groups', '').split():\n            problems.append('S33: supplementary groups left')",
        "        if False:\n            problems.append('S33: supplementary groups left')"),
    mut('verify_one_filter_ok', 'proto', SB, "verify takes one seccomp filter (no floor) as enough",
        "if not n.isdigit() or int(n) < max(2, want):", "if not n.isdigit() or int(n) < 1:"),
    mut('verify_oom_unchecked', 'proto', SB, "verify ignores oom_score_adj", "if adj != '1000':", "if False:"),
    mut('kill_keeper_refusal_swallowed', 'proto', SB, "Child.kill swallows the keeper's refusal",
        "                except Exception as e:                        # S33: the keeper's refusal (KeeperError): not\n"
        "                    refused.append(f'{what}: {type(e).__name__}')     # confirmed dead",
        "                except Exception as e:                        # S33: the keeper's refusal (KeeperError): not\n"
        "                    pass"),
    mut('kill_harness_signals', 'proto', SB, "the harness signals the agent pid itself in S33 mode",
        "steps = ((('keeper', p.kill),) if isinstance(p, _SlotProc) else",
        "steps = ((('killpg', lambda: os.killpg(p.pid, signal.SIGKILL)), ('keeper', p.kill)) if isinstance(p, "
        "_SlotProc) else"),
    mut('keeper_oom_zero_ns', 'ns', BX + 'slot_keeper.py', "end to end: the keeper leaves the agent at oom 0",
        "os.write(fd, b'1000')", "os.write(fd, b'0')"),
    # lockdown identity (S33)
    mut('identity_groups_ok', 'proto', LD, "check_identity accepts supplementary groups",
        "    if groups:\n        return f'S33 identity: supplementary groups {groups}'",
        "    if False:\n        return f'S33 identity: supplementary groups {groups}'"),
    mut('identity_forbid_ignored', 'proto', LD, "check_identity ignores the trusted uids",
        "if uid == 0 or gid == 0 or uid in forbid or gid in forbid:", "if uid == 0 or gid == 0:"),
    mut('identity_not_checked', 'proto', LD, "apply never checks the S33 identity",
        "        why = check_identity(identity)\n        if why:",
        "        why = check_identity(identity)\n        if False:"),
    # T12: a subverted keeper's harm stays in its slot (the trusted side checks every reply)
    mut('t12_socket_peer_fail_open', 'box', BX + 'slots.py', "the agent socket's peer check lets None through",
        "        if uid is None or uid != keeper_uid:", "        if uid is not None and uid != keeper_uid:"),
    mut('t12_socket_kind_unchecked', 'box', BX + 'slots.py', "the agent endpoint's family and type are not checked",
        "        if s.family != socket.AF_UNIX or s.type != socket.SOCK_STREAM:", "        if False:"),
    mut('t12_pidfd_unchecked', 'box', BX + 'slots.py', "the pidfd is not checked against the reported pid",
        "if pidfd_pid(pidfd) != obj['pid'] or obj['pid'] <= 1:", "if obj['pid'] <= 1:"),
    mut('t12_kill_on_keeper_word', 'box', BX + 'slots.py', "a kill is taken on the keeper's word",
        "        if not self.exited(pid, confirm_s):\n            k.retired = True",
        "        if False:\n            k.retired = True"),
    mut('t12_hello_identity_unchecked', 'box', BX + 'slots.py', "hello's slot, uid and gid are not checked",
        "        if (obj['slot'], obj['uid'], obj['gid']) != (self.slot, self.uid, self.gid) or \\\n",
        "        if False or \\\n"),
    mut('t12_session_kind_unchecked', 'box', BX + 'slots.py', "the session fd's type is not checked",
        "        if s.family != socket.AF_UNIX or s.type != socket.SOCK_SEQPACKET:", "        if False:"),
    # Q3: the floor
    mut('q3_floor_not_applied', 'box', BX + 'trusted_exec.py', "trusted_exec execs without the floor",
        "    apply_floor()\n    os.execv(prog[0], prog)", "    os.execv(prog[0], prog)"),
    mut('q3_inherited_inet_ok', 'box', BX + 'trusted_exec.py', "an inherited IP socket is not refused",
        "    bad = inet_fds()\n", "    bad = []\n"),
    # the episode process's start (Q1 dumpable, Q3 fd scan; O3 hook in episode.py)
    mut('ep_dumpable_skipped', 'box', BX + 'slots.py', "episode_start leaves the process dumpable",
        "    ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0)           # PR_SET_DUMPABLE 0", "    pass"),
    mut('ep_fd_scan_skipped', 'box', BX + 'slots.py', "episode_start does not scan inherited fds",
        "    bad = trusted_exec.inet_fds()\n", "    bad = []\n"),
    mut('ep_hook_removed', 'box', 'scene_server/episode.py', "episode.py never calls episode_start",
        "    slot_session = _box_start()                        # first: before any argument, template or worker",
        "    slot_session = None"),
    mut('ep_s33_without_session_ok', 'box', BX + 'slots.py', "S33 mode without a session runs on with none",
        "    except (KeyError, ValueError) as e:\n        raise SystemExit(f'episode: S33 mode without a slot session",
        "    except (KeyError, ValueError) as e:\n        return None\n"
        "        raise SystemExit(f'episode: S33 mode without a slot session"),
    mut('ep_start_json_any_owner', 'box', BX + 'slots.py', "attach_session trusts a start.json root does not own",
        "            if not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022:\n"
        "                raise KeeperError('start.json",
        "            if not stat.S_ISREG(st.st_mode):\n                raise KeeperError('start.json"),
    # draft 1's section 5.4 list (M-numbers), where not above
    mut('m1_no_setgroups', 'ns', BX + 'drop.py', "M1: drop skips setgroups([])",
        "        os.setgroups(sorted(set(groups)))\n", ""),
    mut('m2_uid_before_gid', 'ns', BX + 'drop.py', "M2: drop sets the uid before the gid",
        "        os.setresgid(gid, gid, gid)\n        os.setresuid(uid, uid, uid)",
        "        os.setresuid(uid, uid, uid)\n        os.setresgid(gid, gid, gid)"),
    mut('m6_no_nproc', 'ns', BX + 'slot_keeper.py', "M6: the keeper omits RLIMIT_NPROC",
        "                resource.setrlimit(resource.RLIMIT_NPROC, (NPROC, NPROC))\n", ""),
    mut('m8_verify_capprm', 'proto', SB, "M8: verify drops the CapPrm check",
        "for key in ('CapInh', 'CapPrm', 'CapEff', 'CapAmb'):", "for key in ('CapInh', 'CapEff', 'CapAmb'):"),
    mut('m11_slot_lock_skipped', 'ns', SB, "M11: no episode lock in S33 mode",
        "            if ONE_EPISODE:\n                _hold_box_lock(srv, lock_path_for(slot))",
        "            if False:\n                _hold_box_lock(srv, lock_path_for(slot))"),
    mut('m15_slot_dir_0711', 'ns', BX + 'start_box.py', "M15: the slot folder 0711 instead of 0710",
        "_mk(pa['slot'][i], policy.T_A, row['gid'], 0o710)", "_mk(pa['slot'][i], policy.T_A, row['gid'], 0o711)"),
    mut('m16_work_2777', 'ns', SB, "M16: work 2777", "    plan += [(d['work'], 0o2770, True)]",
        "    plan += [(d['work'], 0o2777, True)]"),
    mut('m17_root_2750', 'ns', SB, "M17: the episode root opened to the slot's group for listing",
        "    plan = [(d['root'], 0o2710, True)]", "    plan = [(d['root'], 0o2750, True)]"),
    mut('m20_floor_inet6', 'box', BX + 'trusted_exec.py', "M20: the floor allows AF_INET6",
        "[(0, [AF_UNIX], 'allow')]", "[(0, [AF_UNIX, 10], 'allow')]"),
    mut('m21_floor_io_uring', 'box', BX + 'trusted_exec.py', "M21: the floor drops the io_uring_setup rule",
        "FLOOR_DENY = {'io_uring_setup': 425, ", "FLOOR_DENY = {"),
    mut('m26_end_no_wipe', 'ns', BX + 'slot_keeper.py', "M26: end skips the wipe",
        "            removed += self._wipe(work)", "            removed += 0"),
    mut('m28_abi0_accepted', 'box', BX + 'policy.py', "M28: the classifier accepts Landlock ABI 0",
        "isinstance(abi, bool) or abi < MIN_LANDLOCK_ABI:", "isinstance(abi, bool) or abi < 0:"),
    mut('m31_h3_0750', 'ns', BX + 'start_box.py', "M31: /var/chargen/h3 0750",
        "    _mk(pa['h3'], policy.T_H, policy.T_H, 0o700)", "    _mk(pa['h3'], policy.T_H, policy.T_H, 0o750)"),
    mut('m33_keeper_work_anywhere', 'box', BX + 'slot_keeper.py',
        "M33: the keeper accepts a work path outside its slot",
        "if not isinstance(work, str) or not work.startswith(sessions) or os.path.realpath(work) != work:",
        "if not isinstance(work, str):"),
    mut('m12_require_ignores_s33', 'proto', SB, 'require_box_s33 packs on a report that is not S33',
        "    if rep.get('s33') is not True:\n", "    if False:\n"),
    mut('m13_start_json_probe_ignored', 'ns', SB, 'per_slot_locks ignores cross_slot_probe in start.json',
        "rep.get('cross_slot_probe') == 'pass' and", "True and"),
    mut('q2_start_json_ok_not_exact', 'ns', SB, 'per_slot_locks takes any true s33_ok',
        "rep.get('s33_ok') is True and", "bool(rep.get('s33_ok')) and"),
    mut('q2_start_json_mode_ignored', 'ns', SB, 'per_slot_locks takes a group-writable start.json',
        "or st.st_mode & 0o022 or st.st_size", "or st.st_size"),
    mut('m22_floor_no_nnp', 'box', BX + 'trusted_exec.py', 'trusted_exec skips no_new_privs before the floor',
        "    if LD.libc.prctl(LD.PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:", "    if False:"),
    mut('m24_scrub_env_0644', 'box', BX + 'envscrub.py', 'the scrub leaves /etc/environment world-readable',
        "{'path': '/etc/environment', 'chmod': 0o600,", "{'path': '/etc/environment', 'chmod': 0o644,"),
    # the 16 Nov musts: A1 (harness file tools), T12 (the keeper's own Landlock domain; T_a's TMPDIR and umask)
    mut('a1_symlinks_followed', 'proto', HA, 'the file tools follow a symlink that stays beneath /work',
        'RESOLVE = RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS | RESOLVE_NO_XDEV',
        'RESOLVE = RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS | RESOLVE_NO_XDEV'),
    mut('a1_path_open_again', 'proto', HA, 'the last component is opened by a plain openat (links followed)',
        '            fd = openat2(dfd, rel, flags, mode)\n',
        '            fd = os.open(rel, flags | os.O_CLOEXEC, mode, dir_fd=dfd)\n'),
    mut('a1_owner_unchecked', 'proto', HA, 'the file tools take a file of any owner',
        'st.st_uid not in self._owners() or ', ''),
    mut('a1_second_link_written', 'proto', HA, 'the write tool writes through a second hard link',
        ' or (write and st.st_nlink != 1)', ''),
    mut('a1_quota_lenient', 'proto', HA, "the write tool's quota skips an unlistable folder in S33 mode",
        'sandbox.work_size(self.work, strict=sandbox.S33)', 'sandbox.work_size(self.work)'),
    mut('t12_keeper_symlink_granted', 'box', BX + 'slot_keeper.py', "the keeper's domain lets it make symlinks",
        '(sessions, LD.WRITE)]', '(sessions, LD.WRITE | LD.FS_MAKE_SYM)]'),
    mut('t12_keeper_tmp_open', 'box', BX + 'slot_keeper.py', "the keeper's domain opens /tmp",
        "('/etc/ld.so.cache', LD.FS_READ_FILE),", "('/etc/ld.so.cache', LD.FS_READ_FILE), ('/tmp', LD.WRITE),"),
    mut('t12_keeper_unscoped', 'box', BX + 'slot_keeper.py', "the keeper's domain scopes no socket or signal",
        '    scoped = (LD.SCOPE_ABSTRACT_UNIX | LD.SCOPE_SIGNAL) if abi >= 6 else 0\n', '    scoped = 0\n'),
    mut('t12_keeper_restrict_not_applied', 'box', BX + 'slot_keeper.py',
        'the keeper builds its ruleset and reports it but never enters the domain',
        "        if LD.libc.syscall(LD.NR_LANDLOCK_RESTRICT, ctypes.c_int(rfd), ctypes.c_uint32(0)) < 0:\n"
        "            raise LD.LockdownError(f'landlock_restrict_self failed (errno {ctypes.get_errno()})')\n", ''),
    mut('t12_agent_socket_any_uid', 'box', BX + 'slots.py',
        "spawn checks the agent socket against T_a's own uid, not the slot record's (v3 SHOULD: keeper_uid)",
        '            check_agent_socket(sock_fd, k.uid)\n', '            check_agent_socket(sock_fd, os.getuid())\n'),
    mut('t12_hello_landlock_unchecked', 'box', BX + 'slots.py', "T_a's hello takes a keeper with no domain",
        "        if policy.keeper_landlock_problems(obj['landlock'], obj['landlock'].get('abi')):",
        '        if False:'),
    mut('t12_policy_scoped_ignored', 'box', BX + 'policy.py', 'the start check asks for no scoping on ABI 6',
        "'scoped': 3 if abi >= 6 else 0}", "'scoped': 0}"),
    mut('t12_tmp_unchecked', 'box', BX + 'slots.py', "the episode takes any TMPDIR (/tmp too) in S33 mode",
        '    if st is None or not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:\n',
        '    if st is None:\n'),
    mut('t12_umask_kept', 'box', BX + 'slots.py', "the episode keeps a group-writable umask in S33 mode",
        '    os.umask(os.umask(0o027) | 0o027)\n', ''),
    mut('t12_private_tmp_not_called', 'box', BX + 'slots.py', 'episode_start skips private_tmp',
        '    private_tmp(env)\n    try:\n        return attach_session(', '    try:\n        return attach_session('),
    mut('t12_keeper_domain_skipped', 'ns', BX + 'slot_keeper.py', 'end to end: the keeper never makes its domain',
        '        ll = restrict(keeper_rules(sessions, agent), need={sessions, agent})\n', '        ll = None\n'),
    mut('t12_start_landlock_unchecked', 'ns', BX + 'start_box.py', "start_box takes a keeper with no domain",
        "        probs += policy.keeper_landlock_problems(obj.get('landlock'), abi)     # T12 must: its own domain\n",
        ''),
    mut('t12_runner_shared_tmp', 'ns', BX + 'start_box.py', "the runner gets no private TMPDIR",
        "        'CHARGEN_START_JSON': pa['start_json'], 'TMPDIR': pa['serve']})",
        "        'CHARGEN_START_JSON': pa['start_json']})"),
    mut('start_sh_env_kept', 'box', BX + 'start.sh', "start.sh keeps the caller's environment",
        "exec env -i PATH=", "exec env PATH="),
    # start_box end to end
    mut('box_sessions_not_setgid', 'ns', BX + 'start_box.py',
        "the sessions folder lacks setgid (episode roots take T_a's gid)",
        "_mk(pa['sessions'][i], policy.T_A, row['gid'], 0o2710)",
        "_mk(pa['sessions'][i], policy.T_A, row['gid'], 0o710)"),
    mut('box_scrub_skipped', 'ns', BX + 'start_box.py', "the scrub changes nothing",
        "    plan = envscrub.scrub_plan(files)\n", "    plan = []\n"),
    mut('box_cross_probe_off', 'ns', BX + 'start_box.py', "the self-test runs no cross-slot probe",
        "other = pa['sessions'][(i + 1) % k] if cross and k > 1 else None", "other = None"),
    mut('box_runner_uid_read_early', 'ns', BX + 'start_box.py',
        "the last root check reads the runner's uid before its drop (no wait for the exec)",
        "        while True:\n            left = end - time.monotonic()",
        "        while False:\n            left = end - time.monotonic()"),
    mut('box_root_left_leaves_runner', 'ns', BX + 'start_box.py',
        "a start refused at the last root check leaves its runner and keepers running",
        "        for p in [*bad, runner]:                        # by pid: nothing of a refused start keeps running\n"
        "            try:\n                os.kill(p, 9)\n            except OSError:                             # gone (or, never "
        "as root, refused): go on to the rest\n                pass\n"
        "        try:\n            os.waitpid(runner, 0)\n        except ChildProcessError:\n            pass\n"
        "        stop_keepers(keepers)\n        raise Refused('root_left',", "        raise Refused('root_left',"),
    # the S33 final check: the reviewer's rs1-rs3, SHOULD 1 and 2, NITs 1-3
    mut('rs1_wfd_not_kept', 'ns', BX + 'start_box.py',
        "the runner child closes the pipe's write end in closerange (EOF before the drop)",
        '            keep = sorted([*fds.values(), wfd])', '            keep = sorted(fds.values())'),
    mut('rs2_kill_list_omits_runner', 'ns', BX + 'start_box.py',
        'root_left kills only the root pids, not the runner when a keeper is the root one',
        '        for p in [*bad, runner]:', '        for p in bad:'),
    mut('rs3_last_root_check_off', 'ns', BX + 'start_box.py', 'root_children never reports a uid-0 process',
        "        if '0' in (st.get('Uid') or '0').split():\n            bad.append(p)",
        "        if False:\n            bad.append(p)"),
    mut('rs3b_last_root_check_off_pure', 'box', BX + 'start_box.py',
        'root_children never reports a uid-0 process (the fake /proc tests)',
        "        if '0' in (st.get('Uid') or '0').split():\n            bad.append(p)",
        "        if False:\n            bad.append(p)"),
    mut('rc_main_thread_only', 'box', BX + 'start_box.py', "root_children walks only the main thread's children",
        "            tids = os.listdir(f'{base}/task')\n", "            tids = [str(p)]\n"),
    mut('rc_unreadable_children_ok', 'box', BX + 'start_box.py',
        "root_children skips a live pid whose children file cannot be read",
        "                if os.path.exists(f'{base}/task/{t}') and p not in bad:\n                    bad.append(p)\n",
        "                continue\n"),
    mut('rc_unreadable_status_ok', 'box', BX + 'start_box.py',
        "root_children skips a live pid whose status cannot be read",
        "            if os.path.exists(base):\n                bad.append(p)\n            continue\n",
        "            continue\n"),
    mut('box_runner_exec_failure_ok', 'ns', BX + 'start_box.py',
        "the parent ignores the error pipe's byte: a runner whose exec failed passes as a good start",
        "            if not os.read(rfd, 64):\n                break\n"
        "            raise Refused('runner', 'the runner failed before its exec')\n",
        "            os.read(rfd, 64)\n            break\n"),
    mut('box_runner_exec_unbounded', 'ns', BX + 'start_box.py', 'the wait for the runner\'s exec has no time limit',
        "            if left <= 0 or not waiter.poll(left * 1000):\n", "            if False:\n"),
    mut('box_runner_refusal_leaves_keepers', 'ns', BX + 'start_box.py',
        "a start refused at the runner's exec leaves the keepers running",
        "    except BaseException:                               # a refusal, an error or a signal: no keeper is left "
        "running\n        stop_keepers(keepers)\n        raise\n",
        "    except BaseException:\n        raise\n"),
    # the r2 check: SHOULD 1 (the error pipe) and NIT 1 (BaseException cleanups)
    mut('box_runner_error_pipe_unwritten', 'ns', BX + 'start_box.py',
        "the child does not write to the error pipe: a failed exec shows only as EOF (the r2 race)",
        "                os.write(wfd, b'!')                 # any way out but the exec says so before the exit\n",
        "                pass\n"),
    mut('box_runner_error_leaves_child', 'ns', BX + 'start_box.py',
        "an error or a signal (not a Refused) during the wait for the exec leaves the runner child running",
        "    except BaseException:                       # any way out but EOF (a refusal, an error, a signal): the "
        "child is\n", "    except Refused:\n"),
    mut('box_runner_error_leaves_keepers', 'ns', BX + 'start_box.py',
        "an error or a signal (not a Refused) from start_runner leaves the keepers running",
        "    except BaseException:                               # a refusal, an error or a signal: no keeper is left "
        "running\n", "    except Refused:\n"),
    mut('box_keeper_not_checked', 'ns', BX + 'start_box.py', "a keeper's floor is not checked",
        "        if st.get('Seccomp', '').strip() != '2':", "        if False:"),
    mut('box_manifest_unchecked', 'ns', BX + 'start_box.py', "the agent tree's manifest is not checked",
        "        if got != sha:\n            raise", "        if False:\n            raise"),
    mut('box_duplicate_ids_ok', 'ns', BX + 'start_box.py', "the slot table's problems are ignored",
        "    probs = policy.table_problems(table, used_u, used_g)\n", "    probs = []\n"),
]


def child(copy, suite, out):
    import unittest
    tests_rel, mods, _ = SUITES[suite]
    tdir = os.path.join(copy, tests_rel)
    if suite == 'proto':
        os.environ['PROTO_DIR'] = os.path.join(copy, PRIM_REL, 'proto')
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
                         'detail': self._exc_info_to_string(err, test)[-600:]})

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
    must = MUST[suite]
    for name in must:
        f = getattr(sys.modules.get(name), '__file__', None)
        if not f or not os.path.realpath(f).startswith(copy_real + os.sep):
            outside.append(f'{name}: {f} (not from the copy)')
    with open(out, 'w') as fh:
        json.dump({'rows': rows, 'load_error': load_error, 'outside': outside}, fh, indent=1)


ROOT_OF_TREE = None


# ------------------------------------------------------------------------------------------------- the runner
def snapshot_files(root):
    """(relative path, absolute path) of every snapshotted file under root, sorted; __pycache__ and .pyc aside."""
    out = []
    for top in ('scene_server', os.path.join(PRIM_REL, 'proto')):
        for dp, dn, fn in os.walk(os.path.join(root, top)):
            dn[:] = sorted(d for d in dn if d != '__pycache__')
            for f in sorted(fn):
                if not f.endswith('.pyc'):
                    p = os.path.join(dp, f)
                    out.append((os.path.relpath(p, root), p))
    prim = os.path.join(root, PRIM_REL)
    for f in sorted(os.listdir(prim)):
        p = os.path.join(prim, f)
        if os.path.isfile(p) and not os.path.islink(p):
            out.append((os.path.relpath(p, root), p))
    return sorted(out)


def tree_hash(root):
    h = hashlib.sha256()
    n = 0
    for rel, p in snapshot_files(root):
        with open(p, 'rb') as f:
            h.update(rel.encode() + b'\0' + hashlib.sha256(f.read()).digest())
        n += 1
    return h.hexdigest(), n


def make_copy(base, dest):
    shutil.copytree(base, dest, symlinks=True)


def run_one(scratch, base, rid, suite, mutant=None, timeout=420):
    dest = os.path.join(scratch, rid)
    if os.path.lexists(dest):
        shutil.rmtree(dest)
    make_copy(base, dest)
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
        argv = [PY, '-I', '-B', os.path.join(dest, SELF_REL), '--child', dest,
                suite, out, '--tree', ROOT]
        t0 = time.monotonic()
        try:
            cp = subprocess.run(argv, env=env, cwd=dest, capture_output=True, text=True, timeout=timeout)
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
                   exc={r['test']: r['exc'] for r in rows if r['status'] in ('FAIL', 'ERROR')})
        if res['outside']:
            row['result'] = 'void (a module outside the copy)'
        elif mutant is None:
            ok = (not row['failed'] and not row['errors'] and not res['load_error']
                  and (SUITES[suite][2] is None or row['tests'] == SUITES[suite][2]))
            row['result'] = 'pass' if ok else 'control FAILED'
            if not ok:
                row['detail'] = [r.get('detail') for r in rows if r['status'] != 'ok'][:3]
        else:
            killers = [t for t in row['failed'] if row['exc'].get(t) == 'AssertionError']
            row['killed_by'] = killers
            row['result'] = 'killed' if killers else ('not killed (errors only)' if row['errors']
                                                      else 'not killed')
        return row
    finally:
        shutil.rmtree(dest, ignore_errors=True)


def main(argv=None):
    global ROOT_OF_TREE
    ap = argparse.ArgumentParser(prog='mutate_s33.py')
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
    h0, nfiles = tree_hash(ROOT)
    base = os.path.join(scratch, '_base')
    if os.path.lexists(base):
        shutil.rmtree(base)
    for rel, p in snapshot_files(ROOT):
        d = os.path.join(base, rel)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(p, d)
    hb, _ = tree_hash(base)
    rows = []
    for s in SUITES:
        rows.append(run_one(scratch, base, f'control_before_{s}', s))
        print(json.dumps(rows[-1]), flush=True)
    void = [r for r in rows if r['result'] != 'pass']
    if not void:
        for m in M:
            if a.only and m['id'] not in a.only:
                continue
            r = run_one(scratch, base, m['id'], m['suite'], m)
            r['what'] = m['what']
            r['file'] = m['file']
            rows.append(r)
            print(json.dumps(r), flush=True)
        for s in SUITES:
            rows.append(run_one(scratch, base, f'control_after_{s}', s))
            print(json.dumps(rows[-1]), flush=True)
    h1, _ = tree_hash(ROOT)
    hb1, _ = tree_hash(base)
    shutil.rmtree(base, ignore_errors=True)
    controls = [r for r in rows if r['id'].startswith('control_')]
    mutants = [r for r in rows if not r['id'].startswith('control_')]
    batch_ok = (h0 == h1 == hb == hb1 and all(r['result'] == 'pass' for r in controls)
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
