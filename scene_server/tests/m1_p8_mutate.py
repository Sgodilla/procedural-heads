"""P8's mutants (chargen). Each planted bug must be killed by an assertion of m1_bundle_guard_test or
m1_state_cue_test. The list holds P8's own mutants, the independent reviewer's (RV01-
RV23, then RV24, RV26, RV46, RV48 and RV49 of the final check; ported with the same meaning; each runs the whole
m1_bundle_guard_test), the fix round's (N01-N36) and fix round 2's (F01-F16). PS1 adds PS01-PS26 for the env
part (the coordinator's ruling: (a)-(c) in m1_box_v2.py; the linked manifest folder, m1_env_link_test, on
backend.py's and worker.py's load paths; PS25-PS26: the judge-role tests' verdict rows) and drops N25, whose
{id, md5} form ruling (a) replaced (PS01 takes its place).

    P=<the pinned venv python>
    $P -I -B scene_server/tests/m1_p8_mutate.py prepare COPY      # a private copy of this tree at HEAD, plus its edits
    nice -n 19 $P -I -B COPY/scene_server/tests/m1_p8_mutate.py run COPY --out OUT.json [--only ID,...]

prepare copies this tree into COPY, a new folder under /var/tmp. It makes its own git repository there with a
depth-1 fetch of HEAD, so the tests' git reads work. Then it overlays this tree's modified and untracked files. The
source repository is only read.

run never touches any other tree. It refuses a COPY that is not its own repository under /var/tmp. Per mutant:
  - the copy's file manifest (every file but .git, with its sha256) must equal the one taken before the first
    mutant;
  - the mutant's edits are applied; each old text must occur exactly once;
  - the named tests run in a fresh python process, under a temp HOME with no VASTBOX_* variable;
  - the file is restored byte-exact and its sha256 checked; then the whole manifest is checked again, so a file a
    test left behind stops the run.
The unmutated tests run first and must pass. Kills are counted by reason:
  - 'assertion': a FAIL in a named test;
  - 'assertion (other test)';
  - 'error only': an exception, not an assertion; not counted as a kill;
  - 'timeout';
  - 'survived'.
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
SRC_ROOT = os.path.dirname(os.path.dirname(HERE))
BG_T = 'scene_server/tests/m1_bundle_guard_test.py'
SC_T = 'scene_server/tests/m1_state_cue_test.py'
GUARD = 'scene_server/bundle_guard.py'
BOX = 'scene_server/tests/m1_box_v2.py'
SIDE = 'scene_server/tests/m1_box_v2_side.py'
BACKEND = 'scene_server/backend.py'
WORKER = 'scene_server/worker.py'
LINK_T = 'scene_server/tests/m1_env_link_test.py'
ENV_SELS = ['Stage.test_the_env_manifest_is_drawable_only', 'Stage.test_the_env_subset_and_maps_are_the_pinned_manifest_s',
            'Stage.test_the_env_checks_need_the_laptop_s_pinned_manifest', 'Stage.test_a_clean_stage_and_what_it_holds',
            'EnvChecks', 'RealTree']
TIMEOUT_S = 900
COPY_PARENT = '/var/tmp/'

# id: (why, [(file, old, new)], test file, [selectors], expected test-id substring)
# B, V, P, S, R, C: P8's first rounds (old texts follow the fix round's code). RV01-RV23: the independent reviewer's
# mutants of 16 Nov (14:42), ported to the fix round's code with the same meaning; each runs the whole
# m1_bundle_guard_test, as the reviewer's harness did. N01-N36: the fix round's own checks.
ALL_BG = []                 # no selector: every test of m1_bundle_guard_test
MUTANTS = {
    'B01': ('the deny list never refuses', [(GUARD, "        if hit:\n            out.append(f'denied: {why}')",
                                             "        if hit and False:\n            out.append(f'denied: {why}')")],
            BG_T, ['Allowlist'], 'test_the_deny_list_wins'),
    'B02': ("the deny list's name match is case-sensitive",
            [(GUARD, "            hit = fnmatch.fnmatchcase(_norm(parts[-1]), pn)",
              "            hit = fnmatch.fnmatchcase(parts[-1], pat)")],
            BG_T, ['Allowlist'], 'test_the_deny_list_wins'),
    'B03': ('a file with no rule passes', [(GUARD, "        if not rs:\n            why.append('not on the allowlist')",
                                           "        if not rs:\n            pass")],
            BG_T, ['Allowlist', 'Stage'], 'not_on_the_allowlist'),
    'B04': ('a sha256 that is not the pin passes', [(GUARD, "                elif sha != want:",
                                                     "                elif sha != want and False:")],
            BG_T, ['Allowlist'], 'test_every_sha_is_checked'),
    'B05': ('MetaHuman files may go to a judge box',
            [(GUARD, "            if not isinstance(r.roles, frozenset) or not r.roles <= MH_ROLES:",
              "            if not isinstance(r.roles, frozenset):"),
             (GUARD, "                if role not in MH_ROLES:", "                if role not in MH_ROLES and False:")],
            BG_T, ['Allowlist'], 'test_metahuman_files_go_to_server_and_render'),
    'B06': ('any source counts as on D:', [(GUARD, "        if rp == rr or rp.startswith(rr.rstrip('/') + '/'):",
                                            "        if True:")],
            BG_T, ['Allowlist', 'Stage'], 'off_d'),
    'B07': ("a '*' crosses '/'", [(GUARD, "    if len(pp) != len(bp):\n        return False\n    return all(fnmatch."
                                          "fnmatchcase(b, p) for b, p in zip(bp, pp))",
                                   "    return fnmatch.fnmatchcase(box, pattern)")],
            BG_T, ['Allowlist'], 'test_a_star_never_crosses'),
    'B08': ("TS14's refusal is not passed on", [(GUARD, "    if v.get('ok') is not True:",
                                                "    if v.get('ok') is not True and v.get('files') == -1:")],
            BG_T, ['Stage', 'Push'], 'by_sha'),
    'B09': ('check_tree passes an extra file',
            [(GUARD, " " * 20 + "if want is None:\n" + " " * 24 + "probs.append(f'{label(rel)}: not in SHA256SUMS "
                     "(an extra file)')",
              " " * 20 + "if want is None:\n" + " " * 24 + "pass")],
            BG_T, ['Tree', 'BoxSide'], 'extra'),
    'B10': ('check_tree passes a link',
            [(GUARD, " " * 16 + "else:\n" + " " * 20 + "probs.append(f'{label(rel)}: a link or special file')",
              " " * 16 + "else:\n" + " " * 20 + "pass")],
            BG_T, ['Tree'], 'test_extra_missing_changed_link'),
    'V01': ('put sends a file changed after the check', [(BOX, "    if BG.sha_file(local) != sha:",
                                                          "    if BG.sha_file(local) != sha and False:")],
            BG_T, ['Push'], 'test_put_refuses_a_file_changed'),
    'V02': ('put skips vastbox put (and its guard)',
            [(BOX, "    vb('put', local, f'{W}/upload/{name}', '--limit-kbps', LIM)",
              "    vb('ssh', f'cat > {W}/upload/{name}', '--timeout', '60')")],
            BG_T, ['Push', 'Vastbox', 'RealTree'], 'put'),
    'V03': ("stage ignores TS14's refusal of a source",
            [(BOX, "        if not ok:\n            raise SystemExit('stage refused by the licence guard on a source",
              "        if False:\n            raise SystemExit('stage refused by the licence guard on a source")],
            BG_T, ['Stage'], 'by_sha'),
    'V04': ('push sends an upload changed after stage',
            [(BOX, "        if not os.path.isfile(p) or os.path.islink(p) or BG.sha_file(p) != ups[u]:",
              "        if not os.path.isfile(p) or os.path.islink(p):")],
            BG_T, ['Push'], 'changed_after_stage'),
    'V05': ("push ignores TS14's refusal",
            [(BOX, "    if not ok:\n        raise SystemExit('the staged files are refused by the licence guard",
              "    if False:\n        raise SystemExit('the staged files are refused by the licence guard")],
            BG_T, ['Push'], 'sends_nothing'),
    'V06': ('the env manifest may hold a reserved id', [(BOX, "    if n_res or n_not:", "    if n_not and False:")],
            BG_T, ['Stage', 'RealTree'], 'env_manifest'),
    'V07': ("the lash_rule's numbers are not checked",
            [(BOX, "    if got != LASH_RULE or type(got['tau_mm']) is not float or "
                   "type(got['min_card_verts']) is not int:",
              "    if got['lash_rule'] != LASH_RULE['lash_rule']:")],
            BG_T, ['Stage'], 'lash_rule'),
    'V08': ('OWN_STYLES holds a DiffLocks style', [(BOX, "OWN_STYLES = ('afro_4b', 'braids',",
                                                    "OWN_STYLES = ('mid_wavy', 'braids',")],
            BG_T, ['RealTree'], 'test_own_styles'),
    'V09': ('SERVERLIB_DATA names the H3 list', [(BOX, "SERVERLIB_DATA = ('h3_reserve_registration.json',",
                                                  "SERVERLIB_DATA = ('h3_reserve_list.json', "
                                                  "'h3_reserve_registration.json',")],
            BG_T, ['RealTree'], 'serverlib'),
    'V10': ('shell scripts ship in the code archive', [(BOX, "CODE_EXTS = ('.py', '.json')",
                                                        "CODE_EXTS = ('.py', '.json', '.sh')")],
            BG_T, ['RealTree'], 'test_the_real_code_collection'),
    'V11': ("a pin-set that is not the pinned one is read", [(BOX, "    if not os.path.isfile(p) or BG.sha_file(p) != "
                                                                  "want_sha:", "    if not os.path.isfile(p):")],
            BG_T, ['Stage'], 'test_pin_faults'),
    'V12': ('stage runs from an unregistered PREREG',
            [(BOX, "        if PREREG_SHA256 is None or sha_text(prereg_text) != PREREG_SHA256:\n"
                   "            raise SystemExit('the PREREG is not the registered one",
              "        if False:\n            raise SystemExit('the PREREG is not the registered one")],
            BG_T, ['Stage'], 'test_an_unregistered_prereg_refuses_stage'),
    'V13': ('create and push run without a registered PREREG',
            [(BOX, "    if PREREG_SHA256 is None:\n        raise SystemExit('the M1 box v2 PREREG is not registered",
              "    if False:\n        raise SystemExit('the M1 box v2 PREREG is not registered")],
            BG_T, ['Push'], 'test_an_unregistered_prereg_refuses_create_and_push'),
    'V14': ('the four settings files may go to a judge box (they replace P8 Q4\'s presets_meta mutant)',
            [(BOX, "        out += [R(f'mh_settings_{i}', 'mh', p, 'pinset:mh_settings', SERVER_RENDER, "
                   "src_roots=(MH_SETTINGS_DIR,))",
              "        out += [R(f'mh_settings_{i}', 'mh', p, 'pinset:mh_settings', C, src_roots=(MH_SETTINGS_DIR,))")],
            BG_T, ['Parts', 'RealTree'], 'settings'),
    'V15': ("stage ignores TS14's refusal of the archives",
            [(BOX, "        if not ok:\n            raise SystemExit('stage refused by the licence guard: "
                   "nothing may be sent')",
              "        if False:\n            raise SystemExit('stage refused by the licence guard: nothing may be "
              "sent')")],
            BG_T, ['Stage'], 'test_the_licence_guard_runs_on_the_archives_too'),
    'V16': ('the four settings files ship in code.tar from git',
            [(BOX, "        if path in MH_SETTINGS or BG.path_problem(box) or BG.denied(box):",
              "        if BG.path_problem(box) or BG.denied(box):"),
             (BOX, "              unless=tuple(p for p in settings if p.startswith(f'code/{g}/'))) for g in gen]",
              "              unless=()) for g in gen]")],
            BG_T, ['Stage', 'RealTree', 'Parts'], 'test_the_real_code_collection'),
    'P01': ('pinset overwrites a pin-set', [(BOX, "    if os.path.lexists(out):", "    if False:"),
                                            (BOX, "    with open(out, 'x') as f:", "    with open(out, 'w') as f:")],
            BG_T, ['Pinset'], 'test_pinset_refusals'),
    'P02': ('pinset takes a MetaHuman source off D:',
            [(BOX, "        if box.startswith(BG.MH_PREFIX) and not BG.under_roots(src):", "        if False:")],
            BG_T, ['Pinset'], 'test_pinset_refusals'),
    'S01': ("the box-side check ignores check_tree", [(SIDE, "    probs += BG.check_tree(w, sums, TOPS)",
                                                        "    BG.check_tree(w, sums, TOPS)")],
            BG_T, ['BoxSide'], 'test_a_changed_file_or_the_wrong_sums'),
    'S02': ("the box-side check passes TS14's refusal",
            [(SIDE, "    clean = [x for x in r.stdout.splitlines() if x.startswith(CLEAN)]\n"
                    "    if r.returncode != 0 or not clean:",
              "    clean = [x for x in r.stdout.splitlines() if x.startswith('licence guard: ')]\n    if not clean:")],
            BG_T, ['BoxSide'], 'fetched_on_the_box'),
    'S03': ("the box-side check skips serverlib/data's exact list", [(SIDE, "    if names != sorted(SERVERLIB_DATA):",
                                                                       "    if names is None:")],
            BG_T, ['BoxSide'], 'test_a_list_file_in_serverlib_data'),
    'R01': ('m1_box.py runs as a script again', [], BG_T, ['RealTree'], 'test_m1_box_py_refuses'),
    'C02': ("proto's fit note counts one delta too many",
            [('design/primitives/proto/server.py', "notes.append(f'{name}: cleared {len(doc.face_ops)} face deltas",
              "notes.append(f'{name}: cleared {len(doc.face_ops) + 1} face deltas")],
            SC_T, ['Proto', 'Sim2World'], 'test_every_case_reads_its_expected_count'),
    'C03': ("backend's loaded-face note drops one edit", [('scene_server/backend.py', "        n = pre.n_face_edits()\n"
                                                                                       "        face = f'{ref[",
                                                           "        n = max(pre.n_face_edits() - 1, 0)\n        face "
                                                           "= f'{ref[")],
            SC_T, ['Real'], 'test_every_case_reads_its_expected_count'),
    'C04': ("the real fit reply's cleared_deltas is one too many",
            [('scene_server/backend.py', "len(pre.face_ops)))", "len(pre.face_ops) + 1))")],
            SC_T, ['Real'], 'test_every_case_reads_its_expected_count'),
    # ---- the reviewer's mutants, same meaning on the fix round's code
    'RV01': ('deny applies only when no allowlist rule matches (allow wins over deny)',
             [(GUARD, "        why += denied(box, deny)\n        for k in ('src', 'via'):",
               "        for k in ('src', 'via'):"),
              (GUARD, "        rs = matching_rules(rules, box)\n",
               "        rs = matching_rules(rules, box)\n        why += denied(box, deny) if not rs else []\n")],
             BG_T, ALL_BG, 'test_the_deny_list_wins'),
    'RV02': ("deny 'part:' entries matched without case folding",
             [(GUARD, "            hit = any(fnmatch.fnmatchcase(_norm(p), pn) for p in parts)",
               "            hit = any(fnmatch.fnmatchcase(p, pat) for p in parts)")],
             BG_T, ALL_BG, 'test_the_deny_list_wins'),
    'RV03': ("deny 'path:' entries matched without case folding",
             [(GUARD, "            hit = match(pat, box, fold=True)", "            hit = match(pat, box, fold=False)")],
             BG_T, ALL_BG, 'test_the_deny_list_wins'),
    'RV04': ('the rule-role check skipped for code-class rules',
             [(GUARD, "            if role not in r.roles:",
               "            if role not in r.roles and r.cls != 'code':")],
             BG_T, ALL_BG, 'test_a_rule_s_roles_hold_for_every_class'),
    'RV05': ("an mh file's archive (via) is not checked for D:",
             [(GUARD, "                for k in ('src', 'via'):", "                for k in ('src',):")],
             BG_T, ALL_BG, 'off_d'),
    'RV06': ('under_roots does not resolve links (abspath)',
             [(GUARD, "    rp = os.path.realpath(path)", "    rp = os.path.abspath(path)")],
             BG_T, ALL_BG, 'off_d'),
    'RV07': ('under_roots accepts a sibling prefix (/data/chargen_data_x)',
             [(GUARD, "        if rp == rr or rp.startswith(rr.rstrip('/') + '/'):",
               "        if rp == rr or rp.startswith(rr.rstrip('/')):")],
             BG_T, ALL_BG, 'off_d'),
    'RV08': ('a TBD pin reads the pin-set file unpinned when it exists',
             [(BOX, "    if want_sha is None:\n        raise SystemExit(f'part {part}: its pin-set is TBD",
               "    if want_sha is None and not os.path.isfile(os.path.join(d or PINSET_DIR, f'{part}.json')):\n"
               "        raise SystemExit(f'part {part}: its pin-set is TBD"),
              (BOX, "        if not os.path.isfile(p) or BG.sha_file(p) != want_sha:",
               "        if not os.path.isfile(p) or (want_sha is not None and BG.sha_file(p) != want_sha):")],
             BG_T, ALL_BG, 'test_pin_faults'),
    'RV09': ('a TBD part is silently left out of the stage',
             [(BOX, "    rowsets = {p: read_pinset(p, pp.get(p), pinset_dir, profile) for p in parts}",
               "    rowsets = {p: read_pinset(p, pp.get(p), pinset_dir, profile) for p in parts if pp.get(p)}"),
              (BOX, "    src_items = [(rowsets[p][b][0], b) for p in parts for b in sorted(rowsets[p])]",
               "    src_items = [(rowsets[p][b][0], b) for p in rowsets for b in sorted(rowsets[p])]"),
              (BOX, "        for part in parts:\n            rows = rowsets[part]",
               "        for part in rowsets:\n            rows = rowsets[part]")],
             BG_T, ALL_BG, 'test_pin_faults'),
    'RV10': ('TOCTOU: the archive is checked by a separate read, not by hashing the archived bytes',
             [(BOX, "                if hr.h.hexdigest() != sha:", "                if BG.sha_file(src) != sha:")],
             BG_T, ALL_BG, 'test_a_source_changed_while_it_is_archived'),
    'RV11': ('TOCTOU: put sends first and checks the sha after',
             [(BOX, "    if BG.sha_file(local) != sha:\n        raise SystemExit(f'{name} changed after the check: "
                    "nothing more is sent')\n    vb('put', local, f'{W}/upload/{name}', '--limit-kbps', LIM)",
               "    vb('put', local, f'{W}/upload/{name}', '--limit-kbps', LIM)\n    if BG.sha_file(local) != sha:\n"
               "        raise SystemExit(f'{name} changed after the check: nothing more is sent')")],
             BG_T, ALL_BG, 'test_put_refuses'),
    'RV12': ("load_stage skips plan.json's sha",
             [(BOX, "    if BG.sha_file(os.path.join(sd, 'plan.json')) != rec.get('plan_sha256'):", "    if False:")],
             BG_T, ALL_BG, 'test_plan_json_is_the_staged_bytes'),
    'RV13': ('load_stage skips SHA256SUMS == plan',
             [(BOX, "        if f.read() != want_sums:", "        if f.read() != want_sums and False:")],
             BG_T, ALL_BG, 'test_sha256sums_is_the_derived_plan'),
    'RV14': ('load_stage ignores the bundle guard verdict at push',
             [(BOX, "    v = BG.check_plan(derived, rs, ROLE, pins, content=content, deny=deny_of(rec.get('profile')))\n"
                    "    if not v['ok']:",
               "    v = BG.check_plan(derived, rs, ROLE, pins, content=content, deny=deny_of(rec.get('profile')))\n"
               "    if False:")],
             BG_T, ALL_BG, 'test_the_bundle_guard_runs_again_at_push'),
    'RV15': ('TS14 that cannot run (exception) counts as CLEAN',
             [(GUARD, "        return False, f'licence guard: could not run",
               "        return True, f'licence guard: could not run")],
             BG_T, ALL_BG, 'test_licence_verdict_fails_closed'),
    'RV16': ("vb swallows vastbox's exit 5 (TS14 refusal at put)",
             [(BOX, "    if check and r.returncode != 0:\n        raise SystemExit(f'vastbox {args[0]} failed",
               "    if check and r.returncode not in (0, 5):\n        raise SystemExit(f'vastbox {args[0]} failed")],
             BG_T, ALL_BG, 'test_the_real_vb_wrapper'),
    'RV17': ('verify passes whatever the box-side check says',
             [(BOX, "    if out.rstrip('\\n').rsplit('\\n', 1)[-1] != f'@@BOX_CHECK_OK@@ {n} files':",
               "    if False:")],
             BG_T, ALL_BG, 'test_verify_needs'),
    'RV18': ('push: the on-box sha comparison before unpack is dropped',
             [(BOX, "if [ \"$h\" != {h} ]; then rm -f {u}; '", "if false; then rm -f {u}; '")],
             BG_T, ALL_BG, 'test_the_on_box_upload_command'),
    'RV19': ("box side: SHA256SUMS's own sha is not compared",
             [(SIDE, " or os.path.islink(sp) or BG.sha_file(sp) != sums_sha:", " or os.path.islink(sp):")],
             BG_T, ALL_BG, 'test_a_changed_file_or_the_wrong_sums'),
    'RV20': ('check_tree follows links (stat, not lstat)',
             [(GUARD, "                st = os.lstat(full)", "                st = os.stat(full)")],
             BG_T, ALL_BG, 'test_extra_missing_changed_link'),
    'RV21': ('make_pinset takes a denied box path',
             [(BOX, "        if BG.path_problem(box) or not box.startswith(PART_PREFIX[part]) or BG.denied(box):",
               "        if BG.path_problem(box) or not box.startswith(PART_PREFIX[part]):")],
             BG_T, ALL_BG, 'test_pinset_refusals'),
    'RV22': ('stage writes to a stage folder off D:',
             [(BOX, "    if not BG.under_roots(sd):\n        raise SystemExit('the stage folder must be on D:",
               "    if False:\n        raise SystemExit('the stage folder must be on D:")],
             BG_T, ALL_BG, 'test_a_metahuman_source_off_d_is_refused'),
    'RV23': ('a second, never-called upload path over plain ssh (static only; never executed)',
             [(BOX, "def push(stage_dir=None):\n",
               "def _fallback_send(local, name):\n    subprocess.run(['ssh', 'box', f'cat > {W}/upload/{name}'], "
               "stdin=open(local, 'rb'))\n\n\ndef push(stage_dir=None):\n")],
             BG_T, ALL_BG, 'test_m1_box_v2_starts_no_process'),
    # ---- the fix round's own checks
    'N01': ("source_problem ignores the DENY names and parts",
            [(GUARD, "            if kind in ('name', 'part') and any(fnmatch.fnmatchcase(p, _norm(pat)) "
                     "for p in parts):",
              "            if False:")],
            BG_T, ['Sources', 'Pinset', 'Stage'], 'test_the_source_path_is_checked'),
    'N02': ("source_problem skips TS14's private-path helper",
            [(GUARD, "        if r:\n            return f'its source is {r}'",
              "        if r and False:\n            return f'its source is {r}'")],
            BG_T, ['Sources', 'Pinset', 'Stage'], 'test_the_source_path_is_checked'),
    'N03': ('source_problem checks the written path only (a link is not resolved)',
            [(GUARD, "    for real in (False, True):", "    for real in (False,):")],
            BG_T, ['Sources', 'Pinset'], 'test_the_source_path_is_checked'),
    'N04': ('check_plan does not check src and via',
            [(GUARD, "                bad = source_problem(v, lg, deny)\n                if bad:",
              "                bad = source_problem(v, lg, deny)\n                if bad and False:")],
            BG_T, ['Sources'], 'test_check_plan_refuses_a_denied'),
    'N05': ('read_pinset does not check the sources',
            [(BOX, "        bad = BG.source_problem(out[box][0])\n        if bad:",
              "        bad = BG.source_problem(out[box][0])\n        if bad and False:")],
            BG_T, ['Stage'], 'test_a_pinset_row_with_a_denied_or_private_source'),
    'N06': ('make_pinset does not check the sources',
            [(BOX, "        bad = BG.source_problem(src)                 # by name only, before the file is touched\n"
                   "        if bad:",
              "        bad = BG.source_problem(src)                 # by name only, before the file is touched\n"
              "        if bad and False:")],
            BG_T, ['Pinset'], 'test_pinset_refuses_a_denied_or_private_source'),
    'N07': ('stage does not run TS14 on the (src, box) pairs',
            [(BOX, "    if src_items:                                     # TS14 on every source",
              "    if False:                                         # TS14 on every source")],
            BG_T, ['Stage'], 'test_a_source_in_a_licensed_folder'),
    'N08': ('load_stage does not compare the tar members with the derived rows',
            [(BOX, "        if got != {b: s for b, (_, s) in r.items()}:",
              "        if got != {b: s for b, (_, s) in r.items()} and False:")],
            BG_T, ['Push'], 'test_d1'),
    'N09': ('tar_members takes a member that is not a regular file',
            [(BOX, "            if not m.isreg():", "            if False:")],
            BG_T, ['Push'], 'test_tar_members_takes_regular_files_only'),
    'N10': ('load_stage takes uploads beyond the profile\'s',
            [(BOX, "    if not isinstance(ups, dict) or sorted(ups) != sorted(want):",
              "    if not isinstance(ups, dict):")],
            BG_T, ['Push'], 'test_d2'),
    'N11': ('load_stage does not compare the stage\'s PREREG with the registered one',
            [(BOX, "    if PREREG_SHA256 is None or rec.get('prereg_sha256') != PREREG_SHA256:",
              "    if PREREG_SHA256 is None:")],
            BG_T, ['Push'], 'test_d4'),
    'N12': ('load_stage does not hash the PREREG blob at the staged commit',
            [(BOX, "    if sha_text(text) != PREREG_SHA256:\n        raise SystemExit('the PREREG at the staged commit",
              "    if False:\n        raise SystemExit('the PREREG at the staged commit")],
            BG_T, ['Push'], 'test_d4'),
    'N13': ('load_stage skips the self-pin',
            [(BOX, "    self_pin(cid)\n    parts = tuple(rec.get('parts') or ())",
              "    parts = tuple(rec.get('parts') or ())")],
            BG_T, ['Push'], 'test_push_sends_every_staged_file'),
    'N14': ('load_stage skips the run profile',
            [(BOX, "    profile_check(rec.get('profile'), parts)\n    want = ['code.tar']", "    want = ['code.tar']")],
            BG_T, ['Push'], 'test_the_record_s_commit_and_profile'),
    'N15': ('verify ignores the box command\'s exit code',
            [(BOX, "check {W} {want} 2>&1', timeout=3600)", "check {W} {want} 2>&1', timeout=3600, check=False)")],
            BG_T, ['Push'], 'test_verify_needs'),
    'N16': ('verify does not compare the file count',
            [(BOX, "    if out.rstrip('\\n').rsplit('\\n', 1)[-1] != f'@@BOX_CHECK_OK@@ {n} files':",
              "    if not out.rstrip('\\n').rsplit('\\n', 1)[-1].startswith('@@BOX_CHECK_OK@@'):")],
            BG_T, ['Push'], 'test_verify_needs'),
    'N17': ('the self-pin does not need the side script',
            [(BOX, "    if blob_at(cid, SIDE_REL) is None:", "    if False:")],
            BG_T, ['SelfPin'], 'test_the_running_scripts_must_be'),
    'N18': ('the self-pin skips bundle_guard.py',
            [(BOX, "    return ((SELF_REL, os.path.abspath(__file__)), (GUARD_REL, os.path.abspath(BG.__file__)),",
              "    return ((SELF_REL, os.path.abspath(__file__)),")],
            BG_T, ['SelfPin'], 'test_the_running_scripts_must_be'),
    'N19': ('the r3a profile may ship hair', [(BOX, "OPTIONAL_PARTS = {'r3a': (), 'full': ('hair',)}",
                                               "OPTIONAL_PARTS = {'r3a': ('hair',), 'full': ('hair',)}")],
            BG_T, ['Parts'], 'test_the_run_profiles'),
    'N20': ("lib_core's rule covers the eyes files too",
            [(BOX, "                     unless=(f'{SKINS}/**', f'{EYES}/**')))",
              "                     unless=(f'{SKINS}/**',)))")],
            BG_T, ['Parts'], 'test_the_eyes_files'),
    'N21': ('an eyes pin-set without its index is read',
            [(BOX, "        if EYES_INDEX not in out or len(out) < 2:\n"
                   "            raise SystemExit(f'part eyes: the eyes pin-set must hold",
              "        if False:\n            raise SystemExit(f'part eyes: the eyes pin-set must hold")],
            BG_T, ['Parts'], 'test_the_eyes_files'),
    'N22': ('a placed MetaHuman file may come from any D: folder',
            [(GUARD, "            if r.src_roots and not under_roots(e.get('src'), r.src_roots):",
              "            if False:")],
            BG_T, ['Placed', 'Parts'], 'placed_file'),
    'N23': ('the settings SHA256SUMS may list other files',
            [(BOX, "    if sorted(got) != sorted(MH_SETTINGS):", "    if False:")],
            BG_T, ['Parts'], 'test_the_settings_sums_list_exactly'),
    'N24': ('a refused stage leaves its files',
            [(BOX, "        for f in created:\n            if os.path.lexists(f):", "        for f in ():\n"
                   "            if os.path.lexists(f):")],
            BG_T, ['Stage'], 'test_a_judge_role_is_refused'),
    'N26': ("stage reads the working tree's styles2.json, not the staged commit's",
            [(BOX, "    sdoc = styles_doc(None if dry else cid)", "    sdoc = styles_doc()")],
            BG_T, ['Stage'], 'test_styles_come_from_the_staged_commit'),
    'N27': ("push's content checks read the sources, not the archived bytes",
            [(BOX, "    v = BG.check_plan(derived, rs, ROLE, pins, content=content, deny=deny_of(rec.get('profile')))",
              "    v = BG.check_plan(derived, rs, ROLE, pins, deny=deny_of(rec.get('profile')))")],
            BG_T, ['Push'], 'test_push_checks_the_archived_bytes'),
    'N28': ('check_plan ignores the archived bytes it is given',
            [(GUARD, "                    if content is not None:", "                    if False:")],
            BG_T, ['Allowlist'], 'test_content_checks_read_the_archived_bytes'),
    'N29': ("verify's box command keeps stderr apart (the last line may be stdout's)",
            [(BOX, "check {W} {want} 2>&1', timeout=3600)", "check {W} {want}', timeout=3600)")],
            BG_T, ['Push'], 'test_verify_needs'),
    'N30': ('make_pinset writes an mh_settings pin-set',
            [(BOX, "    if part not in PARTS or part == 'mh_settings':", "    if part not in PARTS:")],
            BG_T, ['Pinset'], 'test_pinset_refusals'),
    'N31': ('a real stage takes any parts (no run profile)',
            [(BOX, "    if not dry:\n        profile_check(profile, parts)",
              "    if False:\n        profile_check(profile, parts)")],
            BG_T, ['Stage'], 'test_a_real_stage_needs'),
    'N32': ('load_stage sends a record whose dryrun is not False',
            [(BOX, "    if not isinstance(rec, dict) or rec.get('dryrun') is not False:",
              "    if not isinstance(rec, dict) or rec.get('dryrun') is True:")],
            BG_T, ['Push'], 'test_the_record_s_commit_and_profile'),
    'N33': ('tar_members takes a repeated member name',
            [(BOX, "            if BG.path_problem(m.name) or m.name in got:",
              "            if BG.path_problem(m.name):")],
            BG_T, ['Push'], 'test_a_tar_member_with_other_bytes'),
    'N34': ('stage skips the self-pin',
            [(BOX, "        self_pin(cid)\n    pp = part_pins(prereg_text)",
              "        pass\n    pp = part_pins(prereg_text)")],
            BG_T, ['Stage'], 'test_a_failed_self_pin_stages_nothing'),
    'N35': ('an mh rule placed outside mh/ needs no source folders',
            [(GUARD, "    return (rule.cls == 'mh' and rule.pattern.startswith('code/') and bool(rule.src_roots)",
              "    return (rule.cls == 'mh' and rule.pattern.startswith('code/')")],
            BG_T, ['Placed'], 'test_the_allowlist_takes_a_placed_rule'),
    'N36': ('load_stage takes a commit that is not 40 hex',
            [(BOX, "    if not isinstance(cid, str) or not re.fullmatch(r'[0-9a-f]{40}', cid) or \\\n",
              "    if not isinstance(cid, str) or \\\n")],
            BG_T, ['Push'], 'test_a_commit_that_is_not_40_hex_never_reaches_git'),
    # Fix round 2 (after the reviewer's final check): the reviewer's R24, R26, R46, R48 and R49 (RV24-RV49,
    # same meaning) and F01-F15 for the coordinator's items 2 (runner and measure code), 7 (hard links), 8 (self-pin
    # list) and 9 (the eyes index cross-check).
    'RV24': ('source_problem fails open when TS14\'s helper is missing',
             [(GUARD, "    except Exception as x:                                # no helper: nothing may be read "
                      "(fail closed)\n        return f'TS14\\'s private-path helper could not run "
                      "({type(x).__name__})'",
               "    except Exception as x:                                # no helper: nothing may be read "
               "(fail closed)\n        return None")],
             BG_T, ALL_BG, 'test_a_helper_that_cannot_run_refuses'),
    'RV26': ('source_problem checks the resolved path only (a written private path is stat\'ed)',
             [(GUARD, "    for real in (False, True):", "    for real in (True,):")],
             BG_T, ALL_BG, 'test_a_written_private_path_is_never_resolved'),
    'RV46': ("the settings' SHA256SUMS may be a link",
             [(BOX, "    if not os.path.isfile(p) or os.path.islink(p) or BG.sha_file(p) != want_sha:",
               "    if not os.path.isfile(p) or BG.sha_file(p) != want_sha:")],
             BG_T, ALL_BG, 'test_a_linked_settings_sums_is_refused'),
    'RV48': ('the CLI takes --prereg for a real stage',
             [(BOX, "            if a.arg != 'DRYRUN':\n                raise SystemExit('--prereg is for DRYRUN only",
               "            if False:\n                raise SystemExit('--prereg is for DRYRUN only")],
             BG_T, ALL_BG, 'test_cli_profile_and_prereg'),
    'RV49': ('the CLI ignores --profile',
             [(BOX, "        stage(a.arg or '', parts, prereg_text=text, profile=a.profile)",
               "        stage(a.arg or '', parts, prereg_text=text, profile='r3a')")],
             BG_T, ALL_BG, 'test_cli_profile_and_prereg'),
    'F01': ('code.tar leaves out runner/*.py',
            [(BOX, "           R('runner', 'code', 'code/runner/*.py', 'git', SERVER_RENDER),\n", "")],
            BG_T, ['RealTree', 'Parts'], 'test_code_tar_holds_the_r3a_runner'),
    'F02': ('code.tar leaves out scene_server/measure/*.py',
            [(BOX, "           R('measure', 'code', 'code/scene_server/measure/*.py', 'git', SERVER_RENDER),\n", "")],
            BG_T, ['RealTree', 'Parts'], 'test_code_tar_holds_the_r3a_runner'),
    'F03': ('CODE_ROOTS leaves out runner',
            [(BOX, "CODE_ROOTS = ('scene_server', 'runner', ", "CODE_ROOTS = ('scene_server', ")],
            BG_T, ['RealTree', 'Parts'], 'test_code_tar_holds_the_r3a_runner'),
    'F04': ('the runner code may go to a judge box',
            [(BOX, "           R('runner', 'code', 'code/runner/*.py', 'git', SERVER_RENDER),",
              "           R('runner', 'code', 'code/runner/*.py', 'git', C),")],
            BG_T, ['RealTree', 'Parts'], 'test_code_tar_holds_the_r3a_runner'),
    'F05': ('the measure service may go to a judge box',
            [(BOX, "           R('measure', 'code', 'code/scene_server/measure/*.py', 'git', SERVER_RENDER),",
              "           R('measure', 'code', 'code/scene_server/measure/*.py', 'git', C),")],
            BG_T, ['RealTree', 'Parts'], 'judge'),
    'F06': ("code.tar leaves out the measure service's calibration",
            [(BOX, "           R('measure_calibration', 'code', 'code/scene_server/measure/data/shape_calibration_v1.json',"
                   " 'git',\n             SERVER_RENDER),\n", "")],
            BG_T, ['RealTree', 'Parts'], 'test_code_tar_holds_the_r3a_runner'),
    'F07': ('source_problem takes a hard-linked source',
            [(GUARD, "    if stat.S_ISREG(st.st_mode) and st.st_nlink != 1:",
              "    if stat.S_ISREG(st.st_mode) and st.st_nlink != 1 and False:")],
            BG_T, ['Sources', 'Stage'], 'test_a_hard_linked'),
    'F08': ('build_part_tar archives a source with a second link',
            [(BOX, "                    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:",
              "                    if not stat.S_ISREG(st.st_mode):")],
            BG_T, ['Stage'], 'test_a_hard_linked_pinset_source_is_refused'),
    'F09': ("the self-pin leaves out TS14's licence_guard.py",
            [(BOX, "            (LICENCE_REL, os.path.join(ROOT, LICENCE_REL)), (HDRI_REL, os.path.join(ROOT, HDRI_REL)),",
              "            (HDRI_REL, os.path.join(ROOT, HDRI_REL)),")],
            BG_T, ['SelfPin'], 'test_the_running_scripts_must_be'),
    'F10': ('the self-pin leaves out hdri_rule.py',
            [(BOX, "            (LICENCE_REL, os.path.join(ROOT, LICENCE_REL)), (HDRI_REL, os.path.join(ROOT, HDRI_REL)),",
              "            (LICENCE_REL, os.path.join(ROOT, LICENCE_REL)),")],
            BG_T, ['SelfPin'], 'test_the_running_scripts_must_be'),
    'F11': ('the self-pin leaves out prim/eyes.py',
            [(BOX, "            (EYES_PRIM_REL, os.path.join(ROOT, EYES_PRIM_REL)))", "            )")],
            BG_T, ['SelfPin'], 'test_the_running_scripts_must_be'),
    'F12': ('read_pinset does not cross-check the eyes index (stage and push)',
            [(BOX, "        bad = eyes_index_problem({b: h for b, (_, h) in out.items()}, index)",
              "        bad = None")],
            BG_T, ['Parts', 'Pinset'], 'test_a_stage_and_a_push_cross_check_the_eyes_index'),
    'F13': ('make_pinset does not cross-check the eyes index',
            [(BOX, "        bad = eyes_index_problem(got, index)", "        bad = None")],
            BG_T, ['Parts', 'Pinset'], 'test_an_eyes_pinset_is_exactly_its_index_s_pattern_files'),
    'F14': ("the eyes check takes pattern rows whose sha256 is not the index's",
            [(BOX, "    bad = sum(1 for b in want if got[b] != want[b])", "    bad = 0")],
            BG_T, ['Parts', 'Pinset'], 'eyes'),
    'F15': ('the eyes check takes an index the server does not pin',
            [(BOX, "    if hashlib.sha256(index).hexdigest() != E.INDEX_SHA256:",
              "    if hashlib.sha256(index).hexdigest() != E.INDEX_SHA256 and False:")],
            BG_T, ['Parts', 'Pinset', 'RealTree'], 'eyes'),
    'F16': ('the env check takes an hdri_rule from another folder',
            [(BOX, "        if os.path.realpath(rule.__file__) != os.path.realpath(os.path.join(ROOT, HDRI_REL)):",
              "        if False:")],
            BG_T, ['RealTree'], 'test_an_hdri_rule_from_another_folder_is_refused'),
    # PS1: the env part, rulings (a)-(c), and the linked manifest folder (ruling (C) on 3(d))
    'PS01': ("the env manifest need not be at prim/env.py's pin",
             [(BOX, "        mfst = ep.hmf.parse(data, ep.pe.HDRI_MANIFEST_SHA256, box)",
               "        mfst = ep.hmf.parse(data, ep.hmf.sha256_bytes(data), box)")],
             BG_T, ENV_SELS, 'test_the_env_manifest_is_drawable_only'),
    'PS02': ("the env manifest check asks the rule without the row's md5",
             [(BOX, "    n_not = sum(1 for i in mfst.ids if not rule.drawable(i, md5=mfst.rows[i]['md5'])[0])",
               "    n_not = sum(1 for i in mfst.ids if not rule.drawable(i)[0])")],
             BG_T, ENV_SELS, 'test_the_rule_is_asked_with_each_row_s_md5'),
    'PS03': ('the env subset need not be the one the pinned manifest pins',
             [(BOX, "    if ep.hmf.sha256_bytes(data) != mfst.subset['sha256']:", "    if False:")],
             BG_T, ENV_SELS, 'subset'),
    'PS04': ("the env subset's entries need not be the manifest's rows",
             [(BOX, "    if not isinstance(stats, dict) or sorted(stats) != sorted(want):",
               "    if not isinstance(stats, dict):")],
             BG_T, ENV_SELS, 'test_the_subset_is_exactly_the_pinned_manifest_s_rows'),
    'PS05': ("an env subset entry need not be its row's (entry_sha256)",
             [(BOX, "               r['map_sha256'] and ep.hmf.sha256_bytes(ep.hmf.canonical(stats[k])) == "
                    "r['entry_sha256']", "               r['map_sha256']")],
             BG_T, ENV_SELS, 'test_the_subset_is_exactly_the_pinned_manifest_s_rows'),
    'PS06': ('the env subset rows need not be drawable', [(BOX, "    if k_res or k_not:", "    if False:")],
             BG_T, ENV_SELS, 'subset'),
    'PS07': ("the env subset check asks the rule without the row's md5",
             [(BOX, "    k_not = sum(1 for r in want.values() if not rule.drawable(r['id'], md5=r['md5'])[0])",
               "    k_not = sum(1 for r in want.values() if not rule.drawable(r['id'])[0])")],
             BG_T, ENV_SELS, 'test_the_rule_is_asked_with_each_row_s_md5'),
    'PS08': ('a map of no manifest row passes as the first row',
             [(BOX, "    hid = mfst.by_md5.get(md5)", "    hid = mfst.by_md5.get(md5, mfst.ids[0])")],
             BG_T, ENV_SELS, 'map'),
    'PS09': ("a map's bytes are not checked",
             [(BOX, "    if ep.hmf.sha256_bytes(data) != mfst.rows[hid]['map_sha256']:", "    if False:")],
             BG_T, ENV_SELS, 'map'),
    'PS10': ('a map of a not drawable row passes',
             [(BOX, "    if rule.reserved(hid)[0] or not rule.drawable(hid, md5=md5)[0]:",
               "    if rule.reserved(hid)[0]:")],
             BG_T, ENV_SELS, 'test_a_map_is_a_drawable_row_s_by_name_and_bytes'),
    'PS11': ("the map check asks the rule without the md5",
             [(BOX, "    if rule.reserved(hid)[0] or not rule.drawable(hid, md5=md5)[0]:",
               "    if rule.reserved(hid)[0] or not rule.drawable(hid)[0]:")],
             BG_T, ENV_SELS, 'test_the_rule_is_asked_with_each_row_s_md5'),
    'PS12': ("a map's name need not be P3's form",
             [(BOX, "    if box != f'{ENV_MAPS}/{name}' or not MD5_RE.fullmatch(md5) or ep.hmf.map_name(md5) != name:",
               "    if not MD5_RE.fullmatch(md5):")],
             BG_T, ENV_SELS, 'map'),
    'PS13': ('any file under data/env/maps/ is on the allowlist',
             [(BOX, "R('env_maps', 'data', f'{ENV_MAPS}/*.npy',", "R('env_maps', 'data', f'{ENV_MAPS}/**',")],
             BG_T, ENV_SELS, 'test_the_env_subset_and_maps_are_the_pinned_manifest_s'),
    'PS14': ('the env manifest rule is the old data/env/*.json glob',
             [(BOX, "R('env_manifest', 'data', ENV_MANIFEST,", "R('env_manifest', 'data', 'data/env/*.json',")],
             BG_T, ENV_SELS, 'env'),
    'PS15': ('the env maps go to every box role',
             [(BOX, "f'{ENV_MAPS}/*.npy', 'pinset:env', SERVER_RENDER,", "f'{ENV_MAPS}/*.npy', 'pinset:env', C,")],
             BG_T, ENV_SELS, 'test_the_rules_ship_the_env_part_to_server_and_render_only'),
    'PS16': ('the env subset rule has no check',
             [(BOX, "SERVER_RENDER, check=env_subset_check)", "SERVER_RENDER, check=None)")],
             BG_T, ENV_SELS, 'subset'),
    'PS17': ('the self-pin leaves out prim/env.py',
             [(BOX, "            (ENV_PRIM_REL, os.path.join(ROOT, ENV_PRIM_REL)), (HMF_REL, os.path.join(ROOT, HMF_REL)),",
               "            (HMF_REL, os.path.join(ROOT, HMF_REL)),")],
             BG_T, ['SelfPin'], 'test_the_running_scripts_must_be'),
    'PS18': ('the self-pin leaves out prim/hdri_manifest.py',
             [(BOX, "            (ENV_PRIM_REL, os.path.join(ROOT, ENV_PRIM_REL)), (HMF_REL, os.path.join(ROOT, HMF_REL)),",
               "            (ENV_PRIM_REL, os.path.join(ROOT, ENV_PRIM_REL)),")],
             BG_T, ['SelfPin'], 'test_the_running_scripts_must_be'),
    'PS19': ("the laptop's manifest is read at its own sha256, not prim/env.py's pin",
             [(BOX, "        mfst = ep.hmf.load(os.path.join(ep.pe.HDRI_MANIFEST_DIR, ep.pe.HDRI_MANIFEST_NAME), "
                    "ep.pe.HDRI_MANIFEST_SHA256)",
               "        p_ = os.path.join(ep.pe.HDRI_MANIFEST_DIR, ep.pe.HDRI_MANIFEST_NAME)\n"
               "        mfst = ep.hmf.load(p_, ep.hmf.sha256_file(p_))")],
             BG_T, ENV_SELS, 'test_the_env_checks_need_the_laptop_s_pinned_manifest'),
    'PS20': ("env_prims takes the prim modules already imported, not this tree's files by path",
             [(BOX, "        ENV_PRIMS = types.SimpleNamespace(pe=mods[0], hmf=mods[1])",
               "        from prim import env as pe_, hdri_manifest as hmf_\n"
               "        ENV_PRIMS = types.SimpleNamespace(pe=pe_, hmf=hmf_)")],
             BG_T, ['RealTree'], 'test_the_env_part_s_names_and_prims_are_this_tree_s'),
    'PS21': ("backend.load_hdri_manifest skips the subset's and the maps' check",
             [(BACKEND, "    HMF.check_subset(mfst, folder, maps=maps)", "    pass")],
             LINK_T, ['LinkedFolder'], 'test_a_link_to_a_wrong_folder_fails_closed'),
    'PS22': ('the worker takes a second manifest folder in one process',
             [(WORKER, "        if P.get('manifest_dir', folder) != folder:", "        if False:")],
             LINK_T, ['LinkedFolder'], 'test_a_link_re_pointed_after_the_worker_loaded_is_refused'),
    'PS23': ("the worker's load path does not check the maps",
             [(WORKER, "                HMF.check_subset(mfst, folder, maps=True)",
               "                HMF.check_subset(mfst, folder, maps=False)")],
             LINK_T, ['LinkedFolder'], 'test_a_link_to_a_wrong_folder_fails_closed'),
    'PS24': ("the worker holds the folder's path as given, not the link's real path",
             [(WORKER, "        folder = os.path.realpath(self.opts.get('hdri_manifest_dir') or PE.HDRI_MANIFEST_DIR)",
               "        folder = self.opts.get('hdri_manifest_dir') or PE.HDRI_MANIFEST_DIR")],
             LINK_T, ['LinkedFolder'], 'test_the_worker_loads_through_the_link'),
    # PS1: the judge-role tests read the verdict's rows (their 40-row text assertion failed at 179d968 already)
    'PS25': ('MetaHuman files may go to a judge box (at stage)',
             [(GUARD, "            if not isinstance(r.roles, frozenset) or not r.roles <= MH_ROLES:",
               "            if not isinstance(r.roles, frozenset):"),
              (GUARD, "                if role not in MH_ROLES:", "                if role not in MH_ROLES and False:")],
             BG_T, ['Stage.test_a_judge_role_is_refused'], 'test_a_judge_role_is_refused'),
    'PS26': ('MetaHuman files may go to a judge box (at push)',
             [(GUARD, "            if not isinstance(r.roles, frozenset) or not r.roles <= MH_ROLES:",
               "            if not isinstance(r.roles, frozenset):"),
              (GUARD, "                if role not in MH_ROLES:", "                if role not in MH_ROLES and False:")],
             BG_T, ['Push.test_the_bundle_guard_runs_again_at_push'], 'test_the_bundle_guard_runs_again_at_push'),
}
# R01: m1_box.py's first statement after its docstring is the refusal; the mutant deletes it (filled in by run()).
M1_BOX = 'scene_server/tests/m1_box.py'


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def manifest(root):
    out = {}
    for d, dirs, files in os.walk(root):
        if d == root and '.git' in dirs:
            dirs.remove('.git')
        dirs.sort()
        for n in sorted(files):
            p = os.path.join(d, n)
            rel = os.path.relpath(p, root)
            if os.path.islink(p):
                out[rel] = 'link:' + os.readlink(p)
                continue
            with open(p, 'rb') as f:
                out[rel] = sha_bytes(f.read())
    return out


def git(root, *args, check=True):
    r = subprocess.run(['git', '-C', root, *args], capture_output=True, text=True,
                       env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'))
    if check and r.returncode != 0:
        raise SystemExit(f'git {args[0]} in the copy failed: {r.stderr.strip()[:300]}')
    return r.stdout


def own_copy(root):
    """root must be a folder under /var/tmp that is its own git repository (not a worktree of the project)."""
    rr = os.path.realpath(root)
    if not rr.startswith(COPY_PARENT) or not os.path.isdir(os.path.join(rr, '.git')):
        raise SystemExit(f'{root}: not a private copy (a folder under {COPY_PARENT} with its own .git folder)')
    if os.path.realpath(git(rr, 'rev-parse', '--show-toplevel').strip()) != rr or \
            os.path.realpath(os.path.join(rr, git(rr, 'rev-parse', '--git-common-dir').strip())) != \
            os.path.join(rr, '.git'):
        raise SystemExit(f'{root}: its git repository is not its own')
    real_src = os.path.realpath(SRC_ROOT)
    if rr != real_src and (real_src.startswith(rr + '/') or rr.startswith(real_src + '/')):
        raise SystemExit('the copy and this tree must not hold each other')
    return rr


def prepare(dest):
    dest = os.path.realpath(dest)
    if not dest.startswith(COPY_PARENT) or (os.path.exists(dest) and os.listdir(dest)):
        raise SystemExit(f'{dest}: must be a new or empty folder under {COPY_PARENT}')
    os.makedirs(dest, exist_ok=True)
    head = git(SRC_ROOT, 'rev-parse', 'HEAD').strip()
    git(dest, 'init', '-q')
    git(dest, 'fetch', '-q', '--depth', '1', 'file://' + os.path.realpath(SRC_ROOT), head)
    git(dest, 'checkout', '-q', '--detach', head)
    st = git(SRC_ROOT, 'status', '--porcelain=v1', '-z', '--untracked-files=all')
    n = 0
    for rec in st.split('\0'):
        if not rec:
            continue
        code, path = rec[:2], rec[3:]
        if code.strip() not in ('M', '??', 'A'):
            raise SystemExit(f'prepare: a {code!r} change is not copied ({path})')
        src = os.path.join(SRC_ROOT, path)
        if os.path.islink(src) or not os.path.isfile(src):
            raise SystemExit(f'prepare: {path} is not a regular file')
        os.makedirs(os.path.dirname(os.path.join(dest, path)), exist_ok=True)
        with open(src, 'rb') as f, open(os.path.join(dest, path), 'wb') as g:
            g.write(f.read())
        n += 1
    own_copy(dest)
    print(f'@@PREPARED@@ {dest} at {head[:7]} plus {n} changed files')


def failures(text):
    """{'FAIL': [test ids], 'ERROR': [test ids]} of a unittest run's output."""
    out = {'FAIL': [], 'ERROR': []}
    for m in re.finditer(r'^(FAIL|ERROR): (\S+) \(([^)]*)\)', text, re.M):
        out[m.group(1)].append(f'{m.group(3)}.{m.group(2)}')
    return out


def run_tests(root, test, sels, tmp):
    home = os.path.join(tmp, 'home')                  # a temp HOME: no test reaches the real vastbox state
    os.makedirs(home, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith('VASTBOX_')}
    env.update(TMPDIR=tmp, HOME=home, PYTHONDONTWRITEBYTECODE='1', GIT_OPTIONAL_LOCKS='0')
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, '-I', '-B', os.path.join(root, test), *sels], capture_output=True,
                           text=True, errors='replace', timeout=TIMEOUT_S, cwd=root, env=env,
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None, '', round(time.time() - t0, 1)
    return r.returncode, r.stdout + r.stderr, round(time.time() - t0, 1)


PREFLIGHT = r'''
import os, sys
root = os.path.realpath(sys.argv[1])
sys.path.insert(0, os.path.join(root, 'scene_server', 'tests'))
import m1_bundle_guard_test, m1_state_cue_test, bundle_guard
bundle_guard.licence_module()
tmp = os.path.realpath(sys.argv[2])
for k in ('HOME', 'VASTBOX_HOME', 'VASTBOX_STATE', 'VASTBOX_LOG', 'VASTBOX_JOURNAL'):    # before vastbox loads
    if not os.path.realpath(os.environ[k]).startswith(tmp + os.sep):
        sys.exit(f'preflight: {k} is not under the temp folder')
if os.path.isfile(os.path.join(root, 'bench', 'vastbox.py')):       # the box-rental tool; not in this repository
    sys.path.insert(0, os.path.join(root, 'bench'))
    import vastbox
ok = {os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)}
bad = sorted(n for n, m in list(sys.modules.items()) if getattr(m, '__file__', None)
             and not os.path.realpath(m.__file__).startswith(root + os.sep)
             and not any(os.path.realpath(m.__file__).startswith(p + os.sep) for p in ok))
print('@@OUTSIDE@@ ' + ' '.join(bad))
'''


def preflight(root, tmp):
    """Every project module the two tests load (and vastbox, and TS14's guard) is the copy's own: a module loaded
    from another tree would test (or write through) that tree instead."""
    home = os.path.join(tmp, 'preflight_home')
    os.makedirs(home, exist_ok=True)
    vb = os.path.join(home, 'vb')
    env = dict(os.environ, TMPDIR=tmp, HOME=home, VASTBOX_HOME=vb, VASTBOX_STATE=os.path.join(vb, 'state.json'),
               VASTBOX_LOG=os.path.join(vb, 'vb.log'), VASTBOX_JOURNAL=os.path.join(vb, 'journal.jsonl'))
    r = subprocess.run([sys.executable, '-I', '-B', '-c', PREFLIGHT, root, tmp], capture_output=True, text=True,
                       timeout=600, cwd=root, env=env, stdin=subprocess.DEVNULL)
    line = [x for x in r.stdout.splitlines() if x.startswith('@@OUTSIDE@@')]
    if r.returncode != 0 or not line:
        raise SystemExit(f'preflight failed: {(r.stdout + r.stderr)[-1500:]}')
    bad = line[0].split()[1:]
    if bad:
        raise SystemExit(f'preflight: {len(bad)} modules load from outside the copy: {bad[:10]}')
    print('preflight: every loaded project module is the copy\'s own', flush=True)


def m1_box_refusal(root):
    """R01's edit: the `if __name__ == '__main__':` refusal block that follows m1_box.py's docstring."""
    with open(os.path.join(root, M1_BOX)) as f:
        text = f.read()
    m = re.search(r"\nif __name__ == '__main__':\n(?:    .*\n)+", text)
    if not m:
        raise SystemExit("R01: m1_box.py has no __main__ refusal block")
    return [(M1_BOX, m.group(0), '\n')]


def run(root, out_path, only=()):
    root = own_copy(root)
    tmp = os.path.join(os.path.dirname(root), 'mut_tmp')
    os.makedirs(tmp, exist_ok=True)
    muts = {k: v for k, v in MUTANTS.items() if not only or k in only}
    base = manifest(root)
    preflight(root, tmp)
    rows, plain = [], {}
    for mid, (why, edits, test, sels, expect) in muts.items():                   # the unmutated tests first
        key = (test, tuple(sels))
        if key not in plain:
            rc, text, sec = run_tests(root, test, sels, tmp)
            plain[key] = rc
            print(f'plain {os.path.basename(test)} {",".join(sels)}: rc {rc} ({sec} s)', flush=True)
            if rc != 0:
                print(text[-3000:])
                raise SystemExit('the unmutated tests do not pass: no mutant is run')
    if manifest(root) != base:
        raise SystemExit('the plain runs changed the copy: stopped')
    for mid, (why, edits, test, sels, expect) in muts.items():
        if mid == 'R01':
            edits = m1_box_refusal(root)
        orig = {}
        for f, old, new in edits:
            p = os.path.join(root, f)
            if f not in orig:
                with open(p, 'rb') as fh:
                    orig[f] = fh.read()
            with open(p, encoding='utf-8') as fh:
                text = fh.read()
            if text.count(old) != 1:
                for g, b in orig.items():
                    with open(os.path.join(root, g), 'wb') as fh:
                        fh.write(b)
                raise SystemExit(f'{mid}: the old text occurs {text.count(old)} times in {f} (must be once)')
            with open(p, 'w', encoding='utf-8') as fh:
                fh.write(text.replace(old, new))
        try:
            rc, out, sec = run_tests(root, test, sels, tmp)
        finally:
            for f, b in orig.items():
                with open(os.path.join(root, f), 'wb') as fh:
                    fh.write(b)
        for f, b in orig.items():
            with open(os.path.join(root, f), 'rb') as fh:
                if sha_bytes(fh.read()) != sha_bytes(b):
                    raise SystemExit(f'{mid}: {f} was not restored byte-exact: stopped')
        if manifest(root) != base:
            raise SystemExit(f'{mid}: the copy differs from its manifest after the run (a leftover file?): stopped')
        fl = failures(out)
        if rc is None:
            reason = 'timeout'
        elif rc == 0:
            reason = 'survived'
        elif any(expect in t for t in fl['FAIL']):
            reason = 'assertion'
        elif fl['FAIL']:
            reason = 'assertion (other test)'
        else:
            reason = 'error only'
        rows.append({'id': mid, 'why': why, 'files': sorted({f for f, _, _ in edits}), 'test': os.path.basename(test),
                     'selectors': sels, 'reason': reason, 'failed': fl['FAIL'][:6], 'errors': fl['ERROR'][:6],
                     'seconds': sec})
        print(f'{mid} {reason:24s} {sec:7.1f} s  {why}', flush=True)
    counts = {}
    for r in rows:
        counts[r['reason']] = counts.get(r['reason'], 0) + 1
    rec = {'what': 'P8 mutants', 'copy_head': git(root, 'rev-parse', 'HEAD').strip(), 'mutants': len(rows),
           'by_reason': counts, 'rows': rows, 'finished': time.strftime('%Y-%m-%d %H:%M:%S %Z')}
    with open(out_path, 'w') as f:
        json.dump(rec, f, indent=1)
    print('@@MUTANTS@@', json.dumps(counts))
    return 0 if counts.get('assertion', 0) == len(rows) else 1


def main(argv):
    ap = argparse.ArgumentParser(prog='m1_p8_mutate.py')
    ap.add_argument('what', choices=('prepare', 'run'))
    ap.add_argument('copy')
    ap.add_argument('--out')
    ap.add_argument('--only', default='')
    a = ap.parse_args(argv[1:])
    if a.what == 'prepare':
        prepare(a.copy)
        return 0
    if not a.out:
        raise SystemExit('run needs --out')
    return run(a.copy, a.out, tuple(x for x in a.only.split(',') if x))


if __name__ == '__main__':
    sys.exit(main(sys.argv))
