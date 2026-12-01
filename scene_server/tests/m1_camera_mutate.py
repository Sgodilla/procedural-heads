"""P4's mutation check: each mutant edits one place in a copy of the tree, runs the tests named to kill
it in a fresh Python process, and is counted by reason. Only a test FAILURE (an assertion) is a kill; an ERROR (a
TypeError, a KeyError, an import failure), a skip or a pass is not (the 15 Nov lesson: leftover files and
TypeError-only kills faked kills). The copy is made once; every mutant is applied to the pristine file, run, and
the file is restored and its sha256 checked before the next.

    cd procedural-heads && nice -n 19 <the lfm3-probe venv>/bin/python -I -B scene_server/tests/m1_camera_mutate.py \
        --dest /var/tmp/p4_mut [--only M01,M02] [--json OUT]

Before any mutant, each named test must pass on the unmutated copy (a skipped baseline marks the mutant 'not run').
The authority-side classes run without D: on the stub face authority (m1_camera_common.face; review fix 8), so every
mutant here runs on any machine; P4_STUB_FACE=1 in the environment forces the stub where D: is present. R03-R31 are
the reviewer's survivors and its error-only R23, ported to this tree (R23, R26 and R31 re-sited where
the fix round changed the code they edit). Not a unittest file: m1_run does not collect it.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
T = 'scene_server/tests/'
CAM, SHOT, BACK, WORK = 'scene_server/prim/camera.py', 'scene_server/prim/shot.py', 'scene_server/backend.py', \
    'scene_server/worker.py'
RULE = 'design/primitives/serverlib/hdri_rule.py'
EPI = 'scene_server/episode.py'
PURE, H3 = T + 'm1_camera_pure_test.py', T + 'm1_h3_camera_test.py'

# (id, what it breaks, file, old (exactly once), new, test file, test names)
MUTANTS = [
    ('M01', 'camera_zone reads the list-dependent reserve state (_h3) instead of the registration alone', RULE,
     "    return _zone(_h3_camera(), yaw_deg, pitch_deg, head_yaw_deg, head_pitch_deg, head_roll_deg)",
     "    return _zone(_h3(), yaw_deg, pitch_deg, head_yaw_deg, head_pitch_deg, head_roll_deg)",
     H3, ['CameraZone.test_answers_with_the_list_absent']),
    ('M02', 'the camera band is a literal (50, 60, 10), not the registration\'s', RULE,
     "    return {'band': (float(yaws[0]), float(yaws[1]), float(pm)), 'min_margin': float(mm)}, ''",
     "    return {'band': (50.0, 60.0, 10.0), 'min_margin': float(mm)}, ''",
     H3, ['CameraZone.test_follows_another_registered_band']),
    ('M03', 'builder-written views may sit in the margin', CAM,
     "    if z == 'margin' and mode not in MARGIN_MODES:", "    if z == 'margin' and mode == 'never':",
     PURE, ['Zone.test_zones_by_mode']),
    ('M04', 'a zone function error answers clear (fails open)', CAM,
     "        z, m, _why = zone(yaw, pitch)\n    except Exception as e:",
     "        z, m, _why = zone(yaw, pitch)\n    except Exception as e:\n        return 'clear', None",
     PURE, ['Zone.test_fail_closed']),
    ('M05', 'the white balance clamps against 6500 K whatever the scene\'s reference', CAM,
     "    applied, clamped = wb_rule.clamp_kelvin(float(k), float(ref))",
     "    applied, clamped = wb_rule.clamp_kelvin(float(k), NEUTRAL_K)",
     PURE, ['WhiteBalance.test_parity_with_wb_rule']),
    ('M06', 'the floor policy defaults to clamp (a), not the ruled report (c)', CAM,
     "FLOOR_POLICY = 'report'", "FLOOR_POLICY = 'clamp'", PURE, ['Floor.test_the_ruled_policy_is_report']),
    ('M07', 'the clamp\'s inset is one pixel, not two (Q10)', CAM,
     "    target = float(floor) * (1.0 + INSET_PX / float(height_px))",
     "    target = float(floor) * (1.0 + 1.0 / float(height_px))", PURE, ['Floor.test_clamp']),
    ('M25', 'under report the would-clamp flag is not recorded (silent)', CAM,
     "    would = apply_floor(asked, floor, hdri_shot, height_px, 'clamp')[1]",
     "    would = apply_floor(asked, floor, hdri_shot, height_px, policy)[1]",
     PURE, ['Floor.test_report_is_recorded_not_silent']),
    ('M08', 'S64 counts only 255 as clipped', SHOT,
     "CLIP_LEVEL = 254", "CLIP_LEVEL = 255", PURE, ['Clip.test_threshold_is_254']),
    ('M09', 'the eps seed keeps the env part\'s upstream (face) key', CAM,
     "    return {k: v for k, v in (env_spec or {}).items() if k not in ('part', 'up', 'key')}",
     "    return {k: v for k, v in (env_spec or {}).items() if k not in ('part', 'key')}",
     PURE, ['Keys.test_eps_seed']),
    ('M10', 'replay treats None as a wildcard', CAM,
     "    return [k for k in REPLAY_KEYS if record.get(k) != env_now.get(k)]",
     "    return [k for k in REPLAY_KEYS if None not in (record.get(k), env_now.get(k)) and "
     "record.get(k) != env_now.get(k)]",
     PURE, ['EnvBlock.test_replay_problems_none_is_a_value']),
    ('M11', 'the env block maps hdri_files_hash from the md5', CAM,
     "hdri_files_hash=w['files_hash']", "hdri_files_hash=w['md5']", PURE, ['EnvBlock.test_hdri']),
    ('M12', 'a match (or replay) render is metered again on the agent\'s head', SHOT,
     "    if replay is not None:\n        return {'ev': float(replay['ev'])",
     "    if replay is not None and False:\n        return {'ev': float(replay['ev'])",
     PURE, ['MatchPure.test_ev_is_never_metered_for_a_match']),
    ('M13', 'one camera field (shift) is not set back from the record', SHOT,
     "    cd.shift_x, cd.shift_y = cam_rec['shift']\n", "",
     PURE, ['MatchPure.test_the_camera_round_trip_sets_every_field']),
    ('M14', 'one env field (rotation_deg) is not copied into the match record', BACK,
     "            {k: copy.deepcopy(rec[k]) for k in PC.env_keys(rec)}",
     "            {k: copy.deepcopy(rec[k]) for k in PC.env_keys(rec) if k != 'rotation_deg'}",
     PURE, ['Match.test_records_equal_the_reference_groups_field_by_field']),
    ('M15', 'a match render sets the agent\'s held frame (camera state) from the reference', BACK,
     "        first = next((x for x, v in zip(out, views) if x.get('resolved') and not v.startswith('match:')), None)",
     "        first = next((x for x in out), None)",
     PURE, ['Match.test_a_first_render_that_is_a_match_holds_nothing']),
    ('M16', 'a render id is accepted as a reference', BACK,
     "        ref = {r.get('image_id'): r for r in self._refs}.get(ref_id) if isinstance(ref_id, str) else None",
     "        ref = dict(self.server.images, **{r.get('image_id'): r for r in self._refs}).get(ref_id) "
     "if isinstance(ref_id, str) else None",
     PURE, ['Match.test_a_render_id_is_not_a_reference']),
    ('M17', 'a refusal prints the reference\'s env_spec', BACK,
     "            raise R(f'render: the shot record of reference {rid} does not agree with itself, so match:{rid} '",
     "            raise R(f'render: the shot record of reference {rid} ({rec[\"env_spec\"]}) does not agree with "
     "itself, so match:{rid} '",
     PURE, ['NoLeak.test_agent_texts_hold_no_env_or_ev_value']),
    ('M24', 'a match render notes the reference\'s EV to the agent', BACK,
     "                shot.update(view=v, ref_id=v[6:], matched=True)",
     "                shot.update(view=v, ref_id=v[6:], matched=True)\n"
     "                server._note(f'{v} rendered at ev {shot[\"ev\"]:g}') if server is not None else None",
     PURE, ['NoLeak.test_agent_texts_hold_no_env_or_ev_value']),
    ('M18', 'the worker does not rebuild the document\'s env after a match render', WORK,
     "        finally:\n            if swap:\n                self.build_env_as(own)",
     "        finally:\n            if swap and False:\n                self.build_env_as(own)",
     PURE, ['MatchWorker.test_swap_and_restore']),
    ('M19', 'a failed env restore leaves the env part OK (the guard would render the wrong env)', WORK,
     "                    self.cache.fail('env')\n", "                    pass\n",
     PURE, ['MatchWorker.test_a_failed_restore_leaves_env_unknown']),
    ('M20', 'S56: the held frame is never sent back (every render re-frames)', BACK,
     "        held = h['frame'] if h is not None and h['key'] == PC.held_key(cs, env) else None",
     "        held = None", PURE, ['Held.test_held_through_a_face_edit']),
    ('M21', 'the post-render direction check is skipped (only the band is checked)', BACK,
     "            if not PC.same_dir(got, (d['yaw'], d['pitch'])) or z not in ('clear', 'margin') or \\\n",
     "            if z not in ('clear', 'margin') or \\\n",
     H3, ['RenderViews.test_a_worker_that_places_another_direction_is_caught']),
    ('M22', 'the env_spec cheap equality skips the md5 pair', CAM,
     "SPEC_RECORD_PAIRS = (('md5', 'hdri_md5'), ", "SPEC_RECORD_PAIRS = (",
     PURE, ['EnvSpec.test_cheap_equality']),
    ('M23', 'digests() keeps the camera part (Q6)', BACK,
     "SHOT_PARTS = ('env', 'camera')", "SHOT_PARTS = ('env',)", PURE, ['Digests.test_shot_parts_left_out']),
    # ---- the fix round (review of 16 Nov 11:19): MUST 1 (the manifest gate), SHOULD 6 (modes), NITs 9, 12, 17
    ('M26', 'MUST 1: the match HDRI gate is drawable() again (refuses every HDRI reference on a box)', BACK,
     "                ok = PC.manifest_problems(getattr(self, 'hdri_manifest', None), w, rec) == []",
     "                import hdri_rule\n                ok = hdri_rule.drawable(w.get('hdri_id'), md5=w.get('md5'))[0] is True",
     PURE, ['Match.test_the_hdri_gate_is_the_manifest_on_a_box']),
    ('M27', "MUST 1: the gate skips the row's md5", CAM,
     "        bad.append('md5')\n", "        pass\n",
     PURE, ['Match.test_another_mh_env_commit_or_an_undrawable_hdri_refuses']),
    ('M28', "MUST 1: the gate skips the manifest's sha256", CAM,
     "        bad.append('manifest_sha256')\n", "        pass\n",
     PURE, ['Match.test_another_mh_env_commit_or_an_undrawable_hdri_refuses']),
    ('M29', 'MUST 1: no manifest (env not built) passes the gate', CAM,
     "    if manifest is None:\n        return ['manifest']", "    if manifest is None:\n        return []",
     PURE, ['Match.test_another_mh_env_commit_or_an_undrawable_hdri_refuses']),
    ('M30', 'MUST 1: an id that is not a manifest row passes the gate', CAM,
     "    if not isinstance(row, dict):\n        return ['row']", "    if not isinstance(row, dict):\n        return []",
     PURE, ['Match.test_another_mh_env_commit_or_an_undrawable_hdri_refuses']),
    ('M31', 'SHOULD 6: an unknown mode may sit in the margin (only generator refuses)', CAM,
     "    if z == 'margin' and mode not in MARGIN_MODES:", "    if z == 'margin' and mode == 'generator':",
     PURE, ['Zone.test_zones_by_mode']),
    ('M32', 'SHOULD 6: BlenderBackend takes any mode', BACK,
     "        if mode not in PC.MODES:", "        if False:",
     PURE, ['Zone.test_the_backend_refuses_an_unknown_mode']),
    ('M33', 'NIT 9: an unknown post-render zone is not refused', BACK,
     "or z not in ('clear', 'margin') or \\\n", "or z == 'band' or \\\n",
     PURE, ['PostRender.test_an_unknown_zone_is_refused']),
    ('M34', 'NIT 17: doc.undo / doc.restore leave a pending replay', BACK,
     "                        self.replay = None        # P4 (review NIT 17)", "                        pass  #",
     PURE, ['Replay.test_undo_and_restore_end_a_replay']),
    ('M35', "NIT 12: a placement keeps a replay's rotation_mode", SHOT,
     "    if cam is not None and cam.rotation_mode != 'XYZ':\n        cam.rotation_mode = 'XYZ'\n", "",
     PURE, ['MatchPure.test_placing_resets_the_rotation_mode']),
    ('M36', 'fix 3: the match verify step skips blender_temperature_k and blender_tint', CAM,
     "'colour_model', 'blender_temperature_k', 'blender_tint', 'env_spec', 'env_spec_sha256', 'ev',",
     "'colour_model', 'env_spec', 'env_spec_sha256', 'ev',",
     PURE, ['Match.test_every_verified_field_is_checked']),
    ('M37', "P3 note 1: the worker builds (and records) the env part spec with its meta keys", WORK,
     "                self.scene.build_env_as({k: v for k, v in spec.items() if k not in SPEC_META})",
     "                self.scene.build_env_as(dict(spec))",
     PURE, ['MatchWorker.test_an_equal_spec_never_reuses_another_faces_env']),
    ('M38', "P3 question: a match with an equal spec reuses the env of the face it was first built for", WORK,
     "        own = self.env_spec\n        swap = match is not None and match['env_spec'] != own\n",
     "        own = self.env_spec\n        swap = match is not None and match['env_spec'] != own\n"
     "        if match is not None and getattr(self, '_p4_env_face', None) is None:\n"
     "            self._p4_env_face = getattr(self, 'env_face', None)\n"
     "        if match is not None and not swap and self._p4_env_face is not None:\n"
     "            self.env_face = self._p4_env_face\n",
     PURE, ['MatchWorker.test_an_equal_spec_never_reuses_another_faces_env']),
    # ---- the final rebase (onto 4884614): the reviewer's last survivors S16 and S10 (NITs 1 and 2), the camera
    # built on every template (main's built=None default names no camera)
    ('M39', "MODES gains a mode no one ruled (the reviewer's S16)", CAM,
     "MODES = ('agent', 'generator', 'rebuild')", "MODES = ('agent', 'generator', 'rebuild', 'oracle')",
     PURE, ['Zone.test_the_backend_refuses_an_unknown_mode']),
    ('M40', "the manifest gate passes a row without an md5 when the record has none either (the reviewer's S10)", CAM,
     "    if row.get('md5') is None or row.get('md5') != world.get('md5')",
     "    if row.get('md5') != world.get('md5')",
     PURE, ['Match.test_another_mh_env_commit_or_an_undrawable_hdri_refuses']),
    ('M41', "camera calls are refused unless `built` names the camera (the episode's backend: built=None)", BACK,
     "        if ns not in self.built and ns not in ALWAYS_BUILT:", "        if ns not in self.built:",
     PURE, ['Calls.test_the_camera_is_built_with_any_built']),
    # the final check's survivors F10 and F11 (NIT 3), ported: the episode's two generator control ops
    ('M42', "Episode.control loses the shot_record op (the final check's F10)", EPI,
     "        if op == 'shot_record':\n            return self.backend.replay_shot(msg.get('record'))\n", "",
     PURE, ['Replay.test_episode_control_ops_reach_their_handlers']),
    ('M43', "Episode.control loses P5's set_eye_occlusion op (the final check's F11)", EPI,
     "        if op == 'set_eye_occlusion':\n"
     "            return self.set_eye_occlusion({k: msg[k] for k in msg if k not in ('op', 'id')})\n", "",
     PURE, ['Replay.test_episode_control_ops_reach_their_handlers']),
    # ---- the reviewer's survivors and its error-only mutant, ported
    ('R03', 'shot_key leaves out the white balance', CAM,
     "canon({'view_dir': d, 'camera': camera, 'light': light, 'wb': wb, 'ev': ev})",
     "canon({'view_dir': d, 'camera': camera, 'light': light, 'ev': ev})",
     PURE, ['Keys.test_a_white_balance_change_changes_the_shot_key']),
    ('R18', 'same_dir compares yaw without the +-180 wrap', CAM,
     "    return abs(norm_yaw(a[0] - b[0])) <= tol and abs(a[1] - b[1]) <= tol",
     "    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol",
     PURE, ['Rows.test_same_dir_wraps_at_180']),
    ('R21', "the worker's held-frame check accepts floors missing views", WORK,
     "            and sorted(fl) == sorted(VIEW_YAW)\n", "\n",
     PURE, ['MatchWorker.test_a_held_frame_needs_every_views_floors']),
    ('R23', 'the match HDRI gate fails open when it raises (re-sited on the manifest gate)', BACK,
     "            except Exception:                           # noqa: BLE001  (fail closed)\n                ok = False",
     "            except Exception:                           # noqa: BLE001  (fail closed)\n                ok = True",
     PURE, ['Match.test_another_mh_env_commit_or_an_undrawable_hdri_refuses']),
    ('R26', 'the post-render check lets a margin direction through in generator mode (re-sited)', BACK,
     "(z == 'margin' and self.mode not in PC.MARGIN_MODES)", "(False)",
     PURE, ['PostRender.test_a_margin_direction_after_the_render']),
    ('R31', 'the match verify step skips the light group (re-sited on the widened MATCH_VERIFY)', CAM,
     "MATCH_VERIFY = ('view_dir', 'camera', 'camera10', 'held', 'shot_key', 'light', 'wb',",
     "MATCH_VERIFY = ('view_dir', 'camera', 'camera10', 'held', 'shot_key', 'wb',",
     PURE, ['Match.test_every_verified_field_is_checked']),
]

SUMMARY = re.compile(r'^(OK|FAILED)(?: \((.*)\))?$', re.M)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def copy_tree(dest):
    """The worktree once, without git, caches or vendor (the tests here need none)."""
    root = os.path.join(dest, 'chargen')
    if os.path.isdir(root):
        shutil.rmtree(root)
    shutil.copytree(REPO, root, symlinks=True,
                    ignore=shutil.ignore_patterns('.git', '__pycache__', '*.pyc', 'vendor', 'node_modules'))
    return root


def run(root, test_file, names, tmp, timeout):
    env = {k: v for k, v in os.environ.items() if k not in ('M0_BLENDER',)}
    env['TMPDIR'] = tmp
    t = time.time()
    p = subprocess.run([PY, '-I', '-B', test_file] + names, cwd=root, env=env, capture_output=True, text=True,
                       timeout=timeout)
    out = p.stdout + p.stderr
    m = SUMMARY.findall(out)
    status, detail = (m[-1] if m else ('NONE', ''))
    counts = dict((k.strip(), int(v)) for k, v in (x.split('=') for x in detail.split(', ') if '=' in x))
    ran = re.findall(r'^Ran (\d+) tests?', out, re.M)
    return {'status': status, 'failures': counts.get('failures', 0), 'errors': counts.get('errors', 0),
            'skipped': counts.get('skipped', 0), 'ran': int(ran[-1]) if ran else 0, 'rc': p.returncode,
            'seconds': round(time.time() - t, 2),
            'fail_lines': [ln for ln in out.splitlines() if ln.startswith(('FAIL:', 'ERROR:', 'AssertionError',
                                                                              'Traceback'))][:6]}


def reason(r):
    if r['status'] == 'OK':
        return 'skipped' if r['ran'] and r['skipped'] == r['ran'] else 'survived'
    if r['failures'] > 0 and r['errors'] == 0:
        return 'killed: assertion'
    if r['errors'] > 0 and r['failures'] == 0:
        return 'error only (not a kill)'
    if r['failures'] > 0:
        return 'killed: assertion (with errors)'
    return 'no result (not a kill)'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', required=True)
    ap.add_argument('--only', default='')
    ap.add_argument('--json', default=None)
    ap.add_argument('--timeout', type=float, default=600.0)
    a = ap.parse_args(argv)
    only = set(x for x in a.only.split(',') if x)
    os.makedirs(a.dest, exist_ok=True)
    tmp = os.path.join(a.dest, 'tmp')
    os.makedirs(tmp, exist_ok=True)
    root = copy_tree(a.dest)
    rows = []
    for mid, what, rel, old, new, test_file, names in MUTANTS:
        if only and mid not in only:
            continue
        path = os.path.join(root, rel)
        with open(path, encoding='utf-8') as f:
            text = f.read()
        before = sha(path)
        row = {'id': mid, 'what': what, 'file': rel, 'tests': names}
        if text.count(old) != 1:
            row.update(result='mutation site not found once (not run)', count=text.count(old))
            rows.append(row)
            print(mid, row['result'], flush=True)
            continue
        base = run(root, test_file, names, tmp, a.timeout)
        if base['status'] != 'OK' or base['skipped'] == base['ran']:
            row.update(result='baseline ' + ('skipped (not run)' if base['status'] == 'OK' else 'failed (not run)'),
                       baseline=base)
            rows.append(row)
            print(mid, row['result'], flush=True)
            continue
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text.replace(old, new))
            r = run(root, test_file, names, tmp, a.timeout)
        finally:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
        if sha(path) != before:
            raise SystemExit(f'{mid}: the restored file is not the original (stop)')
        row.update(result=reason(r), run=r, baseline_s=base['seconds'])
        rows.append(row)
        print(mid, row['result'], f"({r['failures']} failures, {r['errors']} errors, {r['seconds']} s)", flush=True)
    kills = sum(1 for r in rows if r['result'].startswith('killed'))
    out = {'mutants': rows, 'killed_by_assertion': kills, 'run': sum(1 for r in rows if 'run' in r),
           'not_run': [r['id'] for r in rows if 'run' not in r]}
    print(json.dumps({k: out[k] for k in ('killed_by_assertion', 'run', 'not_run')}), flush=True)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(out, f, indent=1)
    shutil.rmtree(root, ignore_errors=True)
    return 0 if all(r['result'].startswith('killed') for r in rows if 'run' in r) else 1


if __name__ == '__main__':
    sys.exit(main())
