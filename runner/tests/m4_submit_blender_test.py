"""P25's heavy test (opt-in): the kept rebuild pair and the final step on real scene workers.

Two real episodes on the laptop template (topo:L2_1048) through runner/scene_proc.py (by p25_heavy_entry.py: the
episode's backend builds the topo face plus P3's env part), in mode 'dev', on the PRODUCTION eval shot at its pin
(serverlib/data/r3a_eval_shot.json, r3a_pins.EVAL_SHOT_R3A_SHA256: the pinned eval HDRI picked from P3's drawable
manifest by its flags; never named, printed or viewed), its env rows run unstripped on both pairs (review SHOULD 2):
  - both start from the episode's start document (P3's studio rig: with env built a document needs a world),
    written by P24c's own start cell (scene_proc.apply_start, run by p25_heavy_entry at the trusted op's place: before
    the setup and the agent; the op itself needs mode 'r3a', an mh character and R2g-a's tree, none of them on this
    laptop) and handed to the episode's Holder as the op's branch in scene_proc.attach does; the kept rebuild replays
    it before the model's document (the start-rows ruling). The runner side records the matching start
    record (P24c's session fields, as RealSession.start_face sets them), which the final step checks against the
    start document and the pair's replay;
  - small: submit at once; the final step re-checks the pair against the live server, renders the eval-shot front at
    P1 (384 x 512) on the kept pair, and the pair's worker is gone after finish;
  - full: start from face.start_from (dev; the r3a fence is mode 'r3a''s), submit without an edit. The target is a
    one-row block opened by P26a's real TargetTable (runner/r3a_target_table.py): P26a's checkpoint face dev30600
    (its state file's bytes copied verbatim into the test's block folder, never parsed or printed here; its face and
    recipe sha256 from the checkpoint manifest) with one synthetic reference (a flat 384 x 512 PNG made here,
    stripped once, published verbatim). The row is found by the published reference's sha256 and checked against
    the spec meta's face and recipe sha256; the target is built in generator mode on the pair's worker with an
    R3aFaceAuthority holding that one face (dev: ungated, screening), its env reset and the eval shot applied,
    rendered first, and the candidate replays its shot record. e_start and e_final are finite, positive and
    bit-equal (no edit: the rebuilt face is the start face), so the metric's real path (rest64 and the pinned face
    mask, read from its D: file over the whole head) runs end to end; S_look runs through the real measure service
    (measure.compare_colour). No value is printed (MetaHuman-derived numbers: counts only).

Laptop rules: one Blender at a time, -t 2, nice 19, under the heavy slot, a hold under 20 minutes; needs D: (the
pinned HDRI files, P26a's checkpoint draw and the e mask file). Real MetaHuman data goes on D: only (fix round S3, 17
Nov): the checkpoint face's state bytes (the target block) and every session root (the real renders) go to a new
folder under CHARGEN_TEST_TMP, which must lie on D: (real path under /data/, D:'s st_dev: common.d_only_dir; the
test skips without one); the episode process makes every folder there, its session roots and the worker's and
measure service's folders, whose raw/ and stage_out/ hold renders (p25_heavy_entry: P25_HEAVY_SESSION_ROOTS is its
CHARGEN_SESSION_BASE, checked again there). RUNNER_TEST_TMP keeps only the runner's control socket and the synthetic
reference. Opt in with RUNNER_BLENDER=1:

    bash <night>/slot3.sh 1150 bash -c 'cd <worktree> && RUNNER_BLENDER=1 RUNNER_TEST_TMP=/var/tmp/<short> \
        CHARGEN_TEST_TMP=/data/chargen_data/agent_tmp/<a folder> \
        CHARGEN_BLENDER=<a tree's vendor/blender/blender-5.2.3-linux-x64/blender> \
        ~/venvs/chargen-model/bin/python -I -B runner/tests/m4_submit_blender_test.py'

(a worktree has no vendor/ folder: CHARGEN_BLENDER names the main tree's binary, read only).
"""
import io
import json
import math
import os
import shutil
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as T  # noqa: E402

RE, RL, P = T.RE, T.RL, T.P
BLENDER = os.environ.get('RUNNER_BLENDER') == '1'
CK = '/data/chargen_data/agent_tmp/p26a/checkpoint_r3a_dev'       # P26a's checkpoint draw (part 3's smoke)
PERSON = 'dev30600'
ENTRY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p25_heavy_entry.py')
EVAL_SHOT = os.path.join(T.ROOT, 'design', 'primitives', 'serverlib', 'data', 'r3a_eval_shot.json')


def _sproc():
    import importlib.util
    if 'runner_scene_proc' not in sys.modules:
        spec = importlib.util.spec_from_file_location('runner_scene_proc', os.path.join(T.RUNNER, 'scene_proc.py'))
        m = importlib.util.module_from_spec(spec)
        sys.modules['runner_scene_proc'] = m
        spec.loader.exec_module(m)
    return sys.modules['runner_scene_proc']


def data_ok():
    try:
        B = _sproc()._import_scene()[1]
    except Exception:                              # noqa: BLE001 - no scene server here: the test skips
        return False
    return os.path.isfile(os.path.join(B.MH_LIB, 'face_model_presets.npz')) and \
        os.path.isfile(os.path.join(B.E2_OUT, 'controls_anchored.npz')) and \
        os.path.isfile(os.path.join(CK, 'manifest.json'))


def blender_why():
    """The skip reason of BLENDER and data_ok() (the folders' paths only when data_ok() has loaded the scene)."""
    lib, e2 = '$CHARGEN_MH_LIB', '$CHARGEN_E2_OUT'
    if BLENDER:
        try:
            B = _sproc()._import_scene()[1]
            lib, e2 = B.MH_LIB, B.E2_OUT
        except Exception:                          # noqa: BLE001 - no scene server here
            pass
    return ('needs Blender 5.2.3, the MetaHuman data and the checkpoint draw: set RUNNER_BLENDER=1 and '
            f'$CHARGEN_BLENDER (one Blender at a time), with {lib}/face_model_presets.npz, '
            f'{e2}/controls_anchored.npz (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT) and {CK}/manifest.json present')


def checkpoint_person():
    """(state bytes, face_state_sha256, recipe_sha256) of PERSON in P26a's checkpoint draw (its manifest's people
    row; the state file's bytes are checked against its sha, never parsed here)."""
    with open(os.path.join(CK, 'manifest.json'), 'rb') as f:
        mfst = json.loads(f.read())
    row = next(r for r in mfst['people'] if r.get('person_id') == PERSON)
    with open(os.path.join(CK, row['dir'], 'state.json'), 'rb') as f:
        raw = f.read()
    assert RE.sha256(raw) == row['face_state_sha256'], 'the checkpoint state file is not its manifest sha256'
    return raw, row['face_state_sha256'], row['recipe_sha256']


def write_target_block(root, ref_sha):
    """A one-row block folder P26a's TargetTable opens: PERSON's state file, a manifest and target_table.json.
    Returns ((path, sha256), spec meta)."""
    import runner.r3a_target_table as TT
    raw, fs, rs = checkpoint_person()
    os.makedirs(os.path.join(root, PERSON))
    with open(os.path.join(root, PERSON, 'state.json'), 'wb') as f:
        f.write(raw)
    mraw = TT.canon({'block': 'p25_heavy', 'people': [{'person_id': PERSON, 'face_state_sha256': fs,
                                                       'recipe_sha256': rs, 'dir': PERSON}]})
    with open(os.path.join(root, 'manifest.json'), 'wb') as f:
        f.write(mraw)
    row = {'person_id': PERSON, 'face': {'library': TT.LIBRARY, 'face_id': PERSON, 'face_state_sha256': fs},
           'recipe_sha256': rs, 'state_file': {'path': f'{PERSON}/state.json', 'sha256': fs}, 'character': [],
           'env': [], 'refs': [{'ref': 'ref1', 'shot': 'shot1', 'image_sha256': ref_sha, 'view': 'front',
                                'size': [384, 512], 'tier': 'P1',
                                'camera': [{'name': n, 'args': {}} for n in TT.CAMERA_CALLS]}],
           'refs_sha256': TT.refs_sha256([ref_sha])}
    doc = {'version': TT.VERSION, 'block': 'p25_heavy', 'test': TT.TEST, 'licence_tag': 'test-only',
           'draw_manifest_sha256': RE.sha256(mraw), 'adult_table_sha256': 'b' * 64, 'adult_report_sha256': 'c' * 64,
           'code': {'runner/m4_submit_blender_test.py': 'd' * 64}, 'env_note': 'heavy test', 'rows': [row]}
    traw = TT.canon(doc)
    p = os.path.join(root, TT.FILE)
    with open(p, 'wb') as f:
        f.write(traw)
    return (p, RE.sha256(traw)), {'face_state_sha256': fs, 'recipe_sha256': rs}


def synthetic_ref(path):
    """A flat 384 x 512 PNG made here (not an image of anyone), stripped once by pngstrip: published verbatim."""
    from PIL import Image
    sys.path.insert(0, os.path.join(T.ROOT, 'design', 'primitives', 'proto'))
    try:
        import pngstrip
    finally:
        sys.path.pop(0)
    b = io.BytesIO()
    Image.new('RGB', (384, 512), (128, 128, 128)).save(b, 'PNG')
    raw = pngstrip.strip(b.getvalue())
    with open(path, 'wb') as f:
        f.write(raw)
    return RE.sha256(raw)


def start_record(template):
    """The runner's start record for p25_heavy_entry's start (P24c's start cell on Episode.start_calls' rows), made
    here on its own: P24c's session fields as RealSession.start_face sets them (start_ref None: the topo template's
    own face, no library face; the rows' sha256 for this template with env built), so the session's start_record()
    sends {kind, sha256 None, source, rows_sha256} with 'final' (sha256 None: dev only, decision 6)."""
    EP, B = _sproc()._import_scene()[:2]
    import runner.submit as SUB
    calls, _ = EP.start_calls(0, 'p25-heavy', built=B.default_built(EP.parse_template(template)) + ('env',))
    rows = [{'name': n, 'args': dict(kw)} for n, kw in calls]
    assert [r['name'].split('.', 1)[0] for r in rows] == ['env'] * len(rows) and rows, rows   # P3's studio rig only
    return {'start_ref': None, 'start_kind': 'template', 'start_source': 'p25_heavy_entry',
            'start_rows_sha256': SUB.start_rows_sha256(rows)}


class Submit:
    """Submits at once; on its first turn it sets the runner's start record on the session (P24c's fields, which
    start_record() reads), which the final step checks against the start document and the kept pair's replay."""

    def __init__(self, record):
        self.n, self.record = 0, record

    def __call__(self, req, ep):
        self.n += 1
        if self.n == 1:
            for k, v in self.record.items():
                setattr(ep.session, k, v)
            want = {'kind': 'template', 'sha256': None, 'source': 'p25_heavy_entry',
                    'rows_sha256': self.record['start_rows_sha256']}
            assert ep.session.start_record() == want, ep.session.start_record()
        return P.render_calls([{'name': 'submit', 'args': {}}])


@unittest.skipUnless(BLENDER and data_ok(), blender_why())
class TestFinalOnRealWorkers(T.TmpCase):
    def setUp(self):
        super().setUp()
        self.d = T.d_only_dir('p25h-')      # S3: the real renders and the face state's bytes, on D: only
        if self.d is None:
            self.skipTest('needs a folder on the data drive for the real MetaHuman renders: /data must be a mount of '
                          'its own and $CHARGEN_TEST_TMP a folder under it')
        self.addCleanup(shutil.rmtree, self.d, True)

    def plan(self, full=False):
        """(FinalPlan, the full spec's refs and meta or None) on the PRODUCTION eval shot at its pin (review SHOULD 2:
        serverlib/data/r3a_eval_shot.json, r3a_pins.EVAL_SHOT_R3A_SHA256), env rows unstripped."""
        es = (EVAL_SHOT, T.PINS.EVAL_SHOT_R3A_SHA256)
        self.assertIsNotNone(es[1])
        if not full:
            plan = RE.FinalPlan(es)
            self.assertEqual(plan.problems('r3a'), [])                  # the pinned file
            return plan, None
        ref = self.out('ref_front.png')
        tbl, meta = write_target_block(os.path.join(self.d, 'block'), synthetic_ref(ref))
        refs = [{'image_id': 'ref1', 'view': 'front', 'size': [384, 512], 'file': ref}]
        return RE.FinalPlan(es, tbl), (refs, meta)

    def cfg(self):
        roots = os.path.join(self.d, 'sessions')
        os.makedirs(roots, exist_ok=True)
        return RE.RunConfig('p25-heavy', 'scripted', 1, T.TEST_TAG, mode='dev', world_required='real', threads=2,
                            nice=19, base_dir=self.tmp, entry=ENTRY,
                            env=dict(os.environ, P25_HEAVY_SESSION_ROOTS=roots))

    def check_front(self, r):
        from PIL import Image
        ff = r['final_front']
        self.assertEqual(ff['size'], [384, 512])                         # ruling 3: P1
        self.assertEqual(RE.sha256(ff['bytes']), ff['sha256'])
        im = Image.open(io.BytesIO(ff['bytes']))
        self.assertEqual((im.format, list(im.size)), ('JPEG', [384, 512]))
        pw = r['final']['pair_worker']
        self.assertTrue(isinstance(pw, list) and len(pw) == 2)
        self.assertFalse(os.path.exists(f'/proc/{pw[0]}') and RL.proc_start_time(pw[0]) == pw[1],
                         'the pair\'s worker outlived its episode')
        self.assertNotIn(pw, ([r['scene']['worker_pid'], r['scene']['worker_start_time']],
                              [r['scene']['episode_pid'], r['scene']['episode_start_time']]))

    def check_start(self, r, spec):
        """The start cell's rows are the first calls of turn -1 (before the setup's), in order, exactly."""
        EP, B = _sproc()._import_scene()[:2]
        calls, _ = EP.start_calls(0, 'p25-heavy', built=B.default_built(EP.parse_template(spec['template'])) + ('env',))
        n = len(calls)
        self.assertEqual(r['server_calls'][:n], [{'turn': -1, 'name': nm, 'args': dict(kw)} for nm, kw in calls])
        setup = spec.get('setup') or []
        self.assertEqual(r['server_calls'][n:n + len(setup)], [{'turn': -1, 'name': c['name'], 'args': c['args']}
                                                                for c in setup])
        print(f'{spec["kind"]}: the start cell committed ({n} rows, before the setup); the final start check passed',
              flush=True)

    def test_small_then_full(self):
        spec = {'task_id': 'p25-heavy-small', 'kind': 'small', 'family': 'heavy', 'template': 'topo:L2_1048',
                'opening': [{'user': 'Submit.'}], 'max_turns': 3, **T.r3a_extra(24)}
        r = RE.run_episode(spec, self.cfg(), Submit(start_record(spec['template'])), T.tok(),
                           final_plan=self.plan()[0])
        self.assertIsNone(r['error'], r['error'])
        self.check_start(r, spec)
        self.assertEqual((r['world'], r['submitted'], r['same'], r['rebuild_ok']), ('real', True, True, True))
        self.assertEqual((r['final']['status'], r['final']['n_rebuilds']), ('ok', 1))
        self.check_front(r)
        self.assertIsNone(r['reward_priv'])
        print(f'small: final ok; front {r["final_front"]["size"]}; recovered {r["final"]["recovered_renders"]}',
              flush=True)

        plan, (refs, meta) = self.plan(True)
        spec = {'task_id': 'p25-heavy-full', 'kind': 'full', 'family': 'heavy', 'template': 'topo:L2_1048',
                'refs': refs, 'setup': [{'name': 'face.start_from', 'args': {}}],
                'opening': [{'user': 'Submit.'}], 'max_turns': 3, 'meta': meta, **T.r3a_extra(24)}
        r = RE.run_episode(spec, self.cfg(), Submit(start_record(spec['template'])), T.tok(), final_plan=plan)
        self.assertIsNone(r['error'], r['error'])
        self.check_start(r, spec)
        self.assertEqual((r['final']['status'], r['final']['guard']), ('ok', None))
        self.check_front(r)
        rp = r['reward_priv']
        self.assertEqual(rp['start'], {'taken': True, 'why': None})
        fp = rp['final_priv']
        import runner.reward as RW
        self.assertEqual((fp['why'], fp['metric'], fp['look_mode']), ([], RW.METRIC, 'measured'))   # the pinned mask
        e0, e1 = rp['inputs']['e_start'], rp['inputs']['e_final']
        self.assertTrue(isinstance(e0, float) and math.isfinite(e0) and e0 > 0)
        self.assertEqual(e1, e0)                           # no edit: the rebuilt face is the start face, bit for bit
        print('full: final ok; e_start finite and positive; e_final == e_start (bit-equal); values not printed',
              flush=True)
        # S_look through the real measure service (measure.compare_colour on the two eval-shot fronts, ruled 17 Nov
        # 02:0x): counts and booleans only, no de2000 and no S_look value printed (MetaHuman-derived renders).
        s = rp['inputs']['s_look']
        used, dropped, refused = fp['look_regions'], fp['look_target_dropped'], fp['look_cand_refused']
        self.assertTrue(isinstance(s, float) and 0.0 <= s <= 1.0)
        self.assertEqual(sorted(used + dropped), sorted(RW.LOOK_REGIONS))
        self.assertTrue(len(used) >= 1)
        self.assertEqual(refused, [])                      # no edit: the candidate's front reads where the target's
        print(f'full: S_look measured on {len(used)} of {len(RW.LOOK_REGIONS)} regions ({len(dropped)} dropped by the '
              f'target, {len(refused)} refused for the candidate); in [0, 1]; equal to 1: {s == 1.0}; '
              'value not printed', flush=True)


if __name__ == '__main__':
    try:
        unittest.main(verbosity=2)
    finally:
        T.cleanup()
