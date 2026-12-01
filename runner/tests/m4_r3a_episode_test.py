"""P24c's acceptance tests: an R3a episode's gate before use, its trusted start, its refusals and its template.

Plain Python on the laptop (no Blender). The episode runs go through the fake episode process (fake_scene_proc.py: the
real control protocol, scene_proc.attach in mode 'r3a', a Sim2 world; 'claim_real' lets an r3a run config pass the
world rule there). The scene_proc start-up checks run in fresh processes. TData reads P26a's pooled-mean state on D:
(read-only) and writes its gate stand-ins on D: scratch (no face state on ext4).

    cd procedural-heads && RUNNER_TEST_TMP=/var/tmp/... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_episode_test.py [-k NAME]

Acceptance sheet (the P24c brief's items):
  C1 item 1      RunConfig: two gates of four fields each and the start face, required in r3a, refused in dev; every
                 r3a_prebegin refusal happens before any episode process (no link is made, no folder is left)
  C2 item 2      image_sha256 always passed: the person check gets the references' JPEG q90 sha256s (the bytes the model
                 sees), the pool check an explicit []
  C3 items 3, 8  r3a_pins loads r3a_markers by path (no numpy, facelib or scene_server); missing markers refuse
  C4 items 5, 6  face.start_from and face.fit_measured are refused in r3a with fixed texts and counted
  C5 item 7      the trusted op r3a_start_face (unit refusals; end to end at turn -1 before the setup; the agent cannot
                 call it); the gated references are the ones served; the shot record reaches no message or result
  C6 item 10     the template rule, in the runner and in scene_proc's start-up (no --r3a, a bad template, a pool gate
                 that says no, --r3a in dev)
  C7             backend_shape_problems: [] on the real backend; planted changes are named
  C8    the trusted start is the whole R3a start: the face, then the start rows as one trusted cell before the
                 model's first turn (TestStartOp, TestEpisode). A full task's rows are scene_server's
                 start_calls(start_seed, task_id, calls, built)'s draws, calls the spec's setup rows (spec key
                 start_seed, an int in 0..2^64-1, full specs only);
                 a small task's rows are its person's released state (r3a_target's character, env and camera rows, read
                 from the block folder by the runner, checked against their rows_sha256 in scene_proc). Turn -1 logs
                 the r3a_start_face row, the start rows exactly, then the spec's setup rows; the record's start_face
                 carries source and rows_sha256
  C9    built: the episode process builds backend.R3A_BUILT (env built) and the runner checks rinfo's built
                 against its r3a_built; r3a refuses the topo template (counted R3a is mh-only; topo stays for dev and
                 tests)
  R-1   TestLabelFree: start_calls with R3A_BUILT, run cold under scene_proc's label guard and a full audit of
                 every open, opens no label file (positive control: a label path opened under the guard counts)
  Review each reference's image screened as that reference; verbatim refs with nothing after IEND or
                 after the zlib stream; no BLAS pins left in the runner's environment; the label guard on path objects
                 and relative paths
  TData          the real R3aFaceAuthority behind r3a_setup: the start on an empty document, label-free, the rebuild
                 replays it (same), the topo template's blob is the pooled mean's rest and identity_v1's L2_1048 is
                 never opened
"""
import ast
import copy
import hashlib
import inspect
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as T  # noqa: E402
from testneeds import needs_file  # noqa: E402
import runner.r3a_gate as GATE  # noqa: E402
import runner.r3a_markers as M  # noqa: E402
import runner.records as RR  # noqa: E402

RE, RL, D, P, PINS = T.RE, T.RL, T.D, T.P, T.PINS
TASKS = D.dry_tasks(T.TEST_SEED)
FACE_DELTA = next(t for t in TASKS if t.get('family') == 'face_delta' and t.get('kind') is None)
CANARY = T.SHOT_CANARY                 # in every stand-in shot record (p24c_f1: the run's shot records file)
# the start slot's state since the S2 pin: start_of START_PERSON (bb90cafa...), the file T-START wrote for it
# (P26b's, read-only); before the pin P26a's v1 pooled mean (p26a/reach_cache/pool_mean_state.json, 68d772d3...)
POOL_CACHE = '/data/chargen_data/agent_tmp/p26b/tstart_s2_dev30100/pool_mean_state.json'
# a drawn person: since the S2 pin a v2 one (the pinned pool admits r3a_pool_v2 states only), P26b's v2 dev
# draw's first (read in place); before it P26a's v1 smoke-draw person (p26a/smoke_draw/dev30600)
PERSON_STATE = '/data/chargen_data/agent_tmp/p26b/draw_r3a_dev_v2/dev30625/state.json'
PERSON_BLOCK = 'dev30625-dev30649'
D_SCRATCH = '/data/chargen_data/agent_tmp/p24c/tests'


def _scene_proc():
    import importlib.util
    name = 'runner_scene_proc'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(T.RUNNER, 'scene_proc.py'))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return sys.modules[name]


SPROC = _scene_proc()


def fit_keys():
    """face.fit_measured's keyword arguments, from the agent library's own source."""
    with open(os.path.join(T.ROOT, 'design', 'primitives', 'proto', 'chargen', 'face.py'), encoding='utf-8') as f:
        src = f.read()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == 'fit_measured')
    return [a.arg for a in fn.args.kwonlyargs]


def code_turn(code):
    return P.render_calls([{'name': 'python', 'args': {'code': code}}])


def full_start_rows(seed=None, task_id=None, calls=()):
    """The rows a full task's trusted start applies after the pooled mean: the draws scene_server's
    Episode.start_calls(start_seed, task_id, calls, built=backend.R3A_BUILT) returns after the calls (the spec's setup
    rows, [{name, args}]), as [{name, args}] through JSON (the log's form)."""
    EP, B = SPROC._import_scene()[:2]
    calls = [(c['name'], dict(c['args'])) for c in calls]
    rows, _ = EP.start_calls(T.R3A_START_SEED if seed is None else seed, task_id or FACE_DELTA['id'], calls,
                             built=B.R3A_BUILT)
    assert rows[:len(calls)] == calls
    return json.loads(json.dumps([{'name': n, 'args': kw} for n, kw in rows[len(calls):]]))


def logged(rows):
    return [{'turn': -1, 'name': x['name'], 'args': x['args']} for x in rows]



def with_p25_final(r, ff):
    """TEST ONLY (P25 fix round v2, S2 and NIT 2): these episodes run no final step (no submit, no final
    plan), but an r3a record holds P25's final step: its kept pair's verdict (meta.runner.rebuild, status 'ok') and
    its eval-shot front, which must be the result's own (res['final_front']). The stand-in front ff is both the
    result's and the writer's, as P25's run passes it."""
    return dict(r, final={'status': 'ok', 'differs_in': None, 'guard': None, 'front_why': None,
                          'recovered_renders': 0}, final_front=dict(ff, size=[48, 64]))

class NoLink:
    """A SceneLink that fails the test when made: r3a_prebegin's refusals come before any process."""

    def __init__(self, *a, **k):
        raise AssertionError('an episode process link was made before the gate refused')


class Case(T.TmpCase):
    def spec(self, fix=None, **over):
        fix = fix or self.r3a()
        return T.small_spec(FACE_DELTA, '/nonexistent', **fix.spec_kw(**over))

    def refused(self, spec, cfg, exc, pattern):
        """open_session refuses with exc matching pattern before any process (NoLink). Any exception is caught and its
        type asserted, so a check that is gone fails the test (a later check's other exception included)."""
        with mock.patch.object(RL, 'SceneLink', NoLink):
            with self.assertRaises(Exception) as cm:
                RE.open_session(spec, cfg, RE.ImageStore())
        self.assertIsInstance(cm.exception, exc, str(cm.exception)[:300])
        self.assertRegex(str(cm.exception), pattern)
        self.assertEqual(self.leftovers(), [])
        return cm.exception


# ------------------------------------------------------------------------------------------------ C1, C2 the gate
class TestRunConfig(Case):
    def test_the_gates_and_start_are_required_in_r3a(self):
        g = T.R3A_CFG                                   # (groom_builder None: test_groom_builder)
        with T.r3a_pinned():
            self.assertEqual(RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **g).pool_report, g['pool_report'])
            for k in g:
                with self.assertRaisesRegex(ValueError, f"mode 'r3a': {k} is"):
                    RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **dict(g, **{k: None}))
            for k in ('people_table_sha256', 'people_report_sha256', 'pool_table_sha256', 'pool_report_sha256'):
                with self.assertRaisesRegex(ValueError, f'{k} is its sha256 pin'):
                    RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **dict(g, **{k: 'A' * 64}))
            for k in ('people_table', 'pool_report'):
                with self.assertRaisesRegex(ValueError, f'{k} is the path'):
                    RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **dict(g, **{k: ''}))
            sf = g['start_face']
            for bad in ({'state': 'x', 'sha256': 'e' * 64}, dict(sf, extra=1), dict(sf, sha256='E' * 64),
                        dict(sf, state=''), dict(sf, recipe_sha256=None), 'x',
                        dict(sf, state=os.path.relpath(sf['state']))):     # review NIT 6: an absolute path
                with self.assertRaisesRegex(ValueError, 'start_face is the pooled mean'):
                    RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **dict(g, start_face=bad))

    def test_shot_records(self):
        """p24c_f1: mode 'r3a' names the shot records file's {path (absolute), sha256} (no default); dev names
        none."""
        g = dict(T.R3A_CFG)
        sr = dict(g['shot_records'])
        why = (r"mode 'r3a': shot_records is the R3a shot records file's \{path \(an absolute path\), sha256\} "
               r"\(p24c_f1; no default\)")
        with T.r3a_pinned():
            cfg = RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **g)
            self.assertEqual(cfg.shot_records, sr)
            g['shot_records']['path'] = '/elsewhere'
            self.assertEqual(cfg.shot_records, sr)                   # the config keeps its own copy
            g['shot_records'] = sr
            for bad in (None, 'x', {'path': sr['path']}, {'sha256': sr['sha256']}, dict(sr, extra=1),
                        dict(sr, sha256='9' * 63), dict(sr, sha256='F' * 64), dict(sr, path=''), dict(sr, path=1),
                        dict(sr, path=os.path.relpath(sr['path'])), [sr['path'], sr['sha256']]):
                with self.assertRaisesRegex(ValueError, why, msg=repr(bad)):
                    RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **dict(g, shot_records=bad))
        self.assertIsNone(RE.RunConfig('r', 'm', 1, 'test', mode='dev', world_required='sim2').shot_records)
        with self.assertRaisesRegex(ValueError, "shot_records is mode 'r3a''s only"):
            RE.RunConfig('r', 'm', 1, 'test', mode='dev', world_required='sim2', shot_records=sr)

    def test_groom_builder(self):
        """The 14 Nov must: mode 'r3a' names exactly 'stable_v1' (a missing or any other value refuses); dev takes
        None or a builder name."""
        g = dict(T.R3A_CFG)
        g.pop('groom_builder')
        with T.r3a_pinned():
            with self.assertRaisesRegex(ValueError, "mode 'r3a': groom_builder is 'stable_v1'"):
                RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **g)                       # missing
            for bad in (None, 'stable_v2', 'Stable_v1', 'stable_v1 ', '', 1, ['stable_v1']):
                with self.assertRaisesRegex(ValueError, "mode 'r3a': groom_builder is 'stable_v1'", msg=repr(bad)):
                    RE.RunConfig('r', 'm', 1, 'x', mode='r3a', groom_builder=bad, **g)
            self.assertEqual(RE.RunConfig('r', 'm', 1, 'x', mode='r3a', groom_builder='stable_v1', **g).groom_builder,
                             'stable_v1')
        for ok in (None, 'stable_v1', 'dev_builder'):
            self.assertEqual(RE.RunConfig('r', 'm', 1, 'test', mode='dev', world_required='sim2',
                                          groom_builder=ok).groom_builder, ok)
        for bad in ('', 1):
            with self.assertRaisesRegex(ValueError, 'groom_builder is None or a builder name'):
                RE.RunConfig('r', 'm', 1, 'test', mode='dev', world_required='sim2', groom_builder=bad)

    def test_dry_run_agrees_with_the_run_id(self):
        """17 Nov: RunConfig's dry_run (a bool, default False) is True exactly when the run id starts 'r3a-dry-'
        (P26b's dry runs), in mode 'r3a' only: a flag without the prefix, the prefix without the flag, a non-bool flag
        and a dev dry run all refuse."""
        why = "dry_run is True exactly when run_id starts 'r3a-dry-' (a dry run's id and flag agree)"
        self.assertEqual(RE.DRY_RUN_PREFIX, 'r3a-dry-')
        self.assertIs(inspect.signature(RE.RunConfig).parameters['dry_run'].default, False)
        with T.r3a_pinned():
            self.assertIs(RE.RunConfig('r3a-1', 'm', 1, 'x', mode='r3a', **T.R3A_CFG).dry_run, False)
            self.assertIs(RE.RunConfig('r3a-dry-1', 'm', 1, 'x', mode='r3a', dry_run=True, **T.R3A_CFG).dry_run, True)
            for rid, flag in (('r3a-dry-1', False), ('r3a-1', True), ('r3a-dry', True), ('R3A-DRY-1', True),
                              ('x-r3a-dry-1', True), ('r3a-dry-1', True)):
                cfg, err = None, None
                try:
                    cfg = RE.RunConfig(rid, 'm', 1, 'x', mode='r3a', dry_run=flag, **T.R3A_CFG)
                except ValueError as e:
                    err = str(e)
                if rid == 'r3a-dry-1' and flag:
                    self.assertIsNone(err)
                    self.assertIs(cfg.dry_run, True)
                else:
                    self.assertIn(why, err or '', (rid, flag))
            for bad in (None, 1, 0, 'True'):
                with self.assertRaisesRegex(ValueError, 'dry_run is a bool', msg=repr(bad)):
                    RE.RunConfig('r3a-dry-1', 'm', 1, 'x', mode='r3a', dry_run=bad, **T.R3A_CFG)
        self.assertIs(RE.RunConfig('r', 'm', 1, 'test', mode='dev', world_required='sim2').dry_run, False)
        with self.assertRaisesRegex(ValueError, "dry_run is mode 'r3a''s only"):
            RE.RunConfig('r3a-dry-1', 'm', 1, 'test', mode='dev', world_required='sim2', dry_run=True)
        try:
            RE.RunConfig('r3a-dry-1', 'm', 1, 'test', mode='dev', world_required='sim2')
            self.fail('a dev run id with the dry prefix and no flag passed')
        except ValueError as e:
            self.assertIn(why, str(e))

    def test_the_runner_passes_no_built_set(self):
        """P24c on P3: the episode process builds scene_server/backend.R3A_BUILT itself (scene_proc reads
        it; the runner never imports backend): the runner has no R3A_BUILT of its own and passes no --built."""
        for gone in ('R3A_BUILT', 'TOPO_ABSENT'):
            self.assertFalse(hasattr(RE, gone), gone)
        with T.r3a_pinned():
            cfg = RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **T.R3A_CFG)
        self.assertFalse(hasattr(cfg, 'built_for'))
        dev = RE.RunConfig('r', 'm', 1, 'test', mode='dev', world_required='sim2')
        for c, extra in ((cfg, ('/r3a.json',)), (dev, ())):
            self.assertNotIn('--built', RE._link_args({'template': 'mh:/chars/a'}, c, None, *extra))

    def test_scene_procs_r3a_built(self):
        """scene_proc.r3a_built: mode 'r3a' takes backend.R3A_BUILT as it is (a tuple of distinct part names, 'env'
        among them), else SystemExit(R3A_BUILT_TEXT); dev builds the backend's default_built (None)."""
        ns = types.SimpleNamespace
        good = ('face', 'eyes', 'skin', 'env')                     # P3's: default_built of mh, then env
        self.assertEqual(SPROC.r3a_built('r3a', ns(R3A_BUILT=good)), good)
        self.assertIsNone(SPROC.r3a_built('dev', ns(R3A_BUILT=good)))
        self.assertIsNone(SPROC.r3a_built('dev', ns()))
        for bad in (None, (), ('face', 'eyes', 'skin'), ('env', 'env'), ['face', 'env'], ('env', ''), ('env', 1),
                    ('env', 'Face'), ('env', 'face '), 'env', {'env'}):
            with self.assertRaises(SystemExit) as cm:
                SPROC.r3a_built('r3a', ns() if bad is None else ns(R3A_BUILT=bad))
            self.assertEqual(cm.exception.code, SPROC.R3A_BUILT_TEXT, bad)

    def test_built_problem(self):
        """rinfo's built: the backend's own set, sorted and distinct; in r3a 'env' among it and exactly rinfo's
        r3a_built (backend.R3A_BUILT, sorted, 'env' among it)."""
        with T.r3a_pinned():
            cfg = RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **T.R3A_CFG)
        dev = RE.RunConfig('r', 'm', 1, 'test', mode='dev', world_required='sim2')
        want = ['env', 'eyes', 'face', 'skin']
        self.assertIsNone(RE.built_problem(cfg, {'built': want, 'r3a_built': want}))
        self.assertIsNone(RE.built_problem(cfg, {'built': ['env', 'face'], 'r3a_built': ['env', 'face']}))
        self.assertEqual(RE.built_problem(cfg, {'built': ['eyes', 'face', 'skin'], 'r3a_built': want}),
                         RE.R3A_ENV_TEXT)
        self.assertEqual(RE.built_problem(cfg, {'built': ['env', 'face'], 'r3a_built': want}),
                         "mode 'r3a': the episode's backend built ['env', 'face'], not backend.R3A_BUILT "
                         "['env', 'eyes', 'face', 'skin']")
        for r3a_built in (None, [], ['eyes', 'face', 'skin'], ['skin', 'env'], ['env', 'env'], ('env',), 'env'):
            self.assertEqual(RE.built_problem(cfg, {'built': want, 'r3a_built': r3a_built}),
                             RE.R3A_BUILT_REPORT_TEXT, r3a_built)
        self.assertEqual(RE.built_problem(cfg, {'built': want}), RE.R3A_BUILT_REPORT_TEXT)
        self.assertIsNone(RE.built_problem(dev, {'built': ['face']}))          # dev: the backend's default_built
        self.assertIsNone(RE.built_problem(dev, {'built': ['face'], 'r3a_built': want}))
        for c in (cfg, dev):
            for bad in (None, [], ['face', 'env'], ['env', 'env'], ['env', ''], ['env', 1], 'env', ('env',)):
                self.assertEqual(RE.built_problem(c, {'built': bad, 'r3a_built': want}),
                                 "the episode process reports no built set (rinfo 'built': its backend's parts, "
                                 "sorted)", (c.mode, bad))

    def test_dev_takes_none_of_them(self):
        for k, v in T.STANDIN_GATES.items():
            with self.assertRaisesRegex(ValueError, f"{k} is mode 'r3a''s only"):
                RE.RunConfig('r', 'm', 1, 'test', mode='dev', world_required='sim2', **{k: v})
        spec = self.spec()
        self.refused(spec, self.cfg(), ValueError, "start_face, start_state and start_seed are mode 'r3a''s only")
        spec = self.spec()
        for k in ('start_face', 'start_state', 'refs', 'meta'):
            spec.pop(k, None)
        self.assertEqual(spec['start_seed'], T.R3A_START_SEED)        # a full task's start_seed alone: refused in dev
        self.refused(spec, self.cfg(), ValueError, "start_face, start_state and start_seed are mode 'r3a''s only")

    def test_start_seed_in_a_spec(self):
        """17 Nov (R2g-a): SPEC_KEYS has start_seed; spec_problems takes an int in 0..2^64-1 in a full task only."""
        self.assertIn('start_seed', RE.SPEC_KEYS)
        base = T.small_spec(FACE_DELTA, '/x', kind='full')
        for ok in (0, 1, 2 ** 64 - 1, T.R3A_START_SEED):
            self.assertEqual(RE.spec_problems(dict(base, start_seed=ok)), [], ok)
        for bad in (-1, 2 ** 64, True, False, 1.0, '1', None, [1]):
            self.assertIn('start_seed is an int in 0..2^64-1', RE.spec_problems(dict(base, start_seed=bad)), bad)
        self.assertIn("start_seed is a full task's only (a small task starts from its person's released state)",
                      RE.spec_problems(dict(base, kind='small', start_seed=1)))
        self.assertEqual(RE.spec_problems(dict(base, kind='small')), [])


class TestPrebegin(Case):
    def test_a_gated_spec_passes(self):
        fix = self.r3a()
        cfg = self.cfg(mode='r3a', world='real')
        spec = self.spec(fix)
        self.assertEqual(RE.r3a_prebegin(spec, cfg), {
            'images': fix.images, 'start': fix.start_ref(), 'kind': 'pool_mean', 'person': None,
            'start_rows': {'source': 'start_calls', 'seed': T.R3A_START_SEED, 'episode_id': FACE_DELTA['id'],
                           'calls': spec['setup']},             # face_delta's own setup row
            'shots': fix.records})                              # p24c_f1: each reference's record, by its file
        setup = [{'name': 'skin.set_tone', 'args': {'tone': 'T2_medium'}}, {'name': 'env.clear_lights', 'args': {}}]
        got = RE.r3a_prebegin(self.spec(fix, setup=copy.deepcopy(setup)), cfg)['start_rows']
        self.assertEqual(got['calls'], setup)               # 17 Nov: start_calls(start_seed, task_id, calls, built)

    def test_each_image_is_screened_as_its_reference(self):
        """Review SHOULD 2: each reference's image must be the one the people gate screened as that reference (its
        G14 row's shot label, the ref name; r3a_target.admit_release's rule, checked again here): two references whose
        files and image_sha256s are swapped pass the gate's image check, and are refused before any process."""
        fix = self.r3a(n_refs=2)
        cfg = self.cfg(mode='r3a', world='real')
        spec = self.spec(fix)
        self.assertEqual(RE.r3a_prebegin(spec, cfg)['images'], fix.images)
        a, b = spec['refs'][:2]
        spec['refs'][0] = dict(a, file=b['file'], image_sha256=b['image_sha256'])
        spec['refs'][1] = dict(b, file=a['file'], image_sha256=a['image_sha256'])
        self.refused(spec, cfg, ValueError, "reference ref1's image was not screened as that reference")

    def test_a_reference_id_is_text_and_named_once(self):
        """Review NIT 3: a reference id is a str, compared whole: a non-str id, or one repeated past 40 characters, is
        refused before any process."""
        fix = self.r3a(n_refs=2)
        cfg = self.cfg(mode='r3a', world='real')
        for ids in ((1, 'ref2'), ('x' * 45, 'x' * 45)):
            with self.subTest(ids=ids):
                spec = self.spec(fix)
                for r, i in zip(spec['refs'], ids):
                    r['image_id'] = r['shot'] = i                # p24c_f1 (b1): the label is the id
                self.refused(spec, cfg, ValueError, 'is repeated or not a regular file')

    def test_the_references_are_checked_against_their_image_sha256(self):
        """The 17 Nov ruling: each reference file must hash to its image_sha256 (the target table's; the file is
        published verbatim), else HarnessError before any process; the people gate gets those file sha256s, not the
        JPEG q90 sha256s of what the model sees (fix.images). A missing or malformed image_sha256 is refused."""
        fix = self.r3a()
        cfg = self.cfg(mode='r3a', world='real')
        seen = []
        real = GATE.Gate.check

        def check(gate, kind, subject):
            seen.append((kind, copy.deepcopy(subject)))
            return real(gate, kind, subject)
        with mock.patch.object(GATE.Gate, 'check', check):
            try:
                RE.r3a_prebegin(self.spec(fix), cfg)
            except Exception as e:
                self.fail(f'a gated spec was refused: {e}')
        self.assertEqual(seen[0][0], 'person')
        self.assertEqual(seen[0][1]['image_sha256'], [fix.files['ref1'], fix.files['ref2']])
        self.assertNotEqual(fix.files['ref1'], fix.images['ref1'])
        spec = self.spec(fix)
        spec['refs'][1]['image_sha256'] = 'f' * 64
        self.refused(spec, cfg, RE.HarnessError, r"^mode 'r3a': reference ref2's file is not its image_sha256 \(the "
                                                 r"target table's; published verbatim\)$")
        changed = os.path.join(fix.root, 'changed.png')
        T.stripped_png(changed, fix.refs[0]['size'], (1, 2, 3))
        spec = self.spec(fix)
        spec['refs'][0]['file'] = changed                 # the same pin, other bytes
        self.refused(spec, cfg, RE.HarnessError, "reference ref1's file is not its image_sha256")
        for bad in (None, 'F' * 64, 'x', 7):
            spec = self.spec(fix)
            if bad is None:
                del spec['refs'][0]['image_sha256']
            else:
                spec['refs'][0]['image_sha256'] = bad
            with mock.patch.object(RE, 'spec_problems', lambda s: []):      # past the spec's shape check
                self.refused(spec, cfg, ValueError, "reference ref1 names no image_sha256")

    def test_a_person_start_passes(self):
        """R2g-a: a small task starts from the task's own person face: its ref, its state file (sha256
        checked) and the people gate's person check of that face (image_sha256 []), after the pooled mean's. 17 Nov:
        no reference image (P26a's ruling 2), and the start rows are the person's released state read from the block
        folder (r3a_target's rows, ref1's camera), with their sha256 in R2g-a's canonical form."""
        fix = self.r3a()
        cfg = self.cfg(mode='r3a', world='real')
        seen = []
        real = GATE.Gate.check

        def check(gate, kind, subject):
            seen.append((kind, copy.deepcopy(subject)))
            return real(gate, kind, subject)
        with mock.patch.object(GATE.Gate, 'check', check):
            got = RE.r3a_prebegin(self.spec(fix, start='person'), cfg)
        self.assertEqual(got, {'images': {}, 'start': fix.person_start_ref(), 'kind': 'person',
                               'person': {'id': T.R3A_PERSON, 'state': fix.person_state, 'sha256': fix.face_sha256,
                                          'recipe_sha256': fix.recipe_sha256, 'block': T.R3A_BLOCK},
                               'start_rows': {'source': 'person', 'rows': fix.person_rows,
                                              'rows_sha256': fix.person_rows_sha256},
                               'shots': {}})                         # p24c_f1: a small task hands out no image
        import runner.r3a_target as TGT
        self.assertEqual(fix.person_rows_sha256, TGT.setup_sha256(fix.person_rows))    # R2g-a's canonical form
        # 4 character, 2 hair (the record's own block), 3 iris (drawn from the record's seed), 3 env (exposure is not
        # sent), 4 camera
        self.assertEqual(len(fix.person_rows), 16)
        self.assertEqual([k for k, _ in seen], ['person', 'pool_mean', 'person'])
        self.assertEqual(seen[0][1]['image_sha256'], [])
        self.assertEqual(seen[2][1], {'person_id': T.R3A_PERSON, 'block': T.R3A_BLOCK, 'face_sha256': fix.face_sha256,
                                      'recipe_sha256': fix.recipe_sha256, 'image_sha256': []})
        self.assertEqual(RE.r3a_file_data(cfg, got)['person'], got['person'])
        self.assertEqual(RE.r3a_file_data(cfg, got)['start_rows'], got['start_rows'])
        self.assertIsNone(RE.r3a_file_data(cfg, RE.r3a_prebegin(self.spec(fix), cfg))['person'])

    def test_person_start_refusals(self):
        fix = self.r3a()
        cfg = self.cfg(mode='r3a', world='real')
        pref = fix.person_start_ref()
        link = os.path.join(fix.root, 'person_link.json')
        os.symlink(fix.person_state, link)
        other = os.path.join(fix.root, 'other_person.json')
        with open(other, 'wb') as f:
            f.write(b'{"id": "dev30600", "other": true}\n')
        osha = hashlib.sha256(open(other, 'rb').read()).hexdigest()
        sm = dict(start='person')
        cases = [
            (dict(sm, start_state=None), ValueError, 'names its state file'),
            (dict(sm, start_state=os.path.relpath(fix.person_state)), ValueError, 'absolute path'),
            (dict(sm, start_state=link), ValueError, 'regular file'),
            (dict(sm, start_state=fix.root + '/none.json'), ValueError, 'regular file'),
            (dict(sm, start_state=other), ValueError, 'does not match its sha256'),
            (dict(sm, start_face=dict(pref, id='dev30601')), ValueError, "the task's own person"),
            (dict(sm, start_face=dict(pref, id='L2_1048')), ValueError, "the task's own person"),
            (dict(sm, start_face=dict(pref, sha256=osha), start_state=other), GATE.GateRefused,
             "row's face_sha256 differs"),                                           # not the person's gated face
            (dict(sm, start_face=dict(pref, library='identity_v1')), ValueError, 'is a face ref'),
            (dict(sm, start_face=dict(pref, x=1)), ValueError, 'is a face ref'),
            (dict(sm, start_face=dict(pref, sha256='F' * 64)), ValueError, 'is a face ref'),
            (dict(sm, start_face=None), ValueError, 'is a face ref'),
            (dict(start_state=fix.person_state), ValueError, "start_state names a person start's state file only"),
            # 17 Nov: a full task starts from the pooled mean with references; a small one from its person, none
            (dict(start_face=pref, start_state=fix.person_state), ValueError,
             r"a full task starts from the pooled mean \(17 Nov ruling\)"),
            (dict(sm, start_face=fix.start_ref(), start_state=None), ValueError,
             r"a small task starts from its own person \(17 Nov ruling\)"),
            (dict(sm, refs=json.loads(json.dumps(fix.refs))), ValueError,
             r"a small task hands out no reference image \(P26a's ruling 2\)"),
            (dict(refs=[]), ValueError, "a full task names its target's references"),
            (dict(sm, start_seed=5), ValueError, "start_seed is a full task's only"),
            (dict(start_seed=-1), ValueError, r'start_seed is an int in 0\.\.2\^64-1'),
        ]
        for over, exc, pattern in cases:
            with self.subTest(over=str(over)[:90]):
                self.refused(self.spec(fix, **over), cfg, exc, pattern)
        spec = self.spec(fix)
        del spec['start_seed']                            # past the spec's shape check: r3a_prebegin's own refusal
        self.refused(spec, cfg, ValueError, r"a full task names its start_seed \(an int in 0\.\.2\^64-1")
        self.refused(self.spec(fix, start='person'), self.cfg(), ValueError, "start_state and start_seed are mode "
                                                                            "'r3a''s only")

    def block(self, fix, mfst=None, rec=None):
        """Rewrite fix's draw folder: mfst(manifest) and rec(target.json) edit the parsed JSON in place."""
        d = fix.block_dir
        for name, f in (('manifest.json', mfst), (os.path.join(T.R3A_PERSON, 'target.json'), rec)):
            if f is None:
                continue
            with open(os.path.join(d, name), encoding='utf-8') as fh:
                obj = json.load(fh)
            f(obj)
            with open(os.path.join(d, name), 'w', encoding='utf-8') as fh:
                json.dump(obj, fh, sort_keys=True)

    def test_the_person_rows_come_from_the_block_folder(self):
        """17 Nov: a small task's start rows are read by the runner from the person's block folder (start_state's
        folder), never from the spec, and only from a folder r3a_target admits: the stop marker, a stopped or flagged
        draw, a record that is not the folder's row or this person start's (face ref, block, recipe), a state file
        that is not the person's state.json, a record without ref1's shot or with an env call r3a_target does not
        map: each refused before any process. Each case on a fresh fixture (r3a(**kw) rebuilds it)."""

        def setv(path, value):
            def f(obj):
                o = obj
                for k in path[:-1]:
                    o = o[k]
                o[path[-1]] = value
            return f
        cases = [
            (dict(mfst=setv(('stopped',), True)), "block folder refuses \\(BlockStopped"),
            (dict(mfst=setv(('reach', 'n_flagged'), 1)), "block folder refuses \\(BlockStopped"),
            (dict(mfst=setv(('people', 0, 'person_id'), 'dev30601')), "block folder refuses \\(TargetError"),
            (dict(mfst=setv(('people', 0, 'recipe_sha256'), 'e' * 64)), "block folder refuses \\(TargetError"),
            (dict(rec=setv(('block',), 'dev30625-dev30649')), "the block's record is not this person start's"),
            (dict(mfst=setv(('people', 0, 'recipe_sha256'), 'e' * 64), rec=setv(('meta', 'recipe_sha256'), 'e' * 64)),
             "the block's record is not this person start's"),          # a consistent folder, not the spec's recipe
            (dict(rec=setv(('face', 'ref', 'library'), 'identity_v2')), "the block's record is not this person"),
            (dict(rec=lambda o: o['shots'].pop(0)), "gives no start rows \\(TargetError: no shot ref1"),
            (dict(rec=lambda o: o['env']['record']['calls'].append({'tool': 'env.fog', 'args': {}})),
             "gives no start rows \\(TargetError"),
            (dict(rec=lambda o: o['skin'].pop('calls')), "gives no start rows \\(KeyError"),
        ]
        for kw, pattern in cases:
            with self.subTest(case=pattern[:40]):
                fix = self.r3a(n_refs=2)
                cfg = self.cfg(mode='r3a', world='real')
                self.block(fix, **kw)
                self.refused(self.spec(fix, start='person'), cfg, ValueError, pattern)
        fix = self.r3a(n_refs=2)
        cfg = self.cfg(mode='r3a', world='real')
        with open(os.path.join(fix.block_dir, 'STOPPED.json'), 'w') as f:
            f.write('{}')
        self.refused(self.spec(fix, start='person'), cfg, ValueError, "block folder refuses \\(BlockStopped")
        fix = self.r3a(n_refs=2)                          # the same bytes outside the block folder: no draw there
        cfg = self.cfg(mode='r3a', world='real')
        copy_ = os.path.join(fix.root, 'elsewhere', T.R3A_PERSON, 'state.json')
        os.makedirs(os.path.dirname(copy_))
        shutil.copyfile(fix.person_state, copy_)
        self.refused(self.spec(fix, start='person', start_state=copy_), cfg, ValueError,
                     "block folder refuses \\(TargetError")
        fix = self.r3a(n_refs=2)                          # the person's folder, another file name
        cfg = self.cfg(mode='r3a', world='real')
        alt = os.path.join(os.path.dirname(fix.person_state), 'state_copy.json')
        shutil.copyfile(fix.person_state, alt)
        self.refused(self.spec(fix, start='person', start_state=alt), cfg, ValueError,
                     "start_state is not the person's state.json in its block folder")
        fix = self.r3a(n_refs=2)                          # what the spec says of rows is never read
        cfg = self.cfg(mode='r3a', world='real')
        spec = self.spec(fix, start='person')
        spec['setup'] = [{'name': 'skin.set_tone', 'args': {'tone': 'T6_deep'}}]
        got = RE.r3a_prebegin(spec, cfg)
        self.assertEqual(got['start_rows']['rows'], fix.person_rows)

    def test_image_sha256_is_always_passed(self):
        """C2 (as the 17 Nov ruling has it): the person check's subject names the references' image_sha256s
        (the sha256 of each file, published verbatim: the target table's), the pool check's an explicit []."""
        fix = self.r3a()
        cfg = self.cfg(mode='r3a', world='real')
        seen = []
        real = GATE.Gate.check

        def check(gate, kind, subject):
            seen.append((kind, copy.deepcopy(subject)))
            return real(gate, kind, subject)
        with mock.patch.object(GATE.Gate, 'check', check):
            try:
                RE.r3a_prebegin(self.spec(fix), cfg)
            except Exception as e:
                self.fail(f'a gated spec was refused: {e}')
        want = [hashlib.sha256(open(r['file'], 'rb').read()).hexdigest() for r in fix.refs]
        self.assertEqual(seen, [
            ('person', {'person_id': T.R3A_PERSON, 'block': T.R3A_BLOCK, 'face_sha256': fix.face_sha256,
                        'recipe_sha256': fix.recipe_sha256, 'image_sha256': want}),
            ('pool_mean', {'face_sha256': fix.start['sha256'], 'recipe_sha256': fix.start['recipe_sha256'],
                           'image_sha256': []})])
        self.assertEqual(want, [r['image_sha256'] for r in fix.refs])

    def test_every_refusal_comes_before_any_process(self):
        fix = self.r3a()
        cfg = self.cfg(mode='r3a', world='real')
        meta = fix.meta()
        refs = fix.spec_kw()['refs']
        other = os.path.join(fix.root, 'wrong_size.png')
        from PIL import Image
        Image.new('RGB', (64, 48), (1, 2, 3)).save(other)
        link = os.path.join(fix.root, 'link.png')
        os.symlink(refs[0]['file'], link)
        junk = os.path.join(fix.root, 'junk.png')
        with open(junk, 'wb') as f:
            f.write(b'not an image')
        unscreened = os.path.join(fix.root, 'unscreened.png')
        Image.new('RGB', tuple(refs[0]['size']), (7, 7, 7)).save(unscreened)

        def pinned(path):                             # the 17 Nov ruling: each file names its own sha256 here, so the
            with open(path, 'rb') as f:               # check under test is reached (the mismatch: its own test)
                return hashlib.sha256(f.read()).hexdigest()
        cases = [
            (dict(template='topo:L2_1048'), ValueError, 'P24c item 10'),
            (dict(template='topo:'), ValueError, 'P24c item 10'),
            (dict(template='mh:'), ValueError, 'P24c item 10'),
            (dict(template='sim:x'), ValueError, 'P24c item 10'),
            (dict(meta=dict(meta, library=M.library() + '_s075')), ValueError, 'meta.library is not r3a_markers'),
            (dict(meta={k: v for k, v in meta.items() if k != 'sampler'}), ValueError, 'meta.sampler'),
            (dict(meta=dict(meta, run='r2')), ValueError, 'meta.run'),
            (dict(meta={k: v for k, v in meta.items() if k != 'block'}), ValueError, 'names no block'),
            (dict(meta={k: v for k, v in meta.items() if k != 'person_id'}), ValueError, 'names no person_id'),
            (dict(meta=dict(meta, face_state_sha256='F' * 64)), ValueError, 'face_state_sha256 is not a sha256'),
            (dict(meta=dict(meta, adult_table_sha256='0' * 64)), ValueError, 'people gate pins'),
            (dict(meta=dict(meta, adult_report_sha256='0' * 64)), ValueError, 'people gate pins'),
            (dict(meta=None), ValueError, 'release_target'),
            (dict(refs=[]), ValueError, "names its target's references"),
            # p24c_f1, ruling (b1): the shot is the G14 label (the image_id); the record comes from the pinned file
            (dict(refs=[{k: v for k, v in refs[0].items() if k != 'shot'}]), ValueError,
             r"reference ref1's shot is not its G14 label, the image_id \(ruling \(b1\)\)"),
            (dict(refs=[dict(refs[0], shot=T.standin_record(0))]), ValueError,
             r"reference ref1's shot is a record object; in R3a it is the G14 label and the record comes from the "
             r"run's shot_records \(ruling \(b1\)\)"),
            (dict(refs=[dict(refs[0], shot='ref2')]), ValueError, r'an optional shot \(its G14 label, the image_id'),
            (dict(refs=[dict(refs[0], shot=None)]), ValueError, r'an optional shot \(its G14 label, the image_id'),
            (dict(refs=[refs[0], refs[0]]), ValueError, 'is repeated'),
            (dict(refs=[dict(refs[0], file=fix.root + '/none.png')]), ValueError, 'not a regular file'),
            (dict(refs=[dict(refs[0], file=link)]), ValueError, 'not a regular file'),
            (dict(refs=[dict(refs[0], file=junk, image_sha256=pinned(junk))]), ValueError, 'does not decode'),
            (dict(refs=[dict(refs[0], file=other, image_sha256=pinned(other))]), ValueError, r'decodes to \[64, 48\]'),
            (dict(refs=[dict(refs[0], size=[64, 48])]), ValueError, 'decodes to'),
            (dict(refs=[dict(refs[0], file=unscreened, image_sha256=pinned(unscreened))]), GATE.GateRefused,
             'no PASS shot'),
            (dict(refs=[refs[0], dict(refs[1], image_id='ref3', shot='ref3', file=unscreened,
                                      image_sha256=pinned(unscreened))]),
             GATE.GateRefused,
             '1 of 2 handed-out images have no PASS shot'),
            (dict(start_face=None), ValueError, 'is a face ref'),
            (dict(start_face=dict(fix.start_ref(), sha256='0' * 64)), ValueError, 'start_face is not the run'),
            (dict(start_face=dict(fix.start_ref(), library='identity_v1')), ValueError, 'is a face ref'),
        ]
        for over, exc, pattern in cases:
            with self.subTest(over=str(over)[:80]):
                self.refused(self.spec(fix, **over), cfg, exc, pattern)

    def test_the_gates_refuse(self):
        """Each gate's own refusals (r3a_gate's, before any process): a person or pool row that is not a PASS of the
        R3a pass, a report that did not go or is a dry run, a table that is not the pinned one, a state file that
        is not the start's."""
        for kw, pattern in ((dict(shots_pass=False), 'no PASS shot'), (dict(person={'verdict': 'FAIL'}), 'verdict FAIL'),
                            (dict(person={'block': 'r3a_dev:other'}), "row's block differs"),
                            (dict(person={'library': 'identity_v2'}), "row's library differs"),
                            (dict(people_report={'go': False}), 'did not go'),
                            (dict(people_report={'dry_run': True}), 'dry run'),
                            (dict(pool={'person_id': 'r3a_pool_mean:other'}), 'no row'),
                            (dict(pool={'face_sha256': '0' * 64}), "row's face_sha256 differs"),
                            (dict(pool={'population': 'r3a'}), "row's population differs"),
                            (dict(pool_report={'go': False}), 'did not go'),
                            (dict(pool_report={'table_sha256': '0' * 64}), 'names another table')):
            with self.subTest(kw=kw):
                fix = self.r3a(**kw)
                self.refused(self.spec(fix), self.cfg(mode='r3a', world='real'), GATE.GateRefused, pattern)
        fix = self.r3a()
        cfg = self.cfg(mode='r3a', world='real', people_table_sha256='0' * 64)
        self.refused(self.spec(fix, meta=fix.meta(adult_table_sha256='0' * 64)), cfg, GATE.GateRefused,
                     'R3a G14 report')
        with open(fix.state, 'ab') as f:
            f.write(b' ')
        self.refused(self.spec(fix), self.cfg(mode='r3a', world='real'), ValueError, 'start state file')
        os.unlink(fix.state)
        self.refused(self.spec(fix), self.cfg(mode='r3a', world='real'), ValueError, 'start state file')


class TestShotRecords(Case):
    """p24c_f1 (17 Nov rulings (b1) and the shot records): RunConfig.shot_records pins the run's shot records file
    (the one file per run that prep collects from the released references' rows: {image_sha256, person_id, shot,
    record}); before any process the runner reads each reference's record from it by the reference's image_sha256,
    with its label and person checked, and hands the record to the episode process as the reference's shot. Every
    refusal is a fixed text (a line number or a reference id, never a row or record value: p24c_f2 checks every
    refusal here for the stand-in records' canary)."""

    PIN = "mode 'r3a': the shot records file is missing or does not match its sha256 pin"
    LINES = "mode 'r3a': the shot records file is not UTF-8 JSON lines, each ending in a newline"
    LINE1 = (r"mode 'r3a': shot records line 1 is not \{image_sha256 \(once in the file\), person_id, shot, record\} "
             r"with a record that match:<ref> replays and compare_shape scales")

    def refused(self, spec, cfg, exc, pattern):
        e = super().refused(spec, cfg, exc, pattern)
        self.assertNotIn(T.SHOT_CANARY, str(e))      # p24c_f2 (S2): no row or record value in a refusal
        return e

    def cfg_with(self, pin):
        return self.cfg(mode='r3a', world='real', shot_records=pin)

    def test_the_records_go_to_the_episode_process(self):
        fix = self.r3a()
        spec, cfg = self.spec(fix), self.cfg(mode='r3a', world='real')
        self.assertEqual(cfg.shot_records, fix.shot_records)
        pre = RE.r3a_prebegin(spec, cfg)
        self.assertEqual(pre['shots'], fix.records)
        self.assertEqual(sorted(pre['shots']), ['ref1', 'ref2'])
        got = RE.episode_refs(spec['refs'], pre)
        self.assertEqual(got, [dict(r, shot=fix.records[r['image_id']]) for r in spec['refs']])
        self.assertEqual([r['shot'] for r in spec['refs']], ['ref1', 'ref2'])      # the spec keeps its labels
        got[0]['shot']['camera']['yaw_deg'] = 99.0
        self.assertEqual(pre['shots']['ref1']['camera'], {'yaw_deg': 0.0})          # a copy each time
        # the file's row order and other people's rows do not matter: the rows are keyed by image_sha256
        rows = [fix.shot_row(r) for r in reversed(fix.refs)] + [
            fix.shot_row(fix.refs[0], person_id='dev30601', image_sha256='0' * 64)]
        self.assertEqual(RE.r3a_prebegin(spec, self.cfg_with(fix.shot_file(rows)))['shots'], fix.records)
        # dev: a record object passes as given; a label (no record behind it) is left out
        refs = [dict(spec['refs'][0], shot=T.standin_record(0)), dict(spec['refs'][1])]
        self.assertEqual(RE.episode_refs(refs, None),
                         [refs[0], {k: v for k, v in refs[1].items() if k != 'shot'}])

    def test_the_copies_are_p4s(self):
        """SHOT_RECORD_VERSION and SHOT_RECORD_NEED are scene_server/prim/camera.py's RECORD_VERSION and MATCH_NEED
        (the runner never imports scene_server, so it keeps copies)."""
        import importlib.util
        spec = importlib.util.spec_from_file_location('f1_prim_camera', os.path.join(T.ROOT, 'scene_server', 'prim',
                                                                                    'camera.py'))
        PC = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(PC)
        self.assertEqual(RE.SHOT_RECORD_VERSION, PC.RECORD_VERSION)
        self.assertEqual(RE.SHOT_RECORD_NEED, PC.MATCH_NEED)
        self.assertEqual(RE.SHOT_ROW_KEYS, ('image_sha256', 'person_id', 'shot', 'record'))
        self.assertEqual(RE.SHOT_RECORDS_KEYS, ('path', 'sha256'))

    def test_the_file_refusals(self):
        fix = self.r3a()
        spec, good = self.spec(fix), fix.shot_records
        with open(good['path'], 'rb') as f:
            raw = f.read()
        link = os.path.join(fix.root, 'shots_link.jsonl')
        os.symlink(good['path'], link)
        cases = [(dict(good, sha256='0' * 64), self.PIN), (dict(good, path=fix.root + '/none.jsonl'), self.PIN),
                 (dict(good, path=link), self.PIN),                      # a symlink, at the pinned bytes
                 (fix.shot_file(None, raw[:-1]), self.LINES), (fix.shot_file(None, raw + b'\xff\n'), self.LINES)]
        for pin, pattern in cases:
            with self.subTest(pin=pin):
                self.refused(spec, self.cfg_with(pin), ValueError, re.escape(pattern))
        small = self.spec(fix, start='person')                           # a small task's run checks the file too
        self.refused(small, self.cfg_with(dict(good, sha256='0' * 64)), ValueError, re.escape(self.PIN))

    def test_the_path_refusals(self):
        """p24c_f2 (NIT 1): the path must be its own realpath (no symlink in any component, no . or ..), the open
        follows no link (a link swapped in after the realpath check) and never blocks, and the file must be a regular
        file: each is refused with the pin text, at bytes that hash to the pin."""
        import threading
        fix = self.r3a()
        spec, good = self.spec(fix), fix.shot_records
        real = os.path.join(fix.root, 'real_dir')
        os.makedirs(real)
        shutil.copy(good['path'], os.path.join(real, 'shots.jsonl'))
        os.symlink(real, os.path.join(fix.root, 'link_dir'))
        for label, path in (('a symlinked folder', os.path.join(fix.root, 'link_dir', 'shots.jsonl')),
                            ('a . component', os.path.join(fix.root, '.', 'real_dir', 'shots.jsonl')),
                            ('a .. component', os.path.join(real, '..', 'real_dir', 'shots.jsonl')),
                            ('a doubled slash', fix.root + '//real_dir/shots.jsonl')):
            with self.subTest(label):
                self.refused(spec, self.cfg_with(dict(good, path=path)), ValueError, re.escape(self.PIN))
        self.assertEqual(RE.r3a_prebegin(spec, self.cfg_with(dict(good, path=os.path.join(real, 'shots.jsonl'))))
                         ['shots'], fix.records)                          # the same bytes at a real path pass
        link = os.path.join(fix.root, 'shots_link2.jsonl')
        os.symlink(good['path'], link)
        with mock.patch.object(RE.os.path, 'realpath', lambda p: p):     # a link the realpath check did not see
            self.refused(spec, self.cfg_with(dict(good, path=link)), ValueError, re.escape(self.PIN))
        fifo = os.path.join(fix.root, 'shots.fifo')                      # a FIFO with no writer, pinned at b''
        os.mkfifo(fifo)
        done, fired = threading.Event(), []

        def unblock():                    # a blocking open would wait for a writer: give it one, and record that
            if not done.wait(10):
                fired.append(1)
                os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        t = threading.Thread(target=unblock, daemon=True)
        t.start()
        try:
            self.refused(spec, self.cfg_with({'path': fifo, 'sha256': RE.sha256(b'')}), ValueError,
                         re.escape(self.PIN))
        finally:
            done.set()
            t.join(15)
        self.assertEqual(fired, [], 'the open of a FIFO blocked')

    def test_the_file_is_read_once(self):
        """p24c_f2 (S2): the bytes that hash to the pin are the bytes parsed: a file swapped right after the read (when
        its bytes are hashed) is never read again."""
        fix = self.r3a()
        spec, good = self.spec(fix), fix.shot_records
        with open(good['path'], 'rb') as f:
            raw = f.read()
        other = {iid: T.standin_record(9, camera={'yaw_deg': 77.0}) for iid in fix.records}
        swap = ''.join(json.dumps(fix.shot_row(r, record=other[r['image_id']]), sort_keys=True,
                                  separators=(',', ':')) + '\n' for r in fix.refs).encode()
        real_sha, swapped = RE.sha256, []

        def sha_then_swap(b):
            if b == raw and not swapped:
                tmp = good['path'] + '.swap'
                with open(tmp, 'wb') as f:
                    f.write(swap)
                os.replace(tmp, good['path'])
                swapped.append(1)
            return real_sha(b)
        with mock.patch.object(RE, 'sha256', sha_then_swap):
            got = RE.r3a_prebegin(spec, self.cfg_with(good))['shots']
        self.assertEqual(swapped, [1])
        self.assertEqual(got, fix.records)

    def test_the_line_refusals(self):
        fix = self.r3a()
        spec = self.spec(fix)
        r0, r1 = fix.shot_row(fix.refs[0]), fix.shot_row(fix.refs[1])
        rec = r0['record']

        def without(d, k):
            return {x: v for x, v in d.items() if x != k}
        bad = [('an extra key', dict(r0, extra=1)), ('no person_id', without(r0, 'person_id')),
               ('an upper-case sha', dict(r0, image_sha256=r0['image_sha256'].upper())),
               ('a short sha', dict(r0, image_sha256='a' * 63)), ('a number person', dict(r0, person_id=1)),
               ('a number shot', dict(r0, shot=1)), ('no shot', dict(r0, shot=None)), ('a text record', dict(r0, record='x')),
               ('M0 record', dict(r0, record=dict(rec, version='shot_m0_v1'))),
               ('no projection', dict(r0, record=without(rec, 'projection'))),
               ('a text projection', dict(r0, record=dict(rec, projection='0.2'))),
               ('no res', dict(r0, record=without(rec, 'res')))]
        bad += [(f'no {k}', dict(r0, record=without(rec, k))) for k in RE.SHOT_RECORD_NEED]
        bad += [(f'mm {v!r}', dict(r0, record=dict(rec, projection={'mm_per_px_face_ctr': v})))
                for v in (0, -0.2, True, '0.2', None, float('nan'), float('inf'))]
        bad += [(f'res {v!r}', dict(r0, record=dict(rec, res=v)))
                for v in ([48], [48, 64, 1], [0, 64], [48, -64], [48, '64'], [48, True], '48x64', {'w': 48})]
        for label, row in bad:
            with self.subTest(label):
                self.refused(spec, self.cfg_with(fix.shot_file([row, r1])), ValueError,
                             r"mode 'r3a': shot records line 1 is not \{image_sha256 \(once in the file\), person_id, "
                             r"shot, record\} with a record that match:<ref> replays and compare_shape scales")
        for label, rows, raw, n in (('twice', [r0, r1, r0], None, 3), ('not JSON', None, b'{"a": \n', 1),
                                    ('a blank line', None, b'\n', 1), ('a list', [[1]], None, 1)):
            with self.subTest(label):
                self.refused(spec, self.cfg_with(fix.shot_file(rows, raw)), ValueError, f'shot records line {n} is not')
        line0 = json.dumps(r0, sort_keys=True, separators=(',', ':'))
        line1 = (json.dumps(r1, sort_keys=True, separators=(',', ':')) + '\n').encode()
        self.assertTrue(line0.startswith('{"image_sha256":') and '"record":{"' in line0 and
                        '"projection":{"mm_per_px_face_ctr":0.25}' in line0)

        def deep(n):                                         # a record whose note nests n lists
            return dict(r0, record=dict(rec, note=json.loads('[' * n + ']' * n)))
        for label, raw in (
                ('a repeated person_id', '{"person_id":"dev99999",' + line0[1:]),       # json keeps the last one
                ('a repeated shot', '{"shot":"ref9",' + line0[1:]),
                ('the same key twice', '{"person_id":"dev30600",' + line0[1:]),
                ('a repeated key in the record', line0.replace('"record":{"', '"record":{"ev":"x","', 1)),
                ('a repeated key in the projection', line0.replace(
                    '"projection":{"mm_per_px_face_ctr":0.25}', '"projection":{"mm_per_px_face_ctr":9,'
                    '"mm_per_px_face_ctr":0.25}', 1)),
                ('nesting json cannot decode', '[' * 200000 + ']' * 200000),            # RecursionError (NIT 2)
                ('a record nesting past the bound', json.dumps(deep(RE.SHOT_ROW_DEPTH - 1))),
                ('a record nesting 600 lists', json.dumps(deep(600))),                  # deeper than deepcopy goes
                ('a res too large for a float', json.dumps(dict(r0, record=dict(rec, res=[10 ** 400, 64])))),
                ('a scale too large for a float', json.dumps(dict(r0, record=dict(
                    rec, projection={'mm_per_px_face_ctr': 10 ** 400}))))):
            with self.subTest(label):
                self.refused(spec, self.cfg_with(fix.shot_file(None, (raw + '\n').encode() + line1)), ValueError,
                             self.LINE1)
        pin = fix.shot_file([deep(RE.SHOT_ROW_DEPTH - 2), r1])          # the deepest row the bound admits
        self.assertEqual(RE._depth(deep(RE.SHOT_ROW_DEPTH - 2), 99), RE.SHOT_ROW_DEPTH)
        try:
            got = RE.r3a_prebegin(spec, self.cfg_with(pin))['shots']
        except ValueError as e:
            self.fail(f'the deepest row the bound admits is refused: {str(e)[:120]}')
        self.assertEqual(sorted(got), ['ref1', 'ref2'])
        for v in (1, 0.25, 2.5e-1):                          # an int or a float: shape_body._scale's is_num
            with self.subTest(mm=v):
                pin = fix.shot_file([dict(r0, record=dict(rec, projection={'mm_per_px_face_ctr': v})), r1])
                self.assertEqual(RE.r3a_prebegin(spec, self.cfg_with(pin))['shots']['ref1']['projection'],
                                 {'mm_per_px_face_ctr': v})

    def test_the_reference_refusals(self):
        fix = self.r3a()
        spec = self.spec(fix)
        r0, r1 = fix.shot_row(fix.refs[0]), fix.shot_row(fix.refs[1])
        for rows, pattern in (
                ([r1], "mode 'r3a': reference ref1 has no row in the run's shot records (by its image_sha256)"),
                ([dict(r0, shot='ref2'), r1], "mode 'r3a': reference ref1's shot record is labelled for another "
                                              "reference"),
                ([r0, dict(r1, shot='ref1')], "mode 'r3a': reference ref2's shot record is labelled for another "
                                              "reference"),
                ([dict(r0, person_id='dev30601'), r1], "mode 'r3a': reference ref1's shot record is another "
                                                       "person's (meta.person_id)"),
                ([dict(r0, image_sha256=r1['image_sha256']), dict(r1, image_sha256=r0['image_sha256'])],
                 "mode 'r3a': reference ref1's shot record is labelled for another reference"),   # swapped keys
                # p24c_f2 (S2): exact text compares, no folding and no substring
                ([dict(r0, person_id='dev3060\uff10'), r1], "mode 'r3a': reference ref1's shot record is another "
                                                            "person's (meta.person_id)"),       # a full-width zero
                ([dict(r0, person_id='dev3060'), r1], "mode 'r3a': reference ref1's shot record is another "
                                                      "person's (meta.person_id)"),
                ([dict(r0, shot='ref\uff11'), r1], "mode 'r3a': reference ref1's shot record is labelled for another "
                                                   "reference"),                                  # a full-width one
                ([dict(r0, shot='r\u0435f1'), r1], "mode 'r3a': reference ref1's shot record is labelled for another "
                                                   "reference")):                                 # a Cyrillic e
            with self.subTest(pattern=pattern[:60]):
                self.refused(spec, self.cfg_with(fix.shot_file(rows)), ValueError, re.escape(pattern))


# ------------------------------------------------------------------------------------------------ C3 the pins
PROBE_PINS = r'''
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location('probe_r3a_pins', sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
heavy = sorted(n for n in sys.modules if n == 'numpy' or n.startswith('numpy.') or n in ('facelib', 'backend', 'r3a_faces',
               'r3a_gate', 'episode', 'server') or n.startswith('runner'))
print(json.dumps({'heavy': heavy, 'run': m.R3A_RUN, 'tag': m.R3A_LICENCE_TAG, 'file': m.MARKERS.__file__,
                  'v21': m.V21_PREFIX}))
'''
PROBE_FOREIGN = r'''
import importlib.util, json, sys, types
fake = types.ModuleType('r3a_markers')
fake.__file__ = '/elsewhere/r3a_markers.py'
fake.RUN, fake.LICENCE_TAG = 'not r3a', 'not the tag'
sys.modules['r3a_markers'] = fake
spec = importlib.util.spec_from_file_location('probe_r3a_pins', sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
print(json.dumps({'run': m.R3A_RUN, 'tag': m.R3A_LICENCE_TAG, 'fake_kept': sys.modules['r3a_markers'] is fake}))
'''
PROBE_MISSING = r'''
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location('probe_r3a_pins', sys.argv[1])
m = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m)
    out = 'loaded'
except FileNotFoundError:
    out = 'FileNotFoundError'
print(json.dumps({'out': out, 'left': sorted(n for n in sys.modules if n.startswith('r3a_pins_markers_'))}))
'''


def probe(src, *args):
    p = subprocess.run([sys.executable, '-I', '-B', '-c', src, *args], capture_output=True, text=True, timeout=120,
                       stdin=subprocess.DEVNULL)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


class TestPins(Case):
    def test_by_path_loads_no_numpy_facelib_or_scene_server(self):
        got = probe(PROBE_PINS, os.path.join(T.RUNNER, 'r3a_pins.py'))
        self.assertEqual(got['heavy'], [])
        self.assertEqual((got['run'], got['tag'], got['v21']), (M.RUN, M.LICENCE_TAG, 'identity_v21'))
        self.assertEqual(os.path.realpath(got['file']), os.path.realpath(os.path.join(T.RUNNER, 'r3a_markers.py')))
        self.assertIs(PINS.MARKERS, M)                              # in the package: the package's module

    def test_a_foreign_r3a_markers_module_is_not_used(self):
        got = probe(PROBE_FOREIGN, os.path.join(T.RUNNER, 'r3a_pins.py'))
        self.assertEqual(got, {'run': M.RUN, 'tag': M.LICENCE_TAG, 'fake_kept': True})

    def test_missing_markers_refuse_to_load(self):
        d = self.out('alone')
        os.makedirs(d)
        shutil.copyfile(os.path.join(T.RUNNER, 'r3a_pins.py'), os.path.join(d, 'r3a_pins.py'))
        self.assertEqual(probe(PROBE_MISSING, os.path.join(d, 'r3a_pins.py')), {'out': 'FileNotFoundError', 'left': []})

    def test_the_licence_pin_is_the_ruled_tag(self):
        g = dict(T.STANDIN_PINS)
        self.assertEqual(PINS.pin_problems(g), [])
        for tag, want in (('R3a runner test licence', 'is not r3a_markers.LICENCE_TAG'), ('test', 'may not be'),
                          (PINS.R2_LICENCE_TAG, 'may not be'), (M.LICENCE_TAG + ' ', 'without outer spaces')):
            self.assertTrue(any(want in p for p in PINS.pin_problems(dict(g, LICENCE_TAG_R3A=tag))), tag)
        with mock.patch.object(PINS, 'R3A_LICENCE_TAG', 'test'):
            self.assertTrue(any('r3a_markers.LICENCE_TAG is the test tag' in p for p in PINS.pin_problems(g)))
        self.assertEqual(PINS.V21_PREFIX, 'identity_v21')           # the quarantine's literal prefix
        self.assertTrue(M.library().startswith(PINS.V21_PREFIX))


# ------------------------------------------------------------------------------------------------ C4, C5 end to end
class NoTargetPlan(RE.FinalPlan):
    """P25 on P24c: P25's final plan without a target table. TestEpisode's episodes never submit, so the
    final step (the target's only reader) never runs; a full episode that did submit stops on its missing target."""

    def target_of(self, refs, meta, session_root):
        return None


class TestEpisode(Case):
    """An r3a episode end to end on the fake process ('claim_real'): the gate, the trusted start before the setup,
    the gated references, the refusals and their counts, the shot record's privacy.

    P25 on P24c: mode 'r3a' requires P25's final plan and the process's rebuild pair (open_session). These
    episodes open with a stand-in plan (NoTargetPlan on a stub eval shot under a patched pin) when the caller names
    none, and the fake keeps P25's fake pair (r3a_spec's fault); P25's own r3a tests (m4_submit_test.py TestStartOrder)
    run the final step."""

    def setUp(self):
        super().setUp()
        shot, pin = T.stub_eval_shot(self.out('eval_shot.json'))
        plan, real = NoTargetPlan((shot, pin)), RE.open_session

        def open_session(spec, cfg, store, drive=None, final_plan=None):
            return real(spec, cfg, store, drive, plan if final_plan is None and cfg.mode == 'r3a' else final_plan)
        for p in (mock.patch.object(T.PINS, 'EVAL_SHOT_R3A_SHA256', pin),
                  mock.patch.object(RE, 'open_session', open_session)):
            p.start()
            self.addCleanup(p.stop)

    def r3a_spec(self, fault=None, opening=None, setup=(), start='pool_mean', **over):
        """face_delta's task without its face.start_from setup (refused in r3a: test_a_start_from_setup_is_refused).
        start 'pool_mean': a full task (its references; the opening shows ref1); 'person': a small one (no reference
        image, so a text opening). The references' shot records (the run's shot records file) carry CANARY."""
        fix = self.r3a()
        path = self.task_file('small', FACE_DELTA, fault=dict({'priv': [], 'claim_real': True, 'p25': {'pair': True}},
                                                              **(fault or {})))
        kw = fix.spec_kw(template='mh:' + path, setup=list(setup), start=start, **over)
        if opening is None:
            opening = [{'user': [{'type': 'text', 'text': FACE_DELTA['instruction']},
                                 {'type': 'image', 'ref': 'ref1'}]}] if start == 'pool_mean' else \
                [{'user': FACE_DELTA['instruction']}]
        kw['opening'] = opening
        return fix, T.small_spec(FACE_DELTA, path, **kw)

    def test_the_start_the_refusals_and_privacy(self):
        """The trusted start: the pooled mean, then start_calls(start_seed, task_id)'s rows as one trusted
        transaction; turn -1 of the log holds the op's row, the start rows exactly, then the spec's setup rows
        exactly. The agent's refusals are counted; the shot record is in no message, log or result."""
        setup = [{'name': 'skin.set_redness', 'args': {'region': 'cheeks', 'share': 0.3}}]
        fix, spec = self.r3a_spec(setup=setup)
        cfg = self.cfg(mode='r3a', world='real')
        ep = RE.StepEpisode(spec, cfg, T.tok())
        sent, link_args = [], RE._link_args

        def spy(spec_, cfg_, refs_file, r3a_file):      # p24c_f1: what the episode process is given (refs.json)
            with open(refs_file, encoding='utf-8') as f:
                sent.append(json.load(f))
            return link_args(spec_, cfg_, refs_file, r3a_file)
        with mock.patch.object(RE, '_link_args', spy):
            try:
                ep.begin()
            except RE.InfraError as e:                 # P25 on P24c: an r3a episode whose trusted start did not run
                self.fail(f'the r3a episode did not open: {str(e)[:300]}')      # stops at p25start (SHOULD 5)
            finally:                                   # checked even when the process refuses its refs
                self.assertEqual(sent, [[dict(r, shot=fix.records[r['image_id']]) for r in spec['refs']]])
        self.assertIn(CANARY, json.dumps(sent))       # the records (and the canary) went to the process
        sess = ep.session
        try:
            self.assertEqual(sess.start_ref, fix.start_ref())
            self.assertEqual(sess.gated, fix.images)
            self.assertEqual(sess.messages[1]['content'][1]['sha256'], fix.images['ref1'])   # the gated bytes, shown
            call = ', '.join(f'{k}=1.0' for k in fit_keys())
            code = ("from chargen import _rpc\n"
                    "for name, f in (('start_from', lambda: cg.face.start_from()),\n"
                    f"                ('fit_measured', lambda: cg.face.fit_measured({call})),\n"
                    "                ('start_from', lambda: cg.face.start_from()),\n"
                    f"                ('trusted', lambda: _rpc.call('r3a_start_face', library='identity_v21', "
                    f"id='r3a_pool_mean', sha256='{fix.start['sha256']}'))):\n"
                    "    try:\n        f()\n        print('ACCEPTED', name)\n"
                    "    except Exception as e:\n        print('REFUSED', name, e)\n")
            ep.act_model(code_turn(code), gen_s=0.0)
        finally:
            r = ep.finish()
        self.assertIsNone(r['error'])
        (out,) = [m['content'] for m in r['messages'] if m['role'] == 'tool']
        self.assertIn('REFUSED start_from ' + SPROC.R3A_REFUSED['face.start_from'], out)
        self.assertIn('REFUSED fit_measured face.fit_measured is not available in this run; use the face.adjust_* '
                      'edits', out)
        self.assertIn('REFUSED trusted no call r3a_start_face', out)        # the agent's endpoint has no such call
        self.assertNotIn('ACCEPTED', out)
        self.assertEqual(r['refused_calls'], {'face.fit_measured': 1, 'face.start_from': 2})
        starts = [c for c in r['server_calls'] if c['name'] == 'r3a_start_face']
        self.assertEqual(len(starts), 1, starts)                   # the agent's attempt was refused, never logged
        self.assertEqual(starts[0]['turn'], -1)
        self.assertEqual(r['server_calls'].index(starts[0]), 0)    # before the setup's calls
        rows = full_start_rows(calls=setup)
        self.assertEqual(rows, full_start_rows())                  # skin.set_redness is no start draw
        self.assertEqual(len(rows), 8)         # skin 2 drawn + the tone offset's default (P6b), the eyes', the rig 4
        n = 1 + len(rows) + len(setup)
        self.assertEqual(r['server_calls'][:n], [{'turn': -1, 'name': 'r3a_start_face', 'args': fix.start_ref()}] +
                         logged(rows) + logged(setup))
        self.assertEqual(len(r['server_calls']), n)               # the agent's calls were all refused
        self.assertEqual(r['start_face'], dict(fix.start_ref(), kind='pool_mean', source='start_calls',
                                               rows_sha256=RE.rows_sha256(rows)))
        self.assertEqual(r['built'], ['env', 'expr', 'eyes', 'face', 'hair', 'skin'])   # backend.R3A_BUILT (rinfo)
        self.assertNotIn(CANARY, json.dumps(r, default=str))      # the shot record: in no message, log or result
        self.assertEqual(self.leftovers(), [])

    def test_the_record_of_an_r3a_episode(self):
        """The same run's result through the r3a record writer: written, with the refused-call counts and the final
        front in meta.runner, and no shot canary in any written file."""
        fix, spec = self.r3a_spec(fault={'h3': []})
        cfg = T.r3a_config('p24-test', 'stub', 1, M.LICENCE_TAG, base_dir=self.tmp, entry=T.FAKE_PROC,
                           close_timeout=30.0, start_timeout=120.0, op_timeout=120.0, **fix.cfg_kw())
        ep = RE.StepEpisode(spec, cfg, T.tok())
        with T.r3a_pinned():
            ep.begin()
            try:
                ep.act_model(code_turn("try:\n    cg.face.start_from()\nexcept Exception as e:\n"
                                       "    print('REFUSED', e)\n"), gen_s=0.0)
            finally:
                r = ep.finish()
        self.assertIsNone(r['error'])
        from PIL import Image
        import io
        buf = io.BytesIO()
        Image.new('RGB', (48, 64), (5, 6, 7)).save(buf, 'JPEG', quality=90)
        ff = {'bytes': buf.getvalue(), 'sha256': hashlib.sha256(buf.getvalue()).hexdigest()}
        r = with_p25_final(r, ff)
        with T.r3a_pinned():
            w = RR.RecordWriter(self.out('records'), cfg, mode='r3a', run_log=self.out('runlog.jsonl'))
            rec, why = w.add(r, spec, {'family': 'face_delta', 'recovery': None, 'env': {'class': 'studio'}},
                             final_front=ff)
            self.assertIsNone(why)
            self.assertIsNone(RR.check_record(rec, 'r3a'))
        self.assertEqual(rec['meta']['runner']['refused_calls'], {'face.start_from': 1})
        self.assertEqual(rec['meta']['runner']['final_front'], {'sha256': ff['sha256'], 'size': [48, 64]})
        self.assertEqual(rec['meta']['runner']['start_face'], {'kind': 'pool_mean', 'sha256': fix.start['sha256'],
                                                               'source': 'start_calls',
                                                               'rows_sha256': RE.rows_sha256(full_start_rows())})
        self.assertEqual(rec['meta']['runner']['built'], ['env', 'expr', 'eyes', 'face', 'hair', 'skin'])   # sorted
        self.assertEqual({k: rec['meta'][k] for k in M.MARKER_KEYS},
                         {'library': M.library(), 'run': M.RUN, 'sampler': M.SAMPLER})
        self.assertEqual(RR.verify_images(rec, w.run_dir), (True, ''))
        text = []
        for dp, _, fns in os.walk(w.run_dir):
            for fn in fns:
                if not fn.endswith('.jpg'):
                    with open(os.path.join(dp, fn), encoding='utf-8') as f:
                        text.append(f.read())
        self.assertNotIn(CANARY, '\n'.join(text))
        self.assertEqual(w.report()['refused_calls'], {'face.start_from': 1})

    def test_a_person_start_end_to_end(self):
        """R2g-a: a small task that starts from the task's own person face. The runner checks both gates before the
        process; the process registers the pooled mean and that person, and the trusted op loads the person at turn
        -1 through the people gate; the agent still cannot call it; the record carries {kind 'person', sha256} and no
        path or id of the start."""
        fix, spec = self.r3a_spec(fault={'h3': []}, start='person')
        cfg = T.r3a_config('p24-test', 'stub', 1, M.LICENCE_TAG, base_dir=self.tmp, entry=T.FAKE_PROC,
                           close_timeout=30.0, start_timeout=120.0, op_timeout=120.0, **fix.cfg_kw())
        ep = RE.StepEpisode(spec, cfg, T.tok())
        with T.r3a_pinned():
            ep.begin()
            sess = ep.session
            try:
                self.assertEqual((sess.start_ref, sess.start_kind), (fix.person_start_ref(), 'person'))
                with self.assertRaisesRegex(RL.RemoteError, 'runs once'):              # never a second start
                    sess.link.call('r3a_start_face', ref=fix.start_ref())
                # F4 (R2i-a patch 2): the call names no library or start id (the r3a writer deny-scans the agent's
                # text as the r3a export does; the twin test below keeps them); the op is refused by its name
                code = ("from chargen import _rpc\ntry:\n    _rpc.call('r3a_start_face', "
                        f"sha256='{fix.start['sha256']}')\n    print('ACCEPTED')\n"
                        "except Exception as e:\n    print('REFUSED', e)\n")
                ep.act_model(code_turn(code), gen_s=0.0)
            finally:
                r = ep.finish()
        self.assertIsNone(r['error'])
        (out,) = [m['content'] for m in r['messages'] if m['role'] == 'tool']
        self.assertIn('REFUSED no call r3a_start_face', out)
        starts = [c for c in r['server_calls'] if c['name'] == 'r3a_start_face']
        self.assertEqual(starts, [{'turn': -1, 'name': 'r3a_start_face', 'args': fix.person_start_ref()}])
        n = 1 + len(fix.person_rows)          # 17 Nov: the person's released state, as the runner read it
        self.assertEqual(r['server_calls'][:n], starts + logged(fix.person_rows))
        self.assertEqual(len(r['server_calls']), n)               # the agent's call was refused
        self.assertEqual(r['start_face'], dict(fix.person_start_ref(), kind='person', source='person',
                                               rows_sha256=fix.person_rows_sha256))
        self.assertNotIn(fix.person_state, json.dumps(r, default=str))
        self.assertNotIn(fix.block_dir, json.dumps(r, default=str))
        from PIL import Image
        import io
        buf = io.BytesIO()
        Image.new('RGB', (48, 64), (5, 6, 7)).save(buf, 'JPEG', quality=90)
        ff = {'bytes': buf.getvalue(), 'sha256': hashlib.sha256(buf.getvalue()).hexdigest()}
        r = with_p25_final(r, ff)
        with T.r3a_pinned():
            w = RR.RecordWriter(self.out('records_person'), cfg, mode='r3a', run_log=self.out('runlog_p.jsonl'))
            rec, why = w.add(r, spec, {'family': 'face_delta', 'recovery': None, 'env': {'class': 'studio'}},
                             final_front=ff)
            self.assertIsNone(why)
        self.assertEqual(rec['meta']['runner']['start_face'], {'kind': 'person', 'sha256': fix.face_sha256,
                                                               'source': 'person',
                                                               'rows_sha256': fix.person_rows_sha256})
        text = []
        for dp, _, fns in os.walk(w.run_dir):
            for fn in fns:
                if not fn.endswith('.jpg'):
                    with open(os.path.join(dp, fn), encoding='utf-8') as f:
                        text.append(f.read())
        self.assertNotIn(fix.person_state, '\n'.join(text))
        self.assertNotIn(fix.block_dir, '\n'.join(text))
        self.assertEqual(self.leftovers(), [])

    def test_a_person_start_record_that_names_the_start_is_refused(self):
        """F4 (R2i-a patch 2, 17 Nov ruling): the twin of test_a_person_start_end_to_end's agent call WITH the library
        and the start id. The op is refused by its name, and the r3a writer refuses the record with 'deny' (the agent's
        text names them; the r3a export's deny-scan) and writes nothing."""
        fix, spec = self.r3a_spec(fault={'h3': []}, start='person')
        cfg = T.r3a_config('p24-test', 'stub', 1, M.LICENCE_TAG, base_dir=self.tmp, entry=T.FAKE_PROC,
                           close_timeout=30.0, start_timeout=120.0, op_timeout=120.0, **fix.cfg_kw())
        ep = RE.StepEpisode(spec, cfg, T.tok())
        with T.r3a_pinned():
            ep.begin()
            try:
                code = ("from chargen import _rpc\ntry:\n    _rpc.call('r3a_start_face', library='identity_v21', "
                        f"id='r3a_pool_mean', sha256='{fix.start['sha256']}')\n    print('ACCEPTED')\n"
                        "except Exception as e:\n    print('REFUSED', e)\n")
                ep.act_model(code_turn(code), gen_s=0.0)
            finally:
                r = ep.finish()
        self.assertIsNone(r['error'])
        (out,) = [m['content'] for m in r['messages'] if m['role'] == 'tool']
        self.assertIn('REFUSED no call r3a_start_face', out)
        from PIL import Image
        buf = io.BytesIO()
        Image.new('RGB', (48, 64), (5, 6, 7)).save(buf, 'JPEG', quality=90)
        ff = {'bytes': buf.getvalue(), 'sha256': hashlib.sha256(buf.getvalue()).hexdigest()}
        r = with_p25_final(r, ff)                 # P25 S2/NIT 2: refused by 'deny', not by the final step
        with T.r3a_pinned():
            w = RR.RecordWriter(self.out('records_named'), cfg, mode='r3a', run_log=self.out('runlog_n.jsonl'))
            self.assertEqual(w.add(r, spec, {'family': 'face_delta', 'recovery': None, 'env': {'class': 'studio'}},
                                   final_front=ff), (None, 'deny'))
        self.assertEqual((w.counts['written'], w.counts['excluded']), (0, {'deny': 1}))
        self.assertFalse(os.path.lexists(w.records_path))
        self.assertEqual(os.listdir(w.images_dir), [])
        self.assertEqual(self.leftovers(), [])

    def test_a_served_reference_that_is_not_the_gated_one(self):
        from PIL import Image
        fix = self.r3a()
        swap = os.path.join(fix.root, 'swapped.png')
        Image.new('RGB', tuple(fix.refs[0]['size']), (9, 9, 9)).save(swap)
        _, spec = self.r3a_spec(fault={'swap_ref': {'ref1': swap}})
        with self.assertRaisesRegex(RE.InfraError, 'reference ref1 is not the image the R3a gate checked'):
            RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
        self.assertEqual(self.leftovers(), [])

    def test_a_refused_start_refuses_the_episode(self):
        _, spec = self.r3a_spec(fault={'r3a_start_error': 'planted start failure'})
        with self.assertRaisesRegex(RuntimeError, 'r3a_start_face refused'):
            RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
        self.assertEqual(self.leftovers(), [])

    def test_the_start_is_refused_once_the_agent_is_served(self):
        """The trusted op runs before the agent attaches: one call or cell served first (the document still empty)
        and the start is refused, so the episode is."""
        for first in ('call', 'cell', 'bad_call'):
            with self.subTest(first=first):
                _, spec = self.r3a_spec(fault={'agent_first': first})
                with self.assertRaisesRegex(RuntimeError, 'before the setup and the agent'):
                    RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
                self.assertEqual(self.leftovers(), [])

    def test_a_start_reply_naming_another_face(self):
        for fault in ({'r3a_start_other': True}, {'r3a_start_reply': {'ref': None}},
                      {'r3a_start_reply': {'ref': {'library': 'identity_v21', 'id': 'other', 'sha256': 'e' * 64}}}):
            with self.subTest(fault=fault):
                _, spec = self.r3a_spec(fault=fault)
                with self.assertRaisesRegex(RuntimeError, 'loaded another face than the start ref'):
                    RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
                self.assertEqual(self.leftovers(), [])

    def test_the_start_document_reaches_the_hook(self):
        """17 Nov: the trusted op places the face through backend.load_face, so after turn -1 gen['load_face']
        holds the start face (the rebuild replays it from there), and attach(on_start=) gets the start document once,
        after the start committed: the face ref, the start rows exactly as applied and logged, their rows_sha256 (the
        record's). A hook that raises refuses the episode."""
        for start in ('pool_mean', 'person'):
            with self.subTest(start=start):
                out = self.out(f'start_doc_{start}.jsonl')
                fix, spec = self.r3a_spec(fault={'start_doc_out': out}, start=start)
                ep = RE.StepEpisode(spec, self.cfg(mode='r3a', world='real'), T.tok())
                ep.begin()
                r = ep.finish()
                self.assertIsNone(r['error'])
                self.assertTrue(os.path.isfile(out), 'on_start was never called')
                with open(out, encoding='utf-8') as f:
                    docs = [json.loads(x) for x in f]
                self.assertEqual(len(docs), 1)
                d = docs[0]
                ref = r['server_calls'][0]['args']
                self.assertEqual(r['server_calls'][0]['name'], 'r3a_start_face')
                self.assertEqual((d['face'], d['gen_load_face'], d['mode']), (ref, ref, 'agent'))
                n = len(d['rows'])
                self.assertEqual(r['server_calls'][1:1 + n], logged(d['rows']))
                self.assertEqual(d['rows_sha256'], RE.rows_sha256(d['rows']))
                self.assertEqual(d['rows_sha256'], r['start_face']['rows_sha256'])
                self.assertGreater(n, 0)
                self.assertEqual((d['version'] >= 1, d['tx_open']), (True, False))    # after the start's commit
                if start == 'person':
                    self.assertEqual(d['rows'], fix.person_rows)
                self.assertEqual(self.leftovers(), [])
        _, spec = self.r3a_spec(fault={'on_start_error': 'planted: a malformed start document'})
        with self.assertRaisesRegex(RuntimeError, 'r3a_start_face refused'):
            RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
        self.assertEqual(self.leftovers(), [])

    def test_a_backend_not_built_with_env_is_refused(self):
        """P24c on P3: mode 'r3a''s episode process builds backend.R3A_BUILT; a process whose backend built
        without 'env' (or another set than the R3A_BUILT it reports) is refused right after rinfo, before the trusted
        start, the setup or any turn, and the process is closed."""
        for built, want in ((['eyes', 'face', 'skin'], RE.R3A_ENV_TEXT), (['face'], RE.R3A_ENV_TEXT),
                            (['env', 'face'], "mode 'r3a': the episode's backend built ['env', 'face'], not "
                                              "backend.R3A_BUILT ['env', 'expr', 'eyes', 'face', 'hair', 'skin']"),
                            (['env', 'eyes', 'face', 'hair', 'skin'],
                             "mode 'r3a': the episode's backend built ['env', 'eyes', 'face', 'hair', 'skin'], not "
                             "backend.R3A_BUILT")):
            with self.subTest(built=built):
                _, spec = self.r3a_spec(fault={'built': built})
                with mock.patch.object(RE, 'session_class', side_effect=AssertionError('a session was made')):
                    with self.assertRaises(RuntimeError) as cm:
                        RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
                self.assertTrue(str(cm.exception).startswith(want), str(cm.exception))
                self.assertEqual(self.leftovers(), [])

    def test_a_process_whose_r3a_built_has_no_env_does_not_start(self):
        """scene_proc refuses to start mode 'r3a' when backend.R3A_BUILT is missing or lacks env (R3A_BUILT_TEXT,
        before any worker); the runner's open fails and leaves nothing behind."""
        for bad in (['face', 'eyes', 'skin'], None):
            with self.subTest(r3a_built=bad):
                _, spec = self.r3a_spec(fault={'r3a_built': bad})
                with mock.patch.object(RE, 'session_class', side_effect=AssertionError('a session was made')):
                    with self.assertRaises(Exception) as cm:
                        RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
                self.assertNotIsInstance(cm.exception, AssertionError, str(cm.exception)[:300])
                self.assertEqual(self.leftovers(), [])

    def test_the_setup_calls_go_to_start_calls(self):
        """17 Nov ruling: start_calls(start_seed, task_id, calls, built), calls the spec's setup rows: a setup that sets
        skin.set_tone and the env (env.clear_lights, a key light) leaves out the drawn tone and P3's studio rig, so the
        start rows are the draws start_calls leaves for those calls; the setup rows follow them exactly, once."""
        setup = [{'name': 'skin.set_tone', 'args': {'tone': 'T2_medium'}}] + copy.deepcopy(T.PERSON_ENV_ROWS[:2])
        rows = full_start_rows(calls=setup)
        self.assertEqual([x['name'] for x in rows], ['skin.set_texture', 'skin.set_tone_offset',
                                                     'eyes.set_sclera_brightness'])
        fix, spec = self.r3a_spec(setup=setup)
        ep = RE.StepEpisode(spec, self.cfg(mode='r3a', world='real'), T.tok())
        ep.begin()
        r = ep.finish()
        self.assertIsNone(r['error'])
        self.assertEqual(r['server_calls'], [{'turn': -1, 'name': 'r3a_start_face', 'args': fix.start_ref()}] +
                         logged(rows) + logged(setup))
        self.assertEqual(r['start_face']['rows_sha256'], RE.rows_sha256(rows))
        self.assertEqual(self.leftovers(), [])

    def test_the_start_rows_follow_the_seed_and_task(self):
        """A full start's rows are fixed by (start_seed, task_id) (R2g-a's family_check reads them from turn -1):
        another seed or another task id gives that pair's start_calls rows, and the reply's rows_sha256 is theirs."""
        base = full_start_rows()
        seed = next(x for x in range(1, 200) if full_start_rows(seed=x) != base)
        task = next(f't{x}' for x in range(1, 200) if full_start_rows(task_id=f't{x}') != base)
        for over, rows in ((dict(start_seed=seed), full_start_rows(seed=seed)),
                           (dict(task_id=task), full_start_rows(task_id=task))):
            with self.subTest(over=over):
                self.assertNotEqual(rows, base)
                fix, spec = self.r3a_spec()
                spec.update(over)
                ep = RE.StepEpisode(spec, self.cfg(mode='r3a', world='real'), T.tok())
                ep.begin()
                r = ep.finish()
                self.assertIsNone(r['error'])
                self.assertEqual(r['server_calls'][1:1 + len(rows)], logged(rows))
                self.assertEqual(r['start_face']['rows_sha256'], RE.rows_sha256(rows))
                self.assertEqual(self.leftovers(), [])

    def test_a_start_reply_with_other_rows_is_refused(self):
        """The runner checks the op's reply: the rows' source must be the start's, rows_sha256 a sha256 and, for a
        person start, the one the runner read from the block folder."""
        one = [{'name': 'skin.set_tone', 'args': {'tone': 'T2_medium'}}]
        cases = [('pool_mean', {'source': 'person'}), ('pool_mean', {'rows_sha256': 'X' * 64}),
                 ('pool_mean', {'rows_sha256': None}), ('person', {'source': 'start_calls'}),
                 ('person', {'rows_sha256': '0' * 64}),
                 # 17 Nov: the start document; rows that are not their rows_sha256, not [{name, args}], or (a
                 # person start) not the rows the runner read
                 ('pool_mean', {'rows': one}), ('pool_mean', {'rows': None}), ('pool_mean', {'rows': [['x', {}]]}),
                 ('pool_mean', {'rows': [['x', {}]], 'rows_sha256': RE.rows_sha256([['x', {}]])}),
                 ('pool_mean', {'rows': [{'name': 'x', 'args': {}, 'extra': 1}],
                                'rows_sha256': RE.rows_sha256([{'name': 'x', 'args': {}, 'extra': 1}])}),
                 ('person', {'rows': [], 'rows_sha256': RE.rows_sha256([])})]
        for start, reply in cases:
            with self.subTest(start=start, reply=reply):
                _, spec = self.r3a_spec(fault={'r3a_start_reply': reply}, start=start)
                with self.assertRaisesRegex(RuntimeError, "applied other start rows than the run's"):
                    RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
                self.assertEqual(self.leftovers(), [])

    def test_references_are_published_verbatim(self):
        """The 17 Nov ruling: in mode 'r3a' the episode process publishes each reference's file as it is (no re-strip,
        no re-encode): the agent's file is byte-equal to the laptop's. A dev episode re-strips as before."""
        fix = self.r3a()
        _, spec = self.r3a_spec()
        try:
            sess, info = RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
        except RuntimeError as e:
            self.fail(f'the r3a episode did not open: {e}')
        try:
            self.assertEqual(len(info['refs']), 2)
            for r in info['refs']:
                src = next(x['file'] for x in fix.refs if x['image_id'] == r['image_id'])
                with open(r['path'], 'rb') as f, open(src, 'rb') as g:
                    got, want = f.read(), g.read()
                self.assertEqual(got, want, r['image_id'])
                self.assertNotEqual(T.pngstrip().strip(want), want)     # a re-strip here would have changed them
                self.assertNotEqual(os.path.basename(r['path']), os.path.basename(src))   # a random name still
        finally:
            sess.close()
        raw = os.path.join(fix.root, 'plain.png')         # a PNG with a text chunk: dev strips it
        from PIL import Image, PngImagePlugin
        meta = PngImagePlugin.PngInfo()
        meta.add_text('Memory', '512M')
        Image.new('RGB', tuple(fix.refs[0]['size']), (9, 9, 9)).save(raw, pnginfo=meta)
        path = self.task_file('small', FACE_DELTA)
        spec = T.small_spec(FACE_DELTA, path, refs=[{k: fix.refs[0][k] for k in ('image_id', 'view', 'size')}])
        spec['refs'][0]['file'] = raw
        try:
            sess, info = RE.open_session(spec, self.cfg(), RE.ImageStore())
        except RuntimeError as e:
            self.fail(f'the dev episode did not open: {e}')
        try:
            with open(info['refs'][0]['path'], 'rb') as f, open(raw, 'rb') as g:
                got, src = f.read(), g.read()
            self.assertEqual(got, T.pngstrip().strip(src))
            self.assertNotEqual(got, src)
        finally:
            sess.close()
        self.assertEqual(self.leftovers(), [])

    def test_a_reference_the_process_cannot_publish_verbatim(self):
        """The episode process checks again as it publishes (its file against image_sha256, and strip()'s chunks):
        a mismatch is a HarnessError, and no session is left."""
        fix = self.r3a()
        other = os.path.join(fix.root, 'other.png')
        T.stripped_png(other, fix.refs[0]['size'], (7, 7, 7))
        _, spec = self.r3a_spec(fault={'swap_bytes': {'ref1': other}})
        with mock.patch.object(RE, 'session_class', side_effect=AssertionError('a session was made')):
            with self.assertRaises(Exception) as cm:
                RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
        self.assertIsInstance(cm.exception, RE.HarnessError, str(cm.exception)[:300])
        self.assertEqual(str(cm.exception), "the episode process refused to publish a reference verbatim (reference "
                                            "ref1: its bytes are not its image_sha256 (published verbatim))")
        self.assertEqual(self.leftovers(), [])

    def test_a_process_publishing_references_another_way_is_refused(self):
        _, spec = self.r3a_spec(fault={'reference_publish': 'strip'})
        with mock.patch.object(RE, 'session_class', side_effect=AssertionError('a session was made')):
            with self.assertRaises(RuntimeError) as cm:
                RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
        self.assertEqual(str(cm.exception), "the episode publishes references by 'strip', not 'verbatim' (mode 'r3a'; "
                                            "the 17 Nov ruling)")
        self.assertEqual(self.leftovers(), [])

    def lib_fixture(self):
        """A stand-in for R2g-a's proto/chargen_r3a: proto/chargen with a marker attribute in its __init__."""
        root = self.out(f'chargen_r3a_{len(os.listdir(self.tmp))}')
        shutil.copytree(os.path.join(T.ROOT, 'design', 'primitives', 'proto', 'chargen'), root,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        with open(os.path.join(root, '__init__.py'), 'a', encoding='utf-8') as f:
            f.write("\nR3A_VIEW_FIXTURE = 'r3a tree'\n")
        return root

    def test_the_r3a_library_view(self):
        """R2g-a's R3a help overlay: an r3a episode's agent imports the r3a view's tree as chargen (the
        package name unchanged); the result carries library_view 'r3a'. A dev episode is served proto/chargen."""
        code = "import chargen\nprint('VIEW', getattr(chargen, 'R3A_VIEW_FIXTURE', 'full tree'))\n"
        fix, spec = self.r3a_spec(fault={'r3a_lib': self.lib_fixture()})
        ep = RE.StepEpisode(spec, self.cfg(mode='r3a', world='real'), T.tok())
        try:
            ep.begin()
        except RuntimeError as e:
            self.fail(f'the r3a episode did not open: {e}')
        try:
            ep.act_model(code_turn(code), gen_s=0.0)
        finally:
            r = ep.finish()
        self.assertIsNone(r['error'])
        (out,) = [m['content'] for m in r['messages'] if m['role'] == 'tool']
        self.assertIn('VIEW r3a tree', out)
        self.assertEqual(r['library_view'], 'r3a')
        path = self.task_file('small', FACE_DELTA, fault={'r3a_lib': self.lib_fixture()})
        ep = RE.StepEpisode(T.small_spec(FACE_DELTA, path), self.cfg(), T.tok())
        ep.begin()
        try:
            ep.act_model(code_turn(code), gen_s=0.0)
        finally:
            r = ep.finish()
        self.assertIsNone(r['error'])
        (out,) = [m['content'] for m in r['messages'] if m['role'] == 'tool']
        self.assertIn('VIEW full tree', out)
        self.assertEqual(r['library_view'], 'full')
        self.assertEqual(self.leftovers(), [])

    def test_a_process_serving_another_library_view_is_refused(self):
        """rinfo's library_view must be 'r3a' in mode 'r3a' and 'full' otherwise, before the trusted start."""
        _, spec = self.r3a_spec(fault={'library_view': 'full'})
        with mock.patch.object(RE, 'session_class', side_effect=AssertionError('a session was made')):
            with self.assertRaises(RuntimeError) as cm:
                RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
        self.assertEqual(str(cm.exception), "the episode serves the library view 'full', not 'r3a' (mode 'r3a'; "
                                            "R2g-a's R3a help overlay)")
        path = self.task_file('small', FACE_DELTA, fault={'library_view': 'r3a'})
        with self.assertRaises(RuntimeError) as cm:
            RE.open_session(T.small_spec(FACE_DELTA, path), self.cfg(), RE.ImageStore())
        self.assertEqual(str(cm.exception), "the episode serves the library view 'r3a', not 'full' (mode 'dev'; "
                                            "R2g-a's R3a help overlay)")
        self.assertEqual(self.leftovers(), [])

    def test_a_start_from_setup_is_refused(self):
        """The refusal sits at the outermost handle: a task whose setup starts from a document start pool (R2's small tasks)
        cannot open in r3a."""
        _, spec = self.r3a_spec(setup=FACE_DELTA['start'])
        self.assertEqual(spec['setup'][0]['name'], 'face.start_from')
        with self.assertRaisesRegex(Exception, 'face.start_from is not available in this run'):
            RE.open_session(spec, self.cfg(mode='r3a', world='real'), RE.ImageStore())
        self.assertEqual(self.leftovers(), [])

    def test_dev_has_no_trusted_op(self):
        path = self.task_file('small', FACE_DELTA)
        sess, _ = RE.open_session(T.small_spec(FACE_DELTA, path), self.cfg(), RE.ImageStore())
        try:
            with self.assertRaisesRegex(RL.RemoteError, 'r3a_start_face runs in mode'):
                sess.link.call('r3a_start_face', ref=self.r3a().start_ref())
            st = sess.link.call('state')
            self.assertEqual(st['refused_calls'], {})
            info = sess.link.call('rinfo')
            self.assertEqual(info['built'], ['face'])          # P24c: dev builds default_built
            self.assertEqual(info['r3a_built'], ['env', 'expr', 'eyes', 'face', 'hair', 'skin'])   # reported, not built
        finally:
            sess.close()


PROBE_R1 = r'''
import json, os, sys, importlib.util
root, tmp = sys.argv[1:3]
opened = []
sys.addaudithook(lambda e, a: opened.append(os.fsdecode(a[0])) if e == 'open' and a and isinstance(a[0], (str, bytes))
                 else None)
spec = importlib.util.spec_from_file_location('runner_scene_proc', os.path.join(root, 'runner', 'scene_proc.py'))
SP = importlib.util.module_from_spec(spec)
sys.modules['runner_scene_proc'] = SP
spec.loader.exec_module(SP)
EP, B, K, S = SP._import_scene()
rule, G = SP.label_open_rule(), SP._LABEL_GUARD
n0 = len(opened)
G['armed'] += 1
try:                                  # cold: the first start_calls of this process, then another seed and task
    rows, rec = EP.start_calls(12345, 'task_r1', (), built=B.R3A_BUILT)
    rows2, _ = EP.start_calls(2 ** 64 - 1, 'task_r1b', (), built=B.R3A_BUILT)
finally:
    G['armed'] -= 1
during = opened[n0:]
out = {'hits': G['hits'], 'built': list(B.R3A_BUILT), 'names': [n for n, _ in rows], 'names2': [n for n, _ in rows2],
       'rec': sorted(rec), 'env': rec.get('env'), 'label_opened': sum(map(rule, during)), 'n_opened': len(during)}
p = os.path.join(tmp, 'presets_meta.json')      # the positive control: a label path opened while armed counts
with open(p, 'w') as f:
    f.write('{}')
G['armed'] += 1
try:
    with open(p) as f:
        f.read()
finally:
    G['armed'] -= 1
out['control_hits'] = G['hits']
os.remove(p)
print(json.dumps(out))
'''


PROBE_BLAS = r'''
import json, os, sys
os.environ['OPENBLAS_NUM_THREADS'] = '4'
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.pop(k, None)
sys.path.insert(0, sys.argv[1])
import runner.episode as RE
before = {k: os.environ.get(k) for k in RE.R3A_BLAS_ENV}
F = RE.r3a_module('r3a_faces')
TGT = RE.r3a_module('r3a_target')
print(json.dumps({'before': before, 'after': {k: os.environ.get(k) for k in RE.R3A_BLAS_ENV},
                  'mods': [F.__name__, TGT.__name__], 'same': RE.r3a_module('r3a_faces') is F}))
'''


class TestBlasPins(Case):
    def test_an_r3a_import_leaves_no_blas_pin(self):
        """Review SHOULD 4: runner.r3a_faces and runner.r3a_target set OPENBLAS/OMP/MKL_NUM_THREADS=1 at import; the
        runner imports them through r3a_module, which puts the three variables back as they were (set or unset), so the
        runner's later children never inherit one BLAS thread from an r3a episode."""
        p = subprocess.run([sys.executable, '-I', '-B', '-c', PROBE_BLAS, T.ROOT], capture_output=True, text=True,
                           timeout=300, stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        got = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(got['before'], {'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': None, 'MKL_NUM_THREADS': None})
        self.assertEqual(got['after'], got['before'])
        self.assertEqual(got['mods'], ['runner.r3a_faces', 'runner.r3a_target'])
        self.assertTrue(got['same'])
        src = inspect.getsource(RE)
        self.assertNotIn('from . import r3a_faces', src)
        self.assertNotIn('from . import r3a_target', src)


class TestLabelFree(Case):
    def test_start_calls_with_r3a_built_opens_no_label_file(self):
        """R-1 (agreed with R2g-a, who no longer checks full start rows at build time): the trusted start's
        rows come from scene_server's start_calls with backend.R3A_BUILT; run cold under scene_proc's label guard and
        a full audit of every open, it opens no label file (presets_meta, u9_labels, identities/PR states, pool_cache,
        the quarantine, a library state file). The control: a label path opened under the guard is counted."""
        p = subprocess.run([sys.executable, '-I', '-B', '-c', PROBE_R1, T.ROOT, self.tmp], capture_output=True,
                           text=True, timeout=600, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
                                    OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        got = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(got['built'], ['face', 'eyes', 'skin', 'env', 'hair', 'expr'])     # backend.R3A_BUILT
        self.assertEqual(got['names'][:4], ['skin.set_texture', 'skin.set_tone', 'skin.set_tone_offset',
                                            'eyes.set_sclera_brightness'])          # P6b: the tone offset's default
        self.assertEqual(len(got['names']), 8)
        self.assertTrue(all(n.startswith('env.') for n in got['names'][4:]), got['names'])   # the studio rig last
        self.assertEqual(got['names2'], got['names'])
        self.assertEqual(got['env'], {'rig': 'studio', 'explicit': []})
        self.assertEqual((got['hits'], got['label_opened']), (0, 0))
        self.assertEqual(got['control_hits'], 1)


class Doc:
    def __init__(self, face_start=None, edits=0):
        self.face_start, self.edits, self.applied = face_start, edits, []

    def n_face_edits(self):
        return self.edits

    def program(self, names):
        return [(n, dict(kw)) for n, kw in self.applied if n.split('.', 1)[0] in names]


class TestStartOp(unittest.TestCase):
    """C5 unit: r3a_start_face loads either registered face (the pooled mean or the task's person) through its own
    gate kind, then applies the start rows as one trusted transaction labelled 'start' (start_calls' rows for
    the pooled mean, the person's released state for a person), logged after its own row; the whole op runs under the
    label-free audit. Its refusals before the face leave the backend and the log as they were."""
    F = types.SimpleNamespace(LIBRARY_NAME='identity_v21', POOL_MEAN_FACE='r3a_pool_mean')
    REG = {'r3a_pool_mean': {'path': '/x', 'sha256': 'a' * 64, 'recipe_sha256': 'b' * 64},
           'dev30600': {'path': '/y', 'sha256': 'c' * 64, 'recipe_sha256': 'd' * 64, 'block': 'dev30600-dev30624'}}
    REF = {'library': 'identity_v21', 'id': 'r3a_pool_mean', 'sha256': 'a' * 64}
    PREF = {'library': 'identity_v21', 'id': 'dev30600', 'sha256': 'c' * 64}
    ROWS = [('skin.set_texture', {'index': 2}), ('eyes.set_sclera_brightness', {'gain': 1.0})]
    PROWS = [{'name': 'skin.set_tone', 'args': {'tone': 'T2_medium'}},
             {'name': 'skin.set_redness', 'args': {'region': 'cheeks', 'share': 0.4}},     # skin, but no start draw
             {'name': 'camera.set_lens', 'args': {'focal_mm': 85.0}}]
    CALLS = {'source': 'start_calls', 'seed': 7, 'episode_id': 'task_7', 'calls': []}
    BUILT = ('face', 'eyes', 'skin', 'env')
    DRAWS = {'skin': ('skin.set_texture', 'skin.set_tone'), 'eyes': ('eyes.set_sclera_brightness',)}

    def person_conf(self, rows=None):
        rows = copy.deepcopy(self.PROWS if rows is None else rows)
        return {'source': 'person', 'rows': rows, 'rows_sha256': RE.rows_sha256(rows)}

    def make(self, gate_error=None, loaded=None, update_error=None, row_error=None, commit=True, opens=None,
             calls_first=True, load_error=None, look_problem=None, **srv):
        events = []
        served = {'n': 0}
        self.looks = []                             # the rows the start-look check was given

        class Gate:
            def __init__(self, kind):
                self.kind = kind

            def check(self, kind, subject):
                events.append(('gate', self.kind, kind, copy.deepcopy(subject)))
                if gate_error:
                    raise GATE.GateRefused(gate_error)

        class Face:
            def load(self, library, face_id, replay=False, sha256=None):
                events.append(('load', library, face_id, sha256))
                if load_error:
                    raise load_error
                return types.SimpleNamespace(ref=dict(loaded or {'library': library, 'id': face_id,
                                                                 'sha256': sha256}))

        b = types.SimpleNamespace(face=Face(), gen={}, live=None, built=set(self.BUILT), mode='agent', load_modes=[])

        def update_face():
            events.append(('update', copy.deepcopy(b.gen)))
            if update_error:
                raise update_error
            b.live = types.SimpleNamespace(key='k')
        b.update_face = update_face

        def load_face(face_id, library=None, sha256=None, replay=False):     # BlenderBackend.load_face's steps
            b.load_modes.append((b.mode, replay))
            if b.mode not in ('generator', 'rebuild'):
                raise RuntimeError('doc.load_face is not available to the agent (stand-in)')
            lf = b.face.load(library, face_id, replay=bool(replay) or b.mode == 'rebuild', sha256=sha256)
            old = b.gen.get('load_face')
            b.gen['load_face'] = dict(lf.ref)
            try:
                b.update_face()
            except Exception:
                if old is None:
                    b.gen.pop('load_face', None)
                else:
                    b.gen['load_face'] = old
                raise
            return {'face': lf.ref['id']}
        b.load_face = load_face
        s = types.SimpleNamespace(tx=None, version=0, doc=Doc(), undo_stack=['before'])
        for k, v in srv.items():
            setattr(s if k in ('tx', 'version') else s.doc, k, v)

        class Ep:
            server, backend, start_info = s, b, None

            def begin(self, label):
                events.append(('begin', label, served.get('trusted')))
                s.tx = {'label': label}

            def call(self, name, /, **kw):
                events.append(('call', name, copy.deepcopy(kw), served.get('trusted')))
                if opens:
                    with (opens() if callable(opens) else open(opens, 'rb')):     # a callable opens its own way
                        pass
                if row_error and name == row_error:
                    return {'error': f'{name}: planted'}
                s.doc.applied.append((name, dict(kw)))
                return {'ok': True}

            def end(self, ok, abnormal=None):
                events.append(('end', ok))
                s.tx = None
                if ok and commit:
                    s.version += 1
                return {'ok': bool(ok and commit), 'status': 'planted: not committed'}

        def start_calls(seed, episode_id, calls=(), *, built):
            events.append(('start_calls', seed, episode_id, tuple(calls), tuple(sorted(built))))
            head = [(str(n), dict(kw)) for n, kw in calls] if calls_first else []    # start_calls: the calls first
            return head + copy.deepcopy(self.ROWS), {'skin': 'drawn'}
        def start_look_problem(calls):              # prim/skin.start_look_problem's stand-in (None: a start look)
            self.looks.append(copy.deepcopy(calls))
            return look_problem
        EPm = types.SimpleNamespace(start_calls=start_calls, START_DRAWS=dict(self.DRAWS),
                                    SKIN=types.SimpleNamespace(start_look_problem=start_look_problem))
        gates = {'pool_mean': Gate('pool_mean'), 'person': Gate('person')}
        return Ep(), gates, events, served, EPm

    def start(self, ep, gates, ref, acc=None, served=None, reg=None, conf=None, EPm=None):
        if conf is None:
            conf = self.person_conf() if isinstance(ref, dict) and ref.get('id') == 'dev30600' else self.CALLS
        r3a = {'registry': copy.deepcopy(reg or self.REG), 'gates': gates, 'faces': self.F,
               'start_rows': copy.deepcopy(conf)}
        return SPROC.r3a_start_face(ep, copy.deepcopy(ref), r3a, [] if acc is None else acc,
                                    served if served is not None else {'n': 0}, EPm)

    def test_the_start(self):
        ep, gates, events, served, EPm = self.make()
        acc = []
        try:
            got = self.start(ep, gates, self.REF, acc, served, EPm=EPm)
        except Exception as e:                      # noqa: BLE001 - a refusal or error is a failed check here
            self.fail(f'the start failed: {type(e).__name__}: {e}')
        rows = [{'name': n, 'args': kw} for n, kw in self.ROWS]
        self.assertEqual(got, {'face': 'r3a_pool_mean', 'library': 'identity_v21', 'sha256': 'a' * 64,
                               'kind': 'pool_mean', 'key': 'k', 'source': 'start_calls',
                               'rows_sha256': RE.rows_sha256(rows), 'n_rows': 2, 'ref': self.REF, 'rows': rows})
        self.assertEqual(ep.backend.gen, {'load_face': self.REF})
        self.assertEqual(SPROC.start_document(got), (self.REF, rows, RE.rows_sha256(rows)))   # P25's set_start
        # 17 Nov: the face went through backend.load_face, in the generator mode for that one call only
        self.assertEqual((ep.backend.load_modes, ep.backend.mode), ([('generator', False)], 'agent'))
        self.assertEqual(acc, [{'tx': 'setup', 'name': 'r3a_start_face', 'kwargs': self.REF}] +
                         [{'tx': 'start', 'name': n, 'kwargs': kw} for n, kw in self.ROWS])
        self.assertEqual(events, [('gate', 'pool_mean', 'pool_mean', {'face_sha256': 'a' * 64,
                                                                      'recipe_sha256': 'b' * 64, 'image_sha256': []}),
                                  ('load', 'identity_v21', 'r3a_pool_mean', 'a' * 64),
                                  ('update', {'load_face': self.REF}),
                                  ('start_calls', 7, 'task_7', (), tuple(sorted(self.BUILT))),
                                  ('begin', 'start', True),
                                  ('call', 'skin.set_texture', {'index': 2}, True),
                                  ('call', 'eyes.set_sclera_brightness', {'gain': 1.0}, True),
                                  ('end', True)])
        self.assertEqual((served['n'], served['trusted']), (0, False))      # never served, the flag off again
        self.assertEqual(ep.server.undo_stack, [])                            # the undo floor
        self.assertEqual(ep.start_rows, self.ROWS)                            # what a build script keeps
        self.assertEqual(ep.start_info, {'skin': 'drawn', 'source': 'start_calls', 'version': 1, 'n_calls': 2})
        with self.assertRaisesRegex(SPROC.R3aStartRefused, 'runs once'):                # a second start
            self.start(ep, gates, self.REF, acc, served, EPm=EPm)
        self.assertEqual(len(acc), 3)

    def test_an_exception_in_load_face_restores_the_agent_mode(self):
        """17 Nov (fail safe, (a)): the generator mode is the trusted op's for its one load_face call; an exception
        inside it (the authority's load, update_face) or another face loaded leaves the backend in 'agent' mode with no
        load record, and the op refused. (b) After a start, the agent's doc.load_face still refuses."""
        for kw, err in ((dict(load_error=ValueError('planted: the authority refuses')), ValueError),
                        (dict(update_error=RuntimeError('planted: update_face')), RuntimeError),
                        (dict(loaded=dict(self.REF, id='other')), SPROC.R3aStartRefused)):
            with self.subTest(kw=sorted(kw)):
                ep, gates, events, served, EPm = self.make(**kw)
                try:
                    self.start(ep, gates, self.REF, [], served, EPm=EPm)
                    self.fail('the start passed')
                except err:
                    pass
                self.assertEqual((ep.backend.mode, ep.backend.gen), ('agent', {}))
                self.assertEqual([m for m, _ in ep.backend.load_modes], ['generator'])
        ep, gates, events, served, EPm = self.make()
        self.start(ep, gates, self.REF, [], served, EPm=EPm)
        try:
            ep.backend.load_face('r3a_pool_mean', 'identity_v21', sha256='a' * 64)
            self.fail("the agent's doc.load_face passed after the start")
        except RuntimeError as e:
            self.assertIn('not available to the agent', str(e))
        self.assertEqual(ep.backend.mode, 'agent')

    def test_only_the_trusted_op_reaches_the_generator_mode(self):
        """17 Nov (fail safe, (c)): the one switch to the generator mode is in _start, followed by a try whose finally
        restores the mode; _start's only caller is r3a_start_face, whose only caller is attach's control op
        R3A_START_OP (the runner's control endpoint), never the agent's handle (every tool call and every model cell,
        which runs in the sandboxed kernel process, reaches the server only there); no library view file names the
        op."""
        import ast
        tree = ast.parse(inspect.getsource(SPROC))
        sites, calls = [], {}

        def visit(node, stack):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, ast.Assign) and isinstance(ch.value, ast.Constant) and ch.value.value == 'generator' \
                        and any(isinstance(t, ast.Attribute) and t.attr == 'mode' for t in ch.targets):
                    sites.append(tuple(stack))
                if isinstance(ch, ast.Call) and isinstance(ch.func, ast.Name):
                    calls.setdefault(ch.func.id, []).append(tuple(stack))
                visit(ch, stack + [ch.name] if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) else stack)
        visit(tree, [])
        self.assertEqual(sites, [('_start',)])
        self.assertEqual(calls.get('_start'), [('r3a_start_face',)])
        self.assertEqual(calls.get('r3a_start_face'), [('attach', 'control')])
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_start')
        i = next(k for k, n in enumerate(fn.body) if isinstance(n, ast.Assign) and
                 isinstance(n.value, ast.Constant) and n.value.value == 'generator')
        self.assertIsInstance(fn.body[i + 1], ast.Try)
        self.assertEqual([ast.unparse(x) for x in fn.body[i + 1].finalbody], ['b.mode = mode'])
        att = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'attach')
        handle = next(n for n in ast.walk(att) if isinstance(n, ast.FunctionDef) and n.name == 'handle')
        self.assertNotIn('r3a_start_face', ast.unparse(handle))
        self.assertNotIn('_start(', ast.unparse(handle))
        _EP, _B, _K, S = SPROC._import_scene()
        n = 0
        for view, path in S.LIBRARY_VIEWS.items():
            for dp, _dirs, fns in os.walk(path):
                for fn_ in fns:
                    with open(os.path.join(dp, fn_), 'rb') as f:
                        data = f.read()
                    n += 1
                    for word in (b'r3a_start_face', b'scene_proc'):
                        self.assertNotIn(word, data, (view, fn_))
        self.assertGreater(n, 0)

    def test_the_task_calls_go_to_start_calls(self):
        """17 Nov ruling: start_calls(start_seed, task_id, calls, built), calls the spec's setup rows; start_calls
        returns the calls first, then the draws they leave, and the op applies and logs the draws only (the setup rows
        run after it, as the setup). A start_calls that does not return the calls first is refused before any row."""
        calls = [{'name': 'env.clear_lights', 'args': {}}, {'name': 'skin.set_tone', 'args': {'tone': 'T3_tan'}}]
        ep, gates, events, served, EPm = self.make()
        acc = []
        got = self.start(ep, gates, self.REF, acc, served, conf=dict(self.CALLS, calls=calls), EPm=EPm)
        self.assertEqual(got['n_rows'], 2)
        self.assertEqual(got['rows_sha256'], RE.rows_sha256([{'name': n, 'args': kw} for n, kw in self.ROWS]))
        self.assertIn(('start_calls', 7, 'task_7', (('env.clear_lights', {}), ('skin.set_tone', {'tone': 'T3_tan'})),
                       tuple(sorted(self.BUILT))), events)
        self.assertEqual([e[1] for e in events if e[0] == 'call'], [n for n, _ in self.ROWS])   # the draws only
        self.assertEqual(acc[1:], [{'tx': 'start', 'name': n, 'kwargs': kw} for n, kw in self.ROWS])
        ep, gates, events, served, EPm = self.make(calls_first=False)
        acc = []
        with self.assertRaisesRegex(SPROC.R3aStartRefused, "start_calls did not return the task's calls first"):
            self.start(ep, gates, self.REF, acc, served, conf=dict(self.CALLS, calls=calls), EPm=EPm)
        self.assertEqual((acc, [e[0] for e in events if e[0] in ('begin', 'call')]), ([], []))

    def test_a_start_skin_that_is_not_a_start_look_is_refused(self):
        """The pooled mean's start rows go through the skin's start-look check when the skin is built (the drawn
        rows as start_calls returned them); a refusal there stops the op before any row is applied. A person start
        is not checked (its rows are the person's own released state)."""
        ep, gates, events, served, EPm = self.make()
        self.start(ep, gates, self.REF, [], served, EPm=EPm)
        self.assertEqual(self.looks, [self.ROWS])
        ep, gates, events, served, EPm = self.make(look_problem='planted: not a start look')
        acc = []
        with self.assertRaisesRegex(SPROC.R3aStartRefused, 'planted: not a start look'):
            self.start(ep, gates, self.REF, acc, served, EPm=EPm)
        self.assertEqual((acc, [e[0] for e in events if e[0] in ('begin', 'call')]), ([], []))
        ep, gates, events, served, EPm = self.make(look_problem='planted: not a start look')
        self.start(ep, gates, self.PREF, [], served, EPm=EPm)
        self.assertEqual(self.looks, [])

    def test_the_person_start(self):
        """R2g-a: the task's own person face, registered with its block, through the people gate's person check;
        then its released state exactly, never start_calls'."""
        ep, gates, events, served, EPm = self.make()
        acc = []
        conf = self.person_conf()
        try:
            got = self.start(ep, gates, self.PREF, acc, served, conf=conf, EPm=EPm)
        except SPROC.R3aStartRefused as e:          # a refusal is a failed check here (the harness counts FAILs)
            self.fail(f'the person start was refused: {e}')
        self.assertEqual(got, {'face': 'dev30600', 'library': 'identity_v21', 'sha256': 'c' * 64, 'kind': 'person',
                               'key': 'k', 'source': 'person', 'rows_sha256': conf['rows_sha256'], 'n_rows': 3,
                               'ref': self.PREF, 'rows': conf['rows']})
        self.assertEqual(SPROC.start_document(got), (self.PREF, conf['rows'], conf['rows_sha256']))
        self.assertEqual((ep.backend.load_modes, ep.backend.mode), ([('generator', False)], 'agent'))
        self.assertEqual(ep.backend.gen, {'load_face': self.PREF})
        self.assertEqual(acc, [{'tx': 'setup', 'name': 'r3a_start_face', 'kwargs': self.PREF}] +
                         [{'tx': 'start', 'name': x['name'], 'kwargs': x['args']} for x in self.PROWS])
        self.assertEqual(events[0], ('gate', 'person', 'person', {
            'person_id': 'dev30600', 'block': 'dev30600-dev30624', 'face_sha256': 'c' * 64, 'recipe_sha256': 'd' * 64,
            'image_sha256': []}))
        self.assertEqual(events[1:], [('load', 'identity_v21', 'dev30600', 'c' * 64),
                                      ('update', {'load_face': self.PREF}),
                                      ('begin', 'start', True),
                                      ('call', 'skin.set_tone', {'tone': 'T2_medium'}, True),
                                      ('call', 'skin.set_redness', {'region': 'cheeks', 'share': 0.4}, True),
                                      ('call', 'camera.set_lens', {'focal_mm': 85.0}, True),
                                      ('end', True)])
        self.assertEqual(ep.start_rows, [('skin.set_tone', {'tone': 'T2_medium'})])     # START_DRAWS' rows only
        self.assertEqual(ep.start_info, {'source': 'person', 'version': 1, 'n_calls': 3})

    def test_refusals_change_nothing(self):
        cases = [
            (dict(), dict(self.REF, sha256='c' * 64), "not the registered face's"),
            (dict(), dict(self.PREF, sha256='a' * 64), "not the registered face's"),
            (dict(), dict(self.REF, id='L2_1048'), 'has not registered'),
            (dict(), dict(self.REF, id='dev30601'), 'has not registered'),
            (dict(), dict(self.REF, id=['r3a_pool_mean']), 'has not registered'),
            (dict(), dict(self.REF, library='identity_v1'), 'not identity_v21'),
            (dict(), dict(self.PREF, library='identity_v2'), 'not identity_v21'),
            (dict(), dict(self.REF, x=1), 'is a face ref'), (dict(), None, 'is a face ref'),
            (dict(), {k: v for k, v in self.REF.items() if k != 'sha256'}, 'is a face ref'),
            (dict(tx={'label': 'cell 1'}), self.REF, 'runs once'), (dict(version=1), self.PREF, 'runs once'),
            (dict(face_start={}), self.REF, 'runs once'), (dict(edits=1), self.REF, 'runs once'),
        ]
        for srv, ref, pattern in cases:
            with self.subTest(srv=srv, ref=ref):
                ep, gates, events, served, EPm = self.make(**srv)
                acc = []
                with self.assertRaisesRegex(SPROC.R3aStartRefused, pattern):
                    self.start(ep, gates, ref, acc, served, EPm=EPm)
                self.assertEqual((ep.backend.gen, acc, events), ({}, [], []))
        for ref, conf, pattern in ((self.REF, self.person_conf(), 'a pool_mean start applies start_calls rows'),
                                   (self.PREF, self.CALLS, 'a person start applies person rows'),
                                   (self.REF, {}, 'a pool_mean start applies start_calls rows')):
            with self.subTest(source=conf.get('source')):                     # 17 Nov: the rows are the face's
                ep, gates, events, served, EPm = self.make()
                acc = []
                with self.assertRaisesRegex(SPROC.R3aStartRefused, pattern):
                    self.start(ep, gates, ref, acc, served, conf=conf, EPm=EPm)
                self.assertEqual((ep.backend.gen, acc, events), ({}, [], []))
        ep, gates, events, served, EPm = self.make()
        with self.assertRaisesRegex(SPROC.R3aStartRefused, 'runs once'):
            self.start(ep, gates, self.REF, [{'tx': 'setup'}], EPm=EPm)
        for n in (1, 7):                                  # a call or cell already served: the agent is attached
            ep, gates, events, served, EPm = self.make()
            with self.assertRaisesRegex(SPROC.R3aStartRefused, 'before the setup and the agent'):
                self.start(ep, gates, self.PREF, served={'n': n}, EPm=EPm)
            self.assertEqual((ep.backend.gen, events), ({}, []))
        ep, gates, events, served, EPm = self.make()
        with self.assertRaisesRegex(SPROC.R3aStartRefused, 'no person gate'):
            self.start(ep, {'pool_mean': gates['pool_mean']}, self.PREF, EPm=EPm)
        self.assertEqual((ep.backend.gen, events), ({}, []))
        for ref in (self.REF, self.PREF):
            ep, gates, events, served, EPm = self.make(gate_error='planted: no PASS row')
            with self.assertRaisesRegex(GATE.GateRefused, 'planted'):
                self.start(ep, gates, ref, EPm=EPm)
            self.assertEqual((ep.backend.gen, [e[0] for e in events]), ({}, ['gate']))
        ep, gates, events, served, EPm = self.make(loaded=dict(self.REF, id='other'))
        with self.assertRaisesRegex(SPROC.R3aStartRefused, 'another face'):
            self.start(ep, gates, self.REF, EPm=EPm)
        self.assertEqual((ep.backend.gen, ep.backend.mode), ({}, 'agent'))
        acc = []
        ep, gates, events, served, EPm = self.make(update_error=RuntimeError('planted'))
        with self.assertRaisesRegex(RuntimeError, 'planted'):
            self.start(ep, gates, self.PREF, acc, EPm=EPm)
        self.assertEqual((ep.backend.gen, acc, ep.backend.mode), ({}, [], 'agent'))      # the mode restored

    def test_the_rows_phase_refusals(self):
        """After the face: person rows that are not their rows_sha256 (refused before any row), a refused row (the
        transaction undone: end(False)), a start that does not commit, a document already started: each refuses the
        op with no log row and no start_info; the trusted flag is off again."""
        conf = self.person_conf()
        bad = dict(conf, rows_sha256='0' * 64)
        cases = [(dict(), self.PREF, bad, 'the person rows are not their rows_sha256', []),
                 (dict(row_error='eyes.set_sclera_brightness'), self.REF, None,
                  'a start row was refused: eyes.set_sclera_brightness',
                  ['begin', 'call', 'call', 'end']),
                 (dict(commit=False), self.REF, None, 'the start rows did not commit',
                  ['begin', 'call', 'call', 'end'])]
        for kw, ref, c, pattern, tail in cases:
            with self.subTest(pattern=pattern):
                ep, gates, events, served, EPm = self.make(**kw)
                acc = []
                with self.assertRaisesRegex(SPROC.R3aStartRefused, pattern):
                    self.start(ep, gates, ref, acc, served, conf=c, EPm=EPm)
                self.assertEqual(acc, [])
                self.assertIsNone(ep.start_info)
                self.assertFalse(served.get('trusted'))
                got = [e[0] for e in events if e[0] in ('begin', 'call', 'end')]
                self.assertEqual(got, tail)
                if 'row_error' in kw:
                    self.assertEqual(events[-1], ('end', False))
        ep, gates, events, served, EPm = self.make()
        ep.start_info = {'drawn': []}                       # Episode.start already ran
        with self.assertRaisesRegex(SPROC.R3aStartRefused, 'the start rows go first'):
            self.start(ep, gates, self.REF, [], served, EPm=EPm)

    def test_the_label_free_audit(self):
        """R-1: the whole op runs under the label-free audit (r3a_reach.label_open): a label file opened
        anywhere inside it refuses the start (LABEL_OPEN_TEXT) with nothing logged; another file passes (the positive
        control); outside the op the audit counts nothing."""
        d = tempfile.mkdtemp(prefix='p24c_audit_', dir=os.environ.get('TMPDIR') or None)
        try:
            label = os.path.join(d, 'presets_meta.json')
            plain = os.path.join(d, 'plain.json')
            for path in (label, plain):
                with open(path, 'w') as f:
                    f.write('{}')
            self.assertTrue(SPROC.label_open_rule()(label))
            self.assertFalse(SPROC.label_open_rule()(plain))
            ep, gates, events, served, EPm = self.make(opens=plain)
            acc = []
            self.assertEqual(self.start(ep, gates, self.REF, acc, served, EPm=EPm)['n_rows'], 2)
            self.assertEqual(len(acc), 3)
            for ref in (self.REF, self.PREF):
                ep, gates, events, served, EPm = self.make(opens=label)
                acc = []
                with self.assertRaises(SPROC.R3aStartRefused) as cm:
                    self.start(ep, gates, ref, acc, served, EPm=EPm)
                self.assertEqual(str(cm.exception), SPROC.LABEL_OPEN_TEXT)
                self.assertEqual(acc, [])
            os.makedirs(os.path.join(d, 'identities', 'dev1'))
            with open(os.path.join(d, 'identities', 'dev1', 'state.json'), 'w') as f:
                f.write('{}')
            cwd = os.getcwd()
            os.chdir(d)
            try:                                            # review NIT 1: a path object, a relative path
                rel = os.path.join('identities', 'dev1', 'state.json')
                # open(Path) reaches the audit hook as a str; io.FileIO(Path) as the Path object (os.fspath's case)
                cases = (('Path', pathlib.Path(label)), ('FileIO(Path)', lambda: io.FileIO(pathlib.Path(label))),
                         ('presets_meta.json', 'presets_meta.json'), ('relative', rel))
                for name, opens in cases:
                    with self.subTest(opens=name):
                        ep, gates, events, served, EPm = self.make(opens=opens)
                        with self.assertRaises(SPROC.R3aStartRefused) as cm:
                            self.start(ep, gates, self.REF, [], served, EPm=EPm)
                        self.assertEqual(str(cm.exception), SPROC.LABEL_OPEN_TEXT)
            finally:
                os.chdir(cwd)
            hits = SPROC._LABEL_GUARD['hits']
            with open(label, 'rb'):                         # not armed: not counted
                pass
            self.assertEqual((SPROC._LABEL_GUARD['hits'], SPROC._LABEL_GUARD['armed']), (hits, 0))
        finally:
            shutil.rmtree(d)

    def test_the_op_is_not_on_the_agents_tool_list(self):
        """The trusted op is never an agent tool: no name in the catalogue the agent's code is checked against
        (S.LANG's primitives, measures, state calls, generator-only names, namespaces), no stub in the agent's chargen
        package or in api.json, no word of it in the system text; the agent's endpoint answers 'no call' (the end
        to end refusal: TestEpisode.test_the_start_the_refusals_and_privacy)."""
        _EP, _B, _K, S = SPROC._import_scene()
        lang = S.LANG
        names = set(lang.prims) | set(lang.meas) | set(lang.state) | set(lang.gen_only) | set(lang.namespaces)
        for n in (RE.R3A_START_OP, 'start_face', 'r3a'):
            self.assertFalse(any(n in x for x in names), n)
        self.assertFalse(lang.known(RE.R3A_START_OP))
        proto = os.path.join(T.ROOT, 'design', 'primitives')
        files = [os.path.join(proto, 'api.json')] + [
            os.path.join(d, f) for tree in sorted(set(S.LIBRARY_VIEWS.values())) for d, _, fs in os.walk(tree)
            for f in fs if f.endswith(('.py', '.md', '.json'))]          # every library view's tree that exists
        self.assertGreater(len(files), 10)
        for path in files:
            with open(path, encoding='utf-8') as f:
                self.assertNotIn(RE.R3A_START_OP, f.read(), path)
        self.assertNotIn(RE.R3A_START_OP, T.P.SYSTEM['code'])
        self.assertNotIn(RE.R3A_START_OP, T.r3a_extra()['system']['text'])

    def test_it_uses_only_the_checked_surface(self):
        """The op's three functions touch the Episode and BlenderBackend only through the pinned surface
        (shape_problems / backend_shape_problems: INIT_ATTRS and RELIES_ON's methods, BACKEND_INIT_ATTRS and
        BACKEND_RELIES_ON's)."""
        used = {}
        for fn in (SPROC.r3a_start_face, SPROC._start, SPROC.apply_start):
            for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(fn)))):
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                    used.setdefault(n.value.id, set()).add(n.attr)
        self.assertLessEqual(used.get('ep', set()), set(SPROC.INIT_ATTRS) | {n for n, _, _ in SPROC.RELIES_ON})
        self.assertLessEqual({'begin', 'call', 'end', 'start_info', 'start_rows'}, used['ep'])
        self.assertLessEqual(used.get('b', set()), {n for n, _, _ in SPROC.BACKEND_RELIES_ON} |
                             set(SPROC.BACKEND_INIT_ATTRS))
        self.assertIn('built', used['b'])


# ------------------------------------------------------------------------------------------------ C6 the template
PROBE_MAIN = r'''
import json, os, sys, importlib.util
root, argv = sys.argv[1], json.loads(sys.argv[2])
spec = importlib.util.spec_from_file_location('runner_scene_proc', os.path.join(root, 'runner', 'scene_proc.py'))
SP = importlib.util.module_from_spec(spec)
sys.modules['runner_scene_proc'] = SP
spec.loader.exec_module(SP)
if sys.argv[3]:                       # P24c: the r3a library view's tree (a stand-in until R2g-a's patch lands)
    SP._import_scene()[3].LIBRARY_VIEWS['r3a'] = sys.argv[3]
if sys.argv[4]:                       # P24c: backend.R3A_BUILT replaced (a JSON list) or removed (null)
    _B, _want = SP._import_scene()[1], json.loads(sys.argv[4])
    if _want is None:
        del _B.R3A_BUILT
    else:
        _B.R3A_BUILT = tuple(_want)

def build_episode(make):
    cells = dict(zip(make.__code__.co_freevars, (c.cell_contents for c in make.__closure__)))
    face = cells['face']
    built = cells.get('built', 'not handed to the Episode')
    out = {'template': cells['template'], 'face': None if face is None else type(face).__name__,
           'built': list(built) if isinstance(built, tuple) else built}
    if face is not None:
        out.update(gates=sorted(face.r3a_gates), faces=sorted(face.r3a_faces), screening=face.r3a_screening)
    raise SystemExit('PROBE ' + json.dumps(out, sort_keys=True))
SP.build_episode = build_episode
try:
    SP.main(argv)
    out = {'exit': None}
except SystemExit as e:
    out = {'exit': str(e.code)}
except Exception as e:
    out = {'raised': type(e).__name__, 'text': str(e)[:200]}
print(json.dumps(out))
'''


class TestTemplate(Case):
    def test_the_runner_rule(self):
        """17 Nov: counted R3a is mh-only: mode 'r3a' refuses every topo template, topo:r3a_pool_mean included."""
        for tpl in ('mh:/chars/a', 'mh:x'):
            self.assertIsNone(RE.r3a_template_problem(tpl), tpl)
        for tpl in ('topo:L2_1048', 'topo:', 'topo', 'topo:identity_v1', 'topo:r3a_pool_mean', 'topo:r3a_pool_mean ',
                    'mh:', 'mh: ', 'sim:x', '', None, 'TOPO:r3a_pool_mean', 'MH:x'):
            self.assertEqual(RE.r3a_template_problem(tpl), RE.R3A_TEMPLATE_RULE, tpl)
        self.assertIn('mh-only', RE.R3A_TEMPLATE_RULE)
        g = T.R3A_CFG
        with T.r3a_pinned():
            for tpl in ('topo:L2_1048', 'topo:', 'topo:r3a_pool_mean'):
                with self.assertRaisesRegex(ValueError, 'P24c item 10'):
                    RE.RunConfig('r', 'm', 1, 'x', mode='r3a', template=tpl, **g)
            self.assertEqual(RE.RunConfig('r', 'm', 1, 'x', mode='r3a', template='mh:/c', **g).template, 'mh:/c')
        self.assertEqual(RE.RunConfig('r', 'm', 1, 'test', mode='dev', world_required='sim2',
                                      template='topo:L2_1048').template, 'topo:L2_1048')   # topo stays for dev
        fix = self.r3a()
        cfg = self.cfg(mode='r3a', world='real')
        self.refused(self.spec(fix, template='topo:r3a_pool_mean'), cfg, ValueError, 'P24c item 10')

    def test_scene_procs_rule(self):
        F = types.SimpleNamespace(LIBRARY_NAME='identity_v21', POOL_MEAN_FACE='r3a_pool_mean')
        self.assertEqual(SPROC.r3a_template('mh:/chars/a', F), 'mh:/chars/a')
        for tpl in ('topo:r3a_pool_mean', 'topo:L2_1048', 'topo:', 'topo', 'topo:identity_v1', 'mh:', 'sim:x', ''):
            with self.assertRaises(SystemExit) as cm:
                SPROC.r3a_template(tpl, F)
            self.assertEqual(cm.exception.code, SPROC.R3A_TEMPLATE_TEXT, tpl)

    def main(self, *argv, r3a_lib=os.path.join(T.ROOT, 'design', 'primitives', 'proto', 'chargen'), r3a_built=''):
        built = '' if r3a_built == '' else json.dumps(r3a_built)
        p = subprocess.run([sys.executable, '-I', '-B', '-c', PROBE_MAIN, T.ROOT, json.dumps(list(argv)), r3a_lib,
                            built],
                           capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        return json.loads(p.stdout.strip().splitlines()[-1])

    def r3a_file(self, fix, person=False):
        p = self.out(f'r3a_{len(os.listdir(self.tmp))}.json')
        pe = None if not person else {'id': T.R3A_PERSON, 'state': fix.person_state, 'sha256': fix.face_sha256,
                                      'recipe_sha256': fix.recipe_sha256, 'block': T.R3A_BLOCK}
        rows = {'source': 'person', 'rows': fix.person_rows, 'rows_sha256': fix.person_rows_sha256} if person else \
            {'source': 'start_calls', 'seed': T.R3A_START_SEED, 'episode_id': 'task_1',
             'calls': [{'name': 'skin.set_tone', 'args': {'tone': 'T2_medium'}}]}
        with open(p, 'w') as f:
            json.dump(RE.r3a_file_data(self.cfg(mode='r3a', world='real'), {'person': pe, 'start_rows': rows}), f)
        return p

    def test_scene_proc_main_in_r3a(self):
        """C6: no --r3a, a template that is not mh:<folder> (any topo template: counted R3a is mh-only), a pool
        gate that says no, --r3a in dev and a bad --r3a file all stop the process before any Episode; a good one
        builds the Episode with R3aFaceAuthority (the pooled mean, and the task's person for a person start; both
        gates) on the mh template. P24c on P3: mode 'r3a' hands the Episode backend.R3A_BUILT as it is, and refuses to
        start when it is missing or lacks env; --built is no argument any more; dev hands none."""
        ctl = ['--ctl', self.tmp]
        self.assertEqual(self.main(*ctl, '--template', 'mh:x'), {'exit': SPROC.R3A_CONFIG_TEXT})
        fix = self.r3a()
        good = self.r3a_file(fix)
        self.assertEqual(self.main(*ctl, '--template', 'mh:x', '--r3a', good, '--built', 'env,eyes,face,skin'),
                         {'exit': '2'})                                     # argparse: not an argument
        for bad in (['face', 'eyes', 'skin'], None, ['env', 'env'], [], ['env', 'Face']):
            self.assertEqual(self.main(*ctl, '--template', 'mh:x', '--r3a', good, r3a_built=bad),
                             {'exit': SPROC.R3A_BUILT_TEXT}, bad)
        got = self.main(*ctl, '--template', 'mh:x', '--mode', 'dev', r3a_built=None)     # dev never reads it
        self.assertEqual(str(got.get('exit'))[:6], 'PROBE ', got)
        # P24c (R2g-a's R3a help overlay): mode 'r3a' without the r3a view's tree stops before any Episode; dev never
        # needs it
        self.assertEqual(self.main(*ctl, '--template', 'mh:x', '--r3a', good, r3a_lib='/nonexistent/r3a_tree'),
                         {'exit': SPROC.R3A_LIBRARY_TEXT})
        got = self.main(*ctl, '--template', 'mh:x', '--mode', 'dev', r3a_lib='/nonexistent/x')
        self.assertEqual(str(got.get('exit'))[:6], 'PROBE ', got)
        for tpl in ('topo:r3a_pool_mean', 'topo:L2_1048', 'topo:', 'mh:', 'topo:r3a_pool_mean_2'):
            self.assertEqual(self.main(*ctl, '--template', tpl, '--r3a', good), {'exit': SPROC.R3A_TEMPLATE_TEXT}, tpl)
        self.assertEqual(self.main(*ctl, '--template', 'mh:x', '--r3a', good, '--mode', 'dev'),
                         {'exit': "scene_proc: --r3a is mode 'r3a''s only"})
        got = self.main(*ctl, '--template', 'mh:/chars/x', '--r3a', good)
        self.assertEqual(set(got), {'exit'}, got)
        self.assertEqual(got['exit'][:6], 'PROBE ')
        self.assertEqual(json.loads(got['exit'][6:]), {
            'template': 'mh:/chars/x', 'face': 'R3aFaceAuthority', 'gates': ['person', 'pool_mean'],
            'faces': ['r3a_pool_mean'], 'screening': False,
            'built': ['face', 'eyes', 'skin', 'env', 'hair', 'expr']})        # backend.R3A_BUILT's order
        got = self.main(*ctl, '--template', 'mh:/chars/x', '--r3a', good, r3a_built=['env', 'face'])
        self.assertEqual(json.loads(got['exit'][6:])['built'], ['env', 'face'])     # as backend.R3A_BUILT is
        got = self.main(*ctl, '--template', 'mh:/chars/x', '--r3a', self.r3a_file(fix, person=True))
        self.assertEqual(json.loads(got['exit'][6:])['faces'], sorted([T.R3A_PERSON, 'r3a_pool_mean']))
        got = self.main(*ctl, '--template', 'mh:x', '--mode', 'dev')
        self.assertEqual(got['exit'][:6], 'PROBE ')
        self.assertIsNone(json.loads(got['exit'][6:])['built'])
        no = self.r3a(pool_report={'go': False})
        self.assertEqual(self.main(*ctl, '--template', 'mh:x', '--r3a', self.r3a_file(no)),
                         {'exit': SPROC.R3A_GATE_TEXT})
        no = self.r3a(people_report={'dry_run': True})
        self.assertEqual(self.main(*ctl, '--template', 'mh:x', '--r3a', self.r3a_file(no, person=True)),
                         {'exit': SPROC.R3A_GATE_TEXT})
        bad = self.out('bad_r3a.json')
        with open(bad, 'w') as f:
            json.dump({'start': fix.start}, f)
        self.assertEqual(self.main(*ctl, '--template', 'mh:x', '--r3a', bad)['raised'], 'ValueError')

    def test_read_r3a_start_rows(self):
        """--r3a's start_rows: {source 'start_calls', seed, episode_id, calls} with no person; {source
        'person', rows [{name, args}], rows_sha256 (theirs)} with one; anything else is a ValueError before any
        Episode."""
        fix = self.r3a()
        with open(self.r3a_file(fix)) as f:
            pool = json.load(f)
        with open(self.r3a_file(fix, person=True)) as f:
            person = json.load(f)
        SPROC._import_scene()                           # r3a_setup's authority subclasses backend.FaceAuthority
        for c in (pool, person):
            path = self.out(f'ok_{len(os.listdir(self.tmp))}.json')
            with open(path, 'w') as f:
                json.dump(c, f)
            self.assertEqual(SPROC.read_r3a(path)['start_rows'], c['start_rows'])
            self.assertEqual(SPROC.r3a_setup(path, 'mh:/c')[2]['start_rows'], c['start_rows'])   # handed to the op
        rows = fix.person_rows
        bads = [(pool, None), (pool, person['start_rows']), (person, pool['start_rows']),
                (pool, dict(pool['start_rows'], seed=-1)), (pool, dict(pool['start_rows'], seed=2 ** 64)),
                (pool, dict(pool['start_rows'], seed=True)), (pool, dict(pool['start_rows'], episode_id='')),
                (pool, dict(pool['start_rows'], extra=1)), (pool, dict(pool['start_rows'], source='person')),
                (pool, {k: v for k, v in pool['start_rows'].items() if k != 'calls'}),
                (pool, dict(pool['start_rows'], calls='x')), (pool, dict(pool['start_rows'], calls=[{'name': 'a'}])),
                (pool, dict(pool['start_rows'], calls=[{'name': '', 'args': {}}])),
                (pool, dict(pool['start_rows'], calls=[{'name': 'a', 'args': []}])),
                (person, dict(person['start_rows'], rows_sha256='0' * 64)),
                (person, dict(person['start_rows'], rows=rows[:-1])),
                (person, dict(person['start_rows'], rows=[dict(rows[0], x=1)] + rows[1:])),
                (person, dict(person['start_rows'], rows='x')),
                (person, {k: v for k, v in person['start_rows'].items() if k != 'rows_sha256'})]
        for base, sr in bads:
            with self.subTest(sr=str(sr)[:80]):
                c = dict(base)
                if sr is None:
                    c.pop('start_rows')
                else:
                    c['start_rows'] = sr
                path = self.out(f'bad_{len(os.listdir(self.tmp))}.json')
                with open(path, 'w') as f:
                    json.dump(c, f)
                with self.assertRaises(ValueError):
                    SPROC.read_r3a(path)


# ------------------------------------------------------------------------------------------------ library view
class TestLibraryView(Case):
    """R2g-a's R3a help overlay: proto Server's library_view picks the tree dirs() copies as lib/chargen. 'full'
    (the default: every mode but r3a) is proto/chargen byte for byte, as before; 'r3a' is LIBRARY_VIEWS['r3a']
    (proto/chargen_r3a; a small fixture tree here until R2g-a's patch lands). The package name stays 'chargen'."""

    @staticmethod
    def tree(root):
        out = {}
        for d, dns, fns in os.walk(root):
            dns[:] = [x for x in dns if x != '__pycache__']
            for fn in fns:
                if not fn.endswith('.pyc'):
                    with open(os.path.join(d, fn), 'rb') as f:
                        out[os.path.relpath(os.path.join(d, fn), root)] = f.read()
        return out

    def fixture(self):
        root = self.out(f'r3a_tree_{len(os.listdir(self.tmp))}')
        files = {'__init__.py': b'"""The R3a view (fixture)."""\n', 'help.md': b'R-1-clean help text\n',
                 os.path.join('sub', 'x.py'): b'X = 1\n'}
        for rel, b in files.items():
            os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
            with open(os.path.join(root, rel), 'wb') as f:
                f.write(b)
        return root, files

    def scene(self):
        _EP, _B, _K, S = SPROC._import_scene()
        return S, T.D.task_world(FACE_DELTA)

    def lib(self, srv):
        return os.path.join(srv.dirs()['lib'], 'chargen')

    def test_full_is_proto_chargen_byte_for_byte(self):
        S, world = self.scene()
        srv = S.Server(world, budget=24)
        try:
            self.assertEqual(srv.library_view, 'full')
            want = self.tree(os.path.join(S.PROTO, 'chargen'))
            self.assertGreater(len(want), 10)
            self.assertEqual(self.tree(self.lib(srv)), want)
        finally:
            srv.close()

    def test_r3a_gets_the_r3a_tree(self):
        S, world = self.scene()
        root, files = self.fixture()
        with mock.patch.dict(S.LIBRARY_VIEWS, {'r3a': root}):
            for how in ('constructor', 'setter'):
                srv = S.Server(world, budget=24, library_view='r3a') if how == 'constructor' else S.Server(world)
                try:
                    if how == 'setter':
                        srv.set_library_view('r3a')
                    self.assertEqual(srv.library_view, 'r3a')
                    self.assertEqual(self.tree(self.lib(srv)), files, how)
                finally:
                    srv.close()

    def test_refusals(self):
        """An unknown view, a missing tree, or a view set once the session directories exist: refused, and nothing
        is copied or changed."""
        S, world = self.scene()
        for bad in ('R3A', 'chargen', '', None, 1):
            with self.assertRaisesRegex(ValueError, 'library_view is one of full, r3a'):
                S.Server(world, library_view=bad)
            srv = S.Server(world)
            with self.assertRaisesRegex(ValueError, 'library_view is one of full, r3a'):
                srv.set_library_view(bad)
            self.assertEqual((srv.library_view, srv.root), ('full', None))
        with mock.patch.dict(S.LIBRARY_VIEWS, {'r3a': self.out('no_such_tree')}):
            srv = S.Server(world)
            with self.assertRaisesRegex(ValueError, "library_view 'r3a': its tree no_such_tree is missing"):
                srv.set_library_view('r3a')
            self.assertEqual((srv.library_view, srv.root), ('full', None))
            srv = S.Server(world, library_view='r3a')
            with self.assertRaises(Exception) as cm:
                srv.dirs()
            self.assertEqual(str(cm.exception), "Server.dirs: library_view 'r3a': its tree no_such_tree is missing")
            self.assertIsNone(srv.root)                  # no session directory was made
        srv = S.Server(world)
        root, _files = self.fixture()
        try:
            lib = self.lib(srv)
            with mock.patch.dict(S.LIBRARY_VIEWS, {'r3a': root}):
                with self.assertRaisesRegex(RuntimeError, 'the session directories exist'):
                    srv.set_library_view('r3a')
            self.assertEqual(srv.library_view, 'full')
            self.assertEqual(self.tree(lib), self.tree(os.path.join(S.PROTO, 'chargen')))
        finally:
            srv.close()


    ZOOM_REFUSED = 'session.zoom is not available in R3a; the call changed nothing'

    def test_zoom_is_out_of_r3a(self):
        """17 Nov ruling (P9's F-1): session.zoom is out of library_view 'r3a'. On the real backend a zoom is a
        synthetic grey stand-in (_s_zoom's image has no backend file, so _ensure_file publishes pngstrip.synthetic),
        so in 'r3a' it refuses with a fixed text, whatever its arguments, and changes nothing (version, images, the
        zoom counts, the cell's calls). 'full' zooms as before; no other call is refused by the view."""
        S, world = self.scene()
        root, _files = self.fixture()
        self.assertEqual(S.VIEW_REFUSED, {'r3a': {'zoom': self.ZOOM_REFUSED}})
        with mock.patch.dict(S.LIBRARY_VIEWS, {'r3a': root}):
            for view in ('r3a', 'full'):
                with self.subTest(view=view):
                    srv = S.Server(world, budget=24, library_view=view)
                    try:
                        tok = srv.attach()
                        srv.begin('cell 1', client=tok)
                        r = srv.handle('render', {'views': ['front']}, client=tok)
                        self.assertIn('ok', r, r)
                        img = r['ok'][0]['image_id']

                        def state():
                            return (srv.version, srv.n_zoom, sorted(srv.images), srv.tx['n_zooms'],
                                    len(srv.tx['calls']), len(srv.log))
                        before = state()
                        got = srv.handle('zoom', {'image': img, 'part': 'eyes'}, client=tok)
                        if view == 'r3a':
                            self.assertEqual(got, {'error': self.ZOOM_REFUSED})
                            self.assertEqual(state(), before)
                            for kw in ({'image': 'nope', 'part': 'x'}, {}, {'image': img, 'part': 'eyes', 'x': 1}):
                                self.assertEqual(srv.handle('zoom', kw, client=tok), {'error': self.ZOOM_REFUSED})
                                self.assertEqual(state(), before)
                        else:
                            self.assertIn('ok', got, got)
                            self.assertEqual((got['ok']['image_id'], srv.n_zoom), ('z1', 1))
                        self.assertIn('ok', srv.handle('budget', {}, client=tok))   # the view refuses zoom only
                        srv.end(False)
                    finally:
                        srv.close()


    SCRIPT_REFUSED = 'build scripts are not available in R3a, which takes python cells only; the call changed nothing'

    def test_build_scripts_are_out_of_r3a(self):
        """p24c_f1 (17 Nov ruling, SHOULD 3 (a)): in library_view 'r3a' every call of a build script (a script
        transaction) refuses with one fixed text before its arguments are read, so its first primitive call never
        starts the script's fresh Document: nothing changes (version, the Document, images, the log, the line) and its
        commit keeps the character. A python cell in 'r3a', and a script in 'full', are served as before."""
        S, world = self.scene()
        self.assertEqual(S.SCRIPT_REFUSED, {'r3a': self.SCRIPT_REFUSED})
        calls = [('render', {'views': ['front']}), ('face.adjust_nose_width', {'delta_mm': 1.0}),
                 ('face.adjust_nose_width', {'nope': 1}), ('budget', {}), ('doc.undo', {'cells': 1}),
                 ('nope.call', {}),
                 ('doc.set_seed', {'seed': 1}),                                  # p24c_f2 (S2): a gen-only name
                 ('face.adjust_nose_width', {'delta_mm': 'a/b'}),                # the pixel rule's text
                 ('render', {'views': ['front'] * 1000})]                        # the pixel rule's list
        with mock.patch.dict(S.LIBRARY_VIEWS, {'r3a': os.path.join(S.PROTO, 'chargen')}):
            for view in ('r3a', 'full'):
                with self.subTest(view=view):
                    srv = S.Server(world, budget=24, library_view=view)
                    try:
                        tok = srv.attach()
                        srv.begin('cell 1', client=tok)          # a python cell: served in both views
                        self.assertIn('ok', srv.handle('face.adjust_nose_width', {'delta_mm': 0.5}, client=tok))
                        srv.end(True)

                        def state():
                            return (srv.version, srv.doc, repr(sorted(srv.doc.slots.items(), key=repr)),
                                    sorted(srv.images), list(srv.log), list(srv.line), len(srv.undo_stack))
                        before = state()
                        srv.begin('build.py', script=True, client=tok)
                        got = [srv.handle(n, dict(kw), client=tok) for n, kw in calls]
                        if view == 'r3a':
                            self.assertEqual(got, [{'error': self.SCRIPT_REFUSED}] * len(calls))
                            self.assertFalse(srv.tx['fresh'])            # no fresh Document was started
                        else:
                            self.assertIn('ok', got[0], got[0])          # 'full' serves a script's calls
                            self.assertTrue(srv.tx['fresh'])
                        end = srv.end(True)
                        if view == 'r3a':
                            self.assertEqual(state(), before)
                            self.assertEqual(end['changed'], [])
                    finally:
                        srv.close()

    def test_a_build_script_run_changes_nothing_in_r3a(self):
        """The same through a real script run (sandbox.run_script, the path of python <file>): in 'r3a' the script's
        render and edit are refused with the fixed text and nothing changes; in 'full' the render is served."""
        _EP, _B, K, S = SPROC._import_scene()
        world = T.D.task_world(FACE_DELTA)
        code = ("import chargen as cg\n"
                "for name, f in (('render', lambda: cg.render(views=['front'], tier='P1')),\n"
                "                ('edit', lambda: cg.face.adjust_nose_width(delta_mm=1.0))):\n"
                "    try:\n        f()\n        print('ACCEPTED', name)\n"
                "    except Exception as e:\n        print('REFUSED', name, e)\n")
        with mock.patch.dict(S.LIBRARY_VIEWS, {'r3a': os.path.join(S.PROTO, 'chargen')}):
            for view in ('r3a', 'full'):
                with self.subTest(view=view):
                    srv = S.Server(world, budget=24, library_view=view)
                    try:
                        before = (srv.version, srv.doc, sorted(srv.images), list(srv.log))
                        out, err, end = K.run_source(srv, code, '/work/build.py', 'build.py', script=True)
                        if view == 'r3a':
                            self.assertIn('REFUSED render ' + self.SCRIPT_REFUSED, out, (out, err))
                            self.assertIn('REFUSED edit ' + self.SCRIPT_REFUSED, out, (out, err))
                            self.assertNotIn('ACCEPTED', out)
                            self.assertEqual((srv.version, srv.doc, sorted(srv.images), list(srv.log)), before)
                        else:
                            self.assertIn('ACCEPTED render', out, (out, err))
                            self.assertNotEqual(sorted(srv.images), before[2])
                    finally:
                        srv.close()


class TestVerbatimPublish(Case):
    """The 17 Nov ruling: proto Server's 'verbatim' reference publish writes the laptop's stripped bytes as they
    are (pngstrip.publish_verbatim), after checking them against image_sha256 and strip()'s chunks; 'strip' (the
    default, every mode but r3a) re-strips as before."""

    def scene(self, refs):
        _EP, _B, _K, S = SPROC._import_scene()
        world = T.D.task_world(FACE_DELTA)
        world.refs = lambda: [dict(r) for r in refs]
        return S, world

    def ref(self, name, rgb=(10, 20, 30), sha=None):
        p = self.out(name)
        h = T.stripped_png(p, (48, 64), rgb)
        return {'image_id': name.split('.')[0], 'view': 'front', 'size': [48, 64], 'file': p,
                'image_sha256': h if sha is None else sha}

    def published(self, srv):
        srv.dirs()                                         # the first dirs() publishes every reference
        out = {}
        for r in srv.connect_info()['refs']:
            with open(r['path'], 'rb') as f:
                out[r['image_id']] = f.read()
        return out

    def test_verbatim_and_strip(self):
        refs = [self.ref('a.png'), self.ref('b.png', (90, 80, 70))]
        for r in refs:                                     # level-1 streams: a re-strip would change the bytes
            with open(r['file'], 'rb') as f:
                self.assertNotEqual(T.pngstrip().strip(f.read()), open(r['file'], 'rb').read())
        S, world = self.scene(refs)
        srv = S.Server(world)
        try:
            srv.set_reference_publish('verbatim')
            got = self.published(srv)
            for r in refs:
                with open(r['file'], 'rb') as f:
                    self.assertEqual(got[r['image_id']], f.read())
            self.assertEqual(srv.reference_publish, 'verbatim')
        finally:
            srv.close()
        PS = T.pngstrip()
        with mock.patch.object(PS, 'strip', side_effect=AssertionError('re-stripped')):
            self.assertEqual(PS.stripped_problem(open(refs[0]['file'], 'rb').read()), None)
        srv = S.Server(world)                              # the default: re-stripped by pngstrip.publish, as before
        try:
            self.assertEqual(srv.reference_publish, 'strip')
            got = self.published(srv)
            for r in refs:
                with open(r['file'], 'rb') as f:
                    self.assertEqual(got[r['image_id']], PS.strip(f.read()))
        finally:
            srv.close()

    def test_refusals(self):
        """A file that is not its image_sha256 or not stripped (a text chunk, two IDATs; bytes after IEND or after
        the IDAT's zlib stream, a truncated or broken stream: review SHOULD 1): refused before any session directory is
        made, naming the reference; and again at the write itself (pngstrip.publish_verbatim)."""
        import zlib
        good = self.ref('a.png')
        with open(good['file'], 'rb') as f:
            data = f.read()
        PS = T.pngstrip()
        cs = PS.chunks(data)
        ihdr = next(b for t, b in cs if t == b'IHDR')
        idat = next(b for t, b in cs if t == b'IDAT')
        text = PS.SIG + PS._chunk(b'IHDR', ihdr) + PS._chunk(b'tEXt', b'Memory\x00512M') + PS._chunk(b'IDAT', idat) + \
            PS._chunk(b'IEND', b'')
        raw = zlib.decompress(idat)
        z = zlib.compress(raw, 9)
        two = PS.SIG + PS._chunk(b'IHDR', ihdr) + PS._chunk(b'IDAT', z[:10]) + PS._chunk(b'IDAT', z[10:]) + \
            PS._chunk(b'IEND', b'')
        tail = data + b'person_id=dev30600 block=dev30600-dev30624'          # review SHOULD 1: after IEND
        zpad = PS.SIG + PS._chunk(b'IHDR', ihdr) + PS._chunk(b'IDAT', idat + b'dev30600') + PS._chunk(b'IEND', b'')
        ztrunc = PS.SIG + PS._chunk(b'IHDR', ihdr) + PS._chunk(b'IDAT', idat[:-6]) + PS._chunk(b'IEND', b'')
        zbad = PS.SIG + PS._chunk(b'IHDR', ihdr) + PS._chunk(b'IDAT', b'not zlib') + PS._chunk(b'IEND', b'')
        cases = []
        for name, blob, want in (('text', text, 'is not a stripped PNG (it carries chunks strip() drops (tEXt))'),
                                 ('two', two, 'is not a stripped PNG (its image data is not one IDAT chunk)'),
                                 ('notpng', b'GIF89a', 'is not a stripped PNG (not a PNG file)'),
                                 ('tail', tail, 'is not a stripped PNG (it has bytes after IEND)'),
                                 ('zpad', zpad,
                                  'is not a stripped PNG (its image data has bytes after its zlib stream)'),
                                 ('ztrunc', ztrunc, 'is not a stripped PNG (its image data is truncated or too large)'),
                                 ('zbad', zbad, 'is not a stripped PNG (its image data is not a zlib stream)')):
            p = self.out(f'{name}.png')
            with open(p, 'wb') as f:
                f.write(blob)
            cases.append(([dict(good, file=p, image_sha256=hashlib.sha256(blob).hexdigest())], want))
        cases.append(([dict(good, image_sha256='f' * 64)], 'its bytes are not its image_sha256 (published verbatim)'))
        cases.append(([dict(good, image_sha256=None)], 'its bytes are not its image_sha256 (published verbatim)'))
        for refs, want in cases:
            S, world = self.scene(refs)
            srv = S.Server(world)
            srv.set_reference_publish('verbatim')
            with self.assertRaises(Exception) as cm:      # the scene's own pngstrip module: matched by name
                srv.dirs()
            self.assertEqual(type(cm.exception).__name__, 'VerbatimRefused')
            self.assertEqual(str(cm.exception), f'reference a {want}' if 'stripped' in want else f'reference a: {want}')
            self.assertIsNone(srv.root)                    # no session directory
        d = self.out('pub')
        os.makedirs(d)
        for blob, sha, want in ((data, 'f' * 64, "a reference's bytes are not its image_sha256 (published verbatim)"),
                                (text, hashlib.sha256(text).hexdigest(),
                                 'a reference is not a stripped PNG (it carries chunks strip() drops (tEXt))'),
                                (tail, hashlib.sha256(tail).hexdigest(),
                                 'a reference is not a stripped PNG (it has bytes after IEND)'),
                                (zpad, hashlib.sha256(zpad).hexdigest(),
                                 'a reference is not a stripped PNG (its image data has bytes after its zlib stream)')):
            with self.assertRaises(PS.VerbatimRefused) as cm:
                PS.publish_verbatim(blob, d, sha)
            self.assertEqual(str(cm.exception), want)
        self.assertEqual(os.listdir(d), [])                 # nothing written
        path = PS.publish_verbatim(data, d, good['image_sha256'])
        with open(path, 'rb') as f:
            self.assertEqual(f.read(), data)

    def test_image_sha256_in_a_spec_and_in_read_refs(self):
        """A reference may carry image_sha256 (the target table's sha256 of its file): the runner's spec_problems and
        scene_proc.read_refs take a 64-lowercase-hex str and refuse anything else; without it, both take the ref."""
        good = self.ref('a.png')
        base = {k: good[k] for k in ('image_id', 'view', 'size', 'file')}
        spec = T.small_spec(FACE_DELTA, '/nonexistent', refs=[dict(base)])
        self.assertEqual(RE.spec_problems(spec), [])
        spec['refs'][0]['image_sha256'] = good['image_sha256']
        self.assertEqual(RE.spec_problems(spec), [])
        for bad in ('F' * 64, 'f' * 63, 'f' * 64 + '\n', 'x' * 64, None, 7, ['f' * 64]):
            spec['refs'][0]['image_sha256'] = bad
            probs = RE.spec_problems(spec)
            self.assertEqual(len(probs), 1, (bad, probs))
            self.assertIn('an optional image_sha256', probs[0])
        path = self.out('refs.json')
        for r, want in ((dict(base), None), (dict(base, image_sha256=good['image_sha256']), None),
                        (dict(base, image_sha256='F' * 64), 'image_sha256 is a sha256'),
                        (dict(base, image_sha256='f' * 64 + '\n'), 'image_sha256 is a sha256'),
                        (dict(base, image_sha256=None), 'image_sha256 is a sha256'),
                        (dict(base, image_digest='f' * 64), 'a reference is {image_id, view, size, file}')):
            with open(path, 'w', encoding='utf-8') as f:
                json.dump([r], f)
            if want is None:
                try:
                    got = SPROC.read_refs(path)
                except ValueError as e:
                    self.fail(f'read_refs refused {sorted(r)}: {e}')
                self.assertEqual(got, [r])
            else:
                with self.assertRaises(Exception) as cm:
                    SPROC.read_refs(path)
                self.assertIsInstance(cm.exception, ValueError)
                self.assertIn(want, str(cm.exception))

    def test_set_reference_publish(self):
        S, world = self.scene([self.ref('a.png')])
        srv = S.Server(world)
        for bad in ('Verbatim', 'raw', '', None):
            with self.assertRaisesRegex(ValueError, 'one of strip, verbatim'):
                srv.set_reference_publish(bad)
        self.assertEqual(srv.reference_publish, 'strip')
        try:
            srv.dirs()
            with self.assertRaisesRegex(RuntimeError, 'the session directories exist'):
                srv.set_reference_publish('verbatim')
            self.assertEqual(srv.reference_publish, 'strip')
        finally:
            srv.close()


# ------------------------------------------------------------------------------------------------ C7 backend shape
class TestBackendShape(Case):
    def test_the_real_backend(self):
        _EP, B, _K, _S = SPROC._import_scene()
        self.assertEqual(SPROC.backend_shape_problems(B), [])

    def test_planted_changes_are_named(self):
        _EP, B, _K, _S = SPROC._import_scene()
        src = inspect.getsource(B.BlenderBackend)
        good = 'import numpy as np\n' + src
        cases = {
            "rebuild no longer holds \"ref = self.gen.get('load_face')\"":
                ("ref = self.gen.get('load_face')", "ref = self.gen.get('face_load')"),
            'BlenderBackend.update_face no longer holds': ('self.face.canonical(doc, self.gen)',
                                                           'self.face.canonical(doc, {})'),
            "load_template no longer holds \"library = t.pop('library', 'identity_v1')\"":
                ("library = t.pop('library', 'identity_v1')", "library = 'identity_v1'"),
            "BlenderBackend.rebuild('self', 'program')": ('def rebuild(self, text):',
                                                           'def rebuild(self, program):\n        text = program'),
            'BlenderBackend.__init__ no longer sets self.live': ('self.live = None', 'self._live = None'),
        }
        for want, (old, new) in cases.items():
            with self.subTest(want=want):
                self.assertIn(old, good)
                mod = self.fake_backend(good.replace(old, new), B)
                got = SPROC.backend_shape_problems(mod)
                self.assertTrue(any(want in g for g in got), (want, got))
        self.assertEqual(SPROC.backend_shape_problems(types.SimpleNamespace()),
                         ['scene_server/backend.py has no BlenderBackend'])

    def fake_backend(self, src, B):
        import linecache
        import textwrap
        name = f'<fake_backend_{len(linecache.cache)}>'
        m = types.ModuleType('fake_backend')
        m.__dict__.update({k: v for k, v in vars(B).items() if not k.startswith('__')})
        code = textwrap.dedent(src)
        linecache.cache[name] = (len(code), None, code.splitlines(True), name)
        exec(compile(code, name, 'exec'), m.__dict__)
        return m


# ------------------------------------------------------------------------------------------------ TData (D:, no Blender)
PROBE_DATA = r'''
import json, os, sys, importlib.util, hashlib, types
root, conf_path, bad_path, person_id = sys.argv[1:5]
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
opened = []
sys.addaudithook(lambda e, a: opened.append(os.fsdecode(a[0])) if e == 'open' and isinstance(a[0], (str, bytes))
                 else None)
spec = importlib.util.spec_from_file_location('runner_scene_proc', os.path.join(root, 'runner', 'scene_proc.py'))
SP = importlib.util.module_from_spec(spec)
sys.modules['runner_scene_proc'] = SP
spec.loader.exec_module(SP)
EP, B, K, S = SP._import_scene()
out = {'shape': SP.shape_problems(EP) + SP.backend_shape_problems(B)}
_mh, auth, r3a = SP.r3a_setup(conf_path, 'mh:unused')      # counted R3a is mh-only (17 Nov); no Blender here, so
tpl = {'kind': 'topo', 'face': 'r3a_pool_mean', 'library': 'identity_v21', 'id': 'topo:r3a_pool_mean'}   # topo (tests)
out['registered'] = sorted(r3a['registry'])
POOL_ROWS = {'source': 'start_calls', 'seed': 12345, 'episode_id': 'task_data', 'calls': []}
PERSON_ROWS = {'source': 'person', 'rows': [], 'rows_sha256': SP.rows_sha256([])}


class Ep:
    """Episode's start surface on a worker-less backend (begin/call/end through the control client)."""
    start_info = None

    def __init__(self, srv, b):
        self.server, self.backend = srv, b
        self.tok = srv.attach('control')

    def begin(self, label):
        self.server.begin(label, client=self.tok)

    def call(self, name, /, **kw):
        return self.server.handle(name, kw, client=self.tok)

    def end(self, ok, abnormal=None):
        return self.server.end(ok)


def start(fid):
    # one episode (backend, server) per start: the trusted op needs an empty document
    ref = {'library': 'identity_v21', 'id': fid, 'sha256': r3a['registry'][fid]['sha256']}
    b = B.BlenderBackend(worker=None, face=auth, mode='agent', template=tpl)
    srv = S.Server(b, budget=24)
    b.bind(srv)
    ep = Ep(srv, b)
    acc, served = [], {'n': 0}
    conf = dict(r3a, start_rows=POOL_ROWS if fid == 'r3a_pool_mean' else PERSON_ROWS)
    n0 = len(opened)
    info = SP.r3a_start_face(ep, dict(ref), conf, acc, served, EP)
    res = {'ref': ref, 'info': {k: info[k] for k in ('face', 'library', 'sha256', 'kind', 'source', 'n_rows')},
           'gen': b.gen.get('load_face'), 'mode': b.mode, 'doc': list(SP.start_document(info)),
           'doc_sha_ok': SP.rows_sha256(info['rows']) == info['rows_sha256'], 'accepted': acc,
           'opened': len(opened) - n0,
           'label_opened': sum(map(SP.label_open_rule(), opened[n0:])), 'start_info': sorted(ep.start_info)}
    try:
        SP.r3a_start_face(ep, dict(ref), conf, acc, served, EP)
        res['second'] = 'accepted'
    except SP.R3aStartRefused:
        res['second'] = 'refused'
    tok = srv.attach('test')
    srv.begin('cell 1', client=tok)
    srv.handle('face.adjust_nose_width', {'delta_mm': 1.0}, client=tok)     # an edit (refused or not: P26a's rule)
    srv.end(True)
    same, detail, text = srv.verify_replay()
    res['same'], res['detail'] = same, detail
    agent = {}                                  # 17 Nov (fail safe, (b)): after the start, the agent's paths refuse
    srv.begin('cell 2', client=tok)
    for name, kw in (('doc.load_face', {'face_id': fid, 'library': 'identity_v21'}), (SP.R3A_START_OP, {'ref': ref})):
        try:
            r = srv.handle(name, dict(kw), client=tok)
            agent[name] = isinstance(r, dict) and 'error' in r
        except Exception as e:                  # noqa: BLE001 - a refusal by exception counts as refused
            agent[name] = type(e).__name__ != 'AssertionError'
    srv.end(False)
    try:
        b.load_face(fid, 'identity_v21', sha256=ref['sha256'])
        agent['backend'] = 'accepted'
    except Exception as e:                      # noqa: BLE001
        agent['backend'] = str(e)[:160]
    agent['mode'], agent['gen'] = b.mode, b.gen.get('load_face') == ref
    res['agent'] = agent
    return b, ref, res


b, ref, out['pool'] = start('r3a_pool_mean')
live = b.digests()
srv = b.server                         # p24c_f1 (SHOULD 3 (a)): an r3a build script on the real backend
srv.library_view = 'r3a'               # _dispatch's refusal (no library tree is copied in this probe)
tok = srv.attach('script')
v0, doc0 = srv.version, srv.doc
srv.begin('build.py', script=True, client=tok)
got = [srv.handle(n, dict(kw), client=tok) for n, kw in (('face.adjust_nose_width', {'delta_mm': 1.0}),
                                                         ('skin.set_redness', {'region': 'cheeks', 'share': 0.3}),
                                                         ('doc.load_face', {'face_id': 'r3a_pool_mean'}))]
end = srv.end(True)
out['script'] = {'replies': got, 'same': [b.digests() == live, srv.version == v0, srv.doc is doc0],
                 'changed': sorted(end['changed'])}
srv.library_view = 'full'
gen0 = {k: v for k, v in b.gen.items() if k != 'load_face'}   # the rebuild without the start: another scene
b2 = B.BlenderBackend(worker=None, face=auth, mode='rebuild', template=tpl, gen=gen0)
s2 = S.Server(b2, budget=0, publish=False, replay=True)
b2.bind(s2)
try:
    b2.update_face()
    out['without_start'] = 'differs' if b2.digests() != live else 'same'
except Exception as e:
    out['without_start'] = 'raised ' + type(e).__name__
calls = []
class W:
    def call(self, op, blobs=(), timeout=None, **kw):
        calls.append({'op': op, 'kw': sorted(kw), 'kind': kw.get('kind'), 'blob': kw.get('blob'),
                      'blob_sha': hashlib.sha256(blobs[0]).hexdigest() if blobs else None})
        return {}
b.load_template(W())
ev = auth.evaluate({'load': dict(ref), 'start': None, 'fit': None, 'mix': {}, 'sum': {}})
out['template_call'] = calls
out['pool_rest_sha'] = hashlib.sha256(ev.rest.tobytes()).hexdigest()
if person_id:
    bp, pref, out['person'] = start(person_id)
    out['person_differs'] = bp.digests() != live                 # the person's face, not the pooled mean
    for bad in (dict(pref, sha256=ref['sha256']), dict(pref, id='dev39999'), dict(pref, library='identity_v1')):
        bb = B.BlenderBackend(worker=None, face=auth, mode='agent', template=tpl)
        ss = S.Server(bb, budget=24)
        bb.bind(ss)
        try:
            SP.r3a_start_face(Ep(ss, bb), bad, dict(r3a, start_rows=PERSON_ROWS), [], {'n': 0}, EP)
            out.setdefault('person_bad', []).append('accepted')
        except SP.R3aStartRefused as e:
            out.setdefault('person_bad', []).append(str(e)[:200])
out['l2_1048_opened'] = sum('L2_1048' in p for p in opened)
out['guard_hits'] = SP._LABEL_GUARD['hits']
try:
    SP.r3a_setup(bad_path, 'mh:unused')
    out['bad_gate'] = 'accepted'
except SystemExit as e:
    out['bad_gate'] = str(e.code)
print(json.dumps(out, sort_keys=True, default=str))
'''


# ------------------------------------------------------------------------------------------------ p24c_f1 match chain
PROBE_MATCH = r'''
import hashlib, json, os, sys, types, importlib.util
root, tmp = sys.argv[1:3]
sys.path.insert(0, os.path.join(root, 'scene_server', 'tests'))
import m1_camera_pure_test as CP          # make_ref / agent_with: the fake RenderWorker under the real backend and server
sys.path.insert(0, root)
import runner.episode as RE
spec = importlib.util.spec_from_file_location('runner_scene_proc', os.path.join(root, 'runner', 'scene_proc.py'))
SP = importlib.util.module_from_spec(spec)
sys.modules['runner_scene_proc'] = SP
spec.loader.exec_module(SP)
import numpy as np
from measure import registry as MR, rules as MU, shape_body as SB
from prim import camera as PC
PERSON = 'dev30600'
out = {'copies': [RE.SHOT_RECORD_VERSION == PC.RECORD_VERSION, list(RE.SHOT_RECORD_NEED) == list(PC.MATCH_NEED)]}


def scale(shot, shape=(512, 384, 3)):
    def refuse(text):
        raise LookupError(text)
    ctx = types.SimpleNamespace(refuse=refuse, rgb=lambda img: np.zeros(shape, np.uint8))
    try:
        return SB._scale(ctx, types.SimpleNamespace(id='ref1', shot=shot))
    except LookupError as e:
        return 'refused: ' + str(e)[:160]


def img(s, iid):
    r = s.images[iid]
    return {'id': iid, 'kind': r['kind'], 'tier': r['tier'], 'shot': r['shot']}


def s57(name, a, b):
    images = {'refs': [a], 'renders': [b]} if name == 'measure.compare_shape' else {'ref': [a], 'render': [b]}
    try:
        MU.pre_check(MR.spec(name), images)
        return 'passed'
    except (MU.AgentRefusal, MU.Defect) as e:
        return type(e).__name__ + ': ' + str(e)[:240]


NAMES = ('measure.compare_shape', 'measure.compare_colour')
for label, env in (('hdri', CP.HDRI_ENV), ('rig', {'rig': 'studio', 'az_offset_deg': 35.0})):
    res = out[label] = {}
    made = CP.make_ref(env=env)           # a generator render's shot record, as the worker wrote it
    # the fake worker writes no projection; the real one does (worker.py: SH.projection's mm_per_px_* and px_*)
    rec = json.loads(json.dumps(dict(made['shot'], projection={'mm_per_px_face_ctr': 0.2, 'mm_per_px_nose_tip': 0.19})))
    png = os.path.join(tmp, label + '_ref1.png')
    with open(png, 'wb') as f:
        f.write(b'stand-in reference bytes ' + label.encode())
    with open(png, 'rb') as f:
        isha = hashlib.sha256(f.read()).hexdigest()
    sref = {'image_id': 'ref1', 'view': made['view'], 'size': made['size'], 'file': png, 'shot': 'ref1',
            'image_sha256': isha}
    raw = (json.dumps({'image_sha256': isha, 'person_id': PERSON, 'shot': 'ref1', 'record': rec}, sort_keys=True,
                      separators=(',', ':')) + '\n').encode()
    path = os.path.join(tmp, label + '_shot_records.jsonl')
    with open(path, 'wb') as f:
        f.write(raw)
    cfg = types.SimpleNamespace(shot_records={'path': path, 'sha256': hashlib.sha256(raw).hexdigest()})
    shots = RE.r3a_shot_records(cfg, [sref], PERSON)                   # the runner, before any process
    rj = os.path.join(tmp, label + '_refs.json')
    with open(rj, 'w', encoding='utf-8') as f:
        json.dump(RE.episode_refs([sref], {'shots': shots}), f)       # what open_session writes for the process
    got = SP.read_refs(rj)                                            # the episode process reads it
    res['through'] = [got[0]['shot'] == rec, {k: v for k, v in got[0].items() if k != 'shot'} ==
                      {k: v for k, v in sref.items() if k != 'shot'}]
    s, b, w, d = CP.agent_with(got)                                   # the agent's own face, camera and EV
    res['held'] = s.images['ref1']['shot'] == rec
    r, _ = d.cell([('render', {'views': ['match:ref1'], 'tier': 'P2'})])
    res['match'] = 'ok' if isinstance(r[0], dict) and 'ok' in r[0] else str(r[0])[:300]
    if res['match'] == 'ok':
        mid = r[0]['ok'][0]['image_id']
        m = s.images[mid]['shot']
        res['copied'] = sorted(k for k in PC.MATCH_COPY if k in rec and m.get(k) != rec[k])
        res['s57_match'] = {n: s57(n, img(s, 'ref1'), img(s, mid)) for n in NAMES}
    r2, _ = d.cell([('render', {'views': [made['view']], 'tier': 'P2'})])   # the agent's own shot of that view
    own = r2[0]['ok'][0]['image_id']
    res['s57_own'] = {n: s57(n, img(s, 'ref1'), img(s, own)) for n in NAMES}
    res['scale'] = scale(s.images['ref1']['shot'])
    res['scale_half'] = scale(s.images['ref1']['shot'], shape=(256, 192, 3))
    if label == 'hdri':                    # the runner's scale rule and _scale's agree on these records
        res['agree'] = {}
        for name, proj, rr in (('ok', {'mm_per_px_face_ctr': 0.2}, [384, 512]), ('int', {'mm_per_px_face_ctr': 1}, [384, 512]),
                               ('zero', {'mm_per_px_face_ctr': 0}, [384, 512]), ('neg', {'mm_per_px_face_ctr': -0.2}, [384, 512]),
                               ('bool', {'mm_per_px_face_ctr': True}, [384, 512]), ('text', {'mm_per_px_face_ctr': '0.2'}, [384, 512]),
                               ('none', None, [384, 512]), ('nan', {'mm_per_px_face_ctr': float('nan')}, [384, 512]),
                               ('res1', {'mm_per_px_face_ctr': 0.2}, [384]), ('res0', {'mm_per_px_face_ctr': 0.2}, [0, 512]),
                               ('restext', {'mm_per_px_face_ctr': 0.2}, [384, '512']), ('resnone', {'mm_per_px_face_ctr': 0.2}, None)):
            v = dict(rec, projection=proj, res=rr)
            res['agree'][name] = [RE.shot_record_problem(v) is None, not str(scale(v)).startswith('refused')]
print(json.dumps(out, sort_keys=True, default=str))
'''


@needs_file('design/primitives/serverlib/data/h3_reserve_registration.json',
            'the registration of the held-out view band')     # without it every render is refused
class TestMatchChain(unittest.TestCase):
    """p24c_f1 item 4: a worker-made shot record (m1_camera_pure_test's generator render on the fake
    RenderWorker, under the real backend, proto server and measure rules; no Blender) goes through the runner's shot
    records file (r3a_shot_records, episode_refs) into an episode process's references (scene_proc.read_refs) and an
    agent session with its own face, camera and EV: match:ref1 renders from it, copying P4's fields; S57's pre-check
    passes for compare_shape and compare_colour against the match render and refuses the agent's own render of the
    same view; compare_shape reads the scale from the reference's record (shape_body._scale), and the runner's scale
    rule agrees with _scale's."""

    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(prefix='f1m_', dir=T.TMP_BASE)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CHARGEN_LAPTOP='1', OPENBLAS_NUM_THREADS='1',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TMPDIR=cls.d)
        p = subprocess.run([sys.executable, '-I', '-B', '-c', PROBE_MATCH, T.ROOT, cls.d], capture_output=True,
                           text=True, timeout=900, stdin=subprocess.DEVNULL, env=env)
        if p.returncode != 0:
            raise RuntimeError(f'the match probe failed: {p.stderr[-3000:]}')
        cls.res = json.loads(p.stdout.strip().splitlines()[-1])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, ignore_errors=True)

    def test_the_record_drives_match_and_s57(self):
        self.assertEqual(self.res['copies'], [True, True])
        for label in ('hdri', 'rig'):
            with self.subTest(label):
                r = self.res[label]
                self.assertEqual(r['through'], [True, True])         # the record, and the rest of the ref as given
                self.assertTrue(r['held'])                            # the session's reference holds the record
                self.assertEqual(r['match'], 'ok')
                self.assertEqual(r['copied'], [])                    # every MATCH_COPY field of the record
                self.assertEqual(r['s57_match'], {'measure.compare_shape': 'passed',
                                                  'measure.compare_colour': 'passed'})
                for name, groups in (('measure.compare_shape', 'camera'), ('measure.compare_colour', 'ev')):
                    self.assertRegex(r['s57_own'][name], rf'^AgentRefusal: {re.escape(name)}: ref1 and r\d+ differ in '
                                                         rf'[a-z, ]*{groups}')

    def test_compare_shape_reads_the_scale_from_the_record(self):
        for label in ('hdri', 'rig'):
            with self.subTest(label):
                self.assertAlmostEqual(self.res[label]['scale'], 0.2)            # res [384, 512], decoded 512 x 384
                self.assertAlmostEqual(self.res[label]['scale_half'], 0.4)       # decoded at half size
        agree = self.res['hdri']['agree']
        self.assertEqual({k: v[0] for k, v in agree.items()}, {k: v[1] for k, v in agree.items()})
        self.assertEqual(sorted(k for k, v in agree.items() if v[0]), ['int', 'ok'])


@needs_file(POOL_CACHE, 'the pinned start face state (a face state built from the MetaHuman library)')
class TData(unittest.TestCase):
    """The real R3aFaceAuthority on D:'s data, no Blender: the pooled mean (P26a's T-START cache) and, when P26a's
    smoke draw is there, one drawn person (read in place, never printed): both starts load through their gates, under
    the label-free audit. r3a_setup takes an mh template (counted R3a is mh-only); with no Blender the probe's
    backend runs the pooled mean's topo template (topo stays for tests), whose built set is the face only, so the
    start rows are none here (the rows are TestEpisode's and TestStartOp's)."""

    @classmethod
    def setUpClass(cls):
        os.makedirs(D_SCRATCH, exist_ok=True)
        cls.d = tempfile.mkdtemp(prefix='p24c_', dir=D_SCRATCH)
        with open(POOL_CACHE, 'rb') as f:
            cls.sha = hashlib.sha256(f.read()).hexdigest()
        cls.pid = cls.psha = None
        if os.path.isfile(PERSON_STATE):
            with open(PERSON_STATE, 'rb') as f:
                raw = f.read()
            cls.pid, cls.psha = json.loads(raw)['id'], hashlib.sha256(raw).hexdigest()
        fix = T.R3aFix.__new__(T.R3aFix)
        fix.root = cls.d
        scr = {'prereg_amendments': [{'file': GATE.AMENDMENT, 'sha256': GATE.AMENDMENT_SHA256}]}
        pool_rows = [{'person_id': M.POOL_MEAN_ID, 'verdict': 'PASS', 'population': M.POOL_MEAN_POPULATION,
                      'block': None, 'cell': None, 'library': M.library(), 'k': None, 'face_sha256': cls.sha,
                      'recipe_sha256': '9' * 64, 'shots': [], 'screen': scr}]
        people_rows = [{'person_id': cls.pid, 'verdict': 'PASS', 'population': M.POPULATION, 'block': PERSON_BLOCK,
                        'cell': None, 'library': M.library(), 'k': 0, 'face_sha256': cls.psha,
                        'recipe_sha256': '8' * 64, 'shots': [], 'screen': scr}] if cls.pid else []
        pt, pth, pr, prh = fix._table('people', people_rows, {'go': True})
        person = None if not cls.pid else {'id': cls.pid, 'state': PERSON_STATE, 'sha256': cls.psha,
                                           'recipe_sha256': '8' * 64, 'block': PERSON_BLOCK}
        conf = {}
        for name, go in (('good', True), ('bad', False)):
            t, th, r, rh = fix._table(f'pool_{name}', pool_rows, {'go': go})
            conf[name] = os.path.join(cls.d, f'r3a_{name}.json')
            with open(conf[name], 'w') as f:
                json.dump({'start': {'state': POOL_CACHE, 'sha256': cls.sha, 'recipe_sha256': '9' * 64},
                           'pool_gate': {'table': t, 'table_sha256': th, 'report': r, 'report_sha256': rh},
                           'people_gate': {'table': pt, 'table_sha256': pth, 'report': pr, 'report_sha256': prh},
                           'person': person,
                           'start_rows': {'source': 'start_calls', 'seed': 1, 'episode_id': 'x', 'calls': []}
                           if person is None
                           else {'source': 'person', 'rows': [], 'rows_sha256': RE.rows_sha256([])}}, f)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CHARGEN_LAPTOP='1', OPENBLAS_NUM_THREADS='1',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CHARGEN_SESSION_BASE=cls.d)
        p = subprocess.run([sys.executable, '-I', '-B', '-c', PROBE_DATA, T.ROOT, conf['good'], conf['bad'],
                            cls.pid or ''], capture_output=True, text=True, timeout=1200, stdin=subprocess.DEVNULL,
                           env=env)
        if p.returncode != 0:
            raise RuntimeError(f'the data probe failed: {p.stderr[-3000:]}')
        cls.res = json.loads(p.stdout.strip().splitlines()[-1])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, ignore_errors=True)

    def test_the_start_on_the_real_authority(self):
        ref = {'library': 'identity_v21', 'id': 'r3a_pool_mean', 'sha256': self.sha}
        pool = self.res['pool']
        self.assertEqual(self.res['shape'], [])
        self.assertEqual(self.sha, 'bb90cafac794264d7c35796778057cc8468d6de6b3e351b43b34773272893e07')    # the S2 pin
        self.assertEqual(pool['info'], {'face': 'r3a_pool_mean', 'library': 'identity_v21', 'sha256': self.sha,
                                        'kind': 'pool_mean', 'source': 'start_calls', 'n_rows': 0})
        self.assertEqual(pool['gen'], ref)          # 17 Nov: backend.load_face recorded the start face
        self.assertEqual(pool['mode'], 'agent')      # the generator mode for that one call only
        ag = pool['agent']                           # fail safe (b): the agent's paths to doc.load_face still refuse
        self.assertEqual((ag['doc.load_face'], ag['r3a_start_face'], ag['mode'], ag['gen']),
                         (True, True, 'agent', True))
        self.assertIn('doc.load_face is not available to the agent', ag['backend'])
        self.assertEqual((pool['doc'][0], pool['doc'][1], pool['doc_sha_ok']), (ref, [], True))
        self.assertEqual(pool['accepted'], [{'tx': 'setup', 'name': 'r3a_start_face', 'kwargs': ref}])
        self.assertEqual(pool['second'], 'refused')
        self.assertEqual(pool['start_info'], ['defaults', 'drawn', 'explicit', 'n_calls', 'skin', 'skipped',
                                              'source', 'version'])        # start_calls' record (P6b's one form)

    def test_the_start_is_label_free_on_the_real_authority(self):
        """R-1: the real authority's start (the state file, the gate's tables and reports) opens no label
        file: the probe's own audit of every open in the op, and the op's guard."""
        self.assertGreater(self.res['pool']['opened'], 0)               # the audit sees the op's opens
        self.assertEqual(self.res['pool']['label_opened'], 0)
        if self.pid:
            self.assertEqual(self.res['person']['label_opened'], 0)
        self.assertEqual(self.res['guard_hits'], 0)

    @unittest.skipUnless(os.path.isfile(PERSON_STATE), f'needs a drawn person of the second development draw (private per-person data): {PERSON_STATE} is missing')
    def test_the_person_start_on_the_real_authority(self):
        """R2g-a: the task's own person face, registered next to the pooled mean, loads through the people gate;
        another sha256, an unregistered id and identity_v1 are refused."""
        pref = {'library': 'identity_v21', 'id': self.pid, 'sha256': self.psha}
        person = self.res['person']
        self.assertEqual(self.res['registered'], sorted(['r3a_pool_mean', self.pid]))
        self.assertEqual(person['info'], dict(face=self.pid, library='identity_v21', sha256=self.psha, kind='person',
                                              source='person', n_rows=0))
        self.assertEqual((person['gen'], person['second']), (pref, 'refused'))
        self.assertEqual(person['accepted'], [{'tx': 'setup', 'name': 'r3a_start_face', 'kwargs': pref}])
        self.assertEqual((person['same'], person['detail']), (True, ''))
        self.assertTrue(self.res['person_differs'])
        bad = self.res['person_bad']
        self.assertEqual(len(bad), 3)
        self.assertIn("not the registered face's", bad[0])
        self.assertIn('has not registered', bad[1])
        self.assertIn('not identity_v21', bad[2])

    def test_an_r3a_build_script_changes_nothing_on_the_real_backend(self):
        """p24c_f1 (SHOULD 3 (a)): after the pooled-mean start, an r3a build script's calls refuse with the fixed
        text and the backend's digests, the version and the Document are unchanged."""
        text = 'build scripts are not available in R3a, which takes python cells only; the call changed nothing'
        sc = self.res['script']
        self.assertEqual(sc['replies'], [{'error': text}] * 3)
        self.assertEqual((sc['same'], sc['changed']), ([True, True, True], []))

    def test_the_rebuild_replays_the_start(self):
        self.assertEqual((self.res['pool']['same'], self.res['pool']['detail']), (True, ''))
        self.assertNotEqual(self.res['without_start'], 'same')     # so the replay of gen['load_face'] is what holds

    def test_the_topo_template_is_the_pooled_mean(self):
        """The backend's topo form of the pooled mean (dev and tests only since 17 Nov): its blob is the pooled mean's
        rest, and identity_v1's default face is never opened."""
        (call,) = self.res['template_call']
        self.assertEqual((call['op'], call['kind'], call['blob']), ('load_template', 'topo', 0))
        self.assertNotIn('face', call['kw'])
        self.assertNotIn('library', call['kw'])
        self.assertEqual(call['blob_sha'], self.res['pool_rest_sha'])
        self.assertEqual(self.res['l2_1048_opened'], 0)              # identity_v1's default face: never opened

    def test_a_pool_gate_that_says_no(self):
        self.assertEqual(self.res['bad_gate'], SPROC.R3A_GATE_TEXT)


if __name__ == '__main__':
    try:
        unittest.main(verbosity=2)
    finally:
        T.cleanup()
