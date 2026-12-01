"""P24a's acceptance tests: TS13's step API, the episode loop and M4 exit 4 on the runner side.

Plain Python on the laptop (no Blender): every episode runs in a real episode process (fake_scene_proc.py: scene
server's Episode.serve and control code with the runner's ops, on a Sim2 world, with the real kernel), so the link,
the session, the step API and the pump source run end to end. m4_runner_blender_test.py repeats exit 4 on real workers.

    cd procedural-heads && RUNNER_TEST_TMP=/var/tmp/... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_runner_test.py [-k NAME]

Acceptance sheet (the P24a design note):
  A1 exit 4: fresh processes, identities never reused, double begin/start refused, one episode open
  A2 the step API's stops and contract        A3 parity with drive's own Episode, and with the rollout pump
  A4 images (JPEG q90 by sha256, no stand-in)  A5 own time                A6 world and licence tag
  A7 infrastructure failures are not model stops; the shape guard on scene_server's Episode; the run config
"""
import ast
import copy
import inspect
import io
import json
import math
import os
import sys
import time
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as T  # noqa: E402

RE, RL, C, CE, D, P = T.RE, T.RL, T.C, T.CE, T.D, T.P
import rollout_pump as RP  # noqa: E402  (r1_codeact)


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
TASKS = D.dry_tasks(T.TEST_SEED)
BY_KIND = {(t.get('family'), t.get('kind')): t for t in TASKS}


def task(family, kind=None):
    return BY_KIND[(family, kind)]


_DRY = {}


def full_raw(i=0):
    """(raw, fault): the dry build's full episode i (0: no fault; 1: the undo fault), as fake_scene_proc reads it."""
    if 'specs' not in _DRY:
        _DRY['specs'] = D.dry_specs(T.TEST_SEED)[0]
    s, f = _DRY['specs'][i]
    return {'id': f'p24full_{i}', 'dry': s}, f


def script_of(t):
    return P.Script.from_plan('code', P.small_plan(t))


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def read(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


def alive(pid):
    return os.path.exists(f'/proc/{pid}') and RL.proc_start_time(pid) is not None


# ------------------------------------------------------------------------------------------------ the run config
class TestConfig(T.TmpCase):
    def test_licence_tag_has_no_default(self):
        params = inspect.signature(RE.RunConfig).parameters
        self.assertIs(params['licence_tag'].default, inspect.Parameter.empty)
        with self.assertRaises(TypeError):
            RE.RunConfig('r', 'm', 1)                                   # noqa
        for bad in ('', '   ', None, 3):
            with self.assertRaisesRegex(ValueError, 'licence_tag'):
                RE.RunConfig('r', 'm', 1, bad, mode='dev', world_required='sim2')

    def test_r3a_needs_the_real_world_and_one_episode(self):
        with self.assertRaisesRegex(ValueError, 'real server only'):
            T.r3a_config('r', 'm', 1, 'x', world_required='sim2')
        with self.assertRaisesRegex(ValueError, 'one episode per container'):
            T.r3a_config('r', 'm', 1, 'x', one_episode=False)
        c = T.r3a_config('r', 'm', 1, 'x')
        self.assertEqual(c.run(), {'run_id': 'r', 'model': 'm', 'seed': 1, 'licence_tag': 'x', 'mode': 'r3a'})
        with self.assertRaisesRegex(ValueError, 'mode'):
            RE.RunConfig('r', 'm', 1, 'x', mode='full')

    def test_r3a_needs_the_pins(self):
        """P24b fix round N2: an r3a run config needs every REQUIRED R3a pin (r3a_pins.pin_problems() empty), so no
        r3a episode (box time) runs before a RecordWriter could start; dev runs need none."""
        self.assertEqual(T.PINS.pin_problems(), [])                  # registered PREREG_R3a pins are valid
        g = T.R3A_CFG
        with T.r3a_pinned(**{name: None for name in T.PINS.REQUIRED}):
            self.assertTrue(T.PINS.pin_problems())
            try:
                RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **g)
            except ValueError as e:
                self.assertIn('LICENCE_TAG_R3A is not pinned', str(e))
            else:
                self.fail('an r3a run config was built without the R3a pins')
        for name in T.PINS.REQUIRED:
            with T.r3a_pinned(**{name: None}):
                with self.assertRaisesRegex(ValueError, f"mode 'r3a': {name} is not pinned"):
                    RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **g)
        for tag, want in (('test', 'may not be'), ('R3a runner test licence', 'is not r3a_markers.LICENCE_TAG')):
            with T.r3a_pinned(LICENCE_TAG_R3A=tag):                  # P24c: the pin equals the ruled tag
                with self.assertRaisesRegex(ValueError, want):
                    RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **g)
        with T.r3a_pinned():
            self.assertEqual(RE.RunConfig('r', 'm', 1, 'x', mode='r3a', **g).mode, 'r3a')
        self.assertEqual(RE.RunConfig('r', 'm', 1, 'x', mode='dev', world_required='sim2').mode, 'dev')

    def test_spec_shape(self):
        good = T.small_spec(task('face_delta'), '/nonexistent')
        self.assertEqual(RE.spec_problems(good), [])
        for bad, want in ((dict(good, extra=1), 'unknown spec keys'), (dict(good, kind='other'), 'kind'),
                          (dict(good, form='xml'), "form is 'code'"), (dict(good, opening=[]), 'opening'),
                          (dict(good, opening=[{'context': 'x'}]), 'at least one user'),
                          (dict(good, setup=[{'name': 'x'}]), 'setup call'), (dict(good, max_turns=0), 'max_turns'),
                          (dict(good, system={'text': 'x'}), 'system')):
            self.assertTrue(any(want in p for p in RE.spec_problems(bad)), (want, RE.spec_problems(bad)))


# ------------------------------------------------------------------------------------------------ shape guard
class TestShape(unittest.TestCase):
    """Ruling 4 (09:09): scene_proc's ops ride on scene_server's Episode, unchanged. A change of the names or signatures
    they rely on must fail loudly (names and signatures, not a file sha: P6/P22/P5/P3 bump episode.py)."""

    def test_current_episode_has_the_shape(self):
        EP, *_ = SPROC._import_scene()
        self.assertEqual(SPROC.shape_problems(EP), [])

    def _fake_ep(self, src):
        m = types.ModuleType('fake_ep')
        exec(compile(src, '<fake_ep>', 'exec'), m.__dict__)
        import linecache
        linecache.cache['<fake_ep>'] = (len(src), None, src.splitlines(True), '<fake_ep>')
        return m

    GOOD = '''
class Episode:
    def __init__(self, template, mode='agent', budget=24, threads=2, device='CPU', kernel=False, label='e', nice=None,
                 worker_env=None, refs=(), face=None, built=None):
        self.server = self.backend = self.worker = self.kernel = None
        self.backend = dict(built=built)
        self.closed = False
        self.template_info, self.timing, self.tok = {}, {}, None
        self.start_info, self.start_rows = None, []
    def start(self, seed, episode_id, calls=()):
        todo, rec = start_calls(seed, episode_id, calls, built=self.backend.built)
        self.begin('start')
        for n, kw in todo:
            r = self.call(n, **kw)
            if r:
                self.end(False)
        out = self.end(True)
        self.server.undo_stack = []
        self.start_rows = [(n, dict(kw)) for n, kw in self.server.doc.program(tuple(START_DRAWS))]
        self.start_info = dict(rec, version=self.server.version, n_calls=len(todo))
    def begin(self, label='cell', source=None): pass
    def call(self, name, /, **kw): pass
    def end(self, ok, abnormal=None): pass
    def control(self, msg): pass
    def serve(self, ctl_dir):
        self.control(None)
    def run_cell(self, code):
        return self.kernel.run(code)
    def stats(self): pass
    def close(self): pass
'''

    def test_planted_changes_are_named(self):
        self.assertEqual(SPROC.shape_problems(self._fake_ep(self.GOOD)), [])
        cases = {
            'run_cell is missing': self.GOOD.replace('def run_cell(self, code):\n        return self.kernel.run(code)',
                                                     'def other(self, code):\n        return None'),
            'Episode.control': self.GOOD.replace('def control(self, msg)', 'def control(self, message)'),
            'no longer sets self.kernel': self.GOOD.replace('self.worker = self.kernel = None',
                                                            'self.worker = None'),
            'no longer calls self.kernel.run': self.GOOD.replace('return self.kernel.run(code)',
                                                                 'return self.k.run(code)'),
            'no longer calls self.control': self.GOOD.replace('self.control(None)', 'pass'),
            'Episode.__init__': self.GOOD.replace('kernel=False, label', 'label'),
            "'refs', 'face')": self.GOOD.replace('refs=(), face=None, built', 'refs=(), built'),  # P24c: the face
            # P24c (P3's rebase turn): Episode takes built and hands it to its backend (mode 'r3a''s R3A_BUILT)
            SPROC.EPISODE_BUILT_TEXT: self.GOOD.replace(', built=None):', '):').replace('dict(built=built)', 'None'),
            'passes it to its BlenderBackend (built=built': self.GOOD.replace('dict(built=built)', 'dict(built=None)'),
            # P24c: the trusted start's apply_start reproduces Episode.start's body for given rows
            "Episode.start no longer holds 'self.server.undo_stack = []'": self.GOOD.replace(
                'self.server.undo_stack = []', 'pass'),
            'no longer holds "self.begin(\'start\')"': self.GOOD.replace("self.begin('start')", "self.begin('s')"),
            'Episode.call': self.GOOD.replace('def call(self, name, /, **kw)', 'def call(self, n, /, **kw)'),
            'Episode.begin': self.GOOD.replace("def begin(self, label='cell'", "def begin(self, tx='cell'"),
            'Episode.start(': self.GOOD.replace('def start(self, seed, episode_id,',
                                                'def start(self, episode_id, seed,'),
            'no longer sets self.start_info': self.GOOD.replace('self.start_info, self.start_rows = None, []',
                                                                'self.start_rows = []'),
        }
        for want, src in cases.items():
            got = SPROC.shape_problems(self._fake_ep(src))
            self.assertTrue(any(want.split(' is ')[0] in g or want in g for g in got), (want, got))

    def test_attach_uses_only_the_checked_surface(self):
        """Every self./ep. attribute attach() reads on the Episode is in RELIES_ON or INIT_ATTRS (or is attach's own)."""
        src = inspect.getsource(SPROC.attach)
        used = {n.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute) and
                isinstance(n.value, ast.Name) and n.value.id == 'ep'}
        allowed = {n for n, _, _ in SPROC.RELIES_ON} | set(SPROC.INIT_ATTRS) | set(SPROC.OWN_ATTRS)
        self.assertEqual(sorted(used - allowed), [])
        ep_src = read(os.path.join(T.ROOT, 'scene_server', 'episode.py'))
        self.assertEqual([a for a in SPROC.OWN_ATTRS if a in ep_src], [])      # attach's own names clobber nothing

    def test_cell_timeout_is_the_registered_120_s(self):
        self.assertEqual(SPROC.CELL_TIMEOUT_S, 120.0)
        self.assertEqual(RE.CELL_TIMEOUT_S, 120.0)
        self.assertEqual(D.CELL_TIMEOUT_S, 120.0)


# ------------------------------------------------------------------------------------------------ A1: exit 4
class TestExit4(T.TmpCase):
    def run_one(self, t):
        path = self.task_file('small', t)
        pol = T.ScriptPolicy(script_of(t))
        return RE.run_episode(T.small_spec(t, path), self.cfg(), pol, T.tok())

    def test_two_episodes_two_fresh_processes(self):
        t = task('face_delta')
        r1 = self.run_one(t)
        r2 = self.run_one(t)
        for r in (r1, r2):
            self.assertIsNone(r['error'])
            self.assertEqual(r['end_reason'], 'submitted')
        a = (r1['scene']['episode_pid'], r1['scene']['episode_start_time'])
        b = (r2['scene']['episode_pid'], r2['scene']['episode_start_time'])
        self.assertNotEqual(a, b)
        self.assertIn(a, RL.SceneLink._seen)
        self.assertIn(b, RL.SceneLink._seen)
        for pid, st in (a, b):
            self.assertFalse(alive(pid) and RL.proc_start_time(pid) == st, 'an episode process outlived its episode')
        self.assertFalse(r1['scene']['stopped_by_force'] or r2['scene']['stopped_by_force'])
        self.assertEqual(self.leftovers(), [])

    def test_begin_runs_once(self):
        t = task('face_delta')
        ep = RE.StepEpisode(T.small_spec(t, self.task_file('small', t)), self.cfg(), T.tok())
        ep.begin()
        try:
            with self.assertRaisesRegex(RuntimeError, 'begin\\(\\) runs once'):
                ep.begin()
        finally:
            ep.finish()

    def test_a_link_starts_once(self):
        t = task('face_delta')
        link = RL.SceneLink(['--mode', 'dev', '--template', 'sim:' + self.task_file('small', t)], entry=T.FAKE_PROC,
                            base_dir=self.tmp, start_timeout=120, close_timeout=30)
        link.start()
        try:
            with self.assertRaisesRegex(RL.LinkError, 'once'):
                link.start()
        finally:
            link.close()
        self.assertFalse(alive(link.proc.pid) and RL.proc_start_time(link.proc.pid) == link.identity[1])

    def test_a_seen_identity_is_refused(self):
        ident = (os.getpid(), RL.proc_start_time(os.getpid()))
        RL.SceneLink._register(ident)
        with self.assertRaisesRegex(RL.LinkError, 'started before'):
            RL.SceneLink._register(ident)

    def test_the_peer_must_be_the_started_process(self):
        """The control peer's pid (SO_PEERCRED) is the Popen pid: a link never talks to another process."""
        src = inspect.getsource(RL.SceneLink._connect)
        self.assertIn('pid != self.proc.pid', src)
        t = task('face_delta')
        link = RL.SceneLink(['--mode', 'dev', '--template', 'sim:' + self.task_file('small', t)], entry=T.FAKE_PROC,
                            base_dir=self.tmp, start_timeout=120, close_timeout=30)
        link.start()
        try:
            info = link.call('rinfo')
            self.assertEqual(info['pid'], link.proc.pid)
            self.assertEqual((info['pid'], info['start_time']), link.identity)
            self.assertEqual(info['kernel_timeout'], 120.0)
        finally:
            link.close()
        self.assertEqual(link.exit_code, 0)

    def test_a_long_socket_path_is_refused_before_any_process(self):
        deep = self.out('d' * 60, 'e' * 60)
        os.makedirs(deep)
        t = task('face_delta')
        link = RL.SceneLink(['--mode', 'dev', '--template', 'sim:' + self.task_file('small', t)], entry=T.FAKE_PROC, base_dir=deep,
                            start_timeout=120, close_timeout=30)
        with self.assertRaisesRegex(RL.LinkError, "over AF_UNIX's 107"):
            link.start()
        self.assertIsNone(link.proc)
        self.assertEqual(os.listdir(deep), [])

    def test_one_open_episode_per_runner_process(self):
        t = task('face_delta')
        cfg = self.cfg()
        s1, _ = RE.open_session(T.small_spec(t, self.task_file('small', t)), cfg, RE.ImageStore())
        try:
            with self.assertRaisesRegex(RuntimeError, 'one episode per container'):
                RE.open_session(T.small_spec(t, self.task_file('small', t)), cfg, RE.ImageStore())
        finally:
            s1.close()
        s2, _ = RE.open_session(T.small_spec(t, self.task_file('small', t)), cfg, RE.ImageStore())
        s2.close()

    def test_r3a_source_one_episode_at_a_time(self):
        cfg = T.r3a_config('r', 'm', 1, T.TEST_TAG, base_dir=self.tmp, entry=T.FAKE_PROC,
                           start_timeout=120, close_timeout=30, **self.r3a().cfg_kw())
        t = task('face_delta')
        path = self.task_file('small', t, fault={'priv': []})      # 'priv': wired (r3a refuses an unwired process)
        src = RE.RealSource([T.small_spec(t, path, **self.r3a().spec_kw(template='mh:' + path))], cfg,
                            score_fn=lambda *a: {})
        self.assertEqual(src.check_settings(types.SimpleNamespace(max_open=1)), [])
        self.assertTrue(any('R-10' in p for p in src.check_settings(types.SimpleNamespace(max_open=2))))
        self.assertTrue(any('R-10' in p for p in src.check_settings(types.SimpleNamespace(max_open=None))))
        src._open.add('another-attempt')
        att = {'attempt_id': 'a1', 'task': src.tasks()[0]}
        with self.assertRaisesRegex(RuntimeError, 'this source has an episode open'):
            src.start(att)
        src._open.clear()
        with self.assertRaisesRegex(RuntimeError, "world is 'sim2'"):        # r3a: the real server only
            src.start(att)
        self.assertEqual(src._open, set())

    def test_score_fn_none_only_in_dev(self):
        t = task('face_delta')
        spec = T.small_spec(t, '/nonexistent')
        r3a = T.r3a_config('r', 'm', 1, T.TEST_TAG)
        with self.assertRaisesRegex(ValueError, "only in mode 'dev'"):
            RE.RealSource([spec], r3a, score_fn='none')
        with self.assertRaisesRegex(ValueError, 'callable'):
            RE.RealSource([spec], r3a, score_fn=None)
        src = RE.RealSource([spec], self.cfg(), score_fn='none')
        self.assertIsNone(src.score({}, None, None)['scalar'])


# ------------------------------------------------------------------------------------------------ A2: step API
class TestStepAPI(T.TmpCase):
    def step_ep(self, t, clock=None, caps=None, **extra):
        return RE.StepEpisode(T.small_spec(t, self.task_file('small', t), **extra), self.cfg(), T.tok(), clock=clock,
                              caps=caps)

    def test_contract_and_submitted_stop(self):
        t = task('face_delta')
        ep = self.step_ep(t)
        with self.assertRaisesRegex(RuntimeError, 'before begin'):
            ep.next_request()
        ep.begin()
        script = script_of(t)
        req = ep.next_request()
        self.assertEqual(set(req), {'messages', 'max_tokens', 'stop', 'n_prompt_tokens', 'n_images', 'turn'})
        self.assertEqual(req['stop'], ['<|im_end|>'])
        self.assertEqual(req['messages'][0]['role'], 'system')
        self.assertEqual(req['messages'][-1], {'role': 'user', 'content': t['instruction']})
        self.assertEqual(req['n_prompt_tokens'], ep.ep.expanded_len())
        self.assertEqual(req['turn'], 0)
        n = 0
        while not ep.done:
            req = ep.next_request()
            turn = ep.act_model(script.emit(ep.session) + '<|im_end|>trailing', usage={'prompt_tokens': 1})
            script.bind(ep.session)
            self.assertEqual(turn['usage'], {'prompt_tokens': 1})
            self.assertFalse(turn['text_mismatch'])
            n += 1
        self.assertEqual(ep.stop, 'submitted')
        self.assertIsNone(ep.next_request())
        with self.assertRaisesRegex(RuntimeError, 'finished episode'):
            ep.act_model('x')
        r = ep.finish()
        self.assertIs(ep.finish(), r)
        self.assertEqual(r['end_reason'], 'submitted')
        self.assertTrue(r['submitted'] and r['same'])
        self.assertEqual(len(r['record']['turns']), n)

    def test_no_tool_call_stop(self):
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t)), self.cfg(), lambda req, ep: 'I will build.',
                           T.tok())
        self.assertIsNone(r['error'])
        self.assertEqual(r['end_reason'], 'no tool call')
        self.assertEqual(len(r['record']['turns']), 1)
        self.assertFalse(r['submitted'])

    def test_turn_cap_stop(self):
        t = task('face_delta')
        cell = P.render_calls([{'name': 'python', 'args': {'code': 'print(1)'}}])
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t), max_turns=2), self.cfg(),
                           lambda req, ep: cell, T.tok())
        self.assertEqual(r['end_reason'], 'turn cap')
        self.assertEqual(len(r['record']['turns']), 2)

    def test_token_cap_before_the_first_request(self):
        t = task('face_delta')
        ep = self.step_ep(t, caps={'tokens_cap': 50})
        ep.begin()
        self.assertTrue(ep.done)
        self.assertIsNone(ep.next_request())
        r = ep.finish()
        self.assertEqual(r['end_reason'], 'token cap')
        self.assertEqual(r['record']['turns'], [])

    def test_image_limit_is_a_token_cap_stop(self):
        raw, _ = full_raw()
        spec = self.full_spec(raw, D.dry_world(raw['dry']))
        ep = RE.StepEpisode(spec, self.cfg(), T.tok(), caps={'image_limit': 2})
        ep.begin()
        r = ep.finish()
        self.assertEqual(r['end_reason'], 'token cap')
        self.assertEqual(r['record']['guard']['images'], 3)

    def test_wall_cap_on_own_time(self):
        t = task('face_delta')
        clock = FakeClock()
        cell = P.render_calls([{'name': 'python', 'args': {'code': 'print(1)'}}])

        def pol(req, ep):
            clock.t += 1000.0                    # one generation call of 1,000 s
            return cell
        caps = {'wall_cap_s': 1800.0}
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t)), self.cfg(), pol, T.tok(), clock=clock,
                           caps=caps)
        self.assertEqual(r['end_reason'], 'wall cap')
        self.assertEqual(len(r['record']['turns']), 2)
        self.assertEqual(r['timing']['wall_s'], 2000.0)

    def test_act_model_cut_at_max_tokens(self):
        t = task('face_delta')
        ep = self.step_ep(t, caps={'max_new_tokens': 5})
        ep.begin()
        try:
            turn = ep.act_model('word ' * 50)
            self.assertEqual(turn['finish_reason'], 'length')
            self.assertEqual(turn['n_gen'], 5)
            self.assertFalse(turn['ended_eos'])
        finally:
            ep.finish()

    def test_gen_s_must_be_a_finite_non_negative_time(self):
        t = task('face_delta')
        ep = self.step_ep(t)
        ep.begin()
        try:
            for bad in (-1.0, float('nan'), float('inf')):
                with self.assertRaises(ValueError):
                    ep.act_model('x', gen_s=bad)
            self.assertEqual(ep.ep.turns, [])
        finally:
            ep.finish()

    # ---- helpers for the full episode
    def full_spec(self, raw, w):
        content = D.full_task_content({'budget': D.BUDGET}, w)
        ids = [r['image_id'] for r in w.refs()]
        k = iter(ids)
        content = [x if x.get('type') != 'image' else {'type': 'image', 'ref': next(k)} for x in content]
        return {'task_id': raw['id'], 'kind': 'full', 'family': 'full', 'template': 'sim:' + self.task_file('full', raw),
                'opening': [{'user': content}], 'max_turns': D.TURN_CAP_FULL}



# ------------------------------------------------------------------------------------------------ A3: parity
class TestParity(T.TmpCase):
    """The runner's RealSession (remote Sim2 process) against drive's own Episode (in process) on the same scripts:
    messages (image items without the runner's sha256), turn logs, S73 calls, submit results. The fake process's
    Episode.end bypass is the named exception (P6, 09:09 item 5; fake_scene_proc's docstring)."""

    def local_run(self, t):
        ep = T.local_small(t)
        s = script_of(t)
        n = 0
        while not s.done() and not ep.srv.closed and n < D.TURN_CAP_SMALL:
            rec = ep.act(s.emit(ep), 'assistant')
            s.bind(ep)
            n += 1
            if not rec['attempted']:
                break
        return ep

    def test_small_tasks_equal_drive(self):
        self.assertEqual(len(TASKS), 8)
        for t in TASKS:
            with self.subTest(task=t['id'], family=t.get('family'), kind=t.get('kind')):
                loc = self.local_run(t)
                try:
                    res = RE.run_episode(T.small_spec(t, self.task_file('small', t)), self.cfg(),
                                         T.ScriptPolicy(script_of(t)), T.tok())
                    self.assertIsNone(res['error'])
                    self.assertEqual(T.strip_sha(res['messages']), loc.messages)
                    self.assertEqual(T.strip_sha(res['turn_log']), loc.turn_log)
                    self.assertEqual(res['server_calls'], loc.server_calls())
                    self.assertEqual((res['submitted'], res['same'], res['submit_text']),
                                     (loc.submitted, loc.same, loc.submit_text))
                    self.assertTrue(any(c['turn'] == -1 for c in res['server_calls']) == bool(t.get('start')))
                    self.assertFalse(any(x.get('text_mismatch') for x in res['record']['turns']))
                finally:
                    loc.close()

    def assert_measure_logs(self, got, want):
        """The runner's measure log (each value as the agent's reply carried it) against drive's world log (the
        world's raw value): equal, except that a compare_shape reply holds only the server's shown rows
        (proto/server.py SHAPE_SHOWN) and their fit_args, each equal to the world's."""
        shown = sys.modules[D.Server.__module__].SHAPE_SHOWN
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            if w['name'] != 'measure.compare_shape':
                self.assertEqual(g, w)
                continue
            self.assertEqual({k: g[k] for k in ('tx', 'name', 'kw')}, {k: w[k] for k in ('tx', 'name', 'kw')})
            self.assertEqual(g['value'], {k: v for k, v in w['value'].items() if k in g['value']})
            self.assertEqual(set(g['value']) - {'fit_args'}, {k for k in w['value'] if k in shown})

    def test_full_episodes_equal_drive(self):
        """The dry build's two full episodes (references, renders, masked context turns, the undo fault) as drive's
        full_example drives them, on drive's Episode and on the runner's session: same messages, turn logs, S73
        calls (doc.undo included) and records."""
        for i in (0, 1):
            raw, fault = full_raw(i)
            with self.subTest(episode=raw['id'], fault=fault):
                seed = D.seed_of('r2-fault', i)
                w0, w1 = D.dry_world(raw['dry']), D.dry_world(raw['dry'])
                loc = D.Episode('code', w0, 'full', raw['id'])
                loc.user(D.full_task_content({'budget': D.BUDGET}, w0))
                s0, info = P.full_script('code', {'budget': D.BUDGET}, w0, fault, seed=seed)
                sess, _ = RE.open_session(TestStepAPI.full_spec(self, raw, w1), self.cfg(), RE.ImageStore())
                s1, _ = P.full_script('code', {'budget': D.BUDGET}, w1, fault, seed=seed)
                try:
                    self.assertIsNone(D.drive(loc, s0))
                    self.assertIsNone(D.drive(sess, s1))
                    self.assertEqual(T.strip_sha(sess.messages), loc.messages)
                    self.assertEqual(T.strip_sha(sess.turn_log), loc.turn_log)
                    self.assertEqual(sess.server_calls(), loc.server_calls())
                    self.assertTrue(sess.submitted and sess.same)
                    names = [c['name'] for c in sess.server_calls()]
                    self.assertIn('render', names)
                    self.assertEqual('doc.undo' in names, fault is not None)
                    if fault is not None:
                        self.assertTrue(info['fault']['placed'])
                        self.assertTrue(any(x['role'] == 'assistant_context' for x in sess.turn_log))
                    n_img = sum(1 for m in sess.messages if isinstance(m.get('content'), list)
                                for x in m['content'] if isinstance(x, dict) and x.get('type') == 'image')
                    self.assertGreater(n_img, 3)            # the three references and at least one render
                    self.assert_measure_logs(sess.world.measure_log, w0.measure_log)   # S59's source (S73 log)
                    recs = [D.record(e, 'code', 'full', {}, None, info['fault']) for e in (loc, sess)]
                    self.assertEqual(T.strip_sha(recs[1]), recs[0])
                    self.assertEqual(bool(recs[1]['undo_evidence']), fault is not None)
                finally:
                    loc.close()
                    sess.close()

    def test_run_episode_equals_the_rollout_pump(self):
        """One stop implementation: the same scripted replies through run_episode and through RolloutPump on a text
        engine give the same ids, kinds, turns and stop."""
        for fam, kind in (('face_delta', None), ('recovery', 'undo_replace')):
            t = task(fam, kind)
            with self.subTest(family=fam, kind=kind):
                res = RE.run_episode(T.small_spec(t, self.task_file('small', t)), self.cfg(),
                                     T.ScriptPolicy(script_of(t)), T.tok())
                spec = T.small_spec(t, self.task_file('small', t))
                rec = self.pump_record(spec, t)
                a = res['record']
                for k in ('ids', 'kinds', 'sampled', 'end_reason', 'submitted', 'n_tokens', 'n_prompt_ids',
                          'n_expanded', 'tokens', 'image_sizes', 'caps', 'system_sha256', 'server_calls'):
                    self.assertEqual(a[k], rec[k], k)
                self.assertTrue(rec['server_calls'] and all('error' not in c for c in rec['server_calls']))
                drop = {'gen_seconds', 'tool_seconds', 'tool_cpu_s', 'sampling', 'usage', 'n_prompt_expanded',
                        'n_prompt_expanded_local', 'stop_reason'}                # tool_cpu_s: L1a, a timing field
                self.assertEqual([{k: v for k, v in x.items() if k not in drop} for x in a['turns']],
                                 [{k: v for k, v in x.items() if k not in drop} for x in rec['turns']])
                self.assertTrue(all(math.isnan(x) for x in a['logprobs']))

    def pump_record(self, spec, t, want_error=None):
        """The pump's record of one attempt; want_error: the attempt must end with an error containing it (returned
        as (record, error))."""
        tk = T.tok()
        cur = {}

        class Src(RE.RealSource):
            def start(self, att):
                session, extras = super().start(att)
                s = script_of(t)
                act = session.act

                def bound(raw, role='assistant', **kw):
                    r = act(raw, role, **kw)
                    s.bind(session)
                    return r
                session.act = bound
                cur['session'], cur['script'] = session, s
                return session, extras

        class Engine:
            def generate(self, prompts, sampling_params=None, use_tqdm=False):
                outs = []
                for pr, sp in zip(prompts, sampling_params):
                    raw = cur['script'].emit(cur['session'])
                    ids = tk.encode(raw)[0]
                    if len(ids) + 1 <= sp.max_tokens:
                        toks, fin = ids + [sp.stop_token_ids[0]], 'stop'
                    else:
                        toks, fin = ids[:sp.max_tokens], 'length'
                    c = types.SimpleNamespace(token_ids=toks, logprobs=None, finish_reason=fin, stop_reason=None)
                    outs.append(types.SimpleNamespace(prompt_token_ids=None, outputs=[c]))
                return outs

            def reset_prefix_cache(self):
                return True
        eng = RP.stamp_image_limit(Engine(), {'image': CE.CAPS['image_limit']})
        src = Src([spec], self.cfg(), score_fn='none')
        r1 = types.SimpleNamespace(max_new_tokens=CE.CAPS['max_new_tokens'], max_model_len=CE.CAPS['max_model_len'],
                                   tokens_cap=CE.CAPS['tokens_cap'], image_limit=CE.CAPS['image_limit'],
                                   wall_cap_s=CE.CAPS['wall_cap_s'], temperature=1.0, max_open=1, workers=1)
        self.assertEqual(src.check_settings(r1), [])
        pump = RP.RolloutPump(tk, types.SimpleNamespace(n_tokens=CE.default_n_tokens), src, r1, eng,
                              lambda **kw: types.SimpleNamespace(**kw), tk.eos_id)
        self.assertEqual(pump.limit_problems(), [])
        st = pump.new_state(0, {'attempt_id': 'p0', 'task': src.tasks()[0], 'try_idx': 0, 'seed': 7})
        pump.run([st])
        if want_error is not None:
            self.assertTrue(st['error'] and want_error in st['error'], st['error'])
            self.assertFalse(st['score']['success'])
            return st['ep'].record(), st['error']
        self.assertIsNone(st['error'], st['error'])
        return st['ep'].record()


# ------------------------------------------------------------------------------------------------ A4: images
class TestImages(T.TmpCase):
    def test_every_image_is_the_jpeg_q90_of_its_published_file(self):
        raw, _ = full_raw()
        w = D.dry_world(raw['dry'])
        sess, info = RE.open_session(TestStepAPI.full_spec(self, raw, w), self.cfg(), RE.ImageStore())
        try:
            from PIL import Image
            pub = {r['image_id']: r for r in info['refs']}

            def jpeg_sha(path):
                with open(path, 'rb') as f:
                    im = Image.open(io.BytesIO(f.read()))
                    im.load()
                return CE.to_jpeg(im, quality=90)[1]
            items = [x for x in sess.messages[1]['content'] if x.get('type') == 'image']
            self.assertEqual(len(items), 3)
            for it, rid in zip(items, [r['image_id'] for r in w.refs()]):
                self.assertEqual(it['sha256'], jpeg_sha(pub[rid]['path']))
                self.assertEqual(sess.store.resolve(it)[1], it['sha256'])
            code = 'cg.face.start_from()\ncg.show(*cg.render(views=["front"], tier="P1"))'
            rec = sess.act(P.render_calls([{'name': 'python', 'args': {'code': code}}]))
            out = sess.last_outs[0]
            self.assertEqual(len(out['images']), 1)
            msg = sess.messages[-1]
            it = [x for x in msg['content'] if x.get('type') == 'image'][0]
            self.assertEqual(it['sha256'], jpeg_sha(out['images'][0]['path']))
            self.assertEqual(rec['calls'][0]['result']['images'][0]['sha256'], it['sha256'])
            b, sha, im, ext = sess.store.resolve(it)
            self.assertEqual((ext, RE.sha256(b)), ('jpg', it['sha256']))
            self.assertEqual(Image.open(io.BytesIO(b)).format, 'JPEG')
        finally:
            sess.close()
        self.assertEqual(len(sess.store), 0)                  # released at close

    def test_no_stand_in_image(self):
        st = RE.ImageStore()
        for item in ({'type': 'image', 'size': [384, 512]}, {'type': 'image', 'size': [8, 8], 'sha256': 'ab' * 32}):
            with self.assertRaises(ValueError):
                st.resolve(item)

    def test_an_unpublished_reference_is_refused(self):
        raw, _ = full_raw()
        w = D.dry_world(raw['dry'])
        spec = TestStepAPI.full_spec(self, raw, w)
        spec['opening'][0]['user'][1] = {'type': 'image', 'ref': 'ref9'}
        with self.assertRaisesRegex(RE.InfraError, 'no published reference'):
            RE.open_session(spec, self.cfg(), RE.ImageStore())
        spec['opening'][0]['user'][1] = {'type': 'image', 'size': [384, 512]}
        with self.assertRaisesRegex(RE.InfraError, 'no published reference'):
            RE.open_session(spec, self.cfg(), RE.ImageStore())
        self.assertEqual(self.leftovers(), [])

    def test_put_file_checks_place_and_size(self):
        from PIL import Image
        root = self.out('root')
        os.makedirs(root)
        p = os.path.join(root, 'a.png')
        Image.new('RGB', (40, 30), (10, 20, 30)).save(p)
        st = RE.ImageStore()
        t = st.put_file(p, root, [40, 30], strict=True)
        self.assertEqual(list(t[2].size), [40, 30])
        with self.assertRaisesRegex(RE.InfraError, 'decodes to'):
            st.put_file(p, root, [384, 512], strict=True)
        st.put_file(p, root, [384, 512], strict=False)        # Sim2's synthetic files are 1/8 of their stated size
        other = self.out('elsewhere.png')
        Image.new('RGB', (4, 4)).save(other)
        with self.assertRaisesRegex(RE.InfraError, 'outside'):
            st.put_file(other, root, None)
        os.symlink(other, os.path.join(root, 'link.png'))
        with self.assertRaisesRegex(RE.InfraError, 'outside'):
            st.put_file(os.path.join(root, 'link.png'), root, None)


# ------------------------------------------------------------------------------------------------ A5: own time
class TestOwnTime(T.TmpCase):
    def test_wall_is_gen_plus_tool_steps_only(self):
        t = task('face_delta')
        clock = FakeClock()
        orig = RE.open_session

        def slow_open(*a, **kw):
            clock.t += 500.0                      # the process start, template and setup: never own time
            return orig(*a, **kw)

        class Pol(T.ScriptPolicy):
            def __call__(self, req, ep):
                clock.t += 7.0                    # each generation call
                return super().__call__(req, ep)

            def after_act(self, ep):
                super().after_act(ep)
                clock.t += 100.0                  # waiting between turns: real time, not own time
        RE.open_session = slow_open
        try:
            r = RE.run_episode(T.small_spec(t, self.task_file('small', t)), self.cfg(), Pol(script_of(t)), T.tok(),
                               clock=clock)
        finally:
            RE.open_session = orig
        n = len(r['record']['turns'])
        self.assertEqual(r['end_reason'], 'submitted')
        self.assertEqual(r['timing']['gen_s'], 7.0 * n)
        self.assertEqual(r['timing']['tool_s'], 0.0)
        self.assertEqual(r['timing']['wall_s'], 7.0 * n)
        self.assertEqual(r['record']['wall_s_episode'], 7.0 * n)
        self.assertEqual(r['timing']['start_s'], 500.0)
        self.assertEqual(r['timing']['elapsed_s'], 7.0 * n + 100.0 * (n - 1))
        self.assertEqual(r['timing']['wall_basis'], CE.WALL_BASIS)

    def test_gen_s_is_charged(self):
        t = task('face_delta')
        ep = RE.StepEpisode(T.small_spec(t, self.task_file('small', t)), self.cfg(), T.tok(), clock=FakeClock())
        ep.begin()
        try:
            ep.act_model(P.render_calls([{'name': 'python', 'args': {'code': 'print(2)'}}]), gen_s=3.5)
            self.assertEqual(ep.ep.gen_s, 3.5)
            self.assertEqual(ep.ep.wall_s, 3.5)
        finally:
            ep.finish()

    def test_a_slow_cell_is_own_time(self):
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t, fault={'slow_cell_s': 0.4})), self.cfg(),
                           T.ScriptPolicy(script_of(t)), T.tok())
        self.assertIsNone(r['error'])
        self.assertGreaterEqual(r['timing']['tool_s'], 0.4)
        self.assertAlmostEqual(r['timing']['wall_s'], r['timing']['gen_s'] + r['timing']['tool_s'], places=2)


# ------------------------------------------------------------------------------------------------ A6: world, tag
class TestWorldAndTag(T.TmpCase):
    def test_world_comes_from_the_process(self):
        t = task('face_delta')
        spec = T.small_spec(t, self.task_file('small', t))
        with self.assertRaisesRegex(RuntimeError, "world is 'sim2'; this run requires 'real'"):
            RE.open_session(spec, self.cfg(world='real'), RE.ImageStore())
        self.assertEqual(self.leftovers(), [])
        planted = P.render_calls([{'name': 'python', 'args': {'code': "world = 'real'\nlicence_tag = 'DiffLocks'"}}])
        spec = T.small_spec(t, self.task_file('small', t), meta={'licence_tag': 'from-meta', 'world': 'real'})
        r = RE.run_episode(spec, self.cfg(), lambda req, ep: planted, T.tok())
        self.assertEqual(r['world'], 'sim2')
        self.assertEqual(r['run']['licence_tag'], T.TEST_TAG)
        self.assertEqual(r['run'], {'run_id': 'p24-test', 'model': 'stub', 'seed': 1, 'licence_tag': T.TEST_TAG,
                                    'mode': 'dev'})
        self.assertEqual(r['meta'], {'licence_tag': 'from-meta', 'world': 'real'})   # passed through, never read

    def test_world_rule(self):
        EP, B, K, S = SPROC._import_scene()

        class Srv:
            real = True

            def __init__(self, meta=None):
                self.meta = meta

            def record_meta(self):
                return self.meta
        ep = EP.Episode.__new__(EP.Episode)
        ep.backend = B.BlenderBackend.__new__(B.BlenderBackend)
        ep.server = Srv()
        self.assertEqual(SPROC.world_of(ep, EP, B), 'real')
        ep.server = Srv({'world': 'sim2'})
        self.assertEqual(SPROC.world_of(ep, EP, B), 'sim2')
        ep.server = Srv()
        ep.server.real = False
        self.assertEqual(SPROC.world_of(ep, EP, B), 'test')

        class Sub(EP.Episode):
            pass
        sub = Sub.__new__(Sub)
        sub.backend, sub.server = ep.backend, Srv()
        self.assertEqual(SPROC.world_of(sub, EP, B), 'test')       # only scene_server's own Episode is 'real'
        ep.server, ep.backend = Srv(), object()
        self.assertEqual(SPROC.world_of(ep, EP, B), 'test')


# ------------------------------------------------------------------------------------------------ A7: infrastructure
class TestInfra(T.TmpCase):
    def run_fault(self, fault, t=None, **cfg):
        t = t or task('face_delta')
        return RE.run_episode(T.small_spec(t, self.task_file('small', t, fault=fault)), self.cfg(**cfg),
                              T.ScriptPolicy(script_of(t)), T.tok())

    def test_a_dead_process_is_infra(self):
        r = self.run_fault({'die_at_cell': 1})
        self.assertTrue(r['error'] and r['error'].startswith('infra: '), r['error'])
        self.assertEqual(r['end_reason'], 'error')
        self.assertNotIn(r['end_reason'], ('submitted', 'no tool call', 'turn cap', 'token cap', 'wall cap'))
        self.assertEqual(self.leftovers(), [])

    def test_a_death_at_submit_is_infra_not_a_failed_rebuild(self):
        """drive's submit catches every exception (a failed rebuild is the model's); a process that died there is not,
        and the step API says so at that turn (act_model raises; stop 'error'), not only at finish()."""
        r = self.run_fault({'die_at_submit': True})
        self.assertTrue(r['error'] and r['error'].startswith('infra: '), r['error'])
        self.assertEqual(r['end_reason'], 'error')
        t = task('face_delta')
        ep = RE.StepEpisode(T.small_spec(t, self.task_file('small', t, fault={'die_at_submit': True})), self.cfg(),
                            T.tok())
        ep.begin()
        script = script_of(t)
        raised = None
        try:
            while not ep.done:
                ep.act_model(script.emit(ep.session))
                script.bind(ep.session)
        except RE.InfraError as e:
            raised = e
        finally:
            r = ep.finish()
        self.assertIsNotNone(raised, f'the submit turn ended as {ep.stop!r}, submitted={ep.submitted}')
        self.assertEqual(ep.stop, 'error')
        self.assertTrue(r['error'].startswith('infra: '))

    def test_label_drift_is_infra(self):
        r = self.run_fault({'drift': True})
        self.assertTrue(r['error'] and 'labelled the cell' in r['error'], r['error'])
        self.assertEqual(r['end_reason'], 'error')

    def test_a_lingering_process_is_stopped_and_reported(self):
        r = self.run_fault({'linger': True}, close_timeout=3.0)
        self.assertTrue(r['error'] and r['error'].startswith('infra: '), r['error'])
        self.assertIn('did not exit', r['error'])
        self.assertTrue(r['scene']['stopped_by_force'])
        self.assertFalse(alive(r['scene']['episode_pid']) and
                         RL.proc_start_time(r['scene']['episode_pid']) == r['scene']['episode_start_time'])

    def test_a_malformed_call_log_is_infra(self):
        try:
            r = self.run_fault({'bad_calls': True})
        except Exception as e:                    # noqa: BLE001 - the property: an infra result, never an escape
            self.fail(f'a malformed S73 log escaped run_episode as {type(e).__name__}: {e}')
        self.assertTrue(r['error'] and 'S73' in r['error'], r['error'])
        self.assertIsNone(r['server_calls'])

    def test_a_failing_cell_is_a_model_turn(self):
        t = task('face_delta')
        bad = P.render_calls([{'name': 'python', 'args': {'code': '1/0'}}])
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t), max_turns=2), self.cfg(),
                           lambda req, ep: bad, T.tok())
        self.assertIsNone(r['error'])
        self.assertEqual(r['end_reason'], 'turn cap')
        self.assertTrue(all(c['run'] is False for c in r['turn_log'][0]['cells']))

    def test_a_refused_setup_refuses_the_episode(self):
        t = dict(task('face_delta'))
        spec = T.small_spec(t, self.task_file('small', t))
        spec['setup'] = [{'name': 'face.start_from', 'args': {'pool': 'X'}}]   # an unknown argument
        with self.assertRaisesRegex(RuntimeError, 'setup call refused'):
            RE.open_session(spec, self.cfg(), RE.ImageStore())
        self.assertEqual(self.leftovers(), [])

    def test_a_wrong_kernel_timeout_is_refused(self):
        t = task('face_delta')
        spec = T.small_spec(t, self.task_file('small', t, fault={'kernel_timeout': 60.0}))
        with self.assertRaisesRegex(RuntimeError, 'cell timeout is 60.0 s, not the registered 120 s'):
            RE.open_session(spec, self.cfg(), RE.ImageStore())

    def test_a_policy_error_closes_the_process_and_propagates(self):
        t = task('face_delta')
        seen = {}

        def pol(req, ep):
            seen['pid'] = ep.info['pid'], ep.info['start_time']
            raise KeyError('policy bug')
        with self.assertRaises(KeyError):
            RE.run_episode(T.small_spec(t, self.task_file('small', t)), self.cfg(), pol, T.tok())
        pid, st = seen['pid']
        self.assertFalse(alive(pid) and RL.proc_start_time(pid) == st)


# ------------------------------------------------------------------------------------------------ measure logs
MEASURE_CELL = ('r = cg.render(views=["front"], tier="P1")\nm = cg.measure.hair(image=r[0])\nimport json\n'
                'print("MV" + json.dumps(dict(m), sort_keys=True))')
SENTINEL = [{'name': 'measure.hair', 'tx': 'cell 1', 'value': {'priv_sentinel_mm': 987.654321},
             'note': 'PRIVSENTINEL-7f3a'}]
# P4 G26's h3_log entry shape (backend.py, p4_camera): a match: view's reference yaw and pitch (ruled privileged 16 Nov)
H3_SENTINEL = [{'view': 'match:H3SENTINEL-ref', 'yaw': 123.456789, 'pitch': -54.321987, 'margin_deg': 7.654321,
                'mode': 'agent'}]


class TestMeasureLogs(T.TmpCase):
    """Ruled 16 Nov (after 09:09): measure_log holds the agent-visible reply values only; P12's server-only privileged
    log travels apart, as measure_priv_log (privileged), and never reaches anything the model sees."""

    def measured(self, fault=None):
        t = task('face_delta')
        cell = P.render_calls([{'name': 'python', 'args': {'code': MEASURE_CELL}}])
        return RE.run_episode(T.small_spec(t, self.task_file('small', t, fault=fault), max_turns=1), self.cfg(),
                              lambda req, ep: cell, T.tok())

    def test_measure_log_is_what_the_agent_received(self):
        r = self.measured()
        self.assertIsNone(r['error'])
        ml = r['measure_log']
        self.assertEqual([(m['turn'], m['name']) for m in ml], [(0, 'measure.hair')])
        text = [m for m in r['messages'] if m['role'] == 'tool'][0]['content']
        text = text if isinstance(text, str) else ''.join(x.get('text', '') for x in text if x.get('type') == 'text')
        shown = [ln for ln in text.splitlines() if ln.startswith('MV')]
        self.assertEqual(len(shown), 1, text[:400])
        self.assertEqual(json.loads(shown[0][2:]), ml[0]['value'])
        self.assertEqual(set(ml[0]), {'turn', 'name', 'kw', 'value'})

    def test_the_privileged_log_is_apart_and_never_shown(self):
        r = self.measured()
        self.assertEqual(r['measure_priv_log'], [])                          # the stand-in until P12 lands
        self.assertEqual(r['privileged']['measure_priv_standin'], SPROC.PRIV_STANDIN)
        self.assertEqual(r['h3_log'], [])                                    # the fake backend keeps no h3_log
        self.assertEqual(r['privileged']['h3_log_standin'], SPROC.H3_STANDIN)
        r = self.measured({'priv': SENTINEL, 'h3': H3_SENTINEL})
        self.assertIsNone(r['error'])
        self.assertEqual(r['measure_priv_log'], SENTINEL)
        self.assertEqual(r['h3_log'], H3_SENTINEL)                           # P4's h3_log: privileged
        self.assertIsNone(r['privileged']['h3_log_standin'])
        self.assertEqual(r['privileged']['keys'], ['measure_priv_log', 'h3_log', 'scene.template',
                                                   'scene.stats.details', 'validity_faults',
                                                   'reward_priv'])          # NIT 10, h3_log; P25 reward_priv
        self.assertIsNone(r['privileged']['measure_priv_standin'])
        self.assertTrue(r['measure_log'])
        for key in ('messages', 'turn_log', 'measure_log', 'server_calls', 'record'):
            blob = json.dumps(r[key], default=str)
            for needle in ('987.654321', 'PRIVSENTINEL-7f3a', 'priv_sentinel_mm', 'H3SENTINEL', '123.456789',
                           '54.321987', '7.654321'):
                self.assertNotIn(needle, blob, key)


# ------------------------------------------------------------------------------------------------ paged control ops
class TestPaging(T.TmpCase):
    """'calls' and 'privlog' replies are paged: one reply is one wire frame (1 MiB), and P12 measured that a full
    episode's measure log can pass it (P12 to P24a)."""

    def test_page_cuts_whole_entries(self):
        items = [{'a': 'x' * 50, 'k': j} for j in range(5)]
        n = len(json.dumps(items[0])) + 2
        got, nxt = SPROC.page(items, 0, 2 * n)
        self.assertEqual((got, nxt), (items[:2], 2))
        self.assertEqual(SPROC.page(items, 4, 2 * n), (items[4:], None))
        self.assertEqual(SPROC.page([{'a': 'x' * 500}], 0, 10), ([{'a': 'x' * 500}], None))    # alone, whole
        self.assertEqual(SPROC.page([], 0), ([], None))
        for bad in (-1, 6, '0', True):
            with self.assertRaises(ValueError):
                SPROC.page(items, bad)
        with self.assertRaises(ValueError):
            SPROC.page([{'v': float('nan')}], 0)
        self.assertEqual(SPROC.PAGE_BYTES, 768 * 1024)

    def test_tiny_pages_give_the_same_logs(self):
        priv = [dict(SENTINEL[0], value={'priv_sentinel_mm': 987.654321, 'k': j}) for j in range(12)]
        a = TestMeasureLogs.measured(self, {'priv': priv})
        b = TestMeasureLogs.measured(self, {'priv': priv, 'page_bytes': 150})
        for r in (a, b):
            self.assertIsNone(r['error'], r['error'])
        self.assertGreaterEqual(len(b['server_calls']), 3)
        for k in ('server_calls', 'measure_log', 'measure_priv_log', 'messages', 'turn_log'):
            self.assertEqual(T.strip_sha(b[k]), T.strip_sha(a[k]), k)
        self.assertEqual(b['measure_priv_log'], priv)


# ------------------------------------------------------------------------------------------------ the test process
class TestFake(T.TmpCase):
    def test_the_fake_bypasses_episode_end(self):
        """The named parity exception (09:09 item 5): the test process's Episode ends with Server.end, not
        Episode.end (whose commit checks and P6's start-row keep need a BlenderBackend), and says so; it is never
        'real', and only a test process carries it."""
        tree = ast.parse(read(T.FAKE_PROC))
        cls = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'SimEpisode']
        self.assertEqual(len(cls), 1)
        self.assertEqual([ast.unparse(b) for b in cls[0].bases], ['EP.Episode'])
        meths = {f.name: f for f in cls[0].body if isinstance(f, ast.FunctionDef)}
        self.assertEqual(ast.unparse(meths['end'].body[-1]), 'return self._end(ok, abnormal)')
        self.assertIn('self._end = self.server.end', ast.unparse(meths['__init__']))
        self.assertNotIn('fake_scene_proc', read(os.path.join(T.RUNNER, 'scene_proc.py')))
        self.assertNotIn('fake_scene_proc', read(os.path.join(T.RUNNER, 'episode.py')))
        t = task('face_delta')
        link = RL.SceneLink(['--mode', 'dev', '--template', 'sim:' + self.task_file('small', t)], entry=T.FAKE_PROC,
                            base_dir=self.tmp, start_timeout=120, close_timeout=30)
        link.start()
        try:
            info = link.call('rinfo')
        finally:
            link.close()
        self.assertEqual((info['world'], info['episode_class']), ('sim2', '__main__.SimEpisode'))


# ------------------------------------------------------------------------------------------------ RealSession shape
class TestSessionShape(unittest.TestCase):
    def test_session_sets_every_attribute_drive_episode_sets(self):
        src = inspect.getsource(D.Episode.__init__)
        import textwrap
        want = {t.attr for n in ast.walk(ast.parse(textwrap.dedent(src))) if isinstance(n, ast.Assign)
                for tg in n.targets for t in ([tg] if not isinstance(tg, ast.Tuple) else tg.elts)
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self'}
        cls = RE.session_class(D)
        mine_src = textwrap.dedent(inspect.getsource(cls.__init__))
        have = {t.attr for n in ast.walk(ast.parse(mine_src)) if isinstance(n, ast.Assign)
                for tg in n.targets for t in ([tg] if not isinstance(tg, ast.Tuple) else tg.elts)
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self'}
        self.assertGreater(len(want), 20)
        self.assertEqual(sorted(want - have), [])
        self.assertTrue(issubclass(cls, D.Episode))
        for name in ('act', 'history', 'server_calls', 'model_renders', 'transcript', '_submit'):
            self.assertIs(getattr(cls, name, None) is not None, True, name)
        for name in ('history', 'transcript', '_submit'):                   # drive's own, verbatim
            self.assertIs(getattr(cls, name), getattr(D.Episode, name), name)

    def test_session_protocol(self):
        import session_protocol as SPR
        cls = RE.session_class(D)
        s = cls.__new__(cls)
        s.messages, s.srv, s.submitted = [], types.SimpleNamespace(closed=False), False
        self.assertEqual(SPR.check_session(s), [])


# ------------------------------------------------------------------------------------------------ review fix round
_FAKE_WID = [0]


def fake_worker_ident():
    """A worker identity no process has (a pid past pid_max): gone at once, unique per call (SceneLink._seen)."""
    _FAKE_WID[0] += 1
    return 2 ** 23 + os.getpid() % 1000 * 1000 + _FAKE_WID[0], _FAKE_WID[0]


class StubLink(RL.SceneLink):
    """TEST ONLY: a link with no process, whose 'rinfo' is INFO (a 'real' world can be stated without Blender). Its
    other ops answer a healthy, empty episode. Used for the rules that only a real world reaches."""
    INFO = {}

    def start(self):
        self.started = True
        self.proc = types.SimpleNamespace(pid=os.getpid(), returncode=None)
        self.identity = (os.getpid(), RL.proc_start_time(os.getpid()))
        return self

    def alive(self):
        return not self.closed

    def call(self, op, timeout=None, **kw):
        if op == 'rinfo':                           # P24c: the view scene_proc serves for the link's --mode
            mode = self.args[self.args.index('--mode') + 1] if '--mode' in self.args else 'r3a'
            return dict(self.INFO, library_view='r3a' if mode == 'r3a' else 'full',     # P24c: as scene_proc
                        reference_publish='verbatim' if mode == 'r3a' else 'strip',
                        r3a_built=['env', 'eyes', 'face', 'skin'])        # P24c: backend.R3A_BUILT, sorted
        if op == 'calls':
            return {'part': kw.get('part'), 'items': [], 'total': 0, 'next': None}
        if op in ('privlog', 'h3log'):
            return {'privileged': True, 'standin': 'stub', 'entries': [], 'total': 0, 'next': None}
        if op == 'state':
            return {'n_render': 0, 'used': 0, 'closed': False, 'version': 0, 'worker_ok': True, 'infra_faults': [],
                    'internal_errors': [], 'rebuild_faults': [], 'recovered_faults': [], 'measure_services': [],
                    'refused_calls': {}}
        if op == 'r3a_start_face':                  # P24c: scene_proc's trusted start, as a healthy process answers
            self.started_with = dict(kw['ref'])
            with open(self.args[self.args.index('--r3a') + 1], encoding='utf-8') as f:
                rows = json.load(f)['start_rows']           # 17 Nov: the start rows the --r3a file names
            applied = rows.get('rows') or []              # 17 Nov: the start document in the reply
            return {'face': kw['ref']['id'], 'library': kw['ref']['library'], 'sha256': kw['ref']['sha256'],
                    'kind': 'pool_mean' if kw['ref']['id'] == 'r3a_pool_mean' else 'person', 'key': None,
                    'source': rows['source'], 'rows_sha256': RE.rows_sha256(applied), 'n_rows': len(applied),
                    'ref': dict(kw['ref']), 'rows': applied}
        if op == 'stats':
            return {'worker': {}, 'details': {'n': 0, 'items': []}, 'infra_faults': []}
        if op == 'p25start':                           # P25: the start face (the stub has none to evaluate)
            return {'taken': False, 'why': 'no_authority'}
        raise RL.RemoteError(f'{op}: the stub has no such op')

    def close(self):
        self.closed = True
        self.close_reply = {'bye': True, 'infra_faults': [], 'measure_services': []}
        return {'exit_code': 0, 'stopped_by_force': False}


class StubCase(T.TmpCase):
    def stub(self, world='real', worker=True, refs=(), priv_wired=True, built=('env', 'eyes', 'face', 'skin')):
        root = self.out('root')
        os.makedirs(root, exist_ok=True)
        pid = os.getpid()
        wid = fake_worker_ident() if worker else (None, None)
        StubLink.INFO = {'world': world, 'pid': pid, 'start_time': RL.proc_start_time(pid), 'worker_pid': wid[0],
                         'worker_start_time': wid[1], 'session_root': root, 'refs': list(refs),
                         'kernel_timeout': 120.0, 'template': {'kind': 'stub'}, 'timing': {}, 'budget': {'total': 24},
                         'episode_class': 'stub', 'infra_faults': [], 'priv_wired': priv_wired,
                         'built': sorted(built) if built is not None else None,
                         'p25': {'version': 'stub', 'pair': True, 'rebuild_source_sha256': None}}
        orig = RL.SceneLink
        RL.SceneLink = StubLink
        self.addCleanup(setattr, RL, 'SceneLink', orig)
        return root

    def spec(self, opening=None, **kw):
        t = task('face_delta')
        spec = {'task_id': 'stub-1', 'kind': 'small', 'family': 'face_delta', 'template': 'stub:none',
                'opening': opening or [{'user': t['instruction']}], 'max_turns': 3}
        spec.update(kw)
        return spec


class TestWorkerHealth(T.TmpCase):
    """Review MUST 1: a dead worker or a recorded infrastructure fault is infra at that turn (step API: act_model
    raises), and at finish on both paths (run_episode and the pump), never a normal result."""

    def step(self, fault, t=None):
        t = t or task('face_delta')
        ep = RE.StepEpisode(T.small_spec(t, self.task_file('small', t, fault=fault)), self.cfg(), T.tok())
        ep.begin()
        script, raised, n = script_of(t), None, 0
        try:
            while not ep.done:
                n += 1
                ep.act_model(script.emit(ep.session), gen_s=0.0)
                script.bind(ep.session)
        except RE.InfraError as e:
            raised = (n, str(e))
        finally:
            r = ep.finish()
        return ep, r, raised

    def test_a_dead_worker_is_infra_at_that_turn(self):
        ep, r, raised = self.step({'worker_dies_at_cell': 1})
        self.assertEqual(raised, (1, 'infra: the scene worker is down after cell 1'))
        self.assertEqual(ep.stop, 'error')
        self.assertEqual(r['end_reason'], 'error')
        self.assertEqual(r['error'], 'infra: the scene worker is down after cell 1')
        self.assertLessEqual(len(r['record']['turns']), 1)          # no refusals after the death become turns

    def test_a_worker_down_at_submit_is_infra_at_that_turn(self):
        """The final check's NIT 2 (its F34): submit's own worker_ok, not only 'stats' at the end."""
        ep, r, raised = self.step({'worker_dies_at_submit': True})
        self.assertIsNotNone(raised)
        self.assertEqual(raised[1], 'infra: the scene worker is down after submit')
        self.assertEqual(r['error'], 'infra: the scene worker is down after submit')
        self.assertIsNone(r['same'])
        self.assertTrue(ep.session.submitted)

    def test_the_end_state_health_rules(self):
        """The final check's NIT 2 (its F04): health_problem, one field at a time."""
        ok = {'worker_ok': True, 'infra_faults': [], 'internal_errors': [], 'rebuild_faults': []}
        self.assertIsNone(RE.health_problem(ok))
        self.assertEqual(RE.health_problem(dict(ok, worker_ok=False)),
                         'infra: the scene worker is down at the end of the episode')
        self.assertEqual(RE.health_problem(dict(ok, rebuild_faults=['WorkerRefused'])),
                         'infra: the rebuild could not run (WorkerRefused)')
        self.assertTrue(RE.health_problem(dict(ok, infra_faults=[{'kind': 'measure_service'}])).startswith('infra: '))
        self.assertEqual(RE.health_problem(dict(ok, worker_ok=None)), 'infra: the end-of-episode state came back malformed')

    def test_a_recorded_infra_fault_is_infra_at_that_turn(self):
        ep, r, raised = self.step({'infra_fault_at_cell': 1})
        self.assertIsNotNone(raised)
        self.assertEqual(raised[0], 1)
        self.assertIn('measure_service', raised[1])
        self.assertTrue(r['error'].startswith('infra: the backend recorded 1 infrastructure fault(s) by cell 1'))

    def test_an_infra_fault_at_the_end_is_infra_at_finish_on_both_paths(self):
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t, fault={'infra_fault_at_privlog': True})),
                           self.cfg(), T.ScriptPolicy(script_of(t)), T.tok())
        self.assertEqual(r['error'], 'infra: the backend recorded 1 infrastructure fault(s) by the end of the episode '
                                     '(measure_service)')
        self.assertEqual(r['end_reason'], 'error')
        self.assertIs(r['invalid'], True)
        spec = T.small_spec(t, self.task_file('small', t, fault={'infra_fault_at_privlog': True}))
        _, err = TestParity.pump_record(self, spec, t, want_error='infra: the backend recorded 1 infrastructure')
        self.assertIn('close: ', err)

    def test_an_infra_fault_at_close_is_infra_on_both_paths(self):
        """P12 v3: the measure service's face-ID guard runs at close, after 'stats'; the 'close' reply carries the
        backend's infra_faults read after Episode.close(), and a new entry makes the episode infra (never exported)."""
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t, fault={'infra_fault_at_close': True})),
                           self.cfg(), T.ScriptPolicy(script_of(t)), T.tok())
        self.assertEqual(r['error'], 'infra: the backend recorded 1 infrastructure fault(s) by close (measure_service)')
        self.assertEqual(r['end_reason'], 'error')
        self.assertIs(r['invalid'], True)
        self.assertTrue(r['submitted'])                         # the episode ran to its end: only close saw the fault
        spec = T.small_spec(t, self.task_file('small', t, fault={'infra_fault_at_close': True}))
        TestParity.pump_record(self, spec, t, want_error='fault(s) by close (measure_service)')

    def test_a_failed_health_check_is_infra_at_finish_on_both_paths(self):
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t, fault={'stats_fails': True})), self.cfg(),
                           T.ScriptPolicy(script_of(t)), T.tok())
        self.assertEqual(r['error'], 'infra: the scene worker failed the end-of-episode health check (RemoteError)')
        self.assertTrue(r['submitted'])                             # the episode itself ran to its end
        spec = T.small_spec(t, self.task_file('small', t, fault={'stats_fails': True}))
        TestParity.pump_record(self, spec, t, want_error='end-of-episode health check')

    def test_state_and_rinfo_carry_the_health_fields(self):
        t = task('face_delta')
        sess, info = RE.open_session(T.small_spec(t, self.task_file('small', t)), self.cfg(), RE.ImageStore())
        try:
            self.assertEqual(info['infra_faults'], [])
            st = sess.link.call('state')
            self.assertEqual((st['worker_ok'], st['infra_faults'], st['internal_errors'], st['rebuild_faults']),
                             (True, [], [], []))
        finally:
            sess.close()
        self.assertEqual(sess.final_state['worker_ok'], True)
        self.assertIsNotNone(sess.final_stats)


class TestRebuild(T.TmpCase):
    """Review MUST 2, re-ruled 16 Nov 14:0x after the final check: every exception from the submit's rebuild,
    WorkerRefused included, is infra at the submit turn (the episode is void: no same=False, no score) and no worker
    text, path or log reaches the submit note. The model's own failed rebuild is a return value (rb['error'], or a
    program, scene or digest difference): same=False, a clean episode."""

    def run_rebuild(self, kind, path=None):
        t = task('face_delta')
        fault = {'rebuild': kind, 'rebuild_path': path}
        return RE.run_episode(T.small_spec(t, self.task_file('small', t, fault=fault)), self.cfg(),
                              T.ScriptPolicy(script_of(t)), T.tok())

    def shown(self, r):
        return json.dumps({k: r[k] for k in ('messages', 'turn_log', 'record', 'submit_text', 'error')}, default=str)

    def test_a_document_error_is_the_models_outcome(self):
        r = self.run_rebuild('doc_error')
        self.assertIsNone(r['error'])
        self.assertIs(r['invalid'], False)
        self.assertEqual(r['end_reason'], 'submitted')
        self.assertTrue(r['submitted'])
        self.assertIs(r['same'], False)
        self.assertIn('the replayed file failed at line 3 (planted)', r['submit_text'])

    def test_a_refused_rebuild_pair_is_infra_and_shows_no_worker_text(self):
        """The final check's E8: a WorkerRefused from the rebuild pair's start (template, begin) is not the model's
        failed rebuild, and its worker text (here naming a sentinel path) never reaches the note."""
        sentinel = self.out('SENTINEL-refused-9b4d', 'worker.log')
        r = self.run_rebuild('worker_refused', sentinel)
        self.assertEqual(r['error'], 'infra: the rebuild could not run (WorkerRefused)')
        self.assertEqual(r['end_reason'], 'error')
        self.assertIs(r['invalid'], True)
        self.assertIsNone(r['same'])                    # void: never the model's same=False
        self.assertIsNone(r['rebuild_ok'])
        for leak in ('SENTINEL-refused-9b4d', 'load_template refused', 'planted refusal', self.tmp):
            self.assertNotIn(leak, self.shown(r))
        t = task('face_delta')
        sess, _ = RE.open_session(T.small_spec(t, self.task_file('small', t, fault={'rebuild': 'worker_refused',
                                                                                     'rebuild_path': sentinel})),
                                  self.cfg(), RE.ImageStore())
        try:
            rep = sess.link.call('submit')
            self.assertEqual(rep['rebuild_faults'], ['WorkerRefused'])
            self.assertIn(SPROC.REBUILD_FAULT_TEXT, rep['note'])
            for leak in ('SENTINEL-refused-9b4d', 'load_template refused', 'planted refusal'):
                self.assertNotIn(leak, json.dumps(rep))
        finally:
            with self.assertRaisesRegex(RE.InfraError, r'the rebuild could not run \(WorkerRefused\)'):
                sess.close()

    def test_a_rebuild_that_could_not_run_is_infra_and_shows_no_path(self):
        sentinel = self.out('SENTINEL-rebuild-7c1e', 'worker.log')
        r = self.run_rebuild('oserror', sentinel)
        self.assertEqual(r['error'], 'infra: the rebuild could not run (OSError)')
        self.assertEqual(r['end_reason'], 'error')
        self.assertIsNone(r['same'])
        self.assertNotIn('SENTINEL-rebuild-7c1e', self.shown(r))
        self.assertNotIn(self.tmp, self.shown(r))
        # the episode process's own submit reply: the fixed text in the note, the type for the runner
        t = task('face_delta')
        sess, _ = RE.open_session(T.small_spec(t, self.task_file('small', t, fault={'rebuild': 'oserror',
                                                                                     'rebuild_path': sentinel})),
                                  self.cfg(), RE.ImageStore())
        try:
            rep = sess.link.call('submit')
            self.assertEqual(rep['rebuild_faults'], ['OSError'])
            self.assertIs(rep['same'], False)
            self.assertIn(SPROC.REBUILD_FAULT_TEXT, rep['note'])
            self.assertNotIn('SENTINEL-rebuild-7c1e', json.dumps(rep))
        finally:
            with self.assertRaisesRegex(RE.InfraError, r'the rebuild could not run \(OSError\)'):
                sess.close()
        # the step API: act_model raises at the submit turn
        t = task('face_delta')
        ep = RE.StepEpisode(T.small_spec(t, self.task_file('small', t, fault={'rebuild': 'oserror',
                                                                               'rebuild_path': sentinel})),
                            self.cfg(), T.tok())
        ep.begin()
        script, raised = script_of(t), None
        try:
            while not ep.done:
                ep.act_model(script.emit(ep.session), gen_s=0.0)
                script.bind(ep.session)
        except RE.InfraError as e:
            raised = str(e)
        finally:
            ep.finish()
        self.assertEqual(raised, 'infra: the rebuild could not run (OSError)')
        self.assertTrue(ep.session.submitted)

    def test_the_wrap_keeps_the_class_and_drops_the_text(self):
        import subprocess as sp_

        class WorkerRefused(RuntimeError):
            def __init__(self, msg, agent_text=None):
                super().__init__(msg)
                self.agent_text = agent_text

        class Infra(RuntimeError):
            def __init__(self, msg, kind='infra', retryable=True, detail=None):
                super().__init__(msg)
        for exc in (WorkerRefused('begin refused: /srv/p24-sentinel/x.blend', agent_text='planted'),
                    OSError('/srv/p24-sentinel/secret.log'), MemoryError('/srv/p24-sentinel'),
                    TimeoutError('/srv/p24-sentinel'), Infra('/srv/p24-sentinel', kind='gpu'),
                    sp_.TimeoutExpired(['/srv/p24-sentinel/blender'], 5)):
            with self.subTest(exc=type(exc).__name__):
                faults = []

                def boom(text, e=exc):
                    raise e
                ep = types.SimpleNamespace(backend=types.SimpleNamespace(rebuild=boom))
                self.assertTrue(SPROC.wrap_rebuild(ep, faults))
                with self.assertRaises(Exception) as cm:
                    ep.backend.rebuild('x')
                self.assertEqual(type(cm.exception).__name__, type(exc).__name__)
                self.assertEqual(str(cm.exception), SPROC.REBUILD_FAULT_TEXT)
                self.assertIsNone(getattr(cm.exception, 'agent_text', None))
                self.assertEqual(faults, [type(exc).__name__])
        faults = []
        ep = types.SimpleNamespace(backend=types.SimpleNamespace(rebuild=lambda text: {'error': 'line 3', 'x': 1}))
        SPROC.wrap_rebuild(ep, faults)
        self.assertEqual(ep.backend.rebuild('x'), {'error': 'line 3', 'x': 1})   # a document outcome passes unchanged
        self.assertEqual(faults, [])
        self.assertFalse(SPROC.wrap_rebuild(types.SimpleNamespace(backend=object()), []))


class TestRequestsAndClose(T.TmpCase):
    def test_act_model_hands_out_a_copy(self):
        """The final check's NIT 3 (its E7): what the caller does to act_model's turn stays out of the record."""
        t = task('face_delta')
        ep = RE.StepEpisode(T.small_spec(t, self.task_file('small', t)), self.cfg(), T.tok())
        ep.begin()
        try:
            turn = ep.act_model(script_of(t).emit(ep.session), gen_s=0.0)
            before = copy.deepcopy(ep.ep.turns[-1])
            self.assertEqual(turn, before)
            turn['planted'] = 1
            turn['usage'] = 'changed'
            self.assertEqual(ep.ep.turns[-1], before)
        finally:
            ep.finish()

    def test_a_policy_editing_the_request_changes_nothing(self):
        """Review SHOULD 3 (the reviewer's E1): next_request hands out a copy."""
        t = task('face_delta')
        script = script_of(t)

        class Pol:
            def __call__(self, req, ep):
                req['messages'][1]['content'] = 'TAMPERED BY THE POLICY'
                req['messages'].append({'role': 'user', 'content': 'more'})
                return 'done' if script.done() else script.emit(ep.session)

            def after_act(self, ep):
                script.bind(ep.session)
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t)), self.cfg(), Pol(), T.tok())
        self.assertIsNone(r['error'])
        self.assertEqual(r['messages'][1]['content'], t['instruction'])
        self.assertNotIn('TAMPERED', json.dumps(r['messages']) + T.tok().decode(r['record']['ids']))

    def test_an_error_reply_to_close_is_infra(self):
        """Review 4a (the reviewer's E2): Episode.close raised; the close reply's error is not dropped."""
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t, fault={'close_error': True})), self.cfg(),
                           T.ScriptPolicy(script_of(t)), T.tok())
        self.assertTrue(r['error'] and 'reported an error at close (RuntimeError)' in r['error'], r['error'])
        self.assertEqual(r['end_reason'], 'error')

    def test_a_non_zero_exit_after_a_clean_close_is_infra(self):
        """The reviewer's R05."""
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t, fault={'exit_code': 7})), self.cfg(),
                           T.ScriptPolicy(script_of(t)), T.tok())
        self.assertTrue(r['error'] and 'exited with 7' in r['error'], r['error'])

    def test_sigterm_runs_the_finally(self):
        """Review 4b: scene_proc.main installs SIGTERM -> sys.exit(143) before anything else runs."""
        import signal

        class Stop(Exception):
            pass

        def imp():
            raise Stop()
        old_imp, old = SPROC._import_scene, signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        SPROC._import_scene = imp
        try:
            with self.assertRaises(Stop):
                SPROC.main(['--ctl', self.tmp, '--template', 'x'])
            h = signal.getsignal(signal.SIGTERM)
            self.assertTrue(callable(h), h)
            with self.assertRaises(SystemExit) as cm:
                h(signal.SIGTERM, None)
            self.assertEqual(cm.exception.code, 143)
        finally:
            SPROC._import_scene = old_imp
            signal.signal(signal.SIGTERM, old)

    def test_a_setup_that_did_not_commit_refuses_the_episode(self):
        """The reviewer's R09."""
        t = task('face_delta')
        self.assertTrue(t.get('start'))
        spec = T.small_spec(t, self.task_file('small', t, fault={'setup_uncommitted': True}))
        with self.assertRaisesRegex(RuntimeError, 'the setup did not commit'):
            RE.open_session(spec, self.cfg(), RE.ImageStore())
        self.assertEqual(self.leftovers(), [])


class TestWorkerIdentity(StubCase):
    """Review 4c: the worker's (pid, start time) is registered like the process's; a real world without one is
    refused; a worker still there 10 s after its episode closed is reported (never signalled)."""

    def test_the_worker_identity_is_registered(self):
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t)), self.cfg(), T.ScriptPolicy(script_of(t)),
                           T.tok())
        self.assertIsNone(r['error'])
        wid = (r['scene']['worker_pid'], r['scene']['worker_start_time'])
        self.assertNotEqual(wid[0], r['scene']['episode_pid'])
        self.assertIn(wid, RL.SceneLink._seen)
        with self.assertRaisesRegex(RL.LinkError, 'started before'):
            RL.SceneLink._register(wid)
        self.assertFalse(alive(wid[0]) and RL.proc_start_time(wid[0]) == wid[1])

    def test_a_worker_that_outlives_its_episode_is_reported_not_signalled(self):
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t, fault={'worker_outlives': True})), self.cfg(),
                           T.ScriptPolicy(script_of(t)), T.tok())
        wpid, wst = r['scene']['worker_pid'], r['scene']['worker_start_time']
        still = alive(wpid) and RL.proc_start_time(wpid) == wst
        self.assertEqual(r['error'], 'infra: worker outlived its episode')
        self.assertTrue(still, 'the runner must not signal the worker')
        t_end = time.monotonic() + 30                    # it ends by itself (fake_scene_proc.WORKER_OUTLIVE_S)
        while alive(wpid) and RL.proc_start_time(wpid) == wst and time.monotonic() < t_end:
            time.sleep(0.2)

    def test_a_real_world_without_a_worker_identity_is_refused(self):
        self.stub(world='real', worker=False)
        with self.assertRaisesRegex(RE.InfraError, 'reported no scene worker identity'):
            RE.open_session(self.spec(), self.cfg(world='real'), RE.ImageStore())
        self.stub(world='sim2', worker=False)                 # a test world may have none
        sess, _ = RE.open_session(self.spec(), self.cfg(world='sim2'), RE.ImageStore())
        sess.close()
        self.assertIsNone(sess.worker_ident)


class TestUnwired(StubCase):
    """Ruled 16 Nov: in mode 'r3a' an episode process with no privileged measure log wired (P12's priv_source) refuses
    to start, with a fixed message; 'dev' may run unwired. The runner also refuses an r3a process reporting none."""

    def test_main_refuses_r3a_unwired(self):
        import signal
        events = []

        handed, other = [], []

        class Ep:
            def __init__(self, *a, **k):
                events.append('init')
                handed.append(k.get('built'))
                self.backend = types.SimpleNamespace(built={'face'} if other else set(k.get('built') or ()))

            def serve(self, ctl):
                events.append('serve')

            def close(self):
                events.append('close')
        saved = (SPROC._import_scene, SPROC.shape_problems, SPROC.attach, SPROC.backend_shape_problems,
                 SPROC.r3a_setup, signal.getsignal(signal.SIGTERM))
        wired = []

        def attach(ep, EP, B, K, S, kernel_timeout=SPROC.CELL_TIMEOUT_S, priv_source=None, mode='dev', r3a=None):
            # The test sets the mark (attach's own rule is test_rinfo_reports_the_wiring's), so this test holds both
            # before and after p24a_p12_wiring.diff makes main() pass P12's priv_source.
            ep.runner_priv_wired = bool(wired)
        SPROC._import_scene()                   # the real one first: scene_server on sys.path, as main() has it
        SPROC._import_scene = lambda: (types.SimpleNamespace(Episode=Ep),
                                       types.SimpleNamespace(R3A_BUILT=('face', 'eyes', 'skin', 'env')), None,
                                       types.SimpleNamespace(library_view_problem=lambda view: None))   # P24c
        SPROC.shape_problems = lambda EP: []
        SPROC.backend_shape_problems = lambda B: []                      # P24c: no backend in this stand-in
        SPROC.r3a_setup = lambda path, template: (template, None, None)  # P24c: m4_r3a_episode_test's
        SPROC.attach = attach
        try:
            with self.assertRaises(SystemExit) as cm:
                SPROC.main(['--ctl', self.tmp, '--template', 'x'])   # default mode: r3a
            self.assertEqual(cm.exception.code, SPROC.UNWIRED_TEXT)
            self.assertEqual(events, ['init', 'close'])                     # never served
            events.clear()
            self.assertEqual(SPROC.main(['--ctl', self.tmp, '--template', 'x', '--mode', 'dev']), 0)
            self.assertEqual(events, ['init', 'serve', 'close'])
            events.clear()
            wired.append(True)                                              # wired: r3a starts
            self.assertEqual(SPROC.main(['--ctl', self.tmp, '--template', 'x']), 0)
            self.assertEqual(events, ['init', 'serve', 'close'])
            # P24c on P3: r3a hands the Episode backend.R3A_BUILT as it is (dev: None), and a backend that built another
            # set is refused before serving (R3A_SERVED_TEXT), the episode closed
            self.assertEqual(handed, [('face', 'eyes', 'skin', 'env'), None, ('face', 'eyes', 'skin', 'env')])
            events.clear()
            other.append(True)
            with self.assertRaises(SystemExit) as cm:
                SPROC.main(['--ctl', self.tmp, '--template', 'x'])
            self.assertEqual(cm.exception.code, SPROC.R3A_SERVED_TEXT)
            self.assertEqual(events, ['init', 'close'])
            events.clear()
            self.assertEqual(SPROC.main(['--ctl', self.tmp, '--template', 'x', '--mode', 'dev']), 0)   # dev: unchecked
            self.assertEqual(events, ['init', 'serve', 'close'])
        finally:
            (SPROC._import_scene, SPROC.shape_problems, SPROC.attach, SPROC.backend_shape_problems,
             SPROC.r3a_setup) = saved[:5]
            signal.signal(signal.SIGTERM, saved[5])

    def test_an_unwired_r3a_process_refuses_to_start(self):
        t = task('face_delta')
        cfg = self.cfg(mode='r3a', world='real')
        path = self.task_file('small', t)
        spec = T.small_spec(t, path, **self.r3a().spec_kw(template='mh:' + path))
        with self.assertRaisesRegex(RE.InfraError, "mode 'r3a' refuses to start: no privileged measure log is wired"):
            RE.open_session(spec, cfg, RE.ImageStore())
        path = self.task_file('small', t, fault={'priv': []})
        spec = T.small_spec(t, path, **self.r3a().spec_kw(template='mh:' + path))
        with self.assertRaisesRegex(RuntimeError, "world is 'sim2'"):        # wired: it starts (then the world rule)
            RE.open_session(spec, cfg, RE.ImageStore())
        self.assertEqual(self.leftovers(), [])

    def test_rinfo_reports_the_wiring(self):
        t = task('face_delta')
        for fault, want in (({}, False), ({'priv': []}, True)):
            with self.subTest(fault=fault):
                sess, info = RE.open_session(T.small_spec(t, self.task_file('small', t, fault=fault)), self.cfg(),
                                             RE.ImageStore())
                sess.close()
                self.assertIs(info['priv_wired'], want)

    def test_the_runner_refuses_an_r3a_process_reporting_no_wiring(self):
        cfg = self.cfg(mode='r3a', world='real')
        self.stub(world='real', priv_wired=False)
        shot, pin = T.stub_eval_shot(self.out('eval_shot.json'))   # P25: a final plan under a patched pin, so
        #                                                   that the wiring is the only thing this r3a session lacks
        with mock.patch.object(T.PINS, 'EVAL_SHOT_R3A_SHA256', pin):
            with self.assertRaises(RE.InfraError) as cm:
                RE.open_session(self.spec(**self.r3a().spec_kw(start='person')), cfg, RE.ImageStore(),
                                final_plan=RE.FinalPlan((shot, pin)))
        self.assertEqual(str(cm.exception), RE.UNWIRED_RUNNER_TEXT)
        self.stub(world='real', priv_wired=False)                           # 'dev' may run unwired
        sess, _ = RE.open_session(self.spec(), self.cfg(mode='dev', world='real'), RE.ImageStore())
        sess.close()


class TestRealWorldRules(StubCase):
    def ref_png(self, root, size):
        from PIL import Image
        p = os.path.join(root, 'ref_front.png')
        Image.new('RGB', size, (200, 30, 30)).save(p)
        return p

    def test_real_images_are_held_to_their_stated_size(self):
        """The reviewer's R10: strict sizes are wired to the world ('real' only)."""
        for world in ('real', 'sim2'):
            with self.subTest(world=world):
                root = self.stub(world=world)
                ref = {'image_id': 'ref1', 'view': 'front', 'size': [64, 64], 'path': self.ref_png(root, (32, 32))}
                StubLink.INFO['refs'] = [ref]
                spec = self.spec(opening=[{'user': [{'type': 'text', 'text': 'Match the reference.'},
                                                    {'type': 'image', 'ref': 'ref1'}]}])
                if world == 'real':
                    with self.assertRaisesRegex(RE.InfraError, r'decodes to \[32, 32\], not the server'):
                        RE.open_session(spec, self.cfg(world='real'), RE.ImageStore())
                else:
                    sess, _ = RE.open_session(spec, self.cfg(world='sim2'), RE.ImageStore())
                    self.assertFalse(sess.strict_images)
                    sess.close()

    def test_r3a_requires_system_budget_gen_s_and_no_caps(self):
        """Review NIT 9: in mode 'r3a' nothing falls back to a default."""
        cfg = self.cfg(mode='r3a', world='real')
        with self.assertRaisesRegex(ValueError, 'caps overrides are refused'):
            RE.StepEpisode(self.spec(**self.r3a().spec_kw()), cfg, T.tok(), caps={'max_new_tokens': 6})
        self.stub(world='real')                         # a session would open: only the rule refuses it

        def refused(spec, pattern):
            try:
                sess, _ = RE.open_session(spec, cfg, RE.ImageStore())
            except ValueError as e:
                self.assertRegex(str(e), pattern)
                return
            if sess is not None:
                sess.close()
            self.fail(f"mode 'r3a' opened a session without {pattern!r}")
        full, small = self.r3a().spec_kw(), self.r3a().spec_kw(start='person')     # P24c: r3a starts trusted
        refused(self.spec(**dict(full, budget=24, system=None)), 'names its system text')
        refused(self.spec(**dict(full, budget=None)), 'names the budget')
        refused(self.spec(**small), "P25's final plan is required")         # P25 (ruling 6)
        shot, pin = T.stub_eval_shot(self.out('eval_shot.json'))   # P25: a stub eval shot under a patched pin
        plan = RE.FinalPlan((shot, pin))
        ep = RE.StepEpisode(self.spec(**small), cfg, T.tok(), final_plan=plan)
        with mock.patch.object(T.PINS, 'EVAL_SHOT_R3A_SHA256', None):
            with self.assertRaisesRegex(ValueError, 'eval shot is not pinned'):
                ep.begin()
        ep.finish()
        ep = RE.StepEpisode(self.spec(**small), cfg, T.tok(), final_plan=plan)
        with self.assertRaisesRegex(ValueError, 'not the pinned R3a eval shot'):    # the production pin (P3)
            ep.begin()
        ep.finish()
        p = mock.patch.object(T.PINS, 'EVAL_SHOT_R3A_SHA256', pin)
        p.start()
        self.addCleanup(p.stop)
        ep = RE.StepEpisode(self.spec(**small), cfg, T.tok(), final_plan=plan)
        ep.begin()
        try:
            with self.assertRaisesRegex(ValueError, 'act_model needs gen_s'):
                ep.act_model('I will think first.')
            self.assertEqual(ep.ep.turns, [])
        finally:
            r = ep.finish()
        self.assertIsNone(r['error'])
        self.assertEqual(r['budget'], {'total': 24})
        self.assertIs(r['invalid'], False)
        StubLink.INFO = dict(StubLink.INFO, p25=dict(StubLink.INFO['p25'], pair=False))     # P25: no kept pair
        ep = RE.StepEpisode(self.spec(**small), cfg, T.tok(), final_plan=plan)
        with self.assertRaisesRegex(RE.InfraError, 'keeps no rebuild pair'):
            ep.begin()
        ep.finish()
        self.stub(world='real')                          # a fresh stand-in worker identity (exit 4)
        # P25: a full task whose start face is not taken. The target lookup itself (P26a's TargetTable) is
        # m4_submit_test's; here it returns a fixed bundle.
        bundle = {'library': 'identity_v21', 'face_id': 'p', 'face_state_sha256': 'a' * 64,
                  'state_path': '/nonexistent/p/state.json', 'block': 'B', 'recipe_sha256': 'b' * 64,
                  'person_id': 'p', 'character': []}
        q = mock.patch.object(RE.FinalPlan, 'target_of', lambda self_, refs, meta, root: dict(bundle))
        q.start()
        self.addCleanup(q.stop)
        ep = RE.StepEpisode(self.spec(**full), cfg, T.tok(), final_plan=plan)    # P24c: the pooled-mean start
        with self.assertRaisesRegex(RE.InfraError, 'start face could not be evaluated'):
            ep.begin()
        ep.finish()


class TestBoundaries(T.TmpCase):
    def test_a_reply_of_exactly_max_tokens_is_cut(self):
        """The reviewer's R12: an engine stops AT max_tokens without <|im_end|>."""
        t = task('face_delta')
        ep = RE.StepEpisode(T.small_spec(t, self.task_file('small', t)), self.cfg(), T.tok(), caps={'max_new_tokens': 6})
        ep.begin()
        try:
            mx = ep.next_request()['max_tokens']
            self.assertEqual(mx, 6)
            raw = ' '.join(['a'] * 40)
            ids = T.tok().encode(raw)[0][:mx]
            raw = T.tok().decode(ids)
            self.assertEqual(len(T.tok().encode(raw)[0]), mx)
            turn = ep.act_model(raw, gen_s=0.0)
            self.assertEqual((turn['finish_reason'], turn['n_gen'], turn['ended_eos']), ('length', mx, False))
        finally:
            ep.finish()

    def test_the_prompt_count_includes_image_tokens(self):
        """The reviewer's R17: n_prompt_tokens is the expanded count (images as their tokens)."""
        raw, _ = full_raw(0)
        w = D.dry_world(raw['dry'])
        ep = RE.StepEpisode(TestStepAPI.full_spec(self, raw, w), self.cfg(), T.tok())
        ep.begin()
        try:
            req = ep.next_request()
            self.assertGreater(req['n_images'], 0)
            self.assertEqual(req['n_prompt_tokens'], ep.ep.expanded_len())
            self.assertGreater(req['n_prompt_tokens'], len(ep.ep.ids))
        finally:
            ep.finish()

    def test_coloured_images_stay_coloured(self):
        """The reviewer's R19: RGB and RGBA PNGs through to_jpeg keep their colour."""
        from PIL import Image
        root = self.out('root')
        os.makedirs(root)
        store = RE.ImageStore()
        for mode, col in (('RGB', (210, 20, 30)), ('RGBA', (20, 200, 40, 128))):
            with self.subTest(mode=mode):
                p = os.path.join(root, f'{mode}.png')
                Image.new(mode, (40, 30), col).save(p)
                b, h, im, ext = store.put_file(p, root, [40, 30], True)
                self.assertEqual(h, CE.to_jpeg(Image.open(p), quality=90)[1])
                self.assertEqual(im.mode, 'RGB')
                px = im.getpixel((20, 15))
                for got, want in zip(px, col[:3]):
                    self.assertLess(abs(got - want), 12, (px, col))


class TestValidity(T.TmpCase):
    """Review SHOULD 6: history_mismatch, harness_errors and internal_errors are carried; any non-empty one marks the
    result invalid (the exporter drops on 'invalid'). NIT 7, 8, 10."""

    def test_a_clean_result_is_valid(self):
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t)), self.cfg(), T.ScriptPolicy(script_of(t)),
                           T.tok())
        self.assertEqual(r['validity_faults'], {'history_mismatch': [], 'harness_errors': [], 'internal_errors': []})
        self.assertIs(r['invalid'], False)
        self.assertIsNotNone(r['budget'])
        self.assertEqual(r['scene']['stats']['worker_pid'], r['scene']['worker_pid'])

    def test_an_internal_error_marks_the_result_invalid(self):
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t, fault={'internal_error_at_cell': 1})),
                           self.cfg(), T.ScriptPolicy(script_of(t)), T.tok())
        self.assertIsNone(r['error'])
        self.assertEqual(r['validity_faults']['internal_errors'], ['planted: RuntimeError: an internal error'])
        self.assertIs(r['invalid'], True)

    def test_a_history_mismatch_marks_the_result_invalid(self):
        import copy
        t = copy.deepcopy(task('recovery', 'stale_result'))
        t['history'][-1]['result'] = 'a result the live harness never printed'
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t)), self.cfg(), T.ScriptPolicy(script_of(t)),
                           T.tok())
        self.assertTrue(r['validity_faults']['history_mismatch'])
        self.assertIs(r['invalid'], True)

    def test_pages_must_follow_on(self):
        """NIT 7 (the reviewer's E4): a page sequence that skips one entry and repeats another is infra."""
        class FakeLink:
            def __init__(self, pages):
                self.pages = pages

            def call(self, op, offset=0, **kw):
                return self.pages[offset]
        items = [{'k': i} for i in range(6)]
        bad = {0: {'items': items[0:2], 'total': 6, 'next': 3},
               3: {'items': [items[3], items[3]], 'total': 6, 'next': 4},
               4: {'items': items[4:6], 'total': 6, 'next': None}}
        with self.assertRaisesRegex(RE.InfraError, 'page offset 3 after 2 entries at 0'):
            RE._RemoteServer(FakeLink(bad))._pages('calls', 'items', 'test log', part='accepted')
        short = {0: {'items': items[0:2], 'total': 6, 'next': 2}, 2: {'items': items[2:4], 'total': 6, 'next': None}}
        with self.assertRaisesRegex(RE.InfraError, 'the last page ends at 4, not 6'):
            RE._RemoteServer(FakeLink(short))._pages('calls', 'items', 'test log', part='accepted')
        good = {0: {'items': items[0:2], 'total': 6, 'next': 2}, 2: {'items': items[2:6], 'total': 6, 'next': None}}
        self.assertEqual(RE._RemoteServer(FakeLink(good))._pages('calls', 'items', 'test log')[0], items)

    def test_a_privlog_failure_has_a_fixed_message(self):
        """NIT 8: no remote exception text (it may hold a privileged value) in the error."""
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t, fault={'privlog_error': 'PRIVSECRET 12.5 mm'})),
                           self.cfg(), T.ScriptPolicy(script_of(t)), T.tok())
        self.assertEqual(r['error'], RE.PRIV_FETCH_TEXT)
        self.assertNotIn('PRIVSECRET', json.dumps({k: v for k, v in r.items() if k != 'images'}, default=str))

    def test_template_and_details_are_local_only(self):
        """NIT 10."""
        self.assertEqual(RE.LOCAL_ONLY_KEYS, ('measure_priv_log', 'h3_log', 'scene.template', 'scene.stats.details',
                                              'validity_faults', 'reward_priv'))     # P25: reward_priv


class TestPeerAndGroup(T.TmpCase):
    """The reviewer's R01, R02, R04: the link's peer checks and its group stop, behaviourally."""

    def test_a_grandchild_listener_is_refused(self):
        link = RL.SceneLink([], entry=os.path.join(T.HERE, 'grandchild_entry.py'), base_dir=self.tmp,
                            start_timeout=30, close_timeout=3)
        try:
            with self.assertRaisesRegex(RL.LinkError, 'the control peer is pid'):
                link.start()
        finally:
            try:
                link.close()
            except RL.LinkError:
                pass
        self.assertFalse(link.alive())

    def test_a_peer_with_another_uid_is_refused(self):
        t = task('face_delta')
        link = RL.SceneLink(['--mode', 'dev', '--template', 'sim:' + self.task_file('small', t)], entry=T.FAKE_PROC, base_dir=self.tmp,
                            start_timeout=120, close_timeout=30)
        orig = RL.wire.peer_uid
        RL.wire.peer_uid = lambda s: os.getuid() + 1
        try:
            with self.assertRaisesRegex(RL.LinkError, 'is not ours'):
                link.start()
        finally:
            RL.wire.peer_uid = orig
            try:
                link.close()
            except RL.LinkError:
                pass
        self.assertFalse(link.alive())

    def test_the_whole_group_is_stopped(self):
        """A process left in the episode's group after it exits gets SIGTERM (one exits cleanly on it), then SIGKILL
        (one ignores SIGTERM); both are gone and the leftover is reported."""
        t = task('face_delta')
        f1, f2, marker = self.out('c1.pid'), self.out('c2.pid'), self.out('c2.term')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t, fault={'group_children': [f1, f2, marker]})),
                           self.cfg(), T.ScriptPolicy(script_of(t)), T.tok())
        self.assertTrue(r['error'] and "2 process(es) of the episode's group outlived it (stopped)" in r['error'],
                        r['error'])
        self.assertTrue(r['scene']['stopped_by_force'])
        pids = []
        for f in (f1, f2):
            with open(f) as fh:
                pids.append(int(fh.read()))
        t_end = time.monotonic() + 5
        while any(alive(p) for p in pids) and time.monotonic() < t_end:
            time.sleep(0.1)
        self.assertEqual([p for p in pids if alive(p)], [])
        self.assertTrue(os.path.exists(marker), 'the group got SIGTERM first')


# ------------------------------------------------------------------------------------------------ P24b follow-ups
class TestRecoveredRetries(T.TmpCase):
    """P24b (P24a final check note; ruled 16 Nov Q5, runner side): render retries followed by a render that returned
    are counted apart and are never infra; a render that fails after its retries stays infra at that turn."""

    def test_a_recovered_retry_is_counted_not_infra(self):
        t = task('face_delta')
        fault = {'render_retry_at_cell': [1, ['gpu_oom', 'gpu_oom'], False]}
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t, fault=fault)), self.cfg(),
                           T.ScriptPolicy(script_of(t)), T.tok())
        self.assertIsNone(r['error'])
        self.assertFalse(r['invalid'])
        self.assertEqual(r['recovered_faults'], {'n': 2, 'kinds': {'gpu_oom': 2}})

    def test_a_render_that_fails_after_its_retries_is_infra(self):
        t = task('face_delta')
        fault = {'render_retry_at_cell': [1, ['gpu_oom', 'gpu_oom', 'gpu_oom'], True]}
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t, fault=fault)), self.cfg(),
                           T.ScriptPolicy(script_of(t)), T.tok())
        self.assertEqual(r['error'], 'infra: the backend recorded 3 infrastructure fault(s) by cell 1 (gpu_oom)')
        self.assertEqual(r['recovered_faults'], {'n': 0, 'kinds': {}})

    def test_no_render_retry_reports_zero(self):
        t = task('face_delta')
        r = RE.run_episode(T.small_spec(t, self.task_file('small', t)), self.cfg(), T.ScriptPolicy(script_of(t)),
                           T.tok())
        self.assertIsNone(r['error'])
        self.assertEqual(r['recovered_faults'], {'n': 0, 'kinds': {}})

    def test_the_retry_rule_in_process(self):
        """render_retry: only an entry the render loop wrote (its details item where='render', same kind and
        attempt) for an attempt below RENDER_RETRIES; anything else stays infra."""
        items = [{'ref': 'd1', 'where': 'render', 'infra': 'gpu_oom', 'attempt': 0},
                 {'ref': 'd2', 'where': 'scene', 'infra': 'env', 'attempt': 0},
                 {'ref': 'd3', 'where': 'render', 'infra': 'gpu_oom', 'attempt': 2}]
        b = types.SimpleNamespace(details=types.SimpleNamespace(items=items))
        ok = {'ref': 'd1', 'kind': 'gpu_oom', 'attempt': 0}
        self.assertTrue(SPROC.render_retry(b, ok, 2))
        for bad in ({'ref': 'd2', 'kind': 'env', 'attempt': 0}, {'ref': 'd3', 'kind': 'gpu_oom', 'attempt': 2},
                    {'ref': 'd1', 'kind': 'other', 'attempt': 0}, {'ref': 'd1', 'kind': 'gpu_oom', 'attempt': 1},
                    {'ref': 'd9', 'kind': 'gpu_oom', 'attempt': 0}, dict(ok, extra=1),
                    {'ref': 'd1', 'kind': 'gpu_oom', 'attempt': True}):
            self.assertFalse(SPROC.render_retry(b, bad, 2), bad)
        self.assertFalse(SPROC.render_retry(b, ok, None))
        self.assertFalse(SPROC.render_retry(types.SimpleNamespace(), ok, 2))

    def test_wrap_render_moves_only_a_returning_calls_entries(self):
        b = types.SimpleNamespace(infra_faults=[{'ref': 'd0', 'kind': 'measure_service', 'attempt': 1}],
                                  details=types.SimpleNamespace(items=[]))
        plan = {'raise': False}

        def render(views, tier):
            ref = f'd{len(b.details.items) + 1}'
            b.details.items.append({'ref': ref, 'where': 'render', 'infra': 'gpu_oom', 'attempt': 0})
            b.infra_faults.append({'ref': ref, 'kind': 'gpu_oom', 'attempt': 0})
            if plan['raise']:
                raise RuntimeError('refused')
            return ['ok']
        b.render = render
        ep = types.SimpleNamespace(backend=b)
        rec = []
        self.assertTrue(SPROC.wrap_render(ep, rec, 2))
        self.assertEqual(b.render(['front'], 'P1'), ['ok'])
        self.assertEqual([e['ref'] for e in rec], ['d1'])
        self.assertEqual([e['ref'] for e in SPROC.infra_faults(ep, rec)], ['d0'])
        plan['raise'] = True
        with self.assertRaises(RuntimeError):
            b.render(['front'], 'P1')
        self.assertEqual([e['ref'] for e in rec], ['d1'])
        self.assertEqual([e['ref'] for e in SPROC.infra_faults(ep, rec)], ['d0', 'd2'])
        self.assertFalse(SPROC.wrap_render(types.SimpleNamespace(backend=None), [], 2))


class TestMeasureService(T.TmpCase):
    """P24b (P24a final check follow-ups): the measure service's identity is registered when first reported, and
    after close the runner waits for it to go (never signals it); wait_gone counts a zombie as gone."""

    def run_it(self, mode):
        t = task('face_delta')
        return RE.run_episode(T.small_spec(t, self.task_file('small', t, fault={'measure_service': mode})),
                              self.cfg(), T.ScriptPolicy(script_of(t)), T.tok())

    def test_a_service_is_registered_and_gone_after_close(self):
        r = self.run_it('normal')
        self.assertIsNone(r['error'])
        self.assertEqual(len(r['scene']['measure_services']), 1)
        (svc,) = r['scene']['measure_services']
        self.assertNotIn(svc[0], (r['scene']['episode_pid'], r['scene']['worker_pid']))
        self.assertIn(tuple(svc), RL.SceneLink._seen)
        with self.assertRaisesRegex(RL.LinkError, 'started before'):
            RL.SceneLink._register(tuple(svc))
        self.assertTrue(RL.proc_gone(tuple(svc)))

    def test_a_service_that_outlives_its_episode_is_reported_not_signalled(self):
        r = self.run_it('outlive')
        self.assertEqual(len(r['scene']['measure_services']), 1)
        (svc,) = r['scene']['measure_services']
        self.assertEqual(r['error'], 'infra: the measure service outlived its episode')
        self.assertTrue(r['invalid'])
        self.assertFalse(RL.proc_gone(tuple(svc)), 'the runner must not signal the service')
        t_end = time.monotonic() + 30                     # it ends by itself (fake_scene_proc.SERVICE_OUTLIVE_S)
        while not RL.proc_gone(tuple(svc)) and time.monotonic() < t_end:
            time.sleep(0.2)

    def test_a_service_named_as_the_worker_is_infra(self):
        r = self.run_it('worker')
        self.assertEqual(r['error'], 'infra: the cell 1 reply names the episode process or its worker as the measure '
                                     'service')

    def test_note_services_rules(self):
        srv = RE._RemoteServer(None)
        srv.own = ((10 ** 7, 5), (10 ** 7 + 1, 6))
        for bad, why in (({}, 'lists no measure services'), ({'measure_services': 'x'}, 'lists no measure services'),
                         ({'measure_services': [[1]]}, 'malformed'), ({'measure_services': [[1, True]]}, 'malformed'),
                         ({'measure_services': [[0, 5]]}, 'malformed'),
                         ({'measure_services': [[10 ** 7, 99]]}, 'names the episode process or its worker')):
            srv.fault = None
            with self.assertRaisesRegex(RE.InfraError, why):
                srv.note_services(bad, 'test')
        srv.fault = None
        ident = [2 ** 23 + 777, int(time.time())]
        srv.note_services({'measure_services': [ident]}, 'test')
        srv.note_services({'measure_services': [ident]}, 'test')         # seen in this session: no second register
        self.assertEqual(srv.services, [tuple(ident)])
        other = RE._RemoteServer(None)
        with self.assertRaisesRegex(RE.InfraError, 'seen before in this runner'):
            other.note_services({'measure_services': [ident]}, 'test')

    def test_wait_gone_counts_a_zombie_as_gone(self):
        import subprocess
        p = subprocess.Popen([sys.executable, '-I', '-c', 'pass'])
        ident = (p.pid, RL.proc_start_time(p.pid))
        try:
            t_end = time.monotonic() + 10
            while time.monotonic() < t_end:                # exited, not reaped: a zombie with the same start time
                st = RL._stat(p.pid)
                if st and st[0] == 'Z':
                    break
                time.sleep(0.02)
            self.assertEqual(RL._stat(p.pid)[0], 'Z')
            self.assertEqual(RL.proc_start_time(p.pid), ident[1])
            t0 = time.monotonic()
            self.assertTrue(RE.wait_gone(ident, 5.0))
            self.assertLess(time.monotonic() - t0, 1.0)
            self.assertTrue(RL.proc_gone(ident))
        finally:
            p.wait()
        self.assertTrue(RL.proc_gone(ident))
        self.assertTrue(RL.proc_gone((os.getpid(), RL.proc_start_time(os.getpid()) + 1)))   # another start time
        self.assertFalse(RL.proc_gone((os.getpid(), RL.proc_start_time(os.getpid()))))


class TestSigtermWindow(unittest.TestCase):
    """P24b (P24a final check follow-up; fix round S1): a SIGTERM from the Episode's construction until run_built's try
    is held; inside the try the hold ends, the episode is closed and the process exits 143 without serving."""

    def setUp(self):
        import signal
        self.old = signal.getsignal(signal.SIGTERM)
        self.addCleanup(signal.signal, signal.SIGTERM, self.old)
        self.addCleanup(SPROC._TERM.update, defer=False, pending=False)

    def term(self, why):
        """SIGTERM to this process; an exit here (not held) fails by assertion."""
        import signal
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.05)
        except SystemExit:
            self.fail(f'a SIGTERM {why} was not held')

    def test_a_sigterm_during_construction_is_held(self):
        import signal
        SPROC.install_sigterm()
        self.assertIs(signal.getsignal(signal.SIGTERM), SPROC._on_sigterm)
        made = []

        def make():
            self.term('during the construction')
            made.append(1)
            return 'episode'
        ep, pending = SPROC.build_episode(make)
        self.assertEqual((ep, pending, made), ('episode', True, [1]))
        SPROC.install_sigterm()
        with self.assertRaises(SystemExit) as cm:          # no hold: exit 143 at once
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.5)
        self.assertEqual(cm.exception.code, 143)
        SPROC.install_sigterm()
        self.assertEqual(SPROC.build_episode(lambda: 'e'), ('e', False))

    def test_the_hold_lasts_until_run_builts_try(self):
        """The reviewer's window (S1): a SIGTERM after build_episode returned and before run_built's try is held, and
        run_built still closes the episode and exits 143 without serving."""
        SPROC.install_sigterm()
        closed, served = [], []
        ep = types.SimpleNamespace(close=lambda: closed.append(1))
        got, pending = SPROC.build_episode(lambda: ep)
        self.assertIs(got, ep)
        self.assertFalse(pending)
        self.term('between build_episode and run_built')
        with self.assertRaises(SystemExit) as cm:
            SPROC.run_built(got, pending, lambda e: served.append(1))
        self.assertEqual((cm.exception.code, closed, served), (143, [1], []))
        self.assertFalse(SPROC._TERM['defer'])

    def test_inside_run_built_a_sigterm_exits_at_once_and_closes(self):
        import signal
        SPROC.install_sigterm()
        closed, steps = [], []
        ep = types.SimpleNamespace(close=lambda: closed.append(1))
        got, pending = SPROC.build_episode(lambda: ep)

        def serve(e):
            steps.append('served')
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.5)
            steps.append('kept serving')
        with self.assertRaises(SystemExit) as cm:
            SPROC.run_built(got, pending, serve)
        self.assertEqual((cm.exception.code, closed, steps), (143, [1], ['served']))

    def test_a_failed_construction_ends_the_hold(self):
        import signal
        SPROC.install_sigterm()

        def make():
            raise ValueError('no episode')
        with self.assertRaisesRegex(ValueError, 'no episode'):
            SPROC.build_episode(make)
        self.assertFalse(SPROC._TERM['defer'])
        with self.assertRaises(SystemExit) as cm:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.5)
        self.assertEqual(cm.exception.code, 143)

    def test_run_built_closes_and_exits_on_a_held_sigterm(self):
        closed, served = [], []
        ep = types.SimpleNamespace(close=lambda: closed.append(1))
        with self.assertRaises(SystemExit) as cm:
            SPROC.run_built(ep, True, lambda e: served.append(1))
        self.assertEqual((cm.exception.code, closed, served), (143, [1], []))
        self.assertEqual(SPROC.run_built(ep, False, lambda e: served.append(1)), 0)
        self.assertEqual((closed, served), ([1, 1], [1]))
        with self.assertRaises(ValueError):                # a serve that raises still closes
            SPROC.run_built(ep, False, lambda e: (_ for _ in ()).throw(ValueError('x')))
        self.assertEqual(closed, [1, 1, 1])


class TestPeerForm(unittest.TestCase):
    """P22 NIT 5: link.py's peer checks are m0_peer_test's canonical form, one value per assignment."""

    def test_link_peer_checks_are_canonical(self):
        tree = ast.parse(inspect.getsource(RL))
        assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                   and isinstance(n.value.func, ast.Attribute) and n.value.func.attr in ('peer_pid', 'peer_uid')]
        self.assertEqual(sorted(a.value.func.attr for a in assigns), ['peer_pid', 'peer_uid'])
        for a in assigns:
            self.assertEqual(len(a.targets), 1)
            self.assertIsInstance(a.targets[0], ast.Name)


if __name__ == '__main__':
    try:
        unittest.main(verbosity=2)
    finally:
        T.cleanup()
