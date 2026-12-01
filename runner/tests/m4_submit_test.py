"""P25's acceptance tests: the kept rebuild pair, the final step, reward_v2's inputs and the records.

Plain Python on the laptop (no Blender). Pure parts (runner/reward.py, runner/submit.py's checks, the fork's source
against backend.rebuild, the eval shot and target table, records.py's blocks) run in this process; the final step runs
end to end in real episode processes (fake_scene_proc.py's p25 fault: a fake pair on a Sim2 world) through the step API
and the rollout pump. m4_submit_blender_test.py repeats the final step on real workers.

    cd procedural-heads && RUNNER_TEST_TMP=/var/tmp/... CHARGEN_TEST_TMP=<a D: folder> nice -n 19 \
        ~/venvs/chargen-model/bin/python -I -B runner/tests/m4_submit_test.py [-k NAME]

MetaHuman data stays on D: (fix round M1/M2): e's mask file is read from its D: path (the pinned-set tests
skip without it; the other mask tests use synthetic sets), and the pooled-mean recompute writes only under a new
folder in CHARGEN_TEST_TMP, which must lie on D: (it skips without one). RUNNER_TEST_TMP holds no MetaHuman data.

Sheet (the P25 design note and the 16 Nov 22:0x rulings):
  S1 ruling 1: the fork equals backend.rebuild line for line outside its P25 lines; the source pin refuses a change
  S2 ruling 2/3: the eval shot is pinned (None refuses r3a), one front at P1 384x512, reused by S_look
  S3 ruling 5: validity before N1 (an invalid episode is R_FAIL whatever its terms; r2/tests carry the ScoreFn suite)
  S4 ruling 6: every kind gets the rebuild outcome and the final front; reward_v2 on 'full' only
  S5 ruling 8: the target comes from the sha-pinned privileged table, never from spec meta
  S6 no mm value in a record: e_start, e_final, oracle_gain_mm only in the local-only reward_priv
  S7 faults: same False is the model's; a later difference, a missing pair, a render's infra fault, a measure service
     going down are infra; the eval shot, the target and S_look's mode are harness (the run stops)
  S8 determinism: e and S_look are exact functions of their inputs; a golden on this regime only
"""
import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as T  # noqa: E402

import numpy as np  # noqa: E402

RE, D, P, CE = T.RE, T.D, T.P, T.CE
import runner.records as RR  # noqa: E402
import runner.reward as R  # noqa: E402
import runner.submit as SUB  # noqa: E402
import runner.r3a_target_table as TT  # noqa: E402  (P26a part 3)
import runner.r3a_e_mask as EM  # noqa: E402  (review MUST 2)
import rollout_pump as RP  # noqa: E402  (r1_codeact)
from testneeds import file_reason, needs_file  # noqa: E402

OS = R.load_oracle_score()
RW = OS.RW
BACKEND = os.path.join(T.ROOT, 'scene_server', 'backend.py')
EVAL_SHOT_REL = 'design/primitives/serverlib/data/r3a_eval_shot.json'
EVAL_SHOT = os.path.join(T.ROOT, *EVAL_SHOT_REL.split('/'))
needs_eval_shot = needs_file(EVAL_SHOT_REL, 'the evaluation-shot table')     # withheld: its HDRI row names a place
STUB_HDRI = 'p25_test_stub_hdri'                        # ruling 2: a stub id in tests, never a real one
TASK = 'partial_update'                                 # its start calls hold no face.start_from (the r3a guard)
GUARD_TASK = 'face_delta'                               # its start calls do: the guard's 'r3a_op' end to end


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def prim_camera():
    """scene_server/prim/camera.py (P4's camera part: ROWS, DEFAULTS, slots_of), loaded by path (pure; read only)."""
    if 'p25_prim_camera' not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            'p25_prim_camera', os.path.join(T.ROOT, 'scene_server', 'prim', 'camera.py'))
        m = importlib.util.module_from_spec(spec)
        sys.modules['p25_prim_camera'] = m
        spec.loader.exec_module(m)
    return sys.modules['p25_prim_camera']


def eval_camera():
    """Decision 3: the eval shot's explicit fixed front camera, every camera row once with every argument
    at prim/camera.py's DEFAULTS (the template's default front camera, from code)."""
    PC = prim_camera()
    return [{'name': n, 'args': {a: PC.DEFAULTS[a] for a in args}} for n, args in SUB.EVAL_CAMERA_ROWS]


def stub_shot(**over):
    s = {'version': SUB.EVAL_SHOT_VERSION, 'view': 'front', 'tier': 'P1',
         'env_rows': [{'name': 'env.clear_lights', 'args': {}},
                      {'name': 'env.set_hdri', 'args': {'hdri_id': STUB_HDRI, 'rotation_deg': 0.0, 'strength': 1.0}}],
         'camera_rows': eval_camera(), 'shot_record': None, 'pick': {'rule': 'test stub'}}
    s.update(over)
    return s


def fsha(i=0):
    return _sha(f'p25 stub face {i}'.encode())


SALT = 'p25-test-salt'                                  # the fake's fixed reference salt (published_shas)
BLOCK = 'B_test'
CAMERA = [{'name': n, 'args': {}} for n in TT.CAMERA_CALLS]


def rsha(i=0):
    return _sha(f'p25 stub recipe {i}'.encode())


def ref_rows(shas):
    return [{'ref': f'ref{j + 1}', 'shot': f'shot{j + 1}', 'image_sha256': h, 'view': 'front', 'size': [384, 512],
             'tier': 'P1', 'camera': copy.deepcopy(CAMERA)} for j, h in enumerate(shas)]


def table_row(i=0, shas=('f' * 64,), **over):
    """A row of P26a's target table (runner/r3a_target_table.py), in memory: person r3a_test_<i>, its stub state
    file's sha fsha(i), recipe rsha(i), refs with these image sha256s."""
    pid = f'r3a_test_{i}'
    r = {'person_id': pid, 'face': {'library': TT.LIBRARY, 'face_id': pid, 'face_state_sha256': fsha(i)},
         'recipe_sha256': rsha(i), 'state_file': {'path': f'{pid}/state.json', 'sha256': fsha(i)},
         'character': [{'name': 'skin.set_tone', 'args': {'tone': 0.4}}], 'env': [], 'refs': ref_rows(shas),
         'refs_sha256': TT.refs_sha256(list(shas))}
    r.update(over)
    return r


def registry_of(i=0, block_dir='/nonexistent/p25_block'):
    pid = f'r3a_test_{i}'
    return {pid: {'path': os.path.join(block_dir, pid, 'state.json'), 'sha256': fsha(i), 'block': BLOCK,
                  'recipe_sha256': rsha(i)}}


def write_block(root, people, block=BLOCK, top=None):
    """TEST ONLY: a block folder P26a's real TargetTable opens: manifest.json, <pid>/state.json (bytes whose sha256
    is fsha(i)) and target_table.json (canonical JSON). people: [(i, image sha256s)]; top: the table's top-level
    keys overridden. Returns (table path, its sha256)."""
    os.makedirs(root, exist_ok=True)
    mfst, rows = [], []
    for i, shas in people:
        row = table_row(i, tuple(shas))
        d = os.path.join(root, row['person_id'])
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'state.json'), 'wb') as f:
            f.write(f'p25 stub face {i}'.encode())
        mfst.append({'person_id': row['person_id'], 'face_state_sha256': fsha(i), 'recipe_sha256': rsha(i),
                    'dir': row['person_id']})
        rows.append(row)
    mraw = TT.canon({'block': block, 'people': mfst})
    with open(os.path.join(root, 'manifest.json'), 'wb') as f:
        f.write(mraw)
    doc = {'version': TT.VERSION, 'block': block, 'test': TT.TEST, 'licence_tag': 'test-only',
           'draw_manifest_sha256': _sha(mraw), 'adult_table_sha256': 'b' * 64, 'adult_report_sha256': 'c' * 64,
           'code': {'runner/r3a_target.py': 'd' * 64}, 'env_note': 'test stub', 'rows': rows}
    doc.update(top or {})
    raw = TT.canon(doc)
    p = os.path.join(root, TT.FILE)
    with open(p, 'wb') as f:
        f.write(raw)
    return p, _sha(raw)


FACE_REF = {'library': 'identity_v21', 'id': 'r3a_pool_mean', 'sha256': _sha(b'p25 stub pooled mean')}


def target_bundle(i=0):
    return SUB.bundle_of(table_row(i), registry_of(i))


def full_meta(i=0):
    return {'face_state_sha256': fsha(i), 'recipe_sha256': rsha(i)}


def task_of(tid):
    return {'task_id': tid, 'target': 'tgt0', 'kind': 'full'}


def private_names(o, depth=0):
    """Every records.PRIVATE_KEYS name used as a key at any depth of o (S1: a pump attempt's score holds none)."""
    if depth > 64:
        return ['(too deep)']
    if isinstance(o, dict):
        return [k for k in o if k in RR.PRIVATE_KEYS] + [x for v in o.values() for x in private_names(v, depth + 1)]
    if isinstance(o, (list, tuple)):
        return [x for v in o for x in private_names(v, depth + 1)]
    return []


def att(tid):
    return {'task': task_of(tid), 'attempt_id': tid + '_a0'}


def target_of(x):
    return (x['task'] if 'task' in x else x)['target']


class P25Case(T.TmpCase):
    def write(self, name, obj):
        p = self.out(name)
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(obj, f)
        with open(p, 'rb') as f:
            return p, _sha(f.read())

    def plan(self, full=False, look_mode=None, shot=None, people=None, family=TASK):
        """A FinalPlan on a stub eval shot; full (or people): with a real P26a target table in a fresh block folder
        whose row 0 has the image sha256s the fake's TASK episodes publish under SALT (probed once: published_shas)."""
        import tempfile
        es = self.write('eval_shot.json', shot or stub_shot())
        tbl = None
        if full or people is not None:
            people = [(0, self.published_shas(family))] if people is None else people
            tbl = write_block(tempfile.mkdtemp(prefix='block_', dir=self.tmp), people)
        return RE.FinalPlan(es, tbl, look_mode=look_mode)

    _SHAS = {}

    def published_shas(self, family=TASK):
        """The image sha256s of the references a fake episode of the family's task publishes under SALT: one probe
        episode, read from its rinfo the way open_session reads it."""
        if family not in self._SHAS:
            t = BY_TASK(family)
            sp = T.small_spec(t, self.task_file('small', t, fault={'p25': {'pair': True, 'salt': SALT}}))
            sess, info = RE.open_session(sp, self.cfg(), RE.ImageStore())
            try:
                self.assertTrue(info['refs'])                 # synthetic references, published
                self._SHAS[family] = RE.published_ref_shas(info['refs'], info['session_root'])
            finally:
                sess.close()
        return list(self._SHAS[family])


# ------------------------------------------------------------------------------------------------ S1: the fork
class TestFork(T.TmpCase):
    def test_the_source_pin_holds_on_this_tree(self):
        self.assertIsNone(SUB.rebuild_source_problem(BACKEND))
        src = SUB.rebuild_source(BACKEND)
        self.assertTrue(src.startswith('    def rebuild(self, text):'))
        self.assertEqual(_sha(src.encode()), SUB.REBUILD_SOURCE_SHA256)

    def test_a_changed_rebuild_is_refused(self):
        with open(BACKEND, encoding='utf-8') as f:
            text = f.read()
        for i, (old, new) in enumerate((('            b.update_face()\n            return {',
                                         '            b.update_face()  # changed\n            return {'),
                                        ("'calls': len(calls)}", "'calls': len(calls), 'x': 1}"))):
            p = self.out(f'backend_{i}.py')
            self.assertEqual(text.count(old), 1, old)
            with open(p, 'w', encoding='utf-8') as f:
                f.write(text.replace(old, new))
            self.assertIn('backend.rebuild changed', SUB.rebuild_source_problem(p))
        p = self.out('no_rebuild.py')
        with open(p, 'w') as f:
            f.write('class BlenderBackend:\n    pass\n')
        self.assertIn('no BlenderBackend.rebuild', SUB.rebuild_source_problem(p))
        self.assertIn('could not be read', SUB.rebuild_source_problem(self.out('missing.py')))

    def test_the_fork_is_the_source_outside_its_p25_lines(self):
        """Ruling 1: fork_rebuild is backend.rebuild's body. Undoing its six P25 lines, dropping its five 'P25 start'
        lines (the start-rows ruling, 17 Nov: the trusted start's rows outside the character namespaces replayed
        before the model's document, decision 4) and the
        renames a function needs (self -> backend, BlenderBackend through B, the module aliases) gives the source
        back line for line."""
        import ast
        import inspect
        import textwrap

        def body(src):
            src = textwrap.dedent(src)
            fn = ast.parse(src).body[0]
            first = fn.body[0]
            start = first.end_lineno if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                else first.lineno - 1
            return [x.strip() for x in src.splitlines()[start:] if x.strip()]
        orig = [x.replace('self.', 'backend.') for x in body(SUB.rebuild_source(BACKEND)) if x != 'import server as S']
        fork = [x for x in body(inspect.getsource(SUB.fork_rebuild)) if x != 'SD, E = B.SD, B.E']
        undone, marked, started = [], 0, 0
        for x in fork:
            x = x.replace('B.BlenderBackend(', 'BlenderBackend(')
            if x.endswith('# P25 start'):
                started += 1
                continue
            if '# P25' in x:
                marked += 1
                code = x[:x.index('# P25')].rstrip()
                if code in ('keep = False', 'keep = True') or code.startswith('return rb, BlenderPair('):
                    continue
                if code.endswith('}, None'):
                    code = code[:-len(', None')]
                code = code.replace(' and not keep:', ':')
                x = code
            if x.startswith("rb = {'program'"):
                x = 'return ' + x[len('rb = '):]
            undone.append(x)
        self.assertEqual((marked, started), (6, 5))
        self.assertEqual(undone, orig)

    def test_keep_rebuild_keeps_the_pair_and_closes_the_old(self):
        h = SUB.Holder()
        closed = []

        class Pair:
            def __init__(self, n):
                self.n = n

            def close(self):
                closed.append(self.n)
        made = iter([({'program': []}, Pair(1)), ({'error': 'x'}, None), ({'program': []}, Pair(2))])
        ep = types.SimpleNamespace(backend=types.SimpleNamespace())
        seen = []

        def make(b, t, B, S, start=None):
            seen.append(start)
            return next(made)
        self.assertTrue(SUB.keep_rebuild(ep, h, None, None, make=make))
        self.assertEqual(ep.backend.rebuild('a'), {'program': []})
        self.assertEqual(h.pair.n, 1)
        self.assertEqual(ep.backend.rebuild('b'), {'error': 'x'})       # an error keeps nothing new
        self.assertEqual(h.pair.n, 1)
        ep.backend.rebuild('c')
        self.assertEqual((h.pair.n, closed, h.n_rebuilds), (2, [1], 2))
        h.close()
        self.assertEqual((h.pair, closed), (None, [1, 2]))
        self.assertEqual(seen, [None, None, None])                      # no trusted start: nothing to replay
        self.assertFalse(SUB.keep_rebuild(types.SimpleNamespace(backend=None), h, None, None))

    def test_keep_rebuild_hands_the_start_on_and_keeps_its_fault(self):
        """The start-rows ruling: every kept rebuild gets the trusted start document; a start it cannot
        replay (StartReplayFault) is kept on the Holder (the 'final' op's harness) and still raised (wrap_rebuild
        records the rebuild fault)."""
        h = SUB.Holder()
        rows = [{'name': 'skin.set_tone', 'args': {'tone': 0.4}}]
        h.set_start(FACE_REF, rows, SUB.start_rows_sha256(rows))
        seen = []

        def make(b, t, B, S, start=None):
            seen.append(start)
            if t == 'bad':
                raise SUB.StartReplayFault('start_row_refused')
            return {'program': []}, None
        ep = types.SimpleNamespace(backend=types.SimpleNamespace())
        SUB.keep_rebuild(ep, h, None, None, make=make)
        ep.backend.rebuild('a')
        self.assertEqual(seen, [{'face': FACE_REF, 'rows': rows, 'rows_sha256': SUB.start_rows_sha256(rows)}])
        self.assertIsNone(h.start_fault)
        with self.assertRaises(SUB.StartReplayFault):
            ep.backend.rebuild('bad')
        self.assertEqual(h.start_fault, 'start_row_refused')

    def test_the_start_face_is_taken_once_and_before_submit(self):
        ev = object()
        face = types.SimpleNamespace(canonical=lambda doc, gen: ('fs', doc), evaluate=lambda fs: ev)
        ep = types.SimpleNamespace(backend=types.SimpleNamespace(face=face, gen={}),
                                   server=types.SimpleNamespace(doc='d'))
        h = SUB.Holder()
        self.assertEqual(h.snapshot_start(ep), {'taken': True, 'why': None})
        self.assertIs(h.start, ev)
        with self.assertRaisesRegex(RuntimeError, 'once'):
            h.snapshot_start(ep)
        h2 = SUB.Holder()
        h2.pair = object()
        with self.assertRaisesRegex(RuntimeError, 'after submit'):
            h2.snapshot_start(ep)

        def boom(fs):
            raise ValueError('x')
        h3 = SUB.Holder()
        ep.backend.face = types.SimpleNamespace(canonical=lambda d, g: 1, evaluate=boom)
        self.assertEqual(h3.snapshot_start(ep), {'taken': False, 'why': 'start_unevaluated:ValueError'})
        h4 = SUB.Holder()
        self.assertEqual(h4.snapshot_start(types.SimpleNamespace(backend=object())),
                         {'taken': False, 'why': 'no_authority'})


class TestForkRuns(unittest.TestCase):
    """fork_rebuild on stand-ins for the backend and the proto server: success keeps the pair's worker open, an
    error return or an exception closes it at once (as backend.rebuild does), and the reply is the source's."""

    def make(self, refuse_at=None, raise_at=None):
        log = []

        class Worker:
            pid = 99

            def __init__(self):
                self.closed = False

            def call(self, op, **kw):
                log.append(('worker', op))

            def close(self):
                self.closed = True
                log.append(('worker', 'close'))

        class Doc:
            def __init__(self):
                self.rows = []

            def program(self, ns):
                return list(self.rows)

        class Server:
            def __init__(self, b, budget, publish, replay):
                assert (budget, publish, replay) == (0, False, True)
                self.doc, self.scene = Doc(), types.SimpleNamespace(key=lambda: 'sk')

            def attach(self, kind):
                return 'tok'

            def begin(self, label, client=None):
                log.append(('begin', label))

            def handle(self, n, kw, client=None):
                if n == raise_at:
                    raise OSError('planted')
                if n == refuse_at:
                    return {'error': 'no'}
                self.doc.rows.append((n, kw))
                return {'ok': 1}

            def end(self, ok):
                log.append(('end', ok))

        class Backend:
            def __init__(self, **kw):
                self.kw = kw

            def bind(self, srv):
                self.srv = srv

            def load_face(self, *a, **k):
                log.append(('load_face', a, k))

            def update_face(self):
                log.append(('update_face',))

            def digests(self):
                return {'face_rest32': 'fk'}
        B = types.SimpleNamespace(SD=types.SimpleNamespace(parse_program=lambda t: [('face.a', {}), ('face.b', {})],
                                                           CHAR_NS=('face', 'skin', 'eyes')),
                                  E=types.SimpleNamespace(GEN_KEY='occ', OCC_CALL='world.set_eye_occlusion'),
                                  BlenderBackend=Backend)
        S = types.SimpleNamespace(Server=Server, Refused=SUB_REFUSED)
        workers = []

        def factory():
            workers.append(Worker())
            return workers[-1]
        live = types.SimpleNamespace(worker=object(), worker_factory=factory, template={'kind': 'topo'},
                                     load_template=lambda w: log.append(('template',)), face='F', built=(),
                                     patterns_dir=None, details=None, skin_root='sk', hdri_manifest='MFST',
                                     gen={'load_face': {'id': 'f', 'library': 'l', 'sha256': 'h'}, 'occ': None})
        return B, S, live, workers, log

    def test_success_keeps_the_worker(self):
        B, S, live, workers, log = self.make()
        rb, pair = SUB.fork_rebuild(live, 'text', B, S)
        self.assertEqual(rb, {'program': [('face.a', {}), ('face.b', {})], 'scene_key': 'sk',
                              'digests': {'face_rest32': 'fk'}, 'calls': 2})
        self.assertIs(pair.worker, workers[0])
        self.assertFalse(workers[0].closed)
        self.assertIs(pair.rb, rb)
        self.assertEqual(pair.b.kw['hdri_manifest'], 'MFST')            # P3: backend.rebuild passes the live manifest
        self.assertIn(('load_face', ('f', 'l'), {'sha256': 'h', 'replay': True}), log)
        pair.close()
        self.assertTrue(workers[0].closed)

    def test_an_error_or_a_raise_closes_the_worker(self):
        B, S, live, workers, log = self.make(refuse_at='face.b')
        rb, pair = SUB.fork_rebuild(live, 'text', B, S)
        self.assertEqual((rb, pair), ({'error': "replay refused call 2 (face.b): no"}, None))
        self.assertTrue(workers[0].closed)
        B, S, live, workers, log = self.make(raise_at='face.a')
        with self.assertRaises(OSError):
            SUB.fork_rebuild(live, 'text', B, S)
        self.assertTrue(workers[0].closed)


class TestStart(P25Case):
    """The start-rows ruling: the trusted start (the start face, then the start rows as one trusted cell) is
    replayed by every kept rebuild before the model's document, and the 'final' op checks it against the runner's
    record (meta.runner.start_face): any mismatch is harness (the run stops)."""
    ROWS = [{'name': 'skin.set_texture', 'args': {'texture': 't1'}}, {'name': 'eyes.set_sclera_brightness',
                                                                         'args': {'brightness': 0.5}},
            {'name': 'env.set_grey_world', 'args': {'level': 0.18}}, {'name': 'camera.set_lens',
                                                                      'args': {'focal_mm': 50.0}}]

    def rec(self, **over):
        r = {'kind': 'pool_mean', 'sha256': FACE_REF['sha256'], 'rows_sha256': SUB.start_rows_sha256(self.ROWS),
             'source': 'test'}
        r.update(over)
        return r

    def test_the_rows_sha256_is_r2g_as_form(self):
        import runner.r3a_target as RT
        for rows in (self.ROWS, [], [{'name': 'camera.frame', 'args': {'x': 'é', 'n': [1, 2.5]}}]):
            self.assertEqual(SUB.start_rows_sha256(rows), RT.setup_sha256(rows))
        with self.assertRaises(ValueError):
            SUB.start_rows_sha256([{'name': 'x', 'args': {'v': float('nan')}}])

    def test_set_start_once_before_submit_and_well_formed(self):
        h = SUB.Holder()
        sha = SUB.start_rows_sha256(self.ROWS)
        for face, rows, rsha, why in ((dict(FACE_REF, sha256='x'), self.ROWS, sha, 'face'),
                                      (FACE_REF, [{'name': 'a'}], sha, 'rows'), (FACE_REF, 'rows', sha, 'rows'),
                                      (FACE_REF, self.ROWS, '0' * 64, 'rows_sha256'),
                                      (FACE_REF, self.ROWS[:1], sha, 'rows_sha256')):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                h.set_start(face, rows, rsha)
        h.set_start(FACE_REF, self.ROWS, sha)
        self.assertEqual(h.start_doc, {'face': FACE_REF, 'rows': self.ROWS, 'rows_sha256': sha})
        with self.assertRaisesRegex(RuntimeError, 'once'):
            h.set_start(FACE_REF, self.ROWS, sha)
        h2 = SUB.Holder()
        h2.n_rebuilds = 1
        with self.assertRaisesRegex(RuntimeError, 'before any submit'):
            h2.set_start(None, [], SUB.start_rows_sha256([]))

    def test_start_check(self):
        sha = SUB.start_rows_sha256(self.ROWS)
        good = types.SimpleNamespace(start_replay={'face_sha256': FACE_REF['sha256'], 'rows_sha256': sha})

        def holder(doc=True, fault=None):
            h = SUB.Holder()
            if doc:
                h.set_start(FACE_REF, self.ROWS, sha)
            h.start_fault = fault
            return h

        def kind(h, pair, rec):
            try:
                SUB.start_check(h, pair, rec)
            except SUB.HarnessFault as e:
                return e.kind
            return None
        self.assertIsNone(kind(holder(), good, self.rec()))
        self.assertIsNone(kind(holder(), None, self.rec()))               # no kept pair (a 'differs' submit)
        self.assertIsNone(kind(holder(doc=False), good, None))            # no trusted start at all (dev)
        self.assertEqual(kind(holder(fault='start_row_refused'), good, self.rec()), 'start_row_refused')
        self.assertEqual(kind(holder(), good, None), 'start_unrecorded')
        self.assertEqual(kind(holder(doc=False), good, self.rec()), 'start_missing')
        self.assertEqual(kind(holder(), good, self.rec(rows_sha256='0' * 64)), 'start_record')
        self.assertEqual(kind(holder(), good, self.rec(sha256='0' * 64)), 'start_record')
        for rp in (None, {'face_sha256': '0' * 64, 'rows_sha256': sha},
                   {'face_sha256': FACE_REF['sha256'], 'rows_sha256': '0' * 64}):
            with self.subTest(replay=rp):
                self.assertEqual(kind(holder(), types.SimpleNamespace(start_replay=rp), self.rec()), 'start_replay')
        h = SUB.Holder()                                                # a template start: no library face
        h.set_start(None, self.ROWS, sha)
        tmpl = types.SimpleNamespace(start_replay={'face_sha256': None, 'rows_sha256': sha})
        self.assertIsNone(kind(h, tmpl, self.rec(sha256=None)))
        self.assertEqual(kind(h, tmpl, self.rec()), 'start_record')
        self.assertEqual(kind(holder(), good, self.rec(sha256=None)), 'start_record')
        self.assertEqual(kind(h, good, self.rec(sha256=None)), 'start_replay')
        self.assertEqual(SUB.start_replayed({'sha256': 'f'}, {'rows': self.ROWS}),
                         {'face_sha256': 'f', 'rows_sha256': sha})
        self.assertIsNone(SUB.start_replayed({'sha256': 'f'}, None))

    def test_the_final_op_checks_the_start_first(self):
        """run_final: the start check comes before every verdict ('differs' included) and is harness."""
        sha = SUB.start_rows_sha256(self.ROWS)
        rf = TestRunFinal(methodName='test_ok_full_order_and_values')
        rf.tmp = self.tmp
        rf.out = self.out
        rf.write = self.write
        for same, replay, want in ((True, {'face_sha256': FACE_REF['sha256'], 'rows_sha256': sha}, ('ok', None)),
                                   (True, {'face_sha256': FACE_REF['sha256'], 'rows_sha256': '0' * 64},
                                    ('harness', 'start_replay')),
                                   (False, None, ('harness', 'start_replay'))):
            with self.subTest(same=same, replay=replay):
                p = _Pair(rf.PROG, rf.DIG, [], rest=np.full((4, 3), 0.2), tmp=self.tmp)
                p.start_replay = replay
                h = SUB.Holder()
                h.set_start(FACE_REF, self.ROWS, sha)                   # by the trusted start op, before submit
                h.pair, h.start, h.start_why, h.n_rebuilds = p, object(), None, 1
                r = SUB.run_final(rf.ep(), h, rf.msg(same=same, start=self.rec()), rf.B,
                                  types.SimpleNamespace(Refused=SUB_REFUSED), R, lambda pid: 7, True)
                self.assertEqual((r['status'], r['fault']), want)
        sha = SUB.start_rows_sha256(self.ROWS)
        for bad in ({'sha256': 'x', 'rows_sha256': sha}, {'sha256': None, 'rows_sha256': None}, 'rec',
                    {'rows_sha256': sha, 'sha256': 'A' * 64}):
            self.assertIn('start', SUB.msg_problems(dict(rf.msg(), start=bad)))
        for ok in (None, self.rec()):
            self.assertNotIn('start', SUB.msg_problems(dict(rf.msg(), start=ok)))

    def test_mode_r3a_refuses_a_start_without_a_face_sha256(self):
        """Decision 6: sha256 None (a start with no library face: the topo template's) is for laptop tests
        only; mode 'r3a' refuses such a start record (a malformed 'final' message: ValueError, the run stops)."""
        rf = TestRunFinal(methodName='test_ok_full_order_and_values')
        rf.tmp, rf.out, rf.write = self.tmp, self.out, self.write
        none = self.rec(sha256=None)
        self.assertNotIn('start', SUB.msg_problems(dict(rf.msg(mode='dev'), start=none)))
        self.assertIn('start', SUB.msg_problems(dict(rf.msg(mode='r3a'), start=none)))
        self.assertNotIn('start', SUB.msg_problems(dict(rf.msg(mode='r3a'), start=self.rec())))
        h = SUB.Holder()
        h.set_start(None, self.ROWS, SUB.start_rows_sha256(self.ROWS))                  # no library face
        with self.assertRaisesRegex(ValueError, 'start'):
            SUB.run_final(rf.ep(), h, rf.msg(mode='r3a', start=none), rf.B,
                          types.SimpleNamespace(Refused=SUB_REFUSED), R, lambda pid: 7, True)

    def test_the_fork_replays_the_start_before_the_document(self):
        """Decision 4: only the start rows the document does not hold (outside SD.CHAR_NS: env, camera) are
        replayed, in order, before the model's document; the character rows come back through the document; the
        pair records the whole start document's rows sha256."""
        f = TestForkRuns(methodName='test_success_keeps_the_worker')
        sha = SUB.start_rows_sha256(self.ROWS)
        B, S, live, workers, log = f.make()
        rb, pair = SUB.fork_rebuild(live, 'text', B, S, start={'face': FACE_REF, 'rows': self.ROWS,
                                                               'rows_sha256': sha})
        self.assertEqual([n for n, _ in pair.server.doc.rows],
                         ['env.set_grey_world', 'camera.set_lens', 'face.a', 'face.b'])
        self.assertEqual(pair.start_replay, {'face_sha256': 'h', 'rows_sha256': sha})   # the replayed load_face's
        self.assertEqual(rb['calls'], 2)                                # the model's document only
        pair.close()
        B, S, live, workers, log = f.make(refuse_at='eyes.set_sclera_brightness')    # a character start row: the
        rb, pair = SUB.fork_rebuild(live, 'text', B, S, start={'face': FACE_REF, 'rows': self.ROWS,    # document's
                                                               'rows_sha256': sha})
        self.assertEqual(pair.start_replay, {'face_sha256': 'h', 'rows_sha256': sha})
        pair.close()
        B, S, live, workers, log = f.make(refuse_at='camera.set_lens')
        with self.assertRaises(SUB.StartReplayFault) as c:
            SUB.fork_rebuild(live, 'text', B, S, start={'face': FACE_REF, 'rows': self.ROWS, 'rows_sha256': sha})
        self.assertEqual(c.exception.kind, 'start_row_refused')
        self.assertTrue(workers[0].closed)
        self.assertIn(('end', False), log)
        B, S, live, workers, log = f.make()
        rb, pair = SUB.fork_rebuild(live, 'text', B, S)
        self.assertIsNone(pair.start_replay)
        pair.close()

    def test_start_replay_rows_are_the_rows_outside_the_document(self):
        """Decision 4: on the real document namespaces (dsl.CHAR_NS through the proto scene_doc), every start row
        is either replayed (env, camera, expr: outside the character file) or held by the document, never both,
        never neither; the order is kept."""
        SD = scene_doc()
        names = sorted(SD.LANG.prims)
        rows = [{'name': n, 'args': {}} for n in names]
        out = SUB.start_replay_rows({'rows': rows}, SD.CHAR_NS)
        self.assertEqual([r['name'] for r in out],
                         [n for n in names if n.split('.', 1)[0] not in SD.CHAR_NS])
        self.assertEqual({r['name'].split('.', 1)[0] for r in out}, {'env', 'camera', 'expr'})
        self.assertTrue(all(r in rows for r in out))
        self.assertEqual(SUB.start_replay_rows(None, SD.CHAR_NS), [])
        self.assertEqual(SUB.start_replay_rows({'rows': self.ROWS}, SD.CHAR_NS), self.ROWS[2:])
        seen = []
        b = types.SimpleNamespace(built={'face', 'skin', 'eyes', 'env'})
        fresh = types.SimpleNamespace(handle=lambda n, kw, client=None: (seen.append(set(b.built)), {'ok': None})[1])
        SUB.replay_start_row(fresh, b, {'name': 'camera.set_white_balance', 'args': {'kelvin': 5200.0}}, 't',
                             SD.CHAR_NS)
        self.assertEqual(seen, [{'env'}])
        self.assertEqual(b.built, {'face', 'skin', 'eyes', 'env'})


class RebuildSim:
    """TEST ONLY: the backend fork_rebuild builds (B.BlenderBackend) and the proto Server's sim in one, with no
    Blender: the proto server (design/primitives/proto/server.py, the real one) keeps the document and the scene;
    digests and the face key are a hash of the character state (the scene key and the character program), so the
    submit's own state checks (recheck: program, scene key, digests, face key) compare the real replayed state."""
    hdri_manifest = None

    def __init__(self, **kw):
        self.kw, self.srv = kw, None

    def fork(self):
        return RebuildSim(**self.kw)

    def rebuild(self, *a, **k):                    # real_backend(sim): the server's real-mode path (face.set_delta)
        raise AssertionError('the property test rebuilds through submit.fork_rebuild')

    @staticmethod
    def refs():
        return []

    @staticmethod
    def on_prim(name, kw, server):
        return None

    @staticmethod
    def face_note(server):
        return None

    @staticmethod
    def default_for(call, sel, server):
        return None

    @staticmethod
    def find(kind, query):
        return [[f'p25_stub_{kind}_{i}', f'synthetic {kind} entry {i}'] for i in range(1, 4)]

    def measure(self, name, kw, server):
        raise AssertionError('no measure in the property test')

    def bind(self, srv):
        self.srv = srv

    def load_face(self, *a, **k):
        return None

    def update_face(self):
        return None

    def digests(self):
        import server as PS
        return {'face_rest32': _sha(repr((self.srv.scene.key(), self.srv.doc.program(PS.SD.CHAR_NS))).encode())}

    @property
    def live(self):
        return types.SimpleNamespace(key=self.digests()['face_rest32'])


class TestStartReplayProperty(P25Case):
    """Decision 4, as a property: the rebuild applies only the start rows the model's document does not
    hold, so a model action never produces an infra void. For every slot-removing or resetting tool of the library
    (the proto document's rules: X.remove, makeup.remove, expr.reset, face.reset_region, face.mix_region at share 0,
    a summed face delta back to 0, a new groom, a new beard style, env.clear_lights, env.remove_light, the other
    world, a camera edit back to the default; camera has no reset), after the model removes or resets a start slot
    the episode rebuilds state-equal (the submit's recheck: program, scene key, digests, face key) and start_check
    passes against the record of the start document (the turn -1 snapshot). On the real backend expr is refused at
    call time (not built), so a start never holds an expr row; the proto document keeps the rule and it is covered
    here too. Real proto Server and scene_doc; RebuildSim stands in for Blender only."""
    START = [{'name': 'face.mix_region', 'args': {'region': 'nose', 'preset': 'p25_stub_preset_1', 'share': 0.4}},
             {'name': 'face.mix_region', 'args': {'region': 'chin', 'preset': 'p25_stub_preset_2', 'share': 0.3}},
             {'name': 'face.adjust_nose_width', 'args': {'delta_mm': 1.0}},
             {'name': 'skin.set_redness', 'args': {'region': 'nose', 'share': 0.2}},
             {'name': 'eyes.set_sclera_brightness', 'args': {'gain': 0.9}},
             {'name': 'hair.grow_style', 'args': {'style': 'p25_stub_hair_style_1'}},
             {'name': 'hair.set_colour', 'args': {'melanin': 0.5, 'redness': 0.2}},
             {'name': 'hair.clump', 'args': {'lock_mm': 8.0, 'strength': 0.4}},
             {'name': 'brows.set_colour', 'args': {'melanin': 0.5, 'redness': 0.2}},
             {'name': 'beard.grow_style', 'args': {'style': 'goatee'}},
             {'name': 'beard.set_colour', 'args': {'melanin': 0.6, 'redness': 0.1}},
             {'name': 'top.set_colour', 'args': {'name': 'p25_stub_top_colour_1'}},
             {'name': 'makeup.set_lips', 'args': {'opacity': 0.5}},
             {'name': 'makeup.set_blush', 'args': {'opacity': 0.2}},
             {'name': 'expr.set_preset', 'args': {'name': 'smile', 'intensity': 0.5}},
             {'name': 'expr.blink', 'args': {'amount': 0.3}},
             {'name': 'env.set_hdri', 'args': {'hdri_id': 'p25_stub_hdri_1'}},
             {'name': 'env.add_light', 'args': {'kind': 'fill', 'power_w': 30.0}},
             {'name': 'env.add_light', 'args': {'kind': 'window', 'power_w': 60.0, 'name': 'key'}},
             {'name': 'camera.set_lens', 'args': {'focal_mm': 50.0}},
             {'name': 'camera.set_view', 'args': {'yaw_deg': 10.0}}]
    # case -> the model's cell (a removing or resetting call first; some then set the part again)
    CASES = {
        'beard.remove': [('beard.remove', {})],
        'brows.remove': [('brows.remove', {})],
        'hair.remove': [('hair.remove', {})],
        'hair.remove then set': [('hair.remove', {}), ('hair.set_colour', {'melanin': 0.7, 'redness': 0.1})],
        'top.remove': [('top.remove', {})],
        'makeup.remove all': [('makeup.remove', {'product': 'all'})],
        'makeup.remove lips': [('makeup.remove', {'product': 'lips'})],
        'expr.reset': [('expr.reset', {})],
        'face.reset_region': [('face.reset_region', {'region': 'nose'})],
        'face.mix_region share 0': [('face.mix_region', {'region': 'chin', 'preset': 'p25_stub_preset_2',
                                                         'share': 0.0})],
        'face delta back to 0': [('face.adjust_nose_width', {'delta_mm': -1.0})],
        'hair.grow_style again': [('hair.grow_style', {'style': 'p25_stub_hair_style_2'})],
        'beard.grow_style again': [('beard.grow_style', {'style': 'full_beard'})],
        'env.clear_lights': [('env.clear_lights', {})],
        'env.remove_light': [('env.remove_light', {'name': 'key'})],
        'env.set_grey_world': [('env.set_grey_world', {'level': 0.3})],
        'camera to default': [('camera.set_view', {'yaw_deg': 0.0}), ('camera.set_lens', {'focal_mm': 85.0})],
        'every removal at once': [('makeup.remove', {'product': 'all'}), ('expr.reset', {}),
                                  ('face.reset_region', {'region': 'nose'}), ('hair.remove', {}),
                                  ('brows.remove', {}), ('beard.remove', {}), ('top.remove', {}),
                                  ('env.clear_lights', {})],
    }

    def episode(self, model):
        """The live proto server: the start as one trusted cell, then the model's cell (each must commit)."""
        import server as PS
        live = PS.Server(RebuildSim(), budget=0, publish=False)
        tok = live.attach('client')
        for label, rows in (('start', [(r['name'], r['args']) for r in self.START]), ('cell', model)):
            live.begin(label, client=tok)
            for n, kw in rows:
                out = live.handle(n, copy.deepcopy(kw), client=tok)
                self.assertNotIn('error', out, (label, n, out))
            self.assertIs(live.end(True).get('ok'), True)
            if label == 'start':
                start_key = live.doc.key()
        self.assertNotEqual(live.doc.key(), start_key, 'the model\'s cell changed nothing')
        return live, start_key

    def rebuild(self, live, start):
        import server as PS
        lb = types.SimpleNamespace(worker=None, worker_factory=None, template=None, face=None, built=(),
                                   patterns_dir=None, details=None, hdri_manifest=None, skin_root=None,
                                   gen={'load_face': FACE_REF})
        B = types.SimpleNamespace(SD=PS.SD, E=types.SimpleNamespace(GEN_KEY='occ', OCC_CALL='world.set_eye_occlusion'),
                                  BlenderBackend=RebuildSim)
        return SUB.fork_rebuild(lb, PS.SD.export_text(live.doc), B, PS, start=start)

    def test_every_removing_or_resetting_tool_is_covered(self):
        import server as PS
        removing = {n for n in PS.LANG.prims if re.match(r'(remove|reset|clear)', n.split('.', 1)[1])}
        self.assertEqual(removing, {'beard.remove', 'brows.remove', 'hair.remove', 'top.remove', 'makeup.remove',
                                    'expr.reset', 'face.reset_region', 'env.clear_lights', 'env.remove_light'})
        covered = {m[0][0] for m in self.CASES.values()}
        self.assertLessEqual(removing, covered)
        self.assertLessEqual(set(PS.SD.GROW[:1]) | set(PS.SD.WORLD[1:]), covered)
        self.assertNotIn('camera.reset', PS.LANG.prims)                  # camera: no reset row exists

    def test_a_removed_or_reset_start_slot_rebuilds_state_equal(self):
        import server as PS
        sha = SUB.start_rows_sha256(self.START)
        rec = {'kind': 'pool_mean', 'sha256': FACE_REF['sha256'], 'rows_sha256': sha, 'source': 'test'}
        for case, model in self.CASES.items():
            with self.subTest(case=case):
                live, _ = self.episode(model)
                h = SUB.Holder()
                h.set_start(FACE_REF, self.START, sha)                  # the trusted start op, before any submit
                rb, pair = self.rebuild(live, h.start_doc)
                self.assertNotIn('error', rb)                           # never an infra void
                ep = types.SimpleNamespace(server=live, backend=live.sim)
                live.sim.bind(live)
                self.assertIsNone(SUB.recheck(pair, ep, types.SimpleNamespace(SD=PS.SD)))       # state-equal
                self.assertEqual(rb['program'], live.doc.program(PS.SD.CHAR_NS))
                h.keep(rb, pair)
                SUB.start_check(h, pair, rec)                           # passes: no HarnessFault
                world = [k for k in pair.server.doc.slots if k[0] in PS.SD.WORLD]
                self.assertEqual(len(world), 1)                         # the rebuild always has the start's world
                pair.close()

    def test_replaying_every_start_row_would_void_the_episode(self):
        """The power of the property: the earlier replay (every start row, then the model's document) rebuilds a
        removed character slot back, so the recheck finds a difference that is not the model's (an infra void)."""
        import server as PS
        sha = SUB.start_rows_sha256(self.START)
        diff = []
        for case in ('makeup.remove all', 'makeup.remove lips', 'face.reset_region', 'face.mix_region share 0'):
            live, _ = self.episode(self.CASES[case])
            with mock.patch.object(SUB, 'start_replay_rows', lambda st, ns: list(st['rows'])):
                rb, pair = self.rebuild(live, {'face': FACE_REF, 'rows': self.START, 'rows_sha256': sha})
            live.sim.bind(live)
            ep = types.SimpleNamespace(server=live, backend=live.sim)
            diff.append(SUB.recheck(pair, ep, types.SimpleNamespace(SD=PS.SD)))
            pair.close()
        self.assertTrue(all(d is not None for d in diff), diff)


class TestServiceAndInstall(P25Case):
    def test_compare_by_service(self):
        """measure.compare_colour(ref, render, region) on a shim server holding only the two fronts: ('ok', de2000),
        ('refused', its text) for the proto Refused, FinalFault for the service going down or a malformed value; an
        exception that is not the proto Refused propagates."""
        faults = []
        tp, cp = os.path.join(self.tmp, 't.png'), os.path.join(self.tmp, 'c.png')
        for p_ in (tp, cp):
            with open(p_, 'wb') as f:
                f.write(SUB.PNG_MAGIC + b'rest')
        imgs = {SUB.LOOK_TARGET_ID: SUB.look_image(tp, [3, 4], {'who': 'target'}),
                SUB.LOOK_CAND_ID: SUB.look_image(cp, [3, 4], {'who': 'cand'})}

        def measure(name, kw, shim):
            self.assertEqual((name, kw), (SUB.LOOK_MEASURE, {'ref': SUB.LOOK_TARGET_ID, 'render': SUB.LOOK_CAND_ID,
                                                             'region': 'jaw'}))
            self.assertEqual(sorted(shim.images), sorted(imgs))
            self.assertIsNone(shim.tx)
            rec = shim.images[SUB.LOOK_CAND_ID]
            self.assertEqual((rec['kind'], rec['tier'], rec['view'], rec['size'], rec['file'], rec['shot']),
                             ('render', 'P1', 'front', [3, 4], cp, {'who': 'cand'}))
            return {'kind': 'colour', 'value': {'de2000': 2.5, 'dL': 1.0, 'da': 0.0, 'db': 0.0}}
        ep = types.SimpleNamespace(backend=types.SimpleNamespace(measure=measure, infra_faults=faults))
        call = lambda: SUB.compare_by_service(ep, imgs, SUB.LOOK_TARGET_ID, SUB.LOOK_CAND_ID, 'jaw',  # noqa: E731
                                              SUB_REFUSED)
        self.assertEqual(call(), ('ok', 2.5))
        for p_, head in ((cp, b'\xff\xd8\xff\xe0JFIF'), (tp, b'\xff\xd8\xff'), (cp, b'')):   # SHOULD 1: PNG only
            with open(p_, 'rb') as f:
                keep = f.read()
            with open(p_, 'wb') as f:
                f.write(head)
            with self.assertRaises(SUB.FinalFault) as c:
                call()
            self.assertEqual(c.exception.kind, 'look_not_png')
            with open(p_, 'wb') as f:
                f.write(keep)
        os.rename(cp, cp + '.gone')
        with self.assertRaises(SUB.FinalFault) as c:
            call()
        self.assertEqual(c.exception.kind, 'look_not_png')
        os.rename(cp + '.gone', cp)

        def refused(name, kw, shim):
            raise SUB_REFUSED('compare_colour: some text')
        ep.backend.measure = refused
        self.assertEqual(call(), ('refused', 'compare_colour: some text'))
        for v in ({'dL': 1.0}, {'de2000': -1.0}, {'de2000': float('nan')}, {'de2000': True}, None):
            ep.backend.measure = lambda name, kw, shim, v=v: {'kind': 'colour', 'value': v}
            with self.assertRaises(SUB.FinalFault) as c:
                call()
            self.assertEqual(c.exception.kind, 'look_malformed')

        def down(name, kw, shim):
            faults.append({'kind': 'measure_service'})
            raise SUB_REFUSED('down')
        ep.backend.measure = down
        with self.assertRaises(SUB.FinalFault) as c:
            call()
        self.assertEqual(c.exception.kind, 'measure_service')

        def bug(name, kw, shim):
            raise KeyError('a bug')
        ep.backend.measure = bug
        with self.assertRaises(KeyError):
            call()

    def sproc(self):
        spec = importlib.util.spec_from_file_location('runner_scene_proc', os.path.join(T.RUNNER, 'scene_proc.py'))
        if 'runner_scene_proc' not in sys.modules:
            m = importlib.util.module_from_spec(spec)
            sys.modules['runner_scene_proc'] = m
            spec.loader.exec_module(m)
        return sys.modules['runner_scene_proc']

    def test_install_checks_the_source_pin_and_closes_the_pair(self):
        sp = self.sproc()
        SUBp, _ = sp.p25_modules()

        class BB:
            pass
        B = types.SimpleNamespace(BlenderBackend=BB)
        closed = []
        ep = types.SimpleNamespace(backend=BB(), close=lambda: closed.append('episode'))
        with mock.patch.object(SUBp, 'REBUILD_SOURCE_SHA256', '0' * 64):
            with self.assertRaisesRegex(RuntimeError, 'backend.rebuild changed'):
                sp.install_p25(ep, B, None)
        h = sp.install_p25(ep, B, None)                    # the pin holds: the fork is installed
        self.assertTrue(h.need_pair)
        self.assertTrue(callable(ep.backend.rebuild))
        h.pair = types.SimpleNamespace(close=lambda: closed.append('pair'))
        ep.close()                                         # 'final' never ran: the pair goes with the episode
        self.assertEqual(closed, ['pair', 'episode'])
        ep2 = types.SimpleNamespace(backend=object(), close=lambda: None)
        self.assertFalse(sp.install_p25(ep2, B, None).need_pair)          # a world without pairs (Sim2)

    def test_the_writer_puts_the_blocks_in_meta_runner(self):
        f = {'version': SUB.VERSION, 'status': 'differs', 'differs_in': 'submit', 'guard': None, 'front_why': 'differs',
             'shot_sha256': None, 'recovered_renders': 0, 'n_rebuilds': 1, 'pair_worker': None}
        blk = dict.fromkeys(R.PUBLIC_KEYS)
        res = {'final': f, 'same': False, 'rebuild_ok': True, 'reward': blk, 'meta': None, 'timing': {}}
        meta = RR.RecordWriter.meta_of(types.SimpleNamespace(mode='dev', cfg=types.SimpleNamespace()), res)
        self.assertEqual(meta['runner']['rebuild'], RR.rebuild_block(res))
        self.assertEqual(meta['runner']['rebuild']['differs_in'], 'submit')
        self.assertEqual(meta['runner']['reward'], blk)
        self.assertNotIn('pair_worker', meta['runner']['rebuild'])


class TestBlenderPair(unittest.TestCase):
    """BlenderPair (the real backend's pair) on stand-ins: rows in one transaction, a refused row is harness, a
    render that raised after an infrastructure fault is infra, a target is loaded by library, id and state sha256
    on the pair's worker and closing it closes nothing."""
    MFST = object()                                                  # the live backend's drawable manifest (P3)

    class DevAuth:
        """A stand-in of R3aFaceAuthority for the dev path (target_authority's dev_class)."""
        tag = 'dev_r3a'

        def __init__(self, faces, gates=None, screening=False, **kw):
            if 'bad' in faces:
                raise ValueError('refused')
            self.r3a_faces, self.r3a_gates, self.r3a_screening, self.kw = faces, gates, screening, kw

    def setUp(self):
        p = mock.patch.object(SUB, 'r3a_authority_class', lambda: self.DevAuth)
        p.start()
        self.addCleanup(p.stop)

    def make(self, handle=None, end_ok=True, render=None, load_sha=None):
        log = []

        class Srv:
            def __init__(self, b, budget, publish, replay=False):
                assert (budget, publish) == (0, False)
                self.b, self.replay = b, replay
                log.append(('server', b.kw.get('mode'), replay))

            def attach(self, kind):
                return 'tok'

            def begin(self, label, client=None):
                log.append(('begin', label))

            def handle(self, n, kw, client=None):
                log.append(('row', n))
                return (handle or (lambda n, kw: {'ok': 1}))(n, kw)

            def end(self, ok):
                log.append(('end', ok))
                return {'ok': end_ok} if ok else {'ok': False}

        class BB:
            def __init__(self, **kw):
                self.kw, self.infra_faults, self.live = kw, [], None

            def bind(self, srv):
                pass

            def load_face(self, fid, lib, sha256=None, replay=False):
                log.append(('load_face', fid, lib, sha256, replay, getattr(self.kw['face'], 'tag', None)))
                if fid == 'refused':
                    raise SUB_REFUSED('no')
                return {'face': fid, 'library': lib, 'sha256': load_sha or sha256}

            def update_face(self):
                log.append(('update_face',))

            def replay_shot(self, rec):
                log.append(('replay_shot', rec))

            def render(self, views, tier, server=None):
                log.append(('render', views, tier))
                if render == 'infra':
                    self.infra_faults.append({'kind': 'render'})
                    raise SUB_REFUSED('down')
                if render == 'refused':
                    raise SUB_REFUSED('no')
                return [{'file': 'f.png', 'size': (384, 512), 'shot': {'s': 1}}]
        B = types.SimpleNamespace(BlenderBackend=BB, SD=types.SimpleNamespace(CHAR_NS=('face',)))
        S = types.SimpleNamespace(Server=Srv, Refused=SUB_REFUSED)
        closed = []
        worker = types.SimpleNamespace(pid=4242, close=lambda: closed.append('w'))
        face = types.SimpleNamespace(lib='L', e2out='E')                      # a dev run's FaceAuthority
        live = types.SimpleNamespace(face=face, template={}, built=(), patterns_dir=None, details=None, skin_root='s',
                                     hdri_manifest=self.MFST)
        b = BB(mode='rebuild')
        pair = SUB.BlenderPair(B, S, b, Srv(b, 0, False, True), 'tok', worker, {'program': []})
        return pair, log, closed, types.SimpleNamespace(backend=live)

    def test_rows_and_commit(self):
        pair, log, _, _ = self.make()
        pair.apply_rows([{'name': 'env.set_hdri', 'args': {'hdri_id': 'x'}}], 'eval_shot')
        self.assertEqual(log[1:], [('begin', 'eval_shot'), ('row', 'env.set_hdri'), ('end', True)])
        pair, log, _, _ = self.make(handle=lambda n, kw: {'error': 'no'})
        with self.assertRaises(SUB.HarnessFault) as c:
            pair.apply_rows([{'name': 'env.set_hdri', 'args': {}}], 'eval_shot')
        self.assertEqual((c.exception.kind, log[-1]), ('eval_shot_row_refused', ('end', False)))
        pair, log, _, _ = self.make(end_ok=False)
        with self.assertRaises(SUB.HarnessFault) as c:
            pair.apply_rows([], 'eval_shot')
        self.assertEqual(c.exception.kind, 'eval_shot_uncommitted')

    def test_render_front(self):
        pair, log, _, _ = self.make()
        self.assertEqual(pair.render_front({'r': 1}), ('f.png', [384, 512], {'s': 1}, 0))
        self.assertEqual(log[1:], [('replay_shot', {'r': 1}), ('render', ['front'], 'P1')])
        pair, _, _, _ = self.make(render='infra')
        try:                                                # any other exception is a failed assertion, not an error
            pair.render_front()
            got = None
        except Exception as e:
            got = (type(e).__name__, getattr(e, 'kind', None))
        self.assertEqual(got, ('FinalFault', 'render_infra'))
        pair, _, _, _ = self.make(render='refused')
        with self.assertRaises(SUB_REFUSED):
            pair.render_front()

    def test_the_target_and_close(self):
        """The coordinator's rebuild steps (16 Nov 22:5x): generator mode, an R3aFaceAuthority with that one face
        (dev: ungated, screening), doc.load_face by library, id and state sha (not a replay), the loaded sha checked,
        the character rows; never the row's env rows (17 Nov 00:2x, item 4: the eval shot defines the env)."""
        tb = target_bundle()
        pair, log, closed, ep = self.make()
        t = pair.build_target(tb, ep, False)
        self.assertEqual(log[1:], [('server', 'generator', False),
                                   ('load_face', tb['face_id'], tb['library'], tb['face_state_sha256'], False,
                                    'dev_r3a'),
                                   ('begin', 'target_character'), ('row', 'skin.set_tone'), ('end', True),
                                   ('update_face',)])
        a = t.b.kw['face']
        self.assertEqual((a.r3a_faces, a.r3a_gates, a.r3a_screening, a.kw),
                         ({tb['face_id']: {'path': tb['state_path'], 'sha256': tb['face_state_sha256'],
                                           'block': BLOCK, 'recipe_sha256': tb['recipe_sha256']}}, None, True,
                          {'lib': 'L', 'e2out': 'E'}))
        self.assertFalse(any(e[0] == 'begin' and 'env' in e[1] for e in log))
        self.assertIs(t.worker, pair.worker)
        self.assertEqual(t.b.kw['mode'], 'generator')
        self.assertIs(t.b.kw['hdri_manifest'], self.MFST)                # P3: the live server's drawable manifest
        t.close()
        self.assertEqual(closed, [])                        # shared: the pair's worker stays for the candidate
        pair.close()
        pair.close()
        self.assertEqual(closed, ['w'])
        self.assertEqual(pair.ident(lambda pid: 9), [4242, 9])
        self.assertIsNone(pair.ident(lambda pid: None))

    def test_target_faults(self):
        for kw, tb, r3a, kind in (({'load_sha': 'f' * 64}, target_bundle(), False, 'target_face_sha'),
                                  ({}, dict(target_bundle(), face_id='refused'), False, 'target_face_refused'),
                                  ({}, target_bundle(), True, 'target_authority'),
                                  ({}, dict(target_bundle(), character=[{'name': 'skin.x', 'args': {}}]), False,
                                   'target_character_row_refused')):
            with self.subTest(kind=kind):
                pair, _, _, ep = self.make(handle=lambda n, kw: {'error': 'no'} if n == 'skin.x' else {'ok': 1}, **kw)
                with self.assertRaises(SUB.HarnessFault) as c:
                    pair.build_target(tb, ep, r3a)
                self.assertEqual(c.exception.kind, kind)

    def test_the_r3a_target_authority(self):
        """Always an R3aFaceAuthority with that one face registered: on an R3a live authority its class, gates and
        screening; in mode r3a any other authority is refused; in a dev run the R3a class ungated (screening)."""
        class R3aAuth:
            def __init__(self, faces, gates=None, screening=False, **kw):
                if faces.get('bad'):
                    raise ValueError('refused')
                self.r3a_faces, self.r3a_gates, self.r3a_screening, self.kw = faces, gates, screening, kw
                self.lib, self.e2out = kw.get('lib'), kw.get('e2out')
        live = R3aAuth({'pool_mean': {}}, gates={'person': 'G'}, lib='L', e2out='E')
        tb = target_bundle()
        want = {tb['face_id']: {'path': tb['state_path'], 'sha256': tb['face_state_sha256'], 'block': BLOCK,
                                'recipe_sha256': tb['recipe_sha256']}}
        try:
            a = SUB.target_authority(live, tb, True)
        except SUB.HarnessFault as e:
            self.fail(f'an R3a live authority was refused ({e.kind})')
        self.assertIsNot(a, live)
        self.assertIs(type(a), R3aAuth)
        self.assertEqual((a.r3a_faces, a.r3a_gates, a.r3a_screening, a.kw),
                         (want, {'person': 'G'}, False, {'lib': 'L', 'e2out': 'E'}))
        for lv, t, r3a in ((live, dict(tb, face_id='bad'), True), (types.SimpleNamespace(lib='L', e2out='E'), tb,
                                                                    True)):
            with self.assertRaises(SUB.HarnessFault) as c:
                SUB.target_authority(lv, t, r3a)
            self.assertEqual(c.exception.kind, 'target_authority')
        plain = types.SimpleNamespace(lib='L', e2out='E')                       # dev: the R3a class, ungated
        d = SUB.target_authority(plain, tb, False)
        self.assertIsInstance(d, self.DevAuth)
        self.assertEqual((d.r3a_faces, d.r3a_gates, d.r3a_screening), (want, None, True))
        with self.assertRaises(SUB.HarnessFault):
            SUB.target_authority(plain, dict(tb, face_id='bad'), False)


# ------------------------------------------------------------------------------------------------ checks
class _Stub:
    def __init__(self, prog, key, dig, fk, rb=True):
        self._p, self._k, self._d, self._f = prog, key, dig, fk
        self.rb = {'program': prog, 'digests': dig} if rb else None

    def program(self):
        return self._p

    def scene_key(self):
        return self._k

    def digests(self):
        return self._d

    def face_key(self):
        return self._f


class TestChecks(unittest.TestCase):
    B = types.SimpleNamespace(SD=types.SimpleNamespace(CHAR_NS=('face',)), NOT_FOR_TRAINING_KEY='not_for_training')

    def live(self, prog, key, dig):
        doc = types.SimpleNamespace(program=lambda ns: prog)
        scene = types.SimpleNamespace(key=lambda: key)
        return types.SimpleNamespace(server=types.SimpleNamespace(doc=doc, scene=scene),
                                     backend=types.SimpleNamespace(digests=lambda: dig))

    def test_recheck_is_byte_exact_on_every_test(self):
        prog, dig = [('face.adjust_x', {'delta_mm': 1.0})], {'face_rest32': 'k', 'meshes': 'm'}
        ep = self.live(prog, 'sk', dig)
        self.assertIsNone(SUB.recheck(_Stub(prog, 'sk', dict(dig), 'k'), ep, self.B))
        self.assertEqual(SUB.recheck(_Stub([('face.adjust_x', {'delta_mm': 1.0000001})], 'sk', dig, 'k'), ep, self.B),
                         'program')
        self.assertEqual(SUB.recheck(_Stub(prog, 'sk2', dig, 'k'), ep, self.B), 'scene')
        self.assertEqual(SUB.recheck(_Stub(prog, 'sk', dict(dig, meshes='n'), 'k'), ep, self.B), 'digests')
        self.assertEqual(SUB.recheck(_Stub(prog, 'sk', dig, 'other'), ep, self.B), 'face_key')
        st = _Stub(prog, 'sk', dig, 'k')
        st.rb = {'program': [], 'digests': dig}                  # the rebuild's own reply must agree too
        self.assertEqual(SUB.recheck(st, ep, self.B), 'program')
        st.rb = {'program': prog, 'digests': {}}
        self.assertEqual(SUB.recheck(st, ep, self.B), 'digests')

    def test_the_guard(self):
        for r3a in (True, False):
            self.assertIsNone(SUB.guard_of(_Stub([('face.adjust_x', {})], 'k', {'face_rest32': 'k'}, 'k'), self.B, r3a))
            self.assertEqual(SUB.guard_of(_Stub([], 'k', {'not_for_training': 'x'}, 'k'), self.B, r3a),
                             'not_for_training')
        for n in ('face.fit_measured', 'face.start_from'):
            self.assertEqual(SUB.guard_of(_Stub([(n, {})], 'k', {}, 'k'), self.B, True), 'r3a_op')
            self.assertIsNone(SUB.guard_of(_Stub([(n, {})], 'k', {}, 'k'), self.B, False))   # dev: Sim2 starts

    def test_core_digests_leave_env_and_camera_out(self):
        d = {k: k for k in SUB.CORE_KEYS}
        self.assertEqual(SUB.core_digests(dict(d, env='e', camera='c')), d)

    def test_target_bundle_shape(self):
        """bundle_of(row, TargetTable.registry(row)): the registry entry's path, block and recipe; no env rows."""
        tb = target_bundle()
        self.assertEqual(tb['state_path'], registry_of(0)['r3a_test_0']['path'])
        self.assertEqual((tb['face_state_sha256'], tb['block'], tb['person_id']), (fsha(0), BLOCK, 'r3a_test_0'))
        self.assertEqual(tuple(tb), SUB.TARGET_KEYS)
        self.assertNotIn('env', tb)
        self.assertEqual(SUB.target_problems(tb), [])
        for reg in ({}, registry_of(1), dict(registry_of(0), other={}),
                    {'r3a_test_0': dict(registry_of(0)['r3a_test_0'], sha256='0' * 64)},
                    {'r3a_test_0': dict(registry_of(0)['r3a_test_0'], recipe_sha256='0' * 64)}):
            with self.assertRaises(ValueError):
                SUB.bundle_of(table_row(0), reg)
        for bad in (None, {}, dict(tb, extra=1), dict(tb, face_state_sha256='ab'), dict(tb, library=''),
                    dict(tb, state_path='rel/state.json'), dict(tb, character=[{'name': 'x'}]),
                    dict(tb, character=[{'name': 'env.set_hdri', 'args': {}}]),
                    dict(tb, character=[{'name': 'face.start_from', 'args': {}}]),
                    dict(tb, character=[{'name': 'face.adjust_nose_width', 'args': {}}]),
                    dict(tb, character=[{'name': 'doc.load_face', 'args': {}}]),
                    dict(tb, env=[])):
            self.assertTrue(SUB.target_problems(bad), bad)

    def test_row_shape(self):
        """The coordinator's edits (16 Nov 22:5x): full-episode rows only; the state file is the face's."""
        self.assertEqual(SUB.row_problems(table_row()), [])
        self.assertEqual(SUB.row_problems(table_row(env=[
            {'name': 'env.clear_lights', 'args': {}},
            {'name': 'env.set_hdri', 'args': {'hdri_id': 'x'}},
            {'name': 'camera.set_white_balance', 'args': {'kelvin': 5600}},
        ])), [])
        for over, why in (({'face_edits': []}, 'full-episode targets only'),
                          ({'target_face_sha256': fsha(0)}, 'full-episode targets only'),
                          ({'state_file': {'path': '../x/state.json', 'sha256': fsha(0)}}, 'inside the block'),
                          ({'state_file': {'path': '/abs/state.json', 'sha256': fsha(0)}}, 'inside the block'),
                          ({'state_file': {'path': 'r3a_test_0/state.json', 'sha256': fsha(1)}}, 'face_state_sha256'),
                          ({'face': {'library': 'identity_v21', 'face_id': 'x'}}, 'face is'),
                          ({'refs': [{'image_sha256': 'zz'}]}, 'refs is'), ({'refs_sha256': None}, 'refs_sha256'),
                          ({'env': [{'name': 'camera.set_fov', 'args': {}}]}, 'env.* rows only'),
                          ({'recipe_sha256': ''}, 'recipe_sha256')):
            with self.subTest(over=over):
                self.assertTrue(any(why in p for p in SUB.row_problems(table_row(**over))), SUB.row_problems(
                    table_row(**over)))
        r = table_row()
        del r['refs']
        self.assertEqual(SUB.row_problems(r), ['a target row holds refs'])

    def test_final_message_shape(self):
        good = {'kind': 'full', 'same': True, 'target': target_bundle(), 'eval_shot': {'path': 'p', 'sha256': 'a'},
                'look_mode': 'neutral', 'mode': 'r3a'}
        self.assertEqual(SUB.msg_problems(good), [])
        self.assertEqual(SUB.msg_problems(dict(good, kind='small', target=None)), [])
        for over, why in (({'kind': 'x'}, 'kind'), ({'same': 1}, 'same'), ({'target': None}, 'target'),
                          ({'kind': 'small'}, 'target_for_small'), ({'eval_shot': {'path': 'p'}}, 'eval_shot'),
                          ({'look_mode': 'auto'}, 'look_mode'), ({'mode': 'r2'}, 'mode')):
            self.assertIn(why, SUB.msg_problems(dict(good, **over)))


# ------------------------------------------------------------------------------------------------ e's fixed mask
CK = '/data/chargen_data/agent_tmp/p26a/checkpoint_r3a_dev'       # P26a's checkpoint draw (part 3's smoke; v1)
# since the S2 pin the check's other faces are v2 people (the pinned pool admits r3a_pool_v2 states only):
# P26b's v2 dev draw (read in place, as families_r3a's REAL_DRAW)
CK2 = '/data/chargen_data/agent_tmp/p26b/draw_r3a_dev_v2'
SYN_IDX, SYN_N = [1, 2, 3, 6, 9, 10], 12                            # a synthetic face set on a 12-vertex head


def ck_people(ids, ck=CK):
    """[(person_id, state path, face_state_sha256)] of a draw (P26a's checkpoint draw by default; its manifest's
    people rows; no other manifest field is read out)."""
    with open(os.path.join(ck, 'manifest.json'), 'rb') as f:
        mfst = json.loads(f.read())
    return [(r['person_id'], os.path.join(ck, r['dir'], 'state.json'), r['face_state_sha256'])
            for r in mfst['people'] if r.get('person_id') in ids]


def head_vertex_count():
    """backend.MESH_COUNTS[HEAD_MESH], read from scene_server/backend.py's source with ast (M1, 17 Nov: no copy of
    the number here; the scene server is not imported in this process)."""
    import ast
    with open(BACKEND, encoding='utf-8') as f:
        tree = ast.parse(f.read())
    counts = head = None
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        t = node.targets[0]
        if isinstance(t, ast.Name) and t.id == 'MESH_COUNTS':
            counts = ast.literal_eval(node.value)
        elif isinstance(t, ast.Tuple) and 'HEAD_MESH' in [getattr(e, 'id', None) for e in t.elts]:
            head = ast.literal_eval(node.value)[[e.id for e in t.elts].index('HEAD_MESH')]
    return counts[head]


# The pinned mask file at its path (under the data root, or a box's staged copy): the pinned-set tests skip without it (M1: the
# file is never in the tree).
needs_e_mask = needs_file(R.e_mask_path(), 'the pinned face mask of the metric e (made from MetaHuman geometry)',
                          f'or set ${R.E_MASK_ENV} to a copy; runner/r3a_e_mask.py builds it')


class TestFaceMask(P25Case):
    """Review MUST 2 (ruled 17 Nov 02:2x): e uses ONE fixed face mask, head_regions' face set on the pooled mean,
    pinned by the sha256 of its sorted vertex index list; the METRIC name carries the sha. Fix round M1/M2:
    the file is MetaHuman-derived, so it lives on D: only (never in the tree or in git) and only its sha is pinned
    here; the pinned-set tests skip without D:, every other test uses a synthetic set (face_mask's path= and pinned=),
    and the recompute writes its pooled-mean state on D: only (r3a_e_mask --tmp)."""

    def synthetic(self, idx=None, n=None, name='mask_syn.json'):
        """(path, its index list's sha256) of a synthetic mask file in this test's folder (no MetaHuman data)."""
        idx, n = (SYN_IDX if idx is None else idx), (SYN_N if n is None else n)
        p = self.out(name)
        with open(p, 'wb') as f:
            f.write(EM.doc_bytes(EM.mask_doc(idx, n)))
        return p, EM.index_sha256(idx)

    @needs_e_mask
    def test_the_pinned_set(self):
        idx, n = EM.read()
        self.assertEqual(EM.index_sha256(idx), R.E_MASK_SHA256)
        self.assertEqual(n, head_vertex_count())                         # backend.MESH_COUNTS[HEAD_MESH]
        m = R.face_mask(n)
        self.assertEqual((m.dtype, m.shape, int(m.sum())), (np.dtype(bool), (n,), len(idx)))
        self.assertEqual(np.flatnonzero(m).tolist(), idx)
        self.assertEqual(EM.expand(EM.runs_of(idx)), idx)

    def test_the_file_lives_on_d_only(self):
        """M1: the tree holds no mask file, only the sha; the path is D:'s (or E_MASK_ENV's, read at call time), the
        same in reward and r3a_e_mask; the METRIC name carries the sha."""
        self.assertTrue(R.METRIC.endswith('/face_mask_sha256=' + R.E_MASK_SHA256))
        self.assertEqual(R.METRIC, OS.METRIC)
        self.assertEqual((R.E_MASK_ENV, R.E_MASK_DEFAULT), (EM.MASK_ENV, EM.MASK_DEFAULT))
        self.assertTrue(R.E_MASK_DEFAULT.startswith('/data/chargen_data/'))
        self.assertFalse(hasattr(R, 'E_MASK_FILE') or hasattr(EM, 'MASK_FILE'))
        found = [os.path.join(d, f) for d, _, fs in os.walk(T.RUNNER) for f in fs if 'mask' in f and
                 f.endswith('.json')]
        self.assertEqual(found, [])
        with mock.patch.dict(os.environ, {R.E_MASK_ENV: '/box/w/mh/authority/r3a_e_mask/m.json'}):
            self.assertEqual((R.e_mask_path(), EM.mask_path()), ('/box/w/mh/authority/r3a_e_mask/m.json',) * 2)
        with mock.patch.dict(os.environ, {R.E_MASK_ENV: ''}):
            self.assertEqual((R.e_mask_path(), EM.mask_path()), (R.E_MASK_DEFAULT, EM.MASK_DEFAULT))
        p, pin = self.synthetic()
        with mock.patch.dict(os.environ, {R.E_MASK_ENV: p}):           # face_mask reads the override, at call time
            try:
                got = np.flatnonzero(R.face_mask(SYN_N, pinned=pin)).tolist()
            except (OSError, ValueError) as e:
                got = type(e).__name__
        self.assertEqual(got, SYN_IDX)

    def test_another_mask_is_refused(self):
        """Synthetic sets only (M2): a set one index short, one longer, another head size, another pin, a
        malformed file and a missing file are each refused."""
        p, pin = self.synthetic()
        m = R.face_mask(SYN_N, path=p, pinned=pin)
        self.assertEqual(np.flatnonzero(m).tolist(), SYN_IDX)
        for i, (idx2, n2) in enumerate(((SYN_IDX[1:], SYN_N), (SYN_IDX + [SYN_N - 1], SYN_N),
                                        (SYN_IDX, SYN_N + 1))):
            p2, _ = self.synthetic(idx2, n2, f'mask{i}.json')
            with self.subTest(i=i), self.assertRaises(ValueError):
                R.face_mask(SYN_N, path=p2, pinned=pin)
        with self.assertRaises(ValueError):
            R.face_mask(SYN_N, path=p, pinned='0' * 64)
        with self.assertRaises(ValueError):
            R.face_mask(SYN_N, path=p)                                 # the production pin is not this set's
        with self.assertRaises(ValueError):
            R.face_mask(SYN_N - 1, path=p, pinned=pin)
        for doc in ({'version': EM.VERSION}, {'version': EM.VERSION, 'source': EM.SOURCE, 'n_head': SYN_N,
                                              'ranges': [[5, 3]]}, [1, 2]):
            bad = self.out('bad.json')
            with open(bad, 'w') as f:
                json.dump(doc, f)
            with self.assertRaises(ValueError):
                R.face_mask(SYN_N, path=bad, pinned=pin)
        with self.assertRaises(OSError):
            R.face_mask(SYN_N, path=self.out('absent.json'), pinned=pin)

    def test_the_pair_serves_the_pinned_mask(self):
        """The pair's face_mask is reward.face_mask at the default path; a missing file or one that is not the pin
        is HarnessFault('face_mask') (our input), never another exception."""
        p, pin = self.synthetic()
        rw = types.SimpleNamespace(face_mask=lambda n_head: R.face_mask(n_head, path=p, pinned=pin))
        self.assertEqual(np.flatnonzero(SUB.BlenderPair.face_mask(object(), rw, SYN_N)).tolist(), SYN_IDX)

        def kind(rw_, n_head):
            try:
                SUB.BlenderPair.face_mask(object(), rw_, n_head)
            except SUB.HarnessFault as e:
                return e.kind
            except Exception as e:                      # noqa: BLE001 - any other raise is a failure here
                self.fail(f'the pair raised {type(e).__name__}, not a harness fault')
            return None
        self.assertEqual(kind(rw, 4), 'face_mask')                      # the set is for another head
        with mock.patch.dict(os.environ, {R.E_MASK_ENV: self.out('absent.json')}):
            self.assertEqual(kind(R, SYN_N), 'face_mask')               # missing at the configured path
        with mock.patch.dict(os.environ, {R.E_MASK_ENV: p}):
            self.assertEqual(kind(R, SYN_N), 'face_mask')               # there, but not the pinned set

        def gone(n_head):
            raise FileNotFoundError('x')
        self.assertEqual(kind(types.SimpleNamespace(face_mask=gone), SYN_N), 'face_mask')

    def test_oracle_gains_in_another_mask_are_foreign(self):
        run = {'oracle': OS.VERSION, 'tables_standin': False, 'metric': 'reward_v2_face_p95_vertex_mm'}
        self.assertIn('metric', OS.foreign(run))
        self.assertIsNone(OS.foreign(dict(run, metric=R.METRIC)))

    def stop(self, argv, computed=False, **patches):
        """The SystemExit r3a_e_mask.main(argv) stops with. compute, read and the audit hook are stubs (no real data
        is read, no hook is left in this process); compute must not have run (computed=True: it must have, for the
        written file's re-check, which comes after it). Any other outcome fails by assertion."""
        calls = []
        with mock.patch.object(EM, 'compute', lambda tmp, others=(): calls.append(tmp) or ([1], 2, {})), \
                mock.patch.object(EM, 'read', lambda path=None: ([1], 2)), \
                mock.patch.object(EM.sys, 'addaudithook', lambda hook: None), \
                mock.patch('sys.stdout'), mock.patch('sys.stderr'):
            with contextlib.ExitStack() as st:
                for name, value in patches.items():
                    st.enter_context(mock.patch(name, value))
                try:
                    EM.main(argv)
                except BaseException as e:            # noqa: BLE001 - anything but SystemExit fails just below
                    self.assertIsInstance(e, SystemExit, f'{type(e).__name__}: {e}')
                    self.assertEqual(bool(calls), computed, f'r3a_e_mask.main({argv}): computed {calls}')
                    return e
        self.fail(f'r3a_e_mask.main({argv}) did not stop')

    def test_the_tool_writes_on_d_only(self):
        """M2: r3a_e_mask's --tmp is required and, with --write's path, must be on D: (d_problem: the real path under
        /data/, /data mounted, the nearest existing folder on D:'s device and that not the root file system's); it
        refuses before anything is computed or written, never overwrites, and its pooled-mean state goes into a folder
        made inside --tmp, itself checked on D:, as is the written file."""
        for path in ('/var/tmp/p25_absent_x', '/tmp/p25_x', '/datax/p25_x', os.path.expanduser('~'), '/'):
            self.assertIn('is not under /data/', EM.d_problem(path) or '', path)
        for path in ('', None):
            self.assertEqual(EM.d_problem(path), 'no path')
        link = self.out('to_var_tmp')
        os.symlink('/var/tmp', link)
        self.assertIn('is not under /data/', EM.d_problem(link) or '')        # by its real path
        devs = {}

        def fake_stat(p, *a, **k):
            return types.SimpleNamespace(st_dev=devs.get(p, devs['other']))
        with mock.patch.object(EM.os.path, 'ismount', lambda p: False):
            self.assertIn('D: is not mounted', EM.d_problem('/data/chargen_data/x') or '')
        with mock.patch.object(EM.os.path, 'ismount', lambda p: True), \
                mock.patch.object(EM.os.path, 'exists', lambda p: True), mock.patch.object(EM.os, 'stat', fake_stat):
            devs.update({'/data': 1, '/': 3, 'other': 2})                # a folder of another device under /data
            self.assertIn("is not on D:'s device", EM.d_problem('/data/chargen_data/x') or '')
            devs.update({'/data': 1, '/': 1, 'other': 1})                # /data is a folder of the root disk
            self.assertIn("is not on D:'s device", EM.d_problem('/data/chargen_data/x') or '')
            devs.update({'/data': 1, '/': 3, 'other': 1})
            self.assertIsNone(EM.d_problem('/data/chargen_data/x'))
        self.assertEqual(self.stop(['--check']).code, 2)                    # --tmp is required (argparse's exit)
        off = '/var/tmp/p25_absent_x'
        self.assertFalse(os.path.lexists(off))
        self.assertRegex(str(self.stop(['--tmp', off, '--check'])), r'^r3a_e_mask: --tmp: .*D:')
        self.assertRegex(str(self.stop(['--tmp', off, '--write', off + '/w.json'])), r'^r3a_e_mask: --tmp: .*D:')
        d = T.d_only_dir('p25w-')
        if d is None:
            return                                                       # the D: half needs CHARGEN_TEST_TMP on D:
        self.addCleanup(shutil.rmtree, d, True)
        self.assertIsNone(EM.d_problem(d))
        self.assertIsNone(EM.d_problem(os.path.join(d, 'not_yet', 'x.json')))   # the nearest existing folder
        self.assertRegex(str(self.stop(['--tmp', d, '--write', off + '/w.json'])), r'^r3a_e_mask: --write: .*D:')
        there = os.path.join(d, 'there.json')
        open(there, 'w').close()
        self.assertRegex(str(self.stop(['--tmp', d, '--write', there])), 'never overwrites')
        self.assertEqual(os.path.getsize(there), 0)
        self.assertRegex(str(self.stop(['--tmp', os.path.join(d, 'absent'), '--check'])), 'is an existing folder')

        class OffD:                                                      # a temporary folder that lands off D:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return off

            def __exit__(self, *a):
                return False
        self.assertRegex(str(self.stop(['--tmp', d, '--check'], **{'tempfile.TemporaryDirectory': OffD})),
                         'the temporary folder is not on D:')
        moved = mock.Mock(side_effect=[None, None, None, 'moved'])     # --tmp, --write, the folder; then the file
        self.assertRegex(str(self.stop(['--tmp', d, '--write', os.path.join(d, 'w.json')], computed=True,
                                       **{'runner.r3a_e_mask.d_problem': moved})), 'the written file is not on D:')
        self.assertEqual(moved.call_count, 4)
        seen = []
        with mock.patch.object(EM, 'compute', lambda tmp, others=(): seen.append((tmp, os.path.isdir(tmp))) or
                               ([1], 2, {})), mock.patch.object(EM, 'read', lambda path=None: ([1], 2)), \
                mock.patch.object(EM.sys, 'addaudithook', lambda hook: None), mock.patch('sys.stdout'):
            self.assertEqual(EM.main(['--tmp', d, '--check']), 0)
        self.assertEqual(len(seen), 1)
        self.assertEqual((os.path.dirname(os.path.realpath(seen[0][0])), seen[0][1]), (os.path.realpath(d), True))
        self.assertFalse(os.path.exists(seen[0][0]))                    # inside --tmp, and removed

    @needs_file(os.path.join(CK2, 'manifest.json'), 'the targets of the second development draw (a private data folder)')
    @needs_e_mask
    def test_recomputed_on_the_pooled_mean(self):
        """r3a_e_mask.py --check in a fresh process under the label audit hook: the start slot's set is the pinned
        file; two draw faces give other sets (head_regions reads each face's geometry: not index-based). Its
        pooled-mean state goes to a D: folder only (M2: --tmp under CHARGEN_TEST_TMP on D:; skipped without one)."""
        import shutil
        import subprocess
        d = T.d_only_dir('p25m-')
        if d is None:
            self.skipTest('needs $CHARGEN_TEST_TMP set to a folder on the /data drive (the pooled-mean state it '
                          'writes is MetaHuman-derived and stays on that drive)')
        self.addCleanup(shutil.rmtree, d, True)
        args = []
        for pid, path, sha in ck_people(('dev30625', 'dev30626'), CK2):     # v2 people (the S2 pin)
            args += ['--other', f'{pid}={path}={sha}']
        self.assertEqual(len(args), 4)
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        # the S2 pin: the start slot is start_of START_PERSON (bb90cafa...), which SOURCE names; the pinned
        # file is the set on it (CHARGEN_R3A_E_MASK, or MASK_DEFAULT once installed)
        p = subprocess.run([sys.executable, '-I', '-B', os.path.join(T.ROOT, 'runner', 'r3a_e_mask.py'), '--tmp', d,
                            '--check'] + args, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL,
                           env=env)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        out = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual((out['equal_to_file'], out['sha256']), (True, R.E_MASK_SHA256))
        self.assertEqual(os.listdir(d), [])
        # SIMULATED PRE-PIN start (START_PERSON unset, T-START's v1 mean in the slot), set in the child before
        # r3a_e_mask runs: SOURCE (the pinned start) refuses it, and nothing is written
        pre = ('import sys; sys.path.insert(0, sys.argv[1]); import runner.r3a_faces as F; F.SAMPLER = "r3a_pool_v1"; '
               'F.START_PERSON = None; '
               'F.T_START_POOL_SHA = "68d772d33a701b3cafca0d4b3e3807b3d1ec16a35e282fd091ca0f14e03d16e5"; '
               'import runner.r3a_e_mask as E; sys.argv = sys.argv[1:]; sys.exit(E.main(sys.argv[1:]))')
        q = subprocess.run([sys.executable, '-I', '-B', '-c', pre, T.ROOT, '--tmp', d, '--check'] + args,
                           capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL, env=env)
        self.assertNotEqual(q.returncode, 0, 'the pre-pin start was accepted against the pinned SOURCE')
        self.assertIn("not T-START's and SOURCE's (68d772d33a701b3c, bb90cafac794264d)", q.stderr[-2000:])
        self.assertEqual(os.listdir(d), [])
        self.assertEqual(sorted(out['others']), ['dev30625', 'dev30626'])
        for v in out['others'].values():
            self.assertGreater(v['n_differ'], 0)
        self.assertEqual(os.listdir(d), [])                              # its temporary folder is gone


# ------------------------------------------------------------------------------------------------ run_final, direct
class _Pair:
    """A stub pair for run_final in this process (the fake process has the end-to-end one)."""

    def __init__(self, prog, dig, log, rest=None, target=False, render='ok', size=None, tmp=None):
        self.prog, self.dig, self.log, self._rest = prog, dict(dig), log, rest
        self.rb = {'program': prog, 'digests': dict(dig)}
        self.refused = SUB_REFUSED
        self.worker, self.target, self.render, self.size, self.tmp = object(), target, render, size, tmp
        self.closed = False

    def ident(self, st):
        return [4242, 7]

    def program(self):
        return self.prog

    def scene_key(self):
        return 'sk'

    def digests(self):
        return dict(self.dig)

    def face_key(self):
        return self.dig.get('face_rest32')

    def rest(self):
        return self._rest

    def head_slice(self):
        return 4

    def apply_rows(self, rows, label):
        self.log.append(('rows', label, [r['name'] for r in rows]))

    env = 'eval'
    was_reset = False

    def reset_shot(self):
        self.log.append(('reset', 'target' if self.target else 'cand'))
        self.was_reset = True

    def shot_state(self):                  # NIT 5: a pair whose shot was not reset reads as another state
        return {'env': self.env if self.was_reset else 'not reset'}

    def render_front(self, record=None):
        self.log.append(('render', 'target' if self.target else 'cand', record))
        if self.render == 'refused':
            raise SUB_REFUSED('no')
        p = os.path.join(self.tmp, f'{"t" if self.target else "c"}.png')
        with open(p, 'wb') as f:
            f.write(b'png')
        return p, list(self.size or SUB.FRONT_SIZE), {'rec': 'target' if self.target else 'cand'}, 0

    def face_mask(self, R_, n_head):
        self.log.append(('mask', n_head, R_ is R))
        return np.ones(n_head, bool)

    def build_target(self, target, ep, r3a):
        self.log.append(('target', target['face_id'], r3a))
        t = _Pair(self.prog, self.dig, self.log, rest=self.trest, target=True, tmp=self.tmp, size=self.tsize)
        t.env = self.tenv
        return t

    tenv = 'eval'
    trest = np.zeros((4, 3))
    start_replay = None

    tsize = None
    look_reply = ('ok', 0.0)

    def compare(self, ep, images, ref, render, region):
        self.log.append(('compare', ref, render, region, sorted(images)))
        return self.look_reply

    def close(self):
        self.closed = True
        self.log.append(('close', 'target' if self.target else 'cand'))


class SUB_REFUSED(Exception):
    pass


class TestRunFinal(P25Case):
    B = types.SimpleNamespace(SD=types.SimpleNamespace(CHAR_NS=('face',)), NOT_FOR_TRAINING_KEY='not_for_training')
    PROG = [('face.adjust_x', {'delta_mm': 1.0})]
    DIG = {'face_rest32': 'fk', 'meshes': 'm'}

    def ep(self, prog=None, dig=None, start=True):
        import tempfile
        root = tempfile.mkdtemp(prefix='root', dir=self.tmp)          # one session root per episode
        doc = types.SimpleNamespace(program=lambda ns: prog or self.PROG)
        srv = types.SimpleNamespace(doc=doc, scene=types.SimpleNamespace(key=lambda: 'sk'),
                                    dirs=lambda: {'root': root})
        face = types.SimpleNamespace(rest64=lambda ev: np.full((4, 3), 0.3))
        return types.SimpleNamespace(server=srv, backend=types.SimpleNamespace(digests=lambda: dict(dig or self.DIG),
                                                                               face=face))

    def holder(self, pair):
        h = SUB.Holder()
        h.pair, h.start, h.start_why, h.n_rebuilds = pair, object(), None, 1
        return h

    def msg(self, **over):
        es = self.write('es.json', stub_shot())
        m = {'kind': 'full', 'same': True, 'target': target_bundle(), 'eval_shot': {'path': es[0], 'sha256': es[1]},
             'look_mode': 'neutral', 'mode': 'r3a'}
        m.update(over)
        return m

    def run_(self, pair=None, msg=None, ep=None, need=True, **pk):
        log = []
        if pair is None and pk.get('no_pair') is None:
            pair = _Pair(pk.pop('prog', self.PROG), pk.pop('dig', self.DIG), log, rest=np.full((4, 3), 0.2),
                         tmp=self.tmp, **pk)
        h = self.holder(pair)
        r = SUB.run_final(ep or self.ep(), h, msg or self.msg(), self.B, types.SimpleNamespace(Refused=SUB_REFUSED),
                          R, lambda pid: 7, need)
        return r, h, log

    def test_ok_full_order_and_values(self):
        r, h, log = self.run_()
        self.assertEqual((r['status'], r['shot_sha256'], r['pair_worker']), ('ok', self.msg()['eval_shot']['sha256'],
                                                                             [4242, 7]))
        names = [x[0] for x in log]
        self.assertEqual(names, ['reset', 'rows', 'target', 'reset', 'rows', 'render', 'render', 'mask', 'close',
                                 'close'])
        self.assertEqual((log[0], log[3]), (('reset', 'cand'), ('reset', 'target')))   # item 4: the shot reset first
        self.assertEqual(log[2], ('target', 'r3a_test_0', True))         # mode 'r3a': the R3a target authority
        self.assertEqual(log[7], ('mask', 4, True))                     # MUST 2: the pinned set, made on no rest
        self.assertEqual(log[5][1:], ('target', None))                  # the target first, auto
        self.assertEqual(log[6][1:], ('cand', {'rec': 'target'}))       # the candidate replays the target's record
        cam = [r['name'] for r in eval_camera()]                         # decision 3: the explicit front camera
        self.assertEqual(log[1][2], ['env.clear_lights', 'env.set_hdri'] + cam)
        self.assertEqual(log[4][1:], ('eval_shot_target', ['env.clear_lights', 'env.set_hdri'] + cam))
        self.assertAlmostEqual(r['priv']['e_final'], 2.0 * math.sqrt(3), places=12)   # 0.2 cm on each axis
        self.assertAlmostEqual(r['priv']['e_start'], 3.0 * math.sqrt(3), places=12)
        self.assertEqual(r['priv']['s_look'], 0.0)
        self.assertTrue(os.path.isfile(r['front']['path']))
        self.assertTrue(r['front']['path'].endswith(os.path.join(SUB.FINAL_DIR, SUB.FRONT_NAME)))
        self.assertIsNone(h.pair)
        with self.assertRaisesRegex(RuntimeError, 'once'):
            SUB.run_final(self.ep(), h, self.msg(), self.B, None, R, lambda p: 7, True)

    def test_state_equality_never_image_equality(self):
        """The GPU-render ruling: rebuild equality is state equality. With renders that differ on every call
        (as GPU Cycles renders do between sessions) the final step is 'ok': nothing compares a render's bytes. Each
        side renders once, and the front the runner gets is the candidate's one render, byte for byte."""
        made = []

        class Noisy(_Pair):
            def render_front(self, record=None):
                f, size, shot, n = super().render_front(record)
                raw = SUB.PNG_MAGIC + os.urandom(64)              # a fresh render: other bytes every time
                with open(f, 'wb') as fh:
                    fh.write(raw)
                made.append((self.target, raw))
                return f, size, shot, n

            def build_target(self, target, ep, r3a):
                t = super().build_target(target, ep, r3a)
                t.__class__ = Noisy
                return t
        log = []
        p = Noisy(self.PROG, self.DIG, log, rest=np.full((4, 3), 0.2), tmp=self.tmp)
        r, _, _ = self.run_(pair=p)
        self.assertEqual(r['status'], 'ok')
        self.assertEqual([t for t, _ in made], [True, False])          # one target render, one candidate render
        with open(r['front']['path'], 'rb') as fh:
            self.assertEqual(fh.read(), made[1][1])                     # the final front is that one file

    def test_small_has_no_target_and_no_priv(self):
        r, _, log = self.run_(msg=self.msg(kind='small', target=None))
        self.assertEqual((r['status'], r['priv']), ('ok', None))
        self.assertEqual([x[0] for x in log], ['reset', 'rows', 'render', 'close'])
        self.assertIsNone(log[2][2])                                     # the eval shot's record (None in v1)

    def test_verdicts(self):
        r, _, log = self.run_(msg=self.msg(same=False))
        self.assertEqual((r['status'], r['differs_in'], r['front']), ('differs', 'submit', None))
        self.assertEqual([x[0] for x in log], ['close'])
        r, _, _ = self.run_(prog=[('face.start_from', {})], ep=self.ep(prog=[('face.start_from', {})]))
        self.assertEqual((r['status'], r['guard']), ('guard', 'r3a_op'))
        r, _, _ = self.run_(prog=[('face.start_from', {})], ep=self.ep(prog=[('face.start_from', {})]),
                            msg=self.msg(mode='dev'))
        self.assertEqual(r['status'], 'ok')
        nft = dict(self.DIG, not_for_training='x')
        r, _, _ = self.run_(dig=nft, ep=self.ep(dig=nft))
        self.assertEqual((r['status'], r['guard']), ('guard', 'not_for_training'))

    def test_faults(self):
        r, _, _ = self.run_(no_pair=True)
        self.assertEqual((r['status'], r['fault']), ('infra', 'no_pair'))
        r, _, _ = self.run_(no_pair=True, need=False)
        self.assertEqual(r['status'], 'no_pair')
        r, _, _ = self.run_(ep=self.ep(dig=dict(self.DIG, meshes='other')))
        self.assertEqual((r['status'], r['fault']), ('infra', 'recheck_digests'))
        r, _, _ = self.run_(size=[10, 10])
        self.assertEqual((r['status'], r['fault'], r['front'], r['priv']), ('infra', 'front_size', None, None))
        r, _, _ = self.run_(msg=self.msg(eval_shot={'path': self.out('nope.json'), 'sha256': '0' * 64}))
        self.assertEqual((r['status'], r['fault']), ('harness', 'eval_shot_missing'))
        r, _, _ = self.run_(render='refused', msg=self.msg(kind='small', target=None))
        self.assertEqual((r['status'], r['front_why'], r['front']), ('ok', 'refused', None))
        with self.assertRaisesRegex(ValueError, 'malformed'):
            self.run_(msg=self.msg(kind='x'))

    def test_a_refused_candidate_render_keeps_e_and_drops_look(self):
        r, _, _ = self.run_(render='refused')
        self.assertEqual((r['status'], r['front_why']), ('ok', 'refused'))
        self.assertIsNotNone(r['priv']['e_final'])
        r, _, log = self.run_(render='refused', msg=self.msg(look_mode='measured'))
        self.assertEqual((r['priv']['s_look'], r['priv']['look_cand_refused']), (0.0, list(R.LOOK_REGIONS)))
        self.assertIn('look_no_render', r['priv']['why'])
        self.assertEqual([x[1:4] for x in log if x[0] == 'compare'],             # the target's self-check only
                         [(SUB.LOOK_TARGET_ID, SUB.LOOK_TARGET_ID, g) for g in R.LOOK_REGIONS])

    def test_the_target_size_and_an_existing_front(self):
        log = []
        p = _Pair(self.PROG, self.DIG, log, rest=np.full((4, 3), 0.2), tmp=self.tmp)
        p.tsize = [10, 10]
        r, _, _ = self.run_(pair=p)
        self.assertEqual((r['status'], r['fault']), ('infra', 'target_size'))
        ep = self.ep()
        root = ep.server.dirs()['root']
        os.makedirs(os.path.join(root, SUB.FINAL_DIR))
        with open(os.path.join(root, SUB.FINAL_DIR, SUB.FRONT_NAME), 'wb') as f:
            f.write(b'old')
        r, _, _ = self.run_(ep=ep)
        self.assertEqual((r['status'], r['fault']), ('infra', 'front_exists'))

    def test_target_and_candidate_must_get_the_same_env(self):
        """Item 4 (17 Nov 00:2x) and decision 3: both shot states (env and camera) are compared after the reset and
        the eval shot's rows; a difference is ours (harness), never rendered."""
        log = []
        p = _Pair(self.PROG, self.DIG, log, rest=np.full((4, 3), 0.2), tmp=self.tmp)
        p.tenv = 'other'
        r, _, _ = self.run_(pair=p)
        self.assertEqual((r['status'], r['fault'], r['front'], r['priv']), ('harness', 'shot_state', None, None))
        self.assertNotIn('render', [x[0] for x in log])
        log = []                             # NIT 5: the same env passes only when both shots were reset first
        p = _Pair(self.PROG, self.DIG, log, rest=np.full((4, 3), 0.2), tmp=self.tmp)
        r, _, _ = self.run_(pair=p)
        self.assertEqual(r['status'], 'ok', r)
        resets = [x for x in log if x[0] == 'reset']
        self.assertEqual(resets, [('reset', 'cand'), ('reset', 'target')])
        self.assertLess(log.index(('reset', 'target')), [x[0] for x in log].index('render'))

    def test_measured_look_on_the_stub_pair(self):
        """look_mode 'measured': the target's self-check, then target against candidate, on the two fronts' records;
        a refusal text that is not one of compare_colour's fixed texts is harness ('look_refusal_unknown', decision 2:
        fail closed, never counted)."""
        log = []
        p = _Pair(self.PROG, self.DIG, log, rest=np.full((4, 3), 0.2), tmp=self.tmp)
        r, _, _ = self.run_(pair=p, msg=self.msg(look_mode='measured'))
        self.assertEqual((r['status'], r['priv']['s_look'], r['priv']['look_regions']), ('ok', 1.0,
                                                                                         list(R.LOOK_REGIONS)))
        cmp_ = [x for x in log if x[0] == 'compare']
        self.assertEqual(len(cmp_), 2 * len(R.LOOK_REGIONS))
        self.assertEqual(cmp_[-1], ('compare', SUB.LOOK_TARGET_ID, SUB.LOOK_CAND_ID, R.LOOK_REGIONS[-1],
                                    sorted([SUB.LOOK_TARGET_ID, SUB.LOOK_CAND_ID])))
        log = []
        p = _Pair(self.PROG, self.DIG, log, rest=np.full((4, 3), 0.2), tmp=self.tmp)
        p.look_reply = ('refused', 'compare_colour: something else')
        r, _, _ = self.run_(pair=p, msg=self.msg(look_mode='measured'))
        self.assertEqual((r['status'], r['fault'], r['priv']), ('harness', 'look_refusal_unknown', None))

    def test_a_missing_face_is_never_filled_in(self):
        """NIT 4 (ruled 17 Nov 02:2x): a candidate face that cannot be measured (none, or not finite) is the model's:
        face_fail, which the runner scores R_FAIL; a target face that cannot be is ours (harness); a start face that
        is not finite leaves e_start None (N1)."""
        def go(**kw):
            try:
                return self.run_(**kw)[0]
            except Exception as e:                      # noqa: BLE001 - a raise is a failure here, never a void
                self.fail(f'the final step raised {type(e).__name__} instead of a verdict')
        log = []
        p = _Pair(self.PROG, self.DIG, log, rest=None, tmp=self.tmp)
        r = go(pair=p)
        self.assertEqual((r['status'], r['priv']['e_final'], r['priv']['why'], r['priv']['face_fail']),
                         ('ok', None, ['final_face_none'], 'final_face_none'))
        bad = np.full((4, 3), 0.2)
        bad[2, 1] = float('nan')
        p = _Pair(self.PROG, self.DIG, [], rest=bad, tmp=self.tmp)
        r = go(pair=p)
        self.assertEqual((r['status'], r['priv']['e_final'], r['priv']['face_fail']),
                         ('ok', None, 'final_face_nonfinite'))
        self.assertIsNotNone(r['priv']['e_start'])
        for trest in (None, np.full((4, 3), float('inf')), np.zeros((3, 3))):
            p = _Pair(self.PROG, self.DIG, [], rest=np.full((4, 3), 0.2), tmp=self.tmp)
            p.trest = trest
            r = go(pair=p)
            self.assertEqual((r['status'], r['fault'], r['priv']), ('harness', 'target_face', None))
        ep = self.ep()
        ep.backend.face.rest64 = lambda ev: np.full((4, 3), float('nan'))
        r = go(ep=ep)
        self.assertEqual((r['status'], r['priv']['e_start'], r['priv']['why'], r['priv']['face_fail']),
                         ('ok', None, ['start_face_nonfinite'], None))
        self.assertIsNotNone(r['priv']['e_final'])
        h = SUB.Holder()
        h.pair, h.start, h.start_why = _Pair(self.PROG, self.DIG, [], rest=np.zeros((4, 3)), tmp=self.tmp), None, \
            'no_face'
        r = SUB.run_final(self.ep(), h, self.msg(), self.B, types.SimpleNamespace(Refused=SUB_REFUSED), R,
                          lambda p_: 7, True)
        self.assertEqual((r['priv']['e_start'], r['priv']['why']), (None, ['no_face']))


# ------------------------------------------------------------------------------------------------ the env reset
def scene_doc():
    """design/primitives/proto/scene_doc.py (the proto server's Document), loaded by path (pure: dsl only)."""
    if 'p25_scene_doc' not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            'p25_scene_doc', os.path.join(T.ROOT, 'design', 'primitives', 'proto', 'scene_doc.py'))
        m = importlib.util.module_from_spec(spec)
        sys.modules['p25_scene_doc'] = m
        spec.loader.exec_module(m)
    return sys.modules['p25_scene_doc']


class DocServer:
    """TEST ONLY: the part of the proto Server BlenderPair.apply_rows, reset_shot and shot_state use, on a real
    scene_doc.Document (its env slot rules: env.set_hdri and env.set_grey_world slots, env.add_light's names and
    counter, env.clear_lights)."""

    def __init__(self, SD):
        self.doc, self.vid = SD.Document(), 0

    def begin(self, label, client=None):
        self.before = self.doc

    def handle(self, name, kw, client=None):
        self.vid += 1
        d = self.doc.copy()
        try:
            d.apply(name, dict(kw), self.vid)
        except Exception as e:                   # noqa: BLE001 - the document's refusal, as the server's reply
            return {'error': str(e)}
        self.doc = d
        return {'ok': True}

    def end(self, ok):
        if not ok:
            self.doc = self.before
        return {'ok': bool(ok)}


class TestShotReset(unittest.TestCase):
    """Item 4 (17 Nov 00:2x) and decision 3: the eval shot defines the whole env AND the whole camera. Both
    pairs are reset to the server default (no env or camera slot, the light counter at 0), then get the eval shot's
    rows (its env rows and its explicit fixed front camera); two different pre-shot env and camera states give the
    same shot state for the same face. The camera part of the state is P4's resolved camera (prim/camera.py's
    slots_of on the pair's document), the backend's camera spec in the real pair."""
    EVAL_ENV = [{'name': 'env.clear_lights', 'args': {}},
                {'name': 'env.set_hdri', 'args': {'hdri_id': STUB_HDRI, 'rotation_deg': 0.0, 'strength': 1.0}},
                {'name': 'env.add_light', 'args': {'kind': 'area', 'power_w': 40.0}}]
    MODEL_CAMERA = [{'name': 'camera.set_view', 'args': {'yaw_deg': 30.0, 'pitch_deg': -5.0}},
                    {'name': 'camera.set_lens', 'args': {'focal_mm': 35.0}},
                    {'name': 'camera.set_framing', 'args': {'face_frac': 0.6, 'offset_x': 0.1}},
                    {'name': 'camera.set_white_balance', 'args': {'kelvin': 4200}},
                    {'name': 'camera.set_ev_offset', 'args': {'ev': 1.0}},
                    {'name': 'camera.set_aperture', 'args': {'fstop': 1.8}}]
    START_CAMERA = [{'name': 'camera.set_view', 'args': {'yaw_deg': -12.0}},      # a small task's start rows
                    {'name': 'camera.set_lens', 'args': {'focal_mm': 105.0}}]

    @property
    def EVAL(self):
        return self.EVAL_ENV + eval_camera()

    def pair(self, pre):
        SD, PC = scene_doc(), prim_camera()
        srv = DocServer(SD)
        b = types.SimpleNamespace(specs=lambda: {'env': {'rig': 'studio', 'az_offset_deg': 20.0},
                                                 'camera': {'slots': PC.slots_of(srv.doc.slots)}})
        p = SUB.BlenderPair(types.SimpleNamespace(SD=SD), types.SimpleNamespace(Refused=SUB_REFUSED), b, srv, 'tok',
                            None, None)
        p.apply_rows([{'name': 'skin.set_tone', 'args': {'tone': 0.4}}] + pre, 'pre')      # the same face part
        return p

    def test_two_pre_shot_envs_give_the_same_shot_state(self):
        a = self.pair([{'name': 'env.add_light', 'args': {'kind': 'area', 'power_w': 10.0}},
                       {'name': 'env.add_light', 'args': {'kind': 'area', 'power_w': 20.0, 'name': 'rim'}},
                       {'name': 'env.set_grey_world', 'args': {'level': 0.3}}] + self.MODEL_CAMERA)
        b = self.pair([{'name': 'env.set_hdri', 'args': {'hdri_id': 'x', 'strength': 2.0}}])
        self.assertNotEqual(a.shot_state(), b.shot_state())
        for p in (a, b):
            p.reset_shot()
            self.assertEqual(p.shot_state()['slots'], [])
            self.assertEqual(p.shot_state()['seq'], 0)
            p.apply_rows(self.EVAL, 'eval_shot')
        self.assertEqual(a.shot_state(), b.shot_state())
        self.assertEqual(a.program(), b.program())                       # the character part is untouched
        self.assertEqual([x[0] for x in a.shot_state()['slots']],
                         sorted(['env.add_light', 'env.set_hdri'] + [r['name'] for r in eval_camera()]))

    def test_the_front_camera_is_fixed_whatever_the_model_or_the_start_set(self):
        """Decision 3: the target and the candidate fronts get identical camera state, and neither a model camera
        edit nor a small task's camera start rows changes the front's framing: after the reset and the eval shot,
        P4's resolved camera is prim/camera.py's DEFAULTS (the template's default front camera) on every pair."""
        PC = prim_camera()
        pairs = {'target': self.pair([]), 'model_edit': self.pair(self.MODEL_CAMERA),
                 'start_rows': self.pair(self.START_CAMERA),
                 'both': self.pair(self.START_CAMERA + self.MODEL_CAMERA[2:])}         # start view and lens kept
        before = {k: p.shot_state()['camera'] for k, p in pairs.items()}
        self.assertEqual(len({json.dumps(v, sort_keys=True) for v in before.values()}), 4)   # four framings before
        for p in pairs.values():
            p.reset_shot()
            p.apply_rows(self.EVAL, 'eval_shot')
        states = {k: p.shot_state() for k, p in pairs.items()}
        for k, st in states.items():
            with self.subTest(pair=k):
                self.assertEqual(st, states['target'])
                self.assertEqual(st['camera'], {'slots': PC.DEFAULTS})
        self.assertEqual(states['target']['camera']['slots'], PC.slots_of({}))     # the default front, explicit

    def test_without_the_reset_they_differ(self):
        """The reset is what makes them equal: the grey world stays, the light counter names the light apart."""
        a = self.pair([{'name': 'env.add_light', 'args': {'kind': 'area', 'power_w': 10.0}},
                       {'name': 'env.set_grey_world', 'args': {'level': 0.3}}])
        b = self.pair([])
        for p in (a, b):
            p.apply_rows(self.EVAL, 'eval_shot')
        self.assertNotEqual(a.shot_state(), b.shot_state())

    def test_the_reset_keeps_the_character_and_is_a_no_op_on_a_fresh_doc(self):
        p = self.pair([])
        d0 = p.server.doc
        p.reset_shot()
        self.assertIs(p.server.doc, d0)
        for pre in ([{'name': 'env.set_grey_world', 'args': {'level': 0.3}}], self.START_CAMERA[:1]):
            p = self.pair(pre)
            prog, d0 = p.program(), p.server.doc
            p.reset_shot()
            self.assertIsNot(p.server.doc, d0)                          # a camera slot alone is reset too
            self.assertEqual(p.program(), prog)
            self.assertEqual(p.shot_state()['slots'], [])
        self.assertEqual(SUB.shot_state(p.server, None, None), {'slots': [], 'seq': 0, 'env': None, 'camera': None})
        self.assertNotEqual(SUB.shot_state(p.server, {'rig': 'studio'}, None),
                            SUB.shot_state(p.server, {'rig': 'other'}, None))
        self.assertNotEqual(SUB.shot_state(p.server, None, {'slots': {'yaw_deg': 0.0}}),
                            SUB.shot_state(p.server, None, {'slots': {'yaw_deg': 5.0}}))
        self.assertEqual(SUB.shot_state(p.server, {'rig': 'studio'}, None)['env'], {'rig': 'studio'})

    def test_the_eval_camera_is_prim_cameras_rows_at_their_defaults(self):
        """EVAL_CAMERA_ROWS names every camera row of prim/camera.py once with all its arguments; those rows at
        DEFAULTS (taken from code, never by viewing) set the default camera, and the tests' stub eval shot holds them;
        SHOT_NS is backend.SHOT_PARTS."""
        PC = prim_camera()
        self.assertEqual({n: tuple(a) for n, a in SUB.EVAL_CAMERA_ROWS}, {n: tuple(a) for n, a in PC.ROWS.items()})
        self.assertEqual(len(SUB.EVAL_CAMERA_ROWS), len(PC.ROWS))
        self.assertEqual(sorted(a for _, args in SUB.EVAL_CAMERA_ROWS for a in args), sorted(PC.DEFAULTS))
        slots = {(r['name'], ()): r['args'] for r in eval_camera()}
        self.assertEqual(PC.slots_of(slots), PC.DEFAULTS)
        self.assertEqual(T.eval_camera_rows(), eval_camera())
        with open(T.stub_eval_shot(os.path.join(T.TMP_BASE, 'stub_eval_camera.json'))[0], 'rb') as f:
            self.assertEqual(json.loads(f.read())['camera_rows'], eval_camera())
        with open(BACKEND) as f:
            src = f.read()
        self.assertIn("SHOT_PARTS = ('env', 'camera')", src)
        self.assertEqual(SUB.SHOT_NS, ('env', 'camera'))

    @needs_eval_shot
    def test_the_pinned_eval_cameras_are_prim_cameras_rows_at_their_defaults(self):
        """The pinned file's camera_rows are EVAL_CAMERA_ROWS at prim/camera.py's DEFAULTS."""
        with open(EVAL_SHOT, 'rb') as f:
            shot = json.loads(f.read())
        self.assertEqual(shot['camera_rows'], eval_camera())


# ------------------------------------------------------------------------------------------------ the eval HDRI pick
class TestEvalHdriPick(unittest.TestCase):
    """Ruling 2 as amended (17 Nov 00:2x): the first id in id order among the drawable rows tagged 'studio' whose
    people-detect flag is clean. Ids here are made up; the real-file check names no id."""

    def test_flags_only(self):
        classes = {'a_studio': 'studio', 'b_park': 'park_nature', 'c_studio': 'studio', 'd_studio': 'studio',
                   'e_studio': 'studio'}
        people = {'a_studio': {'people_detected': True}, 'b_park': {'people_detected': False},
                  'c_studio': {'people_detected': None}, 'e_studio': {'people_detected': False}}
        self.assertEqual(SUB.eval_hdri_pick(classes, people), 'e_studio')     # a flagged, c unflagged, d no record
        clean_d = dict(people, d_studio={'people_detected': False})
        self.assertEqual(SUB.eval_hdri_pick(classes, clean_d), 'd_studio')
        self.assertEqual(SUB.eval_hdri_pick(dict(reversed(list(classes.items()))), clean_d), 'd_studio')  # id order
        self.assertIsNone(SUB.eval_hdri_pick({'a_studio': 'studio'}, {'a_studio': {'people_detected': True}}))
        self.assertIsNone(SUB.eval_hdri_pick({}, {}))
        self.assertIsNone(SUB.eval_hdri_pick(None, {}))

    def test_a_flagged_studio_row_is_never_picked_on_the_real_files(self):
        """hdri_rule.drawable_ids() (what P3's manifest is drawn from) already excludes people-flagged rows: no
        drawable studio id has a flagged record, and the pick's record is clean. JSON only; counts only."""
        sys.path.insert(0, os.path.join(T.ROOT, 'design', 'primitives', 'serverlib'))
        try:
            import hdri_rule
        finally:
            sys.path.pop(0)
        classes = hdri_rule.drawable_ids()
        people, why = hdri_rule.people()
        if not classes or people is None:
            gone = (file_reason([hdri_rule.CATALOGUE, hdri_rule.PEOPLE_DETECT],
                                'the HDRI catalogue and its people-detector file (private data)') or
                    file_reason(os.path.relpath(hdri_rule.H3_REGISTRATION, T.ROOT),
                                'the registration of the held-out view band'))
            if gone:
                self.skipTest(gone)
            self.fail(f'the HDRI files are here but cannot be used: {why}')
        studio = [k for k, c in classes.items() if c == 'studio']
        flagged = [k for k in studio if not (isinstance(people.get(k), dict)
                                             and people[k].get('people_detected') is False)]
        self.assertEqual(len(flagged), 0, f'{len(flagged)} drawable studio ids are not clean')
        pick = SUB.eval_hdri_pick(classes, people)
        self.assertIsNotNone(pick, 'no clean drawable studio id')
        self.assertIs(people[pick]['people_detected'], False)
        self.assertTrue(pick == min(studio), 'the pick is not the first studio id')   # no id in any message


# ------------------------------------------------------------------------------------------------ S2: the eval shot
class TestEvalShot(P25Case):
    @needs_eval_shot
    def test_the_production_file_is_pinned(self):
        """Ruling 2: P3's manifest is on main: the HDRI is picked by its flags (never named here), the
        file's pick records the manifest's sha256 and the file is runner/r3a_pins.EVAL_SHOT_R3A_SHA256."""
        self.assertIsNotNone(T.PINS.EVAL_SHOT_R3A_SHA256)
        with open(EVAL_SHOT, 'rb') as f:
            self.assertEqual(json.loads(f.read())['pick']['manifest_sha256'][:8], '63f0221a')
        with open(EVAL_SHOT, 'rb') as f:
            raw = f.read()
        shot = json.loads(raw)
        hd = [r for r in shot['env_rows'] if r['name'] == 'env.set_hdri']
        if T.PINS.EVAL_SHOT_R3A_SHA256 is None:
            self.assertIsNone(hd[0]['args']['hdri_id'])
            self.assertIn('env_rows set the pinned eval HDRI once (env.set_hdri with an hdri_id)',
                          SUB.eval_shot_problems(shot))
            self.assertEqual([p for p in SUB.eval_shot_problems(shot) if 'hdri' not in p], [])
        else:                                              # once pinned: the file is the pin and passes
            self.assertEqual(_sha(raw), T.PINS.EVAL_SHOT_R3A_SHA256)
            self.assertEqual(SUB.eval_shot_problems(shot), [])
        self.assertEqual((shot['view'], shot['tier'], shot['camera_rows']), ('front', 'P1', eval_camera()))

    def test_load_refuses_an_unpinned_or_changed_file(self):
        p, h = self.write('s.json', stub_shot())
        shot, got = SUB.load_eval_shot(p, h)
        self.assertEqual((shot, got), (stub_shot(), h))
        for pin, kind in ((None, 'eval_shot_unpinned'), ('0' * 64, 'eval_shot_sha')):
            with self.assertRaises(SUB.HarnessFault) as c:
                SUB.load_eval_shot(p, pin)
            self.assertEqual(c.exception.kind, kind)
        with self.assertRaises(SUB.HarnessFault) as c:
            SUB.load_eval_shot(self.out('none.json'), h)
        self.assertEqual(c.exception.kind, 'eval_shot_missing')
        for v in (5, 2.5, True, 'rows', {'name': 'env.set_hdri'}):     # NIT 1: a shape problem, never a raise
            try:
                probs = SUB.eval_shot_problems(stub_shot(env_rows=v))
            except Exception as e:                      # noqa: BLE001
                self.fail(f'env_rows {v!r} raised {type(e).__name__}')
            self.assertIn('env_rows is a list of {name, args} env.* rows', probs)
            p3, h3 = self.write('nl.json', stub_shot(env_rows=v))
            with self.assertRaises(SUB.HarnessFault) as c:
                SUB.load_eval_shot(p3, h3)
            self.assertEqual(c.exception.kind, 'eval_shot_shape')
        once = 'env_rows set the pinned eval HDRI once (env.set_hdri with an hdri_id)'
        rows = stub_shot()['env_rows']
        for bad in (rows[:1], rows + rows[1:], rows[:1] + [{'name': 'env.set_hdri', 'args': {'hdri_id': ''}}]):
            self.assertIn(once, SUB.eval_shot_problems(stub_shot(env_rows=bad)), bad)     # none, two, no id
        cam = eval_camera()
        full = 'camera_rows set the whole front camera explicitly (every camera row once, every argument)'
        for bad in ([], cam[:-1], cam + cam[:1], cam[1:] + cam[:1], [dict(cam[0], args={'yaw_deg': 0.0})] + cam[1:],
                    [dict(cam[0], args=dict(cam[0]['args'], zoom=1.0))] + cam[1:], cam[:-1] + [{}]):
            self.assertIn(full, SUB.eval_shot_problems(stub_shot(camera_rows=bad)), bad)   # v1's [] included
        self.assertEqual(SUB.eval_shot_problems(stub_shot()), [])
        for bad in (stub_shot(tier='P0'), stub_shot(view='left'), stub_shot(extra=1), stub_shot(camera_rows=[{}]),
                    stub_shot(env_rows=[]), stub_shot(shot_record=3), stub_shot(pick={}), stub_shot(version='v0')):
            self.assertTrue(SUB.eval_shot_problems(bad), bad)
            p2, h2 = self.write('bad.json', bad)
            with self.assertRaises(SUB.HarnessFault) as c:
                SUB.load_eval_shot(p2, h2)
            self.assertEqual(c.exception.kind, 'eval_shot_shape')

    def test_the_plan_loads_the_eval_shot_when_built(self):
        """Review SHOULD 3: FinalPlan loads the eval shot (submit.load_eval_shot) when it is built, so a missing,
        changed or malformed file refuses the run before any episode (ValueError naming the fault kind)."""
        p, h = self.write('ok.json', stub_shot())
        self.assertEqual(RE.FinalPlan((p, h)).eval_shot, {'path': p, 'sha256': h})
        p2, h2 = self.write('bad.json', stub_shot(env_rows=[]))
        for es, kind in (((self.out('none.json'), h), 'eval_shot_missing'), ((p, '0' * 64), 'eval_shot_sha'),
                         ((p2, h2), 'eval_shot_shape')):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, f'eval shot was refused \\({kind}\\)'):
                RE.FinalPlan(es)

    def test_the_plan_refuses_r3a_until_the_pin(self):
        plan = self.plan()
        self.assertEqual(plan.problems('dev'), [])
        with mock.patch.object(T.PINS, 'EVAL_SHOT_R3A_SHA256', None):
            self.assertTrue(any('not pinned' in p for p in plan.problems('r3a')))
        self.assertTrue(any('not the pinned' in p for p in plan.problems('r3a')))     # a stub is not the pin
        with mock.patch.object(T.PINS, 'EVAL_SHOT_R3A_SHA256', '0' * 64):
            self.assertTrue(any('not the pinned' in p for p in plan.problems('r3a')))
        with mock.patch.object(T.PINS, 'EVAL_SHOT_R3A_SHA256', plan.eval_shot['sha256']):
            self.assertEqual(plan.problems('r3a'), [])
        self.assertEqual(T.PINS.pin_problems(dict(T.STANDIN_PINS, EVAL_SHOT_R3A_SHA256='x')),
                         ['EVAL_SHOT_R3A_SHA256 is None or a sha256 hex string'])
        self.assertNotIn('EVAL_SHOT_R3A_SHA256', T.PINS.REQUIRED)

    @needs_eval_shot
    def test_the_production_plan_passes_r3a(self):
        """The production file at its pin gives a plan with no r3a problem."""
        prod = RE.FinalPlan((EVAL_SHOT, T.PINS.EVAL_SHOT_R3A_SHA256))
        self.assertEqual(prod.problems('r3a'), [])


# ------------------------------------------------------------------------------------------------ S5: the target table
class TestTargetTable(P25Case):
    def test_the_table_opens_only_through_target_table(self):
        """The coordinator's ruling (17 Nov 00:2x): P26a's real API, TargetTable(path, sha256); its refusal
        stops the run before it starts (ValueError)."""
        es = self.write('es.json', stub_shot())
        root = self.out('blk')
        p, h = write_block(root, [(0, ['a' * 64]), (1, ['b' * 64, 'c' * 64])])
        plan = RE.FinalPlan(es, (p, h))
        self.assertIsInstance(plan.table, TT.TargetTable)
        self.assertEqual((plan.table.block, plan.targets_sha256), (BLOCK, h))
        with self.assertRaisesRegex(ValueError, "target table was refused .the table's sha256 is not its pin"):
            RE.FinalPlan(es, (p, '0' * 64))
        for n, (top, why) in enumerate((({'version': 'v0'}, 'version'), ({'rows': [table_row(0, age='young')]}, 'label'),
                                         ({'rows': [table_row(0, face_edits=[])]}, 'exactly the keys'))):
            q, hq = write_block(self.out(f'bad{n}'), [(0, ['a' * 64])], top=top)
            with self.assertRaisesRegex(ValueError, 'target table was refused .*' + why):
                RE.FinalPlan(es, (q, hq))
        with open(os.path.join(root, 'r3a_test_1', 'state.json'), 'ab') as f:   # a state file that is not its sha
            f.write(b'!')
        with self.assertRaisesRegex(ValueError, "target table was refused .*state file's bytes"):
            RE.FinalPlan(es, (p, h))

    def test_a_row_is_found_by_the_published_references(self):
        """row_for_refs(the published files' sha256s, in ref order), then check_meta(face and recipe sha256), then
        bundle_of(row, registry(row)); every refusal is HarnessError (the run stops)."""
        root = self.out('session')
        os.makedirs(root)
        refs = []
        for n in range(3):
            f = os.path.join(root, f'ref{n}.png')
            with open(f, 'wb') as fh:
                fh.write(f'ref {n}'.encode())
            refs.append({'image_id': f'r{n}', 'path': f})
        shas = [_sha(f'ref {n}'.encode()) for n in range(3)]
        self.assertEqual(RE.published_ref_shas(refs, root), shas)          # the published bytes, verbatim
        self.assertEqual(RE.published_ref_shas([], root), [])
        plan = self.plan(people=[(0, ['a' * 64]), (1, shas)])
        tb = plan.target_of(refs, full_meta(1), root)
        self.assertEqual(tb, SUB.bundle_of(table_row(1, tuple(shas)), plan.table.registry(table_row(1, tuple(shas)))))
        self.assertEqual(tb['state_path'], os.path.join(plan.table.dir, 'r3a_test_1', 'state.json'))
        tb['character'].append('x')
        self.assertEqual(plan.target_of(refs, full_meta(1), root)['character'], table_row(1)['character'])
        for rf in (refs[:2], refs[::-1], []):                               # ref order counts; none is no row
            with self.assertRaisesRegex(RE.HarnessError, 'no row for this episode'):
                plan.target_of(rf, full_meta(1), root)
        for meta in (full_meta(0), dict(full_meta(1), recipe_sha256=rsha(0)), {}, None):
            with self.assertRaisesRegex(RE.HarnessError, 'not the spec meta'):
                plan.target_of(refs, meta, root)
        with self.assertRaisesRegex(RE.HarnessError, 'needs the target table'):
            self.plan().target_of(refs, full_meta(1), root)
        outside = self.out('outside.png')
        with open(outside, 'wb') as fh:
            fh.write(b'x')
        with self.assertRaisesRegex(RE.InfraError, 'not a regular file'):
            RE.published_ref_shas([{'path': outside}], root)
        os.symlink(refs[0]['path'], os.path.join(root, 'link.png'))
        with self.assertRaisesRegex(RE.InfraError, 'not a regular file'):
            RE.published_ref_shas([{'path': os.path.join(root, 'link.png')}], root)

    def test_p25s_own_row_checks_apply_after_the_table(self):
        """A row TargetTable takes but P25 cannot use (a character row that sets the env) stops the run."""
        root = self.out('session')
        os.makedirs(root)
        f = os.path.join(root, 'ref.png')
        with open(f, 'wb') as fh:
            fh.write(b'ref')
        row = table_row(0, (_sha(b'ref'),), character=[{'name': 'env.add_light', 'args': {}}])
        p, h = write_block(self.out('blk'), [(0, [_sha(b'ref')])], top={'rows': [row]})
        plan = RE.FinalPlan(self.write('es.json', stub_shot()), (p, h))
        with self.assertRaisesRegex(RE.HarnessError, 'cannot be used: character holds character rows only'):
            plan.target_of([{'path': f}], full_meta(0), root)

    def test_the_spec_meta_never_carries_a_target(self):
        """Item 8: the bundle's keys are not on SPEC_META (P24b's allowlist refuses them in meta)."""
        for k in ('face_id', 'rows', 'target', 'targets'):
            self.assertNotIn(k, RR.SPEC_META)
        self.assertIsNotNone(RR.spec_meta_problem({'face_id': 'x'}))


# ------------------------------------------------------------------------------------------------ e and S_look
class TestMetric(unittest.TestCase):
    def test_metric_name_is_oracle_scores(self):
        self.assertEqual(R.METRIC, OS.METRIC)

    def test_s_look_mode_follows_the_registry(self):
        """Ruling 4 and the flip ruled 17 Nov 02:0x: 'measured' exactly when the registry serves compare_colour in the
        form look_compare reads (built since d48b2de)."""
        self.assertEqual(R.S_LOOK_MODE, 'measured' if look_ready() else 'neutral')
        self.assertEqual(R.S_LOOK_MODE, 'measured')

    def test_the_registry_serves_compare_colour_as_read(self):
        """The registry row on main, pinned so a change on either side is seen: compare_colour built, layout 'flat',
        arg 'region', de2000 among its keys and not deferred, ref and render one image each, S57 pair on light and
        ev, tier P1 allowed."""
        import ast
        row = registry_row(SUB.LOOK_MEASURE)
        self.assertEqual((row['status'].value, row['layout'].value, ast.literal_eval(row['args']),
                          ast.literal_eval(row['images']), row['shot_match'].value,
                          ast.literal_eval(row['match_groups'])),
                         ('built', SUB.LOOK_LAYOUT, ('region',), {'ref': 'one', 'render': 'one'}, 'pair',
                          ('light', 'ev')))
        self.assertTrue(look_ready())

    def test_the_gate_checks_the_form(self):
        """scene_proc.look_ready: built, layout 'flat', a 'region' argument, de2000 served and not deferred."""
        self.assertTrue(look_ready())
        reg = sys.modules['measure.registry']
        real = reg.spec(SUB.LOOK_MEASURE)
        for over in ({'status': 'pending'}, {'layout': 'rows'}, {'args': ()}, {'keys': ('dL', 'da', 'db')},
                     {'deferred': ('de2000',)}):
            with self.subTest(over=over):
                with mock.patch.object(reg, 'spec', lambda name, specs=None, o=over: dict(real, **o)):
                    self.assertFalse(look_ready())
        with mock.patch.object(reg, 'spec', lambda name, specs=None: None):
            self.assertFalse(look_ready())

    def test_look_lists(self):
        """The record's region lists: names of LOOK_REGIONS only, None when S_look was not measured."""
        self.assertEqual(R.look_lists({'look_regions': ['jaw', 'x', 2.0], 'look_target_dropped': [],
                                       'look_cand_refused': 'jaw'}),
                         {'look_regions': ['jaw'], 'look_target_dropped': [], 'look_cand_refused': None})
        self.assertEqual(R.look_lists(None), dict.fromkeys(R.LOOK_LISTS))

    def test_the_refusal_texts_are_colour_bodys(self):
        """look_compare scores only compare_colour's fixed per-image refusals: the texts must be colour_body.py's
        (read by AST: the body module imports cv2 and MediaPipe's helpers) and every LOOK_REGION one of its regions."""
        import ast
        src = open(os.path.join(T.ROOT, 'scene_server', 'measure', 'colour_body.py'), encoding='utf-8').read()
        consts = {}

        class Known(ast.NodeTransformer):                  # a name of an earlier constant (COMPARE_REGIONS' HAIR)
            def visit_Name(self, n):
                return ast.copy_location(ast.Constant(consts[n.id]), n) if n.id in consts else n
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                try:
                    consts[node.targets[0].id] = ast.literal_eval(Known().visit(node.value))
                except ValueError:
                    pass
        self.assertEqual((consts['TEXT_NO_FACE'], consts['TEXT_FEW'], consts['TEXT_SCLERA']),
                         (SUB.LOOK_TEXT_NO_FACE, SUB.LOOK_TEXT_FEW, SUB.LOOK_TEXT_SCLERA))
        self.assertEqual(consts['COMPARE'], SUB.LOOK_MEASURE)
        self.assertTrue(set(R.LOOK_REGIONS) <= set(consts['COMPARE_REGIONS']))
        self.assertEqual(R.LOOK_REGIONS, ('cheeks', 'jaw', 'lips', 'under_eye', 'sclera'))
        for r in R.LOOK_REGIONS:                                       # none of R3a's refused regions
            self.assertNotIn(r, ('hair', 'brows', 'clothes', 'eyelid'))

    def test_p95_of_known_errors(self):
        n = 100
        a = np.zeros((n, 3))
        b = np.zeros((n, 3))
        b[:, 0] = np.arange(n) / 10.0                      # errors 0..99 mm
        m = np.ones(n, bool)
        self.assertEqual(R.face_p95_mm(a, b, m), float(np.percentile(np.arange(n, dtype=np.float64), 95)))
        self.assertAlmostEqual(R.face_p95_mm(a, b, m), 94.05, places=9)
        m2 = np.zeros(n, bool)
        m2[:10] = True                                     # only the masked vertices count
        self.assertAlmostEqual(R.face_p95_mm(a, b, m2), 8.55, places=9)
        b2 = np.zeros((n, 3))
        b2[:, 1] = 0.3
        b2[:, 2] = 0.4                                     # 3-4-5 in cm: 5 mm everywhere
        self.assertAlmostEqual(R.face_p95_mm(a, b2, m), 5.0, places=12)

    def test_p95_refusals(self):
        a = np.zeros((4, 3))
        m = np.ones(4, bool)
        for args in ((a, np.zeros((5, 3)), m), (a, a, np.ones(3, bool)), (a, a, np.ones(4)), (a, a, ~m),
                     (np.zeros((4, 2)), np.zeros((4, 2)), m)):
            with self.assertRaises(ValueError):
                R.face_p95_mm(*args)
        b = a.copy()
        b[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            R.face_p95_mm(a, b, m)

    def test_look_value(self):
        """clip(1 - mean / DE_SCALE, 0, 1), a left-to-right mean; refusals of malformed input."""
        self.assertEqual(R.look_value([0.0, 0.0]), 1.0)
        self.assertEqual(R.look_value([2.0, 4.0]), 1.0 - 3.0 / 10.0)
        self.assertEqual(R.look_value([10.0, 10.0, 10.0]), 0.0)
        self.assertEqual(R.look_value([30.0, 2.0]), 0.0)                 # clipped at 0, never below
        for bad in ([], None, [float('nan')], [-1.0], [True], ['1']):
            with self.assertRaises(ValueError):
                R.look_value(bad)
        self.assertEqual(R.clip(-3.0), RW.clip(-3.0))


class TestLookCompare(unittest.TestCase):
    """look_compare's rules (ruled 17 Nov 02:0x): the target's self-check, the worst score for a candidate refusal,
    a target without a region is void, and no refusal can raise S_look."""
    NAME = 'compare_colour'

    def text(self, kind, iid, region):
        if kind == 'face':
            return SUB.LOOK_TEXT_NO_FACE.format(name=self.NAME, iid=iid)
        if region == 'sclera':
            return SUB.LOOK_TEXT_SCLERA.format(name=self.NAME, iid=iid)
        return SUB.LOOK_TEXT_FEW.format(name=self.NAME, region=region, iid=iid)

    def run_(self, self_out=None, pair_out=None, cand=True):
        """self_out / pair_out: {region: de2000 | ('face'|'few', 'target'|'cand') | 'other'}; unnamed reads 0.0."""
        calls = []
        T_, C_ = SUB.LOOK_TARGET_ID, SUB.LOOK_CAND_ID

        def compare(images, ref, render, region):
            calls.append((ref, render, region))
            self.assertEqual(ref, T_)
            self.assertIn(render, images)
            o = (self_out if render == T_ else pair_out or {}) or {}
            o = o.get(region, 0.0)
            if isinstance(o, float):
                return 'ok', o
            if o == 'other':
                return 'refused', f'{self.NAME}: refs and renders differ in light (S57)'
            if o[0] == 'raw':                         # a text as given (decision 2's unknown texts)
                return 'refused', o[1]
            return 'refused', self.text(o[0], T_ if o[1] == 'target' else C_, region)
        timg = SUB.look_image('t.png', [384, 512], {'k': 1})
        cimg = SUB.look_image('c.png', [384, 512], {'k': 1}) if cand else None
        return SUB.look_compare(compare, timg, cimg, R), calls

    def test_all_regions_read(self):
        out, calls = self.run_(pair_out={'cheeks': 2.0, 'lips': 4.0})
        self.assertEqual(out, {'s_look': 1.0 - (6.0 / 5) / 10.0, 'look_regions': list(R.LOOK_REGIONS),
                               'look_target_dropped': [], 'look_cand_refused': []})
        T_, C_ = SUB.LOOK_TARGET_ID, SUB.LOOK_CAND_ID
        self.assertEqual(calls, [(T_, T_, r) for r in R.LOOK_REGIONS] + [(T_, C_, r) for r in R.LOOK_REGIONS])

    def test_the_targets_own_limit_drops_the_region(self):
        out, calls = self.run_(self_out={'sclera': ('few', 'target'), 'lips': ('few', 'target')},
                               pair_out={'cheeks': 3.0})
        self.assertEqual((out['look_regions'], out['look_target_dropped'], out['look_cand_refused']),
                         (['cheeks', 'jaw', 'under_eye'], ['lips', 'sclera'], []))
        self.assertEqual(out['s_look'], 1.0 - (3.0 / 3) / 10.0)
        self.assertNotIn((SUB.LOOK_TARGET_ID, SUB.LOOK_CAND_ID, 'sclera'), calls)   # a dropped region is not read

    def test_a_candidate_refusal_scores_the_worst(self):
        out, _ = self.run_(pair_out={'cheeks': 2.0, 'jaw': ('few', 'cand'), 'sclera': ('few', 'cand')})
        self.assertEqual((out['look_regions'], out['look_cand_refused']), (list(R.LOOK_REGIONS), ['jaw', 'sclera']))
        self.assertEqual(out['s_look'], 1.0 - ((2.0 + 10.0 + 10.0) / 5) / 10.0)
        out, _ = self.run_(pair_out={r: ('face', 'cand') for r in R.LOOK_REGIONS})
        self.assertEqual((out['s_look'], out['look_cand_refused']), (0.0, list(R.LOOK_REGIONS)))
        out, calls = self.run_(cand=False)                               # no candidate front: every region worst
        self.assertEqual((out['s_look'], out['look_cand_refused']), (0.0, list(R.LOOK_REGIONS)))
        self.assertEqual(len(calls), len(R.LOOK_REGIONS))                # the target's self-check only

    def test_no_refusal_can_raise_s_look(self):
        """For any readings, refusing one more region never raises S_look (a refused region scores DE_SCALE, the
        cap of every read region), including readings above DE_SCALE."""
        import itertools
        vals = (0.0, 3.0, 9.99, 10.0, 25.0)
        for combo in itertools.product(vals, repeat=3):
            base = dict(zip(R.LOOK_REGIONS, combo))
            s0 = self.run_(pair_out=base)[0]['s_look']
            for r in R.LOOK_REGIONS:
                s1 = self.run_(pair_out=dict(base, **{r: ('few', 'cand')}))[0]['s_look']
                self.assertLessEqual(s1, s0, (combo, r))

    def test_a_target_without_a_region_is_void(self):
        with self.assertRaises(Exception) as c:
            self.run_(self_out={r: ('face', 'target') for r in R.LOOK_REGIONS})
        self.assertIsInstance(c.exception, SUB.FinalFault)
        self.assertEqual(c.exception.kind, 'look_target_unmeasured')

    def test_an_unmeasured_target_after_a_render_retry_is_a_render_fault(self):
        """30 Nov (fa1, dev 006): a target render that needed an infrastructure retry and then reads as unmeasured
        is 'target_render_infra'; without a retry it stays 'look_target_unmeasured'; other kinds never change."""
        self.assertEqual(SUB.target_fault('look_target_unmeasured', 1), 'target_render_infra')
        self.assertEqual(SUB.target_fault('look_target_unmeasured', 0), 'look_target_unmeasured')
        for k in ('look_target_self', 'look_target_drift', 'measure_service', 'render_infra'):
            self.assertEqual(SUB.target_fault(k, 2), k)
        src = open(SUB.__file__).read()
        self.assertEqual(src.count('target_fault(e.kind, t_recovered)'), 1)     # run_final maps reward_parts' fault

    def test_our_faults_are_infra(self):
        for kw, kind in (({'self_out': {'jaw': 0.5}}, 'look_target_self'),
                         ({'pair_out': {'jaw': ('few', 'target')}}, 'look_target_drift')):
            with self.subTest(kind=kind):
                with self.assertRaises(Exception) as c:                 # any other raise fails by assertion
                    self.run_(**kw)
                self.assertIsInstance(c.exception, SUB.FinalFault)
                self.assertEqual(c.exception.kind, kind)

    def test_an_unknown_refusal_is_harness_never_counted(self):
        """Decision 2: fail closed. A refusal text that is not one of compare_colour's fixed texts for that
        image and region (S57, a tier refusal, a new text, a near miss, another image's or region's text) is
        HarnessFault('look_refusal_unknown') at either step: the run stops and the region is counted for neither
        side (no S_look comes back)."""
        T_ = SUB.LOOK_TARGET_ID
        texts = ['other', ('raw', f'{self.NAME}: a refusal text no table holds'),
                 ('raw', self.text('few', T_, 'jaw') + ' '), ('raw', self.text('few', T_, 'lips')),
                 ('raw', self.text('few', 'img_9', 'jaw')), ('raw', None)]
        for step, want_cand in (('self_out', ('few', 'cand')), ('pair_out', None)):
            for t in texts + ([want_cand] if want_cand else []):
                with self.subTest(step=step, text=t):
                    with self.assertRaises(Exception) as c:             # any other raise fails by assertion
                        self.run_(**{step: {'jaw': t}})
                    self.assertIsInstance(c.exception, SUB.HarnessFault)
                    self.assertEqual(c.exception.kind, 'look_refusal_unknown')
        self.assertIsNot(SUB.HarnessFault, SUB.FinalFault)
        self.assertFalse(issubclass(SUB.HarnessFault, SUB.FinalFault))

    def test_image_limit(self):
        T_, C_ = SUB.LOOK_TARGET_ID, SUB.LOOK_CAND_ID
        self.assertTrue(SUB.image_limit(self.text('few', C_, 'jaw'), C_, 'jaw'))
        self.assertTrue(SUB.image_limit(self.text('face', C_, 'jaw'), C_, 'jaw'))
        self.assertTrue(SUB.image_limit(self.text('few', C_, 'sclera'), C_, 'sclera'))
        for args in ((self.text('few', C_, 'jaw'), T_, 'jaw'), (self.text('few', C_, 'jaw'), C_, 'lips'),
                     (self.text('few', C_, 'jaw') + ' ', C_, 'jaw'), (None, C_, 'jaw'),
                     (SUB.LOOK_TEXT_FEW.format(name=self.NAME, region='sclera', iid=C_), C_, 'sclera')):
            self.assertFalse(SUB.image_limit(*args), args)


# ------------------------------------------------------------------------------------------------ S3, S4: inputs
def priv(e0=6.6, e1=5.6, s=0.0):
    return {'e_start': e0, 'e_final': e1, 's_look': s}


def ok(status='ok'):
    return {'status': status}


class TestInputs(unittest.TestCase):
    def inputs(self, **over):
        kw = dict(submitted=True, same=True, rebuild_ok=True, final=ok(), priv=priv(), tokens=12000, turns=5,
                  turn_cap=20, wall_s=100.0, wall_cap_s=1800.0)
        kw.update(over)
        return R.inputs_of(**kw)

    def test_required_and_verdicts(self):
        x = self.inputs()
        self.assertEqual(set(x), set(OS.REQUIRED))
        self.assertEqual((x['rebuild_equals_live'], x['guard_refused_at_submit']), (True, False))
        self.assertEqual(R.final_verdicts(ok('differs')), (False, False))
        self.assertEqual(R.final_verdicts(ok('guard')), (True, True))
        self.assertEqual(R.final_verdicts(ok('no_pair')), (None, None))
        y = self.inputs(final=ok('guard'), priv=None)
        self.assertEqual((y['guard_refused_at_submit'], y['e_final'], y['s_look']), (True, None, None))
        self.assertFalse(self.inputs(same=False, final=ok('differs'))['rebuild_equals_live'])
        self.assertFalse(self.inputs(same=None, final=ok('ok'))['rebuild_equals_live'])
        with self.assertRaisesRegex(ValueError, 'verdict'):
            self.inputs(final=ok('no_pair'))
        with self.assertRaisesRegex(ValueError, 'verdict'):
            self.inputs(final=None)
        z = self.inputs(submitted=False, final=None, priv=None, rebuild_ok=None)
        self.assertEqual((z['submitted'], z['e_start'], z['e_final'], z['s_look']), (False, None, None, None))

    def test_an_unmeasurable_candidate_face_scores_r_fail(self):
        """NIT 4 (ruled 17 Nov 02:2x): the final step's face_fail is the model's: rebuild_ok False, R_FAIL (never N1
        None); without it the same None e_final is N1."""
        for why in ('final_face_none', 'final_face_nonfinite'):
            x = self.inputs(priv={'e_start': 6.0, 'e_final': None, 's_look': 0.0, 'face_fail': why})
            self.assertIs(x['rebuild_ok'], False)
            out = R.make_score_fn({'tgt0': 1.0}, [task_of('t1')], target_of, frozen=False, OS=OS)(
                att('t1'), {'reward_priv': {'inputs': x, 'look_mode': 'neutral'}}, None)
            self.assertEqual((out['scalar'], out['success']), (RW.R_FAIL, False))
        x = self.inputs(priv={'e_start': 6.0, 'e_final': None, 's_look': 0.0, 'face_fail': None})
        self.assertIs(x['rebuild_ok'], True)
        out = R.make_score_fn({'tgt0': 1.0}, [task_of('t1')], target_of, frozen=False, OS=OS)(
            att('t1'), {'reward_priv': {'inputs': x, 'look_mode': 'neutral'}}, None)
        self.assertIsNone(out['scalar'])

    def fn(self, gains=None):
        gains = {'tgt0': 1.0} if gains is None else gains
        return R.make_score_fn(gains, [task_of('t1')], target_of, frozen=False, OS=OS)

    def test_score_fn_on_results(self):
        f = self.fn()
        res = {'reward_priv': {'inputs': self.inputs(), 'look_mode': 'neutral'}}
        out = f(att('t1'), res, None)
        want = RW.reward(dict(self.inputs(), s_hair=0.0, makeup_extra=0, oracle_gain_mm=1.0), 0.90)
        self.assertEqual(out['scalar'], want['R'])
        self.assertTrue(out['success'])
        bad = {'reward_priv': {'inputs': self.inputs(final=ok('differs'), priv=None, same=False)}}
        out = f(att('t1'), bad, None)                       # ruling 5: invalid with None terms is R_FAIL
        self.assertEqual((out['scalar'], out['success']), (RW.R_FAIL, False))
        guard = {'reward_priv': {'inputs': self.inputs(final=ok('guard'), priv=None)}}
        self.assertEqual(f(att('t1'), guard, None)['scalar'], RW.R_FAIL)
        none = {'reward_priv': {'inputs': self.inputs(priv=priv(s=None))}}
        self.assertIsNone(f(att('t1'), none, None)['scalar'])      # valid with a None term: N1
        with self.assertRaisesRegex(ValueError, "kind 'full' only"):
            f({'task': dict(task_of('t1'), kind='small'), 'attempt_id': 'x'}, res, None)
        with self.assertRaisesRegex(ValueError, 'no reward_priv'):
            f(att('t1'), {}, None)

    def test_the_score_is_public(self):
        """S1: the score function returns scalar, success, gate {passed, basis} and public_block's part
        fields only; the oracle gain and report_only stay inside it (ScoreFn's raw output carries them)."""
        f = self.fn({'tgt0': 0.731})
        res = {'reward_priv': {'inputs': self.inputs(priv=priv(6.123, 5.456, 0.25)), 'look_mode': 'measured'}}
        out = f(att('t1'), res, None)
        raw = OS.make_score_fn(lambda a, s_, e: R.result_inputs(s_), {'tgt0': 0.731}, [task_of('t1')], target_of,
                               'r3a', frozen=False)(att('t1'), res, None)
        self.assertIn('oracle_gain_mm', raw['parts'])                  # what S1 keeps local
        self.assertIn('report_only', raw['parts'])
        self.assertEqual(tuple(out), R.SCORE_KEYS)
        self.assertEqual(out, R.public_score(raw))
        self.assertEqual(set(out['parts']), set(R.SCORE_PARTS) - {'why'})   # a valid attempt has no why
        self.assertEqual(tuple(out['gate']), R.SCORE_GATE)
        self.assertEqual(R.public_score({'scalar': 0.5, 'success': 1, 'parts': {'why': 'w', 'p_makeup': 0.0,
                                                                                'oracle_gain_mm': 0.731},
                                         'gate': {'passed': True, 'basis': 'b', 'oracle_gain_mm': 0.731}}),
                         {'scalar': 0.5, 'success': True, 'parts': {'why': 'w'},
                          'gate': {'passed': True, 'basis': 'b'}})            # only the listed fields, at each level
        self.assertEqual((out['scalar'], out['success'], out['parts']['terms']), (raw['scalar'], raw['success'],
                                                                                 raw['parts']['terms']))
        self.assertEqual(private_names(out), [])
        for v in ('0.731', '6.123', '5.456', 'oracle_gain', 'report_only'):
            self.assertNotIn(v, json.dumps(out))
        self.assertEqual(set(R.SCORE_PARTS) | {'version', 'R', 'valid', 'shape_in', 'look_mode'} | set(R.LOOK_LISTS),
                         set(R.PUBLIC_KEYS))                           # public_block's fields, no more
        self.assertTrue(callable(f.report) and f.report()['mode'] == 'r3a')
        none = f(att('t1'), {'reward_priv': {'inputs': self.inputs(priv=priv(s=None))}}, None)
        self.assertEqual((none['scalar'], none['success'], tuple(none['gate'])), (None, False, R.SCORE_GATE))

    def test_small_tasks_are_refused_before_a_pump(self):
        """NIT 3: a task list holding a small task (or anything but a full task) is refused when the
        score function is made, never voided attempt by attempt."""
        for tasks in ([task_of('t1'), dict(task_of('t2'), kind='small')], [dict(task_of('t1'), kind='small')],
                      [task_of('t1'), None]):
            with self.subTest(tasks=tasks), self.assertRaisesRegex(ValueError, "kind 'full' only.*1 task"):
                R.make_score_fn({'tgt0': 1.0}, tasks, target_of, frozen=False, OS=OS)
        tasks = (t for t in [task_of('t1')])                           # a one-pass iterable is read once, kept
        f = R.make_score_fn({'tgt0': 1.0}, tasks, target_of, frozen=False, OS=OS)
        self.assertTrue(f(att('t1'), {'reward_priv': {'inputs': self.inputs(), 'look_mode': 'neutral'}},
                          None)['success'])

    def test_public_block_has_no_mm_value(self):
        f = self.fn({'tgt0': 0.731})
        res = {'reward_priv': {'inputs': self.inputs(priv=priv(6.123, 5.456, 0.25)), 'look_mode': 'measured'}}
        out = R.score_result(res, f, att('t1'))
        blk = res['reward']
        self.assertEqual(tuple(blk), R.PUBLIC_KEYS)
        self.assertEqual(R.PUBLIC_KEYS, RR.REWARD_KEYS)
        self.assertEqual((blk['R'], blk['valid'], blk['look_mode']), (out['scalar'], True, 'measured'))
        self.assertTrue(blk['shape_in'])
        txt = json.dumps(blk)
        for v in ('6.123', '5.456', '0.731', 'e_start', 'e_final', 'oracle_gain_mm'):
            self.assertNotIn(v, txt)
        r2 = {'reward_priv': {'inputs': self.inputs(), 'look_mode': 'neutral'}}
        R.score_result(r2, self.fn({'tgt0': 0.4}), att('t1'))
        self.assertFalse(r2['reward']['shape_in'])          # gain under DELTA_MM: no shape term
        r4 = {'reward_priv': {'inputs': self.inputs(final=ok('differs'), priv=None, same=False),
                              'look_mode': 'neutral'}}
        R.score_result(r4, f, att('t1'))                    # ruling 5: invalid is R_FAIL, and the block says invalid
        self.assertEqual((r4['reward']['R'], r4['reward']['valid']), (RW.R_FAIL, False))
        r5 = {'reward_priv': {'inputs': self.inputs(priv=priv(s=None)), 'look_mode': 'neutral'}}
        R.score_result(r5, f, att('t1'))                    # valid with a None term: N1, neither valid nor invalid
        self.assertEqual((r5['reward']['R'], r5['reward']['valid']), (None, None))
        r3 = {'error': 'infra: x', 'reward_priv': {}}
        self.assertIsNone(R.score_result(r3, f, att('t1')))
        self.assertIsNone(r3['reward'])

    def test_golden_on_this_regime(self):
        """S8: byte-equal within one host regime; this golden refuses (skips, saying so) on another one."""
        if regime() != GOLDEN_REGIME:
            self.skipTest(f'the golden was recorded on {GOLDEN_REGIME}, not {regime()}')
        rng = np.random.default_rng(20261116)
        a = rng.normal(size=(500, 3))
        b = a + rng.normal(scale=0.05, size=(500, 3))
        m = rng.random(500) < 0.6
        e = R.face_p95_mm(a, b, m)
        self.assertEqual(R.face_p95_mm(a, b, m), e)        # the same inputs, the same bits
        self.assertEqual(e.hex(), GOLDEN_E_HEX)


GOLDEN_E_HEX = '0x1.58c8b84dfd514p+0'          # the laptop, 16 Nov 2026 (GOLDEN_REGIME)
GOLDEN_REGIME = ('2.5.4', (3, 12), ('AVX512_ICL', 'X86_V3', 'X86_V4'), None)


def regime():
    """numpy's version, Python's minor version, numpy's dispatched CPU features and OPENBLAS_CORETYPE."""
    from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__
    return (np.__version__, tuple(sys.version_info[:2]),
            tuple(sorted(f for f in __cpu_dispatch__ if __cpu_features__.get(f))), os.environ.get('OPENBLAS_CORETYPE'))


# ------------------------------------------------------------------------------------------------ S6: records
class TestRecords(unittest.TestCase):
    def test_rebuild_and_reward_blocks(self):
        self.assertIsNone(RR.rebuild_block({}))
        f = {'version': SUB.VERSION, 'status': 'ok', 'differs_in': None, 'guard': None, 'front_why': None,
             'shot_sha256': 'a' * 64, 'recovered_renders': 1, 'n_rebuilds': 1}
        b = RR.rebuild_block({'final': f, 'same': True, 'rebuild_ok': True})
        self.assertEqual(tuple(b), RR.REBUILD_KEYS)
        self.assertEqual((b['status'], b['recovered_renders']), ('ok', 1))
        self.assertIsNone(RR.reward_block({}))
        for r in (dict({k: None for k in RR.REWARD_KEYS}, e_final=5.0), {'R': 1.0, 'e_final': 5.0}):
            try:                                                        # a private key beside the public ones too
                RR.reward_block({'reward': r})
            except RR.Refused:
                continue
            except Exception as e:                      # noqa: BLE001 - any other raise is a failure here
                self.fail(f'reward_block raised {type(e).__name__}, not Refused')
            self.fail('reward_block wrote a block with a private key')

    def test_private_keys_and_values(self):
        for k in ('reward_priv', 'e_start', 'e_final', 'oracle_gain_mm'):
            self.assertIn(k, RR.PRIVATE_KEYS)
            self.assertIn(k, RR.private_problem({'meta': {'runner': {'x': [{k: 1}]}}}))
        self.assertIn('reward_priv', RE.LOCAL_ONLY_KEYS)
        res = {'reward_priv': {'final_priv': {'metric': R.METRIC, 'e_final': 5.25, 'look_regions': ['cheek']}}}
        leak = {'meta': {'runner': {'copied': {'metric': R.METRIC, 'e_final': 5.25, 'look_regions': ['cheek']}}}}
        self.assertIsNotNone(RR.private_problem(leak, res))
        renamed = {'meta': {'runner': {'copied': {'look_regions': ['cheek'], 'metric': R.METRIC, 'x': 5.25}}}}
        self.assertIsNone(RR.private_problem(renamed, {}))
        self.assertIsNotNone(RR.private_problem(
            renamed, {'reward_priv': {'final_priv': {'look_regions': ['cheek'], 'metric': R.METRIC, 'x': 5.25}}}))


# ------------------------------------------------------------------------------------------------ end to end
class TestFinalEndToEnd(P25Case):
    """The final step in real episode processes (fake_scene_proc's p25 fault), through the step API and the pump."""

    def spec(self, kind='full', fault=None, tid=None):
        t = BY_TASK()
        if fault and fault.get('p25'):
            fault = dict(fault, p25=dict({'salt': SALT}, **fault['p25']))
        s = T.small_spec(t, self.task_file('small', t, fault=fault))
        s['kind'] = kind
        if kind == 'full':
            s['meta'] = full_meta()                      # the row's face sha (the coordinator's cross-check)
        if tid:
            s['task_id'] = tid
        return s

    def run_ep(self, kind='full', p25=None, plan=None, fault=None, policy=None, look_mode=None):
        f = dict(fault or {})
        f['p25'] = dict({'pair': True, 'salt': SALT}, **(p25 or {}))
        spec = self.spec(kind, f)
        plan = plan or self.plan(kind == 'full', look_mode=look_mode)
        t = BY_TASK()
        return RE.run_episode(spec, self.cfg(), policy or T.ScriptPolicy(P.Script.from_plan('code', P.small_plan(t))),
                              T.tok(), final_plan=plan), spec

    def test_p25start_is_fenced_by_agent_cells(self):
        """NIT 1: the episode process refuses p25start once an agent cell (a cell not sent as the opening's)
        has been served, so e_start's face can only be the one before the model's first turn; the runner's own
        opening cells (context steps, opening=True) come before it and are refused after it or after an agent cell."""
        r, _ = self.run_ep('small', fault={'agent_first': 'cell'})
        self.assertTrue(str(r['error']).startswith('infra: '), r['error'])
        self.assertIn('p25start: refused after an agent cell', r['error'])
        cell = '<tool_call>\n<function=python>\n<parameter=code>\nx = 1\n</parameter>\n</function>\n</tool_call>'
        f = {'p25': {'pair': True, 'salt': SALT}}
        spec = self.spec('small', f)
        spec['opening'] = list(spec['opening']) + [{'context': cell}]
        t = BY_TASK()
        r = RE.run_episode(spec, self.cfg(), T.ScriptPolicy(P.Script.from_plan('code', P.small_plan(t))), T.tok(),
                           final_plan=self.plan())
        self.assertIsNone(r['error'], r['error'])                      # the opening's cell, then p25start
        self.assertEqual((r['final']['status'], r['reward_priv']), ('ok', None))
        sess, _ = RE.open_session(self.spec('small', f), self.cfg(), RE.ImageStore(), final_plan=self.plan())
        try:
            with self.assertRaisesRegex(T.RL.RemoteError, 'an opening cell after p25start'):
                sess.link.call('rcell', code='y = 2', opening=True)
            with self.assertRaisesRegex(T.RL.RemoteError, 'p25start runs once'):
                sess.link.call('p25start')
        finally:
            sess.close()
        sess, _ = RE.open_session(self.spec('small', {}), self.cfg(), RE.ImageStore())     # no plan: no p25start yet
        try:
            self.assertEqual(sess.link.call('rcell', code='y = 2', opening=True)['label'], 'cell 1')
            sess.link.call('rcell', code='y = 3')                     # an agent cell
            with self.assertRaisesRegex(T.RL.RemoteError, 'an opening cell after p25start or after an agent cell'):
                sess.link.call('rcell', code='y = 4', opening=True)
            with self.assertRaisesRegex(T.RL.RemoteError, 'p25start: refused after an agent cell'):
                sess.link.call('p25start')
        finally:
            sess.close()

    def test_full_ok_gives_front_and_inputs(self):
        r, spec = self.run_ep(p25={'e_start_mm': 6.6, 'e_final_mm': 5.6, 'recovered': 1})
        self.assertIsNone(r['error'], r['error'])
        self.assertTrue(r['submitted'] and r['same'])
        f = r['final']
        self.assertEqual(set(f), set(RE.FINAL_SUMMARY_KEYS))
        self.assertEqual((f['status'], f['recovered_renders'], f['n_rebuilds']), ('ok', 1, 1))
        ff = r['final_front']
        self.assertEqual(set(ff), {'bytes', 'sha256', 'size', 'shot'})
        self.assertEqual(ff['size'], SUB.FRONT_SIZE)                        # ruling 3: 384 x 512
        self.assertEqual(ff['sha256'], _sha(ff['bytes']))
        self.assertEqual(ff['shot'], self.plan().eval_shot['sha256'])      # ruling 2: the eval shot's sha
        inp = r['reward_priv']['inputs']
        self.assertEqual(r['reward_priv']['start'], {'taken': True, 'why': None})      # before e_start: it needs it
        self.assertAlmostEqual(inp['e_start'], 6.6, places=9)          # the fake's offsets (exact up to the grid's
        self.assertAlmostEqual(inp['e_final'], 5.6, places=9)          # float sums)
        self.assertEqual(inp['s_look'], 1.0)                            # measured: every region reads 0.0 here
        self.assertTrue(inp['rebuild_equals_live'] and not inp['guard_refused_at_submit'])
        self.assertIsNone(r['reward'])
        out = R.score_result(r, R.make_score_fn({'tgt0': 1.0}, [task_of(spec['task_id'])], target_of, frozen=False,
                                                 OS=OS), att(spec['task_id']))
        self.assertTrue(out['success'])
        self.assertAlmostEqual(r['reward']['terms']['shape'], RW.clip((6.6 - 5.6) / 0.90))
        self.assertEqual((r['reward']['look_mode'], r['reward']['look_regions'], r['reward']['look_target_dropped'],
                          r['reward']['look_cand_refused']), ('measured', list(R.LOOK_REGIONS), [], []))

    def test_small_kind_gets_front_but_no_reward_inputs(self):
        r, _ = self.run_ep(kind='small')
        self.assertIsNone(r['error'], r['error'])
        self.assertEqual(r['final']['status'], 'ok')
        self.assertEqual(r['final_front']['size'], SUB.FRONT_SIZE)      # ruling 6: every kind
        self.assertIsNone(r['reward_priv'])

    def test_measured_look_end_to_end(self):
        """S_look through the episode process (ruled 17 Nov 02:0x): the target's own limit drops a region, a
        candidate refusal scores the worst, and meta.runner.reward carries the three region lists (names only; no
        de2000 anywhere in the record block)."""
        lk = {'self': {'sclera': 'few'}, 'pair': {'cheeks': 2.0, 'jaw': 'few', 'lips': 0.5}}
        r, spec = self.run_ep(p25={'look': lk})
        self.assertIsNone(r['error'], r['error'])
        fp = r['reward_priv']['final_priv']
        want = 1.0 - ((2.0 + 10.0 + 0.5 + 0.0) / 4) / 10.0
        self.assertEqual((r['reward_priv']['inputs']['s_look'], fp['look_mode'], fp['look_regions'],
                          fp['look_target_dropped'], fp['look_cand_refused']),
                         (want, 'measured', ['cheeks', 'jaw', 'lips', 'under_eye'], ['sclera'], ['jaw']))
        R.score_result(r, R.make_score_fn({'tgt0': 1.0}, [task_of(spec['task_id'])], target_of, frozen=False, OS=OS),
                       att(spec['task_id']))
        blk = RR.reward_block(r)
        self.assertEqual((blk['look_regions'], blk['look_target_dropped'], blk['look_cand_refused']),
                         (['cheeks', 'jaw', 'lips', 'under_eye'], ['sclera'], ['jaw']))
        self.assertEqual(set(blk), set(RR.REWARD_KEYS))                  # the reward terms (approved v1) and names
        for k in R.LOOK_LISTS:
            self.assertTrue(all(x in R.LOOK_REGIONS for x in blk[k]))    # no de2000 rides in a list
        bad = dict(r, reward=dict(r['reward'], look_cand_refused=[2.0]))
        with self.assertRaises(RR.Refused):
            RR.reward_block(bad)

    def test_measured_look_faults(self):
        """The service going down, a target without a region and the target's own refusal at the second read are
        infra (void); a shut registry gate and a refusal text outside compare_colour's fixed texts (decision 2) stop
        the run (harness); 'neutral' scores 0.0 with no region lists."""
        for look, kind in (('down', 'measure_service'),
                           ({'self': {r: 'face' for r in R.LOOK_REGIONS}}, 'look_target_unmeasured'),
                           ({'pair': {'jaw': 'target_few'}}, 'look_target_drift')):
            with self.subTest(kind=kind):
                r, _ = self.run_ep(p25={'look': look})
                self.assertTrue(r['error'] and r['error'].startswith('infra:') and kind in r['error'], r['error'])
                self.assertIsNone(r['reward_priv'])
        with self.assertRaisesRegex(RE.HarnessError, 'look_not_built'):
            self.run_ep(p25={'look_ready': False})
        with self.assertRaisesRegex(RE.HarnessError, 'look_refusal_unknown'):
            self.run_ep(p25={'look': {'pair': {'jaw': 'other'}}})
        r, _ = self.run_ep(look_mode='neutral')
        fp = r['reward_priv']['final_priv']
        self.assertEqual((r['reward_priv']['inputs']['s_look'], fp['look_regions'], fp['look_cand_refused']),
                         (0.0, None, None))

    def test_a_refused_candidate_front_scores_the_worst_look(self):
        r, _ = self.run_ep(p25={'render': 'refused'})
        self.assertIsNone(r['error'], r['error'])
        fp = r['reward_priv']['final_priv']
        self.assertEqual((r['final']['front_why'], r['reward_priv']['inputs']['s_look'], fp['look_cand_refused']),
                         ('refused', 0.0, list(R.LOOK_REGIONS)))
        self.assertIn('look_no_render', fp['why'])

    def test_the_r3a_fence_is_r3a_only(self):
        """A Sim2 task that starts from face.start_from: dev runs are not fenced (the r3a op fence is mode 'r3a''s;
        TestRunFinal checks it there)."""
        t = BY_TASK(GUARD_TASK)
        sp = T.small_spec(t, self.task_file('small', t, fault={'p25': {'pair': True, 'salt': SALT}}))
        sp.update(kind='full', meta=full_meta())
        self.assertEqual(t['start'][0]['name'], 'face.start_from')
        r = RE.run_episode(sp, self.cfg(), T.ScriptPolicy(P.Script.from_plan('code', P.small_plan(t))), T.tok(),
                           final_plan=self.plan(True, family=GUARD_TASK))
        self.assertIsNone(r['error'], r['error'])
        self.assertTrue(r['same'])
        self.assertEqual((r['final']['status'], r['final']['guard']), ('ok', None))

    def test_the_model_outcomes(self):
        r, _ = self.run_ep(p25={'nft': True})
        self.assertIsNone(r['error'], r['error'])
        self.assertEqual((r['final']['status'], r['final']['guard']), ('guard', 'not_for_training'))
        self.assertIsNone(r['final_front'])
        self.assertTrue(r['reward_priv']['inputs']['guard_refused_at_submit'])
        r, _ = self.run_ep(p25={'render': 'refused'})
        self.assertIsNone(r['error'], r['error'])
        self.assertEqual((r['final']['status'], r['final']['front_why']), ('ok', 'refused'))
        self.assertIsNone(r['final_front'])

    def test_infra_voids_the_episode(self):
        for p25, want in (({'drift': 'digests'}, 'recheck_digests'), ({'drift': 'face_key'}, 'recheck_face_key'),
                          ({'drift': 'program'}, 'recheck_program'), ({'render': 'infra'}, 'render_infra'),
                          ({'render': 'size'}, 'front_size'), ({'post_check': True}, 'post_check'),
                          ({'no_keep': True}, 'no_pair')):
            with self.subTest(p25=p25):
                try:                                    # an infra final step ends the episode void; it never raises
                    r, _ = self.run_ep(p25=p25)
                except Exception as e:
                    self.fail(f'the episode raised {type(e).__name__} instead of ending void ({e})')
                self.assertTrue(r['error'] and r['error'].startswith('infra:') and want in r['error'], r['error'])
                self.assertIsNone(r['final'])
                self.assertIsNone(r['reward_priv'])

    def test_rebuild_is_the_models_recheck_is_ours(self):
        """Ruled 17 Nov 00:2x (runner/reward.py's docstring), one case of each: the model's submitted document not
        rebuilding to the same state is the model's (valid False, R_FAIL); the same rebuilt pair disagreeing with
        itself at the recheck is ours (infra: void, no reward)."""
        fn = R.make_score_fn({'tgt0': 1.0}, [task_of('t1')], target_of, frozen=False, OS=OS)
        r, _ = self.run_ep(p25={'doc_differs': True})
        self.assertIsNone(r['error'], r['error'])
        self.assertTrue(r['submitted'])
        self.assertIsNot(r['same'], True)
        self.assertEqual(r['final']['status'], 'differs')
        out = R.score_result(r, fn, att('t1'))
        self.assertEqual((out['scalar'], out['success']), (RW.R_FAIL, False))
        self.assertEqual((r['reward']['R'], r['reward']['valid']), (RW.R_FAIL, False))
        r, _ = self.run_ep(p25={'drift': 'digests'})
        self.assertTrue(r['error'] and r['error'].startswith('infra:') and 'recheck_digests' in r['error'])
        self.assertIsNone(R.score_result(r, fn, att('t1')))
        self.assertIsNone(r['reward'])

    def test_the_eval_shot_env_on_real_episodes(self):
        """Item 4 and decision 3 end to end: the candidate's env and camera are reset before the eval shot's rows
        (the fake pair runs submit.shot_reset on its Sim2 server); a target whose shot state differs stops the run
        (harness)."""
        r, _ = self.run_ep()
        self.assertIsNone(r['error'], r['error'])
        r, _ = self.run_ep(kind='small')
        self.assertIsNone(r['error'], r['error'])
        with self.assertRaisesRegex(RE.HarnessError, 'shot_state'):
            self.run_ep(p25={'shot_differs': True})

    def test_drift_is_never_the_models_same_false(self):
        r, _ = self.run_ep(p25={'drift': 'scene'})
        self.assertIn('recheck_scene', r['error'])
        self.assertIsNone(r['same'])                              # void: no model outcome at all

    def test_harness_faults_stop_the_run(self):
        for p25, want in (({'target': 'refused'}, 'target_face_refused'),
                          ({'target': 'render_refused'}, 'target_render_refused')):
            with self.subTest(p25=p25):
                with self.assertRaisesRegex(RE.HarnessError, want):
                    self.run_ep(p25=p25)
        sp = self.spec('full', {'p25': {'pair': True}})
        plan = self.plan(True)
        plan.eval_shot['sha256'] = '0' * 64                       # a changed eval shot file
        with self.assertRaisesRegex(RE.HarnessError, 'eval_shot_sha'):
            RE.run_episode(sp, self.cfg(), T.ScriptPolicy(P.Script.from_plan('code', P.small_plan(BY_TASK()))),
                           T.tok(), final_plan=plan)

    def test_harness_faults_stop_the_pump(self):
        """Review MUST 1: on the rollout-pump path (RealSource under RolloutPump) a HarnessError stops the run. One
        from score (the final step: target_face_refused, target_render_refused, shot_state) or from start (a full task
        without its table row) is noted by the source and raised by run_window after every session of the window is
        closed; it is never a void 'close error'. An infra fault still voids the attempt and the pump goes on."""
        def run(p25, plan):
            spec = self.spec('full', {'p25': dict(pair=True, **p25)})
            fn = R.make_score_fn({'tgt0': 1.0}, [task_of(spec['task_id'])], target_of, frozen=False, OS=OS)
            return pump_attempt(self, spec, plan, lambda a, s_, e: fn({'task': task_of(spec['task_id']),
                                                                       'attempt_id': 'p0'}, s_, e))
        for p25, want in (({'target': 'refused'}, 'target_face_refused'),
                          ({'target': 'render_refused'}, 'target_render_refused'),
                          ({'shot_differs': True}, 'shot_state')):
            with self.subTest(p25=p25):
                with self.assertRaisesRegex(RE.HarnessError, want):
                    run(p25, self.plan(True))
                self.assertEqual(self.last_src._open, set())         # the session closed before the raise
                self.assertIsNone(self.last_src.take_harness())      # taken once
        with self.assertRaisesRegex(RE.HarnessError, 'no row'):
            run({}, self.plan(people=[(0, ['d' * 64])]))
        self.assertEqual(self.last_src._open, set())
        st = run({'render': 'infra'}, self.plan(True))                # ours but not harness: void, the pump goes on
        self.assertIn('close', st['error'])
        self.assertEqual(st['score']['gate']['why'], 'close error')

    def test_the_start_record_reaches_the_final_step(self):
        """The runner sends its start record (meta.runner.start_face) with 'final': a record with no trusted start
        document in the episode process is harness ('start_missing'), so the record does reach the start check. A
        start with no library face (start_ref None: a dev template's own face, decision 6) still sends its rows'
        record (the rebase onto P24c: start_record is keyed on the rows' sha256)."""
        spec = self.spec('full', {'p25': {'pair': True}})
        fn = R.make_score_fn({'tgt0': 1.0}, [task_of(spec['task_id'])], target_of, frozen=False, OS=OS)
        rows_sha = SUB.start_rows_sha256([])
        for ref in (dict(FACE_REF), None):
            with self.subTest(face=ref is not None):
                def recorded(s_, ref=ref):      # P24c's fields, as RealSession.start_face sets them after the op
                    s_.start_ref, s_.start_kind, s_.start_source, s_.start_rows_sha256 = \
                        copy.deepcopy(ref), 'pool_mean', 'start_calls', rows_sha
                    self.assertEqual(s_.start_record(), {'kind': 'pool_mean', 'sha256': (ref or {}).get('sha256'),
                                                         'source': 'start_calls', 'rows_sha256': rows_sha})
                with self.assertRaisesRegex(RE.HarnessError, 'start_missing'):
                    pump_attempt(self, spec, self.plan(True), lambda a, s_, e: fn({'task': task_of(spec['task_id']),
                                                                                   'attempt_id': 'p0'}, s_, e),
                                 on_start=recorded)
        st = pump_attempt(self, spec, self.plan(True), lambda a, s_, e: fn({'task': task_of(spec['task_id']),
                                                                            'attempt_id': 'p0'}, s_, e))
        self.assertIsNone(st['error'], st['error'])                     # no record, no start document: as before

    def test_a_full_task_without_its_row_stops_the_run_at_begin(self):
        """The coordinator's lookup (16 Nov 22:5x; TargetTable's API 17 Nov 00:2x): no row for the published
        references, or a row that is not the spec meta's (face or recipe sha256), is harness (the run stops) before
        the model's first turn."""
        pol = lambda req, ep: 'x'                               # noqa: E731
        sp = self.spec('full', {'p25': {'pair': True}})
        for plan, meta, why in ((self.plan(people=[(0, ['d' * 64])]), full_meta(), 'no row'),
                                (self.plan(True), full_meta(1), 'not the spec meta'),
                                (self.plan(True), dict(full_meta(), recipe_sha256=rsha(1)), 'not the spec meta'),
                                (self.plan(), full_meta(), 'needs the target table')):
            with self.subTest(why=why):
                with self.assertRaisesRegex(RE.HarnessError, why):
                    RE.run_episode(dict(sp, meta=meta), self.cfg(), pol, T.tok(), final_plan=plan)

    def test_the_start_face(self):
        r, _ = self.run_ep(p25={'start': 'none'})
        self.assertEqual(r['reward_priv']['start'], {'taken': False, 'why': 'no_face'})
        self.assertIsNone(r['reward_priv']['inputs']['e_start'])          # not filled in: N1 when valid
        self.assertIn('no_face', r['reward_priv']['final_priv']['why'])
        r, _ = self.run_ep(p25={'start': 'raise'})
        self.assertEqual(r['reward_priv']['start']['why'], 'start_unevaluated:RuntimeError')

    def test_not_submitted_runs_no_final(self):
        r, _ = self.run_ep(policy=lambda req, ep: 'I will build.')
        self.assertIsNone(r['error'])
        self.assertFalse(r['submitted'])
        self.assertIsNone(r['final'])
        self.assertIsNone(r['final_front'])
        inp = r['reward_priv']['inputs']
        self.assertFalse(inp['submitted'])
        out = R.make_score_fn({'tgt0': 1.0}, [task_of('x')], target_of, frozen=False, OS=OS)(
            att('x'), r, None)
        self.assertEqual(out['scalar'], RW.R_FAIL)

    def test_the_pair_worker_is_watched(self):
        r, _ = self.run_ep(p25={'pair_outlives': True})
        self.assertTrue(r['error'] and 'rebuild pair\'s worker outlived' in r['error'], r['error'])

    def test_rinfo_names_the_pair(self):
        t = BY_TASK()
        for p25, want in (({'pair': True}, True), (None, False)):
            sess, info = RE.open_session(T.small_spec(t, self.task_file('small', t, fault={'p25': p25} if p25 else
                                                                         None)), self.cfg(), RE.ImageStore())
            sess.close()
            self.assertEqual(info['p25']['pair'], want)
            self.assertEqual(info['p25']['rebuild_source_sha256'], SUB.REBUILD_SOURCE_SHA256)

    def test_the_runner_reads_the_front_strictly(self):
        r, _ = self.run_ep(p25={'png_size': [100, 100]})
        self.assertTrue(r['error'] and 'final front decodes to [100, 100]' in r['error'], r['error'])
        for junk in ('\x89PNG\r\n\x1a\ntruncated', 'not an image', ''):   # NIT 2: infra, never a crash
            with self.subTest(junk=junk):
                try:
                    r, _ = self.run_ep(p25={'front_garbage': junk})
                except Exception as e:                  # noqa: BLE001 - a crash of finish is a failure here
                    self.fail(f'the runner raised {type(e).__name__} on a front that does not decode')
                self.assertTrue(r['error'] and 'the final front does not decode' in r['error'], r['error'])
                self.assertIsNone(r['final_front'])

    def test_the_runner_checks_the_reply(self):
        for how, want in (('front_outside', 'not a regular file in the episode\'s session folder'),
                          ('front_none', 'reported ok with no front and no refusal'),
                          ('own_ident', 'named the episode process or its worker')):
            with self.subTest(how=how):
                r, _ = self.run_ep(p25={'reply': how})
                self.assertTrue(r['error'] and want in r['error'], r['error'])
                self.assertIsNone(r['final_front'])

    def test_without_a_plan_nothing_changes(self):
        t = BY_TASK()
        sp = T.small_spec(t, self.task_file('small', t))
        r = RE.run_episode(sp, self.cfg(), T.ScriptPolicy(P.Script.from_plan('code', P.small_plan(t))), T.tok())
        self.assertIsNone(r['error'])
        self.assertEqual((r['final'], r['final_front'], r['reward_priv'], r['reward']), (None, None, None, None))

    def test_final_runs_once_per_session(self):
        """The pump's score and fetch_final both reach final(): the second call returns the first result and sends
        no second 'final' op (the episode process refuses one: run_final runs once per episode)."""
        seen = []
        orig = RE.StepEpisode.finish

        def finish(ep_):
            try:
                a = ep_.session.final()
                seen.append(ep_.session.final() is a)
            except Exception as e:
                seen.append(type(e).__name__)
            return orig(ep_)
        with mock.patch.object(RE.StepEpisode, 'finish', finish):
            r, _ = self.run_ep(p25={'e_start_mm': 7.0, 'e_final_mm': 6.1})
        self.assertEqual(seen, [True])
        self.assertIsNone(r['error'], r['error'])

    def test_the_pump_scores_before_close(self):
        f = {'p25': {'pair': True, 'e_start_mm': 7.0, 'e_final_mm': 6.1}}
        spec = self.spec('full', f)
        plan = self.plan(True)
        fn = R.make_score_fn({'tgt0': 1.0}, [task_of(spec['task_id'])], target_of, frozen=False, OS=OS)
        st = pump_attempt(self, spec, plan, lambda a, s, e: fn({'task': task_of(spec['task_id']),
                                                                'attempt_id': 'p0'}, s, e))
        self.assertIsNone(st['error'], st['error'])
        self.assertTrue(st['score']['success'])
        self.assertAlmostEqual(st['score']['parts']['terms']['shape'], RW.clip((7.0 - 6.1) / 0.90))
        # S1: the attempt's score (trl_codeact writes it into every attempt line; the recorder copies its
        # parts) holds no PRIVATE_KEYS name at any depth, no raw part, and no mm value
        self.assertEqual(tuple(st['score']), R.SCORE_KEYS)
        self.assertEqual(set(st['score']['parts']), set(R.SCORE_PARTS) - {'why'})     # a valid attempt has no why
        self.assertEqual(private_names(st['score']), [])
        for v in ('7.0', '6.1', 'report_only', 'oracle_gain'):
            self.assertNotIn(v, json.dumps(st['score']))


def BY_TASK(family=TASK):
    return next(t for t in D.dry_tasks(T.TEST_SEED) if t.get('family') == family and t.get('kind') is None)


def registry_row(name):
    """The registry's SPECS row of `name` as {keyword: AST node} (read by AST: pinned literals only)."""
    import ast
    src = open(os.path.join(T.ROOT, 'scene_server', 'measure', 'registry.py'), encoding='utf-8').read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == 'SPECS':
            for k, v in zip(node.value.keys, node.value.values):
                if getattr(k, 'value', None) == name:
                    return {kw.arg: kw.value for kw in v.keywords}
    return None


def look_ready():
    """runner/scene_proc.look_ready itself on this tree's registry (scene_server on the path for the import only)."""
    if 'p25_sproc_gate' not in sys.modules:
        spec = importlib.util.spec_from_file_location('p25_sproc_gate', os.path.join(T.RUNNER, 'scene_proc.py'))
        m = importlib.util.module_from_spec(spec)
        sys.modules['p25_sproc_gate'] = m
        spec.loader.exec_module(m)
    sp = sys.modules['p25_sproc_gate']
    sys.path.insert(0, os.path.join(T.ROOT, 'scene_server'))
    try:
        return sp.look_ready(SUB.LOOK_MEASURE)
    finally:
        sys.path.pop(0)


def pump_attempt(case, spec, plan, score_fn, on_start=None):
    """One attempt through the rollout pump on RealSource with P25's plan (rollout_pump scores before close)."""
    tk = T.tok()
    t = BY_TASK()
    cur = {}

    class Src(RE.RealSource):
        def start(self, att_):
            session, extras = super().start(att_)
            s = P.Script.from_plan('code', P.small_plan(t))
            act = session.act

            def bound(raw, role='assistant', **kw):
                r = act(raw, role, **kw)
                s.bind(session)
                return r
            session.act = bound
            cur['session'], cur['script'] = session, s
            if on_start is not None:
                on_start(session)
            return session, extras

    class Engine:
        def generate(self, prompts, sampling_params=None, use_tqdm=False):
            outs = []
            for pr, sp in zip(prompts, sampling_params):
                ids = tk.encode(cur['script'].emit(cur['session']))[0]
                toks, fin = (ids + [sp.stop_token_ids[0]], 'stop') if len(ids) + 1 <= sp.max_tokens else \
                    (ids[:sp.max_tokens], 'length')
                c = types.SimpleNamespace(token_ids=toks, logprobs=None, finish_reason=fin, stop_reason=None)
                outs.append(types.SimpleNamespace(prompt_token_ids=None, outputs=[c]))
            return outs

        def reset_prefix_cache(self):
            return True
    eng = RP.stamp_image_limit(Engine(), {'image': CE.CAPS['image_limit']})
    src = Src([spec], case.cfg(), score_fn=score_fn, final_plan=plan)
    case.last_src = src
    r1 = types.SimpleNamespace(max_new_tokens=CE.CAPS['max_new_tokens'], max_model_len=CE.CAPS['max_model_len'],
                               tokens_cap=CE.CAPS['tokens_cap'], image_limit=CE.CAPS['image_limit'],
                               wall_cap_s=CE.CAPS['wall_cap_s'], temperature=1.0, max_open=1, workers=1)
    pump = RP.RolloutPump(tk, types.SimpleNamespace(n_tokens=CE.default_n_tokens), src, r1, eng,
                          lambda **kw: types.SimpleNamespace(**kw), tk.eos_id)
    st = pump.new_state(0, {'attempt_id': 'p0', 'task': src.tasks()[0], 'try_idx': 0, 'seed': 7})
    pump.run([st])
    return st


# ------------------------------------------------------------------------------------------------ P25 on P24c
def _sproc():
    """runner/scene_proc.py (P24c's trusted start op, start_document, attach), loaded by path once."""
    name = 'runner_scene_proc'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(T.RUNNER, 'scene_proc.py'))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return sys.modules[name]


class _StartDoc:
    """A document stand-in for r3a_start_face (P24c's TestStartOp form): no face start or edit; its program."""

    def __init__(self):
        self.face_start, self.applied = None, []

    def n_face_edits(self):
        return 0

    def program(self, names):
        return [(n, dict(kw)) for n, kw in self.applied if n.split('.', 1)[0] in names]


class TestStartDocument(unittest.TestCase):
    """The rebase onto P24c: the trusted start op hands the Holder every start row it applied, in order, with
    their sha256 (decision 4: the rebuild replays only the rows outside the character namespaces, but rows_sha256
    covers all of them). P24c's own r3a_start_face runs on a stand-in episode whose call() records each row the start
    transaction applied: that record is the ground truth, independent of the op's reply. The document attach hands to
    Holder.set_start (start_document of the reply) must hold exactly those rows, in their order, and their sha256;
    the rebuild's replay rows are the applied rows outside CHAR_NS, in order; a character row the replay skips still
    changes the sha256 the 'final' step checks."""
    F = types.SimpleNamespace(LIBRARY_NAME='identity_v21', POOL_MEAN_FACE='r3a_pool_mean')
    REF = {'library': 'identity_v21', 'id': 'r3a_pool_mean', 'sha256': 'a' * 64}
    PREF = {'library': 'identity_v21', 'id': 'dev30600', 'sha256': 'c' * 64}
    REG = {'r3a_pool_mean': {'path': '/x', 'sha256': 'a' * 64, 'recipe_sha256': 'b' * 64},
           'dev30600': {'path': '/y', 'sha256': 'c' * 64, 'recipe_sha256': 'd' * 64, 'block': 'B'}}
    # character and env/camera rows interleaved, so a drop, a reorder or a character-only sha shows
    ROWS = [('skin.set_texture', {'index': 2}), ('env.set_grey_world', {}),
            ('eyes.set_sclera_brightness', {'gain': 1.0}), ('env.add_light', {'kind': 'softbox', 'name': 'key'}),
            ('camera.set_lens', {'focal_mm': 85.0}), ('skin.set_tone', {'tone': 'T2_medium'})]
    PROWS = [{'name': 'skin.set_tone', 'args': {'tone': 'T3_tan'}}, {'name': 'env.clear_lights', 'args': {}},
             {'name': 'eyes.set_sclera_brightness', 'args': {'gain': 0.9}},
             {'name': 'camera.set_view', 'args': {'yaw_deg': 10.0, 'pitch_deg': 3.0, 'roll_deg': 0.0}},
             {'name': 'skin.set_redness', 'args': {'region': 'cheeks', 'share': 0.4}}]
    DRAWS = {'skin': ('skin.set_texture', 'skin.set_tone'), 'eyes': ('eyes.set_sclera_brightness',),
             'env': ('env.set_grey_world', 'env.add_light', 'env.clear_lights'), 'camera': ('camera.set_lens',)}

    def make(self):
        test = self
        b = types.SimpleNamespace(gen={}, live=None, built={'face', 'eyes', 'skin', 'env'}, mode='agent')

        class Face:
            def load(self, library, face_id, replay=False, sha256=None):
                return types.SimpleNamespace(ref={'library': library, 'id': face_id, 'sha256': sha256})
        b.face = Face()

        def update_face():
            b.live = types.SimpleNamespace(key='k')
        b.update_face = update_face

        def load_face(face_id, library=None, sha256=None, replay=False):     # BlenderBackend.load_face's steps
            test.assertIn(b.mode, ('generator', 'rebuild'))
            b.gen['load_face'] = dict(b.face.load(library, face_id, replay=replay, sha256=sha256).ref)
            b.update_face()
            return {'face': face_id}
        b.load_face = load_face
        s = types.SimpleNamespace(tx=None, version=0, doc=_StartDoc(), undo_stack=['before'])
        applied = []                                   # the ground truth: every row the start transaction applied

        class Ep:
            server, backend, start_info = s, b, None

            def begin(self, label):
                s.tx = {'label': label}

            def call(self, name, /, **kw):
                test.assertEqual((s.tx or {}).get('label'), 'start')
                applied.append({'name': name, 'args': copy.deepcopy(kw)})
                s.doc.applied.append((name, dict(kw)))
                return {'ok': True}

            def end(self, ok, abnormal=None):
                s.tx = None
                s.version += 1 if ok else 0
                return {'ok': bool(ok)}

        class Gate:
            def check(self, kind, subject):
                return None

        def start_calls(seed, episode_id, calls=(), *, built):
            return [(str(n), dict(kw)) for n, kw in calls] + copy.deepcopy(self.ROWS), {'skin': 'drawn'}
        # the skin's start-look check passes these rows (its refusal is m4_r3a_episode_test's)
        EPm = types.SimpleNamespace(start_calls=start_calls, START_DRAWS=dict(self.DRAWS),
                                    SKIN=types.SimpleNamespace(start_look_problem=lambda calls: None))
        return Ep(), {'pool_mean': Gate(), 'person': Gate()}, applied, EPm

    def run_op(self, ref, conf):
        SP = _sproc()
        ep, gates, applied, EPm = self.make()
        r3a = {'registry': copy.deepcopy(self.REG), 'gates': gates, 'faces': self.F, 'start_rows': copy.deepcopy(conf)}
        reply = SP.r3a_start_face(ep, copy.deepcopy(ref), r3a, [], {'n': 0}, EPm)
        h = SUB.Holder()
        try:
            h.set_start(*SP.start_document(reply))     # attach's own line (scene_proc, P24c's op branch)
        except (ValueError, RuntimeError) as e:        # a malformed document fails the test, never errors it
            self.fail(f'Holder.set_start refused the start document: {e}')
        return h, applied, ep

    def test_every_applied_row_reaches_the_holder_in_order(self):
        SP = _sproc()
        CHAR = tuple(SP._import_scene()[1].SD.CHAR_NS)
        prows = copy.deepcopy(self.PROWS)
        for ref, conf, want in (
                (self.REF, {'source': 'start_calls', 'seed': 7, 'episode_id': 't7', 'calls': []},
                 [{'name': n, 'args': kw} for n, kw in self.ROWS]),
                (self.PREF, {'source': 'person', 'rows': prows, 'rows_sha256': SP.rows_sha256(prows)}, prows)):
            with self.subTest(source=conf['source']):
                h, applied, ep = self.run_op(ref, conf)
                self.assertEqual(applied, want)                          # the op applied the run's rows, in order
                doc = h.start_doc
                self.assertEqual(doc['rows'], applied)                   # every applied row handed over, in order
                self.assertEqual(doc['rows_sha256'], SUB.start_rows_sha256(applied))      # all of them, hashed
                self.assertEqual(doc['rows_sha256'], SP.rows_sha256(applied))             # P24c's own form
                self.assertEqual(doc['face'], ref)
                self.assertEqual(doc['face'], ep.backend.gen['load_face'])              # through load_face
                ns = [r['name'].split('.', 1)[0] for r in applied]
                self.assertTrue(any(n in CHAR for n in ns) and any(n not in CHAR for n in ns))
                self.assertEqual(SUB.start_replay_rows(doc, CHAR),                    # the replay: the rest, in order
                                 [r for r in applied if r['name'].split('.', 1)[0] not in CHAR])
                rec = {'kind': 'k', 'sha256': ref['sha256'], 'source': conf['source'],
                       'rows_sha256': SUB.start_rows_sha256(applied)}
                SUB.start_check(h, None, rec)                            # the runner's record of the same rows
                i = next(j for j, n in enumerate(ns) if n in CHAR)       # a character row: never replayed, but hashed
                bad = copy.deepcopy(applied)
                bad[i]['args']['p25_changed'] = 1
                with self.assertRaises(Exception) as cm:
                    SUB.start_check(h, None, dict(rec, rows_sha256=SUB.start_rows_sha256(bad)))
                self.assertIsInstance(cm.exception, SUB.HarnessFault)
                self.assertEqual(cm.exception.kind, 'start_record')


class TestStartOrder(P25Case):
    """SHOULD 5 (the decisions review; the rebase onto P24c): p25start (Holder.snapshot_start, e_start's face)
    runs after P24c's trusted r3a start op, never before: the runner sends them in that order (r3a_start_face before
    the setup, p25start after the opening, before the model's first turn), the episode process refuses p25start before
    the op in mode 'r3a', and the Holder refuses a start document after p25start. The op places the face through
    backend.load_face, and the kept rebuild replays that face's sha256 (the 'final' start check passes on it)."""

    def test_the_holder_takes_the_start_before_p25start(self):
        ep = types.SimpleNamespace(backend=None, server=None)
        h = SUB.Holder()
        h.set_start(dict(FACE_REF), [], SUB.start_rows_sha256([]))
        self.assertEqual(h.snapshot_start(ep), {'taken': False, 'why': 'no_authority'})
        h = SUB.Holder()
        h.snapshot_start(ep)
        with self.assertRaises(Exception) as cm:
            h.set_start(dict(FACE_REF), [], SUB.start_rows_sha256([]))
        self.assertIsInstance(cm.exception, RuntimeError)
        self.assertIn('before p25start', str(cm.exception))
        self.assertIsNone(h.start_doc)

    def r3a_run(self, oplog, early=None, record=None):
        """One r3a episode on the fake process (claim_real: P24c's r3a start path on a Sim2 world) with the p25 fake
        pair, the pooled-mean start (a full task: R3aFix's references) and the scripted face_delta solver, under
        stand-in pins (the eval shot's patched to the stub's). Returns (result, spec, cfg). early: a list that collects
        what a p25start sent before the trusted op got; record(rec): the runner's start record as sent to 'final'."""
        t = next(x for x in D.dry_tasks(T.TEST_SEED) if x.get('family') == 'face_delta' and x.get('kind') is None)
        fix = self.r3a()
        fault = {'priv': [], 'claim_real': True, 'h3': [], 'p25': {'pair': True, 'op_log': oplog}}
        path = self.task_file('small', t, fault=fault)
        spec = T.small_spec(t, path, **fix.spec_kw(template='mh:' + path, setup=[]))
        spec['opening'] = [{'user': [{'type': 'text', 'text': t['instruction']}, {'type': 'image', 'ref': 'ref1'}]}]
        es = self.write('eval_shot.json', stub_shot())
        plan = RE.FinalPlan(es, look_mode='neutral')
        orig = RE.session_class

        def session_class(D_):
            base = orig(D_)

            class S(base):
                def start_face(self, ref, kind, rows):
                    if early is not None:                  # p25start before the trusted op (the process refuses)
                        try:
                            self.link.call('p25start')
                            early.append('accepted')
                        except T.RL.RemoteError as e:
                            early.append(str(e))
                    return super().start_face(ref, kind, rows)

                def start_record(self):
                    rec = super().start_record()
                    return rec if record is None else record(rec)
            return S
        cfg = T.r3a_config('p25-test', 'stub', 1, T.PINS.MARKERS.LICENCE_TAG, base_dir=self.tmp, entry=T.FAKE_PROC,
                           close_timeout=30.0, start_timeout=120.0, op_timeout=120.0, world_required='real',
                           **fix.cfg_kw())          # the records' licence tag (P24c's record test's config)
        with T.r3a_pinned(EVAL_SHOT_R3A_SHA256=es[1]), \
                mock.patch.object(RE.FinalPlan, 'target_of', lambda self_, refs, meta, root: target_bundle(0)), \
                mock.patch.object(RE, 'session_class', session_class):
            r = RE.run_episode(spec, cfg, T.ScriptPolicy(P.Script.from_plan('code', P.small_plan(t))), T.tok(),
                               final_plan=plan)
        return r, spec, cfg

    def test_the_trusted_start_comes_first_end_to_end(self):
        oplog = self.out('ops.log')
        try:
            r, spec, cfg = self.r3a_run(oplog)
        except Exception as e:                         # noqa: BLE001 - a harness stop here is a failed check
            self.fail(f'the r3a episode raised {type(e).__name__}: {str(e)[:300]}')
        self.assertIsNone(r['error'], r['error'])
        with open(oplog, encoding='utf-8') as f:
            ops = f.read().split()
        self.assertEqual((ops.count('r3a_start_face'), ops.count('p25start'), ops.count('final')), (1, 1, 1))
        self.assertLess(ops.index('r3a_start_face'), ops.index('p25start'))     # SHOULD 5: the op, then p25start
        self.assertLess(ops.index('p25start'), ops.index('rcell'))              # before the model's first turn
        self.assertEqual(r['reward_priv']['start'], {'taken': True, 'why': None})
        self.assertEqual(r['final']['status'], 'ok')       # the start check passed: the record, the document and the
        #                                                    pair's replay of the op's face (gen['load_face']) agree
        sf = r['start_face']
        self.assertEqual((sf['sha256'], sf['kind'], sf['source']),
                         (self.r3a().start_ref()['sha256'], 'pool_mean', 'start_calls'))
        # SHOULD 4 end to end: this episode's r3a record carries P25's blocks under P24c's RUNNER_KEYS
        fn = R.make_score_fn({'tgt0': 1.0}, [task_of(spec['task_id'])], target_of, frozen=False, OS=OS)
        R.score_result(r, fn, att(spec['task_id']))
        self.assertIsInstance(r['reward'], dict)
        ff = {'bytes': r['final_front']['bytes'], 'sha256': r['final_front']['sha256']}
        with T.r3a_pinned():
            w = RR.RecordWriter(self.out('records'), cfg, mode='r3a', run_log=self.out('runlog.jsonl'))
            rec, why = w.add(r, spec, {'family': spec['family'], 'recovery': None, 'env': {'class': 'studio'}},
                             final_front=ff)
            self.assertIsNone(why)
            self.assertIsNone(RR.check_record(rec, 'r3a'))
        blk = rec['meta']['runner']
        self.assertEqual(set(blk), set(RR.RUNNER_KEYS))
        self.assertEqual(blk['rebuild'], RR.rebuild_block(r))
        self.assertEqual((blk['rebuild']['status'], blk['rebuild']['same']), ('ok', True))
        self.assertEqual(blk['reward'], r['reward'])
        self.assertEqual(blk['start_face'], {k: sf[k] for k in ('kind', 'sha256', 'source', 'rows_sha256')})
        self.assertEqual(self.leftovers(), [])

    def test_the_process_refuses_p25start_before_the_op(self):
        early = []
        try:
            r, _, _ = self.r3a_run(self.out('ops.log'), early=early)
        except Exception as e:                         # noqa: BLE001 - a harness stop here is a failed check
            self.fail(f'the r3a episode raised {type(e).__name__}: {str(e)[:300]}')
        self.assertEqual(len(early), 1)
        self.assertIn("p25start: mode 'r3a' takes the start face after r3a_start_face only", early[0])
        self.assertIsNone(r['error'], r['error'])          # the refused early call took nothing: the episode runs on
        self.assertEqual((r['reward_priv']['start'], r['final']['status']), ({'taken': True, 'why': None}, 'ok'))

    def test_a_record_the_document_does_not_hold_stops_the_run(self):
        """The runner's record against the op's document in the episode process: another rows_sha256 or face sha256
        is harness ('start_record'; the run stops)."""
        for key in ('rows_sha256', 'sha256'):
            with self.subTest(key=key):
                with self.assertRaises(Exception) as cm:
                    self.r3a_run(self.out(f'ops_{key}.log'), record=lambda rec, k=key: dict(rec, **{k: '0' * 64}))
                self.assertIsInstance(cm.exception, RE.HarnessError, str(cm.exception)[:200])
                self.assertIn('start_record', str(cm.exception))
                self.assertEqual(self.leftovers(), [])


class TestRunnerKeys(unittest.TestCase):
    """SHOULD 4 (the decisions review; the rebase onto P24c): meta.runner's tables are P24c's
    (records.RUNNER_KEYS, RUNNER_SUB), with P25's rebuild and reward blocks as reviewed rows whose keys are
    REBUILD_KEYS and REWARD_KEYS (= runner/reward.PUBLIC_KEYS): the writer's block passes P24c's table check, and a key
    not on the table, a missing key or a value of another kind is refused."""

    def block(self, final=True, reward=True):
        f = {'version': SUB.VERSION, 'status': 'ok', 'differs_in': None, 'guard': None, 'front_why': None,
             'shot_sha256': 'a' * 64, 'recovered_renders': 1, 'n_rebuilds': 1, 'pair_worker': [5, 6]}
        blk = {'version': R.VERSION, 'R': 0.25, 'valid': True, 'why': None, 'terms': {'look': 0.0, 'shape': 0.5},
               'weights': {'look': 0.7, 'shape': 0.3}, 'p_tokens': 0.0, 'r_no_hair': 0.25, 'shape_in': True,
               'look_mode': 'measured', 'look_regions': list(R.LOOK_REGIONS), 'look_target_dropped': [],
               'look_cand_refused': []}
        res = {'task_id': 't1', 'end_reason': 'submitted', 'submitted': True, 'same': True, 'rebuild_ok': True,
               'budget': {'used': 3, 'left': 21, 'budget': 24},
               'timing': {'wall_s': 1.0, 'gen_s': 0.5, 'tool_s': 0.25, 'elapsed_s': 1.5},
               'final': f if final else None, 'reward': blk if reward else None, 'meta': None}
        meta = RR.RecordWriter.meta_of(types.SimpleNamespace(mode='dev', cfg=types.SimpleNamespace()), res)
        meta[RR.RUNNER_META][RR.FINAL_FRONT] = None          # build() sets it after meta_of (dev: none given)
        return meta[RR.RUNNER_META]

    def test_the_tables_are_p24c_s_with_p25_s_rows(self):
        self.assertEqual((RR.RUNNER_KEYS['rebuild'], RR.RUNNER_KEYS['reward']), ('rebuild?', 'reward?'))
        self.assertEqual(tuple(RR.RUNNER_SUB['rebuild']), RR.REBUILD_KEYS)
        self.assertEqual(tuple(RR.RUNNER_SUB['reward']), RR.REWARD_KEYS)
        self.assertEqual(RR.REWARD_KEYS, R.PUBLIC_KEYS)
        self.assertEqual(RR.REWARD_LOOK_MODES, SUB.LOOK_MODES)
        self.assertEqual(RR.REBUILD_STATUSES, tuple(s for s in SUB.STATUSES if s not in ('infra', 'harness')))
        self.assertTrue(all(len(x) <= RR.REGION_NAME_MAX for x in R.LOOK_REGIONS))

    def test_the_writer_s_block_passes_and_others_are_refused(self):
        for final, reward in ((True, True), (True, False), (False, False)):
            with self.subTest(final=final, reward=reward):
                b = self.block(final, reward)
                self.assertIsNone(RR.runner_meta_problem(b))
                self.assertEqual(b['rebuild'] is None, not final)
                self.assertEqual(b['reward'] is None, not reward)
        cases = (
            (('rebuild', 'pair_worker'), [5, 6], 'not on its allowlist'),     # the reply's key, not the record's
            (('rebuild', 'status'), 'infra', 'not of kind final_status'),
            (('rebuild', 'status'), None, 'not of kind final_status'),
            (('rebuild', 'recovered_renders'), -1, 'not of kind count'),
            (('rebuild', 'same'), 'yes', 'not of kind bool'),
            (('rebuild', 'guard'), 3, 'not of kind str'),
            (('reward', 'R'), float('nan'), 'not of kind num'),
            (('reward', 'R'), True, 'not of kind num'),
            (('reward', 'version'), '', 'not of kind str'),
            (('reward', 'shape_in'), None, 'not of kind bool'),
            (('reward', 'look_mode'), 'exact', 'not of kind look_mode'),
            (('reward', 'look_regions'), ['x' * (RR.REGION_NAME_MAX + 1)], 'not of kind regions'),
            (('reward', 'look_cand_refused'), [0.5], 'not of kind regions'),
            (('reward', 'terms'), {'shape': 'x'}, 'not of kind nums'),
            (('reward', 'weights'), {'shape': float('inf')}, 'not of kind nums'),
            (('reward', 'e_final'), 5.0, 'not on its allowlist'),             # never an mm value
            (('rebuild',), {'same': True}, 'is missing'),
            (('reward',), 'p25', 'is an object'))
        for path, value, want in cases:
            with self.subTest(path=path, value=value):
                b = self.block()
                if len(path) == 1:
                    b[path[0]] = value
                else:
                    b[path[0]][path[1]] = value
                why = RR.runner_meta_problem(b)
                self.assertIsNotNone(why)
                self.assertIn(want, why)
                self.assertIn('meta.runner.' + path[0], why)
        b = self.block()
        del b['rebuild']['guard']
        self.assertEqual(RR.runner_meta_problem(b), 'meta.runner.rebuild.guard is missing')
        b = self.block()
        del b['reward']
        self.assertEqual(RR.runner_meta_problem(b), 'meta.runner.reward is missing')


if __name__ == '__main__':
    try:
        unittest.main(verbosity=2)
    finally:
        T.cleanup()
