"""M1 item 8: the M0 review's SHOULDs and NOTEs, plain Python.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_item8_test.py

What each class checks (the wire desync and the argument fuzz are in m0_wire_test; the Blender files, run with
m1_run.py --blender, hold the rest: the material digests in m1_material_test, the environment of a real Blender
worker in m0_worker_test, the head-check parity, the raw directory and the spec checks in m1_worker_test):
  FixedRefusals   no worker log tail, traceback, path or exception text reaches the agent; the details stay in
                  backend.details with the reference the agent sees; a worker refusal marked agent-safe keeps its words
  HeadChecks      refresh_head's interocular (45-85 mm) and facing checks run in the authority at call time; all 1,200
                  v1 L2 faces pass them; a failing face is refused with a computed text and the call rolls back
  WorkerEnv       the worker's environment is an allow-list: keys and tokens never reach Blender
  RawDir          op_render writes only into the worker's own render directory; the backend reads only files from it
  SpecChecks      the worker type-checks part specs (NaN, 'nan', bool, unknown fields) and refuses an 'up' key of None
  InfraFaults     a renderer failure (GPU out of memory: "invalid argument") is a retryable infrastructure error: the
                  backend retries, then refuses with a fixed text and charges nothing
  NameKeyword     Episode.call and Driver.one take a primitive argument called `name`
  Digests         material_digest: link flags and the material block count; old descriptions digest as in M0
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m0_common import B, C, DG, S, Driver, FakeWorker, data_ok, face_authority, new_server, snapshot  # noqa: E402
# m0_common first: it sets the one-BLAS-thread variables before numpy loads (S55)
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402

import numpy as np  # noqa: E402
from m1_camera_common import planned_shot  # noqa: E402

import worker as WK  # noqa: E402

SECRET = '/data/secret_dir/worker.log: Traceback (most recent call last): KeyError token=abc123'


class LeakyWorker(FakeWorker):
    """A fake worker whose failures carry the things that must never reach the agent."""

    def __init__(self, fail_op, exc):
        super().__init__()
        self.fail_op, self.exc = fail_op, exc
        self.sock_dir = tempfile.mkdtemp(prefix='m1i8-')
        os.chmod(self.sock_dir, 0o700)
        raw = os.path.join(self.sock_dir, 'raw')
        WK.make_raw_dir(raw)
        self.hello = {'worker': 'fake', 'raw_dir': raw}
        self.files = []

    def call(self, op, /, blobs=(), timeout=None, **kw):
        self.calls.append((op, kw, [len(b) for b in blobs]))
        if op == self.fail_op:
            e = self.exc() if callable(self.exc) else self.exc
            if e is not None:
                raise e
        if op == 'materialize':
            return {'built': []}
        if op == 'render':
            out = []
            for v in kw['views']:
                p = os.path.join(kw['out_dir'], f'f{len(self.files)}.png')
                with open(p, 'wb') as f:
                    f.write(b'png')
                self.files.append(p)
                out.append({'path': p, 'size': [384, 512], 'shot': planned_shot(v)})    # P4: passes Q12's check
            return {'files': out}
        return super().call(op, blobs=blobs, timeout=timeout, **kw)

    def close(self):
        self.closed = True
        shutil.rmtree(self.sock_dir, ignore_errors=True)


def leaky_server(fail_op, exc, built=('face',)):
    w = LeakyWorker(fail_op, exc)
    s, b = new_server(worker=w, built=built)
    return s, b, w


def clean(text):
    """True if an agent-facing text holds none of the leaked pieces."""
    return all(x not in text for x in ('/data', 'secret', 'Traceback', 'token', 'abc123', 'worker.log'))


# what data_ok() checks (m0_common): the MetaHuman library and the face-control data
DATA_WHY = (f'needs the MetaHuman library and the face-control data: {B.MH_LIB}/face_model_presets.npz or '
            f'{B.E2_OUT}/controls_anchored.npz is missing (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')


@unittest.skipUnless(data_ok(), DATA_WHY)
class FixedRefusals(unittest.TestCase):
    def render_reply(self, s):
        d = Driver(s)
        d.cell([('face.start_from', {})])
        s.begin('render', client=d.tok)
        before = snapshot(s)
        r = s.handle('render', {'views': ['front'], 'tier': 'P1'}, client=d.tok)
        after = snapshot(s)
        s.end(True)
        return r, before, after

    def test_worker_failures_reach_the_agent_as_fixed_texts(self):
        for op, exc in (('materialize', B.WorkerRefused('materialize: ' + SECRET)),
                        ('materialize', B.WorkerError('materialize: ' + SECRET)),
                        ('render', B.WorkerRefused('render: ' + SECRET)),
                        ('render', B.WorkerError('render: the worker connection failed (log: ' + SECRET + ')'))):
            s, b, w = leaky_server(op, exc)
            try:
                r, before, after = self.render_reply(s)
                self.assertIn('error', r, (op, r))
                self.assertTrue(clean(r['error']), (op, r['error']))
                self.assertIn('(ref d', r['error'])
                self.assertEqual(before, after)                       # nothing charged, nothing changed
                ref = r['error'].split('(ref ')[1].split(')')[0]
                item = [i for i in b.details.items if i['ref'] == ref]
                self.assertEqual(len(item), 1, b.details.items)
                self.assertIn('secret_dir', item[0]['detail'])         # the details stay on the runner's side
            finally:
                b.close()

    def test_an_agent_safe_worker_refusal_keeps_its_words(self):
        s, b, w = leaky_server('materialize', B.WorkerRefused('materialize: env: ' + SECRET,
                                                              agent_text='the key light is inside the head'))
        try:
            r, _, _ = self.render_reply(s)
            self.assertIn('the key light is inside the head', r['error'])
            self.assertTrue(clean(r['error']), r['error'])
        finally:
            b.close()

    def test_a_face_evaluation_error_is_a_fixed_text(self):
        s, b = new_server()
        d = Driver(s)
        d.cell([('face.start_from', {})])
        real = b.face.evaluate

        def boom(fs):
            raise ValueError('cannot read ' + SECRET)
        b.face.evaluate = boom
        try:
            s.begin('cell', client=d.tok)
            before = snapshot(s)
            r = s.handle('face.adjust_nose_width', {'delta_mm': 1.0}, client=d.tok)
            self.assertEqual(snapshot(s), before)
            s.end(True)
        finally:
            b.face.evaluate = real
        self.assertIn('error', r)
        self.assertTrue(clean(r['error']), r['error'])
        self.assertIn('ValueError', r['error'])
        self.assertIn('secret_dir', b.details.items[-1]['detail'])

    def test_the_commit_time_note_is_fixed_too(self):
        import episode as EP
        ep = EP.Episode.__new__(EP.Episode)
        s, b, w = leaky_server('materialize', None, built=('face', 'env'))
        b.commit_checks = frozenset({'env'})
        ep.server, ep.backend, ep.worker, ep.closed = s, b, w, False
        ep._end = s.end
        s.end = ep.end
        ep.tok = s.attach('control')
        try:
            ep.begin('setup')
            ep.call('face.start_from')
            ep.end(True)
            w.exc = B.WorkerRefused('materialize: env: ' + SECRET)
            ep.begin('lights')
            self.assertIn('ok', ep.call('env.add_light', kind='window', power_w=50.0))
            e = ep.end(True)
            self.assertFalse(e['ok'])
            notes = [n for n in e['notes'] if 'undone at commit' in n]
            self.assertEqual(len(notes), 1, e['notes'])
            self.assertTrue(clean(notes[0]), notes[0])
        finally:
            b.close()

    def test_light_mirror_texts(self):
        b = B.BlenderBackend(worker=None, face=face_authority())
        with self.assertRaises(S.Refused) as cm:
            B.mirror_add_light({'kind': 'window', 'power_w': -1.0}, b)
        self.assertIn('power_w', str(cm.exception))                  # the agent's own argument, named
        self.assertNotIn('\n', str(cm.exception))
        with self.assertRaises(S.Refused) as cm:
            B.mirror_add_light({'kind': 'torch'}, b)                  # a KeyError: its words without the quotes
        self.assertTrue(str(cm.exception).startswith('env.add_light: light kind'), str(cm.exception))
        ed = B._env_draw()
        real = ed.check_light_args

        def typeerr(*a, **k):
            raise TypeError("'<' not supported between instances of 'str' and 'float' " + SECRET)
        ed.check_light_args = typeerr
        try:
            with self.assertRaises(S.Refused) as cm:
                B.mirror_add_light({'kind': 'window'}, b)
        finally:
            ed.check_light_args = real
        self.assertTrue(clean(str(cm.exception)), str(cm.exception))
        self.assertIn('ref d', str(cm.exception))

    def test_details_file_sink(self):
        d = tempfile.mkdtemp(prefix='m1i8d-')
        self.addCleanup(shutil.rmtree, d, True)
        p = os.path.join(d, 'details.jsonl')
        det = B.Details(path=p)
        ref = det.add('render', RuntimeError('x' * 5000), infra='gpu_oom')
        with open(p) as f:
            rows = [json.loads(ln) for ln in f]
        self.assertEqual([r['ref'] for r in rows], [ref])
        self.assertEqual(len(rows[0]['detail']), 4000)
        self.assertEqual(rows[0]['infra'], 'gpu_oom')


class AgentTexts(unittest.TestCase):
    """The items 8+1 review NOTE 2: FIT_PLACED_TEXT, which the agent reads, carries no planning words."""
    PLANNING = re.compile(r'\b(M[0-9]+b?|E[0-9]+|WP[0-9]+|items?|rulings?|reviews?|PREREG|SPEC|BUILD_PLAN|'
                          r'condition [0-9]+)\b', re.I)

    def test_fit_placed_text_has_no_planning_words(self):
        self.assertIsNone(self.PLANNING.search(B.FIT_PLACED_TEXT), B.FIT_PLACED_TEXT)
        self.assertTrue(B.FIT_PLACED_TEXT.startswith('face.fit_measured is not available yet on this face'))

    def test_the_pattern_catches_planning_words(self):
        for s in ('comes in M1b/E15', 'M1 item 3', 'ruling Q2', '(SPEC v3.4)', 'WP4 builds it'):
            self.assertIsNotNone(self.PLANNING.search(s), s)


class SessionBase(unittest.TestCase):
    """The items 8+1 review NOTE 4: a test process removes the empty session base it made (cgm0-*) at exit; a
    base it was given (the environment) or one that is not empty stays."""

    def child(self, code, env):
        prog = ('import os, sys\nsys.path.insert(0, sys.argv[1])\nimport m0_common\n' + code +
                'print(os.environ["CHARGEN_SESSION_BASE"])\n')
        r = subprocess.run([sys.executable, '-I', '-B', '-c', prog, os.path.dirname(os.path.abspath(__file__))],
                           capture_output=True, text=True, timeout=300, env=env)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        return r.stdout.strip().splitlines()[-1]

    def test_an_own_empty_base_is_removed(self):
        env = {k: v for k, v in os.environ.items() if k != 'CHARGEN_SESSION_BASE'}
        d = self.child('assert m0_common.OWN_SESSION_BASE == os.environ["CHARGEN_SESSION_BASE"]\n', env)
        self.assertTrue(os.path.basename(d).startswith('cgm0-'), d)
        self.assertFalse(os.path.exists(d), d)

    def test_a_given_base_or_a_non_empty_one_stays(self):
        given = tempfile.mkdtemp(prefix='cgm0t-')
        self.addCleanup(shutil.rmtree, given, True)
        d = self.child('assert m0_common.OWN_SESSION_BASE is None\n', dict(os.environ, CHARGEN_SESSION_BASE=given))
        self.assertEqual(d, given)
        self.assertTrue(os.path.isdir(given))
        env = {k: v for k, v in os.environ.items() if k != 'CHARGEN_SESSION_BASE'}
        d = self.child('open(os.path.join(os.environ["CHARGEN_SESSION_BASE"], "worker.log"), "w").close()\n', env)
        self.addCleanup(shutil.rmtree, d, True)
        self.assertTrue(os.path.isfile(os.path.join(d, 'worker.log')), d)


@unittest.skipUnless(data_ok(), DATA_WHY)
class HeadChecks(unittest.TestCase):
    def test_mesh_layout_matches_the_worker(self):
        self.assertEqual(list(B.MESH_COUNTS), WK.MESH_COUNTS)
        self.assertEqual(list(B.MESH_OFFS), WK.OFFS)
        self.assertEqual(WK.MESH_NAMES[B.EYE_L_MESH], 'eyeLeft_lod0_mesh')
        self.assertEqual(WK.MESH_NAMES[B.EYE_R_MESH], 'eyeRight_lod0_mesh')
        self.assertEqual(WK.MESH_NAMES[B.HEAD_MESH], 'head_lod0_mesh')

    def test_every_v1_l2_face_passes(self):
        fa = face_authority()
        import face_model as FM
        ids = sorted(os.listdir(os.path.join(B.MH_LIB, 'identities', 'L2')))
        ids = [i for i in ids if i.startswith('L2_')]
        self.assertEqual(len(ids), 1200)
        iods = []
        for i in ids:
            g = B.head_geometry(FM.rest_from_presets(fa.load('identity_v1', i).state, fa.model.M))
            self.assertEqual(g['problems'], [], i)
            iods.append(g['interocular_m'])
        print(f'\nv1 L2 interocular: {min(iods) * 1000:.2f}-{max(iods) * 1000:.2f} mm over {len(iods)} faces',
              flush=True)

    def test_a_broken_face_is_named(self):
        fa = face_authority()
        import face_model as FM
        rest = FM.rest_from_presets(fa.load('identity_v1', 'L2_0887').state, fa.model.M).copy()
        o = B.MESH_OFFS
        wide = rest.copy()
        wide[o[B.EYE_L_MESH]:o[B.EYE_L_MESH + 1], 0] += np.float32(3.0)     # 3 cm further apart
        g = B.head_geometry(wide)
        self.assertEqual(len(g['problems']), 1)
        self.assertIn('interocular distance would be', g['problems'][0])
        back = rest.copy()
        back[:, 2] *= np.float32(-1.0)                                      # the face turned to look backwards
        self.assertTrue(any('look forward' in p for p in B.head_geometry(back)['problems']))

    def test_refused_at_call_time_and_rolled_back(self):
        s, b = new_server()
        d = Driver(s)
        d.cell([('face.start_from', {})])
        real = B.head_geometry
        B.head_geometry = lambda rest: dict(real(rest), problems=['the interocular distance would be 99.0 mm '
                                                                  '(a head has 45-85 mm)'])
        try:
            b.face._cache.clear()
            s.begin('cell', client=d.tok)
            before = snapshot(s)
            r = s.handle('face.adjust_eye_width', {'delta_mm': 2.0}, client=d.tok)
            self.assertEqual(snapshot(s), before)
            s.end(True)
        finally:
            B.head_geometry = real
        self.assertEqual(r.get('error'), 'face: the interocular distance would be 99.0 mm (a head has 45-85 mm); '
                                         'the call changed nothing')


class WorkerEnv(unittest.TestCase):
    BASE = {'PATH': '/usr/bin', 'HOME': '/home/x', 'VAST_API_KEY': 'k', 'HF_TOKEN': 't', 'ANTHROPIC_API_KEY': 'a',
            'LD_PRELOAD': '/x.so', 'PYTHONPATH': '/venv', 'PYTHONSTARTUP': '/s.py', 'BLENDER_USER_RESOURCES': '/p',
            'LD_LIBRARY_PATH': '/usr/lib/wsl/lib', 'CHARGEN_LAPTOP': '1', 'MH_ENV_FROZEN': '/f',
            'OPENBLAS_NUM_THREADS': '1'}

    def test_allow_list(self):
        e = B.worker_environment(self.BASE, {'MY_EXTRA': '1'})
        self.assertEqual(sorted(e), sorted(['PATH', 'HOME', 'BLENDER_USER_RESOURCES', 'LD_LIBRARY_PATH',
                                            'MH_ENV_FROZEN', 'OPENBLAS_NUM_THREADS', 'MY_EXTRA',
                                            'NUMPY_MADVISE_HUGEPAGE']))
        self.assertEqual(e['NUMPY_MADVISE_HUGEPAGE'], '0')
        for k in ('VAST_API_KEY', 'HF_TOKEN', 'ANTHROPIC_API_KEY', 'LD_PRELOAD', 'PYTHONPATH', 'PYTHONSTARTUP'):
            self.assertNotIn(k, e)
        self.assertEqual(B.worker_environment({'NUMPY_MADVISE_HUGEPAGE': '1'})['NUMPY_MADVISE_HUGEPAGE'], '1')

    def test_start_passes_only_the_allow_list(self):
        seen = {}

        class Stop(Exception):
            pass

        def fake_popen(cmd, **kw):
            seen.update(kw.get('env') or {})
            raise Stop()
        real = subprocess.Popen
        old = dict(os.environ)
        os.environ.update({'VAST_API_KEY': 'k', 'HF_TOKEN': 't'})
        B.subprocess.Popen = fake_popen
        try:
            with self.assertRaises(Stop):
                B.WorkerClient.start(threads=2, blender='/bin/true', env={'MY_EXTRA': '1'}, timeout=1)
        finally:
            B.subprocess.Popen = real
            os.environ.clear()
            os.environ.update(old)
        self.assertTrue(seen)
        self.assertNotIn('VAST_API_KEY', seen)
        self.assertNotIn('HF_TOKEN', seen)
        self.assertEqual(seen.get('MY_EXTRA'), '1')
        self.assertEqual(set(seen) - set(B.WORKER_ENV) - {'MY_EXTRA'}, set())


def private_dir():
    d = tempfile.mkdtemp(prefix='m1i8r-')
    os.chmod(d, 0o700)
    return d


class RawDir(unittest.TestCase):
    def worker(self):
        sd = private_dir()
        self.addCleanup(shutil.rmtree, sd, True)
        raw = WK.make_raw_dir(os.path.join(sd, 'raw'))
        w = WK.Worker({'device': 'CPU', 'lib': '/nonexistent', 'out': sd, 'raw': raw})
        w.episode = w.served = 'e'
        for p in C.M0_PARTS:
            w.cache.commit(p, 'k' * 64)
        return w, sd, raw

    def test_op_render_writes_only_to_its_own_directory(self):
        w, sd, raw = self.worker()
        other = private_dir()
        self.addCleanup(shutil.rmtree, other, True)
        for bad in (other, sd, os.path.join(raw, '..'), raw + '_x', 7, ''):
            with self.assertRaises(WK.Refusal, msg=bad) as cm:
                w.op_render([], tier='P0', views=['front'], out_dir=bad)
            self.assertIn('own render directory', str(cm.exception))
        for ok in (raw, None, os.path.join(raw, '.')):                 # passes the check; plain Python has no bpy
            with self.assertRaises(ImportError):
                w.op_render([], tier='P0', views=['front'], out_dir=ok)

    def test_a_worker_without_its_directory_never_renders(self):
        w, sd, raw = self.worker()
        w.opts.pop('raw')
        with self.assertRaises(WK.Refusal) as cm:
            w.op_render([], tier='P0', views=['front'], out_dir=None)
        self.assertIn('no render directory', str(cm.exception))

    def test_make_raw_dir_is_private(self):
        sd = private_dir()
        self.addCleanup(shutil.rmtree, sd, True)
        p = WK.make_raw_dir(os.path.join(sd, 'raw'))
        self.assertTrue(B.wire.private_dir_ok(p))
        with self.assertRaises(FileExistsError):
            WK.make_raw_dir(p)                                         # never an existing directory
        os.chmod(sd, 0o755)
        with self.assertRaises(SystemExit):
            WK.make_raw_dir(os.path.join(sd, 'raw2'))                  # not inside a private session directory
        os.chmod(sd, 0o700)

    @unittest.skipUnless(data_ok(), DATA_WHY)
    def test_backend_accepts_only_the_worker_s_own_directory_and_files(self):
        s, b, w = leaky_server(None, None)
        try:
            self.assertEqual(b.raw_dir(), w.hello['raw_dir'])
            w.hello = dict(w.hello, raw_dir=private_dir())                 # not inside the worker's session directory
            self.addCleanup(shutil.rmtree, w.hello['raw_dir'], True)
            with self.assertRaises(S.Refused):
                b.raw_dir()
        finally:
            b.close()
        s, b, w = leaky_server(None, None)
        outside = private_dir()
        self.addCleanup(shutil.rmtree, outside, True)
        real = w.call

        def elsewhere(op, /, blobs=(), timeout=None, **kw):
            if op == 'render':
                kw = dict(kw, out_dir=outside)
            return real(op, blobs=blobs, timeout=timeout, **kw)
        w.call = elsewhere
        try:
            d = Driver(s)
            d.cell([('face.start_from', {})])
            r, _ = d.cell([('render', {'views': ['front'], 'tier': 'P0'})])
            self.assertIn('error', r[0])
            self.assertIn('the scene worker failed', r[0]['error'])
            self.assertTrue(clean(r[0]['error']))
        finally:
            b.close()


@unittest.skipUnless(data_ok(), DATA_WHY)
class SpecChecks(unittest.TestCase):
    def specs(self, **over):
        s, b = new_server()
        Driver(s).cell([('face.start_from', {})])
        b.update_face()
        sp = b.specs()
        for part, fields in over.items():
            sp[part] = dict(sp[part], **fields)
        return C.with_keys(sp), b

    def test_good_specs_pass(self):
        order, b = self.specs()
        self.assertIsNone(WK.spec_problems(order, C.PartCache()))
        order, b = self.specs(face={'rest_sha256': None})
        self.assertIsNone(WK.spec_problems(order, C.PartCache()))

    def test_bad_values_are_refused(self):
        for part, fields, want in (
                ('env', {'az_offset_deg': float('nan')}, 'az_offset_deg'), ('env', {'az_offset_deg': 'nan'}, 'az_off'),
                ('env', {'az_offset_deg': True}, 'az_offset'), ('env', {'az_offset_deg': 1e9}, 'az_offset'),
                ('env', {'rig': 'hdri'}, 'rig'), ('camera', {'framing': 'match:ref1'}, 'framing'),
                ('face', {'rest_sha256': 'x' * 64}, 'rest_sha256'), ('face', {'rest_sha256': 'AB' * 32}, 'rest_sha'),
                ('face', {'template': ''}, 'template'), ('env', {'colour': 1}, 'unknown spec fields')):
            try:
                order, b = self.specs(**{part: fields})
            except ValueError:                                     # canonical JSON refuses NaN before any worker
                self.assertTrue(isinstance(fields.get('az_offset_deg'), float))
                order = [(p, dict(s, **(fields if p == part else {}))) for p, s in self.specs()[0]]
            bad = WK.spec_problems(order, C.PartCache())
            self.assertIsNotNone(bad, (part, fields))
            self.assertIn(want, bad)
        order, b = self.specs()
        order = [(p, {k: v for k, v in s.items() if k != 'rig'}) for p, s in order]
        self.assertIn('rig', WK.spec_problems(order, C.PartCache()))

    def test_upstream_key_none_and_mismatch(self):
        order, b = self.specs()
        sp = {p: {k: v for k, v in s.items() if k not in ('part', 'up', 'key')} for p, s in order}
        no_face = C.with_keys({'env': sp['env'], 'camera': sp['camera']})
        self.assertIn('needs part face', WK.spec_problems(no_face, C.PartCache()))
        pc = C.PartCache()
        pc.commit('face', dict(order)['face']['key'])
        held = [(p, dict(s, up={'face': pc.key('face')})) for p, s in no_face]
        held = [(p, dict(s, key=C.spec_key(s))) for p, s in held]
        self.assertIsNone(WK.spec_problems(held, pc))                # the face this worker holds: fine
        pc2 = C.PartCache()
        pc2.commit('face', 'f' * 64)
        self.assertIn('another face', WK.spec_problems(held, pc2))
        tampered = [(p, dict(s, up={'face': 'e' * 64})) if p == 'env' else (p, s) for p, s in order]
        self.assertIn('another face', WK.spec_problems(tampered, C.PartCache()))
        wrong_up = [(p, dict(s, up={})) if p == 'camera' else (p, s) for p, s in order]
        self.assertIn('upstream keys must name', WK.spec_problems(wrong_up, C.PartCache()))


@unittest.skipUnless(data_ok(), DATA_WHY)
class InfraFaults(unittest.TestCase):
    def setUp(self):
        self.wait = B.RETRY_WAIT_S
        B.RETRY_WAIT_S = (0.0, 0.0)

    def tearDown(self):
        B.RETRY_WAIT_S = self.wait

    def test_worker_classifies_renderer_failures(self):
        self.assertEqual(WK.InfraFault('render', RuntimeError('Error: invalid argument\nError: invalid argument\n'))
                         .kind, 'gpu_oom')                         # the M0 memlog's words for GPU out of memory
        self.assertEqual(WK.InfraFault('render', RuntimeError('CUDA error: out of memory in cuMemAlloc')).kind,
                         'gpu_oom')
        self.assertEqual(WK.InfraFault('render', RuntimeError('Error: cannot write file')).kind, 'render_failed')
        self.assertEqual(WK.InfraFault('render', RuntimeError('Error: System is out of GPU memory')).kind,
                         'gpu_oom')                                  # 30 Nov: Blender 5's words (the fa1 box)

    def test_the_worker_loop_replies_retryable_and_the_client_raises_infra(self):
        from m0_wire_test import Loop
        real = WK.Worker.op_render

        def oom(self, blobs, **kw):
            raise WK.InfraFault('render', RuntimeError('Error: invalid argument'))
        WK.Worker.op_render = oom
        try:
            L = Loop('worker')
            wc = B.WorkerClient(L.conn)
            wc.call('begin', episode='infra')
            with self.assertRaises(B.WorkerInfraError) as cm:
                wc.call('render', tier='P0', views=['front'])
            self.assertEqual((cm.exception.kind, cm.exception.retryable), ('gpu_oom', True))
            self.assertIn('invalid argument', cm.exception.detail)
            self.assertNotIn('invalid argument', str(cm.exception))   # the client's message is fixed; detail apart
            self.assertEqual(wc.call('hello')['episode'], 'infra')     # the worker serves on
            L.conn.send({'op': 'close', 'id': 99})
            L.conn.recv(timeout=10)
            self.assertTrue(L.finish())
        finally:
            WK.Worker.op_render = real

    def test_backend_retries_then_succeeds(self):
        n = {'k': 0}

        def flaky():
            n['k'] += 1
            return B.WorkerInfraError('render: infrastructure fault (gpu_oom)', kind='gpu_oom', detail=SECRET) \
                if n['k'] <= 2 else None
        s, b, w = leaky_server('render', flaky)
        try:
            d = Driver(s)
            d.cell([('face.start_from', {})])
            r, e = d.cell([('render', {'views': ['front'], 'tier': 'P1'})])
            self.assertIn('ok', r[0], r[0])
            self.assertEqual(len(b.infra_faults), 2)
            self.assertEqual([f['attempt'] for f in b.infra_faults], [0, 1])
            self.assertEqual(s._used_q, 4)                              # one P1, charged once
        finally:
            b.close()

    def black_server(self, black_calls):
        """A server whose fake worker writes a real PNG per view: all black on the render calls in black_calls
        (1-based), else a grey picture."""
        from PIL import Image
        n = {'k': 0}
        s, b, w = leaky_server('render', None)
        real = w.call

        def call(op, /, blobs=(), timeout=None, **kw):
            out = real(op, blobs=blobs, timeout=timeout, **kw)
            if op == 'render':
                n['k'] += 1
                for f in out['files']:
                    Image.new('RGB', (8, 8), (0, 0, 0) if n['k'] in black_calls else (90, 80, 70)).save(f['path'],
                                                                                                       'PNG')
            return out
        w.call = call
        return s, b, w

    def test_an_all_black_frame_is_retried_then_recovers(self):
        """30 Nov (fa1): an all-black frame is an infrastructure fault (black_frame), retried like gpu_oom; a
        retry that renders a picture recovers."""
        s, b, w = self.black_server({1})
        try:
            d = Driver(s)
            d.cell([('face.start_from', {})])
            r, e = d.cell([('render', {'views': ['front'], 'tier': 'P1'})])
            self.assertIn('ok', r[0], r[0])
            self.assertEqual([(f['kind'], f['attempt']) for f in b.infra_faults], [('black_frame', 0)])
            self.assertEqual(s._used_q, 4)
        finally:
            b.close()

    def test_all_black_frames_every_time_are_refused_as_infra(self):
        s, b, w = self.black_server({1, 2, 3})
        try:
            d = Driver(s)
            d.cell([('face.start_from', {})])
            s.begin('r', client=d.tok)
            r = s.handle('render', {'views': ['front'], 'tier': 'P1'}, client=d.tok)
            s.end(True)
            self.assertIn('infrastructure fault (black_frame) 3 times', r['error'])
            self.assertEqual([f['kind'] for f in b.infra_faults], ['black_frame'] * (B.RENDER_RETRIES + 1))
            self.assertEqual(s._used_q, 0)
        finally:
            b.close()

    def test_black_frames_judges_only_decoded_images_in_the_render_folder(self):
        from PIL import Image
        raw = tempfile.mkdtemp(prefix='m1i8-black-')
        other = tempfile.mkdtemp(prefix='m1i8-other-')
        try:
            paths = {}
            for name, where, px in (('black', raw, (0, 0, 0)), ('dim', raw, (0, 0, 1)), ('out', other, (0, 0, 0))):
                paths[name] = os.path.join(where, name + '.png')
                Image.new('RGB', (4, 4), px).save(paths[name], 'PNG')
            paths['junk'] = os.path.join(raw, 'junk.png')
            with open(paths['junk'], 'wb') as f:
                f.write(b'png')
            out = {'files': [{'path': paths[k]} for k in ('black', 'dim', 'out', 'junk')]}
            self.assertEqual(B.black_frames(out, raw), ['black.png'])
            self.assertEqual(B.black_frames({'files': None}, raw), [])
        finally:
            shutil.rmtree(raw, ignore_errors=True)
            shutil.rmtree(other, ignore_errors=True)

    def test_backend_refuses_after_the_retries_and_charges_nothing(self):
        s, b, w = leaky_server('render', lambda: B.WorkerInfraError('render: infrastructure fault (gpu_oom)',
                                                                     kind='gpu_oom', detail=SECRET))
        try:
            d = Driver(s)
            d.cell([('face.start_from', {})])
            s.begin('r', client=d.tok)
            before = snapshot(s)
            r = s.handle('render', {'views': ['front'], 'tier': 'P2'}, client=d.tok)
            self.assertEqual(snapshot(s), before)
            s.end(True)
            self.assertIn('infrastructure fault (gpu_oom) 3 times', r['error'])
            self.assertIn('nothing was charged', r['error'])
            self.assertTrue(clean(r['error']), r['error'])
            self.assertEqual(len([c for c in w.calls if c[0] == 'render']), B.RENDER_RETRIES + 1)
            self.assertEqual(s._used_q, 0)
        finally:
            b.close()


@unittest.skipUnless(data_ok(), DATA_WHY)
class NameKeyword(unittest.TestCase):
    def test_episode_call_and_driver_take_a_name_argument(self):
        import episode as EP
        ep = EP.Episode.__new__(EP.Episode)
        s, b = new_server(worker=FakeWorker(), built=('face', 'env'))
        ep.server, ep.backend, ep.closed = s, b, False
        ep.tok = s.attach('control')
        ep._end = s.end
        ep.begin('names')
        for n, kw in (('env.add_light', {'name': 'key', 'kind': 'window', 'power_w': 50.0}),
                      ('env.remove_light', {'name': 'key'}), ('top.set_colour', {'name': 'navy'}),
                      ('expr.set_preset', {'name': 'smile_mild'}), ('expr.set_control', {'name': 'jaw_open'})):
            r = ep.call(n, **kw)                                       # no TypeError: name is positional-only
            self.assertIsInstance(r, dict, n)
        ep._end(True)
        r = Driver(s).one('env.remove_light', name='nope')
        self.assertIn('error', r)


class Digests(unittest.TestCase):
    N1 = {'type': 'ShaderNodeBsdfPrincipled', 'label': '', 'inputs': {'0:Base Color': [0.5, 0.5, 0.5, 1.0]},
          'props': {'distribution': 'MULTI_GGX'}}
    N2 = {'type': 'ShaderNodeOutputMaterial', 'label': '', 'inputs': {}, 'props': {'target': 'ALL'}}

    def m0_digest(self, desc):
        """M0's material_digest, verbatim: a description without flags and material block must digest the same."""
        nodes = desc.get('nodes', [])
        keyed = [(json.dumps(DG._clean([n.get('type'), n.get('label', ''), n.get('inputs', {}), n.get('props', {})]),
                             sort_keys=True), i) for i, n in enumerate(nodes)]
        keyed.sort()
        new_of = {old: k for k, (_, old) in enumerate(keyed)}
        links = sorted([new_of[a], DG._SUFFIX.sub('', str(sa)), new_of[b], DG._SUFFIX.sub('', str(sb))]
                       for a, sa, b, sb in desc.get('links', []))
        body = json.dumps({'nodes': [k for k, _ in keyed], 'links': links}, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(body.encode()).hexdigest()

    def test_m0_descriptions_digest_as_before(self):
        d = {'nodes': [self.N1, self.N2], 'links': [[0, 'BSDF', 1, 'Surface']]}
        self.assertEqual(DG.material_digest(d), self.m0_digest(d))

    def test_link_flags_and_material_block_count(self):
        d = {'nodes': [self.N1, self.N2], 'links': [[0, 'BSDF', 1, 'Surface']]}
        muted = {'nodes': [self.N1, self.N2], 'links': [[0, 'BSDF', 1, 'Surface', 'muted']]}
        self.assertNotEqual(DG.material_digest(d), DG.material_digest(muted))
        m1 = dict(d, material={'displacement_method': 'BUMP'})
        m2 = dict(d, material={'displacement_method': 'BOTH'})
        self.assertNotEqual(DG.material_digest(m1), DG.material_digest(m2))
        self.assertNotEqual(DG.material_digest(m1), DG.material_digest(d))
        swapped = {'nodes': [self.N2, self.N1], 'links': [[1, 'BSDF', 0, 'Surface', 'muted']]}
        self.assertEqual(DG.material_digest(muted), DG.material_digest(swapped))


if __name__ == '__main__':
    unittest.main()
