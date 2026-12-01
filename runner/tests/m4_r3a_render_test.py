"""P26a: R3a's generator render driver (runner/r3a_render.py), the parts that need no Blender, 16 Nov 2026.

  EnvMap      the provisional env map (r3a_target.env_rows, wrapped): each env_draw tool to its server primitive;
              every argument sent is one of api.json's arguments of that primitive (so the server never sees a
              name it does not take); colour_model, rgb and camera.exposure are not sent; any other tool
              refuses (a RenderError). Also run over the 20 checkpoint records when they are on D: (their call
              names and counts; no id is printed).
  Shots       the four camera slot calls in order; any other slot set refuses.
  Hook        the R-1 hook BLOCKS a label open (PermissionError before the file is created or read) and counts it;
              a PathLike path is seen too (os.fspath).
  Scrub       a Session scrubs every HDRI id it sent from a refused call, a cell that did not commit, a commit-time
              undo and a render that returned no image (stand-in server; part 3 review NIT).
  Template    the S3 switch (part 3b): --template is mh:<character folder> or none (topo); the mh template builds
              skin and eyes too; production refs refuse until S3_LIFTED, and then on the topo template still; a
              Session (stand-in backend modules) hands BlenderBackend the mh template and its parts, or the topo
              template on the pooled mean.
  Strip       keep_image stores pngstrip.strip(raw) (part 3b): the stored bytes are strip's output for the
              worker's render (its text chunk dropped, its IDATs joined and re-deflated), the returned sha256 is
              theirs, strip is idempotent on them; the same render again passes (written once), another refuses, and a
              render strip refuses raises before anything is written; pngstrip is the server's module file.
  Refusals    run() refuses before any session (render_target is replaced by a failing stand-in): a run without
              --smoke (S3: the topo template builds no skin or eyes), a stopped draw, a draw with no clean
              reachability count, a stop marker, a target.json that is not the manifest's, no person selected, an
              --out that holds renders.jsonl or screen_manifest.json (written once).
The Blender path (Session, renders) is the slot3 smoke's evidence, not this file's.

    cd procedural-heads && RUNNER_TEST_TMP=... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_render_test.py
"""
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
import zlib

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
_base = os.environ.get('RUNNER_TEST_TMP')
if _base:
    os.makedirs(_base, exist_ok=True)
TMP = os.path.realpath(tempfile.mkdtemp(prefix='p26a_render_', dir=_base or None))
assert not (TMP + os.sep).startswith(os.path.realpath(ROOT) + os.sep)
sys.path.insert(0, os.path.join(ROOT, 'runner'))
import r3a_render as R  # noqa: E402

sys.path.pop(0)
if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import needs_file  # noqa: E402
CHECKPOINT = '/data/chargen_data/agent_tmp/p26a/checkpoint_r3a_dev'


def api_args():
    with open(os.path.join(ROOT, 'design', 'primitives', 'api.json')) as f:
        api = json.load(f)
    out = {}

    def walk(o):
        if isinstance(o, dict):
            n = o.get('name')
            if isinstance(n, str) and isinstance(o.get('args'), list) and '.' in n:
                out[n] = {a.get('name') for a in o['args'] if isinstance(a, dict)}
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(api)
    return out


RECORD = {'calls': [
    {'tool': 'env.lights_clear', 'args': {}},
    {'tool': 'env.hdri', 'args': {'hdri_id': 'some_id', 'md5': 'f' * 32, 'rotation_deg': 30.0, 'strength': 1.2}},
    {'tool': 'env.light', 'args': {'kind': 'softbox', 'azimuth_deg': 20.0, 'elevation_deg': 15.0, 'distance_m': 1.5,
                                   'size_m': 0.6, 'power_w': 80.0, 'colour_k': 5600.0, 'reference_k': 6500.0,
                                   'name': 'key', 'colour_model': 'bradford', 'rgb': [1.0, 0.9, 0.8]}},
    {'tool': 'env.world_grey', 'args': {'level': 0.35, 'rgb': [0.5, 0.5, 0.52]}},
    {'tool': 'camera.white_balance', 'args': {'kelvin': 6200.0, 'reference_k': 6500.0, 'tint_offset': 1.0}},
    {'tool': 'camera.exposure', 'args': {'mode': 'card', 'eps_ev': 0.1}}]}


class EnvMap(unittest.TestCase):
    def test_map(self):
        got = R.env_calls(RECORD)
        self.assertEqual([n for n, _ in got], ['env.clear_lights', 'env.set_hdri', 'env.add_light',
                                               'env.set_grey_world', 'camera.set_white_balance'])
        self.assertEqual(got[1][1], {'hdri_id': 'some_id', 'rotation_deg': 30.0, 'strength': 1.2})   # no md5
        self.assertNotIn('colour_model', got[2][1])
        self.assertNotIn('rgb', got[2][1])
        self.assertEqual(got[2][1]['colour_k'], 5600.0)
        self.assertEqual(got[4][1], {'kelvin': 6200.0, 'tint_offset': 1.0})                  # no reference_k

    def test_none_is_the_default(self):
        # the pilot's untinted rigs (colour_k None, rgb white) and a grey world's white balance (kelvin None)
        rec = {'calls': [
            {'tool': 'env.light', 'args': {'kind': 'softbox', 'power_w': 17.1, 'colour_k': None, 'reference_k': None,
                                           'rgb': [1.0, 1.0, 1.0], 'colour_model': 'bradford', 'name': 'rig_key'}},
            {'tool': 'env.light', 'args': {'kind': 'lamp', 'power_w': 5.0, 'colour_k': None, 'reference_k': None,
                                           'rgb': [1.0, 0.5, 0.25], 'colour_model': 'bradford'}},
            {'tool': 'camera.white_balance', 'args': {'kelvin': None, 'reference_k': None, 'tint_offset': 0.0}}]}
        got = R.env_calls(rec)
        self.assertEqual(got[0], ('env.add_light', {'kind': 'softbox', 'power_w': 17.1, 'name': 'rig_key'}))
        self.assertEqual(got[1], ('env.add_light', {'kind': 'lamp', 'power_w': 5.0, 'gel_rgb': [1.0, 0.5, 0.25]}))
        self.assertEqual(got[2], ('camera.set_white_balance', {'tint_offset': 0.0}))
        api = api_args()
        for n, kw in got:
            self.assertLessEqual(set(kw), api[n], n)

    def test_args_are_the_api_s(self):
        api = api_args()
        for n, kw in R.env_calls(RECORD):
            self.assertIn(n, api)
            self.assertLessEqual(set(kw), api[n], n)

    def test_unknown_tool_refused(self):
        for tool in ('env.hdri_v2', 'camera.set_view', None):
            try:
                R.env_calls({'calls': [{'tool': tool, 'args': {}}]})
            except Exception as e:                    # noqa: BLE001 - the type is the assertion (a RenderError)
                self.assertIsInstance(e, R.RenderError)
                self.assertIn('has no server primitive', str(e))
            else:
                self.fail(f'{tool}: not refused')

    @needs_file(CHECKPOINT, 'the 20 target records of a development draw (a private data folder)')
    def test_checkpoint_records(self):
        api, n, names = api_args(), 0, set()
        for d in sorted(os.listdir(CHECKPOINT)):
            p = os.path.join(CHECKPOINT, d, 'target.json')
            if not os.path.exists(p):
                continue
            with open(p, 'rb') as f:
                t = json.loads(f.read())
            for name, kw in R.env_calls(t['env']['record']):
                self.assertLessEqual(set(kw), api[name], name)
                names.add(name)
            for sh in t['shots']:
                for name, kw in R.shot_calls(sh):
                    self.assertLessEqual(set(kw), api[name], name)
            n += 1
        self.assertEqual(n, 20)
        self.assertIn('env.set_hdri', names)
        self.assertIn('env.set_grey_world', names)


class Shots(unittest.TestCase):
    SLOTS = {'camera.set_view': {'yaw_deg': 10.0, 'pitch_deg': 2.0, 'roll_deg': 0.0},
             'camera.set_lens': {'focal_mm': 85.0}, 'camera.set_aperture': {'fstop': 4.0, 'dof': True},
             'camera.set_framing': {'face_frac': 0.5, 'face_y': 0.5, 'offset_x': 0.0}}

    def test_order(self):
        got = R.shot_calls({'ref': 'ref1', 'slots': self.SLOTS})
        self.assertEqual([n for n, _ in got], ['camera.set_view', 'camera.set_lens', 'camera.set_aperture',
                                               'camera.set_framing'])

    def test_other_slots_refused(self):
        for slots in ({k: v for k, v in self.SLOTS.items() if k != 'camera.set_lens'},
                      dict(self.SLOTS, **{'camera.set_ev_offset': {'ev': 0.5}})):
            try:
                R.shot_calls({'ref': 'ref1', 'slots': slots})
            except Exception as e:                    # noqa: BLE001 - the type is the assertion (a RenderError)
                self.assertIsInstance(e, R.RenderError)
                self.assertIn('not the four camera calls', str(e))
            else:
                self.fail('not refused')


class Hook(unittest.TestCase):
    def test_label_kind(self):
        self.assertEqual(R.label_kind('/x/presets_meta.json'), 'presets_meta')
        self.assertEqual(R.label_kind('/x/u9_labels/a.json'), 'u9_labels')
        self.assertEqual(R.label_kind('/lib/identities/PR/PR01/state.json'), '/identities/PR')
        self.assertEqual(R.label_kind('/lib/identities/L2/L2_1048/state.json'), 'library_state')
        self.assertIsNone(R.label_kind('/lib/identities/topology_lod0.npz'))
        self.assertIsNone(R.label_kind('/out/dev30600/state.json'))

    def test_blocks_before_the_open(self):
        R.install_hook()
        d = tempfile.mkdtemp(prefix='hook_', dir=TMP)
        p = os.path.join(d, 'presets_meta_probe.json')
        n0 = len(R.BLOCKED)
        with self.assertRaises(PermissionError):
            with open(p, 'w') as f:
                f.write('x')
        self.assertFalse(os.path.exists(p))                    # blocked before the file was created
        self.assertEqual(R.BLOCKED[n0:], ['presets_meta'])
        import pathlib
        q = pathlib.Path(d, 'u9_labels_probe.json')
        import io
        with self.assertRaises(PermissionError):
            io.FileIO(q, 'w')            # FileIO audits the PathLike itself (open() and os.open pass a str)
        self.assertFalse(q.exists())
        self.assertEqual(R.BLOCKED[n0:], ['presets_meta', 'u9_labels'])
        self.assertIsNone(R.open_path((3, 'r', 0)))                             # a file descriptor: no path
        ok = os.path.join(d, 'plain.json')
        with open(ok, 'w') as f:
            f.write('{}')
        self.assertEqual(R.BLOCKED[n0:], ['presets_meta', 'u9_labels'])


class Template(unittest.TestCase):
    MH = 'mh:/data/chars/c01/'

    def lifted(self, flag):
        self.addCleanup(setattr, R, 'S3_LIFTED', R.S3_LIFTED)
        R.S3_LIFTED = flag

    def refuses(self, want, fn, *a, **kw):
        try:
            fn(*a, **kw)
        except Exception as e:                    # noqa: BLE001 - the type is the assertion (a RenderError)
            self.assertIsInstance(e, R.RenderError)
            self.assertIn(want, str(e))
        else:
            self.fail('not refused')

    def test_spec_and_parts(self):
        self.assertEqual(R.template_spec(None), ('topo', None))
        self.assertEqual(R.template_spec(self.MH), ('mh', '/data/chars/c01/'))
        for bad in ('topo:r3a_pool_mean', 'mh:', 'mh:/', 'mh', 5, b'mh:/x', ''):
            self.refuses('--template is mh:<character folder>', R.template_spec, bad)
            self.refuses('--template is mh:<character folder>', R.check_production, True, bad)
        self.assertEqual(R.built_for(None), ('face', 'env'))
        self.assertEqual(R.built_for(self.MH), ('face', 'env', 'skin', 'eyes', 'hair'))     # hair (with the brows)

    def test_production_behind_the_refusal(self):
        self.assertIs(R.S3_LIFTED, True)                               # lifted: P3 and P6b on main, the mh smoke passed
        R.check_production(False, self.MH)                             # the lift: the mh template renders production
        for t in (None, self.MH):
            R.check_production(True, t)                                # a smoke renders on either template
        for flag in (False, None, 1):                                  # the topo template stays a smoke only
            self.refuses('production refs (no --smoke) are refused', R.check_production, flag, None)
        self.lifted(False)                                             # the switch itself, unlifted: smoke only
        for t in (None, self.MH):
            R.check_production(True, t)
            for flag in (False, None, 1):
                self.refuses('production refs (no --smoke) are refused', R.check_production, flag, t)
        self.lifted(1)                                                 # only True lifts it
        self.refuses('production refs (no --smoke) are refused', R.check_production, False, self.MH)

    def session(self, template, **session_kw):
        """A Session on stand-in backend modules: the BlenderBackend arguments it passed."""
        made = {}

        class Worker:
            def call(self, *a, **kw):
                return {}

            def close(self):
                pass

        class Backend:
            def __init__(self, **kw):
                made.update(kw)

            def self_test(self):
                return []

            def load_template(self):
                return {}

            def bind(self, server):
                pass

            def close(self):
                pass

        class Server:
            def __init__(self, backend, budget):
                pass

            def attach(self, role):
                return 'tok'
        B = type(sys)('fake_backend')
        B.pin_problems, B.MH_LIB, B.BlenderBackend = (lambda: []), '/lib', Backend
        B.WorkerClient = type('WC', (), {'start': staticmethod(lambda **kw: Worker())})
        S = type(sys)('fake_server')
        S.Server = Server
        F = type(sys)('fake_faces')
        F.POOL_MEAN_FACE, F.LIBRARY_NAME = 'r3a_pool_mean', 'identity_v21'
        F.authority_class = lambda: (lambda faces, screening, r3a_pool=None, **kw:
                                     ('authority', screening, r3a_pool) + ((kw,) if kw else ()))
        self.addCleanup(setattr, R, '_imports', R._imports)
        R._imports = lambda: (B, S, F)
        s = R.Session({}, 'test', device='CPU', template=template, **session_kw)
        return s, made

    def test_session_templates(self):
        s, made = self.session(self.MH)
        self.assertEqual(made['template'], {'kind': 'mh', 'char': '/data/chars/c01/', 'id': 'mh:c01'})
        self.assertEqual((made['built'], s.built), (('face', 'env', 'skin', 'eyes', 'hair'),) * 2)
        self.assertEqual(made['mode'], 'generator')
        self.assertEqual(s.fa, ('authority', True, None))             # S1 enabler: no pool unless one is given
        cand = ('dev30000', 1, 0, 'a' * 64)                             # S2: a start candidate, passed when given
        s, _made = self.session(self.MH, r3a_start_person=cand)
        self.assertEqual(s.fa, ('authority', True, None, {'r3a_start_person': cand}))
        s, made = self.session(None)
        self.assertEqual(made['template'], {'kind': 'topo', 'face': 'r3a_pool_mean', 'library': 'identity_v21',
                                            'id': 'topo:r3a_pool_mean'})
        self.assertEqual((made['built'], s.built), (('face', 'env'),) * 2)


class SelfTest(unittest.TestCase):
    """The smoke-only allowance: refused without the flag, and only the one known problem with it."""

    def test_zero_problems_pass(self):
        self.assertFalse(R.check_self_test([]))
        self.assertFalse(R.check_self_test([], smoke=True))

    def test_known_problem_refused_outside_the_smoke(self):
        for flag in (False, None, 1, 'yes'):
            with self.assertRaises(R.RenderError):
                R.check_self_test([R.KNOWN_SELF_TEST], smoke=flag)
        self.assertTrue(R.check_self_test([R.KNOWN_SELF_TEST], smoke=True))

    def test_other_problems_refused_in_the_smoke(self):
        old = 'face guard / fit prior: PermissionError: blocked label open (presets_meta)'   # ffd206e's: gone
        for probs in (['face library identity_v21: OSError: x'], [R.KNOWN_SELF_TEST, 'camera: no registration'],
                      [R.KNOWN_SELF_TEST.replace('pooled mean', 'v1 start')], [old]):
            with self.assertRaises(R.RenderError):
                R.check_self_test(probs, smoke=True)

    def test_known_is_the_refused_start(self):
        sys.path.insert(0, os.path.join(ROOT, 'runner'))
        try:
            import r3a_faces as F
        finally:
            sys.path.pop(0)
        self.assertEqual(R.KNOWN_SELF_TEST, 'face start: FaceLibraryError: ' + F.NO_START_TEXT[:200])

    def test_session_and_cli_default_off(self):
        import inspect
        self.assertIs(inspect.signature(R.Session.__init__).parameters['smoke'].default, False)
        self.assertIs(inspect.signature(R.run).parameters['smoke'].default, False)
        src = inspect.getsource(R.main)
        self.assertIn("'--smoke', action='store_true'", src)


class EnvCell(unittest.TestCase):
    """The smoke-only HDRI fallback, on a stand-in session; and the scrub."""

    class Fake:
        def __init__(self, refuse):
            self.refuse, self.cells = refuse, []

        def cell(self, label, calls):
            self.cells.append([n for n, _ in calls])
            for n, kw in calls:
                if n in self.refuse:
                    raise R.RenderError(R.scrub(f'{label}: {n} refused: {n}: hdri_id={kw.get("hdri_id")!r} '
                                                f'{self.refuse[n]}', calls))

    CALLS = [('env.clear_lights', {}), ('env.set_hdri', {'hdri_id': 'secret_place', 'rotation_deg': 0.0}),
             ('env.add_light', {'kind': 'softbox'})]

    def test_built(self):
        f = self.Fake({})
        self.assertEqual(R.env_cell(f, 'x env', self.CALLS, smoke=False), 'built')

    def test_catalogue_refusal_outside_the_smoke(self):
        f = self.Fake({'env.set_hdri': 'is not in the catalogue (find lists names)'})
        for flag in (False, None, 1):
            with self.assertRaises(R.RenderError) as cm:
                R.env_cell(f, 'x env', self.CALLS, smoke=flag)
            self.assertNotIn('secret_place', str(cm.exception))        # scrubbed
            self.assertIn('<hdri id>', str(cm.exception))

    def test_smoke_fallback(self):
        f = self.Fake({'env.set_hdri': 'is not in the catalogue (find lists names)'})
        got = R.env_cell(f, 'x env', self.CALLS, smoke=True)
        self.assertIn('without env.set_hdri', got)
        self.assertEqual(f.cells[-1], ['env.clear_lights', 'env.add_light'])

    def test_other_refusals_raise_in_the_smoke(self):
        for refuse in ({'env.set_hdri': 'strength out of range'}, {'env.add_light': 'is not in the catalogue'}):
            with self.assertRaises(R.RenderError):
                R.env_cell(self.Fake(refuse), 'x env', self.CALLS, smoke=True)


class Scrub(unittest.TestCase):
    """Session's error texts, on a stand-in server (no Blender)."""

    class Server:
        def __init__(self, replies, end=None):
            self.replies, self.endr, self.tx, self.doc = list(replies), end, None, None

        def begin(self, label, client=None):
            self.tx = {'doc0': None}

        def handle(self, name, kw, client=None):
            return self.replies.pop(0)

        def end(self, ok, abnormal=None):
            return dict(self.endr or {'ok': ok, 'notes': []})

    def session(self, replies, end=None, checks=()):
        import types
        s = object.__new__(R.Session)
        s.server, s.tok = self.Server(replies, end), 'tok'
        s.backend = types.SimpleNamespace(commit_checks=checks)
        s.S = types.SimpleNamespace(Refused=ValueError, changed_ns=lambda a, b: set(checks))
        return s

    ENV = [('env.set_hdri', {'hdri_id': 'secret_place', 'rotation_deg': 0.0}), ('env.add_light', {'kind': 'area'})]

    def test_refused_call(self):
        s = self.session([None, {'error': 'env.add_light: near secret_place'}])
        with self.assertRaises(R.RenderError) as cm:
            s.cell('p env', self.ENV)
        self.assertNotIn('secret_place', str(cm.exception))
        self.assertIn('<hdri id>', str(cm.exception))

    def test_not_committed(self):
        s = self.session([None, None], end={'ok': False, 'notes': ['undone: secret_place']})
        with self.assertRaises(R.RenderError) as cm:
            s.cell('p env', self.ENV)
        self.assertIn('did not commit', str(cm.exception))
        self.assertNotIn('secret_place', str(cm.exception))

    def test_render_returned(self):
        s = self.session([None, None, None, {'ok': {'why': 'secret_place and secret_place_2k'}}])
        s.cell('p env', self.ENV)
        s.cell('p env 2', [('env.set_hdri', {'hdri_id': 'secret_place_2k'})])
        with self.assertRaises(R.RenderError) as cm:
            s.render('p render', 'P2')                      # earlier cells' ids, in a later cell's text
        self.assertIn('render returned', str(cm.exception))
        self.assertNotIn('secret', str(cm.exception))
        self.assertNotIn('_2k', str(cm.exception))            # the longer id first: nothing of it is left

    def test_commit_undo_note(self):
        s = self.session([None, None], end={'ok': False, 'notes': []}, checks=('env',))

        def refuse():
            raise ValueError('materialize: secret_place could not be built')
        s.backend.materialize = refuse
        s.hdri = ('secret_place',)                          # sent by an earlier cell
        s.server.begin('x')
        r = s.end(True)                                     # end() alone: its own note is scrubbed
        self.assertTrue(r['notes'][-1].startswith('the cell was undone at commit'))
        self.assertNotIn('secret_place', r['notes'][-1])


def no_session(*a, **kw):
    raise AssertionError('run() went on to a session')


class Refusals(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='ref_', dir=TMP)
        self.pool = os.path.join(self.d, 'pool_mean_state.json')
        with open(self.pool, 'w') as f:
            f.write('{"id": "r3a_pool_mean"}')
        for n in ('render_target', 'render_pool_mean'):
            self.addCleanup(setattr, R, n, getattr(R, n))
            setattr(R, n, no_session)
        self.out = os.path.join(self.d, 'out')

    def folder(self, reach=None, stopped=None, recipe='b' * 64):
        """A draw folder of one person whose record, state file and manifest row agree (unless recipe differs)."""
        os.makedirs(os.path.join(self.d, 'dev30600'), exist_ok=True)
        with open(os.path.join(self.d, 'dev30600', 'state.json'), 'wb') as f:
            f.write(b'a face')
        fsha = hashlib.sha256(b'a face').hexdigest()
        with open(os.path.join(self.d, 'dev30600', 'target.json'), 'w') as f:
            json.dump({'meta': {'face_state_sha256': fsha, 'recipe_sha256': 'b' * 64}}, f)
        mfst = {'block': 'dev30600-dev30624', 'reach': {'n_flagged': 0} if reach is None else reach,
               'people': [{'person_id': 'dev30600', 'dir': 'dev30600', 'face_state_sha256': fsha,
                           'recipe_sha256': recipe}]}
        if stopped:
            mfst['stopped'] = stopped
        p = os.path.join(self.d, 'manifest.json')
        with open(p, 'w') as f:
            json.dump(mfst, f)
        return p

    def refused(self, want, *a, **kw):
        try:
            R.run(*a, **kw)
        except Exception as e:                    # noqa: BLE001 - the type is the assertion (a RenderError)
            self.assertIsInstance(e, R.RenderError)
            self.assertIn(want, str(e))
        else:
            self.fail('not refused')
        self.assertFalse(os.path.exists(self.out))

    def test_production_refs_refused(self):
        p = self.folder()
        for flag in (False, None, 1, 'yes'):
            self.refused('production refs (no --smoke) are refused', p, self.pool, self.out, smoke=flag)
        self.refused('production refs', p, self.pool, self.out)                 # the default

    def test_stopped_or_uncounted_draw(self):
        self.refused('stopped', self.folder(stopped={'by': 'reach', 'n_flagged': 1}), self.pool, self.out, smoke=True)
        self.refused('no clean reachability count', self.folder(reach={'n_flagged': 2}), self.pool, self.out,
                     smoke=True)
        p = self.folder()
        with open(os.path.join(self.d, 'STOPPED.json'), 'w') as f:
            f.write('{}')
        self.refused('stop marker', p, self.pool, self.out, smoke=True)

    def test_target_not_the_manifests(self):
        p = self.folder(recipe='c' * 64)
        self.refused("not the manifest's row", p, self.pool, self.out, smoke=True)

    def test_no_person(self):
        self.refused('no person', self.folder(), self.pool, self.out, people=['dev30699'], smoke=True)

    def test_written_once(self):
        p = self.folder()
        for n in ('renders.jsonl', 'screen_manifest.json'):
            os.makedirs(self.out, exist_ok=True)
            with open(os.path.join(self.out, n), 'w') as f:
                f.write('{}')
            with self.assertRaises(R.RenderError) as cm:
                R.run(p, self.pool, self.out, smoke=True)
            self.assertIn(f'{n} exists in --out', str(cm.exception))
            shutil.rmtree(self.out)
        with self.assertRaises(AssertionError):                     # a clean --out goes on to the sessions
            R.run(p, self.pool, self.out, smoke=True)

    @needs_file('runner/data/r3a_pool_v2.json', 'the pinned pool document (it lists MetaHuman presets)',
                'write it with runner/r3a_presets.py pool')
    def test_pool_doc(self):
        # the pin patch: --pool-doc gives every session that pool (r3a_pool), read at its sha256 only
        p = self.folder()
        _B, _S, F = R._imports()
        doc_path = os.path.join(self.d, 'pool.json')
        shutil.copyfile(F.POOL_V2_FILE, doc_path)
        self.refused('--pool-doc: ', p, self.pool, self.out, smoke=True, pool_doc=(doc_path, '0' * 64))
        self.refused('--pool-doc: ', p, self.pool, self.out, smoke=True,
                     pool_doc=(os.path.join(self.d, 'none.json'), F.POOL_V2_SHA))
        got = []

        def recorder(t, faces, out, *a, **kw):
            got.append(kw.get('r3a_pool', 'absent'))
            raise AssertionError('run() went on to a session')
        self.addCleanup(setattr, R, 'render_target', R.render_target)
        R.render_target = recorder
        for pd, want in (((doc_path, F.POOL_V2_SHA), F.pinned_pool_doc()), (None, 'absent')):   # not passed: absent
            with self.assertRaises(AssertionError):
                R.run(p, self.pool, self.out, smoke=True, pool_doc=pd)
            self.assertEqual(got.pop(), want)


def chunk(typ, body):
    return struct.pack('>I', len(body)) + typ + body + struct.pack('>I', zlib.crc32(typ + body) & 0xffffffff)


def raw_png(w=6, h=4, seed=1):
    """A render as Blender writes one: a text chunk, the image data deflated at level 1 and split over two IDATs."""
    P = R.pngstrip()
    rgb = bytes((seed * 37 + i * 11) % 256 for i in range(w * h * 3))
    cs = P.chunks(P.write_rgb(w, h, rgb))
    z = zlib.compress(zlib.decompress(cs[1][1]), 1)
    return (P.SIG + chunk(b'IHDR', cs[0][1]) + chunk(b'tEXt', b'RenderTime\x0012.50') + chunk(b'IDAT', z[:7]) +
            chunk(b'IDAT', z[7:]) + chunk(b'IEND', b''))


class Strip(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='strip_', dir=TMP)

    def put(self, name, data):
        p = os.path.join(self.d, name)
        with open(p, 'wb') as f:
            f.write(data)
        return {'file': p, 'size': [6, 4]}

    def refuses(self, want, img, dst):
        try:
            R.keep_image(img, dst)
        except Exception as e:                    # noqa: BLE001 - the type is the assertion (a RenderError)
            self.assertIsInstance(e, R.RenderError)
            self.assertIn(want, str(e))
        else:
            self.fail('not refused')
        self.assertFalse(os.path.lexists(dst))

    def test_stores_strip_of_the_render(self):
        P = R.pngstrip()
        raw = raw_png()
        dst = os.path.join(self.d, 'ref1.png')
        h = R.keep_image(self.put('render.png', raw), dst)
        with open(dst, 'rb') as f:
            kept = f.read()
        self.assertEqual(kept, P.strip(raw))                       # the stored bytes are strip(raw)
        self.assertNotEqual(kept, raw)
        self.assertNotIn(b'tEXt', kept)
        self.assertEqual([t for t, _b in P.chunks(kept)], [b'IHDR', b'IDAT', b'IEND'])
        self.assertEqual(h, hashlib.sha256(kept).hexdigest())     # image_sha256 is theirs
        self.assertEqual(P.strip(kept), kept)                      # idempotent
        self.assertTrue(R.stripped(kept))
        self.assertFalse(R.stripped(raw))
        self.assertFalse(R.stripped(b'image bytes'))

    def test_written_once(self):
        dst = os.path.join(self.d, 'ref1.png')
        h = R.keep_image(self.put('a.png', raw_png()), dst)
        self.assertEqual(R.keep_image(self.put('b.png', raw_png()), dst), h)       # the same render again
        with self.assertRaises(R.RenderError) as cm:
            R.keep_image(self.put('c.png', raw_png(seed=2)), dst)
        self.assertIn('exists with other bytes', str(cm.exception))

    def test_not_a_png_refuses(self):
        dst = os.path.join(self.d, 'ref2.png')
        for bad in (b'not a png', raw_png()[:-12], raw_png().replace(b'RenderTime', b'RenderTimf')):
            self.refuses('not a PNG pngstrip takes', self.put('bad.png', bad), dst)

    def test_the_server_s_module(self):
        P = R.pngstrip()
        self.assertEqual(os.path.realpath(P.__file__),
                         os.path.realpath(os.path.join(ROOT, 'design', 'primitives', 'proto', 'pngstrip.py')))
        self.assertIs(sys.modules['pngstrip'], P)
        self.addCleanup(sys.modules.__setitem__, 'pngstrip', P)
        other = type(sys)('pngstrip')                 # a module that would store the render as it is
        other.__file__, other.MAX_BYTES, other.strip = os.path.join(self.d, 'pngstrip.py'), P.MAX_BYTES, bytes
        img = self.put('a.png', raw_png())
        sys.modules['pngstrip'] = other
        self.refuses('another pngstrip module', img, os.path.join(self.d, 'ref3.png'))


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
