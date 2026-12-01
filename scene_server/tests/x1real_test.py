"""Tests of X1-real's harness (scene_server/tests/x1real.py; P9). No Blender: the real side's worker is
FakeRenderWorker (m0_common.FakeWorker plus renders whose shot records follow the camera spec the backend sends), and
the rebuild pair runs rebuild_core in-process with its own fresh authority and fake worker.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/x1real_test.py

The end-to-end and authority tests read the R3a dev draw and the pooled-mean state on D: (read-only); they skip when
those are missing.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import m0_common  # noqa: E402,F401   (BLAS variables, session base, scene_server on the path)
import x1real as X  # noqa: E402
import collections  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402
import unittest  # noqa: E402

if X.ROOT not in sys.path:
    sys.path.append(X.ROOT)                # testneeds, when the file is run directly
from testneeds import needs_dir, needs_file, needs_modules  # noqa: E402
# X.mods() imports make_example (Sim2), which imports jinja2 and tokenizers; the classes marked with it call X.mods()
needs_sim2 = needs_modules(('jinja2', 'tokenizers'))

DRAW = '/data/chargen_data/agent_tmp/p26b/draw_r3a_dev/manifest.json'
POOL = '/data/chargen_data/agent_tmp/p26a/tstart/pool_mean_state.json'
# X1's closed list of expected diffs (X.EXPECTED), not shipped: read by its own tests, and by the report and the
# provenance (its sha256 and its row ids)
needs_expected = needs_file(os.path.relpath(X.EXPECTED, X.ROOT), 'the expected outputs of experiment X1')
# the render matchers recompute the backend's held-out band check, which reads the band's registration; without it
# every view is in the band and the render rows cannot be told apart
needs_band = needs_file('design/primitives/serverlib/data/h3_reserve_registration.json',
                        'the registration of the held-out view band')
FAKE_IDS = ('studio_a', 'studio_b', 'outdoor_sky_1', 'night_street_2', 'forest_3')
BAND = (50.0, 60.0, 10.0, 10.0)


def data_ok():
    return os.path.isdir(X.D_ROOT) and os.path.isfile(DRAW) and os.path.isfile(POOL) and m0_common.data_ok()


def d_work_base():
    """COMMON_RULES addendum 1: a test that reads real data keeps every copy on D: (CHARGEN_TEST_TMP, else
    agent_tmp/p9/test_tmp), never /tmp or /var/tmp."""
    return os.environ.get('CHARGEN_TEST_TMP') or '/data/chargen_data/agent_tmp/p9/test_tmp'


def fake_ctx(people=('p1', 'p2'), pool=True):
    controls = ['nose_width', 'mouth_width', 'jaw_width', 'brow_height', 'cheek_projection']
    return X.make_ctx(controls, FAKE_IDS, people, pool, BAND)


# ============================================================================================== a fake render worker
class FakeRenderWorker(m0_common.FakeWorker):
    """FakeWorker plus render: one file per view in its own 0700 render directory, and a shot record that follows the
    camera spec the backend sent (the slots, the held frame or a frame resolved from the face key, a replay, the
    white balance, eps from eps_seed, the lights), so the backend's post-render direction check passes."""

    base = None                               # EndToEndFake sets a folder on D: (addendum 1: it reads real states)

    def __init__(self):
        super().__init__()
        if self.base is None or not X.on_d(self.base):
            raise AssertionError('FakeRenderWorker runs with real face states: its folder must be on D:')
        self.sock_dir = tempfile.mkdtemp(prefix='x1fake-', dir=self.base)
        os.chmod(self.sock_dir, 0o700)
        raw = os.path.join(self.sock_dir, 'raw')
        os.mkdir(raw, 0o700)
        self.hello = {'worker': 'fake', 'raw_dir': raw}
        self.specs = {}
        self.n = 0

    def call(self, op, blobs=(), timeout=None, **kw):
        if op == 'materialize':
            for s in kw['specs']:
                self.specs[s['part']] = s
        if op == 'render':
            self.calls.append((op, kw, []))
            return self.render(**kw)
        out = super().call(op, blobs, timeout, **kw)
        if op == 'digests':                       # the real worker's digest fields (review N3: none may be None)
            shot_parts = X.mods()['B'].SHOT_PARTS           # as the backend's parts digest: no camera or env
            out = dict(out, materials={p: k for p, k in sorted(self.keys.items()) if p not in shot_parts},
                       tint_attrs='fake-tint', mask_source='fake-mask')
        return out

    def render(self, tier, views, out_dir, match=None):
        M = X.mods()
        PC, EM = M['PC'], M['EM']
        cam, env = self.specs['camera'], self.specs['env']
        face_key = (self.specs.get('face') or {}).get('key') or ''
        cs, replay, held = cam['slots'], cam.get('replay'), cam.get('held')
        resolved = held is None
        if replay is not None:
            held = replay['held']
        elif held is None:
            h = int(hashlib.sha256(face_key.encode()).hexdigest()[:6], 16) / 16 ** 6
            held = {'ctr': [0.0, round(0.01 * h, 6), 1.6], 'span': 0.2, 'floors': {}}
        files = []
        for v in views:
            d = dict(replay['view_dir']) if replay is not None else PC.view_dir(cs, v)
            y, p = math.radians(d['yaw']), math.radians(d['pitch'])
            ctr = held['ctr']
            loc = [ctr[0] + 1.5 * math.sin(y) * math.cos(p), ctr[1] - 1.5 * math.cos(y) * math.cos(p),
                   ctr[2] + 1.5 * math.sin(p)]
            camera = replay['camera'] if replay is not None else {'location': loc, 'spec': PC.photostyle_spec(cs, d)}
            wb = replay['wb'] if replay is not None else cam['wb']
            body = PC.env_body(env)
            eps = replay.get('eps') if replay is not None else float(EM.draw_eps(random.Random(PC.eps_seed(d, env))))
            ev = replay['ev'] if replay is not None else 0.0 + float(cs['ev'])
            self.n += 1
            path = os.path.join(out_dir, f'fake{self.n}.png')
            with open(path, 'wb') as f:
                f.write(b'fake')
            shot = {'version': PC.RECORD_VERSION, 'view': v, 'tier': tier, 'view_dir': d, 'held': held,
                    'resolved': resolved and replay is None, 'replayed': replay is not None, 'camera': camera,
                    'camera10': {'loc': [round(x, 10) for x in camera['location']]}, 'slots': dict(cs),
                    'face_frac_asked': float(cs['face_frac']), 'face_frac_applied': float(cs['face_frac']),
                    'bust_edge': {'raised': False}, 'wb': dict(wb), 'kelvin_applied': wb['kelvin_applied'],
                    'reference_k': wb['reference_k'], 'ev': ev, 'eps': eps, 'metered': replay is None,
                    'light': body, 'env_spec': json.loads(json.dumps(env)), 'face_key': face_key,
                    'n_lights_built': len(env.get('lights') or ()), 'render_s': 0.01, 'clipped_share': 0.0}
            shot['shot_key'] = PC.shot_key(d, camera, body, wb, ev)
            files.append({'path': path, 'size': [384, 512], 'shot': shot})
        return {'files': files}

    def close(self):
        super().close()
        shutil.rmtree(self.sock_dir, ignore_errors=True)


def fake_cfg():
    """The registry of the real dev draw and the pooled mean (read-only), screening (as H0), a fake mh template."""
    args = types.SimpleNamespace(pool_state=POOL, pool_recipe_sha256=None, people=DRAW, gate_person=None,
                                 gate_pool=None)
    faces, targets, gates = X.load_inputs(args)
    return {'faces': faces, 'targets': targets, 'gates': gates, 'screening': True,
            'template': {'kind': 'mh', 'char': '/nonexistent/mh01', 'id': 'mh:fake'}, 'device': 'CPU',
            'threads': 1, 'nice': 19}


def in_process_rebuild(payload):
    """The rebuild pair in this process (a fake worker; its own fresh authority): pid 0 marks it a test stand-in."""
    q = json.loads(json.dumps(payload))
    out = X.rebuild_core(q, FakeRenderWorker)
    out['pid'] = 0
    return out


# ============================================================================================== pure tests
@needs_sim2
class Seeds(unittest.TestCase):
    def test_seed_is_sha256_bytes(self):
        want = int.from_bytes(hashlib.sha256(b'chargen x1real v1|dev|7').digest()[:8], 'big')
        self.assertEqual(X.seq_seed('dev', 7), want)
        self.assertNotEqual(X.seq_seed('dev', 7), X.seq_seed('dev', 8))
        self.assertNotEqual(X.seq_seed('dev', 7), X.seq_seed('dev2', 7))

    def test_plan_is_pure_across_processes_and_hash_seeds(self):
        """The same plan in two fresh processes with different PYTHONHASHSEED; a label (salt) change moves it."""
        code = ('import sys, importlib.util; sys.path.insert(0, %r); '
                's = importlib.util.spec_from_file_location("x1real", %r); m = importlib.util.module_from_spec(s); '
                'sys.modules["x1real"] = m; s.loader.exec_module(m); import x1real_test as T, x1real as X; '
                'print(X.plan_sha256(X.draw_plan("dev", 3, T.fake_ctx())))'
                % (os.path.dirname(os.path.abspath(__file__)), os.path.abspath(X.__file__)))
        shas = set()
        for hs in ('0', '1', '12345'):
            env = dict(os.environ, PYTHONHASHSEED=hs)
            r = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, env=env,
                               timeout=300)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            shas.add(r.stdout.strip().splitlines()[-1])
        self.assertEqual(len(shas), 1)
        self.assertEqual(shas.pop(), X.plan_sha256(X.draw_plan('dev', 3, fake_ctx())))
        self.assertNotEqual(X.plan_sha256(X.draw_plan('dev', 3, fake_ctx())),
                            X.plan_sha256(X.draw_plan('dev_b', 3, fake_ctx())))

    def test_ctx_is_sorted(self):
        ids = list(reversed(FAKE_IDS))
        for hs in range(3):
            c = X.make_ctx(['nose_width', 'jaw_width'], ids, ['p2', 'p1'], True, BAND)
            self.assertEqual(c['hdri_ids'], sorted(FAKE_IDS))
            self.assertEqual(c['people'], ['p1', 'p2'])
            self.assertEqual(c['controls'], ['jaw_width', 'nose_width'])

    def test_plans_stay_in_the_view(self):
        view = set(X.SKIN_OPS + X.EYES_OPS + X.ENV_OPS + X.CAMERA_OPS + X.STATE_OPS + X.SESSION_OPS)
        ctx = fake_ctx()
        probes = {'eyes.set_pupil_diameter', 'face.start_from', 'face.mix_region', 'face.fit_measured'}
        n = collections.Counter()
        for i in range(300):
            p = X.draw_plan('view', i, ctx)
            kinds = [c['kind'] for c in p['cells']]
            self.assertIn('s56', kinds)
            self.assertEqual(kinds[-1], 'final')
            self.assertTrue(4 + 5 + 1 <= len(kinds) <= 12 + 5 + 1)
            for c in p['cells']:
                for name, kw in c['calls']:
                    n[name] += 1
                    self.assertNotIn(name, ('zoom', 'measure'))
                    self.assertFalse(name.startswith('measure.'))
                    if name.startswith('face.adjust_'):
                        f = name[len('face.adjust_'):]
                        self.assertTrue(f in ctx['controls'] or (c['kind'] == 'probe' and f in ctx['unbuilt']))
                    elif name in probes:
                        self.assertEqual(c['kind'], 'probe')
                    else:
                        self.assertIn(name, view, name)
                    if name == 'env.set_hdri' and kw['hdri_id'] != 'x1_not_a_manifest_id':
                        self.assertIn(kw['hdri_id'], FAKE_IDS)
        for name in view - {'show'}:
            self.assertGreater(n[name], 0, name)

    def test_start_faces_only_pool_and_people(self):
        ctx = fake_ctx(people=('dev1', 'dev2'), pool=False)
        for i in range(50):
            self.assertIn(X.draw_plan('s', i, ctx)['start']['face'], ('dev1', 'dev2'))
        ctx = fake_ctx(people=(), pool=True)
        for i in range(20):
            self.assertEqual(X.draw_plan('s', i, ctx)['start']['face'], 'r3a_pool_mean')
        with self.assertRaises(X.X1Error):
            X.draw_plan('s', 0, fake_ctx(people=(), pool=False))


class ScrubTest(unittest.TestCase):
    def test_ids_never_written(self):
        sc = X.Scrub(FAKE_IDS)
        obj = {'a': 'set studio_a then outdoor_sky_1', 'b': ['forest_3', {'studio_b': 1}], 'c': 3}
        out = json.dumps(sc(obj))
        for i in FAKE_IDS:
            self.assertNotIn(i, out)
        self.assertIn('<hdri:', out)


class Placement(unittest.TestCase):
    """COMMON_RULES addendum 1: real data only on D: (synthetic: reads nothing real)."""
    def test_off_d_is_refused(self):
        for p in ('/tmp', '/var/tmp', os.path.expanduser('~'), '/data_fake', '/datax'):
            self.assertFalse(X.on_d(p), p)
        if os.path.isdir(X.D_ROOT):
            self.assertTrue(X.on_d(X.D_ROOT))
            self.assertTrue(X.on_d(os.path.join(X.D_ROOT, 'agent_tmp', 'p9', 'not_made_yet', 'x')))
        self.assertFalse(X.on_d(None))

    def test_box_flag(self):
        """The coordinator: --box is refused where LAPTOP_MOUNT is a mount (the laptop), and passes where it
        is a plain folder (an R3a box's /data/chargen_data/server_env/); real data is on D: only when it is a mount."""
        from unittest import mock
        a = types.SimpleNamespace(box=True, out='/x', work='/y')
        self.assertEqual(bool(X.placement_problems(a)), os.path.ismount('/data'))   # refused on the laptop
        with mock.patch.object(X, 'LAPTOP_MOUNT', '/'):                 # '/' is a mount everywhere
            self.assertEqual(len(X.placement_problems(a)), 1)
        plain = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, plain, True)
        os.makedirs(os.path.join(plain, 'chargen_data', 'server_env'))
        with mock.patch.object(X, 'LAPTOP_MOUNT', plain):               # a box: a plain folder
            self.assertFalse(os.path.ismount(plain))
            self.assertEqual(X.placement_problems(a), [])
            self.assertFalse(X.on_d(X.D_ROOT))
        a = types.SimpleNamespace(box=False, out='/var/tmp/x1', work='/var/tmp/x1/work')
        self.assertTrue(any(p.startswith('--out') for p in X.placement_problems(a)))


@needs_expected
class ExpectedFile(unittest.TestCase):
    def test_rows(self):
        with open(X.EXPECTED) as f:
            d = json.load(f)
        self.assertEqual((d['schema'], d['owner']), ('x1_expected_diffs v1', 'P9'))
        self.assertEqual([r['id'] for r in d['rows']], [f'E{k:02d}' for k in range(1, 20)])
        for r in d['rows']:
            self.assertTrue({'id', 'op', 'condition', 'real', 'sim2', 'ruling'} <= set(r))


@needs_expected
class Report(unittest.TestCase):
    def rows(self, out, rows, markers=True, stop='quota'):
        """Rows into lane<k>.jsonl by their lane; with markers, each (run, lane) a start and an end marker (SH2)."""
        by = collections.defaultdict(list)
        for r in rows:
            by[int(r.get('lane') or 0)].append(r)
        for k, rs in by.items():
            with open(os.path.join(out, f'lane{k}.jsonl'), 'w') as f:
                for r in rs:
                    f.write(json.dumps(r) + '\n')
        if not markers:
            return
        runs = collections.defaultdict(collections.Counter)
        counted = {}
        for r in rows:
            runs[r.get('run')][int(r.get('lane') or 0)] += 1
            counted[r.get('run')] = bool(r.get('counted'))
        for run, lanes in runs.items():
            n = max(lanes) + 1
            for k in range(n):
                with open(os.path.join(out, f'lane{k}.markers.jsonl'), 'a') as f:
                    for m in ({'event': 'start'}, {'event': 'end', 'rows': lanes.get(k, 0), 'stop': stop}):
                        f.write(json.dumps(dict(m, run=run, lane=k, lanes=n, counted=counted[run])) + '\n')

    @staticmethod
    def prov(**kw):
        p = {'x1real_sha256': 'x' * 64, 'p9_json_sha256': X.file_sha256(X.EXPECTED), 'code_sha256': 'c' * 64,
             'code_files': 9, 'code_files_skipped': 0, 'head': 'h' * 40, 'dirty': False}
        p.update(kw)
        return p

    def row(self, i, unexplained=0, void=None, s56=1, label='dev', **kw):
        cov = {f'{t}|accepted': 20 for t in ['face.adjust_*'] + list(X.SKIN_OPS + X.EYES_OPS + X.ENV_OPS +
                                                                     X.CAMERA_OPS + X.STATE_OPS + X.SESSION_OPS)}
        r = {'label': label, 'index': i, 'plan_sha256': f'plan-{label}-{i}', 'counted': True, 'void': void,
             'events': {'E02': 1, 'UNEXPLAINED': unexplained}, 'coverage': cov,
             'checks': {'s56': s56, 'rebuild': 1, 'camera_leg': 1}, 'n_unexplained': unexplained, 'seconds': 10.0,
             'provenance': self.prov(), 'label_hook': True, 'blocked_label_opens': {'live': 0, 'rebuild': 0},
             'run': 'run-1', 'lane': 0,
             'modules': {'scene_server/backend.py': 'b' * 64, 'design/primitives/make_example.py': 'e' * 64}}
        if void:
            r.update(void_kind='infra:gpu_oom', unexplained_before_void=0)
        r.update(kw)
        return r

    def run_report(self, rows, outs=None, **kw):
        if outs is None:
            d = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, d, True)
            self.rows(d, rows, markers=kw.get('markers', True), stop=kw.get('stop', 'quota'))
            outs = [d]
        a = types.SimpleNamespace(out=outs, counted=kw.get('counted', True), min_sequences=kw.get('n', 3),
                                  floor_tool=10, floor_s56=kw.get('s56', 3))
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = X.report(a)
        out = json.loads(buf.getvalue())
        self.assertEqual(rc == 0, out['pass'])
        return rc, out

    def test_pass_and_fail(self):
        rc, out = self.run_report([self.row(i) for i in range(3)])
        self.assertEqual((rc, out['pass'], out['why_not']), (0, True, []))
        rc, out = self.run_report([self.row(0), self.row(1, unexplained=1), self.row(2)])
        self.assertEqual((rc, out['unexplained_sequences']), (1, 1))
        rc, out = self.run_report([self.row(i) for i in range(3)] + [self.row(9, void='x')])
        self.assertEqual(rc, 1)                                   # 1 void in 4: above 5 %
        self.assertIn('void share above 5 %', out['why_not'])
        rc, out = self.run_report([self.row(i) for i in range(2)])
        self.assertEqual(rc, 1)                                   # too few sequences
        self.assertIn('too few sequences', out['why_not'])
        rc, out = self.run_report([self.row(i, s56=2) for i in range(2)])
        self.assertEqual(out['why_not'], ['too few sequences'])

    def test_a_counted_fallback_fails(self):
        """Ruled 17 Nov: a counted row that took the studio-rig fallback fails the report; a screening report only
        counts them (smoke1 reports how many person starts needed it)."""
        rows = [self.row(i) for i in range(101)]      # (v4, MU1: the fallback row is a person-start refusal, 1 in 100)
        fb = rows[:100] + [dict(rows[100], checks=dict(rows[100]['checks'], start_env_fallback=1),
                                start_fallback_explained=True)]
        rc, out = self.run_report(fb, n=100)
        self.assertEqual((rc, out['why_not']), (1, ['a counted sequence took the studio-rig fallback']))
        self.assertEqual(out['start_env_fallback'], {'rows': 1, 'counted_rows': 1})
        rc, out = self.run_report([dict(r, counted=False) for r in fb], counted=False, n=100)
        self.assertEqual((rc, out['why_not'], out['start_env_fallback']), (0, [], {'rows': 1, 'counted_rows': 0}))

    def test_fallback_rows_are_person_start_refusals(self):
        """MU1, the check's synthetic case: 60 counted sequences that each took the studio-rig fallback
        fail (they are explained person-start refusals, never sequences, and a counted fallback fails on its own);
        their twin, the same 60 recorded as explained person-start refusals, fails on the 1 % cap; in a screening
        report a fallback row never enters `sequences` or the minimum."""
        def fb(i, counted=True):
            r = self.row(i, counted=counted, start_fallback_explained=True)
            return dict(r, checks=dict(r['checks'], start_env_fallback=1))
        rc, out = self.run_report([fb(i) for i in range(60)], n=50)
        self.assertEqual((rc, out['pass'], out['sequences']), (1, False, 0))
        for w in ('a counted sequence took the studio-rig fallback', 'too few sequences',
                  'person start refusals above 1 %'):
            self.assertIn(w, out['why_not'])
        self.assertEqual(out['start_refused']['explained']['person'], 60)
        twin = [dict(self.row(i), start_refused={'kind': 'person', 'explained': True}) for i in range(60)]
        rc, out = self.run_report(twin, n=50)
        self.assertEqual((rc, out['sequences'], out['start_refused']['explained']['person']), (1, 0, 60))
        self.assertIn('person start refusals above 1 %', out['why_not'])
        self.assertNotIn('a counted sequence took the studio-rig fallback', out['why_not'])
        rows = [self.row(i, counted=False) for i in range(100)]
        rc, out = self.run_report(rows + [fb(100, False)], n=100, counted=False)
        self.assertEqual((rc, out['sequences'], out['start_refused']['explained']['person']), (0, 100, 1))
        rc, out = self.run_report(rows[:99] + [fb(100, False)], n=100, counted=False)
        self.assertEqual((rc, out['sequences']), (1, 99))
        self.assertIn('too few sequences', out['why_not'])               # the fallback row is not a sequence
        unexp = dict(fb(100, False), start_fallback_explained=False)
        rc, out = self.run_report(rows + [unexp], n=100, counted=False)
        self.assertEqual((rc, out['why_not']), (1, ['unexplained']))

    def test_lane_markers(self):
        """SH2: every lane run ends with its marker (rows, stop reason quota or deadline), every lane of a run started,
        every row belongs to such a run."""
        rows = [self.row(i) for i in range(3)]
        self.assertEqual(self.run_report(rows, stop='deadline')[1]['why_not'], [])
        for kw, problem in (({'markers': False}, 'rows without a lane start marker'),
                            ({'stop': 'voids'}, 'a lane stopped on voids'),
                            ({'stop': 'start_refusals'}, 'a lane stopped on start_refusals')):
            rc, out = self.run_report(rows, **kw)
            self.assertEqual((rc, out['why_not']), (1, ['lane markers']), kw)
            self.assertIn(problem, out['lanes']['problems'], kw)
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        self.rows(d, rows)
        with open(os.path.join(d, 'lane0.markers.jsonl'), 'w') as f:      # a lane killed: its start, no end
            f.write(json.dumps({'event': 'start', 'run': 'run-1', 'lane': 0, 'lanes': 1, 'counted': True}) + '\n')
        rc, out = self.run_report(None, outs=[d])
        self.assertEqual(out['lanes']['problems'], {'a lane without its end marker': 1})
        two = rows + [self.row(5, lane=1)]
        d2 = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d2, True)
        self.rows(d2, two)
        os.remove(os.path.join(d2, 'lane1.markers.jsonl'))               # lane 1 of 2 left no marker at all
        rc, out = self.run_report(None, outs=[d2])
        self.assertIn('rows without a lane start marker', out['lanes']['problems'])
        self.assertIn('a lane that never started', out['lanes']['problems'])
        d3 = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d3, True)
        self.rows(d3, rows)
        with open(os.path.join(d3, 'lane0.jsonl'), 'a') as f:            # a row its end marker does not count
            f.write(json.dumps(self.row(7)) + '\n')
        rc, out = self.run_report(None, outs=[d3])
        self.assertEqual(out['lanes']['problems'], {'a lane whose rows differ from its end marker': 1})
        self.assertEqual(X.lane_problems([], []), {})

    def test_module_provenance(self):
        """SH3: one sha256 per loaded module path over all rows; a row without its map, or with a live/rebuild clash,
        fails."""
        rows = [self.row(i) for i in range(3)]
        other = rows[:2] + [dict(rows[2], modules=dict(rows[2]['modules'],
                                                       **{'design/primitives/make_example.py': 'f' * 64}))]
        rc, out = self.run_report(other)
        self.assertEqual((out['why_not'], out['modules']['mixed']),
                         (['mixed module provenance'], ['design/primitives/make_example.py']))
        more = rows[:2] + [dict(rows[2], modules=dict(rows[2]['modules'], **{'design/primitives/dsl.py': 'd' * 64}))]
        self.assertEqual(self.run_report(more)[1]['why_not'], [])           # another path loaded: no conflict
        self.assertEqual(self.run_report(rows[:2] + [dict(rows[2], modules={})])[1]['why_not'],
                         ['mixed module provenance'])
        clash = rows[:2] + [dict(rows[2], modules_conflict=['scene_server/backend.py'])]
        self.assertEqual(self.run_report(clash)[1]['why_not'], ['mixed module provenance'])

    def test_render_failed_voids_and_light_check_counts(self):
        """SH1: render_failed voids are counted on their own; N4: E04 and E18 by light check and by spec_of."""
        rows = [self.row(i) for i in range(40)]
        v = dict(self.row(40, void='infrastructure fault (render_failed) in cell 3: render'),
                 void_kind='infra:render_failed', unexplained_before_void=0)
        rows[0] = dict(rows[0], checks=dict(rows[0]['checks'], e04_light_check=2, e18_spec_of=1, e04_spec_of=1))
        rc, out = self.run_report(rows + [v], n=40)
        self.assertEqual((rc, out['render_failed_voids'], out['void']), (0, 1, 1))
        self.assertEqual((out['light_check'], out['spec_of']), ({'E04': 2, 'E18': 0}, {'E04': 1, 'E18': 1}))

    def test_floors_and_unknown_rows(self):
        """Review S4 (r12): the tool floor, the S56 floor and an unknown row each fail the report on their own."""
        rows = [self.row(i) for i in range(3)]
        low = [dict(r, coverage=dict(r['coverage'], **{'env.add_light|accepted': 3})) for r in rows]
        self.assertEqual(self.run_report(low)[1]['why_not'], ['tools below the floor'])
        self.assertEqual(self.run_report(rows, s56=4)[1]['why_not'], ['S56 below the floor'])
        unk = rows[:2] + [dict(rows[2], events={'E99': 1, 'UNEXPLAINED': 0})]
        rc, out = self.run_report(unk)
        self.assertEqual((out['unknown_rows'], out['why_not']), (['E99'], ['unknown rows']))

    def test_a_void_never_hides_earlier_diffs(self):
        rows = [self.row(i) for i in range(40)]
        rc, out = self.run_report(rows + [dict(self.row(40, void='real-side I/O error (errno 5) in face.x'),
                                               void_kind='os_errno:5', unexplained_before_void=0)])
        self.assertEqual((rc, out['void'], out['void_with_earlier_unexplained']), (0, 1, 0))
        self.assertEqual(out['void_reasons'], {'os_errno:5': 1})          # review N6: the kind is kept
        rc, out = self.run_report(rows + [dict(self.row(40, void='x'), unexplained_before_void=2)])
        self.assertEqual((rc, out['unexplained_sequences'], out['void_with_earlier_unexplained']), (1, 1, 1))

    def test_duplicates_count_once(self):
        """Review M6: 52 rows of 4 sequences are 4 sequences; a duplicate with another outcome fails; several --out."""
        rc, out = self.run_report([self.row(i % 4) for i in range(52)], n=50)
        self.assertEqual((rc, out['sequences'], out['distinct'], out['duplicate_rows']), (1, 4, 4, 48))
        self.assertIn('too few sequences', out['why_not'])
        rc, out = self.run_report([self.row(i) for i in range(4)] + [self.row(2, unexplained=1)])
        self.assertEqual((rc, out['conflicting_duplicates']), (1, 1))
        self.assertIn('conflicting duplicates', out['why_not'])
        rc, out = self.run_report([self.row(i) for i in range(4)] + [self.row(2)])
        self.assertEqual((rc, out['conflicting_duplicates'], out['sequences']), (0, 0, 4))
        rc, out = self.run_report([self.row(0, label='a'), self.row(0, label='b'), self.row(1, label='a')])
        self.assertEqual((rc, out['sequences']), (0, 3))                     # (label, index, plan) is the key
        d1, d2 = tempfile.mkdtemp(), tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d1, True)
        self.addCleanup(shutil.rmtree, d2, True)
        self.rows(d1, [self.row(i) for i in range(2)])
        self.rows(d2, [self.row(i, run='run-2') for i in range(1, 3)])
        rc, out = self.run_report(None, outs=[d1, d2])
        self.assertEqual((rc, out['rows'], out['sequences']), (0, 4, 3))

    def test_camera_legs(self):
        """Review S2: a passing sequence had exactly one rebuild and one camera leg, never a skipped leg."""
        rows = [self.row(i) for i in range(3)]
        skip = rows[:2] + [dict(rows[2], checks={'s56': 1, 'rebuild': 1, 'camera_leg': 1, 'camera_leg_skipped': 1})]
        rc, out = self.run_report(skip)
        self.assertEqual((rc, out['passing_without_both_legs'], out['why_not']),
                         (1, 1, ['a passing sequence without both rebuild legs']))
        no_leg = rows[:2] + [dict(rows[2], checks={'s56': 1, 'rebuild': 1})]
        self.assertIn('a passing sequence without both rebuild legs', self.run_report(no_leg)[1]['why_not'])
        failing = rows + [dict(self.row(3, unexplained=1), checks={'s56': 1, 'camera_leg_skipped': 1})]
        rc, out = self.run_report(failing)
        self.assertEqual(out['passing_without_both_legs'], 0)             # a failing row fails on its own

    def test_start_refusals(self):
        """Review M3: an explained start refusal ends a sequence (not counted as one); 0 pool, at most 1 % person."""
        rows = [self.row(i) for i in range(100)]
        pool = dict(self.row(100), start_refused={'kind': 'pool', 'explained': True})
        rc, out = self.run_report(rows + [pool], n=100)
        self.assertEqual((rc, out['sequences'], out['start_refused']['explained']['pool']), (1, 100, 1))
        self.assertEqual(out['why_not'], ['pool start refusals above 0'])
        per = dict(self.row(100), start_refused={'kind': 'person', 'explained': True})
        rc, out = self.run_report(rows + [per], n=100)
        self.assertEqual((rc, out['start_refused']['explained']['person']), (0, 1))     # 1 in 100: at the cap
        per2 = dict(self.row(101), start_refused={'kind': 'person', 'explained': True})
        rc, out = self.run_report(rows + [per, per2], n=100)
        self.assertEqual(out['why_not'], ['person start refusals above 1 %'])
        bad = dict(self.row(100, unexplained=1), start_refused={'kind': 'person', 'explained': False})
        rc, out = self.run_report(rows + [bad], n=100)
        self.assertEqual((rc, out['unexplained_sequences'], out['why_not']), (1, 1, ['unexplained']))
        bad2 = dict(self.row(100), start_refused={'kind': 'person', 'explained': False})
        self.assertEqual(self.run_report(rows + [bad2], n=100)[1]['why_not'], ['unexplained'])

    def test_blocked_opens_and_hook(self):
        """Review S7: a blocked label open (live or in the rebuild child) fails; so does a row without the hook."""
        rows = [self.row(i) for i in range(3)]
        for w in ('live', 'rebuild'):
            r = rows[:2] + [dict(rows[2], blocked_label_opens={'live': 0, 'rebuild': 0, w: 1})]
            rc, out = self.run_report(r)
            self.assertEqual((out['blocked_label_opens'], out['why_not']), (1, ['blocked label opens']), w)
        r = rows[:2] + [dict(rows[2], label_hook=False)]
        self.assertEqual(self.run_report(r)[1]['why_not'], ['rows without the label hook'])

    def test_provenance(self):
        """Review S6: one provenance, the closed list the report reads, and a counted report needs it FINAL."""
        rows = [self.row(i) for i in range(3)]
        mixed = rows[:2] + [dict(rows[2], provenance=self.prov(head='g' * 40))]
        self.assertEqual(self.run_report(mixed)[1]['why_not'], ['mixed provenance'])
        none = [dict(r, provenance=None) for r in rows]
        self.assertIn('mixed provenance', self.run_report(none)[1]['why_not'])
        other = [dict(r, provenance=self.prov(p9_json_sha256='0' * 64)) for r in rows]
        self.assertEqual(self.run_report(other)[1]['why_not'], ['another closed list'])
        self.assertEqual(X.expected_problems(), [])                         # the list on disk is FINAL

    def test_counted_report_needs_a_minimum(self):
        """Review N5: --counted names --min-sequences."""
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        self.rows(d, [self.row(0)])
        with self.assertRaises(X.X1Error):
            X.report(types.SimpleNamespace(out=[d], counted=True, min_sequences=None, floor_tool=10, floor_s56=3))
        self.assertIsNone(X.build_parser().parse_args(['report', '--out', d]).min_sequences)

    def test_io_errno_pattern(self):
        for t, ok in (('face.adjust_x: OSError: [Errno 5] Input/output error', True),
                      ('face.adjust_x: OSError: [Errno 19] No such device', True),
                      ('face.adjust_x: OSError: [Errno 12] Cannot allocate memory', True),
                      ('face.adjust_x: OSError: [Errno 22] Invalid argument', False),
                      ('face.adjust_x: OSError: [Errno 16] Device or resource busy', False),
                      ('face.adjust_x: OSError: [Errno 6] No such device or address', False),
                      ('face.adjust_x: OSError: [Errno 28] No space left on device', True),
                      ('face.adjust_x: OSError: npz is not a regular file', False),
                      ('face.adjust_x: PermissionError: [Errno 13] Permission denied', False),
                      ('face.adjust_x: ValueError: [Errno 5] Input/output error', False)):
            self.assertEqual(bool(X.IO_ERRNO_RE.match(t)), ok, t)


# ============================================================================================== matchers (stubs)
def doc_with(calls):
    M = X.mods()
    S = M['S']
    srv = S.Server(X.sim2_class()(seed=1, rules=M['ME'].SIM2_RULES_POST_E7), budget=10, publish=False)
    tok = srv.attach('t')
    srv.begin('c', client=tok)
    for n, kw in calls:
        r = srv.handle(n, kw, client=tok)
        assert 'error' not in r, r
    srv.end(True)
    srv.x1_tok = tok
    return srv


def worker_refusal_text(agent_text, n=3):
    """The real backend's refusal text for a worker refusal (review S1: built by BlenderBackend._worker_refusal itself,
    with a Details that writes no log): 'scene: <agent text> (ref d<n>)'."""
    B = X.mods()['B']
    stub = types.SimpleNamespace(details=B.Details(path=''))
    e = None
    for _ in range(n):
        e = B.BlenderBackend._worker_refusal(stub, 'scene', B.WorkerRefused('materialize: env: x', agent_text=agent_text))
    return str(e)


@needs_sim2
class Matchers(unittest.TestCase):
    def cx(self, srv=None):
        side = types.SimpleNamespace(server=srv)
        return types.SimpleNamespace(sim=side, backend=types.SimpleNamespace(hdri_manifest=None, gen={}),
                                     fa2=None, lct=X.light_check_text())

    def rows(self, evs):
        return [r for r, _ in evs]

    def test_e01_pupil(self):
        M = X.mods()
        doc = doc_with([]).doc
        t = M['PEY'].PUPIL_REFUSAL
        ev = X.classify_call(self.cx(), 'eyes.set_pupil_diameter', {}, {'error': t}, {'ok': None, 'v': 1}, [], [],
                             doc, None)
        self.assertEqual(self.rows(ev), ['E01'])
        ev = X.classify_call(self.cx(), 'eyes.set_pupil_diameter', {}, {'error': t + 'x'}, {'ok': None, 'v': 1},
                             [], [], doc, None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])

    @needs_band
    def test_e06_band_and_e07_render(self):
        M = X.mods()
        PC = M['PC']
        srv = doc_with([('camera.set_view', {'yaw_deg': 55.0, 'pitch_deg': 0.0})])
        try:
            PC.check_zone(55.0, 0.0, 'agent', 'camera.set_view')
            self.fail('55 deg should be in the band')
        except PC.CameraRefused as e:
            t = str(e)
        ev = X.classify_call(self.cx(), 'camera.set_view', {}, {'error': t}, {'ok': None, 'v': 2}, [], [], srv.doc,
                             None)
        self.assertEqual(self.rows(ev), ['E06'])
        ev = X.classify_call(self.cx(), 'camera.set_view', {}, {'error': t.replace('55', '56')},
                             {'ok': None, 'v': 2}, [], [], srv.doc, None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])
        srv = doc_with([('camera.set_view', {'yaw_deg': 20.0, 'pitch_deg': 0.0})])
        t = X.expected_render_refusal(self.cx(), ['left34'], srv.doc.slots)
        self.assertIsNotNone(t)
        ev = X.classify_call(self.cx(), 'render', {'views': ['left34']}, {'error': t}, {'ok': [], 'v': 2}, [], [],
                             srv.doc, None)
        self.assertEqual(self.rows(ev), ['E07'])
        t8 = X.expected_render_refusal(self.cx(), ['close:nose'], srv.doc.slots)
        ev = X.classify_call(self.cx(), 'render', {'views': ['close:nose']}, {'error': t8}, {'ok': [], 'v': 2}, [],
                             [], srv.doc, None)
        self.assertEqual(self.rows(ev), ['E08'])
        ev = X.classify_call(self.cx(), 'render', {'views': ['close:nose']}, {'error': t8 + ' '}, {'ok': [], 'v': 2},
                             [], [], srv.doc, None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])                    # E08's negative: another text
        ev = X.classify_call(self.cx(), 'render', {'views': ['front']}, {'error': t}, {'ok': [], 'v': 2}, [], [],
                             srv.doc, None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])
        ev = X.classify_call(self.cx(), 'render', {'views': ['left34']}, {'error': t.replace('left34', 'right34')},
                             {'ok': [], 'v': 2}, [], [], srv.doc, None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])                    # an expected refusal, other text
        lct = X.light_check_text()                 # E18, the worker's light check (the env spec itself is valid)
        lit = doc_with([('env.set_grey_world', {'level': 0.3})])
        real18 = worker_refusal_text(lct)          # review S1: the backend's own text, '(ref d<N>)'
        self.assertRegex(real18, r' \(ref d[0-9]+\)$')
        for t18, want in ((real18, 'E18'), ('scene: other (ref d4)', 'UNEXPLAINED'),
                          (real18.replace('(ref d', '(ref '), 'UNEXPLAINED'), (real18 + '.', 'UNEXPLAINED'),
                          (worker_refusal_text(lct + 'x'), 'UNEXPLAINED')):
            ev = X.classify_call(self.cx(), 'render', {'views': ['front']}, {'error': t18}, {'ok': [], 'v': 2}, [],
                                 [], lit.doc, None)
            self.assertEqual(self.rows(ev), [want], t18)
            if want == 'E18':                      # N4: its cause
                self.assertEqual(ev[0][1].get('via'), 'light_check')
        M = X.mods()                               # E18, spec_of's refusal (no world: recomputed text)
        try:
            M['PE'].spec_of(srv.doc.slots, None)
            self.fail('a document without a world has no env spec')
        except M['PE'].EnvRefused as e:
            t18 = e.agent_text
        for t, want in ((t18, 'E18'), (real18, 'UNEXPLAINED')):
            ev = X.classify_call(self.cx(), 'render', {'views': ['front']}, {'error': t}, {'ok': [], 'v': 2}, [], [],
                                 srv.doc, None)
            self.assertEqual(self.rows(ev), [want], t)
            if want == 'E18':
                self.assertEqual(ev[0][1].get('via'), 'spec_of')

    def test_e09_wb_note_and_e10_box_words(self):
        M = X.mods()
        PC, PE, S = M['PC'], M['PE'], M['S']
        srv = doc_with([('env.set_grey_world', {'level': 0.3}), ('camera.set_white_balance', {'kelvin': 30000.0})])
        cs = PC.slots_of(srv.doc.slots)
        note = PC.wb_note(cs, PC.reference_k(PE.spec_of(srv.doc.slots, None)))
        ev = X.classify_call(self.cx(), 'camera.set_white_balance', {}, {'ok': None, 'v': 3},
                             {'ok': None, 'v': 3}, [note], [], srv.doc, None)
        self.assertEqual(self.rows(ev), ['E09'])
        ev = X.classify_call(self.cx(), 'camera.set_white_balance', {}, {'ok': None, 'v': 3},
                             {'ok': None, 'v': 3}, [note + ' '], [], srv.doc, None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])
        n = 'face.adjust_nose_width: delta_mm 3 clamped to 1: the summed edit ...'
        ev = X.classify_call(self.cx(), 'face.adjust_nose_width', {}, {'ok': None, 'v': 3}, {'ok': None, 'v': 3},
                             [n], [n + S.BOX_WORDS], srv.doc, None)
        self.assertEqual(self.rows(ev), ['E10'])
        ev = X.classify_call(self.cx(), 'face.adjust_nose_width', {}, {'ok': None, 'v': 3}, {'ok': None, 'v': 3},
                             [n + 'x'], [n + S.BOX_WORDS], srv.doc, None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])

    def test_e11_export_and_show(self):
        M = X.mods()
        SD = M['SD']
        srv = doc_with([('face.adjust_nose_width', {'delta_mm': 1.0}), ('face.adjust_nose_width', {'delta_mm': 0.5}),
                        ('skin.set_tone', {'tone': 'T2_medium'})])
        cx = self.cx(srv)
        d = srv.doc.copy()
        d.sums = True
        ev = X.classify_call(cx, 'doc.export', {}, {'ok': SD.export_text(d), 'v': 2},
                             {'ok': SD.export_text(srv.doc), 'v': 2}, [], [], srv.doc, None)
        self.assertEqual(self.rows(ev), ['E11'])
        ev = X.classify_call(cx, 'doc.export', {}, {'ok': SD.export_text(d) + '#', 'v': 2},
                             {'ok': SD.export_text(srv.doc), 'v': 2}, [], [], srv.doc, None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])
        srv.begin('show', client=srv.x1_tok)
        sim_show = srv.handle('doc.show', {'domain': 'face_edits'}, client=srv.x1_tok)
        srv.end(True)
        self.assertEqual(sim_show['ok'], X.show_face_edits(srv.doc, False))     # the plain form is Sim2's own reply
        real_show = X.show_face_edits(srv.doc, True)
        self.assertNotEqual(real_show, sim_show['ok'])
        self.assertIn('the sum of its edits', real_show)
        for a, b, want in ((real_show, sim_show['ok'], 'E11'), (real_show + '.', sim_show['ok'], 'UNEXPLAINED'),
                           (real_show, 'v3.3 form', 'UNEXPLAINED'), (sim_show['ok'] + '#', sim_show['ok'],
                                                                   'UNEXPLAINED')):
            ev = X.classify_call(cx, 'doc.show', {'domain': 'face_edits'}, {'ok': a, 'v': 2}, {'ok': b, 'v': 2}, [], [],
                                 srv.doc, None)
            self.assertEqual(self.rows(ev), [want], (a[-20:], b[-20:]))
        self.assertIn('face.set_delta', SD.export_text(d))

    def test_e04_commit_and_e13(self):
        srv = doc_with([])
        cx = self.cx(srv)
        base = {'status': '[cell failed]', 'shown': [], 'changed': [], 'refused': False, 'ok': False}
        er = dict(base, notes=['the cell raised: its 1 character call(s) were undone',
                               X.COMMIT_NOTE + 'env: x'])
        es = dict(base, notes=['the cell raised: its 1 character call(s) were undone'])
        self.assertEqual(X.classify_end(cx, er, es, X.COMMIT_NOTE + 'env: x'), [('E04', {'via': 'spec_of'})])
        self.assertIn('UNEXPLAINED', self.rows(X.classify_end(cx, er, es, X.COMMIT_NOTE + 'env: y')))
        lit = doc_with([('env.set_grey_world', {'level': 0.3})])
        pat = X.commit_expectation(self.cx(lit))    # the light-check form: the env spec itself is valid
        self.assertIsInstance(pat, X.re.Pattern)
        real = worker_refusal_text(cx.lct)          # review S1: Episode.end's note of the backend's own text
        er2 = dict(er, notes=er['notes'][:1] + [X.COMMIT_NOTE + real[:300]])
        self.assertEqual(X.classify_end(cx, er2, es, pat), [('E04', {'via': 'light_check'})])      # N4
        for bad in (real.replace('(ref d', '(ref '), real + ' ', 'scene: other (ref d3)'):
            er3 = dict(er, notes=er['notes'][:1] + [X.COMMIT_NOTE + bad])
            self.assertIn('UNEXPLAINED', self.rows(X.classify_end(cx, er3, es, pat)), bad)
        self.assertIn('UNEXPLAINED', self.rows(X.classify_end(cx, er, dict(es, status='[cell ok]'), None)))
        self.assertIn('UNEXPLAINED', self.rows(X.classify_end(cx, er2, es, None)))      # no commit undo expected
        same = dict(base, notes=['n'])
        self.assertEqual(self.rows(X.classify_end(cx, same, dict(same), None)), [])
        # a commit-time undo was expected, but neither side carries its note (all else equal): never a silent pass
        self.assertEqual(self.rows(X.classify_end(cx, same, dict(same), X.COMMIT_NOTE + 'env: x')), ['UNEXPLAINED'])
        self.assertEqual(self.rows(X.classify_end(cx, same, dict(same), pat)), ['UNEXPLAINED'])
        for k, v in (('status', '[cell ok]'), ('ok', True), ('refused', True), ('changed', ['face']),
                     ('shown', ['r1'])):
            self.assertEqual(self.rows(X.classify_end(cx, same, dict(same, **{k: v}), None)), ['UNEXPLAINED'], k)
        e13 = dict(base, notes=[])
        srv2 = doc_with([('face.adjust_nose_width', {'delta_mm': 13.0}), ('face.adjust_jaw_width', {'delta_mm': 30.0}),
                         ('face.adjust_mouth_width', {'delta_mm': 20.0}), ('face.adjust_chin_height',
                                                                           {'delta_mm': 15.0})])
        note = srv2.sim.face_note(srv2)
        if note is not None:
            self.assertEqual(self.rows(X.classify_end(self.cx(srv2), e13, dict(base, notes=[note]), None)), ['E13'])
        bogus = 'face: prior d2 99.9 is above the pool p99 27.7 (warning)'
        if note != bogus:
            self.assertIn('UNEXPLAINED', self.rows(X.classify_end(self.cx(srv2), e13, dict(base, notes=[bogus]),
                                                                  None)))

    def test_state_compare(self):
        a, b = doc_with([('skin.set_tone', {'tone': 'T2_medium'})]), doc_with([('skin.set_tone', {'tone': 'T2_medium'})])
        sa, sb = X.Side('real', a, None, None), X.Side('sim', b, None, None)
        self.assertEqual(X.compare_state(sa, sb), [])
        c = doc_with([('skin.set_tone', {'tone': 'T3_tan'})])
        self.assertEqual(self.rows(X.compare_state(sa, X.Side('sim', c, None, None))), ['UNEXPLAINED'])

    def test_rebuild_compare(self):
        seq = X.Sequence({'cells': []}, {}, None)
        live = {'program': [['skin.set_tone', {'tone': 'T1_light'}]], 'scene_key': [1],
                'digests': {k: f'v-{k}' for k in X.DIGEST_KEYS}}
        shot = {'eps': 0.1, 'held': {'ctr': [0, 0, 1]}, 'render_s': 3.0, 'resolved': True, 'h3': {'mode': 'agent',
                                                                                                  'zone': 'clear'}}
        rb = {'pid': -1, 'pins': [], 'program': live['program'], 'scene_key': [1], 'digests': dict(live['digests']),
              'shot': dict(shot, render_s=9.0, resolved=False, h3={'mode': 'rebuild', 'zone': 'clear'})}
        X.compare_rebuild(seq, live, rb, {'shot': shot})
        self.assertEqual(seq.events.get('UNEXPLAINED', 0), 0, seq.unexplained)
        sp = dict(shot, parts={'face': 'k1', 'camera': 'c1', 'env': 'e1'})          # E19: the camera key only
        for parts, row in (({'face': 'k1', 'camera': 'c2', 'env': 'e1'}, 'E19'),
                           ({'face': 'k1', 'camera': 'c2', 'env': 'e2'}, 'UNEXPLAINED'),
                           ({'face': 'k2', 'camera': 'c1', 'env': 'e1'}, 'UNEXPLAINED')):
            seq = X.Sequence({'cells': []}, {}, None)
            X.compare_rebuild(seq, live, dict(rb, shot=dict(rb['shot'], parts=parts)), {'shot': sp})
            self.assertEqual(seq.events.get(row, 0), 1, (parts, dict(seq.events)))
        for bad in (dict(rb, digests=dict(live['digests'], face_W='b')), dict(rb, shot=dict(rb['shot'], eps=0.2)),
                    dict(rb, program=[]), dict(rb, shot=dict(rb['shot'], h3={'mode': 'rebuild', 'zone': 'margin'})),
                    dict(rb, error='replay refused call 1'), dict(rb, pid=os.getpid()), dict(rb, pins=['unpinned']),
                    dict(rb, shot_error='render: refused (ref d2)'), dict(rb, scene_key=[2])):
            seq = X.Sequence({'cells': []}, {}, None)
            X.compare_rebuild(seq, live, bad, {'shot': shot})
            self.assertGreater(seq.events.get('UNEXPLAINED', 0), 0, bad)

    def test_live_shot_checks(self):
        """C live: a record recomputed from the document; a wrong wb, slots, face_frac or a moved held frame fails."""
        M = X.mods()
        PC, PE, EM = M['PC'], M['PE'], M['EM']
        srv = doc_with([('env.set_grey_world', {'level': 0.3}), ('env.add_light', {'kind': 'fill', 'power_w': 5.0}),
                        ('camera.set_white_balance', {'kelvin': 4000.0})])
        cs = PC.slots_of(srv.doc.slots)
        env = PE.spec_of(srv.doc.slots, None)
        d = PC.view_dir(cs, 'front')

        def rec(**kw):
            sh = {'slots': dict(cs), 'view_dir': d, 'wb': PC.wb_of(cs, PC.reference_k(env)),
                  'kelvin_applied': PC.wb_of(cs, PC.reference_k(env))['kelvin_applied'],
                  'face_frac_asked': cs['face_frac'], 'face_frac_applied': cs['face_frac'], 'bust_edge': {},
                  'eps': float(EM.draw_eps(random.Random(PC.eps_seed(d, env)))), 'n_lights_built': 1,
                  'h3': {'zone': 'clear'}, 'mode': 'agent', 'held': {'ctr': [0, 0, 1]}, 'camera': {'l': 1},
                  'camera10': {'l': 1}, 'resolved': True}
            sh.update(kw)
            return {'view': 'front', 'shot': sh}
        cx = self.cx(srv)
        for bad, n_bad in ((dict(), 0), (dict(wb={}), 1), (dict(slots={}), 1), (dict(face_frac_applied=0.5), 1),
                           (dict(eps=0.123), 1), (dict(n_lights_built=4), 1), (dict(mode='generator'), 1)):
            sc = X.ShotChecks()
            srv.images['r90'] = rec(**bad)
            self.assertEqual(len(sc.check(cx, srv, ['r90'])), n_bad, bad)
        sc = X.ShotChecks()
        srv.images['r90'] = rec()
        sc.check(cx, srv, ['r90'])
        sc.face_changed()
        srv.images['r91'] = rec(resolved=False)
        self.assertEqual(sc.check(cx, srv, ['r91']), [])
        self.assertEqual(sc.n['s56'], 1)
        srv.images['r92'] = rec(resolved=False, held={'ctr': [0, 0, 2]})
        self.assertEqual(self.rows(sc.check(cx, srv, ['r92'])), ['UNEXPLAINED'])
        srv.images['r93'] = rec(resolved=False, held={'ctr': [0, 0, 2]}, camera={'l': 2})
        self.assertEqual(self.rows(X.ShotChecks().check(cx, srv, ['r93'])), ['UNEXPLAINED'])   # first: not resolved
        # S56 across tiers: DOF use follows the tier (off at P0); any other camera change under the held key fails
        cam = {'location': [0, -1.5, 1.6], 'dof': {'use': True, 'focus_m': 1.5}, 'spec': {'yaw': 0.0}}
        p0 = json.loads(json.dumps(cam))
        p0['dof']['use'] = False
        sc = X.ShotChecks()
        srv.images['r94'] = rec(camera=cam, tier='P1')
        self.assertEqual(sc.check(cx, srv, ['r94']), [])
        srv.images['r95'] = rec(resolved=False, camera=p0, tier='P0')
        self.assertEqual(sc.check(cx, srv, ['r95']), [])
        moved = json.loads(json.dumps(p0))
        moved['location'][2] = 1.7
        srv.images['r96'] = rec(resolved=False, camera=moved, tier='P0')
        ev = sc.check(cx, srv, ['r96'])
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])
        self.assertIn('camera (S56): location', ev[0][1]['fields'])
        sc = X.ShotChecks()
        sc.check(cx, srv, ['r94'])
        focus = json.loads(json.dumps(cam))
        focus['dof']['focus_m'] = 1.6
        srv.images['r97'] = rec(resolved=False, camera=focus, tier='P0')
        self.assertIn('camera (S56): dof.focus_m', sc.check(cx, srv, ['r97'])[0][1]['fields'])
        for k in ('r90', 'r91', 'r92', 'r93', 'r94', 'r95', 'r96', 'r97'):
            del srv.images[k]

    def test_subkeys(self):
        self.assertEqual(X.subkeys({'a': 1, 'b': {'c': 1, 'd': 2}}, {'a': 1, 'b': {'c': 1, 'd': 3}, 'e': 0}),
                         ['b.d', 'e'])
        self.assertEqual(X.subkeys([1], [1]), [])
        self.assertEqual(X.subkeys([1], [2]), ['(value)'])

    def test_e16_both_refused(self):
        M = X.mods()
        S, B = M['S'], M['B']
        text = B.mix_refusal_text()

        class FA:
            def check_call(self, name, kw):
                raise S.Refused(text)
        cx = types.SimpleNamespace(sim=None, backend=None, fa2=FA(), lct='')
        srv = doc_with([])
        own = "face.mix_region: preset='preset_x' is not in the catalogue"
        ev = X.classify_call(cx, 'face.mix_region', {'preset': 'preset_x'}, {'error': text}, {'error': own}, [], [],
                             srv.doc, None)
        self.assertEqual(self.rows(ev), ['E16'])
        ev = X.classify_call(cx, 'face.mix_region', {'preset': 'preset_x'}, {'error': text + '.'}, {'error': own}, [], [],
                             srv.doc, None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])
        ev = X.classify_call(cx, 'face.start_from', {}, {'error': text}, {'error': own}, [], [], srv.doc, None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])


    # ---- review S4: one positive and one negative test per row (E15 had none)
    def manifest(self):
        rows = {'studio_a': {'class': 'studio', 'whitebalance_k': 5600.0, 'files_hash': 'fh-a'},
                'studio_b': {'class': 'studio', 'whitebalance_k': None, 'files_hash': 'fh-b'},
                'forest_3': {'class': 'forest', 'whitebalance_k': 6100.0, 'files_hash': 'fh-f'}}
        return types.SimpleNamespace(ids=sorted(rows), rows=rows, row=rows.get)

    def test_e02_set_hdri_reply(self):
        M = X.mods()
        import wb_rule
        cx = self.cx(doc_with([]))
        cx.backend.hdri_manifest = self.manifest()
        want = M['PE'].set_hdri_result(cx.backend.hdri_manifest.row('studio_a'), wb_rule.valid_kelvin)
        for real, sim, row in (({'ok': want, 'v': 2}, {'ok': None, 'v': 2}, 'E02'),
                               ({'ok': dict(want, files_hash='other'), 'v': 2}, {'ok': None, 'v': 2}, 'UNEXPLAINED'),
                               ({'ok': want, 'v': 3}, {'ok': None, 'v': 2}, 'UNEXPLAINED'),
                               ({'ok': want, 'v': 2}, {'ok': {'x': 1}, 'v': 2}, 'UNEXPLAINED')):
            ev = X.classify_call(cx, 'env.set_hdri', {'hdri_id': 'studio_a'}, real, sim, [], [], cx.sim.server.doc,
                                 None)
            self.assertEqual(self.rows(ev), [row], (real, sim))
        ev = X.classify_call(cx, 'env.set_hdri', {'hdri_id': 'not_a_row'}, {'ok': want, 'v': 2}, {'ok': None, 'v': 2},
                             [], [], cx.sim.server.doc, None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])

    def test_e03_find_hdri(self):
        M = X.mods()
        srv = doc_with([])
        cx = self.cx(srv)
        cx.backend.hdri_manifest = self.manifest()
        real = [[i, c] for i, c in M['PE'].find_hdri(cx.backend.hdri_manifest, 'studio')[:8]]
        sim = srv.sim.find('hdri', 'studio') or []
        self.assertNotEqual(real, sim)
        for a, b, row in ((real, sim, 'E03'), (real[:1], sim, 'UNEXPLAINED'), (real, sim + [['x', 'y']], 'UNEXPLAINED'),
                          (real + [['forest_3', 'forest HDRI (env.set_hdri)']], sim, 'UNEXPLAINED')):
            ev = X.classify_call(cx, 'find', {'kind': 'hdri', 'query': 'studio'}, {'ok': a, 'v': 1}, {'ok': b, 'v': 1},
                                 [], [], srv.doc, None)
            self.assertEqual(self.rows(ev), [row], (a, b))

    def test_e05_add_light_mirror(self):
        M = X.mods()
        S, B = M['S'], M['B']
        srv = doc_with([('env.set_grey_world', {'level': 0.3})])
        bad_kw = {'kind': 'fill', 'power_w': 5.0, 'distance_m': 0.0}
        try:
            B.mirror_add_light(bad_kw, types.SimpleNamespace(details=None))
            self.fail('a light at distance 0 should be refused by the mirror')
        except S.Refused as e:
            t = str(e)
        for text, kw, row in ((t, bad_kw, 'E05'), (t + 'x', bad_kw, 'UNEXPLAINED'), (t, None, 'UNEXPLAINED'),
                              ('env.add_light: other', bad_kw, 'UNEXPLAINED')):
            ev = X.classify_call(self.cx(srv), 'env.add_light', bad_kw, {'error': text}, {'ok': None, 'v': 2}, [], [],
                                 srv.doc, kw)
            self.assertEqual(self.rows(ev), [row], (text[-12:], kw))

    def fa_stub(self, exc=None, controls=('nose_width',), refuse=None):
        S = X.mods()['S']

        class FA:
            _cache = {}

            def controls(self):
                return list(controls)

            def canonical(self, doc, gen):
                return None

            def evaluate(self, canon):
                if exc is not None:
                    raise exc
                return types.SimpleNamespace(w_digest='w', key='k')

            def check_call(self, name, kw):
                if refuse is not None:
                    raise S.Refused(refuse)
        return FA()

    def test_e12_face_guard_texts_exactly(self):
        """Review M4: only FaceGeometryError, PlacedFaceRefusal and FaceLibraryError texts, exactly; the generic
        internal-failure text is UNEXPLAINED."""
        M = X.mods()
        B = M['B']
        srv = doc_with([])
        cases = [(B.FaceGeometryError('the nose crosses the lip'), 'face: the nose crosses the lip; the call changed '
                  'nothing'), (B.PlacedFaceRefusal('face: placed refusal text'), 'face: placed refusal text'),
                 (B.FL.FaceLibraryError('library row missing'), 'face: library row missing; the call changed nothing')]
        for exc, text in cases:
            cx = self.cx(srv)
            cx.fa2 = self.fa_stub(exc)
            for t, row in ((text, 'E12'), (text + ' ', 'UNEXPLAINED'), ('face: other', 'UNEXPLAINED')):
                ev = X.classify_call(cx, 'face.adjust_nose_width', {'delta_mm': 1.0}, {'error': t},
                                     {'ok': None, 'v': 2}, [], [], srv.doc, None)
                self.assertEqual(self.rows(ev), [row], (type(exc).__name__, t))
        for exc in (ValueError('x'), FileNotFoundError('y'), RuntimeError('z')):
            cx = self.cx(srv)
            cx.fa2 = self.fa_stub(exc)
            for t in (f'the face could not be evaluated ({type(exc).__name__}; ref d3)',
                      f'the face could not be evaluated ({type(exc).__name__}'):
                ev = X.classify_call(cx, 'face.adjust_nose_width', {}, {'error': t}, {'ok': None, 'v': 2}, [], [],
                                     srv.doc, None)
                self.assertEqual(self.rows(ev), ['UNEXPLAINED'], t)
        cx = self.cx(srv)
        cx.fa2 = self.fa_stub(None)                  # the face evaluates: a real refusal has no reason
        ev = X.classify_call(cx, 'face.adjust_nose_width', {}, {'error': 'face: x'}, {'ok': None, 'v': 2}, [], [],
                             srv.doc, None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])

    def test_e14_unbuilt_control(self):
        srv = doc_with([])
        text = 'face.adjust_ear_size: the real server does not build this control'
        cx = self.cx(srv)
        cx.fa2 = self.fa_stub(controls=('nose_width',), refuse=text)
        for t, row in ((text, 'E14'), (text + '.', 'UNEXPLAINED')):
            ev = X.classify_call(cx, 'face.adjust_ear_size', {}, {'error': t}, {'ok': None, 'v': 2}, [], [], srv.doc,
                                 None)
            self.assertEqual(self.rows(ev), [row], t)
        cx.fa2 = self.fa_stub(controls=('nose_width',), refuse=None)          # the second authority accepts it
        ev = X.classify_call(cx, 'face.adjust_ear_size', {}, {'error': text}, {'ok': None, 'v': 2}, [], [], srv.doc,
                             None)
        self.assertEqual(self.rows(ev), ['UNEXPLAINED'])

    def test_e15_start_from(self):
        F = X.mods()['F']
        srv = doc_with([])
        t = f'face: {F.NO_START_TEXT}; the call changed nothing'
        for text, name, row in ((t, 'face.start_from', 'E15'), (t + ' ', 'face.start_from', 'UNEXPLAINED'),
                                ('face: no', 'face.start_from', 'UNEXPLAINED'), (t, 'face.fit_measured', 'UNEXPLAINED')):
            ev = X.classify_call(self.cx(srv), name, {}, {'error': text}, {'ok': None, 'v': 2}, [], [], srv.doc, None)
            self.assertEqual(self.rows(ev), [row], (text[-8:], name))

    def test_e16_real_refused_sim_accepted(self):
        """Review N2: the row's text, B.mix_refusal_text(), exactly; any other mix refusal is UNEXPLAINED."""
        B = X.mods()['B']
        srv = doc_with([])
        cx = self.cx(srv)
        cx.fa2 = self.fa_stub(refuse='face.mix_region: other text')
        for t, row in ((B.mix_refusal_text(), 'E16'), ('face.mix_region: other text', 'UNEXPLAINED'),
                       (B.mix_refusal_text() + ' ', 'UNEXPLAINED')):
            ev = X.classify_call(cx, 'face.mix_region', {'preset': 'preset_x'}, {'error': t}, {'ok': None, 'v': 2}, [], [],
                                 srv.doc, None)
            self.assertEqual(self.rows(ev), [row], t[-12:])

    def test_sim2_refused_real_accepted(self):
        srv = doc_with([])
        for name in ('skin.set_tone', 'render', 'face.adjust_nose_width', 'env.add_light'):
            ev = X.classify_call(self.cx(srv), name, {}, {'ok': None, 'v': 2}, {'error': f'{name}: no'}, [], [],
                                 srv.doc, None)
            self.assertEqual(self.rows(ev), ['UNEXPLAINED'], name)
        ev = X.classify_call(self.cx(srv), 'skin.set_tone', {}, {'ok': None, 'v': 2}, {'ok': None, 'v': 2}, [], [],
                             srv.doc, None)
        self.assertEqual(ev, [])

    def test_w8_compare(self):
        """W-8: the live W and rest against the second authority's; a differing key or W, or a live face that no longer
        evaluates, is UNEXPLAINED."""
        srv = doc_with([])
        for live, n_bad in ((('w', 'k'), 0), (('w2', 'k'), 1), (('w', 'k2'), 1)):
            seq = X.Sequence({'cells': []}, {}, None)
            cx = self.cx(srv)
            cx.fa2 = self.fa_stub(None)
            cx.backend = types.SimpleNamespace(gen={}, update_face=lambda: None,
                                               live=types.SimpleNamespace(w_digest=live[0], key=live[1]))
            seq.check_w(cx, X.Side('real', srv, None, None), 'c')
            self.assertEqual((seq.events.get('UNEXPLAINED', 0), seq.checks['w8']), (n_bad, 1), live)

        def dead():
            raise ValueError('W-9')
        seq = X.Sequence({'cells': []}, {}, None)
        cx = self.cx(srv)
        cx.backend = types.SimpleNamespace(gen={}, update_face=dead, live=None)
        seq.check_w(cx, X.Side('real', srv, None, None), 'c')
        self.assertEqual(seq.events.get('UNEXPLAINED', 0), 1)

    def test_bust_edge_and_digest_sets(self):
        """A raised bust edge in a live record fails; review N3: the R3a digest key set, and no empty digest."""
        M = X.mods()
        PC, PE, EM = M['PC'], M['PE'], M['EM']
        srv = doc_with([('env.set_grey_world', {'level': 0.3})])
        cs = PC.slots_of(srv.doc.slots)
        env = PE.spec_of(srv.doc.slots, None)
        d = PC.view_dir(cs, 'front')
        wb = PC.wb_of(cs, PC.reference_k(env))
        sh = {'slots': dict(cs), 'view_dir': d, 'wb': wb, 'kelvin_applied': wb['kelvin_applied'],
              'face_frac_asked': cs['face_frac'], 'face_frac_applied': cs['face_frac'],
              'eps': float(EM.draw_eps(random.Random(PC.eps_seed(d, env)))), 'n_lights_built': 0,
              'h3': {'zone': 'clear'}, 'mode': 'agent', 'held': {'ctr': [0, 0, 1]}, 'camera': {}, 'camera10': {},
              'resolved': True}
        for edge, n_bad in (({'raised': False}, 0), ({'raised': True}, 1)):
            srv.images['r80'] = {'view': 'front', 'shot': dict(sh, bust_edge=edge)}
            self.assertEqual(len(X.ShotChecks().check(self.cx(srv), srv, ['r80'])), n_bad, edge)
        del srv.images['r80']
        live = {'program': [], 'scene_key': [1], 'digests': {k: f'v-{k}' for k in X.DIGEST_KEYS}}
        rb = {'pid': -1, 'pins': [], 'program': [], 'scene_key': [1], 'digests': dict(live['digests'])}
        seq = X.Sequence({'cells': []}, {}, None)
        X.compare_rebuild(seq, live, rb, None)
        self.assertEqual(seq.events.get('UNEXPLAINED', 0), 0, seq.unexplained)
        seq = X.Sequence({'cells': []}, {}, None)    # k07: the rebuilt program and scene key are compared
        X.compare_rebuild(seq, live, dict(rb, program=[['skin.set_tone', {'tone': 0.5}]], scene_key=[2]), None)
        self.assertEqual([u['what'] for u in seq.unexplained], ['rebuild program differs', 'rebuild scene_key differs'])
        for k in X.DIGEST_NOT_NONE:                 # both sides None: equal, still UNEXPLAINED
            dd = dict(live['digests'], **{k: None})
            seq = X.Sequence({'cells': []}, {}, None)
            X.compare_rebuild(seq, dict(live, digests=dd), dict(rb, digests=dict(dd)), None)
            self.assertEqual([u['what'] for u in seq.unexplained], ['live digests empty', 'rebuild digests empty'], k)
        less = {k: v for k, v in live['digests'].items() if k != 'tint_attrs'}
        seq = X.Sequence({'cells': []}, {}, None)
        X.compare_rebuild(seq, dict(live, digests=less), dict(rb, digests=dict(less)), None)
        self.assertEqual([u['what'] for u in seq.unexplained], ['live digest keys are not the R3a set',
                                                                'rebuild digest keys are not the R3a set'])

    def test_s56_dof_use_within_one_tier(self):
        """Review N1: dof.use is dropped only across tiers; within one tier a DOF switch is a camera change."""
        cam = {'location': [0, -1.5, 1.6], 'dof': {'use': True, 'focus_m': 1.5}}
        off = json.loads(json.dumps(cam))
        off['dof']['use'] = False
        self.assertNotEqual(X.framing(cam, 'P1', 'P1'), X.framing(off, 'P1', 'P1'))
        self.assertEqual(X.framing(cam, 'P1', 'P0'), X.framing(off, 'P0', 'P1'))
        self.assertEqual(cam['dof']['use'], True)                              # never edits the record


@needs_sim2
class Faults(unittest.TestCase):
    """Review M1-M5, S5, S8 (synthetic: no real data)."""

    def no_void(self, seq, *a):
        try:
            seq.faults(*a)
        except X.Void as e:                    # a failed assertion (a mutant's kill), never an error
            self.fail(f'voided: {e.kind}')

    def test_backend_faults_allowlist(self):
        """M1: only genuine infrastructure kinds void; 'worker' and 'env' are a real build fault (UNEXPLAINED)."""
        seq = X.Sequence({'cells': []}, {}, None)
        flt = [{'kind': 'worker', 'ref': 'd1'}]
        self.no_void(seq, flt, 'c: x', 0)
        flt.append({'kind': 'env', 'ref': 'd2'})
        self.no_void(seq, flt, 'c: y', 1)
        self.no_void(seq, flt, 'c: z', 2)                                      # nothing new: nothing recorded
        self.assertEqual([u['what'] for u in seq.unexplained], ['real build fault'] * 2)
        self.assertEqual([u['kind'] for u in seq.unexplained], ['worker', 'env'])
        for kind in ('worker', 'env', 'infra', None, 'GPU_OOM'):
            s2 = X.Sequence({'cells': []}, {}, None)
            self.no_void(s2, [{'kind': kind}], 'c', 0)
            self.assertEqual(s2.events['UNEXPLAINED'], 1, kind)
        for kind in sorted(X.INFRA_KINDS):
            s2 = X.Sequence({'cells': []}, {}, None)
            s2.events['UNEXPLAINED'] = 4
            det = types.SimpleNamespace(items=[{'ref': 'd9', 'detail': 'x', 'worker_detail': 'CUDA error'}])
            with self.assertRaises(X.Void) as c:            # (SH1: a render_failed with an allowed cause)
                s2.faults([{'kind': 'worker'}, {'kind': kind, 'ref': 'd9'}], 'cell: render', 3, det)
            self.assertEqual(c.exception.kind, f'infra:{kind}')
            self.assertEqual(s2.settled, 3 + 1)                 # before the call, plus the build fault found with it
        self.assertEqual(X.INFRA_KINDS, frozenset(('gpu_oom', 'render_failed', 'skin_library_missing',
                                                   'skin_library_unreadable')))

    def test_escaped_exceptions(self):
        """M1: an escaped exception voids only when it is genuine infrastructure; never PermissionError."""
        B, S = X.mods()['B'], X.mods()['S']
        for e, kind in ((B.WorkerInfraError('render: x', kind='gpu_oom'), 'infra:gpu_oom'),
                        (OSError(5, 'Input/output error'), 'os_errno:5'), (OSError(12, 'no memory'), 'os_errno:12'),
                        (MemoryError(), 'memory'), (OSError(22, 'Invalid argument'), None),
                        (PermissionError(13, 'blocked label open'), None), (PermissionError(5, 'x'), None),
                        (B.WorkerError('materialize: KeyError: x', fault='worker'), None), (S.Refused('x'), None),
                        (ValueError('x'), None), (EOFError(), None), (ConnectionError(), None)):
            self.assertEqual(X.infra_exception_kind(e), kind, repr(e))

    def test_rebuild_faults(self):
        """M2: the error first; it voids only with an allowed cause or when it cites a genuine fault's ref."""
        def run(rb):
            seq = X.Sequence({'cells': []}, {}, None)
            try:
                X.rebuild_faults(seq, rb)
                return seq, None
            except X.Void as e:
                return seq, e
            except Exception as e:             # noqa: BLE001  (a failed assertion, never an error)
                self.fail(f'rebuild_faults raised {type(e).__name__}')
        oom = {'kind': 'gpu_oom', 'ref': 'd4'}
        for rb, void_kind, n_un in (
                ({'infra_faults': [oom]}, 'rebuild:infra:gpu_oom', 0),
                ({'infra_faults': [{'kind': 'worker', 'ref': 'd1'}]}, None, 1),
                ({'infra_faults': [{'kind': 'worker', 'ref': 'd1'}, oom]}, 'rebuild:infra:gpu_oom', 1),
                ({'error': 'replay refused call 2 (render): render: the renderer hit an infrastructure fault (gpu_oom) '
                           '3 times; ... (ref d4)', 'infra_faults': [oom]}, 'rebuild:infra:gpu_oom', 0),
                ({'error': 'replay refused call 2 (env.set_hdri): scene: the scene worker failed (ref d5)',
                  'infra_faults': [oom]}, None, 0),
                ({'error': 'rebuild RuntimeError: x'}, None, 0),
                ({'error': 'rebuild WorkerInfraError: x', 'infra_cause': 'infra:gpu_oom'}, 'rebuild:infra:gpu_oom', 0),
                ({'error': 'the rebuild child failed (rc -9)', 'infra_cause': 'child:MemoryError'},
                 'rebuild:child:MemoryError', 0),
                ({'shot_error': 'render: ... (ref d4)', 'infra_faults': [oom]}, 'rebuild:infra:gpu_oom', 0),
                ({'shot_error': 'render: view refused', 'infra_faults': [oom]}, None, 0)):
            seq, v = run(rb)
            self.assertEqual(v.kind if v else None, void_kind, rb)
            self.assertEqual(seq.events['UNEXPLAINED'], n_un, rb)
            if v:
                self.assertEqual(seq.settled, n_un, rb)

    def test_child_failure(self):
        """M2: a rebuild child that died is UNEXPLAINED unless its stderr tail shows an allowed cause."""
        for rc, tail, cause in ((1, 'Traceback ...\nKeyError: faces', None), (-9, '', None),
                                (1, 'Traceback ...\nMemoryError', 'child:MemoryError'),
                                (1, 'OSError: [Errno 12] Cannot allocate memory', 'child:OSError: [Errno 12]'),
                                (1, 'OSError: [Errno 22] Invalid argument', None),
                                (1, 'PermissionError: [Errno 13] blocked label open', None)):
            out = X.child_failure(rc, tail)
            self.assertEqual(out.get('infra_cause'), cause, tail)
            self.assertEqual(out['error'], f'the rebuild child failed (rc {rc})')

    def test_rebuild_core_never_raises(self):
        """M2: rebuild_core wraps its whole body (the in-process hook and the child give the same result)."""
        B = X.mods()['B']
        q = {'faces': {}, 'gates': None, 'screening': True, 'template': {'kind': 'mh', 'char': '/nonexistent/x',
                                                                         'id': 'mh:x'}}
        for exc, cause in ((RuntimeError('no worker'), None), (B.WorkerInfraError('start: x', kind='gpu_oom'),
                                                              'infra:gpu_oom'),
                           (B.WorkerError('start: the worker connection failed'), None)):
            def boom(exc=exc):
                raise exc
            try:
                out = X.rebuild_core(dict(q), boom)
            except Exception as e:             # noqa: BLE001  (a failed assertion, never an error)
                self.fail(f'rebuild_core raised {type(e).__name__}')
            self.assertTrue(out['error'].startswith(f'rebuild {type(exc).__name__}: '), out['error'])
            self.assertEqual(out.get('infra_cause'), cause)
            self.assertEqual(out['blocked_label_opens'], 0)
            self.assertNotIn('digests', out)

    def test_start_cell(self):
        """M3: a start that does not commit is explained only by an E04 with no UNEXPLAINED in that cell."""
        def seq_with(events, ok=False):
            seq = X.Sequence({'cells': []}, {}, None)

            def cell(cx, rs, ss, c, label=None):
                seq.record([(e, {}) for e in events], 'start')
                return {'ok': ok}
            seq.cell = cell
            return seq
        for events, ok, explained, n_un in ((['E04'], False, True, 0), ([], False, False, 1),
                                            (['E04', 'UNEXPLAINED'], False, False, 1),
                                            (['UNEXPLAINED'], False, False, 1), (['E02'], False, False, 1),
                                            ([], True, True, 0)):
            seq = seq_with(events, ok)
            r, ex = seq.start_cell(None, None, None, {'label': 'start'})
            self.assertEqual((r['ok'], ex, seq.events['UNEXPLAINED']), (ok, explained, n_un), events)

    def test_start_fallback_only_when_allowed(self):
        """Ruled 17 Nov: a refused person start retries on the studio rig only when the sequence allows it (screening);
        without it the refusal ends the sequence at once (StartRefused). The retry's rows are the person's character
        rows, the studio rig's 4 env rows, then its camera rows."""
        from unittest import mock
        M = X.mods()
        T = M['T']
        rec = {'shots': [{'ref': 'ref1'}], 'env': {'record': {}}}
        char = [{'name': 'skin.set_tone', 'args': {'tone': 0.5}}]
        cam = [{'name': 'camera.set_lens', 'args': {'focal_mm': 85.0}}]
        plan = {'label': 't', 'index': 0, 'cells': [], 'start': {'kind': 'person', 'face': 'p1', 'start_seed': 1}}
        cfg = {'faces': {'p1': {'sha256': 's'}}, 'targets': {'p1': rec}}
        real_ep = types.SimpleNamespace(trusted_load=lambda *a: None, backend=types.SimpleNamespace(built=()))
        for allowed in (False, True):
            seq = X.Sequence(plan, cfg, None, start_fallback=allowed)
            cells = []

            def start_cell(cx, rs, ss, cell):
                cells.append(cell)
                seq.record([('E04', {})], cell['label'])
                return {'ok': False}, True
            seq.start_cell = start_cell
            with mock.patch.object(T, 'character_rows', lambda r: char), \
                    mock.patch.object(T, 'env_rows', lambda r: [{'name': 'env.set_hdri', 'args': {}}]), \
                    mock.patch.object(T, 'camera_rows', lambda sh: cam):
                with self.assertRaises(X.StartRefused) as cm:
                    seq.start(None, None, None, real_ep)
            self.assertEqual((cm.exception.kind, cm.exception.explained), ('person', True))
            self.assertEqual([c['label'] for c in cells], ['start', 'start (studio rig)'] if allowed else ['start'])
            self.assertEqual(seq.checks.get('start_env_fallback', 0), int(allowed))
            self.assertEqual(seq.fallback_explained, True if allowed else None)      # MU1: the report's refusal
            self.assertEqual([n for n, _ in cells[0]['calls']], ['skin.set_tone', 'env.set_hdri', 'camera.set_lens'])
            if allowed:
                rig = [n for n, _ in M['PE'].start_calls()]
                self.assertEqual([n for n, _ in cells[1]['calls']], ['skin.set_tone'] + rig + ['camera.set_lens'])

    def test_run_one_takes_no_fallback_when_counted(self):
        """Ruled 17 Nov: run_one builds its Sequence with the fallback only for a screening (not counted) run."""
        from unittest import mock
        seen = []

        class Stop(Exception):
            pass

        class Probe:
            def __init__(self, plan, cfg, cx_factory, start_fallback=False):
                seen.append(start_fallback)
                raise Stop()
        plan = {'label': 't', 'index': 0, 'cells': [], 'budget': 10, 'start': {'kind': 'person'}}
        with mock.patch.object(X, 'Sequence', Probe), mock.patch.object(X, 'provenance', lambda: {}):
            for counted in (True, False):
                with self.assertRaises(Stop):
                    X.run_one(plan, {'faces': {}}, [], None, counted=counted)
        self.assertEqual(seen, [False, True])

    # ---------------------------------------------------------------- v2 final check: SH1-SH4, MU2, N1-N4
    def test_render_failed_needs_an_allowed_cause(self):
        """SH1: a render_failed voids only when its worker detail names an allowed cause; otherwise UNEXPLAINED
        "real render fault" and the sequence runs on. gpu_oom and the skin kinds void as before."""
        B = X.mods()['B']

        def run(f, text):
            seq = X.Sequence({'cells': []}, {}, None)
            det = types.SimpleNamespace(items=[] if text is None else [
                {'ref': 'd1', 'detail': 'CUDA error (another ref)', 'worker_detail': ''},
                {'ref': f['ref'], 'detail': 'render: infrastructure fault (render_failed)', 'worker_detail': text}])
            try:
                seq.faults([f], 'cell 3: render', 0, det)
                return seq, None
            except X.Void as e:
                return seq, e
        rf = {'kind': 'render_failed', 'ref': 'd2'}
        for text in ('render: render: RuntimeError: CUDA error: an illegal memory access was encountered',
                     'render: RuntimeError: Device lost', 'render: RuntimeError: Out of memory in CUDA queue',
                     'render: RuntimeError: Error: Cannot write file: [Errno 5] Input/output error',
                     'render: RuntimeError: driver error (NVIDIA)', 'render: RuntimeError: No space left on device'):
            seq, e = run(rf, text)
            self.assertEqual((e.kind if e else None, seq.events['UNEXPLAINED']), ('infra:render_failed', 0), text)
        for text in ('render: render: RuntimeError: Error: Cannot render, no camera', 'render: RuntimeError: x',
                     '', None):
            seq, e = run(rf, text)
            self.assertIsNone(e, text)
            self.assertEqual([u['what'] for u in seq.unexplained], ['real render fault'], text)
        seq, e = run({'kind': 'gpu_oom', 'ref': 'd3'}, None)
        self.assertEqual(e.kind, 'infra:gpu_oom')
        self.assertIsNone(X.infra_exception_kind(B.WorkerInfraError('render: x', kind='render_failed',
                                                                    detail='Error: no camera')))
        self.assertEqual(X.infra_exception_kind(B.WorkerInfraError('render: x', kind='render_failed',
                                                                   detail='CUDA error')), 'infra:render_failed')
        got = X.with_infra_text([rf, {'kind': 'gpu_oom', 'ref': 'd3'}],
                                types.SimpleNamespace(items=[{'ref': 'd2', 'detail': 'a', 'worker_detail': 'b'}]))
        self.assertEqual(got, [dict(rf, infra_text='a b'), {'kind': 'gpu_oom', 'ref': 'd3'}])

    def test_rebuild_render_failed(self):
        """SH1 in the rebuild: the child carries each render_failed's worker detail (infra_text)."""
        for text, void in (('RuntimeError: CUDA error: launch failed', 'rebuild:infra:render_failed'),
                           ('RuntimeError: Error: no camera', None)):
            seq = X.Sequence({'cells': []}, {}, None)
            rb = {'infra_faults': [{'kind': 'render_failed', 'ref': 'd1', 'infra_text': text}]}
            try:
                X.rebuild_faults(seq, rb)
                e = None
            except X.Void as ex:
                e = ex
            self.assertEqual(e.kind if e else None, void, text)
            self.assertEqual([u['what'] for u in seq.unexplained], [] if void else ['rebuild render fault'], text)

    def test_cited_ref_is_exact(self):
        """k08: an error that cites (ref d41) is not a fault d4's citation (no prefix match)."""
        def voids(err):
            try:
                X.rebuild_faults(X.Sequence({'cells': []}, {}, None),
                                 {'error': f'replay refused call 2 (render): ... {err}', 'infra_faults': [oom]})
                return False
            except X.Void:
                return True
        oom = {'kind': 'gpu_oom', 'ref': 'd4'}
        self.assertEqual([voids('(ref d41)'), voids('(ref d4)'), voids('(ref d4x)')], [False, True, False])

    def test_child_failure_reads_the_last_exception_line(self):
        """N3: only the stderr tail's last exception line names the cause."""
        for tail, cause in (('Traceback ...\nMemoryError\nduring handling ...\nKeyError: faces', None),
                            ('a log line with OSError: [Errno 5] in it\nRuntimeError: x', None),
                            ('Traceback ...\nKeyError: faces\n...\nMemoryError', 'child:MemoryError'),
                            ('Traceback ...\nOSError: [Errno 5] Input/output error\nexit status 1',
                             'child:OSError: [Errno 5]'),
                            ('Traceback ...\nbuiltins.MemoryError: x', 'child:MemoryError')):
            self.assertEqual(X.child_failure(1, tail).get('infra_cause'), cause, tail)
        self.assertEqual(X.last_exception_line('x\nKeyError: a\n  File y\n'), 'KeyError: a')

    def test_label_open_fields(self):
        """k02 and k09: the live count is this process's new blocked opens less an in-process rebuild's own; a
        rebuild child without the label hook marks the row."""
        for rb, n_new, live, hook in ((None, 1, 1, True), ({'pid': 0, 'blocked_label_opens': 1}, 3, 2, True),
                                      ({'pid': 999999, 'blocked_label_opens': 1, 'label_hook': True}, 2, 2, True),
                                      ({'pid': 999999, 'blocked_label_opens': 0, 'label_hook': False}, 0, 0, False),
                                      ({'pid': 0, 'label_hook': False}, 0, 0, True)):
            row = {'label_hook': True}
            X.label_open_fields(row, rb, n_new)
            self.assertEqual((row['blocked_label_opens']['live'], row['label_hook']), (live, hook), rb)
            self.assertEqual(row['blocked_label_opens']['rebuild'], int((rb or {}).get('blocked_label_opens') or 0))

    class StubSide:
        def __init__(self, kind, reply, on_handle=None, end=None):
            self.kind, self.reply, self.on_handle, self.end_res = kind, reply, on_handle, end
            self.server = types.SimpleNamespace(images={}, doc=types.SimpleNamespace(slots={}), internal_errors=[])

        def begin(self, label, source=None):
            pass

        def handle(self, name, kw):
            if self.on_handle:
                self.on_handle()
            return dict(self.reply)

        def notes(self):
            return []

        def mark(self):
            return 0

        def rollback(self, m):
            pass

        def end(self, ok, abnormal=None):
            return dict(self.end_res or {'ok': ok, 'changed': []}) if ok else {'ok': False}

    def stub_cell(self, rr, sr, call_evs=(), end_evs=(), fault=None, end=None, check_w=None):
        """One cell of one call through Sequence.cell with stub sides and the matchers stubbed: (seq, exception)."""
        from unittest import mock
        cx = types.SimpleNamespace(backend=types.SimpleNamespace(infra_faults=[], details=None))
        rs = self.StubSide('real', rr, (lambda: cx.backend.infra_faults.append(fault)) if fault else None, end)
        ss = self.StubSide('sim', sr, None, end)
        seq = X.Sequence({'cells': []}, {}, None)
        seq.check_w = check_w or (lambda *a: None)
        cell = {'label': 'cell 1', 'calls': [['skin.set_tone', {'tone': 0.5}]], 'ok': True, 'source': None}
        with mock.patch.object(X, 'resolve_kw', lambda kw, side, cx: kw), \
                mock.patch.object(X, 'classify_call', lambda *a, **k: list(call_evs)), \
                mock.patch.object(X, 'classify_end', lambda *a, **k: list(end_evs)), \
                mock.patch.object(X, 'compare_state', lambda *a, **k: []):
            try:
                seq.cell(cx, rs, ss, cell)
                return seq, None
            except Exception as e:             # noqa: BLE001
                return seq, e

    def test_a_genuine_fault_in_an_accepted_call_keeps_its_diffs(self):
        """k03: a genuine fault during an ACCEPTED call voids, keeping that call's own diffs; during a REFUSED call
        the refusal is the fault's."""
        diff = [('UNEXPLAINED', {'what': 'injected'})]
        oom = {'kind': 'gpu_oom', 'ref': 'd1'}
        seq, e = self.stub_cell({'ok': 1, 'v': 1}, {'ok': 1, 'v': 1}, diff, fault=oom)
        self.assertIsInstance(e, X.Void)
        self.assertEqual((seq.settled, seq.events['UNEXPLAINED']), (1, 1))
        seq, e = self.stub_cell({'error': 'render: the renderer hit an infrastructure fault'}, {'ok': 1, 'v': 1}, diff,
                                fault=oom)
        self.assertIsInstance(e, X.Void)
        self.assertEqual((seq.settled, seq.events['UNEXPLAINED']), (0, 1))

    def test_settled_after_the_end_and_state_diffs(self):
        """N2: an OS fault escaping the cell's W-8 check (after the end) keeps the cell's end diffs."""
        def boom(*a):
            raise OSError(5, 'Input/output error')
        seq, e = self.stub_cell({'ok': 1, 'v': 1}, {'ok': 1, 'v': 1}, (), [('UNEXPLAINED', {'what': 'end diff'})],
                                end={'ok': True, 'changed': ['face']}, check_w=boom)
        self.assertIsInstance(e, OSError)
        self.assertEqual((seq.settled, seq.events['UNEXPLAINED']), (1, 1))

    def test_end_checks(self):
        """k01, k05, k06: internal errors on either side, a Sim2 replay mismatch and a real canonical file that does
        not parse to its program are each UNEXPLAINED."""
        SD = X.mods()['SD']
        text = 'import chargen as cg\n'
        good = SD.parse_program(text)

        def sides(same=True, prog=good, ie_real=(), ie_sim=()):
            rs = types.SimpleNamespace(kind='real', server=types.SimpleNamespace(
                export_text=lambda: text, doc=types.SimpleNamespace(program=lambda ns: prog),
                internal_errors=list(ie_real)))
            ss = types.SimpleNamespace(kind='sim', server=types.SimpleNamespace(
                verify_replay=lambda: (same, 'detail', None), internal_errors=list(ie_sim)))
            return rs, ss
        for kw, whats in (({}, []), ({'same': False}, ['Sim2 replay']),
                          ({'prog': [('skin.set_tone', {'tone': 0.5})]},
                           ['the real canonical file does not parse to its program']),
                          ({'ie_real': ['x']}, ['real internal errors']), ({'ie_sim': ['y']}, ['sim internal errors'])):
            seq = X.Sequence({'cells': []}, {}, None)
            self.assertEqual(seq.end_checks(*sides(**kw)), text)
            self.assertEqual([u['what'] for u in seq.unexplained], whats, kw)

    def test_run_cells_final_shot_and_the_s56_retry(self):
        """k04: final_shot only when the final render made a record. MU2: the S56 block's second face edit is
        re-issued once at half its delta when it did not move the face; s56_block_moved counts a move."""
        moved, still = {'ok': True, 'changed': ['face']}, {'ok': False}
        edit2 = {'kind': 's56', 'role': 'edit2', 'calls': [['face.adjust_nose_width', {'delta_mm': 0.25}]], 'ok': True,
                 'label': 'cell 3'}
        final = {'kind': 'final', 'calls': [['render', {'views': ['front'], 'tier': 'P0'}]], 'ok': True,
                 'label': 'cell 4'}
        for first, second, record, want in ((moved, None, True, (1, 0, True, [0.25])),
                                            (still, moved, False, (1, 1, False, [0.25, 0.125])),
                                            (still, still, True, (0, 1, True, [0.25, 0.125]))):
            seq = X.Sequence({'cells': [edit2, final]}, {}, None)
            seen = []

            def cell(cx, rs, ss, c, label=None, seq=seq, seen=seen, first=first, second=second, record=record):
                seen.append(c)
                if c['kind'] == 'final':
                    seq.shots.n['records'] += int(record)
                    return {'ok': True, 'changed': []}
                return first if len(seen) == 1 else second
            seq.cell = cell
            srv = types.SimpleNamespace(_used_q=0, budget=400)
            seq.run_cells(None, types.SimpleNamespace(server=srv), types.SimpleNamespace(server=srv))
            deltas = [c['calls'][0][1]['delta_mm'] for c in seen if c['kind'] == 's56']
            self.assertEqual((seq.checks.get('s56_block_moved', 0), seq.checks.get('s56_retry', 0), seq.final_shot,
                              deltas), want)
            if len(deltas) == 2:
                self.assertEqual(seen[1]['label'], 'cell 3 (half)')
        r1 = {'kind': 's56', 'role': 'render1', 'calls': [['render', {'views': ['front'], 'tier': 'P0'}]], 'ok': True,
              'label': 'cell 2'}
        for c, want in ((r1, 3), (dict(r1, role='camera'), 2)):   # MU2: the S56 renders get the harness top-up
            seq = X.Sequence({'cells': [c]}, {}, None)
            seq.cell = lambda *a, **k: {'ok': True, 'changed': []}
            a, b = types.SimpleNamespace(_used_q=8, budget=2), types.SimpleNamespace(_used_q=8, budget=2)
            seq.run_cells(None, types.SimpleNamespace(server=a), types.SimpleNamespace(server=b))
            self.assertEqual((a.budget, b.budget), (want, want), c['role'])

    def test_s56_block_is_small_and_marked(self):
        """MU2: every plan's S56 block is camera, edit1, render1, edit2, render2, its face edits inside
        S56_DELTA_FRAC of the per-call range."""
        ctx = fake_ctx()
        lo, hi = X.S56_DELTA_FRAC
        for i in range(40):
            plan = X.draw_plan('dev', i, ctx)
            block = [c for c in plan['cells'] if c['kind'] == 's56']
            self.assertEqual([c['role'] for c in block], ['camera', 'edit1', 'render1', 'edit2', 'render2'], i)
            for c in block:
                if c['role'].startswith('edit'):
                    (name, kw), = c['calls']
                    R = float(ctx['ranges'][name]['delta_mm']['range'][1])
                    self.assertTrue(lo * R - 1e-3 <= abs(kw['delta_mm']) <= hi * R + 1e-3, (i, name, kw))

    def test_start_stop_and_lanes_rc(self):
        """N1: 3 start refusals in a row stop a lane; SH2: the parent exits 0 only when every lane did."""
        self.assertEqual([bool(X.start_stop(n)) for n in range(5)], [False, False, False, True, True])
        for rcs, rc in (([0, 0], 0), ([0, -9], 1), ([0, 1], 1), ([-15], 1), ([], 1), ([0], 0)):
            self.assertEqual(X.lanes_rc(rcs), rc, rcs)

    def test_record_counts_light_check_and_spec_of(self):
        """N4: E04 and E18 are counted by their cause."""
        seq = X.Sequence({'cells': []}, {}, None)
        seq.record([('E04', {'via': 'light_check'}), ('E04', {'via': 'spec_of'}), ('E18', {'call': 'render',
                                                                                           'via': 'light_check'}),
                    ('E04', {})], 'x')
        self.assertEqual({k: v for k, v in seq.checks.items() if k.startswith('e')},
                         {'e04_light_check': 1, 'e04_spec_of': 1, 'e18_light_check': 1})

    @needs_expected
    def test_module_map(self):
        """SH3: the provenance covers Sim2 (make_example, dsl) through the loaded modules, and api.json and the
        cheatsheet."""
        X.mods()
        m = X.module_map()
        for p in ('design/primitives/make_example.py', 'design/primitives/dsl.py', 'scene_server/backend.py'):
            self.assertIn(p, m)
            self.assertEqual(m[p], X.file_sha256(os.path.join(X.ROOT, p)))
        prov = X.provenance()
        self.assertEqual(sorted(prov['extra_sha256']), ['design/primitives/api.json',
                                                         'design/primitives/cheatsheet.txt'])
        for p, h in prov['extra_sha256'].items():
            self.assertEqual(h, X.file_sha256(os.path.join(X.ROOT, p)), p)

    def test_draw_problems(self):
        """S8: only an r3a_dev draw, never a gen000-gen049 id."""
        good = {'kind': 'r3a_dev', 'people': [{'person_id': 'dev_0001'}, {'person_id': 'gen0451'}]}
        self.assertEqual(X.draw_problems(good), [])
        for bad in (dict(good, kind='r3a_test'), {'people': good['people']},
                    dict(good, people=[{'person_id': 'gen000'}]), dict(good, people=[{'person_id': 'x_gen049'}]),
                    dict(good, people=[{'person_id': 'gen049'}, {'person_id': 'dev_2'}]), dict(good, people=[]), None):
            self.assertTrue(X.draw_problems(bad), bad)
        self.assertEqual(X.draw_problems(dict(good, people=[{'person_id': 'gen050'}])), [])

    @needs_expected
    def test_expected_problems(self):
        """S6: a DRAFT list or a PENDING row is refused for a counted run."""
        with open(X.EXPECTED, encoding='utf-8') as f:
            d = json.load(f)
        self.assertEqual(X.expected_problems(), [])
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        saved = X.EXPECTED
        try:
            for bad in (dict(d, status='DRAFT (accepted as a draft)'), dict(d, status='accepted'),
                        dict(d, rows=d['rows'][:-1] + [dict(d['rows'][-1], ruling='PENDING a ruling')])):
                X.EXPECTED = os.path.join(tmp, 'p9.json')
                with open(X.EXPECTED, 'w', encoding='utf-8') as f:
                    json.dump(bad, f)
                self.assertTrue(X.expected_problems(), bad.get('status'))
        finally:
            X.EXPECTED = saved

    def test_lane_stop(self):
        """S5: a lane stops after 5 voids or exceptions in a row, or above its void cap."""
        self.assertEqual((X.void_cap_of(50, 1), X.void_cap_of(9, 6), X.void_cap_of(4, 1)), (2, 2, 0))
        for run_bad, n_void, cap, stop in ((5, 0, 2, True), (4, 0, 2, False), (0, 3, 2, True), (0, 2, 2, False),
                                           (6, 9, 9, True), (0, 1, 0, True)):
            self.assertEqual(bool(X.lane_stop(run_bad, n_void, cap)), stop, (run_bad, n_void, cap))

    def argv(self, *extra):
        return ['run', '--label', 'dev', '--sequences', '50', '--out', '/nonexistent/x1out', '--people', 'm.json',
                '--pool-state', 'p.json', '--template', 'mh:t'] + list(extra)

    def test_lane_command(self):
        """M5: a lane's command is the 'run' subcommand with this run's arguments, its lane and its share."""
        argv = self.argv('--lanes', 'auto', '--box', '--deadline-s', '900')
        args = X.build_parser().parse_args(argv)
        args.argv_run = argv[1:]
        cmd = X.lane_cmd(args, 1, 2, 25)
        self.assertEqual(cmd[3:5], [os.path.abspath(X.__file__), 'run'])
        a = X.build_parser().parse_args(cmd[4:])
        self.assertEqual((a.cmd, a.lane, a.lanes_n, a.sequences, a.label, a.box, a.deadline_s, a.lanes),
                         ('run', 1, 2, 25, 'dev', True, 900.0, 'auto'))

    def test_run_refuses_before_making_anything(self):
        """N4: the placement check runs before --out or the work folder is made; S5: --box needs --deadline-s."""
        base = tempfile.mkdtemp(dir='/var/tmp')          # off D: whatever TMPDIR is (synthetic: nothing is written)
        self.addCleanup(shutil.rmtree, base, True)
        out = os.path.join(base, 'not_made')
        argv = self.argv()
        argv[argv.index('/nonexistent/x1out')] = out
        args = X.build_parser().parse_args(argv)
        args.argv_run = argv[1:]
        with self.assertRaises(X.X1Error) as c:
            X.run(args)
        self.assertIn('--out', str(c.exception))
        self.assertFalse(os.path.exists(out))
        argv = self.argv('--box')
        args = X.build_parser().parse_args(argv)
        args.argv_run = argv[1:]
        with self.assertRaises(X.X1Error) as c:
            X.run(args)
        self.assertIn('--box needs --deadline-s', str(c.exception))

    def test_box_template(self):
        """The coordinator's ruling: on a box, --template is the job's CHARGEN_BOX_TEMPLATE, refused when it
        is unset or differs; BLENDER_USER_RESOURCES must be set (the converter's profile)."""
        keys = ('CHARGEN_BOX_TEMPLATE', 'BLENDER_USER_RESOURCES')
        saved = {k: os.environ.pop(k, None) for k in keys}
        try:
            tpl = 'mh:/root/m1v2/mh/template/mh01'
            box = types.SimpleNamespace(box=True, template=tpl)
            self.assertEqual(len(X.box_problems(box)), 2)
            os.environ['BLENDER_USER_RESOURCES'] = '/root/m1v2/profile'
            self.assertEqual(X.box_problems(box), ['--box: CHARGEN_BOX_TEMPLATE is unset (the R3a box job sets it)'])
            os.environ['CHARGEN_BOX_TEMPLATE'] = ''
            self.assertEqual(len(X.box_problems(types.SimpleNamespace(box=True, template=''))), 1)
            os.environ['CHARGEN_BOX_TEMPLATE'] = tpl
            self.assertEqual(X.box_problems(box), [])
            self.assertEqual(len(X.box_problems(types.SimpleNamespace(box=True, template='mh:/other/mh01'))), 1)
            del os.environ['BLENDER_USER_RESOURCES']
            self.assertEqual(len(X.box_problems(box)), 1)
            self.assertEqual(X.box_problems(types.SimpleNamespace(box=False, template='mh:/x')), [])
            argv = self.argv('--box', '--deadline-s', '900')
            argv[argv.index('mh:t')] = tpl
            args = X.build_parser().parse_args(argv)
            args.argv_run = argv[1:]
            os.environ['CHARGEN_BOX_TEMPLATE'] = 'mh:/other'
            with self.assertRaises(X.X1Error) as c:
                X.run(args)
            self.assertIn("--template is not the job's CHARGEN_BOX_TEMPLATE", str(c.exception))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_ref_pattern(self):
        """S1: '(ref d<N>)' only; a text too long for Episode.end's 300 characters has no exact matcher."""
        p = X.ref_pattern('scene: x')
        self.assertTrue(X.re.fullmatch(p, 'scene: x (ref d12)'))
        for t in ('scene: x (ref 12)', 'scene: x (ref d)', 'scene: x (ref d1) ', 'scene: y (ref d1)'):
            self.assertFalse(X.re.fullmatch(p, t), t)
        with self.assertRaises(X.X1Error):
            X.ref_pattern('x' * 290)


@needs_file(X.D_ROOT, 'the private data root (the lane spawn test keeps its folders there: the placement rule)')
class Lanes(unittest.TestCase):
    """M5: --lanes 2 spawns two lane processes that parse and reach lane() (synthetic inputs: each stops at
    load_inputs, after its lane log's first line)."""

    def test_two_lanes_spawn(self):
        """(Each lane prints its expected FileNotFoundError traceback: the synthetic pool state does not exist.)"""
        base = d_work_base()
        os.makedirs(base, exist_ok=True)
        work = tempfile.mkdtemp(prefix='x1lanes-', dir=base)
        self.addCleanup(shutil.rmtree, work, True)
        self.assertTrue(X.on_d(work))
        saved = (tempfile.tempdir, os.environ.get('TMPDIR'), os.environ.get('CHARGEN_SESSION_BASE'),
                 os.environ.pop('CHARGEN_DETAIL_LOG', None), X.shutil.which)
        tempfile.tempdir = work
        os.environ['TMPDIR'] = work
        os.environ['CHARGEN_SESSION_BASE'] = work
        X.shutil.which = lambda name: None                 # no nvidia-smi logger in a test
        try:
            out = os.path.join(work, 'out')
            argv = ['run', '--label', 'spawn', '--sequences', '2', '--out', out, '--people',
                    os.path.join(work, 'none', 'manifest.json'), '--pool-state', os.path.join(work, 'none', 'p.json'),
                    '--template', 'mh:/nonexistent', '--lanes', '2', '--screening', '--device', 'CPU']
            args = X.build_parser().parse_args(argv)
            args.argv_run = argv[1:]
            rc = X.run(args)
            self.assertNotEqual(rc, 2)                     # 2: argparse refused a lane's command (the M5 defect)
            self.assertEqual(rc, 1)                        # SH2: both lanes failed, so the parent fails
            markers = []
            for k in (0, 1):
                with open(os.path.join(out, f'lane{k}.log'), encoding='utf-8') as f:
                    self.assertIn(f'lane {k}/2 start: label spawn', f.read())
                with open(os.path.join(out, f'lane{k}.markers.jsonl'), encoding='utf-8') as f:
                    ms = [json.loads(x) for x in f if x.strip()]
                self.assertEqual([(m['event'], m['lane'], m['lanes']) for m in ms], [('start', k, 2)])
                markers += ms
            self.assertEqual(len({m['run'] for m in markers}), 1)          # one run id for the parent's lanes
            self.assertEqual(X.lane_problems(markers, []), {'a lane without its end marker': 2})
        finally:
            tempfile.tempdir, t, sb, dl, X.shutil.which = saved
            for key, v in (('TMPDIR', t), ('CHARGEN_SESSION_BASE', sb), ('CHARGEN_DETAIL_LOG', dl)):
                if v is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = v


@needs_sim2
class Child(unittest.TestCase):
    """M2: a rebuild child that crashes is an error (UNEXPLAINED), never a void (synthetic payload)."""

    def test_crashing_child(self):
        work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, work, True)
        out = X.run_child({'faces': {}}, work, timeout=300)
        self.assertEqual(out['error'], 'the rebuild child failed (rc 1)')
        self.assertIn('KeyError', out['stderr_tail'])
        self.assertNotIn('infra_cause', out)
        self.assertEqual(os.listdir(work), [])


# ============================================================================================== end to end (fakes)
# data_ok()'s inputs, each named (DRAW and POOL lie under X.D_ROOT)
@needs_file(DRAW, 'the R3a dev draw')
@needs_file(POOL, 'the pooled-mean start state')
@needs_dir('CHARGEN_MH_LIB', m0_common.B.MH_LIB, 'the MetaHuman library', ('face_model_presets.npz',))
@needs_dir('CHARGEN_E2_OUT', m0_common.B.E2_OUT, 'the face-control data built from the MetaHuman library',
           ('controls_anchored.npz',))
class EndToEndFake(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X.mods()
        import runner.r3a_render as RR
        RR.install_hook()
        base = d_work_base()
        os.makedirs(base, exist_ok=True)
        cls.work = tempfile.mkdtemp(prefix='x1e2e-', dir=base)
        assert os.path.realpath(cls.work).startswith('/data/'), cls.work
        assert os.stat(cls.work).st_dev == os.stat(X.D_ROOT).st_dev, cls.work
        cls.saved = (tempfile.tempdir, os.environ.get('CHARGEN_SESSION_BASE'), FakeRenderWorker.base)
        tempfile.tempdir = cls.work                   # any temp file of this class lands on D:
        os.environ['CHARGEN_SESSION_BASE'] = cls.work
        FakeRenderWorker.base = cls.work
        cls.cfg = fake_cfg()
        B = X.mods()['B']
        cls.mfst = B.load_hdri_manifest()
        cls.scrub = X.Scrub(cls.mfst.ids)
        fa = X.make_authority(cls.cfg['faces'], None, True)
        import hdri_rule
        st, _ = hdri_rule._h3_camera()
        people = sorted(k for k in cls.cfg['faces'] if k != 'r3a_pool_mean')
        cls.ctx = X.make_ctx(fa.controls(), cls.mfst.ids, people, True, tuple(st['band']) + (st['min_margin'],))

    @classmethod
    def tearDownClass(cls):
        tempfile.tempdir, sb, FakeRenderWorker.base = cls.saved
        if sb is None:
            os.environ.pop('CHARGEN_SESSION_BASE', None)
        else:
            os.environ['CHARGEN_SESSION_BASE'] = sb
        shutil.rmtree(cls.work, ignore_errors=True)

    def test_work_folder_is_on_d(self):
        self.assertTrue(X.on_d(self.work))
        self.assertTrue(os.path.realpath(tempfile.gettempdir()).startswith('/data/'))
        self.assertFalse(X.on_d('/var/tmp'))
        self.assertFalse(X.on_d('/tmp'))

    def run_seq(self, i, label='fake'):
        plan = X.draw_plan(label, i, self.ctx)
        return plan, X.run_one(plan, self.cfg, self.mfst.ids, self.scrub, start_worker=FakeRenderWorker,
                               rebuild=in_process_rebuild)

    def test_sequences_pass_with_fakes(self):
        ev = collections.Counter()
        chk = collections.Counter()
        cov = collections.Counter()
        n = int(os.environ.get('X1_FAKE_N', '12'))
        label = os.environ.get('X1_FAKE_LABEL', 'fake')
        for i in range(n):
            plan, row = self.run_seq(i, label)
            self.assertIsNone(row['void'], (i, row['void']))
            self.assertEqual(row['n_unexplained'], 0, (i, json.dumps(row['unexplained'], indent=1)[:4000]))
            ev.update(row['events'])
            chk.update(row['checks'])
            cov.update(row['coverage'])
            for hid in self.mfst.ids:
                self.assertNotIn(hid, json.dumps(row))
            # MU2: S56 is counted for every sequence whose block moved the face; with the fakes, all
            self.assertEqual(row['checks'].get('s56_block_moved'), 1, (i, row['checks']))
            self.assertGreaterEqual(row['checks'].get('s56', 0), 1, (i, row['checks']))
        print('\nfake end-to-end:', n, 'sequences; events', dict(ev), '; checks', dict(chk), flush=True)
        self.assertGreaterEqual(chk['rebuild'], n)
        self.assertGreaterEqual(chk['camera_leg'], n)
        self.assertGreaterEqual(chk['s56'], n)
        self.assertGreater(chk['w8'], n)

    def test_an_injected_diff_is_caught(self):
        """A real-side reply changed by one character, a shot field and a digest: each is UNEXPLAINED."""
        orig = X.Side.handle

        def bad(self_, name, kw):
            r = orig(self_, name, kw)
            if self_.kind == 'real' and name in ('doc.get', 'budget'):
                r = {'error': r['error'] + '.'} if 'error' in r else dict(r, v=r['v'] + 1)
                injected.append(name)
            return r
        injected = []
        X.Side.handle = bad
        try:
            hit = 0
            for i in range(40):
                plan = X.draw_plan('inject', i, self.ctx)
                calls = [n for c in plan['cells'] for n, _ in c['calls']]
                if 'budget' not in calls and 'doc.get' not in calls:
                    continue
                injected.clear()
                _p, row = self.run_seq(i, 'inject')
                if row['void']:                  # an infrastructure fault (memory, D:): not evidence either way
                    continue
                self.assertTrue(injected, i)
                self.assertGreater(row['n_unexplained'], 0, i)
                hit += 1
                if hit >= 2:
                    break
            self.assertGreaterEqual(hit, 1)
        finally:
            X.Side.handle = orig
        orig_rb = in_process_rebuild

        def rb_bad(payload):
            out = orig_rb(payload)
            out['digests'] = dict(out['digests'], face_W='0' * 64)
            out['shot'] = dict(out['shot'], eps=(out['shot'].get('eps') or 0.0) + 1e-9)
            return out
        plan = X.draw_plan('fake', 0, self.ctx)
        row = X.run_one(plan, self.cfg, self.mfst.ids, self.scrub, start_worker=FakeRenderWorker, rebuild=rb_bad)
        self.assertIsNone(row['void'], row['void'])
        whats = [u['what'] for u in row['unexplained']]
        self.assertIn('rebuild digests differ', whats)
        self.assertIn('rebuilt shot record differs', whats)


    # ---- review M1-M3, S1 on the fake end-to-end path (the reviewer's fault injections)
    def whats(self, row):
        return [str(u.get('what')) for u in row['unexplained']]

    def test_a_build_fault_is_unexplained_not_void(self):
        """M1: a Blender-side build failure (fault 'worker') in the 2nd materialize is UNEXPLAINED; no void."""
        B = X.mods()['B']

        class FaultOnSecond(FakeRenderWorker):
            n_mat = 0

            def call(self, op, blobs=(), timeout=None, **kw):
                if op == 'materialize':
                    FaultOnSecond.n_mat += 1
                    if FaultOnSecond.n_mat == 2:
                        raise B.WorkerError('materialize: KeyError: simulated build failure', fault='worker')
                return super().call(op, blobs, timeout, **kw)
        plan = X.draw_plan('rvfault', 0, self.ctx)
        row = X.run_one(plan, self.cfg, self.mfst.ids, self.scrub, start_worker=FaultOnSecond,
                        rebuild=in_process_rebuild)
        self.assertIsNone(row['void'])
        self.assertGreater(row['n_unexplained'], 0)
        self.assertIn('real build fault', self.whats(row))

    def test_a_genuine_fault_voids_and_keeps_earlier_diffs(self):
        """M1: a genuine infrastructure fault (gpu_oom) voids; every diff recorded before the faulting call is kept."""
        B = X.mods()['B']

        class OomOnThird(FakeRenderWorker):
            n_mat = 0

            def call(self, op, blobs=(), timeout=None, **kw):
                if op == 'materialize':
                    OomOnThird.n_mat += 1
                    if OomOnThird.n_mat == 3:
                        raise B.WorkerInfraError('materialize: infrastructure fault (gpu_oom)', kind='gpu_oom')
                return super().call(op, blobs, timeout, **kw)
        orig = X.Sequence.cell

        def marked(self_, cx, rs, ss, cell, label=None):           # one artificial diff at each cell's start
            self_.record([('UNEXPLAINED', {'what': 'injected'})], 'inject')
            return orig(self_, cx, rs, ss, cell, label)
        X.Sequence.cell = marked
        try:
            plan = X.draw_plan('rvoom', 0, self.ctx)
            row = X.run_one(plan, self.cfg, self.mfst.ids, self.scrub, start_worker=OomOnThird,
                            rebuild=in_process_rebuild)
        finally:
            X.Sequence.cell = orig
        self.assertEqual(row.get('void_kind'), 'infra:gpu_oom', row['void'])
        self.assertGreaterEqual(row['unexplained_before_void'], 1)
        self.assertEqual(row['unexplained_before_void'], self.whats(row).count('injected'))

    def test_a_render_failed_voids_only_with_an_allowed_cause(self):
        """SH1, end to end: the second live render fails (render_failed, not retryable). With a lost
        device in its worker detail the sequence is VOID (infra:render_failed); with a plain Blender error it is
        UNEXPLAINED "real render fault" and the sequence runs to its end."""
        B = X.mods()['B']

        class RfOnSecond(FakeRenderWorker):
            n = 0
            text = ''

            def call(self, op, blobs=(), timeout=None, **kw):
                if op == 'render':
                    RfOnSecond.n += 1
                    if RfOnSecond.n == 2:
                        raise B.WorkerInfraError('render: infrastructure fault (render_failed)', kind='render_failed',
                                                 retryable=False, detail=RfOnSecond.text)
                return super().call(op, blobs, timeout, **kw)
        for text, void in (('render: RuntimeError: Device lost (simulated)', 'infra:render_failed'),
                           ('render: RuntimeError: Error: Cannot render, no camera (simulated)', None)):
            RfOnSecond.n, RfOnSecond.text = 0, text
            row = X.run_one(X.draw_plan('rvrf', 0, self.ctx), self.cfg, self.mfst.ids, self.scrub,
                            start_worker=RfOnSecond, rebuild=in_process_rebuild)
            self.assertGreaterEqual(RfOnSecond.n, 2, text)
            self.assertEqual(row.get('void_kind'), void, (text, row['void']))
            if void is None:
                self.assertIsNone(row['void'])
                self.assertIn('real render fault', self.whats(row))
                self.assertEqual(row['checks'].get('rebuild'), 1)          # the sequence ran to its end
            else:
                self.assertNotIn('real render fault', self.whats(row))

    def light_check_worker(self, first_only=False):
        B = X.mods()['B']
        lct = X.light_check_text()

        class LctEnv(FakeRenderWorker):
            """The worker's light check refuses every new env build (WorkerRefused with LIGHT_CHECK_TEXT); first_only:
            only the first env it is asked to build (a person's own env; the studio-rig fallback then builds)."""
            refused_key = None

            def call(self, op, blobs=(), timeout=None, **kw):
                if op == 'materialize':
                    for sp in kw['specs']:
                        if sp['part'] == 'env' and self.keys.get('env') != sp['key']:
                            if LctEnv.refused_key is None:
                                LctEnv.refused_key = sp['key']
                            if not first_only or sp['key'] == LctEnv.refused_key:
                                raise B.WorkerRefused('materialize: env: the light check refused it (simulated)',
                                                      agent_text=lct)
                return super().call(op, blobs, timeout, **kw)
        return LctEnv

    def test_a_light_check_start_refusal_is_an_explained_end(self):
        """M3 and S1: a pool start whose env the light check refuses at commit is E04 (the real '(ref d<N>)' text) and
        ends the sequence as an explained start refusal, never a void; in a screening run a person start whose own env
        is refused falls back to the studio rig (then a commit) and runs on; in a counted run it ends as an
        explained person-start refusal."""
        i = next(k for k in range(400) if X.draw_plan('rvstart', k, self.ctx)['start']['kind'] == 'pool')
        row = X.run_one(X.draw_plan('rvstart', i, self.ctx), self.cfg, self.mfst.ids, self.scrub,
                        start_worker=self.light_check_worker(), rebuild=in_process_rebuild)
        self.assertIsNone(row['void'])
        self.assertEqual(row.get('start_refused'), {'kind': 'pool', 'explained': True}, self.whats(row))
        self.assertEqual((row['n_unexplained'], row['events'].get('E04', 0)), (0, 1), self.whats(row))
        i = next(k for k in range(400) if X.draw_plan('rvstart', k, self.ctx)['start']['kind'] == 'person')
        row = X.run_one(X.draw_plan('rvstart', i, self.ctx), self.cfg, self.mfst.ids, self.scrub,
                        start_worker=self.light_check_worker(first_only=True), rebuild=in_process_rebuild)
        self.assertIsNone(row['void'])
        self.assertNotIn('start_refused', row)
        self.assertEqual(row['checks'].get('start_env_fallback'), 1)
        self.assertGreaterEqual(row['events'].get('E04', 0), 1)
        self.assertEqual(row['n_unexplained'], 0, self.whats(row))
        # ruled 17 Nov: a counted run takes no fallback; the same start is an explained person-start refusal
        row = X.run_one(X.draw_plan('rvstart', i, self.ctx), self.cfg, self.mfst.ids, self.scrub, counted=True,
                        start_worker=self.light_check_worker(first_only=True), rebuild=in_process_rebuild)
        self.assertIsNone(row['void'])
        self.assertIs(row['start_fallback'], False)
        self.assertEqual(row.get('start_refused'), {'kind': 'person', 'explained': True}, self.whats(row))
        self.assertNotIn('start_env_fallback', row['checks'])
        self.assertEqual((row['n_unexplained'], row['events'].get('E04', 0)), (0, 1), self.whats(row))

    def test_rebuild_failures_are_unexplained(self):
        """M2: the rebuild pair's light check refusing the live env, or its worker failing to begin, is UNEXPLAINED
        (the same through the in-process hook as through the child), never a void."""
        lct_env = self.light_check_worker()

        def rb_lct(payload):
            out = X.rebuild_core(json.loads(json.dumps(payload)), lct_env)
            out['pid'] = 0
            return out

        class NoBegin(FakeRenderWorker):
            def call(self, op, blobs=(), timeout=None, **kw):
                if op == 'begin':
                    raise RuntimeError('simulated: the worker cannot begin')
                return super().call(op, blobs, timeout, **kw)

        def rb_nobegin(payload):
            out = X.rebuild_core(json.loads(json.dumps(payload)), NoBegin)
            out['pid'] = 0
            return out
        for rb, label in ((rb_lct, 'rvrb'), (rb_nobegin, 'rvrb2')):
            row = X.run_one(X.draw_plan(label, 0, self.ctx), self.cfg, self.mfst.ids, self.scrub,
                            start_worker=FakeRenderWorker, rebuild=rb)
            self.assertIsNone(row['void'], label)
            self.assertIn('rebuild refused', self.whats(row), label)
            self.assertEqual(row['blocked_label_opens'], {'live': 0, 'rebuild': 0})

    def test_rows_carry_provenance_and_label_opens(self):
        """S6, S7: every row carries one provenance and its blocked label opens (0)."""
        _p, row = self.run_seq(1, 'prov')
        self.assertEqual(set(row['provenance']), {'x1real_sha256', 'p9_json_sha256', 'code_sha256', 'code_files',
                                                  'code_files_skipped', 'head', 'dirty', 'extra_sha256'})
        self.assertGreater(row['provenance']['code_files'], 100)
        self.assertEqual(row['provenance']['p9_json_sha256'], X.file_sha256(X.EXPECTED))
        self.assertEqual((row['blocked_label_opens'], row['label_hook']), ({'live': 0, 'rebuild': 0}, True))

if __name__ == '__main__':
    unittest.main()
