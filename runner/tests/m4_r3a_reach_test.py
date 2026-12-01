"""P26a: R3a's reachability count (runner/r3a_reach.py, and Builder.draw_block's 'reach'); coordinator ruling of 16 Nov
2026: count the targets whose per-feature gap from the start (clamped to the api range) needs an edit the label-free
guard refuses on the start face; flag only, never drop or replace; any flag stops the block.

Units (no data): grid, side_edge on stand-in probes (one refusal edge, a refusal that passes again, all pass, a refusal
only at the range end), flags (clamping, signs, an edge of None, exactly at the edge), reach_summary's refusals.
Stop path (pinned data on D:, no Blender): a stand-in count flagging one of two drawn targets: the stop marker and the
manifest (with 'stopped') are written once, both targets stay, BlockStopped is raised, the CLI exits 5; release (from
target.json, no manifest argument) and start_face_ref refuse from the block folder, and a later --first k draw into
the folder refuses before drawing and changes nothing (review MUST 1). The edge-cache key: each input changes it.
Real count (pinned data on D:): the default ReachRunner on a 3-person block, refusals by the server's rule with the
shared label-free guard (R3aFaceAuthority.evaluate): counts, the start is T-START's pooled mean,
the edge cache is written once, used on a second count and refused when its key is altered; no label file is opened
(the count's own process audits itself; this process is audited too). Every ledger is a fake under this test's temp
folder (RUNNER_TEST_TMP, else a new system temp folder). Prints nothing per person.

    cd procedural-heads && RUNNER_TEST_TMP=... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_reach_test.py
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import unittest.mock

sys.dont_write_bytecode = True
BLAS1 = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
LABEL_PATHS = ('presets_meta', 'u9_labels', '/identities/PR', 'pool_cache', 'quarantine')
OPENED = []


def _hook(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0])
        if any(x in p for x in LABEL_PATHS) or ('/identities/' in p and p.endswith('state.json')):
            OPENED.append(p)


sys.addaudithook(_hook)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
_base = os.environ.get('RUNNER_TEST_TMP')
if _base:
    os.makedirs(_base, exist_ok=True)
TMP = os.path.realpath(tempfile.mkdtemp(prefix='p26a_reach_', dir=_base or None))
os.environ['CHARGEN_LEDGER'] = os.path.join(TMP, 'no_ledger_here', 'block_ledger.json')
assert not (TMP + os.sep).startswith(os.path.realpath(ROOT) + os.sep)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import runner.r3a_faces as F  # noqa: E402
import runner.r3a_markers as M  # noqa: E402
import runner.r3a_reach as R  # noqa: E402
import runner.r3a_target as T  # noqa: E402

DEV = 'dev30600-dev30624'
# the start the count runs from: since the S2 pin start_of START_PERSON (before it, dccd7bc3..., the v2 mean)
START_SHA = 'bb90cafac794264d7c35796778057cc8468d6de6b3e351b43b34773272893e07'
DATA = os.path.isdir('/data/chargen_data')
PROBE = 'p26a_presets_meta_probe'                   # a temp folder name with a label-path word (the hook's test)


def fake_ledger(d):
    SG = T.dep('split_guard')
    SG.LEDGER = os.environ['CHARGEN_LEDGER']
    path = os.path.join(d, 'block_ledger.json')
    with open(path, 'w') as f:
        json.dump({'version': 1, 'about': 'P26a test ledger', 'uses': [], 'exclusions': [],
                   'blocks': [{'block': DEV, 'split': 'dev', 'lo': 30600, 'hi': 30624, 'kind': 'r3a_dev',
                               'use_n': 20, 'assigned_to': 'R3a', 'note': 'P26a test fixture, not a ledger entry'},
                              {'block': 'dev30000-dev30199', 'split': 'dev', 'lo': 30000, 'hi': 30199,
                               'kind': 'r3a_trn', 'use_n': 180, 'assigned_to': 'R3a',
                               'note': 'P26b test fixture (the S2 start person\'s block), not a ledger entry'}]}, f)
    run = SG.claim(DEV, M.TEST, 'R3a', ledger_path=path)['run']
    rf = os.path.join(d, 'run')
    with open(rf, 'w') as f:
        f.write(run + '\n')
    return path, rf


def use_ledger(cls, led):
    """The S2 pin: the start is the start person, redrawn through split_guard's default ledger (its r3a_trn
    block), in this process and in the count's child (CHARGEN_LEDGER): point both at the class's fake ledger."""
    SG = T.dep('split_guard')
    for p in (unittest.mock.patch.object(SG, 'LEDGER', led),
              unittest.mock.patch.dict(os.environ, {'CHARGEN_LEDGER': led})):
        p.start()
        cls.addClassCleanup(p.stop)


def result(n, flagged=(), **kw):
    r = {'version': 'r3a_reach_v2', 'guard': 'test stand-in', 'start_sha256': '0' * 64, 'edges_key_sha256': '1' * 64,
         'n_targets': n, 'n_flagged': len({x['person_id'] for x in flagged}), 'flagged': list(flagged),
         'gaps_outside_api_range': 0, 'flagged_opens': 0, 'edges': {}}
    r.update(kw)
    return r


class FakeProbe:
    def __init__(self, refused):
        self.refused, self.n = refused, 0

    def __call__(self, f, delta):
        self.n += 1
        return ('flips' if self.refused(delta) else ''), 1.05 * delta


class Units(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(R.grid(1.0, 0.25), [0.25, 0.5, 0.75, 1.0])
        self.assertEqual(R.grid(2.46, 0.25)[-3:], [2.0, 2.25, 2.46])
        self.assertEqual(R.grid(0.1, 0.25), [0.1])

    def test_side_edge(self):
        e = R.side_edge(FakeProbe(lambda d: d > 2.03), 'x', +1, 2.46)
        self.assertTrue(2.02 <= e['edge_mm'] <= 2.03, e)
        self.assertTrue(e['first_refused_mm'] - e['edge_mm'] <= 0.01 + 1e-9, e)
        self.assertAlmostEqual(e['move_mm'], round(1.05 * e['edge_mm'], 4), places=3)
        self.assertEqual((e['refused_by'], e['passes_again']), ('flips', False))
        e = R.side_edge(FakeProbe(lambda d: d < -1.1), 'x', -1, -2.46)              # the minus side
        self.assertTrue(-1.1 <= e["edge_mm"] <= -1.09, e)
        e = R.side_edge(FakeProbe(lambda d: 1.1 < d < 1.6), 'x', +1, 2.46)          # passes again past a refusal
        self.assertTrue(1.09 <= e['edge_mm'] <= 1.1 and e['passes_again'], e)
        e = R.side_edge(FakeProbe(lambda d: False), 'x', +1, 2.46)                 # the whole range passes
        self.assertEqual((e['edge_mm'], e['move_mm'], e['passes_again']), (None, None, False))
        e = R.side_edge(FakeProbe(lambda d: d > 2.4), 'x', +1, 2.46)               # refused only at the range end
        self.assertTrue(2.39 <= e['edge_mm'] <= 2.4, e)
        e = R.side_edge(FakeProbe(lambda d: d > 0), 'x', +1, 2.46)                 # every step refused
        self.assertEqual((e['edge_mm'], e['move_mm']), (0.0, 0.0))

    def test_flags(self):
        ranges = {'a': (-2.0, 2.0), 'b': (-1.0, 1.0)}
        none = {'edge_mm': None, 'move_mm': None}
        edge = {'a': {'+': {'edge_mm': 1.5, 'move_mm': 1.6}, '-': none},
                'b': {'+': none, '-': {'edge_mm': -0.5, 'move_mm': -0.4}}}
        start = {'a': 10.0, 'b': 5.0}
        targets = [{'a': 11.5, 'b': 5.0},           # exactly at the edge: passes; no gap
                   {'a': 11.6, 'b': 4.4},           # both flagged
                   {'a': 13.0, 'b': 6.5},           # a clamped to 2.0 (flagged); b outside, its side has no edge
                   {'a': 7.0, 'b': 5.2}]            # a outside on the side with no edge
        fl, outside = R.flags(start, targets, ranges, edge)
        self.assertEqual(fl, [(1, 'a', '+', 1.6), (1, 'b', '-', -0.6), (2, 'a', '+', 2.0)])
        self.assertEqual(outside, 3)

    def test_edge_key(self):
        # review SHOULD 1 / X3: every input of the edges is in the key, the code shas included
        base = dict(start_sha256='0' * 64, guard_pins={'a': 1}, ranges={'x': (-1.0, 1.0)}, step=0.25, fine=0.01,
                    code={'backend.py': '1' * 64, 'r3a_reach.py': '2' * 64})
        k0, s0 = R.edge_key(**base)
        self.assertEqual(k0.get('code'), base['code'])
        for name, v in (('start_sha256', '9' * 64), ('guard_pins', {'a': 2}), ('ranges', {'x': (-1.0, 2.0)}),
                        ('step', 0.5), ('fine', 0.02), ('code', dict(base['code'], **{'backend.py': '3' * 64})),
                        ('code', dict(base['code'], **{'controls_anchored.npz': '4' * 64}))):
            self.assertNotEqual(R.edge_key(**dict(base, **{name: v}))[1], s0, name)

    def test_read_cache(self):
        d = tempfile.mkdtemp(prefix='kc_', dir=TMP)
        key, ksha = R.edge_key('0' * 64, {}, {}, 0.25, 0.01, {'backend.py': '1' * 64})
        self.assertEqual(R.read_cache(d, key, ksha), (None, os.path.join(d, f'key_{ksha[:16]}', 'edges.json')))
        os.makedirs(os.path.join(d, f'key_{ksha[:16]}'))
        with open(os.path.join(d, f'key_{ksha[:16]}', 'edges.json'), 'wb') as f:
            f.write(R.canon({'key': key, 'edges': {'e': 1}}))
        self.assertEqual(R.read_cache(d, key, ksha)[0], {'e': 1})
        other = dict(key, code={'backend.py': '5' * 64})                     # a stale file under this key's name
        with self.assertRaises(SystemExit):
            R.read_cache(d, other, ksha)

    def test_refused_by(self):
        P = 'face: the edited face fails its guards ({}); the call changed nothing'
        for inner, want in (('G3 11 flipped triangles (its base has 0)', 'flips'),
                            ("G1 2 edges under 0.25x the presets' minimum", 'edge'),
                            ('G2 predicted blink 15.2 > 14.85', 'blink'),
                            ('G3 4 eye-region edges under 0.5x (its base has 0)', 'eye_edges'),
                            ('v1 guard near_preset', 'v1_near_preset'),
                            ("v1 guard layout; G1 1 edges under 0.25x the presets' minimum", 'v1_layout+edge'),
                            ('something new', 'other')):
            self.assertEqual(R.refused_by(P.format(inner)), want, inner)

    def test_label_open(self):
        for p in ('/x/presets_meta.json', '/x/u9_labels/a', '/d/identities/PR/PR_A/state.json', '/x/pool_cache.npz',
                  '/x/quarantine/a', '/d/identities/identity_v21/L2_0078/state.json'):
            self.assertTrue(R.label_open(p), p)
        for p in ('/tmp/out/dev30600/state.json', '/d/identities/identity_v21/table.json'):
            self.assertFalse(R.label_open(p), p)

    def test_reach_summary(self):
        pids = ['dev30600', 'dev30601']
        flagged = [{'person_id': 'dev30601', 'feature': 'eye_width', 'sign': '+', 'edit_mm': 2.3}]
        s = T.reach_summary(result(2, flagged), pids)
        self.assertEqual((s['n_flagged'], s['flagged_people']), (1, ['dev30601']))
        self.assertEqual(s['flagged_pairs'], [{'person_id': 'dev30601', 'feature': 'eye_width', 'sign': '+'}])
        self.assertNotIn('edit_mm', json.dumps(s))                                 # no face number in the manifest
        for bad in (result(2, version='r3a_reach_v0'), result(2, flagged_opens=1), result(3),
                    result(2, [{'person_id': 'dev30699', 'feature': 'eye_width', 'sign': '+'}]),
                    result(2, flagged, n_flagged=0), {**result(2), 'flagged': 'none'}):
            with self.assertRaises(T.TargetError):
                T.reach_summary(bad, pids)


@unittest.skipUnless(DATA, 'needs the data root: /data/chargen_data is missing (the people draw reads the pinned v2.1 '
                           'MetaHuman library there)')
class StopPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(prefix='stop_', dir=TMP)
        cls.led, cls.rf = fake_ledger(cls.d)
        use_ledger(cls, cls.led)
        cls.flag = [{'person_id': 'dev30601', 'feature': 'eye_width', 'sign': '+', 'edit_mm': 2.3}]
        cls.out = os.path.join(cls.d, 'out')
        cls.b = T.Builder(DEV, cls.rf, cls.led, cls.out, reach=lambda pp, smp: result(2, cls.flag))
        try:
            cls.b.draw_block(first=2)
            cls.raised = None
        except T.BlockStopped as e:
            cls.raised = str(e)
        with open(os.path.join(cls.out, 'manifest.json'), 'rb') as f:
            cls.mfst = json.loads(f.read())

    def test_stopped_and_nothing_dropped(self):
        self.assertIsNotNone(self.raised)
        self.assertIn('flags 1 of 2', self.raised)
        self.assertEqual(self.mfst['stopped']['by'], 'reach')
        self.assertEqual([p['person_id'] for p in self.mfst['people']], ['dev30600', 'dev30601'])
        self.assertEqual(self.mfst['reach']['flagged_people'], ['dev30601'])
        self.assertTrue(os.path.exists(os.path.join(self.out, 'dev30601', 'target.json')))
        with open(os.path.join(self.out, 'reach.json'), 'rb') as f:
            self.assertEqual(json.loads(f.read())['n_flagged'], 1)

    def test_stop_marker(self):
        self.assertTrue(os.path.isfile(os.path.join(self.out, T.STOP_FILE)))
        with open(os.path.join(self.out, T.STOP_FILE), 'rb') as f:
            mk = json.loads(f.read())
        self.assertEqual((mk['by'], mk['flagged_people'], mk['n_targets']), ('reach', ['dev30601'], 2))

    def test_release_refuses_a_stopped_block(self):
        # from target.json with no manifest argument: the block folder is read (before the gate or the ledger)
        for pid in ('dev30600', 'dev30601'):                          # the unflagged person too: the block stopped
            with open(os.path.join(self.out, pid, 'target.json'), 'rb') as f:
                rec = json.loads(f.read())
            with self.assertRaises(Exception) as cm:
                T.release_target(rec, [], None, None, self.out)
            self.assertIsInstance(cm.exception, T.BlockStopped)

    def test_start_face_ref_refuses_a_stopped_block(self):
        pool = {'licence_tag': M.LICENCE_TAG, 'meta': M.meta(face_state_sha256=START_SHA, recipe_sha256='1' * 64)}
        with self.assertRaises(Exception) as cm:
            T.start_face_ref(pool, None, None, 'dev30600', self.out)
        self.assertIsInstance(cm.exception, T.BlockStopped)

    def test_a_marker_alone_stops(self):
        # a partial draw (the marker, no manifest) still refuses release and start
        d = tempfile.mkdtemp(prefix='marker_', dir=self.d)
        shutil.copytree(os.path.join(self.out, 'dev30600'), os.path.join(d, 'dev30600'))
        shutil.copy(os.path.join(self.out, T.STOP_FILE), d)
        with open(os.path.join(d, 'dev30600', 'target.json'), 'rb') as f:
            rec = json.loads(f.read())
        for fn, a in ((T.release_target, (rec, [], None, None, d)), (T.start_face_ref, ({}, None, None, 'dev30600', d))):
            with self.assertRaises(Exception) as cm:
                fn(*a)
            self.assertIsInstance(cm.exception, T.BlockStopped)

    def test_a_later_draw_cannot_clear_the_stop(self):
        def snap():
            out = {}
            for dp, _dn, fn in os.walk(self.out):
                for n in fn:
                    with open(os.path.join(dp, n), 'rb') as f:
                        out[os.path.relpath(os.path.join(dp, n), self.out)] = hashlib.sha256(f.read()).hexdigest()
            return out
        before = snap()
        calls = []
        b = T.Builder(DEV, self.rf, self.led, self.out, reach=lambda pp, smp: calls.append(1) or result(1))
        with self.assertRaises(T.TargetError) as cm:
            b.draw_block(first=1)                                      # stops before the flagged person
        self.assertIsInstance(cm.exception, T.BlockStopped)
        self.assertIn('holds the stop marker', str(cm.exception))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = T.main(['draw', '--block', DEV, '--runid-file', self.rf, '--ledger', self.led, '--first', '1',
                         '--out', self.out, '--reach-cache', os.path.join(self.d, 'rc_later')])
        self.assertEqual(rc, T.REACH_STOP_EXIT)
        self.assertEqual((snap(), calls), (before, []))                # nothing drawn, written or counted

    def test_a_finished_draw_refuses_another(self):
        d = tempfile.mkdtemp(prefix='clean_', dir=self.d)
        b = T.Builder(DEV, self.rf, self.led, d, reach=lambda pp, smp: result(1))
        mfst, _ = b.draw_block(first=1)
        self.assertNotIn('stopped', mfst)
        self.assertFalse(os.path.exists(os.path.join(d, T.STOP_FILE)))
        with open(os.path.join(d, 'manifest.json'), 'rb') as f:
            raw = f.read()
        with self.assertRaises(T.TargetError) as cm:
            b.draw_block(first=1)
        self.assertIn('holds a finished draw', str(cm.exception))      # refused before anything is drawn
        with open(os.path.join(d, 'manifest.json'), 'rb') as f:
            self.assertEqual(f.read(), raw)
        det = mfst.get('determinism')                                    # review SHOULD 5
        self.assertIsInstance(det, dict)
        self.assertEqual({k: det['env'][k] for k in BLAS1}, BLAS1)
        self.assertEqual(det['blas']['threads'], 1)
        self.assertTrue(det['blas']['core'])
        self.assertTrue(det['cpu_model'])

    def test_first_below_one(self):
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(T.TargetError) as cm:
                T.Builder(DEV, self.rf, self.led, os.path.join(self.d, 'never'),
                          reach=lambda pp, smp: result(1)).draw_block(first=bad)
            self.assertIn('first must be a whole number', str(cm.exception), bad)
        self.assertFalse(os.path.exists(os.path.join(self.d, 'never', 'manifest.json')))

    def test_runner_checks_its_start(self):
        fake = os.path.join(self.d, 'fake_reach.py')
        with open(fake, 'w') as f:
            f.write('import json\nprint(json.dumps({"version": "r3a_reach_v2", "start_sha256": "0" * 64}))\n')
        real = T.REACH_PY
        T.REACH_PY = fake
        try:
            with self.assertRaises(Exception) as cm:
                T.ReachRunner(os.path.join(self.d, 'rc_fake'))(os.path.join(self.out, 'reach_people.json'),
                                                               self.b.sampler)
        finally:
            T.REACH_PY = real
        self.assertIsInstance(cm.exception, T.TargetError)
        self.assertIn('another start face', str(cm.exception))

    def test_runner_child_env(self):
        # review SHOULD 3: the count's process runs one BLAS thread whatever the caller's environment holds
        fake = os.path.join(self.d, 'env_reach.py')
        with open(fake, 'w') as f:
            f.write('import hashlib, json, os, sys\n'
                    'start = sys.argv[sys.argv.index("--start") + 1]\n'
                    'sha = hashlib.sha256(open(start, "rb").read()).hexdigest()\n'
                    'print(json.dumps({"version": "r3a_reach_v2", "start_sha256": sha, "env": {k: os.environ.get(k) '
                    'for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}))\n')
        real, saved = T.REACH_PY, {k: os.environ.get(k) for k in BLAS1}
        T.REACH_PY = fake
        try:
            for k in BLAS1:
                os.environ[k] = '16'
            got = T.ReachRunner(os.path.join(self.d, 'rc_env'))(os.path.join(self.out, 'reach_people.json'),
                                                                self.b.sampler)
        finally:
            T.REACH_PY = real
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual(got['env'], BLAS1)

    def test_cli_exits_5(self):
        real = T.ReachRunner
        flag = self.flag

        class Flagging(real):
            def __call__(self, people_path, sampler):
                return result(2, flag)
        T.ReachRunner = Flagging
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = T.main(['draw', '--block', DEV, '--runid-file', self.rf, '--ledger', self.led, '--first', '2',
                             '--out', os.path.join(self.d, 'cli_out'), '--reach-cache', os.path.join(self.d, 'rc')])
        finally:
            T.ReachRunner = real
        self.assertEqual(rc, T.REACH_STOP_EXIT)
        self.assertIn('stopped', json.loads(buf.getvalue().strip().splitlines()[-1]))


@unittest.skipUnless(DATA, 'needs the data root: /data/chargen_data is missing (the people draw reads the pinned v2.1 '
                           'MetaHuman library there)')
class RealCount(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(prefix='real_', dir=TMP)
        led, rf = fake_ledger(cls.d)
        use_ledger(cls, led)
        cls.out = os.path.join(cls.d, 'out')
        cls.b = T.Builder(DEV, rf, led, cls.out)
        cls.mfst, _recs = cls.b.draw_block(first=3)
        cls.cache = os.path.join(cls.d, 'r3a_reach_cache', 'start_' + START_SHA[:16])
        with open(os.path.join(cls.out, 'reach.json'), 'rb') as f:
            cls.res = json.loads(f.read())

    def test_counts(self):
        r = self.mfst['reach']
        self.assertEqual((r['version'], r['n_targets'], r['flagged_opens']), ('r3a_reach_v2', 3, 0))
        self.assertEqual(r['n_flagged'], len(r['flagged_people']))
        self.assertEqual(r['n_flagged'], 0)                     # the checkpoint's first 3 (0 of 20 flagged there)
        self.assertNotIn('stopped', self.mfst)
        self.assertEqual(r['start_sha256'], START_SHA)
        self.assertNotIn('edges_cached', self.res)

    def test_edges(self):
        e = self.res['edges']
        self.assertEqual(sorted(e), sorted(['jaw_width', 'chin_height', 'philtrum_length', 'nose_length',
                                            'eye_spacing', 'eye_width', 'eye_height', 'upper_lip_height',
                                            'lower_lip_height', 'brow_height']))    # every feature, both sides
        for f, d in e.items():
            self.assertEqual(sorted(d), ['+', '-'], f)
        # the S2 pin: the start slot is start_of START_PERSON (bb90cafa...). Before it, T-START's v1 mean
        # (+eye_width refused past ~2 mm) and the v2 pooled mean (S1's: also +brow_height); on the pinned start
        # +eye_width and +brow_height are not refused in range, and these edges are (this count)
        refused = {(f, k): (x['edge_mm'], x['refused_by']) for f, d in e.items() for k, x in d.items()
                   if x['edge_mm'] is not None}
        self.assertEqual(e['eye_width']['+']['edge_mm'], None)
        self.assertEqual(sorted(refused), [('brow_height', '-'), ('chin_height', '-'), ('nose_length', '-'),
                                           ('philtrum_length', '-')])
        for (f, k), (mm, by) in refused.items():                 # review nit: which edges and their sign, no mm
            self.assertEqual(mm > 0, k == '+', (f, k))
            self.assertIn(by, ('flips', 'eye_edges', 'edge'), (f, k))
        self.assertEqual(self.res['guard'], R.GUARD_NAME)

    def test_cache_once_per_start(self):
        self.assertEqual(os.listdir(os.path.dirname(self.cache)), [os.path.basename(self.cache)])  # per start face
        names = sorted(os.listdir(self.cache))
        keys = [n for n in names if n.startswith('key_')]
        self.assertEqual(len(keys), 1)
        self.assertEqual(os.listdir(os.path.join(self.cache, keys[0])), ['edges.json'])
        self.assertIn('pool_mean_state.json', names)
        with open(os.path.join(self.cache, keys[0], 'edges.json'), 'rb') as fh:
            key = json.loads(fh.read())['key']
        self.assertEqual(sorted(key['code']), ['backend.py', 'controls_anchored.npz', 'e2lib.py', 'placed_guard.py',
                                               'r3a_faces.py', 'r3a_reach.py', 'r3a_start.py'])
        self.assertEqual(key['code']['r3a_reach.py'], R.file_sha256(R.__file__))
        PG = F.placed_guard()
        pins = F.guard_pins(PG, F.facelib().library_root('identity_v1'))
        self.assertEqual(key['guard_pins_sha256'], hashlib.sha256(R.canon(pins)).hexdigest())
        self.assertEqual(self.res['edges_key_sha256'], R.edge_key(
            key['start_sha256'], pins, {f: tuple(r) for f, r in key['ranges'].items()},
            key['grid_mm'], key['fine_mm'], key['code'])[1])
        again = T.ReachRunner(os.path.dirname(self.cache))(os.path.join(self.out, 'reach_people.json'),
                                                            self.b.sampler)
        self.assertTrue(again['edges_cached'])
        self.assertEqual((again['edges'], again['flagged']), (self.res['edges'], self.res['flagged']))
        for name, change in (('grid', lambda k: k.update(grid_mm=0.5)),
                             ('code', lambda k: k['code'].update({'backend.py': '0' * 64}))):
            alt = os.path.join(self.d, f'altered_cache_{name}')
            shutil.copytree(os.path.dirname(self.cache), alt)
            f = os.path.join(alt, os.path.basename(self.cache), keys[0], 'edges.json')
            with open(f, 'rb') as fh:
                c = json.loads(fh.read())
            change(c['key'])
            with open(f, 'w') as fh:
                json.dump(c, fh)
            with self.assertRaises(T.TargetError):
                T.ReachRunner(alt)(os.path.join(self.out, 'reach_people.json'), self.b.sampler)

    def count(self, people, start):
        import subprocess
        p = subprocess.run([sys.executable, '-I', '-B', R.__file__, '--people', people, '--start', start,
                            '--cache-dir', self.cache], capture_output=True, text=True, timeout=900,
                           stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', **BLAS1))
        return p.returncode, p.stdout, p.stderr

    def test_start_must_be_pool_mean(self):
        rc, _out, err = self.count(os.path.join(self.out, 'reach_people.json'),
                                   os.path.join(self.out, 'dev30600', 'state.json'))
        self.assertNotEqual(rc, 0)
        self.assertIn('the start state is not the pooled mean', err)

    def test_audit_hook_counts_label_opens(self):
        # a temp copy under a folder whose name has a label-path word: the count's own hook must see its opens
        probe = os.path.join(self.d, PROBE)
        shutil.copytree(self.out, probe)
        rc, out, err = self.count(os.path.join(probe, 'reach_people.json'),
                                  os.path.join(self.cache, 'pool_mean_state.json'))
        self.assertEqual(rc, 0, err[-1500:])
        res = json.loads(out.strip().splitlines()[-1])
        self.assertGreater(res['flagged_opens'], 0)
        with self.assertRaises(T.TargetError):
            T.reach_summary(res, [p['person_id'] for p in self.mfst['people']])

    def test_no_label_open(self):
        self.assertEqual([p for p in OPENED if os.sep + PROBE + os.sep not in p], [])   # the probe copy's own aside


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
