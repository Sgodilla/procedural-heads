"""P26a: T-START, the start of R3a episodes (runner/r3a_start.py; design note section 3).

Unit tests (no data): the decision rule, B's counting, api.json's ranges for compare_shape's 10 named features.
TStartRun (reads the pinned data on D:, no Blender): draws 4 r3a_dev targets on a fake ledger under this test's temp
folder (claim only on that fake), then runs runner/r3a_start.py in a fresh process (scene_server on that process's
path only, as a scene process) under an audit hook that records any open of a label file (presets_meta, u9_labels,
the PR states, pool_cache, the quarantine). Asserts: A passes for the pooled mean (every feature moves >= 1.5 mm for
+3 mm), the template moves 0 mm and fails A, B counts 40 pairs, the decision is the pooled mean, no label file is
opened and no label key appears. Prints nothing per person.

    cd procedural-heads && RUNNER_TEST_TMP=... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_start_test.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
_base = os.environ.get('RUNNER_TEST_TMP')
if _base:
    os.makedirs(_base, exist_ok=True)
TMP = os.path.realpath(tempfile.mkdtemp(prefix='p26a_start_', dir=_base or None))
os.environ['CHARGEN_LEDGER'] = os.path.join(TMP, 'no_ledger_here', 'block_ledger.json')
assert not (TMP + os.sep).startswith(os.path.realpath(ROOT) + os.sep)
# shared rules addendum 1 (review M1): TStartRun's draws, pooled-mean states and v2 states are MetaHuman-
# derived, so they are written under D_SCRATCH on D: only (m4_r3a_episode_test's pattern); the class skips without D:
D_MOUNT = '/data'
D_SCRATCH = '/data/chargen_data/agent_tmp/p26b/tests'


def d_scratch(prefix):
    """A new folder under D_SCRATCH, asserted on D: (real path under /data, D:'s st_dev)."""
    os.makedirs(D_SCRATCH, exist_ok=True)
    d = os.path.realpath(tempfile.mkdtemp(prefix=prefix, dir=D_SCRATCH))
    assert d.startswith(D_MOUNT + os.sep) and os.stat(d).st_dev == os.stat(D_MOUNT).st_dev, d
    return d


sys.path.insert(0, os.path.join(ROOT, 'runner'))
import r3a_start as S  # noqa: E402

sys.path.pop(0)
NAMED = ['jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width', 'eye_height',
         'upper_lip_height', 'lower_lip_height', 'brow_height']
LABEL_FILES = ('presets_meta', 'u9_labels', '/identities/PR', 'pool_cache', 'quarantine')
PROBE = r'''
import json, os, sys
root, manifest, out = sys.argv[1:4]
doc = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
flag = %r
hits = []
def hook(e, a):
    if e == 'open' and isinstance(a[0], (str, bytes)):
        p = os.fsdecode(a[0])
        if any(x in p for x in flag):
            hits.append(p)
sys.addaudithook(hook)
sys.path.insert(0, os.path.join(root, 'runner'))
import r3a_start as S
_B, F, _SH = S._imports()      # SIMULATED PRE-PIN (the S2 pin, 18 Nov): T-START on a pooled mean, as before the pin
F.START_PERSON, F.T_START_POOL_SHA = None, '68d772d33a701b3cafca0d4b3e3807b3d1ec16a35e282fd091ca0f14e03d16e5'
res = S.run(manifest, out, pool_doc=doc)
res['flagged_opens'] = len(hits)
print(json.dumps(res, sort_keys=True))
''' % (LABEL_FILES,)
# review S1: r3a_start.py's own CLI (main) with --start-person, under the same audit hook
PROBE_CLI = r'''
import contextlib, io, json, os, sys
root = sys.argv[1]
flag = %r
hits = []
def hook(e, a):
    if e == 'open' and isinstance(a[0], (str, bytes)):
        p = os.fsdecode(a[0])
        if any(x in p for x in flag):
            hits.append(p)
sys.addaudithook(hook)
sys.path.insert(0, os.path.join(root, 'runner'))
import r3a_start as S
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = S.main(sys.argv[2:])
res = json.loads(buf.getvalue().strip().splitlines()[-1])
res['flagged_opens'], res['rc'] = len(hits), rc
print(json.dumps(res, sort_keys=True))
''' % (LABEL_FILES,)


def deep_keys(o, acc):
    if isinstance(o, dict):
        for k, v in o.items():
            acc.add(k)
            deep_keys(v, acc)
    elif isinstance(o, list):
        for v in o:
            deep_keys(v, acc)
    return acc


class Units(unittest.TestCase):
    def test_decide(self):
        b = lambda s: {'share_pct': s}                                       # noqa: E731
        self.assertTrue(S.decide(True, False, b(50), None).startswith('pooled mean'))
        self.assertTrue(S.decide(False, True, None, b(50)).startswith('template'))
        self.assertTrue(S.decide(False, False, None, None).startswith('none'))
        self.assertTrue(S.decide(True, True, b(80), b(84.9)).startswith('pooled mean'))     # within 5 points
        self.assertTrue(S.decide(True, True, b(80), b(85.0)).startswith('pooled mean'))
        self.assertTrue(S.decide(True, True, b(80), b(85.1)).startswith('template'))
        self.assertTrue(S.decide(True, True, b(90), b(80)).startswith('pooled mean'))

    def test_reach(self):
        ranges = {'a': (-2.0, 2.0), 'b': (-1.0, 1.0)}
        start = {'a': 10.0, 'b': 5.0}
        targets = [{'a': 11.0, 'b': 5.5}, {'a': 13.0, 'b': 3.0}, {'a': 8.0, 'b': 6.0}]
        r = S.reach(start, targets, ranges)
        self.assertEqual((r['pairs'], r['within']), (6, 4))
        self.assertEqual(r['share_pct'], 66.67)
        self.assertEqual(r['median_abs_gap_mm'], 1.5)
        self.assertEqual(r['max_abs_gap_mm'], 3.0)

    def test_api_ranges(self):
        r = S.api_ranges(NAMED)
        self.assertEqual(sorted(r), sorted(NAMED))
        self.assertEqual(r['jaw_width'], (-16.96, 16.96))
        self.assertEqual(r['eye_spacing'], (-6.15, 6.15))
        for lo, hi in r.values():
            self.assertTrue(lo < 0 < hi and lo == -hi)
        with self.assertRaises(RuntimeError):
            S.api_ranges(['no_such_feature'])

    def test_constants(self):
        self.assertEqual((S.STEP_MM, S.LIVE_MM, S.TIE_POINTS), (3.0, 1.5, 5.0))

    def test_pool_doc_is_read_at_its_sha256(self):
        # review S1, 18 Nov: --pool-doc is read through r3a_faces.read_pool_doc (O_NOFOLLOW, sha256, canonical bytes);
        # the document here is synthetic (the reader checks bytes, not content)
        d = tempfile.mkdtemp(prefix='doc_', dir=TMP)
        doc = {'version': 'r3a_pool_v2', 'presets': ['a', 'b'], 'dropped': []}
        raw = json.dumps(doc, sort_keys=True, separators=(',', ':')).encode()
        p = os.path.join(d, 'pool.json')
        with open(p, 'wb') as f:
            f.write(raw)
        import hashlib
        h = hashlib.sha256(raw).hexdigest()
        self.assertEqual(S.load_pool_doc(p, h), doc)
        self.assertIsNone(S.load_pool_doc(None, None))
        link = os.path.join(d, 'link.json')
        os.symlink(p, link)
        loose = os.path.join(d, 'loose.json')
        with open(loose, 'wb') as f:
            f.write(json.dumps(doc, indent=1).encode())
        with open(loose, 'rb') as f:
            lh = hashlib.sha256(f.read()).hexdigest()
        for args, want in (((p, '0' * 64), 'not at its pinned sha256'), ((p, None), 'needs its sha256'),
                           ((p, h.upper()), 'needs its sha256'), ((link, h), 'cannot be read'),
                           ((loose, lh), 'not canonical'), ((os.path.join(d, 'none.json'), h), 'cannot be read'),
                           ((None, h), '--pool-doc-sha256 without --pool-doc')):
            try:
                S.load_pool_doc(*args)
            except SystemExit as e:
                self.assertIn(want, str(e), args)
            else:
                self.fail(f'{args}: not refused')
        out = os.path.join(d, 'out')
        try:                                                 # main refuses before any run (no manifest is read)
            S.main(['--manifest', os.path.join(d, 'no_manifest.json'), '--out', out, '--pool-doc', p,
                    '--pool-doc-sha256', '0' * 64])
        except SystemExit as e:
            self.assertIn('not at its pinned sha256', str(e))
        else:
            self.fail('main took a pool document at another sha256')
        self.assertFalse(os.path.exists(out))


@unittest.skipUnless(os.path.ismount('/data') and os.path.isdir('/data/chargen_data'),
                     'needs the data drive: /data is not a mount point holding chargen_data/ (the test reads '
                     'the pinned v2.1 MetaHuman library there and writes its MetaHuman-derived states only there)')
class TStartRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, ROOT)
        import runner.r3a_markers as M
        import runner.r3a_target as T
        cls.M, cls.T = M, T
        SG = T.dep('split_guard')
        SG.LEDGER = os.environ['CHARGEN_LEDGER']
        cls.tmp = d_scratch('tstart_')
        led = os.path.join(cls.tmp, 'block_ledger.json')
        with open(led, 'w') as f:
            json.dump({'version': 1, 'about': 'P26a test ledger', 'uses': [], 'exclusions': [],
                       'blocks': [{'block': 'dev30600-dev30624', 'split': 'dev', 'lo': 30600, 'hi': 30624,
                                   'kind': 'r3a_dev', 'use_n': 20, 'assigned_to': 'R3a',
                                   'note': 'P26a test fixture, not a ledger entry'},
                                  {'block': 'dev30000-dev30199', 'split': 'dev', 'lo': 30000, 'hi': 30199,
                                   'kind': 'r3a_trn', 'use_n': 180, 'assigned_to': 'R3a',
                                   'note': 'P26b test fixture (the S2 start person\'s block), not a ledger entry'}]},
                      f)
        run = SG.claim('dev30600-dev30624', M.TEST, 'R3a', ledger_path=led)['run']
        rf = os.path.join(cls.tmp, 'run')
        with open(rf, 'w') as f:
            f.write(run)
        cls.out = os.path.join(cls.tmp, 'draws')
        b = T.Builder('dev30600-dev30624', rf, led, cls.out, reach=lambda pp, smp: {
            'version': 'r3a_reach_v2', 'guard': 'test stand-in', 'start_sha256': '0' * 64, 'edges_key_sha256': '1' * 64,
            'n_targets': 4, 'n_flagged': 0, 'flagged': [], 'gaps_outside_api_range': 0, 'flagged_opens': 0})
        cls.mfst, _recs = b.draw_block(first=4)
        p = subprocess.run([sys.executable, '-I', '-B', '-c', PROBE, ROOT, os.path.join(cls.out, 'manifest.json'),
                            os.path.join(cls.tmp, 'tstart')], capture_output=True, text=True, timeout=900,
                           stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        if p.returncode != 0:
            raise RuntimeError(f'r3a_start failed: {p.stderr[-2000:]}')
        cls.res = json.loads(p.stdout.strip().splitlines()[-1])
        # the 18 Nov fix (S1): T-START again on a v2 pool document's pooled mean, with 4 people of a v2 draw
        import runner.r3a_faces as F
        cls.F = F
        inputs = F.Inputs()
        names = sorted(F.short(x) for x in inputs.free)
        cls.doc = {'version': 'r3a_pool_v2', 'library': 'identity_v21', 'presets': names[2:22],
                   'dropped': names[:2] + names[22:],
                   'source': {'preset_table_sha256': 'a' * 64, 'preset_report_sha256': 'b' * 64}}
        dp = os.path.join(cls.tmp, 'pool_v2.json')
        with open(dp, 'wb') as f:
            f.write(F.canonical_bytes(cls.doc))
        b2 = T.Builder('dev30600-dev30624', rf, led, os.path.join(cls.tmp, 'draws_v2'), reach=b.reach,
                       sampler=F.PoolSampler(inputs, F.SharedMeshGuard(inputs), pool_doc=cls.doc))
        b2.draw_block(first=4)
        p = subprocess.run([sys.executable, '-I', '-B', '-c', PROBE, ROOT, os.path.join(cls.tmp, 'draws_v2',
                                                                                     'manifest.json'),
                            os.path.join(cls.tmp, 'tstart_v2'), dp], capture_output=True, text=True, timeout=900,
                           stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        cls.res2 = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else None
        cls.err2 = p.stderr[-2000:]                          # a failed v2 run fails test_v2_pool_mean, not the class
        # review S1: T-START A/B on an S2 start candidate through the CLI (--start-person), 4 people of a draw under
        # the pinned pool; the candidate is an r3a_trn person of this test's ledger at its split seed
        smp = F.PoolSampler(inputs, F.SharedMeshGuard(inputs))
        T.Builder('dev30600-dev30624', rf, led, os.path.join(cls.tmp, 'draws_p'), reach=b.reach,
                  sampler=smp).draw_block(first=4)
        per = smp.draw('dev30000', SG.seed_of('dev', 30000), 30000)[0]
        cls.cand = ('dev30000', SG.seed_of('dev', 30000), 30000, F.state_sha256(per))
        cls.cand_start_sha = F.state_sha256(F.start_of(per))
        p = subprocess.run([sys.executable, '-I', '-B', '-c', PROBE_CLI, ROOT, '--manifest',
                            os.path.join(cls.tmp, 'draws_p', 'manifest.json'), '--out', os.path.join(cls.tmp, 'tstart_s2'),
                            '--start-person', ':'.join(str(x) for x in cls.cand)], capture_output=True, text=True,
                           timeout=900, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CHARGEN_LEDGER=led))
        cls.res3 = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else None
        cls.err3 = p.stderr[-2000:]

    def test_a_liveness(self):
        a = self.res['A']
        self.assertTrue(a['pooled_mean']['pass'])
        self.assertEqual(sorted(a['pooled_mean']['moved_mm']), sorted(NAMED))
        steps = self.res['steps_mm']
        self.assertEqual((steps['jaw_width'], steps['eye_width'], steps['eye_height'], steps['upper_lip_height']),
                         (3.0, 2.46, 1.8, 2.88))                    # +3 mm, clamped to the api range
        for n, v in a['pooled_mean']['moved_mm'].items():
            self.assertGreaterEqual(v, 1.5, n)
            self.assertLess(abs(v - steps[n]), 0.5, n)              # the edit does what it says, roughly
        self.assertFalse(a['template']['pass'])
        self.assertEqual(set(a['template']['moved_mm'].values()), {0.0})

    def test_b_and_decision(self):
        b = self.res['B']['pooled_mean']
        self.assertEqual((self.res['n_targets'], b['pairs']), (4, 40))
        self.assertTrue(0 <= b['within'] <= 40)
        self.assertTrue(self.res['decision'].startswith('pooled mean'))
        self.assertIn('not scored', self.res['B']['template'])

    def test_label_free(self):
        self.assertEqual(self.res['flagged_opens'], 0)
        keys = deep_keys(self.res, set())
        self.assertFalse(keys & {'age'})
        with open(os.path.join(self.tmp, 'tstart', 'pool_mean_state.json'), 'rb') as f:
            pool = json.loads(f.read())
        self.assertFalse(deep_keys(pool, set()) & {'age'})
        self.assertEqual(pool['id'], 'r3a_pool_mean')
        import hashlib
        with open(os.path.join(self.tmp, 'tstart', 'pool_mean_state.json'), 'rb') as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), self.res['pool_mean_state_sha256'])

    def test_v2_pool_mean(self):
        self.assertIsNotNone(self.res2, f'r3a_start on the v2 pool failed: {self.err2}')
        r = self.res2
        self.assertEqual((r['sampler'], r['pool']), ('r3a_pool_v2', self.F.pool_ref(self.doc)))
        # the pin patch: without --pool-doc, the pinned pool; its pooled mean is S1's (failed: not T-START)
        self.assertEqual((self.res['sampler'], self.res['pool']),
                         ('r3a_pool_v2', self.F.pool_ref(self.F.pinned_pool_doc())))
        self.assertEqual(self.res['pool_mean_state_sha256'],
                         'dccd7bc31be6ae13a129529c38682233b7d20f4eb6d0a2531e6fd085dee8d5af')
        self.assertNotEqual(self.res['pool_mean_state_sha256'], self.F.T_START_POOL_SHA)
        self.assertEqual(r['flagged_opens'], 0)
        self.assertEqual((r['n_targets'], r['B']['pooled_mean']['pairs']), (4, 40))
        self.assertEqual(sorted(r['A']['pooled_mean']['moved_mm']), sorted(NAMED))
        with open(os.path.join(self.tmp, 'tstart_v2', 'pool_mean_state.json'), 'rb') as f:
            pool = json.loads(f.read())
        self.assertEqual((pool['rule'], pool['pool']), ('r3a_uniform_passing_presets_v2', self.F.pool_ref(self.doc)))
        self.assertEqual(self.F.state_sha256(pool), r['pool_mean_state_sha256'])
        self.assertNotEqual(r['pool_mean_state_sha256'], self.res['pool_mean_state_sha256'])
        self.assertLessEqual(r['measure_vs_scene_rest_max_mm'], 1e-9)
        self.assertFalse(deep_keys(r, set()) & {'age'})

    def test_start_person(self):
        self.assertIsNotNone(self.res3, f'r3a_start --start-person failed: {self.err3}')
        r = self.res3
        self.assertEqual((r['rc'], r['start_person'], r['pool_mean_state_sha256']),
                         (0, {'person_id': 'dev30000', 'face_state_sha256': self.cand[3]}, self.cand_start_sha))
        self.assertNotEqual(r['pool_mean_state_sha256'], self.res['pool_mean_state_sha256'])    # not the pooled mean
        with open(os.path.join(self.tmp, 'tstart_s2', 'pool_mean_state.json'), 'rb') as f:
            st = json.loads(f.read())
        self.assertEqual((st['id'], st['level'], st['source']),
                         ('r3a_pool_mean', 'start_person', {'person_id': 'dev30000',
                                                            'face_state_sha256': self.cand[3]}))
        self.assertEqual((r['n_targets'], r['B']['pooled_mean']['pairs'], r['flagged_opens']), (4, 40, 0))
        self.assertEqual(sorted(r['A']['pooled_mean']['moved_mm']), sorted(NAMED))
        self.assertFalse(deep_keys(r, set()) & {'age'})

    def test_its_folder_is_on_d(self):
        self.assertTrue(os.path.realpath(self.tmp).startswith(D_SCRATCH + os.sep), self.tmp)
        self.assertEqual(os.stat(self.tmp).st_dev, os.stat(D_MOUNT).st_dev)

    def test_measure_is_the_scene_rest(self):
        # Measure.rest (Model.rest(W) + Dtr @ T_place) equals the scene's evaluate + rest64 on every target
        self.assertLessEqual(self.res['measure_vs_scene_rest_max_mm'], 1e-9)

    def test_guard_reported(self):
        g = self.res['guard_on_edited_pool_mean']
        self.assertEqual(sorted(g['per_feature']), sorted(NAMED))
        self.assertEqual(g['refused'], sorted(n for n, v in g['per_feature'].items() if not v['ok']))


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)
    tmp = getattr(TStartRun, 'tmp', None)
    if tmp and os.path.realpath(tmp).startswith(D_SCRATCH + os.sep):
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
