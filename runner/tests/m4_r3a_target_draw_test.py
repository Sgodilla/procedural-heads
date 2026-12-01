"""P26a: R3a's target draw (runner/r3a_target.py Builder, specs, records, manifest, pooled-mean record, face check),
16 Nov 2026; design note sections 1 (R3a extras, 6.1-6.8) and 2.

The draws read the pinned data on D: (presets, placement table, offset basis, the guard's pinned eval rigs) and no
label: an audit hook records every open from the start of this module, and any path naming presets_meta, u9_labels,
the PR states, a library state file, pool_cache or the quarantine fails the test. Every ledger is a fake written under
this test's temp folder (RUNNER_TEST_TMP, else a new system temp folder); claim and refuse run on that fake only.
The fake run ID is planted and every output is scanned for it. No Blender, no render, no image.

    cd procedural-heads && RUNNER_TEST_TMP=... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_target_draw_test.py
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
import unittest.mock

sys.dont_write_bytecode = True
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
TMP = os.path.realpath(tempfile.mkdtemp(prefix='p26a_draw_', dir=_base or None))
os.environ['CHARGEN_LEDGER'] = os.path.join(TMP, 'no_ledger_here', 'block_ledger.json')
assert not (TMP + os.sep).startswith(os.path.realpath(ROOT) + os.sep)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import runner.r3a_faces as F  # noqa: E402
import runner.r3a_markers as M  # noqa: E402
import runner.r3a_target as T  # noqa: E402
from testneeds import dir_reason, file_reason  # noqa: E402


def draw_why():
    """Why the draw cannot run here (None: it can). It reads the MetaHuman library through facelib's pinned loaders:
    the v1 library's preset coefficients, preset geometry and topology, the v2 placement table, the v2.1 offset
    basis, the label-free mesh guard's eval rigs, and the pinned pool document (it lists MetaHuman presets)."""
    FL, PG = F.facelib(), F.placed_guard()
    lib, libs = 'the MetaHuman library', FL.LIBRARIES
    v21 = libs[F.LIBRARY_NAME]
    pre, tab = v21['presets'], v21['table']
    return (dir_reason(libs[pre[0]]['env'], libs[pre[0]]['root'], lib,
                       (pre[1], PG.TOPOLOGY[0], 'face_model_presets.npz'))
            or dir_reason(libs[tab[0]]['env'], libs[tab[0]]['root'], lib, (tab[1],))
            or dir_reason(v21['env'], v21['root'], lib, (v21['basis'][0],))
            or dir_reason(PG.EVAL_ENV, PG.EVAL_DIR, "the mesh guard's eval rigs (made from the MetaHuman library)",
                          tuple(sorted(PG.EVAL_PINS)))
            or file_reason(os.path.relpath(F.POOL_V2_FILE, ROOT), 'the pinned pool document (it lists MetaHuman '
                           'presets)', 'write it with runner/r3a_presets.py pool'))


DRAW_WHY = draw_why()
needs_the_draw = unittest.skipIf(DRAW_WHY is not None, DRAW_WHY or '')
SG = T.dep('split_guard')
SG.LEDGER = os.environ['CHARGEN_LEDGER']
DEV = 'dev30600-dev30624'
LABEL_KEYS = {'age'}
OUT_PREFIXES = ('hair.', 'brows.', 'lashes.', 'beard.', 'makeup.', 'top.', 'expr.', 'face.mix_region',
                'face.start_from', 'eyes.set_pupil_diameter', 'eyes.set_iris_')
FX = {}


def deep_keys(o, acc=None):
    acc = set() if acc is None else acc
    if isinstance(o, dict):
        for k, v in o.items():
            acc.add(k)
            deep_keys(v, acc)
    elif isinstance(o, list):
        for v in o:
            deep_keys(v, acc)
    return acc


def clean_reach(people_path, sampler):
    """A stand-in for r3a_reach.py (its own tests: m4_r3a_reach_test.py): nobody flagged."""
    with open(people_path, 'rb') as f:
        n = len(json.loads(f.read())['people'])
    return {'version': 'r3a_reach_v2', 'guard': 'test stand-in', 'start_sha256': '0' * 64, 'edges_key_sha256': '1' * 64,
            'n_targets': n, 'n_flagged': 0, 'flagged': [], 'gaps_outside_api_range': 0, 'flagged_opens': 0,
            'edges': {}}


def fake_ledger(d):
    path = os.path.join(d, 'block_ledger.json')
    with open(path, 'w') as f:
        json.dump({'version': 1, 'about': 'P26a test ledger', 'uses': [], 'exclusions': [],
                   'blocks': [{'block': DEV, 'split': 'dev', 'lo': 30600, 'hi': 30624, 'kind': 'r3a_dev',
                               'use_n': 20, 'assigned_to': 'R3a', 'note': 'P26a test fixture, not a ledger entry'},
                              {'block': 'dev000-dev299', 'split': 'dev', 'lo': 0, 'hi': 299, 'kind': 'development',
                               'note': 'P26a test fixture, not a ledger entry'},
                              {'block': 'dev30000-dev30199', 'split': 'dev', 'lo': 30000, 'hi': 30199,
                               'kind': 'r3a_trn', 'use_n': 180, 'assigned_to': 'R3a',
                               'note': 'P26b test fixture (the S2 start person\'s block), not a ledger entry'}]}, f)
    run = SG.claim(DEV, M.TEST, 'R3a', ledger_path=path)['run']
    rf = os.path.join(d, 'run')
    with open(rf, 'w') as f:
        f.write(run + '\n')
    return path, rf, run


def setUpModule():
    if DRAW_WHY:
        return                                  # the tests that read the draw skip; the others run
    d = tempfile.mkdtemp(prefix='fx_', dir=TMP)
    led, rf, run = fake_ledger(d)
    out = os.path.join(d, 'out')
    b = T.Builder(DEV, rf, led, out, reach=clean_reach)
    mfst, recs = b.draw_block(first=3)
    FX.update(dir=d, ledger=led, runfile=rf, run=run, out=out, builder=b, mfst=mfst, recs=recs)


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def outputs():
    for d, _, fs in os.walk(FX['out']):
        for f in fs:
            with open(os.path.join(d, f), 'rb') as fh:
                yield os.path.relpath(os.path.join(d, f), FX['out']), fh.read()


class R3aExtras(unittest.TestCase):
    @needs_the_draw
    def test_r1_no_label_file_opened(self):
        self.assertEqual(OPENED, [], 'a label file was opened')

    @needs_the_draw
    def test_r1_no_label_key(self):
        n = 0
        for rel, data in outputs():
            n += 1
            self.assertFalse(deep_keys(json.loads(data)) & LABEL_KEYS, rel)
        self.assertEqual(n, 3 * 2 + 3)              # 3 x (state, target) + manifest, reach_people, reach
        for r in FX['recs']:
            self.assertFalse(deep_keys(r) & LABEL_KEYS)

    @needs_the_draw
    def test_r2_markers(self):
        for r in FX['recs']:
            self.assertEqual(M.problems(r), [])
            self.assertEqual((r['meta']['library'], r['meta']['run'], r['meta']['sampler'], r['licence_tag']),
                             ('identity_v21', 'r3a', 'r3a_pool_v2',
                              'chargen R3b internal (MetaHuman EULA; DiffLocks hair, non-commercial research only)'))
            self.assertEqual((r['meta']['person_id'], r['meta']['k']), (r['person_id'], r['k']))
            self.assertEqual(r['meta']['test'], 'R3a:v1')
        mfst = FX['mfst']
        self.assertEqual(M.problems(mfst), [])
        self.assertEqual(mfst.get('not_for_use'), T.NOT_FOR_USE)
        self.assertEqual(mfst['run_id'], T.RUNID_NOTE)

    @needs_the_draw
    def test_run_id_never_written(self):
        run = FX['run'].encode()
        self.assertEqual([rel for rel, data in outputs() if run in data], [])
        self.assertNotIn(FX['run'], json.dumps(FX['recs']) + json.dumps(FX['mfst']))

    @needs_the_draw
    def test_scope(self):
        for r in FX['recs']:
            tools = [c[0] for c in r['skin']['calls'] + r['eyes']['calls']]
            tools += [c['tool'] for c in r['env']['record']['calls']]
            for t in tools:
                self.assertFalse(t.startswith(OUT_PREFIXES), t)
                self.assertIn(t.split('.')[0], M.SCOPE_IN)
            self.assertEqual([c[0] for c in r['eyes']['calls']], ['eyes.set_sclera_brightness'])
            tone = dict(r['skin']['calls'])['skin.set_tone']['tone']
            self.assertIn(tone, ('T1_light', 'T2_medium', 'T3_tan', 'T4_deep'))
            self.assertEqual(r['scope'], {'in': list(M.SCOPE_IN), 'out': list(M.SCOPE_OUT)})

    @needs_the_draw
    def test_shots_front_ref_and_neutral(self):
        for r in FX['recs']:
            sh = r['shots']
            self.assertEqual(sh[0]['shot'], 's1')
            self.assertLessEqual(abs(sh[0]['slots']['camera.set_view']['yaw_deg']), 25.0)
            self.assertEqual([s['ref'] for s in sh], [f'ref{i + 1}' for i in range(len(sh))])
            self.assertIn([s['shot'] for s in sh], (['s1', 's4'], ['s1', 's4', 's5']))
            for s in sh:
                self.assertEqual((s['expression'], s['view'], s['tier'], s['mask_source']),
                                 ('neutral', 'front', 'P2', 'none'))
                self.assertIn(s['h3']['zone'], ('clear',))          # generator: the margin is refused too
                self.assertEqual(sorted(s['slots']), ['camera.set_aperture', 'camera.set_framing', 'camera.set_lens',
                                                      'camera.set_view'])

    @needs_the_draw
    def test_spec_ranges(self):
        for r in FX['recs']:
            c = {}
            for n, kw in r['skin']['calls']:
                c.setdefault(n, []).append(kw)
            off = c['skin.set_tone_offset'][0]
            self.assertTrue(-0.08 <= off['lighter_share'] <= 0.08 and -0.05 <= off['warmer_share'] <= 0.05)
            self.assertTrue(0.25 <= c['skin.set_oiliness'][0]['share'] <= 0.75)
            self.assertTrue(0.75 <= c['skin.set_detail'][0]['strength'] <= 1.25)
            self.assertEqual([kw['region'] for kw in c['skin.set_redness']],
                             ['cheeks', 'nose', 'chin', 'forehead', 'ears'])
            for kw in c['skin.set_redness']:
                self.assertTrue(0.15 <= kw['share'] <= 0.45)
            self.assertTrue(0 <= c['skin.set_texture'][0]['index'] <= 152)
            g = r['eyes']['calls'][0][1]['gain']
            self.assertTrue(0.85 <= g <= 1.05)
            self.assertEqual(r['skin']['oracle_does_not_step'],
                             ['skin.set_oiliness', 'skin.set_detail', 'skin.set_redness'])

    @needs_the_draw
    def test_tones_checked(self):
        SK = T.dep('skin')
        real = SK.tones_active
        SK.tones_active = lambda: tuple(real()) + ('T5_dark',)
        try:
            with self.assertRaises(T.TargetError):
                T.skin_spec(9_530_600, 'dev30600')
            with self.assertRaises(T.TargetError):
                T.pool_screen_shots()
        finally:
            SK.tones_active = real
        self.assertEqual(T.skin_spec(9_530_600, 'dev30600'), FX['recs'][0]['skin'])

    def test_stream(self):
        u = [T.unit(9_530_600, 'dev30600', c) for c in range(10)]
        self.assertEqual(len(set(u)), 10)
        self.assertTrue(all(0.0 <= x < 1.0 for x in u))
        self.assertEqual(T.unit(9_530_600, 'dev30600', 3), u[3])
        self.assertNotEqual(T.unit(9_530_601, 'dev30600', 3), u[3])
        self.assertNotEqual(T.unit(9_530_600, 'dev30601', 3), u[3])
        self.assertEqual(len(set(T.CTR.values())), len(T.CTR))
        lo, hi = T.middle_half((0.0, 0.6))
        self.assertAlmostEqual(lo, 0.15, places=12)
        self.assertAlmostEqual(hi, 0.45, places=12)

    @needs_the_draw
    def test_recipe_and_face_sha(self):
        for r in FX['recs']:
            recipe = {'face': r['face']['ref'], 'skin': r['skin'], 'eyes': r['eyes'], 'env': r['env'],
                      'shots': r['shots'], 'code': r['code']}
            self.assertEqual(T.sha_of(recipe), r['meta']['recipe_sha256'])
            with open(os.path.join(FX['out'], r['person_id'], 'state.json'), 'rb') as f:
                data = f.read()
            self.assertEqual(hashlib.sha256(data).hexdigest(), r['meta']['face_state_sha256'])
            self.assertEqual(r['face']['ref'], {'library': 'identity_v21', 'id': r['person_id'],
                                                'sha256': r['meta']['face_state_sha256']})
            st = json.loads(data)
            self.assertEqual((st['id'], st['draw_version'], st['version']), (r['person_id'], 'r3a_pool_v2',
                                                                             'identity_v21'))
        self.assertEqual(sorted(T.code_shas()), sorted(T.CODE))

    @needs_the_draw
    def test_env_checked(self):
        HR = T.dep('hdri_rule')
        n_hdri = 0
        for r in FX['recs']:
            self.assertIn('provisional', r['env'])
            self.assertEqual(r['env']['record_sha256'], T.sha_of(r['env']['record']))
            if r['env']['source'] == 'hdri':
                n_hdri += 1
                hid = r['env']['record']['hdri_id']
                self.assertFalse(HR.reserved(hid)[0])
                self.assertTrue(HR.drawable(hid)[0])
        self.assertGreaterEqual(n_hdri, 1)

    @needs_the_draw
    def test_6_5_same_bytes_again(self):
        b = FX['builder']
        for r in FX['recs'][:2]:
            rec2, state2 = b.draw(r['person_id'])
            self.assertEqual(T.canon(rec2), T.canon(r))
            with open(os.path.join(FX['out'], r['person_id'], 'state.json'), 'rb') as f:
                self.assertEqual(F.canonical_bytes(state2), f.read())
            b.write(r['person_id'], rec2, state2)                  # the same bytes: accepted, nothing rewritten

    @needs_the_draw
    def test_write_never_overwrites(self):
        b = FX['builder']
        r = FX['recs'][2]
        rec2, state2 = b.draw(r['person_id'])
        with self.assertRaises(T.TargetError):
            b.write(r['person_id'], dict(rec2, version='other'), state2)

    @needs_the_draw
    def test_6_1_check_before_draw(self):
        class Stub:
            calls = 0

            def draw(self, *a):
                Stub.calls += 1
                raise AssertionError('drawn before the ledger check')
        b = T.Builder(DEV, FX['runfile'], FX['ledger'], os.path.join(FX['dir'], 'stub_out'), sampler=Stub())
        for pid in ('dev30621', 'dev30000', 'dev00042', 'dev30625'):
            with self.assertRaises(T.LedgerRefused):
                b.draw(pid)
        self.assertEqual(Stub.calls, 0)

    @needs_the_draw
    def test_6_2_people_from_admitted(self):
        d = tempfile.mkdtemp(prefix='adm_', dir=TMP)
        led, rf, _run = fake_ledger(d)
        SG.refuse('dev30601', 'face_overlap', 'p26a test', ledger_path=led)
        b = T.Builder(DEV, rf, led, os.path.join(d, 'out'), sampler=FX['builder'].sampler, reach=clean_reach)
        people = b.people()
        self.assertEqual(len(people), 20)
        self.assertNotIn('dev30601', people)
        self.assertEqual(people[-1], 'dev30620')
        mfst, _recs = b.draw_block(first=2)
        self.assertEqual([p['person_id'] for p in mfst['people']], ['dev30600', 'dev30602'])
        self.assertEqual(mfst['people'][0]['face_state_sha256'], FX['mfst']['people'][0]['face_state_sha256'])

    @needs_the_draw
    def test_manifest(self):
        mfst = FX['mfst']
        with open(os.path.join(FX['out'], 'manifest.json'), 'rb') as f:
            self.assertEqual(f.read(), T.canon(mfst))
        self.assertEqual([p['person_id'] for p in mfst['people']], ['dev30600', 'dev30601', 'dev30602'])
        s = mfst['summary']
        self.assertEqual((s['n_targets'], s['unique_face_sha256'], s['unique_recipe_sha256'], s['front_ref1']),
                         (3, 3, 3, 3))
        self.assertEqual(json.dumps(s).count('hdri_id'), 0)


# the pin patch: r3a_pool_v2 over the pinned pool (v1's dev30600 was 37fa83cf..., its mean 68d772d3...)
PERSON_SHA = {'dev30600': '5c185d60e26b0d66880fa51b5dd31b368c4245499b63378df51707fc2df27081'}   # pinned 18 Nov
POOL_MEAN_SHA = 'dccd7bc31be6ae13a129529c38682233b7d20f4eb6d0a2531e6fd085dee8d5af'                 # S1's (failed)


@needs_the_draw
class Admission(unittest.TestCase):
    """Review SHOULD 4: the pool (X4), admit_person (X1), admit_pool_mean (X5), the draw-time admit_draw (X6)."""

    @classmethod
    def setUpClass(cls):
        cls.smp = FX['builder'].sampler
        with open(os.path.join(FX['out'], 'dev30600', 'state.json'), 'rb') as f:
            cls.state = json.loads(f.read())
        cls.pm = F.pool_mean_state(cls.smp)

    def refused(self, fn, state, want):
        with self.assertRaises(F.R3aFaceError) as cm:
            fn(state, self.smp.inputs)
        self.assertIn(want, str(cm.exception))

    def mod(self, f, base=None):
        st = json.loads(json.dumps(self.state if base is None else base))
        f(st)
        return st

    def test_pool_is_the_pinned_v2_pool(self):
        # the pin patch: the passing presets of the pinned pool document (3 of the 28 free presets)
        inp = self.smp.inputs
        self.assertEqual(self.smp.pool, F.pool_keys(F.pinned_pool_doc(), inp))
        self.assertEqual(len(self.smp.pool), 3)
        self.assertTrue(set(self.smp.pool) <= set(inp.free))
        self.assertTrue({F.short(p) for p in self.smp.pool} <= set(inp.basis['presets']))
        self.assertNotIn('Bo', [F.short(p) for p in self.smp.pool])
        self.assertEqual(sorted(inp.free), sorted(p for p in inp.presets if F.short(p) != 'Bo'))

    def test_pinned_shas(self):
        self.assertEqual(FX['mfst']['people'][0]['face_state_sha256'], PERSON_SHA['dev30600'])
        self.assertEqual(F.state_sha256(self.state), PERSON_SHA['dev30600'])
        self.assertEqual(F.state_sha256(self.pm), POOL_MEAN_SHA)

    def test_admit_person_refusals(self):
        A = F.admit_person
        self.assertEqual(len(A(self.state, self.smp.inputs)), 3)          # the control
        g0 = sorted(self.state['offset']['offset_cm'])[0]

        def nudge(s):
            s['offset']['offset_cm'][g0][0] += 0.001
        self.refused(A, self.mod(nudge), 'the stored offset is not the one its seed')            # X1: offset_same
        self.refused(A, self.mod(lambda s: s['offset'].update(s=0.5)), 'not the v2.1 offset')
        self.refused(A, self.mod(lambda s: s['offset'].update(attempt=s['offset']['attempt'] + 1)),
                     'is not its weights + placement + offset')
        for k, v in (('draw_version', 'v21'), ('level', 'L1'), ('version', 'x')):
            self.refused(A, self.mod(lambda s: s.update({k: v})), 'not an r3a_pool_v2 L2 identity_v21 state')
        self.refused(A, self.mod(lambda s: s['coeffs'].__setitem__(5, s['coeffs'][5] + 1e-6)),
                     'is not its weights + placement + offset')
        self.refused(A, self.mod(lambda s: s.update(age='young')), "carries ['age']")
        self.refused(A, self.mod(lambda s: s['placement'].update(table_sha256='0' * 64)), 'not a v2 placement')

    def test_admit_pool_mean_refusals(self):
        A = F.admit_pool_mean
        self.assertEqual(len(A(self.pm, self.smp.inputs)), 3)             # the control
        g = sorted(self.pm['patch_weights'])[0]

        def tilt(s):
            w = s['patch_weights'][g]
            ks = sorted(w)
            w[ks[0]], w[ks[1]] = w[ks[0]] + 0.01, w[ks[1]] - 0.01
        self.refused(A, self.mod(tilt, self.pm), 'a group is not the exact uniform mix')            # X5
        d0 = sorted(self.pm['placement']['delta_cm'])[0]
        self.refused(A, self.mod(lambda s: s['placement']['delta_cm'].update({d0: [0.1, 0.0, 0.0]}), self.pm),
                     'the placement is not zero')
        o0 = sorted(self.pm['offset']['offset_cm'])[0]
        self.refused(A, self.mod(lambda s: s['offset']['offset_cm'].update({o0: [0.1, 0.0, 0.0]}), self.pm),
                     'the offset is not zero')
        self.refused(A, self.mod(lambda s: s.update(id='x'), self.pm), 'not the r3a pooled-mean state')
        self.refused(A, self.mod(lambda s: s['coeffs'].__setitem__(5, s['coeffs'][5] + 1e-6), self.pm),
                     'the coefficients are not the uniform mix')
        self.refused(A, self.mod(lambda s: s.update(age='young'), self.pm), "carries ['age']")
        self.refused(A, self.mod(lambda s: s['patch_weights'].pop(g), self.pm), 'do not cover every group')

    def test_draw_runs_admit_draw(self):
        # X6: Builder.draw admits every draw (a second draw at the same seed, then admit_person)
        g0 = sorted(self.state['offset']['offset_cm'])[0]

        class Proxy:
            def __init__(self, real, bad):
                self.real, self.bad, self.n = real, bad, 0

            def __getattr__(self, k):
                return getattr(self.real, k)

            def draw(self, pid, seed, k):
                self.n += 1
                st, info = self.real.draw(pid, seed, k)
                return self.bad(st, self.n), info

        def second_differs(st, n):
            if n > 1:
                st = json.loads(json.dumps(st))
                st['coeffs'][5] += 1e-6
            return st

        def offset_off(st, n):
            st = json.loads(json.dumps(st))
            st['offset']['offset_cm'][g0][0] += 0.001
            return st
        for bad, want in ((second_differs, 'a second draw at the same seed gives other bytes'),
                          (offset_off, 'the stored offset is not the one its seed')):
            b = T.Builder(DEV, FX['runfile'], FX['ledger'], os.path.join(FX['dir'], 'never_written'),
                          sampler=Proxy(self.smp, bad), reach=clean_reach)
            with self.assertRaises(F.R3aFaceError) as cm:
                b.draw('dev30600')
            self.assertIn(want, str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(FX['dir'], 'never_written')))


@needs_the_draw
class PoolMeanRecord(unittest.TestCase):
    def test_pool_record(self):
        # the S2 pin: the start slot is start_of START_PERSON, redrawn through split_guard's ledger (its r3a_trn
        # block), so the record is the pinned start's
        with unittest.mock.patch.object(SG, 'LEDGER', FX['ledger']):
            self._pool_record()

    def _pool_record(self):
        rec, state = T.pool_record(FX['builder'].sampler)
        self.assertEqual(F.state_sha256(state), F.T_START_POOL_SHA)
        self.assertEqual(M.problems(rec), [])
        self.assertEqual(rec['person_id'], M.POOL_MEAN_ID)
        self.assertFalse(deep_keys(rec) & LABEL_KEYS)
        self.assertFalse(deep_keys(state) & LABEL_KEYS)
        self.assertEqual(rec['meta']['face_state_sha256'], F.state_sha256(state))
        self.assertEqual(len(rec['shots']), 32)
        tones = sorted({dict(s['skin'])['skin.set_tone']['tone'] for s in rec['shots']})
        self.assertEqual(tones, ['T1_light', 'T2_medium', 'T3_tan', 'T4_deep'])
        idx = sorted({dict(s['skin'])['skin.set_texture']['index'] for s in rec['shots']})
        self.assertEqual(idx, [0, 22, 43, 65, 87, 109, 130, 152])
        for s in rec['shots']:
            self.assertEqual((s['view'], s['expression'], s['slots']['yaw_deg'], s['h3']['zone']),
                             ('front', 'neutral', 0.0, 'clear'))
        rec2, _ = T.pool_record(FX['builder'].sampler)
        self.assertEqual(T.canon(rec2), T.canon(rec))
        row = T.pool_people_row(rec, [hashlib.sha256(str(i).encode()).hexdigest() for i in range(32)])
        self.assertEqual((row['population'], row['block'], row['cell'], row['k']), ('r3a_pool_mean', None, None, None))
        with self.assertRaises(T.TargetError):
            T.pool_people_row(rec, [])


class FaceCheck(unittest.TestCase):
    def manifest(self, rows, name):
        p = os.path.join(TMP, name)
        with open(p, 'w') as f:
            json.dump({'people': rows}, f)
        return p

    def test_face_check(self):
        h = lambda s: hashlib.sha256(s.encode()).hexdigest()           # noqa: E731
        a = self.manifest([{'person_id': 'dev30600', 'face_state_sha256': h('a')},
                           {'person_id': 'dev30601', 'face_state_sha256': h('b')}], 'fa.json')
        b = self.manifest([{'person_id': 'dev30000', 'face_state_sha256': h('c')}], 'fb.json')
        lib = {'L2/L2_0001/state.json': h('lib1'), 'L2/L2_0002/state.json': h('lib2'), 'offset_basis.json': h('a')}
        res = T.face_check([a, b], lib)
        self.assertEqual((res['people'], res['unique_face_states'], res['library_faces_checked'], res['collisions']),
                         (3, 3, 2, 0))
        for rows, want in (([{'person_id': 'dev30600', 'face_state_sha256': h('z')}], 'listed twice'),
                           ([{'person_id': 'dev30002', 'face_state_sha256': h('a')}], 'the same face state'),
                           ([{'person_id': 'dev30003', 'face_state_sha256': h('lib2')}], 'v21 library state'),
                           ([{'person_id': 'L2_0001', 'face_state_sha256': h('y')}], 'id of a v21 library face')):
            c = self.manifest(rows, 'fc.json')
            with self.assertRaises(T.TargetError) as cm:
                T.face_check([a, c], lib)
            self.assertIn(want, str(cm.exception))
        self.assertEqual(T.library_faces(lib), ({'L2_0001', 'L2_0002'}, {h('lib1'), h('lib2')}))


if __name__ == '__main__':
    unittest.main()
