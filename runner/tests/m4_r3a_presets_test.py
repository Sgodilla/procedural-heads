"""P26b, 18 Nov 2026 (the coordinator's ruling of 03:11 (sent as 03:20), option P + S1): R3a's preset screening faces
and the v2 pool (runner/r3a_faces.py: preset_ids, preset_state, admit_preset, pool_keys, PoolSampler with a pool document, the v2
pooled mean and admissions) and runner/r3a_presets.py (shots, records, the render folder, the read's stage, the pool
document from a preset pass), with r3a_g14_read's preset stage.

The faces come from the pinned data on D: (presets, placement table, offset basis); an audit hook records every open
from the start of this module, and any path naming presets_meta, u9_labels, the PR states, a library state file,
pool_cache or the quarantine fails the test. Renders are synthetic (no Blender): a stand-in render step writes small
stripped PNGs; the read stage's D: is the test's own folder. No box, no image is viewed, no ledger is written.

    cd procedural-heads && RUNNER_TEST_TMP=... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_presets_test.py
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
# shared rules addendum 1 (review M1): the preset states, pooled-mean states and v2 draws written here are
# MetaHuman-derived, so the test folder is on D: only (m4_r3a_episode_test's D_SCRATCH pattern), and the module skips
# when D: is absent; never RUNNER_TEST_TMP or /tmp
D_MOUNT = '/data'
D_SCRATCH = '/data/chargen_data/agent_tmp/p26b/tests'
TMP = None


def d_scratch(prefix, parent=None):
    """A new folder under parent (default D_SCRATCH; the module's TMP for the classes, removed at the end), asserted
    on D: (real path under /data, D:'s st_dev)."""
    os.makedirs(D_SCRATCH, exist_ok=True)
    d = os.path.realpath(tempfile.mkdtemp(prefix=prefix, dir=parent or D_SCRATCH))
    assert d.startswith(D_MOUNT + os.sep) and os.stat(d).st_dev == os.stat(D_MOUNT).st_dev, d
    assert not (d + os.sep).startswith(os.path.realpath(ROOT) + os.sep)
    return d


if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import runner.r3a_faces as F  # noqa: E402
import runner.r3a_g14_read as G  # noqa: E402
import runner.r3a_markers as M  # noqa: E402
import runner.r3a_presets as P  # noqa: E402
import runner.r3a_render as R  # noqa: E402
import runner.r3a_target as T  # noqa: E402

LABEL_KEYS = {'age'}
FX = {}
TEMPLATE = 'mh:/nowhere/mh01'                   # never opened: the render step is a stand-in


# The S2 pin set START_PERSON and T_START_POOL_SHA. The S1 tools (render-mean, stage-mean) and the preset
# pass ran before it: their tests run under an explicitly SIMULATED PRE-PIN (T-START's v1 mean in the start slot).
PRE_PIN_SHA = '68d772d33a701b3cafca0d4b3e3807b3d1ec16a35e282fd091ca0f14e03d16e5'


def pre_pin():
    """SIMULATED PRE-PIN: r3a_faces as it was before the S2 pin (the two lines unset)."""
    return unittest.mock.patch.multiple(F, START_PERSON=None, T_START_POOL_SHA=PRE_PIN_SHA)


def class_pre_pin(cls):
    p = pre_pin()
    p.start()
    cls.addClassCleanup(p.stop)


def setUpModule():
    global TMP
    if not (os.path.ismount(D_MOUNT) and os.path.isdir('/data/chargen_data')):
        raise unittest.SkipTest('needs the data drive: /data is not a mount point holding chargen_data/ (the module '
                                'reads the pinned v2.1 MetaHuman library there and writes its MetaHuman-derived '
                                'states only there)')
    TMP = d_scratch('p26b_presets_')
    FX['inputs'] = F.Inputs()
    FX['smp'] = F.PoolSampler(FX['inputs'], F.SharedMeshGuard(FX['inputs']))   # the pin patch: v2, the pinned pool
    with v1():
        FX['v1'] = F.PoolSampler(FX['inputs'], F.SharedMeshGuard(FX['inputs']))    # r3a_pool_v1, kept byte for byte
    FX['names'] = sorted(F.short(p) for p in FX['inputs'].free)
    FX['recs'] = P.all_records(F.PoolSampler(FX['inputs'], None))


def tearDownModule():
    if TMP is not None and TMP.startswith(D_SCRATCH + os.sep):
        shutil.rmtree(TMP, ignore_errors=True)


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


def doc(n_keep=20, **over):
    names = FX['names']
    d = {'version': 'r3a_pool_v2', 'library': 'identity_v21', 'presets': names[:n_keep], 'dropped': names[n_keep:],
         'source': {'preset_table_sha256': 'a' * 64, 'preset_report_sha256': 'b' * 64}}
    d.update(over)
    return d


def v1():
    """r3a_pool_v1 as the default (before the pin patch): its draws and admissions, kept byte for byte."""
    return unittest.mock.patch.object(F, 'SAMPLER', 'r3a_pool_v1')


def cp(o):
    return json.loads(json.dumps(o))


def admits(tc, fn, *a, **kw):
    """fn(*a, **kw), with a refusal failing the test (an assertion, not an error)."""
    try:
        return fn(*a, **kw)
    except (F.R3aFaceError, P.PresetError, G.G14Error) as e:
        tc.fail(f'refused: {e}')


def refuses(tc, exc, want, fn, *a, **kw):
    """fn(*a, **kw) must raise exc naming want; any other exception, or none, fails the test."""
    try:
        fn(*a, **kw)
    except Exception as e:                                   # noqa: BLE001 - the type is the assertion
        tc.assertIsInstance(e, exc)
        tc.assertIn(want, str(e))
        return
    tc.fail(f'{exc.__name__} not raised')


class NoLabels(unittest.TestCase):
    def test_zz_nothing_label_shaped_was_opened(self):
        self.assertEqual(OPENED, [])


# ------------------------------------------------------------------------------------------------ the preset faces
class PresetFaces(unittest.TestCase):
    def refused(self, fn, state, want):
        with self.assertRaises(F.R3aFaceError) as cm:
            fn(state, FX['inputs'])
        self.assertIn(want, str(cm.exception))

    def test_ids_are_the_sorted_free_presets(self):
        ids = F.preset_ids(FX['inputs'])
        self.assertEqual([i for i, _k in ids], [f'r3a_preset_p{i:02d}' for i in range(28)])
        self.assertEqual([k for _i, k in ids], sorted(FX['inputs'].free))
        self.assertNotIn('Bo', [F.short(k) for _i, k in ids])
        for fid, _k in ids:
            self.assertTrue(F.PRESET_FACE_RE.fullmatch(fid))

    def test_each_preset_face_is_its_preset_alone(self):
        shas = set()
        for fid, key in F.preset_ids(FX['inputs']):
            st = F.preset_state(FX['smp'], fid)
            self.assertEqual(len(F.admit_preset(st, FX['inputs'])), 3)
            self.assertEqual((st['id'], st['preset'], st['rule'], st['draw_version'], st['level']),
                             (fid, F.short(key), F.PRESET_RULE, F.PRESET_RULE, 'preset'))
            self.assertEqual({json.dumps(w) for w in st['patch_weights'].values()},
                             {json.dumps({F.short(key): 1.0})})
            self.assertEqual((st['nearest_preset'], st['nearest_preset_in_preset_distances']), (F.short(key), 0.0))
            self.assertFalse(deep_keys(st) & LABEL_KEYS)
            self.assertNotIn('pool', st)
            shas.add(F.state_sha256(st))
        self.assertEqual(len(shas), 28)

    def test_preset_state_refuses_other_ids(self):
        for bad in ('r3a_preset_p28', 'r3a_preset_3', 'r3a_pool_mean', 'dev30600', None):
            with self.assertRaises(F.R3aFaceError):
                F.preset_state(FX['smp'], bad)

    def test_admit_preset_refusals(self):
        st = F.preset_state(FX['smp'], 'r3a_preset_p04')
        A = F.admit_preset

        def mod(f):
            s = cp(st)
            f(s)
            return s
        g = sorted(st['patch_weights'])[0]
        self.refused(A, mod(lambda s: s.update(id='r3a_preset_p05')), 'not a preset screening state')
        self.refused(A, mod(lambda s: s.update(preset=FX['names'][0])), 'not a preset screening state')
        for k, v in (('rule', 'x'), ('draw_version', 'r3a_pool_v1'), ('level', 'L2'), ('version', 'x')):
            self.refused(A, mod(lambda s: s.update({k: v})), 'not a preset screening state')
        self.refused(A, mod(lambda s: s.update(pool={'version': 'r3a_pool_v2'})), 'names no pool')
        self.refused(A, mod(lambda s: s['patch_weights'][g].update({FX['names'][0]: 0.0})),
                     'that one preset at weight 1.0')
        self.refused(A, mod(lambda s: s['patch_weights'].pop(g)), 'do not cover every group')
        d0 = sorted(st['placement']['delta_cm'])[0]
        self.refused(A, mod(lambda s: s['placement']['delta_cm'].update({d0: [0.1, 0.0, 0.0]})),
                     'the placement is not zero')
        self.refused(A, mod(lambda s: s['placement'].update(placement_weights={'x': 1.0})), 'the placement is not zero')
        o0 = sorted(st['offset']['offset_cm'])[0]
        self.refused(A, mod(lambda s: s['offset']['offset_cm'].update({o0: [0.1, 0.0, 0.0]})),
                     'the offset is not zero')
        self.refused(A, mod(lambda s: s['coeffs'].__setitem__(5, s['coeffs'][5] + 1e-6)), 'not the preset')
        self.refused(A, mod(lambda s: s.update(age='young')), "carries ['age']")

    def test_loaded_face_dispatches_presets(self):
        st = F.preset_state(FX['smp'], 'r3a_preset_p01')
        with unittest.mock.patch.object(F, 'admit_person', side_effect=AssertionError('admit_person')):
            with unittest.mock.patch.object(F, 'admit_pool_mean', side_effect=AssertionError('admit_pool_mean')):
                lf = F.loaded_face(st, F.state_sha256(st), FX['inputs'])
        self.assertEqual(lf.ref['id'], 'r3a_preset_p01')


# ------------------------------------------------------------------------------------------------ the v2 pool
class PoolDocument(unittest.TestCase):
    def bad(self, d, want):
        with self.assertRaises(F.R3aFaceError) as cm:
            F.pool_keys(d, FX['inputs'])
        self.assertIn(want, str(cm.exception))

    def test_a_valid_document(self):
        self.assertEqual(F.pool_min(), 3)                               # the pool3 amendment
        self.assertEqual(F.pool_min(), P._screen().R3A_POOL_MIN)
        keys = F.pool_keys(doc(), FX['inputs'])
        self.assertEqual([F.short(k) for k in keys], FX['names'][:20])
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(F.pool_keys(doc(5), FX['inputs'])), 5)
        self.assertEqual(len(F.pool_keys(doc(3), FX['inputs'])), 3)
        self.assertEqual(len(F.pool_keys(doc(28), FX['inputs'])), 28)
        r = F.pool_ref(doc())
        self.assertEqual(r, {'version': 'r3a_pool_v2', 'sha256': F.state_sha256(doc()), 'n_presets': 20})

    def test_refusals(self):
        names = FX['names']
        self.bad(doc(2), 'at least 3 presets, not 2')
        self.bad(dict(doc(), extra=1), 'exactly the keys')
        self.bad({k: v for k, v in doc().items() if k != 'source'}, 'exactly the keys')
        self.bad(dict(doc(), version='r3a_pool_v1'), 'not an r3a_pool_v2 pool document')
        self.bad(dict(doc(), library='identity_v1'), 'not an r3a_pool_v2 pool document')
        self.bad(dict(doc(), source={'preset_table_sha256': 'a' * 64}), 'source')
        self.bad(dict(doc(), source={'preset_table_sha256': 'a' * 64, 'preset_report_sha256': 'B' * 64}), 'source')
        self.bad(dict(doc(), presets=list(reversed(names[:20]))), 'sorted')
        self.bad(dict(doc(), presets=names[:20] + names[:1]), 'sorted')
        self.bad(dict(doc(), dropped=names[19:]), 'disjoint')
        self.bad(dict(doc(), dropped=names[21:]), 'not the 28 free presets')
        self.bad(dict(doc(), presets=sorted(names[:19] + ['Bo'])), 'not the 28 free presets')
        self.bad(dict(doc(), presets='x'), 'lists of preset names')
        self.bad([], 'exactly the keys')

    def bad_docs(self):
        names = FX['names']
        return [dict(doc(), extra=1), {k: v for k, v in doc().items() if k != 'source'},
                dict(doc(), version='r3a_pool_v1'), dict(doc(), library='identity_v1'),
                dict(doc(), source={'preset_table_sha256': 'a' * 64}), dict(doc(), source='x'),
                dict(doc(), source={'preset_table_sha256': 'a' * 64, 'preset_report_sha256': 'B' * 64}),
                dict(doc(), source={'preset_table_sha256': 'a' * 64, 'preset_report_sha256': 7}),
                dict(doc(), presets=list(reversed(names[:20]))), dict(doc(), presets=names[:20] + names[:1]),
                dict(doc(), dropped=list(reversed(names[20:]))), dict(doc(), dropped=names[19:]),
                dict(doc(), dropped=names[21:]), dict(doc(), presets=sorted(names[:19] + ['Bo'])),
                dict(doc(), presets='x'), dict(doc(), dropped=[1]), [], None, doc(2), doc(0)]

    def test_check_pool_doc_refuses_what_pool_keys_refuses(self):
        # the pool3 amendment: r3a_presets.check_pool_doc is pool_keys with the minimum as a parameter; on
        # the same documents both refuse with the same text (pool_keys' minimum is r3a_faces.pool_min(), 3 since the
        # sampler commit)
        n = 0
        for d in self.bad_docs():
            with self.subTest(d=str(d)[:60]):
                with self.assertRaises(F.R3aFaceError) as a:
                    F.pool_keys(cp(d), FX['inputs'])
                try:
                    P.check_pool_doc(cp(d), FX['inputs'], F.pool_min())
                    got = None
                except Exception as e:                       # noqa: BLE001 - the type is the assertion
                    got = (type(e).__name__, str(e))
                self.assertEqual(got, ('PresetError', str(a.exception)))
                n += 1
        self.assertEqual(n, 20)
        for k in (5, 20, 28):                                        # and the same keys where both accept
            self.assertEqual(P.check_pool_doc(doc(k), FX['inputs'], F.pool_min()), F.pool_keys(doc(k), FX['inputs']))

    def test_check_pool_doc_takes_the_screen_minimum_of_3(self):
        S = P._screen()
        self.assertEqual(S.R3A_POOL_MIN, 3)
        self.assertEqual([F.short(k) for k in admits(self, P.check_pool_doc, doc(3), FX['inputs'], S.R3A_POOL_MIN)],
                         FX['names'][:3])
        for k, want in ((2, 'at least 3 presets, not 2'), (0, 'at least 3 presets, not 0')):
            refuses(self, P.PresetError, want, P.check_pool_doc, doc(k), FX['inputs'], S.R3A_POOL_MIN)
        for bad_min in (0, -1, None, '3', 2.0):
            refuses(self, P.PresetError, 'at least', P.check_pool_doc, doc(3), FX['inputs'], bad_min)


V1_SHA = {'dev30600': '015eec8fcc85f2737c5bcd4dfe2c5ff3761e4df137730e7c5c8be143e5d4a826',   # drawn at a267eb5
          'dev30601': 'c848bc2aede2a837dd0807dec5137375fdb250f0ac3188f3641db604c5005b16',
          'dev30602': '4a65ecddcab6843d0aca83ef6e7f626381761767c9e540ca032c9feefb1795f8',
          'dev30603': 'eb9e950ab315aef3915b19808a18c23f642d943d855fd9005c60be37eb54734b',
          'dev30604': 'b6a2c5eb1b21fe22a1a9f4f9729ac75ba96500c460efadd4447f22c30eb7ae54'}


class V2Draw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = doc()
        cls.smp = F.PoolSampler(FX['inputs'], F.SharedMeshGuard(FX['inputs']), pool_doc=cls.d)
        cls.people = {pid: cls.smp.draw(pid, F.random.Random(k).randrange(1 << 30), k)[0]
                      for pid, k in (('dev30600', 30600), ('dev30601', 30601), ('dev30602', 30602))}
        cls.pm = F.pool_mean_state(cls.smp)

    def test_the_sampler(self):
        self.assertEqual((self.smp.name, self.smp.pool_ref), ('r3a_pool_v2', F.pool_ref(self.d)))
        self.assertEqual(self.smp.pool, F.pool_keys(self.d, FX['inputs']))
        self.assertEqual(FX['v1'].name, 'r3a_pool_v1')
        self.assertIsNone(FX['v1'].pool_doc)
        a = self.smp.stream(5, 30600, 'base', 1)[1]
        b = FX['v1'].stream(5, 30600, 'base', 1)[1]
        self.assertNotEqual(a, b)                                     # v2's streams are its own
        with self.assertRaises(F.R3aFaceError):
            F.PoolSampler(FX['inputs'], None, pool_doc=doc(2))
        with unittest.mock.patch.object(F, 'POOL_V2_SHA', None):       # an unpinned v2 has no default pool
            with self.assertRaises(F.R3aFaceError) as cm:
                F.PoolSampler(FX['inputs'], None)
            self.assertIn('is not pinned yet', str(cm.exception))

    def test_the_pin_patch(self):
        # 18 Nov: SAMPLER r3a_pool_v2 over runner/data/r3a_pool_v2.json at POOL_V2_SHA (the coordinator's real preset
        # pass on a267eb5: 3 presets). Its pooled mean failed S1 (read s1-g14a): T-START stays v1 until S2's pin
        self.assertEqual((F.SAMPLER, M.SAMPLER), ('r3a_pool_v2', 'r3a_pool_v2'))
        self.assertEqual(F.POOL_V2_SHA, '4de4e7e000690a23b498544bb7bd27f33179d2c78d9b0982b6fdec5084e3ce39')
        self.assertEqual(F.POOL_V2_FILE, os.path.join(ROOT, 'runner', 'data', 'r3a_pool_v2.json'))
        with open(F.POOL_V2_FILE, 'rb') as f:
            data = f.read()
        self.assertEqual(hashlib.sha256(data).hexdigest(), F.POOL_V2_SHA)
        pinned = F.pinned_pool_doc()
        self.assertEqual(F.canonical_bytes(pinned), data)
        self.assertEqual((len(pinned['presets']), len(pinned['dropped'])), (3, 25))
        self.assertFalse(deep_keys(pinned) & LABEL_KEYS)
        self.assertEqual((FX['smp'].name, FX['smp'].pool_ref), ('r3a_pool_v2', F.pool_ref(pinned)))
        pm = F.pool_mean_state(FX['smp'])
        self.assertEqual(F.state_sha256(pm), 'dccd7bc31be6ae13a129529c38682233b7d20f4eb6d0a2531e6fd085dee8d5af')  # S1's
        self.assertEqual(len(admits(self, F.admit_pool_mean, pm, FX['inputs'])), 3)   # the pinned pool by default
        self.assertEqual(F.T_START_POOL_SHA, 'bb90cafac794264d7c35796778057cc8468d6de6b3e351b43b34773272893e07')  # S2 pin

    def pinned(self, data, sha=None):
        d = d_scratch('pin_', TMP)
        path = os.path.join(d, 'r3a_pool_v2.json')
        with open(path, 'wb') as f:
            f.write(data)
        stack = [unittest.mock.patch.object(F, 'SAMPLER', 'r3a_pool_v2'),
                 unittest.mock.patch.object(F, 'POOL_V2_FILE', path),
                 unittest.mock.patch.object(F, 'POOL_V2_SHA', sha or hashlib.sha256(data).hexdigest())]
        for p in stack:
            p.start()
            self.addCleanup(p.stop)

    def test_the_pinned_pool_is_the_v2_default(self):
        self.pinned(F.canonical_bytes(self.d))
        smp = admits(self, F.PoolSampler, FX['inputs'], None)
        self.assertEqual((smp.name, smp.pool_ref), ('r3a_pool_v2', F.pool_ref(self.d)))
        st = self.people['dev30601']
        self.assertEqual(len(admits(self, F.admit_person, st, FX['inputs'])), 3)
        self.assertEqual(len(admits(self, F.admit_pool_mean, self.pm, FX['inputs'])), 3)
        with self.assertRaises(F.R3aFaceError) as cm:
            F.admit_person(st, FX['inputs'], doc(21))                   # an explicit document still wins
        self.assertIn("the state's pool is not the given pool document", str(cm.exception))

    def test_the_pinned_pool_fails_closed(self):
        for data, sha, want in ((F.canonical_bytes(self.d), '0' * 64, 'not at its pinned sha256'),
                                (json.dumps(self.d, indent=1).encode(), None, 'not canonical')):
            with self.subTest(want=want):
                self.pinned(data, sha)
                with self.assertRaises(F.R3aFaceError) as cm:
                    F.PoolSampler(FX['inputs'], None)
                self.assertIn(want, str(cm.exception))
                with self.assertRaises(F.R3aFaceError) as cm:
                    F.admit_person(self.people['dev30600'], FX['inputs'])
                self.assertIn(want, str(cm.exception))
        with unittest.mock.patch.object(F, 'POOL_V2_FILE', os.path.join(TMP, 'none.json')):
            with self.assertRaises(F.R3aFaceError) as cm:
                F.pinned_pool_doc()
            self.assertIn('cannot be read', str(cm.exception))

    def test_a_v2_person_uses_only_the_pool(self):
        pool = set(self.d['presets'])
        for pid, st in self.people.items():
            self.assertEqual((st['draw_version'], st.get('pool')), ('r3a_pool_v2', F.pool_ref(self.d)))
            used = {p for wd in st['patch_weights'].values() for p in wd}
            self.assertTrue(used <= pool, pid)
            self.assertTrue(set(st['base']['presets']) <= pool, pid)
            for m in st['patch_mixes'].values():
                if m is not None:
                    self.assertTrue(set(m['presets']) <= pool and set(m['mix']) <= pool, pid)
            self.assertFalse(deep_keys(st) & LABEL_KEYS)
            self.assertEqual(len(F.admit_person(st, FX['inputs'], self.d)), 3)
            self.assertEqual(len(F.admit_draw(self.smp, pid, st['seed'], st['k'], st)), 3)

    def test_a_pool_of_3_draws_with_capped_mixes(self):
        # the pool3 amendment: base and patch mix sizes are capped at the pool size; with 3 presets every base holds
        # all 3, and every person draws and is admitted (uncapped, the base pick of 4 or 5 from 3 cannot be made)
        d = doc(3)
        smp = F.PoolSampler(FX['inputs'], F.SharedMeshGuard(FX['inputs']), pool_doc=d)
        pool = set(d['presets'])
        sizes = set()
        for k in range(30625, 30631):
            try:
                st = smp.draw(f'dev{k}', F.random.Random(k).randrange(1 << 30), k)[0]
            except Exception as e:                                     # noqa: BLE001 - any failure is the assertion
                self.fail(f'dev{k}: {type(e).__name__}: {e}')
            self.assertEqual(sorted(st['base']['presets']), sorted(pool))
            self.assertEqual(len(st['base']['weights']), 3)
            mixes = [m for m in st['patch_mixes'].values() if m is not None]
            sizes |= {len(m['presets']) for m in mixes}
            for m in mixes:
                self.assertTrue(set(m['presets']) <= pool and 2 <= len(m['presets']) <= 3)
                self.assertEqual(len(set(m['presets'])), len(m['presets']))
            self.assertTrue({p for wd in st['patch_weights'].values() for p in wd} <= pool)
            self.assertEqual(len(admits(self, F.admit_person, st, FX['inputs'], d)), 3)
            self.assertEqual(len(admits(self, F.admit_draw, smp, f'dev{k}', st['seed'], st['k'], st)), 3)
        self.assertEqual(sizes, {2, 3})                                 # patch mixes of 2 and of 3 (the whole pool)
        p = smp.person(5, 30625, 1)                                     # the base pick itself
        self.assertEqual((len(p['presets']), len(p['weights'])), (3, 3))

    def test_v1_draws_are_byte_identical(self):
        # the cap leaves r3a_pool_v1 unchanged (28 presets: min(n, 28) is n): these state sha256 were drawn at
        # a267eb5, before the cap; the v1 pooled mean stays T-START's 68d772d3...
        for pid, want in V1_SHA.items():
            k = int(pid[3:])
            st = FX['v1'].draw(pid, F.random.Random(k).randrange(1 << 30), k)[0]
            self.assertEqual(F.state_sha256(st), want, pid)
        self.assertEqual(F.state_sha256(F.pool_mean_state(FX['v1'])),
                         '68d772d33a701b3cafca0d4b3e3807b3d1ec16a35e282fd091ca0f14e03d16e5')

    def test_v2_admission_refusals(self):
        st = self.people['dev30600']
        with self.assertRaises(F.R3aFaceError) as cm:
            F.admit_person(st, FX['inputs'])                           # no pool document: the pinned pool
        self.assertIn("the state's pool is not the given pool document", str(cm.exception))
        with v1():
            with self.assertRaises(F.R3aFaceError) as cm:
                F.admit_person(st, FX['inputs'])                       # v1 the default: the v1 rule
            self.assertIn('not an r3a_pool_v1 L2 identity_v21 state', str(cm.exception))
        with self.assertRaises(F.R3aFaceError) as cm:
            F.admit_person(st, FX['inputs'], doc(21))                   # another pool
        self.assertIn("the state's pool is not the given pool document", str(cm.exception))
        s = cp(st)
        g = sorted(s['patch_weights'])[0]
        s['patch_weights'][g][FX['names'][27]] = 0.0                    # a weight outside the pool
        with self.assertRaises(F.R3aFaceError) as cm:
            F.admit_person(s, FX['inputs'], self.d)
        self.assertIn('a weight names a preset outside the v2 pool', str(cm.exception))
        s = cp(st)
        s['placement']['placement_weights'][FX['names'][27]] = 0.0     # a placement weight outside the pool
        refuses(self, F.R3aFaceError, 'a placement weight names a preset outside the v2 pool', F.admit_person, s,
                FX['inputs'], self.d)
        s = cp(st)
        s['base']['presets'] = s['base']['presets'] + [FX['names'][27]]  # a base preset outside the pool
        refuses(self, F.R3aFaceError, 'a base preset is outside the v2 pool', F.admit_person, s, FX['inputs'], self.d)
        s = cp(st)
        s.pop('pool')
        with self.assertRaises(F.R3aFaceError) as cm:
            F.admit_person(s, FX['inputs'], self.d)
        self.assertIn("the state's pool is not the given pool document", str(cm.exception))
        v1s, _ = FX['v1'].draw('dev30600', st['seed'], st['k'])
        with self.assertRaises(F.R3aFaceError) as cm:
            F.admit_person(v1s, FX['inputs'], self.d)                   # a v1 state against a pool document
        self.assertIn('not an r3a_pool_v2 L2 identity_v21 state', str(cm.exception))
        self.assertNotEqual(F.canonical_bytes(v1s), F.canonical_bytes(st))
        with unittest.mock.patch.object(F, 'POOL_V2_SHA', None):
            with self.assertRaises(F.R3aFaceError) as cm:
                F.admit_person(st, FX['inputs'])
            self.assertIn('is not pinned yet', str(cm.exception))

    def test_the_v2_pooled_mean(self):
        pm = self.pm
        self.assertEqual((pm['rule'], pm['draw_version'], pm['pool']),
                         ('r3a_uniform_passing_presets_v2', 'r3a_pool_v2', F.pool_ref(self.d)))
        for w in pm['patch_weights'].values():
            self.assertEqual(sorted(w), self.d['presets'])
            self.assertEqual(sum(w.values()), 1.0)
        self.assertEqual(len(F.admit_pool_mean(pm, FX['inputs'], self.d)), 3)
        self.assertNotEqual(F.state_sha256(pm), F.T_START_POOL_SHA)
        v1 = F.pool_mean_state(FX['v1'])                               # v1 unchanged, byte for byte
        self.assertEqual(F.state_sha256(v1), PRE_PIN_SHA)              # T-START's mean before the S2 pin
        for d, want in ((None, "the state's pool is not"), (doc(21), "the state's pool is not")):
            with self.assertRaises(F.R3aFaceError) as cm:
                F.admit_pool_mean(pm, FX['inputs'], d)
            self.assertIn(want, str(cm.exception))
        with self.assertRaises(F.R3aFaceError) as cm:
            F.admit_pool_mean(v1, FX['inputs'], self.d)
        self.assertIn('not the r3a pooled-mean state', str(cm.exception))
        s = cp(pm)
        g = sorted(s['patch_weights'])[0]
        ks = sorted(s['patch_weights'][g])
        s['patch_weights'][g][ks[0]] += 0.01
        s['patch_weights'][g][ks[1]] -= 0.01
        with self.assertRaises(F.R3aFaceError) as cm:
            F.admit_pool_mean(s, FX['inputs'], self.d)
        self.assertIn("a group is not the exact uniform mix of the v2 pool's presets", str(cm.exception))


# ------------------------------------------------------------------------------------------------ r3a_presets
class Records(unittest.TestCase):
    def test_the_shots(self):
        shots = P.preset_shots()
        self.assertEqual(len(shots), 8)
        pool = T.pool_screen_shots()
        self.assertTrue(all(s in pool for s in shots))                  # the pooled mean's own screening shots
        got = sorted((dict(s['skin'])['skin.set_texture']['index'], dict(s['skin'])['skin.set_tone']['tone'])
                     for s in shots)
        self.assertEqual(got, sorted((i, t) for i in (0, 87) for t in T.TONES))
        self.assertEqual(P.PRESET_TEXTURES, (T.POOL_TEXTURES[0], T.POOL_TEXTURES[4]))

    def test_the_records(self):
        recs = FX['recs']
        self.assertEqual(list(recs), [f'r3a_preset_p{i:02d}' for i in range(28)])
        recipes = set()
        for fid, (rec, st) in recs.items():
            self.assertEqual(M.problems(rec), [])
            self.assertEqual(rec['person_id'], f'r3a_preset:identity_v21:p{fid[-2:]}')
            self.assertEqual(rec['meta']['face_state_sha256'], F.state_sha256(st))
            self.assertEqual(rec['meta']['face_state_sha256'], F.state_sha256(F.preset_state(FX['smp'], fid)))
            self.assertEqual(rec['shots'], P.preset_shots())
            self.assertFalse(deep_keys(rec) & LABEL_KEYS)
            recipes.add(rec['meta']['recipe_sha256'])
            row = P.people_row(rec, [hashlib.sha256(f'{fid}{i}'.encode()).hexdigest() for i in range(8)])
            self.assertEqual((row['population'], row['block'], row['cell'], row['library'], row['k']),
                             ('r3a_preset', None, None, 'identity_v21', None))
            self.assertEqual([s['shot'] for s in row['shots']], [s['ref'] for s in rec['shots']])
            with self.assertRaises(P.PresetError):
                P.people_row(rec, ['0' * 64] * 7)
        self.assertEqual(len(recipes), 28)
        again = P.all_records(F.PoolSampler(FX['inputs'], None))
        self.assertEqual({k: v[0] for k, v in again.items()}, {k: v[0] for k, v in recs.items()})

    def test_the_shot_list(self):
        sl = P.shot_list(FX['recs'])
        self.assertEqual((sl['n_presets'], sl['n_shots'], sl['textures']), (28, 224, [0, 87]))
        self.assertEqual(sorted(x['preset'] for x in sl['presets']), FX['names'])
        self.assertFalse(deep_keys(sl) & LABEL_KEYS)

    def test_person_ids(self):
        self.assertEqual(P.person_id('r3a_preset_p07'), 'r3a_preset:identity_v21:p07')
        for bad in ('r3a_preset_7', 'dev30600', None):
            with self.assertRaises(P.PresetError):
                P.person_id(bad)


def fake_png(text):
    h = hashlib.sha256(text.encode()).digest()
    return R.pngstrip().strip(R.pngstrip().write_rgb(2, 2, h[:12]))


SESSION_PROBLEMS = []


def fake_render_one(R_, T_, fid, face_sha, faces, out, device, tier, threads, template):
    """The render step without Blender: each shot's file a small stripped PNG, each row as render_preset writes it."""
    # what the real session needs, recorded (a test asserts none): the face, and the start its self test checks
    pm = faces.get(F.POOL_MEAN_FACE) or {}
    if set(faces) != {fid, F.POOL_MEAN_FACE} or faces[fid]['sha256'] != face_sha or \
            pm.get('sha256') != F.T_START_POOL_SHA:
        SESSION_PROBLEMS.append(f'{fid}: the session faces are not the preset and the registered start')
    else:
        with open(pm['path'], 'rb') as f:
            if hashlib.sha256(f.read()).hexdigest() != F.T_START_POOL_SHA:
                SESSION_PROBLEMS.append(f'{fid}: the registered start file is not at T_START_POOL_SHA')
    built = tuple(R_.built_for(template))
    os.makedirs(os.path.join(out, fid), exist_ok=True)
    rows = []
    for sh in P.preset_shots():
        data = fake_png(f'{fid} {sh["ref"]} {out}')
        with open(os.path.join(out, fid, f'{sh["ref"]}.png'), 'wb') as f:
            f.write(data)
        rows.append({'person_id': P.person_id(fid), 'face_id': fid, 'ref': sh['ref'],
                     'image_sha256': hashlib.sha256(data).hexdigest(), 'size': [2, 2], 'tier': tier,
                     'env_status': R_.POOL_ENV_STATUS, 'character_rows_sha256': T_.sha_of(R_.pool_start_rows(sh, built)),
                     'summary': {}, 'smoke': False})
    return rows, {'total_s': 0.0}


def mount_of(path):
    p = os.path.realpath(path)
    while not os.path.ismount(p):
        p = os.path.dirname(p)
    return p


S1_SESSIONS = []


def fake_render_mean(pool_sha, faces, out, device, tier, threads=2, smoke=False, template=None, r3a_pool=None):
    """render_pool_mean without Blender: the 32 screening shots as small stripped PNGs, each row as render_pool_mean
    writes it (with a stand-in shot record); what the session would need is recorded (S1_SESSIONS)."""
    S1_SESSIONS.append({'faces': sorted(faces), 'sha': pool_sha, 'pool': None if r3a_pool is None else
                        F.pool_ref(r3a_pool), 'smoke': smoke})
    built = tuple(R.built_for(template))
    PC = R._camera()
    os.makedirs(os.path.join(out, 'r3a_pool_mean'), exist_ok=True)
    rows = []
    for i, sh in enumerate(T.pool_screen_shots()):
        data = fake_png(f'mean {sh["ref"]} {out}')
        with open(os.path.join(out, 'r3a_pool_mean', f'{sh["ref"]}.png'), 'wb') as f:
            f.write(data)
        rec = {k: f'standin_{k}' for k in PC.MATCH_NEED}
        rec.update(version=PC.RECORD_VERSION, projection={'mm_per_px_face_ctr': 0.25}, res=[2, 2], ev=float(i),
                   resolved=True, h3={'zone': 'h3'}, face_frac_applied=0.36, ev_clipped=False)
        rows.append({'person_id': 'r3a_pool_mean', 'shot': None, 'tier': tier, 'yaw_asked': None,
                     'h3_zone_drawn': None, 'env_class': None, 'env_source': 'episode start environment',
                     'env_status': R.POOL_ENV_STATUS, 'smoke': False, 'ref': sh['ref'],
                     'image_sha256': hashlib.sha256(data).hexdigest(), 'size': [2, 2],
                     'character_rows_sha256': T.sha_of(R.pool_start_rows(sh, built)),
                     'summary': R.shot_summary(rec), '_record': rec})
    return rows, {'total_s': 0.0}


class S1Mean(unittest.TestCase):
    """The S1 enabler: render-mean and stage-mean of the v2 pooled mean of a pool document."""

    @classmethod
    def setUpClass(cls):
        class_pre_pin(cls)                                             # SIMULATED PRE-PIN: S1 ran before the pin
        cls.d = d_scratch('s1_', TMP)
        cls.doc = doc(3)
        cls.pd = os.path.join(cls.d, 'pool.json')
        with open(cls.pd, 'wb') as f:
            f.write(F.canonical_bytes(cls.doc))
        cls.psha = F.pool_sha256(cls.doc)
        cls.pm = F.pool_mean_state(F.PoolSampler(FX['inputs'], None, pool_doc=cls.doc))
        cls.out = os.path.join(cls.d, 'mean')
        del S1_SESSIONS[:]
        cls.err = None
        try:
            cls.sm, cls.rows = P.render_mean(cls.out, TEMPLATE, cls.pd, cls.psha, render_fn=fake_render_mean)
        except Exception as e:                                         # noqa: BLE001 - asserted in setUp
            cls.err = f'{type(e).__name__}: {e}'

    def setUp(self):
        self.assertIsNone(self.err)                                     # render-mean of the fixture pool went
        for n, v in (('D_DATA', self.d), ('D_MOUNT', mount_of(self.d))):
            p = unittest.mock.patch.object(G, n, v)
            p.start()
            self.addCleanup(p.stop)

    def test_the_render_folder(self):
        sha = F.state_sha256(self.pm)
        self.assertEqual(S1_SESSIONS, [{'faces': ['r3a_pool_mean'], 'sha': sha, 'pool': F.pool_ref(self.doc),
                                        'smoke': False}])
        self.assertNotEqual(sha, F.T_START_POOL_SHA)
        with open(os.path.join(self.out, 'states', 'r3a_pool_mean.json'), 'rb') as f:
            self.assertEqual(f.read(), F.canonical_bytes(self.pm))      # the recomputed v2 mean, byte for byte
        sm = self.sm
        self.assertEqual((sm['version'], sm['smoke'], sm['n_images'], sm['pool_mean_state_sha256'], sm['people'],
                          sm['s1']), (R.VERSION, False, 32, sha, [], {'pool_doc_sha256': self.psha,
                                                                      'pool': F.pool_ref(self.doc)}))
        self.assertEqual(len(R.shot_records(self.out)), 32)
        self.assertFalse(deep_keys(sm) & LABEL_KEYS)

    def test_render_refusals(self):
        for args, want in (((os.path.join(ROOT, 'p26b_s1_never_made'), TEMPLATE, self.pd, self.psha),
                            'inside the repository'),
                           ((os.path.join(self.d, 'r1'), TEMPLATE, self.pd, '0' * 64), 'the pool document'),
                           ((os.path.join(self.d, 'r1'), TEMPLATE, self.pd, 'x'), 'the pool document'),
                           ((self.out, TEMPLATE, self.pd, self.psha), 'written once')):
            refuses(self, P.PresetError, want, P.render_mean, *args, render_fn=fake_render_mean)
        refuses(self, R.RenderError, 'mh:', P.render_mean, os.path.join(self.d, 'r1'), None, self.pd, self.psha,
                render_fn=fake_render_mean)
        small = os.path.join(self.d, 'pool2.json')
        with open(small, 'wb') as f:
            f.write(F.canonical_bytes(doc(2)))
        refuses(self, P.PresetError, 'at least 3 presets', P.render_mean, os.path.join(self.d, 'r1'), TEMPLATE,
                small, F.pool_sha256(doc(2)), render_fn=fake_render_mean)
        loose = os.path.join(self.d, 'pool_loose.json')
        data = json.dumps(self.doc, indent=1).encode()
        with open(loose, 'wb') as f:
            f.write(data)
        refuses(self, P.PresetError, 'not canonical', P.render_mean, os.path.join(self.d, 'r1'), TEMPLATE, loose,
                hashlib.sha256(data).hexdigest(), render_fn=fake_render_mean)
        ext4 = tempfile.mkdtemp(prefix='p26b_not_d_', dir='/var/tmp')   # an empty folder off D:, removed below
        try:
            refuses(self, P.PresetError, 'strictly under', P.render_mean, os.path.join(ext4, 'out'), TEMPLATE,
                    self.pd, self.psha, render_fn=fake_render_mean)
            self.assertEqual(os.listdir(ext4), [])
        finally:
            shutil.rmtree(ext4, ignore_errors=True)
        self.assertFalse(os.path.lexists(os.path.join(self.d, 'r1')))

    def test_the_stage(self):
        st = os.path.join(self.d, 'st')
        sm = admits(self, P.stage_mean, self.out, self.pd, self.psha, st, 'g14-s1-test', 's1-g14a')
        self.assertEqual((sm['version'], sm['n_images'], sm['face_sha256'], sm['blocked_label_opens']),
                         (G.MEAN_STAGE_VERSION, 32, F.state_sha256(self.pm), 0))
        with open(os.path.join(st, 'people_pool.json')) as f:
            people = json.load(f)
        self.assertEqual([(r['person_id'], r['population'], r['face_sha256'], len(r['shots'])) for r in people],
                         [(M.POOL_MEAN_ID, M.POOL_MEAN_POPULATION, F.state_sha256(self.pm), 32)])
        spec, gsm = G.load_spec(os.path.join(st, 'read_spec.json'))
        self.assertEqual((gsm['version'], len(spec['images']), spec['read_id']), (G.MEAN_STAGE_VERSION, 32, 's1-g14a'))
        self.assertEqual(G.STAGE_KINDS[gsm['version']], ('pool',))
        self.assertEqual(sorted(os.listdir(os.path.join(st, 'stage'))), sorted(spec['images']))
        refuses(self, P.PresetError, 'written once', P.stage_mean, self.out, self.pd, self.psha, st, 'g14-s1-test',
                's1-g14a')

    def test_stage_refusals(self):
        other = os.path.join(self.d, 'pool_other.json')
        with open(other, 'wb') as f:
            f.write(F.canonical_bytes(doc(4)))
        for args, want in (((self.out, other, F.pool_sha256(doc(4)), os.path.join(self.d, 'x1'), 'r', 'q'),
                            "not render-mean's for this pool document"),
                           ((self.out, self.pd, '0' * 64, os.path.join(self.d, 'x1'), 'r', 'q'), 'the pool document'),
                           ((self.out, self.pd, self.psha, os.path.join(self.d, 'x1'), 'r/x', 'q'), 'plain names'),
                           ((self.out, self.pd, self.psha, os.path.join(ROOT, 'p26b_s1_never'), 'r', 'q'),
                            'inside the repository')):
            refuses(self, P.PresetError, want, P.stage_mean, *args)
        self.assertFalse(os.path.lexists(os.path.join(self.d, 'x1')))


class RenderAndStage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class_pre_pin(cls)                                             # SIMULATED PRE-PIN: the preset pass ran before it
        cls.d = d_scratch('rs_', TMP)
        ids = list(FX['recs'])
        cls.a, cls.b = os.path.join(cls.d, 'a'), os.path.join(cls.d, 'b')
        with v1():          # the pin patch: the preset pass rendered under v1, whose mean is T-START's (still v1)
            cls.sma, _ = P.render(cls.a, TEMPLATE, only=ids[:14], recs=FX['recs'], render_one=fake_render_one)
            cls.smb, _ = P.render(cls.b, TEMPLATE, only=ids[14:], recs=FX['recs'], render_one=fake_render_one)

    def test_no_preset_render_until_a_start_is_pinned(self):
        # the pin patch with T-START still v1 (S1 failed): the v2 default's start slot is not at T-START, so render
        # refuses before any session (no gated start exists until S2's pin)
        out = os.path.join(self.d, 'v2_default')
        refuses(self, P.PresetError, 'not at T_START_POOL_SHA', P.render, out, TEMPLATE, only=list(FX['recs'])[:1],
                recs=FX['recs'], render_one=fake_render_one)
        self.assertEqual(os.listdir(os.path.join(out, 'states')), [])

    def setUp(self):
        for n, v in (('D_DATA', self.d), ('D_MOUNT', mount_of(self.d))):
            p = unittest.mock.patch.object(G, n, v)
            p.start()
            self.addCleanup(p.stop)

    def test_the_render_folder(self):
        self.assertEqual(SESSION_PROBLEMS, [])
        sm = self.sma
        self.assertEqual((sm['version'], sm['smoke'], sm['n_images'], sm['blocked_label_opens']),
                         ('r3a_preset_render_v1', False, 14 * 8, 0))
        self.assertEqual([x['face_id'] for x in sm['presets']], list(FX['recs'])[:14])
        for x in sm['presets']:
            rec, st = FX['recs'][x['face_id']]
            with open(os.path.join(self.a, 'states', f'{x["face_id"]}.json'), 'rb') as f:
                data = f.read()
            self.assertEqual(data, F.canonical_bytes(st))
            self.assertEqual(hashlib.sha256(data).hexdigest(), x['face_state_sha256'])
            self.assertEqual(x['recipe_sha256'], rec['meta']['recipe_sha256'])
        self.assertEqual(sm['start_registered'], {'id': 'r3a_pool_mean', 'sha256': F.T_START_POOL_SHA})
        self.assertEqual(sorted(os.listdir(os.path.join(self.a, 'states'))),
                         sorted([f'{i}.json' for i in list(FX['recs'])[:14]] + ['r3a_pool_mean.json']))
        _sm, rows = P.screen_rows(self.a, FX['recs'])
        self.assertEqual(len(rows), 14)

    def test_the_test_folders_are_on_d(self):
        for d in (TMP, self.d, self.a, self.b):
            self.assertTrue(os.path.realpath(d).startswith(D_SCRATCH + os.sep), d)
            self.assertEqual(os.stat(d).st_dev, os.stat(D_MOUNT).st_dev, d)

    def test_render_out_is_on_d_and_outside_the_repo(self):
        inside = os.path.join(ROOT, 'p26b_preset_out_never_made')
        self.assertFalse(os.path.lexists(inside))
        refuses(self, P.PresetError, 'inside the repository', P.render, inside, TEMPLATE, only=['r3a_preset_p01'],
                recs=FX['recs'], render_one=fake_render_one)
        self.assertFalse(os.path.lexists(inside))
        ext4 = tempfile.mkdtemp(prefix='p26b_not_d_', dir='/var/tmp')   # an empty folder off D:, removed below
        try:
            self.assertNotEqual(os.stat(ext4).st_dev, os.stat(D_MOUNT).st_dev)
            out = os.path.join(ext4, 'out')
            refuses(self, P.PresetError, 'strictly under', P.render, out, TEMPLATE, only=['r3a_preset_p01'],
                    recs=FX['recs'], render_one=fake_render_one)
            self.assertEqual(os.listdir(ext4), [])
            with unittest.mock.patch.object(G, 'D_MOUNT', ext4):         # D: not mounted where it should be
                refuses(self, P.PresetError, 'is not mounted', P.render, os.path.join(self.d, 'r3'), TEMPLATE,
                        only=['r3a_preset_p01'], recs=FX['recs'], render_one=fake_render_one)
            self.assertFalse(os.path.lexists(os.path.join(self.d, 'r3')))
        finally:
            shutil.rmtree(ext4, ignore_errors=True)   # empty unless a guard failed (then the assertion above fails)

    def test_render_refusals(self):
        out = os.path.join(self.d, 'r1')
        with self.assertRaises(R.RenderError):
            P.render(out, None, recs=FX['recs'], render_one=fake_render_one)         # topo: a smoke only
        with self.assertRaises(P.PresetError):
            P.render(out, TEMPLATE, only=['r3a_preset_p99'], recs=FX['recs'], render_one=fake_render_one)
        with self.assertRaises(P.PresetError):
            P.render(out, TEMPLATE, only=['r3a_preset_p01', 'r3a_preset_p01'], recs=FX['recs'],
                     render_one=fake_render_one)
        refuses(self, P.PresetError, 'written once', P.render, self.a, TEMPLATE, only=['r3a_preset_p01'],
                recs=FX['recs'], render_one=fake_render_one)
        with unittest.mock.patch.object(F, 'T_START_POOL_SHA', '0' * 64):     # the start must be T-START's
            refuses(self, P.PresetError, 'not at T_START_POOL_SHA', P.render, os.path.join(self.d, 'r2'), TEMPLATE,
                    only=['r3a_preset_p01'], recs=FX['recs'], render_one=lambda *a: ([], {}))
        self.assertFalse(os.path.exists(out))

    def stage(self, name, dirs=None, **kw):
        return P.stage(dirs or [self.a, self.b], os.path.join(self.d, name), 'g14-presets-test', 'presets-1',
                       recs=FX['recs'], **kw)

    def test_the_stage(self):
        sm = self.stage('s1')
        out = os.path.join(self.d, 's1')
        self.assertEqual((sm['version'], sm['n_presets'], sm['n_images'], sm['blocked_label_opens']),
                         (G.PRESET_STAGE_VERSION, 28, 224, 0))
        self.assertEqual(P.PRESET_STAGE_VERSION, G.PRESET_STAGE_VERSION)
        with open(os.path.join(out, 'people_preset.json')) as f:
            people = json.load(f)
        self.assertEqual([p['person_id'] for p in people], [r['person_id'] for r, _s in FX['recs'].values()])
        spec, gsm = admits(self, G.load_spec, os.path.join(out, 'read_spec.json'))   # the coordinator's read takes it
        self.assertEqual((gsm['version'], len(spec['images'])), (G.PRESET_STAGE_VERSION, 224))
        for n, h in spec['images'].items():
            with open(os.path.join(out, 'stage', n), 'rb') as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), h)
        self.assertEqual(sorted(spec['images'].values()), sorted(s['image_sha256'] for p in people for s in p['shots']))
        cmds = G.screen_commands(out, '/x/out.json', '/x/ledger.json', 'pin', 'g14:run', py='py',
                                 kinds=G.STAGE_KINDS[gsm['version']])
        self.assertEqual(len(cmds), 1)
        self.assertIn(os.path.join(out, 'people_preset.json'), cmds[0])
        self.assertIn(os.path.join(out, 'screen_preset', 'g14_table.jsonl'), cmds[0])
        with open(os.path.join(out, 'stage_manifest.json'), 'rb') as f:
            raw = f.read()
        with open(os.path.join(out, 'stage_manifest.json'), 'wb') as f:
            f.write(raw.replace(b'preset read v1', b'preset read v9'))
        with self.assertRaises(G.G14Error):
            G.load_spec(os.path.join(out, 'read_spec.json'))

    def test_stage_refusals(self):
        refuses(self, P.PresetError, '14 of the 28 presets', self.stage, 's2', dirs=[self.a])
        inside = os.path.join(ROOT, 'p26b_stage_out_never_made')            # the review's NIT: the message reads right
        refuses(self, P.PresetError, 'OUT lies inside the repository', P.stage, [self.a, self.b], inside,
                'g14-presets-test', 'presets-1', recs=FX['recs'])
        self.assertFalse(os.path.lexists(inside))
        with self.assertRaises(P.PresetError) as cm:
            self.stage('s3', dirs=[self.a, self.a])
        self.assertIn('each render folder once', str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(self.d, 's2')) or os.path.exists(os.path.join(self.d, 's3')))
        c = os.path.join(self.d, 'c')                                       # a tampered image
        shutil.copytree(self.b, c)
        fid = list(FX['recs'])[20]
        ref = P.preset_shots()[3]['ref']
        with open(os.path.join(c, fid, f'{ref}.png'), 'wb') as f:
            f.write(fake_png('another'))
        with self.assertRaises(P.PresetError) as cm:
            self.stage('s4', dirs=[self.a, c])
        self.assertIn("is not the row's stripped PNG", str(cm.exception))
        recs = dict(FX['recs'])                                             # the folder rendered another face
        r, st = recs[fid]
        recs[fid] = (dict(r, meta=dict(r['meta'], face_state_sha256='0' * 64)), st)
        with self.assertRaises(P.PresetError) as cm:
            P.screen_rows(self.b, recs)
        self.assertIn('another face or recipe', str(cm.exception))


class BuildPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = d_scratch('pool_', TMP)
        cls.people = [P.people_row(rec, [hashlib.sha256(f'{fid} {i}'.encode()).hexdigest() for i in range(8)])
                      for fid, (rec, _st) in FX['recs'].items()]
        cls.pp = os.path.join(cls.d, 'people_preset.json')
        with open(cls.pp, 'w') as f:
            json.dump(cls.people, f)
        cls.S = P._screen()
        cls.amend = [{'file': cls.S.R3A_AMENDMENT, 'sha256': dict(cls.S.AMENDMENTS)[cls.S.R3A_AMENDMENT]},
                     {'file': P.PRESET_AMENDMENT, 'sha256': dict(cls.S.AMENDMENTS)[P.PRESET_AMENDMENT]},
                     {'file': P.POOL3_AMENDMENT, 'sha256': dict(cls.S.AMENDMENTS)[P.POOL3_AMENDMENT]}]

    def files(self, name, rows=None, fail=(3, 9), **rep):
        rows = rows if rows is not None else [
            dict(p, verdict='FAIL' if i in fail else 'PASS', screen={'prereg_amendments': self.amend},
                 shots=[dict(s, verdict='PASS') for s in p['shots']]) for i, p in enumerate(self.people)]
        t = os.path.join(self.d, f'{name}.jsonl')
        data = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows).encode()
        with open(t, 'wb') as f:
            f.write(data)
        tsha = hashlib.sha256(data).hexdigest()
        report = {'go': True, 'dry_run': False, 'table_sha256': tsha, 'provenance': {'prereg_amendments': self.amend}}
        report.update(rep)
        r = os.path.join(self.d, f'{name}.report.json')
        rdata = json.dumps(report).encode()
        with open(r, 'wb') as f:
            f.write(rdata)
        return t, tsha, r, hashlib.sha256(rdata).hexdigest()

    def build(self, files, **kw):
        return P.build_pool(self.pp, *files, recs=FX['recs'], screen=self.S, inputs=FX['inputs'], **kw)

    def refused(self, files, want, **kw):
        with self.assertRaises(P.PresetError) as cm:
            self.build(files, **kw)
        self.assertIn(want, str(cm.exception))

    def test_the_pool_is_the_pass_presets(self):
        f = self.files('ok')
        d = self.build(f)
        names = [st['preset'] for _r, st in FX['recs'].values()]
        self.assertEqual(d['dropped'], sorted([names[3], names[9]]))
        self.assertEqual(d['presets'], sorted(set(names) - {names[3], names[9]}))
        self.assertEqual(d['source'], {'preset_table_sha256': f[1], 'preset_report_sha256': f[3]})
        self.assertEqual(len(F.pool_keys(d, FX['inputs'])), 26)
        out = os.path.join(self.d, 'pool.json')
        sha = P.write_pool(out, d)
        with open(out, 'rb') as fh:
            self.assertEqual(hashlib.sha256(fh.read()).hexdigest(), sha)
        self.assertEqual(sha, F.pool_sha256(d))
        with self.assertRaises(P.PresetError):
            P.write_pool(out, d)                                         # written once

    def test_the_report_must_be_a_real_pass_that_went(self):
        self.refused(self.files('nogo', go=False), 'did not go')
        self.refused(self.files('dry', dry_run=True), 'did not go')
        self.refused(self.files('other', table_sha256='0' * 64), 'names another table')
        self.refused(self.files('noam', provenance={'prereg_amendments': self.amend[:1]}), 'not governed by')
        self.refused(self.files('badam', provenance={'prereg_amendments': [self.amend[0], dict(self.amend[1],
                                                                                              sha256='0' * 64)]}),
                     'not governed by')
        refuses(self, P.PresetError, f'not governed by {P.POOL3_AMENDMENT}', self.build,
                self.files('nopool3', provenance={'prereg_amendments': self.amend[:2]}))
        refuses(self, P.PresetError, f'not governed by {P.PRESET_AMENDMENT}', self.build,
                self.files('nopresets', provenance={'prereg_amendments': [self.amend[0], self.amend[2]]}))
        refuses(self, P.PresetError, f'not governed by {P.PRESET_AMENDMENT}', self.build,
                self.files('badpresets', provenance={'prereg_amendments': [self.amend[0], dict(self.amend[1],
                                                                                              sha256='0' * 64),
                                                                           self.amend[2]]}))
        refuses(self, P.PresetError, f'not governed by {P.POOL3_AMENDMENT}', self.build,
                self.files('badpool3', provenance={'prereg_amendments': self.amend[:2] + [dict(self.amend[2],
                                                                                              sha256='0' * 64)]}))
        t, tsha, r, rsha = self.files('pins')
        self.refused((t, '1' * 64, r, rsha), 'sha256')
        self.refused((t, tsha, r, 'x'), 'not a sha256')

    def test_the_table_must_hold_each_preset_once_at_its_face(self):
        base = [dict(p, verdict='PASS', screen={}) for p in self.people]
        self.refused(self.files('short', rows=base[:27]), 'exactly one row per preset')
        self.refused(self.files('dup', rows=base[:27] + base[:1]), 'a preset twice')
        for k, v, want in (('verdict', 'INCOMPLETE', 'not PASS or FAIL'), ('population', 'r3a', 'r3a_preset row'),
                           ('block', 'dev30600-dev30624', 'r3a_preset row'), ('cell', {}, 'r3a_preset row'),
                           ('library', 'v22', 'r3a_preset row'), ('face_sha256', '0' * 64, 'recomputed face'),
                           ('recipe_sha256', '0' * 64, 'recomputed face'),
                           ('shots', base[0]['shots'][:7], "shots are not the people file's")):
            rows = [dict(base[0], **{k: v})] + base[1:]
            self.refused(self.files(f'bad_{k}', rows=rows), want)
        self.refused(self.files('small', fail=tuple(range(2, 28))), 'at least 3 presets, not 2')

    def test_a_pool_of_3_is_written(self):
        # the pool3 amendment: 3 PASS and 25 FAIL, as the real preset pass of 18 Nov, give a pool of 3
        f = self.files('three', fail=tuple(range(3, 28)))
        d = admits(self, self.build, f)
        names = [st['preset'] for _r, st in FX['recs'].values()]
        self.assertEqual((d['presets'], d['dropped']), (sorted(names[:3]), sorted(names[3:])))
        self.assertEqual([F.short(k) for k in P.check_pool_doc(d, FX['inputs'], 3)], sorted(names[:3]))

    def test_the_people_file_is_the_28_presets(self):
        bad = os.path.join(self.d, 'people_bad.json')
        with open(bad, 'w') as f:
            json.dump(self.people[:27], f)
        with self.assertRaises(P.PresetError) as cm:
            P.build_pool(bad, *self.files('ok2'), recs=FX['recs'], screen=self.S, inputs=FX['inputs'])
        self.assertIn('not the 28 presets', str(cm.exception))


if __name__ == '__main__':
    unittest.main()
