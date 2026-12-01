"""P26b, 18 Nov 2026: R3a's S2 start (amendment 2026-11-18c; S1's v2 pooled mean failed read s1-g14a).

The start slot (r3a_faces.start_of / person_of / start_person / start_state / admit_start / admit_start_slot) on the
pinned data on D:, and r3a_presets' S2 tools (start-rank, render-start, stage-start) on a fake ledger's r3a_trn draw
of 3 people and a fake gate. Real-derived states are written on D: only (the module skips without D:); an audit hook
records every open from the start of this module, and any label path fails the test. No Blender, no render (the
render step is a stand-in), no image is viewed.

    cd procedural-heads && RUNNER_TEST_TMP=<a D: folder> nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_s2_test.py
"""
import hashlib
import json
import math
import os
import shutil
import subprocess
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
D_MOUNT = '/data'
# review nit: RUNNER_TEST_TMP names the D: scratch when it is set (it must lie on D:, as checked below)
D_SCRATCH = os.path.realpath(os.environ.get('RUNNER_TEST_TMP') or '/data/chargen_data/agent_tmp/p26b/tests')
os.environ['CHARGEN_LEDGER'] = os.path.join(D_SCRATCH, 'no_ledger_here', 'block_ledger.json')
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import runner.r3a_faces as F  # noqa: E402
import runner.r3a_g14_read as G  # noqa: E402
import runner.r3a_markers as M  # noqa: E402
import runner.r3a_presets as P  # noqa: E402
import runner.r3a_render as R  # noqa: E402
import runner.r3a_target as T  # noqa: E402

SG = T.dep('split_guard')
SG.LEDGER = os.environ['CHARGEN_LEDGER']
GATE = F.GATE
TRN, DEV = 'dev30000-dev30199', 'dev30625-dev30649'
TEMPLATE = 'mh:/nowhere/mh01'                   # never opened: the render step is a stand-in
TMP = None
FX = {}
# The S2 pin: START_PERSON and T_START_POOL_SHA are set. Tests of the behaviour before the pin run under an
# explicitly SIMULATED PRE-PIN (pre_pin(): START_PERSON None, T_START_POOL_SHA T-START's v1 mean, as before the pin).
PRE_PIN_SHA = '68d772d33a701b3cafca0d4b3e3807b3d1ec16a35e282fd091ca0f14e03d16e5'
PIN = ('dev30100', 9530100, 30100, 'fd025651ab912b822fe64a60da61b8725906db3bef3d7023bd5bb49d49ec0187')
PIN_SHA = 'bb90cafac794264d7c35796778057cc8468d6de6b3e351b43b34773272893e07'


def pre_pin():
    """SIMULATED PRE-PIN: r3a_faces as it was before the S2 pin (the two lines unset)."""
    return unittest.mock.patch.multiple(F, START_PERSON=None, T_START_POOL_SHA=PRE_PIN_SHA)
SESSIONS = []
LABEL_KEYS = {'age'}


def d_scratch(prefix, parent=None):
    os.makedirs(D_SCRATCH, exist_ok=True)
    d = os.path.realpath(tempfile.mkdtemp(prefix=prefix, dir=parent or D_SCRATCH))
    assert d.startswith(D_MOUNT + os.sep) and os.stat(d).st_dev == os.stat(D_MOUNT).st_dev, d
    assert not (d + os.sep).startswith(os.path.realpath(ROOT) + os.sep)
    return d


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


def refuses(tc, exc, want, fn, *a, **kw):
    """fn(*a, **kw) must raise exc naming want; any other exception, or none, fails the test."""
    try:
        fn(*a, **kw)
    except Exception as e:                                   # noqa: BLE001 - the type is the assertion
        tc.assertIsInstance(e, exc)
        tc.assertIn(want, str(e))
        return
    tc.fail(f'{exc.__name__} not raised')


def admits(tc, fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except (F.R3aFaceError, P.PresetError, G.G14Error) as e:
        tc.fail(f'refused: {e}')


def clean_reach(people_path, sampler):
    """A stand-in for r3a_reach.py (its own tests: m4_r3a_reach_test.py): nobody flagged."""
    with open(people_path, 'rb') as f:
        n = len(json.loads(f.read())['people'])
    return {'version': 'r3a_reach_v2', 'guard': 'test stand-in', 'start_sha256': '0' * 64, 'edges_key_sha256': '1' * 64,
            'n_targets': n, 'n_flagged': 0, 'flagged': [], 'gaps_outside_api_range': 0, 'flagged_opens': 0,
            'edges': {}}


def fake_ledger(d):
    path = os.path.join(d, 'block_ledger.json')
    note = 'P26b S2 test fixture, not a ledger entry'
    with open(path, 'w') as f:
        json.dump({'version': 1, 'about': 'P26b S2 test ledger', 'uses': [], 'exclusions': [],
                   'blocks': [{'block': TRN, 'split': 'dev', 'lo': 30000, 'hi': 30199, 'kind': 'r3a_trn',
                               'use_n': 180, 'assigned_to': 'R3a', 'note': note},
                              {'block': DEV, 'split': 'dev', 'lo': 30625, 'hi': 30649, 'kind': 'r3a_dev',
                               'use_n': 20, 'assigned_to': 'R3a', 'note': note}]}, f)
    runs = {}
    for b in (TRN, DEV):
        run = SG.claim(b, M.TEST, 'R3a', ledger_path=path)['run']
        rf = os.path.join(d, f'run_{b}')
        with open(rf, 'w') as f:
            f.write(run + '\n')
        runs[b] = rf
    return path, runs


def fake_png(text):
    h = hashlib.sha256(text.encode()).digest()
    return R.pngstrip().strip(R.pngstrip().write_rgb(2, 2, h[:12]))


def fake_render_start(pool_sha, faces, out, device, tier, threads=2, smoke=False, template=None, r3a_pool=None,
                      r3a_start_person=None):
    """render_pool_mean without Blender (as m4_r3a_presets_test's fake_render_mean); the session's start recorded."""
    SESSIONS.append({'faces': sorted(faces), 'sha': pool_sha, 'pool': r3a_pool, 'start_person': r3a_start_person})
    built = tuple(R.built_for(template))
    PC = R._camera()
    os.makedirs(os.path.join(out, 'r3a_pool_mean'), exist_ok=True)
    rows = []
    for i, sh in enumerate(T.pool_screen_shots()):
        data = fake_png(f'start {sh["ref"]} {out}')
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


def gate_files(d, name, rows, report=None):
    raw = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in rows).encode()
    t = os.path.join(d, f'{name}.jsonl')
    with open(t, 'wb') as f:
        f.write(raw)
    rep = {'what': 'G14 adult screen (test stand-in)', 'go': True, 'dry_run': False,
           'table_sha256': hashlib.sha256(raw).hexdigest()}
    rep.update(report or {})
    rb = (json.dumps(rep, indent=1) + '\n').encode()
    r = os.path.join(d, f'{name}_report.json')
    with open(r, 'wb') as f:
        f.write(rb)
    return t, hashlib.sha256(raw).hexdigest(), r, hashlib.sha256(rb).hexdigest()


def person_row(row, block, verdict):
    return {'person_id': row['person_id'], 'verdict': verdict, 'population': M.POPULATION, 'block': block,
            'cell': None, 'library': M.library(), 'k': row['k'], 'face_sha256': row['face_state_sha256'],
            'recipe_sha256': row['recipe_sha256'], 'shots': [{'shot': 's1', 'image_sha256': 'e' * 64}],
            'screen': {'prereg_amendments': [{'file': GATE.AMENDMENT, 'sha256': GATE.AMENDMENT_SHA256}]}}


HOOK_CHILD = r'''
import json, os, sys
root, led, d, draw, out, dd = sys.argv[1:7]
sys.path.insert(0, root)
import runner.r3a_faces as F
import runner.r3a_g14_read as G
import runner.r3a_presets as P
import runner.r3a_target as T
T.dep('split_guard').LEDGER = led
G.D_DATA, G.D_MOUNT = dd, '/data'
orig, refused = F.admit_person, []
def spy(st, inputs, *a, **kw):
    try:
        open(os.path.join(d, 'presets_meta.json'), 'rb').close()
    except PermissionError:
        refused.append(1)
    except OSError:
        pass
    return orig(st, inputs, *a, **kw)
F.admit_person = spy
doc, sha = P.start_rank(draw, out)
print(json.dumps({'blocked_label_opens': doc['blocked_label_opens'], 'refused_opens': len(refused),
                  'n_people': len(doc['people'])}))
'''


def setUpModule():
    global TMP
    if not (os.path.ismount(D_MOUNT) and os.path.isdir('/data/chargen_data')):
        raise unittest.SkipTest('needs the data drive: /data is not a mount point holding chargen_data/ (the module '
                                'reads the pinned v2.1 MetaHuman library there and writes its MetaHuman-derived '
                                'states only there)')
    TMP = d_scratch('p26b_s2_')
    FX['led'], FX['runs'] = fake_ledger(TMP)          # the ledger start_person and start_rank read (SG.LEDGER)
    SG.LEDGER = FX['led']
    FX['inputs'] = F.Inputs()
    FX['smp'] = F.PoolSampler(FX['inputs'], F.SharedMeshGuard(FX['inputs']))
    FX['pm'] = F.pool_mean_state(FX['smp'])


def tearDownModule():
    if TMP is not None and TMP.startswith(D_SCRATCH + os.sep):
        shutil.rmtree(TMP, ignore_errors=True)


class Base(unittest.TestCase):
    def setUp(self):
        for n, v in (('D_DATA', TMP), ('D_MOUNT', D_MOUNT)):
            p = unittest.mock.patch.object(G, n, v)
            p.start()
            self.addCleanup(p.stop)


# ------------------------------------------------------------------------------------------------ the start slot
class StartSlot(Base):
    @classmethod
    def setUpClass(cls):
        k = 30000
        cls.seed = SG.seed_of('dev', k)                       # review M2: the split seed of the id
        cls.person = FX['smp'].draw('dev30000', cls.seed, k)[0]
        cls.cand = ('dev30000', cls.seed, k, F.state_sha256(cls.person))
        cls.start = F.start_of(cls.person)

    def test_before_the_pin_no_start_person(self):
        """SIMULATED PRE-PIN: no start person, and the start slot is the pooled mean."""
        self.assertEqual(F.START_LEVEL, 'start_person')
        with pre_pin():
            for smp in (FX['smp'], F.PoolSampler(FX['inputs'], None)):     # the start slot is the pooled mean
                self.assertEqual(F.canonical_bytes(F.start_state(smp)), F.canonical_bytes(FX['pm']))
            refuses(self, F.R3aFaceError, 'no start person is pinned', F.start_person)
            refuses(self, F.R3aFaceError, 'no start person is pinned', F.admit_start, self.start, FX['inputs'])

    def test_the_s2_pin(self):
        """The S2 pin: START_PERSON is dev30100 (try 1, start read s2-try1-b passed) and T_START_POOL_SHA its
        start state. The pinned tuple, redrawn on the real inputs under the pinned pool with the mesh guard (and the
        r3a_trn block of the ledger), gives exactly that state; the slot holds it and refuses the pooled mean."""
        self.assertEqual((F.START_PERSON, F.T_START_POOL_SHA), (PIN, PIN_SHA))
        self.assertEqual(F.start_person(), PIN)
        st = F.start_state(FX['smp'])
        self.assertEqual(F.state_sha256(st), PIN_SHA)
        self.assertEqual((st['id'], st['level'], st['source']),
                         (F.POOL_MEAN_FACE, 'start_person', {'person_id': 'dev30100', 'face_state_sha256': PIN[3]}))
        self.assertEqual(F.state_sha256(F.person_of(st)), PIN[3])
        self.assertEqual(len(admits(self, F.admit_start_slot, st, FX['inputs'])), 3)
        refuses(self, F.R3aFaceError, 'the start slot holds the pinned start person (START_PERSON): a state of level '
                'pool_mean is refused', F.admit_start_slot, FX['pm'], FX['inputs'])

    def test_start_of_and_back(self):
        st, per = self.start, self.person
        self.assertEqual((st['id'], st['level'], st['source']),
                         (F.POOL_MEAN_FACE, 'start_person', {'person_id': 'dev30000',
                                                             'face_state_sha256': F.state_sha256(per)}))
        self.assertEqual(sorted(set(st) - {'source'}), sorted(per))
        for k in per:
            if k not in ('id', 'level'):
                self.assertEqual(st[k], per[k], k)
        self.assertEqual(F.canonical_bytes(F.person_of(st)), F.canonical_bytes(per))
        self.assertFalse(deep_keys(st) & LABEL_KEYS)
        self.assertEqual(per['id'], 'dev30000')                             # the person's state is not changed
        for bad in (st, dict(per, draw_version='r3a_pool_v1'), dict(per, level='pool_mean'), 'x',
                    dict(per, source={})):
            refuses(self, F.R3aFaceError, 'not an r3a_pool_v2 L2 person state', F.start_of, bad)
        for bad in ('x', None, ['r3a_pool_mean'],                         # review nit: a non-dict is refused too
                    per, dict(st, id='dev30000'), dict(st, level='L2'), {k: v for k, v in st.items() if k != 'source'},
                    dict(st, source={'person_id': 'dev30000'}), dict(st, source=dict(st['source'], extra=1)),
                    dict(st, source={'person_id': 5, 'face_state_sha256': 'a' * 64})):
            refuses(self, F.R3aFaceError, 'not a start-person state', F.person_of, bad)

    def test_the_start_person_is_bound_to_its_id(self):
        """review M2: PoolSampler.draw ignores the id, so a tuple could carry another person's (seed, k) under a trn
        id; start_person binds k to the id's number, the seed to its split seed, and the id to an r3a_trn block."""
        eval_k = 30210                                                        # an r3a_eval person (not in TRN)
        ev = FX['smp'].draw('dev30210', SG.seed_of('dev', eval_k), eval_k)[0]
        forged = ('dev30000', SG.seed_of('dev', eval_k), eval_k, F.state_sha256(ev))   # the review's exact tuple
        for fn, a in ((F.start_person, (forged,)), (F.start_state, (FX['smp'], forged)),
                      (F.admit_start, (F.start_of(ev), FX['inputs'], None, forged))):
            refuses(self, F.R3aFaceError, "the start person's k 30210 is not its id's number 30000", fn, *a)
        refuses(self, F.R3aFaceError, 'is not the split seed', F.start_person,
                ('dev30000', SG.seed_of('dev', eval_k), 30000, self.cand[3]))
        refuses(self, F.R3aFaceError, 'is not the split seed', F.start_person, ('dev30000', 12345, 30000, self.cand[3]))
        refuses(self, F.R3aFaceError, 'the start person is an r3a_trn person (its block is None', F.start_person,
                ('dev30210', SG.seed_of('dev', eval_k), eval_k, F.state_sha256(ev)))
        refuses(self, F.R3aFaceError, 'the start person is an r3a_trn person (its block is dev30625-dev30649, kind '
                'r3a_dev)', F.start_person, ('dev30625', SG.seed_of('dev', 30625), 30625, self.cand[3]))
        refuses(self, F.R3aFaceError, 'not a start person (unknown person id', F.start_person,
                ('x30000', 1, 30000, self.cand[3]))
        # the screening authority's refusal of this tuple: m4_r3a_authority_test (s2_forged_id; it needs backend)

    def test_the_start_person_form(self):
        self.assertEqual(F.start_person(list(self.cand)), self.cand)
        for bad in (self.cand[:3], self.cand + ('x',), (5,) + self.cand[1:], ('dev30000', True, 0, self.cand[3]),
                    ('dev30000', 1, 1.0, self.cand[3]), ('dev30000', 1, 0, self.cand[3].upper()),
                    ('dev30000', 1, 0, self.cand[3][:63]), 'dev30000'):
            refuses(self, F.R3aFaceError, 'a start person is (person_id, seed, k, state sha256)', F.start_person, bad)

    def test_the_start_state_of_a_candidate(self):
        want = F.canonical_bytes(self.start)
        self.assertEqual(F.canonical_bytes(F.start_state(FX['smp'], self.cand)), want)
        self.assertEqual(F.canonical_bytes(F.start_state(F.PoolSampler(FX['inputs'], None), self.cand)), want)
        refuses(self, F.R3aFaceError, "not the start person's", F.start_state, FX['smp'],
                self.cand[:3] + ('0' * 64,))
        refuses(self, F.R3aFaceError, 'is not the split seed', F.start_state, FX['smp'],
                (self.cand[0], self.cand[1] + 1) + self.cand[2:])            # review M2: bound before any redraw
        with unittest.mock.patch.object(F, 'SAMPLER', 'r3a_pool_v1'):
            v1 = F.PoolSampler(FX['inputs'], None)
        refuses(self, F.R3aFaceError, 'redrawn by a v2 sampler', F.start_state, v1, self.cand)

    def test_admit_start(self):
        got = admits(self, F.admit_start, self.start, FX['inputs'], None, self.cand)
        want = F.admit_person(self.person, FX['inputs'])
        import numpy as np
        self.assertEqual(len(got), 3)
        self.assertTrue(np.array_equal(np.asarray(got[0]), np.asarray(want[0])))        # admit_person's, the person's
        self.assertEqual((got[1], got[2]), (want[1], want[2]))
        bad = json.loads(F.canonical_bytes(self.start))
        bad['coeffs'][0] = bad['coeffs'][0] + 1e-6
        for st in (bad, dict(self.start, source=dict(self.start['source'], person_id='dev30001')),
                   dict(self.start, k=self.start['k'] + 1), dict(self.start, extra=1)):
            refuses(self, F.R3aFaceError, 'the start state is not start_of the start person (dev30000)',
                    F.admit_start, st, FX['inputs'], None, self.cand)
        refuses(self, F.R3aFaceError, "carries ['age']", F.admit_start, dict(self.start, age='young'), FX['inputs'], None,
                self.cand)
        refuses(self, F.R3aFaceError, "not the start person's", F.admit_start, self.start, FX['inputs'], None,
                self.cand[:3] + ('0' * 64,))
        with unittest.mock.patch.object(F, 'START_PERSON', self.cand):      # the pin: START_PERSON by default
            self.assertEqual(len(admits(self, F.admit_start, self.start, FX['inputs'])), 3)
            self.assertEqual(F.canonical_bytes(F.start_state(FX['smp'])), F.canonical_bytes(self.start))

    def test_the_start_slot_routes(self):
        """SIMULATED PRE-PIN: the slot routes a pooled mean and a candidate's start."""
        with pre_pin():
            self._routes()

    def _routes(self):
        self.assertEqual(len(admits(self, F.admit_start_slot, FX['pm'], FX['inputs'])), 3)            # pooled mean
        self.assertEqual(len(admits(self, F.admit_start_slot, self.start, FX['inputs'], None, self.cand)), 3)
        refuses(self, F.R3aFaceError, 'not the r3a pooled-mean state', F.admit_start_slot,
                dict(self.start, level='L2'), FX['inputs'], None, self.cand)
        refuses(self, F.R3aFaceError, 'no start person is pinned', F.admit_start_slot, self.start, FX['inputs'])
        sha = F.state_sha256(self.start)
        lf = admits(self, F.loaded_face, self.start, sha, FX['inputs'], None, self.cand)
        self.assertEqual(lf.ref, {'library': 'identity_v21', 'id': F.POOL_MEAN_FACE, 'sha256': sha})
        refuses(self, F.R3aFaceError, 'no start person is pinned', F.loaded_face, self.start, sha, FX['inputs'])

    def test_after_the_pin_the_slot_holds_the_start_person_only(self):
        """review S3: a simulated pin (START_PERSON and T_START_POOL_SHA, the two lines): the start person's state is
        admitted; the pooled mean, v1's or the pinned pool's, and any other level are refused."""
        with unittest.mock.patch.object(F, 'START_PERSON', self.cand), \
                unittest.mock.patch.object(F, 'T_START_POOL_SHA', F.state_sha256(self.start)):
            self.assertEqual(len(admits(self, F.admit_start_slot, self.start, FX['inputs'])), 3)
            for st, lvl in ((FX['pm'], 'pool_mean'), (dict(self.start, level='L2'), 'L2'), (self.person, 'L2')):
                refuses(self, F.R3aFaceError, f'the start slot holds the pinned start person (START_PERSON): a state '
                        f'of level {lvl} is refused', F.admit_start_slot, st, FX['inputs'])
            refuses(self, F.R3aFaceError, 'the start slot holds the pinned start person', F.loaded_face, FX['pm'],
                    F.state_sha256(FX['pm']), FX['inputs'])
        with pre_pin():                                       # SIMULATED PRE-PIN: unpinned, as before
            self.assertEqual(len(admits(self, F.admit_start_slot, FX['pm'], FX['inputs'])), 3)


# ------------------------------------------------------------------------------------------------ the S2 tools
class Tools(Base):
    @classmethod
    def setUpClass(cls):
        cls.d = d_scratch('tools_', TMP)
        led, runs = FX['led'], FX['runs']
        cls.draw = os.path.join(cls.d, 'trn')
        cls.mfst, _recs = T.Builder(TRN, runs[TRN], led, cls.draw, reach=clean_reach).draw_block(first=3)
        cls.dev = os.path.join(cls.d, 'dev')
        T.Builder(DEV, runs[DEV], led, cls.dev, reach=clean_reach).draw_block(first=1)
        cls.err = None
        try:
            with unittest.mock.patch.object(G, 'D_DATA', TMP):
                cls.rank0, cls.rank0_sha = P.start_rank(cls.draw, os.path.join(cls.d, 'rank0.json'))
                order = [r['person_id'] for r in cls.rank0['people']]
                rows = {r['person_id']: r for r in cls.mfst['people']}
                # the nearest person FAILs its own screen: the candidates are the 2nd and 3rd nearest
                cls.pins = gate_files(cls.d, 'people', [person_row(rows[p], TRN, 'FAIL' if i == 0 else 'PASS')
                                                         for i, p in enumerate(order)])
                cls.rank_path = os.path.join(cls.d, 'rank.json')
                cls.rank, cls.rank_sha = P.start_rank(cls.draw, cls.rank_path, cls.pins)
        except Exception as e:                                         # noqa: BLE001 - asserted in setUp
            cls.err = f'{type(e).__name__}: {e}'

    def setUp(self):
        super().setUp()
        self.assertIsNone(self.err)

    def test_coeff_distance(self):
        a, b = {'coeffs': [0.0, 3.0, 1.0]}, {'coeffs': [4.0, 0.0, 1.0]}
        self.assertEqual((P.coeff_distance(a, b), P.coeff_distance(b, a), P.coeff_distance(a, a)), (5.0, 5.0, 0.0))
        st = FX['pm']
        want = math.sqrt(math.fsum((float(x) - float(y)) ** 2 for x, y in zip(st['coeffs'], st['coeffs'][::-1])))
        self.assertEqual(P.coeff_distance(st, {'coeffs': st['coeffs'][::-1]}), want)
        for x, y in ((a, {'coeffs': [1.0]}), (a, {}), ({'coeffs': []}, {'coeffs': []}), (a, None), (a, {'coeffs': 5})):
            refuses(self, P.PresetError, 'one coefficient layout', P.coeff_distance, x, y)

    def test_the_ranking(self):
        doc = self.rank0
        self.assertEqual((doc['version'], doc['metric'], doc['block'], doc['kind'], doc['gate'],
                          doc['pool_doc_sha256'], doc['pool_mean_state_sha256'], doc['blocked_label_opens']),
                         (P.RANK_VERSION, P.METRIC, TRN, 'r3a_trn', None, F.POOL_V2_SHA, F.state_sha256(FX['pm']), 0))
        ppl = doc['people']
        self.assertEqual(sorted(r['person_id'] for r in ppl), sorted(r['person_id'] for r in self.mfst['people']))
        self.assertEqual([(r['distance'], r['person_id']) for r in ppl],
                         sorted((r['distance'], r['person_id']) for r in ppl))
        for r in ppl:
            row = next(x for x in self.mfst['people'] if x['person_id'] == r['person_id'])
            st, _sha = F.read_state(os.path.join(self.draw, row['dir'], 'state.json'), row['face_state_sha256'])
            self.assertEqual(r['distance'], P.coeff_distance(st, FX['pm']))
            self.assertEqual((r['seed'], r['k'], r['face_state_sha256'], r['recipe_sha256'], r['pass']),
                             (row['seed'], row['k'], row['face_state_sha256'], row['recipe_sha256'], None))
        with open(os.path.join(self.d, 'rank0.json'), 'rb') as f:
            data = f.read()
        self.assertEqual(hashlib.sha256(data).hexdigest(), self.rank0_sha)
        self.assertFalse(deep_keys(doc) & LABEL_KEYS)
        self.assertEqual(OPENED, [])

    def test_ties_go_to_the_lower_person_id(self):
        out = os.path.join(self.d, 'rank_ties.json')
        with unittest.mock.patch.object(P, 'coeff_distance', lambda a, b: 1.0):        # every person ties
            doc, _sha = admits(self, P.start_rank, self.draw, out)
        ids = [r['person_id'] for r in doc['people']]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual({r['distance'] for r in doc['people']}, {1.0})

    def test_the_gated_ranking(self):
        doc = self.rank
        self.assertEqual(doc['gate'], {'table_sha256': self.pins[1], 'report_sha256': self.pins[3]})
        self.assertEqual([r['person_id'] for r in doc['people']], [r['person_id'] for r in self.rank0['people']])
        self.assertEqual([r['pass'] for r in doc['people']], [False, True, True])

    def test_ranking_refusals(self):
        refuses(self, P.PresetError, 'this draw is not of an r3a_trn block', P.start_rank, self.dev,
                os.path.join(self.d, 'r1.json'))
        refuses(self, P.PresetError, 'written once', P.start_rank, self.draw, self.rank_path)
        refuses(self, P.PresetError, 'inside the repository', P.start_rank, self.draw,
                os.path.join(ROOT, 'p26b_s2_never.json'))
        stopped = gate_files(self.d, 'stopped', [], {'go': False})
        refuses(self, P.PresetError, 'the gate: ', P.start_rank, self.draw, os.path.join(self.d, 'r1.json'), stopped)
        with unittest.mock.patch.object(F, 'POOL_V2_SHA', None), unittest.mock.patch.object(F, 'SAMPLER',
                                                                                             'r3a_pool_v1'):
            refuses(self, P.PresetError, 'no pool is pinned', P.start_rank, self.draw, os.path.join(self.d, 'r1.json'))
        self.assertFalse(os.path.lexists(os.path.join(self.d, 'r1.json')))

    def test_the_candidates(self):
        passed = [r for r in self.rank['people'] if r['pass']]
        for n in (1, 2):
            cand, _doc = P.start_candidate(self.rank_path, self.rank_sha, n)
            r = passed[n - 1]
            self.assertEqual(cand, (r['person_id'], r['seed'], r['k'], r['face_state_sha256']))
        refuses(self, P.PresetError, 'the ranking has 2 PASS people: no candidate 3', P.start_candidate,
                self.rank_path, self.rank_sha, 3)
        for n in (0, 4, True, '1', 1.0):
            refuses(self, P.PresetError, 'at most 3 candidates', P.start_candidate, self.rank_path, self.rank_sha, n)
        refuses(self, P.PresetError, 'not at its sha256', P.start_candidate, self.rank_path, '0' * 64, 1)
        refuses(self, P.PresetError, 'not a gated', P.start_candidate, os.path.join(self.d, 'rank0.json'),
                self.rank0_sha, 1)
        refuses(self, P.PresetError, 'cannot be read', P.start_candidate, os.path.join(self.d, 'none.json'),
                self.rank_sha, 1)

    def test_render_and_stage_the_start(self):
        out = os.path.join(self.d, 'start1')
        del SESSIONS[:]
        sm, _rows = admits(self, P.render_start, out, TEMPLATE, self.rank_path, self.rank_sha, 1, self.pins,
                           render_fn=fake_render_start)
        cand, _doc = P.start_candidate(self.rank_path, self.rank_sha, 1)
        row = next(x for x in self.mfst['people'] if x['person_id'] == cand[0])
        per, _sha = F.read_state(os.path.join(self.draw, row['dir'], 'state.json'), row['face_state_sha256'])
        st = F.start_of(per)
        sha = F.state_sha256(st)
        self.assertEqual(SESSIONS, [{'faces': [F.POOL_MEAN_FACE], 'sha': sha, 'pool': None, 'start_person': cand}])
        with open(os.path.join(out, 'states', 'r3a_pool_mean.json'), 'rb') as f:
            self.assertEqual(f.read(), F.canonical_bytes(st))
        self.assertEqual((sm['n_images'], sm['pool_mean_state_sha256'], sm['people'], sm['smoke']),
                         (32, sha, [], False))
        self.assertEqual(sm['s2'], {'rank_sha256': self.rank_sha, 'try': 1, 'person_id': cand[0],
                                    'person_state_sha256': cand[3], 'start_state_sha256': sha,
                                    'amendment': P.S2_AMENDMENT})
        self.assertNotIn('s1', sm)
        stage = os.path.join(self.d, 'stage1')
        smo = admits(self, P.stage_start, out, self.rank_path, self.rank_sha, 1, self.pins, stage, 'g14-s2-test',
                     's2-g14a')
        self.assertEqual((smo['version'], smo['n_images'], smo['face_sha256'], smo['blocked_label_opens'], smo['s2']),
                         (G.START_STAGE_VERSION, 32, sha, 0, {'rank_sha256': self.rank_sha, 'try': 1,
                                                             'person_id': cand[0], 'person_state_sha256': cand[3]}))
        with open(os.path.join(stage, 'people_pool.json')) as f:
            ppl = json.load(f)
        self.assertEqual([(r['person_id'], r['population'], r['face_sha256'], len(r['shots'])) for r in ppl],
                         [(M.POOL_MEAN_ID, M.POOL_MEAN_POPULATION, sha, 32)])
        with open(os.path.join(stage, 'pool_record.json')) as f:
            rec = json.load(f)
        self.assertEqual((rec['face']['level'], rec['meta']['face_state_sha256']), ('start_person', sha))
        spec, gsm = G.load_spec(os.path.join(stage, 'read_spec.json'))
        self.assertEqual((gsm['version'], G.STAGE_KINDS[gsm['version']], len(spec['images'])),
                         (G.START_STAGE_VERSION, ('pool',), 32))
        self.assertFalse(deep_keys(smo) & LABEL_KEYS)
        # refusals: another try's folder, a written stage, a render folder written once
        refuses(self, P.PresetError, "not render-start's for this ranking and try", P.stage_start, out,
                self.rank_path, self.rank_sha, 2, self.pins, os.path.join(self.d, 'stage2'), 'g14-s2-test', 's2-g14b')
        refuses(self, P.PresetError, 'written once', P.stage_start, out, self.rank_path, self.rank_sha, 1, self.pins,
                stage, 'g14-s2-test', 's2-g14a')
        refuses(self, P.PresetError, 'plain names', P.stage_start, out, self.rank_path, self.rank_sha, 1, self.pins,
                os.path.join(self.d, 'stage3'), 'g14 s2', 's2-g14a')
        refuses(self, P.PresetError, 'written once', P.render_start, out, TEMPLATE, self.rank_path, self.rank_sha, 1,
                self.pins, render_fn=fake_render_start)
        refuses(self, R.RenderError, 'mh:', P.render_start, os.path.join(self.d, 'start9'), None, self.rank_path,
                self.rank_sha, 1, self.pins, render_fn=fake_render_start)
        refuses(self, P.PresetError, 'no candidate 3', P.render_start, os.path.join(self.d, 'start9'), TEMPLATE,
                self.rank_path, self.rank_sha, 3, self.pins, render_fn=fake_render_start)
        for n in ('stage2', 'stage3', 'start9'):
            self.assertFalse(os.path.lexists(os.path.join(self.d, n)), n)
        self.assertEqual(OPENED, [])

    def test_the_candidate_is_reverified_at_the_gate(self):
        """review S2: render-start and stage-start re-verify the candidate's own PASS row at the gate pins the
        ranking recorded; a ranking file is not trusted alone."""
        cand, doc = admits(self, P.verified_candidate, self.rank_path, self.rank_sha, 1, self.pins)
        self.assertEqual(cand, P.start_candidate(self.rank_path, self.rank_sha, 1)[0])
        other = gate_files(self.d, 'other_gate', [])
        for pins, want in ((other, 'not the ones the ranking recorded'),
                           (self.pins[:3], 'the gate is (table, table_sha256, report, report_sha256)'),
                           (None, 'the gate is (table, table_sha256, report, report_sha256)')):
            refuses(self, P.PresetError, want, P.verified_candidate, self.rank_path, self.rank_sha, 1, pins)
        # a forged ranking that marks the nearest (FAIL) person PASS, at its own sha256 and the real gate's pins
        forged = json.loads(open(self.rank_path, 'rb').read())
        forged['people'][0]['pass'] = True
        fb = (json.dumps(forged, sort_keys=True, separators=(',', ':')) + '\n').encode()
        fp = os.path.join(self.d, 'rank_forged.json')
        with open(fp, 'wb') as f:
            f.write(fb)
        fsha = hashlib.sha256(fb).hexdigest()
        self.assertEqual(P.start_candidate(fp, fsha, 1)[0][0], self.rank['people'][0]['person_id'])
        refuses(self, P.PresetError, "the candidate's PASS row", P.verified_candidate, fp, fsha, 1, self.pins)
        refuses(self, P.PresetError, "the candidate's PASS row", P.render_start, os.path.join(self.d, 'start8'),
                TEMPLATE, fp, fsha, 1, self.pins, render_fn=fake_render_start)
        refuses(self, P.PresetError, "the candidate's PASS row", P.stage_start, os.path.join(self.d, 'start1'), fp,
                fsha, 1, self.pins, os.path.join(self.d, 'stage8'), 'g14-s2-test', 's2-g14c')
        for n in ('start8', 'stage8'):
            self.assertFalse(os.path.lexists(os.path.join(self.d, n)), n)

    def test_the_ranking_reads_the_ledger(self):
        """review S2: start_rank checks each person's block in the ledger (r3a_trn, the draw's block), not the
        draw manifest's claim."""
        with open(FX['led']) as f:
            led = json.load(f)
        for name, blk in (('kind', dict(led['blocks'][0], kind='r3a_eval')),
                          ('name', dict(led['blocks'][0], block='dev30000-dev30099', hi=30099, use_n=80))):
            path = os.path.join(self.d, f'ledger_{name}.json')
            with open(path, 'w') as f:
                json.dump(dict(led, blocks=[blk] + led['blocks'][1:]), f)
            with unittest.mock.patch.object(SG, 'LEDGER', path):
                refuses(self, P.PresetError, 'the ledger puts this person in', P.start_rank, self.draw,
                        os.path.join(self.d, f'r_{name}.json'))
            self.assertFalse(os.path.lexists(os.path.join(self.d, f'r_{name}.json')))

    def test_the_rank_process_hook_is_armed(self):
        """review S5: in a fresh process, a label-named open inside start_rank (one per person, from a wrapped
        admit_person) is blocked and counted in blocked_label_opens; the ranking is still written."""
        out = os.path.join(self.d, 'rank_hook.json')
        p = subprocess.run([sys.executable, '-I', '-B', '-c', HOOK_CHILD, ROOT, FX['led'], self.d, self.draw, out,
                            TMP], capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        got = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(got, {'blocked_label_opens': 3, 'refused_opens': 3, 'n_people': 3})


if __name__ == '__main__':
    unittest.main()
