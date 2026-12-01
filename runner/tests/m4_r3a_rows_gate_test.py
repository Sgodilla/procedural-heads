"""P26a: R3a's builder rows and the face authority's gate (runner/r3a_target.py people_row; runner/r3a_faces.py
R3aFaceAuthority with runner/r3a_gate.py); design note section 1, exit 7.

  7.2 the builder's people rows (their fields and shot order; a wrong image count is refused).
  7.3 the builder's code calls no refuse(), claim() or close() (an AST check).
  7.1 in the scene process: R3aFaceAuthority serves an R3a face only after the gate's PASS row for its exact state (or,
      built for screening renders, says so).

Stubbed rows only: no render is opened. The ledger path points under this test's temp folder (RUNNER_TEST_TMP, else a
new system temp folder). split_guard is loaded by path. Only R3aAuthorityGate reads the MetaHuman library.

    cd procedural-heads && RUNNER_TEST_TMP=... nice -n 19 <python> -I -B runner/tests/m4_r3a_rows_gate_test.py
"""
import ast
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
_base = os.environ.get('RUNNER_TEST_TMP')
if _base:
    os.makedirs(_base, exist_ok=True)
TMP = os.path.realpath(tempfile.mkdtemp(prefix='p26a_rows_', dir=_base or None))
os.environ['CHARGEN_LEDGER'] = os.path.join(TMP, 'no_ledger_here', 'block_ledger.json')
assert not (TMP + os.sep).startswith(os.path.realpath(ROOT) + os.sep)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import runner.r3a_markers as M  # noqa: E402
import runner.r3a_target as T  # noqa: E402
from testneeds import needs_dir  # noqa: E402

SG = T.dep('split_guard')
SG.LEDGER = os.environ['CHARGEN_LEDGER']
DEV = 'dev30600-dev30624'
BUILDER_CODE = ('runner/r3a_target.py', 'runner/r3a_faces.py', 'runner/r3a_gate.py', 'runner/r3a_markers.py',
                'runner/r3a_start.py')


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def record(pid, k, n_shots=2):
    return {'person_id': pid, 'block': DEV, 'kind': 'r3a_dev', 'k': k, 'seed': 9_500_000 + k,
            'licence_tag': M.LICENCE_TAG,
            'meta': M.meta(person_id=pid, k=k, face_state_sha256=h(f'face{k}'), recipe_sha256=h(f'recipe{k}')),
            'shots': [{'shot': f's{i}', 'ref': f'ref{i + 1}'} for i in range(n_shots)]}


def refs(k, n=2):
    return [{'image_id': f'img{k}_{i}', 'view': 'front', 'size': 512, 'file': f'{k}_{i}.png', 'shot': f'ref{i + 1}',
             'image_sha256': h(f'img{k}_{i}')} for i in range(n)]


class R3aRows(unittest.TestCase):
    """The builder's side alone: its people rows and the AST check (no screen)."""

    def test_7_2_people_rows(self):
        recs = [record('dev30600', 30600), record('dev30601', 30601, 3)]
        rows = [T.people_row(recs[0], [r['image_sha256'] for r in refs(30600)]),
                T.people_row(recs[1], [r['image_sha256'] for r in refs(30601, 3)])]
        self.assertEqual(rows[0], {'person_id': 'dev30600', 'population': 'r3a', 'block': DEV, 'cell': None,
                                   'library': 'identity_v21', 'k': 30600, 'face_sha256': h('face30600'),
                                   'recipe_sha256': h('recipe30600'),
                                   'shots': [{'shot': 'ref1', 'image_sha256': h('img30600_0')},
                                             {'shot': 'ref2', 'image_sha256': h('img30600_1')}]})
        self.assertEqual([s['shot'] for s in rows[1]['shots']], ['ref1', 'ref2', 'ref3'])
        with self.assertRaises(T.TargetError):
            T.people_row(recs[0], [h('x')])

    def test_7_3_no_refuse_claim_or_close(self):
        for rel in BUILDER_CODE:
            with open(os.path.join(ROOT, rel)) as f:
                tree = ast.parse(f.read())
            names = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    names.add(fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, 'id', None))
            self.assertFalse(names & {'refuse', 'claim', 'close'}, rel)


AUTH_PROBE = r"""
import hashlib, json, os, sys
root, tmp = sys.argv[1], sys.argv[2]
LABEL = ('presets_meta', 'u9_labels', '/identities/PR', 'pool_cache', 'quarantine')
hits = []
def hook(e, a):                       # BLOCKS every label open (and counts it): a real edit must need none
    if e == 'open' and isinstance(a[0], (str, bytes)):
        p = os.fsdecode(a[0])
        if any(x in p for x in LABEL) or ('/identities/' in p and p.endswith('state.json')):
            hits.append(1)
            raise PermissionError('blocked label open')
sys.addaudithook(hook)
sys.path.insert(0, os.path.join(root, 'scene_server'))
sys.path.insert(0, root)
import backend as B
import placed_guard as PG
import runner.r3a_faces as F
import runner.r3a_gate as G
import runner.r3a_markers as M
F.SAMPLER = 'r3a_pool_v1'      # T-START is still v1's mean, so 7.1 runs on v1
inputs = F.Inputs()
sampler = F.PoolSampler(inputs, F.SharedMeshGuard(inputs))
pool = F.pool_mean_state(sampler)
data = F.canonical_bytes(pool)
pp = os.path.join(tmp, 'pool_state.json')
open(pp, 'wb').write(data)
sha = hashlib.sha256(data).hexdigest()
rsha = hashlib.sha256(b'recipe').hexdigest()
SCREEN = {'prereg_amendments': [{'file': G.AMENDMENT, 'sha256': G.AMENDMENT_SHA256}]}
def gate(verdict, face=sha, n=[0]):
    n[0] += 1
    row = {'person_id': M.POOL_MEAN_ID, 'verdict': verdict, 'population': M.POOL_MEAN_POPULATION, 'block': None,
           'cell': None, 'library': M.library(), 'k': None, 'face_sha256': face, 'recipe_sha256': rsha,
           'screen': SCREEN, 'shots': []}
    raw = (json.dumps(row, sort_keys=True) + '\n').encode()
    tp = os.path.join(tmp, f't{n[0]}.jsonl'); open(tp, 'wb').write(raw)
    tsha = hashlib.sha256(raw).hexdigest()
    rraw = json.dumps({'go': True, 'dry_run': False, 'table_sha256': tsha}).encode()
    rp = os.path.join(tmp, f'r{n[0]}.json'); open(rp, 'wb').write(rraw)
    return G.Gate(tp, tsha, rp, hashlib.sha256(rraw).hexdigest())
faces = {F.POOL_MEAN_FACE: {'path': pp, 'sha256': sha, 'recipe_sha256': rsha}}
A = F.authority_class()
out = {}
def outcome(fn):
    try:
        fn()
        return 'ok'
    except Exception as e:
        return type(e).__name__ + ': ' + str(e)[:160]
out['no_gate_no_screening'] = outcome(lambda: A(faces))
out['screening'] = outcome(lambda: A(faces, screening=True).load('identity_v21', F.POOL_MEAN_FACE, sha256=sha))
out['gate_pass'] = outcome(lambda: A(faces, gates={'pool_mean': gate('PASS')}).load('identity_v21', F.POOL_MEAN_FACE))
out['gate_fail'] = outcome(lambda: A(faces, gates={'pool_mean': gate('FAIL')}).load('identity_v21', F.POOL_MEAN_FACE))
out['gate_other_face'] = outcome(lambda: A(faces, gates={'pool_mean': gate('PASS', hashlib.sha256(b'x').hexdigest())})
                                 .load('identity_v21', F.POOL_MEAN_FACE))
out['no_pool_gate'] = outcome(lambda: A(faces, gates={'person': gate('PASS')}).load('identity_v21', F.POOL_MEAN_FACE))
out['bad_gates'] = outcome(lambda: A(faces, gates={'pool_mean': 'table.jsonl'}))
out['wrong_sha'] = outcome(lambda: A(faces, screening=True).load('identity_v21', F.POOL_MEAN_FACE,
                                                                 sha256=hashlib.sha256(b'y').hexdigest()))
out['wrong_library'] = outcome(lambda: A(faces, screening=True).load('identity_v1', F.POOL_MEAN_FACE))
out['replay_without_sha'] = outcome(lambda: A(faces, screening=True).load('identity_v21', F.POOL_MEAN_FACE,
                                                                          replay=True))
a = A(faces, screening=True)
ref = {'library': 'identity_v21', 'id': F.POOL_MEAN_FACE, 'sha256': sha}
lf = a.face_of(ref)
out['face_of'] = [lf.ref == ref, float(abs(lf.t_place).max()), sorted(set(lf.state) & {'age'})]
open(pp + '.bad', 'wb').write(data.replace(b'"r3a_pool_mean"', b'"r3a_pool_meaX"', 1))
bad = {F.POOL_MEAN_FACE: {'path': pp + '.bad', 'sha256': hashlib.sha256(open(pp + '.bad', 'rb').read()).hexdigest()}}
out['state_names_another_id'] = outcome(lambda: A(bad, screening=True).load('identity_v21', F.POOL_MEAN_FACE))
fs = {'load': ref, 'start': None, 'fit': None, 'mix': {}, 'sum': {}}
out['evaluate_unedited'] = outcome(lambda: a.evaluate(fs))
out['evaluate_edited'] = outcome(lambda: a.evaluate(dict(fs, sum={'face.adjust_jaw_width': 1.0})))
ev = a.evaluate(dict(fs, sum={'face.adjust_jaw_width': 1.0}))
out['edit_guard'] = [sorted(ev.state.get('edit_guard') or {}), (ev.state.get('edit_guard') or {}).get('rule') == PG.RULE,
                     ((ev.state.get('edit_guard') or {}).get('unplaced') or {}).get('v1_guards')]
out['evaluate_refused'] = outcome(lambda: a.evaluate(dict(fs, sum={'face.adjust_eye_width': 2.46})))
g = a.guard()
out['guard'] = [type(g).__module__, type(g).__name__, g is a.guard(), g.presets == inputs.presets,
                a.unplaced_guard(pool['coeffs']) == g.unplaced(pool['coeffs'])]
out['flagged_opens'] = len(hits)
print(json.dumps(out))
"""


class R3aAuthorityGate(unittest.TestCase):
    """7.1 in the scene process: R3aFaceAuthority serves an R3a face only after the gate's PASS row for its exact
    state (or, built for screening renders, says so); in a fresh process with scene_server on its path."""

    @needs_dir('CHARGEN_MH_LIB_V21', '/data/chargen_data/metahuman/lib_2026-11-12_v21/s075', 'the MetaHuman library',
               ('held_back.json', 'manifest_v21_s075.sha256'))
    @needs_dir('CHARGEN_MH_LIB', '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib', 'the MetaHuman library',
               ('presets/preset_coeffs.json',))
    def test_load_is_gated(self):
        import subprocess
        d = tempfile.mkdtemp(prefix='auth_', dir=TMP)
        p = subprocess.run([sys.executable, '-I', '-B', '-c', AUTH_PROBE, ROOT, d], capture_output=True, text=True,
                           timeout=600, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
                                    OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        out = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertTrue(out['no_gate_no_screening'].startswith('R3aFaceError'))
        self.assertEqual(out['screening'], 'ok')
        self.assertEqual(out['gate_pass'], 'ok')
        for k, want in (('gate_fail', 'verdict FAIL'), ('gate_other_face', 'face_sha256'),
                        ('no_pool_gate', 'no pool_mean table'), ('wrong_sha', 'not the registered'),
                        ('wrong_library', 'is in library identity_v21'), ('replay_without_sha', 'a replay names'),
                        ('state_names_another_id', 'names another id')):
            self.assertTrue(out[k].startswith('FaceLibraryError'), (k, out[k]))
            self.assertIn(want, out[k], k)
        self.assertTrue(out['bad_gates'].startswith('R3aFaceError'))
        self.assertEqual(out['face_of'], [True, 0.0, []])
        self.assertEqual(out['evaluate_unedited'], 'ok')
        # R1-LF (main b01f414): edits go through the shared label-free guard, the server's rule; no label opened
        self.assertEqual(out['evaluate_edited'], 'ok')
        self.assertEqual(out['edit_guard'], [['base', 'numbers', 'rule', 'unplaced'], True, 'pass'])
        self.assertTrue(out['evaluate_refused'].startswith(
            'PlacedFaceRefusal: face: the edited face fails its guards (G3'), out['evaluate_refused'])
        self.assertEqual(out['guard'], ['placed_guard', 'PlacedGuard', True, True, True])
        self.assertEqual(out['flagged_opens'], 0)


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
