"""P26a: R3aFaceAuthority serves its own registry only (part-2 review MUST 2).

One fresh scene-style process (scene_server on its path) under an audit hook that BLOCKS every open of a label file
(presets_meta, u9_labels, the PR states, pool_cache, the quarantine, a library state file): each refused route must
give the R3a refusal, never the hook's PermissionError, and the hook must have blocked nothing, so no refused route
opened anything. Routes: the constructor's v1_starts, placed_mix, unplaced_mix, roots and allow_unpinned; load of
identity_v1 (a PR id, the topo template's L2_1048) and of an identity_v21 library face by name; face_of of a non-R3a
ref; a document start (v1 {} and v2.1 {library, table_sha256}) through evaluate, weights and
weight_parts, with or without a load; start_mean, start_pool, start_ref and start_state called directly; a malformed
registered state; generator mode: BlenderBackend.load_face (doc.load_face) of a PR, template or labelled v21 face,
a generator record's load_face through canonical() and evaluate(), a document start through canonical(); the
backend's self_test (P13's batch-1 fix: document_starts False runs start_problems() in place of the start-pool block,
so no problem, and a changed pooled-mean file is its one problem); document_starts and start_problems() (ruling (a):
the pooled mean at T-START's sha, read again; a changed file, another sha and no entry each give a problem). A
registered face still loads and evaluates (the control). Needs the pinned data on D:.

    cd procedural-heads && RUNNER_TEST_TMP=... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_authority_test.py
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
TMP = os.path.realpath(tempfile.mkdtemp(prefix='p26a_auth_', dir=_base or None))
assert not (TMP + os.sep).startswith(os.path.realpath(ROOT) + os.sep)
BLAS1 = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
# shared rules addendum 1 (review M1): the probe writes real pooled-mean, preset and v2 states, so its folder
# is under D_SCRATCH on D: only (m4_r3a_episode_test's pattern); RegistryOnly skips without D:
D_MOUNT = '/data'
D_SCRATCH = '/data/chargen_data/agent_tmp/p26b/tests'

PROBE = r'''
import hashlib, json, os, sys
root, tmp = sys.argv[1], sys.argv[2]
KINDS = ('presets_meta', 'u9_labels', '/identities/PR', 'pool_cache', 'quarantine')
blocked = []
def hook(e, a):
    if e == 'open' and isinstance(a[0], (str, bytes)):
        p = os.fsdecode(a[0])
        if any(k in p for k in KINDS) or ('/identities/' in p and p.endswith('state.json')):
            blocked.append(1)
            raise PermissionError('blocked label open')
sys.addaudithook(hook)
sys.path.insert(0, os.path.join(root, 'scene_server'))
sys.path.insert(0, root)
import backend as B
import runner.r3a_faces as F
# SIMULATED PRE-PIN (the S2 pin, 18 Nov, set START_PERSON and T_START_POOL_SHA): this probe checks the authority as
# it was before the pin (T-START's v1 mean in the start slot), then simulates a pin of its own candidate (below)
F.START_PERSON, F.T_START_POOL_SHA = None, '68d772d33a701b3cafca0d4b3e3807b3d1ec16a35e282fd091ca0f14e03d16e5'
inputs = F.Inputs()
F.SAMPLER = 'r3a_pool_v1'           # the pin patch (18 Nov): T-START is still v1's mean, so these checks run on v1
pool = F.pool_mean_state(F.PoolSampler(inputs, F.SharedMeshGuard(inputs)))
data = F.canonical_bytes(pool)
pp = os.path.join(tmp, 'pool_state.json'); open(pp, 'wb').write(data)
sha = hashlib.sha256(data).hexdigest()
_AS, _IS, _V2, V21 = F.wp4()
mal = F.canonical_bytes({'id': 'r3a_malformed', 'version': V21.VERSION, 'draw_version': F.SAMPLER, 'level': F.LEVEL,
                         'n_patches': 22, 'n_entries': 1, 'coeffs': 5})     # canonical, but coeffs is no list
bad = os.path.join(tmp, 'malformed.json'); open(bad, 'wb').write(mal)
bsha = hashlib.sha256(mal).hexdigest()
faces = {F.POOL_MEAN_FACE: {'path': pp, 'sha256': sha}, 'r3a_malformed': {'path': bad, 'sha256': bsha}}
A = F.authority_class()
def outcome(fn):
    try:
        fn()
        return 'ok'
    except BaseException as e:
        return type(e).__name__ + ': ' + str(e)[:200]
out = {}
for k, v in (('v1_starts', True), ('placed_mix', True), ('unplaced_mix', True), ('roots', {'identity_v1': tmp}),
             ('allow_unpinned', True), ('v1_starts', False)):
    out[f'ctor_{k}_{v is True}'] = outcome(lambda: A(faces, screening=True, **{k: v}))
a = A(faces, screening=True)
ref = {'library': 'identity_v21', 'id': F.POOL_MEAN_FACE, 'sha256': sha}
fs = lambda **k: dict({'load': None, 'start': None, 'fit': None, 'mix': {}, 'sum': {}}, **k)
v1 = {}
v21 = {'library': 'identity_v21', 'table_sha256': '0' * 64}
routes = {
    'load_v1_pr': lambda: a.load('identity_v1', 'PR_preset_x'),
    'load_v1_template': lambda: a.load('identity_v1', 'L2_1048'),
    'load_v21_library': lambda: a.load('identity_v21', 'L2_0078'),
    'load_v21_library_sha': lambda: a.load('identity_v21', 'L2_0078', sha256='0' * 64, replay=True),
    'load_not_a_str': lambda: a.load('identity_v21', None),
    'face_of_v1_pr': lambda: a.face_of({'library': 'identity_v1', 'id': 'PR_preset_x', 'sha256': '0' * 64}),
    'face_of_v21_library': lambda: a.face_of({'library': 'identity_v21', 'id': 'L2_0078', 'sha256': '0' * 64}),
    'face_of_not_a_dict': lambda: a.face_of('PR_preset_x'),
    'evaluate_load_v1': lambda: a.evaluate(fs(load={'library': 'identity_v1', 'id': 'PR_preset_x', 'sha256': '0' * 64})),
    'evaluate_start_v1': lambda: a.evaluate(fs(start=v1)),
    'evaluate_start_v21': lambda: a.evaluate(fs(start=v21)),
    'evaluate_start_over_load': lambda: a.evaluate(fs(load=ref, start=v1)),
    'weights_start_v1': lambda: a.weights(fs(start=v1)),
    'weight_parts_start_v21': lambda: a.weight_parts(fs(start=v21)),
    'start_mean': lambda: a.start_mean(),
    'start_pool': lambda: a.start_pool(v21),
    'start_ref': lambda: a.start_ref(),
    'start_state': lambda: a.start_state({}, None),
    'base_of_start': lambda: a.base_of(fs(start=v1)),
    'malformed_state': lambda: a.load('identity_v21', 'r3a_malformed'),
}
for k, fn in routes.items():
    out[k] = outcome(fn)
# generator mode (coordinator, 16 Nov): doc.load_face of a non-R3a id through the scene's BlenderBackend, a generator
# record's load_face reaching canonical() and evaluate(), and a document start reaching canonical()
import types
gb = B.BlenderBackend(worker=None, face=a, built=('face', 'env'), mode='generator')
doc = types.SimpleNamespace(face_start=None, face_fit=None, face_mix={}, face_sum={})
for k, (lib, fid) in {'gen_load_v1_pr': ('identity_v1', 'PR_preset_x'), 'gen_load_v1_template': ('identity_v1', 'L2_1048'),
                      'gen_load_v21_library': ('identity_v21', 'L2_0078')}.items():
    out[k] = outcome(lambda: gb.load_face(fid, library=lib))
    out[k + '_replay'] = outcome(lambda: gb.load_face(fid, library=lib, sha256='0' * 64, replay=True))
pr = {'library': 'identity_v1', 'id': 'PR_preset_x', 'sha256': '0' * 64}
out['gen_record_load_v1_pr'] = outcome(lambda: a.evaluate(a.canonical(doc, {'load_face': pr})))
out['gen_doc_start'] = outcome(lambda: a.canonical(types.SimpleNamespace(face_start={},
                                                                         face_fit=None, face_mix={}, face_sum={})))
out['gen_load_own'] = outcome(lambda: gb.load_face(F.POOL_MEAN_FACE, library='identity_v21', sha256=sha))
out['self_test'] = gb.self_test()
# ruling (a), 16 Nov: document_starts False, and start_problems() checks the start the episode uses
out['document_starts'] = [A.document_starts, a.document_starts]
out['start_problems'] = a.start_problems()
out['pool_sha_is_t_start'] = sha == F.T_START_POOL_SHA
out['t_start'] = F.T_START_POOL_SHA
cp = os.path.join(tmp, 'pool_copy.json'); open(cp, 'wb').write(data)
c = A({F.POOL_MEAN_FACE: {'path': cp, 'sha256': sha}}, screening=True)
c.load('identity_v21', F.POOL_MEAN_FACE, sha256=sha)                       # cached
open(cp, 'wb').write(data.replace(b'"r3a_pool_mean"', b'"r3a_pool_meaX"', 1))   # the file changes on disk
out['start_problems_changed_file'] = c.start_problems()
gc = B.BlenderBackend(worker=None, face=c, built=('face', 'env'), mode='generator')
out['self_test_changed_file'] = gc.self_test()             # P13 batch-1 fix: start_problems() in self_test
chg = data.replace(b'"r3a_pool_mean"', b'"r3a_pool_meaX"', 1)
csha = hashlib.sha256(chg).hexdigest()
out['start_problems_other_sha'] = A({F.POOL_MEAN_FACE: {'path': cp, 'sha256': csha}}, screening=True).start_problems()
out['start_problems_no_entry'] = A({'r3a_malformed': {'path': bad, 'sha256': bsha}}, screening=True).start_problems()
out['control_load'] = outcome(lambda: a.load('identity_v21', F.POOL_MEAN_FACE, sha256=sha))
out['control_evaluate'] = outcome(lambda: a.evaluate(fs(load=ref)))
# the 18 Nov fix (option P + S1): a preset screening face is served for screening only; a v2 pooled mean is admitted
# against its pool document and no other
F.SAMPLER = 'r3a_pool_v2'           # the pin patch: from here on, the pinned pool is the default
smp = F.PoolSampler(inputs, None)
def write(name, obj):
    d = F.canonical_bytes(obj); p = os.path.join(tmp, name); open(p, 'wb').write(d)
    return {'path': p, 'sha256': hashlib.sha256(d).hexdigest()}
pf = {'r3a_preset_p02': write('preset.json', F.preset_state(smp, 'r3a_preset_p02'))}
out['preset_screening_load'] = outcome(lambda: A(pf, screening=True).load('identity_v21', 'r3a_preset_p02'))
out['preset_screening_evaluate'] = outcome(lambda: A(pf, screening=True).evaluate(fs(load={
    'library': 'identity_v21', 'id': 'r3a_preset_p02', 'sha256': pf['r3a_preset_p02']['sha256']})))
gate = F.GATE.Gate.__new__(F.GATE.Gate)                  # never reached: the preset refusal comes first
out['preset_gated_load'] = outcome(lambda: A(pf, gates={'person': gate}).load('identity_v21', 'r3a_preset_p02'))
other = F.preset_state(smp, 'r3a_preset_p02'); other['id'] = 'r3a_preset_p03'
pf3 = {'r3a_preset_p03': write('preset3.json', other)}
out['preset_other_preset'] = outcome(lambda: A(pf3, screening=True).load('identity_v21', 'r3a_preset_p03'))
names = sorted(F.short(p) for p in inputs.free)
doc = {'version': 'r3a_pool_v2', 'library': 'identity_v21', 'presets': names[:20], 'dropped': names[20:],
       'source': {'preset_table_sha256': 'a' * 64, 'preset_report_sha256': 'b' * 64}}
vf = {F.POOL_MEAN_FACE: write('pool_v2.json', F.pool_mean_state(F.PoolSampler(inputs, None, pool_doc=doc)))}
out['v2_pool_with_doc'] = outcome(lambda: A(vf, screening=True, r3a_pool=doc).load('identity_v21', F.POOL_MEAN_FACE))
out['v2_pool_without_doc'] = outcome(lambda: A(vf, screening=True).load('identity_v21', F.POOL_MEAN_FACE))
odoc = dict(doc, presets=names[:21], dropped=names[21:])
out['v2_pool_other_doc'] = outcome(lambda: A(vf, screening=True, r3a_pool=odoc).load('identity_v21', F.POOL_MEAN_FACE))
F.SAMPLER = 'r3a_pool_v1'                                  # the v1 pooled mean (before the pin patch)
v1f = {F.POOL_MEAN_FACE: write('pool_v1.json', F.pool_mean_state(F.PoolSampler(inputs, None)))}
F.SAMPLER = 'r3a_pool_v2'
out['v1_mean_sha'] = v1f[F.POOL_MEAN_FACE]['sha256']
out['v1_pool_with_doc'] = outcome(lambda: A(v1f, screening=True, r3a_pool=doc).load('identity_v21', F.POOL_MEAN_FACE))
out['v1_pool_default'] = A(v1f, screening=True).start_problems()      # the pin patch: no longer T-START
out['v2_pool_gated'] = outcome(lambda: A(vf, gates={'person': gate}, r3a_pool=doc))     # review S1: pinned pool only
out['v2_pool_gated_none'] = outcome(lambda: A(vf, gates={'person': gate}))
# the S1 enabler (18 Nov): a screening authority with r3a_pool starts from that pool's pooled mean, recomputed
s1 = A(vf, screening=True, r3a_pool=doc)
out['s1_start'] = s1.start_problems()
out['s1_sha_recomputed'] = s1.screening_start_sha256() == vf[F.POOL_MEAN_FACE]['sha256']
out['s1_self_test'] = B.BlenderBackend(worker=None, face=A(vf, screening=True, r3a_pool=doc), built=('face', 'env'),
                                       mode='generator').self_test()
out['s1_other_doc'] = A(vf, screening=True, r3a_pool=odoc).start_problems()
out['s1_v1_mean_with_doc'] = A(faces, screening=True, r3a_pool=doc).start_problems()
out['s1_v2_mean_without_doc'] = A(vf, screening=True).start_problems()
forged = F.pool_mean_state(F.PoolSampler(inputs, None, pool_doc=doc))
forged['coeffs'][0] = forged['coeffs'][0] + 1e-3                     # claims the pool, is not its pooled mean
ff = {F.POOL_MEAN_FACE: write('pool_v2_forged.json', forged)}
out['s1_forged'] = A(ff, screening=True, r3a_pool=doc).start_problems()
vc = dict(vf[F.POOL_MEAN_FACE]); vc['path'] = os.path.join(tmp, 'pool_v2_copy.json')
open(vc['path'], 'wb').write(open(vf[F.POOL_MEAN_FACE]['path'], 'rb').read() + b' ')   # the file changed on disk
out['s1_changed_file'] = A({F.POOL_MEAN_FACE: vc}, screening=True, r3a_pool=doc).start_problems()
out['s1_bad_doc'] = A(vf, screening=True, r3a_pool=dict(doc, presets=names[:2], dropped=names[2:])).start_problems()
# S2 (amendment 2026-11-18c): an S2 start candidate in the start slot, recomputed (the person redrawn, guarded)
smp = F.PoolSampler(inputs, F.SharedMeshGuard(inputs))
SG = F._split_guard()
per = smp.draw('dev30000', SG.seed_of('dev', 30000), 30000)[0]                  # review M2: the id's split seed
cand = ('dev30000', SG.seed_of('dev', 30000), 30000, F.state_sha256(per))
ev = smp.draw('dev30210', SG.seed_of('dev', 30210), 30210)[0]                     # an r3a_eval person
forged_id = ('dev30000', SG.seed_of('dev', 30210), 30210, F.state_sha256(ev))     # the review's exact tuple
sf = {F.POOL_MEAN_FACE: write('start_cand.json', F.start_of(per))}
s2 = A(sf, screening=True, r3a_start_person=cand)
out['s2_start'] = s2.start_problems()
out['s2_sha_recomputed'] = s2.screening_start_sha256() == sf[F.POOL_MEAN_FACE]['sha256']
out['s2_self_test'] = B.BlenderBackend(worker=None, face=A(sf, screening=True, r3a_start_person=cand),
                                       built=('face', 'env'), mode='generator').self_test()
out['s2_load'] = outcome(lambda: s2.load('identity_v21', F.POOL_MEAN_FACE))
out['s2_without_candidate'] = A(sf, screening=True).start_problems()
vpin = {F.POOL_MEAN_FACE: write('pool_v2_pinned.json', F.pool_mean_state(F.PoolSampler(inputs, None)))}
out['s2_mean_given_a_candidate'] = A(vpin, screening=True, r3a_start_person=cand).start_problems()
out['s2_other_sha'] = A(sf, screening=True, r3a_start_person=cand[:3] + ('0' * 64,)).start_problems()
fst = F.start_of(per)
fst['coeffs'][0] = fst['coeffs'][0] + 1e-3                            # claims the person, is not start_of it
out['s2_forged'] = A({F.POOL_MEAN_FACE: write('start_forged.json', fst)}, screening=True,
                     r3a_start_person=cand).start_problems()
out['s2_gated'] = outcome(lambda: A(sf, gates={'person': gate}, r3a_start_person=cand))
out['s2_with_pool'] = outcome(lambda: A(sf, screening=True, r3a_pool=doc, r3a_start_person=cand))
out['s2_malformed'] = outcome(lambda: A(sf, screening=True, r3a_start_person=('dev30000', 12345, 0)))
efs = {F.POOL_MEAN_FACE: write('start_forged_id.json', F.start_of(ev))}
out['s2_forged_id'] = outcome(lambda: A(efs, screening=True, r3a_start_person=forged_id))
F.START_PERSON, F.T_START_POOL_SHA = cand, sf[F.POOL_MEAN_FACE]['sha256']    # the pin after the read: two lines
out['s2_pinned'] = A(sf, screening=True).start_problems()
out['s2_pinned_load'] = outcome(lambda: A(sf, screening=True).load('identity_v21', F.POOL_MEAN_FACE))
out['s2_pinned_mean'] = A(vpin, screening=True).start_problems()
out['NO_START_TEXT'] = F.NO_START_TEXT
out['blocked'] = len(blocked)
print(json.dumps(out))
'''


@unittest.skipUnless(os.path.ismount('/data') and os.path.isdir('/data/chargen_data'),
                     'needs the data drive: /data is not a mount point holding chargen_data/ (the test reads '
                     'the pinned v2.1 MetaHuman library there and writes its MetaHuman-derived states only there)')
class RegistryOnly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(D_SCRATCH, exist_ok=True)
        d = cls.d = os.path.realpath(tempfile.mkdtemp(prefix='auth_probe_', dir=D_SCRATCH))
        assert d.startswith(D_MOUNT + os.sep) and os.stat(d).st_dev == os.stat(D_MOUNT).st_dev, d
        p = subprocess.run([sys.executable, '-I', '-B', '-c', PROBE, ROOT, d], capture_output=True, text=True,
                           timeout=900, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', **BLAS1))
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-2000:])
        cls.out = json.loads(p.stdout.strip().splitlines()[-1])

    def test_nothing_opened(self):
        self.assertEqual(self.out['blocked'], 0)                 # no refused route reached a label file
        for k, v in self.out.items():
            if isinstance(v, str):
                self.assertNotIn('PermissionError', v, k)

    def test_constructor_arguments(self):
        for k in ('v1_starts', 'placed_mix', 'unplaced_mix', 'roots', 'allow_unpinned'):
            got = self.out[f'ctor_{k}_True'] if k != 'roots' else self.out['ctor_roots_False']
            self.assertTrue(got.startswith('R3aFaceError'), (k, got))
            self.assertIn(k, got)
        self.assertTrue(self.out['ctor_v1_starts_False'].startswith('R3aFaceError'))   # named at all: refused

    def test_outside_the_registry(self):
        for k in ('load_v1_pr', 'load_v1_template', 'load_v21_library', 'load_v21_library_sha', 'load_not_a_str',
                  'face_of_v1_pr', 'face_of_v21_library', 'face_of_not_a_dict', 'evaluate_load_v1'):
            self.assertTrue(self.out[k].startswith('FaceLibraryError'), (k, self.out[k]))
            self.assertIn('not an R3a face', self.out[k], k)

    def test_no_document_start(self):
        for k in ('evaluate_start_v1', 'evaluate_start_v21', 'evaluate_start_over_load', 'weights_start_v1',
                  'weight_parts_start_v21', 'start_mean', 'start_pool', 'start_ref', 'start_state', 'base_of_start'):
            self.assertEqual(self.out[k], 'FaceLibraryError: ' + self.out['NO_START_TEXT'][:200], k)

    def test_generator_mode(self):
        # doc.load_face (the generator endpoint) of an identity_v1 PR face, the v1 template face or a labelled v21
        # library face is refused, replay or not; so is a generator record naming one, and a document start
        for k in ('gen_load_v1_pr', 'gen_load_v1_template', 'gen_load_v21_library'):
            for kk in (k, k + '_replay'):
                self.assertTrue(self.out[kk].startswith('Refused: doc.load_face: '), (kk, self.out[kk]))
                self.assertIn('not an R3a face', self.out[kk], kk)
        self.assertTrue(self.out['gen_record_load_v1_pr'].startswith('FaceLibraryError: '),
                        self.out['gen_record_load_v1_pr'])
        self.assertIn('not an R3a face', self.out['gen_record_load_v1_pr'])
        self.assertEqual(self.out['gen_doc_start'], 'FaceLibraryError: ' + self.out['NO_START_TEXT'][:200])
        self.assertEqual(self.out['gen_load_own'], 'ok')

    def test_self_test(self):
        # P13's batch-1 fix: document_starts False, so the backend's self_test runs start_problems() in
        # place of the start-pool block (start_ref and the start pool, refused here): no problem on the
        # registered pooled mean; a changed pooled-mean file is its one problem, start_problems' own line
        self.assertEqual(self.out['self_test'], [])
        self.assertEqual(len(self.out['self_test_changed_file']), 1, self.out['self_test_changed_file'])
        self.assertEqual(self.out['self_test_changed_file'], self.out['start_problems_changed_file'])

    def test_start_problems(self):
        # ruling (a): the authority declares no document start and checks the pooled mean at T-START's sha itself
        self.assertEqual(self.out['document_starts'], [False, False])
        self.assertTrue(self.out['pool_sha_is_t_start'])
        self.assertEqual(self.out['start_problems'], [])
        got = self.out['start_problems_changed_file']                   # read again, never from the cache
        self.assertEqual(len(got), 1)
        self.assertTrue(got[0].startswith('face start: r3a/r3a_pool_mean: R3aFaceError: pool_copy.json: sha256 '), got)
        self.assertEqual(len(self.out['start_problems_other_sha']), 1)
        self.assertIn("not T-START's 68d772d33a701b3c", self.out['start_problems_other_sha'][0])
        self.assertEqual(self.out['t_start'], '68d772d33a701b3cafca0d4b3e3807b3d1ec16a35e282fd091ca0f14e03d16e5')
        self.assertEqual(self.out['v1_mean_sha'], self.out['t_start'])
        # the pin patch with T-START still v1 (S1 failed): the v1 mean is at T-START's sha but is not of the
        # pinned pool, so no gated start exists until S2's pin
        self.assertEqual(len(self.out['v1_pool_default']), 1, self.out['v1_pool_default'])
        self.assertIn('r3a/r3a_pool_mean: not the r3a pooled-mean state', self.out['v1_pool_default'][0])
        self.assertEqual(self.out['start_problems_no_entry'], ['face start: the R3a registry has no r3a_pool_mean'])

    def test_malformed_state(self):
        self.assertTrue(self.out['malformed_state'].startswith('FaceLibraryError: r3a/r3a_malformed: TypeError'),
                        self.out['malformed_state'])                    # never escapes as the TypeError itself

    def test_presets_and_the_v2_pool(self):
        # 18 Nov fix: a preset face loads and evaluates for screening renders, and never through a gated authority
        self.assertEqual((self.out['preset_screening_load'], self.out['preset_screening_evaluate']), ('ok', 'ok'))
        self.assertEqual(self.out['preset_gated_load'], 'FaceLibraryError: r3a/r3a_preset_p02: R3aFaceError: '
                         'r3a/r3a_preset_p02: a preset screening face is served for screening renders only')
        self.assertIn('not a preset screening state', self.out['preset_other_preset'])
        self.assertEqual(self.out['v2_pool_with_doc'], 'ok')
        self.assertIn("the state's pool is not the given pool document", self.out['v2_pool_without_doc'])  # pinned
        for k in ('v1_pool_with_doc',):
            self.assertIn('not the r3a pooled-mean state', self.out[k], k)
        self.assertIn("the state's pool is not the given pool document", self.out['v2_pool_other_doc'])
        # review S1: a gated authority takes no r3a_pool (its v2 pool is the pinned one); without one it is made
        self.assertEqual(self.out['v2_pool_gated'], 'R3aFaceError: a gated R3a face authority takes no r3a_pool: its '
                                                    'v2 pool is the pinned one')
        self.assertEqual(self.out['v2_pool_gated_none'], 'ok')

    def test_s2_start_candidate(self):
        # S2 (amendment 2026-11-18c): a screening authority holding a candidate starts from start_of that person,
        # recomputed (redrawn with the mesh guard at its sha256), never from the registered state's claims
        o = self.out
        self.assertEqual((o['s2_start'], o['s2_sha_recomputed'], o['s2_self_test'], o['s2_load']), ([], True, [], 'ok'))
        self.assertEqual(len(o['s2_without_candidate']), 1)               # no candidate: T-START's (v1) rule
        self.assertIn("not T-START's 68d772d33a701b3c", o['s2_without_candidate'][0])
        for k in ('s2_mean_given_a_candidate', 's2_forged'):
            self.assertEqual(len(o[k]), 1, k)
            self.assertIn("not the start candidate's", o[k][0], k)
            self.assertIn('(S2 screening)', o[k][0], k)
        self.assertEqual(len(o['s2_other_sha']), 1)
        self.assertIn('the start candidate cannot be recomputed', o['s2_other_sha'][0])
        self.assertIn("not the start person's", o['s2_other_sha'][0])
        for k, want in (('s2_gated', 'takes no r3a_start_person'), ('s2_with_pool', 'no r3a_pool with it'),
                        ('s2_malformed', 'a start person is (person_id, seed, k, state sha256)'),
                        ('s2_forged_id', "dev30000: the start person's k 30210 is not its id's number 30000")):
            self.assertTrue(o[k].startswith('R3aFaceError: '), (k, o[k]))
            self.assertIn(want, o[k], k)
        # the pin (START_PERSON and T_START_POOL_SHA): a plain screening authority, and so a gated one, starts there
        self.assertEqual((o['s2_pinned'], o['s2_pinned_load']), ([], 'ok'))
        self.assertEqual(len(o['s2_pinned_mean']), 1)
        self.assertIn("not T-START's", o['s2_pinned_mean'][0])

    def test_s1_screening_start(self):
        # the S1 enabler: a screening authority given r3a_pool starts from that pool's pooled mean at the
        # sha256 recomputed in process; any other registered state, or no pool, is refused; T-START's rule otherwise
        o = self.out
        self.assertEqual((o['s1_start'], o['s1_sha_recomputed'], o['s1_self_test']), ([], True, []))
        for k in ('s1_other_doc', 's1_v1_mean_with_doc', 's1_forged'):
            self.assertEqual(len(o[k]), 1, k)
            self.assertIn("not the given pool's pooled mean", o[k][0], k)
            self.assertIn('(S1 screening)', o[k][0], k)
        self.assertEqual(len(o['s1_v2_mean_without_doc']), 1)
        self.assertIn("not T-START's 68d772d33a701b3c", o['s1_v2_mean_without_doc'][0])
        self.assertEqual(len(o['s1_changed_file']), 1)
        self.assertTrue(o['s1_changed_file'][0].startswith('face start: r3a/r3a_pool_mean: R3aFaceError: '),
                        o['s1_changed_file'])
        self.assertEqual(len(o['s1_bad_doc']), 1)
        self.assertIn("the given pool's pooled mean cannot be recomputed", o['s1_bad_doc'][0])
        self.assertIn('at least 3 presets', o['s1_bad_doc'][0])
        self.assertEqual(self.out['v2_pool_gated'], 'R3aFaceError: a gated R3a face authority takes no r3a_pool: its '
                                                    'v2 pool is the pinned one')         # gated: still refused

    def test_its_folder_is_on_d(self):
        self.assertTrue(self.d.startswith(D_SCRATCH + os.sep), self.d)
        self.assertEqual(os.stat(self.d).st_dev, os.stat(D_MOUNT).st_dev)

    def test_control(self):
        self.assertEqual((self.out['control_load'], self.out['control_evaluate']), ('ok', 'ok'))


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)
    d = getattr(RegistryOnly, 'd', None)
    if d and d.startswith(D_SCRATCH + os.sep):
        shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
