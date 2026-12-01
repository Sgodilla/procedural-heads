"""Placed edits, change 1: face.fit_measured on the v2.1 start (F1: T fixed, T-aware observation, stored J, the v2.1
prior) and the call-time guards of every edited placed face (the placed-edits design; rulings Q2-Q4 and the
coordinator's rulings of 13 Nov). WP1, 13 Nov 2026. Plain Python with the real libraries (D:).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_placed_fit_test.py

  Prior        the pinned fit_prior_v21 opens (sha, rule fields, covariance file, 1,199 faces = the start table's one
               pool); PlacedFit's placed prior is FaceFit's shrink of it; it differs from FaceFit's v1 prior
               (L2_0865 out); fail closed: a missing prior, changed bytes, a changed covariance file, other faces,
               an asymmetric covariance, another start table; the self test names a missing prior; the builder
               reproduces the pinned prior (every key, equal covariance bytes); the pinned code sidecar names the
               prior and its rows equal this tree's files (revised ruling (a))
  Observation  PlacedFit.observe with T equals the 13 features read off the FULL placed rest (Model.rest(W) +
               Dtr @ T) within 1e-9 mm; without T it is FaceFit.observe's bytes; fit(t_place=None) is FaceFit.fit's
               bytes (v1 prior); a bad placement (shape, non-finite, patch 19) and a placed fit without a prior are
               refused
  Fit          face.fit_measured after a v2.1 start: W is an independent T-aware Gauss-Newton's (v2.1 prior, stored J,
               3 steps) within 1e-12, not today's T-blind fit and (F) not the v1-prior fit; T_place stays the pool's;
               version e2_face_start_v21; state['fit_prior'] names the prior; state['edit_guard'] holds the guard
               rule, base {0, 0, v2.1 start} and numbers; rest64 within 1e-5 cm of rest32; a fresh process rebuilds
               a fit + delta to the live digests; fit on a loaded placed face stays refused
  Guards       a fit or a delta whose numbers fail a guard is refused with the guard named, the document unchanged
               (a flipped triangle on a start: G3 against base 0, never verdict(num, num)); a delta on L2_0401 (base
               G3 flips 8) that keeps <= 8 is served and records base 8; unedited and v1 faces are not guarded; T19 != 0
               after an edit is refused; the self test names a changed or missing guard input, and an input changed
               after the self test refuses the edit (review NOTE-1); e2lib's weights-only readers refuse a state that
               carries edit_guard
  FitReply     (rulings note 5) face.fit_measured's reply {ok, moved_mm_p95, quality, cleared_deltas, text}
               is about THIS call: before = the served face before it (its fit, deltas, mixes), after = the served
               face after it; equal to an independent recompute from those two faces (the head p95 of their rests;
               (face - target) / se on the T-aware features with a placement); fit A then A + 0.5 mm, fit A then fit
               B, deltas then fit (cleared_deltas) against the real pre-call face; a v1 start's mixes are in both
               faces; a partial target set and a missing se (1.0 mm) at the authority; every number has 2 decimals;
               the text is exactly the rebuilt string; only a served fit's reply changes; the same in a fresh
               authority. The sidecars are sha-named and built fresh (option (a'))
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m0_common import B, Driver, data_ok  # noqa: E402  (BLAS env first)
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402

import server as S  # noqa: E402

FL = B.FL
LIB = 'identity_v21'
TARGETS = ('L2_0131', 'L2_0016', 'L2_0002', 'L2_0012')
TEST_TMP_DEFAULT = '/data/chargen_data/agent_tmp/wp1/test_tmp'
PSPEC = FL.LIBRARIES[LIB].get('fit_prior') or {}
_FA = {}


def prior_path():
    return os.path.join(os.environ.get(PSPEC.get('env', '')) or PSPEC.get('dir', ''), (PSPEC.get('table') or ('',))[0])


def ok():
    spec = FL.LIBRARIES[LIB].get('start') or {}
    t = os.path.join(os.environ.get(spec.get('env', '')) or spec.get('dir', ''), (spec.get('table') or ('',))[0])
    return data_ok() and os.path.isfile(t) and os.path.isfile(prior_path())


def ok_why():
    """The skip reason of ok(): data_ok()'s files, the v2.1 start table and the v2.1 fit prior."""
    spec = FL.LIBRARIES[LIB].get('start') or {}
    t = os.path.join(os.environ.get(spec.get('env', '')) or spec.get('dir', ''), (spec.get('table') or ('',))[0])
    return (f'needs the MetaHuman library, the face-control data, the v2.1 start table and the v2.1 fit prior: '
            f'{B.MH_LIB}/face_model_presets.npz, {B.E2_OUT}/controls_anchored.npz, {t} or {prior_path()} is missing '
            f'(set $CHARGEN_MH_LIB, $CHARGEN_E2_OUT, ${spec.get("env")} and ${PSPEC.get("env")}; build the tables with '
            'scene_server/start_table_v21.py build and scene_server/fit_prior_v21.py build)')


def fa21():
    if 'fa' not in _FA:
        _FA['fa'] = B.FaceAuthority()
    return _FA['fa']


def server(fa, mode='agent'):
    b = B.BlenderBackend(worker=None, face=fa, mode=mode, template={'kind': 'topo', 'face': 'L2_1048',
                                                                      'id': 'topo:L2_1048'})
    s = S.Server(b, budget=24)
    b.bind(s)
    return s, b


def d_dir(prefix):
    base = os.path.realpath(os.environ.get('CHARGEN_TEST_TMP') or TEST_TMP_DEFAULT)
    if not base.startswith('/data/'):
        raise RuntimeError(f'CHARGEN_TEST_TMP must be a folder on D:, not {base}')
    os.makedirs(base, mode=0o700, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=base)


def target_args(fa, fid):
    """fit_measured's arguments from a library face's exact features on its own placed rest (abs-form SEs)."""
    import fit_measured as FMx
    ff = fa.fitter()
    lf = fa.load(LIB, fid)
    y = ff.observe_placed(fa.library_weights(lf), lf.t_place)
    kw = {}
    for f, v in zip(FMx.OBSERVED, y):
        c = ff.cal[f]
        kw[f + '_mm'] = round(float(v), 3)
        kw[f + '_se_mm'] = round(float(np.hypot(c['single_image_sd_mm'], c['shot_sd_mm'])), 3)
    return kw


def independent_fit(fa, W0, T, kw, prior='v21'):
    """A T-aware Gauss-Newton written here, not PlacedFit: prior N(W0, S) (the v2.1 prior shrunk here from the
    pinned raw covariance, or FaceFit's v1 prior), the stored J, 3 steps."""
    import fit_measured as FMx
    ff = fa.fitter()
    Fi, M = ff.Fi, ff.Fi.M
    Dtr = np.asarray(M.Dtr, np.float64)

    def h(W):
        V = M.rest(W) + Dtr @ T
        f = Fi.Fe.of_mesh(V)[ff._kn]
        P = V[ff._sub] * 10.0
        A, Bb = P[:ff._na], P[ff._na:ff._na + ff._nb]
        ca, cb = A.mean(0), Bb.mean(0)
        yc = 0.5 * (ca[1] + cb[1])
        return np.r_[f, [ca[0] - cb[0], P[-2, 1] - yc, yc - P[-1, 1]]]
    y = np.array([kw[f + '_mm'] for f in FMx.OBSERVED])
    R = np.diag([kw[f + '_se_mm'] ** 2 for f in FMx.OBSERVED])
    if prior == 'v21':
        Sr = fa.libs.fit_prior(LIB).raw
        S_ = 0.95 * Sr + 0.05 * np.mean(np.diag(Sr)) * np.eye(len(Sr))
    else:
        S_ = ff.S_prior                                    # FaceFit's own v1 prior
    mu = Fi.z_of(W0)
    z = mu.copy()
    G = ff.J @ S_ @ ff.J.T + R
    for _ in range(3):
        z = mu + S_ @ ff.J.T @ np.linalg.solve(G, y - h(Fi.W_of(z)) - ff.J @ (mu - z))
    return Fi.W_of(z), h


class PriorCopy:
    """A copy of the pinned prior in a D: folder (MetaHuman-derived numbers), served through CHARGEN_FIT_PRIOR_V21:
    doc / cov replace the JSON / covariance (the JSON then names the new covariance sha256 unless keep_cov_sha);
    repin pins the new JSON's sha256 (else the real pin stays)."""

    def __init__(self, case, doc=None, cov=None, empty=False, repin=True, keep_cov_sha=False):
        self.d = d_dir('m1prior-')
        case.addCleanup(shutil.rmtree, self.d, True)
        src = os.path.dirname(prior_path())
        with open(prior_path()) as f:
            base = json.load(f)
        doc = json.loads(json.dumps(doc if doc is not None else base))
        with open(os.path.join(src, base['cov']['file']), 'rb') as f:
            cb = f.read()
        if cov is not None:
            b = io.BytesIO()
            np.save(b, np.ascontiguousarray(cov, '<f8'), allow_pickle=False)
            cb = b.getvalue()
            if not keep_cov_sha:
                doc['cov']['sha256'] = hashlib.sha256(cb).hexdigest()
        data = (json.dumps(doc, sort_keys=True, indent=1) + '\n').encode()
        if not empty:
            with open(os.path.join(self.d, PSPEC['table'][0]), 'wb') as f:
                f.write(data)
            with open(os.path.join(self.d, doc['cov']['file']), 'wb') as f:
                f.write(cb)
        pin = hashlib.sha256(data).hexdigest() if repin else PSPEC['table'][1]
        self.patches = [mock.patch.dict(os.environ, {PSPEC['env']: self.d}),
                        mock.patch.dict(PSPEC, {'table': (PSPEC['table'][0], pin)})]

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *a):
        for p in reversed(self.patches):
            p.stop()


def prior_doc():
    with open(prior_path()) as f:
        return json.load(f)


@unittest.skipUnless(ok(), ok_why())
class Prior(unittest.TestCase):
    def test_the_pinned_prior_is_the_v21_faces(self):
        fa = fa21()
        pr = fa.libs.fit_prior(LIB)
        self.assertEqual(pr.sha256, PSPEC['table'][1])
        tab = fa.libs.start_table(LIB)
        d = pr.doc
        self.assertEqual((d['format'], d['rule'], d['faces']['n'], d['faces']['held_back_absent']),
                         ('fit_prior_v21/2', 'v21_pooled_z_cov', 1199, ['L2_0865']))
        self.assertEqual(d['inputs']['start_table'], tab.sha256)
        ff = fa.fitter()
        self.assertEqual(d['pool']['n'], 1199)
        self.assertEqual(d['pool']['ids_sha256'], tab.doc['pools'][FL.START_POOL]['ids_sha256'])
        Sr = pr.raw
        self.assertTrue(np.array_equal(Sr, Sr.T))
        want = 0.95 * Sr + 0.05 * np.mean(np.diag(Sr)) * np.eye(len(Sr))
        self.assertEqual(ff.S_placed.tobytes(), want.tobytes())
        self.assertGreater(float(np.abs(ff.S_placed - ff.S_prior).max()), 1e-5)   # L2_0865 is out of the v2.1 faces

    def test_the_prior_fails_closed(self):
        fa = fa21()
        doc0 = prior_doc()
        cases = [(PriorCopy(self, empty=True), 'the fit prior fit_prior_v21.json is missing')]
        with open(prior_path(), 'rb') as f:
            raw = f.read()
        doc = json.loads(raw)
        doc['what'] += ' (changed)'
        cases.append((PriorCopy(self, doc=doc, repin=False), 'not the pinned'))
        C = np.array(fa.libs.fit_prior(LIB).raw, copy=True)
        C2 = C.copy()
        C2[0, 0] += 1e-9
        cases.append((PriorCopy(self, cov=C2, keep_cov_sha=True), 'covariance file is not the one it names'))
        C3 = C.copy()
        C3[0, 1] += 1e-9                                     # asymmetric
        cases.append((PriorCopy(self, cov=C3), 'covariance is malformed'))
        doc = json.loads(json.dumps(doc0))
        doc['pool']['ids_sha256'] = '0' * 64
        cases.append((PriorCopy(self, doc=doc), 'faces are not the start table\'s pool'))
        doc = json.loads(json.dumps(doc0))
        doc['inputs']['start_table'] = '1' * 64
        cases.append((PriorCopy(self, doc=doc), 'names another start table'))
        doc = json.loads(json.dumps(doc0))
        doc['shrink'] = {'keep': 1.0, 'diag_mean': 0.0}
        cases.append((PriorCopy(self, doc=doc), 'shrink'))
        for pc, want in cases:
            with pc:
                fa.libs._priors.clear()
                with self.assertRaises(FL.FaceLibraryError) as cm:
                    fa.libs.fit_prior(LIB)
                self.assertIn(want, str(cm.exception))
        fa.libs._priors.clear()
        with PriorCopy(self, empty=True):
            fa2 = B.FaceAuthority()
            s, b = server(fa2)
            self.assertTrue([p for p in b.self_test() if 'fit prior' in p and 'missing' in p])

    def test_the_builder_reproduces_the_pinned_prior(self):
        import fit_prior_v21 as FP
        new, nb = FP.build()
        old = prior_doc()
        self.assertNotIn('code', old)
        self.assertEqual(sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k)), [])
        with open(os.path.join(os.path.dirname(prior_path()), old['cov']['file']), 'rb') as f:
            self.assertEqual(f.read(), nb)

    def test_the_prior_sidecar_refuses_a_changed_prior(self):
        import fit_prior_v21 as FP
        doc = prior_doc()
        doc['pool']['n'] += 1
        with PriorCopy(self, doc=doc) as pc:
            out = os.path.join(pc.d, 'out')
            self.assertEqual(FP.main(['sidecar', '--prior', os.path.join(pc.d, PSPEC['table'][0]), '--out', out]), 1)
            self.assertEqual(os.listdir(out) if os.path.isdir(out) else [], [])     # the out folder is empty

    def test_the_pinned_prior_sidecar_is_sha_named_and_built_fresh(self):
        """Option (a') (rulings notes 4, 5): the pinned name carries the file's sha8; `sidecar` refuses an out folder
        that is not empty; `check` compares the code rows with the PINNED sidecar (the tree's rows are patched to the
        pinned sidecar's own, so only the file `check` opens decides)."""
        import fit_prior_v21 as FP
        import start_table_v21 as ST
        self.assertEqual(PSPEC['code'][0], 'fit_prior_v21.code.' + PSPEC['code'][1][:8] + '.json')
        self.assertEqual(ST.sha_name(FP.CODE_NAME, PSPEC['code'][1]), PSPEC['code'][0])
        with open(os.path.join(os.path.dirname(prior_path()), prior_doc()['cov']['file']), 'rb') as f:
            nb = f.read()
        d = d_dir('m1psidef-')
        self.addCleanup(shutil.rmtree, d, True)
        with open(os.path.join(d, 'x'), 'w') as f:
            f.write('x')
        rows = FL.code_sidecar(LIB, 'fit_prior')['code']
        with mock.patch.object(FP, 'build', lambda: (prior_doc(), nb)), \
                mock.patch.object(FP.ST, 'code_rows', lambda *a, **k: dict(rows)):
            with self.assertRaises(SystemExit) as cm:
                FP.main(['sidecar', '--prior', prior_path(), '--out', d])
            self.assertIn('the out folder must be empty', str(cm.exception))
            buf = io.StringIO()
            with mock.patch('sys.stdout', buf):
                self.assertEqual(FP.main(['check', '--prior', prior_path()]), 0)
        rep = json.loads(buf.getvalue())
        self.assertEqual((rep['sidecar_present'], rep['code_changed_vs_sidecar']), (True, []))

    def test_the_code_sidecar_names_this_trees_code(self):
        import fit_prior_v21 as FP
        import start_table_v21 as ST
        doc = FL.code_sidecar(LIB, 'fit_prior')
        self.assertEqual((doc['artefact'], doc['artefact_sha256']), PSPEC['table'])
        self.assertEqual(doc['code'], ST.code_rows(FP.ROOT, FP.CODE))
        self.assertIn('scene_server/fit_prior_v21.py', doc['code'])


@unittest.skipUnless(ok(), ok_why())
class Observation(unittest.TestCase):
    def test_the_observation_reads_the_placed_rest(self):
        import fit_measured as FMx
        fa = fa21()
        ff = fa.fitter()
        tab = fa.libs.start_table(LIB)
        sp = tab.pool()
        _, h = independent_fit(fa, sp.W, sp.t_place, target_args(fa, TARGETS[0]))
        got = ff.observe_placed(sp.W, sp.t_place)
        self.assertLessEqual(float(np.abs(got - h(sp.W)).max()), 1e-9)
        self.assertGreater(float(np.abs(got - ff.observe(sp.W)).max()), 0.2)     # T moves the features
        self.assertEqual(ff.observe(sp.W).tobytes(), FMx.FaceFit.observe(ff, sp.W).tobytes())

    def test_fit_without_t_is_facefits_bytes(self):
        import fit_measured as FMx
        import placed_fit as PF
        fa = fa21()
        ff = fa.fitter()
        sp = fa.libs.start_table(LIB).pool()
        kw = target_args(fa, 'L2_0131')
        tg = {f: kw[f + '_mm'] for f in FMx.OBSERVED}
        se = {f: kw[f + '_se_mm'] for f in FMx.OBSERVED}
        ref = FMx.FaceFit().fit(sp.W, tg, se)                 # a plain FaceFit, its own v1 prior
        self.assertEqual(ff.fit(sp.W, tg, se).tobytes(), ref.tobytes())
        self.assertNotEqual(ff.fit(sp.W, tg, se, t_place=sp.t_place).tobytes(), ref.tobytes())
        self.assertEqual(ff.fit(sp.W, tg, se).tobytes(), ref.tobytes())   # the v1 prior is back after it
        bad19 = np.zeros((22, 3))
        bad19[19, 1] = 0.01
        for bad in (np.zeros((21, 3)), np.full((22, 3), np.nan), bad19):
            with self.assertRaises(ValueError):
                ff.fit(sp.W, tg, se, t_place=bad)
        with self.assertRaises(PF.PlacedFitError):
            PF.PlacedFit(None).fit(sp.W, tg, se, t_place=sp.t_place)


@unittest.skipUnless(ok(), ok_why())
class Fit(unittest.TestCase):
    def test_fit_measured_on_a_v21_start(self):
        import fit_measured as FMx
        fa = fa21()
        tab = fa.libs.start_table(LIB)
        for fid in TARGETS:
            sp = tab.pool()
            s, b = server(fa)
            d = Driver(s)
            self.assertNotIn('error', d.one('face.start_from'))
            kw = target_args(fa, fid)
            r = d.one('face.fit_measured', **kw)
            self.assertNotIn('error', r, fid)
            ev = b.live
            W_ind, _ = independent_fit(fa, sp.W, sp.t_place, kw)
            _, Wx = fa.model.face_dict(W_ind, 'x')
            self.assertLessEqual(float(np.abs(ev.W - Wx).max()), 1e-12)
            tg = {f: kw[f + '_mm'] for f in FMx.OBSERVED}
            se = {f: kw[f + '_se_mm'] for f in FMx.OBSERVED}
            _, Wblind = fa.model.face_dict(FMx.FaceFit.fit(fa.fitter(), sp.W, tg, se), 'x')
            self.assertGreater(float(np.abs(ev.W - Wblind).max()), 1e-6)        # not today's T-blind fit
            W1, _ = independent_fit(fa, sp.W, sp.t_place, kw, prior='v1')            # not the v1-prior fit
            _, W1x = fa.model.face_dict(W1, 'x')
            self.assertGreater(float(np.abs(ev.W - W1x).max()), 1e-9)
            self.assertTrue(np.array_equal(ev.t_place, sp.t_place))
            self.assertFalse(ev.t_place[19].any())
            self.assertEqual(ev.version, 'e2_face_start_v21')
            self.assertEqual(ev.state['fit_prior'], {'library': LIB, 'fit_prior_sha256': PSPEC['table'][1]})
            g = ev.state['edit_guard']
            self.assertEqual(g['rule'], 'placed_edit_guard_v1')
            self.assertEqual(g['base'], {'G3_eye_edges_under_0.5x': 0, 'G3_tris_flipped': 0,
                                         'source': 'v2.1 start (absolute)'})
            self.assertEqual((g['numbers']['G1_edges_under_0.25x'], g['numbers']['G3_eye_edges_under_0.5x'],
                              g['numbers']['G3_tris_flipped'], g['numbers']['v1_guards']), (0, 0, 0, 'pass'))
            self.assertEqual(ev.state['placement']['groups_placed'], list(sp.groups_placed))
            self.assertLessEqual(float(np.abs(fa.rest64(ev) - ev.rest.astype(np.float64)).max()), 1e-5)

    def test_fit_then_delta_keeps_t_and_a_fresh_process_rebuilds_it(self):
        fa = fa21()
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from')
        self.assertNotIn('error', d.one('face.fit_measured', **target_args(fa, 'L2_0012')))
        self.assertNotIn('error', d.one('face.adjust_nose_width', delta_mm=1.0))
        live = b.digests()
        T = fa.libs.start_table(LIB).pool().t_place
        self.assertTrue(np.array_equal(b.live.t_place, T))
        dd = d_dir('m1fitrb-')
        self.addCleanup(shutil.rmtree, dd, True)
        child = ('import json, sys\nsys.path.insert(0, sys.argv[1])\nimport m0_common as M\nB = M.B\n'
                 'fa = B.FaceAuthority()\nb = B.BlenderBackend(worker=None, face=fa, template={"kind": "topo", '
                 '"face": "L2_1048", "id": "topo:L2_1048"})\nrb = b.rebuild(open(sys.argv[2]).read())\n'
                 'json.dump(json.loads(json.dumps(rb, default=str)), open(sys.argv[3], "w"))\n')
        inp, outp = os.path.join(dd, 'in.txt'), os.path.join(dd, 'out.json')
        with open(inp, 'w') as f:
            f.write(s.export_text())
        r = subprocess.run([sys.executable, '-I', '-B', '-c', child, os.path.dirname(os.path.abspath(__file__)), inp,
                            outp], capture_output=True, text=True, timeout=600, env=dict(os.environ))
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        with open(outp) as f:
            rb = json.load(f)
        self.assertNotIn('error', rb)
        self.assertEqual(rb['digests'], live)

    def test_fit_on_a_loaded_placed_face_stays_refused(self):
        fa = fa21()
        lf = fa.load(LIB, 'L2_0078')
        with self.assertRaises(B.PlacedFaceRefusal) as cm:
            fa.evaluate({'load': dict(lf.ref), 'start': None, 'fit': {'eye_height_mm': 10.0}, 'mix': {}, 'sum': {}})
        self.assertEqual(str(cm.exception), B.FIT_PLACED_TEXT)


@unittest.skipUnless(ok(), ok_why())
class Guards(unittest.TestCase):
    def test_a_failing_guard_refuses_the_call(self):
        import placed_guard as PG
        fa = fa21()
        real = PG.PlacedGuard.numbers
        for k, v, want in (('G3_tris_flipped', 1, 'G3 1 flipped triangles (its base has 0)'),
                           ('G3_eye_edges_under_0.5x', 1, 'G3 1 eye-region edges'),
                           ('G1_edges_under_0.25x', 2, 'G1 2 edges'), ('G2_blink_pred', 15.0, 'G2 predicted blink 15'),
                           ('v1_guards', 'near_preset', 'v1 guard near_preset')):
            fa._cache.clear()
            s, b = server(fa)
            d = Driver(s)
            d.one('face.start_from')
            key = s.doc.key()

            def bad(self, R, c, k=k, v=v):
                return dict(real(self, R, c), **{k: v})
            with mock.patch.object(PG.PlacedGuard, 'numbers', bad):
                r1 = d.one('face.fit_measured', **target_args(fa, 'L2_0131'))
                r2 = d.one('face.adjust_eye_height', delta_mm=1.0)
            for r in (r1, r2):
                self.assertIn('face: the edited face fails its guards', r.get('error', ''), k)
                self.assertIn(want, r['error'], k)
            self.assertEqual(s.doc.key(), key)
        fa._cache.clear()

    def test_a_loaded_base_with_g3_is_compared_with_itself_unedited(self):
        fa = fa21()
        lf = fa.load(LIB, 'L2_0401')
        base = fa.guard_base('load', lf)
        self.assertEqual((base['G3_eye_edges_under_0.5x'], base['G3_tris_flipped']), (0, 8))
        ev = fa.evaluate({'load': dict(lf.ref), 'start': None, 'fit': None, 'mix': {},
                          'sum': {'face.adjust_nose_width': 0.5}})
        g = ev.state['edit_guard']
        self.assertEqual(g['base'], dict(base))
        self.assertEqual(g['base']['source'], 'unedited base identity_v21/L2_0401')
        self.assertLessEqual(g['numbers']['G3_tris_flipped'], 8)
        self.assertGreater(g['numbers']['G3_tris_flipped'], 0)              # served although G3 > 0

    def test_each_g3_count_is_compared_with_the_same_count_of_its_base(self):
        import placed_guard as PG
        num = {'v1_guards': 'pass', 'near_preset_distance': 1.0, 'G1_edges_under_0.25x': 0, 'G2_blink_pred': 1.0,
               'G3_eye_edges_under_0.5x': 3, 'G3_tris_flipped': 3}
        self.assertEqual(PG.failures(num, {'G3_eye_edges_under_0.5x': 3, 'G3_tris_flipped': 3}), '')
        self.assertEqual(PG.failures(num, {'G3_eye_edges_under_0.5x': 0, 'G3_tris_flipped': 8}),
                         'G3 3 eye-region edges under 0.5x (its base has 0)')
        self.assertEqual(PG.failures(num, {'G3_eye_edges_under_0.5x': 8, 'G3_tris_flipped': 0}),
                         'G3 3 flipped triangles (its base has 0)')

    def test_unplaced_and_unedited_faces_are_not_guarded(self):
        import placed_guard as PG
        fa = fa21()
        fa._cache.clear()
        with mock.patch.object(PG.PlacedGuard, 'numbers', side_effect=AssertionError('guarded')):
            ev = fa.evaluate({'load': None, 'start': {}, 'fit': None, 'mix': {},
                              'sum': {'face.adjust_nose_width': 0.5}})
            self.assertNotIn('edit_guard', ev.state)
            ev = fa.evaluate({'load': dict(fa.load(LIB, 'L2_0078').ref), 'start': None, 'fit': None, 'mix': {},
                              'sum': {}})
            self.assertNotIn('edit_guard', ev.state)
            ev = fa.evaluate({'load': None, 'start': dict(fa.start_ref()), 'fit': None,
                              'mix': {}, 'sum': {}})
            self.assertNotIn('edit_guard', ev.state)
        fa._cache.clear()

    def test_t19_after_an_edit_is_refused(self):
        fa = fa21()
        fa._cache.clear()
        lf = fa.load(LIB, 'L2_0078')
        T = lf.t_place.copy()
        T[19] = [0.0, 0.01, 0.0]
        with mock.patch.object(fa, 'face_of', lambda ref: FL.LoadedFace(lf.ref, lf.state, lf.version, lf.flags,
                                                                         lf.held_back, T, lf.placement, lf.library,
                                                                         lf.offset)):
            with self.assertRaises(FL.FaceLibraryError) as cm:
                fa.evaluate({'load': dict(lf.ref), 'start': None, 'fit': None, 'mix': {},
                             'sum': {'face.adjust_nose_width': 0.5}})
        self.assertIn('the anchor patch 19 moved', str(cm.exception))
        fa._cache.clear()

    def test_the_self_test_names_a_changed_guard_input(self):
        import placed_guard as PG
        d = d_dir('m1guard-')
        self.addCleanup(shutil.rmtree, d, True)
        with mock.patch.dict(os.environ, {PG.EVAL_ENV: d}):
            s, b = server(B.FaceAuthority())
            self.assertTrue([p for p in b.self_test() if 'eval rigs: 0 files' in p])
        # R1-LF: the guard's presets input is preset_coeffs.json (no PR states, no presets_meta); the label-free
        # guard's numbers and records equal the old one's: scene_server/tests/r1lf_equivalence.py
        with mock.patch.object(PG, 'PRESETS', (PG.PRESETS[0], '0' * 64)):
            s, b = server(B.FaceAuthority())
            self.assertTrue([p for p in b.self_test() if 'preset_coeffs.json is not the pinned' in p],
                            'the self test did not name the preset_coeffs.json pin')
        with mock.patch.object(PG, 'MESH_GUARD_SHA256', '0' * 64):
            s, b = server(B.FaceAuthority())
            self.assertTrue([p for p in b.self_test() if 'mesh_guard_v21.py is not the reviewed' in p])
        s, b = server(B.FaceAuthority())
        self.assertEqual(b.self_test(), [])

    def test_a_guard_input_changed_after_the_self_test_refuses_the_edit(self):
        """The change-1 review NOTE-1 (mutant Y5): the self test passed, then CHARGEN_WP4_EVAL names a folder with a
        changed rig; the guard checks its pins when it opens, so the edited face is refused (FaceLibraryError), on
        the authority and through the server, and the document is unchanged."""
        import placed_guard as PG
        src = os.environ.get(PG.EVAL_ENV) or PG.EVAL_DIR
        d = d_dir('m1evalc-')
        self.addCleanup(shutil.rmtree, d, True)
        for f in PG.EVAL_PINS:
            shutil.copy(os.path.join(src, f), os.path.join(d, f))
        f0 = sorted(PG.EVAL_PINS)[0]
        with open(os.path.join(d, f0), 'ab') as f:
            f.write(b'\0')
        fa = B.FaceAuthority()                                 # a fresh authority: its guard has not opened
        s, b = server(fa)
        self.assertEqual(b.self_test(), [])
        fs = {'load': None, 'start': dict({}, **fa.start_ref()), 'fit': None, 'mix': {},
              'sum': {'face.adjust_nose_width': 0.5}}
        with mock.patch.dict(os.environ, {PG.EVAL_ENV: d}):
            with self.assertRaises(FL.FaceLibraryError) as cm:
                fa.evaluate(fs)
            self.assertIn(f'eval rig {f0} is not the pinned', str(cm.exception))
            d_ = Driver(s)
            d_.one('face.start_from')
            key = s.doc.key()
            r = d_.one('face.adjust_nose_width', delta_mm=0.5)
            self.assertIn(f'eval rig {f0} is not the pinned', r.get('error', ''))
            self.assertEqual(s.doc.key(), key)
        self.assertIn('edit_guard', fa.evaluate(fs).state)     # the pinned folder again: the edit is served

    def test_the_guard_pins_are_the_start_tables(self):
        import placed_guard as PG
        import start_table_v21 as ST
        tab = fa21().libs.start_table(LIB)
        self.assertEqual(tab.doc['inputs']['eval_rigs'], PG.EVAL_PINS)
        # R1-LF: the guard no longer reads presets_meta (the start table's builder still pins it); its presets pin is
        # facelib's preset_coeffs.json, and its numbers equal those of the guard the start table was built with
        # (main 9dfcdaf's, from the PR states): scene_server/tests/r1lf_equivalence.py
        self.assertEqual((PG.MESH_GUARD_SHA256, PG.G2_MAX, PG.NEAR_MIN),
                         (ST.MESH_GUARD_SHA256, ST.G2_MAX, ST.NEAR_MIN))
        self.assertEqual(PG.PRESETS, FL._PRESETS_V1[1:])
        self.assertEqual(tab.doc['inputs']['presets'], PG.PRESETS[1])  # the guard's geometry input is the table's
        self.assertFalse(hasattr(PG, 'PRESETS_META'))

    def test_weights_only_readers_refuse_edit_guard(self):
        import e2lib as E
        fa = fa21()
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from')
        d.one('face.adjust_nose_width', delta_mm=0.5)
        st = b.live.state
        self.assertIn('edit_guard', st)
        for state in (st, {'version': 'e2_face_edit_v1', 'id': 'x', 'edit_guard': st['edit_guard']}):
            with self.assertRaises(E.PlacedStateError) as cm:
                E.check_weights_only(state)
        self.assertIn('edit_guard', str(cm.exception))


@unittest.skipUnless(ok(), ok_why())
class FitReply(unittest.TestCase):
    """Change 1b (rulings note 5): face.fit_measured's reply, recomputed here from the served faces before and after
    the call (b.live), with features read here off their full rests."""
    NH = 24049
    KEYS = {'ok', 'moved_mm_p95', 'quality', 'cleared_deltas', 'text'}

    def feats(self, fa, ev):
        """(13 features in OBSERVED order, full rest cm) of a served face: Model.rest(W) + Dtr @ T (T None: none)."""
        ff = fa.fitter()
        Fi, M = ff.Fi, ff.Fi.M
        V = M.rest(ev.W)
        if ev.t_place is not None:
            V = V + np.asarray(M.Dtr, np.float64) @ ev.t_place
        f = Fi.Fe.of_mesh(V)[ff._kn]
        P = V[ff._sub] * 10.0
        A, Bb = P[:ff._na], P[ff._na:ff._na + ff._nb]
        ca, cb = A.mean(0), Bb.mean(0)
        yc = 0.5 * (ca[1] + cb[1])
        return np.r_[f, [ca[0] - cb[0], P[-2, 1] - yc, yc - P[-1, 1]]], V

    def expected(self, fa, pre, post, kw):
        """(moved p95 mm, {feature: (before, after)}) of the call that took the face from pre to post."""
        import fit_measured as FMx
        y0, V0 = self.feats(fa, pre)
        y1, V1 = self.feats(fa, post)
        p95 = float(np.percentile(10 * np.linalg.norm((V1 - V0)[:self.NH], axis=1), 95))
        q = {}
        for i, f in enumerate(FMx.OBSERVED):
            if kw.get(f + '_mm') is None:
                continue
            se = float(kw.get(f + '_se_mm') or 1.0)
            q[f] = ((y0[i] - kw[f + '_mm']) / se, (y1[i] - kw[f + '_mm']) / se)
        return p95, q

    def assert_report(self, got, p95, q, cleared):
        self.assertEqual(set(got), self.KEYS)
        self.assertIs(got['ok'], True)
        self.assertEqual(got['cleared_deltas'], cleared)
        self.assertIsInstance(got['cleared_deltas'], int)
        self.assertLessEqual(abs(got['moved_mm_p95'] - p95), 0.005 + 1e-6)
        self.assertEqual(list(got['quality']), list(q))                 # the targeted features, OBSERVED order
        nums = [got['moved_mm_p95']]
        for f, (b0, a0) in q.items():
            self.assertEqual(set(got['quality'][f]), {'before', 'after'})
            self.assertLessEqual(abs(got['quality'][f]['before'] - b0), 0.005 + 1e-6, f)
            self.assertLessEqual(abs(got['quality'][f]['after'] - a0), 0.005 + 1e-6, f)
            nums += [got['quality'][f]['before'], got['quality'][f]['after']]
        for v in nums:                                                  # 2 decimals, pinned; never -0.0
            self.assertIsInstance(v, float)
            self.assertEqual(v, round(v, 2))
            self.assertLessEqual(len(repr(v).split('.')[1]), 2, repr(v))
            self.assertFalse(repr(v).startswith('-0.0') and v == 0, repr(v))
        want = (f'face.fit_measured: the head moved {got["moved_mm_p95"]:.2f} mm (p95) from the face before this call; '
                f'cleared {cleared} face deltas; residual (face - target) / se, before -> after: '
                + ', '.join(f'{f} {v["before"]:+.2f} -> {v["after"]:+.2f}' for f, v in got['quality'].items()))
        self.assertEqual(got['text'], want)

    def call(self, s, b, name, **kw):
        """(the served face before, the reply, the served face after, the canonical fit arguments)."""
        pre = b.live
        r = Driver(s).one(name, **kw)
        return pre, r, b.live, (b.face.canonical(s.doc, b.gen) or {}).get('fit')

    def check_call(self, fa, s, b, kw, cleared=0):
        pre, r, post, ckw = self.call(s, b, 'face.fit_measured', **kw)
        self.assertNotIn('error', r)
        p95, q = self.expected(fa, pre, post, ckw)
        self.assert_report(r['ok'], p95, q, cleared)
        return pre, r['ok'], post, ckw

    def test_the_reply_of_a_fit_on_a_v21_start(self):
        fa = fa21()
        for fid in TARGETS:
            s, b = server(fa)
            Driver(s).one('face.start_from')
            pre, rep, post, _ = self.check_call(fa, s, b, target_args(fa, fid))
            self.assertIsNotNone(pre.t_place)
            self.assertGreater(rep['moved_mm_p95'], 0.1, fid)
            q = rep['quality'].values()
            rms = [float(np.sqrt(np.mean([v[k] ** 2 for v in q]))) for k in ('before', 'after')]
            self.assertLess(rms[1], rms[0], fid)                         # an exact target: the fit gets closer

    def test_a_fit_to_the_start_s_own_features_moves_nothing(self):
        import fit_measured as FMx
        fa = fa21()
        sp = fa.libs.start_table(LIB).pool()
        y = fa.fitter().observe_placed(sp.W, sp.t_place)
        kw = {}
        for f, v in zip(FMx.OBSERVED, y):
            kw[f + '_mm'], kw[f + '_se_mm'] = float(v), 1.0
        s, b = server(fa)
        Driver(s).one('face.start_from')
        _, rep, _, _ = self.check_call(fa, s, b, kw)
        self.assertLessEqual(rep['moved_mm_p95'], 0.01)
        for f, v in rep['quality'].items():
            self.assertLessEqual(abs(v['before']), 0.01, f)
            self.assertLessEqual(abs(v['after']), 0.01, f)

    def test_fit_a_then_a_plus_half_a_mm(self):
        """Note 5: the second fit's before and moved are against the face the first fit made, not the start."""
        fa = fa21()
        s, b = server(fa)
        Driver(s).one('face.start_from')
        start = b.live
        kw = target_args(fa, 'L2_0131')
        self.check_call(fa, s, b, kw)
        kw2 = {k: (v + 0.5 if not k.endswith('_se_mm') else v) for k, v in kw.items()}
        pre, rep, post, ckw = self.check_call(fa, s, b, kw2)
        self.assertNotEqual(pre.key, start.key)
        p_start, q_start = self.expected(fa, start, post, ckw)
        self.assertGreater(abs(rep['moved_mm_p95'] - p_start), 0.05)
        self.assertGreater(max(abs(rep['quality'][f]['before'] - q_start[f][0]) for f in q_start), 0.05)

    def test_fit_a_then_fit_b(self):
        fa = fa21()
        s, b = server(fa)
        Driver(s).one('face.start_from')
        start = b.live
        self.check_call(fa, s, b, target_args(fa, 'L2_0131'))
        pre, rep, post, ckw = self.check_call(fa, s, b, target_args(fa, 'L2_0002'))
        p_start, _ = self.expected(fa, start, post, ckw)
        self.assertGreater(abs(rep['moved_mm_p95'] - p_start), 0.05)

    def test_deltas_then_a_fit(self):
        """The face before the call carries the deltas; the fit clears them: cleared_deltas counts the delta calls
        (3, one feature adjusted twice), not the features (2)."""
        fa = fa21()
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from')
        start = b.live
        self.assertNotIn('error', d.one('face.adjust_nose_width', delta_mm=1.5))
        self.assertNotIn('error', d.one('face.adjust_eye_height', delta_mm=-1.0))
        self.assertNotIn('error', d.one('face.adjust_nose_width', delta_mm=0.5))
        self.assertEqual((len(s.doc.face_ops), len(s.doc.face_sum)), (3, 2))
        pre, rep, post, ckw = self.check_call(fa, s, b, target_args(fa, 'L2_0012'), cleared=3)
        self.assertNotEqual(pre.key, start.key)
        _, q_start = self.expected(fa, start, post, ckw)
        self.assertGreater(max(abs(rep['quality'][f]['before'] - q_start[f][0]) for f in q_start), 0.01)
        self.assertFalse(s.doc.face_ops)

    def test_fit_a_a_delta_undo_then_fit_b_is_against_the_document_s_face(self):
        """The review of round 2, SHOULD-1: after doc.undo the live face is stale (undo is not a primitive), so the
        face before fit B is the DOCUMENT's (fit A), read from the document before the call."""
        fa = fa21()
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from')
        self.check_call(fa, s, b, target_args(fa, 'L2_0131'))
        after_a = b.live
        self.assertNotIn('error', d.one('face.adjust_nose_width', delta_mm=1.5))
        self.assertNotIn('error', d.one('doc.undo', cells=1))
        pre = fa.evaluate(b.face.canonical(s.doc, b.gen))              # the document's face: fit A again
        self.assertEqual(pre.key, after_a.key)
        self.assertNotEqual(b.live.key, pre.key)                         # the live face is the undone delta's
        r = d.one('face.fit_measured', **target_args(fa, 'L2_0002'))
        self.assertNotIn('error', r)
        ckw = b.face.canonical(s.doc, b.gen)['fit']
        p95, q = self.expected(fa, pre, b.live, ckw)
        self.assert_report(r['ok'], p95, q, 0)

    def test_a_v1_start_s_mixes_are_in_both_faces(self):
        fa = B.FaceAuthority(v1_starts=True, unplaced_mix=True)          # v1 mixes: refused by default
        kw = target_args(fa21(), 'L2_0012')
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from')
        self.check_call(fa, s, b, kw)
        self.assertNotIn('error', d.one('face.mix_region', region='nose', preset=fa.presets()[3], share=0.4))
        self.assertNotIn('error', d.one('face.adjust_nose_width', delta_mm=1.0))
        pre, rep, post, ckw = self.check_call(fa, s, b, kw, cleared=1)
        self.assertTrue(s.doc.face_mix)                                    # the mix stays on top of the fit
        fs = b.face.canonical(s.doc, b.gen)
        bare = fa.evaluate(dict(fs, mix={}))
        _, q_bare = self.expected(fa, pre, bare, ckw)
        self.assertGreater(max(abs(rep['quality'][f]['after'] - q_bare[f][1]) for f in q_bare), 0.01)

    def test_a_partial_target_set_and_a_missing_se_at_the_authority(self):
        """The authority's report (the API takes all 13 targets or the 10 named ones, so a partial set reaches only
        weights() and fit_report): the targeted features only, in OBSERVED order; a missing se is 1.0 mm, in the fit
        and the report alike. No iris target: the fit holds the iris at the start's values and the report says so
        (m1_fit_iris_test)."""
        fa = fa21()
        full = target_args(fa, 'L2_0016')
        kw = {'eye_spacing_mm': full['eye_spacing_mm'], 'jaw_width_mm': full['jaw_width_mm'],
              'jaw_width_se_mm': full['jaw_width_se_mm'], 'nose_length_mm': full['nose_length_mm']}
        fs0 = {'load': None, 'start': dict({}, **fa.start_ref()), 'fit': None, 'mix': {},
               'sum': {}}
        pre, post = fa.evaluate(fs0), fa.evaluate(dict(fs0, fit=kw))
        rep = fa.fit_report(pre, post, kw, 0)
        p95, q = self.expected(fa, pre, post, kw)
        self.assertEqual(rep.pop(B.IRIS_KEY), B.IRIS_HELD)
        self.assert_report(rep, p95, q, 0)
        self.assertEqual(list(rep['quality']), ['jaw_width', 'nose_length', 'eye_spacing'])
        one = fa.evaluate(dict(fs0, fit=dict(kw, eye_spacing_se_mm=1.0, nose_length_se_mm=1.0)))
        self.assertEqual(post.W.tobytes(), one.W.tobytes())

    def test_only_a_served_fit_s_reply_changes_and_nothing_leaks(self):
        import placed_guard as PG
        fa = fa21()
        kw = target_args(fa, 'L2_0131')
        s, b = server(fa)
        d = Driver(s)
        out, _ = d.cell([('face.start_from', {}), ('face.fit_measured', kw),
                         ('face.adjust_nose_width', {'delta_mm': 0.5})])
        self.assertIsNone(out[0]['ok'])
        self.assertEqual(set(out[1]['ok']), self.KEYS)
        self.assertIsNone(out[2]['ok'])
        key = s.doc.key()

        def refuse(self_, rest32, coeffs, base):
            raise PG.PlacedGuardRefusal('the edited face fails its guards (patched)')
        with mock.patch.object(PG.PlacedGuard, 'check', refuse):
            r = d.one('face.fit_measured', **dict(kw, jaw_width_mm=kw['jaw_width_mm'] + 1.0))
        self.assertIn('fails its guards', r.get('error', ''))
        self.assertNotIn('ok', r)
        self.assertEqual(s.doc.key(), key)
        self.assertIsNone(d.one('face.adjust_nose_width', delta_mm=0.25)['ok'])
        self.assertIsNone(b._reply)

    def test_the_reply_is_deterministic_across_servers(self):
        fa = fa21()
        kw = target_args(fa, 'L2_0002')
        got = []
        for fa_ in (fa, B.FaceAuthority()):
            s, b = server(fa_)
            d = Driver(s)
            d.one('face.start_from')
            got.append(d.one('face.fit_measured', **kw)['ok'])
        self.assertEqual(got[0], got[1])

if __name__ == '__main__':
    unittest.main(verbosity=2)
