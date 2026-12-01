"""Placed edits, change 2: face.mix_region on placed faces (v2.1 starts, v2.1 and v2 loads) by the region-relative rule
(rulings Q1 rel, Q2 neck keeps T, Q4 guards), still behind api.json's tier1 refusal. WP1, 13 Nov 2026; the review of
change 2, round 1 (R1-1 to R1-13), 14 Nov 2026. Plain Python with the real libraries (D:).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_placed_mix_test.py

  Gate      a default FaceAuthority refuses a mix on every placed face with api.json's text (direct and through the
            server, the document unchanged); so does BlenderBackend's own authority (no face=: Episode's and
            episode.py main's), and Episode's face defaults to None; an authority made with placed_mix=True serves it
            and flags every result (state, record) with the exporter's text stamp; its backend's self_test() names it,
            so an Episode refuses to start on it; placed_mix is read-only; unplaced faces (a v1 load, the registered v1
            start) mix as before, at equal bytes, with no mix_placement and no flag
  Rule      each mixed group's anchor (WP4's group_anchor) equals the base's within 1e-9 cm, for every region but the
            neck, on a start and on loads, with one region and with several (a start, a load: every group's delta,
            anchor and T', and rest64); the delta equals an independent region_delta (states built here from W and
            T, not by the backend) within 1e-12 cm; T' = T + delta on the group's patches only; the neck keeps T
            (kept, T19 = 0) while its weights change, flagged and guarded, on a start and a load; a delta on the
            anchor patch is refused; share 0 gives a zero delta, flagged; regions mixed together get their own
            single-region deltas; the summed deltas after a mix keep T' and the flag, and an adjust moves a mixed
            face's feature by what it moves the unmixed face's; after a fit the base is the fitted face; a mix whose
            unplaced state copies a preset (nearest preset < 0.25) is refused although its placed coefficients pass
            (WP4's rule: v1's state first)
  Records   state['mix_placement'] {rule, delta_cm, kept, base_t_place_sha256}; t_place_sha256 and record()['t_place']
            are T''s digest; rest64 within 1e-5 cm of rest32; the guards (and v1's on the unplaced state)
            run on a mixed face and a failing one is refused with the document unchanged; e2lib's weights-only readers
            refuse mix_placement and say how T' is made; the flag reaches digests()['face'], a rebuild's digests and a
            render's shot record; a placed_mix authority's digests keep the exporter's not_for_training key after an
            undo, a reset, share 0 and a new start; the exporter refuses a record that holds a placed mix's digests or
            its face record alone, and accepts the same record from a default authority's unmixed start
  Replay    the server's replay of a mixed start and a mixed load reaches the live state, flagged; a fresh process
            with placed_mix rebuilds the export to the live digests (the flag and the key in them); a fresh default
            one refuses it
  MixIsDerived  (the design's test) through the server, on a start and a load: mix, a second mix, reset_region,
            doc.undo, a double reset, a re-mix and its undo, each evaluated fresh (the cache cleared): T', key, W,
            flags and state equal the face of the same document reached another way, and every mixed face passes the
            group checks against T built here
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m0_common import B, Driver, FakeWorker, data_ok  # noqa: E402  (BLAS env first)
import importlib.util  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402

import server as S  # noqa: E402
import m1_placed_fit_test as PF  # noqa: E402  (change 1b's reply recompute)

FL = B.FL
LIB = 'identity_v21'
TEST_TMP_DEFAULT = '/data/chargen_data/agent_tmp/wp1/test_tmp'
LOADS = (('identity_v21', 'L2_0078'), ('identity_v2', 'L2_0306'))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPORTER = os.path.join(ROOT, 'design', 'primitives', 'dataengine', 'exporter.py')
_TSPEC = FL.LIBRARIES[LIB].get('start') or {}
_TABLE = os.path.join(os.environ.get(_TSPEC.get('env', '')) or _TSPEC.get('dir', ''), (_TSPEC.get('table') or ('',))[0])
SKIP = (f'needs the MetaHuman library, the face-control data and the v2.1 start table: '
        f'{B.MH_LIB}/face_model_presets.npz, {B.E2_OUT}/controls_anchored.npz or {_TABLE} is missing (set '
        f'$CHARGEN_MH_LIB, $CHARGEN_E2_OUT and ${_TSPEC.get("env")}; build the table with scene_server/start_table_v21.py build)')   # what ok() checks
FLAG_TEXT = 'placed mix (placed edits change 2, behind api.json tier1): TEST ONLY, never export to training'
NEAR_TEXT = 'face: the edited face fails its guards (v1 guard near_preset); the call changed nothing'
TPL = {'kind': 'topo', 'face': 'L2_1048', 'id': 'topo:L2_1048'}
_FA = {}


def ok():
    spec = FL.LIBRARIES[LIB].get('start') or {}
    t = os.path.join(os.environ.get(spec.get('env', '')) or spec.get('dir', ''), (spec.get('table') or ('',))[0])
    return data_ok() and os.path.isfile(t)


def fa_mix():
    if 'mix' not in _FA:
        _FA['mix'] = B.FaceAuthority(placed_mix=True)
    return _FA['mix']


def fa_default():
    if 'default' not in _FA:
        _FA['default'] = B.FaceAuthority()
    return _FA['default']


def exporter():
    """design/primitives/dataengine/exporter.py (stdlib only), loaded by its path."""
    if 'exporter' not in _FA:
        spec = importlib.util.spec_from_file_location('m1mix_exporter', EXPORTER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _FA['exporter'] = mod
    return _FA['exporter']


def server(fa, mode='agent', worker=None):
    b = B.BlenderBackend(worker=worker, face=fa, mode=mode, template=dict(TPL))
    s = S.Server(b, budget=24)
    b.bind(s)
    return s, b


def d_dir(prefix):
    base = os.path.realpath(os.environ.get('CHARGEN_TEST_TMP') or TEST_TMP_DEFAULT)
    if not base.startswith('/data/'):
        raise RuntimeError(f'CHARGEN_TEST_TMP must be a folder on D:, not {base}')
    os.makedirs(base, mode=0o700, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=base)


def start_fs(fa, mix=None, fit=None, sums=None):
    return {'load': None, 'start': dict(fa.start_ref()), 'fit': fit, 'mix': mix or {},
            'sum': sums or {}}


def load_fs(fa, lib, fid, mix=None, sums=None):
    return {'load': dict(fa.load(lib, fid).ref), 'start': None, 'fit': None, 'mix': mix or {}, 'sum': sums or {}}


def mix_of(region, preset, share):
    return {region: {'preset': preset, 'share': share}}


class Indep:
    """An independent placed state: face_dict's coefficients of W with T added to each patch's translation entries
    (the design rehearsal's construction, not the backend's start_state / placed_state), and WP4's anchor."""

    def __init__(self, fa, lib):
        self.fa, self.V2 = fa, FL._v2()
        self.presets, self.table, self.blocks = fa.libs.library(lib).verifier()

    def coeffs(self, W, T):
        st, _ = self.fa.model.face_dict(np.asarray(W, np.float64), 'x')
        v = [float(x) for x in st['coeffs']]
        for p in range(22):
            for i in range(3):
                if T[p, i] != 0.0:
                    s0 = self.blocks[p][0]
                    v[s0 + self.V2.TRANS_AT + i] = v[s0 + self.V2.TRANS_AT + i] + float(T[p, i])
        return v, st['patch_weights']

    def anchor(self, v, pw, key):
        return np.array(self.V2.group_anchor(self.table, FL.group_patches(key), v, self.blocks, pw[key]))

    def delta(self, Wb, Wm, T, key):
        vb, pwb = self.coeffs(Wb, T)
        vm, pwm = self.coeffs(Wm, T)
        return self.anchor(vb, pwb, key) - self.anchor(vm, pwm, key)


def group_key(region):
    import e2lib as E
    return E.GKEYS[E.GROUPS.index(B.REGION_PATCHES[region])]


def check_groups(tc, fa, ev, fs, Wb, T, lib):
    """Every mixed group of a placed face, with one region mixed or several: its delta
    equals an independent region_delta (1e-12 cm) and its anchor in the served coefficients equals the base's (1e-9
    cm); T' = T plus each group's delta on its own patches and T elsewhere (1e-15 cm); T'[19] = 0; rest64 within
    1e-5 cm of the served rest32; the neck is kept with no delta; the face is flagged and guarded."""
    import e2lib as E
    ind = Indep(fa, lib)
    _, Wm, _ = fa.weight_parts(fs)
    mp = ev.state['mix_placement']
    regions = [r for r in B.REGION_PATCHES if (fs.get('mix') or {}).get(r)]
    keys = [group_key(r) for r in regions if r != 'neck']
    tc.assertEqual(list(mp['delta_cm']), sorted(keys, key=E.GKEYS.index))
    tc.assertEqual(mp['kept'], ['19'] if 'neck' in regions else [])
    vb, pwb = ind.coeffs(Wb, T)
    want = np.array(T, np.float64, copy=True)
    for key in keys:
        dl = np.array(mp['delta_cm'][key])
        tc.assertLess(np.abs(dl - ind.delta(Wb, Wm, T, key)).max(), 1e-12, key)
        a0 = ind.anchor(vb, pwb, key)
        a1 = ind.anchor(ev.state['coeffs'], ev.state['patch_weights'], key)
        tc.assertLess(np.abs(a1 - a0).max(), 1e-9, key)
        for p in FL.group_patches(key):
            want[p] = want[p] + dl
    tc.assertLess(np.abs(ev.t_place - want).max(), 1e-15)
    tc.assertFalse(ev.t_place[19].any())
    tc.assertLess(float(np.abs(fa.rest64(ev) - ev.rest.astype(np.float64)).max()), 1e-5)
    tc.assertIn(B.PLACED_MIX_FLAG, ev.flags)
    tc.assertIn('edit_guard', ev.state)


@unittest.skipUnless(ok(), SKIP)
class Gate(unittest.TestCase):
    def test_the_default_authority_refuses_every_placed_mix(self):
        fa = fa_default()
        P = fa.presets()[0]
        cases = [start_fs(fa, mix=mix_of('nose', P, 0.3))]
        cases += [load_fs(fa, lib, fid, mix=mix_of('nose', P, 0.3)) for lib, fid in LOADS]
        for fs in cases:
            with self.assertRaises(B.PlacedFaceRefusal) as cm:
                fa.evaluate(fs)
            self.assertEqual(str(cm.exception), B.mix_refusal_text())
        self.assertFalse(fa.placed_mix)
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from',)
        k0 = s.doc.key()
        self.assertEqual(d.one('face.mix_region', region='nose', preset=P, share=0.3).get('error'),
                         B.mix_refusal_text())
        self.assertEqual(s.doc.key(), k0)
        s, b = server(fa, mode='generator')
        b.load_face('L2_0078', LIB)
        k0 = b.live.key
        self.assertEqual(Driver(s).one('face.mix_region', region='eyes', preset=P, share=0.3).get('error'),
                         B.mix_refusal_text())
        self.assertEqual(b.update_face().key, k0)

    def test_the_backend_s_own_authority_never_serves_a_placed_mix(self):
        """Review of change 2, R1-1 (mutant mu-17): production builds Episode(...) without face= (episode.py main),
        Episode passes face=None on, and BlenderBackend then makes its own authority, a default one: a mix on a v2.1
        start and on a v2.1 load is refused with api.json's text, the document unchanged."""
        import episode as EP
        self.assertIsNone(inspect.signature(EP.Episode).parameters['face'].default)
        self.assertNotIn('face=', inspect.getsource(EP.main))
        P = fa_default().presets()[0]
        b = B.BlenderBackend(worker=None, template=dict(TPL))
        self.assertFalse(b.face.placed_mix)
        s = S.Server(b, budget=24)
        b.bind(s)
        d = Driver(s)
        self.assertNotIn('error', d.one('face.start_from',))
        k0 = s.doc.key()
        self.assertEqual(d.one('face.mix_region', region='nose', preset=P, share=0.3).get('error'),
                         B.mix_refusal_text())
        self.assertEqual(s.doc.key(), k0)
        b = B.BlenderBackend(worker=None, face=b.face, mode='generator', template=dict(TPL))
        s = S.Server(b, budget=24)
        b.bind(s)
        b.load_face('L2_0078', LIB)
        k0, key0 = b.live.key, s.doc.key()
        self.assertEqual(Driver(s).one('face.mix_region', region='eyes', preset=P, share=0.3).get('error'),
                         B.mix_refusal_text())
        self.assertEqual((b.update_face().key, s.doc.key()), (k0, key0))

    def test_the_self_test_names_a_placed_mix_authority(self):
        """Review of change 2, R1-1: Episode serves only a backend whose self_test() is []."""
        s, b = server(fa_mix())
        self.assertEqual(b.self_test(), [B.PLACED_MIX_SELF_TEST])
        s, b = server(fa_default())
        self.assertEqual(b.self_test(), [])

    def test_an_episode_refuses_a_placed_mix_authority(self):
        """Review of change 2, R1-1: Episode(face=FaceAuthority(placed_mix=True)) refuses to start, and closes its
        worker (a fake one here: no Blender)."""
        import episode as EP
        made = []

        def start(cls, *a, **k):
            made.append(FakeWorker())
            return made[-1]
        with mock.patch.object(B.WorkerClient, 'start', classmethod(start)):
            with self.assertRaises(RuntimeError) as cm:
                EP.Episode('topo:L2_1048', face=fa_mix())
        self.assertIn('the backend failed its self-test (1 problems)', str(cm.exception))
        self.assertIn(B.PLACED_MIX_SELF_TEST, str(cm.exception))
        self.assertEqual(len(made), 1)
        self.assertTrue(made[0].closed)

    def test_placed_mix_is_read_only(self):
        """Review of change 2, R1-12: the gate in weight_parts runs after evaluate's cache lookup, so an authority
        switched off after it served a placed mix would serve it again from the cache. It cannot be switched. Fresh
        authorities here, so code where it can be switched does not switch the shared ones the other tests use."""
        for made in (True, False):
            fa = B.FaceAuthority(placed_mix=made)
            with self.assertRaises(AttributeError):
                fa.placed_mix = not made
            self.assertIs(fa.placed_mix, made)

    def test_a_placed_mix_is_served_and_flagged(self):
        fa = fa_mix()
        X = exporter()
        self.assertEqual(B.PLACED_MIX_FLAG, FLAG_TEXT)                         # review R1-2 (mutant mu-15)
        self.assertEqual((B.NOT_FOR_TRAINING_KEY, B.NOT_FOR_TRAINING_TEXT), (X.STAMP_KEY, X.STAMP_TEXT))
        self.assertIn(X.STAMP_TEXT, B.PLACED_MIX_FLAG)
        self.assertTrue(X.has_stamp({'flags': [B.PLACED_MIX_FLAG]}))
        P = fa.presets()[2]
        for fs in [start_fs(fa, mix=mix_of('nose', P, 0.5))] + [load_fs(fa, lib, fid, mix=mix_of('nose', P, 0.5))
                                                                for lib, fid in LOADS]:
            ev = fa.evaluate(fs)
            self.assertIn(B.PLACED_MIX_FLAG, ev.flags)
            self.assertIn(B.PLACED_MIX_FLAG, ev.record()['flags'])
            self.assertEqual(ev.state['mix_placement']['rule'], B.PLACED_MIX_RULE)
            self.assertIn('edit_guard', ev.state)
        ev = fa.evaluate(load_fs(fa, 'identity_v2', 'L2_0306', mix=mix_of('nose', P, 0.5)))
        self.assertIn(FL.V2_FLAG, ev.flags)                                    # the library's flags stay
        ev = fa.evaluate(start_fs(fa, sums={'face.adjust_nose_width': 0.5}))  # no mix: no flag, no block
        self.assertNotIn(B.PLACED_MIX_FLAG, ev.flags)
        self.assertNotIn('mix_placement', ev.state)

    def test_unplaced_mixes_are_unchanged(self):
        """placed_mix changes nothing on unplaced faces (a default authority refuses their mixes since R2 ruling (f),
        so both authorities here serve them: unplaced_mix, the v1 machinery's test flag; m1_p1_face_test checks the
        refusal)."""
        fa1 = B.FaceAuthority(v1_starts=True, unplaced_mix=True)
        fa1m = B.FaceAuthority(v1_starts=True, placed_mix=True, unplaced_mix=True)
        P = fa1.presets()[5]
        lf = fa1.load('identity_v1', 'L2_0078')
        for fs in ({'load': None, 'start': {}, 'fit': None, 'mix': mix_of('mouth', P, 0.4),
                    'sum': {'face.adjust_nose_width': 0.5}},
                   {'load': dict(lf.ref), 'start': None, 'fit': None, 'mix': mix_of('eyes', P, 0.7), 'sum': {}}):
            a, b = fa1.evaluate(fs), fa1m.evaluate(fs)
            self.assertEqual(a.rest.tobytes(), b.rest.tobytes())
            self.assertEqual(a.W.tobytes(), b.W.tobytes())
            self.assertEqual(json.dumps(a.state, sort_keys=True), json.dumps(b.state, sort_keys=True))
            self.assertEqual(a.flags, b.flags)
            self.assertNotIn('mix_placement', b.state)
            self.assertNotIn(B.PLACED_MIX_FLAG, b.flags)
            self.assertIsNone(b.t_place)


@unittest.skipUnless(ok(), SKIP)
class Rule(unittest.TestCase):
    def check_mixed(self, fa, fs, region, Wb, T, lib):
        """The mixed face's group anchor = the base's; delta = an independent region_delta; T' = T + delta on the
        group only. Returns the evaluation."""
        ev = fa.evaluate(fs)
        key = group_key(region)
        ind = Indep(fa, lib)
        _, Wm, _ = fa.weight_parts(fs)
        mp = ev.state['mix_placement']
        self.assertEqual(list(mp['delta_cm']), [key], region)
        dl = np.array(mp['delta_cm'][key])
        self.assertLess(np.abs(dl - ind.delta(Wb, Wm, T, key)).max(), 1e-12, region)
        vb, pwb = ind.coeffs(Wb, T)
        a0 = ind.anchor(vb, pwb, key)
        a1 = ind.anchor(ev.state['coeffs'], ev.state['patch_weights'], key)
        self.assertLess(np.abs(a1 - a0).max(), 1e-9, region)
        pats = set(FL.group_patches(key))
        for p in range(22):
            want = T[p] + dl if p in pats else T[p]
            self.assertLess(np.abs(ev.t_place[p] - want).max(), 1e-15, (region, p))
        self.assertFalse(ev.t_place[19].any())
        return ev

    def test_every_region_but_the_neck_keeps_its_anchor_on_a_start(self):
        fa = fa_mix()
        pool = fa.start_pool(start_fs(fa)['start'])
        names = fa.presets()
        moved = []
        for i, region in enumerate(r for r in B.REGION_PATCHES if r != 'neck'):
            fs = start_fs(fa, mix=mix_of(region, names[(3 * i) % len(names)], 0.6))
            ev = self.check_mixed(fa, fs, region, pool.W, pool.t_place, LIB)
            moved.append(10 * float(np.linalg.norm(ev.state['mix_placement']['delta_cm'][group_key(region)])))
        self.assertGreater(max(moved), 0.5)                                    # the rule moves groups, not a no-op

    def test_loads_keep_the_anchor(self):
        fa = fa_mix()
        P = fa.presets()[0]                    # [7] and [2] on the eyes fail G3 on these loads (the guards refuse)
        for lib, fid in LOADS:
            lf = fa.load(lib, fid)
            for region in ('eyes', 'mouth', 'jaw_sides'):
                fs = load_fs(fa, lib, fid, mix=mix_of(region, P, 0.8))
                ev = self.check_mixed(fa, fs, region, fa.library_weights(lf), lf.t_place, lib)
                self.assertEqual(ev.state['version'],
                                 'e2_face_edit_v21' if lib == 'identity_v21' else 'e2_face_edit_v2')
                self.assertEqual(ev.state['edit_guard']['base']['source'], f'unedited base {lib}/{fid}')

    def test_the_neck_keeps_its_t(self):
        """The neck-only mix: no group gets a delta and T' equals T byte for byte, so the flag and the
        guards are the only marks of the placed mix; both are checked on a start and a load (review R1-3: mutants X1,
        X2, DF3)."""
        fa = fa_mix()
        pool = fa.start_pool(start_fs(fa)['start'])
        ev = fa.evaluate(start_fs(fa, mix=mix_of('neck', fa.presets()[4], 1.0)))
        mp = ev.state['mix_placement']
        self.assertEqual((mp['delta_cm'], mp['kept']), ({}, ['19']))
        self.assertEqual(ev.t_place.tobytes(), np.asarray(pool.t_place, np.float64).tobytes())
        self.assertFalse(ev.t_place[19].any())
        import e2lib as E
        g = E.GKEYS.index('19')
        self.assertFalse(np.array_equal(ev.W[g], pool.W[g]))                 # the neck's weights did change
        self.assertIn(B.PLACED_MIX_FLAG, ev.flags)
        self.assertIn(B.PLACED_MIX_FLAG, ev.record()['flags'])
        self.assertIn('edit_guard', ev.state)
        lib, fid = LOADS[0]
        lf = fa.load(lib, fid)
        ev = fa.evaluate(load_fs(fa, lib, fid, mix=mix_of('neck', fa.presets()[0], 0.8)))
        mp = ev.state['mix_placement']
        self.assertEqual((mp['delta_cm'], mp['kept']), ({}, ['19']))
        self.assertEqual(ev.t_place.tobytes(), np.asarray(lf.t_place, np.float64).tobytes())
        self.assertFalse(np.array_equal(ev.W[g], fa.library_weights(lf)[g]))
        self.assertIn(B.PLACED_MIX_FLAG, ev.flags)
        self.assertIn(B.PLACED_MIX_FLAG, ev.record()['flags'])
        self.assertIn('edit_guard', ev.state)
        self.assertEqual(ev.state['edit_guard']['base']['source'], f'unedited base {lib}/{fid}')

    def test_a_delta_on_the_anchor_patch_is_refused(self):
        """Review of change 2, R1-11 (mutant mu-9): the T19 check after every edit also holds on a placed mix. A
        neck delta is forced here (mix_placement patched), and the face is refused, directly and through the server
        (the document unchanged)."""
        fa = fa_mix()
        real = B.FaceAuthority.mix_placement

        def neck_delta(self_, kind, lf, pool, Wb, Wm, fs):
            delta, kept = real(self_, kind, lf, pool, Wb, Wm, fs)
            return dict(delta, **{'19': [0.01, 0.0, 0.0]}), [k for k in kept if k != '19']
        fa._cache.clear()
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from',)
        key = s.doc.key()
        try:
            with mock.patch.object(B.FaceAuthority, 'mix_placement', neck_delta):
                with self.assertRaises(FL.FaceLibraryError) as cm:
                    fa.evaluate(start_fs(fa, mix=mix_of('neck', fa.presets()[4], 1.0)))
                self.assertIn('the anchor patch 19 moved', str(cm.exception))
                r = d.one('face.mix_region', region='neck', preset=fa.presets()[4], share=1.0)
                self.assertIn('the anchor patch 19 moved', r.get('error', ''))
                self.assertEqual(s.doc.key(), key)
        finally:
            fa._cache.clear()

    def test_share_zero_gives_a_zero_delta(self):
        fa = fa_mix()
        pool = fa.start_pool(start_fs(fa)['start'])
        ev = fa.evaluate(start_fs(fa, mix=mix_of('eyes', fa.presets()[1], 0.0)))
        self.assertEqual(ev.state['mix_placement']['delta_cm'], {'7+8': [0.0, 0.0, 0.0]})
        self.assertEqual(ev.t_place.tobytes(), np.asarray(pool.t_place, np.float64).tobytes())
        self.assertIn(B.PLACED_MIX_FLAG, ev.flags)                             # T' == T: still flagged (DF3)
        self.assertIn(B.PLACED_MIX_FLAG, ev.record()['flags'])
        self.assertIn('edit_guard', ev.state)

    def test_regions_mixed_together_get_their_own_deltas(self):
        fa = fa_mix()
        names = fa.presets()
        mixes = {'eyes': names[1], 'nose': names[9], 'mouth': names[17]}
        fs = start_fs(fa, mix={r: {'preset': p, 'share': 0.7} for r, p in mixes.items()})
        both = fa.evaluate(fs)
        self.assertEqual(list(both.state['mix_placement']['delta_cm']), ['7+8', '13', '16'])
        for r, p in mixes.items():
            one = fa.evaluate(start_fs(fa, mix=mix_of(r, p, 0.7)))
            k = group_key(r)
            self.assertEqual(both.state['mix_placement']['delta_cm'][k], one.state['mix_placement']['delta_cm'][k])
        pool = fa.start_pool(fs['start'])
        check_groups(self, fa, both, fs, pool.W, pool.t_place, LIB)      # review R1-7 (mu-6, 7, 33, 34)

    def test_a_load_with_three_regions_mixed_is_placed_group_by_group(self):
        """Review of change 2, R1-7: a placed load with three regions mixed (the face each mix_region call after the
        first on another region serves), every group checked."""
        fa = fa_mix()
        lib, fid = LOADS[0]
        lf = fa.load(lib, fid)
        P = fa.presets()[0]
        fs = load_fs(fa, lib, fid, mix={r: {'preset': P, 'share': 0.8} for r in ('eyes', 'mouth', 'jaw_sides')})
        ev = fa.evaluate(fs)
        self.assertEqual(list(ev.state['mix_placement']['delta_cm']), ['7+8', '16', '20+21'])
        check_groups(self, fa, ev, fs, fa.library_weights(lf), lf.t_place, lib)

    def test_deltas_after_a_mix_keep_t_prime(self):
        fa = fa_mix()
        P = fa.presets()[11]
        m = fa.evaluate(start_fs(fa, mix=mix_of('eyes', P, 0.9)))
        md = fa.evaluate(start_fs(fa, mix=mix_of('eyes', P, 0.9), sums={'face.adjust_eye_height': 1.5,
                                                                      'face.adjust_nose_width': -1.0}))
        self.assertEqual(md.t_place.tobytes(), m.t_place.tobytes())
        self.assertEqual(md.state['mix_placement'], m.state['mix_placement'])
        self.assertNotEqual(md.rest.tobytes(), m.rest.tobytes())
        self.assertIn(B.PLACED_MIX_FLAG, md.flags)                            # review R1-3 (mutant mu-12)
        self.assertIn(B.PLACED_MIX_FLAG, md.record()['flags'])

    def test_an_adjust_moves_a_mixed_face_as_it_moves_the_unmixed_face(self):
        """The design's MixThenAdjust: "an adjust in a mixed group moves its feature by
        the same amount as on the unmixed face". The summed delta adds the same B z to W on the mixed face as on the
        unmixed one, T' stays, and the adjusted feature (e2lib.Features on rest64) moves by the same amount within
        MOVE_TOL mm on a start and a load. Model.rest is not linear in W (the patches' rotations come from mixed
        quaternions), so the two moves are not equal bytes."""
        import e2lib as E
        fa = fa_mix()
        Fe = fa.fitter().Fi.Fe
        names = fa.presets()
        cases = ((lambda **k: start_fs(fa, **k), mix_of('eyes', names[11], 0.9), 'eye_height', 0.5),
                 (lambda **k: start_fs(fa, **k), mix_of('nose', names[3], 0.7), 'nose_width', 1.0),
                 (lambda **k: load_fs(fa, 'identity_v21', 'L2_0078', **k), mix_of('eyes', names[0], 0.8),
                  'eye_height', 0.5),
                 (lambda **k: load_fs(fa, 'identity_v2', 'L2_0306', **k), mix_of('mouth', names[5], 0.6),
                  'mouth_width', 1.0))
        for i, (base, mix, feat, dmm) in enumerate(cases):
            with self.subTest(case=i, feat=feat):
                adj = {f'face.adjust_{feat}': dmm}
                u0, u1 = fa.evaluate(base()), fa.evaluate(base(sums=adj))
                m0, m1 = fa.evaluate(base(mix=mix)), fa.evaluate(base(mix=mix, sums=adj))
                self.assertLess(float(np.abs((m1.W - m0.W) - (u1.W - u0.W)).max()), 1e-12, feat)
                self.assertEqual(m1.t_place.tobytes(), m0.t_place.tobytes(), feat)
                self.assertIn(B.PLACED_MIX_FLAG, m1.flags)
                k = E.FNAMES.index(feat)
                mu = float(Fe.of_mesh(fa.rest64(u1))[k] - Fe.of_mesh(fa.rest64(u0))[k])
                mm = float(Fe.of_mesh(fa.rest64(m1))[k] - Fe.of_mesh(fa.rest64(m0))[k])
                self.assertGreater(abs(mu), 0.5 * abs(dmm), (feat, mu))            # the adjust moves its feature
                self.assertLess(abs(mm - mu), self.MOVE_TOL, (feat, mm, mu))

    MOVE_TOL = 0.05

    def test_after_a_fit_the_base_is_the_fitted_face(self):
        fa = fa_mix()
        fit = PF.target_args(fa, 'L2_0131')
        pool = fa.start_pool(start_fs(fa)['start'])
        fs = start_fs(fa, fit=fit, mix=mix_of('nose', fa.presets()[6], 0.8))
        Wb, _, _ = fa.weight_parts(fs)
        self.assertFalse(np.array_equal(Wb, pool.W))
        ev = self.check_mixed(fa, fs, 'nose', Wb, pool.t_place, LIB)
        self.assertEqual(ev.state['fit_prior']['library'], LIB)
        ind = Indep(fa, LIB)
        _, Wm, _ = fa.weight_parts(fs)
        self.assertGreater(np.abs(np.array(ev.state['mix_placement']['delta_cm']['13'])
                                  - ind.delta(pool.W, Wm, pool.t_place, '13')).max(), 1e-6)

    def test_a_mix_that_copies_a_preset_is_refused_on_its_unplaced_state(self):
        """Review of change 2, R1-5: WP4's acceptance rule (Sampler2.accept) checks v1's (unplaced) state of a face
        before its placed state. T adds distance on the translation entries, so these two faces of the v2.1 start
        (preset 11 at share 1 on 14 regions: every region but the neck; every region but jaw_sides) pass on their
        placed coefficients alone (nearest preset >= 0.25) while their unplaced states are within 0.25 of a preset.
        Both are refused with v1's guard text, directly and through the server (the document unchanged), and the
        13-region face before them is served, its unplaced numbers recorded."""
        fa = fa_mix()
        P = fa.presets()[11]
        for leave_out in ('neck', 'jaw_sides'):
            with self.subTest(leave_out=leave_out):
                regions = [rg for rg in B.REGION_PATCHES if rg != leave_out]
                fs = start_fs(fa, mix={rg: {'preset': P, 'share': 1.0} for rg in regions})
                fa._cache.clear()
                try:
                    with mock.patch.object(B.FaceAuthority, 'unplaced_guard',
                                           lambda self_, c: {'v1_guards': 'pass', 'near_preset_distance': 1.0}):
                        placed_only = fa.evaluate(fs)                             # the placed check alone serves it
                finally:
                    fa._cache.clear()
                num = placed_only.state['edit_guard']['numbers']
                self.assertEqual(num['v1_guards'], 'pass', leave_out)
                self.assertGreaterEqual(num['near_preset_distance'], 0.25, leave_out)
                st, _ = fa.model.face_dict(placed_only.W, 'x')
                un = fa.unplaced_guard(st['coeffs'])
                self.assertEqual(un['v1_guards'], 'near_preset', leave_out)
                self.assertLess(un['near_preset_distance'], 0.25, leave_out)
                with self.assertRaises(B.PlacedFaceRefusal) as cm:
                    fa.evaluate(fs)
                self.assertEqual(str(cm.exception), NEAR_TEXT)
                s, b = server(fa)
                d = Driver(s)
                d.one('face.start_from',)
                for rg in regions[:-1]:
                    self.assertNotIn('error', d.one('face.mix_region', region=rg, preset=P, share=1.0))
                un = b.live.state['edit_guard']['unplaced']
                self.assertEqual(un['v1_guards'], 'pass')
                self.assertGreaterEqual(un['near_preset_distance'], 0.25)
                key = s.doc.key()
                r = d.one('face.mix_region', region=regions[-1], preset=P, share=1.0)
                self.assertEqual(r.get('error'), NEAR_TEXT)
                self.assertEqual(s.doc.key(), key)


@unittest.skipUnless(ok(), SKIP)
class FitReplyPlaced(unittest.TestCase):
    """Change 1b's fit_measured reply after a placed mix: the mix stays on top of the fit, and each mixed group's T'
    is measured against its own base (the start before the fit, the fitted face after it), so the faces before and
    after the call carry different T'. moved and before/after must use each face's own T (the review of 1b round 2,
    N18 and N19). 13 regions are mixed at share 1 (every region but the neck and jaw_sides: with jaw_sides too the
    unplaced state is 0.228 from preset 11 and the mix is refused, review of change 2 R1-5), so in the mixed groups
    only T' moves. The recompute is FitReply's (features off the full rests, Model.rest(W) + Dtr @ T)."""
    NH, KEYS = PF.FitReply.NH, PF.FitReply.KEYS
    feats, expected, assert_report = PF.FitReply.feats, PF.FitReply.expected, PF.FitReply.assert_report

    def test_a_fit_after_a_placed_mix_measures_each_face_with_its_own_t(self):
        fa = fa_mix()
        s, b = server(fa)
        d = Driver(s)
        self.assertNotIn('error', d.one('face.start_from',))
        regions = [rg for rg in B.REGION_PATCHES if rg not in ('neck', 'jaw_sides')]
        for rg in regions:                     # 13 groups fully mixed: W is the preset's before and after the fit,
            self.assertNotIn('error', d.one('face.mix_region', region=rg, preset=fa.presets()[11], share=1.0))
        self.assertEqual(len(s.doc.face_mix), len(regions))           # so only T' differs there (N18 shows)
        pre = b.live
        self.assertIn(B.PLACED_MIX_FLAG, pre.flags)
        r = d.one('face.fit_measured', **PF.target_args(fa, 'L2_0131'))
        self.assertNotIn('error', r)
        post, ckw = b.live, b.face.canonical(s.doc, b.gen)['fit']
        self.assertTrue(s.doc.face_mix)                                      # the mix stays on top of the fit
        self.assertIn(B.PLACED_MIX_FLAG, post.flags)
        self.assertNotEqual(pre.t_place.tobytes(), post.t_place.tobytes())   # T' before != T' after
        p95, q = self.expected(fa, pre, post, ckw)
        self.assert_report(r['ok'], p95, q, 0)
        # the case tells the rules apart, by more than the 0.005 the report is checked to:
        def face(ev, t):
            return type('Face', (), {'W': ev.W, 't_place': t})()
        p95_no_t, _ = self.expected(fa, face(pre, None), face(post, None), ckw)            # N18: no T on either
        self.assertGreater(abs(p95_no_t - p95), 0.02, (p95_no_t, p95))
        _, q_swap = self.expected(fa, face(pre, post.t_place), post, ckw)                   # N19: pre with post's T
        self.assertGreater(max(abs(q_swap[f][0] - q[f][0]) for f in q), 0.02)


@unittest.skipUnless(ok(), SKIP)
class Records(unittest.TestCase):
    def test_the_state_and_record_name_t_prime(self):
        import digest as DG
        fa = fa_mix()
        pool = fa.start_pool(start_fs(fa)['start'])
        ev = fa.evaluate(start_fs(fa, mix=mix_of('upper_cheeks', fa.presets()[8], 0.6)))
        mp = ev.state['mix_placement']
        self.assertEqual(set(mp), {'rule', 'delta_cm', 'kept', 'base_t_place_sha256'})
        self.assertEqual(mp['base_t_place_sha256'], DG.array_digest(pool.t_place))
        self.assertEqual(ev.state['t_place_sha256'], DG.array_digest(ev.t_place))
        self.assertEqual(ev.record()['t_place'], DG.array_digest(ev.t_place))
        self.assertNotEqual(DG.array_digest(ev.t_place), DG.array_digest(pool.t_place))
        self.assertLess(float(np.abs(fa.rest64(ev) - ev.rest.astype(np.float64)).max()), 1e-5)
        un = ev.state['edit_guard']['unplaced']                    # R1-5: v1's guards on the unplaced state
        self.assertEqual(set(un), {'v1_guards', 'near_preset_distance'})
        self.assertEqual(un['v1_guards'], 'pass')
        self.assertGreaterEqual(un['near_preset_distance'], 0.25)
        st, _ = fa.model.face_dict(ev.W, 'x')
        self.assertEqual(un, fa.unplaced_guard(st['coeffs']))

    def test_a_failing_guard_refuses_a_mix(self):
        import placed_guard as PG
        fa = fa_mix()
        real = PG.PlacedGuard.numbers

        def bad(self, R, c):
            return dict(real(self, R, c), G3_tris_flipped=3)
        fa._cache.clear()
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from',)
        key = s.doc.key()
        with mock.patch.object(PG.PlacedGuard, 'numbers', bad):
            r = d.one('face.mix_region', region='mouth', preset=fa.presets()[3], share=0.5)
        self.assertIn('face: the edited face fails its guards', r.get('error', ''))
        self.assertIn('G3 3 flipped triangles (its base has 0)', r['error'])
        self.assertEqual(s.doc.key(), key)
        fa._cache.clear()

    def test_weights_only_readers_refuse_mix_placement(self):
        import e2lib as E
        ev = fa_mix().evaluate(start_fs(fa_mix(), mix=mix_of('brows', fa_mix().presets()[2], 0.5)))
        for state in (ev.state, {'version': 'e2_face_edit_v1', 'id': 'x',
                                 'mix_placement': ev.state['mix_placement']}):
            with self.assertRaises(E.PlacedStateError) as cm:
                E.check_weights_only(state)
        self.assertIn('mix_placement', str(cm.exception))
        for s in ('mix_placement.base_t_place_sha256', 'mix_placement.delta_cm', "T'", 'allow_placed=True'):
            self.assertIn(s, str(cm.exception))                    # how T' is made

    def test_the_flag_reaches_digests_rebuilds_and_shot_records(self):
        """Review of change 2, R1-3 (mutants DF1, DF2), as m1_face_v2_test's HeldBackRecords does for v2's held-back
        flag: digests()['face'], the rebuild of the export, and a render's shot record."""
        from m1_item8_test import LeakyWorker    # a fake worker that writes render files into its own raw dir
        fa = fa_mix()
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from',)
        self.assertNotIn('error', d.one('face.mix_region', region='eyes', preset=fa.presets()[5], share=0.6))
        rec = b.live.record()
        self.assertIn(B.PLACED_MIX_FLAG, rec['flags'])
        self.assertEqual(b.digests()['face'], rec)
        same, detail, text = s.verify_replay()
        self.assertTrue(same, detail)
        rb = b.rebuild(text)
        self.assertIn(B.PLACED_MIX_FLAG, rb['digests']['face']['flags'])
        self.assertEqual(rb['digests'], b.digests())
        dd = d_dir('m1mixshot-')
        self.addCleanup(shutil.rmtree, dd, True)
        with mock.patch.object(tempfile, 'tempdir', dd):              # the fake worker's session dir on D:
            w = LeakyWorker(None, None)
        self.addCleanup(shutil.rmtree, w.sock_dir, True)
        s2, b2 = server(fa, worker=w)
        self.addCleanup(b2.close)
        d2 = Driver(s2)
        d2.one('face.start_from',)
        self.assertNotIn('error', d2.one('face.mix_region', region='eyes', preset=fa.presets()[5], share=0.6))
        shots = b2.render(['front'], 'P1')
        self.assertEqual(len(shots), 1)
        self.assertEqual(shots[0]['shot']['face'], rec)
        self.assertIn(B.PLACED_MIX_FLAG, shots[0]['shot']['face']['flags'])

    def test_a_placed_mix_authority_s_digests_keep_the_stamp(self):
        """Review of change 2, R1-1 (the authority-level marker): undo, reset_region, share 0 and a new start drop
        the face's flag, but digests() of a placed_mix authority keep the exporter's not_for_training key; a default
        authority's digests have none."""
        X = exporter()
        self.assertIn(X.STAMP_TEXT, B.PLACED_MIX_AUTHORITY)
        fa = fa_mix()
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from',)
        self.assertEqual(b.digests()[B.NOT_FOR_TRAINING_KEY], B.PLACED_MIX_AUTHORITY)   # before any mix, too
        self.assertNotIn('error', d.one('face.mix_region', region='nose', preset=fa.presets()[10], share=0.7))
        self.assertIn(B.PLACED_MIX_FLAG, b.digests()['face']['flags'])
        P = fa.presets()[10]
        for name, kw in (('doc.undo', {'cells': 1}), ('face.mix_region', {'region': 'nose', 'preset': P, 'share': 0.7}),
                         ('face.reset_region', {'region': 'nose'}),
                         ('face.mix_region', {'region': 'nose', 'preset': P, 'share': 0.0}),
                         ('face.start_from', {})):
            self.assertNotIn('error', d.one(name, **kw), name)
            dg = b.digests()
            self.assertEqual(dg[B.NOT_FOR_TRAINING_KEY], B.PLACED_MIX_AUTHORITY, name)
            self.assertTrue(X.has_stamp(dg), name)
        self.assertNotIn(B.PLACED_MIX_FLAG, b.digests()['face']['flags'])    # the new start: the face's flag is gone
        s0, b0 = server(fa_default())
        Driver(s0).one('face.start_from',)
        self.assertNotIn(B.NOT_FOR_TRAINING_KEY, b0.digests())
        self.assertFalse(X.has_stamp(b0.digests()))

    def test_the_exporter_refuses_a_placed_mix_record(self):
        """Review of change 2, R1-2 (mutant mu-15): a runner record (provenance, run log, out_root on D:) that holds a
        placed mix's real digests, or only its face record (the flag: the exporter's text stamp), is refused; the same
        record from a default authority's unmixed start is accepted."""
        X = exporter()
        fa = fa_mix()
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from',)
        self.assertNotIn('error', d.one('face.mix_region', region='nose', preset=fa.presets()[10], share=0.7))
        mixed = b.digests()
        s0, b0 = server(fa_default())
        Driver(s0).one('face.start_from',)
        plain = b0.digests()
        dd = d_dir('m1mixexp-')
        self.addCleanup(shutil.rmtree, dd, True)
        model = 'lfm3-vl-2b (m1_placed_mix_test record)'
        names = ('mixed', 'face_only', 'plain')
        with open(os.path.join(dd, 'run_log.jsonl'), 'w') as f:
            for i, n in enumerate(names):
                f.write(json.dumps({'run_id': f'c2r1-{n}', 'model': model, 'seed': i, 'world': 'real',
                                    'out_root': dd}) + '\n')
        log = X.load_run_log(os.path.join(dd, 'run_log.jsonl'))
        got = {}
        for i, (n, dg) in enumerate(zip(names, (mixed, {'face': mixed['face']}, plain))):
            p = os.path.join(dd, n + '.json')
            with open(p, 'w') as f:
                json.dump({'provenance': {'model': model, 'run_id': f'c2r1-{n}', 'seed': i, 'world': 'real',
                                          'licence_tag': 'DiffLocks NC research'}, 'task': {'kind': 'test'},
                           'turns': [], 'digests': dg}, f)
            got[n] = X.exportable(p, log)
        self.assertEqual(got['mixed'], (False, 'record 1 carries the not_for_training stamp'))
        self.assertEqual(got['face_only'], (False, 'record 1 carries the not_for_training stamp'))
        self.assertEqual(got['plain'], (True, ''))


@unittest.skipUnless(ok(), SKIP)
class Replay(unittest.TestCase):
    def test_the_server_replays_a_mixed_start_and_load(self):
        fa = fa_mix()
        names = fa.presets()
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from',)
        r = d.one('face.mix_region', region='eyes', preset=names[5], share=0.6)
        self.assertNotIn('error', r)
        self.assertNotIn('error', d.one('face.adjust_eye_height', delta_mm=1.0))
        self.assertIn('mix_placement', b.live.state)
        self.assertIn(B.PLACED_MIX_FLAG, b.live.flags)                        # mix + delta (mu-12)
        same, detail, _ = s.verify_replay()
        self.assertTrue(same, detail)
        s, b = server(fa, mode='generator')
        b.load_face('L2_0078', LIB)
        self.assertNotIn('error', Driver(s).one('face.mix_region', region='chin', preset=names[12], share=0.5))
        self.assertIn(B.PLACED_MIX_FLAG, b.live.flags)
        same, detail, _ = s.verify_replay()
        self.assertTrue(same, detail)

    def test_a_fresh_process_rebuilds_with_placed_mix_and_a_default_one_refuses(self):
        fa = fa_mix()
        s, b = server(fa)
        d = Driver(s)
        d.one('face.start_from',)
        self.assertNotIn('error', d.one('face.mix_region', region='nose', preset=fa.presets()[10], share=0.7))
        self.assertNotIn('error', d.one('face.adjust_nose_width', delta_mm=1.0))
        live = b.digests()
        dd = d_dir('m1mixrb-')
        self.addCleanup(shutil.rmtree, dd, True)
        inp = os.path.join(dd, 'in.txt')
        with open(inp, 'w') as f:
            f.write(s.export_text())
        child = ('import json, sys\nsys.path.insert(0, sys.argv[1])\nimport m0_common as M\nB = M.B\n'
                 'fa = B.FaceAuthority(placed_mix=sys.argv[4] == "1")\nb = B.BlenderBackend(worker=None, face=fa, '
                 'template={"kind": "topo", "face": "L2_1048", "id": "topo:L2_1048"})\n'
                 'rb = b.rebuild(open(sys.argv[2]).read())\n'
                 'json.dump(json.loads(json.dumps(rb, default=str)), open(sys.argv[3], "w"))\n')
        out = {}
        for flag in ('1', '0'):
            outp = os.path.join(dd, f'out{flag}.json')
            r = subprocess.run([sys.executable, '-I', '-B', '-c', child, os.path.dirname(os.path.abspath(__file__)),
                                inp, outp, flag], capture_output=True, text=True, timeout=600, env=dict(os.environ))
            out[flag] = (r, outp)
        r, outp = out['1']
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        with open(outp) as f:
            rb = json.load(f)
        self.assertNotIn('error', rb)
        self.assertEqual(rb['digests'], live)
        self.assertIn(B.PLACED_MIX_FLAG, live['face']['flags'])               # review R1-3 (DF1)
        self.assertIn(B.PLACED_MIX_FLAG, rb['digests']['face']['flags'])
        self.assertEqual(rb['digests'][B.NOT_FOR_TRAINING_KEY], B.PLACED_MIX_AUTHORITY)
        r, outp = out['0']
        refused = r.returncode != 0 or 'error' in json.load(open(outp))
        self.assertTrue(refused, 'a default authority rebuilt a placed mix')
        text = r.stderr + (open(outp).read() if os.path.isfile(outp) else '')
        self.assertIn('pending its region-relative redesign', text)


@unittest.skipUnless(ok(), SKIP)
class MixIsDerived(unittest.TestCase):
    """The design's MixIsDerived: T' is derived from the canonical state, never
    accumulated, so reset_region, doc.undo and a re-mix give the bytes of the same document reached another way.
    Every face is evaluated fresh (the cache cleared, then update_face, as the server derives it), and each mixed face
    also passes check_groups against T built here, so a T' carried over from the live face (a reset or undone group
    keeping its old delta) is caught even when both routes agree."""

    def same(self, a, b, what):
        self.assertEqual(a.t_place.tobytes(), b.t_place.tobytes(), what)
        self.assertEqual(a.key, b.key, what)
        self.assertEqual(a.w_digest, b.w_digest, what)
        self.assertEqual(list(a.flags), list(b.flags), what)
        self.assertEqual('mix_placement' in a.state, 'mix_placement' in b.state, what)
        self.assertEqual(json.dumps(a.state, sort_keys=True), json.dumps(b.state, sort_keys=True), what)

    def fresh(self, fa, b):
        fa._cache.clear()
        return b.update_face()

    def walk(self, fa, s, b, mk, first, second, Wb, T, lib):
        """mk(mix) -> the canonical state of the base with that mix (built here); first, second: (region, preset,
        share)."""
        d = Driver(s)
        base = self.fresh(fa, b)
        self.assertNotIn(B.PLACED_MIX_FLAG, base.flags)
        self.assertNotIn('mix_placement', base.state)
        r1, r2 = first[0], second[0]
        self.assertNotIn('error', d.one('face.mix_region', region=r1, preset=first[1], share=first[2]))
        m1 = self.fresh(fa, b)
        self.assertIn(B.PLACED_MIX_FLAG, m1.flags)
        self.assertNotEqual(m1.t_place.tobytes(), base.t_place.tobytes())
        check_groups(self, fa, m1, b.face.canonical(s.doc, b.gen), Wb, T, lib)
        self.assertNotIn('error', d.one('face.mix_region', region=r2, preset=second[1], share=second[2]))
        m12 = self.fresh(fa, b)
        check_groups(self, fa, m12, b.face.canonical(s.doc, b.gen), Wb, T, lib)
        self.assertIn('ok', d.one('face.reset_region', region=r1))          # the second mix stays
        r = self.fresh(fa, b)
        check_groups(self, fa, r, b.face.canonical(s.doc, b.gen), Wb, T, lib)
        fa._cache.clear()
        self.same(r, fa.evaluate(mk(mix_of(*second))), 'reset of the first region = the second mix alone')
        self.assertNotIn('error', d.one('doc.undo', cells=1))                # the reset undone: both mixes again
        self.same(self.fresh(fa, b), m12, 'undo of the reset')
        out, end = d.cell([('face.reset_region', {'region': r1}), ('face.reset_region', {'region': r2})])
        self.assertTrue(end['ok'], end)
        self.same(self.fresh(fa, b), base, 'both regions reset')
        self.assertNotIn('error', d.one('face.mix_region', region=r1, preset=first[1], share=first[2]))
        self.same(self.fresh(fa, b), m1, 're-mix')
        self.assertNotIn('error', d.one('doc.undo', cells=1))                # the re-mix undone
        self.same(self.fresh(fa, b), base, 'undo of the re-mix')
        self.assertNotIn('error', d.one('doc.undo', cells=1))                # the double reset undone
        self.same(self.fresh(fa, b), m12, 'undo of the double reset')

    def test_a_start_s_mixes_are_derived(self):
        fa = fa_mix()
        names = fa.presets()
        s, b = server(fa)
        Driver(s).one('face.start_from',)
        pool = fa.start_pool(start_fs(fa)['start'])
        try:
            self.walk(fa, s, b, lambda mix: start_fs(fa, mix=mix), ('eyes', names[5], 0.6), ('nose', names[9], 0.7),
                      pool.W, pool.t_place, LIB)
        finally:
            fa._cache.clear()

    def test_a_load_s_mixes_are_derived(self):
        fa = fa_mix()
        names = fa.presets()
        lib, fid = LOADS[0]
        lf = fa.load(lib, fid)
        s, b = server(fa, mode='generator')
        b.load_face(fid, lib)
        try:
            self.walk(fa, s, b, lambda mix: load_fs(fa, lib, fid, mix=mix), ('chin', names[12], 0.5),
                      ('eyes', names[0], 0.8), fa.library_weights(lf), lf.t_place, lib)
        finally:
            fa._cache.clear()


if __name__ == '__main__':
    unittest.main(verbosity=2)
