"""P26a part 3: runner/r3a_small.py (small_start_authority, precheck_adjust), 16 Nov 2026 (coordinator rulings 1, 5).

  Plan        the server's own call rules, on a stub authority that records every face part it is asked about: the
              canonical face part {load: the start's ref, start, fit, mix, sum in FACE_ADJUST order, zeros dropped};
              the per-call clamp (the proto DSL's check_value) and the sum clamp (server.py's rule), each with a note;
              a call the clamp makes zero is not evaluated; a refused call keeps the sums before it and stops the plan;
              each refusal type's code and text (BlenderBackend.update_face's mapping); argument refusals in the
              server's words (the call's own order, the nearest-name hint); at most MAX_FACE_OPS edits; an unbuilt
              control refuses at any delta, zero included, after the max-ops check and the clamp (on_prim's
              check_call, part 3 review M1); the authority must serve the start's face; malformed starts and plans.
  Authority   (D:) the registry is the start's one face, gated or screening only; its guard is the shared PlacedGuard;
              any other face is refused; a registry entry that is not the start's face refuses.
  Real        (D:) the pooled mean (T-START) and dev30600 of the checkpoint draw: the reach count's eye_width edge on
              the pooled mean (+2.0 served, +2.03 refused by flipped triangles: r3a_reach, 2.0 <= edge <= 2.03), the
              sum clamp and a refused second call on dev30600; every feature api.json lists that the real
              authority does not build is refused as 'control' at 0 and at 0.1 mm (no KeyError, no evaluation); no
              label file is opened in this process (an audit hook from before backend loads).
The real generator server's verdicts on the same plans: m4_r3a_small_blender_test.py (opt-in, slot3).

    cd procedural-heads && RUNNER_TEST_TMP=... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_small_test.py
"""
import json
import os
import sys
import types
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import runner.r3a_render as R  # noqa: E402  (label_kind: R-1's label paths)

LABEL_OPENS = []


def _hook(event, args):
    if event == 'open' and R.open_path(args) is not None:
        k = R.label_kind(R.open_path(args))
        if k:
            LABEL_OPENS.append(k)


sys.addaudithook(_hook)                       # before backend loads: every open of this process is seen
import runner.r3a_small as SM  # noqa: E402

B, F, SD, S, dsl, RE = SM._imports()
FL = B.FL
# the pin patch: this suite's data is P26a's v1 checkpoint draw and T-START's v1 pooled mean, so the suite
# runs under v1's sampler. The S2 pin then set START_PERSON and T_START_POOL_SHA: the whole suite runs under an
# explicitly SIMULATED PRE-PIN (the two lines as before the pin; the pinned start's reach is m4_r3a_reach_test's)
F.SAMPLER = 'r3a_pool_v1'
F.START_PERSON, F.T_START_POOL_SHA = None, '68d772d33a701b3cafca0d4b3e3807b3d1ec16a35e282fd091ca0f14e03d16e5'
P = '/data/chargen_data/agent_tmp/p26a'
CK = os.path.join(P, 'checkpoint_r3a_dev')
POOL = os.path.join(P, 'reach_cache', 'pool_mean_state.json')
DATA = os.path.isfile(os.path.join(CK, 'manifest.json')) and os.path.isfile(POOL)
PM_SHA = F.T_START_POOL_SHA
P600_SHA = '37fa83cfb400b80962d1d70cc50e9f286d57b93ea2398b16c8e87a5a499eccac'      # the pinned person face (part 2)
EW, NOSE = 'face.adjust_eye_width', 'face.adjust_nose_length'
UNBUILT = next(n for n in SD.FACE_ADJUST if n not in (EW, NOSE))       # a stand-in unbuilt control for the stub
REF = {'library': 'identity_v21', 'id': 'dev30600', 'sha256': P600_SHA}
START = {'face': dict(REF), 'registry_entry': {'dev30600': {'path': '/nowhere', 'sha256': P600_SHA}}}


def adj(name, d, **extra):
    return {'name': name, 'args': dict({'delta_mm': d}, **extra)}


class Stub:
    """An authority that serves REF and records each face part; raises exc on the n-th evaluation; refuses the
    controls in unbuilt as BlenderBackend's check_call does, and records every check_call."""

    def __init__(self, n=None, exc=None, served=True, unbuilt=()):
        self.fs, self.n, self.exc, self.served, self.unbuilt, self.checked = [], n, exc, served, unbuilt, []

    def check_call(self, name, kw):
        self.checked.append((name, kw['delta_mm']))
        if name in self.unbuilt:
            raise S.Refused(f'{name}: this control is not built yet on the real server (E2 anchors 23 controls)')

    def face_of(self, ref):
        if not self.served:
            raise FL.FaceLibraryError('not this authority\'s face')

    def evaluate(self, fs):
        self.fs.append(fs)
        if self.exc is not None and len(self.fs) == self.n:
            raise self.exc
        return types.SimpleNamespace(key=f'key{len(self.fs)}')


def pm_start():
    return {'face': {'library': 'identity_v21', 'id': F.POOL_MEAN_FACE, 'sha256': PM_SHA},
            'registry_entry': {F.POOL_MEAN_FACE: {'path': POOL, 'sha256': PM_SHA}}}


def p600_start():
    with open(os.path.join(CK, 'manifest.json'), 'rb') as f:
        mfst = json.loads(f.read())
    row = next(r for r in mfst['people'] if r['person_id'] == 'dev30600')
    return {'face': dict(REF), 'registry_entry': {'dev30600': {
        'path': os.path.join(CK, row['dir'], 'state.json'), 'sha256': row['face_state_sha256'],
        'block': mfst['block'], 'recipe_sha256': row['recipe_sha256']}}}


class Plan(unittest.TestCase):
    def test_face_part(self):
        st = Stub()
        r = SM.precheck_adjust(st, START, [adj(NOSE, 1.0), adj(EW, -1.0)])
        self.assertEqual(st.fs[0], {'load': REF, 'start': None, 'fit': None, 'mix': {}, 'sum': {NOSE: 1.0}})
        self.assertEqual(st.fs[1]['sum'], {NOSE: 1.0, EW: -1.0})
        self.assertEqual(list(st.fs[1]['sum']), [n for n in SD.FACE_ADJUST if n in (NOSE, EW)])
        self.assertEqual(list(r['sums']), [n for n in SD.FACE_ADJUST if n in (NOSE, EW)])
        self.assertEqual((r['ok'], r['call'], r['code'], r['text'], r['rest_key'], r['n_evaluated']),
                         (True, None, '', None, 'key2', 2))
        self.assertEqual(SM.precheck_adjust(Stub(), START, []),
                         {'ok': True, 'call': None, 'code': '', 'text': None, 'sums': {}, 'notes': [], 'rest_key': None,
                          'n_evaluated': 0})

    def test_per_call_clamp(self):
        R_ = SD.LANG.prims[EW]['delta_mm']['range'][1]
        st = Stub()
        r = SM.precheck_adjust(st, START, [adj(EW, R_ + 1.0)])
        self.assertEqual(r['sums'], {EW: R_})
        self.assertEqual(len(r['notes']), 1)
        self.assertIn(f'clamped to {R_:g}', r['notes'][0])
        self.assertEqual(st.fs[0]['sum'], {EW: R_})

    def test_sum_clamp(self):
        R_ = SD.LANG.prims[EW]['delta_mm']['range'][1]
        st = Stub()
        r = SM.precheck_adjust(st, START, [adj(EW, 2.0), adj(EW, 2.0)])
        self.assertEqual(r['sums'], {EW: 2.0 + (R_ - 2.0)})
        self.assertEqual(st.fs[1]['sum'], {EW: 2.0 + (R_ - 2.0)})
        self.assertIn(f'delta_mm 2 clamped to {R_ - 2.0:g}: the summed edit of this feature since the start or fit '
                      f'stays within +-{R_:g} mm', r['notes'][0])                    # the server's note
        st = Stub()
        r = SM.precheck_adjust(st, START, [adj(EW, -R_), adj(EW, -1.0), adj(NOSE, 0.5)])
        self.assertEqual((r['n_evaluated'], len(st.fs)), (2, 2))        # the clamp made the second call zero
        self.assertEqual(r['sums'], {EW: -R_, NOSE: 0.5})
        self.assertIn('clamped to 0', r['notes'][0])

    def test_a_zero_sum_is_dropped(self):
        st = Stub()
        r = SM.precheck_adjust(st, START, [adj(EW, 1.0), adj(EW, -1.0)])
        self.assertEqual((r['sums'], st.fs[1]['sum'], r['n_evaluated']), ({}, {}, 2))

    def test_a_refused_call_stops_the_plan(self):
        text = 'face: the edited face fails its guards (G3 flipped triangles 4); the call changed nothing'
        st = Stub(n=2, exc=B.PlacedFaceRefusal(text))
        r = SM.precheck_adjust(st, START, [adj(EW, 1.0), adj(NOSE, 1.0), adj(EW, 0.5)])
        self.assertEqual((r['ok'], r['call'], r['code'], r['text']), (False, 1, 'flips', text))
        self.assertEqual(r['sums'], {EW: 1.0})                       # the refused call changed nothing
        self.assertEqual((r['n_evaluated'], len(st.fs), r['rest_key']), (2, 2, 'key1'))

    def test_codes(self):
        cases = [(B.PlacedFaceRefusal('face: the edited face fails its guards (v1 guard edge); x'), 'v1_edge', None),
                 (B.FaceGeometryError('the head is inside out'), 'geometry',
                  'face: the head is inside out; the call changed nothing'),
                 (FL.FaceLibraryError('an edited placed face: the anchor patch 19 moved'), 'anchor',
                  'face: an edited placed face: the anchor patch 19 moved; the call changed nothing'),
                 (FL.FaceLibraryError('r3a/x: not admitted'), 'library',
                  'face: r3a/x: not admitted; the call changed nothing'),
                 (ValueError('bad'), 'error',
                  'the face could not be evaluated (ValueError, ref d1); the call changed nothing'),
                 (FileNotFoundError('f'), 'error',
                  'the face could not be evaluated (FileNotFoundError, ref d1); the call changed nothing'),
                 (SM_np().linalg.LinAlgError('s'), 'error',
                  'the face could not be evaluated (LinAlgError, ref d1); the call changed nothing')]
        for exc, code, text in cases:
            r = SM.precheck_adjust(Stub(n=1, exc=exc), START, [adj(EW, 1.0)])
            self.assertEqual((r['ok'], r['call'], r['code']), (False, 0, code), type(exc).__name__)
            self.assertEqual(r['text'], str(exc) if text is None else text)

    def test_arguments(self):
        for call, want in ((adj(EW, 1.0, extra=1), 'has no argument extra'),
                           ({'name': EW, 'args': {}}, 'needs delta_mm'),
                           (adj(EW, float('nan')), 'needs a number'),
                           (adj(EW, 'one'), 'needs a number')):
            st = Stub()
            r = SM.precheck_adjust(st, START, [adj(NOSE, 0.5), call])
            self.assertEqual((r['ok'], r['call'], r['code'], r['sums']), (False, 1, 'args', {NOSE: 0.5}), want)
            self.assertIn(want, r['text'])
            self.assertEqual(len(st.fs), 1)
        r = SM.precheck_adjust(Stub(), START, [{'name': EW, 'args': {'delta_mm': 1.0, 'zeta': 1, 'delta': 2}}])
        self.assertEqual(r['text'], f'{EW} has no argument zeta; it takes delta_mm (nearest: delta_mm)')   # its order
        r = SM.precheck_adjust(Stub(), START, [adj(EW, 1.0, delta=1)])
        self.assertEqual(r['text'], f'{EW} has no argument delta; it takes delta_mm (nearest: delta_mm)')
        for plan in ([adj('face.mix_region', 1.0)], [{'name': EW}], 'not a list', [[EW, {'delta_mm': 1.0}]]):
            with self.assertRaises(SM.SmallStartError):
                SM.precheck_adjust(Stub(), START, plan)

    def test_max_face_ops(self):
        old = S.MAX_FACE_OPS
        S.MAX_FACE_OPS = 2
        try:
            r = SM.precheck_adjust(Stub(), START, [adj(EW, 0.5), adj(EW, 0.0), adj(NOSE, 0.5), adj(EW, 0.5)])
        finally:
            S.MAX_FACE_OPS = old
        self.assertEqual((r['ok'], r['call'], r['code'], r['sums']), (False, 3, 'max_ops', {EW: 0.5, NOSE: 0.5}))
        self.assertEqual(r['text'], f'{EW}: the face holds 2 edits since its start, the most a character file keeps; '
                                    f'restore a checkpoint, undo, or start_from again')

    def test_an_unbuilt_control(self):
        for d in (0.0, 0.5, -3.0):
            st = Stub(unbuilt={UNBUILT})
            r = SM.precheck_adjust(st, START, [adj(UNBUILT, d)])
            self.assertEqual((r['ok'], r['call'], r['code'], r['n_evaluated'], st.fs), (False, 0, 'control', 0, []), d)
            self.assertTrue(r['text'].startswith(f'{UNBUILT}: this control is not built yet on the real server'))
        st = Stub(unbuilt={UNBUILT})
        r = SM.precheck_adjust(st, START, [adj(EW, 1.0), adj(UNBUILT, 0.5), adj(NOSE, 1.0)])
        self.assertEqual((r['ok'], r['call'], r['code'], r['sums'], r['n_evaluated']),
                         (False, 1, 'control', {EW: 1.0}, 1))
        st = Stub()
        r = SM.precheck_adjust(st, START, [adj(EW, 0.0), adj(EW, 3.0), adj(EW, 1.0)])     # a built control: asked
        R_ = SD.LANG.prims[EW]['delta_mm']['range'][1]
        self.assertEqual(st.checked, [(EW, 0.0), (EW, R_), (EW, 0.0)])                  # every call, clamped delta
        self.assertEqual((r['ok'], r['n_evaluated']), (True, 1))
        old = S.MAX_FACE_OPS
        S.MAX_FACE_OPS = 1
        try:
            st = Stub(unbuilt={UNBUILT})
            r = SM.precheck_adjust(st, START, [adj(EW, 0.5), adj(UNBUILT, 0.5)])
        finally:
            S.MAX_FACE_OPS = old
        self.assertEqual((r['call'], r['code']), (1, 'max_ops'))           # the server's order: max ops, then control
        st = Stub(unbuilt={UNBUILT})
        r = SM.precheck_adjust(st, START, [adj(UNBUILT, SD.LANG.prims[UNBUILT]['delta_mm']['range'][1] + 1.0)])
        self.assertEqual((r['code'], len(r['notes'])), ('control', 1))     # the per-call clamp before it

    def test_the_authority_serves_the_start(self):
        with self.assertRaises(FL.FaceLibraryError):
            SM.precheck_adjust(Stub(served=False), START, [])
        for bad in (None, {}, {'face': {'library': 'identity_v21', 'id': 'dev30600'}},
                    {'face': dict(REF, extra=1)}):
            with self.assertRaises(SM.SmallStartError):
                SM.precheck_adjust(Stub(), bad, [])


def SM_np():
    import numpy as np
    return np


@unittest.skipUnless(DATA, f'needs the checkpoint draw and its pooled-mean state: {CK}/manifest.json or {POOL} is '
                           'missing (fixed paths)')
class Authority(unittest.TestCase):
    def test_registry(self):
        import placed_guard as PG
        st = p600_start()
        self.assertEqual(st['registry_entry']['dev30600']['sha256'], P600_SHA)
        fa = SM.small_start_authority(st, screening=True)
        self.assertEqual(set(fa.r3a_faces), {'dev30600'})
        self.assertIsInstance(fa.guard(), PG.PlacedGuard)
        with self.assertRaises(FL.FaceLibraryError):
            fa.load('identity_v21', F.POOL_MEAN_FACE, sha256=PM_SHA)
        with self.assertRaises(F.R3aFaceError):
            SM.small_start_authority(st)                              # no gate and not a screening
        bad = json.loads(json.dumps(st))
        bad['registry_entry']['dev30600']['sha256'] = PM_SHA
        self.refuses(SM.SmallStartError, SM.small_start_authority, bad, screening=True)
        moved = json.loads(json.dumps(st))
        moved['registry_entry']['dev30600']['path'] = POOL            # another file under the person's sha256
        self.refuses(FL.FaceLibraryError, SM.small_start_authority, moved, screening=True)   # read when built
        two = json.loads(json.dumps(st))
        two['registry_entry'].update(pm_start()['registry_entry'])
        self.refuses(SM.SmallStartError, SM.small_start_authority, two, screening=True)

    def refuses(self, exc, fn, *a, **kw):
        try:
            fn(*a, **kw)
        except Exception as e:                      # noqa: BLE001 - the type is the assertion
            self.assertIsInstance(e, exc)
            return str(e)
        self.fail('not refused')

    def test_precheck_needs_its_own_face(self):
        fa = SM.small_start_authority(pm_start(), screening=True)
        with self.assertRaises(FL.FaceLibraryError):
            SM.precheck_adjust(fa, p600_start(), [])


@unittest.skipUnless(DATA, f'needs the checkpoint draw and its pooled-mean state: {CK}/manifest.json or {POOL} is '
                           'missing (fixed paths)')
class Real(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pm, cls.p600 = pm_start(), p600_start()
        cls.fa_pm = SM.small_start_authority(cls.pm, screening=True)
        cls.fa_p600 = SM.small_start_authority(cls.p600, screening=True)

    def test_the_reach_edge_on_the_pooled_mean(self):
        r = SM.precheck_adjust(self.fa_pm, self.pm, [adj(EW, 2.0)])
        self.assertEqual((r['ok'], r['sums']), (True, {EW: 2.0}))
        r = SM.precheck_adjust(self.fa_pm, self.pm, [adj(EW, 2.03)])
        self.assertEqual((r['ok'], r['call'], r['code'], r['sums']), (False, 0, 'flips', {}))
        self.assertTrue(r['text'].startswith('face: ') and r['text'].endswith('the call changed nothing'))
        r = SM.precheck_adjust(self.fa_pm, self.pm, [adj(EW, 1.0), adj(EW, 1.03)])
        self.assertEqual((r['ok'], r['call'], r['code'], r['sums']), (False, 1, 'flips', {EW: 1.0}))

    def test_a_person_start(self):
        r = SM.precheck_adjust(self.fa_p600, self.p600, [adj(EW, 1.0), adj(EW, 1.03)])
        self.assertEqual((r['ok'], r['sums']), (True, {EW: 1.0 + 1.03}))          # the server's float sum
        self.assertEqual(len(r['rest_key']), 64)
        r = SM.precheck_adjust(self.fa_p600, self.p600, [adj(EW, 2.0), adj(EW, 2.0)])
        self.assertEqual((r['ok'], r['call'], r['code'], r['sums']), (False, 1, 'flips', {EW: 2.0}))
        self.assertEqual(len(r['notes']), 1)
        r = SM.precheck_adjust(self.fa_p600, self.p600, [adj(EW, 1.0), adj(EW, -1.0)])
        self.assertEqual((r['ok'], r['sums'], r['n_evaluated']), (True, {}, 2))
        r0 = SM.precheck_adjust(self.fa_p600, self.p600, [adj(NOSE, 0.0)])
        self.assertEqual((r0['ok'], r0['n_evaluated'], r0['rest_key']), (True, 0, None))

    def test_unbuilt_controls(self):
        built = set(self.fa_p600.controls())
        unbuilt = [n for n in SD.FACE_ADJUST if n[len(SM.ADJUST):] not in built]
        self.assertEqual((len(SD.FACE_ADJUST), len(unbuilt)), (36, 13))
        for n in unbuilt:
            for d in (0.0, 0.1):
                r = SM.precheck_adjust(self.fa_p600, self.p600, [adj(n, d)])
                self.assertEqual((r['ok'], r['call'], r['code'], r['n_evaluated']), (False, 0, 'control', 0), n)
                self.assertTrue(r['text'].startswith(f'{n}: this control is not built yet on the real server'))
        r = SM.precheck_adjust(self.fa_p600, self.p600, [adj(EW, 1.0), adj(unbuilt[0], 0.5)])
        self.assertEqual((r['ok'], r['call'], r['code'], r['sums']), (False, 1, 'control', {EW: 1.0}))

    def test_no_label_file_opened(self):
        SM.precheck_adjust(self.fa_p600, self.p600, [adj(NOSE, 1.0), adj(EW, -1.0)])
        self.assertEqual(LABEL_OPENS, [])


if __name__ == '__main__':
    unittest.main()
