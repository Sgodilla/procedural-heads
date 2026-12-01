"""REVIEW1 must-fix 4 and S4 (in part): the authority's face weights W are a pure function of the canonical face
state, recomputed after every call, so live and rebuild are EQUAL BYTES on one box.

Plain Python on the laptop with the real E2 data (D:). The rebuild here is authority-only (no worker); the Blender
digests are covered by m0_worker_test (laptop) and the box run.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import random  # noqa: E402
import unittest  # noqa: E402

from m0_common import B, DG, SD, Driver, data_ok, face_authority, new_server  # noqa: E402

FIT = SD.LANG.prims['face.fit_measured']


def fit_args(rng):
    out = {}
    for k, a in FIT.items():
        lo, hi = a['range']
        u = rng.uniform(0.3, 0.7) if not k.endswith('_se_mm') else rng.uniform(0.05, 0.3)
        out[k] = round(lo + (hi - lo) * u, 3)
    return out


def random_cells(rng, fa, n_cells=6, with_fit=False):
    feats = [n for n in SD.FACE_ADJUST if n[len('face.adjust_'):] in fa.controls()]
    presets = fa.presets()
    cells = [[('face.start_from', {})]]
    for _ in range(n_cells):
        cell = []
        for _ in range(rng.randint(1, 6)):
            u = rng.random()
            if u < 0.6:
                cell.append((rng.choice(feats[:6]), {'delta_mm': round(rng.uniform(-3, 3), rng.choice([1, 2, 3, 6]))}))
            elif u < 0.8:
                cell.append(('face.mix_region', {'region': rng.choice(SD.FACE_REGIONS), 'preset': rng.choice(presets),
                                                 'share': round(rng.uniform(0.05, 0.9), 3)}))
            elif u < 0.9:
                cell.append(('face.reset_region', {'region': rng.choice(SD.FACE_REGIONS)}))
            elif u < 0.95:
                cell.append(('face.fit_measured', fit_args(rng)) if with_fit else
                            ('face.reset_region', {'region': rng.choice(SD.FACE_REGIONS)}))
            else:
                cell.append(('doc.undo', {'cells': 1}))
        cells.append(cell)
    return cells


# what data_ok() checks (m0_common): the MetaHuman library and the face-control data
DATA_WHY = (f'needs the MetaHuman library and the face-control data: {B.MH_LIB}/face_model_presets.npz or '
            f'{B.E2_OUT}/controls_anchored.npz is missing (set $CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')


@unittest.skipUnless(data_ok(), DATA_WHY)
class FacePurity(unittest.TestCase):
    def run_cells(self, cells):
        s, b = new_server()
        d = Driver(s)
        for c in cells:
            out, end = d.cell(c)
            for (n, kw), r in zip(c, out):     # legit refusals: an undo past the start, a fit after the start was undone
                if 'error' in r and n != 'doc.undo' and 'call face.start_from' not in r['error']:
                    self.fail(f'{n} {kw}: {r["error"]}')
        return s, b

    def test_live_equals_rebuild_bytes_over_random_sequences(self):
        fa = face_authority()
        rng = random.Random(20261112)
        n_ok = 0
        for k in range(40):
            s, b = self.run_cells(random_cells(rng, fa, with_fit=(k % 10 == 0)))
            live = b.update_face()
            same, detail, text = s.verify_replay()
            self.assertTrue(same, f'sequence {k}: {detail}')
            rb = b.rebuild(text)
            self.assertEqual(rb['digests']['face_W'], live.w_digest if live else None, k)
            self.assertEqual(rb['digests']['face_rest32'], live.key if live else None, k)
            if live is not None:
                fs = fa.canonical(s.doc, b.gen)
                fa._cache.clear()                           # a fresh evaluation, not a cache hit
                again = fa.evaluate(fs)
                self.assertEqual(again.W.tobytes(), live.W.tobytes())
                self.assertEqual(again.rest.tobytes(), live.rest.tobytes())
                n_ok += 1
        self.assertGreaterEqual(n_ok, 30)

    def test_face_is_reevaluated_after_every_call(self):
        fa = face_authority()
        s, b = new_server()
        d = Driver(s)
        rng = random.Random(7)
        s.begin('cell', client=d.tok)
        for n, kw in [c for cell in random_cells(rng, fa, n_cells=4) for c in cell if c[0] != 'doc.undo']:
            r = s.handle(n, kw, client=d.tok)
            self.assertIn('ok', r, r)
            self.assertEqual(b.live.fs, fa.canonical(s.doc, b.gen), n)
        s.end(True)

    def test_incremental_accumulation_differs(self):
        """The hazard the fix removes: ((W0 + r d1) + r d2) is not W0 + r (d1 + d2) in floating point."""
        fa = face_authority()
        ws, cols = fa.ws, fa.controls()
        W0 = fa.start_mean()
        rng = random.Random(3)
        diff = 0
        for _ in range(50):
            f = rng.choice(sorted(cols))
            ds = [round(rng.uniform(-3, 3), 3) for _ in range(rng.randint(2, 5))]
            Wi = W0.copy()
            for x in ds:
                Wi = Wi + (ws.B @ (x * fa._D[:, cols[f]])).reshape(W0.shape)
            tot = 0.0
            for x in ds:
                tot += x
            Wc = W0 + (ws.B @ (tot * fa._D[:, cols[f]])).reshape(W0.shape)
            diff += Wi.tobytes() != Wc.tobytes()
        self.assertGreater(diff, 10)          # most sequences differ in some bit: a live accumulator would fail X1

    def test_undo_and_rollback_rederive_before_materialize(self):
        face_authority()
        s, b = new_server()
        d = Driver(s)
        d.cell([('face.start_from', {})])
        k1 = b.update_face().key
        d.cell([('face.adjust_jaw_width', {'delta_mm': 2.0})])
        k2 = b.live.key
        self.assertNotEqual(k1, k2)
        d.cell([('face.adjust_nose_width', {'delta_mm': 1.0})], ok=False)     # a failed cell changes nothing
        self.assertEqual(b.update_face().key, k2)
        d.one('doc.undo', cells=1)                                           # no primitive call: live is stale
        self.assertEqual(b.update_face().key, k1)                            # until the next re-derivation
        self.assertEqual(b.digests()['face_rest32'], k1)

    def test_generator_load_face_rebuilds_the_same(self):
        s, b = new_server(mode='generator')
        b.load_face('L2_0887', 'identity_v1')
        d = Driver(s)
        d.cell([('face.adjust_chin_height', {'delta_mm': 1.25}), ('face.adjust_chin_height', {'delta_mm': -0.4})])
        same, detail, text = s.verify_replay()
        self.assertTrue(same, detail)
        ref = face_authority().load('identity_v1', 'L2_0887').ref          # M1 item 1: library-qualified
        self.assertEqual(b.rebuild(text)['digests']['gen'], {'load_face': ref})

    def test_load_face_alone_is_the_exact_stored_state(self):
        fa = face_authority()
        import face_model as FM
        lf = fa.load('identity_v1', 'L2_0887')
        st = lf.state
        ev = fa.evaluate({'load': lf.ref, 'start': None, 'fit': None, 'mix': {}, 'sum': {}})
        self.assertEqual(ev.rest.tobytes(), FM.rest_from_presets(st, fa.model.M).tobytes())

    def test_agent_cannot_load_a_face(self):
        s, b = new_server()
        r = Driver(s).one('doc.load_face', face_id='L2_0887')
        self.assertIn('error', r)
        with self.assertRaises(Exception):
            b.load_face('L2_0887', 'identity_v1')

    def test_rest64_tier(self):
        fa = face_authority()
        s, b = new_server()
        Driver(s).cell([('face.start_from', {}), ('face.adjust_eye_width', {'delta_mm': 0.8})])
        r1 = fa.rest64(b.update_face())
        fa._cache.clear()
        r2 = fa.rest64(fa.evaluate(fa.canonical(s.doc, b.gen)))
        self.assertTrue(DG.check('rest64_mm', r1 * 10.0, r2 * 10.0, same_box=True)['ok'])
        self.assertTrue(DG.check('rest64_mm', r1 * 10.0, r2 * 10.0 + 5e-7, same_box=False)['ok'])
        self.assertFalse(DG.check('rest64_mm', r1 * 10.0, r2 * 10.0 + 5e-7, same_box=True)['ok'])


if __name__ == '__main__':
    unittest.main()
