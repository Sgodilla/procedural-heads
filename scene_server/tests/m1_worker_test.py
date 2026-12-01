"""M1 item 8 against a real Blender worker on the laptop.

    M0_BLENDER=1 nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_worker_test.py

Laptop rules as m0_worker_test (one Blender at a time, -t 2, nice 19, MemAvailable >= 6 GB; the topo template):
  test_1  the authority's head checks equal the worker's refresh_head values on the 3 smoke faces (interocular to
          5 decimals in m, forward_y to 4: the precision head.info keeps), so a call refused or passed by the
          authority is refused or passed by the worker too
  test_2  renders land in the worker's own raw directory (inside its 0700 session directory, named in hello); a
          render into any other directory is refused by the worker; the worker type-checks specs ('nan' as az,
          an upstream key of None) and refuses before touching a part; the material digests of the template are
          stable across calls
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m0_common import B, BLENDER_OK, SMOKE_FACES, Driver, data_ok, face_authority  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402

from m0_worker_test import backend, start_worker  # noqa: E402


BLENDER_WHY = ('needs Blender 5.2.3 and the MetaHuman data: set M0_BLENDER=1 and $CHARGEN_BLENDER (one Blender at a '
               f'time), with {B.MH_LIB}/face_model_presets.npz and {B.E2_OUT}/controls_anchored.npz present (set '
               '$CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')


@unittest.skipUnless(BLENDER_OK and data_ok(), BLENDER_WHY)
class WorkerM1Item8(unittest.TestCase):
    def test_1_head_check_parity(self):
        w = start_worker()
        b = None
        try:
            w.call('begin', episode='m1-head')
            s, b = backend(w, mode='generator')
            for face in SMOKE_FACES:
                b.load_face(face, 'identity_v1')
                b.materialize()
                meta, _ = w.call('eval_mesh', armature=False)
                hc = meta['head_checks']
                g = B.head_geometry(b.live.rest)
                self.assertEqual(round(g['interocular_m'], 5), hc['interocular_m'], face)
                self.assertEqual(round(g['forward_y'], 4), hc['facing']['forward_y'], face)
                self.assertEqual(g['problems'], [], face)
        finally:
            (b.close() if b is not None else w.close())

    def test_2_raw_dir_spec_checks_and_material_digests(self):
        w = start_worker()
        b = None
        other = tempfile.mkdtemp(prefix='m1w-')
        os.chmod(other, 0o700)
        try:
            raw = w.hello['raw_dir']
            self.assertEqual(os.path.dirname(raw), w.sock_dir)
            self.assertTrue(B.wire.private_dir_ok(raw))
            w.call('begin', episode='m1-raw')
            s, b = backend(w)
            d = Driver(s)
            d.cell([('face.start_from', {})])
            r, _ = d.cell([('render', {'views': ['front'], 'tier': 'P0'})])
            self.assertIn('ok', r[0], r[0])
            f = s.images[r[0]['ok'][0]['image_id']]['file']
            self.assertEqual(os.path.dirname(f), raw)
            with self.assertRaises(B.WorkerRefused) as cm:
                w.call('render', tier='P0', views=['front'], out_dir=other)
            self.assertIn('own render directory', str(cm.exception))
            self.assertEqual(os.listdir(other), [])
            # spec checks: refused before any part is touched (the face stays OK)
            sp = b.specs()
            for bad, want in ((dict(sp, env=dict(sp['env'], az_offset_deg='nan')), 'az_offset_deg'),
                              (dict(sp, env=dict(sp['env'], rig='hdri')), 'rig')):
                specs = [x for _, x in B.C.with_keys(bad)]
                with self.assertRaises(B.WorkerRefused) as cm:
                    w.call('materialize', blobs=[b.live.rest.tobytes()], specs=specs, blob_of={'face': 0})
                self.assertIn(want, str(cm.exception))
                self.assertEqual(w.call('stats')['parts']['face']['status'], 'OK')
            no_face = [x for _, x in B.C.with_keys({'env': sp['env'], 'camera': sp['camera']})]
            with self.assertRaises(B.WorkerRefused) as cm:
                w.call('materialize', specs=no_face)
            self.assertIn('needs part face', str(cm.exception))
            d1, d2 = w.call('digests'), w.call('digests')
            self.assertEqual(d1['materials'], d2['materials'])
            self.assertTrue(all(len(v) >= 1 for v in d1['materials'].values()), d1['materials'])
        finally:
            shutil.rmtree(other, ignore_errors=True)
            (b.close() if b is not None else w.close())


if __name__ == '__main__':
    unittest.main()
