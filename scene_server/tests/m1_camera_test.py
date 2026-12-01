"""P4 (camera and shot) against a real Blender worker on the laptop (16 Nov 2026; SPEC S56, S58, S62, S64, S68,
Y-3; R2 rulings P4 Q1-Q10).

    M0_BLENDER=1 CHARGEN_BLENDER=<blender 5.2.3> nice -n 19 <the lfm3-probe venv>/bin/python -I -B \
        scene_server/tests/m1_camera_test.py

Laptop rules (m0_worker_test): Blender -t 2 at nice 19, one Blender at a time, under the heavy lock. The template is
'topo' (L2_1048's LOD0 rest, no rig, no maps). One generator-mode worker runs the steps in order (test_1 ... test_6):
  1 S62: the shot record on the template face (no face in the document) carries the bust-edge report (policy
    'report': floor, conservative floor, would_clamp, clamp target, raised) and the asked face fraction is applied.
    The comparison of the held floors with experiment X10's own code is not here: X10 is a private experiment.
  2 S56: the camera (exact floats) and the shot key are held through face edits; a camera call re-resolves
  3 S58: Blender's white_balance_temperature is env_draw.blender_wb_temperature(kelvin_applied, reference_k); 'scene'
    switches it off
  4 S64: clipped_share and face_clipped_share equal an independent count on the PNG's own bytes (any channel >= 254)
  5 Y-3: numpy_blender is Blender's numpy (2.3.x), numpy_authority the pinned 2.5.4; both name the CPU dispatch
  6 shot.record: a later render replays a record's camera (equal floats), EV and white balance; another env refused
  7 match:<ref id>: the reference's env rebuilt from its env_spec, its camera, EV and white balance; the document's
    env restored (parts report env OK at the same key); the record's groups equal the reference's
  8 P12's always-present record keys and S57's required ones on the real worker (env_version and mh_env_commit None
    on the M0 rig); P12's pre-check serves compare_shape and compare_colour on two renders when P12 is in the tree
MetaHuman-derived numbers stay in this process: only floors, deltas and counts are printed.
"""
import json
import os
import struct
import sys
import unittest
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m0_common import B, BLENDER_OK, S, TEMPLATE_FACE, Driver, data_ok, face_authority  # noqa: E402
import numpy as np  # noqa: E402
from prim import camera as PC  # noqa: E402

TEMPLATE = {'kind': 'topo', 'face': TEMPLATE_FACE, 'id': f'topo:{TEMPLATE_FACE}'}


def real_server(mode='agent'):
    import m0_worker_test as MW
    w = MW.start_worker()
    w.call('begin', episode=f'p4-{mode}')
    b = B.BlenderBackend(worker=w, face=face_authority(), template=TEMPLATE, mode=mode, built=('face', 'camera'))
    b.load_template()
    s = S.Server(b, budget=200)
    b.bind(s)
    return s, b, Driver(s)


def png_rgb(path):
    """8-bit RGB PNG (non-interlaced) -> uint8 [h, w, 3], decoded here (zlib and the five filters), not by Blender."""
    with open(path, 'rb') as f:
        data = f.read()
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    i, idat, ihdr = 8, [], None
    while i < len(data):
        (n,) = struct.unpack('>I', data[i:i + 4])
        t, body = data[i + 4:i + 8], data[i + 8:i + 8 + n]
        if t == b'IHDR':
            ihdr = struct.unpack('>IIBBBBB', body)
        elif t == b'IDAT':
            idat.append(body)
        i += 12 + n
    w, h, depth, ctype, _c, _f, inter = ihdr
    assert (depth, ctype, inter) == (8, 2, 0), ihdr
    raw = zlib.decompress(b''.join(idat))
    bpp, stride = 3, w * 3
    out = np.zeros((h, stride), np.int32)
    prev = np.zeros(stride, np.int32)
    for y in range(h):
        ft = raw[y * (stride + 1)]
        line = np.frombuffer(raw, np.uint8, stride, y * (stride + 1) + 1).astype(np.int32)
        cur = np.zeros(stride, np.int32)
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 255
        else:
            for x in range(stride):
                a = cur[x - bpp] if x >= bpp else 0
                b, c = prev[x], (prev[x - bpp] if x >= bpp else 0)
                if ft == 1:
                    p = a
                elif ft == 3:
                    p = (a + b) // 2
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    p = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                cur[x] = (line[x] + p) & 255
        out[y], prev = cur, cur
    return out.reshape(h, w, 3).astype(np.uint8)


BLENDER_WHY = ('needs Blender 5.2.3 and the MetaHuman data: set M0_BLENDER=1 and $CHARGEN_BLENDER (one Blender at a '
               f'time), with {B.MH_LIB}/face_model_presets.npz and {B.E2_OUT}/controls_anchored.npz present (set '
               '$CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')


@unittest.skipUnless(BLENDER_OK and data_ok(), BLENDER_WHY)
class CameraShot(unittest.TestCase):
    report = {}

    @classmethod
    def setUpClass(cls):
        cls.s, cls.b, cls.d = real_server('generator')

    @classmethod
    def tearDownClass(cls):
        cls.b.close()
        print('\nP4 camera report:', json.dumps(cls.report, sort_keys=True), flush=True)

    def render(self, views=('front',), tier='P0'):
        r, res = self.d.cell([('render', {'views': list(views), 'tier': tier})])
        self.assertIn('ok', r[0], (r, res))
        return [self.s.images[x['image_id']] for x in r[0]['ok']]

    def test_1_s62_bust_edge_recorded(self):
        """The shot record holds the bust-edge report on the template face, and the asked face fraction is applied."""
        rec = self.render()[0]['shot']
        self.assertTrue(rec['resolved'])
        self.assertEqual(rec['bust_edge']['policy'], 'report')
        for k in ('floor', 'floor_conservative', 'would_clamp', 'clamp_target', 'raised'):
            self.assertIn(k, rec['bust_edge'])                                    # report = recorded, not silent
        self.assertEqual(rec['face_frac_applied'], rec['face_frac_asked'])
        self.report['s62'] = {'edge_in_frame_front': rec['bust_edge']['edge_in_frame']}

    def test_2_s56_held_through_face_edits(self):
        d = self.d
        d.cell([('camera.set_view', {'yaw_deg': 12.0})])
        d.cell([('face.start_from', {})])
        a = self.render()[0]['shot']
        self.assertTrue(a['resolved'])
        d.cell([('face.start_from', {}), ('face.adjust_jaw_width', {'delta_mm': 2.0})])
        self.b.materialize()                     # a cell does not materialize (only render and digests do)
        meta, _ = self.b.worker.call('eval_mesh', armature=False)
        b2 = self.render()[0]['shot']
        self.assertFalse(b2['resolved'])
        self.assertNotEqual(meta['frame']['ctr'], a['held']['ctr'])            # the face moved under the camera
        self.assertEqual(b2['camera'], a['camera'])
        self.assertEqual(b2['camera10'], a['camera10'])
        self.assertEqual(b2['shot_key'], a['shot_key'])
        self.assertNotEqual(b2['face_key'], a['face_key'])
        d.cell([('camera.set_view', {'yaw_deg': 0.0})])
        c = self.render()[0]['shot']
        self.assertTrue(c['resolved'])
        self.assertNotEqual(c['camera']['location'], a['camera']['location'])
        px = c['projection']['px_face_ctr']
        self.assertAlmostEqual(px[0], 384 * 0.5, delta=0.6)                    # S56: ctr at (0.5 W, face_y H)
        self.assertAlmostEqual(px[1], 512 * 0.45, delta=0.6)
        self.report['s56'] = {'ctr_moved_mm': round(1000 * float(np.linalg.norm(np.subtract(meta['frame']['ctr'],
                                                                                                a['held']['ctr']))), 3)}

    def test_3_s58_white_balance(self):
        ed = B._env_draw()
        self.d.cell([('camera.set_white_balance', {'kelvin': 5000.0, 'tint_offset': 2.0})])
        rec = self.render()[0]['shot']
        self.assertEqual((rec['kelvin_applied'], rec['reference_k']), (5000.0, 6500.0))
        self.assertEqual(rec['blender_temperature_k'], ed.blender_wb_temperature(5000.0, 6500.0))
        self.assertEqual(rec['blender_tint'], ed.blender_wb_tint(2.0))
        self.d.cell([('camera.set_white_balance', {'kelvin': 'scene', 'tint_offset': 0.0})])
        rec = self.render()[0]['shot']
        self.assertIsNone(rec['kelvin_applied'])
        self.assertIsNone(rec['blender_temperature_k'])

    def test_4_s64_clip_shares(self):
        self.d.cell([('camera.set_ev_offset', {'ev': 2.0})])
        im = self.render()[0]
        self.d.cell([('camera.set_ev_offset', {'ev': 0.0})])
        rec = im['shot']
        rgb = png_rgb(im['file'])
        clip = (rgb >= 254).any(-1)
        self.assertEqual(rec['clipped_share'], round(float(clip.mean()), 6))
        x0, y0, x1, y1 = [int(round(v)) for v in rec['face_px_box']]
        self.assertEqual(rec['face_clipped_share'], round(float(clip[max(0, y0):y1, max(0, x0):x1].mean()), 6))
        n254 = int(((rgb == 254).any(-1) & ~(rgb == 255).any(-1)).sum())
        self.report['s64'] = {'clipped_share': rec['clipped_share'], 'face_clipped_share': rec['face_clipped_share'],
                              'pixels_at_254_only': n254, 'ev': rec['ev']}
        self.assertEqual(rec['ev'], rec['ev_offset'] + 0.0)

    def test_5_y3_numpy(self):
        rec = self.render()[0]['shot']
        self.assertTrue(rec['numpy_blender'].startswith('numpy 2.3.'), rec['numpy_blender'])
        self.assertTrue(rec['numpy_authority'].startswith('numpy 2.5.4;'), rec['numpy_authority'])
        for k in ('numpy_blender', 'numpy_authority'):
            self.assertIn('; dispatched ', rec[k])
        self.report['y3'] = {k: rec[k] for k in ('numpy_blender', 'numpy_authority')}

    def test_6_shot_record_replay(self):
        d = self.d
        d.cell([('camera.set_view', {'yaw_deg': -20.0, 'pitch_deg': 5.0}), ('camera.set_ev_offset', {'ev': 0.5})])
        a = self.render(views=('left34',))[0]
        d.cell([('camera.set_view', {'yaw_deg': 8.0}), ('camera.set_ev_offset', {'ev': -1.0}),
                ('camera.set_lens', {'focal_mm': 50.0})])
        with self.assertRaises(S.Refused):
            self.b.replay_shot(dict(a['shot'], mh_env_commit='abc1234'))
        self.assertEqual(self.b.replay_shot(a['shot']), {'ok': True, 'view': 'left34'})
        r = self.render(views=('left34',))[0]
        self.assertTrue(r['shot']['replayed'])
        self.assertFalse(r['shot']['metered'])
        for k in ('camera', 'camera10', 'ev', 'view_dir', 'held', 'wb'):
            self.assertEqual(r['shot'][k], a['shot'][k], k)
        same_png = open(r['file'], 'rb').read() == open(a['file'], 'rb').read()
        self.report['replay'] = {'png_bytes_equal': same_png}

    def test_7_match_render(self):
        """match:<ref id>: a reference rendered on another env (rig azimuth 35) and other slots;
        an agent-mode server with other slots and another face renders match:ref1 at P2: the worker builds the
        reference's env from its env_spec, renders under its camera, EV and white balance (never metered), restores
        the document's env (parts report env OK, same key), and the record's groups equal the reference's."""
        d = self.d
        d.cell([('camera.set_view', {'yaw_deg': -10.0}), ('camera.set_ev_offset', {'ev': 0.25}),
                ('camera.set_white_balance', {'kelvin': 5600.0, 'tint_offset': 0.0})])
        keep = self.b.specs
        self.b.specs = lambda *a, **k: dict(keep(*a, **k), env={'rig': 'studio', 'az_offset_deg': 35.0})
        try:
            ref_im = self.render(views=('left34',), tier='P0')[0]
        finally:
            self.b.specs = keep
        ref = {'image_id': 'ref1', 'view': 'left34', 'size': ref_im['size'], 'file': ref_im['file'],
               'shot': json.loads(json.dumps(ref_im['shot']))}
        self.b._refs = [ref]
        self.s.refs = {'ref1': dict(ref, kind='reference', tier='ref', version=None, state=None)}
        self.s.images['ref1'] = self.s.refs['ref1']
        self.b.mode = 'agent'
        try:
            d.cell([('face.start_from', {}), ('camera.set_view', {'yaw_deg': 15.0}),
                    ('camera.set_ev_offset', {'ev': 1.0}), ('camera.set_lens', {'focal_mm': 50.0})])
            self.b.materialize()
            before = self.b.worker.call('stats')['parts']
            m = self.render(views=('match:ref1',), tier='P2')[0]
            after = self.b.worker.call('stats')['parts']
        finally:
            self.b.mode = 'generator'
        shot, rec = m['shot'], ref['shot']
        for k in PC.MATCH_COPY + tuple(PC.env_keys(rec)):
            if k in PC.MATCH_IF_HELD and k not in rec:     # P3's rebase: copied only when the reference holds it
                self.assertNotIn(k, shot, k)                # (an M0-rig reference: no n_lights_built)
                continue
            self.assertEqual(shot.get(k, 'missing'), rec[k], k)
        self.assertEqual(S.Server._shot(m), S.Server._shot(ref))
        self.assertEqual(shot['res'], [768, 1024])                                  # the call's tier
        self.assertTrue(shot['matched'])
        self.assertFalse(shot['metered'])
        self.assertEqual({p: (after[p]['status'], after[p]['key']) for p in ('face', 'env', 'camera')},
                         {p: (before[p]['status'], before[p]['key']) for p in ('face', 'env', 'camera')})
        nxt = self.render()[0]['shot']                                             # the document's own env again
        self.assertEqual(nxt['env_spec'], {'rig': 'studio', 'az_offset_deg': 20.0})
        self.report['match'] = {'ok': True, 'ref_res': rec['res'], 'match_res': shot['res']}

    def test_8_always_present_fields(self):
        """The coordinator's must of 16 Nov (P12 landing before P3): the real worker's records carry P12's always-
        present keys and S57's required ones; on the M0 rig (no P3 world) env_version and mh_env_commit are None;
        P12's pre-check (when in the tree) serves compare_shape and compare_colour on a reference and a render."""
        from m1_camera_pure_test import P12_ALWAYS, P12_REQUIRED, p12_rules
        a = self.render(tier='P1')[0]['shot']
        b = self.render(tier='P1')[0]['shot']
        rig = 'world' not in (self.b.specs()['env'] or {})
        for rec in (a, b):
            self.assertEqual([k for k in P12_ALWAYS + P12_REQUIRED if k not in rec], [])
            self.assertEqual(rec['colour_model'], PC.COLOUR_MODEL)
            self.assertEqual(rec['env_spec_sha256'], PC.env_spec_sha256(rec['env_spec']))
            if rig:
                self.assertEqual((rec['world_kind'], rec['env_version'], rec['mh_env_commit']), ('rig', None, None))
        p12 = p12_rules()
        if p12 is not None:
            MR, MU = p12
            ref = {'id': 'ref1', 'kind': 'reference', 'tier': 'ref', 'shot': a}
            ren = {'id': 'r2', 'kind': 'render', 'tier': 'P1', 'shot': b}
            MU.pre_check(MR.spec('measure.compare_shape'), {'refs': [ref], 'renders': [ren]})
            MU.pre_check(MR.spec('measure.compare_colour'), {'ref': [ref], 'render': [ren]})
        self.report['always_present'] = {'rig': rig, 'p12_pre_check': p12 is not None}


if __name__ == '__main__':
    unittest.main(verbosity=2)
