"""P4 (camera and shot), the authority side without Blender.

    cd procedural-heads && nice -n 19 <the lfm3-probe venv>/bin/python -I -B scene_server/tests/m1_camera_pure_test.py

What each class checks:
  Rows          prim/camera's rows, defaults and ranges are api.json's; slots_of fills defaults, keeps a partial call's
                other arguments, fails closed; the view composition
  Calls         camera calls through the real backend: replies None ({ok}); set_white_balance's note; a bad
                slot refused with the document unchanged
  WhiteBalance  wb_of = wb_rule.clamp_kelvin on 2,000 random (kelvin, reference) pairs; 'scene' is off (S58)
  Held          S56 on a fake worker: resolved at the first render, held through a face edit (same camera bytes),
                re-resolved after a camera call and after its undo to other slots; one resolution per render call
  Keys          eps seed and shot key: no face key, no env 'up' key, no lens / framing / EV offset in the eps key
  EnvBlock      the record's env block from P3's world dicts (hdri, grey) and the M0 rig; replay's env re-check
                treats None as a value (the coordinator's 16 Nov mapping)
  Floor         FLOOR_POLICY is 'report'; the clamp, its 2-pixel inset, the cap; grey never
  Replay        shot.record: refused for the agent, on another env, for another view; the next render replays it
  Digests       digests() and submit leave out env and camera: live = rebuild after camera calls and renders
  Clip          S64's threshold: any channel >= 254 of 255
  NumpyText     Y-3's line for this numpy
  Match         match:<ref id> on the fake worker: the reference's groups field by field (P12's light and ev
                groups whole), the env built from the record and restored, the document and camera state unchanged,
                the fixed refusals, the HDRI gate on P3's manifest (box-like: no catalogue, no people file), a
                worker that does not reproduce any verified field caught
  MatchPure     the Blender-side helpers (no re-metering, the camera round trip, rotation_mode reset)
  MatchWorker   the worker's payload checks, the env swap and restore, held frames with every view's floors
  EnvSpec       P3's canonical sha, the record-integrity equality, env-field determinism
  NoLeak        no value of a match record's light, env or ev groups in any agent-visible text
  PostRender    the post-render zone check (generator margin, unknown zones), the backend's mode check
  RigRecord     P12's always-present keys on M0-rig records (env_version, mh_env_commit None); P12's pre-check serves
                compare_shape / compare_colour on two of them (when P12 is in the tree; the coordinator's 16 Nov must)

The authority-side classes (Calls, Held, Replay, Digests, Match, NoLeak, the determinism check) run on every machine:
the real FaceAuthority with D:, the stub authority without it (m1_camera_common.face; review fix 8). SelfTest needs
D:.
"""
import copy
import json
import os
import random
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from m0_common import B, S, SD, Driver, data_ok, face_authority, snapshot  # noqa: E402
import m1_camera_common as MC  # noqa: E402
import numpy as np  # noqa: E402
import wb_rule  # noqa: E402  (serverlib, on the path through backend)
from prim import camera as PC  # noqa: E402
from prim import shot as SH  # noqa: E402
import hdri_rule  # noqa: E402  (serverlib, on the path through backend)
from testneeds import dir_reason, needs_file  # noqa: E402

# Every view of a camera call or a render is checked against the held-out view band, which hdri_rule.camera_zone reads
# from the registration alone; without it every view is refused (fail closed)
needs_registration = needs_file(os.path.relpath(hdri_rule.H3_REGISTRATION, ROOT),
                                'the registration of the held-out view band')
FACE_DATA = '; '.join(r for r in (
    dir_reason('CHARGEN_MH_LIB', B.MH_LIB, 'the MetaHuman library', ('face_model_presets.npz',)),
    dir_reason('CHARGEN_E2_OUT', B.E2_OUT, 'the face controls built from the MetaHuman library',
               ('controls_anchored.npz',))) if r) or 'needs the MetaHuman library and the face controls built from it'

HDRI_WORLD = {'kind': 'hdri', 'hdri_id': 'zz_fixture', 'md5': '0' * 32, 'rotation_deg': 90.0, 'strength': 1.0,
              'whitebalance_k': 2200.0, 'class': 'interior', 'files_hash': 'f' * 40, 'manifest_sha256': 'a' * 64,
              'subset_sha256': 'b' * 64}
GREY_WORLD = {'kind': 'grey', 'level': 0.35, 'rgb': [0.5, 0.5, 0.52]}
LIGHT = {'name': 'rig_studio_key', 'kind': 'softbox', 'azimuth_deg': 40.0, 'elevation_deg': 35.0, 'distance_m': 1.5,
         'size_m': 0.5, 'power_w': 100.0, 'colour_k': None, 'reference_k': 2200.0, 'rgb': [1.0, 1.0, 1.0],
         'colour_from': None, 'colour_model': 'bradford'}


def server(mode='agent', bad_yaw=0.0, factory=False, refs=(), env=None):
    """A real backend and proto server on the fake RenderWorker. env: the env part's spec in place of the M0 rig (a
    P3-style world dict, until P3's specs() lands)."""
    w = MC.RenderWorker(bad_yaw=bad_yaw)
    b = B.BlenderBackend(worker=w, face=MC.face(), built=('face', 'camera'), mode=mode, refs=refs,
                         template={'kind': 'topo', 'face': 'L2_1048', 'id': 'topo:L2_1048'},
                         worker_factory=(lambda: MC.RenderWorker()) if factory else None)
    if env is not None:
        specs = b.specs
        b.specs = lambda *a, **k: dict(specs(*a, **k), env=copy.deepcopy(env), camera=b._camera_spec(env))
    s = S.Server(b, budget=24)
    b.bind(s)
    MC.no_file_check(b)
    return s, b, w, Driver(s)


class Rows(unittest.TestCase):
    def test_rows_defaults_and_ranges_are_api_json(self):
        for name, args in PC.ROWS.items():
            A = SD.LANG.prims[name]
            self.assertEqual(sorted(A), sorted(args), name)
            for a in args:
                self.assertEqual(A[a].get('default'), PC.DEFAULTS[a], (name, a))
                if a != 'dof':
                    self.assertEqual(tuple(A[a]['range']), PC.RANGES[a], (name, a))
        self.assertEqual(set(PC.ROWS), {n for n in SD.LANG.prims if n.startswith('camera.')})

    def test_slots_defaults_and_partial_calls(self):
        self.assertEqual(PC.slots_of({}), PC.DEFAULTS)
        slots = {('camera.set_view', ()): {'yaw_deg': 20}, ('camera.set_framing', ()): {'face_y': 0.5}}
        cs = PC.slots_of(slots)
        self.assertEqual((cs['yaw_deg'], cs['pitch_deg'], cs['face_y'], cs['face_frac']), (20.0, 0.0, 0.5, 0.36))
        self.assertIsInstance(cs['yaw_deg'], float)

    def test_slots_fail_closed(self):
        for slots in ({('camera.set_view', ()): {'yaw_deg': 96.0}}, {('camera.set_view', ()): {'yaw_deg': True}},
                      {('camera.set_view', ()): {'yaw_deg': float('nan')}}, {('camera.set_view', ()): {'zoom': 1}},
                      {('camera.set_orbit', ()): {}}, {('camera.set_view', (('r', 'a'),)): {'yaw_deg': 1.0}},
                      {('camera.set_white_balance', ()): {'kelvin': 'auto'}},
                      {('camera.set_aperture', ()): {'dof': 1}}):
            with self.subTest(slots=slots), self.assertRaises(PC.CameraRefused):
                PC.slots_of(slots)

    def test_view_composition(self):
        cs = dict(PC.DEFAULTS, yaw_deg=20.0, pitch_deg=5.0, roll_deg=-3.0)
        self.assertEqual(PC.view_dir(cs, 'front'), {'yaw': 20.0, 'pitch': 5.0, 'roll': -3.0})
        self.assertEqual(PC.view_dir(cs, 'left34')['yaw'], 55.0)
        self.assertEqual(PC.view_dir(cs, 'right34')['yaw'], -15.0)
        self.assertEqual(PC.view_dir(dict(cs, yaw_deg=95.0), 'left90')['yaw'], -175.0)
        self.assertEqual(PC.view_dir(dict(cs, yaw_deg=-90.0), 'right90')['yaw'], 180.0)
        for v in ('match:ref1', 'close:hair', 'back'):
            with self.assertRaises(PC.CameraRefused):
                PC.view_dir(cs, v)

    def test_same_dir_wraps_at_180(self):
        """Review NIT 10: yaw +180 and -180 are one direction (a profile view after a turn lands there)."""
        self.assertTrue(PC.same_dir((180.0, 0.0), (-180.0, 0.0)))
        self.assertTrue(PC.same_dir((179.99999, 3.0), (-179.99999, 3.0)))
        self.assertFalse(PC.same_dir((179.9, 3.0), (-179.9, 3.0)))
        self.assertFalse(PC.same_dir((0.0, 0.0), (0.0, 0.001)))

    def test_location_direction_round_trip(self):
        rng = random.Random(4)
        for _ in range(500):
            y, p = rng.uniform(-180, 180), rng.uniform(-30, 30)
            loc, _d = MC.place(MC.FRAME, PC.photostyle_spec(PC.DEFAULTS, {'yaw': y, 'pitch': p, 'roll': 0.0}))
            got = PC.dir_of_location(loc, MC.FRAME['ctr'])
            self.assertTrue(PC.same_dir(got, (y, p), 1e-9), (y, p, got))


class Calls(unittest.TestCase):
    @needs_registration
    def test_camera_replies_are_none(self):
        s, b, w, d = server()
        for name, kw in (('camera.set_view', {'yaw_deg': 10.0}), ('camera.set_lens', {'focal_mm': 50.0}),
                         ('camera.set_aperture', {'fstop': 8.0, 'dof': False}), ('camera.set_framing', {'face_frac': 0.3}),
                         ('camera.set_ev_offset', {'ev': 0.5}), ('camera.set_white_balance', {'kelvin': 5000.0})):
            r = d.one(name, **kw)
            self.assertEqual(r.get('ok', 'missing'), None, (name, r))

    @needs_registration
    def test_the_camera_is_built_with_any_built(self):
        """The rebase onto 4884614: `built` defaults to default_built(template) (P5, P6), which names no camera; the
        camera part is built on every template (ALWAYS_BUILT), so the episode's backend (built=None, as episode.py
        makes it) and an explicit built without 'camera' take camera calls."""
        self.assertEqual(B.ALWAYS_BUILT, ('camera',))
        for built in (None, ('face',)):
            b = B.BlenderBackend(worker=MC.RenderWorker(), face=MC.face(), built=built,
                                 template={'kind': 'topo', 'face': 'L2_1048', 'id': 'topo:L2_1048'})
            s = S.Server(b, budget=24)
            b.bind(s)
            self.assertNotIn('camera', b.built)
            r = Driver(s).one('camera.set_view', yaw_deg=10.0)
            self.assertEqual(r.get('ok', 'missing'), None, (built, r))

    def test_default_spec_is_the_backends_on_an_empty_document(self):
        """PC.default_spec (P5's and P6's worker tests send it) is what the backend sends before any camera call,
        on the M0 rig and on a P3 HDRI world."""
        s, b, w, d = server()
        for env in (None, {'rig': 'studio', 'az_offset_deg': 20.0}, {'world': HDRI_WORLD, 'lights': []}):
            with self.subTest(env=env):
                self.assertEqual(PC.default_spec(env), b._camera_spec(env))
        self.assertTrue(PC.default_spec({'world': HDRI_WORLD, 'lights': []})['hdri_shot'])
        import worker as W
        order = B.C.with_keys({'face': {'template': 'stub:test', 'rest_sha256': None, 'source': None},
                               'env': {'rig': 'studio', 'az_offset_deg': 20.0}, 'camera': PC.default_spec()})
        self.assertIsNone(W.spec_problems(order, B.C.PartCache()))          # the worker takes it

    def test_white_balance_note(self):
        s, b, w, d = server()
        r, res = d.cell([('camera.set_white_balance', {'kelvin': 5000.0})])
        self.assertIn('ok', r[0])
        self.assertTrue(any('kelvin 5000 applied' in n and '6500' in n for n in res['notes']), res['notes'])
        r, res = d.cell([('camera.set_white_balance', {'kelvin': 'scene'})])
        self.assertTrue(any('white balance is off' in n for n in res['notes']), res['notes'])

    def test_white_balance_note_when_clamped(self):
        s, b, w, d = server()
        b.specs = lambda *a, **k: {'env': {'world': HDRI_WORLD, 'lights': []}}       # a 2200 K scene (fake world dict)
        r, res = d.cell([('camera.set_white_balance', {'kelvin': 10000.0})])
        note = [n for n in res['notes'] if 'set_white_balance' in n][0]
        self.assertIn('outside this scene\'s valid range 1800-3218 K', note)
        self.assertIn(f'{wb_rule.clamp_kelvin(10000.0, 2200.0)[0]:.2f} K is applied', note)
        self.assertIn('document keeps 10000', note)


class Zone(unittest.TestCase):
    """prim/camera.check_zone on the committed registration (no D:): band refused in every mode, margin refused for
    builder-written views only, clear allowed, an error or a non-zone answer refused (fail closed)."""

    @needs_registration
    def test_zones_by_mode(self):
        for mode in ('agent', 'generator'):
            with self.assertRaises(PC.CameraRefused):
                PC.check_zone(55.0, 0.0, mode, 'x')
            self.assertEqual(PC.check_zone(0.0, 0.0, mode, 'x'), ('clear', 50.0))
        z, m = PC.check_zone(45.0, 0.0, 'agent', 'x')
        self.assertEqual(z, 'margin')
        self.assertAlmostEqual(m, 5.0, places=9)
        with self.assertRaises(PC.CameraRefused) as cm:
            PC.check_zone(45.0, 0.0, 'generator', 'x')
        self.assertIn('builder-written views keep the margin', str(cm.exception))
        self.assertEqual(PC.check_zone(45.0, 0.0, 'rebuild', 'x')[0], 'margin')      # the agent's views, rebuilt
        for mode in ('agnet', '', None, 'oracle'):                       # review fix 6: an unknown mode never passes
            with self.subTest(mode=mode), self.assertRaises(PC.CameraRefused):
                PC.check_zone(45.0, 0.0, mode, 'x')
        self.assertEqual(PC.MARGIN_MODES, ('agent', 'rebuild'))

    def test_the_backend_refuses_an_unknown_mode(self):
        self.assertEqual(PC.MODES, ('agent', 'generator', 'rebuild'))        # review NIT 1: the list itself, pinned
        self.assertEqual(PC.MARGIN_MODES, ('agent', 'rebuild'))
        for mode in ('agnet', 'Agent', '', None, 'oracle'):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                B.BlenderBackend(worker=None, face=MC.face(), mode=mode)
        for mode in PC.MODES:
            self.assertEqual(B.BlenderBackend(worker=None, face=MC.face(), mode=mode).mode, mode)

    def test_fail_closed(self):
        import hdri_rule
        for kw in ({'side_effect': RuntimeError('boom')}, {'return_value': ('maybe', 9.0, '')},
                   {'return_value': ('band', None, 'fail closed')}):
            with self.subTest(kw=kw), mock.patch.object(hdri_rule, 'camera_zone', **kw):
                with self.assertRaises(PC.CameraRefused):
                    PC.check_zone(0.0, 0.0, 'agent', 'x')


class WhiteBalance(unittest.TestCase):
    def test_parity_with_wb_rule(self):
        rng = random.Random(58)
        n_clamped = 0
        for _ in range(2000):
            ref = rng.choice([6500.0, rng.uniform(2000.0, 17000.0)])
            k = rng.uniform(1800.0, 50000.0)
            w = PC.wb_of(dict(PC.DEFAULTS, kelvin=k, tint_offset=3.0), ref)
            self.assertEqual((w['kelvin_applied'], w['kelvin_clamped']), wb_rule.clamp_kelvin(k, ref))
            self.assertEqual(w['kelvin_clamped'], w['kelvin_applied'] != k)
            self.assertEqual(w['valid_kelvin'], list(wb_rule.valid_kelvin(ref)))
            self.assertEqual((w['reference_k'], w['tint_offset'], w['kelvin_asked']), (ref, 3.0, k))
            n_clamped += w['kelvin_clamped']
        self.assertGreater(n_clamped, 100)

    def test_scene_is_off(self):
        w = PC.wb_of(PC.DEFAULTS, 2200.0)
        self.assertEqual((w['kelvin_asked'], w['kelvin_applied'], w['kelvin_clamped']), ('scene', None, False))

    def test_reference(self):
        self.assertEqual(PC.reference_k({'rig': 'studio', 'az_offset_deg': 20.0}), 6500.0)
        self.assertEqual(PC.reference_k({'world': HDRI_WORLD}), 2200.0)
        self.assertEqual(PC.reference_k({'world': dict(HDRI_WORLD, whitebalance_k=None)}), 6500.0)
        self.assertEqual(PC.reference_k({'world': GREY_WORLD}), 6500.0)


class Held(unittest.TestCase):
    def render(self, s, d, views=('front',)):
        r, res = d.cell([('render', {'views': list(views), 'tier': 'P0'})])
        self.assertIn('ok', r[0], (r, res))
        return [s.images[x['image_id']]['shot'] for x in r[0]['ok']]

    @needs_registration
    def test_held_through_a_face_edit(self):
        s, b, w, d = server()
        d.cell([('face.start_from', {})])
        a = self.render(s, d)[0]
        self.assertTrue(a['resolved'])
        self.assertIsNone(w.specs['camera']['held'])
        d.cell([('face.start_from', {})])                      # the face changes: the frame would move
        b2 = self.render(s, d)[0]
        self.assertNotEqual(w.frame()['ctr'], a['held']['ctr'])
        self.assertFalse(b2['resolved'])
        self.assertEqual(w.specs['camera']['held'], a['held'])
        self.assertEqual(b2['camera'], a['camera'])
        self.assertEqual(b2['shot_key'], a['shot_key'])
        self.assertEqual(S.Server._shot(s.images['r1']), S.Server._shot(s.images['r2']))   # compare_edit's one shot
        self.assertEqual(w.resolutions, 1)

    @needs_registration
    def test_a_camera_call_re_resolves(self):
        s, b, w, d = server()
        d.cell([('face.start_from', {})])
        a = self.render(s, d)[0]
        d.cell([('face.start_from', {})])
        d.cell([('camera.set_lens', {'focal_mm': 50.0})])
        c = self.render(s, d)[0]
        self.assertTrue(c['resolved'])
        self.assertNotEqual(c['held']['ctr'], a['held']['ctr'])        # the new face's frame
        self.assertEqual(w.resolutions, 2)
        d.cell([('camera.set_lens', {'focal_mm': 85.0})])              # back to the first slots: held for those?
        e = self.render(s, d)[0]
        self.assertTrue(e['resolved'])                                 # only the last resolution is held
        self.assertEqual(w.resolutions, 3)
        f = self.render(s, d)[0]
        self.assertFalse(f['resolved'])

    @needs_registration
    def test_undo_of_a_camera_call(self):
        s, b, w, d = server()
        a = self.render(s, d)[0]
        d.cell([('camera.set_view', {'yaw_deg': 10.0})])
        s.begin('undo', client=d.tok)
        self.assertIn('ok', s.handle('doc.undo', {'cells': 1}, client=d.tok))
        s.end(True)
        g = self.render(s, d)[0]
        self.assertFalse(g['resolved'])                                # the slots are the held ones again
        self.assertEqual(g['camera'], a['camera'])

    @needs_registration
    def test_one_resolution_per_render_call(self):
        s, b, w, d = server()
        shots = self.render(s, d, views=('front', 'left34', 'right90'))
        self.assertEqual(w.resolutions, 1)
        self.assertTrue(all(x['resolved'] for x in shots))
        self.assertEqual(len({str(x['held']) for x in shots}), 1)

    def test_world_kind_change_re_resolves(self):
        cs = dict(PC.DEFAULTS)
        rig, grey, hdri = {'rig': 'studio'}, {'world': GREY_WORLD}, {'world': HDRI_WORLD}
        self.assertEqual(PC.held_key(cs, rig), PC.held_key(dict(cs), {'rig': 'studio', 'az_offset_deg': 5.0}))
        self.assertNotEqual(PC.held_key(cs, rig), PC.held_key(cs, hdri))
        self.assertNotEqual(PC.held_key(cs, grey), PC.held_key(cs, hdri))
        self.assertEqual(PC.held_key(cs, hdri), PC.held_key(cs, {'world': dict(HDRI_WORLD, hdri_id='zz_other')}))
        self.assertNotEqual(PC.held_key(cs, rig), PC.held_key(dict(cs, ev=0.5), rig))


class Keys(unittest.TestCase):
    def test_eps_seed(self):
        env = {'world': HDRI_WORLD, 'lights': [LIGHT]}
        d = {'yaw': 35.0, 'pitch': 0.0, 'roll': 0.0}
        k = PC.eps_seed(d, env)
        self.assertEqual(PC.eps_seed(dict(d), dict(env, part='env', up={'face': 'a' * 64}, key='b' * 64)), k)
        self.assertEqual(PC.eps_seed(dict(d, roll=5.0), env), k)
        self.assertNotEqual(PC.eps_seed(dict(d, yaw=-35.0), env), k)
        self.assertNotEqual(PC.eps_seed(d, {'world': dict(HDRI_WORLD, rotation_deg=91.0), 'lights': [LIGHT]}), k)
        self.assertTrue(0 <= k < 2 ** 64)
        import hashlib
        want = int.from_bytes(hashlib.sha256(b'chargen p3 eps v1|' + PC.canon(
            {'yaw': 35.0, 'pitch': 0.0, 'env': env})).digest()[:8], 'big')
        self.assertEqual(k, want)

    def test_shot_key(self):
        a = PC.shot_key({'yaw': 0.0}, {'location': [0, 1, 2]}, {'rig': 'studio'}, {'k': None}, 0.0)
        self.assertNotEqual(a, PC.shot_key({'yaw': 0.0}, {'location': [0, 1, 2]}, {'rig': 'studio'}, {'k': None}, 0.5))
        self.assertEqual(len(a), 64)

    def test_a_white_balance_change_changes_the_shot_key(self):
        """Review SHOULD 4: two shots that differ only in white balance are two shots (compare_edit refuses across
        them through S57's shot_key)."""
        d, cam, light = {'yaw': 0.0, 'pitch': 0.0, 'roll': 0.0}, {'location': [0, 1, 2]}, {'rig': 'studio'}
        base = PC.wb_of(dict(PC.DEFAULTS, kelvin=5000.0), 6500.0)
        a = PC.shot_key(d, cam, light, base, 0.0)
        for other in (PC.wb_of(dict(PC.DEFAULTS, kelvin=5600.0), 6500.0),
                      PC.wb_of(dict(PC.DEFAULTS, kelvin=5000.0, tint_offset=4.0), 6500.0),
                      PC.wb_of(PC.DEFAULTS, 6500.0)):
            with self.subTest(other=other):
                self.assertNotEqual(PC.shot_key(d, cam, light, other, 0.0), a)
        self.assertEqual(PC.shot_key(d, cam, light, copy.deepcopy(base), 0.0), a)


class EnvBlock(unittest.TestCase):
    def test_hdri(self):
        e = PC.env_block({'world': HDRI_WORLD, 'lights': [LIGHT], 'version': 'env_v1', 'part': 'env', 'up': {}},
                         env_version='env_draw v5 (2026-11-11, fix4)', mh_env_commit=None, frozen_sha256='c' * 64)
        self.assertEqual(e, {'world_kind': 'hdri', 'reference_k': 2200.0, 'colour_model': 'bradford',
                             'env_version': 'env_draw v5 (2026-11-11, fix4)', 'mh_env_commit': None,
                             'lights': [LIGHT], 'hdri_id': 'zz_fixture', 'hdri_md5': '0' * 32,
                             'hdri_files_hash': 'f' * 40, 'stats_subset_sha256': 'b' * 64, 'stats_sha256': 'c' * 64,
                             'stats_label': 'frozen', 'manifest_sha256': 'a' * 64, 'rotation_deg': 90.0,
                             'strength': 1.0})

    def test_grey_has_no_hdri_or_stats_keys(self):
        e = PC.env_block({'world': GREY_WORLD, 'lights': []}, env_version='v', mh_env_commit='abc1234')
        self.assertEqual(e['world_kind'], 'grey')
        self.assertEqual((e['level'], e['rgb'], e['reference_k']), (0.35, [0.5, 0.5, 0.52], 6500.0))
        self.assertFalse([k for k in e if k.startswith(('hdri', 'stats'))])

    def test_rig(self):
        e = PC.env_block({'rig': 'studio', 'az_offset_deg': 20.0}, env_version='v', mh_env_commit='x')
        self.assertEqual(e, {'world_kind': 'rig', 'reference_k': 6500.0, 'colour_model': 'bradford',
                             'env_version': None, 'mh_env_commit': None})

    def test_p3s_shot_keys_are_covered(self):
        """Item 5 of the final rebase: P3's exact shot key sets (prim/env SHOT_KEYS_COMMON / _HDRI / _GREY;
        P3's turn comes after P4, so this skips until then). Every key P3's worker writes is an env key (match:'s env
        check compares it and the match copies it), copied (MATCH_COPY) or verified after the render (MATCH_VERIFY),
        metered apart (a match never meters; P12 'varies'); per world kind, PC.env_block emits every env key P3
        writes (else _match_record's "another env build" refuses every match of that kind); P12's S57 table classifies
        every key (P12 150d3ef: n_lights_built in the light group). As of 16 Nov 17:2x two keys fail here until P3's
        rebase settles them: n_lights_built (P3's worker writes it, in P12's light group: MATCH_VERIFY and MATCH_COPY
        should take it, copied only when the reference holds it) and a grey world's manifest_sha256 (env_block has
        none for grey, so every grey match would be refused)."""
        try:
            from prim import env as PE
            sets = {'hdri': PE.SHOT_KEYS_COMMON + PE.SHOT_KEYS_HDRI, 'grey': PE.SHOT_KEYS_COMMON + PE.SHOT_KEYS_GREY}
        except (ImportError, AttributeError):
            self.skipTest('P3 (prim/env.SHOT_KEYS_*) is not in this tree yet')
        covered = set(PC.ENV_KEYS) | set(PC.MATCH_COPY) | set(PC.MATCH_VERIFY) | {'metered'}
        worlds = {'hdri': {'world': HDRI_WORLD, 'lights': [LIGHT]}, 'grey': {'world': GREY_WORLD, 'lights': [LIGHT]}}
        p12 = p12_rules()
        for kind, keys in sets.items():
            emitted = set(PC.env_block(worlds[kind], 'v', None, 'c' * 64))
            bad = {'not compared, copied or verified': sorted(set(keys) - covered),
                   'env keys env_block does not emit': sorted((set(keys) & set(PC.ENV_KEYS)) - emitted),
                   'env keys P3 does not write': sorted(emitted - set(keys))}
            if p12 is not None:
                row = p12[1].SHOT_TABLE[PC.RECORD_VERSION]
                bad['not in P12\'s table'] = sorted(set(keys) - set(row['varies']).union(*(row[g] for g in
                                                                                            p12[1].GROUPS)))
            with self.subTest(kind=kind):
                self.assertEqual({k: v for k, v in bad.items() if v}, {})

    def test_env_version_is_mh_envs(self):
        self.assertEqual(B._env_draw().ENV_VERSION, 'env_draw v5 (2026-11-11, fix4)')

    def test_frozen_pin_is_mh_envs(self):
        import hdri_rule
        B._env_draw()
        import env_stats
        self.assertEqual(hdri_rule.FROZEN_STATS_SHA256, env_stats.FROZEN_SHA256)

    def test_replay_problems_none_is_a_value(self):
        now = {'world_kind': 'hdri', 'hdri_md5': '0' * 32, 'env_version': 'v5', 'mh_env_commit': None}
        self.assertEqual(PC.replay_problems(dict(now), now), [])
        self.assertEqual(PC.replay_problems(dict(now, mh_env_commit='abc'), now), ['mh_env_commit'])
        self.assertEqual(PC.replay_problems(dict(now, mh_env_commit=None), dict(now, mh_env_commit='abc')),
                         ['mh_env_commit'])
        rec = dict(now)
        rec.pop('hdri_md5')
        self.assertEqual(PC.replay_problems(rec, now), ['hdri_md5'])
        self.assertEqual(PC.replay_problems(dict(now, world_kind='grey'), now), ['world_kind'])


class Floor(unittest.TestCase):
    def test_the_ruled_policy_is_report(self):
        self.assertEqual(PC.FLOOR_POLICY, 'report')                     # ruling P4 Q1 (c), until P7's bust cap

    def test_report_is_recorded_not_silent(self):
        """Ruled 16 Nov (open item 6): under 'report' the record keeps the floors and whether the clamp would
        have raised the face_frac."""
        fl = {'floor': 0.5, 'floor_cons': 0.6}
        f, rec = PC.floor_record(0.36, fl, True, 512, 'report')
        self.assertEqual(f, 0.36)
        self.assertEqual(rec, {'floor': 0.5, 'floor_conservative': 0.6, 'hdri_shot': True, 'policy': 'report',
                               'raised': False, 'would_clamp': True, 'clamp_target': 0.5 * (1 + 2 / 512)})
        self.assertFalse(PC.floor_record(0.6, fl, True, 512, 'report')[1]['would_clamp'])
        self.assertFalse(PC.floor_record(0.36, fl, False, 512, 'report')[1]['would_clamp'])     # grey / rig
        f, rec = PC.floor_record(0.36, fl, True, 512, 'clamp')
        self.assertEqual((f, rec['raised'], rec['would_clamp']), (0.5 * (1 + 2 / 512), True, True))
        f, rec = PC.floor_record(0.36, None, True, 512)                                      # a match view
        self.assertEqual((f, rec['floor'], rec['would_clamp'], rec['clamp_target'], rec['policy']),
                         (0.36, None, False, None, 'report'))

    def test_report_never_changes(self):
        for hdri in (True, False):
            self.assertEqual(PC.apply_floor(0.36, 0.9, hdri, 512), (0.36, False))

    def test_clamp(self):
        f, raised = PC.apply_floor(0.36, 0.5, True, 512, 'clamp')
        self.assertTrue(raised)
        self.assertEqual(f, 0.5 * (1 + 2 / 512))
        self.assertEqual(PC.apply_floor(0.36, 1.07, True, 1024, 'clamp')[0], 1.07 * (1 + 2 / 1024))
        self.assertEqual(PC.apply_floor(0.6, 0.5, True, 512, 'clamp'), (0.6, False))
        self.assertEqual(PC.apply_floor(0.36, 0.5, False, 512, 'clamp'), (0.36, False))     # grey world
        self.assertEqual(PC.apply_floor(0.36, None, True, 512, 'clamp'), (0.36, False))

    def test_clamp_capped(self):
        self.assertEqual(PC.apply_floor(0.36, 1.07, True, 512, 'clamp_capped'), (0.7, True))
        self.assertEqual(PC.apply_floor(0.36, 0.5, True, 512, 'clamp_capped')[0], 0.5 * (1 + 2 / 512))
        with self.assertRaises(ValueError):
            PC.apply_floor(0.36, 0.5, True, 512, 'other')


class Replay(unittest.TestCase):
    def test_agent_refused(self):
        s, b, w, d = server()
        with self.assertRaises(S.Refused) as cm:
            b.replay_shot({'version': PC.RECORD_VERSION})
        self.assertIn('not available to the agent', str(cm.exception))

    @needs_registration
    def test_generator_replays_the_next_render(self):
        s, b, w, d = server(mode='generator')
        r, _ = d.cell([('render', {'views': ['left34'], 'tier': 'P0'})])
        rec = s.images[r[0]['ok'][0]['image_id']]['shot']
        d.cell([('camera.set_view', {'yaw_deg': -12.0}), ('camera.set_ev_offset', {'ev': 1.0})])
        with self.assertRaises(S.Refused):
            b.replay_shot(dict(rec, mh_env_commit='abc1234'))            # another env: refused, nothing held
        self.assertIsNone(b.replay)
        self.assertEqual(b.replay_shot(rec), {'ok': True, 'view': 'left34'})
        r2, res = d.cell([('render', {'views': ['front'], 'tier': 'P0'})])
        self.assertIn('error', r2[0])                                     # its own view only
        self.assertIn('renders its own view only', r2[0]['error'])
        r3, _ = d.cell([('render', {'views': ['left34'], 'tier': 'P0'})])
        got = s.images[r3[0]['ok'][0]['image_id']]['shot']
        self.assertTrue(got['replayed'])
        self.assertEqual((got['camera'], got['ev'], got['view_dir']), (rec['camera'], rec['ev'], rec['view_dir']))
        self.assertIsNone(b.replay)                                       # one render
        r4, _ = d.cell([('render', {'views': ['left34'], 'tier': 'P0'})])
        self.assertFalse(s.images[r4[0]['ok'][0]['image_id']]['shot']['replayed'])

    @needs_registration
    def test_episode_control_ops_reach_their_handlers(self):
        """Review NIT 3 (final check): Episode.control's two generator ops merged at the rebase both
        dispatch, on an Episode made without __init__ (no worker, no socket): shot_record reaches this backend's
        replay_shot with the record (the next render replays it), and set_eye_occlusion (P5's op, on the same
        dispatch chain) reaches Episode.set_eye_occlusion and the backend with the message minus op and id."""
        import episode as EP
        s, b, w, d = server(mode='generator')
        r, _ = d.cell([('render', {'views': ['left34'], 'tier': 'P0'})])
        rec = s.images[r[0]['ok'][0]['image_id']]['shot']
        ep = EP.Episode.__new__(EP.Episode)
        ep.backend = b

        def ctl(msg):
            try:
                return ep.control(msg)
            except Exception as e:                # noqa: BLE001  (an op that does not dispatch is a FAIL, not an ERROR)
                self.fail(f"{msg['op']}: Episode.control raised {type(e).__name__}: {str(e)[:80]}")
        self.assertEqual(ctl({'op': 'shot_record', 'id': 3, 'record': copy.deepcopy(rec)}),
                         {'ok': True, 'view': 'left34'})
        self.assertEqual(b.replay['view'], 'left34')
        seen = []
        b.set_eye_occlusion = lambda kw: seen.append(kw) or {'top_strength': kw.get('top_strength')}
        self.assertEqual(ctl({'op': 'set_eye_occlusion', 'id': 4, 'top_strength': 0.1}), {'top_strength': 0.1})
        self.assertEqual(seen, [{'top_strength': 0.1}])
        s2, b2, w2, d2 = server()                                         # the agent's backend refuses the op
        ep.backend = b2
        with self.assertRaises(S.Refused):
            ep.control({'op': 'shot_record', 'record': copy.deepcopy(rec)})

    @needs_registration
    def test_a_camera_call_ends_a_replay(self):
        s, b, w, d = server(mode='generator')
        r, _ = d.cell([('render', {'views': ['front'], 'tier': 'P0'})])
        b.replay_shot(s.images[r[0]['ok'][0]['image_id']]['shot'])
        d.cell([('camera.set_lens', {'focal_mm': 50.0})])
        self.assertIsNone(b.replay)

    @needs_registration
    def test_undo_and_restore_end_a_replay(self):
        """Review NIT 17: doc.undo and doc.restore take the document back without a camera call; a pending replay
        does not survive them (the next render frames from the slots again)."""
        for how in ('undo', 'restore'):
            with self.subTest(how):
                s, b, w, d = server(mode='generator')
                r, _ = d.cell([('render', {'views': ['front'], 'tier': 'P0'})])
                rec = s.images[r[0]['ok'][0]['image_id']]['shot']
                if how == 'restore':
                    d.cell([('doc.checkpoint', {'name': 'a'})])
                d.cell([('face.start_from', {})])                   # a cell that changed the character
                b.replay_shot(rec)
                self.assertIsNotNone(b.replay)
                n = len(w.renders)
                s.begin(how, client=d.tok)
                got = s.handle('doc.undo', {'cells': 1}, client=d.tok) if how == 'undo' else \
                    s.handle('doc.restore', {'name': 'a'}, client=d.tok)
                s.end(True)
                self.assertIn('ok', got, got)
                self.assertIsNone(b.replay)
                r2, _ = d.cell([('render', {'views': ['front'], 'tier': 'P0'})])
                self.assertIn('ok', r2[0], r2)
                self.assertFalse(w.renders[n]['replayed'])
        s, b, w, d = server(mode='generator')                                 # a refused undo keeps the replay
        r, _ = d.cell([('render', {'views': ['front'], 'tier': 'P0'})])
        b.replay_shot(s.images[r[0]['ok'][0]['image_id']]['shot'])
        s.begin('undo', client=d.tok)
        self.assertIn('error', s.handle('doc.undo', {'cells': 5}, client=d.tok))
        s.end(True)
        self.assertIsNotNone(b.replay)

    def test_bad_records(self):
        s, b, w, d = server(mode='generator')
        for rec in (None, {}, {'version': 'shot_m0_v1'}, {'version': PC.RECORD_VERSION, 'view': 'front'}):
            with self.subTest(rec=rec), self.assertRaises(S.Refused):
                b.replay_shot(rec)


class Digests(unittest.TestCase):
    def test_shot_parts_left_out(self):
        s, b, w, d = server()
        d.cell([('face.start_from', {}), ('camera.set_view', {'yaw_deg': 12.0})])
        d.cell([('render', {'views': ['front'], 'tier': 'P0'})])
        g = b.digests()
        self.assertEqual(sorted(g['spec_keys']), ['face'])
        self.assertNotIn('camera', g['parts'])
        self.assertNotIn('env', g['parts'])

    def test_submit_after_camera_calls_and_renders(self):
        s, b, w, d = server(factory=True)
        d.cell([('face.start_from', {}), ('camera.set_view', {'yaw_deg': 12.0}),
                ('camera.set_white_balance', {'kelvin': 5000.0})])
        d.cell([('render', {'views': ['front', 'left34'], 'tier': 'P0'})])
        text, same, note = s.submit()
        self.assertTrue(same, note)
        self.assertNotIn('camera.', text)


class Clip(unittest.TestCase):
    def test_threshold_is_254(self):
        px = np.array([[[253, 0, 0], [254, 0, 0], [0, 255, 0], [0, 0, 253.4]]], np.float64) / 255.0
        self.assertEqual(SH.clipped(px).tolist(), [[False, True, True, False]])
        f32 = (np.arange(256, dtype=np.float32) / np.float32(255.0))[:, None].repeat(3, 1)[None]
        self.assertEqual(int(SH.clipped(f32).sum()), 2)                   # 254 and 255 of every 8-bit value


class NumpyText(unittest.TestCase):
    def test_line(self):
        t = PC.numpy_text(np)
        self.assertTrue(t.startswith(f'numpy {np.__version__}; baseline '), t)
        self.assertIn('; dispatched ', t)


@unittest.skipUnless(data_ok(), FACE_DATA)
@needs_registration
class SelfTest(unittest.TestCase):
    def test_band_unreadable_is_a_self_test_problem(self):
        import hdri_rule
        b = B.BlenderBackend(worker=None, face=face_authority())
        keep = hdri_rule.H3_REGISTRATION_SHA256
        try:
            hdri_rule.H3_REGISTRATION_SHA256 = '0' * 64
            probs = [p for p in b.self_test() if p.startswith('camera:')]
        finally:
            hdri_rule.H3_REGISTRATION_SHA256 = keep
        self.assertEqual(len(probs), 1, probs)
        self.assertNotIn('camera:', ' '.join(b.self_test()))


HDRI_ENV = {'world': dict(HDRI_WORLD), 'lights': [dict(LIGHT)]}
LEAK_WORLD = dict(HDRI_WORLD, hdri_id='zz_leakmarker_q7', md5='9e1f' * 8, rotation_deg=137.375, strength=1.234567,
                  files_hash='7c0d' * 10, manifest_sha256='5b1a' * 16, subset_sha256='3f9e' * 16, whitebalance_k=2357.0)
# P3's rebase (ruling 1): the agent's catalogue is the whole drawable manifest, the same for any episode, so a
# reference's HDRI is one row among others. The decoys sort after the marker, so the marker IS in find('hdri', '')'s
# capped reply: the test shows the reply is the catalogue's own listing, not something a reference chose.
DECOYS = [dict(LEAK_WORLD, hdri_id=f'zzz_decoy_{i:02d}', md5=f'{i:032x}', files_hash=f'{i:040x}') for i in range(10)]


def make_ref(env=None, image_id='ref1', view='left34', drawable=True, edit=None, ev=0.5, kelvin=5000.0, manifest=None):
    """A reference as the task builder makes it: a generator-mode render on the fake worker (its own slots, EV and
    white balance, the env it was given) and its shot record. manifest (P3's rebase): the builder's drawable manifest
    (a grey world's record takes its sha256; default none)."""
    s0, b0, w0, d0 = server(mode='generator', env=env)
    b0.hdri_manifest = manifest
    d0.cell([('face.start_from', {})])
    d0.cell([('camera.set_view', {'yaw_deg': -20.0, 'pitch_deg': 5.0}), ('camera.set_ev_offset', {'ev': ev}),
             ('camera.set_white_balance', {'kelvin': kelvin, 'tint_offset': 2.0})])
    r, res = d0.cell([('render', {'views': [view], 'tier': 'P1'})])
    assert 'ok' in r[0], (r, res)
    im = s0.images[r[0]['ok'][0]['image_id']]
    rec = copy.deepcopy(im['shot'])
    if edit:
        edit(rec)
    return {'image_id': image_id, 'view': view, 'size': [384, 512], 'file': im['file'], 'shot': rec}


def agent_with(refs, env=None, mode='agent', manifest='refs'):
    """An agent session holding these references. manifest: 'refs' gives the backend P3's drawable manifest listing
    the refs' own HDRI worlds at their records' manifest sha256 (the task builder makes references only from
    drawable HDRIs, and the manifest is frozen from drawable()); else that manifest object, or None."""
    s, b, w, d = server(mode=mode, refs=refs, env=env)
    if manifest == 'refs':
        worlds = [r['shot']['env_spec']['world'] for r in refs if isinstance(r.get('shot'), dict) and
                  isinstance(r['shot'].get('env_spec'), dict) and
                  (r['shot']['env_spec'].get('world') or {}).get('kind') == 'hdri']
        b.hdri_manifest = MC.FakeManifest(worlds, worlds[0]['manifest_sha256']) if worlds else None
    else:
        b.hdri_manifest = manifest
    d.cell([('face.start_from', {})])
    d.cell([('camera.set_view', {'yaw_deg': 10.0}), ('camera.set_ev_offset', {'ev': 1.0}),
            ('camera.set_lens', {'focal_mm': 50.0})])
    return s, b, w, d


# P12's S57 groups of shot_m1_v1 (its rules table, confirmed with P4 16 Nov 09:3x): a match record holds the
# reference's values of every one (review fix 3); the hdri_* and stats_* keys a record holds are in the light group
P12_LIGHT = ('light', 'wb', 'kelvin_applied', 'blender_temperature_k', 'blender_tint', 'env_spec', 'env_spec_sha256',
             'reference_k', 'colour_model', 'world_kind', 'env_version', 'mh_env_commit', 'lights', 'hdri_id',
             'hdri_md5', 'hdri_files_hash', 'stats_subset_sha256', 'stats_sha256', 'stats_label', 'manifest_sha256',
             'rotation_deg', 'strength', 'level', 'rgb', 'n_lights_built')     # n_lights_built: P12 150d3ef (P3's key)
P12_EV = ('ev', 'ev_meter', 'eps', 'ev_offset', 'ev_clipped')
P12_CAMERA = ('camera', 'camera10', 'view_dir', 'held')
UNDRAWN = 'render: the lighting of reference ref1 cannot be drawn on this server, so match:ref1 cannot be rendered'


@needs_registration
class Match(unittest.TestCase):
    """match:<ref id> (ruled 16 Nov 09:16 / 09:20; P3 09:2x) on the fake worker."""

    def match(self, s, d, ref='ref1', tier='P2'):
        r, res = d.cell([('render', {'views': [f'match:{ref}'], 'tier': tier})])
        self.assertIn('ok', r[0], (r, res))
        return s.images[r[0]['ok'][0]['image_id']]

    def test_records_equal_the_reference_groups_field_by_field(self):
        for label, env in (('rig az 35', {'rig': 'studio', 'az_offset_deg': 35.0}), ('hdri', HDRI_ENV),
                           ('grey', {'world': dict(GREY_WORLD), 'lights': []})):
            with self.subTest(label):
                ref = make_ref(env=env)
                rec = ref['shot']
                s, b, w, d = agent_with([ref])
                m = self.match(s, d)
                shot = m['shot']
                for k in PC.MATCH_COPY + tuple(PC.env_keys(rec)):          # P3's rebase: IF_HELD keys may be absent
                    self.assertEqual(shot.get(k, 'missing'), rec[k] if k not in PC.MATCH_IF_HELD else
                                     rec.get(k, 'missing'), k)
                groups = P12_LIGHT + P12_EV + P12_CAMERA + tuple(
                    k for k in set(shot) | set(rec) if k.startswith(('hdri_', 'stats_')))
                for k in groups:                                    # review fix 3: P12's groups whole, field by field
                    self.assertEqual(shot.get(k, 'missing'), rec.get(k, 'missing'), k)
                self.assertIsNotNone(rec['blender_temperature_k'])
                self.assertEqual((shot['view'], shot['ref_id'], shot['matched'], m['view']),
                                 ('match:ref1', 'ref1', True, 'match:ref1'))
                self.assertEqual(S.Server._shot(m), S.Server._shot(ref))            # S57's groups
                self.assertEqual(m['tier'], 'P2')                                   # the call's tier (09:20 ruling 2)
                self.assertNotEqual(shot['ev'], 1.0)                                # not the agent's EV offset
                self.assertEqual(shot['h3']['zone'], 'clear')

    def test_env_built_from_the_record_and_restored(self):
        ref = make_ref(env={'rig': 'studio', 'az_offset_deg': 35.0})
        s, b, w, d = agent_with([ref])
        b.materialize()                                   # review MUST 2: the document's env is built first
        own = copy.deepcopy(w.env_spec)
        n = len(w.env_builds)
        self.match(s, d)
        self.assertEqual(w.env_builds[n:], [('match', ref['shot']['env_spec_sha256']),
                                            ('restore', PC.env_spec_sha256(own))])
        self.assertEqual(w.env_spec, own)
        other = dict(HDRI_WORLD, hdri_id='zz_fixture_b', md5='2' * 32, rotation_deg=200.0)  # agent and ref on two
        ref_b = make_ref(env={'world': other, 'lights': []})                      # different HDRIs (09:5x check 1)
        s3, b3, w3, d3 = agent_with([ref_b], env=HDRI_ENV, manifest=MC.FakeManifest([HDRI_WORLD, other], 'a' * 64))
        b3.materialize()
        own3 = copy.deepcopy(w3.env_spec)
        self.assertNotEqual(own3, ref_b['shot']['env_spec'])
        n3 = len(w3.env_builds)
        m3 = self.match(s3, d3)['shot']
        self.assertEqual((m3['hdri_id'], m3['rotation_deg'], m3['env_spec']), ('zz_fixture_b', 200.0,
                                                                              ref_b['shot']['env_spec']))
        self.assertEqual([x[0] for x in w3.env_builds[n3:]], ['match', 'restore'])
        self.assertEqual(w3.env_spec, own3)
        self.assertEqual(b3.specs()['env'], HDRI_ENV)
        same = make_ref()                                                         # the document's own env: no swap
        s2, b2, w2, d2 = agent_with([same])
        b2.materialize()
        n2 = len(w2.env_builds)
        self.match(s2, d2)
        self.assertEqual(w2.env_builds[n2:], [])

    def test_the_document_and_the_camera_state_are_unchanged(self):
        ref = make_ref(env={'rig': 'studio', 'az_offset_deg': 35.0})
        s, b, w, d = agent_with([ref])
        a = s.images[d.cell([('render', {'views': ['front'], 'tier': 'P0'})])[0][0]['ok'][0]['image_id']]['shot']
        b.materialize()                                   # review MUST 2: the worker's camera spec takes the held frame
        before = (s.doc.key(), s.scene.key(), copy.deepcopy(s.doc.slots), copy.deepcopy(b.held), b.replay,
                  copy.deepcopy(w.specs['camera']))
        self.match(s, d)
        self.assertEqual((s.doc.key(), s.scene.key(), s.doc.slots, b.held, b.replay, w.specs['camera']), before)
        c = s.images[d.cell([('render', {'views': ['front'], 'tier': 'P0'})])[0][0]['ok'][0]['image_id']]['shot']
        self.assertFalse(c['resolved'])
        self.assertEqual((c['camera'], c['ev'], c['shot_key']), (a['camera'], a['ev'], a['shot_key']))

    def test_a_first_render_that_is_a_match_holds_nothing(self):
        ref = make_ref()
        s, b, w, d = agent_with([ref])
        self.match(s, d)
        self.assertIsNone(b.held)
        c = s.images[d.cell([('render', {'views': ['front'], 'tier': 'P0'})])[0][0]['ok'][0]['image_id']]['shot']
        self.assertTrue(c['resolved'])

    def test_refusals(self):
        good = make_ref()
        no_shot = dict(good, image_id='ref2')
        no_shot.pop('shot')
        old = make_ref(image_id='ref3', edit=lambda r: r.update(version='shot_m0_v1'))
        short = make_ref(image_id='ref4', edit=lambda r: r.pop('env_spec'))
        tamper = make_ref(image_id='ref5', edit=lambda r: r['env_spec'].update(az_offset_deg=21.0))
        other = make_ref(image_id='ref6', edit=lambda r: r.update(env_version='env_draw v4'))
        band = make_ref(image_id='ref7', edit=lambda r: r['view_dir'].update(yaw=-55.0))
        s, b, w, d = agent_with([good, no_shot, old, short, tamper, other, band])
        want = {'ref2': 'render: reference ref2 has no shot record, so match:ref2 cannot be rendered',
                'ref3': 'render: the shot record of reference ref3 is not one this server replays, so match:ref3 '
                        'cannot be rendered',
                'ref4': 'render: the shot record of reference ref4 is not one this server replays, so match:ref4 '
                        'cannot be rendered',
                'ref5': 'render: the shot record of reference ref5 does not agree with itself, so match:ref5 cannot '
                        'be rendered',
                'ref6': 'render: reference ref6 was lit by another env build than this server\'s, so match:ref6 '
                        'cannot be rendered',
                'ref7': 'render: the camera of reference ref7 is in the held-out view band or its margin, so '
                        'match:ref7 cannot be rendered'}
        for rid, text in want.items():
            with self.subTest(rid):
                s.begin('cell', client=d.tok)
                before = snapshot(s)
                n = len(w.calls)
                r = s.handle('render', {'views': ['front', f'match:{rid}'], 'tier': 'P1'}, client=d.tok)
                self.assertEqual(r.get('error'), text)
                self.assertEqual(snapshot(s), before)
                self.assertEqual(w.calls[n:], [])
                s.end(True)

    def test_a_render_id_is_not_a_reference(self):
        ref = make_ref()
        s, b, w, d = agent_with([ref])
        rid = d.cell([('render', {'views': ['front'], 'tier': 'P1'})])[0][0]['ok'][0]['image_id']
        self.assertIsInstance(s.images[rid].get('shot'), dict)
        r = d.one('render', views=[f'match:{rid}'], tier='P1')
        self.assertIn('is not one of', r['error'])                                 # the proto server's own check
        with self.assertRaises(S.Refused) as cm:                                    # and the backend's
            b.render(views=[f'match:{rid}'], tier='P1', server=s)
        self.assertEqual(str(cm.exception), f"render: match:<ref id> takes a reference id (ref1 ...); '{rid}' is "
                                            f"not one")

    def test_another_mh_env_commit_or_an_undrawable_hdri_refuses(self):
        cases = {'commit': lambda r: r.update(mh_env_commit='abc1234'),
                 'md5 pair': lambda r: r['env_spec']['world'].update(md5='1' * 32)}
        for label, edit in cases.items():
            with self.subTest(label):
                def ed(r, edit=edit):
                    edit(r)
                    r['env_spec_sha256'] = PC.env_spec_sha256(r['env_spec'])
                ref = make_ref(env=HDRI_ENV, edit=ed)
                s, b, w, d = agent_with([ref])
                r = d.one('render', views=['match:ref1'], tier='P1')
                self.assertIn('error', r)
        ref = make_ref(env=HDRI_ENV)

        class Raises(MC.FakeManifest):
            def row(self, hdri_id):
                raise RuntimeError('boom')
        unlisted = dict(HDRI_WORLD, hdri_id='zz_fixture_c', md5='3' * 32)
        manifests = {                     # review MUST 1: P3's manifest, each check alone; SHOULD 7: by FAIL
            'no manifest (env not built)': None,
            'not a manifest row': MC.FakeManifest([unlisted], 'a' * 64),
            'the row has another md5': MC.FakeManifest([dict(HDRI_WORLD, md5='4' * 32)], 'a' * 64),
            'another manifest (sha256)': MC.FakeManifest([HDRI_WORLD], 'c' * 64),
            'the manifest raises (fail closed)': Raises([HDRI_WORLD], 'a' * 64)}
        for label, mfst in manifests.items():
            with self.subTest(label):
                s, b, w, d = agent_with([ref], manifest=mfst)
                n = len(w.renders)
                r = d.one('render', views=['match:ref1'], tier='P1')
                self.assertEqual(r.get('error'), UNDRAWN)
                self.assertNotIn(HDRI_WORLD['hdri_id'], json.dumps(r))
                self.assertEqual(len(w.renders), n)
        s, b, w, d = agent_with([ref], manifest=MC.FakeManifest([HDRI_WORLD, unlisted], 'a' * 64))
        self.assertIn('ok', d.one('render', views=['match:ref1'], tier='P1'))
        no_md5 = dict(HDRI_WORLD, md5=None)       # review NIT 2: a row without an md5 never passes, even when the
        mfst = MC.FakeManifest([no_md5], 'a' * 64)  # reference's world and record have none either

        def ed(r):
            r['env_spec']['world']['md5'] = r['hdri_md5'] = None
            r['env_spec_sha256'] = PC.env_spec_sha256(r['env_spec'])
        self.assertEqual(PC.manifest_problems(mfst, no_md5, {'hdri_md5': None, 'manifest_sha256': 'a' * 64}), ['md5'])
        s, b, w, d = agent_with([make_ref(env=HDRI_ENV, edit=ed)], manifest=mfst)
        n = len(w.renders)
        self.assertEqual(d.one('render', views=['match:ref1'], tier='P1').get('error'), UNDRAWN)
        self.assertEqual(len(w.renders), n)

    def test_the_hdri_gate_is_the_manifest_on_a_box(self):
        """Review MUST 1: on a box (no catalogue, no people file, no cleared file) a reference lit by
        a manifest-listed HDRI matches; drawable() is never asked (the laptop-side task builder keeps it)."""
        import tempfile
        import hdri_rule
        ref = make_ref(env=HDRI_ENV)
        gone = tempfile.mkdtemp(prefix='cg-p4-box-')
        self.addCleanup(os.rmdir, gone)
        absent = {k: os.path.join(gone, k.lower()) for k in ('CATALOGUE', 'PEOPLE_DETECT', 'USER_CLEARED')
                  if hasattr(hdri_rule, k)}
        self.assertEqual(sorted(absent), ['CATALOGUE', 'PEOPLE_DETECT', 'USER_CLEARED'])
        with mock.patch.multiple(hdri_rule, **absent), \
                mock.patch.object(hdri_rule, 'drawable', side_effect=AssertionError('drawable() on the match path')):
            s, b, w, d = agent_with([ref], manifest=MC.FakeManifest([HDRI_WORLD], HDRI_WORLD['manifest_sha256']))
            m = self.match(s, d)
        self.assertEqual((m['shot']['hdri_id'], m['shot']['matched']), (HDRI_WORLD['hdri_id'], True))
        self.assertEqual(PC.manifest_problems(b.hdri_manifest, HDRI_WORLD, ref['shot']), [])

    def test_a_worker_that_does_not_reproduce_the_reference_is_caught(self):
        ref = make_ref(env={'rig': 'studio', 'az_offset_deg': 35.0})
        s, b, w, d = agent_with([ref])
        w.build_env = lambda why, spec: None                                       # never builds the reference's env
        s.begin('cell', client=d.tok)
        before = snapshot(s)
        r = s.handle('render', {'views': ['match:ref1'], 'tier': 'P1'}, client=d.tok)
        self.assertIn("did not reproduce the reference's shot", r['error'])
        self.assertEqual(snapshot(s), before)
        s.end(True)

    def test_every_verified_field_is_checked(self):
        """Review fix 3: a match render whose worker writes another value of any verified field (P12's light and
        ev groups as the worker writes them, blender_temperature_k and blender_tint included) is refused, and
        nothing is published. Every such field the worker's record holds is verified."""
        ref = make_ref(env={'rig': 'studio', 'az_offset_deg': 35.0})
        s, b, w, d = agent_with([ref])
        shot = self.match(s, d)['shot']
        written = set(w.renders[-1])
        self.assertLessEqual({k for k in P12_LIGHT + P12_EV + P12_CAMERA if k in written} | {'shot_key'},
                             set(PC.MATCH_VERIFY))
        self.assertLessEqual(set(PC.MATCH_VERIFY), set(PC.MATCH_COPY) & set(PC.MATCH_NEED) | {'reference_k',
                                                                                             'colour_model'} |
                             set(PC.MATCH_COPY) & set(PC.MATCH_IF_HELD))    # P3's rebase: n_lights_built
        for k in PC.MATCH_VERIFY:
            v = shot.get(k) if k in PC.MATCH_IF_HELD else shot[k]          # the rig reference holds no n_lights_built
            bad = (dict(v, x=1) if isinstance(v, dict) else v + [0] if isinstance(v, list) else 'x' if v is None
                   else (not v) if isinstance(v, bool) else v + 0.125 if isinstance(v, float) else str(v) + 'x')
            with self.subTest(k):
                w.perturb = {k: bad}
                s.begin('cell', client=d.tok)
                try:
                    before = snapshot(s)
                    r = s.handle('render', {'views': ['match:ref1'], 'tier': 'P1'}, client=d.tok)
                    after = snapshot(s)
                finally:
                    s.end(True)
                    w.perturb = {}
                self.assertIn("did not reproduce the reference's shot", r.get('error', ''))
                self.assertEqual(after, before)

@needs_registration
class P3Rebase(unittest.TestCase):
    """P3's rebase turn: a grey world's manifest_sha256 is the server's drawable manifest's, so a
    grey reference matches on a server holding the same manifest and is refused on another; n_lights_built (P12's
    light group) is copied and verified only when the reference holds it."""

    def render_match(self, ref, manifest):
        s, b, w, d = agent_with([ref], manifest=manifest)
        r, res = d.cell([('render', {'views': ['match:ref1'], 'tier': 'P2'})])
        return s, r[0], res

    def test_a_grey_reference_matches_on_the_same_manifest_only(self):
        grey = {'world': dict(GREY_WORLD), 'lights': [dict(LIGHT)]}
        ref = make_ref(env=grey, manifest=MC.FakeManifest([], 'a1' * 32))
        rec = ref['shot']
        self.assertEqual((rec['world_kind'], rec['manifest_sha256'], rec['n_lights_built']), ('grey', 'a1' * 32, 1))
        s, r, res = self.render_match(ref, MC.FakeManifest([], 'a1' * 32))
        self.assertIn('ok', r, (r, res))
        shot = s.images[r['ok'][0]['image_id']]['shot']
        self.assertEqual((shot['manifest_sha256'], shot['n_lights_built'], shot['matched']), ('a1' * 32, 1, True))
        for label, mfst in (('another manifest', MC.FakeManifest([], 'b2' * 32)), ('no manifest', None)):
            with self.subTest(label):
                s, r, res = self.render_match(ref, mfst)
                self.assertEqual(r.get('error'), "render: reference ref1 was lit by another env build than this "
                                                 "server's, so match:ref1 cannot be rendered")

    def test_n_lights_built_is_copied_only_when_the_reference_holds_it(self):
        rig = make_ref(env={'rig': 'studio', 'az_offset_deg': 35.0})
        self.assertNotIn('n_lights_built', rig['shot'])                       # a P4-era reference
        s, r, res = self.render_match(rig, None)
        self.assertIn('ok', r, (r, res))
        self.assertNotIn('n_lights_built', s.images[r['ok'][0]['image_id']]['shot'])
        two = {'world': dict(GREY_WORLD), 'lights': [dict(LIGHT), dict(LIGHT, name='rig_studio_fill')]}
        ref = make_ref(env=two)
        s, r, res = self.render_match(ref, None)
        self.assertIn('ok', r, (r, res))
        self.assertEqual(s.images[r['ok'][0]['image_id']]['shot']['n_lights_built'], 2)
        for label, edit in (('another count', lambda x: x.update(n_lights_built=3)),
                            ('none held for a P3 world', lambda x: x.pop('n_lights_built'))):
            with self.subTest(label):
                bad = make_ref(env=two, edit=edit)
                s, r, res = self.render_match(bad, None)
                self.assertIn("did not reproduce the reference's shot", r.get('error', ''))


class MatchPure(unittest.TestCase):
    """The Blender-side helpers a match render runs, without Blender."""

    def test_ev_is_never_metered_for_a_match(self):
        payload = {'ev': -0.75, 'ev_meter': -1.25, 'eps': 0.03, 'ev_offset': 0.5, 'ev_clipped': True,
                   'face_box': [0.5, 0.44, 0.19]}
        calls = []

        def meter(*a):
            calls.append(a)
            return {'ev': 9.0, 'eps': 0.0, 'ev_clipped': False, 'face_box': [0.5, 0.45, 0.18]}
        scene = type('Scene', (), {'stage': type('Stage', (), {'ev': 3.0})()})()
        with mock.patch.object(SH, 'p3_meter', return_value=meter), \
                mock.patch.object(SH, 'env_prims', return_value=(object(), True)):
            ex = SH.exposure(scene, {'yaw': 35.0, 'pitch': 0.0, 'roll': 0.0}, dict(PC.DEFAULTS, ev=1.0), 7, payload)
            self.assertEqual(calls, [])
            self.assertEqual({k: ex[k] for k in payload}, payload)
            self.assertFalse(ex['metered'])
            fresh = SH.exposure(scene, {'yaw': 35.0, 'pitch': 0.0, 'roll': 0.0}, dict(PC.DEFAULTS, ev=1.0), 7, None)
        self.assertEqual((len(calls), fresh['ev'], fresh['metered']), (1, 10.0, True))   # the spy does meter

    def test_the_camera_round_trip_sets_every_field(self):
        """shot.replay_camera then shot.camera_dict on a stand-in camera (place_camera stubbed): every recorded
        field is set back (S68; a match render's camera)."""
        import types as T
        held = dict(MC.FRAME, floors=copy.deepcopy(MC.FLOORS), face_rest_sha='template')
        spec = PC.photostyle_spec(PC.DEFAULTS, {'yaw': 35.0, 'pitch': 0.0, 'roll': 0.0})
        loc, dist0 = MC.place(held, spec)
        cam_rec = {'location': loc, 'rotation_euler': [1.4835, 0.0, 0.6109], 'lens_mm': 85.0, 'spec': spec,
                   'distance_m': dist0}
        rec = {'camera': cam_rec, 'held': held}
        cam_rec.update(rotation_mode='XYZ', sensor=['VERTICAL', 36.0, 24.0], shift=[0.0125, -0.0625],
                       clip=[0.03, 150.0], dof={'use': True, 'focus_m': 1.17, 'fstop': 4.0, 'blades': 6})
        cd = T.SimpleNamespace(lens=1.0, sensor_fit='AUTO', sensor_width=1.0, sensor_height=1.0, shift_x=0.0,
                               shift_y=0.0, clip_start=1.0, clip_end=2.0,
                               dof=T.SimpleNamespace(use_dof=False, focus_distance=0.0, aperture_fstop=0.0,
                                                     aperture_blades=0))
        env = T.SimpleNamespace(camera=T.SimpleNamespace(location=[0, 0, 0], rotation_euler=[0, 0, 0],
                                                         rotation_mode='QUATERNION', data=cd))
        with mock.patch.object(SH, 'place_camera', return_value=None):
            dist = SH.replay_camera(env, rec, 512)
        self.assertEqual(SH.camera_dict(env, cam_rec['spec'], dist), cam_rec)

    def test_placing_resets_the_rotation_mode(self):
        """Review NIT 12: a replay or match leaves the record's rotation_mode on the camera; the next placement
        sets 'XYZ' back BEFORE photostyle writes rotation_euler (Blender converts the rotation on a mode change)."""
        import types as T
        seen = []
        fake = T.SimpleNamespace(_FACE_GEOM='keep', _camera=lambda env, spec, res: seen.append(
            env.camera.rotation_mode) or ('cam', 1.0))
        held = dict(MC.FRAME, floors=copy.deepcopy(MC.FLOORS), face_rest_sha='template')
        for mode in ('ZXY', 'QUATERNION', 'XYZ'):
            env = T.SimpleNamespace(camera=T.SimpleNamespace(rotation_mode=mode))
            with mock.patch.dict(sys.modules, {'photostyle': fake}):
                self.assertEqual(SH.place_camera(env, {}, 512, held), ('cam', 1.0))
            self.assertEqual((seen[-1], env.camera.rotation_mode, fake._FACE_GEOM), ('XYZ', 'XYZ', 'keep'))


    def test_the_gate_reads_p3s_manifest(self):
        """Review MUST 1's adapter (PC.manifest_problems) on P3's own Manifest class (prim/hdri_manifest, parsed from
        a synthetic manifest at its pin), once P3 is in the tree; the Match tests use m1_camera_common.FakeManifest."""
        try:
            from prim import hdri_manifest as HMF
        except ImportError:
            self.skipTest('P3 (prim/hdri_manifest) is not in this tree yet')
        rows = [{'id': HDRI_WORLD['hdri_id'], 'class': 'interior', 'md5': HDRI_WORLD['md5'],
                 'files_hash': HDRI_WORLD['files_hash'], 'whitebalance_k': 2200.0, 'map_sha256': 'd' * 64,
                 'entry_sha256': 'e' * 64}]
        doc = {'schema': HMF.SCHEMA, 'n': 1, 'rows': rows, 'subset': {'file': HMF.SUBSET_NAME, 'sha256': 'b' * 64},
               'sources': {k: 'f' * 64 for k in HMF.SOURCE_KEYS}, 'builder': {'path': 'fixture', 'sha256': '0' * 64}}
        raw = HMF.canonical(doc)
        mfst = HMF.parse(raw, HMF.sha256_bytes(raw))
        world = dict(HDRI_WORLD, manifest_sha256=mfst.sha256)
        rec = {'hdri_md5': world['md5'], 'manifest_sha256': mfst.sha256}
        self.assertEqual(PC.manifest_problems(mfst, world, rec), [])
        self.assertEqual(PC.manifest_problems(mfst, dict(world, hdri_id='zz_other'), rec), ['row'])
        self.assertEqual(PC.manifest_problems(mfst, dict(world, md5='1' * 32), rec), ['md5'])
        self.assertEqual(PC.manifest_problems(mfst, world, dict(rec, manifest_sha256='c' * 64)), ['manifest_sha256'])
        self.assertEqual(PC.manifest_problems(None, world, rec), ['manifest'])


class MatchWorker(unittest.TestCase):
    """The worker's side of match: (scene_server/worker.py, imported without Blender): the payload check, the env
    swap and its restore, and the env part left UNKNOWN when a restore fails (the next materialize rebuilds it)."""

    def setUp(self):
        import tempfile
        import worker as W
        self.W = W
        self.raw = tempfile.mkdtemp(prefix='cg-p4-w-')
        os.chmod(self.raw, 0o700)
        self.addCleanup(__import__('shutil').rmtree, self.raw, True)
        self.own = {'rig': 'studio', 'az_offset_deg': 20.0}
        self.ref_spec = {'rig': 'studio', 'az_offset_deg': 35.0}
        held = dict(MC.FRAME, floors=copy.deepcopy(MC.FLOORS), face_rest_sha='template')
        spec = PC.photostyle_spec(PC.DEFAULTS, {'yaw': 35.0, 'pitch': 0.0, 'roll': 0.0})
        loc, dist = MC.place(held, spec)
        self.payload = {'view_dir': {'yaw': 35.0, 'pitch': 0.0, 'roll': 0.0},
                        'camera': {'location': loc, 'rotation_euler': [1.5, 0.0, 0.6], 'lens_mm': 85.0},
                        'held': held, 'wb': PC.wb_of(PC.DEFAULTS, 6500.0), 'ev': 0.5,
                        'env_spec': dict(self.ref_spec), 'env_spec_sha256': PC.env_spec_sha256(self.ref_spec)}

    def scene(self, fail_render=False, fail_restore=False):
        W = self.W
        sc = W.Scene.__new__(W.Scene)
        sc.env_spec, sc.env_dirty, sc.built = dict(self.own), False, []

        def build_env(spec):
            if fail_restore and spec == self.own and sc.built:
                raise RuntimeError('restore failed')
            sc.built.append(dict(spec))

        def _render(tier, view, path, face_key, parts, match):
            if fail_render:
                raise RuntimeError('render failed')
            return {'path': path, 'size': [384, 512], 'shot': {'env_spec': dict(sc.env_spec)}}
        sc.build_env, sc._render = build_env, _render
        return sc

    def worker(self, sc):
        W = self.W
        w = W.Worker.__new__(W.Worker)
        w.opts, w.n_out, w.scene, w.cache = {'raw': self.raw}, 0, sc, W.C.PartCache()
        for p in W.C.M0_PARTS:
            w.cache.commit(p, p * 8)
        return w

    def test_swap_and_restore(self):
        sc = self.scene()
        w = self.worker(sc)
        out, _ = w.op_render([], tier='P1', views=['match:ref1', 'front'], match={'match:ref1': self.payload})
        self.assertEqual(out['files'][0]['shot']['env_spec'], self.ref_spec)
        self.assertEqual(out['files'][1]['shot']['env_spec'], self.own)
        self.assertEqual(sc.built, [self.ref_spec, self.own])
        self.assertEqual((sc.env_spec, sc.env_dirty), (self.own, False))
        self.assertEqual({p: (w.cache.status(p), w.cache.key(p)) for p in self.W.C.M0_PARTS},
                         {p: ('OK', p * 8) for p in self.W.C.M0_PARTS})                # the render guard: env OK
        self.assertTrue(out['files'][0]['path'].endswith('_P1_match_ref1.png'))

    def test_restored_when_the_render_fails(self):
        sc = self.scene(fail_render=True)
        w = self.worker(sc)
        with self.assertRaises(RuntimeError):
            w.op_render([], tier='P1', views=['match:ref1'], match={'match:ref1': self.payload})
        self.assertEqual((sc.built, sc.env_spec), ([self.ref_spec, self.own], self.own))
        self.assertEqual(w.cache.status('env'), 'OK')

    def test_a_failed_restore_leaves_env_unknown(self):
        sc = self.scene(fail_restore=True)
        w = self.worker(sc)
        with self.assertRaises(RuntimeError):
            w.op_render([], tier='P1', views=['match:ref1'], match={'match:ref1': self.payload})
        self.assertTrue(sc.env_dirty)
        self.assertEqual(w.cache.status('env'), 'UNKNOWN')
        self.assertEqual(w.cache.status('face'), 'OK')

    def test_payload_checks(self):
        bad = {'sha': dict(self.payload, env_spec_sha256='0' * 64),
               'env field': dict(self.payload, env_spec={'rig': 'studio', 'az_offset_deg': 35.0, 'x': 1}),
               'env value': dict(self.payload, env_spec={'rig': 'studio', 'az_offset_deg': float('nan')}),
               'env meta key': dict(self.payload, env_spec=dict(self.ref_spec, part='env'),          # P3 note 1:
                                    env_spec_sha256=PC.env_spec_sha256(dict(self.ref_spec, part='env'))),   # stripped
               'view_dir': dict(self.payload, view_dir={'yaw': 35.0}),
               'no camera': {k: v for k, v in self.payload.items() if k != 'camera'}}
        for label, p in bad.items():
            with self.subTest(label):
                w = self.worker(self.scene())
                with self.assertRaises(self.W.Refusal):
                    w.op_render([], tier='P1', views=['match:ref1'], match={'match:ref1': p})
        w = self.worker(self.scene())
        for views, match in ((['match:ref1'], None), (['match:ref1'], {'match:ref2': self.payload}),
                             (['match:../x'], {'match:../x': self.payload})):
            with self.assertRaises(self.W.Refusal):
                w.op_render([], tier='P1', views=views, match=match)


    def test_an_equal_spec_never_reuses_another_faces_env(self):
        """P3's question: the env part's key holds the face key (cache.DEPENDS['env'] = ('face',): the
        lights are placed around the face centre), so a face change rebuilds the env at the next materialize, which
        the backend always runs before a render; the worker refuses a render while env is not OK. A match: whose
        env_spec equals the document's then skips the swap and renders the env built for the CURRENT face. Real
        worker code (op_materialize, the part cache, op_render, Scene.render) on a stand-in scene: each env build
        records the face it was placed around."""
        import hashlib
        W = self.W
        sc = W.Scene.__new__(W.Scene)
        sc.head, sc.env_spec, sc.env_dirty, sc.camera_spec, sc.face_rest_sha = object(), None, False, None, None
        sc.built, sc.renders = [], []

        def write_face(rest):
            sc.face_now = None if rest is None else hashlib.sha256(np.ascontiguousarray(rest, '<f4').tobytes()) \
                .hexdigest()

        def build_env(spec):
            sc.env_face = sc.face_now                         # the lights go around this face's centre
            sc.built.append((dict(spec), sc.face_now))

        def _render(tier, view, path, face_key, parts, match):
            sc.renders.append({'env_face': sc.env_face, 'face_key': face_key})
            return {'path': path, 'size': [384, 512], 'shot': {'env_spec': dict(sc.env_spec)}}
        sc.write_face, sc.build_env, sc._render = write_face, build_env, _render
        w = W.Worker.__new__(W.Worker)
        w.opts, w.n_out, w.scene, w.cache = {'raw': self.raw}, 0, sc, W.C.PartCache()
        env = {'rig': 'studio', 'az_offset_deg': 20.0}
        cam = {'version': PC.VERSION, 'slots': dict(PC.DEFAULTS), 'held': None, 'wb': PC.wb_of(PC.DEFAULTS, 6500.0),
               'hdri_shot': False, 'policy': PC.FLOOR_POLICY, 'replay': None}
        payload = dict(self.payload, env_spec=dict(env), env_spec_sha256=PC.env_spec_sha256(env))

        def face(i):
            rest = np.full((W.NV, 3), 0.001 * i, '<f4')
            return rest.tobytes(), hashlib.sha256(rest.tobytes()).hexdigest()

        def materialize(i):
            blob, sha = face(i)
            specs = [s for _, s in W.C.with_keys({'face': {'template': 'template', 'rest_sha256': sha,
                                                           'source': None}, 'env': env, 'camera': cam})]
            w.op_materialize([blob], specs=specs, blob_of={'face': 0})
            return sha
        a = materialize(1)
        w.op_render([], tier='P1', views=['match:ref1'], match={'match:ref1': payload})
        b = materialize(2)                                    # a face edit: the env spec itself is unchanged
        self.assertNotEqual(a, b)
        w.op_render([], tier='P1', views=['match:ref1'], match={'match:ref1': payload})
        self.assertEqual([f for _, f in sc.built], [a, b])    # rebuilt for the new face; no swap build in a render
        self.assertEqual([r['env_face'] for r in sc.renders], [a, b])
        self.assertTrue(all(set(x) == set(env) for x, _ in sc.built))     # P3 note 1: no part, up or key in the spec
        self.assertEqual(set(sc.env_spec), set(env))
        w.cache.fail('env')                                   # env not OK: the worker refuses to render at all
        with self.assertRaises(W.Refusal):
            w.op_render([], tier='P1', views=['match:ref1'], match={'match:ref1': payload})

    def test_a_held_frame_needs_every_views_floors(self):
        """Review NIT 11: the worker takes a held frame back only with the floors of all five views (a frame missing
        one would render that view unfloored)."""
        held = dict(MC.FRAME, floors=copy.deepcopy(MC.FLOORS), face_rest_sha='template')
        self.assertTrue(self.W._held_ok(held))
        for v in PC.VIEW_YAW:
            with self.subTest(missing=v):
                fl = {k: x for k, x in held['floors'].items() if k != v}
                self.assertFalse(self.W._held_ok(dict(held, floors=fl)))
        self.assertFalse(self.W._held_ok(dict(held, floors=dict(held['floors'], back={'floor': 0.5,
                                                                                      'floor_cons': 0.6}))))
        self.assertFalse(self.W._held_ok(dict(held, floors=dict(held['floors'], front={'floor': 0.5}))))


class PostRender(unittest.TestCase):
    """The post-render check on a record whose camera direction is the planned one: a margin direction is
    refused for builder-written views (generator mode) and kept for the agent's (review NIT 9); a zone answer that
    is not 'clear' or 'margin' is refused in every mode; the backend refuses an unknown mode (review fix 6)."""

    def check(self, mode, yaw, zone=None):
        b = B.BlenderBackend(worker=None, face=MC.face(), mode=mode, built=('face', 'camera'),
                             template={'kind': 'topo', 'face': 'L2_1048', 'id': 'topo:L2_1048'})
        held = dict(MC.FRAME, floors=copy.deepcopy(MC.FLOORS), face_rest_sha='template')
        d = {'yaw': yaw, 'pitch': 0.0, 'roll': 0.0}
        loc, _dist = MC.place(held, PC.photostyle_spec(PC.DEFAULTS, d))
        files = [{'shot': {'camera': {'location': loc}, 'held': held, 'resolved': False}}]
        plan = {'front': (d, 'clear', 50.0, None)}     # as if the pre-render check had passed (a drift, or a gap)
        kw = {'return_value': zone} if zone is not None else {'wraps': PC.zone}
        with mock.patch.object(PC, 'zone', **kw):
            return b, b._shot_checks(['front'], files, plan, None)

    @needs_registration
    def test_a_margin_direction_after_the_render(self):
        z, m = PC.check_zone(45.0, 0.0, 'agent', 'x')
        self.assertEqual(z, 'margin')
        for mode in ('agent', 'rebuild'):
            b, out = self.check(mode, 45.0)
            self.assertEqual((out[0]['h3']['zone'], out[0]['h3']['mode']), ('margin', mode))
            self.assertEqual(len(b.h3_log), 1)
        with self.assertRaises(S.Refused) as cm:
            self.check('generator', 45.0)
        self.assertIn('failed the held-out band check', str(cm.exception))
        self.assertEqual(self.check('generator', 0.0)[1][0]['h3']['zone'], 'clear')

    def test_an_unknown_zone_is_refused(self):
        for mode in PC.MODES:
            for z in (('weird', None, ''), ('', 3.0, ''), (None, None, '')):
                with self.subTest(mode=mode, zone=z), self.assertRaises(S.Refused):
                    self.check(mode, 0.0, zone=z)
        self.assertEqual(self.check('agent', 0.0, zone=('clear', 50.0, ''))[1][0]['h3']['zone'], 'clear')


# P12's rules.SHOT_TABLE['shot_m1_v1']: the keys always present (None under the M0 rig) and S57's required ones
P12_ALWAYS = ('world_kind', 'reference_k', 'colour_model', 'env_version', 'mh_env_commit', 'env_spec',
              'env_spec_sha256')
P12_REQUIRED = ('camera', 'view_dir', 'light', 'wb', 'colour_model', 'env_version', 'env_spec_sha256', 'ev', 'eps')
M0_RIG = {'rig': 'studio', 'az_offset_deg': 20.0}


def p12_rules():
    """P12's measure rules and registry when they are in the tree (P12 lands after P4), else None."""
    try:
        from measure import registry as MR
        from measure import rules as MU
    except ImportError:
        return None
    return MR, MU


class P12Groups(unittest.TestCase):
    def test_this_files_groups_are_p12s(self):
        """P12_LIGHT, P12_EV and P12_CAMERA (the match tests' copy of S57's groups) are P12's table's groups, name
        for name (P12 150d3ef added n_lights_built to the light group)."""
        p12 = p12_rules()
        if p12 is None:
            self.skipTest('P12 (scene_server/measure) is not in this tree')
        row = p12[1].SHOT_TABLE[PC.RECORD_VERSION]
        for mine, g in ((P12_LIGHT, 'light'), (P12_EV, 'ev'), (P12_CAMERA, 'camera')):
            with self.subTest(g):
                self.assertEqual(sorted(mine), sorted(row[g]))


@needs_registration
class RigRecord(unittest.TestCase):
    """The coordinator's must of 16 Nov (P12 landing before P3): every shot_m1_v1 record carries P12's always-present
    keys and S57's required ones, with env_version and mh_env_commit None on the M0 rig (no P3 env), so P12's
    pre-check serves compare_shape and compare_colour on two such renders (a reference and a render) instead of
    raising a defect. The backend writes the env block here; the worker's own keys are the fake's (the real worker's:
    m1_camera_test test_8)."""

    def records(self):
        s, b, w, d = server(env=M0_RIG)
        out = []
        for _ in range(2):
            r, res = d.cell([('render', {'views': ['front'], 'tier': 'P1'})])
            self.assertIn('ok', r[0], (r, res))
            out += [s.images[x['image_id']]['shot'] for x in r[0]['ok']]
        return out

    def test_the_always_present_keys_on_the_m0_rig(self):
        for rec in self.records():
            self.assertEqual([k for k in P12_ALWAYS + P12_REQUIRED if k not in rec], [])
            self.assertEqual((rec['world_kind'], rec['env_version'], rec['mh_env_commit']), ('rig', None, None))
            self.assertEqual((rec['colour_model'], rec['reference_k']), (PC.COLOUR_MODEL, 6500.0))
            self.assertEqual(rec['env_spec'], M0_RIG)
            self.assertEqual(rec['env_spec_sha256'], PC.env_spec_sha256(M0_RIG))
            self.assertFalse([k for k in rec if k.startswith(('hdri', 'stats', 'manifest')) or k == 'lights'])

    def test_p12s_pre_check_serves_two_rig_renders(self):
        p12 = p12_rules()
        if p12 is None:
            self.skipTest('P12 (scene_server/measure/rules.py) is not in this tree yet')
        MR, MU = p12
        a, b = self.records()
        ref = {'id': 'ref1', 'kind': 'reference', 'tier': 'ref', 'shot': a}
        ren = {'id': 'r2', 'kind': 'render', 'tier': 'P1', 'shot': b}
        self.assertEqual(MU.shot_differ('measure.compare_shape', ref, ren, MU.GROUPS), [])
        MU.pre_check(MR.spec('measure.compare_shape'), {'refs': [ref], 'renders': [ren]})       # served: no raise
        MU.pre_check(MR.spec('measure.compare_colour'), {'ref': [ref], 'render': [ren]})
        for k in ('env_version', 'colour_model', 'env_spec_sha256'):                   # the check is live
            with self.subTest(dropped=k), self.assertRaises(MU.Defect):
                MU.pre_check(MR.spec('measure.compare_shape'),
                             {'refs': [ref], 'renders': [dict(ren, shot={x: v for x, v in b.items() if x != k})]})


class EnvSpec(unittest.TestCase):
    def test_sha256_is_p3s_canonical_form(self):
        spec = {'world': dict(HDRI_WORLD), 'lights': [dict(LIGHT)]}
        import hashlib
        import json
        want = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False)
                              .encode('utf-8')).hexdigest()
        self.assertEqual(PC.env_spec_sha256(spec), want)
        with self.assertRaises(ValueError):
            PC.env_spec_sha256({'x': float('nan')})
        try:
            from prim import env as PE
        except ImportError:
            PE = None
        if PE is not None and hasattr(PE, 'spec_sha256'):
            self.assertEqual(PE.spec_sha256(spec), want)

    @needs_registration
    def test_the_record_hashes_the_spec_without_its_meta_keys(self):
        """P3 note 1: env_spec_sha256 = spec_sha256 of spec_of's dict WITHOUT part, up and key (the part
        spec the worker receives carries them). The record's env_spec is the built spec as the worker strips it; the
        integrity check and the eps seed read that form."""
        import cache as C
        spec = {'world': dict(HDRI_WORLD), 'lights': [dict(LIGHT)]}
        part = dict(C.with_keys({'face': {'template': 't', 'rest_sha256': None, 'source': None}, 'env': spec})[1][1])
        self.assertEqual(sorted(set(part) - set(spec)), ['key', 'part', 'up'])
        stripped = {k: v for k, v in part.items() if k not in ('part', 'up', 'key')}
        self.assertEqual(stripped, spec)
        # P3's rebase: prim/env.spec_sha256 leaves SPEC_META out itself, so the part form hashes as the stripped
        # spec (a face key can never reach env_spec_sha256); a sha of any other spec is refused by the record check
        self.assertEqual(PC.env_spec_sha256(part), PC.env_spec_sha256(stripped))
        rec = dict(PC.env_block(stripped, 'v5', None, 'c' * 64), env_spec=stripped,
                   env_spec_sha256=PC.env_spec_sha256(stripped))
        self.assertEqual(PC.env_spec_problems(rec), [])
        self.assertEqual(PC.env_spec_problems(dict(rec, env_spec_sha256=PC.env_spec_sha256(dict(stripped,
                                                                                               lights=[])))),
                         ['env_spec_sha256'])
        self.assertEqual(PC.eps_seed({'yaw': 0.0, 'pitch': 0.0}, part), PC.eps_seed({'yaw': 0.0, 'pitch': 0.0},
                                                                                  stripped))
        ref = make_ref(env=spec)['shot']                       # the fake worker builds the stripped spec too
        self.assertEqual(ref['env_spec'], spec)
        self.assertEqual(ref['env_spec_sha256'], PC.env_spec_sha256(spec))

    def test_cheap_equality(self):
        spec = {'world': dict(HDRI_WORLD), 'lights': [dict(LIGHT)]}
        rec = dict(PC.env_block(spec, 'v5', None, 'c' * 64), env_spec=spec, env_spec_sha256=PC.env_spec_sha256(spec))
        self.assertEqual(PC.env_spec_problems(rec), [])
        for k in ('hdri_md5', 'hdri_files_hash', 'manifest_sha256', 'stats_subset_sha256', 'hdri_id', 'rotation_deg',
                  'strength', 'lights'):
            with self.subTest(k):
                r2 = dict(rec, **{k: 'zz' if k != 'lights' else []})
                self.assertEqual(PC.env_spec_problems(r2), [k])
        self.assertEqual(PC.env_spec_problems(dict(rec, env_spec_sha256='0' * 64)), ['env_spec_sha256'])
        grey = {'world': dict(GREY_WORLD), 'lights': []}
        g = dict(PC.env_block(grey, 'v5', None), env_spec=grey, env_spec_sha256=PC.env_spec_sha256(grey))
        self.assertEqual(PC.env_spec_problems(g), [])
        self.assertEqual(PC.env_spec_problems(dict(g, level=0.4)), ['level'])
        rig = {'rig': 'studio', 'az_offset_deg': 20.0}
        rr = dict(PC.env_block(rig), env_spec=rig, env_spec_sha256=PC.env_spec_sha256(rig))
        self.assertEqual(PC.env_spec_problems(rr), [])
        self.assertEqual(PC.env_spec_problems(dict(rr, world_kind='hdri')), ['world_kind'])

    @needs_registration
    def test_determinism_of_the_env_fields(self):
        """An env built from a record's env_spec gives the record's own section 4.6 fields (the env-build fields
        only: ev, eps, face_box and ev_clipped come from the meter and are copied, P3 09:2x item 3)."""
        for env in (HDRI_ENV, {'world': dict(GREY_WORLD), 'lights': [dict(LIGHT)]},
                    {'rig': 'studio', 'az_offset_deg': 35.0}):
            with self.subTest(kind=PC.world_kind(env)):
                rec = make_ref(env=env)['shot']
                s, b, w, d = agent_with([])
                again = b._env_block(rec['env_spec'])
                self.assertEqual({k: again.get(k) for k in PC.env_keys(rec)}, {k: rec[k] for k in PC.env_keys(rec)})
                self.assertEqual(set(again), set(PC.env_keys(rec)))


@needs_registration
class NoLeak(unittest.TestCase):
    """No value of a match record's light, env or ev groups reaches the agent (09:20 ruling 1; extended 10:0x): the
    reference uses its own HDRI, rotation, strength, lights, EV and white balance, and every agent-visible output of
    the session (replies, notes and errors of the render, of every later call that can show images or records, and
    of every refusal) is scanned for those values. The agent may see the image, its id, tier and view name."""

    def test_agent_texts_hold_no_env_or_ev_value(self):
        import wb_rule
        env = {'world': dict(LEAK_WORLD), 'lights': [dict(LIGHT, name='zz_leaklight_k9', power_w=77.125)]}
        good = make_ref(env=env, ev=1.375, kelvin=5321.0)
        bad = make_ref(env=env, image_id='ref2', edit=lambda r: r['env_spec']['world'].update(strength=2.5))
        other = make_ref(env=env, image_id='ref3', edit=lambda r: r.update(mh_env_commit='abc1234'))
        unlisted = make_ref(env={'world': dict(LEAK_WORLD, hdri_id='zz_leakunlisted_u4', md5='8d2c' * 8),
                                 'lights': []}, image_id='ref4')               # not a manifest row: refused
        rec = good['shot']
        k_applied = wb_rule.clamp_kelvin(5321.0, 2357.0)[0]
        self.assertEqual((rec['ev'], rec['reference_k'], rec['kelvin_applied']), (1.375, 2357.0, k_applied))
        markers = ['zz_leakmarker_q7', '137.375', '1.234567', LEAK_WORLD['md5'], LEAK_WORLD['files_hash'],
                   LEAK_WORLD['manifest_sha256'], LEAK_WORLD['subset_sha256'], rec['env_spec_sha256'],
                   'zz_leaklight_k9', '77.125', 'env_spec', '1.375', '2357', repr(k_applied), f'{k_applied:.2f}',
                   f'{k_applied:.1f}', f'{k_applied:g}', rec['shot_key'], 'zz_leakunlisted_u4', '8d2c' * 8,
                   repr(rec['blender_temperature_k']), f"{rec['blender_temperature_k']:g}"]
        mfst = MC.FakeManifest([LEAK_WORLD] + DECOYS, LEAK_WORLD['manifest_sha256'])
        s, b, w, d = agent_with([good, bad, other, unlisted], manifest=mfst)
        texts, listing = [], []

        def call(name, **kw):
            r, res = d.cell([(name, kw)])
            texts.append(json.dumps(r, default=str))
            texts.append(json.dumps(res, default=str))
            return r[0]
        call('refs')
        r = call('render', views=['match:ref1', 'front'], tier='P1')
        mid = r['ok'][0]['image_id']
        self.assertEqual(r['ok'][0]['view'], 'match:ref1')
        self.assertEqual(s.images[mid]['shot']['rotation_deg'], 137.375)          # the record does hold them
        call('show', images=[mid])
        call('image_file', image=mid)
        call('zoom', image=mid, part='eyes')
        rf, resf = d.cell([('find', {'kind': 'hdri', 'query': ''})])  # the catalogue's listing (ruling 1)
        listing.append(json.dumps(rf, default=str))
        texts.append(json.dumps(resf, default=str))
        from prim import env as PE_
        cat = [list(x) for x in PE_.find_hdri(mfst, '')[:8]]
        self.assertEqual(rf[0].get('ok'), cat)
        self.assertIn('zz_leakmarker_q7', listing[0])                 # one row of the catalogue, as for any episode
        other_ref = make_ref(env={'world': dict(DECOYS[3]), 'lights': []})
        s2, b2, w2, d2 = agent_with([other_ref], manifest=mfst)       # another reference, the same manifest
        rf2, _ = d2.cell([('find', {'kind': 'hdri', 'query': ''})])
        self.assertEqual(json.dumps(rf2[0].get('ok')), json.dumps(rf[0].get('ok')))  # byte-equal: not the refs'
        self.assertIsNotNone(rf2[0].get('ok'))
        call('find', kind='preset', query='')
        call('budget')
        for name, kw in (('doc.show', {}), ('doc.export', {}), ('doc.get', {'call': 'render'})):
            call(name, **kw)
        for name, kw in (('measure.compare_shape', {'refs': ['ref1'], 'renders': [mid]}),
                         ('measure.compare_colour', {'ref': 'ref1', 'render': mid}),
                         ('measure.compare_edit', {'image_a': mid, 'image_b': r['ok'][1]['image_id']})):
            call(name, **kw)
        for v in ('match:ref2', 'match:ref3', 'match:ref4', 'match:r1', 'match:zz'):
            call('render', views=[v], tier='P1')
        call('camera.set_white_balance', kelvin=4000.0)
        try:
            texts.append(s.export_text())
        except Exception as e:                    # noqa: BLE001
            texts.append(str(e))
        with mock.patch.object(PC, 'env_spec_problems', return_value=['x']):
            texts.append(json.dumps(d.one('render', views=['match:ref1'], tier='P1')))
        blob = '\n'.join(texts)
        self.assertIn('match:ref1', blob)                                            # the scan saw the session
        self.assertIn('cannot be rendered', blob)
        for mk in markers:
            self.assertNotIn(mk, blob, mk)
        for mk in markers:                                          # the listing: every marker but the catalogue id
            if mk != 'zz_leakmarker_q7':
                self.assertNotIn(mk, listing[0], mk)

if __name__ == '__main__':
    unittest.main(verbosity=2)
