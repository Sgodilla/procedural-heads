"""M1 exit 9, P4's part: the camera half of G26 (R2 rulings P4 Q4 and Q21, 16 Nov 2026; the H3 code final check:
"P4 must call view_zone, or pass the registered band explicitly, never a literal band").

    cd procedural-heads && nice -n 19 <the lfm3-probe venv>/bin/python -I -B scene_server/tests/m1_h3_camera_test.py
    (M0_BLENDER=1 adds the real-render class; laptop rules: one Blender, -t 2, nice 19, under the heavy lock)

What each class checks:
  CameraZone   hdri_rule.camera_zone reads the band and margin from the registration alone: the same fields and the
               same answers (zone AND margin) as view_zone on 2,000 views; it answers with the list absent; every
               registration spoil makes every view 'band' (fail closed); read once per process, the cache keyed by
               the pin. HDRI draws still fail closed on any list or pin problem through drawable() (P2's test).
  SetView      camera.set_view refuses yaw +-55 at pitch 0 (every mode) with the document unchanged and the band in
               the registration's words; allows 45 for the agent (the render's record marks it inside the margin and
               the runner's h3_log keeps it); refuses the margin for builder-written views (generator mode)
  RenderViews  every view of a render is checked before anything renders (the slot composed with the view: set_view
               20 + left34 = 55 is refused, nothing rendered, nothing charged); the post-render check catches a
               worker that placed another direction; the zone function is called for every check (a spy), and an
               error in it refuses (fail closed); a registration that cannot be checked refuses every view
  RealRenders  (M0_BLENDER=1) the five named views rendered on the laptop worker: every record's h3 zone is 'clear'
               with the registration's known margins (front 50, three-quarter 15, profile 30 degrees)
SetView and RenderViews run on every machine: the real face authority with D:, the stub without it
(m1_camera_common.face; review fix 8).
"""
import os
import random
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from m0_common import B, BLENDER_OK, S, data_ok, face_authority, snapshot  # noqa: E402
import m1_camera_common as MC  # noqa: E402
import m1_h3_reserve_test as H  # noqa: E402  (P2's fixture builders; its classes are not collected here)
import hdri_rule  # noqa: E402
from prim import camera as PC  # noqa: E402
from m1_camera_pure_test import server  # noqa: E402
from testneeds import dir_reason, needs_file  # noqa: E402

# hdri_rule.camera_zone reads the band from the registration alone; view_zone (the reserve) also reads the list
needs_registration = needs_file(os.path.relpath(hdri_rule.H3_REGISTRATION, ROOT),
                                'the registration of the held-out view band')
needs_reserve_list = needs_file(os.path.relpath(hdri_rule.H3_LIST, ROOT), 'the held-out reserve list')
needs_ts12 = needs_file([H.DATA_PREFIX + n for n in H.NAMES.values()], 'the location-group tables the registration pins')
REAL_NEEDS = '; '.join(r for r in (
    None if BLENDER_OK else 'runs only with M0_BLENDER=1 (real renders with Blender)',
    dir_reason('CHARGEN_MH_LIB', B.MH_LIB, 'the MetaHuman library', ('face_model_presets.npz',)),
    dir_reason('CHARGEN_E2_OUT', B.E2_OUT, 'the face controls built from the MetaHuman library',
               ('controls_anchored.npz',))) if r) or 'needs the MetaHuman library and the face controls built from it'

KNOWN = {'front': 50.0, 'left34': 15.0, 'right34': 15.0, 'left90': 30.0, 'right90': 30.0}


def spoil_cases():
    return {
        'pin unset': lambda R, d: setattr(R, 'H3_REGISTRATION_SHA256', None),
        'pin not hex': lambda R, d: setattr(R, 'H3_REGISTRATION_SHA256', 'z' * 64),
        'pin mismatch': lambda R, d: setattr(R, 'H3_REGISTRATION_SHA256', '0' * 64),
        'file missing': lambda R, d: os.remove(R.H3_REGISTRATION),
        'path moved': lambda R, d: setattr(R, 'H3_REGISTRATION', os.path.join(d, 'gone.json')),
        'schema string': lambda R, d: setattr(R, 'H3_REGISTRATION_SCHEMA', 'h3_reserve_registration v0'),
    }


class CameraZone(H.TmpCase):
    @needs_registration
    @needs_reserve_list
    @needs_ts12
    def test_same_fields_on_the_committed_files(self):
        st, why = hdri_rule._h3()
        cam, why_c = hdri_rule._h3_camera()
        self.assertIsNotNone(st, why)
        self.assertIsNotNone(cam, why_c)
        self.assertEqual((cam['band'], cam['min_margin']), (st['band'], st['min_margin']))
        self.assertEqual(set(cam), {'band', 'min_margin'})

    @needs_registration
    @needs_reserve_list
    @needs_ts12
    def test_same_answers_on_2000_views(self):
        rng = random.Random(9)
        views = [(y, p) for y, p, _m in H.KNOWN] + [(55.0, 0.0), (45.0, 0.0), (40.0, 0.0), (50.0, 10.0)]
        views += [(rng.uniform(-400.0, 400.0), rng.uniform(-90.0, 90.0)) for _ in range(2000 - len(views))]
        zones = set()
        for y, p in views:
            a, b = hdri_rule.view_zone(y, p), hdri_rule.camera_zone(y, p)
            self.assertEqual(a[:2], b[:2], (y, p))                       # the zone AND the margin value
            zones.add(a[0])
        self.assertEqual(zones, {'band', 'margin', 'clear'})

    def test_follows_another_registered_band(self):
        def edit(reg):
            reg['camera']['band']['yaw_abs_deg'] = [30.0, 40.0]
            reg['camera']['band']['pitch_abs_max_deg'] = 5.0
            reg['camera']['margin']['min_deg'] = 8.0
        R, _d = self.ready(reg_edit=edit)
        self.assertEqual(R._h3_camera()[0], {'band': (30.0, 40.0, 5.0), 'min_margin': 8.0})
        for y, p in ((35.0, 0.0), (45.0, 0.0), (55.0, 0.0), (0.0, 0.0), (-35.0, 4.0)):
            self.assertEqual(R.camera_zone(y, p)[:2], R.view_zone(y, p)[:2], (y, p))
        self.assertEqual(R.camera_zone(55.0, 0.0)[0], 'clear')
        self.assertEqual(R.camera_zone(-35.0, 4.0)[0], 'band')

    def test_answers_with_the_list_absent(self):
        R, d = self.ready()
        os.remove(R.H3_LIST)
        R.clear_caches()
        self.assertEqual(R.view_zone(0.0, 0.0)[:2], ('band', None))      # the reserve fails closed (P2)
        self.assertEqual(R.drawable('zza_1')[0], False)
        self.assertEqual(R.camera_zone(0.0, 0.0)[:2], ('clear', 50.0))
        self.assertEqual(R.camera_zone(55.0, 0.0)[:2], ('band', 0.0))
        self.assertEqual(R.camera_zone(45.0, 0.0)[0], 'margin')

    def test_every_registration_spoil_refuses_every_view(self):
        bad_blocks = {'non-finite': lambda r: r['camera']['band'].__setitem__('yaw_abs_deg', [50.0, float('inf')]),
                      'not mirrored': lambda r: r['camera']['band'].__setitem__('mirrored', False),
                      'open band': lambda r: r['camera']['band'].__setitem__('closed', False),
                      'metric': lambda r: r['camera']['margin'].__setitem__('metric', 'euclid'),
                      'zero margin': lambda r: r['camera']['margin'].__setitem__('min_deg', 0.0),
                      'no camera block': lambda r: r.pop('camera')}
        cases = [(k, None, f) for k, f in spoil_cases().items()] + [(k, e, None) for k, e in bad_blocks.items()]
        for label, edit, spoil in cases:
            with self.subTest(label):
                R, d = self.ready(reg_edit=edit) if edit else self.ready()
                if spoil:
                    spoil(R, d)
                    R.clear_caches()
                for y, p in ((0.0, 0.0), (35.0, 0.0), (55.0, 0.0), (180.0, 45.0), (-90.0, -30.0)):
                    z, m, why = R.camera_zone(y, p)
                    self.assertEqual((z, m), ('band', None), (label, y, p))
                    self.assertIn('fail closed', why)

    def test_read_once_and_never_the_list(self):
        R, d = self.ready()
        reads = []
        real = R._read_pinned
        R._read_pinned = lambda path, sha256: (reads.append(os.path.basename(path)), real(path, sha256))[1]
        R.clear_caches()
        for _ in range(3):
            R.camera_zone(55.0, 0.0)
            R.camera_zone(0.0, 0.0)
        self.assertEqual(reads, ['h3_reserve_registration.json'])

    def test_the_cache_key_holds_the_pin_path_and_schema(self):
        for name, value in (('H3_REGISTRATION_SHA256', '0' * 64), ('H3_REGISTRATION', 'gone.json'),
                            ('H3_REGISTRATION_SCHEMA', 'h3_reserve_registration v0')):
            with self.subTest(name=name):
                R, d = self.ready()
                self.assertEqual(R.camera_zone(0.0, 0.0)[0], 'clear')
                keep = getattr(R, name)
                setattr(R, name, os.path.join(self.tmp, value) if value == 'gone.json' else value)
                self.assertEqual(R.camera_zone(0.0, 0.0)[:2], ('band', None))     # no clear_caches()
                setattr(R, name, keep)
                self.assertEqual(R.camera_zone(0.0, 0.0)[0], 'clear')


@needs_registration
class SetView(unittest.TestCase):
    def test_the_band_is_refused_in_every_mode(self):
        for mode in ('agent', 'generator'):
            for y in (55.0, -55.0, 50.0, -60.0):
                with self.subTest(mode=mode, yaw=y):
                    s, b, w, d = server(mode=mode)
                    s.begin('cell', client=d.tok)
                    before = snapshot(s)
                    r = s.handle('camera.set_view', {'yaw_deg': y}, client=d.tok)
                    self.assertIn('error', r)
                    self.assertIn('held-out view band', r['error'])
                    self.assertIn('views with 50° <= |yaw| <= 60° at |pitch| <= 10° are refused', r['error'])
                    self.assertIn('the call changed nothing', r['error'])
                    self.assertEqual(snapshot(s), before)
                    s.end(True)
        s, b, w, d = server()
        self.assertIn('ok', d.one('camera.set_view', yaw_deg=55.0, pitch_deg=20.0))   # 10 degrees off: clear

    def test_the_margin_is_logged_for_the_agent(self):
        s, b, w, d = server()
        self.assertIn('ok', d.one('camera.set_view', yaw_deg=45.0))
        r, _ = d.cell([('render', {'views': ['front'], 'tier': 'P0'})])
        rec = s.images[r[0]['ok'][0]['image_id']]['shot']
        self.assertEqual(rec['h3']['zone'], 'margin')
        self.assertAlmostEqual(rec['h3']['margin_deg'], 5.0, places=6)
        self.assertEqual((rec['h3']['band_source'], rec['h3']['mode']), ('registration', 'agent'))
        self.assertEqual(rec['h3']['registration_sha256'], hdri_rule.H3_REGISTRATION_SHA256)
        self.assertEqual(len(b.h3_log), 1)
        self.assertEqual(b.h3_log[0]['view'], 'front')

    def test_the_margin_is_refused_for_builder_views(self):
        s, b, w, d = server(mode='generator')
        for y in (45.0, -41.0, 61.0):
            r = d.one('camera.set_view', yaw_deg=y)
            self.assertIn('error', r, y)
            self.assertIn('builder-written views keep the margin', r['error'])
        for y in (40.0, -40.0, 70.0):                                    # exactly 10 degrees off: clear
            self.assertIn('ok', d.one('camera.set_view', yaw_deg=y), y)


class RenderViews(unittest.TestCase):
    @needs_registration
    def test_composed_views_are_checked_before_anything_renders(self):
        s, b, w, d = server()
        d.one('camera.set_view', yaw_deg=20.0)
        s.begin('cell', client=d.tok)
        before = snapshot(s)
        r = s.handle('render', {'views': ['front', 'left34'], 'tier': 'P1'}, client=d.tok)
        self.assertIn('error', r)
        self.assertIn('render: view left34: yaw 55° and pitch 0° are in the held-out view band', r['error'])
        self.assertEqual(snapshot(s), before)
        self.assertFalse([c for c in w.calls if c[0] in ('render', 'materialize')])
        s.end(True)
        r, _ = d.cell([('render', {'views': ['front', 'right34'], 'tier': 'P0'})])
        self.assertIn('ok', r[0])
        yaws = [s.images[x['image_id']]['shot']['h3']['yaw'] for x in r[0]['ok']]
        self.assertAlmostEqual(yaws[0], 20.0, places=6)
        self.assertAlmostEqual(yaws[1], -15.0, places=6)

    @needs_registration
    def test_a_worker_that_places_another_direction_is_caught(self):
        for bad, why in ((55.0, 'band'), (0.01, 'direction')):
            with self.subTest(why=why):
                s, b, w, d = server(bad_yaw=bad)
                s.begin('cell', client=d.tok)
                before = snapshot(s)
                r = s.handle('render', {'views': ['front'], 'tier': 'P0'}, client=d.tok)
                self.assertIn('error', r)
                self.assertIn('failed the held-out band check', r['error'])
                self.assertEqual(snapshot(s), before)
                self.assertIsNone(b.held)                                # nothing held from a refused render
                s.end(True)

    @needs_registration
    def test_every_check_calls_the_zone_function(self):
        s, b, w, d = server()
        calls = []
        real = hdri_rule.camera_zone

        def spy(y, p, *a):
            calls.append((round(y, 6), round(p, 6)))
            return real(y, p, *a)
        with mock.patch.object(hdri_rule, 'camera_zone', spy):
            d.one('camera.set_view', yaw_deg=10.0)
            self.assertEqual(calls, [(10.0, 0.0)])
            d.cell([('render', {'views': ['front', 'left90'], 'tier': 'P0'})])
        self.assertEqual(sorted(set(calls)), [(10.0, 0.0), (100.0, 0.0)])
        self.assertEqual(len(calls), 5)                                  # set_view, 2 before, 2 after the render

    def test_a_zone_error_refuses(self):
        s, b, w, d = server()
        with mock.patch.object(hdri_rule, 'camera_zone', side_effect=RuntimeError('boom')):
            r = d.one('camera.set_view', yaw_deg=0.0)
            self.assertIn('could not be checked', r['error'])
            r, _ = d.cell([('render', {'views': ['front'], 'tier': 'P0'})])
            self.assertIn('error', r[0])

    @needs_registration
    def test_an_unreadable_registration_refuses_every_view(self):
        s, b, w, d = server()
        keep = hdri_rule.H3_REGISTRATION_SHA256
        try:
            hdri_rule.H3_REGISTRATION_SHA256 = '0' * 64
            r = d.one('camera.set_view', yaw_deg=0.0)
            self.assertIn('cannot be checked on this server', r['error'])
            r, _ = d.cell([('render', {'views': ['front'], 'tier': 'P0'})])
            self.assertIn('error', r[0])
        finally:
            hdri_rule.H3_REGISTRATION_SHA256 = keep
        self.assertIn('ok', d.one('camera.set_view', yaw_deg=0.0))


@unittest.skipUnless(BLENDER_OK and data_ok(), REAL_NEEDS)
@needs_registration
class RealRenders(unittest.TestCase):
    def test_the_named_views_are_clear(self):
        import m1_camera_test as MT
        s, b, d = MT.real_server()
        try:
            r, _ = d.cell([('render', {'views': list(KNOWN), 'tier': 'P0'})])
            self.assertIn('ok', r[0], r)
            for x in r[0]['ok']:
                rec = s.images[x['image_id']]['shot']
                self.assertEqual(rec['h3']['zone'], 'clear', rec['view'])
                self.assertAlmostEqual(rec['h3']['margin_deg'], KNOWN[rec['view']], places=4)
                self.assertGreaterEqual(rec['h3']['margin_deg'], PC.margin_deg_registered())
        finally:
            b.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
