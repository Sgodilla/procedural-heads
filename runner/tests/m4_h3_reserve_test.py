"""P26a: G26 on R3a's target shot records (runner/r3a_target.py shot_specs, env_spec), 16 Nov 2026; design note
section 1, exit 12 (R3aShots), and exit 11's id check.

  - every target shot passes prim/camera.check_zone(yaw, pitch, 'generator'), which refuses the held-out band and its
    margin; a shot drawn in the band or the margin stops the target; a registration that cannot be checked refuses
    every view (fail closed);
  - every drawn HDRI passes hdri_rule.drawable() and not hdri_rule.reserved(), the registered functions themselves
    (never a copy); a reserved or undrawable id stops the target;
  - the pilot's neutral shots (s1, s4, s5) of the 20 r3a_dev targets all lie clear of the band and the margin, and
    are checked anyway; s2 and s3 never appear; a non-neutral s5 is dropped, a non-neutral s1 or s4 stops the target.

The band is read from the registration through hdri_rule (as camera.band_text does), never written here. No HDRI id
is printed. Pure Python: no ledger, no face, no Blender.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B runner/tests/m4_h3_reserve_test.py
"""
import copy
import os
import sys
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import runner.r3a_target as T  # noqa: E402
from testneeds import needs_file  # noqa: E402

CAM, HR = T.dep('camera'), T.dep('hdri_rule')
PIDS = [f'dev{k}' for k in range(30600, 30620)]
# shot_specs draws its shots with mh_character/mhc_spec.sample_shots; every view is checked against the held-out
# view band of the H3 registration; env_spec draws from the HDRI catalogue less the H3 reserve (registration, list).
needs_shots = needs_file('mh_character/mhc_spec.py', 'the older character generator')
needs_band = needs_file('design/primitives/serverlib/data/h3_reserve_registration.json',
                        'the registration of the held-out view band')
needs_hdris = needs_file(('design/primitives/serverlib/data/h3_reserve_registration.json',
                          'design/primitives/serverlib/data/h3_reserve_list.json', HR.CATALOGUE, HR.PEOPLE_DETECT),
                         'the HDRI catalogue and its held-out reserve')


def seed(pid):
    return 9_500_000 + int(pid[3:])


class Patched:
    """Replace a module attribute for one block (restored on exit)."""

    def __init__(self, mod, name, value):
        self.mod, self.name, self.value = mod, name, value

    def __enter__(self):
        self.old = getattr(self.mod, self.name)
        setattr(self.mod, self.name, self.value)

    def __exit__(self, *a):
        setattr(self.mod, self.name, self.old)


class R3aShots(unittest.TestCase):
    def band(self):
        st, _why = HR._h3_camera()
        self.assertIsNotNone(st, 'the H3 registration cannot be checked on this machine')
        lo, hi, pm = st['band']
        return float(lo), float(hi), float(pm), float(st['min_margin'])

    def shots_with(self, pid, key, **cam):
        """sample_shots with shot `key` changed (camera fields, or expression name)."""
        MS = T.dep('mhc_spec')
        real = MS.sample_shots
        expr = cam.pop('expression', None)

        def fake(seed_, head):
            out = copy.deepcopy(real(seed_, head))
            for sh in out:
                if sh['name'][:2] == key:
                    sh['camera'].update(cam)
                    if expr:
                        sh['expression'] = dict(sh['expression'], name=expr)
            return out
        return Patched(MS, 'sample_shots', fake)

    @needs_shots
    @needs_band
    def test_pilot_shots_clear(self):
        n = 0
        for pid in PIDS:
            sh = T.shot_specs(seed(pid), pid)
            self.assertEqual(sh[0]['shot'], 's1')
            for s in sh:
                n += 1
                self.assertIn(s['shot'], ('s1', 's4', 's5'))
                self.assertEqual(s['h3']['zone'], 'clear')
                v = s['slots']['camera.set_view']
                z, _m, _why = HR.camera_zone(v['yaw_deg'], v['pitch_deg'])
                self.assertEqual(z, 'clear')
        self.assertGreaterEqual(n, 40)

    @needs_shots
    @needs_band
    def test_band_and_margin_refused(self):
        lo, hi, pm, margin = self.band()
        pid = PIDS[0]
        mid = 0.5 * (lo + hi)
        for key in ('s1', 's4'):
            with self.shots_with(pid, key, yaw=mid, pitch=0.0):
                with self.assertRaises(CAM.CameraRefused):
                    T.shot_specs(seed(pid), pid)
        inside_margin = lo - 0.5 * margin
        if inside_margin > 0:
            with self.shots_with(pid, 's4', yaw=inside_margin, pitch=0.0):
                z, _m, _w = HR.camera_zone(inside_margin, 0.0)
                self.assertEqual(z, 'margin')
                with self.assertRaises(CAM.CameraRefused):
                    T.shot_specs(seed(pid), pid)

    @needs_shots
    def test_unchecked_registration_refuses_every_view(self):
        pid = PIDS[0]
        with Patched(HR, '_h3_camera', lambda: (None, 'test: the registration cannot be checked')):
            with self.assertRaises(CAM.CameraRefused):
                T.shot_specs(seed(pid), pid)

        def broken(*a, **k):
            raise RuntimeError('test')
        with Patched(HR, 'camera_zone', broken):
            with self.assertRaises(CAM.CameraRefused):
                T.shot_specs(seed(pid), pid)

    @needs_shots
    @needs_band
    def test_front_ref_and_neutral(self):
        pid = PIDS[0]
        with self.shots_with(pid, 's1', yaw=30.0):
            with self.assertRaises(T.TargetError):
                T.shot_specs(seed(pid), pid)
        for key in ('s1', 's4'):
            with self.shots_with(pid, key, expression='open_smile'):
                with self.assertRaises(T.TargetError):
                    T.shot_specs(seed(pid), pid)
        with self.shots_with(pid, 's5', expression='smile_mild'):
            self.assertNotIn('s5', [s['shot'] for s in T.shot_specs(seed(pid), pid)])
        with self.shots_with(pid, 's4', focal_mm=500.0):           # outside the api range: check_slots refuses
            with self.assertRaises(T.TargetError):
                T.shot_specs(seed(pid), pid)

    def hdri_pid(self):
        for pid in PIDS:
            env = T.env_spec(seed(pid), pid)
            if env['source'] == 'hdri':
                return pid
        self.fail('no r3a_dev target draws an HDRI')

    def after_listing(self, name, answer):
        """Patch hdri_rule.<name> to give `answer` once drawable_ids() has listed the ids (the check after the draw,
        not the listing, is under test)."""
        real_ids, real = HR.drawable_ids, getattr(HR, name)
        state = {'listed': False}

        def ids(entries=None):
            out = real_ids(entries)
            state['listed'] = True
            return out

        def patched(*a, **k):
            return answer if state['listed'] else real(*a, **k)
        return Patched(HR, 'drawable_ids', ids), Patched(HR, name, patched)

    @needs_hdris
    def test_reserved_or_undrawable_hdri_refused(self):
        pid = self.hdri_pid()
        for name, answer in (('reserved', (True, 'test: reserved')), ('drawable', (False, 'test: not drawable'))):
            p1, p2 = self.after_listing(name, answer)
            with p1, p2:
                with self.assertRaises(T.TargetError) as cm:
                    T.env_spec(seed(pid), pid)
                self.assertIn('reserved or not drawable', str(cm.exception))
            self.assertEqual(T.env_spec(seed(pid), pid)['source'], 'hdri')

    @needs_hdris
    def test_drawn_hdris_are_drawable(self):
        seen = 0
        for pid in PIDS:
            env = T.env_spec(seed(pid), pid)
            if env['source'] == 'hdri':
                seen += 1
                hid = env['record']['hdri_id']
                self.assertTrue(HR.drawable(hid)[0])
                self.assertFalse(HR.reserved(hid)[0])
                self.assertNotIn(hid, str(env['class']))
        self.assertGreaterEqual(seen, 1)

    def test_no_drawable_hdri_fails_closed(self):
        with Patched(HR, 'drawable_ids', lambda entries=None: {}):
            with self.assertRaises(T.TargetError):
                T.env_spec(seed(PIDS[0]), PIDS[0])


if __name__ == '__main__':
    unittest.main()
