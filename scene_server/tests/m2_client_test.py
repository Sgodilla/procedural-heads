"""P12: the measure client and the service's dispatcher, in process (LocalTransport: wire.py's strict JSON both
ways). Plain Python (stub bodies; no MediaPipe).

    python -I -B scene_server/tests/m2_client_test.py
"""
import copy
import hashlib
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_common as C  # noqa: E402
import server as S  # noqa: E402
if C.ROOT not in sys.path:
    sys.path.append(C.ROOT)                # testneeds, when the file is run directly
from testneeds import needs_file  # noqa: E402

MC, SV, rules, registry = C.MC, C.SV, C.rules, C.registry

# The service's hello reports whether WP3's frozen measure files are intact (measure/pins.py), and the client will
# not use a service whose files are not. Two of them are the shape calibration table, which is not shipped, so every
# test here that gets a reply from the service needs it, even with the stub bodies.
CALIBRATION = ('scene_server/measure/data/shape_calibration_v1.json',
               'scene_server/measure/data/shape_calibration_v1.json.sha256')
needs_frozen = needs_file(CALIBRATION, 'the shape calibration table (fitted on MetaHuman renders)')


class Base(unittest.TestCase):
    def setUp(self):
        self.specs = C.stub_specs()
        self.seen = []
        self.p1 = C.write_png(f'{self.id().rsplit(".", 1)[-1]}_a.png', colour=(100, 80, 60))
        self.p2 = C.write_png(f'{self.id().rsplit(".", 1)[-1]}_b.png', colour=(110, 85, 65))
        self.pr = C.write_png(f'{self.id().rsplit(".", 1)[-1]}_ref.png', colour=(90, 70, 50))
        self.server = C.FakeServer({
            'r1': C.rec('r1', self.p1), 'r2': C.rec('r2', self.p2),
            'r0': C.rec('r0', self.p1, tier='P0', shot=C.shot_m0(tier='P0')),
            'ref1': C.rec('ref1', self.pr, kind='reference'),
            'z1': dict(C.rec('z1', self.p1), kind='zoom')})

    def client(self, value_fn=None, log_fn=None, **kw):
        bodies = C.stub_bodies(self.specs, value_fn=value_fn, log_fn=log_fn, seen=self.seen)
        c, d = C.local_client(self.specs, bodies, **kw)
        return c, d

    def refused(self, c, name, kw):
        with self.assertRaises(S.Refused) as cm:
            c.measure(name, kw, self.server)
        return str(cm.exception)


class Calls(Base):
    @needs_frozen
    def test_flat_measure_answers_and_logs(self):
        c, d = self.client(log_fn=lambda n, kw: {'probe_sd': 0.12})
        out = c.measure('measure.light', {'image': 'r1'}, self.server)
        self.assertEqual(out, {'kind': 'light', 'value': C.stub_value('measure.light')})
        self.assertEqual(len(c.priv_log), 1)
        e = c.priv_log[0]
        self.assertEqual((e['tx'], e['name'], e['images'], e['log']), ('cell1', 'measure.light', {'image': ['r1']},
                                                                        {'probe_sd': 0.12}))
        self.assertNotIn('probe_sd', C.jdump(out))
        self.assertTrue(c.hello['face_id_blocked'] and c.hello['pins_ok'])

    @needs_frozen
    def test_request_carries_sha_and_record(self):
        c, d = self.client()
        c.measure('measure.skin_colour', {'image': 'r1', 'region': 'cheeks'}, self.server)
        name, kw, trusted = self.seen[-1]
        h = kw['image']
        self.assertEqual(h.sha256, hashlib.sha256(open(self.p1, 'rb').read()).hexdigest())
        self.assertEqual((h.id, h.kind, h.tier, kw['region']), ('r1', 'render', 'P1', 'cheeks'))
        self.assertEqual(h.shot['version'], 'shot_m0_v1')

    def test_pending_and_refused_r3a_not_built(self):
        specs = C.stub_specs(built=C.CUT_D)
        self.specs = specs
        c, d = self.client()
        for n in ('measure.hair', 'measure.iris_colour', 'measure.brows', 'measure.segment', 'measure.face_points'):
            t = self.refused(c, n, {'image': 'r1'})
            self.assertEqual(t, registry.NOT_BUILT.format(name=n))
        self.assertIsNone(c.transport)                         # no service start for a refused name

    def test_zoom_refused(self):
        c, d = self.client()
        t = self.refused(c, 'measure.light', {'image': 'z1'})
        self.assertIn('z1 is a zoom', t)

    def test_p0_refused_before_service(self):
        c, d = self.client()
        t = self.refused(c, 'measure.skin_colour', {'image': 'r0', 'region': 'cheeks'})
        self.assertIn('P0 clay render', t)
        self.assertEqual(self.seen, [])

    def test_s57_refused_with_match_hint(self):
        self.server.images['r2']['shot'] = C.shot_m0(ev=3.0)
        c, d = self.client()
        t = self.refused(c, 'measure.compare_colour', {'ref': 'ref1', 'render': 'r2', 'region': 'cheeks'})
        self.assertIn('differ in ev', t)
        self.assertIn('match:ref1', t)
        self.assertEqual(self.seen, [])

    def test_missing_or_changed_file(self):
        c, d = self.client()
        self.server.images['r1']['file'] = C.inside(os.path.join(C.TMP(), 'nope.png'))
        t = self.refused(c, 'measure.light', {'image': 'r1'})
        self.assertIn('(an input could not be read; ref', t)
        self.assertNotIn(C.TMP(), t)

    @needs_frozen
    def test_file_changed_after_request_refused_by_service(self):
        c, d = self.client()
        orig = MC.LocalTransport.call

        def tamper(tr, msg, timeout=None):
            if msg.get('op') == 'measure':
                with open(self.p1, 'ab') as f:
                    f.write(b'\0')
            return orig(tr, msg)
        MC.LocalTransport.call = tamper
        try:
            t = self.refused(c, 'measure.light', {'image': 'r1'})
        finally:
            MC.LocalTransport.call = orig
        self.assertIn('(an input could not be read; ref', t)
        self.assertIn('sha256 differs', c.details.items[-1]['detail'])

    def test_provider_missing_refused(self):
        self.specs['measure.light']['trusted'] = ('face_features',)
        c, d = self.client(providers={})
        t = self.refused(c, 'measure.light', {'image': 'r1'})
        self.assertIn('(a missing input; ref', t)
        self.assertEqual(self.seen, [])

    @needs_frozen
    def test_provider_runs_on_authority_and_reaches_body(self):
        self.specs['measure.light']['trusted'] = ('face_features',)
        got = []

        def prov(server, backend, images, kw):
            got.append((sorted(images), kw))
            return {'eye_width': 31.5}
        c, d = self.client(providers={'face_features': prov})
        c.measure('measure.light', {'image': 'r1'}, self.server)
        self.assertEqual(self.seen[-1][2], {'face_features': {'eye_width': 31.5}})
        self.assertEqual(got[0][0], ['image'])

    @needs_frozen
    def test_render_without_size_refused(self):
        """Review NIT d: a render's size is required (the service's decoded-size check needs it); a reference's
        may be absent."""
        c, d = self.client()
        for bad in (None, [8], [8, True], [8, 0], ['8', 6], [8.0, 6]):
            self.server.images['r1']['size'] = bad
            self.assertIn('(a missing input; ref', self.refused(c, 'measure.light', {'image': 'r1'}), bad)
            self.assertIn('r1: size', c.details.items[-1]['detail'])
        self.assertIsNone(c.transport)                           # refused here, before any service start
        self.assertEqual(self.seen, [])
        self.server.images['r1']['size'] = [8, 6]
        self.server.images['ref1']['size'] = None
        out = c.measure('measure.compare_colour', {'ref': 'ref1', 'render': 'r1', 'region': 'cheeks'}, self.server)
        self.assertEqual(out['kind'], 'colour')

    def test_unredactable_record_is_a_fixed_defect(self):
        """Review NIT g: a record value that cannot be tokenised gives the fixed defect text, not a generic error."""
        self.server.images['r1']['shot'] = C.shot_m0(face={'start': object()})
        c, d = self.client()
        with self.assertRaises(Exception) as cm:
            c.measure('measure.light', {'image': 'r1'}, self.server)
        self.assertIsInstance(cm.exception, S.Refused)
        self.assertIn('(a missing input; ref', str(cm.exception))
        self.assertEqual(self.seen, [])

    def test_provider_refusal_text_cleaned_and_scanned(self):
        """Review SHOULD 4: a provider sees full records; its refusal text passes clean_text and the leak scan."""
        self.specs['measure.light']['trusted'] = ('face_features',)
        self.server.images['ref1']['shot'] = C.shot_m1('hdri', hdri_id='H_PROVLEAK_REF')
        texts = {'clean': 'measure.light: no face in ref1',
                 'path': 'measure.light: see ' + C.FAKE_HOME,
                 'hidden': 'measure.light: lit by H_PROVLEAK_REF',
                 'token': 'measure.light: ' + 'h:' + 'ab' * 16}

        def prov(server, backend, images, kw):
            raise rules.AgentRefusal(texts[self.mode])
        c, d = self.client(providers={'face_features': prov})
        self.mode = 'clean'
        self.assertEqual(self.refused(c, 'measure.light', {'image': 'ref1'}), texts['clean'])
        for mode, reason in (('path', 'a malformed result'), ('hidden', 'a rule check failed'),
                             ('token', 'a rule check failed')):
            self.mode = mode
            t = self.refused(c, 'measure.light', {'image': 'ref1'})
            self.assertIn(f'({reason}; ref', t, mode)
            self.assertNotIn('H_PROVLEAK', t)
            self.assertNotIn('h:abab', t)
        self.assertEqual(self.seen, [])

    def test_provider_non_finite_refused(self):
        self.specs['measure.light']['trusted'] = ('face_features',)
        c, d = self.client(providers={'face_features': lambda *a: {'x': float('nan')}})
        t = self.refused(c, 'measure.light', {'image': 'r1'})
        self.assertIn('(a non-finite result; ref', t)
        self.assertEqual(self.seen, [])


@needs_frozen
class Results(Base):
    def test_non_finite_body_refused(self):
        for bad in (float('nan'), float('inf'), float('-inf')):
            c, d = self.client(value_fn=lambda n, kw, b=bad: C.stub_value(n, key_az_deg=b))
            t = self.refused(c, 'measure.light', {'image': 'r1'})
            self.assertIn('(a non-finite result; ref', t)
            self.assertEqual(c.priv_log, [])

    def test_non_finite_log_refused(self):
        c, d = self.client(log_fn=lambda n, kw: {'whole_edit': [1.0, float('nan')]})
        t = self.refused(c, 'measure.light', {'image': 'r1'})
        self.assertIn('(a non-finite result; ref', t)

    def test_extra_or_missing_key_refused(self):
        c, d = self.client(value_fn=lambda n, kw: dict(C.stub_value(n), extra=1.0))
        self.assertIn('(a malformed result; ref', self.refused(c, 'measure.light', {'image': 'r1'}))
        c, d = self.client(value_fn=lambda n, kw: {k: v for k, v in C.stub_value(n).items() if k != 'key_az_deg'})
        self.assertIn('(a malformed result; ref', self.refused(c, 'measure.light', {'image': 'r1'}))

    def test_oversized_log_entry_refused(self):
        """P24a's privlog pages whole entries: one entry over 900 KiB is refused, not logged."""
        c, d = self.client(log_fn=lambda n, kw: {'big': ['x' * 1000] * 950})
        t = self.refused(c, 'measure.light', {'image': 'r1'})
        self.assertIn('(a malformed result; ref', t)
        self.assertIn('bytes >', c.details.items[-1]['detail'])
        self.assertEqual(c.priv_log, [])
        c, d = self.client(log_fn=lambda n, kw: {'big': ['x' * 1000] * 800})
        self.assertEqual(c.measure('measure.light', {'image': 'r1'}, self.server)['kind'], 'light')
        self.assertEqual(len(c.priv_log), 1)

    def test_reply_without_log_refused(self):
        """Review SHOULD 7: compare_edit's whole-edit test lives in the log; a reply without one is a defect."""
        c, d = self.client(log_fn=lambda n, kw: {'whole_edit': 1.0})
        orig = SV.Dispatcher.measure

        def no_log(disp, msg):
            out = orig(disp, msg)
            out.pop('log', None)
            return out
        SV.Dispatcher.measure = no_log
        try:
            t = self.refused(c, 'measure.light', {'image': 'r1'})
        finally:
            SV.Dispatcher.measure = orig
        self.assertIn('(a malformed result; ref', t)
        self.assertIn('without a log', c.details.items[-1]['detail'])
        self.assertEqual(c.priv_log, [])
        c.measure('measure.light', {'image': 'r1'}, self.server)
        self.assertEqual(c.priv_log[-1]['log'], {'whole_edit': 1.0})

    def test_body_exception_is_a_defect_without_traceback(self):
        def boom(n, kw):
            if n == 'measure.light':
                raise KeyError(C.FAKE_HOME)
            return C.stub_value(n)
        c, d = self.client(value_fn=boom)
        t = self.refused(c, 'measure.light', {'image': 'r1'})
        self.assertIn('(a malformed result; ref', t)
        self.assertNotIn('secret', t)
        self.assertIn('KeyError', c.details.items[-1]['detail'])
        out = c.measure('measure.skin_colour', {'image': 'r1', 'region': 'cheeks'}, self.server)   # still up
        self.assertEqual(out['kind'], 'colour')

    def test_body_refusal_reaches_agent_clean(self):
        def no_face(n, kw):
            raise SV._Refuse(rules.clean_text('measure.light: no face found in r1'))
        c, d = self.client(value_fn=no_face)
        self.assertEqual(self.refused(c, 'measure.light', {'image': 'r1'}), 'measure.light: no face found in r1')

    def test_stars_at_p1_refused(self):
        c, d = self.client(value_fn=lambda n, kw: dict(C.stub_value(n), nose_length={'reading_mm': 1.6, 'star': True,
                                                                                   'verdict': None}))
        t = self.refused(c, 'measure.compare_edit', {'image_a': 'r1', 'image_b': 'r2'})
        self.assertIn('(a rule check failed; ref', t)
        self.assertIn('S15', c.details.items[-1]['detail'])

    def test_client_rechecks_reply(self):
        """A service that returns a value its own check would refuse (a stale or broken peer) is refused here."""
        c, d = self.client()
        orig = SV.Dispatcher.measure

        def bad(disp, msg):
            out = orig(disp, msg)
            out['value'] = dict(out['value'], extra=2.0)
            return out
        SV.Dispatcher.measure = bad
        try:
            t = self.refused(c, 'measure.light', {'image': 'r1'})
        finally:
            SV.Dispatcher.measure = orig
        self.assertIn('(a malformed result; ref', t)

    def test_wrong_kind_refused(self):
        c, d = self.client()
        orig = SV.Dispatcher.measure

        def bad(disp, msg):
            return dict(orig(disp, msg), kind='other')
        SV.Dispatcher.measure = bad
        try:
            self.assertIn('(a malformed result; ref', self.refused(c, 'measure.light', {'image': 'r1'}))
        finally:
            SV.Dispatcher.measure = orig


class Guard(Base):
    """Review round 2, SHOULD B: the service's run-time S41 check after every measure (served, refused or a defect)
    and at close. No face-ID module is loaded: a mapped library is simulated through service._maps_text."""

    MAPPED = '7f00-7f01 r-xp 0 00:00 0 /x/site-packages/' + 'onnx' + 'runtime/capi/lib.so\n'

    def setUp(self):
        super().setUp()
        self.orig_maps = SV._maps_text

    def tearDown(self):
        SV._maps_text = self.orig_maps

    def poison(self):
        SV._maps_text = lambda: self.MAPPED

    def test_guard_clean_in_tests(self):
        self.assertIsNone(SV.guard_problem())

    @needs_frozen
    def test_served_measure_then_mapped_library(self):
        c, d = self.client()
        c.measure('measure.light', {'image': 'r1'}, self.server)
        self.poison()
        t = self.refused(c, 'measure.light', {'image': 'r1'})
        self.assertIn('(the service stopped; ref', t)
        self.assertEqual([f['kind'] for f in c.infra_faults], ['measure_service'])
        self.assertIn('mapped', c.details.items[-1]['detail'])
        self.assertEqual(len(c.priv_log), 1)
        self.assertIn('(the service is not available; ref', self.refused(c, 'measure.light', {'image': 'r1'}))

    @needs_frozen
    def test_refused_and_defect_measures_are_guarded_too(self):
        def no_face(n, kw):
            if n == 'measure.light':
                raise SV._Refuse(rules.clean_text('measure.light: no face found in r1'))
            return C.stub_value(n)

        def nan(n, kw):
            return C.stub_value(n, key_az_deg=float('nan')) if n == 'measure.light' else C.stub_value(n)
        for value_fn in (no_face, nan):
            SV._maps_text = self.orig_maps
            c, d = self.client(value_fn=value_fn)
            c.measure('measure.skin_colour', {'image': 'r1', 'region': 'cheeks'}, self.server)
            self.poison()
            self.assertIn('(the service stopped; ref', self.refused(c, 'measure.light', {'image': 'r1'}))
            self.assertEqual(len(c.infra_faults), 1)

    @needs_frozen
    def test_import_block_removed(self):
        c, d = self.client()
        c.measure('measure.light', {'image': 'r1'}, self.server)
        import sys as _sys
        removed = [f for f in _sys.meta_path if type(f).__name__ == '_Deny']
        self.assertTrue(removed)
        try:
            for f in removed:
                _sys.meta_path.remove(f)
            self.assertIn('(the service stopped; ref', self.refused(c, 'measure.light', {'image': 'r1'}))
        finally:
            for f in reversed(removed):
                _sys.meta_path.insert(0, f)
        self.assertIsNone(SV.guard_problem())
        self.assertIn('import block', c.details.items[-1]['detail'])

    @needs_frozen
    def test_guard_at_close_is_an_infra_fault(self):
        c, d = self.client()
        c.measure('measure.light', {'image': 'r1'}, self.server)
        self.poison()
        c.close()
        self.assertEqual([f['kind'] for f in c.infra_faults], ['measure_service'])
        self.assertIsNotNone(c.down)
        c2, d2 = self.client()
        SV._maps_text = self.orig_maps
        c2.measure('measure.light', {'image': 'r1'}, self.server)
        c2.close()
        self.assertEqual(c2.infra_faults, [])

    @needs_frozen
    def test_hello_reports_the_guard(self):
        self.poison()
        c, d = self.client()
        t = self.refused(c, 'measure.light', {'image': 'r1'})
        self.assertIn('(the service is not available; ref', t)
        self.assertIn('face-ID block', c.details.items[-1]['detail'])


class Down(Base):
    @needs_frozen
    def test_crash_marks_down_no_restart(self):
        starts = []
        d = SV.Dispatcher(specs=self.specs, bodies=C.stub_bodies(self.specs))

        class Dies(MC.LocalTransport):
            def call(self, msg, timeout=None):
                if msg.get('op') == 'measure':
                    raise MC.TransportError('EOFError: peer closed')
                return super().call(msg, timeout)

        def starter():
            starts.append(1)
            return Dies(d)
        faults = []
        c = MC.MeasureClient(starter=starter, specs=self.specs, refused=S.Refused, infra_faults=faults)
        t = self.refused(c, 'measure.light', {'image': 'r1'})
        self.assertIn('(the service stopped; ref', t)
        self.assertEqual(len(faults), 1)
        self.assertEqual(faults[0]['kind'], 'measure_service')
        t2 = self.refused(c, 'measure.skin_colour', {'image': 'r1', 'region': 'cheeks'})
        self.assertIn('(the service is not available; ref', t2)
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(faults), 1)

    def test_start_failure_marks_down(self):
        def starter():
            raise MC.TransportError('did not start', 'the service is not available')
        faults = []
        c = MC.MeasureClient(starter=starter, specs=self.specs, refused=S.Refused, infra_faults=faults)
        self.assertIn('(the service is not available; ref', self.refused(c, 'measure.light', {'image': 'r1'}))
        self.assertIn('(the service is not available; ref', self.refused(c, 'measure.light', {'image': 'r1'}))
        self.assertEqual(len(faults), 1)

    @needs_frozen
    def test_out_of_step_reply_marks_down(self):
        d = SV.Dispatcher(specs=self.specs, bodies=C.stub_bodies(self.specs))

        class Skew(MC.LocalTransport):
            def call(self, msg, timeout=None):
                rep = super().call(msg, timeout)
                if msg.get('op') == 'measure':
                    rep['id'] = 999
                return rep
        c = MC.MeasureClient(starter=lambda: Skew(d), specs=self.specs, refused=S.Refused)
        self.assertIn('(the service stopped; ref', self.refused(c, 'measure.light', {'image': 'r1'}))
        self.assertIsNotNone(c.down)

    def test_hello_mismatch_marks_down(self):
        for field, val in (('specs_digest', 'f' * 64), ('pins_ok', False), ('face_id_blocked', False),
                           ('service', 'old')):
            d = SV.Dispatcher(specs=self.specs, bodies=C.stub_bodies(self.specs))
            orig = d.hello
            d.hello = (lambda f=field, v=val, o=orig: dict(o(), **{f: v}))
            c = MC.MeasureClient(starter=lambda dd=d: MC.LocalTransport(dd), specs=self.specs, refused=S.Refused)
            self.assertIn('(the service is not available; ref', self.refused(c, 'measure.light', {'image': 'r1'}),
                          field)
            self.assertIn('hello', c.details.items[-1]['detail'])

    def test_spec_table_differs_from_service(self):
        other = copy.deepcopy(self.specs)
        other['measure.light']['tiers'] = ('P2',)
        d = SV.Dispatcher(specs=other, bodies=C.stub_bodies(other))
        c = MC.MeasureClient(starter=lambda: MC.LocalTransport(d), specs=self.specs, refused=S.Refused)
        self.assertIn('(the service is not available; ref', self.refused(c, 'measure.light', {'image': 'r1'}))


class CutD(Base):
    """The 18 Nov fallback: only compare_shape, compare_colour, skin_colour, light and pose built."""

    @needs_frozen
    def test_cut_d_registry(self):
        specs = C.stub_specs(built=C.CUT_D)
        self.assertEqual(registry.spec_problems(specs), [])
        self.assertEqual(registry.built(specs), sorted(C.CUT_D))
        bodies = C.stub_bodies(specs)
        self.assertEqual(registry.bind_problems(bodies, specs), [])
        self.specs = specs
        c, d = self.client()
        self.assertEqual(c.measure('measure.light', {'image': 'r1'}, self.server)['kind'], 'light')
        self.assertEqual(c.measure('measure.camera_pose', {'image': 'r1'}, self.server)['kind'], 'pose')
        self.assertEqual(c.measure('measure.skin_colour', {'image': 'r1', 'region': 'cheeks'}, self.server)['kind'],
                         'colour')
        self.assertEqual(c.measure('measure.compare_colour', {'ref': 'ref1', 'render': 'r1', 'region': 'cheeks'},
                                   self.server)['kind'], 'colour')
        self.assertEqual(c.measure('measure.compare_shape', {'refs': ['ref1'], 'renders': ['r1']},
                                   self.server)['kind'], 'shape')
        for n in ('measure.compare_edit', 'measure.expression', 'measure.skin_detail', 'measure.segment'):
            kw = {'image_a': 'r1', 'image_b': 'r2'} if n == 'measure.compare_edit' else {'image': 'r1'}
            self.assertEqual(self.refused(c, n, kw), registry.NOT_BUILT.format(name=n))
        self.assertEqual(c.hello['built'], sorted(C.CUT_D))

    def test_bind_problems(self):
        specs = C.stub_specs(built=C.CUT_D)
        bodies = C.stub_bodies(specs)
        del bodies['measure.light']
        self.assertEqual(registry.bind_problems(bodies, specs), ['measure.light: built but no body'])
        bodies = C.stub_bodies(specs)
        bodies['measure.segment'] = lambda ctx: {}
        self.assertEqual(registry.bind_problems(bodies, specs), ['measure.segment: a body without a built spec'])


class Specs(unittest.TestCase):
    def test_table_covers_api_json(self):
        import json
        api = json.load(open(os.path.join(C.ROOT, 'design', 'primitives', 'api.json')))
        names = {m['name']: m for m in api['measures']}
        self.assertEqual(set(names), set(registry.SPECS))
        for n, m in names.items():
            sp = registry.spec(n)
            api_args = [a['name'] for a in m['args']]
            self.assertEqual(sorted(list(sp['images']) + list(sp['args'])), sorted(api_args), n)

    def test_r3a_statuses(self):
        st = {n: registry.spec(n)['status'] for n in registry.SPECS}
        self.assertEqual({n for n, s in st.items() if s == 'refused_r3a'},
                         {'measure.iris_colour', 'measure.brows'})          # fit.4: measure.hair is served
        self.assertEqual(registry.built(), ['measure.camera_pose', 'measure.compare_colour', 'measure.compare_shape',
                                            'measure.face_fit', 'measure.face_points', 'measure.hair', 'measure.light',
                                            'measure.skin_colour'])
        self.assertEqual(registry.MEASURE_MODULES, ('measure.shape_body', 'measure.colour_body', 'measure.light',
                                                    'measure.pose', 'measure.readout', 'measure.face_fit_body',
                                                    'measure.hair_read_body'))
        self.assertEqual(registry.spec_problems(), [])

    def test_built_specs_type_every_key(self):
        """Review MUST 1: a built spec whose types miss a key (flat or any row) does not pass spec_problems, so
        neither side starts; the service's own start check refuses it too."""
        for n in ('measure.light', 'measure.compare_edit', 'measure.compare_shape'):
            specs = C.stub_specs()
            self.assertEqual(registry.spec_problems(specs), [], n)
            t = specs[n]['types']
            t.pop(sorted(t)[0])
            self.assertTrue([p for p in registry.spec_problems(specs) if 'untyped' in p], n)
            specs[n]['types'] = {}
            self.assertTrue(registry.spec_problems(specs), n)
        specs = C.stub_specs()
        specs['measure.light']['types'] = dict(specs['measure.light']['types'], key_az_deg='number')
        self.assertTrue(registry.spec_problems(specs))
        specs = copy.deepcopy(registry.SPECS)
        specs['measure.light'].update(status='built', layout='flat', keys=('a', 'b'), types={'a': 'num'})
        with self.assertRaises(ValueError):                          # the authority side
            MC.MeasureClient(starter=None, specs=specs)
        saved = (registry.SPECS, SV.pins.problems, SV.pins.asset_problems, SV.M.block_face_id)
        registry.SPECS = specs                                       # the service side (its start checks)
        SV.pins.problems, SV.pins.asset_problems = (lambda *a: []), (lambda *a: [])
        SV.M.block_face_id = lambda: None
        try:
            with self.assertRaises(SV.StartRefused) as cm:
                SV.prepare(modules=())
            self.assertIn('spec table', str(cm.exception))
            self.assertIn('untyped', str(cm.exception))
        finally:
            registry.SPECS, SV.pins.problems, SV.pins.asset_problems, SV.M.block_face_id = saved

    def test_spec_problems_catch(self):
        for patch in ({'status': 'done'}, {'tiers': ('P3',)}, {'shot_match': 'any'}, {'post': ('x',)},
                      {'match_groups': ('colour',)}, {'status': 'built'}, {'status': 'built', 'layout': 'flat'},
                      {'status': 'built', 'layout': 'rows', 'keys': ('a',)},
                      {'status': 'built', 'layout': 'flat', 'keys': ('a',), 'noise': 'repeat_sd_v1'}):
            specs = copy.deepcopy(registry.SPECS)
            specs['measure.expression'].update(patch)                  # a pending row (P14-lite)
            self.assertTrue(registry.spec_problems(specs), patch)
        specs = copy.deepcopy(registry.SPECS)
        specs['measure.compare_edit']['match_groups'] = ()
        self.assertTrue(registry.spec_problems(specs))

    def test_digest_moves_with_table(self):
        a = registry.specs_digest()
        specs = copy.deepcopy(registry.SPECS)
        specs['measure.light']['tiers'] = ('P2',)
        self.assertNotEqual(registry.specs_digest(specs), a)
        orig = copy.deepcopy(rules.SHOT_TABLE)
        try:
            rules.SHOT_TABLE['shot_m0_v1']['varies'] = rules.SHOT_TABLE['shot_m0_v1']['varies'] + ('ev',)
            self.assertNotEqual(registry.specs_digest(), a)
        finally:
            rules.SHOT_TABLE.clear()
            rules.SHOT_TABLE.update(orig)
        self.assertEqual(registry.specs_digest(), a)


class Dispatcher(unittest.TestCase):
    def test_request_shape_fails_closed(self):
        specs = C.stub_specs()
        d = SV.Dispatcher(specs=specs, bodies=C.stub_bodies(specs))
        p = C.write_png('disp.png')
        good = C.img('r1', path=p, sha=hashlib.sha256(open(p, 'rb').read()).hexdigest())
        base = {'op': 'measure', 'id': 1, 'name': 'measure.light', 'args': {}, 'images': {'image': [good]},
                'trusted': {}}
        self.assertIn('ok', d.handle(base))
        for patch in ({'name': 'measure.nope'}, {'images': {}}, {'images': {'image': []}},
                      {'images': {'image': [good, good]}}, {'images': {'image': [dict(good, kind='zoom')]}},
                      {'images': {'image': [dict(good, sha256='0' * 64)]}},
                      {'images': {'image': [dict(good, path=C.inside(os.path.join(C.TMP(), 'x.png')))]}},
                      {'args': {'region': 'cheeks'}}, {'trusted': {'x': 1}}, {'op': 'shell'}):
            rep = d.handle(dict(base, **patch))
            self.assertTrue(rep.get('defect') or rep.get('refused'), patch)
            self.assertNotIn('ok', rep)

    def test_service_requires_render_size(self):
        """Review NIT d, service side: a render without a valid size is refused before any read."""
        specs = C.stub_specs()
        d = SV.Dispatcher(specs=specs, bodies=C.stub_bodies(specs))
        p = C.write_png('disp_size.png')
        good = C.img('r1', path=p, sha=hashlib.sha256(open(p, 'rb').read()).hexdigest())
        base = {'op': 'measure', 'id': 1, 'name': 'measure.light', 'args': {}, 'trusted': {}}
        self.assertIn('ok', d.handle(dict(base, images={'image': [good]})))
        for bad in (None, [8], [8, True], [0, 6]):
            rep = d.handle(dict(base, images={'image': [dict(good, size=bad)]}))
            self.assertEqual((rep.get('error'), rep.get('defect')), ('a missing input', True), bad)

    def test_service_runs_the_rules_itself(self):
        """The service re-checks tiers and S57 whatever a client sent (a client that skipped its own pre-check)."""
        specs = C.stub_specs()
        seen = []
        d = SV.Dispatcher(specs=specs, bodies=C.stub_bodies(specs, seen=seen))
        p = C.write_png('svc_rules.png')
        sha = hashlib.sha256(open(p, 'rb').read()).hexdigest()
        ref = C.img('ref1', kind='reference', path=p, sha=sha)
        ren = C.img('r1', path=p, sha=sha, shot=C.shot_m0(ev=2.5))
        rep = d.handle({'op': 'measure', 'id': 1, 'name': 'measure.compare_colour', 'args': {'region': 'cheeks'},
                        'images': {'ref': [ref], 'render': [ren]}, 'trusted': {}})
        self.assertTrue(rep.get('refused'), rep)
        self.assertIn('differ in ev', rep['error'])
        p0 = C.img('r2', tier='P0', path=p, sha=sha, shot=C.shot_m0(tier='P0'))
        rep = d.handle({'op': 'measure', 'id': 2, 'name': 'measure.skin_colour', 'args': {'region': 'cheeks'},
                        'images': {'image': [p0]}, 'trusted': {}})
        self.assertTrue(rep.get('refused'), rep)
        self.assertEqual(seen, [])

    def test_symlink_refused(self):
        specs = C.stub_specs()
        d = SV.Dispatcher(specs=specs, bodies=C.stub_bodies(specs))
        p = C.write_png('link_target.png')
        link = C.inside(os.path.join(C.TMP(), 'link.png'))
        if not os.path.lexists(link):
            os.symlink(p, link)
        g = C.img('r1', path=link, sha=hashlib.sha256(open(p, 'rb').read()).hexdigest())
        rep = d.handle({'op': 'measure', 'id': 1, 'name': 'measure.light', 'args': {}, 'images': {'image': [g]},
                        'trusted': {}})
        self.assertEqual(rep.get('error'), 'an input could not be read')


if __name__ == '__main__':
    unittest.main()
