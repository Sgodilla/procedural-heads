"""P12, M2 exit 4: measures through the authority. The real proto Server and a BlenderBackend (no worker, a stub face:
no MetaHuman data) with the measure client attached as the backend patch attaches it (backend_measure.patch: a lazy
MeasureClient on the backend's details and infra_faults); the service is in process (LocalTransport, stub bodies).
Calls go in through server.handle, as an agent's do. Plain Python.

    python -I -B scene_server/tests/m2_authority_test.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_common as C  # noqa: E402
import backend as B  # noqa: E402
import server as S  # noqa: E402
if C.ROOT not in sys.path:
    sys.path.append(C.ROOT)                # testneeds, when the file is run directly
from testneeds import needs_file  # noqa: E402

# The service's hello reports whether WP3's frozen measure files are intact (measure/pins.py), and the client will
# not use a service whose files are not. Two of them are the shape calibration table, which is not shipped, so every
# test here that gets a measure served needs it, even with the stub bodies.
CALIBRATION = ('scene_server/measure/data/shape_calibration_v1.json',
               'scene_server/measure/data/shape_calibration_v1.json.sha256')
needs_frozen = needs_file(CALIBRATION, 'the shape calibration table (fitted on MetaHuman renders)')

MC, SV, rules, registry = C.MC, C.SV, C.rules, C.registry
BUILT = C.CUT_D + ('measure.compare_edit',)


class StubFace:
    """No face data: these tests never move the face."""
    placed_mix = unplaced_mix = v1_starts = False

    def presets(self):
        raise OSError('no face data in this test')


PATCHED = 'measures' in B.BlenderBackend.__init__.__code__.co_names       # backend_measure.patch applied


class Backend(B.BlenderBackend):
    """Before the patch is applied: the patch's measure() and close(), verbatim in effect. After: the class itself."""
    if not PATCHED:
        def measure(self, name, kw, server):
            if getattr(self, 'measures', None) is None:
                self.measures = MC.MeasureClient(details=self.details, infra_faults=self.infra_faults, backend=self)
            return self.measures.measure(name, kw, server)

        def close(self):
            try:
                m = getattr(self, 'measures', None)
                if m is not None:
                    m.close()
            finally:
                super().close()


class Authority(unittest.TestCase):
    def setUp(self):
        tag = self.id().rsplit('.', 1)[-1]
        self.files = {k: C.write_png(f'{tag}_{k}.png', colour=c)
                      for k, c in (('ref1', (90, 70, 50)), ('r1', (100, 80, 60)), ('r2', (110, 85, 65)))}
        self.specs = C.stub_specs(built=BUILT)
        self.seen = []
        self.backend = Backend(worker=None, face=StubFace(),
                               refs=[{'image_id': 'ref1', 'view': 'front', 'size': [8, 6], 'file': self.files['ref1'],
                                      'shot': C.shot_m0()}],
                               template={'kind': 'topo', 'face': 'x', 'id': 'topo:x'})
        self.server = S.Server(self.backend, budget=24)
        self.backend.bind(self.server)
        self.assertTrue(self.server.real)
        self.dispatcher = SV.Dispatcher(specs=self.specs, bodies=C.stub_bodies(self.specs, seen=self.seen,
                                                                              value_fn=self.value))
        self.backend.measures = MC.MeasureClient(starter=lambda: MC.LocalTransport(self.dispatcher), specs=self.specs,
                                                 details=self.backend.details,
                                                 infra_faults=self.backend.infra_faults, backend=self.backend)
        self.values = {}
        self.add('r1', 'P1')
        self.add('r2', 'P1')
        self.tok = self.server.attach('control')
        self.server.begin('cell', client=self.tok)

    def tearDown(self):
        self.backend.close()

    def value(self, name, kw):
        return self.values.get(name) or C.stub_value(name)

    def add(self, iid, tier, path=None, **shot_over):
        self.server.images[iid] = {'image_id': iid, 'kind': 'render', 'tier': tier, 'view': 'front',
                                   'version': self.server.version, 'size': [8, 6],
                                   'file': path or self.files.get(iid) or self.files['r1'],
                                   'shot': C.shot_m0(tier=tier, **shot_over), 'state': None}

    def call(self, name, **kw):
        return self.server.handle(name, kw, client=self.tok)

    def error(self, name, **kw):
        rep = self.call(name, **kw)
        self.assertIn('error', rep, rep)
        self.assertNotIn('ok', rep)
        return rep['error']

    @needs_frozen
    def test_served_measure_text_has_keys(self):
        rep = self.call('measure.light', image='r1')
        self.assertIn('ok', rep, rep)
        self.assertEqual(rep['ok']['kind'], 'light')
        self.assertEqual(rep['ok']['value'], C.stub_value('measure.light'))
        for k in C.STUB_KEYS['measure.light']:
            self.assertIn(f'{k}=', rep['ok']['text'])
        self.assertEqual(len(self.backend.measures.priv_log), 1)
        self.assertEqual(self.server.tx['n_measures'], 1)

    @needs_frozen
    def test_p0_refused_through_authority(self):
        """S14/S15: P0 refused for compare_edit (proto's P0_REFUSED leaves it out: P12 adds it), and for the colour
        measures and compare_shape (both layers)."""
        self.add('r3', 'P0')
        self.add('r4', 'P0')
        t = self.error('measure.compare_edit', image_a='r3', image_b='r4')
        self.assertIn('P0 clay render', t)
        self.assertNotIn('measure.compare_edit', S.P0_REFUSED)
        self.assertIn('P0 clay render', self.error('measure.skin_colour', image='r3', region='cheeks'))
        self.assertIn('P0 clay render', self.error('measure.compare_shape', refs=['ref1'], renders=['r3']))
        self.assertEqual(self.seen, [])
        rep = self.call('measure.light', image='r3')          # light takes P0 (api.json)
        self.assertIn('ok', rep, rep)

    def test_records_that_differ_refused(self):
        """S57 through the authority: groups named, never values; proto's own compare_edit shot check passes (same
        shot_key, camera, light, ev), P12's light group catches the env hash."""
        self.add('r5', 'P1', hdri_md5='SECRET_MD5_A')
        self.add('r6', 'P1', hdri_md5='SECRET_MD5_B')
        t = self.error('measure.compare_edit', image_a='r5', image_b='r6')
        self.assertIn('differ in light', t)
        self.assertNotIn('SECRET', t)
        self.add('r7', 'P1', ev=-2.0)
        t = self.error('measure.compare_shape', refs=['ref1'], renders=['r7'])
        self.assertIn('differ in ev', t)
        self.assertIn('match:ref1', t)
        t = self.error('measure.compare_colour', ref='ref1', render='r7', region='cheeks')
        self.assertIn('differ in ev', t)
        self.assertEqual(self.seen, [])
        self.assertEqual(self.server.tx['n_measures'], 0)    # a refused call changes nothing (rollback)

    @needs_frozen
    def test_no_unedited_stars_at_p1(self):
        self.values['measure.compare_edit'] = dict(C.stub_value('measure.compare_edit'),
                                                   nose_length={'reading_mm': 1.4, 'star': True, 'verdict': None})
        t = self.error('measure.compare_edit', image_a='r1', image_b='r2')
        self.assertIn('(a rule check failed; ref d', t)
        self.assertEqual(self.backend.measures.priv_log, [])
        self.add('r8', 'P2')
        self.add('r9', 'P2')
        rep = self.call('measure.compare_edit', image_a='r8', image_b='r9')
        self.assertIn('ok', rep, rep)
        self.assertIn('nose_length', rep['ok']['text'])

    @needs_frozen
    def test_reading_only_through_authority(self):
        self.values['measure.compare_edit'] = dict(C.stub_value('measure.compare_edit'),
                                                   jaw_width={'reading_mm': 2.0, 'star': False, 'verdict': 'seen'})
        self.assertIn('(a rule check failed; ref', self.error('measure.compare_edit', image_a='r1', image_b='r2'))

    def test_not_built_and_refused_r3a(self):
        for n, kw in (('measure.hair', {'image': 'r1'}), ('measure.iris_colour', {'image': 'r1'}),
                      ('measure.brows', {'image': 'r1'}), ('measure.segment', {'image': 'r1'})):
            self.assertEqual(self.error(n, **kw), registry.NOT_BUILT.format(name=n))

    @needs_frozen
    def test_defect_lands_in_details_and_agent_text_is_fixed(self):
        self.values['measure.light'] = dict(C.stub_value('measure.light'), key_az_deg=float('nan'))
        t = self.error('measure.light', image='r1')
        self.assertRegex(t, r'^measure\.light: the measure service could not measure this \(a non-finite result; '
                            r'ref d\d+\); nothing was measured$')
        d = self.backend.details.items[-1]
        self.assertEqual(d['where'], 'measure:measure.light')

    @needs_frozen
    def test_records_without_p3_env_fields(self):
        """Backend order 16 Nov ~13:50 (P12 before P3): two renders whose shot_m1_v1 records lack P3's s4.6 env fields.
        A comparison is a defect (a missing input), never compared on a partial light group, never sent to the
        service and not an infra fault; a single-image measure on such a render is served."""
        for iid in ('r3', 'r4'):
            self.server.images[iid] = dict(self.server.images['r1'], image_id=iid, shot=C.shot_m1_no_p3())
        t = self.error('measure.compare_edit', image_a='r3', image_b='r4')
        self.assertRegex(t, r'^measure\.compare_edit: the measure service could not measure this \(a missing input; '
                            r'ref d\d+\); nothing was measured$')
        d = self.backend.details.items[-1]
        self.assertEqual(d['where'], 'measure:measure.compare_edit')
        self.assertIn('record lacks light fields', d['detail'])
        self.assertEqual(self.seen, [])
        self.assertEqual(self.backend.infra_faults, [])
        self.assertIsNone(self.backend.measures.transport)                # the service was never started
        rep = self.call('measure.light', image='r3')
        self.assertIn('ok', rep, rep)
        self.assertEqual([s[0] for s in self.seen], ['measure.light'])

    @needs_frozen
    def test_crash_is_an_infra_fault_on_the_backend(self):
        def boom(msg, timeout=None):
            raise MC.TransportError('EOFError', 'the service stopped')
        self.call('measure.light', image='r1')
        self.backend.measures.transport.call = boom
        t = self.error('measure.light', image='r1')
        self.assertIn('the service stopped', t)
        self.assertEqual([f['kind'] for f in self.backend.infra_faults], ['measure_service'])
        self.assertIn('the service is not available', self.error('measure.skin_colour', image='r1', region='cheeks'))

    def test_zoom_refused(self):
        rep = self.server.handle('zoom', {'image': 'r1', 'part': S.PARTS[0]}, client=self.tok)
        self.assertIn('ok', rep, rep)
        zid = rep['ok']['image_id']
        self.assertIn('is a zoom', self.error('measure.light', image=zid))

    def test_stale_render_refused_by_proto(self):
        self.server.images['r1']['version'] = 999
        self.assertIn('error', self.call('measure.light', image='r1'))
        self.assertEqual(self.seen, [])

    @needs_frozen
    def test_priv_log_for_the_runner(self):
        """P24a's priv_source reads client.priv_entries(backend): accepted measures with their ctx.log, JSON-safe."""
        import json
        self.assertEqual(MC.priv_entries(Backend(worker=None, face=StubFace())), [])
        self.dispatcher.bodies['measure.light'] = lambda ctx, **kw: (ctx.log('probe_sd', 0.25),
                                                                     C.stub_value('measure.light'))[1]
        self.call('measure.light', image='r1')
        self.error('measure.light', image='nope')
        got = MC.priv_entries(self.backend)
        self.assertEqual(len(got), 1)
        self.assertEqual((got[0]['name'], got[0]['images'], got[0]['log'], got[0]['tx']),
                         ('measure.light', {'image': ['r1']}, {'probe_sd': 0.25}, 'cell'))
        json.dumps(got, allow_nan=False)
        got[0]['log']['probe_sd'] = 9.0                          # a copy: the client's log is unchanged
        self.assertEqual(self.backend.measures.priv_log[0]['log']['probe_sd'], 0.25)

    @needs_frozen
    def test_close_closes_client(self):
        self.call('measure.light', image='r1')
        self.assertIsNotNone(self.backend.measures.transport)
        self.backend.close()
        self.assertIsNone(self.backend.measures.transport)

    def test_worker_closed_even_if_measure_close_raises(self):
        """Review SHOULD 6 (the backend patch's try/finally): a failing measure close still closes the worker."""
        class Worker:
            closed = 0

            def close(self):
                Worker.closed += 1

        class BadMeasures:
            def close(self):
                raise RuntimeError('the measure service did not stop')
        b = Backend(worker=None, face=StubFace())
        b.worker, b.measures = Worker(), BadMeasures()
        with self.assertRaises(RuntimeError):
            b.close()
        self.assertEqual(Worker.closed, 1)


class SelfTestFace(StubFace):
    """self_test's face checks fail closed on a stub (each adds an OSError line); only its measure lines are read."""
    class libs:
        @staticmethod
        def library(name):
            raise OSError('no face data in this test')

        @staticmethod
        def root(name):
            raise OSError('no face data in this test')

        @staticmethod
        def fit_prior(name):
            raise OSError('no face data in this test')

    def start_ref(self):
        raise OSError('no face data in this test')

    def start_pool(self, ref):
        raise OSError('no face data in this test')


class SelfTest(unittest.TestCase):
    @needs_frozen                          # self_test lists a pinned measure file that is missing
    def test_self_test_reports_a_broken_measure_pin(self):
        """The backend's self_test carries measure/client.pin_problems (WP3's frozen files at their pins): an
        intact tree gives no measure line; one frozen file off its pin gives that file's line, so Episode refuses to
        start (P13's X1 mutant of the backend turn)."""
        from unittest import mock
        from measure import pins
        b = Backend(worker=None, face=SelfTestFace(), template={'kind': 'topo', 'face': 'x', 'id': 'topo:x'})
        try:
            self.assertEqual([x for x in b.self_test() if x.startswith('measure: ')], [])
            names = sorted(pins.FROZEN_FILES)
            for rel in (names[0], names[-1]):                 # review NIT: the first and the last file, each alone
                with mock.patch.dict(pins.FROZEN_FILES, {rel: '0' * 64}):
                    got = [x for x in b.self_test() if x.startswith('measure: ')]
                self.assertEqual(len(got), 1, got)
                self.assertTrue(got[0].startswith(f'measure: {rel}: '), got[0])
                self.assertIn('is not the pinned 000000000000', got[0])
                for other in names:
                    if other != rel:
                        self.assertNotIn(other, got[0])
        finally:
            b.close()


MARKS_STR = ('H_LEAKMARK_REF', 'LEAKSPEC_X', 'LEAKLABEL_Y', 'SHOTKEY_LEAK_X', 'LIBLEAK_Q', 'SRCLEAK_W',
             'KELVIN_4321K', 'EVMETER_SPOT9', 'SLOTPRESET_Z')
MARKS_NUM = ('123.456', '7.891', '4321.5', '-1.2345', '0.0731', '7.25', '1.375')
# P4's record (p4_camera worker.py: 'slots': dict(cs)) carries the camera slots, which hold the white balance and
# the EV offset (prim/camera.py: kelvin, tint_offset, ev): review MUST 2
P4_SLOTS = {'yaw_deg': 0.0, 'pitch_deg': 0.0, 'kelvin': 4321.5, 'tint_offset': 7.25, 'ev': 1.375}
TOKEN_RE = r'h:[0-9a-f]{8}'


def leak_shot(**over):
    """A reference's shot_m1_v1 record with marker values in its light and ev groups."""
    kw = dict(hdri_id='H_LEAKMARK_REF', env_spec={'kind': 'hdri', 'name': 'LEAKSPEC_X'},
              stats_label='LEAKLABEL_Y', rotation_deg=123.456, strength=7.891, kelvin_applied=4321.5,
              wb={'kelvin_applied': 4321.5, 'label': 'KELVIN_4321K'}, ev=-1.2345,
              ev_meter={'L': 0.0731, 'method': 'EVMETER_SPOT9'}, ev_offset=1.375,
              slots=dict(P4_SLOTS, preset='SLOTPRESET_Z'), shot_key='SHOTKEY_LEAK_X',
              face={'library': 'LIBLEAK_Q', 'source': 'SRCLEAK_W', 'start': 3},
              # P4's ordinary words in varies leaves (worker.py bust_edge, backend h3, mode): tokens, not scanned
              bust_edge={'mesh': 'current', 'would_clamp': False, 'clamp_target': None},
              h3={'band_source': 'registration', 'zone': 'margin'}, mode='rebuild')
    kw.update(over)
    return C.shot_m1('hdri', **kw)


class NoLeak(unittest.TestCase):
    """Ruling 16 Nov ~10:00: no value of a reference's or a match render's light or ev group reaches the agent, in any
    reply or text; the service's bodies never see one (they get keyed tokens)."""

    def setUp(self):
        tag = self.id().rsplit('.', 1)[-1]
        self.files = {k: C.write_png(f'{tag}_{k}.png', colour=c)
                      for k, c in (('ref1', (90, 70, 50)), ('r1', (100, 80, 60)), ('r2', (110, 85, 65)))}
        self.specs = C.stub_specs(built=BUILT)
        self.specs['measure.light'].update(keys=C.STUB_KEYS['measure.light'] + ('note',),
                                           types=dict(self.specs['measure.light']['types'], note='str'))
        self.seen, self.mode = [], 'plain'
        self.backend = Backend(worker=None, face=StubFace(),
                               refs=[{'image_id': 'ref1', 'view': 'front', 'size': [8, 6], 'file': self.files['ref1'],
                                      'shot': leak_shot()}],
                               template={'kind': 'topo', 'face': 'x', 'id': 'topo:x'})
        self.server = S.Server(self.backend, budget=24)
        self.backend.bind(self.server)
        self.dispatcher = SV.Dispatcher(specs=self.specs, bodies=C.stub_bodies(self.specs, seen=self.seen,
                                                                              value_fn=self.value))
        self.backend.measures = MC.MeasureClient(starter=lambda: MC.LocalTransport(self.dispatcher), specs=self.specs,
                                                 details=self.backend.details,
                                                 infra_faults=self.backend.infra_faults, backend=self.backend)
        v = self.server.version
        self.server.images['r1'] = {'image_id': 'r1', 'kind': 'render', 'tier': 'P2', 'view': 'match:ref1',
                                    'version': v, 'size': [8, 6], 'file': self.files['r1'], 'state': None,
                                    'shot': leak_shot(view='match:ref1', ref_id='ref1', matched=True, metered=False,
                                                      tier='P2', res=[768, 1024])}
        self.server.images['r2'] = {'image_id': 'r2', 'kind': 'render', 'tier': 'P1', 'view': 'front', 'version': v,
                                    'size': [8, 6], 'file': self.files['r2'], 'state': None,
                                    'shot': C.shot_m1('hdri')}
        self.tok = self.server.attach('control')
        self.server.begin('cell', client=self.tok)
        self.texts = []

    def tearDown(self):
        self.backend.close()

    def value(self, name, kw):
        v = C.stub_value(name)
        if name == 'measure.light':
            shot = kw['image'].shot
            seen = [x for x in C.rules._strings(shot) if x.startswith('h:')]
            v['note'] = 'seen' if self.mode == 'plain' else seen[0]
            if self.mode == 'refuse':
                raise SV._Refuse(C.rules.clean_text(f'measure.light: odd image {seen[0]}'))
            if self.mode == 'say':                       # a refusal text a body writes itself
                raise SV._Refuse(C.rules.clean_text(self.say))
            if self.mode == 'slots':                     # a body that prints what it reads of the slots
                sl = shot['slots']
                v['note'] = str(sl['kelvin'] if isinstance(sl, dict) else sl)
        return v

    def call(self, name, **kw):
        rep = self.server.handle(name, kw, client=self.tok)
        self.texts.append(C.jdump(rep))
        return rep

    def assert_no_marks(self, blob):
        for m in MARKS_STR + MARKS_NUM:
            self.assertNotIn(m, blob)

    @needs_frozen
    def test_bodies_never_see_hidden_values(self):
        self.assertIn('ok', self.call('measure.light', image='r1'))
        self.assertIn('ok', self.call('measure.compare_colour', ref='ref1', render='r1', region='cheeks'))
        self.assertIn('ok', self.call('measure.compare_shape', refs=['ref1'], renders=['r1']))
        self.assertEqual(len(self.seen), 3)
        for name, kw, trusted in self.seen:
            for h in kw.values():
                hs = h if isinstance(h, list) else [h]
                for img in hs:
                    if not hasattr(img, 'shot'):
                        continue
                    blob = C.jdump(img.shot)
                    self.assert_no_marks(blob)
                    clear = C.rules.clear_keys(img.shot)
                    for k, x in img.shot.items():                # whitelist: all but version, camera, CLEAR_VARIES
                        if k not in clear:
                            self.assertRegex(str(x), r'^h:[0-9a-f]{32}$', k)
                    for k in ('slots', 'shot_key', 'face', 'ev_offset', 'kelvin_applied'):
                        self.assertRegex(str(img.shot[k]), r'^h:[0-9a-f]{32}$', k)
                    self.assertEqual(img.shot['camera'], C.shot_m1('hdri')['camera'])     # camera as it is
                    for k in ('view', 'tier', 'res', 'face_box', 'version'):
                        self.assertNotRegex(str(img.shot[k]), r'^h:', k)

    @needs_frozen
    def test_tokens_equal_for_equal_values(self):
        """The service's own S57 re-check still sees ref1 and its match as one shot."""
        self.call('measure.compare_colour', ref='ref1', render='r1', region='cheeks')
        kw = self.seen[-1][1]
        a, b = kw['ref'].shot, kw['render'].shot
        row = C.rules.SHOT_TABLE['shot_m1_v1']
        for k in row['light'] + row['ev'] + ('slots', 'face', 'shot_key'):
            if k in a:
                self.assertEqual(a[k], b[k], k)
        self.assertNotEqual(a['view'], b['view'])
        self.assertNotEqual(a['matched'], b['matched'])          # varies differ, as tokens

    @needs_frozen
    def test_echoed_token_refused(self):
        self.mode = 'echo'
        rep = self.call('measure.light', image='r1')
        self.assertIn('error', rep, 'an echoed token was served')
        t = rep['error']
        self.assertIn('(a rule check failed; ref d', t)
        self.assertNotRegex(t, TOKEN_RE)
        self.assertEqual(self.backend.measures.priv_log, [])

    @needs_frozen
    def test_slots_value_never_reaches_a_body_or_the_agent(self):
        """Review MUST 2: a body that prints the reference's slots['kelvin'] has only a token to print; the token
        scan refuses it."""
        self.mode = 'slots'
        rep = self.call('measure.light', image='r1')
        self.assertIn('error', rep, 'a slots value was served')
        self.assertIn('(a rule check failed; ref d', rep['error'])
        self.assert_no_marks(self.texts[-1])
        self.assertEqual(self.backend.measures.priv_log, [])
        name, kw, _ = self.seen[-1]
        self.assertRegex(kw['image'].shot['slots'], r'^h:[0-9a-f]{32}$')

    @needs_frozen
    def test_ordinary_words_served_record_strings_refused(self):
        """Review round 2, SHOULD A, on a P4-shaped reference: words from the non-scanned varies leaves (bust_edge
        'current', h3 'registration' and 'margin', mode 'rebuild') may be printed; the reference's light, ev, slots,
        face and unlisted strings may not."""
        self.mode = 'say'
        for say in ('measure.light: the mesh is current', 'measure.light: the landmark registration failed',
                    'measure.light: the face is too close to the image margin', 'measure.light: rebuild the face'):
            self.say = say
            rep = self.call('measure.light', image='r1')
            self.assertEqual(rep.get('error'), say, rep)
        for say in ('measure.light: lit by H_LEAKMARK_REF', 'measure.light: metered EVMETER_SPOT9',
                    'measure.light: white balance KELVIN_4321K', 'measure.light: slot SLOTPRESET_Z',
                    'measure.light: from LIBLEAK_Q', 'measure.light: key SHOTKEY_LEAK_X'):
            self.say = say
            rep = self.call('measure.light', image='r1')
            self.assertIn('(a rule check failed; ref d', rep.get('error', ''), say)
            self.assert_no_marks(self.texts[-1])
        self.server.images['r1']['shot'] = dict(self.server.images['r1']['shot'], unlisted_key='UNLISTED_MARK')
        self.say = 'measure.light: see UNLISTED_MARK'
        rep = self.call('measure.light', image='r1')
        self.assertIn('(a rule check failed; ref d', rep.get('error', ''))
        self.assertEqual(self.backend.measures.infra_faults, [])     # a leak is a defect, never an infra fault

    @needs_frozen
    def test_token_in_body_refusal_refused(self):
        self.mode = 'refuse'
        rep = self.call('measure.light', image='r1')
        self.assertIn('error', rep)
        t = rep['error']
        self.assertIn('(a rule check failed; ref d', t)
        self.assertNotRegex(t, TOKEN_RE)

    def test_no_marker_in_any_reply(self):
        """A session of calls (served, S57-refused, P0-refused, not built): no reply carries a marker."""
        self.call('measure.light', image='r1')
        self.call('measure.compare_colour', ref='ref1', render='r2', region='cheeks')      # env differs: refused
        self.call('measure.compare_shape', refs=['ref1'], renders=['r2'])
        self.call('measure.compare_edit', image_a='r1', image_b='r2')
        self.call('measure.skin_colour', image='r1', region='cheeks')
        self.call('measure.hair', image='r1')
        self.assertTrue(any('differ in light, ev' in t for t in self.texts))
        for t in self.texts:
            self.assert_no_marks(t)
            self.assertNotRegex(t, TOKEN_RE)
        for d in self.backend.details.items:                     # server-side details name places, not values
            self.assert_no_marks(C.jdump(d))


if __name__ == '__main__':
    unittest.main()
