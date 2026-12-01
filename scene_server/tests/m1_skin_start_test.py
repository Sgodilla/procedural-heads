"""P6: the start document (R2 ruling "P6 Q16 stop", and ruling 4 of 17:5x, the undo floor).
chargen scene_server. Plain Python, no data, no Blender (the episode's server runs on Sim2); a few seconds.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_skin_start_test.py

The draw itself (determinism, construction, shares within the Chernoff bound) is tested in m1_skin_pure_test.
SkipDraw (20:5x: skin's draw runs only when the episode's backend builds skin) needs the face data on D:
for its real-backend cases. Seeds: 20261454 (P6 block).
"""
import os
import sys
import types
import unittest
from unittest import mock

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
for _p in (SS, os.path.join(ROOT, 'design', 'primitives'), TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if ROOT not in sys.path:
    sys.path.append(ROOT)
if not os.environ.get('CHARGEN_SESSION_BASE'):              # this process's own, removed at exit (review NIT 7)
    import atexit
    import shutil
    import tempfile
    _OWN = os.environ['CHARGEN_SESSION_BASE'] = tempfile.mkdtemp(prefix='p6start-')
    atexit.register(shutil.rmtree, _OWN, True)

import episode as EP  # noqa: E402
import server as S  # noqa: E402
import make_example as ME  # noqa: E402
from prim import skin as SK  # noqa: E402

SEED = 20261454
SKIN_ON = ('face', 'skin')
# The byte-equal pins: sha256 of json.dumps(legacy(start_calls(...)), sort_keys=True), for a backend that builds skin.
# They were first computed before the skip existed. They were re-pinned once, when a build's start began to draw its
# texture from prim/skin.START_TEXTURES (episode_draw, recorded by episode_start_record) and face.start_from lost its
# arguments in this repository: the first pins are exactly these outputs with the whole-library draw (skin_draw) and
# start_record in its place and the old face arguments, and nothing else differs.
PINNED = ((20261454, 'p6-n5-a', [], 'd44a463979ce90dd842e6e1f405d6f285144eb17cadc438a745ce1365840d4b3'),
          (20261454, 'p6-n5-b', [('face.start_from', {})],
           '8e04109c1b158b268ba6d50bcabb1708baa40d1c9bd19f7c065f9b47c5c50264'),
          (20261454, 'p6-n5-c', [('skin.set_tone', {'tone': 'T4_deep'})],
           'a2cede6a891187f29ba8ae31c23111f8d0da471e238ec46a5c7c315bf1813772'),
          (7, 'x' * 40, [], '31627ee60a5828d1f138618c28bd3c2570e2a325e577a3316d0e621d46e48147'))


OFFSET0 = ('skin.set_tone_offset', {'lighter_share': 0.0, 'warmer_share': 0.0})   # P6b: the start's default row
EYE_ROW = ('eyes.set_sclera_brightness', {'gain': 1.0})                           # P5: the eyes' default row


def legacy(out):
    """start_calls' output as the N5 pins saw it (before any default row): without the rows set at their api
    defaults (rec['defaults']: P6b's skin.set_tone_offset, and P5's eyes.set_sclera_brightness when the eyes are
    built) and without the record's 'defaults' key. One view for both since P6b's one record form (it replaces P5's
    skin_part): the pins hold on it, so the default rows move nothing but their own rows and key. N5 is without env
    (P3's rows and 'env' key exist only when env is built), so an output with env is refused here."""
    calls, rec = out
    if 'env' in rec:
        raise AssertionError('legacy(): the N5 pins are without env')
    dflt = set(rec.get('defaults', ()))
    return [c for c in calls if c[0] not in dflt], {k: v for k, v in rec.items() if k != 'defaults'}


def fake_episode(built=SKIN_ON):
    """An Episode without a worker: the real start / begin / call / end code on a Sim2 server."""
    ep = EP.Episode.__new__(EP.Episode)
    ep.server = S.Server(ME.Sim2(seed=3), budget=10, publish=False)
    ep.backend = types.SimpleNamespace(commit_checks=(), built=frozenset(built))      # Sim2 builds skin, eyes, env
    ep._end = ep.server.end
    ep.server.end = ep.end
    ep.tok = ep.server.attach('control')
    ep.start_info = None
    return ep


def cell(ep, calls):
    ep.begin('cell')
    out = [ep.call(n, **kw) for n, kw in calls]
    return out, ep.end(True)


class StartDocument(unittest.TestCase):
    def test_start_calls(self):
        calls, rec = EP.start_calls(SEED, 'ep-1', [('face.start_from', {})],
                                    built=SKIN_ON)
        i, t = SK.episode_draw(SEED, 'ep-1')                      # a build's start draws from START_TEXTURES
        self.assertIn(i, SK.START_TEXTURES)
        self.assertEqual(calls, [('face.start_from', {}),          # P6b: + OFFSET0
                                 ('skin.set_texture', {'index': i}), ('skin.set_tone', {'tone': t}), OFFSET0])
        self.assertEqual((rec['drawn'], rec['defaults'], rec['explicit']),
                         (['skin.set_texture', 'skin.set_tone'], ['skin.set_tone_offset'], []))
        self.assertEqual(rec['skin'], SK.episode_start_record(SEED, 'ep-1'))
        calls, rec = EP.start_calls(SEED, 'ep-1', [('skin.set_tone', {'tone': 'T4_deep'})], built=SKIN_ON)
        self.assertEqual(calls, [('skin.set_tone', {'tone': 'T4_deep'}), ('skin.set_texture', {'index': i}), OFFSET0])
        self.assertEqual((rec['drawn'], rec['explicit']), (['skin.set_texture'], ['skin.set_tone']))
        calls, rec = EP.start_calls(SEED, 'ep-1', [('skin.set_texture', {'index': 3}),
                                                  ('skin.set_tone', {'tone': 'T1_light'})], built=SKIN_ON)
        self.assertEqual(rec['drawn'], [])
        self.assertEqual(len(calls), 3)                             # P6b: 2 before, + the default row
        own = ('skin.set_tone_offset', {'lighter_share': 0.05, 'warmer_share': 0.0})   # a task's own offset wins
        calls, rec = EP.start_calls(SEED, 'ep-1', [own], built=SKIN_ON)
        self.assertEqual((calls[0], calls.count(own), rec['defaults'], rec['explicit']),
                         (own, 1, [], ['skin.set_tone_offset']))
        self.assertNotIn(OFFSET0, calls)
        self.assertEqual(EP.start_calls(SEED, 'ep-1', built=SKIN_ON)[0],
                         EP.start_calls(SEED, 'ep-1', built=SKIN_ON)[0])
        with self.assertRaises(TypeError):                         # built is required: no silent default (N5)
            EP.start_calls(SEED, 'ep-1')

    def test_start_writes_skin_and_is_the_undo_floor(self):
        ep = fake_episode()
        with self.assertRaises(SK.SkinRefused):                     # refusal without slots (Q16 at the server)
            SK.spec_of(ep.server.doc.slots, None)
        info = ep.start(SEED, 'ep-2', [('face.start_from', {})])
        s = SK.spec_of(ep.server.doc.slots, None)
        self.assertEqual((s['index'], s['tone']), SK.episode_draw(SEED, 'ep-2'))
        self.assertEqual(info['n_calls'], 4)                         # P6b: 3 before, + the default row
        self.assertEqual(skin_rows(ep)[-1], OFFSET0)                 # P6b: all three rows in the start document
        self.assertEqual([n for n, _ in skin_rows(ep)], list(EP.SKIN_START))
        self.assertEqual(ep.server.undo_stack, [])
        out, _ = cell(ep, [('doc.undo', {})])                        # nothing before the start can be undone
        self.assertIn('error', out[0])
        self.assertIn('0 cell(s)', out[0]['error'])
        self.assertEqual(SK.spec_of(ep.server.doc.slots, None)['index'], s['index'])
        cell(ep, [('skin.set_texture', {'index': (s['index'] + 1) % 153})])       # the agent changes it as usual
        self.assertEqual(SK.spec_of(ep.server.doc.slots, None)['index'], (s['index'] + 1) % 153)
        out, _ = cell(ep, [('doc.undo', {})])
        self.assertNotIn('error', out[0])
        self.assertEqual(SK.spec_of(ep.server.doc.slots, None)['index'], s['index'])
        out, _ = cell(ep, [('doc.undo', {})])
        self.assertIn('error', out[0])
        self.assertEqual(SK.spec_of(ep.server.doc.slots, None)['index'], s['index'])

    def test_start_rules(self):
        ep = fake_episode()
        ep.start(SEED, 'ep-3')
        with self.assertRaises(RuntimeError):                      # once
            ep.start(SEED, 'ep-3')
        ep = fake_episode()
        cell(ep, [('skin.set_detail', {'strength': 1.2})])
        with self.assertRaises(RuntimeError):                      # first, before any cell
            ep.start(SEED, 'ep-4')
        ep = fake_episode()
        with self.assertRaises(RuntimeError):                      # a refused start call undoes the whole start,
            ep.start(SEED, 'ep-5', [('face.start_from', {}),   # the calls before it too
                                    ('face.no_such_call', {})])
        self.assertEqual(dict(ep.server.doc.slots), {})
        self.assertEqual(ep.server.doc.program(), [])
        self.assertIsNone(ep.server.doc.face_start)
        self.assertIsNone(ep.server.tx)                             # the start transaction is closed
        self.assertEqual(ep.server.version, 0)
        self.assertIsNone(ep.start_info)
        with self.assertRaises(ValueError):
            ep.start(-1, 'ep-6')


def face_data_reason():
    """Why a real backend cannot start here (m0_common.data_ok's two files), or None."""
    import backend as B
    from testneeds import dir_reason
    why = [r for r in (dir_reason('CHARGEN_MH_LIB', B.MH_LIB, 'the MetaHuman library', ('face_model_presets.npz',)),
                       dir_reason('CHARGEN_E2_OUT', B.E2_OUT, 'the face controls built from the MetaHuman library',
                                  ('controls_anchored.npz',))) if r]
    return '; '.join(why) or None


def skin_library_reason():
    import backend as B
    from testneeds import dir_reason
    return dir_reason('CHARGEN_MH_LIB', B.MH_LIB, 'the MetaHuman library', (os.path.join('skins2k', 'skins_index.json'),))


def sha(out):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


class SkipDraw(unittest.TestCase):
    """Ruling N5 (20:5x): a part's start draw is skipped exactly when the part is not in the episode's
    built set; never keyed on a template name."""

    def test_built_with_skin_is_byte_equal_to_before(self):
        """The 4 pins hold on legacy(), and the full output is legacy()'s plus exactly the default
        rows and the 'defaults' key (P6b NIT 1): nothing else moves."""
        for seed, eid, calls, want in PINNED:
            for built in (SKIN_ON, {'skin'}):
                out = EP.start_calls(seed, eid, list(calls), built=built)
                self.assertEqual(sha(legacy(out)), want, eid)
                self.assertEqual(out[0], legacy(out)[0] + [OFFSET0], eid)
                self.assertEqual(out[1], dict(legacy(out)[1], defaults=['skin.set_tone_offset']), eid)
        import backend as B                                         # the box template's default built set: + eyes
        out = EP.start_calls(20261454, 'p6-n5-a', built=B.default_built({'kind': 'mh'}))
        self.assertEqual(sha(legacy(out)), PINNED[0][3])
        self.assertEqual(out[0], legacy(out)[0] + [OFFSET0, EYE_ROW])
        self.assertEqual(out[1], dict(legacy(out)[1], defaults=['skin.set_tone_offset', 'eyes.set_sclera_brightness']))

    def test_the_skip_moves_nothing_else(self):
        task = [('face.start_from', {}), ('eyes.set_iris_pattern', {'pattern': 'own'}),
                ('env.add_light', {'kind': 'area'})]
        for eid in ('ep-a', 'ep-b', 'p6-n5-skip'):
            off, rec = EP.start_calls(SEED, eid, task, built=('face',))
            self.assertEqual(off, task)                             # the task's own calls, unmoved, nothing added
            self.assertEqual(rec, {'skin': None, 'drawn': [], 'defaults': [], 'explicit': [],   # P6b: + 'defaults'
                                   'skipped': ['skin']})
            on, rec_on = EP.start_calls(SEED, eid, task, built=SKIN_ON)
            self.assertEqual(on[:len(task)], off)                   # the same calls, in the same place
            self.assertEqual([n for n, _ in on[len(task):]], list(EP.SKIN_START))
            self.assertNotIn('skipped', rec_on)
        # no shared stream: the draw is a pure function of (seed, id, counter), so skips in between change nothing
        first = EP.start_calls(SEED, 'p6-n5-skip', built=SKIN_ON)
        for _ in range(5):
            EP.start_calls(SEED, 'p6-n5-skip', built=('face',))
            SK.skin_draw(SEED, 'other')
            SK.episode_draw(SEED, 'other')
        self.assertEqual(EP.start_calls(SEED, 'p6-n5-skip', built=SKIN_ON), first)
        explicit = [('skin.set_tone', {'tone': 'T2_medium'})]       # a task's own skin call is the task's: kept
        out, rec = EP.start_calls(SEED, 'ep-x', explicit, built=('face',))
        self.assertEqual((out, rec['explicit'], rec['drawn']), (explicit, ['skin.set_tone'], []))
        for bad in (-1, True, 2 ** 64):                             # the inputs are still checked
            with self.assertRaises(ValueError):
                EP.start_calls(bad, 'ep-x', built=('face',))
        with self.assertRaises(ValueError):
            EP.start_calls(SEED, '', built=('face',))

    def real_episode(self, built, template):
        """Episode.start on a real BlenderBackend and proto Server (no worker: the start materializes nothing)."""
        from m0_common import new_server
        why = face_data_reason()
        if why:
            self.skipTest(why)
        s, b = new_server(worker=None, built=built, template=template)
        ep = EP.Episode.__new__(EP.Episode)
        ep.server, ep.backend = s, b
        ep._end = s.end
        s.end = ep.end
        ep.tok = s.attach('control')
        ep.start_info = None
        return ep

    def test_a_topo_episode_starts_without_skin_rows(self):
        ep = self.real_episode(None, None)                          # new_server's topo template: built by default
        self.assertNotIn('skin', ep.backend.built)
        try:
            info = ep.start(SEED, 'p6-n5-topo', [('face.start_from', {})])
        except RuntimeError as e:                                    # a drawn skin row refused: a failure
            self.fail(f'the topo episode did not start: {e}')
        self.assertEqual([n for n, _ in ep.server.doc.slots if n.startswith('skin.')], [])     # no skin row
        self.assertIsNotNone(ep.server.doc.face_start)              # the task's own start call is in
        self.assertEqual((info['skin'], info['drawn'], info['skipped'], info['n_calls']), (None, [], ['skin'], 1))
        self.assertEqual(ep.server.undo_stack, [])
        ep = self.real_episode(('face',), {'kind': 'mh', 'char': 'x', 'id': 'mh:x'})    # an explicit built wins
        try:
            info = ep.start(SEED, 'p6-n5-mh-face-only')
        except RuntimeError as e:                                    # a drawn skin row refused: a failure
            self.fail(f'the face-only mh episode did not start: {e}')
        self.assertEqual((dict(ep.server.doc.slots), info['skipped']), ({}, ['skin']))

    def test_an_mh_episode_starts_with_the_pinned_draw(self):
        import backend as B
        if not os.path.isfile(os.path.join(B.SKIN_ROOT, 'skins_index.json')):
            self.skipTest(skin_library_reason())
        ep = self.real_episode(None, {'kind': 'mh', 'char': 'x', 'id': 'mh:x'})     # by default: face, eyes, skin
        self.assertIn('skin', ep.backend.built)
        info = ep.start(20261454, 'p6-n5-a')
        calls, rec = EP.start_calls(20261454, 'p6-n5-a', built=ep.backend.built)
        self.assertEqual(sha(legacy((calls, rec))), PINNED[0][3])     # P6b: the pin holds without the default rows
        self.assertEqual(calls[-2:], [OFFSET0, EYE_ROW])
        self.assertEqual({k: v for k, v in info.items() if k not in ('version', 'n_calls')}, rec)
        self.assertEqual(sorted(n for n, _ in ep.server.doc.slots), sorted(n for n, _ in calls))
        self.assertEqual(SK.spec_of(ep.server.doc.slots, None)['index'], calls[0][1]['index'])


def script(ep, calls, label='build.py'):
    """A build-script cell (the harness's `python build.py`): a fresh Document from its first call."""
    ep.server.begin(label, script=True, client=ep.tok)
    out = [ep.server.handle(n, dict(kw), client=ep.tok) for n, kw in calls]
    return out, ep.end(True)


def skin_rows(ep):
    return ep.server.doc.program(('skin',))


KEPT = "the start's skin.set_texture, skin.set_tone and skin.set_tone_offset were kept (the script did not set them)"
FACE_START = ('face.start_from', {})


def real_mh_episode(case):
    """SkipDraw.real_episode with the mh template (face + skin built); skips without the skin library on D:."""
    import backend as B
    ep = SkipDraw.real_episode(case, None, {'kind': 'mh', 'char': 'x', 'id': 'mh:x'})
    if not os.path.isfile(os.path.join(B.SKIN_ROOT, 'skins_index.json')):
        case.skipTest(skin_library_reason())
    return ep


def scripts_bce(i):
    """The final check's B, C and E scripts (SHOULD 1): a redness row only, set_texture only, set_tone only."""
    return {'B': [FACE_START, ('skin.set_redness', {'region': 'nose', 'share': 0.3})],
            'C': [FACE_START, ('skin.set_texture', {'index': (i + 7) % 153})],
            'E': [FACE_START, ('skin.set_tone', {'tone': 'T3_tan'})]}


class ScriptKeepsStart(unittest.TestCase):
    """MUST 1 of the phase-2 review (16 Nov 2026 09:0x), per call since P6b (SHOULD 1, ruled (ii)): a
    build script keeps each start row whose call it does not set, inside the same commit, and says so; a row it sets
    is its own. A committed document is always one the backend builds."""

    def test_the_reviewers_repro(self):
        ep = fake_episode()
        ep.start(SEED, 'p6-script-1', [FACE_START])
        start = skin_rows(ep)
        self.assertEqual([n for n, _ in start], list(EP.SKIN_START))     # P6b: 3 rows (2 before)
        out, r = script(ep, [FACE_START])
        self.assertNotIn('error', out[0])
        self.assertTrue(r['ok'])
        self.assertEqual(skin_rows(ep), start)                       # the rows, byte for byte
        s = SK.spec_of(ep.server.doc.slots, None)                    # materialize's check passes
        self.assertEqual((s['index'], s['tone']), SK.episode_draw(SEED, 'p6-script-1'))
        self.assertIn(KEPT, r['notes'])
        self.assertFalse([n for n in r['notes'] if 'were dropped' in n and 'skin.' in n], r['notes'])
        self.assertEqual(ep.server.doc.face_start, {})     # face handling unchanged

    def test_a_script_keeps_each_start_row_it_does_not_set(self):
        ep = fake_episode()
        ep.start(SEED, 'p6-script-2')
        i, t = SK.episode_draw(SEED, 'p6-script-2')
        mine = [('skin.set_texture', {'index': (i + 7) % 153}), ('skin.set_tone', {'tone': 'T4_deep'})]
        out, r = script(ep, [FACE_START] + mine)
        self.assertTrue(r['ok'])
        self.assertEqual(skin_rows(ep), mine + [OFFSET0])            # its own two; the start's offset
        self.assertIn("the start's skin.set_tone_offset was kept (the script did not set it)", r['notes'])
        out, r = script(ep, [FACE_START, ('skin.set_oiliness', {'share': 0.4})])
        self.assertEqual([o.get('error') for o in out], [None, None])
        self.assertTrue(r['ok'])
        self.assertEqual(skin_rows(ep), [('skin.set_texture', {'index': i}), ('skin.set_tone', {'tone': t}),
                                         OFFSET0, ('skin.set_oiliness', {'share': 0.4})])
        s = SK.spec_of(ep.server.doc.slots, None)                    # buildable, at the draw (was refused before P6b)
        self.assertEqual((s['index'], s['tone'], s['oiliness']), (i, t, 0.4))
        off = ('skin.set_tone_offset', {'lighter_share': 0.05, 'warmer_share': -0.02})
        out, r = script(ep, [FACE_START, off])                            # a script that sets the offset replaces it
        self.assertTrue(r['ok'])
        self.assertEqual(skin_rows(ep), [('skin.set_texture', {'index': i}), ('skin.set_tone', {'tone': t}), off])
        self.assertIn("the start's skin.set_texture and skin.set_tone were kept (the script did not set them)",
                      r['notes'])

    def test_scripts_b_c_e_end_buildable(self):
        """SHOULD 1's B, C and E on Sim2: each commits a document spec_of builds; what the script does not set is
        the draw."""
        for k, calls in scripts_bce(SK.episode_draw(SEED, 'p6-bce')[0]).items():
            ep = fake_episode()
            ep.start(SEED, 'p6-bce')
            i, t = SK.episode_draw(SEED, 'p6-bce')
            out, r = script(ep, calls)
            self.assertTrue(r['ok'], (k, r))
            try:                                                      # a refusal here is a FAIL, not an ERROR
                s = SK.spec_of(ep.server.doc.slots, None)
            except SK.SkinRefused as e:
                self.fail(f'{k}: the committed document is one spec_of refuses: {e}')
            mine = dict(calls[1:])
            self.assertEqual(s['index'], mine.get('skin.set_texture', {'index': i})['index'], k)
            self.assertEqual(s['tone'], mine.get('skin.set_tone', {'tone': t})['tone'], k)
            self.assertEqual(s['tone_offset'], OFFSET0[1], k)
            self.assertEqual(s['redness'], {'nose': 0.3} if k == 'B' else {}, k)

    def test_scripts_b_c_e_on_the_real_backend(self):
        """The same on a real BlenderBackend: skin_spec (the materialize path) builds after each script."""
        for k in ('B', 'C', 'E'):
            ep = real_mh_episode(self)
            ep.start(SEED, 'p6-bce-real', [FACE_START])
            i, t = SK.episode_draw(SEED, 'p6-bce-real')
            calls = scripts_bce(i)[k]
            out, r = script(ep, calls)
            self.assertEqual([o.get('error') if isinstance(o, dict) else None for o in out], [None, None], k)
            self.assertTrue(r['ok'], (k, r))
            try:                                                      # raised Refused for all three before P6b
                spec = ep.backend.skin_spec()
            except Exception as e:                                    # noqa: BLE001  (a FAIL, not an ERROR)
                self.fail(f'{k}: the committed document is one skin_spec refuses: {type(e).__name__}: {e}')
            mine = dict(calls[1:])
            self.assertEqual(spec['index'], mine.get('skin.set_texture', {'index': i})['index'], k)
            self.assertEqual(spec['tone'], mine.get('skin.set_tone', {'tone': t})['tone'], k)

    def test_the_offset_row(self):
        """The 12:59 must: the start document holds skin.set_tone_offset at its api default, doc.get returns it on
        the real server (which refuses doc.get on an unset row), a script that does not set it keeps it, and one that
        sets it replaces it."""
        ep = real_mh_episode(self)
        out, _ = cell(ep, [('doc.get', {'call': 'skin.set_tone_offset'})])   # before the start: unset, refused
        self.assertIn('error', out[0])
        self.assertIn('is not set', out[0]['error'])
        ep = real_mh_episode(self)
        ep.start(SEED, 'p6-offset', [FACE_START])
        self.assertEqual([n for n, _ in skin_rows(ep)], list(EP.SKIN_START))
        out, _ = cell(ep, [('doc.get', {'call': 'skin.set_tone_offset'})])
        self.assertEqual(out[0].get('ok'), OFFSET0[1], out)
        out, r = script(ep, [FACE_START])
        self.assertTrue(r['ok'], r)
        out, _ = cell(ep, [('doc.get', {'call': 'skin.set_tone_offset'})])
        self.assertEqual(out[0].get('ok'), OFFSET0[1], out)
        mine = {'lighter_share': 0.05, 'warmer_share': -0.02}
        out, r = script(ep, [FACE_START, ('skin.set_tone_offset', mine)])
        self.assertTrue(r['ok'], r)
        out, _ = cell(ep, [('doc.get', {'call': 'skin.set_tone_offset'})])
        self.assertEqual(out[0].get('ok'), mine, out)

    def test_the_default_row_is_a_no_op(self):
        """The 12:59 must, item 2: for the pinned starts, the skin spec (canonical JSON: what cache.spec_key hashes
        and the worker receives), the material params and the tone gain with the default row equal those without
        it, byte for byte. So every Blender input is the same: no render check is needed."""
        import cache as C
        from prim import skinspec as SKS
        for seed, eid, calls, _ in PINNED:
            ep = real_mh_episode(self)
            ep.start(seed, eid, list(calls))
            b = ep.backend
            slots = dict(ep.server.doc.slots)
            self.assertIn(OFFSET0[0], {k[0] for k in slots}, eid)
            without = {k: v for k, v in slots.items() if k[0] != OFFSET0[0]}
            a = b.skin_spec()
            z = SKS.build_spec(without, b.head_skin(), b.skin_lib(), b.tint_records(), b.skin_regions)
            self.assertEqual(C.canon_json(a), C.canon_json(z), eid)
            self.assertEqual(json_bytes(SK.material_params(a, a['roughness_base'])),
                             json_bytes(SK.material_params(z, z['roughness_base'])), eid)
            g = SK.tone_gain(**a['tone_offset']).tobytes()
            self.assertEqual(g, SK.tone_gain(**z['tone_offset']).tobytes(), eid)
            self.assertEqual(g, SK.tone_gain().tobytes(), eid)       # identity: no tone-offset node is built

    def test_undo_past_the_start_is_still_refused(self):
        ep = fake_episode()
        ep.start(SEED, 'p6-script-3', [FACE_START])
        start_doc = ep.server.doc.program()
        script(ep, [FACE_START, ('face.adjust_nose_width', {'delta_mm': 1.0})])
        out, _ = cell(ep, [('doc.undo', {})])
        self.assertNotIn('error', out[0])
        self.assertEqual(ep.server.doc.program(), start_doc)          # one cell back: the start itself
        out, _ = cell(ep, [('doc.undo', {})])
        self.assertIn('error', out[0])
        self.assertIn('0 cell(s)', out[0]['error'])
        self.assertEqual(ep.server.doc.program(), start_doc)

    def test_a_refused_script_keeps_the_character(self):
        ep = fake_episode()
        ep.start(SEED, 'p6-script-4', [FACE_START])
        before = ep.server.doc.program()
        out, r = script(ep, [('eyes.set_iris_pattern', {'pattern': 'own'})])  # no face.start_from: refused by proto
        self.assertFalse(r['ok'])
        self.assertEqual(ep.server.doc.program(), before)
        self.assertNotIn(KEPT, r['notes'])
        ep = fake_episode()                                            # a python cell is not a script: no carry
        ep.start(SEED, 'p6-script-5', [FACE_START])
        out, r = cell(ep, [FACE_START])
        self.assertNotIn(KEPT, r['notes'])
        self.assertEqual(len(skin_rows(ep)), 3)                      # P6b: 3 start rows (2 before)

    def test_a_refused_carry_undoes_the_cell(self):
        """P6b SHOULD 2: a start row the server refuses at the commit undoes the whole cell (never a partial
        carry)."""
        ep = fake_episode()
        ep.start(SEED, 'p6-script-7', [FACE_START])
        before, v0 = ep.server.doc.program(), ep.server.version
        ep.start_rows = [ep.start_rows[0], ('skin.set_texture', {'index': 'x'})] + ep.start_rows[1:]
        out, r = script(ep, [FACE_START, ('skin.set_tone', {'tone': 'T3_tan'})])
        self.assertEqual([o.get('error') for o in out], [None, None])
        self.assertIs(r['ok'], False)
        self.assertEqual(ep.server.doc.program(), before)
        self.assertEqual(ep.server.version, v0)
        self.assertIsNone(ep.server.tx)
        self.assertTrue([n for n in r['notes'] if "the start's skin.set_texture could not be kept" in n], r['notes'])
        self.assertFalse([n for n in r['notes'] if 'kept (' in n], r['notes'])

    def test_the_note_says_when_the_start_replaces_a_change(self):
        """P6b NIT 1: a script that does not set skin brings back the start's rows; when they differ from the rows
        the character had, the note says so and names what was dropped."""
        ep = fake_episode()
        ep.start(SEED, 'p6-script-8', [FACE_START])
        i, t = SK.episode_draw(SEED, 'p6-script-8')
        j = (i + 7) % 153
        cell(ep, [('skin.set_texture', {'index': j})])                # a python cell changes the index
        out, r = script(ep, [FACE_START])
        self.assertTrue(r['ok'])
        self.assertEqual(SK.spec_of(ep.server.doc.slots, None)['index'], i)    # the start's, not the cell's
        self.assertIn(f"skin is back to the start's rows: skin.set_texture(index={i}); the previous "
                      f"skin.set_texture(index={j}) was dropped; the start's skin.set_tone and skin.set_tone_offset "
                      f"were kept (the script did not set them)", r['notes'])
        self.assertNotIn(KEPT, r['notes'])

    def test_the_status_counts_kept_rows_apart(self):
        """P6b NIT 2: the status line counts the script's own calls, then the start rows it kept."""
        ep = fake_episode()
        ep.start(SEED, 'p6-script-9', [FACE_START])
        _, r = script(ep, [FACE_START])
        self.assertIn('1 call logged (face 1); 3 start rows kept (skin 3)', r['status'])
        _, r = script(ep, [FACE_START, ('skin.set_tone', {'tone': 'T3_tan'})])
        self.assertIn('2 calls logged (face 1, skin 1); 2 start rows kept (skin 2)', r['status'])
        _, r = cell(ep, [('skin.set_tone', {'tone': 'T2_medium'})])       # a python cell: nothing kept, as before
        self.assertNotIn('start row', r['status'])

    def test_every_start_draws_namespace_is_carried(self):
        """START_DRAWS is generic: a stand-in eyes entry (in place of P5's) is carried per call like skin's."""
        row = ('eyes.set_iris_pattern', {'pattern': 'Iris003', 'rotation_deg': 0.0})
        with mock.patch.dict(EP.START_DRAWS, {'eyes': ('eyes.set_iris_pattern',)}):
            ep = fake_episode()
            ep.start(SEED, 'p6-script-10', [FACE_START, row])
            self.assertEqual(ep.start_rows[-1][0], 'eyes.set_iris_pattern')
            _, r = script(ep, [FACE_START])
            self.assertTrue(r['ok'])
            self.assertEqual(ep.server.doc.program(('eyes',)), [(row[0], ep.start_rows[-1][1])])
            self.assertIn("the start's eyes.set_iris_pattern was kept (the script did not set it)", r['notes'])
            self.assertIn(KEPT, r['notes'])
            _, r = script(ep, [FACE_START, ('eyes.set_iris_pattern', {'pattern': 'Iris005'})])
            self.assertTrue(r['ok'])
            self.assertEqual(ep.server.doc.program(('eyes',))[0][1]['pattern'], 'Iris005')
            self.assertFalse([n for n in r['notes'] if 'eyes.' in n and 'kept' in n], r['notes'])

    def test_carry_units(self):
        """Option A: skin and eyes are carried per call, env whole or not at all (P3)."""
        self.assertEqual(EP.START_DRAWS, {'skin': EP.SKIN_START, 'eyes': EP.EYES_START, 'env': EP.ENV_START})
        self.assertEqual(EP.CARRY_WHOLE, ('env',))
        self.assertEqual(EP.VERSION, 'episode_m1_v5')

    def test_digests_are_stable(self):
        ep = real_mh_episode(self)
        ep.start(SEED, 'p6-script-6', [FACE_START])
        k0 = dict(ep.backend.keyed_specs())
        rows0 = skin_rows(ep)
        for _ in range(2):                                            # the same script twice
            out, r = script(ep, [FACE_START])
            self.assertTrue(r['ok'], r)
            self.assertIn(KEPT, r['notes'])
            self.assertEqual(skin_rows(ep), rows0)
            k1 = dict(ep.backend.keyed_specs())
            self.assertEqual(k1['skin']['key'], k0['skin']['key'])
            self.assertEqual(k1['face']['key'], k0['face']['key'])


R3A = ('face', 'eyes', 'skin', 'env', 'hair', 'expr')     # backend.R3A_BUILT (asserted below)
RIG_NAMES = ['rig_studio_key', 'rig_studio_fill', 'rig_studio_rim']


def env_rows(ep):
    return ep.server.doc.program(('env',))


def no_env_in(texts):
    """True when no note names an env row (the tests never print a note that could hold an HDRI id)."""
    return not [n for n in texts if 'env.' in n or n.startswith('env ')]


class EnvCarry(unittest.TestCase):
    """Option A (P6b): a build script keeps env whole or not at all, as P3 built it. Any env.* row
    in the script's document means the script owns the env and keeps none of the studio rig; no env row means all 4
    rig rows are kept, each light with its own slot. No assertion here prints a note or a reply: an HDRI id is never
    printed (they are checked as booleans)."""

    def start(self, eid):
        from prim import env as ENV
        ep = fake_episode(R3A)
        ep.start(SEED, eid, [FACE_START])
        self.assertEqual(len(env_rows(ep)), 4)                       # the studio rig, as P3 starts it
        self.assertEqual(ENV.spec_of(ep.server.doc.slots, None), ENV.spec_of(fake_doc(ENV.start_calls()).slots, None))
        return ep

    def test_a_script_with_only_an_hdri_keeps_no_rig_row(self):
        """The coordinator's case (one world slot): per call, the start's set_grey_world would be carried after
        the script's set_hdri and replace it (the later call wins). As a unit, nothing of the rig is kept, and the
        script's HDRI survives the commit."""
        ep = self.start('p6b-env-hdri')
        hid = ME.sim2_find('hdri', '')[0][0]                        # a Sim2 catalogue row (never printed)
        out, r = script(ep, [FACE_START, ('env.set_hdri', {'hdri_id': hid})])
        self.assertTrue(r['ok'] and 'error' not in out[1], 'the HDRI script did not commit')
        rows = env_rows(ep)
        self.assertEqual([n for n, _ in rows], ['env.set_hdri'])     # no grey world, no rig light
        self.assertTrue(rows[0][1].get('hdri_id') == hid, "the script's HDRI did not survive the commit")
        self.assertTrue(no_env_in(r['notes']), 'a kept note names env')
        self.assertIn(KEPT, r['notes'])                              # skin and eyes are still kept, per call
        self.assertIn("the start's eyes.set_sclera_brightness was kept (the script did not set it)", r['notes'])
        self.assertIn('4 start rows kept (skin 3, eyes 1)', r['status'])

    def test_a_script_with_only_a_light_or_a_world_keeps_no_rig_row(self):
        """Any env.* row owns the env: a light alone keeps no grey world and no rig light (P3's rule; per call it
        would keep the grey world), a grey world alone keeps no rig light (m1_env_start_test's case)."""
        light = ('env.add_light', {'kind': 'softbox', 'power_w': 40.0, 'name': 'mine'})
        grey = ('env.set_grey_world', {'level': 0.5, 'rgb': [0.5, 0.5, 0.5]})
        for k, mine in enumerate(([light], [grey])):
            ep = self.start(f'p6b-env-own-{k}')
            out, r = script(ep, [FACE_START] + mine)
            self.assertTrue(r['ok'], r['status'])
            self.assertEqual(env_rows(ep), mine)
            self.assertTrue(no_env_in(r['notes']), 'a kept note names env')

    def test_a_script_without_env_keeps_each_light_in_its_own_slot(self):
        """No env row: all 4 rig rows are kept, each light recorded with the slot it wrote (not the first light's),
        so a changed light comes back as the start's and the note names the dropped one; each call named once."""
        from prim import env as ENV
        ep = self.start('p6b-env-slots')
        rig = ENV.start_calls()
        fill = [kw for n, kw in rig if kw.get('name') == 'rig_studio_fill'][0]
        hot = dict(fill, power_w=12.5)
        _, r = cell(ep, [('env.remove_light', {'name': 'rig_studio_fill'}), ('env.add_light', hot)])
        self.assertTrue(r['ok'], r['status'])
        out, r = script(ep, [FACE_START])
        self.assertTrue(r['ok'], r['status'])
        self.assertEqual(ENV.spec_of(ep.server.doc.slots, None), ENV.spec_of(fake_doc(rig).slots, None))
        self.assertEqual(sorted(kw['name'] for n, kw in env_rows(ep) if n == 'env.add_light'), sorted(RIG_NAMES))
        self.assertIn(f"env is back to the start's rows: env.add_light({EP._kw_text(fill)}); the previous "
                      f"env.add_light({EP._kw_text(hot)}) was dropped; the start's env.add_light and "
                      f"env.set_grey_world were kept (the script did not set env)", r['notes'])
        self.assertIn('8 start rows kept (skin 3, eyes 1, env 4)', r['status'])
        out, r = script(ep, [FACE_START])                                # unchanged since the start: P3's own wording
        self.assertIn("the start's env.add_light and env.set_grey_world were kept (the script did not set env)",
                      r['notes'])

    def test_a_script_without_env_after_an_hdri_cell_names_the_dropped_world(self):
        """The env unit is compared whole: after a cell that set an HDRI (it replaced the grey world), a script
        with no env row brings the rig back, and the note names the dropped HDRI row (compared per call it would
        not: set_hdri is not a rig call). Checked as booleans: the HDRI id is never printed."""
        from prim import env as ENV
        ep = self.start('p6b-env-world')
        hid = ME.sim2_find('hdri', '')[0][0]
        _, r = cell(ep, [('env.set_hdri', {'hdri_id': hid})])
        self.assertTrue(r['ok'], 'the HDRI cell did not commit')
        hdri = [dict(v) for k, v in ep.server.doc.slots.items() if k[0] == 'env.set_hdri']
        self.assertEqual(len(hdri), 1)
        grey = ENV.start_calls()[0]
        out, r = script(ep, [FACE_START])
        self.assertTrue(r['ok'], 'the script did not commit')
        self.assertEqual(ENV.spec_of(ep.server.doc.slots, None), ENV.spec_of(fake_doc(ENV.start_calls()).slots, None))
        want = (f"env is back to the start's rows: {grey[0]}({EP._kw_text(grey[1])}); the previous "
                f"env.set_hdri({EP._kw_text(hdri[0])}) was dropped; the start's env.add_light were kept (the script "
                f"did not set env)")
        self.assertTrue(want in r['notes'], 'the note does not name the dropped HDRI world as expected')

    def test_clear_lights_alone_leaves_no_env_row(self):
        """clear_lights and remove_light leave no row: a script whose only env call is one of them keeps the rig
        (the unit is decided on the script's document, as on main)."""
        ep = self.start('p6b-env-clear')
        rig = env_rows(ep)
        out, r = script(ep, [FACE_START, ('env.clear_lights', {})])
        self.assertTrue(r['ok'], r['status'])
        self.assertEqual(env_rows(ep), rig)


def fake_doc(calls):
    ep = fake_episode(R3A)
    cell(ep, calls)
    return ep.server.doc


class StartContract(unittest.TestCase):
    """The R3a contract (P24c's trusted start op calls start_calls(start_seed, task_id, calls, built); P25's rebuild
    replays it): the output is a pure function of (seed, episode_id, calls, built), and an R3a start carries every
    default row, the eyes' and the rig."""
    CASES = ((SEED, 'p6b-c-0', []), (SEED, 'p6b-c-1', [FACE_START]), (7, 'x' * 40, []),
             (SEED, 'p6b-c-2', [('skin.set_texture', {'index': 3}), ('skin.set_tone', {'tone': 'T1_light'}),
                                ('skin.set_tone_offset', {'lighter_share': 0.05, 'warmer_share': 0.0})]),
             (SEED, 'p6b-c-3', [FACE_START, ('eyes.set_sclera_brightness', {'gain': 0.9}),
                                ('env.add_light', {'kind': 'area', 'power_w': 30.0})]))
    BUILTS = (('face',), SKIN_ON, ('face', 'eyes'), ('face', 'eyes', 'skin'), R3A, ('face', 'env'))

    @classmethod
    def table(cls):
        return [EP.start_calls(seed, eid, list(calls), built=built)
                for seed, eid, calls in cls.CASES for built in cls.BUILTS]

    def test_an_r3a_start_carries_every_default_row(self):
        import backend as B
        from prim import env as ENV
        self.assertEqual(tuple(B.R3A_BUILT), R3A)
        calls, rec = EP.start_calls(SEED, 'p6b-r3a', [FACE_START], built=B.R3A_BUILT)
        i, t = SK.episode_draw(SEED, 'p6b-r3a')
        self.assertEqual(calls, [FACE_START, ('skin.set_texture', {'index': i}), ('skin.set_tone', {'tone': t}), OFFSET0,
                                 EYE_ROW] + ENV.start_calls())          # skin, eyes, then env last
        self.assertEqual(rec, {'skin': SK.episode_start_record(SEED, 'p6b-r3a'), 'drawn': ['skin.set_texture', 'skin.set_tone'],
                               'defaults': ['skin.set_tone_offset', 'eyes.set_sclera_brightness'], 'explicit': [],
                               'env': {'rig': 'studio', 'explicit': []}})

    def test_start_calls_is_a_pure_function_of_its_inputs(self):
        """Twice in one process; built as a tuple in any order, a list, a set or a frozenset; and in two fresh
        processes with different hash seeds: the same calls and record, byte for byte."""
        import itertools
        import json
        import subprocess
        one = json.dumps(self.table(), sort_keys=True)
        self.assertEqual(json.dumps(self.table(), sort_keys=True), one)
        for seed, eid, calls in self.CASES:
            want = json.dumps(EP.start_calls(seed, eid, list(calls), built=R3A), sort_keys=True)
            for form in [list(x) for x in itertools.permutations(R3A)] + [set(R3A), frozenset(R3A), tuple(R3A)]:
                self.assertEqual(json.dumps(EP.start_calls(seed, eid, list(calls), built=form), sort_keys=True),
                                 want, (eid, type(form).__name__))
        code = ('import json, sys; sys.path[:0] = sys.argv[1:4]; import m1_skin_start_test as T; '
                'sys.stdout.write(json.dumps(T.StartContract.table(), sort_keys=True))')
        env = {k: v for k, v in os.environ.items() if not k.startswith('PYTHON')}
        for h in ('1', '4242'):                                    # -I would drop PYTHONHASHSEED (-E), so -s -B
            p = subprocess.run([sys.executable, '-s', '-B', '-c', code, SS, os.path.join(ROOT, 'design', 'primitives'),
                                TESTS], capture_output=True, text=True, timeout=300, cwd=TESTS,
                               env=dict(env, PYTHONHASHSEED=h))
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            self.assertEqual(p.stdout, one, f'PYTHONHASHSEED={h}')


def json_bytes(x):
    import json
    return json.dumps(x, sort_keys=True).encode()


if __name__ == '__main__':
    unittest.main()
