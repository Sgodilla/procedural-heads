"""face.set_delta on the real server's path (R2 ruling 2 of 15 Nov 2026; SPEC S2, Y-11), the sum clamp's note (ruling
3) and light names (S70) in the prototype (P1, WP1's tests of 12 Nov, adapted to the gate).

The server-mode gate: a server whose sim has rebuild() (a real back end) or a replay server (Server(replay=True))
runs the real server's path. Its canonical file writes each face feature's summed delta once, as the generator-only
face.set_delta(feature, total_mm), which only a replay server applies, as written (the apply-time clamp already kept
the sum within +-R, to an ulp, so the replay never clamps), and its clamp note names no pool box (none is built: R2
ruling (b)). Sim2 and the test sims have no rebuild(): they keep the v3.3 file (every face.adjust_* call in call
order) and the v3.3 note, byte for byte. A light keeps its name: the call's own, or the server's light<n> from a
counter that never goes back and skips the names in use; a name in use is refused, and the refusal names
env.remove_light and cg.doc.undo(cells=1). The light's slot keeps the call's arguments as given (no name is written
into them), so Sim2's documents and shot keys do not change.

    nice -n 19 <the pinned venv python> -I -B proto/tests/run_tests.py -k test_set_delta_lights
"""
import unittest

from common import Local, S, SD, TestSim, new_server, snapshot

import make_example as ME

LANG = SD.LANG
SUM_NOTE = 'the summed edit of this feature since the start or fit stays within'


class RealSim(TestSim):
    """A test sim on the real server's path: it has rebuild(), as a real back end does (BlenderBackend.rebuild), and
    replays the file in a replay server."""

    def rebuild(self, text):
        fresh = S.Server(TestSim(), budget=0, publish=False, replay=True)
        tok = fresh.attach('replay')
        fresh.begin('replay', client=tok)
        for n, kw in SD.parse_program(text):
            r = fresh.handle(n, kw, client=tok)
            if 'error' in r:
                fresh.end(False)
                return {'error': r['error']}
        fresh.end(True)
        return {'program': fresh.doc.program(SD.CHAR_NS), 'scene_key': fresh.scene.key(), 'digests': self.digests()}

    @staticmethod
    def digests():
        return {'face_W': 'w0'}


def real_server(budget=12):
    return S.Server(RealSim(), budget=budget)


def replay_server():
    return S.Server(TestSim(), budget=0, publish=False, replay=True)


def started(srv):
    L = Local(srv)
    r = L.one('face.start_from')
    assert 'ok' in r, r
    return L


def set_delta_lines(text):
    return [x for x in text.splitlines() if 'set_delta' in x]


class Gate(unittest.TestCase):
    def test_the_gate_is_rebuild_or_replay(self):
        for srv, real in ((new_server(), False), (real_server(), True), (replay_server(), True),
                          (S.Server(ME.Sim2(seed=4), budget=10), False)):
            self.assertIs(srv.real, real, type(srv.sim).__name__)
            self.assertIs(srv.doc.sums, real, type(srv.sim).__name__)
            srv.close()
        self.assertFalse(S.real_backend(TestSim()))
        self.assertTrue(S.real_backend(RealSim()))

    def test_a_sim_s_file_is_v33_byte_for_byte(self):
        """No rebuild(): every face.adjust_* call in call order, no face.set_delta, no comment (E7's form)."""
        s = new_server()
        L = started(s)
        seq = [('face.adjust_nose_width', 1.0), ('face.adjust_jaw_width', -0.5), ('face.adjust_nose_width', 0.7),
               ('face.adjust_eye_spacing', 0.25), ('face.adjust_eye_spacing', -0.25)]
        for n, d in seq:
            L.one(n, delta_mm=d)
        want = SD.HEADER + 'cg.face.start_from()\n' + ''.join(
            f'cg.{n}(delta_mm={d!r})\n' for n, d in seq)
        self.assertEqual(s.export_text(), want)
        self.assertTrue(s.verify_replay()[0])
        s.close()

    def test_sim2_keeps_the_v33_file_and_note(self):
        s = S.Server(ME.Sim2(seed=4), budget=100)
        L = started(s)
        n = 'face.adjust_nose_width'
        R = LANG.prims[n]['delta_mm']['range'][1]
        L.one(n, delta_mm=R)
        _, end = L.cell([(n, {'delta_mm': 1.0})])
        notes = [x for x in end['notes'] if SUM_NOTE in x]
        self.assertEqual(len(notes), 1, end['notes'])
        self.assertTrue(notes[0].endswith(f'+-{R:g} mm (stand-in for the pool p1-p99 box)'), notes[0])
        text = s.export_text()
        self.assertEqual(set_delta_lines(text), [])
        self.assertEqual(text.count(f'cg.{n}('), 1)                        # the call clamped to 0 adds no op
        s.close()

    def test_the_real_path_writes_each_sum_once(self):
        """S2 / Y-11: one face.set_delta per feature, its summed delta since the start, in FACE_ADJUST order (not call
        order), a zero sum included, after one comment line; no face.adjust_* call is written; the replay gives the
        same document and scene."""
        s = real_server()
        L = started(s)
        seq = [('face.adjust_nose_width', 1.0), ('face.adjust_jaw_width', -0.5), ('face.adjust_nose_width', 0.7),
               ('face.adjust_eye_spacing', 0.25), ('face.adjust_eye_spacing', -0.25)]
        for n, d in seq:
            L.one(n, delta_mm=d)
        text = s.export_text()
        calls = SD.parse_program(text)
        want = sorted([('nose_width', 1.0 + 0.7), ('jaw_width', -0.5), ('eye_spacing', 0.0)],
                      key=lambda x: SD.FACE_ADJUST.index('face.adjust_' + x[0]))
        self.assertEqual([(kw['feature'], kw['total_mm']) for n, kw in calls if n == SD.SET_DELTA], want)
        self.assertEqual([n for n, _ in calls if n.startswith('face.adjust_')], [])
        lines = text.splitlines()
        self.assertIn(SD.SUMS_COMMENT, lines)
        i = lines.index(SD.SUMS_COMMENT)
        self.assertTrue(lines[i + 1].startswith('cg.face.set_delta('), lines[i + 1])
        self.assertEqual(text.count(SD.SUMS_COMMENT), 1)
        self.assertNotIn('adjust_', ''.join(x for x in lines if not x.startswith('#')))
        same, detail, _ = s.verify_replay()
        self.assertTrue(same, detail)
        s.close()

    def test_the_real_path_note_names_no_box(self):
        """Ruling 3: on the real server's path the clamp note drops the box parenthetical."""
        s = real_server()
        L = started(s)
        n = 'face.adjust_nose_width'
        R = LANG.prims[n]['delta_mm']['range'][1]
        L.one(n, delta_mm=R)
        _, end = L.cell([(n, {'delta_mm': 1.0})])
        notes = [x for x in end['notes'] if SUM_NOTE in x]
        self.assertEqual(len(notes), 1, end['notes'])
        self.assertTrue(notes[0].endswith(f'+-{R:g} mm'), notes[0])
        self.assertNotIn('box', notes[0])
        self.assertNotIn('p1-p99', notes[0])
        s.close()

    def test_doc_show_marks_each_sum_on_the_real_path(self):
        """Q3: face_edits shows each sum as the agent's own call, marked as a sum; a sim shows every call."""
        for srv, sums in ((real_server(), True), (new_server(), False)):
            L = started(srv)
            L.one('face.adjust_nose_width', delta_mm=1.0)
            L.one('face.adjust_nose_width', delta_mm=0.5)
            text = L.one('doc.show', domain='face_edits')['ok']
            self.assertNotIn('set_delta', text)
            if sums:
                self.assertEqual(text.splitlines(), ['face.start_from()',
                                                     'face.adjust_nose_width(delta_mm=1.5)' + S.SUM_MARK])
            else:
                self.assertEqual(text.splitlines(), ['face.start_from()',
                                                     'face.adjust_nose_width(delta_mm=1.0)',
                                                     'face.adjust_nose_width(delta_mm=0.5)'])
            srv.close()

    def test_doc_export_prints_the_file(self):
        s = real_server()
        L = started(s)
        L.one('face.adjust_jaw_width', delta_mm=-0.75)
        self.assertEqual(L.one('doc.export')['ok'], s.export_text())
        self.assertIn('cg.face.set_delta(feature="jaw_width", total_mm=-0.75)', s.export_text())
        s.close()


class SetDelta(unittest.TestCase):
    def test_the_agent_endpoint_refuses_set_delta(self):
        for s in (new_server(), real_server()):
            L = started(s)
            before = snapshot(s)
            r = L.one('face.set_delta', feature='nose_width', total_mm=1.0)
            self.assertEqual(r, {'error': 'face.set_delta is not available to the agent'})
            self.assertEqual(snapshot(s), before)
            s.close()

    def test_a_replay_server_applies_each_total_as_written(self):
        s = replay_server()
        L = started(s)
        self.assertIn('ok', L.one('face.set_delta', feature='nose_width', total_mm=1.25))
        self.assertEqual(s.doc.face_delta, {'face.adjust_nose_width': 1.25})
        v = s.version
        self.assertIn('ok', L.one('face.set_delta', feature='nose_width', total_mm=1.25))
        self.assertEqual(s.version, v)                                    # the same total again changes nothing
        self.assertIn('ok', L.one('face.set_delta', feature='nose_width', total_mm=-0.5))
        self.assertEqual(s.doc.face_delta, {'face.adjust_nose_width': -0.5})     # absolute: it replaces, never adds
        self.assertTrue(all(dict(g) == {'nose_width': -0.5} for _, _, g in s.scene.face.values()))
        s.close()

    def test_a_replay_server_checks_the_arguments(self):
        s = replay_server()
        L = started(s)
        R = LANG.prims['face.adjust_nose_width']['delta_mm']['range'][1]
        before = snapshot(s)
        bad = [({'feature': 'nose_widht', 'total_mm': 1.0}, 'nose_width'),          # nearest names
               ({'feature': 3, 'total_mm': 1.0}, 'feature'),
               ({'feature': 'nose_width', 'total_mm': R + 0.01}, f'+-{R:g} mm'),
               ({'feature': 'nose_width', 'total_mm': -R - 0.01}, f'+-{R:g} mm'),
               ({'feature': 'nose_width', 'total_mm': True}, 'total_mm'),
               ({'feature': 'nose_width', 'total_mm': 'x'}, 'total_mm'),
               ({'feature': 'nose_width', 'total_mm': float('nan')}, 'total_mm'),
               ({'feature': 'nose_width', 'total_mm': float('inf')}, 'total_mm'),
               ({'feature': 'nose_width'}, 'needs total_mm'),
               ({'feature': 'nose_width', 'total_mm': 1.0, 'delta_mm': 1.0}, 'no argument delta_mm')]
        for kw, want in bad:
            r = L.one('face.set_delta', **kw)
            self.assertIn('error', r, kw)
            self.assertIn(want, r['error'], kw)
            self.assertEqual(snapshot(s), before, kw)
        self.assertIn('ok', L.one('face.set_delta', feature='nose_width', total_mm=R + 1e-12))     # an ulp is no clamp
        self.assertEqual(s.doc.face_delta, {'face.adjust_nose_width': R + 1e-12})
        self.assertIn('ok', L.one('face.set_delta', feature='nose_width', total_mm=2))
        self.assertIs(type(s.doc.face_delta['face.adjust_nose_width']), float)
        s.close()

    def test_an_edge_sum_past_R_by_an_ulp_replays_exactly(self):
        """The live clamp keeps the sum within +-R up to float rounding: +0.48 then +R on midcheek_width sums past R
        by an ulp (7.890000000000001 for R 7.89). The file writes that number, and the replay applies it
        (SUM_SLACK_MM)."""
        s = real_server()
        L = started(s)
        n = 'face.adjust_midcheek_width'
        R = LANG.prims[n]['delta_mm']['range'][1]
        L.one(n, delta_mm=0.48)
        r, end = L.cell([(n, {'delta_mm': R})])
        self.assertTrue(any('clamped' in x for x in end['notes']), end['notes'])
        t = s.doc.face_delta[n]
        self.assertGreater(t, R)
        self.assertLess(t - R, 1e-12)
        same, detail, text = s.verify_replay()
        self.assertTrue(same, detail)
        self.assertIn(f'cg.face.set_delta(feature="midcheek_width", total_mm={t!r})', text)
        s.close()

    def test_a_zero_sum_is_written_and_replays(self):
        s = real_server()
        L = started(s)
        L.one('face.adjust_nose_width', delta_mm=1.5)
        L.one('face.adjust_nose_width', delta_mm=-1.5)
        self.assertEqual(s.doc.face_delta, {'face.adjust_nose_width': 0.0})
        same, detail, text = s.verify_replay()
        self.assertTrue(same, detail)
        self.assertIn('cg.face.set_delta(feature="nose_width", total_mm=0.0)', text)
        s.close()

    def test_a_second_start_keeps_the_sums_in_the_file(self):
        """One start pool: a second face.start_from() is the start the face already has, so the sums stay."""
        s = real_server()
        L = started(s)
        L.one('face.adjust_nose_width', delta_mm=1.0)
        L.one('face.start_from')
        self.assertIn('set_delta', s.export_text())
        self.assertTrue(s.verify_replay()[0])
        s.close()

    def test_a_build_script_names_a_dropped_feature_by_its_adjust_call(self):
        """end()'s note on the calls a build script drops names a feature's adjust_* call, never face.set_delta."""
        s = real_server()
        L = started(s)
        L.one('face.adjust_nose_width', delta_mm=1.0)
        L.one('face.adjust_jaw_width', delta_mm=1.0)
        r, end = L.cell([('face.start_from', {}),
                         ('face.adjust_jaw_width', {'delta_mm': 1.0})], script=True, label='build.py')
        self.assertTrue(all('ok' in x for x in r), r)
        notes = [n for n in end['notes'] if 'were dropped' in n]
        self.assertEqual(len(notes), 1, end['notes'])
        self.assertIn('face.adjust_nose_width', notes[0])
        self.assertNotIn('set_delta', notes[0])
        self.assertNotIn('jaw_width', notes[0])
        s.close()

    def test_a_build_script_on_the_real_path_writes_the_sums(self):
        """A build script's fresh document is on the real path too: the file after the script writes each feature's
        sum as face.set_delta, never the script's face.adjust_* calls."""
        s = real_server()
        L = started(s)
        L.one('face.adjust_jaw_width', delta_mm=1.0)
        r, _ = L.cell([('face.start_from', {}),
                       ('face.adjust_nose_width', {'delta_mm': 1.0}),
                       ('face.adjust_nose_width', {'delta_mm': 0.5})], script=True, label='build.py')
        self.assertTrue(all('ok' in x for x in r), r)
        self.assertTrue(s.doc.sums)
        calls = SD.parse_program(s.export_text())
        self.assertEqual([(n, kw) for n, kw in calls if n.startswith('face.') and n != 'face.start_from'],
                         [(SD.SET_DELTA, {'feature': 'nose_width', 'total_mm': 1.5})])
        same, detail, _ = s.verify_replay()
        self.assertTrue(same, detail)
        s.close()

    def test_a_replay_server_refuses_a_new_sum_past_the_edit_cap(self):
        """A replay holds at most MAX_FACE_OPS face edits since the start, as a character file does: at the cap a
        face.set_delta for a feature with no sum yet is refused (the document unchanged); one that sets a sum the face
        already has is not a new edit slot."""
        s = replay_server()
        L = started(s)
        r, _ = L.cell([('face.adjust_nose_width', {'delta_mm': 0.01 if i % 2 == 0 else -0.01})
                       for i in range(S.MAX_FACE_OPS)])
        self.assertTrue(all('ok' in x for x in r))
        self.assertEqual(len(s.doc.face_ops), S.MAX_FACE_OPS)
        before = snapshot(s)
        r = L.one('face.set_delta', feature='jaw_width', total_mm=1.0)
        self.assertIn('error', r)
        self.assertIn(f'the face holds {S.MAX_FACE_OPS} edits since its start', r['error'])
        self.assertEqual(snapshot(s), before)
        self.assertNotIn('face.adjust_jaw_width', s.doc.face_delta)
        self.assertIn('ok', L.one('face.set_delta', feature='nose_width', total_mm=1.0))
        self.assertEqual(s.doc.face_delta['face.adjust_nose_width'], 1.0)
        s.close()

    def test_a_replay_server_verifies_its_own_file(self):
        """A replay server's file holds face.set_delta, so its own verify_replay replays it in a replay server."""
        s = replay_server()
        L = started(s)
        self.assertIn('ok', L.one('face.set_delta', feature='nose_width', total_mm=1.25))
        same, detail, text = s.verify_replay()
        self.assertTrue(same, detail)
        self.assertIn('cg.face.set_delta(feature="nose_width", total_mm=1.25)', text)
        s.close()

    def test_a_replay_of_a_v33_file_reaches_the_same_face(self):
        """A file written before the gate (adjust calls) replays on the real path to the same sums and scene."""
        a, b = new_server(), replay_server()
        La = started(a)
        for n, d in (('face.adjust_nose_width', 1.0), ('face.adjust_nose_width', 0.7), ('face.adjust_jaw_width', 2)):
            La.one(n, delta_mm=d)
        Lb = Local(b)
        r, _ = Lb.cell(SD.parse_program(a.export_text()))
        self.assertTrue(all('ok' in x for x in r), r)
        self.assertEqual(b.doc.face_delta, a.doc.face_delta)
        self.assertEqual(b.scene.key(), a.scene.key())
        a.close()
        b.close()


class LightNames(unittest.TestCase):
    def add(self, L, **kw):
        r = L.one('env.add_light', kind='lamp', power_w=10.0, **kw)
        self.assertIn('ok', r, r)

    def test_a_named_light_is_removed_by_its_name(self):
        s = new_server()
        L = Local(s)
        self.add(L, name='key')
        self.assertEqual(sorted(s.doc.lights()), ['key'])
        r = L.one('env.remove_light', name='light1')                       # v3.3 named every light light<n>
        self.assertIn("no light 'light1'; lights: key", r.get('error', ''))
        self.assertIn('ok', L.one('env.remove_light', name='key'))
        self.assertEqual(s.doc.lights(), {})
        s.close()

    def test_a_name_in_use_is_refused_with_remove_and_undo(self):
        s = new_server()
        L = Local(s)
        self.add(L, name='key')
        self.add(L)
        before = snapshot(s)
        for nm in ('key', 'light2'):                       # the agent's own name, and the server's
            r = L.one('env.add_light', kind='lamp', power_w=10.0, name=nm)
            self.assertIn('error', r)
            self.assertIn(f"a light named '{nm}' is in the scene already", r['error'])
            self.assertIn('env.remove_light', r['error'])
            self.assertIn('cg.doc.undo(cells=1)', r['error'])
            self.assertEqual(snapshot(s), before)
        s.close()

    def test_auto_names_skip_names_in_use_and_never_go_back(self):
        s = new_server()
        L = Local(s)
        self.add(L, name='light2')
        self.add(L)
        self.assertEqual(sorted(s.doc.lights()), ['light2', 'light3'])
        self.assertIn('ok', L.one('env.remove_light', name='light3'))
        self.add(L)
        self.assertEqual(sorted(s.doc.lights()), ['light2', 'light4'])     # light3 is not used again
        self.assertIn('ok', L.one('env.clear_lights'))
        self.add(L)
        self.add(L, name='light6')
        self.add(L)
        self.assertEqual(sorted(s.doc.lights()), ['light5', 'light6', 'light7'])
        s.close()

    def test_undo_takes_the_counter_back_with_the_lights(self):
        """The counter lives in the document, so doc.undo takes it back with the light it named; the name can come
        again only after its light has left the document (the real server rebuilds its lights from the document)."""
        s = new_server()
        L = Local(s)
        self.add(L)
        self.add(L)
        self.assertIn('ok', L.one('doc.undo', cells=1))
        self.assertEqual(sorted(s.doc.lights()), ['light1'])
        self.add(L)
        self.assertEqual(sorted(s.doc.lights()), ['light1', 'light2'])
        s.close()

    def test_the_slot_keeps_the_call_s_arguments(self):
        """No name is written into the slot: an auto light's slot and doc.show text are v3.3's (Sim2 documents and
        shot keys unchanged); the refusal of an unknown name lists the lights by name."""
        s = new_server()
        L = Local(s)
        self.add(L)
        self.add(L, name='key')
        slots = [kw for k, kw in sorted(s.doc.slots.items(), key=repr) if k[0] == 'env.add_light']
        self.assertEqual([kw.get('name', 'auto') for kw in slots], ['auto', 'key'])
        text = L.one('doc.show', domain='env')['ok']
        self.assertNotIn('light1', text)
        self.assertIn('name="key"', text)
        r = L.one('env.remove_light', name='fill')
        self.assertIn("no light 'fill'; lights: key, light1", r.get('error', ''))
        s.close()

    def test_lights_stay_out_of_the_character_file(self):
        s = real_server()
        L = started(s)
        self.add(L, name='key')
        self.assertNotIn('add_light', s.export_text())
        self.assertTrue(s.verify_replay()[0])
        s.close()


class Exported(unittest.TestCase):
    def test_set_delta_is_generator_only_in_the_api(self):
        self.assertIn(SD.SET_DELTA, LANG.gen_only)
        self.assertNotIn(SD.SET_DELTA, LANG.prims)
        self.assertEqual(sorted(S.REPLAY_ARGS[SD.SET_DELTA]), ['feature', 'total_mm'])
        self.assertEqual(S.REPLAY_CALLS, (SD.SET_DELTA, 'world.set_eye_occlusion'))     # P5 phase 2 Q1

    def test_the_comment_is_not_a_call(self):
        doc = SD.Document(sums=True)
        self.assertTrue(SD.SUMS_COMMENT.startswith('# '))
        self.assertEqual(SD.parse_program(SD.HEADER + SD.SUMS_COMMENT + '\n'), [])
        self.assertEqual(SD.export_text(doc), SD.HEADER + '\n')


if __name__ == '__main__':
    unittest.main()
