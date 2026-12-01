"""Training review 1, problem 3 (D2 silent failures): the nine probes T1-T9 of training_review1_checks/
proto_semantics.py as regression tests, plus the transaction rules they rest on (rules review 1 P3) and printed
labels = dict keys."""
import re
import unittest

from common import LANG, Local, SandboxCase, api_doc, new_server, snapshot, S

VIEWS3 = '["match:ref1", "match:ref2", "match:ref3"]'


class T_Probes(SandboxCase):
    """T1-T9 through the isolated kernel, as the agent would meet them."""

    def test_T1_stale_measure_from_rolled_back_cell_refused(self):
        srv, k = self.kernel()
        r = k.run(f'views = {VIEWS3}\nr = cg.render(views=views)\nd = cg.measure.compare_shape(refs=cg.refs, renders=r)')
        self.assertTrue(r['ok'], r['text'])
        face0 = srv.doc.face_delta
        # The cell edits the face before it fails: the model's compare_shape rows (proto/server.py SHAPE_SHOWN) hold
        # only chin_height of the test world's features, and its gap is under the floor, so beyond() alone is empty
        r = k.run('cg.face.adjust_chin_height(delta_mm=1.0)\ncg.face.adjust(**d.beyond())\nr = cg.render(views=views)\n'
                  'd = cg.measure.compare_shape(refs=cg.refs, renders=r)\nprint(d["nose_widht"])')
        self.assertFalse(r['ok'])
        self.assertIn('undone', r['text'])
        self.assertEqual(srv.doc.face_delta, face0)
        r = k.run('cg.face.adjust(**{f: v["delta_mm"] for f, v in d.items() if "delta_mm" in v})')   # measured on the
        #                                                                                       undone state
        self.assertFalse(r['ok'])
        self.assertIn('no longer current', r['text'])
        self.assertEqual(srv.doc.face_delta, face0)

    def test_T1b_compare_edit_on_image_from_undone_cell_refused(self):
        srv, k = self.kernel()
        r = k.run('cg.face.adjust_jaw_width(delta_mm=-3.0)\nr4 = cg.render(views=["front"])\nraise KeyError("x")')
        self.assertFalse(r['ok'])
        r = k.run('r_new = cg.render(views=["front"])\nprint(cg.measure.compare_edit(image_a=r4[0], image_b=r_new[0]))')
        self.assertFalse(r['ok'])
        self.assertIn('no longer current', r['text'])
        self.assertNotIn('asked_mm', r['text'])

    def test_T2_undo_is_a_stack(self):
        srv, k = self.kernel()
        k.run('cg.face.adjust_nose_width(delta_mm=1.0)')
        k.run('cg.face.adjust_jaw_width(delta_mm=2.0)')
        self.assertEqual(set(srv.doc.face_delta), {'face.adjust_nose_width', 'face.adjust_jaw_width'})
        self.assertTrue(k.run('cg.doc.undo(cells=1)')['ok'])
        self.assertEqual(srv.doc.face_delta, {'face.adjust_nose_width': 1.0})
        self.assertTrue(k.run('cg.doc.undo(cells=1)')['ok'])           # a second undo goes further back
        self.assertEqual(srv.doc.face_delta, {})
        r = k.run('cg.doc.undo(cells=2)')                               # only start_from is left to undo
        self.assertFalse(r['ok'])
        self.assertIn('can be undone', r['text'])

    def test_T2b_undo_cells_2(self):
        srv, k = self.kernel()
        k.run('cg.face.adjust_nose_width(delta_mm=1.0)')
        k.run('cg.face.adjust_jaw_width(delta_mm=2.0)')
        k.run('cg.face.adjust_chin_width(delta_mm=0.5)')
        self.assertTrue(k.run('cg.doc.undo(cells=2)')['ok'])
        self.assertEqual(srv.doc.face_delta, {'face.adjust_nose_width': 1.0})

    def test_T3_undo_counts_cells_that_changed_the_character(self):
        srv, k = self.kernel()
        k.run('cg.face.adjust_nose_width(delta_mm=1.0)')
        k.run('r = cg.render(views=["front"])\nprint(cg.budget())')
        self.assertTrue(k.run('cg.doc.undo(cells=1)')['ok'])
        self.assertEqual(srv.doc.face_delta, {})
        self.assertIn('cells that only rendered or measured are skipped', api_doc('doc.undo'))

    def test_T4_rerun_first_cell_keeps_edits(self):
        srv, k = self.kernel()
        k.run('cg.face.adjust(chin_height=3.0, brow_height=2.0)')
        before = srv.doc.face_delta
        r = k.run('cg.face.start_from()')
        self.assertTrue(r['ok'])
        self.assertEqual(srv.doc.face_delta, before)
        self.assertIn('are kept', r['text'])

    def test_T5_S19_rerun_runs_again_adjust_adds_and_says_so(self):
        """Spec v2 S19 (coordinator ruling): no skip. An exact repeat of the previous cell runs normally, so its
        adjust_* calls add again, and the result says so in one line; doc.undo(cells=1) takes the repeat back."""
        srv, k = self.kernel()
        k.run('d = {"chin_height": 3.0}')
        r1 = k.run('cg.face.adjust(**d)')
        self.assertTrue(r1['ok'])
        self.assertNotIn('adjust_* adds', r1['text'])
        r = k.run('cg.face.adjust(**d)')
        self.assertTrue(r['ok'])
        self.assertEqual(srv.doc.face_delta, {'face.adjust_chin_height': 6.0})
        warn = [x for x in r['text'].split('\n') if 'adjust_* adds' in x]
        self.assertEqual(len(warn), 1, r['text'])
        self.assertIn('same as the previous', warn[0])
        self.assertTrue(srv.verify_replay()[0])
        self.assertTrue(k.run('cg.doc.undo(cells=1)')['ok'])
        self.assertEqual(srv.doc.face_delta, {'face.adjust_chin_height': 3.0})

    def test_T5b_S19_result_does_not_depend_on_the_cell_text(self):
        """The same calls add the same way whether or not the text is identical (the old skip keyed on the exact text:
        a trailing newline turned 'skip' into 'sum'). Only the warning depends on the repeat."""
        srv, k = self.kernel()
        c = 'cg.face.adjust_nose_width(delta_mm=1.0)\ncg.face.adjust_jaw_width(delta_mm=1.0)'
        k.run(c)
        r_same = k.run(c)
        r_other = k.run(c + '\n')
        self.assertEqual(srv.doc.face_delta, {'face.adjust_nose_width': 3.0, 'face.adjust_jaw_width': 3.0})
        self.assertIn('adjust_* adds', r_same['text'])
        self.assertIn('2 face.adjust_* calls', r_same['text'])
        self.assertNotIn('adjust_* adds', r_other['text'])

    def test_S1_rerun_of_an_absolute_face_cell_gives_the_same_face(self):
        """Spec v2 S1 (coordinator ruling): face mixes are absolute (one slot per region, against the base), like
        start_from and fit_measured; re-running a cell of absolute calls gives the same face and no warning."""
        srv, k = self.kernel()
        fit = srv.sim.fit_args()
        c = ('cg.face.start_from()\n'
             f'cg._rpc.call("face.fit_measured", **{fit!r})\n'
             'cg.face.mix_region(region="nose", preset="pr0003", share=0.4)\n'
             'cg.face.mix_region(region="chin", preset="pr0007", share=0.25)')
        r1 = k.run(c)
        self.assertTrue(r1['ok'], r1['text'])
        doc1, scene1 = srv.doc.key(), srv.scene.key()
        r2 = k.run(c)
        self.assertTrue(r2['ok'], r2['text'])
        self.assertEqual((srv.doc.key(), srv.scene.key()), (doc1, scene1))
        self.assertNotIn('adjust_* adds', r2['text'])
        self.assertEqual(srv.doc.face_mix['nose']['share'], 0.4)
        self.assertTrue(srv.verify_replay()[0])

    def test_T6_grow_style_follows_api(self):
        srv, k = self.kernel()
        k.run('cg.hair.grow_style(style="mid_wavy")\ncg.hair.set_length(region="all", length_mm=300.0)\n'
              'cg.hair.set_lift(root_lift_mm=6.0)\ncg.hair.set_colour(melanin=0.5, redness=0.3)\n'
              'cg.hair.move_hairline(region="front", offset_mm=2.0)')
        r = k.run('from chargen.skills import hair_style\nhair_style(style="long_wavy", melanin=0.6)')
        self.assertTrue(r['ok'], r['text'])
        names = {kk[0] for kk in srv.doc.slots if kk[0].startswith('hair.')}
        self.assertNotIn('hair.set_length', names)                 # strand ops cleared (api.json v2)
        self.assertNotIn('hair.set_lift', names)
        self.assertIn('hair.set_colour', names)                    # colour and hairline calls stay
        self.assertIn('hair.move_hairline', names)
        note = [x for x in r['text'].split('\n') if 'clears the strand ops' in x]   # and the agent is told which
        self.assertEqual(len(note), 1, r['text'])                                     # (spec v2 S5 ruling)
        self.assertIn('hair.set_length', note[0])
        self.assertIn('hair.set_lift', note[0])
        self.assertNotIn('hair.set_colour', note[0].split('(')[0])
        self.assertIn('clears every strand op', api_doc('hair.grow_style'))
        self.assertTrue(srv.verify_replay()[0])

    def test_T7_one_meaning_per_verb(self):
        srv, k = self.kernel()
        self.assertFalse([n for n in LANG.prims if '.adjust_' in n and not n.startswith('face.')],
                         'only face deltas are called adjust_ (relative); the rest are set_ (absolute)')
        k.run('cg._rpc.call("skin.set_tone_offset", lighter_share=0.05)')
        k.run('cg._rpc.call("skin.set_tone_offset", lighter_share=0.05)')
        self.assertEqual([v for kk, v in srv.doc.slots.items() if kk[0] == 'skin.set_tone_offset'],
                         [{'lighter_share': 0.05}])
        k.run('cg.face.adjust_nose_width(delta_mm=0.5)')
        k.run('cg.face.adjust_nose_width(delta_mm=0.5)\n')          # another cell (different source)
        self.assertEqual(srv.doc.face_delta, {'face.adjust_nose_width': 1.0})

    def test_T8_image_from_discarded_branch_refused(self):
        srv, k = self.kernel()
        k.run('cg.doc.checkpoint(name="a")')
        k.run('cg.face.adjust(jaw_width=3.0)\nr2 = cg.render(views=["front"])')
        k.run('cg.doc.restore(name="a")')
        r = k.run('r3 = cg.render(views=["front"])\nprint(cg.measure.compare_edit(image_a=r2[0], image_b=r3[0]))')
        self.assertFalse(r['ok'])
        self.assertIn('no longer current', r['text'])

    def test_T9_p0_charged_and_refused_by_compare_shape(self):
        srv, k = self.kernel()
        r = k.run(f'r = cg.render(views={VIEWS3}, tier="P0")\nprint(cg.budget())')
        self.assertTrue(r['ok'])
        self.assertEqual(srv.used, 0.75)
        r = k.run('d = cg.measure.compare_shape(refs=cg.refs, renders=r)')
        self.assertFalse(r['ok'])
        self.assertIn('P0', r['text'])


class Transactions(unittest.TestCase):
    """Server rules behind the probes (in-process; the sandbox tests cover the process side)."""

    def setUp(self):
        self.srv = new_server()
        self.L = Local(self.srv)
        self.L.one('face.start_from')

    def tearDown(self):
        self.srv.close()

    def test_outside_transaction_refused_and_changes_nothing(self):
        s = self.srv
        snap = snapshot(s)
        r = s.handle('face.adjust_nose_width', {'delta_mm': 3.0}, client=self.L.tok)
        self.assertIn('no cell is running', r['error'])
        self.assertEqual(snapshot(s), snap)

    def test_wrong_client_refused(self):
        s, L = self.srv, self.L
        other = s.attach('other')
        L.begin()
        snap = snapshot(s)
        r = s.handle('face.adjust_chin_width', {'delta_mm': 1.0}, client=other)
        self.assertIn('not the running cell', r['error'])
        r = s.handle('face.adjust_chin_width', {'delta_mm': 1.0}, client=None)
        self.assertIn('not the running cell', r['error'])
        self.assertEqual(snapshot(s)[:-1], snap[:-1])
        self.assertIn('ok', L.h('face.adjust_jaw_width', delta_mm=1.0))
        res = s.end(False)
        self.assertEqual(s.doc.face_delta, {})
        self.assertIn('its 1 character call(s) were undone', res['notes'][-1])      # rules review B: only its own

    def test_failed_cell_restores_everything_but_the_budget(self):
        s, L = self.srv, self.L
        L.one('doc.checkpoint', name='keep')
        L.one('face.adjust_nose_width', delta_mm=1.0)
        snap = snapshot(s)
        used = s.used
        L.begin('bad')
        for c in (('face.adjust_jaw_width', {'delta_mm': 2.0}), ('doc.checkpoint', {'name': 'x'}),
                  ('doc.undo', {'cells': 1}), ('doc.restore', {'name': 'keep'}), ('render', {'views': ['front']}),
                  ('hair.grow_style', {'style': 'mid_wavy'}), ('env.add_light', {'kind': 'lamp', 'azimuth_deg': 10.0,
                                                                                  'power_w': 5.0})):
            self.assertIn('ok', s.handle(c[0], c[1], client=L.tok), c)
        s.end(False)
        after = snapshot(s)
        self.assertEqual(after[:3], snap[:3])                        # document, scene, line
        self.assertGreater(after[3], snap[3])                        # version ids of the failed cell are never reused
        self.assertEqual(after[8:10], snap[8:10])                    # checkpoints, undo stack
        self.assertEqual(s.used, used + 1)                           # renders stay charged
        self.assertIsNone(s.tx)

    def test_refused_calls_change_nothing(self):
        s, L = self.srv, self.L
        L.begin()
        bad = [('face.adjust_nose_width', {'delta_mm': 'x'}), ('face.adjust_nose_width', {}),
               ('hair.grow_style', {'style': 'no_such_style'}), ('top.set_colour', {'name': 'navy\n'}),
               ('env.remove_light', {'name': 'light9'}), ('doc.restore', {'name': 'nope'}),
               ('doc.undo', {'cells': 5}), ('render', {'tier': 'P9'}), ('zoom', {'image': 'r99', 'part': 'nose'}),
               ('measure.hair', {'image': 'zz'}), ('nope.call', {}), ('face.adjust_nose_width', {'Delta': 1.0}),
               ('face.fit_measured', {}), ('render', {'views': ['front'] * 9}), ('show', {'images': 'x' * 70})]
        for n, kw in bad:
            snap = snapshot(s)
            r = s.handle(n, kw, client=L.tok)
            self.assertIn('error', r, n)
            self.assertLessEqual(len(r['error']), S.MAX_ERROR_CHARS)
            self.assertEqual(snapshot(s)[:-1], snap[:-1], n)
        s.end(True)
        self.assertEqual(s.internal_errors, [])

    def test_undo_only_cell_pushes_nothing(self):
        s, L = self.srv, self.L
        L.one('face.adjust_nose_width', delta_mm=1.0)
        L.one('face.adjust_jaw_width', delta_mm=1.0)
        n = len(s.undo_stack)
        L.one('doc.undo', cells=1)
        self.assertEqual(len(s.undo_stack), n - 1)

    def test_undo_then_edit_in_one_cell_is_one_step(self):
        s, L = self.srv, self.L
        L.one('face.adjust_nose_width', delta_mm=1.0)
        L.cell([('doc.undo', {'cells': 1}), ('face.adjust_jaw_width', {'delta_mm': 1.0})])
        self.assertEqual(s.doc.face_delta, {'face.adjust_jaw_width': 1.0})
        L.one('doc.undo', cells=1)
        self.assertEqual(s.doc.face_delta, {})                       # back to before the jaw edit

    def test_stale_stamp_refused_and_fresh_accepted(self):
        s, L = self.srv, self.L
        L.begin()
        r = L.h('render', views=['match:ref1'])
        m = L.h('measure.compare_shape', refs=['ref1'], renders=[r['ok'][0]['image_id']])
        v = m['basis']
        L.h('face.adjust_nose_width', delta_mm=0.4)
        s.end(True)
        L.begin()
        r = L.h('face.adjust_nose_width', basis={'delta_mm': [v]}, delta_mm=0.3)
        self.assertIn('count that edit twice', r['error'])
        r = L.h('face.adjust_jaw_width', basis={'delta_mm': [v]}, delta_mm=0.3)
        self.assertIn('ok', r)
        r = L.h('face.adjust_jaw_width', basis={'delta_mm': ['x']}, delta_mm=0.3)
        self.assertIn('malformed', r['error'])
        s.end(True)

    def test_stamped_floats_keep_the_oldest_basis(self):
        from chargen._session import Stamped, _split
        a, b = Stamped(1.5, 7), Stamped(2.0, 3)
        self.assertEqual((a + b).basis, 3)
        self.assertEqual((-a).basis, 7)
        self.assertEqual((a * 2).basis, 7)
        self.assertEqual((2 - a).basis, 7)
        self.assertNotIsInstance(float(a), Stamped)
        plain, basis = _split({'x': a + b, 'y': [a, 1.0], 'z': 1.0})
        self.assertEqual(basis, {'x': [3], 'y': [7]})
        self.assertIs(type(plain['x']), float)

    def test_labels_equal_dict_keys(self):
        s, L = self.srv, self.L
        L.begin()
        r = L.h('render', views=['match:ref1', 'match:ref2'])
        ids = [d['image_id'] for d in r['ok']]
        outs = [L.h('measure.compare_shape', refs=['ref1', 'ref2'], renders=ids),
                L.h('measure.compare_edit', image_a=ids[0], image_b=ids[0]),
                L.h('measure.hair', image='ref1'), L.h('measure.skin_colour', image=ids[0], region='cheeks')]
        s.end(True)
        for o in outs:
            v, text = o['ok']['value'], o['ok']['text']
            rows = list(v.values())
            nested = all(isinstance(x, dict) for x in rows)
            keys = set(v) | ({k for x in rows for k in x} if nested else set())
            labels = set(re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=', text))
            self.assertTrue(labels <= keys, (labels - keys, text))
            for f, x in v.items():
                if nested:
                    self.assertIn(f + ':', text)
                    for k2, y in x.items():
                        self.assertIn(k2, text)
                elif not isinstance(x, bool):
                    self.assertIn(f + '=', text)
            m = re.search(r'numbers: ([a-z_ ]+?)(;|$)', text, re.M)
            if m:
                self.assertTrue(set(m.group(1).split()) <= keys)

    def test_repeat_warning_needs_the_same_head(self):
        """The warning is for a repeat on the face the cell made: after another change or an undo, a repeat adds once
        more as always but is not called a repeat; a failed repeat changes nothing and leaves the next one warned."""
        s, L = self.srv, self.L
        src = 'cg.face.adjust_nose_width(delta_mm=1.0)'
        nose = [('face.adjust_nose_width', {'delta_mm': 1.0})]
        L.cell(nose, source=src)
        L.one('face.adjust_jaw_width', delta_mm=1.0)                  # the head moved on
        _, end = L.cell(nose, source=src)
        self.assertEqual(s.doc.face_delta['face.adjust_nose_width'], 2.0)
        self.assertFalse(any('adjust_* adds' in n for n in end['notes']))
        L.cell(nose, source=src, ok=False)                            # a failed repeat: undone, no warning needed
        _, end = L.cell(nose, source=src)
        self.assertEqual(s.doc.face_delta['face.adjust_nose_width'], 3.0)
        self.assertTrue(any('adjust_* adds' in n for n in end['notes']))
        L.one('doc.undo', cells=1)
        _, end = L.cell(nose, source=src)                             # after an undo the head is the old one
        self.assertFalse(any('adjust_* adds' in n for n in end['notes']))
        L.cell([('render', {'views': ['front'], 'tier': 'P0'})], source='r = cg.render()')     # changes nothing
        _, end = L.cell(nose, source=src)
        self.assertTrue(any('adjust_* adds' in n for n in end['notes']))
        self.assertEqual(s.doc.face_delta['face.adjust_nose_width'], 4.0)

    def test_failed_first_run_then_run_has_no_warning(self):
        s, L = self.srv, self.L
        nose = [('face.adjust_nose_width', {'delta_mm': 1.0})]
        L.cell(nose, source='x', ok=False)
        _, end = L.cell(nose, source='x')
        self.assertEqual(s.doc.face_delta['face.adjust_nose_width'], 1.0)
        self.assertFalse(any('adjust_* adds' in n for n in end['notes']))

    def test_S19_light_repeat_runs_and_says_add_light_adds(self):
        """Graphics review 2: env.add_light adds too, so a repeated light cell adds a second light and gets the note."""
        s, L = self.srv, self.L
        src = 'cg.env.add_light(kind="lamp", azimuth_deg=30.0, power_w=10.0)'
        light = [('env.add_light', {'kind': 'lamp', 'azimuth_deg': 30.0, 'power_w': 10.0})]
        _, e1 = L.cell(light, source=src)
        self.assertFalse(any('same as the previous' in n for n in e1['notes']), e1['notes'])
        _, e2 = L.cell(light, source=src)
        self.assertEqual(sum(1 for k in s.doc.slots if k[0] == 'env.add_light'), 2)
        warn = [n for n in e2['notes'] if 'same as the previous' in n]
        self.assertEqual(len(warn), 1, e2['notes'])
        self.assertIn('add_light adds', warn[0])
        self.assertIn('1 env.add_light call added a light again', warn[0])
        self.assertNotIn('adjust_*', warn[0])
        both = light + [('face.adjust_nose_width', {'delta_mm': 1.0})]
        src2 = src + '\ncg.face.adjust_nose_width(delta_mm=1.0)'
        L.cell(both, source=src2)
        _, e3 = L.cell(both, source=src2)
        warn = [n for n in e3['notes'] if 'same as the previous' in n]
        self.assertEqual(len(warn), 1, e3['notes'])
        self.assertIn('adjust_* and add_light add', warn[0])
        self.assertIn('1 face.adjust_* call moved the face again and 1 env.add_light call added a light again', warn[0])
        self.assertTrue(s.verify_replay()[0])


class XmlRepeat(unittest.TestCase):
    """Graphics review 2: the XML form passes each tool call (name and arguments) as the cell's source, so an exact
    repeat of an adding call gets the same S19 note as a repeated python cell; other arguments are no repeat."""

    def setUp(self):
        import chargen
        from harness import XmlTools
        self.srv = new_server()
        self.X = XmlTools(self.srv, chargen)
        r = self.X.call('face.start_from', {})
        self.assertNotIn('error', r['text'])

    def tearDown(self):
        self.srv.close()

    def test_xml_adjust_repeat_gets_the_note(self):
        X, s = self.X, self.srv
        r1 = X.call('face.adjust_nose_width', {'delta_mm': 1.0})
        self.assertNotIn('same as the previous', r1['text'])
        r2 = X.call('face.adjust_nose_width', {'delta_mm': 1.0})
        self.assertEqual(s.doc.face_delta['face.adjust_nose_width'], 2.0)
        self.assertEqual(r2['text'].count('same as the previous'), 1, r2['text'])
        self.assertIn('adjust_* adds', r2['text'])
        r3 = X.call('face.adjust_nose_width', {'delta_mm': 0.5})
        self.assertNotIn('same as the previous', r3['text'])
        self.assertEqual(s.doc.face_delta['face.adjust_nose_width'], 2.5)

    def test_xml_light_repeat_gets_the_note(self):
        X, s = self.X, self.srv
        a = {'kind': 'lamp', 'azimuth_deg': 30.0, 'power_w': 10.0}
        r1 = X.call('env.add_light', dict(a))
        self.assertNotIn('same as the previous', r1['text'])
        r2 = X.call('env.add_light', dict(a))
        self.assertEqual(sum(1 for k in s.doc.slots if k[0] == 'env.add_light'), 2)
        self.assertIn('same as the previous', r2['text'])
        self.assertIn('add_light adds', r2['text'])


if __name__ == '__main__':
    unittest.main()
