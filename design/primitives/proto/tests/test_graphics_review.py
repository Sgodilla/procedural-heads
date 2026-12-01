"""Graphics review 1, problem 1 (exact replay) as regression tests: the replay probe cases A-H
(graphics_review1_checks/replay_probe.py), the script probe (script_probe.py), the canonical file's parser, fit_measured
(api.json v2), submit, and X1: random legal call sequences (with failed cells, undo, restore and scripts) must export
and replay to the same document AND the same live scene."""
import os
import random
import re
import tempfile
import unittest

from common import FEATURES, LANG, Local, S, SD, SandboxCase, TestSim, new_server, snapshot

import catalogue


def replay_case(test, calls_per_cell):
    s = new_server()
    L = Local(s)
    for cell in calls_per_cell:
        r, end = L.cell(cell)
        for x in r:
            test.assertIn('ok', x, (cell, x))
    same, detail, text = s.verify_replay()
    test.assertTrue(same, detail)
    return s, text


class ReplayProbe(unittest.TestCase):
    def test_A_two_edits_summing_past_the_per_call_range(self):
        R = LANG.prims['face.adjust_face_width_cheekbones']['delta_mm']['range'][1]
        s, text = replay_case(self, [[('face.start_from', {})],
                                     [('face.adjust_face_width_cheekbones', {'delta_mm': 6.0})],
                                     [('face.adjust_face_width_cheekbones', {'delta_mm': 6.0})]])
        vals = [float(v) for v in re.findall(r'adjust_face_width_cheekbones\(delta_mm=([-0-9.e]+)\)', text)]
        self.assertEqual(len(vals), 2)                                  # never merged into one call
        self.assertTrue(all(abs(v) <= R for v in vals))
        self.assertAlmostEqual(s.doc.face_delta['face.adjust_face_width_cheekbones'], R)

    def test_B_remove_brows_then_shape(self):
        s, text = replay_case(self, [[('face.start_from', {})], [('brows.remove', {})],
                                     [('brows.set_shape', {'raise_mm': 1.0, 'arch_mm': 2.0, 'tail_drop_mm': 0.0})]])
        self.assertNotIn('brows.remove', text)
        self.assertIn('brows.set_shape', text)

    def test_C_remove_top_then_colour(self):
        s, text = replay_case(self, [[('face.start_from', {})], [('top.remove', {})],
                                     [('top.set_colour', {'name': 'navy'})]])
        self.assertNotIn('top.remove', text)

    def test_C2_set_then_remove_keeps_only_the_mark(self):
        s, text = replay_case(self, [[('face.start_from', {})],
                                     [('top.set_colour', {'name': 'navy'})], [('top.remove', {})]])
        self.assertIn('top.remove', text)
        self.assertNotIn('set_colour', text)

    def test_D_remove_beard_then_shadow(self):
        s, text = replay_case(self, [[('face.start_from', {})], [('beard.remove', {})],
                                     [('beard.set_shadow', {'strength': 0.3, 'reach_mm': 2.0, 'blur_mm': 1.0})]])
        self.assertNotIn('beard.remove', text)

    def test_E_second_mix_of_a_region_replaces_the_first(self):
        s, text = replay_case(self, [[('face.start_from', {})],
                                     [('face.mix_region', {'region': 'nose', 'preset': 'pr0003', 'share': 0.5})],
                                     [('face.mix_region', {'region': 'nose', 'preset': 'pr0007', 'share': 0.5})]])
        self.assertEqual(text.count('mix_region'), 1)
        self.assertIn('pr0007', text)

    def test_F_reset_then_mix(self):
        s, text = replay_case(self, [[('face.start_from', {})],
                                     [('face.reset_region', {'region': 'nose'})],
                                     [('face.mix_region', {'region': 'nose', 'preset': 'pr0003', 'share': 0.5})]])
        self.assertIn('pr0003', text)

    def test_G_mix_then_adjust(self):
        s, text = replay_case(self, [[('face.start_from', {})],
                                     [('face.mix_region', {'region': 'nose', 'preset': 'pr0003', 'share': 0.5})],
                                     [('face.adjust_nose_width', {'delta_mm': 2.0})]])
        self.assertLess(text.index('mix_region'), text.index('adjust_nose_width'))

    def test_G2_adjust_then_mix_gives_the_same_face(self):
        a, _ = replay_case(self, [[('face.start_from', {})],
                                  [('face.mix_region', {'region': 'nose', 'preset': 'pr0003', 'share': 0.5})],
                                  [('face.adjust_nose_width', {'delta_mm': 2.0})]])
        b, _ = replay_case(self, [[('face.start_from', {})],
                                  [('face.adjust_nose_width', {'delta_mm': 2.0})],
                                  [('face.mix_region', {'region': 'nose', 'preset': 'pr0003', 'share': 0.5})]])
        self.assertEqual(a.scene.key(), b.scene.key())                 # deltas apply on top of the mixes

    def test_H_set_length_top_then_all(self):
        s, text = replay_case(self, [[('face.start_from', {})],
                                     [('hair.grow_style', {'style': 'mid_wavy', 'seed': 1})],
                                     [('hair.set_length', {'region': 'top', 'length_mm': 100.0})],
                                     [('hair.set_length', {'region': 'all', 'length_mm': 500.0})]])
        self.assertNotIn('region="top"', text)
        self.assertIn('region="all"', text)

    def test_H2_all_then_region(self):
        s, text = replay_case(self, [[('face.start_from', {})],
                                     [('hair.grow_style', {'style': 'mid_wavy'})],
                                     [('hair.comb', {'region': 'all', 'strength': 0.5})],
                                     [('hair.comb', {'region': 'top', 'direction_deg': 90.0})]])
        self.assertLess(text.index('region="all"'), text.index('region="top"'))

    def test_thinning_layers_kept(self):
        s, text = replay_case(self, [[('face.start_from', {})],
                                     [('hair.grow_style', {'style': 'short_straight'})],
                                     [('hair.thin', {'region': 'crown', 'share': 0.55}),
                                      ('hair.thin', {'region': 'top', 'share': 0.3}),
                                      ('hair.thin', {'region': 'all', 'share': 0.1})]])
        self.assertEqual(text.count('hair.thin'), 3)

    def test_makeup_remove_product(self):
        s, text = replay_case(self, [[('face.start_from', {})],
                                     [('makeup.set_lips', {'colour': 'lip_red'}),
                                      ('makeup.set_blush', {'colour': 'blush_rose'})],
                                     [('makeup.remove', {'product': 'lips'})]])
        self.assertNotIn('set_lips', text)
        self.assertIn('set_blush', text)


class FitMeasured(unittest.TestCase):
    def setUp(self):
        self.srv = new_server()
        self.L = Local(self.srv)
        self.args = self.srv.sim.fit_args()

    def tearDown(self):
        self.srv.close()

    def test_needs_a_start(self):
        self.assertIn('start_from', self.L.one('face.fit_measured', **self.args)['error'])

    def test_absolute_idempotent_clears_deltas_keeps_mixes(self):
        s, L = self.srv, self.L
        L.one('face.start_from')
        L.one('face.mix_region', region='nose', preset='pr0003', share=0.5)
        L.one('face.adjust_jaw_width', delta_mm=1.0)
        r, end = L.cell([('face.fit_measured', self.args)])
        self.assertIn('ok', r[0])
        self.assertTrue(any('cleared 1 face deltas' in n for n in end['notes']))
        self.assertEqual(s.doc.face_delta, {})
        self.assertIn('nose', s.doc.face_mix)
        v, undo = s.version, len(s.undo_stack)
        L.one('face.fit_measured', **self.args)
        self.assertEqual((s.version, len(s.undo_stack)), (v, undo))     # the same fit again: no change
        L.one('face.adjust_nose_width', delta_mm=0.5)
        text = s.export_text()
        order = [text.index(x) for x in ('start_from', 'fit_measured', 'mix_region', 'adjust_nose_width')]
        self.assertEqual(order, sorted(order))
        self.assertTrue(s.verify_replay()[0])
        L.one('doc.undo', cells=1)
        L.one('doc.undo', cells=1)
        self.assertEqual(s.doc.face_delta, {'face.adjust_jaw_width': 1.0})   # undo brings the deltas back

    def test_stale_fit_arguments_refused(self):
        """fit_measured arguments measured on a state a failed cell made are refused, also after later edits (version
        ids are never reused, so the old stamp cannot name a new state). Arguments measured on a state that is current
        again (measured before the failed cell's edit) are still a measurement of this state and are accepted."""
        s, L = self.srv, self.L
        L.one('face.start_from')
        L.begin()
        r = L.h('render', views=['match:ref1'])
        m0 = L.h('measure.compare_shape', refs=['ref1'], renders=[r['ok'][0]['image_id']])
        L.h('face.adjust_jaw_width', delta_mm=1.0)
        r = L.h('render', views=['match:ref1'])
        m1 = L.h('measure.compare_shape', refs=['ref1'], renders=[r['ok'][0]['image_id']])
        s.end(False)                                                     # the cell failed: its edit is undone
        L.one('face.adjust_nose_width', delta_mm=0.5)                    # a new state (it must get a new id)
        L.one('face.adjust_nose_width', delta_mm=0.5)
        fa = m1['ok']['value']['fit_args']
        L.begin()
        e = L.h('face.fit_measured', basis={k: [m1['basis']] for k in fa}, **fa)
        s.end(True)
        self.assertIn('no longer current', e.get('error', ''), e)
        L.one('doc.undo', cells=2)                                       # back on the state m0 measured
        fa = m0['ok']['value']['fit_args']
        L.begin()
        r = L.h('face.fit_measured', basis={k: [m0['basis']] for k in fa}, **fa)
        s.end(True)
        self.assertIn('ok', r, r)


class ScriptsAndSubmit(SandboxCase):
    def test_script_probe_one_call_script_refused(self):
        from harness import Workspace
        srv, k = self.kernel()
        for c in ['cg.face.adjust_nose_width(delta_mm=2.0)',
                  'cg.brows.set_shape(raise_mm=1.0, arch_mm=2.0, tail_drop_mm=0.0)',
                  'cg.hair.grow_style(style="mid_wavy", seed=1)']:
            self.assertTrue(k.run(c)['ok'])
        before = srv.doc.program(SD.CHAR_NS)
        ws = Workspace(srv)
        ws.write('/work/fix_hair.py', 'import chargen as cg\ncg.hair.set_length(region="all", length_mm=300.0)\n')
        out = ws.bash('python /work/fix_hair.py')['text']
        self.assertIn('refused', out)
        self.assertEqual(srv.doc.program(SD.CHAR_NS), before)
        ws.write('/work/nose.py', 'import chargen as cg\ncg.face.adjust_nose_width(delta_mm=1.0)\n')   # no hair op
        out = ws.bash('python /work/nose.py')['text']
        self.assertIn('has no face.start_from', out)
        self.assertEqual(srv.doc.program(SD.CHAR_NS), before)
        ws.write('/work/b.py', 'import chargen as cg\ncg.face.start_from()\n'
                               'cg.hair.set_length(region="all", length_mm=300.0)\n')
        out = ws.bash('python /work/b.py')['text']
        self.assertIn('without growing a style', out)
        self.assertEqual(srv.doc.program(SD.CHAR_NS), before)
        ws.write('/work/c.py', 'import chargen as cg\ncg.face.start_from()\n'
                               'cg.hair.grow_style(style="long_wavy")\n')
        out = ws.bash('python /work/c.py')['text']
        self.assertIn('were dropped', out)
        self.assertNotIn('adjust_nose_width', srv.export_text())
        self.assertTrue(srv.verify_replay()[0])

    def test_script_that_raises_changes_nothing(self):
        from harness import Workspace
        srv, k = self.kernel()
        before = srv.doc.key()
        ws = Workspace(srv)
        ws.write('/work/x.py', 'import chargen as cg\ncg.face.start_from()\nraise SystemExit(0)\n')
        ws.bash('python /work/x.py')
        self.assertEqual(srv.doc.key(), before)

    def test_submit_ends_open_cell_kills_kernel_and_replays(self):
        srv, k = self.kernel()
        k.run('cg.face.adjust_nose_width(delta_mm=1.0)')
        pid = k.child.proc.pid
        srv.begin('dangling', client=k.child.token)
        srv.handle('face.adjust_jaw_width', {'delta_mm': 2.0}, client=k.child.token)
        text, same, msg = srv.submit()
        self.assertTrue(same, msg)
        self.assertNotIn('jaw_width', text)                               # the open cell was undone first
        self.assertIsNone(k.child)
        self.assertFalse(os.path.exists(f'/proc/{pid}/cmdline') and open(f'/proc/{pid}/cmdline', 'rb').read())
        self.assertIn('over', k.run('print(1)')['text'])
        self.assertIn('error', srv.handle('budget', {}, client='x'))


class CanonicalFile(unittest.TestCase):
    def test_parser_takes_literal_calls_only_and_never_executes(self):
        marker = os.path.join(tempfile.mkdtemp(prefix='cgparse-'), 'pwned')
        head = 'import chargen as cg\n'
        bad = [f'import os\nopen({marker!r}, "w")\n', head + f'open({marker!r}, "w")\n',
               head + f'cg.face.adjust_nose_width(delta_mm=__import__("os").system("touch {marker}"))\n',
               head + 'cg.face.adjust_nose_width(delta_mm=float("1"))\n', head + 'x = 1\n',
               head + 'cg.face.adjust_nose_width(1.0)\n', head + 'cg.face.adjust_nose_width(**{"delta_mm": 1})\n',
               head + 'cg.face.x.adjust_nose_width(delta_mm=1.0)\n', head + 'cg.top.set_colour(name=f"navy")\n',
               head + 'cg.face.adjust_nose_width(delta_mm=(lambda: 1)())\n', head + 'import os\n',
               head + 'cg.env.add_light(gel_rgb=[[1.0]])\n', head + 'cg.env.add_light(gel_rgb=[1.0] * 9)\n',
               head + 'cg.top.set_colour(name={"a": 1})\n', head + 'cg.face.adjust_nose_width(delta_mm=1, delta_mm=2)\n',
               'import chargen\n', 'x' * (SD.MAX_FILE_CHARS + 1)]
        for text in bad:
            with self.assertRaises((ValueError, SyntaxError), msg=text[:80]):
                SD.parse_program(text)
        self.assertFalse(os.path.exists(marker))
        ok = SD.parse_program(head + '# a comment\ncg.face.adjust_nose_width(delta_mm=-1.5)\n'
                                     'cg.env.add_light(kind="lamp", gel_rgb=[1.0, 0.9, 0.8], power_w=5)\n')
        self.assertEqual(ok[0], ('face.adjust_nose_width', {'delta_mm': -1.5}))

    def test_export_keeps_every_face_edit_in_order(self):
        s = new_server()
        L = Local(s)
        L.one('face.start_from')
        seq = [('face.adjust_nose_width', 1.0), ('face.adjust_jaw_width', -0.5), ('face.adjust_nose_width', 0.7)]
        for n, d in seq:
            L.one(n, delta_mm=d)
        calls = SD.parse_program(s.export_text())
        self.assertEqual([(n, kw['delta_mm']) for n, kw in calls if n.startswith('face.adjust')], seq)
        s.close()


# --------------------------------------------------------------------------------------------- X1 property test
def gen_value(a, rng):
    r, t, d = a.get('range'), a.get('type'), a.get('default')
    if isinstance(r, list) and r and all(isinstance(x, str) for x in r):
        return rng.choice(r)
    if t == 'bool':
        return rng.random() < 0.5
    if isinstance(r, list) and len(r) == 2 and all(isinstance(x, (int, float)) for x in r):
        lo, hi = r
        if t == 'int':
            return rng.randint(int(lo), int(min(hi, lo + 1000)))
        if t and t.startswith('list'):
            return [round(rng.uniform(lo, hi), 3) for _ in range(3)]
        v = round(rng.uniform(lo, hi), 3)
        return 0.0 if rng.random() < 0.05 and lo <= 0 <= hi else v
    return d


def gen_call(srv, rng, names):
    name = rng.choice(names)
    A = LANG.prims[name]
    kw = {}
    for k, a in A.items():
        kind = catalogue.ARG_KIND.get((name, k))
        required = a.get('default') is None and (name, k) not in S.OPTIONAL_DESPITE_NO_DEFAULT
        if not required and rng.random() < 0.5:
            continue
        if kind:
            kw[k] = rng.choice(sorted(srv.catalogue[kind])[:40])
        elif name == 'env.remove_light' and k == 'name':
            kw[k] = rng.choice(sorted(srv.doc.lights()) or ['light1'])
        else:
            v = gen_value(a, rng)
            if v is None or (isinstance(v, str) and a.get('type') == 'float'):
                if required:
                    return None
                continue
            kw[k] = v
    if name == 'face.fit_measured':
        kw = {k: round(v * rng.uniform(0.98, 1.02), 3) if not k.endswith('_se_mm') else v
              for k, v in srv.sim.fit_args().items()}
    return name, kw


class X1_Replay(unittest.TestCase):
    """Random legal sequences: export, parse, replay in a fresh server; the document and the scene must match.
    A failed cell must restore the exact state it started from."""

    def test_X1_random_sequences_replay_exactly(self):
        rng = random.Random(20261111)
        prims = [n for n in LANG.prims if n not in LANG.gen_only and n.split('.')[0] in SD.CHAR_NS + SD.SHOT_NS]
        hot = ['face.adjust_' + f for f in FEATURES[:6]] + ['face.mix_region', 'face.reset_region',
                                                           'face.fit_measured', 'face.start_from', 'hair.grow_style',
                                                           'hair.set_length', 'hair.comb', 'hair.thin', 'hair.remove',
                                                           'brows.remove', 'beard.remove', 'top.remove',
                                                           'makeup.remove', 'env.add_light', 'env.remove_light',
                                                           'beard.set_length', 'beard.grow_style']
        hot = [n for n in hot if n in LANG.prims]
        n_seq, n_calls, n_checks = 120, 0, 0
        for i in range(n_seq):
            s = new_server(budget=10 ** 6)
            L = Local(s)
            rng.choice([0, 1])                     # an unused draw: keeps the fuzz stream
            L.one('face.start_from')
            for c in range(rng.randint(5, 40)):
                kind = rng.random()
                if kind < 0.08:
                    L.one('doc.checkpoint', name=rng.choice(['a', 'b', 'c']))
                    continue
                if kind < 0.14:
                    L.one('doc.restore', name=rng.choice(['a', 'b', 'c']))
                    continue
                if kind < 0.22:
                    L.one('doc.undo', cells=rng.randint(1, 3))
                    continue
                calls = []
                for _ in range(rng.randint(1, 6)):
                    g = gen_call(s, rng, hot if rng.random() < 0.6 else prims)
                    if g:
                        calls.append(g)
                script = rng.random() < 0.05
                if script:
                    calls = [('face.start_from', {})] + calls
                fail = rng.random() < 0.15
                before = snapshot(s)
                L.cell(calls, ok=not fail, script=script, source=None if script else repr(calls))
                n_calls += len(calls)
                if fail:
                    after = snapshot(s)
                    self.assertEqual(after[:3], before[:3])
                    self.assertGreaterEqual(after[3], before[3])                # version ids are never reused
                    self.assertEqual(after[8:10], before[8:10])
                if rng.random() < 0.2:
                    same, detail, text = s.verify_replay()
                    n_checks += 1
                    self.assertTrue(same, f'sequence {i}: {detail}\n{text[-1500:]}')
            same, detail, text = s.verify_replay()
            n_checks += 1
            self.assertTrue(same, f'sequence {i}: {detail}\n{text[-1500:]}')
            self.assertEqual(s.internal_errors, [], i)
            s.close()
        self.assertGreater(n_calls, 5000)
        self.assertGreater(n_checks, n_seq)


class E2E(SandboxCase):
    def test_replay_through_the_kernel(self):
        srv, k = self.kernel()
        for c in ('cg.face.mix_region(region="nose", preset="pr0003", share=0.5)',
                  'cg.face.adjust_nose_width(delta_mm=2.0)', 'cg.hair.grow_style(style="mid_wavy")',
                  'cg.hair.set_length(region="all", length_mm=300.0)', 'cg.brows.remove()',
                  'cg.brows.set_shape(raise_mm=1.0)', 'cg.makeup.set_lips(colour="lip_red")'):
            r = k.run(c)
            self.assertTrue(r['ok'], r['text'])
        text, same, msg = srv.submit()
        self.assertTrue(same, msg)


if __name__ == '__main__':
    unittest.main()
