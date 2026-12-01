"""Expressions in the task lists, pure: the switch (r2/expr_switch.py) and what follows it, the truth a
build takes from a record's shots, the planted expression faults, the cannot-do rows, the oracle's expression step.
Runs with the switch off and on: the on-only cases are skipped when it is off. No server, no Blender, no data.

    R2_TEST_TMP=<an ext4 folder> nice -n 19 <the lfm3-probe venv>/bin/python -I -B \\
        design/primitives/r2/tests/test_expr_tasks.py
"""
import ast
import hashlib
import importlib.util
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('r2_testlib', os.path.join(HERE, 'r2_testlib.py'))
T = importlib.util.module_from_spec(_spec)
sys.modules['r2_testlib'] = T
_spec.loader.exec_module(T)
T.require_lfm3()           # r2 loads only with the LFM3 tokenizer and chat template

F, O, XS, WX, HX, W = T.load_r2('r2.families_r3a', 'r2.oracle_r2', 'r2.expr_switch', 'r2.words_expr', 'r2.help_expr',
                                'r2.words_r3b')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(ROOT, 'runner'))
sys.path.insert(0, os.path.join(ROOT, 'scene_server'))
import r3a_expr as X  # noqa: E402
from exprlib import table as TB  # noqa: E402
ON = bool(XS.ON)
OFF_SYSTEM = '89bd8d786ae09c5113d74a3b7992c69bb28b2d9284cafb5a058e92ef0c83518c'    # main d4ed76d's system text
OFF_VIEW = 'c231e399b6b33ed76dcb190bd53da0186aec14f2fdbe0b6f315310b88b3e3ac9'      # main d4ed76d's view manifest


def shot(ref, name=None, k=0.5, call='expr.set'):
    s = {'ref': ref, 'shot': 's' + ref[3:], 'expression': name or 'neutral'}
    if name:
        s['expr'] = {'calls': [[call, {'name': name, 'intensity': k}]]}
    return s


class Switch(unittest.TestCase):
    def test_the_off_text_and_view_are_the_ones_before(self):
        self.assertEqual(hashlib.sha256(F.system_text_r3a(expr=False).encode()).hexdigest(), OFF_SYSTEM)
        self.assertEqual(F.H.manifest_sha256(F.H.build(expr=False)), OFF_VIEW)

    def test_the_tree_fits_its_switch(self):
        self.assertEqual(F.system_r3a()['text'], F.system_text_r3a())          # the file, R-1 scan and measures too
        self.assertEqual(F.H.check(), [])
        text = F.system_text_r3a()
        self.assertEqual('cg.expr.set(' in text, ON)
        self.assertEqual('expressions, a beard' in text, not ON)

    def test_the_on_text_and_view_pass_the_label_scan(self):
        self.assertEqual(F.r1_hits(F.system_text_r3a(expr=True)), [])
        view = F.H.build(expr=True)
        tree = ast.parse(view['expr.py'].decode())                 # what help() prints: the docstrings
        docs = [ast.get_docstring(n) or '' for n in [tree] + [n for n in tree.body if isinstance(n, ast.FunctionDef)]]
        self.assertEqual(len(docs), 6)
        self.assertEqual(F.r1_hits('\n'.join(docs)), [])
        self.assertEqual([n.name for n in tree.body if isinstance(n, ast.FunctionDef)],
                         ['set', 'blink', 'open_jaw', 'set_gaze', 'reset'])
        self.assertIn(b'expr.set(name=expression', view['skills/light.py'])
        self.assertIn(b'cg.expr', view['__init__.py'])

    def test_one_list_of_names(self):
        names = tuple(TB.NAMES)
        self.assertEqual((tuple(WX.NAMES), tuple(HX.NAMES), tuple(n for n, _ in X.EXPR_SHARES)), (names,) * 3)
        self.assertEqual(sorted(n for kind in F.EXPR_KINDS for n in kind), sorted(names))
        self.assertEqual(set(WX.SET), set(names))
        self.assertEqual(F.EXPR_CAP, X.EXPR_CAPS)
        for n in names:
            self.assertIn(n, F.system_text_r3a(expr=True))


class Rows(unittest.TestCase):
    def test_a_shots_expression_rows(self):
        self.assertEqual(F.shot_expr(shot('ref1')), [])
        want = [['expr.set', {'name': 'sad', 'intensity': 0.4}]]
        self.assertEqual(F.shot_expr(shot('ref2', 'sad', 0.4)), want)
        self.assertEqual(F.shot_expr(shot('ref2', 'sad', 0.4, call='expr.set_preset')), want)   # the first block's name
        for bad in (dict(shot('ref2', 'sad'), expression='neutral'), dict(shot('ref2', 'sad'), expression='smile'),
                    shot('ref2', 'sad', 0.0), shot('ref2', 'sad', 1.2), shot('ref2', 'sad', call='expr.blink'),
                    dict(shot('ref2'), expression='sad')):
            with self.assertRaises(F.BuildError):
                F.shot_expr(bad)

    def test_cannot_do_rows(self):
        rows = W.IMPOSSIBLE + W.IMPOSSIBLE_MORE
        got = F.impossible(rows)
        if not ON:
            self.assertIs(got, rows)
            return
        self.assertEqual(len(got), len(rows) - len(WX.SERVED))
        self.assertFalse([r for r in got if r[1] == 'expressions' or r[0] in WX.SERVED])
        self.assertEqual(dict(got)['a wink'], 'a one-eyed wink')
        self.assertTrue(WX.SERVED <= {x for x, _ in rows})

    def test_planted_faults_stay_inside_the_draw_and_show(self):
        self.assertEqual(F.expr_fault_options(random.Random(1), {}), [])
        self.assertEqual(set(F.EXPR_SEEN), {'close', 'threequarter'})
        names = {n for n, _ in X.EXPR_SHARES}
        for cls, t in F.EXPR_SEEN.items():
            self.assertLessEqual(set(t['strength']), names)
            self.assertEqual(set(t['wrong']), names)
            self.assertTrue(all(set(v) <= names - {n} for n, v in t['wrong'].items()))
        planted = {'close': 0, 'threequarter': 0}
        for view, cls in ((None, 'close'), ([None, 'face'], 'close'), (['ref3', 'close'], 'close'),
                          (['ref2', 'threequarter'], 'threequarter')):
            seen = F.EXPR_SEEN[cls]
            for name, _ in X.EXPR_SHARES:
                for k in X.EXPR_STRENGTHS:
                    if k > X.EXPR_CAPS.get(name, 1.0):
                        continue
                    truth = {'expr': [['expr.set', {'name': name, 'intensity': k}]]}
                    if view is not None:
                        truth['expr_view'] = view
                    for r in range(4):
                        opts = F.expr_fault_options(random.Random(f'{name}{k}{r}'), truth)
                        planted[cls] += len(opts)
                        self.assertEqual([o[0] for o in opts], ['expr'] * len(opts))
                        self.assertLessEqual({o[1] for o in opts}, {'expr_name', 'expr_strength'})
                        self.assertEqual(len({o[1] for o in opts}), len(opts))
                        for _stage, kind, f, key in opts:
                            self.assertEqual(f['call'], 'expr.set')
                            self.assertIn(key, F.FAULT_SAY)
                            n2, k2 = f['set'].get('name', name), f['set']['intensity']
                            self.assertIn(k2, X.EXPR_STRENGTHS)
                            self.assertLessEqual(k2, X.EXPR_CAPS.get(n2, 0.9))
                            if kind == 'expr_name':
                                self.assertNotEqual({n2, name} <= set(next(g for g in F.EXPR_KINDS if name in g)), True)
                                self.assertIn(n2, seen['wrong'][name], (cls, name))        # it shows in that picture
                            else:
                                self.assertAlmostEqual(abs(k2 - k), F.EXPR_FAULT_STEP)
                                self.assertIn(name, seen['strength'], (cls, name))
                        if not any(w in seen['wrong'][name] for g in F.EXPR_KINDS if name not in g for w in g):
                            self.assertNotIn('expr_name', {o[1] for o in opts})          # nothing that shows: none
        self.assertGreater(planted['close'], planted['threequarter'])      # the close picture shows more
        self.assertGreater(planted['threequarter'], 0)


def short_row(fam, i):
    key = F.fam_key(fam, None, None)
    d = F.draw_row(fam, None, None, i, {}, F.seed_rng('dev', key, i, 0), 'dev')
    return {'id': F.row_id('dev', key, i), 'split': 'dev', 'family': fam, 'recovery': None, 'variant': None, 'index': i,
            'spare': False, 'person_id': 'dev40001', 'start_sha256': '0' * 64, 'solver': d['solver'], 'edit': d['edit'],
            'start_rows': d['start_rows'], 'history': d['history'], 'planted': d['planted'],
            'instruction': d['instruction'], 'template': d['template'], 'attempt': 0, 'version': F.VERSION,
            **{x: d[x] for x in F.SCRIPT_KEYS if x in d}}


class View(unittest.TestCase):
    def cam(self, yaw, pitch, frac):
        return [{'name': 'camera.set_view', 'args': {'yaw_deg': yaw, 'pitch_deg': pitch, 'roll_deg': 0.0}},
                {'name': 'camera.set_framing', 'args': {'face_frac': frac, 'face_y': 0.45, 'offset_x': 0.0}}]

    def test_the_picture_a_build_looks_at_its_expression_with(self):
        main, close, tq, prof, high = (self.cam(5, 2, 0.33), self.cam(-12, 5, 0.6), self.cam(-33, 4, 0.36),
                                       self.cam(78, 2, 0.33), self.cam(20, 24, 0.36))
        names = ['ref1', 'ref2', 'ref3']
        self.assertEqual(F.expr_view([main, prof, close], names), ['ref3', 'close'])
        self.assertEqual(F.expr_view([main, close, tq], names), ['ref2', 'close'])      # a close-up first
        self.assertEqual(F.expr_view([main, tq, prof], names), ['ref2', 'threequarter'])
        self.assertEqual(F.expr_view([main, prof], names[:2]), [None, 'face'])
        self.assertEqual(F.expr_view([main, high], names[:2]), [None, 'face'])
        self.assertEqual(F.expr_view([close, prof], names[:2]), [None, 'face'])         # never the main photo


class Mix(unittest.TestCase):
    def test_the_mix_follows_the_switch(self):
        base = [r for r in F.R3A_MIX if r[0] not in F.EXPR_FAMILIES]
        self.assertEqual((len(base), sum(r[3] for r in base), sum(r[4] for r in base), sum(r[5] for r in base)),
                         (21, 200, 40, 80))
        self.assertEqual([r for r in F.R3A_MIX if r[0] in F.EXPR_FAMILIES], list(F.EXPR_MIX) if ON else [])
        self.assertEqual(set(W.__dict__) & {'SERVED', 'THING'}, set())          # words_r3b itself is not changed


@unittest.skipUnless(ON, 'the short expression kinds are drawn with the switch on')
class Short(unittest.TestCase):
    def test_the_rows_pass_the_list_checks(self):
        subs, names = set(), set()
        for fam in F.EXPR_FAMILIES:
            for i in range(72):
                row = short_row(fam, i)
                self.assertEqual(F.row_problems(row), [], row['id'])
                self.assertEqual(F.r1_hits(row['instruction'] + ' ' + ' '.join(row['cells'])), [], row['id'])
                subs.add(row['template'].split('/')[1])
                for e in F.edits_of(row) + row['start_rows']:
                    kw = dict(e['args'])
                    if e['call'] == 'expr.set':
                        names.add(kw['name'])
                        self.assertIn(kw['intensity'], X.EXPR_STRENGTHS)
                        self.assertLessEqual(kw['intensity'], X.EXPR_CAPS.get(kw['name'], 0.9))
        self.assertEqual(names, set(TB.NAMES))
        self.assertTrue({'dial', 'stronger', 'weaker', 'neutral'} <= subs)

    def test_a_request_that_takes_back_starts_from_it(self):
        rows = [short_row('expr_change', i) for i in range(72)]
        for row in rows:
            zero = row['edit']['call'] != 'expr.set' and all(v == 0.0 for _a, v in row['edit']['args'])
            self.assertEqual(bool(row['start_rows']), zero or bool(row.get('reads')), row['id'])
        strong = next(r for r in rows if r['template'].split('/')[1] == 'stronger')
        k0 = dict(strong['start_rows'][0]['args'])['intensity']
        self.assertAlmostEqual(dict(strong['edit']['args'])['intensity'], k0 + WX.STEP)
        self.assertEqual(strong['reads'][0][0], 'expr.set')

    def test_every_dial_a_short_task_shows_is_inside_the_read_block(self):
        top = {}                                               # the read block's largest value per call and argument
        for _label, calls in X.DIAL_BLOCK:
            for call, kw in calls:
                for a, v in kw.items():
                    top[(call, a)] = max(top.get((call, a), 0.0), abs(v))
        steps = {kw['amount'] for _l, calls in X.DIAL_BLOCK for c, kw in calls if c == 'expr.blink'}
        seen = set()
        for i in range(144):
            row = short_row('expr_change', i)
            for e in F.edits_of(row) + row['start_rows']:
                if e['call'] in X.DIAL_CALLS:
                    seen.add(e['call'])
                    for a, v in e['args']:
                        self.assertLessEqual(abs(v), top[(e['call'], a)], row['id'])
                        if e['call'] == 'expr.blink' and v:
                            self.assertIn(v, steps, row['id'])
        self.assertEqual(seen, set(X.DIAL_CALLS))

    def test_a_strength_outside_the_draw_is_refused(self):
        row = short_row('expr_set', 0)
        row['edit'] = row['edits'][0] = {'call': 'expr.set', 'args': [['name', 'smile'], ['intensity', 1.0]]}
        self.assertTrue(any('outside the photo draw' in p for p in F.row_problems(row)))


@unittest.skipUnless(ON, 'the oracle\'s expression stage comes with the switch')
class Oracle(unittest.TestCase):
    def test_the_expression_step(self):
        step = O.truth_expr_step({'expr': [('expr.set', {'name': 'smile', 'intensity': 0.5})]})
        self.assertEqual(O.format_step(step), 'cg.expr.set(name="smile", intensity=0.5)')
        # Round A: a photo may show a dial pose, each call at most once
        self.assertEqual(O.format_step(O.truth_expr_step({'expr': [('expr.blink', {'amount': 0.5})]})),
                         'cg.expr.blink(amount=0.5)')
        for bad in ([], [('expr.blink', {'amount': 0.5})] * 2, [('expr.reset', {})], [('expr.set', {'name': 'smile'})],
                    [('expr.set', {'name': 'smile', 'intensity': 0.0})],
                    [('expr.set', {'name': 'smile', 'intensity': 0.5})] * 2):
            with self.assertRaises(ValueError):
                O.truth_expr_step({'expr': bad})

    def test_the_expressions_picture_is_like_with_like(self):
        class Fake:
            truth = {'camera': [('camera.set_framing', {'face_frac': 0.31, 'face_y': 0.45, 'offset_x': 0.0})]}
            ra = False                                               # an entry before Round A
            _first = O.ReactivePolicy._first
        f = Fake()
        f.truth = dict(f.truth, expr_view=('ref3', 'close'))
        self.assertEqual(O.format_step(O.ReactivePolicy._expr_view(f, 'rx')),
                         'rx = cg.render(views=["match:ref3"], tier="P1")\ncg.show(*rx)')
        f.truth = dict(f.truth, expr_view=(None, 'face'))
        text = O.format_step(O.ReactivePolicy._expr_view(f, 'rx'))
        self.assertEqual(text.split('\n')[0], 'cg.camera.set_framing(face_frac=0.6)')
        self.assertIn('rx = cg.render(views=["front"], tier="P1")', text)
        self.assertIn('cg.camera.set_framing(face_frac=0.31)', text)          # the framing goes back
        self.assertLess(text.index('views=["front"]'), text.index('face_frac=0.31'))
        self.assertIn('face_frac=0.6', F.system_text_r3a(expr=True))

    def test_the_served_calls(self):
        self.assertIn('expr', O.FAULT_STAGES)
        self.assertEqual(O.REACTIVE_PHASES[-4:], ('expr', 'place_turn', 'place_next', 'last_look'))
        for n in ('expr.set', 'expr.blink', 'expr.open_jaw', 'expr.set_gaze', 'expr.reset'):
            self.assertIsNone(O.op_problem(n, {}), n)
        for n in ('expr.turn_head', 'expr.set_control'):
            self.assertIsNotNone(O.op_problem(n, {}), n)


if __name__ == '__main__':
    unittest.main(verbosity=1)
