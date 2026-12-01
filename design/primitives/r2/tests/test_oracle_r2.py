"""r2/tests/test_oracle_r2.py (package R2h-a): oracle_r2's R3a solver on the fake world (oracle_fakes: the cells are
exec()'d against a fake cg, as the kernel runs them). Pure: no Blender, no server, no D:.

    R2_TEST_TMP=/var/tmp/<ext4 folder> nice -n 19 ~/venvs/chargen-model/bin/python -I -B \\
        design/primitives/r2/tests/test_oracle_r2.py [--shuffle SEED] [--split] [-k PATTERN]
"""
import importlib.util
import json
import os
import re
import sys
import types

_spec = importlib.util.spec_from_file_location('r2_testlib', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                          'r2_testlib.py'))
T = importlib.util.module_from_spec(_spec)
sys.modules['r2_testlib'] = T
_spec.loader.exec_module(T)
T.require_lfm3()           # r2 loads only with the LFM3 tokenizer and chat template

O, P, C, TB = T.load_r2('r2.oracle_r2', 'r2.oracle_ports', 'r2.oracle_cells', 'r2.oracle_tables')
sys.path.insert(0, T.HERE)
import oracle_fakes as F  # noqa: E402

NO_TABLES = ('; '.join(TB.NOT_INCLUDED.values()) if TB.NOT_INCLUDED else 'this tree pins no tables')
QUERY = 'park nature'
_TABLES = []


def table_state():
    return (dict(TB.CONSTANTS), dict(TB.PROVENANCE), dict(TB.LOADED), dict(TB.CHOICES), dict(TB.CHOICE_SOURCE))


def set_table_state(state):
    for d, v in zip((TB.CONSTANTS, TB.PROVENANCE, TB.LOADED, TB.CHOICES, TB.CHOICE_SOURCE), [dict(x) for x in state]):
        d.clear()
        d.update(v)


def setUpModule():
    """The fake world moves at the stand-in step sizes (oracle_fakes), so the tests here run on oracle_tables'
    stand-in values, labelled 'standin', whatever the tree pins. TestPinnedTables checks what a dry run loads."""
    TB.standins_for_missing()                  # the measured tables may be absent (public repo): stand-ins serve
    _TABLES.append(table_state())
    set_table_state((TB.STANDIN_VALUES, {n: 'standin' for n in TB.PROVENANCE}, {}, TB.CHOICES,
                     {n: 'standin' for n in TB.CHOICE_SOURCE}))


def tearDownModule():
    set_table_state(_TABLES.pop())


def task_for(light=QUERY):
    return [{'type': 'text', 'text': f'Build this person (an adult) under {light} light; references ref1-ref3.'}] + \
        [{'type': 'image', 'size': [384, 512]}] * 3


TASK = task_for()
RESET = {'lighter_share': 0.0, 'warmer_share': 0.0}         # fix1b: the tone offset reset before the tone trials


TABLE_FORM = ('compare_shape ref1 vs r1: d[name][key]; numbers: target_mm se_mm current_mm form\n'
              'jaw_width: 29.35 4.9 30 pair\n'
              'chin_height: 29.84 3.92 31 pair')
KV_FORM = ('compare_shape ref1 vs r1: d[name][key] for key in target_mm, se_mm, current_mm, form, jaw_width_mm, '
           'chin_height_mm, ... brow_height_se_mm (a True flag shows as its key)\n'
           'jaw_width: target_mm=29.35 se_mm=4.9 current_mm=30 form=pair\n'
           'chin_height: target_mm=29.84 se_mm=3.92 current_mm=31 form=pair\n'
           'fit_args: jaw_width_mm=29.35 chin_height_mm=29.84 ...')
COLOUR_LINE = 'compare_colour ref1 vs r1: de2000=0.6 dL=-0.6 da=0 db=0'


def kv_values(text):
    """The test's own reading of key=value feature rows: {name: {key: float or word}} (not the oracle's code)."""
    out = {}
    for ln in text.splitlines():
        name, sep, rest = ln.partition(': ')
        toks = rest.split()
        if sep and toks and all('=' in t for t in toks) and name in O.FACE_FEATURES:
            out[name] = {k: (float(v) if k in O.TABLE_NUMBERS else v) for k, v in (t.split('=', 1) for t in toks)}
    return out


def episode(world=None, light=QUERY, task=None, turn_cap=None, **kw):
    over = {k: v for k, v in kw.items() if k not in ('validity', 'counter', 'stratum', 'export')}
    run_kw = {k: v for k, v in kw.items() if k in ('validity', 'counter', 'stratum', 'export')}
    w = world or F.FakeWorld(**over)
    t = task or task_for(light)
    ep = P.StepEpisode(w, t) if turn_cap is None else P.StepEpisode(w, t, turn_cap=turn_cap)
    rec, info = P.run_oracle(O.OraclePolicy(t), ep, **run_kw)
    return w, rec, info


class Flaky(F.FakeWorld):
    """Fails a cell the first `fails` times its code is sent, when pick(code) is true."""

    def __init__(self, pick, fails=1, **over):
        super().__init__(**over)
        self.pick, self.fails, self.seen = pick, fails, {}

    def run(self, code):
        n = self.seen[code] = self.seen.get(code, 0) + 1
        if self.pick(code) and n <= self.fails:
            self.cells.append({'code': code, 'ok': False, 'text': 'planted failure'})
            return {'text': 'RuntimeError: planted\ncell failed: nothing changed', 'images': [], 'ok': False}
        return super().run(code)


def calls_named(w, name):
    return [kw for n, kw in w.calls if n == name]


class TestPlan(T.Base):
    def test_static_checks_pass(self):
        plan = O.full_plan(QUERY)
        self.assertEqual(O.plan_problems(plan, QUERY), [])
        self.assertEqual(sum(O.units_of(s) for s in plan), 17)
        # the plan has a looks phase (the hair and iris rows); with no looks rows it is an empty step, which writes no
        # cell: nine cells and the submit turn
        self.assertEqual(len(plan), len(O.PHASES))
        self.assertEqual(plan[O.LOOKS], [])
        self.assertEqual(len([s for s in plan if s]) + 1, 10)
        self.assertLessEqual(len(plan) + 1, O.TURN_CAP_FULL)

    def test_light_first_order(self):
        """PLAN_r2_v2 2(f): the camera and env are settled before any skin call, and the skin before any face edit."""
        plan = O.full_plan(QUERY)
        first = {}
        for i, step in enumerate(plan):
            for c in C.calls_of(step):
                first.setdefault(c.name.split('.', 1)[0], i)
        self.assertEqual(O.PHASES[:6], ('look', 'camera', 'env_trials', 'env_choose', 'skin_trials', 'skin_choose'))
        self.assertLess(first['camera'], first['env'])
        self.assertLess(first['env'], first['skin'])
        self.assertLess(first['skin'], first['face'])
        self.assertLess(first['skin'], first['eyes'])
        last_env = max(i for i, s in enumerate(plan) for c in C.calls_of(s) if c.name.startswith(('env.', 'camera.')))
        self.assertLess(last_env, first['skin'])

    def test_every_compare_reads_a_match_render(self):
        """09:17 ruling: compare_shape and compare_colour read only match:ref1 renders; light and camera_pose of the
        agent's own renders read only its own view."""
        plan = O.full_plan(QUERY)
        views = {}
        n_compare = 0
        for step in plan:
            for c in C.calls_of(step):
                if c.name == 'render':
                    views[c.assign] = c.kw['views']
                if c.name.startswith('measure.compare_'):
                    n_compare += 1
                    src = c.kw.get('render') or c.kw.get('renders')
                    self.assertIsInstance(src, C.Ref)
                    self.assertEqual(views[src.var], [O.MATCH], c.name)
                    self.assertEqual(c.kw.get('ref', O.FRONT_REF) if 'ref' in c.kw else c.kw['refs'], O.FRONT_REF
                                     if 'ref' in c.kw else [O.FRONT_REF])
                if c.name in ('measure.light', 'measure.camera_pose') and isinstance(c.kw['image'], C.Ref):
                    self.assertEqual(views[c.kw['image'].var], [O.AGENT_VIEW])
        self.assertEqual(n_compare, 4 + 1 + 2 + 3)

    def test_scope_guard(self):
        refused = ['face.fit_measured', 'face.start_from', 'face.mix_region', 'face.reset_region',
                   'eyes.set_iris_colour', 'eyes.set_iris_pattern', 'eyes.set_pupil_diameter', 'hair.set_length',
                   'brows.set_shape', 'lashes.set_length', 'beard.set_style', 'makeup.set_lips', 'top.set_colour',
                   'expr.set_preset', 'measure.iris_colour', 'measure.brows', 'world.set_light',
                   'doc.load_face']
        for n in refused:
            with self.subTest(call=n):
                self.assertIsNotNone(O.op_problem(n, {}))
        self.assertIsNotNone(O.op_problem('find', {'kind': 'iris_pattern'}))
        allowed = ['face.adjust_nose_length', 'eyes.set_sclera_brightness', 'env.set_hdri', 'camera.set_view',
                   'measure.compare_shape', 'measure.light', 'doc.undo', 'render', 'show',
                   'measure.hair']                                     # fit.4: the hair texture read
        allowed += list(O.HAIR_OPS)                                    # the hair part (grow_style, colour, remove)
        allowed += list(O.SKIN_OPS)
        for n in allowed:
            with self.subTest(call=n):
                self.assertIsNone(O.op_problem(n, {}))
        self.assertIsNone(O.op_problem('find', {'kind': 'hdri'}))
        self.assertIsNone(O.op_problem('find', {'kind': 'hair_style'}))  # the hair styles can be listed
        # builds that react to measures look the skin texture up; a full plan still keeps the start's texture (below)
        self.assertIsNone(O.op_problem('find', {'kind': 'skin'}))
        plan = O.full_plan(QUERY)
        tex = plan[:5] + [plan[5] + [C.Call('skin.set_texture', {'index': C.At('h', 0, 0)})]] + plan[6:]
        self.assertTrue(any('set_texture' in p for p in O.plan_problems(tex)))      # SHOULD 3: refused in full plans

    def test_no_iris_and_no_refused_op_in_any_cell(self):
        """Q5: no iris row anywhere; R-1, R-5: no start_from, no fit_measured; C14 cut C: no fork, no fault."""
        w, rec, info = episode()
        text = '\n'.join(c['code'] for c in w.cells)
        for bad in ('iris', 'pupil', 'start_from', 'fit_measured', 'mix_region', 'hair', 'makeup', 'fork', 'fault',
                    'brows.', 'expr.', 'set_texture', 'kind="skin"'):
            self.assertNotIn(bad, text)
        self.assertEqual(O.scope_problems(O.full_plan(QUERY)), [])

    def test_no_prose_in_assistant_turns(self):
        """Cells only: every assistant message is exactly one tool call's markup."""
        w, rec, info = episode()
        msgs = [m['content'] for m in rec['messages'] if m['role'] == 'assistant']
        self.assertEqual(len(msgs), 10)
        for m, c in zip(msgs[:-1], w.cells):
            self.assertEqual(m, O.render_calls([{'name': 'python', 'args': {'code': c['code']}}]))
        self.assertEqual(msgs[-1], O.render_calls([{'name': 'submit', 'args': {}}]))
        for c in w.cells:
            self.assertNotIn('#', c['code'])


class TestC5(T.Base):
    def test_every_decision_reads_earlier_prints(self):
        plan = O.full_plan(QUERY)
        self.assertEqual(C.c5_problems(plan), [])
        n_if = 0
        for step in plan:
            for s in step:
                if isinstance(s, C.If):
                    n_if += 1
                    self.assertIsInstance(s.lhs, C.Abs)
                    self.assertEqual(s.rhs.a.kind, 'k')
        self.assertEqual(n_if, 2 + 1 + 10 + 1)

    def test_decision_on_a_same_step_measure_is_flagged(self):
        bad = [[C.Call('render', {'views': [O.MATCH], 'tier': 'P1'}, assign='r'),
                C.Call('measure.compare_colour', {'ref': 'ref1', 'render': C.Ref('r', 0), 'region': 'cheeks'},
                       assign='c'),
                C.If(C.Abs(C.Ref('c', 'dL')), C.Expr('*', C.K('k: skin.tone_offset'),
                                                    C.K('noise: measure.compare_colour.de2000.cheeks')),
                     [C.Call('skin.set_tone_offset', {'lighter_share': C.Ref('c', 'dL')})])]]
        self.assertTrue(C.c5_problems(bad))
        ok = [bad[0][:2], bad[0][2:]]
        self.assertEqual(C.c5_problems(ok), [])

    def test_reassigned_variable_is_not_printed(self):
        plan = [[C.Call('measure.light', {'image': 'ref1'}, assign='l1')],
                [C.Assign('l1', C.Ref('zz'))],
                [C.If(C.Abs(C.Ref('l1', 'key_az_deg')), C.Expr('*', C.K('k: env.rotation'),
                                                              C.K('noise: measure.light.key_az_deg')),
                      [C.Call('env.set_hdri', {'hdri_id': 'x'})])]]
        probs = C.c5_problems(plan)
        self.assertTrue(any(p.startswith('step 1:') for p in probs), probs)
        self.assertTrue(any(p.startswith("step 2: a C5 decision reads ['l1']") for p in probs), probs)

    def test_if_form_is_enforced(self):
        with self.assertRaises(ValueError):
            C.If(C.Ref('a'), C.Expr('*', C.K('k: face.adjust'), C.Ref('s')), [C.Call('render', {})])
        with self.assertRaises(ValueError):
            C.If(C.Abs(C.Ref('a')), C.Expr('*', C.Lit(2.0, 'api default: doc.undo.cells'), C.Ref('s')),
                 [C.Call('render', {})])
        with self.assertRaises(ValueError):
            C.If(C.Abs(C.Ref('a')), C.Expr('*', C.K('k: face.adjust'), C.K('slope: eyes.set_sclera_brightness.gain '
                                                                           'dL')), [C.Call('render', {})])
        with self.assertRaises(ValueError):
            C.If(C.Abs(C.Ref('a')), C.Expr('*', C.K('k: face.adjust'), C.Ref('s')), [])

    def _restore_tables(self):
        saved = (dict(TB.CONSTANTS), dict(TB.PROVENANCE), dict(TB.LOADED), TB.STANDIN,
                 dict(TB.CHOICES), dict(TB.CHOICE_SOURCE))
        def restore():
            for d, v in zip((TB.CONSTANTS, TB.PROVENANCE, TB.LOADED, TB.CHOICES, TB.CHOICE_SOURCE),
                            saved[:3] + saved[4:]):
                d.clear()
                d.update(v)
            TB.STANDIN = saved[3]
        return restore

    def test_constants_are_registered(self):
        with self.assertRaises(ValueError):
            C.K('k: face.unknown')
        k = C.K('k: face.adjust')
        old = TB.CONSTANTS['k: face.adjust']
        try:
            TB.CONSTANTS['k: face.adjust'] = old + 1
            with self.assertRaises(ValueError):
                k.code()
        finally:
            TB.CONSTANTS['k: face.adjust'] = old
        self.assertEqual(TB.problems(frozen=False), [])
        restore = self._restore_tables()
        try:
            TB.STANDIN = True
            self.assertTrue(TB.problems(frozen=True))
        finally:
            restore()

    def test_frozen_mode_refuses_standins(self):
        """Q7: stand-in K, noise and gains serve dev runs only."""
        restore = self._restore_tables()
        try:
            O.TB.STANDIN = True
            with self.assertRaisesRegex(RuntimeError, 'STANDIN'):
                O.OraclePolicy(TASK, frozen=True)
            O.OraclePolicy(TASK, frozen=False)
        finally:
            restore()

    def test_frozen_default_reads_the_inputs_mode(self):
        """SHOULD 9: OraclePolicy(frozen=None) asks r2_inputs for the mode; frozen mode refuses the stand-ins."""
        old, restore = O.INP.summary, self._restore_tables()
        try:
            O.TB.STANDIN = True
            O.INP.summary = lambda: {'mode': 'frozen'}
            with self.assertRaisesRegex(RuntimeError, 'STANDIN'):
                O.OraclePolicy(TASK)
            O.INP.summary = lambda: {'mode': 'dev'}
            self.assertFalse(O.OraclePolicy(TASK).frozen)
        finally:
            O.INP.summary = old
            restore()

    # ---- fix1c S4 and N3: nested text literals, indexes into the listing, unit constants
    def with_step(self, i, extra):
        plan = O.full_plan(QUERY)
        plan[i] = plan[i] + extra
        return plan

    def test_nested_text_literals_are_refused(self):
        """S4 of the fix1b check: each of the checker's four probes is refused; the oracle's own plan passes."""
        self.assertEqual(O.nested_literal_problems(O.full_plan(QUERY), O.TOP_K), [])
        probes = {
            'assign': [C.Assign('tq', 'T3_tan'), C.Call('skin.set_tone', {'tone': C.Ref('tq')})],
            'at_list': [C.Call('env.set_hdri', {'hdri_id': C.At(['h_x'], 0),
                                                'rotation_deg': C.Lit(0.0, O.ROT0)})],
            'str': [C.Call('skin.set_tone', {'tone': C.Str('T3_tan')})],
            'hidden_index': [C.Call('env.set_hdri', {'hdri_id': C.At('h', 2, 0),
                                                     'rotation_deg': C.Lit(0.0, O.ROT0)})]}
        for name, extra in probes.items():
            with self.subTest(probe=name):
                plan = self.with_step(5, extra)
                self.assertTrue(O.nested_literal_problems(plan, O.TOP_K), name)
                self.assertTrue(O.plan_problems(plan, QUERY, O.TOP_K), name)

    def test_listing_indexes_are_the_trial_positions(self):
        """S4: the trials index h by 0..nh-1 (each once, one step); any other index is an ArgMin; the column is 0."""
        self.assertEqual(O.nested_literal_problems(O.full_plan(QUERY, 2), 2), [])
        self.assertTrue(any('not the 3' in p for p in O.nested_literal_problems(O.full_plan(QUERY, 2), 3)))
        plan = O.full_plan(QUERY)
        plan[2] = [C.Call('env.set_hdri', {'hdri_id': C.At('h', 0, 1), 'rotation_deg': C.Lit(0.0, O.ROT0)})] + plan[2]
        self.assertTrue(any('id column' in p for p in O.nested_literal_problems(plan)))
        plan = O.full_plan(QUERY)
        plan[2] = [s for s in plan[2] if not (isinstance(s, C.Call) and s.name == 'env.set_hdri'
                                             and s.kw['hdri_id'].path[0] == 1)]
        self.assertTrue(any('trial positions' in p for p in O.nested_literal_problems(plan)))
        plan = self.with_step(5, [C.Call('env.set_hdri', {'hdri_id': C.At('h', 0, 0),
                                                          'rotation_deg': C.Lit(0.0, O.ROT0)})])
        self.assertTrue(any('only the trials step' in p for p in O.nested_literal_problems(plan)))
        plan = self.with_step(5, [C.Call('env.set_hdri', {'hdri_id': C.At('h', C.Ref('eh'), 0),
                                                          'rotation_deg': C.Lit(0.0, O.ROT0)})])
        self.assertTrue(any('not a trial position or an ArgMin' in p for p in O.nested_literal_problems(plan)))

    # ---- fix1d N-a (16 Nov rulings): indexes into h by Ref, positional picks, nested bare numbers
    def probe(self, i, extra):
        return O.nested_literal_problems(self.with_step(i, extra), O.TOP_K)

    def test_checkers_three_probes_are_refused(self):
        """N-a of the fix1c check: Ref('h', 2, 0) as hdri_id, At(<the tone sweep>, 2), At([lh0..lh2], 1)."""
        lh = [C.Ref(f'lh{j}') for j in range(O.TOP_K)]
        for name, i, extra, want in (
                ('ref h', 5, [C.Call('env.set_hdri', {'hdri_id': C.Ref('h', 2, 0),
                                                      'rotation_deg': C.Lit(0.0, O.ROT0)})], 'trial positions'),
                ('sweep by position', 5, [C.Assign('tq', C.At(O.tones(), 2)), C.Call('skin.set_tone',
                                                                                     {'tone': C.Ref('tq')})],
                 'ArgMin first'),
                ('trials by position', 3, [C.Assign('lq', C.At(lh, 1))], 'ArgMin first')):
            with self.subTest(probe=name):
                probs = self.probe(i, extra)
                self.assertTrue(any(want in p for p in probs), probs)
                self.assertTrue(O.plan_problems(self.with_step(i, extra), QUERY, O.TOP_K))

    def test_ref_into_h_is_an_index_into_h(self):
        """Rule of 16 Nov: Ref('h', ...) follows At('h', ...)'s rules: a trial position (in the trials step only) with
        column 0; a bare Ref('h') or another column is refused."""
        R0 = C.Lit(0.0, O.ROT0)
        for name, i, ref, want in (('bare', 5, C.Ref('h'), 'not a trial position'),
                                   ('column', 5, C.Ref('h', 0, 1), 'id column'),
                                   ('outside the trials', 5, C.Ref('h', 0, 0), 'only the trials step'),
                                   ('a fourth trial', 2, C.Ref('h', 0, 0), 'trial positions'),
                                   ('a key', 3, C.Ref('h', 'id'), 'not a trial position')):
            with self.subTest(name=name):
                probs = self.probe(i, [C.Call('env.set_hdri', {'hdri_id': ref, 'rotation_deg': R0})])
                self.assertTrue(any(want in p for p in probs), probs)
        alias = self.probe(3, [C.Assign('hh', C.Ref('h')), C.Assign('hq', C.At('hh', C.ArgMin('eh'), 0))])
        self.assertTrue(any('not a trial position' in p for p in alias), alias)

    def test_an_at_over_a_partial_sweep_is_refused(self):
        """S4: an ArgMin pick over a text list that is not the full api enum sweep (two tones) is refused by the
        sweep rule itself (rule 1 lets the ArgMin path through)."""
        probs = self.probe(5, [C.Assign('tq', C.At(['T1_light', 'T3_tan'], C.ArgMin('es'))),
                               C.Call('skin.set_tone', {'tone': C.Ref('tq')})])
        self.assertTrue(any('not a full api sweep' in p for p in probs), probs)
        self.assertFalse(any('ArgMin first' in p for p in probs), probs)

    def test_an_at_not_on_h_takes_an_argmin_then_keys(self):
        """Rule 1 of 16 Nov (aliasing): every At not on h takes an ArgMin first, then str keys only; a sweep, the
        ArgMin alone."""
        lh = [C.Ref(f'lh{j}') for j in range(O.TOP_K)]
        alias = [C.Assign('lhs', lh)]
        for name, extra, ok in (('alias by position', alias + [C.Assign('lq', C.At('lhs', 1))], False),
                                ('alias by argmin', alias + [C.Assign('lq', C.At('lhs', C.ArgMin('eh')))], True),
                                ('argmin then a key', [C.Assign('lq', C.At(lh, C.ArgMin('eh'), 'key_az_deg'))], True),
                                ('argmin then an int', [C.Assign('lq', C.At(lh, C.ArgMin('eh'), 0))], False),
                                ('a key first', [C.Assign('lq', C.At(lh, 'key_az_deg'))], False),
                                ('no path', [C.Assign('lq', C.At(lh))], False),
                                ('sweep then a key', [C.Assign('tq', C.At(O.tones(), C.ArgMin('eh'), 'x'))], False),
                                ('a variable by position', [C.Assign('lq', C.At('eh', 0))], False)):
            with self.subTest(name=name):
                probs = self.probe(3, extra)
                self.assertEqual(not any('ArgMin first' in p for p in probs), ok, probs)

    def test_a_ref_indexes_by_position_only_into_a_render_handle(self):
        """Rule 2 of 16 Nov: Ref(var, <int>) only for a var a render Call assigns (an image handle list)."""
        lh = [C.Ref(f'lh{j}') for j in range(O.TOP_K)]
        for name, extra, ok in (('alias', [C.Assign('lhs', lh), C.Assign('lq', C.Ref('lhs', 1))], False),
                                ('a measure', [C.Assign('lq', C.Ref('lh0', 0))], False),
                                ('a render handle', [C.Call('measure.light', {'image': C.Ref('rh1', 0)}, assign='lz')],
                                 True),
                                ('a key', [C.Assign('lq', C.Ref('lh0', 'key_az_deg'))], True)):
            with self.subTest(name=name):
                probs = self.probe(3, extra)
                self.assertEqual(not any('indexed by position' in p for p in probs), ok, probs)
        self.assertEqual(O.render_handles(O.full_plan(QUERY)),
                         {'rh0', 'rh1', 'rh2', 'rv', 'rw', 'rf', 'rz'} | {f'rs{j}' for j in range(len(O.tones()))})

    def test_no_bare_number_below_the_top_level(self):
        """Rule 3 of 16 Nov: an int, float or bool below the top level of an argument, an Assign or an If is refused;
        numbers come from K, Lit or Given. A top-level bare number is literal_problems' (reported there once)."""
        step = C.Clip(C.Expr('*', C.Ref('s', 'jaw_width', 'target_mm'), 1.5), 'face.adjust_jaw_width', 'delta_mm')
        for name, i, extra in (
                ('expr operand', 7, [C.Call('face.adjust_jaw_width', {'delta_mm': step})]),
                ('assign', 7, [C.Assign('x', 1.5)]),
                ('assign int', 7, [C.Assign('x', 2)]),
                ('assign bool', 7, [C.Assign('x', True)]),
                ('assign list item', 3, [C.Assign('x', [C.Ref('lh0', 'key_el_deg'), 0.0])]),
                ('if test', 7, [C.If(C.Abs(C.Expr('-', C.Ref('s', 'jaw_width', 'target_mm'), 1.0)),
                                     C.Expr('*', C.K('k: face.adjust'), C.Ref('s', 'jaw_width', 'se_mm')),
                                     [C.Call('face.adjust_jaw_width', {'delta_mm': C.Clip(
                                         C.Ref('s', 'jaw_width', 'se_mm'), 'face.adjust_jaw_width', 'delta_mm')})])]),
                ('if body', 7, [C.If(C.Abs(C.Ref('s', 'jaw_width', 'se_mm')),
                                          C.Expr('*', C.K('k: face.adjust'), C.Ref('s', 'jaw_width', 'se_mm')),
                                          [C.Call('face.adjust_jaw_width', {'delta_mm': C.Clip(C.Expr(
                                              '-', 0.5, C.Ref('s', 'jaw_width', 'se_mm')), 'face.adjust_jaw_width',
                                              'delta_mm')})])]),
                ('in an at base', 3, [C.Assign('x', C.At([0.1, 0.2], C.ArgMin('eh')))])):
            with self.subTest(name=name):
                probs = self.probe(i, extra)
                self.assertTrue(any('nested bare number' in p for p in probs), probs)
        top = self.with_step(7, [C.Call('face.adjust_jaw_width', {'delta_mm': 1.5})])
        self.assertFalse(any('nested bare number' in p for p in O.nested_literal_problems(top, O.TOP_K)))
        self.assertTrue(any('a bare number' in p for p in O.plan_problems(top, QUERY, O.TOP_K)))

    def test_allowed_indexes_and_sourced_numbers_are_not_bare_numbers(self):
        """Condition (a) of 16 Nov: rule 3 covers value positions only. The trials' h positions, the id column 0,
        a render handle's 0, an ArgMin, a K, a Lit and a Given are not bare numbers; the oracle's plans pass."""
        for nh in range(1, O.TOP_K + 1):
            self.assertEqual(O.nested_literal_problems(O.full_plan(QUERY, nh), nh), [])
        allowed = [C.Assign('a', C.At(O.tones(), C.ArgMin('eh'))),
                   C.Assign('b', C.At([C.Ref(f'lh{j}') for j in range(O.TOP_K)], C.ArgMin('eh'), 'key_az_deg')),
                   C.Assign('c', C.Expr('+', C.Lit(0.0, O.ROT0), C.K('k: env.rotation'))),
                   C.Call('measure.light', {'image': C.Ref('rh2', 0)}, assign='ly'),
                   C.Call('env.set_hdri', {'hdri_id': C.At('h', C.ArgMin('eh'), 0), 'rotation_deg': C.Lit(0.0, O.ROT0)})]
        self.assertEqual(self.probe(3, allowed), [])
        trials = O.full_plan(QUERY)
        self.assertTrue(any(isinstance(c.kw.get('hdri_id'), C.At) and c.kw['hdri_id'].path == (2, 0)
                            for c in O.calls_of(trials[2])))         # At('h', 2, 0) in the trials step: allowed
        self.assertEqual(O.nested_literal_problems(trials, O.TOP_K), [])
        given = [[C.Assign('g', C.Expr('*', C.Given(2.0, 'task'), C.K('k: face.adjust')))]]
        self.assertEqual(O.nested_literal_problems(given), [])

    def test_unit_constants_are_never_a_step(self):
        """N3 of the fix1b check: unit / unit as a face delta is refused; the fold and the modulus are fine."""
        self.assertEqual(O.unit_problems(O.full_plan(QUERY)), [])
        unit = C.Clip(C.Expr('/', C.K('unit: degrees per turn'), C.K('unit: degrees per half turn')),
                      'face.adjust_jaw_width', 'delta_mm')
        plan = self.with_step(7, [C.Call('face.adjust_jaw_width', {'delta_mm': unit})])
        self.assertTrue(O.unit_problems(plan))
        self.assertTrue(any('unit:' in p for p in O.plan_problems(plan, QUERY, O.TOP_K)))
        bare = C.Mod(C.Expr('*', C.Ref('d'), C.K('unit: degrees per half turn')), C.K('unit: degrees per turn'))
        self.assertTrue(O.unit_problems([[C.Assign('x', bare)]]))
        self.assertTrue(O.unit_problems([[C.Assign('y', C.Expr('+', C.Ref('d'), C.K('unit: degrees per half turn')))]]))

    def test_stated_reads_number_tokens_only(self):
        """N4 of the fix1b check: the 1 in 'ref1' is not a stated number."""
        self.assertFalse(O.stated(1, 'Match ref1 and keep it.'))
        self.assertTrue(O.stated(2, 'Lengthen the nose by 2 mm.'))
        self.assertTrue(O.stated(2, 'Lengthen the nose by 2.'))
        self.assertTrue(O.stated(0.05, 'set lighter_share to 0.05.'))
        self.assertTrue(O.stated(-1.5, 'move it by -1.5 mm'))

    def test_stated_reads_a_number_with_a_unit_after_it(self):
        """N-b of the fix1c check: '2mm' states 2; '2.5.1' states no number; 'ref1' still none."""
        self.assertTrue(O.stated(2, 'Lengthen the nose by 2mm.'))
        self.assertTrue(O.stated(0.5, 'raise the brow 0.5mm'))
        self.assertTrue(O.stated(30, 'turn it 30deg'))
        for v in (2, 2.5, 5, 5.1, 1, 0.1):
            with self.subTest(v=v):
                self.assertFalse(O.stated(v, 'see version 2.5.1 of the notes'))
        self.assertFalse(O.stated(1, 'Match ref1 and keep it.'))
        self.assertFalse(O.stated(2, 'Lengthen the nose by 25 mm.'))
        self.assertEqual(O._NUM_RE.findall('2mm, 2.5.1, ref1, 0.05 and -3.'), ['2', '0.05', '-3'])

    # ---- SHOULD 3: the reviewer's six plans that broke C5, each refused
    def base8(self):
        return O.full_plan(QUERY)[:8]

    def gate(self):
        return C.Expr('*', C.K('k: skin.tone_offset'), C.K('noise: measure.compare_colour.de2000.cheeks'))

    def lighter(self, ref):
        return C.Clip(C.Expr('/', ref, C.K('slope: skin.set_tone_offset.lighter_share dL')), 'skin.set_tone_offset',
                      'lighter_share')

    def test_probe1_ungated_call_on_a_same_cell_measure(self):
        p = self.base8() + [[C.Call('render', {'views': [O.MATCH], 'tier': 'P1'}, assign='rq'),
                             C.Call('measure.compare_colour', {'ref': 'ref1', 'render': C.Ref('rq', 0),
                                                               'region': 'cheeks'}, assign='cq'),
                             C.Call('skin.set_tone_offset', {'lighter_share': self.lighter(C.Ref('cq', 'dL'))})]]
        self.assertTrue(any("['cq']" in x for x in O.plan_problems(p)), O.plan_problems(p))

    def test_probe2_gate_on_a_same_cell_remeasure_of_a_printed_name(self):
        p = self.base8() + [[C.Call('render', {'views': [O.MATCH], 'tier': 'P1'}, assign='rq'),
                             C.Call('measure.compare_colour', {'ref': 'ref1', 'render': C.Ref('rq', 0),
                                                               'region': 'cheeks'}, assign='cw'),
                             C.If(C.Abs(C.Ref('cw', 'dL')), self.gate(),
                                  [C.Call('skin.set_tone_offset', {'lighter_share': self.lighter(C.Ref('cw', 'dL'))})])]]
        self.assertTrue(any("['cw']" in x for x in O.plan_problems(p)), O.plan_problems(p))

    def test_probe3_given_as_the_gate_and_the_argument(self):
        p = self.base8() + [[C.If(C.Abs(C.Given(3.7, 'task')), C.Expr('*', C.K('k: face.adjust'),
                                                                    C.Ref('s', 'jaw_width', 'se_mm')),
                                  [C.Call('face.adjust_jaw_width', {'delta_mm': C.Given(-1.234, 'task')})])]]
        self.assertTrue(any('Given' in x for x in O.plan_problems(p)), O.plan_problems(p))

    def test_probe4_assigned_given_as_the_noise(self):
        p = self.base8() + [[C.Assign('sd', C.Given(0.01, 'task'))],
                            [C.If(C.Abs(C.Ref('ce', 'dL')), C.Expr('*', C.K('k: eyes.sclera'), C.Ref('sd')),
                                  [C.Call('eyes.set_sclera_brightness', {'gain': C.Clip(
                                      C.Given(0.93, 'task'), 'eyes.set_sclera_brightness', 'gain')})])]]
        self.assertTrue(any('Given' in x for x in O.plan_problems(p)), O.plan_problems(p))

    def test_probe5_string_literals_carry_hidden_choices(self):
        for c in (C.Call('env.set_hdri', {'hdri_id': 'forest_path', 'rotation_deg': C.Lit(0.0, O.ROT0)}),
                  C.Call('skin.set_tone', {'tone': 'T3_tan'})):
            with self.subTest(call=c.name):
                p = self.base8() + [[c]]
                self.assertTrue(any('literal' in x for x in O.plan_problems(p)), O.plan_problems(p))

    def test_probe6_unprinted_state_read_feeds_an_edit(self):
        p = self.base8() + [[C.Call('doc.get', {}, assign='g'),
                             C.Call('face.adjust_jaw_width', {'delta_mm': C.Ref('g', 'jaw_width')})]]
        self.assertTrue(any("['g']" in x for x in O.plan_problems(p)), O.plan_problems(p))

    def test_if_body_reads_are_checked(self):
        """R09: an If whose test reads printed names but whose body reads an unprinted one is refused."""
        p = [[C.Call('measure.light', {'image': 'ref1'}, assign='l1')],
             [C.If(C.Abs(C.Ref('l1', 'key_az_deg')), C.Expr('*', C.K('k: env.rotation'),
                                                           C.K('noise: measure.light.key_az_deg')),
                   [C.Call('env.set_hdri', {'hdri_id': C.Ref('hidden'), 'rotation_deg': C.Lit(0.0, O.ROT0)})])]]
        self.assertTrue(C.c5_problems(p))
        self.assertEqual(C.c5_problems([p[0], [C.Call('find', {'kind': 'hdri', 'query': 'x'}, assign='hidden')],
                                        p[1]]), [])

    def test_if_body_assignment_is_refused(self):
        p = [[C.Call('measure.light', {'image': 'ref1'}, assign='l1')],
             [C.If(C.Abs(C.Ref('l1', 'key_az_deg')), C.Expr('*', C.K('k: env.rotation'),
                                                           C.K('noise: measure.light.key_az_deg')),
                   [C.Call('measure.light', {'image': 'ref1'}, assign='l2')])]]
        self.assertTrue(any('If body assigns' in x for x in C.c5_problems(p)))

    def test_non_printing_assigning_call_is_refused(self):
        p = [[C.Call('camera.set_view', {'yaw_deg': C.Lit(0.0, 'api default: camera.set_view.yaw_deg')},
                     assign='v')]]
        self.assertTrue(any('without printing' in x for x in C.c5_problems(p)))

    def test_the_builder_plan_has_no_given_and_only_protocol_literals(self):
        plan = O.full_plan(QUERY)
        self.assertEqual(C.given_problems(plan), [])
        self.assertEqual(O.literal_problems(plan, QUERY), [])
        self.assertTrue(O.literal_problems(plan, 'urban street'))


class TestEpisode(T.Base):
    def test_full_episode_lands_on_the_reference(self):
        w, rec, info = episode()
        self.assertEqual((info['status'], rec['stop'], rec['turns'], rec['cells_failed']), ('done', 'submitted', 10, 0))
        self.assertTrue(rec['kept_if_frozen'])
        self.assertFalse(rec['kept'])                                    # SHOULD 7: stand-in tables, dev mode
        self.assertTrue(rec['not_for_training'])
        self.assertTrue(rec['submit_ok'])
        e = w.errors()
        self.assertAlmostEqual(e['light_az'], 0.0, places=6)
        self.assertAlmostEqual(e['yaw'], 0.0, places=6)
        self.assertAlmostEqual(e['sclera_dl'], 0.0, places=6)
        for f, d in e['face'].items():
            with self.subTest(feature=f):
                if f in w.w['weak']:
                    self.assertAlmostEqual(d, w.w['start'][f] - w.w['target'][f])      # weak: not printed, not edited
                elif abs(w.w['start'][f] - w.w['target'][f]) > 2.0 * w.w['se'][f]:
                    self.assertAlmostEqual(d, 0.0, places=6)
                else:
                    self.assertAlmostEqual(d, w.w['start'][f] - w.w['target'][f])      # under the gate: kept
        self.assertEqual(info['units'], 17.0)
        self.assertEqual(w.used, 17.0)

    def test_gates_fire_only_above_k_times_noise(self):
        """No face edit when every difference is under K x se_mm; an edit for each one over it."""
        tgt = F.default_world()['target']
        w, rec, info = episode(start={f: tgt[f] + 0.7 for f in F.FEATURES}, weak=())
        self.assertEqual([n for n, _ in w.calls if n.startswith('face.')], [])
        w, rec, info = episode(start={f: tgt[f] + 0.9 for f in F.FEATURES}, weak=())
        self.assertEqual(sorted(n for n, _ in w.calls if n.startswith('face.')),
                         sorted(f'face.adjust_{f}' for f in F.FEATURES))
        for n, kw in w.calls:
            if n.startswith('face.'):
                self.assertAlmostEqual(kw['delta_mm'], -0.9, places=6)

    def test_tone_pick_and_tone_offset_gate(self):
        """16 Nov ruling: every tone in api.json's enum order is trialled; the pick is the argmin of dE2000 (here the
        third tone, not the first); the offset fires above K x noise and corrects; the texture is never set."""
        tl = {'T1_light': (66.0, 14.0, 19.0), 'T2_medium': (62.0, 14.0, 19.0), 'T3_tan': (58.0, 14.0, 21.0),
              'T4_deep': (48.0, 14.0, 19.0)}
        w, rec, info = episode(tone_lab=tl)
        self.assertEqual([kw['tone'] for kw in calls_named(w, 'skin.set_tone')],
                         ['T1_light', 'T2_medium', 'T3_tan', 'T4_deep', 'T3_tan'])
        self.assertEqual(calls_named(w, 'skin.set_tone_offset'), [RESET])  # the reset only: dE 2.0 is not above 2 x 1
        self.assertEqual(calls_named(w, 'skin.set_texture'), [])
        self.assertEqual(w.doc['index'], 0)                               # the start's texture is kept
        tl['T3_tan'] = (61.0, 14.0, 19.0)
        w, rec, info = episode(tone_lab=tl)
        self.assertEqual(w.doc['tone'], 'T3_tan')
        off = calls_named(w, 'skin.set_tone_offset')
        self.assertEqual(len(off), 2)
        self.assertEqual(off[0], RESET)
        self.assertAlmostEqual(off[1]['lighter_share'], -0.03, places=9)
        self.assertAlmostEqual(w.errors()['skin_de'], 0.0, places=6)

    def test_tone_tie_goes_to_the_first_in_enum_order(self):
        tl = {'T1_light': (70.0, 14.0, 19.0), 'T2_medium': (59.0, 14.0, 19.0), 'T3_tan': (57.0, 14.0, 19.0),
              'T4_deep': (40.0, 14.0, 19.0)}
        w, rec, info = episode(tone_lab=tl)
        self.assertEqual(w.doc['tone'], 'T2_medium')

    def test_tones_come_from_api_json(self):
        """The trialled tones are api.json's skin.set_tone enum, in its order, read when the cell is built."""
        import json
        with open(os.path.join(os.path.dirname(T.R2), 'api.json'), encoding='utf-8') as f:
            api = json.load(f)
        enum = next(a['range'] for p in api['primitives'] if p['name'] == 'skin.set_tone' for a in p['args']
                    if a['name'] == 'tone')
        self.assertEqual(O.tones(), enum)
        code = O.format_step(O.skin_trials_step())
        self.assertEqual(re.findall(r'set_tone\(tone="([A-Za-z0-9_]+)"\)', code), enum)
        args = C.CF._api_args(C.CF._api())
        rev = {k: dict(v) for k, v in args.items()}
        rev['skin.set_tone'] = {'tone': dict(args['skin.set_tone']['tone'], range=list(reversed(enum)))}
        orig = C.CF._api_args
        try:
            C.CF._api_args = lambda api: rev
            code = O.format_step(O.skin_trials_step())
        finally:
            C.CF._api_args = orig
        self.assertEqual(re.findall(r'set_tone\(tone="([A-Za-z0-9_]+)"\)', code), list(reversed(enum)))

    def test_rotation_convention_and_range(self):
        """P3: rot_new = (rot_old + (az_ref - az_now)) mod 360, in [0, 360), never 360."""
        for ref_az, base in ((40.0, 100.0), (40.0, -20.0), (-170.0, 175.0), (0.0, -90.0)):
            with self.subTest(ref_az=ref_az, base=base):
                hd = [('h_a', 'park nature', base, 25.0)]
                ref = dict(F.default_world()['ref'], key_az_deg=ref_az)
                w, rec, info = episode(hdris=hd, ref=ref)
                self.assertEqual(info['status'], 'done')
                self.assertAlmostEqual(w.errors()['light_az'], 0.0, places=6)
                rots = [r for r in w.rot_emitted if r != 0.0]
                self.assertEqual(len(rots), 1)
                self.assertTrue(0.0 <= rots[0] < 360.0, rots)
                self.assertAlmostEqual(rots[0], (ref_az - base) % 360.0, places=6)

    def test_rotation_compares_angles_on_the_circle(self):
        """A key light at 179 deg vs a reference at -179 deg is 2 deg off: no rotation (gate 2 x 5 deg)."""
        hd = [('h_a', 'park nature', 179.0, 25.0)]
        ref = dict(F.default_world()['ref'], key_az_deg=-179.0)
        w, rec, info = episode(hdris=hd, ref=ref)
        self.assertEqual([r for r in w.rot_emitted if r != 0.0], [])
        self.assertEqual(info['trials'], {'hdri': 1, 'tone': 4})

    def test_hdri_pick_is_by_light_not_listing_order(self):
        """P3: find lists in id order (not a ranking); the pick is the argmin of |d key_fill_ratio| (R2h-real: the
        real light measure serves no elevation; the reference's ratio is 6.0)."""
        hd = [('a_far', 'park nature', 120.0, 60.0, 20.0), ('b_near', 'park nature', 45.0, 26.0, 6.2),
              ('c_mid', 'park nature', 0.0, 40.0, 9.0)]
        w, rec, info = episode(hdris=hd)
        self.assertEqual(w.doc['hdri'], 'b_near')

    def test_hdri_pick_ignores_the_azimuth_the_rotation_fixes(self):
        """The reviewer's probe: the nearer key/fill ratio wins over one with a nearer azimuth (b's azimuth is 5 deg
        off, a's is 170 off: the rotation fixes the azimuth)."""
        ref = dict(F.default_world()['ref'], key_az_deg=40.0, key_fill_ratio=6.0)
        hd = [('c_mid', 'park nature', 100.0, 40.0, 10.0), ('b_bad', 'park nature', 45.0, 45.0, 12.0),
              ('a_good', 'park nature', -150.0, 26.0, 6.5)]
        w, rec, info = episode(hdris=hd, ref=ref)
        self.assertEqual(w.doc['hdri'], 'a_good')
        self.assertAlmostEqual(w.errors()['light_az'], 0.0, places=6)

    def test_hdri_tie_goes_to_the_first(self):
        hd = [('a1', 'park nature', 100.0, 27.0, 7.0), ('b2', 'park nature', 0.0, 23.0, 5.0),
              ('c3', 'park nature', 50.0, 40.0, 12.0)]
        w, rec, info = episode(hdris=hd)
        self.assertEqual(w.doc['hdri'], 'a1')

    # ---- R2h-real: the real measures' outputs and refusals
    def test_cells_read_only_what_the_real_measures_serve(self):
        """camera_pose serves yaw and roll (pitch, distance and focal are None); light serves no elevation. No cell
        reads a None key, sets the pitch or the lens."""
        w, rec, info = episode()
        code = '\n'.join(c['code'] for c in w.cells)
        for key in ('pitch_deg', 'focal_mm', 'distance_m', 'key_el_deg', 'set_lens'):
            self.assertNotIn(key, code)
        views = calls_named(w, 'camera.set_view')
        self.assertTrue(views and all(v['pitch_deg'] is None and v['roll_deg'] == 0.5 for v in views))
        self.assertEqual((w.doc['pitch_deg'], w.doc['focal_mm']), (0.0, 85.0))      # the start's values stay
        self.assertEqual(info['not_measured'], [])
        self.assertEqual(rec['cells_failed'], 0)

    def test_reference_light_refused(self):
        """measure.light refuses ref1: the cell commits (the Try), there are no trials to rank, the first listed
        HDRI is set at rotation 0, and the episode ends done with no retry."""
        w, rec, info = episode(light_refuse=('ref1',))
        self.assertEqual((info['status'], info['n_retries'], rec['cells_failed']), ('done', 0, 0))
        self.assertEqual(info['not_measured'], ['l1'])
        self.assertEqual(info['trials']['hdri'], 1)
        self.assertEqual([(kw['hdri_id'], kw['rotation_deg']) for kw in calls_named(w, 'env.set_hdri')],
                         [('field_park_01', 0.0)])
        self.assertEqual(len(calls_named(w, 'measure.light')), 1)                # ref1 only: no light is read after
        self.assertEqual(info['units'], 15.0)                                    # two trial renders fewer
        self.assertIn("not_measured l1", w.cells[0]['text'])
        code = '\n'.join(c['code'] for c in w.cells[1:])
        self.assertNotIn('l1', re.findall(r'\b[a-z]+\d*\b', code))
        self.assertAlmostEqual(w.errors()['yaw'], 0.0, places=6)                 # the camera gate still runs
        self.assertEqual(rec['turns'], 10)

    def test_trial_light_refused(self):
        """A trial whose light is refused is never picked, even when its ratio would be the nearest: it stands as
        float("inf") in the pick."""
        hd = [('a_far', 'park nature', 120.0, 60.0, 20.0), ('b_best', 'park nature', 45.0, 26.0, 6.1),
              ('c_mid', 'park nature', 0.0, 40.0, 9.0)]
        w, rec, info = episode(hdris=hd, light_refuse=('b_best',))
        self.assertEqual((info['status'], info['n_retries'], rec['cells_failed']), ('done', 0, 0))
        self.assertEqual(info['not_measured'], ['lh1'])
        self.assertEqual(w.doc['hdri'], 'c_mid')
        self.assertAlmostEqual(w.errors()['light_az'], 0.0, places=6)
        choose = w.cells[3]['code']
        self.assertEqual(choose.count('float("inf")'), 1)
        self.assertNotIn('lh1', re.findall(r'\blh\d\b', choose))

    def test_every_trial_light_refused(self):
        """No trial was read: no pick and no rotation gate; the env stays as the trials left it."""
        w, rec, info = episode(light_refuse=('field_park_01', 'forest_path', 'meadow_04'))
        self.assertEqual((info['status'], info['n_retries'], rec['cells_failed']), ('done', 0, 0))
        self.assertEqual(info['not_measured'], ['lh0', 'lh1', 'lh2', 'lv'])
        self.assertEqual(len(calls_named(w, 'env.set_hdri')), 3)
        self.assertEqual((w.doc['hdri'], w.doc['rotation_deg']), ('meadow_04', 0.0))
        self.assertNotIn('eh', w.cells[3]['code'])

    def test_verify_light_refused(self):
        w, rec, info = episode(light_refuse=('verify',))
        self.assertEqual((info['status'], info['n_retries']), ('done', 0))
        self.assertEqual(info['not_measured'], ['lv'])
        self.assertAlmostEqual(w.errors()['light_az'], 0.0, places=6)

    def test_front_pose_refused(self):
        """camera_pose refuses the agent-view renders: no yaw gate, one set_view, and the episode still ends done."""
        w, rec, info = episode(pose_refuse=('front',))
        self.assertEqual((info['status'], info['n_retries'], rec['cells_failed']), ('done', 0, 0))
        self.assertEqual(info['not_measured'], ['ph', 'pv'])
        self.assertEqual(len(calls_named(w, 'camera.set_view')), 1)

    def test_reference_pose_refused_fails_the_episode(self):
        """The reference's pose is not a Try: a reference without a readable face ends as oracle_failed (never kept)."""
        w, rec, info = episode(pose_refuse=('ref1',))
        self.assertEqual((info['status'], info['fail_kind']), ('oracle_failed', 'cell_failed_twice'))
        self.assertFalse(rec['kept_if_frozen'])

    def test_plans_for_absent_readings_pass_the_static_checks(self):
        for absent, nh in (((), 3), (('l1',), 1), (('lh0',), 3), (('lh0', 'lh1', 'lh2'), 3), (('ph',), 2),
                           (('l1', 'ph', 'pv'), 1), (('lh1', 'lv', 'ph'), 2)):
            with self.subTest(absent=absent):
                plan = O.full_plan(QUERY, nh, absent=absent)
                self.assertEqual(O.plan_problems(plan, QUERY, nh, absent), [])
                self.assertLessEqual(sum(O.units_of(s) for s in plan), 17)
        self.assertEqual(O.env_trials(8, ()), 3)
        self.assertEqual(O.env_trials(8, ('l1',)), 1)
        self.assertEqual(O.env_trials(2, ('lh0',)), 2)
        with self.assertRaises(ValueError):
            O.env_trials_step(2, ('l1',))
        probs = O.plan_problems(O.full_plan(QUERY, 3), QUERY, 3, ('lh1',))        # a plan that reads an absent one
        self.assertTrue(any('lh1' in p and 'not_measured' in p for p in probs), probs)

    def test_not_measured_lines(self):
        self.assertEqual(O.not_measured('light r1: key_az_deg=3\nnot_measured lh1\nnot_measured lh2\nok'),
                         ('lh1', 'lh2'))
        self.assertEqual(O.not_measured('x not_measured lh1\nnot_measured\nnot_measured a b'), ())
        self.assertEqual(O.not_measured(None), ())

    def test_only_this_cells_try_variables_are_taken(self):
        """A `not_measured <var>` line counts only for a Try of the cell it came from (a note or an echoed text that
        names another variable changes nothing)."""
        class Echo(F.FakeWorld):
            def run(self, code):
                r = super().run(code)
                return dict(r, text='not_measured p1\nnot_measured s\n' + r['text'])
        w, rec, info = episode(world=Echo())
        self.assertEqual((info['status'], info['not_measured']), ('done', []))

    def test_trials_set_rotation_zero_over_a_start_rotation(self):
        """R07: a start rotation of 90 is not kept by the trials (KEEP): the fix still lands on the reference."""
        w = F.FakeWorld(hdris=[('h_a', 'park nature', 100.0, 25.0)])
        w.doc['rotation_deg'] = 90.0
        w, rec, info = episode(world=w)
        self.assertEqual(w.rot_emitted[:2], [0.0, 0.0])
        self.assertAlmostEqual(w.errors()['light_az'], 0.0, places=6)

    def test_underscore_classes_and_case_are_found(self):
        """SHOULD 5: P3's classes use underscores; the task's words and find normalise case and _ / space."""
        hd = [('h_a', 'park_nature', 30.0, 25.0), ('h_b', 'Park_Nature', 60.0, 25.0), ('h_c', 'urban_street', 0, 9)]
        w, rec, info = episode(hdris=hd, task=task_for('Park_Nature'))
        self.assertEqual(info['light_query'], 'park nature')
        self.assertEqual(info['trials']['hdri'], 2)
        self.assertEqual(info['status'], 'done')

    def test_light_query_comes_from_the_task_text(self):
        """SHOULD 5: the query is derived from the task text, and a task with no light words is refused."""
        self.assertEqual(O.light_query('ref1 front (beach mountain light), ref2 ...'), 'beach mountain')
        self.assertEqual(O.light_query([{'type': 'text', 'text': 'References: ref1 front (studio).'}]), 'studio')
        self.assertEqual(O.light_query('photographed under Urban_Street light.'), 'urban street')
        for bad in ('Build this person.', [{'type': 'image', 'size': [1, 1]}]):
            with self.assertRaises(ValueError):
                O.OraclePolicy(bad)
        w, rec, info = episode(task=[{'type': 'text', 'text': 'Build this person under studio light.'}])
        self.assertEqual(info['light_query'], 'studio')
        self.assertEqual([kw['query'] for kw in calls_named(w, 'find')], ['studio'])

    def test_camera_gate(self):
        w, rec, info = episode(pose_bias=4.0)
        self.assertEqual(len(calls_named(w, 'camera.set_view')), 2)
        self.assertAlmostEqual(w.errors()['yaw'], 0.0, places=6)
        w, rec, info = episode(pose_bias=1.5)
        self.assertEqual(len(calls_named(w, 'camera.set_view')), 1)         # 1.5 is not above 2 x 1.0

    def test_arguments_bounded_to_api_ranges(self):
        tgt = F.default_world()['target']
        w, rec, info = episode(start=dict(tgt, eye_width=tgt['eye_width'] + 6.0), weak=())
        d = [kw['delta_mm'] for n, kw in w.calls if n == 'face.adjust_eye_width']
        self.assertEqual(d, [-2.46])
        self.assertEqual(info['status'], 'done')
        w, rec, info = episode(sclera_l0=130.0)
        g = calls_named(w, 'eyes.set_sclera_brightness')
        self.assertEqual([x['gain'] for x in g], [0.7])

    def test_weak_features_get_no_edit(self):
        tgt = F.default_world()['target']
        w, rec, info = episode(start={f: tgt[f] + 3.0 for f in F.FEATURES}, weak=('nose_length', 'brow_height'))
        edited = {n for n, _ in w.calls if n.startswith('face.')}
        self.assertNotIn('face.adjust_nose_length', edited)
        self.assertNotIn('face.adjust_brow_height', edited)
        self.assertEqual(len(edited), 8)
        self.assertNotIn('nose_length', info['features_printed'])

    def test_printed_features_reads_rows_not_fit_args(self):
        txt = ('compare_shape ref1 vs r3: d[name][key] for key in target_mm, se_mm, current_mm, jaw_width_mm\n'
               'fit_args: jaw_width_mm=30 nose_length_mm=39 eye_width_se_mm=1')
        self.assertEqual(O.printed_features(txt), ())
        txt += '\neye_width: target_mm=45 se_mm=0.4 current_mm=44.8\n{"brow_height": 3}'
        self.assertEqual(O.printed_features(txt), ('eye_width',))
        txt += "\n{'brow_height': {'se_mm': 0.4, 'target_mm': 50.0, 'current_mm': 49.0}}"
        self.assertEqual(O.printed_features(txt), ('eye_width', 'brow_height'))

    def test_table_form_episode_edits_as_the_key_value_form(self):
        """P13: every R3a face prints the table form (no fit_args row, uniform rows). The same world in the
        table form and in the key=value form gives the same features, the same face edits and a done episode."""
        runs = {}
        for fit_args in (False, True):
            w, rec, info = episode(fit_args=fit_args)
            text = next(c['text'] for c in w.cells if 'compare_shape(' in c['code'])
            runs[fit_args] = (text, info, [(n, kw) for n, kw in w.calls if n.startswith('face.')])
        (t_tab, i_tab, c_tab), (t_kv, i_kv, c_kv) = runs[False], runs[True]
        self.assertIn(': d[name][key]; numbers: target_mm se_mm current_mm form\n', t_tab)
        self.assertNotIn('target_mm=', t_tab)
        self.assertIn('target_mm=', t_kv)
        self.assertEqual((i_tab['status'], i_kv['status']), ('done', 'done'))
        self.assertEqual(i_tab['features_printed'], [f for f in F.FEATURES if f != 'eye_height'])
        self.assertEqual(i_tab['features_printed'], i_kv['features_printed'])
        self.assertTrue(c_tab)
        self.assertEqual(c_tab, c_kv)

    def test_both_fixtures_give_their_rows(self):
        """P13's real lines: the table form and the key=value form each give jaw_width and chin_height."""
        self.assertEqual(O.feature_rows(TABLE_FORM), (('jaw_width', 'chin_height'), []))
        self.assertEqual(O.feature_rows(KV_FORM), (('jaw_width', 'chin_height'), []))
        rows, probs = O.table_rows(TABLE_FORM)
        self.assertEqual(probs, [])
        self.assertEqual(rows['jaw_width'], {'target_mm': 29.35, 'se_mm': 4.9, 'current_mm': 30.0, 'form': 'pair'})
        self.assertEqual(O.table_rows(TABLE_FORM + '\n' + COLOUR_LINE), (rows, []))     # the next print ends the rows
        self.assertEqual(O.table_rows(KV_FORM), ({}, []))

    def test_a_table_row_gives_the_same_targets_as_its_key_value_row(self):
        """The two forms of the same values read the same: P13's fixtures, and measure_text's own two prints of one
        value (with and without a fit_args row: integers, 4+ digits, negatives, an exponent)."""
        rows, _ = O.table_rows(TABLE_FORM)
        kv = kv_values(KV_FORM)
        self.assertEqual(sorted(kv), ['chin_height', 'jaw_width'])
        for f in kv:
            self.assertEqual(rows[f], kv[f])
        vals = [30, 29.35, 138.84, -2.5, 123456.0, 0.4, 7, 12.444, 1e-05, 41.0]
        value = {f: {'target_mm': v, 'se_mm': 0.5 + i, 'current_mm': v + 1, 'form': 'pair'}
                 for i, (f, v) in enumerate(zip(O.FACE_FEATURES, vals))}
        tab = F.PS.measure_text('compare_shape ref1 vs r1', value)
        kvt = F.PS.measure_text('compare_shape ref1 vs r1', dict(value, fit_args={'jaw_width_mm': 30}))
        self.assertIn('; numbers: target_mm se_mm current_mm form', tab)
        self.assertIn('target_mm=', kvt)
        rows, probs = O.table_rows(tab)
        self.assertEqual(probs, [])
        self.assertEqual(O.printed_features(tab), O.FACE_FEATURES)
        self.assertEqual(O.printed_features(kvt), O.FACE_FEATURES)
        kv = kv_values(kvt)
        for f in O.FACE_FEATURES:
            with self.subTest(feature=f):
                self.assertEqual(rows[f], kv[f])
                self.assertEqual(rows[f]['target_mm'], float(F.PS.fmt(value[f]['target_mm'])))

    def test_the_table_maps_columns_by_the_header(self):
        """target_mm is wherever the header puts it (not column 0)."""
        txt = ('compare_shape ref1 vs r1: d[name][key]; numbers: form current_mm se_mm target_mm\n'
               'jaw_width: pair 30 4.9 29.35')
        rows, _ = O.table_rows(txt)
        self.assertEqual(rows['jaw_width'], {'form': 'pair', 'current_mm': 30.0, 'se_mm': 4.9, 'target_mm': 29.35})
        self.assertEqual(O.printed_features(txt), ('jaw_width',))
        txt = ('compare_shape ref1 vs r1: d[name][key]; numbers: se_mm target_mm current_mm form\n'
               'jaw_width: 4.9 29.35 30 pair')
        self.assertEqual(O.table_rows(txt)[0]['jaw_width']['target_mm'], 29.35)

    def test_a_header_without_target_mm_gives_no_feature_row(self):
        txt = TABLE_FORM.replace('numbers: target_mm', 'numbers: goal_mm')
        self.assertEqual(O.feature_rows(txt), ((), ['no key=value feature row and no table header with target_mm']))

    def test_a_table_without_target_mm_is_not_read(self):
        """Another measure's table (no target_mm) is skipped: its rows neither count nor collide with the shape
        rows."""
        other = 'skin_detail r1: d[name][key]; numbers: band_mm level\njaw_width: 2 0.5\nchin_height: 2 0.4'
        self.assertEqual(O.feature_rows(other + '\n' + COLOUR_LINE + '\n' + TABLE_FORM),
                         (('jaw_width', 'chin_height'), []))

    def test_a_wrong_column_count_refuses_the_whole_table(self):
        for bad in ('jaw_width: 29.35 4.9 30 pair extra', 'jaw_width: 29.35 4.9 30', 'jaw_width: ',
                    'jaw_width: 29.35 4.9 30 pair pair'):
            with self.subTest(row=bad):
                txt = TABLE_FORM.replace('jaw_width: 29.35 4.9 30 pair', bad)
                got, why = O.feature_rows(txt)
                self.assertEqual(got, ())                                   # chin_height's good row goes too
                self.assertTrue(any('values for the 4 columns' in w for w in why), why)
                rows, probs = O.table_rows(txt)
                self.assertEqual(rows, {})                                  # all or nothing in table_rows itself
                self.assertEqual(probs, why)

    def test_the_true_flags_follow_the_columns_in_header_order(self):
        head = ('compare_shape ref1 vs r1: d[name][key]; numbers: target_mm se_mm current_mm form; '
                'flags shown when True: weak clipped\n')
        ok = head + ('jaw_width: 29.35 4.9 30 pair\nchin_height: 29.84 3.92 31 pair weak clipped\n'
                     'nose_length: 50 2 51 pair clipped')
        rows, probs = O.table_rows(ok)
        self.assertEqual(probs, [])
        self.assertEqual(rows['chin_height'], {'target_mm': 29.84, 'se_mm': 3.92, 'current_mm': 31.0, 'form': 'pair',
                                               'weak': True, 'clipped': True})
        self.assertEqual(O.printed_features(ok), ('jaw_width', 'chin_height', 'nose_length'))
        for bad in ('chin_height: 29.84 3.92 31 pair clipped weak', 'chin_height: 29.84 3.92 31 pair bogus',
                    'chin_height: 29.84 3.92 31 pair weak weak'):
            with self.subTest(row=bad):
                self.assertEqual(O.feature_rows(head + 'jaw_width: 29.35 4.9 30 pair\n' + bad)[0], ())

    def test_mixed_forms_refuse(self):
        """Both forms in one result give no feature row, whichever comes first."""
        for txt in (KV_FORM + '\n' + COLOUR_LINE + '\n' + TABLE_FORM,
                    TABLE_FORM + '\n' + COLOUR_LINE + '\n' + KV_FORM):
            with self.subTest(first=txt[:40]):
                self.assertEqual(O.feature_rows(txt), ((), ['mixed print forms: key=value feature rows and a table '
                                                            'header in one result']))
        self.assertEqual(O.printed_features(TABLE_FORM + "\n{'brow_height': {'target_mm': 50.0}}"), ())

    def test_a_non_number_drops_only_its_row(self):
        """Numbers only in target_mm, se_mm and current_mm (integers count; None, nan, inf, a word, 1e999, 1_0 do
        not): a row without them is no feature row; the other rows stay; no row left is no_feature_row. 'form' is a
        word."""
        for bad in ('None', 'nan', 'inf', 'x', '1e999', '29.35.1', '--3', '1_0'):
            for col in range(3):
                vals = ['29.35', '4.9', '30', 'pair']
                vals[col] = bad
                with self.subTest(value=bad, column=col):
                    txt = TABLE_FORM.replace('jaw_width: 29.35 4.9 30 pair', 'jaw_width: ' + ' '.join(vals))
                    self.assertEqual(O.feature_rows(txt), (('chin_height',), []))
        self.assertEqual(O.printed_features(TABLE_FORM.replace(' pair', ' 7')), ('jaw_width', 'chin_height'))
        none = TABLE_FORM.replace('29.35', 'None').replace('29.84', 'None')
        self.assertEqual(O.feature_rows(none),
                         ((), ['no table row with numbers in its target_mm, se_mm and current_mm columns']))
        self.assertEqual(O.table_number('30'), 30.0)
        self.assertEqual(O.table_number('-1.5e+02'), -150.0)

    def test_a_malformed_table_refuses(self):
        """A header with no rows, a column named twice, or a row given twice refuses the whole table."""
        head = TABLE_FORM.split('\n')[0]
        self.assertEqual(O.feature_rows(head + '\n' + COLOUR_LINE)[1],
                         ["table header 'target_mm se_mm current_mm form': no rows under it"])
        twice = TABLE_FORM.replace('current_mm form', 'current_mm target_mm').replace(' pair', ' 29')
        self.assertEqual(O.feature_rows(twice)[0], ())
        self.assertIn('a column is named twice', O.feature_rows(twice)[1][0])
        dup = TABLE_FORM + '\njaw_width: 29.35 4.9 30 pair'
        self.assertEqual(O.feature_rows(dup), ((), ['jaw_width: two rows']))

    def test_the_rows_end_at_the_first_other_line(self):
        """Only the lines right after the header are rows: a later '<word>: ...' line (a note) is not read."""
        for later in ('note: eye_height weak', 'jaw_width: see above', 'jaw_width: 1 2 3 pair'):
            with self.subTest(later=later):
                txt = TABLE_FORM + '\n' + COLOUR_LINE + '\n' + later
                self.assertEqual(O.feature_rows(txt), (('jaw_width', 'chin_height'), []))

    def test_a_malformed_table_in_an_episode_is_no_feature_row(self):
        """End to end: a table row with an extra value, or both forms in the cell, ends the episode oracle_failed with
        kind no_feature_row and the reason, before any face edit; never kept, no crash."""
        def corrupt(edit):
            class W(F.FakeWorld):
                def run(self, code):
                    r = super().run(code)
                    if 's = cg.measure.compare_shape(refs=["ref1"], renders=rf)' in code:
                        r = dict(r, text=edit(r['text']))
                    return r
            return W(fit_args=False)

        def extra(text):
            return re.sub(r'^(jaw_width: .*)$', r'\1 extra', text, count=1, flags=re.M)

        def mixed(text):
            return text + '\nnose_length: target_mm=50 se_mm=1 current_mm=51 form=pair'
        for edit, why in ((extra, 'values for the 4 columns'), (mixed, 'mixed print forms')):
            with self.subTest(edit=edit.__name__):
                w, rec, info = episode(world=corrupt(edit))
                self.assertEqual((info['status'], info['fail_kind'], info['features_printed']),
                                 ('oracle_failed', 'no_feature_row', []))
                self.assertIn(why, info['why'])
                self.assertIsNone(rec.get('crash'))
                self.assertFalse(rec['kept_if_frozen'])
                self.assertEqual([n for n, _ in w.calls if n.startswith('face.')], [])

    def test_note_lines_do_not_trip_the_parses(self):
        """A note naming a weak feature or the HDRI mark is not a feature row or a listing entry."""
        txt = ('note: eye_height: weak, not printed\nnote: entries are HDRI (env.set_hdri) ids\n'
               'jaw_width: target_mm=30 se_mm=0.4 current_mm=31')
        self.assertEqual(O.printed_features(txt), ('jaw_width',))
        self.assertEqual(O.listed_count("listed 2\nnote: listed 5 before the filter\na: x HDRI (env.set_hdri)"), 2)

        class Noisy(F.FakeWorld):
            def run(self, code):
                r = super().run(code)
                if 'cg.find(' in code:
                    r = dict(r, text=r['text'] + '\nnote: entries are HDRI (env.set_hdri) ids')
                return r
        w, rec, info = episode(world=Noisy(hdris=[('h_a', 'park nature', 30.0, 25.0)]))
        self.assertEqual(info['trials']['hdri'], 1)
        self.assertEqual(info['status'], 'done')

    def test_rows_layout_compare_shape_is_oracle_failed(self):
        """MUST 2 runtime guard (the reviewer's probe): a compare_shape print in a rows-table layout the oracle does
        not read gives oracle_failed, never a kept zero-edit episode."""
        class Table(F.FakeWorld):
            def run(self, code):
                r = super().run(code)
                if 's = cg.measure.compare_shape(refs=["ref1"], renders=rf)' in code:
                    out = []
                    for ln in r['text'].splitlines():
                        if ': target_mm=' in ln:
                            name, rest = ln.split(': ', 1)
                            out.append(name + '  ' + rest.replace('=', ' '))
                        else:
                            out.append(ln)
                    r = dict(r, text='\n'.join(out))
                return r
        w, rec, info = episode(world=Table())
        self.assertEqual(info['status'], 'oracle_failed')
        self.assertIn('no feature row', info['why'])
        self.assertEqual(info['features_printed'], [])
        self.assertFalse(rec['kept_if_frozen'])
        self.assertEqual([n for n, _ in w.calls if n.startswith('face.')], [])

    def test_bases_are_the_printed_current_values(self):
        """SHOULD 4 (the reviewer's probe): a start sclera gain of 0.9 is read (doc.get, printed) and used as the
        base: the sclera lands on the reference. The tone offset row is read and printed too."""
        w = F.FakeWorld(sclera_l0=90.0, ref=dict(F.default_world()['ref'], sclera_l=90.0, lab=(54.0, 14.0, 20.0)))
        w.doc['gain'], w.doc['lighter_share'] = 0.9, 0.05
        w, rec, info = episode(world=w)
        e = w.errors()
        self.assertAlmostEqual(e['sclera_dl'], 0.0, places=6)
        self.assertAlmostEqual(w.doc['gain'], 1.0, places=9)
        self.assertIn("{'gain': 0.9}", w.cells[0]['text'])
        self.assertIn("'lighter_share': 0.05", w.cells[0]['text'])
        self.assertEqual([kw['call'] for kw in calls_named(w, 'doc.get')], list(O.BASE_ROWS))

    def test_start_tone_offset_does_not_bias_the_pick(self):
        """fix1b item 5 (the reviewer's probe B): the offset is reset to its api default before the tone trials, so a
        start lighter_share of 0.05 gives the same pick and the same final offsets as a start at 0 (before fix1b the
        pick moved from T2_medium to T3_tan)."""
        def probe(gain, lighter):
            w = F.FakeWorld(sclera_l0=90.0, ref=dict(F.default_world()['ref'], sclera_l=90.0))
            w.doc['gain'], w.doc['lighter_share'] = gain, lighter
            episode(world=w)
            return w
        b, c = probe(0.9, 0.05), probe(1.0, 0.0)
        self.assertEqual(b.doc['tone'], c.doc['tone'])
        self.assertEqual(b.doc['tone'], 'T2_medium')
        self.assertEqual((b.doc['lighter_share'], b.doc['warmer_share']),
                         (c.doc['lighter_share'], c.doc['warmer_share']))
        self.assertAlmostEqual(b.errors()['skin_de'], c.errors()['skin_de'], places=9)
        off = calls_named(b, 'skin.set_tone_offset')
        self.assertEqual(off[0], RESET)
        first_trial = [n for n, _ in b.calls].index('skin.set_tone')
        self.assertLess([n for n, _ in b.calls].index('skin.set_tone_offset'), first_trial)

    def test_steps_use_the_measured_slopes(self):
        """fix1b (12:58): the sclera and face steps are divided by the measured slope. P5's sclera slope (about 34
        dL per unit gain) with the stand-in 100 removes only a third of dL; with the slope pinned at 34 it lands."""
        def run(slope_const, face_const=1.0):
            names = {'slope: eyes.set_sclera_brightness.gain dL': slope_const,
                     **{f'slope: face.adjust_{f}.delta_mm current_mm': face_const for f in O.FACE_FEATURES}}
            old = {n: TB.CONSTANTS[n] for n in names}
            try:
                TB.CONSTANTS.update(names)
                w = F.FakeWorld(sclera_slope=34.0, face_slope=0.8, ref=dict(F.default_world()['ref'], sclera_l=84.0))
                episode(world=w)
            finally:
                TB.CONSTANTS.update(old)
            return w
        base = episode()[0].errors()['face_mm']                    # slope 1 world, slope 1 constants
        w = run(100.0)
        self.assertAlmostEqual(w.errors()['sclera_dl'], 6.0 * (1 - 34.0 / 100.0), places=6)   # 6 -> 3.96
        self.assertGreater(w.errors()['face_mm'], base + 0.05)
        w = run(34.0, 0.8)
        self.assertAlmostEqual(w.errors()['sclera_dl'], 0.0, places=6)
        self.assertAlmostEqual(w.errors()['face_mm'], base, places=6)

    def test_yaw_fix_uses_the_measured_slope(self):
        """fix1b: the yaw fix is divided by the measured slope: in a world whose agent view turns 1.2 deg per set
        degree, the slope pinned at 1.2 lands, the stand-in 1 does not."""
        n = 'slope: camera.set_view.yaw_deg yaw_deg'
        old = TB.CONSTANTS[n]
        out = {}
        try:
            for k in (1.0, 1.2):
                TB.CONSTANTS[n] = k
                w = F.FakeWorld(yaw_slope=1.2, pose_bias=3.0)
                episode(world=w)
                out[k] = w.errors()['yaw']
        finally:
            TB.CONSTANTS[n] = old
        self.assertLess(abs(out[1.2]), 0.02)
        self.assertGreater(abs(out[1.0]), 0.5)

    def test_rotation_difference_is_folded_before_the_slope(self):
        """A difference of -345 deg is +15: with a measured slope of 0.98 the fix is 15 / 0.98, not -345 / 0.98 mod
        360."""
        n = 'slope: env.set_hdri.rotation_deg key_az_deg'
        old = TB.CONSTANTS[n]
        try:
            TB.CONSTANTS[n] = 0.98
            w = F.FakeWorld(hdris=[('h_a', 'park nature', 175.0, 25.0)],
                            ref=dict(F.default_world()['ref'], key_az_deg=-170.0))
            episode(world=w)
        finally:
            TB.CONSTANTS[n] = old
        self.assertAlmostEqual(w.rot_emitted[-1], 15.0 / 0.98, places=6)

    def test_clip_hits_are_counted(self):
        """fix1b: a sclera target the 0.7-1.1 range cannot reach ends on the bound, and clip_hits counts it."""
        w, rec, info = episode(ref=dict(F.default_world()['ref'], sclera_l=60.0))
        self.assertEqual(w.doc['gain'], 0.7)
        hits = O.clip_hits(w.calls)
        self.assertEqual([(h['call'], h['arg'], h['bound']) for h in hits],
                         [('eyes.set_sclera_brightness', 'gain', 'lo')])
        w, rec, info = episode()
        self.assertEqual(O.clip_hits(w.calls), [])
        hi = C.api_range('face.adjust_jaw_width', 'delta_mm')[1]
        self.assertEqual(O.clip_hits([('face.adjust_jaw_width', {'delta_mm': hi}), ('render', {})]),
                         [{'call': 'face.adjust_jaw_width', 'arg': 'delta_mm', 'value': hi, 'bound': 'hi'}])

    def test_picks_use_full_precision(self):
        """Picks read the kernel's values (full precision), as the gates do: values that print alike still order."""
        ns = {'cs0': {'de2000': 1.23449}, 'cs1': {'de2000': 1.23441}}
        code = C.format_step([C.Assign('es', [C.Ref('cs0', 'de2000'), C.Ref('cs1', 'de2000')]),
                              C.Assign('k', C.ArgMin('es'))])
        exec(code, ns)
        self.assertEqual(ns['k'], 1)
        self.assertEqual(f"{1.23449:.4g}", f"{1.23441:.4g}")

    def test_deterministic(self):
        a, _, _ = episode()
        b, _, _ = episode()
        self.assertEqual([c['code'] for c in a.cells], [c['code'] for c in b.cells])

    def test_c13_over_the_bound_is_not_kept(self):
        """R02: a record over the bound is c13_ok False and never kept."""
        old = O.TOKEN_BOUND
        try:
            O.TOKEN_BOUND = 1000
            w, rec, info = episode()
        finally:
            O.TOKEN_BOUND = old
        self.assertEqual(info['status'], 'done')
        self.assertFalse(rec['c13_ok'])
        self.assertFalse(rec['kept_if_frozen'])

    def test_c13_tokens_and_shapes(self):
        w, rec, info = episode()
        self.assertTrue(rec['c13_ok'])
        self.assertLessEqual(rec['n_tokens'], O.TOKEN_BOUND)
        self.assertEqual(rec['n_tokens'], O.record_tokens(rec['messages']))
        imgs = [x['size'] for m in rec['messages'] if m['role'] == 'tool' and isinstance(m['content'], list)
                for x in m['content'] if x.get('type') == 'image']
        self.assertEqual(imgs, [[768, 1024], [768, 1024]])


class TestPinnedTables(T.Base):
    """Ruled 21 Nov (R2h-real): with STANDIN False a dry (non-frozen) run loads the pinned K, noise and slope values
    when oracle_tables is imported, as the frozen run does, and refuses to go on when a pin does not load. With
    STANDIN True the stand-ins stay, labelled."""

    def fresh(self, edit=None):
        """oracle_tables' source run again as a new module (its import-time load included), optionally edited."""
        with open(TB.__file__, encoding='utf-8') as f:
            src = f.read()
        if edit:
            new = edit(src)
            self.assertNotEqual(new, src)
            src = new
        mod = types.ModuleType('oracle_tables_fresh')
        mod.__file__ = TB.__file__
        exec(compile(src, TB.__file__, 'exec'), mod.__dict__)
        return mod

    def flag(self, value):
        return lambda src: re.sub(r'^STANDIN = (True|False)$', f'STANDIN = {value}\n_WAS = \\1', src, flags=re.M)

    def pinned(self, mod):
        out = {}
        for key, pin in mod.SOURCES.items():
            with open(pin['path'], 'rb') as f:
                out.update(json.loads(f.read())['constants'])
        return out

    def test_standin_true_keeps_the_labelled_standins(self):
        mod = self.fresh(self.flag('True'))
        self.assertIs(mod.load_pinned(), False)
        self.assertEqual(mod.LOADED, {})
        self.assertEqual(mod.CONSTANTS, mod.STANDIN_VALUES)
        self.assertEqual(set(mod.PROVENANCE.values()), {'standin'})
        self.assertEqual(mod.problems(frozen=False), [])
        self.assertIn('oracle_tables.STANDIN is True', ' '.join(mod.problems(frozen=True)))

    def test_standin_false_without_pins_refuses(self):
        """STANDIN False with a pin still None would write stand-in numbers under a 'not stand-in' flag."""
        unpin = lambda src: re.sub(r"(?s)\nSOURCES = \{.*?\n\}\n", "\nSOURCES = {'k': None, 'noise': None, "
                                   "'conventions': None}\n", self.flag('False')(src), count=1)
        if any(v is None for v in TB.SOURCES.values()):
            unpin = self.flag('False')
        with self.assertRaisesRegex(RuntimeError, "did not load.*source pin 'k' is None"):
            self.fresh(unpin)

    @T.unittest.skipIf(TB.STANDIN or any(v is None for v in TB.SOURCES.values()) or TB.NOT_INCLUDED, NO_TABLES)
    def test_a_dry_import_loads_the_pinned_values(self):
        mod = self.fresh()
        want = self.pinned(mod)
        self.assertEqual(sorted(mod.LOADED), sorted(mod.SOURCES))
        self.assertEqual(sorted(want), sorted(n for n in mod.CONSTANTS if not n.startswith('unit: ')))
        for n, v in want.items():
            self.assertEqual(mod.CONSTANTS[n], float(v), n)
            self.assertIn(mod.PROVENANCE[n], mod.SOURCES, n)
        self.assertNotEqual(mod.CONSTANTS, mod.STANDIN_VALUES)
        self.assertEqual(mod.problems(frozen=False), [])

    @T.unittest.skipIf(TB.STANDIN or any(v is None for v in TB.SOURCES.values()) or TB.NOT_INCLUDED, NO_TABLES)
    def test_a_pin_that_does_not_load_stops_the_import(self):
        sha = TB.SOURCES['noise']['sha256']
        with self.assertRaisesRegex(RuntimeError, "did not load.*source 'noise': sha256"):
            self.fresh(lambda src: src.replace(sha, '0' * 64))

    @T.unittest.skipIf(TB.STANDIN or any(v is None for v in TB.SOURCES.values()) or TB.NOT_INCLUDED, NO_TABLES)
    def test_dry_cells_print_the_pinned_constants(self):
        """A dry policy's cells carry the pinned numbers (what this process held before setUpModule's stand-ins)."""
        want = self.pinned(TB)
        mine = table_state()
        try:
            set_table_state(_TABLES[-1])
            self.assertEqual({n: TB.CONSTANTS[n] for n in want}, {n: float(v) for n, v in want.items()})
            self.assertFalse(O.OraclePolicy(TASK, frozen=False).frozen)
            code = '\n'.join(C.format_step(s) for s in O.full_plan(QUERY))
        finally:
            set_table_state(mine)
        k = float(want['k: skin.tone_offset'])
        for name in ('noise: measure.light.key_az_deg', 'noise: measure.camera_pose.yaw_deg',
                     'noise: measure.compare_colour.de2000.cheeks', 'noise: measure.compare_colour.dL.sclera'):
            self.assertIn(f'> ({k!r} * {float(want[name])!r}):', code, name)
        for name in ('slope: eyes.set_sclera_brightness.gain dL', 'slope: skin.set_tone_offset.lighter_share dL',
                     'slope: face.adjust_eye_width.delta_mm current_mm'):
            self.assertIn(f' / {float(want[name])!r})', code, name)
        standin = '\n'.join(C.format_step(s) for s in O.full_plan(QUERY))
        self.assertIn(f"> (2.0 * {TB.STANDIN_VALUES['noise: measure.compare_colour.dL.sclera']!r}):", standin)
        self.assertNotEqual(standin, code)


class TestStops(T.Base):
    def test_retry_once_then_succeed(self):
        w = Flaky(lambda code: 'compare_shape' in code and 'rf' in code)
        _, rec, info = episode(world=w)
        self.assertEqual(info['status'], 'done')
        self.assertEqual([s['retry'] for s in info['steps']].count(True), 1)
        self.assertEqual(rec['turns'], 11)
        self.assertTrue(rec['kept_if_frozen'])
        self.assertEqual(rec['n_retries'], 1)                            # SHOULD 13: at the record's top level

    def test_two_failures_abort_as_oracle_failed(self):
        w = Flaky(lambda code: 'skin.set_tone' in code, fails=2)
        _, rec, info = episode(world=w)
        self.assertEqual(info['status'], 'oracle_failed')
        self.assertIn('failed twice', info['why'])
        self.assertTrue(rec['submitted'])
        self.assertFalse(rec['kept'])
        self.assertEqual(calls_named(w, 'face.adjust_jaw_width'), [])

    def test_retries_never_pass_the_budget(self):
        """Every cell fails once: the retries spend units until the face measure's retry would pass 24 (6 + 2 + 8 +
        2 + 4 = 22, plus 4); it aborts there."""
        w = Flaky(lambda code: True)
        _, rec, info = episode(world=w)
        self.assertEqual(info['status'], 'oracle_failed')
        self.assertIn('units', info['why'])
        self.assertLessEqual(info['units'], O.BUDGET)
        self.assertEqual(info['steps'][-1]['phase'], 'face_measure')
        self.assertEqual(info['units'], 22.0)

    def test_short_listings(self):
        hd = [('h_a', 'park nature', 30.0, 25.0), ('h_b', 'park nature', 60.0, 25.0)]
        w, rec, info = episode(hdris=hd)
        self.assertEqual(info['trials'], {'hdri': 2, 'tone': 4})
        self.assertEqual(info['status'], 'done')
        self.assertEqual(info['units'], 2 + 1 + 4 + 1 + 4 + 4)

    def test_no_listing_fails(self):
        w, rec, info = episode(light='desert dunes')
        self.assertEqual(info['status'], 'oracle_failed')
        self.assertIn('0 HDRIs', info['why'])
        self.assertFalse(rec['kept'])

    def test_c13_counter_small_n_stops_at_the_second_refusal(self):
        """fix1b item 6: below 50 episodes the 2 % rate does not apply: one refusal does not stop, the second does."""
        c = O.C13Counter()
        for i in range(9):
            c.add('full', 12000)
        self.assertFalse(c.add('full', 16001))
        self.assertEqual(c.stop(), [])                   # 1 of 10 is over 2 %, but n < 50
        for i in range(38):
            c.add('full', 12000)
        self.assertEqual(c.seen['full'], 48)
        self.assertFalse(c.add('full', 16001))
        self.assertEqual(c.stop(), ['full'])            # the second refusal, at n = 49
        c = O.C13Counter()
        for i in range(48):
            c.add('full', 12000)
        self.assertFalse(c.add('full', 16001))
        self.assertEqual((c.seen['full'], c.stop()), (49, []))   # 1 of 49 is over 2 %, but n < 50: runs on

    def test_c13_counter_stops_above_two_percent(self):
        """fix1b item 6: from 50 episodes, 2 % applies: 1 of 50 and 2 of 100 run on; the refusal past 2 % stops."""
        c = O.C13Counter()
        for i in range(49):
            c.add('full', 12000)
        self.assertFalse(c.add('full', 16001))
        self.assertEqual((c.seen['full'], c.stop()), (50, []))   # 1 of 50: 2 %, not over
        for i in range(49):
            c.add('full', 12000)
        self.assertFalse(c.add('full', 16001))
        self.assertEqual((c.seen['full'], c.stop()), (100, []))  # 2 of 100: the second refusal, but n >= 50
        self.assertTrue(c.add('full', 12000))
        self.assertTrue(c.add('full', 12000))
        self.assertFalse(c.add('full', 16001))
        self.assertEqual(c.stop(), ['full'])            # 3 of 103 is over: latched
        for i in range(200):
            c.seen['full'] += 1                          # more episodes would bring the share down: still stopped
        self.assertEqual(c.stop(), ['full'])
        with self.assertRaises(RuntimeError):
            c.add('full', 12000)

    def test_c13_counter_is_wired_into_run_oracle_on_the_exported_record(self):
        """NIT: the counter recounts the record as exported (a longer system prompt counts) and refuses a stopped
        stratum before the episode starts."""
        c = O.C13Counter()
        w, rec, info = episode(counter=c, stratum='full')
        self.assertEqual(c.seen, {'full': 1})
        self.assertEqual(rec['n_tokens_exported'], rec['n_tokens'])
        long = ' '.join(f'w{i}' for i in range(6000))                  # ~17,000 tokens on its own
        long_sys = lambda r: [dict(r['messages'][0], content=long)] + r['messages'][1:]   # noqa: E731
        w, rec, info = episode(counter=c, stratum='full', export=long_sys)
        self.assertGreater(rec['n_tokens_exported'], O.TOKEN_BOUND)
        self.assertFalse(rec['kept_if_frozen'])
        self.assertEqual(c.stop(), [])                   # one refusal of 2, n < 50
        w, rec, info = episode(counter=c, stratum='full', export=long_sys)
        self.assertEqual(c.stop(), ['full'])            # the second
        with self.assertRaises(RuntimeError):
            episode(counter=c, stratum='full')

    def test_turn_cap_is_oracle_failed(self):
        """R22: the cap stops the episode after exactly turn_cap model turns, and that is oracle_failed."""
        w, rec, info = episode(turn_cap=5)
        self.assertEqual(rec['stop'], 'turn cap')
        self.assertEqual(rec['turns'], 5)
        self.assertEqual(info['status'], 'oracle_failed')
        self.assertIn('turn cap', info['why'])
        self.assertFalse(rec['kept_if_frozen'])

    def test_missing_start_row_is_oracle_failed_at_once(self):
        """15:1x: a start row the document does not set is oracle_failed at once (no retry), kind start_row_missing;
        no corrective call guesses a base."""
        for row in O.BASE_ROWS:
            with self.subTest(row=row):
                w, rec, info = episode(unset_rows=(row,))
                self.assertEqual(info['status'], 'oracle_failed')
                self.assertEqual(info['fail_kind'], 'start_row_missing')
                self.assertIn(row, info['why'])
                self.assertEqual(info['n_retries'], 0)
                self.assertFalse(rec['kept_if_frozen'])
                self.assertEqual([n for n, _ in w.calls if n in O.BASE_ROWS], [])

    def test_fail_kinds_are_counted_by_pattern(self):
        for why, kind in (('start row missing: x', 'start_row_missing'), ('step 3 (env_choose) failed twice',
                                                                          'cell_failed_twice'),
                          ('step 2 (env_trials) needs 4.0 units; 22.0 of 24 spent', 'over_budget'),
                          ('find listed 0 HDRIs', 'find_empty'), ('compare_shape printed no feature row x',
                                                                 'no_feature_row'),
                          ('submit refused: x', 'submit_refused'), ('stopped without a submit (cap)',
                                                                   'stopped_without_submit'),
                          ('step 7: a literal', 'plan_refused'), (None, None)):
            self.assertEqual(O.fail_kind(why), kind, why)
        self.assertIsNone(O.missing_start_row('doc.get: face.x {} is not set'))
        self.assertEqual(O.missing_start_row("Refused: doc.get: skin.set_tone_offset {} is not set"),
                         'skin.set_tone_offset')

    def test_refused_submit_is_oracle_failed(self):
        """MUST 1: a submit the server refuses (a guard, a failed rebuild) is oracle_failed and never kept."""
        class BadSubmit(F.FakeWorld):
            def submit(self):
                self.submitted, self.closed = True, True
                return {'text': 'refused: guard refused at submit', 'images': [], 'ok': False}
        w, rec, info = episode(world=BadSubmit())
        self.assertEqual(info['status'], 'oracle_failed')
        self.assertIn('submit refused', info['why'])
        self.assertTrue(rec['submitted'])
        self.assertFalse(rec['submit_ok'])
        self.assertFalse(info['submit_ok'])
        self.assertFalse(rec['kept_if_frozen'])
        w, rec, info = episode()
        self.assertTrue(rec['submit_ok'] and info['submit_ok'])
        self.assertEqual(info['status'], 'done')

    def test_validity_hook(self):
        """MUST 1's hook: once given (reward_v2.validity through P25), kept also needs it."""
        w, rec, info = episode(validity=lambda r: False)
        self.assertFalse(rec['validity'])
        self.assertFalse(rec['kept_if_frozen'])
        w, rec, info = episode(validity=lambda r: True)
        self.assertTrue(rec['kept_if_frozen'])

    def test_keep_needs_frozen_mode_and_pinned_tables(self):
        """SHOULD 7: kept only in frozen mode with tables that are not stand-ins; else not_for_training."""
        rec = {'submitted': True, 'submit_ok': True, 'c13_ok': True, 'messages': []}
        info = {'status': 'done', 'frozen': True, 'tables_standin': False, 'n_retries': 0}
        r = P.stamp(dict(rec), info)
        self.assertTrue(r['kept'])
        self.assertNotIn('not_for_training', r)
        for over in ({'frozen': False}, {'tables_standin': True}, {'status': 'oracle_failed'}):
            with self.subTest(over=over):
                r = P.stamp(dict(rec), dict(info, **over))
                self.assertFalse(r['kept'])
        self.assertTrue(P.stamp(dict(rec), dict(info, tables_standin=True))['not_for_training'])
        self.assertFalse(P.stamp(dict(rec, submit_ok=False), info)['kept'])


SMALL_UNDO = {'family': 'undo_replace', 'call': 'skin.set_tone_offset', 'args': {'lighter_share': 0.05},
              'instruction': 'Undo the last change, then set lighter_share to 0.05.'}


# A small task shows its pictures: a P1 render of the agent view before the edit (no picture cell before an
# instructed undo, which must come first) and one after it, each shown
PIC0 = 'r0 = cg.render(views=["front"], tier="P1")\ncg.show(*r0)'
PIC1 = '\nr1 = cg.render(views=["front"], tier="P1")\ncg.show(*r1)'


class TestSmall(T.Base):
    def test_undo_replace_undoes_first(self):
        cells, info = O.small_cells(SMALL_UNDO)
        self.assertEqual(info['undo_kind'], 'instructed')
        self.assertEqual(cells, ['cg.doc.undo(cells=1)\ncg.skin.set_tone_offset(lighter_share=0.05)' + PIC1])

    def test_instructed_edit_and_keep(self):
        for fam in ('instructed_edit', 'keep'):
            cells, info = O.small_cells({'family': fam, 'call': 'face.adjust_nose_length', 'args': {'delta_mm': 2},
                                         'instruction': 'Lengthen the nose by 2 mm.'})
            self.assertEqual(cells, [PIC0, 'cg.face.adjust_nose_length(delta_mm=2)' + PIC1])
            self.assertIsNone(info['undo_kind'])

    def test_refused_small_tasks(self):
        i = {'instruction': 'Do it: 1.'}
        for task in ({'family': 'instructed_edit', 'call': 'face.fit_measured', 'args': {}},
                     {'family': 'instructed_edit', 'call': 'eyes.set_iris_colour', 'args': {}},
                     {'family': 'instructed_edit', 'call': 'measure.light', 'args': {}},
                     {'family': 'fork_compare', 'call': 'face.adjust_nose_length', 'args': {'delta_mm': 1}},
                     {'family': 'instructed_edit', 'call': 'hair.set_length', 'args': {}}):
            with self.subTest(task=task):
                with self.assertRaises(ValueError):
                    O.small_cells(dict(task, **i))

    def test_given_values_must_be_stated_in_the_instruction(self):
        """NIT: a Given value is the task's stated number: it must be written in the instruction."""
        with self.assertRaisesRegex(ValueError, 'not stated'):
            O.small_cells(dict(SMALL_UNDO, instruction='Undo the last change, then make the skin a bit lighter.'))
        with self.assertRaisesRegex(ValueError, 'instruction'):
            O.small_cells({k: v for k, v in SMALL_UNDO.items() if k != 'instruction'})

    def test_failed_small_cell_is_not_done(self):
        """R19: a small task whose cell fails is oracle_failed."""
        w = F.FakeWorld()
        rec = P.run_small(dict(SMALL_UNDO), P.StepEpisode(w, SMALL_UNDO['instruction']), frozen=False)
        self.assertEqual(rec['oracle_status'], 'oracle_failed')            # nothing to undo: the cell fails
        self.assertEqual(rec['cells_failed'], 1)
        self.assertTrue(rec['not_for_training'])

    def test_refused_small_submit_is_not_done(self):
        class BadSubmit(F.FakeWorld):
            def submit(self):
                return {'text': 'refused: rebuild failed', 'images': [], 'ok': False}
        w = BadSubmit()
        w.run('cg.skin.set_tone_offset(lighter_share=0.1)')
        rec = P.run_small(dict(SMALL_UNDO), P.StepEpisode(w, SMALL_UNDO['instruction']), frozen=False)
        self.assertFalse(rec['submit_ok'])
        self.assertEqual(rec['oracle_status'], 'oracle_failed')

    def test_run_small_reads_the_inputs_mode_by_default(self):
        """N1 of the fix1b check: run_small(frozen=None) asks r2_inputs: kept in frozen mode, else not_for_training."""
        old = O.INP.summary
        try:
            for mode, kept in (('frozen', True), ('dev', False)):
                with self.subTest(mode=mode):
                    O.INP.summary = lambda mode=mode: {'mode': mode}
                    w = F.FakeWorld()
                    w.run('cg.skin.set_tone_offset(lighter_share=0.1)')
                    rec = P.run_small(dict(SMALL_UNDO), P.StepEpisode(w, SMALL_UNDO['instruction']))
                    self.assertEqual(rec['oracle_status'], 'done')
                    self.assertIs(rec['kept'], kept)
                    self.assertEqual(rec.get('not_for_training'), None if kept else True)
        finally:
            O.INP.summary = old

    def test_undo_replace_on_the_fake(self):
        w = F.FakeWorld()
        w.run('cg.skin.set_tone_offset(lighter_share=0.1)')
        rec = P.run_small(dict(SMALL_UNDO), P.StepEpisode(w, SMALL_UNDO['instruction']), frozen=False)
        self.assertEqual(rec['oracle_status'], 'done')
        self.assertEqual([n for n, _ in w.calls], ['skin.set_tone_offset', 'doc.undo', 'skin.set_tone_offset',
                                                   'render'])
        self.assertEqual(w.doc['lighter_share'], 0.05)
        self.assertTrue(rec['kept_if_frozen'] and rec['submit_ok'])
        self.assertFalse(rec['kept'])                                    # SHOULD 7: not frozen
        self.assertTrue(rec['not_for_training'])
        w = F.FakeWorld()
        w.run('cg.skin.set_tone_offset(lighter_share=0.1)')
        rec = P.run_small(dict(SMALL_UNDO), P.StepEpisode(w, SMALL_UNDO['instruction']), frozen=True)
        self.assertTrue(rec['kept'])
        self.assertNotIn('not_for_training', rec)


FIX = {'family': 'instructed_edit', 'call': 'face.adjust_nose_length', 'args': {'delta_mm': -1.5},
       'instruction': 'Make the edit the last cell meant to make.',
       'history': [{'cell': 'cg.face.adjust_nose_length(delta=-1.5)'}]}


def solved(task):
    """O.small_cells(task) where a test needs it to succeed: a refusal fails as an assertion, never an error."""
    try:
        return O.small_cells(task)
    except ValueError as e:
        raise AssertionError(f'the oracle refused: {e}') from None


class TestSmallHistory(T.Base):
    """R2g-a Q3: a number the model read in a planted history cell's code counts as stated, for
    instructed_edit only (fix_traceback's value is the failed cell's); never a cell's result, never for keep (its
    instruction holds its edit's numbers: review N3) or undo_replace (its history is the edit being undone); a
    malformed history fails closed."""

    def test_a_history_cell_states_the_value(self):
        cells, info = solved(FIX)
        self.assertEqual(cells, [PIC0, 'cg.face.adjust_nose_length(delta_mm=-1.5)' + PIC1])
        self.assertIsNone(info['undo_kind'])
        self.assertEqual(O.history_cells(FIX), ['cg.face.adjust_nose_length(delta=-1.5)'])
        keep = dict(FIX, family='keep', history=[{'cell': 'cg.skin.set_tone_offset(lighter_share=0.05)'},
                                                 {'cell': 'x = 2; cg.face.adjust_nose_length(amount=-1.5)'}])
        with self.assertRaisesRegex(ValueError, 'not stated'):          # N3: keep reads only its instruction
            O.small_cells(keep)
        self.assertEqual(solved(dict(keep, instruction='Keep the last edit. Now also change nose length by '
                                                       '-1.5 mm.'))[0],
                         [PIC0, 'cg.face.adjust_nose_length(delta_mm=-1.5)' + PIC1])

    def test_without_the_history_the_value_is_not_stated(self):
        with self.assertRaisesRegex(ValueError, 'not stated'):
            O.small_cells({k: v for k, v in FIX.items() if k != 'history'})
        with self.assertRaisesRegex(ValueError, 'not stated'):
            O.small_cells(dict(FIX, history=None))
        with self.assertRaisesRegex(ValueError, 'not stated'):
            O.small_cells(dict(FIX, history=[{'cell': 'cg.face.adjust_nose_length(delta=-1.6)'}]))
        with self.assertRaisesRegex(ValueError, 'not stated'):
            O.small_cells(dict(FIX, history=[{'cell': 'cg.face.adjust_nose_length(delta=-1.55)'}]))

    def test_a_result_never_states_a_value(self):
        t = dict(FIX, history=[{'cell': 'cg.face.adjust_nose_length(delta=x)',
                                'result': 'ChargenError: delta=-1.5 is not an argument; did you mean delta_mm?'}])
        with self.assertRaisesRegex(ValueError, 'not stated'):
            O.small_cells(t)
        self.assertEqual(O.history_cells(t), ['cg.face.adjust_nose_length(delta=x)'])

    def test_undo_replace_reads_only_its_instruction(self):
        t = {'family': 'undo_replace', 'call': 'face.adjust_nose_length', 'args': {'delta_mm': 1.5},
             'instruction': 'Undo the last change, then redo it.',
             'history': [{'cell': 'cg.face.adjust_nose_length(delta_mm=1.5)', 'result': 'ok'}]}
        with self.assertRaisesRegex(ValueError, 'not stated'):
            O.small_cells(t)
        cells, info = solved(dict(t, instruction='Undo the last change, then change nose length by +1.5 mm.'))
        self.assertEqual(cells, ['cg.doc.undo(cells=1)\ncg.face.adjust_nose_length(delta_mm=1.5)' + PIC1])
        self.assertEqual(info['undo_kind'], 'instructed')
        self.assertEqual(O.HISTORY_FAMILIES, ('instructed_edit',))

    def test_the_n4_rule_holds_in_history_cells(self):
        t = dict(FIX, args={'delta_mm': 1.0}, history=[{'cell': 'r = cg.render(views=["match:ref1"])'}])
        with self.assertRaisesRegex(ValueError, 'not stated'):
            O.small_cells(t)
        t = dict(FIX, args={'delta_mm': 2.0}, history=[{'cell': 'cg.face.adjust_nose_length(delta=2mm)'}])
        self.assertEqual(solved(t)[0], [PIC0, 'cg.face.adjust_nose_length(delta_mm=2.0)' + PIC1])

    def test_a_malformed_history_fails_closed(self):
        for bad in ({'cell': 'cg.face.adjust_nose_length(delta=-1.5)'}, ['cg.face.adjust_nose_length(delta=-1.5)'],
                    [{'cell': 3}], [{'code': 'x'}], 5, [{'cell': 'ok'}, 'x'], ('cg.x',)):
            with self.assertRaisesRegex(ValueError, 'malformed history'):
                O.small_cells(dict(FIX, history=bad))
        with self.assertRaisesRegex(ValueError, 'malformed history'):
            O.small_cells(dict(SMALL_UNDO, history={'cell': 'cg.skin.set_tone_offset(lighter_share=0.1)'}))

    def test_a_string_history_is_one_cell(self):
        self.assertEqual(O.history_cells({'history': 'cg.a(b=1)'}), ['cg.a(b=1)'])
        self.assertEqual(O.history_cells({}), [])
        self.assertEqual(solved(dict(FIX, history='cg.face.adjust_nose_length(delta=-1.5)'))[0],
                         [PIC0, 'cg.face.adjust_nose_length(delta_mm=-1.5)' + PIC1])


if __name__ == '__main__':
    sys.exit(T.main(sys.modules[__name__]))
