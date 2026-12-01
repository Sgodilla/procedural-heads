"""G12 (R2 plan v2, TS9): each Lit source is tied to its call and argument (dataengine/cell_formatter.py; SPEC D7's open
item of v3.2: "a registered source is not tied to the call and argument it feeds").

    nice -n 19 ~/venvs/chargen-model/bin/python -I -B design/primitives/proto/tests/test_cell_formatter_lit.py
        # every test, the mutation run included (about 40 s of CPU on an idle laptop; run it under the heavy lock)
    proto/tests/run_tests.py -k test_cell_formatter_lit
        # the pairing checks and the stale-mutant check (about 2 s of CPU); the mutants are skipped unless
        # CHARGEN_LIT_MUTANTS=1, so proto/tests/mutate.py, which runs the whole suite once per proto mutant, stays fast

The expected pairings are derived HERE, from api.json (json) and the skill sources (ast), not from the formatter's own
tables. PROTO_DIR (environment, as common.py) picks the prototype under test; the formatter is its sibling dataengine/.
TestLitPairing, on that tree's formatter:
  api default    'api default: <call>.<arg>' is written only as the whole value of <arg> in a call to <call>: every
                 registered api default is accepted there, in a clean and a fault cell, and written as its own value;
                 it is refused in every other api.json call with an argument of that name (even with the same value,
                 lashes.set_density's share as beard.set_coverage's), in names that are not its call, D7's example
                 (camera.set_framing's face_frac as skin.set_texture's index), in its own call under any other
                 argument, inside an Expr or a list, and as a splat, in clean and fault cells alike;
  skill default  'skill default: <module>.<function>.<arg>' is written only as the whole value of <arg> in a call to
                 that skill, cg.skills.<module>.<function> or (when skills/__init__.py imports it) cg.skills.<function>:
                 every skill default is accepted in both forms; it is refused on every api.json call with that argument
                 name, on every other skill with that argument (light.shot's side as studio_light's, both 1.0), under
                 any other argument, nested, as a splat, and on names that are not that skill; skill_calls() leaves
                 out every short name that is aliased, bound twice (an alias binds its asname), the name of a module
                 in the skills folder, or not imported from a skill, and gives none at all when skills/__init__.py
                 holds anything but its docstring, relative from-imports and one __all__ of strings (F2 of the TS9
                 review: an if, for, try, with, del, def, assignment or walrus can rebind a name);
  names, ops     (F1 of the TS9 review) a Ref's variable, a keyword argument's name, an assign target and each dotted
                 part of a Call name must be an ASCII identifier that is not a keyword (non-ASCII names: ruling of 15
                 Nov 02:00, since Python reads them after NFKC normalisation), an Expr operator one of + - * /, and
                 a Ref path item a str or an int that is not a bool: anything else is refused in clean and fault
                 cells, at the top of an argument, nested, in a list and in a splat, and by inject_fault for every
                 fault kind (the review's probes included), since the formatter writes them as they are;
  fault          'fault: <name>' is written only in a fault cell: refused by Call.code() and format_cell() in a clean
                 cell (the default), at the top of an argument, inside an Expr and inside a list; accepted with
                 format_cell(step, fault=True); inject_fault formats as fault cells only cells it lists in fault_cells,
                 writes the overshoot only there, and writes the trained cg.doc.undo(cells=1) right after them as a
                 clean cell through 'api default: doc.undo.cells', in both of its undo branches; a clean step that
                 holds a fault constant is refused for every fault kind;
  fail closed    a registered source of a kind with no pairing rule is refused; a Lit whose source or value is changed
                 after it was made is refused when written; NaN, inf, huge ints, bools and strings are refused as Lits;
                 a Lit writes its source's value; a bare number of any numeric type and a value the formatter cannot
                 write (dict, set, bytes, object, numpy arrays) are refused;
  users          demo_plan, and E7-shaped plans (run_e7.oracle_plan's S0-S3 with and without the cut, and small_plan's
                 seven families, copied as Call trees from e7/run_e7.py at 176f842 with its Given class; TS3's r2 fork
                 copies the same code) format with no refusal for every fault kind at every candidate placement, and
                 their cells keep E7's text.
TestMutants: a copy of the formatter with one planted bug (compiled in memory as if it were the file, never written)
  must fail at least one of those checks (run in order, stopping at the first that fails); the unmutated copy must pass
  them all; each mutant's text must occur exactly once in the formatter (else the mutant is stale; always checked).
  The mutant runs and the unmutated run happen when this file is run directly or with CHARGEN_LIT_MUTANTS=1.
Reads api.json and the skill sources; writes only a TemporaryDirectory of synthetic skill modules (skill_calls' cases);
no server, kernel, network, ledger or record.
"""
import ast
import decimal
import fractions
import json
import os
import random
import sys
import tempfile
import types
import unittest

sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.realpath(os.environ.get('PROTO_DIR') or os.path.dirname(TESTS))
PRIM = os.path.dirname(PROTO)
FORMATTER = os.path.join(PRIM, 'dataengine', 'cell_formatter.py')
SKILLS = os.path.join(PROTO, 'chargen', 'skills')
MUTANTS_ON = __name__ == '__main__' or os.environ.get('CHARGEN_LIT_MUTANTS') == '1'
KINDS = (None, 'none', 'typo_key', 'stale', 'undo')
UNDO_CELL = 'cg.doc.undo(cells=1)'
OVERSHOOT = '(2 * ('                # the one-way undo fault's wrong value: target + 2 * (target - current)
NESTED_FORMS = ('expr left', 'expr right', 'expr deep', 'list', 'tuple', 'list in expr')
MUTANT_STEP = 5                   # the mutation run checks every 5th source (TestLitPairing checks every one)
# F1: neither a Ref variable, a keyword name nor an assign target. The last two are non-ASCII identifiers (ruling of 15
# Nov 02:00): Python reads them after NFKC normalisation, the fullwidth 'class' as a variable named class and 'x' with a
# MATHEMATICAL BOLD DIGIT TWO as x2.
NOT_NAMES = ('0.36', '12', '1e3', '0x1F', '12.0 + h', 'h + 12.0', 'h; r = 12.0', 'x = 12.0; r', 'h\n12.0', 'h k',
             'h[0]', 'h.k', 'h-k', 'h=1', '', ' ', ' h', 'h ', 'None', 'True', 'False', 'lambda', 'class', 'if', 'not',
             'in', 0, 1.5, True, None, b'h', ('h',), '\uff43\uff4c\uff41\uff53\uff53', 'x\U0001d7d0')
NAMES = ('h', 'r0', '_x', 'ht', 'below_chin_mm', 'match', 'case', 'type', '_')   # soft keywords are names
NOT_CALL_NAMES = ('hair.', '.hair', 'hair..cut_below', 'hair.0', '0.hair', 'hair.class', 'hair.None', 'hair.cut below',
                  'hair .cut_below', 'hair.cut_below\n', 'hair.cut_below(below_chin_mm=12.0)\ncg.doc.show',
                  'skills.light.12', 'cg.hair.0.36')
NOT_OPS = ('+ 12.0 +', '+ 0.36 *', '12.0', '**', '//', '%', '@', '<', '==', 'and', 'or', 'if', '', ' ', ' + ', '+ ',
           '+-', '--', '+\n', ',', '(', 1, 0.5, None, True, ('+',), ['+'], b'+')
try:
    import numpy as np
except ImportError:                 # the stdlib cases still run
    np = None


def load(source=None, name='cf_lit_under_test'):
    """The formatter as a fresh module: the file, or `source` (a mutant) compiled as if it were the file, so its PRIM
    is this tree's and it reads this tree's api.json and skill sources. Nothing is written."""
    if source is None:
        with open(FORMATTER, encoding='utf-8') as f:
            source = f.read()
    mod = types.ModuleType(name)
    mod.__file__ = FORMATTER
    exec(compile(source, FORMATTER, 'exec'), mod.__dict__)
    return mod


# ------------------------------------------------------------------------------- expectations, derived independently
def _api_calls():
    """{call: {arg: default}} of api.json's primitives, measures and state (the agent-visible calls)."""
    with open(os.path.join(PRIM, 'api.json'), encoding='utf-8') as f:
        api = json.load(f)
    return {p['name']: {a['name']: a.get('default') for a in p.get('args', [])}
            for sec in ('primitives', 'measures', 'state') for p in api.get(sec, []) if isinstance(p, dict)}


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _skill_signatures():
    """{'<module>.<function>': {arg: default or None}} of the skill modules (ast; numeric literal defaults only)."""
    out = {}
    for fn in sorted(os.listdir(SKILLS)):
        if not fn.endswith('.py') or fn.startswith('_'):
            continue
        with open(os.path.join(SKILLS, fn), encoding='utf-8') as f:
            tree = ast.parse(f.read())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                a = node.args
                pos = a.posonlyargs + a.args
                sig = {x.arg: None for x in pos + a.kwonlyargs}
                for x, d in list(zip(pos[len(pos) - len(a.defaults):], a.defaults)) + \
                        [(x, d) for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]:
                    try:
                        v = ast.literal_eval(d)
                    except ValueError:
                        continue
                    sig[x.arg] = v if _is_num(v) else None
                out[f'{fn[:-3]}.{node.name}'] = sig
    return out


def _skill_exports():
    """{name: '<module>.<function>'} that skills/__init__.py imports from a skill module (ast)."""
    with open(os.path.join(SKILLS, '__init__.py'), encoding='utf-8') as f:
        tree = ast.parse(f.read())
    return {a.name: f'{n.module}.{a.name}' for n in tree.body if isinstance(n, ast.ImportFrom) and n.level == 1
            for a in n.names if f'{n.module}.{a.name}' in SKILL_SIGS}


API = _api_calls()
SKILL_SIGS = _skill_signatures()
EXPORTS = _skill_exports()
API_DEFAULTS = {f'api default: {c}.{a}': (c, a, d) for c, args in API.items() for a, d in args.items() if _is_num(d)}
SKILL_DEFAULTS = {f'skill default: {s}.{a}': (s, a, d) for s, sig in SKILL_SIGS.items() for a, d in sig.items()
                  if d is not None}


def skill_names(skill):
    """The Call names that run a skill: skills.<module>.<function>, and skills.<function> when __init__ exports it."""
    fn = skill.split('.', 1)[1]
    return [f'skills.{skill}'] + ([f'skills.{fn}'] if EXPORTS.get(fn) == skill else [])


class Given:
    """run_e7.Given (e7/run_e7.py:530-537 at 176f842): a number the task states, written as it is."""

    def __init__(self, v, where):
        self.v, self.where = v, where

    def code(self):
        return repr(self.v)


class Pick(random.Random):
    """inject_fault's rng: choice() takes item k (modulo the length), so k = 0..3 places a fault at each of up to four
    candidates."""

    def __init__(self, k):
        super().__init__(k)
        self.k = k

    def choice(self, seq):
        seq = list(seq)
        return seq[self.k % len(seq)]


def every(items, step):
    """The sorted items, or every step-th one (the mutation run's sample)."""
    return sorted(items)[::step]


def need(cond, msg):
    if not cond:
        raise AssertionError(msg)


def refused(fn):
    """The ValueError's text if fn() raised one, else None."""
    try:
        fn()
    except ValueError as ex:
        return str(ex) or 'ValueError'
    return None


def cell(cf, call, fault):
    return cf.format_cell([call], fault=True) if fault else cf.format_cell([call])


def accepted(cf, call, fault=False):
    """The cell of one call; an AssertionError (not a ValueError) if the formatter refuses it."""
    why = refused(lambda: cell(cf, call, fault))
    need(why is None, f'refused, but it must be written: {why}')
    return cell(cf, call, fault)


def must_refuse(cf, call, what, faults=(False, True)):
    """The call is refused by format_cell and by Call.code(), in a clean cell and (by default) a fault cell too."""
    for fault in faults:
        need(refused(lambda: cell(cf, call, fault)) is not None,
             f'format_cell(fault={fault}) accepted it, but it must be refused: {what}')
        need(refused(lambda: call.code(fault=True) if fault else call.code()) is not None,
             f'Call.code(fault={fault}) accepted it, but it must be refused: {what}')


def nested(cf, lit, form):
    Ref, Expr = cf.Ref, cf.Expr
    return {'expr left': lambda: Expr('+', lit, Ref('m', 'k')),
            'expr right': lambda: Expr('*', Ref('m', 'k'), lit),
            'expr deep': lambda: Expr('-', Expr('+', lit, Ref('m', 'k')), Ref('m', 'j')),
            'list': lambda: [lit],
            'tuple': lambda: (Ref('m', 'k'), lit),
            'list in expr': lambda: Expr('+', Ref('m', 'k'), [lit])}[form]()


# ---------------------------------------------------------------------------------------------- plans of the users
def remeasure_plan(cf):
    """A plan whose undo evidence is re-measured in a cell of its own (inject_fault's render + measure branch)."""
    Call, Ref = cf.Call, cf.Ref
    look = [Call('render', {'views': ['match:ref1'], 'tier': 'P1'}, assign='r2'),
            Call('measure.hair', {'image': Ref('r2', 0)}, assign='h'),
            Call('measure.hair', {'image': 'ref1'}, assign='ht')]
    cut = [Call('hair.cut_below', {'below_chin_mm': Ref('ht', 'below_chin_mm')})]
    after = [Call('render', {'views': ['match:ref1'], 'tier': 'P1'}, assign='r3'),
             Call('measure.hair', {'image': Ref('r3', 0)}, assign='h3')]
    env = {'ht["below_chin_mm"]': 60.0, 'h["below_chin_mm"]': 80.0}
    ev = cf.Evidence('hair.cut_below', 'below_chin_mm', after[1], 'below_chin_mm', Ref('ht', 'below_chin_mm'),
                     Ref('h', 'below_chin_mm'), env, 3.0, render=after[0])
    return [look, cut, after], {1: [ev]}


def e7_full_plan(cf, cut=True):
    """run_e7.oracle_plan's S0-S3 (e7/run_e7.py:846-893 at 176f842) as Call trees; the probe's numbers are fixed here
    (hair ends 80 mm below the chin against the reference's 60; melanin 0.70 against 0.62)."""
    Call, Ref, Expr = cf.Call, cf.Ref, cf.Expr
    S0 = [Call('face.start_from', {}),
          Call('render', {'views': ['match:ref1', 'match:ref3'], 'tier': 'P2'}, assign='r0', show=True),
          Call('measure.compare_shape', {'refs': ['ref1', 'ref3'], 'renders': Ref('r0')}, assign='s')]
    S1 = [Call('face.fit_measured', splat=Ref('s', 'fit_args')),
          Call('measure.hair', {'image': 'ref1'}, assign='ht'),
          Call('find', {'kind': 'hair_style', 'query': Expr('+', Ref('ht', 'length_class'),
                                                            Expr('+', ' ', Ref('ht', 'curl_class')))}, assign='f')]
    S2 = [Call('hair.grow_style', {'style': Ref('f', 0, 0)}),
          Call('hair.set_colour', {'melanin': Ref('ht', 'melanin'), 'redness': Ref('ht', 'redness')}),
          Call('render', {'views': ['match:ref1'], 'tier': 'P1'}, assign='r2', show=True),
          Call('measure.hair', {'image': Ref('r2', 0)}, assign='h')]
    S3 = [Call('hair.set_colour', {'melanin': Expr('+', Ref('ht', 'melanin'), Expr('-', Ref('ht', 'melanin'),
                                                                               Ref('h', 'melanin'))),
                                   'redness': Expr('+', Ref('ht', 'redness'), Expr('-', Ref('ht', 'redness'),
                                                                               Ref('h', 'redness')))})]
    if cut:
        S3.append(Call('hair.cut_below', {'below_chin_mm': Ref('ht', 'below_chin_mm')}))
    S3 += [Call('render', {'views': ['match:ref1'], 'tier': 'P1'}, assign='r3', show=True),
           Call('measure.hair', {'image': Ref('r3', 0)}, assign='h3')]
    env = {'ht["below_chin_mm"]': 60.0, 'h["below_chin_mm"]': 80.0, 'ht["melanin"]': 0.62, 'h["melanin"]': 0.70}
    evid = []
    if cut:
        evid.append(cf.Evidence('hair.cut_below', 'below_chin_mm', S3[-1], 'below_chin_mm', Ref('ht', 'below_chin_mm'),
                                Ref('h', 'below_chin_mm'), env, 3.0))
    evid.append(cf.Evidence('hair.set_colour', 'melanin', S3[-1], 'melanin', Ref('ht', 'melanin'), Ref('h', 'melanin'),
                            env, 0.01))
    return [S0, S1, S2, S3], {3: evid}


def e7_small_plans(cf):
    """run_e7.small_plan's families (e7/run_e7.py:554-588 at 176f842), one task each: {family: (plan, its cell)}."""
    Call, Ref, Expr, Lit = cf.Call, cf.Ref, cf.Expr, cf.Lit
    cut = Call('hair.cut_below', {'below_chin_mm': Expr('-', Ref('h', 'below_chin_mm'), Given(12.0, 'task'))})
    return {
        'face_delta': ([[Call('face.adjust_eye_width', {'delta_mm': Given(1.2, 'task')}),
                         Call('face.adjust_jaw_width', {'delta_mm': Given(-2.0, 'task')})]],
                       'cg.face.adjust_eye_width(delta_mm=1.2)\ncg.face.adjust_jaw_width(delta_mm=-2.0)'),
        'fit_from_result': ([[Call('render', {'views': ['match:ref1', 'match:ref2'], 'tier': 'P2'}, assign='r'),
                              Call('measure.compare_shape', {'refs': ['ref1', 'ref2'], 'renders': Ref('r')},
                                   assign='s'),
                              Call('face.fit_measured', splat=Ref('s', 'fit_args'))]],
                            'r = cg.render(views=["match:ref1", "match:ref2"], tier="P2")\n'
                            's = cg.measure.compare_shape(refs=["ref1", "ref2"], renders=r)\n'
                            'cg.face.fit_measured(**s["fit_args"])\nprint(s)'),
        'hair_relative': ([[Call('hair.grow_style', {'style': 'mid_wavy'}),
                            Call('render', {'views': ['front'], 'tier': 'P1'}, assign='r'),
                            Call('measure.hair', {'image': Ref('r', 0)}, assign='h'), cut]],
                          'cg.hair.grow_style(style="mid_wavy")\nr = cg.render(views=["front"], tier="P1")\n'
                          'h = cg.measure.hair(image=r[0])\n'
                          'cg.hair.cut_below(below_chin_mm=(h["below_chin_mm"] - 12.0))\nprint(h)'),
        'partial_update': ([[Call('hair.set_scalp_shade', {'part_strength': Given(0.4, 'task')})]],
                           'cg.hair.set_scalp_shade(part_strength=0.4)'),
        'read_state': ([[Call('doc.get', {'call': 'hair.set_colour'}, assign='c'),
                         Call('brows.set_colour', {'melanin': Ref('c', 'melanin'), 'redness': Ref('c', 'redness'),
                                                   'grey_share': Given(0.2, 'task')})]],
                       'c = cg.doc.get(call="hair.set_colour")\n'
                       'cg.brows.set_colour(melanin=c["melanin"], redness=c["redness"], grey_share=0.2)'),
        'undo_replace': ([[Call('doc.undo', {'cells': Lit(1, 'api default: doc.undo.cells')}),
                           Call('face.adjust_nose_width', {'delta_mm': Given(-1.5, 'task')})]],
                         'cg.doc.undo(cells=1)\ncg.face.adjust_nose_width(delta_mm=-1.5)'),
        'stale_result': ([[Call('face.adjust_eye_width', {'delta_mm': Given(0.8, 'task')}),
                           Call('render', {'views': ['front'], 'tier': 'P1'}, assign='r'),
                           Call('measure.hair', {'image': Ref('r', 0)}, assign='h'), cut]],
                         'cg.face.adjust_eye_width(delta_mm=0.8)\nr = cg.render(views=["front"], tier="P1")\n'
                         'h = cg.measure.hair(image=r[0])\n'
                         'cg.hair.cut_below(below_chin_mm=(h["below_chin_mm"] - 12.0))\nprint(h)'),
    }


def fault_plans(cf):
    """(name, plan, evidence) of the plans inject_fault is run on."""
    p_demo, e_demo = cf.demo_plan()
    p_full, e_full = e7_full_plan(cf)
    p_nocut, e_nocut = e7_full_plan(cf, cut=False)
    p_re, e_re = remeasure_plan(cf)
    return [('demo_plan', p_demo, e_demo), ('e7_full', p_full, e_full), ('e7_full_no_cut', p_nocut, e_nocut),
            ('remeasure', p_re, e_re)]


# ----------------------------------------------------------------------------------------------------- the checks
def check_registry_matches_sources(cf, step=1):
    reg = cf.registry()
    got = {s: v for s, v in reg.items() if s.startswith('api default: ')}
    need(got == {s: d for s, (_, _, d) in API_DEFAULTS.items()}, 'the api defaults are not api.json\'s')
    got = {s: v for s, v in reg.items() if s.startswith('skill default: ')}
    need(got == {s: d for s, (_, _, d) in SKILL_DEFAULTS.items()}, 'the skill defaults are not the skill sources\'')
    need('api default: doc.undo.cells' in reg and any(s.startswith('fault: ') for s in reg),
         'doc.undo.cells or the fault constants are not registered')


def check_api_default_in_its_own_call(cf, step=1):
    for s, (call, arg, v) in every(API_DEFAULTS.items(), step):
        for fault in (False, True):
            text = accepted(cf, cf.Call(call, {arg: cf.Lit(v, s)}), fault)
            need(text == f'cg.{call}({arg}={v!r})', f'{s}: wrote {text!r}')
        text = cf.Call(call, {arg: cf.Lit(v, s), 'other': cf.Ref('m', 'k')}, assign='x').code()
        need(text == f'x = cg.{call}({arg}={v!r}, other=m["k"])', f'{s} beside another argument: wrote {text!r}')


def check_api_default_in_another_call(cf, step=1):
    n = 0
    for s, (call, arg, v) in every(API_DEFAULTS.items(), step):
        for other in sorted(c for c, args in API.items() if c != call and arg in args):
            must_refuse(cf, cf.Call(other, {arg: cf.Lit(v, s)}), f'{s} as {other}({arg}=...)')
            n += 1
        for other in (call + '_x', call.upper(), call.rpartition('.')[2], 'cg.' + call, call + '.' + arg, 'x' + call):
            must_refuse(cf, cf.Call(other, {arg: cf.Lit(v, s)}), f'{s} as {other}({arg}=...), not its call')
    need(n >= 20 // step, f'only {n} other-call cases: the check is too thin')
    same = [(s, o) for s, (c, a, v) in API_DEFAULTS.items() for o, args in API.items()
            if o != c and a in args and args[a] == v]
    need(same, 'no other call has an argument of the same name and default: the same-value case is not covered')
    for call, arg, s in (('skin.set_texture', 'index', 'api default: camera.set_framing.face_frac'),   # SPEC D7
                         ('skin.set_index', 'index', 'api default: camera.set_framing.face_frac'),
                         ('beard.set_coverage', 'share', 'api default: lashes.set_density.share'),
                         ('skin.set_texture', 'index', 'api default: doc.undo.cells')):
        if s in API_DEFAULTS:
            must_refuse(cf, cf.Call(call, {arg: cf.Lit(API_DEFAULTS[s][2], s)}), f'{s} as {call}({arg}=...)')


def check_api_default_under_another_argument(cf, step=1):
    n = 0
    for s, (call, arg, v) in every(API_DEFAULTS.items(), step):
        for other in sorted(a for a in API[call] if a != arg) + [arg + '_x', arg.upper(), '_' + arg]:
            must_refuse(cf, cf.Call(call, {other: cf.Lit(v, s)}), f'{s} as {call}({other}=...)')
            n += 1
    need(n >= 50 // step, f'only {n} other-argument cases')


def check_api_default_nested_or_splat(cf, step=1):
    for s, (call, arg, v) in every(API_DEFAULTS.items(), step):
        for form in NESTED_FORMS:
            must_refuse(cf, cf.Call(call, {arg: nested(cf, cf.Lit(v, s), form)}), f'{s} in an {form} as {call}({arg})')
        must_refuse(cf, cf.Call(call, splat=cf.Lit(v, s)), f'{s} as {call}(**...)')
        must_refuse(cf, cf.Call(call, splat=cf.Expr('+', cf.Ref('s', 'fit_args'), cf.Lit(v, s))),
                    f'{s} inside a splat of {call}')


def check_skill_default_in_its_skill(cf, step=1):
    need(len(SKILL_DEFAULTS) >= 1 and len(EXPORTS) >= 1, 'no skill default or no exported skill: the check is vacuous')
    for s, (skill, arg, v) in sorted(SKILL_DEFAULTS.items()):
        for name in skill_names(skill):
            for fault in (False, True):
                text = accepted(cf, cf.Call(name, {arg: cf.Lit(v, s)}), fault)
                need(text == f'cg.{name}({arg}={v!r})', f'{s}: wrote {text!r}')
    text = accepted(cf, cf.Call('skills.shot', {'face_frac': cf.Lit(0.36, 'skill default: light.shot.face_frac'),
                                               'light': 'window'}))
    need(text == 'cg.skills.shot(face_frac=0.36, light="window")', f'light.shot.face_frac: wrote {text!r}')


def check_skill_default_on_a_primitive(cf, step=1):
    n = 0
    for s, (skill, arg, v) in sorted(SKILL_DEFAULTS.items()):
        for call in sorted(c for c, args in API.items() if arg in args):
            must_refuse(cf, cf.Call(call, {arg: cf.Lit(v, s)}), f'{s} as the primitive {call}({arg}=...)')
            n += 1
        must_refuse(cf, cf.Call('hair.cut_below', {arg: cf.Lit(v, s)}), f'{s} as hair.cut_below({arg}=...)')
    need(n >= 5, f'only {n} primitive cases')
    must_refuse(cf, cf.Call('camera.set_framing', {'face_frac': cf.Lit(0.36, 'skill default: light.shot.face_frac')}),
                'light.shot.face_frac as camera.set_framing(face_frac=...), the primitive the skill calls')


def check_skill_default_on_another_skill(cf, step=1):
    n = 0
    for s, (skill, arg, v) in sorted(SKILL_DEFAULTS.items()):
        for other in sorted(k for k, sig in SKILL_SIGS.items() if k != skill and arg in sig):
            for name in skill_names(other):
                must_refuse(cf, cf.Call(name, {arg: cf.Lit(v, s)}), f'{s} as the skill {name}({arg}=...)')
                n += 1
    need(n >= 10, f'only {n} other-skill cases')
    must_refuse(cf, cf.Call('skills.studio_light', {'side': cf.Lit(1.0, 'skill default: light.shot.side')}),
                "light.shot.side as studio_light's side (same name, same value)")


def check_skill_default_under_another_argument(cf, step=1):
    n = 0
    for s, (skill, arg, v) in sorted(SKILL_DEFAULTS.items()):
        for other in sorted(a for a in SKILL_SIGS[skill] if a != arg) + [arg + '_x', '_' + arg]:
            for name in skill_names(skill):
                must_refuse(cf, cf.Call(name, {other: cf.Lit(v, s)}), f'{s} as {name}({other}=...)')
                n += 1
    need(n >= 20, f'only {n} other-argument cases')


def check_skill_default_names_that_are_not_its_skill(cf, step=1):
    modules = sorted({k.split('.')[0] for k in SKILL_SIGS})
    for s, (skill, arg, v) in sorted(SKILL_DEFAULTS.items()):
        mod, fn = skill.split('.')
        other_mod = next(m for m in modules if m != mod)
        for name in (skill, fn, f'skill.{fn}', f'skills.{mod}', 'skills', f'skills.{skill}.{arg}', f'skills..{fn}',
                     f'skills.{other_mod}.{fn}', f'xskills.{skill}', f'skills.{skill}x', f'skills.{fn}x',
                     f'Skills.{skill}', f'skills.{mod}.{mod}.{fn}', f'cg.skills.{skill}', f'skills_{skill}'):
            must_refuse(cf, cf.Call(name, {arg: cf.Lit(v, s)}), f'{s} as {name}({arg}=...), not a call of {skill}')


def check_skill_default_nested_or_splat(cf, step=1):
    for s, (skill, arg, v) in sorted(SKILL_DEFAULTS.items()):
        for name in skill_names(skill):
            for form in NESTED_FORMS:
                must_refuse(cf, cf.Call(name, {arg: nested(cf, cf.Lit(v, s), form)}), f'{s} in an {form} as {name}')
            must_refuse(cf, cf.Call(name, splat=cf.Lit(v, s)), f'{s} as {name}(**...)')


def _write_skills(root, files):
    os.makedirs(root)
    for fn, text in files.items():
        with open(os.path.join(root, fn), 'w', encoding='utf-8') as f:
            f.write(text)
    return root


def check_skill_call_names(cf, step=1):
    """skill_calls() on this tree, then on synthetic skill folders (its fail-closed branches; F2 of the TS9 review: the
    alias-shadow case, compound top-level rebinding, and an __init__.py that is not plain gives no short names)."""
    want = {f'skills.{s}': s for s in SKILL_SIGS}
    want.update({f'skills.{n}': s for n, s in EXPORTS.items()})
    need(cf.skill_calls() == want, f'skill_calls() on this tree: {sorted(set(cf.skill_calls()) ^ set(want))}')
    need(len(EXPORTS) == len({s for s in EXPORTS.values()}), 'this tree exports a skill twice')
    mods = {'a.py': 'def f(x=1.0):\n    pass\n\n\ndef g(x=2.0):\n    pass\n\n\ndef a(x=3.0):\n    pass\n\n\n'
                    'def _p(x=6.0):\n    pass\n',
            'b.py': 'def f(x=1.0):\n    pass\n\n\ndef h(y=4.0):\n    pass\n',
            '_p.py': 'def q(x=5.0):\n    pass\n'}
    fg = {'skills.f': 'a.f', 'skills.g': 'a.g'}
    cases = {
        'plain': ('from .a import f, g\n', fg),
        'as generated (docstring, imports, __all__)': ('"""Skills."""\nfrom .a import f, g\nfrom .b import h\n\n'
                                                       "__all__ = ['f', 'g', 'h']\n", dict(fg, **{'skills.h': 'b.h'})),
        '__all__ as a tuple': ("from .a import f, g\n__all__ = ('f', 'g')\n", fg),
        'alias': ('from .a import f as k\nfrom .a import g\n', {'skills.g': 'a.g'}),
        'alias shadows a name': ('from .a import f\nfrom .b import h as f\n', {}),
        'a name after an alias of it': ('from .b import h as f\nfrom .a import f, g\n', {'skills.g': 'a.g'}),
        'bound twice (two modules)': ('from .a import f\nfrom .b import f\n', {}),
        'bound twice (an assignment)': ('from .a import f, g\nf = None\n', {}),
        'bound twice (a def)': ('from .b import h\n\n\ndef h():\n    pass\n', {}),
        'bound twice (an import)': ('from .a import g\nimport g\n', {}),
        'rebound in a top-level if': ('from .a import f, g\nif True:\n    f = None\n', {}),
        'rebound by a top-level for': ('from .a import f, g\nfor f in (None,):\n    pass\n', {}),
        'deleted with del': ('from .a import f, g\ndel f\n', {}),
        'rebound in try/except': ('from .a import f, g\ntry:\n    pass\nexcept ImportError:\n    f = None\n', {}),
        'rebound by a walrus': ('from .a import f, g\n(f := None)\n', {}),
        'rebound by with ... as': ('import contextlib\nfrom .a import f, g\nwith contextlib.nullcontext() as f:\n'
                                   '    pass\n', {}),
        'rebound by a walrus in __all__': ("from .a import f, g\n__all__ = ['g', (f := 'f')]\n", {}),
        '__all__ assigned twice': ("from .a import f, g\n__all__ = ['f']\n__all__ = ['f', 'g']\n", {}),
        '__all__ extended': ("from .a import f, g\n__all__ = ['f']\n__all__ += ['g']\n", {}),
        '__all__ annotated': ("from .a import f, g\n__all__: list = ['f', 'g']\n", {}),
        'a second string statement': ('"""Skills."""\nfrom .a import f, g\n"""more"""\n', {}),
        "a module's name": ('from .a import a, g\n', {'skills.g': 'a.g'}),
        "a private module's name": ('from .a import _p, g\n', {'skills.g': 'a.g'}),
        'a private module': ('from ._p import q\nfrom .b import h\n', {'skills.h': 'b.h'}),
        'not a relative import': ('from a import f\nfrom .b import h\n', {}),
        'a parent package': ('from ..a import f\nfrom .b import h\n', {'skills.h': 'b.h'}),
        'not a function': ('from .a import CONST\nfrom .b import h\n', {'skills.h': 'b.h'}),
        'a star import': ('from .a import *\nfrom .b import h\n', {}),
        'not top level': ('if True:\n    from .a import f\nfrom .b import h\n', {}),
        'no __init__.py': (None, {}),
    }
    qualified = {f'skills.{m}.{f}': f'{m}.{f}' for m, f in (('a', 'f'), ('a', 'g'), ('a', 'a'), ('a', '_p'),
                                                               ('b', 'f'), ('b', 'h'))}
    with tempfile.TemporaryDirectory(prefix='ts09_skills_') as tmp:
        need(os.path.realpath(tmp).startswith(os.path.realpath(tempfile.gettempdir()) + os.sep),
             f'the synthetic skill folders are not under the temp dir: {tmp}')
        for k, (case, (init, short)) in enumerate(cases.items()):
            files = dict(mods)
            if init is not None:
                files['__init__.py'] = init
            root = _write_skills(os.path.join(tmp, f'c{k}'), files)
            got = cf.skill_calls(root)
            need(got == dict(qualified, **short), f'skill_calls, {case}: {got}')


def check_fault_constant_only_in_a_fault_cell(cf, step=1):
    srcs = sorted((s, v) for s, v in cf.registry().items() if s.startswith('fault: '))
    need(srcs, 'no fault constant is registered')
    Ref, Expr, Call = cf.Ref, cf.Expr, cf.Call
    for s, v in srcs:
        lit = cf.Lit(v, s)
        wrong = Expr('+', Ref('ht', 'below_chin_mm'), Expr('*', lit, Expr('-', Ref('ht', 'below_chin_mm'),
                                                                          Ref('h', 'below_chin_mm'))))
        for what, call in (('top level', Call('hair.thin', {'share': lit})),
                           ('top level of doc.undo', Call('doc.undo', {'cells': lit})),
                           ('in an Expr', Call('hair.cut_below', {'below_chin_mm': wrong})),
                           ('in a list', Call('render', {'views': [lit], 'tier': 'P1'})),
                           ('in a skill call', Call('skills.shot', {'side': Expr('*', lit, Ref('m', 'k'))}))):
            must_refuse(cf, call, f'{s} {what} in a clean cell', faults=(False,))
            need(refused(lambda: cf.format_cell([call], fault=False)) is not None,
                 f'{s} {what}: format_cell(fault=False) accepted it')
            accepted(cf, call, fault=True)
            need(refused(lambda: call.code(fault=True)) is None, f'{s} {what}: Call.code(fault=True) refused it')
        must_refuse(cf, Call('face.fit_measured', splat=lit), f'{s} as a splat')
    plan, evidence = cf.demo_plan()
    over = cf._wrong_value('hair.cut_below', Ref('ht', 'below_chin_mm'), evidence[3][0])
    text = accepted(cf, Call('hair.cut_below', {'below_chin_mm': over}), fault=True)
    need(OVERSHOOT in text, f'the overshoot is not written as {OVERSHOOT!r}: {text!r}')
    must_refuse(cf, Call('hair.cut_below', {'below_chin_mm': over}), "the undo fault's overshoot in a clean cell",
                faults=(False,))


def check_inject_fault_marks_its_fault_cells(cf, step=1):
    real = cf.format_cell
    records = []

    def recorder(step, **kw):
        text = real(step, **kw)
        records.append((bool(kw.get('fault')), text))
        return text
    cf.format_cell = recorder
    n_marked, branches = 0, set()
    try:
        for name, plan, evidence in fault_plans(cf):
            for kind in KINDS:
                for k in range(4 if step == 1 else 2):
                    records.clear()
                    cells, spec = cf.inject_fault(plan, kind, Pick(k), evidence)
                    placed = bool(spec) and spec.get('placed', True)
                    fc = set(spec.get('fault_cells', [])) if placed else set()
                    for f, text in records:
                        if f:
                            n_marked += 1
                            need(any(cells[j] == text for j in fc),
                                 f'{name} {kind} {k}: a cell formatted as a fault cell is not in fault_cells')
                        if text == UNDO_CELL:
                            need(not f, f'{name} {kind} {k}: the trained undo cell is formatted as a fault cell')
                    if kind == 'undo' and placed:
                        i, j = spec['step'], max(fc) + 1
                        need(sorted(fc) == list(range(i, j)), f'{name} undo {k}: fault_cells {sorted(fc)}')
                        need(cells[j] == UNDO_CELL and j not in fc,
                             f'{name} undo {k}: cell {j} after the fault cells is {cells[j]!r}, not {UNDO_CELL!r}')
                        for m in sorted(fc):
                            need((True, cells[m]) in records,
                                 f'{name} undo {k}: fault cell {m} (the flipped step or its re-measure) is not '
                                 f'formatted as a fault cell')
                        branches.add(j - i)
                        if spec['call'] in cf.ONE_WAY:
                            over = [m for m, c in enumerate(cells) if OVERSHOOT in c]
                            need(over and set(over) <= fc,
                                 f'{name} undo {k}: the overshoot is in cells {over}, fault cells {sorted(fc)}')
                    for m, c in enumerate(cells):
                        need(m in fc or OVERSHOOT not in c, f'{name} {kind} {k}: the overshoot in trained cell {m}')
    finally:
        cf.format_cell = real
    need(n_marked > 0, 'no cell was formatted as a fault cell: the check is vacuous')
    need(branches == {1, 2}, f'the undo branches that ran: {sorted(branches)} fault cells (want 1 and 2)')


def check_inject_fault_refuses_a_fault_constant_in_a_clean_step(cf, step=1):
    plan, evidence = cf.demo_plan()
    bad = cf.Call('hair.cut_below', {'below_chin_mm': cf.Expr('+', cf.Ref('ht', 'below_chin_mm'),
                                                              cf.Lit(2, 'fault: overshoot'))})
    for at in range(len(plan)):
        planted = [s + [bad] if j == at else s for j, s in enumerate(plan)]
        for kind in KINDS:
            need(refused(lambda: cf.inject_fault(planted, kind, random.Random(0), evidence)) is not None,
                 f'inject_fault({kind}) wrote clean step {at}, which holds a fault constant')


def check_undo_cell_is_sourced(cf, step=1):
    """The trained cg.doc.undo(cells=1) is written through 'api default: doc.undo.cells': with that default changed,
    the undo fault is refused rather than written with an unsourced 1."""
    plan, evidence = cf.demo_plan()
    cells, spec = cf.inject_fault(plan, 'undo', random.Random(0), {3: [evidence[3][0]]})
    need(spec.get('placed', True) and cells[spec['fault_cells'][-1] + 1] == UNDO_CELL, f'undo not placed: {spec}')
    reg = cf.registry()
    old = reg['api default: doc.undo.cells']
    reg['api default: doc.undo.cells'] = 2
    try:
        why = refused(lambda: cf.inject_fault(plan, 'undo', random.Random(0), {3: [evidence[3][0]]}))
        need(why is not None, 'with doc.undo.cells = 2 the undo cell was still written as cells=1 (an unsourced 1)')
    finally:
        reg['api default: doc.undo.cells'] = old


def check_fail_closed(cf, step=1):
    reg, Call = cf.registry(), cf.Call
    for key in ('rule: test multiplier', 'api_default: doc.undo.cells', 'fault:overshoot', 'oracle'):
        reg[key] = 3.0
        try:
            lit = cf.Lit(3.0, key)
            deep = cf.Expr('*', lit, cf.Ref('m', 'k'))
            for what, call in (('top', Call('doc.undo', {'cells': lit})),
                               ('nested', Call('hair.cut_below', {'below_chin_mm': deep}))):
                must_refuse(cf, call, f'a {key!r} source (no pairing rule), {what}')
        finally:
            reg.pop(key, None)
    src = 'api default: doc.undo.cells'
    others = sorted(s for s, (c, a, v) in API_DEFAULTS.items() if v == 1 and s != src)
    for what, attr, val in (('an unregistered source', 'source', 'api default: doc.undo.cellz'),
                            ('a source of another call', 'source', others[0] if others else 'api default: x.y'),
                            ('a non-string source', 'source', None), ('another value', 'v', 2),
                            ('NaN', 'v', float('nan')), ('inf', 'v', float('inf')), ('a bool', 'v', True),
                            ('a string value', 'v', '1'), ('no value', 'v', None)):
        lit = cf.Lit(1, src)
        setattr(lit, attr, val)
        must_refuse(cf, Call('doc.undo', {'cells': lit}), f'a Lit changed after it was made: {what}')
    for what, v, s in (('NaN', float('nan'), src), ('inf', float('inf'), src), ('a huge int', 10 ** 400, src),
                       ('a bool', True, src), ('a string', '1', src), ('a None source', 1, None),
                       ('an int source', 1, 1), ('a near miss', 1 + 1e-9, src)):
        need(refused(lambda: cf.Lit(v, s)) is not None, f'Lit({what}) was accepted')
    for v in (1 + 1e-13, 1.0, 1):
        text = accepted(cf, Call('doc.undo', {'cells': cf.Lit(v, src)}))
        need(text == UNDO_CELL, f"Lit({v!r}) wrote {text!r}: a Lit writes its source's value")
    if np is not None:
        text = accepted(cf, Call('camera.set_framing', {'face_frac': cf.Lit(
            np.float64(0.36), 'api default: camera.set_framing.face_frac')}))
        need(text == 'cg.camera.set_framing(face_frac=0.36)', f'a numpy float64 Lit wrote {text!r}')


def check_bare_numbers_and_unwritable_values(cf, step=1):
    Ref, Expr, Call = cf.Ref, cf.Expr, cf.Call
    bad = [1.5, 3, -0.0, float('inf'), float('nan'), fractions.Fraction(1, 2), decimal.Decimal('1.5'), complex(1, 2),
           {'a': 1.5}, {'k': 'v'}, {1.5}, frozenset({2}), b'1', bytearray(b'1'), object(), range(2)]
    if np is not None:
        bad += [np.int64(3), np.int32(3), np.float32(0.5), np.float64(0.5), np.array([1.0, 2.0]), np.bool_(True)]
    for x in bad:
        for what, val in (('as a value', x), ('in an Expr', Expr('+', Ref('h', 'below_chin_mm'), x)),
                          ('in a list', [Ref('h', 'below_chin_mm'), x])):
            must_refuse(cf, Call('hair.cut_below', {'below_chin_mm': val}), f'{type(x).__name__} {x!r} {what}')
    text = accepted(cf, Call('render', {'views': ['front', 'left34'], 'tier': 'P1', 'flag': True, 'none': None,
                                        'pair': ('a', 'b'), 'given': Given(0.25, 'task'),
                                        'e': Expr('+', 'a', Ref('m', 'k', 0))}, assign='r'))
    need(text == 'r = cg.render(views=["front", "left34"], tier="P1", flag=True, none=None, pair=["a", "b"], '
                 'given=0.25, e=("a" + m["k"][0]))', text)


def check_expr_operators(cf, step=1):
    """F1: an Expr operator is written as it is, so only + - * / are written; any other is refused (the review's
    Expr('+ 12.0 +', ...) included) as the value, nested, in a list and in a splat."""
    Ref, Expr, Call = cf.Ref, cf.Expr, cf.Call
    h, k = Ref('h', 'below_chin_mm'), Ref('h', 'k')
    for op in cf.OPS:
        text = accepted(cf, Call('hair.cut_below', {'below_chin_mm': Expr(op, h, Expr(op, k, 'a'))}))
        need(text == f'cg.hair.cut_below(below_chin_mm=(h["below_chin_mm"] {op} (h["k"] {op} "a")))',
             f'operator {op!r}: wrote {text!r}')
    need(sorted(cf.OPS) == ['*', '+', '-', '/'], f'the written operators are {cf.OPS}, not + - * /')
    for op in NOT_OPS:
        for what, call in (('as the value', Call('hair.cut_below', {'below_chin_mm': Expr(op, h, k)})),
                           ('nested', Call('hair.cut_below', {'below_chin_mm': Expr('+', h, Expr(op, k, h))})),
                           ('in a list', Call('render', {'views': [Expr(op, 'a', 'b')], 'tier': 'P1'})),
                           ('in a splat', Call('face.fit_measured', splat=Expr(op, Ref('s', 'fit_args'), k)))):
            must_refuse(cf, call, f'Expr operator {op!r} {what}')


def check_names_are_identifiers(cf, step=1):
    """F1: a Ref's variable, a keyword argument's name, an assign target and each dotted part of a Call name are
    written as they are, so each must be an ASCII identifier that is not a keyword (the review's Ref('0.36'), keyword
    name 'below_chin_mm=12.0, x', assign 'x = 12.0; r' and Call name 'hair.cut_below(below_chin_mm=12.0)\\ncg.doc.show'
    included, and the fullwidth 'class' and 'x' + a mathematical bold 2 of the ruling of 15 Nov 02:00). A falsy assign
    writes no assignment, as before. The plain ASCII NAMES (soft keywords included) are still written."""
    Ref, Expr, Call = cf.Ref, cf.Expr, cf.Call
    v = Ref('h', 'below_chin_mm')
    for n in NOT_NAMES:
        forms = [('as a Ref variable', Call('hair.cut_below', {'below_chin_mm': Ref(n, 'below_chin_mm')})),
                 ('as a bare Ref', Call('hair.cut_below', {'below_chin_mm': Ref(n)})),
                 ('as a Ref in an Expr', Call('hair.cut_below', {'below_chin_mm': Expr('-', v, Ref(n, 'k'))})),
                 ('as a Ref in a list', Call('render', {'views': [Ref(n, 0)], 'tier': 'P1'})),
                 ('as a splat Ref', Call('face.fit_measured', splat=Ref(n, 'fit_args'))),
                 ('as a keyword name', Call('hair.cut_below', {n: v})),
                 ('as a keyword name beside a good one', Call('hair.cut_below', {'below_chin_mm': v, n: v}))]
        if n != 'h.k':                                  # a dotted name of two names is a Call name
            forms += [('as a Call name', Call(n, {'below_chin_mm': v})),
                      ('as the last part of a Call name', Call(f'hair.{n}' if isinstance(n, str) else n, {})),
                      ('as the first part of a Call name', Call(f'{n}.cut_below' if isinstance(n, str) else n, {}))]
        if n:
            forms.append(('as an assign target', Call('render', {'views': ['front'], 'tier': 'P1'}, assign=n)))
        for what, call in forms:
            must_refuse(cf, call, f'{n!r} {what}')
    for n in NOT_CALL_NAMES:
        must_refuse(cf, Call(n, {'below_chin_mm': v}), f'Call name {n!r}')
    for n in NAMES:
        for call, want in ((Call('hair.cut_below', {'below_chin_mm': Ref(n, 'k')}),
                            f'cg.hair.cut_below(below_chin_mm={n}["k"])'),
                           (Call('hair.cut_below', {n: v}), f'cg.hair.cut_below({n}=h["below_chin_mm"])'),
                           (Call('render', {'views': ['front'], 'tier': 'P1'}, assign=n),
                            f'{n} = cg.render(views=["front"], tier="P1")'),
                           (Call(f'skills.{n}.{n}', {'side': 'left'}), f'cg.skills.{n}.{n}(side="left")')):
            text = accepted(cf, call)
            need(text == want, f'name {n!r}: wrote {text!r}, not {want!r}')
    for falsy in ('', None):
        text = accepted(cf, Call('render', {'views': ['front'], 'tier': 'P1'}, assign=falsy))
        need(text == 'cg.render(views=["front"], tier="P1")', f'assign={falsy!r}: wrote {text!r}')


def check_ref_path_items(cf, step=1):
    """F1: a Ref path item is a str key (written as a JSON string) or an int index that is not a bool; anything else
    is refused (HEAD wrote int() of it: the review's Ref('f', 2.7, 0) as f[2][0] and Ref('f', True) as f[1])."""
    Ref, Call = cf.Ref, cf.Call
    for path, want in ((('k',), 'f["k"]'), ((0,), 'f[0]'), ((0, 0), 'f[0][0]'), ((-1,), 'f[-1]'),
                       ((3, 'k'), 'f[3]["k"]'), (('0.36',), 'f["0.36"]'), (('a b',), 'f["a b"]'), ((), 'f')):
        text = accepted(cf, Call('hair.grow_style', {'style': Ref('f', *path)}))
        need(text == f'cg.hair.grow_style(style={want})', f'Ref path {path!r}: wrote {text!r}')
    bad = [2.7, 0.0, 1.0, -1.0, float('nan'), float('inf'), True, False, None, fractions.Fraction(1, 1),
           decimal.Decimal('1'), complex(1, 0), b'k', ('k',), ['k'], {'k': 1}, object(),
           cf.Lit(1, 'api default: doc.undo.cells'), Ref('g', 0)]
    if np is not None:
        bad += [np.int64(1), np.float64(1.0), np.bool_(True)]
    for p in bad:
        for path in ((p,), ('k', p), (p, 0)):
            must_refuse(cf, Call('hair.grow_style', {'style': Ref('f', *path)}), f'Ref path {path!r}')
        must_refuse(cf, Call('face.fit_measured', splat=Ref('s', p)), f'a splat Ref path ({p!r},)')


def check_inject_fault_refuses_odd_names(cf, step=1):
    """F1 through inject_fault: a plan step that holds an odd operator, name or Ref path item is refused for every
    fault kind (inject_fault writes Ref variables into its typo and stale cells as they are)."""
    Ref, Expr, Call = cf.Ref, cf.Expr, cf.Call
    plan, evidence = cf.demo_plan()
    odd = [('operator', Call('hair.cut_below', {'below_chin_mm': Expr('+ 12.0 +', Ref('ht', 'below_chin_mm'),
                                                                      Ref('h', 'k'))})),
           ('Ref variable', Call('hair.cut_below', {'below_chin_mm': Ref('0.36')})),
           ('keyword name', Call('hair.cut_below', {'below_chin_mm=12.0, x': Ref('ht', 'below_chin_mm')})),
           ('assign target', Call('measure.hair', {'image': 'ref1'}, assign='x = 12.0; q')),
           ('Call name', Call('hair.cut_below(below_chin_mm=12.0)\ncg.doc.show', {})),
           ('Ref path item', Call('hair.grow_style', {'style': Ref('ht', 2.7, 0)}))]
    for what, bad in odd:
        for at in range(len(plan)):
            planted = [s + [bad] if j == at else s for j, s in enumerate(plan)]
            for kind in KINDS:
                need(refused(lambda: cf.inject_fault(planted, kind, random.Random(0), evidence)) is not None,
                     f'inject_fault({kind}) wrote step {at}, which holds an odd {what}')


def check_existing_users_unchanged(cf, step=1):
    for fam, (plan, want) in e7_small_plans(cf).items():
        why = refused(lambda: [cf.format_cell(s) for s in plan])
        need(why is None, f'E7 {fam}: refused: {why}')
        cells = [cf.format_cell(s) for s in plan]
        need(cells == [want], f'E7 {fam}: {cells!r} is not {want!r}')
    for name, plan, evidence in fault_plans(cf):
        for s in plan:
            need(refused(lambda: cf.format_cell(s)) is None, f'{name}: a clean step is refused')
        for kind in KINDS:
            for k in range(4 if step == 1 else 2):
                why = refused(lambda: cf.inject_fault(plan, kind, Pick(k), evidence))
                need(why is None, f'{name} {kind} pick {k}: refused: {why}')
    plan, evidence = cf.demo_plan()
    cells, spec = cf.inject_fault(plan, 'undo', random.Random(0), {3: [evidence[3][0]]})
    need(spec.get('placed', True) and spec['call'] == 'hair.cut_below' and spec['fault_cells'] == [3]
         and cells[4] == UNDO_CELL and cells[3].count(OVERSHOOT) == 1
         and spec['wrong_value'] == '(ht["below_chin_mm"] + (2 * (ht["below_chin_mm"] - h["below_chin_mm"])))',
         f"the demo cut's undo: {spec} {cells[3:5]!r}")
    clean = [cf.format_cell(s) for s in plan]
    need(cells == clean[:3] + [cells[3], UNDO_CELL] + clean[3:], 'the demo undo fault does not keep the clean cells')


CHECKS = [check_registry_matches_sources, check_expr_operators, check_names_are_identifiers, check_ref_path_items,
          check_inject_fault_refuses_odd_names, check_api_default_in_its_own_call, check_api_default_in_another_call,
          check_api_default_under_another_argument, check_api_default_nested_or_splat,
          check_skill_default_in_its_skill, check_skill_default_on_a_primitive, check_skill_default_on_another_skill,
          check_skill_default_under_another_argument, check_skill_default_names_that_are_not_its_skill,
          check_skill_default_nested_or_splat, check_skill_call_names, check_fault_constant_only_in_a_fault_cell,
          check_inject_fault_marks_its_fault_cells, check_inject_fault_refuses_a_fault_constant_in_a_clean_step,
          check_undo_cell_is_sourced, check_fail_closed, check_bare_numbers_and_unwritable_values,
          check_existing_users_unchanged]


def run_checks(cf, first=False, step=1):
    """{check name: why it failed} for the checks that fail on this formatter (only the first one if first); step:
    every step-th source (every())."""
    out = {}
    for chk in CHECKS:
        try:
            chk(cf, step)
        except Exception as ex:           # an error is a failing test too (unittest's ERROR)
            out[chk.__name__] = f'{type(ex).__name__}: {str(ex)[:300]}'
            if first:
                break
    return out


def assert_reads_this_tree(case, cf):
    """The module under test reads only this tree: every absolute path among its globals (and _api's default path)
    lies under PRIM."""
    prim = os.path.realpath(PRIM)
    case.assertEqual(os.path.realpath(cf.PRIM), prim)
    paths = {k: v for k, v in vars(cf).items() if isinstance(v, str) and os.path.isabs(v)}
    paths['_api(path)'] = cf._api.__defaults__[0]
    case.assertIn('SKILLS', paths)
    for k, v in paths.items():
        r = os.path.realpath(v)
        case.assertTrue(r == prim or r.startswith(prim + os.sep), f'{k} = {v} lies outside {prim}')


class TestLitPairing(unittest.TestCase):
    def setUp(self):
        self.cf = load()                  # a fresh module per test: no registry or patch leaks between tests
        assert_reads_this_tree(self, self.cf)


for _chk in CHECKS:
    setattr(TestLitPairing, 'test_' + _chk.__name__[len('check_'):], lambda self, chk=_chk: chk(self.cf))


# --------------------------------------------------------------------------------------------------- the mutants
_API_TIE = "        if (want_call, want_arg) != (call, arg):\n"
_SKILL_TIE = "        if skill_of(call) != want_skill or want_arg != arg:\n"
_TOP = "    if not top:\n"
_FAULT = ("        return None if fault else 'a fault constant stands only in a fault cell "
          "(format_cell(step, fault=True))'\n")
_SPLAT = "    if arg is None:\n        return 'a literal in a splat fills no named argument'\n"
_WALK_LIST = ("    elif isinstance(v, (list, tuple)):\n        for x in v:\n"
              "            yield from _lit_sites(x, False)\n")
_WALK_EXPR = "        yield from _lit_sites(v.a, False)\n        yield from _lit_sites(v.b, False)\n"
_CHECKED = "        bad = lit_problems(self, fault)\n"
_RECHECK = "    if not _registered(source, v):\n        return f'its source is not registered with the value {v!r}'\n"
_MATCH = "        return abs(float(reg[source]) - float(v)) <= 1e-12\n"
_FALLBACK = ("    raise ValueError(f'the formatter writes Lit, Ref, Expr, strings, booleans, None and lists of "
             "them, not '\n                     f'{type(x).__name__} {x!r}')\n")
_UNDO = ("            undo = format_cell([Call('doc.undo', {'cells': Lit(1, 'api default: doc.undo.cells')})])"
         "  # trained, G12\n")
_ONE_CELL = "                after, cells = own[-1].assign, [format_cell(flipped, fault=True)]\n"
_TWO_CELLS = ("                after, cells = 'mf', [format_cell(flipped, fault=True), "
              "format_cell([r, m], fault=True)]\n")
_SHORT = "        if bound.get(name) == 1 and name not in modules:\n"
_PLAIN_IMPORT = "        return node.level >= 1 and all(a.name != '*' for a in node.names)\n"
_CALL_NAME = "        if not isinstance(self.name, str) or not all(_is_name(p) for p in self.name.split('.')):\n"
_PATH_ITEM = "            if not isinstance(p, str) and (not isinstance(p, int) or isinstance(p, bool)):\n"
_IS_NAME = "    return isinstance(x, str) and x.isascii() and x.isidentifier() and not keyword.iskeyword(x)\n"
MUTANTS = [
    ('api_any_call', "an api default's call is not checked", [(_API_TIE, "        if want_arg != arg:\n")]),
    ('api_any_arg', "an api default's argument is not checked", [(_API_TIE, "        if want_call != call:\n")]),
    ('api_call_suffix', 'an api default fits any call whose name ends with its call',
     [(_API_TIE, "        if not call.endswith(want_call) or want_arg != arg:\n")]),
    ('api_nested', 'an api default inside an Expr or a list is accepted',
     [(_TOP, "    if not top and kind != 'api default':\n")]),
    ('skill_nested', 'a skill default inside an Expr or a list is accepted',
     [(_TOP, "    if not top and kind != 'skill default':\n")]),
    ('skill_any_call', "a skill default's call is not checked (a primitive takes it)",
     [(_SKILL_TIE, "        if want_arg != arg:\n")]),
    ('skill_any_skill', "any skill takes another skill's default",
     [(_SKILL_TIE, "        if skill_of(call) is None or want_arg != arg:\n")]),
    ('skill_any_arg', "a skill default's argument is not checked",
     [(_SKILL_TIE, "        if skill_of(call) != want_skill:\n")]),
    ('skill_bare_name', 'a call name without skills. counts as the skill',
     [(_SKILL_TIE, "        if skill_of(call) != want_skill and skill_of(SKILL_CALL + call) != want_skill "
                   "or want_arg != arg:\n")]),
    ('skill_last_part', 'skills.<any module>.<function> runs the function',
     [(_SKILL_TIE, "        if call.rpartition('.')[2] != want_skill.rpartition('.')[2] or want_arg != arg:\n")]),
    ('short_any_binding', 'a short skill name bound twice still counts',
     [(_SHORT, "        if name not in modules:\n")]),
    ('short_module_name', "a short skill name that is a module's name counts",
     [(_SHORT, "        if bound.get(name) == 1:\n")]),
    ('short_alias', 'an aliased import gives a short name',
     [("                if a.asname is None and f'{node.module}.{a.name}' in fns:\n                    short[a.name] = "
       "f'{node.module}.{a.name}'\n",
       "                if f'{node.module}.{a.name}' in fns:\n                    short[a.asname or a.name] = "
       "f'{node.module}.{a.name}'\n")]),
    ('short_any_level', 'an import from any package gives a short name',
     [("        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:\n",
       "        if isinstance(node, ast.ImportFrom) and node.module:\n")]),
    # F2 of the TS9 review: an __init__.py that is not plain gives no short names; an alias binds its asname
    ('short_any_statement', 'statements other than the docstring, relative imports and __all__ are skipped, not '
     'refused (an if, for, del or assignment that rebinds a name is missed)',
     [("            return out                    # F2: no short names at all\n", "            continue\n")]),
    ('rev_alias_bind', "the review's mutant: an import is counted under the name it imports, not its alias",
     [("            names = [a.asname or a.name for a in node.names]\n",
       "            names = [a.name for a in node.names]\n")]),
    ('short_star_import', 'a star import (it binds names the ast does not list) is a plain statement',
     [(_PLAIN_IMPORT, "        return node.level >= 1\n")]),
    ('short_absolute_import', 'an absolute from-import is a plain statement',
     [(_PLAIN_IMPORT, "        return all(a.name != '*' for a in node.names)\n")]),
    ('short_all_any_value', '__all__ = <any expression> is a plain statement (a walrus in it rebinds a name)',
     [("        try:\n            v = ast.literal_eval(node.value)\n        except (ValueError, TypeError, "
       "SyntaxError, MemoryError, RecursionError):\n            return False\n        return isinstance(v, (list, "
       "tuple)) and all(isinstance(x, str) for x in v)\n", "        return True\n")]),
    ('short_two_all', '__all__ may be assigned twice', [("    if bound.get('__all__', 0) > 1:\n", "    if False:\n")]),
    ('short_submodule_name', "only a skill module's name (not every submodule's) is left out",
     [("    modules = {e.split('.', 1)[0] for e in os.listdir(root)}",
       "    modules = {s.split('.', 1)[0] for s in fns}")]),
    ('fault_anywhere', 'a fault constant is accepted in a clean cell', [(_FAULT, "        return None\n")]),
    ('fault_cells_free', 'a fault cell takes any source anywhere',
     [("    if kind == 'fault':\n", "    if fault:\n        return None\n    if kind == 'fault':\n")]),
    ('splat_free', 'a Lit in a splat is accepted', [(_SPLAT, '')]),
    ('unknown_kind', 'a source kind with no rule is accepted',
     [("        return f'no pairing rule for a {kind!r} source'\n", "        return None\n")]),
    ('no_recheck', 'a Lit changed after it was made is not re-checked when written', [(_RECHECK, '')]),
    ('nan_matches', "NaN matches every source (HEAD's test)",
     [(_MATCH, "        return not abs(float(reg[source]) - float(v)) > 1e-12\n")]),
    ('caller_value', "a Lit writes the caller's value, not its source's",
     [("        self.v, self.source = reg[source], source", "        self.v, self.source = v, source")]),
    ('kind_parse', "the source's kind is parsed on ':' alone",
     [("    kind, _, target = source.partition(': ')\n", "    kind, _, target = source.partition(':')\n")]),
    ('code_unchecked', 'Call.code() does not check its Lits', [(_CHECKED, "        bad = []\n")]),
    ('code_ignores_fault', 'Call.code() checks every cell as a clean cell',
     [(_CHECKED, "        bad = lit_problems(self)\n")]),
    ('splat_unwalked', 'a splat is not checked',
     [("    items = list(call.kw.items()) + ([(None, call.splat)] if call.splat is not None else [])\n",
       "    items = list(call.kw.items())\n")]),
    ('lists_unwalked', 'Lits inside a list are not checked', [(_WALK_LIST, "    elif False:\n        pass\n")]),
    ('exprs_unwalked', 'Lits inside an Expr are not checked', [(_WALK_EXPR, "        pass\n")]),
    ('expr_operand_top', "an Expr's operands count as the argument's value",
     [(_WALK_EXPR, "        yield from _lit_sites(v.a, top)\n        yield from _lit_sites(v.b, top)\n")]),
    ('list_item_top', "a list's items count as the argument's value",
     [(_WALK_LIST, _WALK_LIST.replace('_lit_sites(x, False)', '_lit_sites(x, top)'))]),
    ('cell_flag_forced', 'format_cell treats every cell as a fault cell',
     [("    lines = [c.code(fault=fault) for c in step]\n", "    lines = [c.code(fault=True) for c in step]\n")]),
    ('cell_flag_dropped', 'format_cell drops its fault flag (fault cells refuse the overshoot)',
     [("    lines = [c.code(fault=fault) for c in step]\n", "    lines = [c.code() for c in step]\n")]),
    ('flipped_clean', "the undo fault's flipped cell (own re-measure) is formatted as a clean cell",
     [(_ONE_CELL, "                after, cells = own[-1].assign, [format_cell(flipped)]\n")]),
    ('flipped_clean_remeasure', "the undo fault's flipped cell (new re-measure) is formatted as a clean cell",
     [(_TWO_CELLS, "                after, cells = 'mf', [format_cell(flipped), format_cell([r, m], fault=True)]\n")]),
    ('remeasure_clean', "the undo fault's re-measure cell is formatted as a clean cell (it is a fault cell)",
     [(_TWO_CELLS, "                after, cells = 'mf', [format_cell(flipped, fault=True), format_cell([r, m])]\n")]),
    ('undo_cell_masked', 'the trained undo cell is formatted as a fault cell',
     [(_UNDO, _UNDO.replace("})])  # trained", "})], fault=True)  # trained"))]),
    ('undo_cell_unsourced', "HEAD's trained undo cell: the string 'cg.doc.undo(cells=1)', not through its source",
     [(_UNDO, "            undo = 'cg.doc.undo(cells=1)'\n")]),
    ('clean_cells_fault', "inject_fault formats the plan's clean cells as fault cells",
     [("    clean = [format_cell(s) for s in steps]\n", "    clean = [format_cell(s, fault=True) for s in steps]\n")]),
    ('unwritable_repr', 'a value the formatter cannot write is written with repr()',
     [(_FALLBACK, "    return repr(x)\n")]),
    ('bare_number_types', "HEAD's bare-number rule: only int and float are refused, anything else is repr()",
     [("    if isinstance(x, numbers.Number):\n", "    if isinstance(x, (int, float)):\n"),
      (_FALLBACK, "    return repr(x)\n")]),
    # F1 of the TS9 review: names, operators and Ref path items are written as they are
    ('expr_any_op', 'an Expr writes any operator (HEAD)',
     [("        if not isinstance(self.op, str) or self.op not in OPS:\n", "        if False:\n")]),
    ('ref_var_unchecked', "a Ref's variable is not checked (HEAD)",
     [("        _check_name(self.var, 'a Ref variable')\n", "        pass\n")]),
    ('path_any_item', 'a Ref path item is written as int() of anything (HEAD)',
     [(_PATH_ITEM, "            if False:\n")]),
    ('path_bool_item', 'a bool is a Ref path index', [(_PATH_ITEM, "            if not isinstance(p, (str, int)):\n")]),
    ('call_name_unchecked', "a Call's name is not checked (HEAD)", [(_CALL_NAME, "        if False:\n")]),
    ('call_name_last_part', "only the last dotted part of a Call's name is checked",
     [(_CALL_NAME, "        if not isinstance(self.name, str) or not _is_name(self.name.split('.')[-1]):\n")]),
    ('kw_name_unchecked', 'keyword argument names are not checked (HEAD)',
     [("            _check_name(k, 'a keyword argument name')\n", "            pass\n")]),
    ('assign_unchecked', 'the assign target is not checked (HEAD)',
     [("            _check_name(self.assign, 'an assign target')\n", "            pass\n")]),
    ('names_may_be_keywords', 'a keyword (None, class, lambda) counts as a name',
     [(_IS_NAME, "    return isinstance(x, str) and x.isascii() and x.isidentifier()\n")]),
    ('names_may_be_non_ascii', "a non-ASCII identifier counts as a name (the fullwidth 'class', which Python reads as "
     'a variable named class)',
     [(_IS_NAME, "    return isinstance(x, str) and x.isidentifier() and not keyword.iskeyword(x)\n")]),
]


def mutate(source, edits):
    """The source with each (old, new) applied; a ValueError if an old text does not occur exactly once."""
    for old, new in edits:
        n = source.count(old)
        if n != 1:
            raise ValueError(f'the mutant text occurs {n} times, not once: {old!r}')
        source = source.replace(old, new)
    return source


MUTANT_RUN = unittest.skipUnless(MUTANTS_ON, 'the mutation run: run this file directly, or set CHARGEN_LIT_MUTANTS=1')


class TestMutants(unittest.TestCase):
    def setUp(self):
        with open(FORMATTER, encoding='utf-8') as f:
            self.src = f.read()
        assert_reads_this_tree(self, load(self.src))

    @MUTANT_RUN
    def test_unmutated_copy_passes(self):
        self.assertEqual(run_checks(load(self.src, 'cf_unmutated'), step=MUTANT_STEP), {})

    def test_mutant_texts_occur_once(self):
        ids = [m[0] for m in MUTANTS]
        self.assertEqual(len(ids), len(set(ids)))
        for mid, _, edits in MUTANTS:
            for old, _ in edits:
                self.assertEqual(self.src.count(old), 1, f'mutant {mid} is stale: {old!r}')


def _mutant_test(mid, what, edits):
    @MUTANT_RUN
    def test(self):
        cf = load(mutate(self.src, edits), 'cf_mutant_' + mid)
        self.assertTrue(run_checks(cf, first=True, step=MUTANT_STEP), f'mutant {mid} ({what}) survived every check')
    return test


for _mid, _what, _edits in MUTANTS:
    setattr(TestMutants, 'test_mutant_' + _mid, _mutant_test(_mid, _what, _edits))


if __name__ == '__main__':
    unittest.main()
