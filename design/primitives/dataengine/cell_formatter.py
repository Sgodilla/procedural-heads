"""Mechanical cell formatter with provenance (SPEC v3.1 D7; training review 1 problem 4, training review 2 T2 and T4,
training review 3 sections 2.1-2.3). Claude-written TOOLING code: it renders the oracle's decisions as cells; it writes
no natural-language text and no comments into any cell.

Why provenance. The REPL's gain is that variables carry measured numbers into calls (cg.face.fit_measured(
**s["fit_args"])), so the model never copies a number. A formatter that printed literals would teach number copying,
the weakness of the XML form, and E7 would compare the wrong thing. So every oracle value records the result it came
from, and the cell refers to it:

  Ref('s', 'fit_args')          -> s["fit_args"]            (a key of a measure result)
  Ref('r0', 0)                  -> r0[0]                    (an image of a render result)
  Ref('r0')                     -> r0                       (the whole result)
  Expr('+', Ref('ht', 'melanin'), Expr('-', Ref('ht', 'melanin'), Ref('h', 'melanin')))
                                -> (ht["melanin"] + (ht["melanin"] - h["melanin"]))
  Lit(0.36, 'skill default: light.shot.face_frac') -> 0.36  (a constant the oracle chose; its SOURCE is checked)
v3: a bare number with no source is REFUSED (ValueError). Strings (names, views, tiers) and booleans are not numbers
and need no source.
v3.1 (2.3): the source is CHECKED. Lit(v, source) is refused unless (source, v) is registered:
  'api default: <call>.<arg>'                 the argument's default in api.json (primitives, measures, state)
  'skill default: <module>.<function>.<arg>'  a keyword default of a skill function (proto/chargen/skills/*.py, read
                                              with ast, never imported)
  'fault: <name>'                             the fault constants in FAULT_CONSTANTS
So Lit(16, 'oracle') (v1's skin index 16 with a label on it) is refused, and so is a registered source with another
value.
G12 (R2 plan v2, TS9, SPEC D7's open item of v3.2): the source is also TIED to the call and the argument
it fills. Call.code(), and so format_cell(), refuses a Lit unless
  'api default: <call>.<arg>'                 it is the whole value of argument <arg> in a call to <call>
  'skill default: <module>.<function>.<arg>'  it is the whole value of argument <arg> in a call to that skill:
                                              cg.skills.<module>.<function>(...), or cg.skills.<function>(...) when
                                              skills/__init__.py imports <function> from <module> (skill_calls)
  'fault: <name>'                             it stands in a fault cell, format_cell(step, fault=True): inject_fault
                                              formats only the cells it lists in fault_cells (loss-masked) that way
A default inside an Expr or a list is not the default of the argument, so it is refused; so is a Lit in a splat (it
fills no named argument) and a source kind with no rule here (fail closed). Each Lit is checked again when it is
written, so a Lit changed after it was made is refused, and it writes its source's registered value. So
Lit(0.36, 'api default: camera.set_framing.face_frac') is refused as skin.set_texture's index (D7's example),
Lit(1.0, 'skill default: light.shot.side') as studio_light's side, and the undo fault's overshoot in a clean cell.
lit_problems(call, fault) lists one call's wrong pairings without raising. The undo fault's trained cg.doc.undo(cells=1)
cell is written through Lit(1, 'api default: doc.undo.cells'). Also fail closed (G12): the formatter writes Lit, Ref,
Expr (and objects with a code() method), strings, booleans, None and lists or tuples of them; a bare number of any
numeric type (numpy's, Fraction, Decimal), a NaN Lit, a dict, a set or any other object is refused.
F1 of the TS9 review: the names and operators of a cell are written as they are, so no number (or other
code) may hide there. A Ref's variable, a keyword argument's name, an assign target and each dotted part of a Call
name must be an ASCII identifier that is not a keyword (Python reads any other name after NFKC normalisation, so a
fullwidth 'class' is a variable named class); an Expr operator must be + - * or /; a Ref path item must be a str key
or an int index that is not a bool. Anything else is refused (ValueError) when the cell is written.
One cell per oracle step: a step is the oracle's act calls up to and including the renders and measures it reads
before its next decision (SPEC v1 D7, kept).

Faults (10-20 % of SFT trajectories; the oracle never fails on its own, so without them SFT never shows recovery).
The tool results (traceback, refusal, measure values) come from the server when the cells are executed, never from
this module. The fault cells are loss-masked in SFT (D7 v3.1): the model learns the recovery, not the mistake. v3.2
(training review 3 verify item 2): the stale fault masks [i, i+1], the faulty cell AND the next step the server refuses,
so the refused step is not a training target either.
  typo_key  a cell that only reads a result uses a misspelt key -> KeyError, nothing changes -> the right cell
  stale     v3.1 (2.2): ONLY where the next step reads a result made in the faulty act cell (its
            render, or a measure of that render). The faulty cell also misspells that key -> it raises and is rolled
            back, so its render and measure are stale -> the next step uses them -> the server refuses ("no longer
            current", v2 stamping) -> the cell again without the typo -> the next step. v3 placed it before a step that
            read only a REFERENCE measure, which carries no stamp: no refusal came, and the record taught "a cell
            failed, carry on". proto_selftest() runs the faulted plan on the prototype server and asserts the refusal.
  undo      v3 (T2): ONLY an edit whose value came from a measured value against the target is applied the wrong way;
            the evidence is the SAME measure, re-run on a new render of the same view and tier, against the same
            target value -> the error got worse -> cg.doc.undo(cells=1) -> the clean step.
            v3.1 (2.1): the error must at least double, and must clear the measure's noise:
              - one-way ops (ONE_WAY: they can only remove, e.g. hair.cut_below) overshoot the target:
                target + 2 (target - current) = 3 target - 2 current. v3's "other side of the current value"
                (2 current - target) was a no-op for a cut: it cut below the current ends and removed nothing;
              - two-way ops: an Expr's sign is flipped, or an absolute value is moved to 2 current - target (both
                double the distance);
              - the placement is skipped unless the oracle's own numbers (Evidence.env) give |current - target| >=
                2 m, m = MARGIN_SD x the measure's repeat sd at that tier, and the wrong value lies inside the
                argument's api.json range; exporter.check_undos keeps a record only if the error grew by more than m.
            The step records an evidence spec (measure, key, target ref, repeat sd) so the runner can write the
            server's values next to the undo (S59).

Cost (T4): plan_cost counts render units per tier (P0 0.25, P1 1, P2 4 per view; api.json render_tiers). The v3.1 demo
uses one P2 view for compare_shape and P1 for checks; the budget is set from the oracle's measured cost (SPEC D3).

    python -I -B dataengine/cell_formatter.py            # symbolic self-test
    python -I -B dataengine/cell_formatter.py --proto    # plus the stale fault on the prototype server (sandboxed
                                                         # kernel; set CHARGEN_SESSION_BASE to a scratch directory)
"""
import ast
import json
import keyword
import numbers
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PRIM = os.path.dirname(HERE)
SKILLS = os.path.join(PRIM, 'proto', 'chargen', 'skills')
SKILL_CALL = 'skills.'        # G12: a skill's Call name: skills.<module>.<function> or skills.<function>
TIER_COST = {'P0': 0.25, 'P1': 1.0, 'P2': 4.0}
MARGIN_SD = 3.0               # m = 3 x the measure's repeat sd (training review 3: a no-op passes 1.5-1.8 % of the time)
FAULT_CONSTANTS = {'fault: wrong sign': -1, 'fault: overshoot': 2}
ONE_WAY = {'hair.cut_below', 'hair.set_fringe', 'hair.thin'}   # can only remove: a near-side wrong value is a no-op
OPS = ('+', '-', '*', '/')    # F1: the only Expr operators written


# ----------------------------------------------------------------------------------------------- literal registry
def _api(path=os.path.join(PRIM, 'api.json')):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _api_args(api):
    return {p['name']: {a['name']: a for a in p.get('args', [])}
            for sec in ('primitives', 'measures', 'state') for p in api.get(sec, []) if isinstance(p, dict)}


def api_defaults(api):
    """'api default: <call>.<arg>' -> the numeric default of every agent-visible argument of api.json."""
    out = {}
    for call, args in _api_args(api).items():
        for an, a in args.items():
            d = a.get('default')
            if isinstance(d, (int, float)) and not isinstance(d, bool):
                out[f'api default: {call}.{an}'] = d
    return out


def _skill_functions(root):
    """(module, ast.FunctionDef) of every top-level function of the skill modules (read with ast, never imported)."""
    for fn in sorted(os.listdir(root)):
        if not fn.endswith('.py') or fn.startswith('_'):
            continue
        with open(os.path.join(root, fn), encoding='utf-8') as f:
            tree = ast.parse(f.read())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                yield fn[:-3], node


def skill_defaults(root=SKILLS):
    """'skill default: <module>.<function>.<arg>' -> the numeric keyword defaults of the skill functions (ast only)."""
    out = {}
    for mod, node in _skill_functions(root):
        pos = node.args.posonlyargs + node.args.args
        pairs = list(zip(pos[len(pos) - len(node.args.defaults):], node.args.defaults))
        pairs += [(a, d) for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults) if d is not None]
        for a, d in pairs:
            try:
                v = ast.literal_eval(d)
            except ValueError:
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f'skill default: {mod}.{node.name}.{a.arg}'] = v
    return out


def _plain_init_statement(node, k):
    """F2: True for a statement that skills/__init__.py may hold and still give short names: the module docstring
    (statement k = 0), a relative from-import with no star, or __all__ = a list or tuple of strings."""
    if isinstance(node, ast.ImportFrom):
        return node.level >= 1 and all(a.name != '*' for a in node.names)
    if isinstance(node, ast.Assign):
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name) or node.targets[0].id != '__all__':
            return False
        try:
            v = ast.literal_eval(node.value)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            return False
        return isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v)
    return k == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and \
        isinstance(node.value.value, str)


def skill_calls(root=SKILLS):
    """G12: {Call name: '<module>.<function>'} of the skill functions (ast only, never imported).
    skills.<module>.<function> names every one. skills.<name> names one only when the package's __init__.py binds
    <name> once, by `from .<module> import <name>` with no alias, and <name> is not also the name of a module or package
    in the skills folder (importing that submodule rebinds the name); any other short name is left out. F2 of the TS9
    review, fail closed: an import binds its alias (asname), not the name it imports, and an __init__.py that holds
    anything but the module docstring, relative from-imports (no star) and one __all__ = [...] of strings gives no
    short names at all, since any other statement (if, for, try, with, del, def, an assignment, a walrus) can bind or
    delete a name."""
    fns = {f'{mod}.{node.name}' for mod, node in _skill_functions(root)}
    out = {SKILL_CALL + s: s for s in fns}
    init = os.path.join(root, '__init__.py')
    if not os.path.isfile(init):
        return out
    with open(init, encoding='utf-8') as f:
        tree = ast.parse(f.read())
    bound, short = {}, {}
    for k, node in enumerate(tree.body):
        if not _plain_init_statement(node, k):
            return out                    # F2: no short names at all
        if isinstance(node, ast.ImportFrom):
            names = [a.asname or a.name for a in node.names]
        else:
            names = ['__all__'] if isinstance(node, ast.Assign) else []
        for n in names:
            bound[n] = bound.get(n, 0) + 1
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            for a in node.names:
                if a.asname is None and f'{node.module}.{a.name}' in fns:
                    short[a.name] = f'{node.module}.{a.name}'
    if bound.get('__all__', 0) > 1:
        return out                        # F2: one __all__ assignment
    modules = {e.split('.', 1)[0] for e in os.listdir(root)}      # every submodule's name, the skill modules' too
    for name, s in short.items():
        if bound.get(name) == 1 and name not in modules:
            out[SKILL_CALL + name] = s
    return out


_REG = {}
_SKILL_CALLS = {}


def registry():
    if not _REG:
        _REG.update(api_defaults(_api()))
        _REG.update(skill_defaults())
        _REG.update(FAULT_CONSTANTS)
    return _REG


def skill_of(name):
    """G12: the skill '<module>.<function>' that a Call name runs (skill_calls, read once), or None."""
    if not _SKILL_CALLS:
        _SKILL_CALLS.update(skill_calls())
    return _SKILL_CALLS.get(name)


def _registered(source, v):
    """True if (source, v) is registered: v is an int or a float (not a bool) within 1e-12 of the source's value, so
    never a NaN (HEAD's `> 1e-12` test let a NaN through with any source)."""
    if not isinstance(source, str) or not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    reg = registry()
    if source not in reg:
        return False
    try:
        return abs(float(reg[source]) - float(v)) <= 1e-12
    except OverflowError:
        return False


def lit_problem(lit, call, arg, top, fault):
    """G12: why a Lit may not stand where it is, or None. call: the name of the Call whose argument holds it; arg: that
    argument (None: the splat); top: the Lit IS the argument's value (not inside an Expr or a list); fault: the cell is
    a fault cell. The registration is checked again, so a Lit whose value or source was changed after it was made is
    caught."""
    source, v = getattr(lit, 'source', None), getattr(lit, 'v', None)
    if not _registered(source, v):
        return f'its source is not registered with the value {v!r}'
    if arg is None:
        return 'a literal in a splat fills no named argument'
    kind, _, target = source.partition(': ')
    if kind == 'fault':
        return None if fault else 'a fault constant stands only in a fault cell (format_cell(step, fault=True))'
    if kind == 'api default':
        want_call, _, want_arg = target.rpartition('.')
        if (want_call, want_arg) != (call, arg):
            return f'an api default fills only its own call and argument, {target}'
    elif kind == 'skill default':
        want_skill, _, want_arg = target.rpartition('.')
        if skill_of(call) != want_skill or want_arg != arg:
            return f"a skill default fills only its skill's named argument, {SKILL_CALL}{target}"
    else:
        return f'no pairing rule for a {kind!r} source'
    if not top:
        return f'an {kind} is accepted only as the whole value of its argument, not inside an Expr or a list'
    return None


def _is_name(x):
    """F1: x is a str that is an ASCII identifier and not a keyword, so it holds no number and no other code. ASCII
    (02:00): Python reads a non-ASCII name after NFKC normalisation, so a fullwidth 'class'
    would be a variable named class and 'x' with a mathematical bold digit two would be x2."""
    return isinstance(x, str) and x.isascii() and x.isidentifier() and not keyword.iskeyword(x)


def _check_name(x, what):
    """F1: refuse (ValueError) a name that the formatter would write as it is, unless _is_name(x)."""
    if not _is_name(x):
        raise ValueError(f'{what} is written as it is, so it must be a name (an ASCII identifier, not a keyword), '
                         f'not {x!r}')


class Lit:
    def __init__(self, v, source):
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise ValueError(f'Lit holds a number, not {v!r}: names and booleans need no source')
        reg = registry()
        if not isinstance(source, str) or source not in reg:
            raise ValueError(f'literal {v!r}: source {source!r} is not registered (api.json defaults, skill defaults, '
                             f'fault constants)')
        if not _registered(source, v):
            raise ValueError(f'literal {v!r} does not match its source {source!r} = {reg[source]!r}')
        self.v, self.source = reg[source], source        # G12: a Lit writes its source's registered value

    def code(self):
        return repr(self.v)


class Ref:
    def __init__(self, var, *path):
        self.var, self.path = var, path

    def code(self):
        """F1: the variable must be a name; a path item a str key or an int index that is not a bool (HEAD wrote int()
        of anything: 2.7 as [2], True as [1])."""
        _check_name(self.var, 'a Ref variable')
        for p in self.path:
            if not isinstance(p, str) and (not isinstance(p, int) or isinstance(p, bool)):
                raise ValueError(f'a Ref path item is a str key or an int index (not a bool), not {p!r}')
        return self.var + ''.join(f'[{json.dumps(p)}]' if isinstance(p, str) else f'[{int(p)}]' for p in self.path)


class Expr:
    def __init__(self, op, a, b):
        self.op, self.a, self.b = op, a, b

    def code(self):
        """F1: the operator is written as it is, so it must be one of OPS."""
        if not isinstance(self.op, str) or self.op not in OPS:
            raise ValueError(f'an Expr operator is written as it is, so it must be one of + - * /, not {self.op!r}')
        return f'({_c(self.a)} {self.op} {_c(self.b)})'


def _c(x):
    if hasattr(x, 'code'):
        return x.code()
    if isinstance(x, str):
        return json.dumps(x)
    if isinstance(x, (list, tuple)):
        return '[' + ', '.join(_c(y) for y in x) + ']'
    if isinstance(x, bool) or x is None:
        return repr(x)
    if isinstance(x, numbers.Number):
        raise ValueError(f'bare number {x!r} with no source: wrap it in Lit(value, source) or take it from a result')
    raise ValueError(f'the formatter writes Lit, Ref, Expr, strings, booleans, None and lists of them, not '
                     f'{type(x).__name__} {x!r}')


def _eval(x, env):
    """The number an oracle value had, from the oracle's own numbers env {ref code: value}; None if one is unknown."""
    if isinstance(x, Lit):
        return float(x.v)
    if isinstance(x, Ref):
        v = env.get(x.code())
        return None if v is None else float(v)
    if isinstance(x, Expr):
        a, b = _eval(x.a, env), _eval(x.b, env)
        if a is None or b is None:
            return None
        return {'+': a + b, '-': a - b, '*': a * b}.get(x.op) if x.op != '/' else (a / b if b else None)
    return None


def _lit_sites(v, top=True):
    """(Lit, top) for every Lit in an argument value; top is True only for a Lit that IS the value."""
    if isinstance(v, Lit):
        yield v, top
    elif isinstance(v, Expr):
        yield from _lit_sites(v.a, False)
        yield from _lit_sites(v.b, False)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _lit_sites(x, False)


def lit_problems(call, fault=False):
    """G12: the call's Lits that are not tied to the call and the argument they fill, as text ([] when every one is).
    fault: the call stands in a fault cell."""
    out = []
    items = list(call.kw.items()) + ([(None, call.splat)] if call.splat is not None else [])
    for arg, v in items:
        for lit, top in _lit_sites(v):
            why = lit_problem(lit, call.name, arg, top, fault)
            if why:
                where = f'{call.name}({arg}=...)' if arg is not None else f'{call.name}(**...)'
                out.append(f'Lit({getattr(lit, "v", None)!r}, {getattr(lit, "source", None)!r}) in {where}: {why}')
    return out


class Call:
    """One library call. assign: the variable that receives its result (measures, renders); splat: a Ref whose value
    is a dict of keyword arguments (s["fit_args"])."""

    def __init__(self, name, kw=None, assign=None, splat=None, show=False):
        self.name, self.kw, self.assign, self.splat, self.show = name, dict(kw or {}), assign, splat, show

    def code(self, *, fault=False):
        """The call's line. fault: it stands in a fault cell (G12: only there may a fault constant stand). A Lit that
        is not tied to this call and the argument it fills is refused (ValueError), and so (F1) is a keyword argument
        name, an assign target or any dotted part of the call's name that is not a name."""
        if not isinstance(self.name, str) or not all(_is_name(p) for p in self.name.split('.')):
            raise ValueError(f'a Call name is written as it is, so each dotted part must be a name, not {self.name!r}')
        for k in self.kw:
            _check_name(k, 'a keyword argument name')
        if self.assign:
            _check_name(self.assign, 'an assign target')
        bad = lit_problems(self, fault)
        if bad:
            raise ValueError('literal source not tied to its call and argument (G12): ' + '; '.join(bad))
        args = [f'{k}={_c(v)}' for k, v in self.kw.items()]
        if self.splat is not None:
            args.append('**' + _c(self.splat))
        line = f'cg.{self.name}({", ".join(args)})'
        return f'{self.assign} = {line}' if self.assign else line

    def is_act(self):
        return not (self.name == 'render' or self.name.startswith(('measure.', 'doc.', 'show', 'zoom', 'find', 'budget')))


class Evidence:
    """What the undo fault may flip in one step, and how the error shows (T2; 2.1).
    call, arg: the act call and argument whose value is flipped; measure: the measure Call that shows the error (the
    step's own re-measure, or the one to re-run on a new render of the same view and tier, with render); key: its key;
    target, current: Refs of the target value and of the value before the edit; env: the oracle's numbers {ref code:
    value} for those Refs (and any other Ref the flipped value reads); repeat_sd: the measure's repeat sd at that tier
    (the runner measures it, S59)."""

    def __init__(self, call, arg, measure, key, target, current, env, repeat_sd, render=None):
        self.call, self.arg, self.measure, self.key = call, arg, measure, key
        self.target, self.current, self.env, self.repeat_sd, self.render = target, current, dict(env), repeat_sd, render


def format_cell(step, *, fault=False):
    """step: list of Call. Prints every measure result it assigns (key=value text) and shows the renders it marks.
    fault: the cell is a fault cell (loss-masked; inject_fault lists it in fault_cells): G12, only there may a fault
    constant stand. A caller that writes a fault cell itself must mask it the same way."""
    lines = [c.code(fault=fault) for c in step]
    for c in step:
        if c.assign and c.name.startswith('measure.'):
            lines.append(f'print({c.assign})')
        if c.assign and c.name == 'render' and c.show:
            lines.append(f'cg.show(*{c.assign})')
    return '\n'.join(lines)


def plan_cost(steps):
    """Render units of a plan (list of steps of Call): views x tier cost, summed."""
    u = 0.0
    for s in steps:
        for c in s:
            if c.name == 'render':
                u += TIER_COST[c.kw.get('tier', 'P1')] * len(c.kw.get('views', ['front']))
    return u


def cells_cost(cells):
    """Render units of emitted cells (code strings): every cg.render(views=[...], tier=...) line. An upper bound: a
    cell refused at an earlier call never reaches its render."""
    import re
    u = 0.0
    for c in cells:
        for m in re.finditer(r'cg\.render\(views=\[([^\]]*)\], tier="(P[012])"\)', c):
            u += TIER_COST[m.group(2)] * len([v for v in m.group(1).split(',') if v.strip()])
    return u


def _refs(v):
    out, stack = [], [v]
    while stack:
        x = stack.pop()
        if isinstance(x, Ref):
            out.append(x)
        elif isinstance(x, Expr):
            stack += [x.a, x.b]
        elif isinstance(x, (list, tuple)):
            stack += list(x)
    return out


def _key_refs(step):
    return [r for c in step for v in list(c.kw.values()) + [c.splat] for r in _refs(v)
            if r.path and isinstance(r.path[-1], str)]


def _made_in(step):
    """The variables a step assigns from a render, or from a measure that reads a render of that step: the results
    the server stamps with the step's document version (a reference measure carries no stamp)."""
    renders = {c.assign for c in step if c.name == 'render' and c.assign}
    made = set(renders)
    for c in step:
        if c.assign and c.name.startswith('measure.') and \
                any(r.var in renders for v in c.kw.values() for r in _refs(v)):
            made.add(c.assign)
    return made


def _misspell(key):
    return key.replace('_', '', 1) if '_' in key else key + 's'


def _reads_measure(v, measure_vars):
    """True if the value v reads a key of a measure result (a Ref into one of measure_vars, maybe inside an Expr)."""
    return any(r.var in measure_vars and r.path for r in _refs(v))


def _wrong_value(call, v, ev):
    """The edit applied the wrong way, so that the distance to the target at least doubles; None if no such value
    exists for v. One-way ops overshoot the target (3 target - 2 current); two-way ops flip an Expr's sign or move an
    absolute target value to 2 current - target."""
    t, cur = ev.target, ev.current
    if call in ONE_WAY:
        return Expr('+', t, Expr('*', Lit(2, 'fault: overshoot'), Expr('-', t, cur)))
    if isinstance(v, Expr) and v.op in '+-':
        return Expr('-' if v.op == '+' else '+', v.a, v.b)
    if isinstance(v, Ref) and v.code() == t.code():
        return Expr('-', cur, Expr('-', t, cur))
    return None


def _undo_ok(ev, wrong, args):
    """(ok, why): the placement rule of training review 3, 2.1, on the oracle's own numbers."""
    t, c, w = _eval(ev.target, ev.env), _eval(ev.current, ev.env), _eval(wrong, ev.env)
    if None in (t, c, w) or not isinstance(ev.repeat_sd, (int, float)) or ev.repeat_sd <= 0:
        return False, 'no numbers or no repeat sd for this edit'
    m = MARGIN_SD * ev.repeat_sd
    if abs(c - t) < 2 * m:
        return False, f'|current - target| = {abs(c - t):g} < 2 m = {2 * m:g}'
    rng = (args.get(ev.call, {}).get(ev.arg) or {}).get('range')
    if isinstance(rng, list) and len(rng) == 2 and not (rng[0] <= w <= rng[1]):
        return False, f'wrong value {w:g} outside {rng}'
    return True, ''


def inject_fault(steps, kind, rng, evidence=None):
    """Cells (code strings) of the plan with one fault and its recovery; the clean plan if the fault cannot be placed.
    Returns (cells, spec). evidence (undo only): {step index: [Evidence, ...]}. Steps without an evidence entry are
    never flipped (T2)."""
    clean = [format_cell(s) for s in steps]
    if kind == 'typo_key':
        # only keys of results assigned in an EARLIER step: the bad cell runs before step i (else NameError)
        before = [{c.assign for s in steps[:i] for c in s if c.assign} for i in range(len(steps))]
        cand = [i for i, s in enumerate(steps) if any(r.var in before[i] for r in _key_refs(s))]
        if cand:
            i = rng.choice(cand)
            r = rng.choice([r for r in _key_refs(steps[i]) if r.var in before[i]])
            bad = f'print({r.var}[{json.dumps(_misspell(r.path[-1]))}])'
            return clean[:i] + [bad] + clean[i:], {'kind': 'typo_key', 'step': i, 'fault_cells': [i]}
    if kind == 'stale':
        cand = []
        for i, s in enumerate(steps[:-1]):
            made = _made_in(s)
            refs = [r for r in _key_refs(steps[i + 1]) if r.var in made]
            if any(c.is_act() for c in s) and refs:
                cand.append((i, refs))
        if cand:
            i, refs = rng.choice(cand)
            r = rng.choice(refs)
            faulty = clean[i] + f'\nx = {r.var}[{json.dumps(_misspell(r.path[-1]))}]'
            return (clean[:i] + [faulty, clean[i + 1], clean[i]] + clean[i + 1:],
                    {'kind': 'stale', 'step': i, 'reads': r.code(), 'fault_cells': [i, i + 1],
                     'expect': {i: 'KeyError, the cell is undone', i + 1: 'refused: no longer current'}})
    if kind == 'undo':
        args = _api_args(_api())
        mvars = {c.assign for s in steps for c in s if c.assign and c.name.startswith('measure.')}
        cand, skipped = [], []
        for i in sorted(evidence or {}):
            for ev in evidence[i]:
                hit = [c for c in steps[i] if c.name == ev.call and c.is_act() and ev.arg in c.kw
                       and _reads_measure(c.kw[ev.arg], mvars)]
                if not hit:
                    skipped.append((i, ev.call, 'the value does not read a measure'))
                    continue
                wrong = _wrong_value(ev.call, hit[0].kw[ev.arg], ev)
                ok, why = (False, 'no doubling wrong value') if wrong is None else _undo_ok(ev, wrong, args)
                if ok:
                    cand.append((i, ev, wrong))
                else:
                    skipped.append((i, ev.call, why))
        if cand:
            i, ev, wrong = rng.choice(cand)
            flipped = [Call(c.name, {k: (wrong if (c.name == ev.call and k == ev.arg) else v) for k, v in c.kw.items()},
                            c.assign, c.splat, c.show) for c in steps[i]]
            own = [c for c in steps[i] if c is ev.measure or (c.name == ev.measure.name and c.assign == ev.measure.assign)]
            # G12: these are the fault cells (fault_cells below), the only cells where a fault constant may stand
            if own:                                   # the step re-measures by itself: its result is the evidence
                after, cells = own[-1].assign, [format_cell(flipped, fault=True)]
            else:
                r = Call('render', dict(ev.render.kw), assign='rf')
                m = Call(ev.measure.name, {**ev.measure.kw, 'image': Ref('rf', 0)}, assign='mf')
                after, cells = 'mf', [format_cell(flipped, fault=True), format_cell([r, m], fault=True)]
            spec = {'kind': 'undo', 'step': i, 'call': ev.call, 'arg': ev.arg, 'wrong_value': wrong.code(),
                    'measure': ev.measure.name, 'key': ev.key, 'target': ev.target.code(),
                    'before': ev.current.code(), 'after': f'{after}[{json.dumps(ev.key)}]',
                    'repeat_sd': ev.repeat_sd, 'margin_sd': MARGIN_SD, 'fault_cells': list(range(i, i + len(cells))),
                    'skipped': skipped,
                    'rule': 'the runner records the server values of target, before and after and the repeat sd next '
                            'to the undo (S59); exporter.check_undos keeps the record only if |after - target| - '
                            '|before - target| > margin_sd x repeat_sd'}
            undo = format_cell([Call('doc.undo', {'cells': Lit(1, 'api default: doc.undo.cells')})])  # trained, G12
            return clean[:i] + cells + [undo] + clean[i:], spec
        return clean, {'kind': 'undo', 'placed': False, 'skipped': skipped}
    return clean, None


def demo_plan(repeat_sd_mm=3.0, repeat_sd_melanin=0.01):
    """The v3.1 demo: one P2 view for compare_shape, P1 for the hair checks; every number has a source. The hair step
    sets the colour the reference shows, and the next step corrects it by the measured difference (a two-way relative
    fix that reads the hair step's own render: the stale fault's placement) and cuts to the reference's length (a
    one-way op: the undo fault overshoots it)."""
    shape = [Call('render', {'views': ['match:ref1'], 'tier': 'P2'}, assign='r0'),
             Call('measure.compare_shape', {'refs': ['ref1'], 'renders': Ref('r0')}, assign='s')]
    fit = [Call('face.fit_measured', splat=Ref('s', 'fit_args'))]
    hair = [Call('hair.grow_style', {'style': 'long_wavy_b'}),
            Call('measure.hair', {'image': 'ref1'}, assign='ht'),
            Call('hair.set_colour', {'melanin': Ref('ht', 'melanin'), 'redness': Ref('ht', 'redness')}),
            Call('render', {'views': ['match:ref1'], 'tier': 'P1'}, assign='r2'),
            Call('measure.hair', {'image': Ref('r2', 0)}, assign='h')]
    fix = [Call('hair.set_colour', {'melanin': Expr('+', Ref('ht', 'melanin'),
                                                    Expr('-', Ref('ht', 'melanin'), Ref('h', 'melanin'))),
                                    'redness': Ref('ht', 'redness')}),
           Call('hair.cut_below', {'below_chin_mm': Ref('ht', 'below_chin_mm')}),
           Call('render', {'views': ['match:ref1'], 'tier': 'P1'}, assign='r3'),
           Call('measure.hair', {'image': Ref('r3', 0)}, assign='h3')]
    plan = [shape, fit, hair, fix]
    # the oracle's own numbers for the two flippable edits (illustrative: hair ends 80 mm below the chin, target 60;
    # rendered melanin 0.70 against the reference's 0.62); the repeat sds come from the runner (S59)
    env = {'ht["below_chin_mm"]': 60.0, 'h["below_chin_mm"]': 80.0, 'ht["melanin"]': 0.62, 'h["melanin"]': 0.70}
    evidence = {3: [Evidence('hair.cut_below', 'below_chin_mm', fix[3], 'below_chin_mm', Ref('ht', 'below_chin_mm'),
                             Ref('h', 'below_chin_mm'), env, repeat_sd_mm),
                    Evidence('hair.set_colour', 'melanin', fix[3], 'melanin', Ref('ht', 'melanin'), Ref('h', 'melanin'),
                             env, repeat_sd_melanin)]}
    return plan, evidence


def _proto_library(root=os.path.join(PRIM, 'proto', 'chargen')):
    """The act calls the prototype's generated library defines (ast only): 'ns.fn' for every def in <ns>.py."""
    out = set()
    for fn in sorted(os.listdir(root)):
        if fn.endswith('.py') and not fn.startswith('_'):
            with open(os.path.join(root, fn), encoding='utf-8') as f:
                tree = ast.parse(f.read())
            out |= {f'{fn[:-3]}.{n.name}' for n in tree.body if isinstance(n, ast.FunctionDef)}
    return out


def proto_selftest(plan):
    """Run the stale-faulted demo on the prototype server (TestSim world, sandboxed kernel) and check that the faulty
    cell is undone, the next step is REFUSED as no longer current, and the recovery cells run. Returns (ok, rows)."""
    sys.path.insert(0, os.path.join(PRIM, 'proto', 'tests'))
    import common                                         # noqa: E402  (sets up proto on sys.path)
    from kernel import Kernel                             # noqa: E402
    lib = _proto_library()
    missing = sorted({c.name for s in plan for c in s if c.is_act() and c.name not in lib})
    plan = [s for s in plan if not any(c.name in missing for c in s)]
    cells, spec = inject_fault(plan, 'stale', random.Random(0))
    if not spec:
        return False, ['no stale placement in the demo plan']
    class Sim(common.TestSim):                            # the tests' world, plus measure.hair's redness key
        def measure(self, name, kw, server):
            r = super().measure(name, kw, server)
            if name == 'measure.hair':
                r = dict(r, value=dict(r['value'], redness=0.32))
            return r

    srv = common.new_server(budget=24, sim=Sim())
    rows, ok = [{'steps_left_out': missing, 'why': 'not in proto/chargen until S43 regenerates it'}], True
    try:
        k = Kernel(srv, timeout=60.0)
        r = k.run('cg.face.start_from()')
        ok &= bool(r['ok'])
        i0 = spec['step']
        masked = spec['fault_cells'] == [i0, i0 + 1]            # v3.2: the refused next step is masked too
        ok &= masked
        rows.append({'fault_cells': spec['fault_cells'], 'masks_faulty_and_refused_cells': masked})
        for j, code in enumerate(cells):
            r = k.run(code)
            text = r.get('text', '')
            if j == i0:
                want = (not r['ok']) and 'undone' in text
            elif j == i0 + 1:
                want = (not r['ok']) and 'no longer current' in text
            else:
                want = bool(r['ok'])
            ok &= want
            rows.append({'cell': j, 'ok': bool(r['ok']), 'as_expected': bool(want), 'text': text[-200:]})
        rows.append({'render_units_charged': srv.n_render if hasattr(srv, 'n_render') else None})
    finally:
        srv.close()
    return ok, rows


if __name__ == '__main__':
    plan, evidence = demo_plan()
    frac, sfrac = 'api default: camera.set_framing.face_frac', 'skill default: light.shot.face_frac'
    over = _wrong_value('hair.cut_below', Ref('ht', 'below_chin_mm'), evidence[3][0])   # holds 'fault: overshoot'
    for bad in ((lambda: Call('face.adjust_nose_width', {'delta_mm': 1.5}).code()), (lambda: Lit(16, 'oracle')),
                (lambda: Lit(0.5, sfrac)),
                # G12: a source in another call, argument or skill, nested, or a fault constant in a clean cell
                (lambda: Call('skin.set_texture', {'index': Lit(0.36, frac)}).code()),
                (lambda: Call('camera.set_framing', {'face_y': Lit(0.36, frac)}).code()),
                (lambda: Call('camera.set_framing', {'face_frac': Expr('+', Lit(0.36, frac), Ref('m', 'k'))}).code()),
                (lambda: Call('camera.set_framing', {'face_frac': Lit(0.36, sfrac)}).code()),
                (lambda: Call('skills.studio_light', {'side': Lit(1.0, 'skill default: light.shot.side')}).code()),
                (lambda: format_cell([Call('hair.cut_below', {'below_chin_mm': over})])),
                # F1: a number in an operator, a name or a Ref path item
                (lambda: format_cell([Call('hair.cut_below', {
                    'below_chin_mm': Expr('+ 12.0 +', Ref('h', 'below_chin_mm'), Ref('h', 'k'))})])),
                (lambda: format_cell([Call('hair.cut_below', {'below_chin_mm': Ref('0.36')})])),
                (lambda: format_cell([Call('hair.grow_style', {'style': Ref('f', 2.7, 0)})]))):
        try:
            bad()
            raise SystemExit('FAIL: an unsourced, unregistered or untied literal (or a number in a name, an operator '
                             'or a Ref path) was accepted')
        except ValueError as ex:
            print('refused:', ex)
    print('registered:', Call('camera.set_framing', {'face_frac': Lit(0.36, frac)}).code(), '|',
          Call('skills.shot', {'face_frac': Lit(0.36, sfrac)}).code(), '|',
          Call('skills.light.shot', {'face_frac': Lit(0.36, sfrac)}).code(), '|',
          format_cell([Call('hair.cut_below', {'below_chin_mm': over})], fault=True), f'| {len(registry())} sources')
    rng = random.Random(0)
    print('demo plan cost (units):', plan_cost(plan))
    for kind in ('none', 'typo_key', 'stale', 'undo'):
        cells, spec = inject_fault(plan, kind, rng, evidence)
        print(f'== {kind}: {len(cells)} cells; cost {cells_cost(cells):g} units (cells, upper bound)'
              + (f'; spec {spec}' if spec else ''))
        for c in cells:
            print(c, '\n--')
    for name, ev_i in (('cut (one-way)', 0), ('melanin (two-way)', 1)):
        cells, spec = inject_fault(plan, 'undo', random.Random(0), {3: [evidence[3][ev_i]]})
        print(f'undo on {name}: placed={spec.get("placed", True)} wrong={spec.get("wrong_value")} '
              f'skipped={spec.get("skipped")}')
    for sd in (1.0, 3.0, 8.0):
        _, ev = demo_plan(repeat_sd_mm=sd)
        _, spec = inject_fault(plan, 'undo', random.Random(0), {3: [ev[3][0]]})
        print(f'cut, repeat sd {sd:g} mm: placed={spec.get("placed", True)} {spec.get("skipped") or ""}')
    if '--proto' in sys.argv:
        ok, rows = proto_selftest(plan)
        for r in rows:
            print('proto', r)
        print('PROTO STALE SELF-TEST', 'PASS' if ok else 'FAIL')
        raise SystemExit(0 if ok else 1)
