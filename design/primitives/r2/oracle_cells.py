"""oracle_r2's cells: cell_formatter's Call, Ref, Expr and Lit, plus the statements a C5 decision needs (package R2h-a,
16 Nov 2026).

Ruling C5 (R2 plan v2): every numeric decision is written as `if <Expr over printed results> > <registered
multiplier> * <printed noise>:` in its own cell, from numbers printed earlier, at the printed precision. The kernel
evaluates it; the oracle never decides from a number the model cannot see. cell_formatter writes calls only, so this
module adds the statements, each with a code() method that cell_formatter's _c() writes as it is:
  K(name)                a registered constant of oracle_tables (C5 multiplier, printed-noise stand-in, gain, unit):
                         the G12 rule for Lit, extended. The name and value are checked when K is made and again
                         when it is written; an unknown name or a changed value is refused (ValueError).
  Abs(x)                 abs(x)
  AngAbs(x)              abs((x + 180.0) % 360.0 - 180.0)   (an angle difference folded to [0, 180]: a light
                                                     azimuth of 179 vs -179 is 2 deg apart, not 358)
  Clip(x, call, arg)     min(hi, max(lo, x))        (lo, hi: api.json's range of that argument, read from api.json
                                                     when the cell is written, as G12 reads api defaults)
  Mod(x, K('unit: ...')) (x % 360.0)
  Str(x)                 str(x)                     (a printed number in a find() query text)
  Word(x, i)             x.split()[i]               (one word of a find() id: a skin id is '<index> <tone>')
  Int(x)                 int(x)
  ArgMin(var)            var.index(min(var))        (the best of the top 3, PLAN_r2_v2 2(f) / D7's look rule)
  At(base, *path)        base[...]...               (a path item may be an ArgMin)
  Assign(var, value)     var = value
  If(lhs, rhs, body)     if lhs > rhs:\n    <body>  (C5's form only: lhs = Abs(...), rhs = Expr('*', K('k: ...'),
                                                     <a printed noise Ref or K('noise: ...')>), body = Calls)
  Print(var)             print(var)
  PrintLen(var, label)   print("<label>", len(var))     (a listing's length, read back by the policy)
  Try(call)              try:\n    v = cg.measure.<m>(...)\n    print(v)\nexcept cg.ChargenError:\n    v = None\n
                         print("not_measured", "v")  (R2h-real, 21 Nov: a measure that may refuse an image, e.g. the
                         real measure.light on a weak or back-lit face. The refusal is caught in the cell, so the cell
                         commits; the policy reads the `not_measured v` line and writes no later statement that reads
                         v. Only one assigning measure Call may stand in a Try.)
  NoReading()            float("inf")               (the place of a trial without a reading in an ArgMin list: it
                                                     never wins against a number)
A step is a list of these and Calls; format_step() writes it as one cell. As cell_formatter.format_cell does, every
measure result a Call assigns is printed after the calls and every render marked show=True is shown; a find() or
doc.get() result is printed too (what the next cell reads). c5_problems() checks a plan (review SHOULD 3, 11:38):
every statement (each Call, top level or in an If body, each Assign, each If test) reads only names visible at that
point of its cell: printed in an EARLIER cell (and not reassigned since), derived by an Assign from visible names
only, or a render's image handle. A name a Call or Assign reassigns leaves `visible` for the rest of that cell (a
re-measure is not printed until the cell ends). An assigning Call must print its result (measure, find, doc.get) or
be a render (a handle); an If body assigns nothing. given_problems() refuses Given (a task-stated number) in a full
plan. Claude-written TOOLING: it writes no text but code (no comments, no prose).
"""
from . import oracle_tables as TB
from .plans import CF, Call, Ref, Expr, Lit, Given

_c = CF._c


class K:
    """A registered oracle constant (oracle_tables.CONSTANTS)."""

    def __init__(self, name):
        if TB.kind_of(name) is None or name not in TB.CONSTANTS:
            raise ValueError(f'oracle constant {name!r} is not registered in oracle_tables')
        v = TB.CONSTANTS[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
            raise ValueError(f'oracle constant {name!r} = {v!r} is not a number')
        self.name, self.v = name, float(v)

    @property
    def kind(self):
        return TB.kind_of(self.name)

    def code(self):
        if self.name not in TB.CONSTANTS or float(TB.CONSTANTS[self.name]) != self.v:
            raise ValueError(f'oracle constant {self.name!r} changed after it was made')
        return repr(self.v)


class Abs:
    def __init__(self, x):
        self.x = x

    def code(self):
        inner = _c(self.x)
        if isinstance(self.x, Expr):           # Expr writes its own parentheses
            inner = inner[1:-1]
        return f'abs({inner})'


class AngAbs(Abs):
    """|x| folded onto a circle: abs((x + half turn) % turn - half turn), in [0, 180] deg."""

    def code(self):
        half, turn = K('unit: degrees per half turn'), K('unit: degrees per turn')
        return f'abs(({_c(self.x)} + {half.code()}) % {turn.code()} - {half.code()})'


def api_range(call, arg):
    """api.json's numeric [lo, hi] range of call's argument arg (ValueError if it has none)."""
    a = CF._api_args(CF._api()).get(call, {}).get(arg)
    r = (a or {}).get('range')
    if not (isinstance(r, list) and len(r) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                         for x in r) and r[0] < r[1]):
        raise ValueError(f'{call}.{arg} has no numeric range in api.json')
    return float(r[0]), float(r[1])


def api_enum(call, arg):
    """api.json's enum values of call's argument arg, in api.json's order (ValueError if it has none)."""
    a = CF._api_args(CF._api()).get(call, {}).get(arg) or {}
    vals = a.get('range') if a.get('type') == 'enum' else None
    if not (isinstance(vals, list) and vals and all(isinstance(x, str) for x in vals)):
        raise ValueError(f'{call}.{arg} has no enum in api.json')
    return list(vals)


class Clip:
    """x bounded to api.json's documented range of the argument it fills (no decision: the range is in the docs the
    model reads; a value outside it is refused by the server and would fail the cell)."""

    def __init__(self, x, call, arg):
        api_range(call, arg)
        self.x, self.call, self.arg = x, call, arg

    def code(self):
        lo, hi = api_range(self.call, self.arg)
        return f'min({hi!r}, max({lo!r}, {_c(self.x)}))'


class Mod:
    def __init__(self, x, m):
        if not isinstance(m, K) or m.kind != 'unit':
            raise ValueError('Mod takes a registered unit constant, K("unit: ...")')
        self.x, self.m = x, m

    def code(self):
        return f'({_c(self.x)} % {self.m.code()})'


class Str:
    def __init__(self, x):
        self.x = x

    def code(self):
        return f'str({_c(self.x)})'


class Word:
    def __init__(self, x, i):
        if not isinstance(i, int) or isinstance(i, bool):
            raise ValueError('Word takes an int position')
        self.x, self.i = x, i

    def code(self):
        return f'{_c(self.x)}.split()[{self.i}]'


class Int:
    def __init__(self, x):
        self.x = x

    def code(self):
        return f'int({_c(self.x)})'


class ArgMin:
    def __init__(self, var):
        self.var = var

    def code(self):
        CF._check_name(self.var, 'an ArgMin variable')
        return f'{self.var}.index(min({self.var}))'


class At:
    def __init__(self, base, *path):
        self.base, self.path = base, path

    def code(self):
        s = _c(self.base) if not isinstance(self.base, str) else self.base
        if isinstance(self.base, str):
            CF._check_name(self.base, 'an At base')
        for p in self.path:
            if isinstance(p, ArgMin):
                s += f'[{p.code()}]'
            elif isinstance(p, int) and not isinstance(p, bool):
                s += f'[{int(p)}]'
            elif isinstance(p, str):
                s += f'[{_c(p)}]'
            else:
                raise ValueError(f'an At path item is an int, a str key or an ArgMin, not {p!r}')
        return s


class Assign:
    def __init__(self, var, value):
        self.var, self.value = var, value

    def code(self):
        CF._check_name(self.var, 'an Assign target')
        return f'{self.var} = {_c(self.value)}'


class Print:
    def __init__(self, var):
        self.var = var

    def code(self):
        CF._check_name(self.var, 'a printed variable')
        return f'print({self.var})'


class PrintLen:
    def __init__(self, var, label):
        if not (isinstance(label, str) and label.isidentifier()):
            raise ValueError('a PrintLen label is one plain word')
        self.var, self.label = var, label

    def code(self):
        CF._check_name(self.var, 'a measured listing')
        return f'print({self.label!r}, len({self.var}))'


NOT_MEASURED = 'not_measured'          # the word a Try prints, with the variable's name, when its measure refuses


class Try:
    """One assigning measure Call whose refusal is caught in the cell (the module note)."""

    def __init__(self, call, why=False):
        if not (isinstance(call, Call) and call.assign and call.name.startswith('measure.') and call.splat is None):
            raise ValueError('a Try holds one measure Call that assigns its result')
        self.call, self.why = call, bool(why)

    def code(self):
        v = self.call.assign
        CF._check_name(v, 'a Try target')
        if self.why:                  # Round A: the refusal's own words on the next line (the reason
            #                           decides the next move: another photo, or no such compare any more)
            return '\n'.join(['try:', '    ' + self.call.code(), f'    print({v})', 'except cg.ChargenError as e:',
                              f'    {v} = None', f'    print({NOT_MEASURED!r}, {v!r})', '    print(e)'])
        return '\n'.join(['try:', '    ' + self.call.code(), f'    print({v})', 'except cg.ChargenError:',
                          f'    {v} = None', f'    print({NOT_MEASURED!r}, {v!r})'])


class NoReading:
    """float("inf"): a trial without a reading in an ArgMin list."""

    def code(self):
        return 'float("inf")'


class If:
    """C5's form: `if Abs(<difference>) > K('k: ...') * <noise>:` with Calls in the body."""

    def __init__(self, lhs, rhs, body):
        if not isinstance(lhs, Abs):
            raise ValueError('a C5 decision compares abs(<difference of printed results>)')
        if not (isinstance(rhs, Expr) and rhs.op == '*' and isinstance(rhs.a, K) and rhs.a.kind == 'k'):
            raise ValueError("a C5 decision's threshold is K('k: ...') * <printed noise>")
        noise = rhs.b
        if not (isinstance(noise, Ref) or (isinstance(noise, K) and noise.kind == 'noise')):
            raise ValueError("a C5 decision's noise is a printed result (Ref) or a registered K('noise: ...')")
        if not body or not all(isinstance(c, Call) for c in body):
            raise ValueError('a C5 decision acts through one or more Calls')
        self.lhs, self.rhs, self.body = lhs, rhs, list(body)

    def code(self):
        lines = [f'if {self.lhs.code()} > {_c(self.rhs)}:']
        lines += ['    ' + c.code() for c in self.body]
        return '\n'.join(lines)


STATEMENTS = (Call, Assign, If, Print, PrintLen, Try)
PRINTED_CALLS = ('find', 'doc.get')        # besides every measure.*: results format_step prints


def prints_result(c):
    """True if format_step prints what this Call assigns (a measure, find or doc.get result)."""
    return isinstance(c, Call) and bool(c.assign) and (c.name.startswith('measure.') or c.name in PRINTED_CALLS)


def format_step(step):
    """One cell: each statement's code, then (as cell_formatter.format_cell) a print of every measure, find or doc.get
    result a top-level Call assigns and a show of every render marked show=True. A Try prints its own result."""
    for s in step:
        if not isinstance(s, STATEMENTS):
            raise ValueError(f'a step holds Call, Assign, If, Print, PrintLen and Try, not {type(s).__name__}')
    lines = [s.code() for s in step]
    for c in step:
        if prints_result(c):
            lines.append(f'print({c.assign})')
        if isinstance(c, Call) and c.assign and c.name == 'render' and c.show:
            lines.append(f'cg.show(*{c.assign})')
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------ plan analysis
def calls_of(step):
    """Every Call of a step, those inside If bodies included, in order."""
    out = []
    for s in step:
        if isinstance(s, Call):
            out.append(s)
        elif isinstance(s, If):
            out += s.body
        elif isinstance(s, Try):
            out.append(s.call)
    return out


def reads(x):
    """The variables a value reads."""
    if isinstance(x, Ref):
        return {x.var}
    if isinstance(x, Expr):
        return reads(x.a) | reads(x.b)
    if isinstance(x, (Abs, Str, Clip, Word, Int)):
        return reads(x.x)
    if isinstance(x, Mod):
        return reads(x.x)
    if isinstance(x, ArgMin):
        return {x.var}
    if isinstance(x, At):
        out = {x.base} if isinstance(x.base, str) else reads(x.base)
        for p in x.path:
            out |= reads(p)
        return out
    if isinstance(x, (list, tuple)):
        out = set()
        for y in x:
            out |= reads(y)
        return out
    if isinstance(x, Call):
        out = set()
        for v in x.kw.values():
            out |= reads(v)
        return out | (reads(x.splat) if x.splat is not None else set())
    if isinstance(x, Assign):
        return reads(x.value)
    if isinstance(x, Try):
        return reads(x.call)
    if isinstance(x, (Print, PrintLen)):
        return {x.var}
    if isinstance(x, If):
        out = reads(x.lhs) | reads(x.rhs)
        for c in x.body:
            out |= reads(c)
        return out
    return set()


def printed(step):
    """Variables whose values a step prints (measure, find and doc.get results, Print)."""
    out = set()
    for s in step:
        if prints_result(s):
            out.add(s.assign)
        elif isinstance(s, Try):
            out.add(s.call.assign)
        elif isinstance(s, Print):
            out.add(s.var)
    return out


def assigned(step):
    out = set()
    for s in step:
        if isinstance(s, Call) and s.assign:
            out.add(s.assign)
        elif isinstance(s, Assign):
            out.add(s.var)
        elif isinstance(s, Try):
            out.add(s.call.assign)
    return out


def c5_problems(plan):
    """C5 on a plan (a list of steps; review SHOULD 3): every statement reads only names visible at that point of its
    cell (see the module note). Returns the problems ([] = fine)."""
    out, seen_printed, seen_derived, handles = [], set(), set(), set()
    for i, step in enumerate(plan):
        visible = seen_printed | seen_derived | handles
        derived, step_handles = set(), set()

        def check(what, need):
            bad = sorted(v for v in need if v not in visible)
            if bad:
                out.append(f'step {i}: {what} reads {bad}, not printed in an earlier step')
            return not bad

        def rebind(var, ok_derived=False, handle=False):
            visible.discard(var)
            derived.discard(var)
            step_handles.discard(var)
            if ok_derived:
                derived.add(var)
                visible.add(var)
            if handle:
                step_handles.add(var)
                visible.add(var)
        for s in step:
            if isinstance(s, Call):
                check(s.name, reads(s))
                if s.assign:
                    if s.name != 'render' and not prints_result(s):
                        out.append(f'step {i}: {s.name} assigns {s.assign!r} without printing it')
                    rebind(s.assign, handle=s.name == 'render')
            elif isinstance(s, Try):
                check(s.call.name, reads(s))
                rebind(s.call.assign)              # printed in this cell: visible from the next one
            elif isinstance(s, Assign):
                rebind(s.var, ok_derived=check(f'the Assign of {s.var!r}', reads(s.value)))
            elif isinstance(s, If):
                check('a C5 decision', reads(s))
                for c in s.body:
                    if c.assign:
                        out.append(f'step {i}: an If body assigns {c.assign!r}')
            elif isinstance(s, (Print, PrintLen)):
                pass                   # a print shows a value; it decides nothing
        made = assigned(step)
        seen_printed = (seen_printed - made) | printed(step)
        seen_derived = (seen_derived - made) | derived
        handles = (handles - made) | step_handles
    return out


def given_problems(plan):
    """Given (a task-stated number) has no place in a full plan: every number there is printed, derived from prints,
    a registered constant (K) or an api default (Lit) (review SHOULD 3)."""
    out = []

    def walk(x, i):
        if isinstance(x, Given):
            out.append(f'step {i}: a Given value ({x.v!r}) in a full plan')
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y, i)
        elif isinstance(x, Call):
            walk(list(x.kw.values()), i)
        elif isinstance(x, Expr):
            walk([x.a, x.b], i)
        elif isinstance(x, (Abs, Str, Clip, Word, Int, Mod)):
            walk(x.x, i)
        elif isinstance(x, At):
            walk([x.base] + list(x.path), i)
        elif isinstance(x, Assign):
            walk(x.value, i)
        elif isinstance(x, Try):
            walk(x.call, i)
        elif isinstance(x, If):
            walk([x.lhs, x.rhs] + list(x.body), i)
    for i, step in enumerate(plan):
        walk(list(step), i)
    return out


__all__ = ['K', 'Abs', 'AngAbs', 'Clip', 'api_range', 'api_enum', 'Mod', 'Str', 'Word', 'Int', 'ArgMin', 'At',
           'Assign', 'Print', 'PrintLen', 'If', 'Try', 'NoReading', 'NOT_MEASURED', 'Call', 'Ref', 'Expr', 'Lit', 'Given', 'prints_result',
           'format_step', 'calls_of', 'reads', 'printed', 'assigned', 'c5_problems', 'given_problems']
