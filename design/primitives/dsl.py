"""The character document (one slot per parameter, canonical order, exact values) that submit rebuilds from, and the
value checks (clamp-and-report, nearest names) the prototype scene server uses (SPEC D2, D9): proto/server.py imports
Document, check_value, nearest, dsl_text and xml_text from here.

Since the CodeAct revision (SPEC D1) the agent runs real Python in an isolated container, so the AST
whitelist and interpreter below (Lang.check / Lang.run, from the first draft's restricted run(code)) are NO LONGER the
sandbox. They stay for two uses: linting a canonical character file (literal calls only) and the restricted-code arm
of E7 if it is ever needed. Pure Python, no Blender, no I/O besides reading api.json (and skills.md if asked).
"""
import ast
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_NODES, MAX_STATIC_CALLS, MAX_EXPANDED_CALLS, MAX_LOOP = 2000, 64, 256, 16
BUILTINS = ('range', 'len', 'min', 'max', 'abs', 'round', 'print')
STMT = (ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.For, ast.If, ast.Pass)
EXPR = (ast.Compare, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Call, ast.keyword, ast.Constant, ast.List, ast.Tuple,
        ast.Dict, ast.Name, ast.Load, ast.Store, ast.Subscript, ast.Attribute, ast.Add, ast.Sub, ast.Mult, ast.Div,
        ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In,
        ast.NotIn)
SKILL_ONLY = (ast.FunctionDef, ast.arguments, ast.arg, ast.Return)
# D2 canonical hair order = E3's grower order (e3_hair/e3grow.py docstring): style -> roots (hairline, density)
# -> flow (part, comb) -> length -> grow (root lift: set_lift, set_lift_gain) -> curl (wave, curl) -> clump -> frizz
# -> cut (cut_below, fringe) -> Blender steps (drape; flyaways, baby hairs) -> colour (+ scalp shade, fibre)
HAIR_ORDER = ['remove', 'grow_style', 'grow_coily', 'grow_twists', 'grow_braids', 'move_hairline', 'set_hairline_edge',
              'thin', 'set_density', 'part', 'comb', 'set_length', 'set_lift', 'set_lift_gain', 'set_wave', 'set_curl',
              'clump', 'frizz', 'cut_below', 'set_fringe', 'drape', 'add_flyaways', 'add_baby_hairs', 'set_colour',
              'set_scalp_shade', 'set_fibre_radius']
CHAR_NS = ['face', 'skin', 'eyes', 'hair', 'brows', 'lashes', 'beard', 'makeup', 'top']
SHOT_NS = ['env', 'camera', 'expr']
SELECTORS = ('region', 'part', 'product')


class DSLError(Exception):
    pass


class Lang:
    def __init__(self, api_path=os.path.join(HERE, 'api.json'), skills_md=None):
        api = json.load(open(api_path))
        self.api = api
        self.prims = {p['name']: {a['name']: a for a in p['args']} for p in api['primitives']}
        self.prim_order = {p['name']: i for i, p in enumerate(api['primitives'])}
        self.meas = {m['name']: {a['name']: a for a in m['args']} for m in api['measures']}
        self.state = {s['name']: {a['name']: a for a in s['args']} for s in api['state']}
        self.gen_only = {g['name'] for g in api['generator_only']}
        self.namespaces = {n.split('.')[0] for n in self.prims} | {'measure', 'doc', 'skill', 'render'}
        self.skills, self.skill_src = {}, {}
        if skills_md and os.path.exists(skills_md):
            for name, src in skill_blocks(open(skills_md).read()):
                self.add_skill(src)

    # ------------------------------------------------------------------------------------------------ checking
    def known(self, name):
        return name in self.prims or name in self.meas or name in self.state or name == 'render.view'

    def args_of(self, name):
        return self.prims.get(name) or self.meas.get(name) or self.state.get(name) or {}

    def check(self, code, skill=False):
        """Static D9 check. Returns the parsed tree; raises DSLError with line and fix."""
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            raise DSLError(f'line {e.lineno}: syntax error: {e.msg}')
        nodes = list(ast.walk(tree))
        if len(nodes) > MAX_NODES:
            raise DSLError(f'{len(nodes)} syntax nodes (max {MAX_NODES}): split the program')
        allowed = STMT + EXPR + (SKILL_ONLY if skill else ())
        if skill:
            if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
                raise DSLError('a skill is exactly one def')
            fn = tree.body[0]
            if fn.decorator_list or fn.args.vararg or fn.args.kwarg or fn.args.posonlyargs or fn.args.kwonlyargs:
                raise DSLError(f'line {fn.lineno}: plain parameters with defaults only')
            for d in fn.args.defaults:
                if not (isinstance(d, (ast.Constant, ast.List)) or
                        (isinstance(d, ast.UnaryOp) and isinstance(d.operand, ast.Constant))):
                    raise DSLError(f'line {fn.lineno}: defaults must be literals')
            if len(fn.args.defaults) != len(fn.args.args):
                raise DSLError(f'line {fn.lineno}: every parameter needs a default')
        n_calls = 0
        for n in nodes:
            ln = getattr(n, 'lineno', '?')
            if not isinstance(n, allowed):
                hint = ' (def only in save_skill)' if isinstance(n, ast.FunctionDef) else ''
                raise DSLError(f'line {ln}: {type(n).__name__} is not allowed{hint}')
            if isinstance(n, ast.FunctionDef) and n is not tree.body[0]:
                raise DSLError(f'line {ln}: nested def is not allowed')
            if isinstance(n, ast.Name) and n.id.startswith('_'):
                raise DSLError(f'line {ln}: names starting with _ are not allowed')
            if isinstance(n, ast.Attribute):
                if not (isinstance(n.value, ast.Name) and n.value.id in self.namespaces) or n.attr.startswith('_'):
                    raise DSLError(f'line {ln}: attribute access is only ns.call(...)')
            if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice):
                raise DSLError(f'line {ln}: slices are not allowed; index with one number')
            if isinstance(n, ast.Call):
                n_calls += 1
                f = n.func
                if isinstance(f, ast.Attribute):
                    name = f'{f.value.id}.{f.attr}'
                    if n.args:
                        raise DSLError(f'line {ln}: {name} takes keyword arguments only')
                    if f.value.id == 'skill':
                        if f.attr not in self.skills:
                            raise DSLError(f'line {ln}: no skill {f.attr}; docs("skills") lists them')
                        params = self.skill_params(f.attr)
                        for k in n.keywords:
                            if k.arg not in params:
                                raise DSLError(f'line {ln}: skill.{f.attr} has no parameter {k.arg}; it takes '
                                               f'{", ".join(params)}')
                    elif name in self.gen_only:
                        raise DSLError(f'line {ln}: {name} is not available to the agent')
                    elif not self.known(name):
                        raise DSLError(f'line {ln}: no call {name}{nearest(name, self.all_names())}')
                    else:
                        A = self.args_of(name)
                        for k in n.keywords:
                            if k.arg is None:
                                raise DSLError(f'line {ln}: ** is not allowed')
                            if k.arg not in A:
                                raise DSLError(f'line {ln}: {name} has no argument {k.arg}; it takes {", ".join(A)}')
                elif isinstance(f, ast.Name):
                    if f.id not in BUILTINS:
                        raise DSLError(f'line {ln}: {f.id}() is not allowed')
                else:
                    raise DSLError(f'line {ln}: only ns.call(...) or {", ".join(BUILTINS)}')
            if isinstance(n, ast.For):
                it = n.iter
                ok = isinstance(it, (ast.List, ast.Tuple)) and len(it.elts) <= MAX_LOOP
                ok = ok or (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == 'range' and
                            all(isinstance(a, ast.Constant) and isinstance(a.value, int) for a in it.args) and
                            len(range(*[a.value for a in it.args])) <= MAX_LOOP)
                if not ok:
                    raise DSLError(f'line {ln}: for runs over a list literal or range(n) with at most {MAX_LOOP} items')
                if n.orelse:
                    raise DSLError(f'line {ln}: for ... else is not allowed')
        if not skill and n_calls > MAX_STATIC_CALLS:
            raise DSLError(f'{n_calls} calls written (max {MAX_STATIC_CALLS}): use a loop or a skill')
        return tree

    def all_names(self):
        return list(self.prims) + list(self.meas) + list(self.state)

    def add_skill(self, src):
        tree = self.check(src, skill=True)
        fn = tree.body[0]
        self.skills[fn.name] = fn
        self.skill_src[fn.name] = src
        return fn.name

    def skill_params(self, name):
        fn = self.skills[name]
        return [a.arg for a in fn.args.args]

    # ------------------------------------------------------------------------------------------------ running
    def run(self, code, measure_stub=None):
        """Check, then interpret. Returns (records, prints, notes). records: dicts {name, kwargs, via, clamped}.
        Atomic: on any error nothing is returned (DSLError)."""
        tree = self.check(code)
        st = {'records': [], 'prints': [], 'notes': [], 'measure_stub': measure_stub or (lambda n, kw: f'<{n}>')}
        self._block(tree.body, {}, st, via=None)
        return st['records'], st['prints'], st['notes']

    def _block(self, body, env, st, via):
        for s in body:
            r = self._stmt(s, env, st, via)
            if r is not None:
                return r
        return None

    def _stmt(self, s, env, st, via):
        if isinstance(s, ast.Expr):
            self._ev(s.value, env, st, via)
        elif isinstance(s, ast.Assign):
            v = self._ev(s.value, env, st, via)
            for t in s.targets:
                self._assign(t, v, env)
        elif isinstance(s, ast.AugAssign):
            cur = self._ev(ast.Name(id=s.target.id, ctx=ast.Load()), env, st, via)
            env[s.target.id] = binop(s.op, cur, self._ev(s.value, env, st, via))
        elif isinstance(s, ast.If):
            if self._ev(s.test, env, st, via):
                return self._block(s.body, env, st, via)
            return self._block(s.orelse, env, st, via)
        elif isinstance(s, ast.For):
            seq = self._ev(s.iter, env, st, via)
            for x in list(seq)[:MAX_LOOP]:
                self._assign(s.target, x, env)
                r = self._block(s.body, env, st, via)
                if r is not None:
                    return r
        elif isinstance(s, ast.Return):
            return ('return', self._ev(s.value, env, st, via) if s.value is not None else None)
        elif isinstance(s, ast.Pass):
            pass
        else:
            raise DSLError(f'line {s.lineno}: {type(s).__name__} not allowed')
        return None

    def _assign(self, t, v, env):
        if isinstance(t, ast.Name):
            env[t.id] = v
        elif isinstance(t, (ast.Tuple, ast.List)):
            v = list(v)
            if len(v) != len(t.elts):
                raise DSLError(f'line {t.lineno}: cannot unpack {len(v)} values into {len(t.elts)} names')
            for e, x in zip(t.elts, v):
                self._assign(e, x, env)
        else:
            raise DSLError(f'line {t.lineno}: assign to a name only')

    def _ev(self, e, env, st, via):
        if isinstance(e, ast.Constant):
            return e.value
        if isinstance(e, ast.Name):
            if e.id in env:
                return env[e.id]
            if e.id in ('True', 'False', 'None'):
                return {'True': True, 'False': False, 'None': None}[e.id]
            raise DSLError(f'line {e.lineno}: {e.id} is not defined')
        if isinstance(e, (ast.List, ast.Tuple)):
            return [self._ev(x, env, st, via) for x in e.elts]
        if isinstance(e, ast.Dict):
            return {self._ev(k, env, st, via): self._ev(v, env, st, via) for k, v in zip(e.keys, e.values)}
        if isinstance(e, ast.BinOp):
            return binop(e.op, self._ev(e.left, env, st, via), self._ev(e.right, env, st, via))
        if isinstance(e, ast.UnaryOp):
            v = self._ev(e.operand, env, st, via)
            return -v if isinstance(e.op, ast.USub) else (+v if isinstance(e.op, ast.UAdd) else (not v))
        if isinstance(e, ast.BoolOp):
            if isinstance(e.op, ast.And):
                v = True
                for x in e.values:
                    v = self._ev(x, env, st, via)
                    if not v:
                        return v
                return v
            v = False
            for x in e.values:
                v = self._ev(x, env, st, via)
                if v:
                    return v
            return v
        if isinstance(e, ast.Compare):
            left = self._ev(e.left, env, st, via)
            for op, rc in zip(e.ops, e.comparators):
                right = self._ev(rc, env, st, via)
                ok = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
                      ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
                      ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}[type(op)](left, right)
                if not ok:
                    return False
                left = right
            return True
        if isinstance(e, ast.Subscript):
            v = self._ev(e.value, env, st, via)
            i = self._ev(e.slice, env, st, via)
            try:
                return v[i]
            except (IndexError, KeyError, TypeError):
                raise DSLError(f'line {e.lineno}: index {i!r} not found')
        if isinstance(e, ast.Call):
            return self._call(e, env, st, via)
        raise DSLError(f'line {getattr(e, "lineno", "?")}: {type(e).__name__} not allowed')

    def _call(self, e, env, st, via):
        f = e.func
        if isinstance(f, ast.Name):
            a = [self._ev(x, env, st, via) for x in e.args]
            if f.id == 'print':
                st['prints'].append(' '.join(str(x) for x in a))
                return None
            if f.id == 'range':
                return list(range(*[int(x) for x in a]))
            if f.id == 'round':
                return round(*a)
            return {'len': len, 'min': min, 'max': max, 'abs': abs}[f.id](*a)
        name = f'{f.value.id}.{f.attr}'
        kw = {k.arg: self._ev(k.value, env, st, via) for k in e.keywords}
        if f.value.id == 'skill':
            fn = self.skills[f.attr]
            params = [a.arg for a in fn.args.args]
            local = {a: self._ev(d, {}, st, via) for a, d in zip(params, fn.args.defaults)}
            local.update(kw)
            r = self._block(fn.body, local, st, via=(via or f'skill.{f.attr}'))
            return r[1] if r else None
        if len(st['records']) >= MAX_EXPANDED_CALLS:
            raise DSLError(f'more than {MAX_EXPANDED_CALLS} primitive calls after skill expansion')
        A = self.args_of(name)
        clamped = []
        for k, v in list(kw.items()):
            v2, msg = check_value(A[k], v, name)
            if msg:
                clamped.append(msg)
            kw[k] = v2
        rec = {'name': name, 'kwargs': kw, 'via': via, 'clamped': clamped}
        st['records'].append(rec)
        if name in self.meas:
            return st['measure_stub'](name, kw)
        if name == 'render.view':
            return f'r{len(st["records"])}'
        return 'ok'


def binop(op, a, b):
    if isinstance(op, ast.Add):
        return a + b
    if isinstance(op, ast.Sub):
        return a - b
    if isinstance(op, ast.Mult):
        return a * b
    if isinstance(op, ast.Div):
        if b == 0:
            raise DSLError('division by zero')
        return a / b
    raise DSLError(f'{type(op).__name__} not allowed')


_MISSING = object()


def _num(v):
    """A number as a float; an integer too large for a float becomes +-inf (and is then clamped). None if v is not a
    number (a bool is not a number)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        return float(v)
    except OverflowError:
        return math.inf if v > 0 else -math.inf          # math.copysign would convert v to float and overflow again


def _member(v, r):
    """The element of r equal to v, of the same kind (True is not 1); _MISSING if none."""
    for x in r:
        if isinstance(x, bool) == isinstance(v, bool) and x == v:
            return x
    return _MISSING


def _short(v, n=80):
    s = repr(v)
    return s if len(s) <= n else s[:n - 3] + '...'


def check_value(a, v, name):
    """Clamp-and-report for numbers; refuse non-numbers and NaN, non-bools for bools, unknown enum values. Returns
    (canonical value, clamp message or '')."""
    r, t = a.get('range'), a.get('type')
    if isinstance(v, str) and v == a.get('default'):
        return v, ''                                  # 'auto' / 'white' style defaults
    if t in ('float', 'int') and isinstance(r, list) and len(r) == 2:
        f = _num(v)
        if f is None or math.isnan(f):
            raise DSLError(f'{name}: {a["name"]} needs a number, got {_short(v)}')
        if f < r[0] or f > r[1]:
            c = min(max(f, r[0]), r[1])
            return (int(round(c)) if t == 'int' else float(c)), f'{a["name"]} {f:g} clamped to {c:g} (range {r[0]:g}..{r[1]:g})'
        return (int(round(f)) if t == 'int' else f), ''     # one canonical type per argument (252 == 252.0)
    if t == 'bool':
        if not isinstance(v, bool):
            raise DSLError(f'{name}: {a["name"]} takes True or False, got {_short(v)}')
        return v, ''
    if t == 'enum' and isinstance(r, list):
        m = _member(v, r)
        if m is _MISSING:
            raise DSLError(f'{name}: {a["name"]}={_short(v)} is not one of {", ".join(map(str, r[:12]))}'
                           f'{nearest(str(v)[:64], [str(x) for x in r])}')
        return m, ''
    if t == 'list[enum]' and isinstance(r, list):
        if not isinstance(v, list) or any(_member(x, r) is _MISSING for x in v):
            raise DSLError(f'{name}: {a["name"]} takes a list of {", ".join(map(str, r))}')
        return [_member(x, r) for x in v], ''
    if t == 'list[float]' and isinstance(r, list) and len(r) == 2:
        fs = [_num(x) for x in v] if isinstance(v, list) else None
        if fs is None or any(f is None or math.isnan(f) for f in fs):
            raise DSLError(f'{name}: {a["name"]} takes a list of numbers')
        out = [min(max(f, r[0]), r[1]) for f in fs]
        return out, (f'{a["name"]} items clamped to {r[0]:g}..{r[1]:g}' if out != fs else '')
    if t in ('enum', 'str'):          # catalogue names (the range is a find() kind; the real server checks membership)
        if not isinstance(v, str):
            raise DSLError(f'{name}: {a["name"]} is a name, got {_short(v)}')
        return v, ''
    if t == 'list[str]':
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise DSLError(f'{name}: {a["name"]} takes a list of names')
        return v, ''
    if t == 'list[float]':
        fs = [_num(x) for x in v] if isinstance(v, list) else None
        if fs is None or any(f is None or not math.isfinite(f) for f in fs):
            raise DSLError(f'{name}: {a["name"]} takes a list of finite numbers')
        return fs, ''
    return v, ''


def nearest(x, names, k=3):
    def d(a, b):
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]
    best = sorted(names, key=lambda n: d(x, n))[:k]
    return f' (nearest: {", ".join(best)})' if best else ''


def skill_blocks(md):
    """(name, source) of every ```python block in skills.md that holds one def (the shipped library)."""
    out = []
    for m in re.finditer(r'```python\n(.*?)```', md, re.S):
        src = m.group(1)
        mm = re.match(r'def (\w+)\(', src)
        if mm:
            out.append((mm.group(1), src))
    return out


# ------------------------------------------------------------------------------------------------ document
class Document:
    """One slot per parameter, the canonical program, and dependents to re-derive (SPEC D2)."""

    def __init__(self, lang):
        self.lang = lang
        self.face_start = None
        self.face_delta = {}
        self.slots = {}           # (name, selector tuple) -> kwargs
        self.seq = 0

    def apply(self, rec):
        name, kw = rec['name'], dict(rec['kwargs'])
        ns, verb = name.split('.', 1)
        if ns in ('measure', 'render', 'doc'):
            return
        if name == 'face.start_from':
            self.face_start, self.face_delta = kw, {}
            self.slots = {k: v for k, v in self.slots.items() if not k[0].startswith('face.')}
            return
        if name.startswith('face.adjust_'):
            self.face_delta[name] = self.face_delta.get(name, 0.0) + float(kw['delta_mm'])   # exact: no rounding
            return
        if verb == 'remove' and ns in ('hair', 'brows', 'beard', 'top'):
            self.slots = {k: v for k, v in self.slots.items() if not k[0].startswith(ns + '.')}
        if name == 'makeup.remove':
            p = kw.get('product', 'all')
            self.slots = {k: v for k, v in self.slots.items()
                          if not (k[0].startswith('makeup.') and (p == 'all' or p in k[0]))}
            return
        if ns == 'hair' and verb.startswith('grow_') or name == 'beard.grow_style':
            keep = ('hair.set_colour',) if ns == 'hair' else ()
            self.slots = {k: v for k, v in self.slots.items() if not (k[0].startswith(ns + '.') and k[0] not in keep)}
        sel = tuple((s, kw[s]) for s in SELECTORS if s in kw)
        if name == 'makeup.set_sculpt':
            sel = (('kind', kw.get('kind')),)
        if name == 'env.add_light':
            self.seq += 1
            sel = (('n', self.seq),)
        key = (name, sel)
        self.slots[key] = dict(self.slots.get(key, {}), **kw)

    def program(self, namespaces=CHAR_NS):
        """The document as calls in canonical order (what submit rebuilds from)."""
        recs = []
        if 'face' in namespaces:
            if self.face_start is not None:
                recs.append(('face.start_from', self.face_start))
            for n in sorted(self.face_delta, key=lambda n: self.lang.prim_order[n]):
                if abs(self.face_delta[n]) > 1e-9:
                    recs.append((n, {'delta_mm': self.face_delta[n]}))

        def order(k):
            ns, verb = k[0].split('.', 1)
            o = HAIR_ORDER.index(verb) if ns == 'hair' else self.lang.prim_order.get(k[0], 999)
            return (namespaces.index(ns), o, str(k[1]))
        for k in sorted([k for k in self.slots if k[0].split('.')[0] in namespaces and k[0].split('.')[0] != 'face'],
                        key=order):
            recs.append((k[0], self.slots[k]))
        for k in sorted([k for k in self.slots if k[0].startswith('face.') and k[0] != 'face.start_from'],
                        key=lambda k: self.lang.prim_order.get(k[0], 999)):
            if 'face' in namespaces:
                recs.append((k[0], self.slots[k]))
        return recs


def dsl_text(records):
    def lit(v):
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, (bool, type(None))):
            return repr(v)                            # Python literals: True / False / None
        if isinstance(v, float):
            return repr(v)                            # exact round trip: the canonical file must replay identically
        if isinstance(v, list):
            return '[' + ', '.join(lit(x) for x in v) + ']'
        return json.dumps(v)
    return '\n'.join(f"{n}({', '.join(f'{k}={lit(v)}' for k, v in kw.items())})" for n, kw in records)


def xml_text(records):
    """The same calls as one LFM3 tool call each (chat_template.jinja render_tool_calls + render_value)."""
    def rv(v):
        if isinstance(v, str):
            return v
        if isinstance(v, bool):
            return 'true' if v else 'false'
        if v is None:
            return 'null'
        if isinstance(v, (list, dict)):
            return json.dumps(v, ensure_ascii=False)
        if isinstance(v, float):
            return repr(v)
        return str(v)
    out = []
    for n, kw in records:
        body = ''.join(f'<parameter={k}>\n{rv(v)}\n</parameter>\n' for k, v in kw.items())
        out.append(f'<tool_call>\n<function={n}>\n{body}</function>\n</tool_call>')
    return '\n\n'.join(out)
