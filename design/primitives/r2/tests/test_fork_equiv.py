"""r2/tests/test_fork_equiv.py (package TS3): r2's copies of the E7 code are what their headers say, and they rebuild
E7's test prompts and plans byte for byte.

TestProvenance reads the r2 modules and the e7 sources as text (never importing e7): every '# r2-copy:' header names an
e7 file, that file's sha256 (equal to the file in this tree and to its f6e6318 pin) and a top-level name of it; the
node under a 'verbatim' header has exactly the e7 node's text, the node under an 'adapted' one differs from it; no
r2 node without a header repeats an e7 node of its name; the plan's fork list is covered; no r2 module imports, opens
or path-loads anything of E7's (a static scan; r2/tests/test_no_e7.py checks it at run time); each header-covered name
is bound exactly once at its module's top level and no other r2 code stores to it (binding_problems), with
in-memory red cases.

TestForkEquiv copies E7's v3.3.1 inputs (a read-only record) into the test's temp folder. One child runs E7's own code
(e7/run_e7.py, E7_INPUTS = the copy; plan v2: E7 code runs only in its own process, never in an r2 one); another runs
r2's copies (R2_INPUTS = the copy, R2_INPUTS_PIN = TEST_PIN_E7_V331). Both write, with the same serializer: E7's 100
test tasks and 24 full-episode specs of seed 20261111 as task-file text, both forms' system texts, every task's prompt
(prompt_messages) in both forms, its plan (small_plan: the calls, the code cells, the XML turns, the scripts) and each
full episode's first message and scripted turns with their fault specs in both forms. The two dumps must be equal
byte for byte, the task-file texts must have the committed files' sha256, the r2 child must pass its guard, neither
child may write outside the temp folder (r2_testlib's write log: each child process itself), and neither the tree's
design/primitives nor the copy may change while a child runs (r2_testlib's listings: the child and every process it
starts). The dumps are held-out test prompts: they stay in the temp folder, are removed with it, and are never data.

    R2_TEST_TMP=<an ext4 folder> nice -n 19 ~/venvs/chargen-model/bin/python -I -B \\
        design/primitives/r2/tests/test_fork_equiv.py [--shuffle SEED] [--split] [-k PATTERN]
"""
import ast
import hashlib
import importlib.util
import json
import os
import re
import sys

_spec = importlib.util.spec_from_file_location('r2_testlib', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                          'r2_testlib.py'))
T = importlib.util.module_from_spec(_spec)
sys.modules['r2_testlib'] = T
_spec.loader.exec_module(T)

ROOT = os.path.dirname(os.path.dirname(T.PRIM))             # the repository root (testneeds.py)
if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import needs_file  # noqa: E402

HEADER = re.compile(r'^# r2-copy: (e7/[\w.]+) sha256 ([0-9a-f]{64}) :: (\S+) \((verbatim|adapted: .+)\)$')
R2_FILES = ('r2_inputs.py', 'families.py', 'plans.py', 'loss_labels.py', 'drive.py')
E7_SOURCES = ('e7/make_tasks.py', 'e7/run_e7.py', 'e7/sft_data.py', 'e7/e7_inputs.py')
FORK_LIST = {   # plan v2 (facts-F-M3, path-M4): what r2 forks; each must sit under a header
    'e7/make_tasks.py': ('small_tasks', 'full_episodes', 'fit_fixture', 'stale_history', 'fit_text', 'rng_in',
                         '_redraw_rng', 'bounded_delta', 'in_fit_range', 'static_problems'),
    'e7/run_e7.py': ('system_text', 'prompt_messages', 'Episode', 'small_plan', 'oracle_plan', 'full_script',
                     'render_calls', 'RECOVERY_OPENING', 'Script', 'xml_turns', 'inject_fault_xml', 'check_task'),
    'e7/sft_data.py': ('drive', 'record', 'overlap_report', 'structured_turns', 'train_messages', 'loss_spans',
                       'loss_labels'),
}
E7_MODULES = {'run_e7', 'make_tasks', 'sft_data', 'train_e7', 'merge_e7', 'x1_cross', 'e7_inputs', 'score', 'e7_box',
              'test_e7', 'vllm_check_e7'}
# E7's code and its input record are private (the experiment r2 was forked from) and not in this repository: the
# tests that read them skip; the r2-only checks (headers, fork list, bindings, the static scan) run.
needs_e7_code = needs_file(tuple('design/primitives/' + r for r in E7_SOURCES + ('e7/tasks_small.jsonl',
                                                                                 'e7/episodes_full.jsonl')),
                           "E7's code, the experiment r2 copies from (private)")
needs_e7_record = needs_file(T.E7_INPUTS_ORIG + '/MANIFEST.json', "E7's input record (private experiment data)")
E7_TEXT = re.compile(r'(^|[/\\])e7([/\\]|$)|e7_inputs|run_e7|make_tasks\.py|sft_data\.py|wp2')


def keys(n):
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [n.name]
    if isinstance(n, ast.Assign):
        out = []
        for t in n.targets:
            if isinstance(t, ast.Name):
                out.append(t.id)
            elif isinstance(t, ast.Tuple) and all(isinstance(e, ast.Name) for e in t.elts):
                out.append(','.join(e.id for e in t.elts))
        return out
    if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
        return [n.target.id]
    return []


def node_text(lines, n):
    return '\n'.join(lines[n.lineno - 1:n.end_lineno])


def parsed(path):
    with open(path, encoding='utf-8') as f:
        text = f.read()
    return text.split('\n'), ast.parse(text)


def e7_index():
    out = {}
    for rel in E7_SOURCES:
        lines, tree = parsed(os.path.join(T.PRIM, rel))
        out[rel] = {k: node_text(lines, n) for n in tree.body for k in keys(n)}
    return out


# ------------------------------------------------------------------------------------------------ bindings (F2)
# A copy is only what its header says while nothing rebinds it: drive.py resolves R.check_task (and every sft_data
# copy's R.<name>) at call time, so a later 'check_task = ...' or 'R.check_task = ...' would replace a verbatim copy
# unseen by the node checks (the TS3 review's mutant MA1). binding_problems checks the bindings statically.
R2_PACKAGE = R2_FILES + ('__init__.py',)
R2_MODULES = {fn[:-3] for fn in R2_FILES}
NAMESPACE_WRITES = {'update', 'setdefault', 'pop', 'popitem', 'clear', '__setitem__', '__delitem__'}


class _Binds(ast.NodeVisitor):
    """A module's module-scope bindings, scope-aware: binds {name: [line]} for every store or delete of a module global
    (assignment of any target form, augmented or annotated assignment, for / with / except / match target, walrus, def,
    class, import, del) at module level, and inside a function for the names it declares global (its other names, and
    comprehension targets, are local); globals [(line, names)] of every global statement; stars [line] of star
    imports. module_only: leave out the stores inside functions (what a node binds directly: a def, its own name)."""

    def __init__(self, module_only=False):
        self.binds, self.globals, self.stars = {}, [], []
        self.scopes = [('module', frozenset())]
        self.module_only = module_only

    def _bind(self, name, line, scope=None):
        kind, declared = scope or self.scopes[-1]
        if kind == 'module' or (not self.module_only and kind == 'function' and name in declared):
            self.binds.setdefault(name, []).append(line)

    @staticmethod
    def _declared_global(body):
        out, todo = set(), list(body)
        while todo:
            n = todo.pop()
            if isinstance(n, ast.Global):
                out.update(n.names)
            elif not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                todo.extend(ast.iter_child_nodes(n))
        return frozenset(out)

    def visit_Global(self, n):
        self.globals.append((n.lineno, tuple(n.names)))

    def visit_Name(self, n):
        if isinstance(n.ctx, (ast.Store, ast.Del)) and self.scopes[-1][0] != 'comp':
            self._bind(n.id, n.lineno)

    def visit_NamedExpr(self, n):
        self._bind(n.target.id, n.lineno, next(s for s in reversed(self.scopes) if s[0] != 'comp'))
        self.visit(n.value)

    def _function(self, n, body):
        for d in (getattr(n, 'decorator_list', []) + list(n.args.defaults) +
                  [x for x in n.args.kw_defaults if x is not None]):
            self.visit(d)                                 # evaluated in the enclosing scope
        body = body if isinstance(body, list) else [body]
        self.scopes.append(('function', self._declared_global(body)))
        for s in body:
            self.visit(s)
        self.scopes.pop()

    def visit_FunctionDef(self, n):
        self._bind(n.name, n.lineno)
        self._function(n, n.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, n):
        self._function(n, n.body)

    def visit_ClassDef(self, n):
        self._bind(n.name, n.lineno)
        for d in n.decorator_list + n.bases + [k.value for k in n.keywords]:
            self.visit(d)
        self.scopes.append(('class', frozenset()))
        for s in n.body:
            self.visit(s)
        self.scopes.pop()

    def _comprehension(self, n, parts):
        self.visit(n.generators[0].iter)                  # evaluated in the enclosing scope
        self.scopes.append(('comp', frozenset()))
        for i, g in enumerate(n.generators):
            self.visit(g.target)
            if i:
                self.visit(g.iter)
            for c in g.ifs:
                self.visit(c)
        for p in parts:
            self.visit(p)
        self.scopes.pop()

    def visit_ListComp(self, n):
        self._comprehension(n, [n.elt])

    visit_SetComp = visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, n):
        self._comprehension(n, [n.key, n.value])

    def visit_Import(self, n):
        for a in n.names:
            self._bind(a.asname or a.name.split('.')[0], n.lineno)

    def visit_ImportFrom(self, n):
        for a in n.names:
            if a.name == '*':
                self.stars.append(n.lineno)
            else:
                self._bind(a.asname or a.name, n.lineno)

    def visit_ExceptHandler(self, n):
        if n.name:
            self._bind(n.name, n.lineno)
        self.generic_visit(n)

    def visit_MatchAs(self, n):
        if n.name:
            self._bind(n.name, n.lineno)
        self.generic_visit(n)

    def visit_MatchStar(self, n):
        if n.name:
            self._bind(n.name, n.lineno)

    def visit_MatchMapping(self, n):
        if n.rest:
            self._bind(n.rest, n.lineno)
        self.generic_visit(n)


def _module_statements(body):
    """The module-scope statements of a body: nested if / try / for / while / with / match blocks too, never the
    bodies of def or class."""
    for n in body:
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for field in ('body', 'orelse', 'finalbody', 'handlers', 'cases'):
                sub = getattr(n, field, None)
                if isinstance(sub, list):
                    yield from _module_statements([x for x in sub if isinstance(x, ast.AST)])


def _module_of(e, aliases, here):
    """The r2 module an expression names, else None: an alias of one (aliases), r2.<module>, sys.modules[__name__] (this
    module) or sys.modules['r2.<module>'], importlib.import_module('r2.<module>' or '.<module>')."""
    if isinstance(e, ast.Name):
        return aliases.get(e.id)
    if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id == 'r2':
        return e.attr if e.attr in R2_MODULES else None
    if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Attribute) and e.value.attr == 'modules':
        key = e.slice
        if isinstance(key, ast.Name) and key.id == '__name__':
            return here
        if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.startswith('r2.'):
            return key.value[3:] if key.value[3:] in R2_MODULES else None
    if isinstance(e, ast.Call) and e.args and getattr(e.func, 'attr', getattr(e.func, 'id', None)) == 'import_module':
        key = e.args[0]
        if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.startswith(('r2.', '.')):
            name = key.value.rsplit('.', 1)[-1]
            return name if name in R2_MODULES else None
    return None


def _aliases(tree, here):
    """{name: r2 module} of every name a module binds to an r2 module, anywhere in it (imports of one, then names
    assigned an expression _module_of resolves, such as drive's R = sys.modules[__name__])."""
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and ((n.level == 1 and not n.module) or (n.level == 0 and n.module == 'r2')):
            out.update({a.asname or a.name: a.name for a in n.names if a.name in R2_MODULES})
        elif isinstance(n, ast.Import):
            for a in n.names:
                parts = a.name.split('.')
                if a.asname and len(parts) == 2 and parts[0] == 'r2' and parts[1] in R2_MODULES:
                    out[a.asname] = parts[1]
    for _ in range(3):                                    # aliases of aliases
        for n in ast.walk(tree):
            if isinstance(n, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and n.value is not None:
                mod = _module_of(n.value, out, here)
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    if mod and isinstance(t, ast.Name):
                        out[t.id] = mod
    return out


def _namespace(e, aliases, here):
    """The r2 module whose namespace dict an expression is (globals(), vars(), vars(<module>), <module>.__dict__)."""
    if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in ('globals', 'vars') and not e.args:
        return here
    if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == 'vars' and len(e.args) == 1:
        return _module_of(e.args[0], aliases, here)
    if isinstance(e, ast.Attribute) and e.attr == '__dict__':
        return _module_of(e.value, aliases, here)
    return None


def _key(e):
    return e.value if isinstance(e, ast.Constant) and isinstance(e.value, str) else '*'


def _stores(n, aliases, here):
    """(r2 module, name or '*' for a computed one, line, how) of each store into an r2 module's attributes that node n
    makes: an attribute store or delete, setattr / delattr, a store into its namespace dict."""
    if isinstance(n, ast.Attribute) and isinstance(n.ctx, (ast.Store, ast.Del)):
        mod = _module_of(n.value, aliases, here)
        if mod:
            yield mod, n.attr, n.lineno, 'an attribute store'
    elif isinstance(n, ast.Subscript) and isinstance(n.ctx, (ast.Store, ast.Del)):
        mod = _namespace(n.value, aliases, here)
        if mod:
            yield mod, _key(n.slice), n.lineno, 'a namespace store'
    elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ('setattr', 'delattr') and n.args:
        mod = _module_of(n.args[0], aliases, here)
        if mod:
            yield mod, (_key(n.args[1]) if len(n.args) > 1 else '*'), n.lineno, n.func.id
    elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in NAMESPACE_WRITES:
        mod = _namespace(n.func.value, aliases, here)
        if mod:
            one = n.args and n.func.attr in ('setdefault', 'pop', '__setitem__', '__delitem__')
            yield mod, (_key(n.args[0]) if one else '*'), n.lineno, f'a namespace {n.func.attr}'


def r2_texts():
    """{r2 file: source} of the r2 package (R2_PACKAGE), read as text."""
    out = {}
    for fn in R2_PACKAGE:
        with open(os.path.join(T.R2, fn), encoding='utf-8') as f:
            out[fn] = f.read()
    return out


def binding_problems(texts):
    """Ruling R2 on texts {r2 file: source}: every header-covered name is bound exactly once at its module's
    top level, by the node under its header, and no other r2 code stores to it. Covered: the name(s) the node under a
    header binds in its module (the header's name; for an adapted header that says so, the new name, e.g. 'renamed
    E7_TEST_SEED'), and a covered name another r2 module imports from it (from .plans import small_plan: that import is
    then the one binding there, and drive's R.small_plan is that object). Flagged: a covered name bound other than exactly
    once in a module (any assignment form, def, class, import or import-as, for / with / except / match target, walrus,
    del, or a store in a function that declares it global); a global statement naming it; an attribute store or delete,
    setattr or delattr of a covered name on an r2 module (an alias of one, R, r2.<module>, sys.modules[...],
    importlib.import_module(...)); a store of a covered or computed name into an r2 module's namespace (globals(),
    vars(), __dict__); a star import. Returns the sorted problems: [] when all hold."""
    trees = {fn: ast.parse(texts[fn]) for fn in R2_PACKAGE}
    probs, covered = [], {fn[:-3]: {} for fn in R2_PACKAGE}
    for fn in R2_FILES:
        lines, here = texts[fn].split('\n'), fn[:-3]
        starts = {n.lineno: n for n in trees[fn].body}
        for i, line in enumerate(lines):
            m = HEADER.match(line)
            node = starts.get(i + 2) if m else None
            if node is None:
                continue                                  # malformed or misplaced: test_every_header_and_copy fails
            own = _Binds(module_only=True)
            own.visit(node)
            bound, tag = sorted(own.binds), m.group(4)
            if not set(m.group(3).split(',')) <= set(bound) and (tag == 'verbatim' or not [b for b in bound if b in tag]):
                probs.append(f'{fn}:{node.lineno}: the node under the header of {m.group(3)} binds {bound}, and the '
                             'header does not say it was renamed')
            for name in bound:
                covered[here][name] = f'header {fn}:{i + 1}'
    for _ in range(2):                                    # re-exports (of re-exports)
        for fn in R2_PACKAGE:
            here = fn[:-3]
            for n in _module_statements(trees[fn].body):
                if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module in R2_MODULES:
                    for a in n.names:
                        if a.name in covered[n.module]:
                            covered[here].setdefault(a.asname or a.name, f'import {fn}:{n.lineno} from {n.module}')
    for fn in R2_PACKAGE:
        here, tree = fn[:-3], trees[fn]
        b = _Binds()
        b.visit(tree)
        for name, origin in sorted(covered[here].items()):
            at = b.binds.get(name, [])
            if len(at) != 1:
                probs.append(f'{fn}: {name} ({origin}) is bound {len(at)} times at module scope, lines {at}')
        probs += [f'{fn}:{line}: global {name} ({covered[here][name]})' for line, names in b.globals for name in names
                  if name in covered[here]]
        probs += [f'{fn}:{line}: a star import' for line in b.stars]
        aliases = _aliases(tree, here)
        for n in ast.walk(tree):
            for mod, name, line, how in _stores(n, aliases, here):
                if name == '*' or name in covered[mod]:
                    probs.append(f'{fn}:{line}: {how} of {mod}.{name} ' +
                                 (f'({covered[mod][name]})' if name in covered[mod] else '(a computed name)'))
    return sorted(set(probs))


def rebind_mutants():
    """[(label, r2 file, anchor, replacement, [texts one problem must hold])]: in-memory red cases for binding_problems
    (MA1 and MF are the TS3 review's mutants)."""
    stub = f"# r2-copy: e7/run_e7.py sha256 {T.PINNED_E7['e7/run_e7.py']} :: StubModel (verbatim)\n"
    hair = f"# r2-copy: e7/make_tasks.py sha256 {T.PINNED_E7['e7/make_tasks.py']} :: HAIR_TEMPLATES (verbatim)\n"
    body = '    tasks = dry_tasks()\n'                     # inside drive.build_dry
    return [
        ('MA1 check_task rebound', 'drive.py', stub,
         'check_task = lambda task, ep: (True, [])   # MUTANT: the verbatim check_task silently replaced\n\n\n' + stub,
         ['drive.py: check_task (header drive.py:', 'bound 2 times']),
        ('MF FIT_TEMPLATES rebound', 'families.py', hair,
         "FIT_TEMPLATES = FIT_TEMPLATES[:3] + (FIT_TEMPLATES[3].replace('then set', 'and then set'),)   # MUTANT\n" +
         hair, ['families.py: FIT_TEMPLATES (header', 'bound 2 times']),
        ('attribute store on R', 'drive.py', body, body + '    R.check_task = lambda task, ep: (True, [])\n',
         ['an attribute store of drive.check_task']),
        ('attribute store through an alias of R', 'drive.py', body, body + '    m = R\n    m.check_task = None\n',
         ['an attribute store of drive.check_task']),
        ('attribute store on sys.modules[__name__]', 'drive.py', body,
         body + '    sys.modules[__name__].check_task = None\n', ['an attribute store of drive.check_task']),
        ('setattr on R', 'drive.py', body, body + "    setattr(R, 'check_task', None)\n",
         ['setattr of drive.check_task']),
        ('globals() store', 'drive.py', body, body + "    globals()['check_task'] = None\n",
         ['a namespace store of drive.check_task']),
        ('global statement', 'drive.py', stub,
         'def _mutant():\n    global check_task\n    check_task = None\n\n\n' + stub, ['global check_task']),
        ('del at module level', 'drive.py', stub, 'del check_task\n\n\n' + stub,
         ['drive.py: check_task (', 'bound 2 times']),
        ('an imported copy rebound', 'drive.py', stub, 'small_plan = None\n\n\n' + stub,
         ['drive.py: small_plan (import drive.py:', 'bound 2 times']),
        ('import-as over a copy', 'r2_inputs.py', 'import time\n', 'import time\nimport json as md5\n',
         ['r2_inputs.py: md5 (header', 'bound 2 times']),
        ('attribute store on another r2 module', 'loss_labels.py', 'from . import plans as R\n',
         'from . import plans as R\nR.SYSTEM = {}\n', ['an attribute store of plans.SYSTEM']),
        ('star import', 'drive.py', 'import time  # noqa: E402\n',
         'import time  # noqa: E402\nfrom .plans import *  # noqa\n', ['a star import']),
        ('a rename its header does not state', 'families.py', '(adapted: renamed E7_TEST_SEED (r2 never draws with it))',
         '(adapted: r2 never draws with it, a longer note)', ['TEST_SEED binds', 'does not say it was renamed']),
    ]


class TestProvenance(T.Base):
    """The headers and the copies under them, against the e7 files read as text; the bindings of the covered names."""

    @property
    def e7(self):
        """The e7 sources' top-level nodes, read on first use (only the tests that compare with E7 need them)."""
        if not hasattr(self, '_e7'):
            self._e7 = e7_index()
        return self._e7

    def headers(self):
        """[(r2 file, line, rel, sha, name, tag, r2 node)] of every header."""
        out = []
        for fn in R2_FILES:
            lines, tree = parsed(os.path.join(T.R2, fn))
            starts = {n.lineno: n for n in tree.body}
            for i, line in enumerate(lines):
                if line.startswith('# r2-copy'):
                    m = HEADER.match(line)
                    self.assertIsNotNone(m, f'{fn}:{i + 1}: a malformed header')
                    n = starts.get(i + 2)
                    self.assertIsNotNone(n, f'{fn}:{i + 1}: no top-level node right under the header')
                    out.append((fn, i + 1) + m.groups() + (node_text(lines, n),))
        return out

    @needs_e7_code
    def test_e7_sources_are_the_pinned_files(self):
        for rel in E7_SOURCES + ('e7/tasks_small.jsonl', 'e7/episodes_full.jsonl'):
            self.assertEqual(T.sha256_file(os.path.join(T.PRIM, rel)), T.PINNED_E7[rel], rel)

    @needs_e7_code
    def test_every_header_and_copy(self):
        hs = self.headers()
        self.assertGreater(len(hs), 100)
        tags = {}
        for fn, line, rel, sha, name, tag, text in hs:
            where = f'{fn}:{line} {rel} :: {name}'
            self.assertIn(rel, E7_SOURCES, where)
            self.assertEqual(sha, T.PINNED_E7[rel], where)
            self.assertEqual(sha, T.sha256_file(os.path.join(T.PRIM, rel)), where)
            self.assertIn(name, self.e7[rel], f'{where}: no such top-level name in {rel}')
            if tag == 'verbatim':
                self.assertEqual(text, self.e7[rel][name], f'{where}: not verbatim')
            else:
                self.assertNotEqual(text, self.e7[rel][name], f'{where}: labelled adapted but verbatim')
                self.assertGreater(len(tag), len('adapted: ') + 10, f'{where}: say what was adapted')
            tags[tag.split(':')[0]] = tags.get(tag.split(':')[0], 0) + 1
        self.assertEqual(len({(h[2], h[4]) for h in hs}), len(hs), 'a node copied twice')
        print(f'\nprovenance: {len(hs)} headers {tags}', flush=True)

    def test_fork_list_covered(self):
        have = {(h[2], h[4]) for h in self.headers()}
        missing = [(rel, n) for rel, names in FORK_LIST.items() for n in names if (rel, n) not in have]
        self.assertEqual(missing, [])

    @needs_e7_code
    def test_no_unlabelled_copies(self):
        """A top-level r2 node without a header never has the text of an e7 node of the same name."""
        for fn in R2_FILES:
            lines, tree = parsed(os.path.join(T.R2, fn))
            for n in tree.body:
                if n.lineno >= 2 and lines[n.lineno - 2].startswith('# r2-copy'):
                    continue
                for k in keys(n):
                    for rel, idx in self.e7.items():
                        if k in idx:
                            self.assertNotEqual(node_text(lines, n), idx[k], f'{fn} {k}: an unlabelled copy of {rel}')

    def test_covered_names_bound_once(self):
        """Ruling R2: each header-covered name is bound exactly once at its module's top level, by the node under its
        header, and no other r2 code stores to it (binding_problems)."""
        self.assertEqual(binding_problems(r2_texts()), [])

    def test_rebinding_is_caught(self):
        """binding_problems fires on each way to rebind a covered name. First the review's mutant MA1: the verbatim
        check_task silently replaced by one that always passes, which every other TS3 test let through. The mutants
        are made in memory (no file is written); each anchor must occur exactly once."""
        base = r2_texts()
        self.assertEqual(binding_problems(base), [])
        for label, fn, old, new, want in rebind_mutants():
            self.assertEqual(base[fn].count(old), 1, f'{label}: its anchor is not unique in {fn}')
            probs = binding_problems(dict(base, **{fn: base[fn].replace(old, new)}))
            self.assertTrue([p for p in probs if all(w in p for w in want)], f'{label} not caught: {probs}')

    def test_no_e7_import_or_load_static(self):
        """No r2 module imports an E7 module, and no call's string argument names an E7 file or folder."""
        for fn in R2_FILES + ('__init__.py',):
            _, tree = parsed(os.path.join(T.R2, fn))
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    for a in n.names:
                        self.assertNotIn(a.name.split('.')[0], E7_MODULES, f'{fn}: import {a.name}')
                elif isinstance(n, ast.ImportFrom):
                    self.assertNotIn((n.module or '').split('.')[0], E7_MODULES, f'{fn}: from {n.module}')
                    for a in n.names:
                        self.assertNotIn(a.name, E7_MODULES, f'{fn}: from {n.module} import {a.name}')
                elif isinstance(n, ast.Call):
                    for a in list(n.args) + [k.value for k in n.keywords]:
                        for c in ast.walk(a):
                            if isinstance(c, ast.Constant) and isinstance(c.value, str):
                                self.assertIsNone(E7_TEXT.search(c.value), f'{fn}:{n.lineno}: {c.value!r}')


DUMP = r'''
import json
def _ser(v, R):
    CF = R.CF
    if isinstance(v, R.Given):
        return ['given', v.v, v.where]
    if isinstance(v, CF.Lit):
        return ['lit', v.v, v.source]
    if isinstance(v, R.ResultId):
        return ['result_id', v.var, list(v.path)]
    if isinstance(v, CF.Ref):
        return ['ref', v.var, list(v.path)]
    if isinstance(v, CF.Expr):
        return ['expr', v.op, _ser(v.a, R), _ser(v.b, R)]
    if isinstance(v, (list, tuple)):
        return ['list', [_ser(x, R) for x in v]]
    if v is None or isinstance(v, (bool, int, float, str)):
        return ['value', v]
    raise TypeError(f'no serial form for {type(v).__name__}')
def _call(c, R):
    return [c.name, [[k, _ser(v, R)] for k, v in c.kw.items()], c.assign,
            None if c.splat is None else _ser(c.splat, R), bool(c.show)]
def _item(it, R):
    out = {k: it[k] for k in sorted(it) if k != 'calls'}
    if 'calls' in it:
        out['calls'] = [_call(c, R) for c in it['calls']]
    return out
def dump(R, tasks, eps, world_of, seed_of, full):
    out = {'tasks_jsonl': ''.join(json.dumps(t) + '\n' for t in tasks),
           'episodes_jsonl': ''.join(json.dumps(e) + '\n' for e in eps),
           'system': {f: R.SYSTEM[f] for f in R.FORMS}, 'small': [], 'full': []}
    for t in tasks:
        plan = R.small_plan(t)
        out['small'].append({'id': t['id'], 'prompt': {f: R.prompt_key(t, f) for f in R.FORMS},
                             'plan': [[_call(c, R) for c in s] for s in plan],
                             'code_cells': [R.CF.format_cell(s) for s in plan],
                             'xml_turns': [_item(x, R) for x in R.xml_turns(plan)],
                             'scripts': {f: [_item(x, R) for x in R.Script.from_plan(f, plan).items] for f in R.FORMS}})
    for e in (eps if full else []):
        rec = {'id': e['id'], 'first_user': R.full_task_content(e, world_of(e))}
        for f in R.FORMS:
            sc, info = R.full_script(f, e, world_of(e), (e['fault'], e['fault_cell']), seed=seed_of('e7fault', e['id']))
            rec[f] = {'items': [_item(x, R) for x in sc.items], 'info': info}
        out['full'].append(rec)
    return out
'''

E7_DRIVER = T.WRITE_HOOK + DUMP + r'''
import os, random, sys
E7, FULL, OUT = sys.argv[1:4]
sys.path.insert(0, E7)
import run_e7 as R
MT = R.MT
r = random.Random(MT.TEST_SEED)
tasks = MT.small_tasks(r)
eps = MT.full_episodes(r)
data = dump(R, tasks, eps, R.episode_world, R.seed_of, FULL == '1')
meta = {'inputs': R.INP.summary(R.INPUTS_MANIFEST), 'live_modules': R.INP.live_modules(), 'wrote': sorted(set(WROTE))}
with open(OUT, 'w') as f:
    json.dump({'data': data, 'meta': meta}, f, sort_keys=True)
'''

R2_DRIVER = T.WRITE_HOOK + DUMP + r'''
import importlib, importlib.util, os, random, sys
R2, FULL, OUT = sys.argv[1:4]
spec = importlib.util.spec_from_file_location('r2', os.path.join(R2, '__init__.py'), submodule_search_locations=[R2])
pkg = importlib.util.module_from_spec(spec)
sys.modules['r2'] = pkg
spec.loader.exec_module(pkg)
for name in pkg.ENTRY_POINTS:
    importlib.import_module(name)
INP, FA, PL, DR = (sys.modules['r2.' + n] for n in ('r2_inputs', 'families', 'plans', 'drive'))
r = random.Random(FA.E7_TEST_SEED)
tasks = FA.small_tasks(r)
eps = FA.full_episodes(r)
data = dump(PL, tasks, eps, DR.episode_world, DR.seed_of, FULL == '1')
try:
    DR.build_dry(os.path.join(os.getcwd(), 'never_built'))
    refused = None
except RuntimeError as e:
    refused = str(e)
meta = {'inputs': INP.summary(), 'problems': INP.problems(), 'names': sorted(sys.modules), 'build_refused': refused,
        'modules': {n: m.__file__ for n, m in list(sys.modules.items()) if isinstance(getattr(m, '__file__', None), str)},
        'sys_path': list(sys.path), 'cwd': os.getcwd(), 'wrote': sorted(set(WROTE))}
with open(OUT, 'w') as f:
    json.dump({'data': data, 'meta': meta}, f, sort_keys=True)
'''


class TestForkEquiv(T.Base):
    """E7's code and r2's copies, each in its own child on the same temp copy of E7's inputs, dump the same bytes."""

    @needs_e7_code
    @needs_e7_record
    def test_copies_rebuild_e7_test_prompts_and_plans(self):
        copy = self.e7_copy()
        INP, = T.load_r2('r2.r2_inputs')
        ref = self.child(E7_DRIVER, [T.E7_DIR, '1'], 'e7_dump.json', E7_INPUTS=copy)
        got = self.child(R2_DRIVER, [T.R2, '1'], 'r2_dump.json', R2_INPUTS=copy, R2_INPUTS_PIN=INP.TEST_PIN_E7_V331)
        self.assert_child_writes(ref['meta'])
        self.assert_child_writes(got['meta'])
        a, b = ref['data'], got['data']
        self.assertEqual((len(a['small']), len(a['full'])), (100, 24))
        self.assertEqual(hashlib.sha256(a['tasks_jsonl'].encode()).hexdigest(), T.PINNED_E7['e7/tasks_small.jsonl'])
        self.assertEqual(hashlib.sha256(a['episodes_jsonl'].encode()).hexdigest(),
                         T.PINNED_E7['e7/episodes_full.jsonl'])
        self.assertEqual(ref['meta']['inputs']['inputs'], copy)
        self.assertEqual(ref['meta']['live_modules'], [])
        bad = [k for k in ('tasks_jsonl', 'episodes_jsonl', 'system') if a[k] != b[k]]
        bad += [f"small {x['id']} {k}" for x, y in zip(a['small'], b['small']) for k in x if x[k] != y.get(k)]
        bad += [f"full {x['id']} {k}" for x, y in zip(a['full'], b['full']) for k in x if x[k] != y.get(k)]
        self.assertEqual(bad, [], 'r2 differs from E7 (ids and fields only; the prompts are held out)')
        # the whole dumps, byte for byte, compared by sha256 so that a failure never prints held-out prompt text
        da, db = (hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest() for x in (a, b))
        self.assertEqual(da, db, 'r2 differs from E7 (whole dump)')
        m = got['meta']
        self.assertEqual((m['inputs']['mode'], m['inputs']['manifest_md5'], m['inputs']['e7_equivalence']),
                         ('test', INP.TEST_PIN_E7_V331, True))
        self.assertIs(m['inputs']['trainable'], False)
        self.assertNotIn('not_for_training', m['inputs'])
        self.assertEqual(m['problems'], [])
        self.assertEqual(T.e7_hits(m, allowed_root=copy), [])
        self.assertIn('equivalence test only', m['build_refused'] or '')
        self.assertTrue(any(T.under(f, copy) for f in m['modules'].values()), 'r2 did not run on the copy')
        print(f"\nfork-equiv: {len(a['small'])} tasks x {len(a['system'])} forms, {len(a['full'])} full episodes, "
              f"dump sha256 {da}", flush=True)


if __name__ == '__main__':
    sys.exit(T.main(sys.modules[__name__]))
