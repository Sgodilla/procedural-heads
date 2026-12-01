"""S41's static check (BUILD_PLAN M2 exit 3; widened after review SHOULD 5). Standard library only.

The measure code never loads a face-ID runtime: no import of insightface or onnxruntime, no harness.compare (it loads
onnxruntime) and no compare.FaceID. The static half flags, by any spelling the AST shows:
  - an import or from-import of those modules, or of a loader or native-code module (runpy, pkgutil, ctypes, imp,
    zipimport, builtins, importlib.util, importlib.machinery, ...);
  - ANY reference (a call, an alias, an attribute, a from-import name, or a string equal to the name, e.g. the
    getattr form) to a loader name: import_module, find_spec, module_from_spec, run_module, resolve_name, __import__
    and the rest of LOADERS; and to exec, eval and compile (re.compile and other module attributes are fine);
  - __builtins__ and builtins; ctypes and its loaders (CDLL, dlopen, ...);
  - any use of sys.meta_path, sys.path_hooks or sys.path_importer_cache other than reading it as a loop's iterable
    (a mutation, an alias, or a call on it);
  - getattr / setattr / delattr with a computed attribute name, or named other than as a direct call (an alias, an
    argument such as functools.reduce(getattr, ...), a default value); operator.attrgetter / methodcaller with a
    computed argument; vars() / globals() / __dict__;
  - starting a process: subprocess, multiprocessing, pty, os.system / popen / fork / spawn* / exec* / posix_spawn
    (a separate process is a route the service's run-time guard cannot see);
  - a string naming onnxruntime, insightface or the buffalo_l model files outside a docstring.
The run-time half is measure.block_face_id() in the service (service.prepare) and service.guard_problem() after
every measure and at close. Exceptions are listed in ALLOW by the file's full path from the repository root, each for
named rules only.

  problems(paths)    ['<relpath>:<line>: <what>'] for every .py file given (directories are walked); [] is clean
"""
import ast
import os
import re

DENY_TOP = ('insightface', 'onnxruntime')
DENY_MODULES = ('harness.compare', 'compare')                # compare.py (harness/) loads onnxruntime
DENY_NAMES = ('FaceID', 'FaceAnalysis')
DENY_STRINGS = ('buffalo_l', 'dl_buffalo', 'w600k_r50', 'det_10g', 'onnxruntime', 'insightface')
# loader and native-code modules: importing them at all is refused (importlib itself is allowed: its loader
# attributes are refused one by one below; importlib.abc is the frozen guard's base class)
LOADER_MODULES = ('runpy', 'pkgutil', 'ctypes', '_ctypes', 'cffi', 'imp', '_imp', 'zipimport', 'builtins',
                  'importlib.util', 'importlib.machinery', 'importlib._bootstrap', 'importlib._bootstrap_external',
                  '_frozen_importlib', '_frozen_importlib_external', 'marshal', 'code', 'codeop')
LOADERS = ('import_module', 'find_spec', 'module_from_spec', 'run_module', 'run_path', 'resolve_name', '__import__',
           'spec_from_file_location', 'spec_from_loader', 'exec_module', 'load_module', 'find_module', 'find_loader',
           'reload', 'load_dynamic', 'load_source', 'load_compiled', 'SourceFileLoader', 'SourcelessFileLoader',
           'ExtensionFileLoader', 'zipimporter', 'iter_modules', 'walk_packages', 'get_loader', 'get_importer',
           'CDLL', 'PyDLL', 'WinDLL', 'LoadLibrary', 'cdll', 'pydll', 'dlopen', 'ctypes', '_ctypes',
           '__builtins__', 'builtins')
CODE_RUNNERS = ('exec', 'eval', 'compile')                   # as builtins; re.compile etc. are module attributes
IMPORT_STATE = ('meta_path', 'path_hooks', 'path_importer_cache')
REFLECT = ('getattr', 'setattr', 'delattr')
GETTERS = ('attrgetter', 'methodcaller')                     # operator's: a computed argument is a computed getattr
PROCESS_MODULES = ('subprocess', 'multiprocessing', 'pty', '_posixsubprocess', 'concurrent.futures.process')
OS_PROCESS = re.compile(r'(system|popen|fork|forkpty|posix_spawnp?|spawn\w*|exec[lv]\w*)$')
REFLECT_ALL = ('vars', 'globals', 'locals', '__dict__', '__getattribute__')
STRING_NAMES = set(LOADERS) | set(CODE_RUNNERS) | set(IMPORT_STATE) | {'__dict__', '__getattribute__'}

# exceptions by full path from the repository root, each for the named rules only
#   computed_import  service.prepare: importlib.import_module(<name>) after block_face_id() is active (the runtime
#                    half), each name's form checked first; only that call form, and only inside the top-level
#                    function prepare() (review round 2, n1)
#   spawn            client.py runs in the authority process and starts the service (subprocess, os.killpg); the
#                    measure process itself never starts one
#   spawn_in_freeze  shape.py (frozen, sha-pinned): only inside its top-level freeze(), the calibration build step
#                    that checks parity in a subprocess on the build machine; no measure code calls freeze()
#                    (m2_static_test: test_no_freeze_call, test_freeze_called_nowhere)
#   guard            measure/__init__.py (frozen): the runtime guard itself names onnxruntime / insightface in
#                    DENY_MODULES and inserts its _Deny finder into sys.meta_path
ALLOW = {
    'scene_server/measure/service.py': ('computed_import',),
    'scene_server/measure/__init__.py': ('guard',),
    'scene_server/measure/client.py': ('spawn',),
    'scene_server/measure/shape.py': ('spawn_in_freeze',),
}
SELF = os.path.abspath(__file__)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(SELF)))


def _process_module(mod):
    return isinstance(mod, str) and any(mod == m or mod.startswith(m + '.') for m in PROCESS_MODULES)


def _module_bad(mod):
    if not isinstance(mod, str) or not mod:
        return None
    top = mod.split('.')[0]
    if top in DENY_TOP:
        return f'import of {mod}'
    if mod in DENY_MODULES or mod.startswith('harness.compare.') or mod.startswith('compare.'):
        return f'import of {mod}'
    if mod in LOADER_MODULES or top in LOADER_MODULES or \
            any(mod.startswith(m + '.') for m in LOADER_MODULES):
        return f'import of the loader module {mod}'
    return None


def _docstrings(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = getattr(node, 'body', None)
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and \
                    isinstance(b[0].value.value, str):
                out.add(id(b[0].value))
    return out


def _loop_iterables(tree):
    """ids of the expressions read as a for loop's or a comprehension's iterable (a read, never a mutation)."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            out.add(id(node.iter))
    return out


def _allowed_computed_calls(tree):
    """ids of the Attribute nodes in importlib.import_module(<x>) calls inside the top-level function prepare() (the
    computed_import exception)."""
    out = set()
    fns = [n for n in getattr(tree, 'body', ()) if isinstance(n, ast.FunctionDef) and n.name == 'prepare']
    for node in (x for fn in fns for x in ast.walk(fn)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                node.func.attr == 'import_module' and isinstance(node.func.value, ast.Name) and \
                node.func.value.id == 'importlib' and len(node.args) == 1 and not node.keywords:
            out.add(id(node.func))
    return out


def source_problems(src, name='<src>', allow=()):
    """Problems of one source text; allow: the ALLOW rule names granted to this file."""
    try:
        tree = ast.parse(src, name)
    except SyntaxError as e:
        return [f'{name}:{e.lineno}: does not parse']
    allow = set(allow)
    docs = _docstrings(tree)
    reads = _loop_iterables(tree)
    computed_ok = _allowed_computed_calls(tree) if 'computed_import' in allow else set()
    guard = 'guard' in allow
    spawn_all = 'spawn' in allow
    in_freeze = {id(x) for n in getattr(tree, 'body', ()) if isinstance(n, ast.FunctionDef) and n.name == 'freeze'
                 for x in ast.walk(n)} if 'spawn_in_freeze' in allow else set()
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    out = []

    def bad(node, what):
        out.append(f'{name}:{getattr(node, "lineno", 0)}: {what}')

    for node in ast.walk(tree):
        spawn = spawn_all or id(node) in in_freeze
        if isinstance(node, ast.Import):
            for a in node.names:
                w = _module_bad(a.name)
                if w:
                    bad(node, w)
                if _process_module(a.name) and not spawn:
                    bad(node, f'import of the process module {a.name}')
                if a.asname in LOADERS or a.asname in CODE_RUNNERS:
                    bad(node, f'an import aliased as {a.asname}')
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            w = _module_bad(mod)
            if w:
                bad(node, w)
            if (_process_module(mod) or (mod == 'concurrent.futures' and
                                         any(a.name == 'ProcessPoolExecutor' for a in node.names))) and not spawn:
                bad(node, f'import from the process module {mod}')
            if mod in ('os', 'posix') and any(OS_PROCESS.match(a.name) for a in node.names) and not spawn:
                bad(node, f'from-import of a process call from {mod}')
            for a in node.names:
                full = f'{mod}.{a.name}' if mod else a.name
                w = _module_bad(full) if mod else _module_bad(a.name)
                if w and not _module_bad(mod):
                    bad(node, w)
                if a.name in DENY_NAMES:
                    bad(node, f'import of {a.name}')
                if a.name in LOADERS or a.name in CODE_RUNNERS or a.name in IMPORT_STATE or a.name == '*':
                    bad(node, f'from-import of {a.name}')
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in REFLECT:
                if len(node.args) < 2 or not (isinstance(node.args[1], ast.Constant) and
                                              isinstance(node.args[1].value, str)):
                    bad(node, f'{fn.id} with a computed attribute name')
            gname = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else None)
            if gname in GETTERS and (node.keywords or not node.args or not all(
                    isinstance(a, ast.Constant) and isinstance(a.value, str) for a in node.args)):
                bad(node, f'{gname} with a computed argument')
            for arg in node.args[:1]:                        # a loader call naming a denied module
                fname = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else None)
                if fname in LOADERS and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    w = _module_bad(arg.value)
                    if w:
                        bad(node, f'dynamic {w}')
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and \
                node.value.id in ('os', 'posix') and OS_PROCESS.match(node.attr) and not spawn:
            bad(node, f'reference to the process call {node.value.id}.{node.attr}')
        elif isinstance(node, ast.Attribute):
            if node.attr in DENY_NAMES:
                bad(node, f'use of {node.attr}')
            elif node.attr in LOADERS and id(node) not in computed_ok:
                bad(node, f'reference to the loader {node.attr}')
            elif node.attr in ('exec', 'eval'):
                bad(node, f'reference to {node.attr}')
            elif node.attr == 'compile' and isinstance(node.value, ast.Name) and \
                    node.value.id in ('builtins', '__builtins__'):
                bad(node, 'reference to compile')
            elif node.attr in IMPORT_STATE and id(node) not in reads and not guard:
                bad(node, f'sys.{node.attr} used other than as a loop iterable')
            elif node.attr in REFLECT_ALL:
                bad(node, f'reference to {node.attr}')
        elif isinstance(node, ast.Name):
            if node.id in DENY_NAMES:
                bad(node, f'use of {node.id}')
            elif node.id in LOADERS:
                bad(node, f'reference to the loader {node.id}')
            elif node.id in CODE_RUNNERS:
                bad(node, f'reference to {node.id}')
            elif node.id in REFLECT_ALL:
                bad(node, f'reference to {node.id}')
            elif node.id in REFLECT and id(node) not in called:
                bad(node, f'bare {node.id} used other than as a direct call')
            elif node.id in IMPORT_STATE:
                bad(node, f'reference to {node.id}')
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            v = node.value
            if v in STRING_NAMES:
                bad(node, f'a string naming {v}')
                continue
            low = v.lower()
            for s in DENY_STRINGS:
                if s in low and not (guard and s in DENY_TOP and v in DENY_TOP):
                    bad(node, f'string naming {s}')
                    break
    return out


def files(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for d, dirs, fs in os.walk(p):
                dirs[:] = sorted(x for x in dirs if x != '__pycache__')
                out += [os.path.join(d, f) for f in sorted(fs) if f.endswith('.py')]
        else:
            out.append(p)
    return out


def relpath(f):
    """A file's path from the repository root ('scene_server/measure/x.py'); its absolute path when outside."""
    a = os.path.abspath(f)
    r = os.path.relpath(a, REPO)
    return a if r.startswith('..') else r.replace(os.sep, '/')


def problems(paths):
    """Every file but this scanner itself (its tables name what it refuses)."""
    out = []
    for f in files(paths):
        if os.path.abspath(f) == SELF:
            continue
        rel = relpath(f)
        with open(f, encoding='utf-8') as fh:
            out += source_problems(fh.read(), rel, ALLOW.get(rel, ()))
    return out
