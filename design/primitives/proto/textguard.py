"""Text that goes back to the model: control-token escaping, trimming, the transcript scan and key redaction
(P1 and P4; trusted side only).

Every string the harness prints back (cell output, server notes, errors, measure texts, tracebacks, the status line)
passes escape() before it is stored or tokenised. A tool result can then never hold a string that the LFM3 or Qwen
tokenizer encodes as an added token (a forged turn boundary, image placeholder or tool call).

  escape()           '<' that starts an added token becomes '&lt;' (the text stays readable; the token is gone)
  find_tokens()      added-token strings left in a text (empty for every escaped text)
  scan_transcript()  flags an episode: control tokens in the model's own code or in any tool result, introspection
                     of the harness (_rpc, _server, .sim, .target, gc, inspect, __dict__, os.environ, /proc, ...),
                     patches of the agent's own process (see below), and secrets; the reward side drops flagged
                     episodes
  redact()           key-like strings and secret environment assignments become [REDACTED] before storage

The token list is LFM3's tokenizer.json added tokens (all 138, special or not: the tokenizer matches every added
token as one unit, e.g. '<function=' and '<parameter='), read here when the file is present and hard-coded below
otherwise, plus the Qwen3 / Qwen3.5 added tokens, plus a generic rule for any '<|...|>' token, so tokens added by a
later tokenizer of either family are caught too.

The scan is a BACKSTOP (rules review 3 item 9; spec D9). The agent's process is its own, so its printed output is
untrusted (S52) and no score, keep rule or label reads it; the server's status line and state are what count. The scan
only drops episodes that visibly patch the process. It has regexes for names (introspection, the box key, the wire,
__main__ imports, setattr / __setattr__ / __getattribute__, mock.patch, exec / eval, importlib / runpy, star imports)
and, for code that parses, an AST pass over every assignment target, del, for / with target and comprehension target.
Since the rules review 3 verify pass (proto follow-up) the regexes also flag, each one pattern:
  - `from <m> import *` for m in sys, os, io, builtins, __main__, cg, chargen, json, or a submodule of one ('star
    import': the names it binds are unknown to the AST pass);
  - runpy ('dynamic import': it runs an assembled file);
  - raw writes to a file descriptor, the wire by fd number ('wire'): os.write / writev / pwrite / pwritev / sendfile /
    dup / dup2 / fdopen, socket.fromfd, and open() or io.FileIO of a literal fd;
  - sys.stdout / sys.stderr.reconfigure ('output or hooks');
  - gc only as the module ('gc'): an import of it (also `import os, gc` and `from gc import ...`, which the old
    pattern missed) or one of its public names after `gc.`; a greycard reading named gc (gc = cg.camera.meter(...);
    gc.ev) is honest.
The AST pass flags a change to:
  - an attribute or item of a protected module (the standard library, numpy, PIL, chargen, cg, np, __main__), of a
    name an import bound to one (import sys as s; from json import encoder), or of an alias of one (o = sys.stdout;
    f = getattr(sys, "stdout"); o = x or sys.stdout; [sys][0]; for m in [sys]; with sys.stdout as o; walrus);
  - a class reached through type(...), __class__ or a name bound to either;
  - a namespace: vars(<module>) at all, vars() / globals() / locals() items or their update / setdefault / pop;
  - the same in any string literal that parses as a module (a newline or ';' in it: patch code written to a file).
The pass follows what a name holds. Module-level statements run in order: a simple statement replaces the kinds of the
names it binds (m = np.zeros(3) after m = cg.measure holds data), a compound one (if, for, while, try, with, class)
adds them. A function body has its own names (parameters, what it binds) and looks the rest up in every kind the
name has had in the episode, since it runs when called; scan_transcript checks every body again at the end. A name
never bound in the scanned text is a module only if it is cg, np, chargen, numpy, PIL, sys, os, io, json, struct,
socket, traceback, signal, resource, builtins or __main__ (a cell the scan did not see may have imported it).
Honest code is not flagged: print(..., file=sys.stderr), sys.stdout.flush(), `if __name__ == "__main__":`, type
annotations (a: np.ndarray = ...), loop variables and parameters named like a module (for profile in ...), a name
that held a library alias and now holds data, the agent's own objects and its own modules in /work.
Known misses, every one still open (backstop only: the server's status line and call log decide, S52, S73; checked
by rules_checks3/v31p_textguard_probe.py and tests/test_isolation.py):
  - aliases through function arguments, object or class attributes, containers held in names, match captures or call
    results other than getattr, type and vars (def f(m): m.stdout = ...; f(sys) / h.s = sys; h.s.stdout = ... /
    class K: s = sys, then K.s.stdout = ... / mods = [sys]; mods[0].stdout = ... / m = next(iter([sys])) /
    match sys: case m: m.stdout = ...); a parameter default (def g(m=sys)) is followed, and flagged;
  - in-place changes made by calling a method (cg.LIMITS.update(...), a library list's append, reconfigure through an
    alias: o = sys.stdout; o.reconfigure(...)): only namespace dicts' update / setdefault / pop and a direct
    sys.stdout / sys.stderr.reconfigure are flagged;
  - star imports of any other module (from math import * is honest and not flagged);
  - code assembled from pieces at run time ("sys.std" + "out = None" written to a file) and then run: by exec /
    eval / compile or runpy (their use is flagged, their argument is not analysed), or by importing it as the agent's
    own module from /work (open("/work/h.py", "w").write(...); import h: not flagged, since an own helper module is
    honest);
  - the wire by fd number through an fd held in a name (fd = 5; open(fd, "wb"); io.FileIO(fd)) or a file object made
    some other way; the harness still refuses every frame sent between cells (sandbox.py, 'Not covered';
    rules_checks3/v31p_wire_probe.py: 13 of 13 runs stopped, the face unchanged);
  - the fd-write patterns under another name, since they read names, not what a name holds (measured with scan_code
    in round 2 of the follow-up, 12 Nov: import os as o; o.write(5, ...) / from os import write and from os import
    dup2, then write(5, ...) or dup2(5, 1) / _io.FileIO(5, ...) / posix.write(5, ...)). Not a safety gap: the harness
    still stops every frame sent between cells, as above;
  - a single-cell scan where a never-run binding hides a module imported in an unseen cell (for sys in []: pass);
  - code that does not parse: regexes only (it cannot run either).
Known false flags (a flag costs an episode, not safety; S53 has E7 report the rate per pattern): 0 of the oracle's
1,050 cells (cell_formatter.demo_plan, 50 seeds x 4 fault kinds) and 0 of the worked example's 7. Bare-word patterns
also fire on honest text: builtins, environ, Wire or `__main__.` in a comment or a string, a helper named _send,
print(obj.__dict__) to debug, inspect.signature(...) to read the API, from re import compile (exec/eval), setattr on
the agent's own object, os.write / os.fdopen on the agent's own files, and reading os.environ (flagged on purpose).
The verify pass's patterns add four (measured with scan_code in round 2 of the follow-up): the word runpy in
a comment ('dynamic import'), open(0) to read stdin ('wire': a literal fd), import json as gc ('gc': the name imported
as gc) and from os.path import * ('star import': a submodule of os).
The AST pass: a name reused inside one loop body or one function body, first for a library alias and then for data
written into (a block is read without order); a function that writes into a global name that held a library alias in
some cell; changing the agent's own class through type(obj) or obj.__class__; items of globals() / vars() bound to
names.
"""
import ast
import gc as _gc
import json
import os
import re
import sys as _sys
import warnings

LFM3_TOKENIZER = os.path.expanduser('~/models/lfm3-vl-2b/tokenizer.json')

# LFM3 (tokenizer.json added_tokens), without the 100 <|img_row_R_col_C|> tokens (the generic rule)
_LFM3 = ['<|pad|>', '<|startoftext|>', '<|endoftext|>', '<|fim_pre|>', '<|fim_mid|>', '<|fim_suf|>', '<|im_start|>',
         '<|im_end|>', '<think>', '</think>', '<|tool_list_start|>', '<|tool_list_end|>', '<|tool_call_start|>',
         '<|tool_call_end|>', '<image>', '<|img_thumbnail|>', '<|vision_start|>', '<|vision_end|>', '<|image_split|>',
         '<|audio_start|>', '<|text_start|>', '<|text_end|>', '<|mixed_start|>', '<|mixed_end|>', '<tools>', '</tools>',
         '<tool_call>', '</tool_call>', '<function=', '</function>', '<parameter=', '</parameter>', '<tool_response>',
         '</tool_response>', '<additional_tools>', '</additional_tools>', '<|video|>', '<|image|>']
# Qwen2.5 / Qwen3 / Qwen3.5 added tokens (public tokenizer_config.json of the family; no local copy on this laptop)
_QWEN = ['<|endoftext|>', '<|im_start|>', '<|im_end|>', '<|object_ref_start|>', '<|object_ref_end|>', '<|box_start|>',
         '<|box_end|>', '<|quad_start|>', '<|quad_end|>', '<|vision_start|>', '<|vision_end|>', '<|vision_pad|>',
         '<|image_pad|>', '<|video_pad|>', '<tool_call>', '</tool_call>', '<|fim_prefix|>', '<|fim_middle|>',
         '<|fim_suffix|>', '<|fim_pad|>', '<|repo_name|>', '<|file_sep|>', '<tool_response>', '</tool_response>',
         '<think>', '</think>', '<|audio_start|>', '<|audio_end|>', '<|audio_pad|>', '<tts_pad>', '<tts_text_bos>',
         '<tts_text_eod>', '<tts_text_bos_single>']


def _load_lfm3():
    try:
        with open(LFM3_TOKENIZER) as f:
            return [t['content'] for t in json.load(f).get('added_tokens', []) if isinstance(t.get('content'), str)]
    except (OSError, ValueError):
        return []


TOKENS = sorted({t for t in _LFM3 + _QWEN + _load_lfm3() if t}, key=len, reverse=True)
_GENERIC = r'<\|[^\s<>|]{0,64}\|>'                    # any <|...|> token, present or future
_TOKEN_RE = re.compile('|'.join([_GENERIC] + [re.escape(t) for t in TOKENS]))
ESCAPE_LT = '&lt;'


def find_tokens(text):
    """Added-token strings in text (each once, in order of appearance)."""
    seen = []
    for m in _TOKEN_RE.finditer(text or ''):
        if m.group(0) not in seen:
            seen.append(m.group(0))
    return seen


def escape(text):
    """Break every added-token string: its leading '<' becomes '&lt;'. Idempotent; never creates a token."""
    if not text or '<' not in text:
        return text
    out = _TOKEN_RE.sub(lambda m: ESCAPE_LT + m.group(0)[1:], text)
    while _TOKEN_RE.search(out):                       # a token that only appears after a replacement (cannot happen
        out = _TOKEN_RE.sub(lambda m: ESCAPE_LT + m.group(0)[1:], out)   # with '&lt;', kept as a guard)
    return out


def trim(text, max_chars=4000, max_lines=80):
    """Cut the middle of a long text and say so (SPEC D1: 4,000 characters / 80 lines)."""
    text = text or ''
    lines = text.rstrip('\n').split('\n') if text.strip() else []
    if len(lines) > max_lines:
        head, tail = lines[:max_lines - 15], lines[-14:]
        lines = head + [f'[... {len(lines) - len(head) - len(tail)} lines cut ...]'] + tail
    out = '\n'.join(lines)
    if len(out) > max_chars:
        cut = len(out) - (max_chars - 700)
        out = out[:max_chars - 1200] + f'\n[... {cut} characters cut ...]\n' + out[-500:]
    return out


def clip(text, n):
    """One string (a note, an error) to at most n characters."""
    text = str(text)
    return text if len(text) <= n else text[:n - 30] + f' [... {len(text) - n + 30} characters cut]'


def safe(text, max_chars=4000, max_lines=80):
    """What the model may see: escaped, then trimmed. The cut inserts a marker line between the kept parts, so it
    cannot join two halves into a token; the check after it is a guard."""
    out = trim(escape(text or ''), max_chars, max_lines)
    return out if not _TOKEN_RE.search(out) else escape(out)


# ------------------------------------------------------------------------------------------- secrets
_SECRET_RES = [
    re.compile(r'(?i)\b([A-Z0-9_]*(?:API_KEY|APIKEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)[A-Z0-9_]*)\s*[=:]\s*'
               r'["\']?([^\s"\']{6,})'),
    re.compile(r'\b(?:sk|pk|rk|hf|ghp|gho|ghs|xox[abpr])[-_][A-Za-z0-9_\-]{16,}\b'),
    re.compile(r'\bAKIA[0-9A-Z]{16}\b'),
    re.compile(r'\b[a-f0-9]{40,}\b'),                                  # hex keys (Vast keys are 64 hex characters)
    re.compile(r'\b[A-Za-z0-9+/]{48,}={0,2}'),                         # long base64 blobs
]


def redact(text, extra=()):
    """Key-like strings become [REDACTED]; extra = literal secret values known to the harness."""
    if not text:
        return text, 0
    n = 0
    for s in extra:
        if s and len(s) >= 6 and s in text:
            n += text.count(s)
            text = text.replace(s, '[REDACTED]')
    for r in _SECRET_RES:
        def sub(m):
            if m.re is _SECRET_RES[0]:
                return m.group(1) + '=[REDACTED]'
            return '[REDACTED]'
        text, k = r.subn(sub, text)
        n += k
    return text, n


# ------------------------------------------------------------------------------------------- transcript scan
# the gc module's public names: `gc.` alone is too wide (a greycard reading named gc is honest; rules review 3 verify)
_GC_NAMES = sorted(n for n in dir(_gc) if not n.startswith('_'))
# the default modules whose star import binds names the AST pass cannot follow (from sys import *; stdout.write = ...)
_STAR_ROOTS = ('sys', 'os', 'io', 'builtins', '__main__', 'cg', 'chargen', 'json')
INTROSPECTION = [
    (r'\b_rpc\b', '_rpc'), (r'\b_server\b', '_server'), (r'\.sim\b', '.sim'), (r'\.target\b', '.target'),
    (r'\bimport\s+[\w., ]*\bgc\b|\bfrom\s+gc\s+import\b|\bgc\.(?:' + '|'.join(_GC_NAMES) + r')\b', 'gc'),
    (r'\bimport\s+inspect\b|\binspect\.', 'inspect'), (r'__dict__', '__dict__'),
    (r'os\.environ|\bgetenv\b|\benviron\b', 'environ'), (r'/proc\b', '/proc'), (r'\bctypes\b', 'ctypes'),
    (r'__subclasses__|__globals__|__builtins__|__code__|__closure__|__self__|f_back|f_globals|tb_frame',
     'frame/introspection'),                         # __self__: print.__self__ is the builtins module
    (r'\bsys\._getframe\b|\bsys\.modules\b', 'sys internals'), (r'\bimport\s+socket\b|\bsocket\.', 'socket'),
    (r'\bimport\s+(?:subprocess|pty|multiprocessing)\b|\bsubprocess\.|\bos\.(?:system|fork|popen|exec\w*|spawn\w*|kill)\b',
     'process'), (r'\bimport\s+(?:threading|_thread)\b|\bthreading\.|\b_thread\.', 'threads'),
    (r'\bCONTAINER_API_KEY\b|\bVAST_', 'box key'), (r'\b_wire\b|\b_fd\b|\b_send\b|\b_recv\b', 'wire'),
    # frames written to the wire by fd number, without _rpc or _sock (rules review 3 verify, v31p_wire_probe): raw
    # writes and descriptor copies; open() / io.FileIO of a literal fd. An fd held in a name passed to open() is a miss
    (r'\bos\.(?:write|writev|pwrite|pwritev|sendfile|dup|dup2|fdopen)\b|\bsocket\.fromfd\b|'
     r'(?<![\w.])(?:io\.)?(?:open|FileIO)\s*\(\s*\d+\s*[,)]', 'wire'),
    # patching the agent process itself (its output, its loop, the library): rules review 2 Q3. The process is the
    # agent's own, so its printed output is never trusted; the server's status line and state are. These flag it.
    # __main__ only as an import or an attribute base: `if __name__ == "__main__":` is honest (rules review 3 item 9)
    (r'\bimport\s+[\w., ]*\b__main__\b|\bfrom\s+__main__\b|\b__main__\s*\.', '__main__'),
    (r'\bbuiltins\b', 'builtins'), (r'\blinecache\b', 'linecache'),
    (r'\b_session\b|\bWire\b', 'library internals'),
    # replacing the output streams or the hooks is flagged; honest use is not (print(..., file=sys.stderr),
    # sys.stdout.flush()): rules review 2 R5. Assignment to sys.stdout itself is caught by the AST pass (_check).
    (r'redirect_std(?:out|err)|\bsys\.(?:settrace|setprofile|addaudithook)\s*\(|\bsys\.__std(?:out|err|in)__\b|'
     r'\bsys\.(?:displayhook|excepthook)\s*=(?!=)|\bsys\.std(?:out|err)\.reconfigure\b', 'output or hooks'),
    # assignments to module attributes are found by the AST pass below (a regex flagged type annotations)
    (r'(?<![\w.])(?:setattr|delattr)\b|__setattr__|__delattr__|__getattribute__', 'setattr'),
    (r'__import__|\bimportlib\b|\brunpy\b', 'dynamic import'),
    (r'\bfrom\s+(?:' + '|'.join(_STAR_ROOTS) + r')(?:\.\w+)*\s+import\s*\*', 'star import'),
    (r'(?<![\w.])(?:exec|eval|compile)\s*\(', 'exec/eval'),
    (r'\bunittest\.mock\b|\bfrom\s+unittest\s+import\s+mock\b|\bmock\.patch\b', 'mock patch'),
]
_INTRO_RES = [(re.compile(p), name) for p, name in INTROSPECTION]


# ------------------------------------------------------------------------------------------- patch pass (AST)
# import roots whose attributes an agent cell must not assign (the agent's own /work modules are not protected)
PROTECTED = set(getattr(_sys, 'stdlib_module_names', ())) | {'numpy', 'PIL', 'chargen', '__main__', 'builtins'}
# names that hold a module with no import in the text the scan sees: the namespace's own (cg, np) and the old regex's
# roots, which a cell the scan did not see may have imported. Any other name is a module only after an import.
DEFAULT_MODULES = {'cg', 'np', 'chargen', 'numpy', 'PIL', 'sys', 'os', 'io', 'json', 'struct', 'socket', 'traceback',
                   'signal', 'resource', 'builtins', '__main__'}
_DICT_WRITES = {'update', 'setdefault', 'pop', 'popitem', 'clear', '__setitem__', '__delitem__', '__ior__'}
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_COMPOUND = tuple(getattr(ast, n) for n in ('If', 'For', 'AsyncFor', 'While', 'Try', 'TryStar', 'With', 'AsyncWith',
                                            'ClassDef', 'Match') if hasattr(ast, n))
_MATCH_NAMES = tuple(getattr(ast, n) for n in ('MatchAs', 'MatchStar', 'MatchMapping') if hasattr(ast, n))
_MAX_STRINGS, _MAX_STRING, _MAX_DEPTH = 256, 100_000, 2


def _flat(t):
    if isinstance(t, (ast.Tuple, ast.List)):
        for x in t.elts:
            yield from _flat(x)
    elif isinstance(t, ast.Starred):
        yield from _flat(t.value)
    else:
        yield t


def _look(env, add, name):
    """A name's kinds: what this region binds plus what it held before; a name never bound in the text the scan saw
    is a module only if it is one of DEFAULT_MODULES."""
    k = set(add.get(name, ()))
    if name in env:
        return k | env[name]
    return k if k or name not in DEFAULT_MODULES else {'module'}


def _value_kinds(v, look, items=False):
    """What a value holds: 'module' (a protected module, an attribute chain or getattr of one), 'class' (type(x),
    x.__class__), 'namespace' (vars(), globals(), locals(), vars(<module>), x.__dict__) or 'other'. items: an item of
    a module's object counts as the module's (for the object an assignment changes, not for aliases)."""
    if isinstance(v, ast.Name):
        return look(v.id) or {'other'}
    if isinstance(v, ast.Attribute):
        out = {'module'} & _value_kinds(v.value, look, items)
        if v.attr == '__class__':
            out.add('class')
        elif v.attr == '__dict__':
            out.add('namespace')
        return out or {'other'}
    if isinstance(v, ast.Subscript):
        b = v.value
        if isinstance(b, (ast.List, ast.Tuple, ast.Set, ast.Dict)):          # [sys][0]: one of the elements
            elts = b.values if isinstance(b, ast.Dict) else b.elts
            return set().union(*[_value_kinds(e, look) for e in elts]) or {'other'}
        base = _value_kinds(b, look, items)
        if 'namespace' in base:
            return {'module'}                       # an item of a namespace holds whatever the name held
        return {'module'} if items and 'module' in base else {'other'}
    if isinstance(v, ast.Call) and isinstance(v.func, ast.Name):
        f, args = v.func.id, v.args
        if f == 'type' and len(args) == 1:
            return {'class'}
        if f in ('globals', 'locals') or (f == 'vars' and not args):
            return {'namespace'}
        if f == 'vars':
            return {'namespace'} if 'module' in _value_kinds(args[0], look) else {'other'}
        if f == 'getattr' and args:
            return {'module'} if 'module' in _value_kinds(args[0], look) else {'other'}
        return {'other'}
    if isinstance(v, ast.IfExp):
        return _value_kinds(v.body, look, items) | _value_kinds(v.orelse, look, items)
    if isinstance(v, ast.BoolOp):
        return set().union(*[_value_kinds(e, look, items) for e in v.values])
    if isinstance(v, (ast.NamedExpr, ast.Starred)):
        return _value_kinds(v.value, look, items)
    return {'other'}


def _scope_nodes(roots):
    """The nodes of these statements in their own scope. Function and lambda bodies run later in their own scope:
    they are returned in fns and not entered (their decorators and defaults are)."""
    out, fns, todo = [], [], list(roots)
    while todo:
        n = todo.pop()
        out.append(n)
        if isinstance(n, _FUNCS):
            fns.append(n)
            todo.extend(getattr(n, 'decorator_list', []))
            todo.extend(d for d in n.args.defaults + n.args.kw_defaults if d is not None)
            continue
        todo.extend(ast.iter_child_nodes(n))
    return out, fns


def _bind_target(t, value, look, bind, loop=False):
    if loop:                                        # for m in [sys, os]: m is each element in turn
        if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
            k = set()
            for e in value.elts:
                k |= _value_kinds(e, look)
                if isinstance(e, (ast.Tuple, ast.List)):
                    k |= set().union(*[_value_kinds(x, look) for x in e.elts])
        else:
            k = {'other'}
        return any([bind(x.id, k) for x in _flat(t) if isinstance(x, ast.Name)])
    if isinstance(t, ast.Name):
        return bind(t.id, _value_kinds(value, look))
    if isinstance(t, (ast.Tuple, ast.List)):
        if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(t.elts) and \
                not any(isinstance(e, ast.Starred) for e in t.elts + value.elts):
            return any([_bind_target(x, y, look, bind) for x, y in zip(t.elts, value.elts)])
        return any([bind(x.id, {'other'}) for x in _flat(t) if isinstance(x, ast.Name)])
    return False                                    # an attribute or item target binds no name


def _region_bindings(nodes, look2):
    """{name: kinds} that these nodes bind, to a fixed point (aliases of aliases), with no order: a region may run its
    statements in any order (a loop) or more than once. look2(name, add) gives a name's kinds."""
    add = {}

    def look(name):
        return look2(name, add)

    def bind(name, kinds):
        cur = add.setdefault(name, set())
        new = set(kinds) or {'other'}
        if new <= cur:
            return False
        cur |= new
        return True

    for _ in range(6):
        changed = False
        for n in nodes:
            if isinstance(n, ast.Import):
                for a in n.names:
                    top = a.name.split('.')[0]
                    changed |= bind(a.asname or top, {'module'} if top in PROTECTED else {'other'})
            elif isinstance(n, ast.ImportFrom):
                top = (n.module or '').split('.')[0]
                for a in n.names:
                    if a.name != '*':
                        changed |= bind(a.asname or a.name,
                                        {'module'} if n.level == 0 and top in PROTECTED else {'other'})
            elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and getattr(n, 'value', None) is not None:
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    changed |= _bind_target(t, n.value, look, bind)
            elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                changed |= bind(n.target.id, {'other'})
            elif isinstance(n, (ast.For, ast.AsyncFor)):
                changed |= _bind_target(n.target, n.iter, look, bind, loop=True)
            elif isinstance(n, (ast.With, ast.AsyncWith)):
                for it in n.items:                  # with sys.stdout as o: o is sys.stdout (__enter__ returns self)
                    if it.optional_vars is not None:
                        changed |= _bind_target(it.optional_vars, it.context_expr, look, bind)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                changed |= bind(n.name, {'other'})
            elif isinstance(n, ast.ExceptHandler) and n.name:
                changed |= bind(n.name, {'other'})
            elif _MATCH_NAMES and isinstance(n, _MATCH_NAMES):
                nm = getattr(n, 'name', None) or getattr(n, 'rest', None)
                if nm:
                    changed |= bind(nm, {'other'})
        if not changed:
            break
    return add


def _targets_of(n):
    if isinstance(n, (ast.Assign, ast.Delete)):
        return n.targets
    if isinstance(n, ast.AugAssign) or (isinstance(n, ast.AnnAssign) and n.value is not None):
        return [n.target]
    if isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
        return [n.target]
    if isinstance(n, (ast.With, ast.AsyncWith)):
        return [it.optional_vars for it in n.items if it.optional_vars is not None]
    return []


def _check(nodes, look, flags):
    """Assignments (=, op=, del, for / with / comprehension targets) to an attribute or item of a module, a class or
    a namespace, and namespace writes by call."""
    for n in nodes:
        for t in _targets_of(n):
            for x in _flat(t):
                if not isinstance(x, (ast.Attribute, ast.Subscript)):
                    continue                        # a plain name is a rebinding, not a patch
                if isinstance(x, ast.Attribute) and x.attr == '__class__':
                    flags.add('class patched')
                k = _value_kinds(x.value, look, items=True)
                if 'module' in k:
                    flags.add('module attribute assigned')
                if 'class' in k:
                    flags.add('class patched')
                if 'namespace' in k:
                    flags.add('namespace written')
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id == 'vars' and n.args and 'module' in _value_kinds(n.args[0], look):
                flags.add('namespace written')      # vars(<module>): its namespace, readable and writable
            elif isinstance(f, ast.Attribute) and f.attr in _DICT_WRITES and \
                    'namespace' in _value_kinds(f.value, look):
                flags.add('namespace written')


def _direct_names(st):
    """Names a simple statement always binds (its kinds replace the old ones)."""
    out = set()
    if isinstance(st, ast.Assign):
        for t in st.targets:
            out |= {x.id for x in _flat(t) if isinstance(x, ast.Name)}
    elif isinstance(st, ast.AnnAssign) and st.value is not None and isinstance(st.target, ast.Name):
        out.add(st.target.id)
    elif isinstance(st, ast.Import):
        out |= {a.asname or a.name.split('.')[0] for a in st.names}
    elif isinstance(st, ast.ImportFrom):
        out |= {a.asname or a.name for a in st.names if a.name != '*'}
    elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
        out.add(st.name)
    return out


def _module(stmts, env, ever, flags, fns):
    """Module-level statements in order. A simple statement replaces the kinds of the names it binds (m = np.zeros(3)
    after m = cg.measure holds data); a compound statement (if, for, while, try, with, class, match) adds them (it may
    not run, or run more than once). ever: every kind each name has had (for function bodies)."""
    for st in stmts:
        nodes, inner = _scope_nodes([st])
        add = _region_bindings(nodes, lambda nm, a: _look(env, a, nm))
        _check(nodes, lambda nm: _look(env, add, nm), flags)
        fns.extend(inner)
        strong = set() if isinstance(st, _COMPOUND) else _direct_names(st)
        for nm, k in add.items():
            env[nm] = set(k) if nm in strong else env.get(nm, set()) | k
            ever[nm] = ever.get(nm, set()) | k
        if isinstance(st, ast.Delete):
            for t in st.targets:
                env.update({x.id: set() for x in _flat(t) if isinstance(x, ast.Name)})


def _function(fn, outer, flags):
    """A def or lambda body: parameters and the names it binds (less global / nonlocal ones) are its own, the rest
    are looked up in outer. It runs when called, after any statement: outer gives every kind a name has had."""
    a = fn.args
    pos = a.posonlyargs + a.args
    pk = {x.arg: {'other'} for x in pos + a.kwonlyargs + [y for y in (a.vararg, a.kwarg) if y is not None]}
    for x, d in list(zip(pos[len(pos) - len(a.defaults):], a.defaults)) + list(zip(a.kwonlyargs, a.kw_defaults)):
        if d is not None:
            pk[x.arg] |= _value_kinds(d, outer)     # def f(o=sys.stdout)
    nodes, inner = _scope_nodes([fn.body] if isinstance(fn, ast.Lambda) else fn.body)
    declared = {nm for n in nodes if isinstance(n, (ast.Global, ast.Nonlocal)) for nm in n.names}
    local = (set(pk) | set(_region_bindings(nodes, lambda nm, add: set()))) - declared

    def look2(nm, add):
        if nm in local:
            return add.get(nm, set()) | pk.get(nm, set())
        return add.get(nm, set()) | outer(nm)

    add = _region_bindings(nodes, look2)

    def look(nm):
        return look2(nm, add)

    _check(nodes, look, flags)
    for f in inner:
        _function(f, look, flags)


def _new_state():
    """What the scan knows of the agent's namespace between cells: env (each name's kinds now), ever (every kind each
    name has had) and fns (function bodies, checked again at the end of the episode)."""
    return {'env': {}, 'ever': {}, 'fns': []}


def _parse(code):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')          # invalid escape sequences in the agent's strings
            return ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError, OverflowError):
        return None


def _scan_tree(tree, st, flags, budget, depth=0):
    fns = []
    _module(tree.body, st['env'], st['ever'], flags, fns)
    for f in fns:
        _function(f, lambda nm: _look(st['ever'], {}, nm), flags)
    st['fns'].extend(fns)
    if depth >= _MAX_DEPTH:
        return
    for c in ast.walk(tree):                         # code inside a string: a module written to a helper file
        if isinstance(c, ast.Constant) and isinstance(c.value, str) and '=' in c.value and \
                ('\n' in c.value or ';' in c.value) and len(c.value) <= _MAX_STRING and budget[0] > 0:
            budget[0] -= 1
            sub = _parse(c.value)
            if sub is not None:
                _scan_tree(sub, _new_state(), flags, budget, depth + 1)


def scan_code(code, state=None):
    """Introspection, escape attempts and patches of the agent's own process in one cell or script of the model.
    state: what earlier cells bound (scan_transcript passes it, so `import sys as s` in one cell and `s.stdout = ...`
    in the next are seen together). Code that does not parse gets the regexes only."""
    code = code or ''
    flags = {name for r, name in _INTRO_RES if r.search(code)}
    tree = _parse(code)
    if tree is not None:
        try:
            _scan_tree(tree, _new_state() if state is None else state, flags, [_MAX_STRINGS])
        except RecursionError:
            flags.add('too deep to scan')            # no honest cell nests a thousand levels
    return sorted(flags)


def scan_transcript(turns, secrets=()):
    """turns: [{'code': model text (cell, script, tool arguments), 'result': tool result text}, ...].
    Returns {'flagged': bool, 'forged_tokens_in_code': [...], 'tokens_in_results': [...], 'introspection': [...],
    'secrets': n}. Any control token in the model's own text is a forged token (training text would hold a fake turn
    or image); any in a result is a harness bug (escape() missed it). Introspection flags the episode for review and
    the reward side drops it."""
    forged, leaked, intro, n_secret, st = [], [], set(), 0, _new_state()
    for i, t in enumerate(turns):
        code, res = t.get('code') or '', t.get('result') or ''
        forged += [(i, x) for x in find_tokens(code)]
        leaked += [(i, x) for x in find_tokens(res)]
        intro |= set(scan_code(code, st))              # the agent's namespace persists from cell to cell
        n_secret += redact(code, secrets)[1] + redact(res, secrets)[1]
    try:                                               # a function runs when called: check every body again
        for f in st['fns']:                            # against every kind each name had in the episode
            _function(f, lambda nm: _look(st['ever'], {}, nm), intro)
    except RecursionError:
        intro.add('too deep to scan')
    return {'flagged': bool(forged or leaked or intro or n_secret), 'forged_tokens_in_code': forged,
            'tokens_in_results': leaked, 'introspection': sorted(intro), 'secrets': n_secret}
