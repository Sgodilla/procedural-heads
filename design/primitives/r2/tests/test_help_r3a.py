"""R2g-a's help overlay (r2/help_r3a.py; review S3; coordinator 17 Nov, approved with two conditions): the R3a view of
the agent library, proto/chargen_r3a/, is exactly the build of proto/chargen/ (every byte and the file list); kept
functions keep their signatures and bodies (the AST, docstrings aside); every help() text the view prints lists only
what the R3a server serves and passes the token R-1 scan (families_r3a.r1_hits) outside Python's own inherited docs;
api.json and proto/chargen/ are untouched. Pure: no server, no Blender; the view is imported in a child process from
a copy in the test folder (as the server copies it to lib/chargen). No subTest anywhere (run_tests.py drops them).

    R2_TEST_TMP=/var/tmp/<ext4 folder> nice -n 19 ~/venvs/chargen-model/bin/python -I -B \\
        design/primitives/r2/tests/test_help_r3a.py
"""
import ast
import contextlib
import copy
import hashlib
import io
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import unittest

_spec = importlib.util.spec_from_file_location('r2_testlib', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                          'r2_testlib.py'))
T = importlib.util.module_from_spec(_spec)
sys.modules['r2_testlib'] = T
_spec.loader.exec_module(T)
T.require_lfm3()           # r2 loads only with the LFM3 tokenizer and chat template

H, FR, O, HX, XS = T.load_r2('r2.help_r3a', 'r2.families_r3a', 'r2.oracle_r2', 'r2.help_expr', 'r2.expr_switch')
API_SHA = 'f35103e7109676a3d4872e39e8fc5c784dc2fdaf4391bb0d5ca405e7daa64122'   # this repository's api.json (measure.light's licence text updated)
SOURCE_MANIFEST_SHA = '77f40513b00e2ef6179eaa07cb8d94ef635687fa4130d1db31f152227eb7d977'   # proto/chargen/
# proto/chargen_r3a/ with expressions on (expr_switch.ON): the view without them is pinned in test_expr_tasks.py
TREE_MANIFEST_SHA = '79d78a79800f34ffe1095c8783c4476292c9d2aa6c13e6d2ec3e29d31dc92401'
EXPR_FUNCS = ['set', 'blink', 'open_jaw', 'set_gaze', 'reset']    # help_expr.py's expr.py, in file order
BUILT = ['measure.camera_pose', 'measure.compare_colour', 'measure.compare_shape', 'measure.face_fit', 'measure.face_points', 'measure.hair',
         'measure.light', 'measure.skin_colour']      # registry.py's 'built' rows (Round B: face_points, the read-out; the fitter: face_fit, hair)
# The served hair calls (R3b), the served expression calls (expressions on) and the iris rows (R3b) are left out;
# face_points is built (Round B's read-out).
UNSERVED_RE = re.compile(r'start_from|fit_measured|fit_args|mix_region|reset_region|set_iris_(?:ring|texture)|limbal|'
                         r'pupil|iris_pattern|iris_colour|preset|close:|zoom|\b(?:brows|beard|makeup|lashes|top)\.[a-z_]+|'
                         r'\bhair\.(?!(?:grow_style|set_colour|remove)\b)[a-z_]+|'
                         r'\bexpr\.(?!(?:set|blink|open_jaw|set_gaze|reset)\b)[a-z_]+|'
                         r'compare_edit|skin_detail|measure\.(?:expression|segment)\b|'
                         r'adjust_(?:ear|occiput|crown|face_length|lip_fullness|eye_size|eye_height_in_head|eye_depth|'
                         r'eye_spread|eyeball_size)')
BUILTIN_HEAD = re.compile(r'^\s*\|\s+[A-Z][A-Za-z ]+ inherited from builtins\.\w+:\s*$')

CHILD = r'''
import inspect, json, pkgutil, pydoc, sys
lib, out, mode = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, lib)
import chargen as cg
res = {}
if mode == 'help':
    mods = sorted(['chargen'] + [m.name for m in pkgutil.walk_packages(cg.__path__, 'chargen.')])
    for m in mods:
        mod = sys.modules.get(m) or __import__(m, fromlist=['x'])
        all_ = getattr(mod, '__all__', None)          # pydoc's own rule for what help(module) lists
        vis = {k: v for k, v in vars(mod).items() if (inspect.isfunction(v) or inspect.isclass(v))
               and (all_ is not None or inspect.getmodule(v) is mod) and pydoc.visiblename(k, all_, v)}
        texts = {'': pydoc.render_doc(mod, renderer=pydoc.plaintext)}
        texts.update({k: pydoc.render_doc(v, renderer=pydoc.plaintext) for k, v in sorted(vis.items())})
        res[m] = {'functions': sorted(k for k, v in vis.items() if inspect.isfunction(v)),
                  'classes': sorted(k for k, v in vis.items() if inspect.isclass(v)),
                  'texts': {k: t.split('\nFILE\n')[0] for k, t in texts.items()}}
    res['attrs'] = sorted(k for k in vars(cg) if not k.startswith('_'))
else:
    from chargen import _rpc
    class Fake:
        def __init__(self):
            self.calls = []
        def handle(self, name, kw):
            self.calls.append([name, sorted(kw.items())])
            return {'error': f'{name}: refused (fake r3a server)'} if name.startswith('expr.') else {'ok': None}
    fake = Fake()
    _rpc._connect(fake)
    for kw in ({}, {'expression': 'neutral'}, {'expression': 'smile', 'light': 'window', 'yaw_deg': 10.0}):
        try:
            cg.skills.shot(**kw)
            res.setdefault('ends', []).append('ok')
        except cg.ChargenError as e:
            res.setdefault('ends', []).append(str(e))
    cg.face.adjust(nose_width=-1.5, jaw_width=2.0)
    res['calls'] = fake.calls
    res['shot'] = str(inspect.signature(cg.skills.shot))
with open(out, 'w') as f:
    json.dump(res, f)
'''


def strip_docs(node):
    """A deep copy of a def or class without its docstrings (its own and its methods')."""
    node = copy.deepcopy(node)
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body and \
                isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) and \
                isinstance(n.body[0].value.value, str):
            n.body = n.body[1:]
    return node


def defs(text):
    return {n.name: n for n in ast.parse(text).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def switched(path, text):
    """A source file's text with the expressions-on tables' edits (help_r3a's EXPR_AFTER, ROUND_A_AFTER,
    ROUND_B_AFTER, HAIR_AFTER, in build()'s order) that find their old text in it. The ones that do not only exist
    after EDITS: they touch docstrings and the package's import line, which defs() comparisons leave out."""
    for old, new in (H.EXPR_AFTER.get(path, ()) + H.ROUND_A_AFTER.get(path, ()) + H.ROUND_B_AFTER.get(path, ()) +
                     H.HAIR_AFTER.get(path, ())):
        if text.count(old) == 1:
            text = text.replace(old, new)
    return text


def r1_outside_builtins(text):
    """(own hits, builtin hits) of a pydoc text: hits inside an 'inherited from builtins.X' block of a class box are
    Python's own docs (dict.update's E and F), the rest are the library's."""
    own, builtin, inside = [], [], False
    for line in text.split('\n'):
        if '|' not in line:
            inside = False
        elif BUILTIN_HEAD.match(line):
            inside = True
        elif re.match(r'^\s*\|\s+[A-Z][A-Za-z ]+:\s*$', line) or re.match(r'^\s*\|\s+-{20,}\s*$', line):
            inside = False
        (builtin if inside else own).extend((h, line.strip()[:100]) for h in FR.r1_hits(line))
    return own, builtin


class HelpBase(T.Base):
    _cache = {}

    def child_run(self, tree, mode):
        lib = os.path.join(self.tmp, 'lib')
        shutil.copytree(tree, os.path.join(lib, 'chargen'), ignore=shutil.ignore_patterns('__pycache__'))
        out = os.path.join(self.tmp, f'{mode}.json')
        env = dict(self.child_env(), PYTHONDONTWRITEBYTECODE='1')
        r = subprocess.run([sys.executable, '-I', '-B', '-c', CHILD, lib, out, mode], capture_output=True, text=True,
                           env=env, timeout=300, cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        with open(out, encoding='utf-8') as f:
            return json.load(f)

    def view(self):
        if 'help' not in HelpBase._cache:
            HelpBase._cache['help'] = self.child_run(H.OUT, 'help')
        return HelpBase._cache['help']


class TestTree(HelpBase):
    """Condition 2: the tree is reproducible, and pinned."""

    def test_the_tree_is_the_build(self):
        self.assertIs(XS.ON, True, 'the pins below are of the expressions-on view')
        self.assertEqual(H.check(), [])
        files = H.build()
        self.assertEqual(sorted(files), sorted(H.tree_files()))
        self.assertEqual(H.manifest_sha256(files), TREE_MANIFEST_SHA)
        self.assertEqual(H.manifest_sha256(H.tree_files()), TREE_MANIFEST_SHA)
        self.assertEqual(sorted(files), ['__init__.py', '_rpc.py', '_session.py', 'camera.py', 'doc.py', 'env.py',
                                         'expr.py', 'eyes.py', 'face.py', 'hair.py', 'measure.py',
                                         'skills/__init__.py',
                                         'skills/light.py', 'skin.py'])

    def test_a_stray_or_changed_file_fails(self):
        copy_ = os.path.join(self.tmp, 'tree')
        shutil.copytree(H.OUT, copy_, ignore=shutil.ignore_patterns('__pycache__'))
        self.assertEqual(H.check(out=copy_), [])
        with open(os.path.join(copy_, 'brows.py'), 'w') as f:          # a DROP_FILES file (hair.py is kept: R3b)
            f.write('')
        self.assertEqual(H.check(out=copy_), ['stray brows.py'])
        os.remove(os.path.join(copy_, 'brows.py'))
        p = os.path.join(copy_, 'skin.py')
        with open(p, 'ab') as f:
            f.write(b'\n')
        self.assertEqual(H.check(out=copy_), ['differs skin.py'])
        os.remove(p)
        self.assertEqual(H.check(out=copy_), ['missing skin.py'])
        with self.assertRaises(SystemExit):
            os.makedirs(os.path.join(copy_, 'skills'), exist_ok=True)
            with open(os.path.join(copy_, 'skills', 'hair.py'), 'w') as f:
                f.write('')
            H.write(out=copy_)

    def test_each_edit_matches_exactly_once(self):
        old = H.EDITS
        try:
            H.EDITS = old + (old[0],)                    # applied twice: the second finds it 0 times
            with self.assertRaisesRegex(ValueError, 'occurs 0 times'):
                H.build()
            H.EDITS = old + (('face.py', None, 'delta_mm', 'd'),)
            with self.assertRaisesRegex(ValueError, 'occurs [0-9]+ times'):
                H.build()
            H.EDITS = old + (('face.py', 'adjust_ear_length', 'x', 'y'),)    # a dropped function is no scope
            with self.assertRaisesRegex(ValueError, 'no function adjust_ear_length'):
                H.build()
            H.EDITS = old + (('hair2.py', None, 'x', 'y'),)
            with self.assertRaisesRegex(ValueError, 'files proto/chargen/ does not have'):
                H.build()
        finally:
            H.EDITS = old
        for path, scope, a, _b in H.EDITS:
            with open(os.path.join(H.SRC, path), encoding='utf-8') as f:
                self.assertIn(a, f.read(), (path, scope))

    def test_the_source_and_api_are_untouched(self):
        self.assertEqual(T.sha256_file(os.path.join(T.PRIM, 'api.json')), API_SHA)
        src = {p: open(os.path.join(H.SRC, p), 'rb').read() for p in H.source_files()}
        self.assertEqual(H.manifest_sha256(src), SOURCE_MANIFEST_SHA)
        self.assertEqual(len(src), 24)
        self.assertEqual(H.SRC, os.path.join(T.PRIM, 'proto', 'chargen'))
        self.assertEqual(H.OUT, os.path.join(T.PRIM, 'proto', 'chargen_r3a'))


class TestKept(HelpBase):
    """Condition 1: kept functions keep their signatures (and bodies), with no exceptions."""

    def test_kept_defs_are_the_sources_docstrings_aside(self):
        """Every kept def is the source's, docstrings aside, after the expressions-on tables' edits; those change
        exactly two bodies (shot's expression call and Round A's paged find). expr.py is help_expr.py's text whole."""
        n, changed = 0, set()
        for p, b in sorted(H.tree_files().items()):
            if p == H.EXPR_FILE:
                self.assertEqual(b, HX.expr_py(H.HEADER_NEW).encode('utf-8'))
                continue
            with open(os.path.join(H.SRC, p), encoding='utf-8') as f:
                text = f.read()
            src, after = defs(text), defs(switched(p, text))
            for name, node in defs(b.decode('utf-8')).items():
                self.assertIn(name, src, (p, name))
                self.assertEqual(ast.dump(strip_docs(node)), ast.dump(strip_docs(after[name])), (p, name))
                if ast.dump(strip_docs(node)) != ast.dump(strip_docs(src[name])):
                    changed.add((p, name))
                n += 1
        self.assertGreater(n, 70)
        self.assertEqual(changed, {('_session.py', 'find'), ('skills/light.py', 'shot')})

    def test_only_the_listed_functions_go(self):
        for p, keep in H.KEEP_FUNCS.items():
            with open(os.path.join(H.SRC, p), encoding='utf-8') as f:
                src = defs(f.read())
            got = defs(H.tree_files()[p].decode('utf-8'))
            if p == H.EXPR_FILE:                  # written whole by help_expr.py: the five calls the server builds
                self.assertEqual(list(got), EXPR_FUNCS, p)
                continue
            self.assertEqual(sorted(got), sorted(keep), p)
            self.assertTrue(set(keep) <= set(src), p)
        for p in H.tree_files():
            if p not in H.KEEP_FUNCS:
                with open(os.path.join(H.SRC, p), encoding='utf-8') as f:
                    want = sorted(set(defs(f.read())) - set(H.DROP_FUNCS.get(p, ())))
                self.assertEqual(sorted(defs(H.tree_files()[p].decode('utf-8'))), want, p)
        self.assertEqual(H.DROP_FUNCS, {'_session.py': ('zoom',)})

    def test_shot_keeps_its_argument_and_the_server_refuses(self):
        """shot(expression=...) is kept as it is; a non-neutral expression sends expr.set (the full library's
        expr.set_preset, renamed by the expressions-on edit of skills/light.py), and the (fake) server's own refusal
        is what the caller gets: otherwise the same calls as the full library."""
        lib = os.path.join(T.PRIM, 'proto', 'chargen')
        full = self.child_run(lib, 'calls')
        shutil.rmtree(os.path.join(self.tmp, 'lib'))
        view = self.child_run(H.OUT, 'calls')
        self.assertEqual([c[0] for c in full['calls']].count('expr.set_preset'), 1)
        renamed = dict(full, calls=[['expr.set' if c[0] == 'expr.set_preset' else c[0], c[1]] for c in full['calls']],
                       ends=[e.replace('expr.set_preset:', 'expr.set:') for e in full['ends']])
        self.assertEqual(view, renamed)
        self.assertEqual(view['shot'], "(yaw_deg=0.0, pitch_deg=3.0, light='studio', light_yaw_deg=0.0, side=1.0, "
                                       "face_frac=0.36, face_y=0.45, dof=True, expression='neutral')")
        self.assertEqual(view['ends'], ['ok', 'ok', 'expr.set: refused (fake r3a server)'])
        self.assertEqual([c[0] for c in view['calls'][-2:]], ['face.adjust_nose_width', 'face.adjust_jaw_width'])


class TestServed(HelpBase):
    """Every help() listing names only what the R3a server serves (families_r3a's own check decides)."""

    def test_namespaces_list_served_ops_only(self):
        v = self.view()
        for ns in ('face', 'eyes', 'skin', 'hair', 'env', 'camera'):
            with open(os.path.join(H.SRC, f'{ns}.py'), encoding='utf-8') as f:
                allf = [n for n in defs(f.read())]
            served = {f for f in allf if FR.r3a_op_problem(f'{ns}.{f}', {}) is None} | ({'adjust'} if ns == 'face'
                                                                                       else set())
            self.assertEqual(set(v[f'chargen.{ns}']['functions']), served, ns)
        self.assertEqual(len(v['chargen.face']['functions']), 25)       # 23 controls, adjust and set_shape
        self.assertEqual(H.SERVED_FACE, FR.SERVED_FACE)
        self.assertEqual(set(v['chargen.measure']['functions']),
                         {m.split('.', 1)[1] for m in FR.served_measures()})      # M1: registry status 'built'
        self.assertEqual(sorted(f'measure.{f}' for f in v['chargen.measure']['functions']), BUILT)
        self.assertEqual({f'doc.{f}' for f in v['chargen.doc']['functions']}, set(O.STATE_OPS))
        self.assertEqual(v['chargen.expr']['functions'], sorted(EXPR_FUNCS))
        self.assertEqual([f for f in EXPR_FUNCS if FR.r3a_op_problem(f'expr.{f}', {}) is not None], [])
        self.assertEqual(v['chargen.skills']['functions'], ['shot', 'studio_light'])
        self.assertIn('Shipped: studio_light, shot.', FR.system_r3a()['text'])
        self.assertEqual(sorted(v), sorted(['attrs', 'chargen', 'chargen._rpc', 'chargen._session',
                                            'chargen.camera', 'chargen.doc', 'chargen.env', 'chargen.expr',
                                            'chargen.eyes', 'chargen.face', 'chargen.hair', 'chargen.measure',
                                            'chargen.skills', 'chargen.skills.light', 'chargen.skin']))
        for ns in ('brows', 'lashes', 'beard', 'makeup', 'top'):
            self.assertNotIn(ns, v['attrs'])
        for ns in ('hair', 'expr'):
            self.assertIn(ns, v['attrs'])

    def test_no_text_names_an_unserved_op(self):
        v = self.view()
        for m, rec in v.items():
            if m == 'attrs':
                continue
            for k, text in rec['texts'].items():
                self.assertIsNone(UNSERVED_RE.search(text), (m, k, (UNSERVED_RE.search(text) or [''])[0]))
        self.assertIn('kind: hair_style hdri skin', v['chargen._session']['texts']['find'])     # R3b: hair styles
        self.assertIn('for each of the 10 named features', v['chargen.measure']['texts']['compare_shape'])
        self.assertIn('Front views only', v['chargen.measure']['texts']['compare_shape'])
        self.assertIn('Flush on one region (cheeks, nose, chin, forehead, ears)',
                      v['chargen.skin']['texts']['set_redness'])                              # N3

    def test_zoom_is_out(self):
        """session.zoom is out of R3a (coordinator 17 Nov, from P9's X1-real design: the real server's zoom returns a
        synthetic grey stand-in; P24c refuses it in library_view 'r3a'): no file, help() text or attribute of the R3a
        library names it, while proto/chargen/ still has it (the drop and its edits do the work), and the R3a system
        text never names it either."""
        zoom = re.compile('zoom', re.I)
        for p, b in sorted(H.tree_files().items()):
            self.assertIsNone(zoom.search(b.decode('utf-8')), p)
        v = self.view()
        self.assertNotIn('zoom', v['attrs'])
        self.assertNotIn('zoom', v['chargen._session']['functions'])
        for m, rec in v.items():
            if m != 'attrs':
                for k, text in rec['texts'].items():
                    self.assertIsNone(zoom.search(text), (m, k))
        with open(os.path.join(H.SRC, '_session.py'), encoding='utf-8') as f:
            self.assertIn('zoom', defs(f.read()))
        with open(os.path.join(H.SRC, '__init__.py'), encoding='utf-8') as f:
            self.assertIn('cg.zoom', f.read())
        self.assertIsNone(zoom.search(FR.system_r3a()['text']))
        with self.assertRaisesRegex(ValueError, 'DROP_FUNCS names no function'):
            H.drop_named('def a():\n    pass\n', ('zoom',), 'x.py')

    def test_python_cells_only(self):
        """R3a takes Python cells only (coordinator): no file or help() text of the R3a library and not the
        R3a system text names a script, while proto/chargen/ still does in doc.py and _session.py (the two edits do
        the work); doc.undo counts cells, and show keeps its first sentence."""
        script = re.compile(r'\bscripts?\b', re.I)
        for p, b in sorted(H.tree_files().items()):
            self.assertIsNone(script.search(b.decode('utf-8')), p)
        v = self.view()
        for m, rec in v.items():
            if m != 'attrs':
                for k, text in rec['texts'].items():
                    self.assertIsNone(script.search(text), (m, k))
        self.assertIn('Undo the last n cells that changed the character; cells that only rendered or measured are '
                      'skipped.', v['chargen.doc']['texts']['undo'])
        self.assertIn("Show images to yourself: they appear in this cell's output (at most 8).",
                      v['chargen._session']['texts']['show'])
        for name in ('doc.py', '_session.py'):
            with open(os.path.join(H.SRC, name), encoding='utf-8') as f:
                self.assertIsNotNone(script.search(f.read()), name)
        self.assertIsNone(script.search(FR.system_r3a()['text']))


class TestR1(HelpBase):
    """Every help() text passes the token R-1 scan, Python's inherited docs included; with expressions on, shot's
    body calls expr.set, so no file of the view keeps a refused name."""

    def test_the_library_text_has_no_r1_token(self):
        v = self.view()
        builtin = set()
        n = 0
        for m, rec in v.items():
            if m == 'attrs':
                continue
            for k, text in rec['texts'].items():
                own, bi = r1_outside_builtins(text)
                self.assertEqual(own, [], (m, k))
                builtin.update(h for h, _line in bi)
                n += 1
        self.assertGreater(n, 80)
        self.assertEqual(builtin, set())                  # the scan's words are not in Python's inherited docs either

    def test_no_kept_preset_name(self):
        own, bi = r1_outside_builtins(self.view()['chargen.expr']['texts']['set'])
        self.assertEqual((own, bi), ([], []))
        with open(os.path.join(H.OUT, 'skills', 'light.py'), encoding='utf-8') as f:
            text = f.read()
        self.assertEqual(FR.r1_hits(text), [])
        self.assertIn('expr.set(name=expression, intensity=1.0)', text)
        for p, b in sorted(H.tree_files().items()):
            self.assertNotIn(b'set_preset', b, p)

    def test_the_scan_sees_a_planted_word(self):
        copy_ = os.path.join(self.tmp, 'tree')
        shutil.copytree(H.OUT, copy_, ignore=shutil.ignore_patterns('__pycache__'))
        p = os.path.join(copy_, 'skin.py')
        with open(p, encoding='utf-8') as f:
            text = f.read()
        with open(p, 'w', encoding='utf-8') as f:
            f.write(text.replace('(153 indices of the 2K library).', '(153 indices; older_skin first).'))
        v = self.child_run(copy_, 'help')
        own, _bi = r1_outside_builtins(v['chargen.skin']['texts']['set_texture'])
        self.assertEqual([h for h, _l in own], ['older'])



class TestMeasures(HelpBase):
    """M1 of the v2 final check (ruled 17 Nov: (a) plus a guard): the view keeps only the measures registry.py marks
    'built', and measures_problems(root), the pre-run check at a run's commit, fails closed on any measure the system
    text or the tree offers that is not built in that checkout (planted on copies in the test folder)."""

    def root(self, name):
        r = os.path.join(self.tmp, name)
        for rel in (H.REGISTRY_REL, H.API_REL, H.SYSTEM_REL):
            os.makedirs(os.path.dirname(os.path.join(r, rel)), exist_ok=True)
            shutil.copyfile(os.path.join(H.ROOT, rel), os.path.join(r, rel))
        shutil.copytree(os.path.join(H.ROOT, H.TREE_REL), os.path.join(r, H.TREE_REL),
                        ignore=shutil.ignore_patterns('__pycache__'))
        return r

    def edit(self, root, rel, old, new):
        p = os.path.join(root, rel)
        with open(p, encoding='utf-8') as f:
            text = f.read()
        self.assertEqual(text.count(old), 1, old)
        with open(p, 'w', encoding='utf-8') as f:
            f.write(text.replace(old, new))

    def cli(self, root):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = H.main(['--check-measures', '--root', root])
        return rc, buf.getvalue()

    def test_the_view_offers_the_built_measures_only(self):
        st = H.measure_statuses(os.path.join(H.ROOT, H.REGISTRY_REL))
        self.assertEqual(sorted(m for m, s in st.items() if s == 'built'), BUILT)
        for m in ('compare_edit', 'expression', 'skin_detail', 'segment'):
            self.assertEqual(st[f'measure.{m}'], 'pending', m)             # no status in the row: the default
        for m in ('iris_colour', 'brows'):
            self.assertEqual(st[f'measure.{m}'], 'refused_r3a', m)
        self.assertEqual(sorted(f'measure.{f}' for f in H.KEEP_FUNCS['measure.py']), BUILT)
        self.assertEqual(list(FR.served_measures()), BUILT)
        self.assertEqual(H.measures_problems(), [])
        files = H.tree_files()
        texts = dict({'system text': FR.system_r3a()['text']},
                     **{f'chargen_r3a/{p}': b.decode('utf-8') for p, b in files.items()})
        offered = H.offered_measures(texts, texts['chargen_r3a/measure.py'], FR.API_MEASURES)
        self.assertEqual(sorted(offered), BUILT)
        self.assertEqual(self.cli(self.root('clean')), (0, 'OK: every measure the R3a system text and help tree '
                                                           'offer is built\n'))

    def test_a_planted_measure_fails_the_check(self):
        tree = H.TREE_REL + '/'
        cases = [
            (H.SYSTEM_REL, 'with the same call.\n',
             'with the same call. To check an edit, compare_edit two renders of one shot.\n',
             "measure.compare_edit: offered by system text, registry status 'pending' (not built)"),
            (H.SYSTEM_REL, '  -> L, a, b, ita_deg, n_px\n', '  -> L, a, b, ita_deg, n_px\ncg.measure.segment(image)\n',
             "measure.segment: offered by system text, registry status 'pending' (not built)"),
            (tree + 'measure.py', "    return _wrap(_call('measure.camera_pose', image=image))\n",
             "    return _wrap(_call('measure.camera_pose', image=image))\n\n\ndef expression(*, image):\n"
             "    return image\n",
             "measure.expression: offered by measure.py def, registry status 'pending' (not built)"),
            (tree + '_session.py', 'Pass it to cg.measure.* or cg.show().',
             'Pass it to cg.measure.* (cg.measure.compare_edit too) or cg.show().',
             "measure.compare_edit: offered by chargen_r3a/_session.py, registry status 'pending' (not built)"),
            (tree + 'skin.py', 'Skin texture set (153 indices of the 2K library).',
             'Skin texture set (153 indices of the 2K library; see skin_detail).',
             "measure.skin_detail: offered by chargen_r3a/skin.py, registry status 'pending' (not built)"),
            (tree + 'skin.py', 'Skin texture set (153 indices of the 2K library).',
             'Skin texture set (153 indices of the 2K library; see cg.measure.iris_colour).',
             "measure.iris_colour: offered by chargen_r3a/skin.py, registry status 'refused_r3a' (not built)"),
            (H.REGISTRY_REL, "post=('pair_form_only',), status='built', layout='rows'",
             "post=('pair_form_only',), status='pending', layout='rows'",
             "measure.compare_shape: offered by chargen_r3a/_session.py, chargen_r3a/face.py, chargen_r3a/measure.py, "
             "measure.py def, system text, registry status 'pending' (not built)"),
            (H.REGISTRY_REL, "                                status='built', layout='flat', keys=('L', 'a', 'b'",
             "                                layout='flat', keys=('L', 'a', 'b'",
             "measure.skin_colour: offered by chargen_r3a/measure.py, measure.py def, system text, registry "
             "status 'pending' (not built)"),
            (H.SYSTEM_REL, '  -> L, a, b, ita_deg, n_px\n', '  -> L, a, b, ita_deg, n_px\ncg.measure.colour(image)\n',
             'measure.colour: offered by system text, not an api.json measure'),
            (H.REGISTRY_REL, 'SPECS = {\n', "SPECS = {\n    'measure.extra': dict(kind='x', status='built'),\n",
             'measure.extra: in the registry, not an api.json measure'),
        ]
        for i, (rel, old, new, want) in enumerate(cases):
            r = self.root(f'p{i}')
            self.edit(r, rel, old, new)
            self.assertEqual(H.measures_problems(r), [want], want)
            rc, out = self.cli(r)
            self.assertEqual((rc, out), (1, want + '\n'), want)

    def test_anything_unreadable_fails_closed(self):
        r = self.root('u0')
        os.remove(os.path.join(r, H.SYSTEM_REL))
        self.assertRegex(' '.join(H.measures_problems(r)), r'^unreadable \(FileNotFoundError\)')
        r = self.root('u1')
        os.remove(os.path.join(r, H.TREE_REL, 'measure.py'))
        self.assertEqual(H.measures_problems(r), [f'{H.TREE_REL}: no measure.py'])
        r = self.root('u2')
        self.edit(r, H.REGISTRY_REL, "tiers=_ALL, status='built', layout='flat',\n                          keys=_LIGHT_KEYS",
                  "tiers=_ALL, status=STATUSES[1], layout='flat',\n                          keys=_LIGHT_KEYS")
        self.assertRegex(' '.join(H.measures_problems(r)), r'^unreadable \(ValueError\).*measure.light: status is not')
        r = self.root('u3')
        self.edit(r, H.REGISTRY_REL, "tiers=_ALL, status='built', layout='flat',\n                          keys=_LIGHT_KEYS",
                  "tiers=_ALL, status='built_soon', layout='flat',\n                          keys=_LIGHT_KEYS")
        self.assertRegex(' '.join(H.measures_problems(r)), r'^unreadable \(ValueError\)')
        r = self.root('u4')
        os.remove(os.path.join(r, H.API_REL))
        self.assertRegex(' '.join(H.measures_problems(r)), r'^unreadable \(FileNotFoundError\)')
        r = self.root('u5')
        self.edit(r, H.REGISTRY_REL, 'SPECS = {\n', 'SPECS = dict(SPECS0)\nSPECS1 = {\n')
        self.assertRegex(' '.join(H.measures_problems(r)), r'^unreadable \(ValueError\).*no single SPECS dict')
        empty = os.path.join(self.tmp, 'empty')
        os.makedirs(empty)
        self.assertRegex(' '.join(H.measures_problems(empty)), r'^unreadable')
        self.assertEqual(self.cli(empty)[0], 1)


if __name__ == '__main__':
    sys.exit(T.main(sys.modules[__name__]))
