"""P12: S41's static check over every measure file (frozen and new), the scanner's own bad forms, and the rules that
keep P12's new code off the frozen files' writers. Plain Python.

    python -I -B scene_server/tests/m2_static_test.py
"""
import ast
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_common as C  # noqa: E402
from measure import s41  # noqa: E402

MEASURE = os.path.join(C.SS, 'measure')
NEW = ('pins.py', 'rules.py', 'registry.py', 'service.py', 'client.py', 's41.py')


class S41(unittest.TestCase):
    def test_measure_tree_clean(self):
        self.assertEqual(s41.problems([MEASURE]), [])
        names = sorted(os.path.basename(f) for f in s41.files([MEASURE]))
        for f in NEW + ('__init__.py', 'colour.py', 'hair.py', 'iris.py', 'lab.py', 'mp.py', 'objindex.py',
                        'shape.py'):
            self.assertIn(f, names)

    def test_bad_forms_caught(self):
        bad = ['import insightface', 'import onnxruntime as ort', 'from insightface.app import FaceAnalysis',
               'from onnxruntime import InferenceSession', 'from harness import compare',
               'from harness.compare import load', 'import harness.compare', 'import compare',
               'from compare import FaceID', 'from . import compare', '__import__("onnxruntime")',
               'import importlib\nimportlib.import_module("insightface.app")', 'x = compare.FaceID()',
               'y = FaceID', 'p = "assets/models/buffalo_l/w600k_r50.onnx"', 'z = "dl_buffalo.zip"',
               'import importlib\nm = importlib.import_module(name)']
        for src in bad:
            self.assertTrue(s41.source_problems(src), src)

    def test_good_forms_pass(self):
        good = ['import mediapipe as mp', 'from . import lab', 'import cv2', '"""buffalo_l is never loaded"""',
                'def f():\n    """no insightface here (docstring)"""\n    return 1', 'from measure import rules']
        for src in good:
            self.assertEqual(s41.source_problems(src), [], src)

    def test_computed_import_only_in_service(self):
        """Review SHOULD 5: the allow-list matches the full path from the repository root, for named rules only."""
        src = 'import importlib\ndef prepare(name):\n    return importlib.import_module(name)'
        self.assertTrue(s41.source_problems(src, 'other.py'))
        self.assertTrue(s41.source_problems(src, 'service.py'))
        self.assertEqual(s41.source_problems(src, 'scene_server/measure/service.py', ('computed_import',)), [])
        self.assertEqual(s41.ALLOW, {'scene_server/measure/service.py': ('computed_import',),
                                     'scene_server/measure/__init__.py': ('guard',),
                                     'scene_server/measure/client.py': ('spawn',),
                                     'scene_server/measure/shape.py': ('spawn_in_freeze',)})
        self.assertEqual(s41.relpath(os.path.join(MEASURE, 'service.py')), 'scene_server/measure/service.py')
        other = C.inside(os.path.join(C.TMP(), 's41_elsewhere', 'service.py'))   # a service.py elsewhere: no pass
        os.makedirs(os.path.dirname(other), exist_ok=True)
        with open(other, 'w') as f:
            f.write(src)
        self.assertTrue(s41.problems([other]))
        for alias in ('import importlib\nim = importlib.import_module\nm = im(name)',
                      'import importlib\nm = importlib.import_module(name, package="x")',
                      'import importlib\nm = getattr(importlib, "import_module")(name)'):
            self.assertTrue(s41.source_problems(alias, 'scene_server/measure/service.py', ('computed_import',)),
                            alias)

    def test_review_bypass_forms(self):
        """Review SHOULD 5: each of the reviewer's 11 forms is flagged on its own rule (a neutral module name, so the
        onnxruntime/insightface string rule does not do the work)."""
        forms = {
            'alias import_module': 'import importlib\nim = importlib.import_module\nm = im(NAME)',
            'from-import alias': 'from importlib import import_module as im\nm = im(NAME)',
            'getattr loader': 'import importlib\nm = getattr(importlib, "import_module")(NAME)',
            'exec string': 'exec(SRC)',
            'eval string': 'eval(SRC)',
            'importlib.util spec': 'import importlib\ns = importlib.util.find_spec(NAME)\n'
                                   'm = importlib.util.module_from_spec(s)',
            'runpy': 'import runpy\nrunpy.run_module(NAME)',
            'ctypes lib': 'import ctypes\nctypes.CDLL(LIB)',
            'builtins dict': 'm = __builtins__["__import__"](NAME)',
            'meta_path pop': 'import sys\nsys.meta_path.pop(0)',
            'pkgutil': 'import pkgutil\nl = pkgutil.resolve_name(NAME)',
        }
        for k, src in forms.items():
            got = s41.source_problems(src, 'body.py')
            self.assertTrue(got, k)
            self.assertFalse(any('onnxruntime' in g or 'insightface' in g for g in got), (k, got))
        more = ['compile(SRC, "x", "exec")', 'import builtins\nbuiltins.exec(SRC)', 'f = exec', 'f = eval',
                'from ctypes import CDLL', 'import ctypes.util', 'import sys\nsys.meta_path.insert(0, X)',
                'import sys\nsys.meta_path[:] = []', 'import sys\nmp = sys.meta_path',
                'import sys\ndel sys.path_hooks[0]', 'import sys\nsys.path_importer_cache.clear()',
                'from sys import meta_path', 'import importlib\nimportlib.reload(m)', 'import importlib.machinery',
                'import zipimport', 'x = getattr(obj, name)', 'setattr(obj, name, 1)', 'g = globals()',
                'v = vars(m)', 'd = m.__dict__', 's = "onnxruntime"', 's = "insightface.app"', 'k = "find_spec"',
                'from importlib import *', 'import os as exec']
        for src in more:
            self.assertTrue(s41.source_problems(src, 'body.py'), src)

    def test_review_round2_evasions(self):
        """Review round 2, SHOULD B: the four forms, each flagged by the new rule (neutral names; nothing loads)."""
        forms = {'getattr alias': ('import importlib\ng = getattr\nm = g(importlib, "imp" + "ort_x")', 'bare getattr'),
                 'reduce(getattr)': ('import functools, importlib\nm = functools.reduce(getattr, parts, importlib)',
                                     'bare getattr'),
                 'attrgetter': ('import operator, sys\noperator.attrgetter("meta_" + "path")(sys).pop(0)',
                                'attrgetter with a computed argument'),
                 'default argument': ('def f(x, g=getattr):\n    return g(x, n)', 'bare getattr')}
        for k, (src, rule) in forms.items():
            got = s41.source_problems(src, 'body.py')
            self.assertTrue(any(rule in g for g in got), (k, got))
        for src in ('from operator import methodcaller\nm = methodcaller(n)', 's = setattr', 'd = [delattr]',
                    'import operator\ng = operator.attrgetter(name="x")'):
            self.assertTrue(s41.source_problems(src, 'body.py'), src)
        self.assertEqual(s41.source_problems('import operator\ng = operator.attrgetter("a", "b")', 'body.py'), [])

    def test_process_starts_flagged(self):
        for src in ('import subprocess', 'import multiprocessing as mp', 'from multiprocessing import Pool',
                    'import pty', 'from concurrent.futures import ProcessPoolExecutor', 'import os\nos.system(c)',
                    'import os\nos.popen(c)', 'import os\npid = os.fork()', 'import os\nos.spawnv(0, p, a)',
                    'import os\nos.execv(p, a)', 'import os\nos.execlp(p, a)', 'import os\nos.posix_spawn(p, a, e)',
                    'from os import system', 'from os import execve'):
            self.assertTrue(s41.source_problems(src, 'body.py'), src)
        self.assertEqual(s41.source_problems('import os\nos.getpid()\nos._exit(1)\nimport platform\n'
                                             'platform.system()', 'body.py'), [])
        self.assertEqual(s41.source_problems('import subprocess\nimport os\nos.killpg(1, 9)',
                                             'scene_server/measure/client.py', ('spawn',)), [])
        frz = 'def freeze():\n    import subprocess\ndef other():\n    import subprocess'
        got = s41.source_problems(frz, 'scene_server/measure/shape.py', ('spawn_in_freeze',))
        self.assertEqual(len(got), 1)
        self.assertIn(':4:', got[0])
        self.assertEqual(s41.ALLOW['scene_server/measure/client.py'], ('spawn',))
        self.assertEqual(s41.ALLOW['scene_server/measure/shape.py'], ('spawn_in_freeze',))

    def test_computed_import_only_in_prepare(self):
        """Review round 2, n1: in service.py the computed import passes only inside the top-level prepare()."""
        ok = 'import importlib\ndef prepare(n):\n    return importlib.import_module(n)'
        self.assertEqual(s41.source_problems(ok, 'scene_server/measure/service.py', ('computed_import',)), [])
        for bad in ('import importlib\ndef other(n):\n    return importlib.import_module(n)',
                    'import importlib\nm = importlib.import_module(n)',
                    'import importlib\nclass K:\n    def prepare(self, n):\n        return importlib.import_module(n)',
                    ok + '\ndef again(n):\n    return importlib.import_module(n)'):
            self.assertTrue(s41.source_problems(bad, 'scene_server/measure/service.py', ('computed_import',)), bad)

    def test_freeze_called_nowhere(self):
        """shape.freeze() (frozen; the only place a measure file may start a process) is never called by any
        measure file."""
        for f in s41.files([MEASURE]):
            tree = ast.parse(open(f).read())
            for n in ast.walk(tree):
                if isinstance(n, ast.Call):
                    fn = n.func
                    name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, 'id', None)
                    self.assertNotEqual(name, 'freeze', f)

    def test_reads_and_harmless_forms_pass(self):
        good = ['import re\nR = re.compile("x")', 'import sys\nok = any(type(f) for f in sys.meta_path)',
                'import sys\nfor f in sys.meta_path:\n    pass', 'x = getattr(obj, "tx", None)',
                'import importlib.abc', 'def find_spec(self, name):\n    return None',
                '"""onnxruntime is never loaded (docstring)"""']
        for src in good:
            self.assertEqual(s41.source_problems(src, 'body.py'), [], src)

    def test_guard_rule_only_for_the_frozen_guard(self):
        src = 'import sys\nDENY = ("onnxruntime", "insightface")\nsys.meta_path.insert(0, X)'
        self.assertTrue(s41.source_problems(src, 'body.py'))
        self.assertEqual(s41.source_problems(src, 'scene_server/measure/__init__.py', ('guard',)), [])
        self.assertTrue(s41.source_problems('s = "onnxruntime_gpu"', 'x', ('guard',)))

    def test_buffalo_absent_from_test_assets(self):
        for root in (C.inside(os.path.join(C.TMP(), 'assets_s41')),):
            os.makedirs(os.path.join(root, 'models', 'mediapipe'), exist_ok=True)
            for d, dirs, fs in os.walk(root):
                self.assertFalse(any('buffalo' in x for x in dirs + fs))


class NewCodeRules(unittest.TestCase):
    """R-3: new files never write into the frozen package; shape.freeze() (it writes data/ from D: paths) is never
    called; nothing imports harness/."""

    def calls(self, f):
        tree = ast.parse(open(os.path.join(MEASURE, f)).read())      # f: a measure/ name or an absolute path
        out = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Call):
                fn = n.func
                out.append(fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, 'id', None))
        return out

    def test_no_freeze_call(self):
        for f in NEW:
            self.assertNotIn('freeze', self.calls(f), f)
        for f in sorted(os.listdir(C.TESTS)):
            if f.startswith('m2_') and f.endswith('.py'):
                self.assertNotIn('freeze', self.calls(os.path.join(C.TESTS, f)), f)

    def test_no_writes_in_new_service_code(self):
        """The service and its rules open files read-only (the frozen package is never written)."""
        for f in ('service.py', 'rules.py', 'registry.py', 'pins.py', 's41.py'):
            tree = ast.parse(open(os.path.join(MEASURE, f)).read())
            for n in ast.walk(tree):
                if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'open':
                    mode = n.args[1].value if len(n.args) > 1 and isinstance(n.args[1], ast.Constant) else 'r'
                    for kw in n.keywords:
                        if kw.arg == 'mode' and isinstance(kw.value, ast.Constant):
                            mode = kw.value.value
                    self.assertNotIn('w', mode, f)
                    self.assertNotIn('a', mode, f)

    def test_no_home_paths_in_new_files(self):
        """No home path, user name or D: path in the service code (rules.PATH_MARKS names the bare prefixes)."""
        import re
        for f in NEW:
            src = open(os.path.join(MEASURE, f)).read()
            for pat in (r'/home/\w', r'/mnt/[a-z]/\w', r'~/\w', r'/Users/\w'):
                self.assertIsNone(re.search(pat, src), (f, pat))


if __name__ == '__main__':
    unittest.main()
