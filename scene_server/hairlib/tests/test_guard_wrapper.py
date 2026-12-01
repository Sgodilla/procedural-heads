"""L8 (PREREG P16 section 5): the licence guard's wrapper is additive. chargen P16.

  python3 -I scene_server/hairlib/tests/test_guard_wrapper.py        exit 0 = pass, 1 = fail

design/primitives/serverlib/licence_guard.py gains one public read-only function, hair_style_kinds(). The file at the
base commit 1e8c022 (read with git show, GIT_OPTIONAL_LOCKS=0) and the working file are compared:
  W1  every top-level function and class of the base file has byte-equal source in the working file;
  W2  the line diff holds insertions only;
  W3  the inserted top-level definitions are exactly hair_style_kinds, and it returns the guard's own classification.
"""
import ast
import difflib
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
REL = 'design/primitives/serverlib/licence_guard.py'
BASE = '1e8c022'
FAILS = []


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))
    if not ok:
        FAILS.append(name)


def defs(src):
    tree = ast.parse(src)
    return {n.name: ast.get_source_segment(src, n) for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def main():
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    old = subprocess.run(['git', '-C', ROOT, 'show', f'{BASE}:{REL}'], capture_output=True, text=True, env=env, check=True).stdout
    new = open(os.path.join(ROOT, REL), encoding='utf-8').read()
    d_old, d_new = defs(old), defs(new)
    changed = sorted(k for k in d_old if d_new.get(k) != d_old[k])
    check('W1 every function and class of the base guard is byte-equal in the working file', not changed, str(changed))
    sm = difflib.SequenceMatcher(a=old.splitlines(), b=new.splitlines(), autojunk=False)
    ops = sorted({op for op, *_ in sm.get_opcodes() if op != 'equal'})
    check('W2 the diff holds insertions only', ops == ['insert'], str(ops))
    added = sorted(set(d_new) - set(d_old))
    spec = importlib.util.spec_from_file_location('p16_guard_under_test', os.path.join(ROOT, REL))
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    dl, own, msha, _styles = g._hair_styles(g.MANIFEST)
    got = g.hair_style_kinds()
    check('W3 the only addition is hair_style_kinds, returning the guard\'s own classification',
          added == ['hair_style_kinds'] and got == (dict(dl), list(own), msha), str(added))
    print(f'{len(FAILS)} failed' if FAILS else 'all passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
