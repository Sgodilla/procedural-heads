"""The R6 gate (coordinator ruling, 16 Nov 2026: P16 lands on main although PREREG P16's R6 failed in run
p16f_20261116b). chargen P16. No Blender, no Epic data.

  python3 -I scene_server/hairlib/tests/test_r6_gate.py        exit 0 = every check passed, 1 = a check failed

  G1  R6_STATUS is the constant 'FAIL p16f_20261116b', assigned once in hairlib/__init__.py, which reads no file
  G2  counted_run(): a non-empty $CHARGEN_PREREG_ID, $CHARGEN_COUNTED_RUN other than '' or '0', and the R2 inputs in
      frozen mode (explicit, or implied by $R2_INPUTS without a pin) or an unknown mode are counted; dev, test and an
      empty environment are not
  G3  the counted refusal: r6_gate('stable_v1') raises R6Refused in every counted reading, names R6_STATUS and the
      reason, and logs nothing
  G4  the dev pass with the logged status: r6_gate('stable_v1') in a dev run returns groom_builder and r6_status and
      logs R6_STATUS once per process
  G5  legacy unchanged: r6_gate('legacy') in a counted run passes with r6_status None and logs nothing; any other
      version raises ValueError
  G6  a PASS status opens the gate for counted runs; r6_passed() takes only 'PASS <run id>'
  G7  reading and recording never refuse: builder_version() in a counted run still returns 'stable_v1'
"""
import ast
import importlib.util
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PKG))
_spec = importlib.util.spec_from_file_location('scene_server_hairlib_loader', os.path.join(PKG, 'loader.py'))
_ld = importlib.util.module_from_spec(_spec)
sys.modules['scene_server_hairlib_loader'] = _ld
_spec.loader.exec_module(_ld)
hairlib = _ld.load()                    # the one loader; the repository root never goes on sys.path

FAILS = []
STATUS = 'FAIL p16f_20261116b'
COUNTED = ({'CHARGEN_PREREG_ID': 'PREREG_TEST'}, {'CHARGEN_COUNTED_RUN': '1'}, {'CHARGEN_COUNTED_RUN': 'yes'},
           {'R2_INPUTS_MODE': 'frozen'}, {'R2_INPUTS': '/x'}, {'R2_INPUTS_MODE': 'bogus'},
           {'R2_INPUTS': '/x', 'R2_INPUTS_PIN': 'p', 'R2_INPUTS_MODE': 'frozen'})
NOT_COUNTED = ({}, {'CHARGEN_PREREG_ID': ''}, {'CHARGEN_COUNTED_RUN': '0'}, {'CHARGEN_COUNTED_RUN': ''},
               {'R2_INPUTS_MODE': 'dev'}, {'R2_INPUTS_MODE': 'test'}, {'R2_INPUTS': '/x', 'R2_INPUTS_PIN': 'p'},
               {'R2_INPUTS': '', 'R2_INPUTS_PIN': '', 'R2_INPUTS_MODE': ''})


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))
    if not ok:
        FAILS.append(name)


def gate(version, env):
    """(result or exception, log text) of one r6_gate call with a fresh once-per-process log."""
    hairlib._R6_LOGGED.clear()
    out = io.StringIO()
    try:
        r = hairlib.r6_gate(version, env=env, out=out)
    except Exception as e:                  # noqa: BLE001 (the test records which exception)
        r = e
    return r, out.getvalue()


def g1():
    src = open(os.path.join(PKG, '__init__.py')).read()
    tree = ast.parse(src)
    assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'R6_STATUS'
                                                                         for t in n.targets)]
    const = len(assigns) == 1 and isinstance(assigns[0].value, ast.Constant) and assigns[0].value.value == STATUS
    others = [n.lineno for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign))
              and n not in assigns and any(isinstance(t, ast.Name) and t.id == 'R6_STATUS'
                                           for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree)
                                                                         if isinstance(n, ast.Attribute)}
    imports = sorted({a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                      for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)})
    readers = sorted(names & {'open', 'read', 'read_text', 'read_bytes', 'load', 'loads', 'fromfile', 'genfromtxt',
                              'loadtxt', 'Path', 'io', 'json', 'pathlib', 'np', 'numpy'})
    check('G1 R6_STATUS is the constant FAIL p16f_20261116b, assigned once; __init__.py reads no file',
          const and not others and hairlib.R6_STATUS == STATUS and imports == ['os', 'sys'] and not readers,
          f'const {const} others {others} imports {imports} readers {readers}')


def g2():
    bad = [e for e in COUNTED if not hairlib.counted_run(e)] + [e for e in NOT_COUNTED if hairlib.counted_run(e)]
    check('G2 counted_run: PREREG id, counted flag, R2 frozen / implied frozen / unknown mode count; dev, test, empty '
          'do not', not bad, str(bad))


def g3():
    bad = []
    for e in COUNTED:
        r, log = gate('stable_v1', e)
        if not (isinstance(r, hairlib.R6Refused) and STATUS in str(r) and hairlib.counted_run(e) in str(r)) or log:
            bad.append((e, repr(r)[:120], log))
    check('G3 the counted refusal: stable_v1 raises R6Refused naming R6_STATUS and the reason, logs nothing',
          not bad and issubclass(hairlib.R6Refused, RuntimeError), str(bad))


def g4():
    bad = []
    for e in NOT_COUNTED:
        r, log = gate('stable_v1', e)
        if r != {'groom_builder': 'stable_v1', 'r6_status': STATUS} or STATUS not in log \
                or 'dev or exploratory' not in log or log.count('\n') != 1:
            bad.append((e, repr(r)[:120], log))
    hairlib._R6_LOGGED.clear()
    out = io.StringIO()
    hairlib.r6_gate('stable_v1', env={}, out=out)
    hairlib.r6_gate('stable_v1', env={}, out=out)
    once = out.getvalue().count(STATUS) == 1
    check('G4 the dev pass: stable_v1 returns groom_builder and r6_status and logs R6_STATUS, once per process',
          not bad and once, f'{bad} once {once}')


def g5():
    bad = []
    for e in COUNTED + NOT_COUNTED:
        r, log = gate('legacy', e)
        if r != {'groom_builder': 'legacy', 'r6_status': None} or log:
            bad.append((e, repr(r)[:120], log))
    odd = []
    for v in ('stable', 'STABLE_V1', None, '', 1):
        r, log = gate(v, {})
        if not isinstance(r, ValueError) or log:
            odd.append((v, repr(r)[:80]))
    check('G5 legacy unchanged: legacy passes everywhere with r6_status None and no log; other versions ValueError',
          not bad and not odd, f'{bad} {odd}')


def g6():
    old = hairlib.R6_STATUS
    try:
        hairlib.R6_STATUS = 'PASS p16f_test'
        res = [gate('stable_v1', e) for e in COUNTED]
        ok = all(r == {'groom_builder': 'stable_v1', 'r6_status': 'PASS p16f_test'} and 'PASS p16f_test' in log
                 and 'a counted run' in log for r, log in res)
    finally:
        hairlib.R6_STATUS = old
    words = {'PASS p16f_x': True, 'PASS': False, 'PASSED p16f_x': False, 'FAIL p16f_x': False, 'PASS a b': False,
             'pass p16f_x': False, None: False, 3: False}
    wrong = [w for w, want in words.items() if hairlib.r6_passed(w) is not want]
    check('G6 a PASS status opens the gate for counted runs; r6_passed takes only "PASS <run id>"',
          ok and not wrong and hairlib.R6_STATUS == old, f'{res[:2]} wrong {wrong}')


def g7():
    saved = {k: os.environ.get(k) for k in ('CHARGEN_PREREG_ID', 'CHARGEN_COUNTED_RUN')}
    try:
        os.environ['CHARGEN_PREREG_ID'] = 'PREREG_TEST'
        os.environ['CHARGEN_COUNTED_RUN'] = '1'
        v = hairlib.builder_version({'groom_builder': 'stable_v1'})
        rec = {'groom_builder': v, 'r6_status': hairlib.R6_STATUS}
        ok = v == 'stable_v1' and rec['r6_status'] == STATUS and bool(hairlib.counted_run())
    except Exception as e:                  # noqa: BLE001
        ok, rec = False, repr(e)
    finally:
        for k, v0 in saved.items():
            if v0 is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v0
    check('G7 reading and recording never refuse: builder_version in a counted run returns stable_v1', ok, str(rec))


def main():
    for t in (g1, g2, g3, g4, g5, g6, g7):
        t()
    print(f'{len(FAILS)} failed' if FAILS else 'all passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
