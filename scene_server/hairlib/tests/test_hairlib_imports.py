"""Ruling Q3 and final-check finding 6 (PREREG P16 section 1.1): hairlib imports no bpy and no other module of the
repository. chargen P16.

  python3 -I scene_server/hairlib/tests/test_hairlib_imports.py        exit 0 = pass, 1 = fail

Each module of hairlib, bwrite.py and loader.py included, is imported in a FRESH interpreter (python -I, nothing else
loaded) through the one loader (hairlib/loader.py load(); ROOT never goes on sys.path), which then lists sys.modules.
bwrite.py imports bpy, so its probe first puts a stub bpy (and mathutils) in sys.modules. Modules are identified by
FILE PATH, not by name (review NIT 14): the worker imports its modules flat ('digest', 'cache', 'worker'), and a
generator process already holds the legacy modules, so a name test would miss them. A module fails the check when its
file lies under the repository root but not under scene_server/hairlib/ (scene_server's other files, mh_*, h1*,
harness/, design/, ...), except design/primitives/serverlib/licence_guard.py, which catalogue.py loads at import by
that path (PREREG L-a'); or when it is the real bpy, bpy.* or mathutils.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PKG))
MODULES = sorted(f[:-3] for f in os.listdir(PKG) if f.endswith('.py'))
ALLOWED = ('design/primitives/serverlib/licence_guard.py',)

PROBE = r'''
import importlib, importlib.util, json, os, sys, types
stubs = {{}}
if {stub!r}:
    for n in ('bpy', 'mathutils'):
        stubs[n] = types.ModuleType(n)
        sys.modules[n] = stubs[n]
spec = importlib.util.spec_from_file_location('scene_server_hairlib_loader', {loader!r})
ld = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ld)
ld.load()
if {mod!r} != 'scene_server.hairlib':
    importlib.import_module({mod!r})
root = os.path.realpath({root!r}) + os.sep
hl = os.path.join(root, 'scene_server', 'hairlib') + os.sep
allowed = [os.path.join(root, a) for a in {allowed!r}]
bad = []
for m, v in sorted(sys.modules.items()):
    if m in stubs and v is stubs[m]:
        continue
    f = getattr(v, '__file__', None)
    rf = os.path.realpath(f) if isinstance(f, str) else ''
    if m == 'bpy' or m.startswith('bpy.') or m == 'mathutils' or m.startswith('mathutils.') \
            or (rf.startswith(root) and not rf.startswith(hl) and rf not in allowed):
        bad.append(m + ('' if not rf else ' (' + rf + ')'))
print(json.dumps(bad))
'''


def main():
    fails = []
    for name in MODULES:
        mod = 'scene_server.hairlib' if name == '__init__' else f'scene_server.hairlib.{name}'
        code = PROBE.format(root=ROOT, mod=mod, stub=name == 'bwrite', allowed=ALLOWED,
                            loader=os.path.join(PKG, 'loader.py'))
        r = subprocess.run([sys.executable, '-I', '-B', '-c', code], capture_output=True, text=True, cwd='/')
        bad = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else ['<import failed>']
        ok = not bad
        print(('PASS ' if ok else 'FAIL ') + f'Q3 {mod} loads no bpy and no module of the repository outside hairlib'
              + ('' if ok else f'  [{bad} {r.stderr.strip()[-400:]}]'))
        if not ok:
            fails.append(mod)
    print(f'{len(fails)} failed' if fails else 'all passed')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
