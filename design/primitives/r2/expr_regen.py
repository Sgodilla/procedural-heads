"""What moves with the expression switch: the generated files and the pins that follow them.

    python -I -B design/primitives/r2/expr_regen.py --check     say which of them do not fit this tree's switch
    python -I -B design/primitives/r2/expr_regen.py --write     write them for this tree's switch (expr_switch.ON)

Four things follow the switch and one more follows the oracle:
  design/primitives/r2/system_r3a_code.txt     families_r3a.system_text_r3a()
  design/primitives/proto/chargen_r3a/         help_r3a.build()
  runner/r3a_pins.py SYSTEM_PINS_R3A           the sha256 of the system text
  scene_server/backend.py R3A_BUILT            with 'expr' when the switch is on (checked here, never written)
  runner/r3a_pins.py ORACLE_MODEL_R3A          the sha8 of r2/oracle_r2.py (its expression stage comes with the switch
                                               patch; checked and written here like the system pin)
The switch patch is the tree after `--write` with ON = True; with ON = False `--check` passes on the tree as it was.
Run from any folder; the temp folder must not be under the data folder's guarded paths (as for every r2 tool).
"""
import argparse
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
PINS = os.path.join(ROOT, 'runner', 'r3a_pins.py')
BACKEND = os.path.join(ROOT, 'scene_server', 'backend.py')
SYSTEM_RE = re.compile(r"(SYSTEM_PINS_R3A = \{'system_r3a_code.txt': ')([0-9a-f]{64})('\})")
ORACLE_RE = re.compile(r"(ORACLE_MODEL_R3A = 'oracle_r2:)([0-9a-f]{8})(')")
BUILT_RE = re.compile(r"^R3A_BUILT = default_built\(\{'kind': 'mh'\}\) \+ \(([^)]*)\)", re.M)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def run(write):
    sys.path.insert(0, os.path.dirname(HERE))
    from r2 import families_r3a as F
    from r2 import expr_switch as XS
    H = F.H
    probs = []
    text = F.system_text_r3a().encode('utf-8')
    with open(F.SYSTEM_PATH, 'rb') as f:
        have = f.read()
    if have != text:
        probs.append('system_r3a_code.txt is not the switch\'s text')
        if write:
            with open(F.SYSTEM_PATH, 'wb') as f:
                f.write(text)
    view = H.check()
    if view:
        probs.append(f'proto/chargen_r3a/ is not the switch\'s view ({", ".join(view)[:120]})')
        if write:
            H.write()
    with open(PINS, encoding='utf-8') as f:
        pins = f.read()
    new = pins
    for rx, want, what in ((SYSTEM_RE, hashlib.sha256(text).hexdigest(), 'SYSTEM_PINS_R3A'),
                           (ORACLE_RE, sha(os.path.join(HERE, 'oracle_r2.py'))[:8], 'ORACLE_MODEL_R3A')):
        m = rx.search(new)
        if m is None or len(rx.findall(new)) != 1:
            raise SystemExit(f'runner/r3a_pins.py: {what} is not found once in its usual form')
        if m.group(2) != want:
            probs.append(f'{what} is {m.group(2)[:12]}, the file gives {want[:12]}')
            new = new[:m.start(2)] + want + new[m.end(2):]
    if write and new != pins:
        with open(PINS, 'w', encoding='utf-8') as f:
            f.write(new)
    with open(BACKEND, encoding='utf-8') as f:
        m = BUILT_RE.search(f.read())
    built = [x.strip().strip('\'"') for x in m.group(1).split(',') if x.strip()] if m else None
    if built is None or ('expr' in built) != bool(XS.ON):
        probs.append(f'scene_server/backend.py R3A_BUILT is {built} with the switch {"on" if XS.ON else "off"} '
                     f'(this line is changed by hand, in the switch patch)')
    if write:
        F.system_r3a()                              # the written text passes its own checks (R-1 scan, measures)
    return XS.ON, probs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', action='store_true')
    g.add_argument('--write', action='store_true')
    a = ap.parse_args()
    on, probs = run(a.write)
    state = 'on' if on else 'off'
    if a.write:
        print(f'expressions {state}: wrote ' + ('; '.join(probs) if probs else 'nothing (all in place)'))
        left = [p for p in probs if 'R3A_BUILT' in p]
        sys.exit(1 if left else 0)
    print(f'expressions {state}: ' + ('; '.join(probs) if probs else 'OK'))
    sys.exit(1 if probs else 0)
