"""hairlib: the groom builders that the generator (mh_character) and the scene server share. chargen P16 (BUILD_PLAN M3;
PREREG agent_tmp/p16_groom/PREREG_P16_groom_draft2.md; rulings in R2_RULINGS_2026-11-14.md, "P16 phase 1 back", 16:02).

VERSIONS. Every groom call carries 'groom_builder' = 'legacy' or 'stable_v1'. A missing field is 'legacy':
the old generator code, kept exactly as it is, so every old trace replays byte-equal. Everything in this package is
'stable_v1'; the server serves 'stable_v1' only.

IMPORTS. The core modules (everything here except bwrite.py) import the standard library and numpy only:
no bpy and no other scene_server module. tests/test_hairlib_imports.py checks this in a fresh process. "Moved" code is
copied in unchanged and proved byte-equal with the legacy original (rule R1).

MODULES
  rng        per-strand-id random draws (D1): full-count draws, one stream per (seed, part tag, group tag)
  surface    (triangle, barycentric) points on a fixed topology (D3), area-weighted sampling on a REFERENCE head,
             interpolated vertex normals, nearest queries with (distance, index) tie-breaks (D4)
  lashroots  lash cards: card ids, rule (c')'s continuous pivot per card (softmin over the card's vertices by the
             clamped exact signed distance to the outer skin), linear scaling about it

THE R6 GATE (coordinator ruling, 16 Nov 2026: P16 lands on main although PREREG P16's R6 failed in run p16f_20261116b).
R6_STATUS is that result, written here as a constant; nothing is read from a file. r6_gate() runs where a groom is
BUILT (mh_character's _builder() at every groom tool call; the server's worker must call it too when it serves
stable_v1): a counted run (counted_run()) that builds a stable_v1 groom raises R6Refused while R6_STATUS is not PASS; a
dev or exploratory run builds it and logs R6_STATUS on stderr, once per process. 'legacy' passes untouched: no log, no
refusal, and mh_character does not even import hairlib for it (M20). Reading the version (builder_version) and
RECORDING it (a driver writing groom_builder 'stable_v1' with R6_STATUS beside it) never refuse.
"""
import os
import sys

LEGACY = 'legacy'
STABLE_V1 = 'stable_v1'
VERSIONS = (LEGACY, STABLE_V1)
FIELD = 'groom_builder'

R6_STATUS = 'FAIL p16f_20261116b'      # PREREG P16 R6, run p16f_20261116b (coordinator ruling 16 Nov 2026); PASS needs a reviewed change
COUNTED_PREREG_ENV = 'CHARGEN_PREREG_ID'    # a non-empty PREREG id: the run is counted under that PREREG
COUNTED_FLAG_ENV = 'CHARGEN_COUNTED_RUN'    # any value but '' or '0': a counted run
R2_ENV_ROOT, R2_ENV_PIN, R2_ENV_MODE = 'R2_INPUTS', 'R2_INPUTS_PIN', 'R2_INPUTS_MODE'   # design/primitives/r2/r2_inputs.py
_R6_LOGGED = []


class R6Refused(RuntimeError):
    """A counted run asked to build a stable_v1 groom while R6_STATUS is not PASS."""


def r6_passed(status=None):
    """True only for 'PASS <run id>' (R6_STATUS when status is None)."""
    s = R6_STATUS if status is None else status
    parts = s.split() if isinstance(s, str) else []
    return len(parts) == 2 and parts[0] == 'PASS'


def counted_run(env=None):
    """Why this process is a counted run, as text ('' = it is not): a non-empty $CHARGEN_PREREG_ID, $CHARGEN_COUNTED_RUN
    set to anything but '' or '0', or the R2 inputs' mode (r2_inputs.chosen_mode's rule, restated: $R2_INPUTS_MODE if
    set, else dev when neither $R2_INPUTS nor $R2_INPUTS_PIN is set, test when $R2_INPUTS_PIN is, frozen otherwise)
    being anything but dev or test: frozen, R3a's counted mode, and any unknown value (fail closed)."""
    e = os.environ if env is None else env
    why = []
    if e.get(COUNTED_PREREG_ENV):
        why.append(f'${COUNTED_PREREG_ENV}={e[COUNTED_PREREG_ENV]!r}')
    if e.get(COUNTED_FLAG_ENV, '') not in ('', '0'):
        why.append(f'${COUNTED_FLAG_ENV}={e[COUNTED_FLAG_ENV]!r}')
    root, pin, mode = e.get(R2_ENV_ROOT) or None, e.get(R2_ENV_PIN) or None, e.get(R2_ENV_MODE) or None
    if mode is None:
        mode = 'dev' if root is None and pin is None else ('test' if pin else 'frozen')
    if mode not in ('dev', 'test'):
        why.append(f'R2 inputs mode {mode!r}')
    return ', '.join(why)


def r6_gate(version, env=None, out=None):
    """The R6 gate for one groom build of `version` (a builder_version reading). 'legacy': returns {FIELD: 'legacy',
    'r6_status': None}, logs nothing, never refuses. 'stable_v1': in a counted run raises R6Refused unless R6_STATUS is
    PASS; otherwise logs R6_STATUS (to `out`, default stderr; once per process) and returns {FIELD: 'stable_v1',
    'r6_status': R6_STATUS}. Any other value raises ValueError."""
    if version == LEGACY:
        return {FIELD: LEGACY, 'r6_status': None}
    if version != STABLE_V1:
        raise ValueError(f'{FIELD} {version!r} is not one of {VERSIONS}')
    why = counted_run(env)
    if why and not r6_passed():
        raise R6Refused(f'{FIELD} {STABLE_V1!r} refused in a counted run ({why}): R6_STATUS is {R6_STATUS!r}, not PASS '
                        '(coordinator ruling 16 Nov 2026; dev and exploratory runs may build it)')
    if not _R6_LOGGED:
        _R6_LOGGED.append(R6_STATUS)
        kind = f'a counted run ({why})' if why else 'a dev or exploratory run; counted runs refuse while R6 is not PASS'
        print(f'[hairlib] {FIELD} {STABLE_V1} with R6_STATUS {R6_STATUS!r}: {kind}', file=out or sys.stderr, flush=True)
    return {FIELD: STABLE_V1, 'r6_status': R6_STATUS}


def builder_version(args):
    """The groom-builder version named by one call's arguments (a dict or None): 'legacy' when the field is missing
   . Any other value raises ValueError."""
    if args is not None and not isinstance(args, dict):
        raise TypeError(f'call arguments are a {type(args).__name__}, not a dict')
    v = (args or {}).get(FIELD, LEGACY)
    if not isinstance(v, str) or v not in VERSIONS:
        raise ValueError(f'{FIELD} {v!r} is not one of {VERSIONS}')
    return v
