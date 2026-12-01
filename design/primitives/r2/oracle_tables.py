"""oracle_r2's registered constants: the C5 gate multipliers (K), the printed-noise values and the step gains
(package R2h-a, R3a rulings Q7 of 09:17, the review of 11:38 and fix1b: measured step sizes).

Every number a full-episode cell writes that is not taken from a printed result is one of these, written through
oracle_cells.K, which checks the name and the value here when the cell is written (the G12 rule for cell_formatter's
Lit, extended to new source kinds):
  'k: <step>'                        a C5 multiplier: `if abs(<printed difference>) > K * <printed noise>:`. Source:
                                     PREREG_R3a's k table. Until it is pinned: the stand-in 2.0.
  'noise: <measure>.<key>[.<region>]'  the noise of a measure that prints no noise of its own (light, colour, camera
                                     pose): the residual sd of the measure against known set values on dev faces
                                     (oracle_noise_calib.py; the 11:38 re-ruling: fixed Cycles seeds make repeat
                                     renders identical, so a repeat sd is not the noise). compare_shape prints its own
                                     se_mm, so face gates never use a 'noise:' constant.
  'slope: <call>.<arg> <key>'        a measured step size: how far the measure's <key> moves per unit of the
                                     argument (fix1b, 12:58 ruling: never an assumed size). Source: the conventions
                                     preflight on the real server (oracle_conventions.py), which records each slope
                                     and its se. A correction is base + (wanted - measured) / slope, clipped to the
                                     argument's api range. Stand-ins until pinned: the dev stand-in measures' own
                                     slopes (100 per unit share or gain; 1 per mm or degree).
  'unit: <name>'                     a unit conversion (degrees per turn).
Sources. SOURCES maps a source key to its pin, None until registered: {'path': <JSON file>, 'sha256': <its sha256>}.
A pinned JSON holds {"constants": {name: value}} for exactly the names its key provides (PROVIDES; 'conventions'
provides every 'slope:' name, and its JSON is oracle_conventions.py's result, which must say "passed": true; a slope
must be > 0). load_sources() reads each pinned JSON, checks its sha256 and its names, and loads its values into
CONSTANTS (records which source each came from in PROVENANCE). load_pinned() runs it when this module is imported
unless STANDIN is True (ruled 21 Nov: a dry run writes the pinned numbers too; a pin that is None or does not load
stops the import), so the stand-ins serve only a tree that says STANDIN. problems(frozen) refuses in frozen mode (after the C18
freeze: records may be kept) while STANDIN is True, any pin is None, a pinned file is missing or differs from its
sha256, a pinned JSON does not provide exactly its names, the conventions result did not pass, a preflight result
('noise', 'conventions') does not record an empty 'provenance_changes' (fix1d, N-c: its tree changed during the
run), or any non-unit constant did not come from its pinned JSON.
Choices (16 Nov sclera ruling, rule (d)): CHOICES holds the non-numeric choices the conventions result pins. Only
'sclera_step' so far: the oracle's sclera step, 'linear' in R3a ('cuberoot_gain' needs an absolute sclera L* that
no R3a measure prints). The conventions pin must record it as one of CHOICE_VALUES; one outside R3A_CHOICES is refused
(in every mode), and frozen mode refuses a choice that did not come from the pin.
The stand-in values are placeholders chosen to exercise the gates, not estimates: 2.0 is the C5 default multiplier
the plan names (PLAN_r2_v2 2(a), 2-sd); the noise stand-ins are round numbers; the slope stand-ins are the dev
stand-in measures' own slopes (the real sclera slope is about 34 dL per unit gain near L* 85: P5's review, 12:56).
"""
import hashlib
import json
import math
import numbers
import os

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
# The noise and conventions results were measured on MetaHuman renders, so they are not in the public repository:
# they are read from this folder (set CHARGEN_ORACLE_DATA). The k table is a registered choice and stays in _DATA.
ORACLE_DATA = os.environ.get('CHARGEN_ORACLE_DATA', '/data/chargen_data/oracle_tables')
MEASURED = ('noise', 'conventions')
MISSING = {}                  # source key -> why its file is absent (filled by load_pinned)


class TableMissing(RuntimeError):
    """A constant of a measured table that is not in the data folder was asked for."""


def missing_text(path):
    return (f'{os.path.basename(path)} is not included in the public repo (measured on MetaHuman renders); put it in '
            f'{os.path.dirname(path)} (CHARGEN_ORACLE_DATA)')

STANDIN = False

# Pinned 19 Nov 2026 (PREREG_R3a section 0 pins 2, 7, 8, 9). 'k' re-registered 21 Nov 2026 (R2h-real, ruled 13:0x):
# face multiplier 1.0, the other four 2.0. The 19 Nov table (all five 2.0) was sha256
# 5b2d13c4a0009ee82bdcd163e2f63c7b0a4a08b272b963da2076b24d44ca1a80.
SOURCES = {
    'k': {'path': os.path.join(_DATA, 'k_table_r3a.json'),
          'sha256': '2b9cf218e490634888c185492e5530af9e8e420a17db72f544cc033d5eef7fa5'},
    'noise': {'path': os.path.join(ORACLE_DATA, 'noise_calib_r3a.json'),
              'sha256': '155e02784d74e959e6bae95a14a21b94e38aaa963d27f75db85cd642df5b8f34'},
    'conventions': {'path': os.path.join(ORACLE_DATA, 'conventions_r3a.json'),
                    'sha256': 'e0bba7aa25eaf898761e9a4661384534865f2b8f1687e8da3329107afe34176e'},
}
RUN_KEYS = ('noise', 'conventions')   # the preflight runs: each result must record provenance_changes == [] (fix1d)

class _Constants(dict):
    """CONSTANTS: a lookup of a name whose measured table is missing raises TableMissing (never a stand-in)."""

    def __getitem__(self, name):
        for key, why in MISSING.items():
            if name in PROVIDES.get(key, ()):
                raise TableMissing(f'oracle constant {name!r}: {why}')
        return dict.__getitem__(self, name)


CONSTANTS = _Constants({
    # C5 multipliers (PREREG_R3a k table; stand-in 2.0)
    'k: face.adjust': 2.0,
    'k: env.rotation': 2.0,
    'k: camera.view': 2.0,
    'k: skin.tone_offset': 2.0,
    'k: eyes.sclera': 2.0,
    # printed-noise stand-ins (oracle_noise_calib.py, dev faces)
    'noise: measure.light.key_az_deg': 5.0,
    'noise: measure.camera_pose.yaw_deg': 1.0,
    'noise: measure.compare_colour.de2000.cheeks': 1.0,
    'noise: measure.compare_colour.dL.sclera': 2.0,
    # measured slopes (oracle_conventions.py; stand-ins = the dev stand-in measures' slopes)
    'slope: eyes.set_sclera_brightness.gain dL': 100.0,
    'slope: skin.set_tone_offset.lighter_share dL': 100.0,
    'slope: skin.set_tone_offset.warmer_share db': 100.0,
    'slope: camera.set_view.yaw_deg yaw_deg': 1.0,
    'slope: env.set_hdri.rotation_deg key_az_deg': 1.0,
    **{f'slope: face.adjust_{f}.delta_mm current_mm': 1.0 for f in (
        'jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width', 'eye_height',
        'upper_lip_height', 'lower_lip_height', 'brow_height')},          # oracle_r2.FACE_FEATURES (asserted there)
    # units
    'unit: degrees per turn': 360.0,
    'unit: degrees per half turn': 180.0,
})

KINDS = ('k', 'noise', 'slope', 'unit')
PROVIDES = {
    'k': tuple(n for n in CONSTANTS if n.startswith('k: ')),
    'noise': tuple(n for n in CONSTANTS if n.startswith('noise: ')),
    'conventions': tuple(n for n in CONSTANTS if n.startswith('slope: ')),
}
PROVENANCE = {n: 'standin' for n in CONSTANTS if not n.startswith('unit: ')}
LOADED = {}                   # source key -> sha256 of the JSON loaded into CONSTANTS
CHOICES = {'sclera_step': 'linear'}                                     # stand-in until the conventions pin loads
CHOICE_VALUES = {'sclera_step': ('linear', 'cuberoot_gain')}
R3A_CHOICES = {'sclera_step': ('linear',)}
CHOICE_SOURCE = {'sclera_step': 'standin'}
NOT_IN_R3A = {'sclera_step': 'not available in R3a: no absolute sclera L* is printed'}


def choice_problems(choices):
    """Why a conventions result's 'choices' cannot serve R3a ([] = it can)."""
    if not isinstance(choices, dict):
        return ['source \'conventions\': no choices recorded']
    out = []
    for name, values in CHOICE_VALUES.items():
        v = choices.get(name)
        if v is None:
            out.append(f'source \'conventions\': no {name} choice recorded')
        elif v not in values:
            out.append(f'source \'conventions\': {name} {str(v)[:40]!r} is not one of {values}')
        elif v not in R3A_CHOICES[name]:
            out.append(f'source \'conventions\': {name} {v!r} is {NOT_IN_R3A[name]}')
    return out


def kind_of(name):
    k, sep, rest = str(name).partition(': ')
    return k if sep and rest and k in KINDS else None


def finite(x):
    """A real, finite number: numpy scalars count; bool, numpy bool and numeric text do not."""
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and math.isfinite(float(x))


def file_sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def _read_pin(key, pin):
    """(payload, problems) of one pinned JSON."""
    if not (isinstance(pin, dict) and isinstance(pin.get('path'), str) and isinstance(pin.get('sha256'), str)):
        return None, [f'source pin {key!r} is not {{path, sha256}}']
    try:
        sha = file_sha256(pin['path'])
    except OSError as e:
        return None, [f'source {key!r}: {pin["path"]} cannot be read ({type(e).__name__})']
    if sha != pin['sha256']:
        return None, [f'source {key!r}: sha256 {sha[:12]}... is not the pinned {pin["sha256"][:12]}...']
    with open(pin['path'], 'rb') as f:
        try:
            payload = json.loads(f.read())
        except ValueError:
            return None, [f'source {key!r}: not JSON']
    out = []
    if key == 'conventions' and not (isinstance(payload, dict) and payload.get('passed') is True):
        out.append('source \'conventions\': the conventions preflight did not pass')
    if key in RUN_KEYS and not (isinstance(payload, dict) and payload.get('provenance_changes') == []):
        out.append(f'source {key!r}: the run does not record an unchanged provenance (provenance_changes == [])')
    got = (payload or {}).get('constants') if isinstance(payload, dict) else None
    if not isinstance(got, dict) or sorted(got) != sorted(PROVIDES[key]):
        out.append(f'source {key!r}: provides {sorted(got or {})}, not exactly {sorted(PROVIDES[key])}')
    elif not all(finite(v) for v in got.values()):
        out.append(f'source {key!r}: a value is not a finite number')
    elif key == 'conventions' and not all(float(v) > 0 for v in got.values()):
        out.append('source \'conventions\': a slope is not > 0')
    if key == 'conventions':
        out += choice_problems((payload or {}).get('choices') if isinstance(payload, dict) else None)
    return payload, out


def load_sources(skip_missing=False):
    """Load every pinned JSON into CONSTANTS (after checking its sha256 and names). Returns the problems ([] = all
    pinned sources loaded); unpinned sources are left as they are. skip_missing: a measured table whose file is absent
    is recorded in MISSING instead of reported (its constants then raise TableMissing)."""
    out = []
    for key, pin in SOURCES.items():
        if pin is None:
            continue
        if key in MEASURED and isinstance(pin, dict) and isinstance(pin.get('path'), str) \
                and not os.path.exists(pin['path']):
            if skip_missing:
                MISSING[key] = missing_text(pin['path'])
            else:
                out.append(f'source {key!r}: ' + missing_text(pin['path']))
            continue
        MISSING.pop(key, None)
        payload, probs = _read_pin(key, pin)
        out += probs
        if probs:
            continue
        for n, v in payload['constants'].items():
            CONSTANTS[n] = float(v)
            PROVENANCE[n] = key
        if key == 'conventions':
            for n in CHOICE_VALUES:
                CHOICES[n], CHOICE_SOURCE[n] = (payload.get('choices') or {}).get(n), key
        LOADED[key] = pin['sha256']
    return out


def problems(frozen):
    """Why these tables may not serve a kept record ([] = they may). frozen: r2_inputs is in frozen mode."""
    out = [f'constant {n!r}: kind not one of {KINDS}' for n in CONSTANTS if kind_of(n) is None]
    out += [f'choice {n}: {CHOICES.get(n)!r} is {NOT_IN_R3A[n]}' if CHOICES.get(n) in CHOICE_VALUES[n]
            else f'choice {n}: {str(CHOICES.get(n))[:40]!r} is not one of {CHOICE_VALUES[n]}'
            for n in CHOICE_VALUES if CHOICES.get(n) not in R3A_CHOICES[n]]
    out += [f'constant {n!r}: {v!r} is not a finite number' for n, v in CONSTANTS.items() if not finite(v)]
    if frozen:
        if STANDIN:
            out.append('oracle_tables.STANDIN is True: the K, noise and slope values are stand-ins (dev runs only)')
        out += [f'source pin {k!r} is None' for k, v in SOURCES.items() if v is None]
        out += load_sources()
        for key, pin in SOURCES.items():
            if pin is not None and LOADED.get(key) != pin.get('sha256'):
                out.append(f'source {key!r} is not loaded')
        out += [f'constant {n!r} comes from {src!r}, not its pinned source' for n, src in PROVENANCE.items()
                if src == 'standin' or n not in PROVIDES.get(src, ())]
        out += [f'choice {n} comes from {src!r}, not the conventions pin' for n, src in CHOICE_SOURCE.items()
                if src != 'conventions']
    return sorted(set(out), key=out.index)


STANDIN_VALUES = dict(CONSTANTS)      # the stand-ins as written above, before any pinned source is loaded (tests)


def load_pinned():
    """Dry and frozen runs write the same numbers (R2h-real): unless STANDIN is True, load every
    pinned source now, in every mode, and refuse to go on when one is None or does not load (RuntimeError naming each
    problem).
    True when the pinned values were loaded; False when STANDIN is True (the stand-ins stay, each labelled 'standin'
    in PROVENANCE). Called once, when this module is imported."""
    if STANDIN:
        return False
    probs = [f'source pin {k!r} is None' for k, v in SOURCES.items() if v is None] + load_sources(skip_missing=True)
    if probs:
        raise RuntimeError('oracle_tables: STANDIN is False and the pinned tables did not load: ' + '; '.join(probs))
    return True


load_pinned()
NOT_INCLUDED = dict(MISSING)          # what load_pinned found absent at import (tests skip on these)


def standins_for_missing():
    """Tests only: serve the stand-ins (STANDIN_VALUES, labelled 'standin' in PROVENANCE) for the measured tables
    that are not in the data folder, so the pure tests run without them. Frozen mode still refuses them (problems()
    reports the missing file). Returns the source keys it covered."""
    keys = sorted(MISSING)
    for key in keys:
        for n in PROVIDES[key]:
            dict.__setitem__(CONSTANTS, n, STANDIN_VALUES[n])
            PROVENANCE[n] = 'standin'
        MISSING.pop(key)
    return keys
