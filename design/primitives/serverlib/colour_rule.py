"""The v3.2 colour_model rule (SPEC D11, S69, V-2; graphics review 3 verify G3-1): mh_env's own record rule, copied
exactly from mh_env commit da36545 (fix 3 + fix 4, env_version v5, review 4 COMMIT), env_draw.py: the version
constants, TOOLS and T, record_version, run_version and colour_model_problems. Used by coverage_check.py; the D11
converter and the scene server apply the same rule.

Why a copy and not an import: importing env_draw puts mh_env/ on sys.path, pulls in env_meter, env_stats (numpy) and
env_catalogue, and the working tree is being edited, so coverage results would depend on uncommitted code.
v3_checks/colour_model_parity.py proves the copy: each function's AST and each constant equal da36545's
(`git show da36545:mh_env/env_draw.py`), and both give the same verdicts on graphics review 3's 8 synthetic records
plus 12 more. Re-copy and re-run that check when mh_env's rule changes. Claude-written tooling code; the rule is
mh_env's.

The rule: a record's env_version must be one of RECORD_VERSIONS by its EXACT string (v3, v4, v5); anything else (none,
None, '', an edited string, v1, v2, a later version) refuses the whole record. In a v3 / v4 record an env.light that
names no colour_model (or None) runs as 'rec709_div', one naming 'rec709_div' is kept, one naming 'bradford' is
refused. In a v5 record every env.light names one of COLOUR_MODELS, whatever its colour comes from. An unknown model
is refused in any version.
"""
import re

# ---- copied from mh_env da36545 env_draw.py:60-65, 69-81, 125-128 (two comment lines and API, DEFAULT_CATALOGUE left out)
ENV_VERSION = 'env_draw v5 (2026-11-11, fix4)'
ENV_VERSION_V3 = 'env_draw v3 (2026-11-11, fix2)'      # every pilot v2 trace and spec, review 3's stored records
ENV_VERSION_V4 = 'env_draw v4 (2026-11-11, fix3)'
RECORD_VERSIONS = {ENV_VERSION_V3: 3, ENV_VERSION_V4: 4, ENV_VERSION: 5}
TOOLS = {
    'env_lights_clear': 'env.lights_clear',
    'env_hdri': 'env.hdri',
    'env_world_grey': 'env.world_grey',
    'env_light': 'env.light',
    'camera_white_balance': 'camera.white_balance',
    'camera_exposure': 'camera.exposure',
}
COLOUR_MODELS = ('bradford', 'rec709_div')
COLOUR_MODEL = 'bradford'                  # what environment_draw writes on every env.light (env_draw v5)
COLOUR_MODEL_LEGACY = 'rec709_div'         # fix2-fix3's model: the lights of a v3 / v4 record (LEGACY_VERSIONS)
LEGACY_VERSIONS = (3, 4)                   # record versions written before colour_model existed (RECORD_VERSIONS)
SOURCE = 'mh_env da36545 env_draw.py'      # (not in mh_env) where the copy comes from


def T(internal):
    return TOOLS[internal]


# ---- copied from mh_env da36545 env_draw.py:774-825, unchanged
def record_version(record):
    """fix4: the env_draw version number a record's env_version names ('env_draw v5 (...)' -> 5), or None when it names
    none (for messages; what a record may run is RECORD_VERSIONS, by the exact string)."""
    m = re.match(r'env_draw v(\d+)\b', str(record.get('env_version') or ''))
    return int(m.group(1)) if m else None


def run_version(record):
    """fix4: the version this module runs a record as, 3, 4 or 5, from its env_version's EXACT string
    (RECORD_VERSIONS); None for a record without one, with an edited one, or with a version not run here."""
    ev = record.get('env_version')
    return RECORD_VERSIONS.get(ev) if isinstance(ev, str) else None


def colour_model_problems(record):
    """fix4, no silent default: [(index of the call, or None for the whole record, why)]; [] = the record's lights have
    one colour model each, decided by the record's env_version, never by a missing field alone:
      * env_version must be one of RECORD_VERSIONS, exactly (v3 fix2, v4 fix3, v5 this module). A record without one
        (built by hand: forged, not legacy), with an unreadable one, or with another (v1, v2: fix1's models, which this
        module does not have; a later version this module does not know) is refused as a whole.
      * v3 / v4 (LEGACY_VERSIONS): an env.light may name no colour_model (None counts as none) or 'rec709_div', and
        runs as COLOUR_MODEL_LEGACY (with_colour_models); one naming 'bradford' was edited (v3 / v4 never wrote the
        field) and would not render as it did: refused.
      * v5: every env.light names colour_model (whatever its colour comes from: env.light refuses a call without it).
      * any version: a colour_model that is not one of COLOUR_MODELS.
    run and replay refuse a record with problems before any call (with_colour_models)."""
    ev = record.get('env_version')
    v = run_version(record)
    if v is None:
        n = record_version(record)
        if ev is None or ev == '':
            why = 'it names no env_version: a record without a version is refused (forged), never treated as legacy'
        else:
            why = (f'env_version {ev!r} is not one this module runs ({sorted(RECORD_VERSIONS)}): '
                   + ('not a version string' if n is None else
                      'v1 and v2 coloured lights with fix1 models this module does not have' if n < 3 else
                      'a later version, unknown here' if n > 5 else 'not the exact string its version wrote'))
        return [(None, why)]
    out = []
    for i, c in enumerate(record.get('calls') or []):
        if c.get('tool') != T('env_light'):
            continue
        cm = (c.get('args') or {}).get('colour_model')
        if cm is None:
            if v not in LEGACY_VERSIONS:
                out.append((i, f'it names no colour_model: a v{v} record names it on every env.light, one of '
                               f'{COLOUR_MODELS}'))
        elif not (isinstance(cm, str) and cm in COLOUR_MODELS):
            out.append((i, f'colour_model {cm!r} is not one of {COLOUR_MODELS}'))
        elif v in LEGACY_VERSIONS and cm != COLOUR_MODEL_LEGACY:
            out.append((i, f'a v{v} record predates colour_model: its lights are {COLOUR_MODEL_LEGACY!r}, not {cm!r}'))
    return out
