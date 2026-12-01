"""The eyes part's authority side (P5; BUILD_PLAN M1; R2 rulings P5 Q1-Q25 (18:29) and P5 phase 2
Q1-Q7 (20:50)). chargen scene_server/prim. Pure: hashlib, json, math, os; no bpy, PIL or mh_* at import time
(draw_iris imports mh_look/mh_eyes.py, which is pure Python, inside the function).

What lives here: the 8 api.json eye rows' meanings (ROWS: api argument -> mh_eyes.apply_iris parameter, the mapping
of design/primitives/coverage_check.py), resolve() of the document's eye slots with api.json's defaults (= mh_eyes
IRIS_DEFAULTS), the eyes part spec and its checks (SPEC_FIELDS, spec_cross_problem: the worker's), the generator-only
world.set_eye_occlusion's values (occlusion_set), the pinned iris-pattern table (eyes_index.json's sha256; the files'
sha256 are read from it at run time), find('iris_pattern') in Sim2's form (its 8-hit cap kept: Q3), the planner's
iris-off rule (iris_scored, strict_tone: Q14-Q17) and the start document's iris draw (draw_iris: Q11).

THE ROWS (api.json eyes.*; one slot per row, a partial call keeps the arguments it leaves out; a missing slot or
argument is the api default). Replies are None. eyes.set_pupil_diameter is refused on the real server until M1b
(PUPIL_REFUSAL, api.json tier1; Sim2 accepts it: x1_expected/p5.json).

THE SPEC (cache.with_keys adds 'part', 'up' {'face': key} and 'key'):
  {'version': 'eyes_v1', 'iris': {13 resolved values, KEYS order}, 'pattern_sha256': None | the table's sha256,
   'occlusion': {'top_strength', 'bottom_strength'}, 'world': 'eyes_world_v1', 'cornea': 'off'}
Defaults are filled before keying, so a defaults-only call and no call give the same spec, key and scene. The world
constants (WORLD_IRIS, WORLD_OCC, WORLD_WET) are named by 'world'; a change to any of them bumps WORLD_VERSION.

THE START DRAW (Q5 of 20:50): draw_iris(seed, episode_id, tone) = mh_eyes.sample_iris with cid
"{seed}|{episode_id}", salt START_SALT, the 9 pattern names and strict_tone(tone) -> always the 6 rows the sampler
draws, with all their arguments (pattern rotation 0); set_iris_texture and set_sclera_brightness stay unset.
No start code calls it yet: start documents carry no iris rows (R3a).

THE START DEFAULTS (the 12:59 must for R3a): start_defaults(built) = eyes.set_sclera_brightness at
its api default (gain 1.0, not drawn) when the episode builds the eyes, else nothing (N5); episode.start_calls
adds it unless the task's calls set it, and episode.START_DRAWS['eyes'] keeps it through a build script.
"""
import hashlib
import json
import math
import os

VERSION = 'eyes_v1'
WORLD_VERSION = 'eyes_world_v1'
PART = 'eyes'
# api row -> ((api argument, mh_eyes parameter), ...)  (coverage_check.py's look.iris map; test S-1 reads both files)
ROWS = {
    'eyes.set_iris_melanin': (('od550', 'melanin'),),
    'eyes.set_iris_pheomelanin': (('share', 'pheo_share'),),
    'eyes.set_iris_scatter': (('strength', 'scatter'), ('power', 'scatter_power')),
    'eyes.set_iris_ring': (('od550', 'ring_melanin'), ('radius_share', 'ring_radius')),
    'eyes.set_limbal_ring': (('width_share', 'limbal_width'), ('strength', 'limbal_strength')),
    'eyes.set_iris_pattern': (('pattern', 'pattern'), ('rotation_deg', 'pattern_rotation_deg')),
    'eyes.set_iris_texture': (('fibre_contrast', 'fibre_contrast'), ('radial_keep', 'radial_keep')),
    'eyes.set_sclera_brightness': (('gain', 'sclera_gain'),),
}
KEYS = ('melanin', 'pheo_share', 'scatter', 'scatter_power', 'ring_melanin', 'ring_radius', 'limbal_width',
        'limbal_strength', 'fibre_contrast', 'radial_keep', 'sclera_gain', 'pattern', 'pattern_rotation_deg')
# api.json's ranges and defaults (S-1 checks them against api.json; S-4 the defaults against mh_eyes.IRIS_DEFAULTS)
RANGES = {'melanin': (0.0, 6.0), 'pheo_share': (0.0, 1.0), 'scatter': (0.3, 4.0), 'scatter_power': (0.3, 4.5),
          'ring_melanin': (0.0, 3.0), 'ring_radius': (0.3, 0.7), 'limbal_width': (0.05, 0.3),
          'limbal_strength': (0.0, 1.0), 'fibre_contrast': (0.0, 2.0), 'radial_keep': (0.0, 1.0),
          'sclera_gain': (0.7, 1.1), 'pattern_rotation_deg': (0.0, 360.0)}
DEFAULTS = {'melanin': 1.9, 'pheo_share': 0.8, 'scatter': 2.0, 'scatter_power': 1.0, 'ring_melanin': 0.6,
            'ring_radius': 0.45, 'limbal_width': 0.14, 'limbal_strength': 0.6, 'fibre_contrast': 1.0,
            'radial_keep': 0.5, 'sclera_gain': 1.0, 'pattern': 'own', 'pattern_rotation_deg': 0.0}
OWN = 'own'
PATTERNS = tuple(f'Iris{i:03d}' for i in range(1, 10))      # api.json's enum after 'own'; eyes_index.json's names
PATTERN_FILE = 'Eyes_Color.png'                             # mhc_look.PATTERN_FILE
INDEX_FILE = 'eyes_index.json'
# sha256 of mh_lib/eyes/patterns/eyes_index.json (= look_work/eyes_ref/patterns/eyes_index.json): a hash of a list of
# hashes, not MetaHuman content. The per-file sha256 are read from the verified index at run time.
INDEX_SHA256 = '10345afaeae8d8e587ae88472aac91e9cfd0d47138fc7be7dedac1fac005a66f'
REFUSED_ROWS = ('eyes.set_pupil_diameter',)
PUPIL_REFUSAL = ('eyes.set_pupil_diameter is not built yet on the real server: the map pupil does not follow the '
                 'mask (M1b)')                       # api.json tier1's words exactly (api_build.PUPIL_TIER1_TEXT)
# the generator-only lid-shadow strengths (api.json generator_only world.set_eye_occlusion; = OCC_DEFAULTS)
OCC_CALL = 'world.set_eye_occlusion'
OCC_ARGS = ('top_strength', 'bottom_strength')
OCC_RANGE = (0.0, 1.0)
OCC_DEFAULT = {'top_strength': 0.8, 'bottom_strength': 0.25}
GEN_KEY = 'eye_occlusion'                            # the backend's gen[...] entry (load_face's pattern)
# the WORLD constants (mh_eyes IRIS_DEFAULTS, OCC_DEFAULTS, WET_DEFAULTS; S-4 pins them; coverage_check: 'world')
WORLD_IRIS = {'ring_soft': 0.12, 'edge_soft': 0.05, 'pupil_soft': 0.04, 'iris_radius_uv': None,
              'pupil_radius_uv': None}
WORLD_OCC = {'top_mm': 4.2, 'bottom_mm': 1.4, 'hardness': 1.0, 'tint': (0.20, 0.09, 0.07), 'offset_mm': 0.25,
             'camera_only': True}
WORLD_WET = {'sclera_roughness': 0.22, 'coat_roughness': 0.02, 'coat_ior': 1.376, 'specular_level': 0.35}
# templates whose head carries the eye map and the eye material (Q4 of 20:50): the box's MetaHuman template. The
# laptop topo template has neither, so it sends no eyes spec and refuses eye calls as not built on this template.
EYE_TEMPLATES = ('mh',)
NOT_ON_TEMPLATE = ('{name}: not built on this template (not built yet without an eye map; the MetaHuman template '
                   'builds the eyes)')          # Q10: the ruled words and M0's 'not built yet'
FIND_KIND = 'iris_pattern'
FIND_CAP = 8                                          # Sim2's cap (make_example.sim2_find; Q3: kept on both sides)
# the iris-off rule: G24's registered look_v2 PASS, set by G24's owner in one commit with its consumers:
# {'record': '<the G24 record>', 'tones': ('T1_light', ...)}. None until then: iris_scored is False on every tone.
G24_VERDICT = None
IRIS_TONES = ('T1_light', 'T2_medium', 'T3_tan', 'T4_deep')   # mh_eyes.IRIS_PRIOR's rows (S-10 pins them)
START_SALT = 'p5_start_iris_v1'
START_VERSION = 'iris_start_v1'
MAX_EPISODE_ID = 512
# the cornea stays off (C5.6): names the server's code never calls (S-11's scan) and the runtime check's facts
CORNEA_CALLS = ('apply_cornea', 'cornea_geometry', 'cornea_material', 't_look_cornea')
CORNEA_DONE_PROP = 'mh_cornea_done'
CORNEA_OBJECT_SUFFIX = '_cornea'
CORNEA_MATERIAL_PREFIX = 'MH_cornea'
CORNEA_NODE_PREFIX = 'mh_cornea_'
CORNEA_LINKED_INPUTS = ('Coat Weight', 'Specular IOR Level')


class EyesRefused(ValueError):
    """An eyes spec or call that cannot be built (materialize or the call is refused with this text)."""


# ------------------------------------------------------------------------------------------------- numbers
def _num(v, what):
    """A finite float, -0.0 written as 0.0 (canonical JSON must not see the sign of a zero)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise EyesRefused(f'eyes: {what} {str(v)[:40]!r} is not a number')
    f = float(v)
    if not math.isfinite(f):
        raise EyesRefused(f'eyes: {what} is not finite')
    return f + 0.0


def _check(key, v):
    if key == 'pattern':
        if not isinstance(v, str) or v not in (OWN,) + PATTERNS:
            raise EyesRefused(f'eyes: pattern {str(v)[:40]!r} is not one of {OWN}, {", ".join(PATTERNS)}')
        return v
    f = _num(v, key)
    lo, hi = RANGES[key]
    if not lo <= f <= hi:
        raise EyesRefused(f'eyes: {key} {f!r} is outside {lo:g}..{hi:g}')
    return f


def row_of(key):
    """(api row, api argument) of an mh_eyes parameter."""
    for row, pairs in ROWS.items():
        for arg, k in pairs:
            if k == key:
                return row, arg
    raise KeyError(key)


# ------------------------------------------------------------------------------------------------- the document
def resolve(slots):
    """{KEYS: value} from the document's eye slots ({(name, selector): kwargs}, scene_doc.Document.slots): every
    argument no call set is api.json's default. Fail closed: a value outside api.json's range or of the wrong type
    (a document that bypassed the proto's checks) is refused."""
    out = {}
    for row, pairs in ROWS.items():
        kw = slots.get((row, ()), {}) or {}
        extra = sorted(set(kw) - {a for a, _ in pairs})
        if extra:
            raise EyesRefused(f'{row}: no argument {extra[0][:40]!r}')
        for arg, key in pairs:
            out[key] = _check(key, kw[arg]) if arg in kw else DEFAULTS[key]
    for k in slots:
        if isinstance(k, tuple) and k and isinstance(k[0], str) and k[0].startswith('eyes.') and k[0] not in ROWS:
            raise EyesRefused(f'{k[0]}: not built on the real server')
    return {k: out[k] for k in KEYS}


def occlusion_values(gen):
    """The resolved lid-shadow strengths: gen[GEN_KEY] (only ever stored when it differs from the defaults) or
    OCC_DEFAULT."""
    v = (gen or {}).get(GEN_KEY)
    if v is None:
        return dict(OCC_DEFAULT)
    return check_occlusion(v)


def check_occlusion(v):
    """{'top_strength', 'bottom_strength'} with both values finite numbers in OCC_RANGE: refused, never clamped (the
    20:50 ruling: a replay never clamps)."""
    if not isinstance(v, dict) or sorted(v) != sorted(OCC_ARGS):
        raise EyesRefused(f'{OCC_CALL}: the values are exactly {", ".join(OCC_ARGS)}')
    out = {}
    for k in OCC_ARGS:
        f = _num(v[k], k)
        if not OCC_RANGE[0] <= f <= OCC_RANGE[1]:
            raise EyesRefused(f'{OCC_CALL}: {k} {f!r} is outside {OCC_RANGE[0]:g}..{OCC_RANGE[1]:g} (refused, never '
                              f'clamped)')
        out[k] = f
    return out


def occlusion_set(current, kw):
    """world.set_eye_occlusion(**kw) on the generator endpoint: the new gen value, or None when the result equals
    the defaults (a defaults-only call equals no call: byte-equal gen and digests). current: the gen value now (None
    = the defaults). A call names one or both arguments; the other keeps its current value (the slot rule)."""
    if not isinstance(kw, dict) or not kw or set(kw) - set(OCC_ARGS):
        bad = sorted(set(kw) - set(OCC_ARGS)) if isinstance(kw, dict) else []
        raise EyesRefused(f'{OCC_CALL} takes {", ".join(OCC_ARGS)}' + (f'; not {bad[0][:40]!r}' if bad else ''))
    base = check_occlusion(current) if current is not None else dict(OCC_DEFAULT)
    new = check_occlusion(dict(base, **kw))
    return None if new == OCC_DEFAULT else new


def eyes_spec(slots, gen, table=None):
    """The eyes part's spec without 'part', 'up', 'key'. table: {name: sha256} (load_table), needed only when the
    pattern is not 'own'."""
    iris = resolve(slots)
    p = iris['pattern']
    if p == OWN:
        psha = None
    else:
        if table is None or p not in table:
            raise EyesRefused(f'eyes.set_iris_pattern: pattern {p!r} is not available on this server (find(kind='
                              f'"{FIND_KIND}") lists names)')
        psha = table[p]
    return {'version': VERSION, 'iris': iris, 'pattern_sha256': psha, 'occlusion': occlusion_values(gen),
            'world': WORLD_VERSION, 'cornea': 'off'}


# ------------------------------------------------------------------------------------------------- the spec checks
def _hex64(x):
    return isinstance(x, str) and len(x) == 64 and all(c in '0123456789abcdef' for c in x)


def _iris_ok(v):
    if not isinstance(v, dict) or sorted(v) != sorted(KEYS):
        return False
    try:
        return all(_check(k, v[k]) == v[k] and type(v[k]) is (str if k == 'pattern' else float) for k in KEYS)
    except EyesRefused:
        return False


def _occ_ok(v):
    try:
        return isinstance(v, dict) and sorted(v) == sorted(OCC_ARGS) and check_occlusion(v) == v and \
            all(type(v[k]) is float for k in OCC_ARGS)
    except EyesRefused:
        return False


# the worker's SPEC_FIELDS['eyes'] (worker.spec_problems: unknown or missing fields, each value checked)
SPEC_FIELDS = {
    'version': lambda v: v == VERSION,
    'iris': _iris_ok,
    'pattern_sha256': lambda v: v is None or _hex64(v),
    'occlusion': _occ_ok,
    'world': lambda v: v == WORLD_VERSION,
    'cornea': lambda v: v == 'off',
}


def spec_cross_problem(spec):
    """None, or the problem across fields: pattern 'own' has no sha256, a named pattern has one."""
    own = spec['iris']['pattern'] == OWN
    if own != (spec['pattern_sha256'] is None):
        return 'materialize: part eyes: pattern_sha256 must be None for pattern own and set for a named pattern'
    return None


def iris_params(spec, pattern_path):
    """mh_eyes.apply_iris's params for a spec: the 12 numeric values under mh_eyes' names, pattern_map (the file's
    path, None for 'own') and the world constants. 'category' and 'prior_group' reach no node (P-3), so none is sent:
    apply_iris fills IRIS_DEFAULTS' category, which only its record and the mh_iris custom property see."""
    i = spec['iris']
    P = {k: i[k] for k in KEYS if k != 'pattern'}
    P['pattern_map'] = pattern_path
    P.update(WORLD_IRIS)
    return P


def occlusion_params(spec):
    """mh_eyes.apply_occlusion's params: the world constants with the spec's two strengths."""
    return dict(WORLD_OCC, **spec['occlusion'])


def iris_key(spec, eye_map_sha256):
    """K_iris (E8-lite): sha256 of every input apply_iris reads: the resolved values, the world constants, the eye
    map's content sha256 and the pattern's ('own' or the table's sha, which the worker has checked against the
    file's bytes). apply_iris reads no geometry and no face state (mh_eyes.py:445-546)."""
    body = {'iris': spec['iris'], 'pattern_sha256': spec['pattern_sha256'] or OWN, 'world_iris': WORLD_IRIS,
            'world': spec['world'], 'eye_map_sha256': eye_map_sha256}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False)
                          .encode('utf-8')).hexdigest()


# ------------------------------------------------------------------------------------------------- the patterns
def load_table(patterns_dir):
    """{name: sha256} of the 9 pattern files from <patterns_dir>/eyes_index.json, refused unless the index's own
    sha256 is INDEX_SHA256 and it names exactly PATTERNS, each with a 64-hex sha256. Reads the index only (names and
    hashes); the worker checks each file's bytes against it before first use."""
    if not isinstance(patterns_dir, str) or not patterns_dir:
        raise EyesRefused('eyes: no patterns folder on this server')
    path = os.path.join(patterns_dir, INDEX_FILE)
    try:
        with open(path, 'rb') as f:
            raw = f.read()
    except OSError as e:
        raise EyesRefused(f'eyes: the pattern index cannot be read ({type(e).__name__})') from None
    if hashlib.sha256(raw).hexdigest() != INDEX_SHA256:
        raise EyesRefused('eyes: the pattern index is not the pinned one (sha256)')
    d = json.loads(raw.decode('utf-8'))
    var = d.get('variants') if isinstance(d, dict) else None
    if not isinstance(var, dict) or sorted(var) != list(PATTERNS):
        raise EyesRefused('eyes: the pattern index does not name exactly Iris001-Iris009')
    out = {}
    for n in PATTERNS:
        s = var[n].get('sha256') if isinstance(var[n], dict) else None
        if not _hex64(s):
            raise EyesRefused(f'eyes: the pattern index has no sha256 for {n}')
        out[n] = s
    return out


def pattern_path(patterns_dir, name):
    """<patterns_dir>/<name>/Eyes_Color.png (mhc_look.iris's mapping), for a name in PATTERNS only."""
    if name not in PATTERNS:
        raise EyesRefused(f'eyes: pattern {str(name)[:40]!r} is not one of {", ".join(PATTERNS)}')
    return os.path.join(patterns_dir, name, PATTERN_FILE)


def find(names, query):
    """find(kind='iris_pattern', query): Sim2's form exactly (make_example.sim2_find): the query's words (lower case,
    split on spaces , ; _), the names that contain every word or else all names, at most FIND_CAP, each as
    [name, 'iris_pattern <name>']."""
    import re
    q = [w for w in re.split(r'[\s,;_]+', str(query).lower()) if w]
    names = list(names)
    hits = [n for n in names if all(w in n for w in q)] or list(names)
    return [[n, f'{FIND_KIND} {n}'] for n in hits[:FIND_CAP]]


# ------------------------------------------------------------------------------------------------- iris-off
def strict_tone(tone):
    """tone, if mh_eyes.IRIS_PRIOR has a row for it; refused otherwise (mh_eyes.tone_group would silently use the
    T2_medium prior for any other name, mh_eyes.py:167-173). The deep tone is refused until G19's owner adds its row
   ."""
    if not isinstance(tone, str) or tone not in IRIS_TONES:
        raise EyesRefused(f'eyes: tone {str(tone)[:40]!r} has no iris prior (one of {", ".join(IRIS_TONES)})')
    return tone


def iris_scored(tone, verdict=None):
    """The planner's iris-off rule (pure; the server never refuses or alters an eye call by tone). True only when
    G24's registered look_v2 PASS (G24_VERDICT, or `verdict` for a test) covers this tone. False on every tone until
    then, and on the deep tone until G19's addendum adds it to the verdict. An unknown tone raises (fail closed)."""
    v = G24_VERDICT if verdict is None else verdict
    if not isinstance(tone, str) or not tone:
        raise EyesRefused(f'iris_scored: tone {str(tone)[:40]!r} is not a tone name')
    from . import skin as _skin                   # the tone list (P6; G19's gated tone joins it there)
    known = tuple(_skin.tones_active())
    if tone not in known and tone not in IRIS_TONES:
        raise EyesRefused(f'iris_scored: unknown tone {tone[:40]!r} (one of {", ".join(known)})')
    if v is None:
        return False
    if not isinstance(v, dict) or not isinstance(v.get('record'), str) or not v['record'] or \
            not isinstance(v.get('tones'), (list, tuple)):
        raise EyesRefused('iris_scored: the G24 verdict is malformed')
    return tone in IRIS_TONES and tone in tuple(v['tones'])


# ------------------------------------------------------------------------------------------------- the start draw
def _mh_eyes():
    import importlib
    import sys
    look = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'mh_look')
    if look not in sys.path:
        sys.path.append(look)
    return importlib.import_module('mh_eyes')


def _start_inputs(seed, episode_id):
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 64:
        raise EyesRefused('draw_iris: seed must be an integer in 0 .. 2^64 - 1')
    if not isinstance(episode_id, str) or not episode_id:
        raise EyesRefused('draw_iris: episode_id must be a non-empty string')
    try:
        eid = episode_id.encode('utf-8')
    except UnicodeEncodeError:
        raise EyesRefused('draw_iris: episode_id is not valid UTF-8 text') from None
    if len(eid) > MAX_EPISODE_ID:
        raise EyesRefused(f'draw_iris: episode_id is longer than {MAX_EPISODE_ID} bytes')
    return seed, episode_id


START_ROWS = ('eyes.set_iris_melanin', 'eyes.set_iris_pheomelanin', 'eyes.set_iris_scatter', 'eyes.set_iris_ring',
              'eyes.set_limbal_ring', 'eyes.set_iris_pattern')


def iris_draw(seed, episode_id, tone):
    """(category, params) of mh_eyes.sample_iris for the start draw, its prior group checked equal to the tone."""
    seed, eid = _start_inputs(seed, episode_id)
    tone = strict_tone(tone)
    me = _mh_eyes()
    cat, p = me.sample_iris(f'{seed}|{eid}', tone, salt=START_SALT, patterns=list(PATTERNS))
    if p.get('prior_group') != tone:
        raise EyesRefused(f'draw_iris: the sampler used the {p.get("prior_group")!r} prior for tone {tone!r}')
    return cat, p


def draw_iris(seed, episode_id, tone):
    """The start document's iris calls, (name, kwargs) in START_ROWS order: always all 6 rows the sampler draws,
    every argument given; pattern rotation 0 (the sampler's). Each value is checked inside api.json's range (fail
    closed: a draw outside it would be clamped with a note, so it is refused here instead)."""
    _cat, p = iris_draw(seed, episode_id, tone)
    p = dict(p, pattern=p['pattern_map'], pattern_rotation_deg=0.0)
    out = []
    for row in START_ROWS:
        out.append((row, {arg: _check(key, p[key]) for arg, key in ROWS[row]}))
    return out


def eyes_built(built):
    """True when 'eyes' is in the episode's built set (P6 N5: a part's start draw is skipped exactly when the part is
    not in the episode's built set, default_built(template) or an explicit built; never keyed on a template name).
    built: a tuple, list, set or frozenset of part names; anything else is refused (fail closed)."""
    if not isinstance(built, (tuple, list, set, frozenset)) or not all(isinstance(p, str) for p in built):
        raise EyesRefused('draw_iris: built must be a collection of part names')
    return 'eyes' in built


def start_rows(seed, episode_id, tone, built):
    """The start document's iris rows for an episode whose built set is `built`: draw_iris's 6 rows when the eyes are
    built, else none, and then nothing is drawn (N5). The draw is a pure function of (seed, episode_id, tone): it reads
    and moves no shared random state, so skipping it moves no other part's draw."""
    if not eyes_built(built):
        return []
    return draw_iris(seed, episode_id, tone)


def start_record(seed, episode_id, tone, built=('eyes',)):
    """What the episode's provenance records about its start iris (the draw can be re-run from it); None when the
    eyes are not built (N5: no draw)."""
    if not eyes_built(built):
        return None
    cat, p = iris_draw(seed, episode_id, tone)
    return {'version': START_VERSION, 'salt': START_SALT, 'seed': int(seed), 'episode_id': episode_id, 'tone': tone,
            'category': cat, 'calls': [[n, kw] for n, kw in draw_iris(seed, episode_id, tone)]}


START_DEFAULT_ROWS = ('eyes.set_sclera_brightness',)      # the rows every eyes-built start sets at the api default


def start_defaults(built):
    """The start document's eye rows set at their api default, not drawn (the 12:59 must for R3a, 16 Nov 2026: the
    oracle's look cell reads the sclera row with doc.get, and the real server refuses doc.get on an unset row):
    (name, kwargs) of START_DEFAULT_ROWS with api.json's defaults (DEFAULTS) when the eyes are built, else none (N5).
    Never an iris row. A row at its default resolves to the same spec, key and scene as no row (resolve)."""
    if not eyes_built(built):
        return []
    return [(row, {arg: DEFAULTS[key] for arg, key in ROWS[row]}) for row in START_DEFAULT_ROWS]
