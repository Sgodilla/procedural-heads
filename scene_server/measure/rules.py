"""The measure service's rules (BUILD_PLAN M2 exits 3-5; SPEC S14, S15, S16, S57). Standard library
only: the authority (episode process, Python 3.12) and the measure service (venv_tools) both import this file, so
every rule is checked on both sides of the pipe.

  pre-checks (before a measure runs)
    tier_problem          P0 refused where the spec says so (S14, S15; api.json: P1 or P2)
    shot_differ           S57: the shot records of a pair must agree on the spec's field groups (camera, light, ev);
                          a missing record, an unknown or unconfirmed record version, a field no group classifies, or
                          a group with no field present refuses (fail closed)
  post-checks (on what a measure body returned)
    value_problems        S16: exactly the spec's keys (deferred keys absent), a layout proto's measure_text prints
                          with every label a dict key ('flat' or 'rows'), cell types, no path in a string
    finite_problems       every number finite at any depth, in the value and in the server-only log
    rule_problems         S15: no star when either image is P1; chin_height and jaw_width readings only (v3.4 Y-4);
                          no whole-edit key in the printed value (v3.1 T3-6). S14: the pair form only (v3.4 Y-4)

A refusal the agent may see is AgentRefusal (fixed words, image ids and field-group names only: never values, HDRI
ids, file paths or home paths). A broken result is a Defect: the agent gets a fixed text and a reference, the detail
stays on the server.
"""
import json
import math
import re

TIERS = ('P0', 'P1', 'P2')
GROUPS = ('camera', 'light', 'ev')
MAX_STR = 200
MAX_LIST = 2048
MAX_ROWS = 64
MAX_KEYS = 64
PATH_MARKS = ('/home/', '/mnt/', '/tmp/', '/var/', '/root/', '/proc/', '\\', '~/', '.png', '.json', '.npz', '.exr')

# ------------------------------------------------------------------------------------------------ shot records (S57)
# Every top-level key of a shot record is classified: compared in one of the three groups, or allowed to vary between
# two renders of one shot ('varies': the face, its box and clip shares, the tier's sampling, ids and builds). A key no
# row classifies refuses the comparison, so a new record field is compared only after a reviewed change says how.
# 'required': per group, the keys that must be present in BOTH records (a group with no field would compare {} == {}).
SHOT_TABLE = {
    'shot_m0_v1': {                       # scene_server/worker.py shot_record (M0) + backend.render's 'face'
        'confirmed': True,
        'camera': ('camera', 'face_frac_applied'),
        # white balance sets pixel colour: in 'light', so compare_colour (light + ev) checks it
        'light': ('light', 'kelvin_applied', 'hdri_md5', 'hdri_files_sha256', 'reference_k', 'colour_model',
                  'stats_sha256', 'stats_label', 'env_version'),
        'ev': ('ev', 'eps', 'ev_clipped'),
        'varies': ('version', 'view', 'tier', 'res', 'spp', 'adaptive_threshold', 'denoiser', 'seed', 'clay',
                   'face_box', 'clipped_share', 'face_clipped_share', 'mask_source', 'render_build', 'face_key',
                   'parts', 'template', 'shot_key', 'face'),
        'required': {'camera': ('camera',), 'light': ('light',), 'ev': ('ev',)},
    },
    # shot_m1_v1: P4's record (scene_server/worker.py Scene.shot_record and Scene._render; backend.py
    # BlenderBackend._shot_checks and render). Key list and classes confirmed by P4 16 Nov 09:3x (key names only);
    # P3's prim/env.py key sets (exact, sent 16 Nov ~17:00): SHOT_KEYS_COMMON (world_kind, reference_k,
    # manifest_sha256, env_version, mh_env_commit, colour_model, env_spec_sha256, lights, ev, ev_meter, eps, face_box,
    # ev_clipped, metered, n_lights_built) + SHOT_KEYS_HDRI (hdri_id, hdri_md5, hdri_files_hash, rotation_deg,
    # strength, stats_sha256, stats_label, stats_subset_sha256) for an HDRI world, + SHOT_KEYS_GREY (level, rgb) for a
    # grey world; m2_rules_test.ShotM1.test_p3_exact_key_sets_classified pins each name's group.
    # A key present in one record and absent in the other differs. A match render copies the reference's camera,
    # light and ev groups verbatim; its light group is the reference's env, which the agent never
    # sees (ruling 09:20): refusal texts name groups only (shot_text).
    'shot_m1_v1': {
        'confirmed': True,
        'camera': ('camera', 'camera10', 'view_dir', 'held'),
        'light': ('light', 'wb', 'kelvin_applied', 'blender_temperature_k', 'blender_tint', 'env_spec',
                  'env_spec_sha256', 'reference_k', 'colour_model', 'world_kind', 'env_version', 'mh_env_commit',
                  'lights', 'hdri_id', 'hdri_md5', 'hdri_files_hash', 'stats_subset_sha256', 'stats_sha256',
                  'stats_label', 'manifest_sha256', 'rotation_deg', 'strength', 'level', 'rgb', 'n_lights_built'),
        'ev': ('ev', 'ev_meter', 'eps', 'ev_offset', 'ev_clipped'),
        'varies': ('version', 'view', 'ref_id', 'matched', 'metered', 'resolved', 'replayed', 'slots', 'tier', 'res',
                   'spp', 'adaptive_threshold', 'denoiser', 'seed', 'clay', 'face_box', 'face_px_box', 'projection',
                   'bust_edge', 'face_frac_asked', 'face_frac_applied', 'clipped_share', 'face_clipped_share',
                   'mask_source', 'render_build', 'face_key', 'parts', 'template', 'shot_key', 'face', 'h3', 'mode',
                   'numpy_blender', 'numpy_authority', 'render_s',
                   # Round A: a posed frame's record carries its pose (worker: the key is on posed frames
                   # only). A main photo may show an expression, so a neutral match render is compared with it: the
                   # pose is no camera, light or exposure fact. What a pose does to a measure is that measure's own
                   # rule (expression_problem; the shape body's picture signal).
                   'expression'),
        'required': {'camera': ('camera', 'view_dir'),
                     'light': ('light', 'wb', 'colour_model', 'env_version', 'env_spec_sha256'),
                     'ev': ('ev', 'eps')},
    },
}

# the hint a light/ev refusal gives (ruled 16 Nov 09:16: match:<ref> is in R3a, P4 builds it)
MATCH_HINT = 'render that view as match:{ref} (the reference\'s own camera, light and exposure)'


class AgentRefusal(Exception):
    """A refusal whose text the agent may read: fixed words, ids and group names only."""


class Defect(Exception):
    """A measure result or input that breaks a rule: the agent sees a fixed reason and a ref; `detail` stays on the
    server. reason is one of REASONS."""

    def __init__(self, reason, detail=''):
        if reason not in REASONS:
            reason = 'a malformed result'
        super().__init__(reason)
        self.reason, self.detail = reason, str(detail)[:4000]


REASONS = ('a non-finite result', 'a malformed result', 'a rule check failed', 'an input could not be read',
           'the service is not available', 'the service stopped', 'the service timed out', 'a missing input')


def defect_text(name, reason, ref):
    """The agent's text for a Defect: fixed words, the reason, and a reference."""
    return f'{name}: the measure service could not measure this ({reason}; ref {ref}); nothing was measured'


def clean_text(s, limit=300):
    """An agent-facing text from a measure body (ctx.refuse): a str without path marks, clipped. Anything else is a
    Defect (the body broke the rule, so the agent gets the fixed text instead)."""
    if not isinstance(s, str) or not s.strip():
        raise Defect('a malformed result', 'refusal text is not a non-empty str')
    if any(m in s for m in PATH_MARKS):
        raise Defect('a malformed result', 'refusal text carries a path mark')
    return s.strip()[:limit]


# ------------------------------------------------------------------------------------------------ pre-checks
def tier_problem(spec, img):
    """img: {'id', 'kind', 'tier', 'shot'}. References are not tier-checked (they are given). A render's tier must be
    one of TIERS, agree with its shot record's tier when there is one, and be in spec['tiers']."""
    if img.get('kind') == 'reference':
        return None
    t = img.get('tier')
    if t not in TIERS:
        raise Defect('a missing input', f'{img.get("id")}: tier {t!r}')
    shot = img.get('shot')
    if isinstance(shot, dict) and 'tier' in shot and shot['tier'] != t:
        raise Defect('a missing input', f'{img.get("id")}: record tier {shot.get("tier")!r} != image tier {t!r}')
    if t not in spec['tiers']:
        if t == 'P0':
            return (f'{spec["name"]}: {img.get("id")} is a P0 clay render (no colour, no hair, no skin detail); '
                    f'render P1')
        return f'{spec["name"]}: {img.get("id")} is a {t} render; this measure takes {" or ".join(spec["tiers"])}'
    return None


def _canon(v):
    try:
        return json.dumps(v, sort_keys=True, allow_nan=False, separators=(',', ':'))
    except (TypeError, ValueError) as e:
        raise Defect('a missing input', f'shot record value not canonical JSON: {type(e).__name__}')


def shot_differ(name, a, b, groups):
    """The field groups (in GROUPS order) on which image records a and b disagree. a, b: {'id', 'shot', ...}.
    Raises AgentRefusal when a record is missing (the agent can fix it: render again), Defect when a record cannot be
    compared (unknown or unconfirmed version, unclassified field, a required field missing)."""
    for g in groups:
        if g not in GROUPS:
            raise Defect('a rule check failed', f'unknown shot group {g!r}')
    recs = []
    for img in (a, b):
        shot = img.get('shot')
        if not isinstance(shot, dict):
            raise AgentRefusal(f'{name}: {img.get("id")} has no shot record, so its camera and light cannot be '
                               f'checked (S57); compare images rendered by this server')
        recs.append(shot)
    va, vb = recs[0].get('version'), recs[1].get('version')
    if va != vb:
        raise Defect('a missing input', f'shot record versions differ: {str(va)[:32]} vs {str(vb)[:32]}')
    row = SHOT_TABLE.get(va)
    if row is None or row.get('confirmed') is not True:
        raise Defect('a missing input', f'shot record version {str(va)[:32]} is not confirmed for S57')
    known = set(row['varies'])
    for g in GROUPS:
        known |= set(row[g])
    for img, shot in zip((a, b), recs):
        extra = sorted(k for k in shot if k not in known)
        if extra:
            raise Defect('a missing input', f'{img.get("id")}: unclassified shot record fields {extra[:6]}')
        for g in GROUPS:
            miss = [k for k in row['required'][g] if k not in shot]
            if miss:
                raise Defect('a missing input', f'{img.get("id")}: record lacks {g} fields {miss}')
    out = []
    for g in GROUPS:
        if g not in groups:
            continue
        ca = _canon({k: recs[0][k] for k in row[g] if k in recs[0]})
        cb = _canon({k: recs[1][k] for k in row[g] if k in recs[1]})
        if ca != cb:
            out.append(g)
    return out


def shot_text(name, a, b, differ):
    """The agent's S57 text: the two ids and the differing group names, never a value."""
    ref = next((x['id'] for x in (a, b) if x.get('kind') == 'reference'), None)
    text = f'{name}: {a.get("id")} and {b.get("id")} differ in {", ".join(differ)} (S57: one camera and one light)'
    if ref is not None:
        text += '; ' + MATCH_HINT.format(ref=ref)
    else:
        text += '; render both images in one shot'
    return text


def pairs_of(spec, images):
    """The (a, b) image pairs a spec's shot rule compares. images: {role: [img, ...]}."""
    m = spec.get('shot_match')
    if m is None:
        return []
    if m == 'edit':
        return [(images['image_a'][0], images['image_b'][0])]
    if m == 'pair':
        return [(images['ref'][0], images['render'][0])]
    if m == 'pairs':
        refs, rens = images['refs'], images['renders']
        if len(refs) != len(rens):
            raise AgentRefusal(f'{spec["name"]}: refs and renders are lists of the same length, one render per '
                               f'reference view (got {len(refs)} and {len(rens)})')
        return list(zip(refs, rens))
    raise Defect('a rule check failed', f'unknown shot_match {m!r}')


NEUTRAL_ONLY = ('compare_shape',)      # expressions: a smile reads as mouth width, raised brows as brow height


def expression_problem(spec, img):
    """A face-shape measure's text for an image whose shot record carries an expression (the worker writes the key on
    posed frames only), else None. One sentence that says what to do; never a value."""
    shot = img.get('shot')
    if spec['name'] not in NEUTRAL_ONLY or not isinstance(shot, dict) or not shot.get('expression'):
        return None
    if img.get('kind') == 'reference':     # Round A: a photo's record is never asked (a real photo has none);
        return None                        # the body reads the picture's own signal (expr_signal), per measure
    return (f'{spec["name"]}: {img.get("id")} shows an expression; face shape is measured on a neutral face: call '
            f'cg.expr.reset(), render again, then measure')


def pre_check(spec, images):
    """Every pre-check of one call: tiers, then S57. images: {role: [img dicts]}. Raises AgentRefusal or Defect."""
    for role in spec['images']:
        if role not in images or not images[role]:
            raise Defect('a missing input', f'no images for {role}')
        for img in images[role]:
            t = tier_problem(spec, img)
            if t:
                raise AgentRefusal(t)
            x = expression_problem(spec, img)
            if x:
                raise AgentRefusal(x)
    for a, b in pairs_of(spec, images):
        differ = shot_differ(spec['name'], a, b, spec.get('match_groups') or ())
        if differ:
            raise AgentRefusal(shot_text(spec['name'], a, b, differ))


# ------------------------------------------------------------------------------------------------ post-checks
def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def finite_problems(obj, path='value', depth=0):
    """Paths of every non-finite float at any depth (dict values, list items). [] means all finite."""
    if depth > 8:
        return [f'{path}: nested too deep']
    out = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            out.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out += finite_problems(v, f'{path}.{k}', depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out += finite_problems(v, f'{path}[{i}]', depth + 1)
    return out


def _num_list(x):
    """A list of numbers, or of lists of numbers (points); no bool, None or str."""
    if not isinstance(x, list):
        return False
    for y in x:
        if isinstance(y, list):
            if not all(is_num(z) for z in y):
                return False
        elif not is_num(y):
            return False
    return True


# Every key of a built spec names one of these (registry.spec_problems; review MUST 1): a number is never a
# bool, and None is allowed only where the type says so. 'none': the key is always None (a ruling keeps it unmeasured:
# P13 batch-2 review N1, 17 Nov), so a number there is a problem at run time, in the service and in the client.
TYPE_OK = {
    'num': is_num,
    'num_or_none': lambda x: x is None or is_num(x),
    'none': lambda x: x is None,
    'bool': lambda x: isinstance(x, bool),
    'str': lambda x: isinstance(x, str),
    'str_or_none': lambda x: x is None or isinstance(x, str),
    'num_list': _num_list,
}


def _cell_problem(path, x, want):
    ok = TYPE_OK.get(want)
    if ok is None:
        return f'{path}: no type rule for this key ({str(want)[:20]!r})'
    if not ok(x):
        return f'{path}: {type(x).__name__} is not {want}'
    if x is None or isinstance(x, bool) or is_num(x):
        return None
    if isinstance(x, str):
        if len(x) > MAX_STR:
            return f'{path}: string longer than {MAX_STR}'
        if any(m in x for m in PATH_MARKS):
            return f'{path}: string carries a path mark'
        return None
    if isinstance(x, list):
        n = 0
        for i, y in enumerate(x):
            if isinstance(y, list):
                for z in y:
                    if not (z is None or is_num(z) or isinstance(z, bool)):
                        return f'{path}[{i}]: a nested list holds {type(z).__name__}'
                    n += 1
            elif y is None or is_num(y) or isinstance(y, (bool, str)):
                if isinstance(y, str) and (len(y) > MAX_STR or any(m in y for m in PATH_MARKS)):
                    return f'{path}[{i}]: bad string'
                n += 1
            else:
                return f'{path}[{i}]: {type(y).__name__} in a list'
        if n > MAX_LIST:
            return f'{path}: more than {MAX_LIST} list items'
        return None
    return f'{path}: {type(x).__name__} is not a printable cell'


KEY_RE = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.\-]{0,63}')     # a printed key or row name (review NIT a)


def _key_ok(k):
    return isinstance(k, str) and KEY_RE.fullmatch(k) is not None and not any(m in k for m in PATH_MARKS)


def _keys_problem(path, got, want, deferred):
    want = [k for k in want if k not in deferred]
    if list(got) != list(want):
        miss = [k for k in want if k not in got]
        extra = [k for k in got if k not in want]
        if miss or extra:
            return f'{path}: keys missing {miss[:8]} extra {extra[:8]}'
        return f'{path}: key order {list(got)[:8]} is not {want[:8]}'
    return None


def value_problems(spec, value):
    """S16. 'flat': value is {key: cell} with exactly spec['keys'] minus spec['deferred'], in that order.
    'rows': value is {row: {key: cell}}; spec['keys'] maps a row name (or '*' for any other row, e.g. a feature) to
    its keys; named rows are required unless in spec['optional_rows']. spec['types'] (optional) maps a key to a TYPE_OK
    rule, enforced wherever the key appears."""
    out = []
    if not isinstance(value, dict) or not value:
        return ['value: not a non-empty dict']
    if len(value) > (MAX_ROWS if spec['layout'] == 'rows' else MAX_KEYS):
        return ['value: too many keys']
    deferred = set(spec.get('deferred') or ())
    types = spec.get('types') or {}
    for k in value:
        if not _key_ok(k):
            return ['value: a bad key or row name']
    if spec['layout'] == 'flat':
        p = _keys_problem('value', value, spec['keys'], deferred)
        if p:
            out.append(p)
        for k, x in value.items():
            p = _cell_problem(f'value.{k}', x, types.get(k))
            if p:
                out.append(p)
        return out
    if spec['layout'] != 'rows':
        return [f'spec layout {spec["layout"]!r} is not flat or rows']
    rows = spec['keys']
    optional = set(spec.get('optional_rows') or ())
    for r in rows:
        if r != '*' and r not in value and r not in optional:
            out.append(f'value: row {r} missing')
    for r, row in value.items():
        want = rows.get(r, rows.get('*'))
        if want is None:
            out.append(f'value: row {r} is not allowed')
            continue
        if not isinstance(row, dict) or not row:
            out.append(f'value.{r}: a row is a non-empty dict')
            continue
        for k in row:
            if not _key_ok(k):
                out.append(f'value.{r}: bad key')
                break
        else:
            p = _keys_problem(f'value.{r}', row, want, deferred)
            if p:
                out.append(p)
            for k, x in row.items():
                p = _cell_problem(f'value.{r}.{k}', x, types.get(k))
                if p:
                    out.append(p)
    return out


READING_ONLY = ('chin_height', 'jaw_width')                  # v3.4 Y-4: readings only, never a verdict or a star
READING_ONLY_VERDICTS = (None, 'reading only')
WHOLE_EDIT_MARKS = ('whole_edit', 'wholeedit', 'whole-edit')
# a reading key on a reading-only row: anything else there must be null, False or 'reading only' (review SHOULD 3)
READING_KEYS = ('reading_mm', 'se_mm', 'target_mm', 'feature')
# spec_problems: specs with these post rules use the 'rows' layout with these keys in every row
POST_ROW_KEYS = {'no_star_at_p1': ('star', 'verdict'), 'reading_only': ('star', 'verdict'),
                 'whole_edit_logged': (), 'pair_form_only': ()}


STAR_RE = re.compile(r'star(?!t)')                          # star, stars, starred, is_starred; not start


def _is_reading_key(k):
    return k in READING_KEYS or k.endswith('_mm')


def _walk(value):
    """(row name or None, key, cell) for every cell of a flat or rows value."""
    for k, v in value.items():
        if isinstance(v, dict):
            for k2, x in v.items():
                yield k, k2, x
        else:
            yield None, k, v


def rule_problems(spec, value, images):
    """The S14/S15 rules a spec names in spec['post']. images: {role: [img dicts]} (tiers come from the request)."""
    out = []
    post = spec.get('post') or ()
    tiers = {img.get('tier') for imgs in images.values() for img in imgs if img.get('kind') != 'reference'}
    cells = list(_walk(value)) if isinstance(value, dict) else []
    if 'no_star_at_p1' in post and 'P1' in tiers:
        for r, k, x in cells:
            if STAR_RE.search(k.lower()) and x not in (None, False):
                out.append(f'S15: a star on {r or k} with a P1 image')
    if 'reading_only' in post:
        flat_feature = value.get('feature') if isinstance(value, dict) else None
        for r, k, x in cells:
            row = r if r is not None else flat_feature
            if row in READING_ONLY and not _is_reading_key(k) and x not in (None, False) + READING_ONLY_VERDICTS:
                out.append(f'S15 (Y-4): {row} carries a {k}')
    if 'whole_edit_logged' in post:
        for r, k, x in cells:
            for name in (r, k, x if isinstance(x, str) else None):
                if isinstance(name, str) and any(m in name.lower() for m in WHOLE_EDIT_MARKS):
                    out.append('S15 (T3-6): the whole-edit test is printed')
                    break
    if 'pair_form_only' in post:
        forms = [x for r, k, x in cells if k == 'form']
        if not forms:
            out.append('S14 (Y-4): no form key')
        elif any(f != 'pair' for f in forms):
            out.append('S14 (Y-4): a form other than pair')
    return out


# ------------------------------------------------------------------------------------------------ no leak
# Ruling of 16 Nov ~10:00 (copied by P4): a match render's record carries the reference's env and EV, the answer to the
# env task; no value of a reference's or a match render's light or ev group may reach the agent (replies, refusal and
# error texts). Two layers: the client sends the service every record key but a whitelist (version, the camera group,
# CLEAR_VARIES) as keyed tokens only (client._redact: bodies never see an env, EV, slot or face value), and every
# printed value and body or provider refusal text is scanned for any token and for the leaf strings of the keys
# scanned_keys() names (the light and ev groups, slots, shot_key, face, unlisted keys; leak_problems). Numbers are
# not scanned (a measured number may equal a record number by chance); the whitelist redaction keeps them out.
SECRET_MIN = 6


TOKEN_RE = re.compile(r'h:[0-9a-f]{32}')


def _strings(x, depth=0, keys=True):
    """Every string in x: values at any depth, and dict keys too unless keys=False (leaf values only)."""
    if depth > 8:
        return
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            if keys and isinstance(k, str):
                yield k
            yield from _strings(v, depth + 1, keys)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _strings(v, depth + 1, keys)


# what a body may read in clear (review MUST 2, ruled 16 Nov 10:2x): the version, the camera group, and these 'varies'
# keys; every other key (the light and ev groups, slots: it carries kelvin, tint_offset and ev; shot_key; face; any key
# not listed) goes to the service as a keyed token
CLEAR_VARIES = ('view', 'tier', 'res', 'projection', 'face_px_box', 'face_box', 'clay')


def clear_keys(shot):
    row = SHOT_TABLE.get(shot.get('version')) if isinstance(shot, dict) else None
    if row is None or row.get('confirmed') is not True:
        return {'version'}
    return {'version'} | set(row['camera']) | set(CLEAR_VARIES)


def hidden_keys(shot):
    """The keys of a record whose values never leave the authority: every key but clear_keys() (whitelist)."""
    if not isinstance(shot, dict):
        return set()
    return set(shot) - clear_keys(shot)


# what the leak scan looks for (review round 2, SHOULD A): leaf strings of the light and ev groups, of these varies
# keys, and of any key the version does not list. The other varies keys (denoiser, mask_source, render_build,
# template, parts, mode, bust_edge, h3, ref_id, numpy_*, ...) still go to the service as tokens (hidden_keys) but are
# not scanned: their words ('current', 'registration', 'margin', ...) are ordinary words a body may print.
SCANNED_VARIES = ('slots', 'shot_key', 'face')


def scanned_keys(shot):
    """The keys of a record whose leaf strings no printed value or text may contain. An unknown or unconfirmed
    version: every key but the version."""
    if not isinstance(shot, dict):
        return set()
    row = SHOT_TABLE.get(shot.get('version'))
    if row is None or row.get('confirmed') is not True:
        return set(shot) - {'version'}
    listed = set(row['varies']).union(*(row[g] for g in GROUPS)) | {'version'}
    scan = set(row['light']) | set(row['ev']) | set(SCANNED_VARIES) | (set(shot) - listed)
    return scan & set(shot)


def is_secret_record(img):
    shot = img.get('shot')
    return isinstance(shot, dict) and (img.get('kind') == 'reference' or shot.get('matched') is True or
                                       str(shot.get('view', '')).startswith('match:') or
                                       str(img.get('view', '')).startswith('match:'))


def secret_strings(images, tokens=()):
    """Strings no printed value or text may contain: every leaf string (at least SECRET_MIN long) under the
    scanned_keys() of a reference's or a match render's record, and the redaction tokens of this call."""
    out = {t for t in tokens if isinstance(t, str) and len(t) >= SECRET_MIN}
    for imgs in images.values():
        for img in imgs:
            if not is_secret_record(img):
                continue
            shot = img['shot']
            for k in scanned_keys(shot):
                if k in shot:
                    for x in _strings(shot[k], keys=False):
                        if len(x) >= SECRET_MIN:
                            out.add(x)
    return out


def leak_problems(obj, secrets):
    """Where obj (a value or a text) contains a secret string or any redaction token (h:<32 hex>, of any call: a body
    may have kept an earlier one); [] when clean. The detail names the place, never the secret."""
    out = []
    for i, x in enumerate(_strings(obj)):
        if TOKEN_RE.search(x):
            out.append(f'string {i} carries a redaction token')
        elif secrets and any(sec in x for sec in secrets):
            out.append(f'string {i} carries a hidden record value')
    return out


def check_result(spec, value, log, images):
    """All post-checks; raises Defect on the first class of problem found (non-finite first)."""
    nf = finite_problems(value) + finite_problems(log, 'log')
    if nf:
        raise Defect('a non-finite result', '; '.join(nf[:8]))
    vp = value_problems(spec, value)
    if vp:
        raise Defect('a malformed result', '; '.join(vp[:8]))
    if not isinstance(log, dict):
        raise Defect('a malformed result', 'log is not a dict')
    try:
        json.dumps(log, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise Defect('a malformed result', f'log is not JSON: {type(e).__name__}')
    rp = rule_problems(spec, value, images)
    if rp:
        raise Defect('a rule check failed', '; '.join(rp[:8]))
