"""Plain-word views of the records, for the page's four views. Pure functions: no file is opened here (data.Store
reads; this module names things). Standard library only.

    type_of(quota_key)            {key, label, blurb, group}: the task type in plain words
    status_of(group, status)      {key, label, why}: kept / waiting / running / dropped / failed, and the reason
    scene_of(calls)               the scene a list of calls builds: skin, eyes, world, lights, camera
    person_calls(target)          a staged person's target.json as the same call list (their own lit scene)
    setup_of(scene)               {key, label}: the light set-up in words
    model_edits(server_calls)     what the conversation's code changed: [{area, what, value}]
    caption(calls, code, name)    one plain sentence for a step of the conversation
    limits_of(system_text)        {feature: {group, limit_mm}} read from the system prompt's FACE block
    training_text(system, turns)  the example as one text, in the order it is trained on
    EnvNames(ids)                 environment ids -> ordinals ('place 12'); .mask(text) hides the ids in any text
    variation(rows, extra)        the tallies of the "what varies" view
"""
import json
import re

# (quota key, label, group, blurb)
TYPES = [
    ('full_episode', 'Full build', 'full',
     'Start from a neutral head and build the person in the reference photos: match the camera and the light, '
     'pick the skin, move the face features, and check each step with renders and measurements.'),
    ('face_delta', 'Face edit', 'edit', 'Move one face feature by a stated number of millimetres.'),
    ('skin_edit', 'Skin edit', 'edit', 'Change one skin setting: tone, redness, shine or fine detail.'),
    ('camera_edit', 'Camera edit', 'edit',
     'Change one camera setting: angle, lens, framing, aperture, white balance or exposure.'),
    ('env_edit', 'Lighting edit', 'edit', 'Change the light: another place, a plain grey studio, or one more lamp.'),
    ('eyes_edit', 'Eye edit', 'edit', 'Make the whites of the eyes brighter or darker.'),
    ('partial_update', 'Change one value, keep the rest', 'edit',
     'Change one value of a setting and leave its other values exactly as they are.'),
    ('recovery/fix_traceback', 'Fix a failed step', 'recovery',
     'The step before crashed with an error. Read the error and make the edit it meant to make.'),
    ('recovery/undo_replace/plain', 'Undo and replace', 'recovery',
     'The last edit was wrong. Take it back and make a different one.'),
    ('recovery/undo_replace/clamp', 'Undo and replace, near the limit', 'recovery',
     'Take the last edit back first: stacked on top of it, the new edit would run past the allowed range.'),
    ('recovery/undo_replace_keep', 'Keep and add', 'recovery',
     'The last edit was right. Leave it alone and add one more.'),
]
TYPE_BY_KEY = {t[0]: t for t in TYPES}
GROUPS = [('full', 'Full builds'), ('edit', 'Single edits'), ('recovery', 'Recoveries')]

TONES = {'T1_light': 'Light', 'T2_medium': 'Medium', 'T3_tan': 'Tan', 'T4_deep': 'Deep'}
PLACES = {'home': 'Home', 'office': 'Office', 'park_nature': 'Park or nature', 'studio': 'Photo studio',
          'night': 'Night', 'beach_mountain': 'Beach or mountain', 'built': 'Built grey studio'}
# things a reader looks for that a run may not have: key, label, call prefixes that prove it is there, search words,
# the sentence to say when no example uses it
TOPICS = (
    ('hair', 'Hair', ('hair.',), ('hair', 'hairstyle', 'haircut', 'bald', 'fringe'),
     'No example grows, colours or removes hair. Every head is bare.'),
    ('brows', 'Eyebrows', ('brows.', 'brow.', 'eyebrows.'), ('eyebrow', 'eyebrows', 'brows'),
     'No example builds eyebrows. (Brow height and brow ridge are bone shape, and those do vary.)'),
    ('iris', 'Eye colour', ('eyes.set_iris', 'eyes.set_pupil', 'iris.'), ('iris', 'pupil', 'eye colour', 'eye color'),
     'No example sets the colour of the eyes. They keep the colour the head model comes with.'),
    ('lashes', 'Eyelashes', ('lashes.', 'lash.'), ('lash', 'lashes', 'eyelash', 'eyelashes'), 'No example builds eyelashes.'),
    ('beard', 'Beard', ('beard.', 'stubble.'), ('beard', 'stubble', 'moustache', 'mustache'),
     'No example grows a beard. A stubble shadow, where you see one, is painted into the skin texture.'),
    ('clothes', 'Clothes', ('clothes.', 'clothing.', 'garment.'), ('clothes', 'clothing', 'shirt', 'garment', 'jacket'),
     'No example dresses the head. Bare neck and shoulders in every picture.'),
)


def absent_of(names, expressions=None, lenses=None, mesh=None):
    """What this run does not have, for the "not in this run" strip and for a search that finds nothing:
    [{key, label, text, words}]. names: every call name the examples use; expressions: {name: renders};
    lenses: the distinct lens values of the scenes; mesh: {verts, tris}."""
    names = [str(n) for n in names or ()]
    out = [{'key': k, 'label': label, 'text': text, 'words': list(ws)} for k, label, pre, ws, text in TOPICS
           if not any(n.startswith(pre) for n in names)]
    ex = {(k or 'neutral'): v for k, v in (expressions or {}).items()}
    if len(ex) <= 1:
        only = next(iter(ex), 'neutral')
        out.append({'key': 'expression', 'label': 'Expressions', 'words': ['expression', 'smile', 'smiling', 'frown'],
                    'text': f'Every face is {words(only)}' + (f' in all {sum(ex.values()):,} renders the code asked for.'
                                                              if ex else '.') + ' No example changes the expression.'})
    if mesh and mesh.get('verts'):
        out.append({'key': 'mesh', 'label': 'Mesh', 'words': ['mesh', 'topology', 'vertices', 'triangles', 'polygons'],
                    'text': f'One mesh for every head: {mesh["verts"]:,} points and {mesh["tris"]:,} triangles, always '
                            'connected the same way. Only the positions of the points change.'})
    ls = sorted(set(lenses or ()))
    if len(ls) == 1:
        out.append({'key': 'lens', 'label': 'Lens', 'words': ['lens', 'focal', 'zoom', 'wide'],
                    'text': f'Every scene is shot with the same {_num(ls[0], 0)} mm lens.'})
    return out

LIGHT_KINDS = {'softbox': 'Softbox', 'window': 'Window', 'ceiling': 'Ceiling light', 'lamp': 'Lamp', 'flash': 'Flash',
               'fill': 'Fill light', 'screen': 'Screen glow', 'shop_window': 'Shop window', 'street_lamp': 'Street lamp',
               'pendant': 'Pendant lamp', 'ring': 'Ring light'}
RIGS = {'studio': 'Three-light studio', 'window': 'Window light and a bounce', 'top': 'Top light and a fill from below',
        'hard': 'Hard key light and a fill'}
ANGLES = {'front': 'Front', 'threequarter': 'Three-quarter', 'profile': 'Profile', 'high': 'From above', 'low': 'From below',
          'close': 'Close-up'}
REASONS = {
    'adult': 'It was made, but its face did not pass the adults-only check, so it is left out of the training set.',
    'oracle_failed:cell_failed_twice': 'The code failed at the same step twice, so the attempt was stopped. Nothing '
                                       'was written.',
    'rebuild': 'The saved head did not rebuild to the same head, so the example was left out.',
    'export': 'The head could not be saved, so the example was left out.',
}
# what the software says when it refuses a call -> why, in plain words (first match wins)
REFUSALS = (
    (r'flipped triangle', 'the change would have turned part of the face surface inside out'),
    (r'fails its guards|guard', 'the change would have broken the face surface'),
    (r'outside|out of range|not in range|\bvalid\b|at most|at least', 'the value it asked for is outside what the '
                                                                    'software allows'),
    (r'budget', 'the budget of renders was used up'),
    (r'unknown|no such|not found', 'it asked for something the software does not have'),
)


def words(name):
    return str(name or '').replace('_', ' ').strip()


def type_of(key, kind=None):
    t = TYPE_BY_KEY.get(key)
    if t is None:
        return {'key': str(key or '?'), 'label': words(key).replace('/', ', ').capitalize() or 'Other',
                'group': 'full' if kind == 'full' else 'edit', 'blurb': ''}
    return {'key': t[0], 'label': t[1], 'group': t[2], 'blurb': t[3]}


def failure_words(failure, cells=None):
    """One failed step in plain words, from data.Store's failure dict {cell, source, message}: no error class, no
    rule codes. '' when there is nothing to say."""
    f = failure if isinstance(failure, dict) else {}
    msg, src = str(f.get('message') or ''), str(f.get('source') or '')
    if not src and not isinstance(f.get('cell'), int):
        return ''                                       # dropped by a check after it was made: no failed step
    m = re.search(r'cg\.([a-z_]+(?:\.[a-z_0-9]+)?)\(', src)
    e = edit_of(m.group(1), {}) if m else None
    what = f'a change of {e["what"]}' if e and e.get('what') else f'"{words(m.group(1).replace(".", " "))}"' if m \
        else 'something'
    why = next((w for pat, w in REFUSALS if re.search(pat, msg, re.I)), 'the software refused the request')
    k = f.get('cell')
    where = (f'In its {_nth(k)} piece of code' + (f' of {cells}' if isinstance(cells, int) and cells >= k else '')) \
        if isinstance(k, int) and not isinstance(k, bool) and k > 0 else 'At one step'
    return f'{where} the code asked for {what}. The software refused: {why}.'


def _nth(k):
    return f'{k}{"th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")}'


def status_of(group, status, rerun=False):
    """group, status: data.Store's summary fields ('kept', 'queued', 'written', 'refused', 'started', ...); rerun: the
    run's journal marks this attempt to be made again."""
    if group == 'refused' and rerun:
        r = status.split(':', 1)[1] if ':' in status else ''
        return {'key': 'again', 'label': 'To be made again',
                'why': (REASONS.get(r) or 'This attempt was stopped and nothing was written.')
                + ' The run has marked this example to be made again.'}
    if group == 'kept':
        return {'key': 'kept', 'label': 'Kept', 'why': 'In the training set.'}
    if group in ('queued', 'written'):
        return {'key': 'waiting', 'label': 'Waiting for its check',
                'why': 'Made. It joins the training set once the adults-only check has looked at it.'}
    if group == 'started':
        return {'key': 'running', 'label': 'Being made now', 'why': 'This one is still being made.'}
    if group == 'refused':
        r = status.split(':', 1)[1] if ':' in status else ''
        return {'key': 'dropped', 'label': 'Dropped',
                'why': REASONS.get(r) or (f'Dropped by the rule "{words(r).replace(":", ": ")}".' if r else
                                          'Dropped by a quality rule.')}
    return {'key': 'failed', 'label': 'Did not finish',
            'why': 'A machine problem stopped this attempt. It does not count for or against the data.'}


# ------------------------------------------------------------------------------------------------------ the scene
def _f(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x else None


def scene_of(calls):
    """The scene a call list builds. calls: [{name, args}] in order. set_* replaces the values it names, add_light
    adds, clear_lights empties, a world call replaces the world."""
    s = {'skin': {'set': None, 'tone': None, 'lighter': 0.0, 'warmer': 0.0, 'oiliness': None, 'detail': None,
                  'redness': {}},
         'eyes': {'whites': None}, 'world': None, 'lights': [], 'other': {},
         'camera': {'yaw': None, 'pitch': None, 'roll': None, 'lens': None, 'fstop': None, 'dof': None,
                    'face_frac': None, 'face_y': None, 'offset_x': None, 'kelvin': None, 'tint': None, 'ev': None}}
    cam = s['camera']
    for c in calls or ():
        n, a = c.get('name'), c.get('args') or {}
        if n == 'skin.set_texture':
            s['skin']['set'] = a.get('index')
        elif n == 'skin.set_tone':
            s['skin']['tone'] = a.get('tone')
        elif n == 'skin.set_tone_offset':
            for k, key in (('lighter', 'lighter_share'), ('warmer', 'warmer_share')):
                if _f(a.get(key)) is not None:
                    s['skin'][k] = _f(a[key])
        elif n == 'skin.set_oiliness':
            s['skin']['oiliness'] = _f(a.get('share'))
        elif n == 'skin.set_detail':
            s['skin']['detail'] = _f(a.get('strength'))
        elif n == 'skin.set_redness' and isinstance(a.get('region'), str):
            s['skin']['redness'][a['region']] = _f(a.get('share'))
        elif n == 'eyes.set_sclera_brightness':
            s['eyes']['whites'] = _f(a.get('gain'))
        elif n == 'env.clear_lights':
            s['lights'] = []
        elif n == 'env.set_hdri':
            old = s['world'] if (s['world'] or {}).get('kind') == 'place' else {}
            s['world'] = {'kind': 'place', 'env': a.get('hdri_id', old.get('env')),
                          'turn': _f(a.get('rotation_deg', old.get('turn'))),
                          'strength': _f(a.get('strength', old.get('strength')))}
        elif n == 'env.set_grey_world':
            s['world'] = {'kind': 'grey', 'level': _f(a.get('level'))}
        elif n == 'env.add_light':
            s['lights'].append({'kind': a.get('kind'), 'name': a.get('name'), 'az': _f(a.get('azimuth_deg')),
                                'el': _f(a.get('elevation_deg')), 'power': _f(a.get('power_w')),
                                'kelvin': _f(a.get('colour_k')), 'dist': _f(a.get('distance_m')),
                                'size': _f(a.get('size_m'))})
        elif n == 'camera.set_view':
            for k, key in (('yaw', 'yaw_deg'), ('pitch', 'pitch_deg'), ('roll', 'roll_deg')):
                if _f(a.get(key)) is not None:
                    cam[k] = _f(a[key])
        elif n == 'camera.set_lens':
            cam['lens'] = _f(a.get('focal_mm'))
        elif n == 'camera.set_aperture':
            if _f(a.get('fstop')) is not None:
                cam['fstop'] = _f(a['fstop'])
            if isinstance(a.get('dof'), bool):
                cam['dof'] = a['dof']
        elif n == 'camera.set_framing':
            for k in ('face_frac', 'face_y', 'offset_x'):
                if _f(a.get(k)) is not None:
                    cam[k] = _f(a[k])
        elif n == 'camera.set_white_balance':
            if _f(a.get('kelvin')) is not None:
                cam['kelvin'] = _f(a['kelvin'])
            if _f(a.get('tint_offset')) is not None:
                cam['tint'] = _f(a['tint_offset'])
        elif n == 'camera.set_ev_offset':
            cam['ev'] = _f(a.get('ev'))
        else:                                   # a family with no words of its own (hair, brows, iris ...): as it is
            e = edit_of(str(n), a)
            if e and e.get('generic'):
                s['other'][str(n)] = {'area': e['area'], 'what': e['what'], 'value': e['value'] or 'yes'}
    return s


_ENV_TOOLS = {'env.lights_clear': 'env.clear_lights', 'env.hdri': 'env.set_hdri', 'env.light': 'env.add_light',
              'env.world_grey': 'env.set_grey_world', 'camera.white_balance': 'camera.set_white_balance'}


def person_calls(target):
    """A staged person's target.json as [{name, args}]: their skin, eyes, light and the front shot's camera. This is
    the scene of their first reference photo, and the starting scene of every single-edit task on that person."""
    out = []
    if not isinstance(target, dict):
        return out
    for dom in ('skin', 'eyes'):
        for c in ((target.get(dom) or {}).get('calls')) or []:
            if isinstance(c, (list, tuple)) and len(c) == 2 and isinstance(c[0], str) and isinstance(c[1], dict):
                out.append({'name': c[0], 'args': c[1]})
    for c in (((target.get('env') or {}).get('record') or {}).get('calls')) or []:
        if isinstance(c, dict) and c.get('tool') in _ENV_TOOLS:
            out.append({'name': _ENV_TOOLS[c['tool']], 'args': {k: v for k, v in (c.get('args') or {}).items()
                                                               if v is not None}})
    shots = target.get('shots') or []
    if shots and isinstance(shots[0], dict):
        for n, a in (shots[0].get('slots') or {}).items():
            if isinstance(a, dict):
                out.append({'name': n, 'args': a})
    return out


def angles_of(target):
    """The camera angles of a person's reference photos, in order: ['front', 'profile', 'close'] ..."""
    out = []
    for sh in (target or {}).get('shots') or []:
        name = str(sh.get('pilot_name') or '')
        key = next((k for k in ('front', 'threequarter', 'profile', 'high', 'low', 'close') if f'_{k}_' in name), None)
        v = ((sh.get('slots') or {}).get('camera.set_view')) or {}
        out.append({'key': key or 'front', 'ref': sh.get('ref'), 'yaw': _f(v.get('yaw_deg')),
                    'pitch': _f(v.get('pitch_deg'))})
    return out


def setup_of(scene):
    """{key, label}: the light set-up of a scene in words."""
    w, lights = scene.get('world') or {}, scene.get('lights') or []
    rigs = {str(li.get('name') or '').split('_')[1] for li in lights if str(li.get('name') or '').startswith('rig_')
            and str(li.get('name')).count('_') >= 2}
    if w.get('kind') == 'grey' or (rigs and w.get('kind') != 'place'):
        r = sorted(rigs)[0] if rigs else None
        return {'key': f'rig_{r}' if r else 'grey', 'label': RIGS.get(r) or ('Plain grey studio' if not lights else
                                                                             f'Grey studio, {len(lights)} lights')}
    if w.get('kind') == 'place':
        n = len(lights)
        return {'key': f'place{min(n, 3)}', 'label': 'A real place, no added light' if n == 0 else
                f'A real place plus {n} added light{"s" if n > 1 else ""}'}
    return {'key': 'none', 'label': 'No light set'}


# ----------------------------------------------------------------------------------------------- what the code did
def _trim(s):
    return s.rstrip('0').rstrip('.') if '.' in s else s


def _sgn(v, unit='', d=1):
    v = _f(v)
    if v is None:
        return '?'
    s = _trim(f'{v:+.{d}f}')
    if s in ('+0', '-0'):
        s = '0'
    return s.replace('-', '−') + unit


def _num(v, d=2):
    v = _f(v)
    if v is None:
        return '?'
    s = _trim(f'{v:.{d}f}')
    return ('0' if s == '-0' else s).replace('-', '−')


def _pct(v, d=0):
    v = _f(v)
    return '?' if v is None else _num(100 * v, d) + '%'


# ------------------------------------------------------------------------------------- the software's answers
_KV = re.compile(r'(\w+)=(-?\d+(?:\.\d+)?|None)')
_CELL = re.compile(r'^\[cell \d+ (ok|failed)(?:; (.*))?\]$')


def _pic_name(tag):
    m = re.fullmatch(r'(ref|r[a-z]*)(\d+)', str(tag or ''))
    if not m:
        return 'a picture'
    return f'reference photo {m.group(2)}' if m.group(1) == 'ref' else f'render {m.group(2)}'


def reply_words(text, groups=()):
    """What the software answered, line by line in plain words: [{t, kind ('ok' | 'bad' | '')}]. The text itself is
    what the model reads and stays available next to this; here a reader gets the meaning without the field names.
    groups: data.parse_reply's groups of the same reply (they carry the face region of each colour comparison)."""
    out, regions = [], [g.get('region') for g in groups or () if g.get('kind') == 'compare_colour']
    lines, n_colour, shape_rows, k = str(text or '').splitlines(), 0, 0, 0

    def say(t, kind=''):
        out.append({'t': t, 'kind': kind})

    while k < len(lines):
        ln = lines[k].strip()
        k += 1
        kv = {a: (None if b == 'None' else float(b)) for a, b in _KV.findall(ln)}
        m = _CELL.match(ln)
        if not ln:
            continue
        if m:
            if m.group(1) == 'failed':
                say('This piece of code failed. Nothing it tried was kept.', 'bad')
                continue
            rest = m.group(2) or ''
            c, r = re.search(r'(\d+) calls? logged', rest), re.search(r'renders (\d+) of (\d+) used', rest)
            say('Done.' + (f' {c.group(1)} change{"" if c.group(1) == "1" else "s"} recorded.' if c else '')
                + (f' {r.group(1)} of {r.group(2)} renders used so far.' if r else ''), 'ok')
        elif ln.startswith('submit:'):
            c, s = re.search(r'\((\d+) calls?\)', ln), re.search(r'(\d+) final shots?', ln)
            say('Submitted. The software saved the character'
                + (f' ({c.group(1)} change{"" if c.group(1) == "1" else "s"})' if c else '')
                + (', built it again from nothing and got the same result' if 'identical' in ln else '')
                + (f', and took {s.group(1)} check shots' if s else '') + '. The example ends here.', 'ok')
        elif ln.startswith('compare_colour '):
            region = regions[n_colour] if n_colour < len(regions) else None
            n_colour += 1
            m2 = re.match(r'compare_colour (\S+) vs (\S+):', ln)
            where = {'sclera': 'whites of the eyes'}.get(region, words(region)) if region else 'skin'
            say(f'Colour of the {where}, {_pic_name(m2.group(1)) if m2 else "reference"} against '
                f'{_pic_name(m2.group(2)) if m2 else "render"}: a gap of {_num(kv.get("de2000"), 1)} '
                '(under about 2 is hard to see).')
        elif ln.startswith('compare_shape '):
            m2 = re.match(r'compare_shape (\S+) vs (\S+):', ln)
            shape_rows = 0
            while k < len(lines) and re.match(r'\s*\w+: -?[\d.]+ -?[\d.]+ -?[\d.]+ \w+\s*$', lines[k]):
                k += 1
                shape_rows += 1
            say(f'Face measured in {_pic_name(m2.group(1)) if m2 else "the reference"} and in '
                f'{_pic_name(m2.group(2)) if m2 else "the render"}: {shape_rows} features, in the table below.')
        elif ln.startswith('camera_pose '):
            got = [f'{w} {_sgn(kv[key], "°", 1)}' for key, w in (('yaw_deg', 'turned'), ('pitch_deg', 'tilted'),
                                                                ('roll_deg', 'rolled')) if kv.get(key) is not None]
            say(f'Camera angle read from {_pic_name(ln.split()[1].rstrip(":"))}: ' + (', '.join(got) or 'not readable') + '.')
        elif ln.startswith('light '):
            parts = []
            if kv.get('key_az_deg') is not None:
                parts.append(f'the main light is {_num(abs(kv["key_az_deg"]), 0)}° round to one side of the camera')
            if kv.get('key_fill_ratio') is not None:
                parts.append(f'the lit side is {_num(kv["key_fill_ratio"], 1)} times as bright as the shadow side')
            if kv.get('fit_r2') is not None:
                parts.append(f'quality of this reading {_num(kv["fit_r2"], 2)} on a scale of 0 to 1')
            say(f'Light read from {_pic_name(ln.split()[1].rstrip(":"))}: ' + ('; '.join(parts) or 'not readable') + '.')
        elif ln.startswith('not_measured'):
            say('One light reading could not be taken; the code went on without it.')
        elif re.match(r'place_(\d+|other): (\w+) HDRI', ln):
            m2 = re.match(r'place_(\d+|other): (\w+) HDRI', ln)
            num = f'Place {int(m2.group(1))}' if m2.group(1).isdigit() else 'A place'
            say(f'{num}: {PLACES.get(m2.group(2), words(m2.group(2))).lower()}, a 360° photograph that can light the scene.')
        elif re.match(r'listed \d+$', ln):
            n = int(ln.split()[1])
            say(f'The search found {n} place{"" if n == 1 else "s"}.')
        elif re.match(r'env\.set_\w+: replaced the world', ln):
            say('The new surroundings replaced the old ones: a scene has one at a time.')
        elif re.match(r'camera\.set_white_balance: kelvin (\d+) applied', ln):
            say(f'White balance is now {re.search(r"kelvin (\d+)", ln).group(1)} K.')
        elif re.match(r"\{'[\w']+: ", ln) and ln.endswith('}'):
            pairs = re.findall(r"'(\w+)': (-?[\d.]+|None|True|False|'[^']*')", ln)
            say('Current values read back: ' + ', '.join(f'{words(a)} {b.strip(chr(39))}' for a, b in pairs) + '.')
        elif ln.startswith('Traceback'):
            src = lines[k].strip() if k < len(lines) else ''
            err = lines[k + 1].strip() if k + 1 < len(lines) else ''
            if re.match(r'<cell \d+> line \d+:', src):
                k += 2 if err and not err.startswith('[') else 1
            else:
                src, err = '', src
            m3 = re.search(r'cg\.([a-z_]+\.[a-z_0-9]+)\(', src)
            said = f'The software stopped at the call "{m3.group(1)}"' if m3 else 'The software stopped'
            m4 = re.search(r"Did you mean: '(\w+)'", err)
            if 'has no attribute' in err:
                why = 'there is no command of that name' + (f' (it suggested "{m4.group(1)}")' if m4 else '')
            elif 'unexpected keyword argument' in err:
                arg = re.search(r"argument '(\w+)'", err)
                why = 'the command has no setting called ' + (f'"{arg.group(1)}"' if arg else 'that')
            else:
                why = next((w for pat, w in REFUSALS if re.search(pat, err, re.I)), 'the software refused the request')
            say(f'{said}: {why}.', 'bad')
        elif re.match(r'the cell \d+ raised', ln):
            continue
        else:
            say('Printed: ' + ln[:200])
    return out


def edit_of(name, a, envs=None):
    """One state-changing call in words: {area, what, value, feature?} or None (a measure, a render, a read)."""
    a = a or {}
    if name.startswith('face.adjust_'):
        f = name[len('face.adjust_'):]
        return {'area': 'face', 'what': words(f), 'value': _sgn(a.get('delta_mm'), ' mm', 2), 'feature': f}
    if name == 'skin.set_tone':
        return {'area': 'skin', 'what': 'skin tone', 'value': TONES.get(a.get('tone'), words(a.get('tone'))).lower()}
    if name == 'skin.set_tone_offset':
        parts = []
        for key, up, down in (('lighter_share', 'lighter', 'darker'), ('warmer_share', 'warmer', 'cooler')):
            v = _f(a.get(key))
            if v is not None:
                parts.append(f'{_pct(abs(v), 1)} {up if v >= 0 else down}' if v else f'no {up} or {down}')
        return {'area': 'skin', 'what': 'skin colour fine-tune', 'value': ', '.join(parts)}
    if name == 'skin.set_texture':
        return {'area': 'skin', 'what': 'skin texture set', 'value': f'set {a.get("index")}'}
    if name == 'skin.set_oiliness':
        return {'area': 'skin', 'what': 'skin shine', 'value': _pct(a.get('share'))}
    if name == 'skin.set_detail':
        return {'area': 'skin', 'what': 'pore depth', 'value': f'× {_num(a.get("strength"))}'}
    if name == 'skin.set_redness':
        return {'area': 'skin', 'what': f'redness, {words(a.get("region"))}', 'value': _pct(a.get('share'))}
    if name == 'eyes.set_sclera_brightness':
        return {'area': 'eyes', 'what': 'whites of the eyes', 'value': f'× {_num(a.get("gain"))}'}
    if name == 'env.set_hdri':
        parts = [envs.name(a['hdri_id'])] if envs is not None and a.get('hdri_id') else []
        if _f(a.get('rotation_deg')) is not None:
            parts.append(f'turned {_num(a["rotation_deg"], 0)}°')
        if _f(a.get('strength')) is not None:
            parts.append(f'brightness × {_num(a["strength"])}')
        return {'area': 'light', 'what': 'light from a real place', 'value': ', '.join(parts)}
    if name == 'env.set_grey_world':
        return {'area': 'light', 'what': 'plain grey studio', 'value': f'grey level {_pct(a.get("level"))}'}
    if name == 'env.add_light':
        parts = [LIGHT_KINDS.get(a.get('kind'), words(a.get('kind'))).lower()]
        if _f(a.get('power_w')) is not None:
            parts.append(f'{_num(a["power_w"], 0)} W')
        if _f(a.get('colour_k')) is not None:
            parts.append(f'{_num(a["colour_k"], 0)} K')
        return {'area': 'light', 'what': 'added light', 'value': ', '.join(parts)}
    if name in ('env.clear_lights', 'env.remove_light'):
        return {'area': 'light', 'what': 'removed lights', 'value': ''}
    if name == 'camera.set_view':
        parts = [f'{k} {_sgn(a[key], "°", 1)}' for k, key in (('yaw', 'yaw_deg'), ('pitch', 'pitch_deg'),
                                                               ('roll', 'roll_deg')) if key in a]
        return {'area': 'camera', 'what': 'camera angle', 'value': ', '.join(parts)}
    if name == 'camera.set_lens':
        return {'area': 'camera', 'what': 'lens', 'value': f'{_num(a.get("focal_mm"), 0)} mm'}
    if name == 'camera.set_aperture':
        parts = [f'f/{_num(a["fstop"], 1)}'] if 'fstop' in a else []
        if isinstance(a.get('dof'), bool):
            parts.append('background blur on' if a['dof'] else 'everything sharp')
        return {'area': 'camera', 'what': 'aperture', 'value': ', '.join(parts)}
    if name == 'camera.set_framing':
        lab = {'face_frac': 'face is {} of the frame height', 'face_y': 'vertical position {} of the frame height',
               'offset_x': 'sideways shift {} of the frame width'}
        return {'area': 'camera', 'what': 'framing', 'value': ', '.join(lab[k].format(_pct(a[k])) for k in lab if k in a)}
    if name == 'camera.set_white_balance':
        parts = [f'{_num(a["kelvin"], 0)} K'] if 'kelvin' in a else []
        if 'tint_offset' in a:
            parts.append(f'tint {_sgn(a["tint_offset"], "", 1)}')
        return {'area': 'camera', 'what': 'white balance', 'value': ', '.join(parts)}
    if name == 'camera.set_ev_offset':
        return {'area': 'camera', 'what': 'exposure', 'value': f'{_sgn(a.get("ev"), "", 2)} stops'}
    if name == 'doc.undo':
        return {'area': 'undo', 'what': 'took back the last step', 'value': ''}
    if name == 'doc.restore':
        return {'area': 'undo', 'what': 'went back to a saved point', 'value': ''}
    # a call family this file has no words for yet (hair, brows, iris ...): say it with its own name and arguments
    fam, _, rest = name.partition('.')
    verb = next((v for v in _CHANGE_VERBS if rest.startswith(v)), None)
    if fam and verb and fam not in ('doc', 'measure'):
        what = words(rest[len(verb):] if verb.endswith('_') and len(rest) > len(verb) else rest)
        if verb in ('grow_', 'add_', 'remove', 'clear', 'reset'):
            what = words(rest)
        vals = [_named_value(k, v, len(a) > 1) for k, v in a.items()
                if 'hdri' not in k and isinstance(v, (str, int, float)) and not isinstance(v, bool)][:4]
        return {'area': fam, 'what': what if what.startswith(words(fam)) else f'{words(fam)} {what}',
                'value': ', '.join(vals), 'generic': True}
    return None


_CHANGE_VERBS = ('set_', 'adjust_', 'add_', 'remove', 'clear', 'grow_', 'mix_', 'apply_', 'reset', 'start_from')


def _plain_value(v):
    return _num(v, 3) if isinstance(v, (int, float)) else words(v)


_UNITS = (('_mm', ' mm'), ('_deg', '°'), ('_m', ' m'), ('_k', ' K'), ('_kelvin', ' K'))


def _named_value(key, v, named=True):
    """'length 12 mm' for length_mm=12: a unit carried in the argument's name goes after the number."""
    unit = next((u for end, u in _UNITS if key.endswith(end) and isinstance(v, (int, float))), '')
    k = key[:-len(next(end for end, u in _UNITS if key.endswith(end)))] if unit else key
    val = _plain_value(v) + unit
    return f'{words(k)} {val}' if named and k else val


def replay(server_calls):
    """The conversation's state-changing calls, replayed in order with undo. An undo takes back whole earlier steps
    (cg.doc.undo(cells=n): the last n steps that changed something), never calls of its own step.
    -> ([{turn, live: [calls still in force after this turn], undone: [calls this turn took back]}], why): why is a
    sentence when the replay cannot be trusted (a restore, a redo, an undo past the start)."""
    cells, out, why = [], [], None                      # cells: [[turn, [calls]]]
    for c in server_calls or ():
        t = c.get('turn') if isinstance(c, dict) else None
        if not isinstance(t, int) or isinstance(t, bool) or t < 0:
            continue
        n, a = str(c.get('name') or ''), c.get('args') or {}
        if not out or out[-1]['turn'] != t:
            out.append({'turn': t, 'live': [], 'undone': []})
        if n == 'doc.undo':
            k = a.get('cells', 1)
            k = int(k) if isinstance(k, (int, float)) and not isinstance(k, bool) and k >= 1 else 1
            done, cur = [x for x in cells if x[0] != t], [x for x in cells if x[0] == t]
            if k > len(done):
                why = 'an undo reaches back past the start of the conversation'
            cut = max(0, len(done) - k)
            for x in done[cut:]:
                out[-1]['undone'] += x[1]
            cells = done[:cut] + cur
        elif n in ('doc.restore', 'doc.redo'):
            why = f'the code goes back to a saved point ({n.split(".")[1]}), which this viewer does not replay'
        else:
            e = edit_of(n, a)
            if e and e['area'] != 'undo':
                if not cells or cells[-1][0] != t:
                    cells.append([t, []])
                cells[-1][1].append(c)
        out[-1]['live'] = [x for cell in cells for x in cell[1]]
    return out, why


def net_of(calls, envs=None):
    """What a list of calls adds up to: one entry per thing changed. Face moves of one feature are summed
    ({..., value '+9.6 mm', n: how many moves}); a set_* shows its last value; added lights are listed one by one."""
    face, other, lights = {}, {}, []
    for c in calls or ():
        a = c.get('args') or {}
        e = edit_of(str(c.get('name') or ''), a, envs)
        if not e or e['area'] == 'undo':
            continue
        if e.get('feature'):
            f = face.setdefault(e['feature'], {'area': 'face', 'what': e['what'], 'feature': e['feature'], 'mm': 0.0,
                                               'n': 0})
            f['mm'] += _f(a.get('delta_mm')) or 0.0
            f['n'] += 1
        elif e['what'] == 'added light':
            lights.append(dict(e, n=1))
        elif e['what'] == 'removed lights':
            lights = []
            other[(e['area'], e['what'])] = dict(e, n=1)
        else:
            other[(e['area'], e['what'])] = dict(e, n=other.get((e['area'], e['what']), {}).get('n', 0) + 1)
    out = list(other.values()) + lights
    for f in face.values():
        mm = round(f.pop('mm'), 2)
        out.append(dict(f, value=_sgn(mm, ' mm', 2) if mm else '0 mm'))
    return out


def link_rows(rows):
    """Tie the examples that fell out to what took their place, in place: a later attempt at the same task
    (row['next_try'] = its id), or, for a dropped one, the spare of the same kind made after it (replaced_by /
    replaces). The run's files do not name the pair, so spares are matched to drops in order, kind by kind."""
    by_task = {}
    for r in rows:
        r['next_try'] = r['replaced_by'] = r['replaces'] = None
        by_task.setdefault(r['task'], []).append(r)
    for tries in by_task.values():
        tries.sort(key=lambda r: r['attempt'])
        for a, b in zip(tries, tries[1:]):
            a['next_try'] = b['id']
    kinds = {}
    for r in rows:
        last = by_task[r['task']][-1] is r
        if last and r.get('status') == 'dropped' and not r.get('spare'):
            kinds.setdefault(r['type'], ([], []))[0].append(r)
        elif last and r.get('spare'):
            kinds.setdefault(r['type'], ([], []))[1].append(r)
    for drops, spares in kinds.values():
        for d, s in zip(sorted(drops, key=lambda r: r['n']), sorted(spares, key=lambda r: r['n'])):
            d['replaced_by'], s['replaces'] = s['id'], d['id']


def _close(a, b, tol):
    return a is not None and b is not None and abs(a - b) <= tol


def match_of(want, got, live, envs=None, shape=None):
    """A full build against its reference, setting by setting: [{what, want, got, same (True/False/None), note}].
    want: the person's scene (what the reference photos show); got: the scene the code ended with; live: the code's
    calls still in force; shape: the last feature-by-feature measurement [{name, delta, over}]."""
    names = {str(c.get('name')) for c in live or ()}
    ws, gs, ww, gw = want['skin'], got['skin'], want.get('world') or {}, got.get('world') or {}
    rows = []

    def row(what, w, g, same, note=''):
        rows.append({'what': what, 'want': w, 'got': g, 'same': same, 'note': note})

    tone = lambda t: TONES.get(t, words(t)).lower() if t else 'not set'
    row('Skin tone', tone(ws.get('tone')), tone(gs.get('tone')), ws.get('tone') == gs.get('tone'),
        '' if 'skin.set_tone' in names else 'The code never set it.')
    setn = lambda v: f'set {v}' if v is not None else 'not set'
    row('Skin texture', setn(ws.get('set')), setn(gs.get('set')), ws.get('set') == gs.get('set'),
        '' if 'skin.set_texture' in names else 'The code never picks a texture: the head keeps the one it started with.')
    fine = lambda s: ', '.join(p for p in (f'shine {_pct(s["oiliness"])}' if s.get('oiliness') is not None else '',
                                           f'pore depth × {_num(s["detail"])}' if s.get('detail') is not None else '')
                               if p)
    touched = names & {'skin.set_oiliness', 'skin.set_detail', 'skin.set_redness'}
    row('Skin shine and pores', fine(ws) or 'not set', fine(gs) or 'left as they were',
        (_close(ws.get('oiliness'), gs.get('oiliness'), 0.05) and _close(ws.get('detail'), gs.get('detail'), 0.05))
        if fine(gs) else None, '' if touched else 'The code never set them.')
    we, ge = want['eyes'].get('whites'), got['eyes'].get('whites')
    row('Whites of the eyes', f'× {_num(we)}' if we is not None else 'not set', f'× {_num(ge)}' if ge is not None
        else 'not set', _close(we, ge, 0.03), '' if 'eyes.set_sclera_brightness' in names else 'The code never set them.')

    def world(w):
        if w.get('kind') == 'place':
            return (envs.name(w.get('env')) if envs is not None else 'a real place') + \
                (f', turned {_num(w["turn"], 0)}°' if w.get('turn') is not None else '') + \
                (f', brightness × {_num(w["strength"])}' if w.get('strength') is not None else '')
        return 'plain grey studio' if w.get('kind') == 'grey' else 'not set'
    same_place = ww.get('kind') == gw.get('kind') and (ww.get('kind') != 'place' or ww.get('env') == gw.get('env'))
    turn = lambda a, b: a is not None and b is not None and min((a - b) % 360, (b - a) % 360) <= 15
    fitted = ww.get('kind') != 'place' or (turn(ww.get('turn'), gw.get('turn'))
                                           and _close(ww.get('strength'), gw.get('strength') or 1.0, 0.1))
    row('Surroundings', world(ww), world(gw), same_place and fitted,
        'The same place, but not turned or dimmed like the reference.' if same_place and not fitted else
        '' if same_place else 'A different place of the same kind.' if ww.get('kind') == gw.get('kind') else '')
    lamp = lambda ls: (f'{len(ls)}: ' + ', '.join(LIGHT_KINDS.get(li.get('kind'), words(li.get('kind'))).lower()
                                                   for li in ls)) if ls else 'none'
    wl = want.get('lights') or []
    added = [{'kind': (c.get('args') or {}).get('kind')} for c in live or () if c.get('name') == 'env.add_light']
    kept = 0 if names & {'env.clear_lights', 'env.remove_light'} else len(got.get('lights') or []) - len(added)
    row('Added lamps', lamp(wl), lamp(added),
        kept <= 0 and sorted(str(li.get('kind')) for li in wl) == sorted(str(li.get('kind')) for li in added),
        f'The reference has {len(wl)}, the code added {len(added)}.'
        + (f' The code never touched the {kept} studio lamps it started with.' if kept > 0 else ''))
    wc, gc = want['camera'], got['camera']
    cam = lambda c: ', '.join(p for p in (f'turned {_sgn(c["yaw"], "°", 1)}' if c.get('yaw') is not None else '',
                                          f'tilted {_sgn(c["pitch"], "°", 1)}' if c.get('pitch') is not None else '',
                                          f'{_num(c["lens"], 0)} mm' if c.get('lens') is not None else '') if p)
    unset = [k for k in ('yaw', 'pitch', 'lens') if wc.get(k) is not None and gc.get(k) is None]
    row('Camera', cam(wc) or 'not set', cam(gc) or 'left as it was',
        all(_close(wc.get(k), gc.get(k), tol) for k, tol in (('yaw', 2), ('pitch', 2), ('lens', 1))
            if wc.get(k) is not None and gc.get(k) is not None) if cam(gc) else None,
        'The code never set the ' + ' or the '.join({'yaw': 'turn', 'pitch': 'tilt', 'lens': 'lens'}[k] for k in unset)
        + ', so only what it did set is compared.' if unset and cam(gc) else '')
    wo, go = want.get('other') or {}, got.get('other') or {}
    for n in list(wo) + [n for n in go if n not in wo]:      # call families this file has no row for: value by value
        w, g = wo.get(n), go.get(n)
        row(((w or g)['what']).capitalize(), w['value'] if w else 'not set', g['value'] if g else 'not set',
            bool(w and g and w['value'] == g['value']), '' if n in names else 'The code never set it.')
    if shape:
        worst = max(shape, key=lambda r: abs(r.get('delta') or 0))
        off = sum(1 for r in shape if r.get('over'))
        row('Measured face features', f'{len(shape)} features', f'largest gap {_num(abs(worst.get("delta") or 0), 1)} mm '
            f'({words(worst.get("name"))})', off == 0,
            'From the last check the code ran on its own render.' + (f' {off} clearly off.' if off else ''))
    return rows


def model_edits(server_calls, envs=None):
    """What the conversation's code changed, in order (the hidden set-up calls, turn < 0, are not the model's)."""
    out = []
    for c in server_calls or ():
        if isinstance(c.get('turn'), int) and c['turn'] >= 0:
            e = edit_of(str(c.get('name')), c.get('args'), envs)
            if e:
                out.append(dict(e, turn=c['turn']))
    return out


def _join(parts):
    parts = [p for p in parts if p]
    if not parts:
        return ''
    s = '; '.join(parts)
    return s[0].upper() + s[1:] + '.'


def caption(calls, code='', name='python', ok=True, envs=None):
    """One plain sentence for a step: what its calls did. calls: the server calls of that turn [{name, args}]."""
    if name == 'submit':
        return 'Hands the head in. The software rebuilds it from the call list alone to prove the list is complete.'
    names = [str(c.get('name')) for c in calls or ()]
    parts = []
    n = names.count
    if n('measure.camera_pose'):
        on_ref = any(str((c.get('args') or {}).get('image', '')).startswith('ref') for c in calls
                     if c.get('name') == 'measure.camera_pose')
        parts.append('measures the camera angle in ' + ('the reference photo' if on_ref else 'its own render'))
    if n('measure.light'):
        parts.append('tries to read the light direction from the reference photo')
    if n('doc.get'):
        parts.append('reads the current settings')
    if 'cg.find(' in (code or ''):
        parts.append('looks up a place with the kind of light the task names')
    tones = n('skin.set_tone')
    edits = [e for e in (edit_of(nm, c.get('args'), envs) for nm, c in zip(names, calls or ())) if e]
    face = [e for e in edits if e['area'] == 'face']
    if tones >= 3 and n('measure.compare_colour') >= 3:
        parts.append(f'tries {tones} skin tones, renders each one and measures which is closest to the reference')
    else:
        for e in edits:
            if e['area'] == 'face':
                continue
            if e['area'] == 'undo':
                parts.append('takes back the last step' if e['what'].startswith('took') else e['what'])
            else:
                parts.append(f'sets {e["what"]}' + (f' ({e["value"]})' if e['value'] else ''))
    if face:
        shown = ', '.join(f'{e["what"]} {e["value"]}' for e in face[:4])
        more = f' and {len(face) - 4} more' if len(face) > 4 else ''
        parts.append(f'moves {len(face)} face feature{"s" if len(face) > 1 else ""}: {shown}{more}')
    r = sum(len((c.get('args') or {}).get('views') or [1]) for c in calls or () if c.get('name') == 'render')
    if r and not (tones >= 3 and n('measure.compare_colour') >= 3):
        final = any((c.get('args') or {}).get('tier') == 'P2' for c in calls if c.get('name') == 'render')
        parts.append(f'renders {"a final-quality picture" if final and r == 1 else f"{r} preview" + ("s" if r > 1 else "")}')
    if n('measure.compare_shape'):
        parts.append('measures the face against the reference, feature by feature, in millimetres')
    if n('measure.compare_colour') and not tones >= 3:
        parts.append('measures the colour difference to the reference')
    if 'cg.show(' in (code or ''):
        parts.append('looks at the picture')
    if not ok:
        return _join(parts + ['the step crashes, so none of it is applied']) if parts else \
            'The step crashes with an error. Nothing is changed.'
    return _join(parts) or 'Runs code that changes nothing in the scene.'


# ------------------------------------------------------------------------------------------- system prompt -> limits
_LIMIT_LINE = re.compile(r'^\s{2}([a-z]+): (.+)$')
_LIMIT_ITEM = re.compile(r'([a-z_]+) (\d+(?:\.\d+)?)')


def limits_of(system_text):
    """{feature: {group, limit}}: the largest allowed move (mm, each way) of each face feature, as the system prompt
    lists them under FACE."""
    out, on = {}, False
    for ln in (system_text or '').splitlines():
        if ln.startswith('FACE'):
            on = True
            continue
        if on and ln and not ln.startswith(' ') and not ln.startswith('cg.face'):
            break
        m = _LIMIT_LINE.match(ln) if on else None
        if m:
            for f, v in _LIMIT_ITEM.findall(m.group(2)):
                out[f] = {'group': m.group(1), 'limit': float(v)}
    return out


_SETS = re.compile(r'set_texture\(index=0\.\.(\d+)\)')


def skin_sets_of(system_text):
    m = _SETS.search(system_text or '')
    return int(m.group(1)) + 1 if m else None


# ------------------------------------------------------------------------------------------------- environment names
# Places a reply can name that no call list names: a search (cg.find) lists the whole catalogue, one per line, and a
# call or an error can quote an id as an argument. These shapes are masked whether or not the id is known.
_ENV_LISTING = (re.compile(r'^([^\s:]+)(?=: [^\n]*\(env\.set_hdri\))', re.M),
                re.compile(r'^([^\s:]+)(?=: [A-Za-z_ ]*\bHDRI\b)', re.M))
_ENV_ARG = re.compile(r'''(hdri(?:_id)?["']?\s*[=:]\s*["'])([^"'\n]+)(?=["'])''')
_ENV_TOKEN = re.compile(r'place_(?:\d{3,}|other)\Z')


def env_ids_in_text(text):
    """Every environment id a piece of code or a reply names by shape (a listing line, an hdri_id argument)."""
    if not isinstance(text, str) or ('hdri' not in text and 'HDRI' not in text):
        return []
    out = [m.group(1) for rx in _ENV_LISTING for m in rx.finditer(text)] + [m.group(2) for m in _ENV_ARG.finditer(text)]
    return [n for n in out if not _ENV_TOKEN.match(n)]


class EnvNames:
    """Environment ids are never shown: each gets an ordinal in sorted order ('place 12 of 75'). Masking fails closed:
    a name in a listing line or an hdri_id argument is replaced even when the table does not know it."""

    def __init__(self, ids=()):
        self.ids = sorted({i for i in ids if isinstance(i, str) and i})
        self.ix = {i: k + 1 for k, i in enumerate(self.ids)}
        self._re = re.compile(r'(?<![A-Za-z0-9_])(?:' + '|'.join(
            re.escape(i) for i in sorted(self.ids, key=len, reverse=True)) + r')(?![A-Za-z0-9_])') if self.ids else None

    def ordinal(self, env_id):
        return self.ix.get(env_id)

    def name(self, env_id):
        k = self.ix.get(env_id)
        return f'place {k}' if k else 'a place'

    def token(self, env_id):
        k = self.ix.get(env_id)
        return f'place_{k:03d}' if k else 'place_other'

    def _shape(self, m):
        return m.group(1) if _ENV_TOKEN.match(m.group(1)) else self.token(m.group(1))

    def mask(self, text):
        if not isinstance(text, str):
            return ''
        if self._re is not None:
            text = self._re.sub(lambda m: self.token(m.group(0)), text)
        if 'hdri' in text or 'HDRI' in text:           # by shape, known or not
            for rx in _ENV_LISTING:
                text = rx.sub(self._shape, text)
            text = _ENV_ARG.sub(lambda m: m.group(1) + (m.group(2) if _ENV_TOKEN.match(m.group(2))
                                                        else self.token(m.group(2))), text)
        return text

    def mask_obj(self, o):
        if isinstance(o, str):
            return self.mask(o)
        if isinstance(o, list):
            return [self.mask_obj(x) for x in o]
        if isinstance(o, dict):
            return {k: self.mask_obj(v) for k, v in o.items()}
        return o


def env_ids_in(calls):
    return [(c.get('args') or {}).get('hdri_id') for c in calls or () if isinstance(c, dict)
            and c.get('name') in ('env.set_hdri', 'env.hdri') and isinstance((c.get('args') or {}).get('hdri_id'), str)]


def scene_lines(scene, envs=None, place=None, meta=None, skin_sets=None):
    """A scene in plain words: [{area, text}] for skin, eyes, light and camera."""
    out, sk, cam, w = [], scene['skin'], scene['camera'], scene.get('world') or {}
    parts = []
    if sk.get('set') is not None:
        parts.append(f'texture set {sk["set"]}' + (f' of {skin_sets}' if skin_sets else ''))
    if sk.get('tone'):
        parts.append(f'{TONES.get(sk["tone"], words(sk["tone"])).lower()} tone')
    for key, up, down in (('lighter', 'lighter', 'darker'), ('warmer', 'warmer', 'cooler')):
        if sk.get(key):
            parts.append(f'{_pct(abs(sk[key]), 1)} {up if sk[key] > 0 else down} than the tone')
    if sk.get('oiliness') is not None:
        parts.append(f'shine {_pct(sk["oiliness"])}')
    if sk.get('detail') is not None:
        parts.append(f'pore depth × {_num(sk["detail"])}')
    if sk.get('redness'):
        vs = [v for v in sk['redness'].values() if v is not None]
        if vs:
            parts.append(f'redness {_pct(min(vs))} to {_pct(max(vs))} over {len(vs)} regions')
    if parts:
        out.append({'area': 'Skin', 'text': ', '.join(parts)})
    other = scene.get('other') or {}
    more = lambda area: [f'{e["what"]} {e["value"]}'.strip() for e in other.values() if e['area'] == area]
    if scene['eyes'].get('whites') is not None or more('eyes'):
        iris = any(n.startswith('eyes.set_iris') for n in other)
        parts = ([f'whites of the eyes × {_num(scene["eyes"]["whites"])}'] if scene['eyes'].get('whites') is not None
                 else []) + more('eyes') + ([] if iris else ['iris colour is the head model\'s default'])
        out.append({'area': 'Eyes', 'text': '; '.join(parts)})
    for area in dict.fromkeys(e['area'] for e in other.values() if e['area'] not in ('eyes', 'skin', 'env', 'camera')):
        out.append({'area': words(area).capitalize(), 'text': '; '.join(more(area))})
    parts = []
    if w.get('kind') == 'place':
        m = meta or {}
        tags = [t for t in (PLACES.get(place, words(place)).lower() if place else None,
                            {'indoor': 'indoors', 'outdoor': 'outdoors'}.get(m.get('environment')),
                            words(m.get('time_of_day')) or None) if t]
        nm = envs.name(w.get('env')) if envs is not None else 'a place'
        parts.append(f'light from a real photographed place ({nm}' + (': ' + ', '.join(tags) if tags else '') + ')')
        if w.get('turn') is not None:
            parts.append(f'turned {_num(w["turn"], 0)}°')
        if w.get('strength') is not None:
            parts.append(f'brightness × {_num(w["strength"])}')
    elif w.get('kind') == 'grey':
        parts.append('plain grey studio' + (f' (grey level {_pct(w["level"])})' if w.get('level') is not None else ''))
    li = scene.get('lights') or []
    if li:
        kinds = [LIGHT_KINDS.get(x.get('kind'), words(x.get('kind'))).lower() for x in li]
        parts.append(f'{len(li)} added light{"s" if len(li) > 1 else ""}: ' + ', '.join(
            f'{k} {_num(x["power"], 0)} W' if x.get('power') is not None else k for k, x in zip(kinds, li)))
    if parts:
        out.append({'area': 'Light', 'text': '; '.join(parts)})
    parts = []
    if cam.get('yaw') is not None or cam.get('pitch') is not None:
        parts.append(f'turned {_sgn(cam.get("yaw") or 0, "°", 1)}, tilted {_sgn(cam.get("pitch") or 0, "°", 1)}'
                     + (f', rolled {_sgn(cam["roll"], "°", 1)}' if cam.get('roll') else ''))
    if cam.get('lens') is not None:
        parts.append(f'{_num(cam["lens"], 0)} mm lens')
    if cam.get('fstop') is not None:
        parts.append(f'f/{_num(cam["fstop"], 1)}' + (', background blur on' if cam.get('dof') else ''))
    if cam.get('face_frac') is not None:
        parts.append(f'face is {_num(cam["face_frac"] * 100, 0)}% of the frame height')
    if cam.get('kelvin') is not None:
        parts.append(f'white balance {_num(cam["kelvin"], 0)} K')
    if parts:
        out.append({'area': 'Camera', 'text': ', '.join(parts)})
    return out


# ----------------------------------------------------------------------------------------------------- training text
def training_text(system, turns, clean=lambda s: s):
    """The example as one text, in training order: the system text, then every turn with its code, the software's
    reply and a marker where a picture goes. assistant_context turns are history the model reads but is not scored
    on. clean: applied to every free text (the page hides paths and environment ids)."""
    out = []
    if system:
        out.append('<<system>>\n' + clean(system).rstrip())
    for t in turns or ():
        role = str(t.get('role'))
        head = {'user': '<<user>>', 'assistant': '<<assistant>>',
                'assistant_context': '<<assistant (history: read, not scored)>>'}.get(role, f'<<{role}>>')
        if role == 'assistant_context' and t.get('no_loss') in ('fault', 'slip'):
            head = '<<assistant (a cell written wrong on purpose: read, not scored)>>'
        body = []
        c = t.get('content')
        if isinstance(c, str):
            if c.strip():
                body.append(clean(c).rstrip())
        elif isinstance(c, list):
            for it in c:
                if not isinstance(it, dict):
                    continue
                if it.get('type') == 'text':
                    body.append(clean(str(it.get('text') or '')).rstrip())
                elif it.get('type') == 'image':
                    sz = it.get('size') or ['?', '?']
                    body.append(f'[picture {sz[0]}×{sz[1]}]')
        for call in t.get('calls') or ():
            args = call.get('args') or {}
            code = args.get('code')
            body.append(f'<<call {call.get("name")}>>' + ('\n' + clean(code).rstrip() if isinstance(code, str) and code
                                                           else '' if not args else '\n' + clean(json.dumps(args))))
            res = call.get('result') or {}
            rb = [clean(str(res.get('text') or '')).rstrip()] if res.get('text') else []
            for im in res.get('images') or ():
                sz = im.get('size') or ['?', '?']
                rb.append(f'[picture {sz[0]}×{sz[1]}]')
            body.append('<<reply>>' + ('\n' + '\n'.join(rb) if rb else ''))
        out.append(head + ('\n' + '\n'.join(body) if body else ''))
    return '\n\n'.join(out) + '\n'


# ------------------------------------------------------------------------------------------------------- variation
def _count(rows, key, labels=None, order=None, ids=0):
    """[{key, label, n, ids}] of rows[key] (a value or a list of values), largest first (or in `order`)."""
    tally, pick, seen = {}, {}, {}
    for r in rows:
        v = r.get(key)
        for x in (v if isinstance(v, list) else [v]):
            if x is None:
                continue
            tally[x] = tally.get(x, 0) + 1
            # the pictures that stand for a value: one per person, and only examples that have a scene photo
            who = r.get('person', r.get('id'))
            if ids and r.get('id') and r.get('photo', True) and who not in seen.setdefault(x, set()) \
                    and len(pick.setdefault(x, [])) < ids:
                pick[x].append(r['id'])
                seen[x].add(who)
    keys = [k for k in (order or []) if k in tally] + sorted((k for k in tally if k not in (order or [])),
                                                             key=lambda k: (-tally[k], str(k)))
    return [{'key': k, 'label': (labels or {}).get(k, words(k).capitalize() if isinstance(k, str) else str(k)),
             'n': tally[k], **({'ids': pick.get(k, [])} if ids else {})} for k in keys]


def _vals(rows, path, d=4):
    out = []
    for r in rows:
        v = r
        for p in path:
            v = v.get(p) if isinstance(v, dict) else None
        if _f(v) is not None:
            out.append(round(float(v), d))
    return out


def _dial(key, label, unit, values, lo=None, hi=None, note=None):
    vs = sorted(values)
    return {'key': key, 'label': label, 'unit': unit, 'n': len(vs), 'distinct': len(set(vs)),
            'min': vs[0] if vs else None, 'max': vs[-1] if vs else None,
            'median': median(vs), 'lo': lo, 'hi': hi, 'values': vs, 'note': note}


def median(values):
    """The middle value; with an even count, the mean of the two middle ones. None for no values."""
    vs = sorted(values)
    if not vs:
        return None
    m = len(vs) // 2
    return vs[m] if len(vs) % 2 else round((vs[m - 1] + vs[m]) / 2, 6)


def variation(rows, extra=None):
    """The "what varies" tallies. rows: one per example made (a record exists), each
    {id, type, person, tone, skin_set, place, setup, light_kinds [..], env, angles [..], scene, edits [..],
     measured {feature: target_mm}, renders [{tier, expression}], n_pictures}.
    extra: {limits {feature: {group, limit}}, skin_sets, planned, envs_total, mesh {verts, tris, faces},
            people {blend, bases, offset_mm [..]}, out_of_scope [..]}."""
    x = extra or {}
    n = len(rows)
    by_person = {}
    for r in rows:
        if r.get('person') is not None:
            by_person.setdefault(r['person'], []).append(r['id'])
    repeat = {}
    for ids in by_person.values():
        repeat[len(ids)] = repeat.get(len(ids), 0) + 1
    people = {'n': len(by_person), 'repeat': [{'times': k, 'people': v} for k, v in sorted(repeat.items())],
              'sample': [ids[0] for _, ids in sorted(by_person.items())], **(x.get('people') or {})}

    scenes = [r for r in rows if r.get('scene')]
    red = []
    for r in scenes:
        red += [v for v in (r['scene']['skin'].get('redness') or {}).values() if _f(v) is not None]
    sets = {r.get('skin_set') for r in rows if r.get('skin_set') is not None}
    skin = {'tones': _count(rows, 'tone', TONES, list(TONES), ids=40),
            'sets': {'used': len(sets), 'of': x.get('skin_sets')},
            'dials': [_dial('lighter', 'Lighter or darker than the tone', 'share', _vals(scenes, ('scene', 'skin', 'lighter')), -0.15, 0.15),
                      _dial('warmer', 'Warmer or cooler than the tone', 'share', _vals(scenes, ('scene', 'skin', 'warmer')), -0.1, 0.1),
                      _dial('oiliness', 'Shine', 'share', _vals(scenes, ('scene', 'skin', 'oiliness')), 0, 1),
                      _dial('detail', 'Pore detail', '×', _vals(scenes, ('scene', 'skin', 'detail')), 0.5, 1.5),
                      _dial('redness', 'Redness (cheeks, nose, chin, forehead, ears)', 'share', [round(v, 4) for v in red], 0, 0.6),
                      _dial('whites', 'Whites of the eyes', '×', _vals(scenes, ('scene', 'eyes', 'whites')), 0.7, 1.1)]}

    places = [r for r in scenes if (r['scene'].get('world') or {}).get('kind') == 'place']
    lights = [li for r in scenes for li in r['scene'].get('lights') or []]
    envs = {}
    for r in places:
        e = r.get('env')
        if e is not None:
            envs[e] = envs.get(e, 0) + 1
    kinds_of_place = _count(rows, 'place', PLACES, list(PLACES), ids=40)
    for k in kinds_of_place:                     # how many different places stand behind a kind ("33 scenes, 1 place")
        k['envs'] = len({r.get('env') for r in rows if r.get('place') == k['key'] and r.get('env') is not None})
    light = {'places': kinds_of_place,
             'setups': _count(rows, 'setup', {r['setup']: r.get('setup_label') for r in rows if r.get('setup')}),
             'kinds': _count(rows, 'light_kinds', LIGHT_KINDS),
             'envs': {'used': len(envs), 'of': x.get('envs_total'),
                      'top': sorted(([k, v] for k, v in envs.items()), key=lambda kv: (-kv[1], kv[0]))[:12],
                      'once': sum(1 for v in envs.values() if v == 1)},
             'n_lights': len(lights),
             'dials': [_dial('strength', 'Brightness of the place light', '×', _vals(places, ('scene', 'world', 'strength')), 0.25, 4),
                       _dial('turn', 'How far the place is turned', '°', _vals(places, ('scene', 'world', 'turn'), 1), 0, 360),
                       _dial('az', 'Added lights: direction around the head', '°', [round(li['az'], 1) for li in lights if li.get('az') is not None], -180, 180),
                       _dial('el', 'Added lights: height', '°', [round(li['el'], 1) for li in lights if li.get('el') is not None], -60, 90),
                       _dial('power', 'Added lights: power', 'W', [round(li['power'], 2) for li in lights if li.get('power') is not None]),
                       _dial('kelvin', 'Added lights: colour', 'K', [round(li['kelvin']) for li in lights if li.get('kelvin') is not None], 1800, 10000)]}

    ang = {}
    pick = {}
    for r in rows:
        for k, a in enumerate(r.get('angles') or []):
            ang[a] = ang.get(a, 0) + 1
            if len(pick.setdefault(a, [])) < 40 and r.get('photo', True):
                pick[a].append([r['id'], k + 1])
    other = [sh for r in rows for sh in (r.get('shots') or [])[1:]]
    cam = {'angles': [{'key': k, 'label': ANGLES.get(k, words(k)), 'n': ang[k], 'ids': pick[k]}
                      for k in ANGLES if k in ang],
           'second': [_dial('yaw2', 'Second and third photo: turned left or right', '°',
                            [round(sh['yaw'], 1) for sh in other if sh.get('yaw') is not None], -95, 95),
                      _dial('pitch2', 'Second and third photo: tilted up or down', '°',
                            [round(sh['pitch'], 1) for sh in other if sh.get('pitch') is not None], -30, 30)],
           'dials': [_dial('yaw', 'Turn left or right', '°', _vals(scenes, ('scene', 'camera', 'yaw'), 1), -95, 95),
                     _dial('pitch', 'Tilt up or down', '°', _vals(scenes, ('scene', 'camera', 'pitch'), 1), -30, 30),
                     _dial('roll', 'Roll', '°', _vals(scenes, ('scene', 'camera', 'roll'), 1), -15, 15),
                     _dial('lens', 'Lens', 'mm', _vals(scenes, ('scene', 'camera', 'lens'), 1), 24, 200),
                     _dial('fstop', 'Aperture', 'f/', _vals(scenes, ('scene', 'camera', 'fstop'), 1), 1.4, 22),
                     _dial('face_frac', 'Face size in the frame', 'share', _vals(scenes, ('scene', 'camera', 'face_frac'), 3), 0.15, 0.7),
                     _dial('kelvin', 'White balance', 'K', _vals(scenes, ('scene', 'camera', 'kelvin'), 0), 1800, 12000)]}

    lim = x.get('limits') or {}
    feats = {f: {'key': f, 'label': words(f), 'group': v['group'], 'limit': v['limit'], 'edits': []}
             for f, v in lim.items()}
    areas = {}
    for r in rows:
        for e in r.get('edits') or []:
            areas[e['area']] = areas.get(e['area'], 0) + 1
            if e['area'] == 'face' and e.get('mm') is not None:
                f = feats.setdefault(e['feature'], {'key': e['feature'], 'label': words(e['feature']), 'group': 'other',
                                                    'limit': None, 'edits': []})
                f['edits'].append(round(e['mm'], 2))
    meas = {}
    for r in rows:
        for f, v in (r.get('measured') or {}).items():
            meas.setdefault(f, []).append(round(v, 2))
    face = {'features': list(feats.values()), 'n_edits': sum(len(f['edits']) for f in feats.values()),
            'measured': [_dial(f, words(f), 'mm', v) for f, v in meas.items()],
            'areas': [{'key': k, 'n': v} for k, v in sorted(areas.items(), key=lambda kv: -kv[1])]}

    # call families without a section of their own: every call and the values it was given, as they are
    fams = {}
    for r in rows:
        seen = set()
        for name, args in r.get('other') or ():
            fam = name.partition('.')[0]
            c = fams.setdefault(fam, {}).setdefault(name, {'n': 0, 'ids': [], 'args': {}})
            c['n'] += 1
            if name not in seen and len(c['ids']) < 40:
                c['ids'].append(r['id'])
            seen.add(name)
            for k, v in (args or {}).items():
                if 'hdri' not in k and isinstance(v, (str, int, float)) and not isinstance(v, bool):
                    c['args'].setdefault(k, []).append(v)
    other = []
    for fam, calls in sorted(fams.items()):
        cs = []
        for name, c in sorted(calls.items(), key=lambda kv: -kv[1]['n']):
            args = []
            for k, vals in c['args'].items():
                if all(isinstance(v, (int, float)) for v in vals):
                    end, unit = next(((e, u) for e, u in _UNITS if k.endswith(e)), ('', ''))
                    args.append({'key': k, 'label': words(k[:-len(end)] if end else k), 'unit': unit, 'kind': 'range',
                                 'min': min(vals), 'max': max(vals), 'distinct': len(set(vals)), 'n': len(vals)})
                else:
                    tally = {}
                    for v in vals:
                        tally[str(v)] = tally.get(str(v), 0) + 1
                    args.append({'key': k, 'label': words(k), 'kind': 'choice', 'n': len(vals),
                                 'values': [{'value': words(v), 'n': n} for v, n in
                                            sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))[:30]]})
            cs.append({'name': name, 'label': (edit_of(name, {}) or {}).get('what') or words(name), 'n': c['n'],
                       'examples': len(c['ids']), 'ids': c['ids'], 'args': args})
        other.append({'key': fam, 'label': words(fam).capitalize(), 'n': sum(c['n'] for c in cs), 'calls': cs})

    renders = [q for r in rows for q in r.get('renders') or []]
    expr = {}
    for q in renders:
        expr[q.get('expression')] = expr.get(q.get('expression'), 0) + 1
    lens = [v for v in _vals(scenes, ('scene', 'camera', 'lens'), 1)]
    no_pics = sum(1 for r in rows if not r.get('n_pictures'))
    return {'n': n, 'planned': x.get('planned'), 'people': people, 'skin': skin, 'light': light, 'camera': cam,
            'face': face, 'other': other,
            'fixed': {'mesh': x.get('mesh'), 'out_of_scope': x.get('out_of_scope') or [],
                      'expressions': [{'key': k, 'n': v} for k, v in sorted(expr.items(), key=lambda kv: -kv[1])],
                      'n_renders': len(renders), 'lens': {'distinct': sorted(set(lens)), 'n': len(lens)},
                      'no_pictures': no_pics, 'calls_seen': x.get('calls_seen') or []},
            'absent': absent_of(x.get('calls_seen'), expr, lens, x.get('mesh'))}
