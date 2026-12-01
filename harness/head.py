"""head: the agent's library for building one person's head on the ICT template (pre-imported as `head` in run_python).

Everything is a parameter; no photo pixel enters the model. A change is recorded at once and built into the scene
before the next render, compare or finish (the environment calls head.sync()); call head.sync() yourself to see
build errors early.

  head.set_identity(values)   100 identity dials in standard units (about -3..3): a list of 100 numbers, or
                              {index: value} to change only some. Dial 0 changes the face most, dial 99 least.
  head.set_shape(**controls)  named local shape controls in units, about -2..2 (head.SHAPE lists them, with mm per unit)
  head.set_skin(tone=None, base_rgb=None, lips=None, brows=None, freckles=None, mottle=None)
                              tone 0 = very light .. 1 = very dark (sets base_rgb); base_rgb = linear RGB albedo;
                              lips / brows = RGB multipliers over the skin; freckles = density 0..0.6
  head.set_eyes(colour)       'brown', 'dark brown', 'hazel', 'blue', 'green', 'grey', or a linear [r, g, b]
  head.set_hair(length=None, melanin=None, redness=None, style=None)
                              length in metres from the scalp (0 = bald, up to 0.30); melanin 0 = blond .. 1 = black;
                              redness 0..1; style 'side_part' or 'back'
  head.fit_identity()         identity dials estimated from the photos' 68 landmarks (returned, not applied); env v2:
                              the raw landmark fit corrected by a linear calibration learned on tool-calibration people
                              (assets/calib/shape_calib_v1.json; CHARGEN_SHAPE_CALIB=off gives R1's raw fit)
  head.fit_shape()            the matching regional shape controls ({name: value}; {} if the calibration has none)
  head.estimate_look()        skin tone, eye colour, hair length / melanin / redness estimated from the photos alone
                              (assets/calib/look_v1.json via harness/estimate_look.py)
  head.state()                the full current recipe        head.reset()   back to the neutral default
  head.set_recipe(recipe)     replace the whole recipe (the same schema state() returns)

Environment code (server, task builder, scorers) uses the same functions, so a perfect recipe rebuilds the target
exactly.
"""
import copy
import hashlib
import json
import os
import subprocess

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS_PY = os.path.join(ROOT, 'venv_tools', 'bin', 'python')
CACHE = os.environ.get('CHARGEN_HEAD_CACHE') or os.path.join(ROOT, 'out', 'head_cache')


def _tool(name, what):
    """A helper script of this folder, or a RuntimeError when this repository does not ship it (fit_head.py,
    estimate_look.py, estimate_light.py and skin_params.py are not in it)."""
    path = os.path.join(HERE, name)
    if not os.path.isfile(path):
        raise RuntimeError(f'{what} needs harness/{name}, which this repository does not ship')
    return path

IRIS = {'brown': (0.12, 0.07, 0.04), 'dark brown': (0.05, 0.03, 0.02), 'hazel': (0.16, 0.12, 0.05),
        'blue': (0.07, 0.10, 0.14), 'green': (0.09, 0.12, 0.07), 'grey': (0.12, 0.13, 0.14)}
LIGHT, DARK = np.array([0.80, 0.55, 0.43]), np.array([0.22, 0.12, 0.08])
STYLES = ('side_part', 'back')
SHAPE_HELP = {
    'nose_width': 'wider (+) or narrower (-) nose', 'nose_tip_down': 'nose tip lower (+)',
    'nose_projection': 'nose sticks out further (+)', 'nose_bridge': 'higher nose bridge (+)',
    'mouth_width': 'wider mouth (+)', 'upper_lip_full': 'fuller upper lip (+)', 'lower_lip_full': 'fuller lower lip (+)',
    'jaw_width': 'wider jaw angles (+)', 'chin_length': 'longer chin (+)', 'chin_projection': 'chin forward (+)',
    'chin_width': 'wider chin (+)', 'cheekbone_width': 'wider cheekbones (+)', 'cheek_fullness': 'fuller cheeks (+)',
    'brow_ridge': 'stronger brow ridge (+)', 'brow_height': 'brows higher (+)', 'forehead_slope': 'forehead slopes back (+)',
    'midface_length': 'longer midface, eyes to mouth (+)'}


def tone_rgb(t):
    """Skin tone 0 (very light) .. 1 (very dark) -> linear RGB albedo (geometric blend, as the recipe sampler)."""
    t = float(np.clip(t, 0, 1))
    return [round(float(x), 4) for x in np.exp((1 - t) * np.log(LIGHT) + t * np.log(DARK))]


def default_recipe():
    brow = (0.30 + 0.25 * (1 - 0.9)) * np.array([1.0, 0.85, 0.78])
    return {'identity': [0.0] * 100, 'regional': {},
            'skin': {'base_rgb': tone_rgb(0.35),
                     'tints': {'lips': [0.92, 0.54, 0.59], 'cheek_R': [1.04, 0.96, 0.96], 'cheek_L': [1.04, 0.96, 0.96],
                               'lid_R': [0.64, 0.55, 0.52], 'lid_L': [0.64, 0.55, 0.52],
                               'brow_R': brow.round(3).tolist(), 'brow_L': brow.round(3).tolist()},
                     'hair_grain': 0.35, 'mottle': 0.04, 'freckles': {'density': 0.0, 'size_mm': 1.0}},
            'iris': 'brown', 'iris_rgb': list(IRIS['brown']),
            'hair': {'length_m': 0.08, 'melanin': 0.9, 'redness': 0.2, 'style': 'side_part'}}


_STATE = default_recipe()
_BUILT = {}            # part -> hash of what is in the scene now
_refs = []             # the task's reference photos (set by the environment; used by fit_identity)
_SHAPE = None


def _h(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def _num(x, lo, hi, name):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a number, got {x!r}')
    if not np.isfinite(v):
        raise ValueError(f'{name} must be finite')
    return float(np.clip(v, lo, hi))


def _rgb(x, name, lo=0.0, hi=1.5):
    if not isinstance(x, (list, tuple)) or len(x) != 3:
        raise ValueError(f'{name} must be [r, g, b]')
    return [round(_num(c, lo, hi, name), 4) for c in x]


# ---------------------------------------------------------------- recipe edits (record only; sync() builds)

def set_identity(values):
    """A list of 100 dials, or {index: value}. Values are clipped to -3..3."""
    ident = list(_STATE['identity'])
    if isinstance(values, dict):
        items = values.items()
    elif isinstance(values, (list, tuple, np.ndarray)):
        if len(values) > 100:
            raise ValueError(f'identity has 100 dials, got {len(values)} values')
        items = enumerate(values)
    else:
        raise ValueError('set_identity takes a list of up to 100 numbers or {index: value}')
    for i, v in items:
        i = int(i)
        if not 0 <= i < 100:
            raise ValueError(f'identity dial index {i} is outside 0..99')
        ident[i] = round(_num(v, -3, 3, f'identity[{i}]'), 4)
    _STATE['identity'] = ident
    return {'identity_nonzero': sum(1 for v in ident if v != 0)}


def set_shape(**controls):
    """Named local shape controls (head.SHAPE), clipped to -3..3 units; 0 removes a control."""
    names = _shape_table()
    reg = dict(_STATE['regional'])
    for k, v in controls.items():
        if k not in names:
            raise ValueError(f'unknown shape control {k!r}; choose from {sorted(names)}')
        v = round(_num(v, -3, 3, k), 4)
        if v == 0:
            reg.pop(k, None)
        else:
            reg[k] = v
    _STATE['regional'] = reg
    return {'shape': dict(sorted(reg.items()))}


def set_skin(tone=None, base_rgb=None, lips=None, brows=None, freckles=None, mottle=None):
    s = copy.deepcopy(_STATE['skin'])
    if tone is not None and base_rgb is not None:
        raise ValueError('give tone or base_rgb, not both')
    if tone is not None:
        s['base_rgb'] = tone_rgb(_num(tone, 0, 1, 'tone'))
    if base_rgb is not None:
        s['base_rgb'] = _rgb(base_rgb, 'base_rgb', 0.005, 1.0)
    if lips is not None:
        s['tints']['lips'] = _rgb(lips, 'lips')
    if brows is not None:
        b = _rgb(brows, 'brows')
        s['tints']['brow_R'], s['tints']['brow_L'] = b, list(b)
    if freckles is not None:
        s['freckles'] = {'density': round(_num(freckles, 0, 0.6, 'freckles'), 3), 'size_mm': 1.0}
    if mottle is not None:
        s['mottle'] = round(_num(mottle, 0, 0.2, 'mottle'), 3)
    _STATE['skin'] = s
    return {'skin': s}


def set_eyes(colour):
    if isinstance(colour, str):
        key = colour.strip().lower()
        if key not in IRIS:
            raise ValueError(f'unknown eye colour {colour!r}; choose from {list(IRIS)} or give [r, g, b]')
        _STATE['iris'], _STATE['iris_rgb'] = key, list(IRIS[key])
    else:
        _STATE['iris'], _STATE['iris_rgb'] = 'custom', _rgb(colour, 'eye colour', 0.0, 1.0)
    return {'iris': _STATE['iris'], 'iris_rgb': _STATE['iris_rgb']}


def set_hair(length=None, melanin=None, redness=None, style=None):
    h = dict(_STATE['hair'])
    if length is not None:
        h['length_m'] = round(_num(length, 0, 0.30, 'length'), 3)
    if melanin is not None:
        h['melanin'] = round(_num(melanin, 0, 1, 'melanin'), 3)
    if redness is not None:
        h['redness'] = round(_num(redness, 0, 1, 'redness'), 3)
    if style is not None:
        if style not in STYLES:
            raise ValueError(f'unknown hair style {style!r}; choose from {STYLES}')
        h['style'] = style
    _STATE['hair'] = h
    return {'hair': h}


def set_recipe(recipe):
    """Replace the whole recipe (identity, regional, skin, iris, iris_rgb, hair); missing parts take the default."""
    global _STATE
    r = default_recipe()
    for k in r:
        if k in recipe:
            r[k] = copy.deepcopy(recipe[k])
    _STATE = r
    return {'recipe_hash': _h(state())}


def reset():
    return set_recipe(default_recipe())


def state():
    return copy.deepcopy(_STATE)


def _raw_fit(n=60):
    """fit_head.py on the task's reference photos (cached): identity dials and one camera per photo."""
    if not _refs:
        raise RuntimeError('no reference photos are registered for this task')
    os.makedirs(CACHE, exist_ok=True)
    out = os.path.join(CACHE, f'fit_{_h(sorted(_refs))}_{n}.json')
    if not os.path.exists(out):
        tool = _tool('fit_head.py', 'the landmark fit')
        p = subprocess.run([TOOLS_PY, '-I', tool, '--images', *_refs, '--out', out + '.part',
                            '--modes', str(n)], capture_output=True, text=True, timeout=600)
        if p.returncode != 0 or not os.path.exists(out + '.part'):
            raise RuntimeError('landmark fit failed: ' + (p.stderr or p.stdout)[-600:])
        os.replace(out + '.part', out)
    return json.load(open(out))


_CALIB = {}
SHAPE_CALIB = os.path.join(ROOT, 'assets', 'calib', 'shape_calib_v1.json')


def _calibrated():
    """Raw fit -> calibrated dials (117: identity, then regional in regional.NAMES order), or None when off."""
    path = os.environ.get('CHARGEN_SHAPE_CALIB', SHAPE_CALIB)
    if path == 'off' or not os.path.exists(path):
        return None
    if path not in _CALIB:
        _CALIB[path] = json.load(open(path))
    m = _CALIB[path]
    x = np.array(_raw_fit(m['n_fit_modes'])['identity'][:m['n_fit_modes']], np.float64)
    y = x @ np.array(m['W']) + np.array(m['b'])
    return np.concatenate([y, np.zeros(117 - len(y))])


def fit_identity(n_modes=60):
    """Identity dials estimated from the 68 landmarks of the reference photos. Not applied: pass the result to
    set_identity. Env v2: the landmark fit (fit_head.py) corrected by a linear calibration learned on generated
    tool-calibration people (the raw fit alone is mostly a bias shared by all faces; notes/r1_results.md section 8)."""
    n = int(_num(n_modes, 10, 100, 'n_modes'))
    y = _calibrated()
    if y is None:
        return [round(float(v), 3) for v in _raw_fit(n)['identity']]
    return [round(float(np.clip(v, -3, 3)), 3) for v in y[:100]]


def fit_shape():
    """Regional shape controls estimated together with fit_identity() ({name: value}, for set_shape(**...))."""
    y = _calibrated()
    if y is None or not np.any(y[100:]):
        return {}
    import regional
    return {k: round(float(np.clip(v, -3, 3)), 3) for k, v in zip(regional.NAMES, y[100:]) if abs(v) >= 0.005}


def estimate_look():
    """Skin tone (0 light .. 1 dark), eye colour, hair length (m), melanin and redness estimated from the reference
    photos alone (harness/estimate_look.py). Not applied."""
    if not _refs:
        raise RuntimeError('no reference photos are registered for this task')
    model = os.environ.get('CHARGEN_LOOK_MODEL') or os.path.join(ROOT, 'assets', 'calib', 'look_v1.json')
    os.makedirs(CACHE, exist_ok=True)
    out = os.path.join(CACHE, f'look_{_h([sorted(_refs), model, os.path.getmtime(model) if os.path.exists(model) else 0])}.json')
    if not os.path.exists(out):
        tool = _tool('estimate_look.py', 'the look estimate')
        p = subprocess.run([TOOLS_PY, '-I', tool, '--images', *_refs, '--model', model,
                            '--out', out + '.part'], capture_output=True, text=True, timeout=600)
        if p.returncode != 0 or not os.path.exists(out + '.part'):
            raise RuntimeError('look estimate failed: ' + (p.stderr or p.stdout)[-600:])
        os.replace(out + '.part', out)
    d = json.load(open(out))
    if d.get('error'):
        raise RuntimeError(d['error'])
    return {'skin_tone': round(d['skin_tone'], 2), 'eyes': d['eyes'], 'hair_length': round(d['hair_length'], 3),
            'hair_melanin': round(d['hair_melanin'], 2), 'hair_redness': round(d['hair_redness'], 2)}


def _tone_of(base_rgb):
    """Least-squares inverse of tone_rgb (exact when the albedo was set through tone)."""
    lb = np.log(np.maximum(np.asarray(base_rgb, np.float64), 1e-4)) - np.log(LIGHT)
    d = np.log(DARK) - np.log(LIGHT)
    return float(np.clip((lb @ d) / (d @ d), 0, 1))


def _environment_look_now():
    """The head's current look in estimate_look()'s terms (environment use: compare shows both)."""
    h = _STATE['hair']
    return {'skin_tone': round(_tone_of(_STATE['skin']['base_rgb']), 2), 'eyes': _STATE['iris'],
            'hair_length': round(float(h['length_m']), 3), 'hair_melanin': round(float(h['melanin']), 2),
            'hair_redness': round(float(h['redness']), 2)}


def _environment_ref_cameras():
    """One camera per reference photo from the landmark fit (environment use: compare renders the head from each
    photo's own pose). [{path, rvec, tvec, focal, width, height, cx, cy, yaw_deg}]"""
    keep = ('path', 'rvec', 'tvec', 'focal', 'width', 'height', 'cx', 'cy', 'yaw_deg')
    return [{k: ph[k] for k in keep} for ph in _raw_fit(60)['photos']]


LIGHT_MODEL = os.path.join(ROOT, 'assets', 'calib', 'light_v1.json')


def _environment_ref_lights():
    """One light rig per reference photo, estimated from that photo alone (harness/estimate_light.py; environment use:
    compare v3 renders the head in each reference's estimated light). [{path, preset, az, probs} or {path, error}];
    [] when the model is missing or CHARGEN_LIGHT_MATCH=off (compare v2's fixed studio light)."""
    if not _refs:
        raise RuntimeError('no reference photos are registered for this task')
    if os.environ.get('CHARGEN_LIGHT_MATCH', 'on') == 'off' or not os.path.exists(LIGHT_MODEL):
        return []
    os.makedirs(CACHE, exist_ok=True)
    out = os.path.join(CACHE, f'light_{_h([sorted(_refs), os.path.getmtime(LIGHT_MODEL)])}.json')
    if not os.path.exists(out):
        tool = _tool('estimate_light.py', 'the light estimate')
        p = subprocess.run([TOOLS_PY, '-I', tool, '--images', *_refs,
                            '--model', LIGHT_MODEL, '--out', out + '.part'], capture_output=True, text=True, timeout=600)
        if p.returncode != 0 or not os.path.exists(out + '.part'):
            raise RuntimeError('light estimate failed: ' + (p.stderr or p.stdout)[-600:])
        os.replace(out + '.part', out)
    return json.load(open(out))['photos']


# ---------------------------------------------------------------- building the scene

def _shape_table():
    global _SHAPE
    if _SHAPE is None:
        import regional
        tab = {}
        for name in regional.NAMES:
            mm = float(np.abs(regional.basis(name)).max() * 1000)
            tab[name] = {'mm_per_unit': round(mm, 2), 'what': SHAPE_HELP.get(name, '')}
        _SHAPE = tab
    return _SHAPE


def __getattr__(name):
    if name == 'SHAPE':
        return _shape_table()
    raise AttributeError(name)


def _apply_identity():
    ctl = bpy.data.objects['ICT_Controls']
    for i, v in enumerate(_STATE['identity']):
        key = f'id_{i:03d}'
        if key in ctl.keys():
            ctl[key] = float(v)
    for k in list(ctl.keys()):
        if not k.startswith('id_') and isinstance(ctl[k], float):
            ctl[k] = 0.0                                   # expressions neutral
    ctl.update_tag()
    sc = bpy.context.scene
    sc.frame_set(sc.frame_current)
    for o in bpy.data.objects:
        if o.name.startswith('ICT_') and o.data is not None and getattr(o.data, 'shape_keys', None):
            o.data.update_tag()
    bpy.context.view_layer.update()


def _albedo_path(skin):
    os.makedirs(CACHE, exist_ok=True)
    h = _h({'skin': skin, 'T': 1024, 'seed': 0})
    path = os.path.join(CACHE, f'albedo_{h}.png')
    if not os.path.exists(path):
        pj = os.path.join(CACHE, f'skin_{h}.json')
        with open(pj, 'w') as f:
            json.dump(skin, f)
        tool = _tool('skin_params.py', 'the skin build')
        p = subprocess.run([TOOLS_PY, '-I', tool, '--params', pj, '--out', path + '.part.png',
                            '--size', '1024'], capture_output=True, text=True, timeout=600)
        if p.returncode != 0 or not os.path.exists(path + '.part.png'):
            raise RuntimeError('skin build failed: ' + (p.stderr or p.stdout)[-600:])
        os.replace(path + '.part.png', path)
    return path


def _apply_skin():
    import headtools
    head = bpy.data.objects['ICT_Head']
    headtools.ensure_skin_uv(head)
    m = headtools.skin_material(_albedo_path(_STATE['skin']))
    head.data.materials.clear()
    head.data.materials.append(m)


def _apply_iris():
    import headtools
    headtools.eye_materials(tuple(_STATE['iris_rgb']))


def _apply_hair():
    import hairtools
    for o in [o for o in bpy.data.objects if o.name.startswith(('Hair', 'Lashes'))]:
        bpy.data.objects.remove(o)
    head = bpy.data.objects['ICT_Head']
    hairtools.make_lashes(head, melanin=0.95)
    h = _STATE['hair']
    if h['length_m'] > 0:
        scalp = hairtools.scalp_region(head)
        g = hairtools.grow_guides(head, scalp, n=500, length=max(h['length_m'], 0.01), style=h['style'], lift=0.2,
                                  layer=0.01)
        hair = hairtools.make_hair(head, scalp, g, n_children=40000)
        hairtools.hair_material(hair, melanin=h['melanin'], redness=h['redness'])
    try:
        bpy.data.orphans_purge(do_recursive=True)          # old hair curves, albedo images: memory stays flat
    except Exception:
        pass


def sync():
    """Build every changed part into the scene. Returns what was rebuilt."""
    import headtools
    want = {p: _h(_STATE[p]) for p in ('identity', 'regional', 'skin', 'iris_rgb', 'hair')}
    changed = [p for p in want if _BUILT.get(p) != want[p]]
    if not changed:
        return {'rebuilt': []}
    if 'identity' in changed:
        _apply_identity()
    if 'regional' in changed or 'identity' in changed:
        headtools.apply_regional(_STATE['regional'])
    if 'skin' in changed:
        _apply_skin()
    if 'iris_rgb' in changed:
        _apply_iris()
    if {'identity', 'regional', 'hair'} & set(changed) or not bpy.data.objects.get('Lashes'):
        _apply_hair()
    _BUILT.update(want)
    bpy.data.objects['ICT_Controls']['chargen_recipe'] = json.dumps(_STATE, sort_keys=True)
    return {'rebuilt': changed}


def _environment_reset():
    """Environment only: forget what is built (after a scene reload) and go back to the default recipe."""
    _BUILT.clear()
    reset()


def _environment_adopt_scene():
    """Environment only: after a checkpoint reload, take the recipe the saved scene was built from."""
    global _STATE
    _BUILT.clear()
    ctl = bpy.data.objects.get('ICT_Controls')
    if ctl is not None and 'chargen_recipe' in ctl.keys():
        set_recipe(json.loads(ctl['chargen_recipe']))
        _BUILT.update({p: _h(_STATE[p]) for p in ('identity', 'regional', 'skin', 'iris_rgb', 'hair')})
    else:
        reset()
