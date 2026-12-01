"""The capture notes of an R3b full build.

A reference photo cannot show its lens, its framing numbers, which stored place lit it, how the place was turned, or
the lamps' watts. A full task therefore comes with capture notes, as a studio sheet comes with a photo: the camera
rows (but not the yaw: the pose measure reads it) and the light rows of the reference, in words. So that a model
reads the notes instead of copying one fixed layout, a note is drawn from three layouts (a list, prose, argument
names), with the groups in a drawn order and the units spelt in a drawn way. In PLACE_WORDS_SHARE of the builds the
place is given by its class only, and the build looks it up (cg.find(kind="hdri", query=<class>)).

notes(camera, env, light, rng, place) -> text; problems(text, camera, env, place) -> the values of the rows a note
does not state (the list maker refuses a note with any). Plain Python; no numbers of its own.

Round A: a real photo comes with fewer facts. `unknown` names the groups a note leaves out, each as "not
noted" in the layout's words: 'framing' (the build reads it with the pose measure), 'lens' (nothing in a picture gives
it: the build keeps the camera's own), 'light' (the lamps, the white balance and the exposure offset: the build
measures the key light's side and compares no colour), 'pitch' (Round B: the camera's pitch; the build reads it
with the pose measure, or keeps the camera's own where that measure gives none). place: 'given' (by its id), 'words' (its kind and one word
of its name, `cue`: the look-up lists it), 'kind' (not noted at all: any place of the kind the photo shows will do).
With unknown empty and place 'given' or 'words' without a cue, a note is the bytes it was before Round A.
"""
import re

PLACE_WORDS_SHARE = 0.25
LAYOUTS = ('list', 'prose', 'keys')
UNITS = {'deg': (' degrees', ' deg', '°'), 'm': (' m', ' metres', 'm'), 'w': (' W', ' watts', 'W'),
         'k': (' K', ' kelvin', 'K'), 'mm': (' mm', 'mm', ' millimetres')}
KIND_WORDS = {'ceiling': 'ceiling light', 'screen': 'screen', 'lamp': 'lamp', 'window': 'window',
              'softbox': 'softbox', 'flash': 'flash', 'fill': 'fill light', 'pendant': 'pendant light',
              'ring': 'ring light', 'street_lamp': 'street lamp', 'shop_window': 'shop window'}
NOT_NOTED = ('yaw_deg', 'roll_deg', 'name')        # the pose measure reads the yaw; a light's name is the server's
UNKNOWN = ('framing', 'lens', 'light', 'pitch')
LIGHT_ROWS = ('env.add_light', 'camera.set_white_balance', 'camera.set_ev_offset')    # what unknown 'light' leaves out
NOT_NOTED_TEXT = {
    'lens': {'list': 'lens: not noted', 'prose': 'a lens that was not noted', 'keys': 'focal_mm: not noted'},
    'framing': {'list': 'framing: not noted', 'prose': 'the framing not noted', 'keys': 'framing: not noted'},
    'pitch': {'list': 'camera pitch: not noted', 'prose': 'the camera pitch not noted', 'keys': 'pitch_deg: not noted'},
    'light': {'list': 'lights: not noted', 'prose': 'The lamps, the white balance and the exposure were not noted.',
              'keys': 'lights: not noted'},
    'place': {'list': 'place: not noted; any place of the kind the photo shows will do',
              'prose': 'The place was not noted: any place of the kind the photo shows will do.',
              'keys': 'hdri: not noted (any of the kind the photo shows)'}}
OPENINGS = (
    'Build the person in the reference photos as a photoreal head, then submit.',
    'Make a photoreal head of the person shown in the reference photos and submit it.',
    'Recreate the person in these reference photos as a photoreal head. Submit when your render matches.',
    'The reference photos show one person. Build that person\'s head so that a render matches the photos, then '
    'submit.',
    'Match the reference photos: build this person as a photoreal head and submit.',
    'Here are reference photos of one person. Build the head to match them, then submit.')
REFS = ('The reference photos are the images after this text, and the same images are in cg.refs: {refs}.',
        'The photos follow this text; they are also in cg.refs as {refs}.',
        'cg.refs holds the same photos that follow this text: {refs}.')
BUDGETS = ('Budget: {budget} renders.', 'You have a budget of {budget} renders.', 'Render budget: {budget}.')


class Style:
    def __init__(self, rng):
        self.layout = rng.choice(LAYOUTS)
        self.u = {k: rng.choice(v) for k, v in UNITS.items()}
        self.trim = rng.random() < 0.5             # 135.0 written as 135
        self.rng = rng

    def n(self, v, unit=None):
        s = repr(float(v))
        if self.trim and s.endswith('.0'):
            s = s[:-2]
        return s + (self.u[unit] if unit and self.layout != 'keys' else '')

    def rgb(self, v):
        return '(' + ', '.join(self.n(x) for x in v) + ')'


def _camera(rows, st, unknown=()):
    """The camera facts, one text per row, in the layout's words."""
    out = []
    for n, kw in rows:
        if (n == 'camera.set_lens' and 'lens' in unknown) or (n == 'camera.set_framing' and 'framing' in unknown):
            out.append(NOT_NOTED_TEXT['lens' if n == 'camera.set_lens' else 'framing'][st.layout])
        elif n == 'camera.set_lens':
            mm = st.n(kw['focal_mm'])
            an = 'an' if mm.startswith('8') else 'a'                 # an 85 mm lens
            out.append({'list': f'lens {st.n(kw["focal_mm"], "mm")}',
                        'prose': f'{an} {mm}{" mm" if st.u["mm"] != "mm" else "mm"} lens',
                        'keys': f'focal_mm {mm}'}[st.layout])
        elif n == 'camera.set_aperture':
            dof = 'on' if kw['dof'] else 'off'
            out.append({'list': f'aperture f/{st.n(kw["fstop"])}, depth of field {dof}',
                        'prose': f'f/{st.n(kw["fstop"])} with depth of field {dof}',
                        'keys': f'fstop {st.n(kw["fstop"])}, dof {dof}'}[st.layout])
        elif n == 'camera.set_view' and 'pitch' in unknown:
            out.append(NOT_NOTED_TEXT['pitch'][st.layout])
        elif n == 'camera.set_view':
            out.append({'list': f'camera pitch {st.n(kw["pitch_deg"], "deg")}',
                        'prose': f'the camera pitched {st.n(kw["pitch_deg"], "deg")}',
                        'keys': f'pitch_deg {st.n(kw["pitch_deg"])}'}[st.layout])
        elif n == 'camera.set_framing':
            a, b, c = (st.n(kw[k]) for k in ('face_frac', 'face_y', 'offset_x'))
            out.append({'list': f'framing: face height {a} of the frame, face centre at {b}, sideways offset {c}',
                        'prose': f'the face taking {a} of the frame height with its centre at {b} and a sideways '
                                 f'offset of {c}',
                        'keys': f'face_frac {a}, face_y {b}, offset_x {c}'}[st.layout])
        else:
            raise ValueError(f'{n}: no capture note for this camera row')
    return out


def _light_parts(kw, st):
    """One added light's facts as (key, list words, prose words), in a drawn order for the list and keys layouts."""
    parts = [('power_w', f'power {st.n(kw["power_w"], "w")}', f'of {st.n(kw["power_w"], "w")}'),
             ('size_m', f'size {st.n(kw["size_m"], "m")}', f'{st.n(kw["size_m"], "m")} across'),
             ('distance_m', f'distance {st.n(kw["distance_m"], "m")}', f'{st.n(kw["distance_m"], "m")} from the head'),
             ('azimuth_deg', f'azimuth {st.n(kw["azimuth_deg"], "deg")}', f'at azimuth {st.n(kw["azimuth_deg"], "deg")}'),
             ('elevation_deg', f'elevation {st.n(kw["elevation_deg"], "deg")}',
              f'and elevation {st.n(kw["elevation_deg"], "deg")}')]
    if 'colour_k' in kw:
        parts.append(('colour_k', f'colour {st.n(kw["colour_k"], "k")}', f'colour {st.n(kw["colour_k"], "k")}'))
    if 'reference_k' in kw:
        parts.append(('reference_k', f'reference {st.n(kw["reference_k"], "k")}',
                      f'against a reference of {st.n(kw["reference_k"], "k")}'))
    if 'gel_rgb' in kw:
        parts.append(('gel_rgb', f'gel {st.rgb(kw["gel_rgb"])}', f'with a gel of {st.rgb(kw["gel_rgb"])}'))
    known = {'kind', 'name'} | {p[0] for p in parts}
    if set(kw) - known:
        raise ValueError(f'env.add_light: no capture note for {sorted(set(kw) - known)}')
    return parts


def _env(rows, st, place, light, unknown=(), cue=None):
    out = []
    if 'light' in unknown and any(n in LIGHT_ROWS for n, _kw in rows):
        rows = [(n, kw) for n, kw in rows if n not in LIGHT_ROWS] + [('light: not noted', {})]
    for n, kw in rows:
        if n == 'env.clear_lights':
            continue                               # every build starts its light with it; nothing to note
        if n == 'light: not noted':
            out.append(NOT_NOTED_TEXT['light'][st.layout])
        elif n == 'camera.set_ev_offset':          # Round A: the photo's exposure offset
            ev = st.n(kw['ev'])
            out.append({'list': f'exposure offset {ev} EV', 'prose': f'The exposure was offset by {ev} EV.',
                        'keys': f'exposure: ev {ev}'}[st.layout])
        elif n == 'env.set_hdri' and place == 'kind':
            out.append(NOT_NOTED_TEXT['place'][st.layout])
        elif n == 'env.set_hdri':
            rot, s = st.n(kw['rotation_deg'], 'deg'), st.n(kw['strength'])
            if place == 'words' and cue:
                out.append({'list': f'place: a {light} scene with "{cue}" in its name, turned {rot}, strength {s}',
                            'prose': f'The place is a {light} scene with "{cue}" in its name, turned by {rot} at '
                                     f'strength {s}.',
                            'keys': f'hdri: a {light} one, name holds "{cue}", rotation_deg {rot}, strength {s}'}[
                                st.layout])
            elif place == 'words':
                out.append({'list': f'place: a {light} scene (its name was not noted), turned {rot}, strength {s}',
                            'prose': f'The place is a {light} scene whose name was not noted, turned by {rot} at '
                                     f'strength {s}.',
                            'keys': f'hdri: a {light} one (not named), rotation_deg {rot}, strength {s}'}[st.layout])
            else:
                out.append({'list': f'place: {kw["hdri_id"]}, turned {rot}, strength {s}',
                            'prose': f'The place is {kw["hdri_id"]}, turned by {rot} at strength {s}.',
                            'keys': f'hdri_id {kw["hdri_id"]}, rotation_deg {rot}, strength {s}'}[st.layout])
        elif n == 'env.set_grey_world':
            lv, rgb = st.n(kw['level']), st.rgb(kw['rgb'])
            out.append({'list': f'backdrop: plain grey, level {lv}, colour {rgb}',
                        'prose': f'The backdrop is a plain grey surround at level {lv}, colour {rgb}.',
                        'keys': f'grey world: level {lv}, rgb {rgb}'}[st.layout])
        elif n == 'env.add_light':
            parts, word = _light_parts(kw, st), KIND_WORDS[kw['kind']]
            if st.layout == 'prose':
                an = 'an' if word[0] in 'aeiou' else 'a'
                out.append(f'There is {an} {word} ' + ', '.join(p[2] for p in parts).replace(', and ', ' and ') + '.')
            else:
                st.rng.shuffle(parts)
                if st.layout == 'list':
                    out.append(f'{word}: ' + ', '.join(p[1] for p in parts))
                else:
                    out.append(f'light: kind {kw["kind"]}, ' + ', '.join(
                        f'{p[0]} {p[1].split(" ", 1)[1]}' for p in parts))
        elif n == 'camera.set_white_balance':
            t = st.n(kw['tint_offset'])
            if 'kelvin' in kw:
                k = st.n(kw['kelvin'], 'k')
                out.append({'list': f'white balance {k}, tint offset {t}',
                            'prose': f'White balance {k} with tint offset {t}.',
                            'keys': f'white balance: kelvin {k}, tint_offset {t}'}[st.layout])
            else:
                out.append({'list': f'white balance: the scene\'s own, tint offset {t}',
                            'prose': f'White balance left at the scene\'s own, tint offset {t}.',
                            'keys': f'white balance: tint_offset {t}'}[st.layout])
        else:
            raise ValueError(f'{n}: no capture note for this light row')
    return out


def notes(camera, env, light, rng, place='given', unknown=(), cue=None):
    """The capture notes of one build: camera and env are the truth rows [(name, kwargs)], light the place's class
    word, place 'given' (the place by its id), 'words' (by its class, with a word of its name when cue is given) or
    'kind' (not noted); unknown: the groups left out (UNKNOWN)."""
    if place not in ('given', 'words', 'kind') or set(unknown) - set(UNKNOWN):
        raise ValueError(f'notes: place {place!r}, unknown {sorted(unknown)}')
    st = Style(rng)
    cam, lit = _camera(camera, st, unknown), _env(env, st, place, light, unknown, cue)
    rng.shuffle(cam)
    cam_first = rng.random() < 0.6
    if st.layout == 'list':
        head = rng.choice(('Capture notes for ref1:', 'Notes from the shoot:', 'How ref1 was taken:'))
        return head + '\n' + '\n'.join('- ' + x for x in (cam + lit if cam_first else lit + cam))
    if st.layout == 'keys':
        head = rng.choice(('Capture notes', 'Shoot sheet', 'ref1 settings'))
        return head + ' | ' + ' | '.join(cam + lit if cam_first else lit + cam)
    head = rng.choice(('Capture notes: ', 'From the photographer\'s notes: ', 'How it was shot: '))
    cam_s = 'Shot with ' + ', '.join(cam[:-1]) + (' and ' if len(cam) > 1 else '') + cam[-1] + '.'
    return head + ' '.join([cam_s] + lit if cam_first else lit + [cam_s])


def task_text(n_refs, budget, note, rng):
    """The whole opening text: a drawn opening sentence, the reference sentence, the notes, the budget."""
    refs = ', '.join('ref1 (front)' if k == 1 else f'ref{k}' for k in range(1, n_refs + 1))
    return '\n'.join([rng.choice(OPENINGS) + ' ' + rng.choice(REFS).format(refs=refs), note,
                      rng.choice(BUDGETS).format(budget=budget)])


_NUM = re.compile(r'(?<![\w.])[-+]?\d+(?:\.\d+)?')


def problems(text, camera, env, place='given', unknown=(), cue=None):
    """The values of the rows that the notes do not state: every number (as a number token of the text, compared as
    floats), a light's kind (by its word) and the place's id (unless it is given in words). The groups in `unknown`
    and a place that is not noted (place 'kind') must be stated as not noted and nothing else."""
    skip = {'camera.set_lens'} if 'lens' in unknown else set()
    skip |= {'camera.set_framing'} if 'framing' in unknown else set()
    skip |= {'camera.set_view'} if 'pitch' in unknown else set()         # its yaw and roll are never noted
    skip |= set(LIGHT_ROWS) if 'light' in unknown else set()
    skip |= {'env.set_hdri'} if place == 'kind' else set()
    lay = lambda key: any(t in text for t in NOT_NOTED_TEXT[key].values())      # noqa: E731
    pre = [f'{g} is not written as not noted' for g in unknown
           if not lay(g) and (g != 'light' or any(n in LIGHT_ROWS for n, _kw in env))]
    if place == 'kind' and not lay('place'):
        pre.append('the place is not written as not noted')
    if place == 'words' and cue and f'"{cue}"' not in text:
        pre.append('the cue word of the place is not in the notes')
    hid = next((kw['hdri_id'] for n, kw in env if n == 'env.set_hdri'), None)
    if place == 'kind' and hid and hid in text:
        pre.append('the place is named in notes that say it was not noted')
    camera, env = [(n, kw) for n, kw in camera if n not in skip], [(n, kw) for n, kw in env if n not in skip]
    nums = [float(x) for x in _NUM.findall(text)]
    out = []

    def number(n, k, v):
        if not any(abs(x - float(v)) <= 1e-9 * max(1.0, abs(float(v))) for x in nums):
            out.append(f'{n}.{k} = {v!r} is not in the notes')

    for n, kw in list(camera) + list(env):
        for k, v in kw.items():
            if k in NOT_NOTED:
                continue
            if isinstance(v, bool):
                if f'{"on" if v else "off"}' not in text:
                    out.append(f'{n}.{k} is not in the notes')
            elif isinstance(v, (int, float)):
                number(n, k, v)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    number(n, k, x)
            elif k == 'kind':
                if KIND_WORDS[v] not in text and f'kind {v}' not in text:
                    out.append(f'{n}.kind {v} is not in the notes')
            elif k == 'hdri_id':
                if (place == 'given') != (v in text):
                    out.append(f'{n}.hdri_id: the place is {"not " if place == "given" else ""}named in the notes')
            else:
                out.append(f'{n}.{k}: no rule for this value')
    return pre + out
