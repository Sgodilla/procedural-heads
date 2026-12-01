"""A fake world for oracle_r2's pure tests (package R2h-a): the cells the oracle writes are exec()'d against a fake `cg`
in one persistent namespace, as the kernel runs them, with the printed text, a status line, the shown images and a
transaction per cell (a cell that raises changes nothing). Laptop-only, no Blender, no server.

The world's rules (simple, invertible, so a correct oracle lands on the reference and a wrong sign or gate does not):
  camera  measure.camera_pose of a render in the agent's own view = yaw_slope x the set yaw + pose_bias (yaw_slope 1
          by default; roll as set); of ref1 or a match:ref1 render = the reference's pose. As the real measure
          (scene_server/measure/pose.py): yaw_deg and roll_deg are numbers; pitch_deg, distance_m and focal_mm are
          always None. pose_refuse: image kinds ('ref1', 'front') it refuses with the real fixed text.
  env     find('hdri', q): P3's rules (substring of id or class after lower() and '_' -> ' ' on both sides, sorted
          id order, at most 8, entries [id, '<class> HDRI (env.set_hdri)']; classes use P3's underscores). measure.light of an agent-view render: key_az = fold(base_az +
          rotation) (P3: +t moves every direction to azimuth + t), key_fill_ratio = the HDRI's (its 5th item; 8.0
          when it has none); of ref1 / match:ref1: the reference's light. As the real measure
          (scene_server/measure/light.py): key_el_deg is always None, fit_r2 is a number, and the measure refuses
          some images with a fixed text (ChargenError, which a cell may catch): light_refuse lists them ('ref1', an
          HDRI id: every agent-view render under that HDRI, or 'verify': an agent-view render at a rotation other
          than 0). set_hdri keeps a rotation it is not given (KEEP).
  skin    rendered cheek Lab = tone_lab[tone] (+ texture_shift[index] when given) + 100 * lighter_share on L and
          100 * warmer_share on b. find('skin') answers in P6's format: ['skin_012', 'index 12: ...'],
          id order (the R3a oracle never calls it).
  eyes    rendered sclera L* = sclera_l0 + sclera_slope * (gain - 1) (sclera_slope 100 by default; P5 measured about
          34 near L* 85 on the real eye map).
  doc     doc.get(call=...) of the sclera or tone-offset row: the current arguments (a dict), or the real server's
          refusal 'doc.get: <call> {} is not set' for a row in unset_rows; undo(cells).
  face    adjust_<f>(delta_mm) moves current[f] by face_slope * delta_mm (face_slope 1 by default; api range per call
          and in sum). compare_shape prints
          target_mm, se_mm, current_mm and form ('pair') for every feature not in `weak`, plus a fit_args key (P13's
          key=value form, where a fit is served); fit_args=False leaves it out: proto's measure_text then prints the
          uniform rows in the table form, as every R3a face gets them.
  compare_* refuses a render that is not match:ref1 (S57: the camera, light and ev records must match).
Argument ranges and enums are api.json's; the render budget is 24 units.
"""
import contextlib
import copy
import io
import math

import server as PS            # proto/server.py (on the path once r2 is loaded): measure_text, as the server prints

FEATURES = ('jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width', 'eye_height',
            'upper_lip_height', 'lower_lip_height', 'brow_height')
TONES = ('T1_light', 'T2_medium', 'T3_tan', 'T4_deep')
UNITS = {'P0': 0.25, 'P1': 1, 'P2': 4}


def fold(a):
    return (a + 180.0) % 360.0 - 180.0


def norm(s):
    return ' '.join(str(s).lower().replace('_', ' ').split())


class CellError(Exception):
    """The fake's chargen.ChargenError (cg.ChargenError): a refused call."""


LIGHT_POOR_FIT = ('light: the face shading in {iid} does not fit one key light well enough to read it; the light is '
                  'not measured in this image')              # scene_server/measure/light.py TEXT_POOR_FIT
POSE_NO_FACE = ('camera_pose: no face was found reliably in {iid}; the camera pose is read from the face, so render '
                'it in view')                                # scene_server/measure/pose.py TEXT_NO_FACE


class Image:
    def __init__(self, image_id, view, tier, shot):
        self.image_id, self.view, self.tier, self.shot = image_id, view, tier, shot
        self.size = (768, 1024) if tier == 'P2' else (384, 512)

    def __repr__(self):
        return f'<{self.image_id} {self.view} {self.size[0]}x{self.size[1]}>'


class Measured(dict):
    def __init__(self, value, text):
        super().__init__(value)
        self.text = text

    def __str__(self):
        return self.text

    __repr__ = __str__


class Listing(list):
    def __str__(self):
        return '\n'.join(f'{i}: {d}' for i, d in self)

    __repr__ = __str__


def default_world(**over):
    w = {
        'ref': {'yaw_deg': 8.0, 'pitch_deg': 2.0, 'roll_deg': 0.5, 'focal_mm': 70.0, 'key_az_deg': 40.0,
                'key_el_deg': 25.0, 'key_fill_ratio': 6.0, 'lab': (58.0, 14.0, 19.0), 'sclera_l': 82.0},
        'target': {f: 30.0 + 3.0 * i for i, f in enumerate(FEATURES)},
        'start': {f: 30.0 + 3.0 * i + (2.0 if i % 2 == 0 else -0.2) for i, f in enumerate(FEATURES)},
        'se': {f: 0.4 for f in FEATURES},
        'weak': ('eye_height',),
        'pose_bias': 4.0,
        'hdris': [('alley_02', 'urban_street', 170.0, 20.0, 4.0), ('field_park_01', 'park_nature', -150.0, 40.0, 12.0),
                  ('forest_path', 'park_nature', 10.0, 30.0, 9.0), ('meadow_04', 'park_nature', 100.0, 25.0, 6.5),
                  ('studio_soft', 'studio', 0.0, 30.0, 5.0)],
        'light_refuse': (),                # images measure.light refuses: 'ref1', an HDRI id, 'verify'
        'pose_refuse': (),                 # images measure.camera_pose refuses: 'ref1', 'front'
        'tone_lab': {'T1_light': (66.0, 12.0, 16.0), 'T2_medium': (60.0, 13.0, 18.0), 'T3_tan': (52.0, 14.0, 20.0),
                     'T4_deep': (42.0, 15.0, 21.0)},
        'texture_shift': {},
        'sclera_l0': 90.0,
        'sclera_slope': 100.0,
        'face_slope': 1.0,
        'yaw_slope': 1.0,
        'unset_rows': (),
        'fit_args': True,                  # P13's compare_shape value carries a fit_args row (False: uniform rows)
        'shape_form': 'pair',              # P13's per-feature 'form' word (None: no form key)
        'budget': 24,
    }
    w.update(over)
    return w


class FakeWorld:
    """The document, the catalogues and the measures. run(code) / submit() is the runner the StepEpisode drives."""

    def __init__(self, **over):
        self.w = default_world(**over)
        self.doc = {'yaw_deg': 0.0, 'pitch_deg': 0.0, 'roll_deg': 0.0, 'focal_mm': 85.0, 'hdri': None,
                    'rotation_deg': 0.0, 'index': 0, 'tone': 'T2_medium', 'lighter_share': 0.0, 'warmer_share': 0.0,
                    'gain': 1.0, 'face': dict(self.w['start']), 'sum': {f: 0.0 for f in FEATURES}}
        self.used, self.n_img, self.images, self.calls, self.cells = 0.0, 0, {}, [], []
        self.submitted, self.closed = False, False
        self.history = []                                    # documents before each committed cell (doc.undo)
        self.ref1 = Image('ref1', 'ref1', 'ref', {'ref': True})
        self.api = PS.LANG if hasattr(PS, 'LANG') else None
        self.ns = {'cg': self._cg(), 'print': print}
        self.shown = []
        self.rot_emitted = []

    # ------------------------------------------------------------------ api checks
    def _arg(self, call, arg, v):
        from r2.oracle_cells import api_range
        lo, hi = api_range(call, arg)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise CellError(f'{call}: {arg} {v!r} is outside {lo}..{hi}')
        return float(v)

    def _log(self, name, **kw):
        self.calls.append((name, kw))

    # ------------------------------------------------------------------ the fake library
    def _cg(self):
        W = self
        ns = type('cg', (), {})()
        ns.ChargenError = CellError
        cam, env, skin, eyes, face, meas, doc = (type(n, (), {})() for n in
                                                 ('camera', 'env', 'skin', 'eyes', 'face', 'measure', 'doc'))

        def set_view(*, yaw_deg, pitch_deg=None, roll_deg=None):
            W._log('camera.set_view', yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg)
            W.doc['yaw_deg'] = W._arg('camera.set_view', 'yaw_deg', yaw_deg)
            if pitch_deg is not None:
                W.doc['pitch_deg'] = W._arg('camera.set_view', 'pitch_deg', pitch_deg)
            if roll_deg is not None:
                W.doc['roll_deg'] = W._arg('camera.set_view', 'roll_deg', roll_deg)

        def set_lens(*, focal_mm):
            W._log('camera.set_lens', focal_mm=focal_mm)
            W.doc['focal_mm'] = W._arg('camera.set_lens', 'focal_mm', focal_mm)

        def set_hdri(*, hdri_id, rotation_deg=None, strength=None):
            W._log('env.set_hdri', hdri_id=hdri_id, rotation_deg=rotation_deg)
            if hdri_id not in [h[0] for h in W.w['hdris']]:
                raise CellError(f'env.set_hdri: unknown hdri_id {hdri_id!r}')
            W.doc['hdri'] = hdri_id
            if rotation_deg is not None:
                W.doc['rotation_deg'] = W._arg('env.set_hdri', 'rotation_deg', rotation_deg)
                W.rot_emitted.append(float(rotation_deg))

        def set_texture(*, index):
            W._log('skin.set_texture', index=index)
            if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index <= 152:
                raise CellError(f'skin.set_texture: index {index!r}')
            W.doc['index'] = index

        def set_tone(*, tone):
            W._log('skin.set_tone', tone=tone)
            if tone not in TONES:
                raise CellError(f'skin.set_tone: tone {tone!r}')
            W.doc['tone'] = tone

        def set_tone_offset(*, lighter_share=None, warmer_share=None):
            W._log('skin.set_tone_offset', lighter_share=lighter_share, warmer_share=warmer_share)
            if lighter_share is not None:
                W.doc['lighter_share'] = W._arg('skin.set_tone_offset', 'lighter_share', lighter_share)
            if warmer_share is not None:
                W.doc['warmer_share'] = W._arg('skin.set_tone_offset', 'warmer_share', warmer_share)

        def set_sclera_brightness(*, gain):
            W._log('eyes.set_sclera_brightness', gain=gain)
            W.doc['gain'] = W._arg('eyes.set_sclera_brightness', 'gain', gain)

        cam.set_view, cam.set_lens = set_view, set_lens
        env.set_hdri = set_hdri
        skin.set_texture, skin.set_tone, skin.set_tone_offset = set_texture, set_tone, set_tone_offset
        eyes.set_sclera_brightness = set_sclera_brightness

        def adjust(f):
            def fn(*, delta_mm):
                W._log(f'face.adjust_{f}', delta_mm=delta_mm)
                d = W._arg(f'face.adjust_{f}', 'delta_mm', delta_mm)
                W._arg(f'face.adjust_{f}', 'delta_mm', W.doc['sum'][f] + d)        # in sum (v3.4)
                W.doc['face'] = dict(W.doc['face'], **{f: W.doc['face'][f] + W.w['face_slope'] * d})
                W.doc['sum'] = dict(W.doc['sum'], **{f: W.doc['sum'][f] + d})
            return fn
        for f in FEATURES:
            setattr(face, f'adjust_{f}', adjust(f))

        def undo(*, cells=1):
            W._log('doc.undo', cells=cells)
            if len(W.history) < cells:
                raise CellError('doc.undo: nothing to undo')
            W.doc = copy.deepcopy(W.history[-cells])
            W._undo = cells
        doc.undo = undo

        def get(*, call, **sel):
            W._log('doc.get', call=call)
            if call in W.w['unset_rows']:
                raise CellError(f'doc.get: {call} {{}} is not set')     # proto/server.py's refusal text
            if call == 'eyes.set_sclera_brightness':
                return {'gain': W.doc['gain']}
            if call == 'skin.set_tone_offset':
                return {'lighter_share': W.doc['lighter_share'], 'warmer_share': W.doc['warmer_share']}
            raise CellError(f'doc.get: {call} is not set')
        doc.get = get

        def render(*, views=('front',), tier='P1', expression='neutral'):
            W._log('render', views=list(views), tier=tier)
            for v in views:
                if v not in ('front', 'left34', 'right34', 'left90', 'right90', 'match:ref1'):
                    raise CellError(f'render: view {v!r}')
            cost = UNITS[tier] * len(views)
            if W.used + cost > W.w['budget']:
                raise CellError('render budget')
            W.used += cost
            out = []
            for v in views:
                W.n_img += 1
                shot = {'match': v == 'match:ref1', 'doc': copy.deepcopy(W.doc), 'view': v}
                im = Image(f'r{W.n_img}', v, tier, shot)
                W.images[im.image_id] = im
                out.append(im)
            return out

        def show(*images):
            W.shown += list(images)

        def find(*, kind, query=''):
            W._log('find', kind=kind, query=query)
            if not isinstance(query, str):
                raise CellError('find: query is text')
            if kind == 'hdri':
                q = norm(query)
                rows = sorted((h for h in W.w['hdris'] if q in norm(h[0]) or q in norm(h[1])), key=lambda h: h[0])
                return Listing((h[0], f'{h[1]} HDRI (env.set_hdri)') for h in rows[:8])
            if kind == 'skin':
                return Listing((f'skin_{i:03d}', f'index {i}: wrinkles low, stubble none, marks low')
                               for i in range(8))
            raise CellError(f'find: kind {kind!r} is not offered in R3a')

        def measured(name, value, ids):
            return Measured(value, PS.measure_text(f'{name} {ids}', value))

        def img(x):
            if x is W.ref1 or x == 'ref1':
                return W.ref1
            if isinstance(x, Image):
                return x
            if isinstance(x, str) and x in W.images:
                return W.images[x]
            raise CellError(f'no image {x!r}')

        def need_match(name, im):
            if im is not W.ref1 and not im.shot['match']:
                raise CellError(f'{name}: the render does not match the reference camera, light and ev (S57)')

        def camera_pose(*, image):
            W._log('measure.camera_pose', image=getattr(image, 'image_id', image))
            im = img(image)
            kind = 'ref1' if im is W.ref1 else im.view
            if kind in W.w['pose_refuse']:
                raise CellError(POSE_NO_FACE.format(iid=im.image_id))
            if im is W.ref1 or im.shot['match']:
                r = W.w['ref']
                yaw, roll = r['yaw_deg'], r['roll_deg']
            else:
                d = im.shot['doc']
                yaw, roll = W.w['yaw_slope'] * d['yaw_deg'] + W.w['pose_bias'], d['roll_deg']
            v = {'yaw_deg': round(yaw, 1), 'pitch_deg': None, 'roll_deg': round(roll, 1), 'distance_m': None,
                 'focal_mm': None}                           # the real body's keys and Nones (pose.py)
            return measured('camera_pose', v, im.image_id)

        def light(*, image):
            W._log('measure.light', image=getattr(image, 'image_id', image))
            im = img(image)
            refuse = W.w['light_refuse']
            if im is W.ref1 or im.shot['match']:
                if 'ref1' in refuse:
                    raise CellError(LIGHT_POOR_FIT.format(iid=im.image_id))
                az, ratio = W.w['ref']['key_az_deg'], W.w['ref']['key_fill_ratio']
            else:
                d = im.shot['doc']
                h = next((x for x in W.w['hdris'] if x[0] == d['hdri']), ('none', 'studio', 0.0, 30.0))
                if h[0] in refuse or ('verify' in refuse and d['rotation_deg'] != 0.0):
                    raise CellError(LIGHT_POOR_FIT.format(iid=im.image_id))
                az, ratio = fold(h[2] + d['rotation_deg']), (h[4] if len(h) > 4 else 8.0)
            v = {'key_az_deg': round(az, 1), 'key_el_deg': None, 'key_fill_ratio': round(ratio, 2), 'fit_r2': 0.8}
            return measured('light', v, im.image_id)             # the real body's keys (light.py): no elevation

        def lab_of(im):
            if im is W.ref1:
                return W.w['ref']['lab']
            d = im.shot['doc']
            base = W.rendered_lab(d['index'], d['tone'])
            return (base[0] + 100.0 * d['lighter_share'], base[1], base[2] + 100.0 * d['warmer_share'])

        def sclera_of(im):
            return W.w['ref']['sclera_l'] if im is W.ref1 else \
                W.w['sclera_l0'] + W.w['sclera_slope'] * (im.shot['doc']['gain'] - 1)

        def skin_colour(*, image, region):
            W._log('measure.skin_colour', image=getattr(image, 'image_id', image), region=region)
            L, a, b = lab_of(img(image))
            return measured('skin_colour', {'L': round(L, 1), 'a': round(a, 1), 'b': round(b, 1),
                                            'ita_deg': round(math.degrees(math.atan2(L - 50.0, b)), 1)}, 'ref1')

        def compare_colour(*, ref, render, region):
            W._log('measure.compare_colour', render=getattr(render, 'image_id', render), region=region)
            r0, r1 = img(ref), img(render)
            need_match('compare_colour', r1)
            if region == 'sclera':
                dl = sclera_of(r1) - sclera_of(r0)
                d = (dl, 0.0, 0.0)
            elif region == 'cheeks':
                d = tuple(y - x for x, y in zip(lab_of(r0), lab_of(r1)))
            else:
                raise CellError(f'compare_colour: region {region!r} not in the fake')
            v = {'de2000': round(math.sqrt(sum(x * x for x in d)), 2), 'dL': round(d[0], 2), 'da': round(d[1], 2),
                 'db': round(d[2], 2)}
            return measured('compare_colour', v, f'ref1 vs {r1.image_id}')

        def compare_shape(*, refs, renders):
            W._log('measure.compare_shape', renders=[getattr(r, 'image_id', r) for r in renders])
            ims = [img(r) for r in renders]
            for im in ims:
                need_match('compare_shape', im)
                if im.tier == 'P0':
                    raise CellError('compare_shape: P0 refused')
            cur = ims[0].shot['doc']['face']
            v = {f: {'target_mm': round(W.w['target'][f], 2), 'se_mm': W.w['se'][f], 'current_mm': round(cur[f], 2)}
                 for f in FEATURES if f not in W.w['weak']}
            if W.w['shape_form'] is not None:
                v = {f: dict(row, form=W.w['shape_form']) for f, row in v.items()}
            if W.w['fit_args']:
                v['fit_args'] = {f'{f}_mm': round(W.w['target'][f], 2) for f in FEATURES}
            return measured('compare_shape', v, f'ref1 vs {",".join(im.image_id for im in ims)}')

        for n, fn in (('camera_pose', camera_pose), ('light', light), ('skin_colour', skin_colour),
                      ('compare_colour', compare_colour), ('compare_shape', compare_shape)):
            setattr(meas, n, fn)
        ns.camera, ns.env, ns.skin, ns.eyes, ns.face, ns.measure, ns.doc = cam, env, skin, eyes, face, meas, doc
        ns.render, ns.show, ns.find, ns.refs = render, show, find, [W.ref1]
        return ns

    def rendered_lab(self, index, tone):
        """The cheek Lab a texture index and tone render (before the tone offset)."""
        base, sh = self.w['tone_lab'][tone], self.w['texture_shift'].get(index, (0.0, 0.0, 0.0))
        return tuple(x + y for x, y in zip(base, sh))

    # ------------------------------------------------------------------ the runner
    def run(self, code):
        if self.closed:
            return {'text': 'the episode is over (submitted)', 'images': [], 'ok': False}
        before = (copy.deepcopy(self.doc), self.used, len(self.calls))
        self.shown, out = [], io.StringIO()
        self.ns['print'] = lambda *a, **k: print(*a, **dict(k, file=out))
        ok, err = True, ''
        try:
            exec(compile(code, f'<cell {len(self.cells) + 1}>', 'exec'), self.ns)
        except Exception as e:                       # noqa: BLE001  (the kernel's rule: any exception fails the cell)
            ok, err = False, f'{type(e).__name__}: {e}'
        if ok:
            self.history.append(before[0])
        else:
            self.doc, self.used = before[0], before[1]
            self.shown = []
        status = f'ok (cell {len(self.cells) + 1})' if ok else 'cell failed: nothing changed'
        text = '\n'.join(x for x in (out.getvalue().rstrip('\n'), err, status) if x)
        self.cells.append({'code': code, 'ok': ok, 'text': text})
        return {'text': text, 'images': [{'size': list(im.size), 'image_id': im.image_id} for im in self.shown],
                'ok': ok}

    def submit(self):
        self.submitted, self.closed = True, True
        return {'text': 'submitted', 'images': [], 'ok': True}

    # ------------------------------------------------------------------ errors (what the rebuild would score)
    def errors(self):
        d, r = self.doc, self.w['ref']
        h = next((x for x in self.w['hdris'] if x[0] == d['hdri']), None)
        az = fold(h[2] + d['rotation_deg']) if h else None
        lab = self.rendered_lab(d['index'], d['tone'])
        lab = (lab[0] + 100 * d['lighter_share'], lab[1], lab[2] + 100 * d['warmer_share'])
        return {'face_mm': sum(abs(d['face'][f] - self.w['target'][f]) for f in FEATURES) / len(FEATURES),
                'face': {f: d['face'][f] - self.w['target'][f] for f in FEATURES},
                'light_az': None if az is None else abs(fold(az - r['key_az_deg'])),
                'yaw': self.w['yaw_slope'] * d['yaw_deg'] + self.w['pose_bias'] - r['yaw_deg'],
                'skin_de': math.sqrt(sum((x - y) ** 2 for x, y in zip(lab, r['lab']))),
                'sclera_dl': self.w['sclera_l0'] + self.w['sclera_slope'] * (d['gain'] - 1) - r['sclera_l']}


@contextlib.contextmanager
def nothing():
    yield


class PreflightEpisode:
    """fix1d: a fake scene_server.episode.Episode for the preflights' measure_face (no Blender, no server). The calls
    are checked as the server checks them: every numeric argument is clamped to its api.json range with dsl's note
    ('<arg> <v> clamped to <c> (range lo..hi)'), and a face delta again so the feature's sum stays within +-R, with
    the server's note; the notes come back in the cell's end reply. Measures follow the set values exactly: front
    yaw = the set yaw, key azimuth = fold(base_az + rotation), sclera dL = sclera_slope x (gain - 1) (sclera_model
    'cuberoot': (L0 + 16) gain^(1/3) - 16 - ref_L, P13's linear-light gain on L*), cheek dL and db = 100 x the lighter
    and warmer shares, current_mm = 30 + face_slope x the feature's sum (target 31, se 0.4)."""

    def __init__(self, api_range, features=FEATURES, sclera_slope=34.0, face_slope=1.0, base_az=40.0,
                 sclera_model='linear', sclera_L0=85.0, ref_L=80.0):
        self.api_range, self.features = api_range, tuple(features)
        self.sclera_slope, self.face_slope, self.base_az = sclera_slope, face_slope, base_az
        self.sclera_model, self.sclera_L0, self.ref_L = sclera_model, sclera_L0, ref_L
        self.state, self.sums, self.calls, self.cells, self.notes = {}, {}, [], [], []
        self.label, self.closed, self.n_img = None, False, 0

    def load_face(self, face_id, library=None):
        self.face = face_id

    def begin(self, label):
        self.label, self.notes = label, []

    def end(self, ok):
        self.cells.append(self.label)
        r = {'notes': list(self.notes), 'status': 'ok', 'shown': [], 'changed': [], 'refused': False}
        self.label, self.notes = None, []
        return r

    def close(self):
        self.closed = True

    def _clamp(self, name, kw):
        for k, v in list(kw.items()):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            try:
                lo, hi = self.api_range(name, k)
            except ValueError:
                continue
            if not lo <= v <= hi:
                c = min(max(v, lo), hi)
                self.notes.append(f'{name}: {k} {v:g} clamped to {c:g} (range {lo:g}..{hi:g})')
                kw[k] = c
        return kw

    def call(self, name, /, **kw):
        kw = self._clamp(name, dict(kw))
        self.calls.append((name, dict(kw)))
        if name.startswith('face.adjust_'):
            R = self.api_range(name, 'delta_mm')[1]
            off, d = self.sums.get(name, 0.0), kw['delta_mm']
            d2 = min(max(d, -R - off), R - off)
            if d2 != d:
                self.notes.append(f'{name}: delta_mm {d:g} clamped to {d2:g}: the summed edit of this feature since '
                                  f'the start or fit stays within +-{R:g} mm')
            self.sums[name] = off + d2
            return {'ok': None}
        if name == 'render':
            self.n_img += 1
            return {'ok': [{'image_id': f'img{self.n_img}'}]}
        if name.startswith('measure.'):
            return {'ok': {'value': self._measure(name, kw)}}       # a measure's reply carries its value
        self.state[name] = dict(self.state.get(name) or {}, **kw)
        return {'ok': None}

    def _measure(self, name, kw):
        st = self.state
        if name == 'measure.camera_pose':
            return {'yaw_deg': (st.get('camera.set_view') or {}).get('yaw_deg', 0.0)}
        if name == 'measure.light':
            return {'key_az_deg': fold(self.base_az + (st.get('env.set_hdri') or {}).get('rotation_deg', 0.0))}
        if name == 'measure.compare_colour':
            if kw.get('region') == 'sclera':
                g = (st.get('eyes.set_sclera_brightness') or {}).get('gain', 1.0)
                if self.sclera_model == 'cuberoot':
                    return {'dL': (self.sclera_L0 + 16.0) * g ** (1.0 / 3.0) - 16.0 - self.ref_L}
                return {'dL': self.sclera_slope * (g - 1)}
            to = st.get('skin.set_tone_offset') or {}
            return {'dL': 100.0 * to.get('lighter_share', 0.0), 'db': 100.0 * to.get('warmer_share', 0.0)}
        if name == 'measure.compare_shape':
            return {f: {'current_mm': 30.0 + self.face_slope * self.sums.get(f'face.adjust_{f}', 0.0),
                        'target_mm': 31.0, 'se_mm': 0.4} for f in self.features}
        raise ValueError(f'PreflightEpisode: no measure {name}')

    def run_cell(self, code):
        rows = '\n'.join(f'{f}: target_mm=31 se_mm=0.4 current_mm=30' for f in self.features)
        return {'ok': True, 'text': f'{rows}\nkeys {sorted(self.features)!r}'}


class PreflightEP:
    """The `episode` module the preflights import, handing out one PreflightEpisode."""

    def __init__(self, ep):
        self.ep, self.made = ep, []

    def Episode(self, *a, **kw):
        self.made.append((a, kw))
        return self.ep
