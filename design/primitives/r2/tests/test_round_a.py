"""r2/tests/test_round_a.py: Round A in the scripted solver, the capture notes and the look-up.

The reactive build is driven by a fake that answers each cell with the text a server prints for it (the forms of
the 22 Nov box records), so the branches are read from what the model sees: a fact the notes leave out, a place that
is not noted, a measure that refuses. Pure: no Blender, no server, no D:.

    R2_TEST_TMP=/var/tmp/<ext4 folder> ~/venvs/chargen-model/bin/python -I -B \\
        design/primitives/r2/tests/test_round_a.py
"""
import copy
import importlib.util
import json
import os
import random
import re
import sys
import unittest

_spec = importlib.util.spec_from_file_location('r2_testlib', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                          'r2_testlib.py'))
T = importlib.util.module_from_spec(_spec)
sys.modules['r2_testlib'] = T
_spec.loader.exec_module(T)
T.require_lfm3()           # r2 loads only with the LFM3 tokenizer and chat template

O, N, C = T.load_r2('r2.oracle_r2', 'r2.notes_r3b', 'r2.oracle_cells')
sys.path.insert(0, os.path.join(os.path.dirname(T.HERE), '..', 'proto'))

PLACE = 'forest_path_02'
KIND = 'park_nature'
CAMERA = [['camera.set_view', {'pitch_deg': 4.5, 'roll_deg': -3.0, 'yaw_deg': 12.0}],
          ['camera.set_lens', {'focal_mm': 85.0}],
          ['camera.set_aperture', {'dof': True, 'fstop': 5.6}],
          ['camera.set_framing', {'face_frac': 0.52, 'face_y': 0.36, 'offset_x': -0.14}]]
ENV = [['env.clear_lights', {}],
       ['env.set_hdri', {'hdri_id': PLACE, 'rotation_deg': 57.2, 'strength': 1.17}],
       ['env.add_light', {'kind': 'window', 'azimuth_deg': -11.5, 'elevation_deg': 10.9, 'distance_m': 2.07,
                          'size_m': 1.43, 'power_w': 104.2}],
       ['camera.set_white_balance', {'kelvin': 5087.0, 'tint_offset': 0.0}],
       ['camera.set_ev_offset', {'ev': -0.7}]]
SKIN = [['skin.set_texture', {'index': 128}], ['skin.set_tone', {'tone': 'T3_tan'}],
        ['skin.set_tone_offset', {'lighter_share': -0.0661, 'warmer_share': -0.0391}],
        ['skin.set_oiliness', {'share': 0.5137}], ['skin.set_detail', {'strength': 0.8397}]]
FACE = [['face.adjust_jaw_width', {'delta_mm': 0.22}], ['face.adjust_chin_height', {'delta_mm': -4.38}],
        ['face.adjust_philtrum_length', {'delta_mm': -1.71}], ['face.adjust_nose_length', {'delta_mm': 0.65}],
        ['face.adjust_upper_lip_height', {'delta_mm': 1.4}], ['face.adjust_lower_lip_height', {'delta_mm': 1.6}]]
LOOKS = [['hair.grow_style', {'style': 'mid_wavy'}],
         ['hair.set_colour', {'grey_share': 0.0, 'melanin': 0.9852, 'redness': 0.0956}],
         ['eyes.set_iris_melanin', {'od550': 1.9712}], ['eyes.set_iris_pheomelanin', {'share': 0.8}],
         ['eyes.set_iris_scatter', {'power': 1.0, 'strength': 2.1158}]]
SKIN_LIST = ('skin: 3 indices have wrinkles Low, stubble None, marks Medium (Epic\'s attributes); each row: its '
             'measured wrinkle_abs and beard_tex\nskin_026: index 26: wrinkle_abs 33, beard_tex -0.04\n'
             'skin_128: index 128: wrinkle_abs 37, beard_tex -0.07\nskin_000: index 0: wrinkle_abs 38, beard_tex 0.11')
SHAPE = ('compare_shape {ref} vs r4: d[name][key]; numbers: target_mm se_mm current_mm form\n'
         'chin_height: 30.91 3.92 33.94 pair\nphiltrum_length: 13.31 3.07 14.5 pair\n'
         'upper_lip_height: 8.87 1.29 7.44 pair\nlower_lip_height: 11.83 0.95 10.27 pair\n'
         'one edit per row whose gap is over its se_mm: 0.5 * (target_mm - current_mm)')
NO_ROW = ('compare_shape ref1 vs r4: no row\nnot measured on this reference (the lips are apart, a smile): '
          'chin_height, philtrum_length, upper_lip_height, lower_lip_height; these rows need a reference with the '
          'mouth at rest')
READ = ('face_points {ref}: d[name][key]; numbers: edit_mm se_mm\nmidcheek_width: 1.9 1.18\n'
        'chin_height: -3.1 1.36\nnose_width: 0.42 0.32')
NOT_FRONT = ('face_points: {} is not a front view (the read-out was fitted on faces turned at most 20 deg, seen from '
             'near eye level); read a front photo')
TURNED = 'compare_shape: reference ref1 is turned too far for the front measure (|yaw| over 25 deg)'
NO_LIGHT = ('compare_colour: the light of ref1 was not noted, so its colours cannot be compared with a render; '
            'nothing was measured')
PAGE1 = [f'place_{i:02d}' for i in range(7)] + [PLACE]        # the photo's own place is the LAST row of page 1
SOFT = 'light: little direct light reaches the face in {} (the key is behind the head, or the light is flat); the ' \
       'light is not measured in this image'
NO_FACE = "light: no face was found reliably in {}; the light is read from the face's shading, so render it in view"
NO_KEY = 'light: the face shading in {} does not fit one key light well enough to read it; the light is not ' \
         'measured in this image'


def entry(**kw):
    """A Round A oracle entry (families_r3a.full_episode's form)."""
    o = {'looks': copy.deepcopy(LOOKS), 'plan': 'reactive', 'skin_query': 'low wrinkles no stubble medium marks',
         'place': 'given', 'round_a': True, 'unknown': [],
         'truth': {'camera': copy.deepcopy(CAMERA), 'env': copy.deepcopy(ENV), 'skin': copy.deepcopy(SKIN),
                   'face': copy.deepcopy(FACE)}}
    o.update(kw)
    return o


class World:
    """Answers a cell with what a server prints for it. Settings: pose (the framing numbers read on ref1 or None),
    light (False: the light measure refuses), shape ({ref: text or an error text}), no_light (the colour compare
    refuses), pages (the place listing's pages), own (the light of the build's own views, one per such picture and
    the last one for every later picture: a key direction in degrees or (direction, key_fill_ratio), 'soft' (the
    measure's "key behind the head" refusal), 'nokey' (its "no one key fits" refusal) or 'none'; default: the
    photo's; light: True, False (= 'soft'), 'nokey', 'left' / 'right')."""

    def __init__(self, framing=(0.41, 0.37, -0.12), light=True, shape=None, no_light=False, more=181, own=(),
                 pitch=None, points=('ref1',), read=None, single=False, turned=(), fit_pct=None, posed=(), hair=None):
        self.hair = hair                                           # fit.4: measure.hair's word on ref1 ('refuse')
        self.turned, self.fit_pct = tuple(turned), dict(fit_pct or {})     # fit.1: face_fit's refusal, its fit_pct
        self.posed = tuple(posed)                                  # fit.3: the photos the tool reads as posed
        self.single = single                                       # the place listing: the one row of the kind
        self.points = points                                       # Round B: the photos the read-out answers
        self.read = read or READ                                   # its table's text
        self.framing, self.light, self.no_light, self.more = framing, light, no_light, more
        self.pitch = pitch                                         # Round B: the pose measure's pitch_deg (or None)
        self.own, self.n_own = list(own), 0
        self.shape = shape or {'ref1': SHAPE.format(ref='ref1')}
        self.cells = []

    def _try(self, var, text, refused):
        return f'not_measured {var}\n{text}' if refused else text

    def answer(self, code):
        self.cells.append(code)
        out = []
        for line in code.split('\n'):
            line = line.strip()
            m = re.match(r'(\w+) = cg\.(\w+(?:\.\w+)*)\((.*)\)$', line)
            if not m:
                continue
            var, call, args = m.groups()
            if call == 'measure.camera_pose':
                fr = ' '.join(f'{k}={v}' for k, v in zip(O.FRAMING_KEYS, self.framing or (None,) * 3))
                img = 'ref1' if 'ref1' in args else 'r1'
                out.append(f'camera_pose {img}: yaw_deg=12.3 pitch_deg={self.pitch} roll_deg=-2.8 distance_m=None '
                           f'focal_mm=None {fr}')
            elif call == 'measure.light':
                img, got = 'ref1', -32.0 if self.light is True else self.light or 'soft'
                if 'ref1' not in args:                               # an own view: the next of self.own
                    img = 'r%d' % len(self.cells)
                    got = (self.own[min(self.n_own, len(self.own) - 1)] if self.own else got)
                    self.n_own += 1
                if got in ('left', 'right'):                         # Round B: the side alone
                    out.append(f'light {img}: key_az_deg=None key_el_deg=None key_fill_ratio=None fit_r2=0.31 '
                               f'key_side={got}')
                elif isinstance(got, str):
                    out.append(self._try(var, {'soft': SOFT, 'nokey': NO_KEY}.get(got, NO_FACE).format(img), True))
                else:
                    got, ratio = got if isinstance(got, tuple) else (got, 4.4)      # (azimuth, key_fill_ratio)
                    side = 'front' if abs(got) < 15 else 'left' if got > 0 else 'right'
                    out.append(f'light {img}: key_az_deg={got} key_el_deg=None key_fill_ratio={ratio} fit_r2=0.81 '
                               f'key_side={side}')
            elif call == 'find' and 'kind="skin"' in args:
                out.append(SKIN_LIST)
            elif call == 'find' and 'kind="hdri"' in args:
                q = re.search(r'query="([^"]*)"', args).group(1)
                page = int((re.search(r'page=(\d+)', args) or [0, 1])[1])
                if q == 'park nature path' or self.single:
                    out.append(f'{PLACE}: {KIND} HDRI (env.set_hdri)')
                else:
                    names = PAGE1 if page == 1 else [f'page{page}_{i}' for i in range(8)]
                    rows = [f'{n}: {KIND} HDRI (env.set_hdri)' for n in names]
                    rows[0] = rows[0].replace(KIND, 'studio')      # a row of another kind, named like the query
                    left = self.more - (page - 1) * 8
                    out.append('\n'.join(rows + ([f'...: {left} more; the next ones: cg.find(kind="hdri", '
                                                  f'query="{q}", page={page + 1})'] if left > 0 else [])))
            elif call == 'measure.hair':                           # fit.4: the hair texture read
                out.append(self._try(var, 'hair: ref1 is turned too far (yaw about 52 deg; at most 45): read another '
                                          'photo', True) if self.hair == 'refuse' else f'hair ref1: texture={self.hair}')
            elif call == 'find' and 'kind="hair_style"' in args:
                out.append('mid_wavy: wavy, medium: ear-length wavy hair\nmid_curly: curly, medium: ear-length loose '
                           'curls')
            elif call == 'measure.compare_colour':
                out.append(self._try(var, NO_LIGHT if self.no_light else
                                     'compare_colour ref1 vs r5: de2000=0.4 dL=-0.61 da=-0.01 db=0.15', self.no_light))
            elif call == 'measure.face_fit':                       # fit.1: the full-shape fit
                imgs = re.findall(r'"(ref\d)"', re.search(r'images=\[([^\]]*)\]', args).group(1))
                turned = [r for r in imgs if r in self.turned]
                if turned:
                    out.append(self._try(var, f'face_fit: {turned[0]} is turned too far (|yaw| 71 deg over 60); fit '
                                              f'on the other photos', True))
                else:
                    rows = [f'photo{k}: image={r} yaw_deg=3.1 expression={"smile@1.0" if r in self.posed else "rest"} '
                            f'fit_pct={self.fit_pct.get(r, 1.2)} mouth_pct=1.4 overlay=v{k}' for k, r in enumerate(imgs, 1)]
                    rows += [f'{r}: shows an expression (a smile, parted lips; fitted as smile), mouth left out'
                             if r in self.posed else f'{r}: at rest, held at rest' for r in imgs]
                    out.append('\n'.join([f'face_fit  vs {", ".join(imgs)}: shape weights=[405 numbers] '
                                          f'(cg.face.set_shape(weights={var}["shape"]["weights"]))'] + rows +
                                         ['fit_mm (d[control]["fit_mm"], from the start head): midcheek_width=1.1 '
                                          'chin_height=-2.5 nose_width=0.3 jaw_width=1.7']))
            elif call == 'measure.face_points':
                ref = re.search(r'image="(ref\d)"', args).group(1)
                out.append(self.read.format(ref=ref) if ref in self.points else
                           self._try(var, NOT_FRONT.format(ref), True))
            elif call == 'measure.compare_shape':
                ref = re.search(r'refs=\["(ref\d)"\]', args).group(1)
                text = self.shape.get(ref, TURNED)
                out.append(self._try(var, text, not text.startswith('compare_shape ref') or False)
                           if 'vs' not in text else text)
        return {'ok': True, 'text': '\n'.join(out + [f'[cell {len(self.cells)} ok]'])}


def run(oracle, world):
    """The build's cells [(phase, code, sentence before the code)] and the policy, driven to its submit."""
    p = O.ReactivePolicy(oracle, frozen=False)
    last, n = None, 0
    while True:
        turn = p.next_turn(last)
        n += 1
        if turn is None or p.pending == 'submit' or n > 30:
            break
        last = world.answer(p.cells[-1])
    p.close({'ok': True, 'text': 'submit: exported'})
    return p


def cell(p, phase, k=0):
    return [c for c, s in zip(p.cells, p.log) if s['phase'] == phase][k]


def phases(p):
    return [s['phase'] for s in p.log]


class Solver(unittest.TestCase):
    def test_all_noted_reads_the_roll_and_sets_the_offset(self):
        p = run(entry(), World())
        self.assertEqual((p.status, p.submit_ok), ('done', True))
        self.assertEqual(phases(p), ['look', 'shot', 'looks', 'skin', 'face_measure', 'face_seen', 'face_edit',
                                     'last_look'])
        last = p.cells[-1]                                           # the finished head in the build's own scene
        self.assertEqual(last.split('\n')[0], 'rz = cg.render(views=["front"], tier="P1")')
        self.assertIn('prz = cg.measure.camera_pose(image=rz[0])', last)
        self.assertNotIn('measure.light', last)                      # the place was noted
        self.assertNotIn('match:', last)
        shot = cell(p, 'shot')
        self.assertIn('roll_deg=min(15.0, max(-15.0, p1["roll_deg"]))', shot)
        self.assertIn('cg.camera.set_lens(focal_mm=85.0)', shot)
        self.assertIn('cg.camera.set_framing(face_frac=0.52, face_y=0.36, offset_x=-0.14)', shot)
        self.assertIn('cg.camera.set_ev_offset(ev=-0.7)', shot)
        self.assertIn(f'hdri_id="{PLACE}"', shot)
        self.assertNotIn('measure.light', cell(p, 'look'))
        self.assertIn('except cg.ChargenError as e:', shot)          # a refusal prints its reason
        self.assertEqual(p.note['shape'], 'ref1')

    def test_an_entry_before_round_a_keeps_its_cells(self):
        o = entry()
        del o['round_a'], o['unknown']
        o['truth']['env'] = o['truth']['env'][:-1]
        p = run(o, World())
        shot = cell(p, 'shot')
        self.assertNotIn('roll_deg', shot)
        self.assertNotIn('last_look', phases(p))
        self.assertIn('except cg.ChargenError:\n', shot)
        self.assertNotIn('print(e)', '\n'.join(p.cells))
        for bad in ({'unknown': ['lens']}, {'shape_ref': 'ref2'}, {'place': 'kind', 'place_query': 'park nature'}):
            with self.assertRaises(ValueError):
                O.check_reactive(dict(o, **bad))

    def test_framing_and_lens_not_noted(self):
        p = run(entry(unknown=['framing', 'lens']), World())
        shot = cell(p, 'shot')
        self.assertNotIn('set_lens', shot)
        self.assertIn('cg.camera.set_framing(face_frac=min(0.7, max(0.15, p1["face_frac"])), '
                      'face_y=min(0.6, max(0.3, p1["face_y"])), offset_x=min(0.3, max(-0.3, p1["offset_x"])))', shot)
        self.assertNotIn('0.52', shot)                               # no number of the truth's framing
        self.assertEqual(p.note['framing'], 'read')
        p = run(entry(unknown=['framing']), World(framing=None))     # the picture gave no framing: the default stays
        self.assertNotIn('set_framing', cell(p, 'shot'))
        self.assertEqual(p.note['framing'], 'default')

    def test_pitch_not_noted(self):
        """Round B: the camera pitch is the pose measure's reading of the photo, bounded to its range; where the
        measure gives none, the camera's own pitch stays (no number of the truth's is written)."""
        p = run(entry(unknown=['pitch']), World(pitch=3.6))
        self.assertEqual((p.status, p.submit_ok), ('done', True))
        view = next(ln for ln in cell(p, 'shot').split('\n') if 'cg.camera.set_view(' in ln)
        self.assertEqual(view, 'cg.camera.set_view(pitch_deg=min(30.0, max(-30.0, p1["pitch_deg"])), '
                               'yaw_deg=min(95.0, max(-95.0, p1["yaw_deg"])), '
                               'roll_deg=min(15.0, max(-15.0, p1["roll_deg"])))')
        self.assertEqual(p.note['pitch'], 'read')
        p = run(entry(unknown=['pitch']), World())
        view = next(ln for ln in cell(p, 'shot').split('\n') if 'cg.camera.set_view(' in ln)
        self.assertNotIn('pitch_deg', view)
        self.assertIn('yaw_deg=', view)
        self.assertNotIn('4.5', cell(p, 'shot'))
        self.assertEqual(p.note['pitch'], 'default')
        p = run(entry(), World(pitch=3.6))                           # noted: the note's number, whatever is read
        self.assertIn('cg.camera.set_view(pitch_deg=4.5, ', cell(p, 'shot'))
        self.assertIsNone(p.note['pitch'])

    def test_light_not_noted(self):
        p = run(entry(unknown=['light']), World(no_light=True))
        self.assertIn('l1 = cg.measure.light(image="ref1")', cell(p, 'look'))
        shot = cell(p, 'shot')
        for gone in ('kind="window"', 'set_white_balance', 'set_ev_offset', '104.2'):
            self.assertNotIn(gone, shot)
        self.assertIn('cg.env.add_light(kind="softbox", azimuth_deg=min(180.0, max(-180.0, l1["key_az_deg"])), '
                      'power_w=20.0)', shot)
        self.assertIn(f'hdri_id="{PLACE}"', shot)                    # the place was noted
        # fit.3: no colour compare at all (it refuses every photo whose light was not noted) and no fix is written
        self.assertFalse([c for c in p.cells if 'compare_colour' in c])
        self.assertNotIn('fix', phases(p))
        self.assertEqual((p.note['colour_refused'], p.note['key_light'], p.note['colour_final']), (0, True, None))
        self.assertEqual(p.status, 'done')
        self.assertEqual(p.note['key_light_by'], 'azimuth')
        p = run(entry(unknown=['light']), World(no_light=True, light=False))
        self.assertNotIn('add_light', cell(p, 'shot'))               # no reading of the key side: no lamp
        self.assertEqual((p.note['key_light'], p.note['key_light_by']), (False, None))
        for side, az in (('left', '45.0'), ('right', '-45.0')):      # Round B: the side alone was read
            p = run(entry(unknown=['light']), World(no_light=True, light=side))
            self.assertIn(f'cg.env.add_light(kind="softbox", azimuth_deg={az}, power_w=20.0)', cell(p, 'shot'))
            self.assertEqual((p.note['key_light'], p.note['key_light_by'], p.status), (True, 'side', 'done'))
        with self.assertRaises(ValueError):                          # a slip needs the colour gap
            O.check_reactive(entry(unknown=['light'], slip={'part': 'skin', 'call': 'skin.set_tone', 'arg': 'tone',
                                                            'wrong': 'T5_deep'}))

    def test_a_wrong_tone_without_light_notes_is_seen_and_set_back(self):
        f = [{'stage': 'skin', 'kind': 'tone', 'call': 'skin.set_tone', 'set': {'tone': 'T5_deep'},
              'say': 'The skin is darker than in the photos.'}]
        p = run(entry(unknown=['light'], faults=f), World(no_light=True))
        i = phases(p).index('skin')
        self.assertIn('tone="T5_deep"', p.cells[i])
        self.assertEqual(phases(p)[i + 1], 'fault_fix')
        self.assertEqual(p.cells[i + 1].split('\n')[0], 'cg.skin.set_tone(tone="T3_tan")')
        self.assertEqual(p.info()['wrong_cells'], [i])

    def test_a_place_that_is_not_noted(self):
        picks, paged = set(), 0
        for seed in range(40):
            o = entry(place='kind', place_query='park nature', place_kind=KIND, place_seed=seed)
            p = run(o, World())
            self.assertIn('h = cg.find(kind="hdri", query="park nature")', cell(p, 'look'))
            shot = cell(p, 'shot')
            m = re.search(r'cg\.env\.set_hdri\(hdri_id="([^"]+)"\)', shot)       # no turn, no strength
            self.assertTrue(m, shot)
            self.assertNotIn('rotation_deg', shot)
            if 'look_place' in phases(p):
                paged += 1
                page = int(re.search(r'page=(\d+)', cell(p, 'look_place')).group(1))
                self.assertTrue(2 <= page <= 24 and m.group(1).startswith(f'page{page}_'))
            else:
                self.assertIn(m.group(1), PAGE1)
            self.assertNotIn(m.group(1), ('place_00', f'page{m.group(1)[4:6]}_0'))   # the row of another kind
            picks.add(m.group(1))
            # its light is read next to the photo's; the same side: no move, and the same again at the end
            self.assertIn('l1 = cg.measure.light(image="ref1")', cell(p, 'look'))
            self.assertIn('lrh = cg.measure.light(image=rh[0])', shot)
            self.assertIn('lrz = cg.measure.light(image=rz[0])', p.cells[-1])
            self.assertFalse({'place_turn', 'place_next'} & set(phases(p)))
            self.assertEqual((p.note['place_light'], p.note['place_turns'], p.note['place_tries']), ('agree', 0, 0))
        self.assertGreater(len(picks), 12)                           # never one habitual row
        self.assertTrue(10 <= paged <= 30)
        with self.assertRaises(ValueError):
            O.check_reactive(entry(place='kind', place_query='park nature'))

    def _kind(self, seed=3, **kw):
        return entry(place='kind', place_query='park nature', place_kind=KIND, place_seed=seed, **kw)

    def test_a_place_whose_key_light_is_on_another_side_is_turned(self):
        p = run(self._kind(), World(own=[75.0, -30.0]))              # the photo's key: -32
        i = phases(p).index('shot')
        self.assertEqual(phases(p)[i + 1], 'place_turn')
        turn = p.cells[i + 1]
        pick = re.search(r'set_hdri\(hdri_id="([^"]+)"\)', cell(p, 'shot')).group(1)
        self.assertEqual(turn.split('\n')[0], f'cg.env.set_hdri(hdri_id="{pick}", '
                                              'rotation_deg=((l1["key_az_deg"] - lrh["key_az_deg"]) % 360.0))')
        self.assertIn('rt0 = cg.render(views=["front"], tier="P1")', turn)
        self.assertIn('lrt0 = cg.measure.light(image=rt0[0])', turn)
        self.assertEqual(p.log[i + 1].get('retry'), False)
        self.assertEqual(phases(p).count('place_turn'), 1)
        self.assertNotIn('place_next', phases(p))
        self.assertEqual((p.note['place_light'], p.note['place_turns'], p.note['place_tries']), ('agree', 1, 0))
        self.assertEqual(O.light_agree(('key', 170.0), ('key', -165.0)), True)      # 25 apart across the half turn
        self.assertEqual(O.light_agree(('key', -32.0), ('key', 9.0)), False)        # 41 apart

    def test_the_sentence_before_a_place_move_says_what_differs(self):
        said = {}
        for own, key in (([75.0, -30.0], 'turn'), (['soft', -30.0], 'softer')):
            o, w = self._kind(), World(own=own)
            pol = O.ReactivePolicy(o, frozen=False)
            last = None
            for _ in range(30):
                turn = pol.next_turn(last)
                if turn is None or pol.pending == 'submit':
                    break
                if pol.log[-1]['phase'] in ('place_turn', 'place_next'):
                    said[key] = turn.split('\n')[0]
                last = w.answer(pol.cells[-1])
            pol.close({'ok': True, 'text': 'submit: exported'})
        self.assertEqual(said, {k: O.PLACE_SAY[k] for k in ('turn', 'softer')})
        p = run(self._kind(), World(light='nokey', own=[20.0, 'soft']))      # the photo: no one key light fits
        self.assertEqual((phases(p).count('place_next'), phases(p).count('place_turn')), (1, 0))

    def test_a_key_behind_the_head_in_the_photo_turns_the_place_half_round_first(self):
        """rb.2: the photo's refusal says the key is behind the head and the own view reads a key."""
        p = run(self._kind(), World(light=False, own=[20.0, 'soft']))
        i = phases(p).index('shot')
        self.assertEqual((phases(p)[i + 1], phases(p).count('place_turn'), phases(p).count('place_next')),
                         ('place_turn', 1, 0))
        pick = re.search(r'set_hdri\(hdri_id="([^"]+)"\)', cell(p, 'shot')).group(1)
        self.assertEqual(p.cells[i + 1].split('\n')[0], f'cg.env.set_hdri(hdri_id="{pick}", rotation_deg=180.0)')
        self.assertEqual((p.note['place_light'], p.note['place_turns'], p.note['place_tries']), ('agree', 1, 0))
        pol, w, last, said = O.ReactivePolicy(self._kind(), frozen=False), World(light=False, own=[20.0, 'soft']), None, []
        for _ in range(30):
            turn = pol.next_turn(last)
            if turn is None or pol.pending == 'submit':
                break
            if pol.log[-1]['phase'] == 'place_turn':
                said.append(turn.split('\n')[0])
            last = w.answer(pol.cells[-1])
        pol.close({'ok': True, 'text': 'submit: exported'})
        self.assertEqual(said, [O.PLACE_SAY['behind']])
        # the half turn does not help: another place, its half turn, and then the bound on moves
        p = run(self._kind(), World(light=False, own=[20.0, 30.0, 25.0, 40.0]))
        j = [x for x in phases(p) if x.startswith('place_')]
        self.assertEqual(j, ['place_turn', 'place_next', 'place_turn'])
        self.assertEqual(O.PLACE_MOVES, 3)
        self.assertEqual((p.note['place_light'], p.note['place_turns'], p.note['place_tries']), ('differ', 2, 1))
        self.assertEqual((p.status, phases(p)[-1]), ('done', 'last_look'))

    def test_a_key_near_the_measures_floor_agrees_with_a_photo_without_one(self):
        """rb.2: within KEY_NEAR times the floor for its azimuth (1.5 in front of the face plane, 3.0 behind it)."""
        A = O.light_agree
        for photo in (('soft', 'behind'), ('soft', 'nokey')):
            for own, want in ((('key', 20.0, 1.87), True), (('key', 20.0, 1.88), False), (('key', -90.0, 1.5), True),
                              (('key', 120.0, 3.75), True), (('key', 120.0, 3.76), False), (('key', 20.0, None), False),
                              (('key', 20.0), False)):
                # 25 Nov: any key behind the face plane agrees with the back-light refusal (the test after next)
                self.assertIs(A(photo, own), want or (photo[1] == 'behind' and abs(own[1]) > 90), (photo, own))
        self.assertIs(A(('key', 20.0, 1.6), ('soft', 'nokey')), False)       # the photo's own key is a key
        for light in (False, 'nokey'):
            p = run(self._kind(), World(light=light, own=[(20.0, 1.8)]))
            self.assertEqual([x for x in phases(p) if x.startswith('place_')], [])
            self.assertEqual(p.note['place_light'], 'agree')
        self.assertEqual(O.light_state('light r1: key_az_deg=-52 key_el_deg=None key_fill_ratio=2.96 fit_r2=0.703 '
                                       'key_side=right', 'l1'), ('key', -52.0, 2.96))
        self.assertEqual(O.light_state('not_measured l1\n' + SOFT.format('ref1'), 'l1'), ('soft', 'behind'))
        self.assertEqual(O.light_state('not_measured l1\n' + NO_KEY.format('ref1'), 'l1'), ('soft', 'nokey'))
        from scene_server.measure import light as L                  # the solver's copy of the measure's lines
        self.assertEqual(O.KEY_FLOOR, (L.RATIO_MIN, L.RATIO_CLEAR, L.BACK_AZ_DEG))
        self.assertEqual((SOFT.split(' in {}')[0], NO_KEY.split(' in {}')[0]),
                         (L.TEXT_BEHIND.split(' in {iid}')[0], L.TEXT_POOR_FIT.split(' in {iid}')[0]))

    def test_every_listed_place_of_the_kind_is_a_candidate_and_the_last_look_is_bounded(self):
        seen = 0
        for seed in range(12):
            p = run(self._kind(seed=seed), World())
            first = set(PAGE1[1:])                                   # page 1's rows of the kind
            if 'look_place' in phases(p):
                seen += 1
                self.assertTrue(first < set(p.place_listed), seed)
                self.assertEqual(len(p.place_listed), 7 + 7)         # and the later page's
            else:
                self.assertEqual(set(p.place_listed), first)
        self.assertTrue(0 < seen < 12)
        # the own view agrees at first and differs at the last look: a move then, unless the build is long already
        p = run(self._kind(), World(own=[-30.0, 75.0]))
        self.assertIn('place_turn', phases(p)[phases(p).index('last_look'):])
        keep = O.PLACE_LAST_CELLS
        try:
            O.PLACE_LAST_CELLS = 0
            p = run(self._kind(), World(own=[-30.0, 75.0]))
        finally:
            O.PLACE_LAST_CELLS = keep
        self.assertEqual(([x for x in phases(p) if x.startswith('place_')], p.note['place_light']), ([], 'differ'))

    def test_a_key_behind_the_face_plane_agrees_with_the_back_light_refusal(self):
        back, front, behind, nokey = ('key', -127.0, 16.2), ('key', 57.5, 9.3), ('soft', 'behind'), ('soft', 'nokey')
        for a, b in ((behind, back), (back, behind), (('key', 104.0, 5.4), behind)):
            self.assertIs(O.light_agree(a, b), True, (a, b))
        for a, b in ((behind, front), (front, behind), (nokey, back), (back, nokey), (('key', 90.0, 9.0), behind)):
            self.assertIs(O.light_agree(a, b), False, (a, b))
        # the photo's key is behind the head, the own view's is behind the face plane: no move, no sentence
        p = run(self._kind(), World(light='soft', own=[(-127.0, 16.2)]))
        self.assertEqual(([x for x in phases(p) if x.startswith('place_')], p.note['place_light']), ([], 'agree'))
        # in front first: the half turn, and the key behind the face plane after it agrees
        p = run(self._kind(), World(light='soft', own=[(57.5, 9.3), (-127.0, 16.2)]))
        self.assertEqual(([x for x in phases(p) if x.startswith('place_')], p.note['place_light'], p.note['place_turns']),
                         (['place_turn'], 'agree', 1))
        # a photo with a key behind the face plane and a finished head whose view is refused as back light
        p = run(self._kind(), World(light=(104.0, 5.4), own=[(77.0, 2.9), 'soft']))
        self.assertEqual(([x for x in phases(p) if x.startswith('place_')], p.note['place_light']), ([], 'agree'))

    def test_the_one_listed_place_of_the_kind_is_turned_half_round_once(self):
        # the photo fits no one key, the own view reads one, and the listing has this place alone
        p = run(self._kind(), World(light='nokey', own=[(-51.5, 3.06), 'nokey'], single=True))
        self.assertEqual([x for x in phases(p) if x.startswith('place_')], ['place_turn'])
        i = phases(p).index('place_turn')
        self.assertIn(f'cg.env.set_hdri(hdri_id="{PLACE}", rotation_deg=180.0)', p.cells[i])
        pol, w, last, said = O.ReactivePolicy(self._kind(), frozen=False), World(
            light='nokey', own=[(-51.5, 3.06), 'nokey'], single=True), None, []
        while True:
            turn = pol.next_turn(last)
            if turn is None or pol.pending == 'submit':
                break
            if pol.log[-1]['phase'] == 'place_turn':
                said.append(turn.split('\n')[0])
            last = w.answer(pol.cells[-1])
        pol.close({'ok': True, 'text': 'submit: exported'})
        self.assertEqual(said, [O.PLACE_SAY['only']])
        self.assertEqual((p.note['place_light'], p.note['place_turns'], p.note['place_tries']), ('agree', 1, 0))
        # it did not help: handed in as it is (the export leaves the build out), no second turn
        p = run(self._kind(), World(light='nokey', own=[(-51.5, 3.06), (120.0, 5.0)], single=True))
        self.assertEqual([x for x in phases(p) if x.startswith('place_')], ['place_turn'])
        self.assertEqual((p.note['place_light'], p.note['place_turns'], p.note['place_tries']), ('differ', 1, 0))
        # a photo with a key light and a view without one: nothing to turn towards, no move
        p = run(self._kind(), World(own=['soft'], single=True))
        self.assertEqual(([x for x in phases(p) if x.startswith('place_')], p.note['place_light']), ([], 'differ'))

    def test_another_place_of_the_kind_when_only_one_picture_has_a_key_light(self):
        p = run(self._kind(), World(own=['soft', 'soft', 'soft']))   # the photo has a key light, no place tried has
        self.assertEqual(phases(p).count('place_next'), O.PLACE_TRIES)
        self.assertNotIn('place_turn', phases(p))
        ids = [m for c in p.cells for m in re.findall(r'set_hdri\(hdri_id="([^"]+)"', c)]
        self.assertEqual(len(set(ids)), 1 + O.PLACE_TRIES)           # three different listed places
        self.assertFalse(set(ids) & {'place_00'})                    # each of the kind the photo shows
        self.assertEqual((p.note['place_light'], p.note['place_tries']), ('differ', 2))
        self.assertEqual(p.status, 'done')                           # handed in; the export leaves it out
        self.assertEqual(phases(p)[-1], 'last_look')
        # the second place has a key light on another side: turned once, then it agrees
        p = run(self._kind(), World(own=['soft', 140.0, -20.0]))
        i = phases(p).index('place_next')
        self.assertEqual(phases(p)[i + 1], 'place_turn')
        second = re.search(r'set_hdri\(hdri_id="([^"]+)"\)', p.cells[i]).group(1)
        self.assertIn(f'cg.env.set_hdri(hdri_id="{second}", rotation_deg=((l1["key_az_deg"] - lrn0["key_az_deg"]) '
                      '% 360.0))', p.cells[i + 1])
        self.assertEqual((p.note['place_light'], p.note['place_turns'], p.note['place_tries']), ('agree', 1, 1))

    def test_the_last_look_reads_the_places_light_again(self):
        # the finished head reads on another side than the start head did: one turn after the last look
        o = self._kind()
        w = World()
        pol = O.ReactivePolicy(o, frozen=False)
        last = None
        for _ in range(30):
            turn = pol.next_turn(last)
            if turn is None or pol.pending == 'submit':
                break
            w.own = [110.0] if pol.log[-1]['phase'] == 'last_look' else [-30.0]
            last = w.answer(pol.cells[-1])
        pol.close({'ok': True, 'text': 'submit: exported'})
        self.assertEqual(phases(pol)[-2:], ['last_look', 'place_turn'])
        self.assertIn('rotation_deg=((l1["key_az_deg"] - lrz["key_az_deg"]) % 360.0)', pol.cells[-1])
        self.assertEqual((pol.note['place_light'], pol.note['place_turns']), ('agree', 1))
        # a picture without a reading (no face found) is no disagreement: nothing is moved
        p = run(self._kind(), World(own=['none']))
        self.assertEqual((p.note['place_light'], p.note['place_turns'], p.note['place_tries']), ('unread', 0, 0))

    def test_a_side_only_light_reading_in_the_place_fit(self):
        """Round B: a reading of the side alone agrees with any reading not on the opposite side, and with a soft
        one; on opposite sides the place is turned, with 45 to the side read in place of the missing azimuth."""
        A = O.light_agree
        for a, b, want in ((('side', 'left'), ('side', 'left'), True), (('side', 'left'), ('side', 'right'), False),
                           (('side', 'left'), ('key', 60.0), True), (('side', 'left'), ('key', -60.0), False),
                           (('side', 'right'), ('key', -16.0), True), (('side', 'left'), ('key', -14.0), True),
                           (('side', 'left'), ('soft', None), True), (('soft', None), ('side', 'right'), True),
                           (('key', 20.0), ('soft', None), False), (('soft', None), ('soft', None), True),
                           (('side', 'left'), None, None)):
            self.assertIs(A(a, b), want, (a, b))
            self.assertIs(A(b, a), want, (b, a))
        S = O.light_state
        row = 'light r3: key_az_deg={} key_el_deg=None key_fill_ratio={} fit_r2=0.4 key_side={}\n'
        self.assertEqual(S(row.format(-32.0, 4.4, 'right'), 'lrh'), ('key', -32.0, 4.4))
        self.assertEqual(S(row.format(None, None, 'left'), 'lrh'), ('side', 'left'))
        self.assertEqual(S(row.format(None, None, 'right'), 'lrh'), ('side', 'right'))
        self.assertIsNone(S(row.format(None, None, 'front'), 'lrh'))                # no such answer: no reading
        self.assertEqual(S('light r3: key_az_deg=12.5 key_el_deg=None key_fill_ratio=4.4 fit_r2=0.81\n', 'lrh'),
                         ('key', 12.5, 4.4))                                        # a row from before Round B
        self.assertEqual([O.light_side(x) for x in (('key', 15.0), ('key', -15.0), ('key', 14.9), ('soft', None))],
                         ['left', 'right', None, None])
        # the photo's key is on the subject's right (-32); the place reads left alone: turned once
        p = run(self._kind(), World(own=['left', -30.0]))
        i = phases(p).index('shot')
        self.assertEqual(phases(p)[i + 1], 'place_turn')
        self.assertIn('rotation_deg=((l1["key_az_deg"] - 45.0) % 360.0))', p.cells[i + 1])
        self.assertEqual((p.note['place_light'], p.note['place_turns'], p.note['place_tries']), ('agree', 1, 0))
        # the photo reads left alone; the place has a key on the right, then reads left alone
        p = run(self._kind(), World(light='left', own=[-60.0, 'left']))
        i = phases(p).index('shot')
        self.assertIn('rotation_deg=((45.0 - lrh["key_az_deg"]) % 360.0))', p.cells[i + 1])
        self.assertEqual((p.note['place_light'], p.note['place_turns'], p.note['place_tries']), ('agree', 1, 0))
        # both read a side alone, opposite; after the turn still opposite: another place, said as a turn
        p = run(self._kind(), World(light='left', own=['right', 'right', 'left']))
        i = phases(p).index('shot')
        self.assertEqual(phases(p)[i + 1:i + 3], ['place_turn', 'place_next'])
        self.assertIn('rotation_deg=((45.0 - -45.0) % 360.0))', p.cells[i + 1])
        self.assertEqual((p.note['place_light'], p.note['place_turns'], p.note['place_tries']), ('agree', 1, 1))
        # no move: the same side, a soft place under a side-only photo, a side-only place under a soft photo
        for w in (World(own=['right']), World(light='left', own=['soft']), World(light=False, own=['right']),
                  World(light='right', own=[-70.0]), World(light='left', own=[5.0])):
            p = run(self._kind(), w)
            self.assertEqual((p.note['place_light'], p.note['place_turns'], p.note['place_tries']), ('agree', 0, 0))
            self.assertEqual(p.status, 'done')

    def test_a_place_by_its_kind_and_a_word(self):
        p = run(entry(place='words', place_query='park nature path'), World())
        self.assertIn('h = cg.find(kind="hdri", query="park nature path")', cell(p, 'look'))
        self.assertIn(f'cg.env.set_hdri(hdri_id="{PLACE}", rotation_deg=57.2, strength=1.17)', cell(p, 'shot'))
        p = run(entry(place='words', place_query='park nature'), World())           # a cue that lists more than one
        self.assertEqual((p.status, p.why), ('oracle_failed', 'find listed no place'))

    def test_no_row_on_the_main_photo_measures_the_second(self):
        w = World(shape={'ref1': NO_ROW, 'ref2': SHAPE.format(ref='ref2')})
        p = run(entry(shape_ref='ref2'), w)
        self.assertEqual(phases(p)[4:8], ['face_measure', 'face_measure2', 'face_seen', 'face_edit'])
        m2 = cell(p, 'face_measure2')
        self.assertIn('rg = cg.render(views=["match:ref2"], tier="P2")', m2)
        self.assertIn('s2 = cg.measure.compare_shape(refs=["ref2"], renders=rg)', m2)
        self.assertIn('s2["upper_lip_height"]["target_mm"]', cell(p, 'face_edit'))
        self.assertNotIn('s["', cell(p, 'face_edit'))
        self.assertEqual(p.note['shape'], 'ref2')

    def test_the_face_edits_come_from_the_read_out(self):
        """Round B (face: readout): each control the photo's face points give is set once from its printed row;
        no fitted value (the truth's face rows) is written anywhere."""
        p = run(entry(face='readout'), World())
        i = phases(p).index('face_read')
        self.assertEqual(phases(p)[i:i + 3], ['face_read', 'face_set', 'face_measure'])
        self.assertIn('cg.measure.face_points(image="ref1")', p.cells[i])
        for c in ('midcheek_width', 'chin_height', 'nose_width'):
            self.assertIn(f'cg.face.adjust_{c}(delta_mm=fp["{c}"]["edit_mm"])', cell(p, 'face_set'))
        self.assertEqual(cell(p, 'face_set').count('cg.face.adjust_'), 3)
        self.assertNotIn('face_seen', phases(p))
        every = '\n'.join(p.cells)
        for hidden in ('-4.38', '-1.71', '0.65', 'adjust_jaw_width'):
            self.assertNotIn(hidden, every)
        self.assertEqual((p.note['readout'], p.note['readout_rows'], p.status), ('ref1', 3, 'done'))
        self.assertAlmostEqual(p.sums['nose_width'], 0.42)
        # the pair table's rows over the gate still step the controls the read-out gave no row for, and only those
        self.assertIn('cg.face.adjust_upper_lip_height(', cell(p, 'face_edit'))
        self.assertIn('cg.face.adjust_lower_lip_height(', cell(p, 'face_edit'))
        q = run(entry(face='readout'), World(read=READ + '\nupper_lip_height: 1.2 0.65\nlower_lip_height: 1.4 0.68'))
        self.assertEqual(cell(q, 'face_set').count('cg.face.adjust_'), 5)
        self.assertNotIn('cg.face.adjust_', cell(q, 'face_edit'))
        self.assertEqual((q.note['face_over'][0], q.status), (0, 'done'))
        # the main photo is refused: once on the second photo at rest; with neither, no control is edited
        p = run(entry(face='readout', face_refs=['ref2', 'ref3']), World(points=('ref2', 'ref3')))
        i = phases(p).index('face_read')
        self.assertEqual(phases(p)[i:i + 3], ['face_read', 'face_read2', 'face_set'])
        self.assertIn('cg.measure.face_points(image="ref2")', p.cells[i + 1])
        self.assertIn('cg.face.adjust_chin_height(delta_mm=fp2["chin_height"]["edit_mm"])', cell(p, 'face_set'))
        self.assertEqual(p.note['readout'], 'ref2')
        p = run(entry(face='readout', face_refs=['ref2', 'ref3']), World(points=('ref3',)))   # each later photo in turn
        i = phases(p).index('face_read')
        self.assertEqual(phases(p)[i:i + 4], ['face_read', 'face_read2', 'face_read2', 'face_set'])
        self.assertIn('cg.face.adjust_chin_height(delta_mm=fp3["chin_height"]["edit_mm"])', cell(p, 'face_set'))
        self.assertEqual(p.note['readout'], 'ref3')
        p = run(entry(face='readout', face_refs=['ref2']), World(points=()))
        self.assertEqual((phases(p).count('face_read2'), p.note['readout'], p.status), (1, 'none', 'done'))
        for bad in (dict(face_refs=['ref2']), dict(face='readout', face_refs=['ref1']),
                    dict(face='readout', face_refs=['ref2', 'ref2'])):
            with self.assertRaises(ValueError):
                O.check_reactive(entry(**bad))
        p = run(entry(face='readout'), World(points=()))
        self.assertNotIn('face_set', phases(p))
        self.assertNotIn('face_seen', phases(p))
        self.assertNotIn('-4.38', '\n'.join(p.cells))
        self.assertEqual((p.note['readout'], p.note['readout_rows'], p.status), ('none', 0, 'done'))
        self.assertEqual(O.readout_rows(READ.format(ref='ref1')),
                         {'midcheek_width': 1.9, 'chin_height': -3.1, 'nose_width': 0.42})
        self.assertEqual(O.readout_rows(SHAPE.format(ref='ref1')), {})              # the shape table is not one
        self.assertEqual(O.readout_rows('not_measured fp\n' + NOT_FRONT.format('ref1')), {})
        with self.assertRaises(ValueError):
            O.check_reactive(entry(face='fitted'))

    def test_a_planted_face_fault_with_the_read_out(self):
        f = [{'stage': 'face', 'kind': 'feature', 'call': 'face.adjust_nose_width', 'add_mm': 7.0,
              'say': 'The nose is too wide.'}]
        p = run(entry(face='readout', faults=f), World())
        self.assertEqual(cell(p, 'face_seen').strip().split('\n')[-1].strip(), 'cg.face.adjust_nose_width(delta_mm=7.0)')
        self.assertIn('cg.face.adjust_nose_width(delta_mm=-7.0)', cell(p, 'fault_fix'))
        self.assertEqual(p.status, 'done')

    def test_a_refused_main_photo_without_a_second_makes_no_measured_edit(self):
        for shape in ({'ref1': NO_ROW}, {'ref1': TURNED}):
            p = run(entry(), World(shape=shape))
            self.assertNotIn('face_measure2', phases(p))
            seen, edit = cell(p, 'face_seen'), cell(p, 'face_edit')
            for f in O.FACE_MEASURED:
                self.assertNotIn(f'adjust_{f}(', seen + edit)
            self.assertIn('adjust_jaw_width', seen)
            self.assertEqual(sorted(p.note['face_unmeasured']), sorted(O.FACE_MEASURED))
            self.assertEqual((p.note['shape'], p.status), ('none', 'done'))
            self.assertEqual(sum('compare_shape' in c for c in p.cells), 1)       # not asked again

    def test_the_main_photos_expression_is_set_last_under_its_own_camera(self):
        o = entry()
        o['truth'].update(expr=[['expr.set', {'name': 'smile', 'intensity': 0.6}]], expr_view=['ref1', 'far'])
        p = run(o, World(shape={'ref1': NO_ROW}))
        self.assertEqual(phases(p)[-2:], ['expr', 'last_look'])      # then its own view, with the expression on
        self.assertEqual(cell(p, 'expr').split('\n')[:2],
                         ['cg.expr.set(name="smile", intensity=0.6)', 'rx = cg.render(views=["match:ref1"], tier="P1")'])
        o['truth']['expr_view'] = ['ref1', 'face']
        with self.assertRaises(ValueError):
            O.check_reactive(o)

    def test_a_later_photos_expression_is_set_back_before_the_last_look(self):
        """rb.2 (coordinator): the head handed in looks as the main photo does."""
        o = entry(expr_reset=True)
        o['truth'].update(expr=[['expr.set', {'name': 'smile', 'intensity': 0.6}]], expr_view=['ref2', 'close'])
        pol, w, last, said = O.ReactivePolicy(o, frozen=False), World(), None, None
        for _ in range(30):
            turn = pol.next_turn(last)
            if turn is None or pol.pending == 'submit':
                break
            if pol.log[-1]['phase'] == 'last_look':
                said = turn.split('\n')[0]
            last = w.answer(pol.cells[-1])
        pol.close({'ok': True, 'text': 'submit: exported'})
        self.assertEqual(said, O.EXPR_REST_SAY)
        self.assertEqual(phases(pol)[-2:], ['expr', 'last_look'])
        self.assertEqual(cell(pol, 'expr').split('\n')[:2],
                         ['cg.expr.set(name="smile", intensity=0.6)', 'rx = cg.render(views=["match:ref2"], tier="P1")'])
        self.assertEqual(cell(pol, 'last_look').split('\n')[:2],
                         ['cg.expr.reset()', 'rz = cg.render(views=["front"], tier="P1")'])
        self.assertIs(pol.note.get('expr_reset'), True)
        o = entry()                                                  # the main photo shows it: it stays on
        o['truth'].update(expr=[['expr.set', {'name': 'smile', 'intensity': 0.6}]], expr_view=['ref1', 'close'])
        p = run(o, World())
        self.assertNotIn('expr.reset', cell(p, 'last_look'))
        self.assertNotIn('expr_reset', p.note)
        for bad in (False, 'yes'):
            with self.assertRaises(ValueError):
                O.ReactivePolicy(entry(expr_reset=bad), frozen=False)

    def test_the_close_expression_picture_sets_back_the_framing_the_model_knows(self):
        o = entry()
        o['truth'].update(expr=[['expr.set', {'name': 'smile', 'intensity': 0.6}]])
        last = cell(run(o, World()), 'expr').split('\n')
        self.assertEqual(last[1], 'cg.camera.set_framing(face_frac=0.6)')
        self.assertEqual(last[3], 'cg.camera.set_framing(face_frac=0.52)')         # the notes gave it
        o = entry(unknown=['framing'])
        o['truth'].update(expr=[['expr.set', {'name': 'smile', 'intensity': 0.6}]])
        last = cell(run(o, World()), 'expr')
        self.assertIn('cg.camera.set_framing(face_frac=min(0.7, max(0.15, p1["face_frac"])))', last.split('\n')[3])
        self.assertNotIn('0.52', last)                                             # never the hidden number
        last = cell(run(o, World(framing=None)), 'expr')                           # nothing read: no close-up
        self.assertNotIn('set_framing', last)
        self.assertIn('rx = cg.render(views=["front"], tier="P1")', last)

    def test_a_dial_pose_of_the_main_photo_is_set_with_its_own_call(self):
        o = entry()
        o['truth'].update(expr=[['expr.open_jaw', {'mm': 12.0}]], expr_view=['ref1', 'close'])
        p = run(o, World(shape={'ref1': NO_ROW}))
        self.assertEqual(cell(p, 'expr').split('\n')[:2],
                         ['cg.expr.open_jaw(mm=12.0)', 'rx = cg.render(views=["match:ref1"], tier="P1")'])
        for bad in ([['expr.open_jaw', {'mm': 12.0}], ['expr.open_jaw', {'mm': 8.0}]],      # a call twice
                    [['expr.blink', {'amount': True}]], [['expr.set_gaze', {'yaw_deg': 5.0}]],
                    [['expr.reset', {}]], [['expr.set', {'name': 'smile', 'intensity': 0.0}]]):
            o['truth']['expr'] = bad
            with self.assertRaises(ValueError):
                O.check_reactive(o)


class PoseDraw(unittest.TestCase):
    """runner/r3a_round_a.py: a photo shows only a pose that can be seen in it."""

    @classmethod
    def setUpClass(cls):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(T.HERE))))
        sys.path.insert(0, os.path.join(root, 'runner'))
        import r3a_round_a
        cls.RA = r3a_round_a

    def test_the_main_photo_shows_only_the_ruled_poses(self):
        RA = self.RA
        for frac in (0.20, 0.21, 0.25, 0.30, 0.36, 0.45, 0.62):
            for yaw in (0.0, 20.0, 33.0, 39.0):
                got = dict(RA.options(frac, yaw, main=True))
                self.assertFalse(set(got) & {'angry', 'sad', 'frown', 'squint', 'pucker', 'blink'}, (frac, yaw))
                self.assertTrue(all(k >= 0.6 for k in got.get('smirk', [])))
                for n, vals in got.items():
                    self.assertTrue(all(RA.seen(n, v, frac, yaw) >= RA.SEEN_FROM for v in vals), (n, frac, yaw))
                if frac < 0.22:
                    self.assertLessEqual(set(got), {'smile_teeth', 'laugh', 'surprise', 'jaw'})
                    self.assertTrue(all(v >= (12.0 if n == 'jaw' else 0.6) for n, vals in got.items() for v in vals))
        self.assertEqual(RA.options(0.19, 0.0, main=True), [])                  # under the smallest measured share
        self.assertEqual(dict(RA.options(0.60, 0.0, main=True))['smile'][0], 0.3)

    def test_a_pose_is_a_call_the_record_takes(self):
        RA = self.RA
        self.assertEqual(RA._pose('smile', 0.5), [('expr.set', {'name': 'smile', 'intensity': 0.5})])
        self.assertEqual(RA._pose('jaw', 12.0), ('jaw_12mm', [('expr.open_jaw', {'mm': 12.0})]))
        self.assertEqual(RA.calls_of(RA._pose('blink', 1.0)), [('expr.blink', {'amount': 1.0})])
        shot = {'ref': 'ref1', 'expression': 'neutral', 'pilot_name': 's1_front_neutral_soft'}
        for name, v in (('jaw', 8.0), ('blink', 0.5), ('laugh', 0.9)):
            pose = RA._pose(name, v)
            label, calls = (pose[0], pose[1]) if isinstance(pose, tuple) else (None, pose)
            got = RA.X.pose_shot(shot, calls, label)
            self.assertEqual([c[0] for c in got['expr']['calls']], [c[0] for c in calls])
            self.assertNotEqual(got['expression'], 'neutral')

    def test_at_least_half_of_the_posed_main_photos_smile(self):
        RA = self.RA
        import r3a_target as T
        got, seed = {}, 20261124
        for k in range(51100, 52300):
            pid = f'dev{k}'
            cam = T.round_a_main(seed, pid)
            opts = RA.options(cam['camera.set_framing']['face_frac'], cam['camera.set_view']['yaw_deg'], True)
            if opts:
                name = RA._pick(T.unit(seed, pid, RA.CTR['main_name']), opts, RA.MAIN_WEIGHT)[0]
                got[name] = got.get(name, 0) + 1
        n = sum(got.values())
        self.assertGreaterEqual((got['smile'] + got['smile_teeth']) / n, 0.5, got)
        self.assertEqual(set(got), set(RA.MAIN_WEIGHT), got)             # every ruled pose is drawn
        self.assertAlmostEqual(sum(RA.MAIN_WEIGHT.values()), 1.0)

    def test_the_deep_tone_class_is_never_darker_and_is_lifted_in_the_studio_and_at_night(self):
        """Ruling (c), 25 Nov: every Round A person but the two blocks drawn before it (the sheets, the rehearsal)."""
        import r3a_target as T
        L = T.round_a_lift
        self.assertEqual((T.ROUND_A_LIFT_DRAWN_BEFORE, T.ROUND_A_LIFT_TONE, T.ROUND_A_DEEP_LIFT),
                         (((50000, 50029), (50200, 50299)), 'T4_deep', {'studio': 0.6, 'night': 0.1}))
        for pid, lifted in (('dev50000', False), ('dev50029', False), ('dev50030', True), ('dev50100', True),
                            ('dev50159', True), ('dev50199', True), ('dev50200', False), ('dev50299', False),
                            ('dev50300', True), ('dev50400', True), ('dev50800', True), ('dev51100', True),
                            ('dev54699', True), ('dev49999', False)):
            self.assertEqual(L(pid, -0.3, 'T4_deep', 'studio'), 0.6 if lifted else -0.3, pid)
        self.assertIn(T.ROUND_A_LIFT_TONE, T.TONES)
        for ev, cls, want in ((-0.5, 'home', 0.0), (-0.3, 'studio', 0.6), (0.0, 'studio', 0.6), (0.4, 'studio', 0.6),
                              (0.9, 'studio', 0.9), (-0.4, 'night', 0.1), (0.0, 'night', 0.1), (0.3, 'night', 0.3),
                              (0.0, 'office', 0.0), (0.7, 'park_nature', 0.7)):
            self.assertEqual(L('dev50300', ev, 'T4_deep', cls), want, (ev, cls))
            self.assertEqual(L('dev50299', ev, 'T4_deep', cls), ev)          # drawn before the rule
            self.assertEqual(L('dev40001', ev, 'T4_deep', cls), ev)          # not a Round A person
            for tone in ('T1_light', 'T2_medium', 'T3_tan', None):
                self.assertEqual(L('dev50300', ev, tone, cls), ev, (tone, ev, cls))
        import inspect
        self.assertIn('ev = round_a_lift(pid, ev, tone, cls)', inspect.getsource(T.env_spec))
        self.assertIn("env_spec(seed, pid, tone=next(kw['tone']", inspect.getsource(T))
        path = os.path.join(os.environ.get('R2_TEST_TMP') or '.', 'ev_lift_test.json')
        with open(path, 'w') as f:
            json.dump({'dev50301': 0.2}, f)
        old = os.environ.get(T.EV_ZERO_ENV)
        os.environ[T.EV_ZERO_ENV] = path
        try:
            T._EV_ZERO.clear()
            self.assertEqual(L('dev50301', 0.2, 'T4_deep', 'studio'), 0.2)   # the fix file's offset stands
            self.assertEqual(L('dev50302', 0.2, 'T4_deep', 'studio'), 0.6)
        finally:
            if old is None:
                del os.environ[T.EV_ZERO_ENV]
            else:
                os.environ[T.EV_ZERO_ENV] = old
            T._EV_ZERO.clear()
            os.remove(path)

    def test_the_exposure_offset_never_hides_the_face(self):
        import r3a_target as T
        seed, evs = 20261124, []
        for k in range(51100, 52300):
            evs.append(T.round_a_ev(seed, f'dev{k}'))
        self.assertEqual(min(evs), -0.5)                                 # darker to -0.5 EV only
        self.assertEqual(max(evs), 1.0)
        self.assertAlmostEqual(sum(1 for e in evs if e) / len(evs), 0.35, delta=0.04)
        dark = {'source': 'rig', 'calls': [{'tool': 'env.world_grey', 'args': {'level': 0.18}}]}
        grey = {'source': 'rig', 'calls': [{'tool': 'env.world_grey', 'args': {'level': 0.35}}]}
        self.assertTrue(T.dark_studio(dark))
        self.assertFalse(T.dark_studio(grey))
        self.assertFalse(T.dark_studio({'source': 'hdri', 'calls': []}))
        pid = next(f'dev{k}' for k, e in zip(range(51100, 52300), evs) if e < 0)
        path = os.path.join(os.environ.get('R2_TEST_TMP') or '.', 'ev_zero_test.json')
        with open(path, 'w') as f:
            json.dump([pid], f)
        old = os.environ.get(T.EV_ZERO_ENV)
        os.environ[T.EV_ZERO_ENV] = path
        try:
            self.assertEqual(T.round_a_ev(seed, pid), 0.0)               # a redrawn person is metered
            self.assertEqual(T.round_a_ev(seed, 'dev51100'), evs[0])     # nobody else moves
            with open(path, 'w') as f:
                json.dump({pid: 0.8}, f)                                 # a face under the floor is lifted
            T._EV_ZERO.clear()
            self.assertEqual(T.round_a_ev(seed, pid), 0.8)
            with open(path, 'w') as f:
                json.dump({pid: 3.0}, f)
            T._EV_ZERO.clear()
            self.assertRaises(T.TargetError, T.round_a_ev, seed, pid)
        finally:
            if old is None:
                del os.environ[T.EV_ZERO_ENV]
            else:
                os.environ[T.EV_ZERO_ENV] = old
            os.remove(path)
            T._EV_ZERO.clear()


class Notes(unittest.TestCase):
    cam = [(n, kw) for n, kw in CAMERA]
    env = [(n, kw) for n, kw in ENV]

    def test_every_combination_states_what_it_must(self):
        for i in range(400):
            rng = random.Random(i)
            place = rng.choice(('given', 'words', 'kind'))
            unknown = tuple(u for u in N.UNKNOWN if rng.random() < 0.4)
            cue = 'path' if place == 'words' else None
            text = N.notes(self.cam, self.env, 'park nature', random.Random(i), place, unknown, cue)
            self.assertEqual(N.problems(text, self.cam, self.env, place, unknown, cue), [], text)
            self.assertEqual(PLACE in text, place == 'given', text)
            self.assertEqual('85' in re.findall(r'\d+', text), 'lens' not in unknown, text)
            self.assertEqual('104.2' in text, 'light' not in unknown, text)
            self.assertEqual('0.52' in text, 'framing' not in unknown, text)
            self.assertEqual('4.5' in re.findall(r'(?<![\d.])\d+\.\d+', text), 'pitch' not in unknown, text)
            self.assertEqual(text.count('not noted'), len(unknown) + (place == 'kind'), text)

    def test_a_note_that_hides_too_little_or_too_much_is_a_problem(self):
        text = N.notes(self.cam, self.env, 'park nature', random.Random(1), 'given')
        self.assertTrue(N.problems(text, self.cam, self.env, 'kind'))
        self.assertTrue(N.problems(text, self.cam, self.env, 'given', ('lens',)))
        text = N.notes(self.cam, self.env, 'park nature', random.Random(1), 'kind', ('light',))
        self.assertTrue(N.problems(text, self.cam, self.env, 'given'))
        with self.assertRaises(ValueError):
            N.notes(self.cam, self.env, 'park nature', random.Random(1), 'given', ('place',))


class Cells(unittest.TestCase):
    def test_a_guarded_measure_prints_its_reason_only_when_asked(self):
        call = O.Call('measure.light', {'image': 'ref1'}, assign='l1')
        self.assertEqual(C.Try(call).code().split('\n')[3:], ['except cg.ChargenError:', '    l1 = None',
                                                             "    print('not_measured', 'l1')"])
        self.assertEqual(C.Try(call, why=True).code().split('\n')[3:],
                         ['except cg.ChargenError as e:', '    l1 = None', "    print('not_measured', 'l1')",
                          '    print(e)'])
        self.assertEqual(O.not_measured("not_measured l1\nlight: too even\n"), ('l1',))

    def test_the_pose_reading(self):
        t = 'camera_pose ref1: yaw_deg=12.3 pitch_deg=None roll_deg=-2.8 face_frac=0.41 face_y=0.37 offset_x=-0.12'
        self.assertEqual(O.pose_reading(t), {'yaw_deg': 12.3, 'pitch_deg': None, 'roll_deg': -2.8, 'face_frac': 0.41,
                                             'face_y': 0.37, 'offset_x': -0.12})
        self.assertEqual(O.pose_reading('nothing'), {})


class LookUp(unittest.TestCase):
    """The server's side: the paged place listing, the several-word place query, the colour compare's refusal."""

    @classmethod
    def setUpClass(cls):
        import importlib
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(T.HERE))))
        for p in (os.path.join(root, 'design', 'primitives'), os.path.join(root, 'design', 'primitives', 'proto')):
            if p not in sys.path:
                sys.path.insert(0, p)
        cls.S = importlib.import_module('server')
        spec = importlib.util.spec_from_file_location('ra_env', os.path.join(root, 'scene_server', 'prim', 'env.py'))
        try:
            cls.PE = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.PE)
        except Exception:                                    # noqa: BLE001  (its imports need the server tree)
            cls.PE = None

    def test_a_long_place_listing_comes_in_pages(self):
        S = self.S
        rows = [[f'p{i:02d}', 'park_nature HDRI (env.set_hdri)'] for i in range(19)]
        got, more = S.find_page(rows, 'hdri', 'park nature', 1)
        self.assertEqual([r[0] for r in got], [f'p{i:02d}' for i in range(8)])
        self.assertEqual(more, [['...', '11 more; the next ones: cg.find(kind="hdri", query="park nature", page=2)']])
        self.assertTrue(O._MORE_RE.search('...: ' + more[0][1]))
        got, more = S.find_page(rows, 'hdri', 'park nature', 3)
        self.assertEqual(([r[0] for r in got], more), (['p16', 'p17', 'p18'], []))
        self.assertEqual(S.find_page(rows[:8], 'hdri', 'x', 1), (rows[:8], []))          # eight rows: as before
        for bad in (0, 4, True, '2', 1.0):
            with self.assertRaises(S.Refused):
                S.find_page(rows, 'hdri', 'park nature', bad)
        self.assertEqual(S.find_page(rows, 'skin', 'q', 1), (rows, []))                  # other kinds: one page
        with self.assertRaises(S.Refused):
            S.find_page(rows, 'skin', 'q', 2)

    def test_a_kind_and_a_word_find_one_place(self):
        if self.PE is None:
            self.skipTest('scene_server/prim/env.py does not import here')

        class Mfst:
            rows = {'forest_path_02': {'class': 'park_nature'}, 'place_179': {'class': 'park_nature'},
                    'city_path': {'class': 'night'}, 'place_386': {'class': 'park_nature'},
                    'nature_studio': {'class': 'studio'}}
            ids = sorted(rows)
        f = lambda q: [r[0] for r in self.PE.find_hdri(Mfst, q)]                          # noqa: E731
        # this copy names places place_N: a word of the name is 'place' or the number
        self.assertEqual(f('park nature path'), ['forest_path_02'])
        self.assertEqual(f('park nature forest'), ['forest_path_02'])
        self.assertEqual(f('park nature place'), ['place_179', 'place_386'])            # a word in two names: both
        self.assertEqual(f('park nature 179'), ['place_179'])
        self.assertEqual(f('night path'), ['city_path'])
        self.assertEqual(f('park nature lake'), [])                                      # still nothing: no guess
        # a query that matched before lists what it listed before (the id first, then the class)
        self.assertEqual(f('park'), ['forest_path_02', 'place_179', 'place_386'])       # no name holds 'park'
        self.assertEqual(f('nature'), ['nature_studio', 'forest_path_02', 'place_179', 'place_386'])
        self.assertEqual(f('park nature'), ['forest_path_02', 'place_179', 'place_386'])

    def test_no_colour_compare_on_a_photo_without_light_notes(self):
        S = self.S

        class Stub:
            images = {'ref1': {'kind': 'reference', 'light_noted': False}, 'ref2': {'kind': 'reference'},
                      'r1': {'kind': 'render'}}
        with self.assertRaises(S.Refused) as e:
            S.Server._measure_kinds(Stub(), 'measure.compare_colour', {'ref': 'ref1', 'render': 'r1'})
        self.assertIn(O.LIGHT_NOT_NOTED, str(e.exception))
        self.assertIn('ref1', str(e.exception))
        S.Server._measure_kinds(Stub(), 'measure.compare_colour', {'ref': 'ref2', 'render': 'r1'})


class ShapeFit(unittest.TestCase):
    """fit.1 (the fitter round): face: fit builds."""

    def test_the_fit_sets_the_shape_and_half_the_read_outs_gap(self):
        o = entry(face='fit', face_refs=['ref2'], face_fit={'rest': ['ref2'], 'exclude': ['ref1:mouth']})
        p = run(o, World(posed=('ref1',)))
        self.assertEqual((p.status, p.submit_ok), ('done', True))
        ph = phases(p)
        i = ph.index('face_fit')
        self.assertEqual(ph[i:i + 4], ['face_fit', 'face_set', 'face_read', 'face_edit'])
        self.assertNotIn('face_measure', ph)
        # fit.3: the photos only; the tool reads each photo's expression (the entry's face_fit is not sent)
        self.assertIn('f = cg.measure.face_fit(images=["ref1", "ref2"])\n', cell(p, 'face_fit'))
        self.assertNotIn('rest=', cell(p, 'face_fit'))
        self.assertNotIn('exclude=', cell(p, 'face_fit'))
        self.assertEqual(cell(p, 'face_set'), 'cg.face.set_shape(weights=f["shape"]["weights"])')
        ed = cell(p, 'face_edit')
        self.assertIn('cg.face.adjust_nose_width(delta_mm=(0.5 * (fp["nose_width"]["edit_mm"] - '
                      'f["nose_width"]["fit_mm"])))', ed)
        self.assertEqual(ed.count('cg.face.adjust_'), 3)
        self.assertNotIn('-4.38', '\n'.join(p.cells))                  # no truth value is written
        self.assertEqual(p.note['shape_fit'], {'fitted': True, 'photos': 2, 'dropped': [], 'rest': 1, 'excluded': 1})

    def test_a_turned_photo_is_dropped_as_the_refusal_says(self):
        o = entry(face='fit', face_refs=['ref2', 'ref3'], face_fit={'rest': ['ref1', 'ref2'], 'exclude': ['ref2:mouth']})
        p = run(o, World(turned=('ref2',)))
        fits = [c for c, s in zip(p.cells, p.log) if s['phase'] == 'face_fit']
        self.assertEqual(len(fits), 2)
        self.assertIn('images=["ref1", "ref3"])', fits[1])
        self.assertEqual((p.note['shape_fit']['dropped'], p.status), (['ref2'], 'done'))

    def test_a_photo_with_no_face_found_is_dropped_too(self):
        o = entry(face='fit', face_refs=['ref2'], face_fit={'rest': ['ref2'], 'exclude': ['ref1:mouth']})
        w = World()
        orig = w.answer

        def answer(code):
            if 'measure.face_fit' in code and '"ref2"' in code:
                w.cells.append(code)
                return {'ok': True, 'text': 'not_measured f\nface_fit: no face was found reliably in ref2; fit on photos '
                                            'that show the face\n[cell 5 ok]'}
            return orig(code)
        w.answer = answer
        p = run(o, w)
        fits = [c for c, s in zip(p.cells, p.log) if s['phase'] == 'face_fit']
        self.assertEqual(len(fits), 2)
        self.assertIn('images=["ref1"])', fits[1])
        self.assertEqual((p.note['shape_fit']['dropped'], p.note['shape_fit']['fitted']), (['ref2'], True))

    def test_a_later_photo_printed_far_off_is_left_out_once(self):
        o = entry(face='fit', face_refs=['ref2', 'ref3'], face_fit={'rest': ['ref1', 'ref2', 'ref3'], 'exclude': []})
        p = run(o, World(fit_pct={'ref3': 6.5, 'ref1': 5.0}))
        fits = [c for c, s in zip(p.cells, p.log) if s['phase'] == 'face_fit']
        self.assertEqual(len(fits), 2)                                  # the main photo always stays
        self.assertIn('images=["ref1", "ref2"]', fits[1])
        self.assertEqual(p.note['shape_fit']['dropped'], ['ref3'])

    def test_no_fit_falls_back_to_the_read_out(self):
        o = entry(face='fit', face_fit={'rest': ['ref1'], 'exclude': []})
        p = run(o, World(turned=('ref1',)))
        self.assertNotIn('face_set', phases(p))
        self.assertIn('cg.face.adjust_nose_width(delta_mm=fp["nose_width"]["edit_mm"])', cell(p, 'face_edit'))
        self.assertEqual((p.note['shape_fit']['fitted'], p.status), (False, 'done'))

    def test_the_entry_is_checked(self):
        for bad in (dict(face='readout', face_fit={'rest': [], 'exclude': []}),
                    dict(face='fit', face_fit={'rest': ['ref2'], 'exclude': []}),
                    dict(face='fit', face_fit={'rest': [], 'exclude': ['mouth']}),
                    dict(face='fit', face_fit={'rest': []})):
            with self.assertRaises(ValueError):
                O.check_reactive(entry(**bad))
        O.check_reactive(entry(face='fit', face_refs=['ref2'], face_fit={'rest': ['ref2'], 'exclude': ['ref1:mouth']}))

    def test_the_read_lines_count_as_the_note(self):
        o = entry(face='fit', face_refs=['ref2', 'ref3'], face_fit={'rest': ['ref1', 'ref2', 'ref3'], 'exclude': []})
        p = run(o, World(posed=('ref2', 'ref3')))
        self.assertEqual(p.note['shape_fit'], {'fitted': True, 'photos': 3, 'dropped': [], 'rest': 1, 'excluded': 2})
        t = ('ref1: at rest, held at rest\nref2: shows an expression (a smile, parted lips; fitted as laugh), mouth left '
             'out; the call said otherwise (rest / exclude): the photo\'s own read is used\nref3: shows an expression '
             '(lowered lids), mouth used, expression fitted')
        self.assertEqual(O._FIT_READ_RE.findall(t), [('ref1', 'at rest', 'held at rest'),
                                                      ('ref2', 'shows an expression', 'mouth left out'),
                                                      ('ref3', 'shows an expression', 'mouth used')])


class Fv2(unittest.TestCase):
    """fit.3: the hair styles listed before one is named; a build noted as a real upload."""

    def test_the_hair_styles_are_listed_in_the_opening_look(self):
        p = run(entry(hair_query='wavy medium'), World())
        look = cell(p, 'look')
        self.assertIn('hs = cg.find(kind="hair_style", query="wavy medium")', look)
        i = phases(p).index('looks')
        self.assertLess(phases(p).index('look'), i)
        self.assertIn('cg.hair.grow_style(style="mid_wavy")', p.cells[i])
        p = run(entry(), World())                                   # no query in the entry: no look-up
        self.assertNotIn('hair_style', cell(p, 'look'))

    def test_the_entry_keys_are_checked(self):
        for bad in (dict(hair_query=''), dict(hair_query=3), dict(hair_query='a\nb'),
                    dict(hair_query='wavy medium', looks=[l for l in LOOKS if l[0] != 'hair.grow_style']),
                    dict(upload=True), dict(upload=True, unknown=['light']), dict(upload=False)):
            with self.assertRaises(ValueError):
                O.check_reactive(entry(**bad))
        O.check_reactive(entry(upload=True, unknown=['framing', 'lens', 'light', 'pitch'], place='kind',
                               place_query='park nature', place_kind=KIND, place_seed=3, hair_query='wavy medium'))

    def test_an_upload_build_asks_no_colour_compare_and_hands_in(self):
        o = entry(upload=True, unknown=['framing', 'lens', 'light', 'pitch'], place='kind', place_query='park nature',
                  place_kind=KIND, place_seed=3, hair_query='wavy medium', face='fit', face_refs=['ref2'],
                  face_fit={'rest': ['ref2'], 'exclude': ['ref1:mouth']})
        p = run(o, World(no_light=True, posed=('ref1',)))
        self.assertEqual((p.status, p.submit_ok), ('done', True))
        self.assertFalse([c for c in p.cells if 'compare_colour' in c])
        self.assertIn('cg.find(kind="hdri", query="park nature")', cell(p, 'look'))
        self.assertLessEqual(len(p.cells) + 1, O.TURN_CAP_FULL)


class Fit4(unittest.TestCase):
    """fit.4: the main photo's hair texture read, the read class's styles listed, the style grown for the
    read; none on hair (or hair on none) fails the build; a refused read lists by the fit.3 query. fit.5 (the same
    day): the read words tight-crop, tight-longer, loose, none."""
    PLAN = {'truth': 'loose', 'tight-crop': 'twa_4c', 'tight-longer': 'mid_curly', 'loose': 'mid_wavy'}   # fit.5 words
    BALD = [['hair.remove', {}]] + [l for l in LOOKS if l[0] != 'hair.grow_style']

    def hair_entry(self, **kw):
        return entry(hair_query='wavy medium', hair_read=dict(self.PLAN), **kw)

    def test_a_read_of_the_true_class_grows_the_true_style(self):
        p = run(self.hair_entry(), World(hair='loose'))
        look, shot = cell(p, 'look'), cell(p, 'shot')
        self.assertIn('hr = cg.measure.hair(image="ref1")', look)
        self.assertNotIn('hair_style', look)                       # the look-up waits for the read
        self.assertTrue(shot.startswith('hs = cg.find(kind="hair_style", query=hr["texture"])'), shot[:120])
        self.assertIn('cg.hair.grow_style(style="mid_wavy")', cell(p, 'looks'))
        self.assertEqual((p.status, p.note['hair_read']), ('done', {'read': 'loose', 'truth': 'loose',
                                                                    'changed': False}))

    def test_a_read_of_the_other_class_grows_the_entrys_style_for_it(self):
        for word, style in (('tight-longer', 'mid_curly'), ('tight-crop', 'twa_4c')):
            p = run(self.hair_entry(), World(hair=word))
            self.assertIn(f'cg.hair.grow_style(style="{style}")', cell(p, 'looks'))
            self.assertNotIn('mid_wavy', cell(p, 'looks'))
            self.assertEqual((p.status, p.note['hair_read']['changed'], p.note['hair_read']['read']),
                             ('done', True, word))

    def test_a_word_of_the_old_read_is_not_a_read_word(self):
        """fit.5: 'tight' alone (a fit.4 service) is not one of the read words: the build lists by the fit.3 query."""
        p = run(self.hair_entry(), World(hair='tight'))
        self.assertTrue(cell(p, 'shot').startswith('hs = cg.find(kind="hair_style", query="wavy medium")'))
        self.assertEqual((p.status, p.note['hair_read']['read']), ('done', 'refused'))

    def test_none_on_hair_and_hair_on_none_fail_the_build(self):
        p = run(self.hair_entry(), World(hair='none'))
        self.assertEqual(p.status, 'oracle_failed')
        self.assertIn('none on a head with hair', p.why)
        bald = entry(looks=copy.deepcopy(self.BALD), hair_read={'truth': 'none'})
        p = run(bald, World(hair='tight-crop'))
        self.assertEqual(p.status, 'oracle_failed')
        self.assertIn('tight-crop on a head without hair', p.why)
        p = run(bald, World(hair='none'))                           # agreed: no look-up, the head stays bald
        self.assertEqual(p.status, 'done')
        self.assertFalse([c for c in p.cells if 'hair_style' in c])
        self.assertIn('cg.hair.remove()', cell(p, 'looks'))

    def test_a_refused_read_lists_by_the_fit3_query(self):
        p = run(self.hair_entry(), World(hair='refuse'))
        self.assertTrue(cell(p, 'shot').startswith('hs = cg.find(kind="hair_style", query="wavy medium")'))
        self.assertIn('cg.hair.grow_style(style="mid_wavy")', cell(p, 'looks'))
        self.assertEqual((p.status, p.note['hair_read']['read']), ('done', 'refused'))

    def test_a_planted_style_fault_equal_to_the_read_style_is_not_planted(self):
        f = {'stage': 'looks', 'kind': 'hair_shorter', 'call': 'hair.grow_style', 'set': {'style': 'mid_curly'},
             'say': 'The hair is shorter than in the photos.'}
        p = run(self.hair_entry(faults=[f]), World(hair='tight-longer'))
        self.assertEqual(p.status, 'done')
        self.assertEqual(len([s for s in p.log if s['phase'] == 'looks']), 1)     # no wrong cell, no fix cell
        p = run(self.hair_entry(faults=[f]), World(hair='loose'))   # the true class: planted as before
        self.assertIn('cg.hair.grow_style(style="mid_curly")', cell(p, 'looks'))

    def test_the_hair_read_entry_is_checked(self):
        for bad in ({'truth': 'loose', 'tight': 'mid_curly', 'loose': 'mid_wavy'},
                    {'truth': 'loose', 'tight-crop': 'twa_4c', 'tight-longer': 'mid_curly', 'loose': 'x'},
                    {'truth': 'tight-crop', 'tight-crop': 'twa_4c', 'tight-longer': 'mid_curly', 'loose': 'mid_wavy'},
                    {'truth': 'loose', 'tight-longer': 'mid_curly', 'loose': 'mid_wavy'}, {'truth': 'none'}, 'loose'):
            with self.assertRaises(ValueError):
                O.check_reactive(entry(hair_query='wavy medium', hair_read=bad))
        with self.assertRaises(ValueError):                         # a read plan needs the fit.3 query
            O.check_reactive(entry(hair_read=dict(self.PLAN)))
        with self.assertRaises(ValueError):
            O.check_reactive(entry(looks=copy.deepcopy(self.BALD), hair_read=dict(self.PLAN)))
        O.check_reactive(entry(looks=copy.deepcopy(self.BALD), hair_read={'truth': 'none'}))
        O.check_reactive(self.hair_entry())


if __name__ == '__main__':
    unittest.main(verbosity=1)
