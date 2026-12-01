"""The explorer's plain-word layer (views.py): pure functions, no files. python3 explorer/tests/test_views.py"""
import json
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # run as a script

from explorer import views as V
from explorer.tests import fixtures as F


class Names(unittest.TestCase):
    def test_types_and_statuses(self):
        self.assertEqual(V.type_of('full_episode')['label'], 'Full build')
        t = V.type_of('recovery/undo_replace/clamp', 'small')
        self.assertEqual((t['group'], t['label']), ('recovery', 'Undo and replace, near the limit'))
        self.assertEqual(V.type_of('never_seen', 'small')['group'], 'edit')        # unknown keys still get words
        self.assertEqual({g[0] for g in V.GROUPS}, {V.type_of(t[0])['group'] for t in V.TYPES})
        self.assertEqual(V.status_of('kept', 'kept')['key'], 'kept')
        self.assertEqual(V.status_of('refused', 'x')['key'], 'dropped')
        self.assertEqual([V.status_of(g, '')['key'] for g in ('queued', 'written', 'started', 'died')],
                         ['waiting', 'waiting', 'running', 'failed'])
        self.assertIn('rebuild', V.status_of('refused', 'refused:rebuild')['why'])
        self.assertIn('some rule', V.status_of('refused', 'refused:some_rule')['why'])
        for group, status in (('kept', 'kept'), ('refused', 'refused:rebuild'), ('queued', ''), ('started', '')):
            s = V.status_of(group, status)
            self.assertTrue(s['label'] and s['why'].endswith('.'), s)

    def test_numbers(self):
        self.assertEqual(V._num(20, 0), '20')                  # a whole number keeps its zero
        self.assertEqual(V._num(0.50, 2), '0.5')
        self.assertEqual(V._sgn(-3.0, ' mm'), '−3 mm')
        self.assertEqual(V._sgn(2, ' mm'), '+2 mm')
        self.assertEqual(V.words('nose_bridge_height'), 'nose bridge height')


class Scene(unittest.TestCase):
    def setUp(self):
        self.calls = V.person_calls(F.target())
        self.scene = V.scene_of(self.calls)

    def test_person_calls_and_scene(self):
        self.assertEqual([c['name'] for c in self.calls][:4],
                         ['skin.set_texture', 'skin.set_tone', 'skin.set_oiliness', 'eyes.set_sclera_brightness'])
        self.assertIn('env.set_hdri', [c['name'] for c in self.calls])
        s = self.scene
        self.assertEqual((s['skin']['set'], s['skin']['tone'], s['skin']['oiliness']), (41, 'T4_deep', 0.5))
        self.assertEqual(s['eyes']['whites'], 0.92)
        self.assertEqual((s['world']['kind'], s['world']['env'], s['world']['turn']), ('place', F.ENV_ID, 120.0))
        self.assertEqual([li['kind'] for li in s['lights']], ['softbox'])
        self.assertEqual((s['camera']['yaw'], s['camera']['pitch'], s['camera']['lens']), (0.0, 3.0, 85.0))
        self.assertEqual(V.person_calls(None), [])
        self.assertEqual(V.person_calls({'skin': {'calls': [['x'], 'bad', ['a', 'b']]}}), [])

    def test_set_replaces_and_clear_empties(self):
        s = V.scene_of(self.calls + [{'name': 'env.clear_lights', 'args': {}},
                                     {'name': 'env.set_hdri', 'args': {'strength': 0.8}},
                                     {'name': 'camera.set_view', 'args': {'yaw_deg': 20}}])
        self.assertEqual(s['lights'], [])
        self.assertEqual((s['world']['env'], s['world']['strength'], s['world']['turn']), (F.ENV_ID, 0.8, 120.0))
        self.assertEqual((s['camera']['yaw'], s['camera']['pitch']), (20.0, 3.0))       # pitch keeps its value
        g = V.scene_of([{'name': 'env.set_grey_world', 'args': {'level': 0.2}}])
        self.assertEqual(g['world']['kind'], 'grey')

    def test_setup_and_angles(self):
        self.assertEqual(V.setup_of(self.scene), {'key': 'place1', 'label': 'A real place plus 1 added light'})
        self.assertEqual(V.setup_of(V.scene_of([]))['key'], 'none')
        self.assertEqual(V.setup_of(V.scene_of([{'name': 'env.set_grey_world', 'args': {}}]))['key'], 'grey')
        rig = V.scene_of([{'name': 'env.set_grey_world', 'args': {}},
                          {'name': 'env.add_light', 'args': {'kind': 'softbox', 'name': 'rig_studio_key'}}])
        self.assertEqual(V.setup_of(rig)['key'], 'rig_studio')
        ang = V.angles_of(F.target())
        self.assertEqual([(a['key'], a['ref'], a['yaw']) for a in ang], [('front', 'ref1', 0.0), ('profile', 'ref2', 78.0)])
        self.assertEqual(V.angles_of({}), [])

    def test_scene_lines_never_name_the_environment(self):
        envs = V.EnvNames([F.ENV_ID, 'another_place'])
        lines = V.scene_lines(self.scene, envs, 'home', None, 153)
        self.assertEqual([ln['area'] for ln in lines], ['Skin', 'Eyes', 'Light', 'Camera'])
        text = ' '.join(ln['text'] for ln in lines)
        self.assertIn('texture set 41 of 153', text)
        self.assertIn('deep tone', text)
        self.assertIn('place 2', text)
        self.assertIn('85 mm lens', text)
        self.assertNotIn(F.ENV_ID, text)


class Envs(unittest.TestCase):
    def test_ordinals_and_whole_word_masking(self):
        e = V.EnvNames(['lobby', F.ENV_ID, 'lobby', '', None])
        self.assertEqual((e.ordinal('lobby'), e.ordinal(F.ENV_ID), e.ordinal('nope')), (1, 2, None))
        self.assertEqual((e.name(F.ENV_ID), e.name('nope'), e.token('lobby')), ('place 2', 'a place', 'place_001'))
        self.assertEqual(e.mask(f'set_hdri(hdri_id="{F.ENV_ID}") in lobby, not lobby_x or xlobby.'),
                         'set_hdri(hdri_id="place_002") in place_001, not lobby_x or xlobby.')
        self.assertEqual(e.mask_obj({'a': ['lobby', {'b': F.ENV_ID + ' 2'}], 'n': 3, 'k': None}),
                         {'a': ['place_001', {'b': 'place_002 2'}], 'n': 3, 'k': None})
        self.assertEqual(V.EnvNames().mask('lobby'), 'lobby')                       # nothing known, nothing changed

    def test_masking_fails_closed_on_shapes(self):
        """A search reply lists the whole catalogue: names no table knows are still replaced."""
        e = V.EnvNames(['lobby'])
        reply = ('listed 4\nlobby: office HDRI (env.set_hdri)\nnever_seen_02: home HDRI (env.set_hdri)\n'
                 'Odd-Name.v2: park_nature HDRI (env.set_hdri)\nstrange: night HDRI\n[cell 2 ok]')
        self.assertEqual(e.mask(reply), 'listed 4\nplace_001: office HDRI (env.set_hdri)\n'
                         'place_other: home HDRI (env.set_hdri)\nplace_other: park_nature HDRI (env.set_hdri)\n'
                         'place_other: night HDRI\n[cell 2 ok]')
        self.assertEqual(e.mask(e.mask(reply)), e.mask(reply))                       # masking twice changes nothing
        self.assertEqual(V.EnvNames().mask('x_1: studio HDRI (env.set_hdri)'), 'place_other: studio HDRI (env.set_hdri)')
        for code in ('cg.env.set_hdri(hdri_id="never_seen_02", strength=1)', "set_hdri(hdri_id='never_seen_02')",
                     '{"hdri_id": "never_seen_02"}', "{'hdri_id': 'never_seen_02'}", 'hdri = "never_seen_02"'):
            self.assertNotIn('never_seen_02', e.mask(code), code)
            self.assertIn('place_other', e.mask(code), code)
        self.assertEqual(e.mask('skin_0042: tan skin (skin.set_texture)'), 'skin_0042: tan skin (skin.set_texture)')
        self.assertEqual(V.env_ids_in_text(reply), ['lobby', 'never_seen_02', 'Odd-Name.v2', 'lobby', 'never_seen_02',
                                                    'Odd-Name.v2', 'strange'])
        self.assertEqual(V.env_ids_in_text(e.mask(reply)), [])
        self.assertEqual(V.env_ids_in_text(None), [])
        known = V.EnvNames(V.env_ids_in_text(reply))                                 # harvested: each its own number
        self.assertEqual(len(set(re.findall(r'place_\d{3}', known.mask(reply)))), 4)
        self.assertEqual(V.env_ids_in([{'name': 'env.set_hdri', 'args': {'hdri_id': 'lobby'}},
                                       {'name': 'env.set_hdri', 'args': {'strength': 1}}, 'junk']), ['lobby'])


class Edits(unittest.TestCase):
    def test_edit_of(self):
        e = V.EnvNames(['lobby'])
        self.assertEqual(V.edit_of('face.adjust_nose_length', {'delta_mm': -3.25}, e),
                         {'area': 'face', 'what': 'nose length', 'value': '−3.25 mm', 'feature': 'nose_length'})
        self.assertEqual(V.edit_of('skin.set_tone', {'tone': 'T3_tan'}, e)['value'], 'tan')
        # shares and dials in words a reader can use: percent and "times", never a bare 0.072
        for name, args, want in (
                ('skin.set_tone_offset', {'lighter_share': -0.072, 'warmer_share': 0.1}, '7.2% darker, 10% warmer'),
                ('skin.set_tone_offset', {'lighter_share': 0.0}, 'no lighter or darker'),
                ('skin.set_oiliness', {'share': 0.35}, '35%'), ('skin.set_detail', {'strength': 0.98}, '× 0.98'),
                ('skin.set_redness', {'region': 'cheeks', 'share': 0.23}, '23%'),
                ('env.set_grey_world', {'level': 0.35}, 'grey level 35%'),
                ('camera.set_framing', {'face_frac': 0.36, 'offset_x': 0.18},
                 'face is 36% of the frame height, sideways shift 18% of the frame width')):
            self.assertEqual(V.edit_of(name, args)['value'], want, name)
        self.assertIn('brightness × 0.7', V.edit_of('env.set_hdri', {'hdri_id': 'x', 'strength': 0.7}, e)['value'])
        self.assertEqual(V.edit_of('eyes.set_sclera_brightness', {'gain': 0.9}, e)['area'], 'eyes')
        self.assertEqual(V.edit_of('camera.set_view', {'yaw_deg': 20}, e)['area'], 'camera')
        light = V.edit_of('env.set_hdri', {'hdri_id': 'lobby'}, e)
        self.assertEqual(light['area'], 'light')
        self.assertNotIn('lobby', light['what'] + light['value'])
        self.assertIsNone(V.edit_of('render', {'views': ['front']}, e))                # looking changes nothing
        self.assertIsNone(V.edit_of('measure.compare_shape', {}, e))

    def test_model_edits_skip_the_setup(self):
        got = V.model_edits([{'turn': -1, 'name': 'skin.set_tone', 'args': {'tone': 'T1_light'}},
                             {'turn': 1, 'name': 'face.adjust_jaw_width', 'args': {'delta_mm': 2}},
                             {'turn': 2, 'name': 'render', 'args': {}}])
        self.assertEqual(got, [{'area': 'face', 'what': 'jaw width', 'value': '+2 mm', 'feature': 'jaw_width', 'turn': 1}])

    def test_replay_and_net(self):
        mv = lambda t, f, mm: {'turn': t, 'name': 'face.adjust_' + f, 'args': {'delta_mm': mm}}
        calls = [{'turn': -1, 'name': 'skin.set_tone', 'args': {'tone': 'T1_light'}}, mv(1, 'nose_length', -13.8),
                 {'turn': 3, 'name': 'doc.undo', 'args': {'cells': 1}}, mv(3, 'nose_length', 9.6)]
        ev, why = V.replay(calls)
        self.assertIsNone(why)
        self.assertEqual([(e['turn'], len(e['live']), len(e['undone'])) for e in ev], [(1, 1, 0), (3, 1, 1)])
        self.assertEqual(V.net_of(ev[0]['live']), [{'area': 'face', 'what': 'nose length', 'feature': 'nose_length',
                                                    'n': 1, 'value': '\u221213.8 mm'}])
        self.assertEqual([(e['what'], e['value'], e['n']) for e in V.net_of(ev[1]['live'])], [('nose length', '+9.6 mm', 1)])
        self.assertEqual([(e['what'], e['value']) for e in V.net_of(ev[1]['undone'])], [('nose length', '\u221213.8 mm')])
        # repeated moves add up; a set shows its last value; lights are listed and cleared
        calls = [mv(1, 'jaw_width', 2), mv(2, 'jaw_width', -0.5), mv(2, 'chin_width', 1),
                 {'turn': 2, 'name': 'skin.set_tone', 'args': {'tone': 'T1_light'}},
                 {'turn': 3, 'name': 'skin.set_tone', 'args': {'tone': 'T4_deep'}},
                 {'turn': 3, 'name': 'env.add_light', 'args': {'kind': 'softbox', 'power_w': 100}},
                 {'turn': 3, 'name': 'render', 'args': {}}, {'turn': 4, 'name': 'measure.compare_shape', 'args': {}}]
        ev, why = V.replay(calls)
        net = V.net_of(ev[-1]['live'])
        self.assertEqual([e['turn'] for e in ev], [1, 2, 3, 4])
        self.assertEqual(len(ev[-1]['live']), 6)                                     # looking changes nothing
        self.assertEqual({(e['what'], e['value'], e['n']) for e in net},
                         {('jaw width', '+1.5 mm', 2), ('chin width', '+1 mm', 1), ('skin tone', 'deep', 2),
                          ('added light', 'softbox, 100 W', 1)})
        back = V.replay(calls + [{'turn': 5, 'name': 'doc.undo', 'args': {'cells': 2}}])[0][-1]
        self.assertEqual({(e['what'], e['value']) for e in V.net_of(back['live'])}, {('jaw width', '+2 mm')})
        self.assertEqual(len(back['undone']), 5)
        self.assertTrue(V.replay([mv(1, 'jaw_width', 2), {'turn': 2, 'name': 'doc.undo', 'args': {'cells': 3}}])[1])
        self.assertTrue(V.replay([mv(1, 'jaw_width', 2), {'turn': 2, 'name': 'doc.restore', 'args': {}}])[1])
        self.assertEqual(V.replay([]), ([], None))
        self.assertEqual(V.net_of([mv(1, 'jaw_width', 2), mv(2, 'jaw_width', -2)])[0]['value'], '0 mm')

    def test_call_families_without_words_yet(self):
        """The next set brings hair, brows and eye colour: unknown calls are named by their own words, not dropped."""
        e = V.edit_of('hair.grow_style', {'style': 'short_crop', 'length_mm': 12})
        self.assertEqual((e['area'], e['what'], e['value']), ('hair', 'hair grow style', 'style short crop, length 12 mm'))
        self.assertEqual(V.edit_of('hair.set_colour', {'colour': 'dark_brown'}),
                         {'area': 'hair', 'what': 'hair colour', 'value': 'dark brown', 'generic': True})
        self.assertNotIn('generic', V.edit_of('skin.set_tone', {'tone': 'T1_light'}))
        self.assertEqual(V.edit_of('hair.remove', {})['what'], 'hair remove')
        self.assertEqual(V.edit_of('eyes.set_iris_colour', {'hue': 0.3, 'value': 0.5})['area'], 'eyes')
        self.assertEqual(V.edit_of('brows.set_thickness', {'share': 0.4}),
                         {'area': 'brows', 'what': 'brows thickness', 'value': '0.4', 'generic': True})
        self.assertNotIn('secret_place', V.edit_of('env.set_dome', {'hdri_id': 'secret_place', 'strength': 2})['value'])
        for name in ('render', 'measure.light', 'doc.get', 'doc.checkpoint', 'find', 'hair.measure', 'hair'):
            self.assertIsNone(V.edit_of(name, {'x': 1}), name)
        ev, _ = V.replay([{'turn': 1, 'name': 'hair.grow_style', 'args': {'style': 'bob'}},
                          {'turn': 2, 'name': 'hair.set_colour', 'args': {'colour': 'red'}},
                          {'turn': 3, 'name': 'doc.undo', 'args': {}}])
        self.assertEqual([(x['area'], x['what'], x['value']) for x in V.net_of(ev[-1]['live'])],
                         [('hair', 'hair grow style', 'bob')])
        self.assertIn('sets hair colour (red)', V.caption([{'name': 'hair.set_colour', 'args': {'colour': 'red'}}], 'x').lower())

    def test_what_fell_out(self):
        f = {'cell': 8, 'error': 'ChargenError', 'source': 'cg.face.adjust_eye_height(delta_mm=min(1.8, x))',
             'message': 'face: the edited face fails its guards (G3 1 flipped triangles (its base has 0)); the call '
                        'changed nothing'}
        t = V.failure_words(f, 9)
        self.assertEqual(t, 'In its 8th piece of code of 9 the code asked for a change of eye height. The software '
                            'refused: the change would have turned part of the face surface inside out.')
        for bad in ('ChargenError', 'G3', 'guard', 'cg.', '_'):
            self.assertNotIn(bad, t)
        self.assertIn('outside what the software allows',
                      V.failure_words({'cell': 1, 'source': 'cg.skin.set_oiliness(share=3)', 'message': 'share 3 is not in range 0..1'}))
        self.assertIn('1st piece of code the code asked for a change of hair colour',
                      V.failure_words({'cell': 1, 'source': 'cg.hair.set_colour(colour="x")', 'message': 'boom'}))
        self.assertIn('asked for something. The software refused: the software refused the request',
                      V.failure_words({'cell': 2, 'message': 'zzz'}))
        self.assertEqual(V.failure_words({'title': 'Dropped', 'message': 'The record was written'}), '')
        self.assertEqual(V.failure_words(None), '')
        self.assertEqual([V._nth(k) for k in (1, 2, 3, 4, 11, 12, 13, 21, 22, 103)],
                         ['1st', '2nd', '3rd', '4th', '11th', '12th', '13th', '21st', '22nd', '103rd'])
        again = V.status_of('refused', 'refused:oracle_failed:cell_failed_twice', rerun=True)
        self.assertEqual((again['key'], again['label']), ('again', 'To be made again'))
        self.assertIn('made again', again['why'])
        self.assertEqual(V.status_of('refused', 'refused:adult')['key'], 'dropped')
        self.assertEqual(V.status_of('kept', 'kept', rerun=True)['key'], 'kept')

    def test_link_rows(self):
        row = lambda i, n, typ, st, spare=False, task=None, attempt=1: {
            'id': i, 'n': n, 'type': typ, 'status': st, 'spare': spare, 'task': task or i, 'attempt': attempt}
        rows = [row('a', 1, 'face', 'kept'), row('b', 2, 'face', 'dropped'), row('c', 3, 'face', 'dropped'),
                row('s1', 8, 'face', 'waiting', True), row('x', 4, 'skin', 'dropped'),
                row('t1', 5, 'full', 'again', task='t'), row('t2', 5, 'full', 'kept', task='t', attempt=2),
                row('s2', 9, 'full', 'kept', True)]
        V.link_rows(rows)
        by = {r['id']: r for r in rows}
        self.assertEqual((by['b']['replaced_by'], by['s1']['replaces']), ('s1', 'b'))    # first drop, first spare
        self.assertIsNone(by['c']['replaced_by'])                                         # no second spare yet
        self.assertIsNone(by['x']['replaced_by'])                                         # a spare of another kind
        self.assertEqual((by['t1']['next_try'], by['t2']['next_try']), ('t2', None))
        self.assertIsNone(by['s2']['replaces'])                                           # nothing dropped in its kind
        V.link_rows(rows[:3])                                                             # links are rebuilt each time
        self.assertIsNone(by['b']['replaced_by'])

    def test_match_of(self):
        """A full build against its reference: same / differs / not compared, with the reason in plain words."""
        want = V.scene_of([{'name': 'skin.set_tone', 'args': {'tone': 'T2_medium'}},
                           {'name': 'skin.set_texture', 'args': {'index': 39}},
                           {'name': 'skin.set_oiliness', 'args': {'share': 0.35}},
                           {'name': 'eyes.set_sclera_brightness', 'args': {'gain': 1.03}},
                           {'name': 'env.set_hdri', 'args': {'hdri_id': 'old_barn_02', 'rotation_deg': 324, 'strength': 0.7}},
                           {'name': 'env.add_light', 'args': {'kind': 'window', 'power_w': 44}},
                           {'name': 'camera.set_view', 'args': {'yaw_deg': 0, 'pitch_deg': 3}}])
        start = [{'turn': -1, 'name': 'skin.set_texture', 'args': {'index': 113}},
                 {'turn': -1, 'name': 'env.add_light', 'args': {'kind': 'softbox', 'power_w': 17}}]
        live = [{'turn': 1, 'name': 'skin.set_tone', 'args': {'tone': 'T4_deep'}},
                {'turn': 2, 'name': 'env.set_hdri', 'args': {'hdri_id': 'old_barn_02', 'rotation_deg': 0}},
                {'turn': 3, 'name': 'camera.set_view', 'args': {'yaw_deg': 0.3}}]
        envs = V.EnvNames(['old_barn_02'])
        rows = {r['what']: r for r in V.match_of(want, V.scene_of(start + live), live, envs,
                                                 [{'name': 'nose_length', 'delta': -1.6, 'over': False}])}
        self.assertEqual({k: r['same'] for k, r in rows.items()},
                         {'Skin tone': False, 'Skin texture': False, 'Skin shine and pores': None, 'Whites of the eyes': False,
                          'Surroundings': False, 'Added lamps': False, 'Camera': True, 'Measured face features': True})
        self.assertEqual((rows['Skin tone']['want'], rows['Skin tone']['got']), ('medium', 'deep'))
        self.assertEqual((rows['Skin texture']['want'], rows['Skin texture']['got']), ('set 39', 'set 113'))
        self.assertIn('never picks a texture', rows['Skin texture']['note'])
        self.assertIn('has 1, the code added 0', rows['Added lamps']['note'])
        self.assertIn('1 studio lamps it started with', rows['Added lamps']['note'])
        self.assertIn('same place', rows['Surroundings']['note'].lower())
        self.assertIn('1.6 mm (nose length)', rows['Measured face features']['got'])
        self.assertNotIn('old_barn', json.dumps(list(rows.values())))
        # the code sets everything the reference has: all the same
        same = V.match_of(want, want, [{'name': n, 'args': {'kind': 'window'}} for n in (
            'skin.set_tone', 'skin.set_texture', 'skin.set_oiliness', 'eyes.set_sclera_brightness', 'env.clear_lights',
            'env.add_light')], envs)
        self.assertEqual([r['what'] for r in same if r['same'] is not True], ['Skin shine and pores'])   # no pore value

    def test_caption(self):
        self.assertEqual(V.caption([{'name': 'face.adjust_jaw_width', 'args': {'delta_mm': 2}}], 'x'),
                         'Moves 1 face feature: jaw width +2 mm.')
        self.assertIn('crashes', V.caption([], 'x', 'python', False))
        self.assertIn('Hands the head in', V.caption([], '', 'submit'))
        c = V.caption([{'name': 'render', 'args': {'tier': 'P2'}}, {'name': 'measure.compare_shape', 'args': {}}],
                      'rf = cg.render()\ncg.show(*rf)')
        self.assertTrue(c.endswith('.') and 'millimetres' in c and 'looks at the picture' in c, c)

    def test_limits_and_skin_sets(self):
        system = ('RULES\n- x\n\nFACE (delta_mm; the largest move each way)\n  widths: jaw_width 17, chin_width 6.7\n'
                  '  lengths: nose_length 18.6\n\nSKIN\n  cg.skin.set_texture(index=0..152)\n  widths: not_a_face 3\n')
        self.assertEqual(V.limits_of(system), {'jaw_width': {'group': 'widths', 'limit': 17.0},
                                               'chin_width': {'group': 'widths', 'limit': 6.7},
                                               'nose_length': {'group': 'lengths', 'limit': 18.6}})
        self.assertEqual(V.limits_of(''), {})
        self.assertEqual(V.skin_sets_of(system), 153)
        self.assertIsNone(V.skin_sets_of('nothing here'))


class Answers(unittest.TestCase):
    def test_reply_words(self):
        """The software's answer in plain words: no field names, no error classes, no rule codes."""
        text = '\n'.join([
            'compare_colour ref1 vs r3: de2000=22.85 dL=24.9 da=-7.68 db=-12.99',
            '[cell 4 ok; rendered in 0.9 s; renders 2 of 24 used]',
            'place_019: studio HDRI (env.set_hdri)', 'listed 1',
            'camera_pose r1: yaw_deg=-0.2 pitch_deg=None roll_deg=-0.3 distance_m=None focal_mm=None',
            'compare_shape ref1 vs r8: d[name][key]; numbers: target_mm se_mm current_mm form',
            'jaw_width: 144.1 4.9 142.5 pair', 'chin_height: 38.66 3.92 36.08 pair',
            'light r1: key_az_deg=38.5 key_el_deg=None key_fill_ratio=3.46 fit_r2=0.523',
            "{'lighter_share': 0.0, 'warmer_share': 0.0}", 'not_measured l1',
            '[cell 5 ok; 5 calls logged (skin 5); re-derived skin in 0.3 s]',
            'Traceback (your code):', '  <cell 1> line 1: cg.face.adjust_eye_spacnig(delta_mm=2.6)',
            "AttributeError: module 'chargen.face' has no attribute 'adjust_eye_spacnig'. Did you mean: 'adjust_eye_spacing'?",
            '[cell 1 failed]',
            'the cell 8 raised: its 4 character call(s) were undone', 'Traceback (your code):',
            '  <cell 8> line 14: cg.face.adjust_eye_height(delta_mm=min(1.8, x))',
            'chargen.ChargenError: face: the edited face fails its guards (G3 1 flipped triangles (its base has 0)); '
            'the call changed nothing', '[cell 8 failed]',
            'submit: exported the character file (8 calls); replayed it in a fresh session: document and scene '
            'identical; 5 final shots rendered (synthetic); episode over.', 'a line nobody planned for'])
        said = V.reply_words(text, [{'kind': 'compare_colour', 'region': 'sclera'}])
        t = [x['t'] for x in said]
        self.assertEqual(t[0], 'Colour of the whites of the eyes, reference photo 1 against render 3: a gap of 22.9 '
                               '(under about 2 is hard to see).')
        self.assertEqual(t[1], 'Done. 2 of 24 renders used so far.')
        self.assertEqual(t[2], 'Place 19: photo studio, a 360° photograph that can light the scene.')
        self.assertEqual(t[3], 'The search found 1 place.')
        self.assertEqual(t[4], 'Camera angle read from render 1: turned \u22120.2°, rolled \u22120.3°.')
        self.assertEqual(t[5], 'Face measured in reference photo 1 and in render 8: 2 features, in the table below.')
        self.assertIn('3.5 times as bright', t[6])
        self.assertEqual(t[7], 'Current values read back: lighter share 0.0, warmer share 0.0.')
        self.assertEqual(t[9], 'Done. 5 changes recorded.')
        self.assertIn('no command of that name (it suggested "adjust_eye_spacing")', t[10])
        self.assertIn('inside out', t[12])
        self.assertTrue(t[14].startswith('Submitted. The software saved the character (8 changes)'))
        self.assertEqual(t[15], 'Printed: a line nobody planned for')
        self.assertEqual([x['kind'] for x in said if x['kind']], ['ok', 'ok', 'bad', 'bad', 'bad', 'bad', 'ok'])
        plain = ' '.join(t[:15])
        for jargon in ('de2000', 'fit_r2', 'key_az', 'HDRI', 'ChargenError', 'G3', 'Traceback', 'cell', 'yaw_deg', 'guard'):
            self.assertNotIn(jargon, plain, jargon)
        self.assertEqual(V.reply_words(None), [])
        self.assertEqual(V.reply_words('[cell 1 ok]'), [{'t': 'Done.', 'kind': 'ok'}])

    def test_percent_not_bare_shares(self):
        lines = V.scene_lines(V.scene_of([{'name': 'skin.set_oiliness', 'args': {'share': 0.35}},
                                          {'name': 'skin.set_tone_offset', 'args': {'lighter_share': -0.046, 'warmer_share': 0.032}},
                                          {'name': 'skin.set_detail', 'args': {'strength': 0.98}},
                                          {'name': 'env.set_grey_world', 'args': {'level': 0.35}}]))
        text = ' | '.join(ln['text'] for ln in lines)
        for part in ('4.6% darker than the tone', '3.2% warmer than the tone', 'shine 35%', 'pore depth × 0.98',
                     'plain grey studio (grey level 35%)'):
            self.assertIn(part, text)


class Text(unittest.TestCase):
    def test_training_text(self):
        rec, _ = F.record('t', 'p')
        t = V.training_text('You build one head.', rec['turns'])
        self.assertTrue(t.startswith('<<system>>\nYou build one head.\n\n<<user>>\nBuild the person, then submit.\n'
                                     '[picture 768×1024]\n\n<<assistant>>\n<<call python>>\np = cg.measure'), t[:200])
        self.assertEqual(t.count('<<assistant>>'), 3)
        self.assertEqual(t.count('<<reply>>'), 3)
        self.assertIn('<<call submit>>', t)
        self.assertEqual(t.count('[picture '), 2)                 # the reference and the one shown render
        self.assertLess(t.index('print(p)'), t.index('camera_pose ref1'))
        masked = V.training_text('s', rec['turns'], clean=lambda s: s.replace('ref1', 'REF'))
        self.assertNotIn('ref1', masked)

    def test_history_is_marked(self):
        turns = [{'role': 'user', 'content': 'Fix the last cell.'},
                 {'role': 'assistant_context', 'content': '', 'calls': [
                     {'name': 'python', 'args': {'code': 'boom()'}, 'result': {'text': 'NameError', 'ok': False}}]},
                 {'role': 'assistant', 'content': '', 'calls': [
                     {'name': 'python', 'args': {'code': 'ok()'}, 'result': {'text': '[cell 2 ok]', 'ok': True}}]}]
        t = V.training_text('', turns)
        self.assertIn('<<assistant (history: read, not scored)>>', t)
        self.assertLess(t.index('boom()'), t.index('ok()'))


class Variation(unittest.TestCase):
    def test_dial(self):
        d = V._dial('k', 'Label', 'mm', [3, 1, 2, 2], 0, 5)
        self.assertEqual((d['n'], d['distinct'], d['min'], d['max'], d['median'], d['values']), (4, 3, 1, 3, 2, [1, 2, 2, 3]))
        e = V._dial('k', 'Label', 'mm', [])
        self.assertEqual((e['n'], e['distinct'], e['min'], e['values']), (0, 0, None, []))

    def test_median(self):
        self.assertEqual([V.median(x) for x in ([], [5], [1, 9], [3, 1, 2], [4, 1, 3, 2], [1, 2, 2, 3])],
                         [None, 5, 5, 2, 2.5, 2])
        self.assertEqual(V._dial('k', 'L', 'mm', [10, 20])['median'], 15)        # not the upper of the two

    def test_absent(self):
        """What a run does not have comes from its call names, not from a list written for one run."""
        a = {x['key']: x for x in V.absent_of(['face.adjust_jaw_width', 'eyes.set_sclera_brightness'], {None: 463},
                                              [85.0, 85.0], {'verts': 24049, 'tris': 48004})}
        self.assertEqual(list(a), ['hair', 'brows', 'iris', 'lashes', 'beard', 'clothes', 'expression', 'mesh', 'lens'])
        self.assertIn('neutral in all 463 renders', a['expression']['text'])
        self.assertIn('24,049 points and 48,004 triangles', a['mesh']['text'])
        self.assertIn('85 mm', a['lens']['text'])
        self.assertIn('hair', a['hair']['words'])
        nxt = [x['key'] for x in V.absent_of(['hair.grow_style', 'hair.set_colour', 'eyes.set_iris_colour', 'brows.set_shape'],
                                             {'neutral': 5, 'smile': 2}, [50.0, 85.0])]
        self.assertEqual(nxt, ['lashes', 'beard', 'clothes'])                     # the next set: these four are there
        self.assertEqual([x['key'] for x in V.absent_of([])][-1], 'expression')

    def test_next_set_in_scene_and_match(self):
        """Hair and eye colour in a person's scene and in the reference-against-built table, with no code for them."""
        want = V.scene_of([{'name': 'skin.set_tone', 'args': {'tone': 'T2_medium'}},
                           {'name': 'eyes.set_sclera_brightness', 'args': {'gain': 0.9}},
                           {'name': 'eyes.set_iris_colour', 'args': {'hue': 0.31}},
                           {'name': 'hair.grow_style', 'args': {'style': 'bob', 'length_mm': 90}},
                           {'name': 'hair.set_colour', 'args': {'colour': 'dark_brown'}}])
        lines = {ln['area']: ln['text'] for ln in V.scene_lines(want)}
        self.assertEqual(lines['Eyes'], 'whites of the eyes × 0.9; eyes iris colour 0.31')      # no "default iris" claim
        self.assertEqual(lines['Hair'], 'hair grow style style bob, length 90 mm; hair colour dark brown')
        self.assertIn("iris colour is the head model's default",
                      {ln['area']: ln['text'] for ln in V.scene_lines(V.scene_of(
                          [{'name': 'eyes.set_sclera_brightness', 'args': {'gain': 0.9}}]))}['Eyes'])
        live = [{'turn': 1, 'name': 'hair.grow_style', 'args': {'style': 'bob', 'length_mm': 90}},
                {'turn': 1, 'name': 'hair.set_colour', 'args': {'colour': 'black'}}]
        rows = {r['what']: r for r in V.match_of(want, V.scene_of(live), live)}
        self.assertEqual((rows['Hair grow style']['same'], rows['Hair colour']['same'], rows['Hair colour']['got']),
                         (True, False, 'black'))
        iris = rows['Eyes iris colour']
        self.assertEqual((iris['want'], iris['got'], iris['same'], iris['note']), ('0.31', 'not set', False, 'The code never set it.'))

    def test_other_families_and_places(self):
        rows = [{'id': 'a', 'person': 1, 'place': 'office', 'env': 7, 'photo': 'x',
                 'other': [('hair.grow_style', {'style': 'short_crop', 'length_mm': 12}), ('hair.set_colour', {'colour': 'red'})]},
                {'id': 'b', 'person': 2, 'place': 'office', 'env': 7, 'photo': 'x',
                 'other': [('hair.grow_style', {'style': 'bob', 'length_mm': 90}), ('eyes.set_iris_colour', {'hue': 0.3, 'hdri_id': 'x'})]},
                {'id': 'c', 'person': 3, 'place': 'home', 'env': 2, 'photo': 'x', 'other': []},
                {'id': 'd', 'person': 4, 'place': 'home', 'env': 3, 'photo': None},
                {'id': 'e', 'person': 5, 'place': 'built', 'env': None, 'photo': 'x'}]
        v = V.variation(rows)
        self.assertEqual([(p['key'], p['n'], p['envs']) for p in v['light']['places']],
                         [('home', 2, 2), ('office', 2, 1), ('built', 1, 0)])       # "2 scenes, 1 place"
        self.assertEqual(v['light']['places'][0]['ids'], ['c'])                  # only examples with a scene photo
        self.assertEqual([o['key'] for o in v['other']], ['eyes', 'hair'])
        hair = v['other'][1]
        self.assertEqual((hair['label'], hair['n'], [c['name'] for c in hair['calls']]),
                         ('Hair', 3, ['hair.grow_style', 'hair.set_colour']))
        grow = hair['calls'][0]
        self.assertEqual((grow['n'], grow['ids'], grow['label']), (2, ['a', 'b'], 'hair grow style'))
        args = {a['key']: a for a in grow['args']}
        self.assertEqual(args['style']['values'], [{'value': 'bob', 'n': 1}, {'value': 'short crop', 'n': 1}])
        self.assertEqual((args['length_mm']['kind'], args['length_mm']['min'], args['length_mm']['max']), ('range', 12, 90))
        self.assertEqual((args['length_mm']['label'], args['length_mm']['unit']), ('length', ' mm'))
        self.assertEqual([a['key'] for a in v['other'][0]['calls'][0]['args']], ['hue'])     # no place id among them
        self.assertNotIn('hair', [x['key'] for x in V.absent_of(['hair.grow_style'])])

    def test_empty(self):
        v = V.variation([])
        self.assertEqual(v['other'], [])
        self.assertEqual((v['n'], v['people']['n'], v['skin']['tones'], v['light']['places']), (0, 0, [], []))
        self.assertEqual(v['fixed']['lens'], {'distinct': [], 'n': 0})


if __name__ == '__main__':
    unittest.main()
