"""P12: the measure rules (S14, S15, S16, S57; non-finite results). Plain Python (no MediaPipe).

    python -I -B scene_server/tests/m2_rules_test.py
"""
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_common as C  # noqa: E402

rules, registry = C.rules, C.registry
DROP = C.DROP


def spec(name, specs=None):
    return registry.spec(name, specs or C.stub_specs())


class S57(unittest.TestCase):
    def pair(self, a_over=None, b_over=None, groups=('camera', 'light', 'ev'), kind_a='render'):
        a = C.img('r1', kind=kind_a, shot=C.shot_m0(**(a_over or {})))
        b = C.img('r2', shot=C.shot_m0(**(b_over or {})))
        return rules.shot_differ('measure.compare_edit', a, b, groups)

    def test_same_shot_agrees(self):
        self.assertEqual(self.pair(), [])

    def test_each_group_differs_by_name(self):
        cam = copy.deepcopy(C.shot_m0()['camera'])
        cam['lens_mm'] = 50.0
        self.assertEqual(self.pair(b_over={'camera': cam}), ['camera'])
        self.assertEqual(self.pair(b_over={'light': {'rig': 'other', 'world': 0.35}}), ['light'])
        self.assertEqual(self.pair(b_over={'hdri_md5': 'abc'}), ['light'])
        self.assertEqual(self.pair(b_over={'ev': 1.5}), ['ev'])
        self.assertEqual(self.pair(b_over={'eps': 0.1}), ['ev'])
        self.assertEqual(self.pair(b_over={'kelvin_applied': 5600.0}), ['light'])      # white balance: light
        self.assertEqual(self.pair(b_over={'face_frac_applied': 0.4}), ['camera'])
        self.assertEqual(self.pair(b_over={'ev': 2.0, 'light': {'rig': 'x', 'world': 0.1}}), ['light', 'ev'])

    def test_varying_fields_do_not_count(self):
        self.assertEqual(self.pair(b_over={'face_box': [0, 0, 1, 1], 'tier': 'P2', 'res': [768, 1024],
                                           'face_key': 'other', 'view': 'match:ref1', 'shot_key': 'k2',
                                           'clipped_share': 0.2, 'face': {'library': 'x'}}), [])

    def test_groups_asked_only(self):
        self.assertEqual(self.pair(b_over={'camera': {'other': 1}}, groups=('light', 'ev')), [])
        self.assertEqual(self.pair(b_over={'ev': 3.0}, groups=('light', 'ev')), ['ev'])
        self.assertEqual(self.pair(b_over={'light': {'rig': 'x', 'world': 1}}, groups=('light', 'ev')), ['light'])

    def test_missing_record_refused_to_agent(self):
        a = C.img('r1')
        b = C.img('r2', shot=None)
        b['shot'] = None
        with self.assertRaises(rules.AgentRefusal) as cm:
            rules.shot_differ('measure.compare_edit', a, b, ('camera',))
        self.assertIn('r2 has no shot record', str(cm.exception))

    def test_m1_table_classifies_each_key_once(self):
        for v, row in rules.SHOT_TABLE.items():
            seen = {}
            for g in rules.GROUPS + ('varies',):
                for k in row[g]:
                    self.assertNotIn(k, seen, (v, k, g, seen.get(k)))
                    seen[k] = g
            for g, keys in row['required'].items():
                for k in keys:
                    self.assertEqual(seen.get(k), g, (v, k))
        self.assertTrue(rules.SHOT_TABLE['shot_m1_v1']['confirmed'])        # P4 confirmed the key list 16 Nov

    def test_unknown_or_unconfirmed_version_fails_closed(self):
        for v in ('shot_m9_v1', None, 7):
            with self.assertRaises(rules.Defect):
                self.pair(a_over={'version': v}, b_over={'version': v})
        with self.assertRaises(rules.Defect):
            self.pair(b_over={'version': 'shot_m1_v1'})                     # versions differ
        orig = rules.SHOT_TABLE['shot_m0_v1']['confirmed']
        try:
            rules.SHOT_TABLE['shot_m0_v1']['confirmed'] = False
            with self.assertRaises(rules.Defect):
                self.pair()
        finally:
            rules.SHOT_TABLE['shot_m0_v1']['confirmed'] = orig

    def test_unclassified_field_fails_closed(self):
        with self.assertRaises(rules.Defect) as cm:
            self.pair(b_over={'new_light_field': 1})
        self.assertIn('unclassified', cm.exception.detail)

    def test_required_field_missing_fails_closed(self):
        for k in ('camera', 'light', 'ev'):
            with self.assertRaises(rules.Defect):
                self.pair(a_over={k: DROP}, b_over={k: DROP})

    def test_non_finite_in_record_fails_closed(self):
        with self.assertRaises(rules.Defect):
            self.pair(a_over={'ev': float('nan')}, b_over={'ev': float('nan')})

    def test_text_names_groups_never_values(self):
        a = C.img('ref1', kind='reference', shot=C.shot_m0(hdri_md5='HDRI_SECRET_MD5', ev=-3.25))
        b = C.img('r2', shot=C.shot_m0(hdri_md5='OTHER_MD5', ev=0.5))
        d = rules.shot_differ('measure.compare_shape', a, b, ('camera', 'light', 'ev'))
        t = rules.shot_text('measure.compare_shape', a, b, d)
        self.assertIn('light, ev', t)
        self.assertIn('match:ref1', t)
        for bad in ('HDRI_SECRET', 'OTHER_MD5', '-3.25', '0.5', '/'):
            self.assertNotIn(bad, t.replace('match:ref1', ''))

    def test_pairs_by_index(self):
        sp = spec('measure.compare_shape')
        refs = [C.img('ref1', kind='reference'), C.img('ref2', kind='reference', shot=C.shot_m0(ev=2.0))]
        rens = [C.img('r1'), C.img('r2', shot=C.shot_m0(ev=2.0))]
        rules.pre_check(sp, {'refs': refs, 'renders': rens})
        with self.assertRaises(rules.AgentRefusal) as cm:
            rules.pre_check(sp, {'refs': refs, 'renders': list(reversed(rens))})
        self.assertIn('ev', str(cm.exception))
        with self.assertRaises(rules.AgentRefusal):
            rules.pre_check(sp, {'refs': refs, 'renders': rens[:1]})


class ShotM1(unittest.TestCase):
    """P4's shot_m1_v1 record (key list confirmed 16 Nov): named views, match renders, the three world kinds."""

    def d(self, a, b, groups=('camera', 'light', 'ev'), ka='render'):
        return rules.shot_differ('measure.compare_shape', C.img('x', kind=ka, shot=a), C.img('y', shot=b), groups)

    def test_every_world_self_agrees(self):
        for w in ('hdri', 'grey', 'rig'):
            self.assertEqual(self.d(C.shot_m1(w), C.shot_m1(w)), [], w)

    def test_a_posed_photo_compares_with_a_neutral_render(self):
        """Round A: the pose key of a posed frame's record varies (no camera, light or exposure fact)."""
        for w in ('hdri', 'grey', 'rig'):
            a = dict(C.shot_m1(w), expression={'pose': {'name': 'smile', 'intensity': 0.6}})
            self.assertEqual(self.d(a, C.shot_m1(w)), [], w)
            self.assertEqual(self.d(C.shot_m1(w), a), [], w)
        self.assertIn('expression', rules.SHOT_TABLE['shot_m1_v1']['varies'])
        self.assertNotIn('expression', rules.SHOT_TABLE['shot_m0_v1']['varies'])

    def test_p4_key_list_fully_classified(self):
        row = rules.SHOT_TABLE['shot_m1_v1']
        known = set(row['varies']).union(*(row[g] for g in rules.GROUPS))
        for w in ('hdri', 'grey', 'rig'):
            self.assertEqual(sorted(set(C.shot_m1(w)) - known), [], w)

    def test_p3_exact_key_sets_classified(self):
        """P3's prim/env.py key sets (exact, 16 Nov ~17:00): every name classified, each in its group (S57 refuses an
        unclassified key, so a P3 record with one unlisted name would never compare), and the fixtures carry them."""
        common = ('world_kind', 'reference_k', 'manifest_sha256', 'env_version', 'mh_env_commit', 'colour_model',
                  'env_spec_sha256', 'lights', 'ev', 'ev_meter', 'eps', 'face_box', 'ev_clipped', 'metered',
                  'n_lights_built')
        hdri = ('hdri_id', 'hdri_md5', 'hdri_files_hash', 'rotation_deg', 'strength', 'stats_sha256', 'stats_label',
                'stats_subset_sha256')
        grey = ('level', 'rgb')
        want = dict.fromkeys(common + hdri + grey, 'light')
        want.update(ev='ev', ev_meter='ev', eps='ev', ev_clipped='ev', face_box='varies', metered='varies')
        self.assertEqual(len(want), 25)
        row = rules.SHOT_TABLE['shot_m1_v1']
        got = {k: g for g in rules.GROUPS + ('varies',) for k in row[g]}
        self.assertEqual({k: got.get(k) for k in want}, want)
        for world, extra in (('hdri', hdri), ('grey', grey)):
            rec = C.shot_m1(world, n_lights_built=2)
            self.assertEqual([k for k in common + extra if k not in rec], [], world)
            self.assertEqual(self.d(rec, C.shot_m1(world, n_lights_built=2)), [], world)
            self.assertEqual(self.d(rec, C.shot_m1(world, n_lights_built=3)), ['light'], world)

    def test_match_render_agrees_with_its_reference(self):
        """match:ref1 copies camera, light and ev; tier, res, slots, metered, ids follow the call."""
        ref = C.shot_m1('hdri')
        m = C.shot_m1('hdri', view='match:ref1', ref_id='ref1', matched=True, metered=False, tier='P2',
                      res=[768, 1024], spp=128, slots={'env.world': 'agent_own'}, face_key='fk9', shot_key='sk1',
                      face_px_box=[1, 2, 3, 4], projection={'mm_per_px_x': 0.2}, render_s=9.0, bust_edge=0.3,
                      face_frac_asked=0.5, resolved=False)
        self.assertEqual(self.d(ref, m, ka='reference'), [])

    def test_each_group(self):
        a = C.shot_m1('hdri')
        for k, v, g in (('env_spec_sha256', 'z' * 64, 'light'), ('hdri_md5', 'q' * 32, 'light'),
                        ('rotation_deg', 31.0, 'light'), ('wb', {'kelvin_applied': 4300.0}, 'light'),
                        ('blender_tint', 0.1, 'light'), ('held', {'centre': [0, 1.7, 0]}, 'camera'),
                        ('camera10', [0.0] * 10, 'camera'), ('view_dir', 'left34', 'camera'),
                        ('ev_meter', {'L': 0.2}, 'ev'), ('ev_offset', 0.5, 'ev'), ('ev', 1.5, 'ev')):
            self.assertEqual(self.d(a, C.shot_m1('hdri', **{k: v})), [g], k)

    def test_world_kinds_differ_in_light(self):
        self.assertEqual(self.d(C.shot_m1('hdri'), C.shot_m1('grey')), ['light'])
        self.assertEqual(self.d(C.shot_m1('hdri'), C.shot_m1('rig')), ['light'])
        self.assertEqual(self.d(C.shot_m1('hdri'), C.shot_m1('hdri', lights=C.DROP)), ['light'])   # absent != []

    def test_absent_differs_from_none(self):
        """Review R01: a key absent from one record and None in the other is a difference (fails closed)."""
        a, b = C.shot_m1('hdri', mh_env_commit=None), C.shot_m1('hdri', mh_env_commit=C.DROP)
        self.assertEqual(self.d(a, b, ka='reference'), ['light'])
        self.assertEqual(self.d(b, a), ['light'])
        self.assertEqual(self.d(C.shot_m1('hdri', ev_offset=None), C.shot_m1('hdri', ev_offset=C.DROP)), ['ev'])
        self.assertEqual(self.d(a, copy.deepcopy(a)), [])

    def test_refusal_text_carries_no_env(self):
        ref = C.img('ref1', kind='reference', shot=C.shot_m1('hdri'))
        ren = C.img('r4', shot=C.shot_m1('hdri', hdri_id='H_OTHER', env_spec={'kind': 'hdri', 'x': 2},
                                         env_spec_sha256='z' * 64, ev=0.75))
        sp = registry.spec('measure.compare_colour', C.stub_specs())
        with self.assertRaises(rules.AgentRefusal) as cm:
            rules.pre_check(sp, {'ref': [ref], 'render': [ren]})
        t = str(cm.exception)
        self.assertIn('differ in light, ev', t)
        for bad in ('H_SYNTH', 'H_OTHER', 'zzzz', 'eeee', 'kind', '0.75', '1.25', 'env_spec', 'hdri'):
            self.assertNotIn(bad, t)

    def test_new_key_or_missing_required_fails_closed(self):
        with self.assertRaises(rules.Defect):
            self.d(C.shot_m1('hdri', new_field=1), C.shot_m1('hdri', new_field=1))
        for k in ('env_spec_sha256', 'wb', 'view_dir', 'eps'):
            with self.assertRaises(rules.Defect):
                self.d(C.shot_m1('hdri', **{k: C.DROP}), C.shot_m1('hdri', **{k: C.DROP}))


class NoP3(unittest.TestCase):
    """Backend order 16 Nov ~13:50: P12 lands before P3. On a main without P3's env code a shot_m1_v1 record carries
    none of P3's s4.6 env fields: S57 refuses to compare such records (a defect naming the missing fields; never a
    comparison on a partial light group), while the no-leak layer works on them and shot_m0_v1 records (the only
    version main writes today) compare as before."""

    def d(self, a, b, groups=('camera', 'light', 'ev')):
        return rules.shot_differ('measure.compare_edit', C.img('r1', shot=a), C.img('r2', shot=b), groups)

    def test_fixture_has_no_env_fields(self):
        shot = C.shot_m1_no_p3()
        self.assertEqual([k for k in C.P3_ENV_FIELDS if k in shot], [])
        self.assertEqual(shot['version'], 'shot_m1_v1')

    def test_records_without_env_fields_fail_closed(self):
        for groups in (('light', 'ev'), ('camera', 'light', 'ev'), ('camera',)):
            with self.assertRaises(rules.Defect) as cm:
                self.d(C.shot_m1_no_p3(), C.shot_m1_no_p3(), groups)
            self.assertEqual(cm.exception.reason, 'a missing input')
            self.assertIn('record lacks light fields', cm.exception.detail)
            for k in ('colour_model', 'env_version', 'env_spec_sha256'):
                self.assertIn(k, cm.exception.detail)

    def test_one_record_without_env_fields_fails_closed(self):
        for a, b in ((C.shot_m1_no_p3(), C.shot_m1('rig')), (C.shot_m1('hdri'), C.shot_m1_no_p3())):
            with self.assertRaises(rules.Defect):
                self.d(a, b)
        for k in ('colour_model', 'env_version', 'env_spec_sha256'):
            with self.assertRaises(rules.Defect):
                self.d(C.shot_m1('rig', **{k: C.DROP}), C.shot_m1('rig'))

    def test_env_fields_as_none_compare(self):
        """A record that carries the always-present s4.6 fields as None (the M0 rig) compares normally."""
        self.assertEqual(self.d(C.shot_m1('rig'), C.shot_m1('rig')), [])
        self.assertEqual(self.d(C.shot_m1('rig'), C.shot_m1('rig', wb={'kelvin_applied': 6500.0})), ['light'])

    def test_m0_records_compare_as_before(self):
        a, b = C.img('ref1', kind='reference', shot=C.shot_m0()), C.img('r2', shot=C.shot_m0())
        self.assertEqual(rules.shot_differ('measure.compare_colour', a, b, ('light', 'ev')), [])
        self.assertEqual(rules.shot_differ('measure.compare_colour', a, C.img('r3', shot=C.shot_m0(ev=0.0)),
                                           ('light', 'ev')), ['ev'])

    def test_no_leak_layer_on_records_without_env_fields(self):
        row = rules.SHOT_TABLE['shot_m1_v1']
        shot = C.shot_m1_no_p3(unlisted_key='UNLISTED_MARK')
        self.assertEqual(rules.clear_keys(shot) & set(shot),
                         ({'version'} | set(row['camera']) | set(rules.CLEAR_VARIES)) & set(shot))
        self.assertEqual(rules.scanned_keys(shot), (set(row['light']) | set(row['ev']) |
                                                    {'slots', 'shot_key', 'face', 'unlisted_key'}) & set(shot))
        sec = rules.secret_strings({'ref': [C.img('ref1', kind='reference', shot=shot)]})
        self.assertIn('UNLISTED_MARK', sec)
        self.assertIn('studio_m0', sec)                                   # the rig's light group leaf
        self.assertEqual(rules.leak_problems({'note': 'the mesh is current'}, sec), [])
        self.assertTrue(rules.leak_problems({'note': 'lit by studio_m0'}, sec))


class MatchGroups(unittest.TestCase):
    """Review R28: each spec's S57 groups pinned (compare_shape is in cut D)."""
    PINNED = {'measure.compare_edit': ('edit', ('camera', 'light', 'ev')),
              'measure.compare_shape': ('pairs', ('camera', 'light', 'ev')),
              'measure.compare_colour': ('pair', ('light', 'ev'))}

    def test_pinned(self):
        for n, s in registry.SPECS.items():
            want = self.PINNED.get(n, (None, ()))
            self.assertEqual((s.get('shot_match'), tuple(s.get('match_groups') or ())), want, n)

    def test_compare_shape_camera_differs_refused(self):
        sp = spec('measure.compare_shape', C.stub_specs(built=C.CUT_D))
        cam = copy.deepcopy(C.shot_m1('hdri')['camera'])
        cam['lens_mm'] = 50.0
        ref = C.img('ref1', kind='reference', shot=C.shot_m1('hdri'))
        with self.assertRaises(rules.AgentRefusal) as cm:
            rules.pre_check(sp, {'refs': [ref], 'renders': [C.img('r1', shot=C.shot_m1('hdri', camera=cam))]})
        self.assertIn('differ in camera', str(cm.exception))
        rules.pre_check(sp, {'refs': [ref], 'renders': [C.img('r1', shot=C.shot_m1('hdri'))]})


class Colour(unittest.TestCase):
    """Ruling Q4: compare_colour refuses when light or ev differ."""

    def call(self, ref_over=None, ren_over=None):
        sp = spec('measure.compare_colour')
        return rules.pre_check(sp, {'ref': [C.img('ref1', kind='reference', shot=C.shot_m0(**(ref_over or {})))],
                                    'render': [C.img('r1', shot=C.shot_m0(**(ren_over or {})))]})

    def test_spec_flags(self):
        sp = spec('measure.compare_colour')
        self.assertEqual(sp['shot_match'], 'pair')
        self.assertEqual(tuple(sp['match_groups']), ('light', 'ev'))
        self.assertEqual(tuple(registry.spec('measure.compare_colour')['match_groups']), ('light', 'ev'))

    def test_light_differs_refused(self):
        with self.assertRaises(rules.AgentRefusal) as cm:
            self.call(ren_over={'light': {'rig': 'studio_b', 'world': 0.35}})
        self.assertIn('differ in light', str(cm.exception))

    def test_ev_differs_refused(self):
        with self.assertRaises(rules.AgentRefusal) as cm:
            self.call(ren_over={'ev': 0.25})
        self.assertIn('differ in ev', str(cm.exception))

    def test_white_balance_differs_refused(self):
        with self.assertRaises(rules.AgentRefusal) as cm:
            self.call(ren_over={'kelvin_applied': 4300.0})
        self.assertIn('differ in light', str(cm.exception))

    def test_camera_alone_allowed(self):
        cam = dict(C.shot_m0()['camera'], lens_mm=35.0)
        self.assertIsNone(self.call(ren_over={'camera': cam}))


class Tiers(unittest.TestCase):
    def test_p0_refused_where_ruled(self):
        for n in ('measure.compare_shape', 'measure.compare_edit', 'measure.compare_colour', 'measure.skin_colour',
                  'measure.hair', 'measure.iris_colour'):
            sp = spec(n, registry.SPECS)
            t = rules.tier_problem(sp, C.img('r3', tier='P0', shot=C.shot_m0(tier='P0')))
            self.assertIsNotNone(t, n)
            self.assertIn('P0 clay render', t)
            self.assertIsNone(rules.tier_problem(sp, C.img('r3', tier='P1')), n)
            self.assertIsNone(rules.tier_problem(sp, C.img('r3', tier='P2', shot=C.shot_m0(tier='P2'))), n)

    def test_compare_edit_p0_either_image(self):
        sp = spec('measure.compare_edit')
        for a, b in (('P0', 'P1'), ('P1', 'P0')):
            with self.assertRaises(rules.AgentRefusal):
                rules.pre_check(sp, {'image_a': [C.img('r1', tier=a, shot=C.shot_m0(tier=a))],
                                     'image_b': [C.img('r2', tier=b, shot=C.shot_m0(tier=b))]})

    def test_reference_not_tier_checked(self):
        sp = spec('measure.compare_colour')
        self.assertIsNone(rules.tier_problem(sp, C.img('ref1', kind='reference', tier='ref')))

    def test_bad_or_inconsistent_tier_fails_closed(self):
        sp = spec('measure.skin_colour')
        with self.assertRaises(rules.Defect):
            rules.tier_problem(sp, C.img('r1', tier='P9'))
        with self.assertRaises(rules.Defect):
            rules.tier_problem(sp, C.img('r1', tier='P1', shot=C.shot_m0(tier='P0')))


class Values(unittest.TestCase):
    def test_flat_exact_keys(self):
        sp = spec('measure.light')
        self.assertEqual(rules.value_problems(sp, C.stub_value('measure.light')), [])
        specs = C.stub_specs()                                   # 'extra' typed: the key list alone refuses it
        specs['measure.light']['types'] = dict(specs['measure.light']['types'], extra='num')
        v = C.stub_value('measure.light')
        v['extra'] = 1.0
        self.assertTrue(rules.value_problems(registry.spec('measure.light', specs), v))
        v = C.stub_value('measure.light')
        del v['key_el_deg']
        self.assertTrue(rules.value_problems(sp, v))
        v = C.stub_value('measure.light')
        self.assertTrue(rules.value_problems(sp, dict(reversed(list(v.items())))))

    def test_deferred_absent(self):
        specs = C.stub_specs()
        specs['measure.light']['deferred'] = ('key_fill_ratio',)
        sp = registry.spec('measure.light', specs)
        v = C.stub_value('measure.light')
        self.assertTrue(rules.value_problems(sp, v))
        del v['key_fill_ratio']
        self.assertEqual(rules.value_problems(sp, v), [])

    def test_rows(self):
        sp = spec('measure.compare_shape')
        self.assertEqual(rules.value_problems(sp, C.stub_value('measure.compare_shape')), [])
        v = C.stub_value('measure.compare_shape')
        del v['meta']
        self.assertTrue(rules.value_problems(sp, v))
        v = C.stub_value('measure.compare_shape')
        v['eye_width']['extra'] = 1
        self.assertTrue(rules.value_problems(sp, v))
        v = C.stub_value('measure.compare_shape')
        v['meta'] = {'form': 'pair'}
        self.assertTrue(rules.value_problems(sp, v))

    def test_mixed_layout_refused(self):
        sp = spec('measure.compare_shape')
        v = C.stub_value('measure.compare_shape')
        v['tier'] = 'P1'
        self.assertTrue(rules.value_problems(sp, v))
        sp = spec('measure.light')
        self.assertTrue(rules.value_problems(sp, dict(C.stub_value('measure.light'), key_az_deg={'x': 1})))

    def test_empty_or_not_dict(self):
        sp = spec('measure.light')
        for v in ({}, [], None, 'x', 1.0):
            self.assertTrue(rules.value_problems(sp, v), repr(v))

    def typed(self, t):
        specs = C.stub_specs()
        specs['measure.light']['types'] = dict(specs['measure.light']['types'], key_az_deg=t)
        return registry.spec('measure.light', specs)

    def test_cells(self):
        """Each type's good and bad cells; strings and lists still pass the path-mark, length and size checks."""
        cases = {
            'num': ((3, 2.5, -0.0), (None, True, False, '1', [1], {'a': 1}, object())),
            'num_or_none': ((None, 3, 2.5), (True, 'x', [1])),
            'bool': ((True, False), (None, 0, 1, 'true')),
            'str': (('seen', 'reading only'), (None, 1, True, 'x' * 300, C.FAKE_HOME, '/mnt/d/a', 'C:\\x', [])),
            'str_or_none': ((None, 'seen'), (1, True, C.FAKE_HOME)),
            'num_list': (([1, 2.5], [[1, 2], [3, 4]], []), ([1, None], [True], ['/tmp/x'], [[1, [2]]], 'x', None,
                                                           list(range(3000)))),
        }
        for t, (good, bad) in cases.items():
            sp = self.typed(t)
            for x in good:
                self.assertEqual(rules.value_problems(sp, dict(C.stub_value('measure.light'), key_az_deg=x)), [],
                                 (t, repr(x)[:40]))
            for x in bad:
                self.assertTrue(rules.value_problems(sp, dict(C.stub_value('measure.light'), key_az_deg=x)),
                                (t, repr(x)[:40]))
        self.assertTrue(rules.value_problems(self.typed('number'), C.stub_value('measure.light')))   # no such type

    def test_review_probes_numeric_reading(self):
        """Review MUST 1: de2000 as True, None, 'n/a' or [1, 2] is refused (cut-D compare_colour)."""
        sp = spec('measure.compare_colour', C.stub_specs(built=C.CUT_D))
        imgs = {'ref': [C.img('ref1', kind='reference')], 'render': [C.img('r1')]}
        rules.check_result(sp, C.stub_value('measure.compare_colour'), {}, imgs)
        for bad in (True, None, 'n/a', [1, 2]):
            with self.assertRaises(rules.Defect, msg=repr(bad)) as cm:
                rules.check_result(sp, C.stub_value('measure.compare_colour', de2000=bad), {}, imgs)
            self.assertEqual(cm.exception.reason, 'a malformed result')

    def test_untyped_cell_refused(self):
        specs = C.stub_specs()
        del specs['measure.light']['types']['key_az_deg']
        sp = registry.spec('measure.light', specs)
        self.assertTrue(rules.value_problems(sp, C.stub_value('measure.light')))

    def test_row_name_with_path_mark_refused(self):
        """Review NIT a: a row name under '*' is checked like a key."""
        sp = spec('measure.compare_shape')
        for name in (os.path.join(C.FAKE_HOME, 'y.png'), 'a/b', 'C:\\x', '~x'):
            v = {name: {'target_mm': 1.0, 'se_mm': 0.1}, 'meta': {'form': 'pair', 'tier': 'P1'}}
            self.assertTrue(rules.value_problems(sp, v), name)
        v = C.stub_value('measure.compare_shape')
        v['eye_width']['/mnt/x'] = 1.0
        self.assertTrue(rules.value_problems(sp, v))

    def test_types_bool_is_not_num(self):
        sp = registry.spec('measure.light', C.stub_specs())
        self.assertEqual(sp['types']['key_az_deg'], 'num')
        self.assertEqual(rules.value_problems(sp, C.stub_value('measure.light')), [])
        for bad in (True, False, None, '1'):
            self.assertTrue(rules.value_problems(sp, dict(C.stub_value('measure.light'), key_az_deg=bad)), bad)
        self.assertFalse(rules.is_num(True))
        self.assertTrue(rules.is_num(1) and rules.is_num(1.5))

    def test_measure_text_labels_are_keys(self):
        """S16: proto's measure_text prints an accepted value with every label a dict key."""
        import server as S
        for n in ('measure.light', 'measure.compare_shape', 'measure.compare_edit'):
            sp = spec(n)
            v = C.stub_value(n)
            self.assertEqual(rules.value_problems(sp, v), [])
            t = S.measure_text(n.split('.', 1)[1], v)
            if sp['layout'] == 'flat':
                for k in v:
                    self.assertIn(f'{k}=', t)
            else:
                for r, row in v.items():
                    self.assertIn(f'{r}:', t)
                    for k in row:
                        self.assertIn(k, t)


class Finite(unittest.TestCase):
    def test_nan_inf_at_any_depth(self):
        for bad in (float('nan'), float('inf'), float('-inf')):
            for v in ({'a': bad}, {'a': {'b': bad}}, {'a': [1.0, bad]}, {'a': [[1.0], [bad]]},
                      {'a': {'b': [bad]}}):
                self.assertTrue(rules.finite_problems(v), repr(v))
        self.assertEqual(rules.finite_problems({'a': 1.0, 'b': [1, 2.0], 'c': {'d': -0.0}, 'e': True}), [])

    def test_check_result_order_and_log(self):
        sp = spec('measure.light')
        with self.assertRaises(rules.Defect) as cm:
            rules.check_result(sp, dict(C.stub_value('measure.light'), key_az_deg=float('nan')), {}, {})
        self.assertEqual(cm.exception.reason, 'a non-finite result')
        with self.assertRaises(rules.Defect) as cm:
            rules.check_result(sp, C.stub_value('measure.light'), {'x': [float('inf')]}, {})
        self.assertEqual(cm.exception.reason, 'a non-finite result')
        with self.assertRaises(rules.Defect) as cm:
            rules.check_result(sp, C.stub_value('measure.light'), {'x': object()}, {})
        self.assertEqual(cm.exception.reason, 'a malformed result')
        rules.check_result(sp, C.stub_value('measure.light'), {'whole_edit': 0.3}, {})


class Posts(unittest.TestCase):
    """S15 / S14 rule post-checks."""

    def imgs(self, ta='P2', tb='P2'):
        return {'image_a': [C.img('r1', tier=ta)], 'image_b': [C.img('r2', tier=tb)]}

    def edit(self, **rows):
        v = C.stub_value('measure.compare_edit')
        for r, over in rows.items():
            v[r] = dict(v.get(r, {'reading_mm': 0.1, 'star': False, 'verdict': None}), **over)
        return v

    def test_star_at_p2_allowed(self):
        sp = spec('measure.compare_edit')
        self.assertEqual(rules.rule_problems(sp, self.edit(nose_length={'star': True}), self.imgs()), [])

    def test_no_star_at_p1_either_image(self):
        sp = spec('measure.compare_edit')
        for ta, tb in (('P1', 'P2'), ('P2', 'P1'), ('P1', 'P1')):
            p = rules.rule_problems(sp, self.edit(nose_length={'star': True}), self.imgs(ta, tb))
            self.assertTrue(p, (ta, tb))
            self.assertIn('S15', p[0])
        self.assertEqual(rules.rule_problems(sp, self.edit(nose_length={'star': False}), self.imgs('P1', 'P1')), [])

    def test_reading_only_chin_jaw(self):
        sp = spec('measure.compare_edit')
        for r in ('chin_height', 'jaw_width'):
            self.assertTrue(rules.rule_problems(sp, self.edit(**{r: {'verdict': 'seen'}}), self.imgs()), r)
            self.assertTrue(rules.rule_problems(sp, self.edit(**{r: {'star': True}}), self.imgs()), r)
            self.assertEqual(rules.rule_problems(sp, self.edit(**{r: {'verdict': 'reading only'}}), self.imgs()), [])
            self.assertEqual(rules.rule_problems(sp, self.edit(**{r: {'verdict': None}}), self.imgs()), [])

    def test_review_probes_post_rules(self):
        """Review SHOULD 3: a flat one-feature layout, Sim2-style verdict flags, and a star under another name."""
        sp = spec('measure.compare_edit')
        flat = dict(sp, layout='flat', keys=('feature', 'reading_mm', 'verdict', 'star'),
                    types={'feature': 'str', 'reading_mm': 'num', 'verdict': 'str_or_none', 'star': 'bool'})
        v = {'feature': 'chin_height', 'reading_mm': 1.2, 'verdict': 'seen', 'star': False}
        self.assertTrue(rules.rule_problems(flat, v, self.imgs()))
        specs = C.stub_specs()
        specs['measure.compare_edit'].update(layout='flat', keys=flat['keys'], types=flat['types'])
        self.assertTrue([p for p in registry.spec_problems(specs) if 'needs the rows layout' in p])
        self.assertTrue(rules.rule_problems(sp, {'chin_height': {'reading_mm': 1.0, 'seen': True, 'star': False}},
                                            self.imgs()))
        self.assertTrue(rules.rule_problems(sp, {'jaw_width': {'reading_mm': 1.0, 'not_seen_applied': True}},
                                            self.imgs()))
        self.assertTrue(rules.rule_problems(sp, {'eye_height': {'reading_mm': 1.0, 'starred': True}},
                                            self.imgs('P1', 'P1')))
        self.assertEqual(rules.rule_problems(sp, {'eye_height': {'reading_mm': 1.0, 'starred': True}},
                                             self.imgs()), [])
        self.assertTrue(rules.rule_problems(sp, {'eye_height': {'reading_mm': 1.0, 'isStarred': 1}},
                                            self.imgs('P1', 'P2')))
        self.assertEqual(rules.rule_problems(sp, {'eye_height': {'start_mm': 1.0, 'star': False}},
                                             self.imgs('P1', 'P1')), [])     # a start reading is not a star
        self.assertEqual(rules.rule_problems(sp, {'chin_height': {'reading_mm': 1.0, 'se_mm': 0.2, 'star': False,
                                                                  'verdict': None}}, self.imgs()), [])

    def test_post_rules_need_rows_with_star_and_verdict(self):
        for keys, want in (({'*': ('reading_mm', 'star', 'verdict')}, False),
                           ({'*': ('reading_mm', 'verdict')}, True),
                           ({'*': ('reading_mm', 'star')}, True)):
            specs = C.stub_specs()
            specs['measure.compare_edit'].update(keys=keys)
            got = [p for p in registry.spec_problems(specs) if 'post rule' in p]
            self.assertEqual(bool(got), want, keys)
        specs = C.stub_specs()
        specs['measure.compare_shape'].update(keys={'*': ('target_mm', 'se_mm'), 'meta': ('tier',)})
        self.assertTrue([p for p in registry.spec_problems(specs) if 'pair_form_only' in p])

    def test_whole_edit_never_printed(self):
        sp = spec('measure.compare_edit')
        for v in (self.edit(whole_edit={'reading_mm': 0.1}), self.edit(eye_height={'verdict': 'whole-edit flag'})):
            self.assertTrue(rules.rule_problems(sp, v, self.imgs()))

    def test_pair_form_only(self):
        sp = spec('measure.compare_shape')
        v = C.stub_value('measure.compare_shape')
        self.assertEqual(rules.rule_problems(sp, v, {}), [])
        v['meta']['form'] = 'abs'
        self.assertTrue(rules.rule_problems(sp, v, {}))
        del v['meta']
        self.assertTrue(rules.rule_problems(sp, v, {}))

    def test_specs_carry_the_posts(self):
        self.assertEqual(set(registry.spec('measure.compare_edit')['post']),
                         {'no_star_at_p1', 'reading_only', 'whole_edit_logged'})
        self.assertEqual(tuple(registry.spec('measure.compare_shape')['post']), ('pair_form_only',))


class NoLeakRules(unittest.TestCase):
    def test_hidden_keys(self):
        """Review MUST 2: a whitelist. In clear: version, the camera group and CLEAR_VARIES; all else hidden."""
        row = rules.SHOT_TABLE['shot_m1_v1']
        self.assertEqual(rules.CLEAR_VARIES, ('view', 'tier', 'res', 'projection', 'face_px_box', 'face_box', 'clay'))
        shot = C.shot_m1(slots={'kelvin': 4321.5, 'tint_offset': 7.25, 'ev': 1.375}, shot_key='sk', face={'x': 1},
                         clay=False)
        hidden = rules.hidden_keys(shot)
        clear = set(shot) - hidden
        self.assertEqual(clear, ({'version'} | set(row['camera']) | set(rules.CLEAR_VARIES)) & set(shot))
        for k in ('slots', 'shot_key', 'face', 'ref_id', 'matched', 'metered') + row['light'] + row['ev']:
            if k in shot:
                self.assertIn(k, hidden, k)
        self.assertTrue(set(row['light']) & set(shot) <= hidden)
        self.assertEqual(rules.hidden_keys(dict(C.shot_m1(), brand_new_key=1)) - hidden, {'brand_new_key'})
        self.assertEqual(rules.hidden_keys({'version': 'shot_m9_v1', 'a': 1, 'b': 2}), {'a', 'b'})
        self.assertEqual(rules.hidden_keys(C.shot_m0()), set(C.shot_m0()) - {'version'} - set(
            rules.SHOT_TABLE['shot_m0_v1']['camera']) - set(rules.CLEAR_VARIES))
        self.assertEqual(rules.hidden_keys(None), set())

    def test_scanned_keys(self):
        """Review round 2, SHOULD A: the scan covers the light and ev groups, slots, shot_key, face and unlisted keys;
        the other varies keys stay tokens (hidden_keys) but are not scanned."""
        row = rules.SHOT_TABLE['shot_m1_v1']
        shot = C.shot_m1('hdri', bust_edge={'mesh': 'current'}, h3={'band_source': 'registration', 'zone': 'margin'},
                         face={'library': 'L'}, unlisted_key='U')
        sk = rules.scanned_keys(shot)
        self.assertEqual(sk, (set(row['light']) | set(row['ev']) | {'slots', 'shot_key', 'face', 'unlisted_key'})
                         & set(shot))
        for k in ('bust_edge', 'h3', 'mode', 'denoiser', 'mask_source', 'render_build', 'template', 'parts'):
            self.assertNotIn(k, sk, k)
            self.assertIn(k, rules.hidden_keys(shot), k)                    # still a token
        self.assertEqual(rules.scanned_keys({'version': 'shot_m9_v1', 'a': 1, 'b': 2}), {'a', 'b'})
        self.assertEqual(rules.scanned_keys(None), set())
        ref = C.img('ref1', kind='reference', shot=dict(shot, mode='rebuild'))
        sec = rules.secret_strings({'ref': [ref]})
        for w in ('current', 'registration', 'margin', 'rebuild', 'OPENIMAGEDENOISE'):
            self.assertNotIn(w, sec, w)
        self.assertIn('H_SYNTH', sec)
        self.assertEqual(rules.leak_problems({'f_current_mm': 1.0, 'note': 'registration margin'}, sec), [])

    def test_secret_strings_leaf_values_only(self):
        """Review NIT b: record key names are not secrets (a value labelled 'lights' is not a leak)."""
        ref = C.img('ref1', kind='reference', shot=C.shot_m1('hdri', lights=[{'kind_name': 'KEYLIGHT_SYN'}]))
        sec = rules.secret_strings({'ref': [ref]})
        for k in ('lights', 'kelvin_applied', 'kind_name', 'stats_label'):
            self.assertNotIn(k, sec)
        self.assertIn('KEYLIGHT_SYN', sec)
        self.assertEqual(rules.leak_problems({'key_az_deg': 1.0, 'lights': 'two lights'}, sec), [])

    def test_any_token_refused(self):
        """Review NIT c: any h:<32 hex> string is refused, whichever call made it."""
        tok = 'h:' + '0123456789abcdef' * 2
        self.assertTrue(rules.leak_problems({'a': f'x {tok} y'}, set()))
        self.assertTrue(rules.leak_problems(f'text {tok}', set()))
        self.assertEqual(rules.leak_problems({'a': 'h:0123'}, set()), [])

    def test_secret_strings_from_refs_and_matches_only(self):
        ref = C.img('ref1', kind='reference', shot=C.shot_m1(hdri_id='H_REF_ID', stats_label='LABEL_REF'))
        own = C.img('r2', shot=C.shot_m1(hdri_id='H_OWN_ID'))
        match = C.img('r3', view='match:ref1', shot=C.shot_m1(hdri_id='H_MATCH', view='match:ref1', matched=True))
        sec = rules.secret_strings({'a': [ref], 'b': [own], 'c': [match]}, tokens=['h:' + 'a' * 32, 'h:x'])
        for x in ('H_REF_ID', 'LABEL_REF', 'H_MATCH', 'h:' + 'a' * 32):
            self.assertIn(x, sec)
        self.assertNotIn('H_OWN_ID', sec)
        self.assertNotIn('h:x', sec)                                       # shorter than SECRET_MIN

    def test_leak_problems(self):
        sec = {'H_REF_ID'}
        self.assertEqual(rules.leak_problems({'a': 1.0, 'b': 'seen'}, sec), [])
        self.assertTrue(rules.leak_problems({'a': 'x H_REF_ID y'}, sec))
        self.assertTrue(rules.leak_problems({'r': {'note': ['H_REF_ID']}}, sec))
        self.assertTrue(rules.leak_problems({'H_REF_ID': 1.0}, sec))      # a key too
        self.assertTrue(rules.leak_problems('text H_REF_ID', sec))
        self.assertEqual(rules.leak_problems({'a': 'H_REF_ID'}, set()), [])
        self.assertNotIn('H_REF_ID', ' '.join(rules.leak_problems({'a': 'H_REF_ID'}, sec)))


class Texts(unittest.TestCase):
    def test_defect_text_fixed(self):
        t = rules.defect_text('measure.light', 'a non-finite result', 'd3')
        self.assertEqual(t, 'measure.light: the measure service could not measure this (a non-finite result; ref d3);'
                            ' nothing was measured')
        self.assertEqual(rules.Defect('made up words').reason, 'a malformed result')

    def test_clean_text(self):
        self.assertEqual(rules.clean_text('  no face found in r3 '), 'no face found in r3')
        for bad in ('', None, 3, 'see ' + C.FAKE_HOME, 'file a.png'):
            with self.assertRaises(rules.Defect):
                rules.clean_text(bad)


if __name__ == '__main__':
    unittest.main()
