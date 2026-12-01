"""r2/tests/test_oracle_score.py (package R2h-a): oracle_r2's score_fn under the 09:17 rulings and N1, on
reward_v2 as pinned (byte-identical). Pure.

    R2_TEST_TMP=/var/tmp/<ext4 folder> nice -n 19 ~/venvs/chargen-model/bin/python -I -B \\
        design/primitives/r2/tests/test_oracle_score.py [--shuffle SEED] [--split] [-k PATTERN]
"""
import importlib.util
import os
import sys

_spec = importlib.util.spec_from_file_location('r2_testlib', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                          'r2_testlib.py'))
T = importlib.util.module_from_spec(_spec)
sys.modules['r2_testlib'] = T
_spec.loader.exec_module(T)
T.require_lfm3()           # r2 loads only with the LFM3 tokenizer and chat template

(S,) = T.load_r2('r2.oracle_score')
RW = S.RW


def base(**over):
    d = dict(submitted=True, rebuild_ok=True, rebuild_equals_live=True, guard_refused_at_submit=False, tokens=12000,
             turns=10, turn_cap=20, wall_s=100.0, wall_cap_s=900.0, e_start=6.6, e_final=5.6, s_look=0.4)
    d.update(over)
    return d


def task(tid='t1', target=None):
    return {'task_id': tid, 'target': target or tid}


def att(tid='t1', target=None):
    return {'task': task(tid, target), 'attempt_id': tid + '_g0'}


def target_of(x):
    return (x['task'] if 'task' in x else x)['target']


def fn(inputs, gains=None, mode='r3a', tasks=None, **kw):
    gains = {'t1': 1.0} if gains is None else gains
    tasks = [task(t) for t in gains] if tasks is None else tasks
    return S.make_score_fn(lambda a, s, e: inputs, gains, tasks, target_of, mode, frozen=False, **kw)


def run(target, ok, e0, e1, **over):
    return dict({'target': target, 'ok': ok, 'e_start': e0, 'e_final': e1, 'oracle': S.VERSION,
                 'tables_standin': False, 'metric': S.METRIC}, **over)


class TestR3aScore(T.Base):
    def test_empty_task_list_is_refused(self):
        """N5 of the fix1b check: tasks=[] would pass the unscored check vacuously."""
        with self.assertRaisesRegex(ValueError, 'empty'):
            fn({'x': 1}, tasks=[])

    def test_scalar_is_reward_v2_with_s_hair_zero(self):
        out = fn(base())(att(), None, None)
        want = RW.reward(dict(base(), s_hair=0.0, makeup_extra=0, oracle_gain_mm=1.0), 0.90)
        self.assertEqual(out['scalar'], want['R'])
        self.assertEqual(out['parts']['terms']['hair'], 0.0)
        self.assertEqual(out['parts']['terms']['shape'], RW.clip((6.6 - 5.6) / 0.90))
        self.assertTrue(out['success'])

    def test_s_fixed_and_delta_are_the_pinned_values(self):
        self.assertEqual((S.S_FIXED_MM_R3A, S.DELTA_MM_R3A), (0.90, 0.5))
        self.assertEqual(RW.S_FIXED_MM['pair'], 0.90)
        self.assertEqual(RW.DELTA_MM, 0.5)
        out = fn(base(e_start=6.0, e_final=5.1))(att(), None, None)
        self.assertAlmostEqual(out['parts']['terms']['shape'], 1.0)
        out = fn(base(), gains={'t1': 0.49})(att(), None, None)
        self.assertNotIn('shape', out['parts']['terms'])                 # gain under DELTA_MM drops the shape term

    def test_r3a_refuses_a_nonzero_s_hair(self):
        with self.assertRaisesRegex(ValueError, 's_hair'):
            fn(base(s_hair=0.3))(att(), None, None)
        self.assertIsNotNone(fn(base(s_hair=0.0))(att(), None, None)['scalar'])

    def test_other_modes_need_s_hair(self):
        with self.assertRaisesRegex(ValueError, 'refused at construction'):
            fn(base(), mode='r3')
        f = fn(base(), mode='r3', provides=('s_hair',))
        with self.assertRaisesRegex(KeyError, 's_hair'):
            f(att(), None, None)
        out = fn(base(s_hair=0.5), mode='r3', provides=('s_hair',))(att(), None, None)
        self.assertEqual(out['parts']['terms']['hair'], 0.5)
        with self.assertRaises(ValueError):
            fn(base(), mode='r2')

    def test_makeup_extra_is_zero(self):
        with self.assertRaises(AssertionError):
            fn(base(makeup_extra=1))(att(), None, None)
        self.assertEqual(fn(base(makeup_extra=0))(att(), None, None)['parts']['p_makeup'], 0.0)

    def test_nonfinite_inputs_give_none(self):
        """N1: a NaN or inf input or R is no score (None), counted, never passed on."""
        for k in ('e_final', 's_look', 'tokens'):
            for v in (float('nan'), float('inf'), float('-inf')):
                with self.subTest(key=k, v=v):
                    f = fn(base(**{k: v}))
                    out = f(att(), None, None)
                    self.assertIsNone(out['scalar'])
                    self.assertIn('N1', out['parts']['why'])
                    self.assertEqual(len(f.report()['nonfinite']), 1)
        with self.assertRaises(ValueError):
            fn(base(), gains={'t1': float('nan')})

    def test_targets_without_a_gain_are_filtered_out_and_counted(self):
        """SHOULD 11: tasks whose target has no gain leave the task list (counted); an unfiltered list is refused."""
        tasks = [task('t1'), task('t2'), task('t3', 't1')]
        kept, dropped, rep = S.filter_tasks(tasks, {'t2': 1.0}, target_of)
        self.assertEqual([t['task_id'] for t in kept], ['t2'])
        self.assertEqual([t['task_id'] for t in dropped], ['t1', 't3'])
        self.assertEqual(rep, {'n_tasks': 3, 'n_dropped_tasks': 2, 'dropped_targets': ['t1']})
        with self.assertRaisesRegex(ValueError, 'filter_tasks'):
            fn(base(), gains={'t2': 1.0}, tasks=tasks)
        f = fn(base(), gains={'t2': 1.0}, tasks=kept)
        self.assertIsNotNone(f(att('t2'), None, None)['scalar'])
        with self.assertRaises(KeyError):
            f(att('t1'), None, None)

    def test_gains_are_keyed_by_target_and_target_of_is_required(self):
        f = fn(base(), gains={'face_a': 1.0}, tasks=[task('x1', 'face_a'), task('x2', 'face_a')])
        self.assertEqual(f(att('x2', 'face_a'), None, None)['parts']['oracle_gain_mm'], 1.0)
        for bad in (None, 'target'):
            with self.subTest(target_of=bad):
                with self.assertRaisesRegex(ValueError, 'target_of'):
                    S.make_score_fn(lambda a, s, e: base(), {'t1': 1.0}, [task('t1')], bad, frozen=False)

    def test_no_wall_cap_is_allowed(self):
        """NIT: wall_cap_s = +inf means no cap (reward_v2 compares wall_s <= it); -inf, NaN and an infinite wall_s
        are N1."""
        out = fn(base(wall_cap_s=float('inf')))(att(), None, None)
        self.assertEqual(out['scalar'], fn(base())(att(), None, None)['scalar'])
        self.assertTrue(out['success'])
        for over in ({'wall_cap_s': float('-inf')}, {'wall_cap_s': float('nan')},
                     {'wall_s': float('inf'), 'wall_cap_s': float('inf')}, {'turn_cap': float('inf')}):
            with self.subTest(over=over):
                self.assertIsNone(fn(base(**over))(att(), None, None)['scalar'])

    def test_numpy_scalars_count_and_bools_and_text_do_not(self):
        """NIT: finite() takes numpy number scalars; numpy bools and numeric text are N1 (no score)."""
        import numpy as np
        out = fn(base(e_final=np.float64(5.6), tokens=np.int64(12000), s_look=np.float32(0.4)))(att(), None, None)
        self.assertAlmostEqual(out['scalar'], fn(base())(att(), None, None)['scalar'], places=6)
        for bad in (np.bool_(True), '12000', True):
            with self.subTest(bad=repr(bad)):
                try:
                    out = fn(base(tokens=bad))(att(), None, None)
                except Exception as e:                  # noqa: BLE001 - a raise is a failure here (P25: kills by reason)
                    self.fail(f'{type(e).__name__}: a bool or numeric text is N1, never a raise')
                self.assertIsNone(out['scalar'])
                self.assertIn('N1', out['parts']['why'])
        self.assertTrue(S.finite(np.float32(1.0)) and S.finite(np.int64(2)))
        self.assertFalse(any(S.finite(x) for x in (np.bool_(True), '1.0', np.float64('nan'), None)))

    def test_missing_input_fails_closed(self):
        d = base()
        del d['e_final']
        with self.assertRaises(KeyError):
            fn(d)(att(), None, None)

    def test_invalid_episode_scores_r_fail(self):
        out = fn(base(submitted=False))(att(), None, None)
        self.assertEqual(out['scalar'], RW.R_FAIL)
        self.assertFalse(out['success'])

    def test_validity_before_n1(self):
        """P25 item 5: an invalid episode scores R_FAIL even when its reward terms are None or
        non-finite (it has no e_final or s_look to give); a valid one with such a term is N1 (None); a non-finite
        validity input is N1 unless a flag already makes the episode invalid (P25 review NIT 3: then R_FAIL)."""
        f = None
        for over in ({'submitted': False}, {'rebuild_ok': False}, {'rebuild_equals_live': False},
                     {'guard_refused_at_submit': True}, {'tokens': 40000}, {'turns': 21}, {'wall_s': 901.0}):
            for k in ('e_start', 'e_final', 's_look'):
                for v in (None, float('nan')):
                    with self.subTest(over=over, key=k, v=v):
                        f = fn(base(**dict(over, **{k: v})))
                        out = f(att(), None, None)
                        self.assertEqual(out['scalar'], RW.R_FAIL)
                        self.assertFalse(out['success'])
                        self.assertEqual(f.report()['nonfinite'], [])
                        self.assertNotIn('N1', str(out['parts'].get('why')))
        for k in ('e_start', 'e_final', 's_look'):
            with self.subTest(valid_key=k):
                f = fn(base(**{k: None}))
                try:
                    out = f(att(), None, None)
                except Exception as e:                  # noqa: BLE001 - a raise is a failure here (kills by reason)
                    self.fail(f'{type(e).__name__}: a missing reward input of a valid episode is N1, never a raise')
                self.assertIsNone(out['scalar'])
                self.assertIn('N1', out['parts']['why'])
                self.assertEqual(f.report()['nonfinite'], [('t1', [k])])
        for k in ('tokens', 'turns', 'turn_cap', 'wall_s'):
            for v in (float('nan'), float('inf'), float('-inf')):
                for over in ({'submitted': False}, {'rebuild_ok': False}, {'rebuild_equals_live': False},
                             {'guard_refused_at_submit': True}):
                    with self.subTest(flag_invalid=over, validity_key=k, v=v):   # P25 review NIT 3
                        f = fn(base(**dict(over, **{k: v})))
                        out = f(att(), None, None)
                        self.assertEqual((out['scalar'], out['success']), (RW.R_FAIL, False))
                        self.assertEqual(f.report()['nonfinite'], [])
                        self.assertEqual(out['parts']['why'], RW.validity(base(**over))[1])
                with self.subTest(flags_valid=True, validity_key=k, v=v):     # validity cannot be decided: N1
                    out = fn(base(**{k: v}))(att(), None, None)
                    self.assertIsNone(out['scalar'])
                    self.assertIn('N1', out['parts']['why'])

    def test_no_hair_value_is_report_only(self):
        out = fn(base())(att(), None, None)
        w = {'shape': 0.2, 'look': 0.48}
        tot = sum(w.values())
        want = RW.clip(w['shape'] / tot * RW.clip(1.0 / 0.9) + w['look'] / tot * 0.4)
        self.assertAlmostEqual(out['parts']['r_no_hair'], want)
        self.assertNotAlmostEqual(out['scalar'], out['parts']['r_no_hair'])

    def test_report_only_outcomes_do_not_move_the_score(self):
        a = fn(base())(att(), None, None)
        b = fn(base(light_diff_az_deg=40.0, pose_diff_yaw_deg=9.0))(att(), None, None)
        self.assertEqual(a['scalar'], b['scalar'])
        self.assertEqual(b['parts']['report_only'], {'light_diff_az_deg': 40.0, 'pose_diff_yaw_deg': 9.0})


class TestPins(T.Base):
    def test_sha_pin(self):
        old = S.REWARD_V2_SHA256
        try:
            S.REWARD_V2_SHA256 = '0' * 64
            with self.assertRaisesRegex(RuntimeError, 'not the pinned'):
                fn(base())
            S.REWARD_V2_SHA256 = S.reward_v2_sha256()
            fn(base())
            S.REWARD_V2_SHA256 = None
            with self.assertRaisesRegex(RuntimeError, 'has not pinned'):
                S.make_score_fn(lambda a, s, e: base(), {'t1': 1.0}, [task()], target_of, frozen=True)
        finally:
            S.REWARD_V2_SHA256 = old

    def test_sha_is_pinned_to_the_d3e9a27_blob(self):
        """SHOULD 8: the pin is set (not None) and matches the file."""
        self.assertEqual(S.REWARD_V2_SHA256, '9535ff81f54292a0f731d808c3952b4f8413fb8ec16946dcfe24311176eeae66')
        self.assertEqual(S.reward_v2_sha256(), S.REWARD_V2_SHA256)

    def test_moved_reward_constants_are_refused(self):
        """SHOULD 8: a reward_v2 whose S_FIXED_MM pair or DELTA_MM moved is refused, even with the sha."""
        old_d, old_s = RW.DELTA_MM, dict(RW.S_FIXED_MM)
        try:
            RW.DELTA_MM = 0.4
            with self.assertRaisesRegex(RuntimeError, 'constants moved'):
                fn(base())
            RW.DELTA_MM = old_d
            RW.S_FIXED_MM['pair'] = 1.0
            with self.assertRaisesRegex(RuntimeError, 'constants moved'):
                fn(base())
        finally:
            RW.DELTA_MM = old_d
            RW.S_FIXED_MM.clear()
            RW.S_FIXED_MM.update(old_s)
        fn(base())

    def test_frozen_default_reads_the_inputs_mode(self):
        """SHOULD 9: make_score_fn(frozen=None) asks r2_inputs for the mode."""
        old_sum, old_pin = S.INP.summary, S.REWARD_V2_SHA256
        try:
            S.REWARD_V2_SHA256 = None
            S.INP.summary = lambda: {'mode': 'frozen'}
            with self.assertRaisesRegex(RuntimeError, 'has not pinned'):
                S.make_score_fn(lambda a, s, e: base(), {'t1': 1.0}, [task()], target_of)
            S.INP.summary = lambda: {'mode': 'dev'}
            S.make_score_fn(lambda a, s, e: base(), {'t1': 1.0}, [task()], target_of)
        finally:
            S.INP.summary, S.REWARD_V2_SHA256 = old_sum, old_pin

    def test_reward_v2_is_the_committed_file(self):
        """R-4: byte-identical to d3e9a27's serverlib/reward_v2.py (git's blob of the file, read without a lock)."""
        import subprocess
        prim = os.path.dirname(T.R2)
        r = subprocess.run(['git', '-C', prim, 'show', 'd3e9a27:./serverlib/reward_v2.py'], capture_output=True,
                           env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'), timeout=60)
        if r.returncode:
            self.skipTest('needs commit d3e9a27 of the private history: git cannot read its serverlib/reward_v2.py '
                          'in this repository')
        with open(RW.__file__, 'rb') as f:
            self.assertEqual(f.read(), r.stdout)


class TestGains(T.Base):
    def test_median_per_target_and_exclusions(self):
        runs = [run('a', True, 6.0, 5.0), run('a', True, 6.0, 4.0), run('a', True, 6.0, 5.5),
                run('a', False, 6.0, 0.0), run('b', False, 6.0, 5.0), run('c', True, 6.0, float('nan')),
                run('d', True, 5.0, 4.2)]
        gains, excluded, rep = S.oracle_gains(runs, frozen=False)
        self.assertEqual(gains, {'a': 1.0, 'd': 5.0 - 4.2})
        self.assertEqual(excluded, ['b', 'c'])
        self.assertEqual(rep['n_targets'], 4)
        self.assertEqual(rep['n_excluded_targets'], 2)
        self.assertEqual(rep['n_foreign_runs'], 0)
        self.assertAlmostEqual(rep['median_gain_mm'], (1.0 + 0.8) / 2)

    def test_only_this_oracle_with_pinned_tables_in_the_metric_counts(self):
        """SHOULD 10: a run of another oracle version, with stand-in tables or in another metric gives no gain
        (dropped and counted); frozen mode refuses it."""
        runs = [run('a', True, 6.0, 5.0), run('a', True, 6.0, 1.0, oracle='oracle_r2 r3a.1'),
                run('a', True, 6.0, 1.0, tables_standin=True), run('a', True, 6.0, 1.0, metric='p50_mm'),
                run('z', True, 6.0, 1.0, tables_standin=None)]
        gains, excluded, rep = S.oracle_gains(runs, frozen=False)
        self.assertEqual(gains, {'a': 1.0})
        self.assertEqual(excluded, ['z'])
        self.assertEqual(rep['n_foreign_runs'], 4)
        for r in runs[1:]:
            with self.subTest(run=r):
                with self.assertRaisesRegex(ValueError, 'frozen'):
                    S.oracle_gains([runs[0], r], frozen=True)
        S.oracle_gains(runs[:1], frozen=True)
        old = S.INP.summary
        try:
            S.INP.summary = lambda: {'mode': 'frozen'}
            with self.assertRaisesRegex(ValueError, 'frozen'):
                S.oracle_gains(runs)
        finally:
            S.INP.summary = old

    def test_refuse_constant(self):
        ok = {'do_nothing': {'a': -0.1, 'b': 0.0, 'c': 0.2}, 'oracle_r2': {'a': 0.5, 'b': 0.4, 'c': 0.1}}
        self.assertEqual(S.refuse_constant(ok), [])
        const = {'do_nothing': {'a': 0.3, 'b': 0.3}, 'oracle_r2': {'a': 0.3, 'b': 0.3}}
        self.assertEqual(len(S.refuse_constant(const)), 2)
        one = {'do_nothing': {'a': -0.1, 'b': 0.5}, 'oracle_r2': {'a': 0.5, 'b': 0.4}}
        self.assertEqual(len(S.refuse_constant(one)), 1)
        self.assertEqual(S.refuse_constant({'x': {'a': float('nan')}}), ['no finite score at all'])


if __name__ == '__main__':
    sys.exit(T.main(sys.modules[__name__]))
