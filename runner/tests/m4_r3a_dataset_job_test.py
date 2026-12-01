"""P26b: runner/r3a_dataset_job.py, the box side of R3a dataset mode.

  - the start adapter (P24c's form, relayed 17 Nov): small and full, on a box root; every refusal; a laptop path on a
    box refuses; run_config() builds cfg.start_face's state on the box;
  - the job on fakes of P24c's and P25's runner parts: each class (written, void, refused, harness) and its outcome
    lines, job_report.json's files, planned stops (stop file, hold budget), every set-up refusal;
  - classify(): the order, and that no reward or timing value changes a class;
  - OracleStep on the REAL step API (runner/episode.py run_episode, mode 'dev', the fake scene process on Sim2): the
    small path, a failed cell, and the full path's last results equal oracle_ports.last_result over the turn log.

    TMPDIR=/var/tmp/p26b_tmp nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_dataset_job_test.py
"""
import copy
import json
import os
import re
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import m4_r3a_small_start_test as SS  # noqa: E402  (first: PB sets the fake ledger path before split_guard loads)
import runner.r3a_dataset_job as J  # noqa: E402
import r3a_dataset_fakes as FK  # noqa: E402
from testneeds import needs_lfm3  # noqa: E402  (common.py, which some classes import in setUp, skips without it too)

BASE = tempfile.mkdtemp(prefix='p26b_job_')


def tearDownModule():
    shutil.rmtree(BASE, ignore_errors=True)


class Case(unittest.TestCase):
    DRY = True

    def setUp(self):
        self.tmp = tempfile.mkdtemp(dir=BASE)
        self.FX = FK.Fixture(self.tmp)
        FK.synthetic_d(self, J, self.tmp)              # M3: a laptop job's --out and detail logs on (a synthetic) D:
        self.O, self.TB = FK.make_oracle(self.tmp)
        with open(self.O.__file__, 'rb') as f:
            self.osha = FK.sha(f.read())

    def items(self, n_small=2, n_full=1):
        out = [self.FX.item_of_full(self.FX.full_entry(10 + i, i)) for i in range(n_full)]
        out += [self.FX.item_of_small(self.FX.small_row(i, index=i)) for i in range(n_small)]
        return out

    def batch(self, items, run_id=None, dry=None, **over):
        dry = self.DRY if dry is None else dry
        run = run_id or ('r3a-dry-t1.b1' if dry else 'r3a-ds250-t1.b1')
        d = os.path.join(self.tmp, 'batch')
        os.makedirs(d, exist_ok=True)
        lines = [J.canon(it).encode() for it in items]
        b = {'version': J.VERSION, 'dataset_run_id': run.rsplit('.b', 1)[0], 'run_id': run, 'k': 1, 'mode': 'r3a',
             'dry_run': dry, 'model': J.model_of(self.osha), 'seed': 7, 'licence_tag': FK.TAG, 'plan_sha256': 'c' * 64,
             'oracle': {'version': FK.ORACLE_VERSION, 'sha256': self.osha, 'frozen_required': not dry},
             'run_config': self.FX.rc_here(J), 'final_plan': {'eval_shot': [self.FX.eval_shot['path'],
                                                                             self.FX.eval_shot['sha256']],
                                                              'targets': [self.FX.target['path'],
                                                                          self.FX.target['sha256']]},
             'stage': self.FX.stage(), 'expected_s': {'full': 100.0, 'small': 10.0}, 'pins_file': None,
             'code': J.code_shas(),
             'tasks': [{'task_id': it['task_id'], 'attempt': 1, 'item_sha256': J.sha256_bytes(ln)}
                       for it, ln in zip(items, lines)]}
        b.update(over)
        with open(os.path.join(d, J.BATCH_NAME), 'w') as f:
            json.dump(b, f)
        with open(os.path.join(d, J.ITEMS_NAME), 'wb') as f:
            f.write(b''.join(ln + b'\n' for ln in lines))
        return d

    def job(self, items, api=None, stage_root=None, budget_s=None, batch_kw=None, out='out', clock=None, box=False):
        d = self.batch(items, **(batch_kw or {}))
        api, beh = (api, None) if api is not None else FK.make_api(J)
        j = FK.job(J, d, os.path.join(self.tmp, out), stage_root or self.FX.L, api=api, budget_s=budget_s,
                  oracle_mod=(self.O, self.TB), clock=clock, box=box)
        return j, beh

    def lines(self, j):
        with open(os.path.join(j.job_dir, J.OUTCOMES)) as f:
            return [json.loads(x) for x in f]

    def report(self, j):
        with open(os.path.join(j.job_dir, J.JOB_REPORT)) as f:
            return json.load(f)


# ================================================================= the start adapter
class TestStartAdapter(Case):
    def setUp(self):
        super().setUp()
        self.its = self.items(n_small=1, n_full=1)
        rc = self.FX.rc_here(J)                        # stages the shot records before the box copy
        self.B = self.FX.box_copy()
        self.rc_box = J.run_config({'run_config': rc, 'stage': self.FX.stage(), 'mode': 'r3a', 'dry_run': True},
                                   self.B)

    def adapt(self, it, rc=None, root=None):
        return J.start_adapter(it, rc or self.rc_box, self.FX.stage(), root or self.B, 'r3a')

    def adapted(self, it):
        """adapt(it), whose refusal is a test failure (the item must adapt)."""
        try:
            return self.adapt(it)
        except J.JobError as e:
            self.fail(f'refused: {str(e)[:200]}')

    def test_small_start_rides_in_the_spec_from_the_box_root(self):
        it = self.its[1]
        spec = self.adapted(it)
        pid = it['spec']['meta']['person_id']
        self.assertEqual(spec.get('start_face'), it['start']['face'])
        self.assertEqual(spec.get('start_state'), os.path.join(self.B, self.FX.blk_rel, pid, 'state.json'))
        self.assertNotIn('start_seed', spec)
        self.assertNotIn('refs', spec)
        self.assertEqual({k: v for k, v in spec.items() if k not in ('start_face', 'start_state')}, it['spec'])

    def test_full_start_and_refs_from_the_box_root(self):
        it = self.its[0]
        spec = self.adapted(it)
        self.assertEqual(spec.get('start_face'), it['start']['face'])
        self.assertEqual(spec.get('start_seed'), it['start']['seed'])
        self.assertNotIn('start_state', spec)
        self.assertTrue(all(r['file'].startswith(self.B + '/') for r in spec['refs']))
        self.assertEqual([r['image_sha256'] for r in spec['refs']], [r['image_sha256'] for r in it['spec']['refs']])

    def test_run_config_builds_the_pool_state_on_the_box(self):
        self.assertEqual(self.rc_box['start_face']['state'], os.path.join(self.B, self.FX.pool_rel))
        self.assertTrue(self.rc_box['people_table'].startswith(self.B + '/'))
        self.assertTrue(self.rc_box['template'].startswith('mh:' + self.B + '/'))
        self.assertIs(self.rc_box['dry_run'], True)

    def test_the_shot_records_on_the_box(self):
        sr = self.rc_box['shot_records']
        self.assertEqual(sr['path'], os.path.join(self.B, 'shots', 'shot_records.jsonl'))
        with open(sr['path'], 'rb') as f:
            self.assertEqual(FK.sha(f.read()), sr['sha256'])
        rc = self.FX.rc_here(J)
        for name, bad, want in (
                ('absent', None, 'shot_records is {path, sha256}'),
                ('another sha', dict(rc['shot_records'], sha256='0' * 64), 'the shot records: not at its sha256'),
                ('not staged', dict(rc['shot_records'], path=os.path.join(self.tmp, 'x.jsonl')), 'not under')):
            with self.subTest(name):
                try:
                    J.run_config({'run_config': dict(rc, shot_records=bad), 'stage': self.FX.stage(), 'mode': 'r3a',
                                  'dry_run': True}, self.B)
                except J.JobError as e:
                    self.assertIn(want, str(e))
                except Exception as e:                  # noqa: BLE001 - only a JobError is a refusal
                    self.fail(f'{type(e).__name__}: {e}')
                else:
                    self.fail('not refused')
        dev = {k: v for k, v in rc.items() if k not in ('shot_records', 'start_face')}
        self.assertNotIn('shot_records', J.run_config({'run_config': dev, 'stage': self.FX.stage(), 'mode': 'dev',
                                                       'dry_run': False}, self.FX.L))

    def test_a_box_job_takes_the_template_from_the_env(self):
        batch = {'run_config': self.FX.rc_here(J), 'stage': self.FX.stage(), 'mode': 'r3a', 'dry_run': True}
        t = 'mh:/root/m1v2/mh/template/mh01'
        got = J.run_config(batch, self.B, box=True, env={J.BOX_TEMPLATE_ENV: t})
        self.assertEqual(got['template'], t)
        self.assertEqual({k: v for k, v in got.items() if k != 'template'},
                         {k: v for k, v in self.rc_box.items() if k != 'template'})
        self.assertTrue(self.rc_box['template'].startswith('mh:' + self.B + '/'))      # the laptop form: staged
        for name, env, want in (
                ('unset', {}, 'is not set'), ('empty', {J.BOX_TEMPLATE_ENV: ''}, 'is not set'),
                ('sim', {J.BOX_TEMPLATE_ENV: 'sim:/root/x'}, 'mh:<absolute folder>'),
                ('relative', {J.BOX_TEMPLATE_ENV: 'mh:root/x'}, 'mh:<absolute folder>'),
                ('not normal', {J.BOX_TEMPLATE_ENV: 'mh:/root/../x'}, 'mh:<absolute folder>'),
                ('trailing slash', {J.BOX_TEMPLATE_ENV: 'mh:/root/x/'}, 'mh:<absolute folder>')):
            with self.subTest(name), self.assertRaisesRegex(J.JobError, want):
                J.run_config(batch, self.B, box=True, env=env)
        with self.assertRaisesRegex(J.JobError, 'set on this machine'):              # a laptop job with it set
            J.run_config(batch, self.B, env={J.BOX_TEMPLATE_ENV: t})

    def test_a_laptop_path_refuses_on_the_box(self):
        it = copy.deepcopy(self.its[0])
        it['spec']['refs'][0]['file'] = os.path.join(self.tmp, 'elsewhere', 'ref1.png')     # not under the stage root
        with self.assertRaisesRegex(J.JobError, 'outside the stage root'):
            self.adapt(it)
        rc = self.FX.rc_here(J)
        rc['people_table'] = os.path.join(self.tmp, 'laptop_only.jsonl')
        with self.assertRaisesRegex(J.JobError, 'outside the stage root'):
            J.run_config({'run_config': rc, 'stage': self.FX.stage(), 'mode': 'r3a', 'dry_run': True}, self.B)
        it = copy.deepcopy(self.its[1])                       # the registry path names another folder than the block's
        pid = it['spec']['meta']['person_id']
        it['start']['registry_entry'][pid]['path'] = os.path.join(self.tmp, 'other', pid, 'state.json')
        with self.assertRaisesRegex(J.JobError, 'state.json'):
            self.adapt(it)
        out = os.path.join(self.tmp, 'outside_stage', 'x.json')     # staged_file itself: a regular file at its sha256,
        sha = FK.write(out, b'{}')                                  # but outside the root
        with self.assertRaisesRegex(J.JobError, 'the probe: not under the stage root'):
            J.staged_file(out, self.FX.L, sha, 'the probe')

    def test_a_missing_link_or_changed_state_refuses(self):
        it = self.its[1]
        pid = it['spec']['meta']['person_id']
        p = os.path.join(self.B, self.FX.blk_rel, pid, 'state.json')
        with open(p, 'ab') as f:
            f.write(b' ')
        with self.assertRaisesRegex(J.JobError, 'sha256'):
            self.adapt(it)
        os.remove(p)
        with self.assertRaisesRegex(J.JobError, 'not staged'):
            self.adapt(it)
        os.symlink(self.FX.persons[pid][0], p)                               # a link out of the box root
        with self.assertRaisesRegex(J.JobError, 'not under the stage root'):
            self.adapt(it)
        os.remove(p)
        inside = os.path.join(self.B, 'copy_state.json')
        shutil.copyfile(self.FX.persons[pid][0], inside)
        os.symlink(inside, p)                                                # a link inside it
        with self.assertRaisesRegex(J.JobError, 'not a regular file'):
            self.adapt(it)
        os.remove(p)
        shutil.copyfile(self.FX.persons[pid][0], p)
        self.assertEqual(self.adapt(it)['start_state'], p)                      # restored: it runs again
        os.rename(os.path.join(self.B, self.FX.blk_rel), os.path.join(self.B, 'moved'))
        os.symlink(os.path.join(self.B, 'moved'), os.path.join(self.B, self.FX.blk_rel))
        with self.assertRaisesRegex(J.JobError, 'folder on its path is a link'):
            self.adapt(it)

    def test_each_start_rule_refuses(self):
        def small(edit):
            it = copy.deepcopy(self.its[1])
            edit(it)
            return it

        def full(edit):
            it = copy.deepcopy(self.its[0])
            edit(it)
            return it
        pid = self.its[1]['spec']['meta']['person_id']
        cases = {
            'library': small(lambda it: it['start']['face'].update(library='identity_v1')),
            'face id': small(lambda it: it['start']['face'].update(id='dev09999')),
            'face sha': small(lambda it: it['start']['face'].update(sha256='0' * 64)),
            'face key': small(lambda it: it['start']['face'].update(extra=1)),
            'small refs': small(lambda it: it['spec'].update(refs=[])),
            'small seed': small(lambda it: it['spec'].update(start_seed=1)),
            'spec start_face': small(lambda it: it['spec'].update(start_face={})),
            'block': small(lambda it: it['start'].update(block='dev30000-dev30199')),
            'gate pin': small(lambda it: it['spec']['meta'].update(adult_table_sha256='0' * 64)),
            'report pin': full(lambda it: it['spec']['meta'].update(adult_report_sha256='0' * 64)),
            'registry sha': small(lambda it: it['start']['registry_entry'][pid].update(sha256='0' * 64)),
            'pool id': full(lambda it: it['start']['face'].update(id='dev00010')),
            'pool sha': full(lambda it: it['start']['face'].update(sha256='1' * 64)),
            'seed bool': full(lambda it: (it['start'].update(seed=True), it['spec'].update(start_seed=True))),
            'seed big': full(lambda it: (it['start'].update(seed=2 ** 64), it['spec'].update(start_seed=2 ** 64))),
            'seed neg': full(lambda it: (it['start'].update(seed=-1), it['spec'].update(start_seed=-1))),
            'seed differs': full(lambda it: it['spec'].update(start_seed=it['start']['seed'] + 1)),
            'start keys': full(lambda it: it['start'].update(state='x')),
            'no refs': full(lambda it: it['spec'].update(refs=[])),
            'spec start_state': full(lambda it: it['spec'].update(start_state='/x')),
            'kind': full(lambda it: it['spec'].update(kind='other')),
        }
        for name, it in cases.items():
            with self.subTest(name), self.assertRaises(J.JobError):
                self.adapt(it)
        self.assertEqual(J.start_adapter(self.its[0], self.rc_box, self.FX.stage(), self.B, 'dev')['refs'][0]['file'],
                         self.adapt(self.its[0])['refs'][0]['file'])          # dev: the move only, no start keys
        self.assertNotIn('start_face', J.start_adapter(self.its[0], self.rc_box, self.FX.stage(), self.B, 'dev'))

    def test_constants_are_the_trees(self):
        with open(os.path.join(ROOT, 'runner', 'r3a_faces.py'), encoding='utf-8') as f:
            src = f.read()
        self.assertIn(f"\nPOOL_MEAN_FACE = '{J.POOL_MEAN_FACE}'", src)
        self.assertIn(f"\nLIBRARY_NAME = '{J.LIBRARY}'", src)


# ================================================================= the job on fakes
class TestJob(Case):
    def test_each_class_and_its_lines(self):
        its = self.items(n_small=6, n_full=1)
        api, beh = FK.make_api(J)
        ids = [it['task_id'] for it in its]
        beh.by.update({ids[1]: 'infra', ids[2]: 'cell_fail', ids[3]: 'differs', ids[4]: 'margin', ids[5]: 'guard'})
        j, _ = self.job(its, api=api)
        self.assertEqual(j.run(), J.EXIT_DONE)
        ls = self.lines(j)
        starts = [x for x in ls if x.get('start')]
        ends = {x['task_id']: x for x in ls if not x.get('start')}
        self.assertEqual([x['task_id'] for x in starts], ids)
        got = {t: (e['outcome'], e['reason']) for t, e in ends.items()}
        self.assertEqual(got[ids[0]][0], 'written')
        self.assertEqual(got[ids[1]][0], 'void')
        self.assertEqual(got[ids[2]], ('refused', 'oracle_failed:cell_failed'))
        self.assertEqual(got[ids[3]], ('refused', 'rebuild_differs'))
        self.assertEqual(got[ids[4]], ('refused', 'margin_render'))
        self.assertEqual(got[ids[5]], ('refused', 'guard'))
        self.assertEqual(got[ids[6]][0], 'written')
        for e in ends.values():
            self.assertEqual(tuple(sorted(e)), J.OUTCOME_KEYS)
        rep = self.report(j)
        self.assertEqual((rep['exit'], rep['harness'], rep['counts']['written'], rep['counts']['void']),
                         (0, None, 2, 1))
        recs = [json.loads(x) for x in open(os.path.join(j.out_dir, 'r3a-dry-t1.b1', 'records.jsonl'))]
        self.assertEqual(sorted(r['meta']['runner']['task_id'] for r in recs), sorted([ids[0], ids[6]]))
        for rel, h in rep['files'].items():
            self.assertEqual(FK.sha(open(os.path.join(j.out_dir, rel), 'rb').read()), h)
        self.assertNotIn(os.path.join(J.JOB_DIR, J.JOB_REPORT), rep['files'])
        for r in recs:
            self.assertEqual(ends[r['meta']['runner']['task_id']]['record_sha256'],
                             FK.sha(json.dumps(r, sort_keys=True).encode()))
            self.assertIs(r['meta']['runner']['dry_run'], True)
        self.assertEqual(beh.specs[0]['start_face'], its[0]['start']['face'])      # the adapted spec ran
        self.assertIn('start_state', beh.specs[1])

    def test_a_harness_fault_stops_the_batch(self):
        for b in ('invalid', 'error', 'no_pair'):
            with self.subTest(b):
                its = self.items(n_small=3, n_full=0)
                api, beh = FK.make_api(J)
                beh.by[its[1]['task_id']] = b
                j, _ = self.job(its, api=api, out=f'out_{b.replace(":", "_")}')
                self.assertEqual(j.run(), J.EXIT_HARNESS)
                self.assertEqual(beh.calls, [its[0]['task_id'], its[1]['task_id']])   # the third never ran
                ls = self.lines(j)
                self.assertEqual(ls[-1]['outcome'], 'harness')
                self.assertIsNotNone(self.report(j)['harness'])

    def test_an_episode_error_or_a_writer_fault_costs_one_example(self):
        """A soft fault (an episode that raises, a record the writer refuses) is that example's 'refused' outcome,
        reason 'job_<kind>: ...', and the batch goes on."""
        for b, kind in (('raise', 'job_episode'), ('writer:fields', 'job_writer')):
            with self.subTest(b):
                its = self.items(n_small=3, n_full=0)
                api, beh = FK.make_api(J)
                beh.by[its[1]['task_id']] = b
                j, _ = self.job(its, api=api, out=f'out_{b.replace(":", "_")}')
                self.assertEqual(j.run(), J.EXIT_DONE)
                self.assertEqual(beh.calls, [it['task_id'] for it in its])            # the third ran
                ends = [x for x in self.lines(j) if not x.get('start')]
                self.assertEqual([e['outcome'] for e in ends], ['written', 'refused', 'written'])
                self.assertTrue(ends[1]['reason'].startswith(kind + ': '), ends[1]['reason'])
                rep = self.report(j)
                self.assertIsNone(rep['harness'])
                self.assertEqual((rep['counts']['refused'].get(kind), rep['counts']['written']), (1, 2))

    def test_soft_faults_in_a_row_stop_the_batch(self):
        n = J.SOFT_STOP_AFTER
        its = self.items(n_small=n + 1, n_full=0)
        api, beh = FK.make_api(J)
        for it in its:
            beh.by[it['task_id']] = 'raise'
        j, _ = self.job(its, api=api, out='out_soft_run')
        self.assertEqual(j.run(), J.EXIT_HARNESS)
        self.assertEqual(beh.calls, [it['task_id'] for it in its[:n]])               # the last never ran
        ends = [x for x in self.lines(j) if not x.get('start')]
        self.assertEqual([e['outcome'] for e in ends], ['refused'] * n)
        self.assertEqual(self.report(j)['harness']['kind'], 'episode')

    def test_the_no_front_and_no_submit_drops(self):
        its = self.items(n_small=2, n_full=0)
        api, beh = FK.make_api(J)
        beh.by.update({its[0]['task_id']: 'no_front', its[1]['task_id']: 'nonsubmit'})
        j, _ = self.job(its, api=api)
        self.assertEqual(j.run(), J.EXIT_DONE)
        ends = [x for x in self.lines(j) if not x.get('start')]
        self.assertEqual([(e['outcome'], e['reason']) for e in ends],
                         [('refused', 'final_front'), ('refused', 'oracle_failed:submit_refused')])

    def test_a_record_without_the_batch_marker_stops(self):
        its = self.items(n_small=2, n_full=0)
        api, beh = FK.make_api(J, mark=False)
        j, _ = self.job(its, api=api)
        self.assertEqual(j.run(), J.EXIT_HARNESS)
        self.assertEqual(self.report(j)['harness']['kind'], 'marker')

    def test_a_dry_record_carries_both_markers(self):
        """Ruling 4 (after P24c): R2i-a's exporter refuses meta.runner.dry_run and r3a-dry- run IDs, L2a's
        production build refuses run IDs outside the run's log and dry_run records: every dry record carries both
        markers, and a record with another run ID stops the batch."""
        j, _ = self.job(self.items(n_small=2, n_full=1))
        self.assertEqual(j.run(), J.EXIT_DONE)
        with open(os.path.join(j.out_dir, 'r3a-dry-t1.b1', 'records.jsonl')) as f:
            recs = [json.loads(x) for x in f]
        self.assertEqual(len(recs), 3)
        for r in recs:
            self.assertIs(r['meta']['runner']['dry_run'], True)
            self.assertEqual(r['provenance']['run_id'], 'r3a-dry-t1.b1')
            self.assertTrue(r['provenance']['run_id'].startswith('r3a-dry-'))
        api, _ = FK.make_api(J, rec_run_id='r3a-ds250-t1.b1')
        j, _ = self.job(self.items(n_small=1, n_full=0), api=api, out='out_other_id')
        self.assertEqual(j.run(), J.EXIT_HARNESS)
        self.assertEqual(self.report(j)['harness']['kind'], 'marker')

    def test_planned_stops(self):
        its = self.items(n_small=3, n_full=0)
        j, beh = self.job(its)
        os.makedirs(j.job_dir)
        open(os.path.join(j.job_dir, J.STOP_FILE), 'w').close()
        self.assertEqual(j.run(), J.EXIT_PLANNED)
        self.assertEqual((beh.calls, j.counts['unstarted']), ([], 3))
        t = [0.0]
        its = self.items(n_small=3, n_full=0)
        api, beh = FK.make_api(J)

        def run_ep(spec, cfg, policy, tok, final_plan=None, **k):
            t[0] += 8.0
            return beh(spec, cfg, policy, tok, final_plan=final_plan, **k)
        api.run_episode = run_ep
        j, _ = self.job(its, api=api, budget_s=25.0, out='out2', clock=lambda: t[0])
        self.assertEqual(j.run(), J.EXIT_PLANNED)          # 8 + 10 <= 25 runs the second; 16 + 10 > 25 stops
        self.assertEqual((len(beh.calls), j.counts['unstarted']), (2, 1))
        self.assertEqual(len([x for x in self.lines(j) if not x.get('start')]), 2)

    def test_box_entry_exits(self):
        real = J.main
        self.addCleanup(setattr, J, 'main', real)
        for code, want in ((J.EXIT_DONE, {'exit': 0}), (J.EXIT_HARNESS, {'exit': 12})):
            J.main = lambda argv, box, c=code: c
            self.assertEqual(J.box_entry(['--batch', 'x']), want)          # box_job: fn(list(args))
        J.main = lambda argv, box: J.EXIT_PLANNED
        with self.assertRaises(J.PlannedStop) as cm:
            J.box_entry(['--batch', 'x'])
        def kind_of(argv):
            try:
                J.box_entry(argv)
            except Exception as e:                      # noqa: BLE001 - the kind is the assertion
                return type(e).__name__
            return None
        for bad in (('--batch', 'x'), '--batch x', None):
            self.assertEqual(kind_of(bad), 'TypeError')       # refused before main runs (main here: a planned stop)
        self.assertEqual(cm.exception.kind, 'planned')
        self.assertNotIsInstance(cm.exception, RuntimeError)
        J.main = real
        with self.assertRaises(SystemExit):                 # records never land in the repository
            J.main(['--batch', self.tmp, '--out', os.path.join(ROOT, 'x_out'), '--stage-root', self.FX.L])
        self.assertFalse(os.path.exists(os.path.join(ROOT, 'x_out')))

    def test_the_oracles_end_turn(self):
        its = self.items(n_small=1, n_full=1)
        api, beh = FK.make_api(J)
        beh.by.update({t['task_id']: 'nonsubmit' for t in its})
        j, _ = self.job(its, api=api)
        self.assertEqual(j.run(), J.EXIT_DONE)
        ends = [x for x in self.lines(j) if not x.get('start')]
        self.assertEqual([(e['outcome'], e['end_reason']) for e in ends], [('refused', 'no tool call')] * 2)
        self.assertEqual(ends[1]['reason'], 'oracle_failed:submit_refused')
        for log in beh.turn_logs:                          # the refused submit, then one turn with no tool call
            self.assertEqual([len(r['calls']) for r in log[-2:]], [1, 0])
        step = J.OracleStep(its[1], False, self.O)
        step.ended = True
        with self.assertRaises(J.JobError):
            step(None, None)

    def test_setup_refusals(self):
        its = self.items(n_small=1, n_full=1)
        cases = {
            'oracle sha': dict(batch_kw={'oracle': {'version': FK.ORACLE_VERSION, 'sha256': '0' * 64,
                                                    'frozen_required': False}}),
            'oracle version': dict(batch_kw={'oracle': {'version': 'x', 'sha256': self.osha,
                                                        'frozen_required': False}}),
            'model': dict(batch_kw={'model': 'oracle_r2:00000000'}),
            'dry flag': dict(batch_kw={'dry_run': False}),
            'dry id': dict(batch_kw={'run_id': 'r3a-ds250-t1.b1'}),
            'final plan': dict(batch_kw={'final_plan': None}),
            'run config dry': dict(batch_kw={'run_config': dict(self.FX.rc_here(J), dry_run=True)}),
            'no start state': dict(batch_kw={'run_config': dict(
                self.FX.rc_here(J), start_face={'sha256': '0' * 64, 'recipe_sha256': 'e' * 64})}),
            'stage': dict(batch_kw={'stage': {'root': self.FX.L, 'blocks': {}, 'pool_mean': '../x'}}),
            'no P25': dict(api=FK.make_api(J, FinalPlan_=None)[0]),
            'no dry marker': dict(api=FK.make_api(J, RunConfig=FK.FakeRunConfigNoDry)[0]),
            'no shot records field': dict(api=FK.make_api(J, RunConfig=FK.FakeRunConfigNoShots)[0]),
            'no shot records': dict(batch_kw={'run_config': {k: v for k, v in self.FX.rc_here(J).items()
                                                             if k != 'shot_records'}}),
            'box root': dict(stage_root=os.path.join(self.tmp, 'empty_box')),
            'a dev batch with shot records, no field': dict(
                api=FK.make_api(J, RunConfig=FK.FakeRunConfigNoShots)[0],
                batch_kw={'mode': 'dev', 'dry_run': False, 'run_id': 'dev-t1.b1',
                          'oracle': {'version': FK.ORACLE_VERSION, 'sha256': self.osha, 'frozen_required': False}}),
            'a code file at another sha': dict(batch_kw={'code': dict(J.code_shas(), **{J.CODE_FILES[1]: '0' * 64})}),
            'code pins of another set': dict(batch_kw={'code': {k: v for k, v in J.code_shas().items()
                                                                if k != J.CODE_FILES[-1]}}),
        }
        want = {                                          # each case's own check (a later check never stands in)
            'oracle sha': "oracle_r2 here is not the plan's",
            'oracle version': "oracle_r2 here is not the plan's",
            'model': "the batch's model is not oracle_r2:<sha8",
            'dry flag': "the batch's dry-run flag and its run ID disagree",
            'dry id': "the batch's dry-run flag and its run ID disagree",
            'final plan': "mode r3a needs P25's final plan",
            'run config dry': "its dry_run is the batch's flag, never a run-config entry",
            'no start state': 'the pooled-mean start: not at its sha256',
            'stage': 'stage.pool_mean is a relative file',
            'no P25': 'the runner has no P25 final step',
            'no dry marker': 'the run config takes no dry-run marker',
            'no shot records field': 'the run config takes no shot records',
            'no shot records': "the run config's shot_records is {path, sha256}",
            'box root': 'the pooled-mean start: not staged (no such file)',
            'a dev batch with shot records, no field': "the runner's RunConfig takes no shot_records (P24c)",
            'a code file at another sha': "CODE_FILES[1] here is not at the plan's sha256",
            'code pins of another set': "the batch's code pins are exactly",
        }
        self.assertEqual(set(want), set(cases))
        for name, kw in cases.items():
            with self.subTest(name):
                j, _ = self.job(its, out=f'out_{name.replace(" ", "_").replace(",", "")}', **kw)
                self.assertEqual(j.run(), J.EXIT_HARNESS)
                self.assertIn(self.report(j)['harness']['kind'], ('setup', 'batch'))
                self.assertIn(want[name], self.report(j)['harness']['why'])
                self.assertFalse(os.path.exists(os.path.join(j.job_dir, J.OUTCOMES)))
        self.O.frozen = False
        j, _ = self.job(its, out='out_frozen', batch_kw={'oracle': {'version': FK.ORACLE_VERSION, 'sha256': self.osha,
                                                                    'frozen_required': True}})
        self.assertEqual(j.run(), J.EXIT_HARNESS)

    def test_a_job_without_the_p3_manifest_refuses(self):         # M2: no scrub set, no episode
        its = self.items(n_small=1, n_full=0)
        d = self.batch(its)
        api, beh = FK.make_api(J)

        def gone():
            raise FileNotFoundError('no manifest')
        with mock.patch.object(J, 'manifest_ids', gone):
            j = J.Job(d, os.path.join(self.tmp, 'out_nm'), self.FX.L, api=api, oracle_mod=(self.O, self.TB))
            self.assertEqual(j.run(), J.EXIT_HARNESS)
        self.assertIn('the pinned P3 manifest cannot be read here', self.report(j)['harness']['why'])
        self.assertEqual(beh.calls, [])
        j = J.Job(d, os.path.join(self.tmp, 'out_m'), self.FX.L, api=api, oracle_mod=(self.O, self.TB))
        with mock.patch.object(J, 'manifest_ids', lambda: FK.MANIFEST_IDS):
            self.assertEqual(j.run(), J.EXIT_DONE)           # the default: the manifest's ids, loaded at set-up
        self.assertEqual(j.ids_all, FK.MANIFEST_IDS)

    def test_a_laptop_job_writes_on_d_only(self):                 # M3
        its = self.items(n_small=1, n_full=0)
        off = os.path.join(BASE, 'off_d_' + os.path.basename(self.tmp))
        j, beh = self.job(its, out=off)
        with self.assertRaisesRegex(J.JobError, re.escape("a laptop job's output folder: ")):
            j.run()
        self.assertFalse(os.path.lexists(off))
        self.assertEqual(beh.calls, [])
        d = self.batch(its)
        try:
            J.main(['--batch', d, '--out', off, '--stage-root', self.FX.L])
        except SystemExit as e:
            self.assertIn('--out: ', str(e))
        except Exception as e:                                  # noqa: BLE001 - main itself refuses
            self.fail(f'main raised {type(e).__name__}, not its own refusal')
        else:
            self.fail('main ran a laptop job off D:')
        self.assertFalse(os.path.lexists(off))
        j, beh = self.job(its, out=off, box=True)               # a box job writes in its own folder
        self.assertNotEqual(j.run(), None)
        real = J.data_root_problem
        tasks = os.sep + J.TASKS_DIR + os.sep

        def only_details(path):
            return 'not on D:' if tasks in path + os.sep else real(path)
        with mock.patch.object(J, 'data_root_problem', only_details):
            j, beh = self.job(its, out='out_dl')
            self.assertEqual(j.run(), J.EXIT_HARNESS)
        self.assertEqual(self.report(j)['harness']['kind'], 'details')
        self.assertIn("a laptop job's detail log would not lie on D:", self.report(j)['harness']['why'])
        self.assertEqual(beh.calls, [])

    def test_a_setup_refusal_is_scrubbed(self):                  # M2: the stop's why, the box's words
        its = self.items(n_small=1, n_full=0)
        api, beh = FK.make_api(J)
        api.problems = lambda mode: [f'a runner part names {FK.PLANTED} at /box/x/{FK.PLANTED}.exr']
        j, _ = self.job(its, api=api)
        self.assertEqual(j.run(), J.EXIT_HARNESS)
        why = self.report(j)['harness']['why']
        self.assertNotIn(FK.PLANTED, why)
        self.assertIn('a runner part names <hdri id> at <path>', why)

    def test_start_lines_and_the_report_carry_the_batch_sha(self):     # S3
        its = self.items(n_small=2, n_full=0)
        j, _ = self.job(its)
        self.assertEqual(j.run(), J.EXIT_DONE)
        with open(os.path.join(self.tmp, 'batch', J.BATCH_NAME), 'rb') as f:
            bsha = FK.sha(f.read())
        starts = [x for x in self.lines(j) if x.get('start')]
        self.assertEqual(len(starts), 2)
        for x in starts:
            self.assertEqual(tuple(sorted(x)), J.START_KEYS)
            self.assertEqual(x['batch_sha256'], bsha)
        self.assertEqual(self.report(j)['batch_sha256'], bsha)

    def test_the_job_installs_the_r1_hook(self):                  # S7: Job.run, main and box_entry
        its = self.items(n_small=1, n_full=0)
        calls = []
        with mock.patch.object(J, 'install_hook', lambda: calls.append('hook')):
            j, _ = self.job(its)
            j.run()
            self.assertEqual(calls, ['hook'])
            with self.assertRaises(SystemExit):
                J.main(['--batch', self.tmp, '--out', os.path.join(ROOT, 'x_out'), '--stage-root', self.FX.L])
            self.assertEqual(calls, ['hook'] * 2)
            with mock.patch.object(J, 'main', lambda argv, box: J.EXIT_DONE):
                J.box_entry(['--batch', 'x'])
            self.assertEqual(calls, ['hook'] * 3)
        J.install_hook()
        n0 = len(J.BLOCKED)
        for name in ('presets_meta.json', 'u9_labels/x.json'):
            with self.assertRaises(PermissionError):
                open(os.path.join(self.tmp, name), 'rb')
        self.assertEqual(J.BLOCKED[n0:], ['presets_meta', 'u9_labels'])

    def test_a_changed_item_refuses_the_batch(self):
        its = self.items(n_small=2, n_full=0)
        j, beh = self.job(its)
        p = os.path.join(j.batch_dir, J.ITEMS_NAME)
        data = open(p, 'rb').read().replace(b'print(1)', b'print(9)', 1)
        open(p, 'wb').write(data)
        self.assertEqual(j.run(), J.EXIT_HARNESS)
        self.assertEqual(self.report(j)['harness']['kind'], 'batch')
        self.assertEqual(beh.calls, [])

    def test_a_box_job_runs_with_the_env_template(self):
        t = 'mh:/root/m1v2/mh/template/mh01'
        FK.FakeRunConfig.made = []
        with mock.patch.dict(os.environ, {J.BOX_TEMPLATE_ENV: t}):
            FK.FakeWriter.LAST = None
            j, _ = self.job(self.items(n_small=1, n_full=1), box=True)
            self.assertEqual(j.run(), J.EXIT_DONE)
        self.assertEqual(FK.FakeWriter.LAST.hdri_allowed, frozenset(FK.MANIFEST_IDS))   # 21 Nov: the box's HDRI check
        self.assertEqual([c.kw['template'] for c in FK.FakeRunConfig.made], [t])
        self.assertEqual(self.report(j)['template'], {'value': t, 'from': J.BOX_TEMPLATE_ENV})
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(J.BOX_TEMPLATE_ENV, None)
            j, _ = self.job(self.items(n_small=1, n_full=1), box=True, out='out_unset')
            self.assertEqual(j.run(), J.EXIT_HARNESS)
        self.assertEqual(self.report(j)['harness']['kind'], 'setup')
        self.assertFalse(os.path.exists(os.path.join(j.job_dir, J.OUTCOMES)))
        j, _ = self.job(self.items(n_small=1, n_full=1), out='out_laptop')
        self.assertEqual(j.run(), J.EXIT_DONE)
        self.assertIsNone(FK.FakeWriter.LAST.hdri_allowed)      # a laptop job runs the full rule (drawable())
        self.assertEqual(self.report(j)['template'], {'value': self.FX.rc_here(J)['template'], 'from': 'plan'})

    def test_runner_api_problems(self):
        self.assertEqual(FK.make_api(J)[0].problems('r3a'), [])
        for rc, want in ((FK.FakeRunConfigNoShots, 'shot records'), (FK.FakeRunConfigNoDry, 'dry-run marker')):
            with self.subTest(want):
                probs = FK.make_api(J, RunConfig=rc)[0].problems('r3a')
                self.assertTrue(any(want in p for p in probs), probs)
        self.assertEqual(FK.make_api(J, RunConfig=FK.FakeRunConfigNoShots)[0].problems('dev'), [])

    def test_box_entry_is_the_box_path(self):
        with mock.patch.object(J, 'main', return_value=J.EXIT_DONE) as m:
            self.assertEqual(J.box_entry(['--batch', 'b']), {'exit': J.EXIT_DONE})
        m.assert_called_once_with(['--batch', 'b'], box=True)
        for box in (True, False):                                       # main hands box to the Job
            with mock.patch.object(J, 'Job') as jm:
                jm.return_value.run.return_value = J.EXIT_DONE
                jm.return_value.counts, jm.return_value.harness = {}, None
                with mock.patch('sys.stdout'):
                    J.main(['--batch', 'b', '--out', os.path.join(self.tmp, 'o'), '--stage-root', '/x'], box=box)
            self.assertIs(jm.call_args.kwargs.get('box'), box)

    def test_the_job_hands_the_shot_records_to_run_config(self):
        FK.FakeRunConfig.made = []
        j, _ = self.job(self.items(n_small=1, n_full=1))
        self.assertEqual(j.run(), J.EXIT_DONE)
        sr = self.FX.rc_here(J)['shot_records']
        self.assertEqual([c.shot_records for c in FK.FakeRunConfig.made], [sr])

    def test_a_folder_runs_one_batch(self):
        its = self.items(n_small=1, n_full=0)
        j, _ = self.job(its)
        self.assertEqual(j.run(), J.EXIT_DONE)
        j2 = FK.job(J, j.batch_dir, j.out_dir, self.FX.L, api=FK.make_api(J)[0], oracle_mod=(self.O, self.TB))
        with self.assertRaises(J.JobError):
            j2.run()

    def test_production_writes_dry_run_false(self):
        self.FX = FK.Fixture(self.tmp + '/p', block=FK.TRN_BLOCK, prefix='dev')
        its = self.items(n_small=1, n_full=0)
        j, _ = self.job(its, batch_kw={'dry_run': False, 'run_id': 'r3a-ds250-t1.b1',
                                       'oracle': {'version': FK.ORACLE_VERSION, 'sha256': self.osha,
                                                  'frozen_required': True}})
        self.assertEqual(j.run(), J.EXIT_DONE)
        rec = json.loads(open(os.path.join(j.out_dir, 'r3a-ds250-t1.b1', 'records.jsonl')).readline())
        self.assertIs(rec['meta']['runner']['dry_run'], False)


class TestPinsFile(Case):
    """The coordinator's provisional pins file: a dry batch loads it at the plan's sha256, sets the five
    values in this process's r3a_pins module before anything reads them, writes them into the job report, and every
    record carries them exactly; a production batch, another sha256, a file elsewhere or one that does not check
    refuses."""

    def setUp(self):
        super().setUp()
        self.pdir = os.path.join(self.tmp, 'pins')
        patcher = mock.patch.object(J, 'PINS_DIR', self.pdir)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tag = FK.TAG                                       # r3a_markers.LICENCE_TAG: the pin must equal it
        self.path = FK.pins_file(J, self.pdir, J.model_of(self.osha), tag=self.tag, prereg='a' * 64)
        self.ref = self.pin(self.path)

    @staticmethod
    def pin(p):
        with open(os.path.join(os.path.dirname(p), 'r3a_markers.py'), 'rb') as f:
            msha = FK.sha(f.read())
        return {'path': os.path.realpath(p), 'sha256': FK.sha(open(p, 'rb').read()), 'markers_sha256': msha}

    def run_with(self, pins_file='ref', out='out', mod=None, writer_pins=True, **bkw):
        mod = mod or FK.pins_module(J)
        api, _ = FK.make_api(J, pins=mod)
        if not writer_pins:
            api.RecordWriter.PINS = None
        kw = dict(pins_file=self.ref if pins_file == 'ref' else pins_file, licence_tag=self.tag)
        kw.update(bkw)
        j, _ = self.job(self.items(n_small=2, n_full=1), api=api, out=out, batch_kw=kw)
        return j, j.run(), mod

    def test_a_dry_batch_sets_the_files_pins_and_records_carry_them(self):
        j, code, mod = self.run_with()
        self.assertEqual(code, J.EXIT_DONE)
        want = {'PREREG_R3A_SHA256': 'a' * 64, 'LICENCE_TAG_R3A': self.tag,
                'SYSTEM_PINS_R3A': {'system_r3a.txt': 'b' * 64}, 'ORACLE_MODEL_R3A': J.model_of(self.osha),
                'K_TABLE_R3A_SHA256': None}
        self.assertEqual({k: getattr(mod, k) for k in J.PIN_FILE_NAMES}, want)
        self.assertEqual(mod.pin_problems(), [])
        self.assertEqual(self.report(j)['pins_set'], want)              # the batch log
        recs = [json.loads(x) for x in open(os.path.join(j.out_dir, 'r3a-dry-t1.b1', 'records.jsonl'))]
        self.assertEqual(len(recs), 3)
        for r in recs:                                                  # exact strings (the exporter compares so)
            self.assertEqual(r['provenance']['licence_tag'], self.tag)
            self.assertEqual(r['provenance']['model'], want['ORACLE_MODEL_R3A'])
            self.assertEqual(r['meta']['runner']['prereg_sha256'], want['PREREG_R3A_SHA256'])
        fresh = FK.pins_module(J)                                       # the tree's own module is untouched
        self.assertIsNone(fresh.PREREG_R3A_SHA256)

    def test_no_pins_file_sets_nothing(self):
        mod = FK.pins_module(J)
        j, code, _ = self.run_with(pins_file=None, mod=mod, licence_tag=FK.TAG)
        self.assertEqual(code, J.EXIT_DONE)
        self.assertIsNone(self.report(j)['pins_set'])
        self.assertIsNone(mod.PREREG_R3A_SHA256)

    def test_refusals(self):
        other = FK.pins_file(J, os.path.join(self.tmp, 'elsewhere'), J.model_of(self.osha), tag=self.tag)
        os.makedirs(os.path.join(self.pdir, 'linked'))
        link = os.path.join(self.pdir, 'linked', 'r3a_pins.py')
        os.symlink(self.path, link)
        shutil.copy(os.path.join(os.path.dirname(self.path), 'r3a_markers.py'), os.path.join(self.pdir, 'linked'))
        lfold = os.path.join(self.pdir, 'lfold')
        os.symlink(os.path.dirname(self.path), lfold)
        bad = FK.pins_file(J, self.pdir, J.model_of(self.osha), tag='test', name='bad')     # the test tag
        badm = FK.pins_file(J, self.pdir, 'oracle_r2:XYZ', tag=self.tag, name='badm')
        nomk = FK.pins_file(J, self.pdir, J.model_of(self.osha), tag=self.tag, name='nomk', markers=False)
        mlnk = FK.pins_file(J, self.pdir, J.model_of(self.osha), tag=self.tag, name='mlnk', markers=False)
        os.symlink(os.path.join(os.path.dirname(self.path), 'r3a_markers.py'),
                   os.path.join(os.path.dirname(mlnk), 'r3a_markers.py'))
        othm = FK.pins_file(J, self.pdir, J.model_of(self.osha), tag=self.tag, name='othm',
                            markers=open(os.path.join(os.path.dirname(self.path), 'r3a_markers.py'), 'rb').read()
                            + b'\n# another build\n')
        flat = os.path.join(self.pdir, 'r3a_pins.py')                   # the old single-file form
        shutil.copy(self.path, flat)
        shutil.copy(os.path.join(os.path.dirname(self.path), 'r3a_markers.py'), self.pdir)
        ref = lambda p: {'path': p, 'sha256': FK.sha(open(p, 'rb').read()),
                         'markers_sha256': self.ref['markers_sha256']}
        cases = {
            'production batch': dict(dry_run=False, run_id='r3a-ds250-t1.b1',
                                     oracle={'version': FK.ORACLE_VERSION, 'sha256': self.osha,
                                             'frozen_required': True}),
            'another sha256': dict(pins_file=dict(self.ref, sha256='0' * 64)),
            'not in the pins folder': dict(pins_file=ref(other)),
            'a link': dict(pins_file=ref(link)),
            'a linked folder': dict(pins_file=ref(os.path.join(lfold, 'r3a_pins.py'))),
            'pins that do not check': dict(pins_file=ref(bad)),
            'a model of another form': dict(pins_file=ref(badm)),
            'a folder without r3a_markers.py': dict(pins_file=ref(nomk)),
            'r3a_markers.py a link': dict(pins_file=ref(mlnk)),
            'r3a_markers.py of another build': dict(pins_file=ref(othm)),
            'the single-file form': dict(pins_file=ref(flat)),
            'another markers sha256': dict(pins_file=dict(self.ref, markers_sha256='0' * 64)),
            'the batch carries another tag': dict(licence_tag='chargen R3a another tag'),
            'not {path, sha256, markers_sha256}': dict(pins_file={'path': self.path, 'sha256': self.ref['sha256']}),
        }
        for name, kw in cases.items():
            with self.subTest(name):
                mod = FK.pins_module(J)
                j, code, _ = self.run_with(out='out_' + name.replace(' ', '_').replace(',', ''), mod=mod, **kw)
                self.assertEqual(code, J.EXIT_HARNESS)
                self.assertEqual(self.report(j)['harness']['kind'], 'setup')
                self.assertFalse(os.path.exists(os.path.join(j.job_dir, J.OUTCOMES)))
                if name != 'the batch carries another tag':
                    self.assertIsNone(mod.LICENCE_TAG_R3A)              # nothing set before the refusal

    def test_a_record_without_the_files_values_stops(self):
        j, code, _ = self.run_with(writer_pins=False)                   # the writer reads another module
        self.assertEqual(code, J.EXIT_HARNESS)
        self.assertEqual(self.report(j)['harness']['kind'], 'pins')

    def test_a_file_changed_while_it_loads_refuses(self):
        real = J.sha256_file
        calls = []

        def flaky(p):
            calls.append(p)
            return real(p) if len(calls) <= 2 else '0' * 64          # the two files' sha256s before the load
        with mock.patch.object(J, 'sha256_file', flaky):
            with self.assertRaises(J.JobError) as cm:
                J.load_pins_file(self.path)
        self.assertIn('changed while it loaded', str(cm.exception))

    def test_load_refusal_reasons(self):
        nomk = FK.pins_file(J, self.pdir, J.model_of(self.osha), tag=self.tag, name='nomk', markers=False)
        othm = FK.pins_file(J, self.pdir, J.model_of(self.osha), tag=self.tag, name='othm', markers=b'# other\n')
        flat = os.path.join(self.pdir, 'r3a_pins.py')
        shutil.copy(self.path, flat)
        named = os.path.join(os.path.dirname(self.path), 'pins.py')
        shutil.copy(self.path, named)
        lfold = os.path.join(self.pdir, 'lfold')
        os.symlink(os.path.dirname(self.path), lfold)
        for name, p, want in (('no markers', nomk, 'holds no regular r3a_markers.py'),
                              ('other markers', othm, 'is not this tree\'s runner/r3a_markers.py'),
                              ('single file', flat, 'in a folder directly in'),
                              ('another name', named, 'is <folder>/r3a_pins.py'),
                              ('a linked folder', os.path.join(lfold, 'r3a_pins.py'), 'in a folder directly in')):
            with self.subTest(name), self.assertRaisesRegex(J.JobError, want):
                J.load_pins_file(p)
        vals, pin = J.load_pins_file(self.path)
        self.assertEqual(pin, self.ref)
        self.assertEqual(vals['LICENCE_TAG_R3A'], FK.TAG)


# ================================================================= classify
class TestClassify(unittest.TestCase):
    OK = {'error': None, 'invalid': False, 'submitted': True, 'same': True, 'rebuild_ok': True,
          'final': {'status': 'ok'}, 'final_front': {'bytes': b'x', 'sha256': 'a' * 64}}
    DONE = {'status': 'done'}

    def c(self, info=None, **over):
        return J.classify(dict(self.OK, **over), info or self.DONE, 'r3a')

    def test_order(self):
        self.assertEqual(self.c(), ('write', None))
        self.assertEqual(self.c(error='infra: x')[0], 'void')
        self.assertEqual(self.c(error='infra: x', invalid=True)[0], 'void')
        self.assertEqual(self.c(error='other')[0], 'harness')
        self.assertEqual(self.c(invalid=True)[0], 'harness')
        self.assertEqual(self.c(invalid=None)[0], 'harness')
        self.assertEqual(self.c({'status': 'oracle_failed', 'fail_kind': 'x'}), ('refused', 'oracle_failed:x'))
        self.assertEqual(self.c(submitted=False), ('refused', 'no_submit'))
        self.assertEqual(self.c(final=None)[0], 'harness')
        self.assertEqual(self.c(final={'status': 'differs'}), ('refused', 'rebuild_differs'))
        self.assertEqual(self.c(final={'status': 'guard'}), ('refused', 'guard'))
        for st in ('no_pair', 'infra', 'harness', None):
            self.assertEqual(self.c(final={'status': st})[0], 'harness')
        self.assertEqual(self.c(same=False), ('refused', 'rebuild_differs'))
        self.assertEqual(self.c(rebuild_ok=False), ('refused', 'rebuild_failed'))
        self.assertEqual(self.c(final_front=None), ('refused', 'final_front'))
        self.assertEqual(self.c(final_front={'bytes': b'x', 'sha256': 'A' * 64}), ('refused', 'final_front'))

    def test_no_reward_or_timing_changes_a_class(self):
        for over in ({'error': 'infra: x'}, {'final': {'status': 'differs'}}, {}, {'rebuild_ok': False}):
            base = self.c(**over)
            for extra in ({'reward': {'total': 1.0}}, {'reward': None, 'reward_priv': {'k': 9}},
                          {'timing': {'wall_s': 1e9}}, {'reward': {'total': -5}, 'timing': {}}):
                self.assertEqual(self.c(**dict(over, **extra)), base)

    def test_final_front_arg_is_exactly_bytes_and_sha(self):
        ff = J.final_front_arg({'final_front': {'bytes': bytearray(b'ab'), 'sha256': 's', 'size': [1, 1],
                                                'shot': 'front'}})
        self.assertEqual(ff, {'bytes': b'ab', 'sha256': 's'})
        self.assertIs(type(ff['bytes']), bytes)


# ================================================================= refusals and the detail log (ruled 17 Nov 17:5x)
class TestRefusals(Case):
    """A refused start is a void with its text; an oracle failure keeps its refused call's text; each episode runs with
    CHARGEN_DETAIL_LOG in its own folder, scrubbed after it, and nothing of it reaches a record or a report."""

    def p24c_start_error(self):
        """The exception runner/episode.py raises for a start row the backend refused, from main's own code:
        scene_proc.apply_start's R3aStartRefused, the episode process's error reply (scene_server/episode.py's
        f'{type}: {text}' form), the link's RemoteError, then RealSession.start_face's RuntimeError."""
        import runner.episode as E
        import runner.link as L
        import runner.scene_proc as SP

        class Ep:
            server, start_info = types.SimpleNamespace(tx=None, version=0), None

            def begin(self, label):
                pass

            def call(self, n, **kw):
                return {'error': f'{n}: {FK.LIB_TEXT} for this skin (ref d1)'}

            def end(self, ok):
                return {'ok': ok}
        with self.assertRaises(SP.R3aStartRefused) as cm:
            SP.apply_start(Ep(), [('skin.set_texture', {'index': 119})], {}, {'skin': ('skin.set_texture',)})
        reply = f'{type(cm.exception).__name__}: {str(cm.exception)[:600]}'

        class Link:
            def call(self, op, **kw):
                raise L.RemoteError(f'{op}: {reply}')
        D, _plans = E.load_r2()
        with self.assertRaises(RuntimeError) as cm2:
            E.session_class(D).start_face(types.SimpleNamespace(link=Link()),
                                          {'library': J.LIBRARY, 'id': 'dev30610', 'sha256': 'a' * 64}, 'person', [])
        return cm2.exception

    def run_raising(self, err, n_small=2):
        its = self.items(n_small=n_small, n_full=0)
        api, beh = FK.make_api(J)

        def run(spec, cfg, policy, tok, final_plan=None, clock=None, store=None, drive=None, caps=None):
            if spec['task_id'] == its[0]['task_id']:
                raise err
            return beh(spec, cfg, policy, tok, final_plan=final_plan)
        api.run_episode = run
        j, _ = self.job(its, api=api, out=f'out_{len(os.listdir(self.tmp))}')
        return j, j.run()

    @needs_lfm3()                                   # p24c_start_error loads r2 (runner.episode.load_r2)
    def test_a_refused_start_through_p24c_is_a_void(self):
        err = self.p24c_start_error()
        self.assertTrue(str(err).startswith(J.START_REFUSED))
        j, code = self.run_raising(err)
        self.assertEqual(code, J.EXIT_DONE)
        ends = [x for x in self.lines(j) if not x.get('start')]
        self.assertEqual((ends[0]['outcome'], ends[0]['reason']), ('void', J.START_VOID))
        self.assertIsInstance(ends[0]['refusal'], str)
        self.assertTrue(ends[0]['refusal'].startswith(J.START_REFUSED), ends[0]['refusal'])
        self.assertIn(J.LIBRARY_REFUSAL, ends[0]['refusal'])
        self.assertEqual(ends[1]['outcome'], 'written')                 # the batch goes on
        rep = self.report(j)
        self.assertEqual((rep['counts']['void'], rep['counts']['start_void'], rep['harness']), (1, 1, None))

    def test_only_p24cs_fixed_start_text_is_a_void(self):
        for k, err in enumerate((RuntimeError('a harness fault: ' + FK.START_TEXT), ValueError(FK.START_TEXT),
                                 RuntimeError('r3a_start_face: ' + FK.LIB_TEXT))):
            with self.subTest(k):
                j, code = self.run_raising(err)
                self.assertEqual(code, J.EXIT_DONE)                      # another episode error: one example lost
                ends = [x for x in self.lines(j) if not x.get('start')]
                self.assertEqual(ends[0]['outcome'], 'refused')
                self.assertTrue(ends[0]['reason'].startswith('job_episode: '), ends[0]['reason'])
                self.assertEqual(self.report(j)['counts']['start_void'], 0)

    def test_an_oracle_failure_keeps_its_refused_call(self):
        its = self.items(n_small=4, n_full=0)
        api, beh = FK.make_api(J)
        ids = [it['task_id'] for it in its]
        beh.by.update({ids[0]: 'cell_lib', ids[1]: 'differs', ids[2]: 'cell_fail'})
        j, _ = self.job(its, api=api)
        self.assertEqual(j.run(), J.EXIT_DONE)
        ends = {x['task_id']: x for x in self.lines(j) if not x.get('start')}
        self.assertEqual((ends[ids[0]]['reason'], ends[ids[0]]['refusal']),
                         ('oracle_failed:cell_failed', f'skin.set_texture: {FK.LIB_TEXT} for this skin (ref d1)'))
        self.assertEqual((ends[ids[1]]['reason'], ends[ids[1]]['refusal']), ('rebuild_differs', None))
        self.assertEqual(ends[ids[2]]['refusal'], 'result 1')
        self.assertIsNone(ends[ids[3]]['refusal'])
        self.assertEqual(J.refused_call({'turn_log': [{'calls': [{'result': {'ok': True}}]},
                                                      {'calls': [{'result': {'ok': False, 'text': 'first'}},
                                                                 {'result': {'ok': False, 'text': 'second'}}]}]}),
                         'first')
        long = J.scrub_text('x' * 1000, (), J.REFUSAL_CHARS)
        self.assertEqual(len(long), J.REFUSAL_CHARS)

    def test_only_an_oracle_failure_with_a_failed_call_carries_a_refusal(self):
        failed = [{'committed': True, 'calls': [{'name': 'python', 'result': {'ok': False, 'text': 'over text'}}]}]
        clean = [{'committed': True, 'calls': [{'name': 'python', 'result': {'ok': True, 'text': 'fine'}}]}]
        for name, log, want in (('failed', failed, 'over text'), ('clean', clean, None)):
            with self.subTest(name):
                its = self.items(n_small=3, n_full=0)
                api, beh = FK.make_api(J)
                ids = [it['task_id'] for it in its]
                beh.by.update({ids[1]: 'differs', ids[2]: 'cell_fail'})
                beh.over = {'turn_log': log}                      # every result's turn log (the step saw its own)
                j, _ = self.job(its, api=api, out=f'out_{name}')
                self.assertEqual(j.run(), J.EXIT_DONE)
                ends = {x['task_id']: x for x in self.lines(j) if not x.get('start')}
                self.assertEqual([(ends[t]['outcome'], ends[t]['reason'], ends[t]['refusal']) for t in ids],
                                 [('written', None, None), ('refused', 'rebuild_differs', None),
                                  ('refused', 'oracle_failed:cell_failed', want)])

    def test_box_text_is_scrubbed_of_every_manifest_id(self):       # M2
        its = self.items(n_small=4, n_full=0)
        api, beh = FK.make_api(J)
        ids = [it['task_id'] for it in its]
        beh.by.update({ids[0]: 'start_planted', ids[1]: 'infra_planted', ids[3]: 'error_planted'})
        j, _ = self.job(its, api=api)
        self.assertEqual(j.run(), J.EXIT_HARNESS)
        ends = {x['task_id']: x for x in self.lines(j) if not x.get('start')}
        self.assertEqual([ends[t]['outcome'] for t in ids], ['void', 'void', 'written', 'harness'])
        self.assertIn('<hdri id>', ends[ids[0]]['refusal'])
        self.assertIn('<path>', ends[ids[0]]['refusal'])
        self.assertEqual(ends[ids[1]]['reason'], 'infra: the episode link failed near <hdri id>')   # final check m05
        self.assertIn('<hdri id>', ends[ids[3]]['reason'])
        tdir = os.path.join(j.job_dir, J.TASKS_DIR, J.task_dir_name({'task_id': ids[0], 'attempt': 1}))
        with open(os.path.join(tdir, J.DETAILS_NAME)) as f:          # the detail log knows every manifest id too
            self.assertEqual(len([json.loads(x) for x in f]), 2)
        for base, _d, names in os.walk(j.out_dir):                  # in no line, report, record or detail log
            for n in names:
                with open(os.path.join(base, n), 'rb') as f:
                    self.assertNotIn(FK.PLANTED.encode(), f.read(), n)
        self.assertIn('<hdri id>', self.report(j)['harness']['why'])

    def test_library_hits_on_every_outcome_line(self):           # S8: full texts, before any cut
        its = self.items(n_small=5, n_full=0)
        api, beh = FK.make_api(J)
        ids = [it['task_id'] for it in its]
        beh.by.update({ids[0]: 'lib_retry', ids[1]: 'cell_lib', ids[2]: 'start_refused', ids[3]: 'cell_fail'})
        j, _ = self.job(its, api=api)
        self.assertEqual(j.run(), J.EXIT_DONE)
        ends = {x['task_id']: x for x in self.lines(j) if not x.get('start')}
        self.assertEqual([(ends[t]['outcome'], ends[t]['library_hits']) for t in ids],
                         [('written', 1), ('refused', 1), ('void', 1), ('refused', 0), ('written', 0)])
        self.assertTrue(all(type(e['library_hits']) is int for e in ends.values()))
        long = 'x' * (J.REFUSAL_CHARS + 50) + FK.LIB_TEXT                      # past the refusal's cut
        res = {'turn_log': [{'calls': [{'result': {'ok': False, 'text': long}},
                                       {'result': {'ok': True, 'text': FK.LIB_TEXT}}]},
                            {'calls': [{'result': {'ok': False, 'text': FK.LIB_TEXT}}]}]}
        self.assertEqual(J.library_hits(res), 2)                 # every refused call of the turn log, ok calls never
        self.assertEqual(J.library_hits(res, RuntimeError(FK.START_TEXT)), 3)
        self.assertEqual(J.library_hits(None, RuntimeError('r3a_start_face refused: other')), 0)

    def test_the_detail_log(self):
        its = self.items(n_small=3, n_full=0)
        its[2]['spec']['setup'] = [{'name': 'env.set_hdri', 'args': {'hdri_id': 'hdri_setup_q'}}]
        api, beh = FK.make_api(J)
        ids = [it['task_id'] for it in its]
        beh.by.update({ids[0]: 'cell_lib', ids[2]: 'start_refused'})
        j, _ = self.job(its, api=api)
        os.environ[J.DETAIL_ENV] = 'the caller\'s value'
        self.addCleanup(os.environ.pop, J.DETAIL_ENV, None)
        self.assertEqual(j.run(), J.EXIT_DONE)
        self.assertEqual(os.environ.get(J.DETAIL_ENV), 'the caller\'s value')        # restored after each episode
        tdirs = [os.path.join(j.job_dir, J.TASKS_DIR, J.task_dir_name({'task_id': t, 'attempt': 1})) for t in ids]
        self.assertEqual(beh.env_seen, [os.path.join(d, J.DETAILS_RAW) for d in tdirs])
        self.assertEqual([os.listdir(d) for d in tdirs], [[J.DETAILS_NAME], [], [J.DETAILS_NAME]])
        for d in (tdirs[0], tdirs[2]):
            with open(os.path.join(d, J.DETAILS_NAME)) as f:
                rows = [json.loads(x) for x in f]
            self.assertEqual(len(rows), 1)
            self.assertEqual(set(rows[0]), {'ref', 'where', 'type', 'detail'})
            self.assertIn(FK.DETAIL_MARK, rows[0]['detail'])
            self.assertIn('<path>', rows[0]['detail'])
            self.assertIn('<hdri id>', rows[0]['detail'])
            self.assertNotIn('/', json.dumps(rows))
            self.assertNotIn('hdri_', json.dumps(rows))
        rep = self.report(j)
        self.assertEqual(rep['counts']['details'], 2)
        self.assertEqual(sorted(r for r in rep['files'] if r.startswith(J.JOB_DIR + os.sep + J.TASKS_DIR)),
                         sorted(os.path.relpath(os.path.join(d, J.DETAILS_NAME), j.out_dir) for d in
                                (tdirs[0], tdirs[2])))
        for base, _d, names in os.walk(j.out_dir):                # nothing of it in a record, an image or a report
            for n in names:
                if n != J.DETAILS_NAME:
                    with open(os.path.join(base, n), 'rb') as f:
                        self.assertNotIn(FK.DETAIL_MARK.encode(), f.read(), n)
        root = os.path.realpath(ROOT) + os.sep
        self.assertFalse(any(os.path.realpath(d).startswith(root) for d in tdirs))

    def test_a_detail_log_inside_the_repository_refuses(self):
        its = self.items(n_small=1, n_full=0)
        for rel in J.CODE_FILES:                  # the planned code at the patched root (S6's check passes)
            os.makedirs(os.path.dirname(os.path.join(self.tmp, rel)), exist_ok=True)
            shutil.copyfile(os.path.join(J.ROOT, rel), os.path.join(self.tmp, rel))
        with mock.patch.object(J, 'ROOT', self.tmp):
            j, beh = self.job(its)
            self.assertEqual(j.run(), J.EXIT_HARNESS)
        self.assertEqual(self.report(j)['harness']['kind'], 'details')
        self.assertEqual(beh.calls, [])

    def test_a_missing_code_file_refuses(self):                  # final check m09: absent is not at the sha
        its = self.items(n_small=1, n_full=0)
        gone = 2
        for i, rel in enumerate(J.CODE_FILES):
            if i != gone:
                os.makedirs(os.path.dirname(os.path.join(self.tmp, rel)), exist_ok=True)
                shutil.copyfile(os.path.join(J.ROOT, rel), os.path.join(self.tmp, rel))
        j, beh = self.job(its)                                   # the plan's shas, from the real tree
        with mock.patch.object(J, 'ROOT', self.tmp):
            self.assertEqual(j.run(), J.EXIT_HARNESS)
        h = self.report(j)['harness']
        self.assertEqual(h['kind'], 'setup')
        self.assertIn(f"CODE_FILES[{gone}] here is not at the plan's sha256", h['why'])
        self.assertEqual(beh.calls, [])

    def test_a_run_config_with_its_own_env_refuses(self):
        class WithEnv(FK.FakeRunConfig):
            def __init__(self, run_id, model, seed, licence_tag, mode='dev', dry_run=False, shot_records=None, **kw):
                super().__init__(run_id, model, seed, licence_tag, mode=mode, dry_run=dry_run,
                                 shot_records=shot_records, **kw)
                self.env = {}
        api, _ = FK.make_api(J, RunConfig=WithEnv)
        j, _ = self.job(self.items(n_small=1, n_full=0), api=api)
        self.assertEqual(j.run(), J.EXIT_HARNESS)
        self.assertEqual(self.report(j)['harness']['kind'], 'setup')
        self.assertIn('env', self.report(j)['harness']['why'])

    def test_scrub_details_forms(self):
        d = os.path.join(self.tmp, 'sd')
        os.makedirs(d)
        raw, out = os.path.join(d, J.DETAILS_RAW), os.path.join(d, J.DETAILS_NAME)
        self.assertEqual(J.scrub_details(raw, out, ()), 0)
        self.assertFalse(os.path.exists(out))
        with open(raw, 'w') as f:
            f.write('not json at /a/b.png\n\n' + json.dumps({'ref': 'd1', 'detail': 'x\n y'}) + '\n')
        self.assertEqual(J.scrub_details(raw, out, ()), 2)
        with open(out) as f:
            self.assertEqual([json.loads(x) for x in f], [{'unparsed': 'not json at <path>'},
                                                          {'ref': 'd1', 'where': 'None', 'type': 'None',
                                                           'detail': 'x y'}])
        self.assertFalse(os.path.exists(raw))
        os.symlink(out, raw)
        with self.assertRaises(J.JobError):
            J.scrub_details(raw, os.path.join(d, 'other.jsonl'), ())

    def test_the_task_folder_name_and_the_scrub_rule_are_r3a_renders(self):
        self.assertEqual(J.task_dir_name({'task_id': 'r3a_dev_small_000', 'attempt': 2}), 'r3a_dev_small_000.a2')
        odd = J.task_dir_name({'task_id': '../x y', 'attempt': 1})
        self.assertEqual(odd, J.sha256_bytes(b'../x y')[:16] + '.a1')
        import runner.r3a_render as RR
        self.assertEqual((J.DETAIL_CHARS, J.DETAIL_PATH.pattern, J.DETAIL_FILE.pattern, J.DETAIL_FILE.flags),
                         (RR.DETAIL_CHARS, RR.DETAIL_PATH.pattern, RR.DETAIL_FILE.pattern, RR.DETAIL_FILE.flags))
        self.assertEqual(J.scrub_text('a /p/q.png sky_1 and sky_12', ('sky_1', 'sky_12')),
                         RR.scrub_detail('a /p/q.png sky_1 and sky_12', ('sky_1', 'sky_12')))


# ================================================================= the start bridge through P24c's real checks
class TestStartBridge(SS.PB.Case):
    """start_adapter's spec through P24c's real runner.episode.r3a_prebegin (coordinator 17 Nov 18:3x). Small: REAL
    r3a_target.small_start output (a draw folder, split_guard ledger and people gate as m4_r3a_small_start_test
    builds them) as R2g-a's entry['start']. Full: an entry built to R2g-a's shape on P24c's own fixture
    (common.R3aFix): the spec with start_seed and refs carrying image_sha256 and shot = image_id, start {face, seed}
    beside it. R2g-a's real entries run end to end in the dry run on main."""

    def setUp(self):
        super().setUp()                                     # PB: self.tmp and a temp split_guard ledger
        import common as C
        self.C, self.RE = C, C.RE
        self.ptmp = tempfile.mkdtemp(prefix='t', dir=C.TMP_BASE)       # R3aFix's and the RunConfig's root
        self.addCleanup(shutil.rmtree, self.ptmp, True)
        self.fix = C.R3aFix(os.path.join(self.ptmp, 'fix'))
        self.task = next(t for t in C.D.dry_tasks(C.TEST_SEED) if t.get('family') == 'face_delta')

    def gate(self, rows):
        """A people gate over rows: (Gate, table, table sha256, report, report sha256)."""
        raw = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in rows).encode()
        tp = os.path.join(self.tmp, 'people_table.jsonl')
        with open(tp, 'wb') as f:
            f.write(raw)
        rraw = json.dumps({'go': True, 'dry_run': False, 'table_sha256': J.sha256_bytes(raw)}).encode()
        rp = os.path.join(self.tmp, 'people_report.json')
        with open(rp, 'wb') as f:
            f.write(rraw)
        return (SS.G.Gate(tp, J.sha256_bytes(raw), rp, J.sha256_bytes(rraw)), tp, J.sha256_bytes(raw), rp,
                J.sha256_bytes(rraw))

    def cfg(self, **people):
        kw = dict(self.fix.cfg_kw(), **people)
        return self.C.r3a_config('p26b-bridge', 'stub', 1, self.C.TEST_TAG, world_required='real',
                                 entry=self.C.FAKE_PROC, base_dir=self.ptmp, close_timeout=30.0, start_timeout=120.0,
                                 op_timeout=120.0, **kw)

    def ok(self, fn, *a):
        """fn(*a), whose exception is a test failure (the start must pass P24c's checks)."""
        try:
            return fn(*a)
        except Exception as e:                    # noqa: BLE001 - any refusal fails the test
            self.fail(f'raised {type(e).__name__}: {str(e)[:200]}')

    def spec(self, **kw):
        spec = self.C.small_spec(self.task, '/nonexistent', **dict(self.C.r3a_extra(), template='mh:standin', **kw))
        spec.pop('start_face', None)
        return spec

    def test_a_small_entry_from_real_small_start(self):
        pid = 'dev30600'
        rf, _run = self.claim()
        led = SS.T.Ledger(SS.DEV, rf, self.ledger)
        recs = [SS.record(pid, 30600), SS.record('dev30601', 30601)]
        sroot = os.path.join(self.tmp, 'stage')
        bd = SS.PB.block_folder(os.path.join(sroot, 'blk'), recs)
        g, tp, tsha, rp, rsha = self.gate([SS.row(r) for r in recs])
        start = SS.T.small_start(pid, g, led, bd)                        # REAL: R2g-a's entry['start'] (small)
        item = {'task_id': self.task['id'], 'spec': self.spec(kind='small', meta=copy.deepcopy(start['meta'])),
                'start': start}
        self.assertNotIn('refs', item['spec'])
        stage = {'root': sroot, 'blocks': {SS.DEV: 'blk'}}
        rc = {'people_table_sha256': tsha, 'people_report_sha256': rsha,
              'start_face': {'sha256': self.fix.start['sha256']}}
        spec = self.ok(J.start_adapter, item, rc, stage, sroot, 'r3a')
        self.assertEqual((spec.get('start_face'), spec.get('start_state')),
                         (start['face'], os.path.join(bd, pid, 'state.json')))
        self.assertEqual(self.RE.spec_problems(spec), [])
        pre = self.ok(self.RE.r3a_prebegin, spec, self.cfg(people_table=tp, people_table_sha256=tsha,
                                                           people_report=rp, people_report_sha256=rsha))
        self.assertEqual((pre['kind'], pre['start'], pre['images']), (self.RE.START_PERSON, start['face'], {}))
        self.assertEqual(pre['person'], {'id': pid, 'state': spec['start_state'], 'sha256': start['face']['sha256'],
                                         'recipe_sha256': start['recipe_sha256'], 'block': SS.DEV})
        self.assertEqual(pre['start_rows'], {'source': self.RE.START_SOURCE_PERSON, 'rows': start['setup'],
                                             'rows_sha256': start['setup_sha256']})     # the rows small_start gave

    def full_item(self):
        fix = self.fix
        refs = [dict(copy.deepcopy(r), shot=r['image_id']) for r in fix.refs]      # R2g-a: shot = image_id
        spec = self.spec(kind='full', meta=fix.meta(), refs=refs, start_seed=self.C.R3A_START_SEED)
        return {'task_id': self.task['id'], 'spec': spec,
                'start': {'face': fix.start_ref(), 'seed': self.C.R3A_START_SEED}}

    def test_a_full_entry_in_r2g_as_shape(self):
        fix, item = self.fix, self.full_item()
        stage = {'root': fix.root, 'blocks': {}}
        rc = {'people_table_sha256': fix.people[1], 'people_report_sha256': fix.people[3],
              'start_face': {'sha256': fix.start['sha256']}}
        spec = self.ok(J.start_adapter, item, rc, stage, fix.root, 'r3a')
        self.assertEqual((spec.get('start_face'), spec.get('start_seed')), (fix.start_ref(), self.C.R3A_START_SEED))
        self.assertEqual(self.RE.spec_problems(spec), [])
        pre = self.ok(self.RE.r3a_prebegin, spec, self.cfg())
        self.assertEqual((pre['kind'], pre['start'], pre['images']), (self.RE.START_POOL_MEAN, fix.start_ref(),
                                                                      fix.images))
        self.assertEqual(pre['start_rows'], {'source': self.RE.START_SOURCE_CALLS, 'seed': self.C.R3A_START_SEED,
                                             'episode_id': self.task['id'], 'calls': spec['setup']})
        self.assertEqual(pre['shots'], fix.records)             # f1: each ref's record from cfg.shot_records
        self.assertEqual(self.RE.episode_refs(spec['refs'], pre),
                         [dict(r, shot=fix.records[r['image_id']]) for r in spec['refs']])


# ================================================================= OracleStep on the real step API
class TestOracleStepReal(unittest.TestCase):
    """runner/episode.py's run_episode in mode 'dev' on the fake scene process (Sim2): OracleStep's turns run, its
    after_act reads what oracle_ports.last_result reads, and its close gives run_small's status."""

    @classmethod
    def setUpClass(cls):
        import common as T
        import importlib
        cls.T, cls.D, cls.P = T, T.D, T.P
        cls.OP = importlib.import_module('r2.oracle_ports')

    def setUp(self):
        self.h = self.T.TmpCase()
        self.h.setUp()

    def small(self, edit=None):
        t = next(t for t in self.D.dry_tasks(self.T.TEST_SEED) if t.get('family') == 'face_delta')
        spec = self.T.small_spec(t, self.h.task_file('small', t))
        script = self.P.Script.from_plan('code', self.P.small_plan(t))
        cells = [x['code'] for x in script.items if 'code' in x]
        P = self.P
        O = type('O', (), {'VERSION': 'fake', 'render_calls': staticmethod(P.render_calls),
                           'small_cells': staticmethod(lambda task: ((edit or list)(list(cells)),
                                                                     {'undo_kind': None}))})()
        return spec, cells, J.OracleStep({'spec': spec, 'oracle': {}}, False, O)

    def assistant_lasts(self, res):
        return [self.OP.last_result(r) for r in res['turn_log'] if 'calls' in r]

    def test_small_done(self):
        spec, cells, step = self.small()
        res = self.T.RE.run_episode(spec, self.h.cfg(), step, self.T.tok())
        self.assertIsNone(res['error'])
        info = step.close(res['end_reason'])
        self.assertEqual((info['status'], info['cells'], res['submitted']), ('done', len(cells), True))
        self.assertEqual(step.cell_ok + [step.submit_ok], [x['ok'] for x in self.assistant_lasts(res)])
        self.assertIsNone(J.refused_call(res))

    def test_small_failed_cell(self):
        def bad(cells):
            return ['raise ValueError("p26b test")'] + cells[1:]
        spec, cells, step = self.small(bad)
        res = self.T.RE.run_episode(spec, self.h.cfg(), step, self.T.tok())
        self.assertIsNone(res['error'])
        info = step.close(res['end_reason'])
        self.assertEqual((info['status'], info['fail_kind']), ('oracle_failed', 'cell_failed'))
        self.assertIs(step.cell_ok[0], False)
        self.assertIn('p26b test', J.refused_call(res))         # the real turn log's failed call (17 Nov 17:5x)

    def test_full_last_results_are_oracle_ports(self):
        D, P = self.D, self.P
        s, fault = D.dry_specs(self.T.TEST_SEED)[0][0]
        raw = {'id': 'p26b_full_0', 'dry': s}
        w = D.dry_world(raw['dry'])
        content = D.full_task_content({'budget': D.BUDGET}, w)
        k = iter([r['image_id'] for r in w.refs()])
        content = [x if x.get('type') != 'image' else {'type': 'image', 'ref': next(k)} for x in content]
        spec = {'task_id': raw['id'], 'kind': 'full', 'family': 'full_episode',
                'template': 'sim:' + self.h.task_file('full', raw), 'opening': [{'user': content}],
                'max_turns': D.TURN_CAP_FULL}
        items = P.full_script('code', {'budget': D.BUDGET}, w, fault, seed=D.seed_of('r2-fault', 0))[0].items
        seen, made = [], []

        class Pol:
            def __init__(self, task, frozen=None):
                made.append(task)
                self.i, self.status = 0, 'running'

            def next_turn(self, last=None):
                seen.append(last)
                if self.i >= len(items):
                    return None
                it = items[self.i]
                self.i += 1
                if it.get('submit'):
                    return P.render_calls([{'name': 'submit', 'args': {}}])
                return P.render_calls([{'name': 'python', 'args': {'code': it['code']}}])

            def close(self, last=None, stop=None):
                seen.append(last)
                self.status = 'done' if (last or {}).get('ok') else 'oracle_failed'

            def info(self):
                return {'oracle': 'fake', 'status': self.status, 'fail_kind': None, 'n_retries': 0, 'cells': self.i,
                        'units': 0}
        O = type('O', (), {'OraclePolicy': Pol, 'VERSION': 'fake',      # R3b: OracleStep asks full_policy for it
                           'full_policy': staticmethod(lambda task, oracle, frozen=None: Pol(task, frozen=frozen))})()
        step = J.OracleStep({'spec': spec}, False, O)
        self.assertEqual(made, [content])                               # the content the model reads
        res = self.T.RE.run_episode(spec, self.h.cfg(), step, self.T.tok())
        self.assertIsNone(res['error'])
        self.assertEqual(step.close(res['end_reason'])['status'], 'done')
        want = self.assistant_lasts(res)
        self.assertIsNone(seen[0])
        self.assertEqual(seen[1:], want)
        self.assertEqual(len(want), len(items))


if __name__ == '__main__':
    unittest.main()
