"""P26b: runner/r3a_dataset.py, the laptop side of R3a dataset mode.

The plan (every refusal, the pins and their provisional flags, the dry-run markers, pre-run drops), the schedule
(quotas, spares, voids and their caps, cuts, planned stops, holds and releases), ingest (byte-equal copies, every
fetch and record check), the keep chain on the REAL keep_time.KeepRun with the fake judge and the real screen
(runner/tests/keep_time_test.py's fixtures: rules a/b/c before the offer, rule 'e' through C13, the C13 latch),
close (L2a's names: plan.json, outcome_log.jsonl, kept_manifest.json, run_log.jsonl; select_kept and admitted() must
agree), replay, and that no reward or timing value changes a decision. The job runs on the fakes of P24c's and P25's
runner parts (r3a_dataset_fakes.py); R2g-a's families_r3a and R2i-a's keep_problems / record_tokens are fakes too.

    TMPDIR=/var/tmp/p26b_tmp nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_dataset_test.py
"""
import contextlib
import copy
import importlib.util
import json
import os
import re
import shutil
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load('keep_time_test_fixtures_p26b', os.path.join(HERE, 'keep_time_test.py'))
KT, FJ = T.KT, T.FJ
import runner.r3a_dataset as R  # noqa: E402
import runner.r3a_dataset_job as J  # noqa: E402
import r3a_dataset_fakes as FK  # noqa: E402
from testneeds import needs_dir  # noqa: E402

MIX = (('face_delta', None, None, 3, 1, 1), ('jaw', None, None, 2, 1, 1))
DRY_RUN = 'r3a-dry-t1'
PROD_RUN = 'r3a-ds250-t1'
UTC0 = '2026-11-17T00:00:00+00:00'
DEV_DRAW = '/data/chargen_data/agent_tmp/p26b/draw_r3a_dev'    # the dev draw test's default folder
WEIGHTS = {'CLASS_WEIGHTS': {'studio': 0.5, 'home': 0.5}, 'STUDIO_HDRI_P': 0.5, 'STUDIO_RIGS': {'studio': 1.0}}
WEIGHTS_FILE = json.dumps({'version': R.WEIGHTS_VERSION, 'source': 'mh_env/env_draw.py', 'weights': WEIGHTS}).encode()


def tearDownModule():
    T.tearDownModule()


class DSCase(T.KeepCase):
    """A dataset run on the fakes: self.FX (the staged tree), self.F (families_r3a), self.O (oracle_r2), and the
    keep-time fixtures of KeepCase (state, data, ledger, reader, clock, gate) for the run's KeepRun."""
    MODE, RUN_ID, LIBRARY, TAG = 'r3a', DRY_RUN, T.R3A_LIB, T.R3A_TAG
    DRY = True

    def setUp(self):
        super().setUp()
        blk = FK.DEV_BLOCK if self.DRY else FK.TRN_BLOCK
        self.FX = FK.Fixture(self.tmp, block=blk)
        FK.synthetic_d(self, J, self.FX.D)
        self.O, self.TB = FK.make_oracle(self.tmp)
        with open(self.O.__file__, 'rb') as f:
            self.osha = FK.sha(f.read())
        self.F = FK.make_families(MIX, {'train': 1, 'dev': 1})
        self.r2i = FK.FakeR2i()
        self.jstate = os.path.join(self.tmp, 'jstate')
        os.makedirs(self.jstate)
        self.n_out = 0
        self.beh = FK.Behaviours()

    # ---- the plan
    def rows(self):
        split = 'dev' if self.DRY else 'train'
        small = [self.FX.small_row(0, 'face_delta', index=0, split=split),
                 self.FX.small_row(1, 'face_delta', index=1, spare=True, split=split),
                 self.FX.small_row(2, 'jaw', index=0, split=split)]
        full = [self.FX.full_entry(10, 0, split=split), self.FX.full_entry(11, 1, spare=True, split=split)]
        return small, full

    def r3a_pins(self, **over):
        p = {'PREREG_R3A_SHA256': FK.PREREG, 'LICENCE_TAG_R3A': T.R3A_TAG, 'SYSTEM_PINS_R3A': {'s': 'b' * 64},
             'ORACLE_MODEL_R3A': J.model_of(self.osha), 'K_TABLE_R3A_SHA256': None, 'EVAL_SHOT_R3A_SHA256': None}
        p.update(over)
        return p

    def inputs(self, small=None, full=None, **over):
        if small is None:
            small, full = self.rows()
        cw = os.path.join(self.tmp, 'class_weights.json')
        inp = {'arm': 250, 'class_weights': {'path': cw, 'sha256': FK.write(cw, WEIGHTS_FILE)},
               'avoid': None if self.DRY else self.avoid_pin(self.default_test_list()),
               'dataset_run_id': DRY_RUN if self.DRY else PROD_RUN, 'dry_run': self.DRY,
               'eval_shot': dict(self.FX.eval_shot), 'expected_s': {'full': 100.0, 'small': 10.0}, 'extra_pins': {},
               'keep': {'generator_pin': T.GEN_PIN, 'ledger_path': self.ledger, 'mirror_root': None,
                        'pins': {k: v for k, v in T.PINS.items() if k != 'licence_tag'},
                        'state_root': self.state_root},
               'provisional': ['PREREG_R3A_SHA256', 'SYSTEM_PINS_R3A'] if self.DRY else [],
               'root': os.path.join(self.FX.D, 'ds'), 'run_config': self.FX.run_config(), 'seed': 7,
               'source': {'ledger_path': self.ledger, 'runid_file': os.path.join(self.tmp, 'no_runid')},
               'split': 'dev' if self.DRY else 'train', 'stage': self.FX.stage(),
               'target_table': dict(self.FX.target), 'task_lists': self.FX.lists(small, full)}
        inp.update(self.FX.gate_inputs())
        inp.update(over)
        return inp

    def make(self, inp=None, pins=None, api=None, episode_fn=None, O=None, weights_now=None, pins_file=None,
             test_list='default'):
        api = api or FK.make_api(J)[0]
        O, TB = O or (self.O, self.TB)
        if test_list == 'default':                     # production pins a test list; dry leaves it out
            test_list = None if self.DRY else self.default_test_list()
        return R.make_plan(inp or self.inputs(), self.F, O, TB, api, episode_fn or self.FX.small_episode,
                           refused_types=(FK.BuildError,), pins=None if pins_file else (pins or self.r3a_pins()),
                           clock=lambda: UTC0, weights_now=weights_now or (lambda: copy.deepcopy(WEIGHTS)),
                           pins_file=pins_file, test_list=test_list)

    def write_test_list(self, name, rows, raw=None):
        """A test list (rows of split 'test' unless a row names its own split; S5)."""
        p = os.path.join(self.tmp, 'test_lists', name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'wb') as f:
            f.write(raw if raw is not None else b''.join(json.dumps(dict({'split': 'test'}, **r)).encode() + b'\n'
                                                         for r in rows))
        return p

    def default_test_list(self):
        return self.write_test_list('r3a_test_small.jsonl', [{'task_id': 't0'}])

    def avoid_pin(self, path):
        """lists.json's avoid pin of a test list (S5: a production plan's test list is the list its lists avoided)."""
        with open(path, 'rb') as f:
            data = f.read()
        return {'path': path, 'sha256': FK.sha(data), 'n': len([x for x in data.split(b'\n') if x.strip()])}

    def coord_pins(self, name='r3a_pins_provisional', **over):
        """The coordinator's provisional pins folder's form in a stand-in pins folder (J.PINS_DIR patched for the test):
        its PREREG differs from the r3a_pins() fixture's, so a record carries the file's only if the job set it."""
        self.pdir = os.path.join(self.tmp, 'coord_pins')
        patcher = mock.patch.object(J, 'PINS_DIR', self.pdir)
        patcher.start()
        self.addCleanup(patcher.stop)
        kw = dict(tag=T.R3A_TAG, prereg='a' * 64)
        kw.update(over)
        return FK.pins_file(J, self.pdir, kw.pop('model', J.model_of(self.osha)), name=name, **kw)

    def dataset(self, **kw):
        plan, items = self.make(**kw)
        R.write_plan(plan, items, self.jstate)
        return R.Dataset(plan['root'], self.jstate, r2i=self.r2i)

    # ---- batches
    def run_batch(self, ds, cut=False, budget_s=None, api=None, crash_after=None):
        d = ds.next_batch()
        self.assertIsNotNone(d)
        k = len(ds.batches)
        self.n_out += 1
        out = os.path.join(self.FX.D, f'out{self.n_out}')
        if api is None:
            api, _ = FK.make_api(J, self.beh)
        j = FK.job(J, d, out, self.FX.L, api=api, budget_s=budget_s, oracle_mod=(self.O, self.TB),
                  clock=(lambda: 0.0) if budget_s is not None else None)
        code = j.run()
        if crash_after is not None:                       # the job died: no report
            os.remove(os.path.join(out, J.JOB_DIR, J.JOB_REPORT))
        ds.ingest(k, out, cut=cut)
        return k, code, out

    def keep_run(self, ds, tag='', **kw):
        """The dataset run's KeepRun; tag: its own state, data and judge-box folders (a second run of the same ID in
        one test)."""
        if tag:
            for d in ('state', 'data', 'box'):
                os.makedirs(os.path.join(self.tmp, f'{d}_{tag}'))
            self.reader = FJ.FakeReader(self.clock, os.path.join(self.tmp, f'box_{tag}'))
            kw.update(state_root=os.path.join(self.tmp, f'state_{tag}'),
                      data_root=os.path.join(self.tmp, f'data_{tag}'), reader=self.reader)
        return self.open(run_id=ds.run, run_log=os.path.join(ds.root, R.RUN_LOG), **kw)

    def read_pass(self, ds, kr, fails=()):
        for tid in fails:
            self.reader.profile[ds.tasks[tid]['record']['final_front']['sha256']] = FJ.TEEN
        self.read(kr)
        self.clock.advance(5)
        res = kr.run_pass()
        ds.adult_results(kr)
        return res

    def ids(self, ds):
        """{short name: task id}: F0, F1, A0, A1, B0 (the rows() order)."""
        small_ids = [t for t in ds.order if ds.pt[t]['kind'] == 'small']
        full_ids = [t for t in ds.order if ds.pt[t]['kind'] == 'full']
        return dict(zip(('F0', 'F1'), full_ids), **dict(zip(('A0', 'A1', 'B0'), small_ids)))

    def journal_evs(self, ds):
        with open(ds.jpath) as f:
            return [json.loads(x)['ev'] for x in f]


# ================================================================= the plan
class TestPlan(DSCase):
    def test_a_dry_plan_pins_everything_with_l2a_names(self):
        plan, _ = self.make()
        with open(self.ledger, 'rb') as f:                          # before any open re-checks it (N3)
            self.assertEqual({k: v['sha256'] for k, v in plan['ledger'].items()},
                             {'source': FK.sha(f.read()), 'keep': FK.sha(open(self.ledger, 'rb').read())})
        ds = self.dataset()
        p = ds.plan
        for k in ('dataset_run_id', 'task_lists', 'people_g14', 'target_table'):
            self.assertIn(k, p)
        self.assertEqual(set(p['task_lists']), {'full', 'small'})
        for k in ('full', 'small'):
            self.assertEqual(set(p['task_lists'][k]), {'path', 'sha256'})
        self.assertEqual(set(p['people_g14']), {'table', 'report'})
        self.assertEqual(set(p['people_g14']['table']), {'path', 'sha256'})
        self.assertEqual(set(p['target_table']), {'path', 'sha256'})
        self.assertEqual(p.get('not_for_training'), R.NOT_FOR_TRAINING)
        self.assertEqual(p['provisional'], ['PREREG_R3A_SHA256', 'SYSTEM_PINS_R3A'])
        self.assertIs(p['pins']['PREREG_R3A_SHA256']['provisional'], True)
        self.assertIs(p['pins']['ORACLE_MODEL_R3A']['provisional'], False)
        self.assertEqual(p['model'], 'oracle_r2:' + self.osha[:8])
        self.assertEqual(p['quota'], {'full_episode': 1, 'face_delta': 1, 'jaw': 1})
        self.assertEqual([t['kind'] for t in p['tasks']], ['full', 'full', 'small', 'small', 'small'])
        self.assertEqual(p['run_config']['people_table_sha256'], self.FX.gates[('people', 'table')]['sha256'])
        self.assertNotIn('dry_run', p['run_config'])
        with open(self.ledger, 'rb') as f:                          # ruled 17 Nov: the ledger's sha256 at plan time
            lsha = FK.sha(f.read())
        self.assertEqual(p['ledger'], {'source': {'path': self.ledger, 'sha256': lsha},
                                       'keep': {'path': self.ledger, 'sha256': lsha}})
        self.assertEqual(self.journal_evs(ds), ['plan'])
        with self.assertRaises(R.DatasetError):                     # a dataset run ID is used once
            plan, items = self.make()
            R.write_plan(plan, items, self.jstate)
        with open(os.path.join(ds.root, R.PLAN), 'rb') as f:
            self.assertNotIn(b'"age"', f.read())

    def test_a_dry_plan_takes_the_coordinators_pins_file(self):
        path = self.coord_pins()
        fsha = FK.sha(open(path, 'rb').read())
        msha = FK.sha(open(os.path.join(os.path.dirname(path), 'r3a_markers.py'), 'rb').read())
        ds = self.dataset(inp=self.inputs(provisional=list(R.PIN_NAMES)), pins_file=path)
        p = ds.plan
        self.assertEqual(p['pins_file'], {'path': os.path.realpath(path), 'sha256': fsha, 'markers_sha256': msha})
        want = {'PREREG_R3A_SHA256': 'a' * 64, 'LICENCE_TAG_R3A': T.R3A_TAG,
                'SYSTEM_PINS_R3A': {'system_r3a.txt': 'b' * 64}, 'ORACLE_MODEL_R3A': J.model_of(self.osha),
                'K_TABLE_R3A_SHA256': None}
        for k, v in want.items():
            self.assertEqual(p['pins'][k], {'value': v, 'provisional': True}, k)
        self.assertEqual(p['licence_tag'], T.R3A_TAG)
        d = ds.next_batch()
        with open(os.path.join(d, J.BATCH_NAME)) as f:
            self.assertEqual(json.load(f)['pins_file'], p['pins_file'])
        out = os.path.join(self.FX.D, 'out_pins')
        mod = FK.pins_module(J)
        code = FK.job(J, d, out, self.FX.L, api=FK.make_api(J, self.beh, pins=mod)[0], oracle_mod=(self.O, self.TB)).run()
        self.assertEqual(code, J.EXIT_DONE)
        ds.ingest(1, out)
        self.assertIsNone(ds.stopped)
        with open(os.path.join(out, J.JOB_DIR, J.JOB_REPORT)) as f:
            self.assertEqual(json.load(f)['pins_set'], want)
        n = 0
        with open(os.path.join(ds.root, DRY_RUN + '.b1', 'records.jsonl')) as f:
            for ln in f:
                r = json.loads(ln)
                n += 1
                self.assertEqual(r['provenance']['licence_tag'], want['LICENCE_TAG_R3A'])
                self.assertEqual(r['provenance']['model'], want['ORACLE_MODEL_R3A'])
                self.assertEqual(r['meta']['runner']['prereg_sha256'], want['PREREG_R3A_SHA256'])
        self.assertGreater(n, 0)

    def test_the_test_list_dry(self):
        self.assertNotIn('test_list', self.make()[0])                  # dry: the key is left out (R2i-a: absent)
        syn = [{'synthetic': 'planted', 'history': [], 'instruction': 'x'}]
        path = self.write_test_list('SYNTHETIC_test_small.jsonl', syn)
        plan, _ = self.make(test_list=path)
        self.assertEqual(plan.get('test_list'), {'path': os.path.realpath(path),
                                                 'sha256': FK.sha(open(path, 'rb').read())})
        link = os.path.join(self.tmp, 'test_lists', 'SYNTHETIC_link.jsonl')
        os.symlink(path, link)
        cases = {
            'not named synthetic': self.write_test_list('test_small.jsonl', syn),
            'a row not marked': self.write_test_list('SYNTHETIC_b.jsonl', syn + [{'history': []}]),
            'an empty mark': self.write_test_list('SYNTHETIC_c.jsonl', [{'synthetic': ' '}]),
            'a link': link,
            'relative': 'SYNTHETIC_test_small.jsonl',
            'empty': self.write_test_list('SYNTHETIC_d.jsonl', [], raw=b''),
            'not objects': self.write_test_list('SYNTHETIC_e.jsonl', [], raw=b'[1]\n'),
            'not JSON': self.write_test_list('SYNTHETIC_f.jsonl', [], raw=b'{x\n'),
        }
        for name, p in cases.items():
            with self.subTest(name), self.assertRaises(R.DatasetError):
                self.make(test_list=p)

    def test_a_pins_file_refusals(self):
        path = self.coord_pins()
        other = FK.pins_file(J, os.path.join(self.tmp, 'not_coord'), J.model_of(self.osha), tag=T.R3A_TAG)
        badm = self.coord_pins(name='badm', model='oracle_r2:00000000')
        badt = self.coord_pins(name='badt', tag='test')
        nomk = self.coord_pins(name='nomk', markers=False)
        allp = self.inputs(provisional=list(R.PIN_NAMES))
        cases = {
            'not every pin provisional': dict(inp=self.inputs(), pins_file=path),
            'outside the pins folder': dict(inp=allp, pins_file=other),
            'another oracle\'s model': dict(inp=allp, pins_file=badm),
            'the test tag': dict(inp=allp, pins_file=badt),
            'a folder without r3a_markers.py': dict(inp=allp, pins_file=nomk),
        }
        for name, kw in cases.items():
            with self.subTest(name), self.assertRaises(R.DatasetError):
                self.make(**kw)

    def test_the_shot_records_ride_in_the_run_config(self):
        small, full = self.rows()
        plan, _ = self.make(inp=self.inputs(small, full))
        sr = plan['run_config']['shot_records']
        self.assertEqual(sr, {'path': os.path.join(self.FX.L, 'shots', 'shot_records.jsonl'),
                              'sha256': FK.sha(open(sr['path'], 'rb').read())})
        inp = self.inputs(small, full)
        ref = full[0]['spec']['refs'][1]['image_id']
        inp['run_config']['shot_records'] = self.FX.shot_records(drop={ref})
        with self.assertRaisesRegex(R.DatasetError, 'no shot record of its image'):
            self.make(inp=inp)
        for name, bad in (('none', None), ('another sha', dict(sr, sha256='0' * 64)), ('a path only', {'path': 'x'})):
            with self.subTest(name):
                try:
                    self.make(inp=self.inputs(small, full, run_config=dict(self.FX.run_config(), shot_records=bad)))
                except R.DatasetError as e:
                    self.assertIn('the run config: ', str(e))
                except Exception as e:                  # noqa: BLE001 - only a DatasetError is a refusal
                    self.fail(f'{type(e).__name__}: {e}')
                else:
                    self.fail('not refused')
        p = self.FX.shot_records()['path']
        with open(p, 'rb') as f:
            data = f.read()
        for name, raw in (('not canonical', data.replace(b'":', b'": ', 1)),
                          ('twice', data + data.splitlines(keepends=True)[0])):
            with self.subTest(name):
                inp = self.inputs(small, full, run_config=dict(self.FX.run_config()))
                with open(p, 'wb') as f:
                    f.write(raw)
                inp['run_config']['shot_records'] = {'path': p, 'sha256': FK.sha(raw)}
                with self.assertRaisesRegex(R.DatasetError, 'shot records'):
                    self.make(inp=inp)

    def test_the_ledgers_are_read_at_plan_time(self):
        nr = os.path.join(self.tmp, 'no_runid')
        for inp, want in ((self.inputs(source={'ledger_path': os.path.join(self.tmp, 'no_ledger.json'),
                                               'runid_file': nr}), 'the source ledger cannot be read'),
                          (self.inputs(keep=dict(self.inputs()['keep'], ledger_path='block_ledger.json')),
                           'the keep ledger_path is an absolute path'),
                          (self.inputs(source={'ledger_path': self.ledger}), 'source is exactly')):
            with self.subTest(want=want), self.assertRaisesRegex(R.DatasetError, want):
                self.make(inp=inp)

    def test_refusals(self):
        def inp(**over):
            return self.inputs(**over)
        small, full = self.rows()
        trn_full = copy.deepcopy(full)
        trn_full[0]['split'] = 'train'
        other_blk = copy.deepcopy(small)
        bad_link = os.path.join(self.FX.L, 'gates', 'link.jsonl')
        os.symlink(self.FX.gates[('people', 'table')]['path'], bad_link)
        out_gate = os.path.join(self.FX.D, 'outside_gate.jsonl')
        FK.write(out_gate, b'people table\n')
        cases = {
            'production run id in a dry plan': dict(inp=inp(dataset_run_id='r3a-ds250-x')),
            'a block-claim-like id': dict(inp=inp(dataset_run_id='r3a-dev30600')),
            'arm 2500': dict(inp=inp(arm=2500)),
            'split': dict(inp=inp(split='train')),
            'dry_run not a bool': dict(inp=inp(dry_run=1)),
            'an extra input key': dict(inp=dict(inp(), extra=1)),
            'provisional name': dict(inp=inp(provisional=['K_TABLE_R3A_SHA256'])),
            'ORACLE_MODEL_R3A None': dict(pins=self.r3a_pins(ORACLE_MODEL_R3A=None)),
            'ORACLE_MODEL_R3A another sha8': dict(pins=self.r3a_pins(ORACLE_MODEL_R3A='oracle_r2:00000000')),
            'LICENCE_TAG_R3A None': dict(pins=self.r3a_pins(LICENCE_TAG_R3A=None)),
            'root off D:': dict(inp=inp(root=os.path.join(self.tmp, 'ds'))),
            'stage root off D:': dict(inp=inp(stage=dict(self.FX.stage(), root=self.tmp))),
            'a changed gate': dict(inp=inp(people_g14={'table': dict(self.FX.gates[('people', 'table')],
                                                                     sha256='0' * 64),
                                                       'report': self.FX.gates[('people', 'report')]})),
            'a gate outside the stage root': dict(inp=inp(people_g14={
                'table': {'path': out_gate, 'sha256': FK.sha(b'people table\n')},
                'report': self.FX.gates[('people', 'report')]})),
            'a link as a pin': dict(inp=inp(people_g14={
                'table': {'path': bad_link, 'sha256': self.FX.gates[('people', 'table')]['sha256']},
                'report': self.FX.gates[('people', 'report')]})),
            'run_config names dry_run': dict(inp=inp(run_config=dict(self.FX.run_config(), dry_run=True))),
            'run_config names a gate': dict(inp=inp(run_config=dict(self.FX.run_config(), people_table='/x'))),
            'keep keys': dict(inp=inp(keep={'generator_pin': 'x'})),
            'expected_s': dict(inp=inp(expected_s={'full': 0, 'small': 1})),
            'task lists': dict(inp=inp(task_lists={'full': self.FX.lists(small, full)['full']})),
            'a full slot of another split': dict(inp=inp(task_lists=self.FX.lists(small, trn_full))),
            'a small row of another split': dict(inp=inp(task_lists=self.FX.lists(
                [dict(r, split='eval') for r in small], full))),
            'a list changed after pinning': 'changed',
            'select_kept refuses': dict(inp=inp(task_lists=self.FX.lists(
                small[:1] + [dict(small[1], index=0)] + small[2:], full))),
            'a quota key with no rows': dict(inp=inp(task_lists=self.FX.lists(small[:2], full))),
            'a label key in an item': dict(episode_fn=lambda row: dict(self.FX.small_episode(row),
                                                                     runner={'groom_builder': 'x', 'age': 'f'})),
            'the oracle refuses a full task': dict(inp=inp(task_lists=self.FX.lists(
                small, [self.FX.full_entry(10, 0, light='')] + full[1:]))),
            'the runner refuses a spec': dict(api=FK.make_api(J, spec_problems=lambda s: ['no'])[0]),
            'the start adapter refuses': dict(episode_fn=self.bad_start),
            'a dry item of another block': dict(episode_fn=self.other_block),
            'the draw code has other class weights': dict(weights_now=lambda: dict(WEIGHTS, STUDIO_HDRI_P=0.6)),
            'a class-weights pin of another form': dict(
                weights_now=lambda: {'CLASS_WEIGHTS': WEIGHTS['CLASS_WEIGHTS']}),
        }
        want = {                                          # each case's own check (a later check never stands in)
            'production run id in a dry plan': 'a dry dataset run ID is r3a-dry-<name>',
            'a block-claim-like id': 'a dry dataset run ID is r3a-dry-<name>',
            'arm 2500': 'dataset mode builds the 250 arm only',
            'split': "a dry plan runs split 'dev'",
            'dry_run not a bool': 'dry_run is a bool',
            'an extra input key': 'the plan inputs are exactly',
            'provisional name': 'provisional is a list of distinct names',
            'ORACLE_MODEL_R3A None': 'ORACLE_MODEL_R3A is not pinned',
            'ORACLE_MODEL_R3A another sha8': 'ORACLE_MODEL_R3A is not oracle_r2:<sha8',
            'LICENCE_TAG_R3A None': 'LICENCE_TAG_R3A is not pinned',
            'root off D:': 'per-person data lives strictly under',
            'stage root off D:': 'the stage root is',
            'a changed gate': 'people_g14.table: not at its pinned sha256',
            'a gate outside the stage root': 'people_g14.table: an episode opens it, so it lies under the stage root',
            'a link as a pin': 'people_g14.table: not a regular file',
            'run_config names dry_run': 'run_config never names dry_run',
            'run_config names a gate': 'run_config never names dry_run',
            'keep keys': 'keep is exactly',
            'expected_s': 'expected_s is {full, small} seconds',
            'task lists': 'task_lists is {full, small}',
            'a full slot of another split': "a full slot of split 'train' in a dev plan",
            'a small row of another split': 'a small row (generate) of split dev',
            'a list changed after pinning': 'the small task list: not at its pinned sha256',
            'select_kept refuses': 'select_kept refuses the lists',
            'a quota key with no rows': 'the task lists do not hold exactly the quota keys',
            'a label key in an item': 'R-1: a label key',
            'the oracle refuses a full task': 'oracle_r2 refuses the task',
            'the runner refuses a spec': 'spec: no',
            'the start adapter refuses': "start: the small start's state is not",
            'a dry item of another block': "a dry-run item's meta.block is the r3a_dev block",
            'the draw code has other class weights': "the env draw's weights are not the pinned class weights",
            'a class-weights pin of another form': "the env draw's weights are not the pinned class weights",
        }
        self.assertEqual(set(want), set(cases))
        for name, kw in cases.items():
            with self.subTest(name):
                if kw == 'changed':                       # a copy of the pinned list, changed: the pin refuses it
                    i = inp()
                    p = i['task_lists']['small']['path'] + '.changed'
                    shutil.copyfile(i['task_lists']['small']['path'], p)
                    with open(p, 'ab') as f:
                        f.write(b'\n')
                    i['task_lists']['small'] = dict(i['task_lists']['small'], path=p)
                    kw = dict(inp=i)
                with self.assertRaisesRegex(R.DatasetError, re.escape(want[name])):     # its own check's words
                    self.make(**kw)
        self.O.frozen = False                             # a dry plan runs an unfrozen oracle ...
        self.make()
        self.assertEqual(os.listdir(self.jstate), [])

    def bad_start(self, row):
        ep = self.FX.small_episode(row)
        pid = row['person_id']
        ep['start']['registry_entry'][pid]['sha256'] = '0' * 64
        return ep

    def other_block(self, row):
        ep = self.FX.small_episode(row)
        ep['spec']['meta']['block'] = FK.TRN_BLOCK
        ep['start']['block'] = FK.TRN_BLOCK
        return ep

    def test_pre_run_drops(self):
        def ep(row):
            if row['family'] == 'jaw':
                raise FK.BuildError('the person is refused')
            return self.FX.small_episode(row)
        ds = self.dataset(episode_fn=ep)
        jaw = [t for t in ds.order if ds.pt[t]['quota_key'] == 'jaw']
        self.assertEqual(ds.plan['pre_run'], {jaw[0]: 'pre_run:BuildError'})
        self.assertEqual(ds.items[jaw[0]]['spec'], None)
        self.assertNotIn(jaw[0], ds.runnable())

        def boom(row):
            raise ValueError('not a refusal type')
        with self.assertRaises(ValueError):
            self.make(episode_fn=boom)

    def test_r1_hook_blocks_label_opens(self):
        self.assertIs(R.install_hook, J.install_hook)            # S7: one hook, the job's (plan, job and ingest)
        self.assertIs(R.BLOCKED, J.BLOCKED)
        R.install_hook()
        for name in ('presets_meta.json', 'u9_labels/x.json'):
            p = os.path.join(self.tmp, name)
            with self.assertRaises(PermissionError):
                open(p, 'rb')
        self.assertEqual(R.label_key_hits({'a': [{'age': 1}, {'b': {'age': 2}}]}), 2)


class TestProductionPlan(DSCase):
    DRY = False
    RUN_ID = PROD_RUN

    def test_production_refuses_every_dry_marker_and_provisional_pins(self):
        ds = self.dataset()
        self.assertNotIn('not_for_training', ds.plan)
        self.assertIs(ds.plan['oracle']['frozen_required'], True)
        cases = {
            'a dry run id': dict(inp=self.inputs(dataset_run_id='r3a-dry-x')),
            'provisional pins': dict(inp=self.inputs(provisional=['PREREG_R3A_SHA256'])),
            'the dev split': dict(inp=self.inputs(split='dev')),
            'a dev-block item': dict(episode_fn=self.dev_block),
            'a pins file': dict(pins_file=self.coord_pins()),
        }
        want = {'a dry run id': 'a production dataset run ID is r3a-ds250-<name>',
                'provisional pins': 'a production plan takes no provisional pin',
                'the dev split': "a production plan runs split 'train'",
                'a dev-block item': 'a production item of the r3a_dev block',
                'a pins file': 'a production plan takes no pins file'}
        for name, kw in cases.items():
            with self.subTest(name), self.assertRaisesRegex(R.DatasetError, re.escape(want[name])):
                self.make(**kw)
        with self.assertRaisesRegex(R.DatasetError, 'a production plan takes no pins file'):   # first, by name
            self.make(pins_file=self.coord_pins(name='prod'))

    def test_production_pins_the_test_list(self):
        path = self.write_test_list('r3a_test_small_prod.jsonl', [{'task_id': 'a'}, {'task_id': 'b'}])
        plan, _ = self.make(inp=self.inputs(avoid=self.avoid_pin(path)), test_list=path)
        self.assertEqual(plan.get('test_list'), {'path': os.path.realpath(path),
                                                 'sha256': FK.sha(open(path, 'rb').read())})
        with self.assertRaisesRegex(R.DatasetError, 'pins R2g-a'):
            self.make(test_list=None)
        for name, p in (('named', self.write_test_list('SYNTHETIC_p.jsonl', [{'task_id': 'a'}])),
                        ('a row', self.write_test_list('r3a_p2.jsonl', [{'task_id': 'a'}, {'synthetic': 'x'}]))):
            with self.subTest(name), self.assertRaisesRegex(R.DatasetError, 'no synthetic test list'):
                self.make(test_list=p)
        for frozen, standin in ((False, False), (True, True)):
            O, TB = FK.make_oracle(os.path.join(self.tmp, f'o{frozen}{standin}'), frozen=frozen, standin=standin)
            with open(O.__file__, 'rb') as f:
                sha = FK.sha(f.read())
            with self.subTest(frozen=frozen, standin=standin), \
                    self.assertRaisesRegex(R.DatasetError, 'needs oracle_r2 frozen with tables that are not stand-ins'):
                self.make(O=(O, TB), pins=self.r3a_pins(ORACLE_MODEL_R3A=J.model_of(sha)))

    def test_the_test_list_is_the_test_split_its_lists_avoided(self):       # S5
        other = self.write_test_list('r3a_test_other.jsonl', [{'task_id': 'x'}])
        mixed = self.write_test_list('r3a_test_mixed.jsonl', [{'task_id': 'a'}, {'task_id': 'b', 'split': 'eval'}])
        cases = {
            'a row of another split': (dict(inp=self.inputs(avoid=self.avoid_pin(mixed)), test_list=mixed),
                                       "every test-list row is of split 'test'"),
            'not the avoided list': (dict(test_list=other), 'the test list is not the list its task lists avoided'),
            'lists built without --avoid': (dict(inp=self.inputs(avoid=None)), 'built with --avoid'),
            'an avoid pin of another form': (dict(inp=self.inputs(avoid={'path': other})), 'avoid is None or'),
        }
        for name, (kw, want) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(R.DatasetError, re.escape(want)):
                self.make(**kw)

    def test_production_runs_main_pin_rules_and_pins_the_code(self):      # S6
        with self.assertRaisesRegex(R.DatasetError, re.escape('r3a_pins.pin_problems: PREREG_R3A_SHA256 is not')):
            self.make(pins=self.r3a_pins(PREREG_R3A_SHA256='not a sha'))
        plan, _ = self.make()
        self.assertEqual(plan['code'], J.code_shas())
        self.assertEqual(set(plan['code']), set(J.CODE_FILES))

    def test_production_items_are_of_their_splits_block(self):           # N1
        def other_person(row):
            ep = self.FX.small_episode(row)
            ep['spec']['meta']['person_id'] = 'dev30250'          # an eval-block person in a train item
            return ep
        cases = {
            'a small item of another block': (dict(episode_fn=self.block_of('dev30200-dev30259')),
                                              "a production small item's meta.block is not its split's block"),
            'a person outside the block': (dict(episode_fn=other_person),
                                           "a production item's person is not of its meta.block"),
            'a staged block of no split': (dict(inp=self.inputs(stage=dict(self.FX.stage(), blocks={
                FK.TRN_BLOCK: self.FX.blk_rel, 'dev30200-dev30259': 'blocks/x'}))),
                                           'a staged block is no block of the plan\'s split'),
        }
        for name, (kw, want) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(R.DatasetError, re.escape(want)):
                self.make(**kw)
        F = self.F
        for name in ('SPLITS', 'FULL_SPLITS'):                    # no table: fail closed until R2g-a's lands
            with self.subTest(name), mock.patch.object(F, name, {}):
                try:
                    self.make()
                except R.DatasetError as e:
                    self.assertIn(f'families_r3a.{name}', str(e))
                except Exception as e:                          # noqa: BLE001 - the guard itself refuses
                    self.fail(f'{type(e).__name__}, not the fail-closed refusal')
                else:
                    self.fail('a plan without the split tables')

    def test_the_fixture_split_tables_have_r2g_as_form(self):     # N1: R2g-a's real tables, in the fixture's form
        """split_blocks reads the real tables for every split a dataset run takes, and the fixture's tables have
        their form: one block for small and full, named 'dev<lo>-dev<hi>'. The values differ: the real tables now
        hold a later draw's blocks, while this dataset mode keeps R3a's dev block (R3A_DEV_BLOCK), which the
        fixture's dev split holds."""
        import importlib
        import runner.episode as EP
        EP.load_r2()
        try:
            real = importlib.import_module('r2.families_r3a')
        except ImportError:
            self.skipTest('this tree has no R2g-a families_r3a')
        for split in ('train', 'dev'):
            for name, F in (('real', real), ('fixture', self.F)):
                with self.subTest(split=split, table=name):
                    got = R.split_blocks(F, split)
                    self.assertEqual(sorted(got), ['full', 'small'])
                    self.assertEqual(got['small'], got['full'])
                    blk, lo, hi = got['small']
                    self.assertLessEqual(lo, hi)
                    self.assertEqual(blk, f'dev{lo}-dev{hi}')
        self.assertEqual(R.split_blocks(self.F, 'dev')['small'][0], R.R3A_DEV_BLOCK)

    def block_of(self, blk):
        def fn(row):
            ep = self.FX.small_episode(row)
            ep['spec']['meta']['block'] = blk
            return ep
        return fn

    def dev_block(self, row):
        ep = self.FX.small_episode(row)
        ep['spec']['meta']['block'] = FK.DEV_BLOCK
        return ep

    def test_a_dry_record_never_enters_a_production_run(self):
        ds = self.dataset()
        k, code, out = self.run_batch(ds)
        ids = self.ids(ds)
        rec = json.loads(ds._record_line(ds.tasks[ids['F0']]['record']))
        marker = "the record's dry-run marker is not the plan's"
        for edit, why in ((lambda r: r['meta']['runner'].update(dry_run=True), marker),
                          (lambda r: r['meta'].update(block=FK.DEV_BLOCK),
                           "the record's block is not the plan's (dry: the r3a_dev block, and only then)"),
                          (lambda r: r['meta']['runner'].pop('dry_run'), marker),
                          (lambda r: r['meta'].update(not_for_training=R.NOT_FOR_TRAINING),
                           'a record carries a not_for_training stamp')):
            r = copy.deepcopy(rec)
            edit(r)
            d2 = R.Dataset(ds.root, self.jstate, r2i=self.r2i)
            # an item of the record's block (one past the plan's checks): only the plan-block rule can catch it
            d2.items[ids['F0']]['spec']['meta']['block'] = r['meta']['block']
            with self.assertRaises(R.HarnessStop):
                d2._record_matches(ids['F0'], rec['provenance']['run_id'], r, rec['meta']['runner']['final_front'])
            self.assertIn(why, d2.stopped['why'])
            os.remove(os.path.join(ds.root, R.STOP))
            with open(ds.jpath, 'rb') as f:
                lines = f.read().split(b'\n')[:-1]
            with open(ds.jpath, 'wb') as f:                  # the test's own journal: drop the stop line again
                f.write(b'\n'.join(lines[:-1]) + b'\n')

    def test_a_provisional_tag_cannot_differ_from_the_ruled_one(self):
        """Ruling 4's export-time flip (a record written under a provisional licence tag fails check_record once the
        frozen tag is pinned) is gone with P24c: LICENCE_TAG_R3A must equal r3a_markers.LICENCE_TAG, so a
        dry record's tag is the frozen one. What marks a dry record is meta.runner.dry_run with its 'r3a-dry-' run ID
        (P24c's check_record ties the two; TestDryRun checks every dry record carries it)."""
        import runner.r3a_pins as PN
        if not hasattr(PN, 'R3A_LICENCE_TAG'):
            self.skipTest('this tree\'s r3a_pins predates P24c\'s markers tag (716156e)')
        base = dict(PREREG_R3A_SHA256='a' * 64, SYSTEM_PINS_R3A={'system_r3a.txt': 'b' * 64})
        with mock.patch.multiple(PN, LICENCE_TAG_R3A='R3a provisional dry-run tag', **base):
            self.assertTrue(any('r3a_markers.LICENCE_TAG' in str(p) for p in PN.pin_problems()))
        with mock.patch.multiple(PN, LICENCE_TAG_R3A=PN.R3A_LICENCE_TAG, **base):
            self.assertEqual(PN.pin_problems(), [])
        self.assertEqual(PN.R3A_LICENCE_TAG, FK.TAG)


# ================================================================= a whole dry run
class TestDryRun(DSCase):
    @T.needs_screen
    @T.needs_judge
    def test_a_dry_run_end_to_end(self):
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by[ids['A0']] = 'cell_fail'
        k, code, _ = self.run_batch(ds)
        self.assertEqual(code, J.EXIT_DONE)
        self.assertEqual(ds.batches[1]['tasks'], [(ids['F0'], 1), (ids['A0'], 1), (ids['B0'], 1)])
        self.assertIsNone(ds.tasks[ids['A0']]['outcome'])       # a refused call: one oracle re-run first
        self.assertEqual(ds.tasks[ids['A0']]['attempts'][0]['class'], R.RERUN)
        kr = self.keep_run(ds)
        ds.keep_chain(kr)
        self.assertEqual(ds.queued(), [ids['F0'], ids['B0']])
        self.run_batch(ds)                                      # A0's re-run fails again: the drop counts now
        self.assertEqual(ds.batches[2]['tasks'], [(ids['A0'], 2)])
        self.assertEqual(ds.tasks[ids['A0']]['outcome'], 'refused:oracle_failed:cell_failed')
        self.run_batch(ds)                                      # the spare A1 runs only now
        self.assertEqual(ds.batches[3]['tasks'], [(ids['A1'], 1)])
        ds.keep_chain(kr)
        self.assertIsNone(ds.next_batch())                      # nothing may start: every key is in flight
        res = self.read_pass(ds, kr, fails=[ids['B0']])
        self.assertEqual(res['rc'], 0)
        self.assertEqual({t: ds.tasks[t]['outcome'] for t in (ids['F0'], ids['A1'], ids['B0'])},
                         {ids['F0']: 'kept', ids['A1']: 'kept', ids['B0']: 'refused:adult'})
        self.assertIsNone(ds.next_batch())                      # jaw ran out of rows (short), the others are full
        mfst = ds.close(self.F.select_kept, kr.admitted(), hdri_coverage=ds.hdri_coverage(
            {'hdri_pick_0': {'class': 'studio'}, 'hdri_pick_1': {'class': 'outdoor'}}))
        # L2a's names
        self.assertEqual(mfst['dataset_run_id'], DRY_RUN)
        self.assertEqual(mfst['plan_sha256'], ds.plan_sha256)
        self.assertEqual(mfst['admitted'], kr.admitted())
        self.assertEqual([r['task_id'] for r in mfst['records']], [ids['F0'], ids['A1']])
        for r in mfst['records']:
            self.assertEqual(set(r), {'record_sha256', 'task_id', 'quota_key', 'n_tokens', 'front_sha256'})
            self.assertEqual(r['n_tokens'], 900)
        self.assertEqual(mfst['not_for_training'], R.NOT_FOR_TRAINING)
        self.assertEqual(mfst['keep_rate'], {'kept': 2, 'ended_non_void': 4, 'rate': 0.5})
        # ruled 17 Nov (one form): offered = every record offer() saw, kept or not, at record_tokens' count
        self.assertNotIn('runs', mfst)
        self.assertEqual(mfst['offered'], {ds.tasks[t]['record']['record_sha256']: 900
                                          for t in (ids['F0'], ids['A1'], ids['B0'])})
        self.assertEqual(mfst['counts'], {'kept': 2, 'offered': len(mfst['offered'])})
        with open(os.path.join(ds.root, R.OUTCOME_LOG), 'rb') as f:              # R2i-a re-hashes the file
            self.assertEqual(mfst['outcome_log_sha256'], FK.sha(f.read()))
        with open(os.path.join(ds.root, R.OUTCOME_LOG)) as f:
            log = [json.loads(x) for x in f]
        for ln in log:
            self.assertEqual(set(ln), {'task_id', 'quota_key', 'index', 'spare', 'attempts', 'outcome'})
            self.assertIsInstance(ln['attempts'], list)
        got = {ln['task_id']: ln['outcome'] for ln in log}
        self.assertEqual(got, {ids['F0']: 'kept', ids['F1']: 'not_run', ids['A0']: 'refused:oracle_failed:cell_failed',
                               ids['A1']: 'kept', ids['B0']: 'refused:adult'})
        txt = {'reason': 'oracle_failed:cell_failed', 'refusal': 'result 1'}     # M2: the texts from the D: copies
        self.assertEqual(log[2]['attempts'], [{'k': 1, 'class': R.RERUN, 'reason': 'oracle_failed:cell_failed',
                                               'text_sha256': R.text_sha(**txt), 'library_hits': 0, 'text': txt},
                                              {'k': 2, 'class': 'refused', 'reason': 'oracle_failed:cell_failed',
                                               'text_sha256': R.text_sha(**txt), 'library_hits': 0, 'text': txt}])
        self.assertEqual((mfst['start_voids'], mfst['oracle_reruns'], mfst['library_hits']),
                         ({'n': 0, 'next': {}}, {'n': 1, 'next': {'refused': 1}}, 0))
        self.assertEqual(mfst['voids'], {'counted': 0, 'attempts': 4})       # the re-run stays out of the void rate
        with open(os.path.join(ds.root, R.RUN_LOG)) as f:
            rl = [json.loads(x) for x in f]
        self.assertEqual([r['run_id'] for r in rl], [DRY_RUN + '.b1', DRY_RUN + '.b2', DRY_RUN + '.b3'])
        for r in rl:
            self.assertEqual(set(r), {'run_id', 'model', 'seed', 'world', 'mode', 'out_root'})
            self.assertEqual(r['out_root'], ds.root)
        for b in ('b1', 'b3'):                                  # records stay where L2a reads them, never stamped
            with open(os.path.join(ds.root, f'{DRY_RUN}.{b}', 'records.jsonl'), 'rb') as f:
                data = f.read()
            self.assertNotIn(b'not_for_training', data)
            for x in data.splitlines():
                rec = json.loads(x)
                self.assertIs(rec['meta']['runner']['dry_run'], True)
                self.assertEqual(rec['meta']['block'], R.R3A_DEV_BLOCK)
                self.assertTrue(rec['provenance']['run_id'].startswith('r3a-dry-'))
        with open(os.path.join(ds.root, R.DRY_REPORT)) as f:
            rep = json.load(f)
        self.assertEqual(rep['not_for_training'], R.NOT_FOR_TRAINING)
        self.assertEqual((rep['start_voids'], rep['oracle_reruns'], rep['library_hits']),
                         (mfst['start_voids'], mfst['oracle_reruns'], 0))
        self.assertEqual(rep['hdri_coverage'], {'studio': {'records': 1, 'distinct_hdris': 1}})
        self.assertNotIn('hdri_pick', json.dumps(rep) + json.dumps(mfst))       # counts only, never an id
        self.assertEqual(self.journal_evs(ds)[-1], 'close')
        with self.assertRaises(R.DatasetError):
            ds.next_batch()
        d2 = R.Dataset(ds.root, self.jstate)                   # the journal replays to the same state
        self.assertEqual(d2.tasks, ds.tasks)
        self.assertIsNotNone(d2.closed)

    def test_retries_and_failed_turns_are_counted_over_written_episodes(self):
        small, full = self.rows()
        full[0] = self.FX.full_entry(10, 0, marker='RETRY')
        ds = self.dataset(inp=self.inputs(small, full))
        ids = self.ids(ds)
        self.run_batch(ds)
        self.r2i.rules = {ids['F0']: ['a']}                     # the retry's loss turn: rule (a)
        kr = self.keep_run(ds)
        ds.keep_chain(kr)
        st = ds.written_stats()
        self.assertEqual(st['retries'], {'with_retries': 1, 'of_written': 3, 'share': round(1 / 3, 6),
                                         'over_5pct': True})
        self.assertEqual(st['failed_turn'], {'refused': 1, 'of_written': 3, 'rate': round(1 / 3, 6),
                                             'over_5pct': True})
        self.assertEqual(R.Dataset(ds.root, self.jstate).written_stats(), st)

    def test_rule_order_and_counts_before_the_adult_read(self):
        ds = self.dataset()
        ids = self.ids(ds)
        self.run_batch(ds)
        self.r2i.rules = {ids['F0']: ['c', 'b', 'a', 'e'], ids['B0']: ['c']}    # F0: rule a names the drop (a, b, c)
        kr = self.keep_run(ds)
        try:
            ds.keep_chain(kr)
        except (R.DatasetError, R.HarnessStop) as e:
            self.fail(f'the keep chain raised {type(e).__name__}: {e}')
        self.assertEqual(ds.tasks[ids['F0']]['outcome'], 'refused:failed_turn')
        self.assertEqual(ds.tasks[ids['B0']]['outcome'], 'refused:export')
        self.assertEqual(ds.queued(), [ids['A0']])
        self.assertEqual(len(kr.offers), 1)                     # rules a/b/c never reach the offer or C13
        self.assertEqual(sum(kr.counter.seen.values()), 1)
        self.assertEqual([c for c in self.r2i.calls if c[0] == 'rt'], [('rt', ids['A0'])])   # one count, offered ones
        self.assertEqual(ds.offered(), {ds.tasks[ids['A0']]['record']['record_sha256']: 900})   # record_tokens'

    def test_rule_e_goes_through_c13_and_the_latch_holds_the_run(self):
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by[ids['A0']] = 'differs'                      # the spare A1 runs in the second batch (a drop with
        self.run_batch(ds)                                      # no refused call: no oracle re-run)
        self.r2i.rules = {ids['F0']: ['e']}
        self.r2i.tokens = {ids['F0']: 20_000}
        kr = self.keep_run(ds)
        ds.keep_chain(kr)
        self.assertEqual(ds.tasks[ids['F0']]['outcome'], 'refused:c13')
        self.assertEqual(kr.counter.refused, {('full', 'full_episode'): 1})
        self.assertIsNone(ds.held)
        self.run_batch(ds)                                      # F1 (the full spare) and A1 run
        self.assertEqual(ds.batches[2]['tasks'], [(ids['F1'], 1), (ids['A1'], 1)])
        self.r2i.rules[ids['F1']] = ['e']
        self.r2i.tokens[ids['F1']] = 30_000
        ds.keep_chain(kr)                                       # F1's refusal latches; A1 waits
        self.assertEqual(ds.tasks[ids['F1']]['outcome'], 'refused:c13')
        self.assertEqual((ds.held or {}).get('kind'), 'c13_latch')
        self.assertEqual(ds.held['strata'], ['full/full_episode'])
        self.assertEqual(ds.tasks[ids['A1']]['state'], 'written')
        for call in (ds.next_batch, lambda: ds.keep_chain(kr)):
            with self.assertRaises(R.DatasetError):
                call()
        with self.assertRaises(R.DatasetError):
            ds.release('no date')
        ds.release('2026-11-18 coordinator: stop the full stratum', ['full_episode'])
        self.assertNotIn('full_episode', [ds.pt[t]['quota_key'] for t in ds.runnable()])
        self.assertEqual(R.Dataset(ds.root, self.jstate).latched_ack, {'full/full_episode'})
        ds.keep_chain(kr)                                       # the released latch never re-holds the run
        self.assertIsNone(ds.held)
        self.assertEqual(ds.tasks[ids['A1']]['state'], 'queued')

    def test_rule_e_queued_by_offer_is_a_harness_stop(self):
        ds = self.dataset()
        ids = self.ids(ds)
        self.run_batch(ds)
        self.r2i.rules = {ids['F0']: ['e']}                      # 900 tokens: offer() queues it, the counts disagree
        kr = self.keep_run(ds)
        with self.assertRaises(R.HarnessStop):
            ds.keep_chain(kr)
        self.assertEqual(ds.stopped['kind'], 'c13')
        self.assertTrue(os.path.exists(os.path.join(ds.root, R.STOP)))
        for call in (ds.next_batch, lambda: ds.keep_chain(kr), lambda: ds.ingest(1, self.tmp)):
            with self.assertRaises(R.HarnessStop):
                call()

    def test_r2i_faults_stop(self):
        for name, setup in (('malformed', lambda r: setattr(r, 'keep_problems', lambda rec: 'x')),
                            ('unknown rule', lambda r: setattr(r, 'keep_problems', lambda rec: [('d', 'x')])),
                            ('count raises', lambda r: setattr(r, 'record_tokens', lambda rec: 1 / 0)),
                            ('count bool', lambda r: setattr(r, 'record_tokens', lambda rec: True)),
                            ('count negative', lambda r: setattr(r, 'record_tokens', lambda rec: -1))):
            with self.subTest(name):
                self.jstate = os.path.join(self.tmp, f'js_{name.replace(" ", "_")}')
                os.makedirs(self.jstate)
                self.r2i = FK.FakeR2i()
                setup(self.r2i)
                tag = name.replace(' ', '_')
                ds = self.dataset(inp=self.inputs(root=os.path.join(self.FX.D, f'ds_{tag}')))
                self.run_batch(ds)
                kr = self.keep_run(ds, tag=tag)
                with self.assertRaises(R.HarnessStop):
                    ds.keep_chain(kr)
                self.assertEqual(ds.stopped['kind'], 'keep_problems' if 'count' not in name else 'record_tokens')
                self.assertEqual(len(kr.offers), 0)
                kr.close()

    def test_a_keep_error_stops(self):
        ds = self.dataset()
        ids = self.ids(ds)
        self.run_batch(ds)
        os.remove(os.path.join(ds.root, ds.tasks[ids['F0']]['record']['run_id'], 'images',
                               ds.tasks[ids['F0']]['record']['final_front']['sha256'] + '.jpg'))
        kr = self.keep_run(ds)
        with self.assertRaises(R.HarnessStop):
            ds.keep_chain(kr)
        self.assertEqual(ds.stopped['kind'], 'offer')

    @T.needs_screen
    @T.needs_judge
    def test_no_reward_or_timing_changes_a_decision(self):
        outs = []
        for i, over in enumerate(({}, {'reward': {'total': 99.0}, 'reward_priv': {'k': 0},
                                       'timing': {'wall_s': 1e6, 'gen_s': 9.0, 'tool_s': 0.0, 'elapsed_s': 5.0,
                                                  'start_s': 3.0}})):
            self.jstate = os.path.join(self.tmp, f'js{i}')
            os.makedirs(self.jstate)
            self.beh = FK.Behaviours()
            self.beh.over = over
            ds = self.dataset(inp=self.inputs(root=os.path.join(self.FX.D, f'ds{i}')))
            ids = self.ids(ds)
            self.beh.by[ids['A0']] = 'differs'
            self.run_batch(ds)
            kr = self.keep_run(ds, tag=f'rw{i}')
            ds.keep_chain(kr)
            self.run_batch(ds)
            ds.keep_chain(kr)
            self.read_pass(ds, kr)
            ds.close(self.F.select_kept, kr.admitted())
            kr.close()
            with open(os.path.join(ds.root, R.OUTCOME_LOG), 'rb') as f:
                outs.append(f.read())
        self.assertEqual(outs[0], outs[1])


# ================================================================= the schedule
class TestKeepRead(DSCase):
    """keep_read (the coordinator's keep step with its adult read) over a stand-in L1a judge round: the keep chain
    first with no box; a round only when records are queued and nothing holds; teardown on every way out."""

    def mods(self, ds, tend=(), run_id=None, role='judge'):
        test, events = self, self.events

        class Cfg:
            def __init__(self):
                self.t = 0.0

            def clock(self):
                return self.t

            def sleep(self, s):
                self.t += s
                test.clock.advance(s)

        class Round:
            def __init__(self, rid):
                self.round_id, self.run_id, self.role, self.deleted = rid, run_id or ds.run, role, None
                self.tends = list(tend)

            def tend(self, ruling):
                events.append(('tend',))
                return self.tends.pop(0) if self.tends else ('ok', '')

            def last(self, ev):
                return self.deleted

        class BoxRound:
            @staticmethod
            def open(cfg, run, r, ruling):
                events.append(('open', run, r, ruling))
                return Round('judge-1')

            @staticmethod
            def load(cfg, rid):
                events.append(('load', rid))
                return Round(rid)

        class BR:
            Config = Cfg
        BR.BoxRound = BoxRound

        @contextlib.contextmanager
        def judge_session(rnd, ruling):
            events.append(('session', rnd.round_id))
            try:
                yield test.reader
            finally:
                rnd.deleted = {'dph': 1.0, 'billed_min': 30, 'billed_usd': 0.5, 'confirmed': True}
                events.append(('teardown', rnd.round_id))

        class KRm:
            pass
        KRm.judge_session = judge_session
        return BR, KRm

    def open_keep(self, ds, state_root, reader):
        self.opened.append(type(reader).__name__)
        return self.keep_run(ds, reader=reader)

    def keep_read(self, ds, **kw):
        mods = kw.pop('mods', None) or self.mods(ds)
        return R.keep_read(ds, self.jstate, '2026-11-18 coordinator: dry-run read', mods=mods,
                           open_keep_fn=self.open_keep, poll_s=60, **kw)

    def setUp(self):
        super().setUp()
        self.events, self.opened = [], []

    @T.needs_screen
    @T.needs_judge
    def test_the_chain_first_then_one_round_torn_down(self):
        ds = self.dataset()
        ids = self.ids(ds)
        self.run_batch(ds)
        res = self.keep_read(ds)
        self.assertTrue(res['read'])
        self.assertEqual(self.opened, ['NoReader', 'FakeReader'])        # the chain ran with no box
        self.assertEqual(self.events[:2], [('open', ds.run, 'judge', '2026-11-18 coordinator: dry-run read'),
                                           ('session', 'judge-1')])
        self.assertEqual(self.events[-1], ('teardown', 'judge-1'))
        self.assertIn(('tend',), self.events)
        self.assertEqual(res['cost']['billed_usd'], 0.5)
        self.assertEqual(ds.tasks[ids['F0']]['outcome'], 'kept')
        self.events.clear()
        mods = self.mods(ds)
        mods[0].BoxRound.open = staticmethod(lambda *a: self.fail('a round was opened with nothing queued'))
        res = self.keep_read(ds, mods=mods)                              # nothing queued now: no round
        self.assertEqual((res['read'], self.events), (False, []))

    def stops_read(self, want, **mods_kw):
        ds = self.dataset()
        self.run_batch(ds)
        self.events.clear()
        try:
            self.keep_read(ds, mods=self.mods(ds, **mods_kw))
        except R.HarnessStop:
            pass
        except Exception as e:                                  # noqa: BLE001 - only a harness stop stops the run
            self.fail(f'the read raised {type(e).__name__}, not a harness stop: {e}')
        else:
            self.fail('the read did not stop the run')
        self.assertEqual(self.events[-1], ('teardown', 'judge-1'))
        self.assertIn(want, ds.stopped['why'])

    def test_a_second_loss_stops_the_run_and_tears_down(self):
        self.reader.on_launch = lambda spec: self.reader.lose.add((spec['read_id'], spec['attempt']))
        self.stops_read('is lost')

    def test_a_tend_stop_stops_the_run_and_tears_down(self):
        self.stops_read('was stopped', tend=[('stop', 'the ceiling')])

    def test_a_read_past_max_wait_stops(self):
        ds = self.dataset()
        self.run_batch(ds)
        with self.assertRaises(R.HarnessStop):
            self.keep_read(ds, max_wait_s=100)
        self.assertEqual(self.events[-1], ('teardown', 'judge-1'))
        self.assertIn('did not end in 100', ds.stopped['why'])

    def test_another_runs_round_refuses(self):
        ds = self.dataset()
        self.run_batch(ds)
        with self.assertRaises(R.DatasetError):
            self.keep_read(ds, round_id='judge-9', mods=self.mods(ds, run_id='r3a-dry-other'))
        self.assertNotIn('session', [e[0] for e in self.events])


class TestSchedule(DSCase):
    def test_a_void_reruns_at_the_same_seed_and_spec_then_holds(self):
        self.addCleanup(setattr, R, 'VOID_MIN_N', R.VOID_MIN_N)
        R.VOID_MIN_N = 0                                         # the rate hold off: the cap alone
        self.addCleanup(setattr, R, 'VOID_STOP_RATE', R.VOID_STOP_RATE)
        R.VOID_STOP_RATE = 1.0
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by[ids['F0']] = 'infra'
        shas = []
        for n in range(3):
            self.run_batch(ds)
            b = ds.batches[len(ds.batches)]
            self.assertEqual(b['tasks'][0], (ids['F0'], n + 1))
            with open(os.path.join(ds.root, 'batches', b['run_id'], J.ITEMS_NAME), 'rb') as f:
                shas.append(FK.sha(f.read().split(b'\n')[0]))
            self.assertNotIn(ids['F1'], [t for t, _ in b['tasks']])          # the spare waits for the void's re-run
        self.assertEqual(len(set(shas)), 1)                      # the same item: the same spec and seed
        self.assertEqual((ds.held or {}).get('kind'), 'void_cap')
        specs = [s for s in self.beh.specs if s['task_id'] == ids['F0']]
        self.assertEqual(len({json.dumps(s, sort_keys=True) for s in specs}), 1)
        with self.assertRaises(R.DatasetError):
            ds.next_batch()
        self.assertEqual(R.Dataset(ds.root, self.jstate).held, ds.held)

    def test_the_void_rate_holds(self):
        self.addCleanup(setattr, R, 'DRY_REPORT_ONLY_N', R.DRY_REPORT_ONLY_N)
        R.DRY_REPORT_ONLY_N = 0                                  # the dry run's report-only floor off: the hold rule
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by.update({ids['F0']: 'infra', ids['A0']: 'infra'})
        self.run_batch(ds)
        self.assertEqual((ds.held or {}).get('kind'), 'void_rate')   # two counted voids under VOID_MIN_N attempts
        v, n, per = ds.void_counts()
        self.assertEqual((v, n), (2, 3))

    def test_a_dry_run_reports_the_void_rate_below_twenty_written(self):     # S4 (ruling 14:11)
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by.update({ids['F0']: 'infra', ids['A0']: 'infra'})
        self.run_batch(ds)
        self.assertEqual(ds.void_counts()[:2], (2, 3))
        self.assertLess(ds.n_written(), R.DRY_REPORT_ONLY_N)
        self.assertIsNone(ds.held)                               # report-only: the counts stay, nothing holds

    def test_a_release_acknowledges_the_void_level(self):        # S4: only a new void holds again
        self.addCleanup(setattr, R, 'DRY_REPORT_ONLY_N', R.DRY_REPORT_ONLY_N)
        R.DRY_REPORT_ONLY_N = 0
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by.update({ids['F0']: ['infra', 'ok'], ids['A0']: ['infra', 'infra', 'ok']})
        self.run_batch(ds)
        self.assertEqual((ds.held or {}).get('kind'), 'void_rate')
        ds.release('2026-11-18 coordinator: continue')
        self.run_batch(ds)                                       # F0 clean, A0 void again: a new void (3 > 2)
        self.assertEqual(ds.void_counts()[:2], (3, 5))
        self.assertEqual((ds.held or {}).get('kind'), 'void_rate')
        ds.release('2026-11-18 coordinator: continue')
        self.assertEqual(R.Dataset(ds.root, self.jstate).void_ack, 3)          # the journal replays the level
        self.run_batch(ds)                                       # A0 clean: v = 3, n = 6, no new void, no hold
        self.assertEqual(ds.void_counts()[:2], (3, 6))
        self.assertIsNone(ds.held)

    def test_a_released_void_cap_runs_the_spare_never_the_capped_task(self):    # M1
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by[ids['F0']] = 'infra'
        for _ in range(3):
            self.run_batch(ds)
        self.assertEqual((ds.held or {}).get('kind'), 'void_cap')
        self.assertEqual((ds.tasks[ids['F0']]['state'], ds.tasks[ids['F0']]['outcome']), ('final', R.VOID_CAP))
        self.assertEqual(ds.void_counts()[:2], (3, 5))           # the cap adds no count: F0's 3 voids, A0, B0 written
        ds.release('2026-11-18 coordinator: continue')
        self.beh.by[ids['F0']] = 'ok'
        try:
            self.run_batch(ds)
        except Exception as e:                                  # noqa: BLE001 - the release must let the run go on
            self.fail(f'the run after the release raised {type(e).__name__}: {str(e)[:120]}')
        b = ds.batches[len(ds.batches)]
        self.assertIn((ids['F1'], 1), b['tasks'])                # the spare takes the slot
        self.assertNotIn(ids['F0'], [t for t, _ in b['tasks']])
        self.assertIsNone(ds.held)                               # acknowledged: no second void_cap hold
        self.assertEqual(ds.outcomes()[ids['F0']], R.VOID_CAP)
        ds2 = R.Dataset(ds.root, self.jstate)
        self.assertEqual((ds2.tasks, ds2.cap_ack), (ds.tasks, {ids['F0']}))
        self.assertNotIn(ids['F0'], ds2.runnable())

    def cap_two(self):
        """F0 and A0 void three times each: both pass the cap in the same (third) ingest."""
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by.update({ids['F0']: 'infra', ids['A0']: 'infra'})
        for _ in range(3):
            self.run_batch(ds)
        return ds, ids

    def test_two_tasks_capped_in_one_ingest_never_run_again(self):     # final check M1-bis
        ds, ids = self.cap_two()
        self.assertEqual((ds.held or {}).get('kind'), 'void_cap')
        self.assertEqual(sorted(ds.held['task_ids']), sorted([ids['F0'], ids['A0']]))
        for t in ('F0', 'A0'):
            self.assertEqual((ds.tasks[ids[t]]['state'], ds.tasks[ids[t]]['outcome']), ('final', R.VOID_CAP))
        with open(ds.jpath) as f:
            caps = [e for e in map(json.loads, f) if e['ev'] == 'hold']
        self.assertEqual([(e['kind'], sorted(e['task_ids'])) for e in caps],
                         [('void_cap', sorted([ids['F0'], ids['A0']]))])          # one hold names both
        ds.release('2026-11-18 coordinator: continue')
        self.assertEqual(ds.cap_ack, {ids['F0'], ids['A0']})
        self.assertEqual(ds.void_ack, ds.void_counts()[0])       # the cap's release acknowledges the void level
        self.beh.by.update({ids['F0']: 'ok', ids['A0']: 'ok'})
        while True:
            try:
                d = ds.next_batch()
            except Exception as e:                              # noqa: BLE001 - the run must go on after the release
                self.fail(f'next_batch after the release raised {type(e).__name__}: {str(e)[:120]}')
            if d is None:
                break
            b = ds.batches[len(ds.batches)]
            self.assertFalse({ids['F0'], ids['A0']} & {t for t, _ in b['tasks']})       # never batched again
            out = os.path.join(self.FX.D, f'out_cap2_{len(ds.batches)}')
            api, _ = FK.make_api(J, self.beh)
            FK.job(J, d, out, self.FX.L, api=api, oracle_mod=(self.O, self.TB)).run()
            ds.ingest(len(ds.batches), out)
            self.assertIsNone(ds.held)
        ds2 = R.Dataset(ds.root, self.jstate)                    # a reopened run is the in-memory one
        self.assertEqual((ds2.tasks, ds2.held, ds2.cap_ack, ds2.void_ack, ds2.batches),
                         (ds.tasks, ds.held, ds.cap_ack, ds.void_ack, ds.batches))

    def test_runnable_never_returns_a_task_over_the_cap(self):           # M1-bis: fail closed without the hold
        with mock.patch.object(R.Dataset, '_void_checks', lambda self: None):
            ds, ids = self.cap_two()
        self.assertIsNone(ds.held)                               # no hold was written: runnable() alone guards
        self.assertEqual(ds.tasks[ids['F0']]['state'], 'pending')
        self.assertNotIn(ids['F0'], ds.runnable())
        self.assertNotIn(ids['A0'], ds.runnable())
        d = ds.next_batch()
        if d is not None:
            self.assertFalse({ids['F0'], ids['A0']} & {t for t, _ in ds.batches[len(ds.batches)]['tasks']})

    def test_a_c13_latch_release_leaves_the_void_level(self):            # final check m07
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by[ids['F0']] = 'infra'
        self.run_batch(ds)
        self.assertIsNone(ds.held)                               # a dry run below 20 written: report-only
        self.assertEqual(ds.void_counts()[0], 1)
        ds.hold('c13_latch', 'a test latch', strata=['x'])
        ds.release('2026-11-18 coordinator: continue')
        self.assertEqual(ds.void_ack, 0)                         # nobody ruled on the voids
        self.assertEqual(R.Dataset(ds.root, self.jstate).void_ack, 0)

    @T.needs_screen
    @T.needs_judge
    def test_a_run_with_a_crash_void_closes(self):                      # final check m06
        ds = self.dataset()
        ids = self.ids(ds)
        d = ds.next_batch()
        out = os.path.join(self.FX.D, 'out_crash_close')
        api, _ = FK.make_api(J, self.beh)

        def dies(spec, cfg, policy, tok, final_plan=None, **k):
            raise SystemExit('the box went away')                # the job crashes inside F0's episode
        api.run_episode = dies
        with self.assertRaises(SystemExit):
            FK.job(J, d, out, self.FX.L, api=api, oracle_mod=(self.O, self.TB)).run()
        ds.ingest(1, out)
        a = ds.tasks[ids['F0']]['attempts'][0]
        self.assertEqual((a['class'], a['reason'], a['text_sha256']), ('void', 'ended_inside', None))
        self.run_batch(ds)
        kr = self.keep_run(ds)
        ds.keep_chain(kr)
        self.read_pass(ds, kr)
        try:
            mfst = ds.close(self.F.select_kept, kr.admitted())
        except Exception as e:                                  # noqa: BLE001 - a crash void has no D: text to find
            self.fail(f'close raised {type(e).__name__}: {str(e)[:160]}')
        kr.close()
        self.assertEqual(mfst['voids']['counted'], 1)
        with open(os.path.join(ds.root, R.OUTCOME_LOG)) as f:
            log = {x['task_id']: x for x in map(json.loads, f)}
        self.assertEqual(log[ids['F0']]['attempts'][0]['text'], None)

    def to_close(self, **kw):
        """A dataset run up to its close: (ds, kr)."""
        ds = self.dataset(**kw)
        ids = self.ids(ds)
        self.beh.by[ids['A0']] = 'differs'
        self.run_batch(ds)
        kr = self.keep_run(ds)
        ds.keep_chain(kr)
        self.run_batch(ds)
        ds.keep_chain(kr)
        self.read_pass(ds, kr)
        return ds, kr

    @T.needs_screen
    @T.needs_judge
    def test_a_capped_task_closes_as_void_cap(self):            # M1: select_kept sees 'void', the log 'void:cap'
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by[ids['F0']] = 'infra'
        for _ in range(3):
            self.run_batch(ds)
        ds.release('2026-11-18 coordinator: continue')
        self.run_batch(ds)
        kr = self.keep_run(ds)
        ds.keep_chain(kr)
        self.read_pass(ds, kr)
        try:
            mfst = ds.close(self.F.select_kept, kr.admitted())
        except Exception as e:                                  # noqa: BLE001 - select_kept takes 'void' for void:cap
            self.fail(f'close raised {type(e).__name__}: {str(e)[:120]}')
        kr.close()
        self.assertEqual(mfst['outcomes'].get(R.VOID_CAP), 1)
        self.assertEqual(mfst['voids'], {'counted': 3, 'attempts': 6})
        self.assertEqual(mfst['keep_rate']['ended_non_void'], 3)              # F1 (the spare), A0, B0
        with open(os.path.join(ds.root, R.OUTCOME_LOG)) as f:
            log = {x['task_id']: x for x in map(json.loads, f)}
        f0 = log[ids['F0']]
        self.assertEqual((f0['outcome'], [a['class'] for a in f0['attempts']]), (R.VOID_CAP, ['void'] * 3))
        txt = {'reason': 'infra: the episode link failed', 'refusal': None}
        self.assertEqual([(a['reason'], a['text']) for a in f0['attempts']], [('infra', txt)] * 3)
        self.assertEqual(log[ids['F1']]['outcome'], 'kept')

    @T.needs_screen
    @T.needs_judge
    def test_close_takes_box_texts_only_at_their_sha(self):      # M2: the D: copy is the text's one home
        ds, kr = self.to_close()
        ids = self.ids(ds)
        p = os.path.join(ds.root, 'jobs', ds.batches[1]['run_id'], J.OUTCOMES)
        with open(p, 'rb') as f:
            data = f.read()
        self.assertEqual(data.count(b'rebuild_differs'), 1)
        with open(p, 'wb') as f:
            f.write(data.replace(b'rebuild_differs', b'rebuild_differz'))
        try:
            ds.close(self.F.select_kept, kr.admitted())
        except R.HarnessStop:
            pass
        else:
            self.fail('close took a changed text')
        kr.close()
        self.assertEqual(ds.stopped['kind'], 'outcome_log')
        self.assertIn(f"{ids['A0'][:40]}: attempt 1's text is not in its job's outcomes at its sha256",
                      ds.stopped['why'])

    def test_the_void_rate_holds_only_over_the_rate(self):       # S9 v10: exactly at the rate does not hold
        for name in ('DRY_REPORT_ONLY_N', 'VOID_MIN_N', 'VOID_STOP_RATE'):
            self.addCleanup(setattr, R, name, getattr(R, name))
        R.DRY_REPORT_ONLY_N, R.VOID_MIN_N, R.VOID_STOP_RATE = 0, 0, 1.0
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by[ids['F0']] = 'infra'
        self.run_batch(ds)
        v, n, _ = ds.void_counts()
        self.assertEqual((v, n), (1, 3))
        R.VOID_STOP_RATE = v / n
        self.assertEqual(R.VOID_STOP_RATE * n, v)                # exactly at the rate
        ds._void_checks()
        self.assertIsNone(ds.held)
        R.VOID_STOP_RATE = v / n - 1e-9
        ds._void_checks()
        self.assertEqual((ds.held or {}).get('kind'), 'void_rate')

    @T.needs_screen
    @T.needs_judge
    def test_close_refuses_admitted_records_of_another_sha(self):     # S9 v12
        ds, kr = self.to_close()
        adm = copy.deepcopy(kr.admitted())
        self.assertTrue(adm)
        adm[0]['record_sha256'] = '0' * 64
        with self.assertRaises(R.HarnessStop):
            ds.close(self.F.select_kept, adm)
        self.assertEqual((ds.stopped['kind'], ds.stopped['why']), ('admitted', "keep_time's admitted() is not the kept set"))
        kr.close()

    def test_a_planned_stop_leaves_tasks_pending(self):
        ds = self.dataset()
        ids = self.ids(ds)
        d = ds.next_batch()
        out = os.path.join(self.FX.D, 'out_stop')
        os.makedirs(os.path.join(out, J.JOB_DIR))
        open(os.path.join(out, J.JOB_DIR, J.STOP_FILE), 'w').close()
        j = FK.job(J, d, out, self.FX.L, api=FK.make_api(J, self.beh)[0], oracle_mod=(self.O, self.TB))
        self.assertEqual(j.run(), J.EXIT_PLANNED)
        os.remove(os.path.join(out, J.JOB_DIR, J.STOP_FILE))
        ds.ingest(1, out)
        self.assertEqual({t: ds.tasks[t]['state'] for t in (ids['F0'], ids['A0'], ids['B0'])},
                         {ids['F0']: 'pending', ids['A0']: 'pending', ids['B0']: 'pending'})
        self.assertEqual(ds.tasks[ids['F0']]['attempts'], [])
        self.assertEqual(ds.next_batch(), os.path.join(ds.root, 'batches', DRY_RUN + '.b2'))
        self.assertEqual(ds.batches[2]['tasks'][0], (ids['F0'], 1))

    def test_a_crash_is_a_void_and_a_cut_is_free(self):
        for cut in (False, True):
            with self.subTest(cut=cut):
                self.jstate = os.path.join(self.tmp, f'jc{cut}')
                os.makedirs(self.jstate)
                ds = self.dataset(inp=self.inputs(root=os.path.join(self.FX.D, f'dc{cut}')))
                ids = self.ids(ds)
                d = ds.next_batch()
                out = os.path.join(self.FX.D, f'out_c{cut}')
                api, beh = FK.make_api(J)

                def dies(spec, cfg, policy, tok, final_plan=None, **k):
                    raise SystemExit('the box went away')        # not an Exception: the job crashes (exit 11)
                api.run_episode = dies
                with self.assertRaises(SystemExit):
                    FK.job(J, d, out, self.FX.L, api=api, oracle_mod=(self.O, self.TB)).run()
                ds.ingest(1, out, cut=cut)
                t = ds.tasks[ids['F0']]
                self.assertEqual(t['state'], 'pending')
                self.assertEqual(len(t['attempts']), 0 if cut else 1)
                self.assertEqual(ds.void_counts()[0], 0 if cut else 1)
                self.assertEqual(ds.tasks[ids['A0']]['attempts'], [])     # unstarted: free

    def test_a_key_never_overshoots(self):
        ds = self.dataset()
        ids = self.ids(ds)
        d = ds.next_batch(size=1)
        self.assertEqual(ds.batches[1]['tasks'], [(ids['F0'], 1)])
        ds.next_batch(size=10)
        self.assertEqual(ds.batches[2]['tasks'], [(ids['A0'], 1), (ids['B0'], 1)])
        self.assertIsNone(ds.next_batch())
        self.assertTrue(d)

    def test_stage_list_names_every_opened_file_once(self):
        ds = self.dataset()
        ds.next_batch()
        lst = ds.stage_list(1)
        rels = [r for _p, r, _h in lst]
        self.assertEqual(len(rels), len(set(rels)))
        self.assertIn(self.FX.pool_rel, rels)
        self.assertIn('shots/shot_records.jsonl', rels)             # P24c's RunConfig.shot_records
        for p, rel, h in lst:
            self.assertEqual(os.path.join(self.FX.L, rel), p)
            with open(p, 'rb') as f:
                self.assertEqual(FK.sha(f.read()), h)

    def test_the_box_runs_the_batch_from_its_own_root(self):
        ds = self.dataset()
        d = ds.next_batch()
        box = self.FX.box_copy()
        out = os.path.join(self.FX.D, 'out_box')
        api, beh = FK.make_api(J, self.beh)
        self.assertEqual(FK.job(J, d, out, box, api=api, oracle_mod=(self.O, self.TB)).run(), J.EXIT_DONE)
        for s in beh.specs:
            self.assertEqual(J.path_problems(s, box, 'spec'), [])
            if 'start_state' in s:
                self.assertTrue(s['start_state'].startswith(box + '/'))
        ds.ingest(1, out)
        self.assertEqual(len(ds.queued()) + sum(ds.tasks[t]['state'] == 'written' for t in ds.order), 3)


# ================================================================= ingest checks
class TestIngest(DSCase):
    def setUp(self):
        super().setUp()
        self.ds = self.dataset()
        self.d = self.ds.next_batch()
        self.out = os.path.join(self.FX.D, 'out_i')
        api, _ = FK.make_api(J, self.beh)
        self.assertEqual(FK.job(J, self.d, self.out, self.FX.L, api=api, oracle_mod=(self.O, self.TB)).run(),
                         J.EXIT_DONE)

    def assert_stops(self, edit, why, kind="fetch"):
        """edit, then the ingest stops the run with kind and why (each case its own check's words: a later check that
        also refuses the edit never stands in for it)."""
        edit()
        try:
            self.ds.ingest(1, self.out)
        except R.HarnessStop:
            pass
        except Exception as e:                                  # noqa: BLE001 - only a stop is the refusal
            self.fail(f'the ingest raised {type(e).__name__}, not a stop: {e}')
        else:
            self.fail('the ingest did not stop the run')
        self.assertEqual(self.ds.stopped['kind'], kind)
        self.assertIn(why, self.ds.stopped['why'])
        self.assertTrue(os.path.exists(os.path.join(self.ds.root, R.STOP)))
        with self.assertRaises(R.HarnessStop):
            self.ds.next_batch()
        with self.assertRaises(R.HarnessStop):                   # a new process sees the stop too
            R.Dataset(self.ds.root, self.jstate).next_batch()

    def test_box_words_never_become_a_reason_code_or_a_kind(self):      # final check m01, m02
        for cls in ('refused', R.RERUN):
            self.assertEqual(R.reason_code(cls, 'free text near hdri_x at /data/a.exr'), 'other')
            self.assertEqual(R.reason_code(cls, 'guard'), 'guard')
        good = {'exit': 12, 'harness': {'kind': 'setup', 'why': 'x'}, 'files': {}}
        self.assertIsNone(R.report_problem(good))
        self.assertEqual(R.report_problem(dict(good, harness={'kind': 'Box words near hdri_x', 'why': 'x'})),
                         'its harness is not None or {kind, why} (strings)')

    def test_a_final_front_of_another_form_stops(self):                # final check NIT: before the journal
        try:
            self.ds.ingest(1, self.out)
        except Exception as e:                                  # noqa: BLE001
            self.fail(f'the ingest raised {type(e).__name__}')
        tid = next(t for t in self.ds.order if self.ds.tasks[t]['state'] == 'written')
        rec = json.loads(self.ds._record_line(self.ds.tasks[tid]['record']))
        ff = dict(rec['meta']['runner']['final_front'], shot='front')          # a key the form has not
        rec['meta']['runner']['final_front'] = ff
        d2 = R.Dataset(self.ds.root, self.jstate, r2i=self.r2i)
        with self.assertRaises(R.HarnessStop):
            d2._record_matches(tid, rec['provenance']['run_id'], rec, ff)
        self.assertIn('not {sha256, size [w, h]}', d2.stopped['why'])

    def test_a_changed_file(self):
        def edit():
            p = os.path.join(self.out, DRY_RUN + '.b1', 'records.jsonl')
            with open(p, 'ab') as f:
                f.write(b' ')
        self.assert_stops(edit, 'the fetched files are not the job report\'s')

    def test_an_extra_file(self):
        self.assert_stops(lambda: FK.write(os.path.join(self.out, 'extra.txt'), b'x'),
                          'the fetched files are not the job report\'s')

    def refile(self, rel, data=None):
        """Write the fetched file rel (data None: keep it) and set its sha256 in the job report, so only the checks
        after the report's file list can catch the change."""
        p = os.path.join(self.out, rel)
        if data is not None:
            FK.write(p, data)
        rp = os.path.join(self.out, J.JOB_DIR, J.JOB_REPORT)
        with open(rp) as f:
            rep = json.load(f)
        with open(p, 'rb') as f:
            rep['files'][rel] = FK.sha(f.read())
        with open(rp, 'w') as f:
            json.dump(rep, f)

    def test_an_extra_file_the_report_lists(self):
        self.assert_stops(lambda: self.refile('extra.txt', b'x'),       # an unexpected name: its sha256[:12] only
                          f'<a fetched name: sha256 {FK.sha(b"extra.txt")[:12]}, 9 characters>: not a file a job writes')
        self.assertNotIn('extra', self.ds.stopped['why'])

    def test_an_extra_job_file_the_report_lists(self):
        rel = os.path.join(J.JOB_DIR, 'notes.txt')
        self.assert_stops(lambda: self.refile(rel, b'x'),
                          f'<a fetched name: sha256 {FK.sha(rel.encode())[:12]}, {len(rel)} characters>: not a file a '
                          f'job writes')
        self.assertNotIn('notes', self.ds.stopped['why'])

    def test_a_written_line_without_n_retries(self):
        def edit():
            rel = os.path.join(J.JOB_DIR, J.OUTCOMES)
            with open(os.path.join(self.out, rel), 'rb') as f:
                lines = [json.loads(x) for x in f.read().split(b'\n') if x]
            w = [ln for ln in lines if ln.get('outcome') == 'written']
            self.assertTrue(w)
            w[0]['oracle'] = {k: v for k, v in w[0]['oracle'].items() if k != 'n_retries'}
            self.refile(rel, b''.join(json.dumps(ln, sort_keys=True).encode() + b'\n' for ln in lines))
        self.assert_stops(edit, 'a written line without the oracle\'s n_retries')

    def test_a_record_without_the_dry_marker(self):
        self.edit_record(lambda r: r['meta']['runner'].update(dry_run=False))

    def test_a_record_with_another_licence_tag(self):
        self.edit_record(lambda r: r['provenance'].update(licence_tag=T.R3A_TAG + ' '))   # exact strings

    def test_a_record_with_another_prereg(self):
        self.edit_record(lambda r: r['meta']['runner'].update(prereg_sha256='a' * 64))

    def edit_record(self, fn, why=None):
        """Edit the first record of the fetched batch with fn, re-hash the outcome line and the job report so only
        the record checks can catch it, and assert the ingest stops with kind 'record' (and why, given)."""
        ds = self.ds
        with open(os.path.join(self.out, J.JOB_DIR, J.JOB_REPORT)) as f:
            rep = json.load(f)
        rp = os.path.join(self.out, DRY_RUN + '.b1', 'records.jsonl')
        with open(rp, 'rb') as f:
            lines = f.read().split(b'\n')[:-1]
        recs = [json.loads(x) for x in lines]
        fn(recs[0])
        new = [json.dumps(r, sort_keys=True).encode() for r in recs]
        with open(rp, 'wb') as f:
            f.write(b'\n'.join(new) + b'\n')
        ol = os.path.join(self.out, J.JOB_DIR, J.OUTCOMES)
        with open(ol, 'rb') as f:
            data = f.read().replace(FK.sha(lines[0]).encode(), FK.sha(new[0]).encode())
        with open(ol, 'wb') as f:
            f.write(data)
        rep['files'][os.path.join(DRY_RUN + '.b1', 'records.jsonl')] = FK.sha(b'\n'.join(new) + b'\n')
        rep['files'][os.path.join(J.JOB_DIR, J.OUTCOMES)] = FK.sha(data)
        with open(os.path.join(self.out, J.JOB_DIR, J.JOB_REPORT), 'w') as f:
            json.dump(rep, f)
        with self.assertRaises(R.HarnessStop):
            ds.ingest(1, self.out)
        self.assertEqual(ds.stopped['kind'], 'record')
        if why is not None:
            self.assertIn(why, ds.stopped['why'])

    def edit_lines(self, fn):
        """Rewrite the fetched outcome lines with fn(lines) (a list it may change in place, or a new one) and re-file
        them in the job report, so only the line checks can catch it."""
        rel = os.path.join(J.JOB_DIR, J.OUTCOMES)
        with open(os.path.join(self.out, rel), 'rb') as f:
            lines = [json.loads(x) for x in f.read().split(b'\n') if x]
        lines = fn(lines) or lines
        self.refile(rel, b''.join(json.dumps(ln, sort_keys=True).encode() + b'\n' for ln in lines))

    def edit_report(self, fn):
        rp = os.path.join(self.out, J.JOB_DIR, J.JOB_REPORT)
        with open(rp) as f:
            rep = json.load(f)
        fn(rep)
        with open(rp, 'w') as f:
            json.dump(rep, f)

    def test_a_linked_fetch_folder_is_refused(self):           # S1: the fetched folder itself
        def edit():
            os.rename(self.out, self.out + '_real')
            os.symlink(self.out + '_real', self.out)
        self.assert_stops(edit, '.: a linked folder')

    def test_an_end_line_with_a_bool_library_count(self):      # S8: an int, never a bool
        def fn(lines):
            for ln in lines:
                if not ln.get('start'):
                    ln['library_hits'] = True
        self.assert_stops(lambda: self.edit_lines(fn), 'an end line without its library_hits count (S8)')

    def test_fetched_names_in_refusals(self):                   # the coordinator, 18 Nov: fixed names plain
        b = self.ds.batches[1]
        td = os.path.join(J.JOB_DIR, J.TASKS_DIR, J.task_dir_name({'task_id': b['tasks'][0][0], 'attempt': 1}))
        for rel in ('.', J.JOB_DIR, b['run_id'], os.path.join(J.JOB_DIR, J.OUTCOMES), os.path.join(J.JOB_DIR, J.JOB_REPORT),
                    os.path.join(b['run_id'], 'records.jsonl'), os.path.join(td, J.DETAILS_NAME)):
            self.assertEqual(R.shown_name(rel, b['run_id'], b['tasks']), rel)
        for rel in (os.path.join(b['run_id'], 'images', 'x.png'), os.path.join(J.JOB_DIR, FK.PLANTED),
                    os.path.join(J.JOB_DIR, J.TASKS_DIR, 'other.a1', J.DETAILS_NAME)):
            got = R.shown_name(rel, b['run_id'], b['tasks'])
            self.assertEqual(got, f'<a fetched name: sha256 {FK.sha(rel.encode())[:12]}, {len(rel)} characters>')

    def test_a_linked_run_folder_is_refused(self):             # S1 (probe P4)
        def edit():
            run = os.path.join(self.out, DRY_RUN + '.b1')
            os.rename(run, os.path.join(self.FX.D, 'moved_run'))
            os.symlink(os.path.join(self.FX.D, 'moved_run'), run)
        self.assert_stops(edit, f'{DRY_RUN}.b1: a linked folder')

    def test_a_linked_job_folder_is_refused(self):
        def edit():
            jd = os.path.join(self.out, J.JOB_DIR)
            os.rename(jd, os.path.join(self.FX.D, 'moved_job'))
            os.symlink(os.path.join(self.FX.D, 'moved_job'), jd)
        self.assert_stops(edit, f'{J.JOB_DIR}: a linked folder')

    def test_a_linked_folder_inside_the_fetch_is_refused(self):
        def edit():
            os.makedirs(os.path.join(self.FX.D, 'elsewhere'))
            os.symlink(os.path.join(self.FX.D, 'elsewhere'), os.path.join(self.out, J.JOB_DIR, 'side'))
        side = os.path.join(J.JOB_DIR, 'side')
        self.assert_stops(edit, f'<a fetched name: sha256 {FK.sha(side.encode())[:12]}, {len(side)} characters>: a '
                                f'linked folder')

    def test_a_record_copy_that_cannot_be_read_stops(self):    # S1: _record_line's OSError is a stop
        self.ds.ingest(1, self.out)
        os.remove(os.path.join(self.ds.root, DRY_RUN + '.b1', 'records.jsonl'))
        kr = self.keep_run(self.ds)
        try:
            self.ds.keep_chain(kr)
        except R.HarnessStop:
            pass
        except Exception as e:                                  # noqa: BLE001 - only a stop is the refusal
            self.fail(f'keep_chain raised {type(e).__name__}, not a stop')
        else:
            self.fail('keep_chain did not stop the run')
        self.assertEqual(self.ds.stopped['kind'], 'record')
        self.assertIn("a written record's records.jsonl cannot be read", self.ds.stopped['why'])

    def test_a_report_of_another_form_stops_before_the_commit(self):     # S2 (probe P5)
        good = {'exit': 0, 'harness': None, 'files': {'a': 'b' * 64}}
        self.assertIsNone(R.report_problem(good))
        cases = {
            'not an object': [],
            'its exit is not 0, 10 or 12': dict(good, exit=3),
            'its exit is not 0, 10 or 12 ': dict(good, exit=False),
            'its harness is not None or {kind, why} (strings)': dict(good, exit=12, harness='box text'),
            'its harness is not None or {kind, why} (strings) ': dict(good, exit=12, harness={'kind': 1, 'why': 'x'}),
            'its harness is not None or {kind, why} (strings)  ': dict(good, exit=12, harness={'kind': 'x', 'why': 1}),
            'its harness is not None or {kind, why} (strings)   ': dict(good, exit=12, harness={'kind': 'x'}),
            'exit 12 and a harness entry go together': dict(good, exit=12),
            'exit 12 and a harness entry go together ': dict(good, harness={'kind': 'x', 'why': 'y'}),
            'its files are not {path: sha256}': dict(good, files=['a']),
            'its files are not {path: sha256} ': dict(good, files={'a': 'b' * 63}),
        }
        for want, rep in cases.items():
            with self.subTest(want):
                self.assertEqual(R.report_problem(rep), want.strip())
        self.edit_report(lambda r: r.update(exit=12, harness='a box text'))
        self.assert_stops(lambda: None, 'the job report: its harness is not None or {kind, why}')
        self.assertEqual(self.ds.batches[1]['status'], 'out')             # nothing committed
        self.assertNotIn('ingest', self.journal_evs(self.ds))

    def test_any_other_fault_before_the_commit_stops_with_its_sha_only(self):     # S2 + M2
        real = self.ds._copy_fetch

        def boom(*a):
            raise KeyError('a box text ' + FK.PLANTED)
        self.ds._copy_fetch = boom
        self.assert_stops(lambda: None, 'batch 1: KeyError')
        self.assertTrue(J.SHA_RE.fullmatch(self.ds.stopped['text_sha256']))
        with open(self.ds.jpath, 'rb') as f:
            self.assertNotIn(FK.PLANTED.encode(), f.read())
        self.ds._copy_fetch = real

    def test_a_start_line_of_another_batch(self):              # S3
        def fn(lines):
            lines[0]['batch_sha256'] = '0' * 64
        self.assert_stops(lambda: self.edit_lines(fn), 'a start line of another batch.json')

    def test_a_report_of_another_batch(self):
        self.assert_stops(lambda: self.edit_report(lambda r: r.update(batch_sha256='0' * 64)),
                          'the job report is of another batch.json')

    def test_a_report_of_another_version_or_run(self):         # S9 v07
        self.assert_stops(lambda: self.edit_report(lambda r: r.update(version='x')),
                          "the job report is another batch's or another version's")

    def test_an_attempt_that_is_a_bool(self):                  # N2
        def fn(lines):
            for ln in lines:
                ln['attempt'] = True
        self.assert_stops(lambda: self.edit_lines(fn), 'an outcome line of another task, attempt or item')

    def drop_task(self, which, keep_start=False):
        """Remove task `which`'s end line (and its start line unless keep_start) and its record, re-filed, so only the
        checks of started and ended tasks can catch it."""
        tid = self.ds.batches[1]['tasks'][which][0]
        gone = []

        def fn(lines):
            gone.extend(ln['record_sha256'] for ln in lines if ln['task_id'] == tid and ln.get('record_sha256'))
            return [ln for ln in lines if ln['task_id'] != tid or (keep_start and ln.get('start'))]
        self.edit_lines(fn)
        rel = os.path.join(DRY_RUN + '.b1', 'records.jsonl')
        with open(os.path.join(self.out, rel), 'rb') as f:
            lines = f.read().split(b'\n')[:-1]
        self.assertEqual(len(gone), 1)
        self.refile(rel, b''.join(ln + b'\n' for ln in lines if FK.sha(ln) not in gone))

    def test_started_tasks_that_are_not_the_batchs_first(self):     # S9 v03
        self.assert_stops(lambda: self.drop_task(0), "the job started tasks out of the batch's order")

    def test_an_end_line_without_its_start(self):              # S9 v05
        def fn(lines):
            return lines[1:]
        self.assert_stops(lambda: self.edit_lines(fn), 'a malformed end line')

    def test_a_report_with_an_episode_without_its_end(self):   # S9 v06
        self.assert_stops(lambda: self.drop_task(-1, keep_start=True),
                          'the job report exists but an episode has no end line')

    def test_a_record_no_line_names(self):                     # S9 v04
        def edit():
            rel = os.path.join(DRY_RUN + '.b1', 'records.jsonl')
            with open(os.path.join(self.out, rel), 'rb') as f:
                data = f.read()
            first = json.loads(data.split(b'\n')[0])
            first['meta']['extra'] = 1
            self.refile(rel, data + json.dumps(first, sort_keys=True).encode() + b'\n')
        self.assert_stops(edit, 'records.jsonl holds a record no outcome line names')

    def test_a_record_not_submitted(self):                     # S9 v08
        self.edit_record(lambda r: r['meta']['runner'].update(submitted=False), 'the record is not a submitted episode')

    def test_a_record_of_another_seed(self):                   # S9 v09
        self.edit_record(lambda r: r['provenance'].update(seed=r['provenance']['seed'] + 1),
                         "the record's model or seed is not the plan's")

    def test_a_record_of_another_person_or_block(self):        # N1: the record is its item's spec's
        self.edit_record(lambda r: r['meta'].update(person_id='dev30650'),
                         "the record's person or block is not its item's spec's")

    def test_a_good_fetch_is_copied_byte_for_byte_and_twice_refused(self):
        self.ds.ingest(1, self.out)
        for rel in ('records.jsonl', 'report.json'):
            with open(os.path.join(self.out, DRY_RUN + '.b1', rel), 'rb') as a, \
                    open(os.path.join(self.ds.root, DRY_RUN + '.b1', rel), 'rb') as b:
                self.assertEqual(a.read(), b.read())
        self.assertTrue(os.path.isfile(os.path.join(self.ds.root, 'box_run_log', DRY_RUN + '.b1.jsonl')))
        with self.assertRaises(R.DatasetError):
            self.ds.ingest(1, self.out)

    def test_a_job_harness_stop_stops_the_run(self):
        ds2_root = os.path.join(self.FX.D, 'ds_h')
        self.jstate = os.path.join(self.tmp, 'js_h')
        os.makedirs(self.jstate)
        ds = self.dataset(inp=self.inputs(root=ds2_root))
        d = ds.next_batch()
        beh = FK.Behaviours()
        beh.by[self.ids(ds)['A0']] = 'invalid'
        out = os.path.join(self.FX.D, 'out_h')
        self.assertEqual(FK.job(J, d, out, self.FX.L, api=FK.make_api(J, beh)[0], oracle_mod=(self.O, self.TB)).run(),
                         J.EXIT_HARNESS)
        with self.assertRaises(R.HarnessStop):
            ds.ingest(1, out)
        self.assertEqual(ds.stopped['kind'], 'job:result')
        self.assertEqual(ds.tasks[self.ids(ds)['A0']]['outcome'], 'stopped')

    def test_a_harness_outcome_of_a_crashed_job_stops_the_run(self):
        self.jstate = os.path.join(self.tmp, 'js_hc')
        os.makedirs(self.jstate)
        ds = self.dataset(inp=self.inputs(root=os.path.join(self.FX.D, 'ds_hc')))
        d = ds.next_batch()
        beh = FK.Behaviours()
        beh.by[self.ids(ds)['A0']] = 'invalid'
        out = os.path.join(self.FX.D, 'out_hc')
        self.assertEqual(FK.job(J, d, out, self.FX.L, api=FK.make_api(J, beh)[0], oracle_mod=(self.O, self.TB)).run(),
                         J.EXIT_HARNESS)
        os.remove(os.path.join(out, J.JOB_DIR, J.JOB_REPORT))     # a crash after the line: no report, the line alone
        with self.assertRaises(R.HarnessStop):
            ds.ingest(1, out)
        self.assertEqual(ds.stopped['kind'], 'job:outcome')


# ================================================================= re-runs and detail logs (ruled 17 Nov 17:5x)
class TestReruns(DSCase):
    """A refused start is a void (re-run, counted in the void rate); an oracle failure on a refused call is re-run once
    ('oracle_rerun': the task cap counts it, the void rate does not); more than LIBRARY_STOP library refusals in a run
    stop it; the jobs' detail logs ride with the job's files only."""

    def fetch(self, ds, name):
        """Run the next batch's job into a fresh folder without ingesting it: (k, out)."""
        d = ds.next_batch()
        out = os.path.join(self.FX.D, name)
        FK.job(J, d, out, self.FX.L, api=FK.make_api(J, self.beh)[0], oracle_mod=(self.O, self.TB)).run()
        return len(ds.batches), out

    def batch_ok(self, ds):
        """run_batch, with an ingest that raises turned into a test failure."""
        try:
            return self.run_batch(ds)
        except (R.DatasetError, R.HarnessStop) as e:
            self.fail(f'the ingest raised {type(e).__name__}: {e}')

    def test_a_start_void_reruns_and_counts_in_the_void_rate(self):
        for k, name in ((R, 'VOID_MIN_N'), (R, 'VOID_STOP_RATE')):
            self.addCleanup(setattr, k, name, getattr(k, name))
        R.VOID_MIN_N, R.VOID_STOP_RATE = 0, 1.0                  # the rate hold off: two voids in three attempts
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by.update({ids['F0']: ['start_refused', 'ok'], ids['B0']: ['infra', 'ok']})
        self.batch_ok(ds)
        a = ds.tasks[ids['F0']]['attempts'][0]
        self.assertEqual((a['class'], a['reason'], a['library'], a['library_hits']), ('void', J.START_VOID, True, 1))
        self.assertIsNotNone(a['text_sha256'])
        self.assertNotIn('refusal', a)                          # M2: the journal keeps the code and the sha only
        self.assertEqual(ds.void_counts()[:2], (2, 3))          # the start void and B0's infra void, both counted
        self.batch_ok(ds)
        self.assertEqual(ds.batches[2]['tasks'][0], (ids['F0'], 2))
        self.assertEqual(ds.tasks[ids['F0']]['state'], 'written')
        self.assertEqual(ds.rerun_stats(), {'start_voids': {'n': 1, 'next': {'written': 1}},      # B0's void is not one
                                            'oracle_reruns': {'n': 0, 'next': {}}, 'library_hits': 1})

    def test_an_oracle_rerun_stays_out_of_the_void_rate(self):
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by[ids['A0']] = ['cell_fail', 'ok']
        self.batch_ok(ds)
        t = ds.tasks[ids['A0']]
        self.assertEqual((t['state'], t['outcome'], t['attempts'][0]['class'], t['attempts'][0]['text_sha256']),
                         ('pending', None, R.RERUN, R.text_sha('oracle_failed:cell_failed', 'result 1')))
        self.assertEqual(ds.outcomes()[ids['A0']], 'void')
        self.assertEqual(ds.void_counts()[:2], (0, 2))
        self.assertEqual(ds.rerun_stats()['oracle_reruns'], {'n': 1, 'next': {'pending': 1}})
        self.batch_ok(ds)
        self.assertIn((ids['A0'], 2), ds.batches[2]['tasks'])
        self.assertEqual(ds.tasks[ids['A0']]['state'], 'written')
        self.assertEqual(ds.void_counts()[:2], (0, 3))          # (coordinator 17 Nov) as if A0 had passed at once
        self.assertEqual(ds.rerun_stats()['oracle_reruns'], {'n': 1, 'next': {'written': 1}})
        self.assertIsNone(ds.held)
        self.assertEqual(R.Dataset(ds.root, self.jstate).tasks, ds.tasks)          # the journal replays it

    def test_a_drop_without_a_refused_call_is_not_rerun(self):
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by.update({ids['A0']: 'cell_fail', ids['B0']: 'differs'})
        self.beh.over = {'turn_log': []}                         # an oracle failure with no call that returned ok False
        self.run_batch(ds)
        self.assertEqual(ds.tasks[ids['A0']]['outcome'], 'refused:oracle_failed:cell_failed')
        self.assertEqual(ds.tasks[ids['B0']]['outcome'], 'refused:rebuild_differs')
        self.assertEqual(ds.rerun_stats()['oracle_reruns']['n'], 0)

    def test_the_task_cap_counts_oracle_reruns(self):
        self.addCleanup(setattr, R, 'VOID_MIN_N', R.VOID_MIN_N)
        R.VOID_MIN_N = 0                                         # the rate hold off: the cap alone
        self.addCleanup(setattr, R, 'VOID_STOP_RATE', R.VOID_STOP_RATE)
        R.VOID_STOP_RATE = 1.0
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by[ids['A0']] = ['start_refused', 'cell_fail', 'differs']
        self.run_batch(ds)
        self.run_batch(ds)
        self.assertEqual([a['class'] for a in ds.tasks[ids['A0']]['attempts']], ['void', R.RERUN])
        self.assertIsNone(ds.held)
        self.beh.by[ids['A0']] = ['start_refused']
        self.run_batch(ds)
        self.assertEqual((ds.held or {}).get('kind'), 'void_cap')

    def test_more_than_three_library_refusals_stop_the_run(self):
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by.update({ids['A0']: 'cell_lib', ids['B0']: ['start_refused', 'start_refused', 'ok']})
        self.batch_ok(ds)                                        # A0 re-run, B0 start void: 2
        self.assertEqual(ds.rerun_stats()['library_hits'], 2)
        self.beh.by[ids['B0']] = ['ok']
        self.batch_ok(ds)                                        # A0 refused: 3, not over
        self.assertEqual(ds.rerun_stats()['library_hits'], 3)
        self.assertIsNone(ds.stopped)
        self.jstate = os.path.join(self.tmp, 'js_lib')          # a second run: its own state and root
        os.makedirs(self.jstate)
        ds2 = self.dataset(inp=self.inputs(root=os.path.join(self.FX.D, 'ds_lib')))
        ids2 = self.ids(ds2)
        self.beh.by.update({ids2['A0']: 'cell_lib', ids2['B0']: ['start_refused', 'start_refused']})
        self.run_batch(ds2)
        with self.assertRaises(R.HarnessStop):
            self.run_batch(ds2)                                  # A0 refused, B0 void again: 4
        self.assertEqual(ds2.stopped['kind'], 'library')

    def test_library_hits_count_every_outcome_and_the_whole_turn_log(self):      # S8
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by.update({ids['F0']: 'lib_retry', ids['A0']: 'lib_retry', ids['B0']: 'start_refused'})
        self.batch_ok(ds)                       # F0, A0 written after a refused call each; B0 a refused start: 3
        for t in ('F0', 'A0'):
            self.assertEqual((ds.tasks[ids[t]]['state'], ds.tasks[ids[t]]['attempts'][-1]['library_hits']),
                             ('written', 1))
        self.assertEqual(ds.rerun_stats()['library_hits'], 3)
        self.r2i.rules = {ids['F0']: ['a']}     # F0's loss turn: refused:failed_turn; its hit still counts
        ds.keep_chain(self.keep_run(ds))
        self.assertEqual(ds.tasks[ids['F0']]['outcome'], 'refused:failed_turn')
        self.assertEqual(ds.rerun_stats()['library_hits'], 3)
        self.assertIsNone(ds.stopped)
        with self.assertRaises(R.HarnessStop):
            self.run_batch(ds)                  # B0's second refused start: 4, over 3
        self.assertEqual(ds.stopped['kind'], 'library')

    def test_box_text_never_reaches_the_journal_stop_or_status(self):            # M2
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by.update({ids['F0']: 'start_planted', ids['A0']: 'error_planted'})
        try:
            self.run_batch(ds)                  # F0: a start void naming a manifest id; A0: a harness error naming it
        except R.HarnessStop as e:
            exc = e
        except Exception as e:                                  # noqa: BLE001 - only a stop is the outcome
            self.fail(f'the ingest raised {type(e).__name__}, not a stop')
        else:
            self.fail('a job harness stop did not stop the run')
        a = ds.tasks[ids['F0']]['attempts'][0]
        self.assertEqual((a['class'], a['reason'], a['library_hits']), ('void', J.START_VOID, 1))
        with open(ds.jpath, 'rb') as f:
            journal = f.read()
        with open(os.path.join(ds.root, R.STOP), 'rb') as f:
            stop = f.read()
        for blob in (journal, stop, str(exc).encode(), json.dumps(ds.stopped).encode()):
            self.assertNotIn(FK.PLANTED.encode(), blob)
            self.assertNotIn(b'r3a_start_face refused', blob)            # no box text at all, scrubbed or not
            self.assertNotIn(b'non-infra error', blob)
        self.assertEqual(ds.stopped['kind'], 'job:result')
        self.assertTrue(J.SHA_RE.fullmatch(ds.stopped['text_sha256']))
        self.assertIn(ds.stopped['text_sha256'], str(exc))
        out = os.path.join(ds.root, 'jobs', ds.batches[1]['run_id'], J.OUTCOMES)
        with open(out, 'rb') as f:              # the D: copy holds the texts, scrubbed on the job
            lines = [json.loads(x) for x in f.read().splitlines()]
        ends = {ln['task_id']: ln for ln in lines if not ln.get('start')}
        self.assertIn('<hdri id>', ends[ids['F0']]['refusal'])
        self.assertIn('<hdri id>', ends[ids['A0']]['reason'])
        self.assertNotIn(FK.PLANTED, json.dumps(ends))
        self.assertEqual(R.text_sha(ends[ids['F0']]['reason'], ends[ids['F0']]['refusal']), a['text_sha256'])

    def test_the_detail_logs_ride_with_the_jobs_files_only(self):
        ds = self.dataset()
        ids = self.ids(ds)
        self.beh.by[ids['A0']] = 'cell_lib'
        self.run_batch(ds)
        run = DRY_RUN + '.b1'
        name = J.task_dir_name({'task_id': ids['A0'], 'attempt': 1})
        p = os.path.join(ds.root, 'jobs', run, J.TASKS_DIR, name, J.DETAILS_NAME)
        with open(p, 'rb') as f:
            self.assertIn(FK.DETAIL_MARK.encode(), f.read())
        for base, _d, names in os.walk(os.path.join(ds.root, run)):             # the records' folder: none of it
            for n in names:
                with open(os.path.join(base, n), 'rb') as f:
                    self.assertNotIn(FK.DETAIL_MARK.encode(), f.read())
        with open(ds.jpath, 'rb') as f:
            self.assertNotIn(FK.DETAIL_MARK.encode(), f.read())
        root = os.path.realpath(ROOT) + os.sep
        self.assertFalse(os.path.realpath(p).startswith(root))

    def edit_end(self, out, tid, fn):
        """Edit task tid's end line with fn and re-hash the job report, so only the outcome checks can catch it."""
        ol = os.path.join(out, J.JOB_DIR, J.OUTCOMES)
        with open(ol) as f:
            lines = [json.loads(x) for x in f]
        for ln in lines:
            if ln['task_id'] == tid and not ln.get('start'):
                fn(ln)
        data = ''.join(J.canon(x) + '\n' for x in lines).encode()
        with open(ol, 'wb') as f:
            f.write(data)
        self.rehash(out, os.path.join(J.JOB_DIR, J.OUTCOMES), data)

    def rehash(self, out, rel, data):
        rp = os.path.join(out, J.JOB_DIR, J.JOB_REPORT)
        with open(rp) as f:
            rep = json.load(f)
        rep['files'][rel] = FK.sha(data)
        with open(rp, 'w') as f:
            json.dump(rep, f)

    def test_the_fetch_checks_refusals_and_detail_files(self):
        cases = {
            'written_refusal': ('ok', lambda ln: ln.update(refusal='x')),
            'start_void_without_text': ('start_refused', lambda ln: ln.update(refusal=None)),
            'refusal_on_another_drop': ('differs', lambda ln: ln.update(refusal='x')),
            'refusal_too_long': ('cell_fail', lambda ln: ln.update(refusal='x' * (J.REFUSAL_CHARS + 1))),
        }
        for n, (name, (beh, edit)) in enumerate(sorted(cases.items())):
            with self.subTest(name):
                self.jstate = os.path.join(self.tmp, f'js_f{n}')
                os.makedirs(self.jstate)
                ds = self.dataset(inp=self.inputs(root=os.path.join(self.FX.D, f'ds_f{n}')))
                ids = self.ids(ds)
                self.beh.by[ids['A0']] = beh
                k, out = self.fetch(ds, f'out_f{n}')
                self.edit_end(out, ids['A0'], edit)
                with self.assertRaises(R.HarnessStop):
                    ds.ingest(k, out)
                self.assertEqual(ds.stopped['kind'], 'fetch')
        for n, what in enumerate(('other_task', 'raw_with_report')):
            with self.subTest(what):
                self.jstate = os.path.join(self.tmp, f'js_d{n}')
                os.makedirs(self.jstate)
                ds = self.dataset(inp=self.inputs(root=os.path.join(self.FX.D, f'ds_d{n}')))
                ids = self.ids(ds)
                k, out = self.fetch(ds, f'out_d{n}')
                if what == 'other_task':
                    rel = os.path.join(J.JOB_DIR, J.TASKS_DIR, J.task_dir_name({'task_id': ids['A1'], 'attempt': 1}),
                                       J.DETAILS_NAME)
                else:
                    rel = os.path.join(J.JOB_DIR, J.TASKS_DIR, J.task_dir_name({'task_id': ids['A0'], 'attempt': 1}),
                                       J.DETAILS_RAW)
                FK.write(os.path.join(out, rel), b'{}\n')
                self.rehash(out, rel, b'{}\n')
                with self.assertRaises(R.HarnessStop):
                    ds.ingest(k, out)
                self.assertEqual(ds.stopped['kind'], 'fetch')

    def test_a_crashed_jobs_raw_detail_log_is_never_copied(self):
        ds = self.dataset()
        ids = self.ids(ds)
        d = ds.next_batch()
        out = os.path.join(self.FX.D, 'out_crash')
        api, beh = FK.make_api(J)

        def dies(spec, cfg, policy, tok, final_plan=None, **k):
            with open(os.environ[J.DETAIL_ENV], 'a') as f:
                f.write(FK.detail_line(spec) + '\n')
            raise SystemExit('the box went away')            # the job crashes inside the episode: no report
        api.run_episode = dies
        with self.assertRaises(SystemExit):
            FK.job(J, d, out, self.FX.L, api=api, oracle_mod=(self.O, self.TB)).run()
        name = J.task_dir_name({'task_id': ids['F0'], 'attempt': 1})
        self.assertTrue(os.path.isfile(os.path.join(out, J.JOB_DIR, J.TASKS_DIR, name, J.DETAILS_RAW)))
        ds.ingest(1, out)
        self.assertEqual(ds.tasks[ids['F0']]['attempts'][0]['class'], 'void')
        self.assertFalse(os.path.exists(os.path.join(ds.root, 'jobs', DRY_RUN + '.b1', J.TASKS_DIR, name)))


# ================================================================= the journal and statistics
class TestJournal(DSCase):
    def test_a_line_that_cannot_apply_leaves_memory_as_the_journal(self):     # final check M1-bis, m08
        ds = self.dataset()
        d = ds.next_batch()
        self.assertIsNotNone(d)
        b = ds.batches[1]
        self.assertGreaterEqual(len(b['tasks']), 2)
        before = (copy.deepcopy(ds.tasks), ds.held)
        pend = [t for t in ds.order if ds.tasks[t]['state'] == 'pending']
        self.assertTrue(pend)
        with self.assertRaises(R.DatasetError):                 # a cap on a task that is not pending (batched)
            ds._commit({'ev': 'hold', 'kind': 'void_cap', 'why': 'x', 'task_ids': [pend[0], b['tasks'][0][0]]})
        self.assertEqual((ds.tasks, ds.held), before)
        with self.assertRaises(R.DatasetError):                 # a task named twice: not the form
            ds._commit({'ev': 'hold', 'kind': 'void_cap', 'why': 'x', 'task_ids': [pend[0], pend[0]]})
        self.assertEqual((ds.tasks, ds.held), before)
        bad = [[t, a, 'void', 'infra', None, None, None, 0] for t, a in b['tasks']]
        bad[-1][-1] = -1                                         # the last outcome cannot apply: the first ones did
        with self.assertRaises(R.DatasetError):
            ds._commit({'ev': 'ingest', 'k': 1, 'exit': 0, 'outcomes': bad, 'retries': {}})
        self.assertEqual((ds.tasks, ds.held), before)
        ds2 = R.Dataset(ds.root, self.jstate)
        self.assertEqual((ds.tasks, ds.batches, ds.held), (ds2.tasks, ds2.batches, ds2.held))
        self.assertEqual(ds.batches[1]['status'], 'out')
        self.assertEqual(self.journal_evs(ds), ['plan', 'batch'])

    def test_a_temp_batch_folder_at_another_sha_stops(self):              # final check m03
        ds = self.dataset()
        with mock.patch.object(R.os, 'rename', side_effect=OSError('a crash before the rename')):
            with self.assertRaises(OSError):
                ds.next_batch()
        name = f'{ds.run}.b1'
        with open(os.path.join(ds._batch_tmp(name), J.BATCH_NAME), 'ab') as f:
            f.write(b' ')
        try:
            R.Dataset(ds.root, self.jstate)
        except R.HarnessStop:
            pass
        except Exception as e:                                  # noqa: BLE001 - only a stop is the refusal
            self.fail(f'the open raised {type(e).__name__}, not a stop')
        else:
            self.fail('a batch folder at another sha256 was renamed')
        self.assertFalse(os.path.lexists(os.path.join(ds.root, 'batches', name)))
        with open(os.path.join(ds.root, R.STOP)) as f:
            self.assertEqual(json.load(f)['kind'], 'batch')

    def test_an_existing_batch_folder_refuses(self):                      # final check m04
        ds = self.dataset()
        os.makedirs(os.path.join(ds.root, 'batches', f'{ds.run}.b1'))
        try:
            ds.next_batch()
        except R.DatasetError as e:
            self.assertIn('its batch folder exists but the journal has no batch 1', str(e))
        except Exception as e:                                  # noqa: BLE001
            self.fail(f'next_batch raised {type(e).__name__}, not the refusal')
        else:
            self.fail('next_batch wrote over an existing batch folder')
        self.assertEqual(ds.batches, {})
        self.assertNotIn('batch', self.journal_evs(ds))
    def test_a_torn_or_changed_journal_or_plan_stops(self):
        ds = self.dataset()
        ds.next_batch()
        with open(ds.jpath, 'ab') as f:
            f.write(b'{"ev": "hold"')
        with self.assertRaises(R.HarnessStop):
            R.Dataset(ds.root, self.jstate)
        with open(ds.jpath, 'rb') as f:
            data = f.read()
        with open(ds.jpath, 'wb') as f:
            f.write(data[:data.rindex(b'\n') + 1] + b'{"ev": "adult", "results": [["x", "kept", 0]]}\n')
        with self.assertRaises(R.HarnessStop):
            R.Dataset(ds.root, self.jstate)

    @T.needs_screen
    @T.needs_judge
    def test_a_changed_ledger_stops_at_open_and_at_close(self):     # N3 (ruling 18:04 S3)
        ds = self.dataset()
        with open(self.ledger, 'rb') as f:
            data = f.read()
        with open(self.ledger, 'ab') as f:
            f.write(b' ')
        with self.assertRaises(R.HarnessStop):
            R.Dataset(ds.root, self.jstate)                      # at open
        with open(ds.jpath) as f:
            ev = [json.loads(x) for x in f][-1]
        self.assertEqual((ev['ev'], ev['kind']), ('stop', 'ledger'))
        self.assertIn('(open; ruling 18:04 S3)', ev['why'])
        self.jstate = os.path.join(self.tmp, 'js_l2')
        os.makedirs(self.jstate)
        with open(self.ledger, 'wb') as f:
            f.write(data)
        ds, kr = TestSchedule.to_close(self, inp=self.inputs(root=os.path.join(self.FX.D, 'ds_l2')))
        with open(self.ledger, 'ab') as f:
            f.write(b' ')
        with self.assertRaises(R.HarnessStop):
            ds.close(self.F.select_kept, kr.admitted())          # at close
        kr.close()
        self.assertEqual(ds.stopped['kind'], 'ledger')
        self.assertIn('(close; ruling 18:04 S3)', ds.stopped['why'])
        self.assertFalse(os.path.lexists(os.path.join(ds.root, R.MANIFEST)))

    def test_a_batch_folder_is_journalled_before_its_name(self):     # N4
        ds = self.dataset()
        tmp = ds._batch_tmp(f'{ds.run}.b1')
        os.makedirs(tmp)                                         # an orphan of a crash before the journal line
        FK.write(os.path.join(tmp, 'other.txt'), b'x')
        try:
            ds.next_batch()
        except R.DatasetError as e:
            self.assertIn('the orphan batch folder holds something else', str(e))
        except Exception as e:                                  # noqa: BLE001 - only the refusal is the check
            self.fail(f'next_batch raised {type(e).__name__}, not the refusal')
        else:
            self.fail('next_batch took a folder that holds something else')
        self.assertTrue(os.path.isfile(os.path.join(tmp, 'other.txt')))      # never removed
        os.remove(os.path.join(tmp, 'other.txt'))
        FK.write(os.path.join(tmp, J.BATCH_NAME), b'{}')
        try:
            d = ds.next_batch()                                  # removed by its exact name, then written anew
        except Exception as e:                                  # noqa: BLE001 - the orphan must not block the run
            self.fail(f'an orphan batch folder blocked next_batch ({type(e).__name__})')
        self.assertFalse(os.path.lexists(tmp))
        self.assertEqual(sorted(os.listdir(d)), sorted([J.BATCH_NAME, J.ITEMS_NAME]))
        self.assertEqual(sorted(os.listdir(os.path.dirname(d))), [os.path.basename(d)])
        self.jstate = os.path.join(self.tmp, 'js_n4')
        os.makedirs(self.jstate)
        ds = self.dataset(inp=self.inputs(root=os.path.join(self.FX.D, 'ds_n4')))
        real = os.rename
        with mock.patch.object(R.os, 'rename', side_effect=OSError('a crash before the rename')):
            with self.assertRaises(OSError):
                ds.next_batch()
        name = f'{ds.run}.b1'
        self.assertEqual(ds.batches[1]['run_id'], name)          # journalled, under the temp name
        self.assertTrue(os.path.isdir(ds._batch_tmp(name)))
        self.assertIs(os.rename, real)
        ds2 = R.Dataset(ds.root, self.jstate)                    # the next open finishes the rename
        self.assertTrue(os.path.isfile(os.path.join(ds.root, 'batches', name, J.BATCH_NAME)))
        self.assertFalse(os.path.lexists(ds._batch_tmp(name)))
        self.assertEqual(ds2.batches[1]['status'], 'out')

    def test_the_repository_pin_is_the_draw_codes_weights(self):
        self.assertIsNone(R.weights_problem(R.CLASS_WEIGHTS_FILE, R.draw_weights()))
        for k in R.WEIGHT_NAMES:
            now = R.draw_weights()
            now[k] = {'x': 1.0} if isinstance(now[k], dict) else now[k] + 0.01
            self.assertIsNotNone(R.weights_problem(R.CLASS_WEIGHTS_FILE, now))

    @needs_dir('P26B_DEV_DRAW', DEV_DRAW, 'a stored draw of R3a dev targets (private per-person data)', ('manifest.json',))
    def test_the_dev_draw_redraws_its_envs_byte_identical_under_the_pin(self):
        """Q9's small-block redraw: with the pin asserted, r3a_target.env_spec redraws every dev target's env exactly
        as the stored draw holds it (the draw code is unchanged, so the draws stay byte-identical)."""
        d = os.environ.get('P26B_DEV_DRAW', DEV_DRAW)
        self.assertIsNone(R.weights_problem(R.CLASS_WEIGHTS_FILE, R.draw_weights()))
        TG = J.runner_mod('r3a_target')
        with open(os.path.join(d, 'manifest.json')) as f:
            mfst = json.load(f)
        n = 0
        for row in mfst['people']:
            with open(os.path.join(d, row['dir'], 'target.json')) as f:
                rec = json.load(f)
            got = TG.env_spec(rec['seed'], rec['person_id'])
            self.assertTrue(J.canon(got) == J.canon(rec['env']), 'a redrawn env differs from the stored draw')
            n += 1
        self.assertEqual(n, len(mfst['people']))

    def test_fisher(self):
        self.assertAlmostEqual(R.fisher_p(1, 9, 11, 3), 0.002759, places=5)
        self.assertAlmostEqual(R.fisher_p(3, 1, 1, 3), 0.485714, places=5)
        self.assertEqual(R.fisher_p(0, 0, 0, 0), 1.0)
        self.assertAlmostEqual(R.fisher_p(5, 5, 5, 5), 1.0)

    def test_task_in_keys_matches_records_and_item_problems(self):
        """item['task'] follows records.TASK_IN_KEYS (and families_r3a.record_task): no 'kind'/'form'."""
        rec_mod = J.runner_mod('records')
        self.assertEqual(R.TASK_IN_KEYS, rec_mod.TASK_IN_KEYS)
        plan, items = self.make()
        self.assertTrue(items)
        rc_here = J.run_config({'run_config': plan['run_config'], 'stage': plan['stage'], 'mode': 'r3a',
                                'dry_run': plan['dry_run']}, plan['stage']['root'])
        api = FK.make_api(J)[0]
        it = copy.deepcopy(items[0])
        self.assertEqual(R.item_problems(it, rc_here, plan['stage'], True, self.O, api), [])
        bad_kind = copy.deepcopy(it)
        bad_kind['task']['kind'] = it['kind']
        self.assertTrue(any('record task' in p for p in
                            R.item_problems(bad_kind, rc_here, plan['stage'], True, self.O, api)))
        bad_fam = copy.deepcopy(it)
        bad_fam['task']['family'] = 'other_family'
        self.assertTrue(any('record task' in p for p in
                            R.item_problems(bad_fam, rc_here, plan['stage'], True, self.O, api)))


if __name__ == '__main__':
    unittest.main()
