"""P24b's heavy test (opt-in): R3a records on real episodes (16 Nov 2026; fix round S4 and the measure cell, the same
day).

TestRealRecords: four real episodes on the laptop template (topo:L2_1048), one after the other, through the runner's own
episode process (render the front view, then submit): two in mode 'r3a' and two in mode 'dev', all on world 'real'.
  r3a  the run config is built under stand-in R3a pins (an r3a RunConfig needs them: fix round N2). With this tree's
       own pins (None until PREREG_R3a) an r3a RecordWriter refuses to start. With the stand-in pins it starts; P4's
       backend (main since 53ed006) keeps a real h3_log, so scene_proc reports no stand-in, and a front render is no
       margin view: each episode is written, with canaries planted in every private key of the result. Each written
       record's images verify strict, check_record(rec, 'r3a') passes, and no canary reaches any written file. Once
       the pins are gone again, each episode is refused 'pin_missing'.
  dev  written: two records whose images are the bytes the model saw, verified strict (real renders decode to their
       stated size), canaries reaching no written file; the exporter refuses the file (the 'test' tag and the stamp).
TestMeasureCell: one r3a episode whose first cell renders the front view and calls cg.measure.skin_colour on it (an
R3a measure; RUNNER_MEASURE_CELL and RUNNER_MEASURE override the cell and the measure's name). RUNNER_MEASURE_EXPECT
names what the tree under test does, and the test holds it to that:
  'started' (the default; the deciding check): the measure's value came back; the episode's measure_services holds
            exactly one (pid, start time), registered by the runner and gone after close (the runner only watches it,
            never signals it); measure_priv_log holds one entry for the measure;
  'not_built' (main 9dfcdaf: P12's registry builds no measure yet, so MeasureClient.measure refuses every call with
            registry.NOT_BUILT before it starts the service): the model saw that refusal, no service started
            (measure_services []), measure_priv_log [].
Either way the episode is written as an r3a record (stand-in pins) that verifies strict and passes check_record.
The infra counts (R4's audit) are printed with the episodes' identities and the measure services seen.
P24c: no setup starts from a document start pool; the r3a episodes run m4_runner_blender_test.heavy_inputs (the mh template
RUNNER_MH_TEMPLATE: counted R3a is mh-only since 17 Nov, so the r3a cases skip without it; the gates of common.R3aFix
over the real pooled-mean state, the trusted start with its start rows); the licence pin is r3a_markers'
tag; the r3a meta carries the three markers exactly; every r3a add passes a final front render (a stand-in until P25:
the JPEG q90 of the episode's own front render, which the model saw).

Laptop rules: one Blender at a time, -t 2, nice 19, under the slot2 lock, a hold under 20 minutes; needs D: (the face
library the template's positions come from). Opt in with RUNNER_BLENDER=1:

    bash <night>/slot2.sh 1100 bash <a script that runs, in a frozen tree:>
        RUNNER_BLENDER=1 RUNNER_TEST_TMP=/var/tmp/... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
            runner/tests/m4_records_blender_test.py
"""
import copy
import json
import os
import sys
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as T  # noqa: E402
import m4_runner_blender_test as H  # noqa: E402
import runner.records as RR  # noqa: E402
import runner.r3a_markers as M  # noqa: E402
import runner.r3a_pins as PINS  # noqa: E402

RE, RL, P = T.RE, T.RL, T.P
TAG = M.LICENCE_TAG                                         # P24c: the PREREG pin equals the ruled tag
SYS_PINS = {'system_code.txt': RE.sha256(P.SYSTEM['code'].encode('utf-8'))}
STANDIN_PINS = dict(PREREG_R3A_SHA256='2' * 64, LICENCE_TAG_R3A=TAG, SYSTEM_PINS_R3A=dict(SYS_PINS),
                    K_TABLE_R3A_SHA256=None)
CANARY = 'cnryheavy5521'
TASK = {'family': 'heavy', 'recovery': None, 'env': {'class': 'studio'}}
MEASURE = os.environ.get('RUNNER_MEASURE', 'measure.skin_colour')
MEASURE_CELL = os.environ.get('RUNNER_MEASURE_CELL') or (
    'r = cg.render(views=["front"], tier="P1")\nprint(cg.measure.skin_colour(image=r[0], region="cheeks"))')
MEASURE_EXPECT = os.environ.get('RUNNER_MEASURE_EXPECT', 'started')
NOT_BUILT = '{name}: this measure is not built yet on the real server'     # scene_server/measure/registry.NOT_BUILT


def spec_of(case, mode, i):
    """(spec, gate kwargs): heavy_inputs', text-only opening, so the one image is the front render."""
    spec, gates = H.heavy_inputs(case, mode, i, opening=[{'user': 'Render the front view, look at it, then submit.'}])
    spec['task_id'] = f'p24b-heavy-{mode}-{i}'
    if mode != 'r3a':
        spec['meta'] = {'person_id': f'p-heavy-{i}'}
    return spec, gates


def config(mode, run_id, base_dir, gates):
    tag = TAG if mode == 'r3a' else T.TEST_TAG
    with mock.patch.multiple(PINS, **STANDIN_PINS):        # N2: an r3a run config needs the pins
        return RE.RunConfig(run_id, 'scripted', 1, tag, mode=mode, world_required='real', threads=2, nice=19,
                            base_dir=base_dir, **gates)


def front_of(r):
    """A stand-in for P25's final front render until P25 lands: the JPEG q90 of the episode's front render (the
    bytes the model saw), or a grey JPEG when the episode showed none (the measure cell)."""
    shown = {x['sha256'] for m in r['messages'] if isinstance(m.get('content'), list) for x in m['content']
             if isinstance(x, dict) and x.get('type') == 'image'}
    if len(shown) == 1:
        (h,) = shown
        return {'bytes': r['images'][h]['bytes'], 'sha256': h}
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new('RGB', (48, 64), (128, 128, 128)).save(buf, 'JPEG', quality=90)
    return {'bytes': buf.getvalue(), 'sha256': RE.sha256(buf.getvalue())}


def with_p25_final(r):
    """TEST ONLY (P25 fix round v2, S2 and NIT 2): these episodes run no P25 final step (no final plan), but
    an r3a record holds it: the kept pair's verdict (meta.runner.rebuild, status 'ok') and the eval-shot front, which
    must be the result's own (res['final_front']). The stand-in front_of(r) is both the result's and the writer's, as
    P25's run passes it (the same bytes: front_of is deterministic)."""
    ff = front_of(r)
    return dict(r, final={'status': 'ok', 'differs_in': None, 'guard': None, 'front_why': None,
                          'recovered_renders': 0}, final_front=dict(ff, size=RR._decoded_size(ff['bytes'])[0]))


def plant(r):
    r = copy.deepcopy(r)
    r['measure_priv_log'] = list(r.get('measure_priv_log') or []) + [{'tx': 'cell 1', 'name': 'measure.x',
                                                                       'value': CANARY + 'priv'}]
    r['scene'] = dict(r['scene'], template={'name': CANARY + 'tpl'},
                      stats=dict(r['scene'].get('stats') or {}, details={'items': [{'detail': CANARY + 'det'}]}))
    r['validity_faults'] = dict(r['validity_faults'], note=CANARY + 'val')
    r['privileged'] = dict(r['privileged'], rule=CANARY + 'rule')
    return r


def written_text(run_dir, run_log):
    out = []
    for dp, _, fns in os.walk(run_dir):
        for fn in fns:
            out.append(fn)
            if not fn.endswith('.jpg'):
                with open(os.path.join(dp, fn), encoding='utf-8') as f:
                    out.append(f.read())
    with open(run_log, encoding='utf-8') as f:
        out.append(f.read())
    return '\n'.join(out)


class MeasurePolicy(H.Policy):
    """Turn 0: the measure cell; turn 1: submit."""

    def __call__(self, req, ep):
        self.n += 1
        if self.n == 1:
            return P.render_calls([{'name': 'python', 'args': {'code': MEASURE_CELL}}])
        return P.render_calls([{'name': 'submit', 'args': {}}])


class Case(T.TmpCase):
    def episode(self, spec, cfg, policy):
        r = RE.run_episode(spec, cfg, policy, T.tok())
        self.assertIsNone(r['error'], r['error'])
        self.assertIs(r['invalid'], False, r['validity_faults'])
        self.assertEqual((r['world'], r['end_reason'], r['submitted']), ('real', 'submitted', True))
        sc = r['scene']
        self.assertIsInstance(sc['measure_services'], list)
        for pid, st in sc['measure_services']:             # registered and gone after close (never signalled)
            self.assertIn((pid, st), RL.SceneLink._seen)
            self.assertTrue(RL.proc_gone((pid, st)))
        self.assertIsInstance(r['recovered_faults'], dict)
        return r

    def seen(self, mode, r):
        sc = r['scene']
        return {'mode': mode, 'episode': (sc['episode_pid'], sc['episode_start_time']),
                'worker': (sc['worker_pid'], sc['worker_start_time']), 'measure_services': sc['measure_services'],
                'recovered': r['recovered_faults'], 'h3_standin': r['privileged'].get('h3_log_standin') is not None,
                'h3_entries': len(r['h3_log'] or []), 'wall_s': r['timing']['wall_s']}

    def check_written(self, rec, run_dir, run_log):
        """S4: a written r3a record verifies strict, passes check_record under the pins, and carries no canary."""
        self.assertEqual(RR.verify_images(rec, run_dir), (True, ''))
        with mock.patch.multiple(PINS, **STANDIN_PINS):
            self.assertIsNone(RR.check_record(rec, 'r3a'))
        self.assertEqual({k: rec['meta'][k] for k in M.MARKER_KEYS},
                         {'library': M.library(), 'run': M.RUN, 'sampler': M.SAMPLER})
        self.assertEqual(rec['meta']['runner']['refused_calls'], {})
        self.assertNotIn(CANARY, written_text(run_dir, run_log))


@unittest.skipUnless(H.BLENDER and H.data_ok('r3a'), H.blender_why('r3a'))
class TestRealRecords(Case):
    def test_r3a_records_on_main_and_dev_writes_real_records(self):
        res, seen = {'r3a': [], 'dev': []}, []
        cfgs = {m: config(m, f'p24b-heavy-{m}', self.tmp, spec_of(self, m, 0)[1]) for m in ('r3a', 'dev')}
        for mode in ('r3a', 'dev'):
            cfg = cfgs[mode]
            for i in range(2):
                spec = spec_of(self, mode, i)[0]
                r = self.episode(spec, cfg, H.Policy())
                seen.append(self.seen(mode, r))
                res[mode].append((r, spec))

        # ---- r3a: P4's real h3_log on main, so the records are written (S4)
        cfg = cfgs['r3a']
        log = self.out('runlog.jsonl')
        with self.assertRaisesRegex(RR.RecordError, 'is not pinned'):
            RR.RecordWriter(self.out('r3a'), cfg, mode='r3a', run_log=log)
        with mock.patch.multiple(PINS, **STANDIN_PINS):
            w = RR.RecordWriter(self.out('r3a'), cfg, mode='r3a', run_log=log)
            for r, spec in res['r3a']:
                self.assertIsNone(r['privileged'].get('h3_log_standin'))           # P4's h3_log on this backend
                self.assertEqual(r['h3_log'], [])                                   # a front render: no margin view
                rec, why = w.add(plant(with_p25_final(r)), spec, TASK, final_front=front_of(r))
                self.assertIsNone(why)
                self.check_written(rec, w.run_dir, log)
        for r, spec in res['r3a']:
            self.assertEqual(w.add(r, spec, TASK, final_front=front_of(r)), (None, 'pin_missing'))
        rep_r3a = w.report()
        self.assertEqual((rep_r3a['episodes'], rep_r3a['written'], rep_r3a['infra'], rep_r3a['excluded']),
                         (4, 2, 0, {'pin_missing': 2}))
        self.assertEqual(len(RR.load_records(w.records_path)), 2)

        # ---- dev: two real records
        dcfg = cfgs['dev']
        dlog = self.out('runlog_dev.jsonl')
        dw = RR.RecordWriter(self.out('dev'), dcfg, mode='dev', run_log=dlog, system_pins=dict(SYS_PINS))
        recs = []
        for r, spec in res['dev']:
            rec, why = dw.add(plant(r), spec, TASK)
            self.assertIsNone(why)
            recs.append(rec)
            shas = sorted({h for h, _ in RR.image_items(rec)})
            self.assertEqual(len(shas), 1)                                           # the one render the model saw
            self.assertEqual(RR.verify_images(rec, dw.run_dir), (True, ''))          # strict: real renders
            with open(os.path.join(dw.run_dir, RR.IMAGES_DIR, f'{shas[0]}.jpg'), 'rb') as f:
                self.assertEqual(f.read(), r['images'][shas[0]]['bytes'])
            self.assertIsNone(RR.check_record(rec, 'dev'))
        self.assertEqual(RR.load_records(dw.records_path), recs)
        self.assertNotIn(CANARY, written_text(dw.run_dir, dlog))
        EX = RR.exporter()
        self.assertFalse(EX.exportable(dw.records_path, EX.load_run_log(dlog))[0])
        rep_dev = dw.report()
        self.assertEqual((rep_dev['episodes'], rep_dev['written'], rep_dev['infra']), (2, 2, 0))
        self.assertEqual(self.leftovers(), [])
        infra = {'episodes': len(seen), 'infra': sum(1 for x in res['r3a'] + res['dev'] if x[0]['error']),
                 'recovered_retries': sum((x['recovered'] or {}).get('n', 0) for x in seen)}
        print('\nHEAVY_RECORDS', json.dumps({'infra': infra, 'r3a_report': rep_r3a, 'dev_report': rep_dev,
                                             'episodes': seen}, default=str), flush=True)


@unittest.skipUnless(H.BLENDER and H.data_ok('r3a'), H.blender_why('r3a'))
class TestMeasureCell(Case):
    def test_a_measure_cell_on_the_real_server(self):
        self.assertIn(MEASURE_EXPECT, ('started', 'not_built'))
        spec, gates = spec_of(self, 'r3a', 9)
        spec['task_id'] = 'p24b-heavy-measure'
        cfg = config('r3a', 'p24b-heavy-measure', self.tmp, gates)
        r = self.episode(spec, cfg, MeasurePolicy())
        sc = r['scene']
        shown = json.dumps(r['messages'])
        refusal = NOT_BUILT.format(name=MEASURE)
        names = [e.get('name') for e in r['measure_priv_log']]
        if MEASURE_EXPECT == 'started':
            self.assertNotIn(refusal, shown)
            self.assertEqual(len(sc['measure_services']), 1, sc['measure_services'])   # the real service ran
            self.assertEqual(names, [MEASURE])
        else:
            self.assertIn(refusal, shown)                                    # the model saw the client's refusal
            self.assertEqual((sc['measure_services'], r['measure_priv_log']), ([], []))
        self.assertIsNone(r['privileged']['measure_priv_standin'])                # wired: P12's client on the backend
        log = self.out('runlog_measure.jsonl')
        with mock.patch.multiple(PINS, **STANDIN_PINS):
            w = RR.RecordWriter(self.out('measure'), cfg, mode='r3a', run_log=log)
            rec, why = w.add(plant(with_p25_final(r)), spec, TASK, final_front=front_of(r))
            self.assertIsNone(why)
            self.check_written(rec, w.run_dir, log)
        for e in r['measure_priv_log']:                                          # the privileged entries stay local
            self.assertNotIn(json.dumps(e.get('log'), sort_keys=True), written_text(w.run_dir, log))
        self.assertEqual(self.leftovers(), [])
        print('\nHEAVY_MEASURE', json.dumps({'expect': MEASURE_EXPECT, 'measure': MEASURE,
                                             'measure_services': sc['measure_services'],
                                             'priv_entries': names, 'refused_not_built': refusal in shown,
                                             'episode': self.seen('r3a', r)}, default=str), flush=True)


if __name__ == '__main__':
    try:
        unittest.main(verbosity=2)
    finally:
        T.cleanup()
