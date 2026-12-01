"""Tests for runner/keep_reader.py with runner/keep_time.py (L1a, 16-17 Nov 2026; split out of keep_reader_test.py in
patch 4, v2 review NIT 7, so each module runs well inside one slot3 hold): keep time through the judge reader on the
fake judge box (L1c's own fixtures, keep_time_test.KeepCase and FakeScreen), and open_keep's stop record on restart.
The fixtures (Judge, wait_collect), the temp HOME and the isolation check are keep_reader_test.py's, loaded by path
(its own test classes are not collected here).

  TMPDIR=<scratch dir> PYTHONDONTWRITEBYTECODE=1 <the lfm3-probe venv python> -I -B runner/tests/keep_reader_keep_test.py
"""
import importlib.util
import json
import os
import shutil
import signal
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KRT = _load('l1a_keep_reader_test_fixtures', os.path.join(HERE, 'keep_reader_test.py'))
KR, BR, ST, BRT, KTT, HAVE_KT = KRT.KR, KRT.BR, KRT.ST, KRT.BRT, KRT.KTT, KRT.HAVE_KT
Judge, wait_collect, now_utc = KRT.Judge, KRT.wait_collect, KRT.now_utc
setUpModule, tearDownModule = KRT.setUpModule, KRT.tearDownModule


@unittest.skipUnless(HAVE_KT, 'runner/keep_time.py (L1c) is not in this tree')
@unittest.skipIf(KRT.LFM3_WHY is not None, KRT.LFM3_WHY or '')        # keep_time_test.py's fixtures need it
@KRT.needs_judge_code
@(KTT.needs_screen if KTT else (lambda c: c))
class TestWithKeepTime(KTT.KeepCase if KTT else unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.J = Judge(self, os.path.join(self.tmp, 'judge'), self.RUN_ID)
        self.reader = self.J.reader

    def test_a_read_through_the_judge_box(self):
        kr = self.open(clock=now_utc)
        for i in range(3):
            self.assertEqual(self.offer(kr, i), 'queued')
        kr.dispatch()
        self.assertEqual(wait_collect(self, kr), 'done')
        time.sleep(1.1)
        res = kr.run_pass()
        self.assertEqual(res['admitted'], [0, 1, 2], res)
        ev = [e['ev'] for e in self.journal()]
        self.assertEqual(ev[-1], 'pass_closed')
        self.J.teardown()

    def test_a_lost_read_is_relaunched(self):
        self.reader.judge_cmd = self.J.cmd + f' --fail-once {os.path.join(self.tmp, "failed_once")}'
        kr = self.open(clock=now_utc)
        for i in range(2):
            self.offer(kr, i)
        rid = kr.dispatch()
        self.assertEqual(wait_collect(self, kr), 'lost')
        self.assertEqual(kr.relaunch(), rid)
        self.assertEqual(wait_collect(self, kr), 'done')
        time.sleep(1.1)
        self.assertEqual(kr.run_pass()['admitted'], [0, 1])
        names = [e['name'] for e in self.J.rnd.events if e['ev'] == 'staged']
        self.assertEqual(names[-2:], [f'keep-{rid}-a1', f'keep-{rid}-a2'])
        outs = [e['out'] for e in self.reader._events(self.RUN_ID) if e['ev'] == 'launch_begin']
        self.assertEqual([o.split('/')[-2:] for o in outs], [['a1', f'{rid}.json'], ['a2', f'{rid}.json']])
        self.J.teardown()

    def test_a_read_moves_to_a_new_judge_box(self):
        self.reader.judge_cmd = self.J.cmd.replace('--seconds 1.2', '--seconds 30')
        kr = self.open(clock=now_utc)
        for i in range(2):
            self.offer(kr, i)
        rid = kr.dispatch()
        pid = [e for e in self.reader._events(self.RUN_ID) if e['ev'] == 'launched'][0]['pid']
        self.J.teardown()                                                   # the first box is gone, and with it
        os.killpg(pid, signal.SIGKILL)                                      # every process of the attempt
        self.assertEqual(wait_collect(self, kr), 'lost')
        shutil.rmtree(self.J.B.w)                                           # the next box is a new box
        self.reader.judge_cmd = self.J.cmd
        r2 = self.J.new_round()
        self.reader.rebind(r2)
        self.assertEqual(kr.relaunch(), rid)
        self.assertEqual(wait_collect(self, kr), 'done')
        time.sleep(1.1)
        res = kr.run_pass()
        self.assertEqual(res['admitted'], [0, 1], (res, self.journal()[-3:]))
        self.J.teardown(r2)


@unittest.skipUnless(HAVE_KT, 'runner/keep_time.py (L1c) is not in this tree')
@unittest.skipIf(KRT.LFM3_WHY is not None, KRT.LFM3_WHY or '')        # keep_time_test.py's fixtures need it
class TestStopRecordOnRestart(KTT.FakeScreen if KTT else unittest.TestCase):
    """The coordinator's MUST (L1c v3): after any KeepRun open, a stop line without stop_recorded gets
    record_stop(); a crash between the stop line and stop_recorded, then a restart, gives exactly one
    stops/<run_id>.json with identical bytes."""

    def setUp(self):
        super().setUp()
        self.d = os.path.join(self.tmp, 'D')
        os.makedirs(self.d)
        self.store = ST.StopStore(os.path.join(self.tmp, 'stops'), os.path.join(self.d, 'stops'), self.d)

    def args(self):
        return dict(state_root=self.state_root, data_root=self.data_root, library=self.LIBRARY,
                    generator_pin=KTT.GEN_PIN, ledger_path=self.ledger, run_log=self.run_log, pins=self.pins,
                    reader=self.reader, counter=KTT.O.C13Counter(), gate=self.gate, clock=self.clock)

    def restart(self):
        kr = KR.open_keep(self.RUN_ID, self.MODE, kt=KTT.KT, stops=self.store, **self.args())
        self.addCleanup(kr.close)
        return kr

    def crash_then_restart(self, write_first):
        self.say({'stops': [{'kind': 'keep_window', 'run': self.RUN_ID, 'k_star': 2}],
                  'outcome': {'2': 'not_kept_run_stopped'}})
        calls = []

        def hook(run_id, rec):
            calls.append(dict(rec))
            if write_first:
                self.store.write(run_id, rec)
            raise KTT.Crash('the laptop went down before stop_recorded')
        kr = self.open(stop_hook=hook)
        with self.assertRaises(KTT.Crash):
            self.cycle(kr, [0, 1, 2])
        kr.close()
        ev = [e['ev'] for e in self.journal()]
        self.assertIn('stop', ev)
        self.assertNotIn('stop_recorded', ev)
        self.assertEqual(len(calls), 1)
        self.assertEqual(os.listdir(self.store.home) if os.path.isdir(self.store.home) else [],
                         [f'{self.RUN_ID}.json'] if write_first else [])
        other = ST.StopStore(os.path.join(self.tmp, 'other_stops'), mirror=False)  # a store with another record
        other.write(self.RUN_ID, dict(calls[0], k_star=99))
        with self.assertRaises(ST.StopConflict):
            KR.open_keep(self.RUN_ID, self.MODE, kt=KTT.KT, stops=other, **self.args())
        try:
            kr = self.restart()                                              # open_keep released the run's lock
        except KTT.KT.KeepError as e:
            self.fail(f'open_keep left the run open after its stop step raised: {e}')
        files = sorted(os.listdir(self.store.home))
        self.assertEqual(files, [f'{self.RUN_ID}.json'])
        want = ST.canonical(self.RUN_ID, calls[0])
        for p in (self.store.path(self.RUN_ID), self.store.mirror_path(self.RUN_ID)):
            with open(p, 'rb') as f:
                self.assertEqual(f.read(), want)
        ev = [e['ev'] for e in self.journal()]
        self.assertEqual((ev[-1], ev.count('stop_recorded')), ('stop_recorded', 1))
        kr.close()
        st = os.stat(self.store.path(self.RUN_ID))
        kr = self.restart()                                                  # a later restart writes nothing
        self.assertEqual(os.stat(self.store.path(self.RUN_ID)).st_mtime_ns, st.st_mtime_ns)
        self.assertEqual([e['ev'] for e in self.journal()].count('stop_recorded'), 1)
        with self.assertRaises(ST.StopRecorded):
            self.store.refuse_if_stopped(self.RUN_ID)

    def test_crash_after_the_record_was_written(self):
        self.crash_then_restart(write_first=True)

    def test_crash_before_the_record_was_written(self):
        self.crash_then_restart(write_first=False)

    def test_open_keep_sets_the_hook_itself(self):
        with self.assertRaises(KR.ReaderError):
            KR.open_keep(self.RUN_ID, self.MODE, kt=KTT.KT, stops=self.store, stop_hook=print, **self.args())
        try:
            self.restart().close()                                           # nothing was left open
        except KTT.KT.KeepError as e:
            self.fail(f'open_keep left the run open: {e}')

    def test_a_record_written_while_d_was_down_reaches_d_at_the_next_open(self):
        """Review SHOULD 6: open_keep writes a stop record's missing D: mirror (mirror_missing), and a mirror with
        other bytes refuses the open (and closes the run)."""
        self.say({'stops': [{'kind': 'keep_window', 'run': self.RUN_ID, 'k_star': 2}],
                  'outcome': {'2': 'not_kept_run_stopped'}})
        off = self.d + '.off'
        os.rename(self.d, off)                                               # D: down
        kr = self.restart()
        self.assertEqual(self.cycle(kr, [0, 1, 2])['admitted'], [0, 1])
        kr.close()
        self.assertIn('stop_recorded', [e['ev'] for e in self.journal()])
        self.assertTrue(os.path.isfile(self.store.path(self.RUN_ID)))
        os.rename(off, self.d)                                               # D: back
        m = self.store.mirror_path(self.RUN_ID)
        self.assertFalse(os.path.lexists(m))
        kr = self.restart()
        kr.close()
        self.assertTrue(os.path.isfile(m), 'open_keep did not write the missing D: mirror')
        with open(self.store.path(self.RUN_ID), 'rb') as a, open(m, 'rb') as b:
            self.assertEqual(a.read(), b.read())
        os.remove(m)
        BRT.write(m, 'another record\n')
        with self.assertRaises(ST.StopConflict):
            KR.open_keep(self.RUN_ID, self.MODE, kt=KTT.KT, stops=self.store, **self.args())
        try:                                                                 # the lock was released
            KR.open_keep(self.RUN_ID, self.MODE, kt=KTT.KT, stops=ST.StopStore(os.path.join(self.tmp, 'stops'),
                                                                                 mirror=False), **self.args()).close()
        except KTT.KT.KeepError as e:
            self.fail(f'open_keep left the run open after a mirror conflict: {e}')

    def test_open_keep_on_a_run_without_a_stop_writes_nothing(self):
        self.say({})
        kr = self.restart()
        self.cycle(kr, [0, 1])
        self.assertFalse(os.path.isdir(self.store.home) and os.listdir(self.store.home))


if __name__ == '__main__':
    unittest.main()
