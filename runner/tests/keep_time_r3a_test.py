"""Tests for R3a keeping through runner/keep_time.py and the screen's r3a_submitted population (L1c, 16 Nov 2026; the
R3a keep-time amendment, PREREG_G14_amendment_2026-11-17_R3a_keep.md; the coordinator's N3 ruling, option A).

The real screen runs through its CLI, as keep_time runs it, on temporary fixture ledgers, with the fake judge of
runner/tests/fake_judge.py and the real C13 counter: keep_time_test.py's fixtures (KeepCase), loaded by path. The gate
is the real one: runner/r3a_gate.py's Gate(table, table pin, report, report pin).check bound to kind 'submitted'
(the kind is L1c's patch 3), loaded by path with its markers. No box, judge, render, model or network;
every test works under TMPDIR and the real ledger is only hashed. TMPDIR may be any folder: KeepCase replaces
keep_time's place checks with fixture checks (S1; see keep_time_test.py, which also says when to set
CHARGEN_LFM3_MODEL).

  [TMPDIR=<scratch dir>] PYTHONDONTWRITEBYTECODE=1 python -I -B runner/tests/keep_time_r3a_test.py [-v]
"""
import hashlib
import importlib.util
import json
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load('keep_time_test_fixtures', os.path.join(HERE, 'keep_time_test.py'))
KT, FJ = T.KT, T.FJ
# The real screen (removed from the pipeline; not in every copy): the keeping tests skip without it and the judge.
S = _load('screen_for_keep_time_r3a_test', KT.SCREEN_PATH) if os.path.isfile(KT.SCREEN_PATH) else None
G = _load('r3a_gate_for_keep_time_r3a_test', os.path.join(ROOT, 'runner', 'r3a_gate.py'))
M = G.M


def amendments():
    return [{'file': S.R3A_AMENDMENT, 'sha256': dict(S.AMENDMENTS)[S.R3A_AMENDMENT]},
            {'file': S.R3A_KEEP_AMENDMENT, 'sha256': dict(S.AMENDMENTS)[S.R3A_KEEP_AMENDMENT]}]


def tearDownModule():
    T.tearDownModule()


class R3aGate:
    """The real gate as keep_time takes it: gate(table, table pin, report, report pin) -> check(subject), here
    Gate(...).check(G.SUBMITTED, subject), recording its loads and calls as T.TestGate does."""

    def __init__(self):
        self.calls, self.loads = [], []

    def __call__(self, table_path, table_sha256, report_path, report_sha256):
        self.loads.append((table_path, table_sha256, report_path, report_sha256))
        g = G.Gate(table_path, table_sha256, report_path, report_sha256)

        def check(subject):
            self.calls.append((table_path, table_sha256, dict(subject)))
            return g.check(G.SUBMITTED, subject)
        return check


class TestR3aKeeping(T.KeepCase):
    MODE, RUN_ID, LIBRARY, TAG = 'r3a', T.R3A_RUN, T.R3A_LIB, T.R3A_TAG

    def setUp(self):
        super().setUp()
        self.gate = R3aGate()

    def rows(self, kr):
        path, sha = kr.latest_table()
        with open(path, 'rb') as f:
            data = f.read()
        self.assertEqual(hashlib.sha256(data).hexdigest(), sha)
        return {r['person_id']: r for r in map(json.loads, data.decode().splitlines())}

    @T.needs_screen
    @T.needs_judge
    def test_an_r3a_run_keeps_through_the_screen(self):
        kr = self.open()
        res = self.cycle(kr, [0, 1, 2, 3], fails=[2])
        self.assertEqual((res['rc'], res['go'], res['admitted'], res['hold']), (0, True, [0, 1, 3], None))
        rows = self.rows(kr)
        self.assertEqual(sorted(rows), [f'submitted:{T.R3A_RUN}:{n}' for n in range(4)])
        self.assertEqual({r['population'] for r in rows.values()}, {'r3a_submitted'})
        self.assertEqual({json.dumps(r['screen']['prereg_amendments']) for r in rows.values()},
                         {json.dumps(amendments())})
        self.assertEqual(rows[f'submitted:{T.R3A_RUN}:2']['action']['outcome'], 'dropped')
        self.assertEqual({c[2]['population'] for c in self.gate.calls}, {'r3a_submitted'})
        self.assertEqual([a['n'] for a in kr.admitted()], [0, 1, 3])
        c = kr.counts()['small/fam_a']
        self.assertEqual((c['dispatched'], c['admitted'], c['latest_dropped']), (4, 3, 1))

    @T.needs_screen
    @T.needs_judge
    def test_an_r3a_run_stops_at_k_star_and_writes_its_stop_record(self):
        kr = self.open()
        self.assertEqual(self.cycle(kr, [0, 1, 2], fails=[1], kind='full', family='full')['admitted'], [0, 2])
        self.clock.advance(60)
        res = self.cycle(kr, [3, 4, 5], fails=[4], kind='full', family='full')
        self.assertEqual((res['rc'], res['admitted'], kr.status()), (4, [3], 'stopped'))   # PASS below k* (section 5)
        self.assertEqual([a['n'] for a in kr.admitted()], [0, 2, 3])
        tp, tsha = kr.latest_table()
        rp = os.path.join(os.path.dirname(tp), 'report.json')
        with open(rp, 'rb') as f:
            rsha = hashlib.sha256(f.read()).hexdigest()
        g = G.Gate(tp, tsha, rp, rsha)                  # the real gate: this run's keep-window stop only, n < k*
        self.assertEqual(g.check(G.SUBMITTED, {'person_id': f'submitted:{T.R3A_RUN}:3',
                                               'image_sha256': [self.sha_of(3)]})['action']['outcome'], 'kept')
        for n, want in ((4, 'at or after k*'), (5, 'at or after k*')):
            with self.assertRaises(G.GateRefused) as cm:
                g.check(G.SUBMITTED, {'person_id': f'submitted:{T.R3A_RUN}:{n}', 'image_sha256': [self.sha_of(n)]})
            self.assertIn(want, str(cm.exception))
        self.assertEqual(len(self.gate.loads), 2)
        self.assertEqual([(r, s['k_star']) for r, s in self.stops], [(T.R3A_RUN, 4)])
        rows = self.rows(kr)
        self.assertEqual(rows[f'submitted:{T.R3A_RUN}:5']['action']['outcome'], 'not_kept_run_stopped')
        with open(os.path.join(self.data_root, T.R3A_RUN, 'passes', 'p0001', 'report.json')) as f:
            rep = json.load(f)
        self.assertEqual([(s['kind'], s['population'], s['k_star']) for s in rep['stops']],
                         [('keep_window', 'r3a_submitted', 4)])

    @T.needs_screen
    @T.needs_judge
    def test_an_r3a_run_is_held_when_the_gate_pins_another_amendment_2(self):
        self.addCleanup(setattr, G, 'KEEP_AMENDMENT_SHA256', G.KEEP_AMENDMENT_SHA256)
        G.KEEP_AMENDMENT_SHA256 = hashlib.sha256(b'another amendment 2').hexdigest()
        kr = self.open()
        res = self.cycle(kr, [0, 1])
        self.assertEqual((res['admitted'], res['hold']), ([], 'gate_refused'))
        self.assertIn('not from an R3a keep-time pass', kr.held['why'])

    def test_keep_time_and_the_markers_agree(self):
        self.assertEqual(KT.POPULATION['r3a'], M.SUBMITTED_POPULATION)
        self.assertEqual(KT.R3A_RUN_RE.pattern, M.RUN_ID_RE.pattern)
        self.assertEqual(KT.R3A_RUN, M.RUN)
        self.assertEqual(T.R3A_LIB, M.library())
        self.assertTrue(KT.names_r3a(M.LICENCE_TAG))                 # keep_time's licence rule takes the R3a tag
        self.assertTrue(KT.V21_PREFIX and M.library().startswith(KT.V21_PREFIX))


if __name__ == '__main__':
    unittest.main()
