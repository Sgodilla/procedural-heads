"""P-test split tests (A-4 triage; the coordinator's ruling) for photoreal/split_guard.py: the pt split (seeds
20,000,000 + k with k below PT_MAX = 100,000; canonical ids only, one per seed), the p_test kind (purpose test, any
number of runs, never claimed; no use_n and no spares, so a held-back face is not replaced; pt ids only, and pt ids only
there), the index caps that keep every split's seed range disjoint (battery and gen below 1,000,000, trn and dev below
500,000, pt below 100,000), and validate()'s refusal of any seed overlap between splits. The fixture blocks are test
data, not ledger entries; the P-test ledger entry is the coordinator's.

Isolation, as in test_split_guard_blocks.py. Before split_guard is imported, CHARGEN_LEDGER names a path in an empty
temp dir, and split_guard.LEDGER is set to that path right after the import. setUp makes a new temp dir (under TMPDIR),
writes the fixture ledger there, points CHARGEN_LEDGER and split_guard.LEDGER at it and asserts that both lie inside
that dir. Every file split_guard opens during a test goes through a guard that refuses a path outside the test's temp
dir before it is opened (AssertionError); the attempts are checked again after the test. split_guard writes no file
but the ledger it is given (claims and refusals are entries of that ledger). The real ledger (block_ledger.json next to
split_guard.py) is only hashed: its sha256 must be unchanged after every test. mh_trial/scale/identity_spec.py is read
as text (ast), never imported. A test that patches SEED0 or INDEX_MAX restores them, and every setUp asserts they hold
the values seen at import. The tests are independent: any order, any subset, one per process. A call that should be
accepted goes through ok() and one that should be refused through refused(), so an unexpected exception fails the test
as "UNEXPECTED <type>" rather than erroring.

  TMPDIR=<scratch dir> python3 -I -B photoreal/test_split_guard_pt.py [-v] [TestClass[.test_name] ...]
"""
import ast
import contextlib
import copy
import hashlib
import io
import itertools
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REAL_LEDGER = os.path.join(HERE, 'block_ledger.json')
IDENTITY_SPEC = os.path.join(ROOT, 'mh_trial', 'scale', 'identity_spec.py')


def _sha(path):
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


REAL_SHA = _sha(REAL_LEDGER)
_BASE = tempfile.mkdtemp(prefix='pt_sg_')
os.environ['CHARGEN_LEDGER'] = os.path.join(_BASE, 'no_ledger_here', 'block_ledger.json')   # before the import
sys.path.insert(0, HERE)
import split_guard as sg  # noqa: E402

sg.LEDGER = os.environ['CHARGEN_LEDGER']     # also when another module imported split_guard first (discovery)
assert os.path.dirname(os.path.abspath(sg.__file__)) == HERE, f'imported {sg.__file__}, not the guard next to the test'
_SEED0, _INDEX_MAX = dict(sg.SEED0), dict(sg.INDEX_MAX)     # as imported: setUp asserts no test leaked a patch

# The ruled values, written out here rather than read from split_guard.
RULED_SEED0 = {'battery': 7_000_000, 'gen': 8_000_000, 'trn': 9_000_000, 'dev': 9_500_000, 'pt': 20_000_000}
RULED_CAP = {'battery': 1_000_000, 'gen': 1_000_000, 'trn': 500_000, 'dev': 500_000, 'pt': 100_000}
RULED_RANGE = {'battery': (7_000_000, 7_999_999), 'gen': (8_000_000, 8_999_999), 'trn': (9_000_000, 9_499_999),
               'dev': (9_500_000, 9_999_999), 'pt': (20_000_000, 20_099_999)}
PURPOSES = ('train', 'dev', 'test', 'release', 'r_run')


def setUpModule():
    os.makedirs(_BASE, exist_ok=True)                    # again, when one process runs the module twice


def tearDownModule():
    shutil.rmtree(_BASE, ignore_errors=True)


def _under(path, d):
    """path lies strictly inside d (lexically, after realpath by the callers that need it)."""
    path, d = os.path.normpath(os.path.abspath(path)), os.path.normpath(os.path.abspath(d))
    return os.path.commonpath([path, d]) == d and path != d


def blk(name, kind, note='P-test fixture, not a ledger entry', **kw):
    """A block entry. Split, lo and hi are read from the name here, not by split_guard, so a broken parse_id fails the
    tests that use it rather than this module's import."""
    m = re.fullmatch(r'([a-z]+?)([0-9]+)-([a-z]+?)([0-9]+)', name)
    assert m and m.group(1) == m.group(3), name
    return dict(block=name, split=m.group(1), lo=int(m.group(2)), hi=int(m.group(4)), kind=kind, note=note, **kw)


def pt_ids(ks):
    """Canonical pt ids written out here (three-digit zero padding), not by split_guard."""
    return [f'pt{k:03d}' for k in ks]


PT_1, PT_2 = 'pt000-pt999', 'pt1000-pt1999'
PT = [blk(PT_1, 'p_test', note='P-test faces, block 1 (fixture)'), blk(PT_2, 'p_test', note='P-test faces, block 2 (fixture)')]
# The G3 blocks (the real ledger's blocks as of 030b75b, no uses), as test data.
G3 = [
    blk('dev000-dev299', 'development'), blk('dev300-dev399', 'retired'),
    blk('dev400-dev499', 'tool_test', assigned_to='T1'), blk('dev500-dev599', 'tool_test', assigned_to='G11a'),
    blk('dev600-dev699', 'tool_test', assigned_to='G11b'), blk('dev700-dev799', 'tool_test'),
    blk('dev800-dev899', 'tool_test'), blk('dev900-dev999', 'tool_test'), blk('dev1000-dev1199', 'reserve'),
    blk('dev1200-dev2399', 'release', assigned_to='G17'), blk('dev2400-dev3599', 'release', assigned_to='G17'),
    blk('gen000-gen049', 'r_run_test'),
]


def identity_seeds():
    """The module-level SEED assignments of mh_trial/scale/identity_spec.py, read with ast (never imported)."""
    with open(IDENTITY_SPEC, encoding='utf-8') as f:
        tree = ast.parse(f.read(), IDENTITY_SPEC)
    return [n.value.value for n in tree.body
            if isinstance(n, ast.Assign) and [getattr(t, 'id', None) for t in n.targets] == ['SEED']
            and isinstance(n.value, ast.Constant)]


class PtCase(unittest.TestCase):
    BLOCKS = G3 + PT

    def setUp(self):
        self.assertEqual((sg.SEED0, sg.INDEX_MAX), (_SEED0, _INDEX_MAX), 'a patch of SEED0 or INDEX_MAX leaked')
        self.tmp = tempfile.mkdtemp(prefix='t_', dir=_BASE)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        saved = (os.environ.get('CHARGEN_LEDGER'), sg.LEDGER)
        self.addCleanup(self._restore, saved)
        self.addCleanup(self._real_ledger_unchanged)
        self.ledger = os.path.join(self.tmp, 'block_ledger.json')
        os.environ['CHARGEN_LEDGER'] = self.ledger
        sg.LEDGER = self.ledger
        for p in (os.environ['CHARGEN_LEDGER'], sg.LEDGER):
            self.assertTrue(_under(p, self.tmp), f'{p} is not under the test temp dir {self.tmp}')
            self.assertFalse(_under(p, HERE), f'{p} is inside {HERE}')
        self._guard_opens()
        self.write(self.BLOCKS)
        if REAL_SHA is not None:
            self.assertFalse(os.path.samefile(self.ledger, REAL_LEDGER), 'the temp ledger is the real ledger')

    def _guard_opens(self):
        """Every file split_guard opens must lie inside this test's temp dir. split_guard calls the builtin open, so a
        module global named open takes its place: a path outside is refused before it is opened, and every attempt is
        recorded (self.opened: those inside; self.outside: those refused) and checked again after the test."""
        self.assertNotIn('open', vars(sg), 'split_guard.open is already set (a guard left over, or an open of its own)')
        root = os.path.realpath(self.tmp)
        self.opened, self.outside, self.outside_expected = [], [], set()

        def guarded_open(file, *a, **kw):
            p = os.path.realpath(file)
            if not _under(p, root):
                self.outside.append(p)
                raise AssertionError(f'split_guard opened {file!r}, outside the test temp dir {root}')
            self.opened.append(p)
            return open(file, *a, **kw)
        sg.open = guarded_open
        self.addCleanup(self._opens_inside, root)

    def _opens_inside(self, root):
        vars(sg).pop('open', None)
        self.assertEqual([p for p in self.opened if not _under(p, root)], [])
        self.assertEqual([p for p in self.outside if p not in self.outside_expected], [],
                         'split_guard tried to open files outside the test temp dir')

    def _restore(self, saved):
        os.environ['CHARGEN_LEDGER'], sg.LEDGER = saved

    def _real_ledger_unchanged(self):
        self.assertEqual(_sha(REAL_LEDGER), REAL_SHA, f'{REAL_LEDGER} changed during {self.id()}')

    def write(self, blocks, exclusions=(), uses=()):
        self.put({'version': 1, 'about': 'P-test test ledger', 'blocks': copy.deepcopy(list(blocks)),
                  'uses': list(uses), 'exclusions': list(exclusions)})

    def put(self, led):
        """Write a whole ledger dict to the temp ledger (a stand-in for the coordinator's or a hand edit)."""
        self.assertTrue(_under(self.ledger, self.tmp))
        with open(self.ledger, 'w') as f:
            json.dump(led, f, indent=1)

    def raw(self):
        with open(self.ledger) as f:
            return json.load(f)

    def patch(self, table, key, value):
        """Set table[key] (split_guard's SEED0 or INDEX_MAX) for this test only."""
        old = table[key]
        table[key] = value
        self.addCleanup(table.__setitem__, key, old)

    def ok(self, fn, *a, **kw):
        """fn's result. Any exception fails the test: refusing a valid use is a failed check, not an error."""
        try:
            return fn(*a, **kw)
        except Exception as e:  # noqa: BLE001
            self.fail(f'UNEXPECTED {type(e).__name__} from {getattr(fn, "__name__", fn)}{a!r:.200}: {str(e):.500}')

    def refused(self, fn, *a, **kw):
        """The SplitGuardError message; the test fails when fn does not refuse, or raises anything else."""
        try:
            fn(*a, **kw)
        except sg.SplitGuardError as e:
            return str(e)
        except Exception as e:  # noqa: BLE001
            self.fail(f'UNEXPECTED {type(e).__name__} from {getattr(fn, "__name__", fn)}{a!r:.200} where a '
                      f'SplitGuardError was due: {str(e):.500}')
        self.fail(f'{getattr(fn, "__name__", fn)}{a!r:.200} was not refused')

    def unchanged(self, fn, *a, **kw):
        """fn refuses (SplitGuardError) and the ledger file is byte for byte as before."""
        before = _sha(self.ledger)
        msg = self.refused(fn, *a, **kw)
        self.assertEqual(_sha(self.ledger), before, 'a refused call wrote the ledger')
        return msg

    def same_list(self, got, want):
        """got == list(want), as assertEqual checks it, failing fast: assertEqual's diff of two long lists that differ
        throughout (difflib over 100,000 lines) runs for hours, so a mismatch reports the type, the lengths and the
        first difference instead."""
        want = list(want)
        if got != want:
            g = list(got) if isinstance(got, (list, tuple)) else [got]
            i = next((i for i, (a, b) in enumerate(zip(g, want)) if a != b), min(len(g), len(want)))
            self.fail(f'{type(got).__name__} of {len(g):,} items where a list of {len(want):,} was due; first '
                      f'difference at [{i:,}]: {g[i:i + 3]!r:.300} where {want[i:i + 3]!r:.300} was due')

    def others_work(self):
        """F4: blocks other than the faulty one keep working."""
        self.assertEqual(self.ok(sg.check_use, 'dev042', 'dev')['block'], 'dev000-dev299')
        self.assertEqual(self.ok(sg.check_use, 'gen010', 'r_run')['block'], 'gen000-gen049')
        self.assertEqual(self.ok(sg.check_use, 'pt1005', 'test')['block'], PT_2)


class TestIsolation(PtCase):
    def test_every_path_is_the_temp_ledger(self):
        self.assertEqual((sg.LEDGER, os.environ['CHARGEN_LEDGER']), (self.ledger, self.ledger))
        self.assertFalse(os.path.exists(os.path.join(_BASE, 'no_ledger_here')))
        self.assertEqual(vars(sg)['open'].__name__, 'guarded_open')
        self.assertEqual(self.ok(sg.check_use, 'pt005', 'test')['block'], PT_1)          # reads the temp ledger
        self.assertIsNone(self.ok(sg.refuse, 'pt006', 'adult_screen', 'isolation test'))   # and writes it
        self.assertEqual(set(self.opened), {os.path.realpath(self.ledger)})               # and opens nothing else
        self.assertEqual(len(self.opened), 2)
        self.assertEqual([e['pid'] for e in self.raw()['exclusions']], ['pt006'])

    def test_the_guard_refuses_a_path_outside(self):
        """A ledger outside the test's temp dir (beside it, in the module's temp base) is refused before it is opened,
        for reading and for writing, and stays as it was."""
        outside = os.path.join(_BASE, f'outside_{os.path.basename(self.tmp)}.json')
        with open(outside, 'w') as f:
            json.dump(self.raw(), f)
        self.addCleanup(os.remove, outside)
        self.outside_expected.add(os.path.realpath(outside))
        before = _sha(outside)
        for fn, args in ((sg.check_use, ('pt005', 'test')), (sg.admitted, (PT_1,)),
                         (sg.refuse, ('pt005', 'adult_screen', 'x')), (sg.claim, ('dev400-dev499', 'T1:v1', 'T1'))):
            with self.subTest(fn=fn.__name__):
                with self.assertRaisesRegex(AssertionError, 'outside the test temp dir'):
                    fn(*args, ledger_path=outside)
        self.assertEqual(_sha(outside), before)
        self.assertEqual(self.outside, [os.path.realpath(outside)] * 4)
        self.assertEqual(self.opened, [])


class TestPtIds(PtCase):
    def test_round_trip_every_pt_index(self):
        """Each index below 100,000 has exactly one id, format_id's, which parses back to the index and maps to seed
        20,000,000 + k: one string per seed (the key of the face's random stream)."""
        ks = range(100_000)
        got = self.ok(lambda: [sg.format_id('pt', k) for k in ks])
        self.same_list(got, pt_ids(ks))
        self.assertEqual(len(set(got)), len(ks))
        self.same_list(self.ok(lambda: [sg.parse_id(p) for p in got]), [('pt', k) for k in ks])
        seeds = self.ok(lambda: [sg.seed_of(*sg.parse_id(p)) for p in got])
        self.same_list(seeds, range(20_000_000, 20_100_000))
        for k in (0, 7, 999, 1000, 1999, 10_000, 99_999):
            self.assertEqual(self.ok(sg.check_seed, f'pt{k:03d}', 20_000_000 + k), 20_000_000 + k)
        self.refused(sg.check_seed, 'pt007', 20_000_008)

    def test_only_the_canonical_form(self):
        """Missing or extra zero padding, other digits, case, signs and spaces: refused, at parse_id and at every entry
        point that takes an id, even where the canonical id is in a p_test block."""
        bad = []
        for k in (0, 7, 42, 999, 1000, 1999, 9999, 10_000, 99_999):
            canon = f'{k:03d}'
            bad += [f'pt{k}', f'pt0{canon}', f'pt00{canon}', f'pt{k:06d}', f'pt{k:07d}']
            for zero in ('٠', '۰', '०', '０'):                  # other decimal digit sets
                bad.append('pt' + ''.join(chr(ord(zero) + int(c)) for c in canon))
        bad = sorted({b for b in bad if b not in pt_ids([0, 7, 42, 999, 1000, 1999, 9999, 10_000, 99_999])})
        self.assertIn('pt7', bad)
        self.assertIn('pt0007', bad)
        self.assertIn('pt01000', bad)
        for pid in bad:
            with self.subTest(pid=pid):
                self.refused(sg.parse_id, pid)
        for pid in ('pt', 'pt007\n', ' pt007', 'pt 007', 'pt+07', 'pt-07', 'PT007', 'Pt007', 'pt_007', 'pt007.0',
                    'pt7e2', 'pt0x7', 'ptt007', 'p007', 't007'):
            with self.subTest(pid=pid):
                self.assertIn('unknown person id', self.refused(sg.parse_id, pid))
        for pid in ('pt7', 'pt0007', 'pt00042', 'pt01000'):
            with self.subTest(entry_points=pid):
                self.assertIn('canonical', self.refused(sg.check_use, pid, 'test'))
                self.refused(sg.check_seed, pid, 20_000_000 + int(pid[2:]))
                self.refused(sg.block_of, pid)
                self.unchanged(sg.refuse, pid, 'adult_screen', 'x')
                self.refused(sg.replacement, pid)
        self.assertEqual(self.ok(sg.check_use, 'pt007', 'test')['block'], PT_1)    # the canonical id is accepted

    def test_out_of_range(self):
        """pt indices stop at 99,999: higher ones have no id, no seed and no block; very long digit strings are refused
        as SplitGuardError too (int() alone would raise ValueError)."""
        for pid in ('pt100000', 'pt100001', 'pt999999', 'pt1000000', 'pt' + '9' * 5000, 'pt' + '0' * 5000,
                    'pt1' + '0' * 4999):
            with self.subTest(pid=pid[:12]):
                self.refused(sg.parse_id, pid)
                self.refused(sg.check_use, pid, 'test')
        self.assertEqual(self.ok(sg.parse_id, 'pt99999'), ('pt', 99_999))
        self.assertEqual(self.ok(sg.seed_of, 'pt', 99_999), 20_099_999)
        for k in (100_000, 100_001, 10 ** 9):
            with self.subTest(k=k):
                self.refused(sg.seed_of, 'pt', k)
        self.refused(sg.seed_of, 'pt', -1)

    def test_format_id_takes_only_a_pt_index(self):
        """format_id('pt', k) refuses what has no seed (k < 0 or k >= 100,000) and what is not an int (a bool, a float,
        a string), so every pt id it gives parses back to its own index."""
        self.assertEqual((sg.format_id('pt', 0), sg.format_id('pt', 7), sg.format_id('pt', 1000),
                          sg.format_id('pt', 99_999)), ('pt000', 'pt007', 'pt1000', 'pt99999'))
        for k in (-1, -100, 100_000, 100_001, 10 ** 9, True, False, 7.0, 7.5, '7', '007', None):
            with self.subTest(k=k):
                self.refused(sg.format_id, 'pt', k)

    def test_other_splits_as_before(self):
        """Not changed by the ruling, and pinned as found at 2182a43 (not endorsed): dev, trn, gen and battery ids
        still parse without or with extra zero padding, and in other decimal digit sets; parse_id caps none of their
        indices (seed_of does); format_id writes them as before."""
        for pid, want in (('dev42', ('dev', 42)), ('dev0042', ('dev', 42)), ('dev042', ('dev', 42)),
                          ('dev1200', ('dev', 1200)), ('dev01200', ('dev', 1200)), ('trn123', ('trn', 123)),
                          ('trn0000123', ('trn', 123)), ('trn000123', ('trn', 123)), ('gen7', ('gen', 7)),
                          ('gen0007', ('gen', 7)), ('battery5', ('battery', 5)), ('battery00005', ('battery', 5)),
                          ('dev٤٢', ('dev', 42)), ('dev500000', ('dev', 500_000)),
                          ('gen1000000', ('gen', 1_000_000)), ('battery1000000', ('battery', 1_000_000)),
                          ('trn500000', ('trn', 500_000))):
            with self.subTest(pid=pid):
                self.assertEqual(self.ok(sg.parse_id, pid), want)
        for split, k, want in (('dev', 42, 'dev042'), ('dev', 1200, 'dev1200'), ('trn', 123, 'trn000123'),
                               ('gen', 7, 'gen007'), ('battery', 5, 'battery005'), ('dev', 7.0, 'dev007'),
                               ('dev', True, 'dev001')):
            self.assertEqual(self.ok(sg.format_id, split, k), want)
        self.assertEqual(self.ok(sg.check_use, 'dev42', 'dev')['block'], 'dev000-dev299')


class TestSeedRanges(PtCase):
    """Ruling item 4 (a) and (c): the caps make the splits' seed ranges disjoint by construction."""

    def test_declared_ranges_are_pairwise_disjoint(self):
        self.assertEqual(sg.SEED0, RULED_SEED0)
        self.assertEqual(sg.INDEX_MAX, RULED_CAP)
        self.assertEqual((sg.PT_MAX, sg.TRN_MAX), (100_000, 500_000))
        rng = {s: (sg.SEED0[s], sg.SEED0[s] + sg.INDEX_MAX[s] - 1) for s in sg.SEED0}
        self.assertEqual(rng, RULED_RANGE)
        for a, b in itertools.combinations(sorted(rng), 2):
            (lo1, hi1), (lo2, hi2) = rng[a], rng[b]
            self.assertTrue(hi1 < lo2 or hi2 < lo1, f'the {a} and {b} seed ranges overlap')
        for s, (lo, hi) in sorted(rng.items()):                  # seed_of agrees at both ends and refuses past them
            with self.subTest(split=s):
                self.assertEqual(self.ok(sg.seed_of, s, 0), lo)
                self.assertEqual(self.ok(sg.seed_of, s, RULED_CAP[s] - 1), hi)
                self.refused(sg.seed_of, s, RULED_CAP[s])
                self.refused(sg.seed_of, s, -1)

    def test_the_library_seed_is_in_no_range(self):
        seeds = identity_seeds()
        self.assertEqual(len(seeds), 1, f'{IDENTITY_SPEC}: one module-level SEED = <int> expected, found {seeds}')
        seed = seeds[0]
        self.assertIs(type(seed), int)
        for s in sg.SEED0:
            lo, hi = sg.SEED0[s], sg.SEED0[s] + sg.INDEX_MAX[s] - 1
            self.assertFalse(lo <= seed <= hi, f'the library seed {seed:,} lies in the {s} seed range')
        self.assertLess(sg.SEED0['pt'] + sg.INDEX_MAX['pt'] - 1, seed)      # pt's range lies below it
        self.assertLess(RULED_RANGE['pt'][1], seed)

    def test_gen000_gen049_map_to_8000000_8000049(self):
        names = [f'gen{k:03d}' for k in range(50)]
        seeds = self.ok(lambda: [sg.seed_of(*sg.parse_id(p)) for p in names])
        self.assertEqual(seeds, list(range(8_000_000, 8_000_050)))
        for k, p in enumerate(names):
            self.assertEqual(self.ok(sg.check_seed, p, 8_000_000 + k), 8_000_000 + k)
        self.assertEqual(self.ok(sg.admitted, 'gen000-gen049'), names)

    def test_caps_at_the_edges(self):
        """Each split's last index is taken, by seed_of, check_use and validate; the next one is refused by all three.
        The reviewer's case: dev k = 10,500,000 (seed 20,000,000, pt000's) is refused outright."""
        edge = [blk('battery999990-battery999999', 'development'), blk('gen999990-gen999999', 'r_run_test'),
                blk('trn499990-trn499999', 'training'), blk('dev499990-dev499999', 'development'),
                blk('pt99990-pt99999', 'p_test')]
        self.write(G3 + PT + edge)
        for pid, purpose, block in (('battery999999', 'dev', edge[0]), ('gen999999', 'r_run', edge[1]),
                                    ('trn499999', 'train', edge[2]), ('dev499999', 'dev', edge[3]),
                                    ('pt99999', 'test', edge[4])):
            with self.subTest(pid=pid):
                self.assertEqual(self.ok(sg.check_use, pid, purpose)['block'], block['block'])
        for pid, purpose in (('battery1000000', 'dev'), ('gen1000000', 'r_run'), ('trn500000', 'train'),
                             ('dev500000', 'dev'), ('pt100000', 'test'), ('dev10500000', 'dev')):
            with self.subTest(pid=pid):
                self.refused(sg.check_use, pid, purpose)
        for split, k in (('battery', 1_000_000), ('gen', 1_000_000), ('trn', 500_000), ('dev', 500_000),
                         ('pt', 100_000), ('dev', 10_500_000)):
            with self.subTest(split=split, k=k):
                self.refused(sg.seed_of, split, k)
        over = [blk('battery999990-battery1000000', 'development'), blk('gen999990-gen1000000', 'r_run_test'),
                blk('trn499990-trn500000', 'training'), blk('dev499990-dev500000', 'development'),
                blk('pt99990-pt100000', 'p_test'), blk('dev10500000-dev10500999', 'development')]
        for b in over:
            with self.subTest(block=b['block']):
                self.write(G3 + PT + [b])
                self.assertIn('cap', self.refused(sg.check_use, 'dev042', 'dev'))     # structural: every use
                self.unchanged(sg.claim, 'dev400-dev499', 'T1:v1', 'T1')


class TestCrossSplitSeeds(PtCase):
    """Ruling item 4 (b): validate() refuses any seed overlap between blocks of different splits, whatever the caps say.
    The caps keep the ranges apart, so these tests move a cap or a seed base (restored after each test)."""

    def test_the_reviewers_case(self):
        """With dev's cap lifted (a hand edit of INDEX_MAX), dev10500000 has seed 20,000,000, pt000's: the two blocks
        are refused together, at every use, and each alone is taken."""
        self.patch(sg.INDEX_MAX, 'dev', 20_000_000)
        far = blk('dev10500000-dev10500999', 'development')
        self.write(G3 + [far])
        self.assertEqual(self.ok(sg.check_use, 'dev10500005', 'dev')['block'], far['block'])
        self.write(G3 + PT)
        self.assertEqual(self.ok(sg.check_use, 'pt005', 'test')['block'], PT_1)
        self.write(G3 + PT + [far])
        msg = self.refused(sg.check_use, 'dev042', 'dev')
        self.assertIn('overlap in seed space', msg)
        self.assertIn('20,000,000', msg)
        self.refused(sg.check_use, 'pt005', 'test')
        self.refused(sg.admitted, PT_2)
        self.unchanged(sg.refuse, 'pt005', 'adult_screen', 'x')
        self.unchanged(sg.claim, 'dev400-dev499', 'T1:v1', 'T1')

    def test_every_pair_of_splits(self):
        """For every two splits a and b: with b's seed base moved so that b's block starts on the last seed of a's (or
        ends on its first), validate() refuses; one seed further, it accepts."""
        first = {'battery': blk('battery000-battery009', 'development'), 'gen': blk('gen000-gen009', 'r_run_test'),
                 'trn': blk('trn000000-trn000009', 'training'), 'dev': blk('dev000-dev009', 'development'),
                 'pt': blk('pt000-pt009', 'p_test')}
        for a, b in itertools.permutations(sorted(first), 2):
            led = {'blocks': [copy.deepcopy(first[a]), copy.deepcopy(first[b])], 'uses': [], 'exclusions': []}
            old = sg.SEED0[b]
            self.addCleanup(sg.SEED0.__setitem__, b, old)
            try:
                for base, shared in ((sg.SEED0[a] + 9, True), (sg.SEED0[a] + 10, False), (sg.SEED0[a] - 9, True),
                                     (sg.SEED0[a] - 10, False)):
                    with self.subTest(a=a, b=b, base=base):
                        sg.SEED0[b] = base
                        if shared:
                            self.assertIn('overlap in seed space', self.refused(sg.validate, copy.deepcopy(led)))
                        else:
                            self.ok(sg.validate, copy.deepcopy(led))
            finally:
                sg.SEED0[b] = old

    def test_one_shared_seed_through_the_ledger(self):
        """dev499999 and pt000 share a seed when pt's base is 9,999,999: refused at every use; at 10,000,000 (adjacent,
        nothing shared) both blocks work."""
        blocks = [blk('dev499990-dev499999', 'development'), blk('pt000-pt009', 'p_test')]
        self.patch(sg.SEED0, 'pt', 9_999_999)
        self.write(blocks)
        self.assertIn('both hold seed 9,999,999', self.refused(sg.check_use, 'dev499995', 'dev'))
        self.refused(sg.check_use, 'pt005', 'test')
        sg.SEED0['pt'] = 10_000_000
        self.assertEqual(self.ok(sg.check_use, 'dev499995', 'dev')['block'], 'dev499990-dev499999')
        self.assertEqual(self.ok(sg.check_use, 'pt005', 'test')['block'], 'pt000-pt009')
        self.assertEqual(self.ok(sg.check_seed, 'pt005', 10_000_005), 10_000_005)


class TestPTestKind(PtCase):
    """Ruling item 3: purpose test; any number of runs (no single-use claim); no use_n and no spares (a held-back face
    is not replaced); only pt ids, and pt ids only in p_test blocks."""

    def test_the_f_and_m_ledger(self):
        """The synthetic P-test ledger, pt000-pt999 (U) and pt1000-pt1999 (Q) under p_test beside the G3 blocks,
        validates, lists every face and serves purpose test."""
        led = self.raw()
        self.assertEqual(self.ok(sg.validate, copy.deepcopy(led)), led)
        self.assertEqual(self.ok(sg._load, self.ledger), led)
        self.assertEqual([(b['block'], b['kind'], b['note']) for b in led['blocks'][-2:]],
                         [(PT_1, 'p_test', 'P-test faces, block 1 (fixture)'), (PT_2, 'p_test', 'P-test faces, block 2 (fixture)')])
        self.same_list(self.ok(sg.admitted, PT_1), pt_ids(range(1000)))
        self.same_list(self.ok(sg.admitted, PT_2), pt_ids(range(1000, 2000)))
        for pid, want in (('pt000', PT_1), ('pt500', PT_1), ('pt999', PT_1), ('pt1000', PT_2), ('pt1999', PT_2)):
            with self.subTest(pid=pid):
                self.assertEqual(self.ok(sg.check_use, pid, 'test')['block'], want)
                self.assertEqual(self.ok(sg.block_of, pid)['block'], want)
                self.assertEqual(self.ok(sg.check_seed, pid, 20_000_000 + int(pid[2:])), 20_000_000 + int(pid[2:]))
        self.assertIn('no ledger block', self.refused(sg.check_use, 'pt2000', 'test'))
        self.assertIsNone(self.ok(sg.block_of, 'pt2000'))
        self.others_work()
        self.assertEqual(self.raw(), led)                                    # uses wrote nothing

    def test_any_number_of_runs(self):
        """No claim and no run ID: any test, any run, as often as it likes; a use writes nothing."""
        before = _sha(self.ledger)
        for i in range(4):
            for test, run in ((None, None), (f'P-test pass {i}', None), ('another test', f'{i:012x}'), ('', '')):
                with self.subTest(i=i, test=test, run=run):
                    self.assertEqual(self.ok(sg.check_use, 'pt005', 'test', test, run=run)['block'], PT_1)
                    self.assertEqual(self.ok(sg.check_use, 'pt1999', 'test', test, run=run)['block'], PT_2)
            self.same_list(self.ok(sg.admitted, PT_1), pt_ids(range(1000)))
        self.assertEqual(_sha(self.ledger), before)
        self.assertEqual(self.raw()['uses'], [])

    def test_purpose_test_only(self):
        for purpose in ('train', 'dev', 'release', 'r_run'):
            with self.subTest(purpose=purpose):
                self.assertIn('purpose test only', self.refused(sg.check_use, 'pt005', purpose, 'X', run='r1'))
                self.refused(sg.check_use, 'pt1005', purpose)
        self.refused(sg.check_use, 'pt005', 'tests')                         # not a purpose at all

    def test_never_claimed(self):
        for name in (PT_1, PT_2):
            with self.subTest(block=name):
                self.assertIn('single-use', self.unchanged(sg.claim, name, 'P-test', 'A4'))
                self.assertIn('no claim', self.unchanged(sg.close, name, 'P-test', '0' * 12))
        self.assertEqual(self.raw()['uses'], [])
        self.assertEqual(self.ok(sg.check_use, 'pt005', 'test')['block'], PT_1)

    def test_a_recorded_claim_refuses_the_block(self):
        """A claim of a p_test block in the ledger (a hand edit; claim() never writes one) refuses that block's uses,
        and only that block's (F4)."""
        use = {'block': PT_1, 'test': 'P-test', 'milestone': 'A4', 'note': '', 'date': 'x',
               'run_sha256': sg._run_hash('r1'), 'closed': None, 'use_n': None, 'cell_keys': None}
        for u in (use, dict(use, closed='2026-11-15T00:00:00+00:00')):
            with self.subTest(closed=u['closed']):
                self.write(G3 + PT, uses=[u])
                self.assertIn('never claimed', self.refused(sg.check_use, 'pt005', 'test', 'P-test', run='r1'))
                self.assertIn('never claimed', self.refused(sg.check_use, 'pt005', 'test'))
                self.assertIn('never claimed', self.refused(sg.admitted, PT_1))
                self.unchanged(sg.refuse, 'pt005', 'adult_screen', 'x')
                self.others_work()

    def test_no_use_n(self):
        """use_n on a p_test block, even equal to its size, is refused at that block's uses; so are cell_keys (which
        need use_n) and on_refusal. The other blocks keep working (F4)."""
        for extra in ({'use_n': 1000}, {'use_n': 999}, {'use_n': 1}, {'use_n': 1000, 'cell_keys': ['light']}):
            with self.subTest(**extra):
                self.write(G3 + [blk(PT_1, 'p_test', **extra), PT[1]])
                self.assertIn('no use_n', self.refused(sg.check_use, 'pt005', 'test',
                                                       cells={'pt005': {'light': 'soft'}} if 'cell_keys' in extra else None))
                self.refused(sg.check_use, 'pt999', 'test')
                self.assertIn('no use_n', self.refused(sg.admitted, PT_1, cells=(lambda p: {'light': 'soft'})
                                                       if 'cell_keys' in extra else None))
                self.unchanged(sg.refuse, 'pt005', 'adult_screen', 'x')
                self.others_work()
        for on in ('retire', 'stop'):
            with self.subTest(on_refusal=on):
                self.write(G3 + [blk(PT_1, 'p_test', on_refusal=on), PT[1]])
                self.assertIn('on_refusal', self.refused(sg.check_use, 'pt005', 'test'))
                self.assertIn('on_refusal', self.refused(sg.admitted, PT_1))
                self.unchanged(sg.refuse, 'pt005', 'adult_screen', 'x')
                self.others_work()

    def test_no_spares_a_held_back_face_is_not_replaced(self):
        """refuse() records a held-back face and returns None: nobody takes its place (not the next face of its block,
        not pt1000 of the Q block), admitted() lists the other faces, check_use() refuses that face, and the block
        keeps working. Nothing in a p_test block is a spare."""
        self.assertIsNone(self.ok(sg.refuse, 'pt005', 'adult_screen', 'G14 screen run'))
        self.assertIsNone(self.ok(sg.refuse, 'pt999', 'face_overlap', 'G13a face table'))    # U's last face
        rec = [{k: e[k] for k in ('pid', 'block', 'reason', 'use_n', 'cell_keys', 'replacement')}
               for e in self.raw()['exclusions']]
        self.assertEqual(rec, [
            {'pid': 'pt005', 'block': PT_1, 'reason': 'adult_screen', 'use_n': None, 'cell_keys': None,
             'replacement': None},
            {'pid': 'pt999', 'block': PT_1, 'reason': 'face_overlap', 'use_n': None, 'cell_keys': None,
             'replacement': None}])
        self.assertTrue(all('replacement_cell' not in e and 'cell' not in e for e in self.raw()['exclusions']))
        self.same_list(self.ok(sg.admitted, PT_1), pt_ids(k for k in range(1000) if k not in (5, 999)))
        self.same_list(self.ok(sg.admitted, PT_2), pt_ids(range(1000, 2000)))
        for pid in ('pt005', 'pt999'):
            with self.subTest(pid=pid):
                self.assertIsNone(self.ok(sg.replacement, pid))
                self.assertIn('refused', self.refused(sg.check_use, pid, 'test'))
        self.assertEqual(self.ok(sg.check_use, 'pt006', 'test')['block'], PT_1)
        self.assertEqual(self.ok(sg.check_use, 'pt1000', 'test')['block'], PT_2)
        self.assertIn('already refused', self.unchanged(sg.refuse, 'pt005', 'adult_screen', 'again'))
        self.refused(sg.replacement, 'pt006')                                  # never refused
        self.refused(sg.check_use, 'pt005', 'test', cells={'pt005': {'light': 'soft'}})   # a p_test block has no cells
        self.others_work()

    def test_p_test_only_for_pt_ids(self):
        """A p_test block of another split is refused at its uses (only that block, F4)."""
        for name, pid, purpose in (('dev4000-dev4099', 'dev4005', 'test'), ('gen700-gen799', 'gen705', 'test'),
                                   ('battery000-battery099', 'battery005', 'test'),
                                   ('trn200000-trn200099', 'trn200005', 'train')):
            with self.subTest(block=name):
                self.write(G3 + PT + [blk(name, 'p_test')])
                self.refused(sg.check_use, pid, purpose)
                msg = self.refused(sg.admitted, name)
                if not name.startswith('trn'):
                    self.assertIn('holds only pt ids', self.refused(sg.check_use, pid, 'test'))
                    self.assertIn('holds only pt ids', msg)
                self.unchanged(sg.refuse, pid, 'adult_screen', 'x')
                self.unchanged(sg.claim, name, 'T', 'M')
                self.others_work()

    def test_pt_ids_only_in_p_test_blocks(self):
        """A pt block of any other kind is refused at its uses, for every purpose, also with a recorded claim and the
        claiming run's ID, so a P-test face can never be claimed for training or development (only that block, F4)."""
        for kind in ('development', 'retired', 'tool_test', 'release', 'r_run_once', 'r_run_test', 'training',
                     'reserve', 'validation'):
            with self.subTest(kind=kind):
                self.write(G3 + [blk(PT_1, kind), PT[1]])
                for purpose in PURPOSES:
                    self.refused(sg.check_use, 'pt005', purpose, 'T', run='r1')
                    self.refused(sg.check_use, 'pt005', purpose)
                self.refused(sg.admitted, PT_1)
                self.unchanged(sg.refuse, 'pt005', 'adult_screen', 'x')
                self.unchanged(sg.claim, PT_1, 'T', 'M')
                self.assertEqual(self.raw()['uses'], [])
                if kind in ('development', 'retired', 'r_run_test'):
                    want = {'development': 'dev', 'retired': 'dev', 'r_run_test': 'r_run'}[kind]
                    self.assertIn('only in p_test blocks', self.refused(sg.check_use, 'pt005', want))
                    self.assertIn('only in p_test blocks', self.refused(sg.admitted, PT_1))
                if kind in sg.SINGLE_USE:
                    self.assertIn('only in p_test blocks', self.unchanged(sg.claim, PT_1, 'T', 'M'))
                    use = {'block': PT_1, 'test': 'T', 'milestone': 'M', 'note': '', 'date': 'x',
                           'run_sha256': sg._run_hash('r1'), 'closed': None, 'use_n': None, 'cell_keys': None}
                    self.write(G3 + [blk(PT_1, kind), PT[1]], uses=[use])
                    self.assertIn('only in p_test blocks', self.refused(sg.check_use, 'pt005', sg.SINGLE_USE[kind],
                                                                        'T', run='r1'))
                self.others_work()

    def test_cli(self):
        """main() (in this process, so the open guard sees it): a P-test check prints OK; a claim is refused."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.ok(sg.main, ['--check', 'pt042', '--purpose', 'test'])
            self.ok(sg.main, ['--check', 'pt042', '--purpose', 'test', '--test', 'any', '--run', 'any'])
            self.ok(sg.main, ['--admitted', PT_2])
        lines = out.getvalue().splitlines()
        self.assertEqual([x.split() for x in lines[:2]], [['OK', 'pt042', 'test', PT_1]] * 2)
        self.same_list(json.loads(lines[2])['ids'], pt_ids(range(1000, 2000)))
        self.unchanged(sg.main, ['--claim', PT_1, '--test', 'P-test', '--milestone', 'A4'])
        self.refused(sg.main, ['--check', 'pt42', '--purpose', 'test'])
        self.refused(sg.main, ['--check', 'pt042'])                          # the default purpose is dev


if __name__ == '__main__':
    unittest.main()
