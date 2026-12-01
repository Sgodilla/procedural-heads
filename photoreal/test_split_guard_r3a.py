"""R3a ledger-block tests (package R2d-a) for photoreal/split_guard.py and
photoreal/block_ledger.json: the four r3a kinds (r3a_trn, r3a_eval, r3a_test, r3a_dev), each single use and taking only
the purpose of its own name; the rules of an r3a block (dev ids only, use_n declared, no cell_keys, assigned to R3a);
the quarantine (every R2-R5 purpose refused on every R3a person, every r3a purpose refused on every other block, and
no reuse: one claim, by milestone R3a, closed when R3a reports); the six ruled blocks on the ledger next to
split_guard.py, which overlap no block in id or seed space; and the G22 deny-scan of
design/primitives/dataengine/exporter.py, which must catch every R3a id in a training view as it stands.

The ruled table (coordinator, 16 Nov 2026, 17:3x EST; Q1-Q4 at their defaults: dev ids, r3a_trn lists 180, two
r3a_test blocks, r3a_dev single use):
  r3a_trn   dev30000-dev30199  use_n 180  spares dev30180-dev30199
  r3a_eval  dev30200-dev30259  use_n 50   spares dev30250-dev30259
  r3a_test  dev30300-dev30329  use_n 25   spares dev30325-dev30329  (full tasks)
  r3a_test  dev30400-dev30509  use_n 100  spares dev30500-dev30509  (small tasks)
  r3a_dev   dev30600-dev30624  use_n 20   spares dev30620-dev30624
  r3a_dev   dev30625-dev30649  use_n 20   spares dev30645-dev30649  (the v2 dev block, 18 Nov: the presets amendment;
            dev30600-dev30624's use is fixed by its 9 G14 refusals of 18 Nov, ledger commit c059669)

Isolation, as in test_split_guard_pt.py. Before split_guard is imported, CHARGEN_LEDGER names a path in an empty temp
dir, and split_guard.LEDGER is set to that path right after the import. setUp makes a new temp dir (under TMPDIR),
writes the fixture ledger there, points CHARGEN_LEDGER and split_guard.LEDGER at it and asserts that both lie inside
that dir. Every file split_guard opens during a test goes through a guard that refuses a path outside the test's temp
dir before it is opened. The real ledger is read once at import (as JSON, never through split_guard) and hashed: its
sha256 must be unchanged after every test. exporter.py is loaded by path; it reads no file at import. The tests are
independent: any order, any subset, one per process. A call that should be accepted goes through ok() and one that
should be refused through refused(), so an unexpected exception fails the test as "UNEXPECTED <type>".

  TMPDIR=<scratch dir> python3 -I -B photoreal/test_split_guard_r3a.py [-v] [TestClass[.test_name] ...]
"""
import contextlib
import copy
import hashlib
import importlib.util
import io
import itertools
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REAL_LEDGER = os.path.join(HERE, 'block_ledger.json')
EXPORTER = os.path.join(ROOT, 'design', 'primitives', 'dataengine', 'exporter.py')


def _sha(path):
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


REAL_SHA = _sha(REAL_LEDGER)
REAL = None                                                 # the real ledger is not shipped; TestRealLedger needs it
if REAL_SHA is not None:
    with open(REAL_LEDGER) as _f:
        REAL = json.load(_f)                                # read only; the guard always works on a temp copy
_BASE = tempfile.mkdtemp(prefix='r3a_sg_')
os.environ['CHARGEN_LEDGER'] = os.path.join(_BASE, 'no_ledger_here', 'block_ledger.json')   # before the import
sys.path.insert(0, HERE)
import split_guard as sg  # noqa: E402
if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import needs_file  # noqa: E402

sg.LEDGER = os.environ['CHARGEN_LEDGER']     # also when another module imported split_guard first (discovery)
assert os.path.dirname(os.path.abspath(sg.__file__)) == HERE, f'imported {sg.__file__}, not the guard next to the test'

# The ruled values, written out here rather than read from split_guard or the ledger.
OLD_PURPOSES = ('train', 'dev', 'test', 'release', 'r_run')            # R2-R5 and every use before R3a
R3A = ('r3a_trn', 'r3a_eval', 'r3a_test', 'r3a_dev')
MILESTONE = 'R3a'
TRN, EVAL, FULL, SMALL, DEV = ('dev30000-dev30199', 'dev30200-dev30259', 'dev30300-dev30329', 'dev30400-dev30509',
                               'dev30600-dev30624')
DEV2 = 'dev30625-dev30649'                                  # the v2 dev block (the presets amendment)
RULED = {TRN: ('r3a_trn', 30000, 30199, 180), EVAL: ('r3a_eval', 30200, 30259, 50),
         FULL: ('r3a_test', 30300, 30329, 25), SMALL: ('r3a_test', 30400, 30509, 100),
         DEV: ('r3a_dev', 30600, 30624, 20), DEV2: ('r3a_dev', 30625, 30649, 20)}
# the 9 G14 adult-screen refusals of the 18 Nov dev read (ledger commit c059669): {pid number: replacement number};
# the first 5 take the 5 spares, the last 4 stop the block (no spare left)
G14_REFUSED = {30601: 30620, 30603: 30621, 30604: 30622, 30605: 30623, 30610: 30624, 30612: None, 30613: None,
               30614: None, 30618: None}
# the 5 G14 adult-screen refusals of the 18 Nov v2 reads (ledger commit 7e81abe): v2 dev 3, trn-near12 2, each taking
# the block's next spare
G14_REFUSED_DEV2 = {30625: 30645, 30626: 30646, 30643: 30647}
G14_REFUSED_TRN = {30006: 30180, 30175: 30181, 30001: 30182, 30012: 30183, 30018: 30184, 30021: 30185, 30027: 30186,
                   30029: 30187, 30030: 30188, 30031: 30189, 30032: 30190, 30043: 30191, 30047: 30192, 30054: 30193,
                   30062: 30194, 30071: 30195, 30087: 30196, 30089: 30197, 30094: 30198, 30103: 30199, 30104: None,
                   30108: None, 30117: None, 30121: None, 30124: None, 30128: None, 30129: None, 30137: None,
                   30147: None, 30157: None, 30158: None, 30168: None, 30171: None}
G14_REFUSED_FULL = {30302: 30325, 30306: 30326}
REFUSED = {DEV: G14_REFUSED, DEV2: G14_REFUSED_DEV2, TRN: G14_REFUSED_TRN, FULL: G14_REFUSED_FULL}
# amendment 18e (ledger commit 277eb08) and amendment 19a: DEV2, EVAL and SMALL take list_rule pass_only;
# TRN takes list_rule spares_then_pass_only
PASS_ONLY = {
    DEV2: {30645: None, 30646: None, 30647: None},
    EVAL: {30215: None, 30218: None, 30219: None, 30223: None, 30235: None, 30242: None, 30243: None, 30244: None,
           30247: None},
    SMALL: {30403: None, 30406: None, 30407: None, 30421: None, 30433: None, 30434: None, 30461: None, 30473: None,
            30476: None, 30477: None, 30479: None, 30482: None, 30489: None, 30492: None, 30498: None},
}
LIST_RULES = {DEV2: 'pass_only', EVAL: 'pass_only', SMALL: 'pass_only', TRN: 'spares_then_pass_only'}
SEED0 = {'battery': 7_000_000, 'gen': 8_000_000, 'trn': 9_000_000, 'dev': 9_500_000, 'pt': 20_000_000}
LIBRARY_SEED = 20_261_114                                  # mh_trial/scale/identity_spec.py SEED (pt test reads it)
PLANNED = ((3600, 4299), (5000, 6999))                     # FIT-D's requested dev blocks (PREREG_FITD_draft.md)
TEST, OTHER = 'R3a:v1', 'R2:v1'
DROP = object()                                            # a field left out of a hand-written entry


def did(k):
    """A dev id written out here (three-digit zero padding), not by split_guard."""
    return f'dev{k:03d}'


def blk(name, kind, note='R3a test fixture, not a ledger entry', **kw):
    first, last = name.split('-')
    split = first.rstrip('0123456789')
    return dict(block=name, split=split, lo=int(first[len(split):]), hi=int(last[len(split):]), kind=kind, note=note,
                **kw)


def r3a_blocks():
    return [blk(n, kind, use_n=use_n, assigned_to=MILESTONE) for n, (kind, lo, hi, use_n) in RULED.items()]


G3 = [
    blk('dev000-dev299', 'development'), blk('dev300-dev399', 'retired'),
    blk('dev400-dev499', 'tool_test', assigned_to='T1'), blk('dev500-dev599', 'tool_test', assigned_to='G11a'),
    blk('dev600-dev699', 'tool_test', assigned_to='G11b'), blk('dev700-dev799', 'tool_test'),
    blk('dev800-dev899', 'tool_test'), blk('dev900-dev999', 'tool_test'), blk('dev1000-dev1199', 'reserve'),
    blk('dev1200-dev2399', 'release', assigned_to='G17'), blk('dev2400-dev3599', 'release', assigned_to='G17'),
    blk('gen000-gen049', 'r_run_test'),
]
PT = [blk('pt000-pt999', 'p_test'), blk('pt1000-pt1999', 'p_test')]
# Plan v2's R2-R5 blocks, as test data (sizes are the test's own): every r3a purpose must be refused on them.
R2R5 = [blk('gen050-gen349', 'r_run_test', use_n=250), blk('gen350-gen449', 'r_run_once', use_n=50, assigned_to='R5'),
        blk('gen450-gen549', 'r_run_once', use_n=50), blk('trn000000-trn099999', 'training', use_n=2500),
        blk('trn100000-trn199999', 'training', use_n=1000), blk('dev3600-dev3999', 'tool_test', assigned_to='G7')]
# one person per non-r3a block, with the purpose it takes
OTHER_PEOPLE = {'dev000-dev299': ('dev042', 'dev'), 'dev300-dev399': ('dev350', 'dev'),
                'dev400-dev499': ('dev450', 'test'), 'dev1000-dev1199': ('dev1100', None),
                'dev1200-dev2399': ('dev1300', 'release'), 'gen000-gen049': ('gen007', 'r_run'),
                'pt000-pt999': ('pt005', 'test'), 'gen050-gen349': ('gen060', 'r_run'),
                'gen350-gen449': ('gen360', 'r_run'), 'trn000000-trn099999': ('trn000007', 'train'),
                'dev3600-dev3999': ('dev3700', 'test')}


def setUpModule():
    os.makedirs(_BASE, exist_ok=True)                    # again, when one process runs the module twice


def tearDownModule():
    shutil.rmtree(_BASE, ignore_errors=True)


def _under(path, d):
    path, d = os.path.normpath(os.path.abspath(path)), os.path.normpath(os.path.abspath(d))
    return os.path.commonpath([path, d]) == d and path != d


class R3aCase(unittest.TestCase):
    BLOCKS = G3 + PT + r3a_blocks()

    def setUp(self):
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
        """Every file split_guard opens must lie inside this test's temp dir (a module global open takes the builtin's
        place); a path outside is refused before it is opened and recorded, and the record is checked after the test."""
        self.assertNotIn('open', vars(sg), 'split_guard.open is already set (a guard left over, or an open of its own)')
        root, outside = os.path.realpath(self.tmp), []

        def guarded_open(file, *a, **kw):
            if not _under(os.path.realpath(file), root):
                outside.append(file)
                raise AssertionError(f'split_guard opened {file!r}, outside the test temp dir {root}')
            return open(file, *a, **kw)
        sg.open = guarded_open
        self.addCleanup(self._opens_inside, outside)

    def _opens_inside(self, outside):
        vars(sg).pop('open', None)
        self.assertEqual(outside, [], 'split_guard tried to open files outside the test temp dir')

    def _restore(self, saved):
        os.environ['CHARGEN_LEDGER'], sg.LEDGER = saved

    def _real_ledger_unchanged(self):
        self.assertEqual(_sha(REAL_LEDGER), REAL_SHA, f'{REAL_LEDGER} changed during {self.id()}')

    def write(self, blocks, exclusions=(), uses=()):
        self.put({'version': 1, 'about': 'R3a test ledger', 'blocks': copy.deepcopy(list(blocks)),
                  'uses': list(uses), 'exclusions': list(exclusions)})

    def put(self, led):
        self.assertTrue(_under(self.ledger, self.tmp))
        with open(self.ledger, 'w') as f:
            json.dump(led, f, indent=1)

    def raw(self):
        with open(self.ledger) as f:
            return json.load(f)

    def edit_block(self, name, **kw):
        """Hand-edit one block entry of the temp ledger; a value of None removes the field."""
        led = self.raw()
        b = next(x for x in led['blocks'] if x['block'] == name)
        for k, v in kw.items():
            if v is None:
                b.pop(k, None)
            else:
                b[k] = v
        self.put(led)

    def ok(self, fn, *a, **kw):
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
            self.fail(f'UNEXPECTED {type(e).__name__} (not SplitGuardError) from {getattr(fn, "__name__", fn)}'
                      f'{a!r:.200}: {str(e):.500}')
        self.fail(f'{getattr(fn, "__name__", fn)}{a!r:.200} was accepted; it must be refused')

    def unchanged(self, fn, *a, **kw):
        """fn refuses (SplitGuardError) and the ledger file is byte for byte as before."""
        before = _sha(self.ledger)
        msg = self.refused(fn, *a, **kw)
        self.assertEqual(_sha(self.ledger), before, 'a refused call wrote the ledger')
        return msg

    def claim_all(self, test=TEST):
        """Claim the five r3a blocks for test (milestone R3a): {block: run ID}."""
        return {n: self.ok(sg.claim, n, test, MILESTONE)['run'] for n in RULED}

    def others_work(self):
        """F4: people outside a block with a fault are not refused because of it."""
        self.assertEqual(self.ok(sg.check_use, 'dev042', 'dev')['block'], 'dev000-dev299')
        self.assertEqual(self.ok(sg.check_use, 'gen010', 'r_run')['block'], 'gen000-gen049')
        self.assertEqual(self.ok(sg.check_use, 'pt005', 'test')['block'], 'pt000-pt999')


def listed(name):
    kind, lo, hi, use_n = RULED[name]
    return [did(k) for k in range(lo, lo + use_n)]


def after_refusals(name):
    """The block's list after its REFUSED entries, written out here: refused ids out, their spares in, id order."""
    kind, lo, hi, use_n = RULED[name]
    refused = REFUSED[name]
    return [did(k) for k in sorted((set(range(lo, lo + use_n)) - set(refused))
                                   | {r for r in refused.values() if r is not None})]


def spares(name):
    kind, lo, hi, use_n = RULED[name]
    return [did(k) for k in range(lo + use_n, hi + 1)]


class TestTables(unittest.TestCase):
    """The constants: four r3a purposes beside the old five, each r3a kind single use with its own name as purpose,
    the old entries unchanged, and no r3a kind among FIXED_KINDS or OPEN_KINDS (screen.py copies _retires over them)."""

    def test_purposes_and_single_use(self):
        self.assertEqual(sg.PURPOSES, OLD_PURPOSES + R3A)
        self.assertEqual(sg.R3A_KINDS, R3A)
        self.assertEqual(sg.R3A_MILESTONE, MILESTONE)
        self.assertEqual(sg.SINGLE_USE, {'tool_test': 'test', 'release': 'release', 'r_run_once': 'r_run',
                                         'r3a_trn': 'r3a_trn', 'r3a_eval': 'r3a_eval', 'r3a_test': 'r3a_test',
                                         'r3a_dev': 'r3a_dev'})
        self.assertEqual(sg.FIXED_KINDS, ('r_run_test', 'r_run_once', 'tool_test', 'release'))
        self.assertEqual(sg.OPEN_KINDS, ('development', 'retired', 'training', 'p_test'))
        self.assertEqual(sg.SEED0, SEED0)                  # dev ids: no new split, no new seed range


@needs_file('photoreal/block_ledger.json', 'the person-block ledger (the real block list and its uses)')
class TestRealLedger(R3aCase):
    """The ledger next to split_guard.py (read once at import, worked on as a temp copy)."""

    def test_the_ruled_r3a_blocks(self):
        mine = [b for b in REAL['blocks'] if b.get('kind') in R3A or b.get('block') in RULED]
        self.assertEqual([b['block'] for b in mine], list(RULED))
        for b in mine:
            kind, lo, hi, use_n = RULED[b['block']]
            with self.subTest(block=b['block']):
                self.assertEqual({k: b[k] for k in ('split', 'lo', 'hi', 'kind', 'use_n', 'assigned_to')},
                                 {'split': 'dev', 'lo': lo, 'hi': hi, 'kind': kind, 'use_n': use_n,
                                  'assigned_to': MILESTONE})
                extra = ['list_rule'] if b['block'] in LIST_RULES else []
                self.assertEqual(sorted(b), sorted(['assigned_to', 'block', 'hi', 'kind', 'lo', 'note', 'split',
                                                    'use_n'] + extra))
                if extra:
                    self.assertEqual(b['list_rule'], LIST_RULES[b['block']])
                self.assertIn('R-2', b['note'])
                self.assertIn(f'purpose {kind} only', b['note'])
        mine_ex = [e for e in REAL.get('exclusions', []) if e.get('block') in RULED]
        self.assertEqual(sorted((e['block'], e['pid'], e['replacement'], e['reason'], e['use_n']) for e in mine_ex),
                         sorted((name, did(k), None if r is None else did(r), 'adult_screen', RULED[name][3])
                                for name, refused in list(REFUSED.items()) + list(PASS_ONLY.items())
                                for k, r in refused.items()))
        self.put(copy.deepcopy(REAL))
        self.assertIsNotNone(self.ok(sg._load, self.ledger))
        for name in RULED:
            with self.subTest(block=name):
                if name == DEV:                                     # 4 refusals without a spare stop the block
                    with self.assertRaises(sg.BlockStop) as cm:
                        sg.admitted(name)
                    self.assertIn('dev30612 (adult_screen) has no replacement', str(cm.exception))
                elif name in PASS_ONLY:                             # 18e / 19a: the listed ids that passed, no spares
                    kind, lo, hi, use_n = RULED[name]
                    bad = set(REFUSED.get(name, ())) | set(PASS_ONLY[name])
                    self.assertEqual(self.ok(sg.admitted, name),
                                     [did(k) for k in range(lo, lo + use_n) if k not in bad])
                    for k in sorted(set(REFUSED.get(name, ())) | set(REFUSED.get(name, {}).values())
                                    | set(PASS_ONLY[name])):
                        self.assertIsNone(self.ok(sg.replacement, did(k)))
                elif name in REFUSED:                               # each refused id's spare (or None after spares)
                    self.assertEqual(self.ok(sg.admitted, name), after_refusals(name))
                    for k, r in REFUSED[name].items():
                        self.assertEqual(self.ok(sg.replacement, did(k)), None if r is None else did(r))
                else:
                    self.assertEqual(self.ok(sg.admitted, name), listed(name))
                self.assertEqual(self.ok(sg.block_of, did(RULED[name][1]))['block'], name)

    def test_no_overlap_with_any_block(self):
        """Each r3a block against every other block of the real ledger: no shared id in its split, no shared seed
        (seeds from the ruled bases written out here), clear of the library seed and of FIT-D's requested dev blocks."""
        blocks = REAL['blocks']
        self.assertGreaterEqual(len(blocks), 19)
        for a in blocks:
            if a['block'] not in RULED:
                continue
            alo, ahi = SEED0[a['split']] + a['lo'], SEED0[a['split']] + a['hi']
            self.assertFalse(alo <= LIBRARY_SEED <= ahi)
            for lo, hi in PLANNED:
                self.assertTrue(a['hi'] < lo or hi < a['lo'], f'{a["block"]} meets the planned dev{lo}-dev{hi}')
            for b in blocks:
                if b is a:
                    continue
                with self.subTest(a=a['block'], b=b['block']):
                    if a['split'] == b['split']:
                        self.assertTrue(a['hi'] < b['lo'] or b['hi'] < a['lo'], 'ids overlap')
                    blo, bhi = SEED0[b['split']] + b['lo'], SEED0[b['split']] + b['hi']
                    self.assertTrue(ahi < blo or bhi < alo, 'seeds overlap')
        self.put(copy.deepcopy(REAL))
        self.ok(sg.validate, copy.deepcopy(REAL))
        for gap in (29999, 30260, 30299, 30330, 30399, 30510, 30599, 30650, 30999):
            with self.subTest(gap=gap):                          # ids between the r3a blocks are in no block
                self.assertIsNone(self.ok(sg.block_of, did(gap)))
                for purpose in OLD_PURPOSES + R3A:
                    self.assertIn('in no ledger block', self.refused(sg.check_use, did(gap), purpose, TEST, run='x'))

    def test_adding_the_blocks_changes_no_other_answer(self):
        """With and without the five r3a blocks, every old block answers each purpose alike (edges and a middle
        person), claimed and unclaimed."""
        base = copy.deepcopy(REAL)
        base['blocks'] = [b for b in base['blocks'] if b['block'] not in RULED]
        base['exclusions'] = [e for e in base['exclusions'] if e.get('block') not in RULED]   # c059669's 9 with them

        def answers():
            out = []
            for b in base['blocks']:
                for k in sorted({b['lo'], (b['lo'] + b['hi']) // 2, b['hi']}):
                    pid = f'{b["split"]}{k:06d}' if b['split'] == 'trn' else f'{b["split"]}{k:03d}'
                    for purpose in OLD_PURPOSES:
                        for kw in ({}, {'test': 'H1:v1', 'run': 'r'}):
                            try:
                                out.append(('ok', sg.check_use(pid, purpose, **kw)['block']))
                            except (sg.SplitGuardError, sg.BlockStop) as e:
                                out.append((type(e).__name__, str(e)))
            return out
        self.put(copy.deepcopy(base))
        want = self.ok(answers)
        self.put(copy.deepcopy(REAL))
        self.assertEqual(self.ok(answers), want)
        self.assertEqual({a[0] for a in want}, {'ok', 'SplitGuardError'})   # not vacuous


class TestPurposes(R3aCase):
    """R-2: an r3a block takes only the purpose of its kind's name; no other block takes an r3a purpose."""

    def test_each_block_serves_only_its_own_purpose(self):
        runs = self.claim_all()
        for name, (kind, lo, hi, use_n) in RULED.items():
            for pid in (did(lo), did(lo + use_n // 2), did(lo + use_n - 1)):
                with self.subTest(pid=pid):
                    self.assertEqual(self.ok(sg.check_use, pid, kind, TEST, run=runs[name])['block'], name)
                    self.assertEqual(self.ok(sg.check_use, pid, kind, TEST, run=runs[name], block=name)['block'],
                                     name)
                    for purpose in sg.PURPOSES:
                        if purpose != kind:
                            msg = self.refused(sg.check_use, pid, purpose, TEST, run=runs[name])
                            self.assertIn('single-use', msg)
                    self.refused(sg.check_use, pid, kind)                       # no test
                    self.refused(sg.check_use, pid, kind, TEST)                 # no run ID

    def test_every_r2_r5_use_of_every_r3a_person_is_refused(self):
        """Every id of every r3a block (listed and spares), each R2-R5 purpose, with and without the claiming test
        and run, with and without block=: refused. (split_guard has no modes; this is its R2-mode refusal.)"""
        runs = self.claim_all()
        n = 0
        for name, (kind, lo, hi, use_n) in RULED.items():
            for k in range(lo, hi + 1):
                for purpose in OLD_PURPOSES:
                    for kw in ({}, {'test': TEST, 'run': runs[name]}, {'test': TEST, 'run': runs[name], 'block': name}):
                        self.refused(sg.check_use, did(k), purpose, **kw)
                        n += 1
        self.assertEqual(n, 450 * 5 * 3)                             # 425 ids + the v2 dev block's 25

    def test_r3a_purposes_are_refused_on_every_other_block(self):
        """Every r3a purpose on a person of every other kind of block (G3, P-test, plan v2's R2-R5 blocks), also with a
        claim of that block and its run ID, and on a trn person outside every block."""
        self.write(G3 + PT + R2R5 + r3a_blocks())
        runs = {}
        for name, milestone in (('dev400-dev499', 'T1'), ('dev1200-dev2399', 'G17'), ('gen350-gen449', 'R5'),
                                ('dev3600-dev3999', 'G7')):
            runs[name] = self.ok(sg.claim, name, OTHER, milestone)['run']
        for name, (pid, own) in OTHER_PEOPLE.items():
            with self.subTest(block=name):
                if own is not None:
                    kw = {'test': OTHER, 'run': runs[name]} if name in runs else {}
                    self.assertEqual(self.ok(sg.check_use, pid, own, **kw)['block'], name)   # the block works
                for purpose in R3A:
                    self.refused(sg.check_use, pid, purpose)
                    self.refused(sg.check_use, pid, purpose, OTHER, run=runs.get(name, 'r'))
        for purpose in R3A:
            self.assertIn('trn people are for training', self.refused(sg.check_use, 'trn300000', purpose))

    def test_one_role_never_serves_another(self):
        """An R3a use with another r3a role's purpose is refused, also with that role's own claim (training on eval
        people, say); block= must name the person's own block."""
        runs = self.claim_all()
        for (a, (ka, loa, _, _)), (b, (kb, _, _, _)) in itertools.permutations(RULED.items(), 2):
            if ka == kb:
                continue
            with self.subTest(person_of=a, purpose_of=b):
                self.refused(sg.check_use, did(loa), kb, TEST, run=runs[a])
                self.refused(sg.check_use, did(loa), kb, TEST, run=runs[b])
        self.assertIn(f'not in {SMALL}', self.refused(sg.check_use, 'dev30300', 'r3a_test', TEST, run=runs[FULL],
                                                      block=SMALL))
        self.assertIn(f'not in {FULL}', self.refused(sg.check_use, 'dev30400', 'r3a_test', TEST, run=runs[SMALL],
                                                     block=FULL))


class TestSingleUse(R3aCase):
    """R-2: the r3a blocks are never reused: one claim, by milestone R3a; every use by that claim's run; none after
    close."""

    def test_unclaimed_blocks_are_refused(self):
        for name, (kind, lo, hi, use_n) in RULED.items():
            with self.subTest(block=name):
                self.assertIn('has not been claimed', self.refused(sg.check_use, did(lo), kind, TEST, run='x'))
        self.assertEqual(self.raw()['uses'], [])

    def test_only_milestone_r3a_claims(self):
        for name in RULED:
            for milestone in ('R2', 'R3', 'R4', 'R5', 'G17', 'r3a', ''):
                with self.subTest(block=name, milestone=milestone):
                    self.assertIn('assigned to R3a', self.unchanged(sg.claim, name, OTHER, milestone))
        self.assertEqual(self.raw()['uses'], [])

    def test_reuse_is_refused(self):
        runs = self.claim_all()
        uses = self.raw()['uses']
        self.assertEqual([(u['block'], u['test'], u['milestone'], u['use_n'], u['cell_keys'], u['kind'])
                          for u in uses], [(n, TEST, MILESTONE, RULED[n][3], None, RULED[n][0]) for n in RULED])
        for name, (kind, lo, hi, use_n) in RULED.items():
            pid = did(lo)
            with self.subTest(block=name):
                for test in (TEST, OTHER, 'R3a:v2'):                          # a second claim, by anyone
                    self.assertIn('already used', self.unchanged(sg.claim, name, test, MILESTONE))
                self.assertIn('already used', self.refused(sg.check_use, pid, kind, OTHER, run=runs[name]))
                self.assertIn('new run', self.refused(sg.check_use, pid, kind, TEST, run='0' * 12))
                self.assertIn('needs the run ID', self.refused(sg.check_use, pid, kind, TEST))
                other = next(r for n, r in runs.items() if n != name)        # another r3a block's run ID
                self.assertIn('new run', self.refused(sg.check_use, pid, kind, TEST, run=other))
                self.assertEqual(self.ok(sg.check_use, pid, kind, TEST, run=runs[name])['block'], name)   # a resume
                self.unchanged(sg.close, name, TEST, '0' * 12)                # only the claiming run closes
                self.ok(sg.close, name, TEST, runs[name], note='R3a reported')
                self.assertIn('closed its claim', self.refused(sg.check_use, pid, kind, TEST, run=runs[name]))
                self.unchanged(sg.close, name, TEST, runs[name])
                self.unchanged(sg.claim, name, TEST, MILESTONE)
                self.assertIn('its list is final', self.unchanged(sg.refuse, did(lo + 1), 'adult_screen', 'x'))
        for run in runs.values():
            with open(self.ledger) as f:
                self.assertNotIn(run, f.read(), 'a run ID is stored in the ledger in clear')
        self.others_work()


class TestBlockRules(R3aCase):
    """_block_rules (a)-(d): an r3a block holds dev ids only, declares use_n, has no cell_keys and is assigned to R3a.
    A fault refuses that block's uses, claims and lists (F4: only that block)."""

    def fault(self, name, kind, pid, want, cells=None, claim_want=None):
        """The faulty block refuses its claim, list and refusals with the rule's message, and its uses even under a
        recorded claim with the claiming run's ID (a hand-written claim entry: claim() itself refuses the block)."""
        self.refused(sg.check_use, pid, kind, TEST, run='r1')            # unclaimed
        self.assertIn(claim_want or want, self.unchanged(sg.claim, name, TEST, MILESTONE))
        self.assertIn(want, self.refused(sg.admitted, name, cells=cells))
        self.assertIn(want, self.unchanged(sg.refuse, pid, 'adult_screen', 'x', cells=cells))
        self.assertEqual(self.raw()['uses'], [])
        led = self.raw()
        b = next(x for x in led['blocks'] if x['block'] == name)
        led['uses'] = [{'block': name, 'test': TEST, 'milestone': MILESTONE, 'note': '', 'date': 'x',
                        'run_sha256': sg._run_hash('r1'), 'closed': None, 'use_n': b.get('use_n'),
                        'cell_keys': b.get('cell_keys'), 'kind': b['kind']}]
        self.put(led)
        self.assertIn(want, self.refused(sg.check_use, pid, kind, TEST, run='r1', cells=cells))
        self.assertIn(want, self.refused(sg.check_use, pid, kind, TEST, run='r1', cells=cells, block=name))
        self.others_work()
        for other in RULED:                                          # the other r3a blocks still list
            if other != name and other in {b['block'] for b in self.raw()['blocks']}:
                self.assertEqual(self.ok(sg.admitted, other), listed(other))

    def test_a_dev_ids_only(self):
        for name, pid in (('gen30000-gen30199', 'gen30000'), ('battery30000-battery30199', 'battery30000'),
                          ('trn300000-trn300199', 'trn300000')):
            for kind in R3A:
                with self.subTest(block=name, kind=kind):
                    self.write(G3 + PT + r3a_blocks() + [blk(name, kind, use_n=150, assigned_to=MILESTONE)])
                    if name.startswith('trn'):                         # the trn branch refuses first, at use
                        self.refused(sg.check_use, pid, kind, TEST, run='x')
                        self.unchanged(sg.claim, name, TEST, MILESTONE)
                        self.refused(sg.admitted, name)
                    else:
                        self.fault(name, kind, pid, 'holds only dev ids')
        for kind in R3A:                                               # pt ids: the P-test rule refuses it
            with self.subTest(block='pt', kind=kind):
                self.write(G3 + [PT[1], blk('pt000-pt999', kind, use_n=500, assigned_to=MILESTONE)])
                self.assertIn('only in p_test blocks', self.unchanged(sg.claim, 'pt000-pt999', TEST, MILESTONE))
                self.refused(sg.check_use, 'pt005', kind, TEST, run='x')

    def test_b_use_n_declared(self):
        for name, (kind, lo, hi, use_n) in RULED.items():
            with self.subTest(block=name):
                self.edit_block(name, use_n=None)
                self.fault(name, kind, did(lo), 'declares use_n')
                self.write(self.BLOCKS)

    def test_c_no_cell_keys(self):
        for name, (kind, lo, hi, use_n) in RULED.items():
            with self.subTest(block=name):
                self.edit_block(name, cell_keys=['light', 'age'])
                self.fault(name, kind, did(lo), 'no cell_keys', cells=lambda pid: {'light': 'soft', 'age': 'young'})
                self.write(self.BLOCKS)

    def test_d_assigned_to_r3a(self):
        for name, (kind, lo, hi, use_n) in RULED.items():
            for value in (None, 'R3', 'r3a', 'R3a '):
                with self.subTest(block=name, assigned_to=value):
                    self.edit_block(name, assigned_to=value)
                    if value is None:                                  # claim() alone would take any milestone
                        self.assertIn('is assigned to R3a', self.unchanged(sg.claim, name, TEST, 'anything'))
                    # claim() checks assigned_to against the milestone first ('is assigned to R3, not R3a')
                    self.fault(name, kind, did(lo), 'is assigned to R3a', claim_want='assigned to')
                    self.write(self.BLOCKS)

    def test_on_refusal_is_structural(self):
        """on_refusal with use_n is a structural fault (validate): every use is refused."""
        self.edit_block(DEV, on_refusal='retire')
        self.refused(sg.check_use, 'dev042', 'dev')
        self.refused(sg.admitted, DEV)

    def test_rules_hold_after_a_claim(self):
        """A hand edit after the claim (use_n dropped, or cell_keys added) refuses the block's uses."""
        runs = self.claim_all()
        self.edit_block(TRN, use_n=None)
        self.refused(sg.check_use, 'dev30000', 'r3a_trn', TEST, run=runs[TRN])
        self.assertEqual(self.ok(sg.check_use, 'dev30200', 'r3a_eval', TEST, run=runs[EVAL])['block'], EVAL)


class TestFrozenClaims(R3aCase):
    """Review fix round 1 (SHOULD 1 and 2) and fix 1b: once a block is claimed, a ledger edit cannot reopen R3a
    people. The kind a claim recorded, and use_n and cell_keys, freeze; a claim of an r3a block names milestone R3a and
    records its kind."""

    def use(self, block, test=TEST, milestone=MILESTONE, run='r1', **over):
        """A hand-written claim entry, in claim()'s shape (a stand-in for a hand edit of the ledger)."""
        b = next(x for x in self.raw()['blocks'] if x['block'] == block)
        u = {'block': block, 'test': test, 'milestone': milestone, 'note': '', 'date': 'x',
             'run_sha256': sg._run_hash(run), 'closed': None, 'use_n': b.get('use_n'),
             'cell_keys': b.get('cell_keys'), 'kind': b['kind']}
        u.update(over)
        return {k: v for k, v in u.items() if v is not DROP}

    def test_claim_records_the_kind(self):
        self.claim_all()
        self.ok(sg.claim, 'dev400-dev499', 'T1:v1', 'T1')
        self.assertEqual([(u['block'], u['kind']) for u in self.raw()['uses']],
                         [(n, RULED[n][0]) for n in RULED] + [('dev400-dev499', 'tool_test')])

    def test_a_closed_block_relabelled_is_refused(self):
        """The reviewer's case 1: claimed and closed, then relabelled development (use_n kept): every use is
        refused; so is any other relabel, before or after the close."""
        runs = self.claim_all()
        self.ok(sg.close, TRN, TEST, runs[TRN], note='R3a reported')
        for kind, purpose in (('development', 'dev'), ('retired', 'dev'), ('tool_test', 'test'),
                              ('release', 'release'), ('r_run_test', 'r_run'), ('r_run_once', 'r_run')):
            with self.subTest(kind=kind):
                self.edit_block(TRN, kind=kind)
                for kw in ({}, {'test': TEST, 'run': runs[TRN]}, {'block': TRN}):
                    msg = self.refused(sg.check_use, 'dev30000', purpose, **kw)
                    if kind not in sg.SINGLE_USE:                     # a single-use kind refuses on its claim first
                        self.assertIn('the kind freezes', msg)
                self.assertIn('the kind freezes', self.refused(sg.admitted, TRN))
                self.unchanged(sg.refuse, 'dev30001', 'adult_screen', 'x')
        self.edit_block(EVAL, kind='development')                     # claimed, not closed
        self.assertIn('the kind freezes', self.refused(sg.check_use, 'dev30200', 'dev'))
        self.assertEqual(self.ok(sg.check_use, 'dev30300', 'r3a_test', TEST, run=runs[FULL])['block'], FULL)
        self.others_work()

    def test_a_role_relabelled_after_the_claim_is_refused(self):
        """The reviewer's case 2: a claimed r3a_trn block relabelled r3a_eval does not serve r3a_eval under its
        run."""
        runs = self.claim_all()
        self.edit_block(TRN, kind='r3a_eval')
        for purpose in ('r3a_eval', 'r3a_trn'):
            self.refused(sg.check_use, 'dev30000', purpose, TEST, run=runs[TRN])
        self.assertIn('the kind freezes', self.refused(sg.check_use, 'dev30000', 'r3a_eval', TEST, run=runs[TRN]))
        self.assertIn('the kind freezes', self.refused(sg.admitted, TRN))
        self.assertEqual(self.ok(sg.check_use, 'dev30200', 'r3a_eval', TEST, run=runs[EVAL])['block'], EVAL)

    def test_a_hand_written_claim_by_another_milestone_is_refused(self):
        """The reviewer's case 3: a hand-written claim of an r3a block by milestone R2 (with or without a recorded
        kind) refuses every use of that block, also by its own run."""
        for over in ({}, {'kind': DROP}, {'milestone': 'r3a'}, {'milestone': DROP}):
            with self.subTest(over=over):
                self.write(self.BLOCKS, uses=[self.use(EVAL, **dict({'test': OTHER, 'milestone': 'R2'}, **over))])
                msg = self.refused(sg.check_use, 'dev30200', 'r3a_eval', OTHER, run='r1')
                self.assertIn('claimed only by milestone R3a', msg)
                self.assertIn('claimed only by milestone R3a', self.refused(sg.admitted, EVAL))
                self.assertEqual(self.ok(sg.admitted, TRN), listed(TRN))           # only that block
        self.write(self.BLOCKS, uses=[self.use(EVAL)])                 # the same entry by R3a serves
        self.assertEqual(self.ok(sg.check_use, 'dev30200', 'r3a_eval', TEST, run='r1')['block'], EVAL)
        self.write(self.BLOCKS, uses=[self.use(EVAL, kind=DROP)])      # a kind-less claim by R3a: refused
        self.assertIn('records its kind', self.refused(sg.check_use, 'dev30200', 'r3a_eval', TEST, run='r1'))
        self.write(self.BLOCKS, uses=[self.use(EVAL, kind=None)])      # a recorded kind that differs: refused
        self.assertIn('the kind freezes', self.refused(sg.check_use, 'dev30200', 'r3a_eval', TEST, run='r1'))

    def test_a_kind_less_claim_of_an_r3a_block_is_refused(self):
        """Fix 1b: every claim of an r3a block goes through claim(), which records the kind, so a hand-written claim
        without one refuses that block's uses, list and refusals (a later relabel could not be caught without it)."""
        for name, (kind, lo, hi, use_n) in RULED.items():
            with self.subTest(block=name):
                self.write(self.BLOCKS, uses=[self.use(name, kind=DROP)])
                for kw in ({}, {'block': name}):
                    self.assertIn('records its kind', self.refused(sg.check_use, did(lo), kind, TEST, run='r1', **kw))
                self.assertIn('records its kind', self.refused(sg.admitted, name))
                self.assertIn('records its kind', self.unchanged(sg.refuse, did(lo), 'adult_screen', 'x'))
                other = next(n for n in RULED if n != name)
                self.assertEqual(self.ok(sg.admitted, other), listed(other))          # only that block
                self.write(self.BLOCKS, uses=[self.use(name)])                       # with its kind: served
                self.assertEqual(self.ok(sg.check_use, did(lo), kind, TEST, run='r1')['block'], name)

    def test_claims_without_a_recorded_kind_still_work(self):
        """Claims made before R2d-a recorded no kind (the real ledger's H1 claims, G14's test-people entry): on a
        block that is not an r3a block they are not checked for it."""
        self.write(self.BLOCKS, uses=[self.use('dev700-dev799', test='H1:v1', milestone='H1', kind=DROP),
                                      self.use('gen000-gen049', test='G14 adult screen v21', milestone='G14',
                                               kind=DROP)])
        self.assertEqual(self.ok(sg.check_use, 'dev750', 'test', 'H1:v1', run='r1')['block'], 'dev700-dev799')
        self.assertEqual(self.ok(sg.check_use, 'gen007', 'r_run')['block'], 'gen000-gen049')
        self.assertEqual(len(self.ok(sg.admitted, 'gen000-gen049')), 50)
        self.write(self.BLOCKS, uses=[self.use('dev700-dev799', test='H1:v1', milestone='H1', kind='release')])
        self.assertIn('the kind freezes', self.refused(sg.check_use, 'dev750', 'test', 'H1:v1', run='r1'))

    def test_the_list_freezes_after_the_claim(self):
        """K01: after claim_all(), a change of use_n (or cell_keys) refuses the block's uses, list and refusals."""
        runs = self.claim_all()
        for name, (kind, lo, hi, use_n) in RULED.items():
            with self.subTest(block=name):
                self.edit_block(name, use_n=use_n + (1 if use_n < hi - lo + 1 else -1))
                for kw in ({}, {'block': name}):
                    self.assertIn('they freeze', self.refused(sg.check_use, did(lo), kind, TEST, run=runs[name], **kw))
                self.assertIn('they freeze', self.refused(sg.admitted, name))
                self.assertIn('they freeze', self.unchanged(sg.refuse, did(lo), 'adult_screen', 'x'))
                self.edit_block(name, use_n=use_n)
                self.assertEqual(self.ok(sg.check_use, did(lo), kind, TEST, run=runs[name])['block'], name)


class TestListsAndSpares(R3aCase):
    """use_n lists with explicit spares: a refused listed person's place goes to the next spare of its own block."""

    def test_lists(self):
        for name in RULED:
            with self.subTest(block=name):
                self.assertEqual(self.ok(sg.admitted, name), listed(name))
                self.assertEqual(len(spares(name)), {TRN: 20, EVAL: 10, FULL: 5, SMALL: 10, DEV: 5, DEV2: 5}[name])

    def test_spares_take_refused_places_then_the_block_stops(self):
        runs = self.claim_all()
        sp = spares(DEV)
        for kw in ({}, {'block': DEV}):                                # block= takes the same list checks
            self.assertIn('a spare', self.refused(sg.check_use, sp[0], 'r3a_dev', TEST, run=runs[DEV], **kw))
        for i in range(5):
            self.assertEqual(self.ok(sg.refuse, did(30600 + i), 'adult_screen', 'R3a screen run'), sp[i])
        self.assertEqual(self.ok(sg.admitted, DEV), listed(DEV)[5:] + sp)
        for kw in ({}, {'block': DEV}):
            self.assertEqual(self.ok(sg.check_use, sp[0], 'r3a_dev', TEST, run=runs[DEV], **kw)['block'], DEV)
            self.assertIn('refused', self.refused(sg.check_use, 'dev30600', 'r3a_dev', TEST, run=runs[DEV], **kw))
        with self.assertRaises(sg.BlockStop):
            sg.refuse('dev30605', 'adult_screen', 'R3a screen run')
        for kw in ({}, {'block': DEV}):
            with self.assertRaises(sg.BlockStop):
                sg.check_use('dev30610', 'r3a_dev', TEST, run=runs[DEV], **kw)
        self.assertEqual(self.ok(sg.admitted, EVAL), listed(EVAL))      # the other blocks keep working

    def test_pass_only_lists_the_passing_people(self):
        """Amendment 2026-11-18e ("Go with 17"): list_rule pass_only on the v2 dev block. Its list is the first use_n
        ids minus every refused id, with no replacements and no BlockStop; check_use refuses the refused people and
        every spare; a replacement recorded before the rule must itself be refused (fail closed at a use)."""
        runs = self.claim_all()
        for k, r in ((30625, 30645), (30626, 30646), (30643, 30647)):        # 7e81abe's three, before the rule
            self.assertEqual(self.ok(sg.refuse, did(k), 'adult_screen', 'R3a screen run'), did(r))
        self.edit_block(DEV2, list_rule='pass_only')
        msg = self.refused(sg.admitted, DEV2)                     # dev30645-47 hold places until they are refused
        self.assertIn("records 'dev30645' in its place", msg)
        self.assertIn('fail closed', msg)
        for k in (30645, 30646, 30647):                           # the failed replacements, refused in turn
            self.assertIsNone(self.ok(sg.refuse, did(k), 'adult_screen', 'R3a screen run'))
        want = [did(k) for k in range(30625, 30645) if k not in (30625, 30626, 30643)]
        self.assertEqual(len(want), 17)
        self.assertEqual(self.ok(sg.admitted, DEV2), want)
        for k in (30625, 30645):
            self.assertIsNone(self.ok(sg.replacement, did(k)))
        for kw in ({}, {'block': DEV2}):
            self.assertEqual(self.ok(sg.check_use, want[0], 'r3a_dev', TEST, run=runs[DEV2], **kw)['block'], DEV2)
            for k in (30625, 30643, 30645):                       # refused, and a refused replacement
                self.assertIn('refused', self.refused(sg.check_use, did(k), 'r3a_dev', TEST, run=runs[DEV2], **kw))
            for k in (30648, 30649):                              # spares never enter
                self.assertIn('under list_rule pass_only no spare enters',
                              self.refused(sg.check_use, did(k), 'r3a_dev', TEST, run=runs[DEV2], **kw))
        self.assertIsNone(self.ok(sg.refuse, did(30630), 'adult_screen', 'R3a screen run'))   # no BlockStop, ever
        self.assertEqual(self.ok(sg.admitted, DEV2), [p for p in want if p != 'dev30630'])
        self.assertEqual(self.raw()['exclusions'][-1]['replacement'], None)
        self.assertEqual(self.ok(sg.admitted, TRN), listed(TRN))      # the other blocks keep their rule
        self.assertEqual(self.ok(sg.refuse, 'dev30210', 'adult_screen', 'R3a screen run'), 'dev30250')

    def test_list_rule_is_r3a_only_and_needs_use_n(self):
        self.claim_all()
        for rule in ('pass_only', 'spares_then_pass_only'):
            for name in (TRN, EVAL, FULL, SMALL, DEV2):
                self.edit_block(name, list_rule=rule)
                self.assertTrue(self.ok(sg.admitted, name))
                self.edit_block(name, list_rule=None)
            for blk, use_n in (('dev600-dev699', 50), ('dev1200-dev2399', 50), ('gen000-gen049', 40)):
                self.edit_block(blk, use_n=use_n, list_rule=rule)
                self.assertIn('list_rule applies to an R3a block', self.refused(sg.admitted, blk))
                self.edit_block(blk, use_n=None, list_rule=None)
        self.edit_block(DEV2, list_rule='retire')
        self.assertIn("list_rule 'retire' must be one of", self.refused(sg.admitted, DEV2))
        self.edit_block('dev000-dev299', list_rule='pass_only')
        self.assertIn('on a block with use_n', self.refused(sg.admitted, EVAL))

    def test_pass_only_on_eval_keeps_only_passing_people(self):
        """Amendment 2026-11-19a: list_rule pass_only on r3a_eval refuses spares and never raises BlockStop."""
        runs = self.claim_all()
        self.edit_block(EVAL, list_rule='pass_only')
        fails = list(range(30200, 30209))
        for k in fails:
            self.assertIsNone(self.ok(sg.refuse, did(k), 'adult_screen', 'R3a screen run'))
        want = [did(k) for k in range(30200, 30250) if k not in fails]
        self.assertEqual(len(want), 41)
        self.assertEqual(self.ok(sg.admitted, EVAL), want)
        self.assertIsNone(self.ok(sg.replacement, did(30200)))
        for kw in ({}, {'block': EVAL}):
            self.assertEqual(self.ok(sg.check_use, 'dev30209', 'r3a_eval', TEST, run=runs[EVAL], **kw)['block'], EVAL)
            self.assertIn('refused', self.refused(sg.check_use, 'dev30200', 'r3a_eval', TEST, run=runs[EVAL], **kw))
            for sp in (30250, 30259):
                self.assertIn('under list_rule pass_only no spare enters',
                              self.refused(sg.check_use, did(sp), 'r3a_eval', TEST, run=runs[EVAL], **kw))

    def test_spares_then_pass_only_uses_spares_then_continues_without_stop(self):
        """Amendment 2026-11-19a: list_rule spares_then_pass_only on r3a_trn draws spares while available, keeps
        passing spares, and continues with replacement None (no BlockStop) once spares run out; mismatches fail
        closed."""
        runs = self.claim_all()
        # Two prior refusals before setting the rule (mirrors 7e81abe: dev30006->dev30180, dev30175->dev30181)
        self.assertEqual(self.ok(sg.refuse, 'dev30006', 'adult_screen', 'R3a screen run'), 'dev30180')
        self.assertEqual(self.ok(sg.refuse, 'dev30175', 'adult_screen', 'R3a screen run'), 'dev30181')
        self.edit_block(TRN, list_rule='spares_then_pass_only')
        adm0 = self.ok(sg.admitted, TRN)
        self.assertEqual(len(adm0), 180)
        self.assertIn('dev30180', adm0)
        self.assertIn('dev30181', adm0)
        self.assertNotIn('dev30182', adm0)
        self.assertEqual(self.ok(sg.replacement, 'dev30006'), 'dev30180')
        self.assertEqual(self.ok(sg.check_use, 'dev30180', 'r3a_trn', TEST, run=runs[TRN])['block'], TRN)
        self.assertIn('spare', self.refused(sg.check_use, 'dev30182', 'r3a_trn', TEST, run=runs[TRN]))
        # 31 more failures: first 18 take spares dev30182..dev30199, remaining 13 get None with no BlockStop
        more = [k for k in range(30000, 30032) if k != 30006]
        self.assertEqual(len(more), 31)
        got = [self.ok(sg.refuse, did(k), 'adult_screen', 'R3a screen run') for k in more]
        self.assertEqual(got[:18], [did(k) for k in range(30182, 30200)])
        self.assertEqual(got[18:], [None] * 13)
        self.assertEqual(len(self.ok(sg.admitted, TRN)), 167)
        self.assertEqual(self.ok(sg.replacement, 'dev30000'), 'dev30182')
        self.assertIsNone(self.ok(sg.replacement, did(more[18])))
        # 3 assigned spares fail later: removed from admitted with replacement None and no BlockStop
        for sp in ('dev30182', 'dev30185', 'dev30199'):
            self.assertIsNone(self.ok(sg.refuse, sp, 'adult_screen', 'R3a screen run'))
        adm_final = self.ok(sg.admitted, TRN)
        self.assertEqual(len(adm_final), 164)
        self.assertNotIn('dev30182', adm_final)
        self.assertIn('dev30180', adm_final)
        self.assertIn('dev30183', adm_final)
        self.assertIsNone(self.ok(sg.replacement, 'dev30000'))          # dev30182 was also refused
        self.assertEqual(self.ok(sg.replacement, 'dev30006'), 'dev30180')
        for kw in ({}, {'block': TRN}):
            self.assertEqual(self.ok(sg.check_use, 'dev30180', 'r3a_trn', TEST, run=runs[TRN], **kw)['block'], TRN)
            self.assertEqual(self.ok(sg.check_use, 'dev30183', 'r3a_trn', TEST, run=runs[TRN], **kw)['block'], TRN)
            for bad in ('dev30006', 'dev30000', 'dev30182', 'dev30199'):
                self.assertIn('refused', self.refused(sg.check_use, bad, 'r3a_trn', TEST, run=runs[TRN], **kw))
        # Fail closed on tampered recorded replacements (both exhausted-spare and spare-allocated entries)
        led = self.raw()
        tampered1 = copy.deepcopy(led)
        tampered1['exclusions'][0]['replacement'] = None
        self.put(tampered1)
        self.assertIn('fail closed', self.refused(sg.admitted, TRN))
        tampered2 = copy.deepcopy(led)
        tampered2['exclusions'][-1]['replacement'] = 'dev30183'
        self.put(tampered2)
        self.assertIn('fail closed', self.refused(sg.admitted, TRN))
        self.put(led)

    def test_the_two_test_blocks_keep_their_roles(self):
        self.claim_all()
        self.assertEqual(self.ok(sg.refuse, 'dev30310', 'adult_screen', 'R3a screen run'), 'dev30325')
        self.assertEqual(self.ok(sg.refuse, 'dev30410', 'face_overlap', 'R3a overlap check'), 'dev30500')
        self.assertEqual(self.ok(sg.admitted, FULL), [p for p in listed(FULL) if p != 'dev30310'] + ['dev30325'])
        self.assertEqual(self.ok(sg.admitted, SMALL), [p for p in listed(SMALL) if p != 'dev30410'] + ['dev30500'])
        self.assertEqual(self.ok(sg.replacement, 'dev30310'), 'dev30325')

    def test_no_refusal_reason_beyond_the_registered_ones(self):
        self.assertIn('not registered', self.unchanged(sg.refuse, 'dev30000', 'r3a_quarantine', 'x'))


class TestCli(R3aCase):
    def test_cli(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.ok(sg.main, ['--claim', TRN, '--test', TEST, '--milestone', MILESTONE])
        run = out.getvalue().split('run ID ')[1].split(':')[0]
        self.assertRegex(run, r'^[0-9a-f]{12}$')
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.ok(sg.main, ['--check', 'dev30042', '--purpose', 'r3a_trn', '--test', TEST, '--run', run,
                              '--block', TRN])
            self.ok(sg.main, ['--admitted', DEV])
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0].split(), ['OK', 'dev30042', 'r3a_trn', TRN])
        self.assertEqual(json.loads(lines[1])['ids'], listed(DEV))
        self.refused(sg.main, ['--check', 'dev30042', '--purpose', 'train', '--test', TEST, '--run', run])
        self.refused(sg.main, ['--check', 'dev30042'])                        # the default purpose is dev
        self.unchanged(sg.main, ['--claim', EVAL, '--test', OTHER, '--milestone', 'R2'])


def _exporter():
    spec = importlib.util.spec_from_file_location('exporter_for_r3a_test', EXPORTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestDenyScan(unittest.TestCase):
    """Ruling Q2: the G22 deny-scan of exporter.py, as it stands, catches every R3a person id in a model-visible
    training-view text (user and assistant text, thoughts, call args), so an exporter regex change cannot drop the R3a
    ids silently."""

    @classmethod
    def setUpClass(cls):
        cls.ex = _exporter()

    def test_every_r3a_id_is_denied(self):
        n = 0
        for name, (kind, lo, hi, use_n) in RULED.items():
            for k in range(lo, hi + 1):
                pid = did(k)
                for text, tok in ((f'Start from {pid}.', pid), (f'face = load("{pid}")', pid),
                                  (f'target_{pid} = 1', pid), (pid.upper(), pid.upper())):
                    self.assertEqual(self.ex.deny_tokens(text), [tok], text)
                    n += 1
        self.assertEqual(n, 450 * 4)                                 # 425 ids + the v2 dev block's 25

    def test_a_training_view_with_an_r3a_id_is_refused(self):
        pid = 'dev30042'
        rec = {'provenance': {'run_id': 'r3a'}, 'task': {'form': 'full', 'family': 'face'},
               'turns': [{'role': 'user', 'content': 'Make the face.'}, {'role': 'assistant', 'content': 'ok'}]}
        view, _ = self.ex.training_view(rec)
        self.assertEqual(self.ex.deny_scan(view), [])                      # the clean view passes
        for where, turn in (('turn 2 content', {'role': 'user', 'content': f'Person {pid}.'}),
                            ('turn 2 content', {'role': 'assistant', 'content': f'print("{pid}")'}),
                            ('turn 2 thought', {'role': 'assistant', 'thought': f'{pid} looks old', 'content': ''}),
                            ('turn 2 call args', {'role': 'assistant', 'content': '',
                                                  'calls': [{'name': 'face.load', 'args': {'id': pid}}]})):
            with self.subTest(where=where):
                r = copy.deepcopy(rec)
                r['turns'].append(turn)
                view, _ = self.ex.training_view(r)
                self.assertIn((where, pid), self.ex.deny_scan(view))


if __name__ == '__main__':
    unittest.main()
