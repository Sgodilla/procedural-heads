"""TS4 tests (R2 plan v2, gate G13a mechanism, rulings C11 and U4) for photoreal/split_guard.py: lists of a block's
first use_n admitted ids, registered exclusions, replacement only inside the block (and its cell), a stop when a block
runs out, retirement under on_refusal "retire" (U4 (a)), lists fixed by the ledger (recorded replacements; use_n and
cell_keys freeze), faults scoped to their own block, named trn blocks (SFT vs RL) and the claimable single-use r_run
kind (r_run_once). The fixture blocks are test data, not ledger entries; the real ledger's entries belong to the
coordinator.

Every test works on its own temporary ledger. setUp makes a new temp dir (under TMPDIR), writes the fixture ledger
there, points CHARGEN_LEDGER and split_guard.LEDGER at it, and asserts that both lie under that dir and are not the
real ledger. Before split_guard is imported, CHARGEN_LEDGER names a path in an empty temp dir, and split_guard.LEDGER
is set to that path right after the import, whichever module imported split_guard first (unittest discovery may
import another split_guard test first). The real ledger (block_ledger.json next to split_guard.py) is only hashed: after every
test its sha256 must be unchanged (or the file still absent). With CHARGEN_REQUIRE_RO_LEDGER=1 the module also asserts
that the real ledger is not writable (plan v2 section 6: records are read-only during reviews). The tests are
independent: any order, any subset, one per process. Every file split_guard opens in this process goes through a guard
(setUp) that refuses a path outside the test's temp dir before it is opened. The CLI tests run split_guard.py as the
script in a child process (BOOT: runpy, run_name "__main__"), whose opens are guarded by the same rule; cli() fails
on a refused open.

  TMPDIR=<scratch dir> python3 -I -B photoreal/test_split_guard_blocks.py [-v] [TestClass[.test_name] ...]
"""
import collections
import copy
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_LEDGER = os.path.join(HERE, 'block_ledger.json')
if os.path.dirname(HERE) not in sys.path:
    sys.path.append(os.path.dirname(HERE))           # the repository root (testneeds.py)
from testneeds import needs_file  # noqa: E402


def _sha(path):
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


REAL_SHA = _sha(REAL_LEDGER)
_BASE = tempfile.mkdtemp(prefix='ts04_sg_')
os.environ['CHARGEN_LEDGER'] = os.path.join(_BASE, 'no_ledger_here', 'block_ledger.json')   # before the import
sys.path.insert(0, HERE)
import split_guard as sg  # noqa: E402

sg.LEDGER = os.environ['CHARGEN_LEDGER']     # also when another module imported split_guard first (discovery)
assert os.path.dirname(os.path.abspath(sg.__file__)) == HERE, f'imported {sg.__file__}, not the guard next to the test'
if os.environ.get('CHARGEN_REQUIRE_RO_LEDGER') == '1':
    assert REAL_SHA is not None and not os.access(REAL_LEDGER, os.W_OK), f'{REAL_LEDGER} is writable'


def setUpModule():
    os.makedirs(_BASE, exist_ok=True)                    # again, when one process runs the module twice


def tearDownModule():
    shutil.rmtree(_BASE, ignore_errors=True)


def _under(path, d):
    """path lies strictly inside d (lexically; setUp also checks the file is not the real ledger by inode)."""
    path, d = os.path.normpath(os.path.abspath(path)), os.path.normpath(os.path.abspath(d))
    return os.path.commonpath([path, d]) == d and path != d


OPEN_REFUSED = 'SPLIT_GUARD_TEST_OPEN_REFUSED'
# The CLI tests' child process: python -I -B -c BOOT <photoreal dir under test> <the test's temp dir> <CLI args>. It
# runs that dir's split_guard.py as the script (runpy.run_path, run_name "__main__", sys.argv = [path, *args]), so the
# entry point, the exit code and the exception names are the script's own, with builtins.open (the open split_guard
# calls) guarded by setUp's rule: a path outside the temp dir is recorded, then refused before it is opened. An
# exception prints its traceback on stderr and exits 1, as the interpreter does. At exit it writes an OPEN_REFUSED line
# per refused open to stderr and exits 97, even when the refusal was caught; cli() fails the test on that line,
# whatever exit code the test expects.
BOOT = r'''
import builtins, os, runpy, sys, traceback
import linecache, tokenize                     # bound to the real open before the guard: a traceback reads sources
src, root, args = sys.argv[1], os.path.realpath(sys.argv[2]), sys.argv[3:]
real_open, refused, code, exc = builtins.open, [], 0, None


def under(path, d):
    path, d = os.path.normpath(os.path.abspath(path)), os.path.normpath(os.path.abspath(d))
    return os.path.commonpath([path, d]) == d and path != d


def guarded_open(file, *a, **kw):
    try:
        inside = under(os.path.realpath(file), root)
    except (TypeError, ValueError):
        inside = False
    if not inside:
        refused.append(repr(file))
        raise AssertionError(f"split_guard opened {file!r}, outside the test temp dir {root}")
    return real_open(file, *a, **kw)


try:
    path = os.path.join(src, "split_guard.py")
    sys.argv = [path, *args]
    builtins.open = guarded_open
    runpy.run_path(path, run_name="__main__")
except SystemExit as e:
    code = e.code
except BaseException as e:
    code, exc = 1, e
finally:
    builtins.open = real_open
if exc is not None:
    traceback.print_exception(exc)
for r in refused:
    print("SPLIT_GUARD_TEST_OPEN_REFUSED", r, file=sys.stderr)
sys.exit(97 if refused else code)
'''
assert f'print("{OPEN_REFUSED}", r, file=sys.stderr)' in BOOT


def blk(name, kind, **kw):
    first, last = name.split('-')
    (split, lo), (_, hi) = sg.parse_id(first), sg.parse_id(last)
    return dict(block=name, split=split, lo=lo, hi=hi, kind=kind, note='TS4 test fixture, not a ledger entry', **kw)


CELL_KEYS = ['light', 'age', 'tone', 'env']
SFT, RL, R2TEST, R5FRESH = 'trn000000-trn099999', 'trn100000-trn199999', 'gen050-gen349', 'gen350-gen449'
# The shape of plan v2 section 3 H1, as test data (sizes are the test's own). gen000-gen049 retires a failing person,
# as R2d will set it (U4 (a)); G3 below keeps today's entry without on_refusal (a refusal stops it).
PLAN = [
    blk('dev000-dev299', 'development'),
    blk('dev3600-dev3999', 'tool_test', assigned_to='G7'),
    blk('gen000-gen049', 'r_run_test', on_refusal='retire'),
    blk(R2TEST, 'r_run_test', use_n=250),
    blk(R5FRESH, 'r_run_once', use_n=50, assigned_to='R5'),
    blk('gen450-gen549', 'r_run_once', use_n=50),
    blk('gen1000-gen1999', 'reserve'),
    blk(SFT, 'training', use_n=2500, cell_keys=CELL_KEYS),
    blk(RL, 'training', use_n=1000),
]
# The G3 blocks (the ledger's first entries, no uses).
G3 = [
    blk('dev000-dev299', 'development'), blk('dev300-dev399', 'retired'),
    blk('dev400-dev499', 'tool_test', assigned_to='T1'), blk('dev500-dev599', 'tool_test', assigned_to='G11a'),
    blk('dev600-dev699', 'tool_test', assigned_to='G11b'), blk('dev700-dev799', 'tool_test'),
    blk('dev800-dev899', 'tool_test'), blk('dev900-dev999', 'tool_test'), blk('dev1000-dev1199', 'reserve'),
    blk('dev1200-dev2399', 'release', assigned_to='G17'), blk('dev2400-dev3599', 'release', assigned_to='G17'),
    blk('gen000-gen049', 'r_run_test'),
]


def cell(pid):
    """A synthetic light x age x tone x env cell, fixed by the id's hash."""
    h = hashlib.sha256(pid.encode()).digest()
    return {'light': ('soft', 'hard')[h[0] % 2], 'age': ('young', 'mid', 'old')[h[1] % 3], 'tone': f'T{h[2] % 5 + 1}',
            'env': ('studio', 'home', 'office', 'night')[h[3] % 4]}


def ids(split, ks):
    return [sg.format_id(split, k) for k in ks]


def ref_list(lo, hi, use_n, refused, cellf=None):
    """The list by its definition, not by replay: each cell keeps the count it has among the first use_n ids and takes
    its first admitted ids in id order (one cell without cellf). None when a cell runs short."""
    cellf = cellf or (lambda k: None)
    need = collections.Counter(cellf(k) for k in range(lo, lo + use_n))
    out = []
    for k in range(lo, hi + 1):
        if not +need:
            break
        if k not in refused and need[cellf(k)] > 0:
            out.append(k)
            need[cellf(k)] -= 1
    return None if +need else out


def excl(pid, block, cellf=None, *, blocks=PLAN, reason='adult_screen', replacement=None):
    """An exclusion as refuse() records it, for hand-written fixture ledgers: the named block's use_n and cell_keys
    (looked up in blocks), the person's cell (from cellf, over the block's cell_keys) and who took its place."""
    b = next((x for x in blocks if x['block'] == block), {})
    keys = b.get('cell_keys')
    e = {'pid': pid, 'block': block, 'reason': reason, 'source': 'TS4 fixture', 'note': '', 'date': 'x'}
    if cellf and keys:
        e['cell'] = {x: cellf(pid)[x] for x in keys}
    e.update(use_n=b.get('use_n'), cell_keys=keys, replacement=replacement)
    if replacement and 'cell' in e:
        e['replacement_cell'] = {x: cellf(replacement)[x] for x in keys}
    return e


class LedgerCase(unittest.TestCase):
    BLOCKS = PLAN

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
        """Every file split_guard opens in this process must lie inside the test's temp dir. split_guard calls the
        builtin open, so a module global named open takes its place: it refuses a path outside before it is opened
        (AssertionError) and records it; the record is checked again after the test."""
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
        self.put({'version': 1, 'about': 'TS4 test ledger', 'blocks': list(blocks), 'uses': list(uses),
                  'exclusions': list(exclusions)})

    def put(self, led):
        """Write a whole ledger dict to the temp ledger (a stand-in for a hand edit)."""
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

    def child(self, *args):
        """split_guard's CLI in a child process, through BOOT: the child gets this test's temp dir by argv."""
        return subprocess.run([sys.executable, '-I', '-B', '-c', BOOT, HERE, self.tmp, *args],
                              env=dict(os.environ, CHARGEN_LEDGER=self.ledger), cwd=self.tmp, capture_output=True,
                              text=True, timeout=120)

    def cli(self, *args):
        """child(), which must open nothing outside the test's temp dir, whatever exit code the test expects."""
        p = self.child(*args)
        self.assertNotIn(OPEN_REFUSED, p.stderr,
                         f'the split_guard CLI {args!r} tried to open a file outside {self.tmp}')
        return p

    def refused(self, fn, *a, **kw):
        """The SplitGuardError message, or a test failure when fn does not refuse."""
        with self.assertRaises(sg.SplitGuardError) as cm:
            fn(*a, **kw)
        return str(cm.exception)

    def stops(self, fn, *a, **kw):
        with self.assertRaises(sg.BlockStop) as cm:
            fn(*a, **kw)
        return str(cm.exception)

    def retires(self, fn, *a, **kw):
        with self.assertRaises(sg.PersonRetired) as cm:
            fn(*a, **kw)
        return str(cm.exception)

    def unchanged(self, fn, *a, **kw):
        """fn refuses (SplitGuardError) and the ledger file is byte for byte as before."""
        before = _sha(self.ledger)
        msg = self.refused(fn, *a, **kw)
        self.assertEqual(_sha(self.ledger), before, 'a refused call wrote the ledger')
        return msg

    def others_work(self):
        """F4: people outside a block with a fault are not refused because of it."""
        self.assertEqual(sg.check_use('dev042', 'dev')['block'], 'dev000-dev299')
        self.assertEqual(sg.check_use('gen010', 'r_run')['block'], 'gen000-gen049')
        self.assertIsNone(sg.check_use('trn499999', 'train'))
        self.assertEqual(len(sg.admitted('gen450-gen549')), 50)


class TestIsolation(LedgerCase):
    def test_every_path_is_the_temp_ledger(self):
        self.assertEqual(sg.LEDGER, self.ledger)
        self.assertEqual(os.environ['CHARGEN_LEDGER'], self.ledger)
        self.assertFalse(os.path.exists(os.path.join(_BASE, 'no_ledger_here')))
        self.assertEqual(len(sg.admitted(R2TEST)), 250)          # the default path reads the temp ledger
        sg.refuse('gen060', 'adult_screen', 'isolation test')    # and writes it
        self.assertEqual([e['pid'] for e in self.raw()['exclusions']], ['gen060'])

    def test_cli_uses_chargen_ledger(self):
        def cli(*args):
            p = self.cli(*args)
            self.assertEqual(p.returncode, 0, p.stderr)
            return p.stdout
        lines = cli('--admitted', R2TEST, '--refuse', 'gen060', '--reason', 'adult_screen', '--source', 'cli',
                    '--replacement', 'gen060').splitlines()             # main() lists before it refuses
        out = json.loads(lines[0])
        self.assertEqual((out['n'], out['ids'][0], out['ids'][-1]), (250, 'gen050', 'gen299'))
        self.assertEqual(lines[1:], ['REFUSED gen060 place -> gen300', 'PLACE gen060 -> gen300'])
        self.assertIn('OK gen300 r_run', cli('--check', 'gen300', '--purpose', 'r_run'))
        self.assertEqual([e['pid'] for e in self.raw()['exclusions']], ['gen060'])

    def test_the_cli_guard_refuses_a_path_outside(self):
        """BOOT guards the child's opens: a cells file outside the temp dir (one that does not exist, so nothing could
        be read) is refused before it is opened, reported on stderr, exit 97; one inside is opened (and not found)."""
        outside = os.path.join(HERE, 'no_such_cells.json')
        self.assertFalse(os.path.exists(outside))
        p = self.child('--admitted', R2TEST, '--cells', outside)
        self.assertEqual(p.returncode, 97, p.stderr)
        self.assertIn(f'{OPEN_REFUSED} {outside!r}', p.stderr.splitlines())
        self.assertNotIn('FileNotFoundError', p.stderr)        # refused before the open, not after it failed
        self.assertFalse(os.path.exists(outside))
        p = self.child('--admitted', R2TEST, '--cells', os.path.join(self.tmp, 'no_such_cells.json'))
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertIn('FileNotFoundError', p.stderr)
        self.assertNotIn(OPEN_REFUSED, p.stderr)

    def test_cli_check_names_the_block(self):
        """X13: --block reaches check_use; a shell caller that names the wrong trn block gets exit 1."""
        p = self.cli('--check', 'trn100007', '--purpose', 'train', '--block', SFT)
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn('not in trn000000-trn099999', p.stderr)
        p = self.cli('--check', 'trn100007', '--purpose', 'train', '--block', RL)
        self.assertEqual((p.returncode, p.stdout.split()), (0, ['OK', 'trn100007', 'train', RL]), p.stderr)

    @needs_file('photoreal/block_ledger.json', 'the person-block ledger')
    def test_the_real_ledger_validates(self):
        with open(REAL_LEDGER) as f:
            content = json.load(f)                               # read only; the guard works on the temp copy
        with open(self.ledger, 'w') as f:
            json.dump(content, f)
        self.assertIsNotNone(sg._load(self.ledger))
        self.assertEqual(sg.check_use('dev042', 'dev')['block'], 'dev000-dev299')
        self.assertEqual(sg.admitted('gen000-gen049'), ids('gen', range(50)))
        self.assertEqual(sg.admitted('dev000-dev299'), ids('dev', range(300)))
        self.assertEqual(len(sg.admitted('dev700-dev799')), 100)  # its claim (2026-11-09) recorded no use_n: none
        self.assertIn('U4', self.stops(sg.refuse, 'gen007', 'adult_screen', 'copy'))   # no on_refusal yet: stop


class TestAdmitted(LedgerCase):
    def test_first_use_n_ids_in_id_order(self):
        self.assertEqual(sg.admitted(R2TEST), ids('gen', range(50, 300)))
        self.assertEqual(sg.admitted(RL)[:3], ['trn100000', 'trn100001', 'trn100002'])
        self.assertEqual(len(sg.admitted(RL)), 1000)
        self.assertEqual(sg.admitted(R5FRESH), ids('gen', range(350, 400)))

    def test_registered_exclusions_are_skipped(self):
        self.write(PLAN, [excl('gen060', R2TEST, replacement='gen300'), excl('gen310', R2TEST),
                          excl('gen100', R2TEST, replacement='gen301')])
        want = [k for k in range(50, 350) if k not in (60, 100, 310)][:250]
        self.assertEqual(sg.admitted(R2TEST), ids('gen', want))
        self.assertEqual(want[-2:], [300, 301])

    def test_test_blocks_without_use_n_have_no_spares(self):
        self.assertEqual(sg.admitted('gen000-gen049'), ids('gen', range(50)))
        self.assertEqual(len(sg.admitted('dev3600-dev3999')), 400)
        self.write(PLAN, [excl('gen007', 'gen000-gen049'), excl('dev3700', 'dev3600-dev3999')])
        self.assertEqual(sg.admitted('gen000-gen049'), ids('gen', [k for k in range(50) if k != 7]))   # retire
        self.assertIn('no spares', self.stops(sg.admitted, 'dev3600-dev3999'))       # on_refusal "stop", the default
        self.write(G3, [excl('gen007', 'gen000-gen049', blocks=G3)])                 # today's entry: no on_refusal
        self.assertIn('U4', self.stops(sg.admitted, 'gen000-gen049'))

    def test_open_blocks_list_every_admitted_id(self):
        blocks = PLAN + [blk('trn200000-trn200099', 'training')]
        self.write(blocks, [excl('dev010', 'dev000-dev299', blocks=blocks),
                            excl('trn200005', 'trn200000-trn200099', blocks=blocks)])
        self.assertEqual(sg.admitted('dev000-dev299'), ids('dev', [k for k in range(300) if k != 10]))
        self.assertEqual(len(sg.admitted('trn200000-trn200099')), 99)
        self.assertIn('dev010: refused (adult_screen', self.refused(sg.check_use, 'dev010', 'dev'))
        self.assertIn('trn200005: refused (adult_screen', self.refused(sg.check_use, 'trn200005', 'train'))
        self.assertEqual(sg.check_use('dev011', 'dev')['block'], 'dev000-dev299')
        self.assertIsNone(sg.replacement('dev010'))                          # an open block has no places

    def test_blocks_without_a_list_are_refused(self):
        self.refused(sg.admitted, 'gen1000-gen1999')             # reserve
        self.refused(sg.admitted, 'gen050-gen099')               # not declared
        self.write(PLAN + [blk('gen700-gen799', 'validation', use_n=10)])
        self.refused(sg.admitted, 'gen700-gen799')               # a kind the guard does not know

    def test_cells(self):
        self.assertIn('cell_keys', self.refused(sg.admitted, SFT))                      # cells needed
        self.assertIn('no cell_keys', self.refused(sg.admitted, R2TEST, cells=cell))   # and only where declared
        self.assertEqual(sg.admitted(SFT, cells=cell), ids('trn', range(2500)))
        table = {sg.format_id('trn', k): cell(sg.format_id('trn', k)) for k in range(10000)}
        self.assertEqual(sg.admitted(SFT, cells=table), ids('trn', range(2500)))
        sg.refuse('trn000007', 'adult_screen', 'TS4 fixture', cells=cell)
        self.assertEqual(sg.admitted(SFT, cells=table), sg.admitted(SFT, cells=cell))
        self.refused(sg.admitted, SFT, cells={k: v for k, v in table.items() if k != 'trn000007'})   # refused id
        self.refused(sg.admitted, SFT, cells={k: v for k, v in table.items() if k < 'trn002500'})   # spares scanned
        self.refused(sg.admitted, SFT, cells={f'trn{int(k[3:])}': v for k, v in table.items()})    # not canonical
        self.refused(sg.admitted, SFT, cells=lambda pid: {'light': 'soft'})                             # keys missing
        self.refused(sg.admitted, SFT, cells=lambda pid: dict(cell(pid), tone=True))               # not str/int

    def test_matches_the_definition_on_random_refusals(self):
        """Random blocks, cells and refusals, refused through refuse() in a random order; the list equals the
        definition (which does not depend on the order), or the block stops exactly when the definition runs short."""
        rng = random.Random(4)
        for trial in range(30):
            size = rng.randint(4, 40)
            use_n = rng.randint(1, size)
            name = f'gen600-gen{600 + size - 1}'
            celled = trial % 2 == 0
            groups = rng.sample('wxyz', rng.randint(1, 4))
            table = {sg.format_id('gen', k): {'group': rng.choice(groups)} for k in range(600, 600 + size)}
            b = blk(name, 'r_run_test', use_n=use_n, **({'cell_keys': ['group']} if celled else {}))
            refused = rng.sample(range(600, 600 + size), rng.randint(0, size))
            self.write(PLAN[:3] + [b])
            for k in refused:
                try:
                    sg.refuse(sg.format_id('gen', k), 'adult_screen', f'trial {trial}', cells=table if celled else None)
                except sg.BlockStop:
                    pass                                      # recorded all the same
            self.assertEqual(len(self.raw()['exclusions']), len(refused))
            want = ref_list(600, 600 + size - 1, use_n, set(refused),
                            (lambda k: table[sg.format_id('gen', k)]['group']) if celled else None)
            if want is None:
                self.stops(sg.admitted, name, cells=table if celled else None)
            else:
                self.assertEqual(sg.admitted(name, cells=table if celled else None), ids('gen', want), f'trial {trial}')


class TestReplacement(LedgerCase):
    def test_next_admitted_spare_then_its_own(self):
        self.assertEqual(sg.refuse('gen060', 'adult_screen', 'screen run 1'), 'gen300')
        self.assertEqual(sg.admitted(R2TEST), ids('gen', [k for k in range(50, 301) if k != 60]))
        self.assertEqual(sg.refuse('gen300', 'adult_screen', 'screen run 2'), 'gen301')
        self.assertEqual(sg.replacement('gen060'), 'gen301')
        self.assertEqual(sg.replacement('gen300'), 'gen301')
        self.refused(sg.replacement, 'gen301')                   # never refused
        self.refused(sg.replacement, 'gen061')

    def test_a_refused_spare_holds_no_place(self):
        self.assertIsNone(sg.refuse('gen300', 'face_overlap', 'G13a face table'))
        self.assertIsNone(sg.replacement('gen300'))
        self.assertEqual(sg.admitted(R2TEST), ids('gen', range(50, 300)))
        self.assertEqual(sg.refuse('gen061', 'adult_screen', 'screen'), 'gen301')    # gen300 is skipped

    def test_same_cell_and_the_cell_counts_hold(self):
        def cf(k):
            return tuple(cell(sg.format_id('trn', k)).values())
        nominal = collections.Counter(cf(k) for k in range(2500))
        refused = set()
        for pid in ('trn000010', 'trn000011', 'trn001999', 'trn002499'):
            before = set(sg.admitted(SFT, cells=cell))
            new = sg.refuse(pid, 'adult_screen', 'screen', cells=cell)
            k = sg.parse_id(pid)[1]
            refused.add(k)
            want = next(j for j in range(2500, 100000)
                        if cf(j) == cf(k) and j not in refused and sg.format_id('trn', j) not in before)
            self.assertEqual(new, sg.format_id('trn', want))       # the next admitted spare of the same cell
        lst = sg.admitted(SFT, cells=cell)
        self.assertEqual(collections.Counter(cf(sg.parse_id(p)[1]) for p in lst), nominal)
        self.assertEqual(lst, ids('trn', ref_list(0, 99999, 2500, refused, cf)))

    def test_chain_inside_a_cell(self):
        x = 'trn000005'
        y = sg.refuse(x, 'adult_screen', 'screen', cells=cell)
        z = sg.refuse(y, 'adult_screen', 'screen', cells=cell)
        self.assertEqual(cell(z), cell(x))
        self.assertLess(sg.parse_id(y)[1], sg.parse_id(z)[1])
        self.assertEqual(sg.replacement(x, cells=cell), z)
        self.assertEqual(sg.replacement(y, cells=cell), z)
        self.assertEqual(self.raw()['exclusions'][0]['cell'], {k: cell(x)[k] for k in CELL_KEYS})
        self.assertEqual([e['replacement'] for e in self.raw()['exclusions']], [y, z])

    def test_the_recorded_cell_is_checked(self):
        sg.refuse('trn000005', 'adult_screen', 'screen', cells=cell)
        moved = lambda pid: dict(cell(pid), tone='T9') if pid == 'trn000005' else cell(pid)   # noqa: E731
        self.assertIn('recorded', self.refused(sg.admitted, SFT, cells=moved))

    def test_exhaustion_stops_and_is_recorded(self):
        a, b2 = 'gen600-gen609', 'gen610-gen619'
        self.write([blk(a, 'r_run_test', use_n=5), blk(b2, 'r_run_test', use_n=5)])
        for k in range(600, 605):
            self.assertEqual(sg.refuse(f'gen{k}', 'adult_screen', 'screen'), f'gen{k + 5}')
        self.assertIn('ran out', self.stops(sg.refuse, 'gen605', 'adult_screen', 'screen'))
        self.assertEqual(len(self.raw()['exclusions']), 6)       # the refusal is recorded, then the stop
        self.assertIsNone(self.raw()['exclusions'][5]['replacement'])
        self.stops(sg.admitted, a)
        self.stops(sg.check_use, 'gen606', 'r_run')
        self.stops(sg.replacement, 'gen600')
        self.stops(sg.refuse, 'gen607', 'adult_screen', 'screen')
        self.assertEqual(sg.admitted(b2), ids('gen', range(610, 615)))

    def test_a_stop_is_not_a_refusal(self):
        for exc in (sg.BlockStop, sg.PersonRetired):
            self.assertFalse(issubclass(exc, sg.SplitGuardError))
        self.assertFalse(issubclass(sg.PersonRetired, sg.BlockStop) or issubclass(sg.BlockStop, sg.PersonRetired))
        self.write(G3)                                                # gen000-gen049 as in today's ledger
        self.stops(sg.refuse, 'gen007', 'adult_screen', 'screen')    # recorded, then stop

        def skip_refused_build(pids):
            out = []
            for p in pids:
                try:
                    sg.check_use(p, 'r_run')
                except sg.SplitGuardError:
                    continue
                out.append(p)
            return out
        self.stops(skip_refused_build, ids('gen', range(50)))

    def test_every_test_kind_without_use_n_stops_by_default(self):
        """X02/X03: a refusal in a release block, or in an r_run_once block without use_n, stops the block (tool_test
        and r_run_test: test_test_blocks_without_use_n_have_no_spares)."""
        self.write(G3 + [blk('gen700-gen799', 'r_run_once')])
        rel = sg.claim('dev1200-dev2399', 'G17:A', 'G17')['run']
        self.assertIn('no spares', self.stops(sg.refuse, 'dev1300', 'adult_screen', 'screen'))
        self.stops(sg.check_use, 'dev1301', 'release', 'G17:A', run=rel)
        self.stops(sg.admitted, 'dev1200-dev2399')
        self.assertEqual(len(sg.admitted('dev2400-dev3599')), 1200)      # the other release block is untouched
        once = sg.claim('gen700-gen799', 'R5:fresh', 'R5')['run']
        self.assertIn('no spares', self.stops(sg.refuse, 'gen705', 'adult_screen', 'screen'))
        self.stops(sg.check_use, 'gen706', 'r_run', 'R5:fresh', run=once)
        self.stops(sg.admitted, 'gen700-gen799')
        self.assertEqual([e['pid'] for e in self.raw()['exclusions']], ['dev1300', 'gen705'])

    def test_refusal_rules(self):
        for reason in ('reward', 'low_gain', 'do_nothing', 'review', '', None):
            self.unchanged(sg.refuse, 'gen060', reason, 'x')
        self.unchanged(sg.refuse, 'gen060', 'adult_screen', '  ')
        self.unchanged(sg.refuse, 'gen2000', 'adult_screen', 'x')            # in no block
        self.unchanged(sg.refuse, 'trn300000', 'adult_screen', 'x')          # trn outside every block
        self.unchanged(sg.refuse, 'trn500000', 'adult_screen', 'x')          # beyond the trn space
        self.unchanged(sg.refuse, 'trn000005', 'adult_screen', 'x')          # cells needed
        self.unchanged(sg.refuse, 'trn000005', 'adult_screen', 'x', cells={'trn000006': cell('trn000006')})
        self.unchanged(sg.refuse, 'trn000005', 'adult_screen', 'x', cells={'trn000005': cell('trn000005')})  # spares
        self.unchanged(sg.refuse, 'gen060', 'adult_screen', 'x', cells=cell)  # no cell_keys here
        blocks_before, uses_before = self.raw()['blocks'], self.raw()['uses']
        self.assertEqual(sg.refuse('gen60', 'adult_screen', 'screen run 3', note='n'), 'gen300')
        self.unchanged(sg.refuse, 'gen060', 'face_overlap', 'x')             # refused once
        e = self.raw()['exclusions'][0]
        self.assertEqual({k: e[k] for k in ('pid', 'block', 'reason', 'source', 'note')},
                         {'pid': 'gen060', 'block': R2TEST, 'reason': 'adult_screen', 'source': 'screen run 3',
                          'note': 'n'})
        self.assertEqual((self.raw()['blocks'], self.raw()['uses']), (blocks_before, uses_before))

    def test_check_use_refuses_refused_people_and_spares(self):
        self.write([blk('gen600-gen619', 'r_run_test', use_n=10), blk('gen620-gen629', 'r_run_test', use_n=10)])
        sg.refuse('gen603', 'adult_screen', 'screen')
        sg.refuse('gen611', 'face_overlap', 'faces')
        lst = set(sg.admitted('gen600-gen619'))
        for k in range(600, 620):
            pid = f'gen{k}'
            if pid in lst:
                self.assertEqual(sg.check_use(pid, 'r_run')['block'], 'gen600-gen619')
            else:
                self.assertRegex(self.refused(sg.check_use, pid, 'r_run'), 'refused|spare')
        self.assertEqual(sorted(lst), ids('gen', [600, 601, 602] + list(range(604, 610)) + [610]))


class TestRetire(LedgerCase):
    """U4 (a) (the user) and ruling R1: under on_refusal "retire" a failing test person is retired and the
    block keeps working; "stop", the default, stops the block."""

    def test_u4_a_failing_test_person_is_retired(self):
        self.assertIn('retired', self.retires(sg.refuse, 'gen049', 'adult_screen', 'G14 run 1'))
        e = self.raw()['exclusions']
        self.assertEqual([(x['pid'], x['replacement']) for x in e], [('gen049', None)])      # recorded, no replacement
        self.assertEqual(sg.admitted('gen000-gen049'), ids('gen', range(49)))   # n = 49; the runner scales the bars
        self.assertEqual(sg.check_use('gen010', 'r_run')['block'], 'gen000-gen049')
        self.assertEqual(sg.check_use('gen048', 'r_run')['block'], 'gen000-gen049')
        self.assertIn('gen049: retired from gen000-gen049', self.refused(sg.check_use, 'gen049', 'r_run'))
        self.assertIsNone(sg.replacement('gen049'))                             # nobody takes its place
        self.assertIn('retired', self.retires(sg.refuse, 'gen007', 'adult_screen', 'G14 run 2'))   # once per person
        self.assertEqual(sg.admitted('gen000-gen049'), ids('gen', [k for k in range(49) if k != 7]))
        self.unchanged(sg.refuse, 'gen049', 'adult_screen', 'again')            # refused once
        self.assertEqual(sg.admitted(R2TEST), ids('gen', range(50, 300)))       # R2-test's list is untouched
        for purpose in ('train', 'dev', 'test'):
            self.refused(sg.check_use, 'gen010', purpose)                       # still the R-run test set
        self.assertEqual(len(self.raw()['exclusions']), 2)

    def test_stop_is_the_default(self):
        stop = [dict(b, on_refusal='stop') if b['block'] == 'gen000-gen049' else b for b in G3]
        for label, blocks in (('none (today)', G3), ('"stop"', stop)):
            with self.subTest(on_refusal=label):
                self.write(blocks)
                self.assertIn('U4', self.stops(sg.refuse, 'gen049', 'adult_screen', 'screen'))
                self.assertEqual([e['pid'] for e in self.raw()['exclusions']], ['gen049'])
                self.stops(sg.admitted, 'gen000-gen049')
                self.stops(sg.check_use, 'gen010', 'r_run')
                self.stops(sg.replacement, 'gen049')
                self.stops(sg.refuse, 'gen007', 'adult_screen', 'screen')        # recorded all the same
                self.assertEqual(len(self.raw()['exclusions']), 2)

    def test_on_refusal_entries(self):
        for bad in ('replace', 'Retire', '', True, ['retire']):
            with self.subTest(on_refusal=bad):
                self.write(PLAN + [blk('gen700-gen799', 'r_run_test', on_refusal=bad)])
                self.refused(sg.check_use, 'dev042', 'dev')                      # structural: refuses every use
        self.write(PLAN + [blk('gen700-gen799', 'r_run_test', use_n=10, on_refusal='retire')])
        self.assertIn('on_refusal', self.refused(sg.check_use, 'dev042', 'dev'))     # only without use_n
        self.write(PLAN + [blk('gen700-gen799', 'development', on_refusal='retire'),
                           blk('trn200000-trn200099', 'training', on_refusal='stop')])
        self.others_work()                                                       # a kind is checked at use
        self.assertIn('on_refusal', self.refused(sg.check_use, 'gen705', 'dev'))
        self.assertIn('on_refusal', self.refused(sg.check_use, 'trn200005', 'train'))
        self.unchanged(sg.refuse, 'gen705', 'adult_screen', 'x')

    def test_retire_in_a_claimed_single_use_block(self):
        t, name = 'R5:fresh', 'gen700-gen799'
        self.write(PLAN + [blk(name, 'r_run_once', on_refusal='retire')])
        run = sg.claim(name, t, 'R5')['run']
        self.retires(sg.refuse, 'gen705', 'adult_screen', 'screen')
        self.assertEqual(sg.check_use('gen706', 'r_run', t, run=run)['block'], name)
        self.assertIn('retired', self.refused(sg.check_use, 'gen705', 'r_run', t, run=run))
        self.assertEqual(len(sg.admitted(name)), 99)
        sg.close(name, t, run)
        self.unchanged(sg.refuse, 'gen706', 'adult_screen', 'late')             # its list is final

    def test_on_refusal_does_not_freeze(self):
        """A change only switches a block between stopping and retiring (R2d may set "retire" after a stop); it never
        puts anyone on the list."""
        self.write(G3)
        self.stops(sg.refuse, 'gen007', 'adult_screen', 'screen')
        self.edit_block('gen000-gen049', on_refusal='retire')
        self.assertEqual(sg.admitted('gen000-gen049'), ids('gen', [k for k in range(50) if k != 7]))
        self.assertIn('retired', self.refused(sg.check_use, 'gen007', 'r_run'))
        self.edit_block('gen000-gen049', on_refusal='stop')
        self.stops(sg.check_use, 'gen010', 'r_run')

    def test_cli_refuse_reports_a_retirement(self):
        p = self.cli('--refuse', 'gen007', '--reason', 'adult_screen', '--source', 'cli')
        self.assertEqual(p.returncode, 1, p.stdout)
        self.assertIn('PersonRetired', p.stderr)
        self.assertEqual([e['pid'] for e in self.raw()['exclusions']], ['gen007'])
        self.assertEqual(json.loads(self.cli('--admitted', 'gen000-gen049').stdout)['n'], 49)


class TestFixedByTheLedger(LedgerCase):
    """Ruling R2 (F2; implementer open question 4): refuse() records who took the place, with the block's use_n and
    cell_keys; a use that derives another place, or a block whose use_n or cell_keys changed after a refusal or a
    claim, is refused (fail closed), and only for that block (F4)."""

    def test_refuse_records_the_place_the_cells_and_the_settings(self):
        new = sg.refuse('trn000005', 'adult_screen', 's', cells=cell)        # replaced inside its cell
        self.assertEqual(sg.refuse('gen060', 'adult_screen', 's'), 'gen300')  # replaced
        self.assertIsNone(sg.refuse('gen310', 'adult_screen', 's'))          # a spare: held no place
        self.assertIsNone(sg.refuse('dev010', 'face_overlap', 's'))          # an open block
        self.retires(sg.refuse, 'gen007', 'adult_screen', 's')               # retired
        fixed = ('pid', 'block', 'reason', 'source', 'note', 'date')
        rec = {e['pid']: {k: v for k, v in e.items() if k not in fixed} for e in self.raw()['exclusions']}
        c5 = {x: cell('trn000005')[x] for x in CELL_KEYS}
        self.assertEqual(rec, {
            'trn000005': {'cell': c5, 'use_n': 2500, 'cell_keys': CELL_KEYS, 'replacement': new,
                          'replacement_cell': c5},
            'gen060': {'use_n': 250, 'cell_keys': None, 'replacement': 'gen300'},
            'gen310': {'use_n': 250, 'cell_keys': None, 'replacement': None},
            'dev010': {'use_n': None, 'cell_keys': None, 'replacement': None},
            'gen007': {'use_n': None, 'cell_keys': None, 'replacement': None}})
        sg.claim(R5FRESH, 'R5:fresh', 'R5')
        self.assertEqual({k: self.raw()['uses'][0][k] for k in ('use_n', 'cell_keys')},
                         {'use_n': 50, 'cell_keys': None})

    def test_cells_that_move_a_replacement_are_refused(self):
        """The reviewer's probe P2: two cell maps that agree on the refused person but not on its replacement."""
        name = 'trn000000-trn000099'
        self.write([blk(name, 'training', use_n=10, cell_keys=['g'])])
        a = {sg.format_id('trn', k): {'g': 'x' if k % 2 == 0 else 'y'} for k in range(100)}
        b = dict(a, trn000010={'g': 'y'})       # moves the spare that took the place to another cell
        d = dict(a, trn000050={'g': 'y'})       # differs only on a spare that no place reaches
        self.assertEqual(sg.refuse('trn000002', 'adult_screen', 'P2', cells=a), 'trn000010')
        self.assertEqual(self.raw()['exclusions'][0]['replacement_cell'], {'g': 'x'})
        self.assertEqual(sg.admitted(name, cells=d), sg.admitted(name, cells=a))
        for fn, args in ((sg.admitted, (name,)), (sg.check_use, ('trn000010', 'train')),
                         (sg.check_use, ('trn000001', 'train')), (sg.replacement, ('trn000002',))):
            with self.subTest(call=fn.__name__, args=args):
                self.assertIn("records 'trn000010'", self.refused(fn, *args, cells=b))
        self.unchanged(sg.refuse, 'trn000004', 'adult_screen', 'P2', cells=b)
        self.assertEqual(sg.refuse('trn000004', 'adult_screen', 'P2', cells=a), 'trn000012')

    def test_use_n_and_cell_keys_freeze_after_a_refusal(self):
        sg.refuse('gen060', 'adult_screen', 's')                       # R2-test (use_n 250)
        sg.refuse('trn100005', 'adult_screen', 's')                    # RL (no cell_keys)
        sg.refuse('trn000005', 'adult_screen', 's', cells=cell)        # SFT (cell_keys)
        good = self.raw()
        for name, change, (pid, purpose, other) in (
                (R2TEST, {'use_n': 260}, ('gen100', 'r_run', 'gen101')),
                (R2TEST, {'use_n': 240}, ('gen100', 'r_run', 'gen101')),
                (RL, {'cell_keys': CELL_KEYS}, ('trn100007', 'train', 'trn100008')),        # F4's case
                (SFT, {'cell_keys': ['light', 'age', 'tone']}, ('trn000007', 'train', 'trn000008')),
                (SFT, {'cell_keys': None}, ('trn000007', 'train', 'trn000008')),
                (SFT, {'use_n': 2400}, ('trn000007', 'train', 'trn000008'))):
            with self.subTest(block=name, change=change):
                self.put(good)
                self.edit_block(name, **change)
                cells = cell if next(x for x in self.raw()['blocks'] if x['block'] == name).get('cell_keys') else None
                self.assertIn('freeze', self.refused(sg.admitted, name, cells=cells))
                self.assertIn('freeze', self.refused(sg.check_use, pid, purpose, cells=cells))
                self.unchanged(sg.refuse, other, 'adult_screen', 's', cells=cells)
                self.others_work()

    def test_a_claim_freezes_use_n_and_cell_keys(self):
        t = 'R5:fresh'
        run = sg.claim(R5FRESH, t, 'R5')['run']
        self.edit_block(R5FRESH, use_n=60)
        self.assertIn('freeze', self.refused(sg.check_use, 'gen360', 'r_run', t, run=run))
        self.unchanged(sg.refuse, 'gen361', 'adult_screen', 's')
        self.others_work()
        self.edit_block(R5FRESH, use_n=50)
        self.assertEqual(sg.check_use('gen360', 'r_run', t, run=run)['block'], R5FRESH)
        # a claim made before TS4 (like the real ledger's 2026-11-09 claims) recorded neither, which counts as none
        legacy = {'block': 'dev3600-dev3999', 'test': 'G7:B', 'milestone': 'G7', 'note': '', 'date': 'x',
                  'run_sha256': sg._run_hash('r1'), 'closed': None}
        self.write(PLAN, uses=[legacy])
        self.assertEqual(sg.check_use('dev3700', 'test', 'G7:B', run='r1')['block'], 'dev3600-dev3999')
        self.edit_block('dev3600-dev3999', use_n=300)
        self.assertIn('freeze', self.refused(sg.check_use, 'dev3700', 'test', 'G7:B', run='r1'))
        # a refusal freezes a block before its claim, and claim() refuses a block whose use_n changed since
        self.write(PLAN)
        sg.refuse('gen460', 'adult_screen', 's')
        self.edit_block('gen450-gen549', use_n=40)
        self.assertIn('freeze', self.unchanged(sg.claim, 'gen450-gen549', 'solver:fresh', 'R1'))

    def test_a_reserve_refusal_freezes_the_block_without_use_n(self):
        """A reserve block may refuse ahead of its assignment, but its use_n and cell_keys then freeze at none, so R2d
        assigns them before any refusal."""
        sg.refuse('gen1005', 'face_overlap', 'G13a, ahead of assignment')
        self.edit_block('gen1000-gen1999', kind='r_run_test', use_n=500)
        self.assertIn('freeze', self.refused(sg.admitted, 'gen1000-gen1999'))
        self.edit_block('gen1000-gen1999', use_n=None, on_refusal='retire')
        self.assertEqual(len(sg.admitted('gen1000-gen1999')), 999)

    def test_a_hand_edited_replacement_is_refused(self):
        sg.refuse('gen060', 'adult_screen', 's')       # -> gen300
        sg.refuse('gen310', 'adult_screen', 's')       # a spare: nobody
        self.retires(sg.refuse, 'gen007', 'adult_screen', 's')
        good = self.raw()
        for i, rep, block in ((0, 'gen301', R2TEST), (0, None, R2TEST), (1, 'gen311', R2TEST),
                              (2, 'gen049', 'gen000-gen049')):
            with self.subTest(entry=i, replacement=rep):
                led = copy.deepcopy(good)
                led['exclusions'][i]['replacement'] = rep
                self.put(led)
                self.assertIn('records', self.refused(sg.admitted, block))
                self.unchanged(sg.refuse, 'gen101' if block == R2TEST else 'gen011', 'adult_screen', 's')
                self.assertEqual(sg.check_use('dev042', 'dev')['block'], 'dev000-dev299')    # F4: only its block
                self.assertEqual(len(sg.admitted('gen450-gen549')), 50)
        self.write(G3, [excl('gen007', 'gen000-gen049', blocks=G3, replacement='gen008')])   # a stop records none
        self.assertIn('records', self.refused(sg.admitted, 'gen000-gen049'))


class TestNoReplacementLeavesItsBlock(LedgerCase):
    def test_without_cells(self):
        a, nb = 'gen600-gen609', 'gen610-gen619'
        self.write([blk(a, 'r_run_test', use_n=5), blk(nb, 'r_run_test', use_n=5)])
        order = list(range(600, 610))
        random.Random(1).shuffle(order)
        for k in order:
            try:
                new = sg.refuse(f'gen{k}', 'adult_screen', 'screen')
            except sg.BlockStop:
                break
            if new is not None:
                self.assertTrue(600 <= sg.parse_id(new)[1] <= 609, f'{new} left its block')
            self.assertEqual(sg.admitted(nb), ids('gen', range(610, 615)))
        else:
            self.fail('the block never stopped')
        self.stops(sg.admitted, a)

    def test_with_cells_the_next_seed_in_the_cell_is_not_taken(self):
        a, nb = 'gen600-gen609', 'gen610-gen619'
        grp = {**{f'gen{k}': {'group': 'x' if k % 2 else 'y'} for k in range(600, 620)}, 'gen610': {'group': 'x'}}
        self.write([blk(a, 'r_run_test', use_n=6, cell_keys=['group']),
                    blk(nb, 'r_run_test', use_n=6, cell_keys=['group'])])
        got = [sg.refuse(f'gen{k}', 'adult_screen', 'screen', cells=grp) for k in (601, 603)]
        self.assertEqual(got, ['gen607', 'gen609'])               # the cell-x spares of the block
        msg = self.stops(sg.refuse, 'gen605', 'adult_screen', 'screen', cells=grp)
        self.assertIn("{'group': 'x'}", msg)
        self.assertIn('gen610', sg.admitted(nb, cells=grp))       # gen610 (cell x, admitted) was not taken
        self.assertEqual(sg.check_use('gen610', 'r_run', cells=grp)['block'], nb)

    def test_sft_never_borrows_from_rl(self):
        sft, rl = 'trn000000-trn000019', 'trn000020-trn000039'
        grp = {sg.format_id('trn', k): {'group': 'x' if k in (3, 12, 20, 21) else 'y'} for k in range(40)}
        self.write([blk(sft, 'training', use_n=10, cell_keys=['group']), blk(rl, 'training', use_n=10)])
        self.assertEqual(sg.refuse('trn000003', 'adult_screen', 's', cells=grp), 'trn000012')
        self.stops(sg.refuse, 'trn000012', 'adult_screen', 's', cells=grp)    # trn000020 is the RL block's
        self.assertEqual(sg.admitted(rl), ids('trn', range(20, 30)))

    def test_random_layouts(self):
        """Three adjacent blocks, random sizes, use_n and cells; every id refused in a random order through refuse().
        Each replacement is a spare of the refused person's own block and cell; each list equals the definition after
        every refusal; a block stops exactly when the definition runs short, and its neighbours never change."""
        rng = random.Random(13)
        for trial in range(6):
            lo, blocks, layout = 600, [], []
            for i in range(3):
                size = rng.randint(3, 12)
                use_n = rng.randint(1, size)
                name = f'gen{lo}-gen{lo + size - 1}'
                keys = ['group'] if rng.random() < 0.5 else None
                blocks.append(blk(name, 'r_run_test', use_n=use_n, **({'cell_keys': keys} if keys else {})))
                layout.append((name, lo, lo + size - 1, use_n, keys))
                lo += size
            grp = {f'gen{k}': {'group': rng.choice('xy')} for k in range(600, lo)}
            self.write(blocks)
            current = {x[0]: sg.admitted(x[0], cells=grp if x[4] else None) for x in layout}
            stopped, refused = set(), set()

            def want(x):
                name, olo, ohi, ouse, okeys = x
                cf = (lambda kk: grp[f'gen{kk}']['group']) if okeys else None
                return ref_list(olo, ohi, ouse, {r for r in refused if olo <= r <= ohi}, cf)
            for k in rng.sample(range(600, lo), lo - 600):
                x = next(x for x in layout if x[1] <= k <= x[2])
                name, blo, bhi, use_n, keys = x
                if name in stopped:
                    continue
                before = current[name]
                try:
                    new = sg.refuse(f'gen{k}', 'adult_screen', 'screen', cells=grp if keys else None)
                except sg.BlockStop:
                    stopped.add(name)
                    refused.add(k)
                    self.assertIsNone(want(x), f'trial {trial}: {name} stopped with spares left')
                    continue
                refused.add(k)
                if f'gen{k}' in before:
                    self.assertIsNotNone(new)
                    nk = sg.parse_id(new)[1]
                    self.assertTrue(blo <= nk <= bhi, f'trial {trial}: {new} left {name}')
                    self.assertNotIn(new, before)
                    self.assertNotIn(nk, refused)
                    if keys:
                        self.assertEqual(grp[new], grp[f'gen{k}'])
                else:
                    self.assertIsNone(new)
                current[name] = sg.admitted(name, cells=grp if keys else None)
                self.assertEqual(current[name], ids('gen', want(x)), f'trial {trial}')
            for x in layout:                                    # the end state of every block
                if want(x) is None:
                    self.stops(sg.admitted, x[0], cells=grp if x[4] else None)
                else:
                    self.assertEqual(sg.admitted(x[0], cells=grp if x[4] else None), ids('gen', want(x)))


class TestNamedTrnBlocks(LedgerCase):
    def test_sft_vs_rl(self):
        self.assertEqual(sg.check_use('trn000123', 'train', block=SFT, cells=cell)['block'], SFT)
        self.assertEqual(sg.check_use('trn100005', 'train', block=RL)['block'], RL)
        self.assertEqual(sg.check_use('trn000123', 'dev', block=SFT, cells=cell)['block'], SFT)
        self.assertIn('not in trn000000-trn099999', self.refused(sg.check_use, 'trn100005', 'train', block=SFT))
        self.refused(sg.check_use, 'trn000123', 'train', block=RL, cells=cell)
        for purpose in ('test', 'release', 'r_run'):
            self.refused(sg.check_use, 'trn100005', purpose, block=RL)

    def test_the_named_block_must_be_declared(self):
        self.refused(sg.check_use, 'trn100005', 'train', block='trn200000-trn299999')
        self.write(G3)                                           # no trn blocks yet: a builder that names one stops
        self.assertIn('not declared', self.refused(sg.check_use, 'trn000123', 'train', block=SFT))
        self.assertIsNone(sg.check_use('trn000123', 'train'))     # the G3 behaviour without block= is unchanged
        self.refused(sg.check_use, 'trn000123', 'train', cells=cell)
        self.refused(sg.check_use, 'gen007', 'r_run', block=R2TEST)

    def test_spares_and_cells_in_trn_blocks(self):
        self.refused(sg.check_use, 'trn000005', 'train')                       # SFT declares cell_keys
        self.assertIn('spare', self.refused(sg.check_use, 'trn002600', 'train', cells=cell))
        self.assertIn('spare', self.refused(sg.check_use, 'trn101500', 'train'))
        self.refused(sg.check_use, 'trn100005', 'train', cells=cell)           # RL declares none
        new = sg.refuse('trn000005', 'adult_screen', 'screen', cells=cell)
        self.assertEqual(sg.check_use(new, 'train', block=SFT, cells=cell)['block'], SFT)
        self.assertIn('trn000005: refused (adult_screen', self.refused(sg.check_use, 'trn000005', 'train', block=SFT,
                                                                       cells=cell))

    def test_trn_block_kinds(self):
        self.write(PLAN[:7] + [blk('trn000000-trn000099', 'reserve'), blk('trn000100-trn000199', 'r_run_test'),
                               blk('gen700-gen799', 'training')])
        self.assertIn('reserve', self.refused(sg.check_use, 'trn000005', 'train'))
        self.refused(sg.check_use, 'trn000105', 'train')
        self.refused(sg.check_use, 'gen705', 'train')
        for name in ('trn000000-trn000099', 'trn000100-trn000199', 'gen700-gen799'):
            self.refused(sg.admitted, name)
        self.unchanged(sg.refuse, 'trn000105', 'adult_screen', 'x')          # no list in a trn r_run_test block
        self.unchanged(sg.refuse, 'gen705', 'adult_screen', 'x')             # nor in a gen training block
        self.assertIsNone(sg.refuse('trn000005', 'face_overlap', 'G13a, ahead of assignment'))   # reserve: recorded
        self.assertEqual([e['pid'] for e in self.raw()['exclusions']], ['trn000005'])
        self.refused(sg.check_use, 'trn000005', 'train')                     # and still reserve

    def test_r4_draws_only_from_the_rl_block(self):
        r4 = sg.admitted(RL)[:200]
        for pid in r4:
            sg.check_use(pid, 'train', block=RL)
        self.assertTrue(all(100000 <= sg.parse_id(p)[1] <= 100199 for p in r4))


class TestRunOnce(LedgerCase):
    def test_claim_use_close(self):
        t = 'R5:fresh'
        self.refused(sg.check_use, 'gen360', 'r_run', t, run='0' * 12)        # not claimed yet
        run = sg.claim(R5FRESH, t, 'R5')['run']
        self.assertEqual(sg.check_use('gen360', 'r_run', t, run=run)['block'], R5FRESH)
        for purpose in ('test', 'dev', 'train', 'release'):
            self.refused(sg.check_use, 'gen360', purpose, t, run=run)
        self.refused(sg.check_use, 'gen360', 'r_run', 'R5:other', run=run)
        self.refused(sg.check_use, 'gen360', 'r_run', t)
        self.refused(sg.check_use, 'gen360', 'r_run', t, run='0' * 12)
        self.assertIn('spare', self.refused(sg.check_use, 'gen400', 'r_run', t, run=run))
        self.refused(sg.claim, R5FRESH, 'R5:again', 'R5')
        with open(self.ledger) as f:
            self.assertNotIn(run, f.read())                       # the ledger keeps only the run's sha256
        sg.close(R5FRESH, t, run, note='reported')
        self.refused(sg.check_use, 'gen360', 'r_run', t, run=run)
        self.unchanged(sg.refuse, 'gen361', 'adult_screen', 'late')            # the list is final
        self.refused(sg.claim, R5FRESH, t, 'R5')

    def test_assignment(self):
        self.refused(sg.claim, R5FRESH, 'X', 'R4')                             # assigned to R5
        run = sg.claim('gen450-gen549', 'solver:fresh', 'R1')['run']
        self.assertEqual(sg.check_use('gen460', 'r_run', 'solver:fresh', run=run)['block'], 'gen450-gen549')

    def test_r_run_test_stays_multi_use(self):
        self.refused(sg.claim, R2TEST, 'R3', 'R3')
        self.refused(sg.claim, 'gen000-gen049', 'R1', 'R1')
        self.assertEqual(sg.check_use('gen100', 'r_run')['block'], R2TEST)

    def test_replacement_inside_a_claimed_block(self):
        t = 'R5:fresh'
        run = sg.claim(R5FRESH, t, 'R5')['run']
        self.assertEqual(sg.refuse('gen360', 'adult_screen', 'screen'), 'gen400')
        self.assertEqual(sg.check_use('gen400', 'r_run', t, run=run)['block'], R5FRESH)
        self.assertIn('gen360: refused (adult_screen', self.refused(sg.check_use, 'gen360', 'r_run', t, run=run))


class TestValidation(LedgerCase):
    def bad(self, blocks, exclusions=(), uses=()):
        self.write(blocks, exclusions, uses)
        self.refused(sg.check_use, 'dev042', 'dev')
        self.refused(sg.admitted, 'dev000-dev299')
        self.unchanged(sg.claim, 'dev3600-dev3999', 'G7:B', 'G7')

    def test_malformed_blocks(self):
        dev = PLAN[0]
        for b in (blk('gen300-gen399', 'r_run_test'),                         # overlaps R2-test
                  blk('gen549-gen560', 'r_run_test'),                         # gen450-gen549's last id (X01)
                  blk('gen049-gen049', 'r_run_test'),                         # gen000-gen049's last id (X01)
                  dict(blk('gen700-gen799', 'r_run_test'), hi=789),            # name and range disagree
                  dict(blk('gen700-gen799', 'r_run_test'), block='gen700-gen0799'),
                  dict(dev),                                                   # repeated name
                  blk('gen700-gen799', 'r_run_test', use_n=0), blk('gen700-gen799', 'r_run_test', use_n=101),
                  blk('gen700-gen799', 'r_run_test', use_n=True), blk('gen700-gen799', 'r_run_test', use_n=2.5),
                  blk('gen700-gen799', 'r_run_test', cell_keys=['group']),     # cells need use_n
                  blk('gen700-gen799', 'r_run_test', use_n=5, cell_keys=['g', 'g']),
                  blk('gen700-gen799', 'r_run_test', use_n=5, cell_keys=[]),
                  blk('gen700-gen799', 'r_run_test', use_n=5, cell_keys=[['g']]),
                  blk('trn400000-trn599999', 'training'),                      # beyond the trn space
                  dict(blk('gen700-gen799', 'r_run_test'), split='xyz'),
                  dict(blk('gen700-gen799', 'r_run_test'), lo=800),
                  dict(blk('gen700-gen799', 'r_run_test'), kind=None)):
            with self.subTest(b=b):
                self.bad(PLAN + [b])

    def test_one_id_overlap_at_a_block_boundary(self):
        """X01, G13a's disjointness: blocks that share one id are refused; adjacent blocks are not."""
        self.write([blk('gen050-gen349', 'r_run_test', use_n=250), blk('gen349-gen449', 'r_run_once', use_n=50)])
        self.assertIn('overlap', self.refused(sg.check_use, 'gen100', 'r_run'))
        self.write([blk('gen050-gen349', 'r_run_test', use_n=250), blk('gen350-gen449', 'r_run_once', use_n=50)])
        self.assertEqual(sg.check_use('gen100', 'r_run')['block'], 'gen050-gen349')

    def test_malformed_exclusions(self):
        j = next(k for k in range(2500, 100000) if cell(sg.format_id('trn', k)) == cell('trn000005'))
        good = excl('gen060', R2TEST, replacement='gen300')
        sft = excl('trn000005', SFT, cell, replacement=sg.format_id('trn', j))
        self.write(PLAN, [good, sft])                                         # both are good as they stand
        self.assertEqual(len(sg.admitted(R2TEST)), 250)
        self.assertIn(sg.format_id('trn', j), sg.admitted(SFT, cells=cell))
        flip = dict(sft['cell'], light='hard' if sft['cell']['light'] == 'soft' else 'soft')
        for e in (dict(good, block='gen000-gen049'), dict(good, reason='reward'), dict(good, source=''),
                  dict(good, pid='gen60'), dict(good, pid='gen400'), dict(good, cell={'group': 'x'}),
                  dict(good, pid='dev060'),                                    # another split, inside lo..hi (X04)
                  excl('trn000005', SFT), dict(sft, cell={'light': 'soft'}),
                  dict(sft, cell=dict(cell('trn000005'), light=True)), 'gen060',
                  {k: v for k, v in good.items() if k != 'replacement'},       # what refuse() records is missing
                  {k: v for k, v in good.items() if k != 'use_n'}, {k: v for k, v in good.items() if k != 'cell_keys'},
                  dict(good, use_n='250'), dict(good, use_n=True), dict(good, cell_keys=['g', 'g']),
                  dict(good, replacement='gen30'), dict(good, replacement='gen400'), dict(good, replacement='gen060'),
                  dict(good, replacement='dev300'), dict(good, replacement=300),
                  dict(good, replacement_cell={'g': 'x'}),
                  dict(sft, replacement_cell=flip), {k: v for k, v in sft.items() if k != 'replacement_cell'},
                  dict(sft, replacement=None)):
            with self.subTest(e=e):
                self.bad(PLAN, [e])
        self.bad(PLAN, [good, dict(good, reason='face_overlap')])            # refused twice

    def test_malformed_uses(self):
        for u in ('dev3600-dev3999', {'test': 'G7:B'}, {'block': None}):
            with self.subTest(u=u):
                self.bad(PLAN, uses=[u])

    def test_a_new_kind_refuses_only_its_own_block(self):
        self.write(PLAN + [blk('gen700-gen799', 'validation', use_n=10)])
        self.assertEqual(sg.check_use('dev042', 'dev')['block'], 'dev000-dev299')
        self.refused(sg.check_use, 'gen705', 'r_run')
        self.unchanged(sg.refuse, 'gen705', 'adult_screen', 'x')

    def test_close_refuses_a_malformed_ledger(self):
        """X26: close() validates the ledger first and writes nothing into a malformed one."""
        t = 'G7:B'
        run = sg.claim('dev3600-dev3999', t, 'G7')['run']
        led = self.raw()
        led['blocks'].append(blk('gen300-gen399', 'r_run_test'))             # overlaps R2-test
        self.put(led)
        self.assertIn('overlap', self.unchanged(sg.close, 'dev3600-dev3999', t, run))
        led['blocks'].pop()
        self.put(led)
        self.assertTrue(sg.close('dev3600-dev3999', t, run)['closed'])


if __name__ == '__main__':
    unittest.main()
