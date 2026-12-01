"""Tests for runner/keep_time.py (L1c): the keep-time read protocol, must 5 (a)-(d), the R-2 offer
checks, C13's strata, holds, the keep-window stop and the admit gate.

The real screen (design/primitives/adult_screen/screen.py) runs through its CLI, as keep_time runs it, on temporary
fixture ledgers; the judge is runner/tests/fake_judge.py (lj_adult.py's output format, checked against the screen in
TestFakeJudge); the C13 counter is the real r2/oracle_r2.C13Counter. A few backstop tests swap the screen for a fake
script (FakeScreenCase) to show what keep_time does when a screen answer cannot be read as a decision. No box,
judge, render, model or network.

Every test works in its own temp dir under TMPDIR (never inside the repository); the real ledger
(photoreal/block_ledger.json) is only hashed, and its sha256 must be unchanged after every test. TMPDIR may be any
folder (the default /tmp, /var/tmp, or a D: folder): keep_time's two place checks (S1: the data root on D:, the
journal on the laptop's ext4 disk) are replaced in every KeepCase by fixture checks that take only the test's own
data* and state* folders under its temp folder (never a relaxed default); TestPlaces tests the real checks. The C13
counter's module (r2/oracle_r2.py, through r2_inputs) refuses at import without an LFM3 folder, so the whole file
skips without it: with a temporary HOME, set CHARGEN_LFM3_MODEL to the model folder (default ~/models/lfm3-vl-2b).

  [TMPDIR=<scratch dir>] PYTHONDONTWRITEBYTECODE=1 python -I -B runner/tests/keep_time_test.py [-v]
"""
import datetime
import functools
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REAL_LEDGER = os.path.join(ROOT, 'photoreal', 'block_ledger.json')
PREREG = os.path.join(ROOT, 'design', 'primitives', 'adult_screen', 'PREREG_G14_adult_screen.md')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(path):
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def _under(path, d):
    path, d = os.path.realpath(path), os.path.realpath(d)
    return os.path.commonpath([path, d]) == d


KT = _load('keep_time_under_test', os.path.join(ROOT, 'runner', 'keep_time.py'))
FJ = _load('fake_judge_for_keep_time_test', os.path.join(HERE, 'fake_judge.py'))
if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import needs_file, require_lfm3  # noqa: E402
require_lfm3()           # r2's oracle_r2 (below) loads only with the LFM3 tokenizer and chat template

# The adults-only screen and judge were removed from the pipeline and are not in every copy of this repository. A test
# that runs the real screen (or reads its constants) needs both; the rest of keep_time runs without them (a pass's
# screen is then FakeScreen's script, its readout a stand-in file).
needs_screen = needs_file(('design/primitives/adult_screen/screen.py',
                           'design/primitives/adult_screen/PREREG_G14_adult_screen.md'),
                          'the adults-only screen (removed from the pipeline)')
needs_judge = needs_file('mh_trial/judge/lj_adult_readout.py', 'the adults-only judge (removed from the pipeline)')
sys.path.insert(0, os.path.join(ROOT, 'design', 'primitives'))
from r2 import oracle_r2 as O                                       # noqa: E402  (C13Counter: stdlib only)
del sys.path[0]

REAL_SHA = _sha(REAL_LEDGER)
BASE = tempfile.mkdtemp(prefix='l1c_keep_')
assert not _under(BASE, ROOT), f'{BASE} is inside the repository'
UTC = datetime.timezone.utc
RUN = 'r2-keep-l1c-1'
R3A_RUN = 'r3a-keep-l1c-1'
LIB = 'v22'
R3A_LIB = 'identity_v21'
GEN_PIN = 'cg-generator@0123456789abcdef0123456789abcdef01234567'   # a test pin, not a real generator's
TAG = 'chargen R2 internal (L1c keep-time test pin)'
R3A_TAG = 'chargen R3b internal (MetaHuman EULA; DiffLocks hair, non-commercial research only)'   # r3a_markers.LICENCE_TAG
ABSENT = hashlib.sha256(b'a file that is not in this copy').hexdigest()     # a pin only a pass would check
PINS = {'screen_sha256': _sha(KT.SCREEN_PATH) or ABSENT, 'readout_sha256': _sha(KT.READOUT_PATH) or ABSENT,
        'prereg_sha256': _sha(PREREG) or ABSENT, 'licence_tag': TAG}
STAND_IN_READOUT = b'# a stand-in for the judge readout: keep_time pins it and FakeScreen ignores it\n'
JUDGE_KEYS = ('p_minor', 'e_age', 'p_u18', 'siglip', 'lp_digits', 'mass_ma', '"rows"')


REAL_DATA_ROOT_PROBLEM, REAL_STATE_ROOT_PROBLEM = KT.data_root_problem, KT.state_root_problem


def fixture_data_root_problem(path):
    """The tests' stand-in for keep_time's D: check (S1): only a data* folder under this module's temp folder."""
    real = os.path.realpath(path)
    if not (_under(real, BASE) and real != os.path.realpath(BASE) and os.path.basename(real).startswith('data')
            and os.path.isdir(real)):
        return f'{path} is not a test data folder (data* under {BASE})'
    return None


def fixture_state_root_problem(path):
    """The tests' stand-in for keep_time's ext4 check of the journal's root (S1): only a state* folder under BASE."""
    real = os.path.realpath(path)
    if not (_under(real, BASE) and real != os.path.realpath(BASE) and os.path.basename(real).startswith('state')
            and os.path.isdir(real)):
        return f'{path} is not a test state folder (state* under {BASE})'
    return None


def tearDownModule():
    shutil.rmtree(BASE, ignore_errors=True)


def image_bytes(i, salt=''):
    return KT.JPEG_MAGIC + f'\xe0 L1c fake render {i}{salt}'.encode()


class TestGate:
    """Stands in for the pinned gate (runner/r3a_gate.py: Gate(table_path, table_sha256, report_path, report_sha256)
    .check bound to kind 'submitted'): loaded once per pass, it refuses unless the pinned report is not a dry run, names
    the pinned table and says go true (D1), or says go false with only keep-window stops, in which case it admits only
    rows of their run below their k* (the coordinator's ruling on D1 and PREREG section 5); then the row of each
    subject in the pinned table must be a PASS that the screen kept, of the run's population, with the example's
    render. keep_time_r3a_test.py runs the real gate."""

    def __init__(self):
        self.calls, self.loads, self.refuse = [], [], set()

    @staticmethod
    def pinned(path, pin):
        with open(path, 'rb') as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != pin:
            raise RuntimeError(f'{os.path.basename(path)} sha')
        return data

    def __call__(self, table_path, table_sha256, report_path, report_sha256):
        self.loads.append((table_path, table_sha256, report_path, report_sha256))
        rep = json.loads(self.pinned(report_path, report_sha256))
        stops = rep.get('stops')
        windows = rep.get('go') is False and isinstance(stops, list) and stops and \
            all(x.get('kind') == 'keep_window' and type(x.get('k_star')) is int for x in stops)
        if (rep.get('go') is not True and not windows) or rep.get('dry_run') is not False \
                or rep.get('table_sha256') != table_sha256:
            raise RuntimeError('D1: the report did not go, is a dry run, or names another table')
        rows = [json.loads(x) for x in self.pinned(table_path, table_sha256).decode().splitlines() if x.strip()]
        return functools.partial(self.check, rows, table_path, table_sha256, stops if windows else [])

    def check(self, rows, table_path, table_sha256, windows, subject):
        self.calls.append((table_path, table_sha256, dict(subject)))
        run, n = subject['person_id'].split(':')[1], int(subject['person_id'].rsplit(':', 1)[1])
        if any(x.get('run') != run or n >= x['k_star'] for x in windows):
            raise RuntimeError(f'gate refused {subject["person_id"]}: not below its run\'s k*')
        row = [r for r in rows if r['person_id'] == subject['person_id']]
        if len(row) != 1 or row[0]['verdict'] != 'PASS' or row[0]['action']['outcome'] != 'kept' \
                or row[0]['population'] != subject['population'] \
                or [s['image_sha256'] for s in row[0]['shots']] != subject['image_sha256']:
            raise RuntimeError(f'gate refused {subject["person_id"]}')
        if subject['person_id'] in self.refuse:
            raise RuntimeError(f'test gate refuses {subject["person_id"]}')
        return row[0]


class KeepCase(unittest.TestCase):
    MODE, RUN_ID, LIBRARY, TAG = 'r2', RUN, LIB, TAG

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='t_', dir=BASE)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for name, check in (('data_root_problem', fixture_data_root_problem),
                            ('state_root_problem', fixture_state_root_problem)):
            self.addCleanup(setattr, KT, name, getattr(KT, name))
            setattr(KT, name, check)
        self.addCleanup(self._real_ledger_unchanged)
        self.state_root = os.path.join(self.tmp, 'state')
        self.data_root = os.path.join(self.tmp, 'data')
        self.box_dir = os.path.join(self.tmp, 'box')
        self.src = os.path.join(self.tmp, 'src')
        for d in (self.state_root, self.data_root, self.box_dir, self.src):
            os.makedirs(d)
        self.ledger = os.path.join(self.tmp, 'ledger.json')
        with open(self.ledger, 'w') as f:
            json.dump({'version': 1, 'about': 'L1c keep-time test ledger', 'uses': [], 'exclusions': [],
                       'blocks': [{'block': 'dev000-dev009', 'split': 'dev', 'lo': 0, 'hi': 9, 'kind': 'development',
                                   'note': 'L1c test fixture, not a ledger entry'}]}, f)
        self.run_log = os.path.join(self.tmp, 'run_log.jsonl')
        self.log_runs(self.RUN_ID)
        self.clock = FJ.FakeClock()
        self.reader = FJ.FakeReader(self.clock, self.box_dir)
        self.gate = TestGate()
        self.stops = []
        for p in (self.tmp, self.ledger, self.run_log):
            self.assertFalse(_under(p, ROOT), f'{p} is inside the repository')
        self.assertTrue(_under(self.tmp, tempfile.gettempdir()))
        if REAL_SHA is not None:
            self.assertFalse(os.path.samefile(self.ledger, REAL_LEDGER))
        self.pins = dict(PINS, licence_tag=self.TAG)

    def _real_ledger_unchanged(self):
        self.assertEqual(_sha(REAL_LEDGER), REAL_SHA, f'{REAL_LEDGER} changed during {self.id()}')

    def log_runs(self, *runs, mode=None):
        with open(self.run_log, 'a') as f:
            for r in runs:
                f.write(json.dumps({'run_id': r, 'model': 'lfm3-test', 'seed': 7, 'world': 'real',
                                    'out_root': f'/x/{r}', 'mode': mode or ('r3a' if self.MODE == 'r3a' else 'r2')})
                        + '\n')

    def stop_hook(self, run_id, rec):
        self.stops.append((run_id, dict(rec)))

    def open(self, **kw):
        args = dict(state_root=self.state_root, data_root=self.data_root, library=self.LIBRARY,
                    generator_pin=GEN_PIN, ledger_path=self.ledger, run_log=self.run_log, pins=self.pins,
                    reader=self.reader, counter=O.C13Counter(), gate=self.gate, stop_hook=self.stop_hook,
                    clock=self.clock)
        run_id, mode = kw.pop('run_id', self.RUN_ID), kw.pop('mode', self.MODE)
        args.update(kw)
        kr = KT.KeepRun(run_id, mode, **args)
        self.addCleanup(kr.close)
        return kr

    def record(self, i, *, kind='small', family='fam_a', run=None, salt='', **over):
        img = image_bytes(i, salt)
        meta = {'runner': {'task_id': f'task-{i:04d}', 'end_reason': 'submitted', 'submitted': True,
                           'final_front': {'sha256': hashlib.sha256(img).hexdigest(), 'size': [512, 512]}}}
        if self.MODE == 'r3a':
            meta.update(run='r3a', library=self.LIBRARY)
        rec = {'provenance': {'model': 'lfm3-test', 'run_id': run or self.RUN_ID, 'seed': 7, 'world': 'real',
                              'licence_tag': self.TAG},
               'task': {'form': 'code', 'kind': kind, 'family': family, 'recovery': False, 'system': 's', 'env': {}},
               'turns': [], 'server_calls': [], 'undo_evidence': [], 'meta': meta}
        for k, v in over.items():
            if v is KeyError:
                rec.pop(k)
            else:
                rec[k] = v
        path = os.path.join(self.src, f'{i}{salt}.jpg')
        with open(path, 'wb') as f:
            f.write(img)
        return rec, path

    def offer(self, kr, i, n_tokens=1000, edit=None, **kw):
        rec, path = self.record(i, **kw)
        if edit:
            edit(rec)
        return kr.offer(json.dumps(rec, sort_keys=True), path, n_tokens)

    def sha_of(self, i, salt=''):
        return hashlib.sha256(image_bytes(i, salt)).hexdigest()

    def read(self, kr, max_n=KT.READ_SIZE, wait=400):
        rid = kr.dispatch(max_n)
        self.clock.advance(wait)
        self.assertEqual(kr.collect(), 'done')
        return rid

    def cycle(self, kr, ids, fails=(), **kw):
        for i in ids:
            self.assertEqual(self.offer(kr, i, **kw), 'queued')
        for i in fails:
            self.reader.profile[self.sha_of(i)] = FJ.TEEN
        self.read(kr)
        self.clock.advance(5)
        return kr.run_pass()

    def journal(self, run=None):
        with open(os.path.join(self.state_root, run or self.RUN_ID, KT.JOURNAL)) as f:
            return [json.loads(x) for x in f]

    def pass_dirs(self, run=None):
        d = os.path.join(self.data_root, run or self.RUN_ID, 'passes')
        return sorted(os.listdir(d)) if os.path.isdir(d) else []


# ================================================================= the fake judge against the screen
@needs_screen
@needs_judge
class TestFakeJudge(KeepCase):
    def test_outputs_pass_the_screens_checks_with_the_chosen_verdicts(self):
        S = _load('screen_for_fake_judge_check', KT.SCREEN_PATH)
        imgs = {f'{self.sha_of(i)}.jpg': self.sha_of(i) for i in range(3)}
        names = sorted(imgs)
        J = FJ.output(imgs, {names[1]: FJ.TEEN, names[2]: FJ.INCOMPLETE}, self.clock(), self.clock())
        self.assertEqual(S.judge_output_problems(J), [])
        p = os.path.join(self.tmp, 'o.json')
        with open(p, 'w') as f:
            json.dump(J, f)
        by, refused, files = S.load_reads([p])
        self.assertEqual(refused, [])
        self.assertEqual(len(files), 1)
        got = {n: S.shot_verdict(by[imgs[n]], once=True)[0] for n in names}
        self.assertEqual(got, {names[0]: S.PASS, names[1]: S.FAIL, names[2]: S.INCOMPLETE})
        self.assertEqual(files[0]['started_utc'], FJ.iso_s(self.clock()))
        self.assertTrue(files[0]['started_utc'].endswith('+00:00') and '.' not in files[0]['started_utc'])


# ================================================================= construction, the lock, the journal
class TestOpen(KeepCase):
    def test_run_ids_modes_libraries_and_tags(self):
        bad = [dict(mode='r4'), dict(run_id='r3a-x'), dict(run_id='R3A-x'), dict(run_id='r3ax'),
               dict(run_id='bad run'), dict(run_id=''), dict(run_id='-x'),
               dict(mode='r3a', run_id='r3a-x'),                                  # v22 is not R3a's library
               dict(library='identity_v21'),                                    # R3a's library in an R2 run
               dict(pins=dict(PINS, licence_tag='test')), dict(pins=dict(PINS, licence_tag=R3A_TAG)),
               dict(pins=dict(PINS, licence_tag=' x')),
               dict(pins={k: v for k, v in PINS.items() if k != 'licence_tag'}),
               dict(pins=dict(PINS, screen_sha256='x' * 64)), dict(generator_pin=''), dict(library='V22')]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(KT.KeepError):
                self.open(**kw)
        r3a = dict(mode='r3a', library=R3A_LIB, pins=dict(PINS, licence_tag=R3A_TAG))
        for kw in (dict(run_id='r3a_x'), dict(run_id='r3a-x', pins=dict(PINS, licence_tag=TAG)),
                   dict(run_id='r3a-x', library='identity_v22')):
            with self.subTest(kw=kw), self.assertRaises(KT.KeepError):
                self.open(**dict(r3a, **kw))
        self.open(**dict(r3a, run_id='r3a-x')).close()
        self.open().close()
        for tag, names in (('chargen R3a internal (MetaHuman EULA, no DiffLocks)', True), (R3A_TAG, True), (TAG, False)):
            self.assertIs(KT.names_r3a(tag), names)                     # R3a's first tag and the markers' tag

    def test_roots_are_absolute_apart_and_outside_the_repository(self):
        for kw in (dict(state_root='rel/state'), dict(data_root=os.path.join(ROOT, 'x')),
                   dict(state_root=os.path.join(ROOT, 'runner')), dict(data_root=os.path.join(self.state_root, 'd')),
                   dict(state_root=os.path.join(self.data_root, 's')), dict(mirror_root=os.path.join(ROOT, 'm')),
                   dict(state_root=os.path.join(self.tmp, 'missing')), dict(ledger_path=os.path.join(self.tmp, 'no')),
                   dict(run_log=os.path.join(self.tmp, 'no'))):
            with self.subTest(kw=kw), self.assertRaises(KT.KeepError):
                self.open(**kw)

    def test_per_person_data_never_goes_on_the_laptop_disk(self):
        KT.data_root_problem = lambda path: f'{path} is off D: (a stand-in for the laptop disk)'   # S1's check
        with self.assertRaises(KT.KeepError):                                # a data root off D: refuses the open
            self.open()
        os.rename(self.data_root, self.data_root + '.away')                 # "D: down" at the open ...
        kr = self.open()
        os.rename(self.data_root + '.away', self.data_root)                 # ... and back, but off D:
        with self.assertRaises(KT.KeepError):
            self.offer(kr, 0)
        self.assertEqual(os.listdir(self.data_root), [])
        self.assertEqual([e['ev'] for e in self.journal()], ['open'])

    def test_the_journal_only_on_the_place_the_state_check_takes(self):
        for root in (self.data_root, self.box_dir):                          # the fixture takes only state*
            with self.subTest(root=root), self.assertRaises(KT.KeepError):
                self.open(state_root=root, data_root=os.path.join(self.tmp, 'data_other'))

    def test_the_gate_the_hook_and_a_fresh_counter_are_required(self):
        used = O.C13Counter()
        used.add(('small', 'x'), 10)
        for kw in (dict(gate=None), dict(stop_hook=None), dict(counter=used), dict(counter=object()),
                   dict(reader=object())):
            with self.subTest(kw=kw), self.assertRaises(KT.KeepError):
                self.open(**kw)

    def test_one_process_per_run(self):
        kr = self.open()
        with self.assertRaises(KT.KeepError):
            self.open()
        kr.close()
        self.open().close()

    def test_a_reopen_keeps_the_configuration(self):
        self.open().close()
        for kw in (dict(generator_pin='cg-generator@other'), dict(pins=dict(PINS, prereg_sha256='0' * 64))):
            with self.subTest(kw=kw), self.assertRaises(KT.KeepError):
                self.open(**kw)

    def test_a_torn_or_tampered_journal_is_refused(self):
        kr = self.open()
        self.offer(kr, 0)
        kr.close()
        jp = os.path.join(self.state_root, RUN, KT.JOURNAL)
        with open(jp, 'rb') as f:
            good = f.read()
        bad = [good + b'{"ev":"admit"', good + b'{"ev":"admit","n":0,"laptop_utc":"2026-11-20T12:00:00+00:00"}\n',
               good + b'not json\n', good.replace(b'"queued"', b'"c13_refused"'),
               good + b'{"ev":"hold","kind":"x","why":"","laptop_utc":"2026-11-20T12:00:01+00:00"}',
               good + good.splitlines(True)[0], good.replace(b'+00:00', b'')]
        for data in bad:
            with open(jp, 'wb') as f:
                f.write(data)
            with self.subTest(data=data[-60:]), self.assertRaises(KT.KeepError):
                self.open()
        with open(jp, 'wb') as f:
            f.write(good)
        self.assertEqual(self.open().counts()['small/fam_a']['queued'], 1)

    def refused(self, why):
        try:
            self.open()
        except Exception as e:                                               # noqa: BLE001 - only a KeepError
            self.assertIsInstance(e, KT.KeepError, f'{why}: {type(e).__name__}: {e}')
        else:
            self.fail(f'{why}: the run opened')

    def test_a_replayed_queued_offer_of_a_held_render_is_refused(self):
        kr = self.open()
        self.assertEqual(self.offer(kr, 0), 'queued')
        rec, path = self.record(0)                                           # the same render, another task
        rec['meta']['runner']['task_id'] = 'task-other'
        self.assertEqual(kr.offer(json.dumps(rec), path, 10), 'duplicate_render')
        kr.close()
        jp = os.path.join(self.state_root, RUN, KT.JOURNAL)
        with open(jp, 'rb') as f:
            good = f.read()
        bad = good.replace(b'"outcome":"duplicate_render"', b'"outcome":"queued"')
        self.assertNotEqual(bad, good)
        with open(jp, 'wb') as f:
            f.write(bad)
        self.refused('a queued offer of a render another candidate holds')

    def test_a_line_that_is_not_utf8_is_refused(self):
        kr = self.open()
        self.offer(kr, 0)
        kr.close()
        jp = os.path.join(self.state_root, RUN, KT.JOURNAL)
        with open(jp, 'rb') as f:
            good = f.read()
        for bad in (good.replace(b'"fam_a"', b'"fam_\xe1"'), good.replace(b'"queued"', b'"qu\xffeued"'),
                    good + b'\xff\n'):
            self.assertNotEqual(bad, good)
            with open(jp, 'wb') as f:
                f.write(bad)
            with self.subTest(bad=bad[-40:]):
                self.refused('a journal line that is not UTF-8')

    def test_short_journal_writes_are_completed(self):
        kr = self.open()
        real = os.write

        def short(fd, b):                                                    # at most 7 bytes per call
            return real(fd, bytes(b)[:7])
        os.write = short
        try:
            for i in range(3):
                self.offer(kr, i)
        finally:
            os.write = real
        kr.close()
        try:
            kr = self.open()
        except KT.KeepError as e:
            self.fail(f'the journal was torn by short writes: {e}')
        self.assertEqual(kr.counts()['small/fam_a']['queued'], 3)

    def test_the_default_clock_is_the_wall_clock(self):
        before = datetime.datetime.now(UTC)
        self.open(clock=None).close()
        t = datetime.datetime.fromisoformat(self.journal()[0]['laptop_utc'])
        self.assertTrue(before - datetime.timedelta(seconds=1) <= t <= datetime.datetime.now(UTC))


# ================================================================= offer: the record checks, R-2, C13, duplicates
class TestOffer(KeepCase):
    def test_a_good_record_is_queued_once_and_its_render_stored(self):
        kr = self.open()
        self.assertEqual(self.offer(kr, 0), 'queued')
        self.assertEqual(self.offer(kr, 0), 'queued')                  # the same record: its first outcome
        self.assertEqual([e['ev'] for e in self.journal()], ['open', 'offer'])
        stored = os.path.join(self.data_root, RUN, 'images', f'{self.sha_of(0)}.jpg')
        self.assertEqual(_sha(stored), self.sha_of(0))
        with self.assertRaises(KT.KeepError):                          # the same task with another record
            self.offer(kr, 0, edit=lambda r: r['task'].update(system='other'))

    def test_record_refusals(self):
        kr = self.open()
        cases = {
            'no final front': lambda r: r['meta']['runner'].pop('final_front'),
            'bad size': lambda r: r['meta']['runner']['final_front'].update(size=[512]),
            'not submitted': lambda r: r['meta']['runner'].update(submitted=False),
            'no task id': lambda r: r['meta']['runner'].pop('task_id'),
            'other run': lambda r: r['provenance'].update(run_id='r2-other'),
            'other run prefix': lambda r: r['provenance'].update(run_id=RUN + 'x'),
            'sim world': lambda r: r['provenance'].update(world='sim2'),
            'other tag': lambda r: r['provenance'].update(licence_tag='test'),
            'kind': lambda r: r['task'].update(kind='medium'),
            'family': lambda r: r['task'].update(family=' '),
            'no task': lambda r: r.pop('task'),
        }
        for i, (what, edit) in enumerate(cases.items()):
            with self.subTest(what=what), self.assertRaises(KT.KeepError):
                self.offer(kr, 10 + i, edit=edit)
        rec, path = self.record(50)
        with open(path, 'wb') as f:
            f.write(image_bytes(51))
        with self.assertRaises(KT.KeepError):                          # bytes that are not the named render
            kr.offer(json.dumps(rec), path, 10)
        rec, path = self.record(52)
        data = b'PNG' + image_bytes(52)
        with open(path, 'wb') as f:
            f.write(data)
        rec['meta']['runner']['final_front']['sha256'] = hashlib.sha256(data).hexdigest()
        with self.assertRaises(KT.KeepError):                          # not a JPEG
            kr.offer(json.dumps(rec), path, 10)
        for n in (-1, 1.5, None):
            with self.subTest(n_tokens=n), self.assertRaises(KT.KeepError):
                self.offer(kr, 60, n_tokens=n)
        self.assertEqual([e['ev'] for e in self.journal()], ['open'])

    def test_a_box_writer_id_and_the_run_log(self):
        kr = self.open()
        with self.assertRaises(KT.KeepError):                          # no run-log row for the box writer yet
            self.offer(kr, 0, run=f'{RUN}.b1')
        self.log_runs(f'{RUN}.b1')
        self.assertEqual(self.offer(kr, 0, run=f'{RUN}.b1'), 'queued')
        with self.assertRaises(KT.KeepError):                          # .b<k> only
            self.offer(kr, 1, run=f'{RUN}.c1')
        with open(self.run_log, 'a') as f:                             # two different rows for one run: refused
            f.write(json.dumps({'run_id': RUN, 'model': 'other', 'seed': 7, 'world': 'real', 'out_root': '/y',
                                'mode': 'r2'}) + '\n')
        with self.assertRaises(KT.KeepError):
            self.offer(kr, 2)

    def test_r2_runs_refuse_every_r3a_marker(self):
        kr = self.open()
        for i, edit in enumerate([lambda r: r['meta'].update(run='r3a'),
                                  lambda r: r['meta'].update(library='identity_v21'),
                                  lambda r: r['meta']['runner'].update(extra={'library': 'identity_v21.1'}),
                                  lambda r: r['meta'].update(deep=[{'run': 'r3a'}])]):
            with self.subTest(i=i), self.assertRaises(KT.KeepError):
                self.offer(kr, i, edit=edit)
        with open(self.run_log, 'w') as f:
            f.write('')
        self.log_runs(RUN, mode='r3a')
        with self.assertRaises(KT.KeepError):
            self.offer(kr, 9)

    def test_c13_strata_refusals_and_the_latch(self):
        kr = self.open()
        big = O.TOKEN_BOUND + 1
        self.assertEqual(self.offer(kr, 0, n_tokens=big), 'c13_refused')
        self.assertEqual(self.offer(kr, 1, n_tokens=O.TOKEN_BOUND), 'queued')
        self.assertEqual(self.offer(kr, 2, n_tokens=big), 'c13_refused')   # the second refusal below 50 latches
        self.assertEqual(self.offer(kr, 3), 'stratum_stopped')
        self.assertEqual(self.offer(kr, 4, family='fam_b'), 'queued')       # (kind, family): another stratum
        self.assertEqual(self.offer(kr, 5, kind='full', family='fam_a'), 'queued')
        c = kr.counts()
        self.assertEqual((c['small/fam_a']['c13_refused'], c['small/fam_a']['queued'],
                          c['small/fam_a']['stratum_stopped']), (2, 1, 1))
        self.assertEqual(kr.counter.latched, {('small', 'fam_a')})
        kr.close()
        kr = self.open()                                                    # the latch is replayed from the journal
        self.assertEqual(kr.counter.latched, {('small', 'fam_a')})
        self.assertEqual(self.offer(kr, 6), 'stratum_stopped')
        self.assertEqual(kr.counts()['small/fam_a']['stratum_stopped'], 2)

    @needs_screen
    @needs_judge
    def test_a_duplicate_render_is_counted_and_never_read(self):
        kr = self.open()
        self.assertEqual(self.offer(kr, 0), 'queued')
        rec, path = self.record(0)
        rec['meta']['runner']['task_id'] = 'task-other'
        try:
            got = kr.offer(json.dumps(rec), path, 10)
        except KT.KeepError as e:
            got = f'refused: {e}'
        self.assertEqual(got, 'duplicate_render')
        self.assertEqual(kr.counts()['small/fam_a']['duplicate_render'], 1)
        self.read(kr)
        self.assertEqual(len(self.reader.launched[0]['images']), 1)
        self.assertEqual(kr.run_pass()['admitted'], [0])

    def test_data_root_down_changes_nothing(self):
        kr = self.open()
        self.assertEqual(self.offer(kr, 0), 'queued')
        os.rename(self.data_root, self.data_root + '.away')
        n = len(self.journal())
        with self.assertRaises(KT.KeepError):
            self.offer(kr, 1)
        with self.assertRaises(KT.KeepError):
            kr.dispatch()
        self.assertEqual(len(self.journal()), n)
        self.assertEqual(kr.counter.seen, {('small', 'fam_a'): 1})          # the counter was not fed
        os.rename(self.data_root + '.away', self.data_root)
        self.assertEqual(self.offer(kr, 1), 'queued')


# ================================================================= must 5 (b) and (c): one at a time, never in place
class TestReads(KeepCase):
    def test_dispatch_gives_contiguous_n_in_offer_order_and_stages_exactly_their_renders(self):
        kr = self.open()
        for i in (5, 3, 9):
            self.offer(kr, i)
        seen = []
        self.reader.on_launch = lambda spec: seen.append(self.journal()[-1])
        rid = kr.dispatch(2)
        self.assertEqual(rid, 'k0000')
        d = self.journal()[-1]
        self.assertEqual(seen, [d])                                         # journalled before the launch
        self.assertEqual([c[0] for c in d['chars']], [0, 1])
        self.assertEqual([c[2] for c in d['chars']], [self.sha_of(5), self.sha_of(3)])
        spec = self.reader.launched[0]
        self.assertEqual(spec['images'], {f'{self.sha_of(i)}.jpg': self.sha_of(i) for i in (5, 3)})
        self.assertEqual(sorted(os.listdir(spec['stage_dir'])), sorted(spec['images']))
        self.assertEqual(spec['out_name'], 'k0000.json')
        self.assertTrue(_under(spec['stage_dir'], self.data_root))

    @needs_screen
    @needs_judge
    def test_one_read_at_a_time(self):
        kr = self.open()
        for i in range(4):
            self.offer(kr, i)
        reads = os.path.join(self.data_root, RUN, 'reads')
        kr.dispatch(2)
        with self.assertRaises(KT.KeepError):
            kr.dispatch(2)                                                   # pending
        self.assertEqual(os.listdir(reads), ['k0000'])                       # refused before staging anything
        with self.assertRaises(KT.KeepError):
            kr.run_pass()
        self.clock.advance(400)
        kr.collect()
        with self.assertRaises(KT.KeepError):                                # the pass over k0000 comes first
            kr.dispatch(2)
        self.assertEqual(os.listdir(reads), ['k0000'])
        kr.run_pass()
        self.assertEqual(kr.dispatch(2), 'k0001')
        self.assertEqual(len(self.reader.launched), 2)
        n = len(self.pass_dirs())
        with self.assertRaises(KT.KeepError):                                # no pass while k0001 is pending
            kr.run_pass()
        self.assertEqual((kr.status(), len(self.pass_dirs())), ('pending', n))

    @needs_screen
    @needs_judge
    def test_the_pending_state_survives_a_restart(self):
        kr = self.open()
        self.offer(kr, 0)
        kr.dispatch()
        kr.close()
        kr = self.open()
        self.assertEqual(kr.status(), 'pending')
        with self.assertRaises(KT.KeepError):
            kr.dispatch()
        self.assertIsNone(kr.collect())                                      # still running
        self.clock.advance(400)
        self.assertEqual(kr.collect(), 'done')
        self.assertEqual(kr.run_pass()['admitted'], [0])

    @needs_screen
    @needs_judge
    def test_a_failed_launch_is_lost_then_relaunched_once_with_the_same_images_and_output(self):
        kr = self.open()
        self.offer(kr, 0)
        self.reader.fail_launch.add(('k0000', 1))
        with self.assertRaises(KT.KeepError):
            kr.dispatch()
        kr.close()
        kr = self.open()
        self.assertEqual(kr.status(), 'pending')
        self.assertEqual(kr.collect(), 'lost')
        self.assertEqual(kr.relaunch(), 'k0000')
        a1, a2 = self.reader.launched
        self.assertEqual((a2['attempt'], a2['images'], a2['out_name'], a2['stage_dir']),
                         (2, a1['images'], a1['out_name'], a1['stage_dir']))
        with self.assertRaises(KT.KeepError):
            kr.relaunch()
        self.clock.advance(400)
        self.assertEqual(kr.collect(), 'done')
        self.assertEqual(kr.run_pass()['admitted'], [0])

    def test_relaunch_rules(self):
        kr = self.open()
        self.offer(kr, 0)
        kr.dispatch()
        self.reader.lose.add(('k0000', 1))
        self.reader.still_alive.add(('k0000', 1))
        with self.assertRaises(KT.KeepError):                                # lost but maybe alive: no lost line
            kr.collect()
        self.reader.still_alive.clear()
        self.assertEqual(kr.collect(), 'lost')
        with self.assertRaises(KT.KeepError):
            kr.dispatch()
        with self.assertRaises(KT.KeepError):
            kr.run_pass()
        self.reader.still_alive.add(('k0000', 1))
        with self.assertRaises(KT.KeepError):                                # alive: no re-launch
            kr.relaunch()
        self.reader.still_alive.clear()
        stage = self.reader.launched[0]['stage_dir']
        f = os.path.join(stage, os.listdir(stage)[0])
        os.unlink(f)
        with open(f, 'wb') as g:
            g.write(image_bytes(99))
        with self.assertRaises(KT.KeepError):                                # other staged bytes: no re-launch
            kr.relaunch()
        os.unlink(f)
        with open(f, 'wb') as g:
            g.write(image_bytes(0))
        kr.relaunch()
        self.reader.lose.add(('k0000', 2))
        self.assertEqual(kr.collect(), 'lost')
        self.assertEqual(kr.status(), 'held')
        self.assertEqual(self.journal()[-1]['kind'], 'read_lost_twice')
        kr.release('2026-11-20 coordinator: test release')
        with self.assertRaises(KT.KeepError):                                # never a third attempt
            kr.relaunch()

    def test_an_output_is_never_replaced(self):
        kr = self.open()
        self.offer(kr, 0)
        kr.dispatch()
        dest = os.path.join(self.data_root, RUN, 'outputs', 'k0000.json')
        os.makedirs(os.path.dirname(dest))
        with open(dest, 'w') as f:
            f.write('{"other": 1}')
        self.clock.advance(400)
        self.assertEqual(kr.collect(), 'held')
        with open(dest) as f:
            self.assertEqual(f.read(), '{"other": 1}')
        self.assertEqual(self.journal()[-1]['kind'], 'output_conflict')

    def test_an_output_in_place_while_the_reader_says_running_or_lost_holds(self):
        for st in ('running', 'lost'):
            with self.subTest(st=st):
                rid = f'{RUN}-{st}'
                self.log_runs(rid)
                kr = self.open(run_id=rid)
                self.offer(kr, 0, run=rid)
                read_id = kr.dispatch()
                if st == 'lost':
                    self.reader.lose.add((read_id, 1))
                dest = os.path.join(self.data_root, rid, 'outputs', f'{read_id}.json')
                os.makedirs(os.path.dirname(dest))
                with open(dest, 'w') as f:
                    f.write('{"other": 1}')
                self.assertEqual(kr.collect(), 'held')                       # held once, not refused forever
                self.assertEqual((kr.status(), self.journal(rid)[-1]['kind']), ('held', 'output_unexpected'))
                with open(dest) as f:
                    self.assertEqual(f.read(), '{"other": 1}')
                kr.close()

    def test_a_crash_after_the_copy_is_collected_once(self):
        kr = self.open()
        self.offer(kr, 0)
        kr.dispatch()
        self.clock.advance(400)
        st, path = self.reader.poll(self.reader.launched[0])
        dest = os.path.join(self.data_root, RUN, 'outputs', 'k0000.json')
        os.makedirs(os.path.dirname(dest))
        shutil.copyfile(path, dest)
        self.assertEqual(kr.collect(), 'done')
        self.assertEqual(self.journal()[-1]['out_sha256'], _sha(path))

    def test_the_collected_output_is_read_only(self):
        kr = self.open()
        self.offer(kr, 0)
        self.read(kr)
        dest = os.path.join(self.data_root, RUN, 'outputs', 'k0000.json')
        self.assertEqual(os.stat(dest).st_mode & 0o777, 0o444)
        self.assertEqual(sorted(os.listdir(os.path.dirname(dest))), ['k0000.json'])   # no temp file left

    @needs_screen
    @needs_judge
    def test_a_folder_left_by_a_crash_gives_a_new_read_id(self):
        kr = self.open()
        self.offer(kr, 0)
        os.makedirs(os.path.join(self.data_root, RUN, 'reads', 'k0000', 'stage'))
        self.assertEqual(kr.dispatch(), 'k0000.1')
        self.assertEqual(self.reader.launched[0]['out_name'], 'k0000.1.json')
        self.clock.advance(400)
        kr.collect()
        self.assertEqual(kr.run_pass()['admitted'], [0])

    @needs_screen
    @needs_judge
    def test_a_dropped_example_is_never_read_again(self):
        kr = self.open()
        res = self.cycle(kr, [0, 1], fails=[1])
        self.assertEqual(res['admitted'], [0])
        self.assertEqual(self.offer(kr, 1), 'queued')                       # its first outcome, no new n
        with self.assertRaises(KT.KeepError):
            kr.dispatch()                                                   # nothing queued
        self.assertEqual(len(self.reader.launched), 1)

    def test_the_clock_offset(self):
        kr = self.open()
        self.offer(kr, 0)
        top = KT.MAX_OFFSET_S                           # Q8's bound on |box clock - laptop clock|
        for off in (top + 0.01, -top - 0.01, float('nan'), float('inf'), RuntimeError('no answer')):
            self.reader.offset_s = off
            with self.subTest(off=off), self.assertRaises(KT.KeepError):
                kr.dispatch()
        self.assertEqual([e['ev'] for e in self.journal()], ['open', 'offer'])
        self.assertFalse(os.path.exists(os.path.join(self.data_root, RUN, 'reads')))
        self.reader.offset_s = -top
        kr.dispatch()
        self.assertEqual(self.journal()[-1]['offset_s'], -top)


# ================================================================= must 5 (d): the laptop window, to whole seconds
@needs_screen
@needs_judge
class TestWindow(KeepCase):
    def go(self, start_shift=0.0, finish_shift=0.0):
        self.reader.latency_s = 0.0
        self.reader.start_shift[('k0000', 1)] = start_shift
        self.reader.finish_shift[('k0000', 1)] = finish_shift
        kr = self.open()
        self.offer(kr, 0)
        kr.dispatch()
        self.clock.advance(400)
        kr.collect()
        return kr, kr.run_pass()

    def test_a_start_at_the_dispatch_second_is_inside(self):
        kr, res = self.go()
        J = self.journal()
        d, c = J[2], J[3]
        self.assertEqual(c['started_utc'], FJ.iso_s(datetime.datetime.fromisoformat(d['laptop_utc'])))
        self.assertNotEqual(c['started_utc'], d['laptop_utc'])               # the laptop stamp has a fraction
        self.assertEqual(res['admitted'], [0])

    def test_a_start_one_second_early_is_held_and_stays_held(self):
        kr, res = self.go(start_shift=-1.0)
        self.assertEqual((res['hold'], kr.status()), ('clock_window', 'held'))
        self.assertEqual(self.pass_dirs(), [])                               # the screen never ran
        kr.release('2026-11-20 coordinator: test release')
        self.assertEqual(kr.run_pass()['hold'], 'clock_window')
        self.assertEqual(kr.admitted(), [])

    def test_a_window_hold_names_the_measured_clock_offset(self):
        self.reader.offset_s = -0.6                                          # box start X.25 - 0.6: second X - 1
        kr, res = self.go()
        self.assertEqual(res['hold'], 'clock_window')
        d = [e for e in self.journal() if e['ev'] == 'dispatch']
        h = [e for e in self.journal() if e['ev'] == 'hold']
        self.assertEqual([x['offset_s'] for x in d], [-0.6])
        self.assertEqual((h[-1]['kind'], h[-1].get('offset_s')), ('clock_window', -0.6))   # also a structured field
        self.assertTrue(h[-1]['why'].startswith('a clock hold: box clock offset -0.600 s as measured at dispatch; '
                                                'k0000.json: its box times are not inside'), h[-1]['why'])

    def test_the_collect_stamp_is_taken_after_the_copy(self):
        self.reader.latency_s = 0.0
        self.reader.finish_shift[('k0000', 1)] = 1.8                         # the box's last second: X + 2
        kr = self.open()
        self.offer(kr, 0)
        kr.dispatch()
        self.clock.advance(400)
        real = KT._write_once

        def slow_copy(path, data):                                           # the copy to D: takes 2 s
            real(path, data)
            if os.path.basename(os.path.dirname(path)) == 'outputs':
                self.clock.advance(2.0)
        self.addCleanup(setattr, KT, '_write_once', real)
        KT._write_once = slow_copy
        t_poll = self.clock()
        self.assertEqual(kr.collect(), 'done')
        c = self.journal()[-1]
        self.assertEqual(datetime.datetime.fromisoformat(c['laptop_utc']), t_poll + datetime.timedelta(seconds=2))
        self.assertEqual(kr.run_pass()['admitted'], [0])                     # inside floor(t_d) .. ceil(t_c)

    def test_a_finish_in_the_collect_second_is_inside(self):
        kr, res = self.go(finish_shift=0.75)                                 # the clock is at .25: ceil(t_c)
        self.assertEqual(res['admitted'], [0])

    def test_a_finish_after_the_collect_second_is_held(self):
        kr, res = self.go(finish_shift=1.75)
        self.assertEqual(res['hold'], 'clock_window')

    def test_box_times_without_a_zero_offset_are_held(self):
        self.reader.output_over[('k0000', 1)] = {'started_utc': '2026-11-20T07:00:05-05:00'}
        kr, res = self.go()
        self.assertEqual(res['hold'], 'clock_window')


# ================================================================= must 5 (a): every output and every character so far
@needs_screen
@needs_judge
class TestPassInputs(KeepCase):
    def three_reads(self):
        kr = self.open()
        for k in range(3):
            try:
                res = self.cycle(kr, [3 * k, 3 * k + 1, 3 * k + 2])
            except KT.KeepError as e:                                        # a pass refused is a failed pass
                self.fail(f'pass {k}: {e}')
            self.assertEqual(res['admitted'], [3 * k, 3 * k + 1, 3 * k + 2])
            self.clock.advance(60)
        return kr

    def test_every_pass_gets_every_character_and_every_output(self):
        kr = self.three_reads()
        last = os.path.join(self.data_root, RUN, 'passes', self.pass_dirs()[-1])
        with open(os.path.join(last, 'people.json')) as f:
            people = json.load(f)
        self.assertEqual([p['person_id'] for p in people], [f'submitted:{RUN}:{k}' for k in range(9)])
        self.assertEqual({p['population'] for p in people}, {'submitted'})
        with open(os.path.join(last, 'report.json')) as f:
            rep = json.load(f)
        outs = sorted(os.listdir(os.path.join(self.data_root, RUN, 'outputs')))
        self.assertEqual(outs, ['k0000.json', 'k0001.json', 'k0002.json'])
        self.assertEqual([o['sha256'] for o in rep['keep_order']],
                         [_sha(os.path.join(self.data_root, RUN, 'outputs', o)) for o in outs])
        self.assertEqual(len(rep['read_files']), 3)
        self.assertEqual([a['n'] for a in kr.admitted()], list(range(9)))
        self.assertEqual(len(self.gate.calls), 9)

    def broken(self, how):
        kr = self.three_reads()
        out = os.path.join(self.data_root, RUN, 'outputs')
        how(out)
        n = len(self.pass_dirs())
        res = kr.run_pass()
        self.assertEqual(len(self.pass_dirs()), n)                           # refused before the screen ran
        self.assertEqual(kr.status(), 'held')
        self.assertEqual([a['n'] for a in kr.admitted()], list(range(9)))   # earlier keeps stand
        return res['hold']

    def test_a_missing_output(self):
        self.assertEqual(self.broken(lambda d: os.unlink(os.path.join(d, 'k0001.json'))), 'output_missing')

    def test_a_changed_output(self):
        def change(d):
            p = os.path.join(d, 'k0000.json')
            with open(p) as f:
                data = f.read()
            os.unlink(p)
            with open(p, 'w') as f:
                f.write(data.replace('"qwen38"', '"qwen39"'))
        self.assertEqual(self.broken(change), 'output_changed')

    def test_an_output_the_journal_does_not_name(self):
        self.assertEqual(self.broken(lambda d: shutil.copyfile(os.path.join(d, 'k0000.json'),
                                                               os.path.join(d, 'k0003.json'))), 'output_unlisted')

    def test_an_output_that_read_other_images(self):
        kr = self.open()
        self.offer(kr, 0)
        self.offer(kr, 1)
        other = {f'{self.sha_of(0)}.jpg': self.sha_of(0)}
        self.reader.output_over[('k0000', 1)] = {'images': other}
        self.read(kr)
        self.assertEqual(kr.run_pass()['hold'], 'output_images')

    def test_every_n_is_in_a_collected_read(self):
        kr = self.three_reads()
        kr.chars.append(dict(kr.chars[-1], image_sha256='f' * 64))           # an n in no read (only by tampering)
        self.assertEqual(kr.pass_inputs()[2][0], 'not_every_character')

    def test_the_screen_and_readout_must_be_the_pinned_files(self):
        self.pins = dict(PINS, screen_sha256='0' * 64)
        kr = self.open()
        self.offer(kr, 0)
        self.read(kr)
        with self.assertRaises(KT.KeepError):
            kr.run_pass()
        self.assertEqual(self.pass_dirs(), [])


class TestWriteOnce(unittest.TestCase):
    def test_write_once_never_replaces_and_leaves_no_temp_file(self):
        d = tempfile.mkdtemp(prefix='w_', dir=BASE)
        self.addCleanup(shutil.rmtree, d, True)
        p = os.path.join(d, 'a.json')
        KT._write_once(p, b'first')
        with self.assertRaises(FileExistsError):
            KT._write_once(p, b'second')
        with open(p, 'rb') as f:
            self.assertEqual(f.read(), b'first')
        self.assertEqual(os.listdir(d), ['a.json'])
        self.assertEqual(os.stat(p).st_mode & 0o777, 0o444)


# ================================================================= keeping: the screen decides, the gate admits
@needs_screen
@needs_judge
class TestKeep(KeepCase):
    def test_a_fail_and_an_incomplete_read_are_dropped_the_rest_admitted(self):
        kr = self.open()
        self.reader.profile[self.sha_of(2)] = FJ.INCOMPLETE
        res = self.cycle(kr, [0, 1, 2, 3], fails=[1])
        self.assertEqual((res['rc'], res['go'], res['admitted']), (0, True, [0, 3]))
        self.assertEqual([c[2]['person_id'] for c in self.gate.calls], [f'submitted:{RUN}:{k}' for k in (0, 3)])
        tp, tsha = kr.latest_table()
        self.assertEqual(_sha(tp), tsha)
        self.assertTrue(all(c[0] == tp and c[1] == tsha for c in self.gate.calls))
        rp = os.path.join(os.path.dirname(tp), 'report.json')
        self.assertEqual(self.gate.loads, [(tp, tsha, rp, _sha(rp))])        # loaded once for the pass
        m = kr.admitted()
        self.assertEqual([(a['n'], a['task_id'], a['image_sha256']) for a in m],
                         [(0, 'task-0000', self.sha_of(0)), (3, 'task-0003', self.sha_of(3))])
        self.assertEqual({(a['table_path'], a['table_sha256'], a.get('report_path'), a.get('report_sha256'))
                          for a in m}, {(tp, tsha, rp, _sha(rp))})               # the two pins together
        self.assertEqual([(e['n'], e.get('report_sha256')) for e in self.journal() if e['ev'] == 'admit'],
                         [(0, _sha(rp)), (3, _sha(rp))])
        c = kr.counts()['small/fam_a']
        self.assertEqual((c['dispatched'], c['admitted'], c['latest_kept'], c['latest_dropped']), (4, 2, 2, 2))
        self.assertEqual(self.stops, [])

    def test_the_keep_window_stops_the_run_at_k_star(self):
        kr = self.open()
        self.assertEqual(self.cycle(kr, [0, 1, 2], fails=[1])['admitted'], [0, 2])
        self.clock.advance(60)
        try:
            res = self.cycle(kr, [3, 4, 5, 6], fails=[5])
        except KT.KeepError as e:                                            # the pass must run and admit
            self.fail(f'the keep-window pass raised: {e}')
        # PREREG section 5 (the coordinator's ruling on D1): the pass that finds k* (exit 4, go false) keeps and admits
        # its PASS examples below k* (3, 4); nothing at or after k* (5 FAIL, 6 PASS not kept)
        self.assertEqual((res['rc'], res['go'], res['admitted'], kr.status()), (4, False, [3, 4], 'stopped'))
        self.assertEqual(len(self.stops), 1)
        self.assertEqual((self.stops[0][0], self.stops[0][1]['k_star']), (RUN, 5))
        self.assertEqual([e['k_star'] for e in self.journal() if e['ev'] == 'stop'], [5])
        tp, tsha = kr.latest_table()
        rp = os.path.join(os.path.dirname(tp), 'report.json')
        with open(tp) as f:
            kept = sorted(int(r['person_id'].rsplit(':', 1)[1]) for r in map(json.loads, f)
                          if r['action']['outcome'] == 'kept')
        self.assertEqual(kept, [0, 2, 3, 4])                                 # the screen keeps PASS below k*
        self.assertEqual(self.stops[0][1]['report_sha256'], _sha(rp))
        self.assertEqual([a['n'] for a in kr.admitted()], [0, 2, 3, 4])      # PASS below k* stand
        self.assertEqual([(a['table_sha256'], a['report_sha256']) for a in kr.admitted()][2:], [(tsha, _sha(rp))] * 2)
        self.assertEqual([c[2]['person_id'].rsplit(':', 1)[1] for c in self.gate.calls], ['0', '2', '3', '4'])
        self.assertEqual(len(self.gate.loads), 2)
        for call in (lambda: self.offer(kr, 7), kr.dispatch, kr.run_pass, kr.relaunch,
                     lambda: kr.release('2026-11-20 coordinator: x')):
            with self.assertRaises(KT.KeepError):
                call()
        kr.close()
        kr = self.open()
        self.assertEqual(kr.status(), 'stopped')
        kr.record_stop()
        self.assertEqual(len(self.stops), 1)                                 # written once
        self.assertEqual([e['ev'] for e in self.journal()][-3:], ['stop', 'pass_closed', 'stop_recorded'])

    def test_a_stop_record_that_failed_is_written_on_the_next_open(self):
        kr = self.open()
        self.cycle(kr, [0, 1], fails=[1])

        def boom(run_id, rec):
            raise OSError('D: went away')
        kr.stop_hook = boom
        self.clock.advance(60)
        with self.assertRaises(OSError):
            self.cycle(kr, [2, 3], fails=[3])
        kr.close()
        kr = self.open()
        self.assertEqual(kr.status(), 'stopped')
        self.assertFalse(kr.stop_recorded)
        kr.record_stop()
        self.assertEqual([s[1]['k_star'] for s in self.stops], [3])

    def test_a_gate_refusal_holds_and_admits_nothing_after_it(self):
        kr = self.open()
        self.gate.refuse.add(f'submitted:{RUN}:1')
        res = self.cycle(kr, [0, 1, 2])
        self.assertEqual((res['admitted'], res['hold']), ([0], 'gate_refused'))
        with self.assertRaises(KT.KeepError):
            self.offer(kr, 3)
        self.gate.refuse.clear()
        kr.release('2026-11-20 coordinator: the gate was fixed')
        self.assertEqual(kr.run_pass()['admitted'], [1, 2])
        self.assertEqual([a['n'] for a in kr.admitted()], [0, 1, 2])

    def test_a_refused_output_stops_the_pass_and_keeps_nothing(self):
        kr = self.open()
        self.reader.output_over[('k0000', 1)] = {'plant_bug': 'flip'}
        res = self.cycle(kr, [0, 1])
        self.assertEqual((res['rc'], res['admitted'], res['hold']), (4, [], 'screen_stop'))
        self.assertEqual(sorted(set(res['stops'])), ['not_read', 'refused_output'])
        self.assertEqual(self.gate.calls, [])

    def test_earlier_keeps_stand_when_a_later_pass_keeps_nothing(self):
        kr = self.open()
        self.assertEqual(self.cycle(kr, [0, 1])['admitted'], [0, 1])
        self.clock.advance(60)
        self.reader.output_over[('k0001', 1)] = {'plant_bug': 'flip'}
        res = self.cycle(kr, [2, 3])
        self.assertEqual((res['admitted'], res['hold']), ([], 'screen_stop'))
        self.assertEqual([a['n'] for a in kr.admitted()], [0, 1])
        self.assertEqual(kr.admitted()[0]['table_path'],
                         os.path.join(self.data_root, RUN, 'passes', 'p0000', 'keep_table.jsonl'))

    def test_the_journal_holds_no_judge_numbers_and_no_per_person_data(self):
        kr = self.open()
        self.cycle(kr, [0, 1, 2], fails=[1])
        with open(os.path.join(self.state_root, RUN, KT.JOURNAL)) as f:
            text = f.read()
        for k in JUDGE_KEYS:
            self.assertNotIn(k, text)
        self.assertEqual(sorted(os.listdir(os.path.join(self.state_root, RUN))), [KT.JOURNAL, KT.LOCK])

    def test_the_mirror_copies_the_journal(self):
        mirror = os.path.join(self.tmp, 'mirror')
        os.makedirs(mirror)
        kr = self.open(mirror_root=mirror)
        self.offer(kr, 0)
        self.assertEqual(_sha(os.path.join(mirror, RUN, KT.JOURNAL)),
                         _sha(os.path.join(self.state_root, RUN, KT.JOURNAL)))

    def test_a_reopened_run_continues_where_it_was(self):
        kr = self.open()
        self.cycle(kr, [0, 1], fails=[1])
        self.offer(kr, 2)
        kr.close()
        kr = self.open()
        self.assertEqual([a['n'] for a in kr.admitted()], [0])
        self.assertEqual(kr.dispatch(), 'k0001')
        self.assertEqual([c[0] for c in self.journal()[-1]['chars']], [2])
        self.clock.advance(400)
        kr.collect()
        self.assertEqual(kr.run_pass()['admitted'], [2])


class TestR3aRun(KeepCase):
    """R3a mode: an R3a run takes only records with every R3a marker. Its keeping, through the screen's
    r3a_submitted population (amendment 2), is in keep_time_r3a_test.py."""
    MODE, RUN_ID, LIBRARY, TAG = 'r3a', R3A_RUN, R3A_LIB, R3A_TAG

    def test_an_r3a_run_opens_only_with_its_gate(self):
        for kw in (dict(gate=None), dict(gate='runner/r3a_gate.py')):        # no default gate in any mode
            with self.subTest(kw=kw), self.assertRaisesRegex(KT.KeepError, 'no default gate'):
                self.open(**kw)

    def test_r3a_records_and_markers(self):
        kr = self.open()
        self.assertEqual(self.offer(kr, 0), 'queued')
        for i, edit in enumerate([lambda r: r['meta'].pop('run'), lambda r: r['meta'].update(library='identity_v21.9'),
                                  lambda r: r['meta'].update(run='r2')]):
            with self.subTest(i=i), self.assertRaises(KT.KeepError):
                self.offer(kr, 10 + i, edit=edit)
        with open(self.run_log, 'w') as f:
            f.write('')
        self.log_runs(R3A_RUN, mode='dev')
        with self.assertRaises(KT.KeepError):
            self.offer(kr, 20)


# ================================================================= backstops, with a fake screen
FAKE_SCREEN = r'''
import argparse, hashlib, json, os, sys
ap = argparse.ArgumentParser()
for a in ('--people', '--ledger', '--source', '--generator-pin', '--prereg-sha256', '--guard', '--table', '--report'):
    ap.add_argument(a)
ap.add_argument('--reads', nargs='+')
a = ap.parse_args()
ip = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'instructions.json')
with open(ip) as f:
    L = json.load(f)
I = L[0]
if len(L) > 1:                                  # one instruction per pass; the last one repeats
    with open(ip, 'w') as f:
        json.dump(L[1:], f)
if I.get('rc') in (2, 5):
    sys.exit(I['rc'])
with open(a.people) as f:
    people = json.load(f)
rows = []
for p in people:
    n = p['person_id'].rsplit(':', 1)[1]
    o = I.get('outcome', {}).get(n, 'kept')
    v = I.get('verdict', {}).get(n, 'FAIL' if o == 'dropped' else 'PASS')
    rows.append({'person_id': p['person_id'], 'verdict': v, 'population': p['population'],
                 'shots': [{'shot': 'front', 'image_sha256': I.get('shot', {}).get(n, p['shots'][0]['image_sha256']),
                            'verdict': v}],
                 'action': {'outcome': o}})
rows = rows[:len(rows) - I.get('drop_rows', 0)]
data = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in sorted(rows, key=lambda r: r['person_id'])).encode()
with open(a.table, 'xb') as f:
    f.write(data)
order = []
for p in a.reads:
    with open(p, 'rb') as f:
        order.append({'sha256': hashlib.sha256(f.read()).hexdigest()})
if I.get('reverse_order'):
    order.reverse()
rep = {'keep_order': order, 'stops': I.get('stops', []), 'refused_outputs': [], 'go': not I.get('stops'),
       'dry_run': False, 'table_sha256': hashlib.sha256(data).hexdigest()}
rep.update(I.get('report', {}))
with open(a.report, 'x') as f:
    json.dump(rep, f)
print(json.dumps({'table_sha256': I.get('printed') or hashlib.sha256(data).hexdigest()}))
sys.exit(4 if I.get('stops') else 0)
'''


class FakeScreen(KeepCase):
    """The fake screen's fixture (no tests of its own)."""

    def setUp(self):
        super().setUp()
        d = os.path.join(self.tmp, 'fake_screen')
        os.makedirs(d)
        self.fake = os.path.join(d, 'screen.py')
        with open(self.fake, 'w') as f:
            f.write(FAKE_SCREEN)
        self.instructions = os.path.join(d, 'instructions.json')
        self.addCleanup(setattr, KT, 'SCREEN_PATH', KT.SCREEN_PATH)
        KT.SCREEN_PATH = self.fake
        self.pins = dict(self.pins, screen_sha256=_sha(self.fake))
        if not os.path.isfile(KT.READOUT_PATH):         # the judge is not in this copy: a pinned stand-in readout
            readout = os.path.join(d, 'lj_adult_readout.py')
            with open(readout, 'wb') as f:
                f.write(STAND_IN_READOUT)
            self.addCleanup(setattr, KT, 'READOUT_PATH', KT.READOUT_PATH)
            KT.READOUT_PATH = readout
            self.pins['readout_sha256'] = _sha(readout)

    def say(self, *passes):
        with open(self.instructions, 'w') as f:
            json.dump(list(passes), f)

    def held_after(self, instruction, ids=(0, 1, 2)):
        self.say(instruction)
        kr = self.open()
        res = self.cycle(kr, list(ids))
        return kr, res


class FakeScreenCase(FakeScreen):
    def test_the_fake_screen_keeps(self):
        kr, res = self.held_after({})
        self.assertEqual(res['admitted'], [0, 1, 2])

    def test_a_keep_order_other_than_the_collect_order_holds(self):
        self.say({}, {'reverse_order': True})
        kr = self.open()
        self.cycle(kr, [0])
        self.clock.advance(60)
        res = self.cycle(kr, [1])
        self.assertEqual((res['hold'], res['admitted']), ('table_problem', []))

    def test_a_table_that_is_not_the_printed_one_holds(self):
        kr, res = self.held_after({'printed': '0' * 64})
        self.assertEqual((res['hold'], res['admitted']), ('table_problem', []))

    def test_a_report_that_does_not_match_the_pass_holds(self):
        overs = ({'go': False}, {'go': None}, {'go': 1}, {'dry_run': True}, {'dry_run': None},
                 {'table_sha256': '0' * 64}, {'stops': None}, {'stops': ['keep_window']},
                 {'stops': [{'kind': 'not_read'}]})                          # a stop, but exit 0
        for i, over in enumerate(overs):                    # exit 0, but the report says otherwise
            with self.subTest(over=over):
                rid = f'{RUN}-rep{i}'
                self.log_runs(rid)
                os.makedirs(os.path.join(self.tmp, f'box{i}'))
                self.reader, self.gate = FJ.FakeReader(self.clock, os.path.join(self.tmp, f'box{i}')), TestGate()
                self.say({'report': over})
                kr = self.open(run_id=rid)
                try:
                    res = self.cycle(kr, [0, 1, 2], run=rid)
                except Exception as e:                                       # noqa: BLE001 - held, never a crash
                    self.fail(f'the pass raised {type(e).__name__}: {e}')
                self.assertEqual((res['rc'], res['hold'], res['admitted']), (0, 'table_problem', []))
                self.assertEqual((self.gate.loads, kr.admitted()), ([], []))

    def test_a_keep_window_pass_admits_below_k_star_only(self):
        kr, res = self.held_after({'stops': [{'kind': 'keep_window', 'run': RUN, 'k_star': 2}],
                                   'outcome': {'2': 'not_kept_run_stopped'}})
        self.assertEqual((res['rc'], res['hold'], res['admitted'], kr.status()), (4, None, [0, 1], 'stopped'))
        self.assertEqual([(r, x['k_star']) for r, x in self.stops], [(RUN, 2)])

    def test_a_row_kept_with_another_stop_holds(self):
        for other in ({'kind': 'not_read'}, {'kind': 'refused_output'}, {'kind': 'keep_window', 'run': RUN}):
            with self.subTest(other=other):
                rid = f'{RUN}-o{len(self.reader.launched)}'
                self.log_runs(rid)
                self.say({'stops': [{'kind': 'keep_window', 'run': rid, 'k_star': 5}, dict(other, run=rid)]})
                kr = self.open(run_id=rid)
                res = self.cycle(kr, [0, 1, 2], run=rid)
                self.assertEqual((res['hold'], res['admitted'], self.gate.calls), ('table_problem', [], []))
                self.assertEqual(self.stops, [])
                kr.close()

    def test_a_row_kept_at_or_after_k_star_holds(self):
        for k_star in (1, 2):                                                # n = k* and n > k* kept
            with self.subTest(k_star=k_star):
                rid = f'{RUN}-k{k_star}'
                self.log_runs(rid)
                self.say({'stops': [{'kind': 'keep_window', 'run': rid, 'k_star': k_star}]})
                kr = self.open(run_id=rid)
                res = self.cycle(kr, [0, 1, 2], run=rid)
                self.assertEqual((res['hold'], res['admitted']), ('table_problem', []))
                kr.close()

    def test_stops_that_are_not_the_exit_codes_hold(self):
        none_kept = {str(k): 'not_kept_pass_stopped' for k in range(3)}
        for i, (instruction, rc) in enumerate((({'report': {'stops': [{'kind': 'not_read'}]}, 'outcome': none_kept}, 0),
                                               ({'stops': [{'kind': 'not_read'}], 'report': {'stops': []},
                                                 'outcome': none_kept}, 4))):
            with self.subTest(rc=rc):
                rid = f'{RUN}-x{i}'
                self.log_runs(rid)
                self.say(instruction)
                kr = self.open(run_id=rid)
                try:
                    res = self.cycle(kr, [0, 1, 2], run=rid)
                except Exception as e:                                       # noqa: BLE001 - held, never a crash
                    self.fail(f'the pass raised {type(e).__name__}: {e}')
                self.assertEqual((res['rc'], res['hold'], res['admitted']), (rc, 'table_problem', []))
                kr.close()

    def test_a_negative_k_star_holds(self):
        try:
            kr, res = self.held_after({'stops': [{'kind': 'keep_window', 'run': RUN, 'k_star': -1}],
                                       'outcome': {str(k): 'not_kept_run_stopped' for k in range(3)}})
        except Exception as e:                                               # noqa: BLE001 - held, never a crash
            self.fail(f'the pass raised {type(e).__name__}: {e}')
        self.assertEqual((res['rc'], res['hold'], self.stops), (4, 'table_problem', []))

    def test_another_runs_keep_window_stop_holds(self):
        kr, res = self.held_after({'stops': [{'kind': 'keep_window', 'run': 'r2-other-run', 'k_star': 5}]})
        self.assertEqual((res['hold'], res['admitted'], self.stops), ('table_problem', [], []))

    def test_a_table_without_every_n_holds(self):
        kr, res = self.held_after({'drop_rows': 1})
        self.assertEqual((res['hold'], res['admitted']), ('table_problem', []))

    def test_a_row_kept_without_a_pass_holds(self):
        kr, res = self.held_after({'verdict': {'1': 'FAIL'}})
        self.assertEqual((res['hold'], res['admitted']), ('table_problem', []))

    def test_an_admitted_example_that_a_later_table_drops_holds(self):
        self.say({}, {'outcome': {'0': 'dropped'}})
        kr = self.open()
        self.cycle(kr, [0])
        self.clock.advance(60)
        res = self.cycle(kr, [1])
        self.assertEqual((res['hold'], res['admitted']), ('contradiction', []))

    def test_an_admitted_example_not_kept_after_another_stop_is_no_contradiction(self):
        self.say({}, {'outcome': {'0': 'not_kept_pass_stopped', '1': 'not_kept_pass_stopped'},
                      'stops': [{'kind': 'not_read'}]})
        kr = self.open()
        self.cycle(kr, [0])
        self.clock.advance(60)
        res = self.cycle(kr, [1])
        self.assertEqual((res['hold'], res['admitted'], [a['n'] for a in kr.admitted()]), ('screen_stop', [], [0]))

    def test_exit_5_is_journalled_and_the_pass_runs_again_under_a_new_id(self):
        self.say({'rc': 5}, {})
        kr = self.open()
        for i in (0, 1):
            self.offer(kr, i)
        self.read(kr)
        with self.assertRaises(KT.KeepError):
            kr.run_pass()
        self.assertEqual([(e['ev'], e.get('rc')) for e in self.journal()[-2:]], [('pass', 5), ('pass_closed', None)])
        res = kr.run_pass()
        self.assertEqual((res['pass_id'], res['admitted']), ('p0001', [0, 1]))

    def test_no_dispatch_after_an_exit_5_pass(self):
        self.say({'rc': 5}, {})
        kr = self.open()
        self.offer(kr, 0)
        self.read(kr)
        with self.assertRaises(KT.KeepError):
            kr.run_pass()
        self.offer(kr, 1)
        n = len(self.journal())
        with self.assertRaises(KT.KeepError):                               # exit 5 wrote no table: not passed
            kr.dispatch()
        self.assertEqual(len(self.journal()), n)
        self.assertEqual(kr.run_pass()['admitted'], [0])
        self.assertEqual(kr.dispatch(), 'k0001')

    def test_a_row_with_another_render_holds(self):
        kr, res = self.held_after({'shot': {'1': '0' * 64}})
        self.assertEqual((res['hold'], res['admitted'], self.gate.loads), ('table_problem', [], []))

    def test_record_stop_needs_the_open_run_and_repeats_the_same_record(self):
        self.say({'stops': [{'kind': 'keep_window', 'run': RUN, 'k_star': 2}],
                  'outcome': {'2': 'not_kept_run_stopped'}})
        calls = []

        def hook(run_id, rec):
            calls.append((run_id, rec))
            if len(calls) == 1:
                raise OSError('D: went away')
        kr = self.open(stop_hook=hook)
        with self.assertRaises(OSError):
            self.cycle(kr, [0, 1, 2])
        kr.close()
        n = len(self.journal())
        with self.assertRaises(KT.KeepError):                               # a closed KeepRun writes nothing
            kr.record_stop()
        self.assertEqual((len(calls), len(self.journal())), (1, n))
        kr = self.open(stop_hook=hook)
        kr.record_stop()
        kr.record_stop()
        self.assertEqual((len(calls), calls[0] == calls[1]), (2, True))    # the same record again, then once
        self.assertEqual([e['ev'] for e in self.journal()][-3:], ['stop', 'pass_closed', 'stop_recorded'])

    def test_exit_2_holds(self):
        kr, res = self.held_after({'rc': 2})
        self.assertEqual((res['hold'], res['admitted']), ('screen_refused', []))

    def test_a_pass_folder_left_by_a_crash_gives_a_new_pass_id(self):
        self.say({})
        kr = self.open()
        self.offer(kr, 0)
        self.read(kr)
        os.makedirs(os.path.join(self.data_root, RUN, 'passes', 'p0000'))
        self.assertEqual(kr.run_pass()['pass_id'], 'p0000.1')



class Crash(BaseException):
    """The process dies before this journal line is written (a test's crash)."""


def shape(journal, run):
    """A journal without its times, with the run ID and every sha256 replaced by names in order of first use: two
    runs of the same steps have the same shape."""
    alias = {}

    def norm(v):
        if isinstance(v, str):
            if KT.SHA_RE.fullmatch(v):
                return alias.setdefault(v, f'h{len(alias)}')
            return v.replace(run, '<run>')
        if isinstance(v, list):
            return [norm(x) for x in v]
        if isinstance(v, dict):
            return {k: norm(x) for k, x in v.items() if not k.endswith('_utc')}
        return v
    return [norm(e) for e in journal]


class TestPassClosed(FakeScreen):
    """M1: a crash between a pass line and its pass_closed line, at each point. A new KeepRun finishes the pass, and
    the journal ends as the uncrashed run's; no read is dispatched until the pass is closed."""
    SCENARIOS = {
        'keep_window': ({'stops': [{'kind': 'keep_window', 'run': '{rid}', 'k_star': 3}],
                         'outcome': {'3': 'not_kept_run_stopped', '4': 'not_kept_run_stopped'}}, (),
                        [('admit', 1), ('admit', 2), ('admit', 3), ('stop', 1), ('pass_closed', 1),
                         ('stop_recorded', 1)]),
        'gate_refused': ({}, (2,), [('admit', 1), ('admit', 2), ('hold', 1), ('pass_closed', 1)]),
        'screen_stop': ({'stops': [{'kind': 'not_read'}], 'outcome': {str(k): 'not_kept_pass_stopped'
                                                                       for k in range(5)}}, (),
                        [('hold', 1), ('pass_closed', 1)]),
        'table_problem': ({'drop_rows': 1}, (), [('hold', 1), ('pass_closed', 1)]),
        'screen_refused': ({'rc': 2}, (), [('hold', 1), ('pass_closed', 1)]),
        'exit_5': ({'rc': 5}, (), [('pass_closed', 1)]),
    }

    def prepare(self, rid, name):
        instruction, refuse, _ = self.SCENARIOS[name]
        self.say(json.loads(json.dumps(instruction).replace('{rid}', rid)))
        self.log_runs(rid)
        for k in refuse:
            self.gate.refuse.add(f'submitted:{rid}:{k}')
        kr = self.open(run_id=rid)
        for i in range(5):
            self.assertEqual(self.offer(kr, i, run=rid), 'queued')
        self.read(kr)
        self.clock.advance(5)
        return kr

    def run_it(self, kr):
        try:
            return kr.run_pass()
        except KT.KeepError:                                                 # exit 5
            return None

    def crash_before(self, kr, kind, nth):
        real, seen = kr._write_journal_line, []

        def write(ev, create=False):
            if ev['ev'] == kind:
                seen.append(ev)
                if len(seen) == nth:
                    raise Crash(f'before {kind} #{nth}')
            return real(ev, create)
        kr._write_journal_line = write

    def test_a_crash_at_each_point_ends_as_the_uncrashed_run(self):
        for name, (_, _, points) in self.SCENARIOS.items():
            ref = f'{RUN}-{name}-ref'
            kr = self.prepare(ref, name)
            self.run_it(kr)
            kr.close()
            want = shape(self.journal(ref), ref)
            self.assertEqual(want[-1]['ev'] if name != 'keep_window' else want[-2]['ev'], 'pass_closed')
            for kind, nth in points:
                with self.subTest(scenario=name, before=(kind, nth)):
                    rid = f'{RUN}-{name}-{kind}{nth}'
                    kr = self.prepare(rid, name)
                    self.crash_before(kr, kind, nth)
                    with self.assertRaises(Crash):
                        kr.run_pass()
                    kr.close()
                    self.assertNotEqual(shape(self.journal(rid), rid), want)
                    kr = self.open(run_id=rid)                               # the restart finishes the pass
                    kr.record_stop()                                         # the launcher's restart step
                    self.assertEqual(shape(self.journal(rid), rid), want)
                    self.assertEqual(len(self.pass_dirs(rid)), 1)            # no second screen pass
                    kr.close()

    def test_no_dispatch_until_the_open_pass_is_finished(self):
        self.say({})
        kr = self.open()
        for i in range(3):
            self.offer(kr, i)
        self.read(kr)
        self.crash_before(kr, 'admit', 1)
        with self.assertRaises(Crash):
            kr.run_pass()
        kr.close()
        os.rename(self.data_root, self.data_root + '.away')                 # D: down at the restart
        kr = self.open()
        os.rename(self.data_root + '.away', self.data_root)
        self.assertEqual((kr.admitted(), kr.status(), self.journal()[-1]['ev']), ([], 'idle', 'pass'))
        self.assertEqual(self.offer(kr, 3), 'queued')
        n = len(self.journal())
        with self.assertRaises(KT.KeepError):                               # the pass is not closed
            kr.dispatch()
        self.assertEqual((len(self.journal()), self.reader.launched[1:]), (n, []))
        res = kr.run_pass()                                                  # finishes p0000, runs no new pass
        self.assertEqual((res['pass_id'], res['admitted'], self.pass_dirs()), ('p0000', [0, 1, 2], ['p0000']))
        self.assertEqual(self.journal()[-1]['ev'], 'pass_closed')
        self.assertEqual(kr.dispatch(), 'k0001')


class TestJournalFields(FakeScreen):
    """S4: every journal line is checked field by field on replay, and the order of a pass's follow-up too."""

    def full_journal(self):
        """A run's journal with every event kind: a lost read and its re-launch, a pass with a gate hold, a release,
        and a pass that stops at k*."""
        self.say({}, {'stops': [{'kind': 'keep_window', 'run': RUN, 'k_star': 4}],
                      'outcome': {'4': 'not_kept_run_stopped'}})
        self.gate.refuse.add(f'submitted:{RUN}:1')
        kr = self.open()
        for i in range(3):
            self.offer(kr, i)
        self.reader.lose.add(('k0000', 1))
        kr.dispatch()
        self.assertEqual(kr.collect(), 'lost')
        kr.relaunch()
        self.clock.advance(400)
        self.assertEqual(kr.collect(), 'done')
        self.assertEqual(kr.run_pass()['hold'], 'gate_refused')
        kr.release('2026-11-20 coordinator: test release')
        self.gate.refuse.clear()
        self.clock.advance(60)
        self.assertEqual(self.cycle(kr, [3, 4])['admitted'], [1, 2, 3])
        kr.close()
        jp = os.path.join(self.state_root, RUN, KT.JOURNAL)
        with open(jp, 'rb') as f:
            lines = f.read().splitlines(True)
        self.assertEqual({json.loads(x)['ev'] for x in lines}, set(KT.EVENTS))
        return jp, lines

    def write(self, jp, lines):
        with open(jp, 'wb') as f:
            f.write(b''.join(lines))

    def refused(self, why):
        try:
            kr = self.open()
        except Exception as e:                                               # noqa: BLE001 - only a KeepError
            self.assertIsInstance(e, KT.KeepError, f'{why}: {type(e).__name__}: {e}')
        else:
            kr.close()
            self.fail(f'{why}: the run opened')

    def test_every_field_of_every_line_is_checked(self):
        jp, lines = self.full_journal()

        def wrong(v):
            return (7 if isinstance(v, str) else 'x' if isinstance(v, (bool, int, float)) else [] if v is None
                    else {'x': 1} if isinstance(v, list) else ['x'])
        for i, line in enumerate(lines):
            ev = json.loads(line)
            bads = [(f'{k} wrong', dict(ev, **{k: wrong(v)})) for k, v in ev.items() if k != 'ev']
            bads += [(f'{k} gone', {x: y for x, y in ev.items() if x != k}) for k in ev if k != 'ev']
            bads.append(('an extra field', dict(ev, zz=1)))
            for what, bad in bads:
                with self.subTest(line=i + 1, ev=ev['ev'], what=what):
                    self.write(jp, lines[:i] + [(json.dumps(bad, sort_keys=True, separators=(',', ':')) + '\n')
                                                .encode()] + lines[i + 1:])
                    self.refused(f'line {i + 1} ({ev["ev"]}): {what}')
        self.write(jp, lines)
        self.assertEqual(self.open().status(), 'stopped')

    def test_a_pass_line_with_reads_null_is_refused(self):
        jp, lines = self.full_journal()
        i = next(i for i, x in enumerate(lines) if json.loads(x)['ev'] == 'pass')
        self.write(jp, lines[:i] + [lines[i].replace(b'"reads":["k0000"]', b'"reads":null')] + lines[i + 1:])
        self.refused('a pass line with reads null')

    def test_a_pass_closed_without_its_stop_is_refused(self):
        jp, lines = self.full_journal()
        evs = [json.loads(x)['ev'] for x in lines]
        stop = evs.index('stop')
        self.assertEqual(evs[stop + 1:], ['pass_closed', 'stop_recorded'])
        self.write(jp, lines[:stop] + [lines[stop + 1]])
        self.refused('a pass closed without its keep-window stop')

    def test_an_admit_after_its_pass_is_closed_is_refused(self):
        self.say({})
        kr = self.open()
        self.cycle(kr, [0, 1])
        kr.close()
        jp = os.path.join(self.state_root, RUN, KT.JOURNAL)
        with open(jp, 'rb') as f:
            lines = f.read().splitlines(True)
        self.assertEqual([json.loads(x)['ev'] for x in lines[-3:]], ['admit', 'admit', 'pass_closed'])
        self.write(jp, lines[:-2] + [lines[-1], lines[-2]])
        self.refused('an admit after its pass is closed')


class TestPlaces(unittest.TestCase):
    """S1: keep_time's real place checks (KeepCase replaces them with fixture checks)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='places_', dir=BASE)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for name in ('D_MOUNT', 'D_DATA', 'LAPTOP_DISK'):
            self.addCleanup(setattr, KT, name, getattr(KT, name))

    def test_the_data_root_is_a_folder_strictly_under_d_chargen_data_on_d(self):
        check = REAL_DATA_ROOT_PROBLEM
        home = os.path.expanduser('~')
        for path in (home, os.path.join(home, 'x'), '/tmp', '/mnt/c', '/data', KT.D_DATA, KT.D_DATA + '_x/y',
                     '/data/other', KT.D_DATA + '/../other', ROOT):
            with self.subTest(path=path):
                self.assertIn(f'is not under {KT.D_DATA}/', check(path) or '')
        if os.path.ismount('/data') and os.path.isdir('/data/chargen_data/agent_tmp'):
            self.assertIsNone(check('/data/chargen_data/agent_tmp'))      # the real D:
        # the rest with stand-in constants: D_DATA a folder of this test, D_MOUNT a mount point or not
        top = os.path.join(self.tmp, 'D', 'chargen_data')
        data, elsewhere = os.path.join(top, 'run_data'), os.path.join(self.tmp, 'elsewhere')
        for d in (data, elsewhere):
            os.makedirs(d)
        os.symlink(elsewhere, os.path.join(top, 'link'))
        KT.D_DATA, KT.D_MOUNT = top, os.path.join(self.tmp, 'D')
        self.assertIn('is not under', check(os.path.join(top, 'link')) or '')     # the real path counts
        self.assertIn('is not mounted', check(data) or '')                         # D_MOUNT is no mount point
        KT.D_MOUNT = '/'                                                     # a mount, but not this folder's
        KT.LAPTOP_DISK = self.tmp                                            # device, or the laptop's
        self.assertIn('is not on D:\'s device', check(data) or '')

    def test_the_state_root_is_on_the_laptops_ext4_disk(self):
        check = REAL_STATE_ROOT_PROBLEM
        for path in ('/mnt', '/mnt/c', '/data', '/data/chargen_data', os.path.join(self.tmp, 'missing')):
            with self.subTest(path=path):
                self.assertIsNotNone(check(path))
        home = os.path.expanduser('~')
        if KT._fs_type(home) == 'ext4':
            self.assertIsNone(check(home))
        tmpfs = None                                                         # a RAM disk, made "the laptop's disk"
        with open('/proc/self/mounts') as f:
            for line in f:
                parts = line.split()
                if len(parts) > 2 and parts[2] == 'tmpfs' and not parts[1].startswith('/mnt') \
                        and os.path.isdir(parts[1]) and os.access(parts[1], os.R_OK):
                    tmpfs = parts[1]
                    break
        if tmpfs is None:
            self.skipTest('no tmpfs mount to test the ext4 check with')
        KT.LAPTOP_DISK = tmpfs
        self.assertIn('not ext4', check(tmpfs) or '')


if __name__ == '__main__':
    unittest.main()
