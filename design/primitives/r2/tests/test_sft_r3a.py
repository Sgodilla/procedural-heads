"""r2/tests/test_sft_r3a.py (package R2i-a): R3a's loss-mask fork (r2/loss_labels_r3a.py) and SFT writer
(r2/sft_r3a.py).

  TestLossFork    the fork equals r2/loss_labels.py when the system text is plans.SYSTEM['code'] (ids, labels, info,
                  token counts) on every fixture; masked_loss_problems_r3a passes on every fixture and catches loss on
                  each masked kind (bos, system, user, tool result, image, assistant_context, think prefix, the newline
                  after <|im_end|>) by that kind's own rule, TRL's generation-block mask, a solver <|im_end|> without
                  loss, and messages built under another system text (its guard); a checker that raises fails;
                  record_tokens is len(ids) under the record's own system text and refuses a text whose sha differs.
  TestTrainLine   train_line's bytes (json.dumps + '\\n', ASCII, no NaN, training-view keys only).
  TestKeepRules   keep_problems' shape [(rule, why)] and each rule (a) failed_turn, (b) rebuild, (c) export, (e)
                  length, in order; a failed assistant_context cell passes; dry=False (the default) refuses a dry-run
                  record and dry=True a production one (the exporter's N4).
  TestBuild       a build on a small dataset under D: (the arm's mix patched to 2 full + 2 small): the files, the
                  manifest's keys (L2a's list), line-for-line sft and train bytes, the images, the mask over every line;
                  refusals: a short mix, each dry marker in production, a dry build without every marker, an outcome
                  log that disagrees with the admits, a kept record that fails a keep rule, a recount, a second record
                  of a person, a gate refusal, an image missing, re-encoded or of another size, a reused build folder,
                  a root off D:; reward and timing values change neither the kept set nor the train bytes; the dry
                  build's manifest (not_for_training, provisional pins and the pins file's sha256, the mix reported;
                  a pins file changed before the exports (their reports' pins_sha256, N2) or after them, or without
                  the tree's r3a_markers.py beside it, refuses); the production manifest's pins_file_sha256 is
                  the exports' (N2); the dev build. TESTP: a test list holding a kept small train
                  row's prompt_key refuses in both modes; r3a refuses a missing or empty
                  list, dry records it as absent; the list's sha, its rows (test-split small rows only) and plan.json's
                  test_list pin (a different caller pin refuses); 'contained' is reported. Blocks:
                  the split block IDs come from R2g-a's SPLITS / FULL_SPLITS (a stand-in with made-up blocks), the
                  kind from the ledger given (a temp ledger); a production build refuses the dev block ID and a dry
                  build the train one; only R2g-a's select_kept.
                  P26b's kept manifest in the ruled top-level form: a 'runs' block, a missing key, a records
                  row that is not its admit's, or wrong counts (counts.offered == len(offered)) refuse; the gate's
                  subjects carry dataset_run_id. outcomes {item id: outcome}, one per task-list item; build_from_root
                  on P26b's root layout, refusing an outcome log or plan.json that is not at the manifest's sha256.
  TestLiveSplits  once R2g-a's families_r3a.py is in the tree: its train and dev blocks have kinds r3a_trn and r3a_dev
                  in photoreal/block_ledger.json; its real rows (its own FakeSource) are read through its item_fields
                  (small rows by id, full entries by spec.task_id), kept by its select_kept, and its test rows pass
                  read_test_list with prompt_keys apart from the kept train rows'.
  TestMust1       a fresh -I child runs keep_problems and a dev build: r2.drive is never imported; the writer's source
                  reads no timing or reward key and saves no image.
  TestCommitCheck commit_problems against HEAD: unchanged files pass; a changed file and a bad commit are named.

The HDRI rule is a stub (made-up ids), the pins are a temp copy of runner/r3a_pins.py with values (the tag is
r3a_markers.LICENCE_TAG, and a byte copy of runner/r3a_markers.py sits beside it: P24c), the R26 sources and
the system text are temp files, the gate is a fake with runner/r3a_gate.Gate's shape. Records, images and builds live
in the test's own folder under CHARGEN_TEST_TMP (D:), and setUp asserts every path lies under it.

    CHARGEN_TEST_TMP=<D: folder> R2_TEST_TMP=<ext4 folder> nice -n 19 ~/venvs/chargen-model/bin/python -I -B \\
        design/primitives/r2/tests/test_sft_r3a.py [-k PATTERN]
"""
import re
import copy
import hashlib
import importlib.util
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from unittest import mock

_spec = importlib.util.spec_from_file_location('r2_testlib', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                          'r2_testlib.py'))
T = importlib.util.module_from_spec(_spec)
sys.modules['r2_testlib'] = T
_spec.loader.exec_module(T)
T.require_lfm3()           # r2 loads only with the LFM3 tokenizer and chat template
LL, SFT, L, P, O = T.load_r2('r2.loss_labels_r3a', 'r2.sft_r3a', 'r2.loss_labels', 'r2.plans', 'r2.oracle_r2')
EX = SFT.EX
ROOT = os.path.dirname(os.path.dirname(T.PRIM))
PINS_SRC = os.path.join(ROOT, 'runner', 'r3a_pins.py')
MARKERS_SRC = os.path.join(ROOT, 'runner', 'r3a_markers.py')   # P24c: r3a_pins.py loads it from its own folder
D_TMP = os.environ.get('CHARGEN_TEST_TMP') or ''
if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import needs_file  # noqa: E402
# photoreal/split_guard.py's LEDGER: $CHARGEN_LEDGER, else the repository's photoreal/block_ledger.json (private)
LEDGER_PATH = os.environ.get('CHARGEN_LEDGER') or 'photoreal/block_ledger.json'
IGNORE = -100


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode('utf-8')).hexdigest()




def _markers_tag():
    """runner/r3a_markers.py's LICENCE_TAG (P24c: LICENCE_TAG_R3A, once pinned, must equal it), loaded by path."""
    spec = importlib.util.spec_from_file_location('sft_r3a_test_markers', MARKERS_SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.LICENCE_TAG


TAG = _markers_tag()
ORACLE = 'oracle_r2:5ab17dec'
SYSTEM_FILE = 'system_r3a_code.txt'
SYSTEM_TEXT = ('You shape one photoreal head with the r3a library in Python cells, and you measure the face against '
               'the references before every change you make, then submit it.')
SYSTEM = {'file': SYSTEM_FILE, 'sha256': sha(SYSTEM_TEXT)}
PINS = {'PREREG_R3A_SHA256': '2' * 64, 'LICENCE_TAG_R3A': TAG, 'SYSTEM_PINS_R3A': {SYSTEM_FILE: SYSTEM['sha256']},
        'K_TABLE_R3A_SHA256': None, 'ORACLE_MODEL_R3A': ORACLE}
LIB_DOC = 'Widen or narrow the nasal bridge in whole millimetres while the tip stays where it was.'
RUN = 'r3a-wtest-01'
DRY_RUN = 'r3a-dry-wtest-01'
DS_RUN = 'r3a-keeprun-wtest-01'          # the kept manifest's dataset_run_id (KeepRun's id; not the records' run id)
# TESTP's default test list: one small row of the test split whose prompt no train row has
TEST_ROWS = [{'id': 'r3a_test_small_000', 'kind': 'small', 'person': 'dev31201', 'split': 'test',
              'prompt': 'prompt-test-0', 'instruction': 'Make the nose 2.0 mm narrower.'}]
IMG_SIZE = [64, 48]
# Made-up blocks (neither R2g-a's nor the real ledger's): the writer must read the block IDs from families_r3a and the
# kind from the ledger it is given, never from literals of its own. TRN2 is an r3a_trn block that is not the train
# split.
TRN_BLOCK, DEV_BLOCK, EVAL_BLOCK, TRN2_BLOCK = ('dev31000-dev31009', 'dev31100-dev31104', 'dev31200-dev31209',
                                               'dev31300-dev31309')
TRN_P, DEV_P, TRN2_P = ('dev31001', 'dev31002', 'dev31003'), ('dev31101', 'dev31102'), ('dev31301', 'dev31302')
LEDGER = {'version': 1, 'about': 'test_sft_r3a', 'uses': [], 'blocks': [
    {'block': TRN_BLOCK, 'split': 'dev', 'lo': 31000, 'hi': 31009, 'kind': 'r3a_trn', 'use_n': 8},
    {'block': DEV_BLOCK, 'split': 'dev', 'lo': 31100, 'hi': 31104, 'kind': 'r3a_dev', 'use_n': 4},
    {'block': EVAL_BLOCK, 'split': 'dev', 'lo': 31200, 'hi': 31209, 'kind': 'r3a_eval', 'use_n': 8},
    {'block': TRN2_BLOCK, 'split': 'dev', 'lo': 31300, 'hi': 31309, 'kind': 'r3a_trn', 'use_n': 8}]}


def splits(train=TRN_BLOCK, dev=DEV_BLOCK, full_train=None, train_kind='r3a_trn'):
    """A stand-in for R2g-a's r2/families_r3a.py: SPLITS and FULL_SPLITS in its shape."""
    tr, dv = {'kind': train_kind, 'block': train}, {'kind': 'r3a_dev', 'block': dev}
    return types.SimpleNamespace(SPLITS={'train': tr, 'test': {'kind': 'r3a_test', 'block': EVAL_BLOCK}, 'dev': dv},
                                 FULL_SPLITS={'train': dict(tr, block=full_train or train, n=2), 'dev': dict(dv, n=1)})


class StubRule:
    @staticmethod
    def offered(hdri_id, entries=None, md5=None):
        return hdri_id == 'stubsky_open', 'test stub'

    @staticmethod
    def drawable(hdri_id, md5=None, entries=None):
        return hdri_id == 'stubsky_open', 'test stub'


class FakeGate:
    """runner/r3a_gate.Gate's shape: Gate(table, tsha, report, rsha).check(kind, subject) -> row, or raises."""
    refuse = set()
    calls = []

    def __init__(self, table_path, table_sha256, report_path, report_sha256):
        self.pins = (table_path, table_sha256, report_path, report_sha256)

    def check(self, kind, subject):
        FakeGate.calls.append((kind, copy.deepcopy(subject)))
        if kind != 'submitted' or subject['person_id'] in FakeGate.refuse:
            raise ValueError('test gate: refused')
        return {'verdict': 'PASS'}


def jpeg(size, shade):
    from PIL import Image                     # the test makes its fixtures; the writer never saves an image
    buf = io.BytesIO()
    Image.new('RGB', tuple(size), (shade, 100, 120)).save(buf, 'JPEG', quality=90)
    return buf.getvalue()


def cell(code, text='[cell ok]', ok=True, images=()):
    return {'name': 'python', 'args': {'code': code}, 'result': {'text': text, 'images': list(images), 'ok': ok}}


START = {'turn': -1, 'name': 'face.start_from', 'args': {}}


def runner_block(task_id, front, **kw):
    r = {'task_id': task_id, 'end_reason': 'submitted', 'submitted': True, 'same': True, 'rebuild_ok': True,
         'budget': None, 'timing': {'wall_s': 3.0, 'gen_s': 1.0, 'tool_s': 2.0, 'elapsed_s': 3.0},
         'recovered_faults': [], 'writer_mode': 'r3a', 'prereg_sha256': '2' * 64, 'k_table_sha256': None,
         'final_front': {'sha256': front, 'size': [512, 512]}, 'reward': {'total': 0.5}}
    r.update(kw)
    return r


def record(task, turns, log, person, task_id, run=RUN, block=TRN_BLOCK, evidence=(), **runner_kw):
    pv = {'model': ORACLE, 'run_id': run, 'seed': 7, 'world': 'real', 'licence_tag': TAG}
    meta = {'person_id': person, 'library': 'identity_v21', 'run': 'r3a', 'block': block,
            'runner': runner_block(task_id, sha(task_id + 'front'), **runner_kw)}
    return {'provenance': pv, 'task': dict(task, system=dict(SYSTEM)), 'turns': copy.deepcopy(turns),
            'server_calls': copy.deepcopy(log), 'undo_evidence': list(evidence), 'meta': meta}


def small_rec(person, task_id, delta=1.0, **kw):
    return record({'form': 'code', 'kind': 'small', 'family': 'face_delta', 'recovery': None},
                  [{'role': 'user', 'content': f'Make the nose {delta} mm wider.'},
                   {'role': 'assistant', 'content': '',
                    'calls': [cell(f'cg.face.adjust_nose_width(delta_mm={delta})', '[cell 1 ok]')]}],
                  [START, {'turn': 1, 'name': 'face.adjust_nose_width', 'args': {'delta_mm': delta}}], person,
                  task_id, **kw)


def full_rec(person, task_id, img_sha, **kw):
    """A full episode whose render result shows one image (img_sha, IMG_SIZE), with a failed masked cell first."""
    im = {'image_id': 'r1', 'size': list(IMG_SIZE), 'sha256': img_sha}
    turns = [{'role': 'user', 'content': f'Build the person in the reference photos as a photoreal head ({task_id}), '
                                         f'then submit.'},
             {'role': 'assistant_context', 'content': '',
              'calls': [cell('cg.renderr(views=["front"])', 'NameError: renderr', False)]},
             {'role': 'assistant', 'content': '',
              'calls': [cell('r = cg.render(views=["front"], tier="P1")', '[cell 2 ok; 1 image]', images=[im])]},
             {'role': 'assistant', 'content': '', 'calls': [cell('cg.submit()')]}]
    log = [START, {'turn': 2, 'name': 'render', 'args': {}}, {'turn': 3, 'name': 'submit', 'args': {}}]
    return record({'form': 'code', 'kind': 'full', 'family': 'full_episode', 'recovery': None,
                   'env': {'class': 'studio'}}, turns, log, person, task_id, **kw)


def undo_rec(person, task_id, **kw):
    turns = [{'role': 'user', 'content': 'Edit the character in this session.'},
             {'role': 'assistant_context', 'content': '',
              'calls': [cell('cg.face.adjust_chin_height(delta_mm=1.5)', 'ok')]},
             {'role': 'user', 'content': 'The last edit went the wrong way. Undo it and change chin height by -1.2 mm '
                                         'instead.'},
             {'role': 'assistant', 'content': '',
              'calls': [cell('cg.doc.undo(cells=1)\ncg.face.adjust_chin_height(delta_mm=-1.2)', '[cell 2 ok]')]}]
    log = [START, {'turn': 1, 'name': 'face.adjust_chin_height', 'args': {'delta_mm': 1.5}},
           {'turn': 3, 'name': 'doc.undo', 'args': {'cells': 1}},
           {'turn': 3, 'name': 'face.adjust_chin_height', 'args': {'delta_mm': -1.2}}]
    return record({'form': 'code', 'kind': 'small', 'family': 'recovery', 'recovery': 'undo_replace'}, turns, log,
                  person, task_id, evidence=[{'kind': 'instructed', 'turn': 3, 'instruction_turn': 2}], **kw)


def under(p, d):
    return os.path.commonpath([os.path.realpath(p), d]) == d


class Env(unittest.TestCase):
    """setUp: the test's folder under CHARGEN_TEST_TMP (D:), the pinned pins copy, the system text and R26 sources,
    the stub HDRI rule and the fake gate; every path is asserted under the folder. tearDown restores and deletes."""

    def setUp(self):
        if not D_TMP or not os.path.realpath(D_TMP).startswith('/data/chargen_data/'):
            self.skipTest('needs a test folder under /data/chargen_data/ (the SFT writer builds only under its data '
                          'root, and these tests keep their records and builds there): set $CHARGEN_TEST_TMP to one '
                          'and run this file directly (run_tests.py does not pass CHARGEN_ variables)')
        self.d = os.path.realpath(tempfile.mkdtemp(prefix='cgsft-r3a-', dir=D_TMP))
        self._saved = (EX.R3A_PINS_FILE, list(EX._RULE), LL.SYSTEM_DIR, dict(SFT._CACHE), dict(SFT.MIX),
                       os.environ.get('CHARGEN_RUN_LOG'), SFT._families)
        fam = splits()
        fam.select_kept = Dataset.select_kept               # the stand-in's select_kept is the one builds take
        fam.item_fields = Dataset.item_fields
        fam.prompt_key = Dataset.prompt_key
        SFT._families = lambda: fam
        self.ledger = self.write_ledger('ledger.json', LEDGER)
        os.environ['CHARGEN_RUN_LOG'] = self.path('env_runs.jsonl')
        EX.R3A_PINS_FILE = self.pins_file()
        EX._RULE[:] = [StubRule]
        sysdir = self.path('system')
        os.makedirs(sysdir)
        with open(os.path.join(sysdir, SYSTEM_FILE), 'w', encoding='utf-8') as f:
            f.write(SYSTEM_TEXT)
        LL.SYSTEM_DIR = sysdir
        lib = self.path('chargen_r3a')
        os.makedirs(lib)
        with open(os.path.join(lib, 'face.py'), 'w', encoding='utf-8') as f:
            f.write(f'def adjust_nose_bridge(delta_mm):\n    """{LIB_DOC}"""\n')
        SFT._CACHE['r26'] = EX.R26R3a(system_text=os.path.join(sysdir, SYSTEM_FILE), library=lib)
        SFT.MIX.clear()
        SFT.MIX.update({'full': 2, 'small': 2})
        FakeGate.refuse, FakeGate.calls = set(), []
        for p in (EX.R3A_PINS_FILE, LL.SYSTEM_DIR, lib, os.environ['CHARGEN_RUN_LOG'], self.ledger):
            self.assertTrue(under(p, self.d), p)

    def tearDown(self):
        pins, rule, sysdir, cache, mix, log, fam = self._saved
        EX.R3A_PINS_FILE, EX._RULE[:], LL.SYSTEM_DIR, SFT._families = pins, rule, sysdir, fam
        SFT._CACHE.clear()
        SFT._CACHE.update(cache)
        SFT.MIX.clear()
        SFT.MIX.update(mix)
        if log is None:
            os.environ.pop('CHARGEN_RUN_LOG', None)
        else:
            os.environ['CHARGEN_RUN_LOG'] = log
        shutil.rmtree(self.d, ignore_errors=True)

    def path(self, *parts):
        p = os.path.join(self.d, *parts)
        self.assertTrue(under(p, self.d), p)
        return p

    def write_ledger(self, name, led):
        p = self.path(name)
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(led, f)
        return p

    @contextmanager
    def sub(self, name):
        """A second dataset in one test: self.d points at a new folder under the test's folder for the block."""
        d = self.path(name)
        os.makedirs(d)
        self.d, saved = d, self.d
        try:
            yield d
        finally:
            self.d = saved

    def pins_file(self, name='pins', markers=True, **over):
        """runner/r3a_pins.py with PINS (and over) written in, in <name>/runner/, with a byte copy of
        runner/r3a_markers.py beside it (markers=False: none)."""
        src = open(PINS_SRC, encoding='utf-8').read()
        for k, v in dict(PINS, **over).items():        # the pin's own line, whatever it holds (None, or PREREG_R3a's value)
            pat = re.compile(rf'^{re.escape(k)} = .*$', re.M)
            self.assertEqual(len(pat.findall(src)), 1, k)
            src = pat.sub(lambda m, k=k, v=v: f'{k} = {v!r}', src, count=1)
        p = self.path(name, 'runner', 'r3a_pins.py')
        os.makedirs(os.path.dirname(p))
        with open(p, 'w', encoding='utf-8') as f:
            f.write(src)
        if markers:
            shutil.copyfile(MARKERS_SRC, os.path.join(os.path.dirname(p), 'r3a_markers.py'))
        return p


# ------------------------------------------------------------------------------------------------ the loss fork
def fixtures():
    return {'small': small_rec(TRN_P[0], 't-small-1'), 'undo': undo_rec(TRN_P[1], 't-undo-1'),
            'full': full_rec(TRN_P[2], 't-full-1', '9' * 64)}


def red_positions(view, system_text, ids, labels, info):
    """{masked kind: an index into ids of one token of that kind} for the red cases (E7's TestLossMask, forked)."""
    text, spans = info['text'], info['spans']
    tok = P.ME.tok()
    enc = tok.encode(text, add_special_tokens=False)
    img = P.ME.image_token_id()
    sizes = iter([x['size'] for m, _ in LL.train_messages_r3a(view, system_text) if isinstance(m.get('content'), list)
                  for x in m['content'] if x.get('type') == 'image'])
    where, pos = [], 0
    for tid, off in zip(enc.ids, enc.offsets):
        where.append((pos, off, tid))
        pos += P.ME.image_tokens(*next(sizes)) if tid == img else 1

    def first(pred):
        return next(p for p, (a, b), tid in where if pred(a, b, tid))
    ctx = [t for t in view['turns'] if t['role'] == 'assistant_context'][0]
    ctx_at = text.find('<think></think>' + LL.markup(ctx) + '<|im_end|>') + len('<think></think>')
    sys_at = text.find('<|im_start|>system\n') + len('<|im_start|>system\n')
    user_at = text.find('<|im_start|>user\n') + len('<|im_start|>user\n')
    tool_at = text.find('<tool_response>\n') + len('<tool_response>\n')
    return {'system': first(lambda a, b, t: a >= sys_at), 'user': first(lambda a, b, t: a >= user_at),
            'tool result': first(lambda a, b, t: a >= tool_at), 'image': first(lambda a, b, t: t == img),
            'assistant_context': first(lambda a, b, t: a >= ctx_at),
            'think prefix': first(lambda a, b, t: a >= spans[0][0] - len('</think>')),
            'newline after <|im_end|>': first(lambda a, b, t: a >= spans[0][1]), 'bos': 0}


class TestLossFork(Env):
    def test_fork_equals_loss_labels_under_r2s_system_text(self):
        st = P.SYSTEM['code']
        for name, rec in fixtures().items():
            view = EX.training_view(rec)[0]
            a = LL.loss_labels_r3a(view, st)
            b = L.loss_labels(view, 'code')
            self.assertEqual(a, b, name)
            self.assertEqual(LL.example_tokens_r3a(view, st), L.example_tokens(view, 'code'), name)
            self.assertEqual(LL.train_messages_r3a(view, st), L.train_messages(view, 'code'), name)

    def problems(self, view, system_text, ids, labels, what):
        """masked_loss_problems_r3a; a checker that raises fails the test (a FAIL for the mutant harness, not an
        ERROR): a checker that crashes on a clean or a red case has not checked it."""
        try:
            return LL.masked_loss_problems_r3a(view, system_text, ids, labels)
        except Exception as e:                       # noqa: BLE001
            self.fail(f'{what}: the mask checker raised {type(e).__name__}: {str(e)[:200]}')

    def test_the_mask_holds_on_every_fixture(self):
        for name, rec in fixtures().items():
            view = EX.training_view(rec)[0]
            ids, labels, info = LL.loss_labels_r3a(view, SYSTEM_TEXT)
            self.assertEqual(self.problems(view, SYSTEM_TEXT, ids, labels, name), [], name)
            self.assertEqual(len(ids), LL.record_tokens(rec), name)
            self.assertEqual(len(ids), LL.record_tokens(view), name)
            self.assertTrue(any(x != IGNORE for x in labels), name)
            self.assertIn(SYSTEM_TEXT, info['text'])
            self.assertNotIn(P.SYSTEM['code'][:200], info['text'])

    def test_red_loss_on_each_masked_kind_is_caught(self):
        view = EX.training_view(fixtures()['full'])[0]
        ids, labels, info = LL.loss_labels_r3a(view, SYSTEM_TEXT)
        # each red case is caught by its own rule (the kind's message), not only by the final decoded-text check
        expect = {'system': 'of a system message', 'user': 'of a user message', 'tool result': 'of a tool message',
                  'image': 'loss on image', 'assistant_context': 'of a context message',
                  'think prefix': '(think prefix)', 'newline after <|im_end|>': '(newline after <|im_end|>)',
                  'bos': 'of a bos message'}
        positions = red_positions(view, SYSTEM_TEXT, ids, labels, info)
        self.assertEqual(set(positions), set(expect))
        for kind, p in positions.items():
            bad = list(labels)
            bad[p] = ids[p]
            probs = self.problems(view, SYSTEM_TEXT, ids, bad, kind)
            self.assertTrue(any(expect[kind] in x for x in probs), (kind, probs[:3]))
        # a message builder that ignores its system text: the checker's own guard names it (ids and labels made from
        # those same messages, so no token differs)
        real = LL.train_messages_r3a
        ids2, labels2, _ = LL.loss_labels_r3a(view, SYSTEM_TEXT + ' x')
        LL.train_messages_r3a = lambda v, st: real(v, SYSTEM_TEXT + ' x')
        try:
            probs = self.problems(view, SYSTEM_TEXT, ids2, labels2, 'the system text guard')
        finally:
            LL.train_messages_r3a = real
        self.assertIn('the system message is not the pinned system text', probs)
        text = info['text']
        gen = list(labels)                           # TRL's generation block: every assistant-role message
        enc = P.ME.tok().encode(text, add_special_tokens=False)
        k = text.find('<|im_start|>assistant\n')
        blocks = []
        while k >= 0:
            a = k + len('<|im_start|>assistant\n')
            blocks.append((a, text.find('<|im_end|>', a) + len('<|im_end|>\n')))
            k = text.find('<|im_start|>assistant\n', a)
        pos, img = 0, P.ME.image_token_id()
        sizes = iter([x['size'] for m, _ in LL.train_messages_r3a(view, SYSTEM_TEXT)
                      if isinstance(m.get('content'), list) for x in m['content'] if x.get('type') == 'image'])
        for tid, (a, b) in zip(enc.ids, enc.offsets):
            if tid == img:
                pos += P.ME.image_tokens(*next(sizes))
                continue
            if any(x <= a and b <= y for x, y in blocks):
                gen[pos] = ids[pos]
            pos += 1
        self.assertNotEqual(self.problems(view, SYSTEM_TEXT, ids, gen, 'generation block'), [], 'generation block')
        end = list(labels)
        last = max(i for i, x in enumerate(labels) if x != IGNORE)
        end[last] = IGNORE
        self.assertNotEqual(self.problems(view, SYSTEM_TEXT, ids, end, 'a solver <|im_end|>'), [],
                            'a solver <|im_end|>')
        other = self.problems(view, SYSTEM_TEXT + ' ', ids, labels, 'another system text')
        self.assertNotEqual(other, [], 'ids made under another system text')

    def test_record_tokens_reads_the_records_own_system_text(self):
        rec = fixtures()['small']
        self.assertEqual(LL.system_text_for(rec), SYSTEM_TEXT)
        for bad in ({'file': SYSTEM_FILE, 'sha256': '3' * 64}, {'file': 'missing.txt', 'sha256': SYSTEM['sha256']},
                    {'file': '../x', 'sha256': SYSTEM['sha256']}, None):
            r = copy.deepcopy(rec)
            r['task']['system'] = bad
            with self.assertRaises(ValueError):
                LL.record_tokens(r)
        self.assertEqual(SFT.TOKEN_BOUND, O.TOKEN_BOUND)


class TestTrainLine(Env):
    def test_train_line(self):
        view = EX.training_view(fixtures()['full'])[0]
        line = SFT.train_line(view)
        self.assertEqual(line, json.dumps(view) + '\n')
        self.assertTrue(line.isascii())
        self.assertEqual(json.loads(line), view)
        with self.assertRaises(ValueError):
            SFT.train_line(dict(view, meta={}))
        bad = copy.deepcopy(view)
        bad['turns'][0]['content'] = float('nan')
        with self.assertRaises(ValueError):
            SFT.train_line(bad)


class TestKeepRules(Env):
    def test_clean_records_pass(self):
        for name, rec in fixtures().items():
            self.assertEqual(SFT.keep_problems(rec), [], name)

    def test_each_rule(self):
        base = fixtures()['full']

        def probs(fn):
            r = copy.deepcopy(base)
            fn(r)
            return SFT.keep_problems(r)
        out = probs(lambda r: r['turns'][2]['calls'][0]['result'].update(ok=False))
        self.assertEqual([x[0] for x in out], ['a'])
        self.assertIn('failed_turn', out[0][1])
        self.assertEqual(probs(lambda r: r['turns'][3].update(calls=[]))[0][0], 'a')
        for k in ('submitted', 'same', 'rebuild_ok'):
            self.assertEqual([x[0] for x in probs(lambda r: r['meta']['runner'].update({k: False}))], ['b'], k)
            self.assertEqual([x[0] for x in probs(lambda r: r['meta']['runner'].pop(k))], ['b'], k)
        self.assertEqual([x[0] for x in probs(lambda r: r['meta']['runner'].update(rebuild={'equal': False}))], ['b'])
        self.assertEqual(probs(lambda r: r['meta']['runner'].update(rebuild={'equal': True})), [])
        self.assertEqual(probs(lambda r: r['meta']['runner'].update(rebuild=None)), [])
        self.assertEqual(probs(lambda r: r['meta']['runner'].update(
            rebuild={'same': True, 'rebuild_ok': True, 'status': 'ok', 'differs_in': None, 'guard': None,
                     'front_why': None, 'recovered_renders': 0})), [])
        self.assertEqual([x[0] for x in probs(lambda r: r['meta']['runner'].update(
            rebuild={'same': True, 'rebuild_ok': True, 'status': 'differs', 'differs_in': 'submit', 'guard': None,
                     'front_why': 'differs', 'recovered_renders': 0}))], ['b'])
        self.assertEqual([x[0] for x in probs(lambda r: r['meta'].update(run='r2'))], ['c'])
        self.assertEqual([x[0] for x in probs(lambda r: r['undo_evidence'].append({'kind': 'measured', 'turn': 3}))],
                         ['c'])
        EX.R3A_PINS_FILE = self.pins_file('pins_none', ORACLE_MODEL_R3A=None)
        out = SFT.keep_problems(base)
        self.assertEqual([x[0] for x in out], ['c'])
        self.assertIn('pins', out[0][1])
        EX.R3A_PINS_FILE = self.pins_file('pins_ok')
        SFT.TOKEN_BOUND, old = LL.record_tokens(base) - 1, SFT.TOKEN_BOUND
        try:
            out = SFT.keep_problems(base)
            self.assertEqual([x[0] for x in out], ['e'])
            SFT.TOKEN_BOUND = LL.record_tokens(base)
            self.assertEqual(SFT.keep_problems(base), [], 'the bound is <= 16,000, not <')
        finally:
            SFT.TOKEN_BOUND = old
        out = probs(lambda r: (r['turns'][2]['calls'][0]['result'].update(ok=False), r['meta'].update(run='r2'),
                               r['meta']['runner'].update(same=False)))
        self.assertEqual([x[0] for x in out], ['a', 'b', 'c'])
        self.assertTrue(all(isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], str) for x in out))

    def test_no_loss_turn_fails_rule_a(self):
        """m05: a record without a role 'assistant' turn fails rule (a) ('no loss turn')."""
        rec = fixtures()['small']
        rec['turns'] = [t for t in rec['turns'] if t['role'] != 'assistant']
        self.assertEqual(SFT.commit_problem(rec), 'failed_turn: no loss turn')
        self.assertIn(('a', 'failed_turn: no loss turn'), SFT.keep_problems(rec))

    def test_the_dry_flag(self):
        """N4: keep_problems is production by default (rule c refuses a dry-run record); dry=True takes only dry-run
        records."""
        prod = fixtures()['small']
        dry = small_rec(DEV_P[0], 't-small-d', run=DRY_RUN, block=DEV_BLOCK, dry_run=True)
        out = SFT.keep_problems(dry)
        self.assertEqual([x[0] for x in out], ['c'])
        self.assertIn('dry', out[0][1])
        self.assertEqual(SFT.keep_problems(dry, dry=True), [])
        out = SFT.keep_problems(prod, dry=True)
        self.assertEqual([x[0] for x in out], ['c'])
        self.assertIn('dry export', out[0][1])
        self.assertEqual(SFT.keep_problems(prod), [])

    def test_a_retried_oracle_cell_refuses_the_record(self):
        # oracle_r2 sends a failed cell once more, unchanged; both are 'assistant' turns (ruled 17 Nov: lost, never
        # rewritten or masked)
        r = fixtures()['full']
        failed = copy.deepcopy(r['turns'][2])
        failed['calls'][0]['result'].update(ok=False, text='RuntimeError: render busy', images=[])
        r['turns'].insert(2, failed)
        out = SFT.keep_problems(r)
        self.assertEqual([x[0] for x in out], ['a'])
        self.assertIn('failed_turn', out[0][1])

    def test_a_check_that_raises_is_a_problem(self):
        old = SFT.commit_problem
        SFT.commit_problem = lambda rec: 1 / 0
        try:
            out = SFT.keep_problems(fixtures()['small'])
        finally:
            SFT.commit_problem = old
        self.assertEqual(out, [('a', 'the check raised ZeroDivisionError')])

    def test_reward_and_timing_are_not_read(self):
        base = fixtures()['full']
        r = copy.deepcopy(base)
        r['meta']['runner']['reward'] = {'total': -99.0}
        r['meta']['runner']['timing'] = {'wall_s': 1e9}
        r['meta']['k'] = 3
        self.assertEqual(SFT.keep_problems(r), SFT.keep_problems(base))


# ------------------------------------------------------------------------------------------------ builds
class Dataset:
    """A closed dataset run under the test's D: folder, in P26b's layout: <root>/<run>/ (records.jsonl, images/),
    run_log.jsonl, plan.json (task_lists {small, full} pinned files: the items, small rows then full entries),
    outcome_log.jsonl and kept_manifest.json in the ruled form; the people table beside it; and the stand-ins
    select_kept, item_fields and prompt_key. outcomes: one per record, in the records' order (kept unless given).
    Small rows carry a 'prompt' (the stand-in prompt_key reads it). The test list (TESTP): test_rows (default: one
    test-split small row whose prompt no train row has) pinned in list_test.jsonl; plan_test puts its pin in
    plan.json's test_list."""

    def __init__(self, case, recs, outcomes=None, run=RUN, offered_delta=None, extra_kept=(), dataset_run=DS_RUN,
                 test_rows=None, plan_test=False):
        self.case = case
        self.test_rows = TEST_ROWS if test_rows is None else test_rows
        self.test_pin = self.write_test_list(self.test_rows)
        self.root = case.path('data')
        self.run_dir = os.path.join(self.root, run)
        os.makedirs(os.path.join(self.run_dir, 'images'))
        self.recs = recs
        self.lines = [json.dumps(r).encode('utf-8') for r in recs]
        with open(os.path.join(self.run_dir, 'records.jsonl'), 'wb') as f:
            f.write(b''.join(x + b'\n' for x in self.lines))
        for r in recs:
            for h, size in SFT.image_items(r):
                p = os.path.join(self.run_dir, 'images', f'{h}.jpg')
                if not os.path.exists(p):
                    with open(p, 'wb') as f:
                        f.write(case.images[h])
        self.run_log = os.path.join(self.root, 'run_log.jsonl')
        with open(self.run_log, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'run_id': run, 'model': ORACLE, 'seed': 7, 'world': 'real', 'mode': 'r3a',
                                'out_root': self.root, 'licence_tag': TAG}) + '\n')
        self.people = case.path('people.jsonl')
        with open(self.people, 'w', encoding='utf-8') as f:
            f.write(''.join(json.dumps({'person_id': r['meta']['person_id'], 'verdict': 'PASS'}) + '\n'
                            for r in recs))
        self.people_sha = sha(open(self.people, 'rb').read())
        tids = [r['meta']['runner']['task_id'] for r in recs]
        rows = [dict({'id': t, 'kind': r['task']['kind'], 'person': r['meta']['person_id']},
                     **({'prompt': f'prompt-{t}'} if r['task']['kind'] == 'small' else {})) for t, r in zip(tids, recs)]
        self.items = [x for x in rows if x['kind'] == 'small'] + [x for x in rows if x['kind'] == 'full']
        self.outcomes = dict(zip(tids, outcomes or ['kept'] * len(recs)))
        # the task lists and plan.json (P26b's: task_lists pins), and the outcome log in task-list order
        pins = {}
        for k in ('small', 'full'):
            lp = case.path(f'list_{k}.jsonl')
            with open(lp, 'wb') as f:
                f.write(b''.join(json.dumps(x).encode() + b'\n' for x in self.items if x['kind'] == k))
            pins[k] = {'path': lp, 'sha256': sha(open(lp, 'rb').read())}
        plan = json.dumps(dict({'task_lists': pins, 'split': 'train'},
                               **({'test_list': self.test_pin} if plan_test else {}))).encode()
        with open(os.path.join(self.root, 'plan.json'), 'wb') as f:
            f.write(plan)
        log = b''.join(json.dumps({'task_id': x['id'], 'quota_key': x['kind'], 'index': n, 'spare': False,
                                   'outcome': self.outcomes[x['id']], 'attempts': []}).encode() + b'\n'
                       for n, x in enumerate(self.items))
        with open(os.path.join(self.root, 'outcome_log.jsonl'), 'wb') as f:
            f.write(log)
        admitted = [{'n': i, 'task_id': t, 'record_sha256': sha(b),
                     'image_sha256': r['meta']['runner']['final_front']['sha256'], 'table_path': 't.jsonl',
                     'table_sha256': '4' * 64, 'report_path': 'r.json', 'report_sha256': '5' * 64}
                    for i, (t, r, b) in enumerate(zip(tids, recs, self.lines)) if self.outcomes[t] == 'kept']
        offered = {sha(b): LL.record_tokens(r) + (offered_delta or 0) for r, b in zip(recs, self.lines)}
        for a in extra_kept:                            # an admit of a record that is in no records.jsonl
            admitted.append(a)
            offered[a['record_sha256']] = 100
        krows = [{'record_sha256': a['record_sha256'], 'task_id': a['task_id'], 'quota_key': ['test', a['task_id']],
                  'n_tokens': offered[a['record_sha256']], 'front_sha256': a['image_sha256']} for a in admitted]
        # P26b's kept_manifest.json, the ruled top-level form
        self.manifest = {'dataset_run_id': dataset_run, 'plan_sha256': sha(plan), 'outcome_log_sha256': sha(log),
                         'admitted': admitted, 'records': krows, 'offered': offered,
                         'counts': {'kept': len(admitted), 'offered': len(offered)}}
        self.write_kept(self.manifest, os.path.join(self.root, 'kept_manifest.json'))

    def write_kept(self, manifest, name='kept.json'):
        self.kept = name if os.path.isabs(name) else self.case.path(name)
        with open(self.kept, 'w', encoding='utf-8') as f:
            json.dump(manifest, f)
        self.kept_sha = sha(open(self.kept, 'rb').read())
        return self.kept

    def write_test_list(self, rows, name='list_test.jsonl'):
        """A test list file (jsonl) under the test's folder -> its pin {path, sha256}."""
        p = self.case.path(name)
        with open(p, 'wb') as f:
            f.write(b''.join(json.dumps(x).encode() + b'\n' for x in rows))
        return {'path': p, 'sha256': sha(open(p, 'rb').read())}

    @staticmethod
    def item_fields(x):
        """The stand-in for R2g-a's item_fields: (id, kind, key, index, spare, person, split); split 'train' unless
        the row names one."""
        if not (isinstance(x, dict) and {'id', 'kind', 'person'} <= set(x)
                and set(x) <= {'id', 'kind', 'person', 'prompt', 'split', 'instruction'}):
            raise ValueError('not a test item')
        return x['id'], x['kind'], x['kind'], 0, False, x['person'], x.get('split', 'train')

    @staticmethod
    def prompt_key(x):
        """The stand-in for R2g-a's prompt_key: a small row's 'prompt' (KeyError without one, as R2g-a's)."""
        return json.dumps(['key', x['prompt']])

    @staticmethod
    def select_kept(items, outcomes):
        """The stand-in for R2g-a's select_kept: the first MIX[kind] kept items of each kind, in items' order."""
        n, out = {'full': 0, 'small': 0}, []
        for x in items:
            if outcomes[x['id']] == 'kept' and n[x['kind']] < SFT.MIX[x['kind']]:
                n[x['kind']] += 1
                out.append(x)
        return out, {'kept': len(out)}

    def build(self, mode='r3a', build_id='b1', **kw):
        args = dict(mode=mode, root=self.root, build_id=build_id, run_log=self.run_log, kept_path=self.kept,
                    kept_sha256=self.kept_sha, items=self.items, outcomes=self.outcomes, select_kept=self.select_kept,
                    people_path=self.people, people_sha256=self.people_sha, test_list=self.test_pin,
                    commit='0' * 40, gate_cls=FakeGate, ledger_path=self.case.ledger)
        args.update(kw)
        return SFT.build(**args)


class TestBuild(Env):
    def setUp(self):
        super().setUp()
        self.images = {}
        self._cp = SFT.commit_problems
        SFT.commit_problems = lambda commit, root=None: []      # the tree under test is not committed (TestCommitCheck)
        self._code = SFT.CODE_FILES                              # families_r3a.py is R2g-a's (a stand-in here)
        SFT.CODE_FILES = tuple(f for f in SFT.CODE_FILES if os.path.isfile(os.path.join(ROOT, f)))

    def tearDown(self):
        SFT.commit_problems, SFT.CODE_FILES = self._cp, self._code
        super().tearDown()

    def image(self, shade):
        b = jpeg(IMG_SIZE, shade)
        self.images[sha(b)] = b
        return sha(b)

    def records(self, run=RUN, block=TRN_BLOCK, persons=TRN_P, **kw):
        return [full_rec(persons[0], 't-full-1', self.image(10), run=run, block=block, **kw),
                small_rec(persons[0], 't-small-1', run=run, block=block, **kw),
                full_rec(persons[1], 't-full-2', self.image(20), run=run, block=block, **kw),
                undo_rec(persons[1], 't-undo-2', run=run, block=block, **kw)]

    def dry_records(self, **kw):
        return self.records(**dict(dict(run=DRY_RUN, block=DEV_BLOCK, persons=DEV_P, dry_run=True), **kw))[:3]

    def refused(self, ds, has, **kw):
        with self.assertRaises(SFT.BuildRefused) as cm:
            ds.build(**kw)
        self.assertIn(has, str(cm.exception))
        return str(cm.exception)

    def built(self, ds, **kw):
        """ds.build(**kw) on a clean fixture: a refusal there fails the test (an assertion), not a crash."""
        try:
            return ds.build(**kw)
        except SFT.BuildRefused as e:
            self.fail(f'a clean build was refused: {e}')

    def test_a_production_build(self):
        ds = Dataset(self, self.records())
        mfst = self.built(ds)
        out = os.path.join(ds.root, 'sft', 'b1')
        order = [0, 2, 1, 3]                           # full first, then small, each in task-list order
        sft_bytes = open(os.path.join(out, SFT.FILES['sft']), 'rb').read()
        self.assertEqual(sft_bytes, b''.join(ds.lines[i] + b'\n' for i in order))
        train = open(os.path.join(out, SFT.FILES['train']), 'rb').read()
        self.assertEqual(train, ''.join(SFT.train_line(EX.training_view(ds.recs[i])[0]) for i in order).encode())
        for k in ('mode', 'commit', 'pins', 'model_md5', 'code_sha256', 'files', 'lines', 'max_n_tokens'):
            self.assertIn(k, mfst)
        self.assertEqual(mfst['mode'], 'r3a')
        self.assertEqual(mfst['split'], {'block': TRN_BLOCK, 'kind': 'r3a_trn',
                                        'ledger_sha256': sha(open(self.ledger, 'rb').read())})
        self.assertNotIn('not_for_training', mfst)
        self.assertIs(mfst['pins_provisional'], False)
        self.assertEqual(mfst['pins_file_sha256'], sha(open(EX.R3A_PINS_FILE, 'rb').read()))   # N2: the export's
        self.assertEqual(mfst['overlap'], {'test_list': {'sha256': ds.test_pin['sha256'], 'rows': 1},
                                          'key_seen': 0, 'contained': 0})
        self.assertEqual(set(mfst['pins']), {'PREREG_R3A_SHA256', 'LICENCE_TAG_R3A', 'SYSTEM_PINS_R3A',
                                            'ADULT_TABLE_SHA256', 'ORACLE_MODEL_R3A', 'K_TABLE_R3A_SHA256'})
        self.assertEqual(mfst['pins']['ADULT_TABLE_SHA256'], ds.people_sha)
        self.assertEqual(mfst['files']['sft'], {'name': SFT.FILES['sft'], 'sha256': sha(sft_bytes), 'lines': 4})
        self.assertEqual(mfst['files']['train'], {'name': SFT.FILES['train'], 'sha256': sha(train), 'lines': 4})
        shas = sorted(self.images)
        self.assertEqual(mfst['files']['images'], {'set_sha256': sha(''.join(s + '\n' for s in shas)), 'count': 2})
        for s in shas:
            self.assertEqual(open(os.path.join(out, 'images', f'{s}.jpg'), 'rb').read(), self.images[s])
        self.assertEqual([r['record_sha256'] for r in mfst['lines']], [sha(ds.lines[i]) for i in order])
        self.assertEqual(set(mfst['lines'][0]), {'record_sha256', 'task_id', 'kind', 'family', 'n_tokens',
                                                'n_loss_tokens', 'n_images'})
        self.assertEqual(mfst['max_n_tokens'], max(LL.record_tokens(r) for r in ds.recs))
        self.assertEqual([r['n_images'] for r in mfst['lines']], [1, 1, 0, 0])
        on_disk = json.loads(open(os.path.join(out, SFT.FILES['manifest']), encoding='utf-8').read())
        self.assertEqual(on_disk, json.loads(json.dumps(mfst)))
        self.assertEqual(sorted(os.listdir(out)), sorted(SFT.FILES.values()))      # N1: no .partial left
        for line in train.decode().splitlines():               # the mask over every written line
            view = json.loads(line)
            ids, labels, _ = LL.loss_labels_r3a(view, SYSTEM_TEXT)
            self.assertEqual(LL.masked_loss_problems_r3a(view, SYSTEM_TEXT, ids, labels), [])
        self.assertEqual(len([c for c in FakeGate.calls if c[0] == 'submitted']), 8)    # two exports of 4 records
        self.assertEqual({c[1]['person_id'] for c in FakeGate.calls}, {f'submitted:{DS_RUN}:{n}' for n in range(4)})
        self.assertEqual({c[1]['run_id'] for c in FakeGate.calls}, {DS_RUN})
        self.assertEqual(mfst['inputs']['dataset_run_id'], DS_RUN)
        self.refused(ds, 'never reused')

    def test_short_mix_and_curation(self):
        recs = self.records()
        ds = Dataset(self, recs, outcomes=['kept', 'kept', 'void', 'kept'])
        self.refused(ds, 'short mix')
        self.assertFalse(os.path.exists(os.path.join(ds.root, 'sft')), 'a short mix wrote files')

    def test_outcome_log_must_match_the_admits(self):
        recs = self.records()
        extra = [{'n': 9, 'task_id': 't-extra', 'record_sha256': '6' * 64, 'image_sha256': '6' * 64}]
        ds = Dataset(self, recs, extra_kept=extra)
        self.refused(ds, 'admitted records are not in')

    def test_outcome_says_void_for_an_admitted_task(self):
        recs = self.records()
        ds = Dataset(self, recs)
        ds.outcomes = dict(ds.outcomes, **{recs[3]['meta']['runner']['task_id']: 'void'})
        self.refused(ds, 'no curation')

    def test_production_refuses_each_dry_marker(self):
        # run_id and dry_run: the exporter's N4 check (keep rule c) refuses first; the dev block: the writer's
        for what, kw, has in (('run_id', {'run': DRY_RUN}, "dry run's run_id"),
                              ('block', {'block': DEV_BLOCK}, 'dry marker'),
                              ('dry_run', {'dry_run': True}, 'dry_run marker')):
            sub = self.path(what)
            os.makedirs(sub)
            recs = self.records(**kw) if what != 'run_id' else self.records(run=DRY_RUN)
            self.d, saved = sub, self.d
            try:
                ds = Dataset(self, recs, run=DRY_RUN if what == 'run_id' else RUN)
                self.refused(ds, has)
            finally:
                self.d = saved

    def test_l2a_exports_by_its_profile(self):
        """Ruling (A) of 17 Nov: L2a's _export_real (r2/sft_checks_r3a.py) runs the REAL exporter in r3a mode with dry=
        its profile's. A dry build's sft file passes under L2a's dry profile; production (PRODUCTION, and PROD_LIKE as
        L2a's tests make it) and a profile of None refuse it on its dry markers, with the tree's pins and with the dry
        pins file swapped in (a pins file never unlocks dry records)."""
        (L2A,) = T.load_r2('r2.sft_checks_r3a')
        ds = Dataset(self, self.dry_records(), run=DRY_RUN)
        prov = self.pins_file('provisional')
        ds.build(mode='dry', pins_file=prov, commit=None)
        sft_path = os.path.join(ds.root, 'sft', 'b1', SFT.FILES['sft'])
        n = len(open(sft_path, 'rb').read().splitlines())
        self.assertEqual(n, 3)
        prod_like = L2A.PRODUCTION._replace(n_full=2, n_small=4, min_lines=6)     # l2a_fixture's PROD_LIKE
        own = EX.R3A_PINS_FILE

        def export(profile, pins):
            return L2A._export_real(EX, pins, profile, sft_path, ds.run_log, ds.people, ds.people_sha,
                                    lambda line_sha, rec: None)
        with mock.patch.object(EX, 'R3A_SYSTEM_TEXT', os.path.join(LL.SYSTEM_DIR, SYSTEM_FILE)), \
                mock.patch.object(EX, 'R3A_LIBRARY', self.path('chargen_r3a')):     # R26R3a()'s sources: the test's
            views, rep = export(L2A.DRY, prov)
            self.assertNotIn('refused', rep)
            self.assertEqual((len(views), rep['records'], rep['dry']), (n, n, True))
            self.assertEqual(rep['line_sha256'], [sha(x) for x in open(sft_path, 'rb').read().splitlines()])
            self.assertEqual(EX.R3A_PINS_FILE, own)                       # _export_real restores the pins path
            for name, profile in (('PRODUCTION', L2A.PRODUCTION), ('PROD_LIKE', prod_like), ('no profile', None)):
                for pins in (None, prov):
                    views, rep = export(profile, pins)
                    self.assertEqual(views, [], (name, pins))
                    self.assertIs(rep.get('dry'), False, (name, pins))
                    self.assertIn('N4', str(rep.get('refused')), (name, pins, rep))

    def test_dry_build(self):
        recs = self.dry_records()
        ds = Dataset(self, recs, run=DRY_RUN)
        prov = self.pins_file('provisional')
        mfst = self.built(ds, mode='dry', pins_file=prov, commit=None)
        self.assertIs(mfst.get('not_for_training'), True)
        self.assertIs(mfst['pins_provisional'], True)
        self.assertEqual(mfst['pins_file_sha256'], sha(open(prov, 'rb').read()))
        self.assertEqual(mfst['mix'], {'full': 2, 'small': 1})
        self.assertIs(mfst['mix_enforced'], False)
        self.assertEqual(mfst['split'], {'block': DEV_BLOCK, 'kind': 'r3a_dev',
                                        'ledger_sha256': sha(open(self.ledger, 'rb').read())})
        sft_bytes = open(os.path.join(ds.root, 'sft', 'b1', SFT.FILES['sft']), 'rb').read()
        self.assertNotIn(EX.STAMP_KEY.encode(), sft_bytes)
        none = self.pins_file('provisional_none', PREREG_R3A_SHA256=None)
        self.refused(ds, 'not pinned', mode='dry', pins_file=none, build_id='b2')
        self.refused(ds, 'only a dry build', pins_file=prov, build_id='b3')
        # P24c: the provisional pins need the tree's r3a_markers.py beside them
        bare = self.pins_file('provisional_bare', markers=False)
        self.refused(ds, 'r3a_markers.py beside the pins file is not a regular file', mode='dry', pins_file=bare,
                     commit=None, build_id='b6')
        with open(os.path.join(os.path.dirname(bare), 'r3a_markers.py'), 'w', encoding='utf-8') as f:
            f.write(open(MARKERS_SRC, encoding='utf-8').read() + '# another copy\n')
        self.refused(ds, "r3a_markers.py beside the pins file is not the tree's", mode='dry', pins_file=bare,
                     commit=None, build_id='b7')
        # a pins file that changes during the build refuses it: before the first export (the exports' report names
        # other pins bytes, N2), or after both (the last re-read)
        n = [0]

        def edit_prov():
            n[0] += 1
            with open(prov, 'a', encoding='utf-8') as f:
                f.write(f'# edited during the build ({n[0]})\n')
        real_export, real_labels = EX.export_file, LL.loss_labels_r3a

        def export_then_edit(*a, **kw):
            edit_prov()
            EX.export_file = real_export
            return real_export(*a, **kw)

        def labels_then_edit(*a, **kw):
            edit_prov()
            LL.loss_labels_r3a = real_labels
            return real_labels(*a, **kw)
        for bid, where, has in (('b4', 'export', 'did not both run the pins file'),
                                ('b5', 'labels', 'the pins file changed during the build')):
            if where == 'export':
                EX.export_file = export_then_edit
            else:
                LL.loss_labels_r3a = labels_then_edit
            try:
                self.refused(ds, has, mode='dry', pins_file=prov, commit=None, build_id=bid)
            finally:
                EX.export_file, LL.loss_labels_r3a = real_export, real_labels

    def test_dry_build_needs_every_marker(self):
        # no dry_run flag: the exporter's dry check (N4, keep rule c); no block: the writer's
        for what, kw, has in (('dry_run', {'dry_run': False}, 'dry export takes only dry-run records'),
                              ('block', {'block': None}, 'all three dry markers')):
            sub = self.path(what)
            os.makedirs(sub)
            self.d, saved = sub, self.d
            try:
                ds = Dataset(self, self.dry_records(**kw), run=DRY_RUN)
                self.refused(ds, has, mode='dry', pins_file=self.pins_file('prov'))
            finally:
                self.d = saved

    def test_a_kept_record_that_fails_a_keep_rule(self):
        recs = self.records()
        recs[1]['turns'][1]['calls'][0]['result']['ok'] = False
        self.refused(Dataset(self, recs), 'rule a')

    def test_recount_and_people_limits(self):
        self.refused(Dataset(self, self.records(), offered_delta=1), 'recount')
        recs = self.records()
        sub = self.path('p')
        os.makedirs(sub)
        recs[3]['meta']['person_id'] = TRN_P[0]
        recs[2]['meta']['person_id'] = TRN_P[2]
        self.d, saved = sub, self.d
        try:
            self.refused(Dataset(self, recs), 'more than one small')
        finally:
            self.d = saved

    def test_gate_refusal(self):
        ds = Dataset(self, self.records())
        FakeGate.refuse = {f'submitted:{DS_RUN}:1'}
        self.refused(ds, 'export_file (r3a) did not return every kept record')
        FakeGate.refuse = set()
        try:
            ds.build(build_id='b2')
        except Exception as e:                           # noqa: BLE001 - a FAIL, not an ERROR, for the harness
            self.fail(f'the build without the gate refusal is refused: {e}')

    def test_the_test_list(self):
        ds = Dataset(self, self.records())
        # the planted fault: a test row with a kept small train row's prompt_key refuses the build
        planted = ds.write_test_list(TEST_ROWS + [dict(TEST_ROWS[0], id='r3a_test_small_001',
                                                       prompt='prompt-t-small-1')], 'list_test_planted.jsonl')
        self.refused(ds, "1 kept small train rows show a test row's prompt", test_list=planted, build_id='b1')
        last = [x for x in ds.items if x['kind'] == 'small'][-1]           # m04: the last kept small row too
        self.assertEqual(last['id'], 't-undo-2')
        planted = ds.write_test_list(TEST_ROWS + [dict(TEST_ROWS[0], id='r3a_test_small_001', prompt=last['prompt'])],
                                     'list_test_planted_last.jsonl')
        self.refused(ds, "1 kept small train rows show a test row's prompt", test_list=planted, build_id='b1')
        # r3a refuses a missing or an empty list
        self.refused(ds, "an r3a build needs R2g-a's test-split small task list", test_list=None, build_id='b2')
        self.refused(ds, 'the test list is empty', test_list=ds.write_test_list([], 'list_test_empty.jsonl'),
                     build_id='b3')
        # the pin and the rows: test-split small rows that R2g-a's functions read
        self.refused(ds, 'the test list is not at its pinned sha256', test_list=dict(ds.test_pin, sha256='0' * 64),
                     build_id='b4')
        for n, (row, has) in enumerate(((dict(TEST_ROWS[0], split='train'), 'not a small row of the test split'),
                                        (dict(TEST_ROWS[0], kind='full'), 'not a small row of the test split'),
                                        ({'id': 'x'}, 'not a task-list row'),
                                        ({k: v for k, v in TEST_ROWS[0].items() if k != 'prompt'},
                                         "R2g-a's prompt_key cannot read a row"))):
            self.refused(ds, has, test_list=ds.write_test_list([row], f'list_test_bad{n}.jsonl'), build_id=f'b5{n}')
        # contained (a report): a test instruction of 8 or more words inside a train user text; the build goes on
        long = dict(TEST_ROWS[0], id='r3a_test_small_002', prompt='prompt-test-2',
                    instruction='The last edit went the wrong way. Undo it')
        pin = ds.write_test_list(TEST_ROWS + [long], 'list_test_long.jsonl')
        try:
            mfst = ds.build(test_list=pin, build_id='b6')
        except Exception as e:                           # noqa: BLE001 - a FAIL, not an ERROR, for the harness
            self.fail(f'a build with a long test instruction is refused: {e}')
        self.assertEqual(mfst['overlap'], {'test_list': {'sha256': pin['sha256'], 'rows': 2}, 'key_seen': 0,
                                          'contained': 1})
        # dry: no list is recorded as absent and the build goes on; the planted fault refuses there too
        sub = self.path('dry')
        os.makedirs(sub)
        self.d, saved = sub, self.d
        try:
            dry = Dataset(self, self.dry_records(), run=DRY_RUN)
            prov = self.pins_file('provisional')
            try:
                mfst = dry.build(mode='dry', pins_file=prov, commit=None, test_list=None)
            except Exception as e:                       # noqa: BLE001 - a FAIL, not an ERROR, for the harness
                self.fail(f'a dry build without a test list is refused: {e}')
            self.assertEqual(mfst['overlap'], {'test_list': 'absent', 'key_seen': 0, 'contained': 0})
            small = [x for x in dry.items if x['kind'] == 'small'][0]
            planted = dry.write_test_list([dict(TEST_ROWS[0], prompt=small['prompt'])], 'list_test_planted.jsonl')
            self.refused(dry, "1 kept small train rows show a test row's prompt", mode='dry', pins_file=prov,
                         commit=None, test_list=planted, build_id='b2')
        finally:
            self.d = saved

    def test_images(self):
        recs = self.records()
        ds = Dataset(self, recs)
        h = SFT.image_items(recs[0])[0][0]
        p = os.path.join(ds.run_dir, 'images', f'{h}.jpg')
        os.remove(p)
        self.refused(ds, 'missing')
        with open(p, 'wb') as f:
            f.write(jpeg([IMG_SIZE[0] + 1, IMG_SIZE[1]], 10))
        self.refused(ds, 'hash to its name', build_id='b2')

    def test_production_needs_the_trn_block(self):
        # another r3a_trn block of the ledger (the ledger alone would pass it): not the train split's block ID
        self.refused(Dataset(self, self.records(block=TRN2_BLOCK, persons=TRN2_P)),
                     "meta.block is not the train split's block ID")
        with self.sub('eval'):
            self.refused(Dataset(self, self.records(block=EVAL_BLOCK)), "meta.block is not the train split's block ID")

    def test_block_ids_in_both_directions(self):
        msg = self.refused(Dataset(self, self.records(block=DEV_BLOCK, persons=DEV_P)),
                           'a dry marker in a production build (block)')
        self.assertNotIn('run_id', msg)
        with self.sub('dry'):
            ds = Dataset(self, self.dry_records(block=TRN_BLOCK, persons=TRN_P), run=DRY_RUN)
            self.refused(ds, "a dry build refuses the train split's block ID", mode='dry',
                         pins_file=self.pins_file('prov'))

    def test_the_kind_comes_from_the_ledger(self):
        ds = Dataset(self, self.records())
        led = copy.deepcopy(LEDGER)
        led['blocks'][0]['kind'] = 'r3a_eval'                   # the ledger and R2g-a disagree on the train block
        self.refused(ds, 'does not place meta.person_id in a r3a_trn block',
                     ledger_path=self.write_ledger('eval_ledger.json', led))
        bad = self.write_ledger('bad_ledger.json', {'blocks': [dict(LEDGER['blocks'][0], block='dev1-dev2')]})
        self.refused(ds, 'cannot be read or validated', ledger_path=bad, build_id='b2')
        for i, (pid, has) in enumerate(((TRN2_P[0], 'meta.block is not the ledger block'),
                                        (DEV_P[0], 'does not place meta.person_id in a r3a_trn block'),
                                        ('dev39999', 'does not place meta.person_id in a r3a_trn block'),
                                        ('person-1', 'cannot place meta.person_id'))):
            with self.sub(f'p{i}'):
                recs = self.records()
                recs[1]['meta']['person_id'] = pid
                self.refused(Dataset(self, recs), has)
        with self.sub('dry'):                                    # dry: a train person under the dev block ID
            recs = self.dry_records()
            recs[1]['meta']['person_id'] = TRN_P[2]
            self.refused(Dataset(self, recs, run=DRY_RUN), 'does not place meta.person_id in a r3a_dev block',
                         mode='dry', pins_file=self.pins_file('prov'))

    def test_only_r2gs_select_kept(self):
        ds = Dataset(self, self.records())

        def other(items, outcomes):                  # the same result, but not R2g-a's function
            return Dataset.select_kept(items, outcomes)
        self.refused(ds, 'no other function', select_kept=other)
        self.assertEqual(ds.build(select_kept=None, build_id='b2')['lines'][0]['task_id'], 't-full-1')

    def test_split_blocks_come_from_r2g(self):
        self.assertEqual(SFT.split_blocks(), {'r3a': TRN_BLOCK, 'dry': DEV_BLOCK})

        def nope():
            raise ImportError('not landed')
        for fam, has in ((lambda: splits(full_train=TRN2_BLOCK), 'disagree'),
                         (lambda: splits(train=DEV_BLOCK), 'one block'),
                         (lambda: splits(train_kind='r3a_eval'), 'not one block of kind r3a_trn'),
                         (lambda: types.SimpleNamespace(SPLITS={}, FULL_SPLITS={}), "has no 'train' split"),
                         (nope, 'cannot be read')):
            SFT._families = fam
            try:
                SFT.split_blocks()
                got = None
            except Exception as e:                   # noqa: BLE001 - any other exception is a failure of the check
                got = e
            self.assertIsInstance(got, SFT.BuildRefused, has)
            self.assertIn(has, str(got))

    def test_image_size_and_link(self):
        recs = self.records()
        recs[0]['turns'][2]['calls'][0]['result']['images'][0]['size'] = [IMG_SIZE[0] + 1, IMG_SIZE[1]]
        ds = Dataset(self, recs)
        self.refused(ds, 'decodes to')
        sub = self.path('link')
        os.makedirs(sub)
        self.d, saved = sub, self.d
        try:
            recs = self.records()
            ds = Dataset(self, recs)
            h = SFT.image_items(recs[0])[0][0]
            p = os.path.join(ds.run_dir, 'images', f'{h}.jpg')
            real = self.path('real.jpg')
            os.rename(p, real)
            os.symlink(real, p)
            self.refused(ds, 'not a plain file')
        finally:
            self.d = saved

    def test_a_mask_failure_stops_the_build(self):
        ds = Dataset(self, self.records())
        old = LL.masked_loss_problems_r3a
        LL.masked_loss_problems_r3a = lambda *a: ['planted']
        try:
            self.refused(ds, 'the loss mask fails')
        finally:
            LL.masked_loss_problems_r3a = old
        out = os.path.join(ds.root, 'sft', 'b1')         # N1: the train file is renamed only after every check
        self.assertFalse(os.path.lexists(os.path.join(out, SFT.FILES['train'])))
        self.assertTrue(os.path.isfile(os.path.join(out, SFT.FILES['train'] + SFT.PARTIAL)))

    def test_the_admit_must_be_the_records(self):
        ds = Dataset(self, self.records())
        kept = copy.deepcopy(ds.manifest)
        kept['admitted'][0]['image_sha256'] = '7' * 64          # the admit and its row agree, but not with the record
        kept['records'][0]['front_sha256'] = '7' * 64
        ds.write_kept(kept, 'kept_other_front.json')
        self.refused(ds, 'export_file (r3a) did not return every kept record')

    def test_outcomes_are_one_per_item(self):
        ds = Dataset(self, self.records())
        self.refused(ds, 'outcomes is {item id: outcome}', outcomes=list(ds.outcomes.values()))
        missing = dict(ds.outcomes)
        missing.pop('t-small-1')
        self.refused(ds, 'not one per task-list item', outcomes=missing, build_id='b2')

    def test_the_records_pins_are_the_builds(self):
        """S1 (17 Nov review): meta.runner's prereg_sha256 and k_table_sha256 (the writer's pins) must be the build's
        PREREG_R3A_SHA256 and K_TABLE_R3A_SHA256, in both modes; a planted other sha, or no key, refuses."""
        for n, (key, val) in enumerate((('prereg_sha256', '3' * 64), ('k_table_sha256', '4' * 64),
                                        ('prereg_sha256', None))):
            with self.sub(f'pins{n}'):
                recs = self.records()
                if val is None:
                    del recs[1]['meta']['runner'][key]
                else:
                    recs[1]['meta']['runner'][key] = val
                self.refused(Dataset(self, recs), f"meta.runner.{key} is not the build's")
        with self.sub('dry'):
            dry = Dataset(self, self.dry_records(prereg_sha256='3' * 64), run=DRY_RUN)
            self.refused(dry, "meta.runner.prereg_sha256 is not the build's", mode='dry',
                         pins_file=self.pins_file('provisional'), commit=None)
        with self.sub('ok'):
            self.built(Dataset(self, self.records()))

    def test_two_admitted_records_of_one_task(self):
        """m01: a kept task with two admitted records (two lines of one task in records.jsonl, both admitted) refuses;
        the first is never taken silently (no curation)."""
        ds = Dataset(self, self.records())
        twin = small_rec(TRN_P[0], 't-small-1', delta=2.0)
        b = json.dumps(twin).encode('utf-8')
        with open(os.path.join(ds.run_dir, 'records.jsonl'), 'ab') as f:
            f.write(b + b'\n')
        kept = copy.deepcopy(ds.manifest)
        i = [a['task_id'] for a in kept['admitted']].index('t-small-1')
        kept['admitted'].append(dict(kept['admitted'][i], n=len(kept['admitted']), record_sha256=sha(b)))
        kept['offered'][sha(b)] = LL.record_tokens(twin)
        kept['records'].append(dict(kept['records'][i], record_sha256=sha(b), n_tokens=kept['offered'][sha(b)]))
        kept['counts'] = {'kept': len(kept['admitted']), 'offered': len(kept['offered'])}
        ds.write_kept(kept, 'kept_two_admits.json')
        self.refused(ds, 'a kept task has no admitted record, or more than one')

    def test_one_system_text_per_build(self):
        """m03: kept records under two pinned system texts refuse (the mask would take the first one's for all)."""
        other = SYSTEM_TEXT + ' Keep every change small.'
        with open(os.path.join(LL.SYSTEM_DIR, 'system_r3a_other.txt'), 'w', encoding='utf-8') as f:
            f.write(other)
        EX.R3A_PINS_FILE = self.pins_file('two_systems', SYSTEM_PINS_R3A={SYSTEM_FILE: SYSTEM['sha256'],
                                                                          'system_r3a_other.txt': sha(other)})
        recs = self.records()
        recs[1]['task']['system'] = {'file': 'system_r3a_other.txt', 'sha256': sha(other)}
        self.assertEqual(SFT.keep_problems(recs[1]), [])       # the record alone passes: the build's rule refuses
        self.refused(Dataset(self, recs), 'the kept records do not share one system text')

    def test_a_production_build_runs_the_commit_check(self):
        """m09 (ruling 11): a production build calls commit_problems; a problem it names refuses the build."""
        ds = Dataset(self, self.records())
        SFT.commit_problems = lambda commit, root=None: ['planted commit problem']
        self.assertEqual(self.refused(ds, 'planted commit problem'), 'planted commit problem')
        self.assertFalse(os.path.exists(os.path.join(ds.root, 'sft')))

    def test_a_run_log_row_must_name_the_root_itself(self):
        """m12 (F2): a run-log row whose out_root is a parent of the dataset root refuses (exportable() alone would
        take it: the sft file lies under that folder)."""
        ds = Dataset(self, self.records())
        with open(ds.run_log, encoding='utf-8') as f:
            row = json.loads(f.read())
        row['out_root'] = os.path.dirname(ds.root)
        with open(ds.run_log, 'w', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        self.refused(ds, "a row whose out_root is not the dataset root (F2)")

    def test_a_non_jpeg_image_refuses(self):
        """m02: an image whose bytes hash to its name and have the stated size but are not a JPEG refuses."""
        from PIL import Image
        buf = io.BytesIO()
        Image.new('RGB', tuple(IMG_SIZE), (10, 100, 120)).save(buf, 'PNG')
        png = buf.getvalue()
        self.images[sha(png)] = png
        recs = self.records()
        recs[0] = full_rec(TRN_P[0], 't-full-1', sha(png))
        self.refused(Dataset(self, recs), f'decodes to {IMG_SIZE} PNG')

    def test_a_repeated_task_in_the_outcome_log_refuses(self):
        """m06: an outcome log that names a task twice refuses (the last outcome never silently wins)."""
        line = json.dumps({'task_id': 't-small-1', 'outcome': 'kept'}).encode() + b'\n'
        p = self.path('outcome_twice.jsonl')
        with open(p, 'wb') as f:
            f.write(line + json.dumps({'task_id': 't-small-1', 'outcome': 'void'}).encode() + b'\n')
        with self.assertRaises(SFT.BuildRefused) as cm:
            SFT.read_outcome_log(p, sha(open(p, 'rb').read()))
        self.assertIn("a line is not one task's", str(cm.exception))
        p1 = self.path('outcome_once.jsonl')
        with open(p1, 'wb') as f:
            f.write(line)
        self.assertEqual(SFT.read_outcome_log(p1, sha(line)), {'t-small-1': 'kept'})

    def test_a_dry_build_restores_the_pins_file(self):
        """m08: build() puts EX.R3A_PINS_FILE back after a dry build (passed or refused), so a later production build
        in the same process reads runner/r3a_pins.py, never the provisional pins."""
        before = EX.R3A_PINS_FILE
        prov = self.pins_file('provisional')
        dry = Dataset(self, self.dry_records(), run=DRY_RUN)
        self.built(dry, mode='dry', pins_file=prov, commit=None)
        self.assertEqual(EX.R3A_PINS_FILE, before)
        self.refused(dry, 'never reused', mode='dry', pins_file=prov, commit=None)
        self.assertEqual(EX.R3A_PINS_FILE, before)

    def test_images_come_from_the_records_own_run(self):
        """m11: images are read from the run folder the record was found in, not from another run of the log (a run
        that sorts first and holds no records here)."""
        ds = Dataset(self, self.records())
        with open(ds.run_log, encoding='utf-8') as f:
            row = json.loads(f.read())
        with open(ds.run_log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(dict(row, run_id='r3a-a-empty')) + '\n')
        os.makedirs(os.path.join(ds.root, 'r3a-a-empty', 'images'))
        self.assertLess('r3a-a-empty', RUN)
        mfst = self.built(ds)
        self.assertEqual(mfst['files']['images']['count'], 2)

    def test_one_image_has_one_size(self):
        """N2: two records that state two sizes for one image sha refuse (the size drives the mask's image tokens)."""
        recs = self.records()
        h = SFT.image_items(recs[0])[0][0]
        recs[2] = full_rec(TRN_P[1], 't-full-2', h)
        recs[2]['turns'][2]['calls'][0]['result']['images'][0]['size'] = [IMG_SIZE[0] * 2, IMG_SIZE[1] * 2]
        self.refused(Dataset(self, recs), 'two records state two sizes for it')
        with self.sub('same'):
            recs = self.records()
            recs[2] = full_rec(TRN_P[1], 't-full-2', SFT.image_items(recs[0])[0][0])
            self.assertEqual(self.built(Dataset(self, recs))['files']['images']['count'], 1)

    def test_a_line_is_in_its_own_run_folder(self):
        """N3: an admitted record whose provenance.run_id is not the run folder it was found in refuses."""
        recs = self.records()
        recs[1]['provenance']['run_id'] = 'r3a-wtest-02'
        self.refused(Dataset(self, recs), "provenance.run_id is not the run folder it is in")

    def test_a_symlinked_sft_folder_refuses(self):
        """N7: <root>/sft that is a symlink (os.makedirs would follow it out of the root) refuses; nothing is written
        through it."""
        ds = Dataset(self, self.records())
        away = self.path('away')
        os.makedirs(away)
        os.symlink(away, os.path.join(ds.root, 'sft'))
        self.refused(ds, 'sft under the dataset root is a symlink (N7)')
        self.assertEqual(os.listdir(away), [])

    def test_build_from_root(self):
        ds = Dataset(self, self.records())

        def from_root(build_id, d=ds, **kw):
            args = dict(commit='0' * 40, gate_cls=FakeGate, ledger_path=self.ledger,
                        test_list_path=d.test_pin['path'], test_list_sha256=d.test_pin['sha256'])
            args.update(kw)
            return SFT.build_from_root('r3a', d.root, build_id, d.kept_sha, d.people, d.people_sha, **args)

        def refused(has, build_id, **kw):
            try:
                from_root(build_id, **kw)
                got = None
            except Exception as e:                   # noqa: BLE001 - only BuildRefused counts as a refusal
                got = e
            self.assertIsInstance(got, SFT.BuildRefused, has)
            self.assertIn(has, str(got))

        def swap(name, data):                           # a file of the closed run, rewritten in place
            p = os.path.join(ds.root, name)
            old = open(p, 'rb').read()
            os.remove(p)
            with open(p, 'wb') as f:
                f.write(data(old) if callable(data) else data)
            return old
        mfst = from_root('b1')
        self.assertEqual([r['task_id'] for r in mfst['lines']], ['t-full-1', 't-full-2', 't-small-1', 't-undo-2'])
        train = open(os.path.join(ds.root, 'sft', 'b1', SFT.FILES['train']), 'rb').read()
        self.assertEqual(train, ''.join(SFT.train_line(EX.training_view(ds.recs[i])[0]) for i in (0, 2, 1, 3))
                         .encode())
        self.assertEqual(mfst['inputs']['outcome_log_sha256'], ds.manifest['outcome_log_sha256'])
        # an outcome log that is not the manifest's (one outcome changed): refused on its sha256
        old = swap('outcome_log.jsonl', lambda b: b.replace(b'"outcome": "kept"', b'"outcome": "void"', 1))
        refused("outcome_log.jsonl is not at the kept manifest's outcome_log_sha256", 'b2')
        swap('outcome_log.jsonl', old)
        old = swap('plan.json', lambda b: b.replace(b'"split": "train"', b'"split": "dev"'))
        refused("plan.json is not at the kept manifest's plan_sha256", 'b3')
        swap('plan.json', old)
        self.assertEqual(from_root('b4')['files'], mfst['files'])
        self.assertEqual(mfst['overlap']['test_list'], {'sha256': ds.test_pin['sha256'], 'rows': 1})
        # TESTP: no list in r3a refuses; plan.json's test_list pin is the one taken, and another caller pin refuses
        refused("an r3a build needs R2g-a's test-split small task list", 'b5', test_list_path=None,
                test_list_sha256=None)
        for name, rows in (('plan_ok', None), ('plan_planted', TEST_ROWS + [dict(TEST_ROWS[0], id='r3a_test_small_001',
                                                                                prompt='prompt-t-small-1')])):
            sub = self.path(name)
            os.makedirs(sub)
            self.d, saved = sub, self.d
            try:
                pds = Dataset(self, self.records(), test_rows=rows, plan_test=True)
                if rows is None:
                    try:
                        pman = from_root('b1', d=pds, test_list_path=None, test_list_sha256=None)
                    except Exception as e:           # noqa: BLE001 - a FAIL, not an ERROR, for the harness
                        self.fail(f"a build on plan.json's test list is refused: {e}")
                    self.assertEqual(pman['overlap']['test_list'], {'sha256': pds.test_pin['sha256'], 'rows': 1})
                    other = pds.write_test_list(TEST_ROWS, 'list_test_other.jsonl')    # same rows, another pin
                    refused("the test list given is not plan.json's test_list", 'b2', d=pds,
                            test_list_path=other['path'], test_list_sha256=other['sha256'])
                else:
                    refused("1 kept small train rows show a test row's prompt", 'b1', d=pds, test_list_path=None,
                            test_list_sha256=None)
            finally:
                self.d = saved

    def test_the_kept_manifest_form(self):
        ds = Dataset(self, self.records())

        def why(mfst, name):
            ds.write_kept(mfst, name)
            try:
                SFT._load_kept(ds.kept, ds.kept_sha)
                return None
            except Exception as e:                   # noqa: BLE001 - only BuildRefused counts as a refusal
                return e
        good = ds.manifest
        kept, admits = SFT._load_kept(ds.write_kept(good, 'good.json'), ds.kept_sha)
        self.assertEqual({a['run_id'] for a in admits.values()}, {DS_RUN})
        self.assertEqual(set(admits), {r['record_sha256'] for r in good['records']})
        bad = []
        bad.append(('runs', dict(good, runs={DS_RUN: {'admitted': good['admitted']}}), "has a 'runs' block"))
        for k in SFT.KEPT_KEYS:
            bad.append((f'no_{k}', {x: v for x, v in good.items() if x != k}, f"lacks ['{k}']"))
        m = copy.deepcopy(good)
        m['records'][1]['task_id'] = 't-other'
        bad.append(('row_task', m, "is not its admit's"))
        m = copy.deepcopy(good)
        m['records'][0]['n_tokens'] += 1
        bad.append(('row_tokens', m, "is not its admit's"))
        m = copy.deepcopy(good)
        del m['records'][2]
        bad.append(('row_missing', m, 'name other records'))
        m = copy.deepcopy(good)
        del m['records'][0]['quota_key']
        bad.append(('row_key', m, 'records row is not one record'))
        m = copy.deepcopy(good)
        m['counts']['kept'] += 1
        bad.append(('counts_kept', m, 'counts.kept is not'))
        m = copy.deepcopy(good)
        m['counts']['offered'] += 1                         # ruled 17 Nov: counts.offered == len(offered)
        bad.append(('counts_offered', m, 'counts.offered is not'))
        bad.append(('plan_sha', dict(good, plan_sha256='x'), 'is malformed'))
        for name, mfst, has in bad:
            got = why(mfst, f'{name}.json')
            self.assertIsInstance(got, SFT.BuildRefused, name)
            self.assertIn(has, str(got), name)

    def test_root_off_d(self):
        ds = Dataset(self, self.records())
        self.refused(ds, 'not strictly under', root=tempfile.gettempdir())

    def test_reward_and_timing_change_nothing_kept_or_trained(self):
        out = []
        for i, kw in enumerate(({}, {'reward': {'total': -5.0}, 'timing': {'wall_s': 1e6}})):
            sub = self.path(f'v{i}')
            os.makedirs(sub)
            self.d, saved = sub, self.d
            try:
                ds = Dataset(self, self.records(**kw))
                mfst = ds.build()
                out.append(([r['task_id'] for r in mfst['lines']],
                            open(os.path.join(ds.root, 'sft', 'b1', SFT.FILES['train']), 'rb').read()))
            finally:
                self.d = saved
        self.assertEqual(out[0], out[1])

    def test_dev_build(self):
        recs = []
        for r in self.records()[:2]:
            r = copy.deepcopy(r)
            r['provenance']['licence_tag'] = EX.TEST_TAG
            r['meta'][EX.STAMP_KEY] = EX.STAMP_TEXT
            recs.append((json.dumps(r).encode(), r))
        mfst = SFT.build('dev', self.path('devroot'), 'd1', None, None, None, None, None, None, None, None, (),
                        dev_records=recs)
        self.assertIs(mfst['not_for_training'], True)
        with self.assertRaises(SFT.BuildRefused):
            SFT.build('dev', self.path('devroot'), 'd2', None, None, None, None, None, None, None, None, (),
                      dev_records=[(json.dumps(self.records()[1]).encode(), self.records()[1])])


# ------------------------------------------------------------------------------------------------ must 1
def e7_module(name):
    """S3 (17 Nov review): an E7 module, matched exactly (its top package e7, or a top name e7_*), never a name that
    only holds 'e7' (r3a_pins.py's markers module r3a_pins_markers_<sha16> may hold it in the hex)."""
    top = name.split('.')[0]
    return top == 'e7' or top.startswith('e7_')


CHILD = inspect.getsource(e7_module) + r'''
import importlib, importlib.util, json, os, sys
R2, PINS, SYSDIR, LIB = sys.argv[1:5]
spec = importlib.util.spec_from_file_location('r2', os.path.join(R2, '__init__.py'), submodule_search_locations=[R2])
m = importlib.util.module_from_spec(spec); sys.modules['r2'] = m; spec.loader.exec_module(m)
SFT = importlib.import_module('r2.sft_r3a')
LL = importlib.import_module('r2.loss_labels_r3a')
SFT.EX.R3A_PINS_FILE = PINS
LL.SYSTEM_DIR = SYSDIR
SFT._CACHE['r26'] = SFT.EX.R26R3a(system_text=os.path.join(SYSDIR, 'system_r3a_code.txt'), library=LIB)
rec = json.loads(sys.stdin.read())
probs = SFT.keep_problems(rec)
print(json.dumps({'probs': probs, 'drive': [k for k in sys.modules if k == 'r2.drive' or k.endswith('.drive')],
                  'e7': [k for k in sys.modules if e7_module(k)]}))
'''


class TestMust1(Env):
    def test_the_writer_never_imports_drive(self):
        rec = fixtures()['small']
        p = subprocess.run([sys.executable, '-I', '-B', '-c', CHILD, T.R2, EX.R3A_PINS_FILE, LL.SYSTEM_DIR,
                            self.path('chargen_r3a')], input=json.dumps(rec), capture_output=True, text=True,
                           timeout=600)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        got = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(got['probs'], [])
        self.assertEqual(got['drive'], [])
        self.assertEqual(got['e7'], [])

    def test_the_e7_match_is_exact(self):
        """S3: the match never takes a hashed module name whose hex holds 'e7'; it takes e7 and e7_* modules."""
        for name in ('r3a_pins_markers_0e7f1a2b3c4d5e6f', 'r3a_pins_markers_e7e7e7e7e7e7e7e7', 'chargen_r3a_e7x',
                     'be7'):
            self.assertFalse(e7_module(name), name)
        for name in ('e7', 'e7.run_e7', 'e7_sft_data', 'e7_sft_data.x'):
            self.assertTrue(e7_module(name), name)

    def test_the_writer_reads_no_timing_or_reward_and_saves_no_image(self):
        for name in ('sft_r3a.py', 'loss_labels_r3a.py'):
            src = open(os.path.join(T.R2, name), encoding='utf-8').read()
            code = '\n'.join(ln.split('#')[0] for ln in src.splitlines())
            for bad in ("['timing']", ".get('timing')", "['reward']", ".get('reward')", '.save(', 'import r2.drive',
                        'drive'):
                body = code.split('"""')[::2]               # outside the docstrings
                self.assertFalse(any(bad in part for part in body), f'{name}: {bad}')


class TestLiveSplits(unittest.TestCase):
    @needs_file(LEDGER_PATH, 'the person-block ledger')
    def test_r2g_splits_against_the_ledger(self):
        if not os.path.isfile(os.path.join(T.R2, 'families_r3a.py')):
            self.skipTest("R2g-a's r2/families_r3a.py has not landed")
        blocks = SFT.split_blocks()
        F = SFT._families()
        self.assertEqual(blocks, {'r3a': F.SPLITS['train']['block'], 'dry': F.SPLITS['dev']['block']})
        led, _, _ = SFT.load_ledger()
        kinds = {b['block']: b['kind'] for b in led['blocks']}
        self.assertEqual({m: kinds.get(b) for m, b in blocks.items()}, SFT.KIND_OF)

    def test_real_r2g_rows(self):
        """L2a's check: the writer reads R2g-a's real rows (generate's small rows, generate_full's entries, on
        R2g-a's own FakeSource) through R2g-a's item_fields: a small row by its 'id', a full entry by spec.task_id (no
        top-level task_id or kind is assumed); R2g-a's select_kept takes them; ordered puts full first; the test
        split's rows pass read_test_list, and their prompt_keys miss every kept train row's (R2g-a's avoid)."""
        tf = os.path.join(T.R2, 'tests', 'test_families_r3a.py')
        if not (os.path.isfile(os.path.join(T.R2, 'families_r3a.py')) and os.path.isfile(tf)):
            self.skipTest("R2g-a's r2/families_r3a.py and its tests have not landed")
        spec = importlib.util.spec_from_file_location('r2g_test_families_r3a', tf)
        G = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(G)
        F = SFT._families()
        self.assertIs(G.FR, F)                               # one families_r3a: the writer reads R2g-a's own
        # built() makes small rows and built_full() full entries: test_families_r3a.py names what those builds read
        # that this repository does not ship (FULL_BUILD_WHY holds the small build's needs too)
        if G.FULL_BUILD_WHY is not None:
            self.skipTest(G.FULL_BUILD_WHY)
        test, train, _rep, _src = G.built()
        eps = G.built_full('train')[0]
        items = train + eps
        self.assertTrue(all('task_id' not in x and 'kind' not in x for x in items))   # no top-level fields to lean on
        for x in items:
            f = F.item_fields(x)
            self.assertEqual(SFT.item_of(x), f[:2])
            self.assertEqual(f[0], x['id'] if f[1] == 'small' else x['spec']['task_id'])
        ids, _report = SFT.kept_task_ids(items, G.outs(items), F.select_kept)
        kept, _r = F.select_kept(items, G.outs(items))
        self.assertEqual(ids, [F.item_fields(x)[0] for x in kept])
        got = SFT.ordered(ids, items)
        kinds = [dict(SFT.item_of(x) for x in items)[i] for i in got]
        self.assertEqual(kinds, sorted(kinds, key=lambda k: k != 'full'))
        self.assertEqual(set(kinds), {'full', 'small'})
        d = tempfile.mkdtemp(prefix='cgsft-r2g-', dir=os.environ.get('R2_TEST_TMP') or None)
        try:
            p = os.path.join(d, 'list_test.jsonl')
            with open(p, 'wb') as f:
                f.write(b''.join(json.dumps(r).encode() + b'\n' for r in test))
            rows = SFT.read_test_list({'path': p, 'sha256': sha(open(p, 'rb').read())})
            self.assertEqual(len(rows), len(test))
            by_id = {SFT.item_of(x)[0]: x for x in items}
            small = [by_id[i] for i in got if SFT.item_of(by_id[i])[1] == 'small']
            self.assertEqual(set(SFT.prompt_keys(rows)) & set(SFT.prompt_keys(small)), set())
            self.assertEqual(SFT.prompt_keys(small[:1]), [F.prompt_key(small[0])])
            with self.assertRaises(SFT.BuildRefused):            # a train row is not a test-split row
                q = os.path.join(d, 'list_train.jsonl')
                with open(q, 'wb') as f:
                    f.write(json.dumps(small[0]).encode() + b'\n')
                SFT.read_test_list({'path': q, 'sha256': sha(open(q, 'rb').read())})
        finally:
            shutil.rmtree(d, ignore_errors=True)


class TestCommitCheck(unittest.TestCase):
    """Ruling 11's commit check on a throwaway git repo the test makes itself (two CODE_FILES copied in, one commit).
    It never reads the caller's checkout, its HEAD or its uncommitted state, so it passes on a clean tree and a dirty
    one alike."""
    FILES = ('design/primitives/r2/sft_r3a.py', 'runner/records.py')

    def git(self, root, *args):
        return subprocess.run(['git', '-C', root, *args], capture_output=True, text=True, timeout=60,
                              check=True).stdout.strip()

    def test_against_head(self):
        d = tempfile.mkdtemp(prefix='cgsft-commit-', dir=os.environ.get('R2_TEST_TMP') or None)
        old = SFT.CODE_FILES
        try:
            with mock.patch.dict(os.environ):
                for k in [k for k in os.environ if k.startswith('GIT_')]:     # no GIT_DIR etc. from the caller
                    del os.environ[k]
                os.environ.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull)
                self.git(d, 'init', '-q')
                for rel in self.FILES:
                    os.makedirs(os.path.dirname(os.path.join(d, rel)), exist_ok=True)
                    shutil.copyfile(os.path.join(ROOT, rel), os.path.join(d, rel))
                self.git(d, 'add', '--', *self.FILES)
                self.git(d, '-c', 'user.name=t', '-c', 'user.email=t@t.invalid', 'commit', '-q', '--no-gpg-sign',
                         '--no-verify', '-m', 'record')
                head = self.git(d, 'rev-parse', 'HEAD')
                a, b = self.FILES
                SFT.CODE_FILES = self.FILES
                self.assertEqual(SFT.commit_problems(head, d), [])
                self.assertEqual(SFT.commit_problems('x' * 40, d), ['the commit of record is not 40 hex digits'])
                self.assertEqual(SFT.commit_problems('0' * 40, d),          # 40 hex digits, but no such commit
                                 [f'{r} differs from the commit of record' for r in self.FILES])
                with open(os.path.join(d, b), 'ab') as f:
                    f.write(b'\n# edited after the commit\n')
                self.assertEqual(SFT.commit_problems(head, d), [f'{b} differs from the commit of record'])
                self.git(d, 'add', '--', b)                                   # staged is still not committed
                self.assertEqual(SFT.commit_problems(head, d), [f'{b} differs from the commit of record'])
                SFT.CODE_FILES = (a, 'design/primitives/r2/no_such_file.py')
                self.assertEqual(SFT.commit_problems(head, d),
                                 ['design/primitives/r2/no_such_file.py is missing from the tree'])
                SFT.CODE_FILES = (a,)                     # a symlink to the committed bytes is not the file
                moved = os.path.join(d, 'moved.py')
                os.rename(os.path.join(d, a), moved)
                os.symlink(moved, os.path.join(d, a))
                self.assertEqual(SFT.commit_problems(head, d), [f'{a} is missing from the tree'])
        finally:
            SFT.CODE_FILES = old
            shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(T.main(sys.modules[__name__]))
