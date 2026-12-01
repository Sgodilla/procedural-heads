"""R2b-2a: the training exporter's r3a mode (dataengine/exporter.py) and its mutants.

R3a (the first SFT run) exports through export_file(..., mode='r3a'); mode 'r2' stays the default and is tested by
test_exporter_r2.py, proto/tests/mutate.py and runner/tests/m4_r2_quarantine_test.py. What is checked here (the design
note's Q1-Q6 and the coordinator's rulings of 17 Nov):
  must (j)  each mode refuses the other's records. r3a refuses the whole file unless every record carries every marker:
            the pinned licence tag and the pinned oracle model string (exact), world 'real', the run log's row with
            world 'real' and mode 'r3a', meta.run and every nested 'run' key of meta 'r3a', meta.library and every
            nested 'library' key of meta exactly identity_v21 (N3), and meta.runner.writer_mode 'r3a'. R2 mode refuses
            an R3a record (P24b's R-2).
  dry       N4: a production export refuses any dry marker (meta.runner.dry_run not False, a run_id of the r3a-dry
            form); the writer's dry export (dry=True) takes only records with both; R2 mode takes no dry flag.
  pins      runner/r3a_pins.py, read once at each export (here a temp copy with the pins written in, and a byte copy
            of runner/r3a_markers.py beside it: P24c), with LICENCE_TAG_R3A r3a_markers.LICENCE_TAG: a REQUIRED pin
            that is None, ORACLE_MODEL_R3A None or not 'oracle_r2:<sha8>' (a tail too: A5), the test tag or another
            tag than r3a_markers', no r3a_markers.py beside the pins (every file), a file that is not .py, or a
            caller's system pin table that differs refuses the file; the report names the file's realpath and sha256
            (N2); pins() includes ORACLE_MODEL_R3A (N6).
  fields    G22 with SYSTEM_PINS_R3A; task.form 'code'; task.kind 'full' or 'small'; S1's allowlist below a turn's
            content and a call result's images (the review's probe), and their image items deny-scanned.
  undo      'instructed' only (cut C): 'measured', an entry without a kind, and C4's 'state' and 'rule' (by name:
            full R3) are refused, so a restore cannot pass; check_undos still runs after.
  HDRI      G26: drawable() for every id (turn -1, the log, task.env); an id that offered() accepts but the H3 reserve
            holds is refused; a rule without drawable() refuses; reasons never name the id (N1: fixed text).
  deny      DENY and R3A_DENY (S3) on G22's scope: one token per R3A_DENY alternative and form (separators,
            camelCase, letter-or-digit tails, a match ending at '_'), inside identifiers and in any case; words next to
            them that must pass (refs_shape); DENY is main's, unchanged.
  R26       R26R3a: R26's sources plus the R3a system text and the r3a library's docstrings; a plain R26 refuses;
            the system text must be a SYSTEM_PINS_R3A text, at build and against the export's pins (S2).
  G14       R3aAdults: the people table's PASS rows, then the injected keep-time check of the submitted character,
            called with the sha256 of the record's line (no newline; a line not written by json.dumps too: A8) and a
            copy of the record (A3); either part missing refuses.
  file      .jsonl, one record object per line, read once (N5), no other line break.
FC-2: no node kind or cell grammar is checked in r3a, so nothing here tests one.

The task names follow R2g-a's families_r3a.record_task: full_episode (kind full); face_delta (small);
recovery/undo_replace (instructed undo); recovery/undo_replace_keep and recovery/fix_traceback (no undo).

The cases are functions of a Ctx that raise AssertionError (need()). Every file a case writes goes into the case's own
folder of the test's temp dir (under CHARGEN_TEST_TMP when set): the run log, the people table, the pinned copy of
r3a_pins.py (the exporter's R3A_PINS_FILE points at it) and the R3a R26 sources. setUp points CHARGEN_RUN_LOG into the
temp dir and asserts every path lies under it. The HDRI rule is a stub whose ids are made up (StubRule), except in
RealHdriRule, which draws one drawable id and one reserved id that offered() accepts from the H3 registration at run
time and never prints either; its folder is on D: only (COMMON_RULES addendum 1: CHARGEN_REAL_TEST_TMP, or
CHARGEN_TEST_TMP when that lies on D:, with realpath and st_dev checks; it skips without one). The other fixtures are
synthetic, so CHARGEN_TEST_TMP may stay unset (addendum 1).
CHARGEN_MUTANT_ONLY=<id,id> runs a shard of the mutants (slot holds).

Mutants (MUTANTS): literal replacements in exporter.py's text, each applying exactly once. Each runs in a fresh child
process (this file with --mutant), which executes the mutated text as a module and runs every case. A mutant is killed
only by a case that fails with an AssertionError (another exception is recorded as a crash and does not count);
a child stops at its first kill, except under CHARGEN_MUTANT_VERBOSE=1, which runs every case and prints the kill
table; CHARGEN_MUTANT_KILLS=<file> writes the table (first kills, or every case's) there.

    cd procedural-heads && CHARGEN_REAL_TEST_TMP=<D: dir> nice -n 19 ~/venvs/chargen-model/bin/python -I -B \\
        design/primitives/proto/tests/test_exporter_r3a.py
"""
import contextlib
import copy
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

T_DIR = os.path.dirname(os.path.abspath(__file__))
PRIM = os.path.dirname(os.path.dirname(T_DIR))
ROOT = os.path.dirname(os.path.dirname(PRIM))
EXPORTER = os.path.join(PRIM, 'dataengine', 'exporter.py')
PINS_SRC = os.path.join(ROOT, 'runner', 'r3a_pins.py')
MARKERS_SRC = os.path.join(ROOT, 'runner', 'r3a_markers.py')   # P24c: r3a_pins.py loads it from its own folder
TMP_ROOT = os.environ.get('CHARGEN_TEST_TMP') or None
RUN_LOG_ENV = 'CHARGEN_RUN_LOG'
D_MOUNT = '/data'
REAL_TMP_ENV = 'CHARGEN_REAL_TEST_TMP'          # addendum 1: a test that writes real ids writes only on D:


def d_only_dir(prefix):
    """A new folder for a test that writes real catalogue ids (COMMON_RULES addendum 1): under
    CHARGEN_REAL_TEST_TMP, or CHARGEN_TEST_TMP when that lies on D:; its realpath under /data/ and its st_dev D:'s
    (and not the laptop disk's). None when there is no such folder (the test skips; never /tmp or /var/tmp)."""
    try:
        dev = os.stat(D_MOUNT).st_dev
        if dev == os.stat('/').st_dev:
            return None                          # /data is a plain folder of the laptop disk: D: is absent
        for base in (os.environ.get(REAL_TMP_ENV), os.environ.get('CHARGEN_TEST_TMP')):
            real = os.path.realpath(base) if base else None
            if real and real.startswith(D_MOUNT + os.sep) and os.path.isdir(real) and os.stat(real).st_dev == dev:
                d = os.path.realpath(tempfile.mkdtemp(prefix=prefix, dir=real))
                if d.startswith(D_MOUNT + os.sep) and os.stat(d).st_dev == dev:
                    return d
                shutil.rmtree(d, ignore_errors=True)
    except OSError:
        return None
    return None


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()




def _markers_tag():
    """runner/r3a_markers.py's LICENCE_TAG (P24c: LICENCE_TAG_R3A, once pinned, must equal it), loaded by path
    (stdlib only at import)."""
    spec = importlib.util.spec_from_file_location('exporter_r3a_test_markers', MARKERS_SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.LICENCE_TAG


TAG = _markers_tag()                         # PREREG_R3a's tag: r3a_markers.LICENCE_TAG (never 'test', never R2's)
OTHER_TAG = 'R3a exporter test licence'      # a tag that is neither: refused, since it is not r3a_markers'
R2_TAG = 'DiffLocks NC research'
ORACLE = 'oracle_r2:5ab17dec'                # a stand-in for the pinned 'oracle_r2:<sha8>' model string
SYSTEM_FILE = 'system_r3a_code.txt'
SYSTEM_TEXT = ('You shape one photoreal head with the r3a library in Python cells, and you measure the face against '
               'the references before every change you make, then submit it.')
SYSTEM = {'file': SYSTEM_FILE, 'sha256': sha(SYSTEM_TEXT)}
PINS = {'PREREG_R3A_SHA256': '2' * 64, 'LICENCE_TAG_R3A': TAG, 'SYSTEM_PINS_R3A': {SYSTEM_FILE: SYSTEM['sha256']},
        'K_TABLE_R3A_SHA256': None, 'ORACLE_MODEL_R3A': ORACLE}
LIB_DOC = ('Widen or narrow the nasal bridge in whole millimetres while the tip of the nose stays exactly where it '
           'was before.')
QUOTE_SYSTEM = 'I will measure the face against the references before every change you make.'
QUOTE_LIB = 'Here the tip of the nose stays exactly where it was before.'
PROV = {'model': ORACLE, 'run_id': 'exptest-r3a-01', 'seed': 7, 'world': 'real', 'licence_tag': TAG}
RUNNER = {'task_id': 'exptest_task', 'end_reason': 'submitted', 'submitted': True, 'same': True, 'rebuild_ok': True,
          'budget': None, 'timing': {'wall_s': 1.0, 'gen_s': 0.5, 'tool_s': 0.5, 'elapsed_s': 1.0},
          'recovered_faults': [], 'writer_mode': 'r3a', 'prereg_sha256': '2' * 64, 'k_table_sha256': None}
META = {'person_id': 'p-exp-1', 'library': 'identity_v21', 'run': 'r3a', 'runner': RUNNER}
PEOPLE_ROWS = [{'person_id': 'p-exp-1', 'verdict': 'PASS', 'shot': 's1'},
               {'person_id': 'p-exp-1', 'verdict': 'PASS', 'shot': 's4'},
               {'person_id': 'p-exp-2', 'verdict': 'FAIL', 'shot': 's1'}]
# one token per R3A_DENY alternative and form, each planted alone; and words beside them that must pass. S3 (17
# Nov): every form the patch 1 review lists (separators, camelCase, letter-or-digit tails), and tokens whose match
# ends at '_' (start_seed_value, r3a_trn_x: the review's A4)
R3A_DENY_TOKENS = ('identity_v21', 'identity_v3', 'identity_v21_s075', 'IDENTITY_V21', 'start_seed', 'start_seeds',
                   'Start_Seed', 'rows_sha', 'rows_sha256', 'setup_sha', 'setup_shasum', 'refs_sha', 'refs_shas',
                   'pool_mean', 'poolmean', 'pool_mean_face', 'r3a_trn', 'r3a_eval', 'r3a_test', 'r3a_dev', 'R3A_TRN',
                   'x_start_seed', 'lib_identity_v21', 'face.pool_mean',
                   'identity-v21', 'start-seed', 'startSeed', 'rows-sha256', 'pool-mean', 'r3a-trn',
                   'start_seed0', 'rows_sha256hex', 'setup_sha256sum', 'refs_sha1sum', 'r3a_trn1', 'r3a_trns',
                   'identity v21', 'start seed', 'rows sha256', 'pool mean', 'r3a dev', 'rows.sha256', 'identityV21',
                   'poolMeanFace', 'r3aTrn', 'rowsSha256', 'startSeedValue', 'refs_shasums', 'start_seeding',
                   'r3a_testing', 'start_seed_value', 'r3a_trn_x', 'rows_sha256_x', 'refs_sha_x', 'identity_v21x')
R3A_PASS_WORDS = ('identity', 'identity_v', 'start_from', 'restart_seed', 'rows', 'setup', 'refs', 'refs_shape',
                  'refsShape', 'refs-shape', 'rows.shape', 'setup_shadow', 'rows_shared', 'pool', 'pooling',
                  'pooled mean', 'r3a', 'r3a_train', 'r3a training', 'seed', 'sha', 'restart seed', 'identity v')
DENY_PATTERN_SHA256 = 'a59d8bb541bcf34482fffb884b09bf51c985cbd233a5fed0d16825e3f5fda592'   # main 744a3f9's DENY (E7's)
DRY_RUN_ID = 'r3a-dry-exptest-01'            # a dry run's run id (N4)
IMG = {'image_id': 'r1', 'size': [512, 512], 'sha256': '4' * 64, 'view': 'front', 'tier': 'P1'}   # drive.py's form
UIMG = {'type': 'image', 'size': [512, 512], 'sha256': '5' * 64}                                 # a user content image
# R26R3a's pins before a Ctx loads the pins file (S2: the R3a system text must be one of SYSTEM_PINS_R3A's)
STANDIN_PINS = types.SimpleNamespace(SYSTEM_PINS_R3A=dict(PINS['SYSTEM_PINS_R3A']))


class StubRule:
    """Stands in for serverlib/hdri_rule.py: no catalogue is read. Made-up ids: DRAW is drawable; HELD is offered but
    in the reserve (drawable() refuses it); NONE is not offered; RAISE makes drawable() raise; LEAK is refused with a
    reason that names it (as _load_h3's messages can: N1)."""
    DRAW, HELD, NONE, RAISE = 'stubsky_open', 'stubsky_kept_back', 'stubsky_absent', 'stubsky_raise'
    LEAK = 'stubsky_leaky'

    @staticmethod
    def offered(hdri_id, entries=None, md5=None):
        if hdri_id in (StubRule.DRAW, StubRule.HELD, StubRule.RAISE, StubRule.LEAK):
            return True, ''
        return False, 'test stub: not offered'

    @staticmethod
    def drawable(hdri_id, md5=None, entries=None):
        if hdri_id == StubRule.RAISE:
            raise RuntimeError('test stub')
        if hdri_id == StubRule.HELD:
            return False, 'H3 held-out reserve'
        if hdri_id == StubRule.LEAK:
            return False, f'{hdri_id} is in two reserved groups'
        return StubRule.offered(hdri_id, entries=entries, md5=md5)


class OfferOnlyRule:
    """R2's view of the rule: offered() accepts every id, and there is no drawable()."""

    @staticmethod
    def offered(hdri_id, entries=None, md5=None):
        return True, ''


def under(path, d):
    return os.path.commonpath([os.path.realpath(path), d]) == d


def need(cond, msg):
    if not cond:
        raise AssertionError(msg)


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(''.join(json.dumps(r) + '\n' for r in rows))


def cell(code, text='[cell ok]', ok=True):
    return {'name': 'python', 'args': {'code': code}, 'result': {'text': text, 'images': [], 'ok': ok}}


def record(task, turns, log, evidence=(), **kw):
    r = {'provenance': dict(PROV), 'task': dict(task, system=dict(SYSTEM)), 'turns': copy.deepcopy(turns),
         'server_calls': copy.deepcopy(log), 'undo_evidence': [dict(e) for e in evidence], 'meta': copy.deepcopy(META)}
    r.update(kw)
    return r


START = {'turn': -1, 'name': 'face.start_from', 'args': {}}


def small_rec(**kw):
    """face_delta, kind small: one instruction, one trained cell."""
    return record({'form': 'code', 'kind': 'small', 'family': 'face_delta', 'recovery': None},
                  [{'role': 'user', 'content': 'Make the nose 1 mm wider.'},
                   {'role': 'assistant', 'content': '',
                    'calls': [cell('cg.face.adjust_nose_width(delta_mm=1.0)', '[cell 1 ok]')]}],
                  [START, {'turn': 1, 'name': 'face.adjust_nose_width', 'args': {'delta_mm': 1.0}}], **kw)


UNDO_TURNS = [{'role': 'user', 'content': 'Edit the character in this session.'},
              {'role': 'assistant_context', 'content': '',
               'calls': [cell('cg.face.adjust_chin_height(delta_mm=1.5)', 'ok')]},
              {'role': 'user', 'content': 'The last edit went the wrong way. Undo it and change chin height by -1.2 mm '
                                          'instead.'},
              {'role': 'assistant', 'content': '',
               'calls': [cell('cg.doc.undo(cells=1)\ncg.face.adjust_chin_height(delta_mm=-1.2)', '[cell 2 ok]')]}]
UNDO_LOG = [START, {'turn': 1, 'name': 'face.adjust_chin_height', 'args': {'delta_mm': 1.5}},
            {'turn': 3, 'name': 'doc.undo', 'args': {'cells': 1}},
            {'turn': 3, 'name': 'face.adjust_chin_height', 'args': {'delta_mm': -1.2}}]
INSTRUCTED = {'kind': 'instructed', 'turn': 3, 'instruction_turn': 2}


def undo_rec(evidence=(INSTRUCTED,), family='recovery', recovery='undo_replace', **kw):
    """recovery/undo_replace (plain or clamp: the variant is never in the record): the wrong edit as masked history,
    the instruction, one trained cell with the undo and the right edit, and the runner's instructed entry."""
    return record({'form': 'code', 'kind': 'small', 'family': family, 'recovery': recovery}, UNDO_TURNS, UNDO_LOG,
                  evidence, **kw)


def keep_rec(**kw):
    """recovery/undo_replace_keep: the edit is kept (no undo, no evidence)."""
    turns = copy.deepcopy(UNDO_TURNS[:2]) + [
        {'role': 'user', 'content': 'Keep that edit, and make the jaw 1 mm wider too.'},
        {'role': 'assistant', 'content': '', 'calls': [cell('cg.face.adjust_jaw_width(delta_mm=1.0)', '[cell 2 ok]')]}]
    log = UNDO_LOG[:2] + [{'turn': 3, 'name': 'face.adjust_jaw_width', 'args': {'delta_mm': 1.0}}]
    return record({'form': 'code', 'kind': 'small', 'family': 'recovery', 'recovery': 'undo_replace_keep'}, turns, log,
                  **kw)


def traceback_rec(**kw):
    """recovery/fix_traceback: a failed cell as masked history, then the fix (no undo)."""
    turns = [{'role': 'user', 'content': 'Edit the character in this session.'},
             {'role': 'assistant_context', 'content': '',
              'calls': [cell('cg.face.adjust_nose_widht(delta_mm=1.0)', 'AttributeError: no such primitive', False)]},
             {'role': 'user', 'content': 'That cell failed. Fix it.'},
             {'role': 'assistant', 'content': '',
              'calls': [cell('cg.face.adjust_nose_width(delta_mm=1.0)', '[cell 2 ok]')]}]
    log = [START, {'turn': 3, 'name': 'face.adjust_nose_width', 'args': {'delta_mm': 1.0}}]
    return record({'form': 'code', 'kind': 'small', 'family': 'recovery', 'recovery': 'fix_traceback'}, turns, log,
                  **kw)


def full_rec(**kw):
    """full_episode, kind full: render, then submit."""
    turns = [{'role': 'user', 'content': 'Build the person in the reference photos as a photoreal head, then submit.'},
             {'role': 'assistant', 'content': '', 'calls': [cell('r = cg.render(views=["front"], tier="P1")')]},
             {'role': 'assistant', 'content': '', 'calls': [cell('cg.submit()')]}]
    log = [START, {'turn': 1, 'name': 'render', 'args': {}}, {'turn': 2, 'name': 'submit', 'args': {}}]
    return record({'form': 'code', 'kind': 'full', 'family': 'full_episode', 'recovery': None,
                   'env': {'class': 'studio'}}, turns, log, **kw)


FAULT_EV = {'turn': 3, 'measure': 'measure.hair', 'key': 'below_chin_mm', 'target': 60.0, 'before': 80.0,
            'after': 20.0, 'repeat_sd': 3.0}


def fault_rec(evidence=(FAULT_EV,), **kw):
    """A full episode with a measured undo (cut C's kind; R2's 3-sd rule would accept this evidence)."""
    turns = [{'role': 'user', 'content': 'Build the person in the reference photos as a photoreal head, then submit.'},
             {'role': 'assistant', 'content': '', 'calls': [cell(
                 'cg.hair.grow_style(style="mid_straight_01")\nr = cg.render(views=["front"], tier="P1")\n'
                 'h = cg.measure.hair(image=r[0])')]},
             {'role': 'assistant_context', 'content': '',
              'calls': [cell('cg.hair.cut_below(below_chin_mm=(h["below_chin_mm"] + 40))')]},
             {'role': 'assistant', 'content': '', 'calls': [cell('cg.doc.undo(cells=1)')]},
             {'role': 'assistant', 'content': '',
              'calls': [cell('cg.hair.cut_below(below_chin_mm=(h["below_chin_mm"] - 10))')]}]
    log = [START, {'turn': 1, 'name': 'hair.grow_style', 'args': {}}, {'turn': 1, 'name': 'render', 'args': {}},
           {'turn': 1, 'name': 'measure.hair', 'args': {}}, {'turn': 2, 'name': 'hair.cut_below', 'args': {}},
           {'turn': 3, 'name': 'doc.undo', 'args': {'cells': 1}}, {'turn': 4, 'name': 'hair.cut_below', 'args': {}}]
    return record({'form': 'code', 'kind': 'full', 'family': 'full_episode', 'recovery': None,
                   'env': {'class': 'studio'}}, turns, log, evidence, **kw)


RESTORE_EV = {'turn': 2, 'measure': 'measure.compare_shape', 'key': 'error_mm', 'target': 0.0, 'before': 1.0,
              'after': 2.5, 'repeat_sd': 0.1}


def restore_rec(evidence=(RESTORE_EV,), **kw):
    """A fit undone by doc.restore (C4: an undo that needs measured evidence)."""
    turns = [{'role': 'user', 'content': 'Fit the face to the references, re-measure, and keep the fit only if it '
                                         'helps.'},
             {'role': 'assistant', 'content': '',
              'calls': [cell('cg.doc.checkpoint(name="pre_fit")\nf = cg.face.fit_measured()')]},
             {'role': 'assistant', 'content': '', 'calls': [cell('cg.doc.restore(name="pre_fit")')]}]
    log = [START, {'turn': 1, 'name': 'doc.checkpoint', 'args': {'name': 'pre_fit'}},
           {'turn': 1, 'name': 'face.fit_measured', 'args': {}},
           {'turn': 2, 'name': 'doc.restore', 'args': {'name': 'pre_fit'}}]
    return record({'form': 'code', 'kind': 'small', 'family': 'face_delta', 'recovery': None}, turns, log, evidence,
                  **kw)


def hdri_rec(h, where):
    """small_rec with an HDRI set: 'start' (the trusted start, turn -1), 'log' (a logged set_hdri at turn 1) or 'env'
    (task.env.hdri_id)."""
    r = small_rec()
    if where == 'env':
        r['task']['env'] = {'class': 'studio', 'hdri_id': h}
    else:
        r['server_calls'].insert(1, {'turn': -1 if where == 'start' else 1, 'name': 'env.set_hdri',
                                     'args': {'hdri_id': h}})
    return r


def edit(rec, fn):
    rec = copy.deepcopy(rec)
    fn(rec)
    return rec


def img_rec(images=(IMG,)):
    """full_rec whose render cell's result shows images (S1)."""
    return edit(full_rec(), lambda r: r['turns'][1]['calls'][0]['result'].update(images=copy.deepcopy(list(images))))


def uimg_rec(items):
    """small_rec whose user turn is a list of content items (S1)."""
    return edit(small_rec(), lambda r: r['turns'][0].update(content=copy.deepcopy(list(items))))


def dry_rec(**kw):
    """small_rec from a dry run (N4): run_id r3a-dry-..., meta.runner.dry_run True."""
    return edit(small_rec(**kw), lambda r: (r['provenance'].update(run_id=DRY_RUN_ID),
                                            r['meta']['runner'].update(dry_run=True)))


def clean_records():
    return [small_rec(), undo_rec(), keep_rec(), traceback_rec(), full_rec(), hdri_rec(StubRule.DRAW, 'start'),
            hdri_rec(StubRule.DRAW, 'log'), hdri_rec(StubRule.DRAW, 'env')]


class Submitted:
    """The injected keep-time check (R3aAdults.submitted): None for a line this test wrote whose person is not in
    refuse; it records every call."""

    def __init__(self):
        self.calls, self.expect, self.refuse = [], set(), set()

    def __call__(self, line_sha256, rec):
        self.calls.append((line_sha256, rec))
        if line_sha256 not in self.expect:
            return 'not the sha256 of a line this test wrote'
        if (rec.get('meta') or {}).get('person_id') in self.refuse:
            return 'no keep-time PASS (test)'
        return None


class Ctx:
    """One run of the cases against one module (the live exporter or a mutant) in its own folder: the run log (world
    'real', mode 'r3a'), the sha-pinned people table, the pinned copy of r3a_pins.py (mod.R3A_PINS_FILE) and the
    keep-time check."""

    def __init__(self, mod, d, r26):
        self.E, self.d, self.r26, self.n = mod, d, r26, 0
        mod.R3A_PINS_FILE = self.pins_file()
        self.logp = self.path('runs.jsonl')
        write_jsonl(self.logp, [self.row()])
        self.log = mod.load_run_log(self.logp)
        self.tablep = self.path('people.jsonl')
        write_jsonl(self.tablep, PEOPLE_ROWS)
        self.table_sha = hashlib.sha256(open(self.tablep, 'rb').read()).hexdigest()
        self.people = mod.AdultTable(self.tablep, self.table_sha)
        self.check = Submitted()
        self.adults = mod.R3aAdults(self.people, self.check)
        self.pinned, why = mod.r3a_pins()
        need(self.pinned is not None, f'the test pins do not load: {why}')

    def path(self, *parts):
        p = os.path.join(self.d, *parts)
        need(under(p, self.d), f'{p} is outside the test dir {self.d}')
        return p

    def row(self, **kw):
        return dict({'run_id': PROV['run_id'], 'model': PROV['model'], 'seed': PROV['seed'], 'world': 'real',
                     'out_root': self.d, 'mode': 'r3a', 'licence_tag': TAG}, **kw)

    def run_log(self, **kw):
        self.n += 1
        p = self.path(f'runs{self.n:03d}.jsonl')
        write_jsonl(p, [{k: v for k, v in self.row(**kw).items() if v is not None}])
        return self.E.load_run_log(p)

    def pins_file(self, extra='', markers=True, **over):
        """runner/r3a_pins.py with PINS (and over) written over its None lines, in a folder of its own, with a byte
        copy of runner/r3a_markers.py beside it (P24c: r3a_pins.py loads it from its own folder; markers=False leaves
        it out)."""
        self.n += 1
        src = open(PINS_SRC, encoding='utf-8').read()
        for k, v in dict(PINS, **over).items():        # the pin's own line, whatever it holds (None, or PREREG_R3a's value)
            pat = re.compile(rf'^{re.escape(k)} = .*$', re.M)
            need(len(pat.findall(src)) == 1, f'r3a_pins.py has no single line for {k}')
            src = pat.sub(lambda m, k=k, v=v: f'{k} = {v!r}', src, count=1)
        p = self.path(f'pins{self.n:03d}', 'runner', 'r3a_pins.py')
        os.makedirs(os.path.dirname(p))
        with open(p, 'w', encoding='utf-8') as f:
            f.write(src + extra)
        if markers:
            shutil.copyfile(MARKERS_SRC, os.path.join(os.path.dirname(p), 'r3a_markers.py'))
        return p

    @contextlib.contextmanager
    def pins(self, extra='', path=None, markers=True, **over):
        old = self.E.R3A_PINS_FILE
        self.E.R3A_PINS_FILE = path or self.pins_file(extra, markers, **over)
        try:
            yield
        finally:
            self.E.R3A_PINS_FILE = old

    def export(self, recs, adults=True, log=None, pins=None, mode='r3a', r26=True, suffix='.jsonl', data=None,
               dry=False, dumps=json.dumps):
        self.n += 1
        recs = recs if isinstance(recs, list) else [recs]
        lines = [dumps(r) for r in recs]
        self.check.expect = {sha(x) for x in lines}
        p = self.path(f'out{self.n:03d}{suffix}')
        with open(p, 'w', encoding='utf-8') as f:
            f.write(''.join(x + '\n' for x in lines) if data is None else data)
        return self.E.export_file(p, self.r26 if r26 is True else r26, self.log if log is None else log,
                                  adults=self.adults if adults is True else adults, system_pins=pins, mode=mode,
                                  dry=dry)

    def kept(self, rec, **kw):
        out, report = self.export(rec, **kw)
        need('refused' not in report, f'the file was refused: {report.get("refused")}')
        return len(out) == 1, report

    def refused(self, recs, what, has=None, **kw):
        """The whole file is refused (no example), and the reason holds `has` when given."""
        out, report = self.export(recs, **kw)
        need(out == [] and 'refused' in report, f'{what}: not refused ({len(out)} examples; {report})')
        if has is not None:
            need(has in report['refused'], f'{what}: the refusal does not say {has!r}: {report["refused"]}')
        return report


# --- the cases: each takes a Ctx and raises AssertionError on a failure ----------------------------------------------

def case_clean_kept(c):
    """The clean R3a records pass every check; each example is the training view; the keep-time check is called once
    per record, in order, with the sha256 of its line and the record; the report has mode r3a and the line shas."""
    recs = clean_records()
    out, rep = c.export(recs)
    need('refused' not in rep, f'a clean r3a file was refused: {rep.get("refused")}')
    need(len(out) == len(recs), f'{len(out)} of {len(recs)} clean records kept: {rep["matches"][:3]}')
    need(rep['mode'] == 'r3a' and rep['records'] == len(recs), f'the report: {rep}')
    shas = [sha(json.dumps(r)) for r in recs]
    need(rep['line_sha256'] == shas, 'the report\'s line_sha256 is not the sha256 of each line, in order')
    need([x[0] for x in c.check.calls] == shas, 'the keep-time check was not called once per record with its line sha')
    need([x[1] for x in c.check.calls] == recs, 'the keep-time check was not given the record')
    for v, r in zip(out, recs):
        need(set(v) == {'provenance', 'task', 'turns'}, f'an example holds {sorted(v)}')
        need(v['provenance'] == r['provenance'] and v['task'] == r['task'], 'an example\'s provenance or task changed')
    need(sum(rep[k] for k in ('field_dropped', 'undo_dropped', 'hdri_dropped', 'deny_dropped', 'r26_dropped',
                              'adult_dropped')) == 0, f'a clean record was counted as dropped: {rep}')
    real = os.path.realpath(c.E.R3A_PINS_FILE)
    need(rep['dry'] is False, 'the report does not say dry False')
    need(rep['pins_file'] == real and rep['pins_sha256'] == hashlib.sha256(open(real, 'rb').read()).hexdigest(),
         'the report does not name the pins file\'s realpath and sha256 (N2)')
    need(rep['r3a_sources'] == c.r26.r3a_sources and rep['r3a_sources']['system_sha256'] == SYSTEM['sha256']
         and set(rep['r3a_sources']) == {'system_text', 'system_sha256', 'library', 'docstrings_sha256'},
         f'the report does not carry R26R3a\'s sources (S2): {rep.get("r3a_sources")}')
    link = c.path('pins_link.py')
    os.symlink(real, link)
    with c.pins(path=link):
        out, rep = c.export([small_rec()])
    need(len(out) == 1 and rep['pins_file'] == real, f'a linked pins file is not named by its realpath (N2): {rep}')


def case_modes(c):
    """must (j), and the mode argument: R2 mode refuses an R3a file (an R3a record with R2's provenance is refused by
    P24b's quarantine, R-2); an unknown mode is refused, by export_file and by exportable."""
    c.refused(small_rec(), 'an R3a record in R2 mode', mode='r2', pins={SYSTEM_FILE: SYSTEM['sha256']})
    r2pv = edit(small_rec(), lambda r: r['provenance'].update(model='r2-scripted-solver', licence_tag=R2_TAG))
    log2 = c.run_log(model='r2-scripted-solver', mode='r2')
    c.refused(r2pv, 'R2 provenance with R3a meta markers, in R2 mode', has='R-2', mode='r2', log=log2,
              pins={SYSTEM_FILE: SYSTEM['sha256']}, adults=c.people)
    c.refused(r2pv, 'R2 provenance in r3a mode', log=log2)
    c.refused(small_rec(), 'mode r4', has='is not one of', mode='r4')
    p = c.path('modes.jsonl')
    write_jsonl(p, [small_rec()])
    need(c.E.exportable(p, c.log, mode='r3a', r3a=c.pinned) == (True, ''), 'exportable(mode r3a) refused a clean file')
    need(c.E.exportable(p, c.log, mode='r3a_x', r3a=c.pinned)[0] is False, 'exportable accepted an unknown mode')
    need(c.E.exportable(p, c.log, mode='r3a', r3a=None)[0] is False, 'exportable(mode r3a) passed without pins')


def case_r2_records(c):
    """must (j): an R2 record (R2's tag and model, no R3a markers) refuses the whole r3a file."""
    r2 = edit(small_rec(), lambda r: (r['provenance'].update(model='r2-scripted-solver', licence_tag=R2_TAG),
                                      r.update(meta={'person_id': 'p-exp-1'})))
    c.refused([small_rec(), r2], 'an R2 record in an r3a file', log=c.run_log(model='r2-scripted-solver'))
    need(c.check.calls == [], 'the keep-time check ran for a file that was refused')


def case_pins(c):
    """The pins (runner/r3a_pins.py, read at each export): a REQUIRED pin or ORACLE_MODEL_R3A that is None, a model pin
    not of the form oracle_r2:<sha8>, a tag pinned as 'test' or R2's (even past a pin_problems that passes), or a file
    that does not load refuses; the caller's system pins must equal SYSTEM_PINS_R3A or be None."""
    for name in ('PREREG_R3A_SHA256', 'LICENCE_TAG_R3A', 'SYSTEM_PINS_R3A'):
        with c.pins(**{name: None}):
            c.refused(small_rec(), f'{name} None', has=f'{name} is not pinned')
    with c.pins(ORACLE_MODEL_R3A=None):
        c.refused(small_rec(), 'ORACLE_MODEL_R3A None', has='not pinned as oracle_r2')
    for bad in ('oracle_r2:XYZ', 'oracle_r2:5ab17de', 'oracle_r2:5AB17DEC', 'oracle_r3:5ab17dec', 'r2:5ab17dec',
                'oracle_r2:5ab17decZZ', 'oracle_r2:5ab17dec '):
        with c.pins(ORACLE_MODEL_R3A=bad):
            r = edit(small_rec(), lambda x: x['provenance'].update(model=bad))
            c.refused(r, f'model pin {bad!r}', has='not pinned as oracle_r2', log=c.run_log(model=bad))
    loose = '\n\ndef pin_problems(pins=None):\n    return []\n'
    for tag in ('test', R2_TAG):
        with c.pins(extra=loose, LICENCE_TAG_R3A=tag):
            r = edit(small_rec(), lambda x: x['provenance'].update(licence_tag=tag))
            c.refused(r, f'the tag pinned as {tag!r}', has='LICENCE_TAG_R3A is the test tag or R2')
    with c.pins(path=c.path('no_pins', 'r3a_pins.py')):
        c.refused(small_rec(), 'no pins file', has='could not be loaded')
    with c.pins(markers=False):                    # P24c: no r3a_markers.py beside the pins: every file refused
        c.refused(small_rec(), 'a pins copy without r3a_markers.py', has='could not be loaded')
        c.refused([small_rec(), undo_rec()], 'a pins copy without r3a_markers.py (two records)',
                  has='could not be loaded')
    with c.pins(LICENCE_TAG_R3A=OTHER_TAG):        # P24c: the pin must equal r3a_markers.LICENCE_TAG
        r = edit(small_rec(), lambda x: x['provenance'].update(licence_tag=OTHER_TAG))
        c.refused(r, 'a tag other than r3a_markers.LICENCE_TAG', has='r3a_markers.LICENCE_TAG')
    jp = c.path('json_pins', 'r3a_pins.json')
    os.makedirs(os.path.dirname(jp))
    shutil.copyfile(c.E.R3A_PINS_FILE, jp)                 # the pins' Python text, under another name
    shutil.copyfile(MARKERS_SRC, os.path.join(os.path.dirname(jp), 'r3a_markers.py'))
    with c.pins(path=jp):
        c.refused(small_rec(), 'a pins file that is not .py', has='could not be loaded')
    need(c.pinned.pins().get('ORACLE_MODEL_R3A') == ORACLE, 'r3a_pins.pins() leaves out ORACLE_MODEL_R3A (N6)')
    need(c.kept(small_rec(), pins=dict(PINS['SYSTEM_PINS_R3A']))[0], 'the caller\'s equal system pins refused')
    c.refused(small_rec(), 'other caller pins', has='never the caller', pins={SYSTEM_FILE: '3' * 64})
    c.refused(small_rec(), 'empty caller pins', has='never the caller', pins={})


def case_provenance(c):
    """The provenance: the model string exact (another sha8 of the same form refuses), the tag exactly the pin, world
    'real', G22's allowlist, and the run log (its row's world and mode 'r3a', its model and seed, out_root)."""
    clean = small_rec()
    for model in ('oracle_r2:5ab17ded', ORACLE + ' ', 'oracle_r2'):
        r = edit(clean, lambda x: x['provenance'].update(model=model))
        c.refused(r, f'model {model!r}', has='not the pinned oracle model', log=c.run_log(model=model))
    for tag in ('test', R2_TAG, TAG + ' v2', None):
        r = edit(clean, lambda x: x['provenance'].update(licence_tag=tag))
        c.refused([clean, r], f'licence tag {tag!r}', has='licence_tag')
    c.refused(edit(clean, lambda x: x['provenance'].update(world='sim2')), 'world sim2', has='world',
              log=c.run_log(world='sim2'))
    c.refused([clean, edit(clean, lambda x: x['provenance'].update(note='x'))], 'a provenance key off the allowlist',
              has='provenance.note')
    c.refused(clean, 'the row\'s world', has='world', log=c.run_log(world='sim2'))
    c.refused(clean, 'the row\'s mode r2', has="mode 'r3a'", log=c.run_log(mode='r2'))
    c.refused(clean, 'a row without a mode', has="mode 'r3a'", log=c.run_log(mode=None))
    c.refused(clean, 'no row', has='not in the runner', log=c.run_log(run_id='another-run'))
    c.refused(clean, 'another seed', has='does not match', log=c.run_log(seed=8))
    c.refused(clean, 'another out_root', has='output root', log=c.run_log(out_root=c.path('elsewhere')))
    c.refused([clean, edit(clean, lambda x: x['meta'].update({c.E.STAMP_KEY: True}))], 'the stamp key in meta',
              has='stamp')
    c.refused([clean, edit(clean, lambda x: x['meta']['runner'].update(note=c.E.STAMP_TEXT))],
              'the stamp text in meta.runner', has='stamp')


def case_markers(c):
    """must (j): one record without one meta marker refuses the whole file before any keep-time check runs; a v21
    library with a suffix passes."""
    clean = small_rec()
    bad = {'meta.run missing': lambda m: m.pop('run'), 'meta.run r2': lambda m: m.update(run='r2'),
           'meta.library missing': lambda m: m.pop('library'),
           'meta.library identity_v20': lambda m: m.update(library='identity_v20'),
           'meta.library identity_v2': lambda m: m.update(library='identity_v2'),
           'meta.library not a str': lambda m: m.update(library=21),
           'a nested library of v20': lambda m: m['runner'].update(library='identity_v20'),
           'a library in a list': lambda m: m.update(extra=[{'library': 'face_lib_v9'}]),
           'writer_mode dev': lambda m: m['runner'].update(writer_mode='dev'),
           'no runner block': lambda m: m.pop('runner'),
           'meta.library identity_v21_s075': lambda m: m.update(library='identity_v21_s075'),
           'meta.library identity_v210': lambda m: m.update(library='identity_v210'),
           'meta.library with a space': lambda m: m.update(library='identity_v21 '),
           'meta.library IDENTITY_V21': lambda m: m.update(library='IDENTITY_V21'),
           'a nested library identity_v21x': lambda m: m['runner'].update(library='identity_v21x'),
           'a nested run r2': lambda m: m['runner'].update(run='r2'),
           'a run r2 in a list': lambda m: m.update(extra=[{'run': 'r2'}]),
           'a nested run None': lambda m: m['runner'].update(run=None)}
    for what, fn in bad.items():
        c.check.calls.clear()
        c.refused([clean, edit(clean, lambda r: fn(r['meta']))], what, has='r3a: ')
        need(c.check.calls == [], f'{what}: the keep-time check ran before the file was refused')
    c.refused([clean, edit(clean, lambda r: r.pop('meta'))], 'no meta', has='meta')
    need(c.kept(edit(clean, lambda r: r['meta']['runner'].update(library='identity_v21')))[0],
         'a nested identity_v21 refused')
    need(c.kept(edit(clean, lambda r: r['meta']['runner'].update(run='r3a')))[0], 'a nested run r3a refused')
    deep = {'library': 'identity_v21', 'run': 'r3a'}
    for _ in range(c.E.MAX_DEPTH + 2):
        deep = {'x': deep}
    why = c.E.r3a_marker_problem(edit(clean, lambda r: r['meta'].update(extra=deep)))
    need(isinstance(why, str) and why.startswith('r3a: '), 'markers nested past MAX_DEPTH passed (fail closed; A1)')


def case_dry(c):
    """N4: a production export refuses the whole file when a record carries a dry marker (meta.runner.dry_run, or any
    'dry_run' in meta, that is not False; a run_id of the r3a-dry form) before any keep-time check; the writer's dry
    export (dry=True) takes only records with both markers; R2 mode takes no dry flag."""
    clean = small_rec()
    need(c.kept(edit(clean, lambda r: r['meta']['runner'].update(dry_run=False)))[0], 'dry_run False refused')
    for what, fn in (('meta.runner.dry_run True', lambda r: r['meta']['runner'].update(dry_run=True)),
                     ('meta.runner.dry_run None', lambda r: r['meta']['runner'].update(dry_run=None)),
                     ('meta.runner.dry_run 1', lambda r: r['meta']['runner'].update(dry_run=1)),
                     ('a dry_run in a list in meta', lambda r: r['meta'].update(extra=[{'dry_run': True}]))):
        c.check.calls.clear()
        c.refused([clean, edit(clean, fn)], what, has='dry_run')
        need(c.check.calls == [], f'{what}: the keep-time check ran before the file was refused')
    for rid in (DRY_RUN_ID, 'R3A-DRY-x1', 'r3a_dry_x1', 'r3adry1', 'x-r3a-dry-1'):
        r = edit(clean, lambda x: x['provenance'].update(run_id=rid))
        c.refused([r], f'run_id {rid!r}', has='dry run', log=c.run_log(run_id=rid))
    dlog = c.run_log(run_id=DRY_RUN_ID)
    c.refused([dry_rec()], 'a dry-run record in a production export', has='dry', log=dlog)
    c.refused([dry_rec()], 'dry=1 is not the dry export', has='dry', log=dlog, dry=1)
    out, rep = c.export([dry_rec(), dry_rec()], log=dlog, dry=True)
    need('refused' not in rep and len(out) == 2 and rep['dry'] is True,
         f'the dry export refused dry-run records ({rep})')
    for what, rec, log in (('no dry_run', edit(dry_rec(), lambda r: r['meta']['runner'].pop('dry_run')), dlog),
                           ('dry_run False', edit(dry_rec(), lambda r: r['meta']['runner'].update(
                               dry_run=False)), dlog),
                           ('another dry_run False in meta', edit(dry_rec(), lambda r: r['meta'].update(
                               extra=[{'dry_run': False}])), dlog),
                           ('a production run_id', edit(dry_rec(), lambda r: r['provenance'].update(
                               run_id=PROV['run_id'])), c.log),
                           ('a production record', small_rec(), c.log)):
        c.refused([rec], f'the dry export: {what}', has='dry export', log=log, dry=True)
    c.refused(small_rec(), 'R2 mode with a dry flag', has='no dry flag', mode='r2',
              pins={SYSTEM_FILE: SYSTEM['sha256']}, dry=True)


def case_items(c):
    """S1: below a turn's content and a call result's images only the allowlisted keys pass (R3A_CONTENT_ITEM_KEYS,
    R3A_IMAGE_KEYS); any other key, an item that is not an object, images that are not a list or a content that is
    an object drops the record as fields (the review's probe among them); an image item's values are deny-scanned, in
    any role's turn."""
    good = [img_rec(), img_rec([IMG, {k: IMG[k] for k in ('image_id', 'size', 'sha256')}]),
            uimg_rec([{'type': 'text', 'text': 'Make the nose 1 mm wider.'}, UIMG])]
    out, rep = c.export(good)
    need('refused' not in rep and len(out) == 3, f'allowlisted image and content items dropped ({rep})')
    probe = dict(IMG, path='/data/x/front.jpg', rows_sha256='6' * 64, start_seed=1234, hdri=StubRule.HELD)
    bad = [('the review\'s probe', img_rec([probe])),
           ('a user content image with path and person', uimg_rec([dict(UIMG, path='/data/x/r.jpg', person='p1')])),
           ('a result image that is not an object', img_rec(['r1'])),
           ('result images that are not a list', edit(full_rec(), lambda r: r['turns'][1]['calls'][0][
               'result'].update(images={'r1': dict(IMG)}))),
           ('a content item that is not an object', edit(small_rec(), lambda r: r['turns'][0].update(
               content=['Make the nose 1 mm wider.']))),
           ('a content that is an object', edit(small_rec(), lambda r: r['turns'][0].update(
               content={'type': 'text', 'text': 'Make the nose 1 mm wider.'})))]
    bad += [(f'a result image with {k}', img_rec([dict(IMG, **{k: v})]))
            for k, v in (('path', '/x/front.jpg'), ('rows_sha256', '6' * 64), ('start_seed', 1234),
                         ('hdri', StubRule.DRAW), ('person', 'p-exp-1'), ('type', 'image'))]
    bad += [(f'a content item with {k}', uimg_rec([dict(UIMG, **{k: v})]))
            for k, v in (('path', '/x/ref.jpg'), ('image_id', 'r1'), ('view', 'front'), ('person', 'p-exp-1'))]
    for what, rec in bad:
        out, rep = c.export([small_rec(), rec])
        need('refused' not in rep and len(out) == 1 and rep['field_dropped'] == 1,
             f'{what}: not dropped as fields ({rep})')
        need(any('S1' in str(m) for m in rep['matches']), f'{what}: the reason is not S1\'s ({rep["matches"]})')
    tool = edit(small_rec(), lambda r: r['turns'].insert(1, {'role': 'tool', 'content': [dict(UIMG, sha256='x')]}))
    need(c.kept(tool)[0], 'a tool turn with an allowlisted image item refused (the deny test below is void)')
    planted = [('a result image_id', img_rec([dict(IMG, image_id='start_seed_7')])),
               ('a result view', img_rec([dict(IMG, view='pool_mean')])),
               ('a result tier', img_rec([dict(IMG, tier='r3a_trn')])),
               ('a result image size', img_rec([dict(IMG, size=['identity_v21', 512])])),
               ("a tool turn's content image", edit(tool, lambda r: r['turns'][1]['content'][0].update(
                   sha256='rows_sha256')))]
    for what, rec in planted:
        out, rep = c.export([small_rec(), rec])
        need('refused' not in rep and len(out) == 1 and rep['deny_dropped'] == 1,
             f'{what}: not dropped as deny ({rep})')


def case_fields(c):
    """G22 with the R3a system pins, form 'code' and kind full or small: a failing record is dropped and counted."""
    clean = small_rec()
    bad = {'form xml': lambda r: r['task'].update(form='xml'), 'kind episode': lambda r: r['task'].update(kind='episode'),
           'kind missing': lambda r: r['task'].pop('kind'),
           'an unpinned system text': lambda r: r['task'].update(system={'file': SYSTEM_FILE, 'sha256': '3' * 64}),
           'R2\'s system file': lambda r: r['task'].update(system={'file': 'system_code.txt',
                                                                      'sha256': SYSTEM['sha256']}),
           'a task key off the allowlist': lambda r: r['task'].update(note='x'),
           'a system turn that is not the pinned text': lambda r: r['turns'].insert(0, {'role': 'system',
                                                                                        'content': 'Other text.'})}
    for what, fn in bad.items():
        out, rep = c.export([clean, edit(clean, fn)])
        need('refused' not in rep and len(out) == 1 and rep['field_dropped'] == 1,
             f'{what}: not dropped as a field problem ({rep})')
    good = edit(clean, lambda r: r['turns'].insert(0, {'role': 'system', 'content': SYSTEM_TEXT}))
    need(c.kept(good)[0], 'a system turn of the pinned text refused')


def case_undo(c):
    """Undo evidence: 'instructed' only; measured (with or without a kind), state and rule (by name) refused; a restore
    never passes; check_undos still runs (instructed evidence outside undo_replace, an undo without evidence)."""
    for what, rec in (('undo_replace', undo_rec()), ('undo_replace_keep', keep_rec()),
                      ('fix_traceback', traceback_rec())):
        need(c.kept(rec)[0], f'{what} refused')
    cases = [('measured, no kind', fault_rec(), 'accepts only'),
             ('measured by name', fault_rec([dict(FAULT_EV, kind='measured')]), 'accepts only'),
             ('state', fault_rec([dict(FAULT_EV, kind='state')]), 'full R3'),
             ('rule', fault_rec([dict(FAULT_EV, kind='rule')]), 'full R3'),
             ('an unknown kind', fault_rec([dict(FAULT_EV, kind='other')]), 'accepts only'),
             ('a restore with measured evidence', restore_rec(), 'accepts only'),
             ('a restore with instructed evidence', restore_rec([dict(INSTRUCTED, turn=2, instruction_turn=0)]), None),
             ('instructed outside undo_replace', undo_rec(family='face_delta', recovery=None), None),
             ('instructed on undo_replace_keep', undo_rec(recovery='undo_replace_keep'), None),
             ('an undo without evidence', undo_rec(evidence=()), None),
             ('evidence that is not a list', undo_rec(evidence=(), undo_evidence={'kind': 'instructed'}), None)]
    for what, rec, has in cases:
        out, rep = c.export([small_rec(), rec])
        need('refused' not in rep and len(out) == 1 and rep['undo_dropped'] == 1, f'{what}: not dropped ({rep})')
        if has:
            need(any(has in str(m) for m in rep['matches']), f'{what}: the reason does not say {has!r}')


def case_hdri(c):
    """G26: drawable() for every id. An id offered() accepts but the reserve holds is refused at turn -1, in the log
    and in task.env (R2's check_hdris accepts it); an id not offered, an unreadable id, a rule without drawable() and
    a drawable() that raises are refused; no reason names the id."""
    for where in ('start', 'log', 'env'):
        held = hdri_rec(StubRule.HELD, where)
        need(c.E.check_hdris(held) == (True, ''), f'{where}: the stub reserve id is not offered (the test is wrong)')
        out, rep = c.export([small_rec(), held])
        need('refused' not in rep and len(out) == 1 and rep['hdri_dropped'] == 1,
             f'{where}: a reserved HDRI was not dropped ({rep})')
        out, rep = c.export([small_rec(), hdri_rec(StubRule.NONE, where), hdri_rec(StubRule.RAISE, where),
                             hdri_rec(StubRule.LEAK, where)])
        need('refused' not in rep and len(out) == 1 and rep['hdri_dropped'] == 3,
             f'{where}: an HDRI not offered, one whose drawable() raises, or one refused with its id was not dropped '
             f'({rep})')
        need(not any(h in json.dumps(rep['matches']) for h in (StubRule.NONE, StubRule.RAISE, StubRule.LEAK)),
             f'{where}: a reason names the HDRI id (N1)')
    unread = edit(small_rec(), lambda r: r['server_calls'].insert(1, {'turn': -1, 'name': 'env.set_hdri',
                                                                      'args': {'hdri_id': 5}}))
    out, rep = c.export([small_rec(), unread])
    need(len(out) == 1 and rep['hdri_dropped'] == 1, f'an unreadable HDRI id was not dropped ({rep})')
    old = list(c.E._RULE)
    c.E._RULE[:] = [OfferOnlyRule]
    try:
        out, rep = c.export([small_rec(), hdri_rec(StubRule.DRAW, 'start')])
        need(len(out) == 1 and rep['hdri_dropped'] == 1, f'a rule without drawable() passed an HDRI ({rep})')
    finally:
        c.E._RULE[:] = old


def plant(rec, text, where='user'):
    rec = copy.deepcopy(rec)
    if where == 'user':
        rec['turns'][0]['content'] += ' ' + text
    elif where == 'thought':
        rec['turns'][1]['thought'] = text
    elif where == 'args':
        rec['turns'][1]['calls'][0]['args']['note'] = text
    elif where == 'result':
        rec['turns'][1]['calls'][0]['result']['text'] += ' ' + text
    return rec


def case_deny(c):
    """Q5: every R3A_DENY token, planted alone (in the user turn, a thought, a call's args), drops its record as deny;
    DENY still applies; the words beside them, and any token in a tool result (not scanned), pass. One file per group:
    each record is checked on its own."""
    planted = [plant(small_rec(), f'see {tok} here', where) for tok in R3A_DENY_TOKENS
               for where in ('user', 'thought', 'args')] + [plant(small_rec(), 'the oracle said so')]
    out, rep = c.export([small_rec()] + planted)
    need('refused' not in rep and len(out) == 1 and rep['deny_dropped'] == len(planted),
         f'{len(planted) + 1 - len(out)} of {len(planted)} planted records dropped ({rep["deny_dropped"]} as deny)')
    for tok in R3A_DENY_TOKENS:
        need(c.E.R3A_DENY.findall(f'see {tok} here'), f'R3A_DENY does not catch {tok!r} (S3)')
    for w in R3A_PASS_WORDS:
        need(not c.E.deny_tokens_r3a(f'see {w} here'), f'{w!r} is denied')
    need(hashlib.sha256(c.E.DENY.pattern.encode('utf-8')).hexdigest() == DENY_PATTERN_SHA256
         and c.E.DENY.flags == re.compile('', re.I).flags, "DENY is not main's (E7's baseline stays unchanged)")
    passing = [plant(small_rec(), f'see {w} here') for w in R3A_PASS_WORDS]
    passing.append(plant(small_rec(), 'start_seed identity_v21 r3a_trn', 'result'))
    out, rep = c.export(passing)
    need('refused' not in rep and len(out) == len(passing),
         f'words that must pass were dropped: {rep.get("matches") or rep.get("refused")}')


def case_r26(c):
    """Q6: R26R3a adds the R3a system text and the r3a library's docstrings; a plain R26 refuses every record; the
    sources must exist and the library must hold docstrings."""
    out, rep = c.export([small_rec(), small_rec()], r26=c.E.R26())
    need('refused' not in rep and out == [] and rep['r26_dropped'] == 2, f'a plain R26 passed records ({rep})')
    plain = c.E.R26()
    plain.r3a_system_sha256 = SYSTEM['sha256']                   # a plain R26 that names a pinned text: the class
    out, rep = c.export([small_rec(), small_rec()], r26=plain)     # check alone refuses it (S2's pin check passes)
    need('refused' not in rep and out == [] and rep['r26_dropped'] == 2
         and all('without the R3a sources' in str(m) for m in rep['matches']),
         f'a plain R26 carrying a pinned system sha passed records, or was refused for another reason ({rep})')
    for quote, src in ((QUOTE_SYSTEM, SYSTEM_FILE), (QUOTE_LIB, 'r3a library docstrings')):
        rec = plant(small_rec(), quote, 'thought')
        out, rep = c.export([small_rec(), rec])
        need(len(out) == 1 and rep['r26_dropped'] == 1, f'a thought quoting {src} passed ({rep})')
        need(any(src in str(m) for m in rep['matches']), f'the R26 hit does not name {src}')
    need(c.r26.r3a_added > 0, 'R26R3a added no n-gram')
    lib, st = c.r26.r3a_sources['library'], c.r26.r3a_sources['system_text']
    other_text = 'An unrelated system text for the R3a exporter test, which no pin names.'
    other = c.path('other_system.txt')
    with open(other, 'w', encoding='utf-8') as f:
        f.write(other_text)
    try:
        c.E.R26R3a(system_text=other, library=lib, pins=c.pinned)
        need(False, 'R26R3a built from a system text no SYSTEM_PINS_R3A pin names (S2)')
    except ValueError as e:
        need('SYSTEM_PINS_R3A' in str(e), f'R26R3a refused the unpinned text for another reason: {e}')
    own = c.E.R26R3a(system_text=st, library=lib)                    # pins None: the export's pins file
    need(own.r3a_system_sha256 == SYSTEM['sha256'], 'R26R3a(pins=None) did not read the pins file')
    with c.pins(path=c.path('no_pins_r26', 'r3a_pins.py')):
        try:
            c.E.R26R3a(system_text=st, library=lib)
            need(False, 'R26R3a built without pins that load (S2)')
        except ValueError as e:
            need('could not be loaded' in str(e), f'R26R3a without pins refused for another reason: {e}')
    rogue = c.E.R26R3a(system_text=other, library=lib,
                       pins=types.SimpleNamespace(SYSTEM_PINS_R3A={'other_system.txt': sha(other_text)}))
    out, rep = c.export([small_rec(), plant(small_rec(), QUOTE_SYSTEM, 'thought')], r26=rogue)
    need('refused' not in rep and out == [] and rep['r26_dropped'] == 2 and all('S2' in str(m) for m in rep['matches']),
         f'an R26R3a built from a text the export\'s pins do not pin passed records (S2): {rep}')
    bare = c.path('bare_lib')
    os.makedirs(bare)
    with open(os.path.join(bare, 'face.py'), 'w', encoding='utf-8') as f:
        f.write('def adjust_nose_bridge(delta_mm):\n    return delta_mm\n')
    for what, kw, exc in (('a missing system text', {'system_text': c.path('none.txt'), 'library': lib},
                           FileNotFoundError),
                          ('a system text that is a folder', {'system_text': bare, 'library': lib},
                           FileNotFoundError),
                          ('a missing library', {'system_text': st, 'library': c.path('nolib')}, FileNotFoundError),
                          ('a library without docstrings', {'system_text': st, 'library': bare}, ValueError)):
        try:
            c.E.R26R3a(pins=c.pinned, **kw)
        except exc as e:
            need(exc is not ValueError or 'docstrings' in str(e), f'{what}: refused for another reason: {e}')
            continue
        except Exception as e:                      # noqa: BLE001
            need(False, f'{what}: R26R3a raised {type(e).__name__}, not {exc.__name__}')
        need(False, f'{what}: R26R3a built')


def case_adults(c):
    """G14 in r3a: R3aAdults only (not R2's table, not an object that only looks like one); the people table's PASS
    rows; the keep-time check of the submitted character, which must return None; a check that raises refuses; the
    line sha must be 64 hex digits."""
    clean = small_rec()
    for what, adults in (('no adults', None), ('R2\'s AdultTable', c.people),
                         ('a look-alike', types.SimpleNamespace(people=c.people, submitted=c.check)),
                         ('no keep-time check', c.E.R3aAdults(c.people, None)),
                         ('a table with a wrong pin', c.E.R3aAdults(c.E.AdultTable(c.tablep, '0' * 64), c.check))):
        out, rep = c.export([clean, clean], adults=adults)
        need('refused' not in rep and out == [] and rep['adult_dropped'] == 2, f'{what}: records kept ({rep})')
    for what, rec in (('a FAIL row', edit(clean, lambda r: r['meta'].update(person_id='p-exp-2'))),
                      ('no row', edit(clean, lambda r: r['meta'].update(person_id='p-exp-9')))):
        out, rep = c.export([clean, rec])
        need(len(out) == 1 and rep['adult_dropped'] == 1, f'{what}: not dropped ({rep})')
    c.check.refuse.add('p-exp-1')
    out, rep = c.export([clean])
    c.check.refuse.clear()
    need(out == [] and rep['adult_dropped'] == 1, f'a refused keep-time check kept the record ({rep})')
    for what, fn in (('returns False', lambda s, r: False), ('returns an empty string', lambda s, r: ''),
                     ('raises', lambda s, r: 1 / 0)):
        out, rep = c.export([clean], adults=c.E.R3aAdults(c.people, fn))
        need(out == [] and rep['adult_dropped'] == 1, f'a keep-time check that {what} kept the record ({rep})')
    def editing(s, r):                              # a keep-time check that edits the record it is given (A3)
        r['provenance']['model'] = 'edited'
        r['task']['form'] = 'edited'
        r['turns'].append({'role': 'user', 'content': 'edited'})
    out, rep = c.export([clean], adults=c.E.R3aAdults(c.people, editing))
    need(len(out) == 1 and out[0] == c.E.training_view(small_rec())[0],
         'a keep-time check that edits its record changed the example (it must get a copy; A3)')
    yes = c.E.R3aAdults(c.people, lambda s, r: None)
    need(c.E.check_adults_r3a(clean, yes, '0' * 64) == (True, ''), 'check_adults_r3a refused a clean record')
    for bad in ('x', '0' * 63, None):
        need(c.E.check_adults_r3a(clean, yes, bad)[0] is False, f'check_adults_r3a took the line sha {bad!r}')


def case_jsonl(c):
    """The file: .jsonl only, one record object per line, each line ending in a newline, no blank line."""
    line = json.dumps(small_rec())
    for what, data, suffix in (('a .json file', json.dumps([small_rec()]), '.json'),
                               ('no final newline', line, '.jsonl'), ('a blank line', line + '\n\n' + line + '\n',
                                                                     '.jsonl'),
                               ('a list on a line', json.dumps([small_rec()]) + '\n', '.jsonl'),
                               ('an empty file', '', '.jsonl')):
        c.refused([], what, data=data, suffix=suffix)
    u2028 = edit(small_rec(), lambda r: r['turns'][0].update(content='Make the nose\u2028 1 mm wider.'))
    for what, data in (('a raw U+2028 in a line', json.dumps(u2028, ensure_ascii=False) + '\n'),
                       ('a carriage return before the newline', line + '\r\n')):
        rep = c.refused([], what, data=data)
    need(rep.get('pins_sha256') == c.pinned._export_sha256, 'a refusal after the pins load does not name them (N2)')
    old = c.E.records

    def reread(path):
        raise RuntimeError('records() read the file a second time (N5)')
    c.E.records = reread
    try:
        out, rep = c.export(clean_records()[:2])
    except Exception as e:                          # noqa: BLE001 - a second read is a failure, not a crash
        need(False, f'the r3a export read the file twice: {type(e).__name__}: {e}')
    finally:
        c.E.records = old
    need(len(out) == 2, f'the one-read export dropped clean records ({rep})')
    recs = [small_rec(), undo_rec()]

    def dumps(r):                                   # non-default separators (A8: the line's own bytes are hashed)
        return json.dumps(r, separators=(',', ':'), sort_keys=True)
    need(dumps(recs[0]) != json.dumps(recs[0]), 'the A8 lines equal json.dumps (the test is void)')
    out, rep = c.export(recs, dumps=dumps)
    need(len(out) == 2 and rep['line_sha256'] == [sha(dumps(r)) for r in recs]
         and [x[0] for x in c.check.calls[-2:]] == rep['line_sha256'],
         f'the line sha256 is not the raw line\'s for a line not written by json.dumps (A8): {rep}')


CASES = (case_clean_kept, case_modes, case_r2_records, case_pins, case_provenance, case_markers, case_dry, case_fields,
         case_items, case_undo, case_hdri, case_deny, case_r26, case_adults, case_jsonl)

# --- mutants: (id, what it breaks, old text, new text) on exporter.py ------------------------------------------------
MUTANTS = [
    ('mode_r3a_unrouted', 'export_file sends mode r3a nowhere (it is refused as unknown)',
     "        if mode == 'r3a':\n            return export_file_r3a(path, r26, run_log, adults, system_pins, dry)\n",
     ""),
    ('mode_unknown_as_r2', 'an unknown mode runs as R2',
     "        return [], {'refused': f'mode {str(mode)[:20]!r} is not one of {MODES} (fail closed)'}\n    if dry",
     "        pass\n    if dry"),
    ('exportable_mode_unchecked', 'exportable takes any mode',
     "    if mode not in MODES:\n        return False, f'mode", "    if False:\n        return False, f'mode"),
    ('exportable_r3a_as_r2', "exportable checks R2's provenance in r3a mode",
     "        why = provenance_problem(pv, r.get('task')) if mode == 'r2' else r3a_provenance_problem(pv, r3a)",
     "        why = provenance_problem(pv, r.get('task'))"),
    ('pins_problems_ignored', 'a REQUIRED pin that is None passes',
     "    if probs:\n        return None, f'r3a: {str(probs[0])[:160]}", "    if False:\n        return None, f'r3a: {str(probs[0])[:160]}"),
    ('pins_tag_unchecked', "the pins module's tag is not checked against 'test' and R2's",
     "    if not isinstance(tag, str) or tag in (TEST_TAG, LICENCE_TAG):", "    if not isinstance(tag, str):"),
    ('pins_model_unchecked', 'ORACLE_MODEL_R3A may be None or of any form',
     "    if not (isinstance(model, str) and ORACLE_MODEL.fullmatch(model)):", "    if False:"),
    ('pins_model_loose', 'ORACLE_MODEL_R3A is checked as a prefix, not the whole form',
     "ORACLE_MODEL = re.compile(r'oracle_r2:[0-9a-f]{8}')", "ORACLE_MODEL = re.compile(r'oracle_r2:.{7,8}')"),
    ('pins_unloadable_passes', 'the loader swallows its error: a pins file that cannot load gives no pins and no reason',
     "        return None, f'r3a: runner/r3a_pins.py could not be loaded or checked",
     "        return None, None and f'r3a: runner/r3a_pins.py could not be loaded or checked"),
    ('caller_pins_unchecked', "a caller's system pin table that differs is ignored",
     "    if system_pins is not None and system_pins != r3a.SYSTEM_PINS_R3A:", "    if False:"),
    ('prov_tag_unchecked', "the record's licence tag is not checked",
     "    if tag in (TEST_TAG, LICENCE_TAG) or tag != r3a.LICENCE_TAG_R3A:", "    if False:"),
    ('prov_model_pattern', 'the model is checked against the form, not the pinned string',
     "    if pv['model'] != r3a.ORACLE_MODEL_R3A:", "    if not ORACLE_MODEL.fullmatch(pv['model'].strip()):"),
    ('prov_world_any', 'any world passes in r3a', "    if pv.get('world') != WORLD_REAL:", "    if False:"),
    ('prov_allowlist_dropped', 'a provenance key off the allowlist passes in r3a',
     "    extra = sorted(str(k) for k in pv.keys() if k not in PROVENANCE_FIELDS)    # G22's allowlist",
     "    extra = []"),
    ('runlog_mode_unchecked', "the run log's row need not say mode r3a",
     "        if mode == 'r3a' and run.get('mode') != R3A_RUN:", "        if False:"),
    ('marker_run_unchecked', 'meta.run need not be r3a', "    if meta.get('run') != R3A_RUN:", "    if False:"),
    ('marker_library_top_unchecked', 'meta.library may be missing',
     "    if not _v21(meta.get('library')):", "    if False:"),
    ('marker_library_nested_unchecked', 'a nested library of another version passes',
     "    if not all(_v21(v) for v in _key_values(meta, 'library')):", "    if False:"),
    ('marker_library_loose', 'any identity_v library passes',
     "    return isinstance(v, str) and v == V21_LIBRARY",
     "    return isinstance(v, str) and v.startswith('identity_v')"),
    ('marker_writer_unchecked', 'meta.runner.writer_mode need not be r3a',
     "    if not (isinstance(runner, dict) and runner.get('writer_mode') == R3A_WRITER):",
     "    if not isinstance(runner, dict):"),
    ('marker_failure_dropped_only', 'a record without its markers is dropped, not the whole file refused',
     "        if prob is not None and prob['check'] not in R3A_COUNTER:", "        if False:"),
    ('fields_form_any', 'any form passes', "    if task.get('form') != R3A_FORM:", "    if False:"),
    ('fields_kind_any', 'any kind passes', "    if task.get('kind') not in R3A_TASK_KINDS:", "    if False:"),
    ('fields_unchecked', "G22's fields and the R3a system pins are not checked",
     "    ok, why = check_fields(rec, dict(r3a.SYSTEM_PINS_R3A))", "    ok, why = True, ''"),
    ('evidence_measured_ok', 'measured evidence passes in r3a (cut C undone)',
     "R3A_EVIDENCE_KINDS = ('instructed',)", "R3A_EVIDENCE_KINDS = ('instructed', 'measured')"),
    ('evidence_default_instructed', 'an entry without a kind counts as instructed',
     "        kind = e.get('kind', 'measured')", "        kind = e.get('kind', 'instructed')"),
    ('evidence_full_r3_unnamed', "state and rule are refused as unknown kinds, not by name",
     "        if kind in FULL_R3_EVIDENCE_KINDS:", "        if False:"),
    ('evidence_unchecked', 'the r3a evidence kinds are not checked',
     "    why = r3a_evidence_problem(rec)\n    if why is None:", "    why = None\n    if why is None:"),
    ('check_undos_skipped', "check_undos does not run in r3a",
     "        ok, why = check_undos(rec)\n        why = None if ok else why",
     "        ok, why = True, ''\n        why = None if ok else why"),
    ('hdri_offered_only', "r3a checks offered(), not drawable() (the reserve passes)",
     "            ok, why = draw(h, entries=entries)", "            ok, why = hdri_rule().offered(h, entries)"),
    ('hdri_unchecked', 'no HDRI check in r3a', "    ok, why = check_hdris_r3a(rec, hdri_entries)",
     "    ok, why = True, ''"),
    ('hdri_no_drawable_passes', 'a rule without drawable() passes every id',
     "    if not callable(draw):\n        return False,", "    if not callable(draw):\n        return True,"),
    ('hdri_raise_passes', 'a drawable() that raises passes the id',
     "            ok, why = False, f'drawable() raised", "            ok, why = True, f'drawable() raised"),
    ('hdri_unreadable_passes', 'an id that cannot be read passes in r3a',
     "    ids, bad, how = hdri_ids(rec)\n    if how != LOG_OK:\n        return False, how\n    if bad:\n"
     "        return False, f'{bad[0]}: an HDRI id that cannot be read ({how}; fail closed)'\n    if not ids:\n"
     "        return True, ''\n    draw", "    ids, bad, how = hdri_ids(rec)\n    if not ids:\n        return True, ''\n"
     "    draw"),
    ('deny_r3a_off', 'r3a scans with DENY alone', "    hits = deny_scan_r3a(view)", "    hits = deny_scan(view)"),
    ('deny_r3a_only', 'r3a scans with R3A_DENY alone (DENY dropped)',
     "    return DENY.findall(text) + R3A_DENY.findall(text)", "    return R3A_DENY.findall(text)"),
    ('deny_r3a_whole_tokens', "R3A_DENY's matches stop at '_' (x_start_seed passes)",
     "    r'(?<![A-Za-z0-9])'                          # bounded as DENY is",
     "    r'(?<![A-Za-z0-9_])'                          # bounded as DENY is"),
    ('deny_r3a_case', 'R3A_DENY is case-sensitive', "    r'(?![A-Za-z0-9])', re.I)", "    r'(?![A-Za-z0-9])')"),
    ('deny_no_library_name', 'library names are not denied',
     "    r'identity[-_. ]?v[0-9]+[A-Za-z0-9]*'", "    r'identity_v21'"),
    ('deny_no_start_seed', 'the start seed is not denied', "    r'|start[-_. ]?seed[A-Za-z0-9]*'",
     "    r'|start_seedz'"),
    ('deny_no_shas', 'start-row, setup and reference shas are not denied',
     "    r'|(?:rows|setup|refs)[-_. ]?sha(?:[0-9]+[A-Za-z0-9]*|sums?|s)?'", "    r'|(?:rows|setup|refs)[-_. ]?sha'"),
    ('deny_no_pool_mean', 'the pooled-mean face is not denied', "    r'|pool[-_. ]?mean[A-Za-z0-9]*'",
     "    r'|pool_mean'"),
    ('deny_no_blocks', "R3a's ledger blocks are not denied", "    r'|r3a[-_. ]?(?:trn|eval|test|dev)[A-Za-z0-9]*'",
     "    r'|r3a_trn'"),
    ('r26_any_class', 'a plain R26 is accepted in r3a', "    if not isinstance(r26, R26R3a):", "    if False:"),
    ('r26_skipped', 'R26 does not run in r3a',
     "    ok, hits = export_example(view, r26)\n    if not ok:\n        return no('r26'",
     "    ok, hits = True, []\n    if not ok:\n        return no('r26'"),
    ('r26_r3a_sources_unread', 'R26R3a adds nothing',
     "        extra = prose_ngrams([], texts=[(os.path.basename(system_text), data.decode('utf-8'))]\n"
     "                             + [('r3a library docstrings', t) for t in docs])", "        extra = {}"),
    ('r26_system_text_unread', 'R26R3a leaves out the R3a system text',
     "texts=[(os.path.basename(system_text), data.decode('utf-8'))]", "texts=[]"),
    ('r26_library_unread', "R26R3a leaves out the r3a library's docstrings",
     "\n                             + [('r3a library docstrings', t) for t in docs])", ")"),
    ('r26_system_missing_ok', 'R26R3a builds without the R3a system text',
     "        if not os.path.isfile(system_text):\n            raise", "        if False:\n            raise"),
    ('r26_library_missing_ok', 'R26R3a builds without the r3a library',
     "        if not os.path.isdir(library):\n            raise", "        if False:\n            raise"),
    ('r26_no_docstrings_ok', 'R26R3a builds from a library without docstrings',
     "        if not docs:\n            raise", "        if False:\n            raise"),
    ('adults_skipped', 'no G14 check in r3a', "        ok_a, why_a = check_adults_r3a(rec, adults, line_sha)",
     "        ok_a, why_a = True, ''"),
    ('adults_duck_typed', 'any object with the two parts is taken as R3aAdults',
     "    if not isinstance(adults, R3aAdults):", "    if not hasattr(adults, 'submitted'):"),
    ('adults_people_skipped', "the people table's rows are not checked",
     "    ok, why = check_adults(rec, adults.people)", "    ok, why = True, ''"),
    ('adults_submitted_skipped', 'the keep-time check is not called',
     "        why = adults.submitted(line_sha256, json.loads(json.dumps(rec)))", "        why = None"),
    ('adults_submitted_truthy', 'a keep-time check that returns a falsy value passes',
     "    if why is not None:\n        return False, f'r3a: the submitted", "    if why:\n        return False, "
     "f'r3a: the submitted"),
    ('adults_raise_passes', 'a keep-time check that raises passes',
     "        return False, f'r3a: the keep-time check raised", "        return True, f'r3a: the keep-time check raised"),
    ('adults_no_check_passes', 'a missing keep-time check passes',
     "    if not callable(adults.submitted):\n        return False", "    if not callable(adults.submitted):\n"
     "        return True"),
    ('adults_line_sha_unchecked', 'a line sha that is not 64 hex digits is passed on',
     "    if not (isinstance(line_sha256, str) and SHA256.fullmatch(line_sha256)):", "    if False:"),
    ('line_sha_with_newline', "the line sha includes the newline (not keep_time's record_sha256)",
     "        line_sha = hashlib.sha256(b).hexdigest()", "        line_sha = hashlib.sha256(b + b'\\n').hexdigest()"),
    # --- the fix round of 17 Nov (patch 1 review: S1-S4, N1-N9; A1-A5 and A8 are the review's surviving mutants)
    ('a1_markers_deep_ok', 'A1: a marker nested past MAX_DEPTH is not read (no longer fails)',
     "    if depth > MAX_DEPTH:\n        return [None]", "    if depth > MAX_DEPTH:\n        return []"),
    ('a2_library_prefix', 'A2: the library is matched as a prefix (identity_v21_s075, identity_v210 pass)',
     "    return isinstance(v, str) and v == V21_LIBRARY",
     "    return isinstance(v, str) and v.startswith(V21_LIBRARY)"),
    ('a3_adults_live_record', 'A3: the keep-time check gets the live record, not a copy',
     "        why = adults.submitted(line_sha256, json.loads(json.dumps(rec)))",
     "        why = adults.submitted(line_sha256, rec)"),
    ('a4_deny_r3a_trailing_underscore', "A4: R3A_DENY's trailing bound excludes '_' (start_seed_value passes)",
     "    r'(?![A-Za-z0-9])', re.I)", "    r'(?![A-Za-z0-9_])', re.I)"),
    ('a5_pins_model_prefix', 'A5: the model pin is matched at its start only (a tail passes)',
     "    if not (isinstance(model, str) and ORACLE_MODEL.fullmatch(model)):",
     "    if not (isinstance(model, str) and ORACLE_MODEL.match(model)):"),
    ('a8_line_sha_redumped', 'A8: the line sha is taken over json.dumps(rec), not the line',
     "        line_sha = hashlib.sha256(b).hexdigest()",
     "        line_sha = hashlib.sha256(json.dumps(rec).encode('utf-8')).hexdigest()"),
    ('s1_items_unchecked', 'S1: nothing below content or result images is checked',
     "    why = why or r3a_item_problem(view)", "    why = why or None"),
    ('s1_content_any_keys', 'S1: a content item may hold any key',
     "all(k in R3A_CONTENT_ITEM_KEYS for k in it)", "True"),
    ('s1_content_non_object_ok', 'S1: a content item that is not an object passes',
     "                if not (isinstance(it, dict) and all(k in R3A_CONTENT_ITEM_KEYS for k in it)):",
     "                if isinstance(it, dict) and not all(k in R3A_CONTENT_ITEM_KEYS for k in it):"),
    ('s1_content_keys_wide', 'S1: person is a content item key',
     "R3A_CONTENT_ITEM_KEYS = ('type', 'text', 'size', 'sha256')",
     "R3A_CONTENT_ITEM_KEYS = ('type', 'text', 'size', 'sha256', 'person')"),
    ('s1_content_object_ok', 'S1: a content that is an object passes',
     "        elif c is not None and not isinstance(c, str):", "        elif False:"),
    ('s1_image_any_keys', 'S1: a result image may hold any key', "all(k in R3A_IMAGE_KEYS for k in im)", "True"),
    ('s1_image_keys_wide', 'S1: path is a result image key',
     "R3A_IMAGE_KEYS = ('image_id', 'size', 'sha256', 'view', 'tier')",
     "R3A_IMAGE_KEYS = ('image_id', 'size', 'sha256', 'view', 'tier', 'path')"),
    ('s1_deny_images_unscanned', 'S1: image items are not deny-scanned',
     "    for where, it in r3a_image_items(view):\n        scan_item(where, it)\n",
     "    for where, it in []:\n        scan_item(where, it)\n"),
    ('s1_deny_content_images_unscanned', "S1: content image items are not deny-scanned (a tool turn's stays unread)",
     "            if not (isinstance(it, dict) and it.get('type') == 'text'):\n"
     "                out.append((f'turn {i} content item', it))",
     "            if False:\n                out.append((f'turn {i} content item', it))"),
    ('s1_deny_result_images_unscanned', 'S1: result images are not deny-scanned',
     "                out.append((f'turn {i} result image', im))", "                pass"),
    ('s1_deny_image_values_unscanned', "S1: an image item's values are not deny-scanned (its keys only)",
     "                scan_item(where, v, depth + 1)\n        elif isinstance(o, list):\n            for v in o:\n"
     "                scan_item(where, v, depth + 1)\n        elif isinstance(o, str):\n"
     "            hits.extend((where, tok) for tok in deny_tokens_r3a(o))",
     "                pass\n        elif isinstance(o, list):\n            for v in o:\n"
     "                scan_item(where, v, depth + 1)\n        elif isinstance(o, str):\n"
     "            hits.extend((where, tok) for tok in deny_tokens_r3a(o))"),
    ('s2_r26_unpinned_text_ok', 'S2: R26R3a builds from a system text no pin names',
     "        if not (isinstance(pinned, dict) and sys_sha in pinned.values()):\n            raise",
     "        if False:\n            raise"),
    ('s2_r26_pins_unloaded_ok', 'S2: R26R3a goes on when the pins do not load',
     "            if why:\n                raise ValueError(f'r3a: R26R3a checks",
     "            if False:\n                raise ValueError(f'r3a: R26R3a checks"),
    ('s2_r26_record_unbound', "S2: an R26R3a whose text the export's pins do not pin is used",
     "    if getattr(r26, 'r3a_system_sha256', None) not in r3a.SYSTEM_PINS_R3A.values():", "    if False:"),
    ('s2_report_no_sources', 'S2: the report leaves out r3a_sources',
     "r3a_sources=dict(src) if isinstance(src, dict) else None)", "r3a_sources=None)"),
    ('s3_sep_library', 'S3: identity-v21 passes', "    r'identity[-_. ]?v[0-9]+[A-Za-z0-9]*'",
     "    r'identity_v[0-9]+[A-Za-z0-9]*'"),
    ('s3_sep_start_seed', 'S3: start-seed and startSeed pass', "    r'|start[-_. ]?seed[A-Za-z0-9]*'",
     "    r'|start_seed[A-Za-z0-9]*'"),
    ('s3_tail_start_seed', 'S3: start_seed0 passes', "    r'|start[-_. ]?seed[A-Za-z0-9]*'",
     "    r'|start[-_. ]?seeds?'"),
    ('s3_sep_shas', 'S3: rows-sha256 passes', "(?:rows|setup|refs)[-_. ]?sha(", "(?:rows|setup|refs)_sha("),
    ('s3_tail_shas', 'S3: rows_sha256hex and refs_sha1sum pass', "sha(?:[0-9]+[A-Za-z0-9]*|sums?|s)?'",
     "sha(?:sum|s|[0-9]+)?'"),
    ('s3_shas_any_tail', 'S3: refs_shape is denied', "sha(?:[0-9]+[A-Za-z0-9]*|sums?|s)?'", "sha[A-Za-z0-9]*'"),
    ('s3_sep_pool_mean', 'S3: pool-mean passes', "    r'|pool[-_. ]?mean[A-Za-z0-9]*'",
     "    r'|pool_?mean[A-Za-z0-9]*'"),
    ('s3_sep_blocks', 'S3: r3a-trn passes', "    r'|r3a[-_. ]?(?:trn", "    r'|r3a_(?:trn"),
    ('s3_tail_blocks', 'S3: r3a_trn1 and r3a_trns pass', "(?:trn|eval|test|dev)[A-Za-z0-9]*'",
     "(?:trn|eval|test|dev)'"),
    ('n1_hdri_reason_names_why', "N1: the reason quotes drawable()'s text (which may name the id)",
     "            return False, f'{where}: an HDRI that is not drawable (G26, S63)'",
     "            return False, f'{where}: an HDRI that is not drawable ({str(why)[:80]}; G26, S63)'"),
    ('n2_report_no_pins_file', 'N2: the report does not name the pins file',
     "'pins_file': r3a._export_path,", "'pins_file': None,"),
    ('n2_pins_sha_other', 'N2: the reported pins sha is not the bytes run',
     "mod._export_path, mod._export_sha256 = real, hashlib.sha256(data).hexdigest()",
     "mod._export_path, mod._export_sha256 = real, hashlib.sha256(data + b'\\n').hexdigest()"),
    ('n2_pins_path_unresolved', 'N2: the pins path is not resolved (a link is named, not its file)',
     "        real = os.path.realpath(R3A_PINS_FILE)\n", "        real = R3A_PINS_FILE\n"),
    ('n2_pins_any_suffix', 'a pins file that is not .py is run',
     "        if not real.endswith('.py'):\n            raise ValueError",
     "        if False:\n            raise ValueError"),
    ('n2_refusal_without_pins', 'N2: a refusal after the pins load does not name them',
     "        return [], dict(head, refused=why)", "        return [], {'refused': why, 'mode': 'r3a'}"),
    ('n3_run_nested_unchecked', 'N3: a nested run r2 passes in r3a',
     "    if not all(v == R3A_RUN for v in _key_values(meta, 'run')):", "    if False:"),
    ('n4_markers_skip_dry', 'N4: the dry markers are not checked', "    return r3a_dry_problem(rec, dry)\n",
     "    return None\n"),
    ('n4_dry_flag_ok', 'N4: a production export takes meta.runner.dry_run',
     "        if any(v is not False for v in flags):", "        if False:"),
    ('n4_dry_flag_truthy', 'N4: only a dry_run of True is refused (None, 1 pass)',
     "        if any(v is not False for v in flags):", "        if any(v is True for v in flags):"),
    ('n4_dry_runid_ok', "N4: a production export takes an r3a-dry- run id",
     "        if R3A_DRY_FORM.search(rid):", "        if False:"),
    ('n4_dry_runid_prefix_only', 'N4: only the exact r3a-dry- prefix is refused (R3A-DRY-, r3a_dry_ pass)',
     "        if R3A_DRY_FORM.search(rid):", "        if rid.startswith(R3A_DRY_PREFIX):"),
    ('n4_dry_export_any', 'N4: the dry export takes any record',
     "    if not (isinstance(runner, dict) and runner.get('dry_run') is True and all(v is True for v in flags)\n"
     "            and rid.startswith(R3A_DRY_PREFIX)):", "    if False:"),
    ('n4_dry_export_runid_unchecked', "N4: the dry export takes a production run id",
     "            and rid.startswith(R3A_DRY_PREFIX)):", "            and True):"),
    ('n4_dry_export_other_flags', "N4: the dry export reads meta.runner.dry_run only",
     "runner.get('dry_run') is True and all(v is True for v in flags)", "runner.get('dry_run') is True"),
    ('n4_dry_unrouted', 'N4: export_file_r3a checks every record as production',
     "        view, dropped, prob = r3a_record_problem(rec, r26, r3a, dry=dry)",
     "        view, dropped, prob = r3a_record_problem(rec, r26, r3a)"),
    ('n4_dry_truthy', 'N4: any truthy dry is the dry export', "    dry = dry is True\n", "    dry = bool(dry)\n"),
    ('n4_r2_dry_ok', 'N4: R2 mode takes a dry flag',
     "    if dry is not False:\n        return [], {'refused': 'R2 mode takes no dry flag",
     "    if False:\n        return [], {'refused': 'R2 mode takes no dry flag"),
    ('n5_reread', 'N5: exportable reads the file again', "recs=[r for _, r in lines])", "recs=None)"),
    ('n5_other_breaks_ok', 'N5: a line another reader would split is taken',
     "        if OTHER_BREAKS.search(text) or not isinstance(r, dict):", "        if not isinstance(r, dict):"),
]


def load_variant(src, name):
    """exporter.py's text (mutated or not) executed as a fresh module whose __file__ is the real exporter.py (its
    read-only sources resolve in the tree under test). No file is written. Its HDRI rule is StubRule."""
    mod = types.ModuleType(name)
    mod.__file__ = EXPORTER
    exec(compile(src, EXPORTER, 'exec'), mod.__dict__)
    mod._RULE[:] = [StubRule]
    return mod


def r26_sources(d):
    """The R3a system text and an r3a library with one docstring, in d."""
    lib = os.path.join(d, 'chargen_r3a')
    os.makedirs(lib)
    with open(os.path.join(d, SYSTEM_FILE), 'w', encoding='utf-8') as f:
        f.write(SYSTEM_TEXT)
    with open(os.path.join(lib, 'face.py'), 'w', encoding='utf-8') as f:
        f.write(f'def adjust_nose_bridge(delta_mm):\n    """{LIB_DOC}"""\n')
    return os.path.join(d, SYSTEM_FILE), lib


def run_cases(mod, d, first=False):
    """Every case against one module, each in its own folder of d: {case name: [exception type, text]} for the cases
    that failed (empty: all pass). first: stop at the first case that fails with an AssertionError (a kill)."""
    src_dir = os.path.join(d, 'r26src')
    need(under(src_dir, d), src_dir)
    st, lib = r26_sources(src_dir)
    try:
        r26 = mod.R26R3a(system_text=st, library=lib, pins=STANDIN_PINS)
    except Exception as e:                           # noqa: BLE001 - every case then fails
        return {'R26R3a': [type(e).__name__, str(e)[:300]]}
    failed = {}
    for i, case in enumerate(CASES):
        sub = os.path.realpath(os.path.join(d, f'{i:02d}_{case.__name__}'))
        need(under(sub, d), sub)
        os.makedirs(sub)
        old_log = os.environ.get(RUN_LOG_ENV)
        os.environ[RUN_LOG_ENV] = os.path.join(sub, 'runs.jsonl')
        try:
            case(Ctx(mod, sub, r26))
        except Exception as e:                       # recorded with its type: only an AssertionError kills a mutant
            failed[case.__name__] = [type(e).__name__, str(e)[:300]]
            if first and isinstance(e, AssertionError):
                break
        finally:
            if old_log is None:
                os.environ.pop(RUN_LOG_ENV, None)
            else:
                os.environ[RUN_LOG_ENV] = old_log
    return failed


def child_main(argv):
    """--mutant ID --dir D --out OUT [--first 1]: run the cases against exporter.py with mutant ID applied ('none':
    unmutated) in D, and write {case: [type, text]} to OUT; --first 1 stops at the first kill. D and OUT must lie under
    --root."""
    a = dict(zip(argv[0::2], argv[1::2]))
    root = os.path.realpath(a['--root'])
    d, out = os.path.realpath(a['--dir']), os.path.realpath(a['--out'])
    need(under(d, root) and under(out, root) and d != root, 'the child\'s paths are outside its root')
    src = open(EXPORTER, encoding='utf-8').read()
    mid = a['--mutant']
    if mid != 'none':
        m = [x for x in MUTANTS if x[0] == mid]
        need(len(m) == 1 and src.count(m[0][2]) == 1, f'mutant {mid} does not apply exactly once')
        src = src.replace(m[0][2], m[0][3], 1)
    os.makedirs(d)
    failed = run_cases(load_variant(src, 'exporter_r3a_' + mid), d, first=a.get('--first') == '1')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(failed, f)


def run_child(mid, root, first=False):
    d, out = os.path.join(root, mid), os.path.join(root, mid + '.json')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    p = subprocess.run([sys.executable, '-I', '-B', os.path.abspath(__file__), '--mutant', mid, '--root', root,
                        '--dir', d, '--out', out, '--first', '1' if first else '0'], env=env, capture_output=True, text=True, timeout=600)
    if p.returncode != 0 or not os.path.isfile(out):
        return None, p.stderr[-2000:]
    with open(out, encoding='utf-8') as f:
        return json.load(f), ''


class TempDirCase(unittest.TestCase):
    """setUp makes the test's own temp dir, points CHARGEN_RUN_LOG and the exporter's R3A_PINS_FILE into it and the
    HDRI rule at the stub, and asserts every path lies under it; tearDown restores them and deletes the dir."""

    def setUp(self):
        self.d = os.path.realpath(tempfile.mkdtemp(prefix='cgexp-r3a-', dir=TMP_ROOT))
        self._env = os.environ.get(RUN_LOG_ENV)
        os.environ[RUN_LOG_ENV] = os.path.join(self.d, 'runs.jsonl')
        self._rule, self._pins = list(E._RULE), E.R3A_PINS_FILE
        E._RULE[:] = [StubRule]
        E.R3A_PINS_FILE = os.path.join(self.d, 'unset', 'r3a_pins.py')
        for p in (self.d, os.environ[RUN_LOG_ENV], E.R3A_PINS_FILE):
            self.assertTrue(under(p, self.d), p)

    def tearDown(self):
        E._RULE[:] = self._rule
        E.R3A_PINS_FILE = self._pins
        if self._env is None:
            os.environ.pop(RUN_LOG_ENV, None)
        else:
            os.environ[RUN_LOG_ENV] = self._env
        shutil.rmtree(self.d, ignore_errors=True)

    def ctx(self, name):
        sub = os.path.realpath(os.path.join(self.d, name))
        self.assertTrue(under(sub, self.d), sub)
        os.makedirs(sub)
        st, lib = r26_sources(os.path.join(sub, 'r26src'))
        c = Ctx(E, sub, E.R26R3a(system_text=st, library=lib, pins=STANDIN_PINS))
        for p in (c.logp, c.tablep, E.R3A_PINS_FILE, st, lib):
            self.assertTrue(under(p, self.d), p)
        return c


def _load_live():
    spec = importlib.util.spec_from_file_location('exporter_r3a_live', EXPORTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = _load_live() if __name__ != '__main__' or '--mutant' not in sys.argv else None


class R3aChecks(TempDirCase):
    """Each case against the live exporter."""


for _case in CASES:
    def _t(self, case=_case):
        case(self.ctx('c'))
    _t.__doc__ = _case.__doc__
    setattr(R3aChecks, 'test_' + _case.__name__[5:], _t)
del _case


class LiveTree(TempDirCase):
    """The tree as it is: the pins file is runner/r3a_pins.py (unpinned until PREREG_R3a, so r3a refuses everything);
    R26R3a's default sources (R2g-a's system_r3a_code.txt and proto/chargen_r3a) exist or refuse to build; and the deny
    condition of ruling 5: R3A_DENY over the R3a system text and the r3a library's docstrings, when they exist."""

    def test_default_pins_file(self):
        self.assertEqual(os.path.realpath(self._pins), os.path.realpath(PINS_SRC))
        E.R3A_PINS_FILE = self._pins
        src = open(PINS_SRC, encoding='utf-8').read()
        if any(f'\n{k} = None\n' in src for k in ('PREREG_R3A_SHA256', 'LICENCE_TAG_R3A', 'SYSTEM_PINS_R3A',
                                                  'ORACLE_MODEL_R3A')):
            mod, why = E.r3a_pins()
            self.assertIsNone(mod)
            self.assertIn('not pinned', why)

    def test_default_r26_sources(self):
        """R2g-a's sources build R26R3a when a pin names the system text, and never without pins that load (S2)."""
        if os.path.isfile(E.R3A_SYSTEM_TEXT) and os.path.isdir(E.R3A_LIBRARY):
            text_sha = hashlib.sha256(open(E.R3A_SYSTEM_TEXT, 'rb').read()).hexdigest()
            pinned = types.SimpleNamespace(SYSTEM_PINS_R3A={os.path.basename(E.R3A_SYSTEM_TEXT): text_sha})
            self.assertGreater(E.R26R3a(pins=pinned).r3a_added, 0)
            with self.assertRaises(ValueError):
                E.R26R3a()                           # setUp's pins file is not there: fail closed
        else:
            with self.assertRaises(FileNotFoundError):
                E.R26R3a(pins=STANDIN_PINS)

    def test_deny_condition_on_model_visible_text(self):
        """Ruling 5: report any hit to the coordinator; never weaken R3A_DENY here."""
        texts = []
        if os.path.isfile(E.R3A_SYSTEM_TEXT):
            texts.append(('system_r3a_code.txt', open(E.R3A_SYSTEM_TEXT, encoding='utf-8').read()))
        if os.path.isdir(E.R3A_LIBRARY):
            texts += [('chargen_r3a docstrings', t) for t in E.docstring_texts(E.R3A_LIBRARY)]
        if not texts:
            self.skipTest(f'needs the model-visible text: neither {E.R3A_SYSTEM_TEXT} nor {E.R3A_LIBRARY} is here')
        hits = sorted({(src, m) for src, t in texts for m in E.R3A_DENY.findall(t)})
        self.assertEqual(hits, [], 'R3A_DENY hits model-visible R3a text: report them to the coordinator')


class RealHdriRule(TempDirCase):
    """G26 with the real serverlib/hdri_rule.py: one drawable id and one reserved id that offered() accepts, drawn from
    the H3 registration and the catalogue at run time (never printed): R2's check_hdris accepts both; r3a keeps the
    first and drops the second. The records hold real catalogue ids, so this test's folder is on D: only (addendum
    1: d_only_dir; it skips without D:, and tearDown deletes it)."""

    def setUp(self):
        super().setUp()
        d = d_only_dir('cgexp-r3a-real-')
        if d is None:
            self.skipTest(f'needs a folder on the data drive for real catalogue ids: {D_MOUNT} must be a mount of its '
                          f'own and ${REAL_TMP_ENV} (or $CHARGEN_TEST_TMP) a folder under it')
        shutil.rmtree(self.d, ignore_errors=True)            # the synthetic folder is not used here
        self.d = d
        os.environ[RUN_LOG_ENV] = os.path.join(self.d, 'runs.jsonl')
        E.R3A_PINS_FILE = os.path.join(self.d, 'unset', 'r3a_pins.py')
        for p in (self.d, os.environ[RUN_LOG_ENV], E.R3A_PINS_FILE):
            self.assertTrue(under(p, self.d) and p.startswith(D_MOUNT + os.sep), p)
        self.assertEqual(os.stat(self.d).st_dev, os.stat(D_MOUNT).st_dev)

    def test_reserve_refused_drawable_kept(self):
        E._RULE[:] = []
        rule = E.hdri_rule()
        if rule is None or not hasattr(rule, 'drawable_ids'):
            self.skipTest('serverlib/hdri_rule.py has no drawable_ids()')
        ids = sorted(rule.drawable_ids())
        st = rule._h3()[0]
        held = sorted(h for h in (st or {}).get('held', ()) if rule.offered(h)[0])
        if not ids or not held:
            self.skipTest('no catalogue, or no reserved id that is offered, on this machine')
        c = self.ctx('c')
        good, bad = hdri_rec(ids[0], 'start'), hdri_rec(held[0], 'start')
        self.assertTrue(E.check_hdris(good)[0] and E.check_hdris(bad)[0], 'R2\'s check_hdris refused one of the two')
        out, rep = c.export([good, bad])
        self.assertTrue('refused' not in rep and len(out) == 1 and rep['hdri_dropped'] == 1,
                        'r3a did not keep the drawable id and drop the reserved one')
        self.assertNotIn(held[0], json.dumps(rep['matches']), 'a reason names the reserved id')


class Mutants(TempDirCase):
    """Every mutant applies exactly once and is killed by an AssertionError in some case, each in a fresh process; the
    unmutated copy passes every case in a fresh process too."""

    def test_unmutated_copy_passes_every_case(self):
        failed, err = run_child('none', self.d)
        self.assertIsNotNone(failed, err)
        self.assertEqual(failed, {})

    def test_every_mutant_is_killed_by_an_assertion(self):
        src = open(EXPORTER, encoding='utf-8').read()
        stale = [m[0] for m in MUTANTS if src.count(m[2]) != 1]
        self.assertEqual(stale, [], 'mutant texts that do not occur exactly once in exporter.py')
        self.assertEqual(len({m[0] for m in MUTANTS}), len(MUTANTS))
        rows, survivors = {}, []
        verbose = os.environ.get('CHARGEN_MUTANT_VERBOSE') == '1'
        only = [x for x in os.environ.get('CHARGEN_MUTANT_ONLY', '').split(',') if x]   # a shard (slot holds)
        self.assertEqual(sorted(set(only) - {m[0] for m in MUTANTS}), [], 'unknown ids in CHARGEN_MUTANT_ONLY')
        run = [m for m in MUTANTS if not only or m[0] in only]
        for mid, what, old, new in run:
            failed, err = run_child(mid, self.d, first=not verbose)
            self.assertIsNotNone(failed, f'{mid}: the child failed: {err}')
            kills = sorted(k for k, (t, _) in failed.items() if t == 'AssertionError')
            rows[mid] = {'killed_by': kills, 'crashed': sorted(k for k, (t, _) in failed.items()
                                                               if t != 'AssertionError')}
            if not kills:
                survivors.append(mid)
        table = {'mutants': len(run), 'of': len(MUTANTS), 'killed': len(run) - len(survivors), 'every_case': verbose,
                 'only': only or None, 'rows': rows}
        if verbose:
            print(json.dumps(table, indent=1), file=sys.stderr)
        if os.environ.get('CHARGEN_MUTANT_KILLS'):              # the kill table as a file (a delivery's evidence)
            with open(os.environ['CHARGEN_MUTANT_KILLS'], 'w', encoding='utf-8') as f:
                json.dump(table, f, indent=1)
        self.assertEqual(survivors, [], 'mutants no case caught with an AssertionError')


if __name__ == '__main__':
    if '--mutant' in sys.argv:
        child_main(sys.argv[1:])
    else:
        E = _load_live()
        unittest.main()
