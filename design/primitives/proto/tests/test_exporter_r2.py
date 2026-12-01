"""R2 plan v2, package TS2: the training exporter's R2 checks (dataengine/exporter.py) and their mutants.

  G22  field allowlists. task: form, kind, family, recovery, system {file, sha256}, env {class, hdri_id}; provenance:
       model, run_id, seed, world, licence_tag. Any other key, at any level, refuses the record, and task values are
       names, not free text. The scoped deny-scan reads the task's keys and values (its system aside), user and
       assistant text (assistant_context turns too), thoughts and call names and args (keys and values), inside
       identifiers too; it does not read tool results, the sha-pinned system text or provenance. One token per
       alternative of the deny list is planted (DENY_TOKENS; round 1).
       System pins (round 1): task.system must equal a pin of the caller's table (export_file(...,
       system_pins={file: sha256}), the C18-frozen inputs), never the record's own declaration; a 'system' turn may
       stand only at index 0 and must hash to that pin; None, an empty table or a malformed one refuses every record.
  G23  provenance.licence_tag == 'DiffLocks NC research' (SPEC D12), else the record is refused.
  G29  provenance.world == 'real', and the run log names the same world (C7: the Sim2 list is empty).
  G4a  'instructed' undo evidence (SPEC S59 v3.4, Y-11; BUILD_PLAN M4 v2.2): accepted only for recovery/undo_replace
       (the family and the recovery both), in the first assistant turn after the instruction (instruction_turn >= 0),
       with one doc.undo and no doc.restore; forged entries drop the record. C4 (round 1): a doc.restore counts
       as an undo, so its turn needs measured evidence (the 3-sd rule).
  G14  check_adults refuses a record whose target has no PASS row, or any row that is not exactly 'PASS' (a FAIL
       before a PASS, a lower-case 'pass'), in the sha-pinned table passed in.

Acceptance (a) runs on E7's 1,000 code views (wp2/sft/train_code_1000.jsonl, read-only, sha256 pinned below): each
test copies the file into its own temp dir first, adds the tag and world, and needs 0 refusals; it is skipped where the
file is absent. The views' system pin is E7's own system text (system_code.txt beside them, copied and sha-checked
against E7_SYSTEM_PINS, E7's sft_manifest.json system_sha256), not the views' declaration. The mutants (class Mutants)
are literal text replacements in an in-memory copy of exporter.py (no file is written), each executed as its own
module and run against every case; each must fail at least one case, and every replacement must apply exactly once.
They include the round-1 reviewer's 13 survivors and the 5 it saw killed. They live here because
proto/tests/mutate.py belongs to proto-gates.

Every file a test writes goes into its own temp dir (under CHARGEN_TEST_TMP when that is set). setUp points the
exporter's path globals into it (the CHARGEN_RUN_LOG run log; the HDRI rule is a stub, so no catalogue is read) and
asserts that every path lies under it. CHARGEN_MUTANT_VERBOSE=1 runs every case on every mutant and prints the kill
table; without it, a mutant's run stops at its first failing case (one kills it).
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

from common import HERE

_D = os.path.join(HERE, 'dataengine')
while _D in sys.path:
    sys.path.remove(_D)
sys.path.insert(0, _D)
import exporter as E  # noqa: E402

EXPORTER = os.path.join(HERE, 'dataengine', 'exporter.py')
TMP_ROOT = os.environ.get('CHARGEN_TEST_TMP') or None
E7_VIEWS = os.environ.get('CHARGEN_E7_VIEWS') or '/data/chargen_data/agent_tmp/wp2/sft/train_code_1000.jsonl'
E7_VIEWS_SHA256 = '4032c9d8c7ac56223c3c59309cf3947ae66e09b04840f12f94fab7361d36ba8a'   # E7's record
E7_MUTANT_STRIDE = 20                    # the mutant runs read every 20th E7 view (TestE7Views reads all 1,000)
E7_SYSTEM = os.path.join(os.path.dirname(E7_VIEWS), 'system_code.txt')      # E7's code-form system text (read-only)
E7_SYSTEM_PINS = {'system_code.txt': '3c5208758501855bde379067b567e74fff00f10e6ea1294d576cacf767bb945c'}  # sft_manifest
TAG = 'DiffLocks NC research'            # the acceptance's literal, not E.LICENCE_TAG: a changed constant fails
SYSTEM_TEXT = 'You build one photoreal head with the chargen library (a stand-in for the pinned system text).'
SYSTEM = {'file': 'system_code.txt', 'sha256': hashlib.sha256(SYSTEM_TEXT.encode('utf-8')).hexdigest()}
SYSTEM_XML_TEXT = 'You build one photoreal head with the chargen tools (a stand-in for the pinned XML system text).'
SYSTEM_XML = {'file': 'system_xml.txt', 'sha256': hashlib.sha256(SYSTEM_XML_TEXT.encode('utf-8')).hexdigest()}
SYSTEM_PINS = {SYSTEM['file']: SYSTEM['sha256'], SYSTEM_XML['file']: SYSTEM_XML['sha256']}   # the caller's
PROV = {'model': 'r2-scripted-solver', 'run_id': 'r2-test-0001', 'seed': 20261114, 'world': 'real',
        'licence_tag': TAG}
ADULT_ROWS = [{'person_id': 'trn000001', 'verdict': 'PASS', 'shot': 's1'},
              {'person_id': 'trn000001', 'verdict': 'PASS', 'shot': 's4'},
              {'person_id': 'trn000002', 'verdict': 'FAIL', 'shot': 's1'},
              {'person_id': 'trn000003', 'verdict': 'PASS', 'shot': 's1'},
              {'person_id': 'trn000003', 'verdict': 'FAIL', 'shot': 's4'},
              {'person_id': 'trn000005', 'verdict': 'FAIL', 'shot': 's1'},     # FAIL then PASS (round 1)
              {'person_id': 'trn000005', 'verdict': 'PASS', 'shot': 's4'},
              {'person_id': 'trn000006', 'verdict': 'pass', 'shot': 's1'},     # lower case is not PASS
              {'person_id': 'trn000007', 'verdict': 'PASS ', 'shot': 's1'}]    # nor is a trailing space
LEAK = 'Person trn000042 (L2_0865), target_seed 1234; oracle fit_gain 2.5 mm; held_out pair; truth: nose +1.8 mm.'
# One token per alternative of exporter.DENY (round 1): every prefix of the grouped alternatives, the plural and
# suffix forms, and both held-out spellings. Each is planted alone in a user turn and must be refused.
DENY_TOKENS = (
    'dev123', 'trn123', 'gen123', 'L0_001', 'L2_0865', 'L9_123',
    'target_seed', 'source_seed', 'person_seed', 'face_seed', 'run_seed', 'task_seed', 'episode_seed', 'draw_seed',
    'target_seeds', 'person_id', 'face_id', 'pair_id', 'group_id', 'target_id', 'person_ids', 'group_key',
    'pair_keys', 'recipe_sha', 'state_sha', 'face_sha', 'face_sha256', 'state_shasum', 'recipe_shas',
    'fit_gain', 'fit_gains', 'gain_mm', 'nosegain_mm', 'held_out', 'heldout', 'held_out_views', 'heldoutset',
    'privilege', 'privileged', 'privileges', 'oracle', 'oracles', 'truth', 'truths', 'fault', 'faulty', 'probe',
    'probes', 'compensate', 'compensation', 'twin', 'twins', 'exploratory')


class NoHdriRule:
    """Stands in for serverlib/hdri_rule.py here: no catalogue is read, and no HDRI is offered (no case sets one)."""

    @staticmethod
    def offered(hdri_id, entries=None):
        return False, 'test stub: no HDRI is offered'

    @staticmethod
    def catalogue(path=None):
        return None


def under(path, d):
    return os.path.commonpath([os.path.realpath(path), d]) == d


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(''.join(json.dumps(r) + '\n' for r in rows))


def cell(code, text='[cell ok]', ok=True):
    return {'name': 'python', 'args': {'code': code}, 'result': {'text': text, 'images': [], 'ok': ok}}


def small(**kw):
    """A face_delta small task as the R2 runner writes it (S59, S73): one user instruction, one trained cell."""
    r = {'provenance': dict(PROV),
         'task': {'form': 'code', 'kind': 'small', 'family': 'face_delta', 'recovery': None, 'system': dict(SYSTEM)},
         'turns': [{'role': 'user', 'content': 'Make the nose 1 mm wider.'},
                   {'role': 'assistant', 'content': '',
                    'calls': [cell('cg.face.adjust_nose_width(delta_mm=1.0)', '[cell 1 ok; 1 call logged (face 1)]')]}],
         'server_calls': [{'turn': -1, 'name': 'face.start_from', 'args': {}},
                          {'turn': 1, 'name': 'face.adjust_nose_width', 'args': {'delta_mm': 1.0}}],
         'undo_evidence': [],
         'meta': {'person_id': 'trn000001', 'seed': 20261114, 'group_key': 'g' * 64}}
    r.update(kw)
    return r


UNDO_TURNS = [{'role': 'user', 'content': 'Edit the character in this session.'},
              {'role': 'assistant_context', 'content': '',
               'calls': [cell('cg.face.adjust_chin_height(delta_mm=1.5)', 'ok')]},
              {'role': 'user', 'content': 'The last edit went the wrong way. Undo it and change chin height by -1.2 mm '
                                          'instead.'},
              {'role': 'assistant', 'content': '',
               'calls': [cell('cg.doc.undo(cells=1)\ncg.face.adjust_chin_height(delta_mm=-1.2)', '[cell 2 ok]')]}]
UNDO_LOG = [{'turn': -1, 'name': 'face.start_from', 'args': {}},
            {'turn': 1, 'name': 'face.adjust_chin_height', 'args': {'delta_mm': 1.5}},
            {'turn': 3, 'name': 'doc.undo', 'args': {'cells': 1}},
            {'turn': 3, 'name': 'face.adjust_chin_height', 'args': {'delta_mm': -1.2}}]
INSTRUCTED = {'kind': 'instructed', 'turn': 3, 'instruction_turn': 2}


def undo_replace(task=None, **kw):
    """recovery/undo_replace as E7's make_tasks lays it out (the recovery opening, the wrong edit as masked history,
    the instruction, then one trained cell with the undo and the right edit), with the runner's instructed entry."""
    r = small(turns=json.loads(json.dumps(UNDO_TURNS)), server_calls=json.loads(json.dumps(UNDO_LOG)),
              undo_evidence=[dict(INSTRUCTED)])
    r['task'] = dict(r['task'], **{'family': 'recovery', 'recovery': 'undo_replace', **(task or {})})
    r.update(kw)
    return r


def undo_fault(after=20.0, evidence=None, **kw):
    """A full-episode undo fault (E7's formatter fault, S59): a wrong cut as a masked cell, the trained undo with the
    server's measure evidence (target 60, before 80, repeat sd 3), then the right cut."""
    turns = [{'role': 'user', 'content': 'Build the person in the reference photos as a photoreal head, then submit.'},
             {'role': 'assistant', 'content': '', 'calls': [cell(
                 'cg.hair.grow_style(style="mid_straight_01")\nr = cg.render(views=["front"], tier="P1")\n'
                 'h = cg.measure.hair(image=r[0])')]},
             {'role': 'assistant_context', 'content': '',
              'calls': [cell('cg.hair.cut_below(below_chin_mm=(h["below_chin_mm"] + 40))')]},
             {'role': 'assistant', 'content': '', 'calls': [cell('cg.doc.undo(cells=1)')]},
             {'role': 'assistant', 'content': '',
              'calls': [cell('cg.hair.cut_below(below_chin_mm=(h["below_chin_mm"] - 10))')]}]
    log = [{'turn': 1, 'name': 'hair.grow_style', 'args': {}}, {'turn': 1, 'name': 'render', 'args': {}},
           {'turn': 1, 'name': 'measure.hair', 'args': {}}, {'turn': 2, 'name': 'hair.cut_below', 'args': {}},
           {'turn': 3, 'name': 'doc.undo', 'args': {'cells': 1}}, {'turn': 4, 'name': 'hair.cut_below', 'args': {}}]
    ev = [{'turn': 3, 'measure': 'measure.hair', 'key': 'below_chin_mm', 'target': 60.0, 'before': 80.0,
           'after': after, 'repeat_sd': 3.0}]
    r = small(turns=turns, server_calls=log, undo_evidence=ev if evidence is None else evidence)
    r['task'] = {'form': 'code', 'kind': 'full', 'family': 'full_episode', 'system': dict(SYSTEM),
                 'env': {'class': 'studio'}}
    r.update(kw)
    return r


def xml_small(**kw):
    """The face_delta small task in the XML form: one call whose args are named, its system text the XML one."""
    r = small()
    r['task'] = dict(r['task'], form='xml', system=dict(SYSTEM_XML))
    r['turns'][1]['calls'] = [{'name': 'face.adjust_nose_width', 'args': {'delta_mm': 1.0},
                               'result': {'text': "{'ok': True}", 'images': [], 'ok': True}}]
    r.update(kw)
    return r


RESTORE_EV = {'turn': 2, 'measure': 'measure.compare_shape', 'key': 'error_mm', 'target': 0.0, 'before': 1.0,
              'after': 2.5, 'repeat_sd': 0.1}


def restore_fit(evidence=(), **kw):
    """A fit undone by doc.restore to a pre-fit checkpoint (C4: it counts as an undo), laid out as the round-1
    reviewer's probe: the checkpoint and the fit in one trained cell, the restore in the next. RESTORE_EV is the
    server's measure evidence for the restore (worse by 1.5 > 3 x 0.1)."""
    turns = [{'role': 'user', 'content': 'Fit the face to the references, re-measure, and keep the fit only if it '
                                         'helps.'},
             {'role': 'assistant', 'content': '',
              'calls': [cell('cg.doc.checkpoint(name="pre_fit")\nf = cg.face.fit_measured()')]},
             {'role': 'assistant', 'content': '', 'calls': [cell('cg.doc.restore(name="pre_fit")')]}]
    log = [{'turn': 1, 'name': 'doc.checkpoint', 'args': {'name': 'pre_fit'}},
           {'turn': 1, 'name': 'face.fit_measured', 'args': {}},
           {'turn': 2, 'name': 'doc.restore', 'args': {'name': 'pre_fit'}}]
    r = small(turns=turns, server_calls=log, undo_evidence=[dict(e) for e in evidence])
    r['task'] = dict(r['task'], family='fit_remeasure')
    r.update(kw)
    return r


def with_task(rec, **kw):
    rec = json.loads(json.dumps(rec))
    rec['task'].update(kw)
    return rec


def need(cond, msg):
    if not cond:
        raise AssertionError(msg)


class Ctx:
    """One run of the cases against one module (the live exporter or a mutant), in its own temp dir: the runner's run
    log (world 'real') and the sha-pinned adult table are written there; pins is the caller's system pin table."""

    def __init__(self, mod, d, r26, views=None):
        self.E, self.d, self.r26, self.views, self.n = mod, d, r26, views, 0
        self.logp = self.path('runs.jsonl')
        write_jsonl(self.logp, [dict(PROV, out_root=d)])
        self.log = mod.load_run_log(self.logp)
        self.tablep = self.path('adults.jsonl')
        write_jsonl(self.tablep, ADULT_ROWS)
        self.pin = hashlib.sha256(open(self.tablep, 'rb').read()).hexdigest()
        self.adults = mod.AdultTable(self.tablep, self.pin)
        self.pins = dict(SYSTEM_PINS)

    def path(self, name):
        p = os.path.join(self.d, name)
        need(under(p, self.d), f'{p} is outside the test dir {self.d}')
        return p

    def export(self, recs, adults=True, log=None, pins=True):
        self.n += 1
        p = self.path(f'out{self.n:03d}.jsonl')
        write_jsonl(p, recs if isinstance(recs, list) else [recs])
        return self.E.export_file(p, self.r26, self.log if log is None else log,
                                  adults=self.adults if adults is True else adults,
                                  system_pins=self.pins if pins is True else pins)

    def kept(self, rec, **kw):
        out, report = self.export(rec, **kw)
        return len(out) == 1, report


# --- the cases: each takes a Ctx and raises AssertionError on a failure ----------------------------------------------

def case_clean_records_kept(c):
    """Well-formed R2 records pass every check, and their views carry the tag and the world (INT-14)."""
    for name, r in (('face_delta', small()), ('undo_replace', undo_replace()), ('undo fault', undo_fault()),
                    ('face_delta, XML form', xml_small()),
                    ('a restore with measure evidence', restore_fit([RESTORE_EV]))):
        out, report = c.export(r)
        need(len(out) == 1, f'{name}: a clean record was refused: {report}')
        need(out[0]['provenance'] == PROV, f'{name}: the view provenance is {out[0]["provenance"]}')
        need(set(out[0]['task']) <= {'form', 'kind', 'family', 'recovery', 'system', 'env'}, out[0]['task'])
        need('meta' in report['dropped_fields'] and 'meta' not in out[0], f'{name}: meta reached the view')


def case_licence_tag(c):
    """(d) G23: a record without licence_tag == 'DiffLocks NC research' is refused; one with it is kept."""
    no_tag = small(provenance={k: v for k, v in PROV.items() if k != 'licence_tag'})
    out, report = c.export(no_tag)
    need(out == [] and 'licence_tag' in report.get('refused', ''), f'no tag: {report}')
    for bad in ('DiffLocks', 'diffLocks NC research', 'DiffLocks NC research ', 'DiffLocks NC Research', None, 1, ''):
        out, report = c.export(small(provenance=dict(PROV, licence_tag=bad)))
        need(out == [] and 'refused' in report, f'licence_tag {bad!r} was not refused: {report}')
    ok, report = c.kept(small(provenance=dict(PROV, licence_tag='DiffLocks NC research')))
    need(ok, f'the exact tag was refused: {report}')
    out, report = c.export([small(), no_tag])
    need(out == [] and 'record 2' in report.get('refused', ''), f'a file with one untagged record: {report}')


def case_world(c):
    """(e) G29: world != 'real' is refused, the Sim2 list is empty, and the run log names the world."""
    need(tuple(c.E.SIM2_FAMILIES) == (), f'the Sim2 list is not empty: {c.E.SIM2_FAMILIES}')
    for bad in ('sim2', 'Real', 'real ', 'REAL', None, True, 'sim2-calibrated'):
        out, report = c.export(small(provenance=dict(PROV, world=bad)))
        need(out == [] and 'refused' in report, f'world {bad!r} was not refused: {report}')
    out, report = c.export(small(provenance={k: v for k, v in PROV.items() if k != 'world'}))
    need(out == [] and 'world' in report.get('refused', ''), f'no world: {report}')
    for fam in ('face_delta', 'read_state', 'recovery', 'fit_from_result', 'fit_remeasure', 'hair_relative',
                'measure_arith', 'partial_update', 'undo_only', 'measured_undo', 'look_fix', 'full_episode'):
        need(c.E.provenance_problem(dict(PROV, world='sim2'), {'family': fam}) is not None,
             f'a Sim2 {fam} record passed the world rule')
    sim2_fit = small(provenance=dict(PROV, world='sim2'))           # C8: Sim2's moved_mm_p95 never trains
    sim2_fit['turns'][1]['calls'][0]['result']['text'] = "{'ok': True, 'moved_mm_p95': 2.31, 'cleared_deltas': 0}"
    out, report = c.export(sim2_fit, log={'r2-test-0001': dict(c.log['r2-test-0001'], world='sim2')})
    need(out == [] and 'world' in report.get('refused', ''), f'a Sim2 fit transcript: {report}')
    out, report = c.export(small(), log={'r2-test-0001': dict(c.log['r2-test-0001'], world='sim2')})
    need(out == [] and 'run log' in report.get('refused', ''), f'the run log says sim2: {report}')
    out, report = c.export(small(), log={'r2-test-0001': {k: v for k, v in c.log['r2-test-0001'].items()
                                                         if k != 'world'}})
    need(out == [] and 'refused' in report, f'the run log names no world: {report}')
    ok, report = c.kept(small())
    need(ok, f'world real, as the run log says: {report}')


def case_provenance_allowlist(c):
    """(b) G22: a provenance key outside {model, run_id, seed, world, licence_tag} refuses the record."""
    for k, v in (('target_seed', 4242), ('notes', 'built on the laptop'), ('person_id', 'x'), ('meta', {})):
        out, report = c.export(small(provenance=dict(PROV, **{k: v})))
        need(out == [] and f'provenance.{k}' in report.get('refused', ''), f'provenance.{k}: {report}')
        need(c.E.provenance_problem(dict(PROV, **{k: v}), {'family': 'face_delta'}) is not None, k)
    need(c.E.provenance_problem(dict(PROV), {'family': 'face_delta'}) is None, 'the clean provenance failed')


def case_task_planted(c):
    """(b) G22: task.fit_gain, task.keep_twin, task.face_id and task.oracle_gain_mm are refused, and named."""
    for k, v in (('fit_gain', 0.31), ('keep_twin', True), ('face_id', 'L2_0865'), ('oracle_gain_mm', 0.42)):
        r = with_task(small(), **{k: v})
        ok, why = c.E.check_fields(r, c.pins)
        need(not ok and f'task.{k}' in why, f'task.{k}: check_fields said {ok, why}')
        out, report = c.export(r)
        need(out == [] and report['field_dropped'] == 1, f'task.{k} was exported: {report}')


def case_task_allowlist_only(c):
    """G22: E7 task-spec keys that name no deny word (the check, params, the instruction) are refused by the
    allowlist alone; the deny-scan finds nothing in them."""
    for k, v in (('check', [{'slot': 'face.adjust_nose_width', 'field': 'delta_mm', 'equals': 1.0}]),
                 ('params', {'feature': 'nose_width', 'delta': 1.0}), ('instruction', 'Make the nose wider.'),
                 ('answer', 1.0), ('variant', 'clamp')):
        r = with_task(small(), **{k: v})
        need(c.E.deny_scan(r) == [], f'task.{k} hit the deny-scan: {c.E.deny_scan(r)}')
        out, report = c.export(r)
        need(out == [] and report['field_dropped'] == 1, f'task.{k} was exported: {report}')


def case_task_levels(c):
    """G22 at every level: system {file, sha256} and env {class, hdri_id}, and the value types."""
    s = dict(SYSTEM)
    bad = {'system.text': with_task(small(), system=dict(s, text=SYSTEM_TEXT)),
           'system missing': {**small(), 'task': {k: v for k, v in small()['task'].items() if k != 'system'}},
           'system.sha256 not hex': with_task(small(), system=dict(s, sha256='z' * 64)),
           'system.file a path': with_task(small(), system=dict(s, file='../system_code.txt')),
           'env.hdri_md5': with_task(small(), env={'class': 'studio', 'hdri_md5': 'f' * 32}),
           'env a list': with_task(small(), env=['studio']),
           'env with no class': with_task(small(), env={}),
           'env.hdri_id null': with_task(small(), env={'class': 'studio', 'hdri_id': None}),
           'family missing': {**small(), 'task': {k: v for k, v in small()['task'].items() if k != 'family'}},
           'family an int': with_task(small(), family=3),
           'recovery an object': with_task(small(), recovery={'kind': 'undo_replace'}),
           'free text in family': with_task(small(), family='face_delta, gain 0.42'),
           'a number in kind': with_task(small(), kind='small_0.42'),
           'an upper-case form': with_task(small(), form='Code'),
           'free text in recovery': with_task(small(), recovery='undo it: the fit gain was 0.42'),
           'free text in env.class': with_task(small(), env={'class': 'studio (kept by the fit)'}),
           'env.hdri_id a path': with_task(small(), env={'class': 'studio', 'hdri_id': '../hdris/x'}),
           'task a string': small(task='t')}
    for what, r in bad.items():
        ok, why = c.E.check_fields(r, c.pins)
        need(not ok, f'{what}: check_fields passed')
        out, report = c.export(r)
        need(out == [] and report['field_dropped'] == 1, f'{what}: {report}')
    ok, why = c.E.check_fields(with_task(small(), env={'class': 'studio'}), c.pins)
    need(ok, f'env with a class only: {why}')
    ok, why = c.E.check_fields(with_task(small(), env={'class': 'park_nature', 'hdri_id': 'place_242'}),
                               c.pins)
    need(ok, f'an HDRI id with a hyphen (as in the catalogue): {why}')


def case_system_turn(c):
    """G22: the system text is not scanned because it is pinned by the caller's table: a 'system' turn at index 0
    passes when its sha256 is the pin of task.system.file in system_pins, whatever words it holds; the same turn
    pinned only by its own record, or an edited text, is refused (round 1)."""
    pinned = 'The oracle and the probe are tooling words of the pinned prompt; L2_0865 too.'
    pin = {'file': 'system_code.txt', 'sha256': hashlib.sha256(pinned.encode('utf-8')).hexdigest()}
    r = with_task(small(turns=[{'role': 'system', 'content': pinned}] + small()['turns']), system=pin)
    ok, report = c.kept(r, pins={pin['file']: pin['sha256']})
    need(ok, f'the pinned system turn was refused: {report}')
    out, report = c.export(r)                      # the caller's table pins another system_code.txt
    need(out == [] and report['field_dropped'] == 1, f'a system turn pinned only by its own record: {report}')
    r2 = json.loads(json.dumps(r))
    r2['turns'][0]['content'] = pinned + ' Extra.'
    out, report = c.export(r2, pins={pin['file']: pin['sha256']})
    need(out == [] and report['field_dropped'] == 1, f'an unpinned system turn: {report}')


def case_system_pins(c):
    """G22 (round 1): the caller's pin table, not the record, pins the system text. task.system must equal a
    pin; a 'system' turn may stand only at index 0 and must hash to that pin; no table (None), an empty table or a
    malformed one refuses every record (fail closed), through check_fields and through export_file."""
    clean = [small(), undo_fault(), xml_small()]
    out, report = c.export(clean)
    need(len(out) == 3, f'clean code and XML records with the caller\'s pins: {report}')
    tables = {'no pins (None)': None, 'an empty table': {}, 'a list of pairs': sorted(SYSTEM_PINS.items()),
              'a bare sha': SYSTEM['sha256'], 'a pin that is not hex': dict(SYSTEM_PINS, **{SYSTEM['file']: 'z' * 64}),
              'upper-case pins': {k: v.upper() for k, v in SYSTEM_PINS.items()},
              'a path as a key': dict(SYSTEM_PINS, **{'../system_code.txt': SYSTEM['sha256']}),
              'an extra entry that is not a sha': dict(SYSTEM_PINS, notes='kept by the fit')}
    for what, pins in tables.items():
        out, report = c.export(clean, pins=pins)
        need(out == [] and report.get('field_dropped') == 3, f'{what}: {report}')
        need(not any(c.E.check_fields(r, pins)[0] for r in clean), f'{what}: check_fields passed a record')
    need(not c.E.check_fields(small())[0], 'check_fields with no pins passed')
    sp = small()['turns']
    leak = {'file': 'system_code.txt', 'sha256': hashlib.sha256(LEAK.encode('utf-8')).hexdigest()}
    refused = {   # the round-1 reviewer's probe_syspin records, and the routes around the pin
        'a system turn pinned only by its own record': with_task(
            small(turns=[{'role': 'system', 'content': LEAK}] + sp), system=leak),
        'the same, mid-conversation': with_task(small(turns=sp[:1] + [{'role': 'system', 'content': LEAK}] + sp[1:]),
                                                system=leak),
        'a task.system no pin names (no system turn)': with_task(small(), system=leak),
        'a file the table does not pin': with_task(small(), system={'file': 'system_v2.txt',
                                                                    'sha256': SYSTEM['sha256']}),
        'a code task pinned to the XML text': with_task(small(), system=dict(SYSTEM, sha256=SYSTEM_XML['sha256'])),
        'the pinned text after turn 0': small(turns=sp[:1] + [{'role': 'system', 'content': SYSTEM_TEXT}] + sp[1:]),
        'a second system turn with the leak': small(turns=[{'role': 'system', 'content': SYSTEM_TEXT}] + sp
                                                    + [{'role': 'system', 'content': LEAK}]),
        'a second copy of the pinned text': small(turns=[{'role': 'system', 'content': SYSTEM_TEXT}] + sp
                                                  + [{'role': 'system', 'content': SYSTEM_TEXT}]),
        'a system turn that is not a str': small(turns=[{'role': 'system', 'content': [SYSTEM_TEXT]}] + sp),
    }
    for what, r in refused.items():
        ok, why = c.E.check_fields(r, c.pins)
        need(not ok, f'{what}: check_fields passed')
        out, report = c.export(r)
        need(out == [] and report['field_dropped'] == 1, f'{what}: {report}')
        need(LEAK not in json.dumps(out), f'{what}: the leak text was exported')
    ok, report = c.kept(small(turns=[{'role': 'system', 'content': SYSTEM_TEXT}] + sp))
    need(ok, f'the pinned system text at turn 0: {report}')
    ok, report = c.kept(xml_small(turns=[{'role': 'system', 'content': SYSTEM_XML_TEXT}] + xml_small()['turns']))
    need(ok, f'the pinned XML system text at turn 0: {report}')


def case_deny_planted(c):
    """(b) G22's scan: an L2 or person id in a user turn or a cell, and 'oracle' in a thought, are refused; so are
    planted words in the other scanned places (task values, masked cells, call names and other args)."""
    def plant(turn=None, task=None):
        r = small()
        if turn is not None:
            r['turns'].append(turn)
        if task:
            r['task'].update(task)
        return r
    planted = {
        'L2 id in a user turn': plant({'role': 'user', 'content': 'Start from the face L2_0865.'}),
        'L1 id in user content parts': plant({'role': 'user', 'content': [
            {'type': 'text', 'text': 'Match L1_0198 here.'}, {'type': 'image', 'image': 'ref1'}]}),
        'person id in a user turn': plant({'role': 'user', 'content': 'This is gen777.'}),
        'person id in a cell (content)': plant({'role': 'assistant', 'content': 'print("trn000123")'}),
        'person id in a cell (call code)': plant({'role': 'assistant', 'content': '',
                                                  'calls': [cell('x = "dev3600"\nprint(x)')]}),
        'L2 id in a cell': plant({'role': 'assistant', 'content': '', 'calls': [cell('cg.doc.get(call="L2_0001")')]}),
        'person id in another call arg': plant({'role': 'assistant', 'content': '', 'calls': [
            {'name': 'python', 'args': {'code': 'print(1)', 'label': 'gen778'}, 'result': {'text': '1'}}]}),
        'L2 id in a masked cell': plant({'role': 'assistant_context', 'content': '',
                                         'calls': [cell('cg.doc.get(call="L2_0865")')]}),
        'oracle in a thought': plant({'role': 'assistant', 'thought': 'The oracle keeps this fit.', 'content': ''}),
        'Oracle, capitalised, in a thought': plant({'role': 'assistant', 'thought': 'Oracle says keep it.',
                                                    'content': ''}),
        'a gain in a thought': plant({'role': 'assistant', 'thought': 'fit_gain is 0.4 here.', 'content': ''}),
        'a privileged key in a cell': plant({'role': 'assistant', 'content': 'print(m["face_error_mm_privileged"])'}),
        'an L2 id inside a name': plant({'role': 'assistant', 'content': 'face_L2_0865 = 1'}),
        'a keep-twin label inside a name': plant({'role': 'assistant', 'content': 'is_keep_twin = True'}),
        'a target seed in a cell': plant({'role': 'assistant', 'content': 'print(meta["target_seed"])'}),
        'a group key in a cell': plant({'role': 'assistant', 'content': 'print(meta["group_key"])'}),
        'a face sha in a cell': plant({'role': 'assistant', 'content': 'print(r["face_sha256"])'}),
        'a held-out key in a cell': plant({'role': 'assistant', 'content': 'v = views["held_out"]'}),
        'a deny word in a task value': plant(task={'recovery': 'oracle_hint'}),
        'a person id in a task value': plant(task={'env': {'class': 'gen9042'}}),
        'a deny word in a call name': plant({'role': 'assistant', 'content': '', 'calls': [
            {'name': 'oracle.peek', 'args': {}, 'result': {'text': ''}}]}),
        # round 1, R1-4: dict keys of call args (the XML form names its args), and assistant_context text
        'a denied name as a call-args key (XML form)': xml_small(turns=xml_small()['turns'] + [
            {'role': 'assistant', 'content': '', 'calls': [{'name': 'face.adjust_nose_width', 'args': {
                'delta_mm': 1.0, 'target_seed': 4242},
                'result': {'text': "{'ok': True}", 'images': [], 'ok': True}}]}]),
        'a denied name as a nested call-args key': plant({'role': 'assistant', 'content': '', 'calls': [
            {'name': 'python', 'args': {'code': 'print(1)', 'opts': {'face_id': 'x'}}, 'result': {'text': '1'}}]}),
        'a deny word in an assistant_context turn': plant({'role': 'assistant_context',
                                                           'content': 'The oracle kept this one.'}),
        'a person id in an assistant_context turn': plant({'role': 'assistant_context', 'content': 'trn000123',
                                                           'calls': [cell('print(1)')]}),
    }
    for what, r in planted.items():
        need(c.E.deny_scan(r) != [], f'{what}: deny_scan found nothing')
        out, report = c.export(r)
        need(out == [] and report['deny_dropped'] == 1, f'{what} was exported: {report}')


def case_deny_alternatives(c):
    """(b) G22 (round 1): one token per alternative of the deny list (DENY_TOKENS: every prefix, plural and
    suffix form, 'held_out' and 'heldout'), each alone in a user turn: deny_scan finds it, and export_file refuses
    every one of the records (one file)."""
    recs = []
    for tok in DENY_TOKENS:
        r = small()
        r['turns'][0]['content'] = f'Make the nose 1 mm wider; {tok} stays as it is.'
        hits = c.E.deny_scan(r)
        need(hits and all(h.lower() in tok.lower() for _, h in hits), f'{tok}: deny_scan found {hits}')
        recs.append(r)
    out, report = c.export(recs)
    need(out == [] and report['deny_dropped'] == len(DENY_TOKENS), f'deny tokens exported: {report}')


def case_deny_scope(c):
    """G22's scope: tool results, 'tool' turns, provenance and the task's system are not scanned, and look-alike
    words that are not on the list pass."""
    r = small()
    r['turns'][1]['calls'][0]['result']['text'] = 'L2_0865 trn000123 oracle probe fault privileged twin'
    r['turns'].append({'role': 'tool', 'content': 'oracle gen779 L2_0865'})
    ok, report = c.kept(r)
    need(ok, f'a tool result or a tool turn was scanned: {report}')
    named = small(provenance=dict(PROV, model='r2-oracle-solver'))
    ok, report = c.kept(named, log={'r2-test-0001': dict(c.log['r2-test-0001'], model='r2-oracle-solver')})
    need(ok, f'provenance was scanned: {report}')
    ok, report = c.kept(with_task(small(), system=dict(SYSTEM, file='system_oracle_code.txt')),
                        pins={'system_oracle_code.txt': SYSTEM['sha256']})
    need(ok, f'the task system was scanned: {report}')
    look_alike = small()
    look_alike['turns'][0]['content'] = ('Measure again against the default target_mm; lift_gain and region_gain are '
                                         'fine, the held-out view, probing twists, compare_shape and grey_share too; '
                                         'the face_shape and face_shadow, an L2 norm, generated in 2026; a truthful, '
                                         'twinkling developer by design.')
    look_alike['turns'][1]['calls'][0]['args']['code'] = ('s = cg.measure.compare_shape(refs=["ref1"], renders=r)\n'
                                                          'print(s["target_mm"], s["fit_args"])')
    need(c.E.deny_scan(look_alike) == [], f'look-alikes hit: {c.E.deny_scan(look_alike)}')
    ok, report = c.kept(look_alike)
    need(ok, f'look-alike words were refused: {report}')


def case_instructed(c):
    """(f) G4a: 'instructed' evidence is accepted only for recovery/undo_replace, in the first assistant turn after
    the instruction, with one doc.undo; forged entries drop the record."""
    ok, report = c.kept(undo_replace())
    need(ok, f'the instructed undo was refused: {report}')
    need(c.E.check_undos(undo_replace()) == (True, ''), 'check_undos refused the instructed undo')
    later_turns = json.loads(json.dumps(UNDO_TURNS)) + [json.loads(json.dumps(UNDO_TURNS[3]))]
    later_turns[3]['calls'] = [cell('cg.face.adjust_chin_height(delta_mm=-1.2)')]
    later_log = UNDO_LOG[:2] + [{'turn': 3, 'name': 'face.adjust_chin_height', 'args': {}},
                                {'turn': 4, 'name': 'doc.undo', 'args': {}}]
    ctx_between = json.loads(json.dumps(UNDO_TURNS))
    ctx_between.insert(3, {'role': 'assistant_context', 'content': '', 'calls': [cell('print(1)')]})
    masked = json.loads(json.dumps(UNDO_TURNS))
    masked[3]['role'] = 'assistant_context'
    tool_between = json.loads(json.dumps(UNDO_TURNS))
    tool_between.insert(3, {'role': 'tool', 'content': '[server note]'})
    # round 1, R1-6: a record whose last turn is a user turn, so instruction_turn -1 would read it as the instruction
    tail = [{'role': 'user', 'content': 'The last edit went the wrong way. Undo it and change chin height by -1.2 mm '
                                        'instead.'},
            json.loads(json.dumps(UNDO_TURNS[3])), {'role': 'user', 'content': 'Now render the front view.'}]
    tail_log = [{'turn': -1, 'name': 'face.start_from', 'args': {}},
                {'turn': 1, 'name': 'doc.undo', 'args': {'cells': 1}},
                {'turn': 1, 'name': 'face.adjust_chin_height', 'args': {'delta_mm': -1.2}}]
    ok, report = c.kept(undo_replace(turns=tail, server_calls=tail_log,
                                     undo_evidence=[dict(INSTRUCTED, turn=1, instruction_turn=0)]))
    need(ok, f'the instruction at turn 0, the undo at turn 1, a user turn last: {report}')
    restored_log = [dict(e, name='doc.restore', args={'name': 'pre_edit'}) if e['name'] == 'doc.undo' else e
                    for e in UNDO_LOG]
    forged = {
        'a family other than recovery, with recovery undo_replace': undo_replace(task={'family': 'face_delta'}),
        'instruction_turn -1 (the last turn, a user turn)': undo_replace(
            turns=tail, server_calls=tail_log, undo_evidence=[dict(INSTRUCTED, turn=1, instruction_turn=-1)]),
        'an instructed entry on a doc.restore (C4)': undo_replace(server_calls=restored_log),
        'an instructed undo turn that also restores (C4)': undo_replace(
            server_calls=UNDO_LOG + [{'turn': 3, 'name': 'doc.restore', 'args': {'name': 'pre_edit'}}]),
        'no evidence': undo_replace(undo_evidence=[]),
        'a kind outside the list (full_episode)': undo_replace(task={'family': 'full_episode', 'recovery': None}),
        'a kind outside the list (undo_only)': undo_replace(task={'family': 'undo_only', 'recovery': 'restart'}),
        'another recovery kind (stale_result)': undo_replace(task={'recovery': 'stale_result'}),
        'a keep twin\'s kind name': undo_replace(task={'recovery': 'undo_replace_keep'}),
        'the undo in a later turn': undo_replace(turns=later_turns, server_calls=later_log,
                                                 undo_evidence=[dict(INSTRUCTED, turn=4)]),
        'an assistant_context turn between': undo_replace(turns=ctx_between, server_calls=[
            dict(e, turn=4) if e['turn'] == 3 else e for e in UNDO_LOG], undo_evidence=[dict(INSTRUCTED, turn=4)]),
        'a tool turn between': undo_replace(turns=tool_between, server_calls=[
            dict(e, turn=4) if e['turn'] == 3 else e for e in UNDO_LOG], undo_evidence=[dict(INSTRUCTED, turn=4)]),
        'two undos in the turn': undo_replace(server_calls=UNDO_LOG + [{'turn': 3, 'name': 'doc.undo', 'args': {}}]),
        'the instruction turn is not a user turn': undo_replace(undo_evidence=[dict(INSTRUCTED, instruction_turn=1)]),
        'the instruction after the undo': undo_replace(undo_evidence=[dict(INSTRUCTED, instruction_turn=3)]),
        'no instruction turn': undo_replace(undo_evidence=[{'kind': 'instructed', 'turn': 3}]),
        'an instruction turn that is true': undo_replace(undo_evidence=[dict(INSTRUCTED, instruction_turn=True)]),
        'an instruction turn that is a string': undo_replace(undo_evidence=[dict(INSTRUCTED, instruction_turn='2')]),
        'an entry on a turn with no undo (a keep)': undo_replace(
            server_calls=[e for e in UNDO_LOG if e['name'] != 'doc.undo']),
        'the undo in a masked turn': undo_replace(turns=masked),
        'a measured and an instructed entry for one turn': undo_replace(undo_evidence=[
            {'turn': 3, 'measure': 'measure.hair', 'key': 'below_chin_mm', 'target': 60.0, 'before': 80.0,
             'after': 61.0, 'repeat_sd': 3.0}, dict(INSTRUCTED)]),
        'a natural undo tagged instructed': undo_fault(evidence=[{'kind': 'instructed', 'turn': 3,
                                                                  'instruction_turn': 0}]),
        'a natural undo tagged instructed, with measure numbers too': undo_fault(evidence=[
            {'kind': 'instructed', 'turn': 3, 'instruction_turn': 0, 'measure': 'measure.hair', 'key': 'below_chin_mm',
             'target': 60.0, 'before': 80.0, 'after': 61.0, 'repeat_sd': 3.0}]),
        'a natural undo tagged instructed, in a recovery task': undo_fault(
            evidence=[{'kind': 'instructed', 'turn': 3, 'instruction_turn': 0}],
            task={'form': 'code', 'kind': 'small', 'family': 'recovery', 'recovery': 'undo_replace',
                  'system': dict(SYSTEM)}),
    }
    for kind in ('state', 'rule', 'note', None, 'Instructed', 'measured_undo'):
        forged[f'an evidence kind {kind!r}'] = undo_fault(evidence=[
            {'kind': kind, 'turn': 3, 'measure': 'measure.hair', 'key': 'below_chin_mm', 'target': 60.0,
             'before': 80.0, 'after': 20.0, 'repeat_sd': 3.0}])
    for what, r in forged.items():
        ok, why = c.E.check_undos(r)
        need(not ok, f'{what}: check_undos kept it')
        out, report = c.export(r)
        need(out == [] and report['undo_dropped'] == 1, f'{what} was exported: {report}')
    # An undo_replace record with no instructed entry (E7's and TS3's r2 drive's records) keeps its old refusal text,
    # which TS3's dry build expects as its one exporter note (r2/drive.py EXPECTED_REFUSALS).
    ok, why = c.E.check_undos(undo_replace(undo_evidence=[]))
    need(not ok and 'an undo with no measure evidence' in why, f'the no-evidence refusal text changed: {why}')


def case_restore(c):
    """C4 (round 1): a doc.restore counts as an undo. With no evidence it is refused with the undo text TS3
    expects; with the server's measure evidence it is kept only when the measure got worse beyond 3 x its repeat
    sd; a 'state' entry stays refused (R2b-2); an undo elsewhere does not cover it."""
    ok, report = c.kept(restore_fit([RESTORE_EV]))
    need(ok, f'a restore with measure evidence (worse by 1.5 > 0.3) was refused: {report}')
    ok, why = c.E.check_undos(restore_fit())
    need(not ok and 'an undo with no measure evidence' in why, f'a restore with no evidence: {ok, why}')
    undo_too = restore_fit([RESTORE_EV])
    undo_too['turns'].append({'role': 'assistant', 'content': '', 'calls': [cell('cg.doc.undo(cells=1)')]})
    undo_too['server_calls'].append({'turn': 3, 'name': 'doc.undo', 'args': {'cells': 1}})
    masked = restore_fit()
    masked['turns'][2]['role'] = 'assistant_context'
    refused = {
        'a restore with no evidence (the reviewer\'s probe)': restore_fit(),
        'a restore worse by 0.2 <= 0.3 (noise)': restore_fit([dict(RESTORE_EV, after=1.2)]),
        'a restore that made it better': restore_fit([dict(RESTORE_EV, after=0.5)]),
        'a restore with evidence of kind state': restore_fit([{'kind': 'state', 'turn': 2}]),
        'a restore whose evidence names another turn': restore_fit([dict(RESTORE_EV, turn=1)]),
        'a restore and a later undo, evidence for the restore only': undo_too,
        'a restore in a masked turn, no evidence': masked,
    }
    for what, r in refused.items():
        ok, why = c.E.check_undos(r)
        need(not ok, f'{what}: check_undos kept it')
        out, report = c.export(r)
        need(out == [] and report['undo_dropped'] == 1, f'{what} was exported: {report}')


def case_measured_unchanged(c):
    """S59's measured rule is unchanged: worse by 20 > 3 x 3 keeps the undo fault; within noise or better drops it;
    an evidence entry whose turn is not an int, or an undo_evidence that is not a list, refuses the record."""
    ok, report = c.kept(undo_fault(after=20.0))
    need(ok, f'a real fault undo was refused: {report}')
    for after in (62.0, 75.0):
        out, report = c.export(undo_fault(after=after))
        need(out == [] and report['undo_dropped'] == 1, f'after={after}: {report}')
    for bad in ({'turn': 3}, [{'turn': True, 'measure': 'm', 'key': 'k', 'target': 1, 'before': 1, 'after': 9,
                               'repeat_sd': 1}], ['x']):
        need(not c.E.check_undos(undo_fault(evidence=bad))[0], f'undo_evidence {bad!r} passed')


def case_adults(c):
    """(g) G14: check_adults refuses a record whose target has no PASS row in the sha-pinned table passed in."""
    ok, report = c.kept(small())
    need(ok, f'trn000001 (two PASS rows): {report}')
    # trn000002 FAIL; trn000003 PASS then FAIL; trn000004 no row; round 1, R1-5: trn000005 FAIL then PASS,
    # trn000006 'pass' (lower case), trn000007 'PASS ' (a trailing space)
    for pid in ('trn000002', 'trn000003', 'trn000004', 'trn000005', 'trn000006', 'trn000007'):
        out, report = c.export(small(meta={'person_id': pid}))
        need(out == [] and report['adult_dropped'] == 1, f'{pid}: {report}')
        need(not c.E.check_adults(small(meta={'person_id': pid}), c.adults)[0], f'{pid}: check_adults passed')
    for meta in ({}, {'person_id': ''}, {'person_id': 5}, None, 'trn000001'):
        out, report = c.export(small(meta=meta))
        need(out == [] and report['adult_dropped'] == 1, f'meta {meta!r}: {report}')
    no_meta = small()
    del no_meta['meta']
    need(not c.E.check_adults(no_meta, c.adults)[0], 'a record with no meta passed')
    for what, table in (('no table', None), ('a plain dict', {'trn000001': ['PASS']}),
                        ('another pin', c.E.AdultTable(c.tablep, '0' * 64)),
                        ('a pin that is not hex', c.E.AdultTable(c.tablep, 'not-a-sha')),
                        ('a missing file', c.E.AdultTable(c.path('missing.jsonl'), c.pin))):
        out, report = c.export(small(), adults=table)
        need(out == [] and report['adult_dropped'] == 1, f'{what}: {report}')
    tampered = c.path('adults_tampered.jsonl')
    write_jsonl(tampered, ADULT_ROWS + [{'person_id': 'trn000004', 'verdict': 'PASS'}])
    need(not c.E.check_adults(small(meta={'person_id': 'trn000004'}), c.E.AdultTable(tampered, c.pin))[0],
         'a table changed after its pin passed')
    broken = c.path('adults_broken.jsonl')
    write_jsonl(broken, [{'person_id': 'trn000001'}])
    pin = hashlib.sha256(open(broken, 'rb').read()).hexdigest()
    need(not c.E.check_adults(small(), c.E.AdultTable(broken, pin))[0], 'a row with no verdict passed')
    as_list = c.path('adults_list.json')
    with open(as_list, 'w', encoding='utf-8') as f:
        json.dump([{'person_id': 'trn000001', 'verdict': 'PASS'}], f)
    pin = hashlib.sha256(open(as_list, 'rb').read()).hexdigest()
    need(c.E.check_adults(small(), c.E.AdultTable(as_list, pin)) == (True, ''), 'a JSON list table failed')


def case_e7_views(c):
    """(a) E7's code views, with the tag and world added, pass both allowlists, the system pin (E7_SYSTEM_PINS: the
    sha256 of E7's own system_code.txt, checked on its copy) and the scan; as Sim2, or under another pin table or
    none, they fail."""
    if c.views is None:
        return
    refused = []
    for i, v in enumerate(c.views):
        v = json.loads(json.dumps(v))
        v['provenance'] = dict(v['provenance'], world='real', licence_tag=TAG)
        why = c.E.provenance_problem(v['provenance'], v['task'])
        ok, why_f = c.E.check_fields(v, E7_SYSTEM_PINS)
        hits = c.E.deny_scan(v)
        if why or not ok or hits:
            refused.append((i, why, why_f, hits[:3]))
        need(c.E.provenance_problem(dict(v['provenance'], world='sim2'), v['task']) is not None,
             f'view {i}: a Sim2 E7 view passed the world rule')
    need(refused == [], f'{len(refused)} of {len(c.views)} E7 views refused, e.g. {refused[:3]}')
    v0 = c.views[0]
    need(not c.E.check_fields(v0, SYSTEM_PINS)[0] and not c.E.check_fields(v0)[0],
         'an E7 view passed check_fields under a pin table that does not pin its system text, or under none')


CASES = [case_clean_records_kept, case_licence_tag, case_world, case_provenance_allowlist, case_task_planted,
         case_task_allowlist_only, case_task_levels, case_system_turn, case_system_pins, case_deny_planted,
         case_deny_alternatives, case_deny_scope, case_instructed, case_restore, case_measured_unchanged, case_adults,
         case_e7_views]

# --- the mutants: (id, what it plants, old text, new text); each old text must occur exactly once in exporter.py ----
MUTANTS = [
    ('no_deny_scan', 'export_file drops the scoped deny-scan (G22)',
     "        hits_d = deny_scan(view)                       # G22: the scoped deny-scan of what trains",
     "        hits_d = []"),
    ('no_task_allowlist', 'the task allowlist is dropped (G22)',
     "    extra = sorted(str(k) for k in task if k not in TASK_FIELDS)", "    extra = []"),
    ('no_provenance_allowlist', 'the provenance allowlist is dropped (G22)',
     "    extra = sorted(str(k) for k in pv if k not in PROVENANCE_FIELDS)", "    extra = []"),
    ('no_licence_tag', 'the licence tag is not checked (G23)',
     "    if pv.get('licence_tag') != LICENCE_TAG:", "    if False:"),
    ('no_world_check', 'the world is not checked (G29)',
     "    if world != WORLD_REAL and not (world == 'sim2' and isinstance(family, str) and family in SIM2_FAMILIES):",
     "    if False:"),
    ('sim2_list_open', 'every family is on the Sim2 list (G29)',
     "family in SIM2_FAMILIES):", "family not in SIM2_FAMILIES):"),
    ('world_not_from_run_log', 'the run log\'s world is not compared (G29)',
     "        if run.get('world') != pv['world']:", "        if False:"),
    ('no_fields_check', 'export_file drops check_fields (G22)',
     "        ok_f, why_f = check_fields(rec, system_pins)   # G22: the task allowlist and the pinned system text",
     "        ok_f, why_f = True, ''"),
    ('no_system_allowlist', 'task.system takes any key (G22)',
     "    extra = sorted(str(k) for k in sysd if k not in TASK_SYSTEM_FIELDS)", "    extra = []"),
    ('no_env_allowlist', 'task.env takes any key (G22)',
     "        extra = sorted(str(k) for k in env if k not in TASK_ENV_FIELDS)", "        extra = []"),
    ('no_task_types', 'task values are not type-checked (G22)',
     "        if not (isinstance(task.get(k), str) and TASK_NAME.fullmatch(task[k])):", "        if False:"),
    ('task_free_text', 'task values may be free text (G22)',
     "TASK_NAME = re.compile(r'[a-z][a-z0-9_]{0,63}')", "TASK_NAME = re.compile(r'(?s).+')"),
    ('no_hdri_id_check', 'task.env.hdri_id may be anything (G22)',
     "        if 'hdri_id' in env and not (isinstance(env['hdri_id'], str) and PLAIN_NAME.fullmatch(env['hdri_id'])):",
     "        if False:"),
    ('system_turn_unpinned', 'a system turn need not be the pinned text (G22)',
     "            if not (isinstance(c, str) and hashlib.sha256(c.encode('utf-8')).hexdigest() == pin):",
     "            if False:"),
    ('deny_skips_task', 'the scan skips the task (G22 scope)',
     "    scan('task', {k: v for k, v in task.items() if k != 'system'} if isinstance(task, dict) else task)",
     "    pass"),
    ('deny_skips_content', 'the scan skips user and assistant text (G22 scope)',
     "            scan(f'turn {i} content', t.get('content'))", "            pass"),
    ('deny_skips_thought', 'the scan skips thoughts (G22 scope)',
     "        scan(f'turn {i} thought', t.get('thought'))", "        pass"),
    ('deny_skips_args', 'the scan skips call args (G22 scope)',
     "                scan(f'turn {i} call args', c.get('args'))", "                pass"),
    ('deny_skips_names', 'the scan skips call names',
     "                scan(f'turn {i} call name', c.get('name'))", "                pass"),
    ('deny_scans_results', 'the scan also reads tool results (outside G22 scope)',
     "                scan(f'turn {i} call args', c.get('args'))",
     "                scan(f'turn {i} call args', c.get('args'))\n"
     "                scan(f'turn {i} call result', c.get('result'))"),
    ('deny_scans_system', 'the scan also reads the task system (outside G22 scope)',
     "    scan('task', {k: v for k, v in task.items() if k != 'system'} if isinstance(task, dict) else task)",
     "    scan('task', task)"),
    ('deny_tool_turns', 'the scan also reads tool turns (outside G22 scope)',
     "SCAN_SKIP_ROLES = ('system', 'tool')", "SCAN_SKIP_ROLES = ('system',)"),
    ('deny_system_turns', 'the scan also reads the pinned system turn (outside G22 scope)',
     "SCAN_SKIP_ROLES = ('system', 'tool')", "SCAN_SKIP_ROLES = ('tool',)"),
    ('deny_scans_provenance', 'the scan also reads provenance (outside G22 scope)',
     "    task = view.get('task')\n", "    scan('provenance', view.get('provenance'))\n    task = view.get('task')\n"),
    ('deny_whole_tokens_only', 'the scan matches whole identifiers only (face_L2_0865, is_keep_twin pass)',
     "    r'(?<![A-Za-z0-9])(?:'", "    r'(?<![A-Za-z0-9_])(?:'"),
    ('deny_no_library_ids', 'library face ids are not denied',
     "    r'(?:dev|trn|gen)[0-9]{3,}|L[0-9]_[0-9]{3,}'", "    r'(?:dev|trn|gen)[0-9]{3,}'"),
    ('deny_no_person_ids', 'person ids are not denied',
     "    r'(?:dev|trn|gen)[0-9]{3,}|L[0-9]_[0-9]{3,}'", "    r'L[0-9]_[0-9]{3,}'"),
    ('deny_no_seeds', 'privileged seed keys are not denied',
     "    r'|(?:target|source|person|face|run|task|episode|draw)_seeds?'", "    r''"),
    ('deny_no_id_keys', 'meta ids and group keys are not denied',
     "    r'|(?:person|face|pair|group|target)_(?:ids?|keys?)'", "    r''"),
    ('deny_no_shas', 'face, state and recipe shas are not denied',
     "    r'|(?:recipe|state|face)_sha(?:[0-9]+|sum|s)?'", "    r''"),
    ('deny_no_gains', 'gains and held-out names are not denied',
     "    r'|fit_gains?|[A-Za-z0-9]*gain_mm|held_?out[A-Za-z0-9]*'", "    r''"),
    ('deny_no_words', 'the privileged words are not denied (oracle, privileged, fault, probe, ...)',
     "    r'|privilege[ds]?|oracle[A-Za-z0-9]*|truths?|fault[A-Za-z0-9]*|probe[A-Za-z0-9]*|compensat[A-Za-z0-9]*'",
     "    r''"),
    ('deny_no_twins', 'twin labels are not denied',
     "    r'|twins?|exploratory'", "    r'|exploratory'"),
    ('instructed_any_kind', 'instructed evidence for any task kind (G4a)',
     "    if kind not in INSTRUCTED_KINDS:", "    if False:"),
    ('instructed_any_turn', 'the undo need not be the first assistant turn after the instruction (G4a)',
     "    if first != u:", "    if False:"),
    ('instructed_skips_other_roles', 'a tool or other non-user turn may sit between the instruction and the undo',
     "    first = next((i for i in range(q + 1, len(turns)) if role[i] != 'user'), None)",
     "    first = next((i for i in range(q + 1, len(turns)) if role[i] in ('assistant', 'assistant_context')), None)"),
    ('instructed_many_undos', 'the turn may hold more than one doc.undo (G4a)',
     "    if n != 1:", "    if n < 1:"),
    ('instructed_any_role', 'the instruction turn need not be a user turn (G4a)',
     "    if role[q] != 'user':", "    if False:"),
    ('instructed_masked_undo', 'the undo may sit in a masked turn (G4a)',
     "    if role[u] != 'assistant':", "    if False:"),
    ('instructed_unchecked', 'instructed entries are not validated (G4a)',
     "            why = instructed_problem(rec, e)", "            why = None"),
    ('evidence_any_kind', 'any evidence kind is read as measured (C4: fail closed)',
     "        if kind not in EVIDENCE_KINDS:", "        if False:"),
    ('evidence_duplicates', 'a second entry for one turn replaces the first',
     "        if not _is_int(t) or t in ev:", "        if not _is_int(t):"),
    ('instructed_needs_measure', 'an instructed undo also needs measure evidence, so every one is dropped (as in E7)',
     "        if e.get('kind') == 'instructed':", "        if False:"),
    ('evidence_default_instructed', 'an entry with no kind is read as instructed, not measured',
     "        kind, t = e.get('kind', 'measured'), e.get('turn')",
     "        kind, t = e.get('kind', 'instructed'), e.get('turn')"),
    ('no_provenance_check', 'exportable skips provenance_problem (G22 provenance allowlist, G23 tag, G29 world)',
     "        why = provenance_problem(pv, r.get('task'))", "        why = None"),
    ('deny_case_sensitive', 'the deny-scan is case-sensitive (a capitalised Oracle passes)',
     "    r')(?![A-Za-z0-9])', re.I)", "    r')(?![A-Za-z0-9])')"),
    ('adults_optional', 'no adult table passes every record (G14)',
     "    if not isinstance(adults, AdultTable):\n        return False, 'no sha-pinned adult-screen table (G14; fail "
     "closed)'", "    if not isinstance(adults, AdultTable):\n        return True, ''"),
    ('adults_any_verdict', 'a FAIL row passes (G14)',
     "    if any(v != ADULT_PASS for v in verdicts):", "    if False:"),
    ('adults_no_row_ok', 'a person with no row passes (G14)',
     "    verdicts = adults.rows.get(pid)", "    verdicts = adults.rows.get(pid, [ADULT_PASS])"),
    ('adults_sha_unchecked', 'the table\'s sha256 pin is not checked (G14)',
     "        if hashlib.sha256(data).hexdigest() != sha256:", "        if False:"),
    ('no_adult_check', 'export_file drops check_adults (G14)',
     "        ok_a, why_a = check_adults(rec, adults)        # G14: adults only, by the sha-pinned screen table",
     "        ok_a, why_a = True, ''"),
    # --- round 1: the reviewer's 13 survivors, with its anchors ---
    ('deny_no_truth', "'truth' is not denied", "oracle[A-Za-z0-9]*|truths?|fault", "oracle[A-Za-z0-9]*|fault"),
    ('deny_no_fault', "'fault*' is not denied", "|fault[A-Za-z0-9]*|probe", "|probe"),
    ('deny_no_probe', "'probe*' is not denied", "|probe[A-Za-z0-9]*|compensat", "|compensat"),
    ('deny_no_compensat', "'compensat*' is not denied", "|compensat[A-Za-z0-9]*'", "'"),
    ('deny_no_exploratory', "'exploratory' (FIT-D's draw) is not denied", "    r'|twins?|exploratory'",
     "    r'|twins?'"),
    ('deny_heldout_needs_underscore', "'heldout' is not denied", "held_?out[A-Za-z0-9]*'", "held_out[A-Za-z0-9]*'"),
    ('deny_skips_keys', 'the scan reads dict values but not dict keys (call-args keys pass)',
     "                scan(where, k, depth + 1)", "                pass"),
    ('deny_skips_context_content', 'the scan skips the content of assistant_context turns',
     "        if t.get('role') not in SCAN_SKIP_ROLES:", "        if t.get('role') in ('user', 'assistant', None):"),
    ('system_pin_first_turn_only', 'check_fields reads only the first turn (a later system turn is unpinned and '
     'unscanned)',
     "    for i, t in enumerate(rec.get('turns') if isinstance(rec.get('turns'), list) else []):\n"
     "        if isinstance(t, dict) and t.get('role') == 'system':",
     "    for i, t in enumerate((rec.get('turns') if isinstance(rec.get('turns'), list) else [])[:1]):\n"
     "        if isinstance(t, dict) and t.get('role') == 'system':"),
    ('adults_last_row_wins', 'only the last row of a person counts (FAIL then PASS passes)',
     "            table.setdefault(r['person_id'], []).append(r['verdict'])",
     "            table[r['person_id']] = [r['verdict']]"),
    ('adults_verdict_case_blind', "a lower-case 'pass' verdict passes",
     "    if any(v != ADULT_PASS for v in verdicts):", "    if any(v.upper() != ADULT_PASS for v in verdicts):"),
    ('instructed_ignores_family', 'the instructed list is checked on task.recovery only',
     "    kind = (task.get('family'), task.get('recovery'))", "    kind = ('recovery', task.get('recovery'))"),
    ('neg_instruction_turn', 'instruction_turn may be negative (python indexes from the end)',
     "    if not (_is_int(u) and _is_int(q) and 0 <= q < u < len(turns)):",
     "    if not (_is_int(u) and _is_int(q) and q < u < len(turns)):"),
    # --- the 5 the reviewer saw killed ---
    ('deny_no_privileged', "'privileged' is not denied", "    r'|privilege[ds]?|oracle", "    r'|oracle"),
    ('deny_person_ids_4_digits', 'person ids need 4+ digits (gen777 passes)',
     "    r'(?:dev|trn|gen)[0-9]{3,}|L[0-9]_[0-9]{3,}'", "    r'(?:dev|trn|gen)[0-9]{4,}|L[0-9]_[0-9]{3,}'"),
    ('adults_first_row_wins', 'only the first row of a person counts',
     "            table.setdefault(r['person_id'], []).append(r['verdict'])",
     "            table.setdefault(r['person_id'], [r['verdict']])"),
    ('instructed_entry_on_measured_task_ok', 'an instructed entry passes when it also carries measure numbers',
     "            why = instructed_problem(rec, e)",
     "            why = None if 'after' in e else instructed_problem(rec, e)"),
    ('world_any_with_log', 'world need not be real when the run log agrees',
     "    if world != WORLD_REAL and not (world == 'sim2' and isinstance(family, str) and family in SIM2_FAMILIES):",
     "    if world is None:"),
    # --- round 1: each deny-list prefix and suffix group (DENY_TOKENS kills them) ---
    ('deny_seed_prefixes_cut', 'run, task, episode and draw seeds are not denied',
     "    r'|(?:target|source|person|face|run|task|episode|draw)_seeds?'",
     "    r'|(?:target|source|person|face)_seeds?'"),
    ('deny_id_prefixes_cut', 'pair, group and target ids and keys are not denied',
     "    r'|(?:person|face|pair|group|target)_(?:ids?|keys?)'", "    r'|(?:person|face)_(?:ids?|keys?)'"),
    ('deny_sha_suffix_cut', 'face_sha256, state_shasum and recipe_shas are not denied',
     "_sha(?:[0-9]+|sum|s)?'", "_sha'"),
    ('deny_library_levels_cut', 'library faces L0 and L4-L9 are not denied', "|L[0-9]_[0-9]{3,}'",
     "|L[1-3]_[0-9]{3,}'"),
    ('deny_privilege_forms_cut', "'privilege' and 'privileges' are not denied", "privilege[ds]?", "privileged"),
    ('deny_twin_plural_cut', "'twins' is not denied", "    r'|twins?|exploratory'", "    r'|twin|exploratory'"),
    ('deny_gain_mm_prefix_cut', "'nosegain_mm' is not denied", "[A-Za-z0-9]*gain_mm", "gain_mm"),
    ('deny_fit_gains_cut', "'fit_gains' is not denied", "    r'|fit_gains?|", "    r'|fit_gain|"),
    # --- round 1, R1-2: a doc.restore counts as an undo ---
    ('restore_not_an_undo', 'check_undos ignores doc.restore turns (an unevidenced restore is kept)',
     "    turns = sorted(set(turns) | set(restored))            # C4: a restore counts as an undo (fail closed)",
     "    pass"),
    ('restore_turns_empty', 'restore_turns finds no restore',
     "    return sorted({e['turn'] for e in log if isinstance(e, dict) and e.get('name') == RESTORE_PRIM\n"
     "                   and _is_int(e.get('turn'))}) if isinstance(log, list) else []", "    return []"),
    ('instructed_covers_restore', 'an instructed entry also covers a doc.restore in its turn',
     "    if any(c['name'] == RESTORE_PRIM and c['turn'] == u for c in rec['server_calls']):", "    if False:"),
    # --- round 1, R1-3: the caller's system pins on every route a record takes to training ---
    ('system_pins_optional', 'no pin table: the record pins itself (the round-0 design)',
     "    why = pins_problem(system_pins)\n    if why:\n        return False, why\n",
     "    if system_pins is None and isinstance(rec.get('task'), dict) and "
     "isinstance(rec['task'].get('system'), dict):\n"
     "        system_pins = {str(rec['task']['system'].get('file')): rec['task']['system'].get('sha256')}\n"
     "    why = pins_problem(system_pins)\n    if why:\n        return False, why\n"),
    ('system_pins_unvalidated', 'a malformed pin table is used as it is',
     "        if not (isinstance(f, str) and PLAIN_NAME.fullmatch(f) and isinstance(s, str) and SHA256.fullmatch(s)):",
     "        if False:"),
    ('system_pin_unchecked', 'task.system is not compared with the pin',
     "    if pin is None or sysd['sha256'] != pin:", "    if False:"),
    ('system_pin_from_record', 'the pin is the record\'s own task.system.sha256',
     "    pin = system_pins.get(sysd['file'])", "    pin = sysd['sha256']"),
    ('system_pin_any_file', 'task.system may match the pin of another file',
     "    pin = system_pins.get(sysd['file'])",
     "    pin = sysd['sha256'] if sysd['sha256'] in system_pins.values() else None"),
    ('system_turn_any_index', 'a system turn may stand after turn 0', "            if i != 0:",
     "            if False:"),
    ('export_file_self_pins', 'export_file pins each record by its own task.system (the caller\'s pins unused)',
     "        ok_f, why_f = check_fields(rec, system_pins)   # G22: the task allowlist and the pinned system text",
     "        ok_f, why_f = check_fields(rec, (lambda s: {s.get('file'): s.get('sha256')} if isinstance(s, dict) else "
     "None)(rec['task'].get('system') if isinstance(rec.get('task'), dict) else None))"),
    ('adults_verdict_stripped', "a 'PASS ' verdict with a trailing space passes",
     "    if any(v != ADULT_PASS for v in verdicts):", "    if any(v.strip() != ADULT_PASS for v in verdicts):"),
]


def load_variant(src, name):
    """exporter.py's source (mutated or not) executed as a fresh module whose __file__ is the real exporter.py, so
    its read-only sources (make_example.py, the cheat sheets, api.json) resolve in the tree under test. No file is
    written. Its HDRI rule is the stub."""
    mod = types.ModuleType(name)
    mod.__file__ = EXPORTER
    exec(compile(src, EXPORTER, 'exec'), mod.__dict__)
    mod._RULE[:] = [NoHdriRule]
    return mod


def run_cases(mod, d, r26, views, first_only=False):
    """Every case against one module, each in its own subfolder of d: {case name: failure text} (empty: all pass).
    first_only stops at the first failing case: a mutant is killed by one (the kill table, CHARGEN_MUTANT_VERBOSE=1,
    runs them all)."""
    failed = {}
    for i, case in enumerate(CASES):
        sub = os.path.join(d, f'{i:02d}_{case.__name__}')
        os.makedirs(sub)
        try:
            case(Ctx(mod, os.path.realpath(sub), r26, views))
        except Exception as e:                       # a mutant may also crash a case: that counts as caught
            failed[case.__name__] = f'{type(e).__name__}: {str(e)[:300]}'
            if first_only:
                break
    return failed


class TempDirCase(unittest.TestCase):
    """setUp makes the test's own temp dir, points the exporter's path globals into it (the run log variable; the HDRI
    rule becomes the stub) and asserts every path lies under it; tearDown restores them and deletes the dir."""

    def setUp(self):
        self.d = os.path.realpath(tempfile.mkdtemp(prefix='cgexp-r2-', dir=TMP_ROOT))
        self._env = os.environ.get(E.RUN_LOG_ENV)
        os.environ[E.RUN_LOG_ENV] = os.path.join(self.d, 'runs.jsonl')
        self._rule = list(E._RULE)
        E._RULE[:] = [NoHdriRule]
        for p in (self.d, os.environ[E.RUN_LOG_ENV]):
            self.assertTrue(under(p, self.d), p)
        self.assertIs(E.hdri_rule(), NoHdriRule)

    def tearDown(self):
        E._RULE[:] = self._rule
        if self._env is None:
            os.environ.pop(E.RUN_LOG_ENV, None)
        else:
            os.environ[E.RUN_LOG_ENV] = self._env
        shutil.rmtree(self.d, ignore_errors=True)

    def copy_e7_views(self, stride=1):
        """E7's views copied into the test's dir (the record stays read-only), sha256-checked; None if absent. E7's
        system text beside them is copied too, and its sha256 must be E7_SYSTEM_PINS' (the views' pin source)."""
        if not os.path.isfile(E7_VIEWS):
            return None
        sys_dst = os.path.join(self.d, 'e7_system_code.txt')
        self.assertTrue(under(sys_dst, self.d), sys_dst)
        shutil.copyfile(E7_SYSTEM, sys_dst)
        with open(sys_dst, 'rb') as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), E7_SYSTEM_PINS['system_code.txt'],
                             'E7\'s system_code.txt is not the text E7_SYSTEM_PINS pins')
        dst = os.path.join(self.d, 'e7_train_code_1000.jsonl')
        shutil.copyfile(E7_VIEWS, dst)
        self.assertTrue(under(dst, self.d), dst)
        with open(dst, 'rb') as f:
            data = f.read()
        self.assertEqual(hashlib.sha256(data).hexdigest(), E7_VIEWS_SHA256, 'E7\'s train_code_1000.jsonl changed')
        views = [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]
        self.assertEqual(len(views), 1000)
        return views[::stride]

    def ctx(self, name, views=None):
        sub = os.path.join(self.d, name)
        os.makedirs(sub)
        return Ctx(E, os.path.realpath(sub), R26, views)


R26 = None


def setUpModule():
    global R26
    R26 = E.R26()


class R2Checks(TempDirCase):
    """Each case against the live exporter."""

    def test_clean_records_are_kept_with_tag_and_world(self):
        case_clean_records_kept(self.ctx('c'))

    def test_d_licence_tag(self):
        case_licence_tag(self.ctx('c'))

    def test_e_world_real_only(self):
        case_world(self.ctx('c'))

    def test_b_provenance_allowlist(self):
        case_provenance_allowlist(self.ctx('c'))

    def test_b_planted_task_fields(self):
        case_task_planted(self.ctx('c'))

    def test_task_allowlist_alone(self):
        case_task_allowlist_only(self.ctx('c'))

    def test_task_allowlist_every_level(self):
        case_task_levels(self.ctx('c'))

    def test_system_text_is_pinned(self):
        case_system_turn(self.ctx('c'))

    def test_system_pins_come_from_the_caller(self):
        case_system_pins(self.ctx('c'))

    def test_b_deny_scan_planted(self):
        case_deny_planted(self.ctx('c'))

    def test_b_deny_every_alternative(self):
        case_deny_alternatives(self.ctx('c'))

    def test_deny_scan_scope(self):
        case_deny_scope(self.ctx('c'))

    def test_f_instructed_undo(self):
        case_instructed(self.ctx('c'))

    def test_restore_counts_as_an_undo(self):
        case_restore(self.ctx('c'))

    def test_measured_undo_unchanged(self):
        case_measured_unchanged(self.ctx('c'))

    def test_g_check_adults(self):
        case_adults(self.ctx('c'))


class E7Views(TempDirCase):
    """(a) All 1,000 of E7's code views (copied into the test's dir) pass with the tag and world added."""

    def test_a_e7_code_views_pass(self):
        views = self.copy_e7_views()
        if views is None:
            self.skipTest(f'needs the 1,000 code-form training views (sha256-pinned): {E7_VIEWS} is missing (set '
                          '$CHARGEN_E7_VIEWS to the file; system_code.txt must sit beside it)')
        case_e7_views(self.ctx('c', views))


class Mutants(TempDirCase):
    """(c) Every mutant applies exactly once and fails at least one case; the unmutated copy passes them all."""

    def test_unmutated_copy_passes_every_case(self):
        src = open(EXPORTER, encoding='utf-8').read()
        views = self.copy_e7_views(E7_MUTANT_STRIDE)
        failed = run_cases(load_variant(src, 'exporter_unmutated'), os.path.join(self.d, 'base'), R26, views)
        self.assertEqual(failed, {})

    def test_every_mutant_is_killed(self):
        src = open(EXPORTER, encoding='utf-8').read()
        views = self.copy_e7_views(E7_MUTANT_STRIDE)
        stale = [m[0] for m in MUTANTS if src.count(m[2]) != 1]
        self.assertEqual(stale, [], 'mutant texts that do not occur exactly once in exporter.py')
        self.assertEqual(len({m[0] for m in MUTANTS}), len(MUTANTS))
        verbose = os.environ.get('CHARGEN_MUTANT_VERBOSE') == '1'
        rows, survivors = [], []
        for mid, what, old, new in MUTANTS:
            d = os.path.join(self.d, mid)
            self.assertTrue(under(d, self.d), d)
            failed = run_cases(load_variant(src.replace(old, new, 1), 'exporter_mutant_' + mid), d, R26, views,
                               first_only=not verbose)
            rows.append((mid, sorted(failed)))
            if not failed:
                survivors.append(mid)
        if verbose:
            print(json.dumps({'mutants': len(MUTANTS), 'killed': len(MUTANTS) - len(survivors),
                              'e7_views_per_run': len(views) if views else 0,
                              'killed_by': {m: f for m, f in rows}}, indent=1), file=sys.stderr)
        self.assertEqual(survivors, [], 'mutants no case caught')


if __name__ == '__main__':
    unittest.main()
