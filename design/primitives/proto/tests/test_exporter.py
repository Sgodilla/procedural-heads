"""Rules review 2 R6: the training exporter (dataengine/exporter.py).

- A stamp is found at any depth: in a list of stamped records, under a nested key, on any JSONL line.
- An allowlist, not an opt-out stamp: only runner output whose every record has a provenance record (model, run_id,
  seed) from a model that is not Claude is exportable; prose, Markdown, broken JSON and bare values are refused.
  Since rules review 3 item 10 (the spec agent's exporter, 19:14) the provenance must also match the runner's run log
  (run_id, model, seed) and the file must lie under that run's out_root; no run log, no export.
- Only the fields in TRAIN_FIELDS of a record enter training data; the others are left out and named.
- Spec v3.2 S73: every record carries the server's call log (server_calls: turn, name, args), written by the runner;
  undos and HDRIs are read from it only, and a record without it is refused.
- R26 reads api.json's docs and the library docstrings as well as the cheat sheets and skills.md.
- R2 plan v2 (TS2; the R2 checks themselves are in test_exporter_r2.py): every record here carries what the R2
  exporter needs: provenance with world 'real' and the licence tag (also in the run log's row), a task inside the
  G22 allowlist whose system text is pinned by the caller's table (PINS, passed as system_pins), and
  meta.person_id with a PASS row in a sha-pinned adult table (G14).
The files are written to a temporary directory (under CHARGEN_TEST_TMP when that is set), never to the design folder;
setUp points the run log variable into it and asserts that every path it writes lies under it.
"""
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

from common import HERE

_D = os.path.join(HERE, 'dataengine')
while _D in sys.path:
    sys.path.remove(_D)
sys.path.insert(0, _D)
import exporter as E  # noqa: E402

PROV = {'model': 'qwen3.8-27b', 'run_id': 'e7-0001', 'seed': 7, 'world': 'real', 'licence_tag': 'DiffLocks NC research'}
ORIGINAL = 'Purple harbour lanterns drift over quiet basalt steps tonight while gulls argue softly.'
TASK = {'form': 'code', 'kind': 'small', 'family': 'face_delta', 'recovery': None,
        'system': {'file': 'system_code.txt', 'sha256': hashlib.sha256(b'stand-in system text').hexdigest()}}
PINS = {'system_code.txt': TASK['system']['sha256']}   # the caller's system pins (G22; TS2 round 1)
TMP_ROOT = os.environ.get('CHARGEN_TEST_TMP') or None


def under(path, d):
    return os.path.commonpath([os.path.realpath(path), d]) == d


def rec(**kw):
    """One runner record. server_calls is the server's own call log, as the runner writes it for every record (S73:
    turn = index into turns, name, args): one logged primitive call for the one cell."""
    r = {'provenance': dict(PROV), 'task': json.loads(json.dumps(TASK)),
         'turns': [{'thought': ORIGINAL,
                    'calls': [{'name': 'python', 'args': {'code': 'cg.face.adjust_nose_width(delta_mm=1.0)'},
                               'result': {'text': 'ok', 'images': [], 'ok': True}}]}],
         'server_calls': [{'turn': 0, 'name': 'face.adjust_nose_width', 'args': {'delta_mm': 1.0}}],
         'meta': {'person_id': 'trn000001'}}
    r.update(kw)
    return r


class Exporter(unittest.TestCase):
    def setUp(self):
        self.d = os.path.realpath(tempfile.mkdtemp(prefix='cgexp-', dir=TMP_ROOT))
        self.logp = os.path.join(self.d, 'runs.jsonl')
        self.tablep = os.path.join(self.d, 'adults.jsonl')
        self._env = os.environ.get(E.RUN_LOG_ENV)
        os.environ[E.RUN_LOG_ENV] = self.logp
        for p in (self.d, self.logp, self.tablep, os.environ[E.RUN_LOG_ENV]):
            self.assertTrue(under(p, self.d), p)
        with open(self.logp, 'w') as f:
            f.write(json.dumps(dict(PROV, out_root=self.d)) + '\n')
        self.log = E.load_run_log(self.logp)
        with open(self.tablep, 'w') as f:
            f.write(json.dumps({'person_id': 'trn000001', 'verdict': E.ADULT_PASS}) + '\n')
        with open(self.tablep, 'rb') as f:
            self.adults = E.AdultTable(self.tablep, hashlib.sha256(f.read()).hexdigest())
        self.assertIsNone(self.adults.problem)

    def tearDown(self):
        if self._env is None:
            os.environ.pop(E.RUN_LOG_ENV, None)
        else:
            os.environ[E.RUN_LOG_ENV] = self._env
        shutil.rmtree(self.d, ignore_errors=True)

    def put(self, name, obj=None, text=None):
        p = os.path.join(self.d, name)
        self.assertTrue(under(p, self.d), p)
        with open(p, 'w', encoding='utf-8') as f:
            f.write(text if text is not None else json.dumps(obj))
        return p

    def assertRefused(self, p):
        self.assertTrue(E.stamped(p), p)
        ok, why = E.exportable(p, self.log)
        self.assertFalse(ok, p)
        self.assertEqual(E.export_file(p, None, self.log, adults=self.adults, system_pins=PINS)[0], [])

    def test_stamp_in_a_list_of_records(self):
        self.assertRefused(self.put('list.json', [rec(), dict(rec(), not_for_training=True)]))
        self.assertRefused(self.put('list1.json', [{'not_for_training': True, 'turns': []}]))   # the review's probe

    def test_nested_stamp(self):
        self.assertRefused(self.put('nested.json', rec(meta={'not_for_training': True})))
        self.assertRefused(self.put('deep.json', rec(meta={'a': [{'b': {'not_for_training': False}}]})))
        r = rec()
        r['turns'][0]['calls'][0]['result']['text'] = 'x TEST ONLY, never export to training x'
        self.assertRefused(self.put('text_stamp.json', r))
        self.assertTrue(E.has_stamp(json.loads('[' * 70 + ']' * 70)))          # too deep counts as stamped

    def test_stamp_on_any_jsonl_line(self):
        lines = [json.dumps(rec()), json.dumps(rec()), json.dumps(dict(rec(), not_for_training=True))]
        self.assertRefused(self.put('runs.jsonl', text='\n'.join(lines) + '\n'))
        self.assertRefused(self.put('one.jsonl', text=json.dumps({'not_for_training': True, 'turns': []}) + '\n'))
        clean = self.put('clean.jsonl', text='\n'.join(lines[:2]) + '\n')
        self.assertFalse(E.stamped(clean))
        self.assertEqual(E.exportable(clean, self.log), (True, ''))

    def test_only_runner_output_with_provenance_is_exportable(self):
        L = self.log
        ok_path = self.put('ok.json', rec())
        self.assertEqual(E.exportable(ok_path, L), (True, ''))
        self.assertEqual(E.exportable(self.put('ok_list.json', [rec(), rec()]), L), (True, ''))
        no_prov = rec()
        del no_prov['provenance']
        self.assertFalse(E.exportable(self.put('noprov.json', no_prov), L)[0])
        self.assertFalse(E.exportable(self.put('one_missing.json', [rec(), no_prov]), L)[0])
        for bad in ({'model': 'qwen', 'run_id': 'r'}, {'model': ' ', 'run_id': 'r', 'seed': 1},
                    {'model': 'qwen', 'run_id': 'r', 'seed': True}, {'model': 'qwen', 'run_id': 3, 'seed': 1}, 'qwen'):
            self.assertFalse(E.exportable(self.put('bad.json', rec(provenance=bad)), L)[0], bad)
        for m in ('claude-opus-5-5', 'Anthropic API', 'sonnet 4', 'fable'):
            ok, why = E.exportable(self.put('claude.json', rec(provenance=dict(PROV, model=m))), L)
            self.assertFalse(ok, m)
            self.assertIn('Claude', why)
        for name, text in (('notes.md', 'a thought'), ('notes.txt', 'a thought'), ('broken.json', '{"provenance": '),
                           ('values.json', '[1, 2]'), ('empty.json', '[]'), ('mixed.jsonl', json.dumps(rec()) + '\n7\n')):
            self.assertFalse(E.exportable(self.put(name, text=text), L)[0], name)
        # rules review 3 item 10: self-declared provenance is not enough
        self.assertFalse(E.exportable(ok_path, {})[0])                                       # no run log
        for pv in (dict(PROV, run_id='e7-9999'), dict(PROV, model='qwen3.8-9b'), dict(PROV, seed=8)):
            self.assertFalse(E.exportable(self.put('forged.json', rec(provenance=pv)), L)[0], pv)
        other = os.path.realpath(tempfile.mkdtemp(prefix='cgexp-out-', dir=TMP_ROOT))
        try:
            p = os.path.join(other, 'ok.json')
            with open(p, 'w') as f:
                json.dump(rec(), f)
            self.assertFalse(E.exportable(p, L)[0])                                           # outside out_root
        finally:
            shutil.rmtree(other, ignore_errors=True)

    def test_only_allowlisted_fields_enter_training_data(self):
        r = rec(stats={'n': 1}, judgement='a judge model said good', reward=0.9, rendered_text='...')
        r['turns'][0]['label'] = 'a label'
        r['turns'][0]['calls'][0]['result']['judge_note'] = 'x'
        r['turns'][0]['calls'][0]['score'] = 1
        r['turns'].append('not an object')
        p = self.put('fields.json', r)
        self.assertEqual(E.exportable(p, self.log), (True, ''))
        out, report = E.export_file(p, E.R26(), self.log, adults=self.adults, system_pins=PINS)
        self.assertEqual(len(out), 1, report)
        v = out[0]
        self.assertEqual(set(v), {'provenance', 'task', 'turns'})
        self.assertEqual(len(v['turns']), 1)
        self.assertEqual(set(v['turns'][0]), {'thought', 'calls'})
        self.assertEqual(set(v['turns'][0]['calls'][0]), {'name', 'args', 'result'})
        self.assertEqual(set(v['turns'][0]['calls'][0]['result']), {'text', 'images', 'ok'})
        self.assertTrue({'stats', 'judgement', 'reward', 'rendered_text', 'meta', 'turns[].label', 'turns[]',
                         'turns[].calls[].score', 'turns[].calls[].result.judge_note'} <= set(report['dropped_fields']),
                        report)
        for k in E.TRAIN_FIELDS['record'] + E.TRAIN_FIELDS['turn']:
            self.assertFalse(re.search(r'judge|reward|label|stats', k), k)

    def test_r26_reads_api_docs_and_library_docstrings(self):
        r = E.R26()
        self.assertTrue({'api.json', 'library docstrings', 'cheatsheet.txt', 'skills.md'} <= set(r.prose.values()))
        self.assertEqual(r.check(ORIGINAL), [])
        for src in (E.api_doc_texts(), E.docstring_texts()):
            text = next(t for t in src if len(E.words(t)) >= 12)
            self.assertTrue(r.check('So ' + text), text[:60])
        doc = next(t for t in E.docstring_texts() if len(E.words(t)) >= 12)
        copied = rec()
        copied['turns'][0]['thought'] = 'Now ' + doc
        commented = rec()
        commented['turns'][0]['calls'][0]['args']['code'] += '  # wider'
        p = self.put('three.jsonl', text='\n'.join(json.dumps(x) for x in (rec(), copied, commented)) + '\n')
        out, report = E.export_file(p, r, self.log, adults=self.adults, system_pins=PINS)
        self.assertEqual(len(out), 1, report)
        self.assertEqual(report['r26_dropped'], 2)
        self.assertIn('comment_in_cell', {k for k, _ in report['matches']})

    def test_a_record_without_the_server_call_log_is_refused(self):
        """Spec v3.2 S73 (rules review 3 R3-2 / R3-10): undos and HDRIs are read from the server's call log only, so a
        record without rec['server_calls'] (or with one that is not a list) is refused, whatever its cells say; the
        file's other records still export. With the log, the log decides: an undo the cell text hides is found."""
        no_log = rec()
        del no_log['server_calls']
        for r in (no_log, rec(server_calls=None), rec(server_calls={'turn': 0, 'name': 'doc.undo'})):
            self.assertFalse(E.check_undos(r)[0], r.get('server_calls'))
            self.assertFalse(E.check_hdris(r)[0], r.get('server_calls'))
        self.assertEqual(E.check_undos(rec()), (True, ''))
        self.assertEqual(E.check_hdris(rec()), (True, ''))
        p = self.put('two.jsonl', text='\n'.join(json.dumps(x) for x in (rec(), no_log)) + '\n')
        self.assertEqual(E.exportable(p, self.log), (True, ''))          # the file passes; the record is dropped
        out, report = E.export_file(p, E.R26(), self.log, adults=self.adults, system_pins=PINS)
        self.assertEqual(len(out), 1, report)
        self.assertEqual((report['records'], report['undo_dropped'] + report['hdri_dropped']), (2, 1), report)
        self.assertIn('server call log', ' '.join(why for _, why in report['matches']))
        hidden = rec(server_calls=[{'turn': 0, 'name': 'doc.undo', 'args': {'cells': 1}}])
        hidden['turns'][0]['calls'][0]['args']['code'] = 'getattr(cg.doc, "un" + "do")(cells=1)'
        self.assertFalse(E.check_undos(hidden)[0])                        # a logged undo with no evidence

    def test_a_server_call_log_entry_that_cannot_be_read_is_refused(self):
        """Rules review 3 verify pass (proto follow-up) §5: every entry of server_calls must be an object with a str
        name and an int turn (JSON true is not an int). Any other entry refuses the record, in check_undos and
        check_hdris alike (fail closed); before, such entries were skipped and the record passed. A well-formed log
        still passes, and in a file only the bad record is dropped."""
        good = {'turn': 0, 'name': 'face.adjust_nose_width', 'args': {'delta_mm': 1.0}}
        bad = {'not an object': 'doc.undo', 'a list': ['doc.undo', 0], 'null': None, 'a number': 7,
               'undo, turn as a string': {'turn': '0', 'name': 'doc.undo', 'args': {'cells': 1}},
               'undo, no turn': {'name': 'doc.undo', 'args': {'cells': 1}},
               'undo, turn null': {'turn': None, 'name': 'doc.undo'},
               'undo, turn a float': {'turn': 0.0, 'name': 'doc.undo'},
               'undo, turn true': {'turn': True, 'name': 'doc.undo'},
               'no name': {'turn': 0, 'args': {'delta_mm': 1.0}},
               'name not a string': {'turn': 0, 'name': ['doc.undo']},
               'set_hdri entry not an object': 'env.set_hdri',
               'set_hdri, turn as a string': {'turn': '0', 'name': 'env.set_hdri', 'args': {'hdri_id': 'x'}}}
        for what, e in bad.items():
            for log in ([e], [good, e], [e, good]):
                r = rec(server_calls=log)
                ok_u, why_u = E.check_undos(r)
                ok_h, why_h = E.check_hdris(r, {})
                self.assertFalse(ok_u, (what, log))
                self.assertFalse(ok_h, (what, log))
                self.assertIn('server call log', why_u + ' ' + why_h, (what, why_u, why_h))
        self.assertEqual(E.check_undos(rec()), (True, ''))
        self.assertEqual(E.check_hdris(rec(), {}), (True, ''))
        self.assertEqual(E.check_undos(rec(server_calls=[])), (True, ''))
        p = self.put('shape.jsonl', text='\n'.join(json.dumps(x) for x in (rec(), rec(server_calls=[good, 'doc.undo'])))
                     + '\n')
        self.assertEqual(E.exportable(p, self.log), (True, ''))
        out, report = E.export_file(p, E.R26(), self.log, adults=self.adults, system_pins=PINS)
        self.assertEqual(len(out), 1, report)
        self.assertEqual((report['records'], report['undo_dropped'] + report['hdri_dropped']), (2, 1), report)


if __name__ == '__main__':
    unittest.main()
