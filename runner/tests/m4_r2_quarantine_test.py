"""P24b: R-2 in R2 mode (ruled 16 Nov 17:4x, Q3 and Q7; p24b_exporter_r2.diff). dataengine/exporter.py's export_file
refuses a whole file when any record in it carries one R3a marker (provenance.licence_tag equal to the r3a pin,
meta.run 'r3a', meta.library identity_v21*, or a run_id whose run-log row has mode 'r3a'), and refuses every file
when runner/r3a_pins.py cannot be loaded (fail closed). A clean R2 file still exports. Plain Python, no Blender; the
records are the R2 runner's shape (proto/tests/test_exporter_r2.py's small()), written under a temp folder.
Fix round M1: the run-log marker holds in export_file's normal calling form (run_log = load_run_log(path), a dict),
with CHARGEN_RUN_LOG unset or naming an R2-only file: load_run_log keeps each row's mode.

    cd procedural-heads && CHARGEN_TEST_TMP=/var/tmp/... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \\
        runner/tests/m4_r2_quarantine_test.py
"""
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXPORTER = os.path.join(ROOT, 'design', 'primitives', 'dataengine', 'exporter.py')
PINS_FILE = os.path.join(ROOT, 'runner', 'r3a_pins.py')
MARKERS_FILE = os.path.join(ROOT, 'runner', 'r3a_markers.py')     # P24c: r3a_pins loads it by path, from its folder
TMP_ROOT = os.environ.get('CHARGEN_TEST_TMP') or None


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = load(EXPORTER, 'p24b_exporter')
PINS = load(PINS_FILE, 'p24b_r3a_pins')
R3A_TAG = 'R3a test licence'
SYS_TEXT = 'A stand-in system text for the R-2 quarantine test.'
SYS = {'file': 'system_code.txt', 'sha256': hashlib.sha256(SYS_TEXT.encode('utf-8')).hexdigest()}
PROV = {'model': 'r2-scripted-solver', 'run_id': 'r2-q-0001', 'seed': 20261116, 'world': 'real',
        'licence_tag': 'DiffLocks NC research'}


class NoR26:
    """export_example's R26 stand-in: no template or prose match (R26 is not what this file tests)."""

    @staticmethod
    def check(text):
        return []


def small(**kw):
    r = {'provenance': dict(PROV),
         'task': {'form': 'code', 'kind': 'small', 'family': 'face_delta', 'recovery': None, 'system': dict(SYS)},
         'turns': [{'role': 'user', 'content': 'Make the nose 1 mm wider.'},
                   {'role': 'assistant', 'content': '',
                    'calls': [{'name': 'python', 'args': {'code': 'cg.face.adjust_nose_width(delta_mm=1.0)'},
                               'result': {'text': '[cell 1 ok]', 'images': [], 'ok': True}}]}],
         'server_calls': [{'turn': 1, 'name': 'face.adjust_nose_width', 'args': {'delta_mm': 1.0}}],
         'undo_evidence': [],
         'meta': {'person_id': 'trn000001', 'library': 'identity_v22'}}
    for k, v in kw.items():
        r[k] = dict(r[k], **v)
    return r


class Case(unittest.TestCase):
    def setUp(self):
        self.d = os.path.realpath(tempfile.mkdtemp(prefix='p24b-r2q-', dir=TMP_ROOT))
        self.addCleanup(shutil.rmtree, self.d, True)
        self.log_path = os.path.join(self.d, 'runs.jsonl')
        self.rows = [dict(PROV, out_root=self.d, mode='r2'),
                     {'run_id': 'r3a-q-0001', 'model': 'm', 'seed': 1, 'world': 'real', 'out_root': self.d,
                      'mode': 'r3a'}]
        self.write(self.log_path, self.rows)
        env = mock.patch.dict(os.environ, {E.RUN_LOG_ENV: self.log_path})
        env.start()
        self.addCleanup(env.stop)
        self.table = os.path.join(self.d, 'adults.json')
        self.write(self.table, None, [{'person_id': 'trn000001', 'verdict': 'PASS'}])
        with open(self.table, 'rb') as f:
            self.table_sha = hashlib.sha256(f.read()).hexdigest()
        self.n = 0

    def write(self, path, rows, whole=None):
        self.assertEqual(os.path.commonpath([os.path.realpath(path), self.d]), self.d)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(whole) if whole is not None else ''.join(json.dumps(r) + '\n' for r in rows))

    def export(self, recs, mod=None):
        mod = mod or E
        self.n += 1
        p = os.path.join(self.d, f'out{self.n:03d}.jsonl')
        self.write(p, recs)
        return mod.export_file(p, NoR26, mod.load_run_log(self.log_path),
                               adults=mod.AdultTable(self.table, self.table_sha),   # this module's class (isinstance)
                               system_pins={SYS['file']: SYS['sha256']})


class TestQuarantineInExport(Case):
    def test_a_clean_r2_file_exports(self):
        out, report = self.export([small(), small()])
        self.assertEqual(len(out), 2, report)
        self.assertNotIn('refused', report)

    def test_each_marker_refuses_the_whole_file(self):
        markers = {'meta.run': small(meta={'run': 'r3a'}),
                   'meta.library': small(meta={'library': 'identity_v21'}),
                   'meta.library (a v21 variant, deep)': small(meta={'face': {'library': 'identity_v21_s075'}}),
                   'run-log row': small(provenance={'run_id': 'r3a-q-0001', 'model': 'm', 'seed': 1})}
        for name, bad in markers.items():
            out, report = self.export([small(), bad])
            self.assertEqual(out, [], name)
            self.assertTrue(report.get('refused', '').startswith('record 2: R-2: '), (name, report))
        with mock.patch.object(PINS, 'LICENCE_TAG_R3A', R3A_TAG):
            self.assertIsNotNone(PINS.quarantine_problem(small(provenance={'licence_tag': R3A_TAG})))
        tag_rec = small(provenance={'licence_tag': R3A_TAG})   # the tag marker reads the module's pin (None today):
        out, report = self.export([tag_rec])                  # exportable already refuses a tag that is not R2's
        self.assertEqual(out, [])
        self.assertIn('licence_tag', report.get('refused', ''))

    def test_the_run_log_marker_whatever_the_env_names(self):
        """M1: a record whose only marker is its run-log row (mode 'r3a') in the run log passed to
        export_file is refused with CHARGEN_RUN_LOG unset, and with it naming an R2-only file."""
        bad = small(provenance={'run_id': 'r3a-q-0001', 'model': 'm', 'seed': 1})
        r2_only = os.path.join(self.d, 'r2_only.jsonl')
        self.write(r2_only, self.rows[:1])
        for name, env in (('unset', None), ('an R2-only file', r2_only)):
            with mock.patch.dict(os.environ):
                os.environ.pop(E.RUN_LOG_ENV, None)
                if env:
                    os.environ[E.RUN_LOG_ENV] = env
                out, report = self.export([small(), bad])
                self.assertEqual(out, [], name)
                self.assertEqual(report.get('refused'), "record 2: R-2: the run_id is an R3a run's (its run-log row "
                                                        "has mode 'r3a')", name)
                out, report = self.export([small()])
                self.assertEqual(len(out), 1, (name, report))
        self.assertEqual(E.load_run_log(self.log_path)['r3a-q-0001'].get('mode'), 'r3a')    # the row keeps its mode

    def test_the_tag_marker_with_a_pinned_r3a_tag(self):
        """With LICENCE_TAG_R3A pinned and exportable's tag check patched to accept it (as a misconfigured R2 export
        would), the R-2 hunk still refuses the file on the tag alone."""
        with open(PINS_FILE, encoding='utf-8') as f:
            lines = [f'LICENCE_TAG_R3A = {R3A_TAG!r}\n' if ln.startswith('LICENCE_TAG_R3A = ') else ln for ln in f]
        src = ''.join(lines)
        self.assertEqual(src.count(f'LICENCE_TAG_R3A = {R3A_TAG!r}'), 1)
        tree = os.path.join(self.d, 'tree')
        os.makedirs(os.path.join(tree, 'runner'))
        os.makedirs(os.path.join(tree, 'design', 'primitives', 'dataengine'))
        with open(os.path.join(tree, 'runner', 'r3a_pins.py'), 'w', encoding='utf-8') as f:
            f.write(src)
        shutil.copyfile(MARKERS_FILE, os.path.join(tree, 'runner', 'r3a_markers.py'))
        shutil.copyfile(EXPORTER, os.path.join(tree, 'design', 'primitives', 'dataengine', 'exporter.py'))
        mod = load(os.path.join(tree, 'design', 'primitives', 'dataengine', 'exporter.py'), 'p24b_exporter_tag')
        rec = small(provenance={'licence_tag': R3A_TAG}, meta={'library': 'identity_v22'})
        with mock.patch.object(mod, 'LICENCE_TAG', R3A_TAG):
            out, report = self.export([rec], mod)
        self.assertEqual(out, [])
        self.assertTrue(report.get('refused', '').startswith('record 1: R-2: provenance.licence_tag'), report)
        plain = load(EXPORTER, 'p24b_exporter_plain')          # the same file, the live (unpinned) quarantine:
        with mock.patch.object(plain, 'LICENCE_TAG', R3A_TAG):   # exported, so the tag alone refused it above
            out, report = self.export([rec], plain)
        self.assertEqual(len(out), 1, report)

    def test_no_quarantine_module_refuses_every_file(self):
        tree = os.path.join(self.d, 'bare')
        os.makedirs(os.path.join(tree, 'design', 'primitives', 'dataengine'))
        shutil.copyfile(EXPORTER, os.path.join(tree, 'design', 'primitives', 'dataengine', 'exporter.py'))
        mod = load(os.path.join(tree, 'design', 'primitives', 'dataengine', 'exporter.py'), 'p24b_exporter_bare')
        out, report = self.export([small()], mod)
        self.assertEqual(out, [])
        self.assertTrue(report.get('refused', '').startswith('R-2: runner/r3a_pins.py could not be loaded'), report)

    def test_no_markers_module_refuses_every_file(self):
        """P24c: r3a_pins loads r3a_markers by path (its RUN and LICENCE_TAG); without it the quarantine cannot load,
        so the exporter refuses every file (fail closed), even a clean R2 file."""
        tree = os.path.join(self.d, 'nomarkers')
        os.makedirs(os.path.join(tree, 'runner'))
        os.makedirs(os.path.join(tree, 'design', 'primitives', 'dataengine'))
        shutil.copyfile(PINS_FILE, os.path.join(tree, 'runner', 'r3a_pins.py'))
        shutil.copyfile(EXPORTER, os.path.join(tree, 'design', 'primitives', 'dataengine', 'exporter.py'))
        mod = load(os.path.join(tree, 'design', 'primitives', 'dataengine', 'exporter.py'), 'p24c_exporter_nomarkers')
        out, report = self.export([small()], mod)
        self.assertEqual(out, [])
        self.assertTrue(report.get('refused', '').startswith('R-2: runner/r3a_pins.py could not be loaded'), report)

    def test_the_ruled_tag_refuses_while_unpinned(self):
        """P24c: r3a_markers.LICENCE_TAG (the ruled R3a tag) is a marker whatever LICENCE_TAG_R3A holds."""
        rec = small(provenance={'licence_tag': PINS.MARKERS.LICENCE_TAG})
        with mock.patch.object(PINS, 'LICENCE_TAG_R3A', None), \
                mock.patch.object(E, 'LICENCE_TAG', PINS.MARKERS.LICENCE_TAG):
            out, report = self.export([rec])
        self.assertEqual(out, [])
        self.assertTrue(report.get('refused', '').startswith('record 1: R-2: provenance.licence_tag'), report)

    def test_an_r3a_writer_record_is_refused(self):
        """A record as runner/records.py writes it in r3a (meta.run 'r3a', meta.library identity_v21, its run-log
        row mode 'r3a'), even with R2's tag: refused."""
        rec = small(provenance={'run_id': 'r3a-q-0001', 'model': 'm', 'seed': 1},
                    meta={'run': 'r3a', 'library': 'identity_v21', 'runner': {'writer_mode': 'r3a'}})
        out, report = self.export([rec])
        self.assertEqual(out, [])
        self.assertIn('R-2', report.get('refused', ''))


if __name__ == '__main__':
    unittest.main(verbosity=2)
