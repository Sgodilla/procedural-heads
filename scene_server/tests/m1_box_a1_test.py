"""m1_box.py under amendment A1, plain Python (the coordinator's ruling of 13 Nov).

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_box_a1_test.py

No box, no network, no MetaHuman data: the box calls (ssh, vastbox, subprocess) are replaced by recorders.
  Merge      A1's and the record's CODE rows replace registered rows by path; a row the PREREG does not pin is
             refused; the record replaces exactly m1_box.py (CODE) and w_laptop.npz (INPUTS) and nothing else
             (M1: the reviewer's re-pin probe and R1); repeated block names, malformed or repeated
             rows, missing files and blocks are refused; the real PREREG + A1 texts merge to 19 rows
  Registered the PREREG and A1 must hash as registered (S2); stage runs only from the m1_box.py the merged pins
             name (S3); all of it before stage writes anything
  Generator  an M file is allowed only as a MODIFIED row of A1 at its pin; an unlisted M, D, R or a wrong hash is refused
  Paths      stage, fetch and wcompare read and write only under <m1_entry>/a1/ (the tests use temporary a1 folders,
             S1); fetch and wcompare never overwrite; wcompare re-checks the reference against the staged record and
             records the reference's, the box dump's and the record's sha256 (S4); (a) steps and ecompare are refused
  RealRest   stage's gate_in rest loop (gate_rest, amendment A2's shim) on the real library gives the six registered
             INPUTS rests; the plain id alone is refused by the authority (the miss of review A2)
  Deadline   create's deadline keeps the on-box timer (deadline + 5 min) at 90 min or less (PREREG section 2)
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if os.path.dirname(os.path.dirname(HERE)) not in sys.path:
    sys.path.append(os.path.dirname(os.path.dirname(HERE)))

import m1_box as M  # noqa: E402
from testneeds import file_reason, needs_file, needs_git_object  # noqa: E402

# The M1 entry run's pre-registration and its two amendments: private decision documents, not in this repository
PREREG_DOCS = 'the pre-registration documents of the M1 entry run (a private decision record)'
needs_prereg = needs_file([M.PREREG_REL, M.A1_REL, M.A2_REL], PREREG_DOCS)

H = {k: hashlib.sha256(k.encode()).hexdigest() for k in ('a', 'b', 'c', 'd', 'e', 'f', 'w', 'x')}
PREREG = """intro
pins: CODE
```
{a}  scene_server/backend.py
{b}  scene_server/tests/m1_box.py
{c}  scene_server/tests/m1_wcross.py
```
pins: TREES
```
f2a9221a55972a2417111056f667393324701a49  mh_trial/scale
87338f62fd5a48169a3a651ad9516cd2d87f495e  mh_character
```
pins: INPUTS
```
{d}  states.json
{e}  w_laptop.npz
```
pins: NUMPY
```
{f}  numpy-2.5.4.dist-info/RECORD
```
""".format(**H)
A1 = """pins: CODE
```
{x}  scene_server/backend.py
```
pins: MODIFIED
```
{x}  mh_trial/scale/identity_spec.py
```
""".format(**H)
A2 = """pins: CODE
```
{e}  scene_server/tests/m1_wcross.py
```
""".format(**H)
RECORD = """pins: CODE
```
{w}  scene_server/tests/m1_box.py
```
pins: INPUTS
```
{w}  w_laptop.npz
```
""".format(**H)


def pins(prereg, a1, rec, a2=A2):
    """m1_box.a1_pins in the merge order PREREG, A1, A2, record (A2 is the synthetic one unless given)."""
    return M.a1_pins(prereg, a1, a2, rec)


def refused(test, fn, *a, text=''):
    with test.assertRaises(SystemExit) as cm:
        fn(*a)
    test.assertIn(text, str(cm.exception))
    return str(cm.exception)


class Merge(unittest.TestCase):
    def test_replacement_by_path_in_order(self):
        reg, code, modified, inputs = pins(PREREG, A1, RECORD)
        self.assertEqual(list(code), ['scene_server/backend.py', 'scene_server/tests/m1_box.py',
                                      'scene_server/tests/m1_wcross.py'])          # the registered order
        self.assertEqual(code, {'scene_server/backend.py': H['x'], 'scene_server/tests/m1_box.py': H['w'],
                                'scene_server/tests/m1_wcross.py': H['e']})          # A2's row
        self.assertEqual(modified, {'mh_trial/scale/identity_spec.py': H['x']})
        self.assertEqual(inputs, {'states.json': H['d'], 'w_laptop.npz': H['w']})
        self.assertEqual(sorted(reg), ['CODE', 'INPUTS', 'NUMPY', 'TREES'])

    def test_the_record_replaces_the_amendment(self):
        a1 = A1.replace(f"{H['x']}  scene_server/backend.py",
                        f"{H['x']}  scene_server/backend.py\n{H['f']}  scene_server/tests/m1_box.py")
        _, code, _, _ = pins(PREREG, a1, RECORD)
        self.assertEqual(code['scene_server/tests/m1_box.py'], H['w'])

    def test_a2_replaces_only_the_m1_wcross_row(self):
        _, code, _, _ = pins(PREREG, A1, RECORD)
        self.assertEqual(code['scene_server/tests/m1_wcross.py'], H['e'])
        a1 = A1.replace(f"{H['x']}  scene_server/backend.py",
                        f"{H['x']}  scene_server/backend.py\n{H['f']}  scene_server/tests/m1_wcross.py")
        _, code, _, _ = pins(PREREG, a1, RECORD)
        self.assertEqual(code['scene_server/tests/m1_wcross.py'], H['e'])           # A2 is merged after A1
        for extra in ('scene_server/backend.py', 'scene_server/tests/m1_box.py', 'w_laptop.npz'):
            a2 = A2.replace(f"{H['e']}  scene_server/tests/m1_wcross.py",
                            f"{H['e']}  scene_server/tests/m1_wcross.py\n{H['x']}  {extra}")
            refused(self, pins, PREREG, A1, RECORD, a2, text='amendment A2 CODE must pin exactly')
        refused(self, pins, PREREG, A1, RECORD, A2.replace('scene_server/tests/m1_wcross.py', 'scene_server/backend.py'),
                text='amendment A2 CODE must pin exactly')
        refused(self, pins, PREREG, A1, RECORD, None, text='no amendment A2')
        refused(self, pins, PREREG, A1, RECORD, A2 + f"pins: INPUTS\n```\n{H['x']}  states.json\n```\n",
                text='exactly the CODE block')
        refused(self, pins, PREREG, A1, RECORD, A2 + A2, text='appears twice')

    def test_the_reviewers_re_pin_probe_is_refused(self):
        # probe_record.py (M1): a record that also re-pins code or inputs
        for block, extra in (('CODE', 'scene_server/backend.py'), ('CODE', 'scene_server/tests/m1_wcross.py'),
                             ('INPUTS', 'states.json'), ('INPUTS', 'rest/L2_0078.f32')):
            key = 'scene_server/tests/m1_box.py' if block == 'CODE' else 'w_laptop.npz'
            rec = RECORD.replace(f"{H['w']}  {key}", f"{H['w']}  {key}\n{H['x']}  {extra}")
            refused(self, pins, PREREG, A1, rec, text=f'the A1 record {block} must pin exactly')

    @needs_prereg
    def test_a_re_pin_probe_on_the_real_texts_is_refused(self):
        with open(os.path.join(HERE, 'PREREG_m1_entry.md')) as f:
            prereg = f.read()
        with open(os.path.join(M.ROOT, M.A1_REL)) as f:
            a1 = f.read()
        evil = (f"pins: CODE\n```\n{H['w']}  scene_server/tests/m1_box.py\n{H['x']}  scene_server/backend.py\n"
                f"{H['x']}  scene_server/tests/m1_wcross.py\n```\npins: INPUTS\n```\n{H['w']}  w_laptop.npz\n"
                f"{H['x']}  states.json\n{H['x']}  rest/L2_0078.f32\n```\n")
        refused(self, pins, prereg, a1, evil, text='must pin exactly')

    def test_the_record_holds_exactly_its_two_blocks_and_rows(self):
        refused(self, pins, PREREG, A1, RECORD + f"pins: MODIFIED\n```\n{H['x']}  mh_trial/scale/x.py\n```\n",
                text='exactly the CODE and INPUTS')                                       # the reviewer's R1
        refused(self, pins, PREREG, A1, RECORD.split('pins: INPUTS')[0], text='exactly the CODE and INPUTS')
        refused(self, pins, PREREG, A1, 'pins: INPUTS' + RECORD.split('pins: INPUTS')[1],
                text='exactly the CODE and INPUTS')
        refused(self, pins, PREREG, A1, RECORD.replace(f"{H['w']}  scene_server/tests/m1_box.py\n", ''),
                text='the A1 record')                         # an empty CODE block (it swallows the INPUTS block)

    def test_a_repeated_block_name_is_refused(self):
        twice = RECORD + f"pins: INPUTS\n```\n{H['x']}  w_laptop.npz\n```\n"         # probe_record.py's rec2
        refused(self, pins, PREREG, A1, twice, text='"pins: INPUTS" appears twice')
        refused(self, pins, PREREG, A1 + A1, RECORD, text='appears twice')
        refused(self, pins, PREREG + PREREG, A1, RECORD, text='appears twice')

    def test_an_amendment_row_the_prereg_does_not_pin_is_refused(self):
        a1 = A1.replace('scene_server/backend.py', 'scene_server/new_file.py')
        refused(self, pins, PREREG, a1, RECORD, text='amendment A1 CODE: scene_server/new_file.py is not a row')

    def test_a_row_missing_from_both_the_prereg_and_the_amendment_is_refused(self):
        rec = RECORD.replace('scene_server/tests/m1_box.py', 'scene_server/tests/m1_other.py')
        refused(self, pins, PREREG, A1, rec, text='CODE must pin exactly')
        rec = RECORD.replace(f"{H['w']}  w_laptop.npz", f"{H['w']}  w_laptop.npz\n{H['w']}  extra.npz")
        refused(self, pins, PREREG, A1, rec, text='INPUTS must pin exactly')
        a1 = A1.replace(f"{H['x']}  scene_server/backend.py", f"{H['x']}  scene_server/tests/m1_other.py")
        refused(self, pins, PREREG, a1, RECORD, text='amendment A1 CODE: scene_server/tests/m1_other.py is not a row')

    def test_missing_files_and_blocks_are_refused(self):
        refused(self, pins, PREREG, None, RECORD, text='no amendment A1')
        refused(self, pins, PREREG, A1, None, text='no A1 record')
        refused(self, pins, PREREG.replace('pins: NUMPY', 'pins NUMPY'), A1, RECORD, text='no "pins: NUMPY"')
        refused(self, pins, PREREG, A1.replace('pins: MODIFIED', 'MODIFIED'), RECORD, text='exactly the CODE')
        refused(self, pins, PREREG, A1 + '\npins: INPUTS\n```\n' + H['w'] + '  w_laptop.npz\n```\n', RECORD,
                text='exactly the CODE')
        refused(self, pins, PREREG, A1, RECORD.replace('pins: INPUTS', 'INPUTS'), text='exactly the CODE and INPUTS')
        refused(self, pins, PREREG, A1, RECORD + '\npins: TREES\n```\nx  y\n```\n', text='exactly the CODE and')
        refused(self, pins, PREREG, A1, RECORD.replace('  w_laptop.npz', '  states.json'),
                text='INPUTS must pin exactly')

    def test_malformed_and_repeated_rows_are_refused(self):
        refused(self, pins, PREREG, A1.replace(H['x'] + '  scene_server', H['x'][:63] + '  scene_server'), RECORD,
                text='not a "sha256  path" row')
        refused(self, pins, PREREG, A1.replace(H['x'] + '  scene_server', H['x'].upper() + '  scene_server'),
                RECORD, text='not a "sha256  path" row')
        twice = A1.replace(f"{H['x']}  scene_server/backend.py",
                           f"{H['x']}  scene_server/backend.py\n{H['a']}  scene_server/backend.py")
        refused(self, pins, PREREG, twice, RECORD, text='pinned twice')

    def test_a_modified_row_outside_the_trees_paths_is_refused(self):
        a1 = A1.replace('mh_trial/scale/identity_spec.py', 'scene_server/backend.py')
        refused(self, pins, PREREG, a1, RECORD, text='not a file in a TREES path')
        a1 = A1.replace('mh_trial/scale/identity_spec.py', 'mh_trial/scale_other/x.py')     # a prefix, not the path
        refused(self, pins, PREREG, a1, RECORD, text='not a file in a TREES path')

    @needs_prereg
    def test_the_real_prereg_and_amendment_merge(self):
        with open(os.path.join(HERE, 'PREREG_m1_entry.md')) as f:
            prereg = f.read()
        with open(os.path.join(M.ROOT, M.A1_REL)) as f:
            a1 = f.read()
        rec = f"pins: CODE\n```\n{H['w']}  scene_server/tests/m1_box.py\n```\npins: INPUTS\n```\n{H['w']}  w_laptop.npz\n```\n"
        with open(os.path.join(M.ROOT, M.A2_REL)) as f:
            a2 = f.read()
        reg, code, modified, inputs = pins(prereg, a1, rec, a2=a2)
        regc = M.parse_rows(reg['CODE'], 'r')
        a1c = M.parse_rows(M.prereg_blocks(a1)['CODE'], 'a1')
        self.assertNotEqual(code['scene_server/tests/m1_wcross.py'], a1c['scene_server/tests/m1_wcross.py'])
        self.assertEqual(code['scene_server/tests/m1_wcross.py'],
                         M.sha_file(os.path.join(M.ROOT, 'scene_server/tests/m1_wcross.py')))   # A2's row wins
        self.assertEqual(len(code), 19)
        changed = sorted(p for p in code if code[p] != regc[p])
        self.assertEqual(changed, sorted(['scene_server/backend.py', 'scene_server/digest.py', 'scene_server/wire.py',
                                          'scene_server/worker.py', 'scene_server/tests/m0_common.py',
                                          'scene_server/tests/m0_face_test.py', 'scene_server/tests/m1_wcross.py',
                                          'scene_server/tests/m1_box.py', 'design/primitives/e2_face/e2lib.py',
                                          'design/primitives/e2_face/e2_inverse.py']))
        self.assertEqual(sorted(modified), ['mh_trial/scale/anchors_spec.py', 'mh_trial/scale/identity_spec.py'])
        self.assertEqual(inputs['w_laptop.npz'], H['w'])
        self.assertEqual(len(inputs), 14)


def real_texts():
    with open(os.path.join(M.ROOT, M.PREREG_REL)) as f:
        prereg = f.read()
    with open(os.path.join(M.ROOT, M.A1_REL)) as f:
        a1 = f.read()
    with open(os.path.join(M.ROOT, M.A2_REL)) as f:
        a2 = f.read()
    return prereg, a1, a2


def record_for(m1_box_sha):
    return (f"pins: CODE\n```\n{m1_box_sha}  scene_server/tests/m1_box.py\n```\n"
            f"pins: INPUTS\n```\n{H['w']}  w_laptop.npz\n```\n")


class Stop(Exception):
    pass


class Registered(unittest.TestCase):
    @needs_prereg
    def test_the_hard_coded_hashes_are_the_files_in_the_tree(self):
        prereg, a1, a2 = real_texts()
        self.assertEqual(M.sha_text(prereg), M.PREREG_SHA256)
        self.assertEqual(M.sha_text(a1), M.A1_SHA256)
        self.assertEqual(M.sha_text(a2), M.A2_SHA256)
        M.check_registered(prereg, a1, a2)

    @needs_prereg
    def test_another_prereg_or_amendment_is_refused(self):
        prereg, a1, a2 = real_texts()
        refused(self, M.check_registered, prereg + ' ', a1, a2, text='PREREG_m1_entry.md: sha256')
        refused(self, M.check_registered, prereg, a1.replace('pins: MODIFIED', 'pins: MODIFIED '), a2,
                text='amendment_2026-11-13.md: sha256')
        refused(self, M.check_registered, prereg, None, a2, text='missing')
        refused(self, M.check_registered, prereg, a1, a2 + ' ', text='_A2.md: sha256')
        refused(self, M.check_registered, prereg, a1, None, text='_A2.md: sha256 missing')

    def test_check_self(self):
        me = M.sha_file(os.path.abspath(M.__file__))
        M.check_self({M.SELF_REL: me})
        refused(self, M.check_self, {M.SELF_REL: H['w']}, text='not the merged pin')
        refused(self, M.check_self, {}, text='not the merged pin')

    def stage_with(self, prereg, a1, a2, rec):
        d = tempfile.mkdtemp(prefix='m1box-')
        self.addCleanup(shutil.rmtree, d, True)
        with mock.patch.object(M, 'read_texts', return_value=('0' * 40, prereg, a1, a2, rec)), \
                mock.patch.multiple(M, A1D=d, UP=f'{d}/upload', BOXD=f'{d}/box', REF=f'{d}/w_laptop.npz'), \
                mock.patch.object(M.os, 'makedirs', side_effect=Stop) as mk, \
                mock.patch.object(M.subprocess, 'Popen') as po, contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                M.stage('DRYRUN')
                reached = False
            except Stop:
                reached = True
        self.assertEqual(os.listdir(d), [])
        po.assert_not_called()
        return reached, mk, out.getvalue()

    @needs_prereg
    def test_stage_checks_everything_before_its_first_write(self):
        prereg, a1, a2 = real_texts()
        me = M.sha_file(os.path.abspath(M.__file__))
        reached, _, out = self.stage_with(prereg, a1, a2, record_for(me))
        self.assertTrue(reached)                                     # the first write comes after every check
        self.assertIn('A1 record sha256 (compare with the registered value): ' + M.sha_text(record_for(me)), out)
        for bad, text in (((prereg, a1, a2, record_for(H['w'])), 'not the merged pin'),              # S3
                          ((prereg, a1.replace('## 1.', '## 1 .'), a2, record_for(me)), 'is not the registered'),
                          ((prereg + '\n', a1, a2, record_for(me)), 'is not the registered'),       # S2
                          ((prereg, a1, a2.replace('## 1.', '## 1 .'), record_for(me)), 'is not the registered'),
                          ((prereg, a1, None, record_for(me)), 'no amendment A2'),
                          ((prereg, a1, a2, record_for(me) + record_for(me)), 'appears twice')):       # M1
            with self.assertRaises(SystemExit) as cm:
                self.stage_with(*bad)
            self.assertIn(text, str(cm.exception))


class Generator(unittest.TestCase):
    def setUp(self):
        self.tree = tempfile.mkdtemp(prefix='m1box-')
        self.addCleanup(shutil.rmtree, self.tree, True)
        os.makedirs(os.path.join(self.tree, 'mh_trial/scale'))
        with open(os.path.join(self.tree, 'mh_trial/scale/identity_spec.py'), 'w') as f:
            f.write('x')
        self.mod = {'mh_trial/scale/identity_spec.py': hashlib.sha256(b'x').hexdigest()}

    def test_added_files_and_a_modified_row_at_its_pin_pass(self):
        bad, added = M.generator_problems(['A\tmh_trial/scale/new.py', 'M\tmh_trial/scale/identity_spec.py'],
                                          self.mod, self.tree)
        self.assertEqual((bad, added), ([], ['mh_trial/scale/new.py']))

    def test_an_unlisted_m_is_refused(self):
        bad, _ = M.generator_problems(['M\tmh_trial/scale/anchors_spec.py'], self.mod, self.tree)
        self.assertEqual(len(bad), 1)
        self.assertIn('not a MODIFIED row', bad[0])

    def test_a_modified_row_at_another_hash_is_refused(self):
        with open(os.path.join(self.tree, 'mh_trial/scale/identity_spec.py'), 'w') as f:
            f.write('y')
        bad, _ = M.generator_problems(['M\tmh_trial/scale/identity_spec.py'], self.mod, self.tree)
        self.assertEqual(len(bad), 1)
        self.assertIn('is not its MODIFIED pin', bad[0])
        os.remove(os.path.join(self.tree, 'mh_trial/scale/identity_spec.py'))
        bad, _ = M.generator_problems(['M\tmh_trial/scale/identity_spec.py'], self.mod, self.tree)
        self.assertIn('MISSING', bad[0])

    def test_deleted_renamed_and_type_changes_are_refused_even_for_a_modified_row(self):
        for ln in ('D\tmh_trial/scale/identity_spec.py', 'R100\tmh_trial/scale/a.py\tmh_trial/scale/b.py',
                   'T\tmh_trial/scale/identity_spec.py'):
            bad, added = M.generator_problems([ln], self.mod, self.tree)
            self.assertEqual((len(bad), added), (1, []), ln)


class Paths(unittest.TestCase):
    def test_every_a1_path_is_under_a1(self):
        a1 = M.M1D + '/a1'
        self.assertEqual(M.A1D, a1)
        for p in (M.UP, M.BOXD, M.REF, M.UP + '_dryrun'):
            self.assertTrue(p.startswith(a1 + '/'), p)
        for registered in (f'{M.M1D}/upload', f'{M.M1D}/box', f'{M.M1D}/w_laptop.npz'):
            self.assertNotIn(registered, (M.UP, M.BOXD, M.REF))

    def tmp_a1(self):
        d = tempfile.mkdtemp(prefix='m1box-')
        self.addCleanup(shutil.rmtree, d, True)
        return mock.patch.multiple(M, A1D=d, UP=f'{d}/upload', BOXD=f'{d}/box', REF=f'{d}/w_laptop.npz'), d

    def wcompare_tree(self, d, ref=b'ref', pin=None):
        rp = f'{d}/upload/code_tree/{M.A1_RECORD_REL}'
        os.makedirs(os.path.dirname(rp))
        with open(rp, 'w') as f:
            f.write(f"pins: CODE\n```\n{H['w']}  scene_server/tests/m1_box.py\n```\npins: INPUTS\n```\n"
                    f"{pin or hashlib.sha256(b'ref').hexdigest()}  w_laptop.npz\n```\n")
        with open(f'{d}/w_laptop.npz', 'wb') as f:
            f.write(ref)
        os.makedirs(f'{d}/box/wcross')
        with open(f'{d}/box/wcross/w_box.npz', 'wb') as f:
            f.write(b'box')
        return rp

    def test_wcompare_reads_and_writes_only_a1_and_records_its_inputs(self):
        p, d = self.tmp_a1()                                        # S1: temporary a1 paths only
        calls = []
        with p, mock.patch.object(M.subprocess, 'run', side_effect=lambda a, **k: calls.append(a) or
                                  mock.Mock(returncode=0)), contextlib.redirect_stdout(io.StringIO()):
            rp = self.wcompare_tree(d)
            self.assertEqual(M.wcompare(), 0)
        args = calls[0]
        self.assertEqual(args[args.index('--ref') + 1], f'{d}/w_laptop.npz')
        self.assertEqual(args[args.index('--box') + 1], f'{d}/box/wcross/w_box.npz')
        self.assertEqual(args[args.index('--out') + 1], f'{d}/box/wcross/w_result.json')
        self.assertTrue(args[3].startswith(f'{d}/upload/code_tree/'))
        with open(f'{d}/box/wcross/wcompare_inputs.json') as f:
            side = json.load(f)
        self.assertEqual((side['ref_sha256'], side['box_sha256']),
                         (hashlib.sha256(b'ref').hexdigest(), hashlib.sha256(b'box').hexdigest()))
        self.assertEqual(side['a1_record_sha256'], M.sha_file(rp))
        with p, mock.patch.object(M.subprocess, 'run') as run:
            refused(self, M.wcompare, text='nothing is overwritten')     # the sidecar exists now
            os.remove(f'{d}/box/wcross/wcompare_inputs.json')
            open(f'{d}/box/wcross/w_result.json', 'w').close()
            refused(self, M.wcompare, text='nothing is overwritten')
            run.assert_not_called()

    def test_wcompare_rechecks_the_reference(self):
        for kw, text in (({'ref': b'rewritten'}, "not the A1 record's"), ({'pin': H['x']}, "not the A1 record's")):
            p, d = self.tmp_a1()
            with p, mock.patch.object(M.subprocess, 'run') as run:
                self.wcompare_tree(d, **kw)
                refused(self, M.wcompare, text=text)
                run.assert_not_called()
                self.assertFalse(os.path.exists(f'{d}/box/wcross/wcompare_inputs.json'))
        p, d = self.tmp_a1()
        with p, mock.patch.object(M.subprocess, 'run') as run:
            refused(self, M.wcompare, text='no staged A1 record')
            self.wcompare_tree(d)
            os.remove(f'{d}/box/wcross/w_box.npz')
            refused(self, M.wcompare, text='no box dump')
            run.assert_not_called()

    def test_fetch_writes_only_a1_and_never_overwrites(self):
        p, d = self.tmp_a1()
        with p, mock.patch.object(M, 'ssh', return_value='') as ssh, mock.patch.object(M, 'vb') as vb, \
                mock.patch.object(M.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            M.fetch()
            self.assertEqual(vb.call_args.args[2], f'{d}/box/m1_results.tgz')
            self.assertEqual(run.call_args.args[0][-1], f'{d}/box')
            open(f'{d}/box/m1_results.tgz', 'w').close()
            ssh.reset_mock()
            refused(self, M.fetch, text='already holds a fetch')
            ssh.assert_not_called()

    def test_a_steps_and_ecompare_are_refused(self):
        with mock.patch.object(M, 'ssh') as ssh:
            for s in ('rest', 'rig', 'asm', 'entry', ''):
                refused(self, M.step, s, text='re-runs gate (b) only')
                refused(self, M.main, ['m1_box.py', 'start', s] if s else ['m1_box.py', 'start'],
                        text='re-runs gate (b) only')
            ssh.assert_not_called()
            refused(self, M.ecompare, text='ecompare is refused')
            refused(self, M.main, ['m1_box.py', 'ecompare'], text='ecompare is refused')
        with mock.patch.object(M, 'ssh', return_value='ok') as ssh, contextlib.redirect_stdout(io.StringIO()):
            for s in M.A1_BOX_STEPS:
                M.step(s)
            self.assertEqual(len(ssh.call_args_list), len(M.A1_BOX_STEPS))

    @needs_prereg
    @needs_git_object('c5b7cdc', 'the commit that holds the M1 entry pre-registration (private history)')
    def test_stage_refuses_before_writing_anything(self):
        p, d = self.tmp_a1()
        with p, mock.patch.object(M, 'A1_RECORD_REL', 'scene_server/tests/no_such_record.md'):
            refused(self, M.stage, 'DRYRUN', text='no A1 record')
            refused(self, M.stage, 'c5b7cdc', text='no amendment A1')       # the PREREG's own commit: no A1 there
        self.assertEqual(os.listdir(d), [])


REST_CHILD = r"""
import json, os, sys
root, tests = sys.argv[1], sys.argv[2]
for p in ('mh_makeup', 'mh_hair', 'mh_trial/blender', 'mh_trial/scale'):
    sys.path.insert(0, os.path.join(root, p))
sys.path.insert(0, tests)
sys.path.insert(0, os.path.join(root, 'scene_server'))
import backend as B, m1_wcross as WX, m1_box as M
import facelib as FL
fa = B.FaceAuthority(lib=M.MHLIB, e2out=M.E2OUT)
out = {'keys': {face: M.gate_rest(fa, WX, face).key for _, face, _ in M.FACES}}
try:
    fa.evaluate({'load': M.FACES[0][1], 'start': None, 'fit': None, 'mix': {}, 'sum': {}})
    out['plain'] = 'evaluated'
except FL.FaceLibraryError as e:
    out['plain'] = 'refused: ' + str(e)[:80]
try:
    M.gate_rest(fa, WX, 'L2_0001')
    out['unlisted'] = 'evaluated'
except SystemExit as e:
    out['unlisted'] = 'refused: ' + str(e)[:80]
print('@@REST@@' + json.dumps(out))
"""


class RealRest(unittest.TestCase):
    """stage's gate_in rest loop (gate_rest) on the real library: the review of A2's MUST. A child process at one BLAS
    thread (as stage sets it), the working tree's authority, the MetaHuman library on D: (nothing is written)."""

    def test_gate_rest_on_the_real_library_gives_the_registered_rests(self):
        why = '; '.join(r for r in (file_reason(os.path.join(M.MHLIB, 'face_model_presets.npz'), 'the MetaHuman library'),
                                    file_reason(M.PREREG_REL, PREREG_DOCS)) if r)
        if why:
            self.skipTest(why)
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        for k in ('OPENBLAS_CORETYPE', 'NPY_DISABLE_CPU_FEATURES', 'NPY_ENABLE_CPU_FEATURES'):
            env.pop(k, None)
        r = subprocess.run([sys.executable, '-I', '-B', '-c', REST_CHILD, M.ROOT, HERE], capture_output=True, text=True,
                           env=env, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        out = json.loads(r.stdout.split('@@REST@@', 1)[1])
        with open(os.path.join(M.ROOT, M.PREREG_REL)) as f:
            inputs = M.parse_rows(M.prereg_blocks(f.read())['INPUTS'], 'PREREG INPUTS')
        want = {face: inputs[f'rest/{face}.f32'] for _, face, _ in M.FACES}
        self.assertEqual(len(want), 6)
        self.assertEqual(out['keys'], want)                     # every gate rest is the registered one
        self.assertIn('refused: a loaded face is named', out['plain'])     # the miss the shim closes
        self.assertIn('refused: plain load id', out['unlisted'])


class Deadline(unittest.TestCase):
    def test_create_keeps_the_on_box_timer_at_90_min_or_less(self):
        with mock.patch.object(M, 'vb') as vb:
            self.assertEqual(M.main(['m1_box.py', 'create']), 0)
        args = vb.call_args.args
        self.assertEqual(args[0], 'create')
        minutes = int(args[args.index('--deadline-min') + 1])
        self.assertEqual(minutes, 85)
        self.assertLessEqual(minutes + 5, 90)                     # vastbox: on-box timer = deadline + 5 min
        self.assertEqual(args[args.index('--max-dph') + 1], '0.6')
        self.assertEqual(args[args.index('--gpu') + 1], 'RTX 4090')


if __name__ == '__main__':
    unittest.main(verbosity=2)
