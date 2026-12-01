"""r2/tests/test_no_e7.py (package TS3, gate G28 mechanism): no r2 process imports or path-loads E7's code or inputs.

A fresh `python -I -B` child with an audit hook installed before any import imports every r2 entry point
(r2.ENTRY_POINTS) and runs the 10-task dry build (r2.drive.build_dry: 8 small tasks and 2 full episodes on Sim2) in the
test's temp folder, in dev mode (the tree r2/ sits in) and in test mode on a snapshot r2_inputs.make() writes into the
temp folder. The parent then asserts, with its own checks (r2_testlib.e7_hits, not r2_inputs'): no sys.modules file
lies under design/primitives/e7/ or wp2/e7_inputs_v3.3*; 'e7_inputs' is not loaded; no sys.path entry points into an
E7 snapshot; no opened path is E7's; r2_inputs.problems() is empty; every write the child process made (r2_testlib's
write log, which sees the child itself, not the processes it starts) lies under the test's temp folder, and so does
every write of the test's own process; the tree's design/primitives (r2/ included) and the snapshot did not change
while the child ran (r2_testlib's listings, which also catch the processes the child starts). The records' only key
named not_for_training is their top-level stamp (summary()'s field is 'trainable'). In test mode also: no file of the
live tree except r2/'s own is opened, and every snapshot file opened is in its manifest (FILES covers the build). Red
children show the checks fire: one opens e7/make_tasks.py, one imports it (E7_INPUTS = a temp copy of E7's inputs),
one points r2 at E7's own snapshot folder, one at E7's files under a new manifest (refused by E7's api.json md5).
In-process red tests plant fake E7 modules and sys.path entries, tamper with snapshots, and ask make() to snapshot
E7's inputs.

    R2_TEST_TMP=<an ext4 folder> nice -n 19 ~/venvs/chargen-model/bin/python -I -B \\
        design/primitives/r2/tests/test_no_e7.py [--shuffle SEED] [--split] [-k PATTERN]
The two build tests take minutes on a loaded laptop: run them under the shared heavy-run lock. Their builds wait up
to 600 s for the sandbox's agent process to boot (the inputs' default is 60 s; see DRIVER).
"""
import importlib.util
import json
import os
import shutil
import sys
import types

_spec = importlib.util.spec_from_file_location('r2_testlib', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                          'r2_testlib.py'))
T = importlib.util.module_from_spec(_spec)
sys.modules['r2_testlib'] = T
_spec.loader.exec_module(T)

ROOT = os.path.dirname(os.path.dirname(T.PRIM))             # the repository root (testneeds.py)
if ROOT not in sys.path:
    sys.path.append(ROOT)
from testneeds import needs_file, needs_lfm3  # noqa: E402

# The red tests that open, import or copy E7's real files need them; E7's code and its input record are private (the
# experiment r2 was forked from) and not in this repository. The planted-module red tests and the builds run.
needs_e7_code = needs_file('design/primitives/e7/make_tasks.py', "E7's code, the experiment r2 copies from (private)")
needs_e7_record = needs_file(T.E7_INPUTS_ORIG + '/MANIFEST.json', "E7's input record (private experiment data)")

DRIVER = T.WRITE_HOOK + r'''
import importlib, importlib.util, json, os, sys
R2, MODE, BUILD, OUT = sys.argv[1:5]
SEEN = set()
def _p(x):
    if isinstance(x, bytes):
        x = x.decode('utf-8', 'replace')
    if isinstance(x, os.PathLike):
        x = os.fspath(x)
    return os.path.abspath(x) if isinstance(x, str) and x else None
def hook(event, args):
    try:
        if event in ('open', 'os.listdir', 'os.scandir', 'glob.glob', 'shutil.copytree', 'os.chdir', 'os.exec',
                     'os.posix_spawn', 'import'):
            p = _p(args[0] if event != 'import' else (args[1] if len(args) > 1 else None))
            if p:
                SEEN.add(p)
        if event in ('subprocess.Popen', 'os.exec', 'os.posix_spawn') and len(args) > 1:
            for a in args[1] or ():
                if isinstance(a, (str, bytes, os.PathLike)) and os.sep in os.fsdecode(a):
                    SEEN.add(_p(a))
    except Exception:
        pass
sys.addaudithook(hook)
spec = importlib.util.spec_from_file_location('r2', os.path.join(R2, '__init__.py'), submodule_search_locations=[R2])
pkg = importlib.util.module_from_spec(spec)
sys.modules['r2'] = pkg
spec.loader.exec_module(pkg)
INP = importlib.import_module('r2.r2_inputs')
res = {'mode': MODE}
if MODE == 'red_activate':
    try:
        INP.activate()
        res['error'] = None
    except RuntimeError as e:
        res['error'] = str(e)
else:
    INP.activate()
    res['summary_inputs'] = INP.summary()
if MODE == 'build':
    for name in pkg.ENTRY_POINTS:
        importlib.import_module(name)
    DR = sys.modules['r2.drive']
    # The inputs' sandbox waits 60 s for an agent process to boot. On the shared laptop (load 60-90, everything under
    # nice 19) a boot took longer on 14 Nov and failed the build (SandboxError: the agent process did not start). This
    # test checks imports and reads, not boot latency, so its builds wait up to BOOT_S; the CLI build keeps 60 s.
    BOOT_S = 600.0
    SB = sys.modules['sandbox']
    _init = SB.Child.__init__
    def _patient_init(self, *a, boot_timeout=60.0, **k):
        return _init(self, *a, boot_timeout=max(boot_timeout, BOOT_S), **k)
    SB.Child.__init__ = _patient_init
    res['sandbox_boot_wait_s'] = BOOT_S
    refused = {}
    for bad in (os.path.join(R2, 'tests', 'never'), '/data/chargen_data/never_r2', os.path.dirname(BUILD.rstrip('/'))
                + '_outside', os.path.dirname(BUILD)):
        try:
            DR.check_out(bad)
            refused[bad] = None
        except RuntimeError as e:
            refused[bad] = str(e)[:200]
    res['check_out_refused'] = refused
    res['summary'] = DR.build_dry(BUILD)
elif MODE == 'red_open':
    with open(os.path.join(os.path.dirname(R2), 'e7', 'make_tasks.py'), 'rb') as f:
        f.read(1)
elif MODE == 'red_e7_import':
    s = importlib.util.spec_from_file_location('make_tasks', os.path.join(os.path.dirname(R2), 'e7', 'make_tasks.py'))
    mt = importlib.util.module_from_spec(s)
    sys.modules['make_tasks'] = mt
    s.loader.exec_module(mt)
    try:
        INP.e7_guard('red')
        res['guard_raised'] = None
    except RuntimeError as e:
        res['guard_raised'] = str(e)
res['problems'] = INP.problems()
res['modules'] = {n: m.__file__ for n, m in list(sys.modules.items()) if isinstance(getattr(m, '__file__', None), str)}
res['names'] = sorted(sys.modules)
res['sys_path'] = list(sys.path)
res['cwd'] = os.getcwd()
res['opened'] = sorted(p for p in SEEN if p)
res['wrote'] = sorted(set(WROTE))
with open(OUT, 'w') as f:
    json.dump(res, f, default=str)
'''


def _source_of(pyc):
    """The source file of a bytecode-cache path (importlib.util.source_from_cache), else None."""
    try:
        return importlib.util.source_from_cache(pyc)
    except ValueError:
        return None


def stamp_key_paths(obj, path=()):
    """The key path of every key named not_for_training (the exporter's stamp key: a stamp at any depth, whatever its
    value) in a JSON value."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == 'not_for_training':
                out.append(path + (k,))
            out += stamp_key_paths(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += stamp_key_paths(v, path + (i,))
    return out


@needs_lfm3()                    # the build activates r2_inputs, which checks the LFM3 tokenizer and template
class TestDryBuildNoE7(T.Base):
    """The 10-task dry build in a child that imports every r2 entry point: no E7 module, name, path or read."""

    def check_build(self, res):
        self.assert_child_writes(res)
        self.assertTrue([p for p in res['wrote'] if T.under(p, self.paths['out'])], 'no write log of the build')
        self.assertEqual(T.e7_hits(res), [])
        self.assertNotIn('e7_inputs', res['names'])
        self.assertEqual(res['problems'], [])
        s = res['summary']
        self.assertEqual(s['failures'], [])
        self.assertEqual((s['records'], len(s['small_tasks']), len(s['full_episodes'])), (10, 8, 2))
        self.assertIs(s['inputs']['trainable'], False)
        self.assertEqual(stamp_key_paths(s), [('not_for_training',)], 'not_for_training below the top-level stamp')
        self.assertEqual(s['guard']['mode'], s['inputs']['mode'])
        # the one exporter refusal is the one E7 documented: recovery/undo_replace undoes on an instruction
        self.assertEqual([n[0] for n in s['exporter_notes']], [s['small_tasks'][5]])
        self.assertIn('an undo with no measure evidence', s['exporter_notes'][0][2])
        self.assertGreater(s['turns']['assistant'], 10)
        undo = [f for f in s['faults'] if (f['fault'] or {}).get('kind') == 'undo']
        self.assertEqual(len(undo), 1)
        self.assertTrue(undo[0]['fault'].get('placed', True), undo[0])
        self.assertIn(['doc.undo', 'cells', 'api default: doc.undo.cells', 1], s['literals'])
        with open(os.path.join(self.paths['out'], 'records.jsonl'), encoding='utf-8') as f:
            recs = [json.loads(x) for x in f if x.strip()]
        self.assertEqual(len(recs), 10)
        for r in recs:
            self.assertIn('TEST ONLY, never export to training', r['not_for_training'])
            self.assertEqual(stamp_key_paths(r), [('not_for_training',)], 'not_for_training below the stamp')
            self.assertIs(r['r2']['inputs']['trainable'], False)
            self.assertEqual(r['r2']['world'], 'sim2')
            self.assertTrue(r['r2']['dry_run'])
        for bad, why in res['check_out_refused'].items():
            self.assertIsNotNone(why, f'check_out accepted {bad}')
        live = [p for p in res['opened'] if T.under(p, os.path.dirname(os.path.dirname(T.PRIM)))]
        return recs, live

    def test_dev_build(self):
        res = self.child(DRIVER, [T.R2, 'build', self.paths['out']], 'dev.json')
        self.assertEqual(res['summary_inputs']['mode'], 'dev')
        self.check_build(res)

    def test_snapshot_build_reads_only_the_snapshot(self):
        INP, = T.load_r2('r2.r2_inputs')
        pin = INP.make(self.paths['inputs'])
        with open(os.path.join(self.paths['inputs'], 'MANIFEST.json'), encoding='utf-8') as f:
            mfst = json.load(f)
        res = self.child(DRIVER, [T.R2, 'build', self.paths['out']], 'snap.json', R2_INPUTS=self.paths['inputs'],
                         R2_INPUTS_PIN=pin)
        self.assertEqual((res['summary_inputs']['mode'], res['summary_inputs']['manifest_md5']), ('test', pin))
        recs, live = self.check_build(res)
        self.assertEqual([p for p in live if not T.under(p, T.R2)], [], 'live files read in snapshot mode')
        snap = os.path.join(self.paths['inputs'], 'chargen')
        files = {os.path.join(snap, rel) for rel in mfst['files']}
        dirs = {os.path.dirname(p) for p in files}
        for p in list(dirs):
            while T.under(p, snap) and p != snap:
                p = os.path.dirname(p)
                dirs.add(p)
        read = [p for p in res['opened'] if T.under(p, self.paths['inputs'])]
        self.assertTrue(read)
        # every source import first tries its bytecode cache: importlib opens __pycache__/<name>.cpython-*.pyc even
        # under -B (the audit hook sees the attempt; the file is not there). Such an attempt on a manifest file's cache
        # path is not a read outside the manifest, and no bytecode file may exist in the snapshot.
        pyc = [p for p in read if os.path.basename(os.path.dirname(p)) == '__pycache__' and _source_of(p) in files]
        self.assertTrue(pyc, 'the trace shows no bytecode-cache attempt: is the audit hook still seeing imports?')
        self.assertEqual([p for p in pyc if os.path.exists(p)], [], 'bytecode files in the snapshot')
        self.maxDiff = None
        self.assertEqual([p for p in read if p not in files and p not in dirs and p not in pyc and
                          p != os.path.join(self.paths['inputs'], 'MANIFEST.json') and p != snap
                          and p != self.paths['inputs']], [], 'snapshot reads outside its manifest')
        print(f'\nsnapshot build: {len(read)} snapshot paths opened or listed ({len(pyc)} bytecode-cache attempts), '
              f'{len(files)} manifest files', flush=True)


class TestGuardRedChild(T.Base):
    """The checks fire: a child that opens or imports E7's code, or points r2 at E7's own snapshot."""

    @needs_e7_code
    def test_trace_catches_an_e7_read(self):
        res = self.child(DRIVER, [T.R2, 'red_open', self.paths['out']], 'red_open.json')
        self.assert_child_writes(res)
        self.assertTrue([h for h in T.e7_hits(res) if h.startswith('opened ') and 'make_tasks.py' in h])

    @needs_e7_code
    @needs_e7_record
    def test_guard_catches_an_e7_make_tasks_import(self):
        copy = self.e7_copy()
        res = self.child(DRIVER, [T.R2, 'red_e7_import', self.paths['out']], 'red_import.json', E7_INPUTS=copy)
        self.assert_child_writes(res)
        why = res['guard_raised']
        self.assertIsNotNone(why)
        self.assertIn('module e7_inputs is loaded', why)
        self.assertTrue(any('make_tasks.py' in p and 'E7 code folder' in p for p in res['problems']))
        self.assertTrue(any(p.startswith('sys.path entry') and 'E7 inputs snapshot' in p for p in res['problems']))
        hits = T.e7_hits(res)
        self.assertIn('e7_inputs is loaded', hits)
        self.assertTrue(any(h.startswith('module make_tasks') for h in hits))
        self.assertTrue(any(h.startswith('sys.path') for h in hits))

    def test_activate_refuses_e7s_own_snapshot(self):
        INP, = T.load_r2('r2.r2_inputs')
        res = self.child(DRIVER, [T.R2, 'red_activate', self.paths['out']], 'red_activate.json',
                         R2_INPUTS=T.E7_INPUTS_ORIG, R2_INPUTS_PIN=INP.TEST_PIN_E7_V331)
        self.assert_child_writes(res)
        self.assertIn("one of E7's own folders", res['error'] or '')

    @needs_e7_record
    def test_activate_refuses_e7s_files_under_a_new_manifest(self):
        """The review's probe P2 (F1): E7's v3.3.1 files re-snapshotted under a manifest that is not E7's, as make()
        wrote them before ruling R1 (made here by hand, since make() now refuses). activate() refuses them by their
        api.json md5, so no r2 process (the dry build included) runs on them."""
        INP, = T.load_r2('r2.r2_inputs')
        copy = self.e7_copy()
        root = os.path.join(self.tmp, 'laundered')
        self.assert_paths([('laundered snapshot', root)])
        T.copy_tree(os.path.join(copy, 'chargen'), os.path.join(root, 'chargen'))
        files = {}
        for dp, _, fns in os.walk(os.path.join(root, 'chargen')):
            for fn in fns:
                files[os.path.relpath(os.path.join(dp, fn), os.path.join(root, 'chargen'))] = T.md5_file(
                    os.path.join(dp, fn))
        api = files['design/primitives/api.json']
        with open(os.path.join(root, 'MANIFEST.json'), 'w', encoding='utf-8') as f:
            json.dump({'what': "R2 inputs (red test): E7's v3.3.1 files under a new manifest", 'spec': 'v3.3',
                       'api_json_md5': api, 'files': files}, f, indent=1, sort_keys=True)
        pin = T.md5_file(os.path.join(root, 'MANIFEST.json'))
        self.assertIn(api, INP.E7_API_MD5S)
        self.assertNotIn(pin, T.E7_MANIFEST_MD5)
        self.assertEqual(INP.verify(root, pin)['api_json_md5'], api)    # well formed: only its api.json is E7's
        res = self.child(DRIVER, [T.R2, 'red_activate', self.paths['out']], 'red_laundered.json', R2_INPUTS=root,
                         R2_INPUTS_PIN=pin)
        self.assert_child_writes(res)
        self.assertIn(f"api.json (md5 {api}) is E7's", res['error'] or '')


@needs_lfm3()                    # setUp runs r2_inputs.activate(), which checks the LFM3 tokenizer and template
class TestGuardRedInProcess(T.Base):
    """r2_inputs.problems() on planted fake modules and sys.path entries; modes; snapshot tampering."""

    def setUp(self):
        super().setUp()
        self.INP, = T.load_r2('r2.r2_inputs')
        self.INP.activate()
        self.assertEqual(self.INP.problems(), [])

    def plant(self, name, path=None):
        m = types.ModuleType(name)
        if path is not None:
            m.__file__ = path
        self.assertNotIn(name, sys.modules)
        sys.modules[name] = m
        self.addCleanup(sys.modules.pop, name, None)

    def path_entry(self, p):
        sys.path.append(p)
        self.addCleanup(lambda: sys.path.remove(p) if p in sys.path else None)

    def test_module_file_in_an_e7_code_folder(self):
        self.plant('r2t_fake_e7', os.path.join(self.tmp, 'x', 'design', 'primitives', 'e7', 'run_e7.py'))
        self.assertTrue(any('r2t_fake_e7' in p and 'E7 code folder' in p for p in self.INP.problems()))
        self.assertEqual(len(T.e7_hits({'modules': {'r2t_fake_e7': sys.modules['r2t_fake_e7'].__file__}, 'names': [],
                                        'sys_path': []})), 1)

    def test_e7_module_names(self):
        for name in ('e7_inputs', 'e7_make_tasks', 'e7.run_e7'):
            self.plant(name)
            self.assertTrue(any(p == f'module {name} is loaded' for p in self.INP.problems()), name)

    @needs_e7_record
    def test_module_file_in_an_e7_snapshot(self):
        os.makedirs(os.path.join(self.tmp, 'e7c'))
        shutil.copyfile(os.path.join(T.E7_INPUTS_ORIG, 'MANIFEST.json'), os.path.join(self.tmp, 'e7c', 'MANIFEST.json'))
        self.plant('r2t_fake_snap', os.path.join(self.tmp, 'e7c', 'chargen', 'design', 'primitives', 'proto',
                                                 'server.py'))
        self.plant('r2t_fake_wp2', T.E7_INPUTS_ORIG + '/chargen/design/primitives/make_example.py')
        probs = self.INP.problems()
        self.assertTrue(any('r2t_fake_snap' in p and 'E7 inputs snapshot' in p for p in probs))
        self.assertTrue(any('r2t_fake_wp2' in p and 'E7 inputs snapshot' in p for p in probs))

    def test_sys_path_entries(self):
        os.makedirs(os.path.join(self.tmp, 'e7d'))
        with open(os.path.join(self.tmp, 'e7d', 'MANIFEST.json'), 'w') as f:
            json.dump({'what': 'E7 inputs (WP2): a planted manifest'}, f)
        for p in (os.path.join(self.tmp, 'y', 'design', 'primitives', 'e7'),
                  T.E7_INPUTS_ORIG + '/chargen/design/primitives/proto',
                  os.path.join(self.tmp, 'e7d', 'chargen', 'design', 'primitives')):
            self.path_entry(p)
            self.assertTrue(any(x.startswith('sys.path entry') and repr(p) in x for x in self.INP.problems()), p)

    def test_modes(self):
        CM, I = self.INP.chosen_mode, self.INP
        self.assertEqual(CM({}), ('dev', None, None))
        self.assertEqual(CM({'R2_INPUTS': self.tmp, 'R2_INPUTS_PIN': I.TEST_PIN_E7_V331})[0], 'test')
        for env, msg in (({'R2_INPUTS': self.tmp, 'R2_INPUTS_PIN': '0' * 32, 'R2_INPUTS_MODE': 'frozen'}, 'is not R2_MANIFEST_MD5'),
                         ({'R2_INPUTS_MODE': 'frozen'}, 'frozen mode needs'),
                         ({'R2_INPUTS': self.tmp, 'R2_INPUTS_PIN': 'd4cc17e5ea12944d280fb7db340de277'}, 'only'),
                         ({'R2_INPUTS_MODE': 'dev', 'R2_INPUTS': self.tmp}, 'dev mode'),
                         ({'R2_INPUTS_MODE': 'test', 'R2_INPUTS': self.tmp}, 'test mode needs'),
                         ({'R2_INPUTS_MODE': 'other'}, 'not one of')):
            with self.assertRaises(RuntimeError) as cm:
                CM(env)
            self.assertIn(msg, str(cm.exception), env)
        self.assertRegex(I.R2_MANIFEST_MD5, r'^[0-9a-f]{32}$')        # frozen on 21 Nov 2026
        self.assertEqual(CM({'R2_INPUTS': self.tmp}), ('frozen', os.path.abspath(self.tmp), I.R2_MANIFEST_MD5))

    def test_frozen_in_place_needs_a_byte_equal_tree(self):               # 21 Nov: the R3a freeze
        I = self.INP
        dest = os.path.join(self.tmp, 'inplace')
        I.make(dest)
        with open(os.path.join(dest, 'MANIFEST.json'), encoding='utf-8') as f:
            mfst = json.load(f)
        self.assertEqual(I.in_place_problems(mfst), [])                   # this tree is what make() copied
        rel = 'design/primitives/cheatsheet.txt'
        other = dict(mfst, files=dict(mfst['files'], **{rel: '0' * 32}))
        self.assertTrue(any(x.startswith(rel) for x in I.in_place_problems(other)))
        gone = dict(mfst, files={k: v for k, v in mfst['files'].items() if k != rel})
        self.assertIn(f'not in the manifest: {rel}', I.in_place_problems(gone))
        more = dict(mfst, files=dict(mfst['files'], **{'design/primitives/no_such_file.py': '0' * 32}))
        self.assertIn('missing design/primitives/no_such_file.py', I.in_place_problems(more))
        self.assertEqual(I.in_place_problems(mfst, os.path.join(dest, 'chargen')), [])

    def test_snapshot_verify_refuses_changes(self):
        I = self.INP
        dest = self.paths['inputs']
        pin = I.make(dest)
        mfst = I.verify(dest, pin)
        self.assertEqual(mfst['api_json_md5'], mfst['files']['design/primitives/api.json'])
        self.assertEqual(sorted(mfst['files']), I.wanted())
        with self.assertRaises(FileExistsError):
            I.make(dest)
        with self.assertRaises(RuntimeError):
            I.make(os.path.join(T.R2, 'tests', 'never_made'))
        self.assertFalse(os.path.exists(os.path.join(T.R2, 'tests', 'never_made')))
        with self.assertRaises(RuntimeError):
            I.verify(dest, '0' * 32)
        p = os.path.join(dest, 'chargen', 'design', 'primitives', 'cheatsheet.txt')
        with open(p, 'rb') as f:
            data = f.read()
        with open(p, 'wb') as f:
            f.write(data + b'\n')
        with self.assertRaises(RuntimeError) as cm:
            I.verify(dest, pin)
        self.assertIn('cheatsheet.txt', str(cm.exception))
        with open(p, 'wb') as f:
            f.write(data)
        I.verify(dest, pin)
        with open(os.path.join(dest, 'chargen', 'design', 'primitives', 'extra.py'), 'w') as f:
            f.write('x = 1\n')
        with self.assertRaises(RuntimeError) as cm:
            I.verify(dest, pin)
        self.assertIn('not in the manifest', str(cm.exception))

    @needs_e7_record
    def test_make_refuses_e7_sources(self):
        """make() never snapshots E7's inputs (F1): not a temp copy that keeps E7's MANIFEST.json (the review's probe
        P2), not E7's record (refused by its path; nothing is read), not a copy without the manifest (E7's api.json
        md5). Each refusal comes before anything is written."""
        I = self.INP
        copy = self.e7_copy()
        dest = self.paths['inputs']
        bare = os.path.join(self.tmp, 'e7bare')
        self.assert_paths([('manifest-free E7 copy', bare)])
        T.copy_tree(os.path.join(copy, 'chargen'), os.path.join(bare, 'chargen'))
        for repo, why in ((os.path.join(copy, 'chargen'), f'E7 inputs snapshot {os.path.realpath(copy)}'),
                          (os.path.join(T.E7_INPUTS_ORIG, 'chargen'), 'E7 inputs snapshot'),
                          (os.path.join(bare, 'chargen'), "is E7's v3.3")):
            with self.assertRaises(RuntimeError) as cm:
                I.make(dest, repo=repo)
            self.assertIn(why, str(cm.exception), repo)
            self.assertFalse(os.path.lexists(dest) or os.path.lexists(dest + '.partial'), repo)

    def test_summary_is_no_stamp(self):
        """summary()'s training field is 'trainable' (False outside frozen mode), and the exporter does not read a
        record that embeds summary() as stamped (F3: the old key, not_for_training, counted as a stamp whatever its
        value)."""
        s = self.INP.summary()
        self.assertIs(s['trainable'], False)
        self.assertEqual(stamp_key_paths(s), [])
        EX = self.INP.load('r2_exporter', 'dataengine/exporter.py')
        self.assertFalse(EX.has_stamp({'turns': [], 'r2': {'inputs': s}}))
        self.assertTrue(EX.has_stamp({'turns': [], 'r2': {'inputs': dict(s, not_for_training=False)}}))

    def test_path_globals(self):
        """r2_inputs' absolute-path globals are the read-only ones named here (inputs, model, E7 detection); any new
        path global must be added here, and none is a default write path."""
        I = self.INP
        got = {k for k, v in vars(I).items() if isinstance(v, str) and os.path.isabs(v) and not k.startswith('__')}
        self.assertEqual(got, {'HERE', 'LIVE_PRIM', 'LIVE_REPO', 'LAPTOP_MODEL', 'E7_BOX', 'REPO', 'PRIM', 'PROTO'})
        for k in ('HERE', 'LIVE_PRIM', 'LIVE_REPO', 'REPO', 'PRIM', 'PROTO'):
            self.assertTrue(T.under(getattr(I, k), os.path.dirname(os.path.dirname(T.PRIM))), k)


if __name__ == '__main__':
    sys.exit(T.main(sys.modules[__name__]))
