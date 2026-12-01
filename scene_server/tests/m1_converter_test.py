"""Patch 5 (L1a, an amendment to P8's m1_box_v2 PREREG, ruled by the coordinator): the box-side converter
and template step (scene_server/tests/m1_box_v2_side.py converter) and the parts it needs (m1_box_v2.py: 'vendor'
and 'template' in the r3a profile, the template part's rule). Claude-written test code. Plain Python.
    cd procedural-heads && nice -n 19 <the pinned venv python> -I -B scene_server/tests/m1_converter_test.py
No box, no network, no Vast call, no real Blender and no MetaHuman file: a fake Blender (a script written here) logs
its arguments and environment, installs a fake extension into BLENDER_USER_RESOURCES and answers the enable and
template probes as its JSON says; every fixture file is made-up bytes in a temp folder.
  Converter  a clean box installs (the box-proven command, offline), enables and loads the template, in that order;
             a second run checks again without installing; every refusal (a changed or missing zip, a zip that is not
             the manifest's, an unreadable manifest, a link, a foreign profile, a failed install, no manifest.toml or
             bindings after it, a failed enable, no template, a failed template load, a bad Blender path) raises
             ConverterRefused at phase 'check' and runs no later step.
  Secrets    Blender gets only the allowlisted environment (no token, key or secret variable); in a child process
             under the real network lock (runner/box_netlock.py) with an audit hook, the step opens nothing under a
             planted secrets folder, makes no socket, and the fake Blender (which inherits the lock) cannot open an
             inet socket.
  Cli        `m1_box_v2_side.py converter W BL` exits 0 with @@CONVERTER_OK@@, 1 with CONVERTER_REFUSED.
  Parts      r3a and full ship vendor and template; the template rule is mh/template/mh01/** to server and render
             boxes, from TEMPLATE_SRC only (a sibling folder with its prefix, another D: folder, a git source and a
             judge box are refused); make_pinset('template') refuses a link, a non-regular file (a FIFO), a source
             outside the mh01 folder and one off D:; read_pinset refuses a hand-made row outside it.
  Lazy       R1 (ii-b): the four modules that use harness/difflocks_import.py (h1/groom.py, h1c/groom_coil.py,
             mh_hair/mh_groom.py, mh_hair2/mh_run.py) reach it through a lazy proxy only: mh_groom imports with it
             blocked, a DiffLocks call then raises ImportError, module.dl.<x> resolves to the importer's own function
             when it is present, and no module body imports it or reads dl.<x> (AST). The Blender half (import mh_run
             blocked; groom.dl.bvh_tree present) runs in patch 5's Blender hold.
  Code       R2: every repo file the audited template load opened ships through exactly one code rule, except
             harness/difflocks_import.py (DENY); the 15 new exact-path rules go to server and render boxes only.
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
for _p in (SS, TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if ROOT not in sys.path:
    sys.path.append(ROOT)
sys.dont_write_bytecode = True
import bundle_guard as BG  # noqa: E402
import m1_box_v2 as MB  # noqa: E402
import m1_box_v2_side as SIDE  # noqa: E402
from testneeds import file_reason, needs_file, needs_git_object  # noqa: E402

# MB.rules over MB.PARTS builds the hair part's manifest check from mh_hair2/styles2.json (m1_box_v2.styles_doc)
needs_styles = needs_file(MB.STYLES_REL, 'the stored hair-style table')

TMP_BASE = os.environ.get('P8_TEST_TMP') or None
NETLOCK = os.path.join(ROOT, 'runner', 'box_netlock.py')

FAKE_BLENDER = r'''#!{python} -IB
import json, os, re, socket, sys
HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, 'fake_blender.json')) as f:
    conf = json.load(f)
a = sys.argv[1:]
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.close()
    inet = 0
except OSError as e:
    inet = e.errno
expr = a[a.index('--python-expr') + 1] if '--python-expr' in a else ''
kind = ('install' if 'install-file' in a else 'enable' if 'ph_addon.enable()' in expr
        else 'template' if 'mh_run.load_head' in expr else 'other')
with open(os.path.join(HERE, 'calls.jsonl'), 'a') as f:
    f.write(json.dumps({{'kind': kind, 'argv': a, 'env': dict(os.environ), 'inet': inet, 'cwd': os.getcwd()}}) + '\n')
if '--offline-mode' not in a:
    sys.exit(3)
mode = conf.get(kind, 'ok')
ext = os.path.join(os.environ.get('BLENDER_USER_RESOURCES', '/nonexistent'), 'extensions', 'user_default',
                   'character_dna_pro')
if kind == 'install':
    with open(a[-1], 'rb') as f:
        data = f.read()
    if mode == 'fail':
        print('Error: the fake install failed')
        sys.exit(1)
    os.makedirs(os.path.join(ext, 'bindings', 'linux', 'x64', 'py313'), exist_ok=True)
    if mode != 'no_toml':
        with open(os.path.join(ext, 'blender_manifest.toml'), 'w') as f:
            f.write('id = "character_dna_pro"\n')
    if mode != 'no_bind':
        with open(os.path.join(ext, 'bindings', 'linux', 'x64', 'py313', 'riglogic.so'), 'wb') as f:
            f.write(data[:16])
    sys.exit(0)
if kind == 'enable':
    if mode == 'ok' and os.path.isfile(os.path.join(ext, 'blender_manifest.toml')):
        print('@@CONVERTER_ENABLED@@ (0, 14, 5)')
        sys.exit(0)
    print('RuntimeError: the fake enable failed')
    sys.exit(1)
if kind == 'template':
    m = re.search(r"char=('[^']+')", expr)
    char = m.group(1)[1:-1] if m else ''
    if mode == 'ok' and os.path.isfile(os.path.join(char, 'manifest.json')):
        print('@@TEMPLATE_OK@@ 9 meshes')
        sys.exit(0)
    print('RuntimeError: the fake template load failed')
    sys.exit(1)
sys.exit(4)
'''


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data if isinstance(data, bytes) else data.encode('utf-8'))
    return path


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode('utf-8')).hexdigest()


ZIP = b'PK\x03\x04 a made-up converter zip (fixture bytes only) ' * 64
TEMPLATE_FILES = {'manifest.json': b'{"format": "mh_manifest_v1", "fixture": true}',
                  'dcc/mh01/head.dna': b'fixture head bytes, not a DNA file'}


def make_w(w, zip_bytes=ZIP, manifest_sha=None, sums_over=None):
    """The m1 W as stage and push leave it (only what the converter step reads), and its SHA256SUMS. Also used by
    runner/tests/box_round_test.py (patch 5's box-level tests)."""
    if os.path.exists(w):
        shutil.rmtree(w)
    files = {SIDE.CONVERTER_ZIP: zip_bytes,
             SIDE.CONVERTER_MANIFEST: json.dumps({'character_dna_pro': {
                 'file': os.path.basename(SIDE.CONVERTER_ZIP), 'sha256': manifest_sha or sha(zip_bytes)}})}
    files.update({f'{SIDE.TEMPLATE_REL}/{k}': v for k, v in TEMPLATE_FILES.items()})
    for p, b in files.items():
        write(os.path.join(w, p), b)
    sums = {p: sha(b) for p, b in files.items()}
    sums.update(sums_over or {})
    write(os.path.join(w, 'SHA256SUMS'), BG.sums_text(sums))
    return w


def make_blender(folder, **mode):
    """The fake Blender at folder/blender (made once) and its answers (fake_blender.json): {kind: mode}."""
    bl = os.path.join(folder, 'blender')
    if not os.path.exists(bl):
        write(bl, FAKE_BLENDER.format(python=sys.executable))
        os.chmod(bl, 0o755)
    write(os.path.join(folder, 'fake_blender.json'), json.dumps(mode))
    return bl


def blender_calls(folder):
    p = os.path.join(folder, 'calls.jsonl')
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(x) for x in f.read().splitlines()]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p5cv-', dir=TMP_BASE)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.w = os.path.join(self.tmp, 'W')
        self.bl_dir = os.path.join(self.tmp, 'bl')
        self.bl = make_blender(self.bl_dir)
        self.box(ZIP)

    def box(self, zip_bytes, manifest_sha=None, sums_over=None):
        make_w(self.w, zip_bytes, manifest_sha, sums_over)

    def mode(self, **m):
        make_blender(self.bl_dir, **m)

    def calls(self):
        return blender_calls(self.bl_dir)

    def conv(self, bl=None):
        out = io.StringIO()
        try:                                       # a refusal here is a failed check, not an error (a mutant's
            with contextlib.redirect_stdout(out):   # kill counts by assertion only)
                rec = SIDE.converter(self.w, self.bl if bl is None else bl)
        except SIDE.ConverterRefused as e:
            self.fail(f'the converter refused: {e}')
        return rec, out.getvalue()

    def refused(self, text, bl=None):
        with self.assertRaises(SIDE.ConverterRefused) as cm, contextlib.redirect_stdout(io.StringIO()):
            SIDE.converter(self.w, self.bl if bl is None else bl)
        self.assertEqual(cm.exception.phase, 'check')
        self.assertIn(text, str(cm.exception))
        return cm.exception


class TestConverter(Base):
    def test_a_clean_box_installs_enables_and_loads_the_template(self):
        rec, out = self.conv()
        self.assertIn('@@CONVERTER_OK@@ ' + sha(ZIP)[:16], out)
        c = self.calls()
        self.assertEqual([x['kind'] for x in c], ['install', 'enable', 'template'])
        zp = os.path.join(self.w, SIDE.CONVERTER_ZIP)
        self.assertEqual(c[0]['argv'], ['-t', '6', '--offline-mode', '--command', 'extension', 'install-file', '-r',
                                         'user_default', zp])                 # vast_setup.sh's box-proven form
        for x in c[1:]:
            self.assertEqual(x['argv'][:9], ['-b', '--factory-startup', '--offline-mode', '-t', '6',
                                             '--python-exit-code', '1', '--python-expr', x['argv'][8]])
        self.assertIn("mh_run.load_head(types.SimpleNamespace(char=" + repr(os.path.join(self.w, SIDE.TEMPLATE_REL)),
                      c[2]['argv'][8])
        self.assertIn('worker.module_paths()', c[2]['argv'][8])
        self.assertIn('worker.MESH_COUNTS', c[2]['argv'][8])
        prof = os.path.join(self.w, SIDE.PROFILE_REL)
        for x in c:
            self.assertEqual(x['env']['BLENDER_USER_RESOURCES'], prof)
            self.assertEqual(x['env'].get('HOME'), os.path.join(self.w, SIDE.HOME_REL))
            self.assertEqual(x['cwd'], os.path.realpath(os.path.join(self.w, SIDE.HOME_REL)))
        self.assertEqual(stat.S_IMODE(os.stat(prof).st_mode), 0o700)
        self.assertEqual(rec['zip_sha256'], sha(ZIP))
        with open(os.path.join(self.w, SIDE.RECORD_REL)) as f:
            self.assertEqual(json.load(f)['zip_sha256'], sha(ZIP))

    def test_a_second_run_checks_again_without_installing(self):
        self.conv()
        rp = os.path.join(self.w, SIDE.RECORD_REL)
        with open(rp, 'rb') as f:
            first, st = f.read(), os.stat(rp)
        self.conv()
        with open(rp, 'rb') as f:                      # the install record is written once: not again on a check
            self.assertEqual(f.read(), first)
        self.assertEqual((os.stat(rp).st_ino, os.stat(rp).st_mtime_ns), (st.st_ino, st.st_mtime_ns))
        self.assertEqual([x['kind'] for x in self.calls()], ['install', 'enable', 'template', 'enable', 'template'])
        self.mode(enable='fail')                       # checked again every time: no record lets a run skip it
        self.refused('ph_addon.enable() failed')

    def test_an_existing_profile_without_the_extension_manifest_is_refused(self):
        """Patch 6 (review NIT r07): a second run whose W/profile lost the extension's blender_manifest.toml (gone, or
        a link) is refused at the record check, before any Blender call."""
        self.conv()
        toml = os.path.join(self.w, SIDE.PROFILE_REL, SIDE.EXT_REL, 'blender_manifest.toml')
        os.rename(toml, toml + '.aside')
        for how in ('missing', 'link'):
            with self.subTest(how):
                if how == 'link':
                    os.symlink(toml + '.aside', toml)
                n = len(self.calls())
                self.refused("is not this step's install")
                self.assertEqual(len(self.calls()), n)

    def test_blender_threads_come_from_the_box_job_environment(self):
        with mock.patch.dict(os.environ, {'BLENDER_THREADS': '4'}):
            self.conv()
        self.assertEqual(self.calls()[0]['argv'][:2], ['-t', '4'])
        for bad in ('0', 'x', '99'):
            with self.subTest(bad), mock.patch.dict(os.environ, {'BLENDER_THREADS': bad}):
                self.assertEqual(SIDE._threads(), '6')

    def test_each_refusal_is_phase_check_and_runs_no_later_step(self):
        zp = os.path.join(self.w, SIDE.CONVERTER_ZIP)
        mp = os.path.join(self.w, SIDE.CONVERTER_MANIFEST)
        before_install = (
            ('a changed zip', lambda: write(zp, ZIP + b'x'), 'is not its SHA256SUMS row'),
            ('a missing zip', lambda: os.remove(zp), 'missing or not a regular file'),
            ('a missing SHA256SUMS', lambda: os.remove(os.path.join(self.w, 'SHA256SUMS')),
             'missing or not a regular file'),
            ('the zip is a link', lambda: (shutil.move(zp, zp + '.real'), os.symlink(zp + '.real', zp)),
             'missing or not a regular file'),
            ('the zip is not the manifest\'s', lambda: self.box(ZIP, manifest_sha='0' * 64), 'is not the manifest'),
            ('an unreadable manifest', lambda: self.box(ZIP, sums_over={SIDE.CONVERTER_MANIFEST: sha(b'{')}) or
             write(mp, b'{'), 'cannot be read'),
            ('a manifest without the converter', lambda: (write(mp, b'{}'), self.box_sums()),
             'cannot be read'),
            ('a profile that is not this step\'s', lambda: os.makedirs(os.path.join(self.w, SIDE.PROFILE_REL)),
             'is not this step\'s install'),
            ('a profile that is a link', lambda: os.symlink(self.tmp, os.path.join(self.w, SIDE.PROFILE_REL)),
             'is a link or not a folder'),
            ('a home that is a file', lambda: write(os.path.join(self.w, SIDE.HOME_REL), b''),
             'is a link or not a folder'),
        )
        for name, spoil, text in before_install:
            with self.subTest(name):
                self.box(ZIP)
                spoil()
                self.mode()
                os.makedirs(self.bl_dir, exist_ok=True)
                with contextlib.suppress(FileNotFoundError):
                    os.remove(os.path.join(self.bl_dir, 'calls.jsonl'))
                self.refused(text)
                self.assertEqual(self.calls(), [], name)
        for name, mode, text, kinds in (
                ('a failed install', {'install': 'fail'}, 'the converter install failed', ['install']),
                ('no manifest.toml', {'install': 'no_toml'}, 'no blender_manifest.toml', ['install']),
                ('no bindings', {'install': 'no_bind'}, 'bindings are missing', ['install']),
                ('a failed enable', {'enable': 'fail'}, 'ph_addon.enable() failed', ['install', 'enable']),
                ('a failed template load', {'template': 'fail'}, 'the template load',
                 ['install', 'enable', 'template'])):
            with self.subTest(name):
                self.box(ZIP)
                self.mode(**mode)
                with contextlib.suppress(FileNotFoundError):
                    os.remove(os.path.join(self.bl_dir, 'calls.jsonl'))
                self.refused(text)
                self.assertEqual([x['kind'] for x in self.calls()], kinds)
                self.assertEqual(os.path.exists(os.path.join(self.w, SIDE.RECORD_REL)), kinds != ['install'])
        with self.subTest('no template'):
            self.box(ZIP)
            self.mode()
            shutil.rmtree(os.path.join(self.w, 'mh'))
            os.remove(os.path.join(self.bl_dir, 'calls.jsonl'))
            self.refused('no template at')
            self.assertEqual([x['kind'] for x in self.calls()], ['install', 'enable'])
        for name, bl in (('a relative Blender', 'bl/blender'), ('no Blender', os.path.join(self.tmp, 'none')),
                         ('a Blender that is not executable', os.path.join(self.w, SIDE.CONVERTER_MANIFEST))):
            with self.subTest(name):
                self.box(ZIP)
                self.refused('no Blender binary', bl=bl)

    def box_sums(self):
        rows = {}
        for top in ('vendor', 'mh'):
            for d, _, fs in os.walk(os.path.join(self.w, top)):
                for n in fs:
                    p = os.path.join(d, n)
                    with open(p, 'rb') as f:
                        rows[os.path.relpath(p, self.w)] = sha(f.read())
        write(os.path.join(self.w, 'SHA256SUMS'), BG.sums_text(rows))

    def test_converter_job_takes_w_and_the_blender(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(SIDE.converter_job([self.w, self.bl])['zip_sha256'], sha(ZIP))
        for args in ([], [self.w], [self.w, self.bl, 'x']):
            with self.subTest(args), self.assertRaises(SIDE.ConverterRefused):
                SIDE.converter_job(args)


class TestSecrets(Base):
    TOKENS = {'POLYHAMMER_TOKEN': 'ph-fixture-token', 'PH_TOKEN': 'x', 'VAST_API_KEY': 'k', 'HF_TOKEN': 'h',
              'GITHUB_TOKEN': 'g', 'AWS_SECRET_ACCESS_KEY': 's', 'SSH_AUTH_SOCK': '/tmp/agent', 'PYTHONPATH': '/x',
              'LD_PRELOAD': '', 'BLENDER_USER_SCRIPTS': '/x', 'BLENDER_USER_CONFIG': '/x'}

    def test_blender_gets_only_the_allowlisted_environment(self):
        with mock.patch.dict(os.environ, dict(self.TOKENS, OMP_NUM_THREADS='2', TMPDIR=self.tmp)):
            self.conv()
        allowed = set(SIDE.BLENDER_ENV) | {'HOME', 'BLENDER_USER_RESOURCES'}
        for x in self.calls():
            keys = set(x['env']) - {'PWD', 'SHLVL', '_', 'LC_CTYPE'}          # set by the exec itself, if at all
            self.assertEqual(keys - allowed, set(), x['kind'])
            self.assertFalse(any(k in x['env'] for k in self.TOKENS), x['kind'])
            self.assertFalse(any('ph-fixture-token' in v for v in x['env'].values()))
            self.assertEqual((x['env'].get('OMP_NUM_THREADS'), x['env'].get('TMPDIR')), ('2', self.tmp))
        self.assertEqual(set(SIDE.blender_env(self.w, {'POLYHAMMER_TOKEN': 'x', 'PATH': '/bin'})),
                         {'PATH', 'HOME', 'BLENDER_USER_RESOURCES'})

    def test_no_secret_is_read_and_nothing_reaches_the_network(self):
        """A child process: a planted secrets folder (a Poly Hammer token file) in its HOME and token variables, the
        real network lock (box_netlock.lock, as box_job --net unix), an audit hook on open, socket and subprocess
        events; then the whole converter step."""
        home = os.path.join(self.tmp, 'home')
        secrets = os.path.join(home, '.config', 'chargen-secrets')
        write(os.path.join(secrets, 'polyhammer_token'), b'ph-fixture-token')
        write(os.path.join(home, '.config', 'blender', 'polyhammer.json'), b'{"token": "ph-fixture-token"}')
        out = os.path.join(self.tmp, 'child.json')
        child = os.path.join(self.tmp, 'child.py')
        write(child, f'''import importlib.util, json, os, sys
sys.dont_write_bytecode = True
EV = []
def hook(ev, args):
    if ev == 'open' or ev.startswith('socket.') or ev in ('subprocess.Popen', 'os.exec', 'os.system', 'os.posix_spawn'):
        EV.append([ev, repr(args[0])[:300] if args else ''])
s = importlib.util.spec_from_file_location('netlock', {NETLOCK!r})
nl = importlib.util.module_from_spec(s)
s.loader.exec_module(nl)
lock = nl.lock()
sys.path.insert(0, {SS!r})
sys.path.insert(0, {TESTS!r})
import m1_box_v2_side as SIDE
sys.addaudithook(hook)
res = {{'lock_ok': lock['ok']}}
try:
    SIDE.converter({self.w!r}, {self.bl!r})
    res['ok'] = True
except SIDE.ConverterRefused as e:
    res['ok'] = False
    res['why'] = str(e)
res['events'] = EV
with open({out!r}, 'w') as f:
    json.dump(res, f)
''')
        env = dict(os.environ, HOME=home, **{k: v for k, v in self.TOKENS.items() if k != 'LD_PRELOAD'})
        p = subprocess.run([sys.executable, '-I', '-B', child], env=env, capture_output=True, text=True, timeout=300,
                           cwd=self.tmp)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        with open(out) as f:
            res = json.load(f)
        self.assertTrue(res['lock_ok'])
        self.assertTrue(res['ok'], res.get('why'))
        opened = [a for e, a in res['events'] if e == 'open']
        self.assertTrue(opened)                                             # the hook saw the step's own opens
        self.assertFalse([a for a in opened if '.config' in a or 'token' in a.lower() or home in a], opened)
        self.assertEqual([e for e, _ in res['events'] if e.startswith('socket.')], [])
        spawned = [a for e, a in res['events'] if e == 'subprocess.Popen']
        self.assertEqual(len(spawned), 3)                                   # install, enable, template: Blender only
        self.assertEqual([e for e, _ in res['events'] if e in ('os.exec', 'os.system')], [])
        self.assertTrue(all(repr(self.bl) in a for a in spawned), spawned)
        c = self.calls()
        self.assertEqual([x['kind'] for x in c], ['install', 'enable', 'template'])
        import errno
        self.assertEqual({x['inet'] for x in c}, {errno.EPERM})              # Blender inherits the lock
        for x in c:
            self.assertFalse(any(k in x['env'] for k in self.TOKENS), x['kind'])
            self.assertNotEqual(x['env'].get('HOME'), home)


class TestCli(Base):
    def test_the_converter_verb(self):
        side = os.path.join(TESTS, 'm1_box_v2_side.py')
        p = subprocess.run([sys.executable, '-I', '-B', side, 'converter', self.w, self.bl], capture_output=True,
                           text=True, timeout=300)
        self.assertEqual(p.returncode, 0, p.stdout[-1500:] + p.stderr[-1500:])
        self.assertEqual(p.stdout.rstrip('\n').rsplit('\n', 1)[-1], '@@CONVERTER_OK@@ ' + sha(ZIP)[:16])
        self.mode(template='fail')
        p = subprocess.run([sys.executable, '-I', '-B', side, 'converter', self.w, self.bl], capture_output=True,
                           text=True, timeout=300)
        self.assertEqual(p.returncode, 1)
        self.assertIn('CONVERTER_REFUSED', p.stdout)
        self.assertNotIn('@@CONVERTER_OK@@', p.stdout)


class TestTemplatePart(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='p5tp-', dir=TMP_BASE)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.D = os.path.join(self.tmp, 'D')                       # stands in for D: (MH_LOCAL_ROOTS)
        self.src = os.path.join(self.D, 'metahuman', 'mh01')       # stands in for TEMPLATE_SRC
        for p in (mock.patch.object(BG, 'MH_LOCAL_ROOTS', (self.D,)), mock.patch.object(MB, 'TEMPLATE_SRC', self.src)):
            p.start()
            self.addCleanup(p.stop)
        self.pinsets = os.path.join(self.D, 'pinsets')
        self.f = write(os.path.join(self.src, 'manifest.json'), b'{"fixture": 1}')

    def test_r3a_and_full_ship_the_converter_and_the_template(self):
        for prof in ('r3a', 'full'):
            self.assertIn('vendor', MB.PROFILES[prof])
            self.assertIn('template', MB.PROFILES[prof])
        self.assertNotIn('hair', MB.PROFILES['r3a'] + MB.OPTIONAL_PARTS['r3a'])
        self.assertEqual(MB.PART_PREFIX['template'], 'mh/template/mh01/')
        self.assertEqual((MB.TEMPLATE, MB.TEMPLATE_ARG), ('mh/template/mh01', 'mh:/root/m1v2/mh/template/mh01'))
        self.assertEqual(SIDE.TEMPLATE_REL, MB.TEMPLATE)
        self.assertEqual(SIDE.CONVERTER_ZIP.split('/', 1)[0], 'vendor')

    @needs_styles
    def test_the_template_rule(self):
        rs = [r for r in MB.rules(('template',)) if r.name == 'mh_template']
        self.assertEqual(len(rs), 1)
        r = rs[0]
        self.assertEqual((r.cls, r.pattern, r.pin, r.roles, r.src_roots),
                         ('mh', 'mh/template/mh01/**', 'pinset:template', MB.SERVER_RENDER, (self.src,)))
        self.assertEqual(BG.allowlist_problems(MB.rules(MB.PARTS)), [])
        self.assertEqual([x.name for x in MB.rules(MB.PARTS) if BG.rule_covers(x, 'mh/template/mh01/manifest.json')],
                         ['mh_template'])

    def plan(self, src):
        return [{'box': 'mh/template/mh01/manifest.json', 'sha256': BG.sha_file(self.f), 'src': src, 'via': None}]

    def test_the_guard_takes_template_files_only_from_the_mh01_folder_to_server_and_render(self):
        rs = MB.rules(('template',))
        pins = {'pinset:template': {'mh/template/mh01/manifest.json': BG.sha_file(self.f)}}
        for role in ('server', 'render'):
            v = BG.check_plan(self.plan(self.f), rs, role, pins)
            self.assertTrue(v['ok'], BG.verdict_text(v))
        self.assertFalse(BG.check_plan(self.plan(self.f), rs, 'judge', pins)['ok'])
        sib = write(os.path.join(self.D, 'metahuman', 'mh01x', 'manifest.json'), b'{"fixture": 1}')
        other = write(os.path.join(self.D, 'metahuman', 'mh02', 'manifest.json'), b'{"fixture": 1}')
        off = write(os.path.join(self.tmp, 'ext4', 'manifest.json'), b'{"fixture": 1}')
        for src in (sib, other, off, 'git:0123:mh01/manifest.json'):
            with self.subTest(src):
                self.assertFalse(BG.check_plan(self.plan(src), rs, 'server', pins)['ok'])

    def make(self, spec):
        sp = write(os.path.join(self.tmp, f'spec_{len(os.listdir(self.tmp))}.json'), json.dumps(spec))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                return MB.make_pinset('template', sp, d=self.pinsets), out.getvalue()
            except SystemExit as e:
                return None, out.getvalue() + '\n@@EXIT@@ ' + str(e)

    def test_make_pinset_takes_regular_files_of_the_mh01_folder_only(self):
        box = 'mh/template/mh01/manifest.json'
        link = os.path.join(self.src, 'link.json')
        os.symlink(self.f, link)
        fifo = os.path.join(self.src, 'fifo.json')
        os.mkfifo(fifo)
        sib = write(os.path.join(self.D, 'metahuman', 'mh01x', 'manifest.json'), b'{"fixture": 1}')
        off = write(os.path.join(self.tmp, 'ext4', 'manifest.json'), b'{"fixture": 1}')
        for src, text in ((link, 'not an absolute path to a regular file'),
                          (fifo, 'not an absolute path to a regular file'),
                          (os.path.join(self.src, 'dcc'), 'not an absolute path to a regular file'),
                          (sib, 'outside the mh01 folder'), (off, 'a MetaHuman source is not on D:'),
                          ('manifest.json', 'not an absolute path')):
            with self.subTest(text, src=src):
                h, out = self.make({box: src})
                self.assertIsNone(h)
                self.assertIn(text, out)
        self.assertFalse(os.path.exists(os.path.join(self.pinsets, 'template.json')))
        h, out = self.make({box: self.f})
        self.assertIsNotNone(h, out)
        self.assertIn('"files": 1', out)
        self.assertNotIn('manifest.json', out)                                # counts only, never a name
        self.assertEqual(MB.read_pinset('template', h, d=self.pinsets), {box: (self.f, BG.sha_file(self.f))})

    def test_read_pinset_refuses_a_hand_made_row_outside_the_mh01_folder(self):
        other = write(os.path.join(self.D, 'metahuman', 'mh02', 'manifest.json'), b'{"fixture": 1}')
        p = write(os.path.join(self.pinsets, 'template.json'), json.dumps(
            {'format': MB.PINSET_FORMAT, 'part': 'template',
             'files': [{'box': 'mh/template/mh01/manifest.json', 'src': other, 'sha256': BG.sha_file(other)}]}))
        with self.assertRaises(SystemExit) as cm:
            MB.read_pinset('template', BG.sha_file(p), d=self.pinsets)
        self.assertIn('outside the mh01 folder', str(cm.exception))



LAZY_FILES = ('h1/groom.py', 'h1c/groom_coil.py', 'mh_hair/mh_groom.py', 'mh_hair2/mh_run.py', 'mh_hair2/mh_p1.py')
DL_FILE = os.path.join(ROOT, 'harness', 'difflocks_import.py')
DL_MISSING = file_reason(os.path.relpath(DL_FILE, ROOT), 'the DiffLocks importer',
                         'DiffLocks is a separate download, not distributed here')
CHILD_LAZY = r"""import json, sys, types
sys.dont_write_bytecode = True
ROOT, BLOCK = sys.argv[1], sys.argv[2] == 'block'
if BLOCK:
    sys.modules['difflocks_import'] = None          # 'import difflocks_import' raises ImportError
sys.path[:0] = [ROOT + '/mh_hair', ROOT + '/h1', ROOT + '/h1c', ROOT + '/harness']
import numpy as np
out = {}
try:
    import mh_groom
    out['imported'] = True
    out['proxy'] = type(mh_groom.dl).__name__
except ImportError as e:
    out['imported'] = False
    out['why'] = str(e)
if out['imported']:
    out['loaded_at_import'] = 'difflocks_import' in sys.modules and sys.modules['difflocks_import'] is not None
    try:
        mh_groom.align(types.SimpleNamespace(V0=np.zeros((3, 3))), '/nonexistent_body_dir')
        out['groom_call'] = 'returned'
    except ImportError as e:
        out['groom_call'] = 'ImportError'
    except Exception as e:
        out['groom_call'] = type(e).__name__
    try:
        f = mh_groom.dl.snap_roots                    # e3_build.py's use: mh_groom.dl.snap_roots(...)
        import difflocks_import
        out['dl_attr'] = 'same' if f is difflocks_import.snap_roots else 'other'
    except ImportError as e:
        out['dl_attr'] = 'ImportError'
        out['dl_why'] = str(e)
print(json.dumps(out))
"""


class TestLazyDifflocks(unittest.TestCase):
    """h1/groom.py, h1c/groom_coil.py, mh_hair/mh_groom.py, mh_hair2/mh_run.py and mh_hair2/mh_p1.py reach
    harness/difflocks_import.py (not in this repository; refused for boxes by bundle_guard's DENY) only through a lazy
    proxy: importing them never imports it; the first dl.<x> use does, and fails with an ImportError that names the
    importer where it is absent. The Blender half
    (import mh_run with it blocked; groom.dl.x resolves) runs in patch 5's Blender hold (lazy_blender_check.py)."""

    def child(self, mode):
        p = subprocess.run([sys.executable, '-I', '-B', '-c', CHILD_LAZY, ROOT, mode], capture_output=True, text=True,
                           timeout=300)
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        return json.loads(p.stdout.strip().splitlines()[-1])

    def test_mh_groom_imports_without_it_and_a_difflocks_call_fails_closed(self):
        r = self.child('block')
        if not r['imported']:
            self.fail(f'mh_groom did not import with difflocks_import blocked: {r.get("why")}')
        self.assertEqual(r['proxy'], '_LazyDL')
        self.assertEqual((r['groom_call'], r['dl_attr']), ('ImportError', 'ImportError'))
        self.assertIn('needs harness/difflocks_import.py', r['dl_why'])

    def test_module_dl_resolves_when_it_is_present(self):
        if not os.path.exists(DL_FILE):
            self.skipTest(DL_MISSING)
        r = self.child('present')
        self.assertTrue(r['imported'])
        self.assertFalse(r['loaded_at_import'])                    # still lazy: loaded at the first use only
        self.assertEqual(r['dl_attr'], 'same')

    def test_no_module_level_import_or_use_of_it_in_the_four_files(self):
        """Static: in each file the module body (outside def and class bodies) neither imports difflocks_import nor
        reads dl.<x>; dl is exactly one `dl = _LazyDL()`."""
        import ast

        def module_level(tree):
            todo = list(tree.body)
            while todo:
                n = todo.pop()
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                yield n
                todo.extend(ast.iter_child_nodes(n))

        for rel in LAZY_FILES:
            with self.subTest(rel):
                with open(os.path.join(ROOT, rel)) as f:
                    tree = ast.parse(f.read())
                top = list(module_level(tree))
                imports = [n for n in top if isinstance(n, (ast.Import, ast.ImportFrom)) and any(
                    'difflocks' in (a.name or '') for a in n.names) or isinstance(n, ast.ImportFrom) and
                    'difflocks' in (n.module or '')]
                self.assertEqual(imports, [], 'a module-level import of difflocks_import')
                uses = [n.lineno for n in top if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                        and n.value.id == 'dl']
                self.assertEqual(uses, [], f'dl.<x> read at import time (lines {uses})')
                assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == 'dl' for t in n.targets)]
                self.assertEqual(len(assigns), 1)
                self.assertEqual(ast.unparse(assigns[0].value), '_LazyDL()')

    def test_groom_n_outer_equals_the_importers_ict_outer_verts(self):
        """N_OUTER literal replaces an import-time dl read; equality test guards drift (coordinator). Skipped
        where harness/difflocks_import.py is absent."""
        import ast
        if not os.path.exists(DL_FILE):
            self.skipTest(DL_MISSING)

        def top_assign(path, name):
            with open(path) as f:
                got = [n for n in ast.parse(f.read()).body if isinstance(n, ast.Assign) and
                       any(getattr(t, 'id', None) == name for t in n.targets)]
            self.assertEqual(len(got), 1, f'{name} in {os.path.relpath(path, ROOT)}')
            return ast.literal_eval(got[0].value)
        self.assertEqual(top_assign(os.path.join(ROOT, 'h1', 'groom.py'), 'N_OUTER'),
                         top_assign(DL_FILE, 'ICT_OUTER_VERTS'))


AUDIT_B = ('h1/groom.py', 'h1/hairfit.py', 'h1c/coilgen.py', 'h1c/groom_coil.py', 'h1c/measure_coil.py',
           'harness/difflocks_import.py', 'harness/envrender.py', 'harness/hairtools.py', 'harness/sceneinfo.py',
           'mh_hair/mh_brows.py', 'mh_hair/mh_groom.py', 'mh_hair/mh_lashes.py', 'mh_hair/mh_manifest.py',
           'mh_hair/mh_scalp.py', 'mh_hair/mh_strands.py', 'mh_hair/mh_topology.py', 'mh_hair2/mh_run.py',
           'mh_hair2/mh_store.py', 'mh_trial/blender/mh_head.py', 'mh_trial/blender/mh_import.py',
           'mh_trial/blender/mh_parts.py', 'mh_trial/blender/mh_render.py', 'mh_trial/blender/mh_skin.py',
           'mh_trial/blender/ph_addon.py', 'mh_trial/blender/sss_calib.py', 'mh_trial/trial_spec.py',
           'mh_trial/ue/mh_generate.py', 'mh_trial/ue/timing.py', 'photoreal/photostyle.py', 'scene_server/cache.py',
           'scene_server/digest.py', 'scene_server/prim/__init__.py', 'scene_server/prim/camera.py',
           'scene_server/prim/env.py', 'scene_server/prim/eyes.py', 'scene_server/prim/hdri_manifest.py',
           'scene_server/prim/looks.py', 'scene_server/prim/skin.py', 'scene_server/prim/skinspec.py',
           'scene_server/wire.py', 'scene_server/worker.py')      # patch 5's audit, list (b): 41 repo files


class TestTemplateCode(unittest.TestCase):
    """R2, 17 Nov: every repo file the template load opened (the audit's list (b)) ships through exactly one code rule
    and the code roots, except harness/difflocks_import.py, which the guard refuses; the 15 new rules are exact paths
    to server and render boxes only."""

    @needs_styles
    def test_the_template_load_s_code_ships_and_the_difflocks_importer_does_not(self):
        rs = MB.rules(MB.PARTS, profile='r3a')
        self.assertEqual(len(AUDIT_B), 41)
        self.assertEqual(len(MB.TEMPLATE_CODE), 15)
        for rel in AUDIT_B:
            with self.subTest(rel):
                hit = BG.matching_rules(rs, 'code/' + rel)
                rooted = any(rel == r or rel.startswith(r + '/') for r in MB.CODE_ROOTS)
                if rel == 'harness/difflocks_import.py':
                    self.assertEqual(hit, [])
                    self.assertFalse(rooted)
                    self.assertTrue(BG.denied('code/' + rel))
                    continue
                self.assertEqual(len(hit), 1, [r.name for r in hit])
                self.assertTrue(rooted)
                self.assertEqual((hit[0].cls, hit[0].pin), ('code', 'git'))
                if rel in MB.TEMPLATE_CODE:
                    self.assertEqual((hit[0].pattern, hit[0].roles), ('code/' + rel, MB.SERVER_RENDER))
        self.assertEqual(set(MB.TEMPLATE_CODE), {r for r in AUDIT_B if r.startswith(('h1/', 'h1c/', 'mh_hair/',
                                                                                     'mh_hair2/', 'harness/hair'))})

    @needs_styles
    def test_a_judge_box_gets_none_of_the_template_code(self):
        rs = MB.rules(MB.PARTS, profile='r3a')
        plan = [{'box': 'code/' + p, 'sha256': '0' * 64, 'src': f'git:0123:{p}', 'via': None} for p in MB.TEMPLATE_CODE]
        pins = {'git': {e['box']: e['sha256'] for e in plan}}
        v = BG.check_plan(plan, rs, 'judge', pins)
        self.assertEqual(sorted(r['file'] for r in v['refused']), sorted('code/' + p for p in MB.TEMPLATE_CODE))
        self.assertTrue(BG.check_plan(plan, rs, 'server', pins)['ok'])

    @needs_git_object('HEAD', 'a git checkout of this repository (the code collection lists the tracked files)')
    def test_the_real_collection_holds_the_template_code(self):
        files = MB.code_files(MB.git('rev-parse', 'HEAD').strip(), dry=True, profile='r3a')
        self.assertEqual(set(MB.TEMPLATE_CODE) - set(files), set())
        self.assertNotIn('harness/difflocks_import.py', files)

if __name__ == '__main__':
    unittest.main(verbosity=2)
