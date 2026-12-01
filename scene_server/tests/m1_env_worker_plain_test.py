"""P3 stage C, plain: the worker's env seams that need no Blender. chargen scene_server, 16 Nov 2026. Plain Python
(worker.py imports bpy only inside its methods); no HDRI data (made-up manifest sets only).
    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_env_worker_plain_test.py
E-11  mh_env's pin (worker.mh_env_pin; stage C review MUST 1: git's tree id from the files, worker.git_tree_id) on a
      throwaway repository and its git archive extract (no .git): the tree is git's; the pin passes on the extract and
      the checkout (__pycache__ left out); a changed byte, an extra file (untracked, anywhere below, even empty), a
      missing file, a retargeted link, a short or malformed pin and no mh_env folder are refused; off its pin the
      worker refuses to build env (EnvFault naming the pin, nothing read from any manifest).
proc  the env process state (Q24 / SHOULD 4: one map's bytes changed refuses on the worker's load path; one manifest
      folder per process; the pins before the row; the build's error classes, EnvPrims stubbed: EnvFault for the
      server's faults, a Refusal for the agent's values; each env build path clears the other's state).
eps   prim/env.eps_of is a pure function of the shot key and is env_meter.draw_eps on the declared seed.
reply worker.serve names the fault class of an unexpected error ('env' for EnvFault, else 'worker'; SHOULD 3).
seams env_spec_sha256 leaves out part / up / key; the worker's spec check takes prim/env's spec; meter and replay
      call camera_exposure as draft 2 section 4.5 says (a stand-in EnvPrims records the calls) and carry the ev group
      (ev_meter, ev_clipped: a clipped meter through replay and shot_fields, SHOULD 1); shot_fields' exact HDRI and
      grey key sets (MUST 2) and its required ev_clipped / ev_meter; prim/env's copies of mh_env constants (EV_CLIP
      too) are mh_env's; the agent text never carries a path or an md5 (W11).
"""
import os
import random
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)
import m1_env_pure_test as T  # noqa: E402
import cache as C  # noqa: E402
import worker as W  # noqa: E402
from prim import env as E  # noqa: E402
from prim import hdri_manifest as HM  # noqa: E402

FACE = {'template': 'topo', 'rest_sha256': None, 'source': None}


def raised(fn, *a, **kw):
    """The exception fn raises (None if none): the tests assert its class, so a wrong class is a failed assertion
    (a mutant's kill by assertion), never an error."""
    try:
        fn(*a, **kw)
    except Exception as e:  # noqa: BLE001
        return e
    return None


def git(root, *a, text=True):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0', GIT_AUTHOR_NAME='t', GIT_AUTHOR_EMAIL='t@t',
               GIT_COMMITTER_NAME='t', GIT_COMMITTER_EMAIL='t@t', GIT_CONFIG_GLOBAL='/dev/null',
               GIT_CONFIG_SYSTEM='/dev/null')
    return subprocess.run(['git', '-C', root] + list(a), capture_output=True, text=text, check=True, env=env).stdout


class Pin(unittest.TestCase):
    """E-11 (M-24), stage C review MUST 1: mh_env's pin is git's TREE id of mh_env/, computed from the files
    (worker.git_tree_id), so it holds on a git archive extract with no .git (every box). A throwaway repository (a
    temp folder, removed after) holds mh_env/ with a sub-folder, a file git records as executable (set in git's
    index: no chmod), a symbolic link, and tests.py next to tests/ (git sorts a folder as its name plus '/'); its
    archive is extracted to another temp folder."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='p3pin-')
        git(self.root, 'init', '-q')
        for f, text in (('mh_env/a.py', 'x = 1\n'), ('mh_env/tests/t.py', 'y = 2\n'), ('mh_env/run.sh', 'echo\n'),
                        ('mh_env/notes.md', ''), ('mh_env/tests.py', 'z = 3\n'), ('other/b.py', 'x = 1\n')):
            os.makedirs(os.path.dirname(os.path.join(self.root, f)), exist_ok=True)
            with open(os.path.join(self.root, f), 'w') as fh:
                fh.write(text)
        os.symlink('a.py', os.path.join(self.root, 'mh_env', 'link.py'))
        git(self.root, 'add', '-A')
        git(self.root, 'update-index', '--chmod=+x', 'mh_env/run.sh')
        git(self.root, 'commit', '-q', '-m', 'one')
        self.tree = git(self.root, 'rev-parse', 'HEAD:mh_env').strip()
        self.box = tempfile.mkdtemp(prefix='p3pin-box-')
        tar = git(self.root, 'archive', '--format=tar', 'HEAD', 'mh_env', text=False)
        subprocess.run(['tar', '-x', '-C', self.box], input=tar, check=True)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)
        shutil.rmtree(self.box, ignore_errors=True)

    def write(self, f, text, root=None):
        p = os.path.join(root or self.box, f)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w') as fh:
            fh.write(text)

    def test_the_tree_hash_is_gits(self):
        """git_tree_id equals git rev-parse HEAD:mh_env on the archive extract (modes 100644, 100755, 120000 and a
        sub-tree). On the checkout, run.sh is 100755 in git's index only (its file on disk is not executable): a mode
        change, which git status shows too, so the checkout's tree differs and its pin refuses."""
        self.assertEqual(W.git_tree_id(os.path.join(self.box, 'mh_env')), self.tree)
        self.assertNotEqual(W.git_tree_id(os.path.join(self.root, 'mh_env')), self.tree)
        self.assertFalse(W.mh_env_pin(self.root, self.tree)[0])
        self.assertIn('mh_env/run.sh', git(self.root, 'status', '--porcelain'))
        self.assertTrue(os.access(os.path.join(self.box, 'mh_env', 'run.sh'), os.X_OK))
        self.assertTrue(os.path.islink(os.path.join(self.box, 'mh_env', 'link.py')))

    def test_the_pin_passes_on_a_git_archive_extract_with_no_git(self):
        self.assertFalse(os.path.exists(os.path.join(self.box, '.git')))
        self.assertEqual(W.mh_env_pin(self.box, self.tree), (True, self.tree, None))
        os.makedirs(os.path.join(self.box, 'mh_env', '__pycache__'))     # Python's bytecode cache is left out
        self.write('mh_env/__pycache__/a.cpython-311.pyc', 'bytecode')
        self.write('mh_env/tests/__pycache__/t.cpython-311.pyc', 'bytecode')
        self.assertTrue(W.mh_env_pin(self.box, self.tree)[0])

    def test_one_changed_byte_refuses(self):
        self.write('mh_env/a.py', 'x = 2\n')
        ok, got, why = W.mh_env_pin(self.box, self.tree)
        self.assertEqual((ok, got == self.tree), (False, False))
        self.assertIn('mh_env pin: mh_env is the tree', why)

    def test_an_untracked_extra_file_refuses(self):
        """Counted: every file, link and folder under mh_env/ is an entry of the tree (as git would add it), except a
        folder or file named __pycache__; so an extra file anywhere below, even an empty one, is another tree."""
        for f in ('mh_env/new.py', 'mh_env/tests/extra_test.py', 'mh_env/deep/x.json', 'mh_env/empty.txt'):
            with self.subTest(f=f):
                self.write(f, '' if f.endswith('.txt') else 'z = 1\n')
                self.assertFalse(W.mh_env_pin(self.box, self.tree)[0])
                os.remove(os.path.join(self.box, f))
                if f == 'mh_env/deep/x.json':
                    os.rmdir(os.path.join(self.box, 'mh_env', 'deep'))
                self.assertTrue(W.mh_env_pin(self.box, self.tree)[0])

    def test_a_missing_file_and_a_retargeted_link_refuse(self):
        os.remove(os.path.join(self.box, 'mh_env', 'notes.md'))
        self.assertFalse(W.mh_env_pin(self.box, self.tree)[0])
        self.write('mh_env/notes.md', '')
        self.assertTrue(W.mh_env_pin(self.box, self.tree)[0])
        os.remove(os.path.join(self.box, 'mh_env', 'link.py'))
        os.symlink('tests/t.py', os.path.join(self.box, 'mh_env', 'link.py'))
        self.assertFalse(W.mh_env_pin(self.box, self.tree)[0])

    def test_a_short_missing_or_malformed_pin_and_no_folder_refuse(self):
        """NIT W4: only git's full 40-hex tree id is a pin (no abbreviation); no mh_env folder fails closed."""
        for want in (self.tree[:12], self.tree[:39], self.tree.upper(), None, 'not a sha', self.tree + '0'):
            with self.subTest(want=str(want)[:12]):
                ok, _got, why = W.mh_env_pin(self.box, want)
                self.assertFalse(ok)
                self.assertIn('MH_ENV_TREE is not set', why)
        bare = tempfile.mkdtemp(prefix='p3pin-nomh-')
        try:
            got = raised(W.mh_env_pin, bare, self.tree)
            self.assertIsNone(got)
            ok, _got, why = W.mh_env_pin(bare, self.tree)
            self.assertFalse(ok)
            self.assertIn('cannot be read', why)
        finally:
            shutil.rmtree(bare, ignore_errors=True)

    def test_e11_the_worker_refuses_to_build_env_off_its_pin(self):
        """_env_process reads the pin first: off the pin, an env build is a server fault (EnvFault, naming the mh_env
        pin), never a build. NIT W5: the Scene's manifest folder is an empty temp folder, so nothing reads the real
        manifest even when the pin check is gone (the process state is restored after)."""
        keep = dict(W._ENV_PROC)
        empty = tempfile.mkdtemp(prefix='p3pin-noman-')
        try:
            W._ENV_PROC.clear()
            W._ENV_PROC['pin'] = W.mh_env_pin(self.box, 'f' * 40)
            sc = W.Scene({'out': self.root, 'hdri_manifest_dir': empty})
            got = raised(sc._env_process)
            self.assertIsInstance(got, W.EnvFault)
            self.assertIn('mh_env pin', str(got))
            self.assertNotIn('manifest', W._ENV_PROC)
        finally:
            W._ENV_PROC.clear()
            W._ENV_PROC.update(keep)
            shutil.rmtree(empty, ignore_errors=True)

    def test_f6_the_process_computes_the_pin_from_root_against_prim_envs_tree(self):
        """Stage C fix review SHOULD (mutant F6; the reviewer's probe is the model): _env_process itself computes the
        pin from ROOT/mh_env against prim/env.MH_ENV_TREE, with no pin set beforehand. ROOT is the throwaway extract
        (another tree): EnvFault naming the mh_env pin, nothing read from any manifest. With MH_ENV_TREE set to the
        extract's own tree the pin passes and the empty manifest folder is the fault (so the pin is the extract's)."""
        keep = dict(W._ENV_PROC)
        empty = tempfile.mkdtemp(prefix='p3pin-noman-')
        try:
            self.assertNotEqual(self.tree, E.MH_ENV_TREE)
            for want, pin_fault in ((E.MH_ENV_TREE, True), (self.tree, False)):
                with self.subTest(pin_fault=pin_fault):
                    W._ENV_PROC.clear()
                    with mock.patch.object(W, 'ROOT', self.box), mock.patch.object(E, 'MH_ENV_TREE', want):
                        got = raised(W.Scene({'out': self.root, 'hdri_manifest_dir': empty})._env_process)
                    self.assertIsInstance(got, W.EnvFault)
                    self.assertEqual('mh_env pin' in str(got), pin_fault, str(got)[:120])
                    self.assertNotIn('manifest', W._ENV_PROC)
                    self.assertEqual(W._ENV_PROC['pin'][0], not pin_fault)
        finally:
            W._ENV_PROC.clear()
            W._ENV_PROC.update(keep)
            shutil.rmtree(empty, ignore_errors=True)


class ReplyFault(unittest.TestCase):
    """SHOULD 3: worker.serve's reply names a server fault's class for the backend: 'fault' 'env' for an EnvFault,
    'worker' for any other unexpected error, and none on a refusal (Worker.dispatch stubbed; a Unix socket in a 0700
    temp folder on /tmp, removed after)."""

    def test_the_reply_names_the_fault_class(self):
        import threading
        import wire
        raised = [W.EnvFault('env: env.hdri: FileNotFoundError'), KeyError('x'), W.Refusal('no', 'no')]

        def dispatch(self_, msg, blobs):
            if msg['op'] == 'close':
                self_.closing = True
                return {'bye': True}, []
            raise raised.pop(0)
        d = tempfile.mkdtemp(prefix='p3sock-', dir='/tmp' if os.path.isdir('/tmp') else None)
        try:
            with mock.patch.object(W.Worker, 'dispatch', dispatch):
                th = threading.Thread(target=W.serve, args=(d, {'out': d}, 30.0), daemon=True)
                th.start()
                conn = wire.Conn(wire.connect_unix(os.path.join(d, 'worker.sock'), timeout=30.0))
                got = []
                for i in range(3):
                    conn.send({'op': 'materialize', 'id': i + 1})
                    got.append(conn.recv(timeout=30.0)[0])
                conn.send({'op': 'close', 'id': 4})
                self.assertEqual(conn.recv(timeout=30.0)[0].get('ok'), {'bye': True})
                conn.close()
                th.join(30.0)
        finally:
            shutil.rmtree(d, ignore_errors=True)
        self.assertEqual([r.get('fault') for r in got], ['env', 'worker', None])
        self.assertEqual([bool(r.get('refused')) for r in got], [False, False, True])
        self.assertTrue(got[0]['error'].startswith('EnvFault: env: env.hdri'))


class ProcessState(unittest.TestCase):
    """The env process state and the build paths (stage C review SHOULD 4 / Q24 and NITs), with a fake manifest set
    (made-up ids; T.fake_set) and the pin stubbed; the process state is restored after each test."""

    def setUp(self):
        self.keep = dict(W._ENV_PROC)
        W._ENV_PROC.clear()
        self.raw, self.sha, self.dir = T.fake_set(4)
        self.mfst = HM.parse(self.raw, self.sha)
        self.bad = tempfile.mkdtemp(prefix='p3q24-')
        shutil.rmtree(self.bad)
        shutil.copytree(self.dir, self.bad)
        m = sorted(os.listdir(os.path.join(self.bad, HM.MAPS_DIR)))[0]          # one map's bytes changed
        with open(os.path.join(self.bad, HM.MAPS_DIR, m), 'ab') as fh:
            fh.write(b'!')
        self.out = tempfile.mkdtemp(prefix='p3proc-')

    def tearDown(self):
        W._ENV_PROC.clear()
        W._ENV_PROC.update(self.keep)
        for d in (self.dir, self.bad, self.out):
            shutil.rmtree(d, ignore_errors=True)

    def proc(self, folder):
        """_env_process on `folder` with the pin stubbed and the strict step marked done (env_stats is not read)."""
        W._ENV_PROC.clear()
        W._ENV_PROC.update({'pin': (True, E.MH_ENV_TREE, None), 'strict': 'stub'})
        with mock.patch.object(E, 'HDRI_MANIFEST_SHA256', self.sha):
            return W.Scene({'out': self.out, 'hdri_manifest_dir': folder})._env_process()

    def test_q24_one_changed_map_refuses_on_the_worker(self):
        """SHOULD 4 (W6): check_subset(maps=True) on the worker's load path: one map's bytes changed is a server fault
        (EnvFault, the subset named), and no manifest is held; the clean folder loads."""
        got = raised(self.proc, self.bad)
        self.assertIsInstance(got, W.EnvFault)
        self.assertIn('the drawable manifest, its subset or the strict set', str(got))
        self.assertNotIn('manifest', W._ENV_PROC)
        P = self.proc(self.dir)
        self.assertEqual((P['manifest'].ids, P['manifest_dir']), (self.mfst.ids, os.path.realpath(self.dir)))

    def test_one_manifest_folder_per_process(self):
        """NIT: a later build that names another manifest folder is refused (EnvFault); the same folder is served."""
        self.proc(self.dir)
        sc = W.Scene({'out': self.out, 'hdri_manifest_dir': self.bad})
        got = raised(sc._env_process)
        self.assertIsInstance(got, W.EnvFault)
        self.assertIn('another folder', str(got))
        same = W.Scene({'out': self.out, 'hdri_manifest_dir': self.dir + '/'})._env_process()
        self.assertEqual(same['manifest'].ids, self.mfst.ids)

    def test_the_pins_are_checked_before_the_row(self):
        """NIT: an HDRI spec made from another manifest is a server fault (EnvFault) whatever its row; a row of this
        manifest at another md5 (the pins right) is the agent-facing refusal with the one text."""
        self.proc(self.dir)
        sp = E.spec_of(T.doc_of([('env.set_hdri', {'hdri_id': self.mfst.ids[0]})]).slots, self.mfst)
        sc = W.Scene({'out': self.out, 'hdri_manifest_dir': self.dir})
        for w in ({'hdri_id': 'not_a_row', 'manifest_sha256': '0' * 64}, {'subset_sha256': '0' * 64}):
            with self.subTest(w=sorted(w)):
                got = raised(sc.build_env_p3, dict(sp, world=dict(sp['world'], **w)))
                self.assertIsInstance(got, W.EnvFault)
                self.assertIn('another manifest', str(got))
        got = raised(sc.build_env_p3, dict(sp, world=dict(sp['world'], md5='0' * 32)))
        self.assertIsInstance(got, W.Refusal)
        self.assertEqual(got.agent_text, E.unknown_hdri_text(self.mfst.ids[0]))

    def test_the_build_classifies_mh_envs_errors(self):
        """SHOULD 3 (draft 2 section 4.3): an error of mh_env's during the build calls (EnvPrims and env_stats stubbed:
        no bpy) is a server fault (EnvFault, exactly) for a missing file, an OSError, a strict-set miss (on env.hdri or
        on a light reading the HDRI's mean) and env.hdri's md5 check, and a Refusal with the agent text for the
        agent's own light values; no env is kept after any of them."""
        self.proc(self.dir)
        sp = E.spec_of(T.doc_of([('env.set_hdri', {'hdri_id': self.mfst.ids[0]}),
                                 ('env.add_light', {'kind': 'softbox', 'power_w': 40.0, 'name': 'key'})]).slots,
                       self.mfst)

        # mh_env's StrictFrozenError is a FrozenStatsError, a RuntimeError. The stand-in is a ValueError on purpose:
        # the build must catch it by its own class, before the agent-value branch (ValueError) could take it.
        class StrictFrozenError(ValueError):
            pass
        stats = types.ModuleType('env_stats')
        stats.StrictFrozenError = StrictFrozenError
        cases = [('env.hdri', FileNotFoundError('no file'), W.EnvFault), ('env.hdri', OSError('io'), W.EnvFault),
                 ('env.hdri', StrictFrozenError('miss'), W.EnvFault), ('env.light', StrictFrozenError('miss'), W.EnvFault),
                 ('env.hdri', ValueError('md5 ' + 'a' * 32 + ' is not the row'), W.EnvFault),
                 ('env.light', ValueError('power_w 5000 is above 2000'), W.Refusal)]
        for tool, exc, want in cases:
            with self.subTest(tool=tool, exc=type(exc).__name__):
                def table(_self, tool=tool, exc=exc):
                    class Table(dict):
                        def __missing__(self_, k):
                            def call(**kw):
                                if k == tool:
                                    raise exc
                            return call
                    return Table()
                prims = types.ModuleType('env_prims')
                prims.EnvPrims = type('EnvPrims', (), {'__init__': lambda self_, env, target=None: None,
                                                       'table': table})
                sc = W.Scene({'out': self.out, 'hdri_manifest_dir': self.dir})
                sc.stage = types.SimpleNamespace(env=None, ctr=(0.0, 0.0, 0.0))
                with mock.patch.dict(sys.modules, {'env_prims': prims, 'env_stats': stats}):
                    got = raised(sc.build_env_p3, sp)
                self.assertIs(type(got), want)
                self.assertEqual((sc.env_prims, sc.env_record), (None, None))
                if want is W.Refusal:
                    self.assertEqual(got.agent_text, 'env.light: power_w 5000 is above 2000')

    def test_each_env_build_path_clears_the_other_paths_state(self):
        """NIT: the M0 rig path leaves no P3 env state (env_prims / env_record / env_calls / env_body), and a P3 build,
        failed or not, leaves no M0 rig_info (a failed one leaves no env either)."""
        sc = W.Scene({'out': self.out})
        sentinel = object()
        sc.env_prims = sc.env_record = sc.env_calls = sc.env_body = sentinel
        stub = types.ModuleType('mh_render')
        stub.set_lights = lambda env, ctr, rig, info: info.update(lights=['k', 'f', 'r'])
        sc.stage = types.SimpleNamespace(env=None, ctr=(0.0, 0.0, 0.0))
        with mock.patch.dict(sys.modules, {'mh_render': stub}):
            sc.build_env({'rig': 'studio', 'az_offset_deg': 20.0})
        self.assertEqual((sc.env_prims, sc.env_record, sc.env_calls, sc.env_body), (None,) * 4)
        self.assertEqual(sc.rig_info, {'rig': 'studio', 'az_offset_deg': 20.0, 'lights': ['k', 'f', 'r']})
        sc.env_prims = sc.env_record = sc.env_calls = sc.env_body = sentinel
        self.assertIsInstance(raised(sc.build_env, {'version': 'not env_v1', 'world': {}, 'lights': []}), W.Refusal)
        self.assertIsNone(sc.rig_info)
        self.assertEqual((sc.env_prims, sc.env_record, sc.env_calls, sc.env_body), (None,) * 4)


class Seams(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.sha, cls.dir = T.fake_set(4)
        cls.mfst = HM.parse(cls.raw, cls.sha)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def spec(self, calls):
        return E.spec_of(T.doc_of(calls).slots, self.mfst)

    def test_eps_is_a_pure_function_of_the_shot_key(self):
        """M-19: eps_of(key) is env_meter's one gauss draw (sigma env_meter.EPS_SIGMA_EV) on random.Random(seed), the
        seed declared in Q9, scaled to prim/env's narrower EPS_SIGMA_EV and clipped to [EPS_FLOOR_EV, EPS_CLIP_EV];
        the same key gives the same eps, other keys other values."""
        M = T.env_draw() and __import__('env_meter')
        keys = [{'view': v, 'face': f} for v in ('front', 'left34') for f in ('a', 'b', 'c')]
        got = [E.eps_of(k) for k in keys]
        self.assertEqual(got, [E.eps_of(k) for k in keys])
        import hashlib
        seeds = [int.from_bytes(hashlib.sha256(b'chargen p3 eps v1|' + E.canonical(k)).digest()[:8], 'big')
                 for k in keys]
        want = [round(max(E.EPS_FLOOR_EV, min(E.EPS_CLIP_EV, random.Random(s).gauss(0.0, M.EPS_SIGMA_EV)
                                              * E.EPS_SIGMA_EV / M.EPS_SIGMA_EV)), 4) for s in seeds]
        self.assertEqual(got, want)
        self.assertGreater(len(set(got)), 3)
        self.assertTrue(all(E.EPS_FLOOR_EV <= x <= E.EPS_CLIP_EV for x in got))

    def test_prim_env_constants_are_mh_envs(self):
        D = T.env_draw()
        import env_meter as M
        self.assertEqual(E.FACE_BOX, tuple(D.FACE_BOX))
        # the exposure noise is narrower than mh_env's on purpose (prim/env.py), with a floor under the metered
        # exposure: a shot is never darker than EPS_FLOOR_EV below it
        self.assertLess(E.EPS_SIGMA_EV, M.EPS_SIGMA_EV)
        self.assertLess(E.EPS_CLIP_EV, M.EPS_CLIP_EV)
        self.assertTrue(-E.EPS_CLIP_EV <= E.EPS_FLOOR_EV < 0.0)
        self.assertEqual(E.ENV_VERSION, D.ENV_VERSION)
        self.assertEqual(E.COLOUR_MODEL, D.COLOUR_MODEL)

    def test_env_spec_sha256_leaves_out_part_up_and_key(self):
        sp = self.spec([('env.set_hdri', {'hdri_id': self.mfst.ids[0]})])
        a = dict(C.with_keys({'face': FACE, 'env': sp}))['env']
        b = dict(C.with_keys({'face': dict(FACE, rest_sha256='c' * 64), 'env': sp}))['env']
        self.assertNotEqual(a['key'], b['key'])
        self.assertEqual(E.env_spec_sha256(a), E.env_spec_sha256(b))
        self.assertEqual(E.env_spec_sha256(a), E.env_spec_sha256(sp))
        self.assertEqual(E.spec_sha256(sp), E.env_spec_sha256(sp))

    def test_the_worker_takes_prim_envs_spec(self):
        sp = self.spec(E.start_calls())
        order = C.with_keys({'face': FACE, 'env': sp})
        self.assertIsNone(W.spec_problems(order, C.PartCache()))
        bad = [(p, dict(s, world={'kind': 'sky'}) if p == 'env' else s) for p, s in order]
        got = W.spec_problems(bad, C.PartCache())               # NIT W10: an assertion, never a TypeError on None
        self.assertIsInstance(got, str)
        self.assertIn('world', got)
        nine = [(p, dict(s, lights=[{}] * 9) if p == 'env' else s) for p, s in order]
        got = W.spec_problems(nine, C.PartCache())              # NIT W9
        self.assertIsInstance(got, str)
        self.assertIn('lights', got)
        m0 = C.with_keys({'face': FACE, 'env': {'rig': 'studio', 'az_offset_deg': 20.0}})
        self.assertIsNone(W.spec_problems(m0, C.PartCache()))         # the M0 rig spec still passes

    @staticmethod
    def stand(calls, ev_meter=1.2):
        """A stand-in EnvPrims that records what camera_exposure was called with and answers as mh_env does (the EV
        clipped to +-10)."""
        class Stand:
            def camera_exposure(self, **kw):
                calls.append(kw)
                if kw.get('ev') is not None:
                    return {'tool': 'camera.exposure', 'args': kw, 'set': {'ev': kw['ev'], 'metered': False}}
                ev = round(max(-10.0, min(10.0, ev_meter + kw['eps_ev'])), 4)
                return {'tool': 'camera.exposure', 'args': dict(kw, ev=ev),
                        'set': {'ev': ev, 'ev_meter': ev_meter, 'E': 2.0, 'E_world': 1.0, 'E_lights': [1.0],
                                'metered': True}}
        return Stand()

    def test_meter_and_replay_call_camera_exposure_as_section_4_5_says(self):
        """M-18: replay passes the recorded ev (camera_exposure then sets it and never meters); the meter passes
        mode 'incident', the card the camera faces (explicit) and eps. Stage C review SHOULD 1: the meter returns
        mh_env's ev_meter; replay passes the recorded ev_meter and ev_clipped through."""
        calls = []
        m = E.meter(self.stand(calls), 20.0, -3.0, 0.3)
        r = E.replay(self.stand(calls), m['ev'], m['eps'], 20.0, -3.0, m['ev_meter'], m['ev_clipped'])
        self.assertEqual(calls[0], {'mode': 'incident', 'eps_ev': 0.3, 'face_box': E.FACE_BOX, 'card_az_deg': 20.0,
                                    'card_el_deg': -3.0})
        self.assertEqual(calls[1].get('ev'), 1.5)
        self.assertEqual((m['metered'], r['metered'], r['ev']), (True, False, 1.5))
        self.assertEqual((m['ev_meter'], r['ev_meter'], m['ev_clipped'], r['ev_clipped']), (1.2, 1.2, False, False))
        with self.assertRaises(TypeError):                     # the recorded bool, never a default
            E.replay(self.stand(calls), 1.5, 0.3, 20.0, -3.0, 1.2, None)

    def test_a_clipped_meter_keeps_ev_clipped_through_replay_and_shot_fields(self):
        """SHOULD 1: ev_meter 9.8 with eps +0.3 is clipped (10.1 > 10; without eps it would not be), and so
        is 12.0 with eps 0; not 9.8 with eps -0.3. The replay of a clipped shot and the shot fields of the meter and of
        the replay say ev_clipped True."""
        sp = E.spec_of(T.doc_of([('env.set_grey_world', {'level': 0.4})]).slots, self.mfst)
        for ev_meter, eps, want in ((9.8, 0.3, True), (12.0, 0.0, True), (9.8, -0.3, False), (-9.9, -0.2, True)):
            with self.subTest(ev_meter=ev_meter, eps=eps):
                calls = []
                m = E.meter(self.stand(calls, ev_meter), 0.0, 0.0, eps)
                self.assertIs(m['ev_clipped'], want)
                self.assertEqual(m['ev_meter'], ev_meter)
                r = E.replay(self.stand(calls), m['ev'], m['eps'], 0.0, 0.0, m['ev_meter'], m['ev_clipped'])
                for src in (m, r):
                    f = E.shot_fields(sp, {'lights': []}, src, self.mfst, 'c' * 40)
                    self.assertEqual((f['ev_clipped'], f['ev_meter'], f['ev']), (want, ev_meter, m['ev']))

    def test_shot_fields_require_ev_clipped_and_ev_meter(self):
        sp = E.spec_of(T.doc_of([('env.set_grey_world', {'level': 0.4})]).slots, self.mfst)
        full = {'ev': 1.0, 'ev_meter': 0.9, 'eps': 0.1, 'metered': True, 'ev_clipped': False}
        for k in ('ev_clipped', 'ev_meter'):
            with self.subTest(missing=k):
                with self.assertRaises(KeyError):
                    E.shot_fields(sp, {'lights': []}, {x: v for x, v in full.items() if x != k}, self.mfst, 'c' * 40)
        with self.assertRaises(TypeError):
            E.shot_fields(sp, {'lights': []}, dict(full, ev_clipped=0), self.mfst, 'c' * 40)
        got = raised(E.shot_fields, dict(sp, world=dict(sp['world'], kind='sky')), {'lights': []}, full, self.mfst,
                     'c' * 40)                              # a world kind that is neither: refused, never a record
        self.assertIsInstance(got, ValueError)

    def test_ev_clip_is_mh_envs(self):
        """NIT: prim/env.EV_CLIP is the clip mh_env's camera_exposure hard-codes (np.clip(ev_m + eps, -10, 10)), read
        from mh_env/env_prims.py's source."""
        import re
        src = open(os.path.join(W.ROOT, 'mh_env', 'env_prims.py')).read()
        got = re.findall(r'np\.clip\(ev_m \+ float\(eps_ev\), (-?[0-9.]+), (-?[0-9.]+)\)', src)
        self.assertEqual(len(got), 1)
        self.assertEqual((float(got[0][0]), float(got[0][1])), (-E.EV_CLIP, E.EV_CLIP))

    def test_agent_text_never_carries_a_path_or_an_md5(self):
        """NIT W11: a '/' or '\\' path, or 32 hex digits anywhere (quoted, next to punctuation, upper case, past the
        200-character clip) gives the fixed text; a plain message on the agent's values passes, clipped."""
        md5 = 'd41d8cd98f00b204e9800998ecf8427e'
        fixed = 'env.light: a value is outside what the renderer takes'
        for msg in (f'file /mnt/x/{md5}.exr', 'C:\\hdri\\a.exr', f"md5 '{md5}' is not the row's", f'md5={md5},',
                    f'({md5.upper()})', 'x' * 190 + ' ' + md5):
            with self.subTest(msg=msg[:24]):
                self.assertEqual(W._env_agent_text('env.light', ValueError(msg + '\nsecond line')), fixed)
        self.assertEqual(W._env_agent_text('env.light', ValueError('power_w 5000 is above 2000\nmore')),
                         'env.light: power_w 5000 is above 2000')
        self.assertEqual(len(W._env_agent_text('env.light', ValueError('y' * 400))), len('env.light: ') + 200)

    # stage C review MUST 2: the exact key sets (verbatim in P3's hand-back for P4 and P12)
    HDRI_KEYS = {'world_kind', 'hdri_id', 'hdri_md5', 'hdri_files_hash', 'rotation_deg', 'strength', 'reference_k',
                 'stats_sha256', 'stats_label', 'stats_subset_sha256', 'manifest_sha256', 'env_version',
                 'mh_env_commit', 'colour_model', 'env_spec_sha256', 'lights', 'ev', 'ev_meter', 'eps', 'face_box',
                 'ev_clipped', 'metered', 'n_lights_built'}
    GREY_KEYS = {'world_kind', 'level', 'rgb', 'reference_k', 'manifest_sha256', 'env_version', 'mh_env_commit',
                 'colour_model', 'env_spec_sha256', 'lights', 'ev', 'ev_meter', 'eps', 'face_box', 'ev_clipped',
                 'metered', 'n_lights_built'}
    METERED = {'ev': 1.0, 'ev_meter': 0.9, 'eps': 0.1, 'metered': True, 'ev_clipped': False}

    def test_shot_fields_hold_section_4_6_hdri(self):
        sp = self.spec([('env.set_hdri', {'hdri_id': self.mfst.ids[0], 'rotation_deg': 30.0}),
                        ('env.add_light', {'kind': 'softbox', 'power_w': 40.0, 'name': 'key'})])
        f = E.shot_fields(sp, {'lights': [{}]}, self.METERED, self.mfst, 'abc1234')
        self.assertEqual(set(f), self.HDRI_KEYS)
        self.assertEqual(set(f), set(E.SHOT_KEYS_COMMON + E.SHOT_KEYS_HDRI))     # review G7: the constants too
        self.assertEqual(len(E.SHOT_KEYS_COMMON + E.SHOT_KEYS_HDRI), 23)
        row = self.mfst.rows[self.mfst.ids[0]]
        self.assertEqual((f['world_kind'], f['hdri_id'], f['hdri_md5'], f['hdri_files_hash'], f['rotation_deg'],
                          f['strength']), ('hdri', self.mfst.ids[0], row['md5'], row['files_hash'], 30.0, 1.0))
        self.assertEqual((f['stats_sha256'], f['stats_label'], f['stats_subset_sha256'], f['manifest_sha256']),
                         (self.mfst.sources['frozen_sha256'], 'frozen', self.mfst.subset['sha256'], self.mfst.sha256))
        self.assertEqual((f['env_version'], f['colour_model'], f['mh_env_commit']), (E.ENV_VERSION, 'bradford', 'abc1234'))
        self.assertEqual(f['env_spec_sha256'], E.env_spec_sha256(sp))
        self.assertEqual((f['ev'], f['ev_meter'], f['eps'], f['ev_clipped'], f['metered'], f['n_lights_built']),
                         (1.0, 0.9, 0.1, False, True, 1))

    def test_shot_fields_grey_follow_the_0851_ruling(self):
        """MUST 2: a grey world has level and rgb, and none of the hdri_* or stats keys, rotation_deg or strength."""
        sp = self.spec([('env.set_grey_world', {'level': 0.4, 'rgb': [0.5, 0.5, 0.52]})])
        f = E.shot_fields(sp, {'lights': []}, self.METERED, self.mfst, 'abc1234')
        self.assertEqual(set(f), self.GREY_KEYS)
        self.assertEqual(set(f), set(E.SHOT_KEYS_COMMON + E.SHOT_KEYS_GREY))     # review G7: the constants too
        self.assertEqual(len(E.SHOT_KEYS_COMMON + E.SHOT_KEYS_GREY), 17)
        self.assertEqual((f['world_kind'], f['level'], f['rgb'], f['reference_k']), ('grey', 0.4, [0.5, 0.5, 0.52],
                                                                                      E.NEUTRAL_K))
        self.assertEqual(f['manifest_sha256'], self.mfst.sha256)
        self.assertEqual(f['lights'], [])

    def test_match_ok_accepts_p3_env_spec(self):
        sp = self.spec([('env.set_hdri', {'hdri_id': self.mfst.ids[0], 'rotation_deg': 30.0})])
        m = {
            'camera': {'location': [0.0, -1.8, 1.6], 'rotation_euler': [1.5, 0.0, 0.0], 'lens_mm': 85.0},
            'held': {'ctr': [0.0, 0.0, 1.5], 'span': 0.14, 'eyes': [[0.03, 0.0, 1.6], [-0.03, 0.0, 1.6]],
                     'face_rest_sha': 'a' * 64,
                     'floors': {v: {'floor': 0.4, 'floor_cons': 0.7} for v in W.VIEW_YAW}},
            'wb': {'kelvin_applied': 5500.0, 'kelvin_asked': 5500.0, 'kelvin_clamped': False,
                   'reference_k': 5500.0, 'valid_kelvin': [1800, 10000], 'tint_offset': 0.0},
            'ev': 0.0,
            'view_dir': {'yaw': 0.0, 'pitch': 3.0, 'roll': 0.0},
            'env_spec': sp,
            'env_spec_sha256': E.env_spec_sha256(sp),
        }
        self.assertTrue(W._match_ok(m))
        self.assertFalse(W._match_ok(dict(m, env_spec_sha256='0' * 64)))
        self.assertFalse(W._match_ok(dict(m, env_spec=dict(sp, world={'kind': 'bad'}))))


if __name__ == '__main__':
    unittest.main(verbosity=2)
