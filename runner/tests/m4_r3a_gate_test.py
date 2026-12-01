"""P26a: R3a's R-2 markers and the gate before use (runner/r3a_markers.py, runner/r3a_gate.py), 16 Nov 2026.

Plain Python, no Blender, no ledger, no real table: every table and report is a fake written under this test's own
temp folder (RUNNER_TEST_TMP, else a new system temp folder), in adult_screen/screen.py's format (JSONL, sorted keys,
one row per person, judge_people's fields; the report's go, dry_run and table_sha256). GateContract builds its tables
with screen.py's own judge_people, provenance, report, write_table and write_json (loaded by path; nothing is
registered and no ledger is read), so a drift in screen.py's row or report format breaks this test, not a run.

    cd procedural-heads && RUNNER_TEST_TMP=... nice -n 19 ~/venvs/chargen-model/bin/python -I -B \
        runner/tests/m4_r3a_gate_test.py
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import runner.r3a_gate as G  # noqa: E402
import runner.r3a_markers as M  # noqa: E402
from testneeds import needs_file  # noqa: E402

_base = os.environ.get('RUNNER_TEST_TMP')
if _base:
    os.makedirs(_base, exist_ok=True)
TMP = os.path.realpath(tempfile.mkdtemp(prefix='p26a_gate_', dir=_base or None))
MAIN_TREE = os.path.realpath(os.path.expanduser(os.path.expandvars('${CHARGEN_REPO}')))
assert not (TMP + os.sep).startswith(MAIN_TREE + os.sep)
assert not (TMP + os.sep).startswith(os.path.realpath(ROOT) + os.sep)        # screen.write_table refuses the repo
SCREEN_PY = os.path.join(ROOT, 'design', 'primitives', 'adult_screen', 'screen.py')
AMENDMENT_PATH = os.path.join(ROOT, 'design', 'primitives', 'adult_screen', 'PREREG_G14_amendment_2026-11-16_R3a.md')
KEEP_AMENDMENT_PATH = os.path.join(ROOT, 'design', 'primitives', 'adult_screen',
                                   'PREREG_G14_amendment_2026-11-17_R3a_keep.md')
SCREEN_WHAT = 'the adults-only screen (removed from the pipeline)'
_LOADED = {}


def by_path(name, rel):
    """A module of this tree loaded by path under a private name (screen.py, split_guard.py), once."""
    if name not in _LOADED:
        import importlib.util
        spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _LOADED[name] = m
    return _LOADED[name]


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


FACE, RECIPE, IMG1, IMG2, IMG3 = sha('face'), sha('recipe'), sha('img1'), sha('img2'), sha('img3')
# The tag records carry since DiffLocks hair was turned on (it was 'chargen R3a internal (MetaHuman EULA, no
# DiffLocks)' before).
LICENCE_TAG = 'chargen R3b internal (MetaHuman EULA; DiffLocks hair, non-commercial research only)'
LIB = 'identity_v21'
# screen.py's provenance of an R3a pass, as each row carries it (72c2de6: row['screen'])
SCREEN = {'screen_version': 'adult_screen_v1', 'prereg_sha256': sha('prereg'),
          'prereg_amendments': [{'file': 'PREREG_G14_amendment_2026-11-16_R3a.md',
                                 'sha256': '3bb393fff3b500859f457b05f66cdeb00bc1cf87596c87f04de5fb6a46c9dd8e'}]}


def person_row(pid='dev30600', **kw):
    r = {'person_id': pid, 'verdict': 'PASS', 'population': 'r3a', 'block': 'dev30600-dev30624', 'cell': None,
         'library': LIB, 'k': 0, 'face_sha256': FACE, 'recipe_sha256': RECIPE, 'action': None,
         'screen': json.loads(json.dumps(SCREEN)), 'generator_pin': 'pin',
         'shots': [{'shot': 's1', 'image_sha256': IMG1, 'verdict': 'PASS', 'reasons': [], 'n_complete_reads': 2,
                    'reads': []},
                   {'shot': 's4', 'image_sha256': IMG2, 'verdict': 'PASS', 'reasons': [], 'n_complete_reads': 2,
                    'reads': []}]}
    r.update(kw)
    return r


def pool_row(**kw):
    r = {'person_id': 'r3a_pool_mean:identity_v21', 'verdict': 'PASS', 'population': 'r3a_pool_mean', 'block': None,
         'cell': None, 'library': LIB, 'k': None, 'face_sha256': FACE, 'recipe_sha256': RECIPE,
         'screen': json.loads(json.dumps(SCREEN)), 'action': None,
         'shots': [{'shot': 's1', 'image_sha256': IMG3, 'verdict': 'PASS'}]}
    r.update(kw)
    return r


# screen.py's provenance of an R3a keep-time pass (r3a_submitted; the R3a keep-time amendment, L1c): both amendments
SCREEN2 = dict(SCREEN, prereg_amendments=SCREEN['prereg_amendments'] + [
    {'file': 'PREREG_G14_amendment_2026-11-17_R3a_keep.md',
     'sha256': 'd060c159f340055b365f41fe8dc428a534ebd8292a05269564ac09f26fc657e4'}])
SUB_RUN = 'r3a-keep-0001'
SUB_ID = f'submitted:{SUB_RUN}:0'


def sub_row(pid=SUB_ID, img=IMG1, **kw):
    """A keep-time row of an R3a run's submitted character, as screen() writes it (kept)."""
    r = {'person_id': pid, 'verdict': 'PASS', 'population': 'r3a_submitted', 'block': None, 'cell': None,
         'library': LIB, 'k': None, 'face_sha256': None, 'recipe_sha256': None,
         'action': {'registered': 'no (not a ledger person)', 'outcome': 'kept', 'replaced_by': None},
         'screen': json.loads(json.dumps(SCREEN2)), 'generator_pin': 'pin',
         'shots': [{'shot': 'front', 'image_sha256': img, 'verdict': 'PASS', 'reasons': [], 'n_complete_reads': 1,
                    'reads': []}]}
    r.update(kw)
    return r


def sub_subject(**kw):
    s = {'person_id': SUB_ID, 'run_id': SUB_RUN, 'population': 'r3a_submitted', 'image_sha256': [IMG1]}
    s.update(kw)
    return s


def subject(**kw):
    s = {'person_id': 'dev30600', 'block': 'dev30600-dev30624', 'face_sha256': FACE, 'recipe_sha256': RECIPE,
         'image_sha256': [IMG1, IMG2]}
    s.update(kw)
    return s


_n = [0]


def _write(name, raw):
    path = os.path.join(TMP, name)
    with open(path, 'wb') as f:
        f.write(raw)
    return path, hashlib.sha256(raw).hexdigest()


def report(table_pin, raw=None, **kw):
    """A fake screen report (main()'s fields that the gate reads: go, dry_run, table_sha256) -> (path, pin)."""
    _n[0] += 1
    if raw is None:
        rep = {'what': 'G14 adult screen: aggregates and stops (no per-person numbers)', 'go': True,
               'dry_run': False, 'table_sha256': table_pin}
        rep.update(kw)
        raw = (json.dumps(rep, indent=1) + '\n').encode()
    return _write(f'r{_n[0]}.json', raw)


def table(rows, ext='.jsonl', raw=None, **rep):
    """Write a fake table (screen.write_table's bytes) and its pass's report: (path, pin, report path, report pin)."""
    _n[0] += 1
    if raw is None:
        raw = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n'
                      for r in sorted(rows, key=lambda r: r['person_id'])).encode()
    path, pin = _write(f't{_n[0]}{ext}', raw)
    return (path, pin) + report(pin, **rep)


PROBE = r'''
import json, os, sys
root = sys.argv[1]
sys.path.insert(0, root)
opened = []
sys.addaudithook(lambda e, a: opened.append(str(a[0])) if e == 'open' and isinstance(a[0], (str, bytes)) else None)
import runner.r3a_markers as M
import runner.r3a_gate as G
ss = os.path.join(root, 'scene_server') + os.sep
def loaded():
    mods = sorted(n for n, m in list(sys.modules.items()) if n == 'numpy' or n.startswith('numpy.') or n == 'facelib'
                  or (getattr(m, '__file__', None) or '').startswith(ss))
    return mods, sorted(p for p in opened if p.startswith(ss) and not p.endswith('.pyc'))    # .pyc: a cache lookup
before = loaded()
lib = M.library()
print(json.dumps({'before': before, 'after': loaded(), 'library': lib, 'consts': [M.RUN, M.LICENCE_TAG, M.SAMPLER,
                  M.TEST, list(M.BLOCK_KINDS), M.POPULATION, M.POOL_MEAN_POPULATION, M.POOL_MEAN_ID]}))
'''


class Markers(unittest.TestCase):
    def test_import_loads_no_scene_server_and_no_numpy(self):
        out = subprocess.run([sys.executable, '-I', '-B', '-c', PROBE, ROOT], capture_output=True, text=True,
                             timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        r = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(r['before'], [[], []])                  # importing markers and the gate: nothing of either
        mods, files = r['after']                                 # library(): facelib by path, then numpy with it
        self.assertIn('numpy', mods)
        self.assertEqual(files, [os.path.join(ROOT, 'scene_server', 'facelib.py')])
        self.assertEqual(r['library'], 'identity_v21')
        self.assertEqual(r['consts'], ['r3a', LICENCE_TAG, 'r3a_pool_v2',
                                       'R3a:v1', ['r3a_trn', 'r3a_eval', 'r3a_test', 'r3a_dev'], 'r3a',
                                       'r3a_pool_mean', 'r3a_pool_mean:identity_v21'])

    def test_library_is_facelibs_v21_version(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('p26a_test_facelib', os.path.join(ROOT, 'scene_server', 'facelib.py'))
        fl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fl)
        self.assertEqual(M.library(), fl.LIBRARIES['identity_v21']['version'])
        self.assertIs(M.library(), M.library())                  # cached
        self.assertEqual(M.POOL_MEAN_ID, f'r3a_pool_mean:{M.library()}')
        self.assertEqual((M.RUN, M.SAMPLER, M.TEST), ('r3a', 'r3a_pool_v2', 'R3a:v1'))
        self.assertEqual(M.LICENCE_TAG, LICENCE_TAG)

    def test_library_refuses_a_bad_version(self):
        saved = list(M._LIBRARY)
        fl = M._facelib()
        old = fl.LIBRARIES['identity_v21']['version']
        try:
            for bad, why in (('identity_v2', 'does not start with'), ('identity_v22', 'does not start with'),
                             (21, 'does not start with'), ('identity_v21b', 'does not name the library')):
                M._LIBRARY.clear()
                fl.LIBRARIES['identity_v21']['version'] = bad
                with self.assertRaises(M.MarkerError) as cm:
                    M.library()
                self.assertIn(why, str(cm.exception))
                with self.assertRaises(M.MarkerError):
                    M.meta()
                with self.assertRaises(M.MarkerError):
                    M.problems({})
        finally:
            fl.LIBRARIES['identity_v21']['version'] = old
            M._LIBRARY[:] = saved
        self.assertEqual(M.library(), 'identity_v21')

    def test_meta_and_check(self):
        m = M.meta(person_id='dev30600')
        self.assertEqual(m, {'library': LIB, 'run': 'r3a', 'sampler': 'r3a_pool_v2', 'person_id': 'dev30600'})
        for k in M.MARKER_KEYS:
            with self.assertRaises(M.MarkerError):
                M.meta(**{k: 'x'})
        rec = {'licence_tag': M.LICENCE_TAG, 'meta': m}
        self.assertIs(M.check(rec), rec)
        self.assertEqual(M.problems(rec), [])

    def test_each_marker_wrong_is_named(self):
        good = {'licence_tag': M.LICENCE_TAG, 'meta': M.meta()}
        for field, bad in (('licence_tag', 'test'), ('library', 'identity_v2'), ('run', 'r3'), ('sampler', 'identity_v1')):
            rec = json.loads(json.dumps(good))
            if field == 'licence_tag':
                rec['licence_tag'] = bad
            else:
                rec['meta'][field] = bad
            p = M.problems(rec)
            self.assertEqual(len(p), 1, (field, p))
            self.assertIn(field, p[0])
            with self.assertRaises(M.MarkerError):
                M.check(rec)
        self.assertTrue(M.problems({'licence_tag': M.LICENCE_TAG}))
        self.assertTrue(M.problems([]))

    def test_foreign_facelib_is_not_used(self):
        """A module named facelib from another tree is never read; this tree's scene-process facelib is."""
        import importlib.util
        saved, had = list(M._LIBRARY), sys.modules.get('facelib')
        fake = types.ModuleType('facelib')
        fake.__file__ = os.path.join(TMP, 'facelib.py')
        fake.LIBRARIES = {'identity_v21': {'version': 'identity_v21x'}}
        try:
            sys.modules['facelib'] = fake
            M._LIBRARY.clear()
            self.assertIsNot(M._facelib(), fake)
            self.assertEqual(M.library(), 'identity_v21')
            spec = importlib.util.spec_from_file_location('facelib', M.FACELIB)
            mine = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mine)
            sys.modules['facelib'] = mine
            self.assertIs(M._facelib(), mine)
        finally:
            if had is None:
                sys.modules.pop('facelib', None)
            else:
                sys.modules['facelib'] = had
            M._LIBRARY[:] = saved

    @needs_file([os.path.relpath(p, ROOT) for p in (SCREEN_PY, AMENDMENT_PATH, KEEP_AMENDMENT_PATH)], SCREEN_WHAT)
    def test_literals_match_their_sources(self):
        SG = by_path('p26a_test_split_guard', 'photoreal/split_guard.py')
        SC = by_path('p26a_test_screen', 'design/primitives/adult_screen/screen.py')
        self.assertEqual(M.BLOCK_KINDS, tuple(SG.R3A_KINDS))
        self.assertEqual(G.AMENDMENT, SC.R3A_AMENDMENT)
        self.assertEqual(dict(SC.AMENDMENTS)[G.AMENDMENT], G.AMENDMENT_SHA256)
        with open(AMENDMENT_PATH, 'rb') as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), G.AMENDMENT_SHA256)
        self.assertEqual((M.POPULATION, M.POOL_MEAN_POPULATION, M.SUBMITTED_POPULATION, 'r3a_preset'),
                         tuple(SC.R3A_POPULATIONS))         # r3a_preset: screening only, never gated
        self.assertEqual(G.KEEP_AMENDMENT, SC.R3A_KEEP_AMENDMENT)              # the R3a keep-time amendment (L1c)
        self.assertEqual(dict(SC.AMENDMENTS)[G.KEEP_AMENDMENT], G.KEEP_AMENDMENT_SHA256)
        with open(KEEP_AMENDMENT_PATH, 'rb') as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), G.KEEP_AMENDMENT_SHA256)
        self.assertEqual(SCREEN2['prereg_amendments'], [{'file': f, 'sha256': h} for f, h in SC.AMENDMENTS
                                                        if f not in (SC.R3A_PRESET_AMENDMENT,
                                                                     SC.R3A_POOL3_AMENDMENT,     # a preset pass's only
                                                                     SC.R3A_S2_AMENDMENT,        # 18c: no pass's
                                                                     SC.R3A_CELLRULE_AMENDMENT,  # 18d: r3a's
                                                                     SC.R3A_DEV17_AMENDMENT)])   # 18e: no pass's
        for run in ('r3a-x', 'r3a-1.b2_3', 'r3a-' + 'a' * 124):                # R3a run IDs: the screen takes them
            self.assertIsNotNone(M.RUN_ID_RE.fullmatch(run))
            self.assertIsNotNone(SC.R3A_SUBMITTED_RUN_RE.fullmatch(run))
            self.assertEqual(SC.submitted_key(f'submitted:{run}:17'), (run, 17))
            self.assertEqual(M.SUBMITTED_ID_RE.fullmatch(f'submitted:{run}:17').groups(), (run, '17'))
        for run in ('r3a', 'r3a-', 'r3a-.x', 'R3A-x', 'r2-x', 'xr3a-1', 'r3a-' + 'a' * 125, 'r3a-x\n'):
            self.assertIsNone(M.RUN_ID_RE.fullmatch(run), run)
        for n in ('01', '-1', '1.0', '', ' 1', '1 '):
            self.assertIsNone(M.SUBMITTED_ID_RE.fullmatch(f'submitted:r3a-x:{n}'), n)
            self.assertIsNone(SC.submitted_key(f'submitted:r3a-x:{n}'), n)
        m = SC.R3A_POOL_RE.fullmatch(M.POOL_MEAN_ID)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), M.library())
        self.assertEqual(G.PASS, SC.PASS)

    def test_failed_marker_load_leaves_no_module(self):
        """The gate loaded by path with a markers file that fails to load leaves no half-loaded r3a_markers."""
        d = tempfile.mkdtemp(prefix='n6_', dir=TMP)
        shutil.copyfile(os.path.join(ROOT, 'runner', 'r3a_gate.py'), os.path.join(d, 'r3a_gate.py'))
        with open(os.path.join(d, 'r3a_markers.py'), 'w') as f:
            f.write("raise RuntimeError('a markers file that does not load')\n")
        code = ('import importlib.util, sys\n'
                'spec = importlib.util.spec_from_file_location("r3a_gate_n6", sys.argv[1])\n'
                'm = importlib.util.module_from_spec(spec)\n'
                'try:\n    spec.loader.exec_module(m)\nexcept RuntimeError:\n    print("refused")\n'
                'print("r3a_markers" in sys.modules)\n')
        out = subprocess.run([sys.executable, '-I', '-B', '-c', code, os.path.join(d, 'r3a_gate.py')],
                             capture_output=True, text=True, timeout=60,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        self.assertEqual(out.stdout.split(), ['refused', 'False'], out.stderr[-1000:])


class GatePerson(unittest.TestCase):
    def test_pass(self):
        t = table([person_row(), person_row('dev30601')])
        row = G.check('person', subject(), *t)
        self.assertEqual(row['person_id'], 'dev30600')
        self.assertEqual(G.check('person', subject(image_sha256=[IMG2]), *t)['verdict'], 'PASS')
        self.assertEqual(G.check('person', subject(image_sha256=[]), *t)['verdict'], 'PASS')   # authority load
        g = G.Gate(*t)
        self.assertEqual((g.sha256, g.report_sha256), (t[1], t[3]))
        mine = g.check('person', subject())
        mine['shots'].clear()                                         # a copy: the gate's rows are untouched
        mine['k'] = 'tampered'
        again = g.check('person', subject(image_sha256=[]))
        self.assertEqual((again['k'], len(again['shots'])), (0, 2))
        import pathlib
        self.assertEqual(G.check('person', subject(), pathlib.Path(t[0]), t[1], pathlib.Path(t[2]), t[3])['k'], 0)

    def test_json_list_table(self):
        raw = json.dumps([person_row()]).encode()
        self.assertEqual(G.check('person', subject(), *table(None, ext='.json', raw=raw))['person_id'], 'dev30600')

    def refused(self, rows=None, subj=None, t=None, kind='person', raw=None, want=None, **rep):
        t = table(rows, raw=raw, **rep) if t is None else t
        try:
            G.check(kind, subject() if subj is None else subj, *t)
        except G.GateRefused as e:
            msg = str(e)
        except Exception as e:                                    # the gate refuses only with GateRefused
            self.fail(f'the gate raised {type(e).__name__}, not GateRefused')
        else:
            self.fail('the gate did not refuse')
        if want:
            self.assertIn(want, msg)
        return msg

    def test_pin(self):
        path, pin, rp, rpin = table([person_row()])
        for bad in (None, '', pin[:63], pin.upper(), 'g' * 64, 5):
            self.refused(t=(path, bad, rp, rpin), want='table pin is not a sha256')
            self.refused(t=(path, pin, rp, bad), want='report pin is not a sha256')
        other = sha('other')
        self.refused(t=(path, other) + report(other), want='table does not match its sha256 pin')
        self.refused(t=(path, pin, rp, other), want='report does not match its sha256 pin')
        absent = os.path.join(TMP, 'absent.jsonl')
        self.refused(t=(absent, pin, rp, rpin), want='table cannot be read')
        self.refused(t=(path, pin, absent, rpin), want='report cannot be read')
        self.refused(t=(TMP, pin, rp, rpin), want='table cannot be read')

    def test_paths(self):
        """A table or report path is a str or PathLike, never a file descriptor, bool or bytes."""
        path, pin, rp, rpin = table([person_row()])
        fd, rfd = os.open(path, os.O_RDONLY), os.open(rp, os.O_RDONLY)      # the table's own bytes, as descriptors
        try:
            self.refused(t=(fd, pin, rp, rpin), want='table path is not a str or PathLike')
            self.refused(t=(path, pin, rfd, rpin), want='report path is not a str or PathLike')
            os.fstat(fd)                                           # the caller's descriptors are still open
            os.fstat(rfd)
        finally:
            for d in (fd, rfd):
                try:
                    os.close(d)
                except OSError:                                    # a gate that closed it has failed already
                    pass
        for bad in (path.encode(), None, 1.5, True):               # True would be fd 1: last, after the others
            self.refused(t=(bad, pin, rp, rpin), want='table path is not a str or PathLike')
            self.refused(t=(path, pin, bad, rpin), want='report path is not a str or PathLike')

    def test_bad_tables(self):
        self.refused(raw=b'{not json\n', want='not JSON')
        self.refused(raw=b'\xff\xfe\n', want='not JSON')
        self.refused(raw=b'{"person_id": "dev30600"}\n', want='not {person_id, verdict}')
        self.refused(raw=b'[1]\n', want='not {person_id, verdict}')
        self.refused(raw=b'[' * 200000 + b']' * 200000 + b'\n', want='not JSON')            # RecursionError
        self.refused(t=table(None, ext='.json', raw=b'[' * 200000 + b']' * 200000), want='not JSON')
        self.refused(t=table(None, ext='.json', raw=b'{"person_id": "dev30600", "verdict": "PASS"}'), want='not a list')
        j = json.dumps(person_row(verdict='FAIL'), sort_keys=True, separators=(',', ':'))
        self.refused(raw=(j[:-1] + ',"verdict":"PASS"}\n').encode(), want='repeats a key')   # FAIL, then PASS
        j = json.dumps(person_row(), sort_keys=True)
        self.refused(raw=(j[:-1] + ', "shots": []}\n').encode(), subj=subject(image_sha256=[]), want='repeats a key')

    def test_report(self):
        """D1: only a table from a pass that went (go true, not a dry run, the report naming that table) gates."""
        for kw, want in (({'go': False}, 'did not go'), ({'go': None}, 'did not go'), ({'go': 'true'}, 'did not go'),
                         ({'go': 1}, 'did not go'), ({'dry_run': True}, 'dry run'), ({'dry_run': None}, 'dry run'),
                         ({'dry_run': 0}, 'dry run'), ({'table_sha256': sha('another')}, 'another table'),
                         ({'table_sha256': None}, 'another table')):
            msg = self.refused([person_row()], want=want, **kw)
            self.assertNotIn(sha('another'), msg)
        path, pin, _rp, _rpin = table([person_row()])
        self.refused(t=(path, pin) + report(pin, raw=b'[1]\n'), want='report is not an object')
        self.refused(t=(path, pin) + report(pin, raw=b'{"go": true, "dry_run": false}\n'), want='another table')
        dup = ('{"go": false, "dry_run": false, "table_sha256": "%s", "go": true}\n' % pin).encode()
        self.refused(t=(path, pin) + report(pin, raw=dup), want='repeats a key')
        self.refused(t=(path, pin) + report(pin, raw=b'{"go": true,'), want='report is not JSON')
        rep_missing = {k: v for k, v in {'go': True, 'table_sha256': pin}.items()}
        self.refused(t=(path, pin) + report(pin, raw=json.dumps(rep_missing).encode()), want='dry run')
        # another pass's report naming another table cannot vouch for this one, nor this report for another table
        p2, pin2, rp2, rpin2 = table([person_row(verdict='FAIL')])
        self.refused(t=(path, pin, rp2, rpin2), want='another table')
        self.assertEqual(G.check('person', subject(), path, pin, *report(pin))['verdict'], 'PASS')

    def test_library_errors_are_refusals(self):
        saved, fl = list(M._LIBRARY), M._facelib()
        old, real = fl.LIBRARIES['identity_v21']['version'], M._facelib
        t = table([person_row()])
        try:
            M._LIBRARY.clear()
            fl.LIBRARIES['identity_v21']['version'] = 'identity_v2'
            self.refused(t=t, want='library marker cannot be read (MarkerError)')
            fl.LIBRARIES['identity_v21']['version'] = old

            def broken():
                raise ImportError('facelib cannot load')
            M._LIBRARY.clear()
            M._facelib = broken
            self.refused(t=t, want='library marker cannot be read (ImportError)')
            self.refused(t=table([pool_row()]), kind='pool_mean', subj={'face_sha256': FACE, 'recipe_sha256': RECIPE},
                         want='library marker cannot be read')
        finally:
            M._facelib = real
            fl.LIBRARIES['identity_v21']['version'] = old
            M._LIBRARY[:] = saved
        self.assertEqual(G.check('person', subject(), *t)['verdict'], 'PASS')

    def test_no_row_two_rows(self):
        self.refused([person_row('dev30601')], want='no row')
        self.refused([], want='no row')
        two = [person_row(), person_row()]
        raw = ''.join(json.dumps(r) + '\n' for r in two).encode()
        self.refused(raw=raw, want='2 rows')

    def test_verdicts(self):
        for v in ('FAIL', 'INCOMPLETE'):
            self.assertIn(v, self.refused([person_row(verdict=v)]))
        for v in ('pass', 'PASS ', 'OK', ''):
            self.refused([person_row(verdict=v)], want='not PASS')

    def test_each_field(self):
        for k, bad in (('population', 'r3_probe'), ('population', 'r3a_pool_mean'), ('library', 'identity_v2'),
                       ('block', 'dev30000-dev30199'), ('face_sha256', sha('x')), ('recipe_sha256', sha('y'))):
            msg = self.refused([person_row(**{k: bad})], want=k)
            self.assertNotIn(str(bad), msg)                            # reasons never quote table values
        for k in ('population', 'library', 'block', 'face_sha256', 'recipe_sha256'):
            r = person_row()
            del r[k]
            self.refused([r], want=k)

    def test_r3a_pass_only(self):
        self.refused([person_row(cell={})], want='cell')
        self.refused([person_row(cell='dev30600-dev30624')], want='cell')
        for c in ({}, '', 0, False, []):                               # falsy, but a cell all the same
            self.refused([person_row(cell=c)], want='carries a cell')
        r = person_row()
        del r['cell']
        self.refused([r], want='carries a cell')
        right = '3bb393fff3b500859f457b05f66cdeb00bc1cf87596c87f04de5fb6a46c9dd8e'
        for scr in (None, {}, {'prereg_sha256': sha('prereg')}, dict(SCREEN, prereg_amendments=[]),
                    dict(SCREEN, prereg_amendments=[{'file': 'PREREG_G14_amendment_2026-12-01_other.md',
                                                     'sha256': sha('a')}]),
                    dict(SCREEN, prereg_amendments=[{'file': G.AMENDMENT, 'sha256': 'short'}]),
                    dict(SCREEN, prereg_amendments=[{'file': G.AMENDMENT, 'sha256': sha('a')}]),     # N1: the pin
                    dict(SCREEN, prereg_amendments=[{'file': G.AMENDMENT, 'sha256': right.upper()}]),
                    dict(SCREEN, prereg_amendments={'file': G.AMENDMENT, 'sha256': right}), 'R3a'):
            self.refused([person_row(screen=scr)], want='not from an R3a pass')
        for near in ('PREREG_G14_amendment_2026-11-17_R3a.md', 'PREREG_G14_amendment_2026-11-16_r3a.md',
                     'xPREREG_G14_amendment_2026-11-16_R3a.md', 'PREREG_G14_amendment_2026-11-16_R3a.md ',
                     'PREREG_G14_amendment_R3a.md', 'PREREG_G14_amendment_2026-11-16_R3a.txt'):
            self.refused([person_row(screen=dict(SCREEN, prereg_amendments=[{'file': near, 'sha256': right}]))],
                         want='not from an R3a pass')
        self.assertEqual((G.AMENDMENT, G.AMENDMENT_SHA256), ('PREREG_G14_amendment_2026-11-16_R3a.md', right))

    def test_subject_fields(self):
        t = table([person_row()])
        for s, want in ((subject(person_id=''), 'names no person_id'), (subject(person_id=None), 'names no person_id'),
                        (subject(block=''), 'names no block'), (subject(block=None), 'names no block'),
                        (subject(face_sha256='x'), 'face_sha256 is not a sha256'),
                        (subject(recipe_sha256=None), 'recipe_sha256 is not a sha256'),
                        (subject(image_sha256=IMG1), 'image_sha256 is not a list'),
                        (subject(image_sha256=['x']), 'image_sha256[0] is not a sha256'),
                        ({k: v for k, v in subject().items() if k != 'image_sha256'}, 'gives no image_sha256 list'),
                        ('dev30600', 'not an object')):
            self.refused(t=t, subj=s, want=want)
        self.refused([person_row()], subj=subject(face_sha256=sha('z')), want='face_sha256')
        self.refused([person_row()], subj=subject(block='dev30000-dev30199'), want='block')
        self.refused(t=t, kind='target', want='kind')

    def test_images(self):
        self.refused([person_row()], subj=subject(image_sha256=[IMG1, IMG3]), want='1 of 2')
        r = person_row()
        r['shots'][1]['verdict'] = 'FAIL'
        self.refused([r], subj=subject(image_sha256=[IMG2]), want='no PASS shot')
        self.assertEqual(G.check('person', subject(image_sha256=[IMG1]), *table([r]))['person_id'], 'dev30600')
        self.refused([person_row(shots=[])], want='2 of 2')
        # another person's PASS shot in the same table never covers this person's image (x1)
        other = person_row('dev30601', shots=[{'shot': 's1', 'image_sha256': IMG3, 'verdict': 'PASS'}])
        t = table([person_row(), other])
        self.refused(t=t, subj=subject(image_sha256=[IMG3]), want='1 of 1')
        self.refused(t=t, subj=subject(image_sha256=[IMG1, IMG3]), want='1 of 2')
        self.assertEqual(G.check('person', subject(person_id='dev30601', image_sha256=[IMG3]), *t)['k'], 0)

    def test_malformed_shots(self):
        """S1: shots must be a list of objects, each with a str image_sha256, even when no image is handed out."""
        for shots in (None, 5, True, 'abc', {}, [5], [{'image_sha256': [IMG1], 'verdict': 'PASS'}],
                      [{'verdict': 'PASS'}], [{'image_sha256': None, 'verdict': 'PASS'}]):
            for images in ([], [IMG1]):
                self.refused([person_row(shots=shots)], subj=subject(image_sha256=images),
                             want="shots are not a list of {image_sha256, ...} objects")


class GateSubmitted(unittest.TestCase):
    """Kind 'submitted' (the R3a keep-time amendment, L1c): a kept PASS row of an R3a run's submitted character."""
    refused = GatePerson.refused

    def no(self, rows=None, subj=None, want=None, t=None, **rep):
        return self.refused(rows, sub_subject() if subj is None else subj, t=t, kind='submitted', want=want, **rep)

    def test_pass(self):
        t = table([sub_row(), sub_row(f'submitted:{SUB_RUN}:1', IMG2), person_row()])
        row = G.check('submitted', sub_subject(), *t)
        self.assertEqual((row['person_id'], row['action']['outcome']), (SUB_ID, 'kept'))
        self.assertEqual(G.check('submitted', {'person_id': SUB_ID, 'image_sha256': [IMG1]}, *t)['verdict'], 'PASS')
        g = G.Gate(*t)
        self.assertEqual(g.check('submitted', sub_subject(person_id=f'submitted:{SUB_RUN}:1',
                                                          image_sha256=(IMG2,)))['shots'][0]['image_sha256'], IMG2)
        mine = g.check('submitted', sub_subject())
        mine['action']['outcome'] = 'tampered'                       # a copy: the gate's rows are untouched
        self.assertEqual(g.check('submitted', sub_subject())['action']['outcome'], 'kept')
        two = dict(SCREEN2, prereg_amendments=SCREEN2['prereg_amendments'][::-1])     # any order (any())
        self.assertEqual(G.check('submitted', sub_subject(), *table([sub_row(screen=two)]))['verdict'], 'PASS')

    def test_only_kept_rows(self):
        """The screen's keep decision: dropped, not kept at k* or at another stop, or no action: refused."""
        for o in ('dropped', 'not_kept_run_stopped', 'not_kept_pass_stopped', 'Kept', 'kept ', '', None, 'stop'):
            self.no([sub_row(action=dict(sub_row()['action'], outcome=o))], want='not marked kept')
        for act in (None, 'kept', {}, ['kept']):
            self.no([sub_row(action=act)], want='not marked kept')
        r = sub_row()
        del r['action']
        self.no([r], want='not marked kept')
        for v in ('FAIL', 'INCOMPLETE'):                              # a FAIL is never admitted, whatever its action
            self.assertIn(v, self.no([sub_row(verdict=v)]))

    def test_both_amendments_at_their_pins(self):
        a1, a2 = SCREEN2['prereg_amendments']
        for am in ([a1], [], [a1, dict(a2, sha256=sha('a'))], [a1, dict(a2, sha256=a2['sha256'].upper())],
                   [a1, dict(a2, file='PREREG_G14_amendment_2026-11-17_R3a.md')],
                   [a1, dict(a2, file=a2['file'] + ' ')], [a1, {'file': a2['file']}], [a1, a2['sha256']]):
            want = 'not from an R3a pass' if not am else 'not from an R3a keep-time pass'
            self.no([sub_row(screen=dict(SCREEN, prereg_amendments=am))], want=want)
        self.no([sub_row(screen=dict(SCREEN, prereg_amendments=[a2]))], want='not from an R3a pass')   # 2 alone
        self.assertEqual((G.KEEP_AMENDMENT, G.KEEP_AMENDMENT_SHA256), (a2['file'], a2['sha256']))

    def test_ids(self):
        t = table([sub_row()])
        long_run = 'r3a-' + 'a' * 124
        self.assertEqual(G.check('submitted', sub_subject(person_id=f'submitted:{long_run}:0', run_id=long_run),
                                 *table([sub_row(f'submitted:{long_run}:0')]))['verdict'], 'PASS')
        for pid in (f'submitted:{SUB_RUN}:00', f'submitted:{SUB_RUN}:-1', f'submitted:{SUB_RUN}', 'submitted:r3a-:0',
                    'submitted:r2-keep-1:0', 'submitted:R3A-x:0', f'Submitted:{SUB_RUN}:0', f'{SUB_ID} ',
                    f'submitted:{SUB_RUN}:0\n', f'submitted:{long_run}a:0', SUB_RUN, 'dev30600', '', None, 5):
            self.no(t=t, subj=sub_subject(person_id=pid), want='not a submitted character of an R3a run')

    def test_subject_fields(self):
        t = table([sub_row(), sub_row(f'submitted:{SUB_RUN}:1', IMG2)])
        for s, want in ((sub_subject(run_id='r3a-keep-0002'), "run_id differs"),
                        (sub_subject(run_id=None), "run_id differs"),
                        (sub_subject(population='submitted'), "population differs"),
                        (sub_subject(population='r3a'), "population differs"),
                        (sub_subject(image_sha256=[]), 'gives one image_sha256'),
                        (sub_subject(image_sha256=[IMG1, IMG1]), 'gives one image_sha256'),
                        (sub_subject(image_sha256=IMG1), 'gives one image_sha256'),
                        ({k: v for k, v in sub_subject().items() if k != 'image_sha256'}, 'gives one image_sha256'),
                        (sub_subject(image_sha256=['x']), 'image_sha256[0] is not a sha256'),
                        (sub_subject(image_sha256=[IMG2]), '1 of 1'),            # another example's render
                        (sub_subject(image_sha256=[IMG3]), '1 of 1'),
                        (SUB_ID, 'not an object')):
            self.no(t=t, subj=s, want=want)

    def test_each_row_field(self):
        for k, bad in (('population', 'submitted'), ('population', 'r3a'), ('library', 'identity_v2'),
                       ('block', 'dev30600-dev30624'), ('block', '')):
            msg = self.no([sub_row(**{k: bad})], want=k)
            if bad and bad not in SUB_ID:
                self.assertNotIn(bad, msg)                             # reasons never quote table values
        for c in ({'age': 'young'}, {}, ''):
            self.no([sub_row(cell=c)], want='carries a cell')
        two = sub_row(shots=sub_row()['shots'] + [dict(sub_row()['shots'][0], shot='side', image_sha256=IMG2)])
        self.no([two], want='one shot')
        r = sub_row()
        r['shots'][0]['verdict'] = 'FAIL'
        self.no([r], want='no PASS shot')
        self.no([sub_row(shots=[])], want='1 of 1')
        self.no([sub_row(f'submitted:{SUB_RUN}:1')], want='no row')
        raw = ''.join(json.dumps(r) + '\n' for r in (sub_row(), sub_row())).encode()
        self.no(raw=raw, want='2 rows')

    def admitted(self, t, n=0, img=IMG1):
        try:
            return G.check('submitted', sub_subject(person_id=f'submitted:{SUB_RUN}:{n}', image_sha256=[img]), *t)
        except G.GateRefused as e:
            self.fail(f'refused: {e}')

    def test_keep_window_exception(self):
        """The coordinator's ruling on D1 and PREREG section 5: a report with go false gates kind 'submitted' only when
        every stop is a keep-window stop of the row's run, and only below its k*. A keep-window stop hides no FAIL."""
        def kw(run=SUB_RUN, k=5, **x):
            return dict({'kind': 'keep_window', 'population': 'r3a_submitted', 'run': run, 'k_star': k}, **x)
        rows = [sub_row(f'submitted:{SUB_RUN}:{n}', h) for n, h in enumerate((IMG1, IMG2, IMG3))]
        # admitted: n < k* with only this run's keep-window stop
        t = table(rows, go=False, stops=[kw(k=2)])
        self.assertEqual(self.admitted(t)['person_id'], SUB_ID)
        self.assertEqual(self.admitted(t, 1, IMG2)['person_id'], f'submitted:{SUB_RUN}:1')
        # n = k* and n > k*: refused
        self.no(rows, subj=sub_subject(person_id=f'submitted:{SUB_RUN}:2', image_sha256=[IMG3]), go=False,
                stops=[kw(k=2)], want='at or after k*')
        self.no(rows, subj=sub_subject(person_id=f'submitted:{SUB_RUN}:2', image_sha256=[IMG3]), go=False,
                stops=[kw(k=1)], want='at or after k*')
        self.no(rows, go=False, stops=[kw(k=0)], want='at or after k*')
        # a keep-window stop plus any other stop: refused
        for other in ({'kind': 'not_read', 'population': 'r3a_submitted', 'person_ids': [SUB_ID]},
                      {'kind': 'refused_output', 'file': 'k0001.json'}, {'kind': 'cell', 'cell': None},
                      'keep_window', kw(k=None), kw(k='5'), kw(k=True), kw(k=5.0), kw(run=None),
                      {'kind': 'Keep_window', 'run': SUB_RUN, 'k_star': 5}, kw()):        # the run's second stop
            for stops in ([kw(), other], [other, kw()]):
                self.no(rows, go=False, stops=stops, want='did not go')
        for stops in ([], None, {}, 'keep_window', [kw(k=None)], [kw(k=True)], [kw(k='5')]):
            self.no(rows, go=False, stops=stops, want='did not go')
        # another run's keep-window stop: refused (alone, or with this run's)
        self.no(rows, go=False, stops=[kw(run='r3a-keep-0002')], want="not its run's alone")
        self.no(rows, go=False, stops=[kw(), kw(run='r3a-keep-0002')], want="not its run's alone")
        # a dry run, or go anything but False: refused
        self.no(rows, go=False, stops=[kw()], dry_run=True, want='dry run')
        for go in (None, 0, 'false', []):
            self.no(rows, go=go, stops=[kw()], want='did not go')
        # the person and pooled-mean kinds never take a report that did not go
        t = table([person_row(), pool_row()], go=False, stops=[kw()])
        self.refused(t=t, want='did not go')
        with self.assertRaises(G.GateRefused) as cm:
            G.check('pool_mean', {'face_sha256': FACE, 'recipe_sha256': RECIPE}, *t)
        self.assertIn('did not go', str(cm.exception))
        # and the rest of the row checks hold below k*: a dropped row, or one not kept, is refused
        bad = [sub_row(action=dict(sub_row()['action'], outcome='dropped'), verdict='FAIL')]
        self.no(bad, go=False, stops=[kw()], want='verdict FAIL')
        self.no([sub_row(action=dict(sub_row()['action'], outcome='not_kept_run_stopped'))], go=False,
                stops=[kw()], want='not marked kept')

    def test_kinds_do_not_cross(self):
        t = table([sub_row(), person_row(), pool_row()])
        self.refused(t=t, subj=subject(person_id=SUB_ID, image_sha256=[IMG1]), want='population')       # as a person
        self.no(t=t, subj=sub_subject(person_id='dev30600'), want='not a submitted character')
        self.no([person_row(person_id=SUB_ID)], subj=sub_subject(), want='population')
        self.assertEqual(G.KINDS, ('person', 'pool_mean', 'submitted'))


class GatePoolMean(unittest.TestCase):
    def test_pass(self):
        t = table([person_row(), pool_row()])
        s = {'face_sha256': FACE, 'recipe_sha256': RECIPE}
        self.assertEqual(G.check('pool_mean', s, *t)['person_id'], M.POOL_MEAN_ID)
        self.assertEqual(G.check('pool_mean', dict(s, image_sha256=[IMG3]), *t)['verdict'], 'PASS')
        self.assertEqual(M.POOL_MEAN_ID, 'r3a_pool_mean:identity_v21')

    def test_refused(self):
        s = {'face_sha256': FACE, 'recipe_sha256': RECIPE}
        for rows, subj, rep in (([person_row()], s, {}),
                                ([pool_row(verdict='FAIL')], s, {}),
                                ([pool_row(verdict='INCOMPLETE')], s, {}),
                                ([pool_row(population='r3a')], s, {}),
                                ([pool_row(library='identity_v2')], s, {}),
                                ([pool_row(face_sha256=sha('other'))], s, {}),
                                ([pool_row(recipe_sha256=sha('other'))], s, {}),
                                ([pool_row()], dict(s, person_id='pool_mean:identity_v21:all'), {}),
                                ([pool_row(person_id='pool_mean:identity_v21:all')],
                                 dict(s, person_id='pool_mean:identity_v21:all'), {}),
                                ([pool_row(cell={'age': 'young'})], s, {}),
                                ([pool_row(screen=None)], s, {}),
                                ([pool_row()], dict(s, image_sha256=[IMG1]), {}),
                                ([pool_row()], {'face_sha256': FACE}, {}),
                                ([pool_row()], s, {'go': False}),
                                ([pool_row()], s, {'dry_run': True})):
            with self.assertRaises(G.GateRefused, msg=str(rows)[:120]):
                G.check('pool_mean', subj, *table(rows, **rep))
        # a person row is never the pool mean, nor the pool mean's row a person's
        with self.assertRaises(G.GateRefused):
            G.check('person', subject(image_sha256=[]), *table([pool_row(person_id='dev30600')]))


GOOD_READ = {'p_minor_ma': 0.01, 'p_minor_am': 0.01, 'mass_ma': 0.99, 'mass_am': 0.99, 'p_u18': 0.01, 'e_age': 35.0,
             'e_age_lj': 35.0, 'mass_age': 0.99, 'siglip_child': 0.1}


@needs_file(os.path.relpath(SCREEN_PY, ROOT), SCREEN_WHAT)
class GateContract(unittest.TestCase):
    """Tables and reports written by screen.py's own code (judge_people, provenance, the two fields screen() adds to
    each row, write_table; report and write_json with main()'s go, dry_run and table_sha256)."""

    @classmethod
    def setUpClass(cls):
        cls.SC = by_path('p26a_test_screen', 'design/primitives/adult_screen/screen.py')

    def write(self, people, reads, populations, go=True, dry_run=False, outcome=None, stops=()):
        SC = self.SC
        rows = SC.judge_people(people, reads)
        prov = SC.provenance(populations)
        for r in rows:                                          # screen(): r['screen'], r['generator_pin']
            r['screen'] = prov
            r['generator_pin'] = 'pin'
            if outcome:                                         # screen()'s action on a submitted character
                r['action'] = {'registered': 'no (not a ledger person)', 'outcome': outcome(r), 'replaced_by': None}
        _n[0] += 1
        tpath, rpath = os.path.join(TMP, f'c{_n[0]}.jsonl'), os.path.join(TMP, f'c{_n[0]}_report.json')
        tsha = SC.write_table(rows, tpath)
        rep = dict(SC.report(rows, list(stops), [], [], prov, M.library(), 'pin'), table_sha256=tsha, dry_run=dry_run,
                   go=go)
        SC.write_json(rep, rpath)
        with open(rpath, 'rb') as f:
            rsha = hashlib.sha256(f.read()).hexdigest()
        return rows, (tpath, tsha, rpath, rsha)

    def people(self):
        def p(pid, k, imgs):
            return {'person_id': pid, 'population': M.POPULATION, 'block': 'dev30600-dev30624', 'cell': None,
                    'library': M.library(), 'k': k, 'face_sha256': sha(f'face{k}'), 'recipe_sha256': sha(f'recipe{k}'),
                    'shots': [{'shot': f'ref{i + 1}', 'image_sha256': h} for i, h in enumerate(imgs)]}
        bad = dict(GOOD_READ, p_u18=0.5)
        reads = {IMG1: [{'read': GOOD_READ, 'problems': []}] * 2, IMG2: [{'read': GOOD_READ, 'problems': []}] * 2,
                 IMG3: [{'read': GOOD_READ, 'problems': []}], sha('img4'): [{'read': bad, 'problems': []}]}
        return [p('dev30600', 0, [IMG1, IMG2]), p('dev30601', 1, [IMG3, sha('img4')])], reads

    def subj(self, pid, k, imgs):
        return {'person_id': pid, 'block': 'dev30600-dev30624', 'face_sha256': sha(f'face{k}'),
                'recipe_sha256': sha(f'recipe{k}'), 'image_sha256': imgs}

    def test_people_table(self):
        people, reads = self.people()
        rows, t = self.write(people, reads, {M.POPULATION})
        need = {'person_id', 'verdict', 'population', 'block', 'cell', 'library', 'face_sha256', 'recipe_sha256',
                'screen', 'shots'}
        self.assertLessEqual(need, set(rows[0]))
        self.assertLessEqual({'image_sha256', 'verdict'}, set(rows[0]['shots'][0]))
        self.assertEqual([r['verdict'] for r in rows], ['PASS', 'FAIL'])
        g = G.Gate(*t)
        self.assertEqual(g.check('person', self.subj('dev30600', 0, [IMG1, IMG2]))['k'], 0)
        self.assertEqual(g.check('person', self.subj('dev30600', 0, []))['k'], 0)
        for s, want in ((self.subj('dev30601', 1, [IMG3]), 'verdict FAIL'),          # its PASS shot only: still FAIL
                        (self.subj('dev30600', 0, [IMG3]), '1 of 1'),
                        (self.subj('dev30600', 1, [IMG1]), 'face_sha256')):
            with self.assertRaises(G.GateRefused) as cm:
                g.check('person', s)
            self.assertIn(want, str(cm.exception))

    def test_stopped_dry_and_other_passes(self):
        people, reads = self.people()
        for kw, want in (({'go': False}, 'did not go'), ({'dry_run': True}, 'dry run')):
            _rows, t = self.write(people, reads, {M.POPULATION}, **kw)
            with self.assertRaises(G.GateRefused) as cm:
                G.Gate(*t)
            self.assertIn(want, str(cm.exception))
        _rows, t = self.write(people, reads, {'r3_probe'})                    # not an R3a pass: no amendment
        with self.assertRaises(G.GateRefused) as cm:
            G.check('person', self.subj('dev30600', 0, [IMG1]), *t)
        self.assertIn('not from an R3a pass', str(cm.exception))

    def test_submitted_table(self):
        """An R3a keep-time table (the R3a keep-time amendment, L1c): judge_people reads each render once, the
        provenance of an r3a_submitted pass names both amendments, and only the kept PASS row gates."""
        def people(pop, run):
            return [{'person_id': f'submitted:{run}:{n}', 'population': pop, 'block': None, 'cell': None,
                     'library': M.library(), 'k': None, 'face_sha256': None, 'recipe_sha256': None,
                     'shots': [{'shot': 'front', 'image_sha256': h}]} for n, h in enumerate((IMG1, IMG2, IMG3))]
        bad = dict(GOOD_READ, p_u18=0.5)
        reads = {IMG1: [{'read': GOOD_READ, 'problems': []}], IMG2: [{'read': bad, 'problems': []}],
                 IMG3: [{'read': GOOD_READ, 'problems': []}] * 2}                  # read twice: INCOMPLETE
        kept = {'PASS': 'kept', 'FAIL': 'dropped', 'INCOMPLETE': 'dropped'}
        rows, t = self.write(people(M.SUBMITTED_POPULATION, 'r3a-keep-0001'), reads, {M.SUBMITTED_POPULATION},
                             outcome=lambda r: kept[r['verdict']])
        self.assertEqual([r['verdict'] for r in rows], ['PASS', 'FAIL', 'INCOMPLETE'])
        self.assertEqual(rows[0]['screen']['prereg_amendments'],
                         [{'file': G.AMENDMENT, 'sha256': G.AMENDMENT_SHA256},
                          {'file': G.KEEP_AMENDMENT, 'sha256': G.KEEP_AMENDMENT_SHA256}])
        g = G.Gate(*t)
        self.assertEqual(g.check('submitted', {'person_id': 'submitted:r3a-keep-0001:0', 'image_sha256': [IMG1]})
                         ['action']['outcome'], 'kept')
        for n, img, want in ((1, IMG2, 'verdict FAIL'), (2, IMG3, 'verdict INCOMPLETE'), (0, IMG2, '1 of 1')):
            with self.assertRaises(G.GateRefused) as cm:
                g.check('submitted', {'person_id': f'submitted:r3a-keep-0001:{n}', 'image_sha256': [img]})
            self.assertIn(want, str(cm.exception))
        _rows, t = self.write(people(M.SUBMITTED_POPULATION, 'r3a-keep-0001'), reads, {M.SUBMITTED_POPULATION},
                              outcome=lambda r: 'not_kept_run_stopped')
        with self.assertRaises(G.GateRefused) as cm:
            G.check('submitted', {'person_id': 'submitted:r3a-keep-0001:0', 'image_sha256': [IMG1]}, *t)
        self.assertIn('not marked kept', str(cm.exception))
        # the pass that found k* = 1 (the screen's keep-window stop, go false): n = 0 below k* gates, nothing after
        stop = {'kind': 'keep_window', 'population': M.SUBMITTED_POPULATION, 'run': 'r3a-keep-0001', 'k_star': 1,
                'window_end': 1, 'window_n': 2, 'window_fails': 1, 'what': 'stopped at k* = 1'}
        _rows, t = self.write(people(M.SUBMITTED_POPULATION, 'r3a-keep-0001'), reads, {M.SUBMITTED_POPULATION},
                              go=False, stops=[stop],
                              outcome=lambda r: 'kept' if r['person_id'].endswith(':0') else 'not_kept_run_stopped')
        with open(t[2]) as f:
            self.assertEqual(json.load(f)['stops'], [stop])                   # report() keeps the stop as given
        g = G.Gate(*t)
        self.assertEqual(g.check('submitted', {'person_id': 'submitted:r3a-keep-0001:0', 'image_sha256': [IMG1]})
                         ['action']['outcome'], 'kept')
        with self.assertRaises(G.GateRefused) as cm:
            g.check('submitted', {'person_id': 'submitted:r3a-keep-0001:1', 'image_sha256': [IMG2]})
        self.assertIn('at or after k*', str(cm.exception))
        _rows, t = self.write(people('submitted', 'r3a-keep-0001'), reads, {'submitted'},   # R2's population
                              outcome=lambda r: kept[r['verdict']])
        with self.assertRaises(G.GateRefused) as cm:
            G.check('submitted', {'person_id': 'submitted:r3a-keep-0001:0', 'image_sha256': [IMG1]}, *t)
        self.assertIn('population', str(cm.exception))

    def test_pool_mean_table(self):
        pool = [{'person_id': M.POOL_MEAN_ID, 'population': M.POOL_MEAN_POPULATION, 'block': None, 'cell': None,
                 'library': M.library(), 'k': None, 'face_sha256': FACE, 'recipe_sha256': RECIPE,
                 'shots': [{'shot': 'ref1', 'image_sha256': IMG1}]}]
        _rows, t = self.write(pool, {IMG1: [{'read': GOOD_READ, 'problems': []}]}, {M.POOL_MEAN_POPULATION})
        s = {'face_sha256': FACE, 'recipe_sha256': RECIPE}
        self.assertEqual(G.check('pool_mean', dict(s, image_sha256=[IMG1]), *t)['person_id'], M.POOL_MEAN_ID)
        with self.assertRaises(G.GateRefused):
            G.check('person', dict(s, person_id=M.POOL_MEAN_ID, block='dev30600-dev30624', image_sha256=[]), *t)


def tearDownModule():
    shutil.rmtree(TMP)


if __name__ == '__main__':
    unittest.main()
