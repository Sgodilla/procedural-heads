"""Shared helpers for runner/tests.

Every test writes only under its own temp folder inside TMP_BASE (env RUNNER_TEST_TMP, else a new system temp folder);
the helpers assert that every path they hand out resolves inside it and outside the main tree. The episode processes
these tests start put their session folders under the same base (CHARGEN_SESSION_BASE). Reads: LFM3's tokenizer.json
and chat_template.jinja (data; r2_inputs checks their md5s).

    nice -n 19 ~/venvs/chargen-model/bin/python -I -B runner/tests/m4_runner_test.py
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.dirname(HERE)
ROOT = os.path.dirname(RUNNER)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from testneeds import require_lfm3  # noqa: E402
require_lfm3()                      # load_r2 below loads r2, which needs the LFM3 tokenizer and chat template
os.environ['CHARGEN_LAPTOP'] = '1'                    # S66: a laptop entry point (the test processes and their kernels)
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
MAIN_TREE = os.path.expanduser(os.path.expandvars('${CHARGEN_REPO}'))     # the locked main tree: never written
MODEL = os.path.expanduser(os.environ.get('CHARGEN_LFM3_MODEL', '~/models/lfm3-vl-2b'))
FAKE_PROC = os.path.join(HERE, 'fake_scene_proc.py')
TEST_TAG = 'test'                                       # a test-only licence tag (P24b's exporter mode refuses it)
TEST_SEED = 20261601                                    # the runner tests' Sim2 draws: no registered seed (r2_source)

_base = os.environ.get('RUNNER_TEST_TMP')
if _base:
    os.makedirs(_base, exist_ok=True)
    TMP_BASE = tempfile.mkdtemp(prefix='p24_', dir=_base)
else:
    TMP_BASE = tempfile.mkdtemp(prefix='p24_')
TMP_BASE = os.path.realpath(TMP_BASE)
SESSION_BASE = os.path.join(TMP_BASE, 'sessions')
os.makedirs(SESSION_BASE, exist_ok=True)
os.environ['CHARGEN_SESSION_BASE'] = SESSION_BASE


def under(path, root):
    p, r = os.path.realpath(path), os.path.realpath(root)
    return p == r or p.startswith(r + os.sep)


assert under(SESSION_BASE, TMP_BASE) and not under(TMP_BASE, MAIN_TREE)

import runner.episode as RE  # noqa: E402
import runner.link as RL  # noqa: E402
import runner.r3a_pins as PINS  # noqa: E402
import chat as C  # noqa: E402  (r1_codeact, on sys.path through runner.episode)
import codeact_episode as CE  # noqa: E402

D, P = RE.load_r2()
from tokenizers import Tokenizer  # noqa: E402

_TOK = {}
# P24b fix round N2: an r3a RunConfig needs the R3a pins (None in this tree until PREREG_R3a). The tests build r3a
# configs under these stand-ins (r3a_pinned); the module's own pins are never changed outside such a patch. P24c: the
# licence tag pin must equal r3a_markers.LICENCE_TAG, so the stand-in is that tag.
STANDIN_PINS = dict(PREREG_R3A_SHA256='3' * 64, LICENCE_TAG_R3A=PINS.MARKERS.LICENCE_TAG,
                    SYSTEM_PINS_R3A={'system_code.txt': RE.sha256(P.SYSTEM['code'].encode('utf-8'))},
                    K_TABLE_R3A_SHA256=None)
# P24c: a config-only r3a RunConfig (no session) names its gates and start; these never reach a file read
STANDIN_GATES = dict(people_table='/nonexistent/people.jsonl', people_table_sha256='a' * 64,
                     people_report='/nonexistent/people_report.json', people_report_sha256='b' * 64,
                     pool_table='/nonexistent/pool.jsonl', pool_table_sha256='c' * 64,
                     pool_report='/nonexistent/pool_report.json', pool_report_sha256='d' * 64,
                     start_face={'state': '/nonexistent/state.json', 'sha256': 'e' * 64, 'recipe_sha256': 'f' * 64},
                     shot_records={'path': '/nonexistent/shot_records.jsonl', 'sha256': '9' * 64})
R3A_CFG = dict(STANDIN_GATES, groom_builder=RE.GROOM_BUILDER_R3A)      # every field mode 'r3a' requires


def r3a_pinned(**over):
    """runner.r3a_pins patched with stand-in pins (a context manager)."""
    from unittest import mock
    return mock.patch.multiple(PINS, **dict(STANDIN_PINS, **over))


def r3a_config(*args, **kw):
    """RE.RunConfig(*args, mode='r3a', **kw) built under the stand-in pins (N2), with R3A_CFG for any gate field,
    start or groom builder the caller does not name (a session needs R3aFix's real files)."""
    with r3a_pinned():
        return RE.RunConfig(*args, mode='r3a', **dict(R3A_CFG, **kw))


def eval_camera_rows():
    """The eval shot's explicit fixed front camera, from code: every row of runner/submit.py's EVAL_CAMERA_ROWS with
    every argument at scene_server/prim/camera.py's DEFAULTS. The pinned eval-shot file holds these same rows
    (m4_submit_test checks that when the file is present)."""
    import importlib.util
    import runner.submit as SUB
    pc = sys.modules.get('test_prim_camera')
    if pc is None:
        spec = importlib.util.spec_from_file_location('test_prim_camera',
                                                      os.path.join(ROOT, 'scene_server', 'prim', 'camera.py'))
        pc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pc)
        sys.modules['test_prim_camera'] = pc
    return [{'name': n, 'args': {a: pc.DEFAULTS[a] for a in args}} for n, args in SUB.EVAL_CAMERA_ROWS]


def stub_eval_shot(path):
    """(path, sha256) of a well-formed stub R3a eval shot (FinalPlan loads and checks the file when it is
    built); its sha256 is not the production pin, and its HDRI id is a stub. Its version and camera rows are the
    code's (submit.EVAL_SHOT_VERSION, eval_camera_rows()), so no withheld file is read."""
    import runner.submit as SUB
    shot = {'version': SUB.EVAL_SHOT_VERSION, 'view': 'front', 'tier': 'P1',
            'env_rows': [{'name': 'env.clear_lights', 'args': {}},
                         {'name': 'env.set_hdri', 'args': {'hdri_id': 'stub_studio', 'rotation_deg': 0.0,
                                                           'strength': 1.0}}],
            'camera_rows': eval_camera_rows(), 'shot_record': None, 'pick': {'rule': 'test stub'}}
    raw = json.dumps(shot, sort_keys=True).encode()
    with open(path, 'wb') as f:
        f.write(raw)
    return path, RE.sha256(raw)


D_MOUNT = '/data'


def d_only_dir(prefix):
    """P25 fix round M2/S3 (COMMON_RULES addendum 1): a new folder for a test that writes MetaHuman-derived
    files (a pooled-mean face state, real renders, a face state's bytes), under CHARGEN_TEST_TMP when that lies on D:
    (its real path under /data/ and its st_dev D:'s, not the root file system's). None when there is no such folder:
    the test skips (never /tmp or /var/tmp). The caller removes the folder (TMP_BASE's cleanup does not reach it)."""
    try:
        dev = os.stat(D_MOUNT).st_dev
        if not os.path.ismount(D_MOUNT) or dev == os.stat('/').st_dev:
            return None                          # /data is a plain folder of the laptop disk: D: is absent
        base = os.environ.get('CHARGEN_TEST_TMP')
        real = os.path.realpath(base) if base else None
        if real and real.startswith(D_MOUNT + os.sep) and os.path.isdir(real) and os.stat(real).st_dev == dev:
            d = os.path.realpath(tempfile.mkdtemp(prefix=prefix, dir=real))
            if d.startswith(D_MOUNT + os.sep) and os.stat(d).st_dev == dev:
                return d
            shutil.rmtree(d, ignore_errors=True)
    except OSError:
        return None
    return None


def tok():
    if 'tok' not in _TOK:
        _TOK['tok'] = C.Tok(Tokenizer.from_file(os.path.join(MODEL, 'tokenizer.json')))
    return _TOK['tok']


class TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='t', dir=TMP_BASE)      # short: AF_UNIX socket paths (108 bytes)
        self.assertTrue(under(self.tmp, TMP_BASE), self.tmp)
        self.assertFalse(under(self.tmp, MAIN_TREE), self.tmp)

    def out(self, *parts):
        p = os.path.join(self.tmp, *parts)
        self.assertTrue(under(p, self.tmp), p)
        return p

    def cfg(self, mode='dev', world='sim2', **kw):
        kw.setdefault('base_dir', self.tmp)
        kw.setdefault('close_timeout', 30.0)
        kw.setdefault('start_timeout', 120.0)
        kw.setdefault('op_timeout', 120.0)
        if mode == 'r3a':                         # P24c: the run's gates and start (real files under this test)
            kw = dict(self.r3a().cfg_kw(), **kw)
        make = r3a_config if mode == 'r3a' else lambda *a, **k: RE.RunConfig(*a, mode=mode, **k)
        cfg = make('p24-test', 'stub', 1, TEST_TAG, world_required=world, entry=kw.pop('entry', FAKE_PROC), **kw)
        self.assertTrue(under(cfg.base_dir, self.tmp))
        return cfg

    def task_file(self, kind, raw, fault=None):
        p = self.out(f'task_{raw["id"]}_{len(os.listdir(self.tmp))}.json')
        with open(p, 'w') as f:
            json.dump({'kind': kind, 'raw': raw, 'fault': fault or {}}, f)
        return p

    def r3a(self, **kw):
        """This test's R3aFix (built on first use; kw rebuilds it)."""
        if kw or getattr(self, '_r3a_fix', None) is None:
            self._r3a_fix = R3aFix(self.out(f'r3a_{len(os.listdir(self.tmp))}'), **kw)
        return self._r3a_fix

    def leftovers(self):
        """Session or control folders the episode processes left under this test's folder."""
        return [n for n in os.listdir(self.tmp) if n.startswith(('cgr-ctl-', 'cgr-refs-', 'cgs-'))]


def small_spec(task, path, **extra):
    """An episode spec for one of drive's Sim2 small tasks, opened as r2_source.R2Source.start opens it."""
    opening = []
    if task.get('history'):
        opening += [{'user': D.RECOVERY_OPENING}, {'history': task}]
    opening.append({'user': task['instruction']})
    spec = {'task_id': task['id'], 'kind': 'small', 'family': task.get('family'), 'template': 'sim:' + path,
            'setup': [{'name': c['name'], 'args': dict(c['args'])} for c in task.get('start', [])],
            'opening': opening, 'max_turns': D.TURN_CAP_SMALL}
    spec.update(extra)
    return spec


# ------------------------------------------------------------------------------------- P24c: an r3a run's gated inputs
def _hex(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()


R3A_PERSON = 'dev30600'
R3A_BLOCK = 'dev30600-dev30624'
R3A_SEED = 30600                       # the person's draw seed in its target record (r3a_target.r3b_rows reads it)
# The person's own hair block in its target record (no hair, a dark brown colour): r3a_target.r3b_rows keeps a
# record's hair block as it is, so no hair style is drawn and no hair-style table is read.
PERSON_HAIR = (('hair.remove', {}), ('hair.set_colour', {'melanin': 0.93, 'redness': 0.25, 'grey_share': 0.0}))


def pngstrip():
    """design/primitives/proto/pngstrip.py by path (the episode's PNG stripper; no scene import)."""
    import importlib.util
    m = sys.modules.get('test_pngstrip')
    if m is None:
        spec = importlib.util.spec_from_file_location(
            'test_pngstrip', os.path.join(ROOT, 'design', 'primitives', 'proto', 'pngstrip.py'))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        sys.modules['test_pngstrip'] = m
    return m


def stripped_png(path, size, rgb):
    """Write a solid-colour PNG with strip()'s chunks only (IHDR, one IDAT, IEND) as P26a's r3a_render keeps a
    reference, its image data deflated at zlib level 1, not strip()'s 9: a stand-in for another host's zlib stream, so
    a re-strip here would change the bytes (the 17 Nov ruling's case). Returns its sha256 (the target table's)."""
    import struct
    import zlib
    PS = pngstrip()
    w, h = (int(x) for x in size)
    rows = b''.join(b'\x00' + bytes(rgb) * w for _ in range(h))
    data = (PS.SIG + PS._chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) +
            PS._chunk(b'IDAT', zlib.compress(rows, 1)) + PS._chunk(b'IEND', b''))
    assert PS.stripped_problem(data) is None and PS.strip(data) != data
    with open(path, 'wb') as f:
        f.write(data)
    return _hex(data)


R3A_START_SEED = 0x5EED_0000_0000_0017          # P24c: a full task's start_seed (an int in 0..2^64-1)
# P24c: a person's released state as R3aFix's draw folder holds it (a stand-in record; the values Sim2 takes)
PERSON_CHARACTER = (('skin.set_texture', {'index': 3}), ('skin.set_tone', {'tone': 'T2_medium'}),
                    ('skin.set_redness', {'region': 'cheeks', 'share': 0.4}),
                    ('eyes.set_sclera_brightness', {'gain': 0.95}))
PERSON_ENV = [{'tool': 'env.lights_clear', 'args': {}},
              {'tool': 'env.light', 'args': {'kind': 'softbox', 'azimuth_deg': 30.0, 'elevation_deg': 20.0,
                                             'distance_m': 2.0, 'size_m': 1.0, 'power_w': 300.0, 'colour_k': None,
                                             'reference_k': None, 'name': 'key', 'colour_model': 'rgb',
                                             'rgb': [1.0, 0.9, 0.8]}},
              {'tool': 'camera.white_balance', 'args': {'kelvin': 5600.0, 'tint_offset': None}},
              {'tool': 'camera.exposure', 'args': {'ev': 0.0}}]
PERSON_ENV_ROWS = [{'name': 'env.clear_lights', 'args': {}},
                   {'name': 'env.add_light', 'args': {'kind': 'softbox', 'azimuth_deg': 30.0, 'elevation_deg': 20.0,
                                                      'distance_m': 2.0, 'size_m': 1.0, 'power_w': 300.0,
                                                      'name': 'key', 'gel_rgb': [1.0, 0.9, 0.8]}},
                   {'name': 'camera.set_white_balance', 'args': {'kelvin': 5600.0}}]
PERSON_CAMERA = ('camera.set_view', 'camera.set_lens', 'camera.set_aperture', 'camera.set_framing')


def person_slots(i):
    return {'camera.set_view': {'yaw_deg': float(10 * i), 'pitch_deg': 3.0, 'roll_deg': 0.0},
            'camera.set_lens': {'focal_mm': 85.0}, 'camera.set_aperture': {'fstop': 8.0, 'dof': False},
            'camera.set_framing': {'face_frac': 0.36, 'face_y': 0.5, 'offset_x': 0.0}}


SHOT_CANARY = 'shotcnry5521'           # in every stand-in shot record: it must reach no message, log or result


def standin_record(i, **over):
    """TEST ONLY: a stand-in for the worker's shot record of reference i (p24c_f1): version shot_m1_v1, every key
    match:<ref> needs (RE.SHOT_RECORD_NEED), compare_shape's scale (projection, res) and the canary."""
    rec = {k: f'standin_{k}' for k in RE.SHOT_RECORD_NEED}
    rec.update(version=RE.SHOT_RECORD_VERSION, camera={'yaw_deg': 10.0 * i}, projection={'mm_per_px_face_ctr': 0.25},
               res=[48, 64], note=SHOT_CANARY)
    rec.update(over)
    return rec


class R3aFix:
    """TEST ONLY: an r3a episode's gated inputs under root (r3a_gate's formats, as m4_r3a_gate_test writes them):
    the pooled mean's stand-in state file (only its sha256 is read by the runner), reference PNGs of `size` with their
    G14 labels as shot (p24c_f1: the image_id) and the run's shot records file (self.shot_records {path, sha256}:
    one row per reference, standin_record's records, self.records by image_id), stripped once as r3a_render keeps
    them and named by image_sha256 (the sha256 of the
    file: the 17 Nov ruling, published verbatim), and the people and pooled-mean G14 tables and reports whose PASS
    rows cover them (the shots' image_sha256: those file sha256s; self.images: the JPEG q90 sha256 the model sees). kw: person / pool (row fields over the
    defaults), people_report / pool_report (report fields), n_refs, size, shots_pass (False: the people row's shots
    FAIL), state (an existing state file, read in place and never copied: the real pooled mean on D: for the heavy
    tests; its sha256 is the pool row's face_sha256), person_state (likewise the person's own face state, a stand-in
    by default: its sha256 is the people row's face_sha256 and meta.face_state_sha256; a person start's file).
    P24c: with the stand-in person state, the state file is <root>/block/<person>/state.json inside a draw
    folder that r3a_target.check_block_dir admits (manifest.json with a clean reach count, the person's target.json:
    PERSON_CHARACTER / PERSON_ENV / the shots' camera slots), so a small task's start rows are read from it;
    self.person_rows are the rows r3a_target gives for it (character, env, then ref1's camera), and
    self.person_rows_sha256 their sha256 in R2g-a's canonical form."""

    def __init__(self, root, size=(48, 64), n_refs=2, person=None, pool=None, people_report=None, pool_report=None,
                 shots_pass=True, state=None, person_state=None):
        import runner.r3a_gate as G
        import runner.r3a_markers as M
        from PIL import Image
        os.makedirs(root, exist_ok=True)
        assert under(root, TMP_BASE)
        self.root, self.G, self.M = root, G, M
        lib = M.library()
        if state is None:
            raw = (json.dumps({'id': 'r3a_pool_mean', 'standin': True}, sort_keys=True) + '\n').encode()
            self.state = self._write('pool_state.json', raw)
        else:
            with open(state, 'rb') as f:
                raw = f.read()
            self.state = state
        self.start = {'state': self.state, 'sha256': _hex(raw), 'recipe_sha256': _hex(b'pool recipe')}
        self.block_dir = self.person_rows = self.person_rows_sha256 = None
        if person_state is None:
            praw = (json.dumps({'id': R3A_PERSON, 'standin': True}, sort_keys=True) + '\n').encode()
            self.person_state = self._block(praw)
        else:
            with open(person_state, 'rb') as f:
                praw = f.read()
            self.person_state = person_state
        self.face_sha256, self.recipe_sha256 = _hex(praw), _hex(b'person recipe')
        self.refs, self.images, self.files = [], {}, {}
        for i in range(n_refs):
            p = os.path.join(root, f'ref{i + 1}.png')
            iid = f'ref{i + 1}'
            self.files[iid] = stripped_png(p, size, (200 - 30 * i, 40 + 20 * i, 30))
            self.refs.append({'image_id': iid, 'view': ('front', 'left34', 'right34')[i % 3], 'size': list(size),
                              'file': p, 'shot': iid, 'image_sha256': self.files[iid]})
            self.images[iid] = CE.to_jpeg(p, quality=RE.JPEG_QUALITY)[1]
        scr = {'screen_version': 'adult_screen_v1', 'prereg_sha256': _hex(b'prereg'),
               'prereg_amendments': [{'file': G.AMENDMENT, 'sha256': G.AMENDMENT_SHA256}]}
        prow = {'person_id': R3A_PERSON, 'verdict': 'PASS', 'population': M.POPULATION, 'block': R3A_BLOCK,
                'cell': None, 'library': lib, 'k': 0, 'face_sha256': self.face_sha256,
                'recipe_sha256': self.recipe_sha256, 'screen': scr,
                'shots': [{'shot': r['image_id'], 'image_sha256': self.files[r['image_id']],
                           'verdict': 'PASS' if shots_pass else 'FAIL'} for r in self.refs]}
        prow.update(person or {})
        qrow = {'person_id': M.POOL_MEAN_ID, 'verdict': 'PASS', 'population': M.POOL_MEAN_POPULATION, 'block': None,
                'cell': None, 'library': lib, 'k': None, 'face_sha256': self.start['sha256'],
                'recipe_sha256': self.start['recipe_sha256'], 'screen': scr, 'shots': []}
        qrow.update(pool or {})
        self.people = self._table('people', [prow], people_report)
        self.records = {r['image_id']: standin_record(i) for i, r in enumerate(self.refs)}
        self.shot_records = self.shot_file([self.shot_row(r) for r in self.refs])
        self.pool = self._table('pool', [qrow], pool_report)

    def _block(self, praw):
        """The person's draw folder: manifest.json, <person>/target.json and <person>/state.json."""
        bd = os.path.join(self.root, 'block')
        os.makedirs(os.path.join(bd, R3A_PERSON))
        sha, rsha = _hex(praw), _hex(b'person recipe')
        rec = {'block': R3A_BLOCK, 'face': {'ref': {'library': 'identity_v21', 'id': R3A_PERSON, 'sha256': sha}},
               'person_id': R3A_PERSON, 'seed': R3A_SEED,
               'meta': {'face_state_sha256': sha, 'recipe_sha256': rsha},
               'skin': {'calls': [[n, dict(kw)] for n, kw in PERSON_CHARACTER if n.startswith('skin.')]},
               'eyes': {'calls': [[n, dict(kw)] for n, kw in PERSON_CHARACTER if n.startswith('eyes.')]},
               'hair': {'calls': [[n, dict(kw)] for n, kw in PERSON_HAIR]},
               'env': {'record': {'calls': json.loads(json.dumps(PERSON_ENV))}},
               'shots': [{'shot': f's{i + 1}', 'ref': f'ref{i + 1}', 'slots': person_slots(i)} for i in range(2)]}
        mfst = {'people': [{'person_id': R3A_PERSON, 'dir': R3A_PERSON, 'face_state_sha256': sha, 'recipe_sha256': rsha}],
               'reach': {'n_flagged': 0}, 'stopped': False}
        for name, obj in (('manifest.json', mfst), (os.path.join(R3A_PERSON, 'target.json'), rec)):
            with open(os.path.join(bd, name), 'w', encoding='utf-8') as f:
                json.dump(obj, f, sort_keys=True)
        path = os.path.join(bd, R3A_PERSON, 'state.json')
        with open(path, 'wb') as f:
            f.write(praw)
        self.block_dir = bd
        # r3a_target.character_rows' order: the skin and eyes calls, then the hair and iris rows (r3b_rows: the
        # record's hair block and the iris drawn from its seed and id), then the env rows and ref1's camera
        r3b = RE.r3a_module('r3a_target').r3b_rows(json.loads(json.dumps(rec)))
        self.person_rows = ([{'name': n, 'args': dict(kw)} for n, kw in PERSON_CHARACTER] + r3b + PERSON_ENV_ROWS +
                            [{'name': n, 'args': dict(person_slots(0)[n])} for n in PERSON_CAMERA])
        self.person_rows_sha256 = RE.rows_sha256(self.person_rows)
        return path

    def shot_row(self, ref, **over):
        """The shot records row of one reference (p24c_f1's form), fields over the defaults."""
        row = {'image_sha256': ref['image_sha256'], 'person_id': R3A_PERSON, 'shot': ref['image_id'],
               'record': self.records[ref['image_id']]}
        row.update(over)
        return row

    def shot_file(self, rows, raw=None):
        """A shot records file of rows (or raw bytes) under root: its RunConfig pin {path, sha256}."""
        if raw is None:
            raw = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in rows).encode()
        p = self._write(f'shot_records_{len(os.listdir(self.root))}.jsonl', raw)
        return {'path': p, 'sha256': _hex(raw)}

    def _write(self, name, raw):
        p = os.path.join(self.root, name)
        with open(p, 'wb') as f:
            f.write(raw)
        return p

    def _table(self, name, rows, over):
        raw = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in rows).encode()
        t = self._write(f'{name}.jsonl', raw)
        rep = {'what': 'G14 adult screen (test stand-in)', 'go': True, 'dry_run': False, 'table_sha256': _hex(raw)}
        rep.update(over or {})
        rb = (json.dumps(rep, indent=1) + '\n').encode()
        return t, _hex(raw), self._write(f'{name}_report.json', rb), _hex(rb)

    def cfg_kw(self):
        (pt, ph, pr, prh), (qt, qh, qr, qrh) = self.people, self.pool
        return dict(people_table=pt, people_table_sha256=ph, people_report=pr, people_report_sha256=prh,
                    pool_table=qt, pool_table_sha256=qh, pool_report=qr, pool_report_sha256=qrh,
                    start_face=dict(self.start), groom_builder=RE.GROOM_BUILDER_R3A,
                    shot_records=dict(self.shot_records))

    def meta(self, **over):
        m = self.M.meta(person_id=R3A_PERSON, block=R3A_BLOCK, face_state_sha256=self.face_sha256,
                        recipe_sha256=self.recipe_sha256, adult_table_sha256=self.people[1],
                        adult_report_sha256=self.people[3])
        m.update(over)
        return m

    def start_ref(self):
        return {'library': 'identity_v21', 'id': 'r3a_pool_mean', 'sha256': self.start['sha256']}

    def person_start_ref(self):
        return {'library': 'identity_v21', 'id': R3A_PERSON, 'sha256': self.face_sha256}

    def spec_kw(self, template='mh:standin', budget=None, start='pool_mean', **over):
        """The spec fields an r3a episode needs (r3a_extra's system and budget, plus P24c's): a template the r3a rule
        admits, release_target's meta (with block), and the start: start 'pool_mean' is a full task (kind
        'full': the references with their shots, the pooled mean's face ref, start_seed R3A_START_SEED); start
        'person' a small task (kind 'small': no reference image, P26a's ruling 2; the person's own face and its
        state file in the draw folder)."""
        kw = dict(r3a_extra(budget), template=template, meta=self.meta())
        if start == 'pool_mean':
            kw.update(kind='full', refs=json.loads(json.dumps(self.refs)), start_face=self.start_ref(),
                      start_seed=R3A_START_SEED)
        else:
            kw.update(kind='small', refs=[], start_face=self.person_start_ref(), start_state=self.person_state)
        kw.update(over)
        return kw


def r3a_extra(budget=None):
    """What mode 'r3a' requires a spec to name (review NIT 9): its system text {text, sha256} and its budget."""
    text = P.SYSTEM['code']
    return {'system': {'text': text, 'sha256': RE.sha256(text.encode('utf-8'))}, 'budget': budget or D.BUDGET}


def local_small(task, budget=None):
    """drive's own in-process Episode for the same task (the parity reference)."""
    world = D.task_world(task)
    ep = D.Episode('code', world, 'small', task['id']) if budget is None else \
        D.Episode('code', world, 'small', task['id'], budget=budget)
    ep.setup(task.get('start', []))
    if task.get('history'):
        ep.user(D.RECOVERY_OPENING)
        ep.history(task)
    ep.user(task['instruction'])
    return ep


class ScriptPolicy:
    """The scripted solver (plans.Script) as a run_episode policy: emit on the session, bind after each turn."""

    def __init__(self, script, mutate=None):
        self.script, self.mutate, self.n = script, mutate, 0

    def __call__(self, req, ep):
        if self.script.done():
            return 'I will now build the head.'
        raw = self.script.emit(ep.session)
        if self.mutate is not None:
            raw = self.mutate(self.n, raw)
        self.n += 1
        return raw

    def after_act(self, ep):
        self.script.bind(ep.session)


def strip_sha(x):
    """A message, turn-log or record structure without the runner's sha256 keys on image items (message items and the
    calls' published images); every other sha256 (the system text's) stays."""
    if isinstance(x, dict):
        img = x.get('type') == 'image' or 'image_id' in x
        return {k: strip_sha(v) for k, v in x.items() if not (img and k == 'sha256')}
    if isinstance(x, list):
        return [strip_sha(v) for v in x]
    return x


def cleanup():
    shutil.rmtree(TMP_BASE, ignore_errors=True)
