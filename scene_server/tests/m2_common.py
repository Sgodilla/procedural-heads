"""Shared pieces of P12's measure-service tests (M2 exits 3-5).

    cd procedural-heads && nice -n 19 <lfm3-probe venv>/bin/python -I -B scene_server/tests/m2_run.py [-k SUBSTR] [--tools]
    (--tools adds the service tests: they start venv_tools' interpreter, $CHARGEN_MEASURE_PYTHON, for the service)

Every file a test writes goes under one temp root per process (TMP(), under $TMPDIR); helpers assert that every path
they resolve lies inside it (the 14 Nov fixture rule). The renders the service tests read are E9R's, in place on D:
(read only, never copied; tests print aggregates only).
"""
import atexit
import copy
import json
import os
import shutil
import sys
import tempfile

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['CHARGEN_LAPTOP'] = '1'

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)                                  # scene_server/
ROOT = os.path.dirname(SS)
PROTO = os.path.join(ROOT, 'design', 'primitives', 'proto')
for _p in (SS, PROTO):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.dont_write_bytecode = True

from measure import client as MC  # noqa: E402
from measure import pins, registry, rules  # noqa: E402
from measure import service as SV  # noqa: E402
import measure as M  # noqa: E402

M.block_face_id()          # the test process mirrors the service: no face-ID runtime, ever (S41); hello checks it

E9R = '/data/chargen_data/primitives_2026-11-11/e9_observe/e9r/renders'
E9R_SAMPLE = ('bald_p036/bald_y+00_p+03_studio.png', 'bald_p039/bald_y+00_p+03_studio.png',
              'bald_p036/bald_y+35_p+03_studio.png')


def _first(env, *cands):
    """$env when set, else the first candidate that exists (this tree, then the main tree beside a worktree folder;
    worktrees have no assets/ or venv_tools/), else the first candidate."""
    if os.environ.get(env):
        return os.environ[env]
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[0]


MAIN_ASSETS = _first('CHARGEN_MAIN_ASSETS', os.path.join(ROOT, 'assets'),
                     os.path.join(os.path.dirname(os.path.dirname(ROOT)), 'chargen', 'assets'))
TOOLS_PY = _first('CHARGEN_MEASURE_PYTHON', os.path.join(ROOT, 'venv_tools', 'bin', 'python'),
                  os.path.join(os.path.dirname(os.path.dirname(ROOT)), 'chargen', 'venv_tools', 'bin', 'python'))
D_OK = os.path.isdir(E9R)                  # D: is an external drive (dropped 16 Nov 09:20): E9R tests skip without it
_TMP = {}


def TMP():
    """This process's temp root (removed at exit)."""
    if 'root' not in _TMP:
        base = os.environ.get('TMPDIR') or tempfile.gettempdir()
        _TMP['root'] = os.path.realpath(tempfile.mkdtemp(prefix='p12m2-', dir=base))
        atexit.register(shutil.rmtree, _TMP['root'], True)
    return _TMP['root']


def inside(path):
    """Assert a path resolves inside TMP() (fixture rule) and return it."""
    p = os.path.realpath(path)
    root = TMP()
    if not (p == root or p.startswith(root + os.sep)):
        raise AssertionError(f'fixture path outside the temp root: {p}')
    return p


def write_png(name, w=8, h=6, colour=(120, 90, 70)):
    """A small plain RGB PNG under TMP() (no MetaHuman data)."""
    import pngstrip
    p = inside(os.path.join(TMP(), name))
    with open(p, 'wb') as f:
        f.write(pngstrip.write_rgb(w, h, bytes(colour) * (w * h)))
    return p


def shot_m0(**over):
    """A complete shot_m0_v1 record (scene_server/worker.py shot_record + backend.render's 'face')."""
    rec = {'version': 'shot_m0_v1', 'view': 'front', 'tier': 'P1', 'res': [384, 512], 'spp': 64,
           'adaptive_threshold': 0.01, 'denoiser': 'OPENIMAGEDENOISE', 'seed': 0, 'clay': False, 'ev': 1.25,
           'eps': None, 'face_box': [100.0, 120.0, 280.0, 380.0],
           'camera': {'location': [0.0, -1.2, 1.6], 'rotation_euler': [1.5, 0.0, 0.0], 'lens_mm': 85.0,
                      'sensor': ['AUTO', 36.0, 24.0], 'shift': [0.0, 0.0], 'clip': [0.01, 100.0],
                      'dof': {'use': False, 'focus_m': 1.0, 'fstop': 8.0}, 'spec': {'face_frac': 0.36},
                      'distance_m': 1.2},
           'light': {'rig': 'studio_m0', 'world': 0.35}, 'hdri_md5': None, 'hdri_files_sha256': None,
           'reference_k': None, 'colour_model': 'bradford', 'kelvin_applied': None, 'face_frac_applied': 0.36,
           'ev_clipped': False, 'clipped_share': 0.0, 'face_clipped_share': 0.0, 'stats_sha256': None,
           'stats_label': None, 'env_version': None, 'mask_source': 'none',
           'render_build': {'blender': '5.2.3', 'build_hash': 'x', 'device': 'CPU', 'worker': 'w',
                            'worker_sha256': 's'},
           'face_key': 'fk0', 'parts': {}, 'template': 'topo', 'shot_key': 'sk0', 'face': None}
    for k, v in over.items():
        if v is DROP:
            rec.pop(k, None)
        else:
            rec[k] = v
    return rec


DROP = object()
FAKE_HOME = os.path.join(os.sep, 'home', 'someone', 'secret.png')     # a path-like string for refusal tests


def shot_m1(world='hdri', **over):
    """A shot_m1_v1 record with P4's key list (synthetic values, no real env ids). world: 'hdri', 'grey' or
    'rig' (the M0 rig: the s4.6 world fields absent, the always-present ones None)."""
    cam = shot_m0()['camera']
    rec = {'version': 'shot_m1_v1', 'view': 'front', 'tier': 'P1', 'res': [384, 512], 'spp': 64,
           'adaptive_threshold': 0.01, 'denoiser': 'OPENIMAGEDENOISE', 'seed': 0, 'clay': False,
           'face_px_box': [100, 120, 280, 380], 'camera': cam, 'light': {'world': {'kind': world}, 'lights': []},
           'colour_model': 'bradford', 'clipped_share': 0.0, 'face_clipped_share': 0.0, 'mask_source': 'none',
           'render_build': {'blender': '5.2.3'}, 'face_key': 'fk0', 'parts': {}, 'template': 'topo',
           'env_spec': {'kind': world, 'x': 1}, 'env_spec_sha256': 'e' * 64, 'view_dir': 'front',
           'held': {'centre': [0.0, 1.6, 0.0], 'span': 0.3}, 'resolved': True, 'replayed': False, 'matched': False,
           'camera10': [0.0, -1.2, 1.6, 1.5, 0.0, 0.0, 85.0, 24.0, 0.0, 0.0],
           'slots': {'yaw_deg': 0.0, 'kelvin': 5600.0, 'tint_offset': 0.0, 'ev': 0.0},
           'face_frac_asked': 0.36, 'face_frac_applied': 0.36, 'bust_edge': 0.1,
           'projection': {'mm_per_px_face_ctr': 0.4, 'mm_per_px_nose_tip': 0.39, 'px_face_ctr': [192.0, 230.4],
                          'px_nose_tip': [192.0, 262.0]},     # prim/shot.projection's keys (P4)
           'ev': 1.25, 'ev_meter': {'L': 0.18}, 'eps': None, 'ev_offset': 0.0, 'ev_clipped': False, 'metered': True,
           'face_box': [100.0, 120.0, 280.0, 380.0], 'wb': {'kelvin_applied': 5600.0}, 'kelvin_applied': 5600.0,
           'reference_k': 5600.0, 'blender_temperature_k': 5600.0, 'blender_tint': 0.0, 'numpy_blender': '2.5.4',
           'shot_key': 'sk1', 'render_s': 3.1, 'h3': None, 'numpy_authority': '2.5.4', 'mode': 'agent',
           'world_kind': world, 'env_version': 'env_v1', 'mh_env_commit': 'c0', 'face': None}
    if world == 'hdri':
        rec.update(hdri_id='H_SYNTH', hdri_md5='m' * 32, hdri_files_hash='f' * 64, stats_subset_sha256='s' * 64,
                   stats_sha256='t' * 64, stats_label='synthetic', manifest_sha256='n' * 64, rotation_deg=30.0,
                   strength=1.0, lights=[], n_lights_built=0)
    elif world == 'grey':
        rec.update(level=0.18, rgb=[0.5, 0.5, 0.5], lights=[], manifest_sha256='n' * 64, n_lights_built=0)
    else:
        rec.update(world_kind=None, reference_k=None, colour_model=None, env_version=None, mh_env_commit=None,
                   n_lights_built=None,
                   light={'rig': 'studio_m0', 'world': 0.35})
    for k, v in over.items():
        if v is DROP:
            rec.pop(k, None)
        else:
            rec[k] = v
    return rec


# P3's draft 2 s4.6 env fields (rules.SHOT_TABLE['shot_m1_v1'] comment): absent on a main without P3's env code
# (backend order 16 Nov ~13:50: P6, P5, P4, then P3)
P3_ENV_FIELDS = ('world_kind', 'reference_k', 'colour_model', 'env_version', 'mh_env_commit', 'env_spec',
                 'env_spec_sha256', 'hdri_id', 'hdri_md5', 'hdri_files_hash', 'stats_subset_sha256', 'stats_sha256',
                 'stats_label', 'manifest_sha256', 'rotation_deg', 'strength', 'lights', 'level', 'rgb',
                 'n_lights_built')


def shot_m1_no_p3(**over):
    """A shot_m1_v1 record as P4 writes it before P3 lands: the M0 rig, and none of P3's s4.6 env fields."""
    drop = {k: DROP for k in P3_ENV_FIELDS}
    drop.update(over)
    return shot_m1('rig', **drop)


def img(iid, kind='render', tier='P1', shot=None, size=(8, 6), path='/nonexistent', sha='0' * 64, view='front'):
    return {'id': iid, 'kind': kind, 'tier': tier, 'view': view, 'version': 1,
            'size': list(size) if size is not None else None,
            'shot': shot_m0() if shot is None else shot, 'path': path, 'sha256': sha}


# ---- stub specs and bodies (tests only; never in MEASURE_MODULES)
STUB_KEYS = {
    'measure.skin_colour': ('L', 'a', 'b', 'ita_deg', 'n_px'),
    'measure.compare_colour': ('de2000', 'dL', 'da', 'db'),
    'measure.light': ('key_az_deg', 'key_el_deg', 'key_fill_ratio'),
    'measure.camera_pose': ('yaw_deg', 'pitch_deg', 'roll_deg', 'distance_m', 'focal_mm'),
    'measure.expression': ('_neutral', 'jawOpen'),
    'measure.skin_detail': ('band_power', 'highlight_share', 'highlight_peak_L'),
    'measure.segment': ('hair', 'face_skin', 'body_skin', 'clothes', 'background'),
    'measure.face_points': ('n_found', 'yaw_deg'),
    'measure.face_fit': ('fit_pct', 'yaw_deg'),                  # the fitter round
    'measure.hair': ('p_tight',),                                # fit.4: a stub number (the real keys: texture, length)
}
CUT_D = ('measure.compare_shape', 'measure.compare_colour', 'measure.skin_colour', 'measure.light',
         'measure.camera_pose')


def stub_specs(built=None):
    """registry.SPECS with `built` (default: every measure but the refused_r3a ones) flipped to built, with stub
    keys, every key typed (review MUST 1). compare_edit and compare_shape take 'rows'."""
    specs = copy.deepcopy(registry.SPECS)
    names = [n for n, s in specs.items() if s.get('status') != 'refused_r3a'] if built is None else list(built)
    for n, s in specs.items():                # a named cut: a measure built since (Round B: face_points) is not in it
        if built is not None and n not in names and s.get('status') == 'built':
            s['status'] = 'pending'
    for n in names:
        s = specs[n]
        s['status'] = 'built'
        s['trusted'] = ()                                    # stub bodies take no provider (P13's rows name theirs)
        if n == 'measure.compare_edit':
            s.update(layout='rows', keys={'*': ('reading_mm', 'star', 'verdict')},
                     types={'reading_mm': 'num', 'star': 'bool', 'verdict': 'str_or_none'})
        elif n == 'measure.compare_shape':
            s.update(layout='rows', keys={'*': ('target_mm', 'se_mm'), 'meta': ('form', 'tier')},
                     optional_rows=(), types={'target_mm': 'num', 'se_mm': 'num', 'form': 'str', 'tier': 'str'})
        else:
            s.update(layout='flat', keys=STUB_KEYS[n], types={k: 'num' for k in STUB_KEYS[n]})
    return specs


def stub_value(name, **over):
    if name == 'measure.compare_edit':
        v = {'eye_height': {'reading_mm': 0.8, 'star': False, 'verdict': 'seen'},
             'chin_height': {'reading_mm': 1.0, 'star': False, 'verdict': 'reading only'}}
    elif name == 'measure.compare_shape':
        v = {'eye_width': {'target_mm': 30.1, 'se_mm': 0.9}, 'meta': {'form': 'pair', 'tier': 'P1'}}
    else:
        v = {k: 0.5 for k in STUB_KEYS[name]}
    v.update(over)
    return v


def stub_bodies(specs, value_fn=None, log_fn=None, seen=None):
    """A body per built spec returning stub_value (or value_fn(name, kw)); seen collects the kw each body got."""
    out = {}
    for n, s in specs.items():
        if s.get('status') != 'built':
            continue

        def f(ctx, _n=n, **kw):
            if seen is not None:
                seen.append((_n, kw, dict(ctx.trusted)))
            if log_fn is not None:
                for k, v in (log_fn(_n, kw) or {}).items():
                    ctx.log(k, v)
            return value_fn(_n, kw) if value_fn is not None else stub_value(_n)
        out[n] = f
    return out


class FakeServer:
    """What MeasureClient.measure reads from the proto Server: images and tx."""

    def __init__(self, images=None):
        self.images = dict(images or {})
        self.tx = {'label': 'cell1'}


def rec(iid, path, kind='render', tier='P1', shot=None, size=(8, 6), view='front'):
    """A proto image record with a real file (path under TMP())."""
    return {'image_id': iid, 'kind': kind, 'tier': tier if kind != 'reference' else 'ref', 'view': view,
            'version': 0 if kind != 'reference' else None, 'size': list(size), 'file': inside(path),
            'shot': shot_m0() if shot is None else shot, 'state': None}


def local_client(specs, bodies, **kw):
    """A MeasureClient on an in-process Dispatcher (LocalTransport) with the proto Refused."""
    import server as S
    d = SV.Dispatcher(specs=specs, bodies=bodies)
    return MC.MeasureClient(starter=lambda: MC.LocalTransport(d), specs=specs, refused=S.Refused, **kw), d


def jdump(x):
    return json.dumps(x, sort_keys=True, default=str)
