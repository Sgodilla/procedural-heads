"""Shared pieces of P4's camera and shot tests (P4): a fake scene worker whose renders return shot
records with the camera placed the way photostyle._camera places it (pure Python), so the authority side (the band
checks, S56's held frame, the replay and the record fields the backend adds) runs without Blender.

The face authority (review fix 8): the authority-side classes (Calls, Held, Replay, Digests, Match, NoLeak, the
env-field determinism check; SetView and RenderViews in m1_h3_camera_test) run on every machine. With the MetaHuman
library and E2 data present (D:) they use the real FaceAuthority, as before; without them, a STUB authority (the
reviewer's stub_run.py harness, 16 Nov 11:1x): the real canonical form of the document's face (v1 starts, no data
read), evaluated to a key that changes with the face and nothing else. P4_STUB_FACE=1 forces the stub where D: is
present (the extra run mode). SelfTest and the Blender classes stay D:-gated.
"""
import copy
import hashlib
import json
import math
import os
import types

import numpy as np
from m0_common import B, FakeWorker, data_ok, face_authority  # noqa: F401  (m0_common sets the BLAS variables first)
from prim import camera as PC


# ============================================================================================ the face authority
class StubEval:
    """A FaceEval stand-in: a 4x3 float32 'rest' and its key from the canonical face state (no MetaHuman data)."""

    def __init__(self, canon):
        blob = json.dumps(canon, sort_keys=True, default=str).encode()
        rest = np.frombuffer(hashlib.sha256(blob).digest() * 3, dtype='<f4')[:12].reshape(4, 3).copy()
        self.rest = np.nan_to_num(rest)
        self.key = hashlib.sha256(np.ascontiguousarray(self.rest, '<f4').tobytes()).hexdigest()
        self.w_digest = hashlib.sha256(blob).hexdigest()
        self.source, self.start, self.t_place, self.flags, self.version = None, None, None, (), None

    @property
    def placed(self):
        return False

    def record(self):
        return {'library': 'stub', 'source': None, 'version': None, 'flags': [], 't_place': None}


class StubFace:
    """The stub face authority: FaceAuthority's own canonical form (v1 starts), a StubEval per face state."""
    placed_mix = unplaced_mix = False
    v1_starts = True

    def check_call(self, name, kw):
        pass

    def canonical(self, doc, gen=None):
        return B.FaceAuthority.canonical(self, doc, gen)

    def evaluate(self, fs):
        if not fs or (fs.get('start') is None and fs.get('load') is None and not fs.get('fit') and not fs.get('mix')
                      and not fs.get('sum')):
            return None
        return StubEval(fs)

    def presets(self):
        return ['stub_preset_a']

    def controls(self):
        return []

    def load(self, library, face, replay=False, sha256=None):
        return types.SimpleNamespace(ref={'library': library, 'id': face, 'sha256': '0' * 64}, version=None,
                                     placed=False)


_STUB = []


def authority_kind():
    """'real' (D: present) or 'stub' (D: absent, or P4_STUB_FACE=1)."""
    if os.environ.get('P4_STUB_FACE') == '1':
        return 'stub'
    return 'real' if data_ok() else 'stub'


def face():
    """The face authority the authority-side tests use (module docstring)."""
    if authority_kind() == 'real':
        return face_authority()
    if not _STUB:
        _STUB.append(StubFace())
    return _STUB[0]


# ============================================================================================ P3's manifest
class FakeManifest:
    """prim/hdri_manifest.Manifest's interface as the match gate reads it (row(id) -> a copy of the row or None;
    sha256), from P3's worktree (p3_env, read-only): rows {'id', 'class', 'md5', ...} of the given worlds."""

    def __init__(self, worlds, sha256):
        self.rows = {w['hdri_id']: {'id': w['hdri_id'], 'class': w.get('class', 'interior'), 'md5': w['md5'],
                                    'files_hash': w.get('files_hash'), 'whitebalance_k': w.get('whitebalance_k')}
                     for w in worlds}
        self.ids = tuple(sorted(self.rows))
        self.sha256 = sha256

    def row(self, hdri_id):
        r = self.rows.get(hdri_id) if isinstance(hdri_id, str) else None
        return dict(r) if r is not None else None

    def __contains__(self, hdri_id):
        return isinstance(hdri_id, str) and hdri_id in self.rows


def listed(backend, *worlds, sha256=None):
    """Give the backend P3's manifest listing these HDRI worlds (sha256: the worlds' own manifest_sha256)."""
    backend.hdri_manifest = FakeManifest(worlds, worlds[0]['manifest_sha256'] if sha256 is None else sha256)
    return backend.hdri_manifest

FRAME = {'ctr': [0.0, -0.09, 1.56], 'span': 0.14, 'eyes': [[0.032, -0.07, 1.585], [-0.032, -0.07, 1.585]]}
FLOORS = {v: {'floor': 0.5, 'floor_cons': 0.6} for v in PC.VIEW_YAW}


def place(held, spec):
    """photostyle._camera's location: ctr + fwd(yaw, pitch) x 1.25 span lens / (24 face_frac)."""
    a, e = math.radians(spec['yaw']), math.radians(spec['pitch'])
    fwd = (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))
    dist = 1.25 * held['span'] / spec['face_frac'] * spec['focal_mm'] / 24.0
    return [c + f * dist for c, f in zip(held['ctr'], fwd)], dist


def planned_shot(view, cs=None):
    """The camera part of the record a fake worker writes for a view under the slots (default: no camera call): the
    location on the planned direction from FRAME's centre, so the post-render check passes. For fakes that test
    something else (m1_item8_test's LeakyWorker, used by m1_face_v2_test and m1_placed_mix_test); a record without
    a camera fails the check (fail closed)."""
    cs = dict(PC.DEFAULTS) if cs is None else cs
    loc, _ = place(FRAME, PC.photostyle_spec(cs, PC.view_dir(cs, view)))
    return {'view': view, 'camera': {'location': loc}, 'held': {'ctr': list(FRAME['ctr'])}}


class RenderWorker(FakeWorker):
    """FakeWorker plus 'render': one record per view from the camera spec it was sent. The held frame it resolves
    moves with the face key (so a re-resolution shows); bad_yaw adds degrees to the placed yaw (a resolution bug the
    post-render check must catch)."""

    def __init__(self, refuse=(), bad_yaw=0.0):
        super().__init__(refuse=refuse)
        self.specs, self.bad_yaw, self.renders, self.resolutions = {}, bad_yaw, [], 0
        self.env_spec, self.env_builds = None, []          # the env as built; ('doc'|'match'|'restore', sha256)
        self.perturb = {}                                  # {record field: value} a faulty worker writes over

    def call(self, op, blobs=(), timeout=None, **kw):
        if op == 'materialize':
            out = super().call(op, blobs=blobs, timeout=timeout, **kw)
            for s in kw['specs']:
                self.specs[s['part']] = copy.deepcopy(s)
                if s['part'] == 'env' and 'env' in out['built']:
                    self.build_env('doc', {k: v for k, v in s.items() if k not in ('part', 'up', 'key')})
            return out
        if op == 'render':
            self.calls.append((op, kw, []))
            self.memo = None                                  # the worker's _held_memo: one resolution per op
            match = kw.get('match') or {}
            return {'files': [self.render(v, kw['tier'], match.get(v)) for v in kw['views']]}
        return super().call(op, blobs=blobs, timeout=timeout, **kw)

    def frame(self):
        fk = (self.specs.get('face') or {}).get('rest_sha256') or 'template'
        dz = int(hashlib.sha256(fk.encode()).hexdigest()[:4], 16) / 65535.0 * 0.004     # up to 4 mm per face
        h = copy.deepcopy(FRAME)
        h['ctr'][2] += dz
        return dict(h, floors=copy.deepcopy(FLOORS), face_rest_sha=fk if fk != 'template' else 'template')

    def build_env(self, why, spec):
        self.env_spec = copy.deepcopy(spec)
        self.env_builds.append((why, PC.env_spec_sha256(spec)))

    def render(self, view, tier, match=None):
        own = self.env_spec
        swap = match is not None and match['env_spec'] != own
        if swap:
            self.build_env('match', match['env_spec'])
        try:
            return self._render(view, tier, match)
        finally:
            if swap:
                self.build_env('restore', own)

    def _render(self, view, tier, match):
        cspec = self.specs['camera']
        cs, replay = cspec['slots'], (match if match is not None else cspec['replay'])
        d = PC.view_dir(cs, view) if replay is None else dict(replay['view_dir'])
        held = cspec['held']
        resolved = held is None and replay is None
        if replay is not None:
            held = replay['held']
        elif held is None:
            if self.memo is None:
                self.memo = self.frame()
                self.resolutions += 1
            held = self.memo
        spec = PC.photostyle_spec(cs, dict(d, yaw=d['yaw'] + self.bad_yaw))
        if replay is not None:
            camera = copy.deepcopy(replay['camera'])
        else:
            loc, dist = place(held, spec)
            camera = {'location': loc, 'rotation_euler': [1.5, 0.0, 0.0], 'lens_mm': spec['focal_mm'],
                      'sensor': ['VERTICAL', 36.0, 24.0], 'shift': [0.0, -0.05], 'clip': [0.02, 200.0],
                      'dof': {'use': True, 'focus_m': dist, 'fstop': spec['fstop'], 'blades': 0}, 'spec': spec,
                      'distance_m': dist, 'rotation_mode': 'XYZ'}
        wb = replay['wb'] if replay is not None else cspec['wb']
        ev = replay['ev'] if replay is not None else 0.0 + cs['ev']
        eb = PC.env_body(self.env_spec)
        light = eb if 'world' in eb else {'rig': dict(eb), 'world': 0.35}
        f_applied, floor_rec = PC.floor_record(cs['face_frac'], held['floors'].get(view), cspec['hdri_shot'], 512,
                                               cspec['policy'])
        shot = {'version': PC.RECORD_VERSION, 'view': view, 'tier': tier, 'camera': camera,
                'camera10': camera['location'] + camera['rotation_euler'] + [camera['lens_mm'], 24.0] + camera['shift'],
                'view_dir': d, 'held': held, 'resolved': resolved, 'slots': dict(cs),
                'replayed': replay is not None and match is None, 'matched': match is not None,
                'face_frac_asked': cs['face_frac'], 'face_frac_applied': f_applied,
                'bust_edge': floor_rec,
                'ev': ev, 'eps': None, 'metered': False, 'wb': dict(wb), 'kelvin_applied': wb['kelvin_applied'],
                'reference_k': wb['reference_k'], 'light': light, 'face_box': [0.5, 0.45, 0.18],
                'ev_meter': None, 'ev_offset': cs['ev'], 'ev_clipped': False, 'res': [384, 512],
                'colour_model': PC.COLOUR_MODEL, **blender_wb(wb),
                'env_spec': copy.deepcopy(self.env_spec), 'env_spec_sha256': PC.env_spec_sha256(self.env_spec)}
        if replay is not None:
            for k in ('ev_meter', 'eps', 'ev_offset', 'ev_clipped', 'face_box'):
                shot[k] = copy.deepcopy(replay.get(k))
        shot['shot_key'] = PC.shot_key(d, camera, shot['light'], wb, ev)
        if isinstance((self.env_spec or {}).get('world'), dict):      # P3's worker: on every P3 world, never the rig
            shot['n_lights_built'] = len(self.env_spec.get('lights') or [])
        shot.update(copy.deepcopy(self.perturb))
        self.renders.append(shot)
        return {'path': None, 'size': [384, 512], 'shot': shot}


def blender_wb(wb):
    """The fake of shot.white_balance's Blender values: a pure function of the white balance (a match render that
    replays the reference's white balance gets the reference's values)."""
    on = wb['kelvin_applied'] is not None
    return {'blender_temperature_k': round(6500.0 * wb['reference_k'] / wb['kelvin_applied'], 6) if on else None,
            'blender_tint': float(wb['tint_offset']) * 0.5 if on else None}


def no_file_check(backend):
    """The fake renders write no files: skip the backend's file checks (raw_dir and the per-file test) by giving it
    a render directory and making the worker paths files there."""
    import os
    import tempfile
    d = tempfile.mkdtemp(prefix='cg-p4-raw-')
    os.chmod(d, 0o700)
    backend.raw_dir = lambda: d
    w = backend.worker
    inner = w.render
    n = [0]

    def render(view, tier, match=None):
        out = inner(view, tier, match)
        n[0] += 1
        p = os.path.join(d, f'f{n[0]:04d}.png')
        with open(p, 'wb') as f:
            f.write(b'png')
        out['path'] = p
        return out
    w.render = render
    return d
