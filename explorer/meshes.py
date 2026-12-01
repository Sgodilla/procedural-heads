"""The explorer's offline mesh exporter: one compact head mesh per face state, for the page's 3D panel. numpy and the
standard library; no Blender, no GPU. A viewer's rebuild: a look, never a measurement (the scored e is the runner's).

    cd <repo root> && OPENBLAS_NUM_THREADS=2 nice -n 15 ~/venvs/chargen-model/bin/python -I -B \
        explorer/meshes.py --config explorer/explorer.json [--limit N]

What it builds, for every face data.Store.face_jobs() names (an episode's start, target and final face):
  rest (cm) = e2lib.Model.rest(W) + Dtr @ T_place            scene_server/backend.py FaceAuthority.rest64
    W        the state's patch_weights as [15, 29] group weights (backend.library_weights, the v2.1 reader)
    T_place  the state's placement deltas plus its offset, per patch (facelib.t_place_of + t_offset_of)
    final    W + (WeightSpace.B @ z), z = sum of delta_mm x controls_anchored D[:, feature] over the episode's
             face.adjust_* calls in one fixed feature order (backend.weight_parts' summed deltas); T_place fixed
  An unedited state is cross-checked against face_model.rest_from_presets on its stored coefficients (the scene's
  own route); a mesh that disagrees by more than CHECK_CM is not written. No guard, admission or pin check runs here:
  the state file must hash to the sha256 the episode names, nothing more.

What it writes (MetaHuman-derived, so under the config's cache_root on D: only; never in git):
  topology.bin      'CGXT1', n_verts u32, n_tris u32, the head's triangles u16 [n_tris, 3] (fan-triangulated
                    topology_lod0.npz m0_*), pad to 4, then the face mask u8 [n_verts] (runner/reward.face_mask: the
                    one pinned vertex set of e; all ones when the mask file is absent, and the header says so)
  face_<key>.bin    'CGXF1', n_verts u32, the head's vertices float32 [n_verts, 3] in cm
Files are written to a temporary name and renamed; an existing file is kept.
"""
import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D_DATA = '/data/chargen_data/'
CHECK_CM = 1e-4                      # 0.001 mm: the two routes agree far below this
N_PATCHES, ANCHOR_PATCH = 22, 19
MAGIC_T, MAGIC_F = b'CGXT1\0\0\0', b'CGXF1\0\0\0'


def _imports():
    """numpy, e2lib (its own module puts face_model's folder on sys.path) and the explorer's data layer."""
    import numpy as np
    for p in (ROOT, os.path.join(ROOT, 'design', 'primitives', 'e2_face')):
        if p not in sys.path:
            sys.path.insert(0, p)
    import e2lib as E
    import face_model as FM
    from explorer import data
    return np, E, FM, data


def group_patches(key):
    return tuple(int(x) for x in str(key).split('+'))


def t_place(np, state):
    """T_place [22, 3] (cm) of a stored state: facelib.t_place_of + t_offset_of."""
    T = np.zeros((N_PATCHES, 3), np.float64)
    pl = state.get('placement') or {}
    for key in pl.get('groups_placed') or []:
        for p in group_patches(key):
            T[p] += [float(x) for x in pl['delta_cm'][key]]
    for key, o in ((state.get('offset') or {}).get('offset_cm') or {}).items():
        for p in group_patches(key):
            T[p] += [float(x) for x in o]
    if T[ANCHOR_PATCH].any():
        raise ValueError('the anchor patch moved')
    return T


def weights(np, E, FM, model, state):
    """W [15, J] of a stored state's patch_weights (backend.library_weights)."""
    W = np.zeros((len(E.GKEYS), model.J))
    for g, key in enumerate(E.GKEYS):
        for n, x in state['patch_weights'][key].items():
            W[g, model.names.index(FM.short_name(n))] = float(x)
    return W


class Builder:
    def __init__(self):
        self.np, self.E, self.FM, self.data = _imports()
        self.model = self.E.Model()
        self._ctrl = None

    def controls(self):
        if self._ctrl is None:
            np, E = self.np, self.E
            with np.load(os.path.join(E.OUT, 'controls_anchored.npz'), allow_pickle=False) as z:
                D = np.array(z['D'], np.float64)
            with np.load(os.path.join(E.OUT, 'controls.npz'), allow_pickle=False) as z:
                cols = {E.FNAMES[int(k)]: int(k) for k in z['ctrl']}
            self._ctrl = (D, cols, E.WeightSpace(self.model).B)
        return self._ctrl

    def head(self, job):
        """(float32 [n_head, 3] cm, check_cm or None) of one face job {state, sha256, sums}."""
        np, E, FM, M = self.np, self.E, self.FM, self.model
        with open(job['state'], 'rb') as f:
            raw = f.read()
        if hashlib.sha256(raw).hexdigest() != job['sha256']:
            raise ValueError('the state file is not at the sha256 the episode names')
        state = json.loads(raw)
        W, T = weights(np, E, FM, M, state), t_place(np, state)
        check = None
        if job['sums']:
            D, cols, B = self.controls()
            z = np.zeros(D.shape[0])
            for name in sorted(cols, key=lambda n: E.FNAMES.index(n)):          # one fixed feature order
                if job['sums'].get(name):
                    z = z + float(job['sums'][name]) * D[:, cols[name]]
            unknown = set(job['sums']) - set(cols)
            if unknown:
                raise ValueError(f'no control for {sorted(unknown)}')
            W = W + (B @ z).reshape(W.shape)
        rest = M.rest(W) + M.Dtr @ T
        if not job['sums']:
            ref = np.asarray(FM.rest_from_presets(state, M.M, check_mix=False), np.float64)
            check = float(np.abs(rest - ref).max())
            if check > CHECK_CM:
                raise ValueError(f'the rebuild differs from the stored coefficients by {check:.3g} cm')
        head = rest[:E.NHEAD]
        if not np.isfinite(head).all():
            raise ValueError('the rest is not finite')
        return np.ascontiguousarray(head, '<f4'), check

    def topology(self):
        np, E = self.np, self.E
        z = np.load(os.path.join(E.LIB, 'identities', 'topology_lod0.npz'), allow_pickle=False)
        tris = E.triangles(z['m0_face_sizes'], z['m0_face_verts'])
        if tris.min() < 0 or tris.max() >= E.NHEAD or E.NHEAD > 65535:
            raise ValueError('the head topology is not the expected one')
        try:
            from runner import reward as R
            mask, pinned = R.face_mask(E.NHEAD), 1
        except (OSError, ValueError, ImportError):
            mask, pinned = np.ones(E.NHEAD, np.bool_), 0
        body = MAGIC_T + struct.pack('<III', E.NHEAD, len(tris), pinned) + np.ascontiguousarray(tris, '<u2').tobytes()
        body += b'\0' * (-len(body) % 4) + np.ascontiguousarray(mask, np.uint8).tobytes()
        return body


def write_once(path, body):
    if os.path.exists(path):
        return False
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'xb') as f:
        f.write(body)
    os.replace(tmp, path)
    return True


def main(config, limit=None):
    try:
        os.nice(max(0, 15 - os.nice(0)))
    except OSError:
        pass
    b = Builder()
    cfg = b.data.load_config(config)
    cache = cfg.get('cache_root')
    if not cache or not (os.path.realpath(cache) + '/').startswith(D_DATA):
        print(f'export: cache_root must be set and lie under {D_DATA} (MetaHuman-derived files stay on D:)')
        return 2
    os.makedirs(cache, exist_ok=True)
    if write_once(os.path.join(cache, 'topology.bin'), b.topology()):
        print('export: wrote the head topology')
    jobs = b.data.Store(cfg).face_jobs()
    done = skipped = failed = 0
    worst = 0.0
    for j in jobs:
        path = os.path.join(cache, f'face_{j["key"]}.bin')
        if os.path.exists(path):
            skipped += 1
            continue
        if limit is not None and done >= limit:
            break
        try:
            head, check = b.head(j)
        except (OSError, ValueError, KeyError) as e:
            failed += 1
            print(f'export: face {j["key"][:12]} not built: {type(e).__name__}: {str(e)[:160]}')
            continue
        worst = max(worst, check or 0.0)
        write_once(path, MAGIC_F + struct.pack('<I', len(head)) + head.tobytes())
        done += 1
    print(f'export: {len(jobs)} faces named; {done} built, {skipped} already cached, {failed} failed; '
          f'largest cross-check difference {worst * 10:.2e} mm')
    return 1 if failed else 0


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', default=os.path.join(HERE, 'explorer.json'))
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    sys.exit(main(a.config, a.limit))
