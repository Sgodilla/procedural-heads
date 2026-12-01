"""Canonical digests (BUILD_PLAN rule C6) and the tolerance tiers of REVIEW1 must-fix 9. chargen scene_server M0,
12 Nov 2026. numpy + standard library; imported by the episode process and by the worker (Blender's numpy 2.3.4).

Digests (one box and build: equal bytes, compared as sha256):
  array_digest   dtype, shape and the little-endian C-order bytes of an array
  mesh_digest    the float32 positions of objects in a fixed order (names sorted), each with its vertex count
  material_digest  node type, input values and links, sorted by a stable key; datablock names and '.001' suffixes are
                 ignored (the description comes from worker.describe_material)
  shot_digest    the canonical JSON of a shot record (minus per-render timing)

Tolerance tiers (never a hash across machines). Every check names its array:
  | array                                         | same box and build | across machines |
  | W (face weights, float64)                     | equal bytes        | <= 1e-9         |
  | e2lib float64 rest (mm)                       | equal bytes        | <= 1e-6 mm      |
  | float32 arrays: rest_from_presets output,     | equal bytes        | <= 2 ulp        |
  |   Blender positions, curves                   |                    |                 |
  | anything compared with the DNA-import path    | <= 1 um            | <= 1 um         |
"""
import hashlib
import json
import re

import numpy as np

TIERS = {
    'W': {'same': 'bytes', 'cross_abs': 1e-9, 'unit': 'weight'},
    'rest64_mm': {'same': 'bytes', 'cross_abs': 1e-6, 'unit': 'mm'},
    'float32': {'same': 'bytes', 'cross_ulp': 2, 'unit': 'ulp'},
    'dna_import_m': {'same': 1e-6, 'cross_abs': 1e-6, 'unit': 'm (1 um)'},
}
SHOT_VOLATILE = ('render_s', 'file', 'seconds', 'frame_no', 'gpu_wait_s', 'worker_pid')
_SUFFIX = re.compile(r'\.\d{3}$')


def array_digest(a):
    a = np.asarray(a)
    a = np.ascontiguousarray(a, a.dtype.newbyteorder('<'))
    h = hashlib.sha256()
    h.update(f'{a.dtype.str}|{a.shape}|'.encode())
    h.update(a.tobytes())
    return h.hexdigest()


def mesh_digest(meshes):
    """meshes: {name: float32 [n, 3] positions}. One sha256 over the meshes in sorted name order."""
    h = hashlib.sha256()
    for name in sorted(meshes):
        a = np.ascontiguousarray(np.asarray(meshes[name], np.float32), '<f4')
        h.update(f'{_SUFFIX.sub("", name)}|{a.shape}|'.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _clean(v):
    if isinstance(v, float):
        if v != v or v in (float('inf'), float('-inf')):
            return repr(v)
        return float(np.float32(v))                 # Blender stores socket values as float32
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, str):
        return _SUFFIX.sub('', v)
    return v


def material_digest(desc):
    """desc: {'nodes': [{'type', 'label', 'inputs': {socket: value}, 'props': {...}}], 'links': [[from_node_idx,
    from_socket, to_node_idx, to_socket(, flags)]], 'material'?: {...}} as worker.describe_material returns it (node
    indices refer to the nodes in their given order; flags is 'muted', 'invalid' or both joined by '+'). Nodes are
    re-ordered by a stable key (type, label, inputs, props), links are rewritten to the new order and sorted; the
    material block (its own settings) enters as it is. Names and '.001' suffixes never enter. A description without
    link flags and without a material block digests exactly as in M0."""
    nodes = desc.get('nodes', [])
    keyed = [(json.dumps(_clean([n.get('type'), n.get('label', ''), n.get('inputs', {}), n.get('props', {})]),
                         sort_keys=True), i) for i, n in enumerate(nodes)]
    keyed.sort()
    new_of = {old: k for k, (_, old) in enumerate(keyed)}
    links = []
    for ln in desc.get('links', []):
        a, sa, b, sb = ln[:4]
        row = [new_of[a], _SUFFIX.sub('', str(sa)), new_of[b], _SUFFIX.sub('', str(sb))]
        if len(ln) > 4 and ln[4]:
            row.append(str(ln[4]))
        links.append(row)
    links.sort()
    body = {'nodes': [k for k, _ in keyed], 'links': links}
    if desc.get('material'):
        body['material'] = _clean(desc['material'])
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def shot_digest(shot):
    body = {k: v for k, v in (shot or {}).items() if k not in SHOT_VOLATILE}
    return hashlib.sha256(json.dumps(_clean(body), sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


# --------------------------------------------------------------------------------------------- tolerance tiers
def ulp_distance_f32(a, b):
    """Elementwise distance in float32 units in the last place (0 for equal values, +0 vs -0 is 0)."""
    a = np.asarray(a, np.float32).view(np.int32).astype(np.int64)      # same item size: any shape, 0-d too
    b = np.asarray(b, np.float32).view(np.int32).astype(np.int64)
    a = np.where(a < 0, -(a & 0x7FFFFFFF), a)      # map the sign-magnitude bit pattern to a monotone integer line
    b = np.where(b < 0, -(b & 0x7FFFFFFF), b)
    return np.abs(a - b)


def check(array, a, b, same_box):
    """Compare two arrays of the named tier. Returns {'array', 'ok', 'rule', 'max_abs', ...}."""
    if array not in TIERS:
        raise KeyError(f'no tolerance tier for {array!r}: {sorted(TIERS)}')
    a, b = np.asarray(a), np.asarray(b)
    out = {'array': array, 'same_box': bool(same_box), 'shape': list(a.shape)}
    if a.shape != b.shape:
        return dict(out, ok=False, rule='shape', detail=f'shapes {a.shape} vs {b.shape}')
    if a.size == 0:
        return dict(out, ok=True, rule='empty', max_abs=0.0)
    if array == 'float32' and (a.dtype != np.float32 or b.dtype != np.float32):
        return dict(out, ok=False, rule='dtype', detail=f'{a.dtype} vs {b.dtype} (the float32 tier needs float32)')
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    out['max_abs'] = float(d.max())
    out['n_diff'] = int(np.count_nonzero(d))
    t = TIERS[array]
    if array == 'dna_import_m':
        return dict(out, ok=bool(out['max_abs'] <= t['same']), rule=f"<= {t['same']} m")
    if same_box:
        same = a.dtype == b.dtype and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()
        return dict(out, ok=bool(same), rule='equal bytes')
    if array == 'float32':
        u = ulp_distance_f32(a, b)
        out['max_ulp'] = int(u.max())
        return dict(out, ok=bool(out['max_ulp'] <= t['cross_ulp']), rule=f"<= {t['cross_ulp']} ulp")
    return dict(out, ok=bool(out['max_abs'] <= t['cross_abs']), rule=f"<= {t['cross_abs']}")
