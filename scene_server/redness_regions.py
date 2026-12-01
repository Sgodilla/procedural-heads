"""Build the redness side table for 'nose' and 'ears' (P6; R2 rulings P6 Q14 (a) and "P6: the nose and ears redness
table built by code on D:", 15 Nov 2026). chargen scene_server. numpy only; run once on the laptop:

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/redness_regions.py \
        [--lib <MH_LIB>] [--out /data/chargen_data/metahuman/p6_regions/redness_regions_v1.json]

The boxes are MetaHuman-derived (the LOD0 head's UVs and the face model's patches): the table lives on D: only, never
in git or in a message, and this script prints ONLY the three pass/fail checks and the table's sha256, never a
coordinate. skinlib pins that sha256; skinlib.redness_table() is the one reader of all five regions.

Inputs (read at run time): <MH_LIB>/identities/topology_lod0.npz (m0_face_sizes, m0_face_verts, m0_corner_uv: the head
mesh's polygons and per-corner UVs, Blender's convention, v up) and <MH_LIB>/patch_weights.npz (W: per-vertex weights
of the face model's 22 patches; backend.REGION_PATCHES names them: 11 and 12 ears, 13 nose, 9/10 upper cheeks, 14/15
lower cheeks).

Rule (registered in P6 PREREG draft 2 §5):
  a patch's faces   the head polygons whose every vertex has the patch as its largest weight, at 0.5 or more
  its box           the bounding box of those faces' corner UVs, written as skin_labels.REGIONS writes boxes
                    (x0, x1, y0, y1; y = 1 - v, from the top of the PNG), rounded outward to 1e-4
  ears              one box per ear patch (11, 12)
  nose              the nose patch's box (13), clipped to start FEATHER_UV below the eye band and to end FEATHER_UV
                    above the lips (skin_labels' docstring bands, drawn on Epic's maps: the anchor file's SKIN_BANDS,
                    read by bands()): a flushed nose is the tip and the alae, and the feather must not reach the eyes
                    or the lips
Checks (all must pass, or nothing is written; exit 1):
  1 inside      every box lies inside the UV square, x0 < x1 and y0 < y1
  2 clear       every box grown by FEATHER_UV misses the eye rectangles and the lip rectangle (the eye band runs
                between crows_feet's outer and under_eye's inner edges; the bands are SKIN_BANDS)
  3 convention  y = 1 - v puts the forehead above the chin, as skin_labels' boxes have them: the median y of the
                forehead patch (4) is smaller than the chin patch's (17), and y = v would reverse it. (The first
                version compared the cheek patches with the cheek boxes; those boxes are symmetric about the middle
                row of the map, so the flip cannot be told from them and that check could not pass by construction.
                The Q14 (b) cheek-landmark test runs in Blender, on the stub head.)
"""
import argparse
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

VERSION = 'redness_regions_v1'
DEFAULT_LIB = os.environ.get('CHARGEN_MH_LIB') or '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'
DEFAULT_OUT = '/data/chargen_data/metahuman/p6_regions/redness_regions_v1.json'
PATCH = {'nose': (13,), 'ears': (11, 12)}
# EYE_Y (y0, y1) and LIPS (x0, x1, y0, y1): skin_labels' docstring bands, drawn on Epic's maps (y = 1 - v), so they
# come from the anchor file's SKIN_BANDS set (mh_hair/build_mh_anchors.py --drawn); bands() reads them on first use
MIN_WEIGHT = 0.5


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def bands():
    """(EYE_Y, LIPS) from the anchor file's SKIN_BANDS: the eyes' y band and the lip rectangle (refuses without it)."""
    from hairlib import topology as HT
    b = HT.anchor_set('SKIN_BANDS')
    return tuple(float(x) for x in b['eyes_y']), tuple(float(x) for x in b['lips'])


def __getattr__(name):
    if name in ('EYE_Y', 'LIPS'):
        return bands()[name == 'LIPS']
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def eye_rects(regions):
    """The two eye rectangles from skin_labels.REGIONS: x from crows_feet's outer edge to under_eye's inner edge."""
    cf, ue = sorted(regions['crows_feet']), sorted(regions['under_eye'])
    eye_y = bands()[0]
    return [(cf[0][0], ue[0][1], eye_y[0], eye_y[1]), (ue[1][0], cf[1][1], eye_y[0], eye_y[1])]


def _hits(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def _grow(b, f):
    return (b[0] - f, b[1] + f, b[2] - f, b[3] + f)


def patch_faces(sizes, verts, W, nv, patches):
    """Start offsets and sizes of the head polygons whose every vertex is dominated (>= MIN_WEIGHT) by one of
    `patches`."""
    import numpy as np
    Wh = W[:nv]
    dom, top = Wh.argmax(1), Wh.max(1)
    ok_v = np.isin(dom, np.array(patches)) & (top >= MIN_WEIGHT)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    keep = np.array([bool(ok_v[verts[s:s + n]].all()) for s, n in zip(starts, sizes)], dtype=bool)
    return starts[keep], sizes[keep]


def corner_uvs(cuv, starts, sizes):
    import numpy as np
    if len(starts) == 0:
        return np.zeros((0, 2), cuv.dtype)
    return np.concatenate([cuv[s:s + n] for s, n in zip(starts, sizes)], 0)


def box_of(uv):
    """(x0, x1, y0, y1) with y = 1 - v, rounded outward to 1e-4."""
    x0, x1 = float(uv[:, 0].min()), float(uv[:, 0].max())
    y0, y1 = 1.0 - float(uv[:, 1].max()), 1.0 - float(uv[:, 1].min())
    return (math.floor(x0 * 1e4) / 1e4, math.ceil(x1 * 1e4) / 1e4, math.floor(y0 * 1e4) / 1e4,
            math.ceil(y1 * 1e4) / 1e4)


def build(lib, feather):
    import numpy as np
    from prim import skin as SK
    from prim import skinlib as SL
    topo = os.path.join(lib, 'identities', 'topology_lod0.npz')
    pw = os.path.join(lib, 'patch_weights.npz')
    z = np.load(topo, allow_pickle=False)
    W = np.load(pw, allow_pickle=False)['W']
    nv = int(z['mesh_counts'][0])
    sizes, verts, cuv = (np.asarray(z['m0_face_sizes'], np.int64), np.asarray(z['m0_face_verts'], np.int64),
                         np.asarray(z['m0_corner_uv'], np.float64))
    if W.shape[0] < nv or len(verts) != len(cuv) or int(sizes.sum()) != len(verts):
        return None, {'inputs': False}
    regions = SK.label_regions(SL.LABELS_PY)
    boxes = {}
    for name, patches in PATCH.items():
        out = []
        for p in patches:
            st, sz = patch_faces(sizes, verts, W, nv, (p,))
            uv = corner_uvs(cuv, st, sz)
            if len(uv) == 0:
                return None, {'inputs': False}
            out.append(box_of(uv))
        boxes[name] = out
    x0, x1, y0, y1 = boxes['nose'][0]
    eye_y, lips = bands()
    y0 = max(y0, eye_y[1] + feather)
    y1 = min(y1, lips[2] - feather)
    boxes['nose'] = [(x0, x1, round(y0, 4), round(y1, 4))]
    checks = {}
    allb = [b for v in boxes.values() for b in v]
    checks['1_inside'] = all(0.0 <= b[0] < b[1] <= 1.0 and 0.0 <= b[2] < b[3] <= 1.0 for b in allb)
    avoid = eye_rects(regions) + [lips]
    checks['2_clear'] = all(not _hits(_grow(b, feather), a) for b in allb for a in avoid)
    med = {}
    for p in (4, 17):                                   # forehead, chin (backend.REGION_PATCHES)
        st, sz = patch_faces(sizes, verts, W, nv, (p,))
        uv = corner_uvs(cuv, st, sz)
        med[p] = float(np.median(uv[:, 1])) if len(uv) else None
    conv = None not in med.values() and (1.0 - med[4]) < (1.0 - med[17]) and not med[4] < med[17]
    checks['3_convention'] = conv
    table = {'version': VERSION, 'rule': 'P6 PREREG draft 2 §5 (scene_server/redness_regions.py)',
             'feather_uv': feather, 'min_weight': MIN_WEIGHT, 'patches': {k: list(v) for k, v in PATCH.items()},
             'inputs': {'topology_lod0.npz': _sha(topo), 'patch_weights.npz': _sha(pw)},
             'regions': {k: [list(b) for b in v] for k, v in boxes.items()}}
    return table, checks


def main(argv=None):
    from prim import skin as SK
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', default=DEFAULT_LIB)
    ap.add_argument('--out', default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    table, checks = build(a.lib, SK.FEATHER_UV)
    for k in sorted(checks):
        print(f'check {k}: {"PASS" if checks[k] else "FAIL"}')
    if table is None or not all(checks.values()):
        print('not written: a check failed')
        return 1
    data = (json.dumps(table, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if os.path.exists(a.out):
        with open(a.out, 'rb') as f:
            if f.read() != data:
                print('not written: a different table is already there (remove it by hand to rebuild)')
                return 1
    else:
        tmp = a.out + '.tmp'
        with open(tmp, 'wb') as f:
            f.write(data)
        os.replace(tmp, a.out)
    print(f'sha256 {hashlib.sha256(data).hexdigest()}')
    print(f'written {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
