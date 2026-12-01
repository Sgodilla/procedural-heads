"""R3b face fit: the face.adjust_* deltas that bring the start head closest to each drawn person's TRUE
face, for the full builds' scripted solver (which may read the truth in R3b: the coordinator's ruling).

Why: R3a's measure-and-adjust loop set compare_shape's 10 named features to the reference's millimetres and ended no
closer to the person than the neutral start (the features are landmark distances; each edit moves a wide part of the
face). This fit asks the other question: over ALL face.adjust_* features at once, which deltas put the mesh nearest
the person's mesh? Numeric only (no Blender): the authority's own rest mesh (r3a_start.Measure: Model.rest(W) + Dtr @
T_place), a rigid alignment on the face region, a projected Gauss-Newton with the Jacobian recomputed at every step
and backtracking; every accepted step is one the server's guard serves (r3a_reach.Probe), and the final deltas are
served call by call in the written order (the oracle writes one call per feature).

It cannot reach the person: a v2.1 person differs from the start in its group placement (T_place) and in weights no
feature spans. The file states the gap before and after, in mm over the face region after rigid alignment.

  python3 -I -B runner/r3a_facefit.py --draw DRAW_DIR --start START/pool_mean_state.json [--out FILE] [--people a,b]
writes DRAW_DIR/face_fit.json: {version, start_sha256, features, people: {pid: {deltas_mm, start_gap_mm, end_gap_mm,
face_state_sha256}}} (deltas_mm: [[feature, mm]] in call order, zero deltas left out).
"""
import argparse
import hashlib
import json
import os
import re
import sys

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):   # one BLAS thread before numpy loads
    os.environ[_k] = '1'

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VERSION = 'r3b_facefit_v1'
FILE = 'face_fit.json'
FACE_SHARE = 0.30          # the face region: the share of vertices the calls move most
STEP_MM = 0.5              # the finite-difference step of the Jacobian
RIDGE = 1.5                # damping: smaller deltas AND a nearer end (0.02: 1.61 -> 1.37 mm; see the file's gaps)
ITERS = 12


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()


def feature_names(E):
    """The face.adjust_* features of the R3a library view, in its order."""
    src = os.path.join(ROOT, 'design', 'primitives', 'proto', 'chargen_r3a', 'face.py')
    with open(src, encoding='utf-8') as f:
        names = re.findall(r'^def adjust_(\w+)\(', f.read(), re.M)
    return [n for n in names if n in E.FNAMES]


def run(draw, start_path, people=None):
    sys.path.insert(0, HERE)
    import numpy as np
    import r3a_start as S
    import r3a_reach as R
    B, F, _SH = S._imports()
    import e2lib as E
    names = feature_names(E)
    ranges = S.api_ranges(names)
    names = [n for n in names if n in ranges]
    lo = np.array([ranges[n][0] for n in names])
    hi = np.array([ranges[n][1] for n in names])
    with open(os.path.join(draw, 'manifest.json'), 'rb') as fh:
        mfst = json.loads(fh.read())
    rows = [r for r in mfst['people'] if people is None or r['person_id'] in people]
    with open(start_path, 'rb') as fh:
        data = fh.read()
    ssha = hashlib.sha256(data).hexdigest()
    faces = {F.POOL_MEAN_FACE: {'path': start_path, 'sha256': ssha}}
    for row in rows:
        faces[row['person_id']] = {'path': os.path.join(draw, row['dir'], 'state.json'),
                                   'sha256': row['face_state_sha256']}
    fa = F.authority_class()(faces, screening=True)
    pref = {'library': F.LIBRARY_NAME, 'id': F.POOL_MEAN_FACE, 'sha256': ssha}
    fa.load(F.LIBRARY_NAME, F.POOL_MEAN_FACE, sha256=ssha)
    V0 = fa.model.rest(fa.library_weights(fa.face_of(pref)))
    m = S.Measure(fa, E, names, V0)
    probe = R.Probe(m, fa, pref, B, F.facelib())
    eye = np.eye(len(names))

    def state(d):
        return R.fs_of(pref, {f'face.adjust_{n}': float(x) for n, x in zip(names, d) if x != 0.0})

    def mesh(d):
        return m.rest(state(d))[0]

    r0 = mesh(np.zeros(len(names)))
    moved = np.abs(np.stack([mesh(eye[i]) - r0 for i in range(len(names))], -1)).sum((1, 2))
    face = moved > np.percentile(moved, 100.0 * (1.0 - FACE_SHARE))

    def onto(a, b):
        """a moved rigidly (rotation and translation, no scale) onto b over the face region."""
        A, Bm = a[face], b[face]
        ca, cb = A.mean(0), Bm.mean(0)
        U, _s, Vt = np.linalg.svd((A - ca).T @ (Bm - cb))
        D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))])
        return (a - ca) @ (U @ D @ Vt) + cb

    def gap(a, t):
        d = np.linalg.norm(onto(a, t)[face] - t[face], axis=1) * 10.0          # cm -> mm
        return {'mean': round(float(d.mean()), 2), 'p95': round(float(np.percentile(d, 95)), 2),
                'max': round(float(d.max()), 2)}

    def cost(a, t):
        return float(((onto(a, t)[face] - t[face]) ** 2).sum())

    def served_in_order(d):
        """Every prefix of the calls (features in the library's order) is a face the guard serves."""
        part = np.zeros(len(d))
        for i in range(len(d)):
            if d[i] != 0.0:
                part[i] = d[i]
                if probe.verdict(state(part)) != '':
                    return False
        return True

    out = {}
    for row in rows:
        pid = row['person_id']
        ref = {'library': F.LIBRARY_NAME, 'id': pid, 'sha256': row['face_state_sha256']}
        fa.load(F.LIBRARY_NAME, pid, sha256=row['face_state_sha256'])
        rt = m.rest(R.fs_of(ref))[0]
        d, rc = np.zeros(len(names)), r0
        c = cost(rc, rt)
        for _ in range(ITERS):
            Jc = np.stack([(mesh(np.clip(d + eye[i] * STEP_MM, lo, hi)) - rc) / STEP_MM for i in range(len(d))], -1)
            res = (onto(rt, rc) - rc)[face]
            JF = Jc[face]
            JF = (JF - JF.mean(0, keepdims=True)).reshape(-1, len(d))
            step = np.linalg.lstsq(np.vstack([JF, RIDGE * eye]),
                                   np.concatenate([(res - res.mean(0)).ravel(), np.zeros(len(d))]), rcond=None)[0]
            for a in (1.0, 0.5, 0.25, 0.1):
                dn = np.clip(d + a * step, lo, hi)
                rn = mesh(dn)
                cn = cost(rn, rt)
                if cn < c - 1e-9 and probe.verdict(state(dn)) == '':
                    d, rc, c = dn, rn, cn
                    break
            else:
                break
        d = np.round(d, 2)
        d[np.abs(d) < 0.05] = 0.0
        k = 10
        while not (probe.verdict(state(d)) == '' and served_in_order(d)) and k > 0:    # shrink until served in order
            k -= 1
            d = np.round(d * 0.9, 2)
        if k == 0:
            d = np.zeros(len(names))
        out[pid] = {'deltas_mm': [[n, float(x)] for n, x in zip(names, d) if x != 0.0],
                    'start_gap_mm': gap(r0, rt), 'end_gap_mm': gap(mesh(d), rt),
                    'face_state_sha256': row['face_state_sha256']}
    return {'version': VERSION, 'start_sha256': ssha, 'features': names, 'face_share': FACE_SHARE, 'people': out}


def load(draw, pid, face_sha256):
    """[[feature, mm]] of person pid from DRAW/face_fit.json, or None when the draw has no fit file. A file for
    another face refuses."""
    p = os.path.join(os.path.abspath(draw), FILE)
    if not os.path.isfile(p):
        return None
    with open(p, 'rb') as fh:
        doc = json.loads(fh.read())
    row = (doc.get('people') or {}).get(pid)
    if doc.get('version') != VERSION or not isinstance(row, dict) or row.get('face_state_sha256') != face_sha256:
        raise ValueError(f'{pid}: face_fit.json has no row for this face')
    return [[str(n), float(x)] for n, x in row['deltas_mm']]


def main(argv=None):
    ap = argparse.ArgumentParser(prog='r3a_facefit.py')
    ap.add_argument('--draw', required=True)
    ap.add_argument('--start', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--people', default=None)
    a = ap.parse_args(argv)
    res = run(os.path.abspath(a.draw), os.path.abspath(a.start), set(a.people.split(',')) if a.people else None)
    out = a.out or os.path.join(os.path.abspath(a.draw), FILE)
    with open(out + '.tmp', 'wb') as fh:
        fh.write(canon(res))
    os.replace(out + '.tmp', out)
    import statistics
    s = [r['start_gap_mm']['mean'] for r in res['people'].values()]
    e = [r['end_gap_mm']['mean'] for r in res['people'].values()]
    print(json.dumps({'n': len(s), 'features': len(res['features']), 'start_gap_mean_mm_median': statistics.median(s),
                      'end_gap_mean_mm_median': statistics.median(e),
                      'closer_than_start': sum(y < x for x, y in zip(s, e)), 'file': out}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
