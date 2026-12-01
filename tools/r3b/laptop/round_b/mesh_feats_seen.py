"""Round A, 25 Nov 2026 (laptop, numeric, no Blender): the true-head file of mesh_feats.py on the SEEN face region,
with the 23 controls fitted to the true head on that region. The read-out table of 25 Nov is fitted to these edits
(fit_readout.py reads this file like mesh_feats.py's). Why: r3a_facefit.py's region (the 30 % of all vertices the
controls move most) is 47 % teeth and saliva and 44 % mouth and lips, with no eye, brow or forehead point.
    <python> -I -B mesh_feats_seen.py TREE DRAW START OUT.npz PEOPLE.txt|ALL [MASK_ONLY]
Region (a rule on the model, on the start head): head-skin vertices (mesh 0) that lie in one of the tree's own face
regions (e2lib.head_regions: eyes and lids, brows and forehead, nose, cheeks, mouth and lips, jaw and chin; no ears,
no 'rest') AND are seen: the front-most surface in at least one of five views (front, 30 degrees left and right, 20
degrees up and down), z-buffer of head skin, teeth and eyeballs, 2 mm tolerance. So the mouth's inside, the eye
sockets behind the eyeballs and the insides of the nostrils are out, as are teeth, saliva, eyeballs, lashes.
Fit: start_head_study.py's linear estimate (the edit Jacobian at the start head, ridge FF.RIDGE, the target moved
rigidly onto the current head each round, each edit kept in its api range), 3 rounds, on the region.
OUT.npz: mesh_feats.py's keys (deltas = the NEW fit, rt_face / r0_face / JF on the NEW region) plus deltas_old (the
draw's face_fit.json), idx (the region's vertex indices), idx_old, region (0..5 per region point), region_names.
MetaHuman-derived numbers: D: only, never in git, never on a machine. No grouping is read or written."""
import os
import sys

TREE, DRAW, START, OUT_NPZ, PEOPLE = sys.argv[1:6]
MASK_ONLY = len(sys.argv) > 6
sys.argv = [sys.argv[0], TREE, DRAW, START, '100000', OUT_NPZ + '.unused.json']
SETUP = os.path.join(TREE, 'tools', 'r3b', 'laptop', 'start_head_study.py')
if not os.path.isfile(SETUP):
    sys.exit('mesh_feats_seen.py: needs tools/r3b/laptop/start_head_study.py (the set-up it runs), which this repository '
             'does not ship')
src = open(SETUP).read()
CUT = "idx = json.load(open("
assert src.count(CUT) == 1
exec(src.split(CUT)[0])
import blend_compare as BC                                                             # noqa: E402
if PEOPLE != 'ALL':
    want = set(open(PEOPLE).read().split())
    rows = [r for r in rows if r['person_id'] in want]
old = face.copy()
NH = int(E.NHEAD)
REG = list(BC.FACE_REGIONS)


def region_rule(v):
    """(mask over all vertices, region id per masked vertex, counts) on the mesh v [V, 3] cm (DNA axes: x across, y up, z front)."""
    regs, _iod = E.head_regions(v)
    topo = E.topology()
    tris = []
    for k in (0, 1, 3, 4):                                                 # occluders: head skin, teeth, the two eyeballs
        t = np.asarray(E.triangles(*topo[f'faces{k}']), np.int64).reshape(-1, 3) + int(E.OFFS[k])
        tris.append(t)
    tris = np.concatenate(tris)
    seen = np.zeros(len(v), bool)
    PX, TOL, n = 0.10, 0.20, 8                                             # cm per pixel, tolerance cm, samples per edge
    bary = np.array([(i / n, j / n, 1 - i / n - j / n) for i in range(n + 1) for j in range(n + 1 - i)])
    for yaw, pitch in ((0, 0), (30, 0), (-30, 0), (0, 20), (0, -20)):
        a, b = np.radians(yaw), np.radians(pitch)
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        p = v @ (Rx @ Ry).T
        lo_ = p[:, :2].min(0)
        wh = np.ceil((p[:, :2].max(0) - lo_) / PX).astype(int) + 2
        zb = np.full(wh[0] * wh[1], -1e9)
        s = np.einsum('sk,tkc->tsc', bary, p[tris]).reshape(-1, 3)         # sample points of every triangle
        pix = np.floor((s[:, :2] - lo_) / PX).astype(int)
        np.maximum.at(zb, pix[:, 0] * wh[1] + pix[:, 1], s[:, 2])
        vp = np.floor((p[:, :2] - lo_) / PX).astype(int)
        seen |= p[:, 2] >= zb[vp[:, 0] * wh[1] + vp[:, 1]] - TOL
    m_ = np.zeros(len(v), bool)
    m_[:NH] = regs['face'] & seen[:NH]
    rid = np.full(len(v), -1, np.int8)
    for i, k in enumerate(REG):
        rid[:NH][regs[k]] = i
    cnt = {k: (int(regs[k].sum()), int((regs[k] & seen[:NH]).sum())) for k in REG}
    return m_, rid[m_], cnt


new, region, cnt = region_rule(r0)
print('new region: head-skin vertices in a face region AND seen:', int(new.sum()), '| per region (all, seen):', cnt)
print('other agent\'s mask (all face-region head skin):', int(sum(c[0] for c in cnt.values())), '| old fit points:', int(old.sum()),
      '| old points inside the new region:', int((old & new).sum()))
print('moved (sum over the 23 controls) on the new region: median %.3f | controls whose largest move on the region is under 0.02 cm per mm: %s'
      % (np.median(moved[new]), [n for i, n in enumerate(names) if np.abs(J[new][:, :, i]).max() < 0.02]))
if MASK_ONLY:
    np.savez(OUT_NPZ, idx=np.where(new)[0], idx_old=np.where(old)[0], region=region, region_names=np.array(REG), r0=r0.astype(np.float32))
    sys.exit(0)

JN = J[new]
JNc = (JN - JN.mean(0, keepdims=True)).reshape(-1, len(names))
A_ = np.vstack([JNc, FF.RIDGE * eye])
r0n = r0[new]


def rigid(a, b):
    ca, cb = a.mean(0), b.mean(0)
    U, _s, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))])
    return (a - ca) @ (U @ D @ Vt) + cb


def fit_new(t):
    d, cur = np.zeros(len(names)), r0n
    for _ in range(3):
        res = rigid(t, cur) - cur
        step = np.linalg.lstsq(A_, np.concatenate([(res - res.mean(0)).ravel(), np.zeros(len(names))]), rcond=None)[0]
        d = np.clip(d + step, lo, hi)
        cur = r0n + JN @ d
    return np.round(d, 2), float((np.linalg.norm(rigid(cur, t) - t, axis=1) * 10.0).mean())


fn = list(names)
feat = lambda mesh_: np.array([m.features(mesh_)[n] for n in fn])                       # noqa: E731
pids, FT, RT, DL, DO, EG, SG = [], [], [], [], [], [], []
for k, row in enumerate(rows):
    pid = row['person_id']
    ref = {'library': F.LIBRARY_NAME, 'id': pid, 'sha256': row['face_state_sha256']}
    fa.load(F.LIBRARY_NAME, pid, sha256=row['face_state_sha256'])
    rt, _W = m.rest(R.fs_of(ref))
    t = rt[new]
    d, eg = fit_new(t)
    pids.append(pid); FT.append(feat(rt)); RT.append(t.astype(np.float32)); DL.append(d)
    do = dict(fit[pid]['deltas_mm']); DO.append([do.get(n, 0.0) for n in fn])
    EG.append(eg); SG.append(float((np.linalg.norm(rigid(r0n, t) - t, axis=1) * 10.0).mean()))
    if k % 200 == 0:
        print(k, len(rows), flush=True)
with open(OUT_NPZ, 'wb') as f:
    np.savez(f, names=np.array(fn), pids=np.array(pids), f_true=np.array(FT), f_start=feat(r0), deltas=np.array(DL),
             end_gap=np.array(EG), start_gap=np.array(SG), rt_face=np.stack(RT), r0_face=r0n.astype(np.float32),
             JF=JN.astype(np.float32), lo=lo, hi=hi, ridge=FF.RIDGE, deltas_old=np.array(DO), idx=np.where(new)[0],
             idx_old=np.where(old)[0], region=region, region_names=np.array(REG))
DL, DO = np.array(DL), np.array(DO)
print('saved', len(pids), 'people | region points', int(new.sum()), '| gap on the region, linear model, mean over people: start %.2f -> new fit %.2f mm'
      % (np.mean(SG), np.mean(EG)))
print('new fit: spread (sd over people) per control:', {n: round(float(DL[:, i].std()), 2) for i, n in enumerate(fn)})
print('old fit: spread per control:', {n: round(float(DO[:, i].std()), 2) for i, n in enumerate(fn)})
print('edits at a range end (share of people), new fit:', {n: round(float(((DL[:, i] <= lo[i]) | (DL[:, i] >= hi[i])).mean()), 2) for i, n in enumerate(fn) if ((DL[:, i] <= lo[i]) | (DL[:, i] >= hi[i])).mean() > 0.02})
