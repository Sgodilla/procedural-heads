"""Round B (laptop, numeric, no Blender): the true-head file fit_readout.py reads.

Per drawn person: the face-region points of the true mesh, the fitted edits (the draw's face_fit.json: the 3-D fit from
the start head, the yardstick the read-out is fitted to) and the true mesh's feature values; for the start head its
face points, the edit Jacobian and the edit ranges. Built on start_head_study.py's set-up, run as it is up to the line
that reads the base heads' index: no grouping is read here and none is written.
    <python> -I -B mesh_feats.py TREE DRAW START OUT.npz PEOPLE.txt
DRAW: a folder of drawn people (manifest.json, face_fit.json, <person>/state.json). START: the pooled-mean start state.
PEOPLE: person ids, white space between them (the train block for the fit; the held-out blocks for its error).
OUT holds MetaHuman-derived numbers: it stays on D:, never in git, never on a machine."""
import os
import sys

TREE, DRAW, START, OUT_NPZ, PEOPLE = sys.argv[1:6]
want = set(open(PEOPLE).read().split())
sys.argv = [sys.argv[0], TREE, DRAW, START, '100000', OUT_NPZ + '.unused.json']     # the study's own arguments
SETUP = os.path.join(TREE, 'tools', 'r3b', 'laptop', 'start_head_study.py')
if not os.path.isfile(SETUP):
    sys.exit('mesh_feats.py: needs tools/r3b/laptop/start_head_study.py (the set-up it runs), which this repository '
             'does not ship')
src = open(SETUP).read()
CUT = "idx = json.load(open("                              # the base heads' index: the set-up ends before it
assert src.count(CUT) == 1, 'start_head_study.py changed: the set-up part is not found'
exec(src.split(CUT)[0])
rows = [r for r in rows if r['person_id'] in want]
fn = list(names)
feat = lambda mesh_: np.array([m.features(mesh_)[n] for n in fn])
pids, FT, RT, DL, EG, SG = [], [], [], [], [], []
for k, row in enumerate(rows):
    pid = row['person_id']
    ref = {'library': F.LIBRARY_NAME, 'id': pid, 'sha256': row['face_state_sha256']}
    fa.load(F.LIBRARY_NAME, pid, sha256=row['face_state_sha256'])
    rt, _W = m.rest(R.fs_of(ref))
    pids.append(pid)
    FT.append(feat(rt))
    RT.append(rt[face].astype(np.float32))
    d = dict(fit[pid]['deltas_mm'])
    DL.append([d.get(n, 0.0) for n in fn])
    EG.append(fit[pid]['end_gap_mm']['mean'])
    SG.append(fit[pid]['start_gap_mm']['mean'])
    if k % 50 == 0:
        print(k, len(rows), flush=True)
with open(OUT_NPZ, 'wb') as f:                             # the name as given (np.savez adds .npz to a bare path)
    np.savez(f, names=np.array(fn), pids=np.array(pids), f_true=np.array(FT), f_start=feat(r0), deltas=np.array(DL),
             end_gap=np.array(EG), start_gap=np.array(SG), rt_face=np.stack(RT), r0_face=r0[face].astype(np.float32),
             JF=JF.astype(np.float32), lo=lo, hi=hi, ridge=FF.RIDGE)
print('saved', len(pids), 'of', len(want), 'people', len(fn), 'features', 'face points', int(face.sum()))
