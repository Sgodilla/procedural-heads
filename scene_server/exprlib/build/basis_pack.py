"""parts/prNNNN.npz -> basis folder (deltas.npy int16, meta.json). Matches each part to the face model's preset by its
neutral (the model's own rest of that preset alone), calibrates gaze degrees and jaw mm.
python -I -B basis_pack.py TREE PARTS OUT"""
import hashlib, json, os, sys
import numpy as np
tree, parts, out = sys.argv[1:4]
PARTIAL = len(sys.argv) > 4 and sys.argv[4] == '--partial'     # debugging only: missing presets get the mean movement
sys.path.insert(0, os.path.join(tree, 'scene_server'))
sys.path.insert(0, os.path.join(tree, 'design', 'primitives', 'e2_face'))
import e2lib as E
from exprlib import table as T, basis as B
M = E.Model()
ids = sorted(f[:-4] for f in os.listdir(parts) if f.endswith('.npz') and '.tmp' not in f)
rows = [n for n, _ in T.rows()]
V0, order = {}, {}
for i in ids:
    with np.load(os.path.join(parts, i + '.npz')) as z:
        V0[i] = np.asarray(z['V0'], np.float64)
        assert [str(x) for x in z['rows']] == rows, i
# the model's rest of each preset alone
rests = []
for j in range(M.J):
    Wg = np.zeros((E.NG, M.J)); Wg[:, j] = 1.0
    rests.append(M.rest(Wg))
match = {}
for i in ids:
    e = [float(np.abs(V0[i][:E.NHEAD] - r[:E.NHEAD]).max()) for r in rests]
    j = int(np.argmin(e))
    match[i] = (j, e[j], sorted(e)[1])
print({i: (j, round(a * 10, 4), round(b * 10, 2)) for i, (j, a, b) in match.items()})   # mm: best, second best
js = [match[i][0] for i in ids]
assert PARTIAL or sorted(js) == list(range(M.J)), 'parts do not cover every preset once'
assert max(m[1] for m in match.values()) < 0.01, 'a part is not its preset (0.1 mm)'
os.makedirs(out, exist_ok=True)
D = np.lib.format.open_memmap(os.path.join(out, 'deltas.npy.tmp'), mode='w+', dtype=np.int16,
                              shape=(len(rows), M.J, B.NV, 3))
clip, metas = 0, {}
el = slice(E.OFFS[3], E.OFFS[4])
gaze = {d: [] for d in T.GAZE_DIRS}
jaw = []
for i in ids:
    j = match[i][0]
    with np.load(os.path.join(parts, i + '.npz')) as z:
        d = np.asarray(z['D'], np.float64)
        metas[M.names[j]] = json.loads(str(z['meta']))
    q = np.rint(d / B.STEP_CM)
    clip += int((np.abs(q) > 32767).sum())
    D[:, j] = np.clip(q, -32767, 32767).astype(np.int16)
    # gaze: each eyeball's turn at control 1 (Kabsch about its centroid); the two eyes are averaged
    for dname in T.GAZE_DIRS:
        acc = []
        for e in (slice(E.OFFS[3], E.OFFS[4]), slice(E.OFFS[4], E.OFFS[5])):
            P0 = V0[i][e] - V0[i][e].mean(0)
            P1 = V0[i][e] + d[rows.index(f'gaze_{dname}@1.0')][e]
            P1 = P1 - P1.mean(0)
            U, S, Vt = np.linalg.svd(P0.T @ P1)
            R = (U @ Vt).T
            ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
            fwd = R @ np.array([0.0, 0.0, 1.0])                    # where the +z (front) axis points after the turn
            P1h = V0[i][e] + d[rows.index(f'gaze_{dname}@0.5')][e]
            P1h = P1h - P1h.mean(0)
            U, S, Vt = np.linalg.svd(P0.T @ P1h)
            Rh = (U @ Vt).T
            angh = np.degrees(np.arccos(np.clip((np.trace(Rh) - 1) / 2, -1, 1)))
            acc.append((ang, float(fwd[0]), float(fwd[1]), angh))
        gaze[dname].append(tuple(float(np.mean([a_[k] for a_ in acc])) for k in range(4)) + (acc[0][0], acc[1][0]))
    jd = d[rows.index('jaw@1.0')][E.OFFS[1]:E.OFFS[2]]            # teeth: the lower teeth move
    jaw.append(float(np.linalg.norm(jd, axis=1).max()) * 10)
if PARTIAL:
    have = sorted(set(js))
    mean = np.asarray(D[:, have], np.float32).mean(1)
    for j in range(M.J):
        if j not in have:
            D[:, j] = np.rint(mean).astype(np.int16)
D.flush(); del D
os.replace(os.path.join(out, 'deltas.npy.tmp'), os.path.join(out, 'deltas.npy'))
h = hashlib.sha256()
with open(os.path.join(out, 'deltas.npy'), 'rb') as f:
    for b in iter(lambda: f.read(1 << 22), b''):
        h.update(b)
g = {d: round(float(np.mean([v_[0] for v_ in v])), 3) for d, v in gaze.items()}
meta = {'partial': PARTIAL, 'version': B.VERSION, 'table': T.VERSION, 'rows': rows, 'presets': M.names, 'step_cm': B.STEP_CM,
        'deltas_sha256': h.hexdigest(), 'clipped': clip, 'gaze_deg': g,
        'gaze_deg_range': {d: [round(min(v_[0] for v_ in v), 2), round(max(v_[0] for v_ in v), 2)] for d, v in gaze.items()},
        'gaze_deg_at_half': {d: round(float(np.mean([v_[3] for v_ in v])), 3) for d, v in gaze.items()},
        'gaze_deg_left_right_eye': {d: [round(float(np.mean([v_[4] for v_ in v])), 2), round(float(np.mean([v_[5] for v_ in v])), 2)] for d, v in gaze.items()},
        'gaze_front_axis_xy': {d: [round(float(np.mean([v_[1] for v_ in v])), 3), round(float(np.mean([v_[2] for v_ in v])), 3)] for d, v in gaze.items()},
        'jaw_mm': round(float(np.mean(jaw)), 2), 'jaw_mm_range': [round(min(jaw), 2), round(max(jaw), 2)],
        'parts': {M.names[match[i][0]]: i for i in ids},
        'missing_controls': {k: v['missing'] for k, v in metas.items() if v['missing']},
        'masks': metas[M.names[0]]['masks']}
with open(os.path.join(out, 'meta.json'), 'w') as f:
    json.dump(meta, f, indent=1)
print({k: meta[k] for k in ('gaze_deg', 'gaze_deg_at_half', 'gaze_deg_left_right_eye', 'gaze_deg_range', 'gaze_front_axis_xy', 'jaw_mm', 'jaw_mm_range', 'clipped', 'missing_controls')})
import shutil  # noqa: E402
shutil.copyfile(os.path.join(E.LIB, 'patch_weights.npz'), os.path.join(out, 'patch_weights.npz'))   # the folder is
#                                                 self-contained: a box needs no other file of the library for it
