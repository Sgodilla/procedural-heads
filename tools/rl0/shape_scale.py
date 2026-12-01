"""RL step 0: the ONE fixed scale of reward v3's shape term (runner/reward_v3.SHAPE_SCALES['seen']), measured on a
block of people: the median gain of the visible-face fit of the 23 controls, in the reward's own two measures (3-D
after a rigid fit, front view after a fit with scale), on the exact meshes. Numeric, no Blender, one BLAS thread.

    <python> -I -B shape_scale.py TREE START FITS.npz OUT.json [--every=N]

FITS.npz: the build agent's fit file of the block (mesh_feats_seen's keys: pids, names, deltas [P, 23] mm, rt_face
[P, N, 3] the true heads' visible-face points, idx). Its idx must be this tree's visible-face points.
OUT.json (MetaHuman-derived numbers: D: only): per person the start's and the fit's g3, g2, p95, and the summary.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl0_lib as L                                                      # noqa: E402

ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
OPT = dict(a[2:].split('=', 1) if '=' in a else (a[2:], '1') for a in sys.argv[1:] if a.startswith('--'))
if len(ARGS) != 4:
    sys.exit(__doc__)
TREE, START, FITS, OUT = ARGS
M = L.FaceModel(TREE, START)
np = M.np
sys.path.insert(0, TREE)
from runner import reward_v3 as RW                                       # noqa: E402
sets, rids, rnames = M.point_sets()
idx = sets['seen']
z = np.load(FITS, allow_pickle=False, mmap_mode='r')
assert np.array_equal(z['idx'], idx), 'not fitted on this tree\'s visible-face points'
names = [str(n) for n in z['names']]
assert names == list(M.names)
r0 = np.ascontiguousarray(M.built({})[idx], np.float64)
fv = RW.front_axes(r0)
regions = {n: rids['seen'] == i for i, n in enumerate(rnames) if (rids['seen'] == i).any()}
every = int(OPT.get('every', 1))
pids, deltas, rt = [str(p) for p in z['pids']], np.asarray(z['deltas']), z['rt_face']
rows, t0 = {}, time.time()
for i in range(0, len(pids), every):
    t = np.asarray(rt[i], np.float64)
    sums = {f'face.adjust_{n}': float(d) for n, d in zip(names, deltas[i]) if float(d) != 0.0}
    a = RW.shape_numbers(r0, t, fv, regions)
    b = RW.shape_numbers(np.ascontiguousarray(M.built(sums)[idx], np.float64), t, fv, regions)
    rows[pids[i]] = {'start': a, 'fit': b}
    if len(rows) % 500 == 0:
        print(len(rows), 'people', round(time.time() - t0), 's', flush=True)
g3 = np.array([r['start']['g3'] - r['fit']['g3'] for r in rows.values()])
g2 = np.array([r['start']['g2'] - r['fit']['g2'] for r in rows.values()])
s3, s2 = float(np.median(g3)), float(np.median(g2))
raw = 0.5 * (g3 / s3 + g2 / s2)
q = lambda v: [round(float(x), 3) for x in np.percentile(v, [5, 25, 50, 75, 95])]         # noqa: E731
summ = {'people': len(rows), 'points': int(len(idx)), 'file': os.path.basename(FITS),
        'start': {k: round(float(np.median([r['start'][k] for r in rows.values()])), 3) for k in ('g3', 'g2', 'p95')},
        'fit': {k: round(float(np.median([r['fit'][k] for r in rows.values()])), 3) for k in ('g3', 'g2', 'p95')},
        'gain_3d_mm': {'median': round(s3, 4), 'pcts_5_25_50_75_95': q(g3)},
        'gain_front_mm': {'median': round(s2, 4), 'pcts_5_25_50_75_95': q(g2)},
        'fit_term_with_these_medians': {'pcts_5_25_50_75_95': q(raw), 'share_above_1': round(float((raw > 1.0).mean()), 4),
                                        'share_above_%.1f' % RW.SHAPE_MAX: round(float((raw > RW.SHAPE_MAX).mean()), 4),
                                        'share_under_0.5': round(float((raw < 0.5).mean()), 4)},
        'fit_p95_worse_than_start': int(sum(r['fit']['p95'] > r['start']['p95'] for r in rows.values())),
        'regions_start_fit_median_mm': {n: [round(float(np.median([r[w]['regions'][n] for r in rows.values()])), 3)
                                            for w in ('start', 'fit')] for n in regions},
        'seconds': round(time.time() - t0, 1)}
with open(OUT, 'w') as f:
    json.dump({'summary': summ, 'people': rows}, f)
print(json.dumps(summ, indent=1))
