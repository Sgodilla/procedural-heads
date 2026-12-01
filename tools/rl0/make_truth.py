"""RL step 0: the truth pack of a list of full tasks (rl0_lib's files), for reward v3. Laptop or box; numeric, no
Blender, one BLAS thread. The output is MetaHuman-derived: it stays on D: or on the box.

    <python> -I -B make_truth.py TREE LIST.jsonl DRAW START OUT_PREFIX [--fits=NPZ[,NPZ...]] [--no-skin-table]
             [--hdri-manifest=FILE]

LIST.jsonl: the run's full-task list (rows {spec, oracle}: oracle.truth, oracle.looks; one row per person).
DRAW: the folder of the drawn people (manifest.json, <person>/state.json, <person>/target.json).
START: the pooled-mean start state the episodes start from.
--fits: the build agent's visible-face fit files (mesh_feats_seen's npz: pids, names, deltas, idx). A listed
        person's fit is taken from them (their idx must be this tree's visible-face points); a person in none of
        them is fitted here by the same rule (rl0_lib.fit_controls), and the count of each is printed.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rl0_lib as L                                                      # noqa: E402

ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
OPT = dict(a[2:].split('=', 1) if '=' in a else (a[2:], '1') for a in sys.argv[1:] if a.startswith('--'))
TREE, LIST, DRAW, START, OUT = ARGS[:5]
rows = [json.loads(ln) for ln in open(LIST) if ln.strip()]
rows = [r for r in rows if r['spec'].get('kind') == 'full']
mfst = {m['person_id']: m for m in json.load(open(os.path.join(DRAW, 'manifest.json')))['people']}
people, doc_people = {}, {}
for r in rows:
    pid = r['spec']['meta']['person_id']
    assert pid in mfst and pid not in people, (pid, 'not drawn, or twice in the list')
    assert r['spec']['meta']['face_state_sha256'] == mfst[pid]['face_state_sha256'], pid
    people[pid] = (os.path.join(DRAW, mfst[pid]['dir'], 'state.json'), mfst[pid]['face_state_sha256'])
    tj = json.load(open(os.path.join(DRAW, mfst[pid]['dir'], 'target.json')))
    main = next((s for s in tj.get('shots') or [] if s.get('ref') == 'ref1'), {})
    fit = {}
    for name, kw in r['oracle']['truth'].get('face') or []:
        fit[name] = fit.get(name, 0.0) + float(kw['delta_mm'])
    doc_people[pid] = {'task_id': r['spec']['task_id'], 'truth': L.truth_calls(r), 'fit_list': fit,
                       'main_pose': [list(c) for c in ((main.get('expr') or {}).get('calls') or [])]}
M = L.FaceModel(TREE, START, people)
np = M.np
sets, rids, rnames = M.point_sets()
r0 = M.built({})
pids = sorted(people)
true = [M.person(p) for p in pids]
given, worst = {}, 0.0
for f in [x for x in (OPT.get('fits') or '').split(',') if x]:
    z = np.load(f, allow_pickle=False)
    assert np.array_equal(z['idx'], sets['seen']), f'{f}: not fitted on this tree\'s visible-face points'
    names = [str(n) for n in z['names']]
    assert names == list(M.names), f'{f}: other controls'
    for i, p in enumerate(z['pids']):
        if str(p) in people:
            given[str(p)] = {f'face.adjust_{n}': float(d) for n, d in zip(names, z['deltas'][i]) if float(d) != 0.0}
for p, t in zip(pids, true):
    here = None
    if p not in given or len(given) <= 8 or pids.index(p) % 12 == 0:           # fit here; and re-check 1 in 12 of the given
        here = L.fit_controls(M, sets['seen'], np.ascontiguousarray(t[sets['seen']], np.float64))
    if p in given:
        if here is not None:
            worst = max([worst] + [abs(here.get(k, 0.0) - given[p].get(k, 0.0)) for k in set(here) | set(given[p])])
        doc_people[p].update(fit_seen=given[p], fit_seen_from='file')
    else:
        doc_people[p].update(fit_seen=here, fit_seen_from='here')
print(f'visible-face fits: from the files {len(given)}, fitted here {len(pids) - len(given)}; largest difference, mm, '
      f'between a file\'s edit and the same fit made here (1 person in 12): {worst:.3f}')
sys.path.insert(0, TREE)
from runner import reward_v3 as RW                                       # noqa: E402
tables = {}
if 'no-skin-table' not in OPT:
    tables['skin'] = L.skin_table(M.B)
from prim import env as ENV                                              # noqa: E402
mf = OPT.get('hdri-manifest') or os.path.join(ENV.HDRI_MANIFEST_DIR, ENV.HDRI_MANIFEST_NAME)
if os.path.isfile(mf):
    tables['hdri_class'] = L.hdri_classes(mf)
doc = {'version': L.PACK_VERSION, 'start_sha256': M.start_sha256, 'ranges': {k: list(v) for k, v in M.ranges.items()},
       'tables': tables, 'people': doc_people, 'reward': RW.VERSION}
arrays = {'pids': np.array(pids), 'region_names': np.array(rnames),
          'fv': np.array(RW.front_axes(r0[sets['seen']]), np.int64)}
for s_, idx in sets.items():
    arrays[f'idx_{s_}'] = idx.astype(np.int64)
    arrays[f'region_{s_}'] = rids[s_]
    arrays[f'rt_{s_}'] = np.stack([np.ascontiguousarray(t[idx], np.float64) for t in true])
    arrays[f'r0_{s_}'] = np.ascontiguousarray(r0[idx], np.float64)
with open(OUT + '.npz', 'wb') as f:
    np.savez(f, **arrays)
with open(OUT + '.json', 'w') as f:
    json.dump(doc, f, sort_keys=True)
for s_, idx in sets.items():
    print(f'point set {s_}: {len(idx)} points |', {n: int((rids[s_] == i).sum()) for i, n in enumerate(rnames)
                                                  if (rids[s_] == i).any()})
print('truth pack', OUT, '| people', len(pids), '| tables', sorted(tables), '| start', M.start_sha256[:16],
      '| front-view axes', arrays['fv'].tolist())
