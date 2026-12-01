"""The mixed movement (exprlib.Basis) against rule pr's own rig of the same face, row by row.
python -I -B validate_mix.py TREE BASIS EVAL_DIR OUT.json ID ...   (EVAL_DIR/<ID>.npz from basis_eval.py on the pr DNA)"""
import json, os, sys
import numpy as np
tree, basis, evd, out = sys.argv[1:5]
ids = sys.argv[5:]
sys.path.insert(0, os.path.join(tree, 'scene_server'))
sys.path.insert(0, os.path.join(tree, 'design', 'primitives', 'e2_face'))
import e2lib as E
from exprlib import table as T, basis as XB
M = E.Model()
Bz = XB.Basis(basis, os.path.join(E.LIB, 'patch_weights.npz'), preset_names=M.names)
rows = [n for n, _ in T.rows()]
rep = {}
for i in ids:
    with open(os.path.join(E.LIB, 'identities', i.split('_')[0], i, 'state.json')) as f:
        Wg = E.load_face_weights(M, {'patch_weights': json.load(f)['patch_weights'], 'version': None}, allow_placed=True)
    with np.load(os.path.join(evd, i + '.npz')) as z:
        D = np.asarray(z['D'], np.float64); V0 = np.asarray(z['V0'], np.float64)
    A = Bz.vertex_weights(Wg)
    rest_err = float(np.abs(M.rest(Wg) - V0).max()) * 10
    r = {'rest_vs_model_mm_max': round(rest_err, 4), 'rows': {}}
    worst = []
    for k, n in enumerate(rows):
        mix = Bz.step * np.einsum('va,avc->vc', A, np.asarray(Bz.D[k], np.float32))
        e = np.linalg.norm(mix - D[k], axis=1) * 10                  # mm, all 9 meshes
        mv = np.linalg.norm(D[k], axis=1) * 10
        eh = e[:E.NHEAD]; moved = mv[:E.NHEAD] > 0.5
        r['rows'][n] = {'head_p95_moved': round(float(np.percentile(eh[moved], 95)) if moved.any() else 0.0, 3),
                        'head_max': round(float(eh.max()), 3), 'move_max': round(float(mv.max()), 2),
                        **{E.MESH_NAMES[m].split('_')[0] + '_max': round(float(e[E.OFFS[m]:E.OFFS[m + 1]].max()), 3) for m in range(1, 9)}}
        worst.append((float(eh.max()), n))
    full = [n for n in rows if n.endswith('@1.0')]
    r['summary'] = {'head_p95_moved_mm_over_full_rows': [min(r['rows'][n]['head_p95_moved'] for n in full), max(r['rows'][n]['head_p95_moved'] for n in full)],
                    'head_max_mm': max(w for w, _ in worst), 'worst_row': max(worst)[1],
                    'other_meshes_max_mm': {k: max(v[k] for v in r['rows'].values()) for k in list(r['rows'][rows[0]]) if k.endswith('_max') and k not in ('head_max', 'move_max')}}
    rep[i] = r
    print(i, json.dumps(r['summary']), 'rest', r['rest_vs_model_mm_max'])
json.dump(rep, open(out, 'w'), indent=1)
