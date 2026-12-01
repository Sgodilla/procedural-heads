"""GATE C controls: an lk_render job (the likeness agent's renderer and its fitted cameras of the portrait and
the unseen photo) for heads of our set_shape weights. Each weights head is aligned rigidly (no scale) onto the studio's
neutral, then carried into each matched pose as the studio head was: posed_ours = posed_studio + R_pose (ours - studio
neutral) (R_pose: the rigid fit of the studio neutral onto its posed mesh; the expression offsets stay the studio's).
Heads: for each weights file and view, 'tex' (the studio's photo albedo) and 'lib' (library skin index 0 tone T2, as the
op1 render); plus the studio head itself with library skin. Evaluation only; outputs stay on D:.
    <measure python> -I -B make_lk_job.py TREE STUDIO_NEUTRAL.npy SRC_JOB.json OUT_DIR NAME=WEIGHTS.json [...]"""
import copy, json, os, sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
TREE, NEU, SRC, OUT = sys.argv[1:5]
W = [a.split('=', 1) for a in sys.argv[5:]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import build_shape_map as BS
BS.np = np
sys.path.insert(0, os.path.join(TREE, 'tools', 'rl0'))
import rl0_lib as RL
M = RL.FaceModel(TREE, BS.START, {})
fa = M.fa
lf = fa.face_of(M.pref)
W0, t0, B, model = fa.library_weights(lf), lf.t_place, fa.ws.B, fa.model
rest = lambda z: model.rest(W0 + (B @ z).reshape(W0.shape)) + model.Dtr @ t0
S = np.load(NEU).astype(np.float64)
src = json.load(open(SRC))
os.makedirs(OUT, exist_ok=True)
views = {h['views'][0]['name']: (h['rest_npy'], h['views'][0]) for h in src['heads'] if h.get('albedo_png')}
base = next(h for h in src['heads'] if h.get('albedo_png'))
heads = []


def head(name, npy, view, albedo):
    h = copy.deepcopy(base)
    h['name'] = name
    h['rest_npy'] = npy
    h['views'] = [dict(view, name=name)]
    if albedo:
        h['albedo_png'] = base['albedo_png']
    else:
        h.pop('albedo_png', None)
    return h


for vname, (pnpy, view) in views.items():
    if vname not in ('match_front', 'match_listens'):
        continue
    P = np.load(pnpy).astype(np.float64)
    Rp, ap, bp = BS.rotation(S, P)
    heads.append(head(f'studio_lib_{vname[6:]}', pnpy, view, False))
    for name, wf in W:
        O = rest(np.asarray(json.load(open(wf)), np.float64))
        R, a, b = BS.rotation(O, S)
        OS = (O - a) @ R.T + b
        PO = P + (OS - S) @ Rp.T
        f = os.path.join(OUT, f'posed_{name}_{vname[6:]}.npy')
        np.save(f, PO.astype(np.float32))
        heads.append(head(f'{name}_tex_{vname[6:]}', f, view, True))
        heads.append(head(f'{name}_lib_{vname[6:]}', f, view, False))
job = {k: v for k, v in src.items() if k != 'heads'}
job.update(out_dir=os.path.join(OUT, 'renders'), heads=heads, device='CPU')
json.dump(job, open(os.path.join(OUT, 'job.json'), 'w'), indent=1)
print('heads', [h['name'] for h in heads])
