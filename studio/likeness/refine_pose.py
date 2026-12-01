"""Detector-bias-corrected pose refinement for one view (camera + expression; the shape stays frozen).

  refine_pose.py --fit FIT_DIR --view q34 --photo Q34.npz --render RENDER.png --scale 0.5

MediaPipe is run on a render of the fitted head made with this view's camera. For each landmark, bias = (render
landmark) - (model landmark projected with the same camera): the detector's own offset on this head at this pose.
The camera and expression are then refitted so that model landmark + bias lands on the photo's landmark. The photo
gives only pose and expression; no shape parameter is touched. Updates fit.json and posed_<view>.npy in place
(the previous values are kept under views[<view>_prev]).
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import lk_model as L
from fit import DEV, ViewFit, lmk_sets, load_photo


def mp_points(path, scale):
    import subprocess
    code = ("import os,sys,json,cv2,numpy as np;sys.path.insert(0,os.environ['CHARGEN_REPO']);"
            "from scene_server.measure import mp as MP;M=MP.MediaPipe(segmenter=False);"
            "d=M.detect_tta9(cv2.cvtColor(cv2.imread(sys.argv[1]),cv2.COLOR_BGR2RGB));"
            "print('PTS'+json.dumps(d['pts'].tolist()))")
    r = subprocess.run([os.path.expanduser('~/venvs/chargen-tools/bin/python3'), '-c', code, path],
                       capture_output=True, text=True)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith('PTS')]
    if not line:
        raise RuntimeError('no face on the render: ' + r.stderr[-300:])
    return np.array(json.loads(line[0][3:]), np.float32) / scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fit', required=True)
    ap.add_argument('--view', default='q34')
    ap.add_argument('--photo', required=True)
    ap.add_argument('--render', required=True)
    ap.add_argument('--scale', type=float, default=0.5)
    ap.add_argument('--sigma', type=float, default=0.025)
    ap.add_argument('--iters', type=int, default=500)
    a = ap.parse_args()
    fitj = json.load(open(os.path.join(a.fit, 'fit.json')))
    v = fitj['views'][a.view]
    M = L.Model(DEV, K=fitj['K'])
    V = torch.tensor(np.load(os.path.join(a.fit, 'neutral.npy')), device=DEV)
    ph = load_photo(a.photo)
    idx, w = lmk_sets(M)
    vf = ViewFit(M, ph, idx, w, 0.0, np.array(v['center']))
    R = np.array(v['cam']['R']) @ L.FLIP                      # R = rodrigues(aa) @ FLIP
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    aa = np.zeros(3) if th < 1e-8 else th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    with torch.no_grad():
        vf.cam.aa.copy_(torch.tensor(aa, dtype=torch.float32))
        vf.cam.t.copy_(torch.tensor(v['cam']['t'], dtype=torch.float32))
        vf.cam.logf.copy_(torch.tensor(np.log(v['cam']['f']), dtype=torch.float32))
        e = torch.tensor(v['expr_vec'], dtype=torch.float32, device=DEV).clamp(1e-4, 0.999)
        vf.e_raw.copy_(torch.log(torch.expm1(e)))
        vf.f0 = float(np.log(v['cam']['f']))
        r0, uv0 = vf.residual(M.posed(V, vf.expr()))
    pr = mp_points(a.render, a.scale)[idx]
    bias = pr - uv0.cpu().numpy()
    iod = vf.iod
    good = np.linalg.norm(bias, axis=1) < 0.06 * iod
    tgt = ph['pts'][idx] - bias
    vf.gt = torch.tensor(tgt, device=DEV)
    gw = torch.tensor(good.astype(np.float32), device=DEV)
    before = float(np.median(np.linalg.norm(pr - ph['pts'][idx], axis=1)) / iod * 100)
    tris = M.tris
    tv = torch.tensor(M.cor['tri_verts'][idx], dtype=torch.long, device=DEV)
    opt = torch.optim.Adam([{'params': [vf.cam.aa, vf.cam.t, vf.cam.logf], 'lr': 0.003},
                            {'params': [vf.e_raw], 'lr': 0.03}])
    for it in range(a.iters):
        opt.zero_grad()
        Vp = M.posed(V, vf.expr())
        r, uv = vf.residual(Vp)
        with torch.no_grad():
            Xc = vf.cam.to_cam(Vp[:L.NHEAD] - vf.center)
            vn = L.vertex_normals(Xc, tris)
            nl, pl = vn[tv].mean(1), Xc[tv].mean(1)
            vis = ((-(nl * pl).sum(1) / pl.norm(dim=1)) > 0.15).float() * gw
        n = max(float(vis.sum()), 1.0)
        data = (vis * vf.w * F.huber_loss(r / a.sigma, torch.zeros_like(r), delta=3.0, reduction='none').sum(1)).sum() / n
        loss = data + (vf.expr() ** 2).sum() * 2.0 / n + ((vf.cam.logf - vf.f0) ** 2) * 4.0 / n
        loss.backward()
        opt.step()
    Vp = M.posed(V, vf.expr()).detach()
    fitj['views'][a.view + '_prev'] = v
    e = vf.expr().detach().cpu().numpy()
    nv = dict(v)
    nv.update({'cam': vf.cam.export(), 'expr': {n_: round(float(x), 4) for n_, x in zip(M.expr_rows, e) if x > 0.01},
               'expr_vec': e.tolist(), 'refined_with': a.render, 'render_vs_photo_median_pct_iod_before': before,
               'bias_landmarks_used': int(good.sum())})
    fitj['views'][a.view] = nv
    json.dump(fitj, open(os.path.join(a.fit, 'fit.json'), 'w'), indent=1)
    np.save(os.path.join(a.fit, f'posed_{a.view}.npy'), Vp.cpu().numpy().astype(np.float32))
    print(json.dumps({'before_pct_iod': round(before, 2), 'used': int(good.sum()), 'expr': nv['expr'],
                      'loss': float(loss)}, indent=1))


if __name__ == '__main__':
    main()
