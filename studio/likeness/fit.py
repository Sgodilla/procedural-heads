"""Low-DOF MetaHuman head fit from one front photo (PCA shape prior + expression + camera), then pose-only fits.

  fit.py --front FRONT.npz --out DIR [--pose Q34.npz ...] [--K 120] [--sigma 0.025]

FRONT.npz / Q34.npz come from photo_extract.py. The shape is fitted on the FRONT photo only: z (K PCA coefficients in
units of the library's standard deviation, prior N(0, I)), expression weights e >= 0, camera (rotation, translation,
focal). Each --pose photo then gets its own camera and expression with the shape frozen (no shape information flows
from it). Writes DIR/fit.json, DIR/neutral.npy (33845x3 cm), DIR/posed_<name>.npy and overlay PNGs.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import lk_model as L

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NOSE = {1, 2, 4, 5, 6, 19, 44, 45, 48, 49, 64, 94, 97, 98, 114, 115, 122, 131, 134, 141, 168, 195, 196, 197, 218, 219,
        220, 236, 237, 238, 239, 240, 241, 242, 274, 275, 278, 279, 294, 326, 327, 343, 344, 351, 360, 363, 370, 399,
        412, 419, 438, 439, 440, 456, 457, 458, 459, 460, 461, 462}


def load_photo(p):
    z = np.load(p, allow_pickle=False)
    meta = json.loads(str(z['meta']))
    return {'pts': z['pts'].astype(np.float32), 'seg': z['seg'], 'meta': meta, 'W': meta['W'], 'H': meta['H']}


def lmk_sets(M):
    cor = M.cor
    tight = cor['tight_mask'].copy()
    tight[468:] = False
    idx = np.where(tight)[0]
    w = np.ones(len(idx), np.float32)
    eye, brow, lip = set(cor['eye_idx'].tolist()), set(cor['brow_idx'].tolist()), set(cor['lip_idx'].tolist())
    for k, i in enumerate(idx):
        if i in eye:
            w[k] = 3.0
        elif i in lip:
            w[k] = 2.0
        elif i in brow:
            w[k] = 2.0
        elif i in NOSE:
            w[k] = 2.0
    return idx, w


def contour_candidates(M):
    """Head vertices that can form the cheek/jaw/chin outline in a frontal view (no ears, neck, nose or back)."""
    W = M.W_patch[:L.NHEAD]
    V = M.mean_np[:L.NHEAD]
    face = W[:, [7, 8, 9, 10, 16, 17, 18, 20, 21]].sum(1) > 0.5
    bad = (W[:, [11, 12, 13, 19]].sum(1) > 0.3) | (V[:, 2] < -1.0)
    return np.where(face & ~bad)[0]


def init_cam(ph, yaw_deg, mean_lmk2d_scale):
    W, H = ph['W'], ph['H']
    pts = ph['pts']
    f = 3.0 * max(W, H)
    span = float(np.linalg.norm(pts[33] - pts[263]))          # outer eye corners, ~9 cm on a head
    tz = f * 9.0 / max(span, 1.0)
    c = pts[[33, 263, 1, 61, 291]].mean(0)
    tx = (c[0] - W * 0.5) * tz / f
    ty = (c[1] - H * 0.5) * tz / f
    return [0.0, math.radians(yaw_deg), 0.0], [tx, ty - 0.0, tz], f


class ViewFit:
    def __init__(self, M, ph, idx, w, yaw_deg, center):
        self.M, self.ph = M, ph
        self.idx = idx
        self.gt = torch.tensor(ph['pts'][idx], device=DEV)
        self.w = torch.tensor(w, device=DEV)
        pts = ph['pts']
        self.iod = float(np.linalg.norm(pts[468] - pts[473]))
        aa, t, f = init_cam(ph, yaw_deg, None)
        # t is for the head centre at the origin; the model sits at y ~ 160 cm: shift by the centre
        self.center = torch.tensor(center, dtype=torch.float32, device=DEV)
        self.cam = L.Cam(ph['W'], ph['H'], aa, t, f, DEV)
        self.f0 = math.log(f)
        self.e_raw = torch.nn.Parameter(torch.full((len(M.expr_rows),), -4.0, device=DEV))

    def expr(self):
        return F.softplus(self.e_raw).clamp(max=1.0)

    def residual(self, Vposed, vis=None):
        X = self.M.lmk3d(Vposed, self.idx) - self.center
        uv, Xc = self.cam.project(X)
        r = (uv - self.gt) / self.iod
        return r, uv


def contour_loss(vf, Vposed, cand, oval_ids, below_y):
    """Radial-extremal outline: for each outline landmark (angle around the face centre), the outermost projected
    candidate vertex within +-4 deg should sit at the landmark's radius."""
    pts = vf.ph['pts']
    sel = [i for i in oval_ids if pts[i, 1] > below_y]
    if not sel:
        return Vposed.new_tensor(0.0)
    c = torch.tensor(pts[[1, 4, 5, 195]].mean(0), device=DEV)
    gt = torch.tensor(pts[sel], device=DEV)
    uv, Xc = vf.cam.project(Vposed[:L.NHEAD][cand] - vf.center)
    d = uv - c
    ang = torch.atan2(d[:, 1], d[:, 0])
    rad = d.norm(dim=1)
    dg = gt - c
    ang_g = torch.atan2(dg[:, 1], dg[:, 0])
    rad_g = dg.norm(dim=1)
    da = torch.remainder(ang[None, :] - ang_g[:, None] + math.pi, 2 * math.pi) - math.pi
    m = (da.abs() < math.radians(4.0)).float()
    # soft max of radius in each angular bin
    big = (rad[None, :] * m - 1e4 * (1 - m))
    rmax = torch.logsumexp(big / 2.0, dim=1) * 2.0
    ok = m.sum(1) > 0
    r = (rmax - rad_g)[ok] / vf.iod
    return (r ** 2).mean()


def fit_front(M, ph, K, sigma, iters, log, expr_prior=2.0):
    idx, w = lmk_sets(M)
    center = M.mean_np[:L.NHEAD].mean(0)
    vf = ViewFit(M, ph, idx, w, 0.0, center)
    z = torch.nn.Parameter(torch.zeros(K, device=DEV))
    cand = contour_candidates(M)
    oval = [int(i) for i in M.cor['oval_idx']]
    eye_y = float(ph['pts'][[33, 263, 133, 362], 1].mean())
    lam_c = 1.0

    def loss_fn(stage):
        V = M.shape(z) if stage > 0 else M.mean
        Vp = M.posed(V, vf.expr()) if stage > 1 else V
        r, _ = vf.residual(Vp)
        n = len(idx)
        data = (vf.w * F.huber_loss(r / sigma, torch.zeros_like(r), delta=3.0, reduction='none').sum(1)).sum() / n
        lc = contour_loss(vf, Vp, cand, oval, eye_y) / sigma ** 2 if stage > 0 else r.new_tensor(0.0)
        prior = (z ** 2).sum() / n * 0.5 if stage > 0 else r.new_tensor(0.0)
        pe = (vf.expr() ** 2).sum() * expr_prior / n
        pf = ((vf.cam.logf - vf.f0) ** 2) * 4.0 / n
        return data + lam_c * lc + prior + pe + pf, {'data': float(data), 'contour': float(lc), 'prior': float(prior)}

    # stage 0: rigid + focal on the mean head
    opt = torch.optim.Adam([vf.cam.aa, vf.cam.t, vf.cam.logf], lr=0.02)
    for it in range(400):
        opt.zero_grad()
        l, parts = loss_fn(0)
        l.backward()
        opt.step()
    log(f'stage0 rigid loss {float(l):.4f}')
    # stage 1-2: shape (+ expression) + camera
    for stage, n_it, lr in ((1, iters // 2, 0.03), (2, iters, 0.02)):
        params = [{'params': [z], 'lr': lr}, {'params': [vf.cam.aa, vf.cam.t, vf.cam.logf], 'lr': lr * 0.3}]
        if stage == 2:
            params.append({'params': [vf.e_raw], 'lr': lr * 2})
        opt = torch.optim.Adam(params)
        for it in range(n_it):
            opt.zero_grad()
            l, parts = loss_fn(stage)
            l.backward()
            opt.step()
        log(f'stage{stage} loss {float(l):.4f} {parts} |z|={float(z.norm()):.2f} max|z|={float(z.abs().max()):.2f}')
    return z.detach(), vf


def fit_pose(M, V, ph, sigma, iters, log, yaw_deg):
    idx_all, w_all = lmk_sets(M)
    center = M.mean_np[:L.NHEAD].mean(0)
    best = None
    for sgn in (1.0, -1.0):
        vf = ViewFit(M, ph, idx_all, w_all, sgn * yaw_deg, center)
        tris = M.tris

        def loss_fn(stage):
            Vp = M.posed(V, vf.expr()) if stage > 0 else V
            r, uv = vf.residual(Vp)
            # visibility: landmark normal facing the camera
            with torch.no_grad():
                Xc = vf.cam.to_cam(Vp[:L.NHEAD] - vf.center)
                vn = L.vertex_normals(Xc, tris)
                tv = torch.tensor(M.cor['tri_verts'][idx_all], dtype=torch.long, device=DEV)
                nl = vn[tv].mean(1)
                pl = Xc[tv].mean(1)
                facing = -(nl * pl).sum(1) / pl.norm(dim=1)
                vis = (facing > 0.15).float()
            n = max(float(vis.sum()), 1.0)
            data = (vis * vf.w * F.huber_loss(r / sigma, torch.zeros_like(r), delta=3.0, reduction='none').sum(1)).sum() / n
            pe = (vf.expr() ** 2).sum() * 2.0 / n
            pf = ((vf.cam.logf - vf.f0) ** 2) * 4.0 / n
            return data + pe + pf, vis
        opt = torch.optim.Adam([vf.cam.aa, vf.cam.t, vf.cam.logf], lr=0.02)
        for it in range(400):
            opt.zero_grad()
            l, vis = loss_fn(0)
            l.backward()
            opt.step()
        opt = torch.optim.Adam([{'params': [vf.cam.aa, vf.cam.t, vf.cam.logf], 'lr': 0.005},
                                {'params': [vf.e_raw], 'lr': 0.04}])
        for it in range(iters):
            opt.zero_grad()
            l, vis = loss_fn(1)
            l.backward()
            opt.step()
        log(f'pose fit sign {sgn}: loss {float(l):.4f} visible {int(vis.sum())}')
        if best is None or float(l) < best[0]:
            best = (float(l), vf)
    return best[1]


def overlay(ph, uv, gt, path):
    from PIL import Image, ImageDraw
    img = Image.open(ph['meta']['path']).convert('RGB')
    d = ImageDraw.Draw(img)
    for (a, b) in zip(uv, gt):
        d.ellipse([b[0] - 3, b[1] - 3, b[0] + 3, b[1] + 3], fill=(0, 255, 0))
        d.ellipse([a[0] - 3, a[1] - 3, a[0] + 3, a[1] + 3], fill=(255, 0, 0))
    img.save(path, quality=90)


def report_view(M, vf, Vp, name, out, log):
    with torch.no_grad():
        r, uv = vf.residual(Vp)
        err = (r.norm(dim=1) * vf.iod).cpu().numpy()
    log(f'{name}: median landmark error {np.median(err):.2f} px ({np.median(err) / vf.iod * 100:.2f}% IOD), '
        f'IOD {vf.iod:.1f} px')
    try:
        overlay(vf.ph, uv.cpu().numpy(), vf.gt.cpu().numpy(), os.path.join(out, f'overlay_{name}.jpg'))
    except Exception as e:  # noqa: BLE001
        log(f'overlay failed: {e}')
    e = vf.expr().detach().cpu().numpy()
    return {'cam': vf.cam.export(), 'center': vf.center.cpu().numpy().tolist(),
            'expr': {n: round(float(x), 4) for n, x in zip(M.expr_rows, e) if x > 0.01},
            'expr_vec': e.tolist(), 'median_px': float(np.median(err)), 'iod_px': vf.iod,
            'photo': vf.ph['meta']['path']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--front', required=True)
    ap.add_argument('--pose', action='append', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--K', type=int, default=120)
    ap.add_argument('--sigma', type=float, default=0.025)
    ap.add_argument('--iters', type=int, default=600)
    ap.add_argument('--expr-prior', type=float, default=2.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)
    t0 = time.time()
    torch.manual_seed(0)
    M = L.Model(DEV, K=a.K)
    ph = load_photo(a.front)
    z, vf = fit_front(M, ph, a.K, a.sigma, a.iters, log, a.expr_prior)
    V = M.shape(z).detach()
    rec = {'K': a.K, 'sigma': a.sigma, 'z': z.cpu().numpy().tolist(), 'views': {}}
    rec['views']['front'] = report_view(M, vf, M.posed(V, vf.expr()).detach(), 'front', a.out, log)
    np.save(os.path.join(a.out, 'neutral.npy'), V.cpu().numpy().astype(np.float32))
    np.save(os.path.join(a.out, 'posed_front.npy'), M.posed(V, vf.expr()).detach().cpu().numpy().astype(np.float32))
    for p in a.pose:
        name = os.path.splitext(os.path.basename(p))[0]
        php = load_photo(p)
        yaw = float(php['meta']['pose'][0])
        vfp = fit_pose(M, V, php, a.sigma, 500, log, yaw)
        Vp = M.posed(V, vfp.expr()).detach()
        rec['views'][name] = report_view(M, vfp, Vp, name, a.out, log)
        np.save(os.path.join(a.out, f'posed_{name}.npy'), Vp.cpu().numpy().astype(np.float32))
    # plausibility numbers: displacement from the library mean
    d = (V - M.mean)[:L.NHEAD].norm(dim=1).cpu().numpy() * 10
    rec['disp_from_mean_mm'] = {'mean': float(d.mean()), 'p95': float(np.percentile(d, 95)), 'max': float(d.max())}
    rec['z_norm'] = float(z.norm())
    rec['z_absmax'] = float(z.abs().max())
    rec['seconds'] = round(time.time() - t0, 1)
    rec['log'] = lines
    json.dump(rec, open(os.path.join(a.out, 'fit.json'), 'w'), indent=1)
    log(f"done in {rec['seconds']} s; disp from mean {rec['disp_from_mean_mm']}")


if __name__ == '__main__':
    main()
