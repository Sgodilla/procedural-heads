"""Shared model code for the likeness fitter (torch): PCA shape model, expression basis, topology, correspondence.

Coordinates: DNA cm (x = character's left, y up, z front). Camera (OpenCV): X_cam = R @ X + t, u = f X/Z + cx,
v = f Y/Z + cy. R includes the flip diag(1, -1, -1) so a face looking at the camera has R close to that flip.
"""
import json
import math
import os

import numpy as np
import torch

LIB = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'
PCA = '/data/chargen_data/agent_tmp/studio/likeness/model/pca.npz'
EXPR_DIR = '/data/chargen_data/agent_tmp/expr/basis/expr_basis_v1'
CORR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'mh_mp_corresp.npz')
NHEAD = 24049
NALL = 33845
FLIP = np.diag([1.0, -1.0, -1.0])

# Expression rows used for fitting (preset-mean deltas). 'smirk_R@x' are mirrored copies of smirk (which is one-sided).
EXPR_ROWS = ['smile@0.5', 'smile@1.0', 'smirk@0.5', 'smirk@1.0', 'smirk_R@0.5', 'smirk_R@1.0', 'squint@0.5',
             'squint@1.0', 'frown@0.5', 'blink@0.5', 'sad@0.5', 'angry@0.5', 'pucker@0.5', 'jaw@0.25', 'surprise@0.5',
             'disgust@0.5', 'gaze_left@0.5', 'gaze_right@0.5', 'gaze_up@0.5', 'gaze_down@0.5']


def head_tris():
    z = np.load(os.path.join(LIB, 'identities', 'topology_lod0.npz'), allow_pickle=False)
    fs, fv, cuv = z['m0_face_sizes'], z['m0_face_verts'], z['m0_corner_uv']
    assert (fs == 4).all()
    q = fv.reshape(-1, 4)
    quv = cuv.reshape(-1, 4, 2)
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 0)
    tuv = np.concatenate([quv[:, [0, 1, 2]], quv[:, [0, 2, 3]]], 0)
    return tris.astype(np.int64), tuv.astype(np.float32)


def mirror_map(V, device):
    """For every vertex, the index of the vertex nearest its mirror image (x -> -x), per mesh block."""
    from_counts = [24049, 4246, 660, 770, 770, 552, 2144, 268, 386]
    offs = np.concatenate([[0], np.cumsum(from_counts)])
    out = np.zeros(len(V), np.int64)
    Vt = torch.tensor(V, dtype=torch.float32, device=device)
    for k in range(len(from_counts)):
        a, b = offs[k], offs[k + 1]
        src = Vt[a:b].clone()
        src[:, 0] = -src[:, 0]
        # eyes: left/right eye meshes are each other's mirrors
        if k == 3:
            a2, b2 = offs[4], offs[5]
        elif k == 4:
            a2, b2 = offs[3], offs[4]
        else:
            a2, b2 = a, b
        tgt = Vt[a2:b2]
        for c0 in range(0, b - a, 4096):
            d = torch.cdist(src[c0:c0 + 4096], tgt)
            out[a + c0:a + min(c0 + 4096, b - a)] = (a2 + d.argmin(1)).cpu().numpy()
    return out


class Model:
    def __init__(self, device, K=120, expr_rows=EXPR_ROWS):
        self.device = device
        z = np.load(PCA)
        self.mean_np = z['mean'].astype(np.float32)
        self.K = K
        self.sigma = torch.tensor(z['sigma'][:K], dtype=torch.float32, device=device)
        self.mean = torch.tensor(self.mean_np, device=device)
        self.B = torch.tensor(z['U'][:K], device=device) * self.sigma[:, None, None]       # [K, N, 3]
        tris, tuv = head_tris()
        self.tris_np, self.tuv_np = tris, tuv
        self.tris = torch.tensor(tris, device=device)
        cor = np.load(CORR)
        self.cor = {k: cor[k] for k in cor.files}
        self.mir = mirror_map(self.mean_np, device)
        # expression basis: preset-mean deltas (cm)
        meta = json.load(open(os.path.join(EXPR_DIR, 'meta.json')))
        rows = meta['rows']
        presets = meta['presets']
        keep = [j for j, n in enumerate(presets) if n != 'Bo']
        D = np.load(os.path.join(EXPR_DIR, 'deltas.npy'), mmap_mode='r')
        E = []
        for r in expr_rows:
            mirror = r.startswith('smirk_R')
            rr = r.replace('smirk_R', 'smirk')
            d = D[rows.index(rr)][keep].astype(np.float32).mean(0) * float(meta['step_cm'])
            if mirror:
                d = d[self.mir].copy()
                d[:, 0] = -d[:, 0]
            E.append(d)
        self.expr_rows = list(expr_rows)
        self.E = torch.tensor(np.stack(E), device=device)                              # [nE, N, 3]
        pw = np.load(os.path.join(LIB, 'patch_weights.npz'))['W'].astype(np.float32)
        self.W_patch = pw

    def shape(self, z):
        return self.mean + torch.einsum('k,knd->nd', z, self.B[:len(z)])

    def posed(self, V, e):
        return V + torch.einsum('e,end->nd', e, self.E)

    def lmk3d(self, V, idx):
        tv = torch.tensor(self.cor['tri_verts'][idx], dtype=torch.long, device=self.device)
        b = torch.tensor(self.cor['bary'][idx], dtype=torch.float32, device=self.device)
        return (b[:, :, None] * V[tv]).sum(1)


def rodrigues(aa):
    th = torch.linalg.norm(aa) + 1e-12
    k = aa / th
    K = torch.zeros(3, 3, device=aa.device, dtype=aa.dtype)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3, device=aa.device) + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


class Cam(torch.nn.Module):
    """R = rodrigues(aa) @ FLIP; t (cm); f (px) = exp(logf); principal point at the image centre."""

    def __init__(self, W, H, aa, t, f, device):
        super().__init__()
        self.W, self.H = W, H
        self.aa = torch.nn.Parameter(torch.tensor(aa, dtype=torch.float32, device=device))
        self.t = torch.nn.Parameter(torch.tensor(t, dtype=torch.float32, device=device))
        self.logf = torch.nn.Parameter(torch.tensor(math.log(f), dtype=torch.float32, device=device))
        self.flip = torch.tensor(FLIP, dtype=torch.float32, device=device)

    def R(self):
        return rodrigues(self.aa) @ self.flip

    def to_cam(self, X):
        return X @ self.R().T + self.t

    def project(self, X):
        Xc = self.to_cam(X)
        f = torch.exp(self.logf)
        u = f * Xc[:, 0] / Xc[:, 2] + self.W * 0.5
        v = f * Xc[:, 1] / Xc[:, 2] + self.H * 0.5
        return torch.stack([u, v], 1), Xc

    def export(self):
        return {'W': self.W, 'H': self.H, 'R': self.R().detach().cpu().numpy().tolist(),
                't': self.t.detach().cpu().numpy().tolist(), 'f': float(torch.exp(self.logf).item())}


def vertex_normals(V, tris):
    n = torch.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]], dim=1)
    vn = torch.zeros_like(V)
    for k in range(3):
        vn.index_add_(0, tris[:, k], n)
    return vn / vn.norm(dim=1, keepdim=True).clamp(min=1e-9)
