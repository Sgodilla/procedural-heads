"""The photo fitter's model file (measure.face_fit, scene_server/measure/photo_fit.py), built once from MetaHuman-derived
inputs. The output is MetaHuman-derived: it stays on D: and reaches a rented machine only by upload, never git.

    <python> -I -B build_fit_model.py TREE OUT.npz [--K=200]

Inputs (read only):
  PCA      the label-free shape model of the 1,194 library rest heads (studio/likeness/build_pca.py:
           mean [33845, 3] cm, U [K, 33845, 3] unit directions, sigma [K] cm). No grouping of the heads is read.
  CORR     MediaPipe's 478 points on the MetaHuman head (tri_verts, bary, tight_mask, eye/brow/lip/oval index):
           studio/likeness/data/mh_mp_corresp.npz.
  EXPR     the expression basis the scene server poses faces with (expr_basis_v1: deltas [rows, presets, V, 3] in
           step_cm units); the fitter uses each row's mean over the presets except Bo, as the server's other
           label-free readers do.
  PATCHES  the library's patch weights (which head vertices can form the cheek / jaw / chin outline).
  START    the pooled-mean start head (the face model of tools/rl0/rl0_lib, the reward's): the edit Jacobian of the 23
           face controls on a sample of head-skin points, for the map from a fitted shape to face.adjust_* edits.

What the file holds (all float32 unless named):
  K, sigma, pca_sha256, corr_sha256, expr_sha256, start_sha256 (text)
  lm_mean [478, 3], lm_B [478, 3, K] (sigma-scaled: a shape is mean + B z, z ~ N(0, 1)), lm_E [478, 3, nE]
  lm_tri_mean [478, 3, 3], lm_tri_B [478, 3, 3, K] (the three corners of each point's triangle: visibility)
  lm_region [478] int8 (REGIONS), lm_tight [478] bool
  oval_idx [36] int32, cand_mean [C, 3], cand_B [C, 3, K], cand_E [C, 3, nE]
  expr_rows [nE] (text)
  map_names [23] (text), map_idx [P] int32 (sampled seen-face points), map_r0 [P, 3] (start head),
  map_J [P, 3, 23] (mesh per mm of each control at the start), map_mean [P, 3], map_B [P, 3, K]
"""
import hashlib
import json
import os
import sys

import numpy as np

ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
OPT = dict(a[2:].split('=', 1) for a in sys.argv[1:] if a.startswith('--') and '=' in a)
TREE, OUT = ARGS[:2]
K = int(OPT.get('K', 200))
PCA = OPT.get('pca', '/data/chargen_data/agent_tmp/studio/likeness/model/pca.npz')
CORR = OPT.get('corr', os.path.expandvars('${CHARGEN_STUDIO}/likeness/data/mh_mp_corresp.npz'))
EXPR = OPT.get('expr', '/data/chargen_data/agent_tmp/expr/basis/expr_basis_v1')
LIB = OPT.get('lib', '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib')
START = OPT.get('start', '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev/pool/pool_mean_state.json')
NHEAD = 24049
# expression rows the fitter may explain a photo's face with (expr_basis_v1 names; *_R = the mirrored one-sided row)
EXPR_ROWS = ['smile@0.5', 'smile@1.0', 'smile_teeth@0.5', 'smile_teeth@1.0', 'laugh@0.5', 'laugh@1.0',
             'smirk@0.5', 'smirk@1.0', 'smirk_R@0.5', 'smirk_R@1.0', 'surprise@0.5', 'surprise@1.0', 'fear@0.5',
             'fear@1.0', 'sad@0.5', 'sad@1.0', 'angry@0.5', 'angry@1.0', 'disgust@0.5', 'frown@0.5', 'frown@1.0',
             'squint@0.5', 'pucker@0.5', 'jaw@0.25', 'jaw@0.5', 'jaw@1.0', 'blink@0.5', 'blink@1.0']
REGIONS = ['eyes', 'brows', 'nose', 'mouth', 'oval', 'cheeks']     # lm_region codes 0..5
NOSE = {1, 2, 4, 5, 6, 19, 44, 45, 48, 49, 64, 94, 97, 98, 114, 115, 122, 131, 134, 141, 168, 195, 196, 197, 218, 219,
        220, 236, 237, 238, 239, 240, 241, 242, 274, 275, 278, 279, 294, 326, 327, 343, 344, 351, 360, 363, 370, 399,
        412, 419, 438, 439, 440, 456, 457, 458, 459, 460, 461, 462}
MAP_STEP = 4             # every 4th seen-face point for the control map


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def mirror_map(V):
    """Head vertex -> the head vertex nearest its mirror image (x -> -x)."""
    H = V[:NHEAD]
    src = H.copy()
    src[:, 0] = -src[:, 0]
    out = np.zeros(NHEAD, np.int64)
    for c in range(0, NHEAD, 2048):
        d = ((src[c:c + 2048, None, :] - H[None]) ** 2).sum(-1)
        out[c:c + 2048] = d.argmin(1)
    return out


def main():
    z = np.load(PCA)
    mean = z['mean'].astype(np.float64)
    B = (z['U'][:K].astype(np.float64) * z['sigma'][:K, None, None].astype(np.float64))      # [K, V, 3]
    cor = np.load(CORR)
    tv, bary = cor['tri_verts'].astype(np.int64), cor['bary'].astype(np.float64)
    assert tv.max() < NHEAD
    meta = json.load(open(os.path.join(EXPR, 'meta.json')))
    rows, presets = meta['rows'], meta['presets']
    keep = [j for j, n in enumerate(presets) if n != 'Bo']
    D = np.load(os.path.join(EXPR, 'deltas.npy'), mmap_mode='r')
    mir = mirror_map(mean)
    E = []
    for r in EXPR_ROWS:
        rr = r.replace('smirk_R', 'smirk')
        d = np.asarray(D[rows.index(rr)][keep], np.float64).mean(0)[:NHEAD] * float(meta['step_cm'])
        if r.startswith('smirk_R'):
            d = d[mir].copy()
            d[:, 0] = -d[:, 0]
        E.append(d)
    E = np.stack(E)                                                        # [nE, NHEAD, 3]

    def at(arr):   # [.., V, 3] -> landmark points [.., 478, 3] by barycentric weights
        return np.einsum('lk,...lkd->...ld', bary, arr[..., tv, :])

    lm_mean = at(mean)
    lm_B = np.moveaxis(at(B), 0, -1)                                       # [478, 3, K]
    lm_E = np.moveaxis(at(E), 0, -1)
    lm_tri_mean = mean[tv]                                                 # [478, 3, 3]
    lm_tri_B = np.moveaxis(B[:, tv, :], 0, -1)                             # [478, 3, 3, K]
    reg = np.full(478, 5, np.int8)
    for i in cor['eye_idx']:
        reg[i] = 0
    for i in cor['brow_idx']:
        reg[i] = 1
    for i in NOSE:
        reg[i] = 2
    for i in cor['lip_idx']:
        reg[i] = 3
    for i in cor['oval_idx']:
        reg[i] = 4
    tight = cor['tight_mask'].copy()
    tight[468:] = False
    pw = np.load(os.path.join(LIB, 'patch_weights.npz'))['W'].astype(np.float32)[:NHEAD]
    face = pw[:, [7, 8, 9, 10, 16, 17, 18, 20, 21]].sum(1) > 0.5
    bad = (pw[:, [11, 12, 13, 19]].sum(1) > 0.3) | (mean[:NHEAD, 2] < -1.0)
    cand = np.where(face & ~bad)[0]

    # the control map: the start head's edit Jacobian on every MAP_STEP-th seen-face point
    sys.path.insert(0, os.path.join(TREE, 'tools', 'rl0'))
    import rl0_lib as RL
    M = RL.FaceModel(TREE, START, {})
    sets, _rid, _names = M.point_sets()
    pidx = sets['seen'][::MAP_STEP]
    r0 = M.built({})
    names = [f'face.adjust_{n}' for n in M.names]
    J = np.stack([(M.built({n: RL.STEP_MM})[pidx] - r0[pidx]) / RL.STEP_MM for n in names], -1)     # [P, 3, 23]
    ranges = np.array([M.ranges[n] for n in names], np.float64)

    out = dict(K=np.int64(K), sigma=z['sigma'][:K].astype(np.float32),
               pca_sha256=np.array(sha(PCA)), corr_sha256=np.array(sha(CORR)),
               expr_sha256=np.array(sha(os.path.join(EXPR, 'deltas.npy'))), start_sha256=np.array(M.start_sha256),
               lm_mean=lm_mean.astype(np.float32), lm_B=lm_B.astype(np.float32), lm_E=lm_E.astype(np.float32),
               lm_tri_mean=lm_tri_mean.astype(np.float32), lm_tri_B=lm_tri_B.astype(np.float32),
               lm_region=reg, lm_tight=tight, regions=np.array(REGIONS),
               oval_idx=cor['oval_idx'].astype(np.int32), cand_mean=mean[cand].astype(np.float32),
               cand_B=np.moveaxis(B[:, cand, :], 0, -1).astype(np.float32),
               cand_E=np.moveaxis(E[:, cand, :], 0, -1).astype(np.float32), expr_rows=np.array(EXPR_ROWS),
               head_centre=mean[:NHEAD].mean(0).astype(np.float32),
               map_names=np.array(names), map_idx=pidx.astype(np.int32), map_r0=r0[pidx].astype(np.float32),
               map_J=J.astype(np.float32), map_ranges=ranges.astype(np.float32),
               map_mean=mean[pidx].astype(np.float32), map_B=np.moveaxis(B[:, pidx, :], 0, -1).astype(np.float32))
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    with open(OUT + '.tmp', 'wb') as f:
        np.savez(f, **out)
    os.replace(OUT + '.tmp', OUT)
    print('fit model', OUT, sha(OUT), '| K', K, '| contour candidates', len(cand), '| map points', len(pidx),
          '| expression rows', len(EXPR_ROWS), '| MB', round(os.path.getsize(OUT) / 1e6, 1))


if __name__ == '__main__':
    main()
