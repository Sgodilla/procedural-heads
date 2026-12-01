"""The fitter round: the map from the fitter's shape coefficients (the 200 whitened PCA coefficients of
fit_model_v1.npz) to face.set_shape's weights (the 405 free numbers of the frozen weight space, e2lib.WeightSpace), at
the pooled-mean start head. Laptop or box, numpy, one BLAS thread, no Blender. Writes FIT_MODEL_V2 = fit_model_v1's
arrays + shape_z0 [405], shape_Zm [K, 405], shape_ridge, shape_seen_weight and the input sha256s.

The head of weights z is Model.rest(W0 + B z) + Dtr @ T_place (the backend's face with only a set shape: weight_parts
then evaluate). Near the start that is linear in z: J = d rest / d z (central differences at z = 0, all 33,845
vertices), and the map is the ridge least squares of J z = (PCA head - start head), each vertex weighted 1 and the
visible-face ('seen') points SEEN_WEIGHT, the PCA head rigidly aligned (no scale) to the start head first. On 20 TRAIN
people the mapped head is as near the truth as the PCA head itself (median g3 0.202 vs 0.201 mm: probe of 29 Nov).
MetaHuman-derived output: D: or a rented machine, never git.
    <measure python> -I -B build_shape_map.py TREE FIT_MODEL_V1 FIT_MODEL_V2
"""
import hashlib
import os
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
TREE, FITM, OUT = sys.argv[1:4]
PCA = '/data/chargen_data/agent_tmp/studio/likeness/model/pca.npz'
START = '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev/pool/pool_mean_state.json'
SEEN_WEIGHT, RIDGE, STEP = 4.0, 1e-4, 1e-3


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def rotation(src, dst):
    a, b = src.mean(0), dst.mean(0)
    u, _s, vt = np.linalg.svd((src - a).T @ (dst - b))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T, a, b


def main():
    sys.path.insert(0, os.path.join(TREE, 'tools', 'rl0'))
    import rl0_lib as RL
    M = RL.FaceModel(TREE, START, {})
    fa = M.fa
    lf = fa.face_of(M.pref)
    W0, t0, B, model = fa.library_weights(lf), lf.t_place, fa.ws.B, fa.model
    n = B.shape[1]

    def rest(z):
        return model.rest(W0 + (B @ z).reshape(W0.shape)) + model.Dtr @ t0

    r0 = rest(np.zeros(n))
    assert np.abs(r0 - M.built({})).max() == 0.0, 'the start head differs from the face model'
    J = np.empty((r0.size, n))
    for k in range(n):
        e = np.zeros(n)
        e[k] = STEP
        J[:, k] = ((rest(e) - rest(-e)) / (2 * STEP)).ravel()
    sets, _rid, _names = M.point_sets()
    w = np.ones(len(r0))
    w[sets['seen']] = SEEN_WEIGHT
    sw = np.repeat(np.sqrt(w), 3)
    JW = J * sw[:, None]
    Ai = np.linalg.inv(JW.T @ JW + RIDGE * np.eye(n))
    F = dict(np.load(FITM))
    K = int(F['K'])
    P = np.load(PCA)
    pm = P['mean'].astype(np.float64)
    U = P['U'][:K].astype(np.float64) * P['sigma'][:K, None, None]
    R, a, b = rotation(pm, r0)
    pmA = (pm - a) @ R.T + b
    z0 = Ai @ (JW.T @ ((pmA - r0).ravel() * sw))
    UR = (U @ R.T).reshape(K, -1)
    Zm = (Ai @ (JW.T @ (UR.T * sw[:, None]))).T
    F.update(shape_z0=z0, shape_Zm=Zm, shape_ridge=np.float64(RIDGE), shape_seen_weight=np.float64(SEEN_WEIGHT),
             shape_n=np.int64(n), shape_start_sha256=np.str_(M.start_sha256), shape_fit_model_v1_sha256=np.str_(sha(FITM)),
             shape_pca_sha256=np.str_(sha(PCA)))
    np.savez(OUT, **F)
    print('shape map', OUT, 'K', K, 'n', n, '|z0|max', round(float(np.abs(z0).max()), 3), '|Zm|max',
          round(float(np.abs(Zm).max()), 3), 'sha256', sha(OUT)[:16])


if __name__ == '__main__':
    import numpy as np
    main()
