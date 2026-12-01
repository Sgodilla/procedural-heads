"""Statistical shape model (PCA) of the MetaHuman library's real rest meshes (identities/rest/*.f32: PR, L0-L4).
Writes OUT/pca.npz: mean [33845,3] cm, U [K, 33845, 3] (unit-norm directions), sigma [K] (cm, per-face std), ids.
A face = mean + sum_k z_k * sigma_k * U_k with z ~ N(0, 1): the prior keeps fits inside the library's distribution.
"""
import os
import sys
import numpy as np

LIB = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib/identities/rest'
OUT = '/data/chargen_data/agent_tmp/studio/likeness/model'
K = int(sys.argv[1]) if len(sys.argv) > 1 else 300


def main():
    names = sorted(f for f in os.listdir(LIB) if f.endswith('.f32') and f[:2] in ('PR', 'L0', 'L1', 'L2', 'L3', 'L4'))
    X = np.stack([np.fromfile(os.path.join(LIB, f), '<f4') for f in names]).astype(np.float64)
    assert X.shape[1] == 33845 * 3, X.shape
    mu = X.mean(0)
    Xc = X - mu
    G = Xc @ Xc.T
    ev, V = np.linalg.eigh(G)
    order = np.argsort(ev)[::-1][:K]
    ev, V = ev[order], V[:, order]
    U = (Xc.T @ V) / np.sqrt(np.maximum(ev, 1e-12))      # [D, K] orthonormal
    sigma = np.sqrt(ev / (len(X) - 1))
    expl = np.cumsum(ev) / np.trace(G)
    print('faces', len(X), 'sigma[:10] cm', sigma[:10].round(3), 'explained @10/50/100/200', expl[[9, 49, 99, 199]].round(4))
    np.savez(os.path.join(OUT, 'pca.npz'), mean=mu.reshape(-1, 3).astype(np.float32),
             U=U.T.reshape(K, -1, 3).astype(np.float32), sigma=sigma.astype(np.float32),
             ids=np.array([n[:-4] for n in names]), explained=expl.astype(np.float32))


if __name__ == '__main__':
    main()
