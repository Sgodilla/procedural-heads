"""B of the fitter round: can face.set_shape express library heads that were NOT used to build the shape
PCA? Laptop, numpy, one BLAS thread, no Blender. MetaHuman-derived numbers: D: only.

identity_v21 holds 1,799 library heads; the fitter's PCA (studio/likeness pca.npz, its 'ids') was built from 1,115 of
them, so the other 684 (all level L2) are held out by construction. A seeded sample of N held-out heads (and, for
reference, N_IN heads the PCA saw) is expressed four ways, each built head rigidly aligned to the true head first:
  start    the start head (nothing done)
  pca      the PCA's own reconstruction with the fitter's K = 200 components (what a perfect face_fit could return)
  tool     those K coefficients through fit_model_v2's map to the 405 weights (rounded to 4 decimals) and built by the
           face model: Model.rest(W0 + B w) + Dtr T_place, the server's face.set_shape path
  direct   the head itself mapped to the 405 weights (no PCA; the map's least squares at the start head, rebuilt here as
           build_shape_map does): the reach of set_shape alone
Errors: mean per-vertex distance in mm (the model's cm x 10) on the visible-face ('seen') points and on all points.
The placed guards' verdict of every tool and direct head is counted.

    <python> -I -B leave_out.py TREE OUT.json [N] [N_IN]
"""
import json
import os
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
TREE, OUT = sys.argv[1:3]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 120
N_IN = int(sys.argv[4]) if len(sys.argv) > 4 else 40
START = '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev/pool/pool_mean_state.json'
PCA = '/data/chargen_data/agent_tmp/studio/likeness/model/pca.npz'
FITM = os.path.join(os.environ.get('CHARGEN_FITTER_DIR') or '/data/chargen_data/agent_tmp/fitter/model', 'fit_model_v2.npz')
SEEN_WEIGHT, RIDGE, STEP, SEED, MM = 4.0, 1e-4, 1e-3, 20261129, 10.0


def rotation(src, dst, w=None):
    w = np.ones(len(src)) if w is None else w
    a, b = (src * w[:, None]).sum(0) / w.sum(), (dst * w[:, None]).sum(0) / w.sum()
    u, _s, vt = np.linalg.svd(((src - a) * w[:, None]).T @ (dst - b))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T, a, b


def align(src, dst, w=None):
    R, a, b = rotation(src, dst, w)
    return (src - a) @ R.T + b


def main():
    sys.path.insert(0, os.path.join(TREE, 'tools', 'rl0'))
    sys.path.insert(0, os.path.join(TREE, 'scene_server'))
    sys.path.insert(0, TREE)
    import rl0_lib as RL
    import backend as B
    from scene_server.measure import photo_fit as PF
    M = RL.FaceModel(TREE, START, {})
    FM = PF.FitModel(FITM)
    K = FM.K
    fa = M.fa
    lf = fa.face_of(M.pref)
    W0, t0, Bw, model = fa.library_weights(lf), lf.t_place, fa.ws.B, fa.model
    n = Bw.shape[1]

    def rest_w(z):
        return model.rest(W0 + (Bw @ z).reshape(W0.shape)) + model.Dtr @ t0

    r0 = rest_w(np.zeros(n))
    seen = M.point_sets()[0]['seen']
    wv = np.ones(len(r0))
    wv[seen] = SEEN_WEIGHT
    t = time.time()
    J = np.empty((r0.size, n))
    for k in range(n):
        e = np.zeros(n)
        e[k] = STEP
        J[:, k] = ((rest_w(e) - rest_w(-e)) / (2 * STEP)).ravel()
    sw = np.repeat(np.sqrt(wv), 3)
    JW = J * sw[:, None]
    A = np.linalg.solve(JW.T @ JW + RIDGE * np.eye(n), JW.T * sw[None, :])    # weights = A @ (head - r0).ravel()
    del J, JW
    print('direct map built', round(time.time() - t, 1), 's', flush=True)

    P = np.load(PCA)
    pm = P['mean'].astype(np.float64)
    U = P['U'][:K].astype(np.float64).reshape(K, -1)
    sig = P['sigma'][:K].astype(np.float64)
    pca_ids = set(map(str, P['ids']))
    root = os.path.join(B.FL.library_root('identity_v21'), 'identities', 'rest')
    ids = sorted(f[:-4] for f in os.listdir(root) if f.endswith('.f32'))
    rng = np.random.default_rng(SEED)
    out_ids = list(rng.choice(sorted(i for i in ids if i not in pca_ids), N, replace=False))
    in_ids = list(rng.choice(sorted(i for i in ids if i in pca_ids), N_IN, replace=False))

    def err(h, x):
        d = np.linalg.norm(align(x, h, wv) - h, axis=1) * MM
        return round(float(d[seen].mean()), 4), round(float(d.mean()), 4)

    def guard(w):
        try:
            fa.evaluate(dict(M.R.fs_of(M.pref), shape=[float(v) for v in w]))
            return 'ok'
        except Exception as e:                                    # noqa: BLE001
            return str(e)[:160]

    rows = []
    for grp, sel in (('held_out', out_ids), ('in_pca', in_ids)):
        for fid in sel:
            h = np.fromfile(os.path.join(root, fid + '.f32'), '<f4').reshape(-1, 3).astype(np.float64)
            hp = align(h, pm)
            c = U @ (hp - pm).ravel()
            p = pm + (c @ U).reshape(-1, 3)
            w_tool = FM.weights(c / sig)
            w_dir = [round(float(v), 4) for v in A @ (align(h, r0, wv) - r0).ravel()]
            row = {'id': fid, 'group': grp, 'start': err(h, r0), 'pca': err(hp, p),
                   'tool': err(h, rest_w(np.asarray(w_tool))), 'direct': err(h, rest_w(np.asarray(w_dir))),
                   'tool_guard': guard(w_tool), 'direct_guard': guard(w_dir),
                   'tool_max_w': round(max(abs(v) for v in w_tool), 3), 'direct_max_w': round(max(abs(v) for v in w_dir), 3)}
            rows.append(row)
        print(grp, 'done', flush=True)
    summary = {}
    for grp in ('held_out', 'in_pca'):
        g = [r for r in rows if r['group'] == grp]
        s = {'heads': len(g)}
        for key in ('start', 'pca', 'tool', 'direct'):
            for j, part in enumerate(('seen', 'all')):
                v = sorted(r[key][j] for r in g)
                s[f'{key}_{part}_mm'] = {'median': v[len(v) // 2], 'p90': v[int(0.9 * len(v))], 'max': v[-1]}
        s['tool_guard_pass'] = sum(r['tool_guard'] == 'ok' for r in g)
        s['direct_guard_pass'] = sum(r['direct_guard'] == 'ok' for r in g)
        summary[grp] = s
    summary.update(K=K, library_heads=len(ids), pca_heads=len(pca_ids & set(ids)), seed=SEED)
    json.dump({'summary': summary, 'rows': rows}, open(OUT, 'w'))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    import numpy as np
    main()
