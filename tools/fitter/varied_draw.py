"""B of the fitter round: the varied-face draw. A synthetic person's identity is the R3a start head plus
face.set_shape(weights), with the shape drawn across the whole shape space instead of presets + 23 sliders. No
grouping of any kind: one pool of library heads (every level, ids only), one start head, no labels read or written.
Laptop, numpy, one BLAS thread, no Blender. Output (MetaHuman-derived numbers): D: only, never git.

Two kinds of draw, half each (seeded per person from SEED and the person's index):
  tail   PCA coefficients z (the fitter's K = 200, whitened by pca.npz's sigma) drawn from the library heads' own
         distribution of z (their mean and covariance, the heads projected onto the PCA: identity_v21 holds 684 heads
         the PCA was not built from, and its sigma is not their spread) with Student t tails (DF degrees of freedom,
         unit variance) instead of normal ones, times a spread s drawn uniformly in SPREAD
  mix    two library heads far apart (b drawn from the farthest FAR_SHARE of heads from a, by distance in z), mixed
         z = alpha z_a + (1 - alpha) z_b with alpha uniform in ALPHA (a little past either head), plus a small tail draw around zero (MIX_NOISE x)
z goes through fit_model_v2's map to set_shape's 405 weights (rounded to 4 decimals, as the server applies them).

Reject rules (code; a rejected draw is redrawn with the next sub-seed, up to MAX_TRIES):
  guards     the placed guards (FaceAuthority.evaluate: v1 nearest-preset check, G1 edge lengths, G2 predicted blink,
             G3 eye edges and flipped triangles)
  norm       |z| above the largest |z| of the library heads themselves (projected onto the same PCA)
  controls   any of the 23 face-control readings of the shape (the fitter's control map) outside the library heads'
             own range widened by CTRL_MARGIN of its span on each side
  vertex     any vertex more than VERT_MARGIN x the library's largest displacement from the start at that vertex

    <python> -I -B varied_draw.py TREE OUT.json N [SEED]
"""
import json
import os
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
TREE, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 20261129
START = '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev/pool/pool_mean_state.json'
PCA = '/data/chargen_data/agent_tmp/studio/likeness/model/pca.npz'
FITM = os.path.join(os.environ.get('CHARGEN_FITTER_DIR') or '/data/chargen_data/agent_tmp/fitter/model', 'fit_model_v2.npz')
DRAW_VERSION = 'varied_shape_v2'
# v2: v1's settings (spread 0.8-1.3, alpha 0.2-0.8, noise 0.3) gave heads LESS varied than the library's own
# (median 1.77 vs 2.17 mm from the start on the seen points, pairwise 2.51 vs 2.99 mm: the PCA, the map and the mixes
# all shrink); these match the library (2.22 / 3.09 mm on 100 people) with t tails, 68 % of draws kept
DF, SPREAD, FAR_SHARE, ALPHA, MIX_NOISE = 5.0, (1.1, 1.6), 0.25, (-0.15, 1.15), 0.5
CTRL_MARGIN, VERT_MARGIN, MAX_TRIES = 0.10, 1.15, 20
_SET = dict(kv.split('=') for kv in os.environ.get('VD_SET', '').split(',') if kv)   # tuning: spread=a:b,alpha=a:b,noise=x
if 'spread' in _SET:
    SPREAD = tuple(float(x) for x in _SET['spread'].split(':'))
if 'alpha' in _SET:
    ALPHA = tuple(float(x) for x in _SET['alpha'].split(':'))
if 'noise' in _SET:
    MIX_NOISE = float(_SET['noise'])
LEVELS = ('L0', 'L1', 'L2', 'L3')


def rotation(src, dst):
    a, b = src.mean(0), dst.mean(0)
    u, _s, vt = np.linalg.svd((src - a).T @ (dst - b))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T, a, b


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
    P = np.load(PCA)
    pm = P['mean'].astype(np.float64)
    U = P['U'][:K].astype(np.float64)
    sig = P['sigma'][:K].astype(np.float64)
    r0 = M.built({})

    # the library heads (every level of identity_v21, by id only) in the PCA's frame -> their z
    root = os.path.join(B.FL.library_root('identity_v21'), 'identities', 'rest')
    ids = sorted(f[:-4] for f in os.listdir(root) if f.endswith('.f32') and f[:2] in LEVELS)
    Uf = U.reshape(K, -1)
    Zlib = np.empty((len(ids), K))
    disp_max = np.zeros(len(r0))
    for i, fid in enumerate(ids):
        h = np.fromfile(os.path.join(root, fid + '.f32'), '<f4').reshape(-1, 3).astype(np.float64)
        R, a, b = rotation(h, pm)
        Zlib[i] = (Uf @ ((h - a) @ R.T + b - pm).ravel()) / sig
        R, a, b = rotation(h, r0)
        disp_max = np.maximum(disp_max, np.linalg.norm((h - a) @ R.T + b - r0, axis=1))
    norm_max = float(np.linalg.norm(Zlib, axis=1).max())
    C = np.array([[v for _k, v in sorted(FM.controls(z).items())] for z in Zlib])
    names = sorted(FM.controls(Zlib[0]).keys())
    span = C.max(0) - C.min(0)
    c_lo, c_hi = C.min(0) - CTRL_MARGIN * span, C.max(0) + CTRL_MARGIN * span
    sq = (Zlib ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * Zlib @ Zlib.T, 0.0))    # pairwise |z_a - z_b|
    print('library heads', len(ids), '|z| max', round(norm_max, 2), flush=True)

    mu = Zlib.mean(0)
    L = np.linalg.cholesky(np.cov(Zlib, rowvar=False) + 1e-9 * np.eye(K))   # the library's own spread of z

    def tail(rng, scale=1.0):
        s = rng.uniform(*SPREAD)
        return scale * s * (L @ (rng.standard_t(DF, K) / np.sqrt(DF / (DF - 2.0))))

    def draw(rng):
        if rng.random() < 0.5:
            return 'tail', mu + tail(rng), {}
        a = int(rng.integers(len(ids)))
        far = np.argsort(D[a])[-max(1, int(FAR_SHARE * len(ids))):]
        b = int(rng.choice(far))
        al = float(rng.uniform(*ALPHA))
        return 'mix', al * Zlib[a] + (1 - al) * Zlib[b] + tail(rng, MIX_NOISE), {'a': ids[a], 'b': ids[b],
                                                                                 'alpha': round(al, 3)}

    def reasons(z, w):
        out = []
        if np.linalg.norm(z) > norm_max:
            out.append('norm')
        c = np.array([v for _k, v in sorted(FM.controls(z).items())])
        bad = [names[j] for j in np.where((c < c_lo) | (c > c_hi))[0]]
        if bad:
            out.append('controls:' + ','.join(n[len('face.adjust_'):] for n in bad[:4]))
        x = M.built({}, shape=w)
        R, a, b = rotation(x, r0)
        d = np.linalg.norm((x - a) @ R.T + b - r0, axis=1)
        if (d > VERT_MARGIN * disp_max + 1e-6).any():
            out.append('vertex')
        try:
            M.fa.evaluate(dict(M.R.fs_of(M.pref), shape=[float(v) for v in w]))
        except Exception as e:                                    # noqa: BLE001
            out.append('guards:' + str(e)[:120])
        return out

    people, rejects, t0 = [], {}, time.time()
    for k in range(N):
        for t in range(MAX_TRIES):
            rng = np.random.default_rng([SEED, k, t])
            kind, z, src = draw(rng)
            w = FM.weights(z)
            why = reasons(z, w)
            for r in why:
                rejects[r.split(':')[0]] = rejects.get(r.split(':')[0], 0) + 1
            if not why:
                people.append({'person_id': f'vf{k:05d}', 'draw_version': DRAW_VERSION, 'seed': [SEED, k, t],
                               'kind': kind, 'source': src, 'z_norm': round(float(np.linalg.norm(z)), 3),
                               'z': [round(float(v), 5) for v in z], 'weights': w, 'tries': t + 1})
                break
        else:
            people.append({'person_id': f'vf{k:05d}', 'draw_version': DRAW_VERSION, 'failed': True})
        if k % 50 == 0:
            print(k, round(time.time() - t0, 1), 's', flush=True)
    tries = [p.get('tries', MAX_TRIES) for p in people]
    summary = {'draw_version': DRAW_VERSION, 'seed': SEED, 'people': N, 'failed': sum(p.get('failed', False)
                                                                                      for p in people),
               'draws': sum(tries), 'accepted_share': round(N / sum(tries), 3), 'rejects_by_rule': rejects,
               'kinds': {kk: sum(p.get('kind') == kk for p in people) for kk in ('tail', 'mix')},
               'library_heads': len(ids), 'library_z_norm_max': round(norm_max, 3),
               'z_norm_median': round(float(np.median([p['z_norm'] for p in people if 'z_norm' in p])), 3),
               'library_z_norm_median': round(float(np.median(np.linalg.norm(Zlib, axis=1))), 3),
               'settings': {'DF': DF, 'SPREAD': SPREAD, 'FAR_SHARE': FAR_SHARE, 'ALPHA': ALPHA,
                            'MIX_NOISE': MIX_NOISE, 'CTRL_MARGIN': CTRL_MARGIN, 'VERT_MARGIN': VERT_MARGIN}}
    json.dump({'summary': summary, 'people': people}, open(OUT, 'w'))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    import numpy as np
    main()
