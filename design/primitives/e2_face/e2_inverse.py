"""E2 part 3: can the primitives fit a face? chargen design/primitives, 2026-11-11. numpy, CPU.

  nice -n 19 <venv python> -I e2_inverse.py      -> <OUT>/inverse.json

Targets: 30 L2 faces with k > 400 (held out of the presets-model fit) and not among the pilot's 200 faces, drawn with
a fixed seed. What the agent is given: the target's 23 controlled feature values, measured on the
target's rest mesh. Never its weights or its mesh (except in the oracle row).
Error: per-vertex distance (mm) from the fitted face's rest mesh to the target's true rest mesh (presets model; it
equals the editor read-out to 0.0002 mm p95 on the head), over the face region (blend_compare.regions: eyes/lids,
brows/forehead, nose, cheeks, mouth/lips, jaw/chin) and over the whole head mesh (24,049 vertices).

Start: 'pool_mean' (mean weights of the 1,200 L2 faces).
Variants:
  V1 controls        feature controls only (the fixed directions of e2_features.py): each pass moves every feature
                     whose residual is over 0.05 mm by its residual; one control call per moved feature; up to 8 passes
  V2 mix+controls    patch-mix primitives first: per group (two sweeps), set the group to one of the 28 free presets,
                     or blend it 50/50 with one, or keep it, whichever lowers the feature error (residuals in
                     pool sd units); one call per change. Then V1 from there
  V3 weights(MAP)    direct weight edits, features only: the weights the pool's own statistics expect given the
                     features (min Mahalanobis distance under the pool's full covariance (the target left out), with shrinkage, s.t. the
                     23 features match; Gauss-Newton). Calls = groups changed
  V5 dense points    as V3 but given 3D positions of 100 fixed face vertices (farthest-point sample) instead of the 23
                     features: how much a richer observation buys
  V4 oracle          direct weight edits fitted to the target's own face-region vertices (least squares): what the
                     action space can reach at all
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2lib as E  # noqa: E402

N_TARGETS = 30
TOL_MM = 0.05
MAX_PASSES = 8
SHRINK = 0.05
N_DENSE = 100


def pilot_ids():
    f = '/data/chargen_data/metahuman/pilot_2026-11-11/in/faces.txt'
    return {x.split()[0] for x in open(f) if x.strip()}


def fps(P, n, seed=0):
    """Farthest-point sample of n rows of P."""
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(P)))]
    d = np.linalg.norm(P - P[idx[0]], axis=1)
    for _ in range(n - 1):
        j = int(np.argmax(d))
        idx.append(j)
        d = np.minimum(d, np.linalg.norm(P - P[j], axis=1))
    return np.array(idx)


def errors(V, Vt, regions):
    e = np.linalg.norm(V[:E.NHEAD] - Vt[:E.NHEAD], axis=1) * 10.0
    out = {'face': E.err_stats(e[regions['face']]), 'head': E.err_stats(e)}
    out['regions_p95'] = {r: round(float(np.percentile(e[m], 95)), 3) for r, m in regions.items() if r != 'face'}
    out['regions_mean'] = {r: round(float(e[m].mean()), 3) for r, m in regions.items() if r != 'face'}
    return out, e


class Fitter:
    def __init__(self):
        t0 = time.time()
        self.M = E.Model()
        z = E.load_pool_cache()
        self.ids, self.W, self.F, self.Wm = list(z['ids']), z['W'], z['F'], z['Wmean']
        c = np.load(os.path.join(E.OUT, 'controls.npz'))
        self.D, self.J, self.ctrl = c['D'], c['J'], list(c['ctrl'])
        self.WS = E.WeightSpace(self.M)
        self.Vm = self.M.rest(self.Wm)
        self.topo = E.topology()
        self.lmk = E.resolve_landmarks(self.Vm, self.topo)
        self.Fe = E.Features(self.lmk)
        self.regions, _ = E.head_regions(self.Vm)
        self.sd = self.F.std(0)
        self.pool = [int(j) for j in self.M.free]                    # one pool: the 28 free presets
        # dense observation points: farthest-point sample of the face region of the mean face
        face_v = np.where(self.regions['face'])[0]
        self.dense = face_v[fps(self.Vm[face_v], N_DENSE)]
        print(f'setup {time.time() - t0:.1f} s', flush=True)

    def feats(self, Wg):
        return self.Fe.of_weights(self.M, Wg)

    def z_of(self, Wg):
        return (Wg - self.Wm).ravel() @ self.WS.B

    def W_of(self, z):
        return self.WS.apply(self.Wm, z)

    # ---- V1
    def controls(self, Wg, ft, max_passes=MAX_PASSES):
        calls, passes = 0, 0
        for passes in range(1, max_passes + 1):
            r = ft - self.feats(Wg)
            rc = r[self.ctrl]
            if np.abs(rc).max() < TOL_MM:
                passes -= 1
                break
            mv = [k for k in self.ctrl if abs(r[k]) >= TOL_MM]
            dz = self.D[:, mv] @ r[mv]
            Wg = self.W_of(self.z_of(Wg) + dz)
            calls += len(mv)
        r = ft - self.feats(Wg)
        return Wg, calls, passes, float(np.abs(r[self.ctrl]).max())

    # ---- V2
    def ferr(self, Wg, ft):
        r = (self.feats(Wg) - ft)[self.ctrl] / self.sd[self.ctrl]
        return float(r @ r)

    def patch_mix(self, Wg, ft, sweeps=2):
        calls = 0
        pool = self.pool
        best = self.ferr(Wg, ft)
        for _ in range(sweeps):
            changed = False
            for g in range(E.NG):
                cand = None
                for j in pool:
                    for share in (1.0, 0.5):
                        W2 = Wg.copy()
                        one = np.zeros(self.M.J)
                        one[j] = 1.0
                        W2[g] = (1 - share) * Wg[g] + share * one
                        e = self.ferr(W2, ft)
                        if e < best - 1e-9 and (cand is None or e < cand[0]):
                            cand = (e, W2)
                if cand is not None:
                    best, Wg = cand
                    calls += 1
                    changed = True
            if not changed:
                break
        return Wg, calls

    # ---- V3 / V5
    def prior(self, exclude):
        rows = [i for i in range(len(self.ids)) if self.ids[i] != exclude]
        Z = (self.W[rows] - self.Wm[None]).reshape(len(rows), -1) @ self.WS.B
        mu = Z.mean(0)
        S = np.cov(Z.T)
        S = (1 - SHRINK) * S + SHRINK * np.mean(np.diag(S)) * np.eye(len(S))
        return mu, S

    def map_fit(self, mu, S, obs_fun, obs_t, Jo, iters=6):
        """min (z - mu)' S^-1 (z - mu) s.t. obs(z) = obs_t (Gauss-Newton with the fixed Jacobian Jo)."""
        z = mu.copy()
        G = Jo @ S @ Jo.T
        Gi = np.linalg.pinv(G, rcond=1e-10)
        for _ in range(iters):
            r = obs_t - obs_fun(z) - Jo @ (mu - z)
            z = mu + S @ Jo.T @ (Gi @ r)
        return z

    def dense_obs(self, Wg):
        return self.M.rest_sub(Wg, self.dense).ravel() * 10.0           # mm


def main():
    t0 = time.time()
    Fi = Fitter()
    M, WS = Fi.M, Fi.WS
    pilot = pilot_ids()
    elig = [i for i, fid in enumerate(Fi.ids) if int(fid.split('_')[1]) > 400 and fid not in pilot]
    rng = np.random.default_rng(20261111)
    tg = sorted(rng.choice(elig, N_TARGETS, replace=False).tolist())
    print('eligible', len(elig), 'targets', [Fi.ids[i] for i in tg][:5], '...', flush=True)
    # Jacobians for V3 (features) and V5 (dense points), at the pool mean (the map is linear to about 1 %)
    Jf = Fi.J[Fi.ctrl]
    Jd = E.jacobian(Fi.dense_obs, Fi.Wm, WS.B, h=1e-3)
    # oracle: face-region vertices
    face_v = np.where(Fi.regions['face'])[0]
    t1 = time.time()
    Jv = E.jacobian(lambda Wg: M.rest_sub(Wg, face_v).ravel() * 10.0, Fi.Wm, WS.B, h=1e-3)
    Pv = np.linalg.pinv(Jv, rcond=1e-8)
    print(f'jacobians: dense {Jd.shape}, oracle {Jv.shape} {time.time() - t1:.1f} s', flush=True)
    rows = []
    timing = {'V1': [], 'V2': [], 'V3': [], 'V5': [], 'V4': []}
    for n, ti in enumerate(tg):
        fid = Fi.ids[ti]
        Wt = Fi.W[ti]
        Vt = M.rest(Wt)
        ft = Fi.feats(Wt)
        res = {'id': fid}
        for sname, W0 in (('pool_mean', Fi.Wm),):
            V0 = M.rest(W0)
            er, _ = errors(V0, Vt, Fi.regions)
            f0 = Fi.feats(W0)
            res[f'start_{sname}'] = {'error': er, 'feature_residual_max_mm': round(float(np.abs((ft - f0)[Fi.ctrl]).max()), 3),
                                     'feature_residual_rms_mm': round(float(np.sqrt(np.mean((ft - f0)[Fi.ctrl] ** 2))), 3)}
        # V1 from the start
        for sname, W0 in (('pool_mean', Fi.Wm),):
            a = time.time()
            W1, calls, passes, rmax = Fi.controls(W0.copy(), ft)
            timing['V1'].append(time.time() - a)
            er, _ = errors(M.rest(W1), Vt, Fi.regions)
            res[f'V1_controls_from_{sname}'] = {'error': er, 'control_calls': calls, 'passes': passes, 'feature_residual_max_mm': round(rmax, 4),
                                               'weights_min_max': [round(float(W1.min()), 3), round(float(W1.max()), 3)]}
        # V2
        a = time.time()
        W2a, mix_calls = Fi.patch_mix(Fi.Wm.copy(), ft)
        er_a, _ = errors(M.rest(W2a), Vt, Fi.regions)
        W2, calls, passes, rmax = Fi.controls(W2a.copy(), ft)
        timing['V2'].append(time.time() - a)
        er, _ = errors(M.rest(W2), Vt, Fi.regions)
        res['V2_mix_then_controls'] = {'error': er, 'error_after_mix_only': er_a, 'mix_calls': mix_calls, 'control_calls': calls, 'passes': passes,
                                       'feature_residual_max_mm': round(rmax, 4), 'weights_min_max': [round(float(W2.min()), 3), round(float(W2.max()), 3)]}
        # V3 MAP from features
        a = time.time()
        mu, S = Fi.prior(fid)
        z3 = Fi.map_fit(mu, S, lambda z: Fi.feats(Fi.W_of(z))[Fi.ctrl], ft[Fi.ctrl], Jf)
        W3 = Fi.W_of(z3)
        timing['V3'].append(time.time() - a)
        er, _ = errors(M.rest(W3), Vt, Fi.regions)
        f3 = Fi.feats(W3)
        res['V3_weights_map_features'] = {'error': er, 'groups_changed': int(sum(np.abs(W3[g] - Fi.Wm[g]).max() > 1e-6 for g in range(E.NG))),
                                          'feature_residual_max_mm': round(float(np.abs((ft - f3)[Fi.ctrl]).max()), 4),
                                          'weights_min_max': [round(float(W3.min()), 3), round(float(W3.max()), 3)]}
        # the prior mean alone (no features): what the pool statistics give
        er, _ = errors(M.rest(Fi.W_of(mu)), Vt, Fi.regions)
        res['prior_mean_no_features'] = {'error': er}
        # V5 MAP from dense points
        a = time.time()
        z5 = Fi.map_fit(mu, S, lambda z: Fi.dense_obs(Fi.W_of(z)), Fi.dense_obs(Wt), Jd)
        W5 = Fi.W_of(z5)
        timing['V5'].append(time.time() - a)
        er, _ = errors(M.rest(W5), Vt, Fi.regions)
        res['V5_weights_map_dense100'] = {'error': er, 'weights_min_max': [round(float(W5.min()), 3), round(float(W5.max()), 3)]}
        # V4 oracle: least squares on the face-region vertices
        a = time.time()
        zt_obs = M.rest_sub(Wt, face_v).ravel() * 10.0
        z4 = Fi.z_of(Fi.Wm)
        for _ in range(3):
            r = zt_obs - M.rest_sub(Fi.W_of(z4), face_v).ravel() * 10.0
            z4 = z4 + Pv @ r
        W4 = Fi.W_of(z4)
        timing['V4'].append(time.time() - a)
        er, _ = errors(M.rest(W4), Vt, Fi.regions)
        res['V4_oracle_vertices'] = {'error': er, 'weights_err_max': round(float(np.abs(W4 - Wt).max()), 4)}
        rows.append(res)
        print(f"{n + 1:2d} {fid} start face p95 {res['start_pool_mean']['error']['face']['p95']:.2f} | V1 {res['V1_controls_from_pool_mean']['error']['face']['p95']:.2f} "
              f"({res['V1_controls_from_pool_mean']['control_calls']} calls) | V2 {res['V2_mix_then_controls']['error']['face']['p95']:.2f} (mix {mix_calls}) | "
              f"V3 {res['V3_weights_map_features']['error']['face']['p95']:.2f} | V5 {res['V5_weights_map_dense100']['error']['face']['p95']:.2f} | "
              f"V4 {res['V4_oracle_vertices']['error']['face']['p95']:.3f}  [{time.time() - t0:.0f} s]", flush=True)
    # aggregate
    keys = ['start_pool_mean', 'prior_mean_no_features', 'V1_controls_from_pool_mean',
            'V2_mix_then_controls', 'V3_weights_map_features', 'V5_weights_map_dense100', 'V4_oracle_vertices']
    agg = {}
    for k in keys:
        a = {}
        for part in ('face', 'head'):
            for s in ('p50', 'p95', 'max'):
                v = np.array([r[k]['error'][part][s] for r in rows])
                a[f'{part}_{s}_median_over_targets'] = round(float(np.median(v)), 3)
                a[f'{part}_{s}_worst_target'] = round(float(v.max()), 3)
        a['regions_p95_median'] = {rg: round(float(np.median([r[k]['error']['regions_p95'][rg] for r in rows])), 3) for rg in rows[0][k]['error']['regions_p95']}
        for extra in ('control_calls', 'mix_calls', 'passes', 'groups_changed'):
            if extra in rows[0][k]:
                v = np.array([r[k][extra] for r in rows])
                a[f'{extra}_median_max'] = [float(np.median(v)), int(v.max())]
        if 'feature_residual_max_mm' in rows[0][k]:
            a['feature_residual_max_mm_worst'] = round(float(max(r[k]['feature_residual_max_mm'] for r in rows)), 4)
        agg[k] = a
    rep = {'what': 'E2 part 3: inverse test', 'targets': [Fi.ids[i] for i in tg], 'eligible_faces': len(elig),
           'rule': 'L2 faces with k > 400 (held out of the presets-model fit), not among the pilot 200; seed 20261111',
           'observations': {'features': f'{len(Fi.ctrl)} controlled features (face_length derived)', 'dense': f'{N_DENSE} face vertices (3D, mm)'},
           'tolerance_mm': TOL_MM, 'shrinkage': SHRINK, 'dense_vertices': Fi.dense.tolist(),
           'aggregate': agg, 'per_target': rows,
           'seconds_per_target': {k: round(float(np.mean(v)), 3) for k, v in timing.items()}, 'seconds': round(time.time() - t0, 1)}
    E.jdump(rep, os.path.join(E.OUT, 'inverse.json'))
    print('@@E2_INVERSE@@', f'{time.time() - t0:.1f} s', flush=True)
    for k in keys:
        a = agg[k]
        print(f"{k:30s} face p50/p95/max {a['face_p50_median_over_targets']:.2f}/{a['face_p95_median_over_targets']:.2f}/{a['face_max_median_over_targets']:.2f} "
              f"head {a['head_p50_median_over_targets']:.2f}/{a['head_p95_median_over_targets']:.2f}/{a['head_max_median_over_targets']:.2f} | regions p95 {a['regions_p95_median']}")


if __name__ == '__main__':
    main()
