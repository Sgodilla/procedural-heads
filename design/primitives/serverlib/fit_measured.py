"""Reference implementation of face.fit_measured and of compare_shape's estimates (SPEC v3 D4, D6).

Review items: training review 1 problem 1 (the shape path), graphics review 1 problems 3 and 7 (floors, iris
measures). Server-side code: the agent never sees weights; it sees and sends the 13 feature targets and their SEs.

compare_shape (server side), for each observed feature f; two forms (v3, coordinator ruling on training review 2):
  absolute, for SYNTHETIC references whose light record is known (per-light calibration of that light):
    y_f  = (m_ref - intercept_f,light) / slope_f,light            k = K_ABS = 1.0 (E9R: k_abs 0.60-1.26)
  pair, for references whose light is unknown (photos):
    y_f  = f_current + (m_ref - m_render) / slope_f              k = K_PAIR = 1.45 (E9R: k_pair 0.85-1.79, median 1.45)
  se_f = sqrt((k * single_image_sd_f)^2 + (mdc_all_f / 2)^2)      persistent identity bias + per-shot noise
  Training review 2 on E16r: abs with k = 1 brings the median face 16.6 % below the start (10.7-22.1), 15 % of
  targets worse; pair with k = 1 only 11.9 %, 24 % worse.
  f_current is exact (the server knows the face each render was made at: images carry their document version), so
  y does not depend on the current face: it stays valid after later edits (no stale-state hole, training T1).
  With the calibration conditions matched (studio refs), y = (m_ref - intercept_f) / slope_f is the same estimate
  with one residual instead of two (v2_checks/e16r.json: 'abs' vs 'pair').

face.fit_measured(targets, se) sets the face to the Gaussian posterior mean in E2's 405-d weight space:
    prior     N(mu, S): mu = the start face (face.start_from), S = the pool covariance of all pool faces (shrinkage 0.05)
    model     y = h(z) + e, e ~ N(0, diag(se^2)), h = the 13 observation functions, Jacobian J fixed at the pool mean
    solve     3 Gauss-Newton steps z <- mu + S J' (J S J' + R)^-1 (y - h(z) - J (mu - z))      (E2 V3 with noise)
  Deterministic within one build: float64, fixed Jacobian, fixed iteration count, one BLAS thread; replay in the same
  process and build gives identical bytes (hash). ACROSS machines or BLAS kernels it does not (SPEC v3 G1): the weights
  differ by up to about 1e-9 (v3_checks/basis_xkernel), so X1 compares W within 1e-9 and rest-mesh vertices within
  1e-6 mm, never a hash. The weight-space basis is the frozen one (frozen/e2_zero_sum_basis_28.npy, loaded and
  sha256-checked by e2lib.zero_sum_basis); a basis rebuilt by SVD at run time rotates with the kernel and breaks the
  stored Jacobian (4.3-4.9 mm self-check residual, graphics review 2). v2 rounded z to 1e-9 "for other CPUs": that
  cannot give equality and only adds 1e-9 steps, so v3 drops it.
  Replay: the fit is recomputed from the literal targets and SEs in the character file (D4: recompute, then compare
  with the recorded weights within the tolerance; a miss is a replay error).

Measured (v2_checks/e16r.json): see SPEC v3 D4. This module is the reference the scene server ports; it uses E2's
model (design/primitives/e2_face) read-only.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRIM = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(PRIM, 'e2_face')]
import e2lib as E  # noqa: E402
from e2_inverse import Fitter  # noqa: E402
sys.path.insert(0, HERE)
import basis_guard  # noqa: E402  (v3.1 S67: every reader of the frozen basis checks it)

E9_SUMMARY = os.environ.get('CHARGEN_E9_SUMMARY') or '/data/chargen_data/primitives_2026-11-11/e9_observe/e9_summary.json'
FRONT_MEASURES = os.path.join(PRIM, 'v2_checks', 'front_measures.json')
NAMED = ['jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width', 'eye_height',
         'upper_lip_height', 'lower_lip_height', 'brow_height']                        # E9 q3c r2 >= 0.5
IRIS = ['iris_spacing', 'iris_drop_nasion', 'iris_rise_menton']                        # v2_checks r2 0.72-0.85
OBSERVED = NAMED + IRIS
K_ABS, K_PAIR = 1.0, 1.45   # E9R k (derived by training review 2 from E9R's arrays); SPEC v3 D6
K_BIAS = K_PAIR               # v2 name, kept for callers


def calibration():
    """Per observed feature: slope, intercept, r2, single-image sd (mm), per-shot noise sd (mm, mdc_all / 2)."""
    q = json.load(open(E9_SUMMARY))['q3c_named_measures']
    fm = json.load(open(FRONT_MEASURES))['iris']
    out = {}
    for f in NAMED:
        out[f] = {k: q[f][k] for k in ('slope', 'intercept', 'r2', 'single_image_sd_mm')}
        out[f]['shot_sd_mm'] = q[f]['mdc_mm_all'] / 2
    for f in IRIS:
        out[f] = {k: fm[f][k] for k in ('slope', 'intercept', 'r2', 'single_image_sd_mm')}
        out[f]['shot_sd_mm'] = fm[f]['mdc_mm_all'] / 2
    return out


class FaceFit:
    def __init__(self):
        basis_guard.check(need_numpy=True)    # v3.1 S67: refuse a changed frozen basis before anything is built on it
        if os.path.realpath(E.FROZEN_BASIS) != os.path.realpath(basis_guard.FROZEN_NPY):
            raise basis_guard.BasisMismatch('e2lib reads another basis file than the guarded one')
        self.Fi = Fi = Fitter()
        lmk = {k: int(v) for k, v in json.load(open(os.path.join(E.OUT, 'representation.json')))['landmarks'].items()}
        a, b = np.arange(E.OFFS[3], E.OFFS[4]), np.arange(E.OFFS[4], E.OFFS[5])
        if Fi.Vm[a, 0].mean() < Fi.Vm[b, 0].mean():
            a, b = b, a
        self._sub, self._na, self._nb = np.r_[a, b, lmk['nasion'], lmk['menton']], len(a), len(b)
        self._kn = [E.FNAMES.index(f) for f in NAMED]
        self.J = np.vstack([Fi.J[self._kn], E.jacobian(self._iris, Fi.Wm, Fi.WS.B, h=1e-3)])
        self.cal = calibration()
        Z = (Fi.W - Fi.Wm[None]).reshape(len(Fi.W), -1) @ Fi.WS.B     # one pooled prior over every pool face
        S = np.cov(Z.T)
        self.S_prior = 0.95 * S + 0.05 * np.mean(np.diag(S)) * np.eye(len(S))

    def _iris(self, W):
        P = self.Fi.M.rest_sub(W, self._sub) * 10.0
        A, B = P[:self._na], P[self._na:self._na + self._nb]
        ca, cb = A.mean(0), B.mean(0)
        yc = 0.5 * (ca[1] + cb[1])
        return np.array([ca[0] - cb[0], P[-2, 1] - yc, yc - P[-1, 1]])

    def observe(self, W):
        """The 13 observed features of a face (mm), OBSERVED order."""
        return np.r_[self.Fi.feats(W)[self._kn], self._iris(W)]

    def estimate(self, f_current, m_ref, m_render=None, form='pair', k=None, light_cal=None):
        """compare_shape: target estimates and SEs (dicts keyed by feature). form 'abs' (a synthetic reference with a
        known light): y = (m_ref - intercept) / slope with that light's calibration light_cal {feature: {slope,
        intercept}} (default: the studio calibration); form 'pair' (light unknown): y = f_current + (m_ref - m_render)
        / slope."""
        if form not in ('abs', 'pair'):
            raise ValueError(form)
        k = (K_ABS if form == 'abs' else K_PAIR) if k is None else k
        y, se = {}, {}
        for f in OBSERVED:
            c = self.cal[f]
            if form == 'abs':
                lc = (light_cal or {}).get(f, c)
                y[f] = (m_ref[f] - lc['intercept']) / lc['slope']
            else:
                y[f] = f_current[f] + (m_ref[f] - m_render[f]) / c['slope']
            se[f] = float(np.hypot(k * c['single_image_sd_mm'], c['shot_sd_mm']))
        return y, se

    def fit(self, W_start, targets, se, iters=3):
        """face.fit_measured: posterior-mean weights given absolute targets and SEs (any subset of OBSERVED)."""
        use = [i for i, f in enumerate(OBSERVED) if f in targets]
        J = self.J[use]
        y = np.array([targets[OBSERVED[i]] for i in use])
        R = np.diag([se[OBSERVED[i]] ** 2 for i in use])
        S = self.S_prior
        mu = self.Fi.z_of(W_start)
        z = mu.copy()
        G = J @ S @ J.T + R
        for _ in range(iters):
            r = y - self.observe(self.Fi.W_of(z))[use] - J @ (mu - z)
            z = mu + S @ J.T @ np.linalg.solve(G, r)
        return self.Fi.W_of(z)


if __name__ == '__main__':                     # self-check: a pool face fitted from its own exact features
    ff = FaceFit()
    Fi = ff.Fi
    ti = 7
    Wt = Fi.W[ti]
    Ws = Fi.W[[k for k in range(len(Fi.W)) if k != ti]].mean(0)
    y = dict(zip(OBSERVED, ff.observe(Wt)))
    W1 = ff.fit(Ws, y, {f: 0.01 for f in OBSERVED})
    W2 = ff.fit(Ws, y, {f: 0.01 for f in OBSERVED})
    print('residual max (mm)', float(np.abs(ff.observe(W1) - ff.observe(Wt)).max()), '| repeat identical',
          bool(np.array_equal(W1, W2)))
