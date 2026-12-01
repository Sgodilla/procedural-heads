"""face.fit_measured on a placed face: the fit with its placement T_place FIXED and IN the observation (the placed-edits
design, ruling Q3 of 13 Nov 2026). chargen scene_server, WP1. numpy; serverlib/fit_measured.FaceFit is used as it is.

Why. A placed face's rest is Model.rest(W) + Dtr @ T_place. FaceFit's observation h(z) reads the 13 features off
Model.rest(W(z)) alone, so on a placed face it predicts the features of another face (the rehearsal: up to 0.87 mm at
the v2.1 starts, iris_rise_menton / iris_drop_nasion / brow_height) and the fit chases a residual that is not in the
face. PlacedFit observes Model.rest_sub(W, landmarks) + Dtr[landmarks] @ T, with FaceFit's STORED pool-mean Jacobian
J, 3 Gauss-Newton steps, float64, mu = the start's W, and S = the pooled z covariance of the 1,199 v2.1 faces
(facelib's pinned FitPrior, fit_prior_v21.py; review NOTE-5), shrunk as FaceFit shrinks its own (0.95 S + 0.05
mean(diag S) I). T is never refitted: it is the region placement (anchors), not identity evidence (the design
rehearsal's joint W + T fit had a lower feature residual but a worse face error on 120 v2.1 faces). With
t_place=None, fit() IS FaceFit.fit (the same bytes, the v1 prior: v1 starts and the registered states).
"""
import numpy as np

from fit_measured import FaceFit

N_PATCHES = 22
ANCHOR_PATCH = 19


class PlacedFitError(ValueError):
    pass


class PlacedFit(FaceFit):
    def __init__(self, prior=None):
        """prior: facelib.FitPrior (the raw pooled covariance and the shrink rule) for the placed fit; None: a placed
        fit is refused."""
        super().__init__()
        M = self.Fi.M
        self._T = None
        self.prior = prior
        self.S_placed = None
        if prior is not None:
            k, dm = float(prior.shrink['keep']), float(prior.shrink['diag_mean'])
            S = prior.raw
            if S.shape != self.S_prior.shape:
                raise PlacedFitError(f'the fit prior\'s covariance is {S.shape}, not {self.S_prior.shape}')
            self.S_placed = k * S + dm * np.mean(np.diag(S)) * np.eye(len(S))
        self._D_fe = np.asarray(M.Dtr, np.float64)[self.Fi.Fe.vidx]       # [n landmarks, 22]
        self._D_sub = np.asarray(M.Dtr, np.float64)[self._sub]             # the iris / nasion / menton subset

    def observe(self, W):
        """The 13 observed features (mm, OBSERVED order) of the face W with the fixed placement (if any)."""
        T = self._T
        if T is None:
            return super().observe(W)
        M = self.Fi.M
        f = self.Fi.Fe.from_points(M.rest_sub(W, self.Fi.Fe.vidx) + self._D_fe @ T)[self._kn]
        P = (M.rest_sub(W, self._sub) + self._D_sub @ T) * 10.0
        A, B = P[:self._na], P[self._na:self._na + self._nb]
        ca, cb = A.mean(0), B.mean(0)
        yc = 0.5 * (ca[1] + cb[1])
        return np.r_[f, np.array([ca[0] - cb[0], P[-2, 1] - yc, yc - P[-1, 1]])]

    def observe_placed(self, W, t_place):
        """observe(W) with the placement t_place (None: FaceFit's observation)."""
        if t_place is None:
            return super().observe(W)
        T = self._placement(t_place)
        self._T = T
        try:
            return self.observe(W)
        finally:
            self._T = None

    def _placement(self, t_place):
        T = np.array(t_place, np.float64)
        if T.shape != (N_PATCHES, 3) or not np.isfinite(T).all() or T[ANCHOR_PATCH].any():
            raise PlacedFitError('a placement is [22, 3] finite numbers with the anchor patch 19 at zero')
        if self._T is not None:
            raise PlacedFitError('PlacedFit is not re-entrant')
        return T

    def fit(self, W_start, targets, se, iters=3, t_place=None):
        """FaceFit.fit; with t_place [22, 3] (state cm), its observation includes Dtr @ t_place (fixed) and its prior is
        the pinned placed prior."""
        if t_place is None:
            return super().fit(W_start, targets, se, iters=iters)
        if self.S_placed is None:
            raise PlacedFitError('a placed fit needs the pinned fit prior')
        self._T = self._placement(t_place)
        v1 = self.S_prior
        self.S_prior = self.S_placed                # FaceFit.fit reads self.S_prior
        try:
            return super().fit(W_start, targets, se, iters=iters)
        finally:
            self.S_prior = v1
            self._T = None
