"""The photo fitter: a label-free statistical head shape fitted to the landmark reader's points on one or
more photos, as a measure the model calls (measure.face_fit). Pure numpy (the measure service's interpreter); no
learned judge: the points are the frozen reader's (mp.py), the shape model a PCA of the MetaHuman library's rest heads.

The model (fit_model_v1.npz, tools/fitter/build_fit_model.py; MetaHuman-derived: D: or a box, never git):
  a head = mean + B z (z ~ N(0, 1), K components), posed by expression rows E e (e in [0, 1]) per photo.
  MediaPipe's 478 points sit on the head by fixed barycentric weights; the face outline (oval) points slide along the
  head's projected outline (for each outline point, the outermost candidate vertex in its direction from the face
  centre).
Per photo: a camera (rotation, translation, focal length with a prior), its own expression; the shape z is shared.
Solved by Gauss-Newton with a robust (Huber) loss, a N(0, 1) prior on z and a prior on the expression.

Corrections the caller can ask for (they are arguments of measure.face_fit, the model's tools):
  exclude     regions whose points are left out of the shape (e.g. 'mouth' on a smiling photo)
  rest        photos known to be at rest: their expression is held at zero (else each photo's expression is fitted
              and the shape is the neutral one under it)
  bias        per photo, the reader's own offset on our head: (points read on a render of the current head in the
              photo's view) - (the current head's points projected by the camera fitted to that render). Subtracted
              from the photo's points, so the fit compares like with like.

Output: z, per photo camera / expression / visibility / residuals by region, and the map onto the 23 face controls
(controls(): the least-squares edits of face.adjust_* from the start head that bring the sampled seen-face points
nearest the fitted head, each kept in its api range).
"""
import math
import os

import numpy as np

FLIP = np.diag([1.0, -1.0, -1.0])
SIGMA = 0.02            # landmark noise, share of the inter-ocular distance
HUBER = 3.0
EXPR_PRIOR = 10.0       # 0.5 * 2 * EXPR_PRIOR * e^2 per row
FOCAL_PRIOR = 4.0
CONTOUR_W = 1.0
VIS_MIN = 0.15
REGIONS = ('eyes', 'brows', 'nose', 'mouth', 'oval', 'cheeks')
REGION_W = {'eyes': 3.0, 'brows': 2.0, 'nose': 2.0, 'mouth': 2.0, 'oval': 1.0, 'cheeks': 1.0}
IRIS_L, IRIS_R = 468, 473


NOT_BUILT = ('{name}: not built. It is made from MetaHuman data, so it is not in this repository: run {tool} with your '
             'own MetaHuman access and put the file in $CHARGEN_FITTER_DIR (see docs/FITTER.md)')


def require_built(path, tool):
    """Refuse, with the tool that makes it, a fitter file that is not there (they are never shipped)."""
    if isinstance(path, str) and not os.path.exists(path):
        raise FileNotFoundError(NOT_BUILT.format(name=os.path.basename(path), tool=tool))


class FitModel:
    def __init__(self, path):
        require_built(path, 'tools/fitter/build_fit_model.py')
        """path: the model file, or a mapping with its keys (the unit tests' synthetic model)."""
        z = np.load(path, allow_pickle=False) if isinstance(path, str) else path
        self.path = path if isinstance(path, str) else None
        self.K = int(z['K'])
        g = lambda k: z[k].astype(np.float64)
        self.lm_mean, self.lm_B, self.lm_E = g('lm_mean'), g('lm_B'), g('lm_E')
        self.tri_mean, self.tri_B = g('lm_tri_mean'), g('lm_tri_B')
        self.region = z['lm_region'].astype(np.int64)
        self.tight = z['lm_tight'].astype(bool)
        self.oval = z['oval_idx'].astype(np.int64)
        self.cand_mean, self.cand_B, self.cand_E = g('cand_mean'), g('cand_B'), g('cand_E')
        self.expr_rows = [str(x) for x in z['expr_rows']]
        self.centre = g('head_centre')
        self.map_names = [str(x) for x in z['map_names']]
        self.map_r0, self.map_J, self.map_mean, self.map_B = g('map_r0'), g('map_J'), g('map_mean'), g('map_B')
        self.map_ranges = g('map_ranges')
        self.sha = {k: str(z[k]) for k in ('pca_sha256', 'corr_sha256', 'expr_sha256', 'start_sha256')}
        self.nE = len(self.expr_rows)
        self._map = None
        keys = set(z.keys()) if hasattr(z, 'keys') else set(z.files)
        self.shape_z0 = g('shape_z0') if 'shape_z0' in keys else None      # v2: the weights map (build_shape_map.py)
        self.shape_Zm = g('shape_Zm') if 'shape_Zm' in keys else None

    def weights(self, zc):
        """face.set_shape's weights (the frozen weight space's 405 free numbers, from the start head) of the fitted
        shape zc: shape_z0 + zc @ shape_Zm, rounded to 4 decimals (the file's form). None without the v2 map."""
        if self.shape_Zm is None:
            return None
        zc = np.zeros(self.K) if zc is None else np.asarray(zc, np.float64)
        w = self.shape_z0 + zc[:self.shape_Zm.shape[0]] @ self.shape_Zm[:len(zc)]
        return [round(float(x), 4) + 0.0 for x in w]

    # ---------------------------------------------------------------- the shape -> face controls map
    def controls(self, zc, ridge=0.05, rounds=3):
        """{face.adjust_<f>: mm} from the start head to the fitted shape zc on the sampled seen-face points (rigid
        alignment each round, ridge least squares, api ranges)."""
        target = self.map_mean + self.map_B @ np.asarray(zc, np.float64)
        r0, J = self.map_r0, self.map_J
        n = J.shape[2]
        Jc = (J - J.mean(0, keepdims=True)).reshape(-1, n)
        lo, hi = self.map_ranges[:, 0], self.map_ranges[:, 1]
        d, cur = np.zeros(n), r0
        for _ in range(rounds):
            res = _onto(target, cur) - cur
            A = np.vstack([Jc, ridge * np.eye(n)])
            b = np.concatenate([(res - res.mean(0)).ravel(), np.zeros(n)])
            d = np.clip(d + np.linalg.lstsq(A, b, rcond=None)[0], lo, hi)
            cur = r0 + J @ d
        return {nm: round(float(x), 2) for nm, x in zip(self.map_names, d)}

    def shape_points(self, zc):
        """The fitted head on the map's sampled seen-face points (cm), and the start head's."""
        return self.map_mean + self.map_B @ np.asarray(zc, np.float64), self.map_r0


def _onto(a, b):
    ca, cb = a.mean(0), b.mean(0)
    U, _s, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))])
    return (a - ca) @ (U @ D @ Vt) + cb


def rodrigues(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * (Kx @ Kx)


def skew(v):
    """[N, 3] -> [N, 3, 3] cross-product matrices."""
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


class View:
    """One photo: its points, camera (R = rodrigues(w) @ FLIP applied to X - centre, t, f) and expression."""

    def __init__(self, pts, W, H, yaw_deg=0.0, rest=False, bias=None, weight=1.0, exclude=()):
        self.exclude = tuple(exclude)
        self.pts = np.asarray(pts, np.float64)[:478, :2].copy()
        if bias is not None:
            self.pts = self.pts - np.asarray(bias, np.float64)[:478, :2]
        self.W, self.H = float(W), float(H)
        self.iod = float(np.linalg.norm(self.pts[IRIS_L] - self.pts[IRIS_R]))
        f = 3.0 * max(W, H)
        span = float(np.linalg.norm(self.pts[33] - self.pts[263]))
        tz = f * 9.0 / max(span, 1.0)
        c = self.pts[[33, 263, 1, 61, 291]].mean(0)
        self.Rw = rodrigues(np.array([0.0, math.radians(yaw_deg), 0.0])) @ FLIP     # full rotation, updated on the left
        self.t = np.array([(c[0] - W * 0.5) * tz / f, (c[1] - H * 0.5) * tz / f, tz])
        self.logf = math.log(f)
        self.logf0 = math.log(f)
        self.rg_scale = np.ones(478)            # per oval point: the reader's radius over the silhouette's (Calibration)
        self.e = np.zeros(0)
        self.rest = bool(rest)
        self.weight = float(weight)

    def project(self, X):
        Xc = X @ self.Rw.T + self.t
        f = math.exp(self.logf)
        uv = np.stack([f * Xc[:, 0] / Xc[:, 2] + self.W * 0.5, f * Xc[:, 1] / Xc[:, 2] + self.H * 0.5], 1)
        return uv, Xc

    def yaw_pitch_roll(self):
        """Head angles relative to the camera, degrees (+ yaw: the face turned toward the subject's left)."""
        R = self.Rw @ FLIP
        yaw = math.degrees(math.atan2(R[0, 2], R[2, 2]))
        pitch = math.degrees(math.atan2(-R[1, 2], math.hypot(R[0, 2], R[2, 2])))
        roll = math.degrees(math.atan2(R[1, 0], R[1, 1]))
        return yaw, pitch, roll


class Fitter:
    def __init__(self, model, views, exclude=(), K=None, expr_prior=EXPR_PRIOR, sigma=SIGMA, z_fixed=None,
                 contour_w=CONTOUR_W, oval_points=0.0):
        self.m = model
        self.contour_w = float(contour_w)
        self.oval_points = float(oval_points)     # > 0: the oval as fixed mesh points of this weight (no sliding)
        self.z_fixed = z_fixed is not None
        self.views = views
        self.K = int(K or model.K)
        self.z = np.zeros(self.K) if z_fixed is None else np.asarray(z_fixed, np.float64)[:self.K].copy()
        self.sigma = float(sigma)
        self.expr_prior = float(expr_prior)
        for v in views:
            v.e = np.zeros(model.nE)
        ex = {REGIONS.index(r) for r in exclude}
        self.lm = np.array([i for i in np.where(model.tight)[0] if model.region[i] != 4 and model.region[i] not in ex])
        if self.oval_points > 0 and 4 not in ex:
            self.lm = np.concatenate([self.lm, np.asarray(model.oval, np.int64)])
        self.lw = np.array([REGION_W[REGIONS[model.region[i]]] * (self.oval_points if model.region[i] == 4 else 1.0)
                            for i in self.lm])
        self.use_contour = 4 not in ex and self.oval_points <= 0
        self.excluded = sorted(REGIONS[i] for i in ex)

    # ---- geometry at the current parameters
    def lm_points(self, v, idx):
        m = self.m
        X = m.lm_mean[idx] + m.lm_B[idx, :, :self.K] @ self.z + m.lm_E[idx] @ v.e
        return X - m.centre

    def visibility(self, v, idx):
        m = self.m
        T = m.tri_mean[idx] + m.tri_B[idx][..., :self.K] @ self.z - m.centre           # [n, 3, 3] (corners)
        Tc = T @ v.Rw.T + v.t
        n = np.cross(Tc[:, 1] - Tc[:, 0], Tc[:, 2] - Tc[:, 0])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        p = Tc.mean(1)
        facing = -(n * p).sum(1) / np.linalg.norm(p, axis=1)
        return facing

    def _proj_jac(self, v, X, dXdz, dXde):
        """uv [n, 2] and their Jacobians: d/dz [n, 2, K], d/drot [n, 2, 3], d/dt [n, 2, 3], d/dlogf [n, 2], d/de."""
        uv, Xc = v.project(X)
        f = math.exp(v.logf)
        x, y, zc = Xc[:, 0], Xc[:, 1], Xc[:, 2]
        P = np.zeros((len(X), 2, 3))
        P[:, 0, 0] = f / zc
        P[:, 0, 2] = -f * x / zc ** 2
        P[:, 1, 1] = f / zc
        P[:, 1, 2] = -f * y / zc ** 2
        PR = P @ v.Rw                                                                     # [n, 2, 3]
        Jz = PR @ dXdz if dXdz is not None else None
        Je = PR @ dXde if dXde is not None else None
        Jr = -P @ skew(Xc - v.t)                                                          # left perturbation
        Jt = P
        Jf = np.stack([uv[:, 0] - v.W * 0.5, uv[:, 1] - v.H * 0.5], 1)
        return uv, Jz, Jr, Jt, Jf, Je

    def contour_rows(self, v):
        """Per outline point below the eyes: (index of the chosen candidate, unit direction from the face centre,
        target radius); the outermost candidate within 4 degrees of the point's direction."""
        m = self.m
        sel = [int(i) for i in m.oval if v.pts[i, 1] > float(v.pts[[33, 263, 133, 362], 1].mean())]
        if not sel:
            return None
        C = m.cand_mean + m.cand_B[:, :, :self.K] @ self.z + m.cand_E @ v.e - m.centre
        uv, Xc = v.project(C)
        c = v.pts[[1, 4, 5, 195]].mean(0)
        d = uv - c
        ang = np.arctan2(d[:, 1], d[:, 0])
        rad = np.linalg.norm(d, axis=1)
        out = []
        for i in sel:
            g = v.pts[i] - c
            ag = math.atan2(g[1], g[0])
            da = np.abs((ang - ag + math.pi) % (2 * math.pi) - math.pi)
            ok = np.where(da < math.radians(4.0))[0]
            if len(ok) == 0:
                continue
            j = ok[np.argmax(rad[ok])]
            out.append((j, d[j] / max(rad[j], 1e-9), float(np.linalg.norm(g)) / float(v.rg_scale[i]), i))
        return out, c

    # ---- one Gauss-Newton step over every unknown
    def step(self, stage, lam=1e-3):
        m, K, nE = self.m, self.K, self.m.nE
        nV = len(self.views)
        nz = K if stage >= 1 and not self.z_fixed else 0
        per = 7 + (nE if stage >= 2 else 0)
        ncol = nz + nV * per
        rows, rhs = [], []
        cost = 0.0
        for vi, v in enumerate(self.views):
            c0 = nz + vi * per
            idx = self.lm
            X = self.lm_points(v, idx)
            dXdz = m.lm_B[idx, :, :K] if nz else None
            ue = stage >= 2 and not v.rest
            dXde = m.lm_E[idx] if ue else None
            uv, Jz, Jr, Jt, Jf, Je = self._proj_jac(v, X, dXdz, dXde)
            vis = (self.visibility(v, idx) > VIS_MIN).astype(np.float64)
            r = (uv - v.pts[idx]) / (v.iod * self.sigma)                                    # [n, 2]
            a = np.linalg.norm(r, axis=1)
            hub = np.where(a <= HUBER, 1.0, HUBER / np.maximum(a, 1e-9))
            keep = np.ones(len(idx))
            for rname in v.exclude:
                keep[m.region[idx] == REGIONS.index(rname)] = 0.0
            vis = vis * keep
            w = np.sqrt(self.lw * vis * hub * v.weight)[:, None]                            # [n, 1]
            cost += float((self.lw * vis * v.weight * np.where(a <= HUBER, 0.5 * a ** 2, HUBER * a - 0.5 * HUBER ** 2)).sum())
            s = 1.0 / (v.iod * self.sigma)
            n = len(idx)
            Jrow = np.zeros((n, 2, ncol))
            if nz:
                Jrow[:, :, :nz] = Jz * s
            Jrow[:, :, c0:c0 + 3] = Jr * s
            Jrow[:, :, c0 + 3:c0 + 6] = Jt * s
            Jrow[:, :, c0 + 6] = Jf * s
            if ue:
                Jrow[:, :, c0 + 7:c0 + 7 + nE] = Je * s
            rows.append((Jrow * w[:, :, None]).reshape(-1, ncol))
            rhs.append((-r * w).ravel())
            nlm = max(float(vis.sum()), 1.0)
            if self.use_contour and 'oval' not in v.exclude and (stage >= 1 or self.z_fixed):
                got = self.contour_rows(v)
                if got:
                    cr, c = got
                    if cr:
                        js = np.array([x[0] for x in cr])
                        u = np.array([x[1] for x in cr])
                        Xc_ = (m.cand_mean[js] + m.cand_B[js, :, :K] @ self.z + m.cand_E[js] @ v.e - m.centre)
                        uvc, Jzc, Jrc, Jtc, Jfc, Jec = self._proj_jac(v, Xc_, m.cand_B[js, :, :K],
                                                                     m.cand_E[js] if ue else None)
                        radc = ((uvc - c) * u).sum(1)
                        rg = np.array([x[2] for x in cr])
                        wc = math.sqrt(2.0 * self.contour_w * nlm / len(cr)) * s * math.sqrt(v.weight)
                        rr = (radc - rg) * wc
                        cost += 0.5 * float((rr ** 2).sum())
                        Jc = np.zeros((len(cr), ncol))
                        if nz:
                            Jc[:, :nz] = np.einsum('nc,nck->nk', u, Jzc) * wc
                        Jc[:, c0:c0 + 3] = np.einsum('nc,nck->nk', u, Jrc) * wc
                        Jc[:, c0 + 3:c0 + 6] = np.einsum('nc,nck->nk', u, Jtc) * wc
                        Jc[:, c0 + 6] = (u * Jfc).sum(1) * wc
                        if ue:
                            Jc[:, c0 + 7:c0 + 7 + nE] = np.einsum('nc,nck->nk', u, Jec) * wc
                        rows.append(Jc)
                        rhs.append(-rr)
            # priors of this view: focal, expression
            pf = math.sqrt(2.0 * FOCAL_PRIOR)
            row = np.zeros((1, ncol))
            row[0, c0 + 6] = pf
            rows.append(row)
            rhs.append(np.array([-pf * (v.logf - v.logf0)]))
            cost += FOCAL_PRIOR * (v.logf - v.logf0) ** 2
            if ue:
                pe = math.sqrt(2.0 * self.expr_prior)
                row = np.zeros((nE, ncol))
                row[:, c0 + 7:c0 + 7 + nE] = pe * np.eye(nE)
                rows.append(row)
                rhs.append(-pe * v.e)
                cost += self.expr_prior * float((v.e ** 2).sum())
        if nz:
            row = np.zeros((K, ncol))
            row[:, :K] = np.eye(K)
            rows.append(row)
            rhs.append(-self.z)
            cost += 0.5 * float((self.z ** 2).sum())
        A = np.vstack(rows)
        b = np.concatenate(rhs)
        H = A.T @ A
        g = A.T @ b
        H[np.diag_indices_from(H)] += lam * (np.diag(H) + 1e-6)
        dx = np.linalg.solve(H, g)
        return dx, cost, (nz, per)

    def apply(self, dx, layout, scale=1.0):
        nz, per = layout
        if nz:
            self.z = self.z + scale * dx[:nz]
        for vi, v in enumerate(self.views):
            c0 = nz + vi * per
            v.Rw = rodrigues(scale * dx[c0:c0 + 3]) @ v.Rw
            v.t = v.t + scale * dx[c0 + 3:c0 + 6]
            v.logf = v.logf + scale * dx[c0 + 6]
            if per > 7 and not v.rest:
                v.e = np.clip(v.e + scale * dx[c0 + 7:c0 + 7 + self.m.nE], 0.0, 1.0)

    def snapshot(self):
        return (self.z.copy(), [(v.Rw.copy(), v.t.copy(), v.logf, v.e.copy()) for v in self.views])

    def restore(self, s):
        self.z = s[0].copy()
        for v, (R, t, lf, e) in zip(self.views, s[1]):
            v.Rw, v.t, v.logf, v.e = R.copy(), t.copy(), lf, e.copy()

    def run(self, iters=(8, 12, 16)):
        log = []
        for stage, n in enumerate(iters):
            lam = 1e-3
            for it in range(n):
                dx, c0, lay = self.step(stage, lam)
                snap = self.snapshot()
                self.apply(dx, lay)
                _dx, c1, _ = self.step(stage, lam)
                if c1 > c0:                                  # reject: back off
                    self.restore(snap)
                    lam *= 10.0
                    if lam > 1e4:
                        break
                else:
                    lam = max(lam / 3.0, 1e-6)
            log.append((stage, round(c1 if c1 <= c0 else c0, 2)))
        self.log = log
        return self

    # ---- report
    def residuals(self, v):
        """Per region: the median distance (share of the inter-ocular distance) between the photo's points and the
        fitted head's, on the points the fit used and saw."""
        m = self.m
        idx = np.where(m.tight)[0]
        uv, _ = v.project(self.lm_points(v, idx))
        vis = self.visibility(v, idx) > VIS_MIN
        err = np.linalg.norm(uv - v.pts[idx], axis=1) / v.iod
        out = {}
        for k, name in enumerate(REGIONS):
            sel = (m.region[idx] == k) & vis
            if sel.any():
                out[name] = round(float(np.median(err[sel])) * 100.0, 2)
        return out, uv, idx, vis

    def expression(self, v, top=3):
        order = np.argsort(-v.e)
        return {self.m.expr_rows[i]: round(float(v.e[i]), 2) for i in order[:top] if v.e[i] >= 0.05}


def fit(model, views, exclude=(), K=None, iters=(8, 12, 16), expr_prior=EXPR_PRIOR, z_fixed=None, sigma=SIGMA,
        contour_w=CONTOUR_W, oval_points=0.0):
    return Fitter(model, views, exclude=exclude, K=K, expr_prior=expr_prior, z_fixed=z_fixed, sigma=sigma,
                  contour_w=contour_w, oval_points=oval_points).run(iters)


def face_frame(pts):
    """(iod px, 2x2 rotation from image axes to the face's axes: x along the eyes) of a photo's points."""
    d = np.asarray(pts[IRIS_R], np.float64) - np.asarray(pts[IRIS_L], np.float64)
    iod = float(np.linalg.norm(d))
    c, s = d / max(iod, 1e-9)
    return iod, np.array([[c, s], [-s, c]])


def bias_of(view, uv, idx):
    """The reader's offset on a head whose shape is known: (photo points - projected points) in the face's axes, in
    units of the inter-ocular distance, [478, 2] (NaN where not used)."""
    iod, R = face_frame(view.pts)
    out = np.full((478, 2), np.nan)
    out[idx] = ((view.pts[idx] - uv) @ R.T) / iod
    return out


def bias_px(pts, b):
    """A face-axes bias [478, 2] (iod units) as pixels on a photo with these points."""
    iod, R = face_frame(pts)
    return np.nan_to_num(np.asarray(b, np.float64)) @ R * iod


class Calibration:
    """The reader's offset on our renders (tools/fitter/calibrate_bias.py, TRAIN block): per point a quadratic in the
    yaw, in the face's axes (iod units)."""

    def __init__(self, path):
        require_built(path, 'tools/fitter/calibrate_bias.py (then calibrate_oval_points.py)')
        z = np.load(path, allow_pickle=False) if isinstance(path, str) else path
        self.coef = z['coef'].astype(np.float64)
        self.n = z['n']
        self.yaw_range = (float(z['yaw_range'][0]), float(z['yaw_range'][1]))
        self.path = path
        keys = set(z.keys()) if hasattr(z, 'keys') else set(z.files)
        # v2 (after GATE C's photo check): the outline's ratio, calibrate_outline.py (TRAIN block)
        self.oval_coef = z['oval_coef'].astype(np.float64) if 'oval_coef' in keys else None
        self.oval_n = z['oval_n'] if 'oval_coef' in keys else None

    def oval_rho(self, yaw):
        """[478]: per oval point, the reader's outline radius over the head's silhouette radius at this yaw (1.0 where
        not calibrated)."""
        out = np.ones(478)
        if self.oval_coef is None:
            return out
        y = min(max(float(yaw), self.yaw_range[0]), self.yaw_range[1])
        r = self.oval_coef @ np.array([1.0, y, y * y])
        ok = self.oval_n >= 20
        out[ok] = np.clip(r[ok], 0.7, 1.3)
        return out

    def bias(self, yaw):
        y = min(max(float(yaw), self.yaw_range[0]), self.yaw_range[1])
        b = self.coef @ np.array([1.0, y, y * y])
        b[self.n < 20] = 0.0
        return b


SIGMA_FIT = 0.08        # the gate's setting (tools/fitter/gate.py GATE_SET sigma, chosen on TRAIN people 300-360)


def fit_photos(model, photos, calib=None, K=None, sigma=SIGMA_FIT, outline=None, iters=(8, 12, 16),
               contour_w=CONTOUR_W, oval_points=0.0):
    """photos: [{'pts', 'W', 'H', 'yaw0' (a first guess, deg, this module's sign: minus mp.pose_from_R's yaw),
    'rest' (bool), 'exclude' (regions), 'weight'}].
    With a calibration, each photo's points are first corrected by the reader's offset at that photo's fitted yaw (a
    camera-only fit on the mean head gives the yaw). outline: the face outline term (the oval points below the eyes
    against the head's silhouette); None = on when the calibration has the outline's ratio (v2), off otherwise. On
    our renders the reader's outline is not the head's silhouette, so the outline is used only with that ratio: the
    oval points keep the reader's own positions (no offset) and their radius is divided by the ratio at the
    photo's yaw."""
    if outline is None:
        outline = calib is not None and calib.oval_coef is not None
    views = []
    oval = np.asarray(model.oval, np.int64)
    for ph in photos:
        raw = np.asarray(ph['pts'], np.float64)[:478, :2]
        pts, rho = raw, None
        if calib is not None:
            v0 = View(raw, ph['W'], ph['H'], yaw_deg=ph.get('yaw0', 0.0), rest=True)
            Fitter(model, [v0], exclude=('oval',), sigma=sigma, K=K).run((8, 0, 0))
            y0 = v0.yaw_pitch_roll()[0]
            pts = raw - bias_px(raw, calib.bias(y0))
            if outline and oval_points <= 0:
                pts[oval] = raw[oval]
                rho = calib.oval_rho(y0)
        ex = tuple(ph.get('exclude') or ())
        if not outline:
            ex = tuple(sorted(set(ex) | {'oval'}))
        v = View(pts, ph['W'], ph['H'], yaw_deg=ph.get('yaw0', 0.0), rest=bool(ph.get('rest')),
                 weight=float(ph.get('weight', 1.0)), exclude=ex)
        if rho is not None:
            v.rg_scale = rho
        views.append(v)
    return Fitter(model, views, sigma=sigma, K=K, contour_w=contour_w,
                  oval_points=oval_points if outline else 0.0).run(iters)
