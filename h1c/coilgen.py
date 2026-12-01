"""H1c: procedural tightly coiled and afro-textured scalp hair (types 3c-4c). Pure numpy, deterministic by seed, no bpy.
chargen, 2026-11-09. The Blender layer is h1c/groom_coil.py (it plugs this in as a source of h1/groom.py's groom_hair).

Built from the research note `research_notes/Photoreal skin and hair/hair_procedural_realism.md` section 2.8 (recipe and
parameter bands) with 2.1 (points per turn), 2.4 (hairline), 2.7 (frizz, flyaways). Implemented from the formulas in
the note and the papers it cites (Curly-Cue's three phenomena; Pixar's per-curl cross-section shapes, frequency and
amplitude per curl, afro-puff guides; Lasisi et al. curvature range). No third-party hair code was read or run.

Model (one strand = one follicle; units metres; Blender world frame: x subject's left, -y face direction, z up)
  roots      area-uniform follicular units (1-4 hairs each) on the scalp triangles at `density_cm2`
  clumps     Voronoi groups of ~k neighbouring roots (k by type). Each clump owns a centre line C(u) (u = arc length of
             the centre line), parallel-transport frames (T, N, B) and a clump coil: phase theta_c(u) =
             cumsum(2 pi h(u) / p(u) du), radius R_c(u); R and p vary per curl (log-normal, correlation ~1-2 periods);
             h(u) = handedness, flipped at switchbacks (h = h0 prod tanh((u - u_k) / tau): the helix straightens
             briefly and reverses, a helical perversion); the 2-D shape of each period is drawn from {circle, ellipse,
             Lame (rounded square)} with dominant-shape probability U (Pixar), blended across period ends.
  members    strand i in clump c: x_i(u) = C(u) + o_i(u) + w_i(u) beta_i(u) + r_i(u) S(theta_i(u)) [N, B] + frizz + lift
               o_i      the root offset from the clump root, carried in the clump frame, converging to 0 over the lock
                        length (phase locking: neighbouring helices coalesce into one curl near the scalp)
               w_i(u)   lock weight = lambda ss(0, L_lock, u): lambda < 1 (4b-4c) keeps part of the strand's own phase
                        and radius (weaker locking: members drift out of phase at their own pitch)
               theta_i  theta_c + (1 - w_i)(delta_i + dk_i u) + kink noise
               r_i      A(u) (w_i R_c + (1 - w_i) rho_i R_c) skip_i(u); A = root ramp / switchback dip / puff slick
               skip_i   period skipping: with probability rho per period the strand makes a wider (1.5-2.3x) or a
                        shorter (0.3-0.6x) loop for one period and rejoins (sin^2 bump, continuous)
               beta_i   bundle offset (fibres wander inside the ringlet): sigma_b R_c smooth noise in [N, B]
               frizz    fibre-scale smooth noise 0.2-1 mm, growing to the tip
               lift     flyaways: tips unlock and drift outward; strays: larger lift, looser, tapered tips
  centre     per style (the silhouette is NOT a sculpted shell): the centre line leaves the root at the exit angle along
  lines      the growth direction, then turns toward a stand-up direction (radial from the style centre) by an amount
             set by coil PACKING Pi = density x (coil tube area per member); gravity droop grows as (u / L_g)^2 with
             a type stiffness length L_g; low-frequency meander. Its length is the STRETCHED length (the cut profile of
             the style) times the coil extension (SHRINKAGE): each strand is generated past its estimate and cut where
             its arc length reaches its stretched length, so the visible volume follows from cut length x shrinkage x
             packing. A head field (radial height map) keeps centre lines out of the head; a face box keeps them off the
             eyes. Styles: twa, afro_medium, afro_large, puff (hair laid along the scalp to a band on the crown, then
             a free coil ball whose size again comes from the remaining length x shrinkage).
  points     placed at equal steps of each strand's own tangent-turning budget (sum of turning angles + 1 point per
             mm floor), so every coil turn gets ~points_per_turn points (10 default; note 2.1 needs >= 8) wherever it
             is, corners of Lame curls included; K = the 99.7th percentile of the need over strands (record: Delta rule)

generate() returns (P (S, K, 3) float32, info {cut, rscale, fly, stray, clump, u_cut, L, keep}, record). Every parameter is a
JSON key of `coil` (resolve() fills the type and style defaults and returns the full dict for the record).
[I] marks values that are my calibrated guesses (bounded by the note's ranges), not measurements.
"""
import json
import math
import time

import numpy as np

# --------------------------------------------------------------------------------------------- parameter tables
# Type bands (note 2.8 table, Lasisi 0.1-2 /mm; [I] calibrated inside them). R, p in mm: [median, log-sigma per clump].
TYPES = {
    '3c': {'radius_mm': [3.2, 0.18], 'pitch_mm': [9.0, 0.18], 'per_curl_sigma': 0.15, 'clump_k': [12, 30],
           'lock': {'strength': 0.95, 'length_mm': [3, 6]}, 'bundle': 0.18, 'skip_rho': 0.10,
           'switchbacks_per_100mm': 0.5, 'shapes': {'U': 0.75, 'dominant': 'circle', 'ellipse_aspect': [0.6, 0.85],
                                                   'lame_n': [3.0, 4.0]},
           'kink': 0.08, 'frizz_mm': 0.3, 'flyaways': {'share': 0.12, 'start': [0.6, 0.9], 'lift_mm': 3.0},
           'strays': {'share': 0.025, 'lift_mm': 5.0}, 'gravity_mm': 55, 'exit_deg': 40, 'wiggle': 0.05, 'dir_jitter': 0.12, 'shading': {'roughness': 0.3, 'radial_roughness': 0.36}, 'fibre_aspect': 0.65, 'hook_scale': 0.5},
    '4a': {'radius_mm': [2.0, 0.2], 'pitch_mm': [4.6, 0.2], 'per_curl_sigma': 0.18, 'clump_k': [8, 20],
           'lock': {'strength': 0.85, 'length_mm': [3, 8]}, 'bundle': 0.2, 'skip_rho': 0.2,
           'switchbacks_per_100mm': 1.0, 'shapes': {'U': 0.65, 'dominant': 'ellipse', 'ellipse_aspect': [0.55, 0.85],
                                                   'lame_n': [3.0, 4.5]},
           'kink': 0.15, 'frizz_mm': 0.4, 'flyaways': {'share': 0.08, 'start': [0.55, 0.9], 'lift_mm': 2.5},
           'strays': {'share': 0.02, 'lift_mm': 4.0}, 'gravity_mm': 85, 'exit_deg': 45, 'wiggle': 0.15, 'drift_mm': 1.5, 'dir_jitter': 0.2, 'shading': {'roughness': 0.34, 'radial_roughness': 0.45}, 'fibre_aspect': 0.6, 'hook_scale': 1.0},
    '4b': {'radius_mm': [1.2, 0.22], 'pitch_mm': [2.4, 0.22], 'per_curl_sigma': 0.22, 'clump_k': [4, 12],
           'lock': {'strength': 0.72, 'length_mm': [4, 10]}, 'bundle': 0.25, 'skip_rho': 0.3,
           'switchbacks_per_100mm': 2.0, 'shapes': {'U': 0.6, 'dominant': 'lame', 'ellipse_aspect': [0.5, 0.8],
                                                   'lame_n': [3.5, 5.0]},
           'kink': 0.35, 'frizz_mm': 0.45, 'flyaways': {'share': 0.07, 'start': [0.5, 0.9], 'lift_mm': 2.0},
           'strays': {'share': 0.02, 'lift_mm': 3.5}, 'gravity_mm': 115, 'exit_deg': 50, 'wiggle': 0.25, 'drift_mm': 2.5, 'dir_jitter': 0.3, 'shading': {'roughness': 0.38, 'radial_roughness': 0.5}, 'fibre_aspect': 0.57, 'hook_scale': 1.0},
    '4c': {'radius_mm': [0.65, 0.25], 'pitch_mm': [1.15, 0.25], 'per_curl_sigma': 0.28, 'clump_k': [3, 8],
           'lock': {'strength': 0.6, 'length_mm': [4, 10]}, 'bundle': 0.3, 'skip_rho': 0.4,
           'switchbacks_per_100mm': 3.0, 'shapes': {'U': 0.5, 'dominant': 'lame', 'ellipse_aspect': [0.5, 0.8],
                                                   'lame_n': [3.5, 5.5]},
           'kink': 0.45, 'frizz_mm': 0.55, 'flyaways': {'share': 0.06, 'start': [0.45, 0.9], 'lift_mm': 1.5},
           'strays': {'share': 0.02, 'lift_mm': 3.0}, 'gravity_mm': 140, 'exit_deg': 55, 'wiggle': 0.3, 'drift_mm': 3.0, 'dir_jitter': 0.35, 'shading': {'roughness': 0.42, 'radial_roughness': 0.55}, 'fibre_aspect': 0.55, 'hook_scale': 1.0},
}
# Style bands ([I]): stretched length at the crown and the cut profile (share of it at the sides / nape / front edge);
# style centre offsets (x head radius) for the stand-up direction; volume knobs.
STYLES = {
    'twa': {'length_mm': 50, 'length_profile': {'side': 0.8, 'nape': 0.6, 'front': 0.75, 'jitter': 0.08},
            'volume': {'stand_up': None, 'stand_scale': 0.75, 'centre_up': 0.0, 'centre_back': 0.0, 'front_up': 0.3,
                       'meander': 0.10, 'bend_mm': 4.0}},
    'afro_medium': {'length_mm': 190, 'length_profile': {'side': 0.85, 'nape': 0.55, 'front': 0.8, 'jitter': 0.07},
                    'volume': {'stand_up': None, 'stand_scale': 1.0, 'centre_up': 0.25, 'centre_back': 0.12,
                               'front_up': 0.7, 'meander': 0.4, 'arc_bend': 0.5, 'bend_mm': 6.0, 'gravity_scale': 0.6,
                               'tip_hook_deg': 70.0}},
    'afro_large': {'length_mm': 320, 'length_profile': {'side': 0.9, 'nape': 0.6, 'front': 0.85, 'jitter': 0.07},
                   'volume': {'stand_up': None, 'stand_scale': 1.0, 'centre_up': 0.3, 'centre_back': 0.12,
                              'front_up': 0.8, 'meander': 0.45, 'arc_bend': 0.6, 'bend_mm': 8.0, 'gravity_scale': 0.45,
                              'tip_hook_deg': 70.0}},
    'puff': {'length_mm': 260, 'length_profile': {'side': 1.0, 'nape': 1.0, 'front': 1.0, 'jitter': 0.06},
             'volume': {'stand_up': None, 'stand_scale': 1.0, 'centre_up': 0.0, 'centre_back': 0.0, 'front_up': 0.0,
                        'meander': 0.3, 'bend_mm': 6.0, 'arc_bend': 0.9, 'gravity_scale': 0.5, 'tip_hook_deg': 90.0},
             'puff': {'az_deg': 180.0, 'el_deg': 70.0, 'band_mm': 16.0, 'spread_deg': 120.0, 'slick_lift_mm': [0.5, 3.5],
                      'slick_amp': 0.22, 'slick_pitch_scale': 2.5, 'slick_extension': 0.9}},
}
DEFAULTS = {'type': '4c', 'style': 'afro_medium', 'seed': 0, 'density_cm2': 155.0, 'fu': [0.25, 0.45, 0.25, 0.05],
            'fu_spread_mm': 0.25, 'decimate': 1.0, 'shrinkage': None, 'root_straight_mm': [0.5, 2.5],
            'points_per_turn': 10, 'max_points': 1100, 'chunk': 3000,
            'edges': {'n': 300, 'length_mm': [2.0, 7.0], 'band_mm': 6.0, 'above_mm': 3.0, 'radius_mm': 0.25,
                      'pitch_mm': 0.6, 'radius_um': 15, 'conc_mul': 0.55},
            'fibre_section': None}
ROOT_ZONE, ROOT_SLACK = 0.004, 0.0025      # see generate(): the head-field push is relaxed next to the root
TYPE_KEYS = ('drift_mm', 'wiggle_mm', 'hook_scale', 'shading', 'dir_jitter', 'wiggle', 'radius_mm', 'pitch_mm', 'per_curl_sigma', 'clump_k', 'lock', 'bundle', 'skip_rho', 'switchbacks_per_100mm',
             'shapes', 'kink', 'frizz_mm', 'flyaways', 'strays', 'gravity_mm', 'exit_deg', 'fibre_aspect')


def _deep(a, b):
    out = json.loads(json.dumps(a))
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep(out[k], v)
        elif v is not None:
            out[k] = json.loads(json.dumps(v))
    return out


def resolve(coil):
    """Full parameter dict: DEFAULTS < type table < style table < the caller's keys (None = keep the default)."""
    c = dict(coil or {})
    typ = str(c.get('type', DEFAULTS['type'])).lower()
    sty = str(c.get('style', DEFAULTS['style'])).lower()
    if typ not in TYPES:
        raise ValueError(f'coil type {typ!r}: one of {sorted(TYPES)}')
    if sty not in STYLES:
        raise ValueError(f'coil style {sty!r}: one of {sorted(STYLES)}')
    p = _deep(DEFAULTS, TYPES[typ])
    p = _deep(p, STYLES[sty])
    p = _deep(p, {k: v for k, v in c.items()})
    p['type'], p['style'] = typ, sty
    return p


# --------------------------------------------------------------------------------------------- small helpers
def _unit(v, eps=1e-12):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def ss(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / np.maximum(e1 - e0, 1e-12), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _lerp_rows(A, cid, jf):
    """A (n_c, M, ...) sampled on a grid; rows cid (n,) at fractional grid positions jf (n, K) -> (n, K, ...)."""
    M = A.shape[1]
    j0 = np.clip(np.floor(jf).astype(np.int64), 0, M - 2)
    w = np.clip(jf - j0, 0.0, 1.0)
    a0 = A[cid[:, None], j0]
    a1 = A[cid[:, None], j0 + 1]
    if A.ndim == 3:
        w = w[..., None]
    return a0 + w * (a1 - a0)


def smooth_noise(u, lam, ph):
    """Unit-variance smooth noise: sum_k sqrt(2/K) sin(2 pi u / lam_k + ph_k). u (n, K); lam, ph (n, nw)."""
    nw = lam.shape[1]
    out = np.zeros(u.shape, u.dtype)
    for k in range(nw):
        out += np.sin(2 * math.pi * u / lam[:, k:k + 1] + ph[:, k:k + 1])
    return out * u.dtype.type(math.sqrt(2.0 / nw))


def ptf(X):
    """Parallel-transport frames along polylines X (n, M, 3): T, N, B (n, M, 3)."""
    D = np.diff(X, axis=1)
    T = _unit(np.concatenate([D[:, :1], 0.5 * (D[:, 1:] + D[:, :-1]), D[:, -1:]], 1))
    n, M, _ = X.shape
    ref = np.where(np.abs(T[:, :1, 2:3]) < 0.9, np.array([0.0, 0, 1.0]), np.array([1.0, 0, 0]))[:, 0]
    N = np.empty_like(X)
    N[:, 0] = _unit(np.cross(T[:, 0], ref))
    for j in range(1, M):
        v = N[:, j - 1] - (N[:, j - 1] * T[:, j]).sum(1, keepdims=True) * T[:, j]
        N[:, j] = _unit(v)
    return T, N, np.cross(T, N)


def arclen(P):
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    return np.concatenate([np.zeros((len(P), 1)), np.cumsum(seg, 1)], 1)


def chart(X, c):
    """Azimuth (0 = front (-y), + toward +x) and elevation about c (hairfit.chart)."""
    d = np.asarray(X, np.float64) - c
    r = np.linalg.norm(d, axis=-1)
    th = np.arctan2(d[..., 0], -d[..., 1])
    ph = np.arcsin(np.clip(d[..., 2] / np.maximum(r, 1e-12), -1, 1))
    return th, ph, r


def from_dir(th, ph):
    return np.stack([np.cos(ph) * np.sin(th), -np.cos(ph) * np.cos(th), np.sin(ph)], -1)


# --------------------------------------------------------------------------------------------- head field
class HeadField:
    """Star-shaped head proxy about the scalp-sphere centre c: r(az, el) = outermost head-vertex radius in each
    3 x 3 deg bin (dilated, lightly smoothed). Used to keep centre lines out of the head and to lay hair along the
    scalp (puff); the Blender layer still runs H1's exact BVH push afterwards."""

    def __init__(self, V, c, bin_deg=3.0):
        self.c = np.asarray(c, np.float64)
        th, ph, r = chart(np.asarray(V, np.float64), self.c)
        self.nb_t, self.nb_p = int(round(360 / bin_deg)), int(round(180 / bin_deg))
        it = np.clip(((th + math.pi) / (2 * math.pi) * self.nb_t).astype(int), 0, self.nb_t - 1)
        ip = np.clip(((ph + math.pi / 2) / math.pi * self.nb_p).astype(int), 0, self.nb_p - 1)
        flat = np.full(self.nb_t * self.nb_p, -np.inf)
        np.maximum.at(flat, it * self.nb_p + ip, r)
        R = flat.reshape(self.nb_t, self.nb_p)
        R[~np.isfinite(R)] = np.nan
        for _ in range(60):                                       # fill empty bins from neighbours (az wraps)
            if not np.isnan(R).any():
                break
            P = np.pad(R, ((1, 1), (0, 0)), mode='wrap')
            P = np.pad(P, ((0, 0), (1, 1)), mode='edge')
            nb = np.stack([P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]])
            fill = np.nanmax(np.where(np.isnan(nb), -np.inf, nb), 0)
            fill[~np.isfinite(fill)] = np.nan
            R = np.where(np.isnan(R), fill, R)
        R = np.nan_to_num(R, nan=float(np.nanmedian(r)))
        P = np.pad(np.pad(R, ((1, 1), (0, 0)), mode='wrap'), ((0, 0), (1, 1)), mode='edge')
        R = np.max(np.stack([P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:], P[1:-1, 1:-1]]), 0)   # dilate
        self.R = R
        self.rmin = float(np.percentile(r, 5))

    def r_at(self, X):
        th, ph, _ = chart(X, self.c)
        ft = (th + math.pi) / (2 * math.pi) * self.nb_t - 0.5
        fp = (ph + math.pi / 2) / math.pi * self.nb_p - 0.5
        t0 = np.floor(ft).astype(int)
        p0 = np.clip(np.floor(fp).astype(int), 0, self.nb_p - 2)
        wt, wp = ft - t0, np.clip(fp - p0, 0, 1)
        t0m, t1m = t0 % self.nb_t, (t0 + 1) % self.nb_t
        R = self.R
        return ((1 - wt) * (1 - wp) * R[t0m, p0] + wt * (1 - wp) * R[t1m, p0] + (1 - wt) * wp * R[t0m, p0 + 1]
                + wt * wp * R[t1m, p0 + 1])

    def clearance(self, X):
        return np.linalg.norm(np.asarray(X) - self.c, axis=-1) - self.r_at(X)

    def push(self, X, clr):
        """Points closer than clr to the head proxy are moved radially out to clearance clr. Returns (X', moved)."""
        X = np.asarray(X, np.float64)
        d = X - self.c
        r = np.linalg.norm(d, axis=-1)
        need = self.r_at(X) + np.asarray(clr, np.float64)
        m = r < need
        Y = X.copy()
        Y[m] = self.c + d[m] / np.maximum(r[m], 1e-9)[:, None] * need[m][:, None]
        return Y, m


def sphere_frame(c=(0.0, 0.0, 0.0), R=0.095):
    """A synthetic head frame for numpy tests (hairfit.head_frame keys)."""
    c = np.asarray(c, np.float64)
    return {'centre': c, 'radius': R, 'brow': c + np.array([0, -0.9 * R, -0.25 * R]), 'third': 0.065,
            'chin': c + np.array([0, -0.8 * R, -1.6 * R]), 'ear_mid': c + np.array([0, 0.0, -0.45 * R]),
            'x_mid': float(c[0]), 'half_width': 0.075, 'subnasale': c + np.array([0, -1.0 * R, -0.95 * R])}


# --------------------------------------------------------------------------------------------- roots
def sample_scalp(V, T, density_cm2, fu=(0.25, 0.45, 0.25, 0.05), fu_spread=0.00025, seed=0, accept=None):
    """Follicular units area-uniform on triangles T of vertices V, hairs per unit 1..4 with probabilities fu, hairs of
    a unit within fu_spread of its centre (in the tangent plane). density_cm2 = hairs per cm^2 (FU density = density /
    mean hairs per FU). accept(points, normals) -> keep probability per FU (hairline edge etc.).
    Returns roots (S, 3), normals (S, 3), fu id (S,), area (m^2)."""
    rng = np.random.default_rng([seed, 811])
    V = np.asarray(V, np.float64)
    T = np.asarray(T)
    e1, e2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    cr = np.cross(e1, e2)
    A = 0.5 * np.linalg.norm(cr, axis=1)
    fn = _unit(cr)
    area = float(A.sum())
    fu = np.asarray(fu, np.float64) / np.sum(fu)
    mean_h = float((fu * np.arange(1, len(fu) + 1)).sum())
    n_fu = int(round(density_cm2 * 1e4 * area / mean_h))
    idx = rng.choice(len(T), n_fu, p=A / area)
    r1, r2 = rng.random(n_fu), rng.random(n_fu)
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    C = np.einsum('nk,nkd->nd', w, V[T[idx]])
    Nn = fn[idx]
    if accept is not None:
        keep = rng.random(n_fu) < accept(C, Nn)
        C, Nn = C[keep], Nn[keep]
    k = rng.choice(np.arange(1, len(fu) + 1), len(C), p=fu)
    fid = np.repeat(np.arange(len(C)), k)
    R = np.repeat(C, k, 0)
    Nr = np.repeat(Nn, k, 0)
    off = rng.normal(size=R.shape)
    off -= (off * Nr).sum(1, keepdims=True) * Nr
    multi = np.repeat(k > 1, k)
    R = R + np.where(multi[:, None], off * (fu_spread / 1.5), 0.0)
    return R, Nr, fid, area


def _nearest_seed(X, seeds, h):
    """Index of the nearest seed for every point (grid hashing with cell h; falls back to brute force for misses)."""
    X, seeds = np.asarray(X, np.float64), np.asarray(seeds, np.float64)
    lo = np.minimum(X.min(0), seeds.min(0)) - h
    key = lambda P: np.floor((P - lo) / h).astype(np.int64)  # noqa: E731
    ks = key(seeds)
    dims = ks.max(0) + 3
    lin = lambda k: (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]  # noqa: E731
    ls = lin(ks)
    order = np.argsort(ls)
    ls_sorted = ls[order]
    kx = key(X)
    best = np.full(len(X), -1, np.int64)
    bd = np.full(len(X), np.inf)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                q = lin(kx + np.array([dx, dy, dz]))
                a = np.searchsorted(ls_sorted, q, 'left')
                b = np.searchsorted(ls_sorted, q, 'right')
                cnt = b - a
                mx = int(cnt.max()) if len(cnt) else 0
                for j in range(mx):
                    has = cnt > j
                    sid = order[a[has] + j]
                    d = ((X[has] - seeds[sid]) ** 2).sum(1)
                    better = d < bd[has]
                    ii = np.nonzero(has)[0][better]
                    bd[ii] = d[better]
                    best[ii] = sid[better]
    miss = np.nonzero(best < 0)[0]
    for i0 in range(0, len(miss), 2048):
        m = miss[i0:i0 + 2048]
        d = ((X[m, None, :] - seeds[None]) ** 2).sum(-1)
        best[m] = d.argmin(1)
    return best


def growth_dirs(roots, normals, frame, whorl_az=math.radians(175), whorl_el=math.radians(60)):
    """Tangent growth direction at the roots [I]: away from a crown whorl (spiral twist 0.35), with a downward pull on
    the sides and nape; front hair grows forward."""
    c = frame['centre']
    W = c + float(frame['radius']) * from_dir(np.array(whorl_az), np.array(whorl_el))
    away = roots - W
    twist = np.cross(normals, _unit(away))
    th, ph, _ = chart(roots, c)
    down = np.array([0, 0, -1.0]) * (0.35 * (1 - ss(math.radians(20), math.radians(60), ph)))[:, None]
    g = _unit(away) + 0.35 * twist + down
    g -= (g * normals).sum(1, keepdims=True) * normals
    return _unit(g)


# --------------------------------------------------------------------------------------------- centre lines
def _length_profile(roots, frame, base, prof, rng):
    """Stretched length per root: crown value x (side / nape / front factors by chart position) x jitter [I]."""
    th, ph, _ = chart(roots, frame['centre'])
    a = np.abs(th)
    side_w = np.exp(-0.5 * ((a - math.radians(95)) / math.radians(30)) ** 2) * (1 - ss(math.radians(25), math.radians(60), ph))
    nape_w = ss(math.radians(110), math.radians(160), a) * (1 - ss(math.radians(-15), math.radians(25), ph))
    front_w = (1 - ss(math.radians(35), math.radians(70), a)) * (1 - ss(math.radians(20), math.radians(45), ph))
    f = 1.0 - (1 - prof['side']) * side_w
    f = f * (1.0 - (1 - prof['nape']) * nape_w) * (1.0 - (1 - prof['front']) * front_w)
    return base * f * np.exp(prof.get('jitter', 0.07) * rng.standard_normal(len(roots)))


def packing(cp):
    """Coil packing Pi = density (per mm^2) x coil-tube area per member (pi (R (1 + bundle))^2 / k); stand-up share
    s = smoothstep(0.1, 0.5, Pi) [I]: coils that cannot lie flat for lack of room stand away from the scalp."""
    R = float(cp['radius_mm'][0])
    k = 0.5 * (cp['clump_k'][0] + cp['clump_k'][1])
    tube = math.pi * (R * (1 + float(cp['bundle'])) + 0.04) ** 2
    Pi = float(cp['density_cm2']) / 100.0 * tube / k
    return Pi, float(np.clip(ss(0.1, 0.5, Pi), 0.15, 0.95))


def centrelines_free(rc, nc, gc, U, M, cp, frame, field, rng, stand, clr=0.0015):
    """Afro / TWA centre lines: exit along growth at exit angle, turn to the stand-up direction over bend_mm, gravity
    droop (u / L_g)^2, meander; head-field and face keep-out. rc, nc, gc (n, 3); U (n,) centre-line length.
    Returns C (n, M, 3), du (n,)."""
    vol = cp['volume']
    c = frame['centre']
    R = float(frame['radius'])
    n = len(rc)
    ca = c + np.array([0.0, vol['centre_back'] * R, vol['centre_up'] * R])
    rad = _unit(rc - ca)
    th, ph, _ = chart(rc, c)
    front = (1 - ss(math.radians(40), math.radians(80), np.abs(th))) * (1 - ss(math.radians(35), math.radians(70), ph))
    up = np.array([0, 0, 1.0])
    s = np.clip(stand * float(vol.get('stand_scale', 1.0)), 0, 1)
    a = math.radians(float(cp['exit_deg'])) * (0.6 + 0.4 * (1 - front))           # flatter exit at the front edge
    e0 = _unit(np.cos(a)[:, None] * gc + np.sin(a)[:, None] * nc)
    dt = _unit(s * rad + (1 - s) * _unit(gc + 0.3 * nc) + (vol['front_up'] * front)[:, None] * up + 0.25 * nc)
    dj = float(cp.get('dir_jitter', 0.0))
    if dj > 0:                                                    # clumps do not all lean the same way (no brush)
        dt = _unit(dt + dj * rng.uniform(0.3, 1.0, n)[:, None] * _perp(dt, rng))
        dt = _unit(dt + np.maximum(0.0, 0.15 - (dt * nc).sum(1))[:, None] * nc)   # never into the scalp
    du = U / (M - 1)
    u = np.arange(M)[None, :] * du[:, None]
    b = ss(0.0, float(vol['bend_mm']) * 1e-3, u)[..., None]
    Lg = float(cp['gravity_mm']) * 1e-3 * (0.6 + 0.8 * s)
    droop = (np.minimum(u / Lg, 1.6) ** 2)[..., None] * np.array([0, 0, -1.0]) * 0.8 * float(vol.get('gravity_scale', 1.0))
    m1, m2 = _perp(dt, rng), _perp(dt, rng)
    lam = rng.uniform(0.02, 0.06, (n, 2))
    pha = rng.uniform(0, 2 * math.pi, (n, 2))
    mea = float(vol['meander']) * ss(0.0, 0.01, u)[..., None] * (
        np.sin(2 * math.pi * u / lam[:, :1] + pha[:, :1])[..., None] * m1[:, None]
        + np.sin(2 * math.pi * u / lam[:, 1:] + pha[:, 1:])[..., None] * m2[:, None])
    wig = float(cp.get('wiggle', 0.0))
    if wig > 0:
        w1, w2 = _perp(dt, rng), _perp(dt, rng)
        lw = rng.uniform(*(np.asarray(cp.get('wiggle_mm', [6.0, 15.0])) * 1e-3), (n, 2))
        pw = rng.uniform(0, 2 * math.pi, (n, 2))
        mea = mea + wig * ss(0.0, 0.004, u)[..., None] * (
            np.sin(2 * math.pi * u / lw[:, :1] + pw[:, :1])[..., None] * w1[:, None]
            + np.sin(2 * math.pi * u / lw[:, 1:] + pw[:, 1:])[..., None] * w2[:, None])
    bend_dir = _perp(dt, rng) * (float(vol.get('arc_bend', 0.35)) * rng.uniform(0.3, 1.0, n))[:, None]
    arc = (u / np.maximum(U[:, None], 1e-6))[..., None] * bend_dir[:, None]
    base = (1 - b) * e0[:, None] + b * dt[:, None]
    base = _tip_hook(base, dt, u, U / 1.62, vol, cp, rng)
    d = _unit(base + droop + mea + arc)
    C = np.concatenate([rc[:, None], rc[:, None] + np.cumsum(d[:, 1:] * du[:, None, None], 1)], 1)
    C = keep_out(C, field, frame, clr=clr)
    return C, du


def _tip_hook(base, d0, u, u_end, vol, cp, rng):
    """Round 3 (no starburst): the outer part of each clump turns from the stand-up direction toward a random
    tangential direction (a rotation of up to tip_hook_deg x hook_scale x U(0.5, 1) over 60-105 % of the expected
    end u_end of the cut strands), so clump ends lie along the volume's surface as loops instead of pointing out as
    radial spikes (real afro edges: a shell of coils). base (n, M, 3) directions, d0 (n, 3) the clump's main one."""
    hk = math.radians(float(vol.get('tip_hook_deg', 0.0)) * float(cp.get('hook_scale', 1.0)))
    if hk <= 0:
        return base
    n = len(d0)
    q = _perp(d0, rng)
    te = u / np.maximum(np.asarray(u_end, np.float64)[:, None], 1e-6)
    phi = (hk * rng.uniform(0.5, 1.0, n))[:, None] * ss(0.6, 1.05, te)
    return np.cos(phi)[..., None] * base + np.sin(phi)[..., None] * np.linalg.norm(base, axis=-1, keepdims=True) * q[:, None]


def _perp(d, rng):
    r = rng.normal(size=d.shape)
    r -= (r * d).sum(-1, keepdims=True) * d
    return _unit(r)


def keep_out(C, field, frame, clr=0.0015, skip=1):
    """Centre-line points (beyond the first `skip`) inside the head field + clr move radially out; points in front of
    the eyes (below brow + 8 mm, in front of the brow plane + 15 mm, within the face width) are lifted to brow + 8 mm."""
    n, M, _ = C.shape
    X = C[:, skip:].reshape(-1, 3)
    clr = np.asarray(clr, np.float64)
    clr = np.broadcast_to(clr if clr.ndim == 2 else (clr.reshape(-1, 1) if clr.ndim else clr), (n, M - skip))
    X, _ = field.push(X, clr.reshape(-1))
    zb = float(frame['brow'][2]) + 0.008
    yb = float(frame['brow'][1]) + 0.015
    face = (X[:, 2] < zb) & (X[:, 1] < yb) & (np.abs(X[:, 0] - frame['x_mid']) < 0.95 * frame['half_width'])
    X[face, 2] = zb
    C = C.copy()
    C[:, skip:] = X.reshape(n, M - skip, 3)
    return C


def centrelines_puff(rc, nc, U_free, M, cp, frame, field, rng):
    """Puff: each clump's centre line runs along the scalp (great circle about the scalp centre at the head-field
    radius + a lift that grows toward the band) to its point on the band disc, then leaves the band inside a cone
    about the band normal (spread_deg) as a free coil. Returns C (n, M, 3), du (n,), u_band (n,), band dict."""
    pf = cp['puff']
    c = frame['centre']
    n = len(rc)
    dB = from_dir(np.array(math.radians(pf['az_deg'])), np.array(math.radians(pf['el_deg'])))
    rB = float(field.r_at(c + dB[None] * 0.1)[0])
    B = c + dB * (rB + 0.002)
    e1 = _unit(np.cross(dB, np.array([1.0, 0, 0])))
    e2 = np.cross(dB, e1)
    rb = float(pf['band_mm']) * 1e-3
    q = np.sqrt(rng.random(n)) * rb * 0.85
    an = rng.uniform(0, 2 * math.pi, n)
    Bt = B + (q * np.cos(an))[:, None] * e1 + (q * np.sin(an))[:, None] * e2
    d0, d1 = _unit(rc - c), _unit(Bt - c)
    om = np.arccos(np.clip((d0 * d1).sum(1), -1, 1))
    # slick length (great circle at the field radius; numeric)
    ts = np.linspace(0, 1, 48)
    G = _slerp(d0, d1, om, ts)                                            # (n, 48, 3) unit dirs
    rr = field.r_at(c + G.reshape(-1, 3) * 0.1).reshape(n, 48)
    lift = np.asarray(pf['slick_lift_mm']) * 1e-3
    hh = lift[0] + (lift[1] - lift[0]) * ts[None, :] ** 0.7 * (om / max(om.max(), 1e-6))[:, None]
    # round 3: the height map is the OUTERMOST radius per bin (ears included), so behind the ears it lies mm above
    # the scalp and a path at the map radius stood off the head (dark bulges behind the ears, a root-to-first-point
    # jump). Near the root the path keeps the root's own depth below the map, released over zone = ROOT_ZONE +
    # 3 x excess + 10 mm (the Blender layer's exact BVH push owns true contact)
    exc = np.maximum(0.0, rr[:, 0] - np.linalg.norm(rc - c, axis=1))
    zone_m = ROOT_ZONE + 3.0 * exc + 0.01
    Lp = np.maximum(om * rr.mean(1), 1e-4)
    dec = 1 - ss(0.0, (zone_m / Lp)[:, None], ts[None, :])
    S = c + G * (rr + hh - exc[:, None] * dec)[..., None]
    S[:, -1] = Bt
    S[:, 0] = rc
    l_sl = arclen(S)[:, -1]
    U = l_sl + U_free
    du = U / (M - 1)
    u = np.arange(M)[None, :] * du[:, None]
    # slick part sampled by arc
    sS = arclen(S)
    t = np.clip(u, 0, l_sl[:, None])
    C = np.empty((n, M, 3))
    for d in range(3):
        C[:, :, d] = np.array([np.interp(t[i], sS[i], S[i, :, d]) for i in range(n)])
    # free part
    spread = math.radians(pf['spread_deg'])
    cz = rng.uniform(math.cos(spread), 1.0, n)
    az = rng.uniform(0, 2 * math.pi, n)
    sz = np.sqrt(1 - cz ** 2)
    dp = _unit(cz[:, None] * dB + (sz * np.cos(az))[:, None] * e1 + (sz * np.sin(az))[:, None] * e2 + 0.25 * _unit(Bt - B))
    vol = cp['volume']
    m1, m2 = _perp(dp, rng), _perp(dp, rng)
    lam = rng.uniform(0.02, 0.06, (n, 2))
    pha = rng.uniform(0, 2 * math.pi, (n, 2))
    v = np.maximum(u - l_sl[:, None], 0.0)
    Lg = float(cp['gravity_mm']) * 1e-3 * 1.2
    droop = (np.minimum(v / Lg, 1.6) ** 2)[..., None] * np.array([0, 0, -1.0]) * 0.6
    mea = float(vol['meander']) * (np.sin(2 * math.pi * v / lam[:, :1] + pha[:, :1])[..., None] * m1[:, None]
                                   + np.sin(2 * math.pi * v / lam[:, 1:] + pha[:, 1:])[..., None] * m2[:, None])
    droop = droop * float(vol.get('gravity_scale', 1.0))
    wig = float(cp.get('wiggle', 0.0))                                   # clump-scale meander (6-15 mm)
    if wig > 0:
        w1, w2 = _perp(dp, rng), _perp(dp, rng)
        lw = rng.uniform(*(np.asarray(cp.get('wiggle_mm', [6.0, 15.0])) * 1e-3), (n, 2))
        pw = rng.uniform(0, 2 * math.pi, (n, 2))
        mea = mea + wig * (np.sin(2 * math.pi * v / lw[:, :1] + pw[:, :1])[..., None] * w1[:, None]
                           + np.sin(2 * math.pi * v / lw[:, 1:] + pw[:, 1:])[..., None] * w2[:, None])
    ab = float(vol.get('arc_bend', 0.0))                                 # free coils fold back into the ball
    arc = (v / np.maximum(U_free[:, None], 1e-6))[..., None] * (_perp(dp, rng) * (ab * rng.uniform(0.3, 1.0, n))[:, None])[:, None]
    base = _tip_hook(np.broadcast_to(dp[:, None], v.shape + (3,)), dp, v, U_free / 1.5, vol, cp, rng)
    dd = _unit(base + droop + mea + arc)
    free = (u > l_sl[:, None])[..., None]
    step = np.concatenate([np.zeros((n, 1, 3)), dd[:, 1:] * du[:, None, None]], 1) * free
    Cf = Bt[:, None] + np.cumsum(step, 1)
    C = np.where(free, Cf, C)
    decu = 1 - ss(0.0, zone_m[:, None], u)
    C = keep_out(C, field, frame, clr=(0.0008 - (exc[:, None] + 0.0008) * decu)[:, 2:], skip=2)
    return C, du, l_sl, {'B': B, 'normal': dB, 'radius_m': rb, 'slick_mm_p50': round(1e3 * float(np.median(l_sl)), 1)}


def _slerp(a, b, om, t):
    so = np.sin(om)[:, None, None]
    tt = t[None, :, None]
    oo = om[:, None, None]
    w0 = np.where(so > 1e-6, np.sin((1 - tt) * oo) / np.maximum(so, 1e-9), 1 - tt)
    w1 = np.where(so > 1e-6, np.sin(tt * oo) / np.maximum(so, 1e-9), tt)
    return _unit(w0 * a[:, None] + w1 * b[:, None])


# --------------------------------------------------------------------------------------------- clump coils
SHAPES = ('circle', 'ellipse', 'lame')


def clump_coils(n, M, du, cp, rng, slick_end=None):
    """Per clump, on its centre-line grid: theta (n, M), R (n, M) [m], A envelope (n, M), shape tables (n, J),
    pitch p (n, M) [m] and the clump draws. slick_end (n,) for the puff: low-amplitude, stretched coil before it."""
    u = np.arange(M)[None, :] * du[:, None]
    Rm, Rs = cp['radius_mm']
    pm, ps = cp['pitch_mm']
    R0 = Rm * 1e-3 * np.exp(Rs * rng.standard_normal(n))
    if cp.get('shrinkage') is not None:                         # pitch from the asked shrinkage: e = p / sqrt((2 pi R)^2 + p^2)
        e = float(np.clip(1.0 - float(cp['shrinkage']), 0.05, 0.98))
        p0 = e * 2 * math.pi * R0 / math.sqrt(1 - e * e) * np.exp(0.5 * ps * rng.standard_normal(n))
    else:
        p0 = pm * 1e-3 * np.exp(ps * rng.standard_normal(n))
    sg = float(cp['per_curl_sigma'])
    lamR = (rng.uniform(1.0, 2.5, (n, 3)) * p0[:, None])
    lamP = (rng.uniform(1.0, 2.5, (n, 3)) * p0[:, None])
    Ru = R0[:, None] * np.exp(sg * smooth_noise(u, lamR, rng.uniform(0, 2 * math.pi, (n, 3))))
    pu = p0[:, None] * np.exp(sg * smooth_noise(u, lamP, rng.uniform(0, 2 * math.pi, (n, 3))))
    h0 = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    rs = cp['root_straight_mm']
    u_root = rng.uniform(rs[0], rs[1], n) * 1e-3
    A = ss(u_root[:, None], u_root[:, None] + 0.75 * p0[:, None], u)
    U = du * (M - 1)
    rate = float(cp['switchbacks_per_100mm']) / 0.1
    h = np.ones((n, M)) * h0[:, None]
    n_sb = rng.poisson(rate * U)
    sb_pos = []
    for i in range(n):
        lo = (slick_end[i] if slick_end is not None else 0.0) + u_root[i] + 2 * p0[i]
        k = int(n_sb[i])
        if k == 0 or U[i] - lo < 4 * p0[i]:
            sb_pos.append([])
            continue
        pos = np.sort(rng.uniform(lo, U[i] - p0[i], k))
        tau = rng.uniform(0.6, 1.2, k) * p0[i]
        for q, ta in zip(pos, tau):
            h[i] *= np.tanh((u[i] - q) / ta)
        sb_pos.append([round(float(x) * 1e3, 2) for x in pos])
    A = A * (0.3 + 0.7 * np.abs(h))
    ps_ = np.ones((n, M))
    if slick_end is not None:
        pf = cp['puff']
        wv = ss(slick_end[:, None], slick_end[:, None] + 0.006, u)
        A = A * (float(pf['slick_amp']) + (1 - float(pf['slick_amp'])) * wv)
        ps_ = float(pf['slick_pitch_scale']) + (1 - float(pf['slick_pitch_scale'])) * wv
    dth = 2 * math.pi * h / (pu * ps_)
    theta = rng.uniform(0, 2 * math.pi, n)[:, None] + np.concatenate([np.zeros((n, 1)), np.cumsum(0.5 * (dth[:, 1:] + dth[:, :-1]) * du[:, None], 1)], 1)
    # per-period shape tables (Pixar: a cross-section shape per curl cycle, dominant-shape probability U)
    sh = cp['shapes']
    J = 512
    dom = SHAPES.index(sh['dominant'])
    others = [i for i in range(3) if i != dom]
    code = np.where(rng.random((n, J)) < float(sh['U']), dom, np.array(others)[rng.integers(0, 2, (n, J))])
    asp = rng.uniform(*sh['ellipse_aspect'], (n, J))
    lame = rng.uniform(*sh['lame_n'], (n, J))
    rot = rng.uniform(0, math.pi, (n, J))
    turns = np.abs(np.diff(theta, axis=1)).sum(1) / (2 * math.pi)
    rec = {'R_mm_p10_50_90': [round(1e3 * float(np.percentile(R0, q)), 3) for q in (10, 50, 90)],
           'pitch_mm_p10_50_90': [round(1e3 * float(np.percentile(p0, q)), 3) for q in (10, 50, 90)],
           'switchbacks_mean': round(float(np.mean([len(s) for s in sb_pos])), 3),
           'turns_p50': round(float(np.median(turns)), 2)}
    return {'theta': theta, 'R': Ru, 'A': A, 'p': pu * ps_, 'code': code, 'asp': asp, 'lame': lame, 'rot': rot,
            'R0': R0, 'p0': p0, 'h': h, 'J': J, 'sb': sb_pos}, rec


def shape2d(t, code, asp, lame, rot):
    """Unit cross-section of one curl period at angle t: circle, ellipse (aspect, normalised to mean radius ~1),
    Lame (|x|^n + |y|^n = 1, rounded square: zig-zag corners), each rotated by rot."""
    c, s = np.cos(t), np.sin(t)
    x = np.where(code == 0, c, np.where(code == 1, c * 2 / (1 + asp), np.sign(c) * np.abs(c) ** (2 / lame) / 1.08))
    y = np.where(code == 0, s, np.where(code == 1, s * 2 * asp / (1 + asp), np.sign(s) * np.abs(s) ** (2 / lame) / 1.08))
    cr, sr = np.cos(rot), np.sin(rot)
    return x * cr - y * sr, x * sr + y * cr


# --------------------------------------------------------------------------------------------- members
def _gather(A, flat, w):
    """Linear interpolation of grid rows: A (n_c, M, ...) flattened rows at flat indices (n, K) with weights w."""
    Af = A.reshape((-1,) + A.shape[2:])
    a0, a1 = Af[flat], Af[flat + 1]
    if A.ndim == 3:
        w = w[..., None]
    return a0 + w * (a1 - a0)


def shape2d_fast(t, code, asp, lame, rot):
    """shape2d with the power only where the code is Lame (float32)."""
    c, s = np.cos(t), np.sin(t)
    x, y = c.copy(), s.copy()
    m = code == 1
    if m.any():
        k = 2 / (1 + asp[m])
        x[m] = c[m] * k
        y[m] = s[m] * k * asp[m]
    m = code == 2
    if m.any():
        e = 2 / lame[m]
        x[m] = np.sign(c[m]) * np.abs(c[m]) ** e / 1.08
        y[m] = np.sign(s[m]) * np.abs(s[m]) ** e / 1.08
    cr, sr = np.cos(rot), np.sin(rot)
    return x * cr - y * sr, x * sr + y * cr


def _members(u, Lc, mem, cl, CC, NN, BB, TT, du_c, slick_end=None):
    """Positions (n, K, 3) of the member strands at centre-line parameters u (n, K) (see the module docstring).
    float32 inside (positions ~0.3 m keep ~3e-8 m resolution; phases ~300 rad keep ~4e-5 rad)."""
    f32 = np.float32
    cid = mem['cid']
    M = CC.shape[1]
    u = u.astype(f32)
    jf = u / du_c[cid][:, None].astype(f32)
    j0 = np.clip(np.floor(jf).astype(np.int64), 0, M - 2)
    w_ = np.clip(jf - j0, 0, 1).astype(f32)
    flat = cid[:, None] * M + j0
    C = _gather(CC, flat, w_)
    T = _unit(_gather(TT, flat, w_))
    N = _gather(NN, flat, w_)
    N = _unit(N - (N * T).sum(-1, keepdims=True) * T)
    B = np.cross(T, N)
    th_c = _gather(cl['theta'], flat, w_)
    Rc = _gather(cl['R'], flat, w_)
    A = _gather(cl['A'], flat, w_)
    # lock weight (phase locking) and its release at fly-away tips
    L0 = mem['lock_len'][:, None].astype(f32)
    start = f32(0.0) if slick_end is None else slick_end[cid][:, None].astype(f32)
    w = mem['lock'][:, None].astype(f32) * ss(start, start + L0, u).astype(f32)
    tfr = u / np.maximum(Lc[:, None], 1e-9).astype(f32)
    fly = mem['fly']
    if fly.any():
        s0 = mem['fly_s0'][:, None].astype(f32)
        rel = (ss(s0, 1.0, tfr) * fly[:, None]).astype(f32)
        w = w * (1 - rel)
    else:
        rel = np.zeros_like(u)
    # phase and radius
    kink = mem['kink'][:, None].astype(f32) * smooth_noise(u, mem['k_lam'].astype(f32), mem['k_ph'].astype(f32))
    th = th_c + (1 - w) * (mem['delta'][:, None].astype(f32) + mem['dk'][:, None].astype(f32) * u) + kink
    J = cl['J']
    tp = th / f32(2 * math.pi)
    per = np.floor(tp).astype(np.int64)
    f = tp - per
    rows = cid[:, None] * J
    ji = rows + per % J
    m_skip = mem['skip'].astype(f32).ravel()[np.arange(len(cid))[:, None] * mem['skip'].shape[1] + per % mem['skip'].shape[1]]
    skip = 1 + (m_skip - 1) * np.sin(f32(math.pi) * f) ** 2
    r = A * Rc * (w + (1 - w) * mem['rho'][:, None].astype(f32)) * skip
    r = r * (1 + 0.6 * rel * mem['stray'][:, None].astype(f32))
    code, asp, lame, rot = (cl['code'].ravel(), cl['asp'].ravel(), cl['lame'].ravel(), cl['rot'].ravel())
    x, y = shape2d_fast(th, code[ji], asp[ji], lame[ji], rot[ji])
    bl = ss(0.8, 1.0, f).astype(f32)
    m = bl > 0
    if m.any():                                                          # blend into the next period's shape
        jn = (rows + (per + 1) % J)[m]
        x1, y1 = shape2d_fast(th[m], code[jn], asp[jn], lame[jn], rot[jn])
        x[m] = (1 - bl[m]) * x[m] + bl[m] * x1
        y[m] = (1 - bl[m]) * y[m] + bl[m] * y1
    # root offset in the clump frame, converging over the lock length (puff: over the slick part to the band)
    o = mem['off'].astype(f32)                                           # (n, 3): components on (T0, N0, B0)
    if slick_end is None:
        conv = (1 - np.minimum(mem['lock'][:, None] + 0.1, 1.0) * ss(0.0, mem['conv_len'][:, None], u)).astype(f32)
    else:
        conv = (1 - ss(0.0, slick_end[cid][:, None] + 0.003, u)).astype(f32)
    # bundle offset (members wander inside the ringlet) and frizz (fibre scale, growing to the tip)
    bs = mem['bundle'][:, None].astype(f32) * Rc * A * w
    g1 = smooth_noise(u, mem['b_lam'][:, :2].astype(f32), mem['b_ph'][:, :2].astype(f32))
    g2 = smooth_noise(u, mem['b_lam'][:, 2:].astype(f32), mem['b_ph'][:, 2:].astype(f32))
    fa = mem['frizz'][:, None].astype(f32) * (0.25 + 0.75 * tfr) * (1 + 2.0 * rel * mem['stray'][:, None].astype(f32))
    fl, fp = mem['f_lam'].astype(f32), mem['f_ph'].astype(f32)
    kn = r * x + bs * g1 + fa * smooth_noise(u, fl[:, 0:2], fp[:, 0:2]) + conv * o[:, None, 1]
    kb = r * y + bs * g2 + fa * smooth_noise(u, fl[:, 2:4], fp[:, 2:4]) + conv * o[:, None, 2]
    if 'drift' in mem and float(np.max(mem['drift'])) > 0:
        # round 3 (type 4: no ropes): each member's own coil axis drifts slowly away from the clump line (wavelength
        # 12-35 mm, up to drift_mm, after the first 8-25 mm), so type-4 clumps open into an interlocked mass of
        # single coils instead of persistent ringlet ropes whose ends read as radial spikes [I]
        st = f32(0.0) if slick_end is None else slick_end[cid][:, None].astype(f32)
        dw = (mem['drift'][:, None].astype(f32) * ss(st + 0.008, st + 0.025, u).astype(f32))
        dl, dp_ = mem['d_lam'].astype(f32), mem['d_ph'].astype(f32)
        kn = kn + dw * smooth_noise(u, dl[:, 0:2], dp_[:, 0:2])
        kb = kb + dw * smooth_noise(u, dl[:, 2:4], dp_[:, 2:4])
    kt = 0.5 * fa * smooth_noise(u, fl[:, 4:6], fp[:, 4:6]) + conv * o[:, None, 0]
    X = C + kn[..., None] * N + kb[..., None] * B + kt[..., None] * T
    # fly-away lift (outward from the head centre) at released tips
    if fly.any():
        out = _unit(C - mem['centre'].astype(f32))
        X = X + (mem['lift'][:, None].astype(f32) * rel ** 1.5)[..., None] * out
    return X


def _draw_members(cid, roots, clump_root, frames0, cp, rng, centre):
    n = len(cid)
    T0, N0, B0 = frames0
    d = roots - clump_root[cid]
    off = np.stack([(d * T0[cid]).sum(1), (d * N0[cid]).sum(1), (d * B0[cid]).sum(1)], 1)
    lk = cp['lock']
    lam_lock = np.clip(float(lk['strength']) * (1 + 0.1 * rng.standard_normal(n)), 0.0, 1.0)
    lock_len = rng.uniform(*lk['length_mm'], n) * 1e-3
    fl, st = cp['flyaways'], cp['strays']
    fly = rng.random(n) < float(fl['share'])
    stray = rng.random(n) < float(st['share'])
    fly = fly | stray
    lift = np.where(stray, float(st['lift_mm']), float(fl['lift_mm'])) * 1e-3 * rng.uniform(0.4, 1.0, n)
    rho_skip = float(cp['skip_rho'])
    Jm = 64
    sk = np.ones((n, Jm))
    on = rng.random((n, Jm)) < rho_skip
    wide = rng.random((n, Jm)) < 0.6
    sk[on & wide] = rng.uniform(1.5, 2.3, int((on & wide).sum()))
    sk[on & ~wide] = rng.uniform(0.3, 0.6, int((on & ~wide).sum()))
    p0 = cp['pitch_mm'][0] * 1e-3
    return {'cid': cid, 'off': off, 'lock': lam_lock, 'lock_len': lock_len, 'conv_len': lock_len * 1.2,
            'delta': rng.uniform(-math.pi, math.pi, n),
            'dk': 2 * math.pi / p0 * 0.12 * rng.standard_normal(n),
            'rho': np.exp(0.15 * rng.standard_normal(n)),
            'kink': float(cp['kink']) * np.exp(0.2 * rng.standard_normal(n)),
            'k_lam': rng.uniform(0.5, 1.2, (n, 3)) * p0, 'k_ph': rng.uniform(0, 2 * math.pi, (n, 3)),
            'skip': sk, 'bundle': float(cp['bundle']) * rng.uniform(0.5, 1.3, n),
            'b_lam': rng.uniform(4, 10, (n, 4)) * p0, 'b_ph': rng.uniform(0, 2 * math.pi, (n, 4)),
            'frizz': float(cp['frizz_mm']) * 1e-3 * rng.uniform(0.5, 1.3, n),
            'f_lam': rng.uniform(0.002, 0.006, (n, 6)), 'f_ph': rng.uniform(0, 2 * math.pi, (n, 6)),
            'drift': float(cp.get('drift_mm', 0.0)) * 1e-3 * rng.uniform(0.5, 1.2, n),
            'd_lam': rng.uniform(0.012, 0.035, (n, 4)), 'd_ph': rng.uniform(0, 2 * math.pi, (n, 4)),
            'fly': fly, 'stray': stray.astype(np.float64), 'fly_s0': rng.uniform(*fl['start'], n), 'lift': lift,
            'centre': np.asarray(centre, np.float64)}


def _sub(mem, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(mem['cid']) else v)
            for k, v in mem.items()}


# --------------------------------------------------------------------------------------------- the generator
def generate(roots, normals, frame, field, coil, log=print):
    """The coil groom on fixed scalp roots. roots/normals (S, 3) on the head (world, metres); frame = hairfit.head_frame
    dict (or sphere_frame); field = HeadField. Returns (P (S', K, 3) float32, info, record); info['keep'] = the indices
    of the input roots that were used (decimate < 1 keeps a seeded subset)."""
    t0 = time.time()
    cp = resolve(coil)
    seed = int(cp['seed'])
    rng = np.random.default_rng([seed, 2024])
    roots = np.asarray(roots, np.float64)
    normals = _unit(np.asarray(normals, np.float64))
    f = float(cp['decimate'])
    keep = np.arange(len(roots))
    if f < 1.0:
        keep = np.sort(rng.choice(len(roots), int(round(f * len(roots))), replace=False))
        roots, normals = roots[keep], normals[keep]
    S = len(roots)
    rec = {'coil': cp, 'strands': int(S)}
    # clumps (Voronoi on the roots)
    kmin, kmax = cp['clump_k']
    k_mean = 0.5 * (kmin + kmax)
    n_c = max(1, int(round(S / k_mean)))
    seeds = rng.choice(S, n_c, replace=False)
    h = math.sqrt(k_mean / (float(cp['density_cm2']) * 1e4 * f)) * 2.0
    cid = _nearest_seed(roots, roots[seeds], h)
    cnt = np.bincount(cid, minlength=n_c)
    crc = np.zeros((n_c, 3))
    np.add.at(crc, cid, roots)
    crc /= np.maximum(cnt, 1)[:, None]
    rc = roots[seeds].copy()
    nc = np.zeros((n_c, 3))
    np.add.at(nc, cid, normals)
    nc = _unit(np.where(cnt[:, None] > 0, nc, normals[seeds]))
    rec['clumps'] = {'n': int(n_c), 'members_p10_50_90': [int(np.percentile(cnt[cnt > 0], q)) for q in (10, 50, 90)]}
    gc = growth_dirs(rc, nc, frame)
    # stretched lengths: style cut profile per clump; members jitter around it
    L_cl = _length_profile(rc, frame, float(cp['length_mm']) * 1e-3, cp['length_profile'], rng)
    L_i = L_cl[cid] * np.exp(0.04 * rng.standard_normal(S))
    Pi, stand = packing(cp)
    if cp['volume'].get('stand_up') is not None:
        stand = float(cp['volume']['stand_up'])
    rec['packing'] = {'Pi': round(Pi, 3), 'stand_up': round(stand, 3)}
    # extension estimate of the clump coil (for the centre-line length; strands are cut by arc length later)
    Rm, pm = cp['radius_mm'][0] * 1e-3, cp['pitch_mm'][0] * 1e-3
    if cp.get('shrinkage') is not None:
        e_est = 1 - float(cp['shrinkage'])
    else:
        e_est = pm / math.sqrt((2 * math.pi * Rm) ** 2 + pm ** 2)
    e_est = e_est / (1 + 0.5 * float(cp['kink']) ** 2)
    rec['extension_estimate'] = round(e_est, 3)
    du_target = 0.5e-3
    is_puff = cp['style'] == 'puff'
    # centre lines: one pass over all clumps (their grid is coarse: <= 0.5 mm)
    if is_puff:
        U_free_c = np.maximum(L_cl - 0.12, 0.02) * e_est * 1.6           # refined below from the slick length
        # slick length first (cheap call with few points) to split the length into slick + free parts
        _, _, l_sl, _ = centrelines_puff(rc, nc, np.full(n_c, 0.01), 8, cp, frame, field, np.random.default_rng([seed, 5]))
        ext_sl = float(cp['puff']['slick_extension'])
        U_free_c = np.maximum(L_cl * 1.08 - l_sl / ext_sl, 0.015) * e_est * 1.5
        U_tot = l_sl + U_free_c
    else:
        U_tot = L_cl * 1.08 * e_est * 1.5 + 0.002
    M = int(min(max(np.ceil(U_tot.max() / du_target) + 1, 24), 1600))
    crng = np.random.default_rng([seed, 31])
    if is_puff:
        CC, du_c, slick_end, band = centrelines_puff(rc, nc, U_free_c, M, cp, frame, field, crng)
        rec['puff'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in band.items()}
        TT, NN, BB = ptf(CC)
        cl, crec = clump_coils(n_c, M, du_c, cp, np.random.default_rng([seed, 47]), slick_end)
    else:
        # clump coils first: the centre-line clearance follows the coil envelope A R (1 + bundle), so the line leaves
        # the scalp at the exit angle instead of jumping to the full clearance (no straight root fans)
        cl, crec = clump_coils(n_c, M, U_tot / (M - 1), cp, np.random.default_rng([seed, 47]), None)
        clr = 0.0006 + (cl['A'] * cl['R'])[:, 1:] * (1 + float(cp['bundle'])) * 1.2
        # next to the root the height map (outermost radius per bin, dilated) lies above a sloped scalp by up to a few
        # mm: allow ROOT_SLACK below it over the first ROOT_ZONE of the line (the Blender layer's exact BVH push owns
        # the root zone), else the line jumps off the root (straight fans, zig-zags)
        exc_c = np.maximum(0.0, -field.clearance(rc))                  # root depth below the map (ears, nape)
        wz = ss(0.0, (ROOT_ZONE + 3.0 * exc_c)[:, None], (np.arange(1, M)[None, :] * (U_tot / (M - 1))[:, None]))
        clr = clr * wz - np.maximum(ROOT_SLACK, exc_c + 0.0005)[:, None] * (1 - wz)
        CC, du_c = centrelines_free(rc, nc, gc, U_tot, M, cp, frame, field, crng, stand, clr=clr)
        slick_end, band = None, None
        TT, NN, BB = ptf(CC)
    rec['clump_coil'] = crec
    CC, TT, NN, BB = (x.astype(np.float32) for x in (CC, TT, NN, BB))
    for k in ('theta', 'R', 'A', 'asp', 'lame', 'rot'):
        cl[k] = cl[k].astype(np.float32)
    rec['t_centrelines_s'] = round(time.time() - t0, 2)
    # members
    mem = _draw_members(cid, roots, rc, (TT[:, 0], NN[:, 0], BB[:, 0]), cp, np.random.default_rng([seed, 59]),
                        frame['centre'])
    U_mem = np.minimum(U_tot[cid], (L_i * e_est * 1.25 + (0 if slick_end is None else slick_end[cid])))
    L_nom = np.minimum(U_mem, L_i * e_est + (0 if slick_end is None else slick_end[cid]))
    ppt = int(cp['points_per_turn'])
    # sampling budget (phase-equalised points): Phi_i(u) = |theta_c| accumulated on the clump grid + a_i u, a_i = the
    # member's own phase rate (pitch difference, kink) + a floor that keeps the spacing <= 1 mm on straight parts;
    # points are placed at equal steps of Phi, so every coil turn gets the same number of points (note 2.1 Delta rule)
    # (turns of tiny amplitude, e.g. the puff's laid part, weigh less: their shape is sub-pixel)
    Aw = np.clip(0.5 * (cl['A'][:, 1:] + cl['A'][:, :-1]), 0.25, 1.0)
    Phi_c = np.concatenate([np.zeros((n_c, 1)), np.cumsum(np.abs(np.diff(cl['theta'], axis=1)) * Aw, 1)], 1)
    a_rate = (np.abs(mem['dk']) + 0.5 * mem['kink'] * 2 * math.pi / mem['k_lam'].mean(1)
              + 2 * math.pi / (ppt * 1.0e-3))
    ug_c = np.arange(M)[None, :] * du_c[:, None]

    def budget(sl):
        return Phi_c[cid[sl]] + a_rate[sl, None] * ug_c[cid[sl]], ug_c[cid[sl]]

    def need_at(sl, uend):
        G, ug = budget(sl)
        jf = uend / du_c[cid[sl]]
        j0 = np.clip(np.floor(jf).astype(int), 0, M - 2)
        w = np.clip(jf - j0, 0, 1)
        r_ = np.arange(len(G))
        return G[r_, j0] + w * (G[r_, j0 + 1] - G[r_, j0])
    chunk = int(cp['chunk'])
    # pass 1 (fine: 1.6 x the points rule on the phase budget) over [0, U_mem]: where the arc reaches the stretched
    # length (u_cut) and the strand's own tangent-turning budget T(u) = sum of turning angles + floor x u
    ppt1 = 1.3 * ppt
    tot1 = np.concatenate([need_at(slice(a, min(S, a + chunk)), U_mem[a:a + chunk]) for a in range(0, S, chunk)])
    K1 = int(min(max(np.percentile(tot1 / (2 * math.pi) * ppt1 + 2, 99.5), 32), 2400))
    u_cut = np.empty(S)
    floor = 2 * math.pi / (ppt * 1.0e-3)
    UU1 = np.empty((S, K1), np.float32)
    TB1 = np.empty((S, K1), np.float32)
    tend = np.empty(S)
    short = 0
    for a in range(0, S, chunk):
        sl = slice(a, min(S, a + chunk))
        ms = _sub(mem, np.arange(sl.start, sl.stop))
        G, ug = budget(sl)
        uu = _u_from_budget(G, ug, np.linspace(0, 1, K1)[None, :] * tot1[sl, None])
        X = _members(uu, L_nom[sl], ms, cl, CC, NN, BB, TT, du_c, slick_end)
        s = arclen(X)
        Lt = L_i[sl][:, None]
        j = np.clip((s < Lt).sum(1), 1, K1 - 1)
        r_ = np.arange(len(X))
        s0, s1 = s[r_, j - 1], s[r_, j]
        w = np.clip((L_i[sl] - s0) / np.maximum(s1 - s0, 1e-12), 0, 1)
        uc = uu[r_, j - 1] + w * (uu[r_, j] - uu[r_, j - 1])
        over = s[:, -1] < L_i[sl]
        uc[over] = U_mem[sl][over]
        short += int(over.sum())
        u_cut[sl] = uc
        t = _unit(np.diff(X, axis=1))
        ang = np.arccos(np.clip((t[:, 1:] * t[:, :-1]).sum(-1), -1, 1))
        ang = np.concatenate([np.zeros((len(X), 1)), 0.5 * ang[:, :1], 0.5 * (ang[:, 1:] + ang[:, :-1]), 0.5 * ang[:, -1:]], 1)
        ang = 0.5 * (ang[:, 1:] + ang[:, :-1])                                  # per segment
        tb = np.concatenate([np.zeros((len(X), 1)), np.cumsum(ang + floor * np.diff(uu, axis=1), 1)], 1)
        UU1[sl], TB1[sl] = uu, tb
        jf = np.clip((uu < uc[:, None]).sum(1), 1, K1 - 1)
        wt = np.clip((uc - uu[r_, jf - 1]) / np.maximum(uu[r_, jf] - uu[r_, jf - 1], 1e-12), 0, 1)
        tend[sl] = tb[r_, jf - 1] + wt * (tb[r_, jf] - tb[r_, jf - 1])
    # final points: equal steps of the turning budget -> every segment turns by about the same angle, so a full turn
    # of the tangent gets ~points_per_turn points everywhere (corners of Lame curls included)
    need = tend / (2 * math.pi) * ppt + 2
    K = int(min(max(np.percentile(need, 99.7), 16), int(cp['max_points'])))
    rec['points'] = {'K': K, 'K_pass1': K1, 'need_p50_p99_max': [int(np.percentile(need, 50)), int(np.percentile(need, 99)),
                                                                 int(need.max())], 'points_per_turn_target': ppt,
                     'strands_over_K': int((need > K).sum()), 'strands_short_of_length': int(short)}
    P = np.empty((S, K, 3), np.float32)
    for a in range(0, S, chunk):
        sl = slice(a, min(S, a + chunk))
        ms = _sub(mem, np.arange(sl.start, sl.stop))
        uu = _u_from_budget(TB1[sl].astype(np.float64), UU1[sl].astype(np.float64),
                            np.linspace(0, 1, K)[None, :] * tend[sl, None])
        P[sl] = _members(uu, L_nom[sl], ms, cl, CC, NN, BB, TT, du_c, slick_end).astype(np.float32)
    del UU1, TB1
    P[:, 0] = roots.astype(np.float32)
    sP = np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=-1), 1)                     # arc length at points 1..K-1
    exc_s = np.maximum(0.0, -field.clearance(roots.astype(np.float64)))
    zone_s = (ROOT_ZONE + 3.0 * exc_s + (0.01 if band is not None else 0.0))[:, None]
    wz = ss(0.0, zone_s, sP)
    Y, moved = field.push(P[:, 1:].reshape(-1, 3).astype(np.float64),
                          (0.0004 * wz - np.maximum(ROOT_SLACK, exc_s + 0.0005)[:, None] * (1 - wz)).reshape(-1))
    rec['root_excess_mm_p50_p99_max'] = [round(1e3 * float(np.percentile(exc_s, q)), 2) for q in (50, 99)] + [
        round(1e3 * float(exc_s.max()), 2)]
    P[:, 1:] = Y.reshape(S, K - 1, 3).astype(np.float32)
    rec['field_push_share'] = round(float(moved.mean()), 5)
    P, nface = face_cut(P, frame)
    rec['face_cut_strands'] = int(nface)
    rec['t_total_s'] = round(time.time() - t0, 2)
    Lr = arclen(P[:2000].astype(np.float64))[:, -1]
    rec['stretched_length_mm_p10_50_90'] = [round(1e3 * float(np.percentile(L_i, q)), 1) for q in (10, 50, 90)]
    rec['arc_vs_target_p50'] = round(float(np.median(Lr / L_i[:2000])), 4)
    info = {'cut': ~mem['stray'].astype(bool), 'rscale': np.ones(S), 'fly': mem['fly'], 'stray': mem['stray'].astype(bool),
            'clump': cid, 'u_cut': u_cut, 'L': L_i, 'keep': keep, 'need': np.minimum(need, K).astype(np.float32),
            'root_zone': zone_s[:, 0].astype(np.float32)}
    if band is not None:
        info['band'] = band
    return P, info, rec


def face_cut(P, frame, margin=0.004):
    """A strand that enters the face box (in front of the brow plane + 15 mm, below brow + margin, within 0.95 of
    the face half width; the centre-line keep_out's box) is cut where it first enters and resampled to K points:
    coily hair is springy and does not hang over the eyes; the cut end stays blunt. Returns (P, strands cut)."""
    zb = float(frame['brow'][2]) + margin
    yb = float(frame['brow'][1]) + 0.015
    X = P[:, 2:]
    face = (X[..., 2] < zb) & (X[..., 1] < yb) & (np.abs(X[..., 0] - frame['x_mid']) < 0.95 * frame['half_width'])
    hit = np.nonzero(face.any(1))[0]
    if not len(hit):
        return P, 0
    K = P.shape[1]
    for i in hit:
        j = int(np.argmax(face[i])) + 2                                  # first point inside
        Q = P[i, :max(j, 2)].astype(np.float64)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
        t = np.linspace(0, s[-1], K)
        P[i] = np.stack([np.interp(t, s, Q[:, d]) for d in range(3)], 1).astype(np.float32)
    return P, len(hit)


def _u_from_budget(G, ug, targets):
    """Row-wise inverse of the increasing budget G (n, M) sampled at ug (n, M): u where G reaches targets (n, K)."""
    n, M = G.shape
    off = (np.arange(n) * (float(G.max()) + 1.0))[:, None]
    pos = np.searchsorted((G + off).ravel(), (targets + off).ravel(), side='right').reshape(targets.shape)
    j = np.clip(pos - (np.arange(n) * M)[:, None] - 1, 0, M - 2)
    g0, g1 = np.take_along_axis(G, j, 1), np.take_along_axis(G, j + 1, 1)
    u0, u1 = np.take_along_axis(ug, j, 1), np.take_along_axis(ug, j + 1, 1)
    w = np.clip((targets - g0) / np.maximum(g1 - g0, 1e-12), 0, 1)
    return u0 + w * (u1 - u0)


def coil_short(X, radius, pitch, rng, ppt=12, ramp=0.0015):
    """Short coily vellus / edge hairs: a helix of radius ~radius and pitch ~pitch (+-25 %) about each base polyline
    X (n, k, 3) in its transport frames, resampled so a turn has >= ppt points. Returns (n, K, 3)."""
    X = np.asarray(X, np.float64)
    n = len(X)
    L = arclen(X)[:, -1]
    K = int(min(max(np.ceil(L.max() / (pitch * 0.75) * ppt) + 2, 8), 400))
    s = np.linspace(0, 1, K)[None, :] * L[:, None]
    from_ = arclen(X)
    Y = np.empty((n, K, 3))
    for d in range(3):
        Y[:, :, d] = np.array([np.interp(s[i], from_[i], X[i, :, d]) for i in range(n)])
    T, N, B = ptf(Y)
    rr = radius * np.exp(0.25 * rng.standard_normal(n))[:, None] * ss(0.0, ramp, s)
    pp = pitch * np.exp(0.25 * rng.standard_normal(n))[:, None]
    th = np.where(rng.random(n) < 0.5, 1, -1)[:, None] * 2 * math.pi * s / pp + rng.uniform(0, 6.3, (n, 1))
    return Y + (rr * np.cos(th))[..., None] * N + (rr * np.sin(th))[..., None] * B
