"""H1 strand-hair fitting, pure numpy (no bpy): the geometry half of the groom_hair / measure_hair tools. chargen,
2026-11-09. Written for milestone H1 (h1/README_plan.md); tested locally on the neutral ICT head and the 4-style DiffLocks
sample (h1/test_hairfit.py). Nothing here renders or opens an image.

Frames. Blender world frame of ict_head.blend: x to the subject's left, -y = where the face looks, z up. Strand arrays are
(S, K, 3) float32/64, point 0 = root.

What lives here (each step is a plain function with a parameter dict and a JSON-able record, so an agent can call it and
the trajectory can store it):
  head_frame       landmarks -> brow, subnasale, facial third, scalp sphere centre (as harness/hairtools.head_frame,
                   plus the sphere)
  chart            azimuth theta (0 = front, + toward the subject's left) and elevation phi about the scalp centre
  measure_hairline front-midline hairline height in facial thirds above the brows, temple heights, the hairline curve
  hairline_warp    move roots on the scalp so the front hairline lands at a target height: elevation remap toward the
                   crown in the front sector, every strand turned rigidly about the scalp centre with its root, density
                   kept by thinning
  scale_length / cap_length / cut_below    trims and the shoulder cap
  curl_overlay     a helix about each strand's centre line (the procedural coil generator for type 3c-4c textures)
  thin             density < 1: a seeded strand subset (radius compensation is the caller's)
  StarProfile      a star-shaped body proxy (neck, shoulders, garment) about a vertical axis: R(z, psi) = outermost
                   surface radius; inside test, push-out (radial or up, the shorter), support height below a point
  retarget_body    hair that rested on the SMPL-X shoulders is moved onto ours (vertical offset of the two shoulder tops,
                   ramped in below the jaw, carried down each strand)
  relax            follow-the-leader length restore + body collision, a few rounds (root pinned)
  bind_roots / pose_strands   each strand rides its root's head triangle (barycentric) from the neutral to a posed frame
  qa_*             numeric checks: penetration, floating runs over the shoulders, loft (cap index), root attachment
"""
import math

import numpy as np

LMK_BROW = (19, 24)
LMK_SUBNASALE = 33
LMK_EARS = (0, 16)


# ----------------------------------------------------------------------------------------------------- helpers
def _unit(v, eps=1e-12):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0 + 1e-300), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def arclen(P):
    """(S, K, 3) -> cumulative arc length (S, K) starting at 0."""
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    return np.concatenate([np.zeros((len(P), 1)), np.cumsum(seg, 1)], 1)


def resample_arclen(P, s_new):
    """Resample every strand at arc lengths s_new (S, M) (each row increasing, within [0, L_i])."""
    S, K, _ = P.shape
    s = arclen(P)
    out = np.empty((S, s_new.shape[1], 3), np.float64)
    for d in range(3):           # vectorised piecewise-linear interpolation, one strand per row
        idx = np.clip(np.array([np.searchsorted(s[i], s_new[i], side='right') for i in range(S)]) - 1, 0, K - 2)
        s0 = np.take_along_axis(s, idx, 1)
        s1 = np.take_along_axis(s, idx + 1, 1)
        w = np.where(s1 > s0, (s_new - s0) / np.maximum(s1 - s0, 1e-12), 0.0)
        p0 = np.take_along_axis(P[:, :, d], idx, 1)
        p1 = np.take_along_axis(P[:, :, d], idx + 1, 1)
        out[:, :, d] = p0 + w * (p1 - p0)
    return out


def _searchsorted_rows(s, q):
    """Row-wise searchsorted (right) for s (S, K) increasing and q (S, M): vectorised by offsetting rows."""
    S, K = s.shape
    off = (np.arange(S) * (np.nanmax(s) + 1.0 + np.nanmax(np.abs(q)) + 1.0))[:, None]
    flat = (s + off).ravel()
    pos = np.searchsorted(flat, (q + off).ravel(), side='right').reshape(q.shape)
    return pos - (np.arange(S) * K)[:, None]


def resample_arclen_fast(P, s_new):
    S, K, _ = P.shape
    s = arclen(P)
    idx = np.clip(_searchsorted_rows(s, s_new) - 1, 0, K - 2)
    s0 = np.take_along_axis(s, idx, 1)
    s1 = np.take_along_axis(s, idx + 1, 1)
    w = np.where(s1 > s0, (s_new - s0) / np.maximum(s1 - s0, 1e-12), 0.0)[..., None]
    i3 = np.repeat(idx[..., None], 3, 2)
    p0 = np.take_along_axis(P, i3, 1)
    p1 = np.take_along_axis(P, i3 + 1, 1)
    return p0 + w * (p1 - p0)


def rotate_about(P, c, axis, ang):
    """Rodrigues: rotate each strand's points (S, K, 3) about the point c by ang (S,) around unit axis (S, 3)."""
    X = P - c
    k = axis[:, None, :]
    ca, sa = np.cos(ang)[:, None, None], np.sin(ang)[:, None, None]
    kx = np.cross(np.broadcast_to(k, X.shape), X)
    kd = (X * k).sum(-1, keepdims=True)
    return c + X * ca + kx * sa + k * kd * (1 - ca)


# --------------------------------------------------------------------------------------------------- head frame
def fit_sphere(P):
    A = np.c_[2 * P, np.ones(len(P))]
    x = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
    return x[:3], float(np.sqrt(x[3] + x[:3] @ x[:3]))


def head_frame(V, lm68, n_head=14062):
    """V: head vertices (world), lm68: the 68 calibrated landmark vertex ids. Returns brow, subnasale, ear_mid, third
    (hairtools.head_frame), the scalp sphere (fitted to head vertices above the brows), the midline x and the chin."""
    V = np.asarray(V, np.float64)
    L = V[np.asarray(lm68)]
    brow = L[list(LMK_BROW)].mean(0)
    sub = L[LMK_SUBNASALE]
    third = float(brow[2] - sub[2])
    Vh = V[:n_head]
    up = Vh[Vh[:, 2] > brow[2] + 0.3 * third]
    c, R = fit_sphere(up)
    return {'brow': brow, 'subnasale': sub, 'ear_mid': L[list(LMK_EARS)].mean(0), 'third': third,
            'chin': L[8], 'x_mid': float(L[27:36, 0].mean()), 'centre': c, 'radius': R,
            'half_width': float(abs(L[16, 0] - L[0, 0]) / 2)}


def chart(X, c):
    """Azimuth theta (rad; 0 = front (-y), + toward +x) and elevation phi (rad) of points about the centre c."""
    d = np.asarray(X, np.float64) - c
    r = np.linalg.norm(d, axis=-1)
    th = np.arctan2(d[..., 0], -d[..., 1])
    ph = np.arcsin(np.clip(d[..., 2] / np.maximum(r, 1e-12), -1, 1))
    return th, ph, r


def from_chart(th, ph, r, c):
    return c + np.stack([r * np.cos(ph) * np.sin(th), -r * np.cos(ph) * np.cos(th), r * np.sin(ph)], -1)


# ----------------------------------------------------------------------------------------------- hairline
def measure_hairline(roots, frame, strip=0.010, q=2.0, n_bins=37, sector_deg=95.0):
    """Hairline of a set of roots.
    thirds_mid: (z of the q-th percentile of the front-midline roots (|x - x_mid| < strip, in front of the scalp
    centre) - brow z) / facial third, as hairtools' `front` parameter. temple_thirds_L/R the same at azimuth +-40 deg
    (bins 30-50 deg). curve: per azimuth bin (-sector..sector) the q-th percentile elevation of the roots (rad), used by
    hairline_warp. Returns a JSON-able dict (+ '_curve' arrays)."""
    R = np.asarray(roots, np.float64)
    c = frame['centre']
    th, ph, _ = chart(R, c)
    front = (np.abs(R[:, 0] - frame['x_mid']) < strip) & (R[:, 1] < c[1])
    out = {'n_roots': int(len(R)), 'n_front_mid': int(front.sum())}
    if front.sum() >= 5:
        z = float(np.percentile(R[front, 2], q))
        out['z_mid'] = round(z, 5)
        out['thirds_mid'] = round((z - float(frame['brow'][2])) / frame['third'], 4)
    else:
        out['thirds_mid'] = None
    for side, sgn in (('L', 1), ('R', -1)):
        m = (sgn * np.degrees(th) > 30) & (sgn * np.degrees(th) < 50)
        if m.sum() >= 5:
            z = float(np.percentile(R[m, 2], q))
            out[f'temple_thirds_{side}'] = round((z - float(frame['brow'][2])) / frame['third'], 4)
    edges = np.linspace(-math.radians(sector_deg), math.radians(sector_deg), n_bins + 1)
    cen = 0.5 * (edges[1:] + edges[:-1])
    curve = np.full(n_bins, np.nan)
    b = np.digitize(th, edges) - 1
    for i in range(n_bins):
        m = b == i
        if m.sum() >= 8:
            curve[i] = np.percentile(ph[m], q)
    good = np.isfinite(curve)
    if good.sum() >= 2:
        curve = np.interp(cen, cen[good], curve[good])
        k = np.array([1, 2, 3, 2, 1], float)
        k /= k.sum()
        curve = np.convolve(np.pad(curve, 2, mode='edge'), k, mode='valid')   # light smoothing, keeps the shape
    out['_curve'] = (cen, curve)
    return out


def target_curve(cen, curve, d_mid, temple=0.0, peak=0.0, sector=(40.0, 95.0)):
    """Target hairline elevations per azimuth bin: the measured curve lifted by d_mid (rad) in the front sector (full
    to +-sector[0] deg, fading to 0 at +-sector[1] deg), plus a temple recession bump (rad, centred at +-42 deg, width 14
    deg) and a widow's peak (rad, negative lift at 0 deg, width 7 deg)."""
    a = np.degrees(np.abs(cen))
    w = 1.0 - smoothstep(sector[0], sector[1], a)
    t = curve + d_mid * w
    t = t + temple * np.exp(-0.5 * ((a - 42.0) / 14.0) ** 2)
    t = t - peak * np.exp(-0.5 * (a / 7.0) ** 2)
    return t


def hairline_warp(P, frame, V_head, target_thirds, temple_thirds=0.0, peak_thirds=0.0, keep_density=True, seed=0,
                  phi_top=None, max_lift_thirds=0.9):
    """Move the front hairline of strands P (S, K, 3) to target_thirds (facial thirds above the brows, midline).
    Elevation remap about the scalp centre: phi' = phi_top - (phi_top - phi) * k(theta), k = (phi_top - target) /
    (phi_top - current) per azimuth (the crown and everything behind +-95 deg stay put), every strand turned rigidly
    about the centre so its root follows. The root is NOT yet on the skin: the caller snaps it (BVH in Blender,
    Surface in numpy). With keep_density the front band, which the remap compresses, is thinned back to its old root
    density (seeded); lowering the hairline spreads roots and cannot add strands (recorded).
    Returns (P', keep (S,) bool, record)."""
    P = np.asarray(P, np.float64)
    c = frame['centre']
    m0 = measure_hairline(P[:, 0], frame)
    rec = {'before': {k: v for k, v in m0.items() if not k.startswith('_')}, 'target_thirds': float(target_thirds),
           'temple_thirds': float(temple_thirds), 'peak_thirds': float(peak_thirds)}
    if m0['thirds_mid'] is None:
        rec['skipped'] = 'no front-midline roots (no fringe hairline to move)'
        return P, np.ones(len(P), bool), rec
    lift = float(target_thirds) - m0['thirds_mid']
    if abs(lift) > max_lift_thirds:
        rec['clipped_lift_thirds'] = lift
        lift = math.copysign(max_lift_thirds, lift)
    # target z at the midline -> elevation of the head surface there (front midline vertices of the head)
    Vh = np.asarray(V_head, np.float64)
    mid = (np.abs(Vh[:, 0] - frame['x_mid']) < 0.006) & (Vh[:, 1] < c[1])
    z_t = float(frame['brow'][2]) + (m0['thirds_mid'] + lift) * frame['third']
    z_0 = float(m0['z_mid'])

    def elev_at(z):
        cand = Vh[mid]
        j = np.argmin(np.abs(cand[:, 2] - z))
        return float(chart(cand[j][None], c)[1][0])
    d_mid = elev_at(z_t) - elev_at(z_0)
    cen, curve = m0['_curve']
    to_rad = lambda thirds: thirds * frame['third'] / max(frame['radius'], 1e-6)   # noqa: E731  (arc ~ height)
    tgt = target_curve(cen, curve, d_mid, temple=to_rad(temple_thirds), peak=to_rad(peak_thirds))
    th, ph, r = chart(P[:, 0], c)
    top = math.radians(89.0) if phi_top is None else phi_top
    cur_i = np.interp(th, cen, curve, left=np.nan, right=np.nan)
    tgt_i = np.interp(th, cen, tgt, left=np.nan, right=np.nan)
    k = np.where(np.isfinite(cur_i), (top - tgt_i) / np.maximum(top - cur_i, 1e-3), 1.0)
    k = np.clip(k, 0.3, 1.6)
    k = np.where(ph < top, k, 1.0)
    ph2 = np.minimum(top - (top - ph) * k, top)
    u = _unit(P[:, 0] - c)
    u2 = _unit(from_chart(th, ph2, np.ones_like(r), c) - c)
    axis = np.cross(u, u2)
    sn = np.linalg.norm(axis, axis=1)
    ang = np.arctan2(sn, (u * u2).sum(1))
    axis = np.where(sn[:, None] > 1e-12, axis / np.maximum(sn, 1e-12)[:, None], np.array([1.0, 0, 0]))
    moved = ang > 1e-6
    Q = P.copy()
    if moved.any():
        Q[moved] = rotate_about(P[moved], c, axis[moved], ang[moved])
    keep = np.ones(len(P), bool)
    if keep_density:
        jac = k * np.cos(ph2) / np.maximum(np.cos(ph), 1e-6)        # new area / old area per root (<1 = compressed)
        pk = np.clip(jac, 0.0, 1.0)
        keep = np.random.default_rng(seed).random(len(P)) < pk
        rec['thinned_strands'] = int((~keep).sum())
        rec['spread_strands_jac_gt_1'] = int((jac > 1.02).sum())
    rec['lift_thirds'] = round(lift, 4)
    rec['lift_rad_mid'] = round(float(d_mid), 5)
    rec['rotation_deg_median_moved'] = round(float(np.degrees(np.median(ang[moved]))), 3) if moved.any() else 0.0
    rec['rotation_deg_max'] = round(float(np.degrees(ang.max())), 3)
    rec['strands_moved'] = int(moved.sum())
    return Q, keep, rec


# ------------------------------------------------------------------------------------------------- length, cut
def scale_length(P, s, gravity_extend=0.5):
    """s <= 1: cut every strand to s x its length (points resampled along the kept part, same count). s > 1 (at most
    1.3): the tip is continued along a blend of its last direction and gravity (straight, no curl; relax afterwards)."""
    P = np.asarray(P, np.float64)
    S, K, _ = P.shape
    sl = arclen(P)
    L = sl[:, -1]
    if s <= 1.0:
        return resample_arclen_fast(P, np.linspace(0, 1, K)[None, :] * (s * L)[:, None])
    s = min(float(s), 1.3)
    ext = (s - 1.0) * L
    d = _unit(_unit(P[:, -1] - P[:, -2]) * (1 - gravity_extend) + np.array([0, 0, -1.0]) * gravity_extend)
    tipK = max(2, K // 4)
    Pe = P[:, -1:, :] + d[:, None, :] * (ext[:, None, None] * np.linspace(0, 1, tipK + 1)[None, 1:, None])
    Q = np.concatenate([P, Pe], 1)
    return resample_arclen_fast(Q, np.linspace(0, 1, K)[None, :] * arclen(Q)[:, -1:])


def sine_stretch(amp, wavelength, window=0.025, n_wl=12, per_wl=96):
    """Median chord/arc over `window` (m) of arc length on a planar sine of amplitude amp and wavelength (m): H0's
    stretch25 measure applied to the extension's wave, so the wave can be matched to a style's measured stretch."""
    x = np.linspace(0, n_wl * wavelength, n_wl * per_wl + 1)
    y = amp * np.sin(2 * math.pi * x / wavelength)
    X = np.stack([x, y], 1)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])
    st = np.arange(0.0, s[-1] - window, window / 8)
    a = np.stack([np.interp(st, s, X[:, 0]), np.interp(st, s, X[:, 1])], 1)
    b = np.stack([np.interp(st + window, s, X[:, 0]), np.interp(st + window, s, X[:, 1])], 1)
    return float(np.median(np.linalg.norm(b - a, axis=1) / window))


def wave_stats(P, n=600, seed=0, ds=0.0005, sigma=0.008, band=(0.004, 0.08), min_len=0.06, return_samples=False):
    """The style's own wave along its strands (coordinator 2026-11-09, dev856 crimp): per sampled strand (arc length
    >= min_len), positions resampled every ds, the lateral offset from a Gaussian-smoothed centre line (sigma) on the
    strand's main lateral axis, its spectral peak in `band` (period, m) and amplitude (sqrt 2 x std, divided by the
    smoothing's response 1 - exp(-2 pi^2 sigma^2 / period^2) at that period). Returns {} when fewer than 30 strands
    qualify, else period p10/p50/p90 (m), amplitude p50 (m), slope p50 (2 pi amp / period) and the count;
    return_samples adds the per-strand pairs ('samples_period_m', 'samples_amp_m'; rev. 5d wave_rule v3 draws them)."""
    P = np.asarray(P, np.float64)
    S = len(P)
    rng = np.random.default_rng(seed)
    ix = rng.choice(S, min(n, S), replace=False)
    per, amp = [], []
    w = int(4 * sigma / ds)
    g = np.exp(-0.5 * (np.arange(-w, w + 1) * ds / sigma) ** 2)
    g /= g.sum()
    for q in P[ix]:
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if s[-1] < min_len:
            continue
        t = np.arange(0.0, s[-1], ds)
        X = np.stack([np.interp(t, s, q[:, j]) for j in range(3)], 1)
        C = np.stack([np.convolve(np.pad(X[:, j], (w, w), mode='edge'), g, 'valid') for j in range(3)], 1)
        D = (X - C)[w:-w]
        if len(D) < 64:
            continue
        D = D - D.mean(0)
        y = D @ np.linalg.svd(D, full_matrices=False)[2][0]
        F = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
        f = np.fft.rfftfreq(len(y), ds)
        ok = (f > 1.0 / band[1]) & (f < 1.0 / band[0])
        if not ok.any() or F[ok].max() <= 0:
            continue
        lam = 1.0 / f[np.argmax(np.where(ok, F, 0))]
        resp = 1 - math.exp(-2 * math.pi ** 2 * sigma ** 2 / lam ** 2)
        per.append(lam)
        amp.append(math.sqrt(2) * float(y.std()) / max(resp, 0.05))
    if len(per) < 30:
        return {}
    per, amp = np.array(per), np.array(amp)
    out = {'period_m_p10_p50_p90': [float(x) for x in np.percentile(per, [10, 50, 90])], 'amp_m_p50': float(np.median(amp)),
           'slope_p50': float(np.median(2 * math.pi * amp / per)), 'n': int(len(per))}
    if return_samples:
        out['samples_period_m'], out['samples_amp_m'] = per, amp
    return out


def wave_amp_for_stretch(stretch, wavelength, window=0.025):
    """Amplitude (m) of a planar sine of this wavelength whose stretch over `window` equals `stretch` (bisection on
    the falling branch; 0 for stretch >= 0.995; the branch minimum if the stretch is below what this wavelength can
    reach)."""
    if stretch >= 0.995:
        return 0.0
    # stretch(A) falls from 1 to a minimum and rises again (a large wave puts a short window on a nearly straight
    # flank), so bisect only on the falling branch, below the grid minimum
    grid = np.linspace(0.0, 0.6 * wavelength, 61)
    vals = [sine_stretch(g, wavelength, window) for g in grid]
    hi = float(grid[int(np.argmin(vals))])
    lo = 0.0
    if min(vals) > stretch:
        return hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if sine_stretch(mid, wavelength, window) > stretch:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def extend_length(P, frame, top_m, side_m=None, nape_m=None, fringe='keep', bend_m=0.04, gravity=1.0,
                  wave_amp_m=0.0, wave_len_m=0.05, wave_clump_m=0.015, plane_sd_deg=25.0, jitter=0.08, points=64,
                  layer_min=0.002, steps=48, head_prof=None, head_offset=0.003, seed=0, wave_rule='v1'):
    """Long hair from a shorter style (coordinator option (a), 2026-11-09; an agent tool, recorded per person). Each
    strand shorter than its target is continued from its tip:
      target per root as layered_cut's chart (crown top_m, sides side_m, nape nape_m; default one length) with a
      seeded +-jitter; front roots (|theta| < 25 deg, fading by 55 deg) keep their own length when fringe='keep'
      (no fringe grown over the eyes);
      the continuation starts along the tip's tangent and turns toward gravity with bend length bend_m
      (direction = unit((1 - w) d + w g), w = 1 - exp(-step / bend_m)), sliding over the scalp sphere at the tip's
      own layer (>= layer_min) above the sphere's centre height; below it, with head_prof (a StarProfile of the
      head, ears and neck about the head's vertical axis), points inside R(z, psi) + head_offset move out radially, so
      long hair falls outside the ears and jaw (the head push and the per-image drape/relax handle the rest);
      wave (types 2-3): a sine of wave_amp_m / wave_len_m added side to side across the hair surface (the plane of
      the tangent and the outward direction, rotated per clump by N(0, plane_sd_deg)), phase shared within clumps of
      ~wave_clump_m and ramped in over one wavelength from the junction, then the strand is cut back to its target
      length (a wave shortens the reach, as real wavy hair does);
      all strands are resampled to max(K, points) points (uniform count).
    wave_rule 'v2' (coordinator 2026-11-09: regular zigzag crimp on dev856, a 21 mm-period style extended with a
      25 mm / 4.1 mm wave = slope 1.03, 46 deg, in phase over 15 mm clumps of ~270 strands, at 8 points per period):
      the style's own wave is measured (wave_stats); the extension's wavelength is the style's period p50 when the
      style has one in 10-60 mm, else wave_len_m; the amplitude is capped so the slope 2 pi A / lambda is at most the
      style's own slope p50 (and 0.6, 31 deg); per clump the amplitude is x U(0.7, 1.3) and the wavelength x
      U(0.85, 1.15) (v1: 0.9-1.1, amplitude fixed), phase U(0, 2 pi) per clump + 0.3 rad per strand as v1; the point
      count is raised so the shortest wave (style period p10, extension 0.85 lambda) gets >= 10 points per period
      (capped at 192 points).
    wave_rule 'v3' (rev. 5d, coordinator 2026-11-09: no shared wave; rev. 5e, 2026-11-10: the planner extends
      straight styles only): the style's own waves are measured per strand (wave_stats samples:
      period and amplitude of ~600 strands >= 60 mm); every extended strand draws its own donor pair (period clipped
      to 10-80 mm, amplitude capped at slope 2 pi A / lambda <= 0.6, both counted), its own phase U(0, 2 pi) and its
      own plane rotation N(0, plane_sd_deg); nothing is shared between strands (no clumps). wave_amp_m / wave_len_m
      are ignored; fewer than 30 measured strands -> no wave (recorded). Points are raised to >= 10 per period at the
      donors' period p10 (capped at 192).
    Returns (P', record)."""
    P = np.asarray(P, np.float64)
    S, K, _ = P.shape
    wrec = {}
    if wave_rule == 'v2':
        ws = wave_stats(P, seed=seed + 101)
        lam_style = (ws.get('period_m_p10_p50_p90') or [None, None])[1]
        if lam_style is not None and 0.01 <= lam_style <= 0.06 and wave_amp_m > 0:
            wave_len_m = lam_style
        cap = min(0.6, ws.get('slope_p50', 0.6) or 0.6)
        a_in = wave_amp_m
        wave_amp_m = min(wave_amp_m, cap * wave_len_m / (2 * math.pi))
        lam_min = min([x for x in [(ws.get('period_m_p10_p50_p90') or [None])[0],
                                   0.85 * wave_len_m if wave_amp_m > 0 else None] if x] or [1.0])
        L_out = max(float(top_m), float(side_m or top_m), float(nape_m or top_m)) * (1 + 2.5 * jitter)
        need = int(math.ceil(10 * L_out / max(lam_min, 1e-3))) + 1
        points = int(min(max(int(points or K), need), 192))
        wrec = {'wave_rule': 'v2', 'style_wave': {k: (round(v * 1e3, 2) if isinstance(v, float) and k != 'slope_p50'
                                                      else ([round(1e3 * x, 1) for x in v] if isinstance(v, list) else
                                                            (round(v, 3) if isinstance(v, float) else v)))
                                                  for k, v in ws.items()},
                'wave_amp_mm_in': round(a_in * 1e3, 2), 'slope_cap': round(cap, 3),
                'points_needed_10ppp': need}
    v3 = None
    if wave_rule == 'v3':
        ws = wave_stats(P, seed=seed + 101, return_samples=True)
        if ws.get('n', 0) >= 30:
            lam_s = np.clip(ws['samples_period_m'], 0.010, 0.080)
            amp_s = np.minimum(ws['samples_amp_m'], 0.6 * lam_s / (2 * math.pi))
            v3 = (lam_s, amp_s)
            L_out = max(float(top_m), float(side_m or top_m), float(nape_m or top_m)) * (1 + 2.5 * jitter)
            need = int(math.ceil(10 * L_out / max(float(np.percentile(lam_s, 10)), 1e-3))) + 1
            points = int(min(max(int(points or K), need), 192))
            wave_amp_m = float(np.median(amp_s))
            wave_len_m = float(np.median(lam_s))
            wrec = {'wave_rule': 'v3', 'style_wave': {
                'period_mm_p10_p50_p90': [round(1e3 * x, 1) for x in np.percentile(lam_s, [10, 50, 90])],
                'amp_mm_p10_p50_p90': [round(1e3 * x, 2) for x in np.percentile(amp_s, [10, 50, 90])],
                'slope_p50': round(float(np.median(2 * math.pi * amp_s / lam_s)), 3), 'n': int(ws['n']),
                'period_clipped': int(np.sum((ws['samples_period_m'] < 0.010) | (ws['samples_period_m'] > 0.080))),
                'amp_capped': int(np.sum(ws['samples_amp_m'] > amp_s + 1e-12))},
                'points_needed_10ppp': need, 'shared': 'none (per-strand donor, phase, plane)'}
        else:
            wave_amp_m = 0.0
            wrec = {'wave_rule': 'v3', 'style_wave': {'n': int(ws.get('n', 0))}, 'note': 'fewer than 30 measured strands: no wave'}
    side_m = top_m if side_m is None else side_m
    nape_m = top_m if nape_m is None else nape_m
    c = np.asarray(frame['centre'], np.float64)
    R = float(frame['radius'])
    th, ph, _ = chart(P[:, 0], c)
    ph_ear = float(chart(np.asarray(frame['ear_mid'])[None], c)[1][0])
    u = smoothstep(ph_ear, math.radians(80.0), ph)
    b = smoothstep(math.radians(90.0), math.radians(150.0), np.abs(th))
    low = side_m * (1 - b) + nape_m * b
    Lt = low + (top_m - low) * u
    L = arclen(P)[:, -1]
    wf = np.zeros(S)
    if fringe == 'keep':
        wf = (1 - smoothstep(math.radians(25.0), math.radians(55.0), np.abs(th))) * (P[:, 0, 1] < c[1])
    rng = np.random.default_rng(seed)
    Lt = Lt * (1 + jitter * rng.standard_normal(S).clip(-2.5, 2.5))
    Lt = Lt * (1 - wf) + L * wf
    ext = np.maximum(Lt - L, 0.0)
    ix = np.nonzero(ext > 1e-3)[0]
    Kout = max(K, int(points or K))
    out = resample_arclen_fast(P, np.linspace(0, 1, Kout)[None, :] * L[:, None])
    rec = {'top_m': round(top_m, 4), 'side_m': round(side_m, 4), 'nape_m': round(nape_m, 4), 'fringe': fringe,
           'bend_mm': round(bend_m * 1e3, 1), 'gravity': gravity, 'wave_amp_mm': round(wave_amp_m * 1e3, 2),
           'wave_len_mm': round(wave_len_m * 1e3, 1), 'jitter': jitter, 'points': Kout,
           'strands_extended': int(len(ix)), 'share_extended': round(len(ix) / max(S, 1), 4), **wrec}
    if not len(ix):
        return out, rec
    n = len(ix)
    dl = ext[ix] / steps
    p = P[ix, -1].copy()
    d = _unit(P[ix, -1] - P[ix, -2])
    lay = np.maximum(np.linalg.norm(p - c, axis=1) - R, layer_min)
    g = np.array([0.0, 0.0, -1.0]) * min(max(gravity, 0.0), 1.0) + d * (1 - min(max(gravity, 0.0), 1.0))
    E = np.empty((n, steps, 3))
    w = (1 - np.exp(-dl / max(bend_m, 1e-4)))[:, None]
    for k in range(steps):
        d = _unit((1 - w) * d + w * g)
        q = p + d * dl[:, None]
        r = q - c
        rn = np.linalg.norm(r, axis=1)
        ins = (rn < R + lay) & (q[:, 2] > c[2])
        if ins.any():
            q[ins] = c + r[ins] / rn[ins, None] * (R + lay[ins, None])
        if head_prof is not None:
            rr, psi = head_prof._polar(q)
            Rh = head_prof.radius_at(q[:, 2], psi)
            hin = np.isfinite(Rh) & (rr < Rh + head_offset) & (q[:, 2] <= c[2])
            if hin.any():
                dd = np.stack([np.sin(psi[hin]), -np.cos(psi[hin])], -1)
                q[hin, :2] = head_prof.ax + dd * (Rh[hin] + head_offset)[:, None]
        d = _unit(q - p)
        p = q
        E[:, k] = p
    Q = np.concatenate([P[ix], E], 1)
    if wave_amp_m > 0:
        sQ = arclen(Q)
        s_from = np.maximum(sQ - L[ix, None], 0.0)                        # arc length past the old tip
        T = _unit(np.gradient(Q, axis=1))
        outw = _unit(Q - c)
        side = _unit(np.cross(T, outw))
        nrm = _unit(np.cross(side, T))
        if v3 is not None:
            # rev. 5d: every strand its own donor wave, phase and plane (no clump, no shared wave)
            don = rng.integers(len(v3[0]), size=n)
            lam, amp_c = v3[0][don], v3[1][don]
            phc = rng.uniform(0, 2 * math.pi, n)
            rot = np.radians(plane_sd_deg) * rng.standard_normal(n)
        else:
            lab = clump_labels(P[ix, 0], max(1, int(round(scalp_area(P[ix, 0], frame) / wave_clump_m ** 2))), seed + 3)
            nl = lab.max() + 1
            phc = rng.uniform(0, 2 * math.pi, nl)[lab] + 0.3 * rng.standard_normal(n)
            rot = np.radians(plane_sd_deg) * rng.standard_normal(nl)[lab]
        if v3 is not None:
            pass
        elif wave_rule == 'v2':
            lam = wave_len_m * rng.uniform(0.85, 1.15, nl)[lab]
            amp_c = wave_amp_m * rng.uniform(0.7, 1.3, nl)[lab]
        else:
            lam = wave_len_m * rng.uniform(0.9, 1.1, nl)[lab]
            amp_c = np.full(n, wave_amp_m)
        dirw = np.cos(rot)[:, None, None] * side + np.sin(rot)[:, None, None] * nrm
        A = amp_c[:, None] * smoothstep(0.0, 1.0, s_from / lam[:, None])
        Q = Q + (A * np.sin(2 * math.pi * s_from / lam[:, None] + phc[:, None]))[..., None] * dirw
        sQ = arclen(Q)
        Lnew = np.minimum(sQ[:, -1], Lt[ix])
    else:
        Lnew = np.minimum(arclen(Q)[:, -1], Lt[ix])          # collision pushes lengthen steps: cut back to the target
    out[ix] = resample_arclen_fast(Q, np.linspace(0, 1, Kout)[None, :] * Lnew[:, None])
    Lf = arclen(out)[:, -1]
    rec.update(length_mm_before_p50_p90=[round(1e3 * float(np.percentile(L, q)), 1) for q in (50, 90)],
               length_mm_after_p50_p90=[round(1e3 * float(np.percentile(Lf, q)), 1) for q in (50, 90)],
               ext_mm_median=round(1e3 * float(np.median(ext[ix])), 1),
               tip_drop_mm_median=round(1e3 * float(np.median(P[ix, -1, 2] - out[ix, -1, 2])), 1))
    return out, rec


def cap_length(P, max_len, jitter=0.08, seed=0):
    """Blunt-ish cut: every strand at most max_len (m) of arc length, with a seeded +-jitter (relative) so the ends are
    uneven. Same point count."""
    P = np.asarray(P, np.float64)
    S, K, _ = P.shape
    L = arclen(P)[:, -1]
    rng = np.random.default_rng(seed)
    cap = max_len * (1 + jitter * rng.standard_normal(S).clip(-2.5, 2.5))
    newL = np.minimum(L, np.maximum(cap, 0.002))
    return resample_arclen_fast(P, np.linspace(0, 1, K)[None, :] * newL[:, None]), int((newL < L - 1e-6).sum())


def layered_cut(P, frame, top_m, side_m=None, nape_m=None, fringe_m=None, gamma=1.0, jitter=0.08, seed=0):
    """Layered (tapered) cut: the length a strand keeps depends on where its root is, as a barber cuts, instead of one
    flat crop. Over the scalp chart (azimuth theta from the front, elevation phi about the scalp centre):
      u = smoothstep(phi_ear, phi_crown, phi)        0 at ear level, 1 at the crown
      b = smoothstep(90, 150 deg, |theta|)           0 at the sides, 1 at the nape
      L_low = side (1 - b) + nape b;  L = L_low + (top - L_low) u^gamma
      fringe (if given): front roots (|theta| < 25 deg full, fading by 55 deg) take fringe instead of L
    Each strand is cut to min(its length, L x (1 + jitter N(0,1))); never extended. Defaults side = 0.55 top, nape =
    0.4 top (a common short taper; Inference). Returns (P', record)."""
    P = np.asarray(P, np.float64)
    S, K, _ = P.shape
    side_m = 0.55 * top_m if side_m is None else side_m
    nape_m = 0.40 * top_m if nape_m is None else nape_m
    c = frame['centre']
    th, ph, _ = chart(P[:, 0], c)
    ph_ear = float(chart(np.asarray(frame['ear_mid'])[None], c)[1][0])
    u = smoothstep(ph_ear, math.radians(80.0), ph)
    b = smoothstep(math.radians(90.0), math.radians(150.0), np.abs(th))
    low = side_m * (1 - b) + nape_m * b
    Lt = low + (top_m - low) * np.power(u, gamma)
    if fringe_m is not None:
        wf = (1 - smoothstep(math.radians(25.0), math.radians(55.0), np.abs(th))) * (P[:, 0, 1] < c[1])
        Lt = Lt * (1 - wf) + fringe_m * wf
    rng = np.random.default_rng(seed)
    Lt = Lt * (1 + jitter * rng.standard_normal(S).clip(-2.5, 2.5))
    L = arclen(P)[:, -1]
    newL = np.minimum(L, np.maximum(Lt, 0.003))
    Q = resample_arclen_fast(P, np.linspace(0, 1, K)[None, :] * newL[:, None])
    reg = {'top': u > 0.8, 'side': (u < 0.3) & (b < 0.2), 'nape': (u < 0.3) & (b > 0.8)}
    rec = {'top_m': round(top_m, 4), 'side_m': round(side_m, 4), 'nape_m': round(nape_m, 4),
           'fringe_m': None if fringe_m is None else round(fringe_m, 4), 'gamma': gamma, 'jitter': jitter,
           'strands_cut': int((newL < L - 1e-6).sum()),
           'kept_median_mm': {k: (round(1e3 * float(np.median(newL[m])), 1) if m.any() else None) for k, m in reg.items()}}
    return Q, rec


def cut_below(P, z_cut, margin=0.0):
    """Cut each strand where it first drops below z_cut (scalar or callable of the points -> heights), keeping the
    point count. Used for the 'cap at the shoulders' policy. Returns (P', n_cut)."""
    P = np.asarray(P, np.float64)
    S, K, _ = P.shape
    zc = z_cut(P) if callable(z_cut) else np.full(P.shape[:2], float(z_cut))
    below = P[:, :, 2] < zc + margin
    below[:, :2] = False
    first = np.where(below.any(1), below.argmax(1), K)
    sl = arclen(P)
    Lk = np.where(first < K, np.take_along_axis(sl, np.clip(first - 1, 0, K - 1)[:, None], 1)[:, 0], sl[:, -1])
    Lk = np.maximum(Lk, 0.003)
    return resample_arclen_fast(P, np.linspace(0, 1, K)[None, :] * Lk[:, None]), int((first < K).sum())


def thin(n, density, seed=0):
    """Indices of a seeded strand subset of size round(density * n) (density <= 1)."""
    m = int(round(min(max(density, 0.0), 1.0) * n))
    return np.sort(np.random.default_rng(seed).choice(n, m, replace=False)) if m < n else np.arange(n)


# --------------------------------------------------------------------------------------------- curl overlay
def ptf(X):
    """Parallel-transport frames along polylines X (S, M, 3): tangents T, normals N, binormals B, each (S, M, 3)."""
    T = np.gradient(X, axis=1)
    T = _unit(T)
    S, M, _ = X.shape
    ref = np.where(np.abs(T[:, :1, 2:3]) < 0.9, np.array([0, 0, 1.0]), np.array([1.0, 0, 0]))
    N = np.empty_like(X)
    N[:, 0] = _unit(np.cross(T[:, 0], ref[:, 0]))
    for j in range(1, M):
        n = N[:, j - 1] - (N[:, j - 1] * T[:, j]).sum(1, keepdims=True) * T[:, j]
        N[:, j] = _unit(n)
    B = np.cross(T, N)
    return T, N, B


def curl_overlay(P, radius, pitch, seed=0, radius_jitter=0.25, pitch_jitter=0.2, start=0.003, clumps=0,
                 clump_share=0.6, pts_per_turn=8, max_points=192, min_points=None):
    """Coil each strand about its centre line: offset = r(s) (cos(2 pi s / p + a) N + sin(...) B) in parallel-transport
    frames, r ramping in over the first `start` metres. radius/pitch in metres; per-strand jitter (relative); with
    clumps > 0 the roots are grouped into that many clumps (nearest of a seeded subset) and a clump shares
    clump_share of its phase and radius draw, so neighbouring strands coil together. The centre line is kept, so the
    style's silhouette and extent stay the DiffLocks ones; arc length grows by sqrt(1 + (2 pi r / p)^2).
    Returns (P' (S, M, 3), record)."""
    P = np.asarray(P, np.float64)
    S, K, _ = P.shape
    rng = np.random.default_rng(seed)
    L = arclen(P)[:, -1]
    M = int(np.clip(math.ceil(float(np.percentile(L, 90)) / max(pitch, 1e-4) * pts_per_turn), min_points or K,
                    max_points))
    X = resample_arclen_fast(P, np.linspace(0, 1, M)[None, :] * L[:, None])
    T, N, B = ptf(X)
    s = np.linspace(0, 1, M)[None, :] * L[:, None]
    rr = radius * (1 + radius_jitter * rng.standard_normal(S).clip(-2, 2))
    pp = pitch * (1 + pitch_jitter * rng.standard_normal(S).clip(-2, 2))
    a0 = rng.uniform(0, 2 * math.pi, S)
    hand = np.where(rng.random(S) < 0.5, 1.0, -1.0)
    if clumps and clumps < S:
        cid = rng.choice(S, clumps, replace=False)
        roots = P[:, 0]
        lab = np.empty(S, int)
        for i0 in range(0, S, 4096):
            d2 = ((roots[i0:i0 + 4096, None, :] - roots[None, cid, :]) ** 2).sum(-1)
            lab[i0:i0 + 4096] = d2.argmin(1)
        cr = 1 + radius_jitter * rng.standard_normal(clumps).clip(-2, 2)
        ca = rng.uniform(0, 2 * math.pi, clumps)
        ch = np.where(rng.random(clumps) < 0.5, 1.0, -1.0)
        rr = (1 - clump_share) * rr + clump_share * radius * cr[lab]
        a0 = np.where(rng.random(S) < clump_share, ca[lab] + 0.3 * rng.standard_normal(S), a0)
        hand = np.where(rng.random(S) < clump_share, ch[lab], hand)
    ramp = smoothstep(0.0, max(start, 1e-5), s)
    ang = hand[:, None] * 2 * math.pi * s / np.maximum(pp, 1e-4)[:, None] + a0[:, None]
    off = (rr[:, None] * ramp)[..., None] * (np.cos(ang)[..., None] * N + np.sin(ang)[..., None] * B)
    Y = X + off
    rec = {'radius_mm': round(radius * 1e3, 3), 'pitch_mm': round(pitch * 1e3, 3), 'points_per_strand': M,
           'clumps': int(clumps), 'arc_gain_median': round(float(np.median(np.sqrt(1 + (2 * math.pi * rr / pp) ** 2))), 3)}
    return Y, rec


# ---------------------------------------------------------------------------------------- star-shaped body proxy
class StarProfile:
    """Body proxy below the jaw: R(z, psi) = outermost surface radius about a vertical axis at (ax, ay), from surface
    samples (neck skin, garment, or the SMPL-X body). psi = atan2(dx, -dy) (0 = front). Inside: r < R(z, psi).
    Built from points only (no ray casts), so it runs on any mesh's area samples."""

    def __init__(self, pts, axis_xy, z0, z1, dz=0.002, n_psi=180, fill=True):
        pts = np.asarray(pts, np.float64)
        self.ax = np.asarray(axis_xy, np.float64)
        self.z0, self.z1, self.dz, self.n_psi = float(z0), float(z1), float(dz), int(n_psi)
        self.nz = int(math.ceil((self.z1 - self.z0) / self.dz)) + 1
        R = np.full((self.nz, self.n_psi), np.nan)
        m = (pts[:, 2] >= self.z0) & (pts[:, 2] <= self.z1)
        q = pts[m]
        r, psi = self._polar(q)
        iz = np.clip(np.round((q[:, 2] - self.z0) / self.dz).astype(int), 0, self.nz - 1)
        ip = self._ipsi(psi)
        flat = iz * self.n_psi + ip
        Rf = np.full(self.nz * self.n_psi, -np.inf)
        np.maximum.at(Rf, flat, r)
        R = Rf.reshape(self.nz, self.n_psi)
        R[~np.isfinite(R)] = np.nan
        self.coverage = float(np.isfinite(R).mean())
        if fill:
            R = self._fill(R)
        self.R = R

    def _Rn(self):
        """R with NaN as -1 (never covers: r >= 0), computed once (R is fixed after __init__)."""
        if getattr(self, '_Rn_cache', None) is None:
            self._Rn_cache = np.nan_to_num(self.R, nan=-1.0)
        return self._Rn_cache

    def _suffix_max(self):
        """S[z, psi] = max over z' >= z of Rn: non-increasing in z, so {z: S >= r} is a prefix and its length is the
        index after the highest row with R >= r (top_at by binary search instead of an (n, nz) scan)."""
        if getattr(self, '_S_cache', None) is None:
            self._S_cache = np.maximum.accumulate(self._Rn()[::-1], axis=0)[::-1].copy()
        return self._S_cache

    def _polar(self, X):
        d = X[..., :2] - self.ax
        return np.hypot(d[..., 0], d[..., 1]), np.arctan2(d[..., 0], -d[..., 1])

    def _ipsi(self, psi):
        return np.mod(np.round((psi + math.pi) / (2 * math.pi) * self.n_psi).astype(int), self.n_psi)

    @staticmethod
    def _fill(R):
        """Gaps: interpolate along psi (circular) per height row; rows with fewer than 3 samples take the nearest
        filled row. Rows above the top of the data stay NaN (no body there)."""
        R = R.copy()
        nz, npsi = R.shape
        x = np.arange(npsi)
        good_rows = []
        for i in range(nz):
            g = np.isfinite(R[i])
            if g.sum() >= 3:
                xs = np.r_[x[g] - npsi, x[g], x[g] + npsi]
                ys = np.r_[R[i, g], R[i, g], R[i, g]]
                R[i] = np.interp(x, xs, ys)
                good_rows.append(i)
        if good_rows:
            good_rows = np.array(good_rows)
            for i in range(nz):
                if not np.isfinite(R[i]).all():
                    j = good_rows[np.argmin(np.abs(good_rows - i))]
                    if abs(j - i) <= 3:
                        R[i] = R[j]
        return R

    def radius_at(self, z, psi):
        """R at heights z and azimuths psi (arrays of one shape), bilinear in z, nearest in psi; NaN outside."""
        fz = (np.asarray(z) - self.z0) / self.dz
        i0 = np.floor(fz).astype(int)
        w = fz - i0
        ip = self._ipsi(np.asarray(psi))
        ok = (i0 >= 0) & (i0 < self.nz - 1)
        i0c = np.clip(i0, 0, self.nz - 2)
        a, b = self.R[i0c, ip], self.R[i0c + 1, ip]
        v = np.where(np.isfinite(a) & np.isfinite(b), a * (1 - w) + b * w, np.where(np.isfinite(a), a, b))
        return np.where(ok, v, np.nan)

    def support_top(self, X):
        """For points X (..., 3): the highest height z_s <= z with R(z_s, psi) >= r (the body surface directly below the
        point at its radius), or NaN if nothing is below. Vectorised over the profile's height rows."""
        X = np.asarray(X, np.float64)
        sh = X.shape[:-1]
        Xf = X.reshape(-1, 3)
        r, psi = self._polar(Xf)
        ip = self._ipsi(psi)
        col = self._Rn()[:, ip].T                                # (n, nz)
        zs = self.z0 + self.dz * np.arange(self.nz)
        okz = zs[None, :] <= Xf[:, 2:3] + 1e-9
        cover = col >= r[:, None]
        hit = cover & okz
        any_ = hit.any(1)
        last = self.nz - 1 - np.argmax(hit[:, ::-1], 1)
        top = np.where(any_, zs[last], np.nan)
        return top.reshape(sh)

    def top_at(self, X):
        """The body's top at each point's radius and azimuth, anywhere in the profile: the highest height with
        R(z, psi) >= r (the shoulder top for radii outside the neck), NaN if the column never reaches r. Unlike
        support_top it does not stop at the point's own height, so it also works for points inside the body."""
        X = np.asarray(X, np.float64)
        sh = X.shape[:-1]
        Xf = X.reshape(-1, 3)
        r, psi = self._polar(Xf)
        ip = self._ipsi(psi)
        out = np.full(len(Xf), np.nan)
        zs = self.z0 + self.dz * np.arange(self.nz)
        negS = -self._suffix_max()                               # non-decreasing in z per column
        order = np.argsort(ip, kind='stable')
        ips = ip[order]
        cuts = np.flatnonzero(np.diff(ips)) + 1
        for g in np.split(order, cuts):                          # one binary search per azimuth column
            if not len(g):
                continue
            k = np.searchsorted(negS[:, ip[g[0]]], -r[g], side='right')   # rows with S >= r (a prefix)
            out[g] = np.where(k > 0, zs[np.maximum(k - 1, 0)], np.nan)
        return out.reshape(sh)

    def inside_depth(self, X):
        """Penetration depth (m, > 0 inside): min of the radial and the upward way out. 0 outside or off the profile."""
        X = np.asarray(X, np.float64)
        r, psi = self._polar(X)
        R = self.radius_at(X[..., 2], psi)
        inside = np.isfinite(R) & (r < R)
        rad = np.where(inside, R - r, 0.0)
        up = np.zeros(inside.shape)
        if inside.any():                                         # the upward way out only where it is used
            up[inside] = self._up_escape(X[inside])
        return np.where(inside, np.minimum(rad, up), 0.0), np.where(rad <= up, 0, 1)

    def _up_escape(self, X):
        """Smallest dz >= 0 so that the point (same r, psi) lies outside: the first row above with R < r."""
        Xf = X.reshape(-1, 3)
        r, psi = self._polar(Xf)
        ip = self._ipsi(psi)
        col = self._Rn()[:, ip].T                                # (n, nz)
        zs = self.z0 + self.dz * np.arange(self.nz)
        above = zs[None, :] >= Xf[:, 2:3]
        free = (col < r[:, None]) & above
        anyf = free.any(1)
        first = np.argmax(free, 1)
        dz = np.where(anyf, zs[first] - Xf[:, 2], self.z1 - Xf[:, 2] + self.dz)
        return np.maximum(dz, 0.0).reshape(X.shape[:-1])

    def push_out(self, X, offset=0.001, chunk=200000):
        """Points inside the proxy moved out radially or straight up (whichever is shorter) to surface + offset."""
        X = np.array(X, np.float64)
        flat = X.reshape(-1, 3)
        moved = 0
        for s in range(0, len(flat), chunk):
            Y = flat[s:s + chunk]
            depth, how = self.inside_depth(Y)
            m = depth > 0
            if not m.any():
                continue
            r, psi = self._polar(Y[m])
            d = np.stack([np.sin(psi), -np.cos(psi)], -1)
            rad = how[m] == 0
            Ym = Y[m]
            Ym[rad, :2] = self.ax + d[rad] * (r[rad] + depth[m][rad] + offset)[:, None]
            Ym[~rad, 2] += depth[m][~rad] + offset
            Y[m] = Ym
            flat[s:s + chunk] = Y
            moved += int(m.sum())
        return flat.reshape(X.shape), moved


def profile_from_arrays(R, ax, z):
    """A StarProfile rebuilt from its saved arrays (groom._dump_start: R, axis, [z0, z1, dz, n_psi])."""
    p = StarProfile.__new__(StarProfile)
    p.ax = np.asarray(ax, np.float64)
    p.z0, p.z1, p.dz, p.n_psi = float(z[0]), float(z[1]), float(z[2]), int(z[3])
    p.R = np.asarray(R, np.float64)
    p.nz = p.R.shape[0]
    p.coverage = float(np.isfinite(p.R).mean())
    return p


def turn_angles(X):
    """Turn angle (deg) at every interior point, (S, K-2)."""
    d = np.diff(X, axis=1)
    d = d / np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-12)
    c = np.clip((d[:, 1:] * d[:, :-1]).sum(2), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def relax_contact(P, L0, prof, z_body, offset=0.0015, gap_max=0.012, pin=2, iters=12, settle=0.6, descend=-0.5,
                  max_drop=0.01, bend=0.0, turn_max_deg=90.0, guard_rounds=20, pbd_rounds=3, sweeps=4, bend_pbd=0.5,
                  settle_min=0.006):
    """Rev. 5c relax (coordinator 2026-11-09: 30 % of the judged people fell back on G1 body / G3; rework relax so hair
    rests on the shoulders and body with neither penetration nor floating: collision against the body proxy with a
    contact offset, then a smoothing pass that keeps segment lengths, no turn > 90 deg).
    Mobile points: from a strand's first point below z_body or inside the proxy on (and j >= pin); the root side is
    untouched. Each of
    `iters` rounds builds target positions and then rebuilds the mobile part from them with exact rest lengths:
      settle   a mobile point over the body (prof.support_top: the surface directly below, as qa_floating) whose
               segment is not descending steeply (dz/ds > descend, the QA's floating test) moves settle x of the way
               down to its target gap above that surface,
               g_t = gap_max (1 - exp(-g0 / gap_max)) of its gap g0 at entry: layers keep their order (outer hair rests
               on inner hair) and every gap ends below gap_max (12 mm; the QA calls > 15 mm floating); the drop is
               spread to the neighbours (max of itself and a 1-2-1 blur, 3 x) and capped at max_drop per round;
               gaps under settle_min (6 mm) + 1 mm are left alone (resting hair; also what keeps the active set small)
      drape    pbd_rounds x (sweeps Gauss-Seidel passes of the segment lengths and, stiffness bend_pbd, of the
               skip-one distances of the entry shape (bending: a compressed chain otherwise buckles into point-by-
               point folds; dumps: 68 % of dev720's strands), root side fixed; collide: targets
               inside the proxy go to the surface + offset, prof.push_out): a strand too short to reach a lower
               shoulder where it was slides outward and hangs instead of floating
      smooth   (bend > 0 only; default 0: on the synthetic shoulder tests it holds the arcs of excess length up
               as floating) segment directions bent toward their neighbours where they differ from the input's own
               bends (laplacian of the directions minus the input's)
      rebuild  each mobile segment = rest length x its smoothed direction, integrated from the last fixed point
               (no follow-the-leader fold: a direction is never reversed by an overshoot); a new point that lands in
               the proxy is pushed out and its segment turned back to rest length, so the chain slides over the body
    then the turn guard (any turn > turn_max_deg: both segment directions set to their mean, rebuilt; up to
    guard_rounds) and a last collide (no point left inside; segment lengths then off by that push only, recorded).
    Returns (P', record)."""
    X = np.array(P, np.float64)
    S, K, _ = X.shape
    L0 = np.asarray(L0, np.float64)
    below = X[..., 2] < z_body
    # rev. 5c: also from the first point inside the proxy (dumps: the G1-body points left were at the nape, 5-9 mm
    # above z_body, inside the neck proxy, which reaches the chin + 3 cm)
    dep = prof.inside_depth(X)[0]
    inside = np.nan_to_num(dep, nan=0.0) > 0
    mob = np.maximum.accumulate(below | inside, axis=1)
    mob[:, :pin] = False
    if not mob.any():
        return X, {'mode': 'contact', 'mobile_points': 0}
    rows = np.nonzero(mob.any(1))[0]
    Y = X[rows]
    M = mob[rows]
    L = L0[rows]
    n = len(rows)
    F = np.argmax(M, axis=1)                       # first mobile point (>= pin >= 1)
    MS = M[:, 1:]                                  # segment j (j -> j+1) is rebuilt iff point j+1 is mobile
    Tr = _unit(np.diff(Y, axis=1))
    LAP = 0.5 * (Tr[:, :-2] + Tr[:, 2:]) - Tr[:, 1:-1]
    W = M.astype(np.float64)
    cos_max = math.cos(math.radians(turn_max_deg))
    stats = {'settled_points': 0, 'pushed_points': 0, 'active_strand_rounds': 0}

    def rebuild(Yb, T, Ms, Ls, hit=True):
        """Mobile segments = rest length x direction T, root to tip; with hit, a new point that lands inside the
        proxy is pushed out and its segment turned back to rest length (twice), so the chain slides over the body
        instead of being pushed after the fact (which would stretch it)."""
        Z = Yb.copy()
        for j in range(K - 1):
            m = Ms[:, j]
            if not m.any():
                continue
            a0 = Z[m, j]
            c = a0 + Ls[m, j, None] * T[m, j]
            if hit:
                for rnd in range(3):
                    q = np.nonzero(c[:, 2] < prof.z1)[0]
                    if not len(q):
                        break
                    cq, _ = prof.push_out(c[q], offset=offset)
                    pv = cq - c[q]
                    hitq = np.linalg.norm(pv, axis=1) > 1e-9
                    if not hitq.any():
                        break
                    q, cq, pv = q[hitq], cq[hitq], pv[hitq]
                    if rnd == 0:
                        # slide: drop the segment's component into the surface (normal ~ the push direction), so
                        # the new direction turns by at most 90 deg from the wanted one and never doubles back
                        nrm = _unit(pv)
                        d = T[m, j][q]
                        dn = (d * nrm).sum(1, keepdims=True)
                        d2 = d - np.minimum(dn, 0.0) * nrm
                        ok = np.linalg.norm(d2, axis=1, keepdims=True) > 1e-3
                        d2 = _unit(np.where(ok, d2, nrm))
                        if j >= 1:             # never more than 90 deg from the segment before: slide that one
                            tp = _unit(a0[q] - Z[m, j - 1][q])
                            back = (d2 * tp).sum(1) < 0
                            if back.any():
                                tq = tp[back] - np.minimum((tp[back] * nrm[back]).sum(1, keepdims=True), 0.0) * nrm[back]
                                d2[back] = _unit(np.where(np.linalg.norm(tq, axis=1, keepdims=True) > 1e-3, tq, tp[back]))
                        c[q] = a0[q] + Ls[m, j][q, None] * d2
                    else:
                        c[q] = a0[q] + Ls[m, j][q, None] * _unit(cq - a0[q])
            Z[m, j + 1] = c
        return Z

    def collide(Z, Mb):
        m = Mb & (Z[..., 2] < prof.z1)
        if not m.any():
            return Z, 0
        Q, moved = prof.push_out(Z[m], offset=offset)
        Z = Z.copy()
        Z[m] = Q
        return Z, moved

    def pair(Z, w, a, b, rest, stiff):
        wa, wb = w[:, a], w[:, b]
        ws = wa + wb
        if not (ws > 0).any():
            return
        d = Z[:, b] - Z[:, a]
        ln = np.linalg.norm(d, axis=1)
        corr = (stiff * (ln - rest) / np.maximum(ln, 1e-12) / np.maximum(ws, 1e-12))[:, None] * d
        Z[:, a] += wa[:, None] * corr
        Z[:, b] -= wb[:, None] * corr

    def lengths(Z, w, Ls, D2s):
        """Gauss-Seidel on the segment lengths (and, with bend_pbd > 0, on the skip-one distances j, j+2 of the
        strand as it entered: a bending constraint), alternating sweep direction; a fixed point does not move."""
        for k in range(sweeps):
            for j in (range(1, K) if k % 2 == 0 else range(K - 1, 0, -1)):
                pair(Z, w, j - 1, j, Ls[:, j - 1], 1.0)
                if bend_pbd > 0 and j + 1 < K:
                    pair(Z, w, j - 1, j + 1, D2s[:, j - 1], bend_pbd)
        return Z

    def smooth(T, Ms, lap_r):
        if bend <= 0:
            return T
        lap = 0.5 * (T[:, :-2] + T[:, 2:]) - T[:, 1:-1]
        T = T.copy()
        T[:, 1:-1] += bend * Ms[:, 1:-1, None] * (lap - lap_r)
        return _unit(T)

    def dzds(Z):
        seg = np.diff(Z, axis=1)
        dz = seg[..., 2] / np.maximum(np.linalg.norm(seg, axis=2), 1e-12)
        return np.concatenate([dz, dz[:, -1:]], 1)

    def gap(Z, cand):
        """Height above the QA's support (body directly below, as qa_floating) where cand, NaN elsewhere: computed
        only on the candidate points (support_top over every point was most of the time on a full groom)."""
        g = np.full(cand.shape, np.nan)
        if cand.any():
            g[cand] = Z[cand][:, 2] - prof.support_top(Z[cand])
        return g

    Y = rebuild(Y, _unit(np.diff(Y, axis=1)), MS, L)      # exact rest lengths first (retarget stretches the ramp)
    D2 = np.linalg.norm(Y[:, 2:] - Y[:, :-2], axis=2)      # skip-one rest distances (bending), from the entry shape
    g0 = gap(Y, M)
    G_T = np.where(np.isfinite(g0), gap_max * (1 - np.exp(-np.maximum(g0, 0) / gap_max)), 0.0)
    for _ in range(iters):
        # active strands only (rev. 5c speed: a strand with no settle candidate and no point in the proxy is left as
        # it is; on full grooms most hanging strands are free)
        cand = M & (dzds(Y) > descend)
        g = gap(Y, cand)
        st = cand & np.isfinite(g) & (g > np.maximum(G_T, settle_min) + 1e-3)
        ins = M & (Y[..., 2] < prof.z1)
        if ins.any():
            dep = np.zeros(ins.shape)
            dep[ins] = prof.inside_depth(Y[ins])[0]
            ins = dep > 0
        act = np.nonzero(st.any(1) | ins.any(1))[0]
        if not len(act):
            break
        stats['active_strand_rounds'] += int(len(act))
        Z = Y[act].copy()
        Ma, Ma_s, La, Wa = M[act], MS[act], L[act], W[act]
        sta = st[act]
        if sta.any():
            drop = np.where(sta, settle * (g[act] - G_T[act]), 0.0)
            for _ in range(3):         # spread the drop along the strand: a lone settled point would kink it
                drop[:, 1:-1] = np.maximum(drop[:, 1:-1], 0.25 * drop[:, :-2] + 0.5 * drop[:, 1:-1] + 0.25 * drop[:, 2:])
            drop = np.where(Ma, np.minimum(drop, max_drop), 0.0)
            Z[..., 2] -= drop
            stats['settled_points'] += int(sta.sum())
        for _ in range(pbd_rounds):                 # the drape: lengths and contact, as position-based dynamics
            Z = lengths(Z, Wa, La, D2[act])
            Z, mv = collide(Z, Ma)
            stats['pushed_points'] += mv
        Y[act] = rebuild(Y[act], smooth(_unit(np.diff(Z, axis=1)), Ma_s, LAP[act]), Ma_s, La)
    guard = 0
    for _ in range(guard_rounds):
        T = _unit(np.diff(Y, axis=1))
        c = (T[:, 1:] * T[:, :-1]).sum(2)
        bad = (c < cos_max) & MS[:, 1:]
        if not bad.any():
            break
        guard += int(bad.sum())
        br = np.nonzero(bad.any(1))[0]
        Tb = T[br]
        ii, jj = np.nonzero(bad[br])
        mean = Tb[ii, jj] + Tb[ii, jj + 1]
        mean = _unit(np.where(np.linalg.norm(mean, axis=1, keepdims=True) > 0.3, mean, Tb[ii, jj]))
        up = MS[br][ii, jj]                       # the upstream segment changes only when it is mobile
        Tb[ii[up], jj[up]] = mean[up]
        Tb[ii, jj + 1] = mean
        Y[br] = rebuild(Y[br], Tb, MS[br], L[br])
    Y, mv = collide(Y, M)
    stats['pushed_points'] += mv
    X[rows] = Y
    seg = np.linalg.norm(np.diff(X, axis=1), axis=2)
    rel = (np.abs(seg - L0) / np.maximum(L0, 1e-9))[mob[:, 1:]]
    ta = turn_angles(X)
    return X, {'mode': 'contact', 'iters': iters, 'offset_mm': offset * 1e3, 'gap_max_mm': gap_max * 1e3,
               'mobile_points': int(mob.sum()), **stats, 'turn_guard_points': guard,
               'turns_gt90_after': int((ta > 90).sum()), 'turn_p99_deg': round(float(np.percentile(ta, 99)), 1),
               'seg_len_rel_err_p99': round(float(np.percentile(rel, 99)), 4) if rel.size else 0.0,
               'seg_len_rel_err_max': round(float(rel.max()), 4) if rel.size else 0.0}


def body_axis(V_head, frame, below=0.035):
    """Vertical axis through the neck: mean x, y of head-mesh vertices in a 1 cm slab `below` m under the chin."""
    V = np.asarray(V_head, np.float64)
    z = float(frame['chin'][2]) - below
    m = np.abs(V[:, 2] - z) < 0.005
    if m.sum() < 10:
        return np.array([frame['x_mid'], float(frame['centre'][1])])
    return V[m, :2].mean(0)


# -------------------------------------------------------------------------------------------- body retarget
def retarget_body(P, src, dst, z_start, z_full, r_min, smooth_mm=0.0):
    """Hair that rested on the source body (SMPL-X shoulders, as DiffLocks simulated it) is moved to rest on ours.
    For every point at (r, psi, z) with a support surface below it in both profiles (r >= r_min, outside the neck),
    dz = top_dst - top_src. The shift is ramped in from z_start (0) down to z_full (1) and carried down each strand
    from the first supported point, so a strand that hangs below the shoulder moves with it.
    smooth_mm > 0 (rev. 5, coordinator 2026-11-09 zigzag crimp): the profiles' tops are binned (height rows, azimuth
    columns), so td - ts jumps by a bin between neighbouring points, and the carried value started as a step from 0 at
    the first supported point; each strand's carried dz is therefore also filled back from its first supported point
    and smoothed along the strand (moving average over +- smooth_mm of arc) before the z ramp, so the shift is
    continuous (dev856: this step took turn p99 from 31 to 115 deg). 0 = rev. 4 (forward fill only, unsmoothed), the
    default: on test_hairfit T2 up2cm smoothing raised the floating share 0.004 -> 0.024 and the retarget turn p99
    61 -> 110 deg (the ramp compresses steep strands), so it stays off (option kept for a later relax rework).
    Returns (P', record)."""
    P = np.asarray(P, np.float64)
    ts = src.top_at(P)
    td = dst.top_at(P)
    r, _ = src._polar(P)
    near = np.abs(P[..., 2] - ts) < 0.03                      # the point rests on (or near) the source's top surface
    ok = np.isfinite(ts) & np.isfinite(td) & (r >= r_min) & (P[..., 2] < z_start) & near
    dz = np.where(ok, td - ts, np.nan)
    # carry along each strand: forward fill from the root, 0 before the first supported point
    S, K = dz.shape
    filled = np.zeros_like(dz)
    last = np.zeros(S)
    for j in range(K):
        v = dz[:, j]
        last = np.where(np.isfinite(v), v, last)
        filled[:, j] = last
    if smooth_mm > 0:
        sup0 = np.isfinite(dz)
        has = sup0.any(1)
        j0 = np.where(has, sup0.argmax(1), K)
        first = filled[np.arange(S), np.minimum(j0, K - 1)]
        filled = np.where(np.arange(K)[None, :] < j0[:, None], np.where(has, first, 0.0)[:, None], filled)
        seg = float(np.median(np.linalg.norm(np.diff(P[:min(S, 2000)], axis=1), axis=2)))
        h = int(max(1, round(smooth_mm * 1e-3 / max(seg, 1e-5))))
        cs = np.concatenate([np.zeros((S, 1)), np.cumsum(filled, 1)], 1)
        lo, hi = np.maximum(np.arange(K) - h, 0), np.minimum(np.arange(K) + h + 1, K)
        filled = (cs[:, hi] - cs[:, lo]) / (hi - lo)[None, :]
    w = smoothstep(z_start, z_full, P[..., 2])
    shift = filled * w
    Q = P.copy()
    Q[..., 2] += shift
    sup = np.isfinite(dz)
    return Q, {'smooth_mm': smooth_mm, 'points_supported': int(sup.sum()), 'strands_touched': int(sup.any(1).sum()),
               'dz_median_mm': round(1e3 * float(np.nanmedian(dz)), 2) if sup.any() else None,
               'dz_p5_p95_mm': [round(1e3 * float(np.nanpercentile(dz, q)), 2) for q in (5, 95)] if sup.any() else None}


def relax(P, L0, prof, z_body, rounds=3, offset=0.0015, pin=2, final_pass='ftl_collide+push', stiff=0.0):
    """Follow-the-leader length restore (root pinned) + body-proxy push-out for points below z_body, `rounds` times,
    then a final pass: 'ftl_collide' (per-point push inside the leader pass; exact lengths, a little residual
    penetration), 'ftl_collide+push' (that, then one push: collision-free, lengths drift only on the few points
    pushed) or 'push' (collision-free, lengths drift where the proxy is in the way). L0 (S, K-1) are the target segment lengths.
    stiff > 0 (rev. 5, coordinator 2026-11-09 zigzag crimp): each follow-the-leader step aims at the point's position
    plus stiff x L0 along the segment's direction before that pass. Plain FTL (stiff 0, rev. 4) aims at the position
    only; where a push moved point j-1 out past point j, the aim points backwards and the strand folds (dev856: a
    >90 deg turn on 35 % of strands after relax, turn p99 148 deg). Default 0 (rev. 4): stiff 1 cut dev856's p99 only
    to 114 deg and raised test_hairfit T2 up2cm's floating share 0.004 -> 0.042 (limit 0.03). Returns (P', record)."""
    X = np.array(P, np.float64)
    S, K, _ = X.shape
    moved_tot = 0

    def push():
        sub = X[:, pin:]
        low = sub[..., 2] < z_body
        if not low.any():
            return 0
        Y, moved = prof.push_out(sub[low], offset=offset)
        sub[low] = Y
        X[:, pin:] = sub
        return moved
    def tref():
        return _unit(np.diff(X, axis=1)) * L0[..., None] * stiff if stiff > 0 else np.zeros((S, K - 1, 3))
    for _ in range(rounds):
        moved_tot += push()
        T = tref()
        for j in range(1, K):                                    # follow the leader
            d = X[:, j] - X[:, j - 1] + T[:, j - 1]
            n = np.linalg.norm(d, axis=1, keepdims=True)
            X[:, j] = X[:, j - 1] + d / np.maximum(n, 1e-12) * L0[:, j - 1:j]
    if final_pass in ('ftl_collide', 'ftl_collide+push'):
        # one root-to-tip pass that places each point at its rest length from the previous one, pushes it out of the
        # body proxy, and puts it back at its rest length along the new direction (twice): lengths stay exact, the
        # residual penetration is what the last re-projection leaves (measured by the caller's QA)
        final = 0
        T = tref()
        for j in range(pin, K):
            for _ in range(2):
                d = X[:, j] - X[:, j - 1] + T[:, j - 1]
                n = np.linalg.norm(d, axis=1, keepdims=True)
                X[:, j] = X[:, j - 1] + d / np.maximum(n, 1e-12) * L0[:, j - 1:j]
                low = X[:, j, 2] < z_body
                if low.any():
                    Y, mv = prof.push_out(X[low, j], offset=offset)
                    X[low, j] = Y
                    final += mv
            d = X[:, j] - X[:, j - 1]
            n = np.linalg.norm(d, axis=1, keepdims=True)
            X[:, j] = X[:, j - 1] + d / np.maximum(n, 1e-12) * L0[:, j - 1:j]
        if final_pass.endswith('+push'):
            final += push()
    else:
        final = push()                                           # end collision-free; lengths may drift
    seg = np.linalg.norm(np.diff(X, axis=1), axis=2)
    rel = np.abs(seg - L0) / np.maximum(L0, 1e-9)
    return X, {'final_pass': final_pass, 'stiff': stiff, 'points_pushed': int(moved_tot + final), 'points_pushed_final': int(final),
               'seg_len_err_max_mm': round(1e3 * float(np.abs(seg - L0).max()), 4),
               'seg_len_rel_err_p99': round(float(np.percentile(rel, 99)), 4)}


# ----------------------------------------------------------------------------------- look modifiers (H1 rev. 2)
def scalp_area(roots, frame, cell=0.005):
    """Area (m^2) covered by roots: occupied cells of `cell` m on the scalp chart (azimuth x R cos(elevation),
    elevation x R). Used to turn a clump guide distance into a clump count."""
    th, ph, _ = chart(np.asarray(roots, np.float64), frame['centre'])
    R = float(frame['radius'])
    u = np.floor(th * R * np.cos(ph) / cell).astype(np.int64)
    v = np.floor(ph * R / cell).astype(np.int64)
    return float(len(np.unique(u * 100003 + v))) * cell * cell


def hairline_edge(roots, frame, width=0.007, keep_min=0.35, noise=0.3, radius_edge=0.55, sector_deg=95.0, seed=0):
    """Soft, irregular front hairline (research note 2.4, [I] recipe): within `width` behind the measured hairline
    (per-azimuth edge from measure_hairline), strands are kept with probability keep_min + (1 - keep_min) x
    smoothstep(0, width, d') and their radius scales from radius_edge to 1; d' = d x (1 + noise x n(theta)), n a
    smooth random function of azimuth (3 sines, 2-6 cm along the edge), so the edge undulates (macro-irregularity)
    and thins patchily (micro-irregularity from the per-strand draw). Only the front sector (|azimuth| < sector_deg).
    Returns (keep mask, radius scale per strand, record)."""
    R0 = np.asarray(roots, np.float64)
    m = measure_hairline(R0, frame)
    th_c, ph_c = m['_curve']
    th, ph, _ = chart(R0, frame['centre'])
    R = float(frame['radius'])
    d = (ph - np.interp(th, th_c, ph_c)) * R                     # metres behind the edge (>= 0 for most roots)
    rng = np.random.default_rng(seed)
    nth = np.zeros_like(th)
    for _ in range(3):
        lam = rng.uniform(0.02, 0.06) / R                        # 2-6 cm along the edge, in radians of azimuth
        nth += np.sin(th / lam + rng.uniform(0, 2 * math.pi)) / 3.0
    front = np.abs(np.degrees(th)) < sector_deg
    dd = np.maximum(d, 0) * (1 + noise * nth)
    w = smoothstep(0.0, width, dd)
    pk = np.where(front, keep_min + (1 - keep_min) * w, 1.0)
    keep = rng.random(len(R0)) < pk
    rs = np.where(front, radius_edge + (1 - radius_edge) * w, 1.0)
    zone = front & (d < width)
    return keep, rs, {'width_mm': round(width * 1e3, 1), 'keep_min': keep_min, 'noise': noise,
                      'radius_edge': radius_edge, 'edge_zone_strands': int(zone.sum()),
                      'edge_zone_kept_share': round(float(keep[zone].mean()), 3) if zone.any() else None,
                      'kept': int(keep.sum()), 'of': int(len(R0))}


def clump_labels(roots, n_clumps, seed=0):
    """Clump id per strand: the nearest of n_clumps seeded root positions (Voronoi clumps on the scalp)."""
    S = len(roots)
    n_clumps = int(min(max(n_clumps, 1), S))
    cid = np.random.default_rng(seed).choice(S, n_clumps, replace=False)
    lab = np.empty(S, int)
    for i0 in range(0, S, 4096):
        d2 = ((roots[i0:i0 + 4096, None, :] - roots[None, cid, :]) ** 2).sum(-1)
        lab[i0:i0 + 4096] = d2.argmin(1)
    return lab


def clump(P, n_clumps, strength=0.5, shape=1.5, seed=0, strength_jitter=0.3, restore='tangent'):
    """Pull each strand toward its clump's mean curve with weight w(s) = strength_i (s / L)^shape (0 at the root, so
    roots stay on the skin; strongest at the tips, where real locks gather). strength_i jitters per clump. Segment
    lengths are then restored.
    restore='tangent' (rev. 5, coordinator 2026-11-09 zigzag crimp): each segment keeps its length and takes the
    direction of the blended curve's own segment, so a strand cannot fold. restore='ftl' (rev. 4 and before):
    follow-the-leader toward the blended points. The clump mean is taken per point index, i.e. at the same fraction of
    each member's length, so on a strand longer than its clump's members (layered cut, extension) the blended points
    sit closer together than the strand's segments; FTL then overshoots each target and, once the overshoot passes
    the target spacing, steps back: a point-by-point fold (dev856: zigzag share 0.000 -> 0.335 in this step alone).
    Returns (P', record)."""
    P = np.asarray(P, np.float64)
    S, K, _ = P.shape
    lab = clump_labels(P[:, 0], n_clumps, seed)
    n = np.bincount(lab, minlength=lab.max() + 1).astype(np.float64)
    C = np.zeros((len(n), K, 3))
    np.add.at(C, lab, P)
    C /= np.maximum(n, 1)[:, None, None]
    rng = np.random.default_rng(seed + 1)
    st = strength * (1 + strength_jitter * rng.standard_normal(len(n)).clip(-2, 2))
    st = np.clip(st, 0.0, 0.95)
    w = st[lab][:, None] * np.power(np.linspace(0, 1, K), shape)[None, :]
    L0 = np.linalg.norm(np.diff(P, axis=1), axis=2)
    Q = P + w[..., None] * (C[lab] - P)
    if restore == 'ftl':
        for j in range(1, K):
            d = Q[:, j] - Q[:, j - 1]
            Q[:, j] = Q[:, j - 1] + _unit(d) * L0[:, j - 1:j]
    else:
        D = np.diff(Q, axis=1)
        dn = np.linalg.norm(D, axis=2, keepdims=True)
        T = np.where(dn > 1e-9, D / np.maximum(dn, 1e-12), _unit(np.diff(P, axis=1)))
        Q = np.concatenate([Q[:, :1], Q[:, :1] + np.cumsum(T * L0[..., None], axis=1)], axis=1)
    return Q, {'clumps': int(len(n)), 'members_median': float(np.median(n)), 'strength': strength, 'shape': shape,
               'restore': restore}


def frizz(P, amp, wavelength, share=1.0, tip_power=1.5, seed=0, points=None, ppw=8, max_points=160):
    """Random low-amplitude waviness growing toward the tips (two sine components in the strand's transport frame,
    random wavelength 0.7-1.4 x, random phase); a `share` of strands gets the full amplitude, the rest 0.25 x. With
    points (e.g. 64) the strands are first resampled so the wavelength is drawn with >= 6 points.
    points='auto' (coordinator 2026-11-09, dev856 crimp: type-3 frizz of 12 mm on 73 points over 228 mm = 3.85 points
    per wavelength, a sawtooth whose kinks sit at the same vertex on every strand, so they line up across strands):
    resample to K' = ppw (8) points per shortest wavelength (0.7 x) on the 95th-percentile strand, capped at
    max_points (160); when the cap binds the wavelength is raised until ppw points fit (recorded). Returns (P', rec)."""
    P = np.asarray(P, np.float64)
    S, K, _ = P.shape
    L = arclen(P)[:, -1]
    auto = {}
    if points == 'auto':
        L95 = float(np.percentile(L, 95))
        need = int(math.ceil(ppw * L95 / (0.7 * wavelength))) + 1
        points = min(max(need, K), int(max_points))
        if need > max_points:
            w_in = wavelength
            wavelength = ppw * L95 / (0.7 * (max_points - 1))
            auto = {'wavelength_mm_in': round(w_in * 1e3, 2), 'wavelength_raised_to_fit_cap': True}
        auto['points_rule'] = f'{ppw} per 0.7 x wavelength on L p95, cap {int(max_points)}'
    if points and points > K:
        P = resample_arclen_fast(P, np.linspace(0, 1, points)[None, :] * L[:, None])
        K = points
    rng = np.random.default_rng(seed)
    T, N, B = ptf(P)
    s = np.linspace(0, 1, K)[None, :] * L[:, None]
    a = amp * np.where(rng.random(S) < share, 1.0, 0.25)
    lam1 = wavelength * rng.uniform(0.7, 1.4, S)
    lam2 = wavelength * rng.uniform(0.7, 1.4, S)
    ph1, ph2 = rng.uniform(0, 2 * math.pi, (2, S))
    env = a[:, None] * np.power(s / np.maximum(L[:, None], 1e-9), tip_power)
    off = env[..., None] * (np.sin(2 * math.pi * s / lam1[:, None] + ph1[:, None])[..., None] * N
                            + np.sin(2 * math.pi * s / lam2[:, None] + ph2[:, None])[..., None] * B)
    seg_pts = float(np.median(wavelength / np.maximum(L / (K - 1), 1e-9)))
    return P + off, {'amp_mm': round(amp * 1e3, 3), 'wavelength_mm': round(wavelength * 1e3, 2), 'share': share,
                     'points': K, 'points_per_wavelength_median': round(seg_pts, 2), **auto}


def flyaways(P, share, seed=0, lift=0.012, start=(0.35, 0.8), K_out=32, centre=None):
    """Stray strands that leave the hair surface: copies of a seeded `share` of strands whose part beyond s0 (a random
    share of the length in `start`) is bent outward from the scalp centre by up to `lift` (m) at the tip, with a
    little random sideways drift; lengths restored. They are returned as NEW strands (K_out points) for the fine-hair
    object (thinner radius), so the main groom is unchanged. Returns (F (n, K_out, 3), record)."""
    P = np.asarray(P, np.float64)
    S, K, _ = P.shape
    rng = np.random.default_rng(seed)
    n = int(round(share * S))
    if n == 0:
        return np.zeros((0, K_out, 3)), {'n': 0}
    idx = rng.choice(S, n, replace=False)
    X = resample_arclen_fast(P[idx], np.linspace(0, 1, K_out)[None, :] * arclen(P[idx])[:, -1:])
    L0 = np.linalg.norm(np.diff(X, axis=1), axis=2)
    c = np.asarray(centre if centre is not None else X[:, 0].mean(0))
    out = _unit(X[:, -1] - c)
    side = _unit(np.cross(out, rng.standard_normal((n, 3))))
    t = np.linspace(0, 1, K_out)[None, :]
    s0 = rng.uniform(*start, n)[:, None]
    w = np.clip((t - s0) / np.maximum(1 - s0, 1e-6), 0, 1) ** 1.5
    lif = lift * rng.uniform(0.4, 1.0, n)
    X = X + w[..., None] * (lif[:, None, None] * out[:, None, :] + 0.3 * lif[:, None, None] * side[:, None, :])
    for j in range(1, K_out):
        X[:, j] = X[:, j - 1] + _unit(X[:, j] - X[:, j - 1]) * L0[:, j - 1:j]
    return X, {'n': n, 'share': share, 'lift_mm': round(lift * 1e3, 1)}


def baby_hairs(frame, hairline_curve, V_head, n, length=(0.004, 0.015), band=0.004, curl=0.6, sector_deg=70.0,
               seed=0, K_out=16):
    """Short fine hairs along the front hairline and temples (vellus 'baby hairs'): roots in a band of width `band`
    (m) just below the hairline curve (hairfit.measure_hairline's (theta, phi) curve), within +-sector_deg of the
    front; each grows along the scalp surface downward/outward with a curl of `curl` turns over its length. Roots are
    placed on the scalp sphere here and snapped to the head by the caller. Returns (F (n, K_out, 3), record)."""
    rng = np.random.default_rng(seed)
    th_c, ph_c = hairline_curve
    c, R = frame['centre'], frame['radius']
    th = rng.uniform(-math.radians(sector_deg), math.radians(sector_deg), n)
    ph_edge = np.interp(th, th_c, ph_c)
    ph = ph_edge - rng.uniform(0, band / R, n)
    r0 = from_chart(th, ph, R, c)
    nrm = _unit(r0 - c)
    down = _unit(np.array([0, 0, -1.0]) - (nrm @ np.array([0, 0, -1.0]))[:, None] * nrm)   # downhill on the scalp
    side = _unit(np.cross(nrm, down))
    Ls = rng.uniform(*length, n)
    t = np.linspace(0, 1, K_out)[None, :]
    turn = curl * 2 * math.pi * t * rng.uniform(0.6, 1.4, n)[:, None]
    a0 = rng.uniform(-0.6, 0.6, n)[:, None]
    dirs = (np.cos(turn + a0)[..., None] * down[:, None, :] + np.sin(turn + a0)[..., None] * side[:, None, :]
            + 0.25 * nrm[:, None, :])
    dirs = _unit(dirs)
    seg = (Ls / (K_out - 1))[:, None, None]
    X = r0[:, None, :] + np.concatenate([np.zeros((n, 1, 3)), np.cumsum(dirs[:, 1:] * seg, 1)], 1)
    return X, {'n': int(n), 'length_mm': [round(1e3 * x, 1) for x in length], 'band_mm': round(band * 1e3, 1),
               'curl_turns': curl, 'sector_deg': sector_deg}


def volume_field(P, frame, lift, droop=0.35, seed=0):
    """Lift the strands' centre lines away from the scalp into a rounded volume (afro silhouette for coily hair): each
    centre line is rebuilt from its root along a blend of the outward direction from the scalp centre (weight lift)
    and its own direction, with a gravity droop growing with arc length; lengths kept. lift 0 = unchanged. Returns
    (P', record)."""
    P = np.asarray(P, np.float64)
    S, K, _ = P.shape
    c = frame['centre']
    L0 = np.linalg.norm(np.diff(P, axis=1), axis=2)
    own = _unit(np.diff(P, axis=1))
    out = _unit(P[:, :1] - c)
    t = np.linspace(0, 1, K - 1)[None, :, None]
    rng = np.random.default_rng(seed)
    jit = 0.15 * rng.standard_normal((S, 1, 3))
    d = _unit(lift * (out + jit) + (1 - lift) * own + droop * t ** 2 * np.array([0, 0, -1.0]))
    Q = np.concatenate([P[:, :1], P[:, :1] + np.cumsum(d * L0[..., None], 1)], 1)
    rr = np.linalg.norm(Q[:, -1] - c, axis=1) - float(frame['radius'])
    return Q, {'lift': lift, 'droop': droop, 'tip_height_above_scalp_mm_median': round(1e3 * float(np.median(rr)), 1)}


# -------------------------------------------------------------------------------------------- root binding
def tri_centroids(V, T):
    return V[T].mean(1)


def _bary(p, A, B, C):
    v0, v1, v2 = B - A, C - A, p - A
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01 + 1e-18
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.stack([1 - v - w, v, w], 1)


def bind_roots(roots, V, T, cand_tri=None, chunk=2048):
    """Each root -> its nearest triangle (by centroid among cand_tri) + barycentric weights on the neutral."""
    V = np.asarray(V, np.float64)
    T = np.asarray(T if cand_tri is None else T[cand_tri])
    C = V[T].mean(1)
    R = np.asarray(roots, np.float64)
    tri = np.empty(len(R), int)
    for s in range(0, len(R), chunk):
        d2 = ((R[s:s + chunk, None, :] - C[None]) ** 2).sum(-1)
        tri[s:s + chunk] = d2.argmin(1)
    Tt = T[tri]
    b = _bary(R, V[Tt[:, 0]], V[Tt[:, 1]], V[Tt[:, 2]])
    return {'tris': Tt, 'bary': b}


def pose_strands(P, bind, V0, V1):
    """Translate each strand by its root's displacement from the neutral V0 to the posed V1 (rigid: hair does not
    stretch with the skin). Returns P' and the displacement stats."""
    T, b = bind['tris'], bind['bary']
    r0 = (b[:, :, None] * V0[T]).sum(1)
    r1 = (b[:, :, None] * V1[T]).sum(1)
    d = r1 - r0
    mag = np.linalg.norm(d, axis=1)
    return np.asarray(P, np.float64) + d[:, None, :], {'root_shift_max_mm': round(1e3 * float(mag.max()), 3),
                                                       'root_shift_p95_mm': round(1e3 * float(np.percentile(mag, 95)), 3)}


# --------------------------------------------------------------------------------------------------- QA
def qa_floating(P, prof, z_below, gap=0.015, run=3, descend=-0.5):
    """Strands with a run of >= `run` consecutive points below z_below that hang > gap above the body surface directly
    under them while not descending (segment dz/ds > descend): the 'hair hanging in the air over the shoulders' failure.
    Returns (share of strands, per-strand flag)."""
    P = np.asarray(P, np.float64)
    top = prof.support_top(P)
    g = P[..., 2] - top
    seg = np.diff(P, axis=1)
    dzds = seg[..., 2] / np.maximum(np.linalg.norm(seg, axis=2), 1e-12)
    dzds = np.concatenate([dzds, dzds[:, -1:]], 1)
    bad = np.isfinite(g) & (g > gap) & (P[..., 2] < z_below) & (dzds > descend)
    S, K = bad.shape
    c = np.zeros(S, int)
    best = np.zeros(S, int)
    for j in range(K):
        c = np.where(bad[:, j], c + 1, 0)
        best = np.maximum(best, c)
    flag = best >= run
    return float(flag.mean()) if S else 0.0, flag


def qa_loft(P, frame, sdist_fn, n=3000, seed=0):
    """Cap index: thickness of the hair layer on top of the head. Over a seeded sample of strands, the 95th percentile
    of the points' distance from the head surface within a 4 cm vertical cylinder around the crown, and the median of
    the per-strand maximum distance over the upper head (above brow + 1 third). sdist_fn(X) -> signed distance (m)."""
    P = np.asarray(P, np.float64)
    idx = np.random.default_rng(seed).choice(len(P), min(n, len(P)), replace=False)
    X = P[idx]
    c = frame['centre']
    up = X[..., 2] > float(frame['brow'][2]) + frame['third']
    crown = up & (np.hypot(X[..., 0] - c[0], X[..., 1] - c[1]) < 0.04)
    flat = X.reshape(-1, 3)
    sel = up.ravel()
    d = np.full(flat.shape[0], np.nan)
    if sel.any():
        d[sel] = sdist_fn(flat[sel])
    d = d.reshape(X.shape[:2])
    out = {}
    if crown.any():
        out['crown_p95_mm'] = round(1e3 * float(np.nanpercentile(d[crown], 95)), 2)
    mx = np.nanmax(np.where(up, d, np.nan), axis=1)
    mx = mx[np.isfinite(mx)]
    if len(mx):
        out['upper_strand_max_median_mm'] = round(1e3 * float(np.median(mx)), 2)
    return out


def qa_penetration(P, sdist_fn, skip=2, deep=0.001):
    """Share of strand points (beyond the first `skip`) inside the surface by more than `deep` (m)."""
    X = np.asarray(P, np.float64)[:, skip:].reshape(-1, 3)
    d = sdist_fn(X)
    return {'points': int(len(X)), 'inside_deep_share': float((d < -deep).mean()), 'inside_any_share': float((d < 0).mean()),
            'min_mm': round(1e3 * float(d.min()), 3)}


def style_stats(P):
    """Length and curl statistics of one style (for the catalogue and the type classifier): strand length percentiles,
    tortuosity (arc / chord), the share of length kept at 32 points, and the median absolute turning per mm."""
    P = np.asarray(P, np.float64)
    L = arclen(P)[:, -1]
    chord = np.linalg.norm(P[:, -1] - P[:, 0], axis=1)
    tort = L / np.maximum(chord, 1e-6)
    seg = np.diff(P, axis=1)
    t = _unit(seg)
    turn = np.arccos(np.clip((t[:, 1:] * t[:, :-1]).sum(-1), -1, 1))
    seglen = np.linalg.norm(seg, axis=2)[:, 1:]
    turn_per_mm = np.median(turn.sum(1) / np.maximum(1e3 * L, 1e-6))
    return {'n_strands': int(len(P)), 'points': int(P.shape[1]),
            'length_cm_p10_50_90': [round(100 * float(np.percentile(L, q)), 2) for q in (10, 50, 90)],
            'tortuosity_median': round(float(np.median(tort)), 4), 'tortuosity_p90': round(float(np.percentile(tort, 90)), 4),
            'turn_deg_per_cm_median': round(float(np.degrees(turn_per_mm) * 10), 3),
            'seg_mm_median': round(1e3 * float(np.median(seglen)), 3)}


def hair_type_from_stats(st):
    """Rough curl class from style_stats (a fallback when the H0 catalogue gives no type): 1 straight, 2 wavy,
    3 curly, 4 coily. Thresholds on the median tortuosity (Inference; to be checked against H0's labels). At 32 points
    per strand tight coils alias to waves, so type 4 can only be read from data that keeps them."""
    t = st['tortuosity_median']
    if t < 1.06:
        return 1
    if t < 1.25:
        return 2
    if t < 1.7:
        return 3
    return 4
