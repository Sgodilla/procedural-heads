"""Stable baby hairs (stable_v1; PREREG P16 draft 2 D1-D3, section 1.1). chargen P16, hairlib core: numpy only.

Legacy (mh_run.baby_for -> mh_groom.baby_hairs -> hairfit.baby_hairs) measures the hairline from the PLACED main roots on
the target head, places roots on the frame's sphere below it, snaps them to the nearest skin (BVH) and pushes points
out of the head: every step chooses among discrete candidates by world distance on the target (M0: 3.1-91 um, 8-233
strands moved).

Here every decision is taken on the reference head and the topology (D2), and the target enters only through
continuous maps (D3):
  roots     (triangle, barycentric) on the outer skin, drawn area-weighted on the REFERENCE head inside a band of the
            stable scalp region's signed edge distance, [f(theta) + above - band, f(theta) + above] (the legacy band
            below the measured hairline, lifted by above_mm), within +-sector_deg of the front (azimuth about the
            reference frame's centre). f is legacy's measured hairline (hairfit.measure_hairline) evaluated on the
            reference: the per-azimuth 2nd percentile of the V_ref edge distance of the kept, rooted main roots
            (anchor_curve; PREREG P16 N9 as ruled 15 Nov 18:45), so the style's trim edge zone sets the band as in legacy.
            Candidates are drawn in fixed rounds from rng.stream(seed, 'baby_roots', 'round<k>') and taken in draw
            order until the count (the style's n x n_mul, from the spec) is reached.
  shape     legacy's curve (length uniform in length_mm, curl turns x U(0.6, 1.4), start angle U(-0.6, 0.6), downhill
            on the skin with a 0.25 outward share), from per-id full-count draws, built in the frame of the TARGET's
            interpolated vertex normal at the root; the root sits 0.3 mm along that normal (legacy's snap offset).
  coil      legacy's helix about the base curve (radius and pitch x exp(0.25 N), handedness, phase), its point count fixed
            by the drawn lengths and its first frame from the root normal (coilgen.ptf picks a reference axis by a
            threshold on the tangent's z).
There is no snapping and no push-out: the curve starts above the skin and rises along the normal.
"""
import hashlib
import math

import numpy as np

from . import rng as _rng
from . import surface as _sf

K_PLAIN, K_COIL = 32, 48               # legacy's resampled point counts
ROOT_OFFSET = 0.0003                   # legacy dl.snap_roots offset (m)
H0_MM = {'coil': -0.4, 'plain': 0.6}   # the band offset h0 per branch (PREREG P16 N9, anchor ruling 18:45): fixed once on
                                       # the dev set with f in place; runs of record 15 Nov: coil r6_dev (19:11, 30 cases),
                                       # plain h0_plain (19:02, 2 DL2 cases on mh01). Never re-calibrated.
ANCHOR = {'q': 2.0, 'n_bins': 37, 'sector_deg': 95.0, 'min_count': 8}    # legacy hairfit.measure_hairline's constants


def anchor_curve(e, theta, q=2.0, n_bins=37, sector_deg=95.0, min_count=8):
    """Legacy's hairline anchor (h1/hairfit.py:139-176, measure_hairline, as mh_hair/mh_groom.py:629 calls it on the kept,
    rooted main roots) with a per-root scalar e in place of the elevation: per azimuth bin (n_bins over +-sector_deg),
    the q-th percentile of e over the bin's roots (bins with >= min_count roots), interpolated over the empty bins and
    smoothed by [1, 2, 3, 2, 1] / 9 with edge padding. Returns (bin centres (rad), curve). Raises with < 2 filled bins
    (legacy would carry NaNs into the band)."""
    e = np.asarray(e, np.float64)
    theta = np.asarray(theta, np.float64)
    edges = np.linspace(-math.radians(sector_deg), math.radians(sector_deg), int(n_bins) + 1)
    cen = 0.5 * (edges[1:] + edges[:-1])
    curve = np.full(int(n_bins), np.nan)
    b = np.digitize(theta, edges) - 1
    for i in range(int(n_bins)):
        m = b == i
        if int(np.count_nonzero(m)) >= int(min_count):
            curve[i] = np.percentile(e[m], q)
    good = np.isfinite(curve)
    if int(good.sum()) < 2:
        raise ValueError(f'the baby band anchor has {int(good.sum())} filled bins (needs 2)')
    curve = np.interp(cen, cen[good], curve[good])
    k = np.array([1, 2, 3, 2, 1], float)
    k /= k.sum()
    curve = np.convolve(np.pad(curve, 2, mode='edge'), k, mode='valid')
    return cen, curve


def params_of(baby_look, n_mul):
    """Legacy mh_run.baby_for's parameter block for a style's baby_look and the call's n_mul: (params, coil or None),
    or (None, None) when the style has no baby hairs or n_mul <= 0."""
    bl = baby_look
    if not bl or n_mul <= 0:
        return None, None
    if bl.get('kind') == 'coil':
        return ({'n': int(int(bl.get('n', 300)) * n_mul), 'length_mm': bl.get('length_mm', [2.0, 7.0]),
                 'band_mm': bl.get('band_mm', 4.0), 'curl': 0.15, 'sector_deg': bl.get('sector_deg', 75),
                 'above_mm': bl.get('above_mm', 3.0)},
                {'radius_mm': bl.get('radius_mm', 0.25), 'pitch_mm': bl.get('pitch_mm', 0.6)})
    return dict(bl, n=int(int(bl.get('n', 600)) * n_mul)), None


def azimuth(X, c):
    d = np.asarray(X, np.float64) - np.asarray(c, np.float64)
    return np.arctan2(d[:, 0], -d[:, 1])


def outward_sign(V_ref, T, centre):
    """+1 when T's winding gives outward vertex normals on the reference head, else -1 (one decision, on the reference)."""
    N = _sf.vertex_normals(V_ref, T)
    d = (np.asarray(V_ref, np.float64) - np.asarray(centre, np.float64))
    s = (N * d).sum(1)
    return 1.0 if float(np.median(s[np.isfinite(s)])) >= 0 else -1.0


def band_roots(T, V_ref, edge_ref, centre, n, band, above, sector_deg, seed, max_rounds=64, anchor=None):
    """n roots (tri int64, bary float64) in the band [above - band, above] of the reference edge distance and the front
    sector, decided on the reference head only (module text). anchor (bin centres, curve) from anchor_curve: the band
    at azimuth theta is [f(theta) + above - band, f(theta) + above] (N9 as ruled 15 Nov); None = the flat band.
    Raises when the band holds no root after max_rounds."""
    T = np.asarray(T, np.int64)
    e = np.asarray(edge_ref, np.float64)
    lo, hi = float(above) - float(band), float(above)
    margin = 0.01
    ev = e[T]
    if anchor is None:
        near = (ev.max(1) >= lo - margin) & (ev.min(1) <= hi + margin)
    else:
        near = (ev.max(1) >= lo + float(np.min(anchor[1])) - margin) & (ev.min(1) <= hi + float(np.max(anchor[1])) + margin)
    cen = np.asarray(V_ref, np.float64)[T].mean(1)
    az = azimuth(cen, centre)
    near &= np.abs(az) <= math.radians(float(sector_deg)) + 0.2
    cand_t = np.nonzero(near)[0]
    if not len(cand_t):
        raise ValueError('no triangle near the baby-hair band')
    areas = _sf.tri_areas(V_ref, T[cand_t])
    tri_out, bary_out = [], []
    got, k = 0, 0
    M = max(4 * int(n), 256)
    while got < n:
        if k >= max_rounds:
            raise ValueError(f'the baby-hair band gave {got} of {n} roots in {max_rounds} rounds')
        d = _rng.full_draws(seed, 'baby_roots', f'round{k}', M, (('tri', 'uniform', 1), ('bary', 'uniform', 2)))
        ti, b = _sf.sample_tri_bary(areas, d['tri'], d['bary'])
        t = cand_t[ti]
        p = _sf.evaluate(V_ref, T, t, b)
        ep = b[:, 0] * e[T[t, 0]] + b[:, 1] * e[T[t, 1]] + b[:, 2] * e[T[t, 2]]
        az = azimuth(p, centre)
        f = 0.0 if anchor is None else np.interp(az, anchor[0], anchor[1])
        ok = (ep >= lo + f) & (ep <= hi + f) & (np.abs(az) <= math.radians(float(sector_deg)))
        take = np.nonzero(ok)[0][:n - got]
        tri_out.append(t[take])
        bary_out.append(b[take])
        got += len(take)
        k += 1
    return np.concatenate(tri_out), np.concatenate(bary_out), {'rounds': k, 'candidates_per_round': M}


def _unit(v):
    L = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(L, 1e-12)


def resample_index(X, K):
    """Points at K fractional positions of polylines whose segments are equal in length by construction (the base
    curves): linear interpolation by index, so the parameters never read the target."""
    n, k0, _ = X.shape
    u = np.linspace(0.0, k0 - 1.0, K)
    i0 = np.minimum(np.floor(u).astype(np.int64), k0 - 2)
    f = (u - i0)[None, :, None]
    return X[:, i0] * (1.0 - f) + X[:, i0 + 1] * f


def resample_arclen(X, K):
    """Points at K equal arc-length positions of each polyline (continuous in the points)."""
    n, k0, _ = X.shape
    seg = np.linalg.norm(np.diff(X, axis=1), axis=2)
    s = np.concatenate([np.zeros((n, 1)), np.cumsum(seg, 1)], 1)
    out = np.empty((n, K, 3))
    for i in range(n):
        q = np.linspace(0.0, s[i, -1], K)
        for dim in range(3):
            out[i, :, dim] = np.interp(q, s[i], X[i, :, dim])
    return out


def transport_frames(X, N0):
    """Parallel-transport frames along polylines X (n, M, 3) from a given first normal N0 (n, 3): T, N, B."""
    D = np.diff(X, axis=1)
    T = _unit(np.concatenate([D[:, :1], 0.5 * (D[:, 1:] + D[:, :-1]), D[:, -1:]], 1))
    N = np.empty_like(X)
    v = N0 - (N0 * T[:, 0]).sum(1, keepdims=True) * T[:, 0]
    N[:, 0] = _unit(v)
    for j in range(1, X.shape[1]):
        v = N[:, j - 1] - (N[:, j - 1] * T[:, j]).sum(1, keepdims=True) * T[:, j]
        N[:, j] = _unit(v)
    return T, N, np.cross(T, N)


def build(V_tgt, T, Nv_tgt, tri, bary, p, seed, coil=None):
    """The hairs on the target head: (n, K, 3) float64 (K 32, or 48 with coil). Nv_tgt: the target's unit vertex
    normals, outward."""
    n = len(tri)
    lmm = p.get('length_mm', [4, 15])
    l0, l1 = float(lmm[0]) * 1e-3, float(lmm[1]) * 1e-3
    curl = float(p.get('curl', 0.6))
    K_out = 12 if coil else 16
    d = _rng.full_draws(seed, 'baby', 'baby', n, (('length', 'uniform', 1), ('turn', 'uniform', 1), ('a0', 'uniform', 1)))
    Ls = l0 + (l1 - l0) * d['length']
    turnmul = 0.6 + 0.8 * d['turn']
    a0 = (-0.6 + 1.2 * d['a0'])[:, None]
    P0 = _sf.evaluate(V_tgt, T, tri, bary)
    nrm = _sf.interp_normals(Nv_tgt, T, tri, bary)
    r0 = P0 + ROOT_OFFSET * nrm
    zdn = np.array([0.0, 0.0, -1.0])
    down = _unit(zdn[None, :] - (nrm @ zdn)[:, None] * nrm)
    side = _unit(np.cross(nrm, down))
    t = np.linspace(0, 1, K_out)[None, :]
    turn = curl * 2 * math.pi * t * turnmul[:, None]
    dirs = (np.cos(turn + a0)[..., None] * down[:, None, :] + np.sin(turn + a0)[..., None] * side[:, None, :]
            + 0.25 * nrm[:, None, :])
    dirs = _unit(dirs)
    seg = (Ls / (K_out - 1))[:, None, None]
    X = r0[:, None, :] + np.concatenate([np.zeros((n, 1, 3)), np.cumsum(dirs[:, 1:] * seg, 1)], 1)
    if not coil:
        return resample_index(X, K_PLAIN), {'n': int(n), 'length_mm_drawn_median': round(1e3 * float(np.median(Ls)), 3)}
    radius, pitch = float(coil.get('radius_mm', 0.25)) * 1e-3, float(coil.get('pitch_mm', 0.6)) * 1e-3
    ppt, ramp = 10, 0.001
    K = int(min(max(math.ceil(float(Ls.max()) / (pitch * 0.75) * ppt) + 2, 8), 400))     # from the draws only
    Y = resample_index(X, K)
    Tf, Nf, Bf = transport_frames(Y, nrm)
    s = np.linspace(0, 1, K)[None, :] * Ls[:, None]
    dc = _rng.full_draws(seed, 'baby_coil', 'baby', n, (('radius', 'normal', 1), ('pitch', 'normal', 1),
                                                         ('hand', 'uniform', 1), ('phase', 'uniform', 1)))
    tr = np.clip(s / ramp, 0.0, 1.0)
    rr = radius * np.exp(0.25 * dc['radius'])[:, None] * (tr * tr * (3 - 2 * tr))
    pp = pitch * np.exp(0.25 * dc['pitch'])[:, None]
    th = np.where(dc['hand'] < 0.5, 1.0, -1.0)[:, None] * 2 * math.pi * s / pp + (6.3 * dc['phase'])[:, None]
    C = Y + (rr * np.cos(th))[..., None] * Nf + (rr * np.sin(th))[..., None] * Bf
    return resample_arclen(C, K_COIL), {'n': int(n), 'coil_points_before_resample': K,
                                         'length_mm_drawn_median': round(1e3 * float(np.median(Ls)), 3)}


def baby_hairs_stable(topo, V_ref, V_tgt, sc_ref, baby_look, n_mul, seed, fr_ref=None, h0_mm=None, count=None,
                      length_mm=None, anchor_roots=None):
    """Stable baby hairs for one head. topo: the moved Topology; sc_ref: the stable scalp region (trim.scalp_region_ref,
    on the reference head). count (P17 RP2): an exact number of hairs (0 = none) in place of baby_look's n x n_mul
    (n_mul must then be 1.0); length_mm [lo, hi]: replaces baby_look's range. None (the default) leaves both as the
    baby_look gives them, byte for byte. Returns (B (n, K, 3) float64 or None, tri int64, bary float64, record)."""
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or int(count) < 0:
            raise ValueError(f'baby count {count!r} is not an integer >= 0')
        if float(n_mul) != 1.0:
            raise ValueError('baby count and n_mul together: count is exact (n_mul is legacy only)')
    p, coil = params_of(baby_look, 1.0 if count is not None else n_mul)
    if p is not None and count is not None:
        p = dict(p, n=int(count))
    if p is not None and length_mm is not None:
        lo, hi = (float(x) for x in length_mm)
        if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
            raise ValueError(f'baby length_mm {length_mm!r} is not 0 < lo <= hi')
        p = dict(p, length_mm=[lo, hi])
    if p is None or int(p['n']) <= 0:
        return None, None, None, {'n': 0}
    fr = fr_ref if fr_ref is not None else topo.frame(np.asarray(V_ref, np.float64))
    T = topo.T
    sgn = outward_sign(V_ref, T, fr['centre'])
    if h0_mm is None:                                  # the branch's calibrated offset (N9)
        h0_mm = H0_MM['coil' if coil is not None else 'plain']
    above = (float(p.get('above_mm', 0.0)) + float(h0_mm)) * 1e-3
    anchor, arec = None, None
    if anchor_roots is not None:                       # legacy's measured hairline, on V_ref (N9 as ruled 15 Nov)
        at, ab = np.asarray(anchor_roots[0], np.int64), np.asarray(anchor_roots[1], np.float64)
        ea = (ab * np.asarray(sc_ref['edge_dist'], np.float64)[at]).sum(1)
        Pa = (ab[:, :, None] * np.asarray(V_ref, np.float64)[at]).sum(1)
        anchor = anchor_curve(ea, azimuth(Pa, fr['centre']), **ANCHOR)
        arec = {'roots': int(len(at)), 'curve_mm_min_med_max': [round(1e3 * float(x), 3) for x in
                                                                (anchor[1].min(), np.median(anchor[1]), anchor[1].max())],
                'curve_sha256': hashlib.sha256(np.ascontiguousarray(anchor[0], '<f8').tobytes()
                                               + np.ascontiguousarray(anchor[1], '<f8').tobytes()).hexdigest(),
                **ANCHOR}
    tri, bary, rrec = band_roots(T, V_ref, sc_ref['edge_dist'], fr['centre'], int(p['n']),
                                 float(p.get('band_mm', 4)) * 1e-3, above, float(p.get('sector_deg', 70)), seed,
                                 anchor=anchor)
    Nv = sgn * _sf.vertex_normals(V_tgt, T)
    B, brec = build(V_tgt, T, Nv, tri, bary, p, seed, coil)
    brec.update(roots=rrec, band_mm=[round(1e3 * above - float(p.get('band_mm', 4)), 3), round(1e3 * above, 3)],
                h0_mm=float(h0_mm), branch='coil' if coil is not None else 'plain', anchor=arec,
                sector_deg=float(p.get('sector_deg', 70)), rule='stable_v1', normal_sign=sgn)
    return B, tri, bary, brec
