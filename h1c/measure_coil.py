"""H1c measure tool: the agent's numeric perception of a coily groom (pure numpy; runs in Blender or plain Python).
chargen, 2026-11-09.

  m = measure(P, frame=fr, field=HeadField, coil=resolved_params, info=generator_info, scalp_area_m2=A)
  python -I h1c/measure_coil.py --npz FILE.npz [--key strands] [--n 2000] --out OUT.json     # any strand file

Numbers (all on a seeded sample of strands; arc-length resampling at 0.1 mm where a curve measure needs it):
  curv_radius_mm      per strand: median circumradius of point triples (i-2, i, i+2) at 0.1 mm spacing (H0's measure,
                      at a fixed spacing so it does not depend on the point count); p10/p50/p90 over strands, and the
                      curvature kappa = 1 / r in /mm (Lasisi et al. 2021 range 0.1-2 /mm)
  stretch25           per strand: median chord / arc over ~25 mm windows (bench/h0_difflocks_convert.windowed_stretch,
                      same definition; copied here because that file is not committed)
  visible_fraction    chord(root -> tip) / arc per strand (1 - shrinkage of the whole strand, centre-line bends included)
  points_per_turn     per strand: 2 pi / (95th percentile of the tangent turning angle per segment) = points per full
                      turn of the tangent at the strand's tightest 5 % (note 2.1 needs >= 8); and the segment length
  standoff_mm         per strand: largest distance of a point from the head (head field); p50/p90 (volume, loft)
  volume              occupancy of 2 mm voxels by all points (litres) and the hair mass extent around the head
  density_cm2         strands / scalp area (when the area is given)
  phase_coherence     mean cosine between the coil displacement vectors (point minus 1-pitch moving average) of root
                      pairs: 'within_clump' (same clump, or roots < 1.2 mm apart without clump ids) and
                      'neighbour_clumps' (different clumps whose roots are 2-6 mm apart). Corkscrews all in phase -> ~1;
                      independent curls -> ~0
  switchbacks_per_100mm  handedness reversals: sign changes of the smoothed torsion along the strand (hysteresis)
  checks              pass/fail per item against the research note's bands and the type/style bands below
"""
import argparse
import json
import math

import numpy as np

# Bands per type: curvature radius p50 [mm], stretch25 p50, max visible fraction. [I] calibrated inside the note's
# ranges (Lasisi 0.1-2 /mm; note 2.8 table; shrinkage of type 4 ~70 %, note 2.8 item 7).
TYPE_BANDS = {'3c': {'r50': [2.0, 6.0], 'stretch': [0.35, 0.80], 'vis_max': 0.65},
              '4a': {'r50': [1.1, 3.2], 'stretch': [0.22, 0.65], 'vis_max': 0.5},
              '4b': {'r50': [0.6, 2.0], 'stretch': [0.15, 0.55], 'vis_max': 0.45},
              '4c': {'r50': [0.35, 1.3], 'stretch': [0.12, 0.50], 'vis_max': 0.40}}
STYLE_STANDOFF = {'twa': [6.0, 28.0], 'afro_medium': [28.0, 85.0], 'afro_large': [55.0, 150.0], 'puff': [8.0, 120.0]}
DENSITY = [148.0, 161.0]          # hairs/cm^2 of tightly coiled scalp hair (Leerunyakul & Suchonwanit 2020, Table 1, https://pmc.ncbi.nlm.nih.gov/articles/PMC7187942/; 148-160 in
                                  # https://pmc.ncbi.nlm.nih.gov/articles/PMC6219221)
LASISI = [0.1, 2.0]               # fibre curvature /mm (note 2.8)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


def arclen(P):
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    return np.concatenate([np.zeros((len(P), 1)), np.cumsum(seg, 1)], 1)


def resample_step(P, step=1e-4, kmax=20000):
    """Each strand resampled with uniform Catmull-Rom interpolation (what Cycles draws between control points) so no
    sub-segment is longer than `step`; returns a list of (k_i, 3) arrays."""
    out = []
    for i in range(len(P)):
        X = P[i]
        K = len(X)
        seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
        nsub = np.clip(np.ceil(seg / step).astype(int), 1, max(1, kmax // max(K, 1)))
        sid = np.repeat(np.arange(K - 1), nsub)
        t = np.concatenate([np.arange(k) / k for k in nsub])[:, None]
        p1, p2 = X[sid], X[sid + 1]
        p0 = X[np.maximum(sid - 1, 0)]
        p3 = X[np.minimum(sid + 2, K - 1)]
        t2, t3 = t * t, t * t * t
        Y = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
        out.append(np.concatenate([Y, X[-1:]], 0))
    return out


def windowed_stretch(Q, window=0.025):
    """bench/h0_difflocks_convert.windowed_stretch (H0's 25 mm-window stretch), copied unchanged."""
    seg = np.linalg.norm(np.diff(Q, axis=1), axis=2)
    cum = np.concatenate([np.zeros((len(Q), 1)), np.cumsum(seg, axis=1)], axis=1)
    L = cum[:, -1]
    K = Q.shape[1]
    w = np.rint(window / np.maximum(L / (K - 1), 1e-12)).astype(int)
    out = np.full(len(Q), np.nan)
    for ww in np.unique(w[(w >= 1) & (w <= K - 1) & (L >= window)]):
        m = np.nonzero((w == ww) & (L >= window))[0]
        q, c = Q[m], cum[m]
        r = np.linalg.norm(q[:, ww:] - q[:, :-ww], axis=2) / np.maximum(c[:, ww:] - c[:, :-ww], 1e-12)
        out[m] = np.median(r, axis=1)
    return out


def _pct(a, qs=(10, 50, 90), nd=3, scale=1.0):
    a = np.asarray(a, np.float64)
    a = a[np.isfinite(a)]
    return {f'p{q}': (round(float(np.percentile(a, q)) * scale, nd) if len(a) else None) for q in qs} | {'n': int(len(a))}


def circumradius(Q, span=2):
    a, b, c = Q[:-2 * span], Q[span:-span], Q[2 * span:]
    ab, bc, ca = np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)
    cr = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return ab * bc * ca / np.maximum(2 * cr, 1e-15)


def torsion_sign_changes(Q, smooth=15, hyst=0.15):
    """Sign changes of the smoothed (normalised) torsion along a resampled strand, with hysteresis."""
    t = _unit(np.diff(Q, axis=0))
    if len(t) < 3 * smooth:
        return 0
    b = np.cross(t[:-1], t[1:])
    tau = (b[:-1] * t[2:]).sum(1) / np.maximum(np.linalg.norm(b[:-1], axis=1) * 1.0, 1e-15)
    k = np.ones(smooth) / smooth
    ts = np.convolve(tau, k, mode='valid')
    ts = ts / max(np.percentile(np.abs(ts), 90), 1e-12)
    state, n = 0, 0
    for v in ts:
        if v > hyst:
            if state == -1:
                n += 1
            state = 1
        elif v < -hyst:
            if state == 1:
                n += 1
            state = -1
    return n


def coil_vectors(Q, win):
    """Displacement of a resampled strand from its moving average over `win` samples (the coil part), unit."""
    if len(Q) <= win + 2:
        return None
    k = np.ones(win) / win
    avg = np.stack([np.convolve(Q[:, d], k, mode='same') for d in range(3)], 1)
    D = Q - avg
    h = win // 2
    return _unit(D[h:-h]) if len(D) > 2 * h + 2 else None


def measure(P, frame=None, field=None, coil=None, info=None, scalp_area_m2=None, n_sample=1500, seed=0,
            radius_root_um=None, roots_all=None):
    """P (S, K, 3) metres (equal point counts). See the module docstring. Returns a JSON-able dict."""
    P = np.asarray(P)                                     # float32 stays float32 (the full groom can be ~1 GB)
    S, K, _ = P.shape
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(S, min(n_sample, S), replace=False))
    Q = P[idx].astype(np.float64)
    out = {'strands': int(S), 'points_per_strand': int(K), 'points_total': int(S * K)}
    L = arclen(Q)[:, -1]
    out['arc_length_mm'] = _pct(L, scale=1e3, nd=2)
    chord = np.linalg.norm(Q[:, -1] - Q[:, 0], axis=1)
    out['visible_fraction'] = _pct(chord / np.maximum(L, 1e-12))
    # curvature at a fixed 0.1 mm step
    R_list = resample_step(Q, 1e-4)
    rmed, kap = [], []
    sb = []
    for q in R_list:
        if len(q) < 12:
            continue
        r = circumradius(q, 2)
        r = np.minimum(r, 10.0)
        rmed.append(np.median(r))
        kap.append(1.0 / np.maximum(r[::5], 1e-6))
        sb.append(torsion_sign_changes(q) / max(len(q) * 1e-4 / 0.1, 1e-6))
    kap = np.concatenate(kap) if kap else np.zeros(0)
    out['curv_radius_mm'] = _pct(np.asarray(rmed), scale=1e3)
    out['curvature_per_mm'] = _pct(kap * 1e-3, qs=(10, 50, 90))
    out['switchbacks_per_100mm'] = _pct(np.asarray(sb), qs=(50, 90))
    # stretch25 on the strands at 0.1 mm (window 25 mm; strands shorter are skipped as in H0)
    # (puff: only the free coil beyond the band; the laid part under the band is stretched on purpose)
    band = None if info is None else info.get('band')
    if band is not None:
        Bc, bn = np.asarray(band['B'], np.float64), np.asarray(band['normal'], np.float64)
        trimmed = []
        for q in R_list:
            above = np.nonzero(((q - Bc) @ bn) > 0.003)[0]
            trimmed.append(q[above[0]:] if len(above) else q[:0])
        R_st = trimmed
        out['stretch25_scope'] = 'puff: free part beyond the band + 3 mm'
    else:
        R_st = R_list
    long_ = [q for q in R_st if len(q) * 1e-4 >= 0.03]
    if long_:
        kk = min(len(q) for q in long_)
        st = []
        for q in long_[:800]:
            st.append(windowed_stretch(q[None, ::max(1, len(q) // 2000)])[0])
        out['stretch25'] = _pct(np.asarray(st))
    else:
        out['stretch25'] = {'p10': None, 'p50': None, 'p90': None, 'n': 0}
    # points per turn and segment length (Delta rule)
    seg = np.diff(Q, axis=1)
    t = _unit(seg)
    ang = np.arccos(np.clip((t[:, 1:] * t[:, :-1]).sum(-1), -1, 1))
    a95 = np.percentile(ang, 95, axis=1)
    out['points_per_turn'] = _pct(2 * math.pi / np.maximum(ang.mean(1), 1e-9), qs=(1, 5, 50), nd=2)   # note 2.1 rule
    out['points_per_turn_local'] = _pct(2 * math.pi / np.maximum(a95, 1e-9), qs=(1, 5, 50), nd=2)   # tightest 5 %
    out['segment_mm'] = _pct(np.linalg.norm(seg, axis=2).ravel(), qs=(50, 99), nd=4, scale=1e3)
    # stand-off and volume
    if field is not None:
        cl = field.clearance(Q.reshape(-1, 3)).reshape(Q.shape[:2])
        out['standoff_mm'] = _pct(cl.max(1), scale=1e3, nd=1)
        # beyond the first 4 mm of each strand: next to the root the height map lies above a sloped scalp (the
        # Blender layer checks the root zone exactly with H1's BVH measure)
        sQ = np.concatenate([np.zeros((len(Q), 1)), np.cumsum(np.linalg.norm(np.diff(Q, axis=1), axis=-1), 1)], 1)
        zone = 0.004
        if info is not None and info.get('root_zone') is not None:   # generate's per-strand relaxed root zone
            zone = np.maximum(0.004, np.asarray(info['root_zone'], np.float64)[idx])[:, None]
        far = sQ > zone
        out['inside_field_share'] = round(float((cl[far] < -0.002).mean()), 5) if far.any() else 0.0
    if frame is not None:
        c = np.asarray(frame['centre'])
        X = P[:, ::max(1, K // 64)].reshape(-1, 3).astype(np.float64)
        vox = np.unique(np.floor((X - c) / 0.002).astype(np.int64), axis=0)
        out['volume_litres_2mm_vox'] = round(len(vox) * 8e-9 * 1e3, 3)
        ext = X - c
        out['extent_mm'] = {'x_half': round(1e3 * float(np.percentile(np.abs(ext[:, 0]), 99.5)), 1),
                            'z_top': round(1e3 * float(np.percentile(ext[:, 2], 99.5)), 1),
                            'y_back': round(1e3 * float(np.percentile(ext[:, 1], 99.5)), 1)}
    if scalp_area_m2:
        out['density_cm2'] = round(S / (scalp_area_m2 * 1e4), 1)
    if radius_root_um is not None:
        out['root_radius_um'] = _pct(np.asarray(radius_root_um), qs=(5, 50, 95), nd=2)
    # phase coherence
    pitch = (coil or {}).get('pitch_mm', [1.5])[0] * 1e-3 if coil else 0.0015
    win = max(5, int(round(pitch / 1e-4)))
    clump = None if info is None else np.asarray(info.get('clump'))
    roots = P[:, 0].astype(np.float64)
    pairs_in, pairs_nb = [], []
    cand = rng.choice(S, min(600, S), replace=False)
    for i in cand:
        d = np.linalg.norm(roots - roots[i], axis=1)
        d[i] = np.inf
        if clump is not None:
            same = np.nonzero((clump == clump[i]) & np.isfinite(d))[0]
            nb = np.nonzero((clump != clump[i]) & (d > 0.002) & (d < 0.006))[0]
        else:
            same = np.nonzero(d < 0.0012)[0]
            nb = np.nonzero((d > 0.004) & (d < 0.008))[0]
        if len(same):
            pairs_in.append((i, int(rng.choice(same))))
        if len(nb):
            pairs_nb.append((i, int(rng.choice(nb))))

    def coh(pairs):
        vals = []
        for i, j in pairs[:300]:
            qi, qj = resample_step(P[[i, j]].astype(np.float64), 1e-4)
            n = min(len(qi), len(qj))
            if n < 3 * win:
                continue
            vi, vj = coil_vectors(qi[:n], win), coil_vectors(qj[:n], win)
            if vi is None or vj is None:
                continue
            m = min(len(vi), len(vj))
            lo = int(0.15 * m)
            vals.append(float((vi[lo:m] * vj[lo:m]).sum(1).mean()))
        return (round(float(np.mean(vals)), 3) if vals else None), len(vals)
    ci, ni = coh(pairs_in)
    cn, nn = coh(pairs_nb)
    out['phase_coherence'] = {'within_clump': ci, 'neighbour_clumps': cn, 'pairs': [ni, nn],
                              'clump_ids': clump is not None}
    out['checks'] = checks(out, coil)
    return out


def checks(m, coil):
    typ = (coil or {}).get('type')
    sty = (coil or {}).get('style')
    c = {}

    def put(name, val, lo, hi, src):
        ok = None if val is None else bool((lo is None or val >= lo) and (hi is None or val <= hi))
        c[name] = {'value': val, 'target': [lo, hi], 'pass': ok, 'src': src}
    put('points_per_turn_p1', m['points_per_turn']['p1'], 8.0, None, 'note 2.1: >= 8-10 points per curl turn '
        '(2 pi / mean tangent turning per segment, 1st percentile over strands)')
    put('points_per_turn_local_p1', m['points_per_turn_local']['p1'], 5.0, None, 'tightest 5 % of each strand '
        '(corners of Lame curls): >= 5 so Catmull-Rom keeps them round [I]')
    put('curvature_p50_lasisi', m['curvature_per_mm']['p50'], LASISI[0], LASISI[1], 'note 2.8: Lasisi 0.1-2 /mm')
    if typ in TYPE_BANDS:
        b = TYPE_BANDS[typ]
        put('curv_radius_p50_type', m['curv_radius_mm']['p50'], b['r50'][0], b['r50'][1], f'type {typ} band [I]')
        put('stretch25_p50_type', m['stretch25']['p50'], b['stretch'][0], b['stretch'][1], f'type {typ} band [I]')
        put('visible_fraction_p50', m['visible_fraction']['p50'], None, b['vis_max'], 'note 2.8: shrinkage (type 4 ~70 %)')
        if typ.startswith('4'):
            put('h0_tight_coil_class', 1.0 if (m['curv_radius_mm']['p50'] or 99) < 4.0 and (m['stretch25']['p50'] or 1) < 0.75
                else 0.0, 1.0, None, "H0's tight-coil class: r < 4 mm and stretch < 0.75")
    if sty in STYLE_STANDOFF and 'standoff_mm' in m:
        lo, hi = STYLE_STANDOFF[sty]
        put('standoff_p50_style', m['standoff_mm']['p50'], lo, hi, f'style {sty} band [I]')
    if 'density_cm2' in m and coil is not None:
        f = float(coil.get('decimate', 1.0))
        put('density_cm2', m['density_cm2'], DENSITY[0] * f * 0.97, DENSITY[1] * f * 1.03, 'note 2.1/2.8: 148-161 /cm2')
    pc = m['phase_coherence']['neighbour_clumps']
    put('phase_coherence_neighbours_abs', None if pc is None else abs(pc), None, 0.2,
        'note 2.8: no corkscrews all in phase [I]')
    if 'inside_field_share' in m:
        put('inside_head_field_share', m['inside_field_share'], None, 0.001, 'no strands through the head')
    if 'root_radius_um' in m:
        put('root_radius_um_p50', m['root_radius_um']['p50'], 35.0, 39.0, '35-39 um: the fibre samples of Leerunyakul & Suchonwanit 2020 (groom_coil.ROOT_RADIUS_UM)')
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--key', default='strands')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--type', default='')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    with np.load(a.npz, allow_pickle=False) as z:
        X = z[a.key]
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(len(X), min(a.n, len(X)), replace=False))
        P = np.asarray(X[idx], np.float64)
    m = measure(P, coil={'type': a.type} if a.type else None, n_sample=len(P))
    m['source'] = {'file': a.npz.split('/')[-1], 'key': a.key, 'strands_sampled': int(len(P))}
    json.dump(m, open(a.out, 'w'), indent=1)
    print(json.dumps({k: m[k] for k in ('curv_radius_mm', 'curvature_per_mm', 'stretch25', 'visible_fraction',
                                        'points_per_turn', 'switchbacks_per_100mm', 'phase_coherence')}, indent=0))


if __name__ == '__main__':
    main()
