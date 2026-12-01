"""PREREG P16 (draft 3e, with the 15 Nov ruling on its open point) R3 and R4: the per-case continuity rules, numpy only
(no bpy). chargen P16.

A driver (not in this repository: it ran the older character generator) builds a case on a base rest and on a
perturbed rest under 'stable_v1', reads the objects back, and recomputes the build's placement inputs with
hairlib.hair.place_hair(capture=...). This module turns those into the registered checks:
  bounds()        R3 (b)'s per-root bounds B_i (N7, N11), from the reference head and the stores only
  internals()     the near-field quantities of the moved place_points (q, n, wn, new, hh, lift), recomputed with the
                  same float32 arithmetic; the recomputed placed points must equal the build's byte for byte
  pre_compare()   the reports due before any comparison, the omega-ratio stop and the < 2 m assertion
  compare()       R3 (a)-(c) per group, and R4's G3 at a fixed 1 um
  worst_root()    R4 G3's report (A3): the root that moved most and its amplification 1 + omega |loc|
  lash_bound()    R3 (d) and R4 G1-lash per card: |dv| <= (|1 - L| K_k + L) dh + c32 (rule (c'))
  r6_lash()       R6's lash rows (a)-(d) against the golden (rule (c'))
Every bound input comes from the stored strand, the reference head and the base build, never from the comparison.
"""
import math

import numpy as np

UM = 1.0e-6
ROUND2 = 0.72e-6                       # 6 float32 roundings per coordinate per build at < 2 m, two builds
C_FAR, C_NEAR = 2, 21                  # float32 roundings per coordinate at the point's scale (PREREG R3 (c))
SQRT3 = math.sqrt(3.0)


# ------------------------------------------------------------------------------------------------ geometry
def tri_omega(V, T):
    """omega per triangle (per metre of |loc|, per unit vertex move): sqrt(w_t^2 + w_b^2 + w_n^2), w_t = 2/|e1|,
    w_n = (|e1| + |e2|)/A, w_b = w_t + w_n (float64)."""
    V = np.asarray(V, np.float64)
    T = np.asarray(T, np.int64)
    e1, e2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    l1, l2 = np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)
    A = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    w_t = 2.0 / l1
    w_n = (l1 + l2) / np.maximum(A, 1e-30)
    w_b = w_t + w_n
    return np.sqrt(w_t ** 2 + w_b ** 2 + w_n ** 2)


def vertex_kappa(V, T):
    """(kappa_v, area-weighted unit vertex normals): kappa_v = sum_f 2(|e1| + |e2|) / |sum_f e1 x e2|."""
    V = np.asarray(V, np.float64)
    T = np.asarray(T, np.int64)
    e1, e2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    fn = np.cross(e1, e2)
    pf = 2.0 * (np.linalg.norm(e1, axis=1) + np.linalg.norm(e2, axis=1))
    M = np.zeros_like(V)
    K = np.zeros(len(V))
    for j in range(3):
        np.add.at(M, T[:, j], fn)
        np.add.at(K, T[:, j], pf)
    L = np.linalg.norm(M, axis=1)
    kap = np.divide(K, L, out=np.full(len(V), np.inf), where=L > 0)
    N = np.divide(M, L[:, None], out=np.zeros_like(M), where=L[:, None] > 0)
    return kap, N


def kappa_at(kap_v, N_v, tri_verts, bary):
    """kappa_i = sum_k w_k kappa_v,k / |sum_k w_k N_v,k| at roots given as vertex triplets and barycentrics."""
    tv = np.asarray(tri_verts, np.int64)
    w = np.asarray(bary, np.float64)
    num = (w * kap_v[tv]).sum(1)
    den = np.linalg.norm((w[:, :, None] * N_v[tv]).sum(1), axis=1)
    return num / np.maximum(den, 1e-30)


def starts(counts):
    c = np.asarray(counts, np.int64)
    return np.concatenate([[0], np.cumsum(c)[:-1]]) if len(c) else np.zeros(0, np.int64)


# ------------------------------------------------------------------------------------------------ near field
def internals(PL, G, field, V_tgt, n_sign, near, pp, T):
    """The moved place_points' near-field quantities for every anchor of kept group G (reference points), on target
    V_tgt, with its fast path's float32 arithmetic. Returns a dict of per-anchor arrays: idx (point index), tix,
    loc (float32, m), wn, q, nn, new (before the lift), hh, lift (float32), final (the placed point, float32), and
    'far' (every point's far placement, float32)."""
    pts, counts = G['pts'], G['counts']
    Vt = np.asarray(V_tgt, np.float32)
    out = pts + PL.field_on_strands(field, pts, counts, step=int(pp['step']), threads=int(pp.get('threads', 4)))
    ai = np.asarray(G['a_idx'])
    r = {'far': out.astype(np.float32, copy=True), 'idx': ai.astype(np.int64)}
    if not len(ai):
        return r
    Tt = np.asarray(T)
    ft, fb, fn = PL.mt.tri_frames(Vt.astype(np.float64), Tt)
    A0 = Vt[Tt[:, 0]]
    PT = np.ascontiguousarray(np.concatenate([A0, Vt[Tt[:, 1]] - A0, Vt[Tt[:, 2]] - A0, ft, fb, fn], 1), np.float32)
    off = np.float32(pp['offset_mm'] * 1e-3)
    sgn = np.float32(n_sign)
    w = G['a_bary']
    loc = G['a_loc'].astype(np.float32) * np.float32(1e-3)
    h = sgn * loc[:, 2]
    g = PT[G['a_tix']]
    q = g[:, 0:3] + w[:, 1:2] * g[:, 3:6] + w[:, 2:3] * g[:, 6:9]
    nn = g[:, 15:18]
    exact = q + loc[:, 0:1] * g[:, 9:12] + loc[:, 1:2] * g[:, 12:15] + loc[:, 2:3] * nn
    wn = (1.0 - PL.smoothstep(pp['h_lo_mm'] * 1e-3, near, h))[:, None]
    far = out[ai]
    new = wn * exact + (1 - wn) * far
    hh = sgn * ((new - q) * nn).sum(1)
    lift = np.maximum(np.minimum(h, off) - hh, 0.0)
    fin = new + (sgn * lift)[:, None] * nn
    r.update(tix=np.asarray(G['a_tix'], np.int64), loc=loc, h=h, wn=wn[:, 0], q=q, nn=nn, new=new, hh=hh, lift=lift,
             final=fin.astype(np.float32))
    return r


def internals_match(I, placed_pts):
    """Setup check (finding 3): the recomputed new + lift x n equals the build's placed point byte for byte."""
    if 'final' not in I:
        return True
    return bool(np.array_equal(I['final'], np.asarray(placed_pts, np.float32)[I['idx']]))


# ------------------------------------------------------------------------------------------------ bounds and checks
def root_terms(Gk, I, om_ref, om_base, h_lo, near):
    """Per kept strand (in kept order): anchored, factor (1 + omega_ref |loc|), B (m), the base-omega factor, blended,
    nu and lambda (base build), and the base lift / hh at the root."""
    st = starts(Gk['counts'])
    S = len(st)
    pos = np.full(len(Gk['pts']), -1, np.int64)
    pos[I['idx']] = np.arange(len(I['idx']))
    k = pos[st]
    anc = k >= 0
    t = {'anchored': anc, 'factor': np.ones(S), 'factor_base': np.ones(S), 'blended': np.zeros(S, bool),
         'lam': np.zeros(S), 'nu': np.ones(S), 'lift': np.zeros(S, np.float32), 'hh': np.zeros(S, np.float32)}
    if anc.any():
        ka = k[anc]
        loc = np.asarray(Gk['a_loc'], np.float64)[ka] * 1e-3
        L = np.linalg.norm(loc, axis=1)
        tix = I['tix'][ka]
        t['factor'][anc] = 1.0 + om_ref[tix] * L
        t['factor_base'][anc] = 1.0 + om_base[tix] * L
        h = I['h'][ka].astype(np.float64)
        t['blended'][anc] = (h > h_lo) & (h < near)
        wn = I['wn'][ka].astype(np.float64)
        nu = 1.0 + wn * om_base[tix] * L
        t['nu'][anc] = nu
        t['lam'][anc] = nu + 1.0 + om_base[tix] * (np.linalg.norm((I['new'][ka] - I['q'][ka]).astype(np.float64), axis=1)
                                                   + I['lift'][ka].astype(np.float64))
        t['lift'][anc] = I['lift'][ka]
        t['hh'][anc] = I['hh'][ka]
    t['B'] = 2.0 * UM * t['factor']
    return t


def baby_terms(tri_verts, bary, kap_ref, N_ref, kap_base, N_base):
    f = 1.0 + 0.3e-3 * kappa_at(kap_ref, N_ref, tri_verts, bary)
    fb = 1.0 + 0.3e-3 * kappa_at(kap_base, N_base, tri_verts, bary)
    S = len(f)
    return {'anchored': np.zeros(S, bool), 'factor': f, 'factor_base': fb, 'blended': np.zeros(S, bool),
            'lam': np.zeros(S), 'nu': np.ones(S), 'B': 2.0 * UM * f}


def pre_compare(terms, delta_hat, offset_m=1.0e-3):
    """Reports due before any comparison, per group, and the omega-ratio stop: True in 'stop' when some root has
    delta_hat x factor_base + 0.72 um > B_i."""
    B, fb = terms['B'], terms['factor_base']
    lhs = delta_hat * fb + ROUND2
    stop = bool((lhs > B * (1 + 1e-12)).any()) if len(B) else False
    ratio = fb / terms['factor']
    bl = terms['blended']
    near_thr = int((bl & (np.abs(terms.get('hh', np.zeros(len(B))).astype(np.float64) - offset_m)
                          <= 2.0 * UM * terms['lam'])).sum()) if len(B) else 0
    return {'roots': int(len(B)), 'B_um_max': round(float(B.max()) / UM, 4) if len(B) else None,
            'share_B_over_2um': round(float((B > 2.0 * UM * (1 + 1e-12)).mean()), 4) if len(B) else None,
            'omega_base_over_ref_max': round(float(ratio.max()), 4) if len(B) else None,
            'worst_margin_um': round(float((B - lhs).min()) / UM, 4) if len(B) else None,
            'blended': int(bl.sum()), 'blended_within_2um_lambda_of_1mm': near_thr, 'stop': stop}


def arc(P, counts):
    P = np.asarray(P, np.float64)
    c = np.asarray(counts, np.int64)
    S = len(c)
    sid = np.repeat(np.arange(S), c)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    same = sid[1:] == sid[:-1]
    L = np.bincount(sid[1:][same], weights=seg[same], minlength=S)
    cum = np.zeros(len(P))
    cs = np.concatenate([[0.0], np.cumsum(np.where(same, seg, 0.0))])
    cum = cs - cs[starts(c)][sid]
    return L, cum, sid, same


def eps(P, c):
    m = np.abs(np.asarray(P, np.float64)).max(1)
    e = np.floor(np.log2(np.maximum(m, 1e-300)))
    return c * SQRT3 * np.exp2(e - 24)


def worst_root(dr, terms, ids, delta_hat, fixed_um):
    """R4 G3's report (report only, never changes 'pass'): the root that moved most, its movement over
    delta_hat, and its first-order amplification 1 + omega |loc| on the reference head (factor_ref) and on A's rest
    (factor_base); for baby roots 1 + 0.3 mm kappa. A crash is reported as not measured (NIT 7)."""
    try:
        if not len(dr):
            return None
        w = int(np.argmax(dr))
        r = {'strand_id': int(np.asarray(ids)[w]), 'um': round(float(dr[w]) / UM, 4),
             'over_delta_hat': round(float(dr[w]) / delta_hat, 4) if delta_hat > 0 else None,
             'roots_over_bar': int((dr > fixed_um * UM).sum())}
        if terms is not None:
            if len(terms['factor']) != len(dr):
                raise ValueError(f'{len(terms["factor"])} root terms for {len(dr)} roots')
            r.update(factor_ref=round(float(terms['factor'][w]), 4), factor_base=round(float(terms['factor_base'][w]), 4),
                     anchored=bool(terms['anchored'][w]))
        return r
    except Exception as e:  # noqa: BLE001
        return {'not_measured': f'{type(e).__name__}: {e}'}


def compare(name, base, pert, terms, delta_hat, Gk=None, Ib=None, Ip=None, cell=None, fixed_um=None):
    """R3 (a)-(c) for one group (fixed_um None), or R4's G3 at a fixed root bound (fixed_um). base / pert: the placed
    groups as built (pts float32, counts, ids, r_tri, r_bary). Returns the group's record ('pass' and the parts)."""
    rec = {'group': name}
    ca, cb = np.asarray(base['counts'], np.int64), np.asarray(pert['counts'], np.int64)
    a_ok = (len(ca) == len(cb) and np.array_equal(base['ids'], pert['ids']) and np.array_equal(ca, cb)
            and np.array_equal(base['r_tri'], pert['r_tri']) and np.array_equal(base['r_bary'], pert['r_bary']))
    rec['a'] = {'pass': bool(a_ok), 'strands': [int(len(ca)), int(len(cb))]}
    if not a_ok:
        rec['pass'] = False
        return rec
    Pb, Pp = np.asarray(base['pts'], np.float64), np.asarray(pert['pts'], np.float64)
    st = starts(ca)
    dr = np.linalg.norm(Pp[st] - Pb[st], axis=1)
    if fixed_um is not None:
        rec['g3'] = {'pass': bool((dr <= fixed_um * UM).all()), 'max_um': round(float(dr.max()) / UM, 4) if len(dr) else 0.0}
        dp = np.linalg.norm(Pp - Pb, axis=1)
        rec['points_report'] = {'max_um': round(float(dp.max()) / UM, 4) if len(dp) else 0.0,
                                'p99_um': round(float(np.percentile(dp, 99)) / UM, 4) if len(dp) else 0.0}
        rec['pass'] = rec['g3']['pass']
        rec['g3']['worst_root'] = worst_root(dr, terms, base['ids'], delta_hat, fixed_um)
        return rec
    B = terms['B'].copy()
    lifted = np.zeros(len(B), bool)
    if Ip is not None and terms['blended'].any():
        lp = np.zeros(len(B), np.float32)
        pos = np.full(len(Gk['pts']), -1, np.int64)
        pos[Ip['idx']] = np.arange(len(Ip['idx']))
        k = pos[st]
        lp[k >= 0] = Ip['lift'][k[k >= 0]]
        lifted = terms['blended'] & ((terms['lift'] > 0) | (lp > 0))
        rec['lift_state'] = {'lifted_base': int((terms['blended'] & (terms['lift'] > 0)).sum()),
                             'lifted_pert': int((terms['blended'] & (lp > 0)).sum()),
                             'changed': int((terms['blended'] & ((terms['lift'] > 0) != (lp > 0))).sum())}
    Bb = B + np.where(lifted, 2.0 * UM * terms['lam'], 0.0)
    ok_b = dr <= Bb
    small = terms['factor'] <= 1.5
    rec['b'] = {'pass': bool(ok_b.all()), 'fails': int((~ok_b).sum()),
                'max_ratio': round(float((dr / Bb).max()), 4) if len(dr) else 0.0,
                'max_um_factor_le_1_5': round(float(dr[small].max()) / UM, 4) if small.any() else None,
                'max_um': round(float(dr.max()) / UM, 4) if len(dr) else 0.0}
    dp = np.linalg.norm(Pp - Pb, axis=1)
    Lb, cum, sid, same = arc(Pb, ca)
    Lp = arc(Pp, cb)[0]
    rec['points_report'] = {'max_um': round(float(dp.max()) / UM, 4) if len(dp) else 0.0,
                            'p99_um': round(float(np.percentile(dp, 99)) / UM, 4) if len(dp) else 0.0,
                            'over_2um_plus_1e-3_s': int((dp > 2.0 * UM + 1e-3 * cum).sum())}
    if Gk is None:                                      # baby: (c) is the stored strands' rule
        rec['pass'] = rec['b']['pass']
        return rec
    Lref = arc(Gk['pts'], Gk['counts'])[0]
    nP = len(Pb)
    near = np.zeros(nP, bool)
    nu = np.ones(nP)
    lam_pt = np.zeros(nP)
    if 'tix' in Ib:
        near[Ib['idx']] = True
        Lloc = np.linalg.norm(Ib['loc'].astype(np.float64), axis=1)
        om = terms['om_base_tri'][Ib['tix']]
        nu[Ib['idx']] = 1.0 + Ib['wn'].astype(np.float64) * om * Lloc
        bl = (Ib['wn'] > 0) & (Ib['wn'] < 1)
        lam = nu[Ib['idx']] + 1.0 + om * (np.linalg.norm((Ib['new'] - Ib['q']).astype(np.float64), axis=1)
                                          + Ib['lift'].astype(np.float64))
        lam_pt[Ib['idx'][bl]] = lam[bl]
    segn = same & (near[:-1] | near[1:])
    N = np.bincount(sid[1:][segn], weights=(nu[:-1] + nu[1:])[segn], minlength=len(ca))
    Lam = np.bincount(sid, weights=2.0 * lam_pt, minlength=len(ca))
    seg = np.diff(Pb, axis=0)
    sl = np.linalg.norm(seg, axis=1)
    t = np.divide(seg, sl[:, None], out=np.zeros_like(seg), where=sl[:, None] > 0)
    w = np.zeros(nP)
    inner = np.zeros(nP, bool)
    inner[1:-1] = same[:-1] & same[1:]
    j = np.nonzero(inner)[0]
    w[j] = np.linalg.norm(t[j - 1] - t[j], axis=1)
    w[st] = 1.0
    w[st + ca - 1] = 1.0
    c = np.where(near, C_NEAR, C_FAR)
    R = np.bincount(sid, weights=(eps(Pb, c) + eps(Pp, c)) * w, minlength=len(ca))
    bound = 2.0 * UM + 2.0 * SQRT3 * delta_hat * Lref / float(cell) + delta_hat * (N + Lam) + R
    dL = np.abs(Lp - Lb)
    rec['c'] = {'pass': bool((dL <= bound).all()), 'fails': int((dL > bound).sum()),
                'median_bound_um': round(float(np.median(bound)) / UM, 4) if len(bound) else None,
                'max_ratio': round(float((dL / bound).max()), 4) if len(bound) else 0.0}
    rec['near_root_share'] = round(float(terms['anchored'].mean()), 4) if len(ca) else 0.0
    rec['root_nu_p50_max'] = [round(float(np.median(terms['nu'])), 4), round(float(terms['nu'].max()), 4)] if len(ca) else None
    rec['pass'] = rec['b']['pass'] and rec['c']['pass']
    return rec


def part_cov(TN, nv, T, V_ref, r_tri, r_bary, sv, params):
    """R3 (f)'s part-rule decision as tint_weights_stable takes it on the reference head: (cov mask, branch, ref)."""
    st = dict({'strength': 0.5, 'full_cm2': 80.0, 'part': 1.0, 'part_lo': 0.4, 'part_hi': 0.75, 'edge_mm': 5.0}, **(params or {}))
    full = float(st['full_cm2']) * 1e4
    sv = np.asarray(sv, bool)
    mass_r, area_r, E_r = TN._density(nv, T, V_ref, r_tri, r_bary)
    dens_r = TN._blur(mass_r / np.maximum(area_r, 1e-12), 1, area_r, E_r)
    d2_r = TN._blur(dens_r, 2, area_r, E_r)
    cov = sv & (dens_r >= full)
    branch = bool(cov.sum() > 50)
    ref = float(np.median(d2_r[cov])) if branch else full
    return cov, branch, ref


# ------------------------------------------------------------------------------------------------ R6 (sanity, ruled bounds)
def r6_branch(PL, G, ids):
    """(linear, uniform, M, ext mm) that field_on_strands takes for the kept subset `ids` of stored group G."""
    sub = PL.subset(G, np.isin(np.arange(len(G['counts'])), ids))
    counts = np.asarray(sub['counts'], np.int64)
    if not len(counts):
        return None
    pts, S, st = sub['pts'], len(counts), starts(counts)
    ext = 0.0
    for i in np.unique(np.linspace(0, S - 1, min(S, 300)).astype(np.int64)):
        seg = pts[st[i]:st[i] + counts[i]]
        ext = max(ext, float(np.abs(seg - seg[0]).sum(1).max()))
    lin = ext <= 0.04
    M = None if lin else int(np.clip(min(math.ceil(int(counts.max()) / 4) + 1, math.ceil(ext / 0.008) + 2), 3, 128))
    return [bool(lin), bool(int(counts.min()) == int(counts.max())), M, round(1e3 * ext, 3)]


def ks_stat(a, b):
    a, b = np.sort(np.asarray(a, np.float64)), np.sort(np.asarray(b, np.float64))
    x = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, x, side='right') / len(a) - np.searchsorted(b, x, side='right') / len(b)).max())


def ks_crit(m, n1, n2, alpha_total=0.01):
    alpha = alpha_total / max(int(m), 1)
    return math.sqrt(-math.log(alpha / 2) / 2) * math.sqrt((n1 + n2) / (n1 * n2))


def r6_trim(PL, G_stored, kept_l, P_l, counts_l, kept_s, P_s, counts_s):
    """R6 trim (N6 refined): kept counts within max(1, ceil(3 %)); over the common ids p99 |dp| <= 0.5 mm and max <= 1 mm
    where both take the same field_on_strands branch and M (else reported)."""
    kept_l, kept_s = np.asarray(kept_l, np.int64), np.asarray(kept_s, np.int64)
    tol = max(1, math.ceil(0.03 * len(kept_l)))
    r = {'kept_legacy': int(len(kept_l)), 'kept_stable': int(len(kept_s)), 'tol': tol,
         'count_pass': abs(len(kept_s) - len(kept_l)) <= tol}
    cl, cs = np.asarray(counts_l, np.int64), np.asarray(counts_s, np.int64)
    common = np.intersect1d(kept_l, kept_s)
    il, is_ = np.searchsorted(kept_l, common), np.searchsorted(kept_s, common)
    if not np.array_equal(cl[il], cs[is_]):
        r['point_count_mismatch'] = True
        r['point_pass'] = False
        return r
    n = cl[il]
    k = np.arange(int(n.sum())) - np.repeat(starts(n), n)
    gl = np.repeat(starts(cl)[il], n) + k
    gs = np.repeat(starts(cs)[is_], n) + k
    dp = np.linalg.norm(np.asarray(P_l, np.float64)[gl] - np.asarray(P_s, np.float64)[gs], axis=1)
    bl, bs = r6_branch(PL, G_stored, kept_l), r6_branch(PL, G_stored, kept_s)
    same = bl is not None and bs is not None and bl[:3] == bs[:3]
    r.update(common=int(len(common)), branch_legacy=bl, branch_stable=bs, same_branch=same,
             dp_mm_p50_p99_max=[round(1e3 * float(x), 4) for x in np.percentile(dp, [50, 99, 100])] if len(dp) else None)
    r['point_pass'] = (bool(np.percentile(dp, 99) <= 5e-4 and dp.max() <= 1e-3) if len(dp) else True) if same else 'reported'
    return r


def r6_baby(P_l, counts_l, rtri_l, rbary_l, P_s, counts_s, rtri_s, rbary_s, edge_dist_ref):
    """R6 baby: equal count; median length within 10 %; median V_ref edge distance at the roots within 1 mm."""
    nl, ns = len(counts_l), len(counts_s)
    r = {'legacy_n': int(nl), 'stable_n': int(ns), 'count_pass': nl == ns}
    if nl and ns:
        ed = np.asarray(edge_dist_ref, np.float64)
        Ll, Ls = arc(P_l, counts_l)[0], arc(P_s, counts_s)[0]
        el = (np.asarray(rbary_l, np.float64) * ed[np.asarray(rtri_l, np.int64)]).sum(1)
        es = (np.asarray(rbary_s, np.float64) * ed[np.asarray(rtri_s, np.int64)]).sum(1)
        r.update(len_mm_median=[round(1e3 * float(np.median(Ll)), 3), round(1e3 * float(np.median(Ls)), 3)],
                 len_pass=bool(abs(np.median(Ls) / np.median(Ll) - 1) <= 0.10),
                 edge_mm_median=[round(1e3 * float(np.median(el)), 3), round(1e3 * float(np.median(es)), 3)],
                 edge_pass=bool(abs(np.median(es) - np.median(el)) <= 1e-3))
    r['pass'] = bool(r['count_pass'] and r.get('len_pass', nl == ns == 0) and r.get('edge_pass', nl == ns == 0))
    return r


# ------------------------------------------------------------------------------------------------ lashes (rule (c'))
def lash_bound(LR, co_b, co_p, card, D, dh, L):
    """R3 (d) and R4 G1-lash (the open point of draft 3e): every vertex of card k moves
    |dv| <= (|1 - L| K_k + L) dh + c32, K_k = lashroots.K_factor(D_k, dh) from the base face (never tuned), dh the
    largest head or lash vertex move, c32 = lashroots.cast_term (sqrt(3) (ulp32 + 1e-12 m)). A card left alone (no
    pivot) keeps its rest: (0 + 1) dh + c32."""
    card = np.asarray(card, np.int64)
    K = np.asarray(LR.K_factor(np.nan_to_num(np.asarray(D, np.float64), nan=0.0), dh), np.float64)
    scaled = np.isfinite(np.asarray(D, np.float64))
    c32 = LR.cast_term(co_b, co_p)
    Kv = np.where(scaled[card], K[card], 0.0)
    Lv = np.where(scaled[card], float(L), 1.0)
    bound = (abs(1.0 - float(L)) * Kv + Lv) * dh + c32
    dv = np.linalg.norm(np.asarray(co_p, np.float64) - np.asarray(co_b, np.float64), axis=1)
    j = int(np.argmax(dv / bound))
    return {'max_um': round(float(dv.max()) / UM, 6), 'max_ratio': round(float((dv / bound).max()), 6),
            'worst': {'vertex': j, 'card': int(card[j]), 'move_um': round(float(dv[j]) / UM, 6),
                      'bound_um': round(float(bound[j]) / UM, 6), 'K': round(float(Kv[j]), 4)},
            'K_med_max': [round(float(np.median(K[scaled])), 3), round(float(K[scaled].max()), 3)],
            'c32_um': round(c32 / UM, 6), 'delta_hat_um': round(dh / UM, 6), 'fails': int((dv > bound).sum()),
            'pass': bool((dv <= bound).all())}


def legacy_pairs_from_golden(co32, g, card, L):
    """Legacy's pair per card as the golden run chose it (PREREG R6 lashes (b)): r = (g - L co) / (1 - L) averaged
    over the card, then the vertex pair whose midpoint is nearest r. Returns (pairs (cards, 2), -1 for cards under 4
    vertices; the largest midpoint residual m; the smallest margin to the next pair m)."""
    co, gg, L = np.asarray(co32, np.float32).astype(np.float64), np.asarray(g, np.float32).astype(np.float64), float(L)
    card = np.asarray(card, np.int64)
    n = int(card.max()) + 1
    pairs = np.full((n, 2), -1, np.int64)
    res, margin = 0.0, np.inf
    for c in range(n):
        ids = np.nonzero(card == c)[0]
        if len(ids) < 4:
            continue
        r = ((gg[ids] - L * co[ids]) / (1.0 - L)).mean(0)
        a, b = np.triu_indices(len(ids), 1)
        e = np.linalg.norm(0.5 * (co[ids[a]] + co[ids[b]]) - r, axis=1)
        o = np.argsort(e, kind='stable')
        pairs[c] = np.sort([ids[a[o[0]]], ids[b[o[0]]]])
        res = max(res, float(e[o[0]]))
        margin = min(margin, float(e[o[1]] - e[o[0]]))
    return pairs, res, margin


def legacy_scale(co32, card, pairs, L):
    """mh_lashes._scale_cards' arithmetic about given pairs (float64, one float32 cast)."""
    co = np.asarray(co32, np.float32).astype(np.float64)
    card = np.asarray(card, np.int64)
    for c in range(len(pairs)):
        if pairs[c, 0] < 0:
            continue
        ids = np.nonzero(card == c)[0]
        root = co[pairs[c]].mean(0)
        co[ids] = root + (co[ids] - root) * float(L)
    return co.astype(np.float32)


def q4mm(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return [round(1e3 * float(v), 4) for v in (x.min(), np.median(x), np.percentile(x, 99), x.max())] if len(x) else None


def r6_lash(co_l, co_s, L, lash=None, counted=True):
    """R6 lashes (PREREG P16 draft 3e, rule (c')). co_l: the golden array (legacy), co_s: the stable build, L: the
    length. lash: {'LR', 'rest' (float32 lash rest), 'card', 'pivots' (stable, rule (c')), 'head', 'To', 'sgn'}.
      (a) L = 1: byte-equal;
      (b) L != 1, counted at L 0.7 and 1.4 (lashes.apply): over the cards with >= 4 vertices, the stable pivot gap
          (signed distance of r_k to the target's outer skin) has p99 <= legacy's p99 + 0.1 mm and max <= legacy's max
          + 0.1 mm; legacy's pivot is the midpoint of the pair inferred from the golden array, whose scaling must
          reproduce the golden bytes (else a setup error: 'setup_error' in the record);
      (c) report: lash vertices inside the head and cards with a vertex inside; each card's lowest-vertex gap
          (min, median, p99, max), stable and legacy;
      (d) report: every vertex's distance to legacy (max, p99);
    and, report only, the cards whose pivot gap is > 0.5 mm (stable, legacy)."""
    co_l64, co_s64 = np.asarray(co_l, np.float64), np.asarray(co_s, np.float64)
    dvv = np.linalg.norm(co_s64 - co_l64, axis=1)
    rec = {'L': float(L), 'd_vertex_to_legacy_mm': {'max': round(1e3 * float(dvv.max()), 4),
                                                     'p99': round(1e3 * float(np.percentile(dvv, 99)), 4)}}
    if abs(float(L) - 1.0) <= 1e-6:
        rec['a_byte_equal'] = bool(np.array_equal(np.asarray(co_s, np.float32), np.asarray(co_l, np.float32)))
        rec['pass'] = rec['a_byte_equal']
        return rec
    LR, card = lash['LR'], np.asarray(lash['card'], np.int64)
    pairs, res, margin = legacy_pairs_from_golden(lash['rest'], co_l, card, L)
    rec['legacy_pairs'] = {'midpoint_residual_um': round(res / UM, 4), 'margin_um': round(margin / UM, 4),
                           'reproduces_golden': bool(np.array_equal(legacy_scale(lash['rest'], card, pairs, L),
                                                                    np.asarray(co_l, np.float32)))}
    if not rec['legacy_pairs']['reproduces_golden']:
        rec['setup_error'] = 'the inferred legacy pairs do not reproduce the golden array'
        rec['pass'] = False
        return rec
    rest64 = np.asarray(lash['rest'], np.float32).astype(np.float64)
    has = pairs[:, 0] >= 0
    piv_l = np.where(has[:, None], rest64[np.maximum(pairs, 0)].mean(1), np.nan)
    piv_s = np.asarray(lash['pivots'], np.float64)
    cs = np.nonzero(has & np.isfinite(piv_s[:, 0]))[0]
    sd = lambda P: LR.signed_distance(lash['head'], lash['To'], lash['sgn'], P)[0]    # noqa: E731
    gs, gl = sd(piv_s[cs]), sd(piv_l[cs])
    qs, ql = q4mm(gs), q4mm(gl)
    m = 0.1
    rec['b_pivot_gap_mm_min_med_p99_max'] = {'stable': qs, 'legacy': ql, 'm_mm': m,
                                             'p99_pass': qs[2] <= ql[2] + m, 'max_pass': qs[3] <= ql[3] + m,
                                             'counted': bool(counted)}
    rec['pivot_gap_over_0.5mm_cards'] = {'stable': int((gs > 0.5e-3).sum()), 'legacy': int((gl > 0.5e-3).sum()),
                                         'cards': int(len(cs))}
    vs, vl = sd(co_s64), sd(co_l64)
    low_s = np.array([vs[card == c].min() for c in cs])
    low_l = np.array([vl[card == c].min() for c in cs])
    rec['c_inside'] = {'stable_vertices': int((vs < 0).sum()), 'legacy_vertices': int((vl < 0).sum()),
                       'stable_cards': int(sum_ints(int((vs[card == c] < 0).any()) for c in cs)),
                       'legacy_cards': int(sum_ints(int((vl[card == c] < 0).any()) for c in cs)),
                       'lowest_vertex_gap_mm_stable': q4mm(low_s), 'lowest_vertex_gap_mm_legacy': q4mm(low_l)}
    b_ok = rec['b_pivot_gap_mm_min_med_p99_max']['p99_pass'] and rec['b_pivot_gap_mm_min_med_p99_max']['max_pass']
    rec['pass'] = bool(b_ok) if counted else None
    return rec


def sum_ints(it):
    """A left-to-right integer sum (no builtin sum: D6 and the Python 3.12 float-sum trap stay out of this file)."""
    t = 0
    for x in it:
        t += int(x)
    return t
