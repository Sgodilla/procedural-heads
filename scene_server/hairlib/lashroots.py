"""Lash cards and the root rule (PREREG P16 D5, section 5 L-g; rulings Q14, Q15; rule (c'), ruled 15 Nov 2026 after
19:34 EST). chargen P16, hairlib core: numpy only.

Legacy mh_hair/mh_lashes._scale_cards roots each card at the mean of its 2 vertices nearest the head (a float32 knn
choice: a sub-um change of the rest swaps the pair, and the scaling carries the jump to the whole card; M0's 4b-groom
measured 18-94 um). Rule (c') makes the root a continuous map of the face (D2): per card (>= MIN_CARD_VERTS vertices)

    r_k = sum_i w_i v_i,   w = softmin(d / tau),   d_i = max(0, s_i),

over the card's own vertices v_i, where s_i is the vertex's signed distance to the face's outer skin (exact closest
point, OuterSkin; + outside), all in float64 from the unscaled lash rest and the head rest; tau = TAU_MM. The scaled
vertex is r_k + (v - r_k) L, cast to float32 once; L = 1 returns the rest bytes. Along a perturbation of size dh the
pivot moves |dr_k| <= K_k dh (K_factor, derived in L-g), so a scaled vertex moves <= (|1 - L| K_k + L) dh plus the
float32 cast. Rule (c') stores no per-vertex data; rule_record() is what catalogue.json records (L-g).

Rule (a) (pairs from the lash UV, check_rule_a) failed a3 on mh01 and rule (c) (a fixed nearest-pair table) was
withdrawn (diagnostic (b)); their functions stay for the record and for the tests: nearest_root_pairs is legacy's
choice in float64, the reference the adversarial lash test flips. Lash length, density, material and mascara state are
P19's; this module only scales.
"""
import math

import numpy as np

from . import baby as _baby
from . import surface

MIN_CARD_VERTS = 4          # legacy _scale_cards leaves cards with fewer vertices alone
MARGIN = 0.05               # rule (a3): the root pair is separated from the 3rd vertex by >= MARGIN x the card's extent
RULE = 'c_prime_v1'         # rule (c') (L-g)
TAU_MM = 0.4                # softmin temperature: the largest tau of the registered grid meeting the gap rule (dev)
REACH_MM = 10.0             # the candidate region's first reach; it doubles until every lash distance is below it (L-g)
REACH_MAX_MM = 640.0        # past this the face is refused (a lash vertex 0.64 m from the skin is not a lash)


def rule_record():
    """The lash rule as catalogue.json records it (L-g); the catalogue loader refuses any other record."""
    return {'lash_rule': RULE, 'tau_mm': TAU_MM, 'min_card_verts': MIN_CARD_VERTS}


def face_edges(vi, loop_start, loop_total):
    """Edges (a, b) of every face, from the loop vertex indices and each face's first loop and loop count."""
    vi = np.asarray(vi, np.int64)
    ls = np.asarray(loop_start, np.int64)
    lt = np.asarray(loop_total, np.int64)
    if (lt < 3).any() or int(lt.sum()) != len(vi):
        raise ValueError('loop counts do not cover the loop vertex indices')
    nxt = np.arange(len(vi)) + 1
    last = ls + lt - 1
    nxt[last] = ls
    return np.stack([vi, vi[nxt]], 1)


def card_ids(nv, edges):
    """(number of cards, card id per vertex): connected components by min-label propagation over the edges, numbered
    as mh_lashes.card_stats numbers them (np.unique of the labels, so by each card's lowest vertex index)."""
    ev = np.asarray(edges, np.int64)
    lab = np.arange(int(nv))
    for _ in range(64):
        m = np.minimum(lab[ev[:, 0]], lab[ev[:, 1]])
        new = lab.copy()
        np.minimum.at(new, ev[:, 0], m)
        np.minimum.at(new, ev[:, 1], m)
        if np.array_equal(new, lab):
            break
        lab = new
    else:
        raise RuntimeError('card labels did not settle in 64 rounds')
    ids, inv = np.unique(lab, return_inverse=True)
    return int(len(ids)), inv.astype(np.int64)


def vertex_uv(nv, vi, uv):
    """(uv per vertex float64 (nv, 2), one_uv bool (nv,)): one_uv[v] is True when every loop of v carries exactly the
    same UV (rule (a1)); a vertex in no loop gets NaN and False."""
    vi = np.asarray(vi, np.int64)
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    if len(uv) != len(vi):
        raise ValueError('one UV per loop is needed')
    out = np.full((int(nv), 2), np.nan)
    ok = np.zeros(int(nv), bool)
    order = np.argsort(vi, kind='stable')
    vs, us = vi[order], uv[order]
    starts = np.r_[0, np.nonzero(np.diff(vs))[0] + 1]
    counts = np.diff(np.r_[starts, len(vs)])
    same = np.all(us == np.repeat(us[starts], counts, 0), 1)
    out[vs[starts]] = us[starts]
    ok[vs[starts]] = np.logical_and.reduceat(same, starts)
    return out, ok


def _ends(ids, x, end):
    """ids sorted from the given end of coordinate x (ties by vertex index)."""
    key = x if end == 'min' else -x
    o = np.lexsort((ids, key))
    return ids[o], key[o]


def uv_root_pairs(card, uvv, axis, end, margin=MARGIN):
    """Rule (a) pairs. For every card with >= MIN_CARD_VERTS vertices: the 2 vertices at `end` ('min' or 'max') of UV
    coordinate `axis` (0 = u, 1 = v). Returns (pairs int64 (cards, 2), -1 for a skipped card; gap ratio per card (gap
    between the 2nd and 3rd vertex over the card's extent along the axis); axis_ok per card (the axis is the card's
    larger UV extent, rule (a2))."""
    card = np.asarray(card, np.int64)
    n = int(card.max()) + 1
    pairs = np.full((n, 2), -1, np.int64)
    gap = np.full(n, np.nan)
    axis_ok = np.ones(n, bool)
    for c in range(n):
        ids = np.nonzero(card == c)[0]
        if len(ids) < MIN_CARD_VERTS:
            continue
        x = uvv[ids, axis]
        ext = float(x.max() - x.min())
        axis_ok[c] = ext > float(np.ptp(uvv[ids, 1 - axis]))
        s, ks = _ends(ids, x, end)
        pairs[c] = s[:2]
        gap[c] = float(ks[2] - ks[1]) / ext if ext > 0 else 0.0
    return pairs, gap, axis_ok


def nearest_root_pairs(lash_V, head_V, card):
    """Rule (c) pairs: per card (>= MIN_CARD_VERTS vertices) the 2 vertices nearest the head, by float64 distance to
    the nearest head vertex, ties by vertex index (computed once, on mh01's rest, when the catalogue is built)."""
    card = np.asarray(card, np.int64)
    d = surface.nearest_distance(lash_V, head_V)
    n = int(card.max()) + 1
    pairs = np.full((n, 2), -1, np.int64)
    for c in range(n):
        ids = np.nonzero(card == c)[0]
        if len(ids) < MIN_CARD_VERTS:
            continue
        o = np.lexsort((ids, d[ids]))
        pairs[c] = ids[o][:2]
    return pairs


def convention(card, uvv, lash_V, head_V):
    """(axis, end) of rule (a), fixed by card 0 of the given head (mh01): the axis is card 0's larger UV extent; the
    end is the one whose 2 extreme vertices lie nearer the head."""
    card = np.asarray(card, np.int64)
    ids = np.nonzero(card == 0)[0]
    axis = int(np.ptp(uvv[ids, 1]) > np.ptp(uvv[ids, 0]))
    d = surface.nearest_distance(np.asarray(lash_V, np.float64)[ids], head_V)
    dist = {}
    for end in ('min', 'max'):
        s, _ = _ends(ids, uvv[ids, axis], end)
        dist[end] = float(d[np.searchsorted(ids, s[:2])].mean())
    return axis, ('min' if dist['min'] < dist['max'] else 'max')


def check_rule_a(card, uvv, uv_ok, faces, margin=MARGIN):
    """Rule (a)'s check (PREREG section 5 L-g). faces: [(name, lash_V, head_V)], mh01 first (it fixes the convention).
    Returns a report; report['pass'] is True only when (a1)-(a4) hold for every card on every face."""
    card = np.asarray(card, np.int64)
    name0, lash0, head0 = faces[0]
    axis, end = convention(card, uvv, lash0, head0)
    pairs, gap, axis_ok = uv_root_pairs(card, uvv, axis, end, margin)
    scaled = pairs[:, 0] >= 0
    lash_vertices = np.nonzero(np.isin(card, np.nonzero(scaled)[0]))[0]
    rep = {'axis': 'uv'[axis], 'end': end, 'margin': margin, 'cards': int(len(pairs)), 'cards_scaled': int(scaled.sum()),
           'a1_one_uv': bool(uv_ok[lash_vertices].all()), 'a1_vertices_without_one_uv': int((~uv_ok[lash_vertices]).sum()),
           'a2_axis_every_card': bool(axis_ok[scaled].all()), 'a2_cards_failing': int((~axis_ok[scaled]).sum()),
           'a3_min_gap_ratio': float(np.nanmin(gap[scaled])), 'a3_cards_under_margin': int((gap[scaled] < margin).sum()),
           'a4': {}}
    rep['a3_pass'] = rep['a3_cards_under_margin'] == 0
    for name, lash_V, head_V in faces:
        d = surface.nearest_distance(lash_V, head_V)
        bad = 0
        for c in np.nonzero(scaled)[0]:
            ids = np.nonzero(card == c)[0]
            far, _ = _ends(ids, uvv[ids, axis], 'max' if end == 'min' else 'min')
            if not d[pairs[c]].mean() < d[far[:2]].mean():
                bad += 1
        rep['a4'][name] = {'cards_failing': bad}
    rep['a4_pass'] = all(v['cards_failing'] == 0 for v in rep['a4'].values())
    rep['pass'] = bool(rep['a1_one_uv'] and rep['a2_axis_every_card'] and rep['a3_pass'] and rep['a4_pass'])
    return rep, pairs


# ------------------------------------------------------------------------------------------------------- rule (c')
def outer_triangles(T, outer):
    """The head triangles whose 3 vertices are outer-skin vertices (topo.outer), in T's order."""
    T = np.asarray(T, np.int64)
    outer = np.asarray(outer, bool)
    return T[outer[T].all(1)]


def outward_sign_ref(V_ref, T_outer):
    """+1 or -1: the one orientation decision for the outer skin's vertex normals, made on the reference head V_ref
    (baby.outward_sign about V_ref's mean), never on a target."""
    V_ref = np.asarray(V_ref, np.float64)
    return _baby.outward_sign(V_ref, T_outer, V_ref.mean(0))


def closest_bary(P, A, B, C):
    """Barycentric (u, v, w) (n, 3) of the point of triangle (A[i], B[i], C[i]) closest to P[i]: Ericson, Real-Time
    Collision Detection 5.1.5, its tests in its order (vertex A, vertex B, edge AB, vertex C, edge AC, edge BC, the
    interior); the first test that holds decides. float64, row-paired arrays (n, 3)."""
    P, A, B, C = (np.asarray(x, np.float64) for x in (P, A, B, C))
    n = len(P)
    ab, ac, ap, bp, cp = B - A, C - A, P - A, P - B, P - C
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    out = np.empty((n, 3))
    done = np.zeros(n, bool)

    def put(mask, u, v, w):
        m = mask & ~done
        out[m, 0], out[m, 1], out[m, 2] = u[m], v[m], w[m]
        done[m] = True

    z, o = np.zeros(n), np.ones(n)
    with np.errstate(divide='ignore', invalid='ignore'):
        put((d1 <= 0) & (d2 <= 0), o, z, z)
        put((d3 >= 0) & (d4 <= d3), z, o, z)
        t = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1 - t, t, z)
        put((d6 >= 0) & (d5 <= d6), z, z, o)
        t = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1 - t, z, t)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), z, 1 - t, t)
        den = va + vb + vc
        v, w = vb / den, vc / den
        put(np.ones(n, bool), 1 - v - w, v, w)
    if not np.isfinite(out).all():
        raise ValueError('a degenerate triangle in the closest-point test')
    return out


class ReachExceeded(ValueError):
    """A distance reached the region's reach: the region may not hold the closest triangle."""


class OuterSkin:
    """The exact signed distance to a head's outer skin near a point set (rule (c'), L-g). float64 throughout.

    Region: the outer triangles with a vertex inside the points' box widened by (the largest outer-triangle edge +
    reach). A point of a triangle lies within that edge of each of its vertices, so a triangle outside the region is
    farther than `reach` from every point of the box; signed() raises ReachExceeded on any distance >= reach
    (lash_pivots then doubles the reach), so the region holds the closest triangle. Candidates per point: the region
    triangles whose centroid lies within d_v + rho_t of it (d_v: the nearest region vertex, an upper bound on the
    distance; rho_t: the triangle's centroid-to-vertex radius); a triangle outside that set is farther than d_v, so the
    set holds the closest point. The closest point is exact (closest_bary); ties go to the lower triangle index.
    Sign: that of (p - q) . n(q), with n the vertex normals of the whole outer skin interpolated at q
    (surface.interp_normals), oriented by `sign` (outward_sign_ref, decided on V_ref); 0 counts as +. Only the
    distance is used, never the candidate set (D5); the distances do not depend on the reach that held them."""

    def __init__(self, V, T_outer, sign, box_pts, reach_mm=REACH_MM):
        self.V = surface._f64(V)
        To = surface._tris(T_outer)
        if len(To) == 0:
            raise ValueError('no outer triangles')
        e = np.stack([np.linalg.norm(self.V[To[:, a]] - self.V[To[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))])
        self.emax = float(e.max())
        self.reach = float(reach_mm) * 1e-3
        B = surface._f64(box_pts)
        lo, hi = B.min(0) - (self.emax + self.reach), B.max(0) + (self.emax + self.reach)
        inr = ((self.V[To] >= lo) & (self.V[To] <= hi)).all(2).any(1)
        if not inr.any():
            raise ValueError('no outer triangle near the points')
        self.T = To[inr]
        self.N = float(sign) * surface.vertex_normals(self.V, To)
        self.cen = self.V[self.T].mean(1)
        self.rho = np.linalg.norm(self.V[self.T] - self.cen[:, None, :], axis=2).max(1)
        self.vid = np.unique(self.T)
        self.max_candidates = 0

    def signed(self, P, chunk=64):
        """Signed distance (n,) float64 of every point of P (n, 3) to the outer skin; raises when any |s| >= reach."""
        P = surface._f64(P)
        out = np.empty(len(P))
        Vv = self.V[self.vid]
        for s0 in range(0, len(P), int(chunk)):
            p = P[s0:s0 + int(chunk)]
            dv = np.sqrt(((p[:, None, :] - Vv[None, :, :]) ** 2).sum(2)).min(1)
            dc = np.sqrt(((p[:, None, :] - self.cen[None, :, :]) ** 2).sum(2))
            pi, ti = np.nonzero(dc <= dv[:, None] + self.rho[None, :] + 1e-12)
            b = closest_bary(p[pi], self.V[self.T[ti, 0]], self.V[self.T[ti, 1]], self.V[self.T[ti, 2]])
            Q = surface.evaluate(self.V, self.T, ti, b)
            d = np.linalg.norm(p[pi] - Q, axis=1)
            o = np.lexsort((ti, d, pi))
            first = o[np.r_[True, pi[o][1:] != pi[o][:-1]]]
            if len(first) != len(p):
                raise RuntimeError('a point without a candidate triangle')
            pp, tt, bb = pi[first], ti[first], b[first]
            n = surface.interp_normals(self.N, self.T, tt, bb)
            sg = np.sign(((p[pp] - Q[first]) * n).sum(1))
            sg[sg == 0] = 1.0
            out[s0 + pp] = sg * d[first]
            self.max_candidates = max(self.max_candidates, int(np.bincount(pi).max()))
        if len(out) and not float(np.abs(out).max()) < self.reach:
            raise ReachExceeded(f'a lash distance reaches {1e3 * float(np.abs(out).max()):.2f} mm (the region holds '
                             f'only < {1e3 * self.reach:.0f} mm; L-g)')
        return out


def card_weights(s, tau_mm=TAU_MM):
    """Rule (c')'s weights for one card's vertices from their signed distances s: d = max(0, s) (every vertex inside
    the skin weighs as one on it), w_i = exp(-(d_i - min d) / tau) / sum (a softmin: continuous in d)."""
    d = np.maximum(np.asarray(s, np.float64), 0.0)
    w = np.exp(-(d - d.min()) / (float(tau_mm) * 1e-3))
    return w / w.sum()


def softmin_pivots(co, card, s, tau_mm=TAU_MM):
    """Rule (c')'s pivots: per card with >= MIN_CARD_VERTS vertices, r = sum_i w_i v_i over its own vertices (by
    increasing vertex index), w = card_weights(s of the card). co: the vertices (n, 3) as float64; s: their signed
    distances. Returns (r (cards, 3) float64, NaN rows for the cards left alone; D (cards,) = sum_i w_i |v_i - r|,
    the spread K_factor needs)."""
    co = surface._f64(co)
    card = np.asarray(card, np.int64)
    s = np.asarray(s, np.float64)
    n = int(card.max()) + 1
    r = np.full((n, 3), np.nan)
    D = np.full(n, np.nan)
    for c in range(n):
        ids = np.nonzero(card == c)[0]
        if len(ids) < MIN_CARD_VERTS:
            continue
        w = card_weights(s[ids], tau_mm)
        r[c] = (w[:, None] * co[ids]).sum(0)
        D[c] = float((w * np.linalg.norm(co[ids] - r[c], axis=1)).sum())
    return r, D


def K_factor(D, delta_hat, tau_mm=TAU_MM):
    """The continuity factor of L-g: |r_k(perturbed) - r_k| <= K_k delta_hat when every lash vertex and every skin
    vertex moves <= delta_hat (and s changes sign only through 0). a = 4 delta_hat / tau < 1;
    K = ((1 + a) + 4 e^a D / tau) / (1 - a), D from the base face (softmin_pivots)."""
    tau = float(tau_mm) * 1e-3
    a = 4.0 * float(delta_hat) / tau
    if not a < 1.0:
        raise ValueError(f'delta_hat {delta_hat} is too large for the bound (4 delta_hat / tau = {a:.3f} >= 1)')
    return ((1.0 + a) + 4.0 * math.exp(a) * np.asarray(D, np.float64) / tau) / (1.0 - a)


def signed_distance(head_V, T_outer, sign, P):
    """The exact signed distance (n,) of the world points P to the outer skin (OuterSkin over P's box), the region's
    reach starting at REACH_MM and doubling until every distance is below it (refused past REACH_MAX_MM). Returns
    (s, {'reach_mm', 'max_candidates'})."""
    P = surface._f64(P)
    reach = REACH_MM
    while True:
        skin = OuterSkin(head_V, T_outer, sign, P, reach)
        try:
            s = skin.signed(P)
            return s, {'reach_mm': reach, 'max_candidates': skin.max_candidates}
        except ReachExceeded:
            reach *= 2.0
            if reach > REACH_MAX_MM:
                raise


def cast_term(*arrays):
    """c32 of the per-card lash bound (G1-lash): each build casts its float64 result to
    float32 once (round to nearest, <= ulp/2 per coordinate at |x| <= m, m the largest |coordinate| of the float32
    outputs given), so two builds differ by <= 1 ulp32(m) per coordinate beyond the exact difference; the float64
    arithmetic before the cast adds < 1e-13 m per coordinate, allowed as 1e-12 m. In norm: sqrt(3) (ulp32(m) + 1e-12)."""
    m = max(float(np.abs(np.asarray(a, np.float32)).max()) for a in arrays)
    return math.sqrt(3.0) * (float(np.spacing(np.float32(m))) + 1e-12)


def lash_pivots(lash_co, card, head_V, T_outer, sign, matrix_world=None, tau_mm=TAU_MM):
    """Rule (c') on one face: lash_co, the lash mesh's UNSCALED rest (float32 as the mesh holds it); head_V, the face's
    head rest (world metres); T_outer, outer_triangles(topo.T, topo.outer); sign, outward_sign_ref on V_ref;
    matrix_world, the lash object's (None = identity). Distances are taken in world space; the pivot is the same
    convex combination of the mesh's own coordinates (an affine map keeps it). Returns (r (cards, 3) float64 in the
    mesh's coordinates, NaN rows for cards left alone; info {'s': signed distances (nv,), 'D': spreads (cards,),
    'max_candidates': int})."""
    co = np.asarray(lash_co, np.float32).astype(np.float64)
    if matrix_world is None:
        W = co
    else:
        M = np.asarray(matrix_world, np.float64)
        W = co @ M[:3, :3].T + M[:3, 3]
    s, sk = signed_distance(head_V, T_outer, sign, W)
    r, D = softmin_pivots(co, card, s, tau_mm)
    return r, {'s': s, 'D': D, 'max_candidates': sk['max_candidates'], 'reach_mm': sk['reach_mm']}


def scale_cards(co, card, pivots, length):
    """Every card with a pivot, scaled about it: r + (v - r) x length. co: the lash mesh's float32 vertex coordinates
    (its unscaled rest); the arithmetic is float64 and the result is cast to float32 once. length == 1 returns the
    rest bytes (an exact short-circuit); callers also skip |length - 1| <= 1e-6, as legacy does."""
    co32 = np.asarray(co, np.float32)
    L = float(length)
    if L == 1.0:
        return co32.copy()
    co64 = co32.astype(np.float64)
    out = co64.copy()
    card = np.asarray(card, np.int64)
    pv = np.asarray(pivots, np.float64)
    for c in range(len(pv)):
        if not np.isfinite(pv[c]).all():
            continue
        ids = np.nonzero(card == c)[0]
        out[ids] = pv[c] + (co64[ids] - pv[c]) * L
    return out.astype(np.float32)
