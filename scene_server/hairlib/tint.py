"""Scalp tint weights (chargen P16, hairlib core; numpy only).

tint_weights is MOVED unchanged from mh_hair2/mh_store.py (tests/moved_sources.py). Under 'stable_v1' the part
rule's decision (cov.sum() > 50, and the median it then takes) reads the reference head and the topology, never the
target rest: tint_weights_stable, below the stable_v1 marker.
"""
import numpy as np

from .place import smoothstep

def tint_weights(n_verts, T, V, r_tri, r_bary, edge_dist, scalp_verts, params=None):
    """Per-vertex scalp tint weight on the target head from the placed roots, without a distance matrix: every root
    adds its barycentric weights to the three vertices of its triangle (root mass), divided by the vertex's share of
    the scalp area = roots per m2, smoothed once over the mesh edges; weight = strength x min(1, density / full),
    raised to `part` where the twice-smoothed density stays above part_lo..part_hi of the scalp's median (mh_groom's
    part rule: a parting is surrounded by roots), times the ramp over the first edge_mm inside the hairline."""
    st = dict({'strength': 0.5, 'full_cm2': 80.0, 'part': 1.0, 'part_lo': 0.4, 'part_hi': 0.75, 'edge_mm': 5.0}, **(params or {}))
    V = np.asarray(V, np.float64)
    mass = np.zeros(n_verts)
    np.add.at(mass, np.asarray(r_tri).ravel(), np.asarray(r_bary, np.float64).ravel())
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    ta = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6.0
    area = np.zeros(n_verts)
    np.add.at(area, T.ravel(), np.repeat(ta, 3))
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])

    def blur(x, times):
        for _ in range(times):
            s, n = x * area, area.copy()
            np.add.at(s, E[:, 0], (x * area)[E[:, 1]])
            np.add.at(s, E[:, 1], (x * area)[E[:, 0]])
            np.add.at(n, E[:, 0], area[E[:, 1]])
            np.add.at(n, E[:, 1], area[E[:, 0]])
            x = s / np.maximum(n, 1e-12)
        return x
    dens = blur(mass / np.maximum(area, 1e-12), 1)
    full = float(st['full_cm2']) * 1e4
    wv = float(st['strength']) * np.minimum(1.0, dens / full)
    sv = np.asarray(scalp_verts, bool)
    rec = {'params': st, 'roots': int(len(r_tri))}
    if float(st['part']) > 0 and sv.any():
        d2 = blur(dens, 2)
        cov = sv & (dens >= full)
        ref = float(np.median(d2[cov])) if cov.sum() > 50 else full
        f = d2 / max(ref, 1.0)
        wp = float(st['part']) * np.clip((f - float(st['part_lo'])) / max(float(st['part_hi']) - float(st['part_lo']), 1e-6), 0, 1)
        rec['verts_part_raised'] = int((sv & (wp > wv + 0.01)).sum())
        wv = np.maximum(wv, wp)
    ramp = smoothstep(0.0, max(float(st['edge_mm']), 1e-3) * 1e-3, np.asarray(edge_dist, np.float32))
    w = np.where(sv, wv * ramp, 0.0).astype(np.float32)
    rec.update(verts_tinted=int((w > 0.01).sum()), w_max=round(float(w.max()), 3))
    return w, rec


# ---- stable_v1 (new code; not moved) -------------------------------------------------------------------------------
SCALP_TINT_DEFAULTS = {'strength': 0.5, 'radius_mm': 4, 'full': 40, 'part': 1.0, 'part_radius_mm': 10, 'part_lo': 0.4,
                       'part_hi': 0.75, 'edge_mm': 5.0}      # = mh_hair/mh_groom.py DEFAULTS['scalp_tint'] (a test checks)
MOTTLE_DEFAULTS = {'cell_mm': 1.1, 'between': 0.5, 'blotch': 0.25, 'blotch_mm': 14.0}
# = the q defaults of mh_hair2/mh_run.py scalp_mottle and its moved copy bwrite.scalp_mottle (P17 RP1; a test checks)


def _density(n_verts, T, V, r_tri, r_bary):
    """tint_weights' density steps: (root mass, vertex area, edges); the arithmetic of the moved function."""
    V = np.asarray(V, np.float64)
    mass = np.zeros(n_verts)
    np.add.at(mass, np.asarray(r_tri).ravel(), np.asarray(r_bary, np.float64).ravel())
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    ta = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6.0
    area = np.zeros(n_verts)
    np.add.at(area, T.ravel(), np.repeat(ta, 3))
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    return mass, area, E


def _blur(x, times, area, E):
    for _ in range(times):
        s, n = x * area, area.copy()
        np.add.at(s, E[:, 0], (x * area)[E[:, 1]])
        np.add.at(s, E[:, 1], (x * area)[E[:, 0]])
        np.add.at(n, E[:, 0], area[E[:, 1]])
        np.add.at(n, E[:, 1], area[E[:, 0]])
        x = s / np.maximum(n, 1e-12)
    return x


def tint_weights_stable(n_verts, T, V, V_ref, r_tri, r_bary, edge_dist, scalp_verts, params=None):
    """tint_weights under 'stable_v1'. The same weights, with one change: the part rule's decision (which
    vertices are fully covered, cov.sum() > 50, and the median of the twice-smoothed density over them) is taken on
    the REFERENCE head V_ref, never on the target V. The target enters only through continuous maps: the root density
    (mass over the target's vertex areas), its blur, min, clip, max. edge_dist and scalp_verts are the stable scalp
    region's (on the reference head). Returns (w float32 (n_verts,), record)."""
    st = dict({'strength': 0.5, 'full_cm2': 80.0, 'part': 1.0, 'part_lo': 0.4, 'part_hi': 0.75, 'edge_mm': 5.0}, **(params or {}))
    mass, area, E = _density(n_verts, T, V, r_tri, r_bary)
    dens = _blur(mass / np.maximum(area, 1e-12), 1, area, E)
    full = float(st['full_cm2']) * 1e4
    wv = float(st['strength']) * np.minimum(1.0, dens / full)
    sv = np.asarray(scalp_verts, bool)
    rec = {'params': st, 'roots': int(len(r_tri)), 'rule': 'stable_v1: the part rule decided on the reference head'}
    if float(st['part']) > 0 and sv.any():
        d2 = _blur(dens, 2, area, E)
        mass_r, area_r, E_r = _density(n_verts, T, V_ref, r_tri, r_bary)
        dens_r = _blur(mass_r / np.maximum(area_r, 1e-12), 1, area_r, E_r)
        d2_r = _blur(dens_r, 2, area_r, E_r)
        cov = sv & (dens_r >= full)
        branch = bool(cov.sum() > 50)
        ref = float(np.median(d2_r[cov])) if branch else full
        f = d2 / max(ref, 1.0)
        wp = float(st['part']) * np.clip((f - float(st['part_lo'])) / max(float(st['part_hi']) - float(st['part_lo']), 1e-6), 0, 1)
        rec['part_branch_covered'] = branch
        rec['part_ref_density'] = ref
        rec['verts_part_raised'] = int((sv & (wp > wv + 0.01)).sum())
        wv = np.maximum(wv, wp)
    ramp = smoothstep(0.0, max(float(st['edge_mm']), 1e-3) * 1e-3, np.asarray(edge_dist, np.float32))
    w = np.ascontiguousarray(np.where(sv, wv * ramp, 0.0), dtype='<f4')    # P17 RP10: '<f4', C-contiguous, (nv,)
    if w.shape != (int(n_verts),):
        raise ValueError(f'tint_w has shape {w.shape}, not ({int(n_verts)},)')
    rec.update(verts_tinted=int((w > 0.01).sum()), w_max=round(float(w.max()), 3))
    return w, rec
