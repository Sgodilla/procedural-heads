"""The stable hairline trim (stable_v1; PREREG P16 draft 2 D1, D2). chargen P16, hairlib core: numpy only.

Legacy mh_store.hairline_trim keeps a root when (edge distance on the TARGET head - noise) > 0 and u < pk, with its
draws seeded by len(group), the length of the group's NAME (C5.13: 'main' and 'part' share a stream), and the thinning
draw made only when a thinning share is set. One sub-um change of the target rest flips a root near the line, and the
kept count moves (M0: p001 80,215 vs 80,216).

hairline_trim_stable is the same rule with three changes:
  - the edge distance is the scalp region's on the REFERENCE head (Q18, Q19: hairline and trim millimetres are measured
    on the reference head), so no keep/drop decision reads the target rest (D2);
  - the draws are full-count by strand id (D1): rng.full_draws(seed, 'trim', group, S, ...), S = the stored group's
    strand count, a fixed group tag instead of len(group);
  - both draws (keep and thin) are always made, in that order.
The noise fields are legacy's (_noise of the reference roots, seeded by the head seed): they never read the target.
"""
import json

import numpy as np

from . import rng as _rng
from .place import GROUPS, HEAD_DEFAULTS, _noise, smoothstep, starts_of, subset

PLAN = (('keep', 'uniform', 1), ('thin', 'uniform', 1))


def scalp_region_ref(topo, V_ref, hairline):
    """The stable scalp region: the moved Topology's scalp mask and signed edge distance, evaluated on the reference
    head V_ref with the call's hairline millimetres. Returns the dict of Topology.scalp plus 'T' (the scalp triangles,
    rows of topo.T) and 'edge_dist' (per vertex, m, + inside)."""
    V = np.asarray(V_ref, np.float64)
    sc = topo.scalp(V, hairline)
    sc['T'] = topo.T[sc['tris']]
    sc['edge_dist'] = topo.edge_distance(sc['verts'], V, max_m=0.04)
    sc['record'] = {'params': sc['params'], 'faces': int(sc['faces'].sum()), 'vertices': int(sc['verts'].sum()),
                    'area_cm2_reference': sc.get('area_cm2'), 'measured_on': 'reference head (stable_v1)'}
    return sc


def hairline_trim_stable(G, roots_ref, edge_dist_ref, head=None, crown_ref=None, group='main'):
    """Which strands of a stored group a head keeps, and their radius scale at the edge (legacy hairline_trim's rule;
    module text for the changes). edge_dist_ref (nv,): the signed edge distance of the stable scalp region on the
    reference head. Returns (keep (S,) bool, rscale (S,) float32, record)."""
    H = json.loads(json.dumps(HEAD_DEFAULTS))
    for k, v in (head or {}).items():
        if isinstance(v, dict) and isinstance(H.get(k), dict):
            H[k].update(v)
        else:
            H[k] = v
    e, th, seed = H['edge'], H['thin'], int(H['seed'])
    S = len(G['counts'])
    d = (G['r_bary'] * np.asarray(edge_dist_ref, np.float32)[G['r_tri']]).sum(1)
    R = np.asarray(roots_ref, np.float64)
    n1 = 0.5 + 0.5 * _noise(R, [seed, 101], (0.02, 0.06))
    n2 = _noise(R, [seed, 102], (0.004, 0.009))
    dd = d - float(e['irregular_mm']) * 1e-3 * n1 - float(e['fine_mm']) * 1e-3 * n2
    draws = _rng.full_draws(seed, 'trim', group, S, PLAN)
    u = draws['keep']
    rooted = G['rooted']
    if group == 'main':
        w = smoothstep(0.0, float(e['width_mm']) * 1e-3, dd)
        pk = float(e['keep_min']) + (1 - float(e['keep_min'])) * w
        keep = (dd > 0) & (u < pk)
        rs = float(e['radius_edge']) + (1 - float(e['radius_edge'])) * w
    else:
        keep = dd > 0.002
        rs = np.ones(S, np.float32)
    rec = {'edge': e, 'dropped_outside_line': int(((dd <= 0) & rooted).sum()),
           'edge_zone_strands': int(((dd > 0) & (dd < float(e['width_mm']) * 1e-3)).sum()), 'rule': 'stable_v1'}
    tw = np.zeros(S, np.float32)
    if crown_ref is not None and (float(th['crown']) > 0 or float(th['top']) > 0):
        c, x_mid, y_front, y_back = crown_ref
        r = np.linalg.norm(R - np.asarray(c, np.float64), axis=1)
        tw = float(th['crown']) * np.exp(-(r / (float(th['crown_radius_mm']) * 1e-3)) ** 2)
        if float(th['top']) > 0:
            lat = np.exp(-((R[:, 0] - x_mid) / 0.035) ** 2)
            along = smoothstep(y_front, y_front + 0.03, R[:, 1]) * (1 - smoothstep(c[1] - 0.01, c[1] + 0.04, R[:, 1]))
            high = smoothstep(c[2] - 0.06, c[2] - 0.02, R[:, 2])
            tw = np.maximum(tw, float(th['top']) * lat * along * high)
        tw = np.clip(tw * (1.0 + 0.35 * _noise(R, [seed, 104], (0.015, 0.04))), 0.0, 0.97).astype(np.float32)
    if float(th['all']) > 0:
        tw = np.maximum(tw, np.float32(th['all']))
    if tw.any():
        keep &= draws['thin'] >= tw
        rec['thinned_share'] = round(float(tw.mean()), 4)
    keep |= ~rooted
    rs = np.where(rooted, rs, 1.0).astype(np.float32)
    rec.update(kept=int(keep.sum()), of=int(S), params={'scalp': H['scalp'], 'thin': th, 'seed': seed})
    return keep, rs, rec


def crown_of(ref_meta):
    """mh_run.trimmed's crown_ref from the reference head's meta."""
    fr = ref_meta['frame']
    return (np.asarray(ref_meta['crown'], np.float64), float(fr['x_mid']), float(fr['trichion'][1]), 0.0)


def trimmed_stable(groups, sc_ref, cfg, ref_meta):
    """Every stored group trimmed by the stable rule, in GROUPS order (D9). Returns ({name: (group subset, rscale of
    the kept strands, kept strand ids, S)}, record)."""
    crown_ref = crown_of(ref_meta)
    out, rec = {}, {}
    for name in [g for g in GROUPS if g in groups]:
        G = groups[name]
        roots = G['pts'][starts_of(G['counts'])]
        keep, rs, rec[name] = hairline_trim_stable(G, roots, sc_ref['edge_dist'], cfg, crown_ref, group=name)
        out[name] = (subset(G, keep), rs[keep], np.nonzero(keep)[0].astype(np.int64), int(len(keep)))
    return out, rec
