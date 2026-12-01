"""P1's protective styles on a MetaHuman head: two-strand twists and box braids. chargen mh_hair2, 2026-11-10.
Runs inside Blender 5.2 (mathutils BVH and KD trees). The geometry is hair/p1_hair.py, UNCHANGED: its sections
(box_sections, voronoi_sections), drape, rope_fibres, root_bundles, braids() and twists() are called as they are.
This file is only the adapter between that code (written for the ICT head) and mh_hair's head context:

  scalp        p1_hair.Scalp reads the ICT head (hairtools.scalp_region, 68 landmark ids). Here an object of the same
               class is filled from mh_groom.HeadContext and mh_groom.scalp_region: vertices, outward triangles, vertex
               normals, the scalp mask and scalp triangles, the distance to the hairline (the topology's edge distance),
               a sphere fit, a BVH, and the few landmarks P1 uses (chin, face width, nose) from the UV-defined
               landmarks. Its own methods (sample, push_out) then run unchanged.
  frame        P1 has one constant of the ICT frame in it: p1_hair._rope_chunk orients every plait about the point
               (0, 0, 0.05), the ICT head's centre. A MetaHuman head stands at z = 1.6 m, so all of P1 runs in a
               frame translated by `shift` = (scalp sphere centre) - (0, 0, 0.05), and the strands are moved back.
  colliders    P1 drapes the ropes on the head BVH and on the image's garment. The MetaHuman head mesh already holds
               the bust (neck, shoulders, chest stump below the chin), so the head BVH is both; there is no garment.
               The open bottom of the bust is closed with a fan of triangles in the BVH only: without it a rope end
               below the rim is 'inside' the rim's faces and gets strung along the hem (P1's garment note). The
               shoulder height that tilts gravity (front ropes fall to the front, the others to the back) is the top of
               the bust at |x| > 8 cm, as P1 measures it on the garment.
  face         P1's keep-out box in front of the face, from the mapped landmarks.
  fibres       P1 collides the rope centre lines only. Here the rope fibres also get an exact push out of the head and
               bust (push_fibres: 0.3 mm), with a rule that leaves points beside an edge alone (the rim of the bust).

Measured on the mh01 head dump, laptop, 4 threads, 2026-11-10 (full counts, P1's fibre radii 60 / 40 um):
  twists  length 150 mm, 'down': 127 twists, 37,871 strands (30,251 root fibres + 7,620 rope fibres), K 126,
          1.16 M points written, 10-14 s; 0 of 20,000 sampled points inside the head; lowest point 100 mm below the chin
  braids  length 220 mm, 'middle': 131 braids, 62,598 strands (48,450 + 14,148), K 123, 2.04 M points, 16-20 s;
          0.01 % of sampled points inside (deepest 1.9 mm, root fibres); lowest point 151 mm below the chin, 4 mm
          below the lowest point of the bust (nape braids hang past the bust's higher back rim)
No fibre point lies in front of the face in either.

  g = groom_p1(ctx, params, sc)
    ctx     mh_groom.HeadContext (neutral head)
    sc      mh_groom.scalp_region(ctx, scalp_params)
    params  mh_groom-style groom parameters: {'source': {'kind': 'p1', 'family': 'twists' | 'braids'},
            'p1': {...overrides of p1_hair.person_params: length, width, period, style, row / cell / part_w / part_x /
                   crown_y (braids), spacing / springy / spring_pitch / frizz (twists), fibres, fly, roughness, radial,
                   plus n_roots (roots sampled for the sections), tid (P1's person key; default 'mh<seed>'),
                   head_push_mm (exact BVH push of the rope fibres, 0 = off), fibre_radius_um (default P1's 60)},
            'colour': {...}, 'seed': int, 'density': share of fibres and roots kept (tests), 'thickness': {...}}
    g       a groom dict mh_groom.write(ctx, g, scene) takes unchanged: 'P0' (S, K, 3) float32, every strand resampled
            to K points over its own length, 'counts' (S,) the points P1 gave it (write() subsamples to them: root
            bundles are 8 points, rope fibres up to K), 'radius' (the fibre radius), 'rscale', 'cut', 'bind', 'record',
            'B' / 'Q' / 'F' None, and
            'rooted' (S,) bool: True for the root bundles (first point on the scalp), False for rope fibres (they
            start at the rope's base, above the scalp: no root snap for them).
Not carried over from P1: a separate colour for extension fibre (mh_groom.write gives every strand of a groom one
pigment block, so braid fibre takes the natural shade, P1's 'natural shade' case) and per-image re-draping on a garment.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, 'mh_hair'), os.path.join(ROOT, 'h1'), os.path.join(ROOT, 'h1c'), os.path.join(ROOT, 'harness'),
           os.path.join(ROOT, 'hair')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import mh_groom as mg  # noqa: E402
import mh_topology as mt  # noqa: E402
class _LazyDL:  # difflocks_import is imported at its first use, never at import time (the template load never uses it)
    def __getattr__(self, k):
        try:
            import difflocks_import
        except ModuleNotFoundError as e:
            if e.name != 'difflocks_import':
                raise
            raise ModuleNotFoundError('this step needs harness/difflocks_import.py (the importer for a DiffLocks '
                                      'download), which this repository does not ship', name='difflocks_import') from None
        return getattr(difflocks_import, k)


dl = _LazyDL()
import coilgen as cg  # noqa: E402

P1_CENTRE = np.array([0.0, 0.0, 0.05])        # the point p1_hair._rope_chunk takes as the head centre (ICT frame)
FIBRE_RADIUS_M = 6.0e-5                       # p1_hair.rope_fibres writes 60 um at the root, 50 um at the tip
ROOT_POINTS = 8                               # p1_hair.root_bundles: 8 points per root fibre
FAMILIES = ('twists', 'braids')
N_ROOTS = {'braids': 60000, 'twists': 50000}  # p1_hair.box_sections / voronoi_sections defaults
OWN_KEYS = ('n_roots', 'tid', 'head_push_mm', 'fibre_radius_um')


def log(*a):
    print('[mh_p1]', *a, flush=True)


def _unit(v, eps=1e-12):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def bust_caps(V, T, z_below, centre):
    """Fans that close the open rims of the mesh below z_below (the bottom of the bust; the eye and mouth openings are
    above it and stay open). Returns (cap centre points (m, 3), triangles (k, 3) with centre j as vertex len(V) + j,
    record). Winding: normals point away from `centre`."""
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    Es = np.sort(E, axis=1)
    key = Es[:, 0] * (len(V) + 1) + Es[:, 1]
    _, first, cnt = np.unique(key, return_index=True, return_counts=True)
    rim = Es[first[cnt == 1]]                                  # every open edge: bust bottom, eye and mouth openings
    if len(rim) < 3:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), {'rim_edges': int(len(rim)), 'caps': 0}
    lab = np.arange(len(V))                                   # loops = connected components of the open edges
    for _ in range(len(rim) + 2):
        m = np.minimum(lab[rim[:, 0]], lab[rim[:, 1]])
        new = lab.copy()
        np.minimum.at(new, rim[:, 0], m)
        np.minimum.at(new, rim[:, 1], m)
        if np.array_equal(new, lab):
            break
        lab = new
    cen, tris = [], []
    n_rim = 0
    for loop in np.unique(lab[rim[:, 0]]):
        e = rim[lab[rim[:, 0]] == loop]
        if len(e) < 3 or float(V[np.unique(e)][:, 2].max()) >= z_below:      # a loop wholly below z_below
            continue
        n_rim += len(e)
        c = V[np.unique(e)].mean(0)
        j = len(V) + len(cen)
        a, b = V[e[:, 0]], V[e[:, 1]]
        flip = (np.cross(b - a, c - a) * (c - centre)).sum(1) < 0
        t = np.stack([np.where(flip, e[:, 1], e[:, 0]), np.where(flip, e[:, 0], e[:, 1]), np.full(len(e), j)], 1)
        cen.append(c)
        tris.append(t)
    if not cen:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), {'rim_edges': 0, 'caps': 0, 'open_edges': int(len(rim))}
    cen = np.array(cen)
    return cen, np.concatenate(tris), {'rim_edges': int(n_rim), 'caps': int(len(cen)), 'open_edges': int(len(rim)),
                                       'cap_z': [round(float(z), 4) for z in cen[:, 2]]}


def scalp_adapter(p1, ctx, sc):
    """A p1_hair.Scalp filled from the MetaHuman head context (no ICT head, no hairtools.scalp_region), in P1's frame
    (world - shift). Returns (scalp, shift (3,), shoulder height in P1's frame, record)."""
    from mathutils.bvhtree import BVHTree
    V0, fr = ctx.V0, ctx.fr
    T = dl.orient_outward(V0, ctx.T)                          # same triangle order as ctx.T, outward winding
    mask = np.asarray(sc['verts'], bool)
    S = V0[mask]
    A = np.c_[2 * S, np.ones(len(S))]
    x = np.linalg.lstsq(A, (S ** 2).sum(1), rcond=None)[0]
    c, R = x[:3], float(np.sqrt(x[3] + x[:3] @ x[:3]))
    shift = c - P1_CENTRE
    zc = float(fr['chin'][2])
    caps, cap_t, crec = bust_caps(V0, T, zc - 0.02, c)
    nv = len(V0)
    co = np.concatenate([V0, caps]) - shift
    tris = np.concatenate([T, cap_t]) if len(cap_t) else T
    fn = np.cross(co[T[:, 1]] - co[T[:, 0]], co[T[:, 2]] - co[T[:, 0]])
    nr = np.zeros_like(co)
    for k in range(3):
        np.add.at(nr, T[:, k], fn)
    s = object.__new__(p1.Scalp)
    s.hd = None
    s.co, s.nr, s.tris = co, _unit(nr), tris
    s.nh, s.holes_filled = nv, 0
    s.mask = np.concatenate([mask, np.zeros(len(caps), bool)])
    s.stris = T[np.asarray(sc['tris'], bool)]
    s.c, s.R = P1_CENTRE.copy(), R
    s.frame = {'brow': np.asarray(fr['brow'], np.float64) - shift, 'ear_mid': np.asarray(fr['ear_mid'], np.float64) - shift,
               'centre': P1_CENTRE.copy(), 'radius': R, 'third': float(fr['third'])}
    bd = np.where(mask, np.maximum(np.asarray(sc['edge_dist'], np.float64), 0.0), 0.0)
    s.bd = np.concatenate([bd, np.zeros(len(caps))])
    s.bvh = BVHTree.FromPolygons([tuple(map(float, v)) for v in co], [tuple(map(int, t)) for t in tris])
    a = co[s.stris]
    s.area = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) / 2
    s.zT = float(co[:nv][mask][:, 2].max())
    # the landmarks P1's Colliders read: 1 / 15 = the sides of the face at the ears, 27..35 = the nose, 8 = the chin
    lm = ctx.topo.landmarks(V0)
    L = np.tile(np.asarray(lm['nose_tip'], np.float64), (68, 1))
    L[1], L[15], L[8] = lm['pre_ear_R'], lm['pre_ear_L'], lm['menton']
    if L[15, 0] < L[1, 0]:
        L[[1, 15]] = L[[15, 1]]
    L[27:36, 0] = float(fr['x_mid'])
    s.L = L - shift
    # shoulder height: the top of the bust at |x| > 8 cm (p1_hair.Colliders measures the garment the same way)
    low = ctx.topo.outer & (V0[:, 2] < zc - 0.02)
    sh = low & (np.abs(V0[:, 0] - float(fr['x_mid'])) > 0.08)
    z_sh = float(V0[sh][:, 2].max()) if sh.any() else zc - 0.09
    rec = {'scalp_vertices': int(mask.sum()), 'scalp_triangles': int(len(s.stris)), 'scalp_area_cm2': round(1e4 * float(s.area.sum()), 1),
           'sphere_radius_mm': round(1e3 * R, 1), 'shift': [round(float(v), 4) for v in shift], 'bust_caps': crec,
           'shoulder_z': round(z_sh, 4), 'bust_bottom_z': round(float(V0[low][:, 2].min()) if low.any() else zc, 4),
           'chin_z': round(zc, 4), 'outward_normals_at_scalp': bool(((s.nr[:nv][mask] * (co[:nv][mask] - P1_CENTRE)).sum(1) > 0).mean() > 0.95)}
    return s, shift, z_sh - float(shift[2]), rec


def person(p1, family, p, over, density):
    """P1's parameter draw for (family, tid) with this groom's colour, then the caller's overrides. Returns (P, n_roots,
    fibre compensation)."""
    seed = int(p['seed'])
    col = {'melanin': round(float(p['colour']['melanin']), 4), 'redness': round(float(p['colour']['redness']), 4)}
    P = p1.person_params(family, str(over.get('tid', f'mh{seed}')), col)
    P['colour'] = dict(col, source='groom params')
    if family == 'braids':
        P['ext'] = dict(col, source='natural shade (one pigment block per groom)')
    fib0 = int(P['fibres'])
    for k, v in over.items():
        if k not in OWN_KEYS:
            P[k] = v
    if family == 'braids' and 'part_x' not in over:           # P1 draws the parting with the style; keep them consistent
        if P.get('style') != 'side':
            P['part_x'] = 0.0
        elif abs(float(P.get('part_x', 0.0))) < 1e-6:
            P['part_x'] = 0.028 * (1 if seed % 2 else -1)
    n_roots = int(over.get('n_roots', N_ROOTS[family]))
    P['fibres'] = int(P['fibres'])
    if density < 1.0:
        P['fibres'] = max(4, int(round(P['fibres'] * density)))
        n_roots = max(4000, int(round(n_roots * density)))
    comp = min(2.5, math.sqrt(fib0 / max(P['fibres'], 1))) if P['fibres'] < fib0 else 1.0
    return P, n_roots, comp


def collect(groups):
    """p1_hair.Strands groups -> (P0 (S, K, 3) float32 in P1's frame, counts (S,), rscale (S,), rooted (S,)). Each
    strand's kept points are resampled over K points at equal index steps (mh_groom.write's subsample inverts it)."""
    K = max(g[0].shape[1] for g in groups)
    P0, counts, rscale, rooted = [], [], [], []
    last = len(groups) - 1
    for gi, (X, r0, _r1, lens, _mel, _red) in enumerate(groups):
        n, S, _ = X.shape
        lens = np.clip(np.asarray(lens, np.int64), 2, S)
        out = np.empty((n, K, 3), np.float32)
        for a in range(0, n, 4000):
            ln = lens[a:a + 4000]
            f = np.linspace(0.0, 1.0, K)[None, :] * (ln[:, None] - 1)
            i0 = np.minimum(np.floor(f).astype(np.int64), (ln[:, None] - 2))
            w = (f - i0).astype(np.float32)[..., None]
            rows = np.arange(len(ln))[:, None]
            Xa = X[a:a + 4000]
            out[a:a + 4000] = Xa[rows, i0] * (1 - w) + Xa[rows, i0 + 1] * w
        P0.append(out)
        counts.append(lens.astype(np.int32))
        rscale.append(np.full(n, r0 / FIBRE_RADIUS_M))
        rooted.append(np.full(n, gi == last and S == ROOT_POINTS))
    return np.ascontiguousarray(np.concatenate(P0)), np.concatenate(counts), np.concatenate(rscale), np.concatenate(rooted)


def push_fibres(P, bvh, field, offset, max_dist=0.02, near=0.0015):
    """Exact push of rope fibre points out of the head and bust: a point nearer than `offset` to the surface, or behind
    the face it is nearest to, goes to that face + offset. P (S, K, 3) float32 C-contiguous, changed in place.
    Unlike difflocks_import.push_out (the rule h < offset alone) a point that is farther than `offset` from its nearest
    surface point and NOT behind that face (h > -0.7 x distance) is left alone: it lies beside an edge, e.g. under the
    rim of the bust, where the one face the BVH returns says nothing about inside or outside. With the plain rule
    every braid that hangs past the bust got a point pulled up to the rim (590 of 14,148 fibres with a new segment over
    4 mm on mh01)."""
    from mathutils import Vector
    t0 = time.time()
    flat = P.reshape(-1, 3)
    cand = np.nonzero(field.clearance(flat.astype(np.float64)) < offset + near)[0]
    fn = bvh.find_nearest
    moved = inside = beside = 0
    max_push = 0.0
    for c0 in range(0, len(cand), 200000):
        ids = cand[c0:c0 + 200000]
        new = {}
        for j, (x, y, z) in enumerate(flat[ids].astype(np.float64).tolist()):
            loc, nrm, _, dist = fn(Vector((x, y, z)), max_dist)
            if loc is None:
                continue
            ln = nrm.length
            if ln == 0:
                continue
            nx, ny, nz = nrm.x / ln, nrm.y / ln, nrm.z / ln
            h = (x - loc.x) * nx + (y - loc.y) * ny + (z - loc.z) * nz
            if h >= offset:
                continue
            if dist > offset and h > -0.7 * dist:
                beside += 1
                continue
            if h < 0:
                inside += 1
            q = (loc.x + nx * offset, loc.y + ny * offset, loc.z + nz * offset)
            max_push = max(max_push, math.dist((x, y, z), q))
            new[j] = q
        if new:
            js = np.fromiter(new.keys(), np.int64, len(new))
            flat[ids[js]] = np.array(list(new.values()), np.float32)
            moved += len(new)
    return {'offset_mm': round(offset * 1e3, 2), 'candidates': int(len(cand)), 'points_moved': int(moved),
            'points_inside': int(inside), 'left_beside_an_edge': int(beside),
            'moved_frac': round(moved / max(flat.shape[0], 1), 5), 'max_push_mm': round(1e3 * max_push, 2),
            'seconds': round(time.time() - t0, 2)}


def inside_share(ctx, P0, z_min, n=20000, seed=0):
    """Share of a sample of the points that lie inside the head or bust (nearest face of the outer skin within 3 cm,
    behind its normal), and the deepest one. Points below z_min (the open rim of the bust) are not judged."""
    from mathutils import Vector
    rng = np.random.default_rng([seed, 5])
    S, K, _ = P0.shape
    si = rng.integers(0, S, n)
    ki = (rng.random(n) * (K - 1)).round().astype(int)
    X = P0[si, ki].astype(np.float64)
    X = X[X[:, 2] > z_min]
    n = max(len(X), 1)
    fn = ctx.tree('outer').find_nearest
    h = np.full(n, np.nan)
    for i, (x, y, z) in enumerate(X.tolist()):
        loc, nrm, _, _ = fn(Vector((x, y, z)), 0.03)
        if loc is not None and nrm.length > 0:
            h[i] = ((x - loc.x) * nrm.x + (y - loc.y) * nrm.y + (z - loc.z) * nrm.z) / nrm.length
    ok = np.isfinite(h)
    return {'sample': int(n), 'near_surface': int(ok.sum()), 'inside_share': round(float((h[ok] < 0).sum() / n), 5),
            'inside_deeper_0p5mm_share': round(float((h[ok] < -0.0005).sum() / n), 5),
            'deepest_mm': round(1e3 * float(-h[ok].min()), 2) if ok.any() and h[ok].min() < 0 else 0.0}


def groom_p1(ctx, params, sc):
    """Two-strand twists or box braids (hair/p1_hair.py) on this head. See the module docstring."""
    import p1_hair as p1
    t_all = time.time()
    p = mg.merge(params)
    src = p.get('source') or {}
    family = str(src.get('family', ''))
    if family not in FAMILIES:
        raise ValueError(f"source.family {family!r}: one of {FAMILIES}")
    over = dict(p.get('p1') or {})
    seed = int(p['seed'])
    density = float(p.get('density', 1.0))
    rec = {'params': p, 'kind': 'p1', 'family': family, 'steps': []}

    def step(name, t0, **kw):
        rec['steps'].append({'step': name, **kw, 'seconds': round(time.time() - t0, 2)})

    P, n_roots, comp = person(p1, family, p, over, density)
    t0 = time.time()
    scp, shift, z_sh, arec = scalp_adapter(p1, ctx, sc)
    coll = p1.Colliders(scp, None)
    coll.gz_sh = z_sh
    step('scalp_adapter', t0, **arec, face_box={'half_x_mm': round(1e3 * coll.face_x, 1),
                                               'z_mm_rel_chin': [round(1e3 * (coll.face_z[0] + shift[2] - float(ctx.fr['chin'][2])), 1),
                                                                 round(1e3 * (coll.face_z[1] + shift[2] - float(ctx.fr['chin'][2])), 1)]})
    t0 = time.time()
    rng_sec = np.random.default_rng(p1._h('sec', P['seed']))
    sec = (p1.box_sections if family == 'braids' else p1.voronoi_sections)(scp, P, rng_sec, n_roots=n_roots)
    step('sections', t0, n_roots_sampled=n_roots, roots_kept=int(len(sec['roots'])), sections=int(len(sec['base'])),
         roots_per_section_median=float(sec['median']))
    t0 = time.time()
    out = p1.Strands()
    rng = np.random.default_rng([int(P['seed']), seed])
    info, sec = (p1.braids if family == 'braids' else p1.twists)(scp, P, rng, out, coll, sec)
    step('ropes', t0, **info)
    t0 = time.time()
    P0, counts, rscale, rooted = collect(out.groups)
    step('collect', t0, groups=int(len(out.groups)), strands=int(len(P0)), K=int(P0.shape[1]))
    # exact push of the rope fibres out of the head and bust (P1 collides the rope centre lines only; a twist's spring
    # and a rope's own radius reach past them). In P1's frame, against the BVH with the closed bust bottom.
    push_mm = float(over.get('head_push_mm', 0.3))
    if push_mm > 0 and (~rooted).any():
        t0 = time.time()
        nv = len(ctx.V0)
        field = cg.HeadField(scp.co[:nv][ctx.topo.outer], np.asarray(ctx.fr['centre'], np.float64) - shift)
        Pf = np.ascontiguousarray(P0[~rooted])
        Pb = Pf.copy()
        seg0 = np.linalg.norm(np.diff(Pf, axis=1), axis=2)
        prec = push_fibres(Pf, scp.bvh, field, push_mm * 1e-3)
        seg1 = np.linalg.norm(np.diff(Pf, axis=1), axis=2)
        dmove = np.linalg.norm(Pf - Pb, axis=2)
        deep = dmove > 0.003
        Xd = Pb[deep] + shift
        ez, hw, xm = float(ctx.fr['ear_mid'][2]), float(ctx.fr['half_width']), float(ctx.fr['x_mid'])
        ear = (np.abs(Xd[:, 2] - ez) < 0.04) & (np.abs(Xd[:, 0] - xm) > 0.75 * hw)
        prec['pushed_over_3mm'] = {'points': int(deep.sum()), 'fibres': int(deep.any(1).sum()), 'at_ears': int(ear.sum()),
                                   'below_chin': int((Xd[:, 2] < float(ctx.fr['chin'][2])).sum()),
                                   'above_ears': int(((Xd[:, 2] > ez + 0.04)).sum()),
                                   'move_mm_p50_p95': [round(1e3 * float(v), 2) for v in np.percentile(dmove[deep], [50, 95])] if deep.any() else []}
        del Pb
        P0[~rooted] = Pf
        step('head_push_fibres', t0, **prec, segment_mm_max_before_after=[round(1e3 * float(seg0.max()), 2), round(1e3 * float(seg1.max()), 2)],
             segments_over_4mm_before_after=[int((seg0 > 0.004).sum()), int((seg1 > 0.004).sum())],
             fibres_with_a_new_long_segment=int((((seg1 > 0.004) & (seg0 <= 0.004)).any(1)).sum()))
    P0 += np.asarray(shift, np.float32)                       # back to the world frame
    # P1's own fibre radii (60 um rope fibre, 40 um root fibre): its fibre counts fill the rope at that size. The
    # look's root radius by fibre sample (35-39 um) is for one hair per follicle and is not used here; p1.fibre_radius_um
    # overrides.
    r0 = float(over['fibre_radius_um']) * 1e-6 if over.get('fibre_radius_um') else FIBRE_RADIUS_M
    radius = r0 * comp
    rec['thickness'] = {'root_radius_um': round(radius * 1e6, 2), 'density_comp': round(comp, 3),
                        'root_bundle_radius_um': round(radius * 1e6 * float(rscale[rooted][0]) if rooted.any() else 0.0, 2)}
    # P1's fibre shading over the look (matte natural fibre for twists, a little sheen for braid fibre), as H1c does
    shading = {'roughness': float(P['roughness']), 'radial_roughness': float(P['radial'])}
    if family == 'braids':
        shading['coat'] = float(P.get('coat', 0.0))
    p['colour'] = dict(p['colour'], **shading)
    rec['shading'] = shading
    rec['p1_params'] = json.loads(json.dumps(P, default=float))
    t0 = time.time()
    bind = mt.bind_strands(P0[:, :1].astype(np.float64), ctx.V0, sc['T'])
    step('bind', t0)
    rec['qa'] = inside_share(ctx, P0, arec['bust_bottom_z'] + 0.005, seed=seed)
    zc = float(ctx.fr['chin'][2])
    rec['strands'], rec['points_per_strand'] = int(P0.shape[0]), int(P0.shape[1])
    rec['points'] = int(counts.sum())
    rec['rooted_strands'], rec['rope_fibres'] = int(rooted.sum()), int((~rooted).sum())
    rec['lowest_point_rel_chin_mm'] = round(1e3 * float(P0[..., 2].min() - zc), 1)
    rec['lowest_point_rel_bust_bottom_mm'] = round(1e3 * float(P0[..., 2].min() - arec['bust_bottom_z']), 1)
    rec['seconds'] = round(time.time() - t_all, 2)
    return {'kind': 'p1', 'params': p, 'P0': P0, 'radius': radius, 'rscale': rscale, 'cut': np.ones(len(P0), bool),
            'counts': counts, 'rooted': rooted, 'record': rec, 'B': None, 'Q': None, 'F': None, 'bind': bind}
