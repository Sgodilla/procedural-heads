"""Stored hairstyles for MetaHuman heads: groom once on a reference head, place on any head. chargen mh_hair2,
2026-11-10. Pure numpy (the Blender layer is mh_run.py: --job build / place / convert).

Every MetaHuman head has the same faces, so vertex i of the reference head is vertex i of every other head. A style
is fitted and groomed ONCE on the reference head (mh_run.py --job build: mh_hair/mh_groom.py unchanged, on a scalp
region with the lowest hairline any head may ask for) and written as a store file:

  group 'main' (scalp hair), 'fly' (flyaways), 'part' (short hairs in partings); for each group
    pts      (N, 3) float32   every strand point on the REFERENCE head, strand after strand
    counts   (S,)   int32     points per strand
    rad      (N,)   float32   fibre radius per point (root radius, taper and cut ends already in)
    r_tri    (S, 3) int32     vertex ids of the scalp triangle under the root        } the root on the surface, as the
    r_bary   (S, 3) float32   the root's barycentric weights in it                   } brows are bound (mh_topology)
    rooted   (S,)   bool      False for fibres that do not start on the scalp (braid bodies)
    cut      (S,)   bool      blunt (cut) tip
    a_idx    (n,)   int32     points that lie within `near` of the reference skin (scalp, ears, neck, bust) ...
    a_tix    (n,)   int32     ... the skin triangle under each (row of the topology's triangle list; a file that
                              still holds a_tri, the triangle's vertex ids (n, 3), is read too) ...
    a_bary   (n, 3) float32   ... its barycentric weights ...
    a_loc    (n, 3) float16   ... and the point in that triangle's frame (tangent, bitangent, normal), millimetres
  meta JSON: style key and parameters, the build record, the reference head's id and vertex hash, n_sign (which way
  the triangle normals point), near.

place() puts a stored style on another head in three steps, all array arithmetic:
  1. far field   a smooth displacement field D(x) between the two heads: at lattice nodes (12 mm) the inverse-distance
                 weighted mean (1 / (d^2 + eps^2)^2 over ~5,000 surface anchors, one per 8 mm voxel of the reference
                 skin) of the vertex displacements V_target - V_reference; trilinear in between; evaluated at control
                 points along each strand (hair that reaches less than 4 cm from its root: at root and tip only).
                 Hair that hangs free moves with the nearest parts of the head and bust
                 without turning, so it keeps hanging down (a rigid turn with the root triangle swings long hair out).
  2. near field  a point within 2 mm of the reference skin is rebuilt in the frame of the SAME skin triangle on the
                 target (the brows' rule, per point instead of per strand): same height over the same place of the
                 scalp, ear, neck or shoulder. Between 2 mm and `near` the two rules are blended. Roots are such
                 points, so every root lands on the target's scalp exactly.
  3. contact     every near point must keep min(its reference height, offset) over the target triangle's plane; what
                 the blend left lower is lifted along the normal.
mode='frame' is the literal brow rule (each strand rigid in its root triangle's frame); it is kept for the comparison
(mh_run.py --job place --compare) and for nothing else: measured on five trial heads it leaves 0.2-3.5 % of the points
of medium and long styles inside the skin (default rule: 0.04-0.3 %, the same as a full per-head fit) and swings long
hair out by centimetres (out/mh_hair2/timing.md).

Per-head choices are made at placement, not in the store: the hairline (mh_topology scalp parameters on the target +
an irregular edge: hairline_trim()), thinning at the crown, colour and grey share, baby hairs (mh_groom.baby_hairs on
the placed roots).

Also here, used at build time on the reference head (task 3 of the hair2 brief):
  soft_fringe()   replaces the automatic bang trim's flat cut inside a face box (a hard step in the fringe) by a cut
                  line that is level over the middle of the face, falls smoothly to the sides and is uneven per lock
  find_part() / wobble_part()   finds a parting from the strands' fall directions and bends it (smooth sideways
                  noise), so it is not a ruler line
  tint_weights()  per-vertex scalp tint from the placed roots (root mass per vertex area; mh_groom's rule without the
                  pairwise distance matrix), for the target head
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, 'mh_hair'),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import mh_topology as mt  # noqa: E402

FORMAT = 'mh_style_v1'
GROUPS = ('main', 'fly', 'part')
# the scalp region every style is built on: lower (fuller) than any head's own hairline, so a head only ever trims
BUILD_SCALP = {'front_mm': -8.0, 'temple_mm': -8.0, 'sideburn_mm': -8.0, 'nape_mm': -6.0, 'peak_mm': 0.0}
HEAD_DEFAULTS = {
    'scalp': {'front_mm': 0.0, 'temple_mm': 0.0, 'sideburn_mm': 0.0, 'nape_mm': 0.0, 'peak_mm': 0.0},
    'edge': {'irregular_mm': 4.0, 'width_mm': 7.0, 'keep_min': 0.3, 'radius_edge': 0.55, 'fine_mm': 1.2},
    'thin': {'crown': 0.0, 'crown_radius_mm': 45.0, 'top': 0.0, 'all': 0.0},
    'seed': 0,
}
PLACE_DEFAULTS = {'mode': 'field', 'cell_mm': 12.0, 'anchor_cell_mm': 8.0, 'eps_mm': 4.0, 'step': 4,
                  'h_lo_mm': 2.0, 'offset_mm': 1.0, 'threads': 4}


def _pool_map(fn, items, threads=4):
    """fn over items on a few threads (numpy's gathers and arithmetic release the GIL); in order."""
    items = list(items)
    if threads <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=int(threads)) as ex:
        return list(ex.map(fn, items))


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, np.float32) - e0) / max(e1 - e0, 1e-12), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def starts_of(counts):
    c = np.asarray(counts, np.int64)
    return np.concatenate([[0], np.cumsum(c)[:-1]]).astype(np.int64)


def surf(V, tri, bary):
    """Points on the surface: vertex-id triplets (n, 3) and barycentric weights (n, 3)."""
    return (np.asarray(bary, np.float32)[:, :, None] * np.asarray(V, np.float32)[tri]).sum(1)


# ------------------------------------------------------------------------------------------------ store files
def save(path, groups, meta):
    """groups = {'main': {'pts', 'counts', 'rad', 'r_tri', 'r_bary', 'rooted', 'cut', 'a_idx', 'a_tri', 'a_bary',
    'a_loc'}, ...}; meta JSON-able. Written uncompressed (np.savez): a 150 MB style loads in a fraction of a second."""
    arrs = {'meta': np.array(json.dumps(dict(meta, format=FORMAT, groups=[g for g in GROUPS if g in groups]), default=str))}
    dt = {'pts': np.float32, 'counts': np.int32, 'rad': np.float32, 'r_tri': np.int32, 'r_bary': np.float32,
          'rooted': np.bool_, 'cut': np.bool_, 'a_idx': np.int32, 'a_tri': np.int32, 'a_tix': np.int32, 'a_bary': np.float32,
          'a_loc': np.float16}
    for g, G in groups.items():
        for k, t in dt.items():
            if k in G:
                arrs[f'{g}__{k}'] = np.ascontiguousarray(G[k], t)
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arrs)
    os.replace(tmp, path)
    return os.path.getsize(path)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
        if meta.get('format') != FORMAT:
            raise ValueError(f'{path}: not a {FORMAT} file')
        groups = {}
        for g in meta['groups']:
            groups[g] = {k.split('__', 1)[1]: z[k] for k in z.files if k.startswith(g + '__')}
    return groups, meta


def make_group(pts, counts, rad, r_tri, r_bary, cut, rooted=None, anchors=None):
    S = len(counts)
    a = anchors or {'idx': np.zeros(0, np.int32), 'tri': np.zeros((0, 3), np.int32), 'bary': np.zeros((0, 3), np.float32),
                    'loc': np.zeros((0, 3), np.float16)}
    return {'pts': np.ascontiguousarray(pts, np.float32).reshape(-1, 3), 'counts': np.asarray(counts, np.int32),
            'rad': np.ascontiguousarray(rad, np.float32).ravel(), 'r_tri': np.asarray(r_tri, np.int32),
            'r_bary': np.asarray(r_bary, np.float32), 'rooted': np.ones(S, bool) if rooted is None else np.asarray(rooted, bool),
            'cut': np.asarray(cut, bool), 'a_idx': np.asarray(a['idx'], np.int32), 'a_tri': np.asarray(a['tri'], np.int32),
            'a_bary': np.asarray(a['bary'], np.float32), 'a_loc': np.asarray(a['loc'], np.float16)}


def tri_index(T, tri_verts):
    """Row of T for every vertex triplet (n, 3) given in the vertex order of T's rows."""
    T = np.asarray(T, np.int64)
    n = int(T.max()) + 1
    key = (T[:, 0] * n + T[:, 1]) * n + T[:, 2]
    order = np.argsort(key, kind='stable')
    ks = key[order]
    q = np.asarray(tri_verts, np.int64).reshape(-1, 3)
    kq = (q[:, 0] * n + q[:, 1]) * n + q[:, 2]
    pos = np.clip(np.searchsorted(ks, kq), 0, len(ks) - 1)
    if not np.array_equal(ks[pos], kq):
        raise ValueError('vertex triplets that are not rows of T')
    return order[pos].astype(np.int32)


def with_tix(G, T):
    """The group with its anchors' triangles as rows of T (a_tix) instead of vertex triplets (a_tri): a third of the
    bytes, and placement then works from per-triangle frames (48 thousand) instead of per-anchor ones (millions)."""
    if 'a_tix' in G:
        return G
    out = {k: v for k, v in G.items() if k != 'a_tri'}
    out['a_tix'] = tri_index(T, G['a_tri']) if len(G['a_tri']) else np.zeros(0, np.int32)
    return out


def anchors_from_hits(V, T, idx, tri, q):
    """Near-skin anchors from closest-point hits: idx (n,) point ids, tri (n,) triangle ids into T, q (n, 3) the
    closest surface points. Returns ({'idx', 'tri' (vertex ids), 'bary'}, frames (t, b, n), q recomputed)."""
    V = np.asarray(V, np.float64)
    Tt = np.asarray(T)[np.asarray(tri, np.int64)]
    w = mt.barycentric(np.asarray(q, np.float64), V[Tt[:, 0]], V[Tt[:, 1]], V[Tt[:, 2]])
    w = np.clip(w, 0.0, None)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    return {'idx': np.asarray(idx, np.int32), 'tri': Tt.astype(np.int32), 'bary': w.astype(np.float32)}


def anchor_locals(V, anchors, pts):
    """The anchored points in their triangles' frames, millimetres (float16 keeps 0.005 mm at 6 mm)."""
    V = np.asarray(V, np.float64)
    tri, w = anchors['tri'], anchors['bary'].astype(np.float64)
    q = (w[:, :, None] * V[tri]).sum(1)
    t, b, n = mt.tri_frames(V, tri)
    d = np.asarray(pts)[anchors['idx']].astype(np.float64) - q
    loc = np.stack([(d * t).sum(1), (d * b).sum(1), (d * n).sum(1)], 1) * 1e3
    return np.clip(loc, -60.0, 60.0).astype(np.float16)


# ------------------------------------------------------------------------------------------------ far field
class Field:
    """Smooth displacement field between two heads of one topology (docstring of this file, step 1)."""

    def __init__(self, V_ref, V_tgt, lo, hi, cell=0.012, anchor_cell=0.008, eps=0.004, mask=None, chunk=2048):
        t0 = time.time()
        Vr = np.asarray(V_ref, np.float32)
        dV = np.asarray(V_tgt, np.float32) - Vr
        ids = np.nonzero(mask)[0] if mask is not None else np.arange(len(Vr))
        key = np.floor(Vr[ids] / anchor_cell).astype(np.int64)
        key = key[:, 0] * 1000003 + key[:, 1] * 1009 + key[:, 2]
        _, inv = np.unique(key, return_inverse=True)
        na = int(inv.max()) + 1
        cnt = np.bincount(inv, minlength=na).astype(np.float32)[:, None]
        A = np.stack([np.bincount(inv, Vr[ids, k], na) for k in range(3)], 1).astype(np.float32) / cnt
        dA = np.stack([np.bincount(inv, dV[ids, k], na) for k in range(3)], 1).astype(np.float32) / cnt
        pad = 2.0 * cell
        self.cell = float(cell)
        self.lo = (np.asarray(lo, np.float64) - pad).astype(np.float32)
        self.n = (np.ceil((np.asarray(hi, np.float64) + pad - self.lo) / cell).astype(int) + 1)
        gx = [self.lo[k] + np.float32(cell) * np.arange(self.n[k], dtype=np.float32) for k in range(3)]
        nodes = np.stack(np.meshgrid(*gx, indexing='ij'), -1).reshape(-1, 3)
        aa = (A * A).sum(1)[None, :]
        At = np.ascontiguousarray(A.T)
        D = np.empty((len(nodes), 3), np.float32)
        e2 = np.float32(eps * eps)
        for s in range(0, len(nodes), chunk):
            x = nodes[s:s + chunk]
            w = (x * x).sum(1)[:, None] + aa - 2.0 * (x @ At)
            np.maximum(w, 0.0, out=w)
            w += e2
            w *= w
            np.reciprocal(w, out=w)
            D[s:s + chunk] = (w @ dA) / w.sum(1, keepdims=True)
        self.D = D
        self.anchors = int(na)
        self.seconds = round(time.time() - t0, 3)

    def at(self, X):
        """Displacement at points X (m, 3): trilinear; points outside the lattice take the border value."""
        X = np.asarray(X, np.float32)
        g = (X - self.lo) / np.float32(self.cell)
        nx, ny, nz = (int(v) for v in self.n)
        for k, nk in enumerate((nx, ny, nz)):
            np.clip(g[:, k], 0.0, nk - 1.001, out=g[:, k])
        i = g.astype(np.int32)
        f = g - i
        base = (i[:, 0].astype(np.int64) * ny + i[:, 1]) * nz + i[:, 2]
        out = np.zeros((len(X), 3), np.float32)
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        for dx in (0, 1):
            wx = fx if dx else 1 - fx
            for dy in (0, 1):
                wxy = wx * (fy if dy else 1 - fy)
                for dz in (0, 1):
                    w = wxy * (fz if dz else 1 - fz)
                    out += w[:, None] * self.D[base + (dx * ny + dy) * nz + dz]
        return out

    def record(self):
        return {'nodes': int(np.prod(self.n)), 'cell_mm': round(self.cell * 1e3, 1), 'anchors': self.anchors,
                'seconds': self.seconds}


def field_on_strands(field, pts, counts, step=4, spacing=0.008, linear_below=0.04, uniform=True, threads=4):
    """D at every strand point from control points (every `step`-th point of the longest strand or one per `spacing`
    of the strands' reach, whichever is fewer; at least 3 per strand), linear along the strand in between: the field
    changes over centimetres, strand points are 0.2-3 mm apart. Hair whose reach (L1, from the root) stays under
    `linear_below` takes the field at root and tip only."""
    counts = np.asarray(counts, np.int64)
    S = len(counts)
    st = starts_of(counts)
    # short hair needs few control points however many points its coils have: one per `spacing` of its reach
    ext = 0.0
    for i in np.unique(np.linspace(0, S - 1, min(S, 300)).astype(np.int64)):
        seg = pts[st[i]:st[i] + counts[i]]
        ext = max(ext, float(np.abs(seg - seg[0]).sum(1).max()))
    if ext <= linear_below:                                    # short hair: root and tip, straight line between
        cnt32 = counts.astype(np.int32)
        D0 = field.at(pts[st])
        D1 = field.at(pts[st + counts - 1]) - D0
        j = np.arange(len(pts), dtype=np.int32) - np.repeat(st.astype(np.int32), cnt32)
        t = j * np.repeat((1.0 / np.maximum(counts - 1, 1)).astype(np.float32), cnt32)
        out = np.repeat(D1, cnt32, axis=0)
        out *= t[:, None]
        out += np.repeat(D0, cnt32, axis=0)
        return out
    M = int(np.clip(min(math.ceil(int(counts.max()) / max(step, 1)) + 1, math.ceil(ext / spacing) + 2), 3, 128))
    tm = np.linspace(0.0, 1.0, M)
    if uniform and int(counts.min()) == int(counts.max()):     # library styles: K points on every strand, so the
        K = int(counts[0])                                       # interpolation is one (K, M) matrix for all strands
        cidx = np.rint(tm * (K - 1)).astype(np.int64)
        P3 = pts.reshape(S, K, 3)
        Dc = field.at(np.ascontiguousarray(P3[:, cidx]).reshape(-1, 3)).reshape(S, M, 3)
        t = np.arange(K, dtype=np.float64) * ((M - 1) / max(K - 1, 1))
        lo = np.minimum(t.astype(np.int64), M - 2)
        Wm = np.zeros((K, M), np.float32)
        Wm[np.arange(K), lo] = (1.0 - (t - lo)).astype(np.float32)
        Wm[np.arange(K), lo + 1] += (t - lo).astype(np.float32)
        out = np.ascontiguousarray(Dc.transpose(0, 2, 1)).reshape(S * 3, M) @ np.ascontiguousarray(Wm.T)
        return np.ascontiguousarray(out.reshape(S, 3, K).transpose(0, 2, 1)).reshape(-1, 3)
    ci = st[:, None] + np.rint(tm[None, :] * (counts[:, None] - 1)).astype(np.int64)
    Dc = field.at(pts[ci.ravel()])
    scale = np.float32(M - 1) / np.maximum(counts - 1, 1).astype(np.float32)
    out = np.empty((len(pts), 3), np.float32)

    def block(rg):                                             # strands s0..s1 = one contiguous run of points
        s0, s1 = rg
        p0, p1 = int(st[s0]), int(st[s1 - 1] + counts[s1 - 1])
        sid = np.repeat(np.arange(s0, s1, dtype=np.int64), counts[s0:s1])
        t = (np.arange(p0, p1, dtype=np.int64) - st[sid]).astype(np.float32) * scale[sid]
        lo = np.minimum(t.astype(np.int64), M - 2)
        w = (t - lo).astype(np.float32)[:, None]
        base = sid * M + lo
        out[p0:p1] = Dc[base] * (1 - w) + Dc[base + 1] * w
    nb = int(max(1, min(4 * max(int(threads), 1), S // 2000)))
    edges = np.linspace(0, S, nb + 1).astype(np.int64)
    _pool_map(block, [(int(edges[i]), int(edges[i + 1])) for i in range(nb) if edges[i + 1] > edges[i]], threads)
    return out


# ------------------------------------------------------------------------------------------------ placement
def place_points(G, V_ref, V_tgt, field=None, n_sign=1.0, near=0.006, params=None, mask=None, T=None):
    """One group's points on the target head (docstring of this file). Returns (points (N, 3) float32, record)."""
    p = dict(PLACE_DEFAULTS, **(params or {}))
    t0 = time.time()
    pts, counts = G['pts'], G['counts']
    rec = {'mode': p['mode'], 'points': int(len(pts)), 'strands': int(len(counts))}
    if not len(pts):
        return pts.copy(), rec
    Vr, Vt = np.asarray(V_ref, np.float32), np.asarray(V_tgt, np.float32)
    if p['mode'] == 'frame':                                    # the brows' rule: rigid in the root triangle's frame
        tri, w = G['r_tri'], G['r_bary']
        sid = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
        o0, o1 = surf(Vr, tri, w), surf(Vt, tri, w)
        t0_, b0_, n0_ = (a.astype(np.float32) for a in mt.tri_frames(Vr.astype(np.float64), tri))
        t1_, b1_, n1_ = (a.astype(np.float32) for a in mt.tri_frames(Vt.astype(np.float64), tri))
        d = pts - o0[sid]
        out = o1[sid] + (d * t0_[sid]).sum(1, keepdims=True) * t1_[sid] + (d * b0_[sid]).sum(1, keepdims=True) * b1_[sid] \
            + (d * n0_[sid]).sum(1, keepdims=True) * n1_[sid]
        rec['seconds'] = round(time.time() - t0, 3)
        return out.astype(np.float32), rec
    if field is None:
        field = Field(Vr, Vt, pts.min(0), pts.max(0), cell=p['cell_mm'] * 1e-3, anchor_cell=p['anchor_cell_mm'] * 1e-3,
                      eps=p['eps_mm'] * 1e-3, mask=mask)
        rec['field'] = field.record()
    t1 = time.time()
    out = pts + field_on_strands(field, pts, counts, step=int(p['step']), threads=int(p.get('threads', 4)))
    rec['far_s'] = round(time.time() - t1, 3)
    ai = G['a_idx']
    if len(ai):
        t1 = time.time()
        fast = 'a_tix' in G and T is not None
        if fast:                                                 # one row per triangle of the target: corner, two
            Tt = np.asarray(T)                                   # edges and the frame; anchors then gather rows
            ft, fb, fn = mt.tri_frames(Vt.astype(np.float64), Tt)
            A0 = Vt[Tt[:, 0]]
            PT = np.ascontiguousarray(np.concatenate([A0, Vt[Tt[:, 1]] - A0, Vt[Tt[:, 2]] - A0, ft, fb, fn], 1), np.float32)
        off = np.float32(p['offset_mm'] * 1e-3)
        sgn = np.float32(n_sign)
        dev_step = max(1, len(ai) // 200000)

        def near_block(a0):                                      # in blocks: the temporaries stay small, and the
            sl = slice(a0, a0 + 1000000)                         # blocks write different points, so they run on threads
            idx = ai[sl]
            w = G['a_bary'][sl]
            loc = G['a_loc'][sl].astype(np.float32) * np.float32(1e-3)
            h = sgn * loc[:, 2]
            if fast:
                g = PT[G['a_tix'][sl]]
                q = g[:, 0:3] + w[:, 1:2] * g[:, 3:6] + w[:, 2:3] * g[:, 6:9]
                nn = g[:, 15:18]
                exact = q + loc[:, 0:1] * g[:, 9:12] + loc[:, 1:2] * g[:, 12:15] + loc[:, 2:3] * nn
            else:
                tri = G['a_tri'][sl]
                q = surf(Vt, tri, w)
                tt, bb, nn = (a.astype(np.float32) for a in mt.tri_frames(Vt.astype(np.float64), tri))
                exact = q + loc[:, 0:1] * tt + loc[:, 1:2] * bb + loc[:, 2:3] * nn
            wn = (1.0 - smoothstep(p['h_lo_mm'] * 1e-3, near, h))[:, None]
            far = out[idx]
            dv = np.linalg.norm(exact - far, axis=1)[::dev_step]
            new = wn * exact + (1 - wn) * far
            hh = sgn * ((new - q) * nn).sum(1)
            lift = np.maximum(np.minimum(h, off) - hh, 0.0)
            new += (sgn * lift)[:, None] * nn
            out[idx] = new
            return int((lift > 1e-6).sum()), float(lift.max()), dv
        res = _pool_map(near_block, range(0, len(ai), 1000000), int(p.get('threads', 4)))
        lifted, lift_max, dev = sum(r[0] for r in res), max(r[1] for r in res), [r[2] for r in res]
        rec['near_vs_far_mm_p50_p95'] = [round(1e3 * float(x), 3) for x in np.percentile(np.concatenate(dev), [50, 95])]
        rec.update(near_points=int(len(ai)), near_share=round(float(len(ai) / len(pts)), 4),
                   contact_lifted=lifted, contact_lift_max_mm=round(1e3 * lift_max, 3), near_s=round(time.time() - t1, 3))
    rec['seconds'] = round(time.time() - t0, 3)
    return out, rec


def subset(G, keep, threads=4):
    """The group with only the strands keep (S,) bool; anchor indices follow."""
    keep = np.asarray(keep, bool)
    if keep.all():
        return G
    counts = G['counts']
    pm = np.repeat(keep, counts)
    am = pm[G['a_idx']]

    def new_idx():
        new_id = np.cumsum(pm, dtype=np.int64) - 1
        return new_id[G['a_idx'][am]].astype(np.int32)
    jobs = [('pts', lambda: G['pts'][pm]), ('rad', lambda: G['rad'][pm]), ('a_idx', new_idx),
            ('a_bary', lambda: G['a_bary'][am]), ('a_loc', lambda: G['a_loc'][am])]
    for k in ('a_tri', 'a_tix'):
        if k in G:
            jobs.append((k, (lambda k=k: G[k][am])))
    out = dict(G)
    out.update(dict(_pool_map(lambda kv: (kv[0], kv[1]()), jobs, threads)))     # the big gathers, side by side
    out.update(counts=counts[keep], r_tri=G['r_tri'][keep], r_bary=G['r_bary'][keep], rooted=G['rooted'][keep], cut=G['cut'][keep])
    return out


# ------------------------------------------------------------------------------------------------ per-head hairline
def _noise(X, seed, lam, k=5):
    """Smooth noise in about [-1, 1] on points X (m, 3): k plane waves of wavelength lam[0]..lam[1] (metres)."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(k, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    wv = d * (2 * math.pi / rng.uniform(lam[0], lam[1], (k, 1)))
    ph = rng.uniform(0, 2 * math.pi, k)
    return (np.sin(np.asarray(X, np.float64) @ wv.T + ph).sum(1) / math.sqrt(k / 2.0)).astype(np.float32)


def hairline_trim(G, roots_ref, edge_dist, head=None, crown_ref=None, group='main'):
    """Which strands of a stored group a head keeps, and their radius scale at the edge.
    edge_dist (nv,): signed distance (m, + inside) of every vertex from THIS head's hairline
    (mh_topology.Topology.edge_distance of the head's own scalp region). roots_ref (S, 3): the roots on the reference
    head (the noise is a function of the place on the scalp, seeded per head). A root at distance d behind the line is
      dropped                      when d' = d - irregular x n1 - fine x n2 < 0   (n1: 2-6 cm waves in 0..1, n2: 4-9 mm)
      kept with probability        keep_min + (1 - keep_min) smoothstep(0, width, d'), radius x radius_edge..1
    so the line undulates, differs per head seed, and thins toward the skin. thin: {'crown': share removed at the
    crown, falling off over crown_radius_mm; 'top': share removed along the midline in front of the crown; 'all'}.
    crown_ref = (crown point on the reference (3,), x_mid, front y, back y). Fine groups ('fly', 'part') are only cut
    at the line. Returns (keep (S,) bool, rscale (S,) float32, record)."""
    H = json.loads(json.dumps(HEAD_DEFAULTS))
    for k, v in (head or {}).items():
        if isinstance(v, dict) and isinstance(H.get(k), dict):
            H[k].update(v)
        else:
            H[k] = v
    e, th, seed = H['edge'], H['thin'], int(H['seed'])
    S = len(G['counts'])
    d = (G['r_bary'] * np.asarray(edge_dist, np.float32)[G['r_tri']]).sum(1)
    R = np.asarray(roots_ref, np.float64)
    n1 = 0.5 + 0.5 * _noise(R, [seed, 101], (0.02, 0.06))
    n2 = _noise(R, [seed, 102], (0.004, 0.009))
    dd = d - float(e['irregular_mm']) * 1e-3 * n1 - float(e['fine_mm']) * 1e-3 * n2
    rng = np.random.default_rng([seed, 103, len(group)])
    u = rng.random(S)
    rooted = G['rooted']
    if group == 'main':
        w = smoothstep(0.0, float(e['width_mm']) * 1e-3, dd)
        pk = float(e['keep_min']) + (1 - float(e['keep_min'])) * w
        keep = (dd > 0) & (u < pk)
        rs = float(e['radius_edge']) + (1 - float(e['radius_edge'])) * w
    else:
        keep = dd > 0.002
        rs = np.ones(S, np.float32)
    rec = {'edge': e, 'dropped_outside_line': int(((dd <= 0) & rooted).sum()), 'edge_zone_strands': int(((dd > 0) & (dd < float(e['width_mm']) * 1e-3)).sum())}
    tw = np.zeros(S, np.float32)
    if crown_ref is not None and (float(th['crown']) > 0 or float(th['top']) > 0):
        c, x_mid, y_front, y_back = crown_ref
        r = np.linalg.norm(R - np.asarray(c, np.float64), axis=1)
        tw = float(th['crown']) * np.exp(-(r / (float(th['crown_radius_mm']) * 1e-3)) ** 2)
        if float(th['top']) > 0:                                 # the midline strip from the forelock to the crown
            lat = np.exp(-((R[:, 0] - x_mid) / 0.035) ** 2)
            along = smoothstep(y_front, y_front + 0.03, R[:, 1]) * (1 - smoothstep(c[1] - 0.01, c[1] + 0.04, R[:, 1]))
            high = smoothstep(c[2] - 0.06, c[2] - 0.02, R[:, 2])
            tw = np.maximum(tw, float(th['top']) * lat * along * high)
        tw = np.clip(tw * (1.0 + 0.35 * _noise(R, [seed, 104], (0.015, 0.04))), 0.0, 0.97).astype(np.float32)
    if float(th['all']) > 0:
        tw = np.maximum(tw, np.float32(th['all']))
    if tw.any():
        keep &= rng.random(S) >= tw
        rec['thinned_share'] = round(float(tw.mean()), 4)
    keep |= ~rooted
    rs = np.where(rooted, rs, 1.0).astype(np.float32)
    rec.update(kept=int(keep.sum()), of=int(S), params={'scalp': H['scalp'], 'thin': th, 'seed': seed})
    return keep, rs, rec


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


# ------------------------------------------------------------------------------------------------ task 3: fringe
def soft_fringe(P, fr, params=None, seed=0):
    """Cut the hair that falls over the face to a soft fringe. P (S, K, 3) on the reference head, fr the head frame.
    Cut height for a point at lateral position x in front of the face:
      z(x) = brow + above_mm + arch_mm (1 - s^2) - drop_mm smoothstep(side[0], side[1], s) + lock noise + strand noise
      s = |x - x_mid| / half_width
    level over the middle of the face, falling to the sides (hair at the temples keeps its length: no notch where a
    face box ended), uneven by lock (roots hashed into lock_mm cells share an offset) and by strand. A strand is cut
    where it first drops below its line (hairfit.cut_below's rule). Returns (P', cut-by-fringe mask (S,), record)."""
    q = dict({'above_mm': 4.0, 'arch_mm': 3.0, 'drop_mm': 160.0, 'side': [0.55, 1.25], 'lock_mm': 7.0,
              'lock_sigma_mm': 3.0, 'strand_sigma_mm': 2.0, 'front': 0.45}, **(params or {}))
    P = np.asarray(P, np.float64)
    S, K, _ = P.shape
    rng = np.random.default_rng([int(seed), 911])
    cell = np.floor(P[:, 0] / (float(q['lock_mm']) * 1e-3)).astype(np.int64)
    key = cell[:, 0] * 1000003 + cell[:, 1] * 1009 + cell[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    lock = rng.standard_normal(int(inv.max()) + 1)[inv] * float(q['lock_sigma_mm']) * 1e-3
    own = rng.standard_normal(S).clip(-2.5, 2.5) * float(q['strand_sigma_mm']) * 1e-3
    zb = float(fr['brow'][2]) + float(q['above_mm']) * 1e-3
    yf = float(fr['centre'][1]) - float(q['front']) * float(fr['radius'])
    s = np.abs(P[..., 0] - float(fr['x_mid'])) / float(fr['half_width'])
    line = zb + float(q['arch_mm']) * 1e-3 * (1 - np.minimum(s, 1.0) ** 2) \
        - float(q['drop_mm']) * 1e-3 * smoothstep(q['side'][0], q['side'][1], s) + (lock + own)[:, None]
    zc = np.where(P[..., 1] < yf, line, -1e9)
    below = P[..., 2] < zc
    below[:, :2] = False
    first = np.where(below.any(1), below.argmax(1), K)
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    sl = np.concatenate([np.zeros((S, 1)), np.cumsum(seg, 1)], 1)
    hit = first < K
    Lk = np.where(hit, np.take_along_axis(sl, np.clip(first - 1, 0, K - 1)[:, None], 1)[:, 0], sl[:, -1])
    Lk = np.maximum(Lk, 0.003)
    Q = P.copy()
    if hit.any():
        Q[hit] = resample_arclen(P[hit], sl[hit], np.linspace(0, 1, K)[None, :] * Lk[hit][:, None])
    rec = {'params': q, 'strands_cut': int(hit.sum()), 'cut_z_minus_brow_mm_p10_50_90': (
        [round(1e3 * float(x) - 1e3 * float(fr['brow'][2]), 1) for x in np.percentile(Q[hit][:, -1, 2], [10, 50, 90])] if hit.any() else None)}
    return Q, hit, rec


def resample_arclen(P, sl, s_new):
    """Strands P (S, K, 3) with cumulative arc length sl (S, K) at arc lengths s_new (S, K2)."""
    S, K, _ = P.shape
    off = (np.arange(S) * (sl[:, -1].max() + 1.0))[:, None]
    flat = (sl + off).ravel()
    qn = (np.minimum(s_new, sl[:, -1:]) + off).ravel()
    j = np.clip(np.searchsorted(flat, qn, side='right') - 1, 0, S * K - 2)
    row_end = (np.arange(S) * K + K - 2)[:, None].repeat(s_new.shape[1], 1).ravel()
    j = np.minimum(j, row_end)
    d = flat[j + 1] - flat[j]
    w = np.where(d > 1e-12, (qn - flat[j]) / np.maximum(d, 1e-12), 0.0)
    Pf = P.reshape(-1, 3)
    return (Pf[j] * (1 - w)[:, None] + Pf[j + 1] * w[:, None]).reshape(S, s_new.shape[1], 3)


# ------------------------------------------------------------------------------------------------ task 3: parting
def find_part(P, fr, reach=0.025, bin_m=0.008, min_bins=5, min_agree=0.82):
    """A parting from the strands' fall directions. Roots on the upper head (elevation > 40 deg about the scalp
    centre) with a clear sideways fall (|dx| > 0.35 of the first `reach` of the strand) are binned front to back; in
    each bin the line x0 is the split that best separates 'falls to -x' from 'falls to +x' (the middle of the best
    range). A bin has a parting when the split explains >= min_agree of its strands, both sides hold >= 15 % of them,
    and most of the hair rooted within 8 mm of the line falls sideways (hair combed back or a crown whorl also flips
    side at the midline, but there the hair next to the line runs along it). Returns None, or
    {'y' (m,), 'x' (m,), 'agree'}: the line x(y) over the run of bins that have one (>= min_bins of them)."""
    P = np.asarray(P, np.float64)
    c, R = np.asarray(fr['centre'], np.float64), float(fr['radius'])
    r = P[:, 0] - c
    el = np.arcsin(np.clip(r[:, 2] / np.maximum(np.linalg.norm(r, axis=1), 1e-9), -1, 1))
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    sl = np.concatenate([np.zeros((len(P), 1)), np.cumsum(seg, 1)], 1)
    j = np.minimum((sl < reach).sum(1), P.shape[1] - 1)
    d = P[np.arange(len(P)), j] - P[:, 0]
    dn = np.linalg.norm(d, axis=1)
    side = np.where(np.abs(d[:, 0]) > 0.35 * np.maximum(dn, 1e-9), np.sign(d[:, 0]), 0.0)
    top = (el > math.radians(40.0)) & (dn > 0.3 * reach)
    m = top & (side != 0)
    if m.sum() < 400:
        return None
    x_all, y_all, s_all = P[top, 0, 0] - float(fr['x_mid']), P[top, 0, 1], side[top]
    x, y, sd = P[m, 0, 0] - float(fr['x_mid']), P[m, 0, 1], side[m]
    edges = np.arange(y.min(), y.max() + bin_m, bin_m)
    xs = np.arange(-0.05, 0.0501, 0.001)
    ys, xp, ag = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (y >= a) & (y < b)
        ys.append(0.5 * (a + b))
        if k.sum() < 40:
            xp.append(np.nan); ag.append(0.0)
            continue
        xx, ss = x[k], sd[k]
        left = xx[:, None] < xs[None, :]
        good = (left & (ss[:, None] < 0)).sum(0) + (~left & (ss[:, None] > 0)).sum(0)
        best_i = np.nonzero(good == good.max())[0]
        i = int(best_i[len(best_i) // 2])
        fl = float(left[:, i].mean())
        nb = (y_all >= a) & (y_all < b) & (np.abs(x_all - xs[i]) < 0.008)
        sideways = float((s_all[nb] != 0).mean()) if nb.sum() >= 8 else 0.0
        ok = good[i] / k.sum() >= min_agree and 0.15 < fl < 0.85 and sideways >= 0.6
        xp.append(xs[i] if ok else np.nan); ag.append(float(good[i] / k.sum()))
    xp = np.array(xp)
    ok = np.isfinite(xp)
    if ok.sum() >= 3:                                          # a bin far off its neighbours is not on the line
        med = np.array([np.nanmedian(xp[max(0, i - 2):i + 3]) if ok[max(0, i - 2):i + 3].any() else np.nan for i in range(len(xp))])
        ok &= np.abs(xp - med) < 0.008
        xp = np.where(ok, xp, np.nan)
    best, cur = (0, 0), None
    for i, v in enumerate(list(ok) + [False]):                    # the longest run of bins with a parting
        if v and cur is None:
            cur = i
        if not v and cur is not None:
            if i - cur > best[1] - best[0]:
                best = (cur, i)
            cur = None
    if best[1] - best[0] < min_bins:
        return None
    sl_ = slice(best[0], best[1])
    return {'y': np.array(ys)[sl_], 'x': xp[sl_] + float(fr['x_mid']), 'agree': float(np.mean(np.array(ag)[sl_]))}


def wobble_part(P, fr, part, amp_mm=2.6, fine_mm=0.9, reach_mm=14.0, seed=0):
    """Bend a parting: every strand whose root is within ~reach of the line is shifted sideways by
    delta(y) exp(-(dx / reach)^2), delta = amp x smooth noise (25-60 mm along the line) + fine x noise (6-11 mm).
    Strands move rigidly (roots stay on the scalp to within the sagitta of a few mm shift: bind again afterwards).
    Returns (P', record with the line's deviation from straight before and after)."""
    P = np.asarray(P, np.float64).copy()
    y0, y1 = float(part['y'].min()) - 0.004, float(part['y'].max()) + 0.004
    r = P[:, 0]
    xl = np.interp(r[:, 1], part['y'], part['x'])
    dx = r[:, 0] - xl
    inside = smoothstep(y0 - 0.01, y0 + 0.004, r[:, 1]) * (1 - smoothstep(y1 - 0.004, y1 + 0.01, r[:, 1]))
    el_ok = smoothstep(0.0, 0.03, r[:, 2] - float(fr['centre'][2]))
    rng = np.random.default_rng([int(seed), 77])

    def nz(y, lam, k=3):
        out = np.zeros_like(y)
        for _ in range(k):
            out += np.sin(2 * math.pi * y / rng.uniform(*lam) + rng.uniform(0, 2 * math.pi)) / math.sqrt(k / 2.0)
        return out
    yy = np.linspace(y0, y1, 200)
    dl = amp_mm * 1e-3 * nz(yy, (0.025, 0.06)) + fine_mm * 1e-3 * nz(yy, (0.006, 0.011))
    delta = np.interp(r[:, 1], yy, dl) * np.exp(-(dx / (reach_mm * 1e-3)) ** 2) * inside * el_ok
    P[:, :, 0] += delta[:, None]
    lin = np.polyfit(part['y'], part['x'], 1)
    before = part['x'] - np.polyval(lin, part['y'])
    after = before + np.interp(part['y'], yy, dl)
    return P, {'bins': int(len(part['y'])), 'length_mm': round(1e3 * (y1 - y0), 1), 'agree': round(part['agree'], 3),
               'deviation_from_straight_mm_rms_before_after': [round(1e3 * float(np.sqrt((before ** 2).mean())), 2),
                                                               round(1e3 * float(np.sqrt((after ** 2).mean())), 2)],
               'shift_mm_max': round(1e3 * float(np.abs(delta).max()), 2), 'strands_moved': int((np.abs(delta) > 1e-4).sum())}


# ------------------------------------------------------------------------------------------------ comparison
def chamfer(A, B, n=60000, seed=0, chunk=1024, m=None):
    """Nearest-point distances between two strand point sets, both ways, millimetres: {'a_to_b_mm_p50_p95',
    'b_to_a_mm_p50_p95'}. n query points of one set against m points of the other (m = n when not given). Strand
    identity is not used (two fits of one style do not keep the same strands), so the number has a floor: the
    spacing of the hair itself. Measure that floor with the same n and m on two halves of one groom (halves())."""
    rng = np.random.default_rng(seed)
    A = np.asarray(A, np.float32).reshape(-1, 3)
    B = np.asarray(B, np.float32).reshape(-1, 3)
    c = A.mean(0)                                             # centred: float32 products near 1.6 m lose 0.5 mm
    if m is not None and m != n:
        qa, tb = A[rng.choice(len(A), min(n, len(A)), replace=False)] - c, B[rng.choice(len(B), min(m, len(B)), replace=False)] - c
        qb, ta = B[rng.choice(len(B), min(n, len(B)), replace=False)] - c, A[rng.choice(len(A), min(m, len(A)), replace=False)] - c
    else:
        qa = A[rng.choice(len(A), min(n, len(A)), replace=False)] - c
        qb = B[rng.choice(len(B), min(n, len(B)), replace=False)] - c
        ta, tb = qa, qb

    def one(X, Y):
        yy = (Y * Y).sum(1)[None, :]
        d = np.empty(len(X), np.float64)
        for s in range(0, len(X), chunk):
            x = X[s:s + chunk]
            j = ((x * x).sum(1)[:, None] + yy - 2.0 * (x @ Y.T)).argmin(1)
            d[s:s + chunk] = np.linalg.norm(x.astype(np.float64) - Y[j].astype(np.float64), axis=1)
        return [round(1e3 * float(v), 2) for v in np.percentile(d, [50, 95])]
    return {'a_to_b_mm_p50_p95': one(qa, tb), 'b_to_a_mm_p50_p95': one(qb, ta), 'points': [int(len(qa)), int(len(tb))]}


def halves(pts, counts):
    """The points of the even-numbered and of the odd-numbered strands (two disjoint grooms of half the density)."""
    par = (np.arange(len(counts)) % 2).astype(bool)
    pm = np.repeat(par, np.asarray(counts, np.int64))
    return pts[~pm], pts[pm]


def shell(X, centre, bin_deg=6.0):
    """Outer radius of a point set about `centre` per (azimuth, elevation) bin: the hair's silhouette surface."""
    d = np.asarray(X, np.float32).reshape(-1, 3) - np.asarray(centre, np.float32)
    r = np.linalg.norm(d, axis=1)
    th = np.arctan2(d[:, 0], -d[:, 1])
    ph = np.arcsin(np.clip(d[:, 2] / np.maximum(r, 1e-9), -1, 1))
    nt, npz = int(round(360 / bin_deg)), int(round(180 / bin_deg))
    it = np.clip(((th + math.pi) / (2 * math.pi) * nt).astype(int), 0, nt - 1)
    ip = np.clip(((ph + math.pi / 2) / math.pi * npz).astype(int), 0, npz - 1)
    R = np.full(nt * npz, -1.0, np.float32)
    np.maximum.at(R, it * npz + ip, r)
    return R.reshape(nt, npz)


def shell_diff(A, B, centre):
    """Difference of two hair silhouettes (mm) over the direction bins both cover: [median |d|, p95 |d|, mean signed]."""
    a, b = shell(A, centre), shell(B, centre)
    m = (a > 0) & (b > 0)
    if not m.any():
        return None
    d = (a[m] - b[m]) * 1e3
    return {'bins': int(m.sum()), 'abs_mm_p50': round(float(np.median(np.abs(d))), 2), 'abs_mm_p95': round(float(np.percentile(np.abs(d), 95)), 2),
            'signed_mm_mean': round(float(d.mean()), 2), 'only_a_bins': int(((a > 0) & (b <= 0)).sum()),
            'only_b_bins': int(((b > 0) & (a <= 0)).sum())}
