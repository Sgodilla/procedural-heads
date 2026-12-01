"""Stored hair groups placed on a target head: MOVED unchanged from the generator (chargen P16, hairlib core; numpy only).

Copied byte-equal (tests/moved_sources.py checks every segment; R1 checks the outputs):
  mh_hair2/mh_store.py  FORMAT, GROUPS, BUILD_SCALP, HEAD_DEFAULTS, PLACE_DEFAULTS, _pool_map, smoothstep, starts_of,
                        surf, load, make_group, tri_index, with_tix, Field, field_on_strands, place_points, subset, _noise
  h1/hairfit.py         smoothstep, here hf_smoothstep (the name hf.smoothstep in strand_radius's body resolves to it)
  h1/groom.py           strand_radius
The legacy files stay as they are for 'legacy' replay. Under 'stable_v1' the trim (trim.py) decides which
strands a head keeps from the spec, the seed, the topology and the reference head only; placement itself (Field,
place_points) is continuous in the target rest and runs unchanged.
"""
import json
import math
import time
import types

import numpy as np

from . import topology as mt

FORMAT = 'mh_style_v1'


GROUPS = ('main', 'fly', 'part')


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


def _noise(X, seed, lam, k=5):
    """Smooth noise in about [-1, 1] on points X (m, 3): k plane waves of wavelength lam[0]..lam[1] (metres)."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(k, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    wv = d * (2 * math.pi / rng.uniform(lam[0], lam[1], (k, 1)))
    ph = rng.uniform(0, 2 * math.pi, k)
    return (np.sin(np.asarray(X, np.float64) @ wv.T + ph).sum(1) / math.sqrt(k / 2.0)).astype(np.float32)


def hf_smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0 + 1e-300), 0.0, 1.0)
    return t * t * (3 - 2 * t)


hf = types.SimpleNamespace(smoothstep=hf_smoothstep)      # strand_radius calls hf.smoothstep


def strand_radius(P, r_root, cut, th):
    """Per-point radius (S, K): root radius per strand (r_root (S,)); uncut strands taper over the last taper_start..1
    of their length to tip_ratio x root (note 2.1: 30-50 % over the last 10-20 %); cut strands keep blunt ends
    (cut_tip 0.9)."""
    S, K, _ = P.shape
    t = np.linspace(0, 1, K)[None, :]
    ts = float(th.get('taper_start', 0.85))
    tip = np.where(np.asarray(cut, bool), float(th.get('cut_tip', 0.9)), float(th.get('tip_ratio', 0.4)))[:, None]
    prof = 1 - (1 - tip) * hf.smoothstep(ts, 1.0, t)
    return (np.asarray(r_root, np.float64)[:, None] * prof).astype(np.float32)


# ---- stable_v1 (new code; not moved) -------------------------------------------------------------------------------
