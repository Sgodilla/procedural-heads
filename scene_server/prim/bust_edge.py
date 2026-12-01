"""S62's bust-edge floor on the held camera (P4; SPEC S62, Y-1; X10's method, experiments/X10/PREREG.md and
x10_floor.py at sha256 abfa0eef, ported). chargen scene_server/prim. numpy only: the worker runs it on Blender's
bundled numpy (shot records are computed there, never with the authority's numpy); the plain tests run the same code
on the authority's numpy against X10's own functions.

The cut edge = the lowest boundary loop (mean z) of head_lod0, sampled at t = 0, 0.25, 0.5 and 0.75 of every loop
edge. A sample is IN FRAME at face_frac f exactly when f <= f_i (closed form: the frame's conditions are linear in
the distance); VISIBLE when the segment to the camera centre crosses no head_lod0 triangle (its own edge's triangles
left out, from 1 mm off the point; quads fan-split). PRIMARY floor = sup of f with a sample in frame and visible;
CONSERVATIVE floor = max f_i. edge_at(f) gives (# in frame, # in frame and visible) at one framing.

The camera is photostyle._camera's: vertical sensor fit, 24 mm; -Z along the view, Y toward world +Z, then the roll
about the local Z; shift_x = -offset_x ar / max(ar, 1); shift_y = face_y - 0.5 (ar < 1) or (face_y - 0.5) / ar;
clip_start 0.02 m; face_frac f moves only the distance, d = 1.25 span lens / (24 f).
"""
import math

import numpy as np

SENSOR_H = 24.0
CLIP = 0.02
CELL, STEP, T0_M = 0.01, 0.005, 0.001
BISECT, CHUNK, TOL = 12, 128, 1e-4
F_API_MIN = 0.15
F_CAP = 2.0
TS = (0.0, 0.25, 0.5, 0.75)


def fwd_of(yaw, pitch):
    a, e = math.radians(float(yaw)), math.radians(float(pitch))
    return np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])


def axes(view_dir, roll):
    z = -np.asarray(view_dir, float)
    z = z / np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    y = up - up.dot(z) * z
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    r = math.radians(float(roll))
    rz = np.array([[math.cos(r), -math.sin(r), 0.0], [math.sin(r), math.cos(r), 0.0], [0.0, 0.0, 1.0]])
    return np.stack([x, y, z], 1) @ rz


def shifts(face_y, offset_x, W, H):
    ar = W / H
    sx = -float(offset_x) * ar / max(ar, 1.0)
    sy = (float(face_y) - 0.5) / max(ar, 1.0) if ar >= 1 else (float(face_y) - 0.5)
    return sx, sy


class Cam:
    """One framing about ctr: d = cf / f with cf = 1.25 span lens / 24."""

    def __init__(self, ctr, yaw, pitch, roll, lens, W, H, face_y, offset_x, cf):
        self.ctr = np.asarray(ctr, float)
        self.fwd = fwd_of(yaw, pitch)
        self.R = axes(-self.fwd, roll)
        self.lens, self.W, self.H = float(lens), float(W), float(H)
        self.sx, self.sy = shifts(face_y, offset_x, W, H)
        self.cf = float(cf)
        self.k = self.lens / SENSOR_H
        hw = self.W / (2.0 * self.H)
        self.xl, self.xr, self.yb, self.yt = self.sx - hw, self.sx + hw, self.sy - 0.5, self.sy + 0.5
        if not (self.xl < 0 < self.xr and self.yb < 0 < self.yt):
            raise ValueError('shift outside the closed-form range')

    @classmethod
    def of_spec(cls, ctr, span, spec, W, H):
        """From photostyle's spec (focal_mm, yaw, pitch, roll, face_y, offset_x) and the held span."""
        lens = float(spec['focal_mm'])
        return cls(ctr, spec['yaw'], spec['pitch'], spec['roll'], lens, W, H, spec['face_y'], spec['offset_x'],
                   1.25 * float(span) * lens / SENSOR_H)

    def loc(self, f):
        return self.ctr + self.fwd * (self.cf / f)

    def project(self, P, loc):
        pc = (np.asarray(P, float) - loc) @ self.R
        depth = -pc[..., 2]
        X = pc[..., 0] / depth * self.k
        Y = pc[..., 1] / depth * self.k
        return self.W / 2.0 + self.H * (X - self.sx), self.H / 2.0 - self.H * (Y - self.sy), depth

    def in_frame(self, P, loc):
        px, py, d = self.project(P, loc)
        return (d >= CLIP) & (px >= 0) & (px <= self.W) & (py >= 0) & (py <= self.H)

    def f_enter(self, P):
        q = (np.asarray(P, float) - self.ctr) @ self.R
        kx, ky = self.k * q[:, 0], self.k * q[:, 1]
        umin = np.maximum.reduce([np.full(len(q), CLIP), kx / self.xl, kx / self.xr, ky / self.yb, ky / self.yt])
        dmin = q[:, 2] + umin
        with np.errstate(divide='ignore'):
            return np.where(dmin > 0, self.cf / np.where(dmin > 0, dmin, 1.0), np.inf)


def mt(O, D, A, E1, E2, tmin, tmax, eps=0.0):
    p = np.cross(D, E2)
    det = np.einsum('ij,ij->i', E1, p)
    ok = np.abs(det) > 1e-18
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = O - A
    u = np.einsum('ij,ij->i', s, p) * inv
    q = np.cross(s, E1)
    v = np.einsum('ij,ij->i', D, q) * inv
    t = np.einsum('ij,ij->i', E2, q) * inv
    hit = ok & (u >= -eps) & (v >= -eps) & (u + v <= 1.0 + eps) & (t > tmin) & (t < tmax)
    return hit, t


class Occ:
    """Head-mesh occlusion: a uniform grid of triangles (each in every cell of its AABB grown by STEP/2), segments
    sampled every STEP, candidates through Moller-Trumbore."""

    def __init__(self, V, T):
        self.T = np.asarray(T, np.int64)
        A, B, C = V[self.T[:, 0]], V[self.T[:, 1]], V[self.T[:, 2]]
        self.A, self.E1, self.E2 = A, B - A, C - A
        lo = np.minimum(np.minimum(A, B), C) - STEP / 2
        hi = np.maximum(np.maximum(A, B), C) + STEP / 2
        self.org = lo.min(0) - CELL
        self.dims = np.floor((hi.max(0) - self.org) / CELL).astype(np.int64) + 2
        self.hi = self.org + self.dims * CELL
        self.ncell = int(np.prod(self.dims))
        i0 = np.floor((lo - self.org) / CELL).astype(np.int64)
        i1 = np.floor((hi - self.org) / CELL).astype(np.int64)
        nx, ny, nz = (i1 - i0 + 1).T
        n = nx * ny * nz
        tri = np.repeat(np.arange(len(self.T)), n)
        j = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        nxr, nyr = np.repeat(nx, n), np.repeat(ny, n)
        ix = np.repeat(i0[:, 0], n) + j % nxr
        iy = np.repeat(i0[:, 1], n) + (j // nxr) % nyr
        iz = np.repeat(i0[:, 2], n) + j // (nxr * nyr)
        cid = (ix * self.dims[1] + iy) * self.dims[2] + iz
        o = np.argsort(cid, kind='stable')
        self.cells, self.start, self.cnt = np.unique(cid[o], return_index=True, return_counts=True)
        self.tri = tri[o]

    def occluded(self, P, C, excl):
        P, C = np.atleast_2d(np.asarray(P, float)), np.atleast_2d(np.asarray(C, float))
        excl = np.atleast_2d(np.asarray(excl, np.int64))
        n = len(P)
        out = np.zeros(n, bool)
        if n == 0:
            return out
        D = C - P
        L = np.linalg.norm(D, axis=1)
        t0 = T0_M / L
        with np.errstate(divide='ignore', invalid='ignore'):
            te = np.where(D > 0, (self.hi - P) / D, np.where(D < 0, (self.org - P) / D, np.inf)).min(1)
        t1 = np.minimum(1.0, te)
        ns = np.maximum(np.ceil((t1 - t0) * L / STEP).astype(np.int64) + 1, 1)
        ray = np.repeat(np.arange(n), ns)
        k = np.arange(int(ns.sum())) - np.repeat(np.cumsum(ns) - ns, ns)
        t = np.minimum(t0[ray] + k * (STEP / L[ray]), t1[ray])
        S = P[ray] + t[:, None] * D[ray]
        idx = np.floor((S - self.org) / CELL).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < self.dims), axis=1)
        ray, idx = ray[ok], idx[ok]
        cid = (idx[:, 0] * self.dims[1] + idx[:, 1]) * self.dims[2] + idx[:, 2]
        key = np.unique(ray * (self.ncell + 1) + cid)
        ray, cid = key // (self.ncell + 1), key % (self.ncell + 1)
        pos = np.minimum(np.searchsorted(self.cells, cid), len(self.cells) - 1)
        m = self.cells[pos] == cid
        ray, pos = ray[m], pos[m]
        if len(ray) == 0:
            return out
        cnt = self.cnt[pos]
        rr = np.repeat(ray, cnt)
        j = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        tri = self.tri[np.repeat(self.start[pos], cnt) + j]
        nt = len(self.T)
        key = np.unique(rr * nt + tri)
        rr, tri = key // nt, key % nt
        Tv, ex = self.T[tri], excl[rr]
        keep = ~(Tv[:, :, None] == ex[:, None, :]).any(axis=(1, 2))
        rr, tri = rr[keep], tri[keep]
        hit, _ = mt(P[rr], D[rr], self.A[tri], self.E1[tri], self.E2[tri], t0[rr], 1.0)
        out[rr[hit]] = True
        return out


def triangles(fs, fv):
    """Fan-triangulate polygons (sizes fs, flat vertex list fv) -> [T, 3] (e2lib.triangles, the same list)."""
    T, o = [], 0
    fv = [int(x) for x in fv]
    for n in fs:
        n = int(n)
        poly = fv[o:o + n]
        for k in range(1, n - 1):
            T.append((poly[0], poly[k], poly[k + 1]))
        o += n
    return np.array(T, np.int64)


def boundary_loops(fs, fv):
    fs, fv = np.asarray(fs, np.int64), np.asarray(fv, np.int64)
    starts = np.concatenate([[0], np.cumsum(fs)[:-1]])
    nxt = np.arange(len(fv)) + 1
    nxt[starts + fs - 1] = starts
    a, b = fv, fv[nxt]
    base = int(fv.max()) + 1
    key = np.minimum(a, b) * base + np.maximum(a, b)
    _u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    bd = cnt[inv] == 1
    ba, bb = a[bd].tolist(), b[bd].tolist()
    if len(set(ba)) != len(ba):
        raise ValueError('a vertex with two outgoing boundary edges: non-manifold boundary')
    nmap = dict(zip(ba, bb))
    loops, seen = [], set()
    for s in ba:
        if s in seen:
            continue
        loop, c = [s], nmap[s]
        seen.add(s)
        while c != s:
            loop.append(c)
            seen.add(c)
            c = nmap[c]
            if len(loop) > len(ba):
                raise ValueError('an open boundary chain')
        loops.append(np.array(loop, np.int64))
    return loops


class Bust:
    """The cut edge of one head_lod0 (world positions V [n, 3], metres; polygons fs, fv) and its occluder."""

    def __init__(self, V, fs, fv, tris=None, loops=None):
        self.V = np.asarray(V, np.float64)
        tris = triangles(fs, fv) if tris is None else tris
        loops = boundary_loops(fs, fv) if loops is None else loops
        zmean = [float(self.V[lp, 2].mean()) for lp in loops]
        self.loop_k = int(np.argmin(zmean))
        lp = loops[self.loop_k]
        self.loop = lp
        a, b = lp, np.roll(lp, -1)
        self.P = np.concatenate([(1 - t) * self.V[a] + t * self.V[b] for t in TS])
        self.excl = np.concatenate([np.stack([a, b], 1)] * len(TS))
        self.occ = Occ(self.V, tris)
        self.n_loops = len(loops)


def visible_at(bust, cam, idx, f):
    f = np.broadcast_to(np.asarray(f, float), (len(idx),))
    C = cam.ctr[None] + cam.fwd[None] * (cam.cf / f)[:, None]
    return ~bust.occ.occluded(bust.P[idx], C, bust.excl[idx])


def floor_search(bust, cam):
    """{'floor' (PRIMARY), 'floor_cons' (CONSERVATIVE), 'tested', 'refined'} (x10_floor.floor_search)."""
    fi = np.minimum(cam.f_enter(bust.P), F_CAP)
    order = np.argsort(-fi, kind='stable')
    k_cons = int(order[0])
    fstar, tested = 0.0, 0
    for s in range(0, len(order), CHUNK):
        idx = order[s:s + CHUNK]
        vis = visible_at(bust, cam, idx, fi[idx])
        tested += len(idx)
        if vis.any():
            j = int(np.argmax(vis))
            fstar = float(fi[idx[j]])
            break
    floor, refined = fstar, 0
    base = fstar if fstar > 0 else F_API_MIN
    J = order[fi[order] > base + 1e-12]
    if len(J):
        lo = np.full(len(J), np.nan)
        v1 = visible_at(bust, cam, J, base)
        mid = 0.5 * (base + fi[J])
        v2 = visible_at(bust, cam, J, mid)
        lo[v1] = base
        lo[v2] = mid[v2]
        sel = np.where(~np.isnan(lo))[0]
        if len(sel):
            refined = len(sel)
            a, b = lo[sel].copy(), fi[J[sel]].copy()
            for _ in range(BISECT):
                m = 0.5 * (a + b)
                v = visible_at(bust, cam, J[sel], m)
                a = np.where(v, m, a)
                b = np.where(v, b, m)
            j = int(np.argmax(a))
            if a[j] > floor:
                floor = float(a[j])
    return {'floor': floor, 'floor_cons': float(fi[k_cons]), 'tested': tested, 'refined': refined}


def edge_at(bust, cam, f):
    """At face_frac f: (# samples in frame, # in frame and visible)."""
    loc = cam.loc(f)
    inf = np.where(cam.in_frame(bust.P, loc))[0]
    if len(inf) == 0:
        return 0, 0
    vis = ~bust.occ.occluded(bust.P[inf], np.repeat(loc[None], len(inf), 0), bust.excl[inf])
    return int(len(inf)), int(vis.sum())
