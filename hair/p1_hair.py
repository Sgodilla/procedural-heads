"""P1 hair pilot: procedural hair families on the v5 ICT head (runs inside Blender; numpy + mathutils only).

Families (notes/generator_v2_plan.md, P1 and G13a):
  coils   type 4 coily hair in two cuts, chosen per person: a rounded afro ('afro') or a short tight-coil cut ('twa').
          Strands follow clump paths out of the scalp; each strand is a small irregular helix (4A-4C coil radius
          0.5-1.3 mm), clumps share a second, larger helix, plus frizz, flyaways and fine baby hairs at the hairline.
  braids  box braids: the scalp is parted into square sections laid like bricks in rings around the crown; every
          section's hair is pulled into one three-strand braid of fibre, shoulder length or longer. Braid centre lines
          are draped with gravity onto the head, the image's garment and each other; the face is kept clear. Root
          bundles run from the section to the braid base, braids get flyaway loops, stray fibre ends and tapered,
          sealed ends.
  twists  two-strand twists on natural hair (the optional third arm): irregular sections, springy, fuzzier fibres.

Everything is seeded per person (person_params), so a person's two images get the same hair; braids and twists are
re-draped per image because the garment (the shoulders they rest on) is built per image. The strands are written as
plain arrays into one Curves object (name OBJ) with per-curve colour attributes read by a Principled Hair BSDF
(melanin parametrisation, the same node and model as v5's library hair in harness/hairtools.py).

Blender 5.2.3 ships the Essentials hair node groups (Curl, Braid, Clump, Frizz Hair Curves, ...). The same operations
are written here directly in numpy instead (out/p1/README.md: one baked, deterministic strand set per person, no
node-tree evaluation inside the timed renders, and exact control of partings and collisions).
"""
import hashlib
import json
import math
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

import hairtools

OBJ = 'P1Hair'
MAT = 'P1Hair_mat'
UP = np.array([0.0, 0.0, 1.0])


# ----------------------------------------------------------------------------------------------- small helpers

def _h(*parts):
    return int(hashlib.md5(':'.join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def _ss(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def _perp(d, rng):
    """A random unit vector perpendicular to each row of d."""
    r = rng.normal(size=d.shape)
    r -= (r * d).sum(-1, keepdims=True) * d
    return _unit(r)


def _wave_noise(P, rng, amp, lmin, lmax, k=5):
    """Smooth random field on points P (m, 3): a sum of k plane waves, roughly in [-amp, amp]."""
    w = _unit(rng.normal(size=(k, 3))) * (2 * math.pi / rng.uniform(lmin, lmax, (k, 1)))
    ph = rng.uniform(0, 2 * math.pi, k)
    return amp * np.sin(P @ w.T + ph).sum(1) / math.sqrt(k / 2)


def ptf(X, n0=None):
    """Parallel-transport frames along polylines X (n, S, 3). Returns T, N, B (n, S, 3)."""
    D = np.diff(X, axis=1)
    T = _unit(np.concatenate([D, D[:, -1:]], 1))
    n, S, _ = X.shape
    if n0 is None:
        ref = np.where(np.abs(T[:, 0, 2:3]) < 0.9, UP[None], np.array([[1.0, 0.0, 0.0]]))
        n0 = np.cross(T[:, 0], ref)
    N = np.empty_like(X)
    v = n0 - (n0 * T[:, 0]).sum(-1, keepdims=True) * T[:, 0]
    N[:, 0] = _unit(v)
    for k in range(1, S):
        v = N[:, k - 1] - (N[:, k - 1] * T[:, k]).sum(-1, keepdims=True) * T[:, k]
        N[:, k] = _unit(v)
    return T, N, np.cross(T, N)


def arclen(X):
    seg = np.linalg.norm(np.diff(X, axis=1), axis=2)
    return np.concatenate([np.zeros((X.shape[0], 1)), np.cumsum(seg, 1)], 1)


def resample(X, M):
    """Uniform arc-length resampling of polylines X (n, S, 3) to M points each."""
    s = arclen(X)
    tot = s[:, -1:]
    t = np.linspace(0, 1, M)[None] * tot
    out = np.empty((X.shape[0], M, 3))
    for i in range(X.shape[0]):
        for d in range(3):
            out[i, :, d] = np.interp(t[i], s[i], X[i, :, d])
    return out


# ----------------------------------------------------------------------------------------------- scalp

def _fill_holes(mask, tris, nh, max_size):
    """Set enclosed non-mask islands (<= max_size vertices, among the first nh vertices) to True. Returns count."""
    adj = [[] for _ in range(nh)]
    for t in tris:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        if a < nh and b < nh and c < nh:
            adj[a] += (b, c); adj[b] += (a, c); adj[c] += (a, b)
    seen = np.zeros(nh, bool)
    comps = []
    for v in range(nh):
        if mask[v] or seen[v]:
            continue
        st, comp = [v], []
        seen[v] = True
        while st:
            u = st.pop()
            comp.append(u)
            for w in adj[u]:
                if not mask[w] and not seen[w]:
                    seen[w] = True
                    st.append(w)
        comps.append(comp)
    comps.sort(key=len)
    n = 0
    for comp in comps[:-1]:
        if len(comp) <= max_size:
            mask[comp] = True
            n += len(comp)
    return n


class Scalp:
    """The v5 scalp (hairtools.scalp_region: the same hairline as the library hair) plus what the families need: a
    sphere fit, each scalp vertex's distance to the hairline, a BVH of the head and the face landmarks."""

    def __init__(self, hd):
        s = hairtools.scalp_region(hd)
        self.hd = hd
        self.co, self.nr, self.tris = s['co'], s['normals'], s['tris']
        self.frame = s['frame']
        self.nh = nh = min(14062, len(self.co))
        # v5's mask has a 4-vertex hole above the left ear (the UV ear cut); the library hair covers it, short hair
        # does not: fill holes of up to 60 vertices that are enclosed by scalp
        mask = s['mask'].copy()
        self.holes_filled = _fill_holes(mask, self.tris, nh, 60)
        self.mask = mask
        self.stris = self.tris[mask[self.tris].all(1)]
        S = self.co[self.mask]
        A = np.c_[2 * S, np.ones(len(S))]
        x = np.linalg.lstsq(A, (S ** 2).sum(1), rcond=None)[0]
        self.c, self.R = x[:3], float(np.sqrt(x[3] + x[:3] @ x[:3]))
        out = np.where(~self.mask[:nh])[0]
        kd = KDTree(len(out))
        for i in out:
            kd.insert(Vector(self.co[i]), int(i))
        kd.balance()
        bd = np.zeros(len(self.co))
        idx = np.where(self.mask)[0]
        for i in idx:
            bd[i] = kd.find(Vector(self.co[i]))[2]
        b0 = float(np.percentile(bd[idx], 3))
        self.bd = np.where(self.mask, np.maximum(bd - b0, 0.0), 0.0)        # 0 on the outermost scalp ring
        self.bvh = BVHTree.FromPolygons([tuple(map(float, v)) for v in self.co], [tuple(map(int, t)) for t in self.tris])
        T = self.stris
        self.area = np.linalg.norm(np.cross(self.co[T[:, 1]] - self.co[T[:, 0]], self.co[T[:, 2]] - self.co[T[:, 0]]), axis=1) / 2
        self.zT = float(S[:, 2].max())
        lm = json.load(open(hairtools.LANDMARKS))['landmarks68']
        self.L = self.co[np.asarray(lm)]

    def sample(self, n, rng, ramp=0.008, floor=0.15, hl_noise=0.003, accept=None):
        """n roots on the scalp, area-uniform, thinned near the hairline: accept probability floor .. 1 over the first
        `ramp` metres inside it, with a smooth random wobble of the effective hairline (+-hl_noise)."""
        T, co, nr = self.stris, self.co, self.nr
        p_tri = self.area / self.area.sum()
        waves = _unit(rng.normal(size=(5, 3))) * (2 * math.pi / rng.uniform(0.012, 0.035, (5, 1)))
        ph = rng.uniform(0, 2 * math.pi, 5)
        P, Nn, Bd = [], [], []
        got = 0
        while got < n:
            m = int((n - got) * 1.7) + 256
            idx = rng.choice(len(T), m, p=p_tri)
            r1, r2 = rng.random(m), rng.random(m)
            s = np.sqrt(r1)
            w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
            p = np.einsum('nk,nkd->nd', w, co[T[idx]])
            nn = _unit(np.einsum('nk,nkd->nd', w, nr[T[idx]]))
            bd = (w * self.bd[T[idx]]).sum(1)
            wob = hl_noise * np.sin(p @ waves.T + ph).sum(1) / math.sqrt(2.5)
            pr = floor + (1 - floor) * _ss(0.0, max(ramp, 1e-4), bd + wob)
            if accept is not None:
                pr = pr * accept(p, nn, bd)
            keep = rng.random(m) < pr
            P.append(p[keep]); Nn.append(nn[keep]); Bd.append(bd[keep])
            got += int(keep.sum())
        return np.concatenate(P)[:n], np.concatenate(Nn)[:n], np.concatenate(Bd)[:n]

    def push_out(self, P, margins, bvhs=None):
        """Move points that are inside or closer than their margin to any surface out to surface + margin.
        P (m, 3); margins (m,) for the head, or a list of (bvh, margin array) pairs. Returns (P', moved)."""
        pairs = bvhs if bvhs is not None else [(self.bvh, margins)]
        Q = np.array(P, float)
        moved = np.zeros(len(Q), bool)
        for i in range(len(Q)):
            v = Vector(Q[i])
            ch = False
            for b, mg in pairs:
                m = float(mg[i]) if np.ndim(mg) else float(mg)
                hit = b.find_nearest(v, m + (0.08 if b is not self.bvh else 0.03))
                if hit[0] is None:
                    continue
                loc, nrm = hit[0], hit[1]
                h = (v - loc).dot(nrm)
                if h < m:
                    v = loc + nrm * m
                    ch = True
            if ch:
                Q[i] = v
                moved[i] = True
        return Q, moved


# ----------------------------------------------------------------------------------------------- person draws

def colour(tid, recipe_hair):
    """Hair colour for the procedural arms (the same for every family of a person). Recipes with melanin >= 0.70 keep
    their colour (same as the baseline); lighter recipes get a seeded dark brown to black (the families are mostly worn
    dark)."""
    mel, red = float(recipe_hair.get('melanin', 0.9)), float(recipe_hair.get('redness', 0.2))
    if mel >= 0.70:
        return {'melanin': round(mel, 3), 'redness': round(red, 3), 'source': 'recipe'}
    r = np.random.default_rng(_h('p1col', tid))
    return {'melanin': round(float(r.uniform(0.80, 0.97)), 3), 'redness': round(float(r.uniform(0.15, 0.35)), 3),
            'source': 'drawn dark (recipe melanin %.2f)' % mel}


def person_params(family, tid, recipe_hair):
    """Every random choice of one person's hair in one family, as plain numbers (saved with each image)."""
    r = np.random.default_rng(_h('p1', family, tid))
    col = colour(tid, recipe_hair)
    u = lambda a, b: round(float(r.uniform(a, b)), 5)  # noqa: E731
    P = {'family': family, 'tid': tid, 'seed': _h('p1geo', family, tid), 'colour': col}
    if family == 'coils':
        cut = 'afro' if r.random() < 0.5 else 'twa'
        P.update(cut=cut, coil_r=u(0.0007, 0.0013) if cut == 'afro' else u(0.0005, 0.0009),
                 pitch=u(0.0022, 0.0034) if cut == 'afro' else u(0.0016, 0.0024), irregular=u(0.2, 0.5),
                 frizz=u(0.0003, 0.0008) if cut == 'afro' else u(0.0002, 0.0005), fly=u(0.01, 0.03),
                 clump_R=u(0.0008, 0.002), clump_pitch=u(0.005, 0.009), lump=u(0.04, 0.09), hl_noise=u(0.0015, 0.004),
                 roughness=u(0.42, 0.55), radial=u(0.55, 0.7))
        if cut == 'afro':
            P.update(n=46000, ext=u(0.055, 0.10), side=u(0.7, 0.9), nape=u(0.35, 0.55), clump_n=10, clump=u(0.3, 0.65),
                     spread=u(0.08, 0.16), ramp=u(0.006, 0.012), floor=0.15, edge_w=u(0.03, 0.045), meander=u(0.002, 0.005))
        else:
            lineup = bool(r.random() < 0.5)
            P.update(n=60000, len=u(0.012, 0.03), lean=u(0.2, 0.6), clump_n=20, clump=u(0.7, 0.92), spread=u(0.03, 0.07),
                     lineup=lineup, ramp=0.0025 if lineup else u(0.006, 0.01), floor=0.25 if lineup else 0.15,
                     edge_w=0.02, meander=u(0.0005, 0.0015))
    elif family == 'braids':
        row = u(0.019, 0.025)
        style = str(r.choice(['middle', 'side', 'back'], p=[0.4, 0.3, 0.3]))
        ext = dict(col)
        if r.random() < 0.15:                                                 # coloured extension fibre
            ext = {'melanin': u(0.45, 0.65), 'redness': u(0.45, 0.8), 'source': 'coloured extension'}
        else:
            ext = {'melanin': round(min(0.99, col['melanin'] + float(r.uniform(-0.02, 0.05))), 3), 'redness': col['redness'],
                   'source': 'natural shade'}
        P.update(row=row, cell=round(row * float(r.uniform(0.9, 1.15)), 5), part_w=u(0.0018, 0.003),
                 width=u(0.0065, 0.0095), length=u(0.24, 0.40), period=u(2.0, 2.6), style=style,
                 part_x=0.0 if style != 'side' else round(float(r.choice([-1, 1])) * u(0.02, 0.035), 4),
                 crown_y=u(0.25, 0.5), fibres=36, fly=u(0.02, 0.04), ext=ext, roughness=u(0.28, 0.36), radial=u(0.35, 0.45),
                 coat=u(0.0, 0.08))
    elif family == 'twists':
        P.update(spacing=u(0.014, 0.019), part_w=u(0.0008, 0.0016), width=u(0.006, 0.010), length=u(0.10, 0.22),
                 period=u(1.2, 1.6), springy=u(0.002, 0.005), spring_pitch=u(0.03, 0.05), fibres=30, fly=u(0.05, 0.09),
                 frizz=u(0.0002, 0.0005), style=str(r.choice(['down', 'back'], p=[0.6, 0.4])), roughness=u(0.42, 0.55),
                 radial=u(0.55, 0.7))
    else:
        raise ValueError(family)
    return P


# ----------------------------------------------------------------------------------------------- output

def material(P):
    """Principled Hair BSDF, melanin parametrisation (v5's node and model), melanin and redness from per-curve
    attributes p1_mel / p1_red, slightly lighter toward the tips."""
    m = bpy.data.materials.get(MAT) or bpy.data.materials.new(MAT)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    h = nt.nodes.new('ShaderNodeBsdfHairPrincipled')
    h.parametrization = 'MELANIN'
    h.inputs['Roughness'].default_value = float(P.get('roughness', 0.45))
    h.inputs['Radial Roughness'].default_value = float(P.get('radial', 0.6))
    h.inputs['Coat'].default_value = float(P.get('coat', 0.0))
    h.inputs['Random Color'].default_value = 0.12
    h.inputs['Random Roughness'].default_value = 0.2
    am = nt.nodes.new('ShaderNodeAttribute')
    am.attribute_type, am.attribute_name = 'GEOMETRY', 'p1_mel'
    ar = nt.nodes.new('ShaderNodeAttribute')
    ar.attribute_type, ar.attribute_name = 'GEOMETRY', 'p1_red'
    info = nt.nodes.new('ShaderNodeHairInfo')
    mul = nt.nodes.new('ShaderNodeMath')
    mul.operation = 'MULTIPLY'
    mul.inputs[1].default_value = 0.04
    sub = nt.nodes.new('ShaderNodeMath')
    sub.operation = 'SUBTRACT'
    sub.use_clamp = True
    nt.links.new(info.outputs['Intercept'], mul.inputs[0])
    nt.links.new(am.outputs['Fac'], sub.inputs[0])
    nt.links.new(mul.outputs[0], sub.inputs[1])
    nt.links.new(sub.outputs[0], h.inputs['Melanin'])
    nt.links.new(ar.outputs['Fac'], h.inputs['Melanin Redness'])
    nt.links.new(h.outputs['BSDF'], out.inputs['Surface'])
    return m


class Strands:
    """Accumulates curves (each a (S, 3) polyline) in groups of equal point count, with per-point radius and
    per-curve melanin/redness."""

    def __init__(self):
        self.groups = []

    def add(self, X, r_root, r_tip, mel, red, lengths=None):
        """X (n, S, 3). lengths: optional points to keep per curve (<= S); the rest is cut."""
        n, S, _ = X.shape
        if n == 0:
            return
        if lengths is None:
            lengths = np.full(n, S, int)
        lengths = np.clip(np.asarray(lengths, int), 2, S)
        mel = np.broadcast_to(np.asarray(mel, float), (n,)).astype(np.float32)
        red = np.broadcast_to(np.asarray(red, float), (n,)).astype(np.float32)
        self.groups.append((X.astype(np.float32), float(r_root), float(r_tip), lengths, mel, red))

    def counts(self):
        return sum(len(g[3]) for g in self.groups), int(sum(int(g[3].sum()) for g in self.groups))

    def write(self, name=OBJ, mat=None):
        sizes, pts, rad, mels, reds = [], [], [], [], []
        for X, r0, r1, lens, mel, red in self.groups:
            n, S, _ = X.shape
            for L in np.unique(lens):
                sel = np.where(lens == L)[0]
                pts.append(X[sel, :L].reshape(-1, 3))
                rad.append(np.tile(np.linspace(r0, r1, L, dtype=np.float32), len(sel)))
                sizes.extend([int(L)] * len(sel))
                mels.append(mel[sel]); reds.append(red[sel])
        old = bpy.data.objects.get(name)
        if old is not None:
            data = old.data
            bpy.data.objects.remove(old)
            try:
                bpy.data.hair_curves.remove(data)
            except Exception:
                pass
        cv = bpy.data.hair_curves.new(name)
        cv.add_curves(sizes)
        cv.position_data.foreach_set('vector', np.concatenate(pts).astype(np.float32).ravel())
        ra = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
        ra.data.foreach_set('value', np.concatenate(rad).astype(np.float32))
        for key, vals in (('p1_mel', mels), ('p1_red', reds)):
            at = cv.attributes.new(key, 'FLOAT', 'CURVE')
            at.data.foreach_set('value', np.clip(np.concatenate(vals), 0, 1).astype(np.float32))
        obj = bpy.data.objects.new(name, cv)
        bpy.context.scene.collection.objects.link(obj)
        if mat is not None:
            obj.data.materials.append(mat)
        return obj, len(sizes), int(sum(sizes))


# ----------------------------------------------------------------------------------------------- coils

def coils(sc, P, rng, out):
    """Type 4 coils: afro or tight-coil short cut. Adds strands to `out` (Strands). Returns info."""
    t0 = time.time()
    cut, n = P['cut'], int(P['n'])
    fr = sc.frame
    col = P['colour']
    roots, nrm, bd = sc.sample(n, rng, ramp=P['ramp'], floor=P['floor'], hl_noise=P['hl_noise'])
    rad = _unit(roots - sc.c)
    zE, yE = float(fr['ear_mid'][2]), float(fr['ear_mid'][1])
    hz = np.clip((roots[:, 2] - zE) / (sc.zT - zE), 0, 1)
    front = _ss(-0.005, 0.03, yE - roots[:, 1])
    nape = _ss(0.0, 0.03, zE - roots[:, 2]) * (1 - front)
    edge = _ss(0.0, P['edge_w'], bd)
    lump = 1 + _wave_noise(roots, rng, P['lump'], 0.03, 0.08)
    if cut == 'afro':
        L = P['ext'] * (P['side'] + (1 - P['side']) * hz) * (1 - (1 - P['nape']) * nape) * (0.3 + 0.7 * edge) * lump
        kup = 0.3 + 0.7 * front * (1 - edge)
        d = _unit(nrm + 0.8 * rad + kup[:, None] * UP)
        bend = 0.35
    else:
        L = P['len'] * (0.75 + 0.25 * hz) * (0.55 + 0.45 * edge) * lump
        comb = np.array([0.0, 1.0, -0.4])
        tang = _unit(comb[None] - (nrm @ comb)[:, None] * nrm)
        d = _unit(nrm + P['lean'] * tang)
        bend = 0.5
    L = np.clip(L * np.exp(rng.normal(0, 0.06, n)), 0.004, 0.16)

    # clumps: nearest of K clump roots
    K = max(64, n // int(P['clump_n']))
    ci = rng.choice(n, K, replace=False)
    kd = KDTree(K)
    for j, i in enumerate(ci):
        kd.insert(Vector(roots[i]), j)
    kd.balance()
    cid = np.fromiter((kd.find(Vector(p))[1] for p in roots), int, n)
    P0, n0, d0, L0 = roots[ci], nrm[ci], d[ci].copy(), L[ci]
    # clump paths may not enter the head (ears, forehead): bend them up and out until a coarse check passes
    uu = np.array([0.25, 0.45, 0.65, 0.85, 1.0])
    for _ in range(4):
        P1 = P0 + n0 * (bend * L0)[:, None]
        P2 = P0 + d0 * L0[:, None]
        Q = ((1 - uu)[None, :, None] ** 2 * P0[:, None] + 2 * ((1 - uu) * uu)[None, :, None] * P1[:, None]
             + (uu ** 2)[None, :, None] * P2[:, None])
        Qf = Q.reshape(-1, 3)
        _, mv = sc.push_out(Qf, np.full(len(Qf), 0.003))
        bad = mv.reshape(K, -1).any(1)
        if not bad.any():
            break
        d0[bad] = _unit(d0[bad] + 0.6 * n0[bad] + 0.4 * UP)
    P1 = P0 + n0 * (bend * L0)[:, None]
    P2 = P0 + d0 * L0[:, None]
    m_amp = P['meander'] * np.clip(L0 / 0.06, 0.3, 1.5)
    m_a1, m_a2 = _perp(d0, rng), _perp(d0, rng)
    m_f = rng.uniform(0.6, 1.6, (K, 2))
    m_p = rng.uniform(0, 2 * math.pi, (K, 2))
    c_ph = rng.uniform(0, 2 * math.pi, K)
    c_R = P['clump_R'] * rng.uniform(0.6, 1.2, K)

    # strand parameters
    off = roots - P0[cid]
    cl = np.clip(P['clump'] * rng.uniform(0.75, 1.15, n), 0, 0.97)
    ratio = np.clip(L / np.maximum(L0[cid], 1e-4), 0.6, 1.15)
    spread = _perp(d0[cid], rng) * (P['spread'] * rng.random(n))[:, None]
    r_s = P['coil_r'] * rng.uniform(0.75, 1.25, n)
    p_s = P['pitch'] * rng.uniform(0.8, 1.2, n)
    ph_s = rng.uniform(0, 2 * math.pi, n)
    fly = rng.random(n) < P['fly']
    ratio[fly] *= rng.uniform(1.1, 1.35, int(fly.sum()))
    r_s[fly] *= rng.uniform(2.0, 3.5, int(fly.sum()))
    spread[fly] *= 3.0
    arc = L * ratio * 1.15
    ppt = 5.0                                                            # points per coil turn
    S_need = np.clip(np.ceil(arc / p_s * ppt) + 3, 8, 260).astype(int)
    S_bin = (np.ceil(S_need / 12) * 12).astype(int)
    mel = np.clip(col['melanin'] + rng.normal(0, 0.015, n), 0, 1)
    red = np.full(n, col['redness'])
    npts = 0
    for S in np.unique(S_bin):
        g = np.where(S_bin == S)[0]
        j = cid[g]
        u = np.linspace(0, 1, S)[None]
        up_ = u * ratio[g, None]
        A, B_, C_ = ((1 - up_) ** 2)[..., None], (2 * (1 - up_) * up_)[..., None], (up_ ** 2)[..., None]
        X = A * P0[j, None] + B_ * P1[j, None] + C_ * P2[j, None]
        mw = (m_amp[j, None] * up_)[..., None]
        X = X + mw * (np.sin(2 * math.pi * m_f[j, None, 0:1] * up_[..., None] + m_p[j, None, 0:1]) * m_a1[j, None]
                      + np.sin(2 * math.pi * m_f[j, None, 1:2] * up_[..., None] + m_p[j, None, 1:2]) * m_a2[j, None])
        X = X + off[g, None] * (1 - cl[g, None] * _ss(0, 0.3, u))[..., None]
        X = X + spread[g, None] * (u * L[g, None])[..., None]
        T, N, Bn = ptf(X)
        s = arclen(X)
        ramp = _ss(0.0, 0.004, s)[..., None]
        # clump helix (phase shared by the clump: driven by the clump path parameter)
        phc = 2 * math.pi * (up_ * L0[j, None]) / P['clump_pitch'] + c_ph[j, None]
        Rc = (c_R[j, None] * ramp[..., 0])[..., None]
        off_c = Rc * (np.cos(phc)[..., None] * N + np.sin(phc)[..., None] * Bn)
        # strand helix with irregular radius and phase (4B/4C)
        nf = rng.uniform(1 / 0.008, 1 / 0.003, (len(g), 2))
        npf = rng.uniform(0, 2 * math.pi, (len(g), 2))
        irr = P['irregular']
        rr = r_s[g, None] * (1 + irr * np.sin(2 * math.pi * nf[:, :1] * s + npf[:, :1])) * ramp[..., 0]
        phs = 2 * math.pi * s / p_s[g, None] + ph_s[g, None] + 1.2 * irr * np.sin(2 * math.pi * nf[:, 1:] * s + npf[:, 1:])
        off_s = rr[..., None] * (np.cos(phs)[..., None] * N + np.sin(phs)[..., None] * Bn)
        # frizz: smooth wobble growing toward the tip
        fz = np.zeros_like(X)
        for _ in range(3):
            e = _unit(rng.normal(size=(len(g), 1, 3)))
            lam = rng.uniform(0.004, 0.012, (len(g), 1))
            fz += e * np.sin(2 * math.pi * s / lam + rng.uniform(0, 2 * math.pi, (len(g), 1)))[..., None]
        famp = P['frizz'] * np.where(fly[g], 3.0, 1.0)[:, None] * (u ** 0.8)
        Xf = X + off_c + off_s + fz * famp[..., None] / math.sqrt(1.5)
        out.add(Xf, 0.00005, 0.000032, mel[g], red[g])
        npts += int(len(g) * S)

    # fine baby hairs at the hairline: short loose coils
    nb = 1500
    br, bn, bb = sc.sample(nb, rng, ramp=0.004, floor=1.0, hl_noise=0.0,
                           accept=lambda p, nn, bd: (bd < 0.005).astype(float))
    if len(br):
        S = 16
        Lb = rng.uniform(0.002, 0.007, len(br))
        db = _unit(bn + 0.5 * _perp(bn, rng))
        u = np.linspace(0, 1, S)[None]
        X = br[:, None] + db[:, None] * (u * Lb[:, None])[..., None]
        T, N, Bn = ptf(X)
        ph = 2 * math.pi * u * Lb[:, None] / 0.0012 + rng.uniform(0, 6.28, (len(br), 1))
        X = X + 0.0004 * (u ** 0.5)[..., None] * (np.cos(ph)[..., None] * N + np.sin(ph)[..., None] * Bn)
        out.add(X, 0.00003, 0.00002, col['melanin'], col['redness'])
    return {'family': 'coils', 'cut': cut, 'strands': int(n), 'clumps': int(K), 'baby_hairs': int(len(br)),
            'flyaways': int(fly.sum()), 'length_m': [round(float(np.percentile(L, q)), 4) for q in (5, 50, 95)],
            'build_s': round(time.time() - t0, 2)}


# ----------------------------------------------------------------------------------------------- sections

def box_sections(sc, P, rng, n_roots=60000):
    """Square parted sections in brick-laid rings around the crown. Returns dict with the kept roots, their section,
    section centres/normals/sizes and the parting width used."""
    c, R = sc.c, sc.R
    a = _unit(np.array([0.0, P['crown_y'], 1.0]))
    f = np.array([0.0, -1.0, 0.0])
    e1 = _unit(f - (f @ a) * a)
    e2 = np.cross(a, e1)
    roots, nrm, bd = sc.sample(n_roots, rng, ramp=0.004, floor=0.35, hl_noise=0.002)
    v = _unit(roots - c)
    rho = R * np.arccos(np.clip(v @ a, -1, 1))
    psi = np.arctan2(v @ e2, v @ e1)
    s_row, s_cell = P['row'], P['cell']
    ring = np.floor((rho + 0.5 * s_row) / s_row).astype(int)
    rmax = int(ring.max()) + 1
    jit = rng.uniform(-0.15, 0.15, rmax + 1)
    rho_lo, rho_hi = (ring - 0.5) * s_row, (ring + 0.5) * s_row
    circ = 2 * math.pi * R * np.sin(np.clip(np.maximum(ring, 0.5) * s_row / R, 0, math.pi))
    ncell = np.maximum(1, np.round(circ / s_cell)).astype(int)
    ncell[ring == 0] = 1
    x = psi / (2 * math.pi) * ncell + np.where(ring % 2 == 1, 0.5, 0.0) + jit[ring]
    cell = np.floor(x).astype(int) % ncell
    d_ring = np.where(ring == 0, rho_hi - rho, np.minimum(rho - rho_lo, rho_hi - rho))
    fr_ = x - np.floor(x)
    d_cell = np.where(ring == 0, 1.0, np.minimum(fr_, 1 - fr_) * 2 * math.pi * R * np.sin(np.clip(rho / R, 1e-3, math.pi)) / ncell)
    dpart = np.minimum(d_ring, d_cell)
    hw = 0.5 * P['part_w'] * (1 + 0.25 * _wave_noise(roots, rng, 1.0, 0.01, 0.03))
    keep = dpart > hw
    roots, nrm, sid = roots[keep], nrm[keep], (ring * 1000 + cell)[keep]
    ids, inv, cnt = np.unique(sid, return_inverse=True, return_counts=True)
    med = float(np.median(cnt))
    big = cnt >= 0.18 * med
    cen = np.zeros((len(ids), 3))
    np.add.at(cen, inv, roots)
    cen /= cnt[:, None]
    bi = np.where(big)[0]
    # roots of tiny sections join the nearest kept section
    kdc = KDTree(len(bi))
    for k, i in enumerate(bi):
        kdc.insert(Vector(cen[i]), k)
    kdc.balance()
    remap = np.arange(len(ids))
    for i in np.where(~big)[0]:
        remap[i] = bi[kdc.find(Vector(cen[i]))[1]]
    inv = np.searchsorted(bi, remap[inv])
    cnt2 = np.bincount(inv, minlength=len(bi))
    cen2 = np.zeros((len(bi), 3))
    np.add.at(cen2, inv, roots)
    cen2 /= np.maximum(cnt2, 1)[:, None]
    base, bnrm = [], []
    for p in cen2:
        loc, nr_, _, _ = sc.bvh.find_nearest(Vector(p))
        base.append(np.array(loc)); bnrm.append(np.array(nr_))
    return {'roots': roots, 'normals': nrm, 'sec': inv, 'count': cnt2, 'base': np.array(base), 'bnormal': _unit(np.array(bnrm)),
            'median': float(np.median(cnt2)), 'axis': a}


def voronoi_sections(sc, P, rng, n_roots=50000):
    """Irregular sections (twists): blue-noise centres at P['spacing'], Voronoi cells, narrow soft partings."""
    roots, nrm, bd = sc.sample(n_roots, rng, ramp=0.006, floor=0.3, hl_noise=0.003)
    sp = P['spacing']
    chosen = np.zeros((0, 3))
    for i in rng.permutation(len(roots)):                                  # dart throwing
        if len(chosen) and np.min(np.linalg.norm(chosen - roots[i], axis=1)) < sp:
            continue
        chosen = np.vstack([chosen, roots[i]])
    cen = chosen
    kdc = KDTree(len(cen))
    for k, p in enumerate(cen):
        kdc.insert(Vector(p), k)
    kdc.balance()
    sec = np.zeros(len(roots), int)
    gap = np.zeros(len(roots))
    for i, p in enumerate(roots):
        h2 = kdc.find_n(Vector(p), 2)
        sec[i] = h2[0][1]
        gap[i] = (h2[1][2] - h2[0][2]) / 2 if len(h2) > 1 else 1.0
    keep = gap > 0.5 * P['part_w'] * rng.uniform(0.5, 1.5, len(roots))
    roots, nrm, sec = roots[keep], nrm[keep], sec[keep]
    cnt = np.bincount(sec, minlength=len(cen))
    good = cnt >= 8
    remap = -np.ones(len(cen), int)
    remap[good] = np.arange(int(good.sum()))
    ok = remap[sec] >= 0
    roots, nrm, sec = roots[ok], nrm[ok], remap[sec[ok]]
    cnt = np.bincount(sec)
    cen2 = np.zeros((len(cnt), 3))
    np.add.at(cen2, sec, roots)
    cen2 /= cnt[:, None]
    base, bnrm = [], []
    for p in cen2:
        loc, nr_, _, _ = sc.bvh.find_nearest(Vector(p))
        base.append(np.array(loc)); bnrm.append(np.array(nr_))
    return {'roots': roots, 'normals': nrm, 'sec': sec, 'count': cnt, 'base': np.array(base), 'bnormal': _unit(np.array(bnrm)),
            'median': float(np.median(cnt))}


# ----------------------------------------------------------------------------------------------- drape

class Colliders:
    """Head BVH (always), the image's garment BVH (if any), and a keep-out box in front of the face."""

    def __init__(self, sc, garment=None):
        self.sc = sc
        self.garment = None
        self.gz_min = -1e9
        self.gz_sh = -0.12
        if garment is not None:
            dg = bpy.context.evaluated_depsgraph_get()
            self.garment = BVHTree.FromObject(garment, dg)
            ge = garment.evaluated_get(dg)
            me = ge.to_mesh()
            gw = np.array([tuple(ge.matrix_world @ v.co) for v in me.vertices]).reshape(-1, 3)
            ge.to_mesh_clear()
            if len(gw):
                self.gz_min = float(gw[:, 2].min())
                sh = gw[np.abs(gw[:, 0]) > 0.08]
                self.gz_sh = float(sh[:, 2].max()) if len(sh) else float(gw[:, 2].max())
        L = sc.L
        self.face_x = 0.5 * float(L[15, 0] - L[1, 0]) * 0.85
        self.face_cx = float(L[27:36, 0].mean())
        # in front of the face, chin - 5 cm .. 5 mm above the brows (the temples and the scalp are left to the head
        # collision: a box reaching the hairline bent the temple ropes into rectangles)
        self.face_z = (float(L[8, 2]) - 0.05, float(sc.frame['brow'][2]) + 0.005)
        self.face_y = float(sc.frame['ear_mid'][1]) - 0.025

    def garment_push(self, X, m_garm):
        """Garment collision only above its lower edge + 1.5 cm (below it the nearest garment point is the edge,
        which would string rope ends along the hem)."""
        if self.garment is None:
            return X
        sel = np.where(X[:, 2] > self.gz_min + 0.015)[0]
        if len(sel):
            mg = m_garm[sel] if np.ndim(m_garm) else m_garm
            Y, _ = self.sc.push_out(X[sel], None, [(self.garment, mg)])
            X = X.copy()
            X[sel] = Y
        return X

    def apply(self, X, m_head, m_garm, side):
        """X (m, 3). side (m,) +-1: which way a point inside the face box is pushed."""
        X = self.keepout(X, side)
        X, _ = self.sc.push_out(X, None, [(self.sc.bvh, m_head)])
        return self.garment_push(X, m_garm)

    def keepout(self, X, side):
        x = X[:, 0] - self.face_cx
        inside = (np.abs(x) < self.face_x) & (X[:, 1] < self.face_y) & (X[:, 2] > self.face_z[0]) & (X[:, 2] < self.face_z[1])
        if inside.any():
            s = np.where(np.abs(x[inside]) > 0.004, np.sign(x[inside]), side[inside])
            X = X.copy()
            X[inside, 0] = self.face_cx + s * self.face_x
        return X


def drape(col, base, comb, lengths, rad, nseg, layer, side, rng, iters=24, gravity=1.0, lift=0.15, repel=True):
    """Centre lines of B ropes (braids, twists) from base points. Growth as hairtools.grow_guides: each step bends
    toward gravity and the rope's comb direction; over the upper scalp a step is held at the rope's layer distance (so
    ropes lie on the head above its widest part, higher roots further out), elsewhere it only keeps clear of the head,
    the garment and the face keep-out box. Then a relaxation: gravity, follow-the-leader length constraints, mild
    bending, neighbour repulsion and the same collisions. Returns X (B, nseg + 1, 3)."""
    sc = col.sc
    B = len(base)
    ds = lengths / nseg
    X = np.zeros((B, nseg + 1, 3))
    X[:, 0] = base
    zr = base[:, 2]
    lay = rad + 0.0006 + layer * (zr - zr.min()) / (np.ptp(zr) + 1e-9)
    m_garm = rad + 0.001
    on_scalp = sc.mask[sc.tris].any(1)
    d = _unit(lift * sc_normals(sc, base) + (1 - lift) * comb)
    # gravity tilted per rope: ropes rooted in front of the ears slide off the shoulders to the front, the others
    # to the back (otherwise they rest on the garment's shoulder like a shelf)
    # (only at and below the shoulder line: above it the ropes hang straight)
    tilt = np.where(base[:, 1] < float(sc.frame['ear_mid'][1]) - 0.005, -0.4, 0.4)
    z_sh = col.gz_sh + 0.03

    def grav(Z):                                                          # Z (..., ) heights -> (..., 3) directions
        t = tilt.reshape((-1,) + (1,) * (Z.ndim - 1)) * (Z < z_sh)
        return _unit(np.stack([np.zeros_like(Z), t, -np.ones_like(Z)], -1))
    free = np.zeros(B, bool)
    k_free = np.full(B, nseg + 1)                                          # first segment off the scalp
    for k in range(1, nseg + 1):
        gk = gravity * np.where(free, 3.0, 1.0) * 0.6
        ck = np.where(free, 0.0, 0.6)
        g = grav(X[:, k - 1, 2])
        d = _unit(d + g * (gk * 4.0 / nseg)[:, None] + comb * (ck * 4.0 / nseg)[:, None])
        q = X[:, k - 1] + d * ds[:, None]
        q = col.keepout(q, side)
        for i in range(B):
            v = Vector(q[i])
            loc, nrm, ti, dist = sc.bvh.find_nearest(v)
            if loc is None:
                continue
            h = (v - loc).dot(nrm)
            if on_scalp[ti] and nrm.z > -0.25:
                v = loc + nrm * float(lay[i])
                free[i] = False
            else:
                free[i] = True
                if h < float(lay[i]) * 0.6:
                    v = loc + nrm * float(lay[i]) * 0.6
            q[i] = v
        q = col.garment_push(q, m_garm)
        d = _unit(q - X[:, k - 1])
        X[:, k] = q
        k_free = np.where(free & (k_free > nseg), k, k_free)
    pin = np.arange(nseg + 1)[None, :] < np.maximum(k_free, 1)[:, None]    # (B, nseg + 1)
    X_pin = X.copy()
    sides = np.repeat(side, nseg + 1)
    mh = np.repeat(lay * 0.8, nseg + 1)
    mg = np.repeat(m_garm, nseg + 1)
    dmin = 2 * rad.mean() * 0.95
    owner = np.repeat(np.arange(B), nseg + 1)
    for it in range(iters):
        X[:, 2:] += (0.3 * gravity * ds)[:, None, None] * grav(X[:, 2:, 2])
        for k in range(1, nseg + 1):                                       # follow the leader: keep segment lengths
            v = X[:, k] - X[:, k - 1]
            X[:, k] = X[:, k - 1] + _unit(v) * ds[:, None]
        X[:, 2:-1] += 0.15 * (0.5 * (X[:, 1:-2] + X[:, 3:]) - X[:, 2:-1])      # bending: mild smoothing
        if repel and it % 2 == 0:
            F = X.reshape(-1, 3)
            kd = KDTree(len(F))
            for i, p in enumerate(F):
                kd.insert(Vector(p), i)
            kd.balance()
            push = np.zeros_like(F)
            for i, p in enumerate(F):
                if i % (nseg + 1) < 2:
                    continue
                for (_, j, dist) in kd.find_range(Vector(p), dmin):
                    if owner[j] == owner[i] or dist < 1e-9:
                        continue
                    push[i] += (F[i] - F[j]) / dist * (dmin - dist) * 0.5
            pn = np.linalg.norm(push, axis=1, keepdims=True)
            push *= np.minimum(1.0, 0.5 * dmin / np.maximum(pn, 1e-12))       # crowded points: no explosions
            X = (F + push).reshape(B, nseg + 1, 3)
        F = col.apply(X.reshape(-1, 3), mh, mg, sides)
        X = F.reshape(B, nseg + 1, 3)
        X[pin] = X_pin[pin]
    for k in range(1, nseg + 1):
        v = X[:, k] - X[:, k - 1]
        X[:, k] = X[:, k - 1] + _unit(v) * ds[:, None]
    X[pin] = X_pin[pin]
    F = col.apply(X.reshape(-1, 3), mh, mg, sides)
    X = F.reshape(B, nseg + 1, 3)
    X[pin] = X_pin[pin]
    return X


def sc_normals(sc, P):
    out = np.zeros_like(P)
    for i, p in enumerate(P):
        out[i] = np.array(sc.bvh.find_nearest(Vector(p))[1])
    return _unit(out)


def rope_dirs(sec, sc, style, part_x, front_y):
    """Comb direction (tangent to the head) of each braid / twist at its base, and the side of the parting."""
    b, n = sec['base'], sec['bnormal']
    x = b[:, 0] - part_x
    side = np.where(x >= 0, 1.0, -1.0)
    front = _ss(-0.01, 0.02, front_y - b[:, 1])[:, None]                  # 1 well in front of the ears
    radial = _unit(np.stack([b[:, 0] - sc.c[0], b[:, 1] - sc.c[1], np.zeros(len(b))], 1))
    if style == 'back':
        tgt = front * np.array([0.0, 1.0, -0.5])[None] + (1 - front) * (0.25 * radial + np.array([0.0, 0.3, -1.0])[None])
    else:
        lat = np.stack([side, np.full(len(b), 0.6), np.full(len(b), 0.1)], 1)
        tgt = front * lat + (1 - front) * (0.25 * radial + np.array([0.0, 0.2, -1.0])[None])
    comb = tgt - (tgt * n).sum(1, keepdims=True) * n
    return _unit(comb), side


# ----------------------------------------------------------------------------------------------- ropes (braids, twists)

def rope_fibres(C, P, rng, out, nstr, w, rs, lam, nfib, mel, red, frizz=0.0, fly=0.02, coily=False, tail=0.015,
                chunk=12):
    """Fibres of B ropes with centre lines C (B, M, 3) (uniform arc spacing). nstr = 3 (plait) or 2 (twist).
    w, rs, lam: (B,) half-amplitude of the strand paths, strand radius, period. Adds to `out`; returns points.
    Works in chunks of ropes to bound memory."""
    B = len(C)
    mel = np.broadcast_to(np.asarray(mel, float), (B,))
    red = np.broadcast_to(np.asarray(red, float), (B,))
    n = 0
    for a in range(0, B, chunk):
        sl = slice(a, a + chunk)
        n += _rope_chunk(C[sl], rng, out, nstr, w[sl], rs[sl], lam[sl], nfib, mel[sl], red[sl], frizz, fly, coily, tail)
    return n


def _rope_chunk(C, rng, out, nstr, w, rs, lam, nfib, mel, red, frizz, fly, coily, tail):
    B, M, _ = C.shape
    s = arclen(C)
    Ltot = s[:, -1]
    # initial normal: tangent to the head (lateral), so the plait's flat face looks outward
    t0 = _unit(C[:, 1] - C[:, 0])
    outw = _unit(C[:, 0] - np.array([0.0, 0.0, 0.05]))
    n0 = np.cross(outw, t0)
    T, N, Bn = ptf(C, n0)
    rel = s / Ltot[:, None]
    env = _ss(0.0, 0.012, s) * 0.6 + 0.4
    env = env * (1 - 0.55 * _ss(0.85, 1.0, rel))
    phi0 = rng.uniform(0, 2 * math.pi, B)
    npts = 0
    for k in range(nstr):
        th = 2 * math.pi * s / lam[:, None] + phi0[:, None] + 2 * math.pi * k / nstr
        if nstr == 3:
            a1, a2 = np.sin(th), 0.5 * np.sin(2 * th)
        else:
            a1, a2 = np.cos(th), np.sin(th)
        Sk = C + (w[:, None] * env)[..., None] * (a1[..., None] * N + a2[..., None] * Bn)
        tk = _unit(np.gradient(Sk, axis=1))
        e1 = _unit(N - (N * tk).sum(-1, keepdims=True) * tk)
        e2 = np.cross(tk, e1)
        # fibres: positions in the strand cross-section (more toward the surface), slowly twisting
        F = nfib
        rho = np.sqrt(rng.uniform(0.2, 1.0, (B, F)))[..., None]            # (B, F, 1)
        psi = rng.uniform(0, 2 * math.pi, (B, F))[..., None]
        tw = 2 * math.pi * s[:, None, :] / lam[:, None, None] * (0.25 if nstr == 3 else 0.8)   # (B, 1, M)
        ang = psi + tw
        rr = (rs[:, None, None] * env[:, None, :]) * rho                  # (B, F, M)
        ofs = (rr * np.cos(ang))[..., None] * e1[:, None] + ((0.65 if nstr == 3 else 0.8) * rr * np.sin(ang))[..., None] * e2[:, None]
        X = Sk[:, None] + ofs                                              # (B, F, M, 3)
        if frizz > 0:
            for _ in range(2):
                e = _unit(rng.normal(size=(B, F, 1, 3)))
                lamf = rng.uniform(0.003, 0.01, (B, F, 1))
                X = X + frizz * e * np.sin(2 * math.pi * s[:, None, :] / lamf + rng.uniform(0, 6.28, (B, F, 1)))[..., None]
        # flyaway loops: a fibre leaves the strand over 1-3 cm and comes back
        fl = rng.random((B, F)) < fly
        if fl.any():
            bi, fi = np.where(fl)
            s0 = rng.uniform(0.03, 0.9, len(bi)) * Ltot[bi]
            ln = rng.uniform(0.008, 0.03, len(bi))
            amp = rng.uniform(0.0015, 0.005, len(bi)) * (1.6 if coily else 1.0)
            sb = s[bi]
            bump = np.clip((sb - s0[:, None]) / ln[:, None], 0, 1)
            bump = np.sin(math.pi * bump) * ((sb > s0[:, None]) & (sb < (s0 + ln)[:, None]))
            dirv = _unit(ofs[bi, fi] + 1e-6 * N[bi])
            X[bi, fi] = X[bi, fi] + (amp[:, None] * bump)[..., None] * dirv
        # per-fibre length: staggered ends inside the tapered tail, a few broken short fibres
        endf = 1 - rng.uniform(0, 0.05, (B, F))
        brk = rng.random((B, F)) < 0.04
        endf[brk] = rng.uniform(0.15, 0.85, int(brk.sum()))
        # unbraided tail: spread the fibres a little over the last `tail` metres
        tailw = _ss(Ltot[:, None] - tail, Ltot[:, None], s)                 # (B, M)
        X = X + (tailw[:, None, :, None] * 0.6) * ofs
        idx_end = np.zeros((B, F), int)
        for b in range(B):
            idx_end[b] = np.clip(np.searchsorted(s[b], endf[b] * Ltot[b]), 2, M)
        # broken fibre ends stick out a little
        if brk.any():
            bi, fi = np.where(brk)
            for b, f_ in zip(bi, fi):
                e = idx_end[b, f_]
                kk = max(2, e - 4)
                X[b, f_, kk:e] += (np.linspace(0, 1, e - kk) ** 2)[:, None] * 0.003 * _unit(ofs[b, f_, kk:e] + 1e-6)
        Xs = X.reshape(B * F, M, 3)
        lens = idx_end.reshape(-1)
        out.add(Xs, 0.00006, 0.00005, np.repeat(mel, F), np.repeat(red, F), lengths=lens)
        npts += int(lens.sum())
    return npts


def root_bundles(sc, sec, rad_b, rng, out, mel, red, per=1.0):
    """Hair pulled from each root of a section to its braid base, lying on the scalp (0.4 mm up), rising into the base.
    The fibres depend only on the person (not on the image's garment), so they are cached in `sec`."""
    if 'root_X' in sec:
        out.add(sec['root_X'], 0.00004, 0.00004, mel, red)
        return len(sec['root_X'])
    roots, s_id = sec['roots'], sec['sec']
    if per < 1.0:
        k = rng.random(len(roots)) < per
        roots, s_id = roots[k], s_id[k]
    b = sec['base'][s_id] + sec['bnormal'][s_id] * (rad_b[s_id] * 0.7)[:, None]
    S = 8
    t = np.linspace(0, 1, S)[None, :, None]
    X = roots[:, None] * (1 - t) + b[:, None] * t
    F = X.reshape(-1, 3)
    out_f = np.empty_like(F)
    tt = np.tile(np.linspace(0, 1, S), len(roots))
    for i, p in enumerate(F):
        loc, nr_, _, _ = sc.bvh.find_nearest(Vector(p))
        if loc is None:
            out_f[i] = p
            continue
        h = 0.0004 + 0.0
        out_f[i] = np.array(loc) + np.array(nr_) * h
    X2 = out_f.reshape(len(roots), S, 3)
    w = (np.linspace(0, 1, S) ** 2.5)[None, :, None]
    X2 = X2 * (1 - w) + X * w
    X2[:, -1] = b
    X2 = X2 + rng.normal(0, 0.00015, X2.shape) * np.linspace(0, 1, S)[None, :, None]
    sec['root_X'] = X2.astype(np.float32)
    out.add(X2, 0.00004, 0.00004, mel, red)
    return len(roots)


def braids(sc, P, rng, out, coll, sec=None):
    """Box braids. `sec` = cached box_sections (per person). Adds strands; returns (info, sec)."""
    t0 = time.time()
    if sec is None:
        sec = box_sections(sc, P, np.random.default_rng(_h('sec', P['seed'])))
    nb = len(sec['base'])
    sz = np.clip(np.sqrt(sec['count'] / sec['median']), 0.6, 1.0)
    W = P['width'] * sz
    w = W / 3.1
    rs = 0.72 * w
    rad_b = 0.5 * W
    lam = P['period'] * W
    front_y = float(sc.frame['ear_mid'][1]) - 0.01
    comb, side = rope_dirs(sec, sc, P['style'], P['part_x'], front_y)
    base = sec['base'] + sec['bnormal'] * (rad_b * 0.7)[:, None]
    lengths = P['length'] * (1 + rng.normal(0, 0.02, nb))
    nseg = max(24, int(round(P['length'] / 0.0125)))
    t1 = time.time()
    Xc = drape(coll, base, comb, lengths, rad_b, nseg, layer=0.6 * P['width'], side=side, rng=rng)
    t2 = time.time()
    ds_f = float(np.median(lam)) / 12
    M = int(np.ceil(lengths.max() / ds_f)) + 2
    C = resample(Xc, M)
    ext = P['ext']
    natural = P['colour']
    npts = rope_fibres(C, P, rng, out, 3, w, rs, lam, P['fibres'], ext['melanin'], ext['redness'], fly=P['fly'])
    nroot = root_bundles(sc, sec, rad_b, rng, out, natural['melanin'], natural['redness'])
    return ({'family': 'braids', 'braids': int(nb), 'style': P['style'], 'root_fibres': int(nroot),
             'fibre_points': int(npts), 'drape_s': round(t2 - t1, 2), 'build_s': round(time.time() - t0, 2)}, sec)


def twists(sc, P, rng, out, coll, sec=None):
    """Two-strand twists on natural hair. Adds strands; returns (info, sec)."""
    t0 = time.time()
    if sec is None:
        sec = voronoi_sections(sc, P, np.random.default_rng(_h('sec', P['seed'])))
    nb = len(sec['base'])
    sz = np.clip(np.sqrt(sec['count'] / sec['median']), 0.6, 1.0)
    W = P['width'] * sz
    w = 0.28 * W
    rs = 0.42 * W
    rad_b = 0.5 * W
    lam = P['period'] * W
    front_y = float(sc.frame['ear_mid'][1]) - 0.01
    comb, side = rope_dirs(sec, sc, 'back' if P['style'] == 'back' else 'middle', 0.0, front_y)
    base = sec['base'] + sec['bnormal'] * (rad_b * 0.6)[:, None]
    lengths = P['length'] * (1 + rng.normal(0, 0.08, nb))
    nseg = max(14, int(round(P['length'] / 0.01)))
    t1 = time.time()
    col = P['colour']
    Xc = drape(coll, base, comb, lengths, rad_b, nseg, layer=0.5 * P['width'], side=side, rng=rng, gravity=0.6,
               lift=0.45)
    t2 = time.time()
    ds_f = float(np.median(lam)) / 10
    M = int(np.ceil(lengths.max() / ds_f)) + 2
    C = resample(Xc, M)
    # springy centre line: a loose helix around the draped line
    T, N, Bn = ptf(C)
    s = arclen(C)
    ph = 2 * math.pi * s / P['spring_pitch'] + rng.uniform(0, 6.28, (nb, 1))
    amp = P['springy'] * _ss(0.0, 0.03, s) * rng.uniform(0.6, 1.3, (nb, 1))
    C = C + amp[..., None] * (np.cos(ph)[..., None] * N + np.sin(ph)[..., None] * Bn)
    npts = rope_fibres(C, P, rng, out, 2, w, rs, lam, P['fibres'], col['melanin'], col['redness'], frizz=P['frizz'],
                       fly=P['fly'], coily=True, tail=0.012)
    nroot = root_bundles(sc, sec, rad_b, rng, out, col['melanin'], col['redness'], per=0.7)
    return ({'family': 'twists', 'twists': int(nb), 'style': P['style'], 'root_fibres': int(nroot), 'fibre_points': int(npts),
             'drape_s': round(t2 - t1, 2), 'build_s': round(time.time() - t0, 2)}, sec)


# ----------------------------------------------------------------------------------------------- entry point

_CACHE = {}


def build(P, garment=None, img=''):
    """Build the person's hair for one image. Coils are built once per person and reused; braids and twists keep
    their sections per person and re-drape per image (the garment differs per image). Returns (object, info)."""
    hd = bpy.data.objects['ICT_Head']
    key = (P['family'], P['tid'])
    obj = bpy.data.objects.get(OBJ)
    if P['family'] == 'coils' and obj is not None and _CACHE.get('obj_key') == key:
        return obj, dict(_CACHE['info'], reused=True)
    t0 = time.time()
    if _CACHE.get('key') != key:
        _CACHE.clear()
        _CACHE['key'] = key
        _CACHE['scalp'] = Scalp(hd)
        _CACHE['sec'] = None
    sc = _CACHE['scalp']
    rng = np.random.default_rng([P['seed'], _h(img)]) if P['family'] != 'coils' else np.random.default_rng(P['seed'])
    out = Strands()
    if P['family'] == 'coils':
        info = coils(sc, P, rng, out)
    else:
        col = Colliders(sc, garment)
        if P['family'] == 'braids':
            info, _CACHE['sec'] = braids(sc, P, rng, out, col, _CACHE.get('sec'))
        else:
            info, _CACHE['sec'] = twists(sc, P, rng, out, col, _CACHE.get('sec'))
    _CACHE['n_built'] = int(_CACHE.get('n_built', 0)) + 1
    t1 = time.time()
    obj, ncurves, npts = out.write(OBJ, material(P))
    info.update(curves=ncurves, points=npts, write_s=round(time.time() - t1, 2), total_s=round(time.time() - t0, 2))
    _CACHE['obj_key'] = key
    _CACHE['info'] = info
    return obj, info


def clear():
    o = bpy.data.objects.get(OBJ)
    if o is not None:
        data = o.data
        bpy.data.objects.remove(o)
        try:
            bpy.data.hair_curves.remove(data)
        except Exception:
            pass
    _CACHE.clear()
