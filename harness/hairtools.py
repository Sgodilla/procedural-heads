"""Strand hair for the ICT head (Blender side, numpy only): scalp selection, guide growth with head collision,
child interpolation with clumping and noise, a Curves object and a Principled Hair BSDF material.

  import hairtools
  scalp = hairtools.scalp_region(head)                     # vertex mask + head frame from the landmarks
  guides = hairtools.grow_guides(head, scalp, length=0.14, style='side_part')
  obj = hairtools.make_hair(head, scalp, guides, n_children=40000)
  hairtools.hair_material(obj, melanin=0.85, redness=0.35)

Everything is plain arrays, so an agent can replace any stage with its own code (its own guides, a different
direction field, cut lengths per region) and call the later stages unchanged.
"""
import json
import math
import os

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
LANDMARKS = os.path.join(HERE, '..', 'assets', 'ict', 'landmarks68_calibrated.json')


def _eval_mesh(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    eo = obj.evaluated_get(dg)
    me = eo.to_mesh()
    mw = np.array(obj.matrix_world)
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(n, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
    nr = np.empty(n * 3, np.float32)
    me.vertices.foreach_get('normal', nr)
    nr = nr.reshape(n, 3).astype(np.float64) @ mw[:3, :3].T
    nr /= np.linalg.norm(nr, axis=1, keepdims=True) + 1e-12
    tris = []
    for p in me.polygons:
        v = list(p.vertices)
        for k in range(1, len(v) - 1):
            tris.append((v[0], v[k], v[k + 1]))
    # per-vertex UV (first loop wins) for region rules
    uv = np.zeros((n, 2))
    if me.uv_layers.get('UVMap'):
        lu = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers['UVMap'].data.foreach_get('uv', lu)
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get('vertex_index', lv)
        uv[lv] = lu.reshape(-1, 2)
    eo.to_mesh_clear()
    return co, nr, np.array(tris, np.int64), uv


def head_frame(co):
    lm = json.load(open(LANDMARKS))['landmarks68']
    lm = np.asarray(lm)
    P = co[lm]
    brow = P[[19, 24]].mean(0)
    sub = P[33]
    ear = P[[0, 16]].mean(0)
    third = brow[2] - sub[2]
    return {'brow': brow, 'subnasale': sub, 'ear_mid': ear, 'third': third,
            'half_width': float(abs(P[16, 0] - P[0, 0]) / 2)}


def scalp_region(head, front=0.85, nape=1.0, exclude_ears=True):
    """Template scalp: a swim-cap plane through the front hairline (front x facial third above the brows) and the
    nape (nape x facial third below the ear-level contour landmarks), cut along the head's mid-sagittal plane, without the ears.
    Returns dict(mask, co, normals, tris, frame)."""
    co, nr, tris, uv = _eval_mesh(head)
    n_head = 14062 if len(co) >= 14062 else len(co)
    fr = head_frame(co)
    mid = np.abs(co[:n_head, 0]) < 0.01
    zT = fr['brow'][2] + front * fr['third']
    zN = fr['ear_mid'][2] - nape * fr['third']
    # front point: most forward midline vertex near zT; back point: most backward midline vertex near zN
    sel = np.where(mid & (np.abs(co[:n_head, 2] - zT) < 0.006))[0]
    yT = co[sel, 1].min()
    sel = np.where(mid & (np.abs(co[:n_head, 2] - zN) < 0.006))[0]
    yN = co[sel, 1].max()
    b = (zN - zT) / (yN - yT)
    a = zT - b * yT
    m = np.zeros(len(co), bool)
    m[:n_head] = co[:n_head, 2] > a + b * co[:n_head, 1]
    m[:n_head] &= nr[:n_head] @ np.array([0, 0, 1.0]) > -0.6   # no downward-facing (under the jaw)
    if exclude_ears:
        u, v = uv[:n_head, 0], uv[:n_head, 1]
        ears = (u < 1) & ((u < 0.10) | (u > 0.90)) & (v > 0.40) & (v < 0.71)
        ut = u - 1   # back tile: mouth socket island top-left, eye sockets top-right, crown in between
        socket = (u > 1) & (((ut < 0.245) & (v > 0.70)) | ((ut > 0.72) & (v > 0.83)))
        m[:n_head] &= ~ears & ~socket
    tri_mask = m[tris].all(1)
    fr.update({'plane_a': a, 'plane_b': b, 'zT': zT, 'zN': zN, 'yT': yT, 'yN': yN})
    return {'mask': m, 'co': co, 'normals': nr, 'tris': tris, 'scalp_tris': tris[tri_mask], 'frame': fr}


def sample_roots(scalp, n, seed=0):
    rng = np.random.default_rng(seed)
    T = scalp['scalp_tris']
    co, nr = scalp['co'], scalp['normals']
    A = np.linalg.norm(np.cross(co[T[:, 1]] - co[T[:, 0]], co[T[:, 2]] - co[T[:, 0]]), axis=1) / 2
    idx = rng.choice(len(T), n, p=A / A.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    p = np.einsum('nk,nkd->nd', w, co[T[idx]])
    nn = np.einsum('nk,nkd->nd', w, nr[T[idx]])
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    return p, nn


def _bvh(scalp):
    return BVHTree.FromPolygons([tuple(map(float, v)) for v in scalp['co']], [tuple(map(int, t)) for t in scalp['tris']])


def style_direction(p, n, frame, style='side_part', part_x=0.025):
    """Tangent comb direction at the roots. side_part: away from a parting line at x = part_x on the front half of
    the head, blending into down-and-back behind the ears. back: everything combed back. down: radial from the
    crown, then down."""
    c = np.array([0.0, frame['ear_mid'][1], frame['ear_mid'][2]])
    front = 1 / (1 + np.exp(-(c[1] + 0.01 - p[:, 1]) / 0.015))     # 1 in front of the ears, 0 behind
    out = np.zeros_like(p)
    if style == 'side_part':
        side = np.sign(p[:, 0] - part_x)
        side[side == 0] = 1
        out[:, 0] = side * front
        out[:, 1] = (1 - front) * 0.5
        out[:, 2] = -0.3 - 0.7 * (1 - front)
    elif style == 'back':
        out[:, 1] = 1.0
        out[:, 2] = -0.4
    elif style == 'down':
        out[:, :2] = p[:, :2] - c[:2]
        out[:, :2] /= np.linalg.norm(out[:, :2], axis=1, keepdims=True) + 1e-9
        out[:, 2] = -1.0
    else:
        raise ValueError(style)
    out -= (out * n).sum(1, keepdims=True) * n   # tangent
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    return out


def part_labels(p, frame, style='side_part', part_x=0.025):
    """Which side of the parting a root is on (+1 / -1 in front of the ears, 0 behind), so children only blend
    guides from their own side and no strand crosses the parting."""
    if style != 'side_part':
        return np.zeros(len(p), np.int64)
    c_y = frame['ear_mid'][1]
    lab = np.where(p[:, 0] >= part_x, 1, -1)
    lab[p[:, 1] > c_y + 0.01] = 0
    return lab


def grow_guides(head, scalp, n=600, length=0.14, segments=24, style='side_part', lift=0.15, gravity=0.6,
                offset=0.002, layer=0.008, seed=0, lengths=None, comb_weight=0.6):
    """Grow guide strands by draping: each step bends the direction toward gravity and the comb direction; a step
    that would come closer to the head than the strand's layer distance slides along that layer instead, so hair
    lies on the scalp above the head's widest part and hangs freely below it. Roots higher on the head get a larger
    layer distance, so crown hair lies over hair from lower down. Returns dict(roots, normals, points (n, S+1, 3))."""
    roots, nn = sample_roots(scalp, n, seed)
    comb = style_direction(roots, nn, scalp['frame'], style)
    tree = _bvh(scalp)
    on_scalp = scalp['mask'][scalp['tris']].any(1)
    L = np.full(n, float(length)) if lengths is None else np.asarray(lengths, float)
    step = L / segments
    zr = roots[:, 2]
    lay = offset + layer * (zr - zr.min()) / (np.ptp(zr) + 1e-9)
    out = np.zeros((n, segments + 1, 3))
    g = Vector((0, 0, -1))
    for i in range(n):
        p = Vector(roots[i])
        c = Vector(comb[i])
        d = (Vector(nn[i]) * lift + c * (1 - lift)).normalized()
        out[i, 0] = p
        free = False
        for k in range(1, segments + 1):
            gk = gravity * (3.0 if free else 1.0)   # off the scalp nothing holds the strand up: it drops
            ck = 0.0 if free else comb_weight
            d = (d + g * gk * (1.0 / segments) * 4 + c * ck * (1.0 / segments) * 4).normalized()
            q = p + d * step[i]
            loc, nrm, ti, dist = tree.find_nearest(q)
            if loc is not None:
                h = (q - loc).dot(nrm)
                if on_scalp[ti] and nrm.z > -0.25:
                    if h != lay[i]:               # lie on this strand's layer over the scalp
                        q = loc + nrm * lay[i]
                    free = False
                else:
                    free = True
                    if h < offset:                # face, ears, neck: only keep clear of the skin
                        q = loc + nrm * offset
                d = (q - p).normalized()
            p = q
            out[i, k] = p
    return {'roots': roots, 'normals': nn, 'points': out, 'style': style, 'frame': scalp['frame'],
            'labels': part_labels(roots, scalp['frame'], style)}


def interpolate_children_np(scalp, guides, n_children=40000, k=4, clump=0.55, clump_shape=1.5, noise=0.004,
                            seed=1):
    """Children rooted on the scalp take the inverse-distance blend of their k nearest guides' shapes, clump toward
    the nearest guide toward the tip, and get smooth random offsets."""
    rng = np.random.default_rng(seed)
    roots, _ = sample_roots(scalp, n_children, seed + 100)
    G = guides['points']
    gr = G[:, 0]
    S = G.shape[1]
    # brute-force kNN in chunks (guides are few), only among guides on the child's side of the parting
    glab = guides.get('labels', np.zeros(len(gr), np.int64))
    clab = part_labels(roots, guides['frame'], guides.get('style', '')) if 'frame' in guides else np.zeros(n_children, np.int64)
    idx = np.zeros((n_children, k), np.int64)
    dst = np.zeros((n_children, k))
    for s in range(0, n_children, 4096):
        d = np.linalg.norm(roots[s:s + 4096, None] - gr[None], axis=2)
        cross = (clab[s:s + 4096, None] * glab[None, :]) < 0       # opposite sides of the parting
        d = np.where(cross, 1e3, d)
        j = np.argpartition(d, k, axis=1)[:, :k]
        idx[s:s + 4096] = j
        dst[s:s + 4096] = np.take_along_axis(d, j, 1)
    w = 1 / (dst + 1e-4) ** 2
    w /= w.sum(1, keepdims=True)
    shape = G - gr[:, None]                                         # guide shapes relative to their roots
    child = roots[:, None] + np.einsum('nk,nksd->nsd', w, shape[idx])
    t = np.linspace(0, 1, S)[None, :, None]
    near = idx[np.arange(n_children), dst.argmin(1)]
    target = G[near]                                                # clump onto the guide strand itself
    cl = clump * rng.uniform(0.6, 1.0, (n_children, 1, 1))
    child = child + (cl * t ** clump_shape) * (target - child)
    # smooth per-strand noise: two random sinusoids along the strand, growing toward the tip
    ph = rng.uniform(0, 2 * math.pi, (n_children, 1, 3))
    fq = rng.uniform(1.0, 3.0, (n_children, 1, 1))
    child = child + noise * t * np.sin(2 * math.pi * fq * t + ph)
    return child


def make_hair(head, scalp, guides, n_children=40000, name='Hair', root_radius=0.00006, tip_radius=0.00002,
              **kw):
    pts = interpolate_children_np(scalp, guides, n_children, **kw)
    n, S, _ = pts.shape
    cv = bpy.data.hair_curves.new(name)
    cv.add_curves([S] * n)
    cv.position_data.foreach_set('vector', pts.astype(np.float32).ravel())
    r = np.linspace(root_radius, tip_radius, S, dtype=np.float32)
    rad = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
    rad.data.foreach_set('value', np.tile(r, n))
    obj = bpy.data.objects.new(name, cv)
    bpy.context.scene.collection.objects.link(obj)
    try:
        cv.surface = head
        cv.surface_uv_map = 'UVMap'
    except Exception:
        pass
    return obj


def hair_material(obj, melanin=0.85, redness=0.35, roughness=0.32, radial_roughness=0.35, coat=0.0,
                  random_color=0.12, random_roughness=0.15, name='Hair_mat'):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    h = nt.nodes.new('ShaderNodeBsdfHairPrincipled')
    h.parametrization = 'MELANIN'
    h.inputs['Melanin'].default_value = melanin
    h.inputs['Melanin Redness'].default_value = redness
    h.inputs['Roughness'].default_value = roughness
    h.inputs['Radial Roughness'].default_value = radial_roughness
    h.inputs['Coat'].default_value = coat
    h.inputs['Random Color'].default_value = random_color
    h.inputs['Random Roughness'].default_value = random_roughness
    nt.links.new(h.outputs['BSDF'], out.inputs['Surface'])
    obj.data.materials.clear()
    obj.data.materials.append(m)
    return m


def lid_margins(head, eye_names=('ICT_Eye_L', 'ICT_Eye_R')):
    """Upper and lower lid margins of the ICT head. The mesh is closed at the eyes (the lids run on into the eye
    sockets), so the margin is the UV seam between the face tile (u < 1) and the eye-socket island of the back
    tile (u - 1 > 0.72, v > 0.83). Returns {eye: {'upper': (n, 3), 'lower': (n, 3), 'centre': (3,)}}, each lid
    ordered from the inner to the outer corner."""
    co, _, _, _ = _eval_mesh(head)
    me = head.data
    nl = len(me.loops)
    lu = np.empty(nl * 2, np.float32)
    me.uv_layers['UVMap'].data.foreach_get('uv', lu)
    lu = lu.reshape(nl, 2)
    lv = np.empty(nl, np.int32)
    me.loops.foreach_get('vertex_index', lv)
    face_v = set(lv[lu[:, 0] < 1].tolist())
    sock_v = set(lv[(lu[:, 0] > 1) & (lu[:, 0] - 1 > 0.72) & (lu[:, 1] > 0.83)].tolist())
    margin = face_v & sock_v
    ev = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get('vertices', ev)
    ev = ev.reshape(-1, 2)
    nbr = {}
    for a, b in ev:
        if a in margin and b in margin:
            nbr.setdefault(int(a), []).append(int(b))
            nbr.setdefault(int(b), []).append(int(a))
    out = {}
    for name in eye_names:
        eo = bpy.data.objects.get(name)
        if eo is None:
            continue
        c = np.array([eo.matrix_world @ v.co for v in eo.data.vertices]).mean(0)
        mine = [v for v in nbr if np.sign(co[v][0]) == np.sign(c[0])]
        if len(mine) < 8:
            continue
        start = mine[0]
        loop, prev, cur = [start], None, start
        while True:
            nx = [b for b in nbr[cur] if b != prev and b in mine]
            if not nx or nx[0] == start:
                break
            prev, cur = cur, nx[0]
            loop.append(cur)
            if len(loop) > len(mine) + 1:
                break
        P = co[loop]
        n = len(P)
        inner = int(np.argmin(np.abs(P[:, 0])))
        outer = int(np.argmax(np.abs(P[:, 0])))
        a = [(inner + k) % n for k in range((outer - inner) % n + 1)]
        b = [(inner - k) % n for k in range((inner - outer) % n + 1)]
        pa, pb = P[a], P[b]
        up, lo = (pa, pb) if pa[:, 2].mean() > pb[:, 2].mean() else (pb, pa)
        out[name] = {'upper': up, 'lower': lo, 'centre': c, 'loop_closed': len(loop) == len(mine)}
    return out


def _resample(line, n):
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, line[:, k]) for k in range(3)], 1), s[-1]


def make_lashes(head, n_upper=120, n_lower=50, len_upper=0.0095, len_lower=0.0058, points=8, seed=3,
                melanin=0.95, name='Lashes'):
    """Strand lashes along the lid margins: roots a little in front of the margin, pointing forward and curling
    up (upper) or down (lower), longest in the middle third of the lid."""
    rng = np.random.default_rng(seed)
    curves = []
    for eye, m in lid_margins(head).items():
        c = m['centre']
        for lid, n, L0, sgn in (('upper', n_upper, len_upper, 1.0), ('lower', n_lower, len_lower, -1.0)):
            line, _ = _resample(m[lid], 200)
            s = np.sort(rng.uniform(0.04, 0.96, n))
            idx = (s * (len(line) - 1)).astype(int)
            for si, i in zip(s, idx):
                root = line[i]
                outward = root - c
                outward[1] = 0
                outward /= np.linalg.norm(outward) + 1e-9
                root = root + np.array([0, -0.0003, 0]) + outward * 0.0002
                prof = 0.45 + 0.55 * math.sin(math.pi * si)
                L = L0 * prof * rng.uniform(0.85, 1.1)
                d0 = np.array([0, -1.0, 0]) * 0.75 + np.array([0, 0, sgn]) * 0.35 + outward * 0.15
                d0 /= np.linalg.norm(d0)
                curl = sgn * rng.uniform(1.6, 2.4)                       # radians of bend over the length
                pts, p, d = [root], root.copy(), d0.copy()
                axis = np.cross(d0, np.array([0, 0, 1.0]))
                axis /= np.linalg.norm(axis) + 1e-9
                for k in range(1, points):
                    ang = curl / (points - 1)
                    # rotate d about the lateral axis (Rodrigues)
                    d = (d * math.cos(ang) + np.cross(axis, d) * math.sin(ang) * -1
                         + axis * (axis @ d) * (1 - math.cos(ang)))
                    p = p + d * L / (points - 1)
                    pts.append(p.copy())
                curves.append(np.array(pts))
    if not curves:
        raise RuntimeError('no lid margins found; nothing to grow lashes on')
    cv = bpy.data.hair_curves.new(name)
    cv.add_curves([points] * len(curves))
    cv.position_data.foreach_set('vector', np.concatenate(curves).astype(np.float32).ravel())
    r = np.linspace(0.00006, 0.000015, points, dtype=np.float32)
    rad = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
    rad.data.foreach_set('value', np.tile(r, len(curves)))
    obj = bpy.data.objects.new(name, cv)
    bpy.context.scene.collection.objects.link(obj)
    hair_material(obj, melanin=melanin, redness=0.2, roughness=0.3, name='Lash_mat')
    return obj
