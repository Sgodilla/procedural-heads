"""Strand scalp hair on a MetaHuman head: H1's DiffLocks fit and H1c's coils, adapted. chargen mh_hair, 2026-11-10.
Runs inside Blender 5.2 (BVH queries); the geometry is h1/hairfit.py and h1c/coilgen.py, unchanged.

What differs from H1 (h1/groom.py works on the ICT head by vertex ranges and 68 landmark ids):
  head frame     mh_topology.Topology.frame(): the same dict hairfit works in, from UV-defined landmarks
  scalp          mh_topology.Topology.scalp(): one region and hairline for every MetaHuman, with parameters
  alignment      the same ICP (difflocks_import.fit_alignment) of the SMPL-X scalp template, onto the outer skin
                 above the chin; cold start, cached per character
  hairline       H1 lifts the style's own front hairline to a height in facial thirds. Here the style's whole root
                 boundary (front, temples, sideburns, nape) is remapped onto the topology's hairline: the same
                 elevation remap about the scalp sphere (hairfit.hairline_warp's maths), with the target curve
                 measured on the scalp region exactly as the style's curve is measured on its roots; roots then snap
                 to the scalp triangles only, so no root can land on an ear or the forehead
  contact body   the MetaHuman bust: the head mesh below the chin (neck, shoulders and chest stump) as the star
                 profile of hairfit.relax_contact (rev. 5c contact relax, the look's default)
  expressions    strands translate with their root's skin point (hairfit.pose_strands' rule), bound to scalp triangles
H1 rev. 5e rules are enforced by check_rev5e(): extension only for straight (class 1) styles, no length_scale > 1 for
any other class, never a style of an adjacent type (the style's class must be the requested class).

Tool calls (every argument JSON; every call returns a JSON-able record):
  ctx = HeadContext(head_mesh_object)                      # neutral head: topology, frame, BVHs
  sc  = scalp_region(ctx, {'front_mm': 0, ...})            # step 3
  al  = align(ctx, body_dir, cache_json)                   # 'fit': once per character
  g   = groom_difflocks(ctx, params, store, al, sc)        # 'groom': neutral strands, look, head push, drape
  g   = groom_coil(ctx, params, sc)                        # H1c coils on the same scalp
  objs, rec = write(ctx, g, scene)                         # curves + H1 material
  tint = scalp_tint(ctx, g, sc, params)                    # per-vertex weights for mh_scalp.apply
  pose(ctx, g, objs, V_posed)                              # a new expression
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(ROOT, 'h1'), os.path.join(ROOT, 'h1c'), os.path.join(ROOT, 'harness'), os.path.join(ROOT, 'hair')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import hairfit as hf  # noqa: E402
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
import mh_topology as mt  # noqa: E402

LOOK_JSON = os.path.join(ROOT, 'h1', 'look_h1.json')
PLAN_JSON = os.path.join(ROOT, 'out', 'h1', 'hair_plan.json')
OBJ, OBJ_FLY, OBJ_BABY, OBJ_PART = 'MHHair_scalp', 'MHHair_fly', 'MHHair_baby', 'MHHair_part'
DEFAULTS = {
    'source': {'kind': 'none'}, 'mirror': False, 'length_scale': 1.0, 'max_length_m': None, 'density': 1.0, 'seed': 0,
    'scalp': {}, 'hairline': {'mode': 'topology', 'sector_deg': 178.0, 'bins': 73, 'q': 2.0, 'k_clip': [0.3, 1.8],
                              'snap_max_mm': 12.0},
    'cut': None, 'extend': None, 'bang_trim': 'auto', 'bang_trim_m': 0.005, 'bang_trim_auto_max': 0.15,
    'edge': None, 'clump': None, 'frizz': None, 'flyaways': None, 'baby_hairs': None, 'part_fill': None,
    'thickness': {'root_radius_um': None, 'tip_ratio': 0.4, 'taper_start': 0.85, 'cut_tip': 0.9, 'density_comp': 'width'},
    'colour': {'melanin': 0.85, 'redness': 0.3},
    'collision_offset_mm': 1.0, 'relax': {'mode': 'contact'}, 'drape': True,
    'scalp_tint': {'strength': 0.5, 'radius_mm': 4, 'full': 40, 'part': 1.0, 'part_radius_mm': 10, 'part_lo': 0.4,
                   'part_hi': 0.75, 'edge_mm': 5.0},
}


def log(*a):
    print('[mh_groom]', *a, flush=True)


# ------------------------------------------------------------------------------------------------ look and rules
def look_params(hair_type=1, fibre_sample=None, preset='look'):
    """H1's look for one hair type (1 straight, 2 wavy, 3 curly, 4 coily) and fibre sample: the 'all' block of
    h1/look_h1.json with its by_type and by_fibre_sample overrides (h1/render_h1.apply_look's rule; a fibre sample
    sets the root radius, see h1c/groom_coil.ROOT_RADIUS_UM)."""
    with open(LOOK_JSON) as f:
        L = json.load(f)['presets'][preset]

    def strip(d):
        return {k: (strip(v) if isinstance(v, dict) else v) for k, v in d.items() if not k.startswith('_')}

    out = strip(L.get('all', {}))
    for blk in (L.get('by_type', {}).get(f'type{int(hair_type)}', {}), L.get('by_fibre_sample', {}).get(str(fibre_sample), {})):
        for k, v in strip(blk).items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = dict(out[k], **v)
            else:
                out[k] = v
    return out


def merge(params, base=None):
    p = json.loads(json.dumps(base if base is not None else DEFAULTS))
    for k, v in (params or {}).items():
        if isinstance(v, dict) and isinstance(p.get(k), dict):
            p[k].update(json.loads(json.dumps(v)))
        else:
            p[k] = json.loads(json.dumps(v))
    return p


def style_info(style, plan_json=PLAN_JSON):
    """Class, type, median length and stored resolution of a packed DiffLocks style, from H1's style plan (None when
    the plan file is not there, e.g. on a box that only got the pack)."""
    if not os.path.exists(plan_json):
        return None
    with open(plan_json) as f:
        plans = json.load(f)['plans']
    for v in plans.values():
        if ((v.get('plan') or {}).get('source') or {}).get('style') == style:
            return {'style': style, 'class': str(v.get('style_class')), 'type': int(v.get('style_type')),
                    'len_p50_mm': v.get('style_len_p50_mm'), 'res': v.get('style_res'),
                    'stretch25_p50': v.get('style_stretch25_p50')}
    return None


def check_rev5e(params):
    """H1 rev. 5e (h1/README_plan.md 12j). Returns the list of violations (empty = allowed).
      * a style is extended (params['extend']) only when it is straight (class 1);
      * a non-straight style is never lengthened (length_scale <= 1): scale_length continues tips straight;
      * never an adjacent type: when the request names a type, the style's own type must be that type."""
    src = params.get('source') or {}
    if src.get('kind') != 'difflocks':
        return []
    cls = str(src.get('class', ''))
    bad = []
    if not cls:
        bad.append("source.class is not given (the style's H0 class: '1', '2a', '2b', '2c', '3' or '4')")
        return bad
    straight = cls == '1'
    if params.get('extend') and not straight:
        bad.append(f'extend on a class {cls} style: only straight (class 1) styles are extended')
    if float(params.get('length_scale', 1.0)) > 1.0 + 1e-9 and not straight:
        bad.append(f"length_scale {params.get('length_scale')} > 1 on a class {cls} style: non-straight styles are "
                   'used at their own length')
    req = src.get('requested_type')
    if req is not None and str(req) != cls[0]:
        bad.append(f'requested type {req} but the style is class {cls}: never an adjacent type')
    return bad


# ------------------------------------------------------------------------------------------------ head context
class HeadContext:
    """The NEUTRAL head: evaluated vertices, shared topology, hairfit frame, BVH trees. Build it before any pose."""

    def __init__(self, head_obj=None, V=None, topo=None):
        t0 = time.time()
        self.obj = head_obj
        self.topo = topo or mt.Topology.from_object(head_obj)
        if V is None:
            V, _ = dl.head_mesh(head_obj)
        self.V0 = np.asarray(V, np.float64)
        self.fr = self.topo.frame(self.V0)
        self.T = self.topo.T
        self._tree = {}
        zc = float(self.fr['chin'][2])
        self.upper = self.T[(self.V0[self.T][:, :, 2] > zc - 0.02).any(1)]       # head without the bust
        self.vouter_upper = self.topo.outer & (self.V0[:, 2] > zc - 0.03)
        self.seconds = round(time.time() - t0, 2)

    def tree(self, key, V=None, T=None):
        """Cached BVH of the neutral outer skin ('outer') or of given triangles under a key."""
        if key not in self._tree:
            self._tree[key] = dl.bvh_tree(self.V0 if V is None else V, self.T if T is None else T)
        return self._tree[key]

    def record(self):
        f = self.fr
        return {'verts': int(len(self.V0)), 'metahuman_topology': bool(self.topo.is_metahuman_head()),
                'frame': {k: ([round(float(x), 5) for x in v] if hasattr(v, '__len__') else round(float(v), 5))
                          for k, v in f.items()},
                'hairline_thirds_of_topology': round(float((f['trichion'][2] - f['brow'][2]) / f['third']), 3),
                'seconds': self.seconds}


def scalp_region(ctx, params=None):
    """Step 3: the scalp region and hairline of this head (mh_topology.Topology.scalp) plus what the groom needs:
    the scalp triangles, a BVH of them, area samples and the signed edge distance per vertex."""
    t0 = time.time()
    sc = ctx.topo.scalp(ctx.V0, params)
    sc['T'] = ctx.T[sc['tris']]
    sc['samples'], sc['sample_normals'], _, _ = mt.sample_triangles(ctx.V0, sc['T'], 60000, 7)
    sc['edge_dist'] = ctx.topo.edge_distance(sc['verts'], ctx.V0, max_m=0.04)
    m = hf.measure_hairline(sc['samples'], ctx.fr)
    sc['record'] = {'params': sc['params'], 'faces': int(sc['faces'].sum()), 'vertices': int(sc['verts'].sum()),
                    'area_cm2': sc['area_cm2'], 'hairline_thirds_mid': m.get('thirds_mid'),
                    'temple_thirds_L': m.get('temple_thirds_L'), 'temple_thirds_R': m.get('temple_thirds_R'),
                    'seconds': round(time.time() - t0, 2)}
    return sc


# ------------------------------------------------------------------------------------------------ alignment
def align(ctx, body_dir, cache=None, iters=80):
    """ICP of the DiffLocks scalp template (SMPL-X) onto this head's outer skin above the chin: one similarity
    transform per character, shared by every style. cache = a JSON path: read when it holds this character's fit
    (same vertex hash), else written."""
    import hashlib
    key = hashlib.sha1(np.round(ctx.V0, 5).tobytes()).hexdigest()[:16]
    if cache and os.path.exists(cache):
        with open(cache) as f:
            al = json.load(f)
        if al.get('vertex_hash') == key:
            al['cached'] = True
            return al
    scalp = dl.read_ply(os.path.join(body_dir, 'scalp.ply'))['verts']
    al = dl.fit_alignment(scalp, ctx.V0, ctx.upper, rotation=True, iters=iters)
    al['vertex_hash'] = key
    al['cached'] = False
    al['target'] = 'MetaHuman outer skin above chin - 2 cm'
    if cache:
        os.makedirs(os.path.dirname(cache) or '.', exist_ok=True)
        with open(cache, 'w') as f:
            json.dump(al, f, indent=1)
    return al


# ------------------------------------------------------------------------------------------------ geometry steps
def warp_to_scalp(P, fr, target_roots, sector_deg=178.0, bins=73, q=2.0, k_clip=(0.3, 1.8), seed=0, keep_density=True,
                  field=None, z_low=None, clear_m=(0.012, 0.035), rigid=False):
    """Move the style's scalp onto the topology's scalp. Roots: an elevation remap about the scalp sphere that takes
    the style's root boundary (the q-th percentile elevation per azimuth bin, hairfit.measure_hairline) onto the
    target's boundary, measured the same way on `target_roots` (area samples of the scalp region): phi' = top -
    (top - phi) k(theta), k = (top - target) / (top - current). That is hairfit.hairline_warp's remap with a
    per-azimuth target all round the head instead of a front lift.
    Strands: hairfit turns each strand rigidly about the scalp centre with its root. That is right for hair lying on
    the scalp and for its small front lift; here the side roots move by up to 30 deg of elevation, and a HANGING
    strand turned by that much swings out like a wing (first box render). So every SEGMENT is turned by
    a share w of its strand's root rotation and the strand is rebuilt from the new root (lengths exact):
      w = 1  while the strand lies on the upper head (within clear_m[0] of the head's radial height map, above z_low)
      w -> 0 once it has left the scalp (clearance beyond clear_m[1]) or dropped below z_low (the ear level);
             w never rises again along a strand, so the hanging part keeps its own direction and shape.
    rigid=True is hairfit's per-strand turn (w = 1 everywhere). The part of the scalp the remap compresses is thinned
    back to its old root density. Returns (P', keep mask, record)."""
    P = np.asarray(P, np.float64)
    c = fr['centre']
    ms = hf.measure_hairline(P[:, 0], fr, q=q, n_bins=bins, sector_deg=sector_deg)
    mtg = hf.measure_hairline(np.asarray(target_roots, np.float64), fr, q=q, n_bins=bins, sector_deg=sector_deg)
    cen, cur = ms['_curve']
    _, tgt = mtg['_curve']
    rec = {'before': {k: v for k, v in ms.items() if not k.startswith('_')},
           'target': {k: v for k, v in mtg.items() if not k.startswith('_')},
           'curve_gap_deg_p50_max': [round(float(np.degrees(np.median(np.abs(tgt - cur)))), 2),
                                     round(float(np.degrees(np.abs(tgt - cur).max())), 2)],
           'mode': 'rigid per strand' if (rigid or field is None) else 'segment turn by on-scalp weight'}
    th, ph, r = hf.chart(P[:, 0], c)
    top = math.radians(89.0)
    cur_i = np.interp(th, cen, cur)
    tgt_i = np.interp(th, cen, tgt)
    k = np.clip((top - tgt_i) / np.maximum(top - cur_i, 1e-3), k_clip[0], k_clip[1])
    k = np.where(ph < top, k, 1.0)
    ph2 = np.minimum(top - (top - ph) * k, top)
    u = hf._unit(P[:, 0] - c)
    u2 = hf._unit(hf.from_chart(th, ph2, np.ones_like(r), c) - c)
    axis = np.cross(u, u2)
    sn = np.linalg.norm(axis, axis=1)
    ang = np.arctan2(sn, (u * u2).sum(1))
    axis = np.where(sn[:, None] > 1e-12, axis / np.maximum(sn, 1e-12)[:, None], np.array([1.0, 0, 0]))
    moved = ang > 1e-6
    Q = P.copy()
    if moved.any():
        Pm = P[moved]
        if rigid or field is None:
            Q[moved] = hf.rotate_about(Pm, c, axis[moved], ang[moved])
        else:
            S, K, _ = Pm.shape
            root2 = hf.rotate_about(Pm[:, :1], c, axis[moved], ang[moved])
            clr = field.clearance(Pm[:, :-1].reshape(-1, 3)).reshape(S, K - 1)
            w = 1.0 - hf.smoothstep(clear_m[0], clear_m[1], clr)
            if z_low is not None:
                w = w * hf.smoothstep(z_low - 0.02, z_low + 0.01, Pm[:, :-1, 2])
            w[:, 0] = 1.0                                            # the root segment leaves the skin as it did
            w = np.minimum.accumulate(w, axis=1)
            a = (w * ang[moved][:, None])[..., None]                 # (S, K-1, 1)
            kx = axis[moved][:, None, :]
            d = np.diff(Pm, axis=1)
            d2 = d * np.cos(a) + np.cross(np.broadcast_to(kx, d.shape), d) * np.sin(a) + kx * (d * kx).sum(-1, keepdims=True) * (1 - np.cos(a))
            Q[moved] = np.concatenate([root2, root2 + np.cumsum(d2, axis=1)], axis=1)
            rec['on_scalp_weight_mean'] = round(float(w.mean()), 3)
            mv = np.linalg.norm(Q[moved][:, -1] - Pm[:, -1], axis=1)
            rec['tip_move_mm_p50_p95_max'] = [round(1e3 * float(x), 1) for x in (np.median(mv), np.percentile(mv, 95), mv.max())]
    keep = np.ones(len(P), bool)
    if keep_density:
        jac = k * np.cos(ph2) / np.maximum(np.cos(ph), 1e-6)
        keep = np.random.default_rng(seed).random(len(P)) < np.clip(jac, 0.0, 1.0)
        rec['thinned_strands'] = int((~keep).sum())
        rec['spread_strands_jac_gt_1'] = int((jac > 1.02).sum())
    rec.update(strands_moved=int(moved.sum()), root_turn_deg_median=round(float(np.degrees(np.median(ang))), 3),
               root_turn_deg_p95=round(float(np.degrees(np.percentile(ang, 95))), 3),
               root_turn_deg_max=round(float(np.degrees(ang.max())), 3),
               k_clipped_share=round(float(((k <= k_clip[0] + 1e-9) | (k >= k_clip[1] - 1e-9)).mean()), 4))
    return Q, keep, rec


def push_head(P, tree, field, offset, root_offset=0.0004, near=None, zmin=None, zmax=None):
    """Head collision with two offsets (h1/groom.push2), only on points the radial height map puts near the head
    (h1c/groom_coil.exact_push's pre-filter). P float32 C-contiguous (S, K, 3), changed in place."""
    S, K, _ = P.shape
    out = {'offset_mm': round(offset * 1e3, 2)}
    near = near if near is not None else offset + 0.0015
    for name, sl, o in (('roots', slice(0, 2), root_offset), ('strand', slice(2, K), offset)):
        X = np.ascontiguousarray(P[:, sl]).reshape(-1, 3)
        cand = field.clearance(X.astype(np.float64)) < near
        if zmin is not None:
            cand &= X[:, 2] > zmin
        if zmax is not None:
            cand &= X[:, 2] < zmax
        idx = np.nonzero(cand)[0]
        if len(idx):
            Y = np.ascontiguousarray(X[idx][:, None, :])
            st = dl.push_out(Y, tree, Y.min((0, 1)) - 0.01, Y.max((0, 1)) + 0.01, offset=o, log=lambda *a: None)
            X[idx] = Y[:, 0]
            P[:, sl] = X.reshape(S, -1, 3)
        else:
            st = {'points_checked': 0, 'points_moved': 0}
        st['candidates'] = int(len(idx))
        out[name] = st
    return out


def eye_boxes(ctx, eyes, grow=1.0):
    """Boxes in front of the eyes (centre, half extents in x and z), for the fringe rules."""
    return [(np.asarray(e, np.float64), grow * np.array([0.0165, 0.0095])) for e in eyes]


def eye_cover_front(P, boxes):
    """Share of the eye boxes covered by hair in a frontal projection (h1/groom.eye_cover_front's measure)."""
    cov = []
    Y = np.asarray(P, np.float64)[:, 1:].reshape(-1, 3)
    for cen, half in boxes:
        g = 0.0005
        nx, nz = int(2 * half[0] / g), int(2 * half[1] / g)
        sel = (np.abs(Y[:, 0] - cen[0]) < half[0]) & (np.abs(Y[:, 2] - cen[2]) < half[1]) & (Y[:, 1] < cen[1] + 0.002)
        grid = np.zeros((nx, nz), bool)
        if sel.any():
            ix = ((Y[sel, 0] - cen[0] + half[0]) / g).astype(int).clip(0, nx - 1)
            iz = ((Y[sel, 2] - cen[2] + half[1]) / g).astype(int).clip(0, nz - 1)
            grid[ix, iz] = True
        cov.append(float(grid.mean()))
    return max(cov) if cov else 0.0


def eye_strands(P, boxes, grow=1.5):
    P = np.asarray(P, np.float64)
    hit = np.zeros(len(P), bool)
    for cen, half in boxes:
        Y = P[:, 1:]
        inb = (np.abs(Y[..., 0] - cen[0]) < grow * half[0]) & (np.abs(Y[..., 2] - cen[2]) < grow * half[1]) \
            & (Y[..., 1] < cen[1] + 0.002)
        hit |= inb.any(1)
    return hit


def body_profile(ctx, V=None, n=200000):
    """The MetaHuman bust as hairfit's contact body: area samples of the outer skin below the chin (neck, shoulders,
    chest stump) as a star profile about the neck axis, chin - 30 cm .. chin + 3 cm (h1/groom.our_profile)."""
    V = ctx.V0 if V is None else np.asarray(V, np.float64)
    fr = ctx.fr
    zc = float(fr['chin'][2])
    neck_t = ctx.T[(V[ctx.T][:, :, 2] < zc - 0.005).all(1)]
    pts, _, _ = dl.sample_surface(V, neck_t, n, 1)
    ax = hf.body_axis(V[ctx.topo.outer], fr)
    prof = hf.StarProfile(pts, ax, zc - 0.30, zc + 0.03, dz=0.002)
    return prof, {'axis_xy': [round(float(x), 4) for x in ax], 'triangles': int(len(neck_t)),
                  'bust_bottom_z': round(float(V[ctx.topo.outer][:, 2].min()), 4), 'chin_z': round(zc, 4),
                  'shoulder_half_width_m': round(float(np.abs(pts[:, 0] - ax[0]).max()), 4),
                  'coverage': round(prof.coverage, 3)}


# ------------------------------------------------------------------------------------------------ DiffLocks groom
def groom_difflocks(ctx, params, store, al, sc, eyes=None):
    """A packed DiffLocks style fitted to this head at the neutral expression, with H1's look steps and the drape on
    the bust. Returns a groom dict: P (S, K, 3) float64, radius per strand, cut mask, fine-hair arrays, bindings and
    the record (every step's own record and seconds)."""
    import groom as h1groom
    p = merge(params)
    bad = check_rev5e(p)
    if bad:
        raise ValueError('H1 rev. 5e: ' + '; '.join(bad))
    t_all = time.time()
    V, fr, T = ctx.V0, ctx.fr, ctx.T
    src = p['source']
    rec = {'params': p, 'kind': 'difflocks', 'steps': [], 'rev5e': 'ok'}
    seed = int(p['seed'])

    def step(name, t0, **kw):
        rec['steps'].append({'step': name, **kw, 'seconds': round(time.time() - t0, 2)})

    t0 = time.time()
    P, meta = h1groom.load_packed(store, src['style'])
    rec['style'] = {'id': src['style'], 'class': src.get('class'), 'strands_in_store': int(len(P)), 'points': int(P.shape[1]),
                    'hair_profile_radius': meta.get('hair_profile_radius')}
    if p['mirror']:
        P = P * np.array([-1.0, 1.0, 1.0])
    P = dl.apply_matrix(P, al['matrix'])
    step('load_align', t0, mirror=bool(p['mirror']), scale=al['scale'], residual_rms_mm=al['residual_mm']['rms_mm'])
    if p['density'] < 1.0:
        P = P[hf.thin(len(P), p['density'], seed)]
        rec['steps'].append({'step': 'density', 'kept': int(len(P))})
    L_ref = hf.arclen(P)[:, -1]
    if abs(float(p['length_scale']) - 1.0) > 1e-6:
        P = hf.scale_length(P, float(p['length_scale']))
        rec['steps'].append({'step': 'length_scale', 'value': float(p['length_scale'])})
    if p['max_length_m']:
        P, ncut = hf.cap_length(P, float(p['max_length_m']), seed=seed)
        rec['steps'].append({'step': 'max_length', 'value': float(p['max_length_m']), 'strands_cut': ncut})
    # hairline: the style's root boundary onto the topology's, then roots onto the scalp triangles
    t0 = time.time()
    h = p['hairline']
    tree_s = ctx.tree('scalp', T=sc['T'])
    field = cg.HeadField(V[ctx.topo.outer], fr['centre'])
    P, keep, wrec = warp_to_scalp(P, fr, sc['samples'], sector_deg=float(h['sector_deg']), bins=int(h['bins']),
                                  q=float(h['q']), k_clip=tuple(h['k_clip']), seed=seed, field=field,
                                  z_low=float(fr['ear_mid'][2]) + float(h.get('z_low_above_ear_mm', 15.0)) * 1e-3,
                                  rigid=bool(h.get('rigid', False)))
    P, L_ref = P[keep], L_ref[keep]
    P = np.ascontiguousarray(P, np.float32)
    r_pre = P[:, 0].astype(np.float64)
    wrec['snap'] = dl.snap_roots(P, tree_s, max_dist=0.05, log=lambda *a: None)
    # a root the snap had to carry far was outside the scalp region (ear, forehead, neck): dropped
    shift = np.linalg.norm(P[:, 0].astype(np.float64) - r_pre, axis=1)
    far = shift > float(h.get('snap_max_mm', 12.0)) * 1e-3
    wrec['dropped_far_from_scalp'] = int(far.sum())
    wrec['snap_shift_mm_p50_p95_max'] = [round(1e3 * float(x), 2) for x in (np.median(shift), np.percentile(shift, 95), shift.max())]
    if far.any():
        P, L_ref = np.ascontiguousarray(P[~far]), L_ref[~far]
    P = P.astype(np.float64)
    wrec['after'] = {k: v for k, v in hf.measure_hairline(P[:, 0], fr).items() if not k.startswith('_')}
    step('hairline_to_topology', t0, **wrec)
    if p.get('cut'):
        c = p['cut']
        P, lrec = hf.layered_cut(P, fr, float(c['top_m']), c.get('side_m'), c.get('nape_m'), c.get('fringe_m'),
                                 gamma=float(c.get('gamma', 1.0)), jitter=float(c.get('jitter', 0.08)), seed=seed)
        rec['steps'].append({'step': 'layered_cut', **lrec})
    if p.get('extend'):                       # straight styles only (check_rev5e above)
        t0 = time.time()
        e = p['extend']
        Hs, _, _ = dl.sample_surface(V, ctx.upper, 120000, 0)
        hprof = hf.StarProfile(Hs, np.asarray(fr['centre'][:2], np.float64), float(Hs[:, 2].min()),
                               float(fr['centre'][2]) + 0.01, dz=0.002)
        P, xrec = hf.extend_length(P, fr, float(e['top_m']), e.get('side_m'), e.get('nape_m'), fringe=e.get('fringe', 'keep'),
                                   head_prof=hprof, head_offset=float(e.get('head_offset_mm', 3)) * 1e-3,
                                   bend_m=float(e.get('bend_mm', 40)) * 1e-3, gravity=float(e.get('gravity', 1.0)),
                                   wave_amp_m=0.0, jitter=float(e.get('jitter', 0.08)), points=int(e.get('points', 64)),
                                   seed=seed + 13, wave_rule=str(e.get('wave_rule', 'v2')))
        step('extend', t0, **xrec)
    zb = float(fr['brow'][2]) + float(p.get('bang_trim_m', 0.005))
    yf = float(fr['centre'][1]) - 0.5 * float(fr['radius'])

    def zcut(X):
        face = (np.abs(X[..., 0] - fr['x_mid']) < fr['half_width']) & (X[..., 1] < yf)
        return np.where(face, zb, -1e9)
    if p.get('bang_trim') is True:
        P, ncut = hf.cut_below(P, zcut)
        rec['steps'].append({'step': 'bang_trim', 'strands_cut': ncut})
    rscale = np.ones(len(P))
    if p.get('edge'):
        e = p['edge']
        keep, rscale, erec = hf.hairline_edge(P[:, 0], fr, width=float(e.get('width_mm', 7)) * 1e-3,
                                              keep_min=float(e.get('keep_min', 0.35)), noise=float(e.get('noise', 0.3)),
                                              radius_edge=float(e.get('radius_edge', 0.55)), seed=seed + 5)
        P, L_ref, rscale = P[keep], L_ref[keep], rscale[keep]
        rec['steps'].append({'step': 'hairline_edge', **erec})
    cut_mask = (hf.arclen(P)[:, -1] < L_ref - 0.0005) | (float(p['length_scale']) < 1 - 1e-6)
    if p.get('clump'):
        t0 = time.time()
        area = hf.scalp_area(P[:, 0], fr)
        crec = {'scalp_area_cm2': round(area * 1e4, 1)}
        for lvl in ('large', 'small'):
            c = p['clump'].get(lvl)
            if not c:
                continue
            n_cl = max(1, int(round(area / (float(c['guide_mm']) * 1e-3) ** 2)))
            P, krec = hf.clump(P, n_cl, strength=float(c['strength']), shape=float(c.get('shape', 1.5)),
                               seed=seed + (11 if lvl == 'large' else 12), strength_jitter=float(c.get('jitter', 0.3)))
            crec[lvl] = {'guide_mm': float(c['guide_mm']), 'n_clumps': n_cl, **krec}
        step('clump', t0, **crec)
    if p.get('frizz'):
        t0 = time.time()
        f = p['frizz']
        P, frec = hf.frizz(P, float(f['amp_mm']) * 1e-3, float(f['wavelength_mm']) * 1e-3, share=float(f.get('share', 0.3)),
                           tip_power=float(f.get('tip_power', 1.0)), seed=seed + 13, points=f.get('points'),
                           ppw=float(f.get('ppw', 8)), max_points=int(f.get('max_points', 160)))
        step('frizz', t0, **frec)
    # head collision at the neutral (exact BVH on the candidates the height map finds)
    t0 = time.time()
    tree = ctx.tree('outer')
    P = np.ascontiguousarray(P, np.float32)
    prec = push_head(P, tree, field, float(p.get('collision_offset_mm', 1.0)) * 1e-3,
                     zmin=float(fr['chin'][2]) - 0.02)
    step('head_push', t0, **prec)
    boxes = eye_boxes(ctx, eyes) if eyes is not None else []
    if p.get('bang_trim') == 'auto' and boxes:
        ec0 = eye_cover_front(P, boxes)
        brec = {'step': 'bang_trim_auto', 'eye_cover_before': round(ec0, 4), 'limit': float(p['bang_trim_auto_max']),
                'applied': False}
        sel = eye_strands(P, boxes) if ec0 > brec['limit'] else None
        if sel is not None and sel.any():
            P = P.astype(np.float64)
            L_b = hf.arclen(P)[:, -1]
            Pc, ncut = hf.cut_below(P[sel], zcut)
            P[sel] = Pc
            cut_mask = cut_mask | (hf.arclen(P)[:, -1] < L_b - 0.0005)
            P = np.ascontiguousarray(P, np.float32)
            brec.update(applied=True, strands_crossing_eyes=int(sel.sum()), strands_cut=ncut,
                        eye_cover_after=round(eye_cover_front(P, boxes), 4))
        rec['steps'].append(brec)
    P = P.astype(np.float64)
    # thickness
    th = dict(DEFAULTS['thickness'], **(p.get('thickness') or {}))
    meta_r = meta.get('hair_profile_radius')
    r0 = float(meta_r) if isinstance(meta_r, (int, float)) and 1e-6 < meta_r < 1e-3 else 7.9e-05
    if th.get('root_radius_um'):
        r0 = float(th['root_radius_um']) * 1e-6
    f = max(float(p['density']), 0.05)
    dc = th.get('density_comp', 'width')
    comp = min(2.0, 1.0 / f) if dc in ('width', True) else (min(2.0, math.sqrt(1.0 / f)) if dc == 'area' else 1.0)
    radius = r0 * comp
    rec['thickness'] = {'root_radius_um': round(radius * 1e6, 2), 'density_comp': round(comp, 3)}
    g = {'kind': 'difflocks', 'params': p, 'P0': P, 'radius': radius, 'rscale': rscale, 'cut': cut_mask, 'record': rec,
         'B': None, 'Q': None, 'F': None}
    # fine hairs at the neutral
    if p.get('part_fill'):
        t0 = time.time()
        g['Q'], qrec = part_fill(ctx, sc, P, p['part_fill'], seed)
        step('part_fill', t0, **qrec)
    if p.get('baby_hairs'):
        t0 = time.time()
        g['B'], brec = baby_hairs(ctx, sc, P, p['baby_hairs'], seed)
        step('baby_hairs', t0, **brec)
    # drape on the bust: contact relax (H1 rev. 5c), then the exact push for the lower head
    if p.get('drape', True):
        t0 = time.time()
        prof, prrec = body_profile(ctx)
        zc = float(fr['chin'][2])
        L0 = np.linalg.norm(np.diff(P, axis=1), axis=2)
        rx = p.get('relax') or {}
        kw = {k: v for k, v in rx.items() if k in ('offset_mm', 'gap_max_mm', 'iters', 'settle', 'max_drop_mm', 'bend',
                                                   'turn_max_deg', 'guard_rounds', 'pbd_rounds', 'sweeps', 'pin')}
        for k in ('offset_mm', 'gap_max_mm', 'max_drop_mm'):
            if k in kw:
                kw[k.replace('_mm', '')] = float(kw.pop(k)) * 1e-3
        if rx.get('mode', 'contact') == 'contact':
            P, lrec = hf.relax_contact(P, L0, prof, z_body=zc + 0.005 + float(rx.get('z_body_add_mm', 0.0)) * 1e-3, **kw)
        else:
            P, lrec = hf.relax(P, L0, prof, z_body=zc + 0.005, rounds=3)
        fl, _ = hf.qa_floating(P[::max(1, len(P) // 4000)], prof, zc + 0.005)
        dep = prof.inside_depth(P[::max(1, len(P) // 4000)][:, 2:])[0]
        step('drape_on_bust', t0, body=prrec, relax=lrec, qa={'floating_share': round(float(fl), 4),
                                                             'inside_body_share': round(float((dep > 0.001).mean()), 5)})
        t0 = time.time()
        P = np.ascontiguousarray(P, np.float32)
        prec = push_head(P, tree, field, float(p.get('collision_offset_mm', 1.0)) * 1e-3, zmin=zc - 0.02,
                         zmax=float(fr['ear_mid'][2]) + 0.03)
        step('head_push_lower', t0, **prec)
        P = P.astype(np.float64)
        g['P0'] = P
    if p.get('flyaways'):
        t0 = time.time()
        fy = p['flyaways']
        F, frec = hf.flyaways(P, float(fy['share']), seed=seed + 19, lift=float(fy.get('lift_mm', 12)) * 1e-3,
                              start=tuple(fy.get('start', (0.35, 0.8))), K_out=32, centre=fr['centre'])
        if len(F):
            F, ncut = hf.cut_below(F, lambda X: np.full(X.shape[:-1], float(fr['chin'][2]) + 0.01))
            if fy.get('frizz'):
                fz = fy['frizz']
                F, _ = hf.frizz(F, float(fz['amp_mm']) * 1e-3, float(fz['wavelength_mm']) * 1e-3, share=1.0,
                                tip_power=float(fz.get('tip_power', 1.0)), seed=seed + 23, points=fz.get('points'),
                                ppw=float(fz.get('ppw', 8)), max_points=int(fz.get('max_points', 96)))
            g['F'] = F
        step('flyaways', t0, **frec)
    # binding to the scalp triangles (translation with the root's skin point)
    t0 = time.time()
    g['bind'] = mt.bind_strands(g['P0'][:, :1], V, sc['T'])
    for key in ('B', 'Q', 'F'):
        if g[key] is not None and len(g[key]):
            g['bind_' + key] = mt.bind_strands(g[key][:, :1], V, sc['T'])
    step('bind', t0)
    Lf = hf.arclen(g['P0'])[:, -1]
    rec['strands'], rec['points_per_strand'] = int(g['P0'].shape[0]), int(g['P0'].shape[1])
    rec['points'] = int(g['P0'].shape[0] * g['P0'].shape[1])
    rec['length_mm_p10_50_90'] = [round(1e3 * float(x), 1) for x in np.percentile(Lf, [10, 50, 90])]
    rec['lowest_point_rel_chin_mm'] = round(1e3 * float(g['P0'][..., 2].min() - fr['chin'][2]), 1)
    rec['cut_share'] = round(float(cut_mask.mean()), 4)
    rec['seconds'] = round(time.time() - t_all, 2)
    return g


def part_fill(ctx, sc, P0, q, seed):
    """h1/groom.part_fill_neutral on the topology's scalp: short fine hairs where the scalp shows between roots."""
    from mathutils.kdtree import KDTree
    rng = np.random.default_rng([seed, 77])
    V, fr = ctx.V0, ctx.fr
    inner = sc['T'][(sc['edge_dist'][sc['T']] > 0.010).all(1)]            # more than 10 mm behind the hairline
    if not len(inner):
        return None, {'n': 0, 'reason': 'no scalp triangles'}
    X, Nn, _ = dl.sample_surface(V, dl.orient_outward(V, inner), 40000, seed % (2 ** 31))
    kd = KDTree(len(P0))
    for i, r in enumerate(P0[:, 0].tolist()):
        kd.insert(r, i)
    kd.balance()
    gap = float(q.get('gap_mm', 1.5)) * 1e-3
    d = np.array([kd.find(x)[2] for x in X.tolist()])
    cand = np.where(d > gap)[0]
    n = min(int(q.get('n', 600)), len(cand))
    rec = {'scalp_samples': int(len(X)), 'gap_mm': gap * 1e3, 'gap_share': round(float(len(cand) / len(X)), 4), 'n': n}
    if n == 0:
        return None, rec
    pick = rng.choice(cand, n, replace=False)
    K2 = min(2, P0.shape[1] - 1)
    seg0 = hf._unit(P0[:, K2] - P0[:, 0])
    dirs = np.asarray([seg0[[i for _, i, _ in kd.find_n(x, 8)]].mean(0) for x in X[pick].tolist()])
    nn = Nn[pick]
    nn = np.where(((X[pick] - fr['centre']) * nn).sum(1, keepdims=True) < 0, -nn, nn)
    tang = hf._unit(dirs - (dirs * nn).sum(1, keepdims=True) * nn)
    a = math.radians(15.0)
    gdir = hf._unit(math.cos(a) * tang + math.sin(a) * nn)
    lmm = q.get('length_mm', [3, 10])
    Ls = rng.uniform(lmm[0], lmm[1], n) * 1e-3
    t = np.linspace(0, 1, 8)[None, :, None]
    Qp = X[pick][:, None, :] + Ls[:, None, None] * (t * gdir[:, None, :] + 0.15 * t ** 2 * np.array([0, 0, -1.0]))
    Qp = np.ascontiguousarray(Qp, np.float32)
    tree = ctx.tree('outer')
    rec['snap'] = dl.snap_roots(Qp, tree, offset=0.0003, log=lambda *a: None)
    rec['push'] = dl.push_out(Qp, tree, Qp.min((0, 1)) - 0.01, Qp.max((0, 1)) + 0.01, offset=0.0002, log=lambda *a: None)
    return Qp.astype(np.float64), rec


def baby_hairs(ctx, sc, P0, b, seed, coil=None):
    """h1/groom.baby_hairs_neutral: short fine hairs in a band under the groom's measured front hairline, snapped to
    the skin and pushed out of the head. coil = {'radius_mm', 'pitch_mm'} winds them (H1c's edge hairs)."""
    V, fr = ctx.V0, ctx.fr
    m = hf.measure_hairline(P0[:, 0], fr)
    lmm = b.get('length_mm', [4, 15])
    cen, curve = m['_curve']
    up = float(b.get('above_mm', 0.0)) * 1e-3 / float(fr['radius'])
    B, brec = hf.baby_hairs(fr, (cen, curve + up), V, int(b['n']), length=(lmm[0] * 1e-3, lmm[1] * 1e-3),
                            band=float(b.get('band_mm', 4)) * 1e-3, curl=float(b.get('curl', 0.6)),
                            sector_deg=float(b.get('sector_deg', 70)), seed=seed + 17, K_out=12 if coil else 16)
    if coil:
        B = cg.coil_short(B, float(coil.get('radius_mm', 0.25)) * 1e-3, float(coil.get('pitch_mm', 0.6)) * 1e-3,
                          np.random.default_rng([seed, 23]), ppt=10, ramp=0.001)
        B = hf.resample_arclen_fast(B, np.linspace(0, 1, 48)[None, :] * hf.arclen(B)[:, -1:])
    else:
        B = hf.resample_arclen_fast(B, np.linspace(0, 1, 32)[None, :] * hf.arclen(B)[:, -1:])
    B = np.ascontiguousarray(B, np.float32)
    tree = ctx.tree('outer')
    brec['snap'] = dl.snap_roots(B, tree, offset=0.0003, log=lambda *a: None)
    brec['push'] = dl.push_out(B, tree, B.min((0, 1)) - 0.01, B.max((0, 1)) + 0.01, offset=0.0002, log=lambda *a: None)
    return B.astype(np.float64), brec


# ------------------------------------------------------------------------------------------------ coil groom
COIL_DEFAULTS = {'type': '4c', 'style': 'twa', 'max_points_total': 16e6, 'points_margin': 1.15, 'min_points': 16,
                 'variable_points': True}


def groom_coil(ctx, params, sc):
    """H1c's procedural coils (h1c/coilgen.py, unchanged) on the topology's scalp: follicular-unit roots on the scalp
    triangles, soft hairline edge, coilgen.generate against the head's radial height map, exact BVH push, coily edge
    hairs. params = this module's params plus 'coil': coilgen's arguments (type '3c' | '4a' | '4b' | '4c', style 'twa'
    | 'afro_medium' | 'afro_large' | 'puff', length_mm, density_cm2, decimate, ...)."""
    import groom_coil as gc
    p = merge(params)
    t_all = time.time()
    V, fr = ctx.V0, ctx.fr
    seed = int(p['seed'])
    coil = dict(COIL_DEFAULTS, **(p.get('coil') or {}))
    coil.setdefault('seed', seed)
    cp = cg.resolve(coil)
    rec = {'params': p, 'kind': 'coil', 'steps': []}

    def step(name, t0, **kw):
        rec['steps'].append({'step': name, **kw, 'seconds': round(time.time() - t0, 2)})

    t0 = time.time()
    Ts = dl.orient_outward(V, sc['T'])
    roots, nrm, fid, area = cg.sample_scalp(V, Ts, float(cp['density_cm2']), cp['fu'], float(cp['fu_spread_mm']) * 1e-3,
                                            seed=seed)
    flip = ((roots - fr['centre']) * nrm).sum(1) < 0
    nrm[flip] *= -1
    step('roots', t0, scalp_area_cm2=round(area * 1e4, 1), roots_sampled=int(len(roots)), normals_flipped=int(flip.sum()))
    rscale = np.ones(len(roots))
    if p.get('edge'):
        e = p['edge']
        keep, rscale, erec = hf.hairline_edge(roots, fr, width=float(e.get('width_mm', 7)) * 1e-3,
                                              keep_min=float(e.get('keep_min', 0.35)), noise=float(e.get('noise', 0.3)),
                                              radius_edge=float(e.get('radius_edge', 0.55)), seed=seed + 5)
        roots, nrm, rscale = roots[keep], nrm[keep], rscale[keep]
        rec['steps'].append({'step': 'hairline_edge', **erec})
    t0 = time.time()
    field = cg.HeadField(V[ctx.vouter_upper], fr['centre'])
    P, info, grec = cg.generate(roots, nrm, fr, field, cp, log=lambda *a: None)
    rscale = rscale[info['keep']]
    counts = np.clip(np.ceil(np.asarray(info.get('need', np.full(P.shape[0], P.shape[1])), np.float64)
                             * float(cp.get('points_margin', 1.15))), int(cp.get('min_points', 16)), P.shape[1]).astype(np.int32)
    if not cp.get('variable_points', True):
        counts[:] = P.shape[1]
    cap = float(cp.get('max_points_total', 16e6))
    auto_f = 1.0
    if float(counts.sum()) > cap:
        auto_f = cap / float(counts.sum())
        ks = np.sort(np.random.default_rng([seed, 97]).choice(P.shape[0], int(auto_f * P.shape[0]), replace=False))
        P, rscale, counts = np.ascontiguousarray(P[ks]), rscale[ks], counts[ks]
        info = dict(info, cut=info['cut'][ks])
        rec['steps'].append({'step': 'gpu_cap', 'max_points_total': cap, 'kept_share': round(auto_f, 4),
                             'strands_kept': int(len(ks)), 'radius_comp': round(math.sqrt(1 / auto_f), 4)})
    step('coilgen', t0, **{k: v for k, v in grec.items() if k != 'coil'})
    rec['coil'] = grec['coil']
    t0 = time.time()
    tree = ctx.tree('outer')
    step('head_push', t0, **gc.exact_push(P, tree, field))
    rec['steps'].append({'step': 'sanitize', **gc.sanitize(P)})
    B = None
    e = cp.get('edges') or {}
    if e and int(e.get('n', 0)) > 0:
        t0 = time.time()
        B, brec = baby_hairs(ctx, sc, P[:, :1].astype(np.float64), {'n': int(e.get('n', 300)), 'length_mm': e.get('length_mm', [2.0, 7.0]),
                                                           'band_mm': e.get('band_mm', 4.0), 'curl': 0.15,
                                                           'sector_deg': e.get('sector_deg', 75), 'above_mm': e.get('above_mm', 3.0)},
                             seed, coil={'radius_mm': e.get('radius_mm', 0.25), 'pitch_mm': e.get('pitch_mm', 0.6)})
        step('edge_hairs', t0, **brec)
    th = dict(DEFAULTS['thickness'], **(p.get('thickness') or {}))
    r0 = float(th.get('root_radius_um') or 37.0) * 1e-6
    f = float(cp['decimate'])
    dc = th.get('density_comp', 'width')
    comp = min(2.0, 1.0 / f) if dc in ('width', True) else (min(2.0, math.sqrt(1.0 / f)) if dc == 'area' else 1.0)
    radius = r0 * comp * math.sqrt(1.0 / auto_f)
    rec['thickness'] = {'root_radius_um': round(radius * 1e6, 2), 'density_comp': round(comp, 3)}
    if cp.get('shading'):                      # coil-type shading over the look (matte type-4 fibres), as H1c
        p['colour'] = dict(p['colour'], **cp['shading'])
        rec['shading'] = dict(cp['shading'])
    g = {'kind': 'coil', 'params': p, 'P0': P, 'radius': radius, 'rscale': rscale, 'cut': np.asarray(info['cut'], bool),
         'counts': counts, 'record': rec, 'B': B, 'Q': None, 'F': None, 'coil': cp,
         'baby': {'radius_um': float(e.get('radius_um', 15)), 'conc_mul': float(e.get('conc_mul', 0.55))}}
    t0 = time.time()
    g['bind'] = mt.bind_strands(P[:, :1].astype(np.float64), V, sc['T'])
    if B is not None:
        g['bind_B'] = mt.bind_strands(B[:, :1], V, sc['T'])
    step('bind', t0)
    rec['strands'], rec['points_per_strand'] = int(P.shape[0]), int(P.shape[1])
    rec['points'] = int(counts.sum())
    rec['points_per_strand_written_p50'] = int(np.median(counts))
    rec['seconds'] = round(time.time() - t_all, 2)
    return g


# ------------------------------------------------------------------------------------------------ Blender objects
def write(ctx, g, scene=None, look_colour=None):
    """The groom's curves objects with H1's material and per-strand pigment. Returns ({name: object}, record)."""
    import groom as h1groom
    import groom_coil as gc
    import mh_strands as ms
    t0 = time.time()
    p = g['params']
    colour = dict(look_colour or {}, **p['colour'])
    th = dict(DEFAULTS['thickness'], **(p.get('thickness') or {}))
    seed = int(p['seed'])
    P = g['P0']
    rad = h1groom.strand_radius(P, g['radius'] * g['rscale'], g['cut'], th)
    objs, rec = {}, {}
    pig = h1groom.strand_pigment(len(P), colour, seed)
    counts = g.get('counts')
    if counts is not None and int(counts.min()) < P.shape[1]:
        Pf = gc.subsample(np.ascontiguousarray(P, np.float32), counts)
        Rf = gc.subsample(np.ascontiguousarray(rad, np.float32)[..., None], counts)[:, 0]
        o = ms.make_curves(OBJ, flat=(Pf, Rf), counts=counts, c=pig['c'], scene=scene)
        rec['points'] = int(counts.sum())
        g['_flat'] = Pf                                   # the written points: a new pose only adds each strand's shift
    else:
        o = ms.make_curves(OBJ, P=P, radius=rad, c=pig['c'], scene=scene)
        rec['points'] = int(P.shape[0] * P.shape[1])
    h1groom.hair_material_h1(o, colour, OBJ + '_mat', pig['redness'])
    objs[OBJ] = o
    rec.update(strands=int(len(P)), pigment=pig['record'],
               radius_um_root_median=round(1e6 * float(np.median(g['radius'] * g['rscale'])), 2))
    fine = (('F', OBJ_FLY, float((p.get('flyaways') or {}).get('radius_scale', 1.0)) * g['radius'], 1.0, 29,
             {'tip_ratio': th['tip_ratio'], 'taper_start': th['taper_start']}),
            ('B', OBJ_BABY, float((g.get('baby') or p.get('baby_hairs') or {}).get('radius_um', 15)) * 1e-6,
             float((g.get('baby') or p.get('baby_hairs') or {}).get('conc_mul', 0.6)), 31, {'tip_ratio': 0.3, 'taper_start': 0.5}),
            ('Q', OBJ_PART, float((p.get('part_fill') or {}).get('radius_um', 25)) * 1e-6, 1.0, 37,
             {'tip_ratio': 0.4, 'taper_start': 0.6}))
    for key, name, r, cm, sd, thk in fine:
        X = g.get(key)
        if X is None or not len(X):
            ms.remove(name)
            continue
        rr = h1groom.strand_radius(X, np.full(len(X), r), np.zeros(len(X), bool), thk)
        pg = h1groom.strand_pigment(len(X), colour, seed + sd)
        o = ms.make_curves(name, P=X, radius=rr, c=np.minimum(pg['c'] * cm, h1groom.C_MAX), scene=scene)
        h1groom.hair_material_h1(o, colour, name + '_mat', pg['redness'])
        objs[name] = o
        rec[name] = int(len(X))
    rec['seconds'] = round(time.time() - t0, 2)
    return objs, rec


def pose(ctx, g, objs, V1):
    """Hair on a posed head: every strand translated by its root's skin displacement (hairfit.pose_strands' rule)."""
    import groom_coil as gc
    import mh_strands as ms
    t0 = time.time()
    V1 = np.asarray(V1, np.float64)
    out = {}
    for key, name, bkey in (('P0', OBJ, 'bind'), ('F', OBJ_FLY, 'bind_F'), ('B', OBJ_BABY, 'bind_B'), ('Q', OBJ_PART, 'bind_Q')):
        X = g.get(key)
        if X is None or name not in objs or bkey not in g:
            continue
        b = g[bkey]
        d = ((b['bary'][:, :, None] * V1[b['tris']]).sum(1) - (b['bary'][:, :, None] * ctx.V0[b['tris']]).sum(1))
        counts = g.get('counts') if key == 'P0' else None
        if counts is not None and int(counts.min()) < X.shape[1]:
            if g.get('_flat') is not None:
                Xp = g['_flat'] + np.repeat(d.astype(np.float32), counts, axis=0)
            else:
                Xp = gc.subsample(np.ascontiguousarray(np.asarray(X, np.float32) + d[:, None, :].astype(np.float32)), counts)
        else:
            Xp = np.asarray(X, np.float32) + d[:, None, :].astype(np.float32)
        ms.set_positions(objs[name], Xp)
        out[name] = round(1e3 * float(np.linalg.norm(d, axis=1).max()), 2)
    return {'root_shift_max_mm': out, 'seconds': round(time.time() - t0, 2)}


def remove_all():
    import mh_strands as ms
    for n in (OBJ, OBJ_FLY, OBJ_BABY, OBJ_PART):
        ms.remove(n)


# ------------------------------------------------------------------------------------------------ scalp tint weights
def scalp_tint_weights(ctx, sc, roots, params=None, chunk=64):
    """Per-vertex weight of the scalp tint (h1/render_h1.scalp_tint_roots' rule on this topology): root density within
    radius_mm, the part rule (vertices mostly surrounded by roots within part_radius_mm are tinted even where the
    4 mm count is low: a parting), times a ramp over the first edge_mm inside the hairline, so the tint ends UNDER the
    hair and no painted band shows at the hairline. roots (S, 3) on the neutral head; roots=None gives the region
    weight alone (the scalp painted with no hair: the step-3 'before' picture). Returns (w (nv,) float32, record)."""
    st = dict(DEFAULTS['scalp_tint'], **(params or {}))
    strength, radius, full = float(st['strength']), float(st['radius_mm']) * 1e-3, float(st['full'])
    V = ctx.V0
    ids = np.nonzero(sc['verts'])[0]
    ramp = mt_smooth(0.0, max(float(st['edge_mm']), 1e-3) * 1e-3, sc['edge_dist'][ids])
    w = np.zeros(len(V), np.float32)
    rec = {'params': st, 'scalp_vertices': int(len(ids))}
    if roots is None:
        w[ids] = (strength * ramp).astype(np.float32)
        rec['mode'] = 'region only'
        return w, rec
    R = np.asarray(roots, np.float32)
    pr = float(st['part_radius_mm']) * 1e-3
    cnt, cnt10 = np.zeros(len(ids)), np.zeros(len(ids))
    rr = (R * R).sum(1)
    for s in range(0, len(ids), chunk):
        X = V[ids[s:s + chunk]].astype(np.float32)
        d2 = (X * X).sum(1)[:, None] + rr[None, :] - 2.0 * (X @ R.T)
        cnt[s:s + chunk] = (d2 < radius * radius).sum(1)
        cnt10[s:s + chunk] = (d2 < pr * pr).sum(1)
    wv = strength * np.minimum(1.0, cnt / full)
    part = float(st['part'])
    if part > 0:
        cov = cnt >= full
        ref = float(np.median(cnt10[cov])) if cov.sum() > 50 else full * (pr / radius) ** 2
        f = cnt10 / max(ref, 1.0)
        # H1's part rule is not scaled by strength: a vertex mostly surrounded by roots is under the hair, part or not
        wp = part * np.clip((f - float(st['part_lo'])) / max(float(st['part_hi']) - float(st['part_lo']), 1e-6), 0, 1)
        rec['verts_part_raised'] = int((wp > wv + 0.01).sum())
        wv = np.maximum(wv, wp)
    w[ids] = (wv * ramp).astype(np.float32)
    rec.update(mode='root density', verts_tinted=int((w > 0.01).sum()), w_max=round(float(w.max()), 3),
               roots=int(len(R)), count_p50=float(np.median(cnt)))
    return w, rec


def mt_smooth(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0 + 1e-300), 0.0, 1.0)
    return t * t * (3 - 2 * t)
