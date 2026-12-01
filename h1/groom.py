"""H1 agent tools for scalp hair, Blender layer (chargen, 2026-11-09): groom_hair (build a strand groom on the current
head) and measure_hair (numbers that catch the visible failures). Geometry in h1/hairfit.py (numpy); DiffLocks loading,
ICP and BVH snapping from harness/difflocks_import.py (unchanged); the library-hair material from harness/hairtools.py.
Written for milestone H1 (h1/README_plan.md); not yet run on a box.

  import groom
  groom.prepare('dev700', params, STYLE_DIR, BODY_DIR)            # once per person, head at the neutral expression
  obj, rec = groom.groom_hair('dev700', params, garment=bpy.data.objects.get('__photo_garment'), image='dev700_p0')
  q = groom.measure_hair(obj, garment=..., target_thirds=0.85)

params (all JSON; every key optional except source):
  source        {'kind': 'difflocks', 'style': 'base_32_idx_93855'}           a packed DiffLocks style (h1/pack_styles.py)
                {'kind': 'twa', 'p1': {...}}                                    P1's short tight-coil cut (hair/p1_hair.py)
                {'kind': 'none'}                                                no scalp hair (bald / shaved)
  mirror        False | True        swap the part side (x -> -x about the head midline) for DiffLocks styles
  length_scale  1.0                 <= 1 trims every strand to that share of its length; up to 1.3 extends the tips
  max_length_m  None | float        blunt cut with uneven ends (cap_length, jitter 8 %)
  long_policy   'drape' | 'cap'     drape: SMPL-X shoulders -> our garment (retarget + relax); cap: cut where the strand
                                    reaches 1 cm above our shoulder top, and say so in the record
  curl          None | {'radius_mm': 0.6-1.5, 'pitch_mm': 2-4, 'clumps': 0-2000, 'clump_share': 0-1}
                                    coil overlay about the DiffLocks centre lines (types 3c-4c; hairfit.curl_overlay)
  density       1.0                 share of the style's strands kept (group density, note 2.1: type 3-4 ~0.7); radius
                                    compensation in 'thickness'
  hairline      {'target_thirds': 0.85, 'temple_thirds': 0.0, 'peak_thirds': 0.0} | None (keep the style's)
  cut           None | {'top_m', 'side_m' (0.55 top), 'nape_m' (0.4 top), 'fringe_m', 'gamma' 1, 'jitter' 0.08}
                                    layered cut: kept length varies over the scalp (crown -> sides -> nape, fringe at
                                    the front), as a barber cuts; used to make short cuts from longer styles
  extend        None | {'top_m', 'side_m' (top), 'nape_m' (top), 'fringe': 'keep', 'bend_mm': 40, 'gravity': 1.0,
                        'wave_amp_mm': 0, 'wave_len_mm': 50, 'wave_clump_mm': 15, 'jitter': 0.08, 'points': 64}
                                    long hair from a shorter style (coordinator option (a), 2026-11-09): strands shorter
                                    than their target continue from the tip along the tangent, turning to gravity over
                                    bend_mm, sliding over the scalp; a wave matched to the style's measured stretch
                                    (types 2-3); fringe roots keep their length (hairfit.extend_length); the per-image
                                    drape and relax then lay it on the neck and garment
  bang_trim     False | True        fringe strands end 5 mm (bang_trim_m) above the brow peaks (keeps hair off the eyes)
  volume        None | {'lift': 0-1, 'droop': 0.35}   centre lines lifted away from the scalp into a rounded volume
                                    (coily styles grown from DiffLocks centre lines; hairfit.volume_field), before curl
  clump         None | {'large': {'guide_mm': 10-30, 'strength': 0.3-0.6, 'shape': 1.5},
                        'small': {'guide_mm': 2-5, 'strength': 0.5-0.9, 'shape': 1.5}}
                                    two clump scales (note 2.7), large then small: tip-weighted pull toward the clump
                                    mean; clump count = scalp area / guide^2; roots stay put, lengths restored
  frizz         None | {'amp_mm', 'wavelength_mm', 'share', 'tip_power': 1.0, 'points': None}
                                    low-amplitude waviness growing toward the tips (after curl); with 'points' the
                                    strands are resampled first (>= 6 points per wavelength)
  flyaways      None | {'share' 0.05-0.2, 'lift_mm': 12, 'start': [0.35, 0.8], 'radius_scale': 1.0,
                        'frizz': {'amp_mm', 'wavelength_mm'}}
                                    stray strands leaving the surface, built per image from the posed groom, above the
                                    chin only; separate object HairH1_fly
  baby_hairs    None | {'n', 'length_mm': [4, 15], 'band_mm': 4, 'curl': 0.6, 'sector_deg': 70,
                        'radius_um': 15, 'conc_mul': 0.6}   (vellus: radius 10-20 um, length 5-30 mm, note 2.4)
                                    short fine hairs just below the front hairline and temples, built at the neutral,
                                    bound and posed like the roots; separate object HairH1_baby
  thickness     {'root_radius_um': None (style's hair_profile_radius, 79 um; the H1 look sets 35-39 um by fibre
                 sample, Leerunyakul & Suchonwanit 2020), 'tip_ratio': 0.4, 'taper_start': 0.85, 'cut_tip': 0.9, 'density_comp': 'width'}
                                    per-point radius: uncut strands taper over the last 15 % to 40 % of the root
                                    radius, cut strands (layered cut, trims, caps) keep blunt ends; with density f < 1
                                    the radius is x 1/f (capped 2 x) so N x width is kept
  edge          None | {'width_mm': 7, 'keep_min': 0.35, 'noise': 0.3, 'radius_edge': 0.55}
                                    soft irregular front hairline: sparse, finer strands in the first width_mm
                                    (hairfit.hairline_edge)
  part_fill     None | {'gap_mm': 1.5, 'n': 600, 'length_mm': [3, 10], 'radius_um': 25}
                                    short fine root hairs where the scalp shows between roots on top (parting), combed
                                    along the neighbouring strands; object HairH1_part
  collision_offset_mm 1.0           head collision offset for strand points (roots stay at the 0.4 mm snap)
  colour        {'melanin', 'redness' (the person's v6 draw), 'colour_map': 'note_v1' | 'note_v2' | 'v6', 'model': 'CHIANG',
                 'roughness' 0.28, 'radial_roughness' 0.3, 'coat' 0, 'ior' 1.55, 'offset_deg' 2, 'random_color' 0,
                 'random_roughness' 0.15, 'aspect_ratio' 0.85 (Huang only), 'conc_sigma' 0.2, 'grey_frac' 0,
                 'tip_bleach' 0 (share of concentration lost at the tips), 'tip_roughness_add' 0, 'gradient' [0.3, 1]}
                                    research note 2.2/2.7: pigment in concentration space per strand (attribute h1_c),
                                    grey = a share of white strands, root-to-tip gradient over Hair Info > Intercept
  seed          int
The record (JSON) holds the params, every step's own record, timings, strand and point counts and the person-level
alignment, so a training trajectory can replay the call. measure_hair returns the QA numbers (see its docstring).
"""
import json
import math
import os
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, 'harness'), os.path.join(ROOT, 'hair')):
    if p not in sys.path:
        sys.path.insert(0, p)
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
import hairtools  # noqa: E402

OBJ = 'HairH1'                 # name starts with 'Hair': photostyle/rf gt_hook class 'hair'; head.sync() removes it
MAT = 'HairH1_mat'
N_OUTER = 11248                # = difflocks_import.ICT_OUTER_VERTS: ICT_Head 0..11247 = face, scalp, ears, neck
DEFAULTS = {'mirror': False, 'length_scale': 1.0, 'max_length_m': None, 'long_policy': 'drape', 'curl': None,
            'density': 1.0, 'hairline': {'target_thirds': 0.85, 'temple_thirds': 0.0, 'peak_thirds': 0.0}, 'seed': 0,
            'colour': {'melanin': 0.85, 'redness': 0.3, 'colour_map': 'note_v1', 'model': 'CHIANG', 'roughness': 0.28,
                       'radial_roughness': 0.3, 'coat': 0.0, 'ior': 1.55, 'offset_deg': 2.0, 'random_color': 0.0,
                       'random_roughness': 0.15, 'aspect_ratio': 0.85, 'conc_sigma': 0.2, 'grey_frac': 0.0,
                       'tip_bleach': 0.0, 'tip_roughness_add': 0.0, 'gradient': [0.3, 1.0]},
            'volume': None, 'clump': None, 'frizz': None, 'flyaways': None, 'baby_hairs': None,
            'thickness': {'root_radius_um': None, 'tip_ratio': 0.4, 'taper_start': 0.85, 'cut_tip': 0.9,
                          'density_comp': 'width'},
            'edge': None, 'part_fill': None, 'collision_offset_mm': 1.0, 'extend': None, 'relax': None}
OBJ_FLY, OBJ_BABY, OBJ_PART = 'HairH1_fly', 'HairH1_baby', 'HairH1_part'   # fine-hair objects ('Hair' prefix)
_CACHE = {}                    # person-level: frame, alignment, SMPL-X profile, groomed neutral strands


# ------------------------------------------------------------------------------------------------ data
def load_packed(store, style):
    """A style written by h1/pack_styles.py: roots float32 (S, 3) + segment vectors float16 (S, K-1, 3), SMPL-X frame,
    metres; meta (DiffLocks metadata subset) and stats as JSON strings. allow_pickle=False (downloaded data)."""
    path = os.path.join(store, f'{style}.npz')
    with np.load(path, allow_pickle=False) as z:
        roots = z['roots'].astype(np.float64)
        seg = z['seg'].astype(np.float64)
        meta = json.loads(str(z['meta'])) if 'meta' in z.files else {}
    P = np.concatenate([roots[:, None, :], roots[:, None, :] + np.cumsum(seg, 1)], 1)
    return P, meta


def head_arrays(head=None):
    """Evaluated ICT_Head (shape keys applied) in world coordinates and its outer triangles."""
    head = head or bpy.data.objects['ICT_Head']
    V, T = dl.head_mesh(head)
    return V, T, dl.outer_tris(V, T)


def lm68():
    return np.asarray(json.load(open(hairtools.LANDMARKS))['landmarks68'])


def icp_warm(scalp_dl, V, To, M0, iters=40):
    """difflocks_import.fit_alignment's ICP (point-to-plane targets, 2.5 x median trimming, Umeyama similarity) started
    from M0 (the neutral-ICT fit in assets/difflocks_align.json) instead of a cold cap match: about 40 iterations per
    person instead of 240. Returns a fit dict like fit_alignment's."""
    t0 = time.time()
    src = np.asarray(scalp_dl, np.float64) @ dl.DL_TO_BLENDER.T
    surf = dl.Surface(V, To, 60000, 0)
    M0 = np.asarray(M0, np.float64)
    A0 = M0[:3, :3] @ dl.DL_TO_BLENDER.T                       # s R (Blender-side part)
    s = float(np.cbrt(np.linalg.det(A0)))
    R, t = A0 / s, M0[:3, 3].copy()
    prev = None
    n = 0
    for n in range(1, iters + 1):
        X = s * src @ R.T + t
        d, nn = surf.plane_distance(X)
        r = np.abs(d)
        keep = r <= max(2.5 * float(np.median(r)), 0.002)
        s, R, t = dl.similarity(src[keep], (X - d[:, None] * nn)[keep], True)
        rms = float(np.sqrt((d[keep] ** 2).mean()))
        if prev is not None and abs(prev - rms) < 1e-8:
            break
        prev = rms
    X = s * src @ R.T + t
    dd = surf.signed_distance(X)
    M = np.eye(4)
    M[:3, :3] = s * R @ dl.DL_TO_BLENDER
    M[:3, 3] = t
    return {'matrix': M.tolist(), 'scale': round(s, 5), 'iterations': n, 'residual_mm': dl.dist_stats(dd),
            'seconds': round(time.time() - t0, 2), 'warm_start': 'assets/difflocks_align.json'}


# --------------------------------------------------------------------------------------------- body proxy
def mesh_samples(obj, n=150000, seed=0, zmax=None):
    """Area samples of an object's evaluated mesh in world coordinates (optionally only triangles below zmax)."""
    dg = bpy.context.evaluated_depsgraph_get()
    eo = obj.evaluated_get(dg)
    me = eo.to_mesh()
    try:
        nv = len(me.vertices)
        co = np.empty(nv * 3, np.float32)
        me.vertices.foreach_get('co', co)
        mw = np.array(obj.matrix_world, np.float64)
        V = co.reshape(nv, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
        me.calc_loop_triangles() if hasattr(me, 'calc_loop_triangles') else None
        tv = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get('vertices', tv)
        T = tv.reshape(-1, 3).astype(np.int64)
    finally:
        eo.to_mesh_clear()
    if zmax is not None:
        T = T[(V[T][:, :, 2] < zmax).any(1)]
    if not len(T):
        return np.zeros((0, 3))
    P, _, _ = dl.sample_surface(V, T, n, seed)
    return P


def our_profile(fr, ax, garment, V, T):
    """Neck skin (head triangles below the chin) + the image's garment as one star profile, chin - 30 cm .. chin + 3 cm."""
    zc = float(fr['chin'][2])
    neck_t = T[(V[T][:, :, 2] < zc - 0.005).all(1)]
    pts = [dl.sample_surface(V, neck_t, 60000, 1)[0]] if len(neck_t) else []
    if garment is not None:
        pts.append(mesh_samples(garment, 150000, 2, zmax=zc + 0.03))
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    return hf.StarProfile(pts, ax, zc - 0.30, zc + 0.03, dz=0.002)


def smplx_profile(body_dir, M, fr, ax):
    b = dl.read_ply(os.path.join(body_dir, 'smplx_base.ply'))
    Bv = dl.apply_matrix(b['verts'], M)
    Bs, _, _ = dl.sample_surface(Bv, b['faces'], 300000, 0)
    zc = float(fr['chin'][2])
    return hf.StarProfile(Bs, ax, zc - 0.30, zc + 0.03, dz=0.002)


def shoulder_z_full(prof, ax, fr):
    """Height at which the retarget shift is fully on: the highest side-shoulder top (psi +-60..120 deg, r = 9 cm)."""
    ps = np.radians(np.r_[np.linspace(60, 120, 7), -np.linspace(60, 120, 7)])
    X = np.stack([ax[0] + 0.09 * np.sin(ps), ax[1] - 0.09 * np.cos(ps), np.full(len(ps), float(fr['chin'][2]))], 1)
    t = prof.top_at(X)
    t = t[np.isfinite(t)]
    return float(t.max()) if len(t) else float(fr['chin'][2]) - 0.06


# ----------------------------------------------------------------------------------------------- the tool
def _merge(params):
    p = json.loads(json.dumps(DEFAULTS))
    for k, v in (params or {}).items():
        if isinstance(v, dict) and isinstance(p.get(k), dict):
            p[k].update(v)
        else:
            p[k] = v
    return p


def _key(person_id, params):
    return (str(person_id), json.dumps(params, sort_keys=True))


def prepare(person_id, params, store, body_dir, log=print):
    """Person-level part of the tool, run ONCE per person with the head at its NEUTRAL expression (render_h1 calls it
    right after the neutral geometry is set, before the image loop): groom_neutral, root binding to the neutral head,
    body axis, SMPL-X source profile. Cached under (person_id, params); groom_hair refuses to run without it, so a
    groom is never built on a posed head by accident. Returns the person record."""
    p = _merge(params)
    if p['source'].get('kind') != 'difflocks':
        return {'kind': p['source'].get('kind'), 'prepared': False}
    head = bpy.data.objects['ICT_Head']
    _CACHE.clear()
    P0, radius, rec0, fr, al = groom_neutral(params, store, body_dir, log=log)
    extra = _CACHE.pop('_neutral_extra')
    V0, T0, To0 = head_arrays(head)
    cand = np.where((V0[To0][:, :, 2] > float(fr['brow'][2]) - 0.6 * fr['third']).all(1))[0]
    bind = hf.bind_roots(P0[:, 0], V0, To0, cand_tri=cand)
    ax = hf.body_axis(V0[:N_OUTER], fr)
    B, bindB, Q, bindQ = None, None, None, None
    if p.get('part_fill'):
        Q, qrec = part_fill_neutral(P0, fr, V0, To0, head, p['part_fill'], int(p['seed']))
        if len(Q):
            bindQ = hf.bind_roots(Q[:, 0], V0, To0, cand_tri=cand)
        else:
            Q = None
        rec0['steps'].append({'step': 'part_fill', **qrec})
    if p.get('baby_hairs'):
        B, brec = baby_hairs_neutral(P0, fr, V0, To0, p['baby_hairs'], int(p['seed']))
        bindB = hf.bind_roots(B[:, 0], V0, To0, cand_tri=cand)
        rec0['steps'].append({'step': 'baby_hairs', **brec})
    _CACHE.update(key=_key(person_id, params), P0=P0, radius=radius, rec0=rec0, fr=fr, al=al, V0=V0, To0=To0, bind=bind,
                  ax=ax, src=smplx_profile(body_dir, al['matrix'], fr, ax), B=B, bindB=bindB, cut=extra['cut'],
                  rscale=extra['rscale'], Q=Q, bindQ=bindQ)
    return rec0


def part_fill_neutral(P0, fr, V, To, head, q, seed):
    """Part and gap fill (research note 2.4, [I]): a seeded sample of scalp points (hairtools' swim-cap scalp at the
    measured hairline, more than 10 mm behind it) that are farther than gap_mm from every root get short fine hairs
    (length_mm, radius_um), laid along the mean first-segment direction of their 8 nearest roots at ~15 deg to the
    skin, so partings and thin spots read as hair, not bare skin. Returns (Q (n, 8, 3), record)."""
    from mathutils.kdtree import KDTree
    rng = np.random.default_rng([seed, 77])
    m = hf.measure_hairline(P0[:, 0], fr)
    front = float(m['thirds_mid']) if m.get('thirds_mid') is not None else 0.85
    sr = hairtools.scalp_region(head, front=front + 0.15)
    mask = sr['mask']
    tri = To[mask[To].all(1)] if len(mask) >= V.shape[0] else To[:0]
    if not len(tri):
        return np.zeros((0, 8, 3)), {'n': 0, 'reason': 'no scalp triangles'}
    X, Nn, _ = dl.sample_surface(V, tri, 40000, seed % (2 ** 31))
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
        return np.zeros((0, 8, 3)), rec
    pick = rng.choice(cand, n, replace=False)
    seg0 = hf._unit(P0[:, 2] - P0[:, 0])
    dirs = []
    for x in X[pick].tolist():
        ids = [i for _, i, _ in kd.find_n(x, 8)]
        dirs.append(seg0[ids].mean(0))
    dirs = np.asarray(dirs)
    nn = Nn[pick]
    tang = hf._unit(dirs - (dirs * nn).sum(1, keepdims=True) * nn)
    a = math.radians(15.0)
    g = hf._unit(math.cos(a) * tang + math.sin(a) * nn)
    lmm = q.get('length_mm', [3, 10])
    Ls = rng.uniform(lmm[0], lmm[1], n) * 1e-3
    t = np.linspace(0, 1, 8)[None, :, None]
    droop = 0.15 * t ** 2 * np.array([0, 0, -1.0])
    Qp = X[pick][:, None, :] + Ls[:, None, None] * (t * g[:, None, :] + droop)
    Qp = np.ascontiguousarray(Qp, np.float32)
    tree = dl.bvh_tree(V, To)
    rec['snap'] = dl.snap_roots(Qp, tree, offset=0.0003, log=lambda *a: None)
    lo, hi = V[:N_OUTER].min(0) - 0.01, V[:N_OUTER].max(0) + 0.01
    rec['push'] = dl.push_out(Qp, tree, lo, hi, offset=0.0002, log=lambda *a: None)
    return Qp.astype(np.float64), rec


def baby_hairs_neutral(P0, fr, V, To, b, seed):
    """Baby hairs on the neutral head: roots in a band just below the groom's measured front hairline
    (hairfit.baby_hairs), snapped to the skin (0.3 mm), pushed out of the head, resampled to 32 points so they share
    the fly-away object's point count. Returns (B (n, 32, 3), record)."""
    m = hf.measure_hairline(P0[:, 0], fr)
    lmm = b.get('length_mm', [4, 15])
    B, brec = hf.baby_hairs(fr, m['_curve'], V[:N_OUTER], int(b['n']), length=(lmm[0] * 1e-3, lmm[1] * 1e-3),
                            band=float(b.get('band_mm', 4)) * 1e-3, curl=float(b.get('curl', 0.6)),
                            sector_deg=float(b.get('sector_deg', 70)), seed=seed + 17, K_out=16)
    B = hf.resample_arclen_fast(B, np.linspace(0, 1, 32)[None, :] * hf.arclen(B)[:, -1:])
    B = np.ascontiguousarray(B, np.float32)
    tree = dl.bvh_tree(V, To)
    brec['snap'] = dl.snap_roots(B, tree, offset=0.0003, log=lambda *a: None)
    lo, hi = V[:N_OUTER].min(0) - 0.01, V[:N_OUTER].max(0) + 0.01
    brec['push'] = dl.push_out(B, tree, lo, hi, offset=0.0002, log=lambda *a: None)
    return B.astype(np.float64), brec


def push2(P, tree, lo, hi, offset, root_offset=0.0004, log=lambda *a: None):
    """Head collision with two offsets: points 0-1 (root, first segment) at root_offset (the snap distance), the
    rest at `offset` (note 2.5: 0.5-2 mm). P float32 C-contiguous (S, K, 3), changed in place."""
    a = np.ascontiguousarray(P[:, :2])
    b = np.ascontiguousarray(P[:, 2:])
    ra = dl.push_out(a, tree, lo, hi, offset=root_offset, log=log)
    rb = dl.push_out(b, tree, lo, hi, offset=offset, log=log)
    P[:, :2], P[:, 2:] = a, b
    return {'roots': ra, 'strand': rb, 'offset_mm': round(offset * 1e3, 2)}


def groom_neutral(params, store, body_dir, log=print):
    """Person-level part of groom_hair on the CURRENT head geometry (call it with the neutral expression): load, align,
    trim, curl, hairline, density, head collision. Returns (P (S, K, 3) world, radius, info dict)."""
    p = _merge(params)
    head = bpy.data.objects['ICT_Head']
    t0 = time.time()
    V, T, To = head_arrays(head)
    fr = hf.head_frame(V, lm68())
    rec = {'params': p, 'steps': []}
    src = p['source']
    if src.get('kind') != 'difflocks':
        raise ValueError(f'groom_neutral handles DiffLocks styles; got {src}')
    P, meta = load_packed(store, src['style'])
    rec['style'] = {'id': src['style'], 'strands_in_store': int(len(P)), 'points': int(P.shape[1]),
                    'parting_type': meta.get('parting_type'), 'hair_profile_radius': meta.get('hair_profile_radius')}
    # 1. alignment (per person; warm-started ICP of the SMPL-X scalp template onto this head)
    M0 = dl.load_align_json()['matrix']
    scalp = dl.read_ply(os.path.join(body_dir, 'scalp.ply'))['verts']
    al = icp_warm(scalp, V, To, M0)
    rec['alignment'] = al
    if p['mirror']:
        P = P * np.array([-1.0, 1.0, 1.0])                     # SMPL-X x is the left-right axis (DiffLocks frame)
    P = dl.apply_matrix(P, al['matrix'])
    rec['steps'].append({'step': 'align', 'mirror': bool(p['mirror']), 'scale': al['scale'],
                         'residual_rms_mm': al['residual_mm']['rms_mm']})
    rng_seed = int(p['seed'])
    # 2. density (subset first: every later step is cheaper)
    if p['density'] < 1.0:
        idx = hf.thin(len(P), p['density'], rng_seed)
        P = P[idx]
        rec['steps'].append({'step': 'density', 'kept': int(len(P))})
    L_ref = hf.arclen(P)[:, -1]                                # natural lengths: cut strands get blunt ends
    # 3. length
    if abs(float(p['length_scale']) - 1.0) > 1e-6:
        P = hf.scale_length(P, float(p['length_scale']))
        rec['steps'].append({'step': 'length_scale', 'value': float(p['length_scale'])})
    if p['max_length_m']:
        P, ncut = hf.cap_length(P, float(p['max_length_m']), seed=rng_seed)
        rec['steps'].append({'step': 'max_length', 'value': float(p['max_length_m']), 'strands_cut': ncut})
    # 4. hairline (before the curl, on the centre lines), then root snap onto this head
    tree = dl.bvh_tree(V, To)
    P = np.ascontiguousarray(P, np.float32)
    rec['steps'].append({'step': 'snap_pre', **dl.snap_roots(P, tree, log=lambda *a: None)})
    P = P.astype(np.float64)
    if p['hairline']:
        h = p['hairline']
        P, keep, hrec = hf.hairline_warp(P, fr, V[:N_OUTER], float(h['target_thirds']), float(h.get('temple_thirds', 0)),
                                          float(h.get('peak_thirds', 0)), seed=rng_seed)
        P = P[keep]
        L_ref = L_ref[keep]
        P = np.ascontiguousarray(P, np.float32)
        hrec['snap'] = dl.snap_roots(P, tree, log=lambda *a: None)
        P = P.astype(np.float64)
        hrec['after'] = {k: v for k, v in hf.measure_hairline(P[:, 0], fr).items() if not k.startswith('_')}
        rec['steps'].append({'step': 'hairline', **hrec})
    if p.get('cut'):
        # layered (tapered) cut: kept length depends on the root's place on the scalp (hairfit.layered_cut)
        c = p['cut']
        P, lrec = hf.layered_cut(P, fr, float(c['top_m']), c.get('side_m'), c.get('nape_m'), c.get('fringe_m'),
                                 gamma=float(c.get('gamma', 1.0)), jitter=float(c.get('jitter', 0.08)), seed=rng_seed)
        rec['steps'].append({'step': 'layered_cut', **lrec})
    if p.get('extend'):
        # long hair from a shorter style (coordinator option (a)): continuation along the tangent + gravity + wave
        e = p['extend']
        Hs, _, _ = dl.sample_surface(V, To, 120000, 0)
        hprof = hf.StarProfile(Hs, np.asarray(fr['centre'][:2], np.float64), float(Hs[:, 2].min()),
                               float(fr['centre'][2]) + 0.01, dz=0.002)     # head, ears and neck down to the cut
        P, xrec = hf.extend_length(P, fr, float(e['top_m']), e.get('side_m'), e.get('nape_m'), fringe=e.get('fringe', 'keep'),
                                   head_prof=hprof, head_offset=float(e.get('head_offset_mm', 3)) * 1e-3,
                                   bend_m=float(e.get('bend_mm', 40)) * 1e-3, gravity=float(e.get('gravity', 1.0)),
                                   wave_amp_m=float(e.get('wave_amp_mm', 0)) * 1e-3,
                                   wave_len_m=float(e.get('wave_len_mm', 50)) * 1e-3,
                                   wave_clump_m=float(e.get('wave_clump_mm', 15)) * 1e-3,
                                   jitter=float(e.get('jitter', 0.08)), points=int(e.get('points', 64)), seed=rng_seed + 13,
                                   wave_rule=str(e.get('wave_rule', 'v2')))
        rec['steps'].append({'step': 'extend', **xrec})
    zb = float(fr['brow'][2]) + float(p.get('bang_trim_m', 0.005))
    yf = float(fr['centre'][1]) - 0.5 * float(fr['radius'])

    def zcut(X):
        face = (np.abs(X[..., 0] - fr['x_mid']) < fr['half_width']) & (X[..., 1] < yf)
        return np.where(face, zb, -1e9)
    if p.get('bang_trim') is True:
        # fringe kept off the eyes: a strand is cut where it first drops below the brow peaks + bang_trim_m (default
        # 5 mm) while in front of the face (|x - midline| < half face width, ahead of the scalp centre by > 0.5 radius);
        # hair falling at the sides is untouched. Pre-registered fallback for the eye-cover gate G8.
        P, ncut = hf.cut_below(P, zcut)
        rec['steps'].append({'step': 'bang_trim', 'strands_cut': ncut})
    # 4c. volume: centre lines lifted into a rounded silhouette (coily styles), lengths kept
    if p.get('volume'):
        v = p['volume']
        P, vrec = hf.volume_field(P, fr, float(v['lift']), droop=float(v.get('droop', 0.35)), seed=rng_seed + 7)
        rec['steps'].append({'step': 'volume', **vrec})
    # 4b'. hairline edge (note 2.4): fine single hairs in the first edge_mm behind the hairline, irregular edge
    rscale = np.ones(len(P))
    if p.get('edge'):
        e = p['edge']
        keep, rscale, erec = hf.hairline_edge(P[:, 0], fr, width=float(e.get('width_mm', 7)) * 1e-3,
                                              keep_min=float(e.get('keep_min', 0.35)), noise=float(e.get('noise', 0.3)),
                                              radius_edge=float(e.get('radius_edge', 0.55)), seed=rng_seed + 5)
        P, L_ref, rscale = P[keep], L_ref[keep], rscale[keep]
        rec['steps'].append({'step': 'hairline_edge', **erec})
    cut_mask = (hf.arclen(P)[:, -1] < L_ref - 0.0005) | (float(p['length_scale']) < 1 - 1e-6)
    # 4d. clumping (locks), two scales (note 2.7): large then small; roots fixed, lengths restored
    if p.get('clump'):
        area = hf.scalp_area(P[:, 0], fr)
        crec = {'scalp_area_cm2': round(area * 1e4, 1)}
        for lvl in ('large', 'small'):
            c = p['clump'].get(lvl)
            if not c:
                continue
            n_cl = max(1, int(round(area / (float(c['guide_mm']) * 1e-3) ** 2)))
            P, krec = hf.clump(P, n_cl, strength=float(c['strength']), shape=float(c.get('shape', 1.5)),
                               seed=rng_seed + (11 if lvl == 'large' else 12), strength_jitter=float(c.get('jitter', 0.3)))
            crec[lvl] = {'guide_mm': float(c['guide_mm']), 'n_clumps': n_cl, **krec}
        rec['steps'].append({'step': 'clump', **crec})
    # 5. curl overlay (coil generator) on the centre lines
    if p['curl']:
        c = p['curl']
        P, crec = hf.curl_overlay(P, float(c['radius_mm']) * 1e-3, float(c['pitch_mm']) * 1e-3, seed=rng_seed,
                                  clumps=int(c.get('clumps', 0)), clump_share=float(c.get('clump_share', 0.6)))
        rec['steps'].append({'step': 'curl', **crec})
    # 5b. frizz (tip-weighted low-amplitude waviness on a share of strands)
    if p.get('frizz'):
        f = p['frizz']
        P, frec = hf.frizz(P, float(f['amp_mm']) * 1e-3, float(f['wavelength_mm']) * 1e-3, share=float(f.get('share', 0.3)),
                           tip_power=float(f.get('tip_power', 1.0)), seed=rng_seed + 13, points=f.get('points'),
                           ppw=float(f.get('ppw', 8)), max_points=int(f.get('max_points', 160)))
        rec['steps'].append({'step': 'frizz', **frec})
    # 6. head collision on the neutral (exact BVH; difflocks_import.push_out)
    P = np.ascontiguousarray(P, np.float32)
    lo, hi = V[:N_OUTER].min(0) - 0.01, V[:N_OUTER].max(0) + 0.01
    lo[2] = float(fr['chin'][2]) - 0.02
    rec['steps'].append({'step': 'head_push', **push2(P, tree, lo, hi, float(p.get('collision_offset_mm', 1.0)) * 1e-3)})
    if p.get('bang_trim') == 'auto':
        # rule-based bang trim (coordinator 2026-11-09, G8 p95 42 %): when the neutral groom covers more than
        # bang_trim_auto_max (0.15, the G8 limit) of an eye region, the same fringe cut as bang_trim=True (strands end
        # bang_trim_m above the brow peaks in front of the face) is applied; recorded per person either way
        ec0 = eye_cover_front(P, V)
        brec = {'step': 'bang_trim_auto', 'eye_cover_before': round(ec0, 4),
                'limit': float(p.get('bang_trim_auto_max', 0.15)), 'applied': False}
        sel = eye_strands(P, V) if ec0 > brec['limit'] else None   # only strands crossing an eye box (x 1.5)
        if sel is not None and sel.any():
            P = P.astype(np.float64)
            L_b = hf.arclen(P)[:, -1]
            Pc, ncut = hf.cut_below(P[sel], zcut)
            P[sel] = Pc
            trimmed = hf.arclen(P)[:, -1] < L_b - 0.0005
            cut_mask = cut_mask | trimmed
            P = np.ascontiguousarray(P, np.float32)
            brec.update(applied=True, strands_crossing_eyes=int(sel.sum()), strands_cut=ncut,
                        eye_cover_after=round(eye_cover_front(P, V), 4))
        rec['steps'].append(brec)
        rec['bang_trim_auto'] = brec
    th = dict(DEFAULTS['thickness'], **(p.get('thickness') or {}))
    meta_r = meta.get('hair_profile_radius')
    r0 = float(meta_r) if isinstance(meta_r, (int, float)) and 1e-6 < meta_r < 1e-3 else 7.9e-05
    if th.get('root_radius_um'):
        r0 = float(th['root_radius_um']) * 1e-6
    f = max(float(p['density']), 0.25)
    dc = th.get('density_comp', 'width')
    # 'width': radius x 1/f keeps N x width (the projected coverage) when a share f is kept (note 2.10, after Cook et
    # al. 2007); 'area': x sqrt(1/f) keeps the cross-section; False: none. Capped at 2 x.
    comp = min(2.0, 1.0 / f) if dc in ('width', True) else (min(2.0, math.sqrt(1.0 / f)) if dc == 'area' else 1.0)
    radius = r0 * comp
    rec['radius_root_m'] = radius
    rec['thickness'] = {'root_radius_um': round(radius * 1e6, 2), 'tip_ratio': float(th.get('tip_ratio', 0.3)),
                        'density_comp': round(comp, 3), 'style_radius_um': round(1e6 * float(meta_r), 2)
                        if isinstance(meta_r, (int, float)) else None}
    rec['neutral_seconds'] = round(time.time() - t0, 2)
    rec['cut_share'] = round(float(cut_mask.mean()), 4)
    _CACHE['_neutral_extra'] = {'cut': cut_mask, 'rscale': rscale}
    return P.astype(np.float64), radius, rec, fr, al


def groom_hair(person_id, params, garment=None, image='', log=print):
    """The agent tool. Builds the strand groom for one image on the current (posed) head and the image's garment from
    the person-level groom that prepare() cached at the neutral: posing (root binding), body retarget onto this
    garment, relax, final lower-head push. `image` is only a label for the record. Returns (object, record)."""
    p = _merge(params)
    head = bpy.data.objects['ICT_Head']
    kind = p['source'].get('kind')
    t0 = time.time()
    if kind in ('none', 'library'):            # library: the caller keeps the v5 library hair object ('Hair')
        clear()
        return None, {'params': p, 'kind': kind}
    if kind == 'twa':
        import p1_hair
        obj, info = p1_hair.build(p['source']['p1'], garment=garment, img=image)
        return obj, {'params': p, 'kind': 'twa', 'p1_info': info, 'seconds': round(time.time() - t0, 2)}
    if _CACHE.get('key') != _key(person_id, params):
        raise RuntimeError(f'groom_hair({person_id}): call prepare() at the neutral expression first')
    C = _CACHE
    rec = {'params': p, 'kind': 'difflocks', 'image': image, 'person': C['rec0'], 'image_steps': []}
    cut_img = C['cut']
    V1, T1, To1 = head_arrays(head)
    P, prec = hf.pose_strands(C['P0'], C['bind'], C['V0'], V1)
    rec['image_steps'].append({'step': 'pose', **prec})
    fr = C['fr']
    dst = our_profile(fr, C['ax'], garment, V1, To1)
    L0 = np.linalg.norm(np.diff(P, axis=1), axis=2)
    zc = float(fr['chin'][2])
    dump = None
    if os.environ.get('H1_DUMP_DIR'):
        try:
            dump = _dump_start(P, L0, garment, V1, To1, C, fr, dst, p, image)
        except Exception as e:                                   # a diagnostic: never break the groom
            print('[h1dump] start failed', image, repr(e), flush=True)
    rx = p.get('relax') or {}
    if rx.get('mode') == 'contact' and rx.get('proxy', 'qa') == 'qa':
        # rev. 5c: the body steps use the QA's own proxy (posed head frame and axis; measure_hair builds the same), so
        # what relax fixes is what G1 body / G3 measure (the neutral-frame proxy differs at the nape by its axis)
        frq = hf.head_frame(V1, lm68())
        dst = our_profile(frq, hf.body_axis(V1[:N_OUTER], frq), garment, V1, To1)
    if p['long_policy'] == 'cap':
        zcap = lambda X: dst.top_at(X) + 0.01  # noqa: E731
        L_before = hf.arclen(P)[:, -1]
        P, ncut = hf.cut_below(P, lambda X: np.nan_to_num(zcap(X), nan=-1e9))
        cut_img = C['cut'] | (hf.arclen(P)[:, -1] < L_before - 0.0005)
        rec['image_steps'].append({'step': 'cap_at_shoulders', 'strands_cut': ncut})
        L0 = np.linalg.norm(np.diff(P, axis=1), axis=2)
    z_full = shoulder_z_full(C['src'], C['ax'], fr)
    if rx.get('mode') == 'contact' and rx.get('retarget') is False:
        # rev. 5c (dumps, h1/relax_eval.py): retarget's binned dz steps fold strands (posed 5.7 % of dev720's strands
        # with a turn > 90 deg -> 59.6 % after retarget) and the contact relax keeps the folded directions; the
        # contact relax alone settles hair onto lower shoulders and pushes it out of higher ones
        rrec = {'skipped': 'relax contact without retarget'}
    else:
        P, rrec = hf.retarget_body(P, C['src'], dst, z_start=zc + 0.01, z_full=z_full, r_min=0.075,
                                   smooth_mm=float(rx.get('retarget_smooth_mm', 0.0)))
    rec['image_steps'].append({'step': 'retarget', 'z_full_rel_chin_mm': round(1e3 * (z_full - zc), 1), **rrec})
    if rx.get('mode') == 'contact':
        kw = {k: v for k, v in rx.items() if k in ('offset_mm', 'gap_max_mm', 'iters', 'settle', 'max_drop_mm', 'bend',
                                                   'turn_max_deg', 'guard_rounds', 'pbd_rounds', 'sweeps', 'pin')}
        for k in ('offset_mm', 'gap_max_mm', 'max_drop_mm'):
            if k in kw:
                kw[k.replace('_mm', '')] = float(kw.pop(k)) * 1e-3
        P, lrec = hf.relax_contact(P, L0, dst, z_body=zc + 0.005 + float(rx.get('z_body_add_mm', 0.0)) * 1e-3, **kw)
        lrec['proxy'] = rx.get('proxy', 'qa')
    else:
        P, lrec = hf.relax(P, L0, dst, z_body=zc + 0.005, rounds=3)
    rec['image_steps'].append({'step': 'relax', **lrec})
    # final exact head push for the lower head (jaw, neck, ears) where posing and relax can move hair inwards
    tree = dl.bvh_tree(V1, To1)
    P = np.ascontiguousarray(P, np.float32)
    lo, hi = V1[:N_OUTER].min(0) - 0.01, V1[:N_OUTER].max(0) + 0.01
    lo[2] = zc - 0.02
    hi[2] = float(fr['ear_mid'][2]) + 0.03
    rec['image_steps'].append({'step': 'head_push_lower',
                               **push2(P, tree, lo, hi, float(p.get('collision_offset_mm', 1.0)) * 1e-3)})
    if dump is not None:
        try:
            _dump_end(dump, P, rec)
        except Exception as e:
            print('[h1dump] end failed', image, repr(e), flush=True)
    th = dict(DEFAULTS['thickness'], **(p.get('thickness') or {}))
    seed = int(p['seed'])
    pig = strand_pigment(len(P), p['colour'], seed)
    obj = write(P, strand_radius(P, C['radius'] * C['rscale'], cut_img, th), p['colour'], pig)
    rec['pigment'] = pig['record']
    rec['radius_um'] = {'root_median': round(1e6 * float(np.median(C['radius'] * C['rscale'])), 2),
                        'cut_share': round(float(cut_img.mean()), 4)}
    # fine hairs (separate objects, so the main groom and its QA are unchanged)
    if p.get('flyaways'):
        f = p['flyaways']
        F, frec = hf.flyaways(P, float(f['share']), seed=int(p['seed']) + 19, lift=float(f.get('lift_mm', 12)) * 1e-3,
                              start=tuple(f.get('start', (0.35, 0.8))), K_out=32, centre=fr['centre'])
        if len(F):
            F, ncut = hf.cut_below(F, lambda X: np.full(X.shape[:-1], zc + 0.01))   # above the chin only
            frec['strands_cut_at_chin'] = ncut
            if f.get('frizz'):
                fz = f['frizz']
                F, fzrec = hf.frizz(F, float(fz['amp_mm']) * 1e-3, float(fz['wavelength_mm']) * 1e-3, share=1.0,
                                    tip_power=float(fz.get('tip_power', 1.0)), seed=seed + 23, points=fz.get('points'),
                                    ppw=float(fz.get('ppw', 8)), max_points=int(fz.get('max_points', 96)))
                frec['frizz'] = fzrec
            rF = C['radius'] * float(f.get('radius_scale', 1.0))
            write_fine(F, OBJ_FLY, strand_radius(F, np.full(len(F), rF), np.zeros(len(F), bool), th), p['colour'],
                       strand_pigment(len(F), p['colour'], seed + 29), 1.0)
        rec['image_steps'].append({'step': 'flyaways', **frec})
    if C.get('B') is not None:
        b = p['baby_hairs']
        Bp, _ = hf.pose_strands(C['B'], C['bindB'], C['V0'], V1)
        rB = float(b.get('radius_um', 15)) * 1e-6
        write_fine(Bp, OBJ_BABY, strand_radius(Bp, np.full(len(Bp), rB), np.zeros(len(Bp), bool),
                                               {'tip_ratio': 0.3, 'taper_start': 0.5}),
                   p['colour'], strand_pigment(len(Bp), p['colour'], seed + 31), float(b.get('conc_mul', 0.6)))
        rec['image_steps'].append({'step': 'baby_hairs_posed', 'n': int(len(Bp))})
    if C.get('Q') is not None:
        q = p['part_fill']
        Qp, _ = hf.pose_strands(C['Q'], C['bindQ'], C['V0'], V1)
        rQ = float(q.get('radius_um', 25)) * 1e-6
        write_fine(Qp, OBJ_PART, strand_radius(Qp, np.full(len(Qp), rQ), np.zeros(len(Qp), bool),
                                               {'tip_ratio': 0.4, 'taper_start': 0.6}),
                   p['colour'], strand_pigment(len(Qp), p['colour'], seed + 37), 1.0)
        rec['image_steps'].append({'step': 'part_fill_posed', 'n': int(len(Qp))})
    rec['strands'], rec['points'] = int(P.shape[0]), int(P.shape[0] * P.shape[1])
    rec['image_seconds'] = round(time.time() - t0, 2)
    _CACHE['P_image'] = P
    _CACHE['dst'] = dst
    return obj, rec


def _prof_arrays(prof, tag):
    return {f'{tag}_R': prof.R.astype(np.float32), f'{tag}_ax': np.asarray(prof.ax, np.float64),
            f'{tag}_z': np.array([prof.z0, prof.z1, prof.dz, prof.n_psi], np.float64)}


def _dump_start(P, L0, garment, V1, To1, C, fr, dst, p, image):
    """Rev. 5c relax-rework data (coordinator 2026-11-09: fallback 30 %, fix relax not the limits; H1_DUMP_DIR set):
    the inputs of the image-level body steps for the QA's own strand sample (measure_hair: default_rng(0), 2500
    strands), so a new relax can be developed and scored offline (G1 body, G3 on the same proxy as the QA). Saved
    with the final strands by _dump_end. DiffLocks-derived: box data, purged with the run (local copies on D: only)."""
    idx = np.random.default_rng(0).choice(len(P), min(2500, len(P)), replace=False)
    Vq, Tq, Toq = V1, None, To1
    frq = hf.head_frame(Vq, lm68())
    axq = hf.body_axis(Vq[:N_OUTER], frq)
    qa = our_profile(frq, axq, garment, Vq, Toq)
    z_full = shoulder_z_full(C['src'], C['ax'], fr)
    arr = {'idx': idx.astype(np.int64), 'P_pose': P[idx].astype(np.float32), 'L0': L0[idx].astype(np.float32),
           'cut': np.asarray(C['cut'])[idx], 'V': V1[:N_OUTER].astype(np.float32), 'To': np.asarray(To1, np.int32)}
    for prof, tag in ((C['src'], 'src'), (dst, 'dst'), (qa, 'qa')):
        arr.update(_prof_arrays(prof, tag))
    meta = {'image': image, 'S': int(len(P)), 'K': int(P.shape[1]), 'zc': float(fr['chin'][2]),
            'zc_qa': float(frq['chin'][2]), 'z_full': z_full, 'ear_mid_z': float(fr['ear_mid'][2]),
            'long_policy': p['long_policy'], 'collision_offset_mm': float(p.get('collision_offset_mm', 1.0)),
            'style': p['source'].get('style'), 'extend': bool(p.get('extend')),
            'fr': {k: (np.asarray(v).tolist() if hasattr(v, '__len__') else float(v)) for k, v in fr.items()
                   if k in ('centre', 'radius', 'chin', 'brow', 'ear_mid', 'x_mid', 'half_width', 'third')}}
    return {'arr': arr, 'meta': meta, 'idx': idx}


def _dump_end(d, P, rec):
    d['arr']['P_final'] = np.asarray(P)[d['idx']].astype(np.float32)
    d['meta']['image_steps'] = rec['image_steps']
    out = os.environ['H1_DUMP_DIR']
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, (d['meta']['image'] or 'x') + '.npz'), meta=json.dumps(d['meta'], default=str),
                        **d['arr'])


# ------------------------------------------------------------------------------------- strands -> Blender
C_MAX = 9.21                   # Cycles caps melanin concentration at -ln(1e-4) (svm/closure.h)


def conc(m):
    return float(-math.log(max(1.0 - float(m), 1e-4)))


EU_RATIO = 0.506 / 0.419        # Cycles / pbrt eumelanin absorption coefficients (all three channels: 1.2066-1.2076)
PHEO_RATIO = 0.343 / 0.187      # Cycles / pbrt pheomelanin (1.8325-1.8342)


def colour_map(c):
    """The person's v6 hair colour (melanin m, redness r) -> pigment concentration c and redness for the H1 material.
    'v6' keeps m (c = -ln(1 - m)) and r. 'note_v1' (research note 2.2, [I]): v6 draws dark hair up to m 0.995
    (c 5.3, a dark brown under Cycles' mapping) with redness 0.1-0.3, while the note puts black at c 6-9 and redness
    0-0.1; so c' = c up to c = 2 (brown and lighter unchanged), above it stretched linearly so that m 0.995 -> c 8
    (m 0.9997), and the redness is scaled by 1 at c' <= 1.5 down to 0.3 at c' >= 6. Rank order of colours is kept.
    'note_v2' (coordinator review 2026-11-09: blonde rendered ginger, grey orange, dark hair ashy; one rule for every
    person, parameters in the look's colour block):
      dark end   the note_v1 stretch, but it starts at dark_start_c (default 2.0) and reaches dark_c_0995 (default 8)
                 at m 0.995
      light end  blonde is eumelanin with little pheomelanin: redness x (light_red_lo + (1 - light_red_lo) x
                 clip((c' - light_c_lo) / (light_c_hi - light_c_lo))) (defaults 0.3, 0.4, 1.2: dev856's m 0.26 / r 0.3
                 -> r 0.09), and c' x light_conc_scale below light_c_hi (default 1.0, blended to 1 at light_c_hi)
      grey       (grey_frac > 0) handled in strand_pigment: white strands c grey_white_c (0.005), the pigmented
                 strands at least grey_dark_c (4.0, m 0.98) and the redness at most grey_red_max (0.05), so the
                 pigmented strands are dark and neutral, not a brown that tints the white hair orange
    'note_v3' (coordinator 2026-11-09: blonde from physics / published data, not from V6L; README 12f): Cycles'
    Chiang hair takes c = eumelanin + pheomelanin with absorption c_eu (0.506, 0.841, 1.653) + c_ph (0.343, 0.733,
    1.924) per hair diameter (kernel/closure/bsdf_util.h), i.e. pbrt's coefficients (0.419, 0.697, 1.37) / (0.187,
    0.4, 1.05) x EU_RATIO 1.2076 / PHEO_RATIO 1.8342, so pbrt's anchors (pbrt-v4 9.9: eumelanin roughly 8 black, 1.3
    brown, 0.3 blonde) are 6.62 / 1.08 / 0.25 here. The draw's eumelanin c x (1 - r) is kept (v6 draws are in these
    units already), with the note_v1 stretch above dark_start_c; pheomelanin is a constant trace pheo_pbrt (0.068 pbrt
    = 0.037 here: Ito et al. 2011, pheomelanin roughly constant from black to blond hair, about equal to eumelanin
    only in red hair; 0.068 makes brown 5 % pheomelanin as Borges et al. 2002 report for brown and blond hair, so
    blonde gets ~18 %, black ~1 %), unless the draw's redness >= red_min (0.5: red hair, the draw's own share).
    Chiang shading for every colour (no Huang switch).
    'note_v4' (coordinator 2026-11-09, after the ladder: pbrt's 0.3 reads golden-ginger in our back view, so the
    shade NAMES move one step lighter; a naming-map choice, not a change of the physics): note_v3, except that the
    draw's eumelanin below light brown (light_anchor_pbrt 0.62 pbrt) is stretched in log eumelanin so that the draw
    v6 meant as blonde (pbrt 0.3, dev856's m 0.26) lands on the new blonde 0.15 and pbrt 0.43 on the new dark blonde
    0.30: eu' = 0.62 x (eu / 0.62)^k, k = ln(0.15 / 0.62) / ln(0.3 / 0.62) = 1.955 (blonde_from_pbrt 0.3,
    blonde_to_pbrt 0.15); light brown and darker are unchanged; floor eu_floor_pbrt 0.02. New names: dark blonde
    0.30, blonde 0.15, light blonde ~0.08 (pbrt units).
    Returns (c, redness, record)."""
    m, r = float(c['melanin']), float(c['redness'])
    c0 = conc(m)
    cmap = c.get('colour_map', 'note_v1')
    if cmap == 'v6':
        return c0, r, {'map': 'v6', 'c': round(c0, 3), 'redness': r}
    if cmap in ('note_v3', 'note_v4'):
        s0, cend = float(c.get('dark_start_c', 2.0)), float(c.get('dark_c_0995', 8.0))
        k = (cend - s0) / (conc(0.995) - s0)
        eu0 = c0 * (1.0 - r)
        eu1 = eu0 if eu0 <= s0 else min(s0 + (eu0 - s0) * k, C_MAX)
        name_rec = {}
        if cmap == 'note_v4':
            a0 = float(c.get('light_anchor_pbrt', 0.62))
            bf, bt = float(c.get('blonde_from_pbrt', 0.3)), float(c.get('blonde_to_pbrt', 0.15))
            kn = math.log(bt / a0) / math.log(bf / a0)
            e_p = eu1 * EU_RATIO
            if e_p < a0:
                e_new = max(a0 * (e_p / a0) ** kn, float(c.get('eu_floor_pbrt', 0.02)))
                eu1 = e_new / EU_RATIO
            name_rec = {'naming_map': {'anchor_pbrt': a0, 'from_pbrt': bf, 'to_pbrt': bt, 'k': round(kn, 4),
                                       'eu_pbrt_draw': round(e_p, 4)}}
        if r >= float(c.get('red_min', 0.5)):
            ph, why = c0 * r, 'red draw: its own pheomelanin'
        else:
            ph, why = float(c.get('pheo_pbrt', 0.068)) / PHEO_RATIO, 'constant trace (Ito 2011)'
        c1 = min(eu1 + ph, C_MAX)
        r1 = ph / max(c1, 1e-9)
        return c1, r1, {'map': cmap, 'm_in': m, 'r_in': r, 'eu_in': round(eu0, 4), 'eu': round(eu1, 4),
                        'pheo': round(ph, 4), 'eu_pbrt': round(eu1 * EU_RATIO, 3), 'pheo_pbrt': round(ph * PHEO_RATIO, 3),
                        'pheo_rule': why, 'c': round(c1, 3), 'm': round(1 - math.exp(-c1), 5), 'redness': round(r1, 4),
                        **name_rec}
    if cmap == 'note_v2':
        s0, cend = float(c.get('dark_start_c', 2.0)), float(c.get('dark_c_0995', 8.0))
    else:
        s0, cend = 2.0, 8.0
    k = (cend - s0) / (conc(0.995) - s0)
    c1 = c0 if c0 <= s0 else min(s0 + (c0 - s0) * k, C_MAX)
    w = 1.0 - 0.7 * float(np.clip((c1 - 1.5) / 4.5, 0, 1))
    r1 = r * w
    rec = {'map': cmap, 'm_in': m, 'r_in': r}
    if cmap == 'note_v2':
        lo, hi = float(c.get('light_c_lo', 0.4)), float(c.get('light_c_hi', 1.2))
        u = float(np.clip((c1 - lo) / max(hi - lo, 1e-6), 0, 1))
        rl = float(c.get('light_red_lo', 0.3))
        r1 *= rl + (1.0 - rl) * u
        cs = float(c.get('light_conc_scale', 1.0))
        v = float(np.clip(c1 / hi, 0, 1))                       # 0 at c 0 .. 1 at light_c_hi: scale cs -> 1
        c1 *= cs + (1.0 - cs) * v
        rec.update(dark_start_c=s0, dark_c_0995=cend, light_red_factor=round(rl + (1.0 - rl) * u, 4),
                   light_conc_factor=round(cs + (1.0 - cs) * v, 4))
    rec.update(c=round(c1, 3), m=round(1 - math.exp(-c1), 5), redness=round(r1, 4))
    return c1, r1, rec


def strand_pigment(n, colour, seed):
    """Per-strand pigment concentration (note 2.2): c_i = c x exp(sigma N(0, 1)) (sigma 0.2), capped at 9.21; a
    grey_frac share of strands is white (c 0.02, or grey_white_c under note_v2: grey hair is a mix of white and
    pigmented strands; note_v2 also makes the pigmented strands dark and neutral, see colour_map). The node's Random
    Color stays 0. Returns {'c': (n,) float32, 'redness': float, 'record': {...}}."""
    cc = dict(DEFAULTS['colour'], **(colour or {}))
    c, red, rec = colour_map(cc)
    rng = np.random.default_rng([seed, 4242])
    sig = float(cc.get('conc_sigma', 0.2))
    g = float(cc.get('grey_frac', 0.0))
    white = 0.02
    if g > 0 and cc.get('colour_map') in ('note_v2', 'note_v3', 'note_v4'):
        # 22 Nov 2026: the pigmented strands keep the row's melanin and redness (they were forced near black, so a
        # blond or red head with some grey rendered black and white); the grey share only sets the white strands.
        white = float(cc.get('grey_white_c', 0.005))
        rec.update(grey_rule={'pigmented_c': round(c, 3), 'redness': round(red, 4), 'white_c': white})
    ci = np.minimum(c * np.exp(sig * rng.standard_normal(n)), C_MAX)
    if g > 0:
        ci = np.where(rng.random(n) < g, white, ci)
    rec.update(conc_sigma=sig, grey_frac=g, c_p10_50_90=[round(float(x), 3) for x in np.percentile(ci, [10, 50, 90])],
               model=hair_model(cc))
    return {'c': ci.astype(np.float32), 'redness': float(red), 'record': rec}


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


def make_curves_h1(P, name, radius_pts, curve_attrs):
    """Hair Curves object: positions (S, K, 3), per-point radius (S, K) and per-curve float attributes."""
    n, k, _ = P.shape
    cv = bpy.data.hair_curves.new(name)
    cv.add_curves([k] * n)
    cv.position_data.foreach_set('vector', np.ascontiguousarray(P, np.float32).ravel())
    rad = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
    rad.data.foreach_set('value', np.ascontiguousarray(radius_pts, np.float32).ravel())
    for nm, v in curve_attrs.items():
        at = cv.attributes.get(nm) or cv.attributes.new(nm, 'FLOAT', 'CURVE')
        at.data.foreach_set('value', np.ascontiguousarray(v, np.float32))
    obj = bpy.data.objects.new(name, cv)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ------------------------------------------------------------------------------------- groom cache (build once)
# The judged run grooms in CPU-only prep processes and renders in a few GPU workers: groom_hair's object writes are
# recorded (record_writes), saved per image (save_groom, npz without pickles + one JSON string) and replayed in the
# render worker (load_groom) into the same objects, materials and attributes, so the cached and the direct path give
# the same scene (checked by the D0-style equality test in run_h1.sh cachetest).
_WRITES = None


def record_writes(on=True):
    global _WRITES
    _WRITES = [] if on else None


def _rec_write(name, mat, P, radius_pts, c, redness):
    if _WRITES is not None:
        _WRITES.append({'name': name, 'mat': mat, 'redness': float(redness),
                        'P': np.ascontiguousarray(P, np.float32), 'r': np.ascontiguousarray(radius_pts, np.float32),
                        'c': np.ascontiguousarray(c, np.float32)})


def save_groom(path, meta, arrays=None):
    """Write the recorded objects of the last groom_hair call and `meta` (JSON-able: groom record, QA, scalp tint) to
    `path` (.npz, atomic rename)."""
    arrs, objs = {}, []
    for i, w in enumerate(_WRITES or []):
        arrs[f'P{i}'], arrs[f'r{i}'], arrs[f'c{i}'] = w['P'], w['r'], w['c']
        objs.append({k: w[k] for k in ('name', 'mat', 'redness')})
    arrs.update(arrays or {})
    arrs['meta'] = np.array(json.dumps({'objects': objs, **meta}, default=str))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def load_groom(path, colour):
    """Replay a saved groom: the same curves objects (positions, radius, h1_c), surface binding and materials as
    write()/write_fine(). Returns (main object, meta)."""
    clear()
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
        main = None
        for i, o in enumerate(meta['objects']):
            obj = make_curves_h1(z[f'P{i}'], o['name'], z[f'r{i}'], {'h1_c': z[f'c{i}']})
            _attach(obj)
            hair_material_h1(obj, colour, o['mat'], o['redness'])
            obj['h1_groom'] = True
            if o['name'] == OBJ:
                main = obj
    return main, meta


def write(P, radius_pts, colour, pig, name=OBJ):
    clear()
    _rec_write(name, MAT, P, radius_pts, pig['c'], pig['redness'])
    obj = make_curves_h1(P, name, radius_pts, {'h1_c': pig['c']})
    _attach(obj)
    hair_material_h1(obj, colour, MAT, pig['redness'])
    obj['h1_groom'] = True
    return obj


def write_fine(F, name, radius_pts, colour, pig, conc_mul):
    """A fine-hair object (fly-aways, baby hairs, part fill) with its own material (concentration x conc_mul)."""
    o = bpy.data.objects.get(name)
    if o is not None:
        _remove(o)
    _rec_write(name, name + '_mat', F, radius_pts, np.minimum(pig['c'] * conc_mul, C_MAX), pig['redness'])
    obj = make_curves_h1(F, name, radius_pts, {'h1_c': np.minimum(pig['c'] * conc_mul, C_MAX)})
    _attach(obj)
    hair_material_h1(obj, colour, name + '_mat', pig['redness'])
    obj['h1_groom'] = True
    return obj


def _attach(obj):
    try:
        obj.data.surface = bpy.data.objects['ICT_Head']
        obj.data.surface_uv_map = 'UVMap'
    except Exception:
        pass


def hair_model(c):
    """'CHIANG' (research note 2.2: the pigment-based model; DiffLocks and Face Synthetics use it) unless 'HUANG' or
    'auto' (= what photostyle's S0 switch H3 gives the library hair). Rev. 5 (box colour probe, README_plan 12c):
    with colour_map note_v2 and light_model set, light hair (mapped c < light_c_hi, i.e. m < 0.70; not grey) uses
    light_model: no Chiang variant met the blonde criterion (body C* <= 1.2 x V6L), Huang did."""
    m = str(c.get('model', 'CHIANG')).upper()
    lm = c.get('light_model')
    if lm and c.get('colour_map') == 'note_v2' and 'melanin' in c and 'redness' in c \
            and not float(c.get('grey_frac', 0) or 0) > 0:
        c1 = colour_map(c)[0]
        if c1 < float(c.get('light_c_hi', 1.2)):
            m = str(lm).upper()
    if m == 'AUTO':
        return 'HUANG' if 'H3' in os.environ.get('CHARGEN_S0', '').split(',') else 'CHIANG'
    return m


def _sock(node, name):
    return next(x for x in node.inputs if x.name == name)        # Blender 5.2 hides the other model's sockets from keys


def hair_material_h1(obj, colour, name, redness):
    """Principled Hair BSDF, melanin parametrisation, every input set explicitly (note 2.7: defaults are not human
    scale; node default Redness is 1.0 = pure pheomelanin). Melanin comes from the per-curve concentration attribute
    h1_c in concentration space: m(s) = 1 - exp(-h1_c x (1 - tip_bleach x t(s))), t = Map Range of Hair Info >
    Intercept over gradient[0]..gradient[1] (sun-bleached tips, note 2.7); roughness rises by tip_roughness_add toward
    the tips. Random Color 0 (per-strand variation is in h1_c)."""
    c = dict(DEFAULTS['colour'], **(colour or {}))
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    h = nt.nodes.new('ShaderNodeBsdfHairPrincipled')
    h.parametrization = 'MELANIN'
    h.model = hair_model(c)
    vals = {'Melanin': 0.5, 'Melanin Redness': float(redness), 'Tint': [1.0, 1.0, 1.0, 1.0],
            'Roughness': float(c['roughness']), 'Radial Roughness': float(c['radial_roughness']), 'Coat': float(c['coat']),
            'IOR': float(c['ior']), 'Offset': math.radians(float(c['offset_deg'])), 'Random Color': float(c['random_color']),
            'Random Roughness': float(c['random_roughness']), 'Aspect Ratio': float(c['aspect_ratio'])}
    for sk in h.inputs:
        if sk.name in vals:
            sk.default_value = vals[sk.name]
    nt.links.new(h.outputs['BSDF'], out.inputs['Surface'])
    info = nt.nodes.new('ShaderNodeHairInfo')
    attr = nt.nodes.new('ShaderNodeAttribute')
    attr.attribute_type, attr.attribute_name = 'GEOMETRY', 'h1_c'
    g = c.get('gradient', [0.3, 1.0])
    bleach = nt.nodes.new('ShaderNodeMapRange')                  # Intercept -> 1 .. 1 - tip_bleach
    bleach.clamp = True
    bleach.inputs['From Min'].default_value, bleach.inputs['From Max'].default_value = float(g[0]), float(g[1])
    bleach.inputs['To Min'].default_value, bleach.inputs['To Max'].default_value = 1.0, 1.0 - float(c['tip_bleach'])
    nt.links.new(info.outputs['Intercept'], bleach.inputs['Value'])
    mul = nt.nodes.new('ShaderNodeMath')
    mul.operation = 'MULTIPLY'
    mul.inputs[1].default_value = -1.0
    m2 = nt.nodes.new('ShaderNodeMath')
    m2.operation = 'MULTIPLY'
    nt.links.new(attr.outputs['Fac'], m2.inputs[0])
    nt.links.new(bleach.outputs['Result'], m2.inputs[1])
    nt.links.new(m2.outputs[0], mul.inputs[0])
    ex = nt.nodes.new('ShaderNodeMath')
    ex.operation = 'EXPONENT'                                    # e^x
    nt.links.new(mul.outputs[0], ex.inputs[0])
    one = nt.nodes.new('ShaderNodeMath')
    one.operation = 'SUBTRACT'
    one.use_clamp = True
    one.inputs[0].default_value = 1.0
    nt.links.new(ex.outputs[0], one.inputs[1])
    nt.links.new(one.outputs[0], _sock(h, 'Melanin'))
    ta = float(c.get('tip_roughness_add', 0.0))
    if abs(ta) > 1e-9:
        rr = nt.nodes.new('ShaderNodeMapRange')
        rr.clamp = True
        rr.inputs['From Min'].default_value, rr.inputs['From Max'].default_value = float(g[0]), float(g[1])
        rr.inputs['To Min'].default_value = float(c['roughness'])
        rr.inputs['To Max'].default_value = min(float(c['roughness']) + ta, 1.0)
        nt.links.new(info.outputs['Intercept'], rr.inputs['Value'])
        nt.links.new(rr.outputs['Result'], _sock(h, 'Roughness'))
    obj.data.materials.clear()
    obj.data.materials.append(m)
    m['h1_model'] = h.model
    m['h1_colour'] = json.dumps(c)
    return m


def _remove(o):
    data = o.data
    bpy.data.objects.remove(o)
    try:
        bpy.data.hair_curves.remove(data)
    except Exception:
        pass


def clear():
    for n in (OBJ, OBJ_FLY, OBJ_BABY, OBJ_PART):
        o = bpy.data.objects.get(n)
        if o is not None:
            _remove(o)


# --------------------------------------------------------------------------------------------- measurement
def curves_points(obj):
    """(S, K, 3) world positions of a hair-curves object (equal point counts), or a flat list if they differ."""
    cv = obj.data
    n = len(cv.points)
    P = np.empty(n * 3, np.float32)
    cv.position_data.foreach_get('vector', P)
    P = P.reshape(-1, 3).astype(np.float64)
    mw = np.array(obj.matrix_world, np.float64)
    P = P @ mw[:3, :3].T + mw[:3, 3]
    nc = len(cv.curves)
    off = np.empty(nc + 1, np.int32)
    try:
        cv.curve_offset_data.foreach_get('value', off)
        sizes = np.diff(off)
    except Exception:
        sizes = np.array([len(c.points) for c in cv.curves])
    if nc and (sizes == sizes[0]).all():
        return P.reshape(nc, sizes[0], 3)
    return P


def _bvh_signed(tree, X, maxd=0.05):
    """Signed distance (+ outside) by BVH nearest point and that face's normal; NaN beyond maxd."""
    from mathutils import Vector
    out = np.full(len(X), np.nan)
    fn = tree.find_nearest
    for i, (x, y, z) in enumerate(np.asarray(X, np.float64).tolist()):
        loc, nrm, _, d = fn(Vector((x, y, z)), maxd)
        if loc is None:
            continue
        s = (x - loc.x) * nrm.x + (y - loc.y) * nrm.y + (z - loc.z) * nrm.z
        out[i] = d if s >= 0 else -d
    return out


def ear_vertices(head):
    """ICT ear vertices by UV (hairtools.scalp_region's rule)."""
    co, nr, tris, uv = hairtools._eval_mesh(head)
    u, v = uv[:N_OUTER, 0], uv[:N_OUTER, 1]
    return np.where((u < 1) & ((u < 0.10) | (u > 0.90)) & (v > 0.40) & (v < 0.71))[0]


def measure_hair(obj=None, P=None, garment=None, target_thirds=None, n_sample=2500, seed=0):
    """The measurement tool (any scalp-hair curves object: H1 grooms, P1 hair, the v5 library hair). Numbers:
      hairline_thirds_mid / temple_thirds_L/R   root hairline above the brows in facial thirds (hairfit)
      hairline_err_thirds                        measured - target (when a target is given)
      coverage_4mm                               share of scalp vertices (above the measured hairline, hairtools' nape
                                                 line) with a root within 4 mm
      root_attach_p99_mm                         99th percentile root-to-skin distance (posed head)
      penetration_head_deep_share                strand points (after the first 2) inside the head by > 1 mm, counted
                                                 above chin - 30 mm only: the ICT neck is an open mesh cut at chin -
                                                 63..72 mm at the back (-117 mm at the front), where nearest-face signs
                                                 are undefined; the neck below is G1 body's (rev. 4)
      penetration_ear_share                      the same, nearest surface on an ear
      penetration_body_share                     points inside the neck+garment proxy by > 2 mm
      floating_share                             strands with a suspended run over the shoulders (hairfit.qa_floating)
      loft_crown_p95_mm / loft_upper_median_mm   hair-layer thickness on top (cap index)
      eye_cover_front                            share of the eye regions covered by hair in a frontal projection
    on a seeded sample of n_sample strands."""
    from mathutils.kdtree import KDTree
    head = bpy.data.objects['ICT_Head']
    if P is None:
        P = curves_points(obj)
    P = np.asarray(P, np.float64)
    out = {'strands': int(P.shape[0]) if P.ndim == 3 else None}
    if P.ndim != 3:
        out['error'] = 'curves with unequal point counts: per-strand checks skipped'
        return out
    V, T, To = head_arrays(head)
    fr = hf.head_frame(V, lm68())
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(P), min(n_sample, len(P)), replace=False)
    Q = P[idx]
    m = hf.measure_hairline(P[:, 0], fr)
    out.update({k: v for k, v in m.items() if not k.startswith('_')})
    if target_thirds is not None and m.get('thirds_mid') is not None:
        out['hairline_err_thirds'] = round(m['thirds_mid'] - float(target_thirds), 4)
    tree = dl.bvh_tree(V, To)
    # root attachment
    dr = np.abs(_bvh_signed(tree, Q[:, 0], 0.03))
    out['root_attach_p99_mm'] = round(1e3 * float(np.nanpercentile(dr, 99)), 3) if np.isfinite(dr).any() else None
    out['roots_unattached_share'] = round(float(np.mean(~np.isfinite(dr) | (dr > 0.001))), 5)   # > 1 mm off the skin
    # penetration (head, ears)
    X = Q[:, 2:].reshape(-1, 3)
    near = ((X > V[:N_OUTER].min(0) - 0.01) & (X < V[:N_OUTER].max(0) + 0.01)).all(1)
    near &= X[:, 2] > float(fr['chin'][2]) - 0.03
    sd = np.full(len(X), np.nan)
    if near.any():
        sd[near] = _bvh_signed(tree, X[near], 0.02)
    deep = np.nan_to_num(sd, nan=1.0) < -0.001
    out['penetration_head_deep_share'] = round(float(deep.mean()), 6)
    ears = set(ear_vertices(head).tolist())
    if deep.any() and ears:
        kd = KDTree(len(ears))
        for i, v in enumerate(sorted(ears)):
            kd.insert(V[v].tolist(), v)
        kd.balance()
        on_ear = [kd.find(x.tolist())[2] < 0.004 for x in X[deep]]
        out['penetration_ear_share'] = round(float(np.sum(on_ear)) / len(X), 6)
    else:
        out['penetration_ear_share'] = 0.0
    # body proxy and floating
    ax = hf.body_axis(V[:N_OUTER], fr)
    dst = our_profile(fr, ax, garment, V, To)
    zc = float(fr['chin'][2])
    below = Q[..., 2] < zc
    pen_b = dst.inside_depth(Q[:, 2:])[0]
    out['penetration_body_share'] = round(float((pen_b > 0.002).mean()), 6)
    fl, flag = hf.qa_floating(Q, dst, z_below=zc - 0.01)
    out['floating_share'] = round(fl, 5)
    # flagged points for the visibility check (h1/qa_vis.py): body-penetrating points (> 2 mm) with the last point
    # outside before each (the visible entry), and the suspended points of floating strands (as qa_floating)
    pb = pen_b > 0.002
    Xb = Q[:, 2:]
    ent = pb & ~np.concatenate([np.zeros((len(pb), 1), bool), pb[:, :-1]], 1)
    prev = np.where(ent)
    entry = Xb[prev[0], np.maximum(prev[1] - 1, 0)] if len(prev[0]) else np.zeros((0, 3))
    top = dst.support_top(Q[flag]) if flag.any() else np.zeros((0, Q.shape[1]))
    gq = Q[flag][..., 2] - top
    fpts = Q[flag][np.isfinite(gq) & (gq > 0.015) & (Q[flag][..., 2] < zc - 0.01)] if flag.any() else np.zeros((0, 3))
    out['_pts'] = {'pen_body': Xb[pb], 'pen_entry': entry, 'float': fpts}
    out['points_below_chin_share'] = round(float(below.mean()), 4)
    # loft (cap index)
    out.update({f'loft_{k}': v for k, v in hf.qa_loft(Q, fr, lambda Y: np.nan_to_num(_bvh_signed(tree, Y, 0.08), nan=0.08),
                                                        n=min(800, len(Q))).items()})
    # coverage of the scalp by roots: hairtools' swim-cap scalp (no ears, no sockets) with its front edge at the
    # measured hairline, so a high hairline is not counted as bald forehead
    front = float(m['thirds_mid']) if m.get('thirds_mid') is not None else 0.85
    sr = hairtools.scalp_region(head, front=front + 0.05)
    out['frame'] = {'centre': np.round(fr['centre'], 5).tolist(), 'radius': round(float(fr['radius']), 5),
                    'x_mid': round(float(fr['x_mid']), 5), 'brow_z': round(float(fr['brow'][2]), 5),
                    'third': round(float(fr['third']), 5), 'scalp_plane_a': round(float(sr['frame']['plane_a']), 5),
                    'scalp_plane_b': round(float(sr['frame']['plane_b']), 5)}
    sv = np.where(sr['mask'][:N_OUTER])[0]
    sv = sv[rng.choice(len(sv), min(3000, len(sv)), replace=False)] if len(sv) else sv
    kd = KDTree(len(P))
    for i, r in enumerate(P[:, 0].tolist()):
        kd.insert(r, i)
    kd.balance()
    dmin = np.array([kd.find(V[v].tolist())[2] for v in sv]) if len(sv) else np.zeros(0)
    out['coverage_4mm'] = round(float((dmin < 0.004).mean()), 4) if len(dmin) else None
    out['eye_cover_front'] = round(eye_cover_front(P, V), 4)
    return out


def _eye_boxes(V, grow=1.0):
    L = V[lm68()]
    out = []
    for ids in (range(36, 42), range(42, 48)):
        E = L[list(ids)]
        out.append((E.mean(0), grow * np.array([max(np.ptp(E[:, 0]) * 0.75, 0.012), max(np.ptp(E[:, 2]) * 1.5, 0.008)])))
    return out


def eye_strands(P, V, grow=1.5):
    """Strands with a point (after the root) in front of an eye inside its eye_cover_front box x grow."""
    P = np.asarray(P, np.float64)
    hit = np.zeros(len(P), bool)
    for cen, half in _eye_boxes(V, grow):
        Y = P[:, 1:]
        inb = (np.abs(Y[..., 0] - cen[0]) < half[0]) & (np.abs(Y[..., 2] - cen[2]) < half[1]) & (Y[..., 1] < cen[1] + 0.002)
        hit |= inb.any(1)
    return hit


def eye_cover_front(P, V):
    """Share of the eye regions covered by hair in a frontal orthographic projection (x, z): per eye a box around
    landmarks 36-41 / 42-47 (x 0.75 x their width, >= 12 mm half; z 1.5 x their height, >= 8 mm half) on a 0.5 mm
    grid, a cell covered when a hair point (after the root) lies in it in front of the eye; the larger of the two."""
    L = V[lm68()]
    cov = []
    Y = np.asarray(P, np.float64)[:, 1:].reshape(-1, 3)
    for ids in (range(36, 42), range(42, 48)):
        E = L[list(ids)]
        cen = E.mean(0)
        half = np.array([max(np.ptp(E[:, 0]) * 0.75, 0.012), max(np.ptp(E[:, 2]) * 1.5, 0.008)])
        g = 0.0005
        nx, nz = int(2 * half[0] / g), int(2 * half[1] / g)
        sel = (np.abs(Y[:, 0] - cen[0]) < half[0]) & (np.abs(Y[:, 2] - cen[2]) < half[1]) & (Y[:, 1] < cen[1] + 0.002)
        grid = np.zeros((nx, nz), bool)
        if sel.any():
            ix = ((Y[sel, 0] - cen[0] + half[0]) / g).astype(int).clip(0, nx - 1)
            iz = ((Y[sel, 2] - cen[2] + half[1]) / g).astype(int).clip(0, nz - 1)
            grid[ix, iz] = True
        cov.append(float(grid.mean()))
    return max(cov)
