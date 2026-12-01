"""H1c Blender layer: the coil source of h1/groom.py's agent tool (chargen, 2026-11-09). Runs inside Blender 5.2.3.

  import groom_coil; groom_coil.install()
  groom.prepare(pid, params, store, body)          # once per person, head at the NEUTRAL expression
  obj, rec = groom.groom_hair(pid, params, garment=g, image=name)

params = h1/groom.py's params (colour, thickness, hairline, edge, scalp_tint, seed, ... unchanged) plus
  'coil': {...}   h1c/coilgen.py's arguments: type ('3c'|'4a'|'4b'|'4c'), style ('twa'|'afro_medium'|'afro_large'|
                  'puff'), radius_mm/pitch_mm [median, log-sigma], shrinkage, volume {...}, clump_k, frizz_mm,
                  flyaways, strays, length_mm, density_cm2, decimate, seed, edges {...}, fibre_section, ...
A params dict without 'coil' goes to H1's own functions untouched (install() wraps them), so render_h1.py, its S0
hook, scalp_tint_roots, measure_hair and the record format all work unchanged. Nothing of H1 is copied or edited:
hairline (hairtools.scalp_region front = target_thirds, temple recession = hairfit.target_curve, soft irregular edge =
hairfit.hairline_edge), pigment (groom.strand_pigment), thickness (groom.strand_radius, the fibre-sample root radius
of H1's look), the Chiang material (groom.write / write_fine -> hair_material_h1) and the object names (HairH1, HairH1_baby)
are H1's.

Steps (prepare, neutral head):
  1 roots      follicular units on hairtools' swim-cap scalp (front edge at the target hairline), density_cm2
  2 hairline   temple recession: roots below hairfit.target_curve(measured curve, 0, temple) are dropped; soft
               irregular front edge: hairfit.hairline_edge (keep mask + radius scale)
  3 coils      coilgen.generate on a HeadField of ICT_Head's outer vertices (radial height map keep-out)
  4 collision  exact BVH push (difflocks_import.push_out) only on points the height map puts within 1.2 mm of the
               head: roots + first segment 0.3 mm, the rest 0.5 mm (a coil's turns sit close to the scalp; H1's 1 mm
               would flatten the first curl)
  5 edges      coily edge hairs: hairfit.baby_hairs base lines in a band under the measured hairline, wound into
               short coils (coilgen.coil_short), snapped and pushed like H1's baby hairs
  6 binding    hairfit.bind_roots (posing = rigid translation by the root's displacement, in float32)
groom_hair (per image, posed head): pose, lower-head push (jaw / neck / ears), write (Chiang, per-strand pigment,
blunt cut tips except strays), edge hairs, the puff's hair tie, record (+ measure_coil numbers from prepare; H1's
measure_hair once per person on the p0 image when measure=True in the coil args).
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
for _p in (HERE, os.path.join(ROOT, 'h1'), os.path.join(ROOT, 'harness'), os.path.join(ROOT, 'hair')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import groom  # noqa: E402  (h1/groom.py)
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
import coilgen as cg  # noqa: E402
import measure_coil as mc  # noqa: E402

N_OUTER = groom.N_OUTER
OBJ_TIE = 'H1cTie'
# Root radius (um) by fibre sample: half the equivalent diameter d = sqrt(4 A / pi) of the three mean shaft
# cross-sections A = 4804 / 4274 / 3857 um^2 in a hair review (Leerunyakul & Suchonwanit 2020, Table 1, https://pmc.ncbi.nlm.nih.gov/articles/PMC7187942/):
# about 39 / 37 / 35 um. 'mid' (36 um) is our midpoint, not a measured value. A look names one with 'fibre_sample'.
ROOT_RADIUS_UM = {'sample_1': 39.0, 'sample_2': 37.0, 'sample_3': 35.0, 'mid': 36.0}
_ORIG = {}


def is_coil(params):
    return isinstance(params, dict) and bool(params.get('coil'))


def install():
    """Wrap groom.prepare / groom_hair / clear so params with a 'coil' key take this source (idempotent)."""
    if _ORIG:
        return
    _ORIG.update(prepare=groom.prepare, groom_hair=groom.groom_hair, clear=groom.clear)
    groom.prepare = prepare
    groom.groom_hair = groom_hair
    groom.clear = clear


def clear():
    _ORIG.get('clear', lambda: None)()
    groom._CACHE.pop('last_V1', None)
    o = bpy.data.objects.get(OBJ_TIE)
    if o is not None:
        me = o.data
        bpy.data.objects.remove(o)
        try:
            bpy.data.meshes.remove(me)
        except Exception:
            pass


# ----------------------------------------------------------------------------------------------- neutral (person)
def scalp_roots(head, fr, coil, hairline, seed):
    """Roots + outward normals on the scalp at the target hairline; temple recession applied. Returns roots, normals,
    area (m^2, before the recession) and a record."""
    tt = float(hairline.get('target_thirds', 0.85))
    sc = hairtools.scalp_region(head, front=tt)
    co = sc['co']
    Ts = dl.orient_outward(co, np.asarray(sc['scalp_tris']))
    roots, nrm, fid, area = cg.sample_scalp(co, Ts, float(coil['density_cm2']), coil['fu'],
                                            float(coil['fu_spread_mm']) * 1e-3, seed=seed)
    flip = ((roots - fr['centre']) * nrm).sum(1) < 0
    nrm[flip] *= -1
    rec = {'scalp_area_cm2': round(area * 1e4, 1), 'roots_sampled': int(len(roots)), 'target_thirds': tt,
           'normals_flipped': int(flip.sum())}
    temple = float(hairline.get('temple_thirds', 0.0))
    if temple > 0:
        m = hf.measure_hairline(roots, fr)
        cen, curve = m['_curve']
        R = float(fr['radius'])
        tgt = hf.target_curve(cen, curve, 0.0, temple=temple * fr['third'] / R, peak=0.0)
        th, ph, _ = hf.chart(roots, fr['centre'])
        drop = (np.abs(np.degrees(th)) < 95.0) & (ph < np.interp(th, cen, tgt))
        roots, nrm = roots[~drop], nrm[~drop]
        rec['temple_recession'] = {'thirds': temple, 'roots_dropped': int(drop.sum())}
    if float(hairline.get('peak_thirds', 0.0)) > 0:
        rec['widows_peak'] = 'not supported by the coil source (roots only come from the swim-cap scalp)'
    return roots, nrm, area, rec


def exact_push(P, tree, field, first_off=0.0003, off=0.0005, near=0.0012, zmin=None, zmax=None):
    """dl.push_out (BVH nearest point) on the points the height map puts within `near` of the head (and inside the
    optional z band); P float32 (S, K, 3) changed in place. The height map is the outermost head radius per 3-deg bin,
    dilated (>= the true surface along each ray), so a point more than `near` (> offset) outside it is outside the
    head + offset and needs no BVH query. Returns a record."""
    S, K, _ = P.shape
    out = {}
    for name, sl, o in (('roots', slice(0, 2), first_off), ('strand', slice(2, K), off)):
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
            Pv = P[:, sl]
            Pv[...] = X.reshape(S, -1, 3)
        else:
            st = {'points_checked': 0, 'points_moved': 0}
        st['candidates'] = int(len(idx))
        out[name] = st
    return out


def edge_hairs(fr, roots, V, To, e, seed):
    """Coily edge (baby) hairs under the measured hairline: hairfit.baby_hairs base lines wound into short coils."""
    n = int(e.get('n', 900))
    if n <= 0:
        return None, {'n': 0}
    m = hf.measure_hairline(roots, fr)
    lmm = e.get('length_mm', [2.0, 7.0])
    cen, curve = m['_curve']
    up = float(e.get('above_mm', 3.0)) * 1e-3 / float(fr['radius'])   # band straddles the edge (no separate line)
    B, brec = hf.baby_hairs(fr, (cen, curve + up), V[:N_OUTER], n, length=(lmm[0] * 1e-3, lmm[1] * 1e-3),
                            band=float(e.get('band_mm', 4.0)) * 1e-3, curl=0.15, sector_deg=float(e.get('sector_deg', 75)),
                            seed=seed + 17, K_out=12)
    B = cg.coil_short(B, float(e.get('radius_mm', 0.25)) * 1e-3, float(e.get('pitch_mm', 0.6)) * 1e-3,
                      np.random.default_rng([seed, 23]), ppt=10, ramp=0.001)
    B = hf.resample_arclen_fast(B, np.linspace(0, 1, 48)[None, :] * hf.arclen(B)[:, -1:])
    B = np.ascontiguousarray(B, np.float32)
    tree = dl.bvh_tree(V, To)
    brec['snap'] = dl.snap_roots(B, tree, offset=0.0002, log=lambda *a: None)
    lo, hi = V[:N_OUTER].min(0) - 0.01, V[:N_OUTER].max(0) + 0.01
    brec['push'] = dl.push_out(B, tree, lo, hi, offset=0.0002, log=lambda *a: None)
    brec.update(coil_radius_mm=e.get('radius_mm', 0.35), coil_pitch_mm=e.get('pitch_mm', 0.8), points=48)
    return B, brec


def _cache_path(person_id, params):
    d = os.environ.get('H1C_CACHE_DIR')
    if not d:
        return None
    import hashlib
    h = hashlib.sha256(json.dumps([str(person_id), params], sort_keys=True, default=str).encode()).hexdigest()[:16]
    return os.path.join(d, f'{person_id}_{h}.pkl')


def prepare(person_id, params, store='', body_dir='', log=print):
    """Coil prepare. With H1C_CACHE_DIR set, the person's prepared state (strands, binding, edge hairs, records) is
    loaded from DIR/<person>_<params hash>.pkl when present (written by an earlier prepare of the same person and
    params on the same neutral head), else computed and saved there. H1C_PREP_ONLY=1 exits the Blender process right
    after the save (render_h1c run per person on the CPU, ahead of the GPU render workers)."""
    if not is_coil(params):
        return _ORIG['prepare'](person_id, params, store, body_dir, log=log)
    cp_ = _cache_path(person_id, params)
    if cp_ and os.path.exists(cp_) and not os.environ.get('H1C_PREP_ONLY'):
        import pickle
        t0 = time.time()
        groom._CACHE.clear()
        with open(cp_, 'rb') as fh:
            groom._CACHE.update(pickle.load(fh))
        groom._CACHE['measured'] = False
        groom._CACHE.pop('last_V1', None)
        rec = groom._CACHE['rec0']
        rec['cache'] = {'loaded': os.path.basename(cp_), 'seconds': round(time.time() - t0, 2)}
        log(f"[h1c] prepare {person_id}: cache {os.path.basename(cp_)} in {time.time() - t0:.1f} s "
            f"(computed in {rec['neutral_seconds']} s)")
        return rec
    rec = _prepare(person_id, params, log=log)
    if cp_:
        import pickle
        os.makedirs(os.path.dirname(cp_), exist_ok=True)
        t0 = time.time()
        with open(cp_ + '.tmp', 'wb') as fh:
            pickle.dump(dict(groom._CACHE), fh, protocol=5)
        os.replace(cp_ + '.tmp', cp_)
        log(f"[h1c] cache saved {os.path.basename(cp_)} in {time.time() - t0:.1f} s")
    if os.environ.get('H1C_PREP_ONLY'):
        print(f'@@H1C_PREP_DONE@@ {person_id}', flush=True)
        raise SystemExit(0)
    return rec


def _prepare(person_id, params, log=print):
    p = groom._merge(params)
    head = bpy.data.objects['ICT_Head']
    groom._CACHE.clear()
    t0 = time.time()
    V0, T0, To0 = groom.head_arrays(head)
    fr = hf.head_frame(V0, groom.lm68())
    seed = int(p['seed'])
    coil = dict(p['coil'])
    coil.setdefault('seed', seed)
    cp = cg.resolve(coil)
    rec = {'params': p, 'kind': 'coil', 'steps': []}
    roots, nrm, area, rrec = scalp_roots(head, fr, cp, p.get('hairline') or {}, seed)
    rec['steps'].append({'step': 'roots', **rrec})
    rscale = np.ones(len(roots))
    if p.get('edge'):
        e = p['edge']
        keep, rscale, erec = hf.hairline_edge(roots, fr, width=float(e.get('width_mm', 7)) * 1e-3,
                                              keep_min=float(e.get('keep_min', 0.35)), noise=float(e.get('noise', 0.3)),
                                              radius_edge=float(e.get('radius_edge', 0.55)), seed=seed + 5)
        roots, nrm, rscale = roots[keep], nrm[keep], rscale[keep]
        rec['steps'].append({'step': 'hairline_edge', **erec})
    field = cg.HeadField(V0[:N_OUTER], fr['centre'])
    P, info, grec = cg.generate(roots, nrm, fr, field, cp, log=log)
    rscale = rscale[info['keep']]
    # GPU budget: Cycles (OptiX, RTX 5090 32 GB) ran out of memory at 85M curve points (4c medium afro, full
    # density) and rendered 76M; above max_points_total a seeded share f of the strands is kept and their radius
    # grows by sqrt(1 / f) (the cross-section area per cm^2 is kept; note 2.10 'area' compensation) [I]
    # Written point count per strand (round 3): coilgen places each strand's K points at equal steps of its own
    # turning budget, so a strand that needs n_i < K points (n_i = its budget / 2 pi x points_per_turn + 2) is
    # written with 1.15 n_i points taken at equal index steps (= equal budget steps; the margin keeps the tightest 5 %
    # of each strand at >= 5 points per turn): 1.4-2x fewer points in all. The (S, K) array stays the working form (push, binding, QA).
    counts = np.clip(np.ceil(np.asarray(info.get('need', np.full(P.shape[0], P.shape[1])), np.float64)
                             * float(cp.get('points_margin', 1.15))),
                     int(cp.get('min_points', 16)), P.shape[1]).astype(np.int32)
    if not cp.get('variable_points', True):
        counts[:] = P.shape[1]
    cap = float(cp.get('max_points_total', 55e6))
    auto_f = 1.0
    if float(counts.sum()) > cap:
        auto_f = cap / float(counts.sum())
        ks = np.sort(np.random.default_rng([seed, 97]).choice(P.shape[0], int(auto_f * P.shape[0]), replace=False))
        P = np.ascontiguousarray(P[ks])
        rscale = rscale[ks]
        counts = counts[ks]
        info = dict(info, cut=info['cut'][ks], fly=info['fly'][ks], stray=info['stray'][ks], clump=info['clump'][ks],
                    u_cut=info['u_cut'][ks], L=info['L'][ks], keep=info['keep'][ks],
                    need=info['need'][ks] if 'need' in info else None,
                    root_zone=info['root_zone'][ks] if info.get('root_zone') is not None else None)
        rec['steps'].append({'step': 'gpu_cap', 'max_points_total': cap, 'kept_share': round(auto_f, 4),
                             'strands_kept': int(len(ks)), 'radius_comp': round(math.sqrt(1 / auto_f), 4)})
    rec['steps'].append({'step': 'coilgen', **{k: v for k, v in grec.items() if k != 'coil'}})
    rec['coil'] = grec['coil']
    tree = dl.bvh_tree(V0, To0)
    tp = time.time()
    rec['steps'].append({'step': 'head_push', **exact_push(P, tree, field), 'seconds': round(time.time() - tp, 2)})
    cand = np.where((V0[To0][:, :, 2] > float(fr['brow'][2]) - 0.6 * fr['third']).all(1))[0]
    bind = hf.bind_roots(P[:, 0].astype(np.float64), V0, To0, cand_tri=cand)
    B, bindB = None, None
    e = cp.get('edges') or {}
    if e and int(e.get('n', 0)) > 0:
        B, brec = edge_hairs(fr, P[:, 0].astype(np.float64), V0, To0, e, seed)
        if B is not None:
            bindB = hf.bind_roots(B[:, 0].astype(np.float64), V0, To0, cand_tri=cand)
        rec['steps'].append({'step': 'edge_hairs', **brec})
    # thickness: H1's thickness block; root radius from params, else the look's fibre-sample value, else 37 um
    th = dict(groom.DEFAULTS['thickness'], **(p.get('thickness') or {}))
    fs = (p.get('look') or {}).get('fibre_sample')
    r0 = float(th.get('root_radius_um') or ROOT_RADIUS_UM.get(fs, 37.0)) * 1e-6
    f = float(cp['decimate'])
    dc = th.get('density_comp', 'width')
    comp = min(2.0, 1.0 / f) if dc in ('width', True) else (min(2.0, math.sqrt(1.0 / f)) if dc == 'area' else 1.0)
    radius = r0 * comp * math.sqrt(1.0 / auto_f)
    rec['thickness'] = {'root_radius_um': round(radius * 1e6, 2), 'base_um': round(r0 * 1e6, 2), 'density_comp': dc,
                        'comp': round(comp, 3), 'tip_ratio': th.get('tip_ratio'), 'cut_tip': th.get('cut_tip')}
    # measure (the coil numbers against the research bands; neutral head)
    tm = time.time()
    try:
        m = mc.measure(P, frame=fr, field=field, coil=dict(cp, decimate=float(cp['decimate']) * auto_f), info=info,
                       scalp_area_m2=area, n_sample=1500, seed=seed,
                       radius_root_um=r0 * 1e6)
    except Exception as ex:                                  # a measurement failure must not stop the render
        m = {'error': repr(ex)}
    m['seconds'] = round(time.time() - tm, 2)
    if 'error' not in m:
        try:
            ppt_written(m, P, counts, cp, seed)
            m['checks'] = mc.checks(m, dict(cp, decimate=float(cp['decimate']) * auto_f))
        except Exception as ex:
            m['ppt_written_error'] = repr(ex)
    rec['measure_coil'] = m
    rec['strands'], rec['points_per_strand'] = int(P.shape[0]), int(P.shape[1])
    rec['points'] = int(counts.sum())
    rec['points_dense'] = int(P.shape[0] * P.shape[1])
    rec['points_per_strand_written'] = {'p1': int(np.percentile(counts, 1)), 'p50': int(np.median(counts)),
                                        'p99': int(np.percentile(counts, 99)), 'max': int(counts.max()),
                                        'mean': round(float(counts.mean()), 1)}
    rec['neutral_seconds'] = round(time.time() - t0, 2)
    groom._CACHE.update(key=groom._key(person_id, params), P0=P, radius=radius, rec0=rec, fr=fr, V0=V0, To0=To0,
                        bind=bind, B=B, bindB=bindB, cut=info['cut'], rscale=rscale, info=info, coil=cp, area=area,
                        measured=False, counts=counts)
    log(f"[h1c] prepare {person_id}: {rec['strands']} strands x {rec['points_per_strand']} points (written "
        f"{rec['points'] / 1e6:.1f} M, per strand p50 {rec['points_per_strand_written']['p50']}), "
        f"{rec['neutral_seconds']} s")
    return rec


def subsample(P, counts, chunk=4000):
    """Strand i of P (S, K, ...) at counts[i] points at equal index steps (linear in the index; P's points are at
    equal turning-budget steps, so these are too). Root and tip points are kept exactly. Returns (sum counts, ...)."""
    S, K = P.shape[:2]
    counts = np.asarray(counts, np.int64)
    out = np.empty((int(counts.sum()),) + P.shape[2:], P.dtype)
    o = 0
    for a in range(0, S, chunk):
        b = min(S, a + chunk)
        n = counts[a:b]
        sid = np.repeat(np.arange(b - a), n)
        st = np.concatenate([[0], np.cumsum(n)[:-1]])
        j = np.arange(int(n.sum())) - np.repeat(st, n)
        f = j * ((K - 1) / np.maximum(n - 1, 1))[sid]
        i0 = np.minimum(np.floor(f).astype(np.int64), K - 2)
        w = (f - i0).astype(np.float32)
        w = w.reshape((-1,) + (1,) * (P.ndim - 2))
        Pa = P[a:b]
        out[o:o + len(j)] = Pa[sid, i0] * (1 - w) + Pa[sid, i0 + 1] * w
        o += len(j)
    return out


def ppt_written(m, P, counts, cp, seed, n=1500):
    """measure_coil's points-per-turn and segment numbers on the curves as written (per-strand counts); the dense
    (S, K) numbers stay in the record as *_dense."""
    rng = np.random.default_rng([seed, 131])
    idx = np.sort(rng.choice(len(P), min(n, len(P)), replace=False))
    pm, p95, segs = [], [], []
    for i in idx:
        q = subsample(P[i:i + 1].astype(np.float64), counts[i:i + 1])
        sg = np.diff(q, axis=0)
        t = sg / np.maximum(np.linalg.norm(sg, axis=1, keepdims=True), 1e-15)
        ang = np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1))
        if len(ang) == 0:
            continue
        pm.append(2 * math.pi / max(float(ang.mean()), 1e-9))
        p95.append(2 * math.pi / max(float(np.percentile(ang, 95)), 1e-9))
        segs.append(np.linalg.norm(sg, axis=1))
    for k in ('points_per_turn', 'points_per_turn_local', 'segment_mm'):
        if k in m:
            m[k + '_dense'] = m[k]
    m['points_per_turn'] = mc._pct(np.asarray(pm), qs=(1, 5, 50), nd=2)
    m['points_per_turn_local'] = mc._pct(np.asarray(p95), qs=(1, 5, 50), nd=2)
    m['segment_mm'] = mc._pct(np.concatenate(segs), qs=(50, 99), nd=4, scale=1e3)
    m['points_written'] = {'total': int(np.sum(counts)), 'per_strand_p50': int(np.median(counts)),
                           'dense_K': int(P.shape[1])}


def write_var(P, counts, radius_pts, colour, pig, name=None):
    """groom.write with a point count per strand: H1's make_curves_h1 builds equal counts only, so the curves are
    built here the same way (positions, per-point 'radius', per-curve 'h1_c'), then H1's _attach and
    hair_material_h1 (Chiang, melanin from h1_c) exactly as groom.write does."""
    name = name or groom.OBJ
    groom.clear()
    Pf = subsample(np.ascontiguousarray(P, np.float32), counts)
    Rf = subsample(np.ascontiguousarray(radius_pts, np.float32)[..., None], counts)[:, 0]
    cv = bpy.data.hair_curves.new(name)
    cv.add_curves([int(x) for x in counts])
    cv.position_data.foreach_set('vector', np.ascontiguousarray(Pf, np.float32).ravel())
    rad = cv.attributes.get('radius') or cv.attributes.new('radius', 'FLOAT', 'POINT')
    rad.data.foreach_set('value', np.ascontiguousarray(Rf, np.float32).ravel())
    at = cv.attributes.get('h1_c') or cv.attributes.new('h1_c', 'FLOAT', 'CURVE')
    at.data.foreach_set('value', np.ascontiguousarray(pig['c'], np.float32))
    obj = bpy.data.objects.new(name, cv)
    bpy.context.scene.collection.objects.link(obj)
    groom._attach(obj)
    groom.hair_material_h1(obj, colour, groom.MAT, pig['redness'])
    obj['h1_groom'] = True
    return obj


def sanitize(P, min_seg=2e-7, far=1.0, jump=0.004):
    """Curve sanity before Cycles (round 2: dev890's 4c medium afro ended every GPU render with a CUDA 'misaligned
    address' in integrator_intersect_closest; a non-finite or far-away point or a zero-length segment is the usual
    cause). In place: non-finite / far strands collapse to a 0.2 mm stub along the root normal direction of their own
    first finite segment (kept, so per-strand arrays stay aligned); zero-length segments get a min_seg step along the
    previous segment. Returns a record."""
    S, K, _ = P.shape
    fin = np.isfinite(P).all(axis=(1, 2))
    rel = np.abs(P - P[:, :1]).max(axis=(1, 2))
    bad = ~fin | ~(rel < far)
    nb = int(bad.sum())
    if nb:
        r0 = np.where(np.isfinite(P[bad, 0]).all(1, keepdims=True), P[bad, 0], 0.0)
        step = np.linspace(0.0, 2e-4, K, dtype=np.float32)[None, :, None]
        P[bad] = (r0[:, None, :] + step * np.array([0.0, 0.0, 1.0], np.float32)).astype(P.dtype)
    # long jumps (a point the coarse head map pushed far out while its neighbours were not): a straight segment of
    # several mm in a coil. Mid-strand: cut the strand there (blunt, resampled to K); at the root: stub.
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    lim = np.maximum(jump, 8.0 * np.median(seg, axis=1))[:, None]
    lj = seg > lim
    hit = np.nonzero(lj.any(1))[0]
    n_cut, n_root = 0, 0
    for i in hit:
        j = int(np.argmax(lj[i]))
        if j <= 1:
            P[i] = (P[i, 0][None] + np.linspace(0.0, 2e-4, K, dtype=np.float32)[:, None]
                    * np.array([0.0, 0.0, 1.0], np.float32)).astype(P.dtype)
            n_root += 1
            continue
        Q = P[i, :j + 1].astype(np.float64)
        sq = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
        tq = np.linspace(0, sq[-1], K)
        P[i] = np.stack([np.interp(tq, sq, Q[:, d]) for d in range(3)], 1).astype(P.dtype)
        n_cut += 1
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    z = seg < min_seg
    nz = int(z.sum())
    if nz:
        for k in range(1, K):                              # sequential: a run of duplicates becomes a short ramp
            zk = np.linalg.norm(P[:, k] - P[:, k - 1], axis=1) < min_seg
            if zk.any():
                prev = P[zk, k - 1] - P[zk, k - 2] if k >= 2 else np.zeros((int(zk.sum()), 3), P.dtype)
                nrm = np.linalg.norm(prev, axis=1, keepdims=True)
                dirn = np.where(nrm > 1e-12, prev / np.maximum(nrm, 1e-12), np.array([0.0, 0.0, 1.0], P.dtype))
                P[zk, k] = P[zk, k - 1] + (min_seg * 1.5) * dirn
    seg2 = np.linalg.norm(np.diff(P, axis=1), axis=2)
    return {'nonfinite_or_far_strands': nb, 'long_jump_cut': n_cut, 'long_jump_root_stub': n_root,
            'zero_segments': nz, 'min_seg_um': round(float(seg2.min()) * 1e6, 4),
            'max_seg_mm': round(float(seg2.max()) * 1e3, 3), 'max_rel_m': round(float(np.nanmax(rel)), 4) if S else 0.0}


# ----------------------------------------------------------------------------------------------- per image
def _pose32(P0, bind, V0, V1):
    T, b = bind['tris'], bind['bary']
    d = ((b[:, :, None] * V1[T]).sum(1) - (b[:, :, None] * V0[T]).sum(1)).astype(np.float32)
    return P0 + d[:, None, :], d


def make_tie(band, colour_dark=True):
    """Puff hair tie: a torus round the band (coilgen's puff band: centre B, axis normal, radius)."""
    import bmesh
    from mathutils import Matrix, Vector
    B, nrm, rb = np.asarray(band['B'], float), np.asarray(band['normal'], float), float(band['radius_m'])
    me = bpy.data.meshes.new(OBJ_TIE)
    bm = bmesh.new()
    R1, R2 = rb * 0.95, 0.0035
    nu, nv = 48, 10
    verts = []
    for i in range(nu):
        a = 2 * math.pi * i / nu
        for j in range(nv):
            b2 = 2 * math.pi * j / nv
            r = R1 + R2 * math.cos(b2)
            verts.append(bm.verts.new((r * math.cos(a), r * math.sin(a), R2 * math.sin(b2))))
    for i in range(nu):
        for j in range(nv):
            q = [verts[i * nv + j], verts[((i + 1) % nu) * nv + j], verts[((i + 1) % nu) * nv + (j + 1) % nv],
                 verts[i * nv + (j + 1) % nv]]
            bm.faces.new(q)
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = True
    o = bpy.data.objects.new(OBJ_TIE, me)
    z = Vector(nrm.tolist()).normalized()
    rot = z.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    o.matrix_world = Matrix.Translation(Vector(B.tolist())) @ rot
    bpy.context.scene.collection.objects.link(o)
    mat = bpy.data.materials.get('H1cTie_mat') or bpy.data.materials.new('H1cTie_mat')
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
    if bsdf is not None:
        bsdf.inputs['Base Color'].default_value = (0.012, 0.012, 0.014, 1.0) if colour_dark else (0.25, 0.05, 0.05, 1.0)
        bsdf.inputs['Roughness'].default_value = 0.55
    me.materials.append(mat)
    return o


def groom_hair(person_id, params, garment=None, image='', log=print):
    if not is_coil(params):
        return _ORIG['groom_hair'](person_id, params, garment=garment, image=image, log=log)
    p = groom._merge(params)
    C = groom._CACHE
    if C.get('key') != groom._key(person_id, params):
        raise RuntimeError(f'groom_hair({person_id}): call prepare() at the neutral expression first')
    t0 = time.time()
    head = bpy.data.objects['ICT_Head']
    rec = {'params': p, 'kind': 'coil', 'image': image, 'person': C['rec0'], 'image_steps': []}
    V1, T1, To1 = groom.head_arrays(head)
    lv = C.get('last_V1')
    obj0 = bpy.data.objects.get(groom.OBJ)
    if (lv is not None and obj0 is not None and lv.shape == V1.shape and np.array_equal(lv, V1)
            and C['coil'].get('reuse_views', True)):
        # a camera-only view of the same pose (render_h1 --views): the hair written for the previous image is
        # exactly this image's hair, so it is kept (no pose / push / write); records point to that image
        rec = dict(C['last_rec'], image=image, reused_from=C['last_rec'].get('image'))
        rec.pop('hair_qa_h1', None)
        rec['image_seconds'] = round(time.time() - t0, 2)
        log(f'[h1c] groom {image}: reused the hair of {rec["reused_from"]} ({rec["image_seconds"]} s)')
        return obj0, rec
    P, d = _pose32(C['P0'], C['bind'], C['V0'], V1)
    dm = np.linalg.norm(d, axis=1)
    rec['image_steps'].append({'step': 'pose', 'root_shift_max_mm': round(1e3 * float(dm.max()), 3)})
    fr = C['fr']
    field = cg.HeadField(V1[:N_OUTER], fr['centre'])
    tree = dl.bvh_tree(V1, To1)
    zc = float(fr['chin'][2])
    tp = time.time()
    rec['image_steps'].append({'step': 'head_push_lower', **exact_push(P, tree, field, zmin=zc - 0.03,
                                                                           zmax=float(fr['ear_mid'][2]) + 0.03),
                               'seconds': round(time.time() - tp, 2)})
    th = dict(groom.DEFAULTS['thickness'], **(p.get('thickness') or {}))
    seed = int(p['seed'])
    if C['coil'].get('shading'):                       # coil-type shading over the look (matte type-4 fibres) [I]
        p['colour'] = dict(p['colour'], **C['coil']['shading'])
        rec['shading'] = dict(C['coil']['shading'])
    rec['image_steps'].append({'step': 'sanitize', **sanitize(P)})
    log(f"[h1c] sanitize {image}: {rec['image_steps'][-1]}")
    pig = groom.strand_pigment(len(P), p['colour'], seed)
    rad = groom.strand_radius(P, C['radius'] * C['rscale'], C['cut'], th)
    counts = C.get('counts')
    if counts is not None and int(counts.min()) < P.shape[1]:
        obj = write_var(P, counts, rad, p['colour'], pig)
        npts = int(counts.sum())
    else:
        obj = groom.write(P, rad, p['colour'], pig)
        npts = int(P.shape[0] * P.shape[1])
    rec['image_steps'].append({'step': 'write', 'points': npts, 'variable_counts': npts < P.shape[0] * P.shape[1]})
    if (C['coil'].get('fibre_section') or '') == 'huang_ellipse':
        rec['fibre_section'] = (fibre_section(obj, P, C['coil']) if npts == P.shape[0] * P.shape[1]
                                else {'skipped': 'variable point counts (set coil variable_points false)'})
    rec['pigment'] = pig['record']
    rec['radius_um'] = {'root_median': round(1e6 * float(np.median(C['radius'] * C['rscale'])), 2),
                        'cut_share': round(float(np.mean(C['cut'])), 4)}
    if C.get('B') is not None:
        Bp, _ = _pose32(C['B'], C['bindB'], C['V0'], V1)
        rec['image_steps'].append({'step': 'sanitize_edges', **sanitize(Bp)})
        e = C['coil'].get('edges') or {}
        rB = float(e.get('radius_um', 15)) * 1e-6
        groom.write_fine(Bp, groom.OBJ_BABY, groom.strand_radius(Bp, np.full(len(Bp), rB), np.zeros(len(Bp), bool),
                                                                  {'tip_ratio': 0.4, 'taper_start': 0.6}),
                         p['colour'], groom.strand_pigment(len(Bp), p['colour'], seed + 31), float(e.get('conc_mul', 0.55)))
        rec['image_steps'].append({'step': 'edge_hairs_posed', 'n': int(len(Bp))})
    band = (C.get('info') or {}).get('band')
    if band is not None and C['coil'].get('puff', {}).get('tie', True):
        sh = d.mean(0)
        b2 = dict(band, B=(np.asarray(band['B'], float) + sh).tolist())
        make_tie(b2)
        rec['image_steps'].append({'step': 'puff_tie', 'radius_mm': round(1e3 * float(band['radius_m']), 1)})
    if C['coil'].get('measure', True) and not C.get('measured') and str(image).endswith('_p0'):
        tm = time.time()
        try:
            q = groom.measure_hair(P=P, garment=garment, target_thirds=(p.get('hairline') or {}).get('target_thirds'),
                                   n_sample=int(C['coil'].get('qa_strands', 600)))
        except Exception as ex:
            q = {'error': repr(ex)}
        q['seconds'] = round(time.time() - tm, 2)
        rec['hair_qa_h1'] = q
        C['measured'] = True
    rec['strands'], rec['points'] = int(P.shape[0]), npts
    rec['image_seconds'] = round(time.time() - t0, 2)
    C['P_image'] = P
    C['last_V1'] = V1.copy()
    C['last_rec'] = rec
    return obj, rec


def fibre_section(obj, P, cp):
    """Elliptical fibre cross-section (research note 2.8: type-4 fibres are flat, aspect ~0.5-0.6). Cycles reads the
    ellipse only in the HUANG model (Principled Hair 'Aspect Ratio'), oriented by the curve normal; CHIANG ignores
    it. Sets normal_mode = free with custom normals along each point's curvature direction (the flat side faces the
    inside of the curl) and the material's model/aspect. Option only (default off: H1's look is CHIANG)."""
    out = {'model': 'HUANG', 'aspect_ratio': float(cp['fibre_aspect'])}
    try:
        cv = obj.data
        t = np.gradient(P.astype(np.float64), axis=1)
        k = np.gradient(t, axis=1)
        t = t / (np.linalg.norm(t, axis=-1, keepdims=True) + 1e-12)
        k = k - (k * t).sum(-1, keepdims=True) * t
        nrm = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-12)
        at = cv.attributes.get('normal_mode') or cv.attributes.new('normal_mode', 'INT8', 'CURVE')
        at.data.foreach_set('value', np.full(len(cv.curves), 2, np.int8))
        an = cv.attributes.get('custom_normal') or cv.attributes.new('custom_normal', 'FLOAT_VECTOR', 'POINT')
        an.data.foreach_set('vector', nrm.astype(np.float32).ravel())
        for m in cv.materials:
            for x in m.node_tree.nodes:
                if x.bl_idname == 'ShaderNodeBsdfHairPrincipled':
                    x.model = 'HUANG'
                    if 'Aspect Ratio' in x.inputs:
                        x.inputs['Aspect Ratio'].default_value = float(cp['fibre_aspect'])
            m['h1_model'] = 'HUANG'
        out['ok'] = True
    except Exception as ex:
        out['error'] = repr(ex)
    return out
